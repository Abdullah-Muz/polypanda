"""v4.2: the shared plumbing for learned actors in the test cell (docs/v4_2_actors.md;
docs/v4_2_plan.md, sections 3-5).

**The slots.** Every job the robot does in the cell goes through a slot, which the controller
(control/test_cell.TestCellController) fills with an actor: v4.1's two (the door, `DoorActor`,
and the insertion, `InsertionActor`, in control/test_cell.py) and v4.2's four:

| slot      | the job                                      | default (today's script)        |
|-----------|----------------------------------------------|---------------------------------|
| `pick`    | pick the module off the conveyor, keyed      | "script" (`pick_for` / `pick`)  |
| `unload`  | pull the module out of a tester's nest       | "script" (v4.1's pull) or       |
|           |                                              | "compliant" (extraction.py)     |
| `present` | show its front to the vision camera          | "script" (`present`)            |
| `place`   | sort it: a PASS or REWORK tray pocket, or    | "script" (`place_at` / `reject`)|
|           | the FAIL bin                                 |                                 |

Each slot takes a script's name, an actor, or a trained run "run:<path>[@final]" (without "@",
the final checkpoint, as a lock names it): `make_slot(slot, spec)`. The scripted defaults run
exactly today's code (v4.1's results reproduce bit for bit).

**The contract.** Each slot's Protocol below says what the arm, the hand, the module and the
tester or station look like when the slot is called (*before*) and when it returns (*after*);
`CONTRACTS` holds the same as checks (`check_contract`), which tests run and the controller
records when asked (`TestCellController.check_contracts`). The controller always judges the
outcome itself (held, seated, in its pocket), times the job and watches the forces it watches.

**The learned actors** (`LiveActor`): a trained skill runs **its own environment live on the
cell's scene** (`env_cls(config, scene=cell)`), as v4.1's insertion does
(control/test_cell.PolicyInsertion, now a LiveActor): the run's own env config as evaluated, the
policy deterministic (the action's mean), the env's sensors' noise seeded from the skill's own
stream (`TestCellController.skill_stream`), the rest of the cell ticking on each control step
(the env's controller's `on_step` is the cell's `_tick`; its `on_physics` the cell's 2 ms
physics hook, e.g. the unload's nest-force watch; its `governor` the cell's speed limit), and
the arm handed back under the slot's contract (`hand_back`: what the env's episode left undone,
e.g. a module still held after a place, is finished the cell's way and recorded). What each
skill's environment must provide is `LiveEnv` (and docs/v4_2_actors.md, per skill).

**Stand-ins** (`standin`): until a skill's environment exists, an env-less stand-in
(`ScriptStandInEnv`) runs the slot's script through the LiveActor's whole path (the env built
on the cell, the hand-over, the skill stream, the step loop with the cell ticking, the trace,
the end and the hand-back), so the plumbing and the contracts are tested now: with no waiting
it is the scripted cell bit for bit (tests/test_cell_actors.py).
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import mujoco
import numpy as np

from polypanda.control.extraction import PULLS
from polypanda.environments.grasp import GRIPPER_OPEN

if TYPE_CHECKING:
    from polypanda.control.test_cell import TestCellController
    from polypanda.simulation.scenes import CubeIndices

# every slot of the cell; the four v4.2 ones; and each skill's own random stream (the env's
# sensors' noise): TestCellController.skill_stream("insertion") is v4.1's skill_rng, the others
# streams of their own, so a learned skill never moves another's noise (leave-one-out cells)
SLOTS = ("door", "insertion", "pick", "unload", "present", "place")
NEW_SLOTS = ("pick", "unload", "present", "place")
SKILL_STREAMS = {"pick": 1, "unload": 2, "present": 3, "place": 4}
# m: the place slot's hand-back sets a module still held down with its bottom this far over a
# tray's walls before letting go (PlaceActor, `set_down_held`)
SET_DOWN_CLEARANCE = 0.005
SCRIPT = "script"
# each new skill's environment task (environments/tasks.TASKS), when it is built
SKILL_TASKS = {"pick": "cell_pick", "unload": "cell_unload", "present": "cell_present",
               "place": "cell_place"}


# --- the slots' contracts -------------------------------------------------------------------------
class PickActor(Protocol):
    """The pick slot. `pick(ctl, part, tester, again=False)`.

    Before: the robot at the infeed's rail stop, facing the infeed, in the carry posture, the
    hand empty and open; the module `part` at the conveyor's pick point, still, scanned.
    `tester`: the tester it is picked for (a keyed module is grasped so its rib can be turned to
    that tester's slot: ScriptedTending.keyed_grasp), or None (an unreadable module, going to the
    FAIL bin: any grasp). `again`: the controller's second try after a pick that did not hold
    (the module where the first try left it).

    After: the module held (welded in the closed gripper: cell.attached) with the hand in the
    carry posture at the infeed (the wrist back at the carry yaw), or not held, the hand at the
    carry height (the controller lets go, tries once more through the slot, then an operator
    clears it). The arm's command and grip are the controller's (ctl.q_cmd, ctl.grip). The
    controller then indexes the conveyor, and measures the module's offset in the hand."""
    name: str

    def pick(self, ctl: TestCellController, part: CubeIndices, tester: str | None,
             again: bool = False) -> dict: ...


class UnloadActor(Protocol):
    """The unload slot. `unload(ctl, part, tester, pull=None, seen=None)`, called from every
    unload of a tester's nest (take_out, take_back, an insertion's unjam, a module that would not
    seat, the regrip after an unload that did not hold).

    Before: the robot at tester `tester`'s rail stop, the hand empty and open at the carry
    height, level (in the carry posture facing the tester, except after an insertion that did
    not seat: then over the nest, the wrist as the insertion left it); the tester open (a drawer
    held by its index pin), measured (ctl.beliefs[tester]); the module in (or jammed on) its
    nest. `pull`, `seen`: the scripts'
    options (ScriptedTending.unload); a learned actor may ignore them.

    After: the module held, the hand in the carry posture (the wrist back at the carry yaw), or
    not held, the hand at the carry height (the controller's regrip tries once more through the
    slot, then an operator). The controller watches the nest force every 2 ms physics step
    through it (its physics hook; a live env's controller calls it as `on_physics`) and records
    the unload (ModuleRecord.unloads)."""
    name: str

    def unload(self, ctl: TestCellController, part: CubeIndices, tester: str,
               pull: str | None = None, seen: tuple | None = None) -> dict: ...


class PresentActor(Protocol):
    """The present slot. `present(ctl, part)`.

    Before: the module held, the hand in the carry posture at the carry height, anywhere on the
    rail (from the tester it was taken out of).

    After: the robot at the vision station's rail stop, the module held in front of the camera,
    the hand at the carry height and level, as still as it can be: the controller takes the
    image as the slot returns (with a capture speed limit, once the hand is slower than it).
    Returns {"turn": the wrist's turn from the carry posture (rad), "front_held": whether a finger
    covers the module's front (then the image does not count)}."""
    name: str

    def present(self, ctl: TestCellController, part: CubeIndices) -> dict: ...


class PlaceActor(Protocol):
    """The place (sort) slot. `place(ctl, part, target)`.

    Before: the module held, the robot at the target station's rail stop (the FAIL bin: also
    facing it), the hand at the carry height (the wrist as the presentation left it). `target`:
    {"where": "pass_tray", "rework_tray" or "fail_bin", "pocket": the free pocket's index (None
    for the bin), "xy": where it goes (the pocket's centre, or the bin's mouth), "floor": the
    height the module stands on (the tray's floor; 0 for the bin), "record": the module's
    record (ModuleRecord: the cell's bookkeeping, which a script may add its own record to)}.

    After: the module let go (cell.detached, the gripper open), the hand at the carry height,
    empty. The controller lets it settle (settle_steps) and judges it (in the bin; in its pocket).

    **The hand-back of a module still held** (`set_down_held`; the user's decision of 2026-12-08,
    docs/v4_2_cell.md section 7b): an actor that returns with the module still in the hand (a
    learned place's episode ended unreleased) no longer has it let go where the hand is (up to
    30 cm over the tray: 65.6 N in the smoke shift). The slot (TestCellController.run_slot), the
    same for every actor, takes it straight up to the carry height if lower, over the target as
    the cell believes it (the pocket's or the bin's centre, by the cell's in-hand belief) and
    down until its bottom is `SET_DOWN_CLEARANCE` over the tray's walls (the bin: the cell's own
    drop height, 5 cm over its walls), lets go and rises to the carry height; recorded
    (`released_by_slot`, "set_down" in `hand_back`). The scripted places always let go
    themselves, so for them (and v4.1's cell) it never acts.
    """
    name: str

    def place(self, ctl: TestCellController, part: CubeIndices, target: dict) -> dict: ...


def _tcp(ctl) -> np.ndarray:
    return ctl.d.site_xpos[ctl.arm.tcp_site]


def commanded_tcp(ctl) -> tuple[np.ndarray, np.ndarray]:
    """Where the arm's command (ctl.q_cmd) puts the TCP (world position, rotation): where the
    actor left the hand (the measured hand lags it while the servos settle). Only reads."""
    pos, R = ctl.ik.forward(ctl.q_cmd)
    base = ctl.base_xy()
    return np.array([pos[0] + base[0], pos[1] + base[1], pos[2]]), R


def at_carry_height(ctl, tol: float = 0.01) -> bool:
    """The commanded TCP within `tol` of the carry height."""
    return abs(float(commanded_tcp(ctl)[0][2]) - ctl.config.carry_height) <= tol


def hand_level(ctl, tol_deg: float = 5.0) -> bool:
    """The hand commanded pointing straight down, within `tol_deg`."""
    z = commanded_tcp(ctl)[1][:, 2]
    return float(-z[2]) >= np.cos(np.radians(tol_deg))


def in_carry_posture(ctl, wrist: bool = True, tol: float = 0.05) -> bool:
    """The arm commanded in the carry posture (any base angle; the wrist at the carry yaw unless
    `wrist` is False)."""
    q, c = np.asarray(ctl.q_cmd), ctl.carry
    ok = float(np.abs(q[1:6] - c[1:6]).max()) <= tol
    return ok and (not wrist or abs(float(q[6] - c[6])) <= tol)


def at_stop(ctl, stop: float, tol: float = 0.002) -> bool:
    return abs(float(ctl.d.qpos[ctl.rail.joint_qpos]) - stop) <= tol


def facing(ctl, angle_deg: float, tol: float = 0.03) -> bool:
    return abs((ctl.base_angle - np.radians(angle_deg) + np.pi) % (2 * np.pi) - np.pi) <= tol


def hand_empty(ctl, part) -> bool:
    return not ctl.cell.attached(part) and ctl.grip == GRIPPER_OPEN


def hand_speed(ctl) -> float:
    """The TCP's speed (m/s, world), as the last physics step left it (only reads)."""
    v = np.zeros(6)
    mujoco.mj_objectVelocity(ctl.m, ctl.d, mujoco.mjtObj.mjOBJ_SITE, ctl.arm.tcp_site, v, 0)
    return float(np.linalg.norm(v[3:]))


def offset_in_hand(ctl, part) -> float:
    """The held module's centre off the hand's axis (mm, across it)."""
    R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    rel = R.T @ (ctl.d.xpos[part.body] - _tcp(ctl))
    return float(np.hypot(rel[0], rel[1]) * 1000.0)


def front_held(ctl, part) -> bool:
    """Whether the fingers close across the module's front (its local -y face), so a finger
    covers the label (as TestCellController.present judges it)."""
    R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    front = -ctl.d.xmat[part.body].reshape(3, 3)[:, 1]
    return bool(abs(front @ R[:, 1]) > np.cos(np.pi / 4))


def _station(ctl, name: str):
    return getattr(ctl.cell.cell_config, name)


# Each check is (name, check(ctl, job) -> bool); `job` holds the slot's arguments
# ("part", "tester", "target", ...) and, after, the outcome ("held").
CONTRACTS: dict[str, dict[str, list[tuple[str, Callable]]]] = {
    "pick": {
        "before": [
            ("at the infeed's stop", lambda c, j: at_stop(c, _station(c, "infeed").stop)),
            ("facing the infeed", lambda c, j: facing(c, _station(c, "infeed").angle)),
            ("carry posture", lambda c, j: in_carry_posture(c)),
            ("hand empty and open", lambda c, j: hand_empty(c, j["part"])),
        ],
        "after": [
            ("at the infeed's stop", lambda c, j: at_stop(c, _station(c, "infeed").stop)),
            ("at the carry height", lambda c, j: at_carry_height(c)),
            ("hand level", lambda c, j: hand_level(c)),
            ("held: carry posture", lambda c, j: not c.cell.attached(j["part"])
             or in_carry_posture(c)),
        ],
    },
    "unload": {
        "before": [
            ("at the tester's stop", lambda c, j: at_stop(c, c.cell.spots[j["tester"]].stop)),
            ("at the carry height", lambda c, j: at_carry_height(c)),
            ("hand level", lambda c, j: hand_level(c)),
            ("hand empty and open", lambda c, j: hand_empty(c, j["part"])),
            ("tester open", lambda c, j: c.opened(j["tester"])),
        ],
        "after": [
            ("at the tester's stop", lambda c, j: at_stop(c, c.cell.spots[j["tester"]].stop)),
            ("at the carry height", lambda c, j: at_carry_height(c)),
            ("hand level", lambda c, j: hand_level(c)),
            ("held: carry posture", lambda c, j: not c.cell.attached(j["part"])
             or in_carry_posture(c)),
        ],
    },
    "present": {
        "before": [
            ("held", lambda c, j: c.cell.attached(j["part"])),
            ("at the carry height", lambda c, j: at_carry_height(c)),
            ("hand level", lambda c, j: hand_level(c)),
        ],
        "after": [
            ("held", lambda c, j: c.cell.attached(j["part"])),
            ("at the vision station's stop", lambda c, j: at_stop(c, _station(c, "vision").stop)),
            ("at the carry height", lambda c, j: at_carry_height(c)),
            ("hand level", lambda c, j: hand_level(c)),
        ],
    },
    "place": {
        "before": [
            ("held", lambda c, j: c.cell.attached(j["part"])),
            ("at the station's stop", lambda c, j: at_stop(c, _target_station(c, j).stop)),
            ("at the carry height", lambda c, j: at_carry_height(c)),
        ],
        "after": [
            ("let go, gripper open", lambda c, j: hand_empty(c, j["part"])),
            ("at the carry height", lambda c, j: at_carry_height(c)),
            ("hand level", lambda c, j: hand_level(c)),
        ],
    },
}


def _target_station(ctl, job: dict):
    where = job["target"]["where"]
    return _station(ctl, {"pass_tray": "tray", "rework_tray": "rework",
                          "fail_bin": "fail_bin"}[where])


def check_contract(slot: str, when: str, ctl, job: dict) -> list[str]:
    """The checks of slot `slot`'s contract `when` ("before" or "after") that fail (empty: kept).
    Only reads the simulation."""
    return [name for name, ok in CONTRACTS[slot][when] if not ok(ctl, job)]


# --- the scripted defaults: today's code, unchanged -----------------------------------------------
class ScriptedPick:
    """The cell's pick (v4.1): ScriptedTending.pick_for the tester (keyed), or the cell's plain
    pick for an unreadable module; the second try is the cell's pick where the module lies
    (ScriptedTending.unload without a tester)."""
    name = SCRIPT

    def pick(self, ctl, part, tester, again=False) -> dict:
        if again:
            ctl.unload(part, None)
        elif tester is not None:
            ctl.pick_for(part, tester)
        else:
            ctl.pick(part)
        return {}


class ScriptedUnload:
    """ScriptedTending.unload with the pull `name` ("script", v4.1's; or "compliant")."""

    def __init__(self, pull: str = "script") -> None:
        if pull not in PULLS:
            raise ValueError(f"unload must be one of {PULLS}, not {pull!r}")
        self.name = self.pull = pull

    def unload(self, ctl, part, tester, pull=None, seen=None) -> dict:
        from polypanda.control.scripted_tending import ScriptedTending
        ScriptedTending.unload(ctl, part, tester, pull, seen)
        return {}


class ScriptedPresent:
    """The cell's presentation (v4.1): TestCellController.present."""
    name = SCRIPT

    def present(self, ctl, part) -> dict:
        turn, held = ctl.present(part)
        return {"turn": turn, "front_held": held}


class ScriptedPlace:
    """The cell's sort motion (v4.1): TestCellController.put (place_at into a pocket, or reject
    into the FAIL bin)."""
    name = SCRIPT

    def place(self, ctl, part, target) -> dict:
        ctl.put(part, target["where"], target["pocket"], target.get("record"))
        return {}


def set_down_held(ctl, part, target: dict, rec: dict) -> None:
    """The place slot's hand-back of a module still held after the actor (PlaceActor's
    docstring): up to the carry height if lower, over the target as believed, down until the
    module's bottom is SET_DOWN_CLEARANCE over the tray's walls (the bin: 5 cm over its walls,
    the cell's drop), let go, up to the carry height. Does nothing if the module is not held.
    Aimed by what the cell knows (the target's position, its in-hand belief, the module's
    size), never the module's true pose."""
    if not ctl.cell.attached(part):
        return
    from polypanda.control.ik import closing_yaw, top_down_quat
    from polypanda.control.sensing import in_hand_truth
    from polypanda.control.tray_place import _tcp_rotation
    rec["released_by_slot"] = True
    rec.setdefault("hand_back", []).append("set_down")
    cfg, carry = ctl.cell.cell_config, ctl.config.carry_height
    # the cell's belief of the module in the hand (with sensing "truth" the cell knows it, as
    # its own place takes it: TestCellController.put)
    belief = ctl.belief_in_hand(part) or in_hand_truth(ctl, part)
    if target["where"] == "fail_bin":       # (the cell's own drop: 5 cm over the bin's walls)
        bottom = float(ctl.cell.config.bin_height) + 0.05
    elif cfg.tray_walls:
        bottom = float(cfg.tray_wall_height) + SET_DOWN_CLEARANCE
    else:                                   # (v4.1's drawn trays: over the floor it stands on)
        bottom = float(target["floor"]) + SET_DOWN_CLEARANCE
    with ctl.moving("place"):
        tcp, R = commanded_tcp(ctl)
        yaw = closing_yaw(R)
        if tcp[2] < carry - 0.01:           # (up first: never dragged across the walls)
            ctl.vertical(tcp[:2].copy(), carry, yaw)
        off = _tcp_rotation(yaw) @ np.asarray(belief.offset, dtype=float)
        hand_xy = np.asarray(target["xy"], dtype=float)[:2] - off[:2]
        ctl.move_joints(ctl._solve([hand_xy[0], hand_xy[1], carry], top_down_quat(yaw),
                                   ctl.q_cmd))
        ctl.vertical(hand_xy, bottom + float(part.half_size[2]) - float(off[2]), yaw)
        ctl.cell.detach(part)
        ctl.grip = GRIPPER_OPEN
        ctl.step(ctl.config.grip_steps)
        ctl.vertical(ctl.d.site_xpos[ctl.arm.tcp_site][:2].copy(), carry, yaw)
        ctl.arrive()
        if not in_carry_posture(ctl):       # (as PolicyPlace's hand-back: the next pick's start)
            ctl.to_carry()
            rec["hand_back"].append("carry")


# --- the learned actors ---------------------------------------------------------------------------
class LiveEnv(Protocol):
    """What a skill's environment provides to run live in the cell (InsertionEnv does):

    - `Env(config, scene=cell)`: a **live** env on the cell's scene (no episodes drawn, never
      reset; `line` is the scene), whose controller `ctl` (a ScriptedTending, like
      environments/insertion.InsertionController) steps the cell's physics and calls, when set,
      `on_step()` after each 50 ms control step, `on_physics()` after each 2 ms physics step and
      `governor(q_cmd)` on the arm's command (control/speed_limit.py);
    - `begin_live(**handover, q_cmd, grip, seed)`: the episode's start from the cell as it is
      (the same start code as the env's own `reset` after its `setup`), the sensors' noise seeded
      by `seed`; returns the first observation;
    - `step(action)`: gymnasium's step; at the end `info["outcome"]` (or `outcome()`): at least
      "success", "failure" (None or a reason), "steps", "time_s", and `info["stats"]` (or
      `stats`), e.g. "peak_force";
    - `end_live()`: its watches off (the arm's command `ctl.q_cmd` and `ctl.grip` are the cell's
      to take back)."""
    line: object
    ctl: object

    def begin_live(self, *args, **kwargs) -> np.ndarray: ...

    def step(self, action): ...

    def outcome(self) -> dict: ...

    def end_live(self) -> None: ...


class LiveActor:
    """A trained skill in its slot, run through **its environment, live on the cell's scene**
    (see the module's docstring). Subclasses name the skill (`skill`, its env task `task`), say
    how the cell hands over (`begin`), and keep the slot's contract (`hand_back`).

    `run`: "run:<path>[@final|@best]" (without "@": the final checkpoint, as the locks name it).
    `act`, `config`: the policy (obs -> action) and env config to use instead of the run's
    (tests). `env_factory(config, ctl)`: builds the live env instead of the skill's env class
    (tests, stand-ins). `trace`: set to a list to record every step's (observation, action).

    `learned` (v4.4): True, the slot's learned skill; False for a baseline arm that runs a
    trained policy but is no learned skill of the release (ZoBaselinePlace; `is_learned`)."""
    skill = ""
    task: str | None = None
    also: tuple[str, ...] = ()             # other env tasks whose runs the slot takes
    _run_task: str | None = None           # the run's own task, once its config is read
    learned = True

    def __init__(self, run: str, act: Callable | None = None, config=None,
                 env_factory: Callable | None = None) -> None:
        spec = run[4:] if run.startswith("run:") else run
        path, _, which = spec.partition("@")
        self.spec = f"{path}@{which or 'final'}"
        self.name = f"run:{self.spec}"
        self._act, self._config, self._env = act, config, None
        self._env_factory = env_factory
        self.trace: list | None = None

    @property
    def run_dir(self) -> str:
        return self.spec.partition("@")[0]

    # --- the env ---------------------------------------------------------------------------
    def env_config(self):
        """The run's own env config as evaluated: its env_config.yaml read with the config class
        of its task (config.yaml), `for_evaluation()` where the config has one."""
        import yaml

        from polypanda.config import from_dict
        from polypanda.environments.tasks import task_spec
        run = Path(self.run_dir)
        task = yaml.safe_load((run / "config.yaml").read_text())["task"]
        if self.task is not None and task != self.task and task not in self.also:
            raise ValueError(f"{run}: a {task!r} run, not the {self.skill} skill's {self.task!r}")
        self._run_task = task
        cfg = from_dict(task_spec(task).config_cls,
                        yaml.safe_load((run / "env_config.yaml").read_text()))
        return cfg.for_evaluation() if hasattr(cfg, "for_evaluation") else cfg

    def env_cls(self) -> type:
        from polypanda.environments.tasks import TASKS
        if self.task not in TASKS:
            raise NotImplementedError(
                f"the {self.skill} skill's environment ({self.task!r}) is not built yet "
                "(docs/v4_2_actors.md says what it must provide)")
        return TASKS[self._run_task or self.task].env_cls

    def make_env(self, config, ctl):
        if self._env_factory is not None:
            return self._env_factory(config, ctl)
        return self.env_cls()(config, scene=ctl.cell)

    def load_policy(self) -> Callable:
        from polypanda.evaluation.policies import load_run_policy
        return load_run_policy(self.spec, deterministic=True)

    def env(self, ctl):
        """The live env on the controller's cell (built on first use, and for a new cell)."""
        if self._env is None or self._env.line is not ctl.cell:
            if self._config is None and self._env_factory is None:
                self._config = self.env_config()
            if self._act is None:
                self._act = self.load_policy()
            self._env = self.make_env(self._config, ctl)
        return self._env

    # --- running it ------------------------------------------------------------------------
    def stream(self, ctl) -> np.random.Generator:
        """The skill's own random stream on the controller (its env's sensors' noise)."""
        f = getattr(ctl, "skill_stream", None)
        return f(self.skill) if f is not None else ctl.skill_rng

    def begin(self, env, ctl, seed: int, **job) -> np.ndarray:
        """The hand-over: the env's live start from the cell as it is (subclasses add what the
        skill is told)."""
        return env.begin_live(**job, q_cmd=ctl.q_cmd, grip=ctl.grip, seed=seed)

    def run(self, ctl, **job) -> tuple[dict, dict, object]:
        """One episode of the skill's env, live: the cell's tick (and physics hook and speed
        governor) installed on the env's controller, the start (`begin`, seeded from the skill's
        stream), the policy stepped to the episode's end, then the env's watches off and the
        arm's command and grip back to the cell's controller. Returns (the env's outcome, its
        stats, the env)."""
        env = self.env(ctl)
        ectl = env.ctl
        own = ectl is not ctl                  # (an env-less stand-in steps the cell's own)
        saved = (ectl.on_step, getattr(ectl, "on_physics", None), getattr(ectl, "governor", None))
        ectl.on_step = ctl._tick               # the rest of the cell runs on meanwhile
        if own:
            if hasattr(ectl, "on_physics"):
                ectl.on_physics = getattr(ctl, "physics_hook", None)
            if hasattr(ectl, "governor"):
                ectl.governor = getattr(ctl, "governor", None)
        info: dict = {}
        try:
            obs = self.begin(env, ctl, seed=int(self.stream(ctl).integers(2**31)), **job)
            while True:
                a = self._act(obs)
                if self.trace is not None:
                    self.trace.append((obs.copy(), np.array(a, dtype=float)))
                obs, _, terminated, truncated, info = env.step(a)
                if terminated or truncated:
                    break
            out = info.get("outcome") or env.outcome()
        finally:
            env.end_live()
            ectl.on_step = saved[0]
            if own:
                if hasattr(ectl, "on_physics"):
                    ectl.on_physics = saved[1]
                if hasattr(ectl, "governor"):
                    ectl.governor = saved[2]
                ctl.q_cmd, ctl.grip = ectl.q_cmd.copy(), ectl.grip
                ctl.ik_failures += ectl.ik_failures
        return out, info.get("stats", getattr(env, "stats", {})), env

    def gripping(self, ctl, part, seen):
        """Around a learned grip's run (PolicyPick, PolicyUnload; 2026-12-10): each grip of
        `part` records the cell's in-hand belief as a scripted grasp does
        (TestCellController.grip_aim, `grasped`), from the same information: the cell's camera
        estimate `seen` the actor was handed (None, with the cell's sensing "truth": the env's
        own estimate, which it aims by; no belief is read then). The part's old belief is
        dropped first. A controller without beliefs: nothing."""
        f = getattr(ctl, "grip_aim", None)
        if f is None:
            return nullcontext()
        env = self.env(ctl)
        return f(part, lambda: seen if seen is not None else getattr(env, "seen", None))

    @staticmethod
    def judged(out: dict, stats: dict, keys=()) -> dict:
        """The env's own judgement, for the record ("skill")."""
        rec = {"success": bool(out["success"]), "failure": out.get("failure"),
               "steps": int(out["steps"]), "time_s": out["time_s"]}
        if "peak_force" in stats:
            rec["peak_force"] = round(float(stats["peak_force"]), 2)
        for k in keys:
            if k in out:
                rec[k] = out[k]
        return rec

    # --- the hand-back (the slot's contract, after) -------------------------------------------
    @staticmethod
    def rise(ctl, rec: dict) -> None:
        """The hand straight up to the carry height if the actor left it commanded below it
        (its yaw kept)."""
        from polypanda.control.ik import closing_yaw
        tcp, R = commanded_tcp(ctl)
        if tcp[2] < ctl.config.carry_height - 0.01:
            ctl.vertical(tcp[:2].copy(), ctl.config.carry_height, closing_yaw(R))
            rec.setdefault("hand_back", []).append("rose")

    @staticmethod
    def let_go(ctl, part, rec: dict) -> None:
        """A module still held is let go where it is (counted `released_by_slot`)."""
        if ctl.cell.attached(part):
            rec["released_by_slot"] = True
            ctl.cell.detach(part)
            ctl.grip = GRIPPER_OPEN
            ctl.step(ctl.config.grip_steps)

    @staticmethod
    def carry(ctl, rec: dict, wrist: bool = True) -> None:
        """Into the carry posture (straight up first), unless the arm is in it."""
        if not in_carry_posture(ctl, wrist):
            ctl.to_carry()
            rec.setdefault("hand_back", []).append("carry")


class PolicyPick(LiveActor):
    """**A learned pick** in the pick slot ("run:<path>[@final]"), its env live on the cell
    (environments/cell_pick.CellPickEnv). Hand-over: begin_live(part, tester, seen, belief,
    q_cmd, grip, seed): the module on the belt, the tester it is for (the keyed grasp's rule: the
    policy is told which face carries the key), the cell's camera estimate of the module (`seen`:
    `ctl.seen(part)`, drawn as the scripted pick draws it; None with the cell's sensing "truth":
    then the env's own camera, from the skill's stream) and the cell's belief of the tester (the
    keyed grasp's rule reads it). (v4.2 pick env: `seen` and `belief` handed over.)"""
    skill, task = "pick", SKILL_TASKS["pick"]

    def pick(self, ctl, part, tester, again=False) -> dict:
        seen = ctl.seen(part) if hasattr(ctl, "seen") else None
        belief = ctl.beliefs.get(tester) if tester is not None else None
        with self.gripping(ctl, part, seen):
            out, st, _ = self.run(ctl, part=part, tester=tester, seen=seen, belief=belief)
        rec = {"skill": self.judged(out, st, ("offset_mm", "right_way"))}
        self.hand_back(ctl, part, rec)
        return rec

    def hand_back(self, ctl, part, rec: dict) -> None:
        self.rise(ctl, rec)
        if ctl.cell.attached(part):
            self.carry(ctl, rec)


class PolicyUnload(LiveActor):
    """**A learned unload** in the unload slot, its env live on the cell (the insertion's env in
    reverse: docs/v4_2_plan.md 4.3). Hand-over: begin_live(part, tester, belief, seen, q_cmd,
    grip, seed): the module in tester `tester`'s nest, the cell's camera belief of the tester,
    its estimate of the module (`seen`, the scripts' option; None: the env's own sensing)."""
    skill, task = "unload", SKILL_TASKS["unload"]
    also = ("cell_unload_window",)         # (the next version's draft: three more inputs)

    def unload(self, ctl, part, tester, pull=None, seen=None) -> dict:
        with self.gripping(ctl, part, seen):
            out, st, _ = self.run(ctl, part=part, tester=tester, belief=ctl.beliefs[tester],
                                  seen=seen)
        rec = {"pull": self.name, "skill": self.judged(out, st, ("tilt_deg",))}
        self.hand_back(ctl, part, rec)
        return rec

    def hand_back(self, ctl, part, rec: dict) -> None:
        self.rise(ctl, rec)
        if ctl.cell.attached(part):
            self.carry(ctl, rec)


class PolicyPresent(LiveActor):
    """**A learned presentation** in the present slot, its env live on the cell
    (environments/cell_present.CellPresentEnv). The robot is driven to the vision station's stop
    first (the rail stays a motion command: docs/v4_2_plan.md section 1); hand-over:
    begin_live(part, belief, q_cmd, grip, seed). v4.2 (environments/cell_present.py) also hands
    over `belief`: the cell's belief of the module's place in the hand (its grasp's, with
    realistic sensing; None: the env takes the truth, as the cell's own presentation then does).
    The env takes its own image at the end of its episode (the cell's capture wait, then its
    judgement: "skill"); the cell's own image follows as for any actor."""
    skill, task = "present", SKILL_TASKS["present"]

    def begin(self, env, ctl, seed: int, **job) -> np.ndarray:
        """The hand-over (hook: `PolicyPresent.begin`): LiveActor's, plus the cell's in-hand
        belief."""
        f = getattr(ctl, "belief_in_hand", None)
        belief = None if f is None else f(job["part"])
        return env.begin_live(**job, belief=belief, q_cmd=ctl.q_cmd, grip=ctl.grip, seed=seed)

    def present(self, ctl, part) -> dict:
        ctl.drive_to(ctl.cell.cell_config.vision.stop)
        out, st, _ = self.run(ctl, part=part)
        rec = {"skill": self.judged(out, st, ("label_seen", "premise", "capture_speed"))}
        self.rise(ctl, rec)
        return {"turn": float(ctl.carry[6] - ctl.q_cmd[6]), "front_held": front_held(ctl, part),
                **rec}


@dataclass(frozen=True)
class PlaceClamp:
    """Which axes of the in-hand belief the learned place's hand-over clips to its pool's range
    (v4.4 plumbing, docs/v4_4_code_notes.md; NOT pre-registered). `x` (along the pads) and `z`
    (along the fingers): clipped to the min/max of that axis over `pool` (None: the place's own
    training pool, `PolicyPlace.training_pool`), or off (passed unclamped). The default is
    v4.2's clamp exactly (docs/v4_2_cell.md section 14): x clipped, z off, the training pool.

    `zo` ("Zo", the user's design (ii) for v4.4, 2026-12-12): z clipped to its min/max over the
    pool in the place POLICY'S INPUT only (the live env's observation, CellPlaceEnv
    .observed_belief); the belief handed over, which the env's release interlock reads, keeps its
    z. `z` instead clips the handed belief, so the interlock too (the probe's Zc, which cost seed
    2 its seating: docs/future_place_tolerance.md 5.2); the two are exclusive. Off by default."""
    x: bool = True
    z: bool = False
    pool: str | None = None
    zo: bool = False

    def __post_init__(self) -> None:
        if self.z and self.zo:
            raise ValueError("place clamp: z (the handed belief, so the release interlock too) "
                             "and zo (the policy's input only) are exclusive")

    @classmethod
    def parse(cls, axes: str, pool: str | None = None) -> PlaceClamp:
        """From a config or CLI value: "x" (v4.2's), "z", "xz" or "none" (unclamped); v4.4:
        "x+zo" (x as v4.2's, z in the policy's input only) or "zo" (z in the input alone)."""
        if axes == "none":
            return cls(x=False, z=False, pool=pool)
        base, plus, extra = axes.partition("+")
        if axes == "zo":
            base, extra = "", "zo"
        elif plus and (extra != "zo" or not base):
            base = "?"
        zo = extra == "zo"
        if ((not base and not zo) or set(base) - {"x", "z"} or len(set(base)) != len(base)
                or (zo and "z" in base)):
            raise ValueError(f"place clamp axes {axes!r}: x, z, xz, none, x+zo or zo")
        return cls(x="x" in base, z="z" in base, pool=pool, zo=zo)

    @property
    def axes(self) -> str:
        """The clamp as `parse` takes it."""
        s = ("x" if self.x else "") + ("z" if self.z else "")
        if self.zo:
            return f"{s}+zo" if s else "zo"
        return s or "none"


class PolicyPlace(LiveActor):
    """**A learned place** in the place slot, its env live on the cell (the insertion's env
    pointed at a pocket: docs/v4_2_plan.md 4.1). Hand-over: begin_live(part, target, q_cmd,
    grip, seed): the target (PlaceActor's: where, the pocket, its centre and floor; the
    pocket's estimate is the env's sensing). v4.2 (environments/cell_place.py) also hands over
    `belief`: the cell's belief of the module's place in the hand (its grasp's, with realistic
    sensing; None: the env takes the truth, as the cell's own place then does).

    `clamp` (v4.4 plumbing): the belief's clamp per axis (`PlaceClamp`; default v4.2's), and
    the Zo input clamp (`PlaceClamp.zo`, `input_clamp`; default off)."""
    skill, task = "place", SKILL_TASKS["place"]

    def __init__(self, run: str, act: Callable | None = None, config=None,
                 env_factory: Callable | None = None, clamp: PlaceClamp | None = None) -> None:
        super().__init__(run, act=act, config=config, env_factory=env_factory)
        self.clamp = PlaceClamp() if clamp is None else clamp

    def begin(self, env, ctl, seed: int, **job) -> np.ndarray:
        """The hand-over (hook: `PolicyPlace.begin`): LiveActor's, plus the cell's in-hand
        belief, its x (along the pads) clamped to the place's training range (`clamp_belief`;
        2026-12-10, docs/v4_2_cell.md section 14)."""
        f = getattr(ctl, "belief_in_hand", None)
        belief = None if f is None else f(job["part"])
        belief = self.clamp_belief(belief)
        self.input_clamp(env)
        return env.begin_live(**job, belief=belief, q_cmd=ctl.q_cmd, grip=ctl.grip, seed=seed)

    def input_clamp(self, env) -> None:
        """The Zo input clamp (`self.clamp.zo`; v4.4, the user's design (ii)): the live env's
        observation clips z to the min/max of z over the clamp's pool (by default the place's
        training pool), `CellPlaceEnv.obs_z_range`; the belief handed over (`begin`), which the
        env's release interlock reads, keeps its z. Off (the default): the env is not touched.
        Refused: an env without the input clamp, or one already clipping to another range (a
        run trained with `obs_z_clamp_pool` on another pool)."""
        if not self.clamp.zo:
            return
        if not hasattr(env, "obs_z_range"):
            raise ValueError("the Zo input clamp needs a place env with an observation clamp "
                             f"(obs_z_range), not {type(env).__name__}")
        pool = self.clamp.pool or self.training_pool()
        zr = place_clamp_range(pool, 2)
        if env.obs_z_range is not None and tuple(env.obs_z_range) != zr:
            raise ValueError(f"the place env already clips z to {env.obs_z_range}; the clamp's "
                             f"pool {pool} gives {zr}")
        env.obs_z_range = zr

    def clamp_belief(self, belief):
        """The cell's in-hand belief as the learned place is handed it (the input clamp, model C
        of docs/v4_2_cell.md section 13, approved for the cell 2026-12-10, section 14): its x,
        along the finger pads, clipped to the range of the beliefs the place was trained on (the
        min and max over its training pool, `place_clamp_range`); its y, z and rib as they are.
        Inside the range it is the belief itself, unchanged; None (no belief: sensing "truth")
        stays None. Only the learned place's hand-over: the cell's belief, the scripted place,
        the slot's set-down and the hand-off error reading are not touched.

        v4.4 plumbing: `self.clamp` names the axes (x and/or z, each to its own min/max over the
        pool, or neither: the belief unclamped) and the pool; the default is the above."""
        if belief is None:
            return None
        axes = [k for k, on in ((0, self.clamp.x), (2, self.clamp.z)) if on]
        if not axes:
            return belief
        pool = self.clamp.pool or self.training_pool()
        offset = None
        for k in axes:
            lo, hi = place_clamp_range(pool) if k == 0 else place_clamp_range(pool, k)
            v = float(belief.offset[k])
            if lo <= v <= hi:
                continue
            if offset is None:
                offset = np.array(belief.offset, dtype=float)
            offset[k] = lo if v < lo else hi
        if offset is None:
            return belief
        from polypanda.control.sensing import InHand
        return InHand(offset, belief.rib)

    def training_pool(self) -> str:
        """The hand-off pool the place was trained on: its run's env config's
        `variation.handoff_pool` (every locked seed's: PLACE_CLAMP_POOL); a stand-in config
        naming none: PLACE_CLAMP_POOL."""
        if self._config is None and self._env_factory is None:
            self._config = self.env_config()
        var = getattr(self._config, "variation", None)
        return str(getattr(var, "handoff_pool", None) or PLACE_CLAMP_POOL)

    def place(self, ctl, part, target) -> dict:
        out, st, _ = self.run(ctl, part=part, target=target)
        rec = {"skill": self.judged(out, st)}
        self.rise(ctl, rec)         # (a module still held: the slot sets it down, PlaceActor)
        if not ctl.cell.attached(part):
            # the hand empty: back into the carry posture, as every scripted place ends
            # (place_at, tray_place: to_carry), so the next job (the pick: its contract's
            # "carry posture") starts where its skill was trained; the episode ends over the
            # pocket, the wrist turned (dev stage 2026-12-13, docs/v4_2_cell.md)
            self.carry(ctl, rec)
        return rec


BASELINE_ZO = "baseline-zo:"      # the (iii) arm's spec prefix: "baseline-zo:run:<path>[@final]"


class ZoBaselinePlace(PolicyPlace):
    """**v4.4's (iii) baseline arm** (the user, 2026-12-12): the LOCKED v4.2 place, unchanged
    and never retrained, run with the Zo input clamp: z in its observation clipped to its own
    training pool's z range (probes/place_zclamp_reading.py's Zo, 9f79be6), x clipped as v4.2's,
    the release interlock reading the unclipped belief. A no-training baseline, never a learned
    skill: `learned` is False, its name is "baseline-zo:run:<path>@final", its `label` says
    baseline, and evaluation/test_cell.skill_record records it without a "run" (so no lock check,
    leave-one-out rule or report counts it as learned). `make_slot("place",
    "baseline-zo:run:<path>[@final]")` builds it. Its run must be a locked v4.2 place
    (configs/cell_locks.yaml) whose env was trained without an input clamp."""
    learned = False
    label = "baseline (no training): the locked v4.2 place with the Zo input clamp"

    def __init__(self, run: str, act: Callable | None = None, config=None,
                 env_factory: Callable | None = None, pool: str | None = None) -> None:
        super().__init__(run.removeprefix(BASELINE_ZO), act=act, config=config,
                         env_factory=env_factory,
                         clamp=PlaceClamp(x=True, z=False, pool=pool, zo=True))
        self.name = BASELINE_ZO + self.name

    def env_config(self):
        """The run's env config (LiveActor's), refused unless the run is a locked v4.2 place
        (`locked_place_seed`) trained without an input clamp."""
        locked_place_seed(self.spec)
        cfg = super().env_config()
        if getattr(cfg, "obs_z_clamp_pool", None) is not None:
            raise ValueError(f"{self.run_dir}: trained with an input clamp (obs_z_clamp_pool): "
                             "not the locked v4.2 place the (iii) arm runs")
        return cfg


def locked_place_seed(spec: str) -> int:
    """The training seed whose locked v4.2 place `spec` ("[run:]<path>[@final]") is
    (configs/cell_locks.yaml's place), or ValueError."""
    from polypanda.evaluation.test_cell import LOCK_TABLE
    lock = LOCK_TABLE["place"]
    path, _, which = spec.removeprefix("run:").partition("@")
    for seed in lock["seeds"]:
        lpath, _, lwhich = lock["run"].format(seed=seed).partition("@")
        if Path(path) == Path(lpath) and (which or "final") == (lwhich or "final"):
            return int(seed)
    raise ValueError(f"{spec}: not a locked v4.2 place ({lock['run']}, seeds "
                     f"{sorted(lock['seeds'])}); the (iii) arm runs only those")


def is_learned(actor) -> bool:
    """Whether a slot's actor (the actor, or its spec as `make_slot` takes it) is a learned
    skill, which a report may call learned: "run:<path>..." or an actor whose `learned` is True.
    A script and a baseline arm ("baseline-zo:...", ZoBaselinePlace) are not."""
    if isinstance(actor, str):
        return actor.startswith("run:")
    return bool(getattr(actor, "learned", False))


def actor_label(actor) -> str:
    """A slot's actor as a report labels it: "learned: <name>", "<baseline label>: <name>" or
    "script: <name>" (never "learned" for a baseline arm)."""
    name = actor if isinstance(actor, str) else getattr(actor, "name", type(actor).__name__)
    if str(name).startswith(BASELINE_ZO):
        return f"{ZoBaselinePlace.label}: {name}"
    return f"{'learned' if is_learned(actor) else 'script'}: {name}"


# (2026-12-10) the locked place's training pool, the source of its input clamp's range (section 13
# of docs/v4_2_cell.md pre-registered it: every locked seed's env_config names it)
PLACE_CLAMP_POOL = "data/handoff/cell_place_handoffs_train_v2.json"


@cache
def place_clamp_range(pool: str = PLACE_CLAMP_POOL, axis: int = 0) -> tuple[float, float]:
    """The min and max (m) of the in-hand belief's x (along the pads) over a place training pool
    (environments/cell_place.load_handoffs: `belief_offset`), read from the file itself.
    `axis` (v4.4 plumbing): 2 for z (along the fingers); the default 0 is x, as v4.2's."""
    from polypanda.environments.cell_place import load_handoffs
    if axis not in (0, 2):
        raise ValueError(f"axis {axis}: 0 (x, along the pads) or 2 (z, along the fingers)")
    x = [float(h["belief_offset"][axis]) for h in load_handoffs(pool)]
    return min(x), max(x)


POLICIES = {"pick": PolicyPick, "unload": PolicyUnload, "present": PolicyPresent,
            "place": PolicyPlace}


# --- stand-ins: the plumbing exercised before the skills' envs exist ------------------------------
SCRIPTS = {"pick": ScriptedPick, "unload": ScriptedUnload, "present": ScriptedPresent,
           "place": ScriptedPlace}
_SCRIPT_CALL = {"pick": "pick", "unload": "unload", "present": "present", "place": "place"}


class ScriptStandInEnv:
    """An env-less stand-in for a skill's live env (`LiveEnv`): its controller is the cell's own
    (`ctl`); `begin_live` takes the hand-over; each step either waits one control step (action
    0: the cell ticks on) or runs the slot's script (action 1, `SCRIPTS[slot]`) and ends the
    episode, judged by the slot's own outcome (held after a pick, an unload or a presentation;
    let go after a place). The observation is the hand's position, whether the module is held,
    and the steps so far."""

    def __init__(self, slot: str, ctl, horizon: int = 200, script=None) -> None:
        """`script`: the job's actor (default the slot's script, `SCRIPTS`)."""
        self.slot, self.ctl, self.line, self.horizon = slot, ctl, ctl.cell, horizon
        if script is None:
            script = SCRIPTS[slot]() if slot != "unload" else ScriptedUnload(ctl.pull)
        self.script = script
        self.stats: dict = {}

    def begin_live(self, seed: int, q_cmd=None, grip=None, **job) -> np.ndarray:
        self.job, self.result = job, None
        self.rng = np.random.default_rng(seed)
        self.t0, self.steps = self.ctl.now, 0
        return self.observation()

    def observation(self) -> np.ndarray:
        held = float(self.ctl.cell.attached(self.job["part"]))
        return np.array([*_tcp(self.ctl), held, float(self.steps)])

    def outcome(self) -> dict:
        held = self.ctl.cell.attached(self.job["part"])
        ok = (not held) if self.slot == "place" else held
        return {"success": bool(ok and self.result is not None),
                "failure": None if ok else "outcome", "steps": self.steps,
                "time_s": round(self.ctl.now - self.t0, 2), "script": self.result}

    def step(self, action):
        self.steps += 1
        done = False
        if float(np.asarray(action).ravel()[0]) > 0.5:
            job = {k: v for k, v in self.job.items() if k != "belief"}
            self.result = getattr(self.script, _SCRIPT_CALL[self.slot])(self.ctl, **job)
            done = True
        else:
            self.ctl.step()
        trunc = not done and self.steps >= self.horizon
        info = {"outcome": self.outcome()} if done or trunc else {}
        return self.observation(), 0.0, done, trunc, info

    def end_live(self) -> None:
        pass


def standin_policy(wait: int = 0) -> Callable:
    """The stand-in's policy: wait `wait` control steps, then do the job."""
    return lambda obs: np.array([1.0 if obs[-1] >= wait else 0.0])


class _StandIn:
    """Mixin: the LiveActor of a slot with the env-less stand-in env and policy."""

    def __init__(self, slot: str, wait: int = 0) -> None:
        super().__init__(f"run:standin_{slot}", act=standin_policy(wait),
                         env_factory=lambda config, ctl: ScriptStandInEnv(slot, ctl))

    def begin(self, env, ctl, seed: int, **job) -> np.ndarray:
        return env.begin_live(seed, **job)


class StandInPick(_StandIn, PolicyPick):
    def __init__(self, wait: int = 0) -> None:
        super().__init__("pick", wait)

    def pick(self, ctl, part, tester, again=False) -> dict:
        out, st, _ = self.run(ctl, part=part, tester=tester, again=again)
        rec = {"skill": self.judged(out, st)}
        self.hand_back(ctl, part, rec)
        return rec


class StandInUnload(_StandIn, PolicyUnload):
    def __init__(self, wait: int = 0) -> None:
        super().__init__("unload", wait)

    def unload(self, ctl, part, tester, pull=None, seen=None) -> dict:
        out, st, _ = self.run(ctl, part=part, tester=tester, belief=ctl.beliefs[tester],
                              pull=pull, seen=seen)
        rec = {"pull": self.name, "skill": self.judged(out, st)}
        self.hand_back(ctl, part, rec)
        return rec


class StandInPresent(_StandIn, PolicyPresent):
    def __init__(self, wait: int = 0) -> None:
        super().__init__("present", wait)

    def present(self, ctl, part) -> dict:
        out, st, _ = self.run(ctl, part=part)
        rec = {"skill": self.judged(out, st)}
        self.rise(ctl, rec)
        got = out.get("script") or {}
        return {"turn": got.get("turn", float(ctl.carry[6] - ctl.q_cmd[6])),
                "front_held": got.get("front_held", front_held(ctl, part)), **rec}


class StandInPlace(_StandIn, PolicyPlace):
    def __init__(self, wait: int = 0) -> None:
        super().__init__("place", wait)


STANDINS = {"pick": StandInPick, "unload": StandInUnload, "present": StandInPresent,
            "place": StandInPlace}


def standin(slot: str, wait: int = 0) -> LiveActor:
    """The stand-in learned actor of a new slot (`wait` control steps before the job)."""
    return STANDINS[slot](wait)


# --- by name -------------------------------------------------------------------------------------
def make_slot(slot: str, spec=None):
    """A new slot's actor from its name: None or "script" (today's script; for the unload also
    "compliant", the compliant pull), "run:<path>[@final]" (the learned skill), or the actor.
    v4.4: the place slot's "baseline-zo:run:<path>[@final]", the (iii) baseline arm (the locked
    v4.2 place with the Zo input clamp, not learned: ZoBaselinePlace)."""
    if slot not in NEW_SLOTS:
        raise ValueError(f"slot must be one of {NEW_SLOTS}, not {slot!r}")
    if spec is None:
        spec = SCRIPT
    if not isinstance(spec, str):
        return spec
    if spec.startswith(BASELINE_ZO):
        if slot != "place":
            raise ValueError(f"{spec!r}: the Zo baseline is the place slot's, not the {slot}'s")
        return ZoBaselinePlace(spec)
    if spec.startswith("run:"):
        return POLICIES[slot](spec)
    if slot == "unload":
        return ScriptedUnload(spec)
    if spec == SCRIPT:
        return SCRIPTS[slot]()
    raise ValueError(f"unknown {slot} actor {spec!r} (\"script\", \"run:<path>[@final]\", or an "
                     "actor)")
