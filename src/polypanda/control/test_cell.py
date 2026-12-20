"""v4.1: the scripted controller of the electronics test cell (docs/v4_1_plan.md, section 1;
simulation/test_cell.py has the cell).

Per module: pick it from the conveyor (after the barcode scan over the pick point), drive to a
tester, load it into the nest, close the tester (the test starts by itself: Machine's interlock),
and serve the other testers while it runs; when its test ends, open the tester, unload the
module, **present it to the vision camera on the way** (`present`: carried to the vision
station, the wrist turned so the module's front looks at the camera, a brief stop, on: no
set-down), and sort it: **PASS tray** if the test passed and the camera saw no defect, **FAIL
bin** otherwise. A module the scanner cannot read goes straight to the FAIL bin, untested.
A module the robot could not get tested goes to the **REWORK tray**, not judged ("not tested":
`rework_reason`): one that would not seat in the nest after its retries ("not_seated"), one
knocked out of its seat between the insertion and the test's start ("not_running"), one whose
test was aborted (lid opened or module unseated while running: "test_aborted") or that has no
result ("no_result"), or one that passed its test but whose front a finger covered at the camera
("not_inspected"; it does not happen with a module taken out of a keyed nest, which is held
across its rib's face). These measure the cell's handling, not the module: they are neither
passed nor rejected (an operator takes them for a retest). One stuck in the nest is cleared by
an operator (counted, not sorted). Every FAIL has its reason (ModuleRecord.reject_reason).

**Serving testers.** The robot has one gripper and opens doors with an empty hand, so a tester is
served in one visit: open it; if it holds a tested module, unload it, inspect and sort it; fetch
the next module from the conveyor; load it; close. The tester stands open, empty, while the robot
inspects, sorts and fetches (a dual gripper or a buffer nest would avoid that; not in v4.1).
**Which tester next:** of the testers that need the robot (test finished, or empty while modules
remain), the one that has waited longest: the one whose test finished first (empty testers count
from when they became empty; at the start of a shift A, then B, then C). If none needs it, the
robot waits at the tester that will finish first. Faulted testers (a test aborted: lid opened or
module unseated while running) are served the same way, the module going to the REWORK tray; a
tester whose door fails twice in a row is taken out of the shift (blocked), and a module shut in
a tester that will not open is cleared by an operator first ("door would not open").

**Actor slots, where learned skills plug in** (everything else is scripted in v4.1):
- the **door** (`door`, a `DoorActor`): opens and closes a lid or drawer tester by its handle.
  `EnvDoor` runs a v4.0 door actor through DoorEnv on the tester, from the hand-over `handover`
  (as evaluation/line_door: "door_start" lowers the hand to the door skill's trained start height
  over the believed nest first): the scripts "feel_v2", "feel", "camera", "nominal", the
  privileged "expert", or a trained policy "run:<path>[@final]" (**the learned door**). `LineDoor`
  is the line's own scripted lid move (ScriptedTending.move_lid with the camera's belief; lids
  only). A string names one of these (`make_door`). Pneumatic testers do not use the slot: the
  cell signals them (Machine.request_open / request_close, track B). An opened drawer is held at
  its open stop by its index pin (Machine.index_open, withdrawn before it is closed): on a free
  slide any push on the nest moves it.
- the **insertion** (`insertion`, an `InsertionActor`): seats the held module in the tester's
  nest. The placeholder is `StraightDown` (ScriptedTending.load: the cell's closed-loop place,
  straight down where the camera puts the nest, the key turned to the slot); the straight-down and
  force-guided search scripts of control/scripted_insertion.py and **the learned insertion** go
  here. An insertion with the call `insert(ctl, part, xy, yaw)` (a `PoseInsertion`, as
  SearchInsertion on main) goes in through `NestInsertion`, which aims it (`aim`: the believed
  nest, the wrist turned so the key meets the slot) and, at a drawer, whose nest stands on its
  tray, presents it heights from the nest's floor (`_NestFrame`: the frozen search is written for
  nests on the bench). **The learned insertion** is `PolicyInsertion` ("run:<path>[@final]"): the
  trained policy acting through a live InsertionEnv on the cell's own scene, so its start, its
  observation and its action layer are the env's own code (docs/insertion_env.md, "In the test
  cell"). `make_insertion` names them.
- v4.2's four (control/cell_actors.py, docs/v4_2_actors.md): the **pick** (`pick`: off the
  conveyor, keyed), the **unload** (`unload`: out of a tester's nest; every unload of a nest
  goes through it), the **presentation** (`present`: to the vision camera) and the **place**
  (`place`: the sort into a tray pocket or the FAIL bin). Each defaults to today's script, takes
  "run:<path>[@final]" for a learned skill (a `LiveActor`, as PolicyInsertion now is), or an
  actor; each job is recorded per slot (ModuleRecord.picks, unloads, presents, places, with
  `inserts`). The shared speed limits (control/speed_limit.py, `speed_limit`) bind every actor.
Every door move is logged (`door_log`: tester, command, the controller's check of the outcome,
the actor's record; for an EnvDoor the hand-over in the door skill's wide-start terms,
`handover_pose`).
**Reaching into a tester.** The hand (about 200 x 65 mm) passes a lid's opening lengthwise, its
fingers closing along the tester's x, but reaches into a drawer with them closing across it
(MachineConfig.hand_axis): lengthwise it would reach over the drawer's front plate and into the
box. Loading (the keyed turn) and unloading (ScriptedTending.unload with the tester) follow it.
The contracts are in the two Protocols' docstrings. The controller judges every result itself
(Machine.lid and latched for a door, Machine.in_pocket for a seat), measures the peak force on
the nest during an insertion, and retries: `door_attempts` per door move, `insert_attempts` per
module (the nest measured again each time).

**What the controller knows.** It never reads a module's hidden truth: only the tester's result
signal (TestCell.tester_result), the two cameras' noisy images (perception/inspection.py; a
module the scanner does not read is scanned once more before it is rejected), and its belief
about each tester: `nest_belief="camera"` (default) measures the tester with v4.0's camera error
(1 mm per axis, 0.5 deg) on arrival and before each insertion; "true" uses the truth (an oracle,
for tests and an upper bound). The EnvDoor actors do their own sensing, as in v4.0.

Everything is timed in simulated seconds and logged: the testers' states over time (`timeline`,
for a dashboard), the robot's activities (`activities`), and one record per module (`records`).
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol

import mujoco
import numpy as np

from polypanda.control.cell_actors import (
    NEW_SLOTS,
    SKILL_STREAMS,
    LiveActor,
    check_contract,
    hand_speed,
    make_slot,
    offset_in_hand,
    set_down_held,
)
from polypanda.control.extraction import PULLS, CompliantPullConfig, NestForceWatch
from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.control.scripted_cell import CUBE_HEIGHT, CellControllerConfig
from polypanda.control.scripted_tending import Belief, NoKeyTurn, ScriptedTending, true_belief
from polypanda.control.sensing import (
    SENSING,
    CameraModel,
    InHand,
    believed_rib,
    in_hand_from_grasp,
    in_hand_truth,
)
from polypanda.control.tray_place import (
    Pocket,
    TrayForceWatch,
    TrayPlaceConfig,
    place_in_pocket,
    tray_camera,
)
from polypanda.environments.grasp import GRIPPER_OPEN
from polypanda.perception.inspection import NOISE, ImagingNoise, Inspection, inspect
from polypanda.simulation.machine import DONE, EMPTY, FAULT, RUNNING, rib_geom
from polypanda.simulation.machine_variation import needed_opening
from polypanda.simulation.scenes import CubeIndices, cube_yaw
from polypanda.simulation.test_cell import Station, TestCell

DOOR_SCRIPTS = ("feel_v2", "feel", "camera", "nominal", "expert")
LINE_DOOR = "line_camera"
HANDOVERS = ("carry", "door_start")
SCHEDULERS = ("lw", "svf", "policy")   # longest waiting (v4.1), shortest visit first (v4.3),
                                       # a pluggable one (v4.3: control/cell_scheduler.py)
# the cell's force watches on the insertion and the tray place (TestCellController
# `force_watch`): v4.1's (the insertion's nest force at the 50 ms control steps; the tray force
# only inside the scripted tray place), or the 2 ms watches on every insertion and every tray
# place, whatever actor does the job (v4.2 cell, docs/v4_2_cell.md decisions 5 and 6), with the
# v4.2 cell's other evaluation-only reading, each place hand-off's in-hand belief error (7b)
FORCE_WATCHES = ("v4.1", "2ms")
CAMERA_XY, CAMERA_Z, CAMERA_YAW = 0.001, 0.001, np.radians(0.5)   # as evaluation/tending.py


def camera_belief(cell: TestCell, name: str, rng: np.random.Generator) -> Belief:
    """A tester measured by a camera with v4.0's error (evaluation/tending.camera_belief, for any
    tester): where its nest is and how it is turned, and its handle (none on a pneumatic tester);
    the rest of its layout as programmed (the cell knows its testers' models)."""
    m = cell.machines[name]
    R = cell.data.xmat[m.body].reshape(3, 3)
    yaw = float(np.arctan2(R[1, 0], R[0, 0])) + rng.normal(0.0, CAMERA_YAW)
    noise = np.array([CAMERA_XY, CAMERA_XY, CAMERA_Z])
    origin = m.pocket_xyz() + rng.normal(0.0, noise)
    handle_noise = rng.normal(0.0, noise)            # drawn always: one stream for every kind
    cfg = cell.spots[name].config
    handle = None
    if cell.spots[name].kind != "pneumatic":
        # Belief.handle is the handle with the door shut: seen with the door open by m.lid
        # (along its slide, which the camera sees move), it is referred back to shut
        handle = m.handle_xyz() - R @ cfg.slide_axis * m.lid + handle_noise
    return Belief(origin=origin, yaw=yaw, config=cfg, handle=handle)


# --- the actor slots ------------------------------------------------------------------------------
class DoorActor(Protocol):
    """The door slot. `move(ctl, tester, command)` ("open" or "close") is called at the tester's
    rail stop, facing it (ctl.go_to), the hand **empty** in the carry posture, the tester measured
    (ctl.beliefs[tester]); it moves the lid or drawer by its handle and returns with the hand
    empty, open, back in the carry posture (ctl.q_cmd the arm's command). It may step the
    simulation through ctl (ctl.step runs the rest of the cell) or through its own env, as long as
    it calls `ctl.tick(exclude=tester)` each control step so the other testers and the conveyor run
    on. It returns a dict of whatever it wants recorded; the controller checks the outcome itself
    (open: Machine.lid at least the needed opening; close: Machine.latched)."""
    name: str

    def move(self, ctl: TestCellController, tester: str, command: str) -> dict: ...


class InsertionActor(Protocol):
    """The insertion slot. `insert(ctl, part, tester)` is called with the module held (welded in
    the closed gripper, as the cell's picks leave it), at the tester's rail stop, facing it, in the
    carry posture, the tester open and just measured (ctl.beliefs[tester]: the camera's estimate
    of the nest; nothing about the module's place in the hand). It seats the module in the nest,
    lets go (ctl.cell.detach(part), gripper open) and rises back to the carry height. Returns a
    dict of whatever it wants recorded. The controller then checks the seat
    (Machine.in_pocket), records the time and the peak contact force on the nest, and retries."""
    name: str

    def insert(self, ctl: TestCellController, part: CubeIndices, tester: str) -> dict: ...


class StraightDown:
    """The placeholder insertion: ScriptedTending.load (the cell's closed-loop place, straight
    down into the nest where it is believed to be, the key turned to the slot), then a short
    settle. (control/scripted_insertion.py's straight_down and SearchInsertion replace it.)"""
    name = "straight_down"

    def insert(self, ctl: TestCellController, part: CubeIndices, tester: str) -> dict:
        ctl.load(part, tester)
        ctl.step(10)
        return {}


class PoseInsertion(Protocol):
    """An insertion that is told where to go: `insert(ctl, part, xy, yaw)`, the believed nest's
    centre (world x, y) and the hand's yaw (rad) that brings the module's key to the believed
    slot, called with the hand over the nest at the carry height, the wrist already turned to
    `yaw`. It seats the part, lets go and rises clear. (The call of control/scripted_insertion.py's
    SearchInsertion on main; `NestInsertion` puts one in the slot.)"""

    def insert(self, ctl: TestCellController, part: CubeIndices, xy, yaw: float) -> dict: ...


def aim(ctl: TestCellController, part: CubeIndices, tester: str) -> tuple[np.ndarray, float]:
    """Where an insertion goes and how the hand is turned (ScriptedTending.load's first half):
    the believed nest's centre (ctl.beliefs[tester]) and the carry yaw turned so the held
    module's rib faces the believed slot; the wrist is turned there, over the nest at the carry
    height (a module held the wrong way is regrasped first: ScriptedTending.keyed_turn)."""
    b = ctl.beliefs[tester]
    xy = np.asarray(b.origin[:2], dtype=float).copy()
    carry = ctl.carry_yaw(ctl.angle_of(xy))
    if b.config.keyed and rib_geom(ctl.m, part) >= 0:
        turn = ctl.keyed_turn(part, b, xy, carry, tester)
    else:
        turn = (b.yaw - cube_yaw(ctl.d, part) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return xy, carry + turn


class _Rows:
    """Rows of a (n, 3) position array (MjData.xpos, site_xpos) read with heights less `dz`."""

    def __init__(self, rows: np.ndarray, dz: float) -> None:
        self._rows, self._dz = rows, dz

    def __getitem__(self, i) -> np.ndarray:
        return self._rows[i] - np.array([0.0, 0.0, self._dz])


class _DataView:
    """MjData with positions read `dz` lower (`_NestFrame`); `real` is the MjData itself."""

    def __init__(self, data: mujoco.MjData, dz: float) -> None:
        self.real = data
        self.xpos, self.site_xpos = _Rows(data.xpos, dz), _Rows(data.site_xpos, dz)

    def __getattr__(self, name):
        return getattr(self.real, name)


class _IKView:
    """The controller's IK with forward kinematics reported `dz` lower (`_NestFrame`)."""

    def __init__(self, ik, dz: float) -> None:
        self._ik, self._dz = ik, dz

    def forward(self, q):
        pos, R = self._ik.forward(q)
        return np.array([pos[0], pos[1], pos[2] - self._dz]), R

    def __getattr__(self, name):
        return getattr(self._ik, name)


class _NestFrame:
    """The controller as a PoseInsertion sees it when the nest's floor stands `dz` above the
    bench (a drawer's tray: MachineConfig.nest_floor): every height it reads (the part's, the
    hand's, the arm's commanded pose) and commands (IK targets, vertical moves) is measured from
    the nest's floor, so an insertion written for a nest on the bench (control/scripted_insertion
    .py's frozen SearchInsertion: its rim height, its seated test) runs unchanged on it. Nothing
    else changes: the physics, the forces it reads, its timing. Attributes it sets (q_cmd, grip)
    are the controller's."""

    def __init__(self, ctl: TestCellController, dz: float) -> None:
        object.__setattr__(self, "_ctl", ctl)
        object.__setattr__(self, "_dz", float(dz))
        object.__setattr__(self, "d", _DataView(ctl.d, dz))
        object.__setattr__(self, "ik", _IKView(ctl.ik, dz))

    def __getattr__(self, name):
        return getattr(self._ctl, name)

    def __setattr__(self, name, value) -> None:
        setattr(self._ctl, name, value)

    def _solve(self, pos, quat, seed) -> np.ndarray:
        return self._ctl._solve([pos[0], pos[1], pos[2] + self._dz], quat, seed)

    def vertical(self, xy, z_to: float, yaw: float, track=None) -> None:
        carry = self._ctl.config.carry_height
        z = z_to if z_to >= carry else z_to + self._dz    # (the carry height is the cell's own)
        if z >= self._ctl.d.site_xpos[self._ctl.arm.tcp_site][2]:
            # straight up from where the hand is (an insertion that kept the hand's position
            # from before, as a live view of MjData's array, would read it so)
            xy = self._ctl.d.site_xpos[self._ctl.arm.tcp_site][:2].copy()
        self._ctl.vertical(xy, z, yaw, track)


@contextmanager
def _wrench_on_real_data():
    """scripted_insertion.part_wrench given a _DataView reads the MjData behind it (MuJoCo's
    contact force call takes only MjData)."""
    from polypanda.control import scripted_insertion as si
    real = si.part_wrench
    si.part_wrench = lambda m, d, part: real(m, getattr(d, "real", d), part)
    try:
        yield
    finally:
        si.part_wrench = real


class NestInsertion:
    """A PoseInsertion in the insertion slot: `aim` (the believed nest and the keyed yaw), the
    actor's insert, and a release if it returned still holding the part (the slot's contract).
    A nest whose floor is not on the bench (a drawer's) is presented to the insertion in its
    floor's frame (`_NestFrame`), as the PoseInsertions are written for nests on the bench."""

    def __init__(self, inner: PoseInsertion, name: str | None = None) -> None:
        self.inner = inner
        self.name = name or getattr(inner, "name", None) or type(inner).__name__

    def insert(self, ctl: TestCellController, part: CubeIndices, tester: str) -> dict:
        xy, yaw = aim(ctl, part, tester)
        floor = ctl.beliefs[tester].config.nest_floor
        if floor == 0.0:
            out = dict(self.inner.insert(ctl, part, xy, yaw) or {})
        else:
            with _wrench_on_real_data():
                out = dict(self.inner.insert(_NestFrame(ctl, floor), part, xy, yaw) or {})
        if ctl.cell.attached(part):
            out["released_by_slot"] = True
            ctl.cell.detach(part)
            ctl.grip = GRIPPER_OPEN
            ctl.step(ctl.config.grip_steps)
            tcp = ctl.d.site_xpos[ctl.arm.tcp_site][:2].copy()
            ctl.vertical(tcp, ctl.config.carry_height, yaw)
        return out


class PolicyInsertion(LiveActor):
    """**The learned insertion** in the insertion slot: a trained insertion policy
    ("run:<path>[@final]"; without "@", the final checkpoint, as the insertion lock names it:
    docs/v4_1_targets.md) acting on the cell's own simulation, deterministically (the action's
    mean), through a **live** InsertionEnv on the cell's scene (environments/insertion.py:
    InsertionEnv(scene=cell)). The env's own code gives the policy exactly what it was trained
    and evaluated with: its start (`_aim_and_begin`: control/test_cell.aim with the cell's
    camera belief, as the env's episodes start), its observation (insertion-v1-42d, the wrist
    sensor's noise included, seeded per insertion from the controller's `skill_rng`), its action
    layer (the run's env config as evaluated, evaluation/insertion.policy_env_config: the
    compliant axis-split layer with its reflex and slow zone, the release interlock at the
    threshold 0.0, release-and-retract), its nest-force watch and its judgement, to success,
    failure (damage above 50 N, released unseated) or the 30 s budget. Meanwhile the rest of the
    cell runs on (the env's controller ticks the cell: `ctl._tick`, as ctl.step does). Then the
    slot's contract: the arm's command and grip go back to the controller; a module still held
    (the budget ran out, or the damage limit stopped the policy) is let go where it is and the
    hand rises to the carry height, as NestInsertion does for the scripts. The record's "skill"
    holds the env's own judgement (success, failure, steps, time, peak nest force).

    v4.2: a `LiveActor` (control/cell_actors.py), the generic learned actor of every slot, which
    runs the episode (`LiveActor.run`); this class says what is the insertion's own: its env
    config (evaluation/insertion.policy_env_config: the run's, checked against the targets'
    task), its env (InsertionEnv), its hand-over (`begin`) and its record and hand-back."""
    skill, task = "insertion", "insertion"

    def env_config(self):
        from polypanda.evaluation.insertion import policy_env_config
        return policy_env_config(self.run_dir)

    def env_cls(self) -> type:
        from polypanda.environments.insertion import InsertionEnv
        return InsertionEnv

    def begin(self, env, ctl, seed: int, part: CubeIndices, tester: str) -> np.ndarray:
        return env.begin_live(part, tester, ctl.beliefs[tester], ctl.q_cmd, ctl.grip, seed=seed)

    def insert(self, ctl: TestCellController, part: CubeIndices, tester: str) -> dict:
        out, st, env = self.run(ctl, part=part, tester=tester)
        rec = {"skill": {"success": bool(out["success"]), "failure": out["failure"],
                         "seated": bool(out["seated"]), "released": bool(out["released"]),
                         "steps": int(out["steps"]), "time_s": out["time_s"],
                         "peak_force": round(float(st["peak_force"]), 2),
                         "reflexes": int(st.get("reflexes", 0)),
                         "release_blocked": int(st.get("release_blocked", 0))}}
        if ctl.cell.attached(part):            # the slot's contract (as NestInsertion's)
            rec["released_by_slot"] = True
            ctl.cell.detach(part)
            ctl.grip = GRIPPER_OPEN
            ctl.step(ctl.config.grip_steps)
        tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
        if tcp[2] < ctl.config.carry_height - 0.01:
            ctl.vertical(tcp[:2].copy(), ctl.config.carry_height, env.target_yaw)
        return rec


INSERTIONS = ("straight_down", "search", "run:<path>[@final]")


def make_insertion(insertion: str | InsertionActor | None = None) -> InsertionActor:
    """An insertion actor from its name, or the actor itself (None: the placeholder).
    "straight_down": the placeholder; "search": control/scripted_insertion.py's SearchInsertion
    behind NestInsertion; "run:<path>[@final]": the learned insertion (`PolicyInsertion`)."""
    if insertion is None or insertion == "straight_down":
        return StraightDown()
    if not isinstance(insertion, str):
        return insertion
    if insertion == "search":
        try:
            from polypanda.control.scripted_insertion import SearchInsertion
        except ImportError as exc:
            raise NotImplementedError("the search insertion (control/scripted_insertion.py) "
                                      "is not on this branch yet") from exc
        return NestInsertion(SearchInsertion(), "search")
    if insertion.startswith("run:"):
        return PolicyInsertion(insertion)
    raise ValueError(f"unknown insertion {insertion!r} (one of {INSERTIONS}, or an actor)")


class LineDoor:
    """The line's scripted lid move (ScriptedTending.move_lid), with the controller's camera
    belief of the tester (its handle measured; its slide direction, travel and latch as
    programmed). Lid testers only."""
    name = LINE_DOOR

    def move(self, ctl: TestCellController, tester: str, command: str) -> dict:
        if ctl.cell.spots[tester].kind != "lid":
            raise NotImplementedError("the line's scripted door move works on lid testers only")
        ctl.move_lid(tester, opening=command == "open")
        return {}


class EnvDoor:
    """A v4.0 door actor run through DoorEnv on the tester, in the cell's own scene (as
    evaluation/line_door): a door script of control/door_baselines.py, the privileged expert, or a
    trained door policy "run:<path>[@final]". The `handover` is "door_start" (first straight down
    to the door skill's trained start height over the believed nest) or "carry". One env per
    tester, built on first use."""

    def __init__(self, actor: str = "feel_v2", handover: str = "door_start") -> None:
        if actor not in DOOR_SCRIPTS and not actor.startswith("run:"):
            raise ValueError(f"unknown door actor {actor!r}")
        if handover not in HANDOVERS:
            raise ValueError(f"handover must be one of {HANDOVERS}, not {handover!r}")
        self.name, self.actor, self.handover = actor, actor, handover
        self._envs: dict[str, tuple] = {}

    def _env(self, ctl: TestCellController, tester: str) -> tuple:
        """(env, act(obs), reset()) on tester `tester`."""
        if tester in self._envs:
            return self._envs[tester]
        from polypanda.environments.door import DoorEnv
        cell = ctl.cell
        scene, machine = (cell.model, cell.data), cell.machines[tester]
        if self.actor.startswith("run:"):
            from polypanda.evaluation.policies import load_run_policy, run_env_cls
            env = run_env_cls(self.actor[4:])(scene=scene, machine=machine)
            out = (env, load_run_policy(self.actor[4:]), lambda: None)
        else:
            from polypanda.control.door_baselines import BaselineDoor
            from polypanda.control.scripted_door import DoorExpert
            env = DoorEnv(scene=scene, machine=machine)
            script = DoorExpert(env) if self.actor == "expert" else BaselineDoor(env, self.actor)
            out = (env, lambda obs: script.act(), script.reset)
        self._envs[tester] = out
        return out

    @staticmethod
    def _govern(env, ctl) -> bool:
        """With the cell's speed governor set (control/speed_limit.py), the door env's action
        adapter writes the arm's command through it for this move. Returns whether it does."""
        gov = getattr(ctl, "governor", None)
        if gov is None:
            return False
        apply, arm = env.adapter.apply, ctl.arm.arm_actuators

        def governed(data, action):
            q = apply(data, action)
            data.ctrl[arm] = gov(data.ctrl[arm].copy())
            return q

        env.adapter.apply = governed
        return True

    def move(self, ctl: TestCellController, tester: str, command: str) -> dict:
        from polypanda.supervisor.stations import StationView
        env, act, reset = self._env(ctl, tester)
        if self.handover == "door_start":
            ctl.lower_to_door_start(tester)
        handover = handover_pose(ctl, tester)
        view = StationView(env, np.radians(ctl.cell.spots[tester].angle), origin=ctl.base_xy())
        obs, _ = env.reset(seed=int(ctl.rng.integers(2**31)),
                           options={"continue": True, "command": command})
        obs = view.observe(obs)
        reset()
        info, steps = {}, 0
        governed = self._govern(env, ctl)    # (v4.2: the cell's speed limit, when set)
        try:
            while steps < env.config.horizon:
                obs, _, terminated, truncated, info = view.step(act(obs))
                ctl.tick(exclude=tester)      # the rest of the cell runs on meanwhile
                steps += 1
                if terminated or truncated:
                    break
        finally:
            if governed:
                del env.adapter.apply
        ctl.q_cmd = env.adapter.q_cmd.copy()  # the cell takes over from where the hand is
        ctl.grip = GRIPPER_OPEN
        ctl.to_carry()
        ctl.step(5)
        st = info.get("stats", {})
        return {"steps": steps, "success": bool(info.get("is_success", False)),
                "failure": info.get("failure"),
                "peak_force": round(float(st.get("peak_force", 0.0)), 2),
                "slams": int(st.get("slams", 0)), "handover": handover}


WIDE_START = {"height": (0.03, 0.35), "radial": (-0.08, 0.20), "side": (-0.08, 0.08),
              "yaw_deg": (-90.0, 90.0)}    # the door's trained hand-overs (DoorStartConfig.wide)


def handover_pose(ctl: TestCellController, tester: str) -> dict:
    """Where the cell hands the door over to its actor, in the door skill's own wide-start
    terms (environments/door.DoorEnv._draw_wide_start, docs/door_env.md): the TCP's height
    over the true handle bar's centre, its offset from the carry point over the station (the
    station's radial, + away from the robot, and across it), and the wrist's yaw from the carry
    posture's (deg); `inside` whether all four are in the trained ranges (WIDE_START)."""
    spot = ctl.cell.spots[tester]
    a = np.radians(spot.angle)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
    rel = tcp[:2] - (ctl.base_xy() + ctl.cell.config.radius * u)
    R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    yaw = (closing_yaw(R) - ctl.carry_yaw(a) + np.pi) % (2 * np.pi) - np.pi
    out = {"height": float(tcp[2] - ctl.cell.machines[tester].handle_xyz()[2]),
           "radial": float(rel @ u), "side": float(rel @ v), "yaw_deg": float(np.degrees(yaw))}
    inside = all(lo - 1e-9 <= out[k] <= hi + 1e-9 for k, (lo, hi) in WIDE_START.items())
    return {k: round(x, 4) for k, x in out.items()} | {"inside": bool(inside)}


def make_door(door: str | DoorActor, handover: str = "door_start") -> DoorActor:
    """A door actor from its name ("line_camera", a door script, "run:<path>[@final]"), or the
    actor itself."""
    if not isinstance(door, str):
        return door
    return LineDoor() if door == LINE_DOOR else EnvDoor(door, handover)


REJECT_REASONS = ("no_read", "test_fail", "vision")              # to the FAIL bin
REWORK_REASONS = ("not_seated", "not_running", "test_aborted", "no_result",   # not tested
                  "not_inspected")     # (tested, passed, but its front was under a finger)
VERDICTS = {"pass": "pass_tray", "fail": "fail_bin", "not_tested": "rework_tray"}


@dataclass
class ModuleRecord:
    index: int
    serial: str
    good: bool                     # the hidden truth, copied here for scoring only
    electrical_pass: bool
    defect: str | None
    electrical_defect: str | None = None
    severity: float = 1.0
    residue: float = 0.0
    scan: dict | None = None
    tester: str | None = None
    inserts: list = field(default_factory=list)
    unloads: list = field(default_factory=list)   # v4.2: every unload's force watch (unload)
    # v4.2, every job's record by slot (with `inserts` and `unloads`): when, how long, its
    # outcome, and a learned actor's own judgement ("skill"; docs/v4_2_actors.md)
    picks: list = field(default_factory=list)     # each try: held, the offset in the hand
    presents: list = field(default_factory=list)  # the presentation: the hand's capture speed
    places: list = field(default_factory=list)    # the sort's place: where, landed there (with
                                                  # a tray place's own record, tray_place)
    test_result: str | None = None
    vision: dict | None = None
    verdict: str | None = None    # "pass", "fail" or "not_tested": the controller's decision
    reject_reason: str | None = None   # why a "fail" verdict (one of REJECT_REASONS)
    rework_reason: str | None = None   # why "not_tested" (one of REWORK_REASONS)
    sorted_to: str | None = None  # "pass_tray", "fail_bin", "rework_tray", or None (not sorted
                                  # by the robot)
    failures: list = field(default_factory=list)
    t_taken: float | None = None
    t_test_start: float | None = None
    t_sorted: float | None = None

    @classmethod
    def of(cls, index: int, truth) -> ModuleRecord:
        """The record of module `index` with hidden truth `truth` (a ModuleTruth)."""
        return cls(index, truth.serial, truth.good, truth.electrical_pass, truth.defect,
                   truth.electrical_defect, truth.severity, truth.residue)

    @property
    def judged(self) -> bool:
        """Sorted PASS or FAIL (not to rework, not cleared by an operator)."""
        return self.sorted_to in ("pass_tray", "fail_bin")

    @property
    def correct(self) -> bool:
        """A judged module sorted as its truth says (a module not judged is not correct)."""
        return (self.sorted_to == "pass_tray" and self.good) or (
            self.sorted_to == "fail_bin" and not self.good)

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["judged"], d["correct"] = self.judged, self.correct
        return d


class TestCellController(ScriptedTending):
    belt_wait: float = 30.0         # s to wait for the conveyor to bring a module
    settle_steps: int = 4           # control steps for a module dropped in the FAIL bin to land
    present_steps: int = 4          # control steps the hand stops at the vision camera (0.2 s:
                                    # the arm settles; the image is taken at the end)
    bin_capacity: int = 4           # modules in the FAIL bin before an operator empties it
    bin_settle: float = 2.0         # s at most for the FAIL bin's modules to come to rest at the
    bin_still_speed: float = 0.01   # shift's end (settle_bin), still under these speeds (m/s,
    bin_still_turn: float = 0.1     # rad/s)

    pneumatic_timeout: float = 6.0  # s for a pneumatic lid to open or latch on its signal
    scan_tries: int = 2             # barcode reads before a module is rejected as unreadable
    scheduler: str = "lw"           # which tester next (v4.3: "svf"); see __init__
    visit_times = None
    policy = None                   # v4.3: scheduler "policy"'s CellScheduler

    def __init__(self, cell: TestCell, door: str | DoorActor = "feel_v2",
                 handover: str = "door_start", insertion: str | InsertionActor | None = None,
                 nest_belief: str = "camera", seed: int = 0, insert_attempts: int = 2,
                 door_attempts: int = 2, imaging: ImagingNoise = NOISE,
                 config: CellControllerConfig | None = None,
                 log: Callable[[str], None] | None = None, unload="script",
                 pull_config: CompliantPullConfig | None = None,
                 square_place: bool | None = None, slots: dict | None = None,
                 speed_limit=None, check_contracts: bool = False, sensing: str = "truth",
                 place: TrayPlaceConfig | None = None, camera: CameraModel | None = None,
                 fast_scripts=False, scheduler: str = "lw", visit_times=None,
                 force_watch: str = "v4.1", policy=None) -> None:
        """`unload`: the unload slot (control/cell_actors.UnloadActor): a scripted pull
        (control/extraction.PULLS): "script", v4.1's (the default), or "compliant" (with
        `pull_config`, default CompliantPullConfig()); or a learned unload "run:<path>[@final]",
        or an actor. `slots`: v4.2's other slots, {"pick", "present", "place" (and "unload",
        instead of `unload`): an actor's name or the actor} (control/cell_actors.py; missing,
        None or "script": today's scripts; "run:<path>[@final]": a learned skill).
        `square_place`: set a module into a tray turned square to the tray's axes (v4.2's
        place, `squared_yaw`) rather than v4.1's (turned by the pocket's bearing from the
        base); None: on exactly when the trays have physical pockets (`tray_walls`).
        `speed_limit`: the shared speed limits for every actor (control/speed_limit
        .SpeedLimitConfig; None: off, v4.1's motion). `check_contracts`: check every new slot's
        contract before and after each job (control/cell_actors.CONTRACTS) and record what
        fails in its record ("contract"; it only reads the simulation).
        `sensing` (v4.2, control/sensing.py): "truth" (v4.1's, the default: the scripts read the
        modules' poses from the simulator) or "realistic": every job works from an estimate,
        `camera` (default CameraModel(), the insertion's camera belief) on the module on the
        belt (the pick), seated in a nest (the unload) and on the tray's pocket (the place),
        and from the belief of the module's place in the hand its grasp left (the keyed turn,
        the place, the presentation); its draws come from `sense_rng`, a stream of its own.
        `place` (v4.2, control/tray_place.py): the tray place's strengthened forms (the guarded
        descent, the check-and-retry); default TrayPlaceConfig() (neither). With realistic
        sensing or either of them, the PASS and REWORK places go through `tray_place`.
        `fast_scripts` (v4.2, control/fast_scripts.py; False: off): the four scripted jobs (the
        pick, the unload, the presentation, the place) speed-matched to the shared limits: True
        (the chosen settings, FastScripts()), a dict of settings or a FastScripts. Only with
        `speed_limit` set.
        `scheduler` (v4.3, docs/v4_3_headroom.md): which tester next, "lw" (v4.1's longest
        waiting, the default) or "svf" (shortest visit first, `choose_svf`), which needs
        `visit_times`: the cell's mean times (a scheduling/timing.Timing, or the path of its
        JSON, as scripts/sched_headroom.py fits them from a cell's shifts), or "policy" (v4.3,
        docs/v4_3_plan.md section 5.2): `policy` chooses (control/cell_scheduler.py: a
        CellScheduler, a predict(obs, mask) callable or a trained run "run:<dir>[@final]"), its
        observation's expected visit times from `visit_times` (the cell lock's fit), and every
        decision is logged (`decisions`).
        `force_watch` (FORCE_WATCHES; the watches only measure: the physics are stepped the same
        either way): "v4.1" (the default: an insertion's `peak_force` is the nest force sampled
        at the 50 ms control steps; a tray's force is watched only inside the scripted tray
        place) or "2ms" (the v4.2 cell): every insertion's nest force every 2 ms physics step
        (control/extraction.NestForceWatch, as every unload's: `peak_force`, and
        `peak_force_50ms` at the control steps), and every PASS or REWORK place job, whatever
        actor does it, watched by the cell's own TrayForceWatch every 2 ms (`tray_force`); and
        with it every place hand-off's in-hand belief error (`handoff_error`: truth minus
        belief, an evaluation-only reading the robot does not have)."""
        if nest_belief not in ("camera", "true"):
            raise ValueError("nest_belief must be 'camera' or 'true'")
        if force_watch not in FORCE_WATCHES:
            raise ValueError(f"force_watch must be one of {FORCE_WATCHES}, not {force_watch!r}")
        self.force_watch = force_watch
        if scheduler not in SCHEDULERS:
            raise ValueError(f"scheduler must be one of {SCHEDULERS}, not {scheduler!r}")
        if scheduler in ("svf", "policy"):
            from polypanda.scheduling.timing import Timing
            if visit_times is None:
                raise ValueError(f"scheduler {scheduler!r} needs visit_times (a Timing or its "
                                 "JSON path)")
            if not isinstance(visit_times, Timing):
                visit_times = Timing.read(visit_times)
        if scheduler == "policy":
            from polypanda.control.cell_scheduler import make_scheduler
            self.policy = make_scheduler(policy)
        elif policy is not None:
            raise ValueError("a policy only with scheduler 'policy'")
        self.scheduler, self.visit_times = scheduler, visit_times
        from polypanda.control.fast_scripts import fast_scripts_of
        fast = fast_scripts_of(fast_scripts)
        if fast is not None and (speed_limit is None or not speed_limit.on):
            raise ValueError("fast_scripts needs the speed limits on (speed_limit=...)")
        slots = dict(slots or {})
        if set(slots) - set(NEW_SLOTS):
            raise ValueError(f"slots must be some of {NEW_SLOTS}, not {sorted(slots)}")
        unload = slots.pop("unload", unload)
        if isinstance(unload, str) and unload not in PULLS and not unload.startswith("run:"):
            raise ValueError(f"unload must be one of {PULLS}, \"run:<path>\" or an actor, not "
                             f"{unload!r}")
        if sensing not in SENSING:
            raise ValueError(f"sensing must be one of {SENSING}, not {sensing!r}")
        self.sensing = sensing
        self.camera = camera or CameraModel()
        self.place_config = place or TrayPlaceConfig()
        self.in_hand: dict[int, InHand] = {}     # body -> the belief its last grasp left
        # body -> a learned grip's aim (the camera estimate its actor aimed by): grip_aim
        self.grip_aims: dict[int, object] = {}
        super().__init__(cell, config)
        cell.on_attach = self._on_attach
        self.pull = unload if isinstance(unload, str) and unload in PULLS else "script"
        self.unloader = make_slot("unload", unload)
        self.picker = make_slot("pick", slots.get("pick"))
        self.presenter = make_slot("present", slots.get("present"))
        self.placer = make_slot("place", slots.get("place"))
        self.check_contracts = check_contracts
        if speed_limit is not None:
            from polypanda.control.speed_limit import SpeedGovernor
            self.speed_limit = speed_limit
            if speed_limit.hand_speed is not None or speed_limit.hand_accel is not None:
                self.governor = SpeedGovernor(speed_limit, self.ik, self.dt)
        if fast is not None:
            self.fast = fast
        if pull_config is not None:
            self.pull_config = pull_config
        self._unload_watch: NestForceWatch | None = None
        self._insert_watch: NestForceWatch | None = None
        self.cell: TestCell = cell
        self.square_place = (cell.cell_config.tray_walls if square_place is None
                             else bool(square_place))
        self.on_step = self._tick
        self.door: DoorActor = make_door(door, handover)
        self.nest_belief = nest_belief
        self.insertion: InsertionActor = make_insertion(insertion)
        self.insert_attempts, self.door_attempts = insert_attempts, door_attempts
        self.imaging = imaging
        self.rng = np.random.default_rng([seed, 3])         # the controller's sensing errors
        self.image_rng = np.random.default_rng([seed, 5])   # the cameras' noise
        # a learned skill's own sensors' noise (PolicyInsertion's wrist sensor), apart from the
        # camera's stream so the scripted and learned cells measure their testers alike
        self.skill_rng = np.random.default_rng([seed, 7])
        self._seed, self._skill_rngs = seed, {}
        # v4.2's realistic sensing (`sensing`): the camera's estimates of the modules and the
        # pockets, apart from the streams above, so they stay v4.1's
        self.sense_rng = np.random.default_rng([seed, 11])
        self.log = log or (lambda msg: None)
        self._watch: tuple | None = None
        self._reset_logs()

    # --- bookkeeping ------------------------------------------------------------------------
    def _reset_logs(self) -> None:
        self.timeline: list[list] = []
        self.activities: list[dict] = []
        self.records: list[ModuleRecord] = []
        self.events: list[dict] = []
        self.door_log: list[dict] = []     # every door move: its tester, command, outcome
        self._shown: dict[str, tuple] = {}
        self.ready_since: dict[str, float] = {}
        self.blocked: set[str] = set()
        # tester -> the module the controller seated in it (set at the insertion, until it is
        # taken out): its own account, apart from the tester's (Machine.part), which drops a
        # tested module knocked out of its nest (DONE -> EMPTY) though it is still in the tester
        self.in_tester: dict[str, CubeIndices] = {}
        self.taken = 0
        self.tray_swaps = self.bin_emptied = self.rework_collected = 0
        self._peak = 0.0
        self.decisions: list[dict] = []    # v4.3: scheduler "policy"'s decision log

    @property
    def now(self) -> float:
        return float(self.d.time)

    def tick(self, exclude: str | None = None) -> None:
        """One control step of the cell around an actor that steps the physics itself (a door
        env): the conveyor, the testers except `exclude` (the env updates its own), the logs."""
        self.cell.conveyor.update()
        self._tick(exclude)

    def _tick(self, exclude: str | None = None) -> None:
        """Every control step (after ScriptedCell.step's physics): the testers' cycles (except
        `exclude`), their states into the timeline, and the force watch."""
        for name, m in self.cell.machines.items():
            if name != exclude:
                m.update()
        self._record_states()
        if self._watch is not None:
            self._peak = max(self._peak, self._contact_force(*self._watch))
        if self._unload_watch is not None:
            self._unload_watch.control()
        if self._insert_watch is not None:
            self._insert_watch.control()

    @contextmanager
    def watching(self, hook: Callable[[], None]):
        """`hook` after every 2 ms physics step while inside (ScriptedCell.physics_hook; a
        learned actor's live env calls it too, LiveActor.run), after any hook already on; the
        one before restored after. It only measures: the physics are stepped the same."""
        prev = self.physics_hook
        if prev is None:
            self.physics_hook = hook
        else:
            def both() -> None:
                prev()
                hook()
            self.physics_hook = both
        try:
            yield
        finally:
            self.physics_hook = prev

    def _record_states(self) -> None:
        for name, m in self.cell.machines.items():
            state = (m.state, bool(m.lid > 0.01))
            if self._shown.get(name) != state:
                if self._shown.get(name, (None,))[0] != m.state and m.state in (DONE, FAULT,
                                                                                 EMPTY):
                    self.ready_since[name] = self.now
                self._shown[name] = state
                self.timeline.append([round(self.now, 2), name, m.state, state[1]])

    def _contact_force(self, geoms: set, bodies: set) -> float:
        """The largest normal force between the part's geoms and the nest's bodies (N)."""
        m, d = self.m, self.d
        f6, peak = np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in geoms and m.geom_bodyid[c.geom2] in bodies) or (
                    c.geom2 in geoms and m.geom_bodyid[c.geom1] in bodies):
                mujoco.mj_contactForce(m, d, i, f6)
                peak = max(peak, abs(f6[0]))
        return peak

    @contextmanager
    def doing(self, what: str, tester: str | None = None, module: int | None = None):
        t0 = self.now
        try:
            yield
        finally:
            self.activities.append({"t0": round(t0, 2), "t1": round(self.now, 2), "what": what,
                                    "tester": tester, "module": module})

    def fail(self, rec: ModuleRecord | None, stage: str, **info) -> None:
        self.events.append({"t": round(self.now, 2), "stage": stage,
                            "module": rec.index if rec else None, **info})
        if rec is not None:
            rec.failures.append(stage)
        self.log(f"{self.now:7.1f} s  FAILURE {stage} {info if info else ''}"
                 f"{' (' + rec.serial + ')' if rec else ''}")

    def record_of(self, part) -> ModuleRecord | None:
        k = self.cell.module_of(part)
        return None if k is None else self.records[k]

    # --- v4.2: the slots ------------------------------------------------------------------------
    def skill_stream(self, skill: str) -> np.random.Generator:
        """A learned skill's own random stream (its env's sensors' noise): the insertion's is
        v4.1's `skill_rng`; each new skill has its own (control/cell_actors.SKILL_STREAMS), so
        that one learned skill never moves another's noise (leave-one-out cells)."""
        if skill == "insertion":
            return self.skill_rng
        if skill not in self._skill_rngs:
            self._skill_rngs[skill] = np.random.default_rng([self._seed, 7, SKILL_STREAMS[skill]])
        return self._skill_rngs[skill]

    def slot_actor(self, slot: str):
        return {"door": self.door, "insertion": self.insertion, "pick": self.picker,
                "unload": self.unloader, "present": self.presenter, "place": self.placer}[slot]

    def run_slot(self, slot: str, **job) -> dict:
        """A new slot's job (`slot` one of control/cell_actors.NEW_SLOTS) by its actor, with
        `job` its arguments; returns the actor's record, and with `check_contracts` the
        contract's checks that failed before and after ("contract")."""
        if slot not in NEW_SLOTS:
            raise ValueError(f"not a v4.2 slot: {slot!r}")
        before = check_contract(slot, "before", self, job) if self.check_contracts else None
        out = dict(getattr(self.slot_actor(slot), slot)(self, **job) or {})
        if slot == "place":         # (a module the actor left held: set down, PlaceActor)
            set_down_held(self, job["part"], job["target"], out)
        if self.check_contracts:
            out["contract"] = {"before": before,
                               "after": check_contract(slot, "after", self, job)}
        return out

    def pick_job(self, part, rec: ModuleRecord, tester: str | None, again: bool = False) -> None:
        """Pick `part` off the conveyor (or, `again`, where the first try left it) through the
        pick slot, for tester `tester` (None: an unreadable module), and record it
        (ModuleRecord.picks: the try, when, how long, held, the module's offset in the hand)."""
        t0 = self.now
        out = self.run_slot("pick", part=part, tester=tester, again=again)
        held = self.cell.attached(part)
        rec.picks.append({"try": int(again), "for": tester, "t": round(t0, 2),
                          "s": round(self.now - t0, 2), "held": bool(held),
                          "offset_mm": round(offset_in_hand(self, part), 2) if held else None,
                          **out})

    # --- moving between stations --------------------------------------------------------------
    def go_station(self, station: Station) -> None:
        self.drive_to(station.stop)
        self.swing_to(np.radians(station.angle))

    def step_until(self, done: Callable[[], bool], timeout: float) -> bool:
        for _ in range(int(timeout / self.dt)):
            if done():
                return True
            self.step()
        return done()

    # --- the door -----------------------------------------------------------------------------
    def lower_to_door_start(self, name: str) -> None:
        """The "door_start" hand-over (evaluation/line_door): straight down to the door skill's
        trained start height over the believed nest, keeping the carry yaw."""
        from polypanda.evaluation.line_door import door_start_z
        b = self.beliefs[name]
        self.vertical(b.origin[:2], door_start_z(), self.carry_yaw(self.angle_of(b.origin[:2])))

    def door_move(self, name: str, command: str) -> dict:
        """One move of tester `name`'s door, at its stop, facing it: a lid or a drawer by the
        door actor (the slot), a pneumatic lid by its signal."""
        t0 = self.now
        if self.cell.spots[name].kind == "pneumatic":
            out = self.signal(name, command)
        else:
            out = self.door.move(self, name, command) or {}
        ok = self.opened(name) if command == "open" else self.cell.machines[name].latched
        self.door_log.append({"t": round(t0, 2), "s": round(self.now - t0, 2), "tester": name,
                              "kind": self.cell.spots[name].kind, "command": command,
                              "ok": bool(ok), **out})
        return out

    def signal(self, name: str, command: str) -> dict:
        """A pneumatic tester (track B's Machine.request_open / request_close): signal it and
        wait until it is open, or shut and latched."""
        m = self.cell.machines[name]
        need = needed_opening(m.cfg) - 0.003
        ok = m.request_open() if command == "open" else m.request_close()
        if ok:
            done = (lambda: m.lid >= need) if command == "open" else (lambda: m.latched)
            ok = self.step_until(done, self.pneumatic_timeout)
        return {"signal": command, "success": bool(ok)}

    def opened(self, name: str) -> bool:
        m = self.cell.machines[name]
        return m.lid >= needed_opening(m.cfg) - 0.003

    def open_tester(self, name: str) -> bool:
        """Open tester `name` (at its stop, facing it) unless it is open already; an open
        drawer is then held at its open stop by its index pin (Machine.index_open), so that
        loading or unloading its nest does not push it."""
        m = self.cell.machines[name]
        for _ in range(self.door_attempts):
            if self.opened(name):
                break
            if m.latched and m.state != RUNNING:
                # a tester with no test running releases its latch when the cell opens it, as a
                # pneumatic tester's open signal does (Machine.request_open), before every
                # attempt (the door's own contract and training start: shut, unlatched).
                # Machine.update unlatches only at DONE, so a lid or drawer whose test faulted
                # after it latched, or a springy lid let go part-way open by a failed attempt
                # that snapped shut and latched again, could never be opened by any door actor
                m.unlatch()
            with self.doing("open", name):
                self.door_move(name, "open")
        ok = self.opened(name)
        if ok and self.cell.spots[name].kind == "drawer":
            self.cell.machines[name].index_open()
        return ok

    def close_tester(self, name: str) -> bool:
        m = self.cell.machines[name]
        m.release_index()                  # (a drawer's index pin out before it is pushed shut)
        for _ in range(self.door_attempts):
            if m.latched:
                return True
            with self.doing("close", name):
                self.door_move(name, "close")
        return m.latched

    # --- the insertion ------------------------------------------------------------------------
    def measure(self, name: str) -> None:
        """Measure tester `name` (its nest's pose and its handle) with the camera, or take the
        truth (nest_belief "true")."""
        if self.nest_belief == "camera":
            self.beliefs[name] = camera_belief(self.cell, name, self.rng)
            return
        b = true_belief(self.cell, name)
        if self.cell.spots[name].kind == "drawer":
            # the nest where it is (true_belief gives the machine's origin: a drawer's nest at
            # its open stop), and the handle shut, as camera_belief has them
            m = self.cell.machines[name]
            b.origin = m.pocket_xyz()
            b.handle = m.handle_xyz() - b.R @ b.config.slide_axis * m.lid
        self.beliefs[name] = b

    def fell_out(self, part, name: str) -> bool:
        """A part let go over drawer `name`'s nest that fell off the drawer's tray (it lies on
        the bench under the box, out of the hand's reach). (On a lid tester a part knocked out
        of the nest stays in the box, and the robot tries to pick it out as before.)"""
        return (self.cell.spots[name].kind == "drawer"
                and not self.cell.machines[name].in_pocket(part)[0])

    def insert(self, part, name: str, rec: ModuleRecord) -> bool:
        """Seat the held part in tester `name`'s nest with the insertion actor, up to
        `insert_attempts` times (a failed attempt: the part is picked out again, the nest
        measured again). Returns whether it is seated; a part that cannot be picked out again
        stays in the nest (the caller handles it)."""
        m = self.cell.machines[name]
        geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == part.body
                 and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])}
        nest = getattr(m, "nest_body", m.body)        # a drawer's nest rides on the drawer
        bodies = {nest} | {self.m.body(f"{name}_pocket{k}").id for k in range(4)}
        two_ms = self.force_watch == "2ms"
        for attempt in range(self.insert_attempts):
            self.measure(name)
            t0, self._peak = self.now, 0.0
            if two_ms:              # (v4.2 cell: the nest force every 2 ms, every actor)
                watch = self._insert_watch = NestForceWatch(self.cell, part, name)
                ctx = self.watching(watch.physics)
            else:                   # (v4.1's: at the 50 ms control steps, `_tick`)
                self._watch, ctx = (geoms, bodies), nullcontext()
            no_turn = False
            with self.doing("insert", name, rec.index), ctx:
                try:
                    out = self.insertion.insert(self, part, name) or {}
                except NoKeyTurn:
                    # the insertion's aim (`aim`, ScriptedTending.keyed_turn) found no wrist turn
                    # that brings the rib to the slot, even after its regrasp: e.g. a module the
                    # unjam left held on its side. Not inserted: a recorded failure, not a crash
                    out, no_turn = {"no_key_turn": True}, True
                finally:
                    self._watch = self._insert_watch = None
            seated = bool(m.in_pocket(part)[1])
            force = ({"peak_force": round(watch.peak, 1),
                      "peak_force_50ms": round(watch.peak_ctl, 1)} if two_ms
                     else {"peak_force": round(self._peak, 1)})
            rec.inserts.append({"attempt": attempt, "seated": seated,
                                "s": round(self.now - t0, 2), **force,
                                **{k: v for k, v in out.items() if k != "seated"}})
            if seated:
                return True
            self.fail(rec, "insert", attempt=attempt, **({"no_key_turn": True} if no_turn else {}))
            if no_turn:
                # no further attempt (it would aim the same way): held, `serve` sorts it to the
                # REWORK tray (not seated); let go somewhere (the regrasp missed), an operator
                # takes it away
                if not self.cell.attached(part):
                    self.operator_clears(part, rec, "could not be turned to the slot")
                return False
            if attempt + 1 < self.insert_attempts:
                if self.fell_out(part, name):
                    return False       # nothing to pick out of the nest
                with self.doing("unjam", name, rec.index):
                    self.unload(part, name)
                if not self.cell.attached(part):
                    return False
        return False

    # --- v4.2: realistic sensing (control/sensing.py) --------------------------------------------
    def seen(self, part: CubeIndices) -> tuple | None:
        """With realistic `sensing`, a camera's estimate of `part`'s pose (centre, rib's yaw),
        drawn from `sense_rng`; else None (the scripts read the simulator, as in v4.1)."""
        if self.sensing != "realistic":
            return None
        return self.camera.see(self.d, part, self.sense_rng)

    def grasped(self, cube: CubeIndices, centre, faces: float) -> None:
        """After a grip: the belief of the module's place in the hand that it leaves
        (sensing.in_hand_from_grasp; used with realistic `sensing` only)."""
        self.in_hand[cube.body] = in_hand_from_grasp(self, centre, faces)

    def _on_attach(self, cube: CubeIndices) -> None:
        """Every verified grip in the cell (Workcell.on_attach; 2026-12-10): the belief an
        earlier grasp left is dropped, so none carries over to this grip. A learned grip (its
        actor's aim registered: `grip_aim`) records its own here, as the scripted grasps do
        right after theirs (`grasped`): sensing.in_hand_from_grasp with the camera estimate the
        grip was aimed by, at the TCP as the fingers have closed."""
        self.in_hand.pop(cube.body, None)
        aim = self.grip_aims.get(cube.body)
        seen = aim() if aim is not None else None
        if seen is not None:
            self.grasped(cube, seen[0], seen[1])

    @contextmanager
    def grip_aim(self, part: CubeIndices, aim):
        """While a learned actor runs: its grips of `part` record the cell's in-hand belief from
        `aim()` (the (centre, faces' yaw) it aims by: the information a scripted grasp of the
        same job is given). The part's old belief is dropped at the start."""
        self.in_hand.pop(part.body, None)
        self.grip_aims[part.body] = aim
        try:
            yield
        finally:
            self.grip_aims.pop(part.body, None)

    def belief_in_hand(self, part: CubeIndices) -> InHand | None:
        """With realistic `sensing`, what the cell believes of the held `part`'s place in the
        hand; None with the truth (or the part not held)."""
        if self.sensing != "realistic" or not self.cell.attached(part):
            return None
        return self.in_hand.get(part.body)

    def rib_yaw(self, cube: CubeIndices) -> float:
        """ScriptedTending.rib_yaw (the simulator's), or with realistic `sensing` and the part
        held, the belief its grasp left."""
        b = self.belief_in_hand(cube)
        return super().rib_yaw(cube) if b is None else believed_rib(self, b)

    def pick(self, cube: CubeIndices, seen: tuple | None = None) -> None:
        """ScriptedCell.pick, aimed with realistic `sensing` at the camera's estimate."""
        if seen is None:
            seen = self.seen(cube)
        if seen is None:
            super().pick(cube)
        else:
            super().pick(cube, seen)

    def pick_for(self, cube: CubeIndices, name: str, seen: tuple | None = None) -> None:
        """ScriptedTending.pick_for (the keyed pick), aimed with realistic `sensing` at the
        camera's estimate of the module on the belt."""
        if seen is None:
            seen = self.seen(cube)
        if seen is None:
            super().pick_for(cube, name)
        else:
            super().pick_for(cube, name, seen)

    @property
    def tray_place_on(self) -> bool:
        """Whether the PASS and REWORK places go through `tray_place` (v4.2): with realistic
        sensing or a strengthened place."""
        p = self.place_config
        return self.sensing == "realistic" or p.guarded or p.retries > 0

    def tray_place(self, part: CubeIndices, rec: ModuleRecord, which: str, pocket: int) -> dict:
        """v4.2's place into pocket `pocket` of the PASS (or "rework") tray, from the carry
        posture at its rail stop (control/tray_place.place_in_pocket with `place_config`):
        squared to the tray, aimed where the pocket is believed to be (with realistic `sensing`,
        a camera's estimate of its centre and of the tray's yaw; else the truth) by where the
        module is believed to sit in the hand (its grasp's belief; else the truth), the
        module-tray force watched every 2 ms. Its record goes into `rec.places`.
        (With `fast_scripts` its moves and its guarded descent are speed-matched.)"""
        cell, cfg = self.cell, self.cell.cell_config
        station = cfg.tray if which == "pass" else cfg.rework
        centre = np.asarray(cell.tray(which)[pocket], dtype=float).copy()
        yaw = float(np.radians(station.angle))
        see = None
        if self.sensing == "realistic":
            err, err_yaw = self.camera.draw(self.sense_rng)
            centre, yaw = centre + err, yaw + err_yaw
            see = partial(self.camera.see, self.d, part, self.sense_rng)
        belief = self.belief_in_hand(part) or in_hand_truth(self, part)
        walls = cfg.tray_walls
        target = Pocket(centre, yaw, cfg.tray_floor_top if walls else 0.0,
                        cfg.tray_wall_height if walls else 0.0,
                        lambda: cell.pocket_of(part, which=which) == pocket)
        if self.place_config.seat_check == "camera":    # (v4.2 decision 6: the tray camera)
            target.look = partial(tray_camera(self.place_config).look, self.d, part,
                                  self.sense_rng)
        watch = TrayForceWatch(self.m, self.d, part, f"{which}_tray")
        t0 = self.now
        with self.watching(watch.physics):
            out = place_in_pocket(self, part, target, belief, self.place_config, see)
        with self.moving("place"):
            self.to_carry()
        out = {"which": which, "pocket": pocket, "t": round(t0, 2), "s": round(self.now - t0, 2),
               "peak_force": round(watch.peak, 1), **out}
        rec.places.append(out)
        return out

    # --- stations -----------------------------------------------------------------------------
    def look(self, camera: str) -> Inspection:
        """One image from `camera` ("scanner" or "vision"), with the cameras' noise, read."""
        return inspect(self.imaging.apply(self.cell.camera_image(camera), self.image_rng))

    def scan(self, rec: ModuleRecord) -> bool:
        """Read the barcode of the module at the pick point, trying `scan_tries` times."""
        for k in range(self.scan_tries):
            if k:
                self.step(4)                  # a moment for the next frame
            ins = self.look("scanner")
            rec.scan = {"read": ins.readable, "tries": k + 1, **ins.as_dict()}
            if ins.readable:
                return True
        return False

    def place_at(self, part, xy, square_to: float | None = None, floor: float = 0.0) -> None:
        """Set a held part down at `xy` on the bench (not necessarily on the station circle):
        over it at the carry height first, then the cell's place, then back to the carry
        posture. The hand keeps the carry posture's closing direction towards `xy`, which
        turns the part by xy's bearing from the base (v4.1); with `square_to` given (rad), it
        turns the part's sides square to that direction instead (`squared_yaw`). `floor`: the
        height of what the part stands on."""
        yaw = self.carry_yaw(self.angle_of(xy))
        if square_to is not None:
            yaw = self.squared_yaw(part, square_to, yaw)
        self.swing_to(self.angle_of(xy))
        self.move_joints(self._solve([xy[0], xy[1], self.config.carry_height],
                                     top_down_quat(yaw), self.q_cmd))
        self.place(part, xy, 0, None if square_to is None else yaw, floor)
        self.to_carry()

    def squared_yaw(self, part, square_to: float, near: float) -> float:
        """The hand's closing direction (rad) nearest `near` that turns the held part's sides
        square to `square_to` (a tray's axes): how the part sits in the hand is the cell's own
        knowledge, as in `present`. (v4.1's place kept the carry posture's direction towards
        the pocket, which turned every module by the pocket's bearing from the robot's base:
        4.8-14 deg on the PASS tray, invisible on a drawn tray, a miss against real walls.)"""
        b = self.belief_in_hand(part)
        if b is not None:                                     # (realistic sensing: believed)
            rel = b.rib
        else:
            R = self.d.site_xmat[self.arm.tcp_site].reshape(3, 3)
            rel = cube_yaw(self.d, part) - closing_yaw(R)    # the part's faces from the fingers'
        return near + ((square_to - (near + rel) + np.pi / 4) % (np.pi / 2) - np.pi / 4)

    def regrip(self, part, rec: ModuleRecord | None, stage: str,
               tester: str | None = None) -> bool:
        """After a pick (out of `tester`'s nest, if given): if the grasp did not hold, let go
        and try once more."""
        if self.cell.attached(part):
            return True
        self.fail(rec, stage)
        self.grip = GRIPPER_OPEN
        self.step(self.config.grip_steps)
        self.to_carry()
        if tester is None and rec is not None:
            # the pick slot's second try, for the tester the first try was for (None only for
            # an unreadable module): the keyed grasp's rule and, for a learned pick, the cell's
            # belief of that tester, as on the first try
            # ... from the pick's own start (its contract's before; the learned pick's training
            # start): facing the infeed. to_carry above points the base at wherever the first
            # try left the hand
            self.go_station(self.cell.cell_config.infeed)
            first = rec.picks[-1]["for"] if rec.picks else None
            self.pick_job(part, rec, first, again=True)
        else:
            self.unload(part, tester)
        return self.cell.attached(part)

    def unload(self, cube: CubeIndices, name: str | None = None, pull: str | None = None,
               seen: tuple | None = None) -> None:
        """ScriptedTending.unload (the pull: `self.pull`, v4.1's "script" unless set), and out
        of a tester's nest (`name` given) with the **nest-force watch** (control/extraction
        .NestForceWatch: the nest force every 2 ms physics step, and at the cell's 50 ms control
        steps beside it). It only measures; what it saw goes into the module's record
        (`ModuleRecord.unloads`): the tester, the pull, when and how long, the peak nest force (2
        ms; and at 50 ms), whether the module is held, its tilt in the hand at the end (deg: its
        vertical against the hand's), and for a compliant pull its record.

        v4.2: out of a tester's nest the unload is the **unload slot's** job (`self.unloader`,
        control/cell_actors.UnloadActor; the default the script with `self.pull`): every unload
        of a nest comes through here (take_out, take_back, an insertion's unjam, a module that
        would not seat, the regrip after an unload). The actor's record joins the unload's.
        With realistic `sensing` the grasp is aimed at the camera's estimate of the module
        (`seen`), given to the unload slot."""
        if seen is None:
            seen = self.seen(cube)
        if name is None:
            super().unload(cube, name, pull, seen)
            return
        watch = NestForceWatch(self.cell, cube, name)
        t0 = self.now
        self._unload_watch = watch
        self.last_pull = None
        try:
            with self.watching(watch.physics):
                out = self.run_slot("unload", part=cube, tester=name, pull=pull, seen=seen)
        finally:
            self._unload_watch = None
        k = self.cell.module_of(cube) if cube in self.cell.cubes else None
        if k is None or k >= len(self.records):
            return
        hand = self.m.body("hand").id
        up = self.d.xmat[cube.body].reshape(3, 3)[:, 2]
        down = -self.d.xmat[hand].reshape(3, 3)[:, 2]
        tilt = float(np.degrees(np.arccos(np.clip(abs(up @ down), -1.0, 1.0))))
        self.records[k].unloads.append({
            "tester": name, "pull": out.pop("pull", self.pull if pull is None else pull),
            "t": round(t0, 2),
            "s": round(self.now - t0, 2), "peak_force": round(watch.peak, 1),
            "peak_force_50ms": round(watch.peak_ctl, 1), "held": bool(self.cell.attached(cube)),
            "tilt_deg": round(tilt, 2),
            **({"compliant": self.last_pull} if self.last_pull is not None else {}), **out})

    def operator_clears(self, part, rec: ModuleRecord | None, why: str) -> None:
        """A part the robot cannot handle any more is taken away by an operator (counted; the
        module is not sorted by the robot)."""
        self.events.append({"t": round(self.now, 2), "stage": "operator", "why": why,
                            "module": rec.index if rec else None})
        self.grip = GRIPPER_OPEN
        self.step(self.config.grip_steps)
        self.to_carry()
        self.cell.release(self.cell.cubes.index(part))

    def present(self, part) -> tuple[float, bool]:
        """Inspection on the fly: carry the held module to the vision station and show its
        front to the camera. At the station's rail stop, one joint move from the carry posture
        swings the base to the station and turns the wrist (both about the vertical: the hand
        stays level) so that the module's front looks out at the camera; a brief stop
        (`present_steps`) lets the arm settle. The module stays in the hand, held as it was
        taken out of the nest. How it sits in the hand is the cell's own knowledge (it put the
        keyed module into the nest and took it out). If no wrist turn within joint 7's range
        brings the front round, the wrist turns as far as it can (the front at an angle).
        Returns the wrist's turn (rad) and whether a finger holds the front (then the camera
        sees the finger, not the label: a module taken out of a keyed nest is held across its
        rib's face, which leaves the front free). With realistic `sensing` the module's
        orientation is the belief its grasp left (its front 90 deg clockwise of its rib)."""
        st = self.cell.cell_config.vision
        self.drive_to(st.stop)
        a = np.radians(st.angle)
        R = self.d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        b = self.belief_in_hand(part)
        if b is None:
            front = -self.d.xmat[part.body].reshape(3, 3)[:, 1]  # the module's local -y
        else:
            f = believed_rib(self, b) - np.pi / 2
            front = np.array([np.cos(f), np.sin(f), 0.0])
        held = bool(abs(front @ R[:, 1]) > np.cos(np.pi / 4))     # the fingers close along y
        rel = float(np.arctan2(front[1], front[0])) - closing_yaw(R)
        turn = (a - self.carry_yaw(a) - rel + np.pi) % (2 * np.pi) - np.pi
        q = self.carry.copy()
        delta = (a - self.base_angle + np.pi) % (2 * np.pi) - np.pi    # as swing_to
        q[0] = self.q_cmd[0] + delta
        if abs(q[0]) > 2.89:
            q[0] -= np.sign(q[0]) * 2 * np.pi
        turns = self._wrist_turns(turn, q[6])
        if turns:
            turn = turns[0]
        q[6] = float(np.clip(q[6] - turn, self.ik.q_low[6] + self.wrist_margin,
                             self.ik.q_high[6] - self.wrist_margin))
        with self.moving("present"):
            self.move_joints(q, rate=self.config.swing_rate)
        # (v4.2, the speed-matched presentation: its own stop; the capture limit then waits)
        self.step(self.present_steps if self.fast is None else self.fast.present_settle)
        return float(self.carry[6] - q[6]), held

    def inspect_visual(self, part, rec: ModuleRecord) -> bool:
        """Present the held module to the vision camera (`present`) and image its front
        (`front_held`: a finger is over it, so the image does not count). Returns whether the
        module is still held.

        v4.2: the presentation is the **present slot's** job (`self.presenter`,
        control/cell_actors.PresentActor; the default `present`); with a capture speed limit
        (SpeedLimitConfig.capture_speed) the image waits until the hand is slower than it. The
        job's record: ModuleRecord.presents (its time, the hand's speed at the image)."""
        with self.doing("vision", None, rec.index):
            t0 = self.now
            out = self.run_slot("present", part=part)
            turn, held = out.pop("turn"), out.pop("front_held")
            s, waited = self.now - t0, self.capture_wait()
            speed = hand_speed(self)
            ins = self.look("vision")
            rec.vision = {"defect": ins.defect, "front_held": held,
                          "wrist_turn_deg": round(np.degrees(turn), 1), **ins.as_dict()}
            rec.presents.append({"t": round(t0, 2), "s": round(s, 2),
                                 "label_seen": bool(ins.label and not held),
                                 "capture_speed": round(speed, 4),
                                 **({"capture_wait_s": waited} if waited is not None else {}),
                                 **out})
        return self.cell.attached(part)

    def capture_wait(self) -> float | None:
        """With a capture speed limit (SpeedLimitConfig.capture_speed), step until the hand is
        slower than it (at most `capture_wait` s); returns the time waited (None: no limit)."""
        lim = self.speed_limit
        if lim is None or lim.capture_speed is None:
            return None
        t0 = self.now
        self.step_until(lambda: hand_speed(self) <= lim.capture_speed, lim.capture_wait)
        return round(self.now - t0, 2)

    def reject(self, cube) -> None:
        """ScriptedCell.reject with the hand turned as it holds the module (a module presented
        to the camera keeps the wrist turned: the drop works either way, and the hand does not
        snap round on the way down)."""
        xy = self.cell.reject_xy
        yaw = closing_yaw(self.d.site_xmat[self.arm.tcp_site].reshape(3, 3))
        offset = self.d.site_xpos[self.arm.tcp_site][2] - self.d.xpos[cube.body][2]
        drop = self.cell.config.bin_height + 0.05 + CUBE_HEIGHT / 2   # bottom 5 cm over the walls
        with self.moving("place"):
            self.vertical(xy, drop + offset, yaw)
            self.cell.detach(cube)
            self.grip = GRIPPER_OPEN
            self.step(self.config.grip_steps)
            self.vertical(self.d.site_xpos[self.arm.tcp_site][:2].copy(),
                          self.config.carry_height, yaw)
            self.arrive()                           # (speed-matched only: the hand there)
            if abs(self.q_cmd[6] - self.carry[6]) > 0.01:     # the wrist back, the hand empty
                self.to_carry()

    def sort(self, part, rec: ModuleRecord, verdict: str, reason: str | None = None) -> None:
        """PASS tray, FAIL bin, or REWORK tray (`verdict` "pass", "fail" or "not_tested";
        `reason`: why a "fail", one of REJECT_REASONS, or why "not_tested", one of
        REWORK_REASONS); the part's place is checked afterwards."""
        cell, cfg = self.cell, self.cell.cell_config
        where = VERDICTS[verdict]
        rec.verdict = verdict
        if verdict == "not_tested":
            rec.rework_reason = reason
        else:
            rec.reject_reason = reason
        with self.doing("rework" if verdict == "not_tested" else "sort", None, rec.index):
            if verdict == "fail":
                self.go_station(cfg.fail_bin)
                self.place_job(part, rec, where, None)
                self.step(self.settle_steps)
                ok = cell.in_bin(part)
                self.clear_knocked_out(but=part)
            else:
                which, station = (("pass", cfg.tray) if verdict == "pass"
                                  else ("rework", cfg.rework))
                pocket = cell.free_pocket(which)
                if pocket is None:
                    self.collect(which)
                    pocket = cell.free_pocket(which)
                self.drive_to(station.stop)
                self.place_job(part, rec, where, pocket)
                if cfg.tray_walls:
                    self.step(self.settle_steps)        # in or on its pocket, at rest
                ok = cell.pocket_of(part, which=which) == pocket
            rec.places[-1]["ok"] = bool(ok)
        rec.t_sorted = round(self.now, 2)
        if ok:
            rec.sorted_to = where
        else:
            # it did not land in its place (it fell over: a module picked out of a jam is held
            # cocked): an operator takes it away (counted, not sorted), or it would lie in the
            # tray, under the next module set there, for the rest of the shift
            self.fail(rec, f"sort_{where}")
            self.events.append({"t": round(self.now, 2), "stage": "operator",
                                "why": f"fallen at the {where}", "module": rec.index})
            cell.release(cell.cubes.index(part))
        self.log(f"{self.now:7.1f} s  {rec.serial}: {verdict.upper()}"
                 f"{' (' + reason + ')' if reason else ''} -> {rec.sorted_to or 'lost'} "
                 f"(truth {'good' if rec.good else 'bad'})")
        for which in ("pass", "rework"):
            if cell.free_pocket(which) is None:
                self.collect(which)
        in_bin = self.in_bin_now()
        if len(in_bin) >= self.bin_capacity:
            for k in in_bin:
                cell.release(k)
            self.bin_emptied += 1

    def in_bin_now(self, but=None) -> list[int]:
        """The bodies whose modules are in the FAIL bin now (as `sort` counts them to have it
        emptied), but `but`'s (the module in the hand). Only reads."""
        cell = self.cell
        return [k for k, c in enumerate(cell.cubes) if c is not but
                and cell.module_of(c) is not None and cell.in_bin(c)]

    def clear_knocked_out(self, but=None) -> None:
        """A module sorted to the FAIL bin earlier and since knocked out of it (a later drop
        into the bin toppled the modules stacked there; the bug hunt's F4 follow-up,
        2026-12-19): an operator takes it away, counted, and it is no longer sorted, as a module
        fallen at its place in `sort` (it does not end in the FAIL bin). By the bin's own rule
        (`in_bin`), for every module recorded in the FAIL bin but `but`'s (the one just placed,
        judged by `sort` itself). Only reads positions when none was knocked out."""
        cell = self.cell
        for k, c in enumerate(cell.cubes):
            m = cell.module_of(c)
            if c is but or m is None or cell.attached(c):
                continue
            r = self.records[m]
            if r.sorted_to != "fail_bin" or cell.in_bin(c):
                continue
            r.sorted_to = None
            self.fail(r, "sort_fail_bin", knocked_out=True)
            self.events.append({"t": round(self.now, 2), "stage": "operator",
                                "why": "knocked out of the fail_bin", "module": r.index})
            cell.release(k)

    def place_job(self, part, rec: ModuleRecord, where: str, pocket: int | None) -> None:
        """Set the held part into `where` ("pass_tray", "rework_tray" or "fail_bin"; a tray's
        `pocket`) through the **place slot** (`self.placer`, control/cell_actors.PlaceActor;
        the default `put`), from the station's rail stop; recorded (ModuleRecord.places: where,
        when, how long; `sort` adds whether it landed there, "ok"; with `force_watch` "2ms",
        into a tray, the cell's tray force over the whole job, "tray_force", and for every
        place the hand-off's in-hand belief error, `handoff_error`; into the FAIL bin, the
        modules already in it as `sort` counts them to have it emptied, "bin_before":
        descriptive, the bug hunt's F4, 2026-12-19)."""
        cell, cfg = self.cell, self.cell.cell_config
        if where == "fail_bin":
            xy, floor = np.asarray(cell.reject_xy, dtype=float), 0.0
        else:
            xy = cell.tray("pass" if where == "pass_tray" else "rework")[pocket]
            floor = cfg.tray_floor_top if cfg.tray_walls else 0.0
        target = {"where": where, "pocket": pocket, "xy": xy, "floor": floor, "record": rec}
        t0 = self.now
        n = len(rec.places)
        err = self.handoff_error(part) if self.force_watch == "2ms" else None
        # (only read: the hand holds `part`, perhaps over the bin's mouth already)
        before = len(self.in_bin_now(but=part)) if where == "fail_bin" else None
        watch = None
        if self.force_watch == "2ms" and where != "fail_bin":
            # (v4.2 cell: the module against the tray every 2 ms through the whole job, one
            # instrument for every actor; a learned place's env calls it too)
            watch = TrayForceWatch(self.m, self.d, part, where)
        with self.watching(watch.physics) if watch is not None else nullcontext():
            out = self.run_slot("place", part=part, target=target)
        entry = {"where": where, "pocket": pocket, "t": round(t0, 2),
                 "s": round(self.now - t0, 2), **out}
        if watch is not None:
            entry["tray_force"] = round(watch.peak, 1)
        if before is not None:
            entry["bin_before"] = before
        if err is not None:
            entry["handoff_error_mm"] = [round(1000 * float(x), 2) for x in err]
            entry["handoff_error_xy_mm"] = round(1000 * float(np.hypot(err[0], err[1])), 2)
        if len(rec.places) > n:            # (the actor recorded its place: one record, joined)
            rec.places[-1] = rec.places[-1] | entry
        else:
            rec.places.append(entry)

    def handoff_error(self, part) -> np.ndarray:
        """The in-hand belief's error at the place's hand-off (an evaluation-only reading, like
        the force watches; the user's decision of 2026-12-08, docs/v4_2_cell.md section 7b): the
        module's true centre in the TCP frame minus where the cell believes it is (its grasp's
        belief with realistic sensing; else the truth, so zero), in m. `handoff_error_mm` (x: the
        finger pads' direction, y: the closing direction, z) and `handoff_error_xy_mm` (the
        horizontal size) in the place's record."""
        truth = in_hand_truth(self, part)
        belief = self.belief_in_hand(part) or truth
        return np.asarray(truth.offset, dtype=float) - np.asarray(belief.offset, dtype=float)

    def put(self, part, where: str, pocket: int | None = None,
            rec: ModuleRecord | None = None) -> None:
        """The cell's sort motion (the place slot's script, v4.1's): into the FAIL bin
        (`reject`), or set into tray pocket `pocket` (`place_at`, squared to the tray with
        `square_place`, onto the tray's floor with `tray_walls`)."""
        with self.moving("place"):
            self._put(part, where, pocket, rec)

    def _put(self, part, where: str, pocket: int | None, rec: ModuleRecord | None) -> None:
        cell, cfg = self.cell, self.cell.cell_config
        if where == "fail_bin":
            self.reject(part)
            return
        which, station = (("pass", cfg.tray) if where == "pass_tray"
                          else ("rework", cfg.rework))
        if self.tray_place_on and rec is not None:   # (v4.2: tray_place)
            self.tray_place(part, rec, which, pocket)
            return
        if self.square_place or cfg.tray_walls:
            self.place_at(part, cell.tray(which)[pocket],
                          np.radians(station.angle) if self.square_place else None,
                          cfg.tray_floor_top if cfg.tray_walls else 0.0)
        else:                                   # (v4.1, unchanged)
            self.place_at(part, cell.tray(which)[pocket])

    def collect(self, which: str = "pass") -> None:
        """An operator exchanges the full PASS tray for an empty one, or takes the REWORK
        tray's modules to the rework bench."""
        for k, c in enumerate(self.cell.cubes):
            if (self.cell.module_of(c) is not None
                    and self.cell.pocket_of(c, which=which) is not None):
                self.cell.release(k)
        if which == "pass":
            self.tray_swaps += 1
        else:
            self.rework_collected += 1
        self.events.append({"t": round(self.now, 2), "stage": "operator",
                            "why": "tray swap" if which == "pass" else "rework collected",
                            "module": None})

    # --- one tester's visit ---------------------------------------------------------------------
    def to_fetch(self) -> int:
        """Modules of the shift not yet taken off the conveyor."""
        return len(self.cell.truths) - self.taken

    def fetch(self, name: str) -> tuple | None:
        """From the conveyor: the next module, scanned and picked for tester `name`, as (part,
        record); modules that cannot be read are rejected on the way. None when none is left."""
        cell = self.cell
        while self.to_fetch() > 0:
            with self.doing("fetch", name):
                self.go_station(cell.cell_config.infeed)
                if not self.step_until(lambda: cell.conveyor.ready, self.belt_wait):
                    self.fail(None, "conveyor")
                    # nothing stands at the pick point (the belt stopped short of it): index once
                    # more and wait again, once per module fetched (a module standing there but
                    # not ready is left as it is)
                    if self.at_pick_point():
                        return None
                    cell.conveyor.index()
                    if not self.step_until(lambda: cell.conveyor.ready, self.belt_wait):
                        return None
                part = cell.conveyor.lead()
                rec = self.records[cell.module_of(part)]
                self.taken += 1
                rec.t_taken = round(self.now, 2)
                readable = self.scan(rec)
                self.pick_job(part, rec, name if readable else None)    # (the pick slot)
                held = self.regrip(part, rec, "pick")
                cell.conveyor.index()              # the next module comes up meanwhile
            if not held:
                self.operator_clears(part, rec, "pick failed")
                # the conveyor was indexed while the missed module still stood at the pick
                # point (the belt stayed put); with it cleared away, index again for the next
                cell.conveyor.index()
                continue
            if not readable:
                self.log(f"{self.now:7.1f} s  {rec.serial}: no read at the scanner")
                self.sort(part, rec, "fail", "no_read")
                continue
            return part, rec
        return None

    def at_pick_point(self) -> bool:
        """A module stands at the conveyor's pick point (where Conveyor.ready wants it, the belt
        stopped or not)."""
        conveyor = self.cell.conveyor
        lead = conveyor.lead()
        return lead is not None and abs(conveyor.upstream_distance(lead)) < 0.005

    def acknowledge(self, name: str) -> None:
        """Reset tester `name` (an aborted test acknowledged, or a module taken back); an open
        drawer stays held at its stop (the reset withdraws its index pin)."""
        self.cell.machines[name].reset()
        if self.cell.spots[name].kind == "drawer" and self.opened(name):
            self.cell.machines[name].index_open()

    def take_out(self, name: str) -> None:
        """Unload the module of an open tester: a tested one is inspected on the way and
        sorted; one whose test was aborted (or that has no result) goes to the REWORK tray,
        not tested."""
        cell, m = self.cell, self.cell.machines[name]
        part, result = m.part, cell.tester_result(name)
        mine = self.in_tester.pop(name, None)
        if part is None:
            part = mine         # (knocked out of its nest: the tester no longer has it, nor a
                                # result; it is still in the tester)
        if part is None:
            return
        rec = self.record_of(part)
        rec.test_result = result
        if self.fell_out(part, name):
            # off a drawer's tray it lies on the bench under the box, out of the hand's reach.
            # Also at FAULT, whose tester keeps the module it lost (Machine.update): a test that
            # faulted under a latched drawer is opened since open_tester releases the latch
            # (fresh review of a819b22, finding 1); the tester is acknowledged, as below
            self.operator_clears(part, rec, "knocked out of the nest")
            if m.state == FAULT:
                self.acknowledge(name)
            return
        with self.doing("unload", name, rec.index):
            self.unload(part, name)
        if not self.regrip(part, rec, "unload", name):
            self.operator_clears(part, rec, "unload failed")
            if m.state == FAULT:
                self.acknowledge(name)
            return
        if m.state == FAULT:
            self.acknowledge(name)                 # the cell acknowledges the aborted test
        if result not in ("pass", "fail"):
            self.sort(part, rec, "not_tested",
                      "test_aborted" if result == "fault" else "no_result")
            return
        if not self.inspect_visual(part, rec):
            self.operator_clears(part, rec, "dropped at the vision station")
            return
        if rec.vision["front_held"] and result == "pass":
            self.sort(part, rec, "not_tested", "not_inspected")     # its front was not seen
            return
        reason = ("test_fail" if result == "fail"
                  else "vision" if rec.vision["defect"] else None)
        self.sort(part, rec, "fail" if reason else "pass", reason)

    def serve(self, name: str) -> None:
        """One visit to tester `name`: open, take the tested module out, bring the next, load,
        close."""
        cell, m = self.cell, self.cell.machines[name]
        with self.doing("drive", name):
            self.go_to(name)
        self.measure(name)
        if not self.open_tester(name):
            self.fail(None, "door_open", tester=name)
            mine = self.in_tester.pop(name, None)
            part = m.part if m.part is not None else mine
            if part is not None:
                # a module (tested, its test aborted, or seated) is shut in a tester that will
                # not open: an operator takes it out (counted, not sorted) before the tester is
                # taken out of the shift, or it would stay there unaccounted
                self.operator_clears(part, self.record_of(part), "door would not open")
            self.blocked.add(name)
            return
        if m.state in (DONE, FAULT) or m.part is not None or name in self.in_tester:
            self.take_out(name)
        got = self.fetch(name)
        if got is None:
            # no module came (the conveyor failed): this tester waits at the back of the queue,
            # so the robot serves the others (whose tests may have finished) before trying again
            self.ready_since[name] = self.now
            return
        part, rec = got
        rec.tester = name
        with self.doing("drive", name, rec.index):
            self.go_to(name)
        if not self.insert(part, name, rec):
            if cell.module_of(part) is None:
                return                  # (cleared by an operator in `insert`: no_key_turn)
            # not seated: out again and to the REWORK tray, not tested (a part that cannot be
            # picked out of the nest is cleared by an operator, and so is one that fell out of
            # the nest: off a drawer's tray it lies on the bench under the box, where the hand
            # cannot reach and, measured, a pick there drove the arm round over the conveyor)
            fell = not cell.attached(part) and self.fell_out(part, name)
            if not cell.attached(part) and not fell:
                self.unload(part, name)
                # the unload slot's contract: not held, one more try, then an operator (as
                # take_out's and take_back's regrip). After an unjam that did not hold, this
                # unload already was that try; after a second insertion it was the first. Not
                # for a module this unload knocked off a drawer's tray: out of the hand's reach
                retried = len(rec.unloads) >= 2 and not rec.unloads[-2]["held"]
                if not (cell.attached(part) or retried or self.fell_out(part, name)):
                    self.regrip(part, rec, "unload", name)
            if cell.attached(part):
                self.sort(part, rec, "not_tested", "not_seated")
            else:
                self.operator_clears(part, rec, "fell out of the nest" if fell
                                     else "jammed in the nest")
            return
        self.in_tester[name] = part
        if not self.close_tester(name):
            self.fail(rec, "door_close", tester=name)
            # the module is seated in a tester that will not shut (its test cannot start): out
            # again, not tested, to the REWORK tray ("not_running", as take_back), or cleared by
            # an operator; then the tester is taken out of the shift
            self.take_back(name, part, rec)
            self.blocked.add(name)
            return
        self.step(2)
        if m.state != RUNNING:
            # shut and latched but the test did not start: the module was knocked out of its
            # seat (by the door move); take it out again, not tested, to the REWORK tray
            self.fail(rec, "not_running", state=m.state)
            self.take_back(name, part, rec)
            return
        rec.t_test_start = round(self.now, 2)
        self.log(f"{self.now:7.1f} s  {rec.serial} testing in {name}")

    def take_back(self, name: str, part, rec: ModuleRecord) -> None:
        """A module that went into tester `name` but whose test did not start (knocked out of
        its seat, or a door that would not shut): open the tester, pick the module out and put it
        in the REWORK tray ("not_running": the same case as one that would not seat, found
        later), or have an operator clear it."""
        m = self.cell.machines[name]
        self.in_tester.pop(name, None)
        # measured again before the door is re-opened, as serve measures before every opening:
        # the belief here is the insertion's, taken with the door open, and a drawer's nest has
        # since slid shut with it, so the door's hand-over (lower_to_door_start, over the
        # believed nest) would start in front of the shut drawer, at its handle's height
        self.measure(name)
        if not self.open_tester(name):
            self.fail(rec, "door_open", tester=name)
            self.operator_clears(part, rec, "door would not open")     # (as serve's)
            self.blocked.add(name)
            return
        if self.fell_out(part, name):
            # knocked off a drawer's tray by the close (or the opening): it lies on the bench
            # under the box, out of the hand's reach, as in take_out (no unload: measured, a
            # pick there drove the arm round over the conveyor; serve's comment). Reachable
            # since open_tester releases the latch of a tester with no test running (fresh
            # review of a819b22, finding 1)
            self.operator_clears(part, rec, "knocked out of the nest")
        else:
            with self.doing("unload", name, rec.index):
                self.unload(part, name)
            if self.regrip(part, rec, "unload", name):
                self.sort(part, rec, "not_tested", "not_running")
            else:
                self.operator_clears(part, rec, "stuck in the tester")
        if m.state != EMPTY:
            self.acknowledge(name)

    # --- the shift ------------------------------------------------------------------------------
    def choose(self) -> str | None:
        """The tester to serve next (see the module's docstring), or None. With `scheduler`
        "svf" (v4.3's shortest visit first, docs/v4_3_headroom.md): `choose_svf`."""
        if self.scheduler == "svf":
            return self.choose_svf()
        if self.scheduler == "policy":                 # (v4.3: control/cell_scheduler.py)
            return self.policy.choose(self)
        best = None
        for name, m in self.cell.machines.items():
            if name in self.blocked:
                continue
            needs = m.state in (DONE, FAULT) or (m.state == EMPTY and self.to_fetch() > 0)
            if needs and (best is None or self.ready_since[name] < self.ready_since[best]):
                best = name
        return best

    # --- v4.3: shortest visit first (scheduler "svf") --------------------------------------
    def needs_robot(self, name: str) -> bool:
        """Tester `name` needs the robot now (as `choose` reads it: its test ended or was
        aborted, or it is empty while modules remain)."""
        m = self.cell.machines[name]
        return m.state in (DONE, FAULT) or (m.state == EMPTY and self.to_fetch() > 0)

    def where(self) -> str:
        """Where the robot is, as the cell model names places (scheduling/timing.PLACES), from
        the last activity (scheduling/timing._place_after's reading)."""
        if not self.activities:
            return "home"
        a = self.activities[-1]
        w = a["what"]
        if w in ("vision", "rework"):
            return "vision"
        if w == "fetch":
            return "infeed"
        if w == "sort":
            rec = self.records[a["module"]] if a["module"] is not None else None
            return "tray" if rec is not None and rec.sorted_to == "pass_tray" else "bin"
        return a["tester"] or "home"

    def visit_time(self, name: str) -> float:
        """The expected robot time (s) until a visit to tester `name` would end, from now: the
        drive there, any wait for its test (its expected end), the door, the unload, the camera
        and a PASS sort (the likely case) if it holds a module, the fetch and the drive back,
        the load phase and the close; from the cell's mean times (`visit_times`, a
        scheduling/timing.Timing). The cell model's rule (scheduling/rules.visit_time), on the
        cell's own state."""
        tm = self.visit_times
        m = self.cell.machines[name]
        loc = self.where()
        drive = tm.drive.get(loc, {}).get(name, max(tm.drive.get("tray", {}).values()))
        ready = (self.now if self.needs_robot(name) else m.started + m.cfg.cycle_s)
        t = max(self.now + drive, ready) - self.now
        loc = name                                       # (the robot is there now)
        op, ld, cl = tm.mean_open(name), tm.mean_load(name), tm.mean_close(name)
        pneumatic = self.cell.spots[name].kind == "pneumatic"
        if m.part is not None:
            t += (0.0 if pneumatic else op) + tm.unload[name] + tm.vision[name] + tm.sort["pass"]
            loc = "tray"
        elif not self.opened(name):
            t += op
        if self.to_fetch() == 0:
            return t
        return t + tm.fetch[loc] + tm.drive["infeed"][name] + ld + cl

    def choose_svf(self) -> str | None:
        """Shortest visit first: of the testers with work (one that needs the robot now, or a
        running one, to be served when its test ends), the one whose visit would free the robot
        soonest (`visit_time`); ties by the longest waiting. None when none has work. A running
        one chosen is waited at (`run_shift`)."""
        best, key = None, None
        for name, m in self.cell.machines.items():
            if name in self.blocked:
                continue
            if not (self.needs_robot(name) or (m.state == RUNNING and m.part is not None)):
                continue
            k = (self.visit_time(name), self.ready_since.get(name, 0.0))
            if key is None or k < key:
                best, key = name, k
        return best

    def wait_at(self, name: str) -> None:
        """svf chose running tester `name`: drive to it and wait until it needs the robot."""
        with self.doing("drive", name):
            self.go_to(name)
        with self.doing("wait", name):
            self.step_until(lambda: self.needs_robot(name), 600.0)

    def wait_for_testers(self) -> bool:
        """Nothing to do: go to the tester that will finish first and wait for any to finish.
        False if no test is running (nothing will ever finish)."""
        running = {n: m for n, m in self.cell.machines.items()
                   if m.state == RUNNING and n not in self.blocked}
        if not running:
            return False
        first = min(running, key=lambda n: running[n].started + running[n].cfg.cycle_s)
        with self.doing("drive", first):
            self.go_to(first)
        with self.doing("wait", first):
            self.step_until(lambda: self.choose() is not None, 600.0)
        return True

    def finished(self) -> bool:
        return self.to_fetch() == 0 and not any(
            m.part is not None and n not in self.blocked
            for n, m in self.cell.machines.items())

    def run_shift(self, truths, seed: int = 0, max_time: float | None = None) -> None:
        """Run a shift of modules with hidden `truths` (simulation/test_cell.draw_truths). The
        conveyor's placement noise is seeded by `seed`. Stops early at `max_time` (simulated s;
        default 300 s per module)."""
        cell = self.cell
        cell.reset_shift(truths, np.random.default_rng([seed, 2]), lateral=0.003,
                         yaw=np.radians(5.0))
        self._reset_logs()
        self.records = [ModuleRecord.of(k, t) for k, t in enumerate(truths)]
        self._record_states()
        for k, name in enumerate(cell.machines):
            self.ready_since[name] = self.now + k * 1e-3     # A, then B, then C
        self.q_cmd, self.grip = self.home.copy(), GRIPPER_OPEN
        self.ik_failures = 0
        if self.governor is not None:
            self.governor.reset()
        self.t_start = self.now
        limit = self.t_start + (max_time if max_time is not None else 300.0 * len(truths))
        cell.conveyor.index()
        self.to_carry()
        while not self.finished() and self.now < limit:
            name = self.choose()
            if name is not None and self.scheduler != "lw" and not self.needs_robot(name):
                self.wait_at(name)
            elif name is not None:
                self.serve(name)
            elif not self.wait_for_testers():
                break
        self.t_end = self.now
        self.timed_out = self.now >= limit
        # one knocked out by the shift's last drop, still moving when `sort` checked it 0.2 s
        # after the drop: the FAIL bin is let come to rest first (after the shift's end, so its
        # time is not the shift's; no step at all when nothing there moves)
        self.settle_bin()
        self.clear_knocked_out()

    def settle_bin(self) -> None:
        """Step until no module recorded in the FAIL bin moves (linear speed under
        `bin_still_speed`, turning under `bin_still_turn`), for at most `bin_settle` s; no step
        when none moves (the fresh review of a819b22, finding 4)."""
        cell, d = self.cell, self.d

        def still() -> bool:
            for c in cell.cubes:
                k = cell.module_of(c)
                if (k is None or cell.attached(c)
                        or self.records[k].sorted_to != "fail_bin"):
                    continue
                v = d.qvel[c.qvel:c.qvel + 6]
                if (np.linalg.norm(v[:3]) > self.bin_still_speed
                        or np.linalg.norm(v[3:]) > self.bin_still_turn):
                    return False
            return True
        self.step_until(still, self.bin_settle)


TestCellController.__test__ = False   # (not a pytest test class)
