"""CellPresentEnv (v4.2): the presentation skill, showing the held module's front (its label and
defect face) to the vision camera, then moving on (docs/v4_2_plan.md section 4.4; docs/
v4_2_present_env.md has the design). Task `cell_present` (control/cell_actors
.SKILL_TASKS["present"]).

**Scene.** The test cell itself (simulation/test_cell.TestCell: the dressed hall, the planned
testers, the vision station's camera and lights) with the v4.2 options (real tray pockets, the
stiffer grasp at torque scale 5), `n_bodies` modules (the held one). It is the scene the fair
baseline's presentation was measured in (probes/bl_present.py, probes/fs_present.py). A **live**
env (`CellPresentEnv(config, scene=cell)`) runs on the cell's own scene (the present slot,
control/cell_actors.PolicyPresent).

**An episode** (`draw_episode`, replayed exactly with reset option `episode`): a hand-off from a
pool of the cell's real states (`handoff_pool`, scripts/make_cell_present_handoffs.py): a module
seated in tester A, B or C, unloaded by the speed-matched compliant pull aimed at the camera's
estimate (torque scale 5), as the fair cell's upstream; per entry its pose in the hand (the weld
as the unload engaged it), the fingers, the tester, and **the cell's belief of its place in the
hand** (the unload grasp's, control/sensing.InHand). Optionally (the stretch set; off by
default) its place in the hand widened: shifted along the pads and in height by up to
`hand_shift`, tilted about the fingers' closing axis by up to `hand_tilt` (`belief_follows`: the
cell's belief moves with it, so the belief keeps the unload's own error). Every module carries a
label (a missing label could never be seen: the presentation shows the face, the inspection
judges it).

**The start** (`setup`, then the cell's rail drive, then `_begin`; the live start `begin_live` is
the same `_begin` after PolicyPresent's drive): the robot at the tester's rail stop in the carry
posture facing it, the module in the hand as the unload left it, settled (`settle_steps`); then
the cell drives the rail to the vision station's stop (the rail is the cell's motion command,
docs/v4_2_plan.md section 1: PolicyPresent drives it before the hand-over, as TestCellController
.present does first). Time is counted from the vision stop.

**Observation** (OBS_LAYOUT, schema cell-present-v1-44d), in the **station frame** (x out from
the base axis towards the vision station's point, z up; origin the presentation point: the
station's point at the carry height):
- the arm: joints q, velocities dq, commanded targets q_cmd;
- the hand: TCP position and rotation (6-D); the commanded base swing and wrist turn still to
  go to the presentation pose along the joints' legal path (rad / pi; `presentation_goal`, the
  pose TestCellController.present computes: the base the long way round when the short way
  passes its limit) and the commanded height offset;
- **the believed front** (from the cell's in-hand belief and its own kinematics): the front's
  yaw off the camera's bearing (sin, cos), the believed label-and-mark layout's centre in the
  rule's window (window half-sizes, clipped at +-3);
- the in-hand belief itself (the module's centre in the TCP frame, the rib's direction from the
  fingers' closing direction, sin and cos);
- the hand's speed (the capture limit's measure) and the elapsed share of the budget.
Not observed: the module's true pose in the hand, the image.

**Action** (cell-present-v1-4d): `swing` (the base joint, up to `max_rot` 0.08 rad per step: the
speed-matched scripts' joint speed limit, 1.6 rad/s), `wrist` (joint 7, the same), `height` (the
hand's height off the carry height, up to `max_dz` per step, within +-`max_height`), and
`capture` (above 0: take the image). The hand stays level and, with no height offset, in the
carry posture (joints 2-6 kept): the presentation's own motion, as TestCellController.present
makes it (one joint move of the base and the wrist). The shared speed governor on the env's
controller (live: the cell's). **The capture interlock:** the image is taken only when the
cell believes the label-and-mark layout is in the window (its belief, its kinematics); otherwise
the request is ignored and the step goes on (counted). A capture is the cell's: it waits until
the hand is slower than the capture limit (SpeedLimitConfig.capture_speed, 0.02 m/s, at most
`capture_wait`, 1 s: TestCellController.capture_wait), then the image; the episode ends there.

**Success** (`outcome`), the targets' V1 (docs/v4_2_targets.md section 4.4), the same rules for
any actor:
- the image taken within the budget (`budget_s`, 8 s from the vision stop) with the hand under
  the capture limit;
- **the inspection's premise** (perception/presentation.PresentationView): the rule's window on
  the module's front (at least 98 % of its pixels), the label and the largest red mark wholly in
  it; no finger over the front (`front_held`, the cell's check);
- **the label seen**: by the cell's own inspection rule on the rendered image with the cell's
  imaging noise (`judge="render"`, the evaluation's) or by the geometric proxy (`judge="proxy"`:
  the label's white share in the window from the ray cast, with the lighting limit; training's,
  no renderer needed). `outcome` reports both whenever the image is rendered;
- the module still held, the hand level at the carry height (the slot's contract).
Failures: `not_captured` (no image by the budget), `over_time`, `blurred` (over the capture limit
at the image), `front_held`, `off_front` (the premise fails), `label_not_seen`, `dropped`,
`non_finite`.

**Reward** (PresentRewardConfig; terms in info["reward_terms"]): potential terms on the base
swing and the wrist turn still to go, as measured, to the presentation pose along the joints'
legal path (`presentation_goal`, fixed at the episode's start from the cell's belief), and on the
true layout's place in the window (distance from the window's centre, capped); success +10; a
failed image or no image -5; a time cost per control step (the capture's wait included; a
failure also pays it for the budget it leaves unused, so failing early saves nothing: amended
2026-12-08, the doc's section 12) and a small action cost. The base and wrist commands lead the
measured joints by at most `max_lead` (0.25 rad, section 12), so the commanded pose the interlock
judges is never far from the arm. (Amended 2026-12-08, docs/v4_2_present_env.md section 11:
the swing and turn terms were the module's wrapped bearing and the front's wrapped yaw, which
fall along the only legal swing, 240 deg the long way, and paid a policy for swinging the short
way into the base's limit.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from polypanda.config import load_yaml
from polypanda.control.cell_actors import hand_speed
from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.control.sensing import InHand, in_hand_truth
from polypanda.control.speed_limit import SpeedGovernor, SpeedLimitConfig
from polypanda.environments.grasp import GRIPPER_CLOSED
from polypanda.environments.insertion import SUBSTEPS, InsertionController, _rz, _wrap
from polypanda.perception.inspection import NOISE, inspect
from polypanda.perception.presentation import PresentationView, ViewConfig
from polypanda.simulation.scenes import CubeIndices
from polypanda.simulation.test_cell import FRONT_AIM, TestCell, cell_config, planned_testers

OBS_LAYOUT = (
    ("q", 7), ("dq", 7), ("q_cmd", 7),
    ("tcp", 3), ("tcp_rot6", 6), ("swing", 2), ("height", 1),
    ("front", 2), ("layout_uv", 2),
    ("in_hand", 3), ("rib", 2),
    ("speed", 1), ("time", 1),
)
OBS_DIM = sum(n for _, n in OBS_LAYOUT)
# v2 (2026-12-08): the `swing` slot holds the base swing and the wrist turn still to go along the
# joints' legal path (rad / pi), no longer the wrapped (short-way) swing's sin and cos
OBS_SCHEMA = f"cell-present-v2-{OBS_DIM}d"
OBS_SLICES = {
    name: slice(start, start + n)
    for (name, n), start in zip(
        OBS_LAYOUT, np.cumsum([0] + [n for _, n in OBS_LAYOUT[:-1]]), strict=True)
}
ACTION_SCHEMA = "cell-present-v1-4d"   # swing, wrist, height, capture
FAILURES = ("not_captured", "over_time", "blurred", "front_held", "off_front", "label_not_seen",
            "dropped", "non_finite")
JUDGES = ("proxy", "render")
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POOL = "data/handoff/cell_present_handoffs_train_v1.json"
BASE_LIMIT = 2.89                   # rad: the base swing's range (ScriptedCell.swing_to)
# the stretch's widened place in the hand (present_stretch_v1 as proposed, docs/v4_2_present_env.md
# section 9; scripts/make_cell_present_sets.py): shifted up to 4 mm along the pads and in height,
# tilted up to 2 deg about the closing axis, the cell's belief moving with it
STRETCH = {"hand_shift": 0.004, "hand_tilt": 2.0, "belief_follows": True}


# --- configuration ------------------------------------------------------------------------------
@dataclass(frozen=True)
class PresentVariationConfig:
    """The episode distribution (training; the evaluation sets are drawn from it later)."""
    # the hand-offs: a pool of the cell's real states (scripts/make_cell_present_handoffs.py); a
    # relative path is taken from the repository's root
    handoff_pool: str = DEFAULT_POOL
    # the module's place in the hand widened (the stretch set; 0: the unload's own): shifted up to
    # this along the pads and in height (m, uniform either way, each), tilted up to `hand_tilt`
    # (deg, uniform either way) about the fingers' closing axis
    hand_shift: float = 0.0
    hand_tilt: float = 0.0
    belief_follows: bool = True     # the cell's belief moves with the widened place


@dataclass(frozen=True)
class PresentActionConfig:
    max_rot: float = 0.08           # rad per step, base and wrist (1.6 rad/s: the speed-matched
    #                                 scripts' joint speed limit, the learned pick's wrist limit)
    max_dz: float = 0.004           # m per step, the hand's height
    max_height: float = 0.008       # m either way off the carry height (the slot's contract: 1 cm)
    capture_above: float = 0.0      # the capture action's threshold
    interlock: bool = True          # capture only with the layout believed in the window
    interlock_uv: float = 1.0       # window half-sizes: "in the window"
    # (amended 2026-12-08, docs/v4_2_present_env.md section 12) the base and wrist commands may
    # lead the measured joints by at most this (rad; None: no cap), the measured joints read
    # before the step. The speed-matched script's command leads them by at most 0.156 (base) and
    # 0.059 (wrist) in every presentation (the same move), so the cap never binds for it.
    max_lead: float | None = 0.25


@dataclass(frozen=True)
class PresentSuccessConfig:
    budget_s: float = 8.0           # s from the vision stop to the image (the script: about 4.1)
    front_min: float = 0.98         # share of the window on the module's front (the premise)
    max_face_deg: float = 45.0      # deg: the proxy's lighting limit (fitted to the renders)
    height_tol: float = 0.01        # m: the hand at the carry height (the slot's contract)
    level_deg: float = 5.0


@dataclass(frozen=True)
class PresentRewardConfig:
    success: float = 10.0
    failure: float = 5.0            # a failed image, or none by the budget
    # (amended 2026-12-08: along the joints' legal path, docs/v4_2_present_env.md section 11)
    swing: float = 1.0              # per rad of base swing still to go to the presentation pose
    turn: float = 1.0               # per rad of wrist turn still to go to the presentation pose
    layout: float = 0.5             # per window half-size of the layout off the window's centre
    layout_cap: float = 2.0         # window half-sizes
    time: float = 0.01              # per control step (the capture's wait included)
    action: float = 0.001           # x |swing, wrist, height|^2


@dataclass(frozen=True)
class PresentStartConfig:
    settle_steps: int = 10          # control steps at the tester's stop before the drive (the
    #                                 fair baseline's presentation probe: probes/bl_present.py)


@dataclass(frozen=True)
class CellPresentConfig:
    """The presentation env. Defaults: the v4.2 cell (the dressed test cell with the planned
    testers, real pockets, the stiffer grasp, the proposed speed limits with the capture limit),
    judged by the geometric proxy (training); for_evaluation() judges by the rendered rule."""
    variation: PresentVariationConfig = field(default_factory=PresentVariationConfig)
    action: PresentActionConfig = field(default_factory=PresentActionConfig)
    success: PresentSuccessConfig = field(default_factory=PresentSuccessConfig)
    reward: PresentRewardConfig = field(default_factory=PresentRewardConfig)
    start: PresentStartConfig = field(default_factory=PresentStartConfig)
    horizon: int = 160              # policy steps (8 s at 20 Hz)
    judge: str = "proxy"            # "proxy" (geometric, no renderer) or "render" (the cell's rule)
    # the cell's options (its own scene; a live env uses the cell's)
    grasp_torquescale: float = 5.0
    tray_walls: bool = True
    n_bodies: int = 2
    dressing: bool = True
    # the shared speed limits (control/speed_limit.py) on the env's controller (None: off); the
    # capture limit is theirs
    speed_limit: SpeedLimitConfig | None = field(default_factory=SpeedLimitConfig.proposed)
    # v4.2: the speed-matched scripts (control/fast_scripts.py): ScriptedPresentPolicy moves as
    # TestCellController(fast_scripts=True) presents; off by default (phase 1's presentation)
    fast_scripts: bool = False
    # TRAINING only (off by default; a round's choice, as the pick's and the unload's widened
    # cameras): the module's place in the hand widened to the stretch's (`STRETCH`, as the
    # proposed present_stretch_v1) in training; validation and evaluation (for_evaluation) keep
    # the variation as written
    train_stretch: bool = False

    def __post_init__(self) -> None:
        if self.judge not in JUDGES:
            raise ValueError(f"judge must be one of {JUDGES}, not {self.judge!r}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> CellPresentConfig:
        return load_yaml(cls, path)

    def for_evaluation(self) -> CellPresentConfig:
        """The task as evaluated: judged by the cell's own inspection rule on the rendered image
        (beside the geometric premise); no training-only widening."""
        return replace(self, judge="render", train_stretch=False)

    def stretched(self) -> CellPresentConfig:
        """This config with the module's place in the hand widened as the stretch set's
        (`STRETCH`), the training flag consumed."""
        return replace(self, train_stretch=False, variation=replace(self.variation, **STRETCH))


def scene_config(cfg: CellPresentConfig):
    """The env's own scene: the dressed test cell with the planned testers (the fair baseline's
    presentation scene), real pockets, the stiffer grasp."""
    return cell_config(testers=planned_testers(), tray_walls=cfg.tray_walls,
                       grasp_torquescale=cfg.grasp_torquescale, n_bodies=cfg.n_bodies,
                       dressing=cfg.dressing)


def load_handoffs(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    return json.loads(p.read_text())["handoffs"]


class PresentController(InsertionController):
    """The env's controller: InsertionController (the cell's scripted controller with the env's
    hooks, the cell's tick, physics hook and speed governor) plus the cell's belief of the held
    module's place in the hand, kept as TestCellController keeps it (`in_hand`,
    `belief_in_hand`)."""

    def __init__(self, line) -> None:
        super().__init__(line)
        self.in_hand: dict[int, InHand] = {}

    def belief_in_hand(self, part: CubeIndices) -> InHand | None:
        if not self.cell.attached(part):
            return None
        return self.in_hand.get(part.body)


def _quat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def _quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


# --- the environment ----------------------------------------------------------------------------
class CellPresentEnv(gym.Env):
    metadata = {"render_modes": []}
    ACTION_SCHEMA = ACTION_SCHEMA

    def __init__(self, config: CellPresentConfig | None = None, scene: TestCell | None = None
                 ) -> None:
        """`scene`: run live in the test cell instead of the env's own scene: no episodes drawn,
        never reset; each presentation starts from the cell as it is (`begin_live`), with the
        same start, observation, action layer and judgement as the env's own episodes."""
        super().__init__()
        self.config = config or CellPresentConfig()
        self.live = scene is not None
        if self.config.train_stretch and not self.live:       # (training: the widened place)
            self.config = self.config.stretched()
        self.line = scene if scene is not None else TestCell.build(scene_config(self.config))
        self.model, self.data = self.line.model, self.line.data
        m = self.model
        self.ctl = PresentController(self.line)
        self.arm = self.ctl.arm
        self.dt = SUBSTEPS * m.opt.timestep
        lim = self.config.speed_limit
        if lim is not None:
            self.ctl.speed_limit = lim
            if not self.live and (lim.hand_speed is not None or lim.hand_accel is not None):
                self.ctl.governor = SpeedGovernor(lim, self.ctl.ik, self.dt)
        self.cell_cfg = self.line.cell_config
        st = self.cell_cfg.vision
        self.station_angle = float(np.radians(st.angle))
        self.station_R = _rz(self.station_angle)
        xy = self.cell_cfg.xy(st)
        self.view = PresentationView(self.line, config=ViewConfig(
            front_min=self.config.success.front_min,
            max_face_deg=self.config.success.max_face_deg))
        self._hand = m.body("hand").id
        self._finger_qpos = [int(m.joint(f"finger_joint{k}").qposadr[0]) for k in (1, 2)]
        self._carry_xy = np.asarray(xy, dtype=float)
        self.pool = None if self.live else load_handoffs(self.config.variation.handoff_pool)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.episode: dict | None = None
        self.part = self.line.cubes[0]
        self._weld = m.equality("assist0").id
        self.belief = InHand(np.zeros(3), 0.0)
        self.stats: dict = {}
        self.steps = 0
        self.done = False
        self._out: dict | None = None
        _, Rc = self.ctl.ik.forward(self.ctl.carry)
        self._carry_closing = float(closing_yaw(Rc))

    def standin_policy(self, obs: np.ndarray) -> np.ndarray:
        """The env's deterministic stand-in (tests, the smoke run): the cell's presentation as
        a policy (ScriptedPresentPolicy, speed-matched as the config says)."""
        if getattr(self, "_standin", None) is None:
            self._standin = ScriptedPresentPolicy(self)
        return self._standin(obs)

    def use_part(self, part: CubeIndices) -> None:
        self.part = part
        self._weld = self.model.equality(f"assist{self.line.cubes.index(part)}").id

    # --- episodes -------------------------------------------------------------------------------
    def draw_episode(self, rng: np.random.Generator, handoff: dict | None = None) -> dict:
        """One episode (JSON-able): the hand-off (a pool entry, copied in; `handoff`: this one
        instead of one drawn from the pool, as the evaluation sets take their own pool's in
        order) and, with the stretch options, the widened place in the hand."""
        if self.pool is None and handoff is None:
            raise ValueError("a live env draws no episodes")
        v = self.config.variation
        if handoff is None:
            handoff = self.pool[int(rng.integers(len(self.pool)))]
        ep = {"handoff": dict(handoff)}
        shift = [0.0, 0.0]
        tilt = 0.0
        if v.hand_shift > 0:
            shift = [float(rng.uniform(-v.hand_shift, v.hand_shift)) for _ in range(2)]
        if v.hand_tilt > 0:
            tilt = float(rng.uniform(-v.hand_tilt, v.hand_tilt))
        ep["shift"], ep["tilt"] = shift, tilt
        return ep

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.live:
            raise ValueError("a live env (in the test cell) starts with begin_live, not reset")
        super().reset(seed=seed)
        options = options or {}
        if "episode" in options:
            ep, how = dict(options["episode"]), "explicit"
        else:
            ep, how = self.draw_episode(self.np_random), "draw"
        self.setup(ep)
        t = float(self.data.time)
        self.ctl.drive_to(self.cell_cfg.vision.stop)      # (the cell's: PolicyPresent's drive)
        self._begin(self._episode_belief(ep))
        self.drive_s = round(self.t0 - t, 3)
        self.episode = ep
        return self.observation(), {"episode": ep, "start": how,
                                    "tester": ep["handoff"]["tester"]}

    def _episode_belief(self, ep: dict) -> InHand:
        h = ep["handoff"]
        off = np.asarray(h["belief_offset"], dtype=float).copy()
        if self.config.variation.belief_follows:
            off[0] += ep.get("shift", [0.0, 0.0])[0]
            off[2] += ep.get("shift", [0.0, 0.0])[1]
        return InHand(off, float(h["belief_rib"]))

    def setup(self, ep: dict) -> None:
        """The scene of episode `ep` at the hand-over: the robot at the tester's rail stop in the
        carry posture facing it, the hand closed on the module as the unload left it (its pose in
        the hand and its weld, the fingers; widened as the episode says), the cell's belief of
        its place in the hand, settled (`start.settle_steps`, not governed). The test cell's
        controller arrives at the same state by its own moves (the unload, then the vision
        station: TestCellController.inspect_visual)."""
        if self.live:
            raise ValueError("a live env's scene is the test cell's: it sets up no episode")
        m, d, cell, ctl = self.model, self.data, self.line, self.ctl
        h = ep["handoff"]
        cell.reset_shift([])
        part = cell.cubes[0]
        self.use_part(part)
        cell.body_module[0] = 0
        cell.show(0, None)
        spot = cell.spots[h["tester"]]
        d.qpos[cell.rail.joint_qpos] = spot.stop
        d.ctrl[cell.rail.actuator] = spot.stop
        q = ctl.carry.copy()
        q[0] += np.radians(spot.angle)
        d.qpos[self.arm.arm_qpos] = q
        for adr, x in zip(self._finger_qpos, h["fingers"], strict=True):
            d.qpos[adr] = x
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        Rh = d.xmat[self._hand].reshape(3, 3)
        rel_pos = np.asarray(h["rel_pos"], dtype=float).copy()
        rel_R = _quat_mat(h["rel_quat"])
        weld = np.asarray(h["weld"], dtype=float).copy()
        shift, tilt = ep.get("shift", [0.0, 0.0]), float(ep.get("tilt", 0.0))
        if any(shift) or tilt:
            # (the TCP's axes in the hand's frame: x along the pads, y the closing axis, z down
            # the fingers)
            Rt = Rh.T @ d.site_xmat[self.arm.tcp_site].reshape(3, 3)
            rel_pos = rel_pos + Rt @ np.array([shift[0], 0.0, shift[1]])
            if tilt:
                y = Rt[:, 1]
                rot = np.zeros(4)
                mujoco.mju_axisAngle2Quat(rot, y, np.radians(tilt))
                rel_R = _quat_mat(rot) @ rel_R
            # (the weld's relpose is the module's pose in the hand's frame: moved with it)
            weld[3:6] = weld[3:6] + (rel_pos - np.asarray(h["rel_pos"], dtype=float))
            weld[6:10] = _quat(rel_R @ _quat_mat(h["rel_quat"]).T @ _quat_mat(weld[6:10]))
        d.qpos[part.qpos:part.qpos + 3] = d.xpos[self._hand] + Rh @ rel_pos
        d.qpos[part.qpos + 3:part.qpos + 7] = _quat(Rh @ rel_R)
        m.eq_data[self._weld, :11] = weld
        d.eq_active[self._weld] = 1
        mujoco.mj_forward(m, d)
        gov, ctl.governor = ctl.governor, None            # (the set-up is not governed)
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_CLOSED
        d.ctrl[self.arm.arm_actuators] = q
        d.ctrl[self.arm.gripper_actuator] = GRIPPER_CLOSED
        ctl.ik_failures = 0
        try:
            ctl.step(self.config.start.settle_steps)
        finally:
            ctl.governor = gov
        if gov is not None:
            gov.reset(ctl.q_cmd)
            gov.engaged = 0
        ctl.in_hand = {part.body: self._episode_belief(ep)}

    def begin_live(self, part: CubeIndices, q_cmd, grip: float, seed: int | None = None,
                   belief: InHand | None = None, **_) -> np.ndarray:
        """A live env's presentation (in the test cell) from the scene as it is: the module
        `part` held at the vision station's rail stop (PolicyPresent drove there), the arm
        commanded `q_cmd` and the gripper `grip` (the cell's controller's), `belief` the cell's
        belief of the module's place in the hand (None: the truth, as the cell's own
        presentation takes it without realistic sensing). The imaging noise is seeded by `seed`,
        as `reset(seed=...)` seeds it. Then the same start as `reset`'s (`_begin`); returns the
        first observation."""
        if not self.live:
            raise ValueError("begin_live is for a live env (CellPresentEnv(scene=...))")
        super().reset(seed=seed)
        self.use_part(part)
        self.episode = None
        self.ctl.q_cmd, self.ctl.grip = np.array(q_cmd, dtype=float).copy(), float(grip)
        self.ctl.ik_failures = 0
        if belief is None:
            belief = in_hand_truth(self.ctl, part)
        self.ctl.in_hand = {part.body: belief}
        self._begin(belief)
        return self.observation()

    def end_live(self) -> None:
        pass

    def _begin(self, belief: InHand) -> None:
        """The episode's start, shared by the env's episodes and the cell's presentations: the
        belief, the commanded base, wrist and height (the action layer's state), the clock, the
        counters and the potential."""
        self.belief = belief
        q = self.ctl.q_cmd
        self.q_ref = q.copy()             # joints 2-6 kept while the height offset is 0
        self.swing, self.wrist, self.height = float(q[0]), float(q[6]), 0.0
        self.t0 = float(self.data.time)
        self.steps = 0
        self.done = False
        self._out = None
        self.stats = {"capture_blocked": 0, "wait_steps": 0, "ik_failures": 0}
        ctl = self.ctl
        self.q_goal = presentation_goal(q, belief.rib, ctl.carry, self._carry_closing,
                                        self.station_angle, *self.wrist_bounds())
        self._phi = self.potential()

    def wrist_bounds(self) -> tuple[float, float]:
        ik, m = self.ctl.ik, self.ctl.wrist_margin
        return float(ik.q_low[6] + m), float(ik.q_high[6] - m)

    # --- geometry --------------------------------------------------------------------------------
    def to_station(self, v: np.ndarray) -> np.ndarray:
        return self.station_R.T @ np.asarray(v, dtype=float)

    def believed_pose(self, commanded: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Where the cell believes the held module is (centre, rotation; world): the TCP (as
        measured; `commanded`: where the arm's command puts it) and the in-hand belief, the
        module upright in the hand, its rib at `belief.rib` from the closing direction (its
        front 90 deg clockwise of the rib, as TestCellController.present takes it)."""
        d = self.data
        if commanded:
            pos, R = self.ctl.ik.forward(self.ctl.q_cmd)
            b = self.ctl.base_xy()
            tcp = np.array([pos[0] + b[0], pos[1] + b[1], pos[2]])
        else:
            R = d.site_xmat[self.arm.tcp_site].reshape(3, 3)
            tcp = d.site_xpos[self.arm.tcp_site]
        c = tcp + R @ self.belief.offset
        rib = closing_yaw(R) + self.belief.rib
        front = rib - np.pi / 2
        # the module's local -y is its front: local y = -front direction
        return c, _rz(front + np.pi / 2)

    def believed_view(self, commanded: bool = False) -> tuple[float, np.ndarray]:
        """The believed front's yaw off the camera's bearing (rad) and the believed layout's
        centre in the window (window half-sizes); `commanded`: at the arm's command."""
        c, R = self.believed_pose(commanded)
        half = self.part.half_size
        _, turn = self.view.front_angles(c, R, half)
        uv = self.view.window_uv(self.view.front_point(c, R, half, 0.0, FRONT_AIM))
        return float(np.radians(turn)), np.clip(uv, -3.0, 3.0)

    def true_view(self) -> tuple[float, float, np.ndarray]:
        """The truth (reward): the module's bearing about the base off the station's (rad), the
        front's yaw off the camera's bearing (rad), the layout's centre in the window."""
        d, p = self.data, self.part
        pos, R = d.xpos[p.body], d.xmat[p.body].reshape(3, 3)
        b = self.ctl.base_xy()
        bearing = float(np.arctan2(pos[1] - b[1], pos[0] - b[0]))
        _, turn = self.view.front_angles(pos, R, p.half_size)
        c = self.view.front_point(pos, R, p.half_size, 0.0, FRONT_AIM)
        depth = -(self.view.cam_R.T @ (c - self.view.cam_pos))[2]
        uv = self.view.window_uv(c) if depth > 0.05 else np.array([9.0, 9.0])
        return _wrap(bearing - self.station_angle), float(np.radians(turn)), uv

    def to_go(self, commanded: bool = False) -> tuple[float, float]:
        """The base swing and the wrist turn still to go to the presentation pose (rad, signed),
        along the joints' legal path; `commanded`: from the arm's command, else as measured."""
        if commanded:
            base, wrist = self.swing, self.wrist
        else:
            q = self.data.qpos[self.arm.arm_qpos]
            base, wrist = float(q[0]), float(q[6])
        return float(self.q_goal[0] - base), float(self.q_goal[6] - wrist)

    def potential(self) -> float:
        r = self.config.reward
        swing, turn = self.to_go()
        _, _, uv = self.true_view()
        return -(r.swing * abs(swing) + r.turn * abs(turn)
                 + r.layout * min(float(np.linalg.norm(uv)), r.layout_cap))

    # --- the action layer -------------------------------------------------------------------------
    def capture_allowed(self) -> bool:
        """The capture interlock: the layout believed in the window, the hand where the arm is
        commanded (the cell's own belief and command; the capture's wait then lets the hand
        arrive)."""
        c = self.config.action
        if not c.interlock:
            return True
        _, uv = self.believed_view(commanded=True)
        return bool(np.all(np.abs(uv) <= c.interlock_uv))

    def command(self, a: np.ndarray) -> None:
        """Apply the motion part of an action to the arm's command (no physics)."""
        c, ctl = self.config.action, self.ctl
        lo = ctl.ik.q_low[6] + ctl.wrist_margin
        hi = ctl.ik.q_high[6] - ctl.wrist_margin
        swing = self.swing + c.max_rot * a[0]
        wrist = self.wrist + c.max_rot * a[1]
        if c.max_lead is not None:        # (the command never runs far ahead of the arm)
            q = self.data.qpos[self.arm.arm_qpos]
            swing = float(np.clip(swing, q[0] - c.max_lead, q[0] + c.max_lead))
            wrist = float(np.clip(wrist, q[6] - c.max_lead, q[6] + c.max_lead))
        self.swing = float(np.clip(swing, -BASE_LIMIT, BASE_LIMIT))
        self.wrist = float(np.clip(wrist, lo, hi))
        self.height = float(np.clip(self.height + c.max_dz * a[2], -c.max_height, c.max_height))
        q = self.q_ref.copy()
        q[0], q[6] = self.swing, self.wrist
        if self.height != 0.0:
            pos, R = ctl.ik.forward(q)
            b = ctl.base_xy()
            target = [pos[0] + b[0], pos[1] + b[1], pos[2] + self.height]
            n0 = ctl.ik_failures
            q = ctl._solve(target, top_down_quat(closing_yaw(R)), q)
            self.stats["ik_failures"] += ctl.ik_failures - n0
        ctl.q_cmd = q

    def step(self, action):
        if self.done:
            raise RuntimeError("the episode is over: reset (or begin_live) first")
        a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
        c, r = self.config.action, self.config.reward
        terms = {}
        n0 = self._ctl_steps()
        out = None
        self.steps += 1
        if a[3] > c.capture_above and self.capture_allowed():
            out = self.capture()
        else:
            if a[3] > c.capture_above:
                self.stats["capture_blocked"] += 1
            self.command(a)
            self.ctl.step()
        phi = self.potential()
        terms["progress"] = phi - self._phi
        self._phi = phi
        terms["time"] = -r.time * (self._ctl_steps() - n0)
        terms["action"] = -r.action * float(a[:3] @ a[:3])
        terminated = truncated = False
        if out is None and not np.all(np.isfinite(self.data.qpos)):
            out = self.outcome(failure="non_finite")
        if out is not None:
            terminated = True
        elif self.steps >= self.config.horizon:
            truncated = True
            out = self.outcome(failure="not_captured")
        if out is not None:
            terms["success" if out["success"] else "failure"] = (
                r.success if out["success"] else -r.failure)
            if not out["success"]:
                # (amended 2026-12-08, docs/v4_2_present_env.md section 12) a failure also pays
                # the time cost of the budget it leaves unused: failing early saves nothing
                budget = int(round(self.config.success.budget_s / self.dt))
                terms["time"] -= r.time * max(0, budget - self._ctl_steps())
            self.done = True
            self._out = out
        info = {"reward_terms": terms}
        if out is not None:
            info["outcome"], info["stats"] = out, self.stats
            info["is_success"] = bool(out["success"])
        return self.observation(), float(sum(terms.values())), terminated, truncated, info

    def _ctl_steps(self) -> int:
        return int(round((float(self.data.time) - self.t0) / self.dt))

    # --- the capture and the judgement ----------------------------------------------------------
    def capture(self) -> dict:
        """The cell's capture: with a capture limit, step (the command held) until the hand is
        slower than it, at most `capture_wait` s (TestCellController.capture_wait); then the
        image, judged."""
        lim, ctl = self.config.speed_limit, self.ctl
        if lim is not None and lim.capture_speed is not None:
            for _ in range(int(lim.capture_wait / ctl.dt)):
                if hand_speed(ctl) <= lim.capture_speed:
                    break
                ctl.step()
                self.stats["wait_steps"] += 1
        return self.outcome(captured=True)

    def outcome(self, captured: bool = False, failure: str | None = None) -> dict:
        """The presentation judged now (`captured`: the image is taken now). Before an image the
        outcome is a failure (`not_captured`, or `failure`)."""
        if self._out is not None and not captured and failure is None:
            return self._out
        d, ctl, s = self.data, self.ctl, self.config.success
        lim = self.config.speed_limit
        time_s = round(float(d.time - self.t0), 3)
        held = bool(self.line.attached(self.part))
        speed = hand_speed(ctl)
        R = d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        front = -d.xmat[self.part.body].reshape(3, 3)[:, 1]
        front_held = bool(abs(front @ R[:, 1]) > np.cos(np.pi / 4))
        pos, Rc = ctl.ik.forward(ctl.q_cmd)
        hand_ok = bool(abs(float(pos[2]) - ctl.config.carry_height) <= s.height_tol
                       and -Rc[2, 2] >= np.cos(np.radians(s.level_deg)))
        out = {"success": False, "failure": failure, "steps": self.steps, "time_s": time_s,
               "captured": bool(captured), "held": held, "hand_ok": hand_ok,
               "front_held": front_held, "capture_speed": round(speed, 5),
               "capture_wait_s": round(self.stats.get("wait_steps", 0) * self.dt, 3),
               "judge": self.config.judge}
        if captured:
            v = self.view.look(d, self.part)
            out["view"] = {"front": round(v["front"], 4), "label": round(v["label"], 4),
                           "finger": round(v["finger"], 4), "layout_in": v["layout_in"],
                           "face_deg": round(v["face_deg"], 3), "turn_deg": round(v["turn_deg"], 3),
                           "label_uv": [round(float(x), 4) for x in v["label_uv"]]}
            out["premise"], out["label_proxy"] = v["premise"], v["label_seen"]
            if self.config.judge == "render":
                ins = inspect(NOISE.apply(self.line.camera_image("vision"), self.np_random))
                out["white"], out["label_render"] = round(ins.white, 4), bool(ins.label)
                seen = ins.label
            else:
                seen = v["label_seen"]
            out["label_seen"] = bool(seen)
            blurred = (lim is not None and lim.capture_speed is not None
                       and speed > lim.capture_speed)
            failure = ("non_finite" if not np.all(np.isfinite(d.qpos)) else
                       "dropped" if not held else
                       "over_time" if time_s > s.budget_s + 1e-9 else
                       "blurred" if blurred else
                       "front_held" if front_held else
                       "off_front" if not v["premise"] else
                       "label_not_seen" if not seen else None)
            out["failure"] = failure
            out["success"] = failure is None and hand_ok
            if failure is None and not hand_ok:
                out["failure"] = "hand"
        stats = {k: int(v) for k, v in self.stats.items()}
        return {**out, **stats}

    # --- the observation ------------------------------------------------------------------------
    def observation(self) -> np.ndarray:
        d, ctl = self.data, self.ctl
        tcp = d.site_xpos[self.arm.tcp_site]
        R = self.station_R.T @ d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        point = np.array([*self._carry_xy, ctl.config.carry_height])
        go = np.array(self.to_go(commanded=True)) / np.pi
        turn, uv = self.believed_view()
        return np.concatenate([
            d.qpos[self.arm.arm_qpos], d.qvel[self.arm.arm_qvel], ctl.q_cmd,
            self.to_station(tcp - point), R[:, :2].T.flatten(),
            go, [self.height],
            [np.sin(turn), np.cos(turn)], uv,
            self.belief.offset, [np.sin(self.belief.rib), np.cos(self.belief.rib)],
            [hand_speed(ctl)], [self.steps / self.config.horizon],
        ]).astype(np.float32)


# --- the cell's presentation as a policy of the env ---------------------------------------------
def presentation_goal(q_cmd: np.ndarray, rib: float, carry: np.ndarray, carry_closing: float,
                      angle: float, lo: float, hi: float) -> np.ndarray:
    """The presentation pose TestCellController.present computes from the arm's command and the
    believed rib: the base swung to the station (within its limit: the long way round when the
    short way passes it), the wrist turned so the believed front looks at the camera (the
    smallest turn within the wrist's range). The env's shaping and its swing-to-go observation
    measure the way still to go to it; the scripted presentation moves there."""
    q = np.array(carry, dtype=float).copy()
    delta = (angle - (q_cmd[0] - carry[0]) + np.pi) % (2 * np.pi) - np.pi
    q[0] = q_cmd[0] + delta
    if abs(q[0]) > BASE_LIMIT:
        q[0] -= np.sign(q[0]) * 2 * np.pi
    rel = _wrap(rib - np.pi / 2)
    turn = (angle - (carry_closing + angle) - rel + np.pi) % (2 * np.pi) - np.pi
    base = (turn + np.pi) % (2 * np.pi) - np.pi
    turns = sorted((t for t in (base + k * 2 * np.pi for k in (-1, 0, 1))
                    if lo <= q[6] - t <= hi), key=abs)
    if turns:
        turn = turns[0]
    q[6] = float(np.clip(q[6] - turn, lo, hi))
    return q


class ScriptedPresentPolicy:
    """TestCellController.present (the cell's presentation, the wrist turned from the believed
    rib as its realistic sensing has it) as a policy of this env, from the observation: one
    joint move of the base and the wrist to the presentation pose the cell computes, at the
    cell's profile (speed-matched with `fast_scripts`: the fastest profile at the presentation's
    share of the limits, control/fast_scripts.profile; else the cosine at the swing rate,
    stretched to the limits), then the cell's stop (`present_steps`, 4; none when speed-matched),
    then the capture (the env waits for the capture limit, as the cell does). Stateful: it plans
    at an episode's first observation (time 0)."""

    def __init__(self, env: CellPresentEnv) -> None:
        ctl = env.ctl
        self.ik, self.carry = ctl.ik, ctl.carry.copy()
        self.carry_closing = env._carry_closing
        self.angle = env.station_angle
        self.lo = ctl.ik.q_low[6] + ctl.wrist_margin
        self.hi = ctl.ik.q_high[6] - ctl.wrist_margin
        self.dt = ctl.dt
        self.limit = env.config.speed_limit
        self.max_rot = env.config.action.max_rot
        self.swing_rate = ctl.config.swing_rate
        self.fast = None
        if env.config.fast_scripts:
            from polypanda.control.fast_scripts import FastScripts
            self.fast = FastScripts()
        from polypanda.control.test_cell import TestCellController
        self.stop = (TestCellController.present_steps if self.fast is None
                     else self.fast.present_settle)
        self.plan: list[np.ndarray] | None = None
        self.k = 0

    def goal(self, q_cmd: np.ndarray, rib: float) -> np.ndarray:
        """The presentation pose TestCellController.present computes (`presentation_goal`)."""
        return presentation_goal(q_cmd, rib, self.carry, self.carry_closing, self.angle,
                                 self.lo, self.hi)

    def fractions(self, q0: np.ndarray, q1: np.ndarray) -> list[float]:
        """The move's profile, as ScriptedCell.move_joints makes it."""
        from polypanda.control.speed_limit import cosine_steps, hand_path
        travel = float(np.abs(q1 - q0).max())
        if self.fast is not None and self.limit is not None:
            from polypanda.control.fast_scripts import profile
            length, low = hand_path(self.ik, q0, q1)
            return list(profile(self.limit, self.fast, "present", self.dt, hand=length, low=low,
                                joints=travel))
        n = max(5, int(travel / self.swing_rate / self.dt))
        if self.limit is not None:
            length, low = hand_path(self.ik, q0, q1)
            n = max(n, cosine_steps(length, self.limit.hand_speed_at(low), self.limit.hand_accel,
                                    self.dt))
        return [(1 - np.cos(np.pi * k / n)) / 2 for k in range(1, n + 1)]

    def __call__(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if self.plan is None or obs[OBS_SLICES["time"]][0] == 0.0:
            q0 = obs[OBS_SLICES["q_cmd"]].copy()
            s, c = obs[OBS_SLICES["rib"]]
            q1 = self.goal(q0, float(np.arctan2(s, c)))
            fr = self.fractions(q0, q1)
            steps, last = [], 0.0
            for f in fr:
                steps.append((q1 - q0) * (f - last))
                last = f
            self.plan = steps + [np.zeros(7)] * self.stop
            self.k = 0
        a = np.zeros(4)
        if self.k < len(self.plan):
            dq = self.plan[self.k]
            a[0], a[1] = dq[0] / self.max_rot, dq[6] / self.max_rot
            a[3] = -1.0
        else:
            a[3] = 1.0
        self.k += 1
        return a
