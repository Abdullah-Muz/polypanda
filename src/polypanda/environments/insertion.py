"""InsertionEnv (v4.1): seat a held keyed module in a tight test nest (docs/v4_1_targets.md, Part I;
docs/v4_1_plan.md section 4.2). The learned precision insertion's environment; docs/insertion_env.md
has the design, the reward and how episodes are recorded.

**Scene.** The test cell's robot on its rail with the cell's three testers at their stops (A, a
lid, at -0.9 m; B, a drawer, at -0.45 m; C, a pneumatic lid, at 0 m; simulation/test_cell.py's
`planned_testers`: tight, keyed nests with stiff contacts, `machine.tight_nest`), the infeed
conveyor at stop 0 (a module is picked from it to draw its place in the hand), and one keyed module
with the cell's stiff contacts; no stations, dressing or hall (a bare scene, for speed). The
fingers never collide with each other, as in the test cell.

**An episode** (`draw_episode`, replayed exactly with reset option `episode`):
- the tester (A, B or C: its rail stop and its nest's height, a drawer's on its tray 1 cm up),
  drawn uniformly; where it stands (+-1.5 cm on each axis of its station frame) and how it is
  turned (+-10 deg), as v4.0 drew its machines;
- its nest: clearance per side uniform 0.25-0.5 mm, chamfer uniform 0.5-1.0 mm
  (simulation/machine_variation.NestLayout re-cuts the compiled nest, no recompile);
- the camera's error on the nest: position normal sigma 0.8 mm per horizontal axis, clipped at
  3 mm (radially), yaw normal sigma 0.5 deg clipped at 2 deg;
- the module's place in the hand **as a real pick leaves it**: the module arrives on the infeed
  conveyor with the cell's placement noise (+-3 mm across the belt, +-5 deg; the test cell's
  run_shift) and the cell's controller picks it for the tester (ScriptedTending.pick_for, the
  keyed grasp). The grasp (the grasp assist's weld, i.e. the module's pose in the hand, and the
  fingers) is stored in the episode (`grasp`), so an episode replays without the pick. Without
  `grasp`, reset simulates the pick first (`simulate_pick`); training can draw grasps from a pool
  of such picks instead (`InsertionConfig.pick_pool`, scripts/make_insertion_sets.py --picks).

**The start** (the same for the policy and both scripts): the robot at the tester's rail stop in
the cell's carry posture facing it, the module held, the tester open (a lid or pneumatic lid slid
open, a drawer pulled out and held at its stop by its index pin); the tester measured by the
camera (the episode's error) and the insertion aimed as the cell's insertion slot aims it
(control/test_cell.aim: over the believed nest at the carry height, the wrist turned so the
module's key meets the believed slot). Time and force are counted from there.

**Observation** (OBS_LAYOUT, schema insertion-v1-42d), in the **believed nest frame** (origin
the camera's estimate of the nest's centre on its floor, axes along the believed nest):
- the arm: joints q, velocities dq, commanded targets q_cmd;
- the hand: TCP position and rotation (6-D: the first two columns), the commanded hand target
  and its yaw relative to the aimed yaw;
- the wrist force-torque sensor: force (N) and torque (N m, about the module's origin) on the
  held module from everything but the fingers (control/scripted_insertion.part_wrench, what the
  search script reads), with small sensor noise;
- whether the module has been released, and the elapsed share of the time budget.
Not observed: the nest's true pose, the module's place in the hand, the clearance, the chamfer.

**Action** (5-D, ACTION_SCHEMA): a hand motion in the believed nest frame, dx, dy, dz (up to
`max_step`, 10 mm per step) and a turn of the wrist dyaw (up to `max_rot`, 0.05 rad), integrated
into a persistent hand target (the target stays within `max_lead` of the measured hand and within
`max_turn` of the aimed yaw), solved to the arm's joint targets by the cell's own IK
(ScriptedCell._solve); and **release** (above `release_above`: the grasp assist lets go and the
fingers open; it cannot be undone). The cell's 20 Hz: one action per 50 ms (25 x 2 ms). This is
the form the scripts' own commands take (a hand target and yaw per control step, the fingers
opened once), so their runs convert to (observation, action) demonstrations
(evaluation/insertion.record_script).

**Success** (docs/v4_1_targets.md): the module seated (its bottom within 1 mm of the nest's
floor, tilted under 2 deg, inside the clearance plus 0.2 mm, its key in the slot), released, the
hand back at the carry height (within 1 cm) and clear of the module, and **the contact force on
the nest never above 50 N** (the largest normal force of a contact between the module and the
tester or the nest's floor, checked at every 2 ms physics step), all within the 30 s budget (600
steps).

**Reward** (InsertionRewardConfig; terms in info["reward_terms"]): see docs/insertion_env.md.

**Round 2's options** (configs/insertion_v2.yaml; all off by default, the defaults are round 1's
env exactly; docs/insertion_env.md, "Round 2's options"): the release interlock
(`InsertionActionConfig.release_window`), the compliant action layer (`InsertionComplianceConfig`,
`comply`, `rest_target`), the training start-height curriculum (`InsertionCurriculumConfig`,
`set_start_low`, reset option `start_height`) and the keypoint progress reward
(`InsertionRewardConfig.progress`).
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
from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.control.scripted_tending import Belief, ScriptedTending
from polypanda.environments.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from polypanda.simulation.line import Line, LineConfig, build_line_spec
from polypanda.simulation.machine import Machine
from polypanda.simulation.machine_variation import MachineLayout, NestLayout
from polypanda.simulation.rail import RailConfig, RailIndices
from polypanda.simulation.scenes import CubeIndices
from polypanda.simulation.test_cell import PLANNED_KINDS, planned_testers
from polypanda.simulation.workcell import (
    CUBE_NAME,
    Conveyor,
    WorkcellConfig,
    WorkOrder,
    _yaw_quat,
    belt_direction,
    queue_xy,
)

OBS_LAYOUT = (
    ("q", 7), ("dq", 7), ("q_cmd", 7),
    ("tcp", 3), ("tcp_rot6", 6), ("target", 3), ("target_yaw", 1),
    ("force", 3), ("torque", 3), ("released", 1), ("time", 1),
)
OBS_DIM = sum(n for _, n in OBS_LAYOUT)
OBS_SCHEMA = f"insertion-v1-{OBS_DIM}d"
OBS_SLICES = {
    name: slice(start, start + n)
    for (name, n), start in zip(
        OBS_LAYOUT, np.cumsum([0] + [n for _, n in OBS_LAYOUT[:-1]]), strict=True)
}
ACTION_SCHEMA = "insertion-v1-5d"     # dx, dy, dz, dyaw in the believed nest frame; release
TESTERS = tuple(PLANNED_KINDS)        # ("TA", "TB", "TC"): lid, drawer, pneumatic
SUBSTEPS = 25                         # physics steps per control step (the cell's 20 Hz)
PART = CUBE_NAME.format(0)
FAILURES = ("damage", "not_seated", "not_released", "not_clear", "non_finite")


# --- configuration ------------------------------------------------------------------------------
@dataclass(frozen=True)
class InsertionVariationConfig:
    """The episode distribution of docs/v4_1_targets.md (training and the sets alike)."""
    testers: tuple[str, ...] = TESTERS          # drawn uniformly
    clearance: tuple[float, float] = (0.00025, 0.0005)   # m per side, uniform
    chamfer: tuple[float, float] = (0.0005, 0.001)       # m, uniform
    position: float = 0.015         # m either way, each axis of the station frame (v4.0's)
    turn: float = 10.0              # deg either way (v4.0's)
    camera_xy: float = 0.0008       # m, sigma per horizontal axis
    camera_xy_clip: float = 0.003   # m, radially
    camera_yaw: float = 0.5         # deg, sigma
    camera_yaw_clip: float = 2.0    # deg
    pick_lateral: float = 0.003     # m either way across the belt (the test cell's run_shift)
    pick_yaw: float = 5.0           # deg either way


@dataclass(frozen=True)
class InsertionActionConfig:
    max_step: float = 0.01          # m per step per axis (0.2 m/s; the cell's vertical moves peak
    #                                 at 7.9 mm per step)
    max_rot: float = 0.05           # rad per step (the search's wiggle needs 0.046)
    max_lead: float = 0.03          # m: the hand target within this of the measured hand, per axis
    max_turn: float = 0.35          # rad: the hand's yaw within this of the aimed yaw
    release_above: float = 0.5      # release action above this lets go
    # v4.1 round 2, the release interlock: a release takes effect only with the module's bottom
    # within this of the nest's floor (m); elsewhere it is ignored, unpenalised, and counted
    # (stats "release_blocked"). None (round 1): a release lets go wherever the module is. The
    # floor's height is the cell's programmed one (the camera's error is horizontal only) and
    # the module sits in the hand within +-0.03 mm, so the cell knows this depth from its own
    # kinematics; the true pose is read here as the same number.
    release_window: float | None = None
    # v4.1 round 2 (user, 2026-11-26), release-and-retract: a release that takes effect opens the
    # fingers and retracts the hand straight up to the carry height as one built-in motion, the
    # cell's own (ScriptedCell: wait grip_steps for the fingers, then vertical() at its speed),
    # as the frozen search's retreat runs it; the episode then ends, judged as always. Its
    # control steps count in the episode's time and the nest-force watch runs through it. False
    # (round 1): after a release the policy moves the open hand itself.
    release_retract: bool = False
    # A SIDE ABLATION only (never in training or a binding result): the release triggered by the
    # cell on seated detection (the industrial PLC way), whatever the policy's release action.
    auto_release: bool = False


@dataclass(frozen=True)
class InsertionComplianceConfig:
    """v4.1 round 2: the learned skill's compliant action layer (an admittance on the hand
    target, as industrial insertion runs on impedance or admittance control; IndustReal, FORGE).
    Read at each control step from the wrist sensor (the force on the held module, without its
    noise): above `contact_force` the hand target may lead the measured hand into the contact
    (along the force) by at most `lead`; above `force` it also backs off along the force by
    `gain` x (F - force), at most `max_backoff` per step. A stiff position-controlled arm
    otherwise keeps pressing wherever its target went (round 1: 30-50 N held at the rim). The
    frozen scripts do not use it: they command the arm through their own control path."""
    enabled: bool = False
    contact_force: float = 2.0      # N: the module is in contact
    force: float = 10.0             # N: above this the target backs off
    # m per N per control step: gain x contact stiffness (~13 N/mm, measured for the search)
    # below 2 keeps the loop stable (scripted_insertion.SearchInsertion.force_gain's rule)
    gain: float = 0.00005
    max_backoff: float = 0.001      # m per control step
    lead: float = 0.001             # m: the target's largest lead into a contact
    approach_zone: float = 0.015    # m above the nest's rim: the slow zone starts here
    approach_lead: float = 0.005    # m: the target's largest lead in the slow zone
    approach_yaw_lead: float = 0.35  # rad: the yaw target's largest lead there (0.35: no limit)
    # the contact reflex between control steps (InsertionEnv._reflex; None: none): every
    # reflex_every physics steps of a policy's step, an external force above reflex_force (N) or
    # twist above reflex_torque (N m) holds the arm where it is until the next control step
    reflex_force: float | None = None
    reflex_torque: float = 3.0
    reflex_every: int = 5
    # the force it complies with: "robot", the external force on the arm and the held module
    # (the Panda's joint-torque estimate; the hand brushing a tester's roof gives way too), or
    # "module", the wrist sensor's force on the module only
    sense: str = "robot"
    # (sense "robot") in yaw, with the external torque about the vertical through the TCP
    torque_contact: float = 0.2     # N m: twisted by a contact
    torque: float = 0.5             # N m: above this the yaw target backs off
    rot_gain: float = 0.0002        # rad per N m per step (x the wrist's ~2000 N m/rad = 0.4 < 2)
    max_rot_backoff: float = 0.005  # rad per step
    yaw_lead: float = 0.0005        # rad: the yaw target's largest lead into a twist (~1 N m)
    # axis_split (after pilot 2): the admittance above acts across the insertion axis only (x, y
    # and yaw); along it (the vertical: the nests' axes are vertical) the policy may always push,
    # force-limited: the hand target stops advancing into a contact once the vertical contact
    # force reaches z_force (no back-off), backs off only above z_backoff_force, and the reflex
    # acts on the force across the axis (above reflex_force), the twist, or a vertical force
    # above reflex_z_force. Pilot 2's policy rubbed the nest's walls while pushing down: the
    # whole-force admittance backed off along the wall's push and its reflex held the arm, so
    # the module stalled 7 mm over the floor.
    axis_split: bool = False
    z_force: float = 15.0           # N
    z_backoff_force: float = 30.0   # N
    reflex_z_force: float = 35.0    # N


@dataclass(frozen=True)
class InsertionCurriculumConfig:
    """v4.1 round 2: the training starts' height curriculum (IndustReal's sampling-based
    curriculum). Each training episode starts with the module's bottom at a height above the
    nest's rim drawn uniformly from [low, the carry start's]; below the rim (negative) the module
    starts engaged: on the true nest's axis, its key to the slot (a partly inserted start; no
    interpenetration), still held; above it, over the believed nest as the aim puts it (the
    camera's error kept). `low` moves with the rolling training success: up `step_up` above
    `raise_above`, down `step_down` below `lower_below` (training/callbacks
    .StartCurriculumCallback, over `window` episodes), within [low_min, the carry start]. The full
    range is always sampled. Training only: evaluation and validation start at the carry height
    (InsertionConfig.for_evaluation)."""
    enabled: bool = False
    low: float = -0.003             # m below (negative) or above the rim: the initial lowest start
    low_min: float = -0.008         # m: the deepest it goes (the rib, 12 mm, stays in the slot)
    step_up: float = 0.005          # m
    step_down: float = 0.003        # m
    raise_above: float = 0.8
    lower_below: float = 0.1
    window: int = 100               # training episodes per decision
    # mode "industreal" (above): `low` moves, the top is the carry start. Mode "reverse" (a
    # reverse curriculum, Florensa et al. 2017; after pilot 2): `low` stays where it is set (the
    # deepest, engaged start) and the top of the range, `high` (m above the rim), starts just over
    # the rim and moves with the rolling success of the curriculum's episodes: x grow above
    # raise_above, / grow below lower_below, within [high_min, the carry start]; and a share
    # `carry_share` of the episodes starts at the carry start itself (the approach practised and
    # its success logged apart; they do not count for the rule).
    mode: str = "industreal"
    high: float = 0.005
    high_min: float = 0.005
    grow: float = 1.5
    carry_share: float = 0.0
    # (reverse mode) which episodes the rule reads: "all" the curriculum's episodes (the engaged
    # or held starts under the rim and those above it; the carry starts never count), or "hover"
    # only the starts at or above the rim (the unload's open-hand hover starts: v4.2 unload round
    # 2, pilot 2, docs/v4_2_unload_r2.md section 5), `window` of them per decision
    raise_on: str = "all"


@dataclass(frozen=True)
class InsertionSensingConfig:
    force_noise: float = 0.1        # N per axis per step (the wrist force-torque sensor)
    torque_noise: float = 0.002     # N m per axis per step


@dataclass(frozen=True)
class InsertionSuccessConfig:
    floor_gap: float = 0.001        # m: the module's bottom within this of the nest's floor
    tilt: float = 2.0               # deg
    slack: float = 0.0002           # m beyond the clearance (stiff contacts' depth; the probe's)
    force_limit: float = 50.0       # N: the damage limit (docs/v4_1_targets.md)
    carry_margin: float = 0.01      # m: the hand back within this of the carry height


@dataclass(frozen=True)
class InsertionRewardConfig:
    insert_z: float = 10.0          # per m the held module's bottom nears the nest's floor
    insert_xy: float = 100.0        # per m its centre nears the nest's centre (capped at 1 cm)
    seat: float = 3.0               # once, the first time the module is seated
    release_seated: float = 1.0     # once, released while seated
    release_unseated: float = 2.0   # once, released while not seated (a penalty)
    retreat: float = 5.0            # per m the hand rises after the release (to the carry height)
    success: float = 10.0           # once, at success (the episode ends)
    force: float = 0.05             # per N of nest force above force_soft, per step
    force_soft: float = 20.0        # N
    damage: float = 10.0            # once, the nest force above the damage limit (ends it)
    failure: float = 5.0            # once, released and the hand up but not seated (ends it)
    collision: float = 0.05         # per step the arm (not the module) touches the tester
    time: float = 0.01              # per step
    action: float = 0.001           # x |hand action|^2
    non_finite: float = 10.0
    # (after pilot 3) per control step the module is seated and still held (0: none). Seated,
    # the potential is flat, so nothing pushed the release's mean over its threshold: pilot 3's
    # deterministic policy seated 20/20 from the carry start and released 0.
    seated_wait: float = 0.0
    # The held progress term ("insert"). "gap" (round 1): insert_z per m of gap closed and
    # insert_xy per m of centring. "keypoints" (round 2): scale x the change of a potential on the
    # module's 4 bottom corners' mean distance d (m) to where they sit when seated (true nest, key
    # in the slot): phi(d) = sum_i w_i (1 - tanh(d / s_i)) over keypoint_scales s_i and
    # keypoint_weights w_i (gentle far, steep in the last millimetres; IndustReal / Isaac Lab).
    # "keypoints_best": scale x the rise of phi above its best so far in the episode (while held):
    # the same total for a straight approach, but wandering away and back costs nothing, so
    # unbiased exploration noise near the nest (where d's random walk drifts outward) is not
    # charged for it.
    progress: str = "gap"
    keypoint_scale: float = 1.0
    keypoint_scales: tuple[float, ...] = (0.1, 0.01, 0.001)
    keypoint_weights: tuple[float, ...] = (5.0, 1.0, 5.0)
    # The collision term. False (round 1): -collision per step the arm (not the module) touches
    # the tester. True (round 2): -collision per N of the arm's largest contact force on the
    # tester above force_soft (at the control step): a light touch costs nothing, a push does.
    collision_force: bool = False


@dataclass(frozen=True)
class InsertionStartConfig:
    carry_height: float = 0.32      # m, TCP (the cell's carry posture)
    settle_steps: int = 10          # control steps held still after the module is put in the hand


@dataclass(frozen=True)
class InsertionConfig:
    variation: InsertionVariationConfig = field(default_factory=InsertionVariationConfig)
    action: InsertionActionConfig = field(default_factory=InsertionActionConfig)
    sensing: InsertionSensingConfig = field(default_factory=InsertionSensingConfig)
    success: InsertionSuccessConfig = field(default_factory=InsertionSuccessConfig)
    reward: InsertionRewardConfig = field(default_factory=InsertionRewardConfig)
    start: InsertionStartConfig = field(default_factory=InsertionStartConfig)
    horizon: int = 600              # policy steps (30 s at 20 Hz: the search's own budget)
    # training only: draw the module's grasp from this pool of real picks (a JSON file written by
    # scripts/make_insertion_sets.py --picks, from a stream apart from the evaluation sets');
    # None: simulate the episode's pick at reset
    pick_pool: str | None = None
    compliance: InsertionComplianceConfig = field(default_factory=InsertionComplianceConfig)
    curriculum: InsertionCurriculumConfig = field(default_factory=InsertionCurriculumConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> InsertionConfig:
        return load_yaml(cls, path)

    def for_evaluation(self) -> InsertionConfig:
        """The task as evaluated: no training curriculum (every episode starts at the carry
        height, the targets' start); everything else, the policy's controller included, kept."""
        return replace(self, curriculum=replace(self.curriculum, enabled=False))


STRETCH = {"camera_xy": 0.0015, "camera_xy_clip": 0.004, "camera_yaw": 1.0,
           "camera_yaw_clip": 3.0}   # insertion_stretch_v1 (docs/v4_1_targets.md)


# --- the scene ----------------------------------------------------------------------------------
def scene_config() -> LineConfig:
    """The bare test cell: robot, rail, conveyor, the three planned testers, one keyed module."""
    return LineConfig(cell=WorkcellConfig(tower_angles=(), n_cubes=1, dressing=False),
                      rail=RailConfig(low=-0.95, high=0.1, visual=False),
                      machines=planned_testers(), keyed_parts=True, part_contact="stiff")


def build_scene() -> Line:
    cfg = scene_config()
    spec = build_line_spec(cfg)
    # as in the test cell (simulation/test_cell.build_test_cell_spec): the fingers never collide
    spec.add_exclude(bodyname1="left_finger", bodyname2="right_finger")
    model = spec.compile()
    line = Line(model, mujoco.MjData(model), cfg.cell)
    line.line = cfg
    line.cubes = [CubeIndices.from_model(model, PART)]
    line.conveyor = Conveyor(line)
    line.rail = RailIndices.from_model(model)
    line.spots = {s.name: s for s in cfg.machines}
    line.machines = {s.name: Machine(model, line.data, s.name, s.config, line.cubes)
                     for s in cfg.machines}
    line.reset_line(_order())
    return line


def _order() -> WorkOrder:
    return WorkOrder(recipes=(), arrivals=(("red", None),))


class InsertionController(ScriptedTending):
    """The cell's scripted controller (ScriptedTending: the pick, the keyed turn, the scripts'
    moves), with hooks for the env: `physics_hook` after every 2 ms physics step (the nest-force
    watch), `pre_hook` before and `control_hook` after every 50 ms control step, and the last
    hand command it solved (`last_command`: world position, quaternion). The physics are
    ScriptedCell.step's, one physics step at a time (mj_step 25 times is mj_step(nstep=25))."""

    def __init__(self, line: Line) -> None:
        super().__init__(line)
        # the testers' cycles play no part in the env's own scene; in the test cell (a live env,
        # InsertionEnv(scene=...)) the cell sets this to its own per-step tick, so its testers,
        # logs and force watch run on while the policy acts, as ScriptedCell.step runs them
        self.on_step = None
        self.physics_hook = self.pre_hook = self.control_hook = None
        # v4.2 (a live env in the test cell, control/cell_actors.LiveActor): the cell's own
        # physics hook (its 2 ms force watch) after the env's; and the cell's speed governor
        # (control/speed_limit.py) on the arm's command. Both None in the env's own scene.
        self.on_physics = None
        self.governor = None
        self.last_command: tuple[np.ndarray, np.ndarray] | None = None

    def _solve(self, pos, quat, seed) -> np.ndarray:
        self.last_command = (np.array(pos, dtype=float), np.array(quat, dtype=float))
        return super()._solve(pos, quat, seed)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            if self.pre_hook is not None:
                self.pre_hook()
            self.d.ctrl[self.arm.arm_actuators] = (self.q_cmd if self.governor is None
                                                   else self.governor(self.q_cmd))
            self.d.ctrl[self.arm.gripper_actuator] = self.grip
            self.cell.conveyor.update()
            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.m, self.d)
                if self.physics_hook is not None:
                    self.physics_hook()
                if self.on_physics is not None:
                    self.on_physics()
            if self.control_hook is not None:
                self.control_hook()
            if self.on_step is not None:
                self.on_step()


def _rz(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _quat_mat(quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=float))
    return R.reshape(3, 3)


def load_pick_pool(path: str | Path) -> dict[str, list[dict]]:
    """A pool of real picks (scripts/make_insertion_sets.py --picks): {tester: [pick, ...]}."""
    data = json.loads(Path(path).read_text())
    pool: dict[str, list[dict]] = {}
    for entry in data["picks"]:
        pool.setdefault(entry["tester"], []).append(entry)
    return pool


# --- the environment ----------------------------------------------------------------------------
class InsertionEnv(gym.Env):
    metadata = {"render_modes": []}
    ACTION_SCHEMA = ACTION_SCHEMA

    def __init__(self, config: InsertionConfig | None = None, scene: Line | None = None) -> None:
        """`scene`: run in an existing scene (the test cell, simulation/test_cell.TestCell: a
        **live** env) instead of the env's own bare one. A live env draws no episodes and is
        never reset: each insertion starts from the scene as it is (`begin_live`), with the
        same start (the aim), observation, action layer, sensing, watches and judgement as
        `reset` and `step` give the env's own episodes (control/test_cell.PolicyInsertion)."""
        self.config = config or InsertionConfig()
        for t in self.config.variation.testers:
            if t not in TESTERS:
                raise ValueError(f"testers must be some of {TESTERS}, not {t!r}")
        self.live = scene is not None
        self.line = scene if scene is not None else build_scene()
        self.model, self.data = self.line.model, self.line.data
        m = self.model
        self.ctl = InsertionController(self.line)
        self.arm = self.ctl.arm
        self.dt = SUBSTEPS * m.opt.timestep
        self.spots = self.line.spots
        self.layouts = (None if self.live else
                        {n: MachineLayout(m, n, s.config) for n, s in self.spots.items()})
        self.nests = (None if self.live else
                      {n: NestLayout(m, n, s.config) for n, s in self.spots.items()})
        # what touches what: the module's collision geoms (`use_part`); each tester's (its body
        # and every body on it: lid or drawer, nest walls) and, for a nest standing on the
        # bench, the bench
        collide = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
        self._collide = collide
        floor = m.geom("floor").id
        self._nest_geoms, self._tester_bodies = {}, {}
        for name, spot in self.spots.items():
            root = m.body(name).id
            bodies = {b for b in range(m.nbody) if m.body_rootid[b] == root}
            mask = np.isin(m.geom_bodyid, list(bodies)) & collide
            if spot.config.nest_floor == 0.0:
                mask[floor] = True
            self._nest_geoms[name] = mask
            self._tester_bodies[name] = bodies | {0}
        hand_root = m.body_rootid[m.body("hand").id]
        self._arm_bodies = {b for b in range(m.nbody) if b and m.body_rootid[b] == hand_root}
        self._fingers = {m.body("left_finger").id, m.body("right_finger").id}
        self._finger_qpos = [int(m.joint(f"finger_joint{k}").qposadr[0]) for k in (1, 2)]
        self._weld = m.equality("assist0").id
        self.pool = (load_pick_pool(self.config.pick_pool)
                     if self.config.pick_pool and not self.live else None)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.episode: dict | None = None
        self.tester = TESTERS[0]
        self.recorder = None
        self._f6 = np.zeros(6)
        self._pyramidal = m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        # round 2's compliant action layer (rest_target): the arm's servo gains, its dofs, the
        # held module's weight
        self._arm_dofs = np.asarray(self.arm.arm_qvel)
        self._kp = m.actuator_gainprm[np.asarray(self.arm.arm_actuators), 0].copy()
        self._hand = m.body("hand").id
        self.use_part(self.line.cubes[0])
        self._jacp = np.zeros((3, m.nv))
        self._jacs = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        self._rest_yaw = 0.0
        self._give = np.zeros(len(self._arm_dofs))
        self._reflex_on, self._substep, self._reflexes = False, 0, 0
        self._retract_due = False
        self.start_low = self.config.curriculum.low     # the curriculum's lowest start (m)
        self.start_high = self.config.curriculum.high   # (reverse) its highest
        self.start_height: float | None = None           # this episode's (None: the carry start)

    def use_part(self, part: CubeIndices) -> None:
        """The module the insertion handles (the env's own scene has one; the test cell
        recycles many bodies): its collision geoms, the robot with it held, its bottom corners
        (round 2's progress potential, in its frame) and its weight (the rest target)."""
        m = self.model
        self.part = part
        self._is_part = np.zeros(m.ngeom, bool)
        self._is_part[(m.geom_bodyid == part.body) & self._collide] = True
        self._robot = np.zeros(m.nbody, bool)             # the arm and the held module
        self._robot[list(self._arm_bodies) + [part.body]] = True
        hx, hy, hz = part.half_size
        self._corners = np.array([[sx * hx, sy * hy, -hz] for sx in (1, -1) for sy in (1, -1)])
        self._part_weight = float(m.body_mass[part.body] * -m.opt.gravity[2])

    # --- the start-height curriculum (training) ---------------------------------------------
    def set_start_low(self, low: float) -> None:
        """The curriculum's lowest start (StartCurriculumCallback, every training env)."""
        self.start_low = float(low)

    def set_start_high(self, high: float) -> None:
        """The reverse curriculum's highest start (m above the rim; StartCurriculumCallback)."""
        self.start_high = float(high)

    # --- episodes -----------------------------------------------------------------------------
    def draw_episode(self, rng: np.random.Generator, tester: str | None = None) -> dict:
        """One episode (JSON-able): the tester and where it stands, its nest, the camera's
        error and the infeed's placement of the module (its grasp: from the pick pool if the
        config has one, else simulated at reset, or by `complete_episode`)."""
        v = self.config.variation

        def sym(x):
            return float(rng.uniform(-x, x))

        drawn = str(v.testers[int(rng.integers(len(v.testers)))])
        tester = tester or drawn
        ep = {
            "tester": tester, "kind": PLANNED_KINDS[tester],
            "clearance": float(rng.uniform(*v.clearance)),
            "chamfer": float(rng.uniform(*v.chamfer)),
            "offset": [sym(v.position), sym(v.position)], "turn": sym(v.turn),
        }
        e = rng.normal(0.0, v.camera_xy, 2)
        r = float(np.linalg.norm(e))
        if r > v.camera_xy_clip:
            e *= v.camera_xy_clip / r
        yaw = float(np.clip(rng.normal(0.0, v.camera_yaw), -v.camera_yaw_clip, v.camera_yaw_clip))
        ep["camera_xy"] = [float(e[0]), float(e[1])]       # m, in the station frame
        ep["camera_yaw"] = float(np.radians(yaw))           # rad
        ep["pick"] = {"lateral": sym(v.pick_lateral), "yaw": float(np.radians(sym(v.pick_yaw)))}
        if self.pool is not None:
            entries = self.pool[tester]
            entry = entries[int(rng.integers(len(entries)))]
            ep["pick"], ep["grasp"] = dict(entry["pick"]), dict(entry["grasp"])
        return ep

    def complete_episode(self, ep: dict) -> dict:
        """The episode with its grasp (simulating its pick if it has none)."""
        if "grasp" in ep:
            return ep
        return {**ep, "grasp": self.simulate_pick(ep)}

    def tester_config(self, ep: dict):
        """The episode's tester as built: the compiled tester with the episode's nest."""
        base = self.spots[ep["tester"]].config
        return replace(base, clearance=ep["clearance"],
                       pocket_straight=base.pocket_depth - ep["chamfer"])

    def _layout(self, ep: dict) -> None:
        """Every tester where the cell has it, with its compiled nest, except the episode's:
        moved and turned as drawn, with the drawn nest."""
        m = self.model
        line_cfg = self.line.line
        for name, spot in self.spots.items():
            xy = line_cfg.station_xy(spot.stop, spot.angle)
            yaw = np.radians(spot.angle)
            cfg = spot.config
            if name == ep["tester"]:
                xy = xy + (_rz(yaw) @ [*ep["offset"], 0.0])[:2]
                yaw += np.radians(ep["turn"])
                cfg = self.tester_config(ep)
            self.layouts[name].place(m, xy, yaw)
            self.nests[name].apply(m, cfg, self.line.machines[name])

    def _station(self, tester: str) -> tuple[float, float]:
        spot = self.spots[tester]
        return float(spot.stop), float(np.radians(spot.angle))

    def camera_belief(self, ep: dict) -> Belief:
        """What the camera measures of the episode's tester (its true nest, with the episode's
        error), and the tester as the cell has it programmed (its nominal nest)."""
        name = ep["tester"]
        m = self.line.machines[name]
        R = self.data.xmat[m.body].reshape(3, 3)
        _, angle = self._station(name)
        err = _rz(angle) @ [*ep["camera_xy"], 0.0]
        return Belief(origin=m.pocket_xyz() + err,
                      yaw=float(np.arctan2(R[1, 0], R[0, 0])) + ep["camera_yaw"],
                      config=self.spots[name].config)

    def simulate_pick(self, ep: dict) -> dict:
        """The cell's pick of the episode's module for its tester: the module arrives on the
        infeed conveyor with the episode's placement, the robot (at rail stop 0, facing the
        infeed) picks it with ScriptedTending.pick_for. Returns the grasp: the grasp assist's
        weld (the module's pose in the hand frame) and the fingers' positions."""
        line, d, ctl = self.line, self.data, self.ctl
        self._detach_hooks()
        line.reset_line(_order())
        self._layout(ep)
        mujoco.mj_forward(self.model, d)
        cfg = line.config
        travel = belt_direction(cfg)
        normal = np.array([-travel[1], travel[0]])
        heading = float(np.arctan2(travel[1], travel[0]))
        start = queue_xy(cfg)[0]
        p = self.part
        d.qpos[p.qpos:p.qpos + 7] = [*(start + ep["pick"]["lateral"] * normal),
                                     p.half_size[2] + cfg.belt_lift,
                                     *_yaw_quat(heading + ep["pick"]["yaw"])]
        d.qvel[p.qvel:p.qvel + 6] = 0.0
        mujoco.mj_forward(self.model, d)
        ctl.q_cmd, ctl.grip = ctl.home.copy(), GRIPPER_OPEN
        ctl.beliefs[ep["tester"]] = self.camera_belief(ep)
        line.conveyor.index()
        ctl.to_carry()
        ctl.swing_to(np.radians(cfg.infeed_angle))
        for _ in range(int(30.0 / ctl.dt)):
            if line.conveyor.ready:
                break
            ctl.step()
        if not line.conveyor.ready:
            raise RuntimeError("the conveyor did not bring the module")
        ctl.pick_for(p, ep["tester"])
        if not line.attached(p):
            raise RuntimeError("the pick did not hold the module")
        eq = self.model.eq_data[self._weld]
        return {"rel_pos": [float(x) for x in eq[3:6]],
                "rel_quat": [float(x) for x in eq[6:10]],
                "fingers": [float(d.qpos[a]) for a in self._finger_qpos]}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.live:
            raise ValueError("a live env (in the test cell) starts with begin_live, not reset")
        super().reset(seed=seed)
        options = options or {}
        if "episode" in options:
            ep, how = dict(options["episode"]), "explicit"
        else:
            ep, how = self.draw_episode(self.np_random, options.get("tester")), "draw"
        if ep["tester"] not in self.spots:
            raise ValueError(f"unknown tester {ep['tester']!r}")
        ep = self.complete_episode(ep)
        # the start's height: given (option "start_height", m of the module's bottom above the
        # nest's rim), or drawn by the curriculum (training), or the carry start (None)
        cur, height = self.config.curriculum, options.get("start_height")
        frac = None
        if height is None and cur.enabled:
            # (reverse: a share of the episodes from the carry start itself)
            if cur.mode != "reverse" or self.np_random.uniform() >= cur.carry_share:
                frac = float(self.np_random.uniform())
        self._start(ep)
        self.start_height = None
        if height is not None or frac is not None:
            top = self.part_height_over_rim()
            if height is None:
                low = min(self.start_low, top)
                high = top if cur.mode != "reverse" else min(max(self.start_high, low), top)
                height = low + frac * (high - low)
            if height < top - 1e-6:
                self._lower(ep, float(height))
                self.start_height = float(height)
        self.episode = ep
        info = {"episode": ep, "start": how, "tester": self.tester}
        if cur.enabled or self.start_height is not None:
            info["start_height"] = self.start_height
        return self.observation(), info

    def _start(self, ep: dict) -> None:
        """The robot at the tester's stop in the carry posture facing it, the module in the hand
        as its pick left it, the tester open (`setup`); then measured by the camera and aimed
        (`_aim_and_begin`)."""
        self.setup(ep)
        self._aim_and_begin(ep["tester"], self.camera_belief(ep))

    def setup(self, ep: dict) -> None:
        """The scene of episode `ep` before the insertion's start: the robot at the tester's
        stop in the carry posture facing it, the module in the hand as its pick left it, the
        tester open, settled (`start.settle_steps`). The test cell's controller arrives at the
        same state by its own moves (control/test_cell.TestCellController.serve)."""
        if self.live:
            raise ValueError("a live env's scene is the test cell's: it sets up no episode")
        m, d, line, ctl = self.model, self.data, self.line, self.ctl
        self._detach_hooks()
        self.tester = name = ep["tester"]
        line.reset_line(_order())
        self._layout(ep)
        stop, angle = self._station(name)
        d.qpos[line.rail.joint_qpos] = stop
        d.ctrl[line.rail.actuator] = stop
        q = ctl.carry.copy()
        q[0] += angle
        d.qpos[self.arm.arm_qpos] = q
        g = ep["grasp"]
        for adr, x in zip(self._finger_qpos, g["fingers"], strict=True):
            d.qpos[adr] = x
        for other, mach in line.machines.items():       # the episode's tester open, others shut
            open_ = mach.cfg.travel if other == name else 0.0
            d.qpos[mach.door_qpos] = open_
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        rel_pos, rel_quat = np.asarray(g["rel_pos"]), np.asarray(g["rel_quat"])
        self._put_part_in_hand(g)
        m.eq_data[self._weld, :3] = 0.0
        m.eq_data[self._weld, 3:6] = rel_pos
        m.eq_data[self._weld, 6:10] = rel_quat
        m.eq_data[self._weld, 10] = line.config.grasp_torquescale   # (as Workcell.attach)
        d.eq_active[self._weld] = 1
        mujoco.mj_forward(m, d)
        for mach in line.machines.values():
            mach.reset()
        if line.spots[name].kind == "drawer":
            line.machines[name].index_open()
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_CLOSED
        d.ctrl[self.arm.arm_actuators] = q
        d.ctrl[self.arm.gripper_actuator] = GRIPPER_CLOSED
        ctl.ik_failures = 0
        ctl.step(self.config.start.settle_steps)

    def _aim_and_begin(self, name: str, belief: Belief) -> None:
        """The insertion's start, shared by the env's episodes and the test cell's insertions
        (`begin_live`): the tester `name` measured as `belief`, the insertion aimed as the
        cell's insertion slot aims it (control/test_cell.aim: over the believed nest at the
        carry height, the wrist turned so the module's key meets the believed slot), the hand
        target and the believed nest frame set, and the clock and watches started."""
        from polypanda.control.test_cell import aim
        ctl = self.ctl
        self.tester = name
        self.belief = belief
        ctl.beliefs = {name: self.belief}
        ctl.last_command = None
        self.aim_xy, self.aim_yaw = aim(ctl, self.part, name)
        if ctl.last_command is None:
            raise RuntimeError("aim did not command the hand")
        self.target = ctl.last_command[0].copy()
        self.target_yaw = float(self.aim_yaw)
        # the believed nest frame: the camera's nest centre on the nest's (programmed) floor
        self.nest_origin = np.array([*self.belief.origin[:2], self.belief.config.nest_floor])
        self.nest_R = _rz(self.belief.yaw)
        self._begin()

    def begin_live(self, part: CubeIndices, tester: str, belief: Belief, q_cmd, grip: float,
                   seed: int | None = None) -> np.ndarray:
        """A live env's insertion (in the test cell) from the scene as it is: the module
        `part` held, the robot at tester `tester`'s stop in the carry posture facing it, the
        tester open and measured as `belief` (the cell's camera), the arm commanded `q_cmd`
        and the gripper `grip` (the cell's controller's). The sensors' noise is seeded by
        `seed` (as `reset(seed=...)` seeds it). Then the same start as `reset`'s
        (`_aim_and_begin`); returns the first observation. `end_live` hands the arm back."""
        if not self.live:
            raise ValueError("begin_live is for a live env (InsertionEnv(scene=...))")
        if tester not in self.spots:
            raise ValueError(f"unknown tester {tester!r}")
        super().reset(seed=seed)
        self._detach_hooks()
        self.use_part(part)
        self.episode = None
        self.start_height = None
        self.ctl.q_cmd, self.ctl.grip = np.array(q_cmd, dtype=float).copy(), float(grip)
        self.ctl.ik_failures = 0
        self._aim_and_begin(tester, belief)
        return self.observation()

    def end_live(self) -> None:
        """After a live insertion: the env's watches off (the arm's command and the grip are
        the cell's to take: ctl.q_cmd, ctl.grip)."""
        self._detach_hooks()
        self._reflex_on = False

    def _begin(self) -> None:
        """The episode's clock, counters and watches start here."""
        self.t0 = float(self.data.time)
        self.steps = 0
        self.released = False
        self.ever_seated = False
        self.stats = {"peak_force": 0.0, "peak_force_ctl": 0.0, "peak_force_total": 0.0,
                      "collision_steps": 0, "lead_clips": 0, "turn_clips": 0}
        if self.config.action.release_window is not None:
            self.stats["release_blocked"] = 0
        if self.config.compliance.enabled:
            self.stats["comply_steps"] = 0
        if self.config.reward.collision_force:
            self.stats["peak_arm_force"] = 0.0
        self._step_peak = 0.0
        self._last_force = 0.0
        self._damaged = False
        self._attach_hooks()
        self._prev = self._potentials()
        self._phi_best = self._prev.get("phi")

    def _put_part_in_hand(self, grasp: dict) -> None:
        """The module where the grasp holds it in the hand (after kinematics)."""
        d, p = self.data, self.part
        hand = self.model.body("hand").id
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, d.xquat[hand], np.asarray(grasp["rel_quat"], dtype=float))
        d.qpos[p.qpos:p.qpos + 7] = [
            *(d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ np.asarray(grasp["rel_pos"])), *quat]

    def rim_height(self) -> float:
        """The true nest's rim (world z)."""
        return float(self.nest_frame()[0][2] + self.spots[self.tester].config.pocket_depth)

    def part_height_over_rim(self) -> float:
        """The held module's lowest point above the nest's rim (m; negative: inside)."""
        d, p = self.data, self.part
        R = d.xmat[p.body].reshape(3, 3)
        return float((d.xpos[p.body] + self._corners @ R.T)[:, 2].min() - self.rim_height())

    def _lower(self, ep: dict, height: float) -> None:
        """A curriculum start (InsertionCurriculumConfig): from the carry start, the hand moved
        down (the arm put there by the cell's IK and settled, the module in the hand as before)
        so the module's bottom is `height` above the rim. Above the rim the hand stays over the
        believed nest as aimed; below it the module is engaged: on the true nest's axis and its
        key to the slot (it fits only there), partly inserted."""
        m, d, ctl, p = self.model, self.data, self.ctl, self.part
        self._detach_hooks()
        origin, _ = self.nest_frame()
        mach = self.line.machines[self.tester]
        goal, yaw = self.target.copy(), float(self.target_yaw)
        # the hand where the aimed command holds it at rest (the servos' static give, ~3 mm
        # sideways and ~6 mm down at the carry posture), not the command itself
        goal -= self.rest_target() - d.site_xpos[self.arm.tcp_site]
        q = ctl.q_cmd.copy()
        for _ in range(3):        # the arm's IK pose, corrected on the module's own pose
            q = ctl._solve(goal, top_down_quat(yaw), q)
            d.qpos[self.arm.arm_qpos] = q
            d.qvel[:] = 0.0
            mujoco.mj_kinematics(m, d)
            self._put_part_in_hand(ep["grasp"])
            mujoco.mj_kinematics(m, d)
            goal[2] -= self.part_height_over_rim() - height
            if height < 0.0:
                key = mach.key_error(p)
                if key is not None:
                    yaw -= np.radians(key)
                goal[:2] -= d.xpos[p.body][:2] - origin[:2]
        q = ctl._solve(goal, top_down_quat(yaw), q)
        d.qpos[self.arm.arm_qpos] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        self._put_part_in_hand(ep["grasp"])
        mujoco.mj_forward(m, d)
        # commanded where the arm rests at this pose under its weight and the module's (the
        # rest target), so it does not sag from where it was put
        self.target, self.target_yaw = self.rest_target(), yaw
        ctl.q_cmd = ctl._solve(self.target, top_down_quat(yaw), q)
        d.ctrl[self.arm.arm_actuators] = ctl.q_cmd
        ctl.step(self.config.start.settle_steps)
        self._begin()

    def _attach_hooks(self) -> None:
        self.ctl.physics_hook = self._watch
        self.ctl.control_hook = self._after_control_step
        self.ctl.pre_hook = self._before_control_step

    def _detach_hooks(self) -> None:
        self.ctl.physics_hook = self.ctl.control_hook = self.ctl.pre_hook = None

    # --- measurements -------------------------------------------------------------------------
    def _nest_contacts(self) -> np.ndarray:
        """The indices of the contacts between the module and the tester or the nest's floor."""
        d = self.data
        if d.ncon == 0:
            return np.zeros(0, dtype=int)
        g = d.contact.geom
        nest = self._nest_geoms[self.tester]
        return np.flatnonzero((self._is_part[g[:, 0]] & nest[g[:, 1]])
                              | (self._is_part[g[:, 1]] & nest[g[:, 0]]))

    def nest_force(self) -> float:
        """The **nest force** now: the largest normal force of a contact between the module and
        the tester (its nest's walls and chamfers, a drawer's tray, the tester's body) or, for a
        nest standing on the bench, the bench under it (N). The measure the cell and the probe
        report (control/test_cell._contact_force, scripts/probe_nest_insertion.ContactMonitor),
        with the nest's floor included on every tester. (With pyramidal friction cones, the
        model's, a contact's normal force is the sum of its pyramid's edge forces, as
        mj_contactForce decodes it; tests check they agree.)"""
        hit = self._nest_contacts()
        if not len(hit):
            return 0.0
        d = self.data
        if self._pyramidal:
            con = d.contact
            adr, dim = con.efc_address[hit], con.dim[hit]
            adr, dim = adr[adr >= 0], dim[adr >= 0]
            if not len(adr):
                return 0.0
            edges = np.where(dim > 1, 2 * (dim - 1), 1)
            if np.all(edges == edges[0]):
                rows = adr[:, None] + np.arange(edges[0])
                return float(np.abs(d.efc_force[rows].sum(axis=1)).max())
        peak = 0.0
        for i in hit:
            mujoco.mj_contactForce(self.model, d, int(i), self._f6)
            peak = max(peak, abs(float(self._f6[0])))
        return peak

    def nest_force_total(self) -> float:
        """The magnitude of the summed contact force between the module and the nest (N)."""
        d, total = self.data, np.zeros(3)
        for i in self._nest_contacts():
            mujoco.mj_contactForce(self.model, d, int(i), self._f6)
            c = d.contact[int(i)]
            on2 = c.frame.reshape(3, 3).T @ self._f6[:3]
            total += on2 if self._is_part[c.geom2] else -on2
        return float(np.linalg.norm(total))

    def _watch(self) -> None:
        """After every physics step: the nest force (and, for a policy's step, the compliant
        layer's contact reflex)."""
        f = self.nest_force()
        self._last_force = f
        if f > self._step_peak:
            self._step_peak = f
            if f > self.stats["peak_force"]:
                self.stats["peak_force"] = f
                if f > self.config.success.force_limit:
                    self._damaged = True
        if self._reflex_on:
            self._substep += 1
            if self._substep % self.config.compliance.reflex_every == 0:
                self._reflex()

    def _reflex(self) -> None:
        """The compliant layer's contact reflex (InsertionComplianceConfig.reflex_force),
        between control steps: if the external force or twist passes its limit, the arm's
        servos are set to hold it where it is (its rest pose: the joints plus their give under
        the weights) for the rest of the control step, so a contact met at speed stops building
        up force (the layer itself acts only at the 20 Hz control steps; a real admittance runs
        at the robot's 1 kHz)."""
        cc = self.config.compliance
        F, tz = self.external_force()
        if cc.axis_split:     # across the axis, the twist, or a vertical push past the limit
            hit = (float(np.hypot(F[0], F[1])) > cc.reflex_force
                   or abs(float(F[2])) > cc.reflex_z_force)
        else:
            hit = float(np.linalg.norm(F)) > cc.reflex_force
        if hit or abs(tz) > cc.reflex_torque:
            d = self.data
            self.joint_give()
            d.ctrl[self.arm.arm_actuators] = d.qpos[self.arm.arm_qpos] + self._give
            self._reflexes += 1

    def joint_give(self) -> np.ndarray:
        """The arm's joints' static give under its own and the held module's weight (rad):
        tau_hold / kp."""
        m, d = self.model, self.data
        dofs = self._arm_dofs
        tau = d.qfrc_bias[dofs].copy()           # gravity (and the small velocity terms)
        mujoco.mj_jac(m, d, self._jacp, None, d.xipos[self.part.body], self._hand)
        tau += self._jacp[2, dofs] * self._part_weight
        self._give = tau / self._kp
        return self._give

    def _before_control_step(self) -> None:
        if self.recorder is not None:
            self.recorder.before_step(self)

    def _after_control_step(self) -> None:
        self.steps += 1
        st = self.stats
        st["peak_force_ctl"] = max(st["peak_force_ctl"], self._last_force)
        if self._last_force > 0.0:
            st["peak_force_total"] = max(st["peak_force_total"], self.nest_force_total())
        st["collision_steps"] += self.arm_touches_tester()
        if not self.line.attached(self.part):
            self.released = True
        if self.recorder is not None:
            self.recorder.after_step(self)

    def arm_touches_tester(self) -> bool:
        """The arm (not the module) touches the tester or the bench."""
        m, d = self.model, self.data
        bodies = self._tester_bodies[self.tester]
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self._arm_bodies and b2 in bodies) or (b2 in self._arm_bodies
                                                             and b1 in bodies):
                return True
        return False

    def arm_force(self) -> float:
        """The largest normal force of a contact between the arm (not the module) and the
        tester or the bench (N), now."""
        m, d = self.model, self.data
        bodies = self._tester_bodies[self.tester]
        peak = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self._arm_bodies and b2 in bodies) or (b2 in self._arm_bodies
                                                             and b1 in bodies):
                mujoco.mj_contactForce(m, d, i, self._f6)
                peak = max(peak, abs(float(self._f6[0])))
        return peak

    def fingers_touch_part(self) -> bool:
        m, d = self.model, self.data
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == self.part.body and b2 in self._fingers) or (
                    b2 == self.part.body and b1 in self._fingers):
                return True
        return False

    def nest_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """The true nest: its centre on its floor (world) and its rotation."""
        site = self.line.machines[self.tester].pocket_site
        return (self.data.site_xpos[site].copy(),
                self.data.site_xmat[site].reshape(3, 3).copy())

    def seat(self) -> dict:
        """The module in the true nest's frame: centre offset (m), gap under it (m), tilt (deg),
        key error (deg), and whether it is seated."""
        d, p, s = self.data, self.part, self.config.success
        origin, R = self.nest_frame()
        rel = R.T @ (d.xpos[p.body] - origin)
        Rp = d.xmat[p.body].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(Rp[2, 2], -1.0, 1.0))))
        gap = float(rel[2] - p.half_size[2])
        mach = self.line.machines[self.tester]
        offset = float(np.abs(rel[:2]).max())
        key = mach.key_error(p)
        seated = (gap < s.floor_gap and tilt < s.tilt and offset <= mach.cfg.clearance + s.slack
                  and (key is None or abs(key) <= mach.cfg.key_tolerance))
        return {"offset": offset, "xy": rel[:2], "gap": gap, "tilt": tilt,
                "key_error": key, "seated": bool(seated)}

    def hand_up(self) -> bool:
        tcp = self.data.site_xpos[self.arm.tcp_site]
        return bool(tcp[2] >= self.config.start.carry_height - self.config.success.carry_margin)

    def outcome(self) -> dict:
        """The insertion judged now: success, or why not (FAILURES)."""
        s = self.seat()
        finite = bool(np.all(np.isfinite(self.data.qpos)))
        released = self.released and not self.line.attached(self.part)
        clear = released and self.hand_up() and not self.fingers_touch_part()
        damaged = self.stats["peak_force"] > self.config.success.force_limit
        success = finite and s["seated"] and clear and not damaged
        failure = (None if success else "non_finite" if not finite else "damage" if damaged
                   else "not_released" if not released else "not_seated" if not s["seated"]
                   else "not_clear")
        seat = {"offset_mm": round(s["offset"] * 1000, 4), "gap_mm": round(s["gap"] * 1000, 4),
                "tilt_deg": round(s["tilt"], 4),
                "key_error_deg": None if s["key_error"] is None else round(s["key_error"], 3)}
        return {"success": bool(success), "failure": failure, "seated": s["seated"],
                "released": bool(released), "hand_up": self.hand_up(),
                "time_s": round(float(self.data.time - self.t0), 3), "steps": self.steps,
                "seat": seat,
                **{k: (round(float(v), 3) if isinstance(v, float) else int(v))
                   for k, v in self.stats.items()}}

    # --- observation ---------------------------------------------------------------------------
    def to_nest(self, v: np.ndarray) -> np.ndarray:
        """A world vector in the believed nest frame."""
        return self.nest_R.T @ v

    def wrench(self) -> np.ndarray:
        """The wrist force-torque sensor: control/scripted_insertion.part_wrench (the force and
        the torque about the module's origin on the module, from everything but the robot,
        world frame), computed the same way with fewer array allocations (tests check they
        agree)."""
        m, d, p = self.model, self.data, self.part.body
        n = d.ncon
        out = np.zeros(6)
        if n == 0:
            return out
        b1, b2 = m.geom_bodyid[d.contact.geom1], m.geom_bodyid[d.contact.geom2]
        hit = np.flatnonzero((b1 == p) | (b2 == p))
        if not len(hit):
            return out
        ox, oy, oz = d.xpos[p]
        for i in hit:
            other = b2[i] if b1[i] == p else b1[i]
            if other in self._arm_bodies:
                continue                                     # the fingers holding it
            mujoco.mj_contactForce(m, d, int(i), self._f6)
            c = d.contact[int(i)]
            f = c.frame.reshape(3, 3).T @ self._f6[:3]
            if b2[i] != p:
                f = -f
            rx, ry, rz = c.pos[0] - ox, c.pos[1] - oy, c.pos[2] - oz
            out[0] += f[0]
            out[1] += f[1]
            out[2] += f[2]
            out[3] += ry * f[2] - rz * f[1]
            out[4] += rz * f[0] - rx * f[2]
            out[5] += rx * f[1] - ry * f[0]
        return out

    def observation(self) -> np.ndarray:
        d, n = self.data, self.config.sensing
        tcp = d.site_xpos[self.arm.tcp_site]
        R = self.nest_R.T @ d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        # (a wrist sensor feels the module only while the hand holds it)
        w = np.zeros(6) if self.released else self.wrench()
        rng = self.np_random
        force = self.to_nest(w[:3]) + rng.normal(0.0, n.force_noise, 3)
        torque = self.to_nest(w[3:]) + rng.normal(0.0, n.torque_noise, 3)
        return np.concatenate([
            d.qpos[self.arm.arm_qpos], d.qvel[self.arm.arm_qvel], self.ctl.q_cmd,
            self.to_nest(tcp - self.nest_origin), R[:, :2].T.flatten(),
            self.to_nest(self.target - self.nest_origin), [self.target_yaw - self.aim_yaw],
            force, torque, [float(self.released)],
            [self.steps / self.config.horizon],
        ]).astype(np.float32)

    # --- a script's commands as actions (evaluation/insertion.record_script) --------------------
    def action_from_command(self) -> np.ndarray:
        """The action that takes the hand target from where it is to the controller's last
        command (the position and yaw a script solved for this control step), and releases if
        the script has just let go."""
        c = self.config.action
        pos, yaw = self.target, self.target_yaw
        if self.ctl.last_command is not None:
            pos = self.ctl.last_command[0]
            seen = closing_yaw(_quat_mat(self.ctl.last_command[1]))
            yaw = self.target_yaw + _wrap(seen - self.target_yaw)
        a = np.zeros(5)
        a[:3] = self.to_nest(pos - self.target) / c.max_step
        a[3] = (yaw - self.target_yaw) / c.max_rot
        a[4] = 1.0 if (not self.released and not self.line.attached(self.part)) else -1.0
        self._command = (np.array(pos, dtype=float), float(yaw))
        return a

    def adopt_command(self) -> None:
        """The hand target becomes the script's command (after action_from_command)."""
        self.target, self.target_yaw = self._command[0].copy(), self._command[1]

    # --- step ----------------------------------------------------------------------------------
    def command(self, action) -> None:
        """Apply one action to the hand target and the grip (no physics)."""
        c, ctl = self.config.action, self.ctl
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        auto = c.auto_release and not self.released and self.seat()["seated"]
        if (a[4] > c.release_above or auto) and not self.released:
            if c.release_window is None or self.seat()["gap"] < c.release_window:
                self.line.detach(self.part)
                ctl.grip = GRIPPER_OPEN
                self._retract_due = c.release_retract
            else:
                self.stats["release_blocked"] += 1
        target = self.target + self.nest_R @ (c.max_step * a[:3])
        yaw = self.target_yaw + c.max_rot * a[3]
        if self.config.compliance.enabled and not self.released:
            target, yaw = self.comply(target, yaw)
        tcp = self.data.site_xpos[self.arm.tcp_site]
        bounded = np.clip(target, tcp - c.max_lead, tcp + c.max_lead)
        self.stats["lead_clips"] += bool(np.any(bounded != target))
        turned = float(np.clip(yaw, self.aim_yaw - c.max_turn, self.aim_yaw + c.max_turn))
        self.stats["turn_clips"] += turned != yaw
        self.target, self.target_yaw = bounded, turned
        ctl.q_cmd = ctl._solve(self.target, top_down_quat(self.target_yaw), ctl.q_cmd)

    def rest_target(self) -> np.ndarray:
        """The hand target that would hold the hand still where it is, in free air (world): the
        measured TCP plus the arm's static deflection, i.e. its joint servos' (kp) give under the
        arm's and the held module's weight, J_tcp (tau_hold / kp). A target this far from the
        hand presses nothing; every mm beyond it into a contact presses with the arm's
        stiffness."""
        m, d, arm = self.model, self.data, self.arm
        dofs = self._arm_dofs
        give = self.joint_give()
        mujoco.mj_jacSite(m, d, self._jacs, self._jacr, arm.tcp_site)
        self._rest_yaw = self.hand_yaw() + float(self._jacr[2, dofs] @ give)
        return d.site_xpos[arm.tcp_site] + self._jacs[:, dofs] @ give

    def hand_yaw(self) -> float:
        """The measured hand's yaw, as the hand target's yaw is counted."""
        meas = closing_yaw(self.data.site_xmat[self.arm.tcp_site].reshape(3, 3))
        return self.target_yaw + _wrap(meas - self.target_yaw)

    def external_force(self) -> tuple[np.ndarray, float]:
        """The summed contact force (N, world) on the robot (the arm, the hand, the fingers) and
        the held module from everything else (the tester, the bench), and its torque about the
        vertical through the TCP (N m): what the Panda's external wrench estimate (from its joint
        torque sensors) reports, here summed from the contacts. Contacts within the robot (the
        fingers on the module) are internal and left out."""
        m, d = self.model, self.data
        out, tz = np.zeros(3), 0.0
        if d.ncon == 0:
            return out, tz
        r1 = self._robot[m.geom_bodyid[d.contact.geom1]]
        r2 = self._robot[m.geom_bodyid[d.contact.geom2]]
        tcp = d.site_xpos[self.arm.tcp_site]
        for i in np.flatnonzero(r1 ^ r2):
            mujoco.mj_contactForce(m, d, int(i), self._f6)
            c = d.contact[int(i)]
            f = c.frame.reshape(3, 3).T @ self._f6[:3]   # on geom2
            if not r2[i]:
                f = -f
            out += f
            tz += float((c.pos[0] - tcp[0]) * f[1] - (c.pos[1] - tcp[1]) * f[0])
        return out, tz

    def _comply_split(self, out: np.ndarray, rest: np.ndarray, F: np.ndarray) -> None:
        """The compliant layer split at the insertion axis (InsertionComplianceConfig
        .axis_split), in place on the new target `out`: across it (x, y) the admittance on the
        horizontal force; along it the target may not advance further into a contact pushing
        with z_force or more (it stays where the last step left it), and backs off only above
        z_backoff_force."""
        cc = self.config.compliance
        Fl = F[:2]
        fl = float(np.linalg.norm(Fl))
        if fl > cc.contact_force:
            n = Fl / fl
            if fl > cc.force:
                out[:2] += n * min(cc.gain * (fl - cc.force), cc.max_backoff)
            lead = float((rest[:2] - out[:2]) @ n)
            if lead > cc.lead:
                out[:2] += n * (lead - cc.lead)
        fz = float(F[2])                        # > 0: the contacts push the robot up
        prev = float(self.target[2])
        if fz >= cc.z_force and out[2] < prev:
            out[2] = prev
        elif fz <= -cc.z_force and out[2] > prev:
            out[2] = prev
        if abs(fz) > cc.z_backoff_force:
            out[2] += np.sign(fz) * min(cc.gain * (abs(fz) - cc.z_backoff_force),
                                        cc.max_backoff)

    def comply(self, target: np.ndarray, yaw: float) -> tuple[np.ndarray, float]:
        """The compliant action layer (InsertionComplianceConfig) on a new hand target, around
        the rest target E (`rest_target`):
        - near the nest (the module's bottom less than `approach_zone` above the rim, or inside)
          the target stays within `approach_lead` of E on each axis: the hand slows to about
          10 x approach_lead per second (the servos' kv/kp = 0.1 s) before it can touch;
        - in contact (the external force F above `contact_force`, n = F / |F|, the contacts'
          push; `sense`: "robot", the force on the arm and the held module from everything else,
          as the Panda estimates its external wrench from its joint torque sensors; "module",
          the wrist sensor's force on the module only) it backs off along n by gain x
          (|F| - force) above `force`, and may not lead E into the contact (along -n) by more
          than `lead`;
        - (sense "robot") the same in yaw with the external torque T about the vertical
          through the TCP: above `torque_contact` the yaw target may not lead the rest yaw into
          the twist by more than `yaw_lead`, and above `torque` it backs off by rot_gain x
          (|T| - torque). The wrist is very stiff in yaw (joint 7's kp 2000 N m/rad: 0.01 rad
          twists the hand with ~20 N m), so a turn that wedges the hand or the module's key is
          held to a few N m."""
        cc = self.config.compliance
        out = target.copy()
        rest = self.rest_target()
        if self.part_height_over_rim() < cc.approach_zone:
            out = np.clip(out, rest - cc.approach_lead, rest + cc.approach_lead)
            yaw = float(np.clip(yaw, self._rest_yaw - cc.approach_yaw_lead,
                                self._rest_yaw + cc.approach_yaw_lead))
        if cc.sense == "robot":
            F, tz = self.external_force()
        else:
            F, tz = self.wrench()[:3], 0.0
        if cc.axis_split:
            self._comply_split(out, rest, F)
        else:
            f = float(np.linalg.norm(F))
            if f > cc.contact_force:
                n = F / f
                if f > cc.force:
                    out += n * min(cc.gain * (f - cc.force), cc.max_backoff)
                lead = float((rest - out) @ n)
                if lead > cc.lead:
                    out += n * (lead - cc.lead)
        turned = yaw
        if abs(tz) > cc.torque_contact:
            s = float(np.sign(tz))                  # the contacts twist the hand this way
            if abs(tz) > cc.torque:
                turned += s * min(cc.rot_gain * (abs(tz) - cc.torque), cc.max_rot_backoff)
            lead = s * (self._rest_yaw - turned)     # how far the target twists into them
            if lead > cc.yaw_lead:
                turned += s * (lead - cc.yaw_lead)
        if np.any(out != target) or turned != yaw:
            self.stats["comply_steps"] += 1
        return out, turned

    def step(self, action):
        r = self.config.reward
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        released_before = self.released
        steps_before = self.steps
        self._step_peak = 0.0
        self._retract_due = False
        self.command(a)
        cc = self.config.compliance
        self._reflex_on = cc.enabled and cc.reflex_force is not None and not self.released
        self._substep = 0
        try:
            self.ctl.step()
        finally:
            self._reflex_on = False
        if self._reflexes:
            self.stats["reflexes"] = self.stats.get("reflexes", 0) + self._reflexes
            self._reflexes = 0
        retracted = self._retract_due
        if retracted:
            self.retract()
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            info = {"is_success": False, "failure": "non_finite", "reward_terms": {},
                    "stats": dict(self.stats), "outcome": None}
            return (np.zeros(self.observation_space.shape, np.float32), -r.non_finite, True,
                    False, info)
        terms, terminated, out, now = self.judge(a, released_before)
        if retracted:
            # the retract's control steps are the episode's time too; the episode ends here
            terms["time"] = -r.time * (self.steps - steps_before)
            terminated = True
        truncated = not terminated and self.steps >= self.config.horizon
        if out is None and (terminated or truncated):
            out = self.outcome()
        info = {
            "is_success": bool(out is not None and out["success"]),
            "failure": None if out is None else out["failure"],
            "outcome": out, "seated": now["seated"], "released": now["released"],
            "nest_force": self._step_peak, "stats": dict(self.stats), "reward_terms": terms,
        }
        if self.config.curriculum.enabled:      # (for the curriculum's callback: None = carry)
            info["start_height"] = self.start_height
        return self.observation(), float(sum(terms.values())), terminated, truncated, info

    def retract(self) -> None:
        """Release-and-retract (InsertionActionConfig.release_retract), after the control step
        that let go: the fingers open for the cell's grip_steps, then the hand goes straight up
        to the carry height (ScriptedCell.vertical, the cell's own move at its speed), as the
        frozen search's retreat does. The nest-force watch runs through it."""
        ctl = self.ctl
        ctl.step(ctl.config.grip_steps)
        tcp = self.data.site_xpos[self.arm.tcp_site]
        ctl.vertical(tcp[:2].copy(), ctl.config.carry_height, self.target_yaw)
        if ctl.last_command is not None:
            self.target = ctl.last_command[0].copy()

    def judge(self, a: np.ndarray, released_before: bool) -> tuple[dict, bool, dict | None,
                                                                    dict]:
        """The control step just taken, judged: its reward terms, whether it ends the episode,
        the outcome if decided, the new potentials. (Also scores a script's own run, step by
        step: scripts/insertion_reward_gate.py.)"""
        r = self.config.reward
        now, prev = self._potentials(), self._prev
        held = not now["released"] and not prev["released"]
        after = now["released"] and prev["released"]
        if r.progress == "keypoints":
            insert = r.keypoint_scale * (now["phi"] - prev["phi"]) if held else 0.0
        elif r.progress == "keypoints_best":
            insert = 0.0
            if held and now["phi"] > self._phi_best:
                insert = r.keypoint_scale * (now["phi"] - self._phi_best)
                self._phi_best = now["phi"]
        else:
            insert = (r.insert_z * (prev["gap"] - now["gap"])
                      + r.insert_xy * (prev["xy"] - now["xy"])) if held else 0.0
        terms = {
            "insert": insert,
            "seat": r.seat if now["seated"] and not self.ever_seated else 0.0,
            "release": ((r.release_seated if now["seated"] else -r.release_unseated)
                        if now["released"] and not released_before else 0.0),
            "retreat": r.retreat * (now["height"] - prev["height"]) if after else 0.0,
            "force": -r.force * max(0.0, self._step_peak - r.force_soft),
            "collision": self._collision_term(),
            "time": -r.time,
            "action": -r.action * float(a[:4] @ a[:4]),
        }
        if r.seated_wait and now["seated"] and not now["released"]:
            terms["seated_wait"] = -r.seated_wait
        self.ever_seated |= now["seated"]
        self._prev = now
        out = None
        terminated = False
        if self._damaged:
            terms["damage"] = -r.damage
            terminated = True
        elif now["released"] and self.hand_up():
            out = self.outcome()
            if out["success"]:
                terms["success"] = r.success
                terminated = True
            elif out["failure"] == "not_seated":
                terms["failure"] = -r.failure
                terminated = True
        return terms, terminated, out, now

    def _collision_term(self) -> float:
        r = self.config.reward
        if not r.collision_force:
            return -r.collision if self.arm_touches_tester() else 0.0
        f = self.arm_force()
        self.stats["peak_arm_force"] = max(self.stats["peak_arm_force"], f)
        return -r.collision * max(0.0, f - r.force_soft)

    def keypoint_distance(self) -> float:
        """The mean distance (m) of the module's 4 bottom corners from where they sit when it is
        seated: on the true nest's floor, centred, its key in the slot."""
        d, p = self.data, self.part
        origin, R = self.nest_frame()
        Rp = R.T @ d.xmat[p.body].reshape(3, 3)
        now = R.T @ (d.xpos[p.body] - origin) + self._corners @ Rp.T
        seated = (np.array([0.0, 0.0, p.half_size[2]])
                  + self._corners @ _rz(self.line.machines[self.tester].cfg.key_yaw).T)
        return float(np.linalg.norm(now - seated, axis=1).mean())

    def keypoint_potential(self, distance: float) -> float:
        r = self.config.reward
        return float(sum(w * (1.0 - np.tanh(distance / s))
                         for s, w in zip(r.keypoint_scales, r.keypoint_weights, strict=True)))

    def _potentials(self) -> dict:
        d, p = self.data, self.part
        origin, R = self.nest_frame()
        rel = R.T @ (d.xpos[p.body] - origin)
        s = self.seat()
        out = {"released": self.released, "seated": s["seated"],
               "gap": float(np.clip(rel[2] - p.half_size[2], 0.0, 0.3)),
               "xy": float(min(np.linalg.norm(rel[:2]), 0.01)),
               "height": float(min(d.site_xpos[self.arm.tcp_site][2],
                                   self.config.start.carry_height))}
        if self.config.reward.progress in ("keypoints", "keypoints_best"):
            out["keypoints"] = self.keypoint_distance()
            out["phi"] = self.keypoint_potential(out["keypoints"])
        return out
