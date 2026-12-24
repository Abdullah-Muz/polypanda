"""CellPlaceEnv (v4.2): the sort skill, placing a held module into a tray pocket or the FAIL bin
(docs/v4_2_plan.md, section 4.1; docs/v4_2_place_env.md has the design). Task `cell_place`
(control/cell_actors.SKILL_TASKS["place"]).

**Built on the insertion's environment** (environments/insertion.InsertionEnv, v4.1's proven
recipe, docs/insertion_env.md): the class reuses its action layer (the persistent hand target,
the compliant axis-split admittance with its contact reflex, the release interlock and
release-and-retract), its wrist sensor, its external-force estimate, its reward machinery
(potential-based keypoint progress, force and time costs) and its reverse start curriculum,
pointed at a pocket instead of a nest. What is the place's own is below.

**Scene.** The test cell itself (simulation/test_cell.TestCell) with the v4.2 options: physical
pockets in the PASS (2 x 4) and REWORK (2 x 2) trays (1 mm per side, 1.5 mm lead-in, 8 mm walls),
the FAIL bin, the stiffer grasp (torque scale 5), no testers or dressing (they play no part in a
place), `n_bodies` modules (the held one and up to 7 neighbours). A **live** env
(`CellPlaceEnv(config, scene=cell)`) runs on the cell's own scene instead (the place slot,
control/cell_actors.PolicyPlace).

**An episode** (`draw_episode`, replayed exactly with reset option `episode`):
- the target: the PASS tray, the REWORK tray or the FAIL bin (weighted), and a pocket of it,
  uniformly (all 8 PASS and 4 REWORK pockets);
- the tray partly filled: as the cell fills it (every pocket before the target; `fill_cell`) or
  each other pocket at random (`fill_each`); each neighbour seated within its clearance, turned
  up to 1 deg, its rib any of the four ways;
- the target tray's pose: moved up to `tray_offset` along each of its axes and turned up to
  `tray_turn` (an operator's tray on the bench's stops); the cell's trays stand at their nominal
  poses (evaluation sets may keep this or not);
- **the hand-off**: the robot and the module as the cell hands them to the place slot, drawn from
  a pool of the cell's real states (`handoff_pool`, scripts/make_cell_place_handoffs.py): a
  module seated in a tester's nest unloaded by the compliant camera-aimed pull (the stiffer
  grasp), presented to the vision camera by the cell's presentation under realistic sensing,
  then driven to the target's station: its pose in the hand (the weld as the unload engaged it),
  the fingers, the arm's posture (the wrist as the presentation left it), and **the cell's
  belief of the module's place in the hand** (the unload grasp's, control/sensing.InHand).
**The pocket's camera estimate** (centre sigma 0.8 mm per axis clipped at 3 mm, the tray's yaw
sigma 0.5 deg clipped at 2 deg: control/sensing.CameraModel, as the cell's place has it) is the
episode's sensor noise, drawn at the start from the env's own stream (reset's seed; in the cell,
the place skill's stream), so a live env and the env's own episode draw it alike.

**The start** (the same for a policy and the scripted place, `_begin_target`): the module held at
the target station's rail stop (the FAIL bin: facing it), the hand at the carry height; the
pocket estimated; the place **aimed** as the scripted place aims it (control/tray_place
.aim_at_pocket: over the believed pocket at the carry height, turned so the module, believed
square in the hand, is square to the believed tray; the bin: over its believed centre, the wrist
kept). Time and force are counted from there, as the insertion's.

**Observation** (OBS_LAYOUT, schema cell-place-v1-54d), in the **believed target frame** (origin
the camera's estimate of the pocket's centre on its floor; the bin's on the bench; axes along
the believed tray):
- the arm: joints q, velocities dq, commanded targets q_cmd;
- the hand: TCP position and rotation (6-D), the commanded hand target and its yaw from the
  aimed yaw;
- the module: where the cell believes its bottom's centre is (the TCP and the in-hand belief),
  and the in-hand belief itself (its centre in the TCP frame);
- the wrist force-torque sensor (the insertion's: the force and torque on the held module from
  everything but the fingers, with its noise; zero once released) and the external force on
  the robot (the Panda's joint-torque estimate, summed from the contacts, with 0.5 N of noise):
  the tray force as the robot can sense it;
- the target (PASS tray, REWORK tray, FAIL bin, one-hot), released, the elapsed share of the
  budget.
Not observed: the pocket's and the tray's true pose, the module's true place in the hand, the
neighbours.

**Action** (cell-place-v1-5d): the insertion's (dx, dy, dz, dyaw in the believed target frame,
release), through the insertion's compliant action layer, the cell's IK and the cell's shared
speed limits (control/speed_limit.SpeedGovernor on the env's controller; in the cell, the cell's
own governor). The release interlock: a release lets go only with the module's bottom believed
within `release_window` of the pocket's floor (inside the walls; held up on a wall's top it is
7.5 mm or more up), or over the bin's mouth.

**Success** (`outcome`): the module **seated in its pocket by the cell's physical in-pocket rule**
(simulation/test_cell.pocket_holding: on the floor within 1 mm, upright within 3 deg, its centre
within the clearance + 0.5 mm of the pocket's centre along both tray axes, in the true tray's
frame) or, for the bin, in the bin (Workcell.in_bin); released; the hand back at the carry height
and clear of it; **no neighbour knocked** (each moved less than 1 mm and turned less than 2 deg);
**the tray force never above the limit** (50 N: the module's largest contact normal force on the
tray or a neighbour, every 2 ms physics step); within the budget (15 s).

**Reward** (the insertion's recipe; terms in info["reward_terms"]): the keypoint progress
potential on the module's 4 bottom corners against where they sit seated (the true pocket,
squared to the tray; the bin: the module's centre against the drop point over its mouth), a seat
bonus, a release bonus, success, the force penalty above 20 N, damage (over the limit) and
knocked-neighbour terminations, a small time cost, the seated-and-still-held cost.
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
from polypanda.control.sensing import CameraModel, InHand, in_hand_truth
from polypanda.control.speed_limit import SpeedGovernor, SpeedLimitConfig
from polypanda.control.tray_place import Pocket, TrayPlaceConfig, _tcp_rotation, aim_at_pocket
from polypanda.environments.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from polypanda.environments.insertion import (
    SUBSTEPS,
    InsertionActionConfig,
    InsertionComplianceConfig,
    InsertionController,
    InsertionCurriculumConfig,
    InsertionEnv,
    InsertionRewardConfig,
    InsertionStartConfig,
    _rz,
    _wrap,
)
from polypanda.simulation.scenes import CubeIndices, cube_yaw
from polypanda.simulation.test_cell import (
    MODULE_HALF,
    POCKET_ON_FLOOR,
    POCKET_SLACK,
    POCKET_UPRIGHT,
    TRAY_FLOOR,
    TestCell,
    cell_config,
)
from polypanda.simulation.workcell import _yaw_quat

OBS_LAYOUT = (
    ("q", 7), ("dq", 7), ("q_cmd", 7),
    ("tcp", 3), ("tcp_rot6", 6), ("target", 3), ("target_yaw", 1),
    ("module", 3), ("in_hand", 3),
    ("force", 3), ("torque", 3), ("ext_force", 3),
    ("where", 3), ("released", 1), ("time", 1),
)
OBS_DIM = sum(n for _, n in OBS_LAYOUT)
OBS_SCHEMA = f"cell-place-v1-{OBS_DIM}d"
OBS_SLICES = {
    name: slice(start, start + n)
    for (name, n), start in zip(
        OBS_LAYOUT, np.cumsum([0] + [n for _, n in OBS_LAYOUT[:-1]]), strict=True)
}
ACTION_SCHEMA = "cell-place-v1-5d"   # dx, dy, dz, dyaw in the believed target frame; release
TARGETS = ("pass_tray", "rework_tray", "fail_bin")
TRAYS = {"pass_tray": "pass", "rework_tray": "rework"}
STATIONS = {"pass_tray": "tray", "rework_tray": "rework", "fail_bin": "fail_bin"}
FAILURES = ("damage", "knocked", "not_seated", "not_released", "not_clear", "non_finite")
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POOL = "data/handoff/cell_place_handoffs_train_v1.json"


# --- configuration ------------------------------------------------------------------------------
@dataclass(frozen=True)
class PlaceVariationConfig:
    """The episode distribution (training; the evaluation sets are drawn from it later)."""
    targets: tuple[str, ...] = TARGETS
    target_weights: tuple[float, ...] = (0.6, 0.3, 0.1)   # per target (renormalised)
    fill_cell: float = 0.5          # share of episodes whose tray is filled as the cell fills it
    fill_each: float = 0.5          # else each other pocket holds a module with this chance
    tray_offset: float = 0.002      # m either way along each of the target tray's axes
    tray_turn: float = 1.0          # deg either way
    camera_xy: float = 0.0008       # m, sigma per horizontal axis (the pocket's estimate)
    camera_xy_clip: float = 0.003   # m, radially
    camera_yaw: float = 0.5         # deg, sigma (the tray's yaw)
    camera_yaw_clip: float = 2.0    # deg
    # the hand-offs: a pool of the cell's real states (scripts/make_cell_place_handoffs.py); a
    # relative path is taken from the repository's root
    handoff_pool: str = DEFAULT_POOL
    # v4.2 place round 2 (user, 2026-12-03; docs/v4_2_place_r2.md): the share of FAIL-bin
    # episodes whose hand-off is a flipped one (the module's rib at pi, `flipped_handoff`), drawn
    # from the pool's flipped / other hand-offs; trays unchanged. TRAINING ONLY: for_evaluation
    # drops it, so validation and every probe draw from the pool as it is. None: the pool as it
    # is (every earlier run; the draw unchanged). Round 1's seed 2 never learned the flipped bin
    # start (0/10), 17 % of the pool and so about 4 % of the training episodes.
    bin_flip_share: float | None = None


def flipped_handoff(handoff: dict) -> bool:
    """A hand-off with the module turned half a turn in the hand (its belief's rib at pi): the
    bin's aim keeps the wrist, so the hand faces the bin half a turn round from the usual."""
    return bool(np.cos(float(handoff["belief_rib"])) < -0.5)


@dataclass(frozen=True)
class PlaceSensingConfig:
    force_noise: float = 0.1        # N per axis per step (the wrist force-torque sensor)
    torque_noise: float = 0.002     # N m per axis per step
    ext_force_noise: float = 0.5    # N per axis per step (the joint-torque external estimate)


@dataclass(frozen=True)
class PlaceSuccessConfig:
    """The physical in-pocket rule (simulation/test_cell.pocket_holding's numbers) and the
    rest of success."""
    floor_gap: float = POCKET_ON_FLOOR        # m: the bottom within this of the floor
    tilt: float = POCKET_UPRIGHT              # deg
    slack: float = POCKET_SLACK               # m beyond the clearance
    force_limit: float = 50.0                 # N: the tray force (2 ms); the fair script's max
    #                                           45 N in 300 places (docs/v4_2_baselines.md)
    neighbour_shift: float = 0.001            # m: a neighbour moved this far is knocked
    neighbour_turn: float = 2.0               # deg: ... or turned (tilted or yawed) this far
    carry_margin: float = 0.01                # m: the hand back within this of the carry height


@dataclass(frozen=True)
class PlaceRewardConfig(InsertionRewardConfig):
    """The insertion's reward (configs/insertion_v2.yaml's recipe as the defaults) plus the
    knocked neighbour."""
    progress: str = "keypoints"
    keypoint_scales: tuple[float, ...] = (0.1, 0.03, 0.001)
    keypoint_weights: tuple[float, ...] = (4.0, 2.0, 5.0)
    release_unseated: float = 0.0
    force: float = 0.02
    collision: float = 0.02
    collision_force: bool = True
    time: float = 0.005
    action: float = 0.0002
    seated_wait: float = 0.03
    knock: float = 5.0              # once, a neighbour knocked (the episode ends)
    # Place v2 round 2's one change (docs/v4_4_amendment_1.md): where a FAIL-bin episode pays
    # `seated_wait`. The bin's "seated" is only "over its footprint", at any height, so a held
    # module costs from the first step, and carrying it away from the bin stops the cost (round
    # 1's pilot: every flipped bin start). TRAINING ONLY: for_evaluation puts it back to "over";
    # the trays' cost is unchanged by it. "over" (the default): as before. "release_ready": only
    # where the interlock would let go. "held": at every held step, wherever the module is, so
    # that every place over the bin pays what it paid before and leaving it saves nothing
    bin_wait: str = "over"


BIN_WAITS = ("over", "release_ready", "held")      # PlaceRewardConfig.bin_wait


def _action_default() -> InsertionActionConfig:
    return InsertionActionConfig(release_above=0.0, release_window=0.005, release_retract=True)


def _compliance_default() -> InsertionComplianceConfig:
    return InsertionComplianceConfig(
        enabled=True, approach_lead=0.003, reflex_force=20.0, reflex_every=1, axis_split=True)


def _curriculum_default() -> InsertionCurriculumConfig:
    return InsertionCurriculumConfig(
        enabled=True, mode="reverse", low=-0.004, low_min=-0.004, high=0.005, high_min=0.005,
        grow=1.5, raise_above=0.7, lower_below=0.2, carry_share=0.15)


@dataclass(frozen=True)
class CellPlaceConfig:
    """The place env. Defaults: the insertion's round-2 recipe (configs/insertion_v2.yaml) for
    the action layer, the curriculum and the reward, the v4.2 cell (real 1 mm pockets, the
    stiffer grasp, the proposed speed limits)."""
    variation: PlaceVariationConfig = field(default_factory=PlaceVariationConfig)
    action: InsertionActionConfig = field(default_factory=_action_default)
    compliance: InsertionComplianceConfig = field(default_factory=_compliance_default)
    curriculum: InsertionCurriculumConfig = field(default_factory=_curriculum_default)
    sensing: PlaceSensingConfig = field(default_factory=PlaceSensingConfig)
    success: PlaceSuccessConfig = field(default_factory=PlaceSuccessConfig)
    reward: PlaceRewardConfig = field(default_factory=PlaceRewardConfig)
    start: InsertionStartConfig = field(default_factory=InsertionStartConfig)
    horizon: int = 300              # policy steps (15 s at 20 Hz; the fair script takes 7.8 s)
    # the cell's options (its own scene; a live env uses the cell's)
    tray_clearance: float = 0.001
    tray_chamfer: float = 0.0015
    grasp_torquescale: float = 5.0
    n_bodies: int = 8               # the held module and up to 7 neighbours
    # the shared speed limits (control/speed_limit.py) on the env's controller (None: off)
    speed_limit: SpeedLimitConfig | None = field(default_factory=SpeedLimitConfig.proposed)
    # v4.2: the speed-matched scripts (control/fast_scripts.py) on the env's controller: the
    # scripted aim at the start and the scripted place (evaluation/cell_place.run_script) as the
    # cell runs them with TestCellController(fast_scripts=True); off by default
    fast_scripts: bool = False
    # v4.2 place round 1 (user, 2026-12-01; docs/v4_2_place_r1.md): the release-and-retract's
    # built-in rise inside the place's speed-matched scope (`retract`), the same FastScripts
    # profile as the scripted place's own rise to the carry height (control/tray_place
    # .place_from_aim), then the hand let arrive. Needs fast_scripts. Off by default: the rise
    # at the cell's phase-1 pace, as InsertionEnv.retract runs it
    fast_retract: bool = False
    # v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): the "Zo" input clamp (the
    # user's design (ii), 2026-12-12). A place training pool (a path, as handoff_pool's): the
    # in-hand belief's z (along the fingers) in the policy's OBSERVATION is clipped to the min
    # and max of `belief_offset` z over it (control/cell_actors.place_clamp_range(pool, 2)); the
    # env's own belief, which the release interlock reads (`release_allowed`), keeps its z.
    # Training and evaluation alike (for_evaluation keeps it), so a run trained with it is
    # observed the same way live in the cell. None (the default): off, v4.2's observation
    obs_z_clamp_pool: str | None = None
    # v4.4 plumbing (docs/v4_4_code_notes_tools5.md; NOT pre-registered): place v2 round 2's
    # pre-named change (e2), the release interlock "over the pocket" (docs/v4_4_preregistration.md
    # section 3; docs/v4_2_place_r2.md section 9 item 1; docs/future_place_tolerance.md (e2) on
    # future-place-tolerance): over a tray, a release also needs the module believed within this
    # half-width (m) of the believed pocket's centre along each of the believed tray's axes, as the
    # bin's already needs the module over its mouth, so a release on a wall's top is refused. The
    # module is where the cell believes it (the TCP and the env's own in-hand belief, the unclipped
    # z, as the height check reads it); the pocket is the camera's estimate. The bin's rule is
    # unchanged. Training and evaluation alike (an action-layer rule: for_evaluation keeps it).
    # None (the default): off, round 1's interlock exactly.
    release_over_pocket: float | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> CellPlaceConfig:
        return load_yaml(cls, path)

    def for_evaluation(self) -> CellPlaceConfig:
        """The task as evaluated: no training curriculum (every episode starts at the carry
        height, aimed), the hand-offs drawn from the pool as it is (no bin_flip_share), the bin's
        waiting cost as it was (no training-only `reward.bin_wait`); the policy's controller
        kept."""
        return replace(self, curriculum=replace(self.curriculum, enabled=False),
                       variation=replace(self.variation, bin_flip_share=None),
                       reward=replace(self.reward, bin_wait="over"))


def scene_config(cfg: CellPlaceConfig):
    """The env's own scene: the test cell with real pockets, the stiffer grasp, no testers or
    dressing."""
    return cell_config(testers=(), tray_walls=True, tray_clearance=cfg.tray_clearance,
                       tray_chamfer=cfg.tray_chamfer, dressing=False, n_bodies=cfg.n_bodies,
                       grasp_torquescale=cfg.grasp_torquescale)


def load_handoffs(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    return json.loads(p.read_text())["handoffs"]


class PlaceController(InsertionController):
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


def standin_policy(obs: np.ndarray) -> np.ndarray:
    """A deterministic stand-in policy from the observation (tests, the smoke run): the believed
    module towards the believed target's centre and down, the release asked for throughout (the
    interlock lets it act only near the floor or over the bin)."""
    module = obs[OBS_SLICES["module"]]
    a = np.zeros(5)
    a[:2] = np.clip(-module[:2] / 0.01, -1.0, 1.0)
    a[2] = -1.0
    a[4] = 1.0
    return a


# --- the environment ----------------------------------------------------------------------------
class CellPlaceEnv(InsertionEnv):
    metadata = {"render_modes": []}
    ACTION_SCHEMA = ACTION_SCHEMA

    def __init__(self, config: CellPlaceConfig | None = None, scene: TestCell | None = None
                 ) -> None:
        """`scene`: run live in the test cell (TestCell with `tray_walls`) instead of the env's
        own scene: no episodes drawn, never reset; each place starts from the cell as it is
        (`begin_live`), with the same start, observation, action layer, watches and judgement
        as the env's own episodes."""
        gym.Env.__init__(self)
        self.config = config or CellPlaceConfig()
        rop = self.config.release_over_pocket
        if rop is not None and not (np.isfinite(rop) and rop > 0):
            raise ValueError(f"release_over_pocket {rop!r}: a half-width over 0 m, or None (off)")
        if rop is not None and self.config.action.release_window is None:
            raise ValueError("release_over_pocket needs the release interlock on "
                             "(action.release_window)")
        if self.config.reward.bin_wait not in BIN_WAITS:
            raise ValueError(f"reward.bin_wait {self.config.reward.bin_wait!r}: one of {BIN_WAITS}")
        v = self.config.variation
        for t in v.targets:
            if t not in TARGETS:
                raise ValueError(f"targets must be some of {TARGETS}, not {t!r}")
        self.live = scene is not None
        self.line = scene if scene is not None else TestCell.build(scene_config(self.config))
        if not self.line.cell_config.tray_walls:
            raise ValueError("the place env needs physical pockets (TestCellConfig.tray_walls)")
        self.model, self.data = self.line.model, self.line.data
        m = self.model
        self.ctl = PlaceController(self.line)
        self.arm = self.ctl.arm
        self.dt = SUBSTEPS * m.opt.timestep
        if self.config.speed_limit is not None:
            self.ctl.speed_limit = self.config.speed_limit
            if not self.live:          # (live: the cell's own governor, control/cell_actors)
                self.ctl.governor = SpeedGovernor(self.config.speed_limit, self.ctl.ik, self.dt)
        if self.config.fast_scripts:
            from polypanda.control.fast_scripts import FastScripts
            if self.config.speed_limit is None:
                raise ValueError("fast_scripts needs the speed limits on (speed_limit)")
            self.ctl.fast = FastScripts()
        if self.config.fast_retract and not self.config.fast_scripts:
            raise ValueError("fast_retract needs the speed-matched scripts (fast_scripts)")
        self.cell_cfg = self.line.cell_config
        self._collide = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
        hand_root = m.body_rootid[m.body("hand").id]
        self._arm_bodies = {b for b in range(m.nbody) if b and m.body_rootid[b] == hand_root}
        self._fingers = {m.body("left_finger").id, m.body("right_finger").id}
        self._finger_qpos = [int(m.joint(f"finger_joint{k}").qposadr[0]) for k in (1, 2)]
        # each target's fixture: its root body and every body on it
        self._fixture = {}
        for where, body in (("pass_tray", "pass_tray"), ("rework_tray", "rework_tray"),
                            ("fail_bin", "reject_bin")):
            root = m.body(body).id
            self._fixture[where] = (root, {b for b in range(m.nbody)
                                           if m.body_rootid[b] == root})
        self._nominal = {w: (m.body_pos[r].copy(), m.body_quat[r].copy())
                         for w, (r, _) in self._fixture.items()}
        # each tray's pockets in its own frame (the cell's layout)
        self._pockets = {}
        for where, which in TRAYS.items():
            st = getattr(self.cell_cfg, STATIONS[where])
            c, a = self.cell_cfg.xy(st), np.radians(st.angle)
            self._pockets[where] = [(_rz(a).T @ [*(p - c), 0.0])[:2]
                                    for p in self.cell_cfg.tray_pockets(which)]
        self.pool = None if self.live else load_handoffs(v.handoff_pool)
        # v4.4 plumbing: the Zo input clamp's (lo, hi) in m (`observed_belief`), or None: off.
        # From the config's obs_z_clamp_pool; control/cell_actors.PolicyPlace sets it on a live
        # env whose run was trained without it (the (iii) baseline arm, ZoBaselinePlace)
        self.obs_z_range: tuple[float, float] | None = None
        if self.config.obs_z_clamp_pool is not None:
            from polypanda.control.cell_actors import place_clamp_range
            self.obs_z_range = place_clamp_range(self.config.obs_z_clamp_pool, 2)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.episode: dict | None = None
        self.recorder = None
        self._f6 = np.zeros(6)
        self._pyramidal = m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        self._arm_dofs = np.asarray(self.arm.arm_qvel)
        self._kp = m.actuator_gainprm[np.asarray(self.arm.arm_actuators), 0].copy()
        self._hand = m.body("hand").id
        self._jacp = np.zeros((3, m.nv))
        self._jacs = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        self._rest_yaw = 0.0
        self._give = np.zeros(len(self._arm_dofs))
        self._reflex_on, self._substep, self._reflexes = False, 0, 0
        self._retract_due = False
        self.start_low = self.config.curriculum.low
        self.start_high = self.config.curriculum.high
        self.start_height: float | None = None
        # the inherited watches read the target's geoms and bodies under this key
        self.tester = "place"
        self._nest_geoms: dict = {}
        self._tester_bodies: dict = {}
        self.where, self.pocket = "pass_tray", 0
        self.neighbours: list[CubeIndices] = []
        self._grasp: dict | None = None
        self.use_part(self.line.cubes[0])

    def standin_policy(self, obs: np.ndarray) -> np.ndarray:
        return standin_policy(obs)

    def use_part(self, part: CubeIndices) -> None:
        super().use_part(part)
        self._weld = self.model.equality(f"assist{self.line.cubes.index(part)}").id

    # --- the targets' geometry -----------------------------------------------------------------
    def target_frame(self, where: str | None = None, pocket: int | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
        """The true target: the pocket's centre on its floor (the bin's on the bench), world,
        and the tray's (bin's) rotation, from the fixture's pose as it is now."""
        where = self.where if where is None else where
        pocket = self.pocket if pocket is None else pocket
        root = self._fixture[where][0]
        p, R = self.data.xpos[root], self.data.xmat[root].reshape(3, 3)
        if where == "fail_bin":
            return np.array([p[0], p[1], 0.0]), R.copy()
        local = self._pockets[where][pocket]
        c = p + R @ [local[0], local[1], 0.0]
        return np.array([c[0], c[1], p[2] + TRAY_FLOOR]), R.copy()

    def rim_height(self) -> float:
        """The target's rim (world z): the pocket walls' top; the bin's walls' top."""
        if self.where == "fail_bin":
            return float(self.line.config.bin_height)
        return float(self.cell_cfg.tray_wall_height)

    def part_height_over_rim(self) -> float:
        d, p = self.data, self.part
        R = d.xmat[p.body].reshape(3, 3)
        return float((d.xpos[p.body] + self._corners @ R.T)[:, 2].min() - self.rim_height())

    def _drop_point(self) -> np.ndarray:
        """Where a module is let go over the bin (the cell's reject: its bottom 5 cm over the
        walls)."""
        origin, _ = self.target_frame()
        return origin + [0.0, 0.0, self.rim_height() + 0.05 + float(self.part.half_size[2])]

    # --- episodes -------------------------------------------------------------------------------
    def draw_episode(self, rng: np.random.Generator, where: str | None = None,
                     pocket: int | None = None, flipped: bool | None = None) -> dict:
        """One episode (JSON-able): the target (where, the pocket), the tray's fill and pose,
        the hand-off (a pool entry, copied in). `flipped` (a probe's choice) draws the hand-off
        from the pool's flipped (True) or other (False) ones; else a bin episode's follows
        `variation.bin_flip_share` if set, and any other draws from the whole pool."""
        v = self.config.variation
        w = np.array([v.target_weights[TARGETS.index(t)] for t in v.targets], dtype=float)
        drawn = str(v.targets[int(rng.choice(len(v.targets), p=w / w.sum()))])
        where = where or drawn
        n = len(self._pockets.get(where, []))
        k = int(rng.integers(max(n, 1)))
        pocket = (k if pocket is None else int(pocket)) if where in TRAYS else None
        filled, neighbours = [], []
        u = float(rng.uniform())
        for j in range(n):
            each = float(rng.uniform())
            if j != pocket and (j < pocket if u < v.fill_cell else each < v.fill_each):
                filled.append(j)
        lim = max(self.cell_cfg.tray_clearance - 0.0002, 0.0)
        for j in filled:
            neighbours.append({"pocket": j, "offset": [float(rng.uniform(-lim, lim)),
                                                       float(rng.uniform(-lim, lim))],
                               "yaw": float(np.radians(rng.uniform(-1.0, 1.0))),
                               "quarter": int(rng.integers(4))})
        tray = {"offset": [float(rng.uniform(-v.tray_offset, v.tray_offset)),
                           float(rng.uniform(-v.tray_offset, v.tray_offset))],
                "turn": float(np.radians(rng.uniform(-v.tray_turn, v.tray_turn)))}
        if where not in TRAYS:
            neighbours, tray = [], {"offset": [0.0, 0.0], "turn": 0.0}
        if self.pool is None:
            raise ValueError("a live env draws no episodes")
        if flipped is None and where == "fail_bin" and v.bin_flip_share is not None:
            flipped = bool(rng.uniform() < v.bin_flip_share)
        if flipped is None:                    # the pool as it is (the draw as before)
            handoff = dict(self.pool[int(rng.integers(len(self.pool)))])
        else:
            sub = [h for h in self.pool if flipped_handoff(h) == flipped]
            handoff = dict(sub[int(rng.integers(len(sub)))])
        xy, floor = self._nominal_target(where, pocket)
        return {"target": {"where": where, "pocket": pocket, "xy": [float(x) for x in xy],
                           "floor": floor},
                "neighbours": neighbours, "tray": tray, "handoff": handoff}

    def _nominal_target(self, where: str, pocket: int | None) -> tuple[np.ndarray, float]:
        cfg = self.cell_cfg
        if where == "fail_bin":
            return np.asarray(cfg.xy(cfg.fail_bin), dtype=float), 0.0
        return np.asarray(cfg.tray_pockets(TRAYS[where])[pocket], dtype=float), cfg.tray_floor_top

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.live:
            raise ValueError("a live env (in the test cell) starts with begin_live, not reset")
        gym.Env.reset(self, seed=seed)
        options = options or {}
        if "episode" in options:
            ep, how = dict(options["episode"]), "explicit"
        else:
            ep, how = self.draw_episode(self.np_random, options.get("where"),
                                        options.get("pocket"), options.get("flipped")), "draw"
        cur, height = self.config.curriculum, options.get("start_height")
        frac = None
        tray = ep["target"]["where"] in TRAYS
        if height is None and cur.enabled and tray:
            if cur.mode != "reverse" or self.np_random.uniform() >= cur.carry_share:
                frac = float(self.np_random.uniform())
        self.setup(ep)
        self._begin_target(ep["target"], self._episode_belief(ep))
        self.start_height = None
        if tray and (height is not None or frac is not None):
            top = self.part_height_over_rim()
            if height is None:
                low = min(self.start_low, top)
                high = top if cur.mode != "reverse" else min(max(self.start_high, low), top)
                height = low + frac * (high - low)
            if height < top - 1e-6:
                self._lower(float(height))
                self.start_height = float(height)
        self.episode = ep
        info = {"episode": ep, "start": how, "where": self.where, "pocket": self.pocket}
        if cur.enabled or self.start_height is not None:
            info["start_height"] = self.start_height
        return self.observation(), info

    @staticmethod
    def _episode_belief(ep: dict) -> InHand:
        h = ep["handoff"]
        return InHand(np.asarray(h["belief_offset"], dtype=float), float(h["belief_rib"]))

    def setup(self, ep: dict) -> None:
        """The scene of episode `ep` at the hand-over: the target tray where the episode puts it
        and filled, the robot at the target station's rail stop (the FAIL bin: swung to face it,
        as the cell's go_station does) in the hand-off's posture, the module in the hand as the
        hand-off holds it (its weld), the cell's belief of its place in the hand, settled
        (`start.settle_steps`). The test cell's controller arrives at the same state by its own
        moves (TestCellController.sort)."""
        if self.live:
            raise ValueError("a live env's scene is the test cell's: it sets up no episode")
        m, d, cell, ctl = self.model, self.data, self.line, self.ctl
        self._detach_hooks()
        tgt = ep["target"]
        where = tgt["where"]
        cell.reset_shift([])
        for w, (root, _) in self._fixture.items():
            pos, quat = self._nominal[w]
            m.body_pos[root], m.body_quat[root] = pos, quat
            if w == where and where in TRAYS:
                a = float(np.radians(getattr(self.cell_cfg, STATIONS[w]).angle))
                off = _rz(a) @ [*ep["tray"]["offset"], 0.0]
                m.body_pos[root] = pos + off
                m.body_quat[root] = _yaw_quat(a + ep["tray"]["turn"])
        mujoco.mj_kinematics(m, d)
        self.where, self.pocket = where, tgt["pocket"]
        part = cell.cubes[0]
        self.use_part(part)
        hz = float(part.half_size[2])
        for k, nb in enumerate(ep["neighbours"], start=1):
            origin, R = self.target_frame(where, nb["pocket"])
            c = origin + R @ [*nb["offset"], 0.0]
            yaw = float(np.arctan2(R[1, 0], R[0, 0])) + nb["yaw"] + nb["quarter"] * np.pi / 2
            cube = cell.cubes[k]
            d.qpos[cube.qpos:cube.qpos + 7] = [c[0], c[1], origin[2] + hz + 1e-4,
                                              *_yaw_quat(yaw)]
            d.qvel[cube.qvel:cube.qvel + 6] = 0.0
        h = ep["handoff"]
        st = getattr(self.cell_cfg, STATIONS[where])
        d.qpos[cell.rail.joint_qpos] = st.stop
        d.ctrl[cell.rail.actuator] = st.stop
        q, q_cmd = np.asarray(h["arm_q"], dtype=float), np.asarray(h["q_cmd"], dtype=float)
        turn = self._swing(q_cmd, np.radians(st.angle))
        q, q_cmd = q.copy(), q_cmd.copy()
        q[0] += turn
        q_cmd[0] += turn
        d.qpos[self.arm.arm_qpos] = q
        for adr, x in zip(self._finger_qpos, h["fingers"], strict=True):
            d.qpos[adr] = x
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        self._grasp = {"rel_pos": h["rel_pos"], "rel_quat": h["rel_quat"]}
        self._put_part_in_hand(self._grasp)
        m.eq_data[self._weld, :11] = h["weld"]
        d.eq_active[self._weld] = 1
        mujoco.mj_forward(m, d)
        ctl.in_hand = {part.body: self._episode_belief(ep)}
        ctl.q_cmd, ctl.grip = q_cmd.copy(), GRIPPER_CLOSED
        d.ctrl[self.arm.arm_actuators] = q_cmd
        d.ctrl[self.arm.gripper_actuator] = GRIPPER_CLOSED
        ctl.ik_failures = 0
        if ctl.governor is not None:
            ctl.governor.reset(ctl.q_cmd)
        ctl.step(self.config.start.settle_steps)

    def _swing(self, q_cmd: np.ndarray, angle: float) -> float:
        """The base's turn that swing_to (from the commanded posture `q_cmd`) would make to face
        `angle` (rad)."""
        base = float(q_cmd[0] - self.ctl.carry[0])
        delta = (angle - base + np.pi) % (2 * np.pi) - np.pi
        target = q_cmd[0] + delta
        if abs(target) > 2.89:
            target -= np.sign(target) * 2 * np.pi
        return float(target - q_cmd[0])

    def begin_live(self, part: CubeIndices, target: dict, q_cmd, grip: float,
                   seed: int | None = None, belief: InHand | None = None, **_) -> np.ndarray:
        """A live env's place (in the test cell) from the scene as it is: the module `part`
        held at the target station's rail stop, `target` the place slot's (where, the pocket),
        the arm commanded `q_cmd` and the gripper `grip` (the cell's controller's), `belief` the
        cell's belief of the module's place in the hand (None: the truth, as the cell's own
        place takes it without realistic sensing). The sensors' noise (the pocket's estimate
        among them) is seeded by `seed`, as `reset(seed=...)` seeds it. Then the same start as
        `reset`'s (`_begin_target`); returns the first observation."""
        if not self.live:
            raise ValueError("begin_live is for a live env (CellPlaceEnv(scene=...))")
        gym.Env.reset(self, seed=seed)
        self._detach_hooks()
        self.use_part(part)
        self.episode = None
        self.start_height = None
        self.ctl.q_cmd, self.ctl.grip = np.array(q_cmd, dtype=float).copy(), float(grip)
        self.ctl.ik_failures = 0
        if belief is None:
            belief = in_hand_truth(self.ctl, part)
        self.ctl.in_hand = {part.body: belief}
        self._begin_target(target, belief)
        return self.observation()

    def _begin_target(self, target: dict, belief: InHand) -> None:
        """The place's start, shared by the env's episodes and the cell's places: the target
        (`target["where"]`, its pocket), its camera estimate (drawn from the env's stream), the
        neighbours' poses kept to judge a knock, the place aimed (the scripted place's first
        move), the believed target frame, the clock and the watches."""
        v, ctl = self.config.variation, self.ctl
        self.where = str(target["where"])
        self.pocket = None if self.where == "fail_bin" else int(target["pocket"])
        self.belief_hand = belief
        cam = CameraModel(v.camera_xy, v.camera_xy_clip, v.camera_yaw, v.camera_yaw_clip)
        err, err_yaw = cam.draw(self.np_random)
        origin, R = self.target_frame()
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        self.believed = (origin + [err[0], err[1], 0.0], yaw + err_yaw)
        self._find_neighbours()
        self._target_masks()
        ctl.last_command = None
        if self.where == "fail_bin":
            self.aim_yaw = self._aim_bin(belief)
        else:
            self.aim_yaw = aim_at_pocket(ctl, self.pocket_belief(), belief)
        if ctl.last_command is None:
            raise RuntimeError("the aim did not command the hand")
        self.aim_xy = self.believed[0][:2].copy()
        self.target = ctl.last_command[0].copy()
        self.target_yaw = float(self.aim_yaw)
        self.nest_origin = self.believed[0].copy()
        self.nest_R = _rz(self.believed[1])
        self._begin()
        self.stats["knocked"] = 0

    def pocket_belief(self, check=None, look=None) -> Pocket:
        """The believed pocket as the scripted place is told it (control/tray_place.Pocket)."""
        cfg = self.cell_cfg
        return Pocket(self.believed[0][:2].copy(), float(self.believed[1]), cfg.tray_floor_top,
                      cfg.tray_wall_height, check or (lambda: bool(self.seat()["seated"])), look)

    def _aim_bin(self, belief: InHand) -> float:
        """Over the bin: swing towards its believed centre and move the hand there at the carry
        height so the believed module is over it, the wrist kept (the cell's reject keeps it)."""
        ctl = self.ctl
        c = self.believed[0]
        ctl.swing_to(ctl.angle_of(c))
        yaw = closing_yaw(self.data.site_xmat[self.arm.tcp_site].reshape(3, 3))
        hand = c[:2] - (_tcp_rotation(yaw) @ belief.offset)[:2]
        ctl.move_joints(ctl._solve([hand[0], hand[1], ctl.config.carry_height],
                                   top_down_quat(yaw), ctl.q_cmd))
        return yaw

    def _find_neighbours(self) -> None:
        """The other modules standing in the target tray (whose knock fails a place), and their
        poses now."""
        d = self.data
        self.neighbours = []
        if self.where in TRAYS:
            root = self._fixture[self.where][0]
            p, R = d.xpos[root], d.xmat[root].reshape(3, 3)
            cfg = self.cell_cfg
            half = np.array([cfg.tray_rows if self.where == "pass_tray" else cfg.rework_rows,
                             cfg.tray_cols if self.where == "pass_tray" else cfg.rework_cols]
                            ) * np.asarray(cfg.tray_pitch) / 2
            for c in self.line.cubes:
                if c is self.part:
                    continue
                local = R.T @ (d.xpos[c.body] - p)
                if np.all(np.abs(local[:2]) < half) and local[2] < 0.1:
                    self.neighbours.append(c)
        self._nb_ref = [(d.xpos[c.body].copy(), d.xmat[c.body].reshape(3, 3).copy())
                        for c in self.neighbours]

    def _target_masks(self) -> None:
        """What the force watch and the collision term look at: the target's fixture and the
        neighbours (and, for the arm, the bench)."""
        m = self.model
        _, bodies = self._fixture[self.where]
        bodies = set(bodies) | {c.body for c in self.neighbours}
        self._nest_geoms = {"place": np.isin(m.geom_bodyid, list(bodies)) & self._collide}
        self._tester_bodies = {"place": bodies | {0}}
        self._force_limited = self.where in TRAYS

    def knocked(self) -> int:
        """How many neighbours were knocked: moved more than `neighbour_shift` or turned more
        than `neighbour_turn` since the start."""
        s, d, n = self.config.success, self.data, 0
        cos = np.cos(np.radians(s.neighbour_turn))
        for c, (p0, R0) in zip(self.neighbours, self._nb_ref, strict=True):
            R = d.xmat[c.body].reshape(3, 3)
            turn = (np.trace(R0.T @ R) - 1.0) / 2.0
            if np.linalg.norm(d.xpos[c.body] - p0) > s.neighbour_shift or turn < cos:
                n += 1
        return n

    # --- the watches and the judgement ------------------------------------------------------------
    def _watch(self) -> None:
        """After every physics step: the tray force (the module's largest contact normal force
        on the target's fixture or a neighbour; `nest_force`, inherited, on the target's geoms)
        and, for a policy's step, the compliant layer's contact reflex."""
        f = self.nest_force()
        self._last_force = f
        if f > self._step_peak:
            self._step_peak = f
            if f > self.stats["peak_force"]:
                self.stats["peak_force"] = f
                if self._force_limited and f > self.config.success.force_limit:
                    self._damaged = True
        if self._reflex_on:
            self._substep += 1
            if self._substep % self.config.compliance.reflex_every == 0:
                self._reflex()

    def tray_force(self) -> float:
        return self.nest_force()

    def seat(self) -> dict:
        """The module against its target: in a pocket, by the cell's physical rule in the true
        tray's frame (simulation/test_cell.pocket_holding's: its bottom within `floor_gap` of
        the floor, upright within `tilt`, its centre within the clearance + `slack` along both
        axes); in the bin, by Workcell.in_bin's rule. Also the gap under it (m), its tilt
        (deg), its offset (m, the larger along the axes) and its yaw off square (deg)."""
        d, p, s = self.data, self.part, self.config.success
        Rp = d.xmat[p.body].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(Rp[2, 2], -1.0, 1.0))))
        hz = float(p.half_size[2])
        if self.where == "fail_bin":
            pos = d.xpos[p.body]
            inside = bool(np.abs(pos[:2] - self.line.reject_xy).max()
                          < self.line.config.bin_size / 2)
            return {"offset": 0.0, "xy": np.zeros(2), "gap": float(pos[2] - hz), "tilt": tilt,
                    "square_deg": 0.0, "seated": inside}
        origin, R = self.target_frame()
        rel = R.T @ (d.xpos[p.body] - origin)
        gap = float(rel[2] - hz)
        offset = float(np.abs(rel[:2]).max())
        square = float(np.degrees(_wrap(4.0 * (cube_yaw(d, p) - np.arctan2(R[1, 0], R[0, 0])))
                                  / 4.0))
        seated = (abs(gap) <= s.floor_gap and Rp[2, 2] >= np.cos(np.radians(s.tilt))
                  and offset <= self.cell_cfg.tray_clearance + s.slack)
        return {"offset": offset, "xy": rel[:2], "gap": gap, "tilt": tilt, "square_deg": square,
                "seated": bool(seated)}

    def camera_call(self) -> dict:
        """The cell's tray camera's seat check on the module now (control/tray_place.seat_seen
        with TrayPlaceConfig's limits: upright within 3 deg, the top face within 10 mm of the
        believed pocket's centre, and, since 2026-11-30, at most 2.5 mm over a seated module's
        height), read without the camera's noise (the env judges what the check would see, not
        one noisy draw). In the bin: the physical rule. `outcome` reports it beside the
        physical rule ("seated"); success needs both, so no place passes on what the camera
        does not see, nor on what the simulator's rule alone lets through."""
        s = self.seat()
        if self.where == "fail_bin":
            return {"seated": bool(s["seated"])}
        lim = TrayPlaceConfig()
        d, p = self.data, self.part
        R = d.xmat[p.body].reshape(3, 3)
        top = d.xpos[p.body] + R[:, 2] * float(p.half_size[2])
        off = float(np.linalg.norm(top[:2] - self.believed[0][:2]))
        raised = float(top[2] - (self.cell_cfg.tray_floor_top + 2.0 * float(p.half_size[2])))
        seated = (s["tilt"] <= lim.seat_tilt and off <= lim.seat_offset
                  and raised <= lim.seat_raise)
        return {"seated": bool(seated), "tilt_deg": round(s["tilt"], 3),
                "off_mm": round(off * 1000, 3), "raised_mm": round(raised * 1000, 3)}

    def outcome(self) -> dict:
        """The place judged now: success, or why not (FAILURES). In a pocket, success needs both
        the physical rule (`seat`: "seated") and the tray camera's check (`camera_call`:
        "camera")."""
        s = self.seat()
        finite = bool(np.all(np.isfinite(self.data.qpos)))
        released = self.released and not self.line.attached(self.part)
        clear = released and self.hand_up() and not self.fingers_touch_part()
        damaged = self._force_limited and self.stats["peak_force"] > self.config.success.force_limit
        knocked = self.knocked()
        cam = self.camera_call()
        in_place = s["seated"] and cam["seated"]
        success = finite and in_place and clear and not damaged and not knocked
        failure = (None if success else "non_finite" if not finite else "damage" if damaged
                   else "knocked" if knocked else "not_released" if not released
                   else "not_seated" if not in_place else "not_clear")
        seat = {"offset_mm": round(s["offset"] * 1000, 4), "gap_mm": round(s["gap"] * 1000, 4),
                "tilt_deg": round(s["tilt"], 4), "square_deg": round(s["square_deg"], 3)}
        stats = {k: (round(float(v), 3) if isinstance(v, float) else int(v))
                 for k, v in self.stats.items()}
        stats["knocked"] = int(knocked)
        return {"success": bool(success), "failure": failure, "seated": s["seated"],
                "camera": cam, "released": bool(released), "hand_up": self.hand_up(),
                "where": self.where,
                "pocket": self.pocket, "time_s": round(float(self.data.time - self.t0), 3),
                "steps": self.steps, "seat": seat, **stats}

    def judge(self, a: np.ndarray, released_before: bool) -> tuple[dict, bool, dict | None,
                                                                    dict]:
        terms, terminated, out, now = super().judge(a, released_before)
        r = self.config.reward
        if r.bin_wait != "over" and r.seated_wait and self.where == "fail_bin":
            terms.pop("seated_wait", None)
            if not now["released"] and (r.bin_wait == "held" or self.release_allowed()):
                terms["seated_wait"] = -r.seated_wait
        if not terminated and self.neighbours and self.knocked():
            terms["knock"] = -self.config.reward.knock
            terminated = True
            out = self.outcome()
        return terms, terminated, out, now

    def retract(self) -> None:
        """Release-and-retract (InsertionEnv.retract: the fingers open for the cell's grip_steps,
        then the hand rises straight to the carry height). With `fast_retract` the whole of it
        runs inside the place's speed-matched scope, as the scripted place's own release and
        rise do (control/tray_place.place_from_aim: the same ScriptedCell.vertical, so the same
        FastScripts profile under the shared limits), and ends as that rise ends, the hand let
        arrive at the carry height (ScriptedCell.arrive)."""
        if not self.config.fast_retract:
            super().retract()
            return
        with self.ctl.moving("place"):
            super().retract()
            self.ctl.arrive()

    # --- the action layer's release interlock ------------------------------------------------
    def believed_part(self, belief: InHand | None = None) -> np.ndarray:
        """Where the cell believes the held module's centre is (world): the TCP and the
        in-hand belief (`belief`, v4.4: another one, the observation's `observed_belief`; None:
        the env's own, `belief_hand`, as the release interlock reads it)."""
        d = self.data
        R = d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        b = self.belief_hand if belief is None else belief
        return d.site_xpos[self.arm.tcp_site] + R @ b.offset

    def observed_belief(self) -> InHand:
        """The in-hand belief as the policy observes it (v4.4 plumbing): the env's own
        (`belief_hand`, the object itself) with the Zo input clamp off (`obs_z_range` None, the
        default); on, a copy with its z clipped to the range, as probes/place_zclamp_reading.py's
        ObsClamp clips it (9f79be6). Only the observation reads it: the release interlock, the
        aim and the judgement read the env's own belief."""
        b = self.belief_hand
        if self.obs_z_range is None:
            return b
        lo, hi = self.obs_z_range
        o = np.array(b.offset, dtype=float)
        o[2] = float(np.clip(o[2], lo, hi))
        return InHand(o, b.rib)

    def release_allowed(self) -> bool:
        """The release interlock (InsertionActionConfig.release_window): over a pocket, the
        module's bottom believed within the window of the floor (the cell knows the floor's
        height and, from its own kinematics and belief, the module's); over the bin, the module
        believed over its mouth (inside the walls, with its own half-width to spare) and its
        bottom less than 10 cm over the walls. v4.4 (e2, `release_over_pocket`, off by default):
        over a pocket, also the module believed within that half-width of the believed pocket's
        centre along both of the believed tray's axes."""
        c = self.config.action
        if c.release_window is None:
            return True
        b = self.believed_part()
        hz = float(self.part.half_size[2])
        if self.where == "fail_bin":
            rel = self.nest_R.T @ (b - self.nest_origin)
            room = self.line.config.bin_size / 2 - 0.006 - MODULE_HALF - 0.005
            return bool(np.abs(rel[:2]).max() < room and b[2] - hz < self.rim_height() + 0.1)
        low = bool(b[2] - hz - self.cell_cfg.tray_floor_top < c.release_window)
        over = self.config.release_over_pocket
        if over is None or not low:
            return low
        rel = self.nest_R.T @ (b - self.nest_origin)
        return bool(np.abs(rel[:2]).max() <= over)

    def command(self, action) -> None:
        """Apply one action to the hand target and the grip (no physics): the insertion's, with
        the place's release interlock (`release_allowed`)."""
        c, ctl = self.config.action, self.ctl
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        auto = c.auto_release and not self.released and self.seat()["seated"]
        if (a[4] > c.release_above or auto) and not self.released:
            if self.release_allowed():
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

    # --- the reward's potentials ---------------------------------------------------------------
    def keypoint_distance(self) -> float:
        """The mean distance (m) of the module's 4 bottom corners from where they sit seated: on
        the true pocket's floor, centred, square to the tray the nearest way round (any of the
        four fits the pocket's reliefs). The bin: the module's centre from the drop point."""
        d, p = self.data, self.part
        if self.where == "fail_bin":
            return float(np.linalg.norm(d.xpos[p.body] - self._drop_point()))
        origin, R = self.target_frame()
        Rp = d.xmat[p.body].reshape(3, 3)
        now = d.xpos[p.body] + self._corners @ Rp.T
        tray_yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        rel = cube_yaw(d, p) - tray_yaw
        snap = tray_yaw + np.round(rel / (np.pi / 2)) * (np.pi / 2)
        seated = origin + [0.0, 0.0, float(p.half_size[2])] + self._corners @ _rz(snap).T
        return float(np.linalg.norm(now - seated, axis=1).mean())

    def _potentials(self) -> dict:
        d = self.data
        s = self.seat()
        out = {"released": self.released, "seated": s["seated"],
               "gap": float(np.clip(s["gap"], 0.0, 0.3)),
               "xy": float(min(np.linalg.norm(s["xy"]), 0.01)),
               "height": float(min(d.site_xpos[self.arm.tcp_site][2],
                                   self.config.start.carry_height))}
        if self.config.reward.progress in ("keypoints", "keypoints_best"):
            out["keypoints"] = self.keypoint_distance()
            out["phi"] = self.keypoint_potential(out["keypoints"])
        return out

    # --- the observation ------------------------------------------------------------------------
    def observation(self) -> np.ndarray:
        d, n = self.data, self.config.sensing
        tcp = d.site_xpos[self.arm.tcp_site]
        R = self.nest_R.T @ d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        w = np.zeros(6) if self.released else self.wrench()
        rng = self.np_random
        force = self.to_nest(w[:3]) + rng.normal(0.0, n.force_noise, 3)
        torque = self.to_nest(w[3:]) + rng.normal(0.0, n.torque_noise, 3)
        ext = self.to_nest(self.external_force()[0]) + rng.normal(0.0, n.ext_force_noise, 3)
        seen = self.observed_belief()       # (v4.4: the Zo input clamp's; off: belief_hand)
        module = self.believed_part(seen) - [0.0, 0.0, float(self.part.half_size[2])]
        where = np.zeros(3)
        where[TARGETS.index(self.where)] = 1.0
        return np.concatenate([
            d.qpos[self.arm.arm_qpos], d.qvel[self.arm.arm_qvel], self.ctl.q_cmd,
            self.to_nest(tcp - self.nest_origin), R[:, :2].T.flatten(),
            self.to_nest(self.target - self.nest_origin), [self.target_yaw - self.aim_yaw],
            self.to_nest(module - self.nest_origin), seen.offset,
            force, torque, ext, where, [float(self.released)],
            [self.steps / self.config.horizon],
        ]).astype(np.float32)

    # --- the curriculum's lowered starts --------------------------------------------------------
    def _lower(self, height: float) -> None:
        """A curriculum start (InsertionCurriculumConfig, mode reverse): from the aimed start,
        the hand moved down (the arm put there by the cell's IK and settled, the module in the
        hand as before) so the module's bottom is `height` over the walls' top. Above it the
        hand stays over the believed pocket as aimed; below it the module is engaged: on the
        true pocket's axis, square to the true tray."""
        m, d, ctl, p = self.model, self.data, self.ctl, self.part
        self._detach_hooks()
        origin, R = self.target_frame()
        tray_yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        goal, yaw = self.target.copy(), float(self.target_yaw)
        goal -= self.rest_target() - d.site_xpos[self.arm.tcp_site]
        q = ctl.q_cmd.copy()
        for _ in range(3):
            q = ctl._solve(goal, top_down_quat(yaw), q)
            d.qpos[self.arm.arm_qpos] = q
            d.qvel[self.arm.arm_qvel] = 0.0
            mujoco.mj_kinematics(m, d)
            self._put_part_in_hand(self._grasp_now())
            mujoco.mj_kinematics(m, d)
            goal[2] -= self.part_height_over_rim() - height
            if height < 0.0:
                rel = cube_yaw(d, p) - tray_yaw
                yaw -= rel - np.round(rel / (np.pi / 2)) * (np.pi / 2)
                goal[:2] -= d.xpos[p.body][:2] - origin[:2]
        q = ctl._solve(goal, top_down_quat(yaw), q)
        d.qpos[self.arm.arm_qpos] = q
        d.qvel[self.arm.arm_qvel] = 0.0
        mujoco.mj_kinematics(m, d)
        self._put_part_in_hand(self._grasp_now())
        d.qvel[p.qvel:p.qvel + 6] = 0.0
        mujoco.mj_forward(m, d)
        self.target, self.target_yaw = self.rest_target(), yaw
        ctl.q_cmd = ctl._solve(self.target, top_down_quat(yaw), q)
        d.ctrl[self.arm.arm_actuators] = ctl.q_cmd
        if ctl.governor is not None:
            ctl.governor.reset(ctl.q_cmd)
        ctl.step(self.config.start.settle_steps)
        self._begin()
        self.stats["knocked"] = 0

    def _grasp_now(self) -> dict:
        """The module's pose in the hand as the weld holds it (rel_pos, rel_quat)."""
        eq = self.model.eq_data[self._weld]
        return {"rel_pos": eq[3:6].copy(), "rel_quat": eq[6:10].copy()}
