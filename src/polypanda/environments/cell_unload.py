"""CellUnloadEnv (v4.2): take the seated module out of a tight test nest without jamming, cocking
or overloading it, and hand it over straight in the hand (docs/v4_2_plan.md section 4.3;
docs/v4_2_unload_env.md has the design). Task `cell_unload` (control/cell_actors
.SKILL_TASKS["unload"]).

**The insertion's environment in reverse** (environments/insertion.InsertionEnv, v4.1's recipe):
its scene, testers and nests, its per-episode variation, its camera belief, its 2 ms nest-force
watch and its rest-target and external-force measurements are reused (no copy, no change to
insertion.py); the start is the insertion's end state (the module seated and released), the
hand open at the carry height.

**Scene.** InsertionEnv's bare test cell: the robot on its rail, the three planned testers (A a
lid, B a drawer, C a pneumatic lid: tight keyed nests with stiff contacts), one keyed module; the
grasp assist engaging with `grasp_torquescale` (5: decision 5). A **live** env
(`CellUnloadEnv(config, scene=cell)`) runs on the test cell's own scene instead (control/
cell_actors.PolicyUnload), as InsertionEnv does for the learned insertion.

**An episode** (`draw_episode`, replayed exactly with reset option `episode`): InsertionEnv's
episode (the tester, where it stands: +-1.5 cm and +-10 deg; its nest: clearance 0.25-0.5 mm per
side, chamfer 0.5-1 mm; the camera's error on the nest), drawn by the same code in the same order;
then the unload's own draws: where the module sits in its nest (`seat`: uniform +-`variation.seat`
of the clearance along each nest axis, the fair baselines' seated start, probes/pr_extract
.seated_start) and the camera's error on the module (`seen_err`: sigma 0.8 mm per axis clipped at
3 mm, sigma 0.5 deg clipped at 2 deg: control/sensing.CameraModel, as the cell's realistic
sensing has it).

**The start** (`setup`, then `_begin_unload`; the same start code as `begin_live`): the robot at
the tester's rail stop in the carry posture facing it, the hand open at the carry height, the
tester open (a drawer on its index pin) and measured by the camera (the episode's error), the
module seated in the nest where the episode puts it, its key in the slot, released; the module
seen by the camera. The **commanded grasp** is the cell's (ScriptedTending.unload's rule: the
face pair nearest the carry yaw, or for the drawer the face pair closing across it, the wrist
turned within its range); the policy is told it.

**Observation** (OBS_LAYOUT, schema cell-unload-v1-60d), in the **commanded grasp frame** (origin
the camera's estimate of the module's centre, x and y the commanded hand's axes: y the fingers'
closing direction):
- the arm: joints q, velocities dq, commanded targets q_cmd;
- the hand: TCP position and rotation (6-D), the hand target and its yaw (relative to the
  commanded yaw), the turn still to make; its **rest target** (where a target holds the hand
  still in free air: the measured TCP plus the servos' give under the arm's and the held
  module's weight, from the joints and the robot's model; InsertionEnv.rest_target) and its yaw;
- the believed nest: the camera's estimate of the nest's centre at its rim (the programmed
  depth), and the tester's kind (lid, drawer, pneumatic);
- the gripper: the fingers' gap (its width sensor), commanded closed, the grasp held (the assist
  engaged on a verified grip), the finger motor's force;
- the wrist force-torque sensor on the held module (the insertion's: the force and torque from
  everything but the fingers, with its noise; zero until held) and the external force on the
  robot and its torque about the vertical through the TCP (the Panda's joint-torque estimate,
  summed from the contacts, with noise): the nest force as the robot can sense it;
- the elapsed share of the time budget.
Not observed: the module's or the nest's true pose, the clearance, the camera's errors.

**Action** (5-D, ACTION_SCHEMA "cell-unload-v1-5d"): the hand's motion in the commanded grasp
frame, dx, dy, dz (up to `max_step`, 10 mm per step) and a wrist turn dyaw (up to `max_rot`, 0.08
rad: the unload's approach turns the wrist up to 90 deg at the drawer), integrated into a
persistent hand target (within `max_lead` of the measured hand, inside a box over the believed
module, the yaw within joint 7's range), solved by the cell's IK; and **grip** ("close the
gripper", plan 4.3), a gripper's grasp command under the cell's interlocks: above 0 it starts a
grasp cycle (the fingers close for the cell's grip_steps, 0.6 s, then the grasp assist engages
as in the cell if both fingers press on the module, Workcell.attach; a miss reopens them), taken
only with the hand around the module's believed height; after it, below -0.5 it opens them (a
regrip) while the module still sits on its seat, and is ignored once it is lifted. Through the
**compliant action layer** (`compliance`): before the grasp holds, the target may not lead the
rest target into a contact by more than `lead` (the pick's); while held, the insertion's axis-split
admittance set to the cell's compliant pull (control/extraction.compliant_pull): across the nest's
axis the target backs off along the horizontal contact force (`gain`, at most `max_backoff` per
step, above `contact_force`), its yaw backs off the contact twist, and the rise holds while the
contacts pull the module down with `hold_force` or more. And the shared speed limits
(control/speed_limit.py: the env's controller runs the cell's SpeedGovernor; live, the cell's).
Once the held module is out and the hand is at the carry height, the cell's own last move of the
unload puts the arm back in the carry posture (the wrist back at the carry yaw), counted in the
episode's time; then the episode is judged.

**Success** (docs/v4_2_targets.md U1; the same rules judge the scripted unload): out of the nest
(its bottom over the rim by `out_margin`) and held, in the carry posture; **no jam** (the grasp
weld never stretched more than `jam_stretch` while the module was in the nest: the fair
baselines' measure); **not cocked** (the module's axis within `cocked` deg of the hand's at the
end); **the nest force never over 50 N** (InsertionEnv.nest_force at every 2 ms physics step);
within the budget (`horizon`, 15 s). Failures: `damage`, `jammed`, `knocked` (the module lifted or
tipped out of its seat without being held), `dropped`, `not_held`, `not_out`, `not_lifted`,
`cocked`, `non_finite`.

**Reward** (UnloadRewardConfig, proposed; terms in info["reward_terms"]): potentials toward the
grasp (the hand to the module, the wrist to the commanded yaw) while not held, a grasp bonus, the
extraction potential (the held module's rise out of its seat), an out bonus, the lift potential
(to the carry height), success; the nest force above `force_soft` (2 ms, per step), the module's
tilt in the hand above `tilt_soft`, the arm's push on the tester above 20 N, time, action;
damage, jam, knock and drop end the episode with a penalty; a cocked or unfinished hand-over at
the end pays `failure`. Training-only terms at the hand-off, each off by default: round 3's
centring cost (`centre`, `centre_x`) and v4.4 unload v2's plumbing (PENDING the user's decision):
a bound on the hand-off's z along the fingers (`handoff_z_mode`: a termination, a one-off cost or
a capped cost per mm) and a capped twist-against-the-belief cost (`twist`).

**Curriculum** (training only, `curriculum`, InsertionCurriculumConfig mode "reverse": the
insertion's reverse curriculum, docs/v4_1_insertion_r1_rca.md, run backwards): a start height h
drawn between `low` and `high`, `high` growing with success (training/callbacks
.ReverseCurriculumCallback); h >= 0: the open hand h over the grip point, aimed at the believed
module with the commanded yaw; h < 0: the module already gripped (the grip cycle run) and pulled
-h out of its seat by the compliant layer; `carry_share` of the episodes from the carry start.

**The grip rule** (a DRAFT for the next version, not approved; every field of it off by default,
and then the env is exactly as before): `UnloadActionConfig.grip_yaw`, `grip_still`, `hold_*`,
`reopen_steps` and `held_start_height`. The grasp cycle's start also checks the hand's turn against
the commanded one; the hand is held where it is while the fingers close; and before the grasp
assist engages the cell's own belief of the grip is checked again, the fingers reopening if it is
outside the limits. All of it reads only what the cell believes. `CellUnloadWindowEnv` (task
`cell_unload_window`) is the same env with the hand's errors from the start window as three more
inputs.

`ScriptedUnloadPolicy` is the cell's speed-matched compliant unload (ScriptedTending.unload with
pull "compliant" and control/fast_scripts.FastScripts) as a policy of this env, through its own
action layer (the paired fair baseline in the env, and the equivalence test's actor).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from polypanda.config import load_yaml
from polypanda.control.extraction import CompliantPullConfig
from polypanda.control.ik import closing_yaw, grasp_closing_yaw, top_down_quat
from polypanda.control.scripted_cell import ARRIVE_STEPS, ARRIVED, CellControllerConfig
from polypanda.control.sensing import CameraModel, in_hand_from_grasp
from polypanda.control.speed_limit import PROPOSED, SpeedGovernor, SpeedLimitConfig, cosine_steps
from polypanda.environments.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from polypanda.environments.insertion import (
    STRETCH,
    InsertionConfig,
    InsertionCurriculumConfig,
    InsertionEnv,
    InsertionVariationConfig,
    _order,
    _rz,
    _wrap,
)
from polypanda.simulation.line import Line
from polypanda.simulation.machine import MachineConfig
from polypanda.simulation.scenes import CubeIndices, cube_yaw
from polypanda.simulation.workcell import _yaw_quat

OBS_LAYOUT = (
    ("q", 7), ("dq", 7), ("q_cmd", 7),
    ("tcp", 3), ("tcp_rot6", 6), ("target", 3), ("target_yaw", 1), ("turn", 1),
    ("rest", 3), ("rest_yaw", 1),
    ("nest", 3), ("kind", 3),
    ("finger_gap", 1), ("grip", 1), ("held", 1), ("grip_force", 1),
    ("force", 3), ("torque", 3), ("ext_force", 3), ("ext_torque", 1),
    ("time", 1),
)
OBS_DIM = sum(n for _, n in OBS_LAYOUT)
OBS_SCHEMA = f"cell-unload-v1-{OBS_DIM}d"
OBS_SLICES = {
    name: slice(start, start + n)
    for (name, n), start in zip(
        OBS_LAYOUT, np.cumsum([0] + [n for _, n in OBS_LAYOUT[:-1]]), strict=True)
}
# CellUnloadWindowEnv's: the same inputs, then the hand's errors from the start window (height from
# the window's middle, along the pads, turn), in units of WINDOW_UNITS, clipped at WINDOW_CLIP
OBS_DIM_WINDOW = OBS_DIM + 3
OBS_SCHEMA_WINDOW = f"cell-unload-window-v1-{OBS_DIM_WINDOW}d"
WINDOW_UNITS = (0.001, 0.001, float(np.radians(1.0)))    # 1 mm, 1 mm, 1 deg
WINDOW_CLIP = 5.0
ACTION_SCHEMA = "cell-unload-v1-5d"   # dx, dy, dz, dyaw in the commanded grasp frame; grip
KINDS = ("lid", "drawer", "pneumatic")
FAILURES = ("damage", "jammed", "knocked", "dropped", "not_held", "not_out", "not_lifted",
            "cocked", "non_finite")
FINGER_OPEN = 0.04        # m: each finger's joint, the gripper fully open
NEST_DEPTH = MachineConfig().pocket_depth   # m: the programmed nest depth (every planned tester)


# --- configuration ------------------------------------------------------------------------------
@dataclass(frozen=True)
class UnloadVariationConfig:
    # the insertion's episode (tester, its place and nest, its camera error), drawn by
    # InsertionEnv.draw_episode (its belt placement is drawn and unused)
    insertion: InsertionVariationConfig = field(default_factory=InsertionVariationConfig)
    # where the module sits in its nest: uniform +-seat x the clearance along each nest axis (the
    # fair baselines' seated start, probes/pr_extract.seated_start: the test leaves it wherever
    # the insertion left it)
    seat: float = 0.8
    # the camera's error on the module in the nest (control/sensing.CameraModel's defaults)
    camera_xy: float = 0.0008       # m, sigma per horizontal axis
    camera_xy_clip: float = 0.003   # m, radially
    camera_yaw: float = 0.5         # deg, sigma
    camera_yaw_clip: float = 2.0    # deg

    def camera(self) -> CameraModel:
        return CameraModel(self.camera_xy, self.camera_xy_clip, self.camera_yaw,
                           self.camera_yaw_clip)


@dataclass(frozen=True)
class UnloadActionConfig:
    max_step: float = 0.01          # m per step per axis (the insertion's)
    max_rot: float = 0.08           # rad per step (the cell's fast unload turns the wrist at up
    #                                 to 1.52 rad/s = 0.076 per step; the pick's limit)
    max_lead: float = 0.03          # m: the target within this of the measured hand, per axis
    box_xy: float = 0.05            # m: the target within this of the believed module (x and y)
    box_low: float = -0.005         # m: the target's lowest, from the believed centre (the palm,
    #                                 37 mm over the TCP, stays 2 mm over the module's top)
    box_high: float = 0.03          # m: the target's highest above the carry height
    wrist_margin: float = 0.05      # rad kept clear of joint 7's limits (ScriptedTending's)
    # the grip (the pick's interlocks): a grip action above `grip_above` starts a grasp cycle,
    # taken only with the TCP within (grip_low, grip_high) m of the believed module's centre
    # height ("grip_blocked" otherwise); after the cycle, below `open_below` the fingers open (a
    # regrip) while the module's bottom is less than `regrip_rise` over its seat, ignored once it
    # is lifted ("open_blocked")
    grip_above: float = 0.0
    open_below: float = -0.5
    grip_low: float = -0.005
    grip_high: float = 0.02
    regrip_rise: float = 0.002
    # v4.2 unload round 2 (user, 2026-12-08; docs/v4_2_unload_r2.md section 2): the grip's
    # stillness rule. A grasp cycle starts only with the TCP moving at most this fast (m/s; its
    # linear velocity, what the Panda's joint encoders give through its Jacobian), else the
    # action is refused ("grip_moving"). The speed-matched scripted unload starts its grip at
    # 5.9 mm/s at most (600 training-stream episodes), so the rule never binds it; round 1's
    # policy started at 43-98 mm/s, and every one of its 2 ms nest-force spikes over 50 N came
    # in such a moving grip. None: no rule (round 1, the env as built).
    grip_speed: float | None = None
    # v4.4 unload v2 round 2 (docs/v4_4_preregistration.md section 4: "the rest of the narrower
    # grip window ... aimed along the pads at the camera estimate"): a grasp cycle starts only
    # with the TCP within this of the believed module's centre (the camera's estimate, `origin`)
    # along the pads (the TCP frame's x, `pad_offset`), else "grip_blocked" as the window along
    # the fingers. None: no rule (B2, round 1, every earlier env).
    grip_pad: float | None = None
    # The next version's grip rule (a DRAFT, not approved). Part of the task: for_evaluation keeps
    # it. Every default is off: the env, its stats and its outcome exactly as before.
    # At the start of a grasp cycle, beside the limits above: the hand's turn within this of the
    # commanded one (rad), else refused.
    grip_yaw: float | None = None
    # While the fingers close, the hand is held: the start puts the hand target where the hand
    # rests (rest_target; the target may have led it by up to max_lead), and the action's motion
    # and turn are ignored until the grasp holds or fails. The compliant layer stays on.
    grip_still: bool = False
    # Before the grasp assist engages: the cell's belief of the grip (sensing.in_hand_from_grasp,
    # what _note_grip records) along the fingers within (hold_low, hold_high) m and along the pads
    # within hold_pad m, and the hand's turn within hold_yaw rad of the commanded one; else no
    # grasp, and the fingers reopen. None: that limit is off.
    hold_low: float | None = None
    hold_high: float | None = None
    hold_pad: float | None = None
    hold_yaw: float | None = None
    # after such a rejection, no grasp cycle starts for this many steps (the fingers reopen)
    reopen_steps: int = 0
    # m: the curriculum's held starts grip with the TCP this far over the believed module's centre
    held_start_height: float = 0.0
    # m: the height CellUnloadWindowEnv's height input is counted from; None: the middle of
    # (grip_low, grip_high). Set by without_grip_rule, so a policy's inputs stay as it learned them
    window_centre: float | None = None

    def __post_init__(self) -> None:
        for k in ("grip_yaw", "hold_pad", "hold_yaw"):
            v = getattr(self, k)
            if v is not None and not v > 0:
                raise ValueError(f"action.{k} {v}: over 0, or null for no limit")
        lo, hi = self.hold_low, self.hold_high
        if lo is not None and hi is not None and not lo < hi:
            raise ValueError(f"action.hold_low {lo} is not below action.hold_high {hi}")
        if self.reopen_steps < 0:
            raise ValueError(f"action.reopen_steps {self.reopen_steps}: 0 or more")

    @property
    def holds_checked(self) -> bool:
        """A limit is checked before the grasp assist engages."""
        return any(v is not None
                   for v in (self.hold_low, self.hold_high, self.hold_pad, self.hold_yaw))

    @property
    def grip_rule(self) -> bool:
        """Any part of the next version's grip rule is on (its counters are then kept)."""
        return bool(self.grip_yaw is not None or self.grip_still or self.holds_checked
                    or self.reopen_steps)

    @property
    def window_middle(self) -> float:
        return (0.5 * (self.grip_low + self.grip_high) if self.window_centre is None
                else self.window_centre)

    def without_grip_rule(self) -> UnloadActionConfig:
        """The same action layer with the grip rule off and v4.2's window (the defaults' grip_low,
        grip_high and grip_pad); the stillness rule and the window inputs' centre are kept."""
        d = UnloadActionConfig()
        off = {k: getattr(d, k) for k in (
            "grip_low", "grip_high", "grip_pad", "grip_yaw", "grip_still", "hold_low",
            "hold_high", "hold_pad", "hold_yaw", "reopen_steps", "held_start_height")}
        return replace(self, window_centre=self.window_middle, **off)


@dataclass(frozen=True)
class TrainWindowConfig:
    """The next version's unload round 2 (its pre-registration, section 6), TRAINING ONLY: the
    grip's height limits start at these and move in a straight line to the action's own
    (UnloadActionConfig.grip_low, grip_high, hold_low, hold_high), reached at `steps` training
    steps (training/callbacks.GripWindowCallback). for_evaluation drops it, so validation,
    evaluation and the cell always use the action's own."""
    grip_low: float                 # m, as the action's fields
    grip_high: float
    hold_low: float
    hold_high: float
    steps: int                      # training steps, over all envs, to the action's own limits

    def __post_init__(self) -> None:
        if self.steps <= 0 or not self.grip_low < self.grip_high \
                or not self.hold_low < self.hold_high:
            raise ValueError(f"train_window {self}: steps over 0, and each low limit below its "
                             "high one")

    def action_at(self, final: UnloadActionConfig, share: float) -> UnloadActionConfig:
        """`final` with the height limits `share` (0 to 1) of the way from the wide ones. The
        window inputs count from `final`'s middle throughout, so an input means the same height
        for the whole run."""
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"window share {share}: 0 to 1")
        if share == 1.0:
            return final
        limits = {k: getattr(self, k) + share * (getattr(final, k) - getattr(self, k))
                  for k in ("grip_low", "grip_high", "hold_low", "hold_high")}
        return replace(final, window_centre=final.window_middle, **limits)


@dataclass(frozen=True)
class UnloadComplianceConfig:
    """The compliant action layer. Before the grasp holds: the target may not lead the rest target
    into a contact (the external force above `contact_force`) by more than `lead` (the pick's).
    While held: the insertion's axis-split admittance (InsertionComplianceConfig, axis_split) set
    to the cell's compliant pull (control/extraction.CompliantPullConfig's values): across the
    nest's (vertical) axis the target backs off along the horizontal contact force by
    gain x |F|, at most `max_backoff` per step, above `contact_force`, and may not lead the rest
    target into it by more than `lead`; the yaw backs off the contact twist by yaw_gain x |T|
    (at most `max_yaw_step`) above `twist`, and may not lead the rest yaw into it by more than
    `yaw_lead`; along the axis the target may not rise further while the contacts pull the
    module down with `hold_force` or more (nor go further down while they push it up so hard)."""
    enabled: bool = True
    contact_force: float = CompliantPullConfig.contact_force   # 2 N
    lead: float = 0.001
    gain: float = CompliantPullConfig.gain                     # 5e-5 m/N
    max_backoff: float = CompliantPullConfig.max_backoff       # 1 mm
    twist: float = CompliantPullConfig.twist                   # 0.2 N m
    yaw_gain: float = CompliantPullConfig.yaw_gain             # 2e-4 rad/(N m)
    max_yaw_step: float = CompliantPullConfig.max_yaw_step     # 0.005 rad
    yaw_lead: float = 0.0005
    hold_force: float = CompliantPullConfig.hold_force         # 15 N


@dataclass(frozen=True)
class UnloadSensingConfig:
    force_noise: float = 0.1        # N per axis per step (the wrist force-torque sensor)
    torque_noise: float = 0.002     # N m per axis per step
    ext_force_noise: float = 0.5    # N per axis per step (the joint-torque external estimate)
    ext_torque_noise: float = 0.01  # N m per step


@dataclass(frozen=True)
class UnloadSuccessConfig:
    force_limit: float = 50.0       # N: the nest's damage limit (2 ms), U1
    jam_stretch: float = 0.002      # m: the weld stretched more than this in the nest: a jam
    #                                 (docs/v4_2_unload.md, the fair baselines' measure)
    cocked: float = 2.0             # deg: the module's axis from the hand's at the end, U1
    out_margin: float = 0.002       # m: its bottom this far over the rim: out (the baselines')
    carry_margin: float = 0.01      # m: the hand within this of the carry height to finish
    knock_rise: float = 0.005       # m: an unheld module lifted this far off its seat ...
    knock_tilt: float = 10.0        # deg: ... or tipped this far is knocked out of its seat
    # the insertion's seated rule (InsertionEnv.seat; InsertionSuccessConfig's values), read to
    # check the start (the module seated)
    floor_gap: float = 0.001
    tilt: float = 2.0
    slack: float = 0.0002


@dataclass(frozen=True)
class UnloadRewardConfig:
    approach: float = 10.0          # per m the hand nears the module's centre (not held)
    turn: float = 1.0               # per rad the hand nears the commanded yaw (not held)
    grasp: float = 2.0              # once, the first grasp held
    extract: float = 100.0          # per m the held module rises out of its seat (to the out
    #                                 height: depth + margin, ~2 in all)
    out: float = 3.0                # once, the held module first out of the nest
    lift: float = 10.0              # per m the held module (out) rises to the carry height
    success: float = 10.0           # once, at success
    force: float = 0.05             # per N of nest force (2 ms, the step's peak) above force_soft
    force_soft: float = 10.0        # N (the fair pull: 6 N median, the whole unload 19 N p90)
    tilt: float = 0.05              # per deg of the held module's tilt in the hand above tilt_soft
    tilt_soft: float = 1.0          # deg (the hand itself stands ~0.7 deg off vertical)
    collision: float = 0.02         # per N of the arm's push on the tester above 20 N
    collision_soft: float = 20.0
    damage: float = 10.0            # once (ends)
    jammed: float = 5.0             # once (ends)
    knocked: float = 5.0            # once (ends)
    dropped: float = 5.0            # once (ends)
    failure: float = 5.0            # at the end: handed over cocked or not finished
    time: float = 0.01              # per step
    action: float = 0.001           # x |hand action|^2
    non_finite: float = 10.0
    # v4.2 unload round 3, variant B (the user, 2026-12-10; docs/v4_2_unload_r3.md section 3):
    # the centring cost, TRAINING ONLY (for_evaluation sets `centre` to 0). Once, at the hand-off
    # (the step the finish move runs, the module held in the carry posture), whatever the outcome:
    # centre x (the part of |x| over centre_free_mm + the part of |z| over centre_free_mm), capped
    # at centre_cap; x along the pads, z along the fingers, in mm, the module's centre in the TCP
    # frame (in_hand(), the evaluator's in_hand_mm; the cell's belief is the module centred at the
    # TCP). 0 (the default): no term, the reward exactly as before.
    centre: float = 0.0             # per mm over the free band
    centre_free_mm: float = 1.0     # mm, per axis
    centre_cap: float = 8.0         # the most it costs (under the success bonus)
    # The amendment of 2026-12-10 (after the place-gap replay, the user's approval;
    # docs/v4_2_unload_r3.md section 7): along the pads its own weight and band, on the cell's
    # in-hand belief at the grip (CellUnloadEnv.grip_belief: the input the place takes) rather
    # than the true offset. None / False: as above (both axes `centre` past centre_free_mm, true).
    centre_x: float | None = None           # per mm along the pads over its band (None: centre)
    centre_free_x_mm: float | None = None   # mm along the pads (None: centre_free_mm)
    centre_x_belief: bool = False           # x: the belief at the grip, not the true offset
    # v4.4 unload v2: PLUMBING ONLY, nothing decided (option (a) of the pre-registration's
    # revision-2 proposal, the presentable hand-off, PENDING the user's decision). Every default
    # is off: the reward, the observation and the episode's end exactly as before. TRAINING ONLY:
    # for_evaluation sets every field below back to its default.
    # (i) The hand-off's place along the fingers: z, the module's centre in the TCP frame at the
    # hand-off (in_hand()[2] in mm, the evaluator's height_mm, the chain's realized z: positive is
    # B2's pilot 2's high hand-off the scripted presentation drops), read on the step the finish
    # move would run, before it; over `handoff_z_max_mm` it is "over the bound". handoff_z_mode:
    #   "off"       no term (the default);
    #   "terminate" a hard bound as a termination: a hand-off over it ends the episode there, a
    #               failure ("z_high", TRAINING_FAILURES): no finish move, no success bonus,
    #               `failure` paid, plus handoff_z_penalty; the curriculum sees no success;
    #   "step"      a hard bound as a cost: handoff_z_penalty once at a hand-off over it, the
    #               episode and its outcome unchanged;
    #   "linear"    a soft cost: handoff_z per mm over it, at most handoff_z_cap (its own cap,
    #               outside centre_cap; None: none), the episode and its outcome unchanged.
    handoff_z_mode: str = "off"
    handoff_z_max_mm: float = 0.0           # mm along the fingers (the bound)
    handoff_z_penalty: float = 0.0          # "terminate" / "step": once, over the bound
    handoff_z: float = 0.0                  # "linear": per mm over the bound
    handoff_z_cap: float | None = None      # "linear": its own cap (None: uncapped)
    # (ii) The twist against the belief: the module's true rib in the hand minus the cell's belief
    # of it left by the grip that holds (sensing.in_hand_truth's rib minus in_hand_from_grasp's,
    # wrapped to +-180 deg: the chain evaluator's twist), read with z: `twist` per deg of |twist|
    # past twist_free_deg, at most twist_cap (its own cap, outside centre_cap; None: none).
    # 0 (the default): no term.
    twist: float = 0.0                      # per deg of |twist| over the free band
    twist_free_deg: float = 0.0
    twist_cap: float | None = None

    def __post_init__(self) -> None:
        if self.handoff_z_mode not in HANDOFF_Z_MODES:
            raise ValueError(f"reward.handoff_z_mode {self.handoff_z_mode!r}: one of "
                             f"{HANDOFF_Z_MODES}")


HANDOFF_Z_MODES = ("off", "terminate", "step", "linear")
# the v4.4 plumbing's training-only failure (reward.handoff_z_mode "terminate"); never an
# evaluated env's (for_evaluation turns the term off), so not in FAILURES
TRAINING_FAILURES = ("z_high",)
# the grip rule's counters, in `stats` (and so in the outcome) only while the rule is on
GRIP_RULE_STATS = ("grip_requests", "first_request_accepted", "refused_height", "refused_pad",
                   "refused_yaw", "refused_reopening", "hold_rejected_height",
                   "hold_rejected_pad", "hold_rejected_yaw", "held_start_missed")
# UnloadRewardConfig's v4.4 unload v2 fields at their defaults (off): what for_evaluation sets
V2_TERMS_OFF = dict(handoff_z_mode="off", handoff_z_max_mm=0.0, handoff_z_penalty=0.0,
                    handoff_z=0.0, handoff_z_cap=None, twist=0.0, twist_free_deg=0.0,
                    twist_cap=None)


def _curriculum_default() -> InsertionCurriculumConfig:
    """The insertion's reverse curriculum (configs/insertion_v2.yaml's), run backwards: the most
    advanced start (`low`, -15 mm: the module held, pulled to the rim) to the open hand `high`
    over the grip point, growing with success; 15 % of the episodes from the carry start."""
    return InsertionCurriculumConfig(
        enabled=True, mode="reverse", low=-NEST_DEPTH, low_min=-NEST_DEPTH, high=0.005,
        high_min=0.005, grow=1.5, raise_above=0.7, lower_below=0.2, carry_share=0.15)


@dataclass(frozen=True)
class CellUnloadConfig:
    variation: UnloadVariationConfig = field(default_factory=UnloadVariationConfig)
    action: UnloadActionConfig = field(default_factory=UnloadActionConfig)
    compliance: UnloadComplianceConfig = field(default_factory=UnloadComplianceConfig)
    sensing: UnloadSensingConfig = field(default_factory=UnloadSensingConfig)
    success: UnloadSuccessConfig = field(default_factory=UnloadSuccessConfig)
    reward: UnloadRewardConfig = field(default_factory=UnloadRewardConfig)
    curriculum: InsertionCurriculumConfig = field(default_factory=_curriculum_default)
    horizon: int = 300              # policy steps (15 s at 20 Hz; the fair unload: 5.8 s median,
    #                                 7.6 s max, the drawer's the longest)
    settle_steps: int = 10          # control steps held still at the start (the module settles)
    # the grasp assist's rotational weight in the env's own scene (decision 5); a live env keeps
    # its scene's (the cell's)
    grasp_torquescale: float = 5.0
    # the shared speed limits the env's controller runs under in its own scene (the proposed
    # v4.2 limits; None: none); a live env runs under the cell's governor
    speed_limit: SpeedLimitConfig | None = field(
        default_factory=lambda: SpeedLimitConfig(**PROPOSED))
    # v4.2: the speed-matched scripts (control/fast_scripts.py): the env's scripted unload
    # (ScriptedUnloadPolicy) and its finish move as the fair cell runs them
    # (TestCellController(fast_scripts=True)); off by default
    fast_scripts: bool = False
    # v4.2 unload round 1 (user, 2026-12-01; docs/v4_2_targets.md 4.3): train with the camera
    # widened to the stretch level (insertion.STRETCH: sigma 1.5 mm clipped at 4 mm, 1 deg
    # clipped at 3 deg) on both the module and the nest, while validation and evaluation keep
    # the variation as written (the cell's): the env's own episodes take `stretched()`, and
    # for_evaluation turns it off. A live env (the cell's scene) never widens its camera.
    train_stretch_camera: bool = False
    # v4.2 unload round 2 (user, 2026-12-08; docs/v4_2_unload_r2.md): the reverse curriculum's
    # hover starts (the open hand h >= 0 over the grip point) put the wrist at a yaw drawn
    # uniformly between the carry start's and the commanded grasp's, instead of at the commanded
    # one, so the wrist's turn (90 deg at the drawer) is trained from every height, not only
    # from the carry start (round 1's drawer failure, docs/v4_2_unload_r1.md section 5).
    # Training only: for_evaluation turns it off; held starts (h < 0) grip at the commanded yaw.
    train_hover_turn: bool = False
    # v4.2 unload round 2, pilot 2 (user, 2026-12-09; docs/v4_2_unload_r2.md section 5): the turn
    # only for hover starts at least this high (m over the grip point); lower ones start at the
    # commanded yaw, as round 1's. Pilot 1's turned starts low over the module gripped 3-5 deg
    # short of the turn (13-15 of 60 over 50 N at 10 and 25 mm, against 1-5 unturned) and its
    # curriculum stalled at 25-38 mm. (The draw is unchanged: the share is drawn, then dropped.)
    train_hover_turn_min: float = 0.0
    # The next version's unload round 2, training only: the grip window narrows during the run.
    # None: the action's own limits throughout.
    train_window: TrainWindowConfig | None = None

    def __post_init__(self) -> None:
        a = self.action
        if self.train_window is not None and None in (a.hold_low, a.hold_high):
            raise ValueError("train_window narrows to action.hold_low and hold_high: set both")

    @classmethod
    def from_yaml(cls, path: str | Path) -> CellUnloadConfig:
        return load_yaml(cls, path)

    def for_evaluation(self) -> CellUnloadConfig:
        """The task as evaluated: no training curriculum (every episode starts at the carry
        posture, the hand open), the camera as written (no training-only stretch), no
        training-only turned hover starts, no training-only centring cost (round 3's variant B),
        no training-only hand-off z or twist term (v4.4's plumbing: every field at its default),
        no training-only wide grip window (train_window); everything else kept."""
        return replace(self, curriculum=replace(self.curriculum, enabled=False),
                       train_window=None,
                       train_stretch_camera=False, train_hover_turn=False,
                       reward=replace(self.reward, centre=0.0, centre_x=None,
                                      centre_free_x_mm=None, centre_x_belief=False,
                                      **V2_TERMS_OFF))

    def stretched(self) -> CellUnloadConfig:
        """This config with the module's and the nest's cameras at the stretch level
        (insertion.STRETCH, as unload_stretch_v1 draws them), the flag consumed."""
        v = self.variation
        return replace(self, train_stretch_camera=False,
                       variation=replace(v, insertion=replace(v.insertion, **STRETCH),
                                         **STRETCH))


# --- the environment ----------------------------------------------------------------------------
class CellUnloadEnv(InsertionEnv):
    """See the module's docstring. Built on InsertionEnv for its scene, controller, tester layout
    and camera belief, its nest-force watch and its force and rest-target measurements;
    everything about the episode (start, observation, action, judgement) is the unload's own."""
    metadata = {"render_modes": []}
    ACTION_SCHEMA = ACTION_SCHEMA

    def __init__(self, config: CellUnloadConfig | None = None, scene: Line | None = None) -> None:
        cfg = config or CellUnloadConfig()
        if cfg.train_stretch_camera and scene is None:      # (training: the widened camera)
            cfg = cfg.stretched()
        self.ins_config = InsertionConfig(variation=cfg.variation.insertion)
        super().__init__(self.ins_config, scene=scene)
        self.config = cfg
        if not self.live:
            self.line.config = replace(self.line.config,
                                       grasp_torquescale=float(cfg.grasp_torquescale))
            lim = cfg.speed_limit
            if lim is not None:
                self.ctl.speed_limit = lim
                if lim.hand_speed is not None or lim.hand_accel is not None:
                    self.ctl.governor = SpeedGovernor(lim, self.ctl.ik, self.ctl.dt)
        if cfg.fast_scripts:
            from polypanda.control.fast_scripts import FastScripts
            if cfg.speed_limit is None:
                raise ValueError("fast_scripts needs the speed limits on (speed_limit)")
            self.ctl.fast = FastScripts()
        self.camera = cfg.variation.camera()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self._gripper = self.arm.gripper_actuator
        self.held = False
        self.start_low = cfg.curriculum.low
        self.start_high = cfg.curriculum.high
        self.standin_policy = ScriptedUnloadPolicy(cfg)
        self._final_action = cfg.action
        if cfg.train_window is not None:
            self.set_window_share(0.0)

    def set_window_share(self, share: float) -> None:
        """How far the training window has narrowed (config.train_window): 0 its wide start, 1
        the action's own limits."""
        w = self.config.train_window
        if w is None:
            raise ValueError("this env has no train_window")
        self.config = replace(self.config, action=w.action_at(self._final_action, float(share)))

    # --- the module ---------------------------------------------------------------------------
    def use_part(self, part: CubeIndices) -> None:
        """The module unloaded: InsertionEnv's, with the robot (for the external force) the arm
        alone until the module is held, and the module's own grasp-assist weld."""
        super().use_part(part)
        self._robot[part.body] = False
        self._weld = self.model.equality(f"assist{self.line.cubes.index(part)}").id
        self.held = False
        self._ext = None

    def _set_held(self, held: bool) -> None:
        self.held = bool(held)
        self._robot[self.part.body] = self.held
        self._ext = None

    def joint_give(self) -> np.ndarray:
        """The arm's static give under its own weight and, once held, the module's."""
        m, d = self.model, self.data
        dofs = self._arm_dofs
        tau = d.qfrc_bias[dofs].copy()
        if self.held:
            mujoco.mj_jac(m, d, self._jacp, None, d.xipos[self.part.body], self._hand)
            tau += self._jacp[2, dofs] * self._part_weight
        self._give = tau / self._kp
        return self._give

    # --- episodes -----------------------------------------------------------------------------
    def draw_episode(self, rng: np.random.Generator, tester: str | None = None) -> dict:
        """One episode (JSON-able): InsertionEnv's (by its own code, the same draws in the same
        order), then where the module sits in its nest and the camera's error on it."""
        v = self.config.variation
        ep = InsertionEnv.draw_episode(SimpleNamespace(config=self.ins_config, pool=None), rng,
                                       tester)
        ep["seat"] = [float(x) for x in rng.uniform(-v.seat, v.seat, 2) * ep["clearance"]]
        e, yaw = self.camera.draw(rng)
        ep["seen_err"] = {"xy": [float(e[0]), float(e[1])], "yaw": float(yaw)}
        return ep

    def module_estimate(self, ep: dict) -> tuple[np.ndarray, float]:
        """The camera's estimate of the module in the nest now, with the episode's error (the
        true height kept, as control/sensing.CameraModel.see)."""
        c = self.data.xpos[self.part.body].copy()
        c[:2] += np.asarray(ep["seen_err"]["xy"], dtype=float)
        return c, cube_yaw(self.data, self.part) + float(ep["seen_err"]["yaw"])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.live:
            raise ValueError("a live env (in the test cell) starts with begin_live, not reset")
        gym.Env.reset(self, seed=seed)
        options = options or {}
        if "episode" in options:
            ep, how = dict(options["episode"]), "explicit"
        else:
            ep, how = self.draw_episode(self.np_random, options.get("tester")), "draw"
        if ep["tester"] not in self.spots:
            raise ValueError(f"unknown tester {ep['tester']!r}")
        cur, height = self.config.curriculum, options.get("start_height")
        frac = None
        if height is None and cur.enabled:
            if cur.mode != "reverse" or self.np_random.uniform() >= cur.carry_share:
                frac = float(self.np_random.uniform())
        turn = None                 # (round 2: the hover start's share of the wrist's turn)
        if self.config.train_hover_turn and (height is not None or frac is not None):
            turn = float(self.np_random.uniform())
        self.setup(ep)
        self.episode = ep
        self._begin_unload(ep["tester"], self.ctl.beliefs[ep["tester"]],
                           self.module_estimate(ep))
        self.start_height = None
        if height is not None or frac is not None:
            top = self.start_top()
            if height is None:
                low = min(self.start_low, top)
                high = min(max(self.start_high, low), top)
                height = low + frac * (high - low)
            if turn is not None and height < self.config.train_hover_turn_min:
                turn = None         # (pilot 2: no turned start low over the module)
            if height < top - 1e-6:
                self._advance(float(height), turn)
                self.start_height = float(height)
        info = {"episode": ep, "start": how, "tester": self.tester}
        if cur.enabled or self.start_height is not None:
            info["start_height"] = self.start_height
        return self.observation(), info

    def setup(self, ep: dict) -> None:
        """The scene of episode `ep` at the unload's hand-over: the testers laid out (the
        episode's own moved, turned and with its nest), the episode's tester open (a drawer on
        its index pin), the module seated in its nest where the episode puts it (its key in the
        slot, on the floor), released; the robot at the tester's rail stop in the carry posture
        facing it, the hand open; the tester measured by the camera (ctl.beliefs); settled. The
        cell's controller arrives at the same state by its own moves (the insertion, the test,
        the door's opening: TestCellController.take_out)."""
        if self.live:
            raise ValueError("a live env's scene is the test cell's: it sets up no episode")
        m, d, line, ctl = self.model, self.data, self.line, self.ctl
        self._detach_hooks()
        mujoco.mj_resetData(m, d)          # (no state from the last episode, the solver's too)
        line.reset_line(_order())
        self.tester = name = ep["tester"]
        self._layout(ep)
        stop, angle = self._station(name)
        d.qpos[line.rail.joint_qpos] = stop
        d.ctrl[line.rail.actuator] = stop
        q = ctl.carry.copy()
        q[0] += angle
        d.qpos[self.arm.arm_qpos] = q
        for adr in self._finger_qpos:
            d.qpos[adr] = FINGER_OPEN
        for other, mach in line.machines.items():
            d.qpos[mach.door_qpos] = mach.cfg.travel if other == name else 0.0
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        part = line.cubes[0]
        self.use_part(part)
        origin, R = self.nest_frame()
        mach = line.machines[name]
        c = origin + R @ [*ep["seat"], 0.0]
        yaw = float(np.arctan2(R[1, 0], R[0, 0])) + float(mach.cfg.key_yaw)
        d.qpos[part.qpos:part.qpos + 7] = [c[0], c[1], origin[2] + float(part.half_size[2])
                                          + 1e-4, *_yaw_quat(yaw)]
        d.eq_active[self._weld] = 0
        mujoco.mj_forward(m, d)
        for mach in line.machines.values():
            mach.reset()
        if line.spots[name].kind == "drawer":
            line.machines[name].index_open()
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_OPEN
        d.ctrl[self.arm.arm_actuators] = q
        d.ctrl[self._gripper] = GRIPPER_OPEN
        ctl.ik_failures = 0
        ctl.beliefs = {name: self.camera_belief(ep)}
        if ctl.governor is not None:
            ctl.governor.reset(q)
        ctl.step(self.config.settle_steps)

    def begin_live(self, part: CubeIndices, tester: str, belief, q_cmd, grip: float,
                   seen: tuple | None = None, seed: int | None = None, **_) -> np.ndarray:
        """A live env's unload (in the test cell) from the scene as it is: the module `part` in
        tester `tester`'s nest, the robot at its rail stop in the carry posture facing it, the
        hand open; `belief` the cell's camera belief of the tester (the drawer's grasp rule reads
        it), `seen` the cell's camera estimate of the module (centre, faces' yaw; None: the env's
        own camera, drawn from its sensors' stream). The arm commanded `q_cmd`, the gripper
        `grip`; the sensors' noise seeded by `seed`. Then the same start as `reset`'s
        (`_begin_unload`)."""
        if not self.live:
            raise ValueError("begin_live is for a live env (CellUnloadEnv(scene=...))")
        if tester not in self.spots:
            raise ValueError(f"unknown tester {tester!r}")
        gym.Env.reset(self, seed=seed)
        self._detach_hooks()
        self.use_part(part)
        self._set_held(self.line.attached(part))
        self.episode = None
        self.start_height = None
        ctl = self.ctl
        ctl.q_cmd, ctl.grip = np.array(q_cmd, dtype=float).copy(), float(grip)
        ctl.ik_failures = 0
        # the cell's limits for the env's own scripted moves (the finish), as its governor's
        ctl.speed_limit = None if ctl.governor is None else ctl.governor.limit
        if seen is None:
            seen = self.camera.see(self.data, part, self.np_random)
        self._begin_unload(tester, belief, seen)
        return self.observation()

    def end_live(self) -> None:
        self._detach_hooks()

    # --- the start ----------------------------------------------------------------------------
    def commanded_grasp(self, seen: tuple) -> float:
        """The cell's grasp of the module seen at `seen` (centre, faces' yaw): ScriptedTending
        .unload's rule (the closing yaw of the face pair nearest the carry yaw; at a drawer the
        face pairs closing across it, the wrist turned the least within its range). Returns the
        closing yaw, counted from the carry yaw the way the wrist turns."""
        ctl = self.ctl
        c, faces = np.asarray(seen[0], dtype=float), float(seen[1])
        carry = ctl.carry_yaw(ctl.angle_of(c))
        yaw = grasp_closing_yaw(faces, carry)
        b = ctl.beliefs.get(self.tester)
        if b is not None and b.config.kind == "drawer":
            turns = [t for k in range(4) for t in ctl._wrist_turns(
                faces + k * np.pi / 2 - carry, ctl.q_cmd[6], carry, ctl.hand_axis(b))]
            if turns:
                yaw = carry + min(turns, key=abs)
        return float(yaw)

    def _commanded_tcp(self) -> np.ndarray:
        pos, _ = self.ctl.ik.forward(self.ctl.q_cmd)
        base = self.ctl.base_xy()
        return np.array([pos[0] + base[0], pos[1] + base[1], pos[2]])

    def _begin_unload(self, tester: str, belief, seen: tuple) -> None:
        """The unload's start, shared by the env's episodes and the cell's unloads
        (`begin_live`): the tester and its belief, the module's estimate, the commanded grasp,
        the grasp frame, the hand target where the arm is commanded, the wrist's range, the
        believed nest, the clock, the counters and the watches."""
        ctl = self.ctl
        self.tester = tester
        self.belief = belief
        ctl.beliefs[tester] = belief
        self.seen = (np.asarray(seen[0], dtype=float).copy(), float(seen[1]))
        self.grip_belief: np.ndarray | None = None    # (the cell's in-hand belief: _note_grip)
        self.grip_belief_rib: float | None = None     # (its rib, rad in the hand: _note_grip)
        self.yaw_cmd = self.commanded_grasp(self.seen)
        self.origin = self.seen[0].copy()
        self.G = _rz(self.yaw_cmd)
        self.angle = ctl.angle_of(self.origin)
        self.target = self._commanded_tcp()
        carry_yaw = ctl.carry_yaw(ctl.base_angle)
        self.target_yaw = carry_yaw + float(ctl.carry[6] - ctl.q_cmd[6])
        a = self.config.action
        lo, hi = ctl.ik.q_low[6] + a.wrist_margin, ctl.ik.q_high[6] - a.wrist_margin
        q7 = float(ctl.carry[6])
        self.yaw_range = (carry_yaw + q7 - hi, carry_yaw + q7 - lo)
        self.carry_height = ctl.config.carry_height
        cfg = belief.config
        self.nest_belief = np.array([belief.origin[0], belief.origin[1],
                                     cfg.nest_floor + cfg.pocket_depth])
        self.kind = np.array([float(cfg.kind == k) for k in KINDS])
        self._begin()

    def _begin(self) -> None:
        """The episode's clock, counters and watches start here (also after a curriculum
        start)."""
        d = self.data
        self._set_held(self.line.attached(self.part))
        self.grip_closed = self.ctl.grip == GRIPPER_CLOSED
        self.closed_steps = self.ctl.config.grip_steps if self.held else 0
        self.ever_held = self.held
        self.lifted_held = False
        self.ever_out = False
        self.finished = False
        self._failure: str | None = None
        self._paid_grasp = self.held          # (a held curriculum start earns no grasp bonus)
        if not self.held or not hasattr(self, "seat_bottom"):
            self.seat_bottom = self.part_bottom()
        self.t0 = float(d.time)
        self.steps = 0
        self.stats = {"peak_force": 0.0, "peak_force_ctl": 0.0, "peak_force_held": 0.0,
                      "peak_ext_force": 0.0, "peak_arm_force": 0.0, "stretch": 0.0,
                      "tilt_in_nest": 0.0, "grip_closes": 0, "grasps": 0, "missed": 0,
                      "grip_blocked": 0, "open_blocked": 0, "comply_steps": 0, "held_steps": 0,
                      "lead_clips": 0, "box_clips": 0, "yaw_clips": 0, "grip_moving": 0}
        self._reopening = 0                   # (the grip rule: steps left before a new start)
        self.grips: list[dict] = []           # (the grip rule: every grasp cycle's readings)
        if self.config.action.grip_rule:
            self.stats.update(dict.fromkeys(GRIP_RULE_STATS, 0))
        self._weld_rel = (np.asarray(self.model.eq_data[self._weld][3:6]).copy()
                          if self.held else None)
        self._ext = None
        self._step_peak = 0.0
        self._last_force = 0.0
        self._damaged = False
        self._reflex_on = False
        self._attach_hooks()
        self._prev = self._potentials()

    def start_top(self) -> float:
        """The carry start's height over the grip point (m): the hand target's over the
        believed module's centre."""
        return float(self.target[2] - self.origin[2])

    def _advance(self, height: float, turn: float | None = None) -> None:
        """A curriculum start (training; InsertionCurriculumConfig, mode reverse) from the carry
        start: `height` >= 0, the open hand `height` over the grip point (the believed module's
        centre), at the commanded yaw (the arm put there by the cell's IK and settled), or, with
        `turn` in [0, 1] (round 2's train_hover_turn), at the carry start's yaw plus that share of
        the turn to the commanded one; < 0, the grip run there at the commanded yaw (the fingers
        closed for grip_steps, the grasp assist engaged as the cell's), then the module pulled
        -`height` up out of its seat through the compliant layer at the fair pull's 1.5 mm per
        step. The hand is put where its rest target holds it (the TCP at the point, commanded
        where the servos' give keeps it there, as InsertionEnv._lower puts it)."""
        m, d, ctl = self.model, self.data, self.ctl
        self._detach_hooks()
        a = self.config.action
        goal = self.origin + [0.0, 0.0, height if height >= 0.0 else a.held_start_height]
        yaw = float(self.yaw_cmd)
        if turn is not None and height >= 0.0:
            yaw = float(self.target_yaw + turn * (self.yaw_cmd - self.target_yaw))
        q = ctl._solve(goal, top_down_quat(yaw), ctl.q_cmd)
        d.qpos[self.arm.arm_qpos] = q
        d.qvel[self.arm.arm_qvel] = 0.0
        mujoco.mj_forward(m, d)
        self.target_yaw = yaw
        self.target, self.target_yaw = self.rest_target(), float(self._rest_yaw)
        ctl.q_cmd = ctl._solve(self.target, top_down_quat(self.target_yaw), q)
        d.ctrl[self.arm.arm_actuators] = ctl.q_cmd
        if ctl.governor is not None:
            ctl.governor.reset(ctl.q_cmd)
        ctl.step(self.config.settle_steps)
        missed = False
        if height < 0.0:
            ctl.grip = GRIPPER_CLOSED
            ctl.step(ctl.config.grip_steps)
            if self.hold_refusal() is None and self.line.attach(self.part):
                self._note_grip()
                self._set_held(True)
                bottom0 = self.part_bottom()
                rise = CompliantPullConfig.speed * ctl.dt
                for _ in range(2 * int(np.ceil(-height / rise)) + 10):
                    if self.part_bottom() - bottom0 >= -height:
                        break
                    self._ext = None
                    rest = self.rest_target()
                    target = np.array([rest[0], rest[1], self.target[2] + rise])
                    self.target, self.target_yaw = self.comply(target, self._rest_yaw)
                    ctl.q_cmd = ctl._solve(self.target, top_down_quat(self.target_yaw), ctl.q_cmd)
                    ctl.step()
                self._ext = None
            else:
                missed = True
                ctl.grip = GRIPPER_OPEN
                ctl.step(ctl.config.grip_steps)
        self._begin()
        if a.grip_rule:
            self.stats["held_start_missed"] = int(missed)

    # --- measurements -------------------------------------------------------------------------
    def part_bottom(self) -> float:
        """The module's lowest point (world z)."""
        d, p = self.data, self.part
        R = d.xmat[p.body].reshape(3, 3)
        return float((d.xpos[p.body] + self._corners @ R.T)[:, 2].min())

    def ext(self) -> tuple[np.ndarray, float]:
        """The external force on the robot (and the held module) and its torque about the
        vertical through the TCP (InsertionEnv.external_force), measured once per state."""
        if self._ext is None:
            self._ext = self.external_force()
        return self._ext

    def tilt_in_hand(self) -> float:
        """The module's axis against the hand's (deg; the fair baselines' measure)."""
        d = self.data
        up = d.xmat[self.part.body].reshape(3, 3)[:, 2]
        down = -d.xmat[self._hand].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arccos(np.clip(abs(up @ down), -1.0, 1.0))))

    def tilt(self) -> float:
        """The module's tilt from the vertical (deg)."""
        R = self.data.xmat[self.part.body].reshape(3, 3)
        return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))

    def in_hand(self) -> np.ndarray:
        """The module's centre in the TCP frame (m): x along the pads, y across, z along the
        hand's axis."""
        d = self.data
        R = d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        return R.T @ (d.xpos[self.part.body] - d.site_xpos[self.arm.tcp_site])

    def _note_grip(self) -> None:
        """At every grip that holds (the module just attached): the cell's in-hand belief that
        grip leaves, as TestCellController records a learned grip's (sensing.in_hand_from_grasp
        with the camera estimate the grip was aimed by, `seen`, at the TCP as the fingers have
        closed). Its x is what the place takes in as the module's place along the pads. A read
        only: nothing in the simulation changes. Its rib is kept beside it (`grip_belief_rib`,
        v4.4's twist term reads it)."""
        b = in_hand_from_grasp(self.ctl, self.seen[0], self.seen[1])
        self.grip_belief = b.offset.copy()
        self.grip_belief_rib = float(b.rib)

    def centre_cost(self) -> float:
        """Round 3's variant B (UnloadRewardConfig.centre, centre_x): the module's offset along
        the pads (x) and along the fingers (z) past each axis's free band, per mm, added, capped;
        0 if not held. z is the true offset at the hand-off (in_hand); x is the true offset too,
        or with `centre_x_belief` the cell's belief at the grip (grip_belief; the true offset if
        no grip was noted)."""
        r = self.config.reward
        if not self.line.attached(self.part):
            return 0.0
        x, _, z = self.in_hand() * 1000.0
        if r.centre_x_belief and self.grip_belief is not None:
            x = self.grip_belief[0] * 1000.0
        wx = r.centre if r.centre_x is None else r.centre_x
        fx = r.centre_free_mm if r.centre_free_x_mm is None else r.centre_free_x_mm
        cost = (wx * max(0.0, abs(float(x)) - fx)
                + r.centre * max(0.0, abs(float(z)) - r.centre_free_mm))
        return float(min(r.centre_cap, cost))

    # --- v4.4 unload v2's hand-off terms (plumbing; off by default) ----------------------------
    def handoff_z_mm(self) -> float:
        """The module's centre along the fingers in the TCP frame now (mm; in_hand()[2])."""
        return float(self.in_hand()[2] * 1000.0)

    def twist_deg(self) -> float | None:
        """The held module's true rib in the hand minus the cell's belief of it left by the grip
        (deg, wrapped to +-180; sensing.in_hand_truth's rib minus in_hand_from_grasp's, the chain
        evaluator's twist); None if not held or no grip was noted. A read only."""
        rib = getattr(self, "grip_belief_rib", None)
        if rib is None or not self.line.attached(self.part):
            return None
        from polypanda.control.sensing import in_hand_truth
        return float(np.degrees(_wrap(in_hand_truth(self.ctl, self.part).rib - rib)))

    def handoff_reading(self) -> dict | None:
        """At the hand-off (the step the finish move would run, before it): z along the fingers
        (mm), the twist (deg) and whether z is over the bound; None while both v4.4 terms are off
        (nothing is read then)."""
        r = self.config.reward
        if r.handoff_z_mode == "off" and not r.twist:
            return None
        z = self.handoff_z_mm()
        return {"z_mm": z, "twist_deg": self.twist_deg(), "z_high": z > r.handoff_z_max_mm}

    def handoff_terms(self, h: dict) -> dict:
        """The v4.4 terms (UnloadRewardConfig.handoff_z_*, twist) of a hand-off reading `h`:
        a "handoff_z" term while its mode is on, a "twist" term while its weight is."""
        r = self.config.reward
        terms = {}
        over = max(0.0, h["z_mm"] - r.handoff_z_max_mm)
        if r.handoff_z_mode in ("terminate", "step"):
            terms["handoff_z"] = -r.handoff_z_penalty if h["z_high"] else 0.0
        elif r.handoff_z_mode == "linear":
            cost = r.handoff_z * over
            terms["handoff_z"] = -(cost if r.handoff_z_cap is None
                                   else min(r.handoff_z_cap, cost))
        if r.twist:
            tw = h["twist_deg"]
            cost = 0.0 if tw is None else r.twist * max(0.0, abs(tw) - r.twist_free_deg)
            terms["twist"] = -(cost if r.twist_cap is None else min(r.twist_cap, cost))
        return terms

    def rise(self) -> float:
        """The module's bottom over its seat (m)."""
        return self.part_bottom() - self.seat_bottom

    def out(self) -> bool:
        return self.part_height_over_rim() > self.config.success.out_margin

    def grasp(self) -> dict:
        """The grasp assist's weld (the module's pose in the hand frame) and the fingers."""
        eq = self.model.eq_data[self._weld]
        return {"rel_pos": [float(x) for x in eq[3:6]], "rel_quat": [float(x) for x in eq[6:10]],
                "fingers": [float(self.data.qpos[a]) for a in self._finger_qpos]}

    def tcp_speed(self) -> float:
        """The TCP's linear speed (m/s), from the simulator's site velocity (on a Panda, the
        joint encoders' velocities through the arm's Jacobian)."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                                 self.arm.tcp_site, v, 0)
        return float(np.linalg.norm(v[3:]))

    def pad_offset(self) -> float:
        """The TCP's offset (m) from the believed module's centre (the camera's estimate,
        `origin`) along the pads: the TCP frame's x axis, as in_hand's x (a read only)."""
        d = self.data
        R = d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        return float(R[:, 0] @ (d.site_xpos[self.arm.tcp_site] - self.origin))

    def yaw_error(self) -> float:
        """The hand's turn from the commanded grasp's (rad, wrapped to +-pi; a read only)."""
        return float(_wrap(self.hand_yaw() - self.yaw_cmd))

    def grip_errors(self) -> dict:
        """What the grip rule reads at a grasp cycle's start: the TCP's height over the believed
        module's centre and its offset along the pads (m), the hand's turn from the commanded one
        (rad). Reads only."""
        return {"height": float(self.data.site_xpos[self.arm.tcp_site][2] - self.origin[2]),
                "pad": self.pad_offset(), "yaw": self.yaw_error()}

    def hold_errors(self) -> dict:
        """What the rule reads before the grasp assist engages: the cell's belief of the grip
        (sensing.in_hand_from_grasp, as _note_grip records it: the believed centre from the TCP,
        so along the pads its sign is the opposite of pad_offset's) and the hand's turn from the
        commanded one. Reads only."""
        b = in_hand_from_grasp(self.ctl, self.seen[0], self.seen[1]).offset
        return {"height": float(b[2]), "pad": float(b[0]), "yaw": self.yaw_error()}

    def hold_refusal(self, e: dict | None = None) -> str | None:
        """The first of the hold's limits (`hold_*`) that the grip is outside ("height", "pad" or
        "yaw"), or None: inside them all, or none set."""
        c = self.config.action
        if not c.holds_checked:
            return None
        e = self.hold_errors() if e is None else e
        if ((c.hold_low is not None and e["height"] < c.hold_low)
                or (c.hold_high is not None and e["height"] > c.hold_high)):
            return "height"
        if c.hold_pad is not None and abs(e["pad"]) > c.hold_pad:
            return "pad"
        if c.hold_yaw is not None and abs(e["yaw"]) > c.hold_yaw:
            return "yaw"
        return None

    def hand_yaw(self) -> float:
        meas = closing_yaw(self.data.site_xmat[self.arm.tcp_site].reshape(3, 3))
        return self.target_yaw + _wrap(meas - self.target_yaw)

    def _after_control_step(self) -> None:
        """After every control step: the clock, the 50 ms force sample, and, while the module is
        held in the nest, the jam watch (the weld's stretch: the module against where the grasp
        holds it) and its tilt (the fair baselines' measures, at the control steps); the external
        force's peak. Reads the grasp from the scene, so a script run on the env's controller is
        watched alike."""
        st = self.stats
        self.steps += 1
        self._ext = None
        st["peak_force_ctl"] = max(st["peak_force_ctl"], self._last_force)
        d = self.data
        if self.line.attached(self.part):
            st["held_steps"] += 1
            if self._weld_rel is None:
                self._weld_rel = np.asarray(self.model.eq_data[self._weld][3:6]).copy()
            if self.part_height_over_rim() < 0.0:
                pred = d.xpos[self._hand] + d.xmat[self._hand].reshape(3, 3) @ self._weld_rel
                st["stretch"] = max(st["stretch"],
                                    float(np.linalg.norm(d.xpos[self.part.body] - pred)))
                st["tilt_in_nest"] = max(st["tilt_in_nest"], self.tilt())
        if self.recorder is not None:
            self.recorder.after_step(self)

    def _watch(self) -> None:
        """After every physics step: the nest force (InsertionEnv.nest_force), its peak, and its
        peak while the module is held (the pull)."""
        f = self.nest_force()
        self._last_force = f
        if f > self._step_peak:
            self._step_peak = f
            st = self.stats
            if f > st["peak_force"]:
                st["peak_force"] = f
                if f > self.config.success.force_limit:
                    self._damaged = True
        if f > self.stats["peak_force_held"] and self.data.eq_active[self._weld]:
            self.stats["peak_force_held"] = f

    # --- observation --------------------------------------------------------------------------
    def to_frame(self, v: np.ndarray) -> np.ndarray:
        return self.G.T @ v

    def observation(self) -> np.ndarray:
        d, n, ctl = self.data, self.config.sensing, self.ctl
        tcp = d.site_xpos[self.arm.tcp_site]
        R = self.G.T @ d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        rest = self.rest_target()
        w = self.wrench() if self.held else np.zeros(6)
        F, tz = self.ext()
        rng = self.np_random
        force = self.to_frame(w[:3]) + rng.normal(0.0, n.force_noise, 3)
        torque = self.to_frame(w[3:]) + rng.normal(0.0, n.torque_noise, 3)
        ext = self.to_frame(F) + rng.normal(0.0, n.ext_force_noise, 3)
        ext_t = tz + float(rng.normal(0.0, n.ext_torque_noise))
        return np.concatenate([
            d.qpos[self.arm.arm_qpos], d.qvel[self.arm.arm_qvel], ctl.q_cmd,
            self.to_frame(tcp - self.origin), R[:, :2].T.flatten(),
            self.to_frame(self.target - self.origin), [self.target_yaw - self.yaw_cmd],
            [self.yaw_cmd - self.hand_yaw()],
            self.to_frame(rest - self.origin), [self._rest_yaw - self.yaw_cmd],
            self.to_frame(self.nest_belief - self.origin), self.kind,
            [ctl.finger_gap(), float(self.grip_closed), float(self.held),
             float(d.actuator_force[self._gripper])],
            force, torque, ext, [ext_t], [self.steps / self.config.horizon],
        ]).astype(np.float32)

    # --- the action layer ---------------------------------------------------------------------
    def comply(self, target: np.ndarray, yaw: float) -> tuple[np.ndarray, float]:
        """The compliant layer (UnloadComplianceConfig) on a new hand target and yaw."""
        cc = self.config.compliance
        out, turned = target.copy(), float(yaw)
        rest = self.rest_target()
        F, tz = self.ext()
        if not self.held:
            f = float(np.linalg.norm(F))
            if f > cc.contact_force:
                n = F / f
                lead = float((rest - out) @ n)
                if lead > cc.lead:
                    out += n * (lead - cc.lead)
        else:
            fl = float(np.hypot(F[0], F[1]))
            if fl > cc.contact_force:
                n = F[:2] / fl
                out[:2] += n * min(cc.gain * fl, cc.max_backoff)
                lead = float((rest[:2] - out[:2]) @ n)
                if lead > cc.lead:
                    out[:2] += n * (lead - cc.lead)
            prev = float(self.target[2])
            if F[2] <= -cc.hold_force and out[2] > prev:
                out[2] = prev                    # caught: the rise holds
            elif F[2] >= cc.hold_force and out[2] < prev:
                out[2] = prev
            if abs(tz) > cc.twist:
                s = float(np.sign(tz))
                turned += s * min(cc.yaw_gain * abs(tz), cc.max_yaw_step)
                lead = s * (self._rest_yaw - turned)
                if lead > cc.yaw_lead:
                    turned += s * (lead - cc.yaw_lead)
        if np.any(out != target) or turned != yaw:
            self.stats["comply_steps"] += 1
        return out, turned

    def command(self, action) -> None:
        """Apply one action to the grip and the hand target (no physics)."""
        c, ctl = self.config.action, self.ctl
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if not self.grip_closed:
            reopening = self._reopening > 0          # (the grip rule: after a rejected hold)
            self._reopening -= reopening
            if a[4] > c.grip_above:
                dz = float(self.data.site_xpos[self.arm.tcp_site][2] - self.origin[2])
                why = None                           # (the grip rule's name for the refusal)
                if reopening:
                    why = "reopening"
                elif not c.grip_low <= dz <= c.grip_high:
                    self.stats["grip_blocked"] += 1
                    why = "height"
                elif c.grip_pad is not None and abs(self.pad_offset()) > c.grip_pad:
                    self.stats["grip_blocked"] += 1          # (v4.4 round 2's pad window)
                    why = "pad"
                elif c.grip_yaw is not None and abs(self.yaw_error()) > c.grip_yaw:
                    why = "yaw"
                elif c.grip_speed is not None and self.tcp_speed() > c.grip_speed:
                    self.stats["grip_moving"] += 1          # (round 2's stillness rule)
                else:
                    self.grip_closed, self.closed_steps = True, 0
                    self.stats["grip_closes"] += 1
                if c.grip_rule:
                    self._note_request(why)
        elif self.closed_steps >= ctl.config.grip_steps and a[4] < c.open_below:
            if self.rise() < c.regrip_rise:
                if self.held:
                    self.line.detach(self.part)
                    self._set_held(False)
                self.grip_closed = False
                self.lifted_held = False          # (set back on its seat: a regrip, no drop)
            else:
                self.stats["open_blocked"] += 1
        ctl.grip = GRIPPER_CLOSED if self.grip_closed else GRIPPER_OPEN
        if c.grip_still and self.grip_closed and not self.held:
            if self.closed_steps == 0:               # (the cycle's start: rest where the hand is)
                self.target = self.rest_target()
                self.target_yaw = float(self._rest_yaw)
            target, yaw = self.target.copy(), self.target_yaw
        else:
            target = self.target + self.G @ (c.max_step * a[:3])
            yaw = self.target_yaw + c.max_rot * a[3]
        if self.config.compliance.enabled:
            target, yaw = self.comply(target, yaw)
        tcp = self.data.site_xpos[self.arm.tcp_site]
        bounded = np.clip(target, tcp - c.max_lead, tcp + c.max_lead)
        self.stats["lead_clips"] += bool(np.any(bounded != target))
        rel = self.to_frame(bounded - self.origin)
        low = np.array([-c.box_xy, -c.box_xy, c.box_low])
        high = np.array([c.box_xy, c.box_xy, self.carry_height + c.box_high - self.origin[2]])
        boxed = np.clip(rel, low, high)
        self.stats["box_clips"] += bool(np.any(boxed != rel))
        turned = float(np.clip(yaw, *self.yaw_range))
        self.stats["yaw_clips"] += turned != yaw
        self.target, self.target_yaw = self.origin + self.G @ boxed, turned
        ctl.q_cmd = ctl._solve(self.target, top_down_quat(self.target_yaw), ctl.q_cmd)

    def _note_request(self, why: str | None) -> None:
        """The grip rule's record of a request to start a grasp cycle: refused for `why`, by the
        stillness rule (counted in grip_moving), or taken (its readings kept in `grips`)."""
        st = self.stats
        st["grip_requests"] += 1
        if why is not None:
            st[f"refused_{why}"] += 1
        if self.grip_closed:
            st["first_request_accepted"] += st["grip_requests"] == 1
            self.grips.append({"start": self._reading(self.grip_errors()), "hold": None,
                               "result": None})

    @staticmethod
    def _reading(e: dict) -> dict:
        return {"height_mm": round(e["height"] * 1000.0, 4), "pad_mm": round(e["pad"] * 1000.0, 4),
                "yaw_deg": round(float(np.degrees(e["yaw"])), 4)}

    def _grip(self) -> None:
        """After a control step: at the end of a grasp cycle (the fingers closed for the cell's
        grip_steps) the grasp assist engages, as the cell's, if both fingers press on the module
        (a verified grip); a miss reopens the fingers. With the grip rule's hold limits, a grip
        outside them is let go before the assist engages, and the fingers reopen."""
        if not self.grip_closed:
            return
        self.closed_steps += 1
        if self.closed_steps == self.ctl.config.grip_steps and not self.held:
            c = self.config.action
            if c.grip_rule:
                e = self.hold_errors()
                why = self.hold_refusal(e)
                self.grips[-1].update(hold=self._reading(e),
                                      result=None if why is None else f"rejected_{why}")
                if why is not None:
                    self.grip_closed = False
                    self.stats[f"hold_rejected_{why}"] += 1
                    self._reopening = c.reopen_steps
                    return
            held = self.line.attach(self.part)
            if c.grip_rule:
                self.grips[-1]["result"] = "held" if held else "missed"
            if held:
                self._note_grip()
                self._set_held(True)
                self.ever_held = True
                self.stats["grasps"] += 1
                self._weld_rel = np.asarray(self.model.eq_data[self._weld][3:6]).copy()
            else:
                self.grip_closed = False
                self.stats["missed"] += 1

    def finish(self) -> None:
        """The held module out and the hand at the carry height: the arm back into the carry
        posture facing the module (the wrist back at the carry yaw), the cell's own last move of
        the unload (ScriptedTending.unload), counted in the episode's time."""
        q = self.ctl.carry.copy()
        q[0] += self.angle
        with self.ctl.moving("unload"):
            self.ctl.move_joints(q, rate=1.0)
        self.finished = True

    # --- step ---------------------------------------------------------------------------------
    def step(self, action):
        r = self.config.reward
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        steps_before = self.steps
        self._step_peak = 0.0
        self.command(a)
        self.ctl.step()
        self._grip()
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            self._failure = "non_finite"
            info = {"is_success": False, "failure": "non_finite", "reward_terms": {},
                    "stats": dict(self.stats), "outcome": None}
            return (np.zeros(self.observation_space.shape, np.float32), -r.non_finite, True,
                    False, info)
        terminated, terms = self.judge(a)
        out = None
        handoff = None
        if not terminated and self.ready_to_finish():
            handoff = self.handoff_reading()    # (v4.4's plumbing: None while its terms are off)
            if (handoff is not None and handoff["z_high"]
                    and r.handoff_z_mode == "terminate"):
                self._failure = "z_high"        # (the hard bound: ends here, no finish move)
                terminated = True
                out = self.outcome()
                terms["failure"] = -r.failure
            else:
                self.finish()
                terms["time"] = -r.time * (self.steps - steps_before)
                terminated = True
                out = self.outcome()
                if out["success"]:
                    terms["success"] = r.success
                else:
                    terms["failure"] = -r.failure
            if r.centre or r.centre_x:          # (round 3, variant B: training only)
                terms["centre"] = -self.centre_cost()
            if handoff is not None:             # (v4.4 unload v2's terms: training only)
                terms.update(self.handoff_terms(handoff))
        truncated = not terminated and self.steps >= self.config.horizon
        if out is None and (terminated or truncated):
            out = self.outcome()
        info = {"is_success": bool(out is not None and out["success"]),
                "failure": None if out is None else out["failure"], "outcome": out,
                "held": self.held, "nest_force": self._step_peak, "stats": dict(self.stats),
                "reward_terms": terms}
        if handoff is not None:
            info["handoff"] = handoff
        if self.config.curriculum.enabled:      # (for the curriculum's callback: None = carry)
            info["start_height"] = self.start_height
        return self.observation(), float(sum(terms.values())), terminated, truncated, info

    def ready_to_finish(self) -> bool:
        s = self.config.success
        tcp_z = float(self.data.site_xpos[self.arm.tcp_site][2])
        return (self.held and self.out() and self.target[2] >= self.carry_height - 0.002
                and tcp_z >= self.carry_height - s.carry_margin)

    def _potentials(self) -> dict:
        d = self.data
        tcp = d.site_xpos[self.arm.tcp_site]
        out_rise = self.rim_height() + self.config.success.out_margin - self.seat_bottom
        return {"distance": float(min(np.linalg.norm(d.xpos[self.part.body] - tcp), 0.3)),
                "turn": float(min(abs(self.yaw_cmd - self.hand_yaw()), np.pi)),
                "rise": float(np.clip(self.rise(), 0.0, out_rise)),
                "height": float(min(tcp[2], self.carry_height))}

    def judge(self, a: np.ndarray) -> tuple[bool, dict]:
        """The control step just taken: its reward terms, and whether it ends the episode
        (damage, a jam, a knock, a drop)."""
        r, s = self.config.reward, self.config.success
        now, prev = self._potentials(), self._prev
        out = self.held and self.out()
        tilt_hand = self.tilt_in_hand() if self.held else 0.0
        arm = self.arm_force() if r.collision else 0.0
        st = self.stats
        st["peak_arm_force"] = max(st["peak_arm_force"], arm)
        st["peak_ext_force"] = max(st["peak_ext_force"], float(np.linalg.norm(self.ext()[0])))
        terms = {
            "approach": r.approach * (prev["distance"] - now["distance"]) if not self.held
            else 0.0,
            "turn": r.turn * (prev["turn"] - now["turn"]) if not self.held else 0.0,
            "grasp": 0.0,
            "extract": r.extract * (now["rise"] - prev["rise"]) if self.held else 0.0,
            "out": 0.0,
            "lift": r.lift * (now["height"] - prev["height"]) if out and self.ever_out else 0.0,
            "force": -r.force * max(0.0, self._step_peak - r.force_soft),
            "tilt": -r.tilt * max(0.0, tilt_hand - r.tilt_soft),
            "collision": -r.collision * max(0.0, arm - r.collision_soft),
            "time": -r.time,
            "action": -r.action * float(a[:4] @ a[:4]),
        }
        if self.held and not self._paid_grasp:
            self._paid_grasp = True
            terms["grasp"] = r.grasp
        if out and not self.ever_out:
            self.ever_out = True
            terms["out"] = r.out
        self._prev = now
        if self.held and self.rise() > self.config.action.regrip_rise:
            self.lifted_held = True
        if self._damaged:
            self._failure = "damage"
            terms["damage"] = -r.damage
            return True, terms
        if st["stretch"] > s.jam_stretch:
            self._failure = "jammed"
            terms["jammed"] = -r.jammed
            return True, terms
        if not self.held and self.lifted_held:
            self._failure = "dropped"
            terms["dropped"] = -r.dropped
            return True, terms
        if not self.held and (self.rise() > s.knock_rise or self.tilt() > s.knock_tilt):
            self._failure = "knocked"
            terms["knocked"] = -r.knocked
            return True, terms
        return False, terms

    def outcome(self) -> dict:
        """The unload judged now: success (U1), or why not (FAILURES), and its measures."""
        d, s = self.data, self.config.success
        st = self.stats
        finite = bool(np.all(np.isfinite(d.qpos)))
        held = bool(self.line.attached(self.part))
        out = finite and self.out()
        tilt = self.tilt_in_hand() if finite and held else None
        damaged = st["peak_force"] > s.force_limit
        jammed = st["stretch"] > s.jam_stretch
        cocked = tilt is not None and tilt > s.cocked
        success = (finite and held and out and self.finished and not damaged and not jammed
                   and not cocked)
        failure = None
        if not success:
            failure = ("non_finite" if not finite else "damage" if damaged
                       else "jammed" if jammed
                       else self._failure if self._failure in ("knocked", "dropped",
                                                               *TRAINING_FAILURES)
                       else "not_held" if not held else "not_out" if not out
                       else "not_lifted" if not self.finished else "cocked")
        rel = self.in_hand() if finite and held else None
        res = {"success": bool(success), "failure": failure, "held": held, "out": bool(out),
               "finished": bool(self.finished), "steps": self.steps,
               "time_s": round(float(d.time - self.t0), 3), "tester": self.tester,
               "tilt_deg": None if tilt is None else round(tilt, 3),
               "tilt_in_nest_deg": round(st["tilt_in_nest"], 3),
               "stretch_mm": round(st["stretch"] * 1000, 3),
               "offset_mm": (None if rel is None
                             else round(float(np.hypot(rel[0], rel[1])) * 1000, 4)),
               "height_mm": None if rel is None else round(float(rel[2]) * 1000, 4),
               **{k: (round(float(v), 3) if isinstance(v, float) else int(v))
                  for k, v in st.items() if k not in ("stretch", "tilt_in_nest")}}
        if held:
            res["grasp"] = self.grasp()
        # the cell's in-hand belief left by the last grip that held ([x, y, z] mm, the TCP frame
        # then; None if none held): round 3's amendment, read by the probes
        gb = getattr(self, "grip_belief", None)
        res["grip_belief_mm"] = None if gb is None else [round(float(v) * 1000, 4) for v in gb]
        if self.config.action.grip_rule:        # (every grasp cycle's readings, JSON-able)
            res["grips"] = [dict(g) for g in self.grips]
        return res


class CellUnloadWindowEnv(CellUnloadEnv):
    """The unload with the grip rule's errors as inputs (a DRAFT for the next version; schema
    cell-unload-window-v1-63d, task cell_unload_window): CellUnloadEnv's observation, unchanged,
    then the hand's height from the middle of the start window (grip_low, grip_high), its offset
    along the pads and its turn from the commanded grasp's, in mm, mm and degrees, each clipped
    at +-5. All three are already in the first 60 inputs, but there 1 mm of height is about 0.01 of
    the running input scale (v4.2's unloads: 90-100 mm), and the window is 1.2 mm high."""

    def __init__(self, config: CellUnloadConfig | None = None, scene: Line | None = None) -> None:
        super().__init__(config, scene)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM_WINDOW,),
                                            dtype=np.float32)

    def window_errors(self) -> np.ndarray:
        c, e = self.config.action, self.grip_errors()
        v = np.array([e["height"] - c.window_middle, e["pad"], e["yaw"]])
        return np.clip(v / WINDOW_UNITS, -WINDOW_CLIP, WINDOW_CLIP)

    def observation(self) -> np.ndarray:
        return np.append(super().observation(), self.window_errors()).astype(np.float32)


# --- the cell's unload as a policy of the env ------------------------------------------------
class ScriptedUnloadPolicy:
    """The cell's compliant, camera-aimed unload (ScriptedTending.unload with pull "compliant",
    aimed at the camera's estimate as TestCellController's realistic sensing aims it) as a
    policy of CellUnloadEnv: from the observation alone, through the env's own action layer,
    step by step:

    1. over the believed module at the carry height, the wrist turned to the commanded yaw (the
       cell's move_joints; here a straight move of the hand target);
    2. down to the believed centre (the cell's `vertical`: the measured hand corrected onto the
       target in the second half, then settled within 1 mm, the speed-matched one letting the
       hand arrive first);
    3. the fingers closed for grip_steps (the env engages the grasp assist as the cell does);
    4. the compliant pull (control/extraction.compliant_pull): `preload_steps` with the target at
       the rest target (the grasp's preload let go), then the rise at the pull's speed with the
       target at the rest target across the axis and its yaw at the rest yaw (the env's
       compliant layer, set to the pull's own rule, backs off the contact force and twist and
       holds the rise when caught), until the hand has risen the nest's depth plus the margin;
    5. up to the carry height (the cell's `vertical` up, no correction);
    the env then puts the arm back in the carry posture (the cell's last move).

    With the config's `fast_scripts` (or `fast`) the moves take the speed-matched profiles of the
    cell's fast unload (control/fast_scripts.profile, the share `unload`), within the env's own
    action limits (10 mm per step per axis, 0.08 rad per step), and the pull rises at its
    `pull_speed`. Without, phase 1's pace: cosine profiles at the cell's speeds (stretched by the
    speed limit). It keeps its phase between steps and starts over at an observation with no
    time elapsed.
    """

    def __init__(self, config: CellUnloadConfig | None = None,
                 cell: CellControllerConfig | None = None, dt: float = 0.05,
                 fast=None, pull: CompliantPullConfig | None = None) -> None:
        self.config = config or CellUnloadConfig()
        self.cell = cell or CellControllerConfig()
        self.dt = dt
        if fast is None and self.config.fast_scripts:
            from polypanda.control.fast_scripts import FastScripts
            fast = FastScripts()
        self.fast = fast if self.config.speed_limit is not None else None
        pull = pull or CompliantPullConfig()
        if self.fast is not None:
            pull = replace(pull, speed=self.fast.pull_speed)
        self.pull = pull
        self.reset()

    def reset(self) -> None:
        self.phase, self.k, self.plan = "approach", 0, {}

    def _fast_profile(self, hand: float, rate_cap: float, **move) -> list[float] | None:
        if self.fast is None:
            return None
        from polypanda.control.fast_scripts import profile
        return profile(self.config.speed_limit, self.fast, "unload", self.dt, hand=hand,
                       max_rate=rate_cap, **move)

    def _limited(self, n: int, distance: float, low: float) -> int:
        lim = self.config.speed_limit
        if lim is None:
            return n
        return max(n, cosine_steps(distance, lim.hand_speed_at(low), lim.hand_accel, self.dt))

    def _act(self, obs, pos, yaw: float, grip: float) -> np.ndarray:
        a = self.config.action
        out = np.zeros(5)
        out[:3] = (np.asarray(pos) - obs[OBS_SLICES["target"]]) / a.max_step
        out[3] = (yaw - float(obs[OBS_SLICES["target_yaw"]][0])) / a.max_rot
        out[4] = grip
        return np.clip(out, -1.0, 1.0)

    def _abs_z(self, p: dict, z_rel: float) -> float:
        """A height in the grasp frame as world z (the frame's origin is the believed module's
        centre, at the carry height's distance below the carry height)."""
        return self.cell.carry_height - p["carry"] + z_rel

    def __call__(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if obs[OBS_SLICES["time"]][0] == 0.0:
            self.reset()
        tcp, target = obs[OBS_SLICES["tcp"]], obs[OBS_SLICES["target"]]
        yaw_now = float(obs[OBS_SLICES["target_yaw"]][0])
        cell, a, p = self.cell, self.config.action, self.plan
        if self.phase == "approach":
            if not p:
                p.update(t0=target.copy(), y0=yaw_now, carry=float(target[2]))
                d = np.array([0.0, 0.0, p["carry"]]) - p["t0"]
                dist, axis = float(np.linalg.norm(d)), float(np.abs(d).max())
                cap = min(a.max_step / self.dt / max(axis, 1e-9),
                          a.max_rot / self.dt / max(abs(p["y0"]), 1e-9))
                fr = self._fast_profile(dist, cap, low=self._abs_z(p, p["carry"]),
                                        joints=abs(p["y0"]))
                if fr is not None:
                    p.update(fr=fr, n=len(fr))
                else:
                    n = max(5, int(abs(p["y0"]) / 1.0 / self.dt),
                            int(dist / cell.vertical_speed / self.dt))
                    p["n"] = self._limited(n, dist, self._abs_z(p, p["carry"]))
            self.k += 1
            s = (p["fr"][self.k - 1] if "fr" in p
                 else (1 - np.cos(np.pi * self.k / p["n"])) / 2)
            goal = np.array([0.0, 0.0, p["carry"]])
            act = self._act(obs, p["t0"] + (goal - p["t0"]) * s, p["y0"] * (1 - s), -1.0)
            if self.k >= p["n"]:
                self.phase, self.k = "descend", 0
                self.plan = {"carry": p["carry"]}
            return act
        if self.phase == "descend":
            if "n" not in p:
                z0 = float(tcp[2])
                n = max(5, int(abs(z0) / cell.vertical_speed / self.dt))
                n = self._limited(n, abs(z0), self._abs_z(p, 0.0))
                p.update(z0=z0, n=n, bias=np.zeros(3), settle=0)
                fr = self._fast_profile(abs(z0), a.max_step / self.dt / max(abs(z0), 1e-9),
                                        z0=self._abs_z(p, z0), z1=self._abs_z(p, 0.0))
                if fr is not None:
                    p.update(fr=fr, n=len(fr))
            if self.k < p["n"]:
                self.k += 1
                s = (p["fr"][self.k - 1] if "fr" in p
                     else (1 - np.cos(np.pi * self.k / p["n"])) / 2)
                aim = np.array([0.0, 0.0, p["z0"] * (1 - s)])
                p["bias"][:2] += cell.servo_gain * (aim - tcp)[:2] * (self.k > p["n"] // 2)
                p["last"] = tcp.copy()
                return self._act(obs, aim + p["bias"], 0.0, -1.0)
            error = -tcp
            if "fr" in p:      # (the fast settle: ScriptedCell._vertical_fast's)
                still = np.linalg.norm(tcp - p["last"]) / self.dt < ARRIVED
                p["last"] = tcp.copy()
                done = np.abs(error[:2]).max() < 0.001 and abs(error[2]) < 0.002 and still
                if p["settle"] < 20 + ARRIVE_STEPS and not done:
                    p["settle"] += 1
                    if still:
                        p["bias"] += cell.servo_gain * error
                    return self._act(obs, p["bias"], 0.0, -1.0)
            elif (p["settle"] < 20 and not (np.abs(error[:2]).max() < 0.001
                                            and abs(error[2]) < 0.002)):
                p["settle"] += 1
                p["bias"] += cell.servo_gain * error
                return self._act(obs, p["bias"], 0.0, -1.0)
            self.phase, self.k = "grip", 0
        if self.phase == "grip":
            self.k += 1
            if self.k >= cell.grip_steps:
                self.phase, self.k = "preload", 0
            return self._act(obs, target, 0.0, 1.0)
        rest = obs[OBS_SLICES["rest"]]
        rest_yaw = float(obs[OBS_SLICES["rest_yaw"]][0])
        if self.phase == "preload":
            if self.k == 0:
                p["z_grip"] = float(tcp[2])
            self.k += 1
            if self.k >= self.pull.preload_steps:
                self.phase, self.k = "pull", 0
            return self._act(obs, rest, rest_yaw, 1.0)
        if self.phase == "pull":
            if self.k == 0:
                p["z"] = float(rest[2])
            else:
                p["z"] = float(target[2])
            done = (float(tcp[2]) - p["z_grip"] >= NEST_DEPTH + self.pull.margin
                    or self.k >= self.pull.max_steps)
            if not done:
                self.k += 1
                z = p["z"] + self.pull.speed * self.dt
                return self._act(obs, np.array([rest[0], rest[1], z]), rest_yaw, 1.0)
            self.phase, self.k = "rise", 0
        if self.phase == "rise":
            if "rise_n" not in p:
                z0 = float(tcp[2])
                p.update(rise_xy=tcp[:2].copy(), rise_z0=z0, rise_yaw=yaw_now)
                d = p["carry"] - z0
                n = max(5, int(d / cell.vertical_speed / self.dt))
                p["rise_n"] = self._limited(n, d, self._abs_z(p, z0))
                fr = self._fast_profile(abs(d), a.max_step / self.dt / max(abs(d), 1e-9),
                                        z0=self._abs_z(p, z0), z1=self._abs_z(p, p["carry"]))
                if fr is not None:
                    p.update(rise_fr=fr, rise_n=len(fr))
            self.k += 1
            if self.k > p["rise_n"]:
                self.phase = "hold"
                return self._act(obs, target, p["rise_yaw"], 1.0)
            s = (p["rise_fr"][self.k - 1] if "rise_fr" in p
                 else (1 - np.cos(np.pi * self.k / p["rise_n"])) / 2)
            z = p["rise_z0"] + (p["carry"] - p["rise_z0"]) * s
            return self._act(obs, np.array([*p["rise_xy"], z]), p["rise_yaw"], 1.0)
        return self._act(obs, target, yaw_now, 1.0)          # (hold: the env ends the episode)
