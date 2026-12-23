"""CellPickEnv (v4.2): pick the keyed module off the infeed conveyor for its tester, so that the
next insertion succeeds (docs/v4_2_plan.md section 4.2; docs/v4_2_pick_env.md has the design).

**Scene.** InsertionEnv's bare test cell (the robot on its rail, the infeed conveyor at rail stop
0, the three planned testers, one keyed module with the cell's stiff contacts), the grasp assist
engaging with `grasp_torquescale` (5: the user's decision 5 for v4.2). A **live** env
(`CellPickEnv(config, scene=cell)`) runs on the test cell's own scene instead
(control/cell_actors.PolicyPick), as InsertionEnv does for the learned insertion.

**An episode** (`draw_episode`, replayed exactly with reset option `episode`): InsertionEnv's
episode (the tester the module is for, where it stands and its nest, its camera error, and the
module's placement on the belt: +-3 mm across, +-5 deg, the test cell's run_shift), drawn by the
same code in the same order, so the downstream insertion (evaluation/cell_pick.py) replays it
with the grasp this pick left; then the pick's own draws: the camera's error on the module on the
belt (`seen_err`: sigma 0.8 mm per axis clipped at 3 mm, sigma 0.5 deg clipped at 2 deg:
control/sensing.CameraModel), whether the module is unreadable (`unreadable`: picked for no
tester, any face; drawn only when `variation.unreadable` > 0) and how many quarter turns it sits
on the belt (`rib_turn`; drawn only when `variation.rib_turns` has more than one).

**The start** (`setup`, then `_begin`; the same start code as `begin_live`): the robot at the
infeed's rail stop in the carry posture facing it, the hand open; the module laid on the belt
`belt_approach` upstream of the pick point with the episode's placement and brought in by the
conveyor's own indexing (the belt's last approach and its stop: over the belt's earlier travel the
module rides rigidly, measured); the tester measured by the camera (the episode's error), which
the keyed grasp's rule reads; the module seen by the camera. The **commanded grasp** is the
cell's: ScriptedTending.keyed_grasp (the closing yaw that puts the rib where the tester's slot
can be reached, and the way round within the wrist's range) for a keyed module, the cell's plain
pick's yaw (ScriptedCell.pick) for an unreadable one. The policy is told it: the grasp cannot
see the rib. **Training only** (CellPickTrainingConfig, dropped by `for_evaluation`): a share of
the drawn episodes may start with the open hand hovering over the believed module (the hover
start), and the camera's error on the module may be widened.

**Observation** (OBS_LAYOUT, schema cell-pick-v1-47d), in the **commanded grasp frame** (origin
the camera's estimate of the module's centre, x and y the commanded hand's axes: y the fingers'
closing direction):
- the arm: joints q, velocities dq, commanded targets q_cmd;
- the hand: TCP position and rotation (6-D), the hand target and its yaw (relative to the
  commanded yaw), and the turn still to make (the commanded yaw minus the hand's, unwrapped:
  which way round matters for the wrist's range);
- the commanded key direction: the believed rib's direction from the commanded closing
  direction (sin, cos), and whether the module is keyed (picked for a tester);
- the gripper: the fingers' gap (its width sensor), whether it is commanded closed, whether
  the grasp is held (the grasp assist engaged on a verified grip), the finger motor's force;
- the wrist force-torque: the summed external force on the robot (and on the module once held;
  the Panda's joint-torque estimate) and its torque about the vertical through the TCP, with
  sensor noise;
- the elapsed share of the time budget.
Not observed: the module's true pose, the camera's error.

**Action** (5-D, ACTION_SCHEMA "cell-pick-v1-5d"): the insertion's hand motion in the commanded
grasp frame, dx, dy, dz (up to `max_step`, 10 mm per step) and a wrist turn dyaw (up to
`max_rot`, 0.08 rad: the cell's pick turns the wrist at up to 1.57 rad/s), integrated into a
persistent hand target (within `max_lead` of the measured hand, inside a box over the pick point,
the yaw within joint 7's range), solved by the cell's IK; and **grip**, a gripper's grasp
command under the cell's interlocks: above 0 it starts a grasp cycle (the fingers close for the
cell's grip_steps, 0.6 s, then the grasp assist engages as in the cell if both fingers press on
the module, Workcell.attach; a miss reopens them), taken only with the hand around the module's
height; after it, below -0.5 it opens them (a regrip) while the module still rests on the belt,
and is ignored once the module is lifted. Through the compliant layer (`compliance`, the
insertion's, on the external force: the target may not lead the hand into a contact by more than
`lead`) and the shared speed limits
(control/speed_limit.py: the env's controller runs the cell's SpeedGovernor; live, the cell's).
Once the held module is lifted to the carry height, the cell's own move puts the arm back in the
carry posture (the wrist back at the carry yaw: ScriptedTending.pick_for's last move), counted in
the episode's time; then the episode is judged.

**Success:** held, the right way round (the rib within 45 deg of where the command puts it in the
hand; any way for an unreadable module), upright in the hand (within `tilt` deg of the hand's
axis), in the carry posture at the infeed, within the time budget (`horizon`, 20 s). Failures:
`knocked` (the module tipped or pushed off the pick point before it was held), `dropped`
(let go once lifted), `wrong_way` (lifted held the wrong way round), `tilted`, `not_held` and
`not_lifted` (the time ran out), `non_finite`. **Measured** (outcome): the module's offset in the
hand (the cell's `offset_in_hand`, and along and across the pads), its tilt, the grasp (the
weld: the module's pose in the hand, as InsertionEnv's episodes take it), time, the peak external
force, how far the module was pushed on the belt before the grasp.

**Reward** (CellPickRewardConfig; terms in info["reward_terms"]), judged downstream: the success
bonus less a cost per mm of the module's final offset in the hand (what the insertion needs;
optionally, `centre_height`, also per mm of its height in the hand off `centre_height_ref`, or
outside `centre_height_band`),
potential terms toward the grasp (the hand to the module, the wrist to the commanded yaw) and the
lift, a bonus for the first grasp the right way round, penalties for a knock, a drop or a wrong
grasp lifted, for pressing above `force_soft`, per step (time) and per action.

`ScriptedPickPolicy` is the cell's keyed, camera-aimed pick (ScriptedTending.pick_for) as a
policy of this env: its moves, profiles and closed loop through the env's own action layer
(the fair baseline in the env, and the equivalence test's actor, `standin_policy`).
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
from polypanda.control.ik import closing_yaw, grasp_closing_yaw, top_down_quat
from polypanda.control.scripted_cell import ARRIVE_STEPS, ARRIVED, CellControllerConfig
from polypanda.control.sensing import CameraModel
from polypanda.control.speed_limit import PROPOSED, SpeedGovernor, SpeedLimitConfig, cosine_steps
from polypanda.environments.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from polypanda.environments.insertion import (
    InsertionConfig,
    InsertionEnv,
    InsertionVariationConfig,
    _order,
    _rz,
    _wrap,
)
from polypanda.simulation.line import Line
from polypanda.simulation.machine import rib_geom
from polypanda.simulation.scenes import CubeIndices, cube_yaw
from polypanda.simulation.workcell import _yaw_quat, belt_direction, station_xy

OBS_LAYOUT = (
    ("q", 7), ("dq", 7), ("q_cmd", 7),
    ("tcp", 3), ("tcp_rot6", 6), ("target", 3), ("target_yaw", 1), ("turn", 1),
    ("key", 2), ("keyed", 1),
    ("finger_gap", 1), ("grip", 1), ("held", 1), ("grip_force", 1),
    ("force", 3), ("torque", 1), ("time", 1),
)
OBS_DIM = sum(n for _, n in OBS_LAYOUT)
OBS_SCHEMA = f"cell-pick-v1-{OBS_DIM}d"
OBS_SLICES = {
    name: slice(start, start + n)
    for (name, n), start in zip(
        OBS_LAYOUT, np.cumsum([0] + [n for _, n in OBS_LAYOUT[:-1]]), strict=True)
}
ACTION_SCHEMA = "cell-pick-v1-5d"     # dx, dy, dz, dyaw in the commanded grasp frame; grip
FAILURES = ("knocked", "dropped", "wrong_way", "tilted", "not_held", "not_lifted", "non_finite")
# the episode's keys InsertionEnv replays (evaluation/cell_pick.py: the downstream insertion)
INSERTION_KEYS = ("tester", "kind", "clearance", "chamfer", "offset", "turn", "camera_xy",
                  "camera_yaw", "pick")


# --- configuration ------------------------------------------------------------------------------
@dataclass(frozen=True)
class CellPickVariationConfig:
    # the insertion's episode (tester, its place and nest, its camera error, the belt's
    # placement: +-3 mm across, +-5 deg), drawn by InsertionEnv.draw_episode
    insertion: InsertionVariationConfig = field(default_factory=InsertionVariationConfig)
    # the camera's error on the module on the belt (control/sensing.CameraModel's defaults)
    camera_xy: float = 0.0008       # m, sigma per horizontal axis
    camera_xy_clip: float = 0.003   # m, radially
    camera_yaw: float = 0.5         # deg, sigma
    camera_yaw_clip: float = 2.0    # deg
    # the share of modules picked for no tester (unreadable: any face); 0: no draw
    unreadable: float = 0.0
    # quarter turns of the module on the belt, drawn uniformly: (0,) is the cell's feeder (the
    # rib leading); more widen the key directions met (no draw with one)
    rib_turns: tuple[int, ...] = (0,)
    # m upstream of the pick point where the module is laid on the belt; the conveyor brings it
    # in and stops it (>= 5 cm: the belt's whole slow-down, belt_speed / belt_accel_gain)
    belt_approach: float = 0.08

    def camera(self) -> CameraModel:
        return CameraModel(self.camera_xy, self.camera_xy_clip, self.camera_yaw,
                           self.camera_yaw_clip)


@dataclass(frozen=True)
class CellPickActionConfig:
    max_step: float = 0.01          # m per step per axis (the insertion's)
    max_rot: float = 0.08           # rad per step (the cell's pick peaks at 1.57 rad/s = 0.079)
    max_lead: float = 0.03          # m: the target within this of the measured hand, per axis
    box_xy: float = 0.05            # m: the target within this of the believed module (x and y)
    # m: the target's lowest, relative to the believed centre: the palm (37 mm over the TCP)
    # then stays 2 mm over the module's top (30 mm over its centre); at -15 mm a plunging
    # hand hit the top with 134 N
    box_low: float = -0.005
    box_high: float = 0.03          # m: the target's highest above the carry height
    wrist_margin: float = 0.05      # rad kept clear of joint 7's limits (ScriptedTending's)
    # the grip, as a gripper's grasp command and the cell's interlocks (as the insertion's
    # release interlock): a grip action above `grip_above` starts a grasp cycle (the fingers
    # close for the cell's grip_steps, then the grasp assist engages on a verified grip, or, a
    # miss, the fingers reopen), taken only with the TCP within (grip_low, grip_high) m of the
    # believed module's centre height (elsewhere it is ignored, counted "grip_blocked"); after
    # the cycle a grip action below `open_below` opens the fingers (a regrip) while the module
    # still rests on the belt, and is ignored once it is lifted ("open_blocked")
    grip_above: float = 0.0
    open_below: float = -0.5
    grip_low: float = -0.005
    grip_high: float = 0.02


@dataclass(frozen=True)
class CellPickComplianceConfig:
    """The insertion's compliant layer (InsertionComplianceConfig, its whole-force form with
    sense "robot"): above `contact_force` of external force the hand target may lead the rest
    target into the contact by at most `lead`, and above `force` it backs off along the force
    by gain x (F - force), at most `max_backoff` per step."""
    enabled: bool = True
    contact_force: float = 2.0      # N
    force: float = 10.0             # N
    gain: float = 0.00005           # m per N per step
    max_backoff: float = 0.001      # m per step
    lead: float = 0.001             # m


@dataclass(frozen=True)
class CellPickSensingConfig:
    force_noise: float = 0.1        # N per axis per step (the wrist force-torque sensor)
    torque_noise: float = 0.002     # N m per step


@dataclass(frozen=True)
class CellPickSuccessConfig:
    right_way: float = 45.0         # deg: the rib within this of where the command puts it
    tilt: float = 5.0               # deg: the module's axis from the hand's
    carry_margin: float = 0.01      # m: the hand within this of the carry height to finish
    lifted: float = 0.01            # m above the belt: the module is lifted (judged held)
    knock_tilt: float = 20.0        # deg: a module tipped this far (not held) is knocked over
    off_belt: float = 0.04          # m from the pick point: pushed off (not held)


@dataclass(frozen=True)
class CellPickRewardConfig:
    approach: float = 10.0          # per m the hand nears the module's centre (not held)
    turn: float = 1.0               # per rad the hand nears the commanded yaw (not held)
    grasp: float = 2.0              # once, the first grasp held the right way round
    lift: float = 10.0              # per m the held module rises (to the carry height)
    success: float = 10.0           # once, at success
    centre: float = 1.5             # per mm of the module's offset in the hand, at success
    centre_cap: float = 4.0         # mm
    # per mm of the module's height in the hand (outcome height_mm) off centre_height_ref, at
    # success (pick round 2's pilot 2, docs/v4_2_pick_r2.md; 0: off, as v1 and round 1)
    centre_height: float = 0.0
    centre_height_ref: float = 0.0  # mm
    centre_height_cap: float = 5.0  # mm
    # (low, high) mm: if set, the height costs only outside this band, per mm beyond its nearer
    # edge, and centre_height_ref is unused (pick round 3, docs/v4_2_pick_r3.md)
    centre_height_band: tuple[float, float] | None = None
    knocked: float = 5.0            # once (ends)
    dropped: float = 5.0            # once (ends)
    wrong_way: float = 5.0          # once (ends)
    force: float = 0.05             # per N of external force above force_soft, per step
    force_soft: float = 20.0        # N
    time: float = 0.01              # per step
    action: float = 0.001           # x |hand action|^2
    non_finite: float = 10.0


@dataclass(frozen=True)
class CellPickTrainingConfig:
    """Training-only options (pick round 1, decision 7; docs/v4_2_pick_r1.md), all off by
    default and dropped by `for_evaluation` (validation and evaluation run the task as evaluated).

    - **The hover start** (GraspV4Env's preclose start): a share `hover_share` of the drawn
      episodes starts with the open hand hovering over the believed module: the TCP
      `hover_height` m above the believed centre (uniform; the module's top is 30 mm above it),
      up to `hover_xy` m off it along each axis of the commanded grasp frame, the hand's yaw up to
      `hover_yaw` deg off the commanded yaw (within the wrist's range), the arm put there at rest
      by the cell's IK. The module, the belt, the camera and the clock are the ordinary start's.
      If the IK misses (or puts the hand elsewhere), the episode starts as usual. Episodes given
      explicitly (reset option `episode`) always start as usual.
    - **The camera widened** (`camera`: sigma xy m, its clip m, sigma yaw deg, its clip deg; None:
      the variation's): the camera's error on the module for the drawn training episodes."""
    hover_share: float = 0.0
    hover_height: tuple[float, float] = (0.04, 0.08)
    hover_xy: float = 0.01
    hover_yaw: float = 25.0
    camera: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class CellPickConfig:
    variation: CellPickVariationConfig = field(default_factory=CellPickVariationConfig)
    action: CellPickActionConfig = field(default_factory=CellPickActionConfig)
    compliance: CellPickComplianceConfig = field(default_factory=CellPickComplianceConfig)
    sensing: CellPickSensingConfig = field(default_factory=CellPickSensingConfig)
    success: CellPickSuccessConfig = field(default_factory=CellPickSuccessConfig)
    reward: CellPickRewardConfig = field(default_factory=CellPickRewardConfig)
    horizon: int = 400              # policy steps (20 s at 20 Hz; the cell's pick takes ~9.5 s)
    settle_steps: int = 4           # control steps held after the belt stops, before the start
    # the grasp assist's rotational weight in the env's own scene (decision 5: 5 for v4.2); a
    # live env keeps its scene's (the cell's)
    grasp_torquescale: float = 5.0
    # the shared speed limits the env's controller runs under in its own scene (the proposed
    # v4.2 limits; None: none); a live env runs under the cell's governor
    speed_limit: SpeedLimitConfig | None = field(
        default_factory=lambda: SpeedLimitConfig(**PROPOSED))
    # v4.2: the speed-matched scripts (control/fast_scripts.py): the env's scripted pick
    # (ScriptedPickPolicy) and its finish move as the cell runs them with
    # TestCellController(fast_scripts=True); off by default
    fast_scripts: bool = False
    # training-only options (round 1: the hover start, the widened camera); off by default
    training: CellPickTrainingConfig = field(default_factory=CellPickTrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> CellPickConfig:
        return load_yaml(cls, path)

    def for_evaluation(self) -> CellPickConfig:
        """The task as evaluated: no training-only options (every episode from the ordinary
        start, the cell's camera); everything else kept."""
        return replace(self, training=CellPickTrainingConfig())


# --- the environment ----------------------------------------------------------------------------
class CellPickEnv(InsertionEnv):
    """See the module's docstring. Built on InsertionEnv for its scene, controller, tester
    layout and camera belief, and its force and rest-target measurements; everything about the
    episode (start, observation, action, judgement) is the pick's own."""
    metadata = {"render_modes": []}
    ACTION_SCHEMA = ACTION_SCHEMA

    def __init__(self, config: CellPickConfig | None = None, scene: Line | None = None) -> None:
        cfg = config or CellPickConfig()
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
        self.camera = (cfg.variation.camera() if cfg.training.camera is None
                       else CameraModel(*cfg.training.camera))
        self.hover = False
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        lcfg = self.line.config
        self.travel = belt_direction(lcfg)
        self.pick_xy = station_xy(lcfg.infeed_angle, lcfg.radius)
        self._gripper = self.arm.gripper_actuator
        self.held = False
        self.standin_policy = ScriptedPickPolicy(cfg)

    # --- the module ---------------------------------------------------------------------------
    def use_part(self, part: CubeIndices) -> None:
        """The module picked: InsertionEnv's, with the robot (for the external force) the arm
        alone until the module is held, and the module's own grasp-assist weld."""
        super().use_part(part)
        self._robot[part.body] = False
        self._assist = self.model.equality(f"assist{self.line.cubes.index(part)}").id
        self._belt_z = float(part.half_size[2] + self.line.config.belt_lift)

    def _set_held(self, held: bool) -> None:
        self.held = bool(held)
        self._robot[self.part.body] = self.held
        self._ext = None                       # (what counts as external changed)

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
        order), then the camera's error on the module on the belt and the pick's options."""
        v = self.config.variation
        ep = InsertionEnv.draw_episode(SimpleNamespace(config=self.ins_config, pool=None), rng,
                                       tester)
        e, yaw = self.camera.draw(rng)
        ep["seen_err"] = {"xy": [float(e[0]), float(e[1])], "yaw": float(yaw)}
        ep["unreadable"] = bool(v.unreadable > 0 and rng.uniform() < v.unreadable)
        ep["rib_turn"] = (int(v.rib_turns[int(rng.integers(len(v.rib_turns)))])
                          if len(v.rib_turns) > 1 else int(v.rib_turns[0]))
        return ep

    def belt_estimate(self, ep: dict) -> tuple[np.ndarray, float]:
        """The camera's estimate of the module on the belt now, with the episode's error (the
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
        self.setup(ep)
        self.episode = ep
        tester = None if ep.get("unreadable") else ep["tester"]
        self._begin_pick(tester, self.belt_estimate(ep))
        t = self.config.training
        self.hover = bool(how == "draw" and t.hover_share > 0
                          and self.np_random.uniform() < t.hover_share
                          and self._hover_start(tester))
        return self.observation(), {"episode": ep, "start": how, "tester": tester,
                                    "hover": self.hover}

    def _hover_start(self, tester: str | None) -> bool:
        """The hover start (CellPickTrainingConfig): the arm put at rest with the open hand over
        the believed module, then the pick's start again from there (the clock, the counters,
        the potentials). Returns False, the state untouched, if the IK misses."""
        t, ctl, d = self.config.training, self.ctl, self.data
        rng = self.np_random
        off = np.array([rng.uniform(-t.hover_xy, t.hover_xy),
                        rng.uniform(-t.hover_xy, t.hover_xy), rng.uniform(*t.hover_height)])
        pos = self.origin + self.G @ off
        yaw = float(np.clip(self.yaw_cmd + np.radians(rng.uniform(-t.hover_yaw, t.hover_yaw)),
                            *self.yaw_range))
        q_was = ctl.q_cmd.copy()
        q = ctl._solve(pos, top_down_quat(yaw), ctl.q_cmd)
        ctl.q_cmd = q
        got, R = self._commanded_tcp()
        if np.linalg.norm(got - pos) > 0.002 or abs(_wrap(closing_yaw(R) - yaw)) > 0.02:
            ctl.q_cmd = q_was
            return False
        self._detach_hooks()
        d.qpos[self.arm.arm_qpos] = q
        d.qvel[self.arm.arm_qvel] = 0.0
        d.ctrl[self.arm.arm_actuators] = q
        mujoco.mj_forward(self.model, d)
        if ctl.governor is not None:
            ctl.governor.reset(q)
        ctl.step(self.config.settle_steps)
        self._begin_pick(tester, self.seen)
        # the hand's yaw is the one solved for (the start's rule counts it from the carry
        # posture's wrist), the potentials from it
        self.target_yaw = yaw
        self._prev = self._potentials()
        return True

    def setup(self, ep: dict) -> None:
        """The scene of episode `ep` before the pick's start: the testers laid out (the
        episode's own moved, turned and with its nest), the robot at the infeed's rail stop in
        the carry posture facing it, the hand open, the module laid on the belt `belt_approach`
        upstream with the episode's placement and brought to the pick point by the conveyor's
        own indexing, settled; the tester measured by the camera (ctl.beliefs). The cell's
        controller arrives at the same state by its own moves (TestCellController.fetch)."""
        if self.live:
            raise ValueError("a live env's scene is the test cell's: it sets up no episode")
        m, d, line, ctl = self.model, self.data, self.line, self.ctl
        self._detach_hooks()
        mujoco.mj_resetData(m, d)          # (no state from the last episode, the solver's too)
        line.reset_line(_order())
        self.tester = ep["tester"]
        self._layout(ep)
        lcfg = line.config
        d.qpos[line.rail.joint_qpos] = 0.0
        d.ctrl[line.rail.actuator] = 0.0
        q = ctl.carry.copy()
        q[0] += np.radians(lcfg.infeed_angle)
        d.qpos[self.arm.arm_qpos] = q
        p = self.use_part_of_scene()
        normal = np.array([-self.travel[1], self.travel[0]])
        heading = float(np.arctan2(self.travel[1], self.travel[0]))
        start = (self.pick_xy - self.config.variation.belt_approach * self.travel
                 + ep["pick"]["lateral"] * normal)
        yaw = heading + ep["pick"]["yaw"] + ep.get("rib_turn", 0) * np.pi / 2
        d.qpos[p.qpos:p.qpos + 7] = [*start, p.half_size[2] + lcfg.belt_lift, *_yaw_quat(yaw)]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        for mach in line.machines.values():
            mach.reset()
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_OPEN
        d.ctrl[self.arm.arm_actuators] = q
        d.ctrl[self._gripper] = GRIPPER_OPEN
        ctl.ik_failures = 0
        ctl.beliefs[ep["tester"]] = self.camera_belief(ep)
        if ctl.governor is not None:
            ctl.governor.reset(q)
        line.conveyor.index()
        for _ in range(int(10.0 / ctl.dt)):
            if line.conveyor.ready:
                break
            ctl.step()
        if not line.conveyor.ready:
            raise RuntimeError("the conveyor did not bring the module")
        ctl.step(self.config.settle_steps)

    def use_part_of_scene(self) -> CubeIndices:
        """The env's own scene's module (its only one)."""
        self.use_part(self.line.cubes[0])
        self._set_held(False)
        return self.part

    def begin_live(self, part: CubeIndices, tester: str | None, q_cmd, grip: float,
                   seen: tuple | None = None, belief=None, seed: int | None = None) -> np.ndarray:
        """A live env's pick (in the test cell) from the scene as it is: the module `part` at
        the conveyor's pick point, the robot at the infeed's stop in the carry posture facing
        it, the hand open; `tester` the tester it is for (None: unreadable), `belief` the cell's
        belief of that tester (the keyed grasp's rule; None: the env's controller's), `seen` the
        cell's camera estimate of the module (centre, rib's yaw; None: the env's own camera,
        drawn from its sensors' stream). The arm commanded `q_cmd`, the gripper `grip`; the
        sensors' noise seeded by `seed`. Then the same start as `reset`'s (`_begin_pick`)."""
        if not self.live:
            raise ValueError("begin_live is for a live env (CellPickEnv(scene=...))")
        gym.Env.reset(self, seed=seed)
        self._detach_hooks()
        self.use_part(part)
        self._set_held(self.line.attached(part))
        self.episode = None
        ctl = self.ctl
        ctl.q_cmd, ctl.grip = np.array(q_cmd, dtype=float).copy(), float(grip)
        ctl.ik_failures = 0
        # the cell's limits for the env's own scripted moves (the finish), as its governor's
        ctl.speed_limit = None if ctl.governor is None else ctl.governor.limit
        if seen is None:
            seen = self.camera.see(self.data, part, self.np_random)
        if tester is not None and belief is not None:
            ctl.beliefs[tester] = belief
        self._begin_pick(tester, seen)
        return self.observation()

    def end_live(self) -> None:
        self._detach_hooks()

    # --- the start ----------------------------------------------------------------------------
    def commanded_grasp(self, tester: str | None, seen: tuple) -> tuple[float, bool]:
        """The cell's grasp for the module seen at `seen` (centre, rib's yaw): the keyed grasp's
        closing yaw for `tester` (ScriptedTending.keyed_grasp, the way round included), or the
        plain pick's (ScriptedCell.pick: the face pair nearest the carry yaw). Returns (the
        closing yaw, whether it is keyed)."""
        ctl, part = self.ctl, self.part
        c, rib = np.asarray(seen[0], dtype=float), float(seen[1])
        if tester is not None:
            b = ctl.beliefs[tester]
            if b.config.keyed and rib_geom(self.model, part) >= 0:
                g = ctl.keyed_grasp(part, tester, (c, rib))
                if g is not None:
                    return float(g[0]), True
        return grasp_closing_yaw(rib, ctl.carry_yaw(ctl.angle_of(c))), False

    def _commanded_tcp(self) -> tuple[np.ndarray, np.ndarray]:
        pos, R = self.ctl.ik.forward(self.ctl.q_cmd)
        base = self.ctl.base_xy()
        return np.array([pos[0] + base[0], pos[1] + base[1], pos[2]]), R

    def _begin_pick(self, tester: str | None, seen: tuple) -> None:
        """The pick's start, shared by the env's episodes and the cell's picks (`begin_live`):
        the commanded grasp, the grasp frame, the hand target where the arm is commanded, the
        wrist's range, the clock, the counters and the watches."""
        ctl, d = self.ctl, self.data
        self.for_tester = tester
        self.seen = (np.asarray(seen[0], dtype=float).copy(), float(seen[1]))
        self.yaw_cmd, self.keyed = self.commanded_grasp(tester, self.seen)
        self.key_rel = _wrap(self.seen[1] - self.yaw_cmd)
        self.origin = self.seen[0].copy()
        self.G = _rz(self.yaw_cmd)
        self.angle = ctl.angle_of(self.origin)
        self.target, _ = self._commanded_tcp()
        # the hand's yaw as joint 7 has it (turning the hand by +t moves joint 7 by -t), so the
        # commanded way round (keyed_grasp's, within the wrist's range) is the one counted
        carry_yaw = ctl.carry_yaw(ctl.base_angle)
        self.target_yaw = carry_yaw + float(ctl.carry[6] - ctl.q_cmd[6])
        a = self.config.action
        lo, hi = ctl.ik.q_low[6] + a.wrist_margin, ctl.ik.q_high[6] - a.wrist_margin
        q7 = float(ctl.carry[6])
        self.yaw_range = (carry_yaw + q7 - hi, carry_yaw + q7 - lo)
        self.carry_height = ctl.config.carry_height
        self._set_held(self.line.attached(self.part))
        self.grip_closed = ctl.grip == GRIPPER_CLOSED
        self.closed_steps = 0
        # the TCP's pose the cell's in-hand belief is seen from at the grip
        # (TestCellController._on_attach), taken in the last grasp cycle: _note_grip_pose
        self.grip_tcp_pose: tuple | None = None
        self.ever_held_right = False
        self.lifted_held = False
        self.finished = False
        self._failure: str | None = None
        self.start_xy = d.xpos[self.part.body][:2].copy()
        self.grasp_xy: np.ndarray | None = None
        self.t0 = float(d.time)
        self.steps = 0
        self.stats = {"peak_force": 0.0, "grip_closes": 0, "grasps": 0, "missed": 0,
                      "grip_blocked": 0, "open_blocked": 0, "comply_steps": 0,
                      "lead_clips": 0, "box_clips": 0, "yaw_clips": 0}
        self._ext = None
        self._last_force = float(np.linalg.norm(self.ext()[0]))
        self._attach_hooks()
        self._prev = self._potentials()

    def _note_grip_pose(self) -> None:
        """After each control step of a grasp cycle: `grip_tcp_pose`, the hand's pose from which
        the module still sat where the camera saw it (2026-12-22). The policy acts on every step
        of the cycle, and a learned pick is still coming down when it closes the fingers and
        carries the module on before the grasp assist engages, so the TCP at the grip is off by
        that travel. Two facts give the pose. **Sideways** the module goes with the hand from the
        first step at which both fingers press on it (the cell's own grip check): the pose is
        taken then. **Down** the module stands on the belt, so the fingers slide along it until
        the hand rises: the pose's height is the lowest since. Read from the robot's kinematics
        and its grip check; nothing in the simulation changes."""
        if self.held:
            return
        if self.grip_tcp_pose is None:
            if self.line.grasp_verified(self.part):
                self.grip_tcp_pose = self.tcp_pose()
            return
        at = self.grip_tcp_pose[0]
        at[2] = min(at[2], float(self.data.site_xpos[self.arm.tcp_site][2]))

    def tcp_pose(self) -> tuple:
        """The TCP's (position, rotation matrix) now: the robot's own kinematics."""
        d = self.data
        return (d.site_xpos[self.arm.tcp_site].copy(),
                d.site_xmat[self.arm.tcp_site].reshape(3, 3).copy())

    def _attach_hooks(self) -> None:
        self.ctl.control_hook = self._after_control_step
        self.ctl.pre_hook = self._before_control_step

    def ext(self) -> tuple[np.ndarray, float]:
        """The external force on the robot (and the held module) and its torque about the
        vertical through the TCP (InsertionEnv.external_force), measured once per state."""
        if self._ext is None:
            self._ext = self.external_force()
        return self._ext

    def _after_control_step(self) -> None:
        self.steps += 1
        self._ext = None
        f = float(np.linalg.norm(self.ext()[0]))
        self._last_force = f
        if f > self.stats["peak_force"]:
            self.stats["peak_force"] = f
        if self.recorder is not None:
            self.recorder.after_step(self)

    # --- measurements -------------------------------------------------------------------------
    def to_frame(self, v: np.ndarray) -> np.ndarray:
        return self.G.T @ v

    def in_hand(self) -> np.ndarray:
        """The module's centre in the TCP frame (m): x along the pads, y across (the closing
        axis), z along the hand's axis."""
        d = self.data
        R = d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        return R.T @ (d.xpos[self.part.body] - d.site_xpos[self.arm.tcp_site])

    def tilt_in_hand(self) -> float:
        d = self.data
        up = d.xmat[self.part.body].reshape(3, 3)[:, 2]
        down = -d.site_xmat[self.arm.tcp_site].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arccos(np.clip(abs(up @ down), -1.0, 1.0))))

    def rib_error(self) -> float:
        """The rib's direction in the hand against the commanded one (deg)."""
        R = self.data.site_xmat[self.arm.tcp_site].reshape(3, 3)
        rel = _wrap(cube_yaw(self.data, self.part) - closing_yaw(R))
        return float(np.degrees(_wrap(rel - self.key_rel)))

    def right_way(self) -> bool:
        return (not self.keyed) or abs(self.rib_error()) <= self.config.success.right_way

    def lifted(self) -> float:
        """The module's height above where it rests on the belt (m)."""
        return float(self.data.xpos[self.part.body][2] - self._belt_z)

    def knocked(self) -> bool:
        s = self.config.success
        d, p = self.data, self.part
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[p.body].reshape(3, 3)[2, 2], -1, 1))))
        off = float(np.linalg.norm(d.xpos[p.body][:2] - self.pick_xy))
        return tilt > s.knock_tilt or off > s.off_belt or self.lifted() < -0.01

    def grasp(self) -> dict:
        """The grasp assist's weld (the module's pose in the hand frame) and the fingers, as
        InsertionEnv's episodes take a grasp."""
        eq = self.model.eq_data[self._assist]
        return {"rel_pos": [float(x) for x in eq[3:6]], "rel_quat": [float(x) for x in eq[6:10]],
                "fingers": [float(self.data.qpos[a]) for a in self._finger_qpos]}

    def hand_yaw(self) -> float:
        meas = closing_yaw(self.data.site_xmat[self.arm.tcp_site].reshape(3, 3))
        return self.target_yaw + _wrap(meas - self.target_yaw)

    # --- observation --------------------------------------------------------------------------
    def observation(self) -> np.ndarray:
        d, n, ctl = self.data, self.config.sensing, self.ctl
        tcp = d.site_xpos[self.arm.tcp_site]
        R = self.G.T @ d.site_xmat[self.arm.tcp_site].reshape(3, 3)
        F, tz = self.ext()
        rng = self.np_random
        force = self.to_frame(F) + rng.normal(0.0, n.force_noise, 3)
        torque = tz + float(rng.normal(0.0, n.torque_noise))
        key = ([np.sin(self.key_rel), np.cos(self.key_rel)] if self.keyed else [0.0, 0.0])
        return np.concatenate([
            d.qpos[self.arm.arm_qpos], d.qvel[self.arm.arm_qvel], ctl.q_cmd,
            self.to_frame(tcp - self.origin), R[:, :2].T.flatten(),
            self.to_frame(self.target - self.origin), [self.target_yaw - self.yaw_cmd],
            [self.yaw_cmd - self.hand_yaw()],
            key, [float(self.keyed)],
            [self.ctl.finger_gap(), float(self.grip_closed), float(self.held),
             float(d.actuator_force[self._gripper])],
            force, [torque], [self.steps / self.config.horizon],
        ]).astype(np.float32)

    # --- the action layer ---------------------------------------------------------------------
    def comply(self, target: np.ndarray) -> np.ndarray:
        """The compliant layer (CellPickComplianceConfig) on a new hand target."""
        cc = self.config.compliance
        F, _ = self.ext()
        f = float(np.linalg.norm(F))
        if f <= cc.contact_force:
            return target
        n = F / f
        out = target.copy()
        if f > cc.force:
            out += n * min(cc.gain * (f - cc.force), cc.max_backoff)
        lead = float((self.rest_target() - out) @ n)
        if lead > cc.lead:
            out += n * (lead - cc.lead)
        self.stats["comply_steps"] += bool(np.any(out != target))
        return out

    def command(self, action) -> None:
        """Apply one action to the grip and the hand target (no physics)."""
        c, ctl = self.config.action, self.ctl
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if not self.grip_closed:
            if a[4] > c.grip_above:
                dz = float(self.data.site_xpos[self.arm.tcp_site][2] - self.origin[2])
                if c.grip_low <= dz <= c.grip_high:
                    self.grip_closed, self.closed_steps = True, 0
                    self.grip_tcp_pose = None      # (this cycle's: _note_grip_pose)
                    self.stats["grip_closes"] += 1
                else:
                    self.stats["grip_blocked"] += 1
        elif self.closed_steps >= ctl.config.grip_steps and a[4] < c.open_below:
            if self.lifted() <= self.config.success.lifted:
                if self.held:
                    self.line.detach(self.part)
                    self._set_held(False)
                self.grip_closed = False
            else:
                self.stats["open_blocked"] += 1
        ctl.grip = GRIPPER_CLOSED if self.grip_closed else GRIPPER_OPEN
        target = self.target + self.G @ (c.max_step * a[:3])
        if self.config.compliance.enabled:
            target = self.comply(target)
        tcp = self.data.site_xpos[self.arm.tcp_site]
        bounded = np.clip(target, tcp - c.max_lead, tcp + c.max_lead)
        self.stats["lead_clips"] += bool(np.any(bounded != target))
        rel = self.to_frame(bounded - self.origin)
        low = np.array([-c.box_xy, -c.box_xy, c.box_low])
        high = np.array([c.box_xy, c.box_xy, self.carry_height + c.box_high - self.origin[2]])
        boxed = np.clip(rel, low, high)
        self.stats["box_clips"] += bool(np.any(boxed != rel))
        yaw = self.target_yaw + c.max_rot * a[3]
        turned = float(np.clip(yaw, *self.yaw_range))
        self.stats["yaw_clips"] += turned != yaw
        self.target, self.target_yaw = self.origin + self.G @ boxed, turned
        ctl.q_cmd = ctl._solve(self.target, top_down_quat(self.target_yaw), ctl.q_cmd)

    def _grip(self) -> None:
        """After a control step: at the end of a grasp cycle (the fingers closed for the cell's
        grip_steps) the grasp assist engages, as the cell's, if both fingers press on the module
        (a verified grip); a miss reopens the fingers (the gripper's width tells the cell)."""
        if not self.grip_closed:
            return
        self.closed_steps += 1
        self._note_grip_pose()
        if self.closed_steps == self.ctl.config.grip_steps and not self.held:
            if self.line.attach(self.part):
                self._set_held(True)
                self.stats["grasps"] += 1
                self.grasp_xy = self.data.xpos[self.part.body][:2].copy()
            else:
                self.grip_closed = False
                self.stats["missed"] += 1

    def finish(self) -> None:
        """The held module at the carry height: the arm back into the carry posture facing the
        pick (the wrist back at the carry yaw), the cell's own last move of the pick
        (ScriptedTending.pick_for), counted in the episode's time."""
        q = self.ctl.carry.copy()
        q[0] += self.angle
        with self.ctl.moving("pick"):
            self.ctl.move_joints(q, rate=1.0)
        self.finished = True

    # --- step ---------------------------------------------------------------------------------
    def step(self, action):
        r = self.config.reward
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        steps_before = self.steps
        self.command(a)
        self.ctl.step()
        self._grip()
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            self._failure = "non_finite"
            info = {"is_success": False, "failure": "non_finite", "reward_terms": {},
                    "stats": dict(self.stats), "outcome": self.outcome()}
            return (np.zeros(self.observation_space.shape, np.float32), -r.non_finite, True,
                    False, info)
        terminated, terms = self.judge(a)
        out = None
        if not terminated and self.ready_to_finish():
            self.finish()
            terms["time"] = -r.time * (self.steps - steps_before)
            terminated = True
            out = self.outcome()
            if out["success"]:
                terms["success"] = r.success
                terms["centre"] = -r.centre * min(out["offset_mm"], r.centre_cap)
                if r.centre_height:
                    h = out["height_mm"]
                    if r.centre_height_band is None:
                        off = abs(h - r.centre_height_ref)
                    else:
                        low, high = r.centre_height_band
                        off = max(low - h, h - high, 0.0)
                    terms["centre_height"] = -r.centre_height * min(off, r.centre_height_cap)
        truncated = not terminated and self.steps >= self.config.horizon
        if out is None and (terminated or truncated):
            out = self.outcome()
        info = {"is_success": bool(out is not None and out["success"]),
                "failure": None if out is None else out["failure"], "outcome": out,
                "held": self.held, "hover": self.hover, "stats": dict(self.stats),
                "reward_terms": terms}
        return self.observation(), float(sum(terms.values())), terminated, truncated, info

    def ready_to_finish(self) -> bool:
        s = self.config.success
        tcp_z = float(self.data.site_xpos[self.arm.tcp_site][2])
        return (self.held and self.target[2] >= self.carry_height - 0.002
                and tcp_z >= self.carry_height - s.carry_margin)

    def _potentials(self) -> dict:
        d = self.data
        tcp = d.site_xpos[self.arm.tcp_site]
        return {"distance": float(min(np.linalg.norm(d.xpos[self.part.body] - tcp), 0.3)),
                "turn": float(min(abs(self.yaw_cmd - self.hand_yaw()), np.pi)),
                "lift": float(np.clip(self.lifted(), 0.0, self.carry_height - self._belt_z))}

    def judge(self, a: np.ndarray) -> tuple[bool, dict]:
        """The control step just taken: its reward terms, and whether it ends the episode (a
        knock, a drop, a wrong grasp lifted)."""
        r, s = self.config.reward, self.config.success
        now, prev = self._potentials(), self._prev
        lifted = self.lifted() > s.lifted
        right = self.held and self.right_way()
        terms = {
            "approach": r.approach * (prev["distance"] - now["distance"]) if not self.held
            else 0.0,
            "turn": r.turn * (prev["turn"] - now["turn"]) if not self.held else 0.0,
            "grasp": 0.0,
            "lift": r.lift * (now["lift"] - prev["lift"]) if right else 0.0,
            "force": -r.force * max(0.0, self._last_force - r.force_soft),
            "time": -r.time,
            "action": -r.action * float(a[:4] @ a[:4]),
        }
        if right and not self.ever_held_right:
            self.ever_held_right = True
            terms["grasp"] = r.grasp
        self._prev = now
        if self.held and lifted:
            self.lifted_held = True
        if self.held and lifted and not self.right_way():
            self._failure = "wrong_way"
            terms["wrong_way"] = -r.wrong_way
            return True, terms
        if not self.held and self.lifted_held:
            self._failure = "dropped"
            terms["dropped"] = -r.dropped
            return True, terms
        if not self.held and self.knocked():
            self._failure = "knocked"
            terms["knocked"] = -r.knocked
            return True, terms
        return False, terms

    def outcome(self) -> dict:
        """The pick judged now: success, or why not (FAILURES), and its measures."""
        d, s = self.data, self.config.success
        finite = bool(np.all(np.isfinite(d.qpos)))
        held = self.held and self.line.attached(self.part)
        rel = self.in_hand() if finite else np.zeros(3)
        tilt = self.tilt_in_hand() if finite else 180.0
        right = held and self.right_way()
        success = finite and held and right and self.finished and tilt <= s.tilt
        failure = None
        if not success:
            failure = ("non_finite" if not finite else self._failure if self._failure else
                       "not_held" if not held else "wrong_way" if not right
                       else "tilted" if tilt > s.tilt else "not_lifted")
        out = {"success": bool(success), "failure": failure, "held": bool(held),
               "right_way": bool(right), "finished": bool(self.finished),
               "steps": self.steps, "time_s": round(float(d.time - self.t0), 3),
               "offset_mm": round(float(np.hypot(rel[0], rel[1])) * 1000, 4),
               "along_mm": round(float(rel[0]) * 1000, 4),
               "across_mm": round(float(rel[1]) * 1000, 4),
               "height_mm": round(float(rel[2]) * 1000, 4),
               "tilt_deg": round(tilt, 3),
               "rib_err_deg": round(self.rib_error(), 3) if held and self.keyed else None,
               "keyed": bool(self.keyed),
               "pushed_mm": (round(float(np.linalg.norm(self.grasp_xy - self.start_xy)) * 1000,
                                   3) if self.grasp_xy is not None else None),
               **{k: (round(float(v), 3) if isinstance(v, float) else int(v))
                  for k, v in self.stats.items()}}
        if held:
            out["grasp"] = self.grasp()
        return out


# --- the cell's pick as a policy of the env ------------------------------------------------
class ScriptedPickPolicy:
    """The cell's keyed, camera-aimed pick (ScriptedTending.pick_for, aimed at the camera's
    estimate as TestCellController's realistic sensing aims it) as a policy of CellPickEnv: from
    the observation alone, through the env's own action layer, step by step:

    1. over the believed module at the carry height, the wrist turned to the commanded yaw (the
       cell's move_joints at 1 rad/s on the wrist, a cosine profile);
    2. down to the believed centre (the cell's `vertical`: 0.1 m/s average, a cosine profile, the
       measured hand corrected onto the target in the second half, then settled within 1 mm);
    3. the fingers closed for grip_steps (the env engages the grasp assist as the cell does);
    4. up to the carry height (the cell's `vertical` up, no correction);
    the env then puts the arm back in the carry posture (the cell's last move). With a speed
    limit (the config's) each profile is stretched as the cell's (ScriptedCell._limited).

    It keeps its phase between steps and starts over at an observation with no time elapsed.

    With the config's `fast_scripts` (v4.2, control/fast_scripts.py) its three moves take the
    speed-matched profiles of the cell's fast pick (`fast`), within the env's own action limits
    (10 mm per step per axis, 0.08 rad per step), which bind any policy of the env.
    """

    def __init__(self, config: CellPickConfig | None = None,
                 cell: CellControllerConfig | None = None, dt: float = 0.05,
                 fast=None) -> None:
        self.config = config or CellPickConfig()
        self.cell = cell or CellControllerConfig()
        self.dt = dt
        self.phase = "approach"
        self.k = 0
        self.plan: dict = {}
        if fast is None and self.config.fast_scripts:
            from polypanda.control.fast_scripts import FastScripts
            fast = FastScripts()
        # (the speed-matched moves need the speed limits)
        self.fast = fast if self.config.speed_limit is not None else None

    def _fast_profile(self, hand: float, rate_cap: float, **move) -> list[float] | None:
        """The fast pick's profile of a move (control/fast_scripts.profile), capped by the
        env's action layer (`rate_cap`, 1/s), or None without `fast`."""
        if self.fast is None:
            return None
        from polypanda.control.fast_scripts import profile
        return profile(self.config.speed_limit, self.fast, "pick", self.dt, hand=hand,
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

    def __call__(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if obs[OBS_SLICES["time"]][0] == 0.0:
            self.phase, self.k, self.plan = "approach", 0, {}
        tcp, target = obs[OBS_SLICES["tcp"]], obs[OBS_SLICES["target"]]
        cell = self.cell
        p = self.plan
        a = self.config.action
        if self.phase == "approach":
            if not p:
                y0 = float(obs[OBS_SLICES["target_yaw"]][0])
                p.update(t0=target.copy(), y0=y0, carry=float(target[2]),
                         n=max(5, int(abs(y0) / 1.0 / self.dt)))
                d = np.array([0.0, 0.0, p["carry"]]) - p["t0"]
                axis = float(np.abs(d).max())
                cap = min(a.max_step / self.dt / max(axis, 1e-9),
                          a.max_rot / self.dt / max(abs(y0), 1e-9))
                fr = self._fast_profile(float(np.linalg.norm(d)), cap,
                                        low=self._abs_z(p, p["carry"]), joints=abs(y0))
                if fr is not None:
                    p.update(fr=fr, n=len(fr))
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
                z0, z_to = float(tcp[2]), 0.0
                n = max(5, int(abs(z_to - z0) / cell.vertical_speed / self.dt))
                n = self._limited(n, z_to - z0, self._abs_z(p, z_to))
                p.update(z0=z0, n=n, bias=np.zeros(3), settle=0)
                fr = self._fast_profile(abs(z0), a.max_step / self.dt / max(abs(z0), 1e-9),
                                        z0=self._abs_z(p, z0), z1=self._abs_z(p, z_to))
                if fr is not None:
                    p.update(fr=fr, n=len(fr))
            if self.k < p["n"]:
                self.k += 1
                s = (p["fr"][self.k - 1] if "fr" in p
                     else (1 - np.cos(np.pi * self.k / p["n"])) / 2)
                aim = np.array([0.0, 0.0, p["z0"] + (0.0 - p["z0"]) * s])
                p["bias"][:2] += cell.servo_gain * (aim - tcp)[:2] * (self.k > p["n"] // 2)
                if "fr" in p:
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
                self.phase, self.k = "grip", 0
            elif (p["settle"] < 20 and not (np.abs(error[:2]).max() < 0.001
                                            and abs(error[2]) < 0.002)):
                p["settle"] += 1
                p["bias"] += cell.servo_gain * error
                return self._act(obs, p["bias"], 0.0, -1.0)
            self.phase, self.k = "grip", 0
        if self.phase == "grip":
            self.k += 1
            if self.k >= cell.grip_steps:
                self.phase, self.k = "lift", 0
            return self._act(obs, target, 0.0, 1.0)
        if self.phase == "lift":
            if "lift_n" not in p:
                z0 = float(tcp[2])
                n = max(5, int((p["carry"] - z0) / cell.vertical_speed / self.dt))
                p.update(lift_z0=z0, lift_n=self._limited(n, p["carry"] - z0,
                                                          self._abs_z(p, z0)))
                rise = abs(p["carry"] - z0)
                fr = self._fast_profile(rise, a.max_step / self.dt / max(rise, 1e-9),
                                        z0=self._abs_z(p, z0), z1=self._abs_z(p, p["carry"]))
                if fr is not None:
                    p.update(lift_fr=fr, lift_n=len(fr))
            self.k += 1
            if self.k > p["lift_n"]:
                self.phase = "hold"
                return self._act(obs, target, 0.0, 1.0)
            s = (p["lift_fr"][self.k - 1] if "lift_fr" in p
                 else (1 - np.cos(np.pi * self.k / p["lift_n"])) / 2)
            z = p["lift_z0"] + (p["carry"] - p["lift_z0"]) * s
            return self._act(obs, np.array([0.0, 0.0, z]), 0.0, 1.0)
        return self._act(obs, target, 0.0, 1.0)            # (hold: the env ends the episode)

    def _abs_z(self, p: dict, z_rel: float) -> float:
        """A height in the grasp frame as world z (the frame's origin is the believed module's
        centre, at the carry height's distance below the carry height)."""
        return self.cell.carry_height - p["carry"] + z_rel
