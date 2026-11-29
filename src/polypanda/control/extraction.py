"""v4.2: taking a module out of a tight test nest (the unload's pull), and the nest-force watch.

**The pulls** (`ScriptedTending.unload(..., pull=...)`, PULLS):
- "script" (v4.1's, the default, unchanged): the cell's vertical move straight up to the carry
  height, which corrects nothing on the way up. Measured in the v4.2 probes (docs/v4_2_probes.md,
  section 1): the closing fingers leave the module pressed against a nest wall (one finger lands
  first, the downward move stopping within 1 mm), the hand drifts about 5 mm sideways in the
  first 15 mm of the rise (the servos' sag changes with the posture), and the module drags along
  the wall, cocks about 8 deg and pops out; the nest force passes 30 N in 40-48 % of pulls and the
  50 N damage limit in 3-4 %.
- "compliant" (`compliant_pull`): the grasp's preload is let go first (the hand commanded where
  it rests, `CompliantPullConfig.preload_steps`); then the hand rises slowly, floating across the
  nest's axis at its rest target and backing off along the horizontal contact force; its yaw
  backs off the contact twist; the rise holds while the contacts pull the module down hard; once
  the module's bottom has risen past the rim by a margin, the cell's vertical move takes over.
  In the probe: no jams, no pull above 9.1 N, never over 1.1 deg in the nest. It uses only what a
  Panda measures: its joint positions (the hand's pose and the servos' give under the arm's own
  weight) and the external force and twist on the robot (the Panda's estimate from its joint
  torque sensors; here summed from the contacts).

**The nest-force watch** (`NestForceWatch`): the **nest force**, the largest normal force of a
contact between the module and the tester (its nest's walls and chamfers, a drawer's tray, the
tester's body) or, for a nest standing on the bench, the bench under it, as the insertion's env
measures it (environments/insertion.InsertionEnv.nest_force, docs/insertion_env.md), checked every
2 ms physics step (`physics`) and, beside it, at the cell's 50 ms control steps (`control`). It
only measures: the simulation is stepped exactly as without it (ScriptedCell.step).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.simulation.scenes import CubeIndices

PULLS = ("script", "compliant")


@dataclass(frozen=True)
class CompliantPullConfig:
    """The compliant pull's parameters (the v4.2 probe's, docs/v4_2_probes.md section 1).

    Units: m, s, N, N m and rad; "per step" is per 50 ms control step."""
    preload_steps: int = 4          # control steps with the hand commanded at its rest target
    #                                 before rising: the closing fingers leave the module pressed
    #                                 against a nest wall (14-22 N, measured); this lets it go
    speed: float = 0.03             # m/s: the rise, while it is not held
    contact_force: float = 2.0      # N: horizontal contact force below which the hand does not
    #                                 back off (the contacts' noise floor)
    gain: float = 5e-5              # m/N: the back-off along the horizontal contact force, from
    #                                 the rest target (0.05 mm per N) ...
    max_backoff: float = 0.001      # m: ... up to this far, each step
    twist: float = 0.2              # N m: contact twist (about the vertical) below which the yaw
    #                                 does not back off
    yaw_gain: float = 2e-4          # rad/(N m): the yaw's back-off along the twist ...
    max_yaw_step: float = 0.005     # rad: ... up to this much, each step
    hold_force: float = 15.0        # N: the rise holds while the contacts pull the module down
    #                                 with this much or more (a module caught on a wall)
    margin: float = 0.005           # m: the module's bottom this far over the rim, and the cell's
    #                                 vertical move takes over
    max_steps: int = 200            # control steps (10 s) at most; then the vertical takes over
    #                                 anyway (a module that would not come out)


def joint_give(m: mujoco.MjModel, d: mujoco.MjData, arm, part: CubeIndices | None,
               hand: int) -> np.ndarray:
    """The arm's joints' static give under its own weight and the held module's (rad):
    tau_hold / kp, the servos' sag (as InsertionEnv.joint_give)."""
    dofs = np.asarray(arm.arm_qvel)
    tau = d.qfrc_bias[dofs].copy()           # gravity (and the small velocity terms)
    if part is not None:
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, None, d.xipos[part.body], hand)
        tau += jacp[2, dofs] * float(m.body_mass[part.body] * -m.opt.gravity[2])
    kp = m.actuator_gainprm[np.asarray(arm.arm_actuators), 0]
    return tau / kp


def rest_target(m: mujoco.MjModel, d: mujoco.MjData, arm, part: CubeIndices | None, hand: int,
                yaw_near: float) -> tuple[np.ndarray, float]:
    """The hand target (world position, closing yaw) that holds the hand still where it is, in
    free air: the measured TCP plus the servos' give, J_tcp (tau_hold / kp) (as
    InsertionEnv.rest_target). A target this far from the hand presses on nothing. The yaw is
    taken within pi of `yaw_near` (the yaw commanded)."""
    dofs = np.asarray(arm.arm_qvel)
    give = joint_give(m, d, arm, part, hand)
    jacs, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacs, jacr, arm.tcp_site)
    meas = closing_yaw(d.site_xmat[arm.tcp_site].reshape(3, 3))
    yaw = yaw_near + float((meas - yaw_near + np.pi) % (2 * np.pi) - np.pi)
    return d.site_xpos[arm.tcp_site] + jacs[:, dofs] @ give, yaw + float(jacr[2, dofs] @ give)


def robot_bodies(m: mujoco.MjModel, part: CubeIndices | None) -> np.ndarray:
    """A mask over bodies: the robot (every body on the hand's kinematic tree: the arm, the hand,
    the fingers, the rail's carriage) and the held module."""
    root = m.body_rootid[m.body("hand").id]
    mask = (m.body_rootid == root) & (np.arange(m.nbody) > 0)
    if part is not None:
        mask[part.body] = True
    return mask


def external_force(m: mujoco.MjModel, d: mujoco.MjData, robot: np.ndarray,
                   about: np.ndarray) -> tuple[np.ndarray, float]:
    """The summed contact force (N, world) on the robot and the held module from everything else,
    and its torque about the vertical through `about` (N m): what the Panda's external wrench
    estimate reports (as InsertionEnv.external_force). Contacts within the robot (the fingers on
    the module) are internal and left out."""
    out, tz = np.zeros(3), 0.0
    if d.ncon == 0:
        return out, tz
    r1 = robot[m.geom_bodyid[d.contact.geom1]]
    r2 = robot[m.geom_bodyid[d.contact.geom2]]
    f6 = np.zeros(6)
    for i in np.flatnonzero(r1 ^ r2):
        mujoco.mj_contactForce(m, d, int(i), f6)
        c = d.contact[int(i)]
        f = c.frame.reshape(3, 3).T @ f6[:3]          # on geom2
        if not r2[i]:
            f = -f
        out += f
        tz += float((c.pos[0] - about[0]) * f[1] - (c.pos[1] - about[1]) * f[0])
    return out, tz


def part_bottom(d: mujoco.MjData, part: CubeIndices) -> float:
    """The module's lowest point (world z): the lowest corner of its box."""
    hx, hy, hz = part.half_size
    corners = np.array([[sx * hx, sy * hy, -hz] for sx in (1, -1) for sy in (1, -1)])
    R = d.xmat[part.body].reshape(3, 3)
    return float((d.xpos[part.body] + corners @ R.T)[:, 2].min())


def compliant_pull(ctl, part: CubeIndices, yaw: float, rise: float,
                   cfg: CompliantPullConfig | None = None) -> dict:
    """The compliant pull (see the module's docstring), from the grip: `ctl` a ScriptedCell
    holding `part` (welded, gripper closed) down in the nest with closing yaw `yaw`. It lets the
    grasp's preload go, then rises until the module's bottom is `rise` above where it was at the
    grip (the nest's depth and the margin: the module seated on the floor), then hands over to
    the cell's vertical move up to the carry height. Returns a record: control steps of the
    compliant phase, steps it held the rise, whether it timed out."""
    cfg = cfg or CompliantPullConfig()
    m, d, arm = ctl.m, ctl.d, ctl.arm
    hand = m.body("hand").id
    robot = robot_bodies(m, part)
    bottom0 = part_bottom(d, part)
    yaw_cmd = float(yaw)
    for _ in range(cfg.preload_steps):            # let the grasp's lateral preload go
        rest, rest_yaw = rest_target(m, d, arm, part, hand, yaw_cmd)
        ctl.q_cmd = ctl._solve(rest, top_down_quat(rest_yaw), ctl.q_cmd)
        yaw_cmd = rest_yaw
        ctl.step()
    z = float(rest_target(m, d, arm, part, hand, yaw_cmd)[0][2])
    steps = held = 0
    while part_bottom(d, part) - bottom0 < rise and steps < cfg.max_steps:
        rest, yaw_t = rest_target(m, d, arm, part, hand, yaw_cmd)
        F, tz = external_force(m, d, robot, d.site_xpos[arm.tcp_site])
        xy = rest[:2].copy()
        fl = float(np.linalg.norm(F[:2]))
        if fl > cfg.contact_force:                # float across the axis: back off the contact
            xy += F[:2] / fl * min(cfg.gain * fl, cfg.max_backoff)
        if abs(tz) > cfg.twist:                   # and the twist
            yaw_t += float(np.sign(tz)) * min(cfg.yaw_gain * abs(tz), cfg.max_yaw_step)
        if F[2] > -cfg.hold_force:
            z += cfg.speed * ctl.dt
        else:
            held += 1                             # caught: hold the rise
        ctl.q_cmd = ctl._solve([xy[0], xy[1], z], top_down_quat(yaw_t), ctl.q_cmd)
        yaw_cmd = yaw_t
        ctl.step()
        steps += 1
    tcp = d.site_xpos[arm.tcp_site][:2].copy()
    ctl.vertical(tcp, ctl.config.carry_height, yaw_cmd)
    return {"steps": steps, "held_steps": held, "timed_out": bool(steps >= cfg.max_steps),
            "yaw": yaw_cmd}


class NestForceWatch:
    """The nest force (see the module's docstring) on module `part` in tester `tester` of `line`
    (a Line: simulation/line.py, or the test cell), watched while it is installed as the
    controller's physics hook (`physics`, every 2 ms step) and control hook (`control`, every
    50 ms step). `peak` is the largest seen at any physics step, `peak_ctl` at the control steps
    (the cell's own sampling rate)."""

    def __init__(self, line, part: CubeIndices, tester: str) -> None:
        m = line.model
        self.m, self.d = m, line.data
        collide = (m.geom_contype > 0) | (m.geom_conaffinity > 0)
        self._is_part = (m.geom_bodyid == part.body) & collide
        root = m.body(tester).id
        nest = np.isin(m.geom_bodyid, np.flatnonzero(m.body_rootid == root)) & collide
        if line.spots[tester].config.nest_floor == 0.0:
            nest[m.geom("floor").id] = True          # a nest standing on the bench
        self._nest = nest
        self._f6 = np.zeros(6)
        self.peak = self.peak_ctl = self.last = 0.0

    def force(self) -> float:
        d = self.d
        if d.ncon == 0:
            return 0.0
        g = d.contact.geom
        hit = np.flatnonzero((self._is_part[g[:, 0]] & self._nest[g[:, 1]])
                             | (self._is_part[g[:, 1]] & self._nest[g[:, 0]]))
        peak = 0.0
        for i in hit:
            mujoco.mj_contactForce(self.m, d, int(i), self._f6)
            peak = max(peak, abs(float(self._f6[0])))
        return peak

    def physics(self) -> None:
        self.last = self.force()
        self.peak = max(self.peak, self.last)

    def control(self) -> None:
        self.peak_ctl = max(self.peak_ctl, self.last)
