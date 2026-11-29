"""v4.2: the scripted place into a physical tray pocket, and its strengthened forms
(docs/v4_2_plan.md, decision 4; docs/v4_2_trays.md; docs/v4_2_baselines.md).

`place_in_pocket` sets a held module into a pocket where the cell believes the pocket to be, the
hand aimed by where the cell believes the module sits in the hand (control/sensing.InHand), not by
the module's true position:

- **the yaw-fixed place** (v4.2 phase 1's fix, always): the hand turned by the smallest angle that
  brings the module's sides (believed square in the hand) square to the believed tray; over the
  believed pocket at the carry height; the cell's vertical move straight down, in closed loop on
  the hand's own position, to the module's bottom `release_clearance` over the pocket's floor;
  released; up. With real pockets at 1 mm per side and camera sensing it seats about 87 %; every
  miss is a module left leaning on a wall's top (docs/v4_2_trays.md).
- **(a) the guarded descent** (`TrayPlaceConfig.guarded`): the vertical move stops `approach`
  over the walls' top; from there the hand goes down slowly (`speed`), watching the external force
  on the robot and the held module (what a Panda estimates from its joint torques; here summed
  from the contacts, as the compliant pull reads it). An upward force over `stop_force` before the
  module's bottom is at its release height is a wall: the hand stops, backs off `backoff` and
  re-centres, moving `recentre` away from where the contact is (located from the wrench: a
  vertical contact force's torque about the module's bottom gives its lever arm), along the
  tray's axis nearest that direction, and goes down again; a contact on the rib's side is the rib
  caught on the edge of its relief (the gap in the wall for it), so the module is moved across the
  rib instead, away from that edge. After `max_stops` stops it goes down as the yaw-fixed place
  does.
- **(b) the check-and-retry** (`TrayPlaceConfig.retries`): after the release the hand rises clear
  of the module and the cell checks it (the cell's physical in-pocket rule:
  simulation/test_cell.pocket_holding). A module near its pocket but not in it (leaning on a wall,
  or held up on one) is gripped again (from a camera's estimate of where it is, the fingers
  closing across the way it leans, so the pads square it), lifted `lift` over the walls' top and
  set down again, `retry_shift` further from the wall it leaned on (the direction its top leans
  to); up to `retries` times.

Both are what an integrator would add to a scripted place; both are off by default.
`TrayForceWatch` measures the module-tray contact force every 2 ms physics step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from polypanda.control.extraction import robot_bodies
from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.control.sensing import InHand, in_hand_from_grasp
from polypanda.environments.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from polypanda.simulation.scenes import CubeIndices, cube_yaw

RIB_EDGE = 0.004    # m: a contact on the rib's side this far off its middle is the rib on its
#                     relief's edge (the module's face on the wall spreads along the wall instead)


@dataclass(frozen=True)
class TrayPlaceConfig:
    """The strengthened place's options (both off: the yaw-fixed place). Units: m, s, N."""
    guarded: bool = False           # (a) the guarded, re-centring descent
    retries: int = 0                # (b) re-grasps of a module left out of its pocket, at most
    approach: float = 0.004         # the module's (believed) bottom this far over the walls' top:
    #                                 the guarded descent starts there
    speed: float = 0.01             # the guarded descent's speed
    stop_force: float = 3.0         # an upward contact force above this stops it
    backoff: float = 0.002          # up after a stop ...
    recentre: float = 0.001         # ... and this far away from the contact
    max_stops: int = 4              # stops, at most; then down as the yaw-fixed place
    settle_steps: int = 4           # control steps (0.2 s) before the check
    check_rise: float = 0.05        # the open hand this far up from where it let go, at the check
    lift: float = 0.01              # a retried module's bottom this far over the walls' top
    retry_shift: float = 0.001      # the set-down after a retry, this far from its wall


def _tcp_rotation(yaw: float) -> np.ndarray:
    """The TCP's rotation pointing straight down with closing direction `yaw` (top_down_quat)."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])


def square_yaw(near: float, rib_rel: float, tray_yaw: float) -> float:
    """The closing direction nearest `near` that turns a module (its rib `rib_rel` from the
    closing direction) square to `tray_yaw` (as TestCellController.squared_yaw)."""
    return near + ((tray_yaw - (near + rib_rel) + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def wrench(ctl, part: CubeIndices, about) -> tuple[np.ndarray, np.ndarray]:
    """The summed contact force (N) on the robot and the held module from everything else, and its
    torque (N m) about `about` (as control/extraction.external_force, with the whole torque)."""
    m, d = ctl.m, ctl.d
    robot = robot_bodies(m, part)
    F, T = np.zeros(3), np.zeros(3)
    if d.ncon == 0:
        return F, T
    r1 = robot[m.geom_bodyid[d.contact.geom1]]
    r2 = robot[m.geom_bodyid[d.contact.geom2]]
    f6 = np.zeros(6)
    for i in np.flatnonzero(r1 ^ r2):
        mujoco.mj_contactForce(m, d, int(i), f6)
        c = d.contact[int(i)]
        f = c.frame.reshape(3, 3).T @ f6[:3]          # on geom2
        if not r2[i]:
            f = -f
        F += f
        T += np.cross(c.pos - np.asarray(about), f)
    return F, T


class TrayForceWatch:
    """The largest normal force between module `part` and the tray (`tray`: the tray's root body
    name, every body on it) every 2 ms physics step (`physics`, a ScriptedCell.physics_hook)."""

    def __init__(self, model, data, part: CubeIndices, tray: str = "pass_tray") -> None:
        self.m, self.d = model, data
        collide = (model.geom_contype > 0) | (model.geom_conaffinity > 0)
        root = model.body(tray).id
        self._tray = np.isin(model.geom_bodyid,
                             np.flatnonzero(model.body_rootid == root)) & collide
        self._part = (model.geom_bodyid == part.body) & collide
        self._f6 = np.zeros(6)
        self.peak = 0.0

    def physics(self) -> None:
        d = self.d
        if d.ncon == 0:
            return
        g = d.contact.geom
        hit = np.flatnonzero((self._part[g[:, 0]] & self._tray[g[:, 1]])
                             | (self._part[g[:, 1]] & self._tray[g[:, 0]]))
        for i in hit:
            mujoco.mj_contactForce(self.m, d, int(i), self._f6)
            self.peak = max(self.peak, abs(float(self._f6[0])))


@dataclass
class Pocket:
    """What the place is told of the pocket: its believed centre (x, y) and the tray's believed
    yaw (rad), the floor's height and the walls' top over the bench (m), and the cell's check
    (`check()`: the module in this pocket, by the physical rule)."""
    centre: np.ndarray
    yaw: float
    floor: float
    wall_top: float
    check: Callable[[], bool]


def place_in_pocket(ctl, part: CubeIndices, pocket: Pocket, belief: InHand,
                    cfg: TrayPlaceConfig | None = None,
                    see: Callable[[], tuple[np.ndarray, float]] | None = None) -> dict:
    """Set the held `part` into `pocket` (see the module's docstring), from the carry posture at
    the tray's rail stop; ends with the hand empty, open, at the carry height over the pocket
    (the caller returns to the carry posture). `belief`: the module's place in the hand. `see()`:
    a camera's estimate of the part's pose (centre, rib's yaw) for a retry's grip (None: the
    truth). Returns a record: stops in the descents, retries used, whether the last check found
    it seated (None if not checked)."""
    cfg = cfg or TrayPlaceConfig()
    rec = {"stops": 0, "retries": 0, "checked": None}
    ctl.swing_to(ctl.angle_of(pocket.centre))
    yaw = square_yaw(ctl.carry_yaw(ctl.angle_of(pocket.centre)), belief.rib, pocket.yaw)
    target = np.asarray(pocket.centre, dtype=float).copy()
    hand_xy = target - (_tcp_rotation(yaw) @ belief.offset)[:2]
    ctl.move_joints(ctl._solve([hand_xy[0], hand_xy[1], ctl.config.carry_height],
                               top_down_quat(yaw), ctl.q_cmd))
    _set_down(ctl, part, target, yaw, belief, pocket, cfg, rec)
    for k in range(cfg.retries + 1 if cfg.retries else 0):
        _rise_to_check(ctl, part, yaw, cfg)
        rec["checked"] = bool(pocket.check())
        if rec["checked"] or k == cfg.retries or not _near(ctl, part, pocket):
            break
        rec["retries"] += 1
        got = _regrip(ctl, part, pocket, cfg, see)
        if got is None:                   # (not held: let go where it is)
            break
        belief, yaw, lean = got
        target = target + cfg.retry_shift * lean
        _set_down(ctl, part, target, yaw, belief, pocket, cfg, rec)
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site][:2].copy()
    ctl.vertical(tcp, ctl.config.carry_height, yaw)
    return rec


def _module_z_offset(ctl, belief: InHand, yaw: float) -> float:
    """The held module's centre's height from the TCP's (believed; negative: below)."""
    return float((_tcp_rotation(yaw) @ belief.offset)[2])


def _set_down(ctl, part, target, yaw, belief: InHand, pocket: Pocket, cfg: TrayPlaceConfig,
              rec: dict) -> None:
    """From over the pocket: down (guarded or not) to the release height, release."""
    hz = float(part.half_size[2])
    dz = _module_z_offset(ctl, belief, yaw)
    hand_xy = target - (_tcp_rotation(yaw) @ belief.offset)[:2]
    z_release = pocket.floor + hz + ctl.config.release_clearance - dz
    if cfg.guarded:
        z_start = pocket.wall_top + cfg.approach + hz - dz
        ctl.vertical(hand_xy, max(z_start, z_release), yaw)
        rec["stops"] += _guarded_descent(ctl, part, target, yaw, belief, z_release, pocket, cfg)
    else:
        ctl.vertical(hand_xy, z_release, yaw)
    ctl.cell.detach(part)
    ctl.grip = GRIPPER_OPEN
    ctl.step(ctl.config.grip_steps)


def _commanded_tcp(ctl) -> np.ndarray:
    """Where the arm's command puts the TCP (world; the servos' sag not included)."""
    pos, _ = ctl.ik.forward(ctl.q_cmd)
    b = ctl.d.xpos[ctl.base_body]
    return np.array([pos[0] + b[0], pos[1] + b[1], pos[2]])


def _guarded_descent(ctl, part, target, yaw: float, belief: InHand, z_release: float,
                     pocket: Pocket, cfg: TrayPlaceConfig) -> int:
    """(a): slowly down to `z_release` (the TCP's height), stopping on an upward contact force
    while the module is still above its release height, backing off and re-centring. Returns
    the stops."""
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
    quat = top_down_quat(yaw)
    R = _tcp_rotation(yaw)
    axes = [np.array([np.cos(pocket.yaw), np.sin(pocket.yaw)]),
            np.array([-np.sin(pocket.yaw), np.cos(pocket.yaw)])]
    r = yaw + belief.rib                              # the rib's believed direction (world)
    rib, side = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
    target = np.asarray(target, dtype=float).copy()
    z = float(tcp[2])
    sag = _commanded_tcp(ctl) - tcp                   # the servos' give here, held in the command
    stops = 0
    step_z = cfg.speed * ctl.dt
    for _ in range(int(0.1 / step_z) + 200):         # (a bound: 10 cm of descent and the stops)
        if z <= z_release + 1e-6:
            break
        z = max(z - step_z, z_release)
        hand_xy = target - (R @ belief.offset)[:2]
        ctl.q_cmd = ctl._solve([*(hand_xy + sag[:2]), z + sag[2]], quat, ctl.q_cmd)
        ctl.step()
        bottom = tcp + R @ belief.offset - [0.0, 0.0, float(part.half_size[2])]
        F, T = wrench(ctl, part, bottom)               # (about the module's bottom face)
        if F[2] <= cfg.stop_force or tcp[2] <= z_release + 0.0005:
            continue
        if stops >= cfg.max_stops:                    # give up guarding: down as the plain place
            ctl.vertical(target - (R @ belief.offset)[:2], z_release, yaw)
            break
        stops += 1
        lever = np.array([-T[1], T[0]]) / F[2]       # the contact, from the bottom's centre
        size = max(float(np.linalg.norm(lever)), 1e-9)
        shift = np.zeros(2)
        along, across = float(lever @ rib), float(lever @ side)
        if along > 0.5 * size and abs(across) > RIB_EDGE:
            # on the rib's side: the rib caught on its relief's edge (the walls' gap for it),
            # so the module is off across the rib: move it back across
            shift = -np.sign(across) * cfg.recentre * side
        else:
            for u in axes:
                c = float(-lever @ u) / size
                if abs(c) > 0.4:
                    shift += np.sign(c) * cfg.recentre * u
        target = target + shift
        z = float(tcp[2]) + cfg.backoff
        hand_xy = target - (R @ belief.offset)[:2]
        ctl.q_cmd = ctl._solve([*(hand_xy + sag[:2]), z + sag[2]], quat, ctl.q_cmd)
        ctl.step(2)
    return stops


def _rise_to_check(ctl, part, yaw: float, cfg: TrayPlaceConfig) -> None:
    """The open hand up clear of the released module (`check_rise` over where it let go), a
    moment for it to settle."""
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
    ctl.vertical(tcp[:2].copy(), float(tcp[2]) + cfg.check_rise, yaw)
    ctl.step(cfg.settle_steps)


def _near(ctl, part, pocket: Pocket) -> bool:
    """The module is near its pocket, not fallen over (worth a retry)."""
    p = ctl.d.xpos[part.body]
    up = ctl.d.xmat[part.body].reshape(3, 3)[2, 2]
    return bool(np.linalg.norm(p[:2] - pocket.centre) < 0.02 and up > np.cos(np.radians(30)))


def _regrip(ctl, part, pocket: Pocket, cfg: TrayPlaceConfig, see) -> tuple | None:
    """(b): grip the leaning module again and lift it over the walls. The fingers close along the
    tray's axis nearest the way it leans (the pads square it). Returns (the new belief, the
    closing yaw, the unit direction its top leaned to), or None if the grip did not hold (it is
    let go where it is)."""
    d = ctl.d
    up = d.xmat[part.body].reshape(3, 3)[:, 2]
    lean_dir = up[:2] / max(float(np.linalg.norm(up[:2])), 1e-9)
    axes = [pocket.yaw + k * np.pi / 2 for k in range(4)]
    lean_axis = max(axes, key=lambda a: float(np.cos(a) * lean_dir[0] + np.sin(a) * lean_dir[1]))
    lean = np.array([np.cos(lean_axis), np.sin(lean_axis)])
    centre, rib = see() if see is not None else (d.xpos[part.body].copy(), cube_yaw(d, part))
    now = closing_yaw(d.site_xmat[ctl.arm.tcp_site].reshape(3, 3))
    turns = []
    for k in (0, 1):
        t = (lean_axis + k * np.pi - now + np.pi) % (2 * np.pi) - np.pi
        turns += ctl._wrist_turns(t, ctl.q_cmd[6])
    if not turns:
        return None
    yaw = now + min(turns, key=abs)
    over = ctl.d.site_xpos[ctl.arm.tcp_site][2]
    seed = ctl.q_cmd.copy()
    seed[6] -= yaw - now
    ctl.move_joints(ctl._solve([centre[0], centre[1], over], top_down_quat(yaw), seed))
    ctl.vertical(centre[:2], centre[2], yaw)
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    if not ctl.cell.attach(part):
        ctl.grip = GRIPPER_OPEN
        ctl.step(ctl.config.grip_steps)
        return None
    belief = in_hand_from_grasp(ctl, centre, rib)
    dz = _module_z_offset(ctl, belief, yaw)
    z = pocket.wall_top + cfg.lift + float(part.half_size[2]) - dz
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site][:2].copy()
    ctl.vertical(tcp, z, yaw)
    yaw2 = square_yaw(yaw, belief.rib, pocket.yaw)
    if abs(yaw2 - yaw) > 1e-9:
        ctl.move_joints(ctl._solve([*tcp, z], top_down_quat(yaw2), ctl.q_cmd))
    return belief, yaw2, lean
