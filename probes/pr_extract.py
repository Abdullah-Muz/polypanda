"""v4.2 probe 1 (extraction) and probe 3 (placing into the PASS tray), chained.

Per episode (InsertionEnv's distribution: tester A/B/C placed +-1.5 cm/+-10 deg, clearance
0.25-0.5 mm, chamfer 0.5-1 mm, the module in the hand from the training pick pool):
1. **Seated start.** `_lower` puts the held module engaged on the true nest axis, its key in the
   slot, 0.5 mm over the floor; the grasp assist lets go, the fingers open, the hand rises straight
   up to the carry height. The module is then moved within the nest's clearance (uniform +-0.8 c on
   each nest axis: the test leaves it wherever the insertion left it), settled, and the arm goes
   to the carry posture facing the tester (as the cell arrives for `take_out`).
2. **The unload** (ScriptedTending.unload's moves: a lid or pneumatic tester the plain pick, a
   drawer with the fingers across it) aimed at the module's pose as given by `--aim`:
   "truth" (today's script), or "camera" (the insertion's camera belief: sigma 0.8 mm per
   horizontal axis clipped at 3 mm, yaw sigma 0.5 deg clipped at 2 deg). The pull is the cell's
   (`--pull script`: vertical up at its speed, no correction) or a compliant one (`--pull
   compliant`: the grasp's lateral preload let go first, then a slow rise at 30 mm/s with the
   hand floating across the axis at its rest target and backing off along the contact force,
   the yaw backing off the twist, the rise held while the contacts pull down with 15 N or more,
   until the module's bottom is 5 mm over the rim; then the cell's vertical).
   The nest force (InsertionEnv.nest_force: largest normal force module-tester or nest floor)
   is watched every 2 ms physics step, by phase (approach, grip, pull, carry).
3. **The place** (probe 3), for a module held and out: drive to the PASS tray's stop, over the
   pocket at the carry height, down and release 4 mm up, as ScriptedCell.place, aimed as
   `--place`: "truth" (today's: the module's true position tracked in closed loop onto the true
   pocket), "camera" (the hand tracked onto the camera's estimate of the pocket, with the module's
   place in the hand as the cell believed it at the grasp: the module's believed centre under the
   believed grasp point), "camera_remeasured" (as camera, but the module's place in the hand
   measured again by a camera, sigma 0.8 mm clipped 3 mm), or "none".
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import (  # noqa: E402
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    camera_error,
    dump,
    tilt_deg,
    to_carry_at,
    true_pose,
    unload_yaw,
    weld_rel,
)

from polypanda.control.ik import top_down_quat  # noqa: E402
from polypanda.control.scripted_cell import CUBE_HEIGHT  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv  # noqa: E402
from polypanda.simulation.test_cell import TestCellConfig  # noqa: E402

POOL = "data/handoff/insertion_picks_train_v1.json"
PLACES = ("truth", "camera", "camera_remeasured")
SEED = 20261201          # probe streams: episodes [SEED, i, 0], offsets [.., 1], camera [.., 2]


class Watch:
    """Physics hook: nest force peaks by phase; control hook: module tilt and weld stretch."""

    def __init__(self, env: InsertionEnv) -> None:
        self.env = env
        self.phase = "idle"
        self.peak: dict[str, float] = {}
        self.peak_ctl: dict[str, float] = {}
        self.arm_peak: dict[str, float] = {}
        self.tilt: dict[str, float] = {}
        self.stretch = 0.0
        self.stretch_in = 0.0       # the weld stretched while the module is still in the nest
        self.tilt_in = 0.0          # the module's tilt while still in the nest (after the grip)
        self.rel = None
        self.hand = env.model.body("hand").id
        self._last = 0.0

    def physics(self) -> None:
        f = self.env.nest_force()
        self._last = f
        if f > self.peak.get(self.phase, 0.0):
            self.peak[self.phase] = f

    def control(self) -> None:
        env, d, ph = self.env, self.env.data, self.phase
        self.peak_ctl[ph] = max(self.peak_ctl.get(ph, 0.0), self._last)
        self.arm_peak[ph] = max(self.arm_peak.get(ph, 0.0), env.arm_force())
        self.tilt[ph] = max(self.tilt.get(ph, 0.0), tilt_deg(d, env.part.body))
        if self.rel is not None and env.line.attached(env.part):
            pred = d.xpos[self.hand] + d.xmat[self.hand].reshape(3, 3) @ self.rel
            st = float(np.linalg.norm(d.xpos[env.part.body] - pred))
            self.stretch = max(self.stretch, st)
            if env.part_height_over_rim() < 0.0:
                self.stretch_in = max(self.stretch_in, st)
                self.tilt_in = max(self.tilt_in, tilt_deg(d, env.part.body))


def seated_start(env: InsertionEnv, ep: dict, rng: np.random.Generator) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    depth = env.spots[ep["tester"]].config.pocket_depth
    env.reset(options={"episode": ep, "start_height": -depth + 0.0005})
    env._detach_hooks()
    env.line.detach(part)
    ctl.grip = GRIPPER_OPEN
    ctl.step(ctl.config.grip_steps)
    tcp = d.site_xpos[env.arm.tcp_site].copy()
    ctl.vertical(tcp[:2], ctl.config.carry_height, env.target_yaw)
    origin, R = env.nest_frame()
    off = rng.uniform(-0.8, 0.8, 2) * ep["clearance"]
    d.qpos[part.qpos:part.qpos + 2] = origin[:2] + R[:2, :2] @ off
    d.qvel[part.qvel:part.qvel + 6] = 0.0
    mujoco.mj_forward(env.model, d)
    to_carry_at(ctl, np.radians(env.spots[ep["tester"]].angle))
    ctl.step(10)
    s = env.seat()
    return {"offset_drawn_mm": [round(float(x) * 1000, 3) for x in off],
            "seated": bool(s["seated"]), "settled_force": round(env.nest_force(), 2),
            "start_tilt": round(s["tilt"], 3), "start_gap_mm": round(s["gap"] * 1000, 3)}


def compliant_pull(env: InsertionEnv, yaw: float, v: float = 0.03, margin: float = 0.005,
                   max_steps: int = 200) -> int:
    ctl, d = env.ctl, env.data
    env.target_yaw = yaw
    for _ in range(4):                      # let the grasp's lateral preload go
        rest = env.rest_target()
        ctl.q_cmd = ctl._solve(rest, top_down_quat(env._rest_yaw), ctl.q_cmd)
        env.target_yaw = env._rest_yaw
        ctl.step()
    z = float(env.rest_target()[2])
    steps = 0
    while env.part_height_over_rim() < margin and steps < max_steps:
        rest = env.rest_target()
        yaw_t = env._rest_yaw
        F, tz = env.external_force()
        xy = rest[:2].copy()
        fl = float(np.linalg.norm(F[:2]))
        if fl > 2.0:
            xy += F[:2] / fl * min(5e-5 * fl, 0.001)
        if abs(tz) > 0.2:
            yaw_t += float(np.sign(tz)) * min(2e-4 * abs(tz), 0.005)
        if F[2] > -15.0:
            z += v * ctl.dt
        ctl.q_cmd = ctl._solve([xy[0], xy[1], z], top_down_quat(yaw_t), ctl.q_cmd)
        env.target_yaw = yaw_t
        ctl.step()
        steps += 1
    tcp = d.site_xpos[env.arm.tcp_site][:2].copy()
    ctl.vertical(tcp, ctl.config.carry_height, env.target_yaw)
    return steps


def closed_loop_pull(ctl, xy, yaw, rise: float = 0.03) -> None:
    """The cell's vertical move going up, but with the closed-loop xy correction the downward move
    has (ScriptedCell.vertical's bias on the measured TCP, every step) for the first `rise` m,
    then the cell's vertical to the carry height."""
    cfg = ctl.config
    quat = top_down_quat(yaw)
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
    z0 = float(tcp[2])
    bias = np.zeros(3)
    n = max(5, int(rise / cfg.vertical_speed / ctl.dt))
    for k in range(1, n + 1):
        z = z0 + rise * (1 - np.cos(np.pi * k / n)) / 2
        target = np.array([xy[0], xy[1], z])
        bias[:2] += cfg.servo_gain * (target - tcp)[:2]
        ctl.q_cmd = ctl._solve(target + bias, quat, ctl.q_cmd)
        ctl.step()
    ctl.vertical(xy, cfg.carry_height, yaw)


def unload(env: InsertionEnv, ep: dict, aim: str, pull: str, rng: np.random.Generator,
           watch: Watch) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    name = ep["tester"]
    c_true, faces_true = true_pose(d, part)
    err, err_yaw = camera_error(rng)
    if aim == "truth":
        err, err_yaw = np.zeros(2), 0.0
    c = c_true.copy()
    c[:2] += err
    faces = faces_true + err_yaw
    yaw, seed_turn = unload_yaw(ctl, part, name, c, faces)
    angle = ctl.angle_of(c)
    z_carry = ctl.config.carry_height
    t0 = float(d.time)
    watch.phase = "approach"
    seed = ctl.q_cmd.copy()
    if seed_turn is not None:
        seed[6] -= seed_turn
    ctl.move_joints(ctl._solve([c[0], c[1], z_carry], top_down_quat(yaw), seed))
    ctl.vertical(c[:2], c[2], yaw)
    watch.phase = "grip"
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    held = bool(env.line.attach(part))
    tcp = d.site_xpos[env.arm.tcp_site].copy()
    Rt = d.site_xmat[env.arm.tcp_site].reshape(3, 3).copy()
    # what the cell believes of the module's place in the hand: its believed centre (c) from the
    # grasp point it measured (its own kinematics), in the hand (TCP) frame
    o_bel = Rt.T @ (c - tcp)
    o_true = Rt.T @ (d.xpos[part.body] - tcp)
    grip_force = watch.peak.get("grip", 0.0)
    if held:
        watch.rel = np.asarray(env.model.eq_data[env._weld][3:6]).copy()
    watch.phase = "pull"
    t_pull = float(d.time)
    steps = None
    if held and pull == "compliant":
        steps = compliant_pull(env, yaw)
    elif held and pull == "script_cl":
        closed_loop_pull(ctl, c[:2], yaw)
    else:
        ctl.vertical(c[:2], z_carry, yaw)
    t_pulled = float(d.time)
    watch.phase = "carry"
    to_carry_at(ctl, angle)
    out_h = env.part_height_over_rim()
    attached = bool(env.line.attached(part))
    final_tilt = tilt_deg(d, part.body)
    return {
        "err_mm": [round(float(x) * 1000, 3) for x in err], "err_yaw_deg":
            round(float(np.degrees(err_yaw)), 3),
        "held": held, "attached_end": attached, "height_over_rim_mm": round(out_h * 1000, 2),
        "cleared": bool(attached and out_h > 0.002),
        "final_tilt_deg": round(final_tilt, 3),
        "peak": {k: round(v, 2) for k, v in watch.peak.items()},
        "peak_ctl": {k: round(v, 2) for k, v in watch.peak_ctl.items()},
        "arm_peak": {k: round(v, 2) for k, v in watch.arm_peak.items()},
        "max_tilt": {k: round(v, 3) for k, v in watch.tilt.items()},
        "weld_stretch_mm": round(watch.stretch * 1000, 3),
        "stretch_in_nest_mm": round(watch.stretch_in * 1000, 3),
        "tilt_in_nest_deg": round(watch.tilt_in, 3),
        "grip_force": round(grip_force, 2),
        "o_bel_mm": [round(float(x) * 1000, 3) for x in o_bel],
        "o_true_mm": [round(float(x) * 1000, 3) for x in o_true],
        "time_unload_s": round(float(d.time) - t0, 2), "time_pull_s": round(t_pulled - t_pull, 2),
        "compliant_steps": steps,
        "grasp": weld_rel(env.model, d, env._weld, env._finger_qpos) if held else None,
        "_o_bel": o_bel,
    }


def place(env: InsertionEnv, how: str, pocket: int, o_bel: np.ndarray,
          rng: np.random.Generator) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    tc = TestCellConfig()
    st = tc.tray
    p_true = np.asarray(tc.tray_pockets("pass")[pocket], float)
    err, err_yaw = camera_error(rng)
    p_bel = p_true + (err if how != "truth" else 0.0)
    ctl.drive_to(st.stop)
    ctl.swing_to(np.radians(st.angle))
    # (place_at) over the pocket at the carry height, then the cell's place
    yaw = ctl.carry_yaw(ctl.angle_of(p_bel))
    ctl.swing_to(ctl.angle_of(p_bel))
    ctl.move_joints(ctl._solve([p_bel[0], p_bel[1], ctl.config.carry_height],
                               top_down_quat(yaw), ctl.q_cmd))
    tcp = d.site_xpos[env.arm.tcp_site]
    rest = CUBE_HEIGHT * 0.5
    offset = tcp[2] - d.xpos[part.body][2]
    z_to = rest + ctl.config.release_clearance + offset
    if how == "truth":
        ctl.vertical(p_true, z_to, yaw, track=part.body)
        e2 = np.zeros(2)
    else:
        Rt = d.site_xmat[env.arm.tcp_site].reshape(3, 3)
        if how == "camera":
            bel = (Rt @ o_bel)[:2]                 # the believed module centre from the TCP
            e2 = np.zeros(2)
        else:                                       # camera_remeasured
            e2, _ = camera_error(rng)
            bel = d.xpos[part.body][:2] - tcp[:2] + e2
        ctl.vertical(p_bel - bel, z_to, yaw)
    env.line.detach(part)
    ctl.grip = GRIPPER_OPEN
    ctl.step(ctl.config.grip_steps)
    ctl.vertical(d.site_xpos[env.arm.tcp_site][:2].copy(), ctl.config.carry_height, yaw)
    ctl.step(4)
    a = np.radians(st.angle)
    u, t = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    dxy = d.xpos[part.body][:2] - p_true
    R = d.xmat[part.body].reshape(3, 3)
    myaw = float(np.arctan2(R[1, 0], R[0, 0]))
    rel_yaw = (myaw - a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    bearing = (ctl.angle_of(p_true) - a + np.pi) % (2 * np.pi) - np.pi
    return {"pocket": pocket, "bearing_deg": round(float(np.degrees(bearing)), 3), "pocket_err_mm": [round(float(x) * 1000, 3) for x in err],
            "inhand_meas_err_mm": [round(float(x) * 1000, 3) for x in e2],
            "radial_mm": round(float(dxy @ u) * 1000, 3),
            "tangential_mm": round(float(dxy @ t) * 1000, 3),
            "yaw_deg": round(float(np.degrees(rel_yaw)), 3),
            "upright": bool(R[2, 2] > 0.99),
            "on_bench": bool(abs(d.xpos[part.body][2] - part.half_size[2]) < 0.003),
            "pocket_of_12mm": bool(np.linalg.norm(dxy) < 0.012 and R[2, 2] > 0.99)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aim", choices=("truth", "camera"), required=True)
    ap.add_argument("--pull", choices=("script", "script_cl", "compliant"), default="script")
    ap.add_argument("--place", choices=("none", "all"), default="all")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = InsertionEnv(InsertionConfig(pick_pool=POOL))
    rows = []
    t_start = time.time()
    for i in range(a.start, a.start + a.n):
        ep = env.draw_episode(np.random.default_rng([SEED, i, 0]))
        start = seated_start(env, ep, np.random.default_rng([SEED, i, 1]))
        watch = Watch(env)
        env.ctl.physics_hook, env.ctl.control_hook = watch.physics, watch.control
        rng_cam = np.random.default_rng([SEED, i, 2])
        un = unload(env, ep, a.aim, a.pull, rng_cam, watch)
        env.ctl.physics_hook = env.ctl.control_hook = None
        o_bel = un.pop("_o_bel")
        row = {"i": i, "tester": ep["tester"], "clearance_mm": round(ep["clearance"] * 1000, 3),
               "chamfer_mm": round(ep["chamfer"] * 1000, 3), "start": start, "unload": un}
        if a.place != "none" and un["cleared"]:
            m, d = env.model, env.data
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.zeros(mujoco.mj_stateSize(m, spec))
            mujoco.mj_getState(m, d, state, spec)
            q_cmd, grip = env.ctl.q_cmd.copy(), env.ctl.grip
            row["place"] = {}
            for how in PLACES:
                mujoco.mj_setState(m, d, state, spec)
                mujoco.mj_forward(m, d)
                env.ctl.q_cmd, env.ctl.grip = q_cmd.copy(), grip
                row["place"][how] = place(env, how, i % 8, o_bel,
                                          np.random.default_rng([SEED, i, 3]))
        rows.append(row)
        print(f"{i} {ep['tester']} held={un['held']} cleared={un['cleared']} "
              f"pk={un['peak']} tilt={un['final_tilt_deg']} "
              f"stretch_in={un['stretch_in_nest_mm']} tilt_in={un['tilt_in_nest_deg']} "
              f"place={row.get('place', {}).get('camera')}  {time.time() - t_start:.0f}s",
              flush=True)
    dump(a.out, {"aim": a.aim, "pull": a.pull, "place": a.place, "seed": SEED, "rows": rows})


if __name__ == "__main__":
    main()
