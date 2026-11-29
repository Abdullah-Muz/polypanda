"""v4.2 probe 4: the scripted presentation to the vision camera (TestCellController.present) when
the module's place in the hand is known only approximately, and how fast the hand moves when the
image is taken.

Per sample:
1. **A real unload** (probe 1's camera-aimed scripted unload, the same episodes: pr_extract,
   aim "camera", pull "script"), in InsertionEnv's scene. The module's actual pose in the hand at
   the end (in the carry posture; it may sit cocked after the pull) is read, and what the cell
   would believe of it: the grasp as the weld took it in the nest, turned by the camera's yaw error
   at the unload (the cell believes the module upright, as the camera saw it in the nest).
2. **The presentation** in the test cell (planned testers, dressed, the vision station's camera
   and lights): the robot at the tester's rail stop in the carry posture facing it, the module in
   the hand at its actual pose, then `present`'s moves (drive to the vision stop, one joint move
   swinging the base and turning the wrist so the module's front faces the camera, 0.2 s settle),
   the wrist turn computed from the cell's knowledge of the module's orientation: "truth" (today's
   script reads the simulator) or "belief" (as above). Then `look("vision")` with the cell's
   imaging noise and `inspect`: the label seen (white share >= 8 % in the window)? Also a clean
   image, the label centre's pixel offset from the image centre and the front's angle from the
   camera, and the hand's and the label's speed at the capture (and their peak in the swing).
3. **Margins** (`--sweep`): on a few samples, the belief's yaw error and the module's place in the
   hand pushed further (along the finger pads, i.e. toward or away from the camera, and lower in
   the hand; across the pads the fingers centre it) until the label is lost.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pr_extract as X  # noqa: E402
from pr_common import GRIPPER_CLOSED, dump, tilt_deg  # noqa: E402

from polypanda.control.ik import closing_yaw  # noqa: E402
from polypanda.control.test_cell import TestCellController  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv, _rz  # noqa: E402
from polypanda.perception.inspection import ImagingNoise, inspect  # noqa: E402
from polypanda.simulation.test_cell import (  # noqa: E402
    FRONT_UP, TestCell, cell_config, planned_testers)


def mat_quat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def unload_sample(env: InsertionEnv, i: int) -> dict | None:
    ep = env.draw_episode(np.random.default_rng([X.SEED, i, 0]))
    X.seated_start(env, ep, np.random.default_rng([X.SEED, i, 1]))
    w = X.Watch(env)
    env.ctl.physics_hook, env.ctl.control_hook = w.physics, w.control
    un = X.unload(env, ep, "camera", "script", np.random.default_rng([X.SEED, i, 2]), w)
    env.ctl.physics_hook = env.ctl.control_hook = None
    if not un["cleared"]:
        return None
    d = env.data
    hand = env.model.body("hand").id
    Rh = d.xmat[hand].reshape(3, 3)
    rel_pos = Rh.T @ (d.xpos[env.part.body] - d.xpos[hand])
    rel_R = Rh.T @ d.xmat[env.part.body].reshape(3, 3)
    # the belief: the weld's grasp (the module as it sat in the nest), turned about the hand's
    # axis (pointing down) by the camera's yaw error
    att = quat_mat(un["grasp"]["rel_quat"])
    bel_R = _rz(-np.radians(un["err_yaw_deg"])) @ att
    return {"i": i, "tester": ep["tester"], "rel_pos": rel_pos, "rel_R": rel_R, "bel_R": bel_R,
            "fingers": un["grasp"]["fingers"], "tilt_in_hand": un["final_tilt_deg"],
            "err_yaw_deg": un["err_yaw_deg"],
            "belief_err_deg": float(np.degrees(np.arccos(np.clip(
                (np.trace(bel_R.T @ rel_R) - 1) / 2, -1, 1))))}


class Presenter:
    def __init__(self) -> None:
        self.cell = TestCell.build(cell_config(testers=planned_testers()))
        self.ctl = TestCellController(self.cell, door="line_camera", seed=0)
        m = self.cell.model
        self.part = self.cell.cubes[0]
        self.hand = m.body("hand").id
        self.weld = m.equality("assist0").id
        self.fq = [int(m.joint(f"finger_joint{k}").qposadr[0]) for k in (1, 2)]
        self.cam = self.cell.cell_config.camera("vision")
        self.camR = self.cam.rotation()
        self.f = (self.cam.height / 2) / np.tan(np.radians(self.cam.fovy) / 2)
        self.v6 = np.zeros(6)
        self.peak = 0.0

    def setup(self, tester: str, rel_pos, rel_R, fingers) -> None:
        cell, ctl, m, d, p = self.cell, self.ctl, self.cell.model, self.cell.data, self.part
        cell.reset_shift([])
        cell.body_module[0] = 0
        cell.show(0, None)
        spot = cell.spots[tester]
        d.qpos[cell.rail.joint_qpos] = spot.stop
        d.ctrl[cell.rail.actuator] = spot.stop
        q = ctl.carry.copy()
        q[0] += np.radians(spot.angle)
        d.qpos[ctl.arm.arm_qpos] = q
        for a, x in zip(self.fq, fingers, strict=True):
            d.qpos[a] = x
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        Rh = d.xmat[self.hand].reshape(3, 3)
        d.qpos[p.qpos:p.qpos + 3] = d.xpos[self.hand] + Rh @ rel_pos
        d.qpos[p.qpos + 3:p.qpos + 7] = mat_quat(Rh @ rel_R)
        m.eq_data[self.weld, :3] = 0.0
        m.eq_data[self.weld, 3:6] = rel_pos
        m.eq_data[self.weld, 6:10] = mat_quat(rel_R)
        m.eq_data[self.weld, 10] = 1.0
        d.eq_active[self.weld] = 1
        mujoco.mj_forward(m, d)
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_CLOSED
        d.ctrl[ctl.arm.arm_actuators] = q
        d.ctrl[ctl.arm.gripper_actuator] = GRIPPER_CLOSED
        ctl.step(10)

    def label(self) -> tuple[np.ndarray, np.ndarray]:
        d, p = self.cell.data, self.part
        R = d.xmat[p.body].reshape(3, 3)
        hy = p.half_size[1]
        return d.xpos[p.body] + R @ np.array([0.0, -hy, FRONT_UP + 0.005]), -R[:, 1]

    def label_speed(self) -> tuple[float, float]:
        """The label centre's and the TCP's linear speed (m/s)."""
        m, d, p = self.cell.model, self.cell.data, self.part
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, p.body, self.v6, 0)
        w, v = self.v6[:3].copy(), self.v6[3:].copy()
        c, _ = self.label()
        v_label = v + np.cross(w, c - d.xipos[p.body])
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.ctl.arm.tcp_site, self.v6, 0)
        return float(np.linalg.norm(v_label)), float(np.linalg.norm(self.v6[3:]))

    def present(self, belief_R=None) -> dict:
        """TestCellController.present, with the module's orientation from `belief_R` (in the hand
        frame) instead of the simulator's, if given."""
        ctl, d, p = self.ctl, self.cell.data, self.part
        st = self.cell.cell_config.vision
        ctl.drive_to(st.stop)
        a = np.radians(st.angle)
        R = d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
        Rm = d.xmat[p.body].reshape(3, 3)
        if belief_R is not None:
            Rm = d.xmat[self.hand].reshape(3, 3) @ belief_R
        front = -Rm[:, 1]
        held = bool(abs(front @ R[:, 1]) > np.cos(np.pi / 4))
        rel = float(np.arctan2(front[1], front[0])) - closing_yaw(R)
        turn = (a - ctl.carry_yaw(a) - rel + np.pi) % (2 * np.pi) - np.pi
        q = ctl.carry.copy()
        delta = (a - ctl.base_angle + np.pi) % (2 * np.pi) - np.pi
        q[0] = ctl.q_cmd[0] + delta
        if abs(q[0]) > 2.89:
            q[0] -= np.sign(q[0]) * 2 * np.pi
        turns = ctl._wrist_turns(turn, q[6])
        if turns:
            turn = turns[0]
        q[6] = float(np.clip(q[6] - turn, ctl.ik.q_low[6] + ctl.wrist_margin,
                             ctl.ik.q_high[6] - ctl.wrist_margin))
        self.peak = 0.0
        tick = ctl.on_step

        def sample():
            tick()
            self.peak = max(self.peak, self.label_speed()[0])
        ctl.on_step = sample
        try:
            ctl.move_joints(q, rate=ctl.config.swing_rate)
            peak_swing = self.peak
            ctl.step(ctl.present_steps)
        finally:
            ctl.on_step = tick
        v_label, v_tcp = self.label_speed()
        c, n = self.label()
        cam_pos = np.asarray(self.cam.pos)
        pc = self.camR.T @ (c - cam_pos)
        px = (self.f * pc[0] / -pc[2], self.f * pc[1] / -pc[2])
        to_cam = (cam_pos - c) / np.linalg.norm(cam_pos - c)
        noisy = ctl.look("vision")
        clean = inspect(ImagingNoise.none().apply(self.cell.camera_image("vision"), None))
        return {"label_seen": bool(noisy.label), "white": round(noisy.white, 4),
                "label_seen_clean": bool(clean.label), "white_clean": round(clean.white, 4),
                "defect": bool(noisy.defect), "front_held": held,
                "label_px": [round(float(x), 2) for x in px],
                "front_angle_deg": round(float(np.degrees(np.arccos(np.clip(n @ to_cam, -1, 1)))),
                                         2),
                "v_label_capture_mm_s": round(v_label * 1000, 3),
                "v_tcp_capture_mm_s": round(v_tcp * 1000, 3),
                "v_label_peak_swing_mm_s": round(peak_swing * 1000, 1),
                "still_held": bool(self.cell.attached(self.part)),
                "module_tilt_deg": round(tilt_deg(d, p.body), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--sweep", type=int, default=6, help="samples for the margin sweep")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = InsertionEnv(InsertionConfig(pick_pool=X.POOL))
    pr = Presenter()
    rows, sweep = [], []
    t0 = time.time()
    for i in range(a.n):
        s = unload_sample(env, i)
        if s is None:
            rows.append({"i": i, "skipped": "not cleared"})
            continue
        row = {"i": i, "tester": s["tester"], "tilt_in_hand": s["tilt_in_hand"],
               "err_yaw_deg": s["err_yaw_deg"], "belief_err_deg": round(s["belief_err_deg"], 3)}
        for how, bel in (("truth", None), ("belief", s["bel_R"])):
            pr.setup(s["tester"], s["rel_pos"], s["rel_R"], s["fingers"])
            row[how] = pr.present(bel)
        rows.append(row)
        print(i, s["tester"], row["truth"]["label_seen"], row["belief"]["label_seen"],
              row["truth"]["label_px"], row["belief"]["front_angle_deg"],
              row["truth"]["v_label_capture_mm_s"], f"{time.time() - t0:.0f}s", flush=True)
        if len(sweep) < a.sweep:
            res = {"i": i, "yaw": {}, "depth": {}, "down": {}}
            for deg in (5, 10, 15, 20, 25, 30, 40):
                pr.setup(s["tester"], s["rel_pos"], s["rel_R"], s["fingers"])
                r = pr.present(_rz(np.radians(deg)) @ s["rel_R"])
                res["yaw"][deg] = (r["label_seen_clean"], r["white_clean"], r["front_angle_deg"])
            for mm in (-12, -8, -4, 4, 8, 12):
                # along the finger pads (the module's local y, toward the camera: the fingers
                # close across its local x, the rib's face, and centre it there)
                rp = s["rel_pos"] + s["rel_R"] @ np.array([0.0, -mm / 1000, 0.0])
                pr.setup(s["tester"], rp, s["rel_R"], s["fingers"])
                r = pr.present(None)
                res["depth"][mm] = (r["label_seen_clean"], r["white_clean"], r["label_px"])
            for mm in (3, 6, 9, 12, 15):
                # lower in the hand (along its local -z)
                rp = s["rel_pos"] + s["rel_R"] @ np.array([0.0, 0.0, -mm / 1000])
                pr.setup(s["tester"], rp, s["rel_R"], s["fingers"])
                r = pr.present(None)
                res["down"][mm] = (r["label_seen_clean"], r["white_clean"], r["label_px"])
            sweep.append(res)
            print("sweep", res, flush=True)
    dump(a.out, {"rows": rows, "sweep": sweep})


if __name__ == "__main__":
    main()
