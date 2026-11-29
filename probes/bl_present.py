"""v4.2 fair baselines: the presentation to the vision camera (TestCellController.present) under
realistic sensing (docs/v4_2_baselines.md, section 5).

Per sample: a real unload from bl_chain.py's episodes (`--chain`, run with `--state`: the
compliant pull aimed at the camera's estimate of the seated module, the weld engaged with
`--torquescale`), which leaves the module's actual pose in the hand and the cell's belief of it
(its grasp's: control/sensing.in_hand_from_grasp). In the dressed test cell (planned testers, the
vision station's camera and lights; MUJOCO_GL=egl), the robot at the tester's rail stop in the
carry posture facing it, the module in the hand at its actual pose (the weld as the unload left
it), then `present` with sensing "realistic" (the wrist turn from the belief) and, beside it,
"truth" (v4.1's: the simulator's). Then `look("vision")` with the cell's imaging noise, and a clean
image: the label seen (the cell's inspection rule)? The presentation's time (from the tester's
stop: the drive to the vision stop, the swing and wrist turn, the settle) and the label's speed at
the capture.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from bl_common import dump
from pr_present import Presenter, mat_quat

from polypanda.control.sensing import InHand
from polypanda.control.test_cell import TestCellController
from polypanda.environments.grasp import GRIPPER_CLOSED
from polypanda.perception.inspection import ImagingNoise, inspect
from polypanda.simulation.test_cell import TestCell, cell_config, planned_testers


class StiffPresenter(Presenter):
    def __init__(self, torquescale: float) -> None:
        self.cell = TestCell.build(cell_config(testers=planned_testers(),
                                               grasp_torquescale=torquescale))
        self.ctls = {s: TestCellController(self.cell, door="line_camera", seed=0, sensing=s)
                     for s in ("truth", "realistic")}
        self.ctl = self.ctls["truth"]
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

    def setup_state(self, tester: str, s: dict) -> None:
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
        for a, x in zip(self.fq, s["fingers"], strict=True):
            d.qpos[a] = x
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        Rh = d.xmat[self.hand].reshape(3, 3)
        d.qpos[p.qpos:p.qpos + 3] = d.xpos[self.hand] + Rh @ np.asarray(s["rel_pos"])
        d.qpos[p.qpos + 3:p.qpos + 7] = mat_quat(Rh @ np.asarray(s["rel_R"]))
        m.eq_data[self.weld, :11] = s["weld"]          # the weld as the unload engaged it
        d.eq_active[self.weld] = 1
        mujoco.mj_forward(m, d)
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_CLOSED
        d.ctrl[ctl.arm.arm_actuators] = q
        d.ctrl[ctl.arm.gripper_actuator] = GRIPPER_CLOSED
        ctl.step(10)

    def run(self, tester: str, s: dict, sensing: str) -> dict:
        self.ctl = self.ctls[sensing]
        self.setup_state(tester, s)
        ctl = self.ctl
        ctl.in_hand[self.part.body] = InHand(np.asarray(s["belief_offset"]), s["belief_rib"])
        d = self.cell.data
        t0 = float(d.time)
        tick = ctl.on_step
        peak = [0.0]

        def sample():
            tick()
            peak[0] = max(peak[0], self.label_speed()[0])
        ctl.on_step = sample
        try:
            turn, held = ctl.present(self.part)
        finally:
            ctl.on_step = tick
        t1 = float(d.time)
        v_label, v_tcp = self.label_speed()
        noisy = ctl.look("vision")
        clean = inspect(ImagingNoise.none().apply(self.cell.camera_image("vision"), None))
        c, n = self.label()
        cam_pos = np.asarray(self.cam.pos)
        to_cam = (cam_pos - c) / np.linalg.norm(cam_pos - c)
        return {"label_seen": bool(noisy.label), "white": round(noisy.white, 4),
                "label_seen_clean": bool(clean.label), "white_clean": round(clean.white, 4),
                "defect": bool(noisy.defect), "front_held": bool(held),
                "wrist_turn_deg": round(float(np.degrees(turn)), 2),
                "front_angle_deg": round(float(np.degrees(np.arccos(np.clip(n @ to_cam, -1, 1)))),
                                         2),
                "time_s": round(t1 - t0, 2),
                "v_label_capture_mm_s": round(v_label * 1000, 3),
                "v_label_peak_mm_s": round(peak[0] * 1000, 1),
                "still_held": bool(self.cell.attached(self.part))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--torquescale", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows_in = [r for p in a.chain for r in json.loads(Path(p).read_text())["rows"]
               if "state" in r and r["unload"]["cleared"]
               and r["state"]["belief_offset"] is not None]
    pr = StiffPresenter(a.torquescale)
    rows, t0 = [], time.time()
    for r in rows_in[:a.n]:
        row = {"i": r["i"], "tester": r["tester"]}
        for how in ("realistic", "truth"):
            row[how] = pr.run(r["tester"], r["state"], how)
        rows.append(row)
        print(r["i"], r["tester"], row["realistic"]["label_seen"], row["truth"]["label_seen"],
              row["realistic"]["time_s"], row["realistic"]["wrist_turn_deg"],
              row["truth"]["wrist_turn_deg"], f"{time.time() - t0:.0f}s", flush=True)
    pr.cell.close()
    dump(a.out, {"torquescale": a.torquescale, "rows": rows})


if __name__ == "__main__":
    main()
