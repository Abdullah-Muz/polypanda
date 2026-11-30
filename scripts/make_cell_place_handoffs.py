"""v4.2: a pool of the place skill's hand-offs from the cell's real states
(environments/cell_place.py, CellPlaceConfig.variation.handoff_pool; docs/v4_2_place_env.md).

Each hand-off is what the cell hands to the place slot after the unload, the vision station and
the drive: per i, from the stream [seed, i, k]:
1. **the unload** (docs/v4_2_baselines.md's chain, probes/bl_chain.unload): an InsertionEnv episode
   (k = 0: tester A, B or C, moved and turned, its nest), the module seated in its nest and
   released (k = 1), unloaded by the compliant pull aimed at the camera's estimate of it (k = 2),
   every grasp at torque scale 5; the cell's belief of its place in the hand is the grip's
   (control/sensing.in_hand_from_grasp);
2. **the presentation**: in the place env's own scene (the test cell with real pockets), the robot
   at the tester's rail stop in the carry posture facing it, the module in the hand at its actual
   pose (the weld as the unload engaged it), then TestCellController.present with realistic
   sensing (the wrist turned from the belief) under the proposed speed limits.
Stored: the arm's joints and command after the presentation, the fingers, the module's pose in
the hand, the weld, the belief. The place env drives the rail to the target's stop (and, for the
FAIL bin, swings the base as the cell's go_station does) at reset.

Usage (the training pool; its own stream, apart from every evaluation set's), in two parts:
  uv run python scripts/make_cell_place_handoffs.py --seed 20261220 --start 0 --n 300 \\
      --out part1.json      (and --start 300 --n 300 --out part2.json)
  uv run python scripts/make_cell_place_handoffs.py --merge part1.json part2.json \\
      --out data/handoff/cell_place_handoffs_train_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))

import bl_chain  # noqa: E402
from bl_common import BeliefRecorder, make_env  # noqa: E402

from polypanda.control.sensing import InHand  # noqa: E402
from polypanda.control.speed_limit import SpeedLimitConfig  # noqa: E402
from polypanda.control.test_cell import TestCellController  # noqa: E402
from polypanda.environments.cell_place import CellPlaceConfig, scene_config  # noqa: E402
from polypanda.environments.grasp import GRIPPER_CLOSED  # noqa: E402
from polypanda.simulation.test_cell import STOPS, TestCell  # noqa: E402


def _quat(R) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return [float(x) for x in q]


class Presenter:
    """The place env's scene and a TestCellController with realistic sensing on it."""

    def __init__(self) -> None:
        self.cell = TestCell.build(scene_config(CellPlaceConfig()))
        self.ctl = TestCellController(self.cell, door="line_camera", seed=0,
                                      sensing="realistic", speed_limit=SpeedLimitConfig.proposed())
        m = self.cell.model
        self.part = self.cell.cubes[0]
        self.hand = m.body("hand").id
        self.weld = m.equality("assist0").id
        self.fq = [int(m.joint(f"finger_joint{k}").qposadr[0]) for k in (1, 2)]

    def handoff(self, tester: str, s: dict) -> dict:
        cell, ctl, m, d, p = self.cell, self.ctl, self.cell.model, self.cell.data, self.part
        cell.reset_shift([])
        stop, angle = STOPS[tester], -90.0
        d.qpos[cell.rail.joint_qpos] = stop
        d.ctrl[cell.rail.actuator] = stop
        q = ctl.carry.copy()
        q[0] += np.radians(angle)
        d.qpos[ctl.arm.arm_qpos] = q
        for a, x in zip(self.fq, s["fingers"], strict=True):
            d.qpos[a] = x
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        Rh = d.xmat[self.hand].reshape(3, 3)
        d.qpos[p.qpos:p.qpos + 3] = d.xpos[self.hand] + Rh @ np.asarray(s["rel_pos"])
        d.qpos[p.qpos + 3:p.qpos + 7] = _quat(Rh @ np.asarray(s["rel_R"]))
        m.eq_data[self.weld, :11] = s["weld"]
        d.eq_active[self.weld] = 1
        mujoco.mj_forward(m, d)
        ctl.q_cmd, ctl.grip = q.copy(), GRIPPER_CLOSED
        d.ctrl[ctl.arm.arm_actuators] = q
        d.ctrl[ctl.arm.gripper_actuator] = GRIPPER_CLOSED
        if ctl.governor is not None:
            ctl.governor.reset(q)
        ctl.step(10)
        ctl.in_hand = {p.body: InHand(np.asarray(s["belief_offset"]), s["belief_rib"])}
        turn, held = ctl.present(p)
        if not cell.attached(p):
            raise RuntimeError("the module fell out of the hand in the presentation")
        Rh = d.xmat[self.hand].reshape(3, 3)
        return {"arm_q": [float(x) for x in d.qpos[ctl.arm.arm_qpos]],
                "q_cmd": [float(x) for x in ctl.q_cmd],
                "fingers": [float(d.qpos[a]) for a in self.fq],
                "rel_pos": [float(x) for x in Rh.T @ (d.xpos[p.body] - d.xpos[self.hand])],
                "rel_quat": _quat(Rh.T @ d.xmat[p.body].reshape(3, 3)),
                "weld": [float(x) for x in m.eq_data[self.weld][:11]],
                "belief_offset": [float(x) for x in s["belief_offset"]],
                "belief_rib": float(s["belief_rib"]),
                "present_turn_deg": round(float(np.degrees(turn)), 3), "front_held": bool(held)}


def merge(parts: list[Path], out: Path) -> None:
    """Parts written by --start/--n runs of the same seed, joined in order."""
    data = [json.loads(p.read_text()) for p in parts]
    if len({d["seed"] for d in data}) != 1:
        raise ValueError("the parts are from different seeds")
    data.sort(key=lambda d: d["start"])
    handoffs = [h for d in data for h in d["handoffs"]]
    skipped = [i for d in data for i in d["skipped"]]
    digest = hashlib.sha256(json.dumps(handoffs, sort_keys=True).encode()).hexdigest()[:12]
    out.write_text(json.dumps({"seed": data[0]["seed"], "start": data[0]["start"],
                               "n": sum(d["n"] for d in data), "skipped": skipped,
                               "digest": digest, "handoffs": handoffs}, indent=1))
    print(f"{len(handoffs)} hand-offs, digest {digest}: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merge", type=Path, nargs="+", help="join these parts into --out")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.out)
        return
    bl_chain.SEED_CHAIN = a.seed            # (bl_chain.unload draws from [SEED_CHAIN, i, k])
    env = make_env(5.0)
    rec = BeliefRecorder(env.ctl)
    m, d = env.model, env.data
    pr = Presenter()
    out, skipped, t0 = [], [], time.time()
    for i in range(a.start, a.start + a.n):
        ep = env.draw_episode(np.random.default_rng([a.seed, i, 0]))
        un = bl_chain.unload(env, ep, i, "compliant", rec)
        belief = rec.last
        if not (un["cleared"] and belief is not None):
            skipped.append(i)
            continue
        hand = m.body("hand").id
        Rh = d.xmat[hand].reshape(3, 3)
        s = {"rel_pos": (Rh.T @ (d.xpos[env.part.body] - d.xpos[hand])).tolist(),
             "rel_R": (Rh.T @ d.xmat[env.part.body].reshape(3, 3)).tolist(),
             "fingers": [float(d.qpos[q]) for q in env._finger_qpos],
             "weld": [float(x) for x in m.eq_data[env._weld][:11]],
             "belief_offset": belief.offset.tolist(), "belief_rib": belief.rib}
        h = pr.handoff(ep["tester"], s)
        out.append({"i": i, "tester": ep["tester"], "unload_peak_force": un["peak_force"],
                    "unload_tilt_in_hand_deg": un["tilt_in_hand_1s_deg"],
                    "belief_err_mm": un["belief_err_mm"], **h})
        print(i, ep["tester"], h["present_turn_deg"], un["belief_err_mm"],
              f"{time.time() - t0:.0f}s", flush=True)
    digest = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:12]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"seed": a.seed, "start": a.start, "n": a.n,
                                 "skipped": skipped, "digest": digest, "handoffs": out},
                                indent=1))
    print(f"{len(out)} hand-offs, {len(skipped)} skipped, digest {digest}: {a.out}")


if __name__ == "__main__":
    main()
