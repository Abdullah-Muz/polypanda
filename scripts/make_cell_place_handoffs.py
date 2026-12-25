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

`--fast` (v4.2, docs/v4_2_fair_baselines.md; the fair cell's upstream, docs/v4_2_targets.md
section 4.1): the **speed-matched** scripts as the fair cell runs them. The unload runs under the
shared speed limits with the speed-matched moves (probes/fs_common.limited with
control/fast_scripts.FastScripts(), as probes/fs_chain.py measured the baselines), and the
presentation is TestCellController(fast_scripts=True) followed by the cell's capture wait (the
image waits until the hand is under the capture limit: TestCellController.inspect_visual's
order). Realistic sensing and torque scale 5 as without it. Without `--fast` the pool is phase 1's
(cell_place_handoffs_train_v1.json), bit for bit.

Usage (the training pool; its own stream, apart from every evaluation set's), in two parts:
  uv run python scripts/make_cell_place_handoffs.py --seed 20261220 --start 0 --n 300 \\
      --out part1.json      (and --start 300 --n 300 --out part2.json)
  uv run python scripts/make_cell_place_handoffs.py --merge part1.json part2.json \\
      --out data/handoff/cell_place_handoffs_train_v1.json
The speed-matched pools (docs/v4_2_targets.md section 4.1): the same with `--fast` on every part,
  training: --seed 20261220, 600 -> data/handoff/cell_place_handoffs_train_v2.json
  place_dev_v1: --seed 20261221, 300; place_final_v1: --seed 20261222, 600;
  place_stretch_v1: --seed 20261223, 300
  -> data/handoff/cell_place_handoffs_{dev,final,stretch}_v1.json

v4.4 (v44-tools10; docs/v4_4_preregistration.md section 6): the v4.4 place sets' scripted hand-off
streams (`place_{dev,final,stretch}_v2`'s "new scripted hand-off stream", the off-centre sets'
grid base "<set>/grid") are built here, on the stream's derived seed
(`scripts/draw_v44_sets.py <set> --handoff-seed`; polypanda.evaluation.v44_sets.handoff_seeds). A
--seed that is a v4.4 set's derived seed is refused, before any physics, unless:
- the pre-registration at HEAD is the approved one (v44_sets.prereg_problems);
- the user's GO line "draw <40-hex commit>" (HEAD or an ancestor) is in ~/scratch/logs/v44/GO_V44
  (runbook G2, the sets' GO; read here, never written);
- section 6 gives the set the code's seed (the derived seed is the set seed's);
- it runs with --fast (v44_sets.check_handoff_pool takes only the speed-matched upstream).
Any other seed v44_seeds reserves for v4.4 (its reset-seed ranges, the v4.4 set seeds
20261290-20261299) is refused. Every other seed (v4.2's pools above, a v4.4 rehearsal's derived
seed from a throwaway set seed) runs as before, and its output is as before. A v4.4 set's parts
record `v44_set` (merged only with parts of the same set).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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
from polypanda.evaluation import v44_seeds as vss  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402
from polypanda.simulation.test_cell import STOPS, TestCell  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()   # v4.4's GO file (read, never written)
V44_GO_KEY = "draw"                                          # runbook G2: the sets' GO


def prereg_at_head(root: Path = ROOT) -> str:
    """The pre-registration at HEAD, "" if there is none."""
    r = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{vs.PREREG}"],
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def v44_problems(seed, fast: bool, *, go: Path = GO_FILE, root: Path = ROOT,
                 text: str | None = None) -> tuple[str | None, list[str]]:
    """(the v4.4 set whose scripted hand-off stream --seed is, None if none; why it may not be
    built now, empty if it may). A v4.4 set's stream: the approved text at HEAD and the GO line
    "draw <commit>" (v44_sets.approved_go_problems, the v4.4 drawing tools' guard), section 6's
    seed for the set, --fast. Any other seed: refused only if v44_seeds reserves it for v4.4 or
    it is a v4.4 set seed; v4.2's pools and rehearsals run as before."""
    name = vs.handoff_owner(seed)
    if name is None:
        if seed is None:
            return None, []
        why = vss.reserved_by(int(seed))
        if int(seed) in {s.seed for s in vs.SETS.values()} | {vs.RESERVE_SEED}:
            return None, [f"seed {seed} is a v4.4 set seed (section 6); a set's hand-off stream "
                          "is built on its derived seed (draw_v44_sets.py <set> --handoff-seed)"]
        if why is not None and why.startswith("v4.4"):
            return None, [f"seed {seed} is reserved: {why}"]
        return None, []
    text = prereg_at_head(root) if text is None else text
    bad = vs.approved_go_problems(text, Path(go), V44_GO_KEY, root)
    if text:
        try:
            bad += vs.spec_problems(text, name)
        except ValueError as e:
            bad.append(str(e))
    if not fast:
        bad.append(f"{name}'s hand-offs are the speed-matched upstream's: --fast (section 6)")
    return name, bad


def _quat(R) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return [float(x) for x in q]


class Presenter:
    """The place env's scene and a TestCellController with realistic sensing on it (`fast`: the
    speed-matched presentation, then the cell's capture wait)."""

    def __init__(self, fast: bool = False) -> None:
        self.fast = bool(fast)
        self.cell = TestCell.build(scene_config(CellPlaceConfig()))
        self.ctl = TestCellController(self.cell, door="line_camera", seed=0,
                                      sensing="realistic", speed_limit=SpeedLimitConfig.proposed(),
                                      fast_scripts=self.fast)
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
        extra = {}
        if self.fast:                   # (the cell's order: the presentation, the capture wait)
            extra["capture_wait_s"] = ctl.capture_wait()
        if not cell.attached(p):
            raise RuntimeError("the module fell out of the hand in the presentation")
        Rh = d.xmat[self.hand].reshape(3, 3)
        return {**extra, "arm_q": [float(x) for x in d.qpos[ctl.arm.arm_qpos]],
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
    if len({d.get("fast", False) for d in data}) != 1:
        raise ValueError("the parts mix --fast and phase 1's scripts")
    if len({d.get("v44_set") for d in data}) != 1:
        raise ValueError("the parts are from different v4.4 sets' streams")
    data.sort(key=lambda d: d["start"])
    handoffs = [h for d in data for h in d["handoffs"]]
    skipped = [i for d in data for i in d["skipped"]]
    digest = digest_of(handoffs)
    head = {"seed": data[0]["seed"], "start": data[0]["start"]}
    if data[0].get("fast"):
        head |= {"fast": True, "how": data[0]["how"]}
    if data[0].get("v44_set"):
        head |= {"v44_set": data[0]["v44_set"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**head, "n": sum(d["n"] for d in data), "skipped": skipped,
                               "digest": digest, "handoffs": handoffs}, indent=1))
    print(f"{len(handoffs)} hand-offs, digest {digest}: {out}")


def digest_of(handoffs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(handoffs, sort_keys=True).encode()).hexdigest()[:12]


FAST_HOW = ("the speed-matched scripts (docs/v4_2_fair_baselines.md): the compliant camera-aimed "
            "unload under the proposed speed limits with FastScripts() (probes/fs_common.limited), "
            "the presentation by TestCellController(fast_scripts=True) then its capture wait; "
            "realistic sensing, grasp torque scale 5")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merge", type=Path, nargs="+", help="join these parts into --out")
    ap.add_argument("--fast", action="store_true",
                    help="the speed-matched unload and presentation (the fair cell's upstream)")
    ap.add_argument("--go", type=Path, default=GO_FILE,
                    help="v4.4's GO file (a v4.4 set's stream needs its 'draw <commit>' line)")
    a = ap.parse_args(argv)
    if a.merge:
        merge(a.merge, a.out)
        return
    v44_set, bad = v44_problems(a.seed, a.fast, go=a.go)
    if v44_set is not None:                # one job, under the machine's slot (S5 v44-code5)
        bad += vr.under_slot_problems(what=f"{v44_set}'s hand-off stream")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad), flush=True)
        raise SystemExit(2)
    bl_chain.SEED_CHAIN = a.seed           # (bl_chain.unload draws from [SEED_CHAIN, i, k])
    env = make_env(5.0)
    rec = BeliefRecorder(env.ctl)
    m, d = env.model, env.data
    pr = Presenter(fast=a.fast)
    out, skipped, t0 = [], [], time.time()
    for i in range(a.start, a.start + a.n):
        ep = env.draw_episode(np.random.default_rng([a.seed, i, 0]))
        if a.fast:
            # as probes/fs_chain.py runs the baselines: the seated start (the scene's set-up,
            # not governed), then the unload alone under the limits, speed-matched
            import fs_chain
            from fs_common import limited
            from pr_extract import seated_start

            from polypanda.control.fast_scripts import FastScripts
            seated_start(env, ep, np.random.default_rng([a.seed, i, 1]))
            with limited(env.ctl, FastScripts()):
                un = fs_chain._unload(env, ep, i, rec)
        else:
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
        if a.fast:
            h = {"unload_time_s": un["time_unload_s"], **h}
        out.append({"i": i, "tester": ep["tester"], "unload_peak_force": un["peak_force"],
                    "unload_tilt_in_hand_deg": un["tilt_in_hand_1s_deg"],
                    "belief_err_mm": un["belief_err_mm"], **h})
        print(i, ep["tester"], h["present_turn_deg"], un["belief_err_mm"],
              f"{time.time() - t0:.0f}s", flush=True)
    digest = digest_of(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    head = {"seed": a.seed, "start": a.start}
    if a.fast:
        head |= {"fast": True, "how": FAST_HOW}
    if v44_set:
        head |= {"v44_set": v44_set}
    a.out.write_text(json.dumps({**head, "n": a.n,
                                 "skipped": skipped, "digest": digest, "handoffs": out},
                                indent=1))
    print(f"{len(out)} hand-offs, {len(skipped)} skipped, digest {digest}: {a.out}")


if __name__ == "__main__":
    main()
