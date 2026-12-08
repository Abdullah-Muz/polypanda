"""v4.2 unload round 1: a checkpoint from the reverse curriculum's start heights (diagnosis of the
pilot, docs/v4_2_unload_r1.md section 4). Not an evaluation set.

Episodes from the env's own training-stream draw (`env.reset(seed=s)`, s = 700000 + k), in the
run's env for evaluation (the cell's camera, no curriculum draw), each started at a fixed height
by the curriculum's own start (`options={"start_height": h}`: h < 0 held and pulled -h out of the
seat; h >= 0 the open hand h over the grip point; "carry" the evaluated start). The policy is
deterministic. Per height: successes, failure kinds, grip closures and misses, the episode's
steps, and how close the TCP came to the grip point (the believed module's centre; vertical and
horizontal, mm) before any grasp.

  .venv/bin/python probes/ur1_start_probe.py <run>@<which> [<run>@<which> ...] --n 20 --out <json>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unload_policy_dev import load_policy  # noqa: E402
from evaluate_v42_dev_scripts import dump, git_head  # noqa: E402

HEIGHTS = (-0.015, -0.005, 0.0, 0.01, 0.025, 0.05, 0.1, None)
SEED0 = 700000


def episode(env, act, seed: int, h, tester=None) -> dict:
    opts = {} if h is None else {"start_height": h}
    if tester:
        opts["tester"] = tester
    obs, _ = env.reset(seed=seed, options=opts)
    tcp = env.arm.tcp_site
    dz_min, dxy_at = np.inf, None
    trace = []                  # every 10 steps: the TCP and the hand target from the grip point
    #                             in the grasp frame (mm), the hand's yaw from the commanded (deg)
    while True:
        rel = env.data.site_xpos[tcp] - env.origin
        if not env.held and rel[2] < dz_min:
            dz_min, dxy_at = float(rel[2]), float(np.hypot(rel[0], rel[1]))
        if env.steps % 10 == 0:
            trace.append([int(env.steps),
                          *[round(float(x) * 1000, 1) for x in env.to_frame(rel)],
                          *[round(float(x) * 1000, 1)
                            for x in env.to_frame(env.target - env.origin)],
                          round(float(np.degrees(env.hand_yaw() - env.yaw_cmd)), 1)])
        obs, _, term, trunc, info = env.step(act(obs))
        if term or trunc:
            break
    out = info.get("outcome") or env.outcome()
    return {"success": out["success"], "failure": out["failure"], "steps": out["steps"],
            "tester": env.tester, "grip_closes": out["grip_closes"], "missed": out["missed"],
            "grasps": out["grasps"], "peak_force": out["peak_force"],
            "box_clips": out.get("box_clips"),
            "tcp_lowest_over_grip_mm": None if dz_min == np.inf else round(dz_min * 1000, 1),
            "tcp_xy_off_there_mm": None if dxy_at is None else round(dxy_at * 1000, 1),
            "trace_step_tcp_xyz_target_xyz_yawerr": trace}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tester", default=None, help="TA, TB or TC only (default: the draw's)")
    ap.add_argument("--heights", default=None,
                    help="comma-separated mm, or 'carry' (default: -15,-5,0,10,25,50,100,carry)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    torch.set_num_threads(1)
    res = {}
    for spec in a.runs:
        run, _, which = spec.partition("@")
        run = Path(run)
        cfg = from_dict(CellUnloadConfig,
                        yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
        env = CellUnloadEnv(cfg)
        act = load_policy(run, which or "final")
        per = {}
        heights = HEIGHTS if a.heights is None else tuple(
            None if x == "carry" else float(x) / 1000 for x in a.heights.split(","))
        for h in heights:
            rows = [episode(env, act, SEED0 + k, h, a.tester) for k in range(a.n)]
            fails: dict = {}
            for r in rows:
                if r["failure"]:
                    fails[r["failure"]] = fails.get(r["failure"], 0) + 1
            med = lambda k: float(np.median([r[k] for r in rows if r[k] is not None]))  # noqa
            key = "carry" if h is None else f"{h * 1000:g}mm"
            per[key] = {"success": sum(r["success"] for r in rows), "n": a.n, "failures": fails,
                        "steps_median": med("steps"), "grip_closes_median": med("grip_closes"),
                        "missed_total": sum(r["missed"] for r in rows),
                        "tcp_lowest_over_grip_mm_median": (med("tcp_lowest_over_grip_mm")
                                                           if h is None or h >= 0 else None),
                        "rows": rows}
            print(spec, key, per[key]["success"], fails, per[key]["steps_median"],
                  per[key]["grip_closes_median"], per[key]["tcp_lowest_over_grip_mm_median"],
                  flush=True)
        env.close()
        res[spec] = per
    dump(a.out, {"what": "unload r1 pilot: checkpoints from the curriculum's start heights "
                         f"(training-stream reset seeds {SEED0}+, not an evaluation set)",
                 "git": git_head(), "n": a.n, "tester": a.tester, "results": res})


if __name__ == "__main__":
    main()
