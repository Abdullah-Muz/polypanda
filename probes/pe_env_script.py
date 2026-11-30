"""v4.2 the place env (environments/cell_place.py): the fair scripted place run inside the env
(evaluation/cell_place.run_script, FAIR: the guarded descent + the check-and-retry with the tray
camera's check), judged by the env, and the cell's own judgement of the same end state
(cell_agrees). Also the env's speed: a stand-in policy's steps and the resets.

Episodes: the env's own draw from a fresh stream [SEED, i, 0] (not an evaluation set), the target
cycling through the 8 PASS pockets, the 4 REWORK pockets and the FAIL bin (13 targets); the
sensors' noise seeded NOISE + i. `--nominal`: the trays at their nominal pose (the cell's: the
cell's in-pocket rule reads the nominal tray, so the judgements are comparable); without it, the
env's tray pose error as drawn.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy
from polypanda.evaluation.cell_place import FAIR, cell_agrees, run_policy, run_script

SEED = 20261225
NOISE = 9_100_000
TARGETS = [("pass_tray", k) for k in range(8)] + [("rework_tray", k) for k in range(4)] + [
    ("fail_bin", None)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=104)
    ap.add_argument("--nominal", action="store_true")
    ap.add_argument("--policy-steps", type=int, default=0,
                    help="also time this many stand-in policy episodes")
    ap.add_argument("--fast", action="store_true",
                    help="the speed-matched scripts (docs/v4_2_fair_baselines.md)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = CellPlaceConfig().for_evaluation()
    if a.fast:
        from dataclasses import replace
        cfg = replace(cfg, fast_scripts=True)
    env = CellPlaceEnv(cfg)
    rows, t0 = [], time.time()
    resets = []
    for i in range(a.n):
        where, pocket = TARGETS[i % len(TARGETS)]
        ep = env.draw_episode(np.random.default_rng([SEED, i, 0]), where, pocket)
        if a.nominal:
            ep["tray"] = {"offset": [0.0, 0.0], "turn": 0.0}
        t1 = time.perf_counter()
        env.reset(seed=NOISE + i, options={"episode": ep})
        resets.append(time.perf_counter() - t1)
        out = run_script(env, FAIR)
        mine, cell = cell_agrees(env)
        s = out["script"]
        rows.append({"i": i, "where": where, "pocket": pocket,
                     "neighbours": len(ep["neighbours"]), "success": out["success"],
                     "failure": out["failure"], "seated": out["seated"],
                     "time_s": out["time_s"], "peak_force": out["peak_force"],
                     "knocked": out["knocked"], "retries": s.get("retries"),
                     "stops": s.get("stops"), "seen": s.get("seen"),
                     "env_in_place": mine, "cell_in_place": cell})
        print(i, where, pocket, out["success"], out["failure"], out["time_s"],
              out["peak_force"], s.get("retries"), mine, cell, f"{time.time() - t0:.0f}s",
              flush=True)
    timing = {"reset_s_median": float(np.median(resets))}
    if a.policy_steps:
        steps, wall = 0, 0.0
        for j in range(a.policy_steps):
            ep = env.draw_episode(np.random.default_rng([SEED, 10_000 + j, 0]))
            env.reset(seed=NOISE + 10_000 + j, options={"episode": ep})
            t1 = time.perf_counter()
            out = run_policy(env, standin_policy)
            wall += time.perf_counter() - t1
            steps += out["steps"]
        timing |= {"policy_steps": steps, "policy_wall_s": round(wall, 2),
                   "ms_per_step": round(1000 * wall / max(steps, 1), 2)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"seed": SEED, "nominal": a.nominal, "fast": a.fast,
                                      "fair": dict(
        FAIR.__dict__), "timing": timing, "rows": rows}, indent=1, default=float))
    ok = sum(r["success"] for r in rows)
    agree = sum(r["env_in_place"] == r["cell_in_place"] for r in rows)
    print(f"script success {ok}/{len(rows)}; env and cell agree {agree}/{len(rows)}; {timing}")


if __name__ == "__main__":
    main()
