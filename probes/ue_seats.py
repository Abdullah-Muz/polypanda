"""v4.2 unload env (docs/v4_2_unload_env.md, section 6): where the fair cell's insertions leave a
module in its nest, against the unload env's seated-start draw (uniform +-0.8 x the clearance per
nest axis, the fair baselines' probes/pr_extract.seated_start).

Per episode i of a fresh stream ([seed, i, 0]: InsertionEnv's distribution, the grasp from the
insertion's training pick pool, the stiffer grasp at torque scale 5), the insertion is run by
`--who`: the frozen search (the fully scripted fair cell's insertion, evaluation/insertion
.run_script) or the locked learned insertion (the v4.2 cell's, `insertion_ppo_r2_seed0@final`,
deterministic, in its own evaluated env). After it (released, the hand up), the module's pose in
the true nest's frame is recorded: its offset along each nest axis as a share of the clearance,
its gap over the floor, its tilt and its key error. Not an evaluation set: a stream of its own.

  uv run python probes/ue_seats.py --who search --n 60 --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from polypanda.environments.insertion import InsertionConfig, InsertionEnv  # noqa: E402
from polypanda.evaluation.insertion import (  # noqa: E402
    policy_env_config,
    run_policy,
    run_script,
)

POOL = "data/handoff/insertion_picks_train_v1.json"
SEED = 20261263            # a stream of its own (not an evaluation set's)
RUN = "runs/insertion_ppo_r2_seed0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", choices=("search", "learned"), required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.who == "learned":
        from polypanda.evaluation.policies import load_run_policy
        cfg = replace(policy_env_config(RUN), pick_pool=POOL)
        act = load_run_policy(f"{RUN}@final", deterministic=True)
    else:
        cfg, act = InsertionConfig(pick_pool=POOL), None
    env = InsertionEnv(cfg)
    env.line.config = replace(env.line.config, grasp_torquescale=5.0)
    rows, t0 = [], time.time()
    for i in range(a.n):
        ep = env.draw_episode(np.random.default_rng([a.seed, i, 0]))
        env.reset(seed=a.seed + i, options={"episode": ep})
        out = run_script(env, "search") if act is None else run_policy(env, act)
        env.ctl.step(20)                        # 1 s at rest
        origin, R = env.nest_frame()
        p = env.part
        rel = R.T @ (env.data.xpos[p.body] - origin)
        s = env.seat()
        rows.append({"i": i, "tester": ep["tester"], "clearance_mm": ep["clearance"] * 1000,
                     "success": out["success"], "seated": s["seated"],
                     "share": [float(x / ep["clearance"]) for x in rel[:2]],
                     "gap_mm": round(s["gap"] * 1000, 4), "tilt_deg": round(s["tilt"], 4),
                     "key_error_deg": s["key_error"]})
        print(i, ep["tester"], out["success"], np.round(rows[-1]["share"], 3),
              f"{time.time() - t0:.0f}s", flush=True)
    seated = [r for r in rows if r["seated"]]
    share = np.array([r["share"] for r in seated]) if seated else np.zeros((0, 2))
    summ = {"who": a.who, "n": len(rows), "seated": len(seated),
            "share_abs_median": float(np.median(np.abs(share))) if len(share) else None,
            "share_abs_p90": float(np.percentile(np.abs(share), 90)) if len(share) else None,
            "share_abs_max": float(np.abs(share).max()) if len(share) else None,
            "beyond_0.8": int((np.abs(share) > 0.8).any(axis=1).sum()) if len(share) else 0,
            "tilt_max": max((r["tilt_deg"] for r in seated), default=None),
            "gap_max_mm": max((r["gap_mm"] for r in seated), default=None)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
