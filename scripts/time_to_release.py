"""Secondary measure agreed on 2026-11-26 (docs/v4_1_targets.md): time until RELEASE (the
insertion without the shared retract), on insertion_dev_v1 (the development set: the final set
is run once only). For each actor, the simulated time from the episode's start to the first
control step at which the module is no longer held. Learned policies run exactly as evaluated
(policy_env_config, deterministic, the evaluator's reset seeds); the scripts through run_script.

Usage: time_to_release.py <actor> [jobs]
    actor = run:runs/insertion_ppo_r2_seedS | search | straight_down
Writes results/v4/insertion/time_to_release/<name>.json."""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ACTOR = sys.argv[1]
JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SET = "eval_sets/insertion_dev_v1.json"
OUT = "results/v4/insertion/time_to_release"


def chunk(idx):
    import torch
    torch.set_num_threads(1)
    from polypanda.environments.insertion import InsertionEnv
    from polypanda.evaluation.insertion import NOISE_SEED, policy_env_config, run_policy, run_script
    episodes = json.load(open(SET))["episodes"]
    if ACTOR.startswith("run:"):
        from polypanda.evaluation.policies import load_run_policy
        run = ACTOR[4:]
        env = InsertionEnv(policy_env_config(run))
        act = load_run_policy(f"{run}@final")
    else:
        env, act = InsertionEnv(), None
    out = []
    for i in idx:
        env.reset(seed=NOISE_SEED + i, options={"episode": episodes[i]})
        t0 = float(env.data.time)
        rel = {"t": None}
        h = env.ctl.control_hook

        def hook(h=h, rel=rel, t0=t0):
            if h is not None:
                h()
            if rel["t"] is None and not env.line.attached(env.part):
                rel["t"] = float(env.data.time) - t0
        env.ctl.control_hook = hook
        o = run_script(env, ACTOR) if act is None else run_policy(env, act)
        out.append({"index": i, "success": bool(o["success"]), "time_s": o.get("time_s"),
                    "release_s": None if rel["t"] is None else round(rel["t"], 3)})
    return out


if __name__ == "__main__":
    n = len(json.load(open(SET))["episodes"])
    parts = [list(range(k, n, JOBS)) for k in range(JOBS)]
    with Pool(JOBS) as p:
        rows = sorted((r for rs in p.map(chunk, parts) for r in rs), key=lambda r: r["index"])
    ok = [r for r in rows if r["success"] and r["release_s"] is not None]
    name = ACTOR.replace("run:runs/", "").replace("/", "_")
    os.makedirs(OUT, exist_ok=True)
    summary = {
        "actor": ACTOR, "set": "insertion_dev_v1", "n": len(rows),
        "success": sum(r["success"] for r in rows),
        "release_s_median_successes":
            float(np.median([r["release_s"] for r in ok])) if ok else None,
        "time_s_median_successes": float(np.median([r["time_s"] for r in ok])) if ok else None,
    }
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print(json.dumps(summary))
