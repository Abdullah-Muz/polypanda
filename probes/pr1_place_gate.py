"""A small reward gate for the place (as v4.1's insertion gate): what simple behaviours score in
the round-1 pilot's env, from the carry start and from curriculum starts. Training-stream
episodes (reset seeds 900000+), never an evaluation set.
usage: uv run python probes/pr1_place_gate.py [--n 8] [--out json]"""
import argparse
import json
import sys
import time

import numpy as np

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=8)
p.add_argument("--config", default="configs/cell_place_r1.yaml")
p.add_argument("--behaviours", nargs="*")
p.add_argument("--starts", nargs="*")
p.add_argument("--out")
args = p.parse_args()

env = CellPlaceEnv(CellPlaceConfig.from_yaml(args.config).for_evaluation())
rng = np.random.default_rng(7)
STD = np.exp([-1.6, -1.6, -1.6, -1.6, -1.0])


def hover(obs, k):
    return np.array([0, 0, 0, 0, -1.0])


def down_hold(obs, k):          # straight down at full step, never release
    a = standin_policy(obs)
    a[4] = -1.0
    return a


def standin(obs, k):            # centre, straight down, release asked every step
    return standin_policy(obs)


def noise(obs, k):              # the untrained policy: mean 0, the round's initial noise
    return np.clip(rng.normal(0, STD), -1, 1)


def noise_down(obs, k):         # noise around a downward push
    return np.clip(standin_policy(obs) * [1, 1, 1, 1, 0] + rng.normal(0, STD), -1, 1)


def slow_down(obs, k):          # centre, down at a third of the step, release asked
    a = standin_policy(obs)
    a[2] = -0.33
    return a


B = {"hover": hover, "down_hold": down_hold, "standin": standin, "slow_down": slow_down,
     "noise": noise, "noise_down": noise_down}
S = {"carry": None, "+50mm": 0.05, "+20mm": 0.02, "+5mm": 0.005, "-4mm": -0.004}
results = {}
for bname in args.behaviours or list(B):
    for sname in args.starts or list(S):
        rows = []
        t0 = time.time()
        for i in range(args.n):
            opts = {} if S[sname] is None else {"start_height": S[sname], "where": "pass_tray"
                                                 if i % 3 else "rework_tray"}
            obs, info = env.reset(seed=900000 + i, options=opts)
            ret, done, k, terms = 0.0, False, 0, {}
            rel_step = None
            while not done:
                obs, r, term, trunc, info = env.step(B[bname](obs, k))
                ret += r
                for n, v in info["reward_terms"].items():
                    terms[n] = terms.get(n, 0.0) + v
                if rel_step is None and info["released"]:
                    rel_step = k
                k += 1
                done = term or trunc
            out = info["outcome"] or {}
            rows.append({"ret": ret, "success": info["is_success"], "failure": info["failure"],
                         "where": out.get("where"), "time_s": out.get("time_s"),
                         "steps": out.get("steps"), "release_step": rel_step,
                         "peak_force": info["stats"].get("peak_force"),
                         "seated": out.get("seated"), "terms": terms})
        ok = [r for r in rows if r["success"]]
        fails = {}
        for r in rows:
            if not r["success"]:
                fails[r["failure"]] = fails.get(r["failure"], 0) + 1
        tsum = {n: round(float(np.mean([r["terms"].get(n, 0.0) for r in rows])), 2)
                for n in sorted({n for r in rows for n in r["terms"]})}
        s = {"ret": round(float(np.mean([r["ret"] for r in rows])), 2),
             "success": f"{len(ok)}/{len(rows)}", "failures": fails,
             "dmg": sum((r["peak_force"] or 0) > 50 for r in rows),
             "force_med": round(float(np.median([r["peak_force"] or 0 for r in rows])), 1),
             "time_ok_med": (round(float(np.median([r["time_s"] for r in ok])), 2)
                             if ok else None),
             "retract_steps_med": (float(np.median([r["steps"] - r["release_step"] - 1
                                                    for r in ok])) if ok else None),
             "terms": tsum, "wall_s": round(time.time() - t0, 1)}
        results[f"{bname}@{sname}"] = s
        print(f"{bname:11s} {sname:6s} {json.dumps(s)}", flush=True)
if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
sys.exit(0)
