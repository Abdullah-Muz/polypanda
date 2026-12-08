"""DIAGNOSTIC (not a result): a place pilot's checkpoint on training-stream episodes (the env's
own draw from reset seeds 700000+i, hand-offs from the training pool; never an evaluation set),
at the carry start (no curriculum), deterministic and/or stochastic. Per episode: the outcome,
time, tray force, the module's lowest gap over the floor, where it stopped (gap, offset, tilt),
release requests (blocked / taken), the policy's mean release action in the last 20 steps.
usage: uv run python probes/pr1_probe_ckpt.py <run_dir> <steps|final> [--n 30]
       [--stochastic] [--out json] [--where fail_bin] [--flipped yes|no]"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("which")
p.add_argument("--n", type=int, default=30)
p.add_argument("--stochastic", action="store_true")
p.add_argument("--seed0", type=int, default=700000)
p.add_argument("--out")
p.add_argument("--where")
# round 2: only the pool's flipped (rib at pi) hand-offs, or only the others
p.add_argument("--flipped", choices=["yes", "no"])
args = p.parse_args()
options = {}
if args.where:
    options["where"] = args.where
if args.flipped:
    options["flipped"] = args.flipped == "yes"
run = Path(args.run)
if args.which == "final":
    mz, vn = run / "final_model.zip", run / "final_vecnormalize.pkl"
else:
    mz = run / "checkpoints" / f"model_{args.which}_steps.zip"
    vn = run / "checkpoints" / f"model_vecnormalize_{args.which}_steps.pkl"
model = PPO.load(mz, device="cpu")
venv = pickle.load(open(vn, "rb"))
mean, var, eps, clip = venv.obs_rms.mean, venv.obs_rms.var, venv.epsilon, venv.clip_obs
cfg_dict = yaml.safe_load((run / "env_config.yaml").read_text())
from polypanda.config import from_dict  # noqa: E402

env = CellPlaceEnv(from_dict(CellPlaceConfig, cfg_dict).for_evaluation())
torch.manual_seed(0)
rows = []
for i in range(args.n):
    obs, info = env.reset(seed=args.seed0 + i, options=options or None)
    done, k, rel_req, mins, acts = False, 0, 0, 1.0, []
    while not done:
        x = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        a, _ = model.predict(x, deterministic=not args.stochastic)
        with torch.no_grad():
            mu = model.policy.get_distribution(
                torch.as_tensor(x[None])).distribution.mean.numpy()[0]
        acts.append(mu)
        rel_req += int(a[4] > 0)
        obs, r, term, trunc, info = env.step(a)
        if not env.released:
            mins = min(mins, env.seat()["gap"])
        k += 1
        done = term or trunc
    o = info["outcome"] or env.outcome()
    s = env.seat()
    last = np.array(acts[-20:])
    rows.append({"i": i, "where": o["where"], "success": o["success"], "failure": o["failure"],
                 "time_s": o["time_s"], "steps": o["steps"], "peak": o["peak_force"],
                 "min_gap_mm": round(mins * 1000, 2), "end_gap_mm": round(s["gap"] * 1000, 2),
                 "end_offset_mm": round(s["offset"] * 1000, 2), "end_tilt": round(s["tilt"], 2),
                 "release_requests": rel_req, "blocked": o.get("release_blocked"),
                 "camera": o["camera"], "last_mean_action": [round(float(v), 3)
                                                              for v in last.mean(0)]})
    print(json.dumps(rows[-1]), flush=True)
ok = [r for r in rows if r["success"]]
print("SUMMARY", json.dumps({
    "which": args.which, "stochastic": args.stochastic,
    "success": f"{len(ok)}/{len(rows)}",
    "by_where": {w: f"{sum(r['success'] for r in rows if r['where'] == w)}/"
                    f"{sum(r['where'] == w for r in rows)}" for w in sorted({r['where'] for r in rows})},
    "failures": dict(Counter(r["failure"] for r in rows if not r["success"])),
    "time_ok": (np.percentile([r["time_s"] for r in ok], [50, 90, 100]).round(2).tolist()
                if ok else None),
    "force_ok_trays": (np.percentile([r["peak"] for r in ok if r["where"] != "fail_bin"],
                                     [50, 90, 100]).round(1).tolist()
                       if [r for r in ok if r["where"] != "fail_bin"] else None)}))
if args.out:
    json.dump(rows, open(args.out, "w"), indent=1)
