"""DIAGNOSTIC (not a result): the place env's built-in release-and-retract runs at the cell's
phase-1 pace (ScriptedCell.vertical outside any job scope), while the speed-matched fair script's
rise is speed-matched (inside ctl.moving("place")). How much time does that cost a policy?
The stand-in policy (centre, straight down, release asked) on training-stream episodes (reset
seeds 910000+), with the env's retract as it is and with the retract speed-matched (patched
here, not in the repo). usage: uv run python probes/pr1_retract_diag.py [--n 12]"""
import argparse
import json

import numpy as np

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy
from polypanda.environments.insertion import InsertionEnv

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=12)
p.add_argument("--config", default="configs/cell_place_r1.yaml")
p.add_argument("--out")
args = p.parse_args()
orig = InsertionEnv.retract


def fast_retract(self):
    with self.ctl.moving("place"):
        orig(self)
        self.ctl.arrive()


env = CellPlaceEnv(CellPlaceConfig.from_yaml(args.config).for_evaluation())
out = {}
for name, fn in (("as_is", orig), ("speed_matched", fast_retract)):
    InsertionEnv.retract = fn
    rows = []
    for i in range(args.n):
        obs, _ = env.reset(seed=910000 + i)
        done, k, rel = False, 0, None
        while not done:
            obs, r, term, trunc, info = env.step(standin_policy(obs))
            if rel is None and info["released"]:
                rel = k
            k += 1
            done = term or trunc
        o = info["outcome"]
        rows.append({"success": o["success"], "failure": o["failure"], "where": o["where"],
                     "time_s": o["time_s"], "release_step": rel, "steps": o["steps"],
                     "peak": o["peak_force"], "knocked": o["knocked"]})
    ok = [r for r in rows if r["success"]]
    out[name] = {"success": f"{len(ok)}/{len(rows)}",
                 "failures": [r["failure"] for r in rows if not r["success"]],
                 "time_med": float(np.median([r["time_s"] for r in ok])) if ok else None,
                 "retract_s_med": float(np.median([(r["steps"] - r["release_step"] - 1) * 0.05
                                                   for r in ok])) if ok else None,
                 "rows": rows}
    print(name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}), flush=True)
json.dump(out, open(args.out, "w"), indent=1) if args.out else None
