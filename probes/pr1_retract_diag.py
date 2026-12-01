"""DIAGNOSTIC (not a result): the place env's release-and-retract at phase 1's pace (as built:
ScriptedCell.vertical outside any job scope) against the speed-matched retract
(CellPlaceConfig.fast_retract, user 2026-12-01: inside ctl.moving("place"), the fair script's own
rise profile). The stand-in policy (centre, straight down, release asked) on training-stream
episodes (reset seeds 910000+), the same episodes for every variant.

The episodes are those of the first measurement (2026-11-30, before the env option existed, the
retract patched in this probe): configs/cell_place_r1.yaml with the training share of pilot 1
(PASS 0.6, REWORK 0.3, bin 0.1), so the env draws the same targets.
usage: uv run python probes/pr1_retract_diag.py [--n 12] [--out json]"""
import argparse
import json
from dataclasses import replace

import numpy as np

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=12)
p.add_argument("--config", default="configs/cell_place_r1.yaml")
p.add_argument("--out")
args = p.parse_args()
base = CellPlaceConfig.from_yaml(args.config).for_evaluation()
base = replace(base, fast_scripts=True,
               variation=replace(base.variation, target_weights=(0.6, 0.3, 0.1)))

out = {}
for name, fast in (("as_built", False), ("fast_retract", True)):
    env = CellPlaceEnv(replace(base, fast_retract=fast))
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
    env.line.close()
    ok = [r for r in rows if r["success"]]
    out[name] = {"success": f"{len(ok)}/{len(rows)}",
                 "failures": [r["failure"] for r in rows if not r["success"]],
                 "time_med": float(np.median([r["time_s"] for r in ok])) if ok else None,
                 "retract_s_med": float(np.median([(r["steps"] - r["release_step"] - 1) * 0.05
                                                   for r in ok])) if ok else None,
                 "rows": rows}
    print(name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}), flush=True)
if args.out:
    json.dump(out, open(args.out, "w"), indent=1)
