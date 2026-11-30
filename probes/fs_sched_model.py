"""v4.3 headroom model's prediction for the physics svf check (docs/v4_2_fair_baselines.md):
judged modules per hour and lead time of longest-waiting (lw-imm) against shortest visit first
(svf-imm), in the cell model (scheduling/cell.py) at v4.1's settings (30 modules, 45 s tests, no
false fails or retests), with a given Timing: v4.1's scripted fit (docs/v4_3_headroom.md,
+7.6 %), or one refitted from the fair cell's own lw shifts (`--fit` result JSONs).

  uv run python probes/fs_sched_model.py --timing results/v4/v43_headroom/timing_scripted.json
  uv run python probes/fs_sched_model.py --fit <run_test_cell result json> --save <timing json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from polypanda.scheduling.cell import Scenario, Shift, play
from polypanda.scheduling.rules import Rule
from polypanda.scheduling.timing import Timing, fit


def predict(tm: Timing, shifts: int, n: int) -> dict:
    sc = Scenario(name="fair_v41", n_modules=n)
    per = {"lw": [], "svf": []}
    for s in range(shifts):
        sh = Shift(sc, tm, seed=s)
        for rule in per:
            per[rule].append(play(sh, Rule(rule, "imm")).kpis())
    jph = {r: [k["judged_per_hour"] for k in v] for r, v in per.items()}
    gain = [100 * (b / a - 1) for a, b in zip(jph["lw"], jph["svf"], strict=True)]
    m, sd = float(np.mean(gain)), float(np.std(gain, ddof=1))
    out = {"timing": tm.name, "shifts": shifts, "modules": n,
           "lw_jph": round(float(np.mean(jph["lw"])), 2),
           "svf_jph": round(float(np.mean(jph["svf"])), 2),
           "svf_gain_pct": round(m, 2),
           "svf_gain_ci95": [round(m - 1.96 * sd / np.sqrt(shifts), 2),
                             round(m + 1.96 * sd / np.sqrt(shifts), 2)]}
    for r, v in per.items():
        keys = [k for k in v[0] if "lead" in k]
        for k in keys:
            out[f"{r}_{k}"] = round(float(np.mean([x[k] for x in v])), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", help="a Timing JSON")
    ap.add_argument("--fit", nargs="+", help="result JSONs of the fair cell's lw shifts")
    ap.add_argument("--name", default="fair_scripted")
    ap.add_argument("--save", help="where to write the fitted Timing")
    ap.add_argument("--shifts", type=int, default=300)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.fit:
        tm = fit(a.fit, a.name)
        if a.save:
            tm.save(a.save)
    else:
        tm = Timing.read(a.timing)
    res = predict(tm, a.shifts, a.n)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
