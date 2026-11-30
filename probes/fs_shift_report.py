"""The fair cell's physics dev shifts, longest waiting against shortest visit first, paired by
seed (docs/v4_2_fair_baselines.md, section 5).

  uv run python probes/fs_shift_report.py results/v4/v42_fair_baselines/shifts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def load(d: Path, rule: str) -> dict[int, dict]:
    out = {}
    for p in sorted(d.glob(f"fair_{rule}_seed*.json")):
        sh = json.loads(p.read_text())["shifts"][0]
        out[sh["config"]["seed"]] = sh
    return out


def row(sh: dict) -> dict:
    k = sh["kpis"]
    acts = sh["activities"]
    served = {t: sum(1 for m in sh["modules"] if m.get("tester") == t) for t in ("TA", "TB", "TC")}
    return {"judged_per_hour": k["modules_per_hour"], "shift_s": k["shift_s"],
            "sorted": k["sorted"], "not_tested": k["not_tested"],
            "sort_correct": k["sort_correct"], "operator": k["operator_interventions"],
            "lead_time_median_s": k["lead_time_median_s"],
            "utilization": k["utilization_mean"], "modules_per_tester": served,
            "waits_s": round(sum(a["t1"] - a["t0"] for a in acts if a["what"] == "wait"), 1),
            "wall_s": sh.get("wall_s")}


def main() -> None:
    d = Path(sys.argv[1])
    lw, svf = load(d, "lw"), load(d, "svf")
    rows = {"lw": {s: row(v) for s, v in lw.items()}, "svf": {s: row(v) for s, v in svf.items()}}
    gains, lead = [], []
    for s in sorted(set(lw) & set(svf)):
        a, b = rows["lw"][s], rows["svf"][s]
        gains.append(100 * (b["judged_per_hour"] / a["judged_per_hour"] - 1))
        lead.append(b["lead_time_median_s"] - a["lead_time_median_s"])
    summary = {"seeds": sorted(set(lw) & set(svf)),
               "lw_jph_mean": round(float(np.mean([r["judged_per_hour"]
                                                   for r in rows["lw"].values()])), 2),
               "svf_jph_mean": round(float(np.mean([r["judged_per_hour"]
                                                    for r in rows["svf"].values()])), 2),
               "svf_gain_pct_per_seed": [round(g, 2) for g in gains],
               "svf_gain_pct_mean": round(float(np.mean(gains)), 2) if gains else None,
               "lead_time_change_s_per_seed": [round(x, 1) for x in lead]}
    model = d / "model_fair_lw12.json"
    if model.exists():
        summary["model_refit"] = json.loads(model.read_text())
    out = {"per_shift": rows, "summary": summary}
    print(json.dumps(out, indent=1))
    (d / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
