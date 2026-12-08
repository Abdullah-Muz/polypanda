"""v4.2 the place skill: each locked seed against the fair script on the same set's episodes, by
the targets (docs/v4_2_targets.md sections 3 and 4.1), from scripts/evaluate_place_v42.py's
outputs.

- P1 reliable: at most 5 failures in 624 on place_final_v1 (Wilson upper bound under 2 %), and
  not significantly more than the script's (exact McNemar on the discordant episodes: a seed
  with more failures and p < 0.05 misses). Damage (over 50 N) is a failure for both.
- P2 faster: the paired median of (policy - script) time, over the episodes both succeed on, at
  most -0.5 s, with its 95 % bootstrap interval wholly below 0.
- P3 gentler: the trays' p90 tray force at least 20 % lower than the script's, with the paired
  bootstrap interval of the difference excluding 0.
- The verdict per seed: win (P1 and P2 or P3), tie (P1, no win), miss (P1 fails).
Bootstrap: 10,000 resamples of the paired episodes, numpy default_rng(20261204).
On the stretch set every number is reported, with no bar.

  uv run python scripts/place_v42_report.py --script <json> --policy seed0=<json> ... --out <json>
"""

from __future__ import annotations

import argparse
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def p90(xs):
    return float(np.percentile(xs, 90)) if xs else None


def compare(pol: dict, scr: dict) -> dict:
    P, S = pol["rows"], scr["rows"]
    if pol["summary"]["set_digest"] != scr["summary"]["set_digest"] or len(P) != len(S):
        raise SystemExit("the policy's and the script's runs are not on the same episodes")
    n = len(P)
    fails = sum(not r["success"] for r in P)
    s_fails = sum(not r["success"] for r in S)
    b = sum(not p["success"] and s["success"] for p, s in zip(P, S, strict=True))
    c = sum(p["success"] and not s["success"] for p, s in zip(P, S, strict=True))
    pval = mcnemar_exact(b, c)
    fail_hi = wilson(fails, n)[1]

    rng = np.random.default_rng(20261204)

    def paired(sel, boot=False):
        d = np.array([p["time_s"] - s["time_s"] for p, s in zip(P, S, strict=True)
                      if p["success"] and s["success"] and sel(p)])
        out = {"n": len(d), "median_s": round(float(np.median(d)), 3) if len(d) else None}
        if boot and len(d):
            meds = np.median(d[rng.integers(len(d), size=(10000, len(d)))], axis=1)
            out["ci95_s"] = [round(float(x), 3) for x in np.percentile(meds, [2.5, 97.5])]
        return out

    t_all = paired(lambda r: True, boot=True)
    tp = np.array([p["peak_force"] for p in P if p["where"] != "fail_bin"])
    ts = np.array([s["peak_force"] for s in S if s["where"] != "fail_bin"])
    pf, sf = p90(list(tp)), p90(list(ts))
    idx = rng.integers(len(tp), size=(10000, len(tp)))
    dif = np.percentile(tp[idx], 90, axis=1) - np.percentile(ts[idx], 90, axis=1)
    f_ci = [round(float(x), 2) for x in np.percentile(dif, [2.5, 97.5])]
    p1 = fails <= 5 and fail_hi < 0.02 and not (b > c and pval < 0.05)
    p2 = (t_all["median_s"] is not None and t_all["median_s"] <= -0.5
          and t_all["ci95_s"][1] < 0)
    p3 = pf is not None and sf is not None and pf <= 0.8 * sf and f_ci[1] < 0
    return {
        "success": f"{n - fails}/{n}", "failures": fails, "script_failures": s_fails,
        "failure_rate_wilson_95": [round(x, 4) for x in wilson(fails, n)],
        "only_policy_failed": b, "only_script_failed": c, "mcnemar_exact_p": round(pval, 4),
        "P1": p1,
        "paired_time": {"all": t_all,
                        "trays": paired(lambda r: r["where"] != "fail_bin"),
                        "bin": paired(lambda r: r["where"] == "fail_bin")},
        "P2": p2,
        "tray_force_p90": {"policy": round(pf, 2) if pf else None,
                           "script": round(sf, 2) if sf else None,
                           "ratio": round(pf / sf, 3) if pf and sf else None,
                           "difference_ci95_n": f_ci},
        "P3": p3,
        "verdict": "win" if p1 and (p2 or p3) else "tie" if p1 else "miss",
        "time_s_p50_p90_max": pol["summary"]["time_s_p50_p90_max"],
        "tray_force_n_p50_p90_max": pol["summary"]["tray_force_n_p50_p90_max"],
        "tray_force_over_30_50": pol["summary"]["tray_force_over_30_50"],
        "failure_kinds": pol["summary"]["failures"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--policy", nargs="+", required=True, help="name=json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scr = json.loads(Path(a.script).read_text())
    out = {"set": scr["summary"]["set"], "set_digest": scr["summary"]["set_digest"],
           "bars_apply": scr["summary"]["set"] == "place_final_v1",
           "script": {"success": scr["summary"]["success"], "git": scr["git"],
                      "time_s_p50_p90_max": scr["summary"]["time_s_p50_p90_max"],
                      "tray_force_n_p50_p90_max": scr["summary"]["tray_force_n_p50_p90_max"],
                      "failures": scr["summary"]["failures"]},
           "seeds": {}}
    for item in a.policy:
        name, path = item.split("=", 1)
        pol = json.loads(Path(path).read_text())
        out["seeds"][name] = {"git": pol["git"], **compare(pol, scr)}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
