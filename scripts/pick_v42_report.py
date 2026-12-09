"""v4.2 the pick skill: each locked seed against the speed-matched fair script on the same set's
episodes, by the targets (docs/v4_2_targets.md sections 3 and 4.2), from
scripts/evaluate_pick_v42.py's outputs.

- K1 reliable (must hold): at least 297/300 held the right way round in the carry posture, not
  significantly worse than the script (exact McNemar on the discordant episodes: more failures
  and p < 0.05 misses), and no more knocks and no more wrong-way grasps than the script.
- K2 downstream (must hold): the locked learned insertion's success from the policy's grasps not
  significantly lower than from the script's (exact McNemar; an episode not held counts as a
  failed insertion); the frozen search's the same, reported.
- K3 faster: the paired median of (policy - script) pick time, over the episodes both succeed
  on, at most -0.5 s, with its 95 % bootstrap interval wholly below 0.
- K4 gentler: the median peak external force at least 20 % lower than the script's, with the
  paired bootstrap interval of the difference of the medians excluding 0 (below it).
- K5 better centred: the median offset in the hand (the held picks) at most 0.3 mm (the bootstrap
  interval reported).
- The verdict per seed: win (K1 and K2, and K3, K4 or K5), tie (K1 and K2, no win), miss (K1 or K2
  fails).
Bootstrap: 10,000 resamples of the paired episodes, numpy default_rng(20261208). On the stretch
set every number is reported, with no bar.

  python scripts/pick_v42_report.py --script <json> --policy seed0=<json> ... --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from place_v42_report import mcnemar_exact, wilson

B = 10000


def ins_ok(row: dict, who: str) -> bool:
    return bool(row.get(f"insert_{who}", {}).get("success"))


def compare(pol: dict, scr: dict) -> dict:
    P, S = pol["rows"], scr["rows"]
    if pol["summary"]["set_digest"] != scr["summary"]["set_digest"] or len(P) != len(S):
        raise SystemExit("the policy's and the script's runs are not on the same episodes")
    n = len(P)
    pa, sa = [r["actor"] for r in P], [r["actor"] for r in S]
    rng = np.random.default_rng(20261208)
    # K1
    ok = sum(bool(p["success"]) for p in pa)
    b = sum(not p["success"] and s["success"] for p, s in zip(pa, sa, strict=True))
    c = sum(p["success"] and not s["success"] for p, s in zip(pa, sa, strict=True))
    p1 = mcnemar_exact(b, c)
    kinds = {k: [sum(o["failure"] == k for o in pa), sum(o["failure"] == k for o in sa)]
             for k in ("knocked", "wrong_way")}
    k1 = (ok >= round(0.99 * n) and not (b > c and p1 < 0.05)
          and all(v[0] <= v[1] for v in kinds.values()))
    # K2 (and the search's, reported)
    down = {}
    for who in ("policy", "search"):
        db = sum(not ins_ok(p, who) and ins_ok(s, who) for p, s in zip(P, S, strict=True))
        dc = sum(ins_ok(p, who) and not ins_ok(s, who) for p, s in zip(P, S, strict=True))
        down[who] = {"from_policy": f"{sum(ins_ok(r, who) for r in P)}/{n}",
                     "from_script": f"{sum(ins_ok(r, who) for r in S)}/{n}",
                     "only_from_policy_failed": db, "only_from_script_failed": dc,
                     "mcnemar_exact_p": round(mcnemar_exact(db, dc), 4),
                     "not_significantly_lower": not (db > dc and mcnemar_exact(db, dc) < 0.05)}
    k2 = down["policy"]["not_significantly_lower"]
    # K3
    d = np.array([p["time_s"] - s["time_s"] for p, s in zip(pa, sa, strict=True)
                  if p["success"] and s["success"]])
    meds = np.median(d[rng.integers(len(d), size=(B, len(d)))], axis=1)
    t_ci = [round(float(x), 3) for x in np.percentile(meds, [2.5, 97.5])]
    t_med = round(float(np.median(d)), 3)
    k3 = t_med <= -0.5 and t_ci[1] < 0
    # K4
    fp = np.array([p["peak_force"] for p in pa], dtype=float)
    fs = np.array([s["peak_force"] for s in sa], dtype=float)
    idx = rng.integers(n, size=(B, n))
    dif = np.median(fp[idx], axis=1) - np.median(fs[idx], axis=1)
    f_ci = [round(float(x), 3) for x in np.percentile(dif, [2.5, 97.5])]
    mfp, mfs = float(np.median(fp)), float(np.median(fs))
    k4 = mfp <= 0.8 * mfs and f_ci[1] < 0
    # K5
    off = np.array([p["offset_mm"] for p in pa if p["held"]], dtype=float)
    o_meds = np.median(off[rng.integers(len(off), size=(B, len(off)))], axis=1)
    o_ci = [round(float(x), 3) for x in np.percentile(o_meds, [2.5, 97.5])]
    o_med = float(np.median(off))
    s_off = float(np.median([s["offset_mm"] for s in sa if s["held"]]))
    k5 = o_med <= 0.3
    win = k3 or k4 or k5
    return {
        "K1": {"success": f"{ok}/{n}", "success_wilson_95": [round(x, 4) for x in wilson(ok, n)],
               "script_success": f"{sum(bool(s['success']) for s in sa)}/{n}",
               "only_policy_failed": b, "only_script_failed": c,
               "mcnemar_exact_p": round(p1, 4), "knocked_policy_script": kinds["knocked"],
               "wrong_way_policy_script": kinds["wrong_way"], "met": k1},
        "K2": {**down["policy"], "met": k2},
        "search_downstream": down["search"],
        "K3": {"n": len(d), "median_policy_minus_script_s": t_med, "ci95_s": t_ci, "met": k3},
        "K4": {"median_policy_n": round(mfp, 3), "median_script_n": round(mfs, 3),
               "ratio": round(mfp / mfs, 3), "difference_ci95_n": f_ci, "met": k4},
        "K5": {"median_policy_mm": round(o_med, 3), "ci95_mm": o_ci,
               "median_script_mm": round(s_off, 3), "met": k5},
        "verdict": "win" if k1 and k2 and win else "tie" if k1 and k2 else "miss",
        "pick": pol["summary"]["pick"],
        "failed_episodes": [{"i": r["i"], "tester": r["tester"],
                             **{k: r["actor"][k] for k in ("failure", "time_s", "offset_mm",
                                                           "peak_force", "pushed_mm")}}
                            for r in P if not r["actor"]["success"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--policy", nargs="+", required=True, help="name=json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scr = json.loads(Path(a.script).read_text())
    out = {"set": scr["summary"]["set"], "set_digest": scr["summary"]["set_digest"],
           "bars_apply": scr["summary"]["set"] == "cell_pick_final_v1",
           "script": {"git": scr["git"], "pick": scr["summary"]["pick"],
                      "downstream": scr["summary"]["downstream"]},
           "seeds": {}}
    for item in a.policy:
        name, path = item.split("=", 1)
        pol = json.loads(Path(path).read_text())
        out["seeds"][name] = {"git": pol["git"], "actor": pol["actor"], **compare(pol, scr)}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
