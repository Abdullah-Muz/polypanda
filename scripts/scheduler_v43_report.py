"""v4.3 phase 4: the scheduler's judgement per training seed, from the one-shot outputs
(scripts/evaluate_scheduler_v43.py --rules and --policy-seed S on the same set), as section 7.2
pre-registers it (docs/v4_3_plan.md; docs/v4_3_tooling.md).

Per seed and judged scenario (S-45; S-v43 at 5 % false fails), paired shift by shift with each
cell's bar (decision 4: fixed on the development set before training, from the lock's
baselines):
- S1 throughput, non-inferiority: the mean per-shift difference in judged modules per hour,
  100 (policy / bar - 1), its 95 % t-interval's lower end above -0.5 %, and the share of the
  differing shifts that are worse not significantly above 55 % (one-sided exact binomial test at
  2.5 %; the margin decided by the user on 2026-12-19); the two-sided sign test and the share of
  differing shifts the policy wins, with its Wilson interval, reported;
- S2 win: the mean at least +0.5 %, the interval wholly above 0;
- S3 quality: skipped retests per shift at most the bar's + 0.05 (the share of shifts with a
  skip, Wilson);
- the verdict: win (S1, S2, S3), tie (S1, S3), miss (S1 or S3 fails), **pooled** over every cell
  and both lengths, **in every cell** (a win only if every cell wins) and **hybrid** (a miss if
  any cell fails S1 or S3; a win if none does and the pooled S2 and S3 hold): the lock's
  `judged_unit` says which is binding (`hybrid`, decided by the user on 2026-12-19); every unit
  and every cell are reported;
- S4, reported: against svf as v4.2 runs it, lw, the best rule picked on this set, the 8- and
  32-future look-aheads and the offline best (on their subset); per cell and per length; the
  share of choices svf would make (Wilson), invalid choices, decisions per shift, tester
  utilisation and robot waiting; S-v43 at 2 % and 10 %.
- decision 3's gate (the v4.3 tester change built into physics; decided by the user on
  2026-12-19, before any v4.3 data): on the final set only, per seed the same hybrid rule
  against svf-imm (not the bar) in S-v43 at 5 %, S2's margin +1 % (`v43_eval.gate3_seed`); met
  only if every one of the three training seeds meets it (`v43_eval.gate3`).
On the stretch set every number is reported, with no bar and no gate.

  uv run python scripts/scheduler_v43_report.py --rules <json> --policy seed0=<json> \
      seed1=<json> seed2=<json> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling import v43_lock as lk


def pairing_problems(rules: dict, pol: dict) -> list[str]:
    out = []
    for k in ("set", "set_digest", "cells", "lock", "variants"):
        if rules.get(k) != pol.get(k):
            out.append(f"{k}: the rules' and the policy's runs differ")
    if not rules.get("one_shot") or not pol.get("one_shot"):
        out.append("both runs must be the one-shot's")
    if rules.get("kind") != "rules" or pol.get("kind") != "policy":
        out.append("--rules takes the rules' run, --policy the policy's")
    return out


def stretch_bar(rules: dict) -> dict:
    """No bar on the stretch set: each variant is read against the development bar of its base
    scenario (S-45 or S-v43), labelled as a reading."""
    out = {}
    for v in rules["variants"]:
        base = "s45" if v == "s45" else "v43"
        out[v] = {c: rules["bar"].get(base, {}).get(c, ev.SVF) for c in rules["results"][v]}
    return out


def report(rules: dict, policies: dict[str, dict]) -> dict:
    stretch = rules.get("stretch", False)
    bar = stretch_bar(rules) if stretch else rules["bar"]
    judged = () if stretch else ev.JUDGED
    unit = rules["lock"]["judged_unit"]
    gated = not stretch and rules["set"] == ev.GATE3_SET and ev.GATE3_VARIANT in rules["variants"]
    out = {"set": rules["set"], "set_digest": rules["set_digest"], "bars_apply": not stretch,
           "judged_unit": unit, "bar": bar, "cells": rules["cells"],
           "rules_git": rules["git"], "seeds": {}}
    gates = {}
    for name, pol in policies.items():
        bad = pairing_problems(rules, pol)
        if bad:
            raise SystemExit(f"{name}: " + "; ".join(bad))
        j = ev.judge_seed(pol["results"], rules["results"], bar, rules["variants"], judged)
        verdicts = {v: (j[v][unit]["verdict"] if v in judged else "reported, no bar")
                    for v in rules["variants"]}
        out["seeds"][name] = {"policy": pol["policy"], "git": pol["git"],
                              "verdict": {v: verdicts[v] for v in judged},
                              "judgement": j}
        if gated:
            gates[name] = out["seeds"][name]["gate3"] = ev.gate3_seed(pol["results"],
                                                                      rules["results"])
    out["gate3"] = (ev.gate3(gates, len(lk.SEEDS)) if gated else
                    {"met": None, "judged": False,
                     "why": f"decision 3's gate is judged on the {ev.GATE3_SET} set's "
                            f"{ev.GATE3_VARIANT} only (2026-12-19)"})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rules", required=True)
    ap.add_argument("--policy", nargs="+", required=True, help="name=json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rules = json.loads(Path(a.rules).read_text())
    pols = {}
    for item in a.policy:
        name, path = item.split("=", 1)
        pols[name] = json.loads(Path(path).read_text())
    out = report(rules, pols)
    for name, s in out["seeds"].items():
        for v, r in s["judgement"].items():
            pr = r["pooled"]
            print(f"{name} {v:13s} {pr['S1']['mean_%']:+.3f} % {pr['S1']['ci95_%']} "
                  f"better/worse {pr['S1']['better']}/{pr['S1']['worse']} "
                  f"p(worse > 55 %) {pr['S1']['worse_share_p']}: pooled {pr['verdict']}, "
                  f"every cell {r['every_cell']['verdict']}, hybrid {r['hybrid']['verdict']} "
                  f"(binding: {out['judged_unit']})")
        if "gate3" in s:
            g = s["gate3"]
            print(f"{name} decision 3's gate ({g['variant']} against {g['against']}, "
                  f"+{g['s2_margin_%']} %): pooled {g['pooled']['S2']['mean_%']:+.3f} % "
                  f"{g['pooled']['S2']['ci95_%']}, hybrid {g['verdict']}")
    g = out["gate3"]
    said = {True: "MET", False: "not met", None: "not judged"}[g["met"]]
    print(f"decision 3's gate: {said} ({g['seeds'] if 'seeds' in g else g['why']})")
    ev.dump(a.out, out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
