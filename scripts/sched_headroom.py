"""v4.3 headroom check (docs/v4_3_headroom.md): is there anything for a learned scheduler to win?

1. Fit the cell model's times from the v4.1 final shifts (scripted and learned cells).
2. Validate the model: with v4.1's settings (45 s tests, no retests, the longest-waiting rule) its
   throughput and tester utilization against the physics shifts (the final shifts it was fitted
   on, and the development shifts it was not).
3. Sweep the v4.3 cell (tests of 60-240 s by family and tester, false fails, a retest buffer):
   per scenario and per sampled shift, every dispatch rule, the online look-ahead, the offline
   best (a pilot beam search on the true draws) and a makespan bound.
4. Summarize: per scenario, the best rule, the gaps (offline best - best rule, look-ahead - best
   rule) in judged modules per hour with 95 % intervals across shifts, and the verdict.

Resumable: each scenario's shifts go to results/v4/v43_headroom/shifts/<scenario>.json and are
not run again. Run (about 2-3 h, one process, ~150 MB):
    uv run python scripts/sched_headroom.py
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from polypanda.scheduling.cell import Scenario, Shift, play
from polypanda.scheduling.rules import Rule, all_rules
from polypanda.scheduling.search import Lookahead, ceiling, exact_best, makespan_bound, offline_best
from polypanda.scheduling.timing import TESTERS, collect, fit

OUT = Path("results/v4/v43_headroom")
FINAL = "results/v4/test_cell/v41_cell_final"
DEV = "results/v4/test_cell/v41_cell_dev"
ROBOTS = ("scripted", "learned")
RANGES = ((60.0, 120.0), (60.0, 240.0), (120.0, 240.0))
FALSE_FAILS = (0.02, 0.05, 0.10)
GATE = (3.0, 5.0)      # % : below 3 no headroom, 3-5 marginal, 5 or more headroom
MAX_SKIPS = 0.05       # skipped retests per shift a rule may average and still be the best rule


def files(where: str, robot: str) -> list[str]:
    return sorted(glob.glob(f"{where}/{robot}*.json"))


def timings() -> dict:
    s, lr = collect(files(FINAL, "scripted")), collect(files(FINAL, "learned"))
    return {"scripted": fit(files(FINAL, "scripted"), "scripted", lr),
            "learned": fit(files(FINAL, "learned"), "learned", s)}


# --- 2. validation ----------------------------------------------------------------------------
def _physics(where: str, robot: str) -> dict:
    sh = collect(files(where, robot))["shifts"]
    clean = [x for x in sh if not x["testers_blocked"]]

    def summ(xs):
        mph = [x["modules_per_hour"] for x in xs]
        return {"shifts": len(xs),
                "judged_per_hour": round(3600 * sum(x["judged"] for x in xs)
                                         / sum(x["shift_s"] for x in xs), 2),
                "judged_per_hour_sd": round(float(np.std(mph, ddof=1)), 2) if len(xs) > 1
                else None,
                "utilization": round(float(np.mean([x["utilization_mean"] for x in xs])), 4),
                "shift_s": round(float(np.mean([x["shift_s"] for x in xs])), 1)}

    return {"all": summ(sh), "no_blocked_tester": summ(clean)}


def validate(tms: dict, shifts: int = 300) -> dict:
    out = {}
    for robot, tm in tms.items():
        sc = Scenario(name=f"v41_{robot}", n_modules=30)
        ks = [play(Shift(sc, tm, s), Rule("lw", "imm")).kpis() for s in range(shifts)]
        mph = [k["judged_per_hour"] for k in ks]
        model = {"shifts": shifts,
                 "judged_per_hour": round(3600 * sum(k["judged"] for k in ks)
                                          / sum(k["makespan_s"] for k in ks), 2),
                 "judged_per_hour_sd": round(float(np.std(mph, ddof=1)), 2),
                 "utilization": round(float(np.mean([k["utilization"] for k in ks])), 4),
                 "shift_s": round(float(np.mean([k["makespan_s"] for k in ks])), 1),
                 "robot_wait_share": round(float(np.mean([k["robot_wait_share"] for k in ks])),
                                           4),
                 "not_tested_per_shift": round(float(np.mean([k["not_tested"] for k in ks])),
                                               2)}
        phys = {"final (fitted on)": _physics(FINAL, robot),
                "dev (held out)": _physics(DEV, robot)}
        diff = {}
        for where, p in phys.items():
            for part, v in p.items():
                diff[f"{where}, {part}"] = {
                    "judged_per_hour_%": round(100 * (model["judged_per_hour"]
                                                      / v["judged_per_hour"] - 1), 2),
                    "utilization_%": round(100 * (model["utilization"] / v["utilization"] - 1),
                                           2)}
        out[robot] = {"model": model, "physics": phys, "model_vs_physics": diff}
    return out


# --- 3. the sweep -----------------------------------------------------------------------------
def scenarios() -> list[tuple[Scenario, str, int]]:
    """(scenario, robot, shifts): the main sweep, then the sensitivity checks."""
    out = []
    for robot in ROBOTS:
        out.append((Scenario(name=f"{robot}_v41", n_modules=40), robot, 50))
        for lo, hi in RANGES:
            for pff in FALSE_FAILS:
                out.append((Scenario(name=f"{robot}_{lo:.0f}-{hi:.0f}s_ff{100 * pff:.0f}",
                                     n_modules=40, test_s=(lo, hi), p_false_fail=pff,
                                     retest=True, buffer=2), robot, 50))
    for robot in ROBOTS:
        base = Scenario(n_modules=40, test_s=(60.0, 240.0), p_false_fail=0.05, retest=True,
                        buffer=2)
        out += [(base.with_(name=f"{robot}_sens_buffer1", buffer=1), robot, 30),
                (base.with_(name=f"{robot}_sens_cv15", test_cv=0.15), robot, 30),
                (base.with_(name=f"{robot}_sens_spread25", tester_spread=0.25), robot, 30),
                (base.with_(name=f"{robot}_sens_noretest", retest=False), robot, 30),
                (base.with_(name=f"{robot}_sens_long120", n_modules=120), robot, 12)]
    return out


def run_shift(sc: Scenario, tm, seed: int, width: int, samples: int) -> dict:
    sh = Shift(sc, tm, seed)
    rec: dict = {"seed": seed, "policies": {}}
    for r in all_rules(seed):
        rec["policies"][r.name] = play(sh, r).kpis()
    t0 = time.time()
    rec["policies"]["lookahead"] = play(sh, Lookahead(("svf", "imm"), samples, 1, seed)).kpis()
    rec["lookahead_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    rec["policies"]["offline"] = offline_best(sh, width).kpis()
    rec["offline_s"] = round(time.time() - t0, 2)
    b = makespan_bound(sh)
    rec["bound"] = b
    rec["bound_judged_per_hour"] = round(3600.0 * rec["policies"]["offline"]["judged"]
                                         / max(b.values()), 3)
    rec["tests"] = sum(1 + (sc.retest and sh.fails(m, 0) and not sh.vis[m])
                       for m in range(sc.n_modules))
    rec["test_s_mean"] = {k: float(np.mean([sh.dur[m][0][i] for m in range(sc.n_modules)]))
                          for i, k in enumerate(TESTERS)}
    return rec


def sweep(tms: dict, width: int, samples: int, only: str | None) -> None:
    (OUT / "shifts").mkdir(parents=True, exist_ok=True)
    for sc, robot, n in scenarios():
        if only and only not in sc.name:
            continue
        path = OUT / "shifts" / f"{sc.name}.json"
        if path.exists():
            continue
        t0 = time.time()
        recs = [run_shift(sc, tms[robot], s, width, samples) for s in range(n)]
        path.write_text(json.dumps({"scenario": sc.__dict__, "robot": robot, "width": width,
                                    "samples": samples, "shifts": recs}, indent=0))
        print(f"{sc.name}: {n} shifts in {time.time() - t0:.0f} s", flush=True)


def search_checks(tms: dict, width: int) -> dict:
    """How good the offline beam is: against the exhaustive optimum on 12-module shifts, and
    against wider beams on 40-module shifts (the plan's 60-240 s cell, 5 % false fails)."""
    path = OUT / "search_checks.json"
    if path.exists():
        return json.loads(path.read_text())
    out: dict = {}
    for robot, tm in tms.items():
        sc = Scenario(name="check", n_modules=12, test_s=(60.0, 240.0), p_false_fail=0.05,
                      retest=True, buffer=2)
        rows = []
        for s in range(20):
            sh = Shift(sc, tm, 5000 + s)
            rule = max(play(sh, r).kpis()["judged_per_hour"] for r in all_rules(s))
            ex, nodes, ok = exact_best(sh, limit=3_000_000)
            beam = offline_best(sh, width).kpis()["judged_per_hour"]
            rows.append({"seed": 5000 + s, "best_rule_on_shift": rule, "beam": beam,
                         "exact": ex.kpis()["judged_per_hour"], "nodes": nodes,
                         "complete": ok})
        out[f"{robot}_exact_n12"] = {
            "shifts": rows,
            "beam_equals_exact": sum(abs(r["beam"] - r["exact"]) < 1e-6 for r in rows),
            "beam_below_exact_%_mean": round(float(np.mean(
                [100 * (1 - r["beam"] / r["exact"]) for r in rows])), 3),
            "all_complete": all(r["complete"] for r in rows)}
        sc = sc.with_(n_modules=40)
        rows = []
        for s in range(8):
            sh = Shift(sc, tm, 6000 + s)
            rows.append({"seed": 6000 + s, **{f"width_{w}": offline_best(sh, w).kpis()[
                "judged_per_hour"] for w in (4, width, 4 * width)}})
        out[f"{robot}_widths_n40"] = {
            "shifts": rows,
            "mean": {k: round(float(np.mean([r[k] for r in rows])), 3)
                     for k in rows[0] if k != "seed"}}
        print(f"search checks {robot}: {out[f'{robot}_exact_n12']['beam_equals_exact']}/20 "
              f"exact; widths {out[f'{robot}_widths_n40']['mean']}", flush=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def diagnose(tms: dict, shifts: int = 20) -> dict:
    """Where the offline best's lead comes from. On the first `shifts` shifts of the scenarios
    with the largest gaps, the look-ahead run (a) with 32 imagined futures instead of 8, and
    (b) clairvoyant: its roll-outs play the true future. If (b) recovers the offline lead and
    (a) does not, the lead is knowledge of the future, which no online policy (rule, search or
    learned) has; if (b) does not either, multi-step plans would be needed."""
    out = {}
    names = [f"{r}_{s}" for r in ROBOTS for s in ("60-240s_ff5", "120-240s_ff10",
                                                  "sens_spread25")]
    for sc, robot, _ in scenarios():
        if sc.name not in names or not (OUT / "shifts" / f"{sc.name}.json").exists():
            continue
        recs = json.loads((OUT / "shifts" / f"{sc.name}.json").read_text())["shifts"][:shifts]
        row: dict = {k: [] for k in ("svf-imm", "lookahead", "lookahead_32", "clairvoyant",
                                     "offline")}
        for r in recs:
            sh = Shift(sc, tms[robot], r["seed"])
            for k in ("svf-imm", "lookahead", "offline"):
                row[k].append(r["policies"][k]["judged_per_hour"])
            row["lookahead_32"].append(play(sh, Lookahead(("svf", "imm"), 32, 1, r["seed"]))
                                       .kpis()["judged_per_hour"])
            row["clairvoyant"].append(play(sh, Lookahead(("svf", "imm"), seed=r["seed"],
                                                         clairvoyant=True))
                                      .kpis()["judged_per_hour"])
        b = np.array(row["svf-imm"])
        out[sc.name] = {"shifts": len(recs),
                        **{f"{k}_vs_svf-imm_%": _ci(100 * (np.array(v) / b - 1))
                           for k, v in row.items() if k != "svf-imm"}}
        print(sc.name, {k: v[0] for k, v in out[sc.name].items() if k != "shifts"}, flush=True)
    (OUT / "diagnosis.json").write_text(json.dumps(out, indent=1))
    return out


# --- 4. summary -------------------------------------------------------------------------------
def _ci(xs) -> list[float]:
    xs = np.asarray(xs, float)
    m = float(xs.mean())
    if len(xs) < 2 or xs.std() == 0:
        return [round(m, 2), round(m, 2), round(m, 2)]
    h = float(stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs)))
    return [round(m, 2), round(m - h, 2), round(m + h, 2)]


def verdict(gap: float) -> str:
    return "headroom" if gap >= GATE[1] else "marginal" if gap >= GATE[0] else "no headroom"


def summarize(tms: dict) -> list[dict]:
    rows = []
    for sc, robot, _ in scenarios():
        path = OUT / "shifts" / f"{sc.name}.json"
        if not path.exists():
            continue
        recs = json.loads(path.read_text())["shifts"]
        pols = list(recs[0]["policies"])

        def jph(p, recs=recs):
            return [r["policies"][p]["judged_per_hour"] for r in recs]

        rules = [p for p in pols if p not in ("lookahead", "offline")]
        mean = {p: float(np.mean(jph(p))) for p in pols}
        skips = {p: float(np.mean([r["policies"][p]["skipped_retests"] for r in recs]))
                 for p in pols}
        # the best rule keeps its retests (as the searches must: they pay SKIP_PENALTY per
        # skip); a rule that wins by binning first fails unretested is not a fair best rule
        keep = [p for p in rules if skips[p] <= MAX_SKIPS] or rules
        best = max(keep, key=mean.get)
        b, off, look = np.array(jph(best)), np.array(jph("offline")), np.array(jph("lookahead"))
        today = np.array(jph("lw-imm"))
        gap = _ci(100 * (off / b - 1))
        means = {"tests_per_module": float(np.mean([r["tests"] for r in recs])) / sc.n_modules,
                 "test_s": {k: float(np.mean([r["test_s_mean"][k] for r in recs]))
                            for k in TESTERS}}
        rows.append({
            "scenario": sc.name, "robot": robot, "test_s": sc.test_s or [sc.fixed_test] * 2,
            "p_false_fail": sc.p_false_fail, "retest": sc.retest, "buffer": sc.buffer,
            "n_modules": sc.n_modules, "shifts": len(recs),
            "judged_per_hour": {p: round(mean[p], 2) for p in pols},
            "skipped_retests_by_policy": {p: round(skips[p], 2) for p in pols},
            "best_rule_vs_today_%": _ci(100 * (b / today - 1)),
            "best_rule": best, "best_rule_any_skips": max(rules, key=mean.get),
            "worst_sensible_rule": min(
                (p for p in rules if not p.startswith("rnd")), key=mean.get),
            "offline_vs_best_rule_%": gap,
            "offline_vs_best_rule_jph": _ci(off - b),
            "lookahead_vs_best_rule_%": _ci(100 * (look / b - 1)),
            "lookahead_vs_best_rule_jph": _ci(look - b),
            "bound_vs_best_rule_%": _ci(100 * (np.array([r["bound_judged_per_hour"]
                                                          for r in recs]) / b - 1)),
            "ceiling": ceiling(sc, tms[robot], means),
            "not_tested_per_shift": {p: round(float(np.mean(
                [r["policies"][p]["not_tested"] for r in recs])), 2)
                for p in (best, "lookahead", "offline")},
            "skipped_retests_per_shift": {p: round(float(np.mean(
                [r["policies"][p]["skipped_retests"] for r in recs])), 2)
                for p in (best, "lookahead", "offline")},
            "false_rejects_per_shift": {p: round(float(np.mean(
                [r["policies"][p]["false_rejects"] for r in recs])), 2)
                for p in (best, "lookahead", "offline")},
            "utilization": {p: round(float(np.mean(
                [r["policies"][p]["utilization"] for r in recs])), 3)
                for p in (best, "lookahead", "offline")},
            "robot_wait_share": {p: round(float(np.mean(
                [r["policies"][p]["robot_wait_share"] for r in recs])), 3)
                for p in (best, "lookahead", "offline")},
            "verdict": verdict(gap[0]),
        })
    return rows


def table(rows: list[dict]) -> str:
    head = ("| scenario | today (lw-imm) /h | best rule | best rule /h | best rule - today | "
            "look-ahead /h | offline best /h | "
            "offline - best rule (95 % CI) | look-ahead - best rule | bound - best rule | "
            "ceiling /h (robot, testers) | verdict |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        j = r["judged_per_hour"]
        g, lk, bd, c = (r["offline_vs_best_rule_%"], r["lookahead_vs_best_rule_%"],
                        r["bound_vs_best_rule_%"], r["ceiling"])
        bt = r["best_rule_vs_today_%"]
        lines.append(
            f"| {r['scenario']} | {j['lw-imm']:.1f} | {r['best_rule']} | "
            f"{j[r['best_rule']]:.1f} | {bt[0]:+.1f} % | "
            f"{j['lookahead']:.1f} | {j['offline']:.1f} | {g[0]:+.1f} % ({g[1]:+.1f}, "
            f"{g[2]:+.1f}) | {lk[0]:+.1f} % ({lk[1]:+.1f}, {lk[2]:+.1f}) | {bd[0]:+.1f} % | "
            f"{c['ceiling']:.1f} ({c['robot_bound']:.1f}, {c['tester_bound']:.1f}) | "
            f"{r['verdict']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--width", type=int, default=16, help="the offline beam's width")
    ap.add_argument("--samples", type=int, default=8, help="the look-ahead's imagined futures")
    ap.add_argument("--only", default=None, help="run only scenarios whose name contains this")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--no-checks", action="store_true", help="skip the search checks")
    ap.add_argument("--diagnose", action="store_true",
                    help="only the diagnosis of where the offline lead comes from")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tms = timings()
    for k, tm in tms.items():
        tm.save(OUT / f"timing_{k}.json")
    val = validate(tms)
    (OUT / "validation.json").write_text(json.dumps(val, indent=1))
    print(json.dumps({k: v["model_vs_physics"] for k, v in val.items()}, indent=1), flush=True)
    if a.diagnose:
        diagnose(tms)
        return
    if not a.summary_only:
        if not a.no_checks:
            search_checks(tms, a.width)
        sweep(tms, a.width, a.samples, a.only)
    rows = summarize(tms)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    (OUT / "summary.md").write_text(table(rows) + "\n")
    print(table(rows))


if __name__ == "__main__":
    main()
