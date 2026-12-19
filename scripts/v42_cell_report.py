"""v4.2 section 6: the cell's final shifts scored as docs/v4_2_targets.md fixes them (C1-C5),
written before any final-shift result exists (docs/v4_2_cell.md).

Reads scripts/run_v42_cell.py's results in RESULTS_DIR (default results/v4/v42_cell/final), each
keyed by its cell's name (`cell.name`): `fair`, and per training seed S `v42_seedS`,
`v41style_seedS`, `loo_{pick,place}_seedS`. Any subset may be present; a result
that needs a missing cell is PENDING.

Definitions (as v4.1's Part III, scripts/v41_cell_report.py):
- A **judged** module: sorted to the PASS tray or the FAIL bin. **Pooled rate**: the judged
  modules over the six shifts divided by the summed shift time (kpis.shift_s), per hour; not the
  mean of the shifts' rates (run_test_cell.pooled computes the same; checked).
- **C1, throughput**, each training seed separately: the v4.2 cell of seed S MET if its pooled
  rate is higher than the fair cell's on the same shifts (a tie is MISSED). Beside it
  (descriptive): on how many shifts its rate is higher.
- **C2, modules not tested** (the REWORK tray, kpis.not_tested), pooled: MET if the seed's v4.2
  cell's total is no more than the fair cell's.
- **C3** (reported, no bar), per cell: escapes, false rejects (by reason), sort correctness,
  modules not sorted, operator interventions, the force watches (the nest: every insertion and
  every unload, 2 ms for the unload; the tray: every PASS and REWORK place, the scripted place's
  TrayForceWatch or a learned place's own env watch), failures by stage, robot time per job (the
  slots' total and median time; the activities' totals), tester utilisation, and the door's
  moves failed, slams and peak forces.
- **C4** (reported): the v4.1-style cell of seed S (learned door and insertion, the four v4.2
  jobs scripted) on the same shifts: throughput, not tested, robot time per job; and what the
  four v4.2 skills add: the v4.2 cell's rate minus the v4.1-style cell's.
- **C5** (reported): each leave-one-out cell of seed S: throughput, not tested, and what that
  skill adds: the v4.2 cell's rate minus the leave-one-out cell's (and the job's robot time).

Integrity checks, printed first: one commit, clean trees, --final-shift, MUJOCO_GL egl, the
final shifts' seeds and size, every cell binding, the same hidden truths on each shift in every
cell, every cell's actors and conditions as its definition, each learned slot its lock of the
cell's own training seed, and each cell's visit times the cell lock's. `--dev` relaxes the
seeds, size, final flag, binding, locks and the cell lock (development and smoke shifts); it
never makes a result final.

  uv run python scripts/v42_cell_report.py [RESULTS_DIR] [--json PATH] [--md PATH] [--dev]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from polypanda.evaluation import v42_cell as vc

RESULTS = Path("results/v4/v42_cell/final")
TRUTH = ("serial", "good", "electrical_pass", "defect", "electrical_defect", "severity",
         "residue")
JOBS = ("pick", "insertion", "door", "unload", "present", "place")


def load_cells(results_dir: Path | None = None,
               files: list[Path] | None = None) -> tuple[dict[str, dict], list[str]]:
    cells, problems = {}, []
    for f in files or sorted(Path(results_dir).glob("*.json")):
        d = json.loads(f.read_text())
        name = (d.get("cell") or {}).get("name")
        if name is None:
            continue
        if name in cells:
            problems.append(f"two results of {name}: {cells[name]['_file']} and {f.name}")
            continue
        cells[name] = d | {"_file": f.name}
    return cells, problems


def shift_seeds(res: dict) -> list[int]:
    return [s["config"]["seed"] for s in res["shifts"]]


# --------------------------------------------------------------------------- integrity
def integrity(cells: dict[str, dict], dev: bool = False, defs: dict | None = None) -> dict:
    problems, notes = [], []
    if not cells:
        return {"problems": ["no cell results found"], "notes": notes}
    commits = {n: c["git"]["commit"] for n, c in cells.items()}
    if len(set(commits.values())) > 1:
        problems.append(f"the cells record different commits: {commits}")
    truths: dict[int, tuple] = {}
    conditions = None
    for name, c in cells.items():
        args = c["args"]
        if c["git"].get("dirty") is not False:
            problems.append(f"{name}: not run from a clean tree")
        if (c.get("env") or {}).get("MUJOCO_GL") != "egl":
            problems.append(f"{name}: MUJOCO_GL {(c.get('env') or {}).get('MUJOCO_GL')!r}, "
                            "not egl")
        seeds = shift_seeds(c)
        if len(set(seeds)) != len(seeds):
            problems.append(f"{name}: a shift seed is repeated: {seeds}")
        sizes = {s["config"]["n"] for s in c["shifts"]}
        if not dev:
            if args.get("final_shift") is not True:
                problems.append(f"{name}: not run with --final-shift")
            if sorted(seeds) != list(vc.FINAL_SEEDS):
                problems.append(f"{name}: shifts {seeds}, not {list(vc.FINAL_SEEDS)}")
            if sizes != {vc.FINAL_MODULES}:
                problems.append(f"{name}: {sorted(sizes)} modules per shift, not "
                                f"{vc.FINAL_MODULES}")
            if c.get("binding") is not True:
                problems.append(f"{name}: non-binding ({c['cell'].get('non_binding')})")
        elif c.get("binding") is not True:
            notes.append(f"{name}: NON-BINDING stand-ins {c['cell'].get('non_binding')}")
        try:
            want = vc.resolve(name, candidates=dev, defs=defs)
        except ValueError as exc:
            problems.append(f"{name}: {exc}")
            want = None
        if want is not None:
            for s in c["shifts"]:
                for x in vc.config_problems(s["config"], want):
                    problems.append(f"{name}, shift {s['config']['seed']}: {x}")
                if s["config"].get("scheduler") != "svf":
                    problems.append(f"{name}, shift {s['config']['seed']}: not svf")
            for slot in want.learned:
                rec = c["skills"].get(slot, {})
                if "run" in rec and rec.get("locked_seed") != want.policy_seed and not dev:
                    problems.append(f"{name}: the {slot} is not seed {want.policy_seed}'s lock "
                                    f"({rec.get('locked_seed')})")
        if conditions is None:
            conditions = c["cell"]["conditions"]
        elif c["cell"]["conditions"] != conditions:
            problems.append(f"{name}: other conditions than the other cells'")
        if not dev:
            entry = vc.visit_times_lock(name, defs)
            vt = c.get("visit_times") or {}
            if entry is None or vt.get("sha256") != entry["sha256"]:
                problems.append(f"{name}: visit times {vt} are not the cell lock's ({entry})")
        for s in c["shifts"]:
            t = tuple(tuple(m.get(k) for k in TRUTH) for m in s["modules"])
            seed = s["config"]["seed"]
            if seed in truths and truths[seed] != t:
                problems.append(f"{name}, shift {seed}: other hidden truths than the other "
                                "cells'")
            truths.setdefault(seed, t)
        k = sum(s["kpis"]["sorted"] for s in c["shifts"])
        span = sum(s["kpis"]["shift_s"] for s in c["shifts"])
        if c.get("summary") and abs(round(k / span * 3600, 1)
                                    - c["summary"]["modules_per_hour"]) > 0.051:
            problems.append(f"{name}: the pooled rate does not reproduce its summary")
    return {"problems": problems, "notes": notes}


# --------------------------------------------------------------------------- the measures
def throughput(res: dict, seeds: list[int]) -> dict:
    sh = [s for s in res["shifts"] if s["config"]["seed"] in seeds]
    judged = sum(s["kpis"]["sorted"] for s in sh)
    span = sum(s["kpis"]["shift_s"] for s in sh)
    return {"shifts": sorted(seeds), "judged": judged, "shift_s": round(span, 1),
            "per_hour": round(judged / span * 3600.0, 2) if span else None,
            "not_tested": sum(s["kpis"]["not_tested"] for s in sh),
            # beside C2, descriptive (kpis since the d832398 bug hunt; None in older results)
            **{k: sum(s["kpis"][k] for s in sh) if all(k in s["kpis"] for s in sh) else None
               for k in ("not_tested_verdict", "never_tested")},
            "per_shift": {s["config"]["seed"]: s["kpis"]["modules_per_hour"] for s in sh}}


def _stats(xs) -> dict:
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "median": round(float(np.median(xs)), 1),
            "p90": round(float(np.percentile(xs, 90)), 1), "max": round(max(xs), 1),
            "over_30n": sum(x > 30.0 for x in xs), "over_50n": sum(x > 50.0 for x in xs)}


def tray_forces(res: dict) -> list[float]:
    """Each PASS or REWORK place's peak module-tray force, one instrument for every actor: the
    cell's own TrayForceWatch over the whole place job (`tray_force`, the cell's force_watch
    "2ms": decision 5). (A shift without it: the scripted place's own TrayForceWatch,
    `peak_force`, or a learned place's env watch, `skill.peak_force`.)"""
    out = []
    for s in res["shifts"]:
        for m in s["modules"]:
            for p in m.get("places", []):
                if p.get("where") not in ("pass_tray", "rework_tray"):
                    continue
                f = p.get("tray_force",
                          p.get("peak_force", (p.get("skill") or {}).get("peak_force")))
                if f is not None:
                    out.append(f)
    return out


HANDOFF_BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, float("inf")))


def _bin_label(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g} mm" if hi != float("inf") else f">{lo:g} mm"


def handoff_errors(res: dict) -> dict:
    """Each place hand-off's in-hand belief error (`handoff_error_xy_mm`: truth minus belief,
    horizontal, mm; the user's decision of 2026-12-08, a measurement only): its distribution,
    how many over 3 mm, and the place's outcome ("ok": the module in its place) by error bin,
    over every place and over the trays' alone."""
    rows = [(float(p["handoff_error_xy_mm"]), bool(p.get("ok")), p.get("where"))
            for s in res["shifts"] for m in s["modules"] for p in m.get("places", [])
            if p.get("handoff_error_xy_mm") is not None]
    out: dict = {"n": len(rows)}
    if not rows:
        return out
    e = [r[0] for r in rows]
    out.update({"median_mm": round(float(np.median(e)), 2),
                "p90_mm": round(float(np.percentile(e, 90)), 2), "max_mm": round(max(e), 2),
                "over_3mm": sum(x > 3.0 for x in e)})
    for name, keep in (("all", lambda w: True), ("trays", lambda w: w != "fail_bin")):
        out[f"by_bin_{name}"] = {
            _bin_label(lo, hi): {"places": sum(1 for x, _, w in rows if keep(w) and lo <= x < hi),
                                 "ok": sum(1 for x, ok, w in rows
                                           if keep(w) and lo <= x < hi and ok)}
            for lo, hi in HANDOFF_BINS}
    return out


def job_times(res: dict) -> dict:
    sk = res["summary"]["skills"]
    judged = res["summary"]["sorted"]
    return {j: {"jobs": sk[j]["n"], "median_s": sk[j]["median_s"], "total_s": sk[j]["total_s"],
                "per_judged_s": round(sk[j]["total_s"] / judged, 2) if judged else None}
            for j in JOBS}


def quality(res: dict) -> dict:
    """C3 for one cell, pooled over its shifts."""
    s = res["summary"]
    mods = [m for sh in res["shifts"] for m in sh["modules"]]
    inserts = [i["peak_force"] for m in mods for i in m["inserts"]]
    unloads = [u["peak_force"] for m in mods for u in m.get("unloads", [])]
    util = Counter()
    for sh in res["shifts"]:
        for k, v in sh["kpis"]["utilization"].items():
            util[k] += v / len(res["shifts"])
    return {
        "judged": s["sorted"], "modules": s["modules"],
        "escapes": s["escapes"], "false_rejects": s["false_rejects"],
        "false_rejects_by_reason": s["false_rejects_by_reason"],
        "sort_correct_rate": s["sort_correct_rate"], "not_sorted": s["not_sorted"],
        "not_tested": s["not_tested"], "not_tested_by_reason": s["not_tested_by_reason"],
        "operator_interventions": s["operator_interventions"],
        "failures_by_stage": s["failures_by_stage"],
        # (the insertion's every 2 ms with the cell's force_watch "2ms", decision 6)
        "nest_force": {"insertion": _stats(inserts), "unload_2ms": _stats(unloads)},
        "tray_force": _stats(tray_forces(res)),
        "handoff_error": handoff_errors(res),
        "robot_time_per_job": job_times(res),
        "activity_total_s": s["activity_total_s"],
        "utilization_mean": s["utilization_mean"],
        "utilization_by_tester": {k: round(v, 4) for k, v in sorted(util.items())},
        "doors": {"moves": s["doors"]["moves"], "failed": s["doors"]["failed"],
                  "slams": s["doors"]["slams"],
                  "peak_force": {k: [v["peak_force_median"], v["peak_force_max"]]
                                 for k, v in s["doors"]["by_kind_command"].items()}},
        "learned_skills": {j: s["skills"][j].get("skill") for j in JOBS
                           if s["skills"][j].get("skill")},
        "lead_time_median_s": [sh["kpis"]["lead_time_median_s"] for sh in res["shifts"]],
        "insertion_first_try_rate": s["insertion_first_try_rate"],
    }


def report(cells: dict[str, dict], dev: bool = False, defs: dict | None = None) -> dict:
    defs = defs or vc.DEFINITIONS
    out = {"integrity": integrity(cells, dev, defs), "C1": {}, "C2": {}, "C3": {}, "C4": {},
           "C5": {}, "pending": []}
    fair = cells.get("fair")
    for name in vc.cell_names(defs):
        if name not in cells:
            out["pending"].append(name)
    for name, c in cells.items():
        out["C3"][name] = quality(c)
    for seed in defs["policy_seeds"]:
        v42 = cells.get(f"v42_seed{seed}")
        key = f"seed{seed}"
        if v42 is None or fair is None:
            out["C1"][key] = out["C2"][key] = "PENDING"
        else:
            common = sorted(set(shift_seeds(v42)) & set(shift_seeds(fair)))
            a, b = throughput(v42, common), throughput(fair, common)
            above = sum(a["per_shift"][s] > b["per_shift"][s] for s in common)
            out["C1"][key] = {"shifts": common, "v42": a["per_hour"], "fair": b["per_hour"],
                              "change_pct": round(100 * (a["per_hour"] / b["per_hour"] - 1), 1),
                              "met": a["per_hour"] > b["per_hour"],
                              "shifts_above": f"{above} of {len(common)}"}
            out["C2"][key] = {"shifts": common, "v42": a["not_tested"], "fair": b["not_tested"],
                              "met": a["not_tested"] <= b["not_tested"],
                              "beside": {k: {"v42": a[k], "fair": b[k]}
                                         for k in ("not_tested_verdict", "never_tested")}}
        v41 = cells.get(f"v41style_seed{seed}")
        if v41 is None:
            out["C4"][key] = "PENDING"
        else:
            row = {"v41style": throughput(v41, shift_seeds(v41)),
                   "robot_time_per_job": job_times(v41)}
            if v42 is not None:
                common = sorted(set(shift_seeds(v42)) & set(shift_seeds(v41)))
                a, b = throughput(v42, common), throughput(v41, common)
                row["v42_minus_v41style_per_hour"] = round(a["per_hour"] - b["per_hour"], 2)
                row["v42_minus_v41style_not_tested"] = a["not_tested"] - b["not_tested"]
            if fair is not None:
                common = sorted(set(shift_seeds(fair)) & set(shift_seeds(v41)))
                row["v41style_minus_fair_per_hour"] = round(
                    throughput(v41, common)["per_hour"] - throughput(fair, common)["per_hour"], 2)
            out["C4"][key] = row
        out["C5"][key] = {}
        for skill in vc.loo_skills(defs):       # (none for the presentation or the unload)
            loo = cells.get(f"loo_{skill}_seed{seed}")
            if loo is None:
                out["C5"][key][skill] = "PENDING"
                continue
            row = {"loo": throughput(loo, shift_seeds(loo)),
                   "job_time": job_times(loo)[skill]}
            if v42 is not None:
                common = sorted(set(shift_seeds(v42)) & set(shift_seeds(loo)))
                a, b = throughput(v42, common), throughput(loo, common)
                row["skill_adds_per_hour"] = round(a["per_hour"] - b["per_hour"], 2)
                row["skill_adds_not_tested"] = a["not_tested"] - b["not_tested"]
                row["v42_job_time"] = job_times(v42)[skill]
            out["C5"][key][skill] = row
    return out


def markdown(rep: dict, dev: bool) -> str:
    L = [f"# v4.2 cell report{' (DEVELOPMENT: not final)' if dev else ''}", ""]
    ig = rep["integrity"]
    L.append("## Integrity")
    L += [f"- PROBLEM: {p}" for p in ig["problems"]] or ["- every check passed"]
    L += [f"- note: {n}" for n in ig["notes"]]
    if rep["pending"]:
        L.append(f"- pending cells: {', '.join(rep['pending'])}")
    L += ["", "## C1 throughput and C2 modules not tested (each training seed separately)", "",
          "| seed | v4.2 judged/h | fair judged/h | change | shifts above | C1 | not tested "
          "v4.2 / fair | C2 |", "|---|---|---|---|---|---|---|---|"]
    for key, c1 in rep["C1"].items():
        if c1 == "PENDING":
            L.append(f"| {key} | PENDING | | | | | | |")
            continue
        c2 = rep["C2"][key]
        L.append(f"| {key} | {c1['v42']} | {c1['fair']} | {c1['change_pct']:+.1f} % | "
                 f"{c1['shifts_above']} | **{'MET' if c1['met'] else 'MISSED'}** | "
                 f"{c2['v42']} / {c2['fair']} | **{'MET' if c2['met'] else 'MISSED'}** |")
    L += ["", "Beside C2 (descriptive, no bar; v4.2 / fair): every \"not tested\" verdict, "
          "wherever the module ended; every readable module taken with no test result that was "
          "not judged (operator clears included)."]
    for key, c2 in rep["C2"].items():
        if c2 != "PENDING":
            bs = c2.get("beside", {})
            L.append(f"- {key}: not-tested verdicts "
                     f"{bs.get('not_tested_verdict', {}).get('v42')} / "
                     f"{bs.get('not_tested_verdict', {}).get('fair')}; never tested "
                     f"{bs.get('never_tested', {}).get('v42')} / "
                     f"{bs.get('never_tested', {}).get('fair')}")
    L += ["", "## C3 quality (reported, no bar)", "",
          "| cell | judged | escapes | false rejects | sort correct | not tested | not sorted |"
          " operator | insertion 2 ms med/p90/max (>50) | unload 2 ms med/p90/max (>50) | tray"
          " 2 ms med/p90/max (>50) | utilisation |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, q in rep["C3"].items():
        ins, un, tr = q["nest_force"]["insertion"], q["nest_force"]["unload_2ms"], q["tray_force"]
        f = lambda s: (f"{s['median']}/{s['p90']}/{s['max']} ({s['over_50n']})"  # noqa: E731
                       if s["n"] else "-")
        L.append(f"| {name} | {q['judged']}/{q['modules']} | {q['escapes']} | "
                 f"{q['false_rejects']} | {q['sort_correct_rate']} | {q['not_tested']} | "
                 f"{q['not_sorted']} | {q['operator_interventions']} | "
                 f"{f(ins)} | {f(un)} | {f(tr)} | "
                 f"{q['utilization_mean']} |")
    L += ["", "Place hand-off in-hand belief error (truth minus belief, horizontal; a measurement"
          " only): places, median/p90/max mm, over 3 mm, and places in their place / places by"
          " error bin (every place; the trays' in brackets):", "",
          "| cell | places | median/p90/max mm | over 3 mm | "
          + " | ".join(_bin_label(lo, hi) for lo, hi in HANDOFF_BINS) + " |",
          "|---|---|---|---|" + "---|" * len(HANDOFF_BINS)]
    for name, q in rep["C3"].items():
        h = q.get("handoff_error") or {"n": 0}
        if not h["n"]:
            L.append(f"| {name} | 0 | - | - |" + " - |" * len(HANDOFF_BINS))
            continue
        a, t = h["by_bin_all"], h["by_bin_trays"]
        L.append(f"| {name} | {h['n']} | {h['median_mm']}/{h['p90_mm']}/{h['max_mm']} | "
                 f"{h['over_3mm']} | " + " | ".join(
                     f"{a[k]['ok']}/{a[k]['places']} ({t[k]['ok']}/{t[k]['places']})"
                     for k in a) + " |")
    L += ["", "Robot time per job (total s over the shifts; median s per job):", "",
          "| cell | " + " | ".join(JOBS) + " |", "|---|" + "---|" * len(JOBS)]
    for name, q in rep["C3"].items():
        t = q["robot_time_per_job"]
        L.append(f"| {name} | " + " | ".join(f"{t[j]['total_s']} ({t[j]['median_s']})"
                                            for j in JOBS) + " |")
    L += ["", "Failures by stage: " + "; ".join(f"{n} {q['failures_by_stage']}"
                                               for n, q in rep["C3"].items())]
    L += ["", "## C4 what v4.2 adds (reported, no bar)", ""]
    for key, row in rep["C4"].items():
        if row == "PENDING":
            L.append(f"- {key}: PENDING")
            continue
        L.append(f"- {key}: v4.1-style {row['v41style']['per_hour']} judged/h, "
                 f"{row['v41style']['not_tested']} not tested; v4.2 minus v4.1-style "
                 f"{row.get('v42_minus_v41style_per_hour', 'PENDING')} /h; v4.1-style minus "
                 f"fair {row.get('v41style_minus_fair_per_hour', 'PENDING')} /h")
    L += ["", "## C5 which skill moves the cell (leave one out; reported, no bar)", ""]
    for key, skills in rep["C5"].items():
        for skill, row in skills.items():
            if row == "PENDING":
                L.append(f"- {key}, {skill}: PENDING")
                continue
            L.append(f"- {key}, {skill} scripted: {row['loo']['per_hour']} judged/h, "
                     f"{row['loo']['not_tested']} not tested; the learned {skill} adds "
                     f"{row.get('skill_adds_per_hour', 'PENDING')} /h; its job "
                     f"{row['job_time']['median_s']} s median scripted, "
                     f"{(row.get('v42_job_time') or {}).get('median_s', 'PENDING')} s learned")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", nargs="?", type=Path, default=RESULTS)
    p.add_argument("--files", nargs="+", type=Path,
                   help="these result files instead of a directory's (with --dev)")
    p.add_argument("--json", type=Path)
    p.add_argument("--md", type=Path)
    p.add_argument("--dev", action="store_true",
                   help="development or smoke shifts: never a final result")
    a = p.parse_args(argv)
    if a.files and not a.dev:
        p.error("--files is for development shifts (--dev); the final shifts are read whole")
    cells, dup = load_cells(a.results, a.files)
    rep = report(cells, a.dev)
    rep["integrity"]["problems"] = dup + rep["integrity"]["problems"]
    md = markdown(rep, a.dev)
    print(md)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, default=str))
    if a.md:
        a.md.write_text(md)


if __name__ == "__main__":
    main()
