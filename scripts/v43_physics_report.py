"""v4.3 phase 4: the physics cells' shifts scored as docs/v4_3_targets.md section 5.4 fixes them
(C1, C2, C3, C6), written before any final-shift result exists (docs/v4_3_tooling.md).

Reads scripts/run_v43_cell.py's results (scripts/final_cell_v43.sh's RESULTS_DIR, default
results/v4/v43_cell/final), each keyed by its v4.3 cell (`v43_cell`): `fair`, and per training
seed S `v42_seedS` (svf) and `allrl_seedS` (the learned scheduler). A result that needs a missing
cell is PENDING.

The measures (v4.2's definitions, scripts/v42_cell_report.py: a judged module is sorted to the
PASS tray or the FAIL bin; a pooled rate is the judged modules over the summed shift time):
- **C1**, each training seed: the all-RL cell's pooled rate against the fair scripted cell's
  (svf) on the same shifts; and on how many shifts it is higher (descriptive).
- **C2**, pooled: the all-RL cell's modules not tested against the fair cell's.
- **C3** (reported, no bar), per cell: v4.2's quality block (escapes, false rejects, sort
  correctness, force watches, failures by stage, robot time per job, tester utilisation, lead
  time, ...), and for the all-RL cells the scheduler's decisions (per shift, invalid, the share
  svf would make; the full summary is scripts/v43_decision_log.py's).
- **C6** (the gap check), each training seed: the all-RL cell against the v4.2 cell under svf on
  the same shifts, beside the model's prediction for the same cells (the one-shot's S-45 paired
  difference against svf on cell v42_seedS, 30-module shifts: `--model-rules`, `--model-policy`).
- **Descriptive only** (docs/v4_3_plan.md section 13, the note of 2026-12-19; no bar, no target,
  no verdict; beside C3, never a result): the insertion after an unjam by the unjam's held tilt,
  and the extra unloads by the module's tilt in the nest, per cell and pooled, from the records'
  `tilt_deg` (evaluation/v43_tilt.py). Development and final shifts are each read on their own.

**The bars are read from docs/v4_3_targets.md section 5.4**, never written here: C1 "higher",
C2 "no more than", C6's gap margin (the "more than **X %** below" in its row). **A verdict is
given only** for final shifts and only when the targets file is approved (its line "*Approved by
the user on <date>") and holds no TBD; until then every number is reported with no verdict. With
an approved file whose bars cannot be read, it refuses.

**Refuses** (exit 1, nothing written; every reason printed) on any mismatch: the results' commits
differ, a tree not clean, MUJOCO_GL not egl; a cell name, its v4.2 cell or its scheduler not the
v4.3 cell's; a repeated shift seed; other hidden truths on a shift than the other cells'; other
conditions; a pooled rate that does not reproduce its summary; an all-RL shift without its
decision log; v4.2's final seeds (2001-2006) anywhere. For final shifts also: not --final-shift,
seeds not 3001-3006, not 30 modules, non-binding, a learned slot not its seed's lock, visit times
not the cell lock's (sha256), and for the all-RL cell a scheduler not the scheduler lock's (its
final checkpoint's sha256) or a lock other than configs/scheduler_locks.yaml's now. `--dev`
(development shifts 100-119 only: it refuses the final seeds) relaxes the final shifts' checks
and never gives a verdict.

  uv run python scripts/v43_physics_report.py [RESULTS_DIR] [--json PATH] [--md PATH]
      [--model-rules <one-shot rules json> --model-policy seed0=<json> ...] [--dev]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from v42_cell_report import TRUTH, quality, shift_seeds, throughput  # noqa: E402

from polypanda.evaluation import v42_cell as vc  # noqa: E402
from polypanda.evaluation import v43_cell as v43  # noqa: E402
from polypanda.evaluation import v43_tilt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("results/v4/v43_cell/final")
TARGETS = ROOT / "docs" / "v4_3_targets.md"
APPROVED = re.compile(r"^\*Approved by the user on \d{4}-\d{2}-\d{2}", re.MULTILINE)
SEEDS = (0, 1, 2)
PHYSICS_MODULES = 30


# --------------------------------------------------------------------------- the bars
def read_bars(path: Path = TARGETS) -> dict:
    """The physics bars of docs/v4_3_targets.md section 5.4, and whether they may be applied:
    the file approved and no TBD in it (as scripts/scheduler_round_check.py reads it)."""
    text = Path(path).read_text()
    out = {"file": str(path), "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
           "approved": bool(APPROVED.search(text)), "tbd": "TBD" in text, "C1": None,
           "C2": None, "C6_gap_pct": None, "problems": []}
    m = re.search(r"^### 5\.4.*?$(.*?)(?=^##)", text + "\n##", re.MULTILINE | re.DOTALL)
    if not m:
        out["problems"].append(f"{path}: no section 5.4 (the physics checks)")
        return out
    rows = {}
    for line in m.group(1).splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) >= 3 and re.fullmatch(r"C\d", cols[0]):
            rows[cols[0]] = cols[2]
    c1, c2, c6 = rows.get("C1", ""), rows.get("C2", ""), rows.get("C6", "")
    if re.search(r"\bhigher\b", c1):
        out["C1"] = "higher"
    else:
        out["problems"].append(f"section 5.4: C1's bar {c1!r} is not \"higher\"")
    if re.search(r"\bno more than\b", c2):
        out["C2"] = "no more than"
    else:
        out["problems"].append(f"section 5.4: C2's bar {c2!r} is not \"no more than\"")
    g = re.search(r"more than \**\s*([0-9]+(?:\.[0-9]+)?)\s*%\**\s*below", c6)
    if g:
        out["C6_gap_pct"] = float(g.group(1))
    else:
        out["problems"].append(f"section 5.4: C6's gap margin not found in {c6!r}")
    out["apply"] = out["approved"] and not out["tbd"]
    return out


# --------------------------------------------------------------------------- the results
def load_cells(results_dir: Path | None = None,
               files: list[Path] | None = None) -> tuple[dict[str, dict], list[str]]:
    cells, problems = {}, []
    for f in files or sorted(Path(results_dir).glob("*.json")):
        d = json.loads(f.read_text())
        name = d.get("v43_cell")
        if name is None:
            continue
        if name in cells:
            problems.append(f"two results of {name}: {cells[name]['_file']} and {f.name}")
            continue
        cells[name] = d | {"_file": f.name}
    return cells, problems


def integrity(cells: dict[str, dict], dev: bool = False, defs: dict | None = None,
              entry: dict | None = None) -> dict:
    """Every reason the results may not be scored (problems), and notes."""
    from polypanda.scheduling import v43_lock as lk
    problems, notes = [], []
    if not cells:
        return {"problems": ["no v4.3 cell results found"], "notes": notes}
    commits = {n: c["git"]["commit"] for n, c in cells.items()}
    if len(set(commits.values())) > 1:
        problems.append(f"the cells record different commits: {commits}")
    truths: dict[int, tuple] = {}
    conditions = None
    for name, c in cells.items():
        try:
            kind, base, seed = v43.parse(name)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        args = c.get("args") or {}
        if c["git"].get("dirty") is not False:
            (notes if dev else problems).append(f"{name}: not run from a clean tree")
        if (c.get("env") or {}).get("MUJOCO_GL") != "egl":
            problems.append(f"{name}: MUJOCO_GL {(c.get('env') or {}).get('MUJOCO_GL')!r}, "
                            "not egl")
        if (c.get("cell") or {}).get("name") != base:
            problems.append(f"{name}: runs the v4.2 cell {(c.get('cell') or {}).get('name')!r}, "
                            f"not {base}")
        seeds = shift_seeds(c)
        if len(set(seeds)) != len(seeds):
            problems.append(f"{name}: a shift seed is repeated: {seeds}")
        v42_final = sorted(set(seeds) & set(vc.FINAL_SEEDS))
        if v42_final:
            problems.append(f"{name}: v4.2's final shifts {v42_final} are never v4.3's")
        sizes = {s["config"]["n"] for s in c["shifts"]}
        want_sched = v43.scheduler_of(name)
        for s in c["shifts"]:
            got = s["config"].get("scheduler")
            if got != want_sched:
                problems.append(f"{name}, shift {s['config']['seed']}: scheduler {got!r}, not "
                                f"{want_sched}")
            if want_sched == "policy" and not s.get("decisions"):
                problems.append(f"{name}, shift {s['config']['seed']}: no decision log")
        if want_sched == "policy" and not c.get("scheduler"):
            problems.append(f"{name}: no scheduler record")
        if dev:
            if args.get("final_shift"):
                problems.append(f"{name}: final shifts are never read with --dev")
            problems += [f"{name}: {x}" for x in v43.dev_seed_problems(seeds)]
            if c.get("binding") is not True:
                notes.append(f"{name}: NON-BINDING ({c['cell'].get('non_binding')}"
                             + (", a scheduler not the lock's" if want_sched == "policy"
                                and not (c.get("scheduler") or {}).get("locked") else "") + ")")
        else:
            if args.get("final_shift") is not True:
                problems.append(f"{name}: not run with --final-shift")
            if sorted(seeds) != list(v43.FINAL_SEEDS):
                problems.append(f"{name}: shifts {seeds}, not {list(v43.FINAL_SEEDS)}")
            if sizes != {v43.FINAL_MODULES}:
                problems.append(f"{name}: {sorted(sizes)} modules per shift, not "
                                f"{v43.FINAL_MODULES}")
            if c.get("binding") is not True:
                problems.append(f"{name}: non-binding ({c['cell'].get('non_binding')})")
            for slot, rec in (c.get("skills") or {}).items():
                if "run" in rec and seed is not None and rec.get("locked_seed") != seed:
                    problems.append(f"{name}: the {slot} is not seed {seed}'s lock "
                                    f"({rec.get('locked_seed')})")
            lock = vc.visit_times_lock(base, defs)
            vt = c.get("visit_times") or {}
            if lock is None or vt.get("sha256") != lock["sha256"]:
                problems.append(f"{name}: visit times {vt} are not the cell lock's ({lock})")
            if want_sched == "policy":
                srec = c.get("scheduler") or {}
                if entry is None:
                    problems.append("no scheduler lock (configs/scheduler_locks.yaml)")
                else:
                    plain = json.loads(json.dumps(entry, default=str))   # (as the result has it)
                    if c.get("scheduler_lock") != plain:
                        problems.append(f"{name}: ran under another scheduler lock than "
                                        "configs/scheduler_locks.yaml's now")
                    want = (entry.get("seeds") or {}).get(seed) or []
                    got = [srec.get("model_sha256"), srec.get("vecnormalize_sha256")]
                    if not srec.get("locked") or list(want) != got:
                        problems.append(f"{name}: the scheduler {srec.get('run')} {got} is not "
                                        f"the lock's of seed {seed} {list(want)}")
                    problems += [f"{name}: {x}" for x in lk.entry_problems(entry)]
        if conditions is None:
            conditions = c["cell"]["conditions"]
        elif c["cell"]["conditions"] != conditions:
            problems.append(f"{name}: other conditions than the other cells'")
        for s in c["shifts"]:
            t = tuple(tuple(m.get(k) for k in TRUTH) for m in s["modules"])
            sd = s["config"]["seed"]
            if sd in truths and truths[sd] != t:
                problems.append(f"{name}, shift {sd}: other hidden truths than the other cells'")
            truths.setdefault(sd, t)
        k = sum(s["kpis"]["sorted"] for s in c["shifts"])
        span = sum(s["kpis"]["shift_s"] for s in c["shifts"])
        if c.get("summary") and span and abs(round(k / span * 3600, 1)
                                             - c["summary"]["modules_per_hour"]) > 0.051:
            problems.append(f"{name}: the pooled rate does not reproduce its summary")
    return {"problems": sorted(set(problems), key=problems.index), "notes": notes}


# --------------------------------------------------------------------------- the model's side
def model_prediction(rules: dict, policies: dict[str, dict]) -> tuple[dict, list[str]]:
    """Per seed: the one-shot's paired difference (%) of the locked scheduler against svf, S-45,
    on its own v4.2 cell (v42_seedS), 30-module shifts (the physics length)."""
    from scheduler_v43_report import pairing_problems

    from polypanda.scheduling import v43_eval as ev
    out, problems = {}, []
    if rules.get("set") != "final":
        problems.append("the model's prediction is the final set's one-shot, not "
                        f"{rules.get('set')!r}")
    if rules.get("set_digest") != ev.DIGESTS.get(rules.get("set"), "?"):
        problems.append("the one-shot's set digest is not the committed set's")
    for name, pol in policies.items():
        bad = pairing_problems(rules, pol)
        seed = pol.get("policy_seed")
        if name != f"seed{seed}":
            bad.append(f"--model-policy {name}= holds seed {seed}'s run")
        if bad:
            problems += [f"{name}: {b}" for b in bad]
            continue
        cell = f"v42_seed{seed}"
        try:
            p = pol["results"]["s45"][cell]
            s = rules["results"]["s45"][cell][ev.SVF]
        except KeyError:
            problems.append(f"{name}: no S-45 result on {cell}")
            continue
        keep = [i for i, n in enumerate(p["lengths"]) if n == PHYSICS_MODULES]
        pr = ev.paired([p["per_shift"]["jph"][i] for i in keep],
                       [s["per_shift"]["jph"][i] for i in keep])
        out[name] = {"cell": cell, "scenario": "s45", "modules": PHYSICS_MODULES,
                     "shifts": len(keep), "vs_svf_mean_%": pr["mean_%"], "ci95_%": pr["ci95_%"]}
    return out, problems


# --------------------------------------------------------------------------- the report
def _exact_rate(res: dict, seeds: list[int]) -> float | None:
    """The pooled rate unrounded (throughput()'s per_hour before its rounding to 2 decimals),
    so the write-up can round a tie such as 59.85 from the real number
    (scripts/fill_v43_writeup.py)."""
    sh = [s for s in res["shifts"] if s["config"]["seed"] in seeds]
    span = sum(s["kpis"]["shift_s"] for s in sh)
    return sum(s["kpis"]["sorted"] for s in sh) / span * 3600.0 if span else None


def _compare(a: dict, b: dict) -> dict:
    common = sorted(set(shift_seeds(a)) & set(shift_seeds(b)))
    x, y = throughput(a, common), throughput(b, common)
    ea, eb = _exact_rate(a, common), _exact_rate(b, common)
    above = sum(x["per_shift"][s] > y["per_shift"][s] for s in common)
    exact = (100 * (x["per_hour"] / y["per_hour"] - 1)
             if x["per_hour"] and y["per_hour"] else None)
    # change_pct is rounded for reading; a bar is compared with the unrounded change
    # (2026-12-19: rounded first, -3.004 % read "no gap" against C6's 3 %).
    # *_exact (the write-up's tie-break, scripts/fill_v43_writeup.py): the same change and
    # rates from the rates before their rounding to 2 decimals; reported, never a bar.
    return {"shifts": common, "a": x, "b": y, "a_exact": ea, "b_exact": eb,
            "change_pct": round(exact, 2) if exact is not None else None,
            "change_pct_unrounded": exact,
            "change_pct_exact": 100 * (ea / eb - 1) if ea and eb else None,
            "shifts_above": f"{above} of {len(common)}"}


def scheduler_block(res: dict) -> dict:
    dec = [d for s in res["shifts"] for d in s.get("decisions") or []]
    same = [d for d in dec if d.get("svf") is not None]
    return {"decisions": len(dec),
            "per_shift": round(len(dec) / len(res["shifts"]), 2) if res["shifts"] else None,
            "invalid": sum(not d["valid"] for d in dec),
            "same_as_svf": f"{sum(d['tester'] == d['svf'] for d in same)} of {len(same)}"}


def report(cells: dict[str, dict], bars: dict, dev: bool = False,
           model: dict | None = None) -> dict:
    verdicts = bars.get("apply", False) and not dev
    why = ("" if verdicts else "DEVELOPMENT shifts: never a verdict" if dev else
           "no verdict: docs/v4_3_targets.md is " + ("not approved" if not bars["approved"]
                                                    else "not filled in (TBD)"))
    out = {"bars": bars, "verdicts": verdicts, "no_verdict_reason": why or None, "C1": {},
           "C2": {}, "C3": {}, "C6": {}, "pending": [], "model_prediction": model or {}}
    for name in v43.cell_names(SEEDS):
        if name not in cells:
            out["pending"].append(name)
    for name, c in cells.items():
        out["C3"][name] = quality(c)
        if v43.scheduler_of(name) == "policy":
            out["C3"][name]["scheduler"] = scheduler_block(c)
    fair = cells.get("fair")
    for s in SEEDS:
        key = f"seed{s}"
        allrl, v42 = cells.get(f"allrl_seed{s}"), cells.get(f"v42_seed{s}")
        if allrl is None or fair is None:
            out["C1"][key] = out["C2"][key] = "PENDING"
        else:
            cmp_ = _compare(allrl, fair)
            a, b = cmp_["a"], cmp_["b"]
            out["C1"][key] = {"shifts": cmp_["shifts"], "allrl": a["per_hour"],
                              "fair": b["per_hour"], "change_pct": cmp_["change_pct"],
                              "allrl_exact": cmp_["a_exact"], "fair_exact": cmp_["b_exact"],
                              "change_pct_exact": cmp_["change_pct_exact"],
                              "shifts_above": cmp_["shifts_above"],
                              "met": (a["per_hour"] > b["per_hour"]) if verdicts else None}
            out["C2"][key] = {"shifts": cmp_["shifts"], "allrl": a["not_tested"],
                              "fair": b["not_tested"],
                              "met": (a["not_tested"] <= b["not_tested"]) if verdicts else None}
        if allrl is None or v42 is None:
            out["C6"][key] = "PENDING"
        else:
            cmp_ = _compare(allrl, v42)
            gap = bars.get("C6_gap_pct")
            row = {"shifts": cmp_["shifts"], "allrl": cmp_["a"]["per_hour"],
                   "v42_svf": cmp_["b"]["per_hour"], "change_pct": cmp_["change_pct"],
                   "change_pct_unrounded": cmp_["change_pct_unrounded"],
                   "allrl_exact": cmp_["a_exact"], "v42_svf_exact": cmp_["b_exact"],
                   "change_pct_exact": cmp_["change_pct_exact"],
                   "shifts_above": cmp_["shifts_above"],
                   "not_tested": [cmp_["a"]["not_tested"], cmp_["b"]["not_tested"]],
                   "gap_margin_pct": gap,
                   "gap_found": (cmp_["change_pct_unrounded"] < -gap) if verdicts else None,
                   "model_prediction": (model or {}).get(key, "PENDING (the one-shot)")}
            out["C6"][key] = row
    out["tilt_descriptive"] = v43_tilt.report(cells, dev)     # (no bar: never in a verdict)
    return out


def _v(x) -> str:
    return "-" if x is None else ("MET" if x else "MISSED")


def markdown(rep: dict, dev: bool) -> str:
    L = [f"# v4.3 physics report{' (DEVELOPMENT: not final, no verdict)' if dev else ''}", ""]
    b = rep["bars"]
    L.append(f"Bars from {b['file']} (sha256 {b['sha256']}) section 5.4: C1 {b['C1']}, C2 "
             f"{b['C2']}, C6 gap if more than {b['C6_gap_pct']} % below svf. "
             + ("Verdicts given." if rep["verdicts"] else rep["no_verdict_reason"] + "."))
    if rep["pending"]:
        L.append(f"Pending cells: {', '.join(rep['pending'])}")
    L += ["", "## C1 throughput and C2 modules not tested (all-RL against the fair cell, svf)", "",
          "| seed | all-RL judged/h | fair judged/h | change | shifts above | C1 | not tested "
          "all-RL / fair | C2 |", "|---|---|---|---|---|---|---|---|"]
    for key, c1 in rep["C1"].items():
        if c1 == "PENDING":
            L.append(f"| {key} | PENDING | | | | | | |")
            continue
        c2 = rep["C2"][key]
        L.append(f"| {key} | {c1['allrl']} | {c1['fair']} | {c1['change_pct']:+.1f} % | "
                 f"{c1['shifts_above']} | {_v(c1['met'])} | {c2['allrl']} / {c2['fair']} | "
                 f"{_v(c2['met'])} |")
    L += ["", "## C6 the gap check (all-RL against the v4.2 cell under svf)", "",
          "| seed | all-RL judged/h | v4.2 svf judged/h | change | shifts above | gap found | "
          "model's prediction (S-45, 30 modules) |", "|---|---|---|---|---|---|---|"]
    for key, r in rep["C6"].items():
        if r == "PENDING":
            L.append(f"| {key} | PENDING | | | | | |")
            continue
        m = r["model_prediction"]
        mp = (f"{m['vs_svf_mean_%']:+.2f} % {m['ci95_%']}" if isinstance(m, dict) else m)
        gf = "-" if r["gap_found"] is None else ("GAP" if r["gap_found"] else "no gap")
        L.append(f"| {key} | {r['allrl']} | {r['v42_svf']} | {r['change_pct']:+.1f} % | "
                 f"{r['shifts_above']} | {gf} | {mp} |")
    L += ["", "## C3 quality (reported, no bar)", "",
          "| cell | judged | escapes | false rejects | sort correct | not tested | operator | "
          "utilisation | decisions (per shift, invalid, as svf) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, q in rep["C3"].items():
        sc = q.get("scheduler")
        s = (f"{sc['decisions']} ({sc['per_shift']}, {sc['invalid']}, {sc['same_as_svf']})"
             if sc else "svf")
        L.append(f"| {name} | {q['judged']}/{q['modules']} | {q['escapes']} | "
                 f"{q['false_rejects']} | {q['sort_correct_rate']} | {q['not_tested']} | "
                 f"{q['operator_interventions']} | {q['utilization_mean']} | {s} |")
    L += ["", "Failures by stage: " + "; ".join(f"{n} {q['failures_by_stage']}"
                                               for n, q in rep["C3"].items())]
    if "tilt_descriptive" in rep:
        L += v43_tilt.markdown(rep["tilt_descriptive"])
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    from polypanda.scheduling import v43_lock as lk
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", nargs="?", type=Path, default=RESULTS)
    p.add_argument("--files", nargs="+", type=Path, help="these files (with --dev)")
    p.add_argument("--targets", type=Path, default=TARGETS)
    p.add_argument("--model-rules", type=Path)
    p.add_argument("--model-policy", nargs="+", default=[], help="seedS=<one-shot json>")
    p.add_argument("--json", type=Path)
    p.add_argument("--md", type=Path)
    p.add_argument("--dev", action="store_true",
                   help="development shifts (100-119): never a verdict")
    a = p.parse_args(argv)
    if a.files and not a.dev:
        p.error("--files is for development shifts (--dev); the final shifts are read whole")
    bars = read_bars(a.targets)
    cells, dup = load_cells(a.results, a.files)
    ig = integrity(cells, a.dev, None, lk.load_entry())
    problems = dup + ig["problems"]
    if bars.get("apply") and not a.dev:
        problems += bars["problems"]
    model, mp = {}, []
    if a.model_rules or a.model_policy:
        if not (a.model_rules and a.model_policy):
            problems.append("the model's prediction needs --model-rules and --model-policy")
        else:
            rules = json.loads(a.model_rules.read_text())
            pols = {k: json.loads(Path(v).read_text())
                    for k, v in (x.split("=", 1) for x in a.model_policy)}
            model, mp = model_prediction(rules, pols)
            problems += mp
    if problems:
        print("REFUSED, the physics report:\n  - " + "\n  - ".join(problems))
        return 1
    rep = report(cells, bars, a.dev, model)
    rep["integrity"] = ig
    md = markdown(rep, a.dev)
    print(md)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rep, indent=1, default=str))
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
