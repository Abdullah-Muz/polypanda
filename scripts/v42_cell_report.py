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
  moves failed, slams and peak forces. Beside them (descriptive, 2026-12-18), pooled and per
  shift: the pick's failures by the tester the module was picked for (first tries missed, as
  `failures_by_stage.pick`; modules lost after the second try, as the operator's "pick
  failed"; second tries recovered, the difference), and the picks of modules the scanner could
  not read (picked for the FAIL bin: held, failed). And (descriptive, 2026-12-19, every cell,
  the scripted place too; docs/v4_2_targets.md section 6): each place into the FAIL bin by the
  modules already in it (0-3; the bin is emptied at 4; the controller's count, `bin_before`):
  places, successes, landed, set down by the slot, and the mean place time
  (`fail_bin_by_fill`).
- **C4** (reported): the v4.1-style cell of seed S (learned door and insertion, the v4.2 jobs
  scripted) on the same shifts: throughput, not tested, robot time per job; and what the v4.2
  skills learned in the cell add (under outcome S the pick and the place: `loo_skills`): the
  v4.2 cell's rate minus the v4.1-style cell's, and the robot time per judged module they save
  (the clarification (a) of 2026-12-12).
- **C4 (b)** (approved 2026-12-12, descriptive, not a bar): beside each C4 and C5 difference,
  the paired per-shift differences of `kpis.modules_per_hour`, their mean, and the 95 %
  t-interval across the shifts (mean ± t(0.975, n-1) · sd / √n; 2.571 for six shifts). A
  difference is "within the shifts' noise" when that interval contains 0.
- **C5** (reported): each leave-one-out cell of seed S: throughput, not tested, and what that
  skill adds: the v4.2 cell's rate minus the leave-one-out cell's (and the job's robot time).
  A skill "moves the cell" (approved 2026-12-12) only if what it adds is positive on every
  training seed with the paired interval excluding 0 on each; otherwise "not shown on N
  shifts". If both qualify, the larger mean (over the seeds) is named, both numbers given
  (`C5_verdict`, outside `C5` so that C5's keys stay the training seeds' skills).

Integrity checks, printed first: one commit, clean trees, --final-shift, MUJOCO_GL egl, the
final shifts' seeds and size, every cell binding, the same hidden truths on each shift in every
cell, every cell's actors and conditions as its definition, each learned slot its lock of the
cell's own training seed, each cell's visit times the cell lock's, and every shift's end: each
module taken and ended judged, not tested or operator-cleared, no shift timed out (the cell's
end-of-shift invariant; under --dev a note, not a problem). `--dev` relaxes the
seeds, size, final flag, binding, locks and the cell lock (development and smoke shifts); it
never makes a result final. The exit code is 1 if the integrity check lists any problem (the
report, --json and --md are still written, to be read), else 0; notes and pending cells alone
exit 0.

  uv run python scripts/v42_cell_report.py [RESULTS_DIR] [--json PATH] [--md PATH] [--dev]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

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
            if (x := end_problem(s["kpis"])) is not None:
                (notes if dev else problems).append(f"{name}, shift {seed}: {x}")
        k = sum(s["kpis"]["sorted"] for s in c["shifts"])
        span = sum(s["kpis"]["shift_s"] for s in c["shifts"])
        if c.get("summary") and abs(round(k / span * 3600, 1)
                                    - c["summary"]["modules_per_hour"]) > 0.051:
            problems.append(f"{name}: the pooled rate does not reproduce its summary")
    return {"problems": problems, "notes": notes}


def end_problem(k: dict) -> str | None:
    """The end-of-shift invariant: every module taken, and each judged (PASS tray or FAIL bin),
    not tested (REWORK tray) or cleared by an operator (`not_sorted`); the shift not timed
    out. None if it holds."""
    lack = [x for x in ("modules", "sorted", "not_tested", "not_sorted") if x not in k]
    if lack:
        return f"the shift's kpis lack {lack}: its end cannot be checked"
    ended = k["sorted"] + k["not_tested"] + k["not_sorted"]
    if k.get("timed_out") or k.get("taken", k["modules"]) != k["modules"] \
            or ended != k["modules"]:
        return (f"the shift did not end every module: {k['modules']} modules, "
                f"{k.get('taken')} taken, {k['sorted']} judged + {k['not_tested']} not tested "
                f"+ {k['not_sorted']} operator-cleared = {ended}"
                f"{', timed out' if k.get('timed_out') else ''}")
    return None


# --------------------------------------------------------------------------- the measures
def throughput(res: dict, seeds: list[int]) -> dict:
    sh = [s for s in res["shifts"] if s["config"]["seed"] in seeds]
    judged = sum(s["kpis"]["sorted"] for s in sh)
    span = sum(s["kpis"]["shift_s"] for s in sh)
    return {"shifts": sorted(seeds), "judged": judged, "shift_s": round(span, 1),
            "per_hour": round(judged / span * 3600.0, 2) if span else None,
            # (unrounded, for a writer that rounds again: 59.85 to 1 decimal needs it)
            "per_hour_exact": judged / span * 3600.0 if span else None,
            "not_tested": sum(s["kpis"]["not_tested"] for s in sh),
            # beside C2, descriptive (kpis since the d832398 bug hunt; None in older results)
            **{k: sum(s["kpis"][k] for s in sh) if all(k in s["kpis"] for s in sh) else None
               for k in ("not_tested_verdict", "never_tested")},
            "per_shift": {s["config"]["seed"]: s["kpis"]["modules_per_hour"] for s in sh}}


def paired(a: dict, b: dict, seeds: list[int]) -> dict:
    """C4 (b) (approved 2026-12-12; descriptive, not a bar): a minus b shift by shift
    (`kpis.modules_per_hour`) on `seeds`, their mean and sd, and the 95 % t-interval of the
    mean (mean ± t(0.975, n-1) · sd / √n; 2.571 for six shifts). `within_noise`: the interval
    contains 0; `excludes_0_above`: its lower end is above 0 (C5's rule)."""
    ra = {s["config"]["seed"]: s["kpis"]["modules_per_hour"] for s in a["shifts"]}
    rb = {s["config"]["seed"]: s["kpis"]["modules_per_hour"] for s in b["shifts"]}
    d = [ra[s] - rb[s] for s in seeds]
    n = len(d)
    out = {"shifts": list(seeds),
           "per_shift": {s: round(x, 2) for s, x in zip(seeds, d, strict=True)}, "n": n,
           "mean": round(float(np.mean(d)), 2) if n else None, "sd": None, "ci95": None,
           "within_noise": None, "excludes_0_above": None}
    if n and not all(np.isfinite(x) for x in d):
        return out | {"mean": None, "note": "a shift's rate is not finite: no interval"}
    if n < 2:
        return out
    mean, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / float(np.sqrt(n))
    # (the flags read the interval as reported, to 0.01 /h, as C1 reads the pooled rates)
    lo, hi = round(mean - half, 2), round(mean + half, 2)
    return out | {"sd": round(sd, 2), "ci95": [lo, hi],
                  "within_noise": bool(lo <= 0.0 <= hi), "excludes_0_above": bool(lo > 0.0)}


def c5_verdict(c5: dict, seeds: list[str], skills: list[str]) -> dict:
    """C5 (approved 2026-12-12): a skill moves the cell only if what it adds (the v4.2 cell's
    pooled rate minus its leave-one-out cell's) is positive on every training seed, with the
    paired interval (C4 (b)) excluding 0 on each; otherwise "not shown". If more than one
    qualifies, the larger mean over the seeds is named, every number given."""
    out: dict = {"skills": {}, "named": None}
    for skill in skills:
        rows = [c5[k].get(skill) for k in seeds]
        if any(not isinstance(r, dict) or "skill_adds_per_hour" not in r for r in rows):
            out["skills"][skill] = "PENDING"
            continue
        adds = [r["skill_adds_per_hour"] for r in rows]
        moves = all(a > 0 and r["paired"]["excludes_0_above"] is True
                    for a, r in zip(adds, rows, strict=True))
        out["skills"][skill] = {"adds_per_hour": dict(zip(seeds, adds, strict=True)),
                                "ci95": {k: r["paired"]["ci95"]
                                         for k, r in zip(seeds, rows, strict=True)},
                                "n": {k: r["paired"]["n"]
                                      for k, r in zip(seeds, rows, strict=True)},
                                "mean_adds_per_hour": round(float(np.mean(adds)), 2),
                                "moves_the_cell": moves}
    if any(v == "PENDING" for v in out["skills"].values()):
        out["named"] = "PENDING"
        return out
    movers = {s: v["mean_adds_per_hour"] for s, v in out["skills"].items()
              if v["moves_the_cell"]}
    # (a tie of the means names both: the rule names "the larger", and there is none)
    top = [s for s, m in movers.items() if m == max(movers.values())] if movers else []
    out["named"] = " and ".join(top) or None
    ns = sorted({n for v in out["skills"].values() for n in v["n"].values()})
    shifts = f"{ns[0]}" if len(ns) == 1 else f"{ns[0]}-{ns[-1]}"
    out["wording"] = (f"the learned {out['named']} {'moves' if len(top) == 1 else 'move'} "
                      "the cell" if top else f"not shown on {shifts} shifts")
    return out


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


UNREADABLE = "unreadable"
PICK_ROW = ("first_try_missed", "lost", "recovered")


def pick_tester(m: dict) -> str:
    """The tester a module was picked for: its first pick's `for` (control/test_cell.pick_job;
    the second try's is the same since the retry fix of 2026-12-18, None before it), else the
    module's `tester` (set only once a pick held), "unreadable" for a module the scanner could
    not read (picked for the FAIL bin), "unknown" if neither records it."""
    if not (m.get("scan") or {}).get("read"):
        return UNREADABLE
    picks = m.get("picks") or [{}]
    return picks[0].get("for") or m.get("tester") or "unknown"


def _pick_rows(keys) -> dict:
    return {k: dict.fromkeys(PICK_ROW, 0) for k in keys}


def pick_failures(res: dict) -> dict:
    """Descriptive (2026-12-18): the pick's failures by the tester the module was picked for
    (`pick_tester`), from each shift's event stream: a "pick" event is a first try missed (the
    events `failures_by_stage.pick` counts), an operator's "pick failed" a module lost after
    the second try (`operator_by_reason["pick failed"]`); recovered is missed minus lost.
    Pooled and per shift; "unreadable": the modules the scanner could not read. `records_agree`:
    the same counts from the modules' pick records (the first try not held; the last not
    held)."""
    testers = sorted({t for sh in res["shifts"] for t in (sh["kpis"].get("utilization") or {})})
    pooled, per_shift, agree = _pick_rows(testers + [UNREADABLE]), {}, True
    for sh in res["shifts"]:
        mods = {m["index"]: m for m in sh["modules"]}
        rows = _pick_rows(testers + [UNREADABLE])
        for e in sh.get("events", []):
            if e["stage"] == "pick":
                col = "first_try_missed"
            elif e["stage"] == "operator" and e.get("why") == "pick failed":
                col = "lost"
            else:
                continue
            m = mods.get(e.get("module"))
            t = pick_tester(m) if m is not None else "unknown"
            rows.setdefault(t, dict.fromkeys(PICK_ROW, 0))[col] += 1
        rec = _pick_rows(rows)
        for m in sh["modules"]:
            p = m.get("picks") or []
            if p and not p[0].get("held"):
                rec.setdefault(pick_tester(m), dict.fromkeys(PICK_ROW, 0))["first_try_missed"] += 1
            if p and not p[-1].get("held"):
                rec.setdefault(pick_tester(m), dict.fromkeys(PICK_ROW, 0))["lost"] += 1
        for t, r in rows.items():
            r["recovered"] = r["first_try_missed"] - r["lost"]
            agree &= (rec[t]["first_try_missed"], rec[t]["lost"]) == (r["first_try_missed"],
                                                                      r["lost"])
            for k in PICK_ROW:
                pooled.setdefault(t, dict.fromkeys(PICK_ROW, 0))[k] += r[k]
        agree &= set(rec) == set(rows)
        per_shift[sh["config"]["seed"]] = rows
    total = {k: sum(r[k] for r in pooled.values()) for k in PICK_ROW}
    return {"pooled": pooled, "total": total, "per_shift": per_shift, "records_agree": agree}


def unreadable_picks(res: dict) -> dict:
    """Descriptive (2026-12-18): the picks of modules the scanner could not read (picked for
    the FAIL bin, control/test_cell.fetch): how many modules, held after the last try (to the
    FAIL bin), failed (lost: an operator cleared them), and first tries missed. Pooled and per
    shift."""
    cols = ("picked", "held", "failed", "first_try_missed")
    pooled, per_shift = dict.fromkeys(cols, 0), {}
    for sh in res["shifts"]:
        row = dict.fromkeys(cols, 0)
        for m in sh["modules"]:
            p = m.get("picks") or []
            if not p or pick_tester(m) != UNREADABLE:
                continue
            row["picked"] += 1
            row["held" if p[-1].get("held") else "failed"] += 1
            row["first_try_missed"] += not p[0].get("held")
        per_shift[sh["config"]["seed"]] = row
        for k in cols:
            pooled[k] += row[k]
    return {"pooled": pooled, "per_shift": per_shift}


BIN_CAPACITY = 4    # control/test_cell.TestCellController.bin_capacity (unchanged, 2026-12-19)
FILL_ROW = ("places", "success", "landed", "set_down_by_slot", "total_s")


def place_success(p: dict) -> bool:
    """A place's own success: the module landed where it was sent ("ok") and, for a learned
    place, was let go by the place itself (its skill's `success`: not `not_released` and then
    set down by the slot). A scripted place has no skill record and always lets go itself."""
    return bool(p.get("ok")) and ("skill" not in p or bool((p["skill"] or {}).get("success")))


def _fill_rows(capacity: int) -> dict:
    return {k: dict.fromkeys(FILL_ROW, 0) for k in range(capacity)}


def _fill_means(rows: dict) -> dict:
    return {k: {c: r[c] for c in FILL_ROW if c != "total_s"}
            | {"mean_s": round(r["total_s"] / r["places"], 2) if r["places"] else None}
            for k, r in rows.items()}


def fail_bin_fill(res: dict, capacity: int = BIN_CAPACITY) -> dict:
    """Descriptive (2026-12-19, the bug hunt's F4; docs/v4_2_targets.md section 6): each place
    into the FAIL bin by the modules already in the bin when it started, whichever place the
    cell has (learned or scripted). The fill is the controller's own count, `bin_before` in the
    place's record (control/test_cell.place_job, as `sort` counts the bin to empty it); a shift
    whose places do not record it has it replayed from its places in time order (a FAIL-bin
    place that landed, "ok", adds one; at `capacity` an operator empties the bin), which misses
    a module that leaves the bin's footprint after its check: `fill_from` says which, and
    `empties_agree` whether the replay's emptyings are each shift's `kpis.bin_emptied` (None if
    a shift does not record it). Per fill: places, success (`place_success`), landed ("ok"), set
    down by the slot after the actor (`released_by_slot`), and the mean place time (`s`, the
    slot's set-down included); pooled over the shifts and per shift."""
    pooled, per_shift, agree, sources = _fill_rows(capacity), {}, True, set()
    for sh in res["shifts"]:
        rows, fill, emptied = _fill_rows(capacity), 0, 0
        places = sorted((p for m in sh["modules"] for p in m.get("places", [])
                         if p.get("where") == "fail_bin"), key=lambda p: p["t"])
        recorded = bool(places) and all(p.get("bin_before") is not None for p in places)
        if places:
            sources.add("recorded" if recorded else "replayed")
        for p in places:
            r = rows.setdefault(int(p["bin_before"]) if recorded else fill,
                                dict.fromkeys(FILL_ROW, 0))
            r["places"] += 1
            r["success"] += place_success(p)
            r["landed"] += bool(p.get("ok"))
            r["set_down_by_slot"] += bool(p.get("released_by_slot"))
            r["total_s"] += float(p["s"])
            if p.get("ok"):
                fill += 1
                if fill >= capacity:
                    fill, emptied = 0, emptied + 1
        for k, r in rows.items():
            for c in FILL_ROW:
                pooled.setdefault(k, dict.fromkeys(FILL_ROW, 0))[c] += r[c]
        kept = (sh.get("kpis") or {}).get("bin_emptied")
        agree = None if agree is None or kept is None else agree and kept == emptied
        per_shift[sh["config"]["seed"]] = _fill_means(dict(sorted(rows.items())))
    fill_from = (None if not sources else sources.pop() if len(sources) == 1 else "mixed")
    return {"capacity": capacity, "fill_from": fill_from,
            "pooled": _fill_means(dict(sorted(pooled.items()))), "per_shift": per_shift,
            "empties_agree": agree}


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
        # (every operator visit by why: the clears, e.g. "door would not open", "pick failed",
        # and the routine "tray swap", which is not an intervention)
        "operator_by_reason": s.get("operator", {}),
        "failures_by_stage": s["failures_by_stage"],
        # (descriptive, 2026-12-18: the pick's failures by tester, and unreadable modules' picks)
        "pick_failures_by_tester": pick_failures(res),
        "unreadable_picks": unreadable_picks(res),
        # (descriptive, 2026-12-19: the places into the FAIL bin by the modules already in it)
        "fail_bin_by_fill": fail_bin_fill(res),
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
        # the cell's learned slots as its definition says (the door's jobs carry no `skill`
        # record, so `learned_skills` below omits it)
        "learned": list((res.get("cell") or {}).get("learned", [])),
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
                              "v42_exact": a["per_hour_exact"], "fair_exact": b["per_hour_exact"],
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
                row["paired_v42_minus_v41style"] = paired(v42, v41, common)
                # (a): the robot time per judged module the learned v4.2 jobs save
                t42, t41 = job_times(v42), job_times(v41)
                saved = {j: round(t41[j]["per_judged_s"] - t42[j]["per_judged_s"], 2)
                         for j in vc.loo_skills(defs)
                         if t41[j].get("per_judged_s") is not None
                         and t42[j].get("per_judged_s") is not None}
                row["robot_time_saved_per_judged_s"] = saved | {
                    "total": round(sum(saved.values()), 2)}
            if fair is not None:
                common = sorted(set(shift_seeds(fair)) & set(shift_seeds(v41)))
                row["v41style_minus_fair_per_hour"] = round(
                    throughput(v41, common)["per_hour"] - throughput(fair, common)["per_hour"], 2)
                row["paired_v41style_minus_fair"] = paired(v41, fair, common)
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
                row["paired"] = paired(v42, loo, common)
                row["v42_job_time"] = job_times(v42)[skill]
            out["C5"][key][skill] = row
    out["C5_verdict"] = c5_verdict(out["C5"], [f"seed{s}" for s in defs["policy_seeds"]],
                                   vc.loo_skills(defs))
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
    L += ["", "Not tested by reason: " + "; ".join(f"{n} {q['not_tested_by_reason']}"
                                                  for n, q in rep["C3"].items())]
    L += ["", "Operator visits by reason (the clears; a tray swap is routine): " + "; ".join(
        f"{n} {q.get('operator_by_reason', {})}" for n, q in rep["C3"].items())]
    L += pick_lines(rep["C3"])
    L += bin_fill_lines(rep["C3"])
    L += ["", "## C4 what v4.2 adds (reported, no bar)", "",
          "Paired per-shift differences (judged/h): mean [95 % t-interval]; within the shifts' "
          "noise when the interval contains 0 (C4 (b), descriptive).", ""]
    for key, row in rep["C4"].items():
        if row == "PENDING":
            L.append(f"- {key}: PENDING")
            continue
        L.append(f"- {key}: v4.1-style {row['v41style']['per_hour']} judged/h, "
                 f"{row['v41style']['not_tested']} not tested; v4.2 minus v4.1-style "
                 f"{row.get('v42_minus_v41style_per_hour', 'PENDING')} /h "
                 f"{_paired_text(row.get('paired_v42_minus_v41style'))}; robot time saved per "
                 f"judged module {row.get('robot_time_saved_per_judged_s', 'PENDING')} s; "
                 f"v4.1-style minus fair {row.get('v41style_minus_fair_per_hour', 'PENDING')} /h "
                 f"{_paired_text(row.get('paired_v41style_minus_fair'))}")
    L += ["", "## C5 which skill moves the cell (leave one out; reported, no bar)", ""]
    for key, skills in rep["C5"].items():
        for skill, row in skills.items():
            if row == "PENDING":
                L.append(f"- {key}, {skill}: PENDING")
                continue
            L.append(f"- {key}, {skill} scripted: {row['loo']['per_hour']} judged/h, "
                     f"{row['loo']['not_tested']} not tested; the learned {skill} adds "
                     f"{row.get('skill_adds_per_hour', 'PENDING')} /h "
                     f"{_paired_text(row.get('paired'))}; its job "
                     f"{row['job_time']['median_s']} s median scripted, "
                     f"{(row.get('v42_job_time') or {}).get('median_s', 'PENDING')} s learned")
    v = rep.get("C5_verdict") or {}
    if v:
        L.append("")
        for skill, x in v["skills"].items():
            L.append(f"- the learned {skill}: " + (
                "PENDING" if x == "PENDING" else
                f"adds {x['adds_per_hour']} /h (mean {x['mean_adds_per_hour']}), intervals "
                f"{x['ci95']}: {'moves the cell' if x['moves_the_cell'] else 'not shown'}"))
        L.append(f"- **C5: {v.get('wording', 'PENDING')}** (a skill moves the cell only if "
                 "what it adds is positive on every training seed with each interval excluding "
                 "0)")
    return "\n".join(L) + "\n"


def pick_lines(c3: dict) -> list[str]:
    """The text of the pick's failures by tester and the unreadable modules' picks (C3,
    descriptive): pooled per cell, then per shift."""
    L = ["", "Pick failures by the tester the module was picked for (descriptive): first tries "
         "missed / lost after the second try / second tries recovered, pooled; per shift "
         "(seed: missed/lost) after it:", ""]
    cells = {n: q for n, q in c3.items() if isinstance(q, dict) and "pick_failures_by_tester" in q}
    cols = sorted({t for q in cells.values() for t in q["pick_failures_by_tester"]["pooled"]},
                  key=lambda t: (t == UNREADABLE, t))
    L += ["| cell | " + " | ".join(cols) + " | total | per shift |",
          "|---|" + "---|" * (len(cols) + 2)]
    for n, q in cells.items():
        pf = q["pick_failures_by_tester"]
        cell = lambda r: (f"{r['first_try_missed']}/{r['lost']}/{r['recovered']}"  # noqa: E731
                          if r else "-")
        per = ", ".join(f"{s}: " + " ".join(f"{t} {r['first_try_missed']}/{r['lost']}"
                                            for t, r in rows.items() if r["first_try_missed"])
                        for s, rows in pf["per_shift"].items()
                        if any(r["first_try_missed"] for r in rows.values())) or "none"
        L.append(f"| {n} | " + " | ".join(cell(pf["pooled"].get(t)) for t in cols)
                 + f" | {cell(pf['total'])} | {per}"
                 + ("" if pf["records_agree"] else " (the pick records disagree)") + " |")
    L += ["", "Picks of modules the scanner could not read (picked for the FAIL bin; "
          "descriptive): picked, held, failed (lost), first tries missed; per shift "
          "(seed: picked/held/failed):", "",
          "| cell | picked | held | failed | first tries missed | per shift |",
          "|---|---|---|---|---|---|"]
    for n, q in cells.items():
        u = q["unreadable_picks"]
        p = u["pooled"]
        per = ", ".join(f"{s}: {r['picked']}/{r['held']}/{r['failed']}"
                        for s, r in u["per_shift"].items())
        L.append(f"| {n} | {p['picked']} | {p['held']} | {p['failed']} | "
                 f"{p['first_try_missed']} | {per} |")
    return L


def bin_fill_lines(c3: dict) -> list[str]:
    """The text of the places into the FAIL bin by the modules already in it (C3, descriptive,
    2026-12-19): per cell, its place learned or scripted, pooled over its shifts."""
    cells = {n: q for n, q in c3.items() if isinstance(q, dict) and "fail_bin_by_fill" in q}
    cap = max((q["fail_bin_by_fill"]["capacity"] for q in cells.values()), default=BIN_CAPACITY)
    cols = sorted({k for q in cells.values() for k in q["fail_bin_by_fill"]["pooled"]}
                  | set(range(cap)))
    L = ["", "Places into the FAIL bin by the modules already in it (descriptive; the bin is "
         f"emptied at {cap}): successes/places, landed, mean s (the slot's set-down included), "
         "pooled; a success is the place's own (a learned place's skill, not set down by the "
         "slot after it); the fill is the controller's count at each place (recorded) or "
         "replayed from the places:", "",
         "| cell | place | fill | " + " | ".join(f"{k} in the bin" for k in cols) + " |",
         "|---|---|---|" + "---|" * len(cols)]
    for n, q in cells.items():
        b = q["fail_bin_by_fill"]
        cell = lambda r: (f"{r['success']}/{r['places']}, {r['landed']} landed, "  # noqa: E731
                          f"{r['mean_s']} s" if r and r["places"] else "-")
        place = "learned" if "place" in (q.get("learned") or []) else "scripted"
        fill = b["fill_from"] or "-"
        if fill != "recorded" and b["empties_agree"] is False:
            fill += ", its emptyings disagree with kpis.bin_emptied"
        L.append(f"| {n} | {place} | {fill} | "
                 + " | ".join(cell(b["pooled"].get(k)) for k in cols) + " |")
    return L


def _paired_text(p: dict | None) -> str:
    if not p:
        return "(paired: PENDING)"
    if p["ci95"] is None:
        note = f", {p['note']}" if p.get("note") else ""
        return f"(paired mean {p['mean']} on {p['n']} shift(s): no interval{note})"
    return (f"(paired mean {p['mean']} [{p['ci95'][0]}, {p['ci95'][1]}], "
            f"{'within' if p['within_noise'] else 'outside'} the shifts' noise)")


def main(argv=None) -> int:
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
    if n := len(rep["integrity"]["problems"]):
        print(f"v42_cell_report: {n} integrity problem(s), listed under Integrity above: exit 1",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
