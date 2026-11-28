"""v4.1 Part III: the final cell shifts, scored as fixed in docs/v4_1_targets.md (the cell lock,
2026-11-27). Written before any final-shift result existed: the scoring is fixed first.

Reads run_test_cell.py's results for the five cells of scripts/final_cell_v41.sh, in
results/v4/test_cell/v41_cell_final/:
  {scripted,learned_seed0,learned_seed1,learned_seed2,straight_down}_planned_<TAG>.json
with TAG = n30_seeds1001-1002-1003-1004-1005-1006. Any subset may be present; the missing ones
are named and every result that needs one is PENDING.

Definitions (fixed here, before the numbers):
- A **judged** module: one the robot sorted to the PASS tray or the FAIL bin
  (control/test_cell.ModuleRecord.judged). A module put in the REWORK tray (not tested) or
  cleared by an operator (not sorted) is not judged.
- **Pooled rate** (C1): the total judged modules over the shifts, divided by the total shift
  time over the same shifts, in judged modules per hour (x 3600). A shift's time is its
  kpis.shift_s (the robot's first move to the last module handled). This is exactly how
  run_test_cell.pooled computes the "all" summary's modules_per_hour, and the script checks
  that it reproduces each result's own summary. It is not the mean of the per-shift rates.
- **C1, throughput**, judged separately for each training seed's learned cell: MET if its
  pooled rate is higher than the scripted cell's pooled rate on the same shifts, else MISSED (a
  tie is MISSED). Beside it, a **paired view** (descriptive, not part of the bar): on how many
  of the shifts the learned cell's rate is higher than the scripted cell's on the same shift.
- **C2, modules not tested**: the modules the robot put in the REWORK tray (kpis.not_tested),
  summed over the shifts. MET if a learned seed's total is no more than the scripted cell's on
  the same shifts, else MISSED.
- **C3** (reported, no bar), per cell: escapes, false rejects, sort correctness, not sorted,
  operator interventions, first-try seat rate and time, nest force, failures by stage, robot
  time shares, tester utilization, door moves failed, slams, door peak force per move kind and
  hand-overs outside the trained range.
- **Door move kinds**: lid/open, lid/close (tester A), drawer/open, drawer/close (tester B). A
  move's **peak force** is the door environment's largest summed contact force on the robot
  during the move (DoorEnv stats["peak_force"], N). Pneumatic moves (tester C, by signal) have
  no force; they count in door moves failed only.
- A **slam**: the door reaching its open stop faster than 0.15 m/s or its closed stop faster
  than 0.3 m/s (DoorEnv stats["slams"], one per hit; the same speeds in the learned door's
  config). Reported as slams (hits) and as door moves with at least one slam.
- A **hand-over outside the trained range**: control/test_cell.handover_pose's `inside` is
  false (hand height, radial and side offset, wrist yaw, against DoorStartConfig.wide).

Integrity checks, printed first: the same commit for every cell, a clean tree, the final-shift
flag, MUJOCO_GL if recorded, seeds 1001-1006 with 30 modules each, the same hidden truths and
testers on each shift in every cell, each cell's actors, and each learned cell's locked policy
hashes (docs/v4_1_targets.md). `--dev` relaxes the seed and final-flag checks only (to run on
development shifts); it never makes a result final.

Usage:
  uv run python scripts/v41_cell_report.py [RESULTS_DIR] [--json PATH] [--dev]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

RESULTS = Path("results/v4/test_cell/v41_cell_final")
TAG = "n30_seeds1001-1002-1003-1004-1005-1006"
FINAL_SEEDS = (1001, 1002, 1003, 1004, 1005, 1006)
MODULES_PER_SHIFT = 30
LEARNED = ("learned_seed0", "learned_seed1", "learned_seed2")
CELLS = ("scripted", *LEARNED, "straight_down")
DOOR_MOVES = ("lid/open", "lid/close", "drawer/open", "drawer/close")
TRUTH = ("serial", "good", "electrical_pass", "defect", "electrical_defect", "severity",
         "residue")
SHIFT_FIELDS = ("config", "kpis", "modules", "events", "doors", "activities", "timeline")
SETTINGS = {"testers": "planned", "cycle_s": 45.0, "handover": "door_start",
            "nest_belief": "camera", "no_dressing": False, "n": MODULES_PER_SHIFT}

# The locked policies' sha256 prefixes (model, observation normalization), as the two locks in
# docs/v4_1_targets.md record them.
LOCKS = {
    "insertion": {0: ("d9fec7fab3dbe8dc", "8d3c7d4f41e80a47"),
                  1: ("e60a447db03a532f", "f0011da9541876cd"),
                  2: ("ec6f929cfd0ff9e5", "88ffc2b963f55c03")},
    "door": {0: ("ab14febf6d0ef6e7", "5f23ca90f6cbbb8c"),
             1: ("7d1dd5b472c3d5e6", "95bff4d11c141957"),
             2: ("f181629723fd7e86", "05c7ce0580120be6")},
}


def actors(cell: str) -> tuple[str, str]:
    """The (door, insertion) a cell must run (scripts/final_cell_v41.sh)."""
    if cell == "scripted":
        return "feel_v2", "search"
    if cell == "straight_down":
        return "feel_v2", "straight_down"
    s = int(cell[-1])
    return f"run:runs/door_v3_ppo_r3_seed{s}@final", f"run:runs/insertion_ppo_r2_seed{s}@final"


def file_name(cell: str) -> str:
    return f"{cell}_planned_{TAG}.json"


def load_cells(results_dir: Path) -> dict[str, dict | None]:
    out = {}
    for c in CELLS:
        f = results_dir / file_name(c)
        out[c] = json.loads(f.read_text()) if f.exists() else None
    return out


def shift_seeds(cell: dict) -> list[int]:
    return [s["config"]["seed"] for s in cell["shifts"]]


# ---------------------------------------------------------------- integrity

def integrity(cells: dict[str, dict | None], dev: bool = False) -> dict:
    """Problems (anything that does not match what the lock fixed) and notes."""
    problems: list[str] = []
    notes: list[str] = []
    present = {n: c for n, c in cells.items() if c is not None}
    if not present:
        return {"problems": ["no cell results found"], "notes": notes}

    commits = {n: c["git"]["commit"] for n, c in present.items()}
    if len(set(commits.values())) > 1:
        problems.append(f"the cells record different commits: {commits}")
    gl_missing = []
    for name, c in present.items():
        args = c["args"]
        if c["git"].get("dirty") is not False:
            problems.append(f"{name}: not run from a clean tree (git.dirty = "
                            f"{c['git'].get('dirty')})")
        if not dev and args.get("final_shift") is not True:
            problems.append(f"{name}: not run with --final-shift")
        gl = c.get("env", {}).get("MUJOCO_GL", args.get("mujoco_gl"))
        if gl is None:
            gl_missing.append(name)
        elif gl != "egl":
            problems.append(f"{name}: MUJOCO_GL = {gl!r}, the lock says egl")
        seeds = shift_seeds(c)
        if len(set(seeds)) != len(seeds):
            problems.append(f"{name}: a shift seed is repeated: {seeds}")
        if sorted(args["seeds"]) != sorted(seeds):
            problems.append(f"{name}: args.seeds {args['seeds']} but shifts {seeds}")
        if not dev and sorted(seeds) != list(FINAL_SEEDS):
            problems.append(f"{name}: shift seeds {sorted(seeds)}, the lock says "
                            f"{list(FINAL_SEEDS)}")
        for k, v in SETTINGS.items():
            if args.get(k) != v:
                problems.append(f"{name}: args.{k} = {args.get(k)!r}, the lock says {v!r}")
        door, ins = actors(name)
        if (args.get("door"), args.get("insertion")) != (door, ins):
            problems.append(f"{name}: ran door {args.get('door')!r} and insertion "
                            f"{args.get('insertion')!r}, expected {door!r} and {ins!r}")
        for s in c["shifts"]:
            seed, k = s["config"]["seed"], s["kpis"]
            lacking = [f for f in SHIFT_FIELDS if f not in s]
            lacking += [f"kpis.{f}" for f in ("operator_interventions",) if f not in k]
            if lacking:
                problems.append(f"{name} shift {seed}: the result lacks {lacking} (an older "
                                "format); the C3 items that need them are not computed")
            if (s["config"]["door"], s["config"]["insertion"]) != (door, ins):
                problems.append(f"{name} shift {seed}: ran {s['config']['door']} / "
                                f"{s['config']['insertion']}")
            counts = (s["config"]["n"], len(s["modules"]), k["modules"])
            if counts != (MODULES_PER_SHIFT,) * 3:
                problems.append(f"{name} shift {seed}: {counts} modules (config, records, "
                                f"kpis), the lock says {MODULES_PER_SHIFT}")
            judged = sum(m["judged"] for m in s["modules"])
            rework = sum(m["sorted_to"] == "rework_tray" for m in s["modules"])
            if (judged, rework) != (k["sorted"], k["not_tested"]):
                problems.append(f"{name} shift {seed}: module records give {judged} judged, "
                                f"{rework} not tested; kpis say {k['sorted']}, "
                                f"{k['not_tested']}")
            if k.get("timed_out"):           # a result as it came, not a fault in the files
                notes.append(f"WARNING: {name} shift {seed} TIMED OUT before every module "
                             "was handled; it counts as it is")
        if name in LEARNED:
            s = int(name[-1])
            if args.get("learned") != s:
                problems.append(f"{name}: args.learned = {args.get('learned')!r}")
            for slot in ("insertion", "door"):
                rec = c.get("skills", {}).get(slot, {})
                got = (rec.get("model_sha256"), rec.get("vecnormalize_sha256"))
                if got != LOCKS[slot][s]:
                    problems.append(f"{name}: the {slot} policy's sha256 prefixes {got} are "
                                    f"NOT the lock's {LOCKS[slot][s]}")
                if rec.get("locked_seed") != s or rec.get("checkpoint") != "final":
                    problems.append(f"{name}: the {slot} record says locked_seed "
                                    f"{rec.get('locked_seed')!r}, checkpoint "
                                    f"{rec.get('checkpoint')!r}")
        else:
            for slot, want in zip(("door", "insertion"), actors(name), strict=True):
                got = c.get("skills", {}).get(slot, {}).get("actor")
                if got != want:
                    problems.append(f"{name}: the {slot} skill record says {got!r}, "
                                    f"expected {want!r}")
        # the result's own pooled summary must be what this script computes
        p = throughput(c)
        if round(p["per_hour"], 1) != c["summary"]["modules_per_hour"]:
            problems.append(f"{name}: pooled rate {p['per_hour']:.2f}/h here but the result's "
                            f"summary says {c['summary']['modules_per_hour']}")
        if p["not_tested"] != c["summary"]["not_tested"]:
            problems.append(f"{name}: {p['not_tested']} not tested here but the summary says "
                            f"{c['summary']['not_tested']}")
    if gl_missing:
        notes.append(f"MUJOCO_GL is not recorded in the results ({', '.join(gl_missing)}): "
                     "scripts/final_cell_v41.sh exports MUJOCO_GL=egl and its launcher log "
                     "records it; check that log")

    # every cell on the same shifts, with the same hidden truths and testers
    ref_name = "scripted" if "scripted" in present else next(iter(present))
    ref = present[ref_name]
    ref_shifts = {s["config"]["seed"]: s for s in ref["shifts"]}
    for name, c in present.items():
        if name == ref_name:
            continue
        if sorted(shift_seeds(c)) != sorted(ref_shifts):
            problems.append(f"{name}: shifts {sorted(shift_seeds(c))}, {ref_name} has "
                            f"{sorted(ref_shifts)}")
        for s in c["shifts"]:
            seed = s["config"]["seed"]
            r = ref_shifts.get(seed)
            if r is None:
                continue
            mine = [tuple(m[k] for k in TRUTH) for m in s["modules"]]
            theirs = [tuple(m[k] for k in TRUTH) for m in r["modules"]]
            if mine != theirs:
                problems.append(f"{name} shift {seed}: hidden truths differ from {ref_name}'s")
            if s["config"]["testers"] != r["config"]["testers"]:
                problems.append(f"{name} shift {seed}: testers differ from {ref_name}'s")
    return {"problems": problems, "notes": notes}


# ---------------------------------------------------------------- C1 and C2

def throughput(cell: dict, seeds=None) -> dict:
    """Judged per hour per shift, and pooled: total judged / total shift time (x 3600)."""
    rows = []
    for s in sorted(cell["shifts"], key=lambda s: s["config"]["seed"]):
        seed, k = s["config"]["seed"], s["kpis"]
        if seeds is not None and seed not in seeds:
            continue
        rows.append({"shift": seed, "judged": k["sorted"], "shift_s": k["shift_s"],
                     "per_hour": k["sorted"] / k["shift_s"] * 3600.0,
                     "not_tested": k["not_tested"]})
    judged = sum(r["judged"] for r in rows)
    span = sum(r["shift_s"] for r in rows)
    return {"shifts": [r["shift"] for r in rows], "judged": judged, "shift_s": round(span, 1),
            "per_hour": judged / span * 3600.0 if span else None,
            "not_tested": sum(r["not_tested"] for r in rows), "per_shift": rows}


def compare(cells: dict[str, dict | None]) -> dict:
    """C1 and C2 for each learned seed's cell against the scripted cell, on the shifts both
    have (all six in a final run)."""
    out = {"C1": {}, "C2": {}}
    scripted = cells.get("scripted")
    for name in LEARNED:
        learned = cells.get(name)
        if learned is None or scripted is None:
            out["C1"][name] = {"met": None}
            out["C2"][name] = {"met": None}
            continue
        common = sorted(set(shift_seeds(learned)) & set(shift_seeds(scripted)))
        a, b = throughput(learned, common), throughput(scripted, common)
        pairs = [(x["per_hour"], y["per_hour"])
                 for x, y in zip(a["per_shift"], b["per_shift"], strict=True)]
        out["C1"][name] = {
            "shifts": common, "learned_per_hour": a["per_hour"],
            "scripted_per_hour": b["per_hour"], "learned_judged": a["judged"],
            "scripted_judged": b["judged"], "learned_shift_s": a["shift_s"],
            "scripted_shift_s": b["shift_s"],
            "met": a["per_hour"] is not None and b["per_hour"] is not None
            and a["per_hour"] > b["per_hour"],
            "paired_descriptive": {"higher": sum(x > y for x, y in pairs),
                                   "lower": sum(x < y for x, y in pairs),
                                   "equal": sum(x == y for x, y in pairs),
                                   "shifts": len(pairs)},
        }
        out["C2"][name] = {"shifts": common, "learned": a["not_tested"],
                           "scripted": b["not_tested"],
                           "met": a["not_tested"] <= b["not_tested"]}
    return out


# ---------------------------------------------------------------- C3

def stats(xs: list[float]) -> dict:
    return {"n": len(xs), "median": median(xs) if xs else None, "max": max(xs, default=None)}


def counter_sum(dicts) -> dict:
    return dict(sum((Counter(d) for d in dicts), Counter()))


def quality(cell: dict) -> dict:
    """C3 for one cell, pooled over its shifts."""
    shifts = cell["shifts"]
    kp = [s["kpis"] for s in shifts]
    span = sum(k["shift_s"] for k in kp)
    mods = [(s["config"]["seed"], m) for s in shifts for m in s["modules"]]
    judged = [m for _, m in mods if m["judged"]]
    escapes = [{"shift": seed, "serial": m["serial"],
                "defects": [d for d in (m["electrical_defect"], m["defect"]) if d],
                "severity": m["severity"]}
               for seed, m in mods if not m["good"] and m["sorted_to"] == "pass_tray"]
    false_rejects = [{"shift": seed, "serial": m["serial"], "reason": m["reject_reason"]}
                     for seed, m in mods if m["good"] and m["sorted_to"] == "fail_bin"]
    rework = [m for _, m in mods if m["sorted_to"] == "rework_tray"]

    inserts = [i for _, m in mods for i in m["inserts"]]
    first = [i for i in inserts if i["attempt"] == 0]
    own = [i["skill"]["peak_force"] for i in inserts if "skill" in i]

    testers = sorted({t for k in kp for t in k["utilization"]})
    util = {t: sum(k["utilization"].get(t, 0.0) * k["shift_s"] for k in kp) / span
            for t in testers}
    activity = counter_sum(k["activity_total_s"] for k in kp)

    out = {
        "shifts": len(shifts), "modules": len(mods), "judged": len(judged),
        "escapes": len(escapes), "escaped": escapes,
        "false_rejects": len(false_rejects),
        "false_rejects_by_reason": dict(Counter(f["reason"] for f in false_rejects)),
        "false_rejected": false_rejects,
        "sort_correct": sum(m["correct"] for m in judged),
        "sort_correct_rate": sum(m["correct"] for m in judged) / len(judged) if judged else None,
        "confusion": dict(Counter(f"{'good' if m['good'] else 'bad'}->"
                                  f"{m['sorted_to'] or 'not_sorted'}" for _, m in mods)),
        "not_tested": len(rework),
        "not_tested_by_reason": dict(Counter(m["rework_reason"] for m in rework)),
        "not_sorted": sum(m["sorted_to"] is None and m["t_taken"] is not None for _, m in mods),
        "operator_interventions": sum(k["operator_interventions"] for k in kp)
        if all("operator_interventions" in k for k in kp) else None,
        "operator": counter_sum(k["operator"] for k in kp),
        "insert_attempts": len(inserts),
        "first_try_seated": sum(i["seated"] for i in first), "first_tries": len(first),
        "first_try_rate": sum(i["seated"] for i in first) / len(first) if first else None,
        "first_try_seat_s_median": stats([i["s"] for i in first if i["seated"]])["median"],
        "nest_force": stats([i["peak_force"] for i in inserts]),
        "nest_force_skill_own": stats(own) if own else None,
        "failures_by_stage": counter_sum(k["failures_by_stage"] for k in kp),
        "shift_s": round(span, 1),
        "activity_total_s": {a: round(v, 1) for a, v in sorted(activity.items())},
        "activity_share": {a: v / span for a, v in sorted(activity.items())},
        "utilization": util,
        "utilization_mean": sum(util.values()) / len(util) if util else None,
    }
    if not all("doors" in s for s in shifts):     # an older result: no door log recorded
        return out | {"door_log": False}

    doors = [d for s in shifts for d in s["doors"]]
    hand = [{"shift": s["config"]["seed"], "tester": d["tester"], "command": d["command"],
             **d["handover"]} for s in shifts for d in s["doors"] if "handover" in d]
    forces = {}
    for kind in DOOR_MOVES:
        kd, cmd = kind.split("/")
        forces[kind] = stats([d["peak_force"] for d in doors if d["kind"] == kd
                              and d["command"] == cmd and "peak_force" in d])
    door_by_kind = {}
    for d in doors:
        v = door_by_kind.setdefault(f"{d['kind']}/{d['command']}", {"moves": 0, "failed": 0})
        v["moves"] += 1
        v["failed"] += not d["ok"]
    return out | {
        "door_log": True,
        "door_moves": len(doors), "door_moves_failed": sum(not d["ok"] for d in doors),
        "door_by_kind": dict(sorted(door_by_kind.items())),
        "slams": sum(d.get("slams", 0) for d in doors),
        "moves_with_slam": sum(d.get("slams", 0) > 0 for d in doors),
        "door_peak_force": forces,
        "handovers": len(hand), "handovers_outside": [h for h in hand if not h["inside"]],
    }


# ---------------------------------------------------------------- report

def verdict(met: bool | None) -> str:
    return {True: "MET", False: "MISSED", None: "PENDING"}[met]


def num(x, d: int = 1, unit: str = "") -> str:
    return "n/a" if x is None else f"{x:.{d}f}{unit}"


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} %"


def compact(d: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items())) if d else "none"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(r) + " |" for r in rows])


LABEL = {"scripted": "scripted (feel_v2 + search)", "learned_seed0": "learned seed 0",
         "learned_seed1": "learned seed 1", "learned_seed2": "learned seed 2",
         "straight_down": "straight-down (feel_v2 + straight-down)"}
NOT_RECORDED = "not recorded"
SHORT = {"scripted": "scripted", "learned_seed0": "seed 0", "learned_seed1": "seed 1",
         "learned_seed2": "seed 2", "straight_down": "straight-down"}


def build(results_dir: Path, dev: bool = False) -> dict:
    cells = load_cells(results_dir)
    present = [c for c in CELLS if cells[c] is not None]
    return {
        "results_dir": str(results_dir), "mode": "dev" if dev else "final",
        "present": present, "missing": [c for c in CELLS if cells[c] is None],
        "files": {c: file_name(c) for c in CELLS},
        "commit": {c: cells[c]["git"]["commit"] for c in present},
        "integrity": integrity(cells, dev),
        "throughput": {c: throughput(cells[c]) for c in present},
        **compare(cells),
        "C3": {c: quality(cells[c]) for c in present},
    }


def markdown(r: dict) -> str:
    out: list[str] = []
    add = out.append
    present = r["present"]
    add("# v4.1 Part III: the final cell shifts, scored")
    add("")
    add(f"Results: `{r['results_dir']}`")
    if r["mode"] == "dev":
        add("")
        add("**DEV MODE: the seed (1001-1006) and final-shift checks are relaxed. This is not "
            "the final result.**")
    add("")
    add("Cells present: " + (", ".join(present) or "none"))
    add("")
    add("Cells MISSING: " + (", ".join(f"{c} (`{r['files'][c]}`)" for c in r["missing"])
                             or "none"))

    add("")
    add("## Integrity checks")
    add("")
    probs = r["integrity"]["problems"]
    if probs:
        add(f"**INTEGRITY PROBLEMS ({len(probs)}): the verdicts below do not stand until each "
            "is explained.**")
        add("")
        out.extend(f"- **PROBLEM:** {p}" for p in probs)
    else:
        add("All checks passed: one commit, clean tree"
            + ("" if r["mode"] == "dev" else ", final-shift flag, seeds 1001-1006")
            + ", 30 modules per shift, the same shifts, truths and testers in every cell, the "
              "expected actors, and the locked policies' hashes.")
    for n in r["integrity"]["notes"]:
        add(f"- note: {n}")
    if r["commit"]:
        add("")
        add("Commits: " + ", ".join(f"{c} `{h[:10]}`" for c, h in r["commit"].items()))

    add("")
    add("## Definitions")
    add("")
    add("- **Judged** module: sorted by the robot to the PASS tray or the FAIL bin. REWORK "
        "(not tested) and operator-cleared (not sorted) modules are not judged.")
    add("- **Pooled rate**: total judged modules over the shifts / total shift time over the "
        "same shifts x 3600 (judged per hour); not the mean of the per-shift rates. It is how "
        "run_test_cell.py computes its \"all\" modules_per_hour (checked above for each file).")
    add("- **C1** for each learned seed separately: MET if its pooled rate is higher than the "
        "scripted cell's on the same shifts (a tie is MISSED).")
    add("- **C2** for each learned seed separately: MET if its modules not tested (REWORK tray), "
        "summed over the shifts, are no more than the scripted cell's.")

    add("")
    add("## C1: throughput (judged modules per hour)")
    add("")
    seeds = sorted({s for c in present for s in r["throughput"][c]["shifts"]})
    rows = []
    for c in present:
        t = r["throughput"][c]
        per = {x["shift"]: x["per_hour"] for x in t["per_shift"]}
        rows.append([LABEL[c], str(t["judged"]), num(t["shift_s"] / 3600, 2),
                     f"**{num(t['per_hour'])}**"] + [num(per.get(s)) for s in seeds])
    out.extend(table(["cell", "judged", "shift time (h)", "pooled /h"]
                     + [f"shift {s}" for s in seeds], rows))
    add("")
    for c in LEARNED:
        v = r["C1"][c]
        if v["met"] is None:
            add(f"- **C1, {LABEL[c]}: PENDING** (needs {c} and scripted)")
            continue
        add(f"- **C1, {LABEL[c]}: {verdict(v['met'])}**: pooled {num(v['learned_per_hour'], 2)} "
            f"vs scripted {num(v['scripted_per_hour'], 2)} judged/h "
            f"({v['learned_judged']} in {v['learned_shift_s']} s vs {v['scripted_judged']} in "
            f"{v['scripted_shift_s']} s, shifts {v['shifts']})")
    add("")
    add("Paired view, per shift (descriptive, NOT part of the bar):")
    add("")
    for c in LEARNED:
        p = r["C1"][c].get("paired_descriptive")
        if p:
            add(f"- {LABEL[c]}: higher than scripted on {p['higher']} of {p['shifts']} shifts "
                f"(lower {p['lower']}, equal {p['equal']})")

    add("")
    add("## C2: modules not tested (REWORK tray)")
    add("")
    rows = [[LABEL[c], str(r["C3"][c]["not_tested"]),
             compact(r["C3"][c]["not_tested_by_reason"])] for c in present]
    out.extend(table(["cell", "not tested", "by reason"], rows))
    add("")
    for c in LEARNED:
        v = r["C2"][c]
        if v["met"] is None:
            add(f"- **C2, {LABEL[c]}: PENDING** (needs {c} and scripted)")
            continue
        add(f"- **C2, {LABEL[c]}: {verdict(v['met'])}**: {v['learned']} vs scripted "
            f"{v['scripted']} (shifts {v['shifts']})")

    add("")
    add("## C3: quality (reported, no bar), pooled over each cell's shifts")
    add("")
    q = {c: r["C3"][c] for c in present}

    def line(name, f, door=False):
        return [name] + [NOT_RECORDED if door and not q[c]["door_log"] else f(q[c])
                         for c in present]

    rows = [
        line("judged / modules", lambda v: f"{v['judged']} / {v['modules']}"),
        line("escapes (bad in PASS)", lambda v: str(v["escapes"])),
        line("false rejects (good in FAIL)", lambda v: f"{v['false_rejects']} "
             f"({compact(v['false_rejects_by_reason'])})" if v["false_rejects"] else "0"),
        line("sort correct (of judged)", lambda v: f"{v['sort_correct']}/{v['judged']} "
             f"({pct(v['sort_correct_rate'])})"),
        line("not sorted (operator cleared)", lambda v: str(v["not_sorted"])),
        line("operator interventions", lambda v: NOT_RECORDED
             if v["operator_interventions"] is None else str(v["operator_interventions"])),
        line("first-try seat rate", lambda v: f"{v['first_try_seated']}/{v['first_tries']} "
             f"({pct(v['first_try_rate'])})"),
        line("median first-try seat time", lambda v: num(v["first_try_seat_s_median"], 2, " s")),
        line("nest force median / max (cell)", lambda v: f"{num(v['nest_force']['median'])} / "
             f"{num(v['nest_force']['max'])} N"),
        line("nest force median / max (learned skill's own)",
             lambda v: "-" if v["nest_force_skill_own"] is None else
             f"{num(v['nest_force_skill_own']['median'])} / "
             f"{num(v['nest_force_skill_own']['max'])} N"),
        line("failures by stage", lambda v: compact(v["failures_by_stage"])),
        line("tester utilization (mean)", lambda v: pct(v["utilization_mean"])),
        line("tester utilization per tester", lambda v: ", ".join(
            f"{t} {pct(u)}" for t, u in v["utilization"].items())),
        line("door moves failed", lambda v: f"{v['door_moves_failed']} / {v['door_moves']}",
             door=True),
        line("slams (hits) / moves with a slam",
             lambda v: f"{v['slams']} / {v['moves_with_slam']}", door=True),
        line("hand-overs outside trained range",
             lambda v: f"{len(v['handovers_outside'])} / {v['handovers']}", door=True),
    ]
    out.extend(table(["item"] + [SHORT[c] for c in present], rows))

    add("")
    add("### Door peak force per move kind: median / max (n moves)")
    add("")
    add("The scripted and straight-down cells both run the feel_v2 door.")
    add("")

    def force(c, k):
        if not q[c]["door_log"]:
            return NOT_RECORDED
        f = q[c]["door_peak_force"][k]
        return f"{num(f['median'])} / {num(f['max'])} N (n={f['n']})"

    rows = [[k] + [force(c, k) for c in present] for k in DOOR_MOVES]
    out.extend(table(["move"] + [SHORT[c] + (" (feel_v2)" if c in ("scripted", "straight_down")
                                             else "") for c in present], rows))

    add("")
    add("### Robot time: share of the shift by activity")
    add("")
    acts = sorted({a for c in present for a in q[c]["activity_share"]})
    rows = [[a] + [pct(q[c]["activity_share"].get(a, 0.0)) for c in present] for a in acts]
    rows.append(["(all activities)"] + [pct(sum(q[c]["activity_share"].values()))
                                         for c in present])
    out.extend(table(["activity"] + [SHORT[c] for c in present], rows))

    add("")
    add("### Details")
    add("")
    for c in present:
        v = q[c]
        esc = "; ".join(f"shift {e['shift']} {e['serial']} ({', '.join(e['defects']) or '?'}, "
                        f"severity {e['severity']})" for e in v["escaped"]) or "none"
        fr = "; ".join(f"shift {e['shift']} {e['serial']} ({e['reason']})"
                       for e in v["false_rejected"]) or "none"
        text = (f"- **{LABEL[c]}**: escapes: {esc}. False rejects: {fr}. Operator visits: "
                f"{compact(v['operator'])}.")
        if v["door_log"]:
            ho = "; ".join(f"shift {h['shift']} {h['tester']} {h['command']} (height "
                           f"{h['height']}, radial {h['radial']}, side {h['side']}, yaw "
                           f"{h['yaw_deg']})" for h in v["handovers_outside"]) or "none"
            text += (" Door moves failed by kind: "
                     f"{compact({k: d['failed'] for k, d in v['door_by_kind'].items()})}. "
                     f"Hand-overs outside: {ho}.")
        else:
            text += " No door log in this result."
        add(text)
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results_dir", type=Path, nargs="?", default=RESULTS)
    p.add_argument("--json", type=Path, help="also write the results here")
    p.add_argument("--dev", action="store_true",
                   help="development shifts: relax the 1001-1006 seed and final-flag checks")
    args = p.parse_args()
    r = build(args.results_dir, args.dev)
    print(markdown(r))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
