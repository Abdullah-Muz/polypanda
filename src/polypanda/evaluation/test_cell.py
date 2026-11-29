"""v4.1: a shift of the electronics test cell, and its KPIs (docs/v4_1_plan.md, sections 1 and 7).

`run_shift` builds the cell (simulation/test_cell.py), draws the shift's hidden truths, runs the
controller (control/test_cell.py) and returns everything as plain data: the KPIs (`kpis`), one
record per module, the robot's activities, events (failures, operator interventions) and the
testers' states over time (the data a dashboard overlay draws).

KPIs, all over the shift's simulated time (from the first move to the last module handled, or
the end of the run):
- **modules per hour** (parts per hour): modules the robot judged and sorted (PASS tray or FAIL
  bin) per hour, and **seconds per module** (the shift over those); beside it **handled per
  hour**, the REWORK tray's modules included;
- **not tested** (handling faults): modules the robot put in the REWORK tray because it could not
  get them tested (would not seat, knocked out of the seat before the test, test aborted), by
  reason and by their truth, and their rate over the modules taken; they are neither false
  rejects nor in any yield's denominator but the first-pass yield's; and modules an operator had
  to clear (`not_sorted`). This is what the insertion costs the cell;
- **tester utilization**: the share of the shift each tester spent testing (RUNNING), and their
  mean;
- **first-pass yield**: modules that went through once, cleanly (read at the first scan, seated
  at the first insertion, no failed step, passed the test and the vision check) into the PASS
  tray, over the modules the robot took off the conveyor; beside it the **test yield** (the
  tester's passes over its results);
- **sort correctness** against the hidden truth over the modules judged (good: PASS tray; bad:
  FAIL bin), the confusion matrix (every module, the REWORK tray and the unsorted ones too),
  **escapes** (bad modules in the PASS tray, with their defects) and **false rejects** (good
  modules in the FAIL bin), the latter by reason (no read, the vision check);
- where bad modules were **caught**: at the scan (no read), by the test, by the vision check (or
  "not_tested", or "missed");
- **failures by stage**: every failed step (a pick, an insertion attempt, a door, a sort), and
  operator interventions;
- the **cycle-time breakdown**: the robot's total and mean time per activity (drive, open, close,
  fetch (scan and pick at the conveyor), insert, unjam, unload, vision (carrying the module to
  the camera and showing it), sort, rework (to the REWORK tray), wait) and their share of the
  shift; the insertions' time, force and first-try rate; each module's lead time (taken off the
  conveyor to sorted).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from polypanda.control.test_cell import TestCellController
from polypanda.simulation.machine import RUNNING
from polypanda.simulation.test_cell import TestCell, cell_config, draw_truths

# --- the learned cell (docs/v4_1_targets.md, Part III) -----------------------------------------
# The locked policies (the insertion lock and the door lock): each seed's final checkpoint, with
# the sha256 prefixes (model, observation normalization) the locks recorded
LEARNED_DOOR = "runs/door_v3_ppo_r3_seed{seed}@final"
LEARNED_INSERTION = "runs/insertion_ppo_r2_seed{seed}@final"
LOCKED = {
    "door": {0: ("ab14febf6d0ef6e7", "5f23ca90f6cbbb8c"),
             1: ("7d1dd5b472c3d5e6", "95bff4d11c141957"),
             2: ("f181629723fd7e86", "05c7ce0580120be6")},
    "insertion": {0: ("d9fec7fab3dbe8dc", "8d3c7d4f41e80a47"),
                  1: ("e60a447db03a532f", "f0011da9541876cd"),
                  2: ("ec6f929cfd0ff9e5", "88ffc2b963f55c03")},
}
SCRIPTED_CELL = {"door": "feel_v2", "insertion": "search"}     # Part III's scripted cell
FINAL_SEEDS = (1001, 1002, 1003, 1004, 1005, 1006)            # the final shifts, run once


def learned_cell(seed: int) -> dict[str, str]:
    """The learned cell's actors with training seed `seed`'s locked policies: the learned door
    (testers A, a lid, and B, a drawer; C is pneumatic) and the learned insertion."""
    if seed not in LOCKED["door"]:
        raise ValueError(f"no locked policies for training seed {seed}")
    return {"door": "run:" + LEARNED_DOOR.format(seed=seed),
            "insertion": "run:" + LEARNED_INSERTION.format(seed=seed)}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def skill_record(actor: str, skill: str) -> dict:
    """What a slot ran: a script's name, or a trained run's checkpoint with the sha256 prefixes
    of its model and normalization, and whether they are a lock's (`locked_seed`, else None)."""
    if not actor.startswith("run:"):
        return {"actor": actor}
    path, _, which = actor[4:].partition("@")
    which = which or "best"
    run = Path(path)
    sha = (_sha(run / f"{which}_model.zip"), _sha(run / f"{which}_vecnormalize.pkl"))
    locked = next((s for s, v in LOCKED.get(skill, {}).items() if v == sha), None)
    return {"actor": actor, "run": path, "checkpoint": which, "model_sha256": sha[0],
            "vecnormalize_sha256": sha[1], "locked_seed": locked}


def utilization(timeline: list, testers: list[str], t0: float, t1: float) -> dict[str, float]:
    """The share of [t0, t1] each tester spent RUNNING, from the timeline's state changes."""
    out = {}
    span = max(t1 - t0, 1e-9)
    for name in testers:
        rows = [(t, s) for t, n, s, _ in timeline if n == name]
        busy, since = 0.0, None
        for t, s in rows:
            if s == RUNNING and since is None:
                since = t
            elif s != RUNNING and since is not None:
                busy += t - since
                since = None
        if since is not None:
            busy += t1 - since
        out[name] = round(busy / span, 4)
    return out


def first_pass(r) -> bool:
    """Through the cell once, cleanly, into the PASS tray."""
    return (r.sorted_to == "pass_tray" and not r.failures and r.scan is not None
            and r.scan.get("tries", 1) == 1 and len(r.inserts) == 1)


def _median(xs) -> float | None:
    return round(float(np.median(xs)), 2) if len(xs) else None


ROUTINE = ("tray swap", "rework collected")    # an operator's routine visits, not interventions


def door_kpis(log: list[dict], blocked) -> dict:
    """The door moves (TestCellController.door_log): how many, how many did not leave the
    tester open (or shut and latched), per kind and command with their time and peak force;
    slams; the hand-overs outside the door skill's trained range (control/test_cell
    .handover_pose); the testers taken out of the shift."""
    by: dict[str, list] = {}
    for d in log:
        by.setdefault(f"{d['kind']}/{d['command']}", []).append(d)
    hand = [d["handover"] for d in log if "handover" in d]
    return {
        "moves": len(log), "failed": sum(not d["ok"] for d in log),
        "slams": sum(d.get("slams", 0) for d in log),
        "by_kind_command": {k: {"n": len(v), "failed": sum(not d["ok"] for d in v),
                                "median_s": _median([d["s"] for d in v]),
                                "peak_force_median": _median([d["peak_force"] for d in v
                                                              if "peak_force" in d]),
                                "peak_force_max": max((d["peak_force"] for d in v
                                                       if "peak_force" in d), default=None)}
                            for k, v in sorted(by.items())},
        "handovers": len(hand), "handovers_outside": sum(not h["inside"] for h in hand),
        "handover_range": {k: [min(h[k] for h in hand), max(h[k] for h in hand)]
                           for k in ("height", "radial", "side", "yaw_deg")} if hand else None,
        "testers_blocked": sorted(blocked),
    }


def insertion_kpis(inserts: list[dict]) -> dict:
    """The insertion attempts (ModuleRecord.inserts): attempts, seats, the first try's seat
    rate and time, time and peak nest force (the cell's watch), modules the slot let go of, and
    for a learned insertion its own env's judgement (`skill`)."""
    first = [i for i in inserts if i["attempt"] == 0]
    skill = [i["skill"] for i in inserts if "skill" in i]
    out = {"attempts": len(inserts), "seated": sum(i["seated"] for i in inserts),
           "first_try_rate": round(float(np.mean([i["seated"] for i in first])), 4)
           if first else None,
           "first_try_seated_s_median": _median([i["s"] for i in first if i["seated"]]),
           "median_s": _median([i["s"] for i in inserts]),
           "peak_force_median": _median([i["peak_force"] for i in inserts]),
           "peak_force_max": max((i["peak_force"] for i in inserts), default=None),
           "released_by_slot": sum(bool(i.get("released_by_slot")) for i in inserts)}
    if skill:
        out["skill"] = {"success": sum(s["success"] for s in skill),
                        "failures": dict(Counter(s["failure"] for s in skill if s["failure"])),
                        "time_s_median": _median([s["time_s"] for s in skill]),
                        "peak_force_median": _median([s["peak_force"] for s in skill]),
                        "peak_force_max": max(s["peak_force"] for s in skill),
                        "over_50n": sum(s["peak_force"] > 50.0 for s in skill)}
    return out


def unload_kpis(unloads: list[dict]) -> dict:
    """The unloads out of a tester's nest (ModuleRecord.unloads, v4.2's force watch): how many,
    the pull, the peak nest force (2 ms physics steps; the cell's 50 ms sample beside it) and
    how many passed 30 N and the 50 N damage limit, the module's tilt in the hand at the end,
    and the time."""
    forces = [u["peak_force"] for u in unloads]
    return {"unloads": len(unloads), "pull": sorted({u["pull"] for u in unloads}),
            "held": sum(u["held"] for u in unloads),
            "peak_force_median": _median(forces), "peak_force_max": max(forces, default=None),
            "peak_force_50ms_max": max((u["peak_force_50ms"] for u in unloads), default=None),
            "over_30n": sum(f > 30.0 for f in forces), "over_50n": sum(f > 50.0 for f in forces),
            "tilt_deg_median": _median([u["tilt_deg"] for u in unloads]),
            "tilt_deg_max": max((u["tilt_deg"] for u in unloads), default=None),
            "cocked_over_2deg": sum(u["tilt_deg"] > 2.0 for u in unloads),
            "median_s": _median([u["s"] for u in unloads])}


def kpis(ctl: TestCellController) -> dict:
    recs = ctl.records
    t0, t1 = ctl.t_start, ctl.t_end
    span = max(t1 - t0, 1e-9)
    sorted_ = [r for r in recs if r.judged]
    rework = [r for r in recs if r.sorted_to == "rework_tray"]
    handled = sorted_ + rework
    taken = [r for r in recs if r.t_taken is not None]
    util = utilization(ctl.timeline, list(ctl.cell.machines), t0, t1)
    confusion = Counter(f"{'good' if r.good else 'bad'}->{r.sorted_to or 'not_sorted'}"
                        for r in recs)
    caught = Counter()
    for r in recs:
        if not r.good:
            caught[r.reject_reason if r.sorted_to == "fail_bin" and r.reject_reason
                   else "not_tested" if r.sorted_to == "rework_tray" else "missed"] += 1
    results = [r.test_result for r in recs if r.test_result in ("pass", "fail")]
    times: dict[str, list] = {}
    for a in ctl.activities:
        times.setdefault(a["what"], []).append(a["t1"] - a["t0"])
    failures = Counter(e["stage"] for e in ctl.events if e["stage"] != "operator")
    operator = Counter(e["why"] for e in ctl.events if e["stage"] == "operator")
    inserts = [i for r in recs for i in r.inserts]
    escapes = [r for r in recs if not r.good and r.sorted_to == "pass_tray"]
    false_rejects = [r for r in recs if r.good and r.sorted_to == "fail_bin"]
    return {
        "modules": len(recs), "taken": len(taken), "sorted": len(sorted_),
        "tested": len(results),
        "not_tested": len(rework),
        "not_tested_by_reason": dict(Counter(r.rework_reason for r in rework)),
        "not_tested_truth": dict(Counter("good" if r.good else "bad" for r in rework)),
        "not_tested_rate": round(len(rework) / len(taken), 4) if taken else None,
        "not_sorted": sum(r.sorted_to is None and r.t_taken is not None for r in recs),
        "shift_s": round(span, 1), "timed_out": bool(ctl.timed_out),
        "modules_per_hour": round(len(sorted_) / span * 3600.0, 1),
        "handled_per_hour": round(len(handled) / span * 3600.0, 1),
        "seconds_per_module": round(span / len(sorted_), 1) if sorted_ else None,
        "utilization": util, "utilization_mean": round(float(np.mean(list(util.values()))), 4),
        "first_pass_yield": round(sum(first_pass(r) for r in taken) / len(taken), 4)
        if taken else None,
        "test_yield": round(results.count("pass") / len(results), 4) if results else None,
        "sort_correct": sum(r.correct for r in recs),
        "sort_correct_rate": round(sum(r.correct for r in sorted_) / len(sorted_), 4)
        if sorted_ else None,
        "confusion": dict(confusion),
        "escapes": len(escapes),
        "escaped": [{"serial": r.serial, "defects": [d for d in (r.electrical_defect, r.defect)
                                                     if d], "severity": r.severity}
                    for r in escapes],
        "false_rejects": len(false_rejects),
        "false_rejects_by_reason": dict(Counter(r.reject_reason for r in false_rejects)),
        "caught": dict(caught),
        "failures_by_stage": dict(failures), "operator": dict(operator),
        "operator_interventions": sum(v for k, v in operator.items() if k not in ROUTINE),
        "insertion": insertion_kpis(inserts),
        "unload": unload_kpis([u for r in recs for u in r.unloads]),
        "doors": door_kpis(getattr(ctl, "door_log", []), getattr(ctl, "blocked", set())),
        "activity_mean_s": {k: round(float(np.mean(v)), 2) for k, v in sorted(times.items())},
        "activity_total_s": {k: round(float(np.sum(v)), 1) for k, v in sorted(times.items())},
        "activity_share": {k: round(float(np.sum(v)) / span, 4)
                           for k, v in sorted(times.items())},
        "lead_time_median_s": _median([r.t_sorted - r.t_taken for r in recs
                                       if r.t_sorted is not None and r.t_taken is not None]),
        "tray_swaps": ctl.tray_swaps, "bin_emptied": ctl.bin_emptied,
        "rework_collected": ctl.rework_collected,
        "ik_failures": ctl.ik_failures,
    }


def run_shift(n: int, seed: int = 0, door="feel_v2", handover: str = "door_start",
              nest_belief: str = "camera", cycle_s: float = 45.0, fail_rate: float = 0.05,
              defect_rate: float = 0.03, residue_rate: float = 0.04, truths=None,
              insertion=None, dressing: bool = True, theme: str = "electronics",
              max_time: float | None = None, log=None, unload: str = "script",
              sensing: str = "truth", place=None, **cell) -> dict:
    """One shift of `n` modules (or the given `truths`), seeded by `seed`. `door` and
    `insertion` fill the controller's actor slots (a door actor's name or the actor; an
    insertion actor, default the straight-down placeholder). `unload`: the unload's pull
    ("script", v4.1's, or "compliant": control/extraction.py). `sensing` ("truth", v4.1's, or
    "realistic": control/sensing.py) and `place` (a control/tray_place.TrayPlaceConfig, None:
    the plain place): v4.2's options of the controller. `cell`: further TestCellConfig fields
    (e.g. `testers`, `tray_walls`, `grasp_torquescale`)."""
    cell_cfg = cell_config(cycle_s=cycle_s, dressing=dressing, theme=theme, **cell)
    built = TestCell.build(cell_cfg)
    truths = (truths if truths is not None
              else draw_truths(n, seed, fail_rate, defect_rate, residue_rate))
    ctl = TestCellController(built, door=door, handover=handover, insertion=insertion,
                             nest_belief=nest_belief, seed=seed, log=log, unload=unload,
                             sensing=sensing, place=place)
    try:
        ctl.run_shift(truths, seed=seed, max_time=max_time)
    finally:
        built.close()
    return {
        "config": {"n": len(truths), "seed": seed, "door": ctl.door.name, "handover": handover,
                   "insertion": ctl.insertion.name, "unload": ctl.pull,
                   "nest_belief": nest_belief,
                   "cycle_s": cycle_s, "fail_rate": fail_rate, "defect_rate": defect_rate,
                   "residue_rate": residue_rate, "theme": theme, "dressing": dressing,
                   "testers": {s.name: {"stop": s.stop, "angle": s.angle, "kind": s.kind,
                                        "planned": s.planned_kind, "stand_in": s.stand_in,
                                        "clearance": s.config.clearance}
                               for s in cell_cfg.testers},
                   # v4.2's options, named only when set (a v4.1 shift's config is unchanged)
                   **({"sensing": sensing} if sensing != "truth" else {}),
                   **({"place": dict(ctl.place_config.__dict__)} if place is not None else {}),
                   **({"grasp_torquescale": cell_cfg.grasp_torquescale}
                      if cell_cfg.grasp_torquescale != 1.0 else {}),
                   **({"tray_walls": True, "tray_clearance": cell_cfg.tray_clearance}
                      if cell_cfg.tray_walls else {})},
        "kpis": kpis(ctl),
        "modules": [r.as_dict() for r in ctl.records],
        "events": ctl.events,
        "doors": ctl.door_log,
        "activities": ctl.activities,
        "timeline": ctl.timeline,
    }
