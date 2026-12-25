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

# --- the learned cell (docs/v4_1_targets.md, Part III; docs/v4_2_actors.md) ----------------------
# The lock table (configs/cell_locks.yaml): per skill, its locked run ({seed}: the training seed,
# its final checkpoint) and the sha256 prefixes (model, observation normalization) the lock
# recorded for each seed. v4.1's locks are the door's and the insertion's; v4.2's skills join the
# table as each is locked.
LOCKS_FILE = Path(__file__).resolve().parents[3] / "configs" / "cell_locks.yaml"


def load_locks(path: Path = LOCKS_FILE) -> dict[str, dict]:
    """The lock table: {skill: {"run": template, "doc": ..., "seeds": {seed: (model, norm)}}}."""
    import yaml
    data = yaml.safe_load(Path(path).read_text())
    return {skill: {"run": str(v["run"]), "doc": v.get("doc"),
                    "seeds": {int(s): (str(h[0]), str(h[1])) for s, h in v["seeds"].items()}}
            for skill, v in data.items()}


LOCK_TABLE = load_locks()
LOCKED = {skill: v["seeds"] for skill, v in LOCK_TABLE.items()}     # (v4.1's name for it)
LEARNED_DOOR = LOCK_TABLE["door"]["run"]
LEARNED_INSERTION = LOCK_TABLE["insertion"]["run"]
# Part III's scripted cell (v4.1: the door and the insertion); v4.2's slots, their scripts (the
# fair baselines' settings are fixed with v4.2's targets: docs/v4_2_plan.md section 3)
SCRIPTED_CELL = {"door": "feel_v2", "insertion": "search", "pick": "script",
                 "unload": "script", "present": "script", "place": "script"}
FINAL_SEEDS = (1001, 1002, 1003, 1004, 1005, 1006)            # the final shifts, run once


def learned_cell(seed: int | None = None, skills=None, script=(),
                 seeds: dict[str, int] | None = None) -> dict[str, str]:
    """The learned cell's actors: each skill's locked policy (the lock table) of training seed
    `seed`, for every skill with a lock for that seed (v4.1: the learned door, on testers A, a
    lid, and B, a drawer, C being pneumatic, and the learned insertion), or for `skills` only;
    or per skill, `seeds` ({skill: training seed}). `script`: skills swapped back to the
    scripted cell's actor (SCRIPTED_CELL), e.g. a leave-one-out cell."""
    if seeds is None:
        if seed is None:
            raise ValueError("a training seed, or a seed per skill")
        if skills is None:
            skills = [s for s, v in LOCK_TABLE.items() if seed in v["seeds"]]
        seeds = {s: seed for s in skills}
    if not seeds:
        raise ValueError(f"no locked policies for training seed {seed}")
    out = {}
    for skill, s in seeds.items():
        if skill not in LOCK_TABLE or s not in LOCK_TABLE[skill]["seeds"]:
            raise ValueError(f"no locked {skill} policy for training seed {s}")
        out[skill] = "run:" + LOCK_TABLE[skill]["run"].format(seed=s)
    for skill in script:
        if skill not in out:
            raise ValueError(f"{skill} is not a learned slot of this cell")
        out[skill] = SCRIPTED_CELL[skill]
    return out


def parse_learned(spec: str) -> dict[str, int]:
    """`--learned` (scripts/run_test_cell.py): "S" (every skill locked for training seed S) or
    "skill=S,skill=S" (a seed per skill), as {skill: seed}."""
    spec = str(spec).strip()
    if "=" not in spec:
        seed = int(spec)
        out = {s: seed for s, v in LOCK_TABLE.items() if seed in v["seeds"]}
        if not out:
            raise ValueError(f"no locked policies for training seed {seed}")
        return out
    out = {}
    for item in spec.split(","):
        skill, _, s = item.partition("=")
        out[skill.strip()] = int(s)
    learned_cell(seeds=out)                 # (checks every one has a lock)
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def skill_record(actor: str, skill: str) -> dict:
    """What a slot ran: a script's name, or a trained run's checkpoint with the sha256 prefixes
    of its model and normalization, and whether they are a lock's (`locked_seed`, else None:
    checked against the lock table's entry for `skill`).

    v4.4: the (iii) baseline arm ("baseline-zo:run:...", control/cell_actors.ZoBaselinePlace)
    runs a trained policy but is not learned: recorded with `learned` False, its label, and the
    policy's checkpoint under "policy_run" and "policy_locked_seed", never "run"."""
    from polypanda.control.cell_actors import BASELINE_ZO, ZoBaselinePlace
    if actor.startswith(BASELINE_ZO):
        inner = skill_record(actor.removeprefix(BASELINE_ZO), skill)
        return {"actor": actor, "baseline": "zo", "learned": False,
                "label": ZoBaselinePlace.label, "policy_run": inner["run"],
                **{k: inner[k] for k in ("checkpoint", "model_sha256", "vecnormalize_sha256")},
                "policy_locked_seed": inner["locked_seed"]}
    if not actor.startswith("run:"):
        return {"actor": actor}
    path, _, which = actor[4:].partition("@")
    which = which or "best"
    run = Path(path)
    sha = (_sha(run / f"{which}_model.zip"), _sha(run / f"{which}_vecnormalize.pkl"))
    locked = next((s for s, v in LOCKED.get(skill, {}).items() if v == sha), None)
    return {"actor": actor, "run": path, "checkpoint": which, "model_sha256": sha[0],
            "vecnormalize_sha256": sha[1], "locked_seed": locked}


def lock_problems(skills: dict[str, dict]) -> list[str]:
    """The final-shift guard's lock check: for every slot that runs a trained policy (its
    skill_record), why it may not run a final shift (no lock in the table for its skill, or a
    checkpoint that is not its lock's). Empty: every learned slot runs its lock."""
    out = []
    for slot, rec in skills.items():
        if rec.get("baseline") and rec.get("policy_locked_seed") is None:
            out.append(f"the {slot} baseline {rec['actor']} does not run a locked checkpoint")
        if "run" not in rec:
            continue
        if slot not in LOCK_TABLE:
            out.append(f"the {slot} slot has no lock in {LOCKS_FILE.name}")
        elif rec["locked_seed"] is None:
            out.append(f"the {slot} run {rec['actor']} is not its lock's checkpoint")
    return out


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


def job_summary(jobs: list[dict], ok: str, force: str | None = None) -> dict:
    """One skill's jobs: how many, how many came out right (`ok`, the job's own outcome key),
    their time (median and total, s), the force where it is watched (`force`), and for a learned
    actor its env's own judgement (`skill`: successes and failures)."""
    s = [j["s"] for j in jobs if j.get("s") is not None]
    out = {"n": len(jobs), "ok": sum(bool(j.get(ok)) for j in jobs),
           "ok_rate": round(sum(bool(j.get(ok)) for j in jobs) / len(jobs), 4) if jobs else None,
           "median_s": _median(s), "total_s": round(float(np.sum(s)), 1)}
    if force is not None:
        f = [j[force] for j in jobs if j.get(force) is not None]
        out |= {"peak_force_median": _median(f), "peak_force_max": max(f, default=None)}
    skill = [j["skill"] for j in jobs if "skill" in j]
    if skill:
        out["skill"] = {"success": sum(bool(k["success"]) for k in skill),
                        "failures": dict(Counter(k["failure"] for k in skill if k["failure"]))}
    return out


def skill_kpis(modules: list[dict], doors: list[dict]) -> dict:
    """v4.2: every job by slot (docs/v4_2_actors.md), so cells compare skill by skill: the door
    moves (ok: the tester open, or shut and latched), the picks (held; the module's offset in
    the hand, mm), the insertion attempts (seated; the cell's nest-force watch), the unloads
    (held; the 2 ms nest-force watch), the presentations (the label seen, the hand's speed at
    the image), and the places (landed where they were put). `modules`: ModuleRecord dicts."""
    jobs = {k: [j for m in modules for j in m.get(k, [])]
            for k in ("picks", "inserts", "unloads", "presents", "places")}
    offsets = [p["offset_mm"] for p in jobs["picks"] if p.get("offset_mm") is not None]
    speeds = [p["capture_speed"] for p in jobs["presents"]]
    return {
        "door": job_summary(doors, "ok", "peak_force"),
        "pick": job_summary(jobs["picks"], "held") | {
            "offset_mm_median": _median(offsets), "offset_mm_max": max(offsets, default=None)},
        "insertion": job_summary(jobs["inserts"], "seated", "peak_force"),
        "unload": job_summary(jobs["unloads"], "held", "peak_force"),
        "present": job_summary(jobs["presents"], "label_seen") | {
            "capture_speed_max": max(speeds, default=None)},
        "place": job_summary(jobs["places"], "ok"),
    }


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
        # (bug hunt d832398, for the user's decision; C2 itself unchanged) beside C2: every
        # module the robot judged "not tested", wherever it ended (a REWORK place that fell
        # out of its pocket is cleared by an operator, and drops out of `not_tested`), and every
        # readable module taken that was never tested nor judged (operator clears: jammed in
        # the nest, a door that would not open, a failed pick)
        "not_tested_verdict": sum(r.verdict == "not_tested" for r in recs),
        "never_tested": sum(r.t_taken is not None and not r.judged
                            and r.test_result not in ("pass", "fail")
                            and (r.scan or {}).get("read", True) for r in recs),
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
        "skills": skill_kpis([r.as_dict() for r in recs], getattr(ctl, "door_log", [])),
    } | ({"speed_governor": ctl.governor.stats()}
         if getattr(ctl, "governor", None) is not None else {})


def speed_limit_config(limit):
    """A SpeedLimitConfig from None (off), "proposed", a dict of its fields, or itself."""
    from polypanda.control.speed_limit import SpeedLimitConfig
    if limit is None or isinstance(limit, SpeedLimitConfig):
        return limit
    if limit == "proposed":
        return SpeedLimitConfig.proposed()
    return SpeedLimitConfig(**dict(limit))


def run_shift(n: int, seed: int = 0, door="feel_v2", handover: str = "door_start",
              nest_belief: str = "camera", cycle_s: float = 45.0, fail_rate: float = 0.05,
              defect_rate: float = 0.03, residue_rate: float = 0.04, truths=None,
              insertion=None, dressing: bool = True, theme: str = "electronics",
              max_time: float | None = None, log=None, unload="script",
              slots: dict | None = None, speed_limit=None, check_contracts: bool = False,
              sensing: str = "truth", place=None, fast_scripts=False, scheduler: str = "lw",
              visit_times=None, force_watch: str = "v4.1", policy=None, **cell) -> dict:
    """One shift of `n` modules (or the given `truths`), seeded by `seed`. `door` and
    `insertion` fill the controller's actor slots (a door actor's name or the actor; an
    insertion actor, default the straight-down placeholder). `unload`: the unload slot (its
    pull, "script", v4.1's, or "compliant": control/extraction.py; or "run:<path>[@final]", or
    an actor); `slots`: v4.2's other slots, {"pick", "present", "place": None or "script"
    (today's scripts), "run:<path>[@final]" or an actor} (control/cell_actors.py).
    `speed_limit`: the shared speed limits (None: off; "proposed"; a dict or a control/speed_limit
    .SpeedLimitConfig). `check_contracts`: record the slots' contract checks. `sensing`
    ("truth", v4.1's, or "realistic": control/sensing.py) and `place` (a control/tray_place
    .TrayPlaceConfig, None: the plain place): v4.2's options of the controller. `fast_scripts`
    (v4.2: the speed-matched scripts, control/fast_scripts.py; needs `speed_limit`), `scheduler`
    ("lw" or v4.3's "svf") and `visit_times` (svf's mean times: a Timing or its JSON path): the
    controller's too, and `force_watch` ("v4.1" or "2ms": the cell's own 2 ms watches on every
    insertion and every tray place, whatever actor; control/test_cell.FORCE_WATCHES).
    `policy` (v4.3, with `scheduler` "policy": control/cell_scheduler.py): the scheduler; its
    decision log is returned ("decisions"; only then).
    `cell`: further TestCellConfig fields (e.g. `testers`, `tray_walls`,
    `grasp_torquescale`)."""
    from dataclasses import asdict
    limit = speed_limit_config(speed_limit)
    cell_cfg = cell_config(cycle_s=cycle_s, dressing=dressing, theme=theme, **cell)
    built = TestCell.build(cell_cfg)
    truths = (truths if truths is not None
              else draw_truths(n, seed, fail_rate, defect_rate, residue_rate))
    ctl = TestCellController(built, door=door, handover=handover, insertion=insertion,
                             nest_belief=nest_belief, seed=seed, log=log, unload=unload,
                             slots=slots, speed_limit=limit,
                             check_contracts=check_contracts,
                             sensing=sensing, place=place, fast_scripts=fast_scripts,
                             scheduler=scheduler, visit_times=visit_times,
                             force_watch=force_watch, policy=policy)
    try:
        ctl.run_shift(truths, seed=seed, max_time=max_time)
    finally:
        built.close()
    named = {s: ctl.slot_actor(s).name for s in ("pick", "present", "place")}
    return {
        "config": {"n": len(truths), "seed": seed, "door": ctl.door.name, "handover": handover,
                   "insertion": ctl.insertion.name, "unload": ctl.unloader.name,
                   "nest_belief": nest_belief,
                   "cycle_s": cycle_s, "fail_rate": fail_rate, "defect_rate": defect_rate,
                   "residue_rate": residue_rate, "theme": theme, "dressing": dressing,
                   "testers": {s.name: {"stop": s.stop, "angle": s.angle, "kind": s.kind,
                                        "planned": s.planned_kind, "stand_in": s.stand_in,
                                        "clearance": s.config.clearance}
                               for s in cell_cfg.testers},
                   # v4.2's slots and speed limits, named only when set (a v4.1 shift's config
                   # is unchanged)
                   **({"slots": named} if any(v != "script" for v in named.values()) else {}),
                   **({"speed_limit": asdict(limit)} if limit is not None else {}),
                   **({"sensing": sensing} if sensing != "truth" else {}),
                   **({"place": dict(ctl.place_config.__dict__)} if place is not None else {}),
                   **({"fast_scripts": asdict(ctl.fast)} if ctl.fast is not None else {}),
                   **({"scheduler": scheduler, "visit_times": ctl.visit_times.name}
                      if scheduler != "lw" else {}),
                   **({"policy": getattr(ctl.policy, "name", type(ctl.policy).__name__)}
                      if scheduler == "policy" else {}),
                   **({"force_watch": force_watch} if force_watch != "v4.1" else {}),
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
        **({"decisions": ctl.decisions} if scheduler == "policy" else {}),
    }
