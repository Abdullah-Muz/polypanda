"""v4.1: run shifts of the electronics test cell and report its KPIs (evaluation/test_cell.py).

One shift per seed, in parallel. Each shift draws its modules' hidden truths from its seed, runs
the cell controller with the door and insertion actors given, and records every module,
activity, event, door move and tester state.

Part III (docs/v4_1_targets.md) compares two cells on the same shifts, on the planned testers:
- **the scripted cell**: `--testers planned --door feel_v2 --insertion search`;
- **the learned cell**: `--testers planned --learned S`, training seed S's locked policies
  (evaluation/test_cell.learned_cell): the learned door (`run:runs/door_v3_ppo_r3_seedS@final`,
  on testers A and B; C is pneumatic) and the learned insertion
  (`run:runs/insertion_ppo_r2_seedS@final`, on all three). `--door run:...` and
  `--insertion run:...` name any run instead (a checkpoint other than the lock's is recorded
  as such).
Every result records what each slot ran (a script, or a run's checkpoint with its sha256
prefixes and whether it is a lock's: evaluation/test_cell.skill_record).

`--unload compliant` (v4.2) runs the cell's unload with the compliant pull (control/extraction.py;
the default "script" is v4.1's, unchanged); every unload's nest-force watch is recorded either way
(each module's "unloads", the KPIs' "unload").

Development shifts use seeds 1-99. **The final shifts** (seeds 1001-1006, run once) need
`--final-shift`, which refuses a dirty tree, other seeds, an existing result, and a learned
policy that is not its lock's.

Usage:
  uv run python scripts/run_test_cell.py --n 30 --seeds 1 2 3 --testers planned \
      --door feel_v2 --insertion search --jobs 3
  uv run python scripts/run_test_cell.py --n 30 --seeds 1 2 3 --testers planned --learned 0 \
      --jobs 3
Writes results/v4/test_cell/<door>_<insertion>[_planned]_n<n>_seeds<...>.json (the learned
cell: learned_seed<S>_...; with the git commit; an existing file is kept unless --force, never
for a final shift) and prints the KPIs of each shift and of all together.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path


def _shift(args: dict) -> dict:
    from polypanda.evaluation.test_cell import run_shift
    from polypanda.simulation.test_cell import planned_testers
    args = dict(args)
    if args.pop("testers") == "planned":       # the plan's own kinds: lid, drawer, pneumatic
        args["testers"] = planned_testers(args["cycle_s"])
    t = time.perf_counter()
    out = run_shift(**args)
    out["wall_s"] = round(time.perf_counter() - t, 1)
    return out


def pooled(shifts: list[dict]) -> dict:
    """The shifts' KPIs pooled: counts summed, rates over the sums."""
    from polypanda.evaluation.test_cell import door_kpis, insertion_kpis, unload_kpis
    k = [s["kpis"] for s in shifts]
    span = sum(x["shift_s"] for x in k)
    total = {f: sum(x[f] for x in k) for f in ("modules", "taken", "sorted", "tested",
                                              "not_tested", "not_sorted", "sort_correct",
                                              "escapes", "false_rejects")}
    mods = [m for s in shifts for m in s["modules"]]
    taken = [m for m in mods if m["t_taken"] is not None]
    fp = sum(m["sorted_to"] == "pass_tray" and not m["failures"] and len(m["inserts"]) == 1
             and (m["scan"] or {}).get("tries", 1) == 1 for m in taken)
    inserts = [i for m in mods for i in m["inserts"]]
    util = [u for x in k for u in x["utilization"].values()]
    results = [m["test_result"] for m in mods if m["test_result"] in ("pass", "fail")]
    activity = sum((Counter(x["activity_total_s"]) for x in k), Counter())
    n_vision = sum(m["vision"] is not None for m in mods)
    doors = door_kpis([d for s in shifts for d in s.get("doors", [])],
                      [f"{s['config']['seed']}:{t}" for s in shifts
                       for t in s["kpis"].get("doors", {}).get("testers_blocked", [])])
    return total | {
        "shift_s": round(span, 1),
        "modules_per_hour": round(total["sorted"] / span * 3600.0, 1) if span else None,
        "handled_per_hour": round((total["sorted"] + total["not_tested"]) / span * 3600.0, 1)
        if span else None,
        "not_tested_rate": round(total["not_tested"] / len(taken), 4) if taken else None,
        "not_tested_by_reason": dict(sum((Counter(x["not_tested_by_reason"]) for x in k),
                                         Counter())),
        "not_tested_truth": dict(sum((Counter(x["not_tested_truth"]) for x in k), Counter())),
        "utilization_mean": round(sum(util) / len(util), 4) if util else None,
        "first_pass_yield": round(fp / len(taken), 4) if taken else None,
        "test_yield": round(results.count("pass") / len(results), 4) if results else None,
        "sort_correct_rate": round(total["sort_correct"] / total["sorted"], 4)
        if total["sorted"] else None,
        "insertion_first_try_rate": insertion_kpis(inserts)["first_try_rate"],
        "insertion_peak_force_max": max((i["peak_force"] for i in inserts), default=None),
        "insertion": insertion_kpis(inserts),
        "unload": unload_kpis([u for m in mods for u in m.get("unloads", [])]),
        "doors": doors,
        "activity_total_s": {a: round(v, 1) for a, v in sorted(activity.items())},
        "activity_share": {a: round(v / span, 4) for a, v in sorted(activity.items())},
        "vision_s_per_inspection": round(activity.get("vision", 0.0) / n_vision, 2)
        if n_vision else None,
        "failures_by_stage": dict(sum((Counter(x["failures_by_stage"]) for x in k), Counter())),
        "operator": dict(sum((Counter(x["operator"]) for x in k), Counter())),
        "operator_interventions": sum(x.get("operator_interventions", 0) for x in k),
        "false_rejects_by_reason": dict(sum((Counter(x["false_rejects_by_reason"]) for x in k),
                                            Counter())),
        "caught": dict(sum((Counter(x["caught"]) for x in k), Counter())),
    }


def main() -> None:
    from polypanda.evaluation.test_cell import FINAL_SEEDS, learned_cell, skill_record
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", type=int, default=30, help="modules per shift")
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--door", default=None,
                   help="line_camera, a door script (feel_v2, feel, camera, nominal, expert) or "
                        "run:<path>@final (default feel_v2)")
    p.add_argument("--insertion", default=None,
                   help="straight_down, search (control/scripted_insertion.py) or "
                        "run:<path>[@final] (the learned insertion; default straight_down)")
    p.add_argument("--learned", type=int, choices=(0, 1, 2), default=None, metavar="SEED",
                   help="the learned cell: training seed SEED's locked door and insertion "
                        "policies (not with --door or --insertion)")
    p.add_argument("--testers", choices=("stand_in", "planned"), default="stand_in",
                   help="stand_in: three lid testers (B, C standing in); planned: lid, drawer, "
                        "pneumatic")
    p.add_argument("--unload", choices=("script", "compliant"), default="script",
                   help="the unload's pull out of the nest: script (v4.1's) or compliant "
                        "(control/extraction.py)")
    p.add_argument("--handover", choices=("carry", "door_start"), default="door_start")
    p.add_argument("--nest-belief", choices=("camera", "true"), default="camera")
    p.add_argument("--cycle-s", type=float, default=45.0, help="each test's duration (s)")
    p.add_argument("--no-dressing", action="store_true", help="the bare cell (faster)")
    p.add_argument("--final-shift", action="store_true",
                   help="the final shifts (seeds 1001-1006, run once): guarded")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", type=Path)
    p.add_argument("--force", action="store_true", help="overwrite an existing result file")
    args = p.parse_args()
    if args.learned is not None:
        if args.door or args.insertion:
            p.error("--learned names both slots: not with --door or --insertion")
        cell = learned_cell(args.learned)
        args.door, args.insertion = cell["door"], cell["insertion"]
    args.door = args.door or "feel_v2"
    args.insertion = args.insertion or "straight_down"
    if args.door.startswith("run:") and "@" not in args.door:
        p.error("a door run needs its checkpoint: run:<path>@final (or @best)")
    if args.insertion not in ("straight_down", "search") and not args.insertion.startswith(
            "run:"):
        p.error(f"unknown insertion {args.insertion!r}")
    if args.insertion.startswith("run:") and "@" not in args.insertion:
        args.insertion += "@final"          # (PolicyInsertion's default: the lock's checkpoint)
    run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()  # noqa: E731
    git = {"commit": run("git", "rev-parse", "HEAD"),
           "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}
    skills = {"door": skill_record(args.door, "door"),
              "insertion": skill_record(args.insertion, "insertion")}
    final = [s for s in args.seeds if s in FINAL_SEEDS]
    if final and not args.final_shift:
        p.error(f"seeds {final} are the final shifts' (run once): they need --final-shift")
    if args.final_shift:
        if len(final) != len(args.seeds):
            p.error("--final-shift runs the final shifts' seeds (1001-1006) only")
        if git["dirty"]:
            p.error("a final shift runs from a clean, committed tree")
        for slot, rec in skills.items():
            if "run" in rec and rec["locked_seed"] is None:
                p.error(f"the {slot} run {rec['actor']} is not its lock's checkpoint")
        if args.force:
            p.error("a final shift's result is never overwritten (no --force)")
    jobs = [{"n": args.n, "seed": s, "door": args.door, "insertion": args.insertion,
             "handover": args.handover, "testers": args.testers,
             "nest_belief": args.nest_belief, "cycle_s": args.cycle_s,
             "dressing": not args.no_dressing, "unload": args.unload} for s in args.seeds]
    if args.learned is not None:
        name = f"learned_seed{args.learned}"
    else:
        name = "_".join(a.replace("run:", "").replace("/", "_").replace("@", "_")
                        for a in (args.door, args.insertion))
    seeds = "-".join(str(s) for s in args.seeds)
    out = args.out or (Path("results/v4/test_cell")
                       / f"{name}{'_planned' if args.testers == 'planned' else ''}"
                         f"{'_compliant' if args.unload == 'compliant' else ''}"
                         f"_n{args.n}_seeds{seeds}.json")
    if out.exists() and not args.force:            # results record the code they came from
        p.error(f"{out} exists (--out another file, or --force)")
    start = time.perf_counter()
    with Pool(min(args.jobs, len(jobs))) as pool:
        shifts = pool.map(_shift, jobs)
    wall = time.perf_counter() - start
    summary = pooled(shifts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args) | {"out": str(out)}, "git": git,
                               "skills": skills, "wall_s": round(wall, 1), "summary": summary,
                               "shifts": shifts}, indent=1, default=str))
    for s in shifts:
        k = s["kpis"]
        ins, doors = k["insertion"], k["doors"]
        print(f"seed {s['config']['seed']}: {k['sorted']}/{k['modules']} sorted in "
              f"{k['shift_s']:.0f} s ({k['modules_per_hour']} /h, handled "
              f"{k['handled_per_hour']} /h), utilization {k['utilization_mean']:.2f}, "
              f"escapes {k['escapes']}, false rejects {k['false_rejects']} "
              f"{k['false_rejects_by_reason']}, NOT TESTED {k['not_tested']} "
              f"{k['not_tested_by_reason']}, insertion first try {ins['first_try_rate']} "
              f"({ins['first_try_seated_s_median']} s), nest force {ins['peak_force_median']}/"
              f"{ins['peak_force_max']} N, door moves failed {doors['failed']}/{doors['moves']},"
              f" operator {k['operator_interventions']}, failures {k['failures_by_stage']} "
              f"({s['wall_s']:.0f} s wall)")
    print("all:", json.dumps(summary))
    print(f"   wrote {out} ({wall:.0f} s)")


if __name__ == "__main__":
    main()
