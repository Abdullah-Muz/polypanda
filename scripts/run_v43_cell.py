"""v4.3: run physics shifts of a v4.3 cell (docs/v4_3_plan.md sections 5.2 and 11;
docs/v4_3_tooling.md; evaluation/v43_cell.py).

The cells: `fair` and `v42_seedS` (svf, each with its visit times from the v4.2 cell lock) and
`allrl_seedS` (the v4.2 cell of seed S with the learned scheduler of seed S: `scheduler="policy"`,
its believed visit times the v4.2 cell's own Timing). Every v4.2 condition; learned slots their
locks (configs/cell_locks.yaml). Built on scripts/run_v42_cell.py (its shift worker and its
output form), whose own guard stays as it is (it runs svf only).

**Development shifts** (seeds 100-119; the gap check's 2 per seed are 100-101): the scheduler is
the lock's run of the seed (checked by sha256) unless `--scheduler-run <dir>` names a candidate
(non-binding); `--candidates` lets an unlocked v4.2 skill stand in (non-binding); svf's and the
policy's visit times are the cell lock's unless `--visit-times`.

**The final shifts** (seeds 3001-3006, 30 modules, run once): `--final-shift`, which refuses
unless every v4.2 guard of the cell passes (v42_cell.final_problems: every skill locked for every
training seed, the cell binding, each learned slot its lock of the cell's seed by sha256, the
visit times the cell lock's), the seeds and size are the final shifts', and for the all-RL cell
the scheduler is the scheduler lock's run of the cell's seed (sha256 of its final checkpoint)
and the lock's Timing files are the cell lock's; also a clean tree, the visit times committed,
no --force, no --max-time, no --scheduler-run, no --visit-times, no --candidates, a new result.
`--dry-run` checks everything and runs nothing. Never run the final shifts outside
scripts/final_cell_v43.sh.

  MUJOCO_GL=egl uv run python scripts/run_v43_cell.py --cell allrl_seed0 --seeds 100 101 --jobs 2
  MUJOCO_GL=egl uv run python scripts/run_v43_cell.py --cell allrl_seed0 \
      --seeds 3001 3002 3003 3004 3005 3006 --final-shift --dry-run
Writes results/v4/v43_cell/{dev,final}/<cell>_n<n>_seeds<...>.json unless --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_test_cell import pooled  # noqa: E402
from run_v42_cell import _shift, git_state, tracked  # noqa: E402

from polypanda.evaluation import v42_cell as vc  # noqa: E402
from polypanda.evaluation import v43_cell as v43  # noqa: E402

OUT = Path("results/v4/v43_cell")


def scheduler_record(run_dir: str, entry: dict | None, seed: int) -> dict:
    from polypanda.scheduling import v43_lock as lk
    from polypanda.scheduling.v43_eval import policy_record
    rec = policy_record(f"run:{run_dir}@{lk.judged_checkpoint_of(run_dir)}")
    rec["locked"] = bool(entry is not None and not lk.entry_problems(entry)
                         and not lk.last_round_problems(entry)
                         and not lk.policy_problems(entry, seed, run_dir))
    return rec


def plan(args, p: argparse.ArgumentParser, entry: dict | None):
    """Everything checked, nothing run: (the v4.2 cell, skills, scheduler record, git, output,
    jobs). Refusals through p.error."""
    from polypanda.evaluation.test_cell import skill_record
    from polypanda.scheduling import v43_lock as lk
    try:
        kind, base, seed = v43.parse(args.cell)
    except ValueError as exc:
        p.error(str(exc))
    sched = v43.scheduler_of(args.cell)
    if args.final_shift:
        bad = [f"--{x.replace('_', '-')} is never used on a final shift"
               for x in ("candidates", "scheduler_run", "visit_times", "force", "max_time")
               if getattr(args, x) not in (None, False)]
        if bad:
            p.error("REFUSED, the final shifts:\n  - " + "\n  - ".join(bad))
    try:
        cell = vc.resolve(base, candidates=args.candidates)
    except ValueError as exc:
        if not args.final_shift:
            p.error(str(exc))
        p.error("REFUSED, the final shifts:\n  - " + "\n  - ".join(
            [*vc.missing_locks(), str(exc), *vc.visit_times_problems(base)]))
    skills = {slot: skill_record(actor, slot) for slot, actor in cell.actors.items()}
    git = git_state()
    entry_ = vc.visit_times_lock(base)
    visit = args.visit_times or (entry_["file"] if entry_ else None)
    run_dir, srec, sched_bad = None, None, []
    if sched == "policy":
        if args.scheduler_run:
            run_dir = args.scheduler_run
        elif entry is not None and not lk.entry_problems(entry):
            run_dir = str(Path.cwd() / lk.run_of(entry, seed)[0])
        if run_dir is None:
            if not args.final_shift:
                p.error("the all-RL cell needs the scheduler lock (configs/scheduler_locks.yaml) "
                        "or, for a development shift, --scheduler-run <run dir>")
            sched_bad = v43.scheduler_problems(entry, seed, "", Path.cwd())
        else:
            if not Path(run_dir, "metadata.yaml").exists():
                p.error(f"{run_dir}: not a run directory")
            srec = scheduler_record(run_dir, entry, seed)
            sched_bad = v43.scheduler_problems(entry, seed, run_dir, Path.cwd())
    elif args.scheduler_run:
        p.error(f"{args.cell} runs svf: no --scheduler-run")
    if args.final_shift:
        problems = v43.final_problems(args.cell, cell, skills, args.seeds, args.n, sched,
                                      sched_bad)
        if git["dirty"]:
            problems.append("a final shift runs from a clean, committed tree")
        if visit is not None and not tracked(visit):
            problems.append(f"the visit times {visit} are not committed")
        if problems:
            p.error("REFUSED, the final shifts:\n  - " + "\n  - ".join(problems))
    else:
        problems = v43.dev_seed_problems(args.seeds)
        if problems:
            p.error("; ".join(problems))
        if visit is None:
            p.error(f"{sched} needs the cell's visit times: the cell lock's entry for {base} "
                    "or --visit-times <timing json>")
        from polypanda.scheduling.timing import Timing
        try:
            Timing.read(visit)
        except (OSError, TypeError, ValueError) as exc:
            p.error(f"the visit times {visit}: {exc}")
    where = "final" if args.final_shift else "dev"
    seeds = "-".join(str(s) for s in args.seeds)
    out = args.out or OUT / where / f"{args.cell}_n{args.n}_seeds{seeds}.json"
    if out.exists() and not args.force:
        p.error(f"{out} exists (--out another file{'' if args.final_shift else ', or --force'})")
    jobs = []
    for s in args.seeds:
        kw = vc.run_kwargs(cell, args.n, s, "svf", visit)
        if sched == "policy":
            kw.update(scheduler="policy", policy=f"run:{run_dir}@{srec['checkpoint']}")
        if args.max_time is not None:
            kw["max_time"] = args.max_time
        jobs.append(kw)
    binding = cell.binding and (sched == "svf" or bool(srec and srec["locked"]))
    return cell, skills, srec, binding, git, out, jobs, visit


def main(argv=None) -> None:
    from polypanda.scheduling import v43_lock as lk
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell", required=True, help=f"one of {', '.join(v43.cell_names())}")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--n", type=int, default=v43.FINAL_MODULES)
    p.add_argument("--scheduler-run", default=None,
                   help="development only: a candidate scheduler run (NON-BINDING)")
    p.add_argument("--visit-times", default=None,
                   help="development only: the visit times (default: the cell lock's)")
    p.add_argument("--candidates", action="store_true",
                   help="development only: unlocked v4.2 skills stand in (NON-BINDING)")
    p.add_argument("--final-shift", action="store_true",
                   help="the final shifts (3001-3006, 30 modules, run once): guarded")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-time", type=float, default=None)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cell, skills, srec, binding, git, out, jobs, visit = plan(args, p, lk.load_entry())
    status = "BINDING" if binding else "NON-BINDING"
    print(f"{args.cell} (the v4.2 cell {cell.name}, {status}): {len(jobs)} shift(s) of {args.n} "
          f"modules, seeds {args.seeds}, {jobs[0]['scheduler']} with {visit} -> {out}")
    for slot, rec in skills.items():
        lock = (f" (lock of seed {rec['locked_seed']})" if rec.get("locked_seed") is not None
                else " (NOT a lock's checkpoint)" if "run" in rec else "")
        print(f"   {slot:9s} {rec['actor']}{lock}")
    if srec:
        which = "the lock" if srec["locked"] else "NOT the lock"
        print(f"   scheduler {srec['run']}@{srec['checkpoint']} ({which}, {srec['model_sha256']} "
              f"{srec['vecnormalize_sha256']})")
    if args.dry_run:
        print("dry run: every check passed; nothing run")
        return
    out.parent.mkdir(parents=True, exist_ok=True)            # (before the hours of shifts)
    start = time.perf_counter()
    with Pool(min(args.jobs, len(jobs)), maxtasksperchild=1) as pool:
        shifts = pool.map(_shift, jobs, chunksize=1)
    wall = time.perf_counter() - start
    summary = pooled(shifts)
    out.write_text(json.dumps({
        "args": vars(args) | {"out": str(out)}, "git": git,
        "env": {"MUJOCO_GL": os.environ.get("MUJOCO_GL")}, "v43_cell": args.cell,
        "cell": cell.as_dict(), "binding": binding, "skills": skills, "scheduler": srec,
        "scheduler_lock": lk.load_entry(),
        "visit_times": {"file": visit, "sha256": vc.sha16(visit)},
        "wall_s": round(wall, 1), "summary": summary, "shifts": shifts}, indent=1, default=str))
    for s in shifts:
        k = s["kpis"]
        print(f"seed {s['config']['seed']}: {k['sorted']}/{k['modules']} judged in "
              f"{k['shift_s']:.0f} s ({k['modules_per_hour']} /h), not tested {k['not_tested']}"
              f" ({s['wall_s']:.0f} s wall)")
    print(f"   wrote {out} ({wall:.0f} s)")


if __name__ == "__main__":
    main()
