"""v4.2: run shifts of a named cell (docs/v4_2_targets.md section 6; docs/v4_2_cell.md).

The cells are the definitions of configs/v42_cells.yaml (evaluation/v42_cell.py): `fair`, and
per training seed S `v42_seedS`, `v41style_seedS`, `loo_{pick,unload,present,place}_seedS`.
Each runs with every v4.2 condition and the svf scheduler; its learned slots take their locks
from configs/cell_locks.yaml.

**Development shifts** (seeds 4-99): `--scheduler lw` for the shifts a cell's visit times are
fitted from (scripts/fit_cell_visit_times.py), or svf (the default) with `--visit-times`.
`--candidates` lets a skill that is not locked yet stand in by its candidate in the definitions
(the fair script or a current candidate run): the result is marked non-binding.

**The final shifts** (seeds 2001-2006, 30 modules, svf, run once): `--final-shift`, which refuses
unless every skill is locked for every training seed, the cell is binding, every learned slot
runs its lock of the cell's own training seed (sha256: evaluation/test_cell.lock_problems), the
cell's visit times are the cell lock's (sha256), the tree is clean and the result is new.
`--dry-run` checks everything and runs nothing. Never run the final shifts outside the cell
lock's launcher (scripts/final_cell_v42.sh).

Each shift runs in its own process (one torch thread): its wall time and peak memory are
recorded (`wall_s`, `max_rss_mb`). The result is run_test_cell.py's format (scheduling/timing.fit
and the reports read it), plus the cell's resolved definition (`cell`).

  MUJOCO_GL=egl uv run python scripts/run_v42_cell.py --cell fair --seeds 4 5 6 --n 30 \
      --scheduler lw --jobs 3
  MUJOCO_GL=egl uv run python scripts/run_v42_cell.py --cell v42_seed0 --seeds 4 --n 6 \
      --visit-times <timing json> --candidates
Writes results/v4/v42_cell/{dev,final}/<cell>[_lw]_n<n>_seeds<...>.json unless --out.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_test_cell import pooled  # noqa: E402

from polypanda.evaluation import v42_cell as vc  # noqa: E402

OUT = Path("results/v4/v42_cell")


def _shift(kw: dict) -> dict:
    import torch

    from polypanda.evaluation.test_cell import run_shift
    torch.set_num_threads(1)
    t = time.perf_counter()
    out = run_shift(**vc.build_kwargs(kw))
    out["wall_s"] = round(time.perf_counter() - t, 1)
    out["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return out


def git_state() -> dict:
    run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def tracked(path: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", path], capture_output=True
                          ).returncode == 0


def plan(args, p: argparse.ArgumentParser) -> tuple[vc.Cell, dict, dict, Path, list[dict]]:
    """Everything checked, nothing run: (the cell, its skills, the git state, the output, the
    shifts' run_shift arguments). Refusals go through `p.error`."""
    from polypanda.evaluation.test_cell import skill_record
    if args.final_shift and args.candidates:
        p.error("a final shift never runs non-binding stand-ins (no --candidates)")
    try:
        cell = vc.resolve(args.cell, candidates=args.candidates)
    except ValueError as exc:
        if not args.final_shift:
            p.error(str(exc))
        try:                    # (the final shifts: every reason at once)
            vc.parse_name(args.cell)
        except ValueError as bad:
            p.error(str(bad))
        p.error("REFUSED, the final shifts:\n  - " + "\n  - ".join(
            [*vc.missing_locks(), str(exc), *vc.visit_times_problems(args.cell)]))
    skills = {slot: skill_record(actor, slot) for slot, actor in cell.actors.items()}
    git = git_state()
    sched = args.scheduler
    visit = args.visit_times
    if args.final_shift:
        entry = vc.visit_times_lock(cell.name)
        if visit is not None:
            p.error("a final shift takes its visit times from the cell lock (no --visit-times)")
        visit = entry["file"] if entry else None
        problems = vc.final_problems(cell, skills, args.seeds, args.n, sched)
        if git["dirty"]:
            problems.append("a final shift runs from a clean, committed tree")
        if visit is not None and not tracked(visit):
            problems.append(f"the visit times {visit} are not committed")
        if args.force:
            problems.append("a final shift's result is never overwritten (no --force)")
        if args.max_time is not None:
            problems.append("a final shift runs to its end (no --max-time)")
        if problems:
            p.error("REFUSED, the final shifts:\n  - " + "\n  - ".join(problems))
    else:
        problems = vc.dev_seed_problems(args.seeds)
        if problems:
            p.error("; ".join(problems))
        if sched == "svf" and visit is None:
            entry = vc.visit_times_lock(cell.name)
            if entry is None:
                p.error("svf needs the cell's visit times: --visit-times <timing json> (or "
                        "--scheduler lw, to fit them)")
            visit = entry["file"]
        if sched == "lw" and visit is not None:
            p.error("--visit-times is svf's")
        if visit is not None:
            from polypanda.scheduling.timing import Timing
            try:
                Timing.read(visit)
            except (OSError, TypeError, ValueError) as exc:
                p.error(f"the visit times {visit}: {exc}")
    where = "final" if args.final_shift else "dev"
    seeds = "-".join(str(s) for s in args.seeds)
    out = args.out or OUT / where / (f"{cell.name}{'_lw' if sched == 'lw' else ''}"
                                     f"_n{args.n}_seeds{seeds}.json")
    if out.exists() and not args.force:
        p.error(f"{out} exists (--out another file{'' if args.final_shift else ', or --force'})")
    jobs = [vc.run_kwargs(cell, args.n, s, sched, visit) | (
        {"max_time": args.max_time} if args.max_time is not None else {}) for s in args.seeds]
    return cell, skills, git, out, jobs


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell", required=True,
                   help=f"a cell's name: {', '.join(vc.cell_names())}")
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="the shifts' seeds")
    p.add_argument("--n", type=int, default=vc.FINAL_MODULES, help="modules per shift")
    p.add_argument("--scheduler", choices=("svf", "lw"), default="svf",
                   help="svf (the cells'), or lw for the development shifts the visit times "
                        "are fitted from")
    p.add_argument("--visit-times", default=None,
                   help="svf's visit times (a scheduling Timing JSON) for development shifts; "
                        "default: the cell lock's")
    p.add_argument("--candidates", action="store_true",
                   help="skills not locked yet stand in by their candidates (NON-BINDING; "
                        "development and smoke shifts only)")
    p.add_argument("--final-shift", action="store_true",
                   help="the final shifts (2001-2006, 30 modules, run once): guarded")
    p.add_argument("--dry-run", action="store_true", help="check everything, run nothing")
    p.add_argument("--max-time", type=float, default=None,
                   help="stop a development shift at this simulated time (s)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--force", action="store_true", help="overwrite an existing dev result")
    args = p.parse_args(argv)
    cell, skills, git, out, jobs = plan(args, p)
    status = "BINDING" if cell.binding else "NON-BINDING: " + json.dumps(cell.non_binding)
    sched = jobs[0]["scheduler"] + (f" with {jobs[0]['visit_times']}"
                                    if jobs[0]["visit_times"] else "")
    print(f"{cell.name} ({status}): {len(jobs)} shift(s) of {args.n} modules, seeds "
          f"{args.seeds}, {sched} -> {out}")
    for slot, rec in skills.items():
        lock = (f" (lock of seed {rec['locked_seed']})" if rec.get("locked_seed") is not None
                else " (NOT a lock's checkpoint)" if "run" in rec else "")
        print(f"   {slot:9s} {rec['actor']}{lock}")
    if args.dry_run:
        print("dry run: every check passed; nothing run")
        return
    start = time.perf_counter()
    with Pool(min(args.jobs, len(jobs)), maxtasksperchild=1) as pool:
        shifts = pool.map(_shift, jobs, chunksize=1)
    wall = time.perf_counter() - start
    summary = pooled(shifts)
    visit = jobs[0]["visit_times"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "args": vars(args) | {"out": str(out)}, "git": git,
        "env": {"MUJOCO_GL": os.environ.get("MUJOCO_GL")},
        "cell": cell.as_dict(), "binding": cell.binding, "skills": skills,
        "visit_times": {"file": visit, "sha256": vc.sha16(visit)} if visit else None,
        "wall_s": round(wall, 1), "summary": summary, "shifts": shifts},
        indent=1, default=str))
    for s in shifts:
        k = s["kpis"]
        print(f"seed {s['config']['seed']}: {k['sorted']}/{k['modules']} judged in "
              f"{k['shift_s']:.0f} s ({k['modules_per_hour']} /h), not tested {k['not_tested']}"
              f" {k['not_tested_by_reason']}, escapes {k['escapes']}, false rejects "
              f"{k['false_rejects']}, failures {k['failures_by_stage']}, operator "
              f"{k['operator_interventions']} ({s['wall_s']:.0f} s wall, {s['max_rss_mb']} MB)")
    print("all:", json.dumps({k: summary[k] for k in ("sorted", "not_tested", "shift_s",
                                                      "modules_per_hour")}))
    print(f"   wrote {out} ({wall:.0f} s)")


if __name__ == "__main__":
    main()
