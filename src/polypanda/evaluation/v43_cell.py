"""v4.3 phase 4: the physics cells and the guard of their final shifts (docs/v4_3_plan.md
sections 5.2 and 11, decisions 10 and 11; docs/v4_3_tooling.md).

Seven cells, each a v4.2 cell definition (configs/v42_cells.yaml, evaluation/v42_cell.py) run
with every v4.2 condition:
- `fair`: the fully scripted fair cell, svf with its own visit times (C1, C2);
- `v42_seedS`: the v4.2 cell of training seed S, svf with its own visit times (C6's baseline);
- `allrl_seedS`: the same v4.2 cell, its learned skills the same locks, but the **learned
  scheduler** of training seed S (`scheduler="policy"`, the scheduler lock's run, its believed
  visit times the v4.2 cell's own Timing from the cell lock): the all-RL cell.

**The final shifts** (seeds 3001-3006, 30 modules, run once, after the scheduler lock and the
v4.2 cell lock): `final_problems` refuses unless every v4.2 guard of the cell passes
(evaluation/v42_cell.final_problems, unchanged: every skill a cell learns locked for every
training seed, the cell binding, each learned slot its lock of the cell's training seed by
sha256, the cell's visit times the cell lock's), the seeds are 3001-3006 together, 30 modules,
the scheduler the cell's (svf; "policy" for the all-RL cell), and, for the all-RL cell, the
scheduler is the scheduler lock's run of the cell's seed with its final checkpoint's sha256, and
the lock's Timing files are the cell lock's now (`scheduler_problems`).

**Development shifts** (seeds 100-119; the plan's 2 per seed, 100-101, for wiring and the gap
check): never v4.1's 1001-1006, v4.2's 2001-2006 or v4.2's development seeds 1-99, nor v4.3's
own final shifts.
"""

from __future__ import annotations

import re
from pathlib import Path

from polypanda.evaluation import v42_cell as vc

ROOT = Path(__file__).resolve().parents[3]
FINAL_SEEDS = (3001, 3002, 3003, 3004, 3005, 3006)      # decision 11: fresh, run once
FINAL_MODULES = 30
DEV_SEEDS = range(100, 120)                              # decision 11: v4.3's development range
GAP_DEV_SEEDS = (100, 101)                               # 2 per training seed (phase 4)
# the full-process video (plan section 9, decision 12): training seed 0, declared 2026-12-10, and
# its development shift seed 100, declared by the user on 2026-12-19 before any v4.3 data (the
# first gap-check shift, already in the development phase; the video's launcher, when merged,
# takes its binding seed from here)
VIDEO_TRAINING_SEED = 0
VIDEO_DEV_SEED = 100
KINDS = ("fair", "v42", "allrl")


def cell_names(seeds=(0, 1, 2)) -> list[str]:
    """The seven cells of the final shifts (decision 11)."""
    return (["fair"] + [f"v42_seed{s}" for s in seeds] + [f"allrl_seed{s}" for s in seeds])


def parse(name: str) -> tuple[str, str, int | None]:
    """A v4.3 cell's name as (kind, the v4.2 cell it runs, training seed or None)."""
    if name == "fair":
        return "fair", "fair", None
    m = re.fullmatch(r"(v42|allrl)_seed(\d+)", name)
    if not m:
        raise ValueError(f"unknown v4.3 cell {name!r}: fair, v42_seed<S>, allrl_seed<S>")
    return m.group(1), f"v42_seed{m.group(2)}", int(m.group(2))


def scheduler_of(name: str) -> str:
    return "policy" if parse(name)[0] == "allrl" else "svf"


def dev_seed_problems(seeds) -> list[str]:
    out = []
    for s in seeds:
        if s in FINAL_SEEDS:
            out.append(f"seed {s} is a v4.3 final shift's: only with --final-shift")
        elif s in vc.FINAL_SEEDS:
            out.append(f"seed {s} is v4.2's final shift (2001-2006): never in v4.3")
        elif s in vc.V41_FINAL_SEEDS:
            out.append(f"seed {s} is v4.1's final shift (1001-1006): never")
        elif s < 100:
            out.append(f"seed {s} is v4.2's (development 1-99): v4.3's are 100-119")
        elif s not in DEV_SEEDS:
            out.append(f"seed {s} is not a v4.3 development shift's (100-119)")
    return out


def scheduler_problems(entry: dict | None, seed: int, run_dir: str | Path,
                       root: Path = ROOT, defs: dict | None = None) -> list[str]:
    """The all-RL cell's scheduler: the lock exists and is well formed, `run_dir` is its run for
    `seed` (sha256 of the final checkpoint), and the lock's Timing files are the v4.2 cell
    lock's now (sha256)."""
    from polypanda.scheduling import v43_lock as lk
    if entry is None:
        return ["no scheduler lock (configs/scheduler_locks.yaml): the all-RL cell's final "
                "shifts run only after it"]
    out = lk.entry_problems(entry)
    if out:
        return out
    out += lk.last_round_problems(entry, root)        # the last round run (2026-12-19)
    out += lk.policy_problems(entry, seed, run_dir, root)
    defs = defs or vc.DEFINITIONS
    for cell, sha in sorted({**entry["timings"], **entry["training_timings"]}.items()):
        lock = vc.visit_times_lock(cell, defs)
        if lock is None:
            out.append(f"{cell}: the scheduler lock's Timing is not in the v4.2 cell lock")
        elif lock["sha256"] != sha:
            out.append(f"{cell}: the scheduler lock's Timing {sha} is not the cell lock's "
                       f"{lock['sha256']}")
    if f"v42_seed{seed}" not in entry["timings"]:
        out.append(f"the scheduler lock has no Timing for v42_seed{seed}")
    return out


def final_problems(name: str, cell: vc.Cell, skills: dict[str, dict], seeds, n: int,
                   scheduler: str, sched: list[str], defs: dict | None = None,
                   locks: dict | None = None, root: Path = ROOT) -> list[str]:
    """Why v4.3 cell `name` (its v4.2 cell resolved as `cell`, its slots' `skills`) may not run
    final shifts `seeds` of `n` modules with `scheduler`; `sched`: scheduler_problems' (the
    all-RL cell's; empty otherwise). Empty: it may. Every v4.2 guard is
    v42_cell.final_problems', run on its own final seeds and svf so that only the v4.3
    differences are checked here."""
    out = vc.final_problems(cell, skills, vc.FINAL_SEEDS, vc.FINAL_MODULES, "svf", defs, locks,
                            root)
    if sorted(seeds) != list(FINAL_SEEDS):
        out.append(f"the v4.3 final shifts are seeds {list(FINAL_SEEDS)}, together (not "
                   f"{list(seeds)})")
    if n != FINAL_MODULES:
        out.append(f"the v4.3 final shifts have {FINAL_MODULES} modules (not {n})")
    want = scheduler_of(name)
    if scheduler != want:
        out.append(f"{name} runs {want} (not {scheduler})")
    if want == "policy":
        out += sched
    elif sched:
        out.append(f"{name} runs svf: no scheduler policy")
    return out
