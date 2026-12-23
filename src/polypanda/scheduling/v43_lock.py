"""v4.3: the learned scheduler's lock (configs/scheduler_locks.yaml; its form is described
there) and the checks every binding v4.3 run makes against it: the one-shot model evaluation
(scripts/evaluate_scheduler_v43.py) and the physics final shifts (scripts/run_v43_cell.py).

- `load_entry`: the `scheduler` entry, or None (no lock yet);
- `entry_problems`: the entry's form (every field, three training seeds, sha256 prefixes, the
  held-out sets' digests the committed ones, the judged unit the binding one, `JUDGED_UNIT`:
  hybrid, no cell worse and the win pooled, decided by the user on 2026-12-19, superseding
  every_cell of 2026-12-11);
- `judged_checkpoint`: what a round is judged on and the lock names: "final", or for round 2b
  "averaged" (the mean of the late checkpoints, training/averaging.py; decided by the user on
  2026-12-22, after round 1's readings: docs/v4_3_plan.md section 13, "round 2 replaced");
- `policy_problems`: a run is the lock's run for training seed S and its judged checkpoint is the
  lock's (sha256 of the model and the normalization);
- `timing_problems`: the cells run are the lock's (`timings`: the seven evaluation cells), each
  Timing file the one the lock records (`training_timings`, the leave-one-out cells trained on
  only, are checked against the cell lock by the physics guard, evaluation/v43_cell.py);
- `baselines_problems`: the bar's file is the lock's (sha256);
- `last_round_problems`: the lock's round is the last round run, not the best (decided by the
  user on 2026-12-19, before any v4.3 data), checked by every binding consumer with the lock's
  other checks (the one-shot, the physics final shifts' scheduler check).
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from polypanda.scheduling.v43_eval import (
    DIGESTS,
    EVAL_CELLS,
    JUDGED_UNIT,
    UNITS,
    CellTiming,
    sha16,
)

ROOT = Path(__file__).resolve().parents[3]
LOCK_FILE = ROOT / "configs" / "scheduler_locks.yaml"
SEEDS = (0, 1, 2)
FIELDS = ("run", "doc", "task", "observation_schema", "seeds", "timings", "training_timings",
          "baselines", "sets", "judged_unit")
_HEX16 = re.compile(r"[0-9a-f]{16}")
# The rounds, in order. Round 2 as pre-registered (configs/cell_scheduler_ppo_r2.yaml) was voided
# on 2026-12-22 without a reading and replaced by round 2b (docs/v4_3_plan.md section 13).
ROUNDS = ("r1", "r2b", "r3")
VOID_ROUNDS = ("r2",)
AVERAGED = "averaged"
AVERAGED_ROUNDS = ("r2b",)                 # judged on the averaged policy, not the final one
UNDECIDED_ROUNDS = ("r3",)                 # needs its own dated entry (and this line) first
SAVED_STEPS = tuple(range(500_000, 5_000_001, 500_000))      # what such a round's run saves
AVERAGED_STEPS = tuple(s for s in SAVED_STEPS if s >= 2_500_000)       # and averages, 1/6 each


class NoSchedulerLock(RuntimeError):
    """configs/scheduler_locks.yaml has no scheduler entry (yet)."""


def load_entry(path: Path = LOCK_FILE) -> dict | None:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return data.get("scheduler")


def require_entry(path: Path = LOCK_FILE) -> dict:
    entry = load_entry(path)
    if entry is None:
        raise NoSchedulerLock(f"no scheduler lock in {Path(path).name}: the one-shot runs only "
                              "after the scheduler lock")
    return entry


def entry_problems(entry: dict) -> list[str]:
    out = [f"the lock has no {f!r}" for f in FIELDS if f not in entry]
    if out:
        return out
    want = judged_checkpoint(round_of(entry))
    if "{seed}" not in str(entry["run"]) or not str(entry["run"]).endswith(f"@{want}"):
        out.append(f"the lock's run {entry['run']!r} must name {{seed}} and @{want}")
    if entry["task"] != "cell_scheduler":
        out.append(f"the locked task is {entry['task']!r}: only cell_scheduler is locked")
    seeds = {int(s): v for s, v in (entry["seeds"] or {}).items()}
    if sorted(seeds) != list(SEEDS):
        out.append(f"the lock's training seeds are {sorted(seeds)}, not {list(SEEDS)}")
    for s, h in seeds.items():
        if len(h) != 2 or not all(_HEX16.fullmatch(str(x)) for x in h):
            out.append(f"seed {s}: two sha256 prefixes of 16 hex digits, not {h}")
    if sorted(entry["timings"] or {}) != sorted(EVAL_CELLS):
        out.append(f"the lock's timings {sorted(entry['timings'] or {})} are not the evaluation "
                   f"cells {sorted(EVAL_CELLS)}")
    if not isinstance(entry["training_timings"], dict):
        out.append("training_timings: the training-only cells' sha256 prefixes ({} for none)")
    else:
        extra = [c for c in entry["training_timings"] if not str(c).startswith("loo_")]
        if extra:
            out.append(f"training_timings: only the leave-one-out cells, not {extra}")
    for c, h in {**(entry["timings"] or {}),
                 **(entry["training_timings"] if isinstance(entry["training_timings"], dict)
                    else {})}.items():
        if not _HEX16.fullmatch(str(h)):
            out.append(f"timing {c}: a sha256 prefix of 16 hex digits, not {h!r}")
    b = entry["baselines"] or {}
    if not b.get("file") or not _HEX16.fullmatch(str(b.get("sha256", ""))):
        out.append(f"the lock's baselines need a file and a sha256 prefix, not {b}")
    for name, d in (entry["sets"] or {}).items():
        if DIGESTS.get(name) != d:
            out.append(f"the lock's {name} digest {d!r} is not the committed {DIGESTS.get(name)}")
    for name in ("final", "stretch"):
        if name not in (entry["sets"] or {}):
            out.append(f"the lock records no {name} digest")
    if entry["judged_unit"] not in UNITS:
        out.append(f"judged_unit {entry['judged_unit']!r}: one of {UNITS}")
    elif entry["judged_unit"] != JUDGED_UNIT:
        out.append(f"judged_unit {entry['judged_unit']!r}: the binding unit is {JUDGED_UNIT!r} "
                   "(decided by the user on 2026-12-19, superseding every_cell of 2026-12-11; "
                   "docs/v4_3_targets.md section 5.3)")
    return out


def run_of(entry: dict, seed: int) -> tuple[str, str]:
    path, _, which = str(entry["run"]).format(seed=seed).partition("@")
    return path, which or "final"


_LOCK_RUN = re.compile(r"cell_scheduler_(r\d+[a-z]?)_seed\{seed\}")
_ROUND_RUN = re.compile(r"cell_scheduler_(?:raw_)?(r\d+[a-z]?)_seed\d+")


def judged_checkpoint(rnd: str | None) -> str:
    """The checkpoint round `rnd` is judged on ("final" for a run of no round)."""
    return AVERAGED if rnd in AVERAGED_ROUNDS else "final"


def judged_checkpoint_of(run_dir: str | Path) -> str:
    """The same, for a run directory: its round's (the raw ablation's: the round it ablates)."""
    m = _ROUND_RUN.fullmatch(Path(run_dir).name)
    return judged_checkpoint(m.group(1) if m else None)


def _order(rnd: str) -> tuple[int, str]:
    m = re.fullmatch(r"r(\d+)([a-z]?)", rnd)
    return int(m.group(1)), m.group(2)


def round_of(entry: dict) -> str | None:
    """The training round the lock's `run` names (runs/cell_scheduler_r<R>_seed{seed}), or
    None."""
    m = _LOCK_RUN.fullmatch(Path(str(entry.get("run", "")).partition("@")[0]).name)
    return m.group(1) if m else None


def rounds_run(runs_dir: Path) -> list[str]:
    """The scheduler's training rounds with a run directory in `runs_dir` (never the raw
    ablation's, cell_scheduler_raw_r<R>, nor a voided round's), in order."""
    found = {m.group(1) for p in Path(runs_dir).glob("cell_scheduler_r[0-9]*_seed*")
             if p.is_dir() and (m := _ROUND_RUN.fullmatch(p.name))}
    return sorted(found - set(VOID_ROUNDS), key=_order)


def last_round_problems(entry: dict, root: Path = ROOT) -> list[str]:
    """The lock takes the LAST round run, not the best (decided by the user on 2026-12-19,
    before any v4.3 data; plan 4.5): why the round the lock's `run` names is not the last
    round with a run directory beside it (empty: it is)."""
    rnd = round_of(entry)
    if rnd is None:
        return [f"the lock's run {entry.get('run')!r} names no training round "
                "(runs/cell_scheduler_r<R>_seed{seed}@final): the lock takes the last round run"]
    if rnd in VOID_ROUNDS:
        return [f"the lock names round {rnd}, which was voided without a reading (2026-12-22, "
                "docs/v4_3_plan.md section 13)"]
    runs = (root / str(entry["run"]).partition("@")[0]).parent
    ran = rounds_run(runs)
    if rnd not in ran:
        return [f"the lock names round {rnd}, which was never run (no cell_scheduler_{rnd}_seed<S> "
                f"in {runs})"]
    later = [r for r in ran if _order(r) > _order(rnd)]
    if later:
        return [f"the lock names round {rnd}, but {later} ran after it ({runs}): the lock takes "
                "the last round run, not the best (decided by the user on 2026-12-19)"]
    return []


def policy_problems(entry: dict, seed: int | None, run_dir: str | Path,
                    root: Path = ROOT) -> list[str]:
    """Why `run_dir` is not the lock's scheduler of training seed `seed` (empty: it is)."""
    if seed is None:
        return ["a policy needs its training seed (its lock's)"]
    seeds = {int(s): [str(x) for x in v] for s, v in entry["seeds"].items()}
    if seed not in seeds:
        return [f"the scheduler lock has no seed {seed}"]
    path, which = run_of(entry, seed)
    run = Path(run_dir)
    out = []
    judged = judged_checkpoint(round_of(entry))
    if which != judged:
        out.append(f"the lock names checkpoint {which!r}; its round is judged on the {judged}")
    if run.resolve() != (root / path).resolve():
        out.append(f"{run} is not the lock's run {path}")
    try:
        meta = yaml.safe_load((run / "metadata.yaml").read_text())
        sha = [sha16(run / meta["checkpoints"][judged]),
               sha16(run / meta["normalization"][judged])]
    except (OSError, KeyError, TypeError) as exc:
        return out + [f"{run}: cannot read its {judged} checkpoint ({exc})"]
    if sha != seeds[seed]:
        out.append(f"{run}'s {judged} checkpoint {sha} is not the lock's {seeds[seed]}")
    if judged == AVERAGED:
        from polypanda.training import averaging
        out += averaging.problems(run)
    if meta.get("skill") != entry["task"]:
        out.append(f"{run} is a {meta.get('skill')!r} run, the lock's task {entry['task']!r}")
    if meta.get("observation_schema") != entry["observation_schema"]:
        out.append(f"{run}'s observation {meta.get('observation_schema')!r} is not the lock's "
                   f"{entry['observation_schema']!r}")
    return out


def timing_problems(entry: dict, cells: list[CellTiming]) -> list[str]:
    want = {str(k): str(v) for k, v in entry["timings"].items()}
    got = {c.name: c.sha256 for c in cells}
    out = []
    if sorted(want) != sorted(got):
        out.append(f"the cells {sorted(got)} are not the lock's {sorted(want)}")
    for name in sorted(set(want) & set(got)):
        if want[name] != got[name]:
            out.append(f"{name}: Timing sha256 {got[name]} is not the lock's {want[name]}")
    out += [f"{c.name}: a PLACEHOLDER Timing" for c in cells if c.placeholder]
    return out


def baselines_problems(entry: dict, root: Path = ROOT) -> list[str]:
    b = entry["baselines"]
    p = root / b["file"]
    if not p.exists():
        return [f"the lock's baselines {b['file']} are missing"]
    if sha16(p) != b["sha256"]:
        return [f"{b['file']} is not the lock's (sha256 {sha16(p)}, locked {b['sha256']})"]
    return []
