"""v4.3: the cells' Timing files, read by path (docs/v4_3_plan.md sections 4.5 and 5.1).

The scheduler trains and is judged on the cell model fitted to each v4.2 cell: each cell's svf
visit times, fitted from its development shifts and fixed at the **v4.2 cell lock**
(configs/v42_cells.yaml `cell_lock.visit_times`: per cell name, the file and its sha256 prefix;
scripts/fit_cell_visit_times.py fits them). Those files do not exist yet: everything that needs
them takes a path, or a cell name the cell lock resolves to a path, and refuses to run without
them.

- `cell_lock_files(names)`: each named cell's file from the cell lock, checked as the v4.2 final
  shifts check it (evaluation/v42_cell.visit_times_problems: the entry, the file, its sha256,
  fitted for that cell from binding shifts). `CellLockMissing` says what is missing.
- `read_timing(path)`: a Timing file. **PLACEHOLDER** files (a name or an `observed` field that
  says so) exist only as test fixtures (tests/data/); they are refused unless
  `allow_placeholder` is set, which only tests do. A drive between two testers the fit lacks
  is filled and recorded in the Timing's `estimated`, with the rule that supplied it
  (`cell.complete_tester_drives`: the reverse drive, a rail estimate, or the physics
  controller's fallback).
- `load_timings(cells, files)`: both, as (name, Timing) pairs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from polypanda.scheduling.cell import complete_tester_drives
from polypanda.scheduling.timing import Timing

ROOT = Path(__file__).resolve().parents[3]
PLACEHOLDER = "PLACEHOLDER"


class CellLockMissing(RuntimeError):
    """The v4.2 cell lock's Timing files are not there (yet)."""


def is_placeholder(tm: Timing) -> bool:
    return PLACEHOLDER in tm.name or bool((tm.observed or {}).get(PLACEHOLDER.lower()))


def read_timing(path: str | Path, allow_placeholder: bool = False) -> Timing:
    """The Timing file `path`, with every drive between two testers its fit lacks filled and
    recorded in its `estimated` (cell.complete_tester_drives: which rule supplied each)."""
    tm = Timing.read(path)
    if is_placeholder(tm) and not allow_placeholder:
        raise ValueError(f"{path}: a PLACEHOLDER timing (a test fixture), not a cell's fit")
    complete_tester_drives(tm)
    return tm


def cell_lock_files(names: Sequence[str] | None = None, defs: dict | None = None,
                    root: Path = ROOT) -> dict[str, Path]:
    """Each named cell's visit-times file as the v4.2 cell lock fixed it (None: every cell the
    cell lock lists). CellLockMissing, with every problem, if any is not there or not right."""
    from polypanda.evaluation import v42_cell  # (the physics cell's code: only here)
    defs = defs or v42_cell.DEFINITIONS
    entries = (defs.get("cell_lock") or {}).get("visit_times") or {}
    names = list(entries) if names is None else list(names)
    if not names:
        raise CellLockMissing("the v4.2 cell lock lists no visit times yet "
                              "(configs/v42_cells.yaml cell_lock.visit_times)")
    problems = [p for n in names for p in v42_cell.visit_times_problems(n, defs, root)]
    if problems:
        raise CellLockMissing("; ".join(problems))
    return {n: root / entries[n]["file"] for n in names}


def load_timings(cells: Sequence[str] = (), files: Sequence[str | Path] = (),
                 allow_placeholder: bool = False, defs: dict | None = None,
                 root: Path = ROOT) -> list[tuple[str, Timing]]:
    """The cells' Timings: `cells` by name through the cell lock, then `files` by path
    (relative to the repository). At least one."""
    out: list[tuple[str, Timing]] = []
    if cells:
        for name, path in cell_lock_files(cells, defs, root).items():
            out.append((name, read_timing(path)))
    for f in files:
        p = Path(f)
        p = p if p.is_absolute() else root / p
        tm = read_timing(p, allow_placeholder)
        out.append((tm.name, tm))
    if not out:
        raise ValueError("no Timing: name the cells (the cell lock) or give the files")
    return out
