"""v4.2: fit a cell's svf visit times from its own development shifts (docs/v4_2_targets.md
section 6: "its visit times fitted from each cell's own development shifts and fixed at the
cell lock"; docs/v4_2_cell.md).

The fit is the one the svf check used (docs/v4_2_fair_baselines.md section 4: scheduling/timing
.fit, refitted from the fair cell's lw shifts): pools of the door moves and the load phase, and
medians of the unload, the trip to the camera, the sorts, the fetches and the drives, per tester.
Fitted from **lw** shifts, as the svf check's were: under svf a cell serves almost only two
testers, so its own svf shifts leave the third tester's visit unmeasured (docs/v4_2_cell.md,
question 1).

Refuses: a shift of another cell (its recorded actors and conditions against the cell's
definition, evaluation/v42_cell.config_problems), a seed outside the development shifts (4-99:
not the svf check's 1-3, never a final shift's), and a fit that leaves any tester's door, load,
unload or camera trip unmeasured (a short shift may never make some rail drive: `--fill-from`
other shifts fills only those medians, for a smoke fit, which is then non-binding).
The Timing records where it came
from (`observed.source`: the cell, the files and their sha256, the seeds, the commits, the
schedulers, any fill, and whether it is binding); only a binding fit can go into the cell lock
(evaluation/v42_cell.visit_times_problems).

  uv run python scripts/fit_cell_visit_times.py --cell fair \
      --results results/v4/v42_cell/dev/fair_lw_n30_seeds4-5-6.json \
      --out results/v4/v42_cell/visit_times/fair.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from polypanda.evaluation import v42_cell as vc
from polypanda.scheduling.timing import TESTERS, Timing, collect, fit


def check_results(paths: list[str | Path], cell: str, dev_seeds=vc.DEV_SEEDS) -> dict:
    """Problems with fitting `cell`'s times from the result files `paths`, and where they came
    from (`source`)."""
    problems: list[str] = []
    files, seeds, commits, scheds, binding, non_binding = [], [], set(), set(), True, {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        files.append({"file": str(p), "sha256": vc.sha16(p)})
        git = d.get("git")                      # (probes/fs_shift.py records the commit only)
        commits.add(git.get("commit") if isinstance(git, dict) else git)
        rec = d.get("cell")
        if rec is not None and rec.get("name") != cell:
            problems.append(f"{p}: a shift of {rec.get('name')!r}, not {cell!r}")
            continue
        b = d.get("binding")
        binding &= b is True
        if rec is not None:
            non_binding |= rec.get("non_binding") or {}
        try:
            want = vc.resolve(cell, candidates=b is not True)
        except ValueError as exc:
            problems.append(f"{p}: {exc}")
            continue
        for sh in d["shifts"]:
            c = sh["config"]
            seeds.append(c["seed"])
            scheds.add(c.get("scheduler", "lw"))
            if c["seed"] not in dev_seeds:
                problems.append(f"{p}: seed {c['seed']} is not a development shift's")
            # (the force watches not checked: they only measure, the times are the same)
            problems += [f"{p}, seed {c['seed']}: {x}"
                         for x in vc.config_problems(c, want, check_watches=False)]
    if len(set(seeds)) != len(seeds):
        problems.append(f"a shift seed is repeated: {seeds}")
    return {"problems": problems,
            "source": {"cell": cell, "files": files, "seeds": seeds,
                       "commits": sorted(c for c in commits if c), "schedulers": sorted(scheds),
                       "binding": bool(binding and not non_binding),
                       "non_binding": non_binding}}


def gaps(tm: Timing) -> list[str]:
    """What the fit left unmeasured (svf's visit time would be undefined there)."""
    out = []
    for k in TESTERS:
        for what, pool in (("door opening", tm.open[k]), ("door closing", tm.close[k]),
                           ("load phase", tm.load[k])):
            if not pool:
                out.append(f"{k}: no {what} measured")
        if tm.unload.get(k) is None:
            out.append(f"{k}: no unload measured")
        if tm.vision.get(k) is None:
            out.append(f"{k}: no trip to the camera measured")
    return out


def fit_cell(paths: list[str | Path], cell: str, dev_seeds=vc.DEV_SEEDS,
             fill_from: list[str | Path] = ()) -> Timing:
    """`cell`'s Timing from its development shifts `paths` (ValueError: why not).
    `fill_from`: other shifts whose medians fill only what `paths` never logged (timing.fit's
    `other`: e.g. a rail drive a short shift never made). A filled fit is not binding: the cell
    lock takes a fit from the cell's own shifts only."""
    chk = check_results(paths, cell, dev_seeds)
    if chk["problems"]:
        raise ValueError("\n".join(chk["problems"]))
    for f in fill_from:
        if any(s in vc.FINAL_SEEDS or s in vc.V41_FINAL_SEEDS
               for s in (sh["config"]["seed"] for sh in json.loads(Path(f).read_text())["shifts"])):
            raise ValueError(f"{f}: a final shift's")
    try:
        other = collect([str(f) for f in fill_from]) if fill_from else None
        tm = fit([str(p) for p in paths], cell, other)
    except (KeyError, ValueError) as exc:          # (a place or a time never measured)
        raise ValueError(f"the shifts leave a visit unmeasured: {exc!r} (a longer shift, or "
                         "--fill-from for a smoke fit)") from exc
    missing = gaps(tm)
    if missing:
        raise ValueError("the shifts leave visits unmeasured: " + "; ".join(missing))
    src = chk["source"]
    if fill_from:
        src["filled_from"] = [{"file": str(f), "sha256": vc.sha16(f)} for f in fill_from]
        src["binding"] = False
    tm.observed["source"] = src
    return tm


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell", required=True, help=f"one of {', '.join(vc.cell_names())}")
    p.add_argument("--results", nargs="+", required=True,
                   help="the cell's development shifts (scripts/run_v42_cell.py results)")
    p.add_argument("--fill-from", nargs="+", default=[],
                   help="SMOKE ONLY: other shifts whose medians fill what the cell's own never "
                        "logged (the fit is then non-binding)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.out.exists() and not a.force:
        p.error(f"{a.out} exists (--force to refit)")
    try:
        tm = fit_cell(a.results, a.cell, fill_from=a.fill_from)
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tm.save(a.out)
    src = tm.observed["source"]
    print(f"{a.cell}: fitted from {len(src['seeds'])} shift(s) {src['seeds']} "
          f"({', '.join(src['schedulers'])}; {'binding' if src['binding'] else 'NON-BINDING'}): "
          f"{tm.observed['modules_per_hour']} judged/h observed")
    for k in TESTERS:
        print(f"   {k}: open {tm.mean_open(k):.1f} s, close {tm.mean_close(k):.1f} s, load "
              f"{tm.mean_load(k):.1f} s, unload {tm.unload[k]} s, to the camera {tm.vision[k]} s")
    if tm.estimated:
        print("   estimated:", "; ".join(tm.estimated))
    print(f"   wrote {a.out} (sha256 {vc.sha16(a.out)})")


if __name__ == "__main__":
    main()
