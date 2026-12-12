"""v4.3 phase 1: the fair baselines on the model's DEVELOPMENT set, and the bar (docs/v4_3_plan.md
section 6 and decision 4; docs/v4_3_tooling.md).

Every rule (lw, ect, srt, svf, cyc, rnd, each with the `imm` and `bat` retest policies), svf
without one tester (A, B or C; both loads), the 8- and 32-future look-aheads and the offline
best (each on its subset of configs/v43_baselines.yaml: the first N shifts of each length; look8
and offline the plan's 100, look32 25, decided by the user on 2026-12-11; judged scenarios only by
default) on every cell of the v4.2 cell lock, under every scenario variant (S-45; S-v43 at 5 %
false fails, judged; 2 % and 10 %, reported), each set shift on the cell's own Timing unchanged.
Writes per-shift results (for pairing), their digests, the set's digest, the Timing files'
sha256, and **the bar**: per variant and cell, the best of svf, lw, srt, ect and svf without one
tester (`imm`) by mean judged modules per hour (decision 4).

**Inputs:** the cells' Timing files through the v4.2 cell lock (configs/v42_cells.yaml
`cell_lock.visit_times`, each file's sha256 and source checked), by name (`--cells`; default the
seven planned evaluation cells: fair, v42_seed0-2, v41style_seed0-2; the leave-one-out cells
are for training only, 2026-12-10).

**Refuses:** the final and stretch sets (held out); PLACEHOLDER timing, Timing files by path,
and `--limit` unless `--smoke`; a dirty tree unless `--smoke`; an existing output unless
`--force`; a smoke run to the binding output path.

  uv run python scripts/v43_baselines.py --dry-run
  uv run python scripts/v43_baselines.py --jobs 4          # -> results/v4/v43_baselines/dev.json
  uv run python scripts/v43_baselines.py --smoke \
      --timing-files tests/data/placeholder_timing_a.json --limit 5 \
      --players svf-imm lw-imm --out /tmp/smoke.json      # PLACEHOLDER: not a baseline
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

from polypanda.scheduling import v43_eval as ev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v4" / "v43_baselines" / "dev.json"
TRAIN_ENV = ROOT / "configs" / "cell_scheduler_v1.yaml"
# rough CPU seconds per shift (40 modules), from the headroom check's and the prototype's logs
COST_S = {"rule": 0.01, "look8": 1.5, "look32": 6.0, "offline": 4.0}


def default_cells() -> list[str]:
    """The planned evaluation cells: the training config's cells less the leave-one-out cells,
    which are for training only (2026-12-10, five build choices, 3)."""
    cells = [c for c in yaml.safe_load(TRAIN_ENV.read_text())["timing_cells"]
             if not c.startswith("loo_")]
    if tuple(cells) != ev.EVAL_CELLS:
        raise SystemExit(f"the training config's evaluation cells {cells} are not "
                         f"{list(ev.EVAL_CELLS)}")
    return cells


def plan(a, p: argparse.ArgumentParser) -> dict:
    """Every check, nothing run. Refusals through p.error."""
    if a.set != "dev":
        p.error(f"the {a.set} set is held out: the baselines run on the development set only "
                "(the one-shot evaluator runs the rules on final and stretch, after the lock)")
    if not a.smoke:
        if a.limit:
            p.error("--limit is for --smoke only: the baselines run the whole development set")
        if a.timing_files:
            p.error("Timing files by path are for --smoke only: the cells come from the v4.2 "
                    "cell lock (--cells)")
        if a.out.resolve() == OUT.resolve() and OUT.exists() and not a.force:
            p.error(f"{OUT} exists (the baselines are fixed before training): --force to redo "
                    "them before any training round, never after")
        bad = ev.tree_problems()
        if bad:
            p.error("the baselines run from a clean tree:\n  " + "\n  ".join(bad))
    else:
        if a.out.resolve() == OUT.resolve():
            p.error(f"a smoke run never writes the baselines' path {OUT}: --out elsewhere")
        if a.cells:
            p.error("a smoke run takes PLACEHOLDER files (--timing-files), not cell names")
    if a.out.exists() and not a.force:
        p.error(f"{a.out} exists (--force to overwrite)")
    try:
        data = ev.load_set("dev")
        cells = ev.resolve_cells([] if a.smoke else (a.cells or default_cells()),
                                 a.timing_files, a.smoke)
    except (ValueError, RuntimeError, OSError) as exc:
        p.error(f"REFUSED: {exc}")
    if not a.smoke:
        ph = [c.name for c in cells if c.placeholder]
        if ph:
            p.error(f"PLACEHOLDER timing {ph}: only with --smoke")
    unknown = [x for x in a.players if x not in ev.RULE_NAMES and x not in ev.SEARCHES]
    if unknown:
        p.error(f"unknown players {unknown}")
    for v in [*a.variants, *a.search_variants]:
        if v not in ev.VARIANTS:
            p.error(f"unknown variant {v!r}: {list(ev.VARIANTS)}")
    shifts = data["shifts"]
    index = ev.subset(shifts, a.limit) if a.limit else list(range(len(shifts)))
    shifts = [shifts[i] for i in index]
    try:
        subsets = (dict.fromkeys(ev.SEARCHES, a.search_subset) if a.search_subset
                   else ev.search_subsets(a.search_config))
    except (ValueError, OSError) as exc:
        p.error(f"REFUSED: {exc}")
    look = ev.search_index(shifts, subsets)
    n_rules = sum(x in ev.RULE_NAMES for x in a.players)
    cost = (len(cells) * len(a.variants) * len(shifts) * n_rules * COST_S["rule"]
            + sum(len(cells) * len(a.search_variants) * len(look[s]) * COST_S[s]
                  for s in ev.SEARCHES if s in a.players))
    return {"data": data, "cells": cells, "index": index, "shifts": shifts, "look": look,
            "subsets": subsets, "cost_cpu_h": round(cost / 3600, 2)}


def summary(results: dict, bar: dict) -> dict:
    """Per variant and cell: every player's mean judged/h and its paired % against svf, and the
    bar."""
    out: dict = {}
    for v, cells in results.items():
        for c, players in cells.items():
            svf = players.get(ev.SVF)
            row = {}
            for name, s in players.items():
                r = {"judged_per_hour": s["mean"]["judged_per_hour"],
                     "skipped_per_shift": s["mean"]["skipped_retests"], "n": s["n"]}
                if svf is not None and name != ev.SVF:
                    pv, bv = ev._aligned({"per_shift": svf["per_shift"]}, s, "jph")
                    pr = ev.paired(bv, pv)
                    r["vs_svf_%"] = [pr["mean_%"], *pr["ci95_%"]]
                row[name] = r
            out.setdefault(v, {})[c] = {"bar": bar.get(v, {}).get(c), "players": row}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--set", default="dev", help="dev (final and stretch are refused)")
    p.add_argument("--cells", nargs="+", default=None,
                   help="cell names, through the v4.2 cell lock (default: the training "
                        "config's timing_cells)")
    p.add_argument("--timing-files", nargs="+", default=[],
                   help="--smoke only: PLACEHOLDER Timing files by path")
    p.add_argument("--smoke", action="store_true",
                   help="a smoke run on PLACEHOLDER fixtures: NOT a baseline")
    p.add_argument("--limit", type=int, default=0, help="--smoke only: shifts per length")
    p.add_argument("--players", nargs="+", default=[*ev.RULE_NAMES, *ev.SEARCHES])
    p.add_argument("--variants", nargs="+", default=list(ev.VARIANTS))
    p.add_argument("--search-variants", nargs="+", default=list(ev.JUDGED),
                   help="the variants the look-aheads and the offline best run under")
    p.add_argument("--search-subset", type=int, default=0,
                   help="every search's shifts per length (default: --search-config's, per "
                        "search)")
    p.add_argument("--search-config", type=Path, default=ev.SEARCH_CONFIG,
                   help="each search's shifts per length (search_subset)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    pl = plan(a, p)
    cells = pl["cells"]
    tag = "SMOKE on PLACEHOLDER timing (not a baseline)" if a.smoke else "BINDING (dev set)"
    print(f"v4.3 baselines, {tag}: {len(pl['shifts'])} shifts of {pl['data']['name']} "
          f"(digest {pl['data']['digest']}), {len(cells)} cells, variants {a.variants}, "
          f"{len(a.players)} players; searches on {pl['subsets']} shifts per length under "
          f"{a.search_variants}; about {pl['cost_cpu_h']} CPU-h -> {a.out}")
    for c in cells:
        print(f"   {c.name}: {c.path} sha256 {c.sha256}{' PLACEHOLDER' if c.placeholder else ''}")
    if a.dry_run:
        print("dry run: every check passed; nothing run")
        return
    t0 = time.time()

    def progress(v, c, pname, s):
        print(f"{v:9s} {c:16s} {pname:12s} {s['mean']['judged_per_hour']:8.3f} /h "
              f"({s['n']} shifts, {time.time() - t0:.0f} s)", flush=True)

    results = ev.run(a.players, cells, a.variants, pl["shifts"], held_out=False,
                     jobs=a.jobs, search_index=pl["look"], search_variants=a.search_variants,
                     progress=progress)
    ev.attach_lengths(results, pl["shifts"])
    complete = all(x in a.players for x in ev.BAR_CANDIDATES)
    bar = ev.choose_bar(results) if complete else {}
    out = {
        "what": "v4.3 fair baselines on the model's development set (docs/v4_3_plan.md 6)"
                + (" -- SMOKE on PLACEHOLDER timing fixtures: NOT a baseline" if a.smoke else ""),
        "tool": "scripts/v43_baselines.py", "smoke": a.smoke, "set": "dev",
        "set_name": pl["data"]["name"], "set_digest": pl["data"]["digest"],
        "set_index": "all" if not a.limit else pl["index"],
        "n_shifts": len(pl["shifts"]),
        "cells": {c.name: c.as_dict() for c in cells},
        "variants": a.variants, "judged": list(ev.JUDGED), "players": a.players,
        "search": {"players": [s for s in ev.SEARCHES if s in a.players],
                   "variants": a.search_variants, "per_length": pl["subsets"],
                   "index": pl["look"]},
        "bar_candidates": list(ev.BAR_CANDIDATES), "complete": complete, "bar": bar,
        "git": ev.git_state(), "args": {k: str(v) for k, v in vars(a).items()},
        "wall_s": round(time.time() - t0, 1),
        "summary": summary(results, bar), "results": results}
    ev.dump(a.out, out)
    print(f"bar: {bar}")
    print(f"wrote {a.out} ({out['wall_s']} s)")


if __name__ == "__main__":
    sys.exit(main())
