"""v4.3 phase 4: the model's HELD-OUT sets, run once after the scheduler lock
(docs/v4_3_plan.md sections 7.2 and 11; docs/v4_3_tooling.md).

Two kinds of run, each once per set, each its own output; scripts/scheduler_v43_report.py pairs
them:
- `--rules`: every rule, svf without one tester, and (final set only) the 8- and 32-future
  look-aheads and the offline best on their subsets (configs/v43_baselines.yaml: the first N of
  each length, the plan's 100 by default; judged scenarios), on every cell of the lock;
- `--policy-seed S`: the locked scheduler of training seed S (its judged checkpoint,
  deterministic), on every cell of the lock.

The final set (2,000 shifts of 30 and of 40 modules) runs S-45 and S-v43 at 5 % (judged) and
S-v43 at 2 % and 10 % (reported); the stretch set (200 shifts of 120 modules, some with a tester
blocked part way) runs S-45, S-v43 and the sensitivity settings (tests CV 15 %, testers ±25 %),
reported with no bar. Each cell's Timing unchanged.

**Refuses** (every reason at once): the dev set (scripts/evaluate_scheduler_dev.py is the
rounds'); without `--one-shot`; without a scheduler lock (configs/scheduler_locks.yaml) or with
a malformed one; a lock whose round is not the last round run (2026-12-19: the last, not the
best); a set whose file digest is not the committed one or the lock's; cells or
Timing files not the lock's (sha256, through the v4.2 cell lock), or PLACEHOLDER; the lock's
baselines (the bar) missing, changed (sha256) or not the dev set's complete binding run; a
policy that is not the lock's run for its seed, or whose final checkpoint's model or
normalization sha256 is not the lock's; a dirty tree; an existing output (run once: never
overwritten). Only after every check passes does it ask for the held-out seeds
(`held_out=True`).

  uv run python scripts/evaluate_scheduler_v43.py --set final --one-shot --rules \
      --out results/v4/v43_final/rules_final.json --jobs 4
  uv run python scripts/evaluate_scheduler_v43.py --set final --one-shot --policy-seed 0 \
      --out results/v4/v43_final/seed0_final.json --jobs 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling import v43_lock as lk

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = ("final", "stretch")


def lock_baselines_problems(entry: dict, cells: list[ev.CellTiming], root: Path) -> list[str]:
    """The lock's baselines file: its sha256, and a complete binding dev run on these cells."""
    out = lk.baselines_problems(entry, root)
    if out:
        return out
    b = json.loads((root / entry["baselines"]["file"]).read_text())
    if b.get("smoke") or b.get("set") != "dev" or b.get("set_digest") != ev.DIGESTS["dev"]:
        out.append("the lock's baselines are not a binding development-set run")
    if not b.get("complete") or not b.get("bar"):
        out.append("the lock's baselines have no bar")
    got = {c: v.get("sha256") for c, v in (b.get("cells") or {}).items()}
    want = {c.name: c.sha256 for c in cells}
    if got != want:
        out.append(f"the lock's baselines ran cells {got}, the lock's are {want}")
    return out


def problems(a, entry: dict | None, root: Path = ROOT) -> tuple[list[str], dict]:
    """Every reason the run may not go ahead (empty: it may), and what was resolved."""
    if a.set not in HELD_OUT:
        return [f"the {a.set} set is not a one-shot set: the development set is "
                "scripts/evaluate_scheduler_dev.py's"], {}
    out = []
    if not a.one_shot:
        out.append(f"the {a.set} set is held out: it runs once, after the scheduler lock "
                   "(--one-shot)")
    if entry is None:
        return out + [f"no scheduler lock in {lk.LOCK_FILE.name}: the one-shot runs only after "
                      "the scheduler lock"], {}
    bad = lk.entry_problems(entry)
    if bad:
        return out + bad, {}
    out += lk.last_round_problems(entry, root)        # the last round run (2026-12-19)
    got: dict = {}
    try:
        got["data"] = ev.load_set(a.set)
        if got["data"]["digest"] != entry["sets"][a.set]:
            out.append(f"the {a.set} set's digest {got['data']['digest']} is not the lock's "
                       f"{entry['sets'][a.set]}")
    except (ValueError, OSError) as exc:
        out.append(f"the {a.set} set: {exc}")
    try:
        got["cells"] = ev.resolve_cells(list(entry["timings"]), [], smoke=False, root=root)
        out += lk.timing_problems(entry, got["cells"])
        out += lock_baselines_problems(entry, got["cells"], root)
    except (ValueError, RuntimeError, OSError) as exc:
        out.append(f"the cells' Timing files: {exc}")
    if a.policy_seed is not None:
        path, which = lk.run_of(entry, a.policy_seed)
        got["run"], got["which"] = a.policy or str(root / path), which
        out += lk.policy_problems(entry, a.policy_seed, got["run"], root)
    out += [f"not a clean tree: {x}" for x in ev.tree_problems(root)]
    if Path(a.out).exists():
        out.append(f"{a.out} exists: a one-shot result is never overwritten")
    return out, got


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--set", required=True, help="final or stretch (dev is refused)")
    p.add_argument("--one-shot", action="store_true", help="the held-out set, once, after the "
                                                           "scheduler lock")
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--rules", action="store_true", help="the rules and the searches")
    who.add_argument("--policy-seed", type=int, help="the locked scheduler of this seed")
    p.add_argument("--policy", default=None,
                   help="the run directory (default: the lock's run for --policy-seed)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true", help="every check, nothing run")
    a = p.parse_args(argv)
    entry = lk.load_entry()
    bad, got = problems(a, entry)
    if bad:
        p.error("REFUSED, the one-shot:\n  - " + "\n  - ".join(bad))
    data, cells = got["data"], got["cells"]
    stretch = a.set == "stretch"
    variants = list(ev.STRETCH_VARIANTS if stretch else ev.VARIANTS)
    shifts = data["shifts"]
    if a.rules:
        players = list(ev.RULE_NAMES) + ([] if stretch else list(ev.SEARCHES))
        what = "the rules" + ("" if stretch else " and the searches")
        record = None
    else:
        spec = f"run:{got['run']}@{got['which']}"
        players = ["policy:" + spec]
        what = f"the locked scheduler of seed {a.policy_seed} ({spec})"
        record = ev.policy_record(spec)
    look = ev.search_index(shifts, ev.search_subsets())      # configs/v43_baselines.yaml
    print(f"ONE-SHOT {data['name']} (digest {data['digest']}): {what}, {len(cells)} cells, "
          f"{variants}, {len(shifts)} shifts -> {a.out}")
    if a.dry_run:
        print("dry run: every check passed; nothing run")
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)    # (before the hours of play)
    t0 = time.time()
    res = ev.run(players, cells, variants, shifts, held_out=True, stretch=stretch, jobs=a.jobs,
                 search_index=look, search_variants=list(ev.JUDGED))
    ev.attach_lengths(res, shifts)
    if not a.rules:
        res = {v: {c: res[v][c][players[0]] for c in res[v]} for v in res}
    b = json.loads((ROOT / entry["baselines"]["file"]).read_text())
    ev.dump(a.out, {
        "what": f"ONE-SHOT: {what} on {data['name']}", "tool": "scripts/evaluate_scheduler_v43.py",
        "one_shot": True, "kind": "rules" if a.rules else "policy",
        "policy_seed": a.policy_seed, "policy": record, "set": a.set,
        "set_digest": data["digest"], "variants": variants, "judged": list(ev.JUDGED),
        "stretch": stretch, "search": {"index": look, "variants": list(ev.JUDGED)},
        "cells": {c.name: c.as_dict() for c in cells}, "lock": entry, "bar": b["bar"],
        "git": ev.git_state(), "wall_s": round(time.time() - t0, 1), "results": res})
    print(f"wrote {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
