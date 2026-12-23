"""v4.3 phase 3: a trained scheduler on the model's DEVELOPMENT set, paired with the fair
baselines on the same shifts (docs/v4_3_plan.md section 7.2; docs/v4_3_tooling.md).

The policy (deterministic; its run's final, best or a checkpoint, loaded with its observation
normalization by control/cell_scheduler.load_policy) plays every shift of the development set
on every cell of the baselines' run, under every variant, on the cell's Timing unchanged, the
same shifts the baselines played (scripts/v43_baselines.py's output, `--baselines`). Paired
shift by shift with the bar of each cell (decision 4, from that output), it reports per variant
what section 7.2 judges per seed: S1 (non-inferiority at -0.5 %, exact sign test), S2 (win at
+0.5 %), S3 (skipped retests) and the verdict, pooled over cells and lengths and per cell (both
always; which is binding is v4_3_targets.md's), per length, and S4 (against svf, lw, the best
rule on these shifts, the look-aheads and the offline best on their subset; the share of choices
svf would make, with its Wilson interval; invalid choices; decisions per shift). **A development
reading, not a result**: the binding judgement is the one-shot's on the final set.

**Checks:** the baselines are the development set's (its digest, the committed one) and
complete (the bar chosen); the cells' Timing files are the ones the baselines ran (sha256: by
name through the v4.2 cell lock, or for `--smoke` the PLACEHOLDER files the smoke baselines
named); the baselines reproduce: svf and the bar are re-played on the first `--spot` shifts of
every cell and variant and must give the same judged/h exactly.

**Refuses:** any set but dev (there is no set argument; the baselines' shifts are checked
against the held-out seeds); a smoke baseline without `--smoke` and the reverse; an existing
output unless `--force`.

  uv run python scripts/evaluate_scheduler_dev.py runs/cell_scheduler_r1_seed0 \
      --baselines results/v4/v43_baselines/dev.json --out <json> --jobs 2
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
BASELINES = ROOT / "results" / "v4" / "v43_baselines" / "dev.json"


def baselines_problems(b: dict, smoke: bool) -> list[str]:
    out = []
    if b.get("set") != "dev" or b.get("set_digest") != ev.DIGESTS["dev"]:
        out.append(f"the baselines are not the development set's (set {b.get('set')!r}, digest "
                   f"{b.get('set_digest')!r}, dev's {ev.DIGESTS['dev']})")
    if bool(b.get("smoke")) != smoke:
        out.append("a smoke baseline (PLACEHOLDER timing) goes only with --smoke, and the "
                   "reverse" if not smoke else "--smoke needs a smoke baseline")
    if not b.get("complete") or not b.get("bar"):
        out.append("the baselines did not run every bar candidate: no bar")
    for p in (ev.SVF, ev.LW):
        if p not in b.get("players", []):
            out.append(f"the baselines did not run {p}")
    return out


def cells_of(b: dict, smoke: bool) -> list[ev.CellTiming]:
    """The baselines' cells, re-resolved now (the cell lock, or the smoke files), each Timing's
    sha256 the baselines'."""
    rec = b["cells"]
    if smoke:
        cells = ev.resolve_cells([], [v["file"] for v in rec.values()], smoke=True)
    else:
        cells = ev.resolve_cells(list(rec), [], smoke=False)
    bad = [f"{c.name}: Timing sha256 {c.sha256}, the baselines' {rec.get(c.name, {}).get('sha256')}"
           for c in cells if rec.get(c.name, {}).get("sha256") != c.sha256]
    if bad or sorted(c.name for c in cells) != sorted(rec):
        raise ValueError("the cells are not the baselines': " + "; ".join(bad or [str(list(rec))]))
    return cells


def spot_check(b: dict, cells: list[ev.CellTiming], shifts: list[dict], spot: int) -> list[str]:
    """svf and the bar re-played on the first `spot` shifts of every cell and variant: the same
    judged/h as the baselines recorded, exactly."""
    out = []
    for v in b["variants"]:
        for ct in cells:
            tm = ev._timing(ct)
            for player in sorted({ev.SVF, b["bar"].get(v, {}).get(ct.name, ev.SVF)}):
                want = b["results"][v][ct.name][player]["per_shift"]["jph"][:spot]
                got = [round(ev.play_one(player, v, tm, s)["judged_per_hour"], 4)
                       for s in shifts[:spot]]
                if got != want:
                    out.append(f"{v}/{ct.name}/{player}: re-played {got}, recorded {want}")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", help="the trained scheduler's run directory")
    p.add_argument("--which", default="final",
                   help="final, best or averaged; only the round's judged checkpoint decides "
                        "(scheduling/v43_lock.judged_checkpoint), any other is descriptive")
    p.add_argument("--baselines", type=Path, default=BASELINES)
    p.add_argument("--smoke", action="store_true",
                   help="with a smoke baseline on PLACEHOLDER timing: NOT a reading")
    p.add_argument("--spot", type=int, default=5,
                   help="shifts per cell and variant re-played to check the baselines")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.out.exists() and not a.force:
        p.error(f"{a.out} exists (--force to overwrite)")
    b = json.loads(a.baselines.read_text())
    bad = baselines_problems(b, a.smoke)
    if bad:
        p.error("REFUSED:\n  - " + "\n  - ".join(bad))
    data = ev.load_set("dev")
    shifts = data["shifts"] if b["set_index"] == "all" else [data["shifts"][i]
                                                             for i in b["set_index"]]
    try:
        ev.check_seeds(shifts, held_out=False)
        cells = cells_of(b, a.smoke)
    except (ValueError, RuntimeError, OSError) as exc:
        p.error(f"REFUSED: {exc}")
    t0 = time.time()
    bad = spot_check(b, cells, shifts, a.spot)
    if bad:
        p.error("REFUSED, the baselines do not reproduce:\n  - " + "\n  - ".join(bad))
    if a.which == lk.AVERAGED:
        from polypanda.training import averaging
        bad = averaging.problems(a.run, sources=True)
        if bad:
            p.error("REFUSED, the averaged policy:\n  - " + "\n  - ".join(bad))
    judged = lk.judged_checkpoint_of(a.run)
    spec = f"run:{a.run}@{a.which}"
    rec = ev.policy_record(spec)
    if rec["task"] not in ("cell_scheduler", "cell_scheduler_raw"):
        p.error(f"{a.run} is a {rec['task']!r} run, not a scheduler")
    player = "policy:" + spec
    print(f"{spec} on {len(shifts)} dev shifts x {len(cells)} cells x {b['variants']}"
          f"{' (SMOKE, PLACEHOLDER timing)' if a.smoke else ''}", flush=True)
    res = ev.run([player], cells, b["variants"], shifts, held_out=False, jobs=a.jobs)
    ev.attach_lengths(res, shifts)
    policy = {v: {c: res[v][c][player] for c in res[v]} for v in res}
    readings = ev.judge_seed(policy, b["results"], b["bar"], b["variants"])
    for v, r in readings.items():
        pr = r["pooled"]
        print(f"{v:9s} pooled {pr['S1']['mean_%']:+.3f} % {pr['S1']['ci95_%']}  "
              f"better/worse {pr['S1']['better']}/{pr['S1']['worse']}  S1 {pr['S1']['met']} "
              f"S2 {pr['S2']['met']} S3 {pr['S3']['met']} -> {pr['verdict']}; every cell: "
              f"{r['every_cell']['verdict']}; hybrid (binding): {r['hybrid']['verdict']}")
    ev.dump(a.out, {
        "what": f"the scheduler {spec} (deterministic) on the model's development set, paired "
                "with the baselines' bar: a DEVELOPMENT reading, not a result"
                + ("" if a.which == judged else
                   f" (DESCRIPTIVE: this run is judged on its {judged} checkpoint)")
                + (" -- SMOKE on PLACEHOLDER timing" if a.smoke else ""),
        "tool": "scripts/evaluate_scheduler_dev.py", "smoke": a.smoke, "set": "dev",
        "judged_checkpoint": judged,
        "set_digest": data["digest"], "policy": rec,
        "baselines": {"file": str(a.baselines), "sha256": ev.sha16(a.baselines),
                      "git": b.get("git")},
        "cells": {c.name: c.as_dict() for c in cells}, "bar": b["bar"],
        "git": ev.git_state(), "wall_s": round(time.time() - t0, 1),
        "judgement": readings, "results": policy})
    print(f"wrote {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
