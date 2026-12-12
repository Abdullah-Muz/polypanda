"""A READING for an unapproved proposal (docs/future_place_tolerance.md, section 4): the locked
learned place's success, per seed, and the speed-matched script's on the same draws, as a
function of a CONTROLLED in-hand offset at the hand-off. It decides nothing about v4.2 and
changes no lock, rule or target. Evaluation only (no training), on `place_dev_v1`'s episodes
only (through place_gap_replay.place_dev -> evaluate_v42_dev_scripts.load_dev, which refuses the
final and stretch sets).

The offset is applied with the place-gap replay's own `moved_handoff` (probes/place_gap_replay.py,
docs/v4_2_cell.md section 10.2): the module and its grasp weld are moved so that the module's
true centre in the TCP frame is the set's belief plus `u` (x along the pads, z along the
fingers; y, the closing axis, as the hand-off has it). So u = 0 is the module exactly where the
cell believes it, not the set as it is (the set's own hand-off error, the scripted chain's, is
replaced by u). What the place is told:

  C  the cell's case (v42-cell ed27f24, PolicyPlace.begin): the belief is the module's true
     place (told), with its x clipped to the locked place's training range (the input clamp:
     -0.114 to +0.135 mm); z is not clamped. Beyond the clamp along x the place is told the
     module is centred while it is off by about u_x.
  I  no clamp: the place is told the full offset, x beyond its training range.

The script is handed I's belief under both (the clamp is on the learned place's input only:
place_gap_replay.handoff_model), so one script run serves C and I. Along z only, C and I are the
same hand-off (the set's belief x lies inside the clamp), so z cells are run once, as C.

Episodes: a fixed subset of place_dev_v1, `--per-group` episodes from each of its 13 targets
(the pass tray's 8 pockets, the rework tray's 4, the fail bin), chosen by
default_rng(SUBSET_SEED) within each target; every cell runs the same episodes (paired), each
with the set's own target, neighbours, tray, hand-off and noise seed.

  run        one actor (policy --seed s, or script) over a list of cells (--which: the
             single-axis grid, or xz: four cells offset along both); resumable (a cell already
             in --out is skipped); --deadline-s stops at a cell boundary
  summarize  the run files into one table (Wilson 95 % intervals; by target and tester)

  uv run python probes/place_tolerance_curve.py run --actor policy --seed 0 --out <raw>.json
  uv run python probes/place_tolerance_curve.py summarize --raw <dir> --out <summary>.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))

import place_gap_replay as pgr  # noqa: E402

SUBSET_SEED = 20261211          # the subset's draw within each target (no new episodes)
X_MM = (0.0, -2.0, 2.0, -3.0, 3.0, -1.0, 1.0, -4.0, 4.0)
Z_MM = (-2.0, 2.0, -4.0, 4.0, 8.0)
# both at once (--which xz, run after the single-axis grid): pilot 1's drawer had x_b about -3 mm
# with z about -2 mm; round 2's z ran +4 to +8 mm
XZ_MM = ((-3.0, -2.0), (3.0, -2.0), (-3.0, 4.0), (3.0, 4.0))
KEEP = ("success", "failure", "seated", "released", "time_s")


# --- no simulation (tests/test_place_tolerance_curve.py) --------------------------------------
def cells(actor: str, which: str = "all") -> list[dict]:
    """The grid, in run order (the cell's case first, the unclamped input last). A cell:
    {"model": C|I, "axis": x|z, "u_mm": float}. The script's cells are model I (its belief is
    I's under C too)."""
    cx = [{"model": "C", "axis": "x", "u_mm": u} for u in X_MM]
    cz = [{"model": "C", "axis": "z", "u_mm": u} for u in Z_MM]
    ix = [{"model": "I", "axis": "x", "u_mm": u} for u in X_MM if u != 0.0]
    if which == "xz":
        m = "I" if actor == "script" else "C"
        return [{"model": m, "axis": "xz", "u_mm": x, "uz_mm": z} for x, z in XZ_MM]
    if actor == "script":
        out = [{**c, "model": "I"} for c in cx + cz]
    else:
        out = cx + cz + ix
    if which == "cell":                 # the cell's case only (no unclamped cells)
        out = [c for c in out if c["model"] == "C" or actor == "script"]
    elif which == "x":
        out = [c for c in out if c["axis"] == "x"]
    elif which == "z":
        out = [c for c in out if c["axis"] == "z" or c["u_mm"] == 0.0]
    return out


def cell_key(c: dict) -> str:
    if c["axis"] == "xz":
        return f"{c['model']}_x{c['u_mm']:+.1f}z{c['uz_mm']:+.1f}"
    return f"{c['model']}_{c['axis']}{c['u_mm']:+.1f}"


def u_vector(c: dict) -> list[float]:
    """The offset [x, y, z] mm of a cell (y 0: not moved)."""
    u = [0.0, 0.0, 0.0]
    if c["axis"] == "xz":
        return [float(c["u_mm"]), 0.0, float(c["uz_mm"])]
    u[0 if c["axis"] == "x" else 2] = float(c["u_mm"])
    return u


def target_key(ep: dict) -> str:
    t = ep["target"]
    return t["where"] if t["pocket"] is None else f"{t['where']}#{t['pocket']}"


def subset(episodes: list[dict], per_group: int, seed: int = SUBSET_SEED) -> list[int]:
    """Indices into the set: `per_group` from each target, chosen by a fixed permutation
    within the target, returned in set order."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, ep in enumerate(episodes):
        groups[target_key(ep)].append(i)
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for k in sorted(groups):
        idx = groups[k]
        if per_group > len(idx):
            raise ValueError(f"{k}: {len(idx)} episodes, {per_group} asked")
        out += [idx[j] for j in rng.permutation(len(idx))[:per_group]]
    return sorted(out)


def handoff_for(h: dict, c: dict, actor: str) -> dict:
    """The set's hand-off `h` moved by the cell's offset, as the actor is handed it."""
    return pgr.moved_handoff(h, u_vector(c), pgr.handoff_model(actor, c["model"]))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson score interval of k successes in n (95 % by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(rows: list[dict]) -> dict:
    k, n = sum(bool(r["success"]) for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": round(k / n, 4) if n else None,
            "wilson95": [round(lo, 4), round(hi, 4)]}


def summarize_runs(runs: list[dict]) -> dict:
    """{actor label: {cell key: {all, by target kind, by tester, failures, realized error}}}."""
    out: dict = {}
    for run in runs:
        label = "script" if run["actor"] == "script" else f"policy_seed{run['seed']}"
        per: dict = {}
        for key, cell in run["cells"].items():
            rows = cell["rows"]
            by_where: dict = defaultdict(list)
            by_tester: dict = defaultdict(list)
            for r in rows:
                by_where[r["where"]].append(r)
                by_tester[r["tester"]].append(r)
            err = np.asarray([r["error_mm"] for r in rows], dtype=float)
            bel = np.asarray([r["belief_mm"] for r in rows], dtype=float)
            per[key] = {**{k: cell["cell"][k] for k in ("model", "axis", "u_mm", "uz_mm")
                           if k in cell["cell"]},
                        "all": rate(rows),
                        "by_where": {w: rate(v) for w, v in sorted(by_where.items())},
                        "by_tester": {t: rate(v) for t, v in sorted(by_tester.items())},
                        "failures": dict(Counter(str(r["failure"]) for r in rows
                                                 if not r["success"])),
                        "error_mm_median": [round(float(x), 2) for x in np.median(err, 0)],
                        "belief_mm_median": [round(float(x), 2) for x in np.median(bel, 0)],
                        # the module's realized place in the hand (belief + error), against the
                        # set's belief plus u: the replay's moved module settles about +0.8 mm
                        # along x from where it is put (as in every committed place-gap replay)
                        "truth_mm_median": [round(float(x), 2) for x in np.median(bel + err, 0)],
                        "wall_s": cell.get("wall_s")}
        out[label] = per
    return out


# --- the simulation ---------------------------------------------------------------------------
def run(a) -> None:
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    data = pgr.place_dev()
    eps = data["episodes"]
    idx = subset(eps, a.per_group)
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {
        "what": "A READING for an unapproved proposal (docs/future_place_tolerance.md): "
                "controlled in-hand offsets at the hand-off, on place_dev_v1 "
                f"({data['digest']}); decides nothing about v4.2",
        "git": git_head(), "actor": a.actor, "seed": a.seed, "set": data["name"],
        "set_digest": data["digest"], "per_group": a.per_group, "subset_seed": SUBSET_SEED,
        "episodes": idx, "clamp_x_m": list(pgr.CLAMP_X), "cells": {}}
    if res["episodes"] != idx or res["actor"] != a.actor or res["seed"] != a.seed:
        raise SystemExit(f"{out}: another subset or actor")
    todo = [c for c in cells(a.actor, a.which) if cell_key(c) not in res["cells"]]
    env, act = pgr.actor_env(a.actor, a.seed)
    t_start = time.time()
    for c in todo:
        if a.deadline_s and time.time() - t_start > a.deadline_s:
            print(f"deadline: stopped before {cell_key(c)}", flush=True)
            break
        t0, rows = time.time(), []
        for i in idx:
            ep = eps[i]
            e = {**ep, "handoff": handoff_for(ep["handoff"], c, a.actor)}
            r = pgr.one(env, act, e)
            rows.append({"i": i, "where": ep["target"]["where"],
                         "pocket": ep["target"]["pocket"], "tester": ep["handoff"]["tester"],
                         **{k: r.get(k) for k in KEEP},
                         "error_mm": r["error_mm"], "belief_mm": r["belief_mm"]})
        res["cells"][cell_key(c)] = {"cell": c, "wall_s": round(time.time() - t0), "rows": rows}
        tmp = out.with_suffix(".tmp")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(res, indent=0))
        tmp.replace(out)
        k = sum(bool(r["success"]) for r in rows)
        print(f"{cell_key(c)} {k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    env.close()


def summarize(a) -> None:
    runs = [json.loads(p.read_text()) for p in sorted(Path(a.raw).glob("*.json"))]
    digests = {r["set_digest"] for r in runs}
    subsets = {tuple(r["episodes"]) for r in runs}
    if len(digests) != 1 or len(subsets) != 1:
        raise SystemExit("the runs are not on the same episodes")
    res = {"what": "A READING for an unapproved proposal (docs/future_place_tolerance.md "
                   "section 4): success against a controlled in-hand offset; decides nothing "
                   "about v4.2, changes no lock, rule or target",
           "set": runs[0]["set"], "set_digest": runs[0]["set_digest"],
           "per_group": runs[0]["per_group"], "subset_seed": runs[0]["subset_seed"],
           "n_episodes": len(runs[0]["episodes"]), "episodes": runs[0]["episodes"],
           "clamp_x_m": runs[0]["clamp_x_m"],
           "git": sorted({r["git"] for r in runs}),
           "models": {"C": "the cell's case: told the offset, x clipped to the training range "
                           "(PolicyPlace.begin); z not clamped",
                      "I": "no clamp: told the full offset",
                      "script": "handed I's belief (the clamp is the learned place's only)"},
           "interval": "Wilson 95 %", "results": summarize_runs(runs)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for label, per in res["results"].items():
        print(label, " ".join(f"{k}:{v['all']['k']}/{v['all']['n']}" for k, v in per.items()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--actor", choices=("policy", "script"), required=True)
    r.add_argument("--seed", type=int, choices=pgr.SEEDS, default=0,
                   help="the locked place's seed (the script: recorded only)")
    r.add_argument("--per-group", type=int, default=6)
    r.add_argument("--which", choices=("all", "cell", "x", "z", "xz"), default="all")
    r.add_argument("--deadline-s", type=float, default=0.0)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--raw", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
