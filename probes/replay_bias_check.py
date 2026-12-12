"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): the place-gap replay's realized
in-hand offset against the intended one, read only, with a verdict per cell and axis.

The replay's `moved_handoff` (probes/place_gap_replay.py) moves the module and its grasp weld so
that its true centre in the TCP frame is the cell's belief plus `u` (x along the pads, z along
the fingers). After the place env's reset (its settle) the module is not exactly there: about
+0.8 mm along x (docs/future_place_tolerance.md 4.1). This probe measures it, with the pad-axis
correction `--pad-correction-mm` applied (default 0: v4.2's replay), at a list of (x, z) cells:
per cell, the realized offset (truth minus the belief, after the reset) and the residual
(realized minus u), their median and p10-p90 per axis, and the verdict per axis: the residual's
median within `--median-tol-mm` and its p10 and p90 within `--spread-tol-mm` of 0.

The defaults are the draft pre-registration's bias check (docs/v4_4_preregistration_DRAFT.md
section 2, v44-candidates 7c9c485; a draft, its numbers may change): cells x -5, 0, +5 (z 0),
z -4 (x 0) and x -5 / +5 with z -4; tolerances 0.3 and 0.75 mm; 20 episodes per cell.

The envs (`--envs`, default both):
  place   the locked place's training env (`--env-config`, configs/cell_place_r2.yaml) for
          evaluation: where the learned place's replays and pool go;
  script  the script's replay env (place_gap_replay.actor_env's for the script: CellPlaceConfig's
          defaults for evaluation with fast_scripts) but with the training pool
          (`--env-config`'s), not place_dev_v1's: a probe draws no set's hand-off.

No place is run (no policy, no script): each episode is a reset only, under belief model E (the
belief is the episode's own, so the realized offset is truth minus belief). Episode i (the same
in every cell and env) is the env's own draw from its training pool by
default_rng([seed, i, DRAW_KEY]); its reset seed is seed + i (a different stream: gymnasium seeds
the reset from the integer itself). The seed is the caller's (`--seed`, no default); every seed
range the draft reserves is refused but the bias check's own, 780000-780199
(polypanda.evaluation.v44_seeds). Writes only `--out` (refused if it exists).

  uv run python probes/replay_bias_check.py --seed <s> --pad-correction-mm <c> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))

import place_gap_replay as pgr  # noqa: E402

from polypanda.evaluation.v44_seeds import BIAS_CHECK, check_seeds  # noqa: E402

ENV_CONFIG = "configs/cell_place_r2.yaml"     # the locked place's training env (round 2)
ENVS = ("place", "script")
# the draft's six cells (u_x, u_z) mm
CELLS = ((-5.0, 0.0), (0.0, 0.0), (5.0, 0.0), (0.0, -4.0), (-5.0, -4.0), (5.0, -4.0))
MEDIAN_TOL_MM = 0.3
SPREAD_TOL_MM = 0.75
N = 20
DRAW_KEY = 1                                  # the episode draw's spawn key


# --- no simulation (tests/test_replay_bias_check.py) ------------------------------------------
def check_seed(seed: int, n: int) -> None:
    try:
        check_seeds(range(seed, seed + n), own=BIAS_CHECK)
    except ValueError as exc:
        raise SystemExit(f"{exc}: not for this probe") from None


def draw_rng(seed: int, i: int) -> np.random.Generator:
    return np.random.default_rng([seed, i, DRAW_KEY])


def parse_cell(s: str) -> tuple[float, float]:
    """"x,z" (mm) -> (x, z)."""
    try:
        x, z = (float(v) for v in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"a cell is x,z in mm, not {s!r}") from None
    return x, z


def spread(v) -> dict:
    """Median and p10-p90 (numpy's linear percentiles) of a 1-d sample, mm, 3 decimals."""
    a = np.asarray(v, dtype=float)
    if a.size == 0:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    q10, q50, q90 = np.percentile(a, [10, 50, 90])
    return {"n": int(a.size), "median": round(float(q50), 3), "p10": round(float(q10), 3),
            "p90": round(float(q90), 3)}


def verdict(s: dict, median_tol: float = MEDIAN_TOL_MM, spread_tol: float = SPREAD_TOL_MM) -> bool:
    """A residual's spread passes: its median within ±median_tol and its p10 and p90 within
    ±spread_tol of 0 (mm)."""
    if not s["n"]:
        return False
    return (abs(s["median"]) <= median_tol and abs(s["p10"]) <= spread_tol
            and abs(s["p90"]) <= spread_tol)


def cell_key(u_mm) -> str:
    return f"x{float(u_mm[0]):+.1f}_z{float(u_mm[2]):+.1f}"


def summarize(rows: list[dict], median_tol: float = MEDIAN_TOL_MM,
              spread_tol: float = SPREAD_TOL_MM) -> dict:
    """Per env (`env`, default "place") and cell ("x{u_x:+.1f}_z{u_z:+.1f}"): the realized
    offset and the residual (realized minus u) along x and z, the realized y, and the verdict
    per axis; `all` per env: the residuals pooled; `pass`: every cell and axis of every env."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get("env", "place"), {}).setdefault(cell_key(r["u_mm"]), []).append(r)
    out: dict = {"median_tol_mm": median_tol, "spread_tol_mm": spread_tol, "envs": {}}
    ok = bool(groups)
    for env, cells in groups.items():
        per: dict = {}
        for key, rs in cells.items():
            real = np.asarray([r["realized_mm"] for r in rs], dtype=float)
            u = np.asarray(rs[0]["u_mm"], dtype=float)
            rx, rz = spread(real[:, 0] - u[0]), spread(real[:, 2] - u[2])
            v = {"x": verdict(rx, median_tol, spread_tol), "z": verdict(rz, median_tol, spread_tol)}
            ok = ok and v["x"] and v["z"]
            per[key] = {"u_mm": [float(u[0]), float(u[2])], "n": len(rs),
                        "realized_x": spread(real[:, 0]), "realized_z": spread(real[:, 2]),
                        "realized_y": spread(real[:, 1]), "residual_x": rx, "residual_z": rz,
                        "verdict": v}
        rs = [r for v in cells.values() for r in v]
        allr = np.asarray([r["realized_mm"] for r in rs], dtype=float).reshape(-1, 3)
        allu = np.asarray([r["u_mm"] for r in rs], dtype=float).reshape(-1, 3)
        out["envs"][env] = {"cells": per,
                            "all": {"residual_x": spread(allr[:, 0] - allu[:, 0]),
                                    "residual_z": spread(allr[:, 2] - allu[:, 2])}}
    out["pass"] = ok
    return out


# --- the simulation ---------------------------------------------------------------------------
def env_config(which: str, path: str):
    """The env's config for evaluation (see the module's docstring)."""
    from polypanda.environments.cell_place import CellPlaceConfig
    p = Path(path)
    cfg = CellPlaceConfig.from_yaml(p if p.is_absolute() or p.exists() else ROOT / p)
    if which == "place":
        return cfg.for_evaluation()
    if which == "script":
        base = CellPlaceConfig().for_evaluation()
        return replace(base, fast_scripts=True, variation=replace(
            base.variation, handoff_pool=cfg.variation.handoff_pool))
    raise ValueError(f"env {which!r}: one of {ENVS}")


def realized(env, ep: dict, seed: int) -> list[float]:
    """The module's place in the hand against the belief (mm, TCP frame) after the reset."""
    from polypanda.control.sensing import in_hand_truth
    env.reset(seed=seed, options={"episode": ep})
    truth = np.asarray(in_hand_truth(env.ctl, env.part).offset, dtype=float)
    belief = np.asarray(env.belief_hand.offset, dtype=float)
    return [round(1000.0 * float(x), 4) for x in truth - belief]


def run(a) -> dict:
    from polypanda.environments.cell_place import CellPlaceEnv
    rows, t0 = [], time.time()
    for which in a.envs:
        env = CellPlaceEnv(env_config(which, a.env_config))
        try:
            eps = [env.draw_episode(draw_rng(a.seed, i)) for i in range(a.n)]
            for ux, uz in a.cells:
                u = [ux, 0.0, uz]
                for i, ep in enumerate(eps):
                    e = {**ep, "handoff": pgr.moved_handoff(ep["handoff"], u, "E",
                                                            a.pad_correction_mm)}
                    rows.append({"env": which, "i": i, "reset_seed": a.seed + i,
                                 "where": ep["target"]["where"],
                                 "tester": ep["handoff"].get("tester"), "u_mm": u,
                                 "realized_mm": realized(env, e, a.seed + i)})
                print(which, cell_key(u), f"{time.time() - t0:.0f}s", flush=True)
        finally:
            env.close()
    return {"what": "v4.4 plumbing: the place-gap replay's realized against intended in-hand "
                    "offset (reset only, belief model E; not pre-registered)",
            "env_config": a.env_config, "envs": list(a.envs), "seed": a.seed, "n": a.n,
            "draw": f"default_rng([seed, i, {DRAW_KEY}])", "reset_seed": "seed + i",
            "pad_correction_mm": a.pad_correction_mm, "cells": [list(c) for c in a.cells],
            "wall_s": round(time.time() - t0),
            "summary": summarize(rows, a.median_tol_mm, a.spread_tol_mm), "rows": rows}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, required=True, help="the first reset seed (no default)")
    p.add_argument("--n", type=int, default=N, help="episodes per cell")
    p.add_argument("--cells", type=parse_cell, nargs="+", default=list(CELLS),
                   help="x,z mm each (default: the draft's six)")
    p.add_argument("--envs", nargs="+", choices=ENVS, default=list(ENVS))
    p.add_argument("--pad-correction-mm", type=float, default=pgr.PAD_CORRECTION_MM)
    p.add_argument("--median-tol-mm", type=float, default=MEDIAN_TOL_MM)
    p.add_argument("--spread-tol-mm", type=float, default=SPREAD_TOL_MM)
    p.add_argument("--env-config", default=ENV_CONFIG)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.n < 1:
        p.error("--n must be at least 1")
    check_seed(a.seed, a.n)
    out = Path(a.out)
    if out.exists():
        p.error(f"{out} exists")
    res = run(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    s = res["summary"]
    for env, per in s["envs"].items():
        for key, c in per["cells"].items():
            for ax in ("x", "z"):
                r = c[f"residual_{ax}"]
                print(f"{env} {key} {ax}: residual median {r['median']:+.3f}, p10-p90 "
                      f"{r['p10']:+.3f} to {r['p90']:+.3f} mm (n {r['n']}): "
                      f"{'PASS' if c['verdict'][ax] else 'FAIL'}")
    print(f"bias check (median within ±{s['median_tol_mm']} mm, p10 and p90 within "
          f"±{s['spread_tol_mm']} mm, every cell and axis): {'PASS' if s['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
