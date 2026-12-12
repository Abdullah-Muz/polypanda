"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): the place-gap replay's realized
in-hand offset against the intended one, read only.

The replay's `moved_handoff` (probes/place_gap_replay.py) moves the module and its grasp weld so
that its true centre in the TCP frame is the cell's belief plus `u` (x along the pads, z along
the fingers). After the place env's reset (its settle) the module is not exactly there: about
+0.8 mm along x (docs/future_place_tolerance.md 4.1). This probe measures it, with the pad-axis
correction `--pad-correction-mm` applied (default 0: v4.2's replay), at a grid of (x, z): per
cell, the realized offset (truth minus the belief, after the reset) and the residual (realized
minus u), their median and p10-p90 per axis.

No place is run (no policy, no script): each episode is a reset only, under belief model E (the
belief is the episode's own, so the realized offset is truth minus belief). The episodes are the
env's own draws from its training pool (`--env-config`, for evaluation), episode i of every cell
the same (drawn by default_rng(seed + i), reset with seed + i): never an evaluation set's. The
seed is the caller's (`--seed`, no default); the v4.x set-seed band 20261200-20261299 is refused.
Writes only `--out` (refused if it exists).

  uv run python probes/replay_bias_check.py --seed <s> --n 20 --x-mm -4 0 4 --z-mm -4 0 8 \\
      --pad-correction-mm 0 --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))

import place_gap_replay as pgr  # noqa: E402

ENV_CONFIG = "configs/cell_place_r2.yaml"     # the locked place's training env (round 2)
# the tolerance reading's single-axis grids (probes/place_tolerance_curve.py on
# future-place-tolerance), crossed; the caller's --x-mm / --z-mm replace them
X_MM = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)
Z_MM = (-4.0, -2.0, 0.0, 2.0, 4.0, 8.0)
SET_SEEDS = range(20261200, 20261300)        # v4.x evaluation-set seeds: never a probe's


# --- no simulation (tests/test_replay_bias_check.py) ------------------------------------------
def check_seed(seed: int, n: int) -> None:
    hit = [s for s in range(seed, seed + n) if s in SET_SEEDS]
    if hit:
        raise SystemExit(f"seeds {hit[0]}..: the set-seed band {SET_SEEDS.start}-"
                         f"{SET_SEEDS.stop - 1}, not for a probe")


def grid(xs, zs) -> list[tuple[float, float]]:
    """The cells (u_x, u_z) mm, x outer."""
    return [(float(x), float(z)) for x in xs for z in zs]


def spread(v) -> dict:
    """Median and p10-p90 (numpy's linear percentiles) of a 1-d sample, mm, 3 decimals."""
    a = np.asarray(v, dtype=float)
    if a.size == 0:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    q10, q50, q90 = np.percentile(a, [10, 50, 90])
    return {"n": int(a.size), "median": round(float(q50), 3), "p10": round(float(q10), 3),
            "p90": round(float(q90), 3)}


def summarize(rows: list[dict]) -> dict:
    """Per cell ("x{u_x:+.1f}_z{u_z:+.1f}"): the realized offset and the residual (realized minus
    u) along x and z, and the realized y; `all`: the residuals pooled over the cells."""
    cells: dict = {}
    for r in rows:
        cells.setdefault(cell_key(r["u_mm"]), []).append(r)
    out: dict = {}
    for key, rs in cells.items():
        real = np.asarray([r["realized_mm"] for r in rs], dtype=float)
        u = np.asarray(rs[0]["u_mm"], dtype=float)
        out[key] = {"u_mm": [float(u[0]), float(u[2])], "n": len(rs),
                    "realized_x": spread(real[:, 0]), "realized_z": spread(real[:, 2]),
                    "realized_y": spread(real[:, 1]),
                    "residual_x": spread(real[:, 0] - u[0]),
                    "residual_z": spread(real[:, 2] - u[2])}
    allr = np.asarray([r["realized_mm"] for r in rows], dtype=float).reshape(-1, 3)
    allu = np.asarray([r["u_mm"] for r in rows], dtype=float).reshape(-1, 3)
    return {"cells": out, "all": {"residual_x": spread(allr[:, 0] - allu[:, 0]),
                                  "residual_z": spread(allr[:, 2] - allu[:, 2])}}


def cell_key(u_mm) -> str:
    return f"x{float(u_mm[0]):+.1f}_z{float(u_mm[2]):+.1f}"


# --- the simulation ---------------------------------------------------------------------------
def make_env(path: str):
    from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
    p = Path(path)
    cfg = CellPlaceConfig.from_yaml(p if p.is_absolute() or p.exists() else ROOT / p)
    return CellPlaceEnv(cfg.for_evaluation())


def realized(env, ep: dict, seed: int) -> list[float]:
    """The module's place in the hand against the belief (mm, TCP frame) after the reset."""
    from polypanda.control.sensing import in_hand_truth
    env.reset(seed=seed, options={"episode": ep})
    truth = np.asarray(in_hand_truth(env.ctl, env.part).offset, dtype=float)
    belief = np.asarray(env.belief_hand.offset, dtype=float)
    return [round(1000.0 * float(x), 4) for x in truth - belief]


def run(a) -> dict:
    env = make_env(a.env_config)
    eps = [env.draw_episode(np.random.default_rng(a.seed + i)) for i in range(a.n)]
    rows, t0 = [], time.time()
    try:
        for ux, uz in grid(a.x_mm, a.z_mm):
            u = [ux, 0.0, uz]
            for i, ep in enumerate(eps):
                e = {**ep, "handoff": pgr.moved_handoff(ep["handoff"], u, "E",
                                                        a.pad_correction_mm)}
                rows.append({"i": i, "reset_seed": a.seed + i, "where": ep["target"]["where"],
                             "tester": ep["handoff"].get("tester"), "u_mm": u,
                             "realized_mm": realized(env, e, a.seed + i)})
            print(cell_key(u), f"{time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()
    return {"what": "v4.4 plumbing: the place-gap replay's realized against intended in-hand "
                    "offset (reset only, belief model E; not pre-registered)",
            "env_config": a.env_config, "seed": a.seed, "n": a.n,
            "pad_correction_mm": a.pad_correction_mm, "x_mm": list(a.x_mm),
            "z_mm": list(a.z_mm), "wall_s": round(time.time() - t0),
            "summary": summarize(rows), "rows": rows}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, required=True, help="the first reset seed (no default)")
    p.add_argument("--n", type=int, default=20, help="episodes per cell")
    p.add_argument("--x-mm", type=float, nargs="+", default=list(X_MM))
    p.add_argument("--z-mm", type=float, nargs="+", default=list(Z_MM))
    p.add_argument("--pad-correction-mm", type=float, default=pgr.PAD_CORRECTION_MM)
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
    for key, c in res["summary"]["cells"].items():
        rx, rz = c["residual_x"], c["residual_z"]
        print(f"{key}: residual x median {rx['median']:+.3f} (p10-p90 {rx['p10']:+.3f} to "
              f"{rx['p90']:+.3f}), z median {rz['median']:+.3f} (p10-p90 {rz['p10']:+.3f} to "
              f"{rz['p90']:+.3f}) mm, n {c['n']}")


if __name__ == "__main__":
    main()
