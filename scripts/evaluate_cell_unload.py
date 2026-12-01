"""v4.2 unload: the speed-matched scripted unload in CellUnloadEnv against the cell's own unload
and the fair baselines (docs/v4_2_unload_env.md, section 3).

  reproduce: episodes i of the fair baselines' chain stream (evaluation/cell_unload
    .baseline_episode, [20261210, i, k]), each from the env's start (the speed-matched config,
    the proposed limits, torque scale 5) unloaded twice, paired: by the cell's own
    ScriptedTending.unload (compliant pull, camera-aimed, speed-matched; run_cell_script) and by
    the env's ScriptedUnloadPolicy through the env's step loop (run_actor); both judged by the
    env. Writes the rows.
  summary: the two actors' measures, their pairing, and each against the fair baselines'
    recorded speed-matched unloads of the same episodes (--pair: the chain JSONs).

Usage:
  uv run python scripts/evaluate_cell_unload.py reproduce --start 0 --n 300 \\
      --out results/v4/v42_unload_env/reproduce.json
  uv run python scripts/evaluate_cell_unload.py summary results/v4/v42_unload_env/reproduce.json \\
      --pair results/v4/v42_fair_baselines/seatcheck/chain_0.json \\
             results/v4/v42_fair_baselines/seatcheck/chain_150.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
from polypanda.evaluation.cell_unload import (
    FAIR_SEED,
    NOISE_SEED,
    baseline_episode,
    paired,
    run_actor,
    run_cell_script,
    summary,
)

KEYS = ("success", "failure", "steps", "time_s", "peak_force", "peak_force_held",
        "peak_force_ctl", "tilt_deg", "tilt_in_nest_deg", "stretch_mm", "offset_mm", "height_mm",
        "comply_steps", "grasp", "tester")


def reproduce(a) -> None:
    cfg = CellUnloadConfig(fast_scripts=not a.phase1).for_evaluation()
    env = CellUnloadEnv(cfg)
    rows, t0 = [], time.time()
    for i in range(a.start, a.start + a.n):
        ep = baseline_episode(env, i, a.seed)
        env.reset(seed=NOISE_SEED + i, options={"episode": ep})
        cell = run_cell_script(env)
        env.reset(seed=NOISE_SEED + i, options={"episode": ep})
        mine = run_actor(env, env.standin_policy)
        row = {"i": i, "tester": ep["tester"],
               "cell": {k: cell.get(k) for k in KEYS} | {"pull": cell.get("script")},
               "env": {k: mine.get(k) for k in KEYS}}
        rows.append(row)
        print(i, ep["tester"], "cell", cell["success"], cell["time_s"], cell["peak_force"],
              "| env", mine["success"], mine["failure"], mine["time_s"], mine["peak_force"],
              f"{time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"seed": a.seed, "start": a.start, "n": a.n,
                                       "fast_scripts": not a.phase1, "rows": rows}, indent=1))


def _baseline_rows(paths: list[str]) -> dict[int, dict]:
    out = {}
    for p in paths:
        for r in json.loads(Path(p).read_text())["rows"]:
            out[r["i"]] = r["by"]["chosen"]["unload"] | {"tester": r["tester"]}
    return out


def _summary(a) -> None:
    rows = [r for p in a.files for r in json.loads(Path(p).read_text())["rows"]]
    rows.sort(key=lambda r: r["i"])
    testers = [r["tester"] for r in rows]
    cell, env = [r["cell"] for r in rows], [r["env"] for r in rows]
    res = {"n": len(rows), "cell": summary(cell, testers), "env": summary(env, testers),
           "env_minus_cell": paired(env, cell)}
    if a.pair:
        base = _baseline_rows(a.pair)
        both = [(r, base[r["i"]]) for r in rows if r["i"] in base]
        for who in ("cell", "env"):
            dt = [r[who]["time_s"] - b["time_unload_s"] for r, b in both]
            df = [r[who]["peak_force"] - b["peak_force"] for r, b in both]
            res[f"{who}_minus_baseline"] = {
                "n": len(both),
                "time_diff_s": {"median": round(float(np.median(dt)), 3),
                                "min": round(float(np.min(dt)), 3),
                                "max": round(float(np.max(dt)), 3),
                                "same_time": sum(abs(x) < 1e-6 for x in dt)},
                "force_diff_N": {"median": round(float(np.median(df)), 3),
                                 "abs_median": round(float(np.median(np.abs(df))), 3),
                                 "abs_p90": round(float(np.percentile(np.abs(df), 90)), 3),
                                 "abs_max": round(float(np.max(np.abs(df))), 3)}}
        bt = [b["time_unload_s"] for _, b in both]
        bf = [b["peak_force"] for _, b in both]
        res["baseline"] = {"n": len(both),
                           "success": sum(b["cleared"] for _, b in both),
                           "time_s": {"median": float(np.median(bt)),
                                      "p90": float(np.percentile(bt, 90)), "max": max(bt)},
                           "nest_force": {"median": float(np.median(bf)),
                                          "p90": round(float(np.percentile(bf, 90)), 3),
                                          "max": max(bf)}}
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reproduce")
    r.add_argument("--seed", type=int, default=FAIR_SEED)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--phase1", action="store_true", help="phase 1's scripts (not speed-matched)")
    r.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    s.add_argument("--pair", nargs="*")
    s.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "reproduce":
        reproduce(a)
    else:
        _summary(a)


if __name__ == "__main__":
    main()
