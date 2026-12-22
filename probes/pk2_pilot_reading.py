"""v4.2 pick round 2: the pilot's reading (docs/v4_2_pick_r2.md section 3), on a PROBE stream.

Not an evaluation set: 120 episodes drawn by CellPickEnv.draw_episode from
np.random.SeedSequence(777201) (60 for tester TB, the drawer, then 30 for TA and 30 for TC, in
that order), each with its own noise seed from SeedSequence(777201, spawn_key=(1,)). Every run
given is played on the same episodes, deterministic, in its own run's env for evaluation (as
scripts/evaluate_pick_policy_dev.py), and the locked learned insertion then runs from each held
pick's grasp (noise NOISE_SEED + the episode's index). Per tester: picks held the right way
round, the median time, the offset along the pads (median, p90), the height in the hand
(median; added for pilot 2), the downstream insertions.

Run it from the main checkout (the one holding runs/), with the branch's interpreter:

  ~/projects/polypanda_pickr1/.venv/bin/python ~/projects/polypanda_pickr1/probes/pk2_pilot_reading.py \\
      runs/cell_pick_r1_seed0@final runs/cell_pick_r2_pilot_seed0@final --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_pick_policy_dev import load_policy  # noqa: E402
from evaluate_v42_dev_scripts import PICK_KEYS, dump, git_head  # noqa: E402

STREAM = 777201
COUNTS = (("TB", 60), ("TA", 30), ("TC", 30))


def draw(env) -> list[dict]:
    rng = np.random.default_rng(np.random.SeedSequence(STREAM))
    seeds = np.random.default_rng(np.random.SeedSequence(STREAM, spawn_key=(1,)))
    eps = []
    for tester, n in COUNTS:
        for _ in range(n):
            ep = env.draw_episode(rng, tester)
            ep["noise_seed"] = int(seeds.integers(2**31 - 1))
            eps.append(ep)
    return eps


def summary(rows: list[dict]) -> dict:
    out = {}
    for tester, _ in COUNTS:
        rs = [r for r in rows if r["tester"] == tester]
        held = [r for r in rs if r["actor"]["success"]]
        al = [r["actor"]["along_mm"] for r in held]
        out[tester] = {
            "n": len(rs),
            "picked": len(held),
            "time_s_median": float(np.median([r["actor"]["time_s"] for r in held])) if held else None,
            "along_mm_median": round(float(np.median(al)), 3) if al else None,
            "along_mm_p90": round(float(np.percentile(al, 90)), 3) if al else None,
            "height_mm_median": (round(float(np.median([r["actor"]["height_mm"] for r in held])), 3)
                                 if held else None),
            "insertion": sum(bool(r.get("insert_policy", {}).get("success")) for r in rs),
        }
    times = [r["actor"]["time_s"] for r in rows if r["actor"]["success"]]
    out["all"] = {"n": len(rows), "picked": sum(r["actor"]["success"] for r in rows),
                  "time_s_median": float(np.median(times)) if times else None,
                  "insertion": sum(bool(r.get("insert_policy", {}).get("success")) for r in rows)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run_dir@which (final, best or steps)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from polypanda.config import from_dict
    from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv
    from polypanda.evaluation.cell_pick import LOCKED_INSERTION, Downstream, run_actor
    from polypanda.evaluation.insertion import NOISE_SEED
    torch.set_num_threads(1)
    if not (Path(LOCKED_INSERTION) / "env_config.yaml").exists():
        raise SystemExit(f"{LOCKED_INSERTION} not found from {Path.cwd()}: run this from the main "
                         "checkout (the one holding runs/)")

    results, eps, variation = {}, None, None
    for spec in a.runs:
        run, _, which = spec.partition("@")
        run, which = Path(run), which or "final"
        cfg = from_dict(CellPickConfig,
                        yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
        env = CellPickEnv(cfg)
        if eps is None:
            eps, variation = draw(env), cfg.variation
        elif cfg.variation != variation:
            raise ValueError(f"{run}: its evaluated distribution differs from the first run's")
        act = load_policy(run, which)
        ds = Downstream(torquescale=cfg.grasp_torquescale)
        rows, t0 = [], time.time()
        for i, ep in enumerate(eps):
            out = {k: v for k, v in run_actor(env, ep, act, seed=ep["noise_seed"]).items()
                   if k in PICK_KEYS}
            row = {"i": i, "tester": ep["tester"], "actor": out}
            if out["held"]:
                row["insert_policy"] = ds.insert(ep, out["grasp"], "policy", NOISE_SEED + i)
            rows.append(row)
            print(spec, i, ep["tester"], out["success"], out["time_s"], out["along_mm"],
                  row.get("insert_policy", {}).get("success"), f"{time.time() - t0:.0f}s",
                  flush=True)
        results[spec] = {"summary": summary(rows), "rows": rows}
        print(json.dumps({spec: results[spec]["summary"]}, indent=1), flush=True)
    dump(a.out, {"what": "v4.2 pick round 2 pilot reading on probe stream "
                         f"SeedSequence({STREAM}) (not an evaluation set)",
                 "git": git_head(), "counts": dict(COUNTS),
                 "summaries": {k: v["summary"] for k, v in results.items()},
                 "runs": results})


if __name__ == "__main__":
    main()
