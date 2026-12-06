"""v4.2: a learned pick policy on the pick's DEVELOPMENT set, paired with the speed-matched script
(docs/v4_2_pick_r1.md).

**The development set only** (`cell_pick_dev_v1`, through evaluate_v42_dev_scripts.load_dev,
which refuses the final and stretch sets). Each episode is run from its own noise seed, as the
script's run (results/v4/v42_sets/pick_dev.json). The policy is deterministic, in its own run's
env (the run's env_config.yaml, for_evaluation: the training options drop). It is judged by the
env, as the script: held the right way round in the carry posture, nothing knocked. Then the
locked learned insertion (deterministic) runs from each held pick's grasp, its noise
NOISE_SEED + the episode's index, as the script's.

Paired with the script on the same episodes, as the targets (docs/v4_2_targets.md section 4.2):
K1 the picks, knocks and wrong-way grasps (McNemar's exact test on the discordant episodes);
K2 the downstream insertion (McNemar); K3 the paired median of the time; K4 the median peak
force; K5 the median offset in the hand.

  uv run python scripts/evaluate_pick_policy_dev.py <run_dir> --out <json>
      [--which final|best|<steps>] [--n 10]

Run it from the main checkout, the one holding runs/: the downstream insertion loads the locked
run by its relative path (polypanda.evaluation.cell_pick.LOCKED_INSERTION). The script refuses
to start otherwise, rather than fail at the first held pick.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from evaluate_place_policy_dev import mcnemar_exact
from evaluate_v42_dev_scripts import DEV, PICK_KEYS, ROOT, dump, git_head, load_dev, q3

SCRIPT = ROOT / "results" / "v4" / "v42_sets" / "pick_dev.json"


def load_policy(run: Path, which: str):
    """The run's policy (deterministic): its final or best model, or a checkpoint by steps."""
    from stable_baselines3 import PPO
    if which in ("final", "best"):
        mz, vn = run / f"{which}_model.zip", run / f"{which}_vecnormalize.pkl"
    else:
        mz = run / "checkpoints" / f"model_{which}_steps.zip"
        vn = run / "checkpoints" / f"model_vecnormalize_{which}_steps.pkl"
    model = PPO.load(mz, device="cpu")
    norm = pickle.load(open(vn, "rb"))
    mean, var, eps_, clip = norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon, norm.clip_obs

    def act(obs):
        x = np.clip((obs - mean) / np.sqrt(var + eps_), -clip, clip).astype(np.float32)
        return model.predict(x, deterministic=True)[0]

    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--which", default="final")
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check)")
    ap.add_argument("--script", default=str(SCRIPT), help="the script's dev run (pick_dev.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from polypanda.config import from_dict
    from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv
    from polypanda.evaluation.cell_pick import Downstream, rate, run_actor, summarize_picks
    from polypanda.evaluation.insertion import NOISE_SEED
    torch.set_num_threads(1)

    from polypanda.evaluation.cell_pick import LOCKED_INSERTION
    if not (Path(LOCKED_INSERTION) / "env_config.yaml").exists():
        raise SystemExit(f"{LOCKED_INSERTION} not found from {Path.cwd()}: run this from the main "
                         "checkout (the one holding runs/)")
    run = Path(a.run)
    act = load_policy(run, a.which)
    data = load_dev(DEV["pick"])
    script = json.loads(Path(a.script).read_text())
    if script["summary"]["set_digest"] != data["digest"]:
        raise ValueError("the script's run is not on this set")
    cfg = from_dict(CellPickConfig,
                    yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    if data["variation"] != json.loads(json.dumps(asdict(cfg.variation))):
        raise ValueError("the run's env distribution is not the set's (the cell's)")
    if not cfg.fast_scripts or cfg.grasp_torquescale != script["config"]["torquescale"]:
        raise ValueError("the run's env does not match the script's (fast_scripts, torque scale)")
    env = CellPickEnv(cfg)
    ds = Downstream(torquescale=cfg.grasp_torquescale)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        out = {k: v for k, v in run_actor(env, ep, act, seed=ep["noise_seed"]).items()
               if k in PICK_KEYS}
        row = {"i": i, "tester": ep["tester"], "actor": out}
        if out["held"]:
            row["insert_policy"] = ds.insert(ep, out["grasp"], "policy", NOISE_SEED + i)
        rows.append(row)
        print(i, ep["tester"], out["success"], out["failure"], out["time_s"], out["offset_mm"],
              out["peak_force"], out["pushed_mm"], row.get("insert_policy", {}).get("success"),
              f"{time.time() - t0:.0f}s", flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})

    n = len(rows)
    srows = script["rows"][:n]
    P = [r["actor"] for r in rows]
    S = [s["actor"] for s in srows]

    def count(outs, failure):
        return sum(o["failure"] == failure for o in outs)

    def ins_ok(r):
        return bool(r.get("insert_policy", {}).get("success"))

    k1_b = sum(not p["success"] and s["success"] for p, s in zip(P, S, strict=True))
    k1_c = sum(p["success"] and not s["success"] for p, s in zip(P, S, strict=True))
    k2_b = sum(not ins_ok(p) and ins_ok(s) for p, s in zip(rows, srows, strict=True))
    k2_c = sum(ins_ok(p) and not ins_ok(s) for p, s in zip(rows, srows, strict=True))
    dt = [p["time_s"] - s["time_s"] for p, s in zip(P, S, strict=True)
          if p["success"] and s["success"]]
    med = lambda xs: round(float(np.median(xs)), 3) if xs else None  # noqa: E731
    fp, fs = med([o["peak_force"] for o in P]), med([o["peak_force"] for o in S])
    op = med([o["offset_mm"] for o in P if o["held"]])
    summary = {
        "set": DEV["pick"], "set_digest": data["digest"], "n": n,
        "policy": summarize_picks(P),
        "pushed_mm_p50_p90_max": q3([o["pushed_mm"] for o in P]),
        "failed_episodes": [{"i": r["i"], "tester": r["tester"],
                             **{k: r["actor"][k] for k in ("failure", "time_s", "offset_mm",
                                                           "peak_force", "pushed_mm")}}
                            for r in rows if not r["actor"]["success"]],
        "downstream_policy": {
            "n": sum("insert_policy" in r for r in rows),
            "success": rate(sum(ins_ok(r) for r in rows), n),
            "failed_episodes": [r["i"] for r in rows if not ins_ok(r)]},
        "paired_with_script": {
            "script_success": f"{sum(bool(s['success']) for s in S)}/{n}",
            "K1": {"policy_success": f"{sum(bool(p['success']) for p in P)}/{n}",
                   "only_policy_failed": k1_b, "only_script_failed": k1_c,
                   "mcnemar_exact_p": round(mcnemar_exact(k1_b, k1_c), 4),
                   "knocked_policy_script": [count(P, "knocked"), count(S, "knocked")],
                   "wrong_way_policy_script": [count(P, "wrong_way"), count(S, "wrong_way")]},
            "K2": {"policy_from_policy": f"{sum(ins_ok(r) for r in rows)}/{n}",
                   "policy_from_script": f"{sum(ins_ok(s) for s in srows)}/{n}",
                   "only_from_policy_failed": k2_b, "only_from_script_failed": k2_c,
                   "mcnemar_exact_p": round(mcnemar_exact(k2_b, k2_c), 4)},
            "K3_time": {"n": len(dt), "median_policy_minus_script_s": med(dt),
                        "win_at": -0.5},
            "K4_force": {"median_policy": fp, "median_script": fs,
                         "policy_over_script": round(fp / fs, 3) if fp and fs else None,
                         "win_at": 0.8},
            "K5_offset": {"median_policy_mm": op,
                          "median_script_mm": med([o["offset_mm"] for o in S if o["held"]]),
                          "win_at": 0.3}},
    }
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": f"the learned pick {run.name}@{a.which} (deterministic) on "
                         f"{DEV['pick']}, paired with the speed-matched script ({a.script})",
                 "git": git_head(), "run": str(run), "which": a.which,
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
