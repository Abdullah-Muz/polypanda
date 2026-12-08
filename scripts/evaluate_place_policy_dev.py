"""v4.2: a learned place policy on the place's DEVELOPMENT set, paired with the fair script
(the user, 2026-12-04, after round 2: docs/v4_2_place_r2.md section 7).

**The development set only** (`place_dev_v1`, through evaluate_v42_dev_scripts.load_dev, which
refuses the final and stretch sets). Each episode from its own start and noise seed, as the
script's run (results/v4/v42_sets/place_dev.json); the policy deterministic, in its own run's env
(the run's env_config.yaml, for_evaluation: the episode is explicit, so the training pool and the
target weights do not enter). Judged by the env, as the script: seated by the physical rule and
the camera's call, released, hand up, no neighbour knocked, tray force <= 50 N, within 15 s.

Paired with the script on the same episodes, as the targets (docs/v4_2_targets.md section 4.1):
P1 the failures (and McNemar's exact test on the discordant episodes), P2 the paired median of
the time, P3 the trays' p90 force.

  uv run python scripts/evaluate_place_policy_dev.py <run_dir> --out <json> [--n 10]
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from math import comb
from pathlib import Path

import numpy as np
import yaml
from evaluate_v42_dev_scripts import DEV, ROOT, dump, git_head, load_dev, q3

SCRIPT = ROOT / "results" / "v4" / "v42_sets" / "place_dev.json"
KEYS = ("success", "failure", "seated", "camera", "released", "hand_up", "time_s", "steps",
        "peak_force", "knocked")


def seat_row(seat: dict) -> dict:
    """The end state's scalars (mm, degrees as the env gives them)."""
    return {"seated": bool(seat["seated"]),
            **{k: round(float(seat[k]) * 1000, 2) for k in ("gap", "offset")},
            "tilt": round(float(seat["tilt"]), 2)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p on the discordant pairs (b: only the policy failed, c: only the
    script failed)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--which", default="final")
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from stable_baselines3 import PPO

    from polypanda.config import from_dict
    from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
    from polypanda.evaluation.cell_pick import rate
    from polypanda.evaluation.cell_place import run_policy
    torch.set_num_threads(1)

    run = Path(a.run)
    if a.which == "final":
        mz, vn = run / "final_model.zip", run / "final_vecnormalize.pkl"
    else:
        mz = run / "checkpoints" / f"model_{a.which}_steps.zip"
        vn = run / "checkpoints" / f"model_vecnormalize_{a.which}_steps.pkl"
    model = PPO.load(mz, device="cpu")
    norm = pickle.load(open(vn, "rb"))
    mean, var, eps_, clip = norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon, norm.clip_obs

    def act(obs):
        x = np.clip((obs - mean) / np.sqrt(var + eps_), -clip, clip).astype(np.float32)
        return model.predict(x, deterministic=True)[0]

    data = load_dev(DEV["place"])
    script = json.loads(SCRIPT.read_text())
    if script["summary"]["set_digest"] != data["digest"]:
        raise ValueError("the script's run is not on this set")
    cfg = from_dict(CellPlaceConfig,
                    yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    env = CellPlaceEnv(cfg)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        env.reset(seed=ep["noise_seed"], options={"episode": ep})
        out = run_policy(env, act)
        rows.append({"i": i, "where": ep["target"]["where"], "pocket": ep["target"]["pocket"],
                     "handoff": ep["handoff"]["i"], "tester": ep["handoff"]["tester"],
                     **{k: out.get(k) for k in KEYS}, "seat": seat_row(env.seat())})
        r = rows[-1]
        print(i, r["where"], r["pocket"], r["success"], r["failure"], r["time_s"],
              r["peak_force"], f"{time.time() - t0:.0f}s", flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})

    n = len(rows)
    srows = script["rows"][:n]
    trays = [r for r in rows if r["where"] != "fail_bin"]
    fails: dict = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    by_target: dict = {}
    for r in rows:
        key = f"{r['where']}:{r['pocket']}" if r["pocket"] is not None else r["where"]
        k, m = by_target.get(key, (0, 0))
        by_target[key] = (k + bool(r["success"]), m + 1)
    only_policy = sum(not p["success"] and s["success"] for p, s in zip(rows, srows, strict=True))
    only_script = sum(p["success"] and not s["success"] for p, s in zip(rows, srows, strict=True))

    def paired_time(where=None):
        d = [p["time_s"] - s["time_s"] for p, s in zip(rows, srows, strict=True)
             if p["success"] and s["success"]
             and (where is None or (p["where"] == "fail_bin") == (where == "bin"))]
        return {"n": len(d), "median_policy_minus_script_s":
                round(float(np.median(d)), 3) if d else None}

    p90 = lambda xs: float(np.percentile(xs, 90)) if xs else None  # noqa: E731
    pf = p90([r["peak_force"] for r in trays])
    sf = p90([s["peak_force"] for s in srows if s["where"] != "fail_bin"])
    summary = {
        "set": DEV["place"], "set_digest": data["digest"], "n": n,
        "success": rate(sum(bool(r["success"]) for r in rows), n),
        "failures": fails,
        "failed_episodes": [{k: r[k] for k in ("i", "where", "pocket", "handoff", "tester",
                                               "failure", "seated", "camera", "peak_force",
                                               "time_s")} | {"seat": r["seat"]}
                            for r in rows if not r["success"]],
        "by_target": {k: f"{s}/{m}" for k, (s, m) in sorted(by_target.items())},
        "time_s_p50_p90_max": {"all": q3([r["time_s"] for r in rows]),
                               "trays": q3([r["time_s"] for r in trays]),
                               "bin": q3([r["time_s"] for r in rows
                                          if r["where"] == "fail_bin"])},
        "tray_force_n_p50_p90_max": q3([r["peak_force"] for r in trays]),
        "tray_force_over_30_50": [sum(r["peak_force"] > 30 for r in trays),
                                  sum(r["peak_force"] > 50 for r in trays)],
        "paired_with_script": {
            "script_success": f"{sum(bool(s['success']) for s in srows)}/{n}",
            "P1_only_policy_failed": only_policy, "P1_only_script_failed": only_script,
            "P1_mcnemar_exact_p": round(mcnemar_exact(only_policy, only_script), 4),
            "P2_time": {"all": paired_time(), "trays": paired_time("trays"),
                        "bin": paired_time("bin")},
            "P3_tray_force_p90": {"policy": round(pf, 2) if pf is not None else None,
                                  "script": round(sf, 2) if sf is not None else None,
                                  "policy_over_script":
                                      round(pf / sf, 3) if pf and sf else None}},
    }
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": f"the learned place {run.name}@{a.which} (deterministic) on "
                         f"{DEV['place']}, paired with the fair script ({SCRIPT.name})",
                 "git": git_head(), "run": str(run), "which": a.which,
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
