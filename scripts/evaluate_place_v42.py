"""v4.2 the place skill on its sets: a locked policy (deterministic, binding) or the fair script,
each episode from its own start and noise seed, judged by the env (seated by the physical rule
and the tray camera's call, released, hand up, no neighbour knocked, tray force <= 50 N, within
15 s). docs/v4_2_targets.md section 4.1 and the place lock there.

The one-shot sets (`place_final_v1`, `place_stretch_v1`) are refused unless --one-shot is given,
only after the lock commit, and an existing output is never overwritten: each is run once.

- **The script:** evaluation/cell_place.run_script with FAIR inside CellPlaceEnv on the set's
  own env (make_cell_place_sets.config: the training distribution, or the stretch's changes) with
  the speed-matched scripts, exactly as scripts/evaluate_v42_dev_scripts.py ran it on the
  development set.
- **A policy:** its run's final checkpoint in its own run's env (env_config.yaml,
  for_evaluation), with the stretch's changes to the distribution (make_cell_place_sets.STRETCH:
  the camera on the pocket, the tray's pose, the fill) on the stretch set; stepped by
  evaluation/cell_place.run_policy, as scripts/evaluate_place_policy_dev.py did on the
  development set (the same rows on the same episodes).

Pairing the two (P1-P3) is scripts/place_v42_report.py's.

  uv run python scripts/evaluate_place_v42.py place_final_v1 --one-shot --script --out <json>
  uv run python scripts/evaluate_place_v42.py place_final_v1 --one-shot --policy <run> --out <json>
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_v42_dev_scripts import dump, git_head, q3  # noqa: E402
from make_cell_place_sets import SETS, STRETCH, config, digest_of  # noqa: E402

ONE_SHOT = ("place_final_v1", "place_stretch_v1")
POLICY_KEYS = ("success", "failure", "seated", "camera", "released", "hand_up", "time_s", "steps",
               "peak_force", "knocked")


def load_set(name: str, one_shot: bool) -> dict:
    if name not in SETS:
        raise SystemExit(f"{name}: not a place set")
    if name in ONE_SHOT and not one_shot:
        raise SystemExit(f"{name} is a one-shot set: run it only after the lock commit "
                         "(--one-shot)")
    data = json.loads((ROOT / "eval_sets" / f"{name}.json").read_text())
    if digest_of(data["episodes"]) != data["digest"]:
        raise SystemExit(f"{name}: the digest does not match its episodes")
    return data


def seat_row(seat: dict) -> dict:
    return {"seated": bool(seat["seated"]),
            **{k: round(float(seat[k]) * 1000, 2) for k in ("gap", "offset")},
            "tilt": round(float(seat["tilt"]), 2)}


def summarize(rows: list[dict], data: dict) -> dict:
    from polypanda.evaluation.cell_pick import rate
    n = len(rows)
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
    return {
        "set": data["name"], "set_digest": data["digest"], "n": n,
        "success": rate(sum(bool(r["success"]) for r in rows), n),
        "failures": fails,
        "failed_episodes": [{k: r.get(k) for k in ("i", "where", "pocket", "handoff", "tester",
                                                   "failure", "seated", "camera", "peak_force",
                                                   "time_s", "seat")}
                            for r in rows if not r["success"]],
        "by_target": {k: f"{s}/{m}" for k, (s, m) in sorted(by_target.items())},
        "time_s_p50_p90_max": {"all": q3([r["time_s"] for r in rows]),
                               "trays": q3([r["time_s"] for r in trays]),
                               "bin": q3([r["time_s"] for r in rows
                                          if r["where"] == "fail_bin"])},
        "tray_force_n_p50_p90_max": q3([r["peak_force"] for r in trays]),
        "tray_force_over_30_50": [sum(r["peak_force"] > 30 for r in trays),
                                  sum(r["peak_force"] > 50 for r in trays)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--script", action="store_true")
    who.add_argument("--policy", help="the run's directory (its final checkpoint)")
    ap.add_argument("--one-shot", action="store_true",
                    help="allow a one-shot set (final, stretch): only after the lock commit")
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check; "
                                                     "not on a one-shot set)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load_set(a.set, a.one_shot)
    if a.set in ONE_SHOT and (a.n or Path(a.out).exists()):
        raise SystemExit("a one-shot set runs whole and once: no --n, no overwriting "
                         f"{a.out}")
    import torch
    torch.set_num_threads(1)
    from polypanda.config import from_dict
    from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
    from polypanda.evaluation.cell_place import FAIR, run_policy, run_script

    if a.script:
        cfg = replace(config(a.set).for_evaluation(), fast_scripts=True)
        actor = {"script": "FAIR", "place": dict(FAIR.__dict__), "fast_scripts": True}
    else:
        from stable_baselines3 import PPO
        run = Path(a.policy)
        model = PPO.load(run / "final_model.zip", device="cpu")
        norm = pickle.load(open(run / "final_vecnormalize.pkl", "rb"))
        mean, var, eps_, clip = (norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon,
                                 norm.clip_obs)

        def act(obs):
            x = np.clip((obs - mean) / np.sqrt(var + eps_), -clip, clip).astype(np.float32)
            return model.predict(x, deterministic=True)[0]

        cfg = from_dict(CellPlaceConfig,
                        yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
        if data["stretch"]:
            cfg = replace(cfg, variation=replace(cfg.variation, **STRETCH))
        actor = {"policy": str(run), "which": "final", "deterministic": True,
                 "stretch_applied": bool(data["stretch"])}
    env = CellPlaceEnv(cfg)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        env.reset(seed=ep["noise_seed"], options={"episode": ep})
        if a.script:
            out = run_script(env, FAIR)
            s = out.pop("script")
            extra = {"retries": s.get("retries"), "stops": s.get("stops"),
                     "released_by_slot": s.get("released_by_slot")}
        else:
            out = run_policy(env, act)
            extra = {}
        rows.append({"i": i, "where": ep["target"]["where"], "pocket": ep["target"]["pocket"],
                     "handoff": ep["handoff"]["i"], "tester": ep["handoff"]["tester"],
                     "neighbours": len(ep["neighbours"]),
                     **{k: out.get(k) for k in POLICY_KEYS}, "seat": seat_row(env.seat()),
                     **extra})
        r = rows[-1]
        print(i, r["where"], r["pocket"], r["success"], r["failure"], r["time_s"],
              r["peak_force"], f"{time.time() - t0:.0f}s", flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})
    summary = summarize(rows, data)
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": f"the place on {a.set}", "actor": actor, "git": git_head(),
                 "one_shot": a.set in ONE_SHOT, "wall_s": round(time.time() - t0),
                 "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
