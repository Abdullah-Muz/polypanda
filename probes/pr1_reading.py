"""v4.2 presentation round 1's pilot reading (docs/v4_2_present_r1.md section 3): checkpoints of
a run on TRAINING-STREAM probe episodes, paired with the env's speed-matched scripted
presentation on the same episodes. **Never an evaluation set:** the episodes are drawn by the
env's own draw_episode from the training pool (the cell's place in the hand, as evaluated), from
a probe seed that is neither a set's nor a pool's nor validation's (100000); the script refuses
those.

Each checkpoint is deterministic, in its run's env for evaluation (the run's env_config.yaml,
for_evaluation: the rendered rule with the 98 % front premise, the capture limit, the 8 s budget,
no training-only widening). Episode k: draw_episode(default_rng(seed)) in turn, its imaging noise
seeded seed * 1000 + k (as validation's FixedEpisodes).

  .venv/bin/python probes/pr1_reading.py RUN@final [RUN@450000 ...] --n 200 --seed 300000 \\
      --out <json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_SEED = 100000
BOOT_SEED = 20261204                     # (the dev evaluators' bootstrap stream)


def _sets_module():
    spec = importlib.util.spec_from_file_location(
        "make_cell_present_sets", ROOT / "scripts" / "make_cell_present_sets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_cell_present_sets"] = mod
    spec.loader.exec_module(mod)
    return mod


def check_seed(seed: int) -> None:
    sets = _sets_module()
    if seed in sets.SET_SEEDS or seed == sets.TRAINING_POOL_SEED or seed == VALIDATION_SEED:
        raise SystemExit(f"{seed} is a set's, a pool's or validation's seed: not for a probe")


def load_policy(spec: str):
    """`run@final`, `run@best` or `run@<steps>`: the deterministic policy and its run dir."""
    from stable_baselines3 import PPO
    run, which = spec.rsplit("@", 1)
    run = Path(run)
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

    return act, run


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def q3(xs) -> list[float] | None:
    xs = [x for x in xs if x is not None]
    return [round(float(np.percentile(xs, q)), 3) for q in (50, 90, 100)] if xs else None


KEYS = ("success", "failure", "time_s", "steps", "captured", "premise", "label_proxy",
        "label_render", "capture_speed", "capture_wait_s")


def row(i: int, ep: dict, out: dict, env=None) -> dict:
    """One episode's measures; with `env` (still at the episode's end, added for pilot 3,
    docs/v4_2_present_r1.md section 10) the wrist's measured end against its goal (the pose the
    script computes) and whether it ended at its joint limit."""
    v = out.get("view") or {}
    r = {"i": i, "tester": ep["handoff"]["tester"], **{k: out.get(k) for k in KEYS},
         "front": v.get("front"), "face_deg": v.get("face_deg")}
    if env is not None and getattr(env, "q_goal", None) is not None:
        lo, hi = env.wrist_bounds()
        w = float(env.data.qpos[env.arm.arm_qpos][6])
        r["wrist_end"], r["wrist_goal"] = round(w, 4), round(float(env.q_goal[6]), 4)
        r["wrist_off_deg"] = round(float(np.degrees(w - env.q_goal[6])), 2)
        r["wrist_at_limit"] = bool(min(w - lo, hi - w) < 0.01)
    return r


def actor_summary(rows: list[dict], limit: float) -> dict:
    n, ok = len(rows), [r for r in rows if r["success"]]
    fails: dict = {}
    for r in rows:
        if not r["success"]:
            fails[str(r["failure"])] = fails.get(str(r["failure"]), 0) + 1
    testers = sorted({r["tester"] for r in rows})
    caps = [r["capture_speed"] for r in rows if r["captured"] and r["capture_speed"] is not None]
    return {"success": f"{len(ok)}/{n}", "failures": fails,
            "by_tester": {t: f"{sum(bool(r['success']) for r in rows if r['tester'] == t)}/"
                             f"{sum(r['tester'] == t for r in rows)}" for t in testers},
            "captured": sum(bool(r["captured"]) for r in rows),
            "premise": sum(bool(r["premise"]) for r in rows),
            "time_s_success_p50_p90_max": q3([r["time_s"] for r in ok]),
            "capture_wait_s_success_p50_p90_max": q3([r["capture_wait_s"] for r in ok]),
            "capture_speed_mm_s_p50_p90_max": q3([1000 * c for c in caps]),
            "captures_over_limit": sum(c > limit + 1e-9 for c in caps),
            **({"wrist_off_deg_abs_p50_p90_max": q3([abs(r["wrist_off_deg"]) for r in rows]),
                "wrist_at_limit": sum(r["wrist_at_limit"] for r in rows),
                "wrist_off_deg_abs_p50_p90_max_successes":
                    q3([abs(r["wrist_off_deg"]) for r in ok])}
               if rows and "wrist_off_deg" in rows[0] else {})}


def compare(P: list[dict], S: list[dict]) -> dict:
    n = len(P)
    b = sum(not p["success"] and s["success"] for p, s in zip(P, S, strict=True))
    c = sum(p["success"] and not s["success"] for p, s in zip(P, S, strict=True))
    d = np.array([p["time_s"] - s["time_s"] for p, s in zip(P, S, strict=True)
                  if p["success"] and s["success"]])
    out = {"failures_policy": sum(not p["success"] for p in P), "n": n,
           "only_policy_failed": b, "only_script_failed": c,
           "mcnemar_exact_p": round(mcnemar_exact(b, c), 4),
           "paired_time_n": len(d)}
    if len(d):
        rng = np.random.default_rng(BOOT_SEED)
        meds = np.median(d[rng.integers(len(d), size=(10000, len(d)))], axis=1)
        out["paired_time_median_s"] = round(float(np.median(d)), 3)
        out["paired_time_ci95_s"] = [round(float(x), 3) for x in np.percentile(meds, [2.5, 97.5])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="run@final | run@best | run@<steps>")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=300000)
    ap.add_argument("--no-script", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    check_seed(a.seed)
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "src"))
    from polypanda.config import from_dict
    from polypanda.environments.cell_present import (
        CellPresentConfig,
        CellPresentEnv,
        ScriptedPresentPolicy,
    )
    from polypanda.evaluation.cell_present import run_actor

    pols = [(s, *load_policy(s)) for s in a.specs]
    runs = {str(r) for _, _, r in pols}
    if len(runs) != 1:
        raise SystemExit("one run at a time (its env for evaluation is the episodes' env)")
    run = Path(runs.pop())
    raw = yaml.safe_load((run / "env_config.yaml").read_text())
    cfg = from_dict(CellPresentConfig, raw).for_evaluation()
    assert cfg.judge == "render" and not cfg.train_stretch
    assert cfg.variation.hand_shift == 0.0 and cfg.variation.hand_tilt == 0.0
    env = CellPresentEnv(cfg)
    rng = np.random.default_rng(a.seed)
    eps = [env.draw_episode(rng) for _ in range(a.n)]
    limit = cfg.speed_limit.capture_speed
    t0 = time.time()
    result = {"what": "round 1 pilot reading on training-stream probe episodes (never a set)",
              "run": str(run), "seed": a.seed, "n": a.n, "noise": "seed * 1000 + k",
              "testers": {t: sum(e["handoff"]["tester"] == t for e in eps)
                          for t in ("TA", "TB", "TC")},
              "judge": cfg.judge, "budget_s": cfg.success.budget_s, "capture_limit": limit,
              "fast_scripts": cfg.fast_scripts, "actors": {}}
    script_rows = None
    if not a.no_script:
        pol = ScriptedPresentPolicy(env)
        script_rows = [row(k, ep, run_actor(env, pol, ep, a.seed * 1000 + k), env)
                       for k, ep in enumerate(eps)]
        result["actors"]["script"] = {"summary": actor_summary(script_rows, limit),
                                      "rows": script_rows}
        print("script", json.dumps(result["actors"]["script"]["summary"]),
              f"{time.time() - t0:.0f}s", flush=True)
    for spec, act, _ in pols:
        rows = [row(k, ep, run_actor(env, act, ep, a.seed * 1000 + k), env)
                for k, ep in enumerate(eps)]
        entry = {"summary": actor_summary(rows, limit), "rows": rows}
        if script_rows is not None:
            entry["paired_with_script"] = compare(rows, script_rows)
        result["actors"][spec.rsplit("@", 1)[1]] = entry
        print(spec, json.dumps(entry["summary"]), json.dumps(entry.get("paired_with_script")),
              f"{time.time() - t0:.0f}s", flush=True)
    result["wall_s"] = round(time.time() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1, default=float))
    env.line.close()


if __name__ == "__main__":
    main()
