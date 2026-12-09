"""v4.2 unload round 2: why the pilot's curriculum stalled (docs/v4_2_unload_r2.md section 4).
Not an evaluation set: training-stream draws (`env.reset(seed=s)`, s = 760000 + k), the run's env
for evaluation (the cell's camera, no curriculum draw), the policy deterministic, each episode
started at a fixed height by the curriculum's own start (`start_height`; "carry" the evaluated
start). Round 2's two env changes are switched apart, so each one's share shows:
- `eval`: the env as evaluated (the stillness rule on, the hover starts at the commanded yaw);
- `nostill`: the stillness rule off (action.grip_speed None);
- `turn`: the hover starts part-turned, as in training (train_hover_turn);
- `turn_nostill`: both;
- `still`, `turn_still`: the stillness rule put on (for another round's env, e.g. round 1's).
Per episode: the outcome (success, failure, grip closes, refusals for motion and for height,
grasps, misses, steps, nest force), the steps the TCP spent in the grip window before a grasp,
its lowest speed there (mm/s), and the wrist's yaw error from the commanded yaw at the start and
at the first grasp cycle (deg).

`--stochastic` samples the policy's actions as training does (its exploration noise), instead of
the deterministic mean.

  .venv/bin/python probes/ur2_diag.py <run>@<which> --variants eval,nostill,turn \\
      --heights 0,10,25,50,carry --n 20 [--tester TB] [--stochastic] --out <json>
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unload_policy_dev import load_policy  # noqa: E402
from evaluate_v42_dev_scripts import dump, git_head  # noqa: E402

SEED0 = 760000
VARIANTS = ("eval", "nostill", "turn", "turn_nostill", "still", "turn_still")
GRIP_SPEED = 0.015          # round 2's stillness rule (configs/cell_unload_r2.yaml)


def variant_cfg(cfg, v: str):
    if v not in VARIANTS:
        raise ValueError(v)
    if "nostill" in v:
        cfg = replace(cfg, action=replace(cfg.action, grip_speed=None))
    elif "still" in v:      # (round 2's rule put on another round's env, e.g. round 1's)
        cfg = replace(cfg, action=replace(cfg.action, grip_speed=GRIP_SPEED))
    if v.startswith("turn"):
        cfg = replace(cfg, train_hover_turn=True)
    return cfg


def sampled(run: Path, which: str):
    """The run's policy with its actions sampled as in training (torch seeded once, 0), the
    observation normalised as load_policy does."""
    import pickle

    import torch
    from stable_baselines3 import PPO
    torch.manual_seed(0)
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
        return model.predict(x, deterministic=False)[0]

    return act


def episode(env, act, seed: int, h, tester=None) -> dict:
    opts = {} if h is None else {"start_height": h}
    if tester:
        opts["tester"] = tester
    obs, _ = env.reset(seed=seed, options=opts)
    c = env.config.action
    yaw0 = float(np.degrees(env.hand_yaw() - env.yaw_cmd))
    in_win, v_min, yaw_grip, v_refused = 0, np.inf, None, []
    while True:
        v = env.tcp_speed()
        if not env.held:
            dz = float(env.data.site_xpos[env.arm.tcp_site][2] - env.origin[2])
            if c.grip_low <= dz <= c.grip_high:
                in_win += 1
                v_min = min(v_min, v)
        closes, moving = env.stats["grip_closes"], env.stats["grip_moving"]
        obs, _, term, trunc, info = env.step(act(obs))
        if yaw_grip is None and env.stats["grip_closes"] > closes:
            yaw_grip = round(float(np.degrees(env.hand_yaw() - env.yaw_cmd)), 1)
        if env.stats["grip_moving"] > moving:
            v_refused.append(v * 1000)
        if term or trunc:
            break
    out = info.get("outcome") or env.outcome()
    return {"success": out["success"], "failure": out["failure"], "steps": out["steps"],
            "tester": env.tester, "grip_closes": out["grip_closes"],
            "grip_moving": out.get("grip_moving"), "grip_blocked": out.get("grip_blocked"),
            "grasps": out["grasps"], "missed": out["missed"], "peak_force": out["peak_force"],
            "steps_in_grip_window": in_win,
            "min_speed_in_window_mm_s": None if v_min == np.inf else round(v_min * 1000, 1),
            "speed_at_refusals_mm_s_median": (round(float(np.median(v_refused)), 1)
                                              if v_refused else None),
            "yaw_err_start_deg": round(yaw0, 1), "yaw_err_first_grip_deg": yaw_grip}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="<run>@<which>")
    ap.add_argument("--variants", default="eval,nostill,turn")
    ap.add_argument("--heights", default="0,10,25,50,carry")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tester", default=None)
    ap.add_argument("--stochastic", action="store_true",
                    help="sample the policy's actions as in training (seeded), not its mean")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    torch.set_num_threads(1)
    run, _, which = a.spec.partition("@")
    run = Path(run)
    base = from_dict(CellUnloadConfig,
                     yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    act = (sampled if a.stochastic else load_policy)(run, which or "final")
    heights = tuple(None if x == "carry" else float(x) / 1000 for x in a.heights.split(","))
    res: dict = {}
    for v in a.variants.split(","):
        env = CellUnloadEnv(variant_cfg(base, v))
        res[v] = {}
        for h in heights:
            rows = [episode(env, act, SEED0 + k, h, a.tester) for k in range(a.n)]
            fails: dict = {}
            for r in rows:
                if r["failure"]:
                    fails[r["failure"]] = fails.get(r["failure"], 0) + 1

            def med(k, rows=rows):
                xs = [r[k] for r in rows if r[k] is not None]
                return round(float(np.median(xs)), 1) if xs else None

            key = "carry" if h is None else f"{h * 1000:g}mm"
            res[v][key] = {
                "success": sum(r["success"] for r in rows), "n": a.n, "failures": fails,
                "by_tester": {t: f"{sum(r['success'] for r in rows if r['tester'] == t)}/"
                                 f"{sum(r['tester'] == t for r in rows)}"
                              for t in sorted({r["tester"] for r in rows})},
                "episodes_with_a_grasp": sum(r["grasps"] > 0 for r in rows),
                "episodes_refused_moving": sum(bool(r["grip_moving"]) for r in rows),
                "refused_moving_median": med("grip_moving"),
                "speed_at_refusals_mm_s_median": med("speed_at_refusals_mm_s_median"),
                "grip_closes_median": med("grip_closes"),
                "steps_in_grip_window_median": med("steps_in_grip_window"),
                "min_speed_in_window_mm_s_median": med("min_speed_in_window_mm_s"),
                "yaw_err_first_grip_deg_median_abs": (
                    round(float(np.median([abs(r["yaw_err_first_grip_deg"]) for r in rows
                                           if r["yaw_err_first_grip_deg"] is not None])), 1)
                    if any(r["yaw_err_first_grip_deg"] is not None for r in rows) else None),
                "rows": rows}
            s = res[v][key]
            print(v, key, f"{s['success']}/{a.n}", fails, "grasped", s["episodes_with_a_grasp"],
                  "refused", s["episodes_refused_moving"], s["refused_moving_median"],
                  "v@refused", s["speed_at_refusals_mm_s_median"],
                  "closes", s["grip_closes_median"], "inwin", s["steps_in_grip_window_median"],
                  "vmin", s["min_speed_in_window_mm_s_median"], "yaw@grip",
                  s["yaw_err_first_grip_deg_median_abs"], flush=True)
        env.close()
    dump(a.out, {"what": f"{a.spec}: round 2's env changes switched apart, from the curriculum's "
                         f"start heights (training-stream reset seeds {SEED0}+, not an evaluation "
                         "set)", "git": git_head(), "n": a.n, "tester": a.tester,
                 "stochastic": a.stochastic, "results": res})


if __name__ == "__main__":
    main()
