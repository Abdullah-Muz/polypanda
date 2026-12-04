"""DIAGNOSTIC (not a result): step-by-step traces of place policies on chosen place_dev_v1
episodes (docs/v4_2_place_r2.md section 8), deterministic, each in its run's env, as
scripts/evaluate_place_policy_dev.py runs them. Per step: the module against its pocket in the
true tray's frame (x, y, gap mm; tilt deg), released or not, the policy's action.
usage: uv run python probes/pr2_dev_trace.py --runs <run_dir>... --eps 34 86 --out <json>"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_v42_dev_scripts import DEV, load_dev  # noqa: E402

from polypanda.config import from_dict  # noqa: E402
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--eps", nargs="+", type=int, required=True)
p.add_argument("--out", required=True)
p.add_argument("--threads", type=int, default=1)    # the evaluator's 1
# evaluation/cell_place.run_policy starts from a second observation after the reset's (each
# observation draws the force sensor's noise from the env's rng): its noise stream
p.add_argument("--as-run-policy", action="store_true")
a = p.parse_args()
torch.set_num_threads(a.threads)
episodes = load_dev(DEV["place"])["episodes"]
out = {}
for run in map(Path, a.runs):
    model = PPO.load(run / "final_model.zip", device="cpu")
    norm = pickle.load(open(run / "final_vecnormalize.pkl", "rb"))
    m, v, e, c = norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon, norm.clip_obs
    env = CellPlaceEnv(from_dict(CellPlaceConfig, yaml.safe_load(
        (run / "env_config.yaml").read_text())).for_evaluation())
    for i in a.eps:
        ep = episodes[i]
        obs, _ = env.reset(seed=ep["noise_seed"], options={"episode": ep})
        if a.as_run_policy:
            obs = env.observation()
        steps, done, info = [], False, {}
        while not done:
            x = np.clip((obs - m) / np.sqrt(v + e), -c, c).astype(np.float32)
            act = model.predict(x, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(act)
            s = env.seat()
            steps.append({"k": len(steps), "x": round(float(s["xy"][0]) * 1000, 2),
                          "y": round(float(s["xy"][1]) * 1000, 2),
                          "gap": round(s["gap"] * 1000, 2), "tilt": round(s["tilt"], 2),
                          "released": bool(env.released),
                          # the interlock's view: the module's bottom believed over the floor
                          "bgap": (round((float(env.believed_part()[2])
                                          - float(env.part.half_size[2])
                                          - env.cell_cfg.tray_floor_top) * 1000, 2)
                                   if env.where != "fail_bin" else None),
                          "a": [round(float(z), 3) for z in act]})
            done = term or trunc
        o = info.get("outcome") or env.outcome()
        out[f"{run.name}:{i}"] = {"success": o["success"], "failure": o["failure"],
                                  "where": ep["target"]["where"],
                                  "pocket": ep["target"]["pocket"], "steps": steps}
        print(run.name, i, o["success"], o["failure"], flush=True)
Path(a.out).write_text(json.dumps(out))
