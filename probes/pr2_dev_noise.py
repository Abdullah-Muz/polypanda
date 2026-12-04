"""DIAGNOSTIC (not a result): a place policy on place_dev_v1's episodes with other noise draws
(docs/v4_2_place_r2.md section 8). The same starts (hand-off, target, tray, neighbours) as
scripts/evaluate_place_policy_dev.py, run the same way (evaluation/cell_place.run_policy,
deterministic, 1 thread), but each episode's reset seed shifted (noise_seed + 1000003 * shift):
the force sensor's and the other per-step noise drawn anew. Outcomes on the trays turned out to
depend on that draw for seed 0, so one pass of 312 is one sample of it.
usage: uv run python probes/pr2_dev_noise.py <run_dir> --shifts 1 2 --out <json>"""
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
from polypanda.evaluation.cell_place import run_policy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--shifts", nargs="+", type=int, required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(1)
run = Path(a.run)
model = PPO.load(run / "final_model.zip", device="cpu")
norm = pickle.load(open(run / "final_vecnormalize.pkl", "rb"))
m, v, e, c = norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon, norm.clip_obs


def act(obs):
    x = np.clip((obs - m) / np.sqrt(v + e), -c, c).astype(np.float32)
    return model.predict(x, deterministic=True)[0]


env = CellPlaceEnv(from_dict(CellPlaceConfig, yaml.safe_load(
    (run / "env_config.yaml").read_text())).for_evaluation())
episodes = load_dev(DEV["place"])["episodes"]
rows = []
for shift in a.shifts:
    for i, ep in enumerate(episodes):
        env.reset(seed=int(ep["noise_seed"]) + 1000003 * shift, options={"episode": ep})
        o = run_policy(env, act)
        s = env.seat()
        rows.append({"shift": shift, "i": i, "where": ep["target"]["where"],
                     "pocket": ep["target"]["pocket"], "success": bool(o["success"]),
                     "failure": o["failure"], "time_s": o["time_s"],
                     "peak_force": o["peak_force"], "gap_mm": round(s["gap"] * 1000, 2),
                     "offset_mm": round(s["offset"] * 1000, 2), "tilt": round(s["tilt"], 2)})
        if not o["success"]:
            print(json.dumps(rows[-1]), flush=True)
    ok = sum(r["success"] for r in rows if r["shift"] == shift)
    print("SHIFT", shift, f"{ok}/{len(episodes)}", flush=True)
Path(a.out).write_text(json.dumps(rows))
