"""DIAGNOSTIC: a checkpoint's deterministic bin episodes, step by step: the module's height over
the bin's walls, whether the interlock allows a release, the policy's mean release action.
usage: uv run python probes/pr1_bin_trace.py <run_dir> <steps> [--n 4]"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from polypanda.config import from_dict
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("which")
p.add_argument("--n", type=int, default=4)
args = p.parse_args()
run = Path(args.run)
model = PPO.load(run / "checkpoints" / f"model_{args.which}_steps.zip", device="cpu")
venv = pickle.load(open(run / "checkpoints" / f"model_vecnormalize_{args.which}_steps.pkl", "rb"))
mean, var, eps, clip = venv.obs_rms.mean, venv.obs_rms.var, venv.epsilon, venv.clip_obs
env = CellPlaceEnv(from_dict(CellPlaceConfig, yaml.safe_load(
    (run / "env_config.yaml").read_text())).for_evaluation())
for i in range(args.n):
    obs, _ = env.reset(seed=720000 + i, options={"where": "fail_bin"})
    rim = env.rim_height()
    rows, done = [], False
    while not done:
        x = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        with torch.no_grad():
            mu = model.policy.get_distribution(torch.as_tensor(x[None])).distribution.mean.numpy()[0]
        b = env.believed_part()
        h = b[2] - float(env.part.half_size[2]) - rim
        rows.append((len(rows), round(h * 1000), env.release_allowed(), round(float(mu[2]), 2),
                     round(float(mu[4]), 2)))
        obs, r, term, trunc, info = env.step(np.clip(mu, -1, 1))
        done = term or trunc
    allowed = [r for r in rows if r[2]]
    print(f"ep {i}: rim {rim:.3f} m; success {info['is_success']}; steps {len(rows)}; "
          f"allowed steps {len(allowed)}; release mean when allowed: "
          f"{np.round(np.percentile([r[4] for r in allowed], [0, 50, 100]), 2) if allowed else None}")
    for r in rows[::10]:
        print("   k={} h={}mm allowed={} dz={:.2f} rel={:.2f}".format(*r))
