"""v4.2 presentation round 1's pilot 2 diagnosis (docs/v4_2_present_r1.md section 8): the
policy's Gaussian mean BEFORE the action space's clip, per action [swing, wrist, height, capture],
and its standard deviation, along deterministic episodes on TRAINING-STREAM starts (never a set):
whether a joint's mean sits beyond the clip at +-1, where every sampled action clips to the same
value and the policy gradient no longer sees the mean move.

  .venv/bin/python probes/pr1_actions.py RUN@50000 RUN@final --n 3 --seed 340000 --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from pr1_reading import check_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=340000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    check_seed(a.seed)
    import pickle

    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    from polypanda.config import from_dict
    from polypanda.environments.cell_present import CellPresentConfig, CellPresentEnv
    out = {}
    for spec in a.specs:
        run, which = spec.rsplit("@", 1)
        run = Path(run)
        if which in ("final", "best"):
            mz, vn = run / f"{which}_model.zip", run / f"{which}_vecnormalize.pkl"
        else:
            mz = run / "checkpoints" / f"model_{which}_steps.zip"
            vn = run / "checkpoints" / f"model_vecnormalize_{which}_steps.pkl"
        model = PPO.load(mz, device="cpu")
        norm = pickle.load(open(vn, "rb"))
        m, v, e_, clip = norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon, norm.clip_obs
        cfg = from_dict(CellPresentConfig,
                        yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
        env = CellPresentEnv(cfg)
        rng = np.random.default_rng(a.seed)
        rows = []
        std = None
        for k in range(a.n):
            ep = env.draw_episode(rng)
            obs, _ = env.reset(seed=a.seed * 1000 + k, options={"episode": ep})
            means = []
            while True:
                x = np.clip((obs - m) / np.sqrt(v + e_), -clip, clip).astype(np.float32)
                with torch.no_grad():
                    dist = model.policy.get_distribution(torch.as_tensor(x[None]))
                mu = dist.distribution.mean.numpy()[0]
                std = dist.distribution.stddev.numpy()[0]
                means.append(mu)
                obs, _, term, trunc, info = env.step(np.clip(mu, -1, 1))
                if term or trunc:
                    break
            mu = np.array(means)
            o = info["outcome"]
            rows.append({"k": k, "tester": ep["handoff"]["tester"], "failure": o["failure"],
                         "steps": len(mu), "wrist_end": round(env.wrist, 3),
                         "wrist_goal": round(float(env.q_goal[6]), 3),
                         "mean_min": [round(float(x), 2) for x in mu.min(0)],
                         "mean_max": [round(float(x), 2) for x in mu.max(0)],
                         "beyond_clip_share": [round(float(x), 3) for x in
                                               (np.abs(mu) > 1).mean(0)],
                         "wrist_mean_every_10": [round(float(x), 2) for x in mu[::10, 1]]})
            print(spec, rows[-1], flush=True)
        out[spec] = {"std": [round(float(x), 3) for x in std], "episodes": rows}
        env.line.close()
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
