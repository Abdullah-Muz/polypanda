"""v4.2 presentation round 1's pilot 2 diagnosis (docs/v4_2_present_r1.md section 8): at the
step a checkpoint's capture request passes the interlock, how far the arm's command (the action
layer's base swing) leads the measured base joint, the hand's speed, the wrist's command against
its goal; and the capture's outcome. TRAINING-STREAM starts only (never a set).

  .venv/bin/python probes/pr1_lead.py RUN@final --n 6 --seed 350000 --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from pr1_reading import check_seed, load_policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=350000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    check_seed(a.seed)
    import torch
    torch.set_num_threads(1)
    from polypanda.config import from_dict
    from polypanda.control.cell_actors import hand_speed
    from polypanda.environments.cell_present import CellPresentConfig, CellPresentEnv
    act, run = load_policy(a.spec)
    cfg = from_dict(CellPresentConfig,
                    yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    env = CellPresentEnv(cfg)
    rng = np.random.default_rng(a.seed)
    rows = []
    for k in range(a.n):
        ep = env.draw_episode(rng)
        obs, _ = env.reset(seed=a.seed * 1000 + k, options={"episode": ep})
        lead_max, at = 0.0, None
        while True:
            x = act(obs)
            q = env.data.qpos[env.arm.arm_qpos]
            lead_max = max(lead_max, abs(env.swing - float(q[0])))
            if x[3] > 0 and env.capture_allowed() and at is None:
                at = {"step": env.steps + 1, "base_commanded": round(env.swing, 3),
                      "base_measured": round(float(q[0]), 3),
                      "lead_rad": round(env.swing - float(q[0]), 3),
                      "hand_speed": round(float(hand_speed(env.ctl)), 3),
                      "wrist_commanded": round(env.wrist, 3),
                      "wrist_goal": round(float(env.q_goal[6]), 3)}
            obs, _, term, trunc, info = env.step(x)
            if term or trunc:
                break
        o = info["outcome"]
        rows.append({"k": k, "tester": ep["handoff"]["tester"], "failure": o["failure"],
                     "time_s": o["time_s"], "capture_speed": o["capture_speed"],
                     "capture_wait_s": o["capture_wait_s"], "lead_max_rad": round(lead_max, 3),
                     "at_capture": at})
        print(rows[-1], flush=True)
    Path(a.out).write_text(json.dumps({"spec": a.spec, "rows": rows}, indent=1))
    env.line.close()


if __name__ == "__main__":
    main()
