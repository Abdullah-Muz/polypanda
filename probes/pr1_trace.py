"""v4.2 presentation round 1 pilot's diagnosis (docs/v4_2_present_r1.md section 5): a checkpoint
and the env's speed-matched script traced on a few TRAINING-STREAM episodes (never a set): the
commanded base swing against its limit, the module's true bearing off the station's (the reward's
swing term), the front's yaw, the believed layout in the window (the interlock's), capture
requests and the potential, every few steps.

  .venv/bin/python probes/pr1_trace.py RUN@200000 --n 4 --seed 310000 --every 8 --out <json>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from pr1_reading import check_seed, load_policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=310000)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--train", action="store_true", help="the run's training env (proxy judge)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    check_seed(a.seed)
    import torch
    torch.set_num_threads(1)
    from polypanda.config import from_dict
    from polypanda.environments.cell_present import (
        BASE_LIMIT,
        CellPresentConfig,
        CellPresentEnv,
        ScriptedPresentPolicy,
    )
    act, run = load_policy(a.spec)
    cfg = from_dict(CellPresentConfig, yaml.safe_load((run / "env_config.yaml").read_text()))
    if not a.train:
        cfg = cfg.for_evaluation()
    env = CellPresentEnv(cfg)
    rng = np.random.default_rng(a.seed)
    eps = [env.draw_episode(rng) for _ in range(a.n)]
    out, t0 = {"spec": a.spec, "base_limit": BASE_LIMIT, "episodes": []}, time.time()
    for k, ep in enumerate(eps):
        for who, pol in (("script", ScriptedPresentPolicy(env)), ("policy", act)):
            obs, _ = env.reset(seed=a.seed * 1000 + k, options={"episode": ep})
            sw0, turn0, uv0 = env.true_view()
            tr = [{"step": 0, "base": round(env.swing, 3), "swing_off": round(sw0, 3),
                   "turn": round(turn0, 3), "phi": round(env._phi, 3)}]
            ret, info = 0.0, {}
            while True:
                x = pol(obs)
                obs, r, term, trunc, info = env.step(x)
                ret += r
                if env.steps % a.every == 0 or term or trunc:
                    sw, turn, uv = env.true_view()
                    _, buv = env.believed_view(commanded=True)
                    tr.append({"step": env.steps, "a": [round(float(v), 2) for v in x],
                               "base": round(env.swing, 3), "wrist": round(env.wrist, 3),
                               "swing_off": round(sw, 3), "turn": round(turn, 3),
                               "uv_true": [round(float(v), 2) for v in uv],
                               "uv_believed": [round(float(v), 2) for v in buv],
                               "phi": round(env._phi, 3),
                               "blocked": env.stats["capture_blocked"]})
                if term or trunc:
                    break
            o = info["outcome"]
            out["episodes"].append({"k": k, "who": who, "tester": ep["handoff"]["tester"],
                                    "success": o["success"], "failure": o["failure"],
                                    "time_s": o["time_s"], "return": round(ret, 3),
                                    "trace": tr})
            print(k, who, ep["handoff"]["tester"], o["success"], o["failure"], o["time_s"],
                  round(ret, 2), "base", tr[0]["base"], "->", tr[-1]["base"], "swing_off",
                  tr[0]["swing_off"], "->", tr[-1]["swing_off"], f"{time.time() - t0:.0f}s",
                  flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    env.line.close()


if __name__ == "__main__":
    main()
