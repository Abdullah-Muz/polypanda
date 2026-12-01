"""v4.2 presentation env: its step and reset times, a judgement's (the ray cast, the render),
and the process's memory (docs/v4_2_present_env.md section 6). A random policy (PPO's start:
Gaussian actions) on the training config (judged by the proxy), from the training pool.

  MUJOCO_GL=egl uv run python probes/pp_speed.py --episodes 20 --out <json>
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from polypanda.environments.cell_present import CellPresentConfig, CellPresentEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = time.perf_counter()
    env = CellPresentEnv(CellPresentConfig())
    build = time.perf_counter() - t
    rng = np.random.default_rng(0)
    steps, t_step, t_reset, lengths, outs = 0, 0.0, 0.0, [], []
    for e in range(a.episodes):
        t = time.perf_counter()
        obs, _ = env.reset(seed=e)
        t_reset += time.perf_counter() - t
        n = 0
        while True:
            act = np.clip(rng.normal(0.0, [0.37, 0.37, 0.2, 0.37]), -1, 1)
            t = time.perf_counter()
            obs, r, term, trunc, info = env.step(act)
            t_step += time.perf_counter() - t
            n += 1
            if term or trunc:
                break
        steps += n
        lengths.append(n)
        outs.append(info["outcome"]["failure"])
    t = time.perf_counter()
    for _ in range(20):
        env.view.look(env.data, env.part)
    t_ray = (time.perf_counter() - t) / 20
    try:
        env.line.camera_image("vision")
        t = time.perf_counter()
        for _ in range(10):
            env.line.camera_image("vision")
        t_render = (time.perf_counter() - t) / 10
    except Exception as exc:  # noqa: BLE001
        t_render = repr(exc)
    res = {"build_s": round(build, 2), "episodes": a.episodes, "steps": steps,
           "step_ms": round(1000 * t_step / steps, 2),
           "reset_s": round(t_reset / a.episodes, 3),
           "steps_per_s_with_resets": round(steps / (t_step + t_reset), 1),
           "episode_steps_median": float(np.median(lengths)),
           "ray_cast_ms": round(1000 * t_ray, 2),
           "render_ms": round(1000 * t_render, 2) if isinstance(t_render, float) else t_render,
           "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 3),
           "failures": outs}
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
