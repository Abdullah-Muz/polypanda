"""v4.2 unload round 2: how fast the hand moves when the fingers close (docs/v4_2_unload_r2.md
section 2), for the speed-matched scripted unload and for a learned unload. Not an evaluation
set: the env's own training-stream draw (`env.reset(seed=s)`, s = SEED0 + k), from the carry
start (no curriculum).

Per episode: the step the grip cycle starts (the "close the gripper" action taken), the TCP's
linear speed then (mm/s; MuJoCo's site velocity, what the Panda's joint encoders give through
its Jacobian) and the most during the 0.6 s cycle (until held or missed); the TCP's height over
the grip point then; the episode's peak nest force (2 ms) and the step it came at, and whether
that was inside the grip cycle; the outcome.

  .venv/bin/python probes/ur2_grip_speed.py script|<run>@<which> --camera cell|train --n 300 \\
      --out <json>
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unload_policy_dev import load_policy  # noqa: E402
from evaluate_v42_dev_scripts import dump, git_head, q3  # noqa: E402

SEED0 = 800000


def tcp_speed(env) -> float:
    v = np.zeros(6)
    mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_SITE, env.arm.tcp_site, v, 0)
    return float(np.linalg.norm(v[3:]))


def episode(env, act, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    speeds, forces, closes = [], [], []
    tcp = env.arm.tcp_site
    k0 = dz0 = None
    while True:
        speeds.append(tcp_speed(env))
        dz = float(env.data.site_xpos[tcp][2] - env.origin[2])
        before = env.stats["grip_closes"]
        obs, _, term, trunc, info = env.step(act(obs))
        forces.append(float(info.get("nest_force", 0.0)))
        if env.stats["grip_closes"] > before and k0 is None:
            k0, dz0 = len(speeds) - 1, dz
        closes.append(env.stats["grip_closes"])
        if term or trunc:
            break
    out = info.get("outcome") or env.outcome()
    grip_steps = env.ctl.config.grip_steps
    kp = int(np.argmax(forces))
    row = {"success": out["success"], "failure": out["failure"], "tester": env.tester,
           "steps": out["steps"], "time_s": out["time_s"],
           "peak_force": out["peak_force"], "peak_step": kp, "grip_step": k0}
    if k0 is not None:
        cyc = speeds[k0:k0 + grip_steps + 1]
        row.update({"speed_at_grip_mm_s": round(speeds[k0] * 1000, 2),
                    "speed_max_in_cycle_mm_s": round(max(cyc) * 1000, 2),
                    "dz_at_grip_mm": round(dz0 * 1000, 2),
                    "peak_in_cycle": k0 <= kp <= k0 + grip_steps,
                    "cycle_peak_force": round(max(forces[k0:k0 + grip_steps + 1]), 3),
                    "pre_grip_peak_force": round(max(forces[:k0], default=0.0), 3)})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("who", help="'script' or <run>@<which>")
    ap.add_argument("--camera", choices=("cell", "train"), default="cell",
                    help="cell: the evaluated camera; train: round 1's training-only stretch")
    ap.add_argument("--env", default=str(ROOT / "configs" / "cell_unload_r1.yaml"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import yaml

    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    torch.set_num_threads(1)
    if a.who == "script":
        cfg = CellUnloadConfig.from_yaml(a.env)
    else:
        run, _, which = a.who.partition("@")
        cfg = from_dict(CellUnloadConfig,
                        yaml.safe_load((Path(run) / "env_config.yaml").read_text()))
    ev = cfg.for_evaluation()
    if a.camera == "train":
        ev = replace(ev, train_stretch_camera=cfg.train_stretch_camera)
    env = CellUnloadEnv(ev)
    act = env.standin_policy if a.who == "script" else load_policy(Path(run), which or "final")
    rows = []
    for k in range(a.n):
        rows.append(episode(env, act, SEED0 + k))
        r = rows[-1]
        print(k, r["tester"], r["success"], r["failure"], r.get("speed_at_grip_mm_s"),
              r.get("speed_max_in_cycle_mm_s"), r.get("dz_at_grip_mm"), r["peak_force"],
              r.get("peak_in_cycle"), flush=True)
    env.close()
    g = [r for r in rows if r["grip_step"] is not None]
    over = [r for r in g if r["peak_force"] > 50]
    summary = {
        "n": len(rows), "gripped": len(g),
        "success": sum(r["success"] for r in rows),
        "failures": {f: sum(r["failure"] == f for r in rows)
                     for f in sorted({r["failure"] for r in rows if r["failure"]})},
        "speed_at_grip_mm_s_p50_p90_max": q3([r["speed_at_grip_mm_s"] for r in g]),
        "speed_at_grip_mm_s_p99": (round(float(np.percentile(
            [r["speed_at_grip_mm_s"] for r in g], 99)), 2) if g else None),
        "speed_max_in_cycle_mm_s_p50_p90_max": q3([r["speed_max_in_cycle_mm_s"] for r in g]),
        "dz_at_grip_mm_p50_p90_max": q3([r["dz_at_grip_mm"] for r in g]),
        "peak_force_p50_p90_max": q3([r["peak_force"] for r in rows]),
        "peak_in_cycle": sum(bool(r["peak_in_cycle"]) for r in g),
        "over_50N": len(over),
        "over_50N_speed_at_grip_mm_s": [r["speed_at_grip_mm_s"] for r in over],
        "over_50N_peak_in_cycle": sum(bool(r["peak_in_cycle"]) for r in over),
        "over_30N_speed_at_grip_mm_s": [r["speed_at_grip_mm_s"] for r in g
                                        if r["peak_force"] > 30],
    }
    print(summary, flush=True)
    dump(a.out, {"what": f"{a.who}: the hand's speed at the grip, training-stream reset seeds "
                         f"{SEED0}+ (not an evaluation set), camera {a.camera}",
                 "git": git_head(), "env": a.env, "summary": summary, "rows": rows})


if __name__ == "__main__":
    main()
