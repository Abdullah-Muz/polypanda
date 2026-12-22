"""v4.2 presentation env: how fast any presentation could be under the shared limits (docs/
v4_2_present_env.md section 9.8), against the speed-matched script's move. For the first
hand-offs of the training pool (a training stream): the move the script makes (the base swing and
the wrist turn from the vision stop's start to the computed presentation pose), the hand's true
path length along it (finely sampled) and the speed limit's chord bound the script plans with
(control/speed_limit.hand_path), the script's planned move at its share of the limits (0.95) and
at the full limits, and a lower bound for any actor: the hand along the same path at the full
limits from rest to rest (the time-optimal trapezoid at the hand speed limit and acceleration,
and the action layer's joint rate, 0.08 rad per step), no joint acceleration limit, the hand
arriving already under the capture limit (no wait).

  uv run python probes/pp_bound.py --n 20 --out <json>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from polypanda.control.fast_scripts import FastScripts, profile
from polypanda.control.speed_limit import fastest_fractions, hand_path
from polypanda.environments.cell_present import (
    OBS_SLICES,
    CellPresentConfig,
    CellPresentEnv,
    ScriptedPresentPolicy,
)


def true_path(ik, q0, q1, samples: int = 400) -> float:
    pts = [ik.forward(q0 + (q1 - q0) * s)[0] for s in np.linspace(0.0, 1.0, samples + 1)]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:], strict=True)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = CellPresentEnv(CellPresentConfig(fast_scripts=True))
    pol = ScriptedPresentPolicy(env)
    lim, dt, ik = env.config.speed_limit, env.ctl.dt, env.ctl.ik
    rate = env.config.action.max_rot / dt
    rows = []
    for k in range(a.n):
        obs, _ = env.reset(seed=k, options={"episode": {"handoff": env.pool[k], "shift": [0, 0],
                                                        "tilt": 0.0}})
        q0 = obs[OBS_SLICES["q_cmd"]].astype(float)
        s, c = obs[OBS_SLICES["rib"]]
        q1 = pol.goal(q0, float(np.arctan2(s, c)))
        travel = float(np.abs(q1 - q0).max())
        chord, low = hand_path(ik, q0, q1)
        length = true_path(ik, q0, q1)
        fast = FastScripts()
        n95 = len(profile(lim, fast, "present", dt, hand=chord, low=low, joints=travel))
        n100 = len(profile(lim, replace(fast, present=1.0), "present", dt, hand=chord, low=low,
                           joints=travel))
        v = lim.hand_speed_at(low)
        bound = fastest_fractions(lambda _s: min(v / length, rate / travel),
                                  lim.hand_accel / length, dt)
        rows.append({"k": k, "tester": env.pool[k]["tester"],
                     "swing_deg": round(float(np.degrees(q1[0] - q0[0])), 2),
                     "wrist_deg": round(float(np.degrees(q1[6] - q0[6])), 2),
                     "hand_path_m": round(length, 4), "chord_bound_m": round(chord, 4),
                     "low_m": round(low, 4), "speed_limit": v,
                     "script_move_s": round(n95 * dt, 3), "full_limits_move_s": round(n100 * dt, 3),
                     "bound_move_s": round(len(bound) * dt, 3),
                     "trapezoid_s": round(length / v + v / lim.hand_accel, 3)})
        print(rows[-1], flush=True)
    env.line.close()
    keys = ("hand_path_m", "chord_bound_m", "script_move_s", "full_limits_move_s",
            "bound_move_s", "trapezoid_s")
    summ = {key: [float(np.min([r[key] for r in rows])), float(np.max([r[key] for r in rows]))]
            for key in keys}
    res = {"n": len(rows), "min_max": summ, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
