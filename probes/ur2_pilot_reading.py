"""v4.2 unload round 2: the pilot's reading on TRAINING-STREAM probes (docs/v4_2_unload_r2.md
section 3). Never an evaluation set: the env's own draw (`env.reset(seed=s)`, s = SEED0 + k,
optionally one tester only), from the evaluated carry start (the run's env for evaluation: the
cell's camera, no curriculum), each episode run by the policy (deterministic) and by the env's
speed-matched scripted unload on the same draw, start and noise seed. Paired as
scripts/evaluate_unload_policy_dev.compare reads U1-U3 (here on a probe stream, not the dev set),
with the module's place in the hand at the hand-off (evaluate_unload_policy_dev.in_hand_summary,
a measurement, no gate). Round 3's amendment (docs/v4_2_unload_r3.md section 7): each row also
keeps `grip_belief_mm`, the cell's in-hand belief left by the grip (the env's outcome), and
`cell_belief_at_grip` summarizes its x along the pads over the successful episodes (the
variant-B pilot's gate reads its median |x|).

  .venv/bin/python probes/ur2_pilot_reading.py <run>@<which> --n 100 [--tester TB] \\
      [--seed0 730000] --out <json>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unload_policy_dev import (  # noqa: E402
    IN_HAND_BELIEF,
    actor_summary,
    compare,
    in_hand_mm,
    in_hand_summary,
    load_policy,
)
from evaluate_v42_dev_scripts import UNLOAD_KEYS, dump, git_head  # noqa: E402

SEED0 = 730000
BELIEF_X_MM = 0.5         # round 3 B's pilot gate: the median |belief x| at most this


def belief_summary(rows: list[dict]) -> dict:
    """The cell's in-hand belief at the grip along the pads (`grip_belief_mm` x, mm) over the
    successful episodes: the signed median, |x|'s p50 / p90 / max, the count over BELIEF_X_MM."""
    import numpy as np
    xs = np.array([r["grip_belief_mm"][0] for r in rows
                   if r["success"] and r.get("grip_belief_mm") is not None], dtype=float)
    if not len(xs):
        return {"n": 0}
    a = np.abs(xs)
    return {"n": int(len(xs)), "x_median_signed": round(float(np.median(xs)), 3),
            "x_abs_p50_p90_max": [round(float(np.median(a)), 3),
                                  round(float(np.percentile(a, 90)), 3), round(float(a.max()), 3)],
            f"x_over_{BELIEF_X_MM:g}mm": int(np.sum(a > BELIEF_X_MM))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="<run>@<which>")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tester", default=None)
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seed0 < 700000:
        raise SystemExit("probe streams start at 700000 (apart from training's 0-7 and "
                         "validation's 100000)")
    import torch

    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    from polypanda.evaluation.cell_unload import run_actor
    torch.set_num_threads(1)
    run, _, which = a.spec.partition("@")
    run = Path(run)
    cfg = from_dict(CellUnloadConfig,
                    yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    env = CellUnloadEnv(cfg)
    act = load_policy(run, which or "final")
    opts = {"tester": a.tester} if a.tester else {}
    P, S = [], []
    for k in range(a.n):
        for rows, actor in ((P, act), (S, env.standin_policy)):
            env.reset(seed=a.seed0 + k, options=dict(opts))
            out = run_actor(env, actor)
            rows.append({"i": k, **{key: out.get(key) for key in UNLOAD_KEYS},
                         "grip_moving": out.get("grip_moving"),
                         "in_hand_mm": in_hand_mm(env, out),
                         "grip_belief_mm": out.get("grip_belief_mm")})
        p, s = P[-1], S[-1]
        print(k, p["tester"], p["success"], p["failure"], p["time_s"], p["peak_force"],
              p["grip_moving"], "| script", s["success"], s["time_s"], s["peak_force"],
              flush=True)
    env.close()
    summary = {"spec": a.spec, "n": a.n, "tester": a.tester, "seed0": a.seed0,
               "policy": actor_summary(P, cfg.horizon), "script": actor_summary(S, cfg.horizon),
               "paired": compare(P, S),
               "in_hand_at_handoff": {"belief": IN_HAND_BELIEF, "policy": in_hand_summary(P),
                                      "script": in_hand_summary(S)},
               "cell_belief_at_grip": {"what": "sensing.in_hand_from_grasp at the grip, with the "
                                               "estimate the grip aimed by (the place's input)",
                                       "policy": belief_summary(P), "script": belief_summary(S)}}
    print(summary, flush=True)
    dump(a.out, {"what": f"{a.spec} and the env's scripted unload on training-stream reset seeds "
                         f"{a.seed0}+ (not an evaluation set), the carry start",
                 "git": git_head(), "summary": summary, "policy_rows": P, "script_rows": S})


if __name__ == "__main__":
    main()
