"""v4.2 pick round 2's diagnosis (docs/v4_2_pick_r2.md section 8): does the lift's speed change
the module's pose in the hand, which the centring costs price at success?

Each run's final policy plays 26 probe episodes (probes/pk2_pilot_reading.py's stream: 12 TA,
6 TC, 8 TB) twice, as it is and with the vertical action forced to 1.0 while the module is held;
prints the medians, the module's shift in the hand from the grasp to the end, and the paired
differences. Run from the main checkout with the branch's interpreter:

  ~/projects/polypanda_pickr1/.venv/bin/python ~/projects/polypanda_pickr1/probes/pk2_lift_counterfactual.py \
      cell_pick_r2_seed1 cell_pick_r2_seed0
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

W = Path("/home/fwdev/projects/polypanda_pickr1"); M = Path("/home/fwdev/projects/polypanda")
sys.path.insert(0, str(W / "scripts")); sys.path.insert(0, str(W / "probes"))
from evaluate_pick_policy_dev import load_policy  # noqa: E402
from pk2_pilot_reading import draw  # noqa: E402

from polypanda.config import from_dict  # noqa: E402
from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv  # noqa: E402

torch.set_num_threads(1)
IDX = list(range(60, 72)) + list(range(90, 96)) + list(range(0, 8))
for name in sys.argv[1:]:
    run = M / "runs" / name
    cfg = from_dict(CellPickConfig, yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    env = CellPickEnv(cfg); eps = draw(env); act = load_policy(run, "final"); R = cfg.reward
    agg = {}
    for variant in ("as_is", "fast"):
        for i in IDX:
            ep = eps[i]
            obs, _ = env.reset(seed=ep["noise_seed"], options={"episode": ep})
            at_held, ret = None, 0.0
            while True:
                a = np.array(act(obs), dtype=np.float32)
                if env.held and variant == "fast":
                    a[2] = 1.0
                obs, r, term, trunc, info = env.step(a); ret += r
                if env.held and at_held is None:
                    at_held = env.in_hand().copy()
                if term or trunc: break
            o = info["outcome"]
            shift = float(np.linalg.norm(env.in_hand() - at_held) * 1000) if at_held is not None else np.nan
            cost = R.centre * min(o["offset_mm"], R.centre_cap) + R.centre_height * min(
                abs(o["height_mm"] - R.centre_height_ref), R.centre_height_cap)
            grp = "TB" if ep["tester"] == "TB" else "TA/TC"
            agg.setdefault((variant, grp), []).append(
                (o["success"], o["time_s"], o["offset_mm"], o["height_mm"], o["tilt_deg"], cost, ret, shift))
    print("=====", name)
    for (variant, grp), rows in agg.items():
        a = np.array(rows, dtype=float)
        print(f" {variant:6s} {grp:6s} n={len(a)} success={int(a[:,0].sum())} time={np.median(a[:,1]):.2f}s "
              f"offset={np.median(a[:,2]):.2f} height={np.median(a[:,3]):+.2f} tilt={np.median(a[:,4]):.2f} "
              f"in-hand shift held->end max={np.nanmax(a[:,7]):.3f}mm cost={np.mean(a[:,5]):.2f} return={np.mean(a[:,6]):.2f}")
    for grp in ("TA/TC", "TB"):
        A = np.array(agg[("as_is", grp)], float); F = np.array(agg[("fast", grp)], float)
        print(f" paired fast-as_is {grp}: d_time={np.median(F[:,1]-A[:,1]):+.2f}s "
              f"d_offset max|.|={np.max(np.abs(F[:,2]-A[:,2])):.3f} d_height max|.|={np.max(np.abs(F[:,3]-A[:,3])):.3f} "
              f"d_tilt max|.|={np.max(np.abs(F[:,4]-A[:,4])):.3f} d_return mean={np.mean(F[:,6]-A[:,6]):+.3f}")
