"""DIAGNOSTIC (not a result): where a place checkpoint's tray-force peak happens, deterministic,
training-stream episodes (reset seeds 710000+i, trays only). Per episode: the peak (N), the
module's gap over the floor and the hand's vertical speed at the step of the peak, the phase
(descending / seated-held / after release), steps from first contact to seat and seat to
release, the time split (aim -> first contact -> seated -> released -> end).
usage: uv run python probes/pr1_force_trace.py <run_dir> <steps|final> [--n 12]"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from polypanda.config import from_dict
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("which")
p.add_argument("--n", type=int, default=12)
args = p.parse_args()
run = Path(args.run)
if args.which == "final":
    mz, vn = run / "final_model.zip", run / "final_vecnormalize.pkl"
else:
    mz = run / "checkpoints" / f"model_{args.which}_steps.zip"
    vn = run / "checkpoints" / f"model_vecnormalize_{args.which}_steps.pkl"
model = PPO.load(mz, device="cpu")
venv = pickle.load(open(vn, "rb"))
mean, var, eps, clip = venv.obs_rms.mean, venv.obs_rms.var, venv.epsilon, venv.clip_obs
env = CellPlaceEnv(from_dict(CellPlaceConfig, yaml.safe_load(
    (run / "env_config.yaml").read_text())).for_evaluation())
rows = []
for i in range(args.n):
    where = "pass_tray" if i % 3 else "rework_tray"
    obs, _ = env.reset(seed=710000 + i, options={"where": where})
    tcp = env.data.site_xpos[env.arm.tcp_site]
    done, k, trace = False, 0, []
    while not done:
        x = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        a, _ = model.predict(x, deterministic=True)
        z0 = float(tcp[2])
        obs, r, term, trunc, info = env.step(a)
        s = env.seat()
        trace.append({"k": k, "f": info["nest_force"], "gap": s["gap"] * 1000,
                      "vz": (float(tcp[2]) - z0) / 0.05, "seated": info["seated"],
                      "released": info["released"], "dz": float(a[2]), "steps": env.steps})
        k += 1
        done = term or trunc
    o = info["outcome"]
    pk = max(trace, key=lambda t: t["f"])
    first = next((t["k"] for t in trace if t["f"] > 0.5), None)
    seat = next((t["k"] for t in trace if t["seated"]), None)
    rel = next((t["k"] for t in trace if t["released"]), None)
    phase = ("after release" if pk["released"] else "seated, held" if pk["seated"]
             else "descending")
    rows.append({"where": where, "success": o["success"], "failure": o["failure"],
                 "time_s": o["time_s"], "peak": round(pk["f"], 1), "peak_phase": phase,
                 "peak_gap_mm": round(pk["gap"], 1), "peak_vz_mm_s": round(pk["vz"] * 1000),
                 "contact_k": first, "seated_k": seat, "release_k": rel,
                 "end_steps": o["steps"], "over20_steps": sum(t["f"] > 20 for t in trace),
                 "dz_before_contact": (round(float(np.mean([t["dz"] for t in trace
                                                            if first is None or t["k"] < first])), 2))})
    print(json.dumps(rows[-1]), flush=True)
print("SUMMARY peak median", np.median([r["peak"] for r in rows]),
      "phases", {ph: sum(r["peak_phase"] == ph for r in rows) for ph in
                 ("descending", "seated, held", "after release")},
      "contact->seat steps median", np.median([r["seated_k"] - r["contact_k"] for r in rows
                                               if r["seated_k"] is not None and r["contact_k"] is not None]),
      "seat->release median", np.median([r["release_k"] - r["seated_k"] for r in rows
                                         if r["release_k"] is not None and r["seated_k"] is not None]),
      "aim->contact median", np.median([r["contact_k"] for r in rows if r["contact_k"] is not None]))
