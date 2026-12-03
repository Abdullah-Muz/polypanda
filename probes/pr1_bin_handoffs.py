"""DIAGNOSTIC: what differs between seed 2's failed and succeeded bin episodes (training-stream
seeds as the probes'): the hand-off (pool entry), the in-hand belief, the bin's camera error, the aim."""
import json
from pathlib import Path

import numpy as np
import yaml

from polypanda.config import from_dict
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv

R = Path("/home/fwdev/projects/polypanda/runs/cell_place_r1_seed2")
OUT = Path("results/v4/v42_place_r1")
cfg = from_dict(CellPlaceConfig, yaml.safe_load((R / "env_config.yaml").read_text())).for_evaluation()
env = CellPlaceEnv(cfg)
pool = env.pool
print("pool size", len(pool), "keys", sorted(pool[0].keys()))
def key(h):
    return json.dumps(h["arm_q"])


index = {key(h): i for i, h in enumerate(pool)}

runs = []
for name, seed0, where in (("seed2_900k_bin24_det", 730000, "fail_bin"), ("seed2_900k_det100", 700000, None)):
    rows = json.load(open(OUT / f"{name}.json"))
    for i, r in enumerate(rows):
        if r["where"] != "fail_bin":
            continue
        obs, info = env.reset(seed=seed0 + i, options={"where": where} if where else None)
        ep = info["episode"]; h = ep["handoff"]
        true_c = np.asarray(env.target_frame()[0])
        err = (env.believed[0] - true_c)[:2] * 1000
        runs.append({"probe": name, "seed": seed0 + i, "ok": r["success"], "pool": index.get(key(h)),
                     "belief_off_mm": np.round(np.asarray(h["belief_offset"]) * 1000, 1).tolist(),
                     "rib": round(float(h["belief_rib"]), 3), "base_q0": round(float(h["arm_q"][0]), 3),
                     "cam_err_mm": np.round(err, 1).tolist(), "aim_yaw": round(float(env.aim_yaw), 3),
                     "tcp_z": round(float(env.data.site_xpos[env.arm.tcp_site][2]), 3),
                     "other": {k: (round(float(v), 4) if isinstance(v, (int, float)) else None)
                               for k, v in h.items() if isinstance(v, (int, float))}})
for r in sorted(runs, key=lambda r: (r["ok"], r["pool"] if r["pool"] is not None else -1)):
    print(("OK  " if r["ok"] else "FAIL"), r["seed"], "pool", r["pool"], "rib", r["rib"], "q0", r["base_q0"],
          "belief", r["belief_off_mm"], "cam", r["cam_err_mm"], "aim", r["aim_yaw"], "tcp_z", r["tcp_z"], r["other"])
json.dump(runs, open(OUT / "seed2_bin_handoffs_diag.json", "w"), indent=1)
