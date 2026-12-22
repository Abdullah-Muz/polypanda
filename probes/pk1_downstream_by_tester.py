"""v4.2 pick round 1: why seed 0 fails K2 on cell_pick_dev_v1 (docs/v4_2_pick_r1.md section 6).

Reads only the development results (results/v4/v42_pick_r1/dev_seed{0,1,2}.json, the script's
results/v4/v42_sets/pick_dev.json) and the dev set; runs nothing. Per tester: the downstream
learned insertion's successes, the offset along the pads, the grasp's orientation; on TB, the
insertion's failure rate against that offset, pooled over the three seeds.

  uv run python probes/pk1_downstream_by_tester.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BINS = [(-9, 0), (0, 1), (1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 9)]


def ok(row: dict) -> bool:
    return bool(row.get("insert_policy", {}).get("success"))


def main() -> None:
    dev = json.loads((ROOT / "eval_sets" / "cell_pick_dev_v1.json").read_text())["episodes"]
    res = ROOT / "results" / "v4"
    acts = {"script": json.loads((res / "v42_sets" / "pick_dev.json").read_text())["rows"]}
    for s in (0, 1, 2):
        path = res / "v42_pick_r1" / f"dev_seed{s}.json"
        acts[f"seed {s}"] = json.loads(path.read_text())["rows"]
    seeds = [k for k in acts if k != "script"]
    for t in ("TA", "TB", "TC"):
        idx = [i for i, e in enumerate(dev) if e["tester"] == t]
        quat = np.median([acts["script"][i]["actor"]["grasp"]["rel_quat"] for i in idx], 0)
        print(f"\n{t} ({dev[idx[0]]['kind']}, n {len(idx)}), the script's grasp quaternion "
              f"{np.round(quat, 3).tolist()}")
        for name, rows in acts.items():
            al = np.array([rows[i]["actor"]["along_mm"] for i in idx])
            fails = [i for i in idx if not ok(rows[i])]
            print(f"  {name:7s} insertion {len(idx) - len(fails)}/{len(idx)}, along the pads "
                  f"median {np.median(al):5.2f} p90 {np.percentile(al, 90):5.2f} mm, "
                  f"failed {fails}")
        al = np.concatenate([[acts[s][i]["actor"]["along_mm"] for i in idx] for s in seeds])
        y = np.concatenate([[ok(acts[s][i]) for i in idx] for s in seeds])
        for lo, hi in BINS:
            m = (al >= lo) & (al < hi)
            if m.any():
                print(f"    the 3 seeds, along [{lo}, {hi}) mm: {(~y[m]).sum()} of {m.sum()} "
                      f"insertions failed ({100 * (~y[m]).mean():.0f} %)")
    idx = [i for i, e in enumerate(dev) if e["tester"] == "TB"]
    f0 = [i for i in idx if not ok(acts["seed 0"][i])]
    s0 = [i for i in idx if ok(acts["seed 0"][i])]
    for key in ("clearance", "chamfer"):
        print(f"TB {key} median, seed 0's failures {1000 * np.median([dev[i][key] for i in f0]):.3f}"
              f" mm, its successes {1000 * np.median([dev[i][key] for i in s0]):.3f} mm")
    for name in ("seed 0",):
        tilt = [acts[name][i]["actor"]["tilt_deg"] for i in f0]
        tilt_ok = [acts[name][i]["actor"]["tilt_deg"] for i in s0]
        print(f"TB tilt median, {name}'s failures {np.median(tilt):.2f} deg, "
              f"its successes {np.median(tilt_ok):.2f} deg")


if __name__ == "__main__":
    main()
