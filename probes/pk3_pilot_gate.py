"""v4.2 pick round 3: the pilot's go / no-go (docs/v4_2_pick_r3.md section 3), applied to its
readings on the probe stream (probes/pk2_pilot_reading.py: round 1's seed 1 final and the pilot's
checkpoints, every 100k to its final). Fixed before the pilot trained.

Go if, against round 1's seed 1 final on the same 120 episodes (B: its figures):
- at EVERY checkpoint (the drift check; round 2's seed 1 drifted from 400k):
  - the median pick time on TA and TC at most B + 0.5 s, on TB at most B + 0.5 s;
  - the median height in the hand on TA and TC inside the band [-2.5, 3.5] mm;
- at the FINAL also:
  - every pick held the right way round (120/120);
  - downstream insertions on each tester at most one fewer than B's.
Prints the table and the verdict.

  python probes/pk3_pilot_gate.py <reading.json> [<reading.json> ...]
"""

from __future__ import annotations

import json
import statistics as st
import sys

BASE = "cell_pick_r1_seed1@final"
BAND = (-2.5, 3.5)
SLACK_S = 0.5


def figures(rows: list[dict]) -> dict:
    held = [r for r in rows if r["actor"]["success"]]
    def med(ts, key):
        v = [r["actor"][key] for r in held if r["tester"] in ts]
        return st.median(v) if v else float("nan")
    ins = {t: sum(bool(r.get("insert_policy", {}).get("success")) for r in rows if r["tester"] == t)
           for t in ("TA", "TB", "TC")}
    return {"picked": len(held), "n": len(rows), "ins": ins,
            "t_tac": med(("TA", "TC"), "time_s"), "t_tb": med(("TB",), "time_s"),
            "h_tac": med(("TA", "TC"), "height_mm"),
            "tilt_tb": med(("TB",), "tilt_deg")}


def main() -> None:
    runs = {}
    for f in sys.argv[1:]:
        runs.update(json.load(open(f))["runs"])
    by = {spec.split("/")[-1]: figures(v["rows"]) for spec, v in runs.items()}
    base = by.pop(BASE)
    def steps(name):
        w = name.split("@")[1]
        return 10**9 if w == "final" else int(w)
    order = sorted(by, key=steps)
    final = order[-1]
    assert final.endswith("@final"), "the pilot's final reading is missing"
    print(f"{'reading':36s} picked  TB TA TC | TA/TC t   TB t | TA/TC h | TB tilt | fails")
    go = True
    for name in [BASE] + order:
        f = base if name == BASE else by[name]
        fails = []
        if name != BASE:
            if f["t_tac"] > base["t_tac"] + SLACK_S:
                fails.append("TA/TC time")
            if f["t_tb"] > base["t_tb"] + SLACK_S:
                fails.append("TB time")
            if not BAND[0] <= f["h_tac"] <= BAND[1]:
                fails.append("TA/TC height")
            if name == final:
                if f["picked"] < f["n"]:
                    fails.append("picks")
                for t in ("TA", "TB", "TC"):
                    if f["ins"][t] < base["ins"][t] - 1:
                        fails.append(f"{t} insertions")
            go &= not fails
        i = f["ins"]
        print(f"{name:36s} {f['picked']:3d}/{f['n']} {i['TB']:3d} {i['TA']:2d} {i['TC']:2d} | "
              f"{f['t_tac']:7.2f} {f['t_tb']:6.2f} | {f['h_tac']:+7.2f} | {f['tilt_tb']:7.2f} | "
              f"{', '.join(fails) if fails else ('-' if name != BASE else 'baseline')}")
    print(f"limits: TA/TC time <= {base['t_tac'] + SLACK_S:.2f} s, TB time <= "
          f"{base['t_tb'] + SLACK_S:.2f} s, TA/TC height in {list(BAND)} mm; final: all picked, "
          f"insertions TB >= {base['ins']['TB'] - 1}, TA >= {base['ins']['TA'] - 1}, "
          f"TC >= {base['ins']['TC'] - 1}")
    print("GO" if go else "NO-GO")


if __name__ == "__main__":
    main()
