"""Summaries of probes/pr_tray_place.py's runs: outcome rates with Wilson 95 % intervals, forces,
times. Usage: pr_tray_analyze.py <json> [<json> ...] (one column per run)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import wilson  # noqa: E402

OUTCOMES = ("seated", "jammed", "tipped", "neighbour", "off")


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / max(n, 1):.1f} % ({100 * lo:.1f}-{100 * hi:.1f})"


def q(xs, ps=(50, 90, 100)) -> str:
    xs = np.asarray([x for x in xs if x is not None], float)
    if not len(xs):
        return "-"
    return " / ".join(f"{np.percentile(xs, p):.1f}" for p in ps)


def column(path: str) -> tuple[str, dict]:
    d = json.loads(Path(path).read_text())
    rows = [r for r in d["rows"] if "place" in r]
    pl = [r["place"] for r in rows]
    n = len(pl)
    name = (f"{d['clearance_mm']:g} mm, chamfer {d['chamfer_mm']:g}, align {d['align']}"
            f"{', filled' if d['filled'] else ''}")
    out = {"places": str(n), "not cleared (no place)": str(len(d["rows"]) - n)}
    for o in OUTCOMES:
        out[o] = pct(sum(p["outcome"] == o for p in pl), n)
    miss = sum(p["outcome"] != "seated" for p in pl)
    out["miss (not seated)"] = pct(miss, n)
    jam = [p for p in pl if p["outcome"] == "jammed"]
    out["jammed: leaning on a wall (> 3 deg)"] = str(sum(p["tilt_deg"] > 3 for p in jam))
    out["jammed: level, held up on a wall or lead-in"] = str(sum(p["tilt_deg"] <= 3 for p in jam))
    out["stopped on a wall in the descent (> 1 mm short)"] = pct(
        sum(p["short_at_release_mm"] > 1.0 for p in pl), n)
    out["place force > 50 N"] = pct(sum(p["peak_place"] > 50 for p in pl), n)
    out["place force med / p90 / max (N)"] = q(p["peak_place"] for p in pl)
    seated = [p for p in pl if p["outcome"] == "seated"]
    out["seated: tilt med / max (deg)"] = q((p["tilt_deg"] for p in seated), (50, 100))
    out["seated: |yaw| med / max (deg)"] = q((abs(p["yaw_deg"]) for p in seated), (50, 100))
    out["place time med / p90 (s)"] = q((p["time_place_s"] for p in pl), (50, 90))
    out["seated place time med (s)"] = q((p["time_place_s"] for p in seated), (50,))
    out["time incl. drive med (s)"] = q((p["time_total_s"] for p in pl), (50,))
    off = [np.hypot(p["radial_mm"], p["tangential_mm"]) for p in pl]
    out["landing offset med / p90 / max (mm)"] = q(off)
    if d["filled"]:
        out["neighbour moved > 0.5 mm"] = pct(sum((p["neighbour_moved_mm"] or 0) > 0.5
                                                  for p in pl), n)
        out["neighbour moved med / max (mm)"] = q((p["neighbour_moved_mm"] for p in pl),
                                                  (50, 100))
    by = {}
    for r in rows:
        by.setdefault(r["tester"], []).append(r["place"]["outcome"] == "seated")
    out["seated by tester"] = ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(by.items()))
    return name, out


def main() -> None:
    cols = [column(p) for p in sys.argv[1:]]
    keys = list(dict.fromkeys(k for _, c in cols for k in c))
    print("| | " + " | ".join(c[0] for c in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for k in keys:
        print(f"| {k} | " + " | ".join(c[1].get(k, "-") for c in cols) + " |")


if __name__ == "__main__":
    main()
