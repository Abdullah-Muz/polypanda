"""Summaries of pr_extract_cell.py results (the extraction comparison through the cell's code), as
markdown tables with Wilson 95 % intervals. Usage: pr_analyze_cell.py <json> [<json> ...]
(several files of one pull are pooled; the pull is read from each file)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import wilson  # noqa: E402


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f} % ({100 * lo:.1f}-{100 * hi:.1f})"


def q(vals, ps=(50, 90, 100)) -> str:
    v = np.asarray(vals, float)
    return " / ".join(f"{np.percentile(v, p):.1f}" for p in ps) if len(v) else "-"


def main() -> None:
    by: dict[str, list] = {}
    for f in sys.argv[1:]:
        d = json.loads(Path(f).read_text())
        key = d["pull"] + (f" (weld torquescale {d['weld_torquescale']:g})"
                           if d.get("weld_torquescale") else "")
        by.setdefault(key, []).extend(d["rows"])
    for key, rows in by.items():
        n = len(rows)
        print(f"\n### pull = {key}  (n = {n}: "
              + ", ".join(f"{t} {sum(r['tester'] == t for r in rows)}" for t in ("TA", "TB", "TC"))
              + ")")
        print(f"- seated at the start: {sum(r['start']['seated'] for r in rows)}/{n}")
        print(f"- out and held at the carry height: "
              f"{rate(sum(r['held'] and r['height_over_rim_mm'] > 2 for r in rows), n)}")
        print(f"- jammed (weld stretched > 2 mm in the nest): "
              f"{rate(sum(r['stretch_in_nest_mm'] > 2.0 for r in rows), n)}")
        print(f"- cocked > 2 deg in the nest: {rate(sum(r['tilt_in_nest_deg'] > 2.0 for r in rows), n)}")
        pk = [r["peak_force"] for r in rows]
        print(f"- nest force > 30 N (2 ms): {rate(sum(p > 30 for p in pk), n)}")
        print(f"- nest force > 50 N (2 ms): {rate(sum(p > 50 for p in pk), n)}; at the 50 ms "
              f"sample: {rate(sum(r['peak_force_50ms'] > 50 for r in rows), n)}")
        print(f"- peak nest force, median / p90 / max (N): {q(pk)}")
        print(f"- tilt in the nest, median / max (deg): "
              f"{q([r['tilt_in_nest_deg'] for r in rows], (50, 100))}")
        print(f"- unload time, median / max (s): {q([r['time_unload_s'] for r in rows], (50, 100))}")
        print("- tilt in the hand at the end, and after 1 s held (deg), per tester:")
        for t in ("TA", "TB", "TC"):
            R = [r for r in rows if r["tester"] == t]
            if not R:
                continue
            e = [r["tilt_in_hand_end_deg"] for r in R]
            s = [r["tilt_in_hand_1s_deg"] for r in R]
            print(f"  - {t}: end median / max {q(e, (50, 100))}; after 1 s {q(s, (50, 100))}; "
                  f"> 2 deg after 1 s {rate(sum(x > 2.0 for x in s), len(R))}")
        s = [r["tilt_in_hand_1s_deg"] for r in rows]
        print(f"  - all: > 2 deg after 1 s {rate(sum(x > 2.0 for x in s), n)}")
        clean = sum(r["held"] and r["height_over_rim_mm"] > 2 and r["peak_force"] <= 50
                    and r["tilt_in_nest_deg"] <= 2 and r["tilt_in_hand_1s_deg"] <= 2 for r in rows)
        print(f"- clean (out, held, <= 50 N, never > 2 deg in the nest or the hand): {rate(clean, n)}")
        comp = [r["compliant"] for r in rows if r.get("compliant")]
        if comp:
            print(f"- compliant phase: steps median / max {q([c['steps'] for c in comp], (50, 100))};"
                  f" held steps max {max(c['held_steps'] for c in comp)}; timed out "
                  f"{sum(c['timed_out'] for c in comp)}")


if __name__ == "__main__":
    main()
