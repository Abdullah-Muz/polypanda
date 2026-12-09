"""v4.2 cell, decisions 5 and 6: a smoke shift before and after the cell's 2 ms watches (the same
cell, seed, size and visit times): the outcomes must be the same, only the force readings change.

  uv run python probes/c7_watch_compare.py BEFORE.json AFTER.json [--md OUT.md]
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

FORCE = {"inserts": ("peak_force", "peak_force_50ms"), "places": ("tray_force",)}


def strip(mods: list[dict]) -> list[dict]:
    mods = copy.deepcopy(mods)
    for m in mods:
        for job, keys in FORCE.items():
            for j in m.get(job, []):
                for k in keys:
                    j.pop(k, None)
    return mods


def compare(before: dict, after: dict) -> dict:
    a, b = before["shifts"][0], after["shifts"][0]
    same = {k: strip(a[k]) == strip(b[k]) if k == "modules" else a[k] == b[k]
            for k in ("modules", "events", "doors", "activities", "timeline")}
    ka, kb = a["kpis"], b["kpis"]
    same["kpis"] = all(ka[k] == kb[k] for k in ("sorted", "shift_s", "not_tested", "escapes",
                                                 "false_rejects", "failures_by_stage"))
    rows = []
    for ma, mb in zip(a["modules"], b["modules"], strict=True):
        for ia, ib in zip(ma["inserts"], mb["inserts"], strict=True):
            rows.append({"module": ma["index"], "job": f"insert {ma['tester']}",
                         "actor": b["config"]["insertion"],
                         "before": ia["peak_force"], "after_2ms": ib["peak_force"],
                         "after_50ms": ib.get("peak_force_50ms")})
        for pa, pb in zip(ma["places"], mb["places"], strict=True):
            if pa.get("where") == "fail_bin":
                continue
            old = pa.get("peak_force", (pa.get("skill") or {}).get("peak_force"))
            rows.append({"module": ma["index"], "job": f"place {pa['where']} {pa.get('pocket')}",
                         "actor": (b["config"].get("slots") or {}).get("place", "script"),
                         "before": old, "after_2ms": pb.get("tray_force"),
                         "after_50ms": None})
    return {"same": same, "forces": rows,
            "wall_s": [a.get("wall_s"), b.get("wall_s")],
            "max_rss_mb": [a.get("max_rss_mb"), b.get("max_rss_mb")]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+", type=Path, help="BEFORE AFTER [BEFORE AFTER ...]")
    p.add_argument("--md", type=Path)
    a = p.parse_args()
    L = []
    for before, after in zip(a.pairs[::2], a.pairs[1::2], strict=True):
        r = compare(json.loads(before.read_text()), json.loads(after.read_text()))
        L += [f"**{after.name}** against {before.name}: the same "
              + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in r["same"].items())
              + f"; wall {r['wall_s'][0]} -> {r['wall_s'][1]} s, peak memory "
              f"{r['max_rss_mb'][0]} -> {r['max_rss_mb'][1]} MB", "",
              "| module | job | actor | before (N) | after, 2 ms (N) | after, 50 ms (N) |",
              "|---|---|---|---|---|---|"]
        L += [f"| {x['module']} | {x['job']} | {x['actor']} | {x['before']} | {x['after_2ms']} | "
              f"{x['after_50ms'] if x['after_50ms'] is not None else '-'} |" for x in r["forces"]]
        L.append("")
    text = "\n".join(L)
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
