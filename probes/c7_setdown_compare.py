"""v4.2 cell, check 7's decisions (a) and (c): a smoke shift before and after them (the same cell,
seed, size and visit times). (a), each place hand-off's in-hand belief error, only measures; (c),
the place slot setting a module an actor left held down just over the tray, changes only such a
place (and, by its time, what comes after it). Reports what differs, each module's outcome before
and after, and the hand-off errors.

  uv run python probes/c7_setdown_compare.py BEFORE.json AFTER.json [BEFORE AFTER ...] [--md OUT]
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

NEW = {"places": ("handoff_error_mm", "handoff_error_xy_mm")}
OUTCOME = ("verdict", "sorted_to", "failures", "judged", "correct", "test_result",
           "reject_reason", "rework_reason")


def strip(mods: list[dict]) -> list[dict]:
    mods = copy.deepcopy(mods)
    for m in mods:
        for job, keys in NEW.items():
            for j in m.get(job, []):
                for k in keys:
                    j.pop(k, None)
    return mods


def set_down(m: dict) -> bool:
    return any("set_down" in (p.get("hand_back") or []) for p in m.get("places", []))


def place_brief(m: dict) -> str:
    out = []
    for p in m.get("places", []):
        sk = p.get("skill") or {}
        out.append(f"{p['where']} {p.get('pocket')}: ok {p.get('ok')}, tray force "
                   f"{p.get('tray_force', '-')} N, {sk.get('failure') or 'released'}"
                   + (f", hand-back {'+'.join(p['hand_back'])}" if p.get("hand_back") else "")
                   + (", released by the slot" if p.get("released_by_slot") else ""))
    return "; ".join(out) or "-"


def compare(before: dict, after: dict) -> dict:
    a, b = before["shifts"][0], after["shifts"][0]
    ma, mb = strip(a["modules"]), strip(b["modules"])
    same = {"modules": ma == mb}
    same.update({k: a[k] == b[k] for k in ("events", "doors", "activities", "timeline")})
    ka, kb = a["kpis"], b["kpis"]
    kp = ("sorted", "not_tested", "escapes", "false_rejects", "failures_by_stage",
          "sort_correct", "shift_s")
    rows = []
    for x, y in zip(ma, mb, strict=True):
        rows.append({"module": x["index"], "same_record": x == y,
                     "same_outcome": all(x.get(k) == y.get(k) for k in OUTCOME),
                     "set_down": set_down(y), "before": place_brief(x), "after": place_brief(y),
                     "outcome_before": {k: x.get(k) for k in ("sorted_to", "failures")},
                     "outcome_after": {k: y.get(k) for k in ("sorted_to", "failures")}})
    errors = [{"module": m["index"], "where": p["where"], "pocket": p.get("pocket"),
               "ok": p.get("ok"), "error_mm": p.get("handoff_error_mm"),
               "xy_mm": p.get("handoff_error_xy_mm")}
              for m in b["modules"] for p in m.get("places", [])]
    return {"same": same, "kpis": {k: [ka[k], kb[k]] for k in kp}, "modules": rows,
            "handoff": errors, "wall_s": [a.get("wall_s"), b.get("wall_s")]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+", type=Path, help="BEFORE AFTER [BEFORE AFTER ...]")
    p.add_argument("--md", type=Path)
    a = p.parse_args()
    L = []
    for before, after in zip(a.pairs[::2], a.pairs[1::2], strict=True):
        r = compare(json.loads(before.read_text()), json.loads(after.read_text()))
        L += [f"**{after.parent.name}/{after.name}** against {before.parent.name}/{before.name}"
              f" (the new hand-off readings left out): the same "
              + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in r["same"].items())
              + f"; wall {r['wall_s'][0]} -> {r['wall_s'][1]} s", "",
              "KPIs before -> after: " + "; ".join(f"{k} {v[0]} -> {v[1]}"
                                                  for k, v in r["kpis"].items()), "",
              "| module | record same | outcome same | set down by the slot | place before | "
              "place after |", "|---|---|---|---|---|---|"]
        L += [f"| {x['module']} | {'yes' if x['same_record'] else 'no'} | "
              f"{'yes' if x['same_outcome'] else 'NO'} | {'yes' if x['set_down'] else '-'} | "
              f"{x['before']} | {x['after']} |" for x in r["modules"]]
        L += ["", "Hand-off in-hand belief error (truth minus belief, TCP frame; x along the "
              "finger pads):", "", "| module | place | ok | error x/y/z mm | horizontal mm |",
              "|---|---|---|---|---|"]
        L += [f"| {h['module']} | {h['where']} {h['pocket']} | {h['ok']} | "
              f"{'/'.join(str(v) for v in h['error_mm']) if h['error_mm'] else '-'} | "
              f"{h['xy_mm']} |" for h in r["handoff"]]
        L.append("")
    text = "\n".join(L)
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
