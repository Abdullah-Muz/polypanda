"""v4.3, **descriptive only** (docs/v4_3_plan.md section 13, the note of 2026-12-19 on the tilt
after a failed insertion): from the physics shifts' existing records, with no bar, no target and
no verdict, reported beside C3 and never as a result.

Two readings, each per cell, pooled over the cells, and pooled with an event that recurs in
several cells counted once ("distinct": the same shift seed, module, unload start and tilt);
development and final shifts are never pooled together (scripts/v43_physics_report.py reads one
set at a time):

(i) **The second insertion after an unjam, by the held tilt.** An unjam is the module's `unjam`
    activity, matched to its record in `unloads[]` by start time; the k-th unjam of a module
    follows its insertion `inserts[k]`, and the insertion after it is `inserts[k + 1]`. For an
    unjam that held the module, binned by its `tilt_deg` (the angle between the module's vertical
    and the hand's, the simulator's truth; the controller never sees it): under 5 deg, 5 to under
    45 deg, 45 deg and over. Per bin: the unjams, the next insertion seated / not seated / none,
    the not-seated ones' failures (the insertion skill's `failure`, `no_key_turn`, or "failed"
    where the record names none) and every such module's end (judged, REWORK, an operator,
    other). Unjams that did not hold are counted beside the bins (they are reading (ii)'s).
(ii) **The extra unloads, by the module's tilt in the nest.** An extra unload is an unload of a
    module out of the same tester right after one of its unloads that did not hold it; the
    `tilt_deg` of that failed unload is how far the module lies tipped in the nest. Binned under
    45 deg, 45 deg and over. Three kinds:
    - `after_unjam`: the failed unload was an unjam (`serve`'s unload of a module that would not
      seat, after an unjam that did not hold);
    - `f6`: the failed unload came after an unjam that held and a next insertion that did not
      seat (v4.2's F6, `docs/v4_2_cell.md` section 21: the one more try of the unload slot's
      contract; none in cell code without F6);
    - `other`: any other second unload (`take_out`'s and `take_back`'s regrip).
    Per bin: the extra unloads, held / not held, and the module's end.

Nothing here changes a shift, a C1-C6 number or a verdict; a record that cannot be read (an
unjam activity with no matching unload) is listed in `problems` and skipped, never refused.
"""

from __future__ import annotations

import math
from collections import Counter

HELD_BINS = ((0.0, 5.0, "<5"), (5.0, 45.0, "5-45"), (45.0, math.inf, ">=45"))
NEST_BINS = ((0.0, 45.0, "<45"), (45.0, math.inf, ">=45"))
KINDS = ("after_unjam", "f6", "other")
NOTE = ("DESCRIPTIVE ONLY (docs/v4_3_plan.md section 13, note of 2026-12-19): no bar, no target, "
        "no verdict; the tilt is the simulator's truth, which the controller never sees; "
        "reported beside C3, never as a result")


def bin_of(tilt: float, bins=HELD_BINS) -> str:
    for lo, hi, label in bins:
        if lo <= tilt < hi:
            return label
    raise ValueError(f"tilt {tilt} outside every bin")


def end_of(shift: dict, m: dict) -> str:
    """Where the module ended: judged (sorted PASS or FAIL), REWORK, an operator, other."""
    if m.get("judged"):
        return "judged"
    if m.get("sorted_to") == "rework_tray":
        return "rework"
    if any(e.get("stage") == "operator" and e.get("module") == m["index"]
           for e in shift.get("events") or []):
        return "operator"
    return "other"


def unjams_of(shift: dict, m: dict) -> tuple[list[int], list[str]]:
    """The indices in the module's `unloads[]` of its unjams, in order, and any problems."""
    us = m.get("unloads") or []
    out, problems = [], []
    for a in shift.get("activities") or []:
        if a.get("what") != "unjam" or a.get("module") != m["index"]:
            continue
        hit = [i for i, u in enumerate(us) if abs(u["t"] - a["t0"]) < 1e-6]
        if hit:
            out.append(hit[0])
        else:
            problems.append(f"shift {shift['config']['seed']}, module {m['index']}: an unjam at "
                            f"{a['t0']} s with no unload record")
    return out, problems


def _failure(ins: dict) -> str:
    if ins.get("no_key_turn"):
        return "no_key_turn"
    return (ins.get("skill") or {}).get("failure") or "failed"


def cases(cell: str, res: dict) -> tuple[list[dict], list[dict], list[str]]:
    """One cell's result (scripts/run_v43_cell.py's): reading (i)'s unjams, reading (ii)'s extra
    unloads, and problems."""
    unjams, extras, problems = [], [], []
    for sh in res["shifts"]:
        seed = sh["config"]["seed"]
        for m in sh["modules"]:
            us, ins = m.get("unloads") or [], m.get("inserts") or []
            idx, bad = unjams_of(sh, m)
            problems += [f"{cell}, {b}" for b in bad]
            end = end_of(sh, m)
            f6_after = None     # the unload index after which an extra unload is F6's
            for k, i in enumerate(idx):
                u = us[i]
                nxt = ins[k + 1] if k + 1 < len(ins) else None
                outcome = ("none" if nxt is None else "seated" if nxt["seated"]
                           else "not_seated")
                unjams.append({
                    "cell": cell, "seed": seed, "module": m["index"], "tester": u["tester"],
                    "t": u["t"], "held": u["held"], "tilt_deg": u["tilt_deg"],
                    "bin": bin_of(u["tilt_deg"]) if u["held"] else None,
                    "next_insertion": outcome,
                    "failure": _failure(nxt) if outcome == "not_seated" else None, "end": end})
                if u["held"] and outcome == "not_seated":
                    f6_after = i
            for j in range(1, len(us)):
                prev, u = us[j - 1], us[j]
                if prev["held"] or prev["tester"] != u["tester"]:
                    continue
                kind = ("after_unjam" if j - 1 in idx
                        else "f6" if f6_after is not None and j - 1 > f6_after else "other")
                extras.append({
                    "cell": cell, "seed": seed, "module": m["index"], "tester": u["tester"],
                    "kind": kind, "t": u["t"], "failed_t": prev["t"],
                    "nest_tilt_deg": prev["tilt_deg"], "bin": bin_of(prev["tilt_deg"], NEST_BINS),
                    "held": u["held"], "tilt_deg": u["tilt_deg"], "end": end})
    return unjams, extras, problems


def _distinct(rows: list[dict], t: str, tilt: str) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        k = (r["seed"], r["module"], r["tester"], r[t], r[tilt])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def table_i(rows: list[dict]) -> dict:
    out = {"unjams": len(rows), "not_held": sum(not r["held"] for r in rows), "bins": {}}
    for _, _, b in HELD_BINS:
        rs = [r for r in rows if r["held"] and r["bin"] == b]
        out["bins"][b] = {
            "n": len(rs), "seated": sum(r["next_insertion"] == "seated" for r in rs),
            "not_seated": sum(r["next_insertion"] == "not_seated" for r in rs),
            "none": sum(r["next_insertion"] == "none" for r in rs),
            "failures": dict(Counter(r["failure"] for r in rs if r["failure"])),
            "end": dict(Counter(r["end"] for r in rs))}
    return out


def table_ii(rows: list[dict]) -> dict:
    out = {}
    for kind in KINDS:
        out[kind] = {}
        for _, _, b in NEST_BINS:
            rs = [r for r in rows if r["kind"] == kind and r["bin"] == b]
            out[kind][b] = {"n": len(rs), "held": sum(r["held"] for r in rs),
                            "not_held": sum(not r["held"] for r in rs),
                            "end": dict(Counter(r["end"] for r in rs))}
    return out


def report(cells: dict[str, dict], dev: bool) -> dict:
    """Both readings for one set of shifts (development or final, never both)."""
    uj, ex, problems = [], [], []
    for name in sorted(cells):
        a, b, p = cases(name, cells[name])
        uj += a
        ex += b
        problems += p
    du, de = _distinct(uj, "t", "tilt_deg"), _distinct(ex, "failed_t", "nest_tilt_deg")
    return {
        "note": NOTE, "shifts": "development" if dev else "final",
        "bins": {"held_tilt_deg": [b for *_, b in HELD_BINS],
                 "nest_tilt_deg": [b for *_, b in NEST_BINS]},
        "second_insertion_by_held_tilt": {
            "per_cell": {n: table_i([r for r in uj if r["cell"] == n]) for n in sorted(cells)},
            "pooled": table_i(uj), "pooled_distinct": table_i(du)},
        "extra_unloads_by_nest_tilt": {
            "per_cell": {n: table_ii([r for r in ex if r["cell"] == n]) for n in sorted(cells)},
            "pooled": table_ii(ex), "pooled_distinct": table_ii(de)},
        "unjams": uj, "extra_unloads": ex, "problems": problems}


def markdown(block: dict) -> list[str]:
    i, ii = block["second_insertion_by_held_tilt"], block["extra_unloads_by_nest_tilt"]
    hb, nb = block["bins"]["held_tilt_deg"], block["bins"]["nest_tilt_deg"]
    L = ["", f"## Tilt after a failed insertion ({block['shifts']} shifts; descriptive only)", "",
         f"{block['note']}.", "",
         "(i) The insertion after an unjam that held, by the held tilt (deg): seated of n "
         "(none: no next insertion).", "",
         "| scope | " + " | ".join(hb) + " | unjams not held |",
         "|---|" + "---|" * (len(hb) + 1)]
    scopes = [*i["per_cell"].items(), ("pooled", i["pooled"]),
              ("pooled, distinct", i["pooled_distinct"])]
    for name, t in scopes:
        cols = [f"{c['seated']} of {c['n']}" + (f" ({c['none']} none)" if c["none"] else "")
                for c in (t["bins"][b] for b in hb)]
        L.append(f"| {name} | " + " | ".join(cols) + f" | {t['not_held']} |")
    L += ["", "(ii) The extra unloads, by the module's tilt in the nest after the failed unload "
          "(deg): held of n.", "",
          "| scope | kind | " + " | ".join(nb) + " |", "|---|---|" + "---|" * len(nb)]
    scopes = [*ii["per_cell"].items(), ("pooled", ii["pooled"]),
              ("pooled, distinct", ii["pooled_distinct"])]
    for name, t in scopes:
        for kind in KINDS:
            L.append(f"| {name} | {kind} | "
                     + " | ".join(f"{t[kind][b]['held']} of {t[kind][b]['n']}" for b in nb)
                     + " |")
    if block["problems"]:
        L += ["", "Records skipped: " + "; ".join(block["problems"])]
    return L
