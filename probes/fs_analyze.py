"""v4.2 speed-matched scripts: tables of the fs_*.py runs (docs/v4_2_fair_baselines.md).

  uv run python probes/fs_analyze.py chain <fs_chain jsons> [--ref today]
  uv run python probes/fs_analyze.py present <fs_present jsons>
  uv run python probes/fs_analyze.py pick <evaluate_cell_pick reproduce jsons, one per setting>

Rates with Wilson 95 % intervals; times and forces as median / p90 / max; the paired time
difference against `--ref` (median and its p10-p90)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bl_common import rate  # noqa: E402


def q3(xs, nd: int = 2) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    return " / ".join(f"{np.percentile(xs, p):.{nd}f}" for p in (50, 90, 100))


def over(xs, t) -> str:
    return rate(sum(x > t for x in xs), len(xs))


def chain(paths: list[str], ref: str, rename: dict | None = None) -> dict:
    """Rows of the same episode in several files are joined (their settings side by side);
    `rename` (file stem -> {setting: new name}) tells apart a setting run twice."""
    merged: dict[int, dict] = {}
    for p in paths:
        ren = (rename or {}).get(Path(p).stem, {})
        for r in json.loads(Path(p).read_text())["rows"]:
            m = merged.setdefault(r["i"], {"i": r["i"], "tester": r["tester"], "by": {}})
            m["by"].update({ren.get(k, k): v for k, v in r["by"].items()})
    rows = [merged[i] for i in sorted(merged)]
    names = list(dict.fromkeys(k for r in rows for k in r["by"]))
    out = {}
    for name in names:
        us = [r["by"][name]["unload"] for r in rows if name in r["by"]]
        ps = [r["by"][name]["place"] for r in rows if "place" in r["by"].get(name, {})]
        n = len(us)
        s = {"unloads": n,
             "unload_cleared": rate(sum(u["cleared"] for u in us), n),
             "unload_jammed": rate(sum(u["stretch_in_nest_mm"] > 2.0 for u in us), n),
             "unload_cocked_nest": rate(sum(u["tilt_in_nest_deg"] > 2.0 for u in us), n),
             "unload_cocked_hand": rate(sum(u["tilt_in_hand_1s_deg"] > 2.0 for u in us), n),
             "unload_force": q3([u["peak_force"] for u in us], 1),
             "unload_force_grip": q3([u.get("peak_force_grip") for u in us], 1),
             "unload_force_pull": q3([u.get("peak_force_held") for u in us], 1),
             "unload_force_over30": over([u["peak_force"] for u in us], 30),
             "unload_force_over50": over([u["peak_force"] for u in us], 50),
             "unload_tilt_hand": q3([u["tilt_in_hand_1s_deg"] for u in us]),
             "unload_time": q3([u["time_unload_s"] for u in us]),
             "unload_governed_steps": q3([u.get("governed_steps", 0) for u in us], 0),
             "unload_belief_height_err_mm": q3([u["belief_err_mm"][2] for u in us
                                                 if u.get("belief_err_mm")])}
        for t in ("TA", "TB", "TC"):
            ts = [r["by"][name]["unload"]["time_unload_s"] for r in rows
                  if r["tester"] == t and name in r["by"]]
            s[f"unload_time_{t}"] = q3(ts)
        m = len(ps)
        falses = sum(1 for p in ps for c in p.get("checks", [])
                     if c.get("called") and not c.get("truth"))
        ncheck = sum(len(p.get("checks", [])) for p in ps)
        s.update({"places": m,
                  "place_seated": rate(sum(p["outcome"] == "seated" for p in ps), m),
                  "place_outcomes": {o: sum(p["outcome"] == o for p in ps)
                                     for o in sorted({p["outcome"] for p in ps})},
                  "place_retries_0_1_2": [sum(p["retries"] == k for p in ps) for k in (0, 1, 2)],
                  "place_false_seated": rate(falses, ncheck),
                  "place_needless_retries": rate(sum(1 for p in ps for c in p.get("checks", [])[:-1]
                                                     if c.get("truth")), m),
                  "place_stops": rate(sum(p["stops"] > 0 for p in ps), m),
                  "place_force": q3([p["peak_force"] for p in ps], 1),
                  "place_force_over30": over([p["peak_force"] for p in ps], 30),
                  "place_force_over50": over([p["peak_force"] for p in ps], 50),
                  "place_time": q3([p["time_place_s"] for p in ps]),
                  "place_governed_steps": q3([p.get("governed_steps", 0) for p in ps], 0)})
        if ref in names and name != ref:
            du = [r["by"][name]["unload"]["time_unload_s"] - r["by"][ref]["unload"]["time_unload_s"]
                  for r in rows if name in r["by"] and ref in r["by"]]
            dp = [r["by"][name]["place"]["time_place_s"] - r["by"][ref]["place"]["time_place_s"]
                  for r in rows if "place" in r["by"].get(name, {})
                  and "place" in r["by"].get(ref, {})]
            s["unload_dt_vs_ref_p50_p10_p90"] = [round(float(np.percentile(du, q)), 2)
                                                for q in (50, 10, 90)]
            s["place_dt_vs_ref_p50_p10_p90"] = [round(float(np.percentile(dp, q)), 2)
                                               for q in (50, 10, 90)]
            # paired seated: gained / lost against the reference
            both = [(r["by"][name]["place"]["outcome"] == "seated",
                     r["by"][ref]["place"]["outcome"] == "seated") for r in rows
                    if "place" in r["by"].get(name, {}) and "place" in r["by"].get(ref, {})]
            s["place_seated_gained_lost"] = [sum(a and not b for a, b in both),
                                             sum(b and not a for a, b in both)]
        out[name] = s
    return out


def present(paths: list[str], ref: str) -> dict:
    rows = [r for p in paths for r in json.loads(Path(p).read_text())["rows"]]
    names = list(rows[0]["by"])
    out = {}
    for name in names:
        xs = [r["by"][name] for r in rows if name in r["by"]]
        n = len(xs)
        s = {"n": n, "label_seen": rate(sum(x["label_seen"] for x in xs), n),
             "label_seen_clean": rate(sum(x["label_seen_clean"] for x in xs), n),
             "front_held": sum(x["front_held"] for x in xs),
             "time": q3([x["time_s"] for x in xs]),
             "time_to_stop": q3([x["time_present_s"] for x in xs]),
             "capture_wait": q3([x["capture_wait_s"] for x in xs]),
             "tcp_speed_at_capture_mm_s": q3([x["v_tcp_capture_mm_s"] for x in xs]),
             "label_speed_at_capture_mm_s": q3([x["v_label_capture_mm_s"] for x in xs]),
             "governed_steps": q3([x["governed_steps"] for x in xs], 0)}
        if ref in names and name != ref:
            d = [r["by"][name]["time_s"] - r["by"][ref]["time_s"] for r in rows
                 if name in r["by"] and ref in r["by"]]
            s["dt_vs_ref_p50_p10_p90"] = [round(float(np.percentile(d, q)), 2)
                                         for q in (50, 10, 90)]
        out[name] = s
    return out


def pick(paths: list[str], ref: str) -> dict:
    out = {}
    runs = {Path(p).stem: json.loads(Path(p).read_text()) for p in paths}
    for name, d in runs.items():
        for who in ("cell", "actor"):
            xs = [r[who] for r in d["rows"]]
            n = len(xs)
            out[f"{name}:{who}"] = {
                "n": n, "success": rate(sum(x["success"] for x in xs), n),
                "held_right_way": rate(sum(x["held"] and x["right_way"] for x in xs), n),
                "time": q3([x["time_s"] for x in xs]),
                "offset_mm": q3([x["offset_mm"] for x in xs if x["held"]]),
                "tilt_deg": q3([x["tilt_deg"] for x in xs if x["held"]]),
                "peak_force": q3([x["peak_force"] for x in xs], 1),
                "pushed_mm": q3([x["pushed_mm"] for x in xs], 2)}
            if ref in runs and name != ref:
                other = {r["i"]: r[who] for r in runs[ref]["rows"]}
                dt = [r[who]["time_s"] - other[r["i"]]["time_s"] for r in d["rows"]
                      if r["i"] in other]
                out[f"{name}:{who}"]["dt_vs_ref_p50_p10_p90"] = [
                    round(float(np.percentile(dt, q)), 2) for q in (50, 10, 90)]
        both = [(r["actor"], r["cell"]) for r in d["rows"] if r["actor"]["held"]
                and r["cell"]["held"]]
        out[f"{name}:actor_vs_cell"] = {
            "time_diff_s": q3([a["time_s"] - c["time_s"] for a, c in both]),
            "grasp_diff_mm": q3([float(np.linalg.norm(np.asarray(a["grasp"]["rel_pos"])
                                                      - np.asarray(c["grasp"]["rel_pos"]))) * 1000
                                 for a, c in both], 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("chain", "present", "pick"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ref", default="today")
    ap.add_argument("--rename", help="chain: JSON {file stem: {setting: new name}}")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.what == "chain":
        res = chain(a.paths, a.ref, json.loads(a.rename) if a.rename else None)
    else:
        res = {"present": present, "pick": pick}[a.what](a.paths, a.ref)
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
