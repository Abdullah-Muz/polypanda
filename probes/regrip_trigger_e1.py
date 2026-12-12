"""A READING for an UNAPPROVED proposal (docs/v4_x_learned_unload_proposal.md on v44-candidates,
section 2, reading 1; docs/future_place_tolerance.md section 5): reading (e1), the cost of a
conditional scripted re-grip, priced OFFLINE from committed probe rows. No simulation, no
training. It decides nothing and changes no lock, rule, target or set.

The rows (read with `git show`, never copied or changed):
  pilot 2, `cell_unload_r3b2_pilot_seed0`: results/v4/v42_unload_r3/r3b2_pilot_probe_{A,B}.json
      on v42-unload-r2 049f66c (training-stream probes: A 100 episodes, all testers; B 30, the
      drawer). Each row: `grip_belief_mm` (the cell's belief of the module's place in the hand
      at the grip, TCP frame: x along the pads, z along the fingers; what the place is told) and
      `in_hand_mm` (the true place); `time_s`. The script's rows are the same episodes.
  pilot 1, `cell_unload_r3b_pilot_seed0`: its place-gap replay under model Cb,
      results/v4/v42_r3_post/diag_pilot1/policy_seed0_Cb.json on v42-r3-post 4da40bf (312
      place_dev_v1 episodes, each with one of pilot 1's 130 probe hand-offs; `b_mm` its grip
      belief, `success` the clamped locked place of seed 0). Pilot 1 fixes the band (the
      proposal: "Fix the gate's band on pilot 1's rows"); pilot 2 is priced with it.

A trigger: re-grip when |x_b| > X mm or z_b < Z mm (x_b, z_b: `grip_belief_mm`). The re-grip's
time T is not measured (no scripted re-grip of the cell has a committed time); the estimate and
its basis are in ESTIMATE below. Net per module = the paired unload time difference (learned
minus script, per episode; median and mean) + share x T. Break-even T* = gain / share.

  uv run python probes/regrip_trigger_e1.py --out results/future/place_tolerance/e1_regrip.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PILOT2 = ("049f66c", "results/v4/v42_unload_r3/r3b2_pilot_probe_{}.json")
PILOT1_CB = ("4da40bf", "results/v4/v42_r3_post/diag_pilot1/policy_seed0_Cb.json")
# the proposal's candidate (|x_b| > 2 mm or z_b < -2.2 mm, the place pool's lowest belief z,
# docs/future_place_tolerance.md 1.1 and 4.6) and nearby thresholds
X_MM = (1.5, 2.0, 2.5, 3.0, None)
Z_MM = (-1.5, -2.2, -3.0, None)
# The re-grip's time (s), NOT measured. Basis: the speed-matched scripts' medians
# (docs/v4_2_fair_baselines.md section 5, v42-integration): the cell's pick 6.80 s (approach from
# the carry posture, descent, the 0.6 s grip, lift), the place 6.85 s from the tray's stop (swing,
# guarded descent, paced set-down, release, rise). ScriptedTending.regrasp (scripted_tending.py)
# is a set-down on the bench at the same rail stop, the fingers opened (grip_steps, 0.6 s), a rise
# to the carry height, then pick_for: so about a set-down plus a pick.
ESTIMATE = {
    "low_s": 3.0,
    "low_basis": "an in-place re-grip at the place's stop: the module set down on a datum, "
                 "fingers opened (0.6 s), the hand moved to a known height, closed (0.6 s), "
                 "a short descent and rise; no swing, no camera. Not a primitive the cell has.",
    "central_s": 10.0,
    "central_basis": "ScriptedTending.regrasp at the speed-matched pace: a bench set-down "
                     "(swing, descent, release 0.6 s, rise; about half the place's 6.85 s, "
                     "~3.2 s) plus the cell's pick (6.80 s)",
    "high_s": 13.65,
    "high_basis": "a full scripted place (6.85 s) plus a full scripted pick (6.80 s)",
}


def git_json(commit: str, path: str) -> dict:
    return json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show",
                                               f"{commit}:{path}"]))


def trigger(b, x: float | None, z: float | None) -> bool:
    """Re-grip when |x_b| > x or z_b < z (a None side is off)."""
    return bool((x is not None and abs(b[0]) > x) or (z is not None and b[2] < z))


def rule_name(x, z) -> str:
    parts = ([f"|x_b|>{x:g}"] if x is not None else []) + ([f"z_b<{z:g}"] if z is not None else [])
    return " or ".join(parts) or "never"


def paired_dt(pol: list[dict], scr: list[dict]) -> np.ndarray:
    if [r["i"] for r in pol] != [r["i"] for r in scr]:
        raise ValueError("not the same episodes")
    return np.asarray([p["time_s"] - s["time_s"] for p, s in zip(pol, scr, strict=True)])


def pilot1_band() -> dict:
    """Pilot 1 under Cb: the clamped place's success among triggered and untriggered hand-offs
    (the band's evidence; the band is read on these rows, not on pilot 2's)."""
    rows = git_json(*PILOT1_CB)["rows"]
    out = {}
    for x in X_MM:
        for z in Z_MM:
            t = [r for r in rows if trigger(r["b_mm"], x, z)]
            u = [r for r in rows if not trigger(r["b_mm"], x, z)]
            out[rule_name(x, z)] = {
                "triggered": len(t), "triggered_placed": sum(bool(r["success"]) for r in t),
                "untriggered": len(u), "untriggered_placed": sum(bool(r["success"]) for r in u)}
    return {"source": f"{PILOT1_CB[0]}:{PILOT1_CB[1]}", "n": len(rows),
            "placed": sum(bool(r["success"]) for r in rows), "rules": out}


def pilot2(probe: str) -> dict:
    d = git_json(PILOT2[0], PILOT2[1].format(probe))
    pol, scr = d["policy_rows"], d["script_rows"]
    dt = paired_dt(pol, scr)
    b = np.asarray([r["grip_belief_mm"] for r in pol], dtype=float)
    t = np.asarray([r["in_hand_mm"] for r in pol], dtype=float)
    gain_med, gain_mean = float(np.median(dt)), float(np.mean(dt))
    rules = {}
    for x in X_MM:
        for z in Z_MM:
            k = sum(trigger(r["grip_belief_mm"], x, z) for r in pol)
            share = k / len(pol)
            net = {name: {"median_s": round(gain_med + share * ESTIMATE[f"{name}_s"], 3),
                          "mean_s": round(gain_mean + share * ESTIMATE[f"{name}_s"], 3)}
                   for name in ("low", "central", "high")}
            rules[rule_name(x, z)] = {
                "triggered": k, "n": len(pol), "share": round(share, 4),
                "breakeven_regrip_s": (round(-gain_med / share, 2) if k else None),
                "net_per_module_s": net}
    by_tester = {}
    for tname in sorted({r["tester"] for r in pol}):
        idx = [i for i, r in enumerate(pol) if r["tester"] == tname]
        by_tester[tname] = {
            "n": len(idx), "dt_median_s": round(float(np.median(dt[idx])), 3),
            "x_b_abs_gt2": int(sum(abs(b[i, 0]) > 2.0 for i in idx)),
            "z_b_lt_m2.2": int(sum(b[i, 2] < -2.2 for i in idx)),
            "either": int(sum(trigger(b[i], 2.0, -2.2) for i in idx))}
    return {
        "source": f"{PILOT2[0]}:{PILOT2[1].format(probe)}",
        "n": len(pol), "policy_success": sum(bool(r["success"]) for r in pol),
        "dt_learned_minus_script_s": {"median": round(gain_med, 3), "mean": round(gain_mean, 3)},
        "grip_belief_mm_median_signed": [round(float(v), 3) for v in np.median(b, 0)],
        "grip_belief_mm_median_abs": [round(float(v), 3) for v in np.median(np.abs(b), 0)],
        "in_hand_mm_median_signed": [round(float(v), 3) for v in np.median(t, 0)],
        # the proposal's counts (section 2.1): past 2 mm along the pads, below -2 mm along the
        # fingers, both by the grip belief and by the true place
        "counts": {"abs_x_b_gt2": int((np.abs(b[:, 0]) > 2).sum()),
                   "abs_x_true_gt2": int((np.abs(t[:, 0]) > 2).sum()),
                   "z_b_lt_m2": int((b[:, 2] < -2).sum()),
                   "z_true_lt_m2": int((t[:, 2] < -2).sum()),
                   "z_b_lt_m2.2": int((b[:, 2] < -2.2).sum())},
        "by_tester": by_tester, "rules": rules}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    A, B = pilot2("A"), pilot2("B")
    res = {"what": "A READING for an UNAPPROVED proposal: reading (e1), a conditional scripted "
                   "re-grip priced offline from committed probe rows; decides nothing, changes "
                   "no lock, rule, target or set",
           "trigger": "re-grip when |x_b| > X or z_b < Z (grip_belief_mm, TCP frame, mm)",
           "regrip_time_estimate": ESTIMATE, "pilot1_band_Cb": pilot1_band(),
           "pilot2": {"A": A, "B": B}}
    # the two probes pooled (130 hand-offs, as the proposal counts them)
    pooled = {}
    for name in A["rules"]:
        k = A["rules"][name]["triggered"] + B["rules"][name]["triggered"]
        pooled[name] = {"triggered": k, "n": A["n"] + B["n"]}
    res["pilot2_pooled_counts"] = pooled
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for probe, d in (("A", A), ("B", B)):
        print(probe, d["n"], d["dt_learned_minus_script_s"], d["counts"], d["by_tester"])
        for name, r in d["rules"].items():
            print(f"  {name:24s} {r['triggered']:3d}/{r['n']} T*={r['breakeven_regrip_s']} "
                  f"net(3/10/13.65 s, median)="
                  f"{[r['net_per_module_s'][k]['median_s'] for k in ('low', 'central', 'high')]}")
    print("pilot 1 Cb band:")
    for name, r in res["pilot1_band_Cb"]["rules"].items():
        print(f"  {name:24s} trig {r['triggered_placed']}/{r['triggered']} "
              f"untrig {r['untriggered_placed']}/{r['untriggered']}")
    print("pooled:", {k: v["triggered"] for k, v in pooled.items()})


if __name__ == "__main__":
    main()
