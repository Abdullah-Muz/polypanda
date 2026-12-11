"""v4.2 unload round 3: variant B's pilot gate, READ ONLY (docs/v4_2_unload_r3.md section 4, with
section 7.3's item 6). It prints the gate's verdict from what the pilot's chain left; it writes,
moves or launches nothing, and reads no evaluation set.

Its inputs (all read only):
- the round-3 chain log (`chain.log`): the pilot's training exit, its probes' exits, `R3B PILOT
  DONE`;
- the probes (`r3b_pilot_probe_A.json`: 100 episodes, all testers, reset seeds 730000+;
  `r3b_pilot_probe_B.json`: 30 at the drawer TB, 740000+), probes/ur2_pilot_reading.py's output on
  the unload branch;
- the pilot run's training-stream validation (`<run>/eval/cells.jsonl`, 60 episodes per
  validation) for item 1, and its `curriculum.jsonl` for a read-only note.

The gate, as committed (GO to variant B's three seeds only if every item holds):
  1. validation at least 58/60 at each of 3.9M and 4M, no episode over 50 N (damage) at either;
  2. probe B at least 29/30;
  3. no 2 ms nest-force spike over 50 N in probe A or B (the policy's 130 episodes);
  4. probe A: (a) at least 99/100 and not significantly more failures than the script (exact
     McNemar: more policy-only failures with p < 0.05 fails); (b) the paired median time (policy -
     script, both successful) at most -0.5 s with its 95 % bootstrap interval wholly below 0;
  5. in each of probe A and B, the median |z| (along the fingers) at the hand-off over the
     policy's successes at most 3.0 mm (`in_hand_at_handoff.policy.along_fingers_z_mm.
     abs_p50_p90_max[0]`);
  6. in each of probe A and B, the median |x_b| (the cell's belief along the pads at the grip)
     over the policy's successes at most 0.5 mm (`cell_belief_at_grip.policy.
     x_abs_p50_p90_max[0]`).
Anything missing or malformed counts as not met, never as met. Until the chain says the pilot is
done (with exit 0 for training and both probes), the verdict is PENDING.

2026-12-11: `--pilot b2` (the default) reads the second B pilot (cell_unload_r3b2_pilot_seed0, its
lines and probes tagged r3b2), by the same gate; `--pilot b` reads pilot 1 as before.

  python scripts/r3_pilot_gate.py [--pilot b|b2] [--logs DIR] [--run DIR] [--json]
Exit code: 0 GO, 1 NO-GO, 2 PENDING. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

HOME = Path.home()
# 2026-12-11: two pilots. "b" is pilot 1 (NO-GO, 2026-12-11; its reading stays reproducible),
# "b2" the second and final B pilot (the corrected cost; the user, 2026-12-11). Each sets the
# run's name, the chain's tag (its lines and its probe files) and the paths; `use` selects one.
PILOTS = {
    "b": {"name": "cell_unload_r3b_pilot_seed0", "tag": "r3b",
          "logs": HOME / "scratch" / "logs" / "v42_unload_r3"},
    "b2": {"name": "cell_unload_r3b2_pilot_seed0", "tag": "r3b2",
           "logs": HOME / "scratch" / "logs" / "v42_unload_r3"},
}
RUNS_DIR = HOME / "projects" / "polypanda" / "runs"

LAST_TWO = (3_900_000, 4_000_000)      # item 1: the last two validations of the 4M run
VAL_N, VAL_MIN = 60, 58
B_N, B_MIN = 30, 29                    # item 2
FORCE_N = 50.0                         # item 3 (and item 1's damage)
A_N, A_MIN, ALPHA = 100, 99, 0.05      # item 4a
TIME_MAX_S = -0.5                      # item 4b
Z_MAX_MM = 3.0                         # item 5
XB_MAX_MM = 0.5                        # item 6
CARRY_M = 0.3                          # the carry start (read, not gated)


def use(pilot: str) -> None:
    """Select a pilot: its run name, chain tag, probe files and default paths (module state)."""
    global PILOT, NAME, TAG, LOGS, RUN, PROBES
    p = PILOTS[pilot]
    PILOT, NAME, TAG, LOGS = pilot, p["name"], p["tag"], p["logs"]
    RUN = RUNS_DIR / NAME
    PROBES = {"A": {"file": f"{TAG}_pilot_probe_A.json", "n": A_N, "seed0": 730000,
                    "tester": None},
              "B": {"file": f"{TAG}_pilot_probe_B.json", "n": B_N, "seed0": 740000,
                    "tester": "TB"}}


use("b2")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p (scripts/evaluate_place_policy_dev.mcnemar_exact's formula)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def chain_state(text: str) -> dict:
    """The selected pilot's lines in the round-3 chain log (launch_r3b_pilot.sh's form, with the
    pilot's tag: `r3b pilot start`, `R3B PILOT DONE`; pilot 2: `r3b2 ...`, `R3B2 ...`)."""
    def code(pat):
        m = re.findall(pat, text, flags=re.M)
        return int(m[-1]) if m else None
    return {"started": bool(re.search(rf"^{TAG} pilot start ", text, flags=re.M)),
            "train_exit": code(rf"^{NAME} train ended .* exit (-?\d+)\s*$"),
            "no_final_model": bool(re.search(rf"^{NAME} NO final_model", text, flags=re.M)),
            "probe_B_exit": code(rf"^{TAG} pilot probe B exit (-?\d+) "),
            "probe_A_exit": code(rf"^{TAG} pilot probe A exit (-?\d+) "),
            "done": bool(re.search(rf"^{TAG.upper()} PILOT DONE", text, flags=re.M))}


def read_validations(path: Path) -> dict[int, dict]:
    """eval/cells.jsonl: one line per validation, keyed by its step count rounded to 100k."""
    out: dict[int, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.strip():
            v = json.loads(line)
            out[int(round(v["timesteps"] / 100_000) * 100_000)] = v
    return out


def item(ok: bool, value, bar: str) -> dict:
    return {"met": bool(ok), "value": value, "bar": bar}


def gate_validation(vals: dict[int, dict]) -> dict:
    got, ok = {}, True
    for t in LAST_TWO:
        v = vals.get(t)
        if v is None:
            got[t], ok = "missing", False
            continue
        dmg = v.get("damage_episodes")
        got[t] = f"{v.get('success')}/{v.get('n')}, over 50 N: {dmg}"
        ok = ok and v.get("n") == VAL_N and (v.get("success") or 0) >= VAL_MIN and dmg == 0
    return item(ok, got, f">= {VAL_MIN}/{VAL_N} at 3.9M and 4M, none over 50 N")


def probe_identity(name: str, p: dict) -> list[str]:
    """What is wrong with a probe file for this gate (empty if it is the committed probe)."""
    want, s = PROBES[name], p.get("summary", {})
    bad = []
    spec = str(s.get("spec", ""))
    if spec != f"{NAME}@final" and not spec.endswith(f"/{NAME}@final"):
        bad.append(f"spec {s.get('spec')!r} is not the pilot's final checkpoint")
    if s.get("n") != want["n"] or len(p.get("policy_rows", [])) != want["n"]:
        bad.append(f"n {s.get('n')} (rows {len(p.get('policy_rows', []))}), not {want['n']}")
    if s.get("seed0") != want["seed0"]:
        bad.append(f"seed0 {s.get('seed0')}, not {want['seed0']}")
    if s.get("tester") != want["tester"]:
        bad.append(f"tester {s.get('tester')!r}, not {want['tester']!r}")
    if len(p.get("script_rows", [])) != len(p.get("policy_rows", [])):
        bad.append("the script's rows do not pair with the policy's")
    return bad


def successes(p: dict) -> int:
    return sum(bool(r.get("success")) for r in p.get("policy_rows", []))


def spikes(p: dict) -> int:
    return sum((r.get("peak_force") or 0.0) > FORCE_N for r in p.get("policy_rows", []))


def dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict | list):
            return None
        try:
            d = d[k]
        except (KeyError, IndexError, TypeError):
            return None
    return d


def gate(state: dict, probes: dict[str, dict | None], vals: dict[int, dict]) -> dict:
    """Every item, and the verdict: PENDING until the chain is done with exit 0 and both probes
    exist; then GO only if every item is met."""
    pending = []
    if not state["done"]:
        pending.append(f"the chain has no '{TAG.upper()} PILOT DONE' yet")
    for k in ("train_exit", "probe_B_exit", "probe_A_exit"):
        if state["done"] and state[k] != 0:
            pending.append(f"{k} is {state[k]} (not 0)")
    if state["no_final_model"]:
        pending.append("the chain says NO final_model")
    for k, p in probes.items():
        if p is None:
            pending.append(f"probe {k}'s JSON is missing")
    if not vals:
        pending.append("no validation read (the run's eval/cells.jsonl is missing or empty)")
    items: dict = {}
    A, B = probes.get("A"), probes.get("B")
    items["1_validation"] = gate_validation(vals)
    wrong = {k: probe_identity(k, p) for k, p in probes.items() if p is not None}
    items["0_probe_files"] = item(all(p is not None for p in probes.values())
                                  and not any(wrong.values()), wrong or "missing",
                                  "the committed probes A (100, 730000+) and B (30 TB, 740000+)")
    if B is not None:
        nb = len(B.get("policy_rows", []))
        items["2_probe_B"] = item(successes(B) >= B_MIN and nb == B_N,
                                  f"{successes(B)}/{nb}", f">= {B_MIN}/{B_N}")
    if A is not None and B is not None:
        items["3_no_spike"] = item(spikes(A) + spikes(B) == 0,
                                   {"A": spikes(A), "B": spikes(B)}, "0 over 50 N in 130")
    if A is not None and len(A.get("policy_rows", [])) != len(A.get("script_rows", [])):
        items["4a_probe_A_reliable"] = item(False, "the script's rows do not pair", "paired rows")
    elif A is not None:
        P, S = A["policy_rows"], A["script_rows"]
        b = sum(not p["success"] and s["success"] for p, s in zip(P, S, strict=True))
        c = sum(p["success"] and not s["success"] for p, s in zip(P, S, strict=True))
        pv = mcnemar_exact(b, c)
        worse = b > c and pv < ALPHA
        items["4a_probe_A_reliable"] = item(
            successes(A) >= A_MIN and len(P) == A_N and not worse,
            {"policy": f"{successes(A)}/{len(P)}", "only_policy": b, "only_script": c,
             "mcnemar_p": round(pv, 4),
             "probe_summary_p": dig(A, "summary", "paired", "U1", "mcnemar_exact_p")},
            f">= {A_MIN}/{A_N}, not more failures than the script at p < {ALPHA}")
        t = dig(A, "summary", "paired", "U2_time", "all") or {}
        med, ci = t.get("median_s"), t.get("ci95_s")
        items["4b_probe_A_faster"] = item(
            med is not None and ci is not None and med <= TIME_MAX_S and ci[1] < 0,
            {"median_s": med, "ci95_s": ci, "n": t.get("n")},
            f"paired median <= {TIME_MAX_S} s, 95 % CI wholly below 0")
    for k, key, bar, lim in (
            ("5", ("in_hand_at_handoff", "policy", "along_fingers_z_mm", "abs_p50_p90_max", 0),
             f"median |z| <= {Z_MAX_MM} mm in each of A and B", Z_MAX_MM),
            ("6", ("cell_belief_at_grip", "policy", "x_abs_p50_p90_max", 0),
             f"median |x_b| <= {XB_MAX_MM} mm in each of A and B", XB_MAX_MM)):
        got = {n: (dig(p, "summary", *key) if p is not None else None)
               for n, p in probes.items()}
        ok = all(v is not None and v <= lim for v in got.values())
        items[f"{k}_{'z_fingers' if k == '5' else 'belief_x_pads'}"] = item(ok, got, bar)
    if pending:
        verdict = "PENDING"
    else:
        verdict = "GO" if all(v["met"] for v in items.values()) else "NO-GO"
    return {"verdict": verdict, "pending": pending, "items": dict(sorted(items.items())),
            "failed": sorted(k for k, v in items.items() if not v["met"])}


def read_not_gated(probes: dict[str, dict | None], curriculum: Path) -> dict:
    """Section 4's and 7.3's reported values: signed medians and counts over 3 mm per axis, the
    belief's p90, signed median and count over 0.5 mm, the true |x| at the hand-off, the script's
    of each; U3; the refused moving grips; the tilt; the curriculum's arrival at the carry start."""
    out: dict = {}
    for n, p in probes.items():
        if p is None:
            continue
        s = p.get("summary", {})
        r: dict = {}
        for actor in ("policy", "script"):
            h = dig(s, "in_hand_at_handoff", actor) or {}
            r[actor] = {
                "pads_x_true": {k: dig(h, "along_pads_x_mm", k)
                                for k in ("median_signed", "abs_p50_p90_max", "over_3mm")},
                "fingers_z": {k: dig(h, "along_fingers_z_mm", k)
                              for k in ("median_signed", "abs_p50_p90_max", "over_3mm")},
                "belief_x_at_grip": dig(s, "cell_belief_at_grip", actor),
                "tilt_in_hand_deg_p50_p90_max": dig(s, actor, "tilt_in_hand_deg_p50_p90_max"),
                "grip_refused_moving_episodes": dig(s, actor, "grip_refused_moving_episodes")}
        r["U3_nest_force_p90"] = dig(s, "paired", "U3_nest_force_p90")
        out[f"probe_{n}"] = r
    arrive = None
    if curriculum.exists():
        for line in curriculum.read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                if (c.get("high_m") or 0) >= CARRY_M - 1e-9:
                    arrive = c.get("timesteps")
                    break
    out["curriculum_carry_start_at_steps"] = arrive
    return out


def read_all(logs: Path, run: Path) -> dict:
    chain = logs / "chain.log"
    state = chain_state(chain.read_text() if chain.exists() else "")
    probes = {}
    for k, v in PROBES.items():
        f = logs / v["file"]
        probes[k] = json.loads(f.read_text()) if f.exists() else None
    vals = read_validations(run / "eval" / "cells.jsonl")
    res = gate(state, probes, vals)
    res["pilot"] = {"pilot": PILOT, "run": NAME, "tag": TAG}
    res["chain"] = state
    res["validations_seen"] = sorted(vals)[-3:]
    res["read_not_gated"] = read_not_gated(probes, run / "curriculum.jsonl")
    res["inputs"] = {"chain": str(chain), "probes": {k: str(logs / v["file"])
                                                     for k, v in PROBES.items()},
                     "validation": str(run / "eval" / "cells.jsonl")}
    return res


def show(res: dict) -> str:
    lines = [f"VARIANT B PILOT GATE (docs/v4_2_unload_r3.md 4 and 7.3), {res['pilot']['run']}: "
             f"{res['verdict']}"]
    for p in res["pending"]:
        lines.append(f"  pending: {p}")
    for k, v in res["items"].items():
        lines.append(f"  [{'met' if v['met'] else 'NOT MET'}] {k}: {v['value']}  (bar: {v['bar']})")
    if res["verdict"] == "NO-GO":
        lines.append(f"  failed: {', '.join(res['failed'])}")
    lines.append("read, not gated:")
    lines.append(json.dumps(res["read_not_gated"], indent=1))
    lines.append(f"chain: {res['chain']}; last validations seen: {res['validations_seen']}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", choices=sorted(PILOTS), default="b2",
                    help="b: pilot 1 (cell_unload_r3b_pilot_seed0); b2: pilot 2 (default)")
    ap.add_argument("--logs", type=Path, default=None, help="default: the pilot's logs")
    ap.add_argument("--run", type=Path, default=None, help="default: the pilot's run dir")
    ap.add_argument("--json", action="store_true", help="print the reading as JSON")
    a = ap.parse_args()
    use(a.pilot)
    res = read_all(a.logs or LOGS, a.run or RUN)
    print(json.dumps(res, indent=1, default=str) if a.json else show(res))
    return {"GO": 0, "NO-GO": 1}.get(res["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
