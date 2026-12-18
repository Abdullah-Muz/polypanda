"""v4.4 orchestration (NOT pre-registered; reads only): the gate readers of the v4.4
pre-registration (`docs/v4_4_preregistration.md`, the CANDIDATE at v44-candidates 7a55ac1, with
the user's decisions of 2026-12-18). Each reader applies one of its rules, exactly as written
there, to files other tools wrote, and returns its reading (a dict). Nothing is trained,
evaluated, drawn or launched here, and no GO file is ever written: a reading is the input to the
user's go, never the go.

  gate          section   input
  bias          2         probes/replay_bias_check.py's JSON, every check in order (the rechecks)
  pilot         3         the pilot's eval/cells.jsonl, the flipped-bin and the low-z records
  place-lock    3         each seed's place_dev_v2 / place_offcentre_dev_v1 rows, paired
  place-oneshot 3, 5      each seed's place_final_v2 / place_offcentre_final_v1 rows, paired
  unload-lock   4         each seed's unload_dev_v2 rows, its C2 replay through place v2, check
  unload-oneshot 4, 5     each seed's unload_final_v2 rows, paired with the script's
  chain         5         each seed's chain_final_v1 rows, the scripted chain's, the one-shots
  baseline      5         the baseline arm's chain rows: reported, no bar, never the learned result

Rows are the evaluators' (`scripts/evaluate_place_v42.py`, `evaluate_unload_policy_dev.py`, the
replay's): a JSON object with `rows` (each with `i`, `success`, `time_s`, and `failure`; the
chain's also `stage`) and, where the evaluator writes one, `summary.set` / `summary.set_digest`.
A probe's list of rows (probes/pr1_probe_ckpt.py writes a bare list) is wrapped first with its
parameters (`wrap`), so that the reader checks what was run rather than trusting a flag.

  python -m polypanda.evaluation.v44_gates <gate> --in <spec.json> --out <reading.json>
  python -m polypanda.evaluation.v44_gates wrap --rows <probe.json> --meta k=v ... --out <json>

A spec names the files (see each `read_*`); every path in it is read, hashed (sha256, 16 hex)
and recorded in the reading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

PREREG = "docs/v4_4_preregistration.md"
PREREG_AT = "7a55ac1"                    # the candidate these rules are read from
SEEDS = (0, 1, 2)
ALPHA = 0.05                             # section 0: exact McNemar, p < 0.05
BOOT_SEED = 20261204                     # section 0: scripts/place_v42_report.py's
BOOT_N = 10_000

# section 2: the bias check
BIAS_SEEDS = (780000, 780199)
BIAS_N = 20
BIAS_RECHECKS = 9
BIAS_CELLS = ((-5.0, 0.0), (0.0, 0.0), (5.0, 0.0), (0.0, -4.0), (-5.0, -4.0), (5.0, -4.0))
BIAS_MEDIAN_TOL_MM = 0.3
BIAS_SPREAD_TOL_MM = 0.75
PAD_CORRECTION_MM = -0.8                 # section 2: "from v4.4 it puts it at u - 0.8 mm"

# section 3: the place v2 pilot
PILOT_STEPS = 1_000_000
PILOT_EVERY = 50_000
TRAYS_BY = 500_000                       # the user, 2026-12-18: at or before 500k
KEPT_FROM = 600_000
TRAY_MAX_FAIL = 1
BIN_MAX_FAIL = 5                         # 14 of 19; another split: at most 5 bin failures
FLIPPED = {"seed0": 782150, "n": 24, "min_success": 23}
LOW_Z = {"seed0": 782000, "n": 100, "min_success": 95, "z_mm": -4.0, "x_mm": 0.0}

# section 3: place v2's lock and its one-shots
PLACE_DEV, PLACE_OFF_DEV = ("place_dev_v2", 312), ("place_offcentre_dev_v1", 312)
PLACE_FINAL, PLACE_OFF_FINAL = ("place_final_v2", 624), ("place_offcentre_final_v1", 624)
DEV_MAX_FAIL, DEV_V42_MARGIN = 3, 2
FINAL_MAX_FAIL, FINAL_V42_MARGIN = 5, 3
TIME_BAR_S = 0.2

# section 4: unload v2
UNLOAD_DEV, UNLOAD_FINAL = ("unload_dev_v2", 200), ("unload_final_v2", 300)
UNLOAD_DEV_MAX_FAIL = 2
UNLOAD_FINAL_MIN_SUCCESS = 297
T1_LOSS_MIN = 4                          # 4 of 312
CHECK_N = 40

# section 5: the chain
CHAIN = ("chain_final_v1", 1200)
CHAIN_MAX_FAIL = 15                      # the user, 2026-12-18: at most 15 in 1,200 per seed
WIN_S = -0.5
HEADLINE = "the learned chain works"


# --- statistics (section 0) ----------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95 % interval of k in n (scripts/place_v42_report.py's)."""
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar on the discordant pairs (scripts/place_v42_report.py's)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def discordant(a: list[dict], b: list[dict]) -> tuple[int, int]:
    """(failed in `a` only, failed in `b` only), episode by episode; refuses other episodes."""
    if [r["i"] for r in a] != [r["i"] for r in b]:
        raise ValueError("not the same episodes, in the same order")
    return (sum(not x["success"] and y["success"] for x, y in zip(a, b, strict=True)),
            sum(x["success"] and not y["success"] for x, y in zip(a, b, strict=True)))


def failures(rows: list[dict]) -> int:
    return sum(not r["success"] for r in rows)


def not_worse(a: list[dict], b: list[dict]) -> dict:
    """Section 0: `a` misses only with more failures than `b` and exact McNemar p < 0.05."""
    only_a, only_b = discordant(a, b)
    p = mcnemar_exact(only_a, only_b)
    return {"only_this": only_a, "only_other": only_b, "p": round(p, 4),
            "holds": not (only_a > only_b and p < ALPHA)}


def paired_time(a: list[dict], b: list[dict]) -> dict:
    """Section 0's paired time: the median of (a - b) over the episodes both succeed on; its 95 %
    CI a paired bootstrap of 10,000 resamples with a fresh numpy default_rng(20261204) (as
    scripts/place_v42_report.py's first use of it)."""
    discordant(a, b)                                  # the same episodes
    d = np.array([x["time_s"] - y["time_s"] for x, y in zip(a, b, strict=True)
                  if x["success"] and y["success"]], dtype=float)
    if not len(d):
        return {"n": 0, "median_s": None, "ci95_s": None}
    rng = np.random.default_rng(BOOT_SEED)
    meds = np.median(d[rng.integers(len(d), size=(BOOT_N, len(d)))], axis=1)
    return {"n": int(len(d)), "median_s": round(float(np.median(d)), 3),
            "ci95_s": [round(float(x), 3) for x in np.percentile(meds, [2.5, 97.5])]}


# --- inputs --------------------------------------------------------------------------------------
def rows_of(run: dict, want: tuple[str, int] | None = None) -> list[dict]:
    """An evaluation's rows, refused unless it is the set `want` = (name, n) when it names its set,
    and holds exactly n episodes i = 0..n-1."""
    rows = run["rows"] if isinstance(run, dict) else run
    if want is not None:
        name, n = want
        s = (run.get("summary") or {}).get("set") if isinstance(run, dict) else None
        if s is not None and s != name:
            raise ValueError(f"an evaluation of {s}, not {name}")
        if [r["i"] for r in rows] != list(range(n)):
            raise ValueError(f"{name}: {len(rows)} rows, not episodes 0-{n - 1} in order")
    return rows


def same_set(*runs: dict) -> None:
    """Refuses runs whose recorded set digests differ (a run that records none is not checked)."""
    ds = {(r.get("summary") or {}).get("set_digest") for r in runs if isinstance(r, dict)} - {None}
    if len(ds) > 1:
        raise ValueError(f"paired runs on different set digests: {sorted(ds)}")


def by_stage(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if not r["success"]:
            k = str(r.get("stage"))
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _realized_by_sign(rows: list[dict]) -> dict | None:
    """Section 2 / 8: realized offsets, by sign (median and the counts < 0, = 0, > 0 per axis),
    when the rows carry `realized_mm` [x, y, z]."""
    r = [x["realized_mm"] for x in rows if x.get("realized_mm") is not None]
    if not r:
        return None
    a = np.asarray(r, dtype=float)
    out = {}
    for ax, k in (("x", 0), ("z", 2)):
        v = a[:, k]
        out[ax] = {"median_mm": round(float(np.median(v)), 3), "negative": int((v < 0).sum()),
                   "zero": int((v == 0).sum()), "positive": int((v > 0).sum())}
    return out


# --- section 2: the bias check ------------------------------------------------------------------
def read_bias_check(checks: list[dict]) -> dict:
    """Section 2, the bias check (binding before any replay, top-up or grid hand-off): every
    check in the order run. Each must be probes/replay_bias_check.py's output with section 2's
    parameters: the six cells (x -5, 0, +5 at z 0; z -4 at x 0; x -5 and +5 at z -4), 20
    episodes per cell, both envs (`place`, `script`), the pad correction -0.8 mm, the tolerances
    0.3 (median) and 0.75 mm (p10 and p90) of the residual, the first check on 780000-780019 and
    each recheck on the next unused 20 (at most 9 rechecks, all within 780000-780199). Every cell
    and axis is re-judged here from the summary's residuals (not from its `pass`). PASS at the
    first check that passes; FAIL_FIX_AND_RECHECK while rechecks are left (the correction is fixed:
    tooling, not a round); TO_THE_USER after the tenth fails (nothing that uses `moved_handoff`
    runs, and nothing is drawn, until the user decides)."""
    problems, history = [], []
    for k, c in enumerate(checks):
        want_seed = BIAS_SEEDS[0] + k * BIAS_N
        bad = []
        if c.get("seed") != want_seed:
            bad.append(f"seed {c.get('seed')}, not the next unused {want_seed}")
        if c.get("n") != BIAS_N:
            bad.append(f"n {c.get('n')}, not {BIAS_N}")
        if sorted(c.get("envs") or []) != ["place", "script"]:
            bad.append(f"envs {c.get('envs')}, not both place and script")
        if sorted(tuple(map(float, x)) for x in c.get("cells") or []) != sorted(BIAS_CELLS):
            bad.append(f"cells {c.get('cells')}, not section 2's six")
        if c.get("pad_correction_mm") != PAD_CORRECTION_MM:
            bad.append(f"pad correction {c.get('pad_correction_mm')}, not {PAD_CORRECTION_MM}")
        s = c.get("summary") or {}
        if (s.get("median_tol_mm"), s.get("spread_tol_mm")) != (BIAS_MEDIAN_TOL_MM,
                                                                 BIAS_SPREAD_TOL_MM):
            bad.append("tolerances not 0.3 / 0.75 mm")
        ok = not bad
        fails = []
        envs = s.get("envs") or {}
        for env in ("place", "script"):
            cells = (envs.get(env) or {}).get("cells") or {}
            if len(cells) != len(BIAS_CELLS):
                ok = False
                fails.append(f"{env}: {len(cells)} cells")
            for key, cell in cells.items():
                for ax in ("x", "z"):
                    r = cell[f"residual_{ax}"]
                    good = (r["n"] == BIAS_N and abs(r["median"]) <= BIAS_MEDIAN_TOL_MM
                            and abs(r["p10"]) <= BIAS_SPREAD_TOL_MM
                            and abs(r["p90"]) <= BIAS_SPREAD_TOL_MM)
                    if not good:
                        ok = False
                        fails.append(f"{env} {key} {ax}: median {r['median']}, p10 {r['p10']}, "
                                     f"p90 {r['p90']} (n {r['n']})")
        history.append({"check": k, "seed": c.get("seed"), "pass": ok and not bad,
                        "refused": bad, "failing": fails})
        problems += [f"check {k}: {b}" for b in bad]
        if bad:
            break
        if ok:
            break
    passed = bool(history) and history[-1]["pass"]
    if problems:
        verdict = "REFUSED"
    elif passed:
        verdict = "PASS"
    elif len(checks) >= 1 + BIAS_RECHECKS:
        verdict = "TO_THE_USER"
    elif not checks:
        verdict = "NOT_RUN"
    else:
        verdict = "FAIL_FIX_AND_RECHECK"
    extra = len(checks) - len(history)
    if extra and verdict == "PASS":
        problems.append(f"{extra} check(s) after the first pass: a pass ends the checks")
        verdict = "REFUSED"
    return {"rule": f"{PREREG} section 2 (the bias check)", "verdict": verdict,
            "checks": history, "problems": problems,
            "rechecks_left": max(0, 1 + BIAS_RECHECKS - len(checks)),
            "next_seed": (BIAS_SEEDS[0] + len(checks) * BIAS_N
                          if verdict == "FAIL_FIX_AND_RECHECK" else None)}


# --- section 3: the place v2 pilot --------------------------------------------------------------
def _frac(s: str) -> tuple[int, int]:
    k, n = s.split("/")
    return int(k), int(n)


def read_pilot(cells: list[dict], flipped: dict, low_z: dict,
               steps: int = PILOT_STEPS) -> dict:
    """Section 3, the place v2 pilot's gate (GO if items 1 and 2 hold):

    1. round 2's pilot gate, each count explicit, on the 60 fixed training-stream episodes of
       every validation (its `eval/cells.jsonl`, every 50k to 1M):
       - the trays: at most 1 failure among the tray episodes (pass and rework together) at some
         validation at or before 500k, and at most 1 at every validation from 600k (the user's
         decision of 2026-12-18);
       - the bin: at least 14 of the 19 bin episodes at every validation from 600k (600k-1M, 9
         validations); with another split, at most 5 bin failures (the same rule);
       - the flipped bin: at least 23/24 on the final (1M) checkpoint, deterministic, 24 flipped
         bin episodes (`--where fail_bin --flipped yes`), reset seeds 782150-782173, one each;
    2. at least 95/100 placed at z -4 mm realized, corrected x at 0, reset seeds 782000-782099,
       deterministic, told model I's belief under C2.

    The split is read from the first validation and stated (round 2's: bin 19, pass 30, rework
    11). A validation missing, repeated, or with another split is refused (INCOMPLETE), as is a
    probe record with other parameters. Reported, not gating (the corner, the stochastic and
    other-bin probes, the 100 fresh): not read here."""
    problems = []
    want_t = list(range(PILOT_EVERY, steps + 1, PILOT_EVERY))
    got_t = [int(c["timesteps"]) for c in cells]
    if got_t != want_t:
        problems.append(f"validations at {got_t[:3]}...{got_t[-2:]} ({len(got_t)}), not every "
                        f"{PILOT_EVERY} to {steps} in order ({len(want_t)})")
    vals = []
    split = None
    for c in cells:
        k = {w: _frac(c["cells"][w]) for w in ("fail_bin", "pass_tray", "rework_tray")}
        sp = {w: n for w, (_, n) in k.items()}
        split = split or sp
        if sp != split:
            problems.append(f"{c['timesteps']}: split {sp}, not the first validation's {split}")
        vals.append({"timesteps": int(c["timesteps"]),
                     "tray_failures": sum(k[w][1] - k[w][0] for w in ("pass_tray", "rework_tray")),
                     "tray_episodes": k["pass_tray"][1] + k["rework_tray"][1],
                     "bin_failures": k["fail_bin"][1] - k["fail_bin"][0],
                     "bin_episodes": k["fail_bin"][1]})
    early = [v for v in vals if v["timesteps"] <= TRAYS_BY]
    late = [v for v in vals if v["timesteps"] >= KEPT_FROM]
    trays_reached = [v["timesteps"] for v in early if v["tray_failures"] <= TRAY_MAX_FAIL]
    trays_kept = bool(late) and all(v["tray_failures"] <= TRAY_MAX_FAIL for v in late)
    bin_kept = bool(late) and all(v["bin_failures"] <= BIN_MAX_FAIL for v in late)
    if len(late) != (steps - KEPT_FROM) // PILOT_EVERY + 1:
        problems.append(f"{len(late)} validations from {KEPT_FROM}, not "
                        f"{(steps - KEPT_FROM) // PILOT_EVERY + 1}")

    fl = probe_reading("flipped bin", flipped, FLIPPED,
                       {"which": "final", "deterministic": True, "where": "fail_bin",
                        "flipped": True})
    lz = probe_reading("low z", low_z, LOW_Z,
                       {"which": "final", "deterministic": True, "z_mm": LOW_Z["z_mm"],
                        "x_mm": LOW_Z["x_mm"], "pad_correction_mm": PAD_CORRECTION_MM,
                        "belief_model": "I", "clamp": "x+zo"})
    if fl["rows_where"] not in (None, ["fail_bin"]):
        fl["problems"].append(f"rows at {fl['rows_where']}, not only fail_bin")
    problems += fl.pop("problems") + lz.pop("problems")
    item1 = bool(trays_reached) and trays_kept and bin_kept and fl["holds"]
    item2 = lz["holds"]
    verdict = "INCOMPLETE" if problems else ("GO" if item1 and item2 else "NO-GO")
    return {"rule": f"{PREREG} section 3 (the pilot's gate)", "verdict": verdict,
            "problems": problems, "split_first_validation": split,
            "round2_split": {"fail_bin": 19, "pass_tray": 30, "rework_tray": 11},
            "item1": {"trays_reached_at_or_before_500k": trays_reached,
                      "trays_kept_from_600k": trays_kept,
                      "bin_at_most_5_failures_from_600k": bin_kept,
                      "flipped_bin": fl, "holds": item1},
            "item2_low_z": {**lz, "holds": item2},
            "validations": vals,
            "on_no_go": "section 0: a NO-GO pilot ends its round (no seed of the round trains; "
                        "the round counts as one of the three); the next round's one change gets "
                        "its own single pilot (round 2's: the interlock (e2))"}


def probe_reading(what: str, rec: dict, spec: dict, meta_want: dict) -> dict:
    """A wrapped probe record ({"meta": ..., "rows": ...}) checked against its gate's
    parameters: `seed0`, `n` (rows i = 0..n-1, reset seeds seed0 + i) and `meta_want`."""
    meta, rows = rec.get("meta") or {}, rec.get("rows") or []
    problems = []
    if meta.get("seed0") != spec["seed0"]:
        problems.append(f"{what}: seed0 {meta.get('seed0')}, not {spec['seed0']}")
    if [r["i"] for r in rows] != list(range(spec["n"])):
        problems.append(f"{what}: {len(rows)} rows, not episodes 0-{spec['n'] - 1}")
    for k, v in meta_want.items():
        if meta.get(k) != v:
            problems.append(f"{what}: {k} {meta.get(k)!r}, not {v!r}")
    ok = sum(bool(r["success"]) for r in rows)
    wh = sorted({r["where"] for r in rows if "where" in r}) or None
    return {"success": f"{ok}/{len(rows)}", "min_success": spec["min_success"],
            "reset_seeds": [spec["seed0"], spec["seed0"] + spec["n"] - 1],
            "holds": not problems and ok >= spec["min_success"],
            "realized_by_sign": _realized_by_sign(rows), "rows_where": wh,
            "problems": problems}


# --- section 3: place v2's lock and one-shots ---------------------------------------------------
def _need_seeds(per_seed: dict) -> list[str]:
    got = sorted(int(s) for s in per_seed)
    return [] if got == list(SEEDS) else [f"seeds {got}, not {list(SEEDS)}: no reading per seed "
                                          "alone (all-or-none)"]


def read_place_lock(per_seed: dict) -> dict:
    """Section 3's lock rule (place v2 locks first): all three `@final` or none, if every seed
    meets, on its dev sets:
    - place_dev_v2 (312): at most 3 failures, not significantly more than the script's
      (McNemar), at most the v4.2 place's same-seed dev failures + 2, and the time bar (paired
      median against the v4.2 place's same seed at most +0.2 s, the point estimate; its CI
      reported);
    - place_offcentre_dev_v1 (312): at most 3 failures, not significantly more than the script
      told the same belief (McNemar).
    `per_seed[s]`: {"dev", "dev_script", "dev_v42", "off", "off_script"}, each an evaluation."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["dev"], r["dev_script"], r["dev_v42"])
        same_set(r["off"], r["off_script"])
        P, S, V = (rows_of(r[k], PLACE_DEV) for k in ("dev", "dev_script", "dev_v42"))
        Q, QS = (rows_of(r[k], PLACE_OFF_DEV) for k in ("off", "off_script"))
        f, fv, fo = failures(P), failures(V), failures(Q)
        t = paired_time(P, V)
        dev = {"failures": f, "max": DEV_MAX_FAIL, "vs_script": not_worse(P, S),
               "v42_same_seed_failures": fv, "v42_margin": DEV_V42_MARGIN,
               "time_vs_v42": t,
               "time_bar": t["median_s"] is not None and t["median_s"] <= TIME_BAR_S}
        dev["holds"] = (f <= DEV_MAX_FAIL and dev["vs_script"]["holds"]
                        and f <= fv + DEV_V42_MARGIN and dev["time_bar"])
        off = {"failures": fo, "max": DEV_MAX_FAIL, "vs_script_same_belief": not_worse(Q, QS)}
        off["holds"] = fo <= DEV_MAX_FAIL and off["vs_script_same_belief"]["holds"]
        seeds[str(s)] = {"place_dev_v2": dev, "place_offcentre_dev_v1": off,
                         "meets": dev["holds"] and off["holds"],
                         "failure_kinds": _kinds(P)}
    lock = not problems and all(v["meets"] for v in seeds.values())
    return {"rule": f"{PREREG} section 3 (place v2's lock rule)",
            "verdict": "INCOMPLETE" if problems else ("LOCK" if lock else "NO_LOCK"),
            "problems": problems, "seeds": seeds,
            "on_lock": "the lock commit names each checkpoint (run, sha256 prefixes of model and "
                       "normalization, env_config.yaml hash, training commit); its one-shots "
                       "wait for section 5",
            "on_no_lock": "the round fails (section 7); the next round's one change, if a round "
                          "is left"}


def _kinds(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if not r["success"]:
            out[str(r.get("failure"))] = out.get(str(r.get("failure")), 0) + 1
    return dict(sorted(out.items()))


def read_place_oneshot(per_seed: dict) -> dict:
    """Section 3's targets on the one-shot sets (run in section 5's order, after both locks):
    - PV1 `place_final_v2` (624): at most 5 failures, not significantly more than the script's
      (McNemar), and at most the v4.2 place's same-seed failures on the same set + 3;
    - PV2 `place_offcentre_final_v1` (624): at most 5 failures, not significantly more than the
      script told the same belief;
    - Time `place_final_v2`: paired median time against the v4.2 place's same seed at most
      +0.2 s on the point estimate; its 95 % CI reported, not gated;
    - PV3: paired median time against the script, reported, no bar.
    `per_seed[s]`: {"final", "final_script", "final_v42", "off", "off_script"} (and optionally
    "off_v42": the v4.2 place on the off-centre final set, reported, no bar)."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["final"], r["final_script"], r["final_v42"])
        same_set(r["off"], r["off_script"])
        P, S, V = (rows_of(r[k], PLACE_FINAL) for k in ("final", "final_script", "final_v42"))
        Q, QS = (rows_of(r[k], PLACE_OFF_FINAL) for k in ("off", "off_script"))
        f, fv, fo = failures(P), failures(V), failures(Q)
        vs = not_worse(P, S)
        pv1 = f <= FINAL_MAX_FAIL and vs["holds"] and f <= fv + FINAL_V42_MARGIN
        vo = not_worse(Q, QS)
        pv2 = fo <= FINAL_MAX_FAIL and vo["holds"]
        t = paired_time(P, V)
        tb = t["median_s"] is not None and t["median_s"] <= TIME_BAR_S
        seeds[str(s)] = {
            "PV1": {"failures": f, "wilson95": [round(x, 4) for x in wilson(f, len(P))],
                    "vs_script": vs, "v42_same_seed_failures": fv, "holds": pv1},
            "PV2": {"failures": fo, "vs_script_same_belief": vo, "holds": pv2},
            "time": {**t, "bar_s": TIME_BAR_S, "holds": tb},
            "PV3_vs_script_reported": paired_time(P, S),
            "v42_on_offcentre_reported": (failures(rows_of(r["off_v42"], PLACE_OFF_FINAL))
                                          if r.get("off_v42") else None),
            "failure_kinds": _kinds(P)}
    return {"rule": f"{PREREG} section 3 (targets PV1, PV2, the time bar, PV3)",
            "verdict": "INCOMPLETE" if problems else "READ", "problems": problems,
            "seeds": seeds}


# --- section 4: unload v2 -----------------------------------------------------------------------
def replay_fires(ref_policy: list[dict], ref_script: list[dict], policy: list[dict],
                 script: list[dict]) -> dict:
    """Section 4 (b) (docs/v4_2_cell.md section 10.3's rule, probes/place_gap_replay.judge_seed's
    arithmetic): T1, a net loss of at least 4 of 312 against place v2 on the set as it is; T2,
    exact McNemar p < 0.05 against the script under the same offsets, counted only where the set
    as it is is not already significant."""
    lost, won = discordant(policy, ref_policy)
    b, c = discordant(policy, script)
    rb, rc = discordant(ref_policy, ref_script)
    p, rp = mcnemar_exact(b, c), mcnemar_exact(rb, rc)
    already = rp < ALPHA and rb > rc
    t1 = lost - won >= T1_LOSS_MIN
    t2 = p < ALPHA and b > c and not already
    s_lost, s_won = discordant(script, ref_script)
    return {"n": len(policy), "lost": lost, "won": won, "net_loss": lost - won, "T1": t1,
            "vs_script": {"only_policy": b, "only_script": c, "p": round(p, 4)},
            "reference_vs_script": {"only_policy": rb, "only_script": rc, "p": round(rp, 4)},
            "T2_already_significant": already, "T2": t2,
            "script_net_loss": s_lost - s_won, "fires": bool(t1 or t2)}


def read_unload_lock(per_seed: dict, place_locked: bool) -> dict:
    """Section 4's lock rule: all three `@final` or none, only if
    (a) every seed meets U1 on `unload_dev_v2`: at most 2 failures in 200, not significantly more
        than the script's (McNemar); and
    (b) the corrected replay of the seed's successful dev rows through place v2's same seed,
        under C2, on all 312 of `place_dev_v2`, does not fire (T1, T2; `replay_fires`), after
        `check --n 40` reproduced the committed rows (no mismatch).
    Unload v2 cannot lock before place v2 (section 4: "cannot lock before it").
    `per_seed[s]`: {"dev", "dev_script", "check", "replay_policy", "replay_script",
    "place_dev", "place_dev_script"} (the last two: place v2 seed s's and the script's committed
    place_dev_v2 rows, the set as it is)."""
    problems = _need_seeds(per_seed)
    if not place_locked:
        problems.append("place v2 is not locked: unload v2 cannot lock before it (section 4)")
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["dev"], r["dev_script"])
        U, US = rows_of(r["dev"], UNLOAD_DEV), rows_of(r["dev_script"], UNLOAD_DEV)
        f = failures(U)
        vs = not_worse(U, US)
        a = {"failures": f, "max": UNLOAD_DEV_MAX_FAIL, "vs_script": vs,
             "holds": f <= UNLOAD_DEV_MAX_FAIL and vs["holds"]}
        chk = r["check"]
        if chk.get("n") != CHECK_N or chk.get("mismatches") is None:
            problems.append(f"seed {s}: the check is not `check --n {CHECK_N}`")
        if int(chk.get("seed", -1)) != int(s):
            problems.append(f"seed {s}: the check is seed {chk.get('seed')}'s")
        if r["replay_policy"].get("unload_digest") != r["replay_script"].get("unload_digest"):
            problems.append(f"seed {s}: the policy's and the script's replays ran other offsets")
        for k in ("replay_policy", "replay_script"):
            if r[k].get("model") != "C2":
                problems.append(f"seed {s}: {k} under {r[k].get('model')!r}, not C2 (section 2: "
                                "only C2 decides)")
        b = replay_fires(*(rows_of(r[k], PLACE_DEV) for k in
                           ("place_dev", "place_dev_script", "replay_policy", "replay_script")))
        b["check_reproduced"] = chk.get("mismatches") == []
        seeds[str(s)] = {"a_U1_dev": a, "b_replay": b,
                         "meets": a["holds"] and not b["fires"] and b["check_reproduced"]}
    lock = not problems and all(v["meets"] for v in seeds.values())
    return {"rule": f"{PREREG} section 4 (unload v2's lock rule)",
            "verdict": "INCOMPLETE" if problems else ("LOCK" if lock else "NO_LOCK"),
            "problems": problems, "seeds": seeds}


def read_unload_oneshot(per_seed: dict) -> dict:
    """Section 4, U1 on the one-shot set: at least 297/300 out and held on `unload_final_v2`
    (every failure kind and the 15 s budget counted), not significantly worse than the script
    (`ScriptedUnloadPolicy`, `fast_scripts`; McNemar). U2, U3 recorded, no bar.
    `per_seed[s]`: {"final", "final_script"}."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["final"], r["final_script"])
        U, US = rows_of(r["final"], UNLOAD_FINAL), rows_of(r["final_script"], UNLOAD_FINAL)
        ok = len(U) - failures(U)
        vs = not_worse(U, US)
        seeds[str(s)] = {"U1": {"success": f"{ok}/{len(U)}", "min": UNLOAD_FINAL_MIN_SUCCESS,
                                "vs_script": vs,
                                "holds": ok >= UNLOAD_FINAL_MIN_SUCCESS and vs["holds"]},
                         "U2_paired_time_reported": paired_time(U, US),
                         "failure_kinds": _kinds(U)}
    return {"rule": f"{PREREG} section 4 (U1)", "verdict": "INCOMPLETE" if problems else "READ",
            "problems": problems, "seeds": seeds}


# --- section 5: the chain -----------------------------------------------------------------------
def read_chain(per_seed: dict) -> dict:
    """Section 5, the chained evaluation (the primary endpoint), per seed and alone:
    - the floor: at most 15 failures in 1,200 (`chain_final_v1`, episodes 0-1199);
    - the win: paired median chain time (learned - scripted chain, over the episodes both
      succeed on) at least 0.5 s shorter, its 95 % bootstrap CI below 0 (section 0);
    - the verdict: win (the floor, U1, PV1, PV2 and the time bar hold, plus the win), tie (all
      hold, no win), miss (any fails). A one-shot miss makes the seed's verdict a miss; the
      chain still runs and is reported (section 5).
    There is no pooled verdict: the three are reported as k/3 win, tie and miss. The headline
    "the learned chain works" is written only if all three seeds at least tie (the user,
    2026-12-18); otherwise the k/3 counts without it. McNemar against the scripted chain is
    reported, not deciding; no "as reliable as the scripted chain" claim.
    `per_seed[s]`: {"chain", "scripted", "U1", "PV1", "PV2", "time_bar"} (the last four: the
    one-shot readings' booleans for seed s)."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["chain"], r["scripted"])
        C, SC = rows_of(r["chain"], CHAIN), rows_of(r["scripted"], CHAIN)
        f = failures(C)
        floor = f <= CHAIN_MAX_FAIL
        t = paired_time(C, SC)
        win = (t["median_s"] is not None and t["median_s"] <= WIN_S and t["ci95_s"][1] < 0)
        guards = {k: r.get(k) for k in ("U1", "PV1", "PV2", "time_bar")}
        for k, v in guards.items():
            if not isinstance(v, bool):
                problems.append(f"seed {s}: {k} is {v!r}, not a one-shot reading's true/false")
        held = floor and all(v is True for v in guards.values())
        b, c = discordant(C, SC)
        seeds[str(s)] = {
            "floor": {"failures": f, "n": len(C), "max": CHAIN_MAX_FAIL, "holds": floor,
                      "wilson95": [round(x, 4) for x in wilson(f, len(C))]},
            "guards": guards, "paired_time": t, "win": win,
            "verdict": ("win" if win else "tie") if held else "miss",
            "failures_by_stage": by_stage(C),
            "scripted_chain": {"failures": failures(SC), "failures_by_stage": by_stage(SC)},
            "mcnemar_vs_scripted_reported": {"only_learned": b, "only_scripted": c,
                                             "p": round(mcnemar_exact(b, c), 4)}}
    counts = {v: sum(x["verdict"] == v for x in seeds.values()) for v in ("win", "tie", "miss")}
    headline = (not problems and len(seeds) == len(SEEDS)
                and all(x["verdict"] in ("win", "tie") for x in seeds.values()))
    return {"rule": f"{PREREG} section 5 (the chained evaluation)",
            "verdict": "INCOMPLETE" if problems else "READ", "problems": problems,
            "seeds": seeds, "counts_of_3": counts,
            "headline": HEADLINE if headline else None,
            "report": (f"{HEADLINE}: " if headline else "") +
                      f"{counts['win']}/3 win, {counts['tie']}/3 tie, {counts['miss']}/3 miss"}


def read_baseline(per_seed: dict) -> dict:
    """Section 5's baseline arm: unload v2 seed s, the same presentation, the locked v4.2 place
    seed s with the z input-only clamp and x as v4.2, on the same 1,200 episodes. Reported, no
    bar, never the learned result: this reading has no verdict and no headline.
    `per_seed[s]`: {"arm", "scripted"} (and optionally "chain", the learned chain, for the
    paired comparison, reported)."""
    out = {}
    for s, r in sorted(per_seed.items()):
        A, SC = rows_of(r["arm"], CHAIN), rows_of(r["scripted"], CHAIN)
        meta = r["arm"].get("actor") or {} if isinstance(r["arm"], dict) else {}
        if meta.get("learned") is True:
            raise ValueError(f"seed {s}: the baseline arm's place is recorded as learned")
        out[str(s)] = {"failures": failures(A), "n": len(A),
                       "failures_by_stage": by_stage(A),
                       "paired_time_vs_scripted": paired_time(A, SC),
                       **({"paired_time_vs_learned_chain": paired_time(
                           A, rows_of(r["chain"], CHAIN))} if r.get("chain") else {})}
    return {"rule": f"{PREREG} section 5 (the baseline arm)", "verdict": None,
            "note": "the locked v4.2 place + the z input-only clamp: reported, no bar, never "
                    "the learned result", "seeds": out}


# --- the CLI -------------------------------------------------------------------------------------
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _load_tree(spec, root: Path, seen: dict):
    """Every string in the spec ending in .json/.jsonl is a file: read it (recorded with its
    sha256); everything else passes through."""
    if isinstance(spec, dict):
        return {k: _load_tree(v, root, seen) for k, v in spec.items()}
    if isinstance(spec, list):
        return [_load_tree(v, root, seen) for v in spec]
    if isinstance(spec, str) and spec.endswith((".json", ".jsonl")):
        p = Path(spec).expanduser()
        p = p if p.is_absolute() else root / p
        seen[str(p)] = _sha(p)
        if spec.endswith(".jsonl"):
            return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
        return json.loads(p.read_text())
    return spec


GATES = {
    "bias": lambda d: read_bias_check(d["checks"]),
    "pilot": lambda d: read_pilot(d["cells"], d["flipped"], d["low_z"]),
    "place-lock": lambda d: read_place_lock(d["seeds"]),
    "place-oneshot": lambda d: read_place_oneshot(d["seeds"]),
    "unload-lock": lambda d: read_unload_lock(d["seeds"], bool(d["place_locked"])),
    "unload-oneshot": lambda d: read_unload_oneshot(d["seeds"]),
    "chain": lambda d: read_chain(d["seeds"]),
    "baseline": lambda d: read_baseline(d["seeds"]),
}


def _meta_value(v: str):
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "yes": True, "no": False}.get(v.lower(), v)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for g in GATES:
        p = sub.add_parser(g)
        p.add_argument("--in", dest="spec", required=True, help="the spec (JSON) naming the files")
        p.add_argument("--out", required=True)
    w = sub.add_parser("wrap", help="record a probe's bare rows with the parameters it ran with")
    w.add_argument("--rows", required=True)
    w.add_argument("--meta", nargs="+", required=True, help="key=value ...")
    w.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"REFUSE: {out} exists (a reading is written once)")
        return 2
    if a.cmd == "wrap":
        p = Path(a.rows)
        rows = json.loads(p.read_text())
        meta = dict(kv.split("=", 1) for kv in a.meta)
        res = {"meta": {k: _meta_value(v) for k, v in meta.items()},
               "rows_file": str(p), "rows_sha256": _sha(p), "rows": rows}
        out.write_text(json.dumps(res, indent=1))
        print(f"wrapped {len(rows)} rows: {res['meta']}")
        return 0
    spec_path = Path(a.spec)
    seen: dict = {}
    data = _load_tree(json.loads(spec_path.read_text()), spec_path.parent, seen)
    try:
        res = GATES[a.cmd](data)
    except (ValueError, KeyError) as e:
        print(f"REFUSE: {e}")
        return 2
    res = {"gate": a.cmd, "prereg": f"{PREREG} at {PREREG_AT}", "inputs_sha256": seen, **res}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("gate", "verdict", "problems") if k in res}, indent=1))
    if "report" in res:
        print(res["report"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
