"""v4.4 orchestration (NOT pre-registered; reads only): the gate readers of the v4.4
pre-registration (`docs/v4_4_preregistration.md`, the text at HEAD: each reading records the
commit that last changed it and its sha256, `prereg_stamp`; the code was written against the
CANDIDATEs 7a55ac1 to c0a39e8). Each reader applies one of its rules, exactly as written
there, to files other tools wrote, and returns its reading (a dict). Nothing is trained,
evaluated, drawn or launched here, and no GO file is ever written: a reading is the input to the
user's go, never the go.

  gate          section   input
  bias          2         probes/replay_bias_check.py's JSON, every check in order (the rechecks)
  pilot         3         the pilot's eval/cells.jsonl, the flipped-bin and the low-z records
  place-lock    3         each seed's place_dev_v2 / place_offcentre_dev_v1 rows, paired
  place-oneshot 3, 5      each seed's place_final_v2 / place_offcentre_final_v1 rows, paired
  unload-pilot  4         unload v2 round 1's pilot: validations, probes A and B, presentations
  unload-lock   4         each seed's unload_dev_v2 rows (presented), its C2 replay, check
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
import subprocess
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

PREREG = "docs/v4_4_preregistration.md"
REPO = Path(__file__).resolve().parents[3]   # the checkout whose HEAD holds the text read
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
# Section 2: "from v4.4 it puts it at u - 0.8 mm ... if it fails: ... the correction is fixed and
# rechecked on the next unused 20 (tooling, not a round)". Check 0 (780000-780019) ran -0.8 mm and
# failed on x's p10 in every cell: its 3 flipped hand-offs (rib at pi, 17 % of the pool) settled
# -0.76 to -0.85 mm from u, the 17 others -0.17 to +0.20 mm. The module settles where the grasp
# weld holds it, and the pool's weld holds it +0.87 mm (median) from its put place in the usual
# hand-offs and +0.08 mm in the flipped ones, so no constant fits both. Fixed (tooling, 2026-12-22;
# docs/v4_4_run_notes.md): "weld", each hand-off's own correction, its module's place less its
# weld's along x (probes/place_gap_replay.pad_correction_m), no value fitted. A check, a grid
# hand-off or a top-up made from now on carries it; the checks already read keep theirs.
PAD_CORRECTION_MM = "weld"
BIAS_PAD_CORRECTIONS = (-0.8,)           # the correction checks 0, 1, ... ran with, in order;
#                                          every later check runs PAD_CORRECTION_MM


def bias_pad_correction(k: int):
    """The pad correction check k of section 2 runs with (its recorded `pad_correction_mm`)."""
    return BIAS_PAD_CORRECTIONS[k] if 0 <= k < len(BIAS_PAD_CORRECTIONS) else PAD_CORRECTION_MM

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
# section 0 / 3: the comparator is the LOCKED v4.2 place (lock dbf9f6d, untouched), told the
# belief x-clipped (--v42-clamp x); its bytes are configs/cell_locks.yaml's (the open questions'
# A8: "check its bytes against configs/cell_locks.yaml's prefixes before step 9")
V42_LOCKS = REPO / "configs" / "cell_locks.yaml"
V42_CLAMP = "x"

# section 4: unload v2
UNLOAD_DEV, UNLOAD_FINAL = ("unload_dev_v2", 200), ("unload_final_v2", 300)
UNLOAD_DEV_MAX_FAIL = 2
UNLOAD_FINAL_MIN_SUCCESS = 297
T1_LOSS_MIN = 4                          # 4 of 312
CHECK_N = 40
ASSIGN_SEED = 20261209                   # section 4 (b): v4.2's permutation (place_gap_replay)
REPLAY_FRAME = "tcp"                     # section 4 (b): the TCP frame, literal (the user)
PRESENT_STAGE = "present"

# section 4: unload v2 round 1's pilot (revision 2): round 3's items 1-4 (v4_2_unload_r3.md
# section 4) on fresh v4.4 probe seeds, and item 5, the presentation
UNLOAD_PILOT_RUN = "cell_unload_v2_r1_pilot_seed0"
UNLOAD_VAL_AT = (3_900_000, 4_000_000)   # item 1: the last two validations of the 4M run
UNLOAD_VAL_N, UNLOAD_VAL_MIN = 60, 58
FORCE_LIMIT_N = 50.0                     # items 1 and 3
UNLOAD_TIME_MAX_S = -0.5                 # item 4
# items 2-4's script arm (the final review of 2026-12-19, B1): U1's comparator, the speed-matched
# ScriptedUnloadPolicy in B2's env for evaluation (the window's upper edge +20 mm), never the
# pilot's own env (window G); probes/ur2_pilot_reading.py --script-env records it in its summary
UNLOAD_SCRIPT_ENV = "configs/cell_unload_r3b2.yaml"
UNLOAD_SCRIPT_GRIP_HIGH_M = 0.02
UNLOAD_PROBES = {                        # seeds: v44_seeds.PROBE_A / PROBE_B / PILOT_PRESENT
    "A": {"n": 100, "seed0": 780600, "tester": None, "min_success": 99,
          "present0": 780300, "max_present_failed": 1},
    "B": {"n": 30, "seed0": 780700, "tester": "TB", "min_success": 29,
          "present0": 780400, "max_present_failed": 0},
}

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
    """Section 0 (0002): "Exact two-sided McNemar on discordant pairs (more failures with
    p < 0.05 fails; p = 2 · P(X ≤ min(b, c)) for X ~ Binomial(b + c, 1/2), capped at 1, as
    scripts/place_v42_report.py and v44_gates.mcnemar_exact)". 5:0 gives 0.0625 (holds), 6:0
    0.03125; b + c = 0 gives 1."""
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
    """Section 0's paired time (0002): the median of (a - b) over the episodes both succeed on, in
    episode order; "its 95 % CI is a paired bootstrap of 10,000 resamples of the both-success
    differences in episode order (the 2.5th and 97.5th percentiles of the 10,000 resampled
    medians, numpy's default interpolation; 'CI below 0' means its upper end below 0), with a
    fresh numpy.random.default_rng(20261204) for each interval" (as scripts/place_v42_report.py's
    first use of it). `median_s` and `ci95_s` are rounded to 1 ms for the report; `exact` holds
    the same two unrounded, and every bar reads those (`time_at_most`, `ci_below_zero`), so that
    no value is rounded onto or off a border (the whole review's nit)."""
    discordant(a, b)                                  # the same episodes
    d = np.array([x["time_s"] - y["time_s"] for x, y in zip(a, b, strict=True)
                  if x["success"] and y["success"]], dtype=float)
    if not len(d):
        return {"n": 0, "median_s": None, "ci95_s": None,
                "exact": {"median_s": None, "ci95_s": None}}
    rng = np.random.default_rng(BOOT_SEED)
    meds = np.median(d[rng.integers(len(d), size=(BOOT_N, len(d)))], axis=1)
    med = float(np.median(d))
    ci = [float(x) for x in np.percentile(meds, [2.5, 97.5])]
    return {"n": int(len(d)), "median_s": round(med, 3), "ci95_s": [round(x, 3) for x in ci],
            "exact": {"median_s": med, "ci95_s": ci}}


def _exact(t: dict, key: str):
    """A paired time's unrounded value (`exact`), or its reported one when it has no `exact`
    (a reading made before tools11, or a probe's own summary)."""
    e = t.get("exact") if isinstance(t, dict) else None
    return e.get(key) if isinstance(e, dict) else (t or {}).get(key)


FLOAT_NOISE_DECIMALS = 9      # 1 ns: drops float noise (5.2 - 5.0 = 0.20000000000000018) only


def time_at_most(t: dict, bar_s: float) -> bool:
    """The paired median at most `bar_s` on the point estimate (section 3's time bar, +0.2 s;
    section 5's win, -0.5 s), unrounded (to 1 ns, float noise only, never to 1 ms); False with
    no both-success episode."""
    m = _exact(t, "median_s")
    return m is not None and round(float(m), FLOAT_NOISE_DECIMALS) <= bar_s


def ci_below_zero(t: dict) -> bool:
    """Section 0 (0002): "'CI below 0' means its upper end below 0", unrounded (to 1 ns, float
    noise only)."""
    ci = _exact(t, "ci95_s")
    return (isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[1] is not None
            and round(float(ci[1]), FLOAT_NOISE_DECIMALS) < 0)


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


def v42_place_lock(seed: int, locks: Path | None = None) -> dict:
    """The v4.2 place lock's entry for training seed `seed` (configs/cell_locks.yaml's `place`):
    {"run": <run dir>, "which": "final", "sha256": (model, normalization) 16-hex prefixes}, or
    ValueError when the lock has no such seed."""
    import yaml
    data = yaml.safe_load(Path(locks or V42_LOCKS).read_text())["place"]
    seeds = {int(s): (str(h[0]), str(h[1])) for s, h in data["seeds"].items()}
    if int(seed) not in seeds:
        raise ValueError(f"the v4.2 place lock has no seed {seed} (seeds {sorted(seeds)})")
    run, _, which = str(data["run"]).format(seed=int(seed)).partition("@")
    return {"run": run, "which": which or "final", "sha256": seeds[int(seed)]}


def comparator_problems(run, seed, what: str, locks: Path | None = None) -> list[str]:
    """Why an evaluation `run` (scripts/evaluate_place_v44.py's output) is not the locked v4.2
    place of training seed `seed` as section 3's comparator (empty: it is): its recorded actor
    kind "v42", the final checkpoint, that training seed, --v42-clamp x, and the model's and
    normalization's sha256 prefixes equal to configs/cell_locks.yaml's for that seed. An
    evaluation that records no actor (a caller's bare rows) is not checked, as `same_set`."""
    if not isinstance(run, dict) or not isinstance(run.get("actor"), dict):
        return []
    a = run["actor"]
    try:
        lock = v42_place_lock(seed, locks)
    except ValueError as e:
        return [f"{what}: {e}"]
    out = []
    if a.get("kind") != "v42":
        out.append(f"{what}: actor kind {a.get('kind')!r}, not the locked v4.2 place ('v42')")
    if a.get("which") != lock["which"]:
        out.append(f"{what}: checkpoint {a.get('which')!r}, not the lock's {lock['which']!r}")
    if a.get("training_seed") is not None and int(a["training_seed"]) != int(seed):
        out.append(f"{what}: the v4.2 place of training seed {a['training_seed']}, not the "
                   f"same seed {seed} (section 3)")
    if a.get("v42_clamp") != V42_CLAMP:
        out.append(f"{what}: --v42-clamp {a.get('v42_clamp')!r}, not {V42_CLAMP!r} (section 3)")
    got = (a.get("model_sha256"), a.get("vecnormalize_sha256"))
    if got != lock["sha256"]:
        out.append(f"{what}: sha256 (model, normalization) {got}, not the v4.2 lock's "
                   f"{lock['sha256']} for seed {seed} (configs/cell_locks.yaml)")
    return out


def baseline_problems(run, seed, locks: Path | None = None) -> list[str]:
    """Why a chain output `run` (scripts/evaluate_chain_v44.py's) is not section 5's baseline arm
    for seed `seed` (empty: it is): its actor's place kind "baseline", its pairing seed `seed`,
    and its place's recorded checkpoint (`envs.place`) the locked v4.2 place seed `seed`'s, by
    configs/cell_locks.yaml's sha256 prefixes. An output that records no actor is not checked."""
    if not isinstance(run, dict) or not isinstance(run.get("actor"), dict):
        return []
    a, out = run["actor"], []
    if a.get("place_kind") != "baseline":
        out.append(f"seed {seed}: the arm's place kind {a.get('place_kind')!r}, not 'baseline'")
    if a.get("seed") is not None and int(a["seed"]) != int(seed):
        out.append(f"seed {seed}: the arm was run for seed {a['seed']}")
    try:
        lock = v42_place_lock(seed, locks)
    except ValueError as e:
        return out + [f"seed {seed}: {e}"]
    p = (run.get("envs") or {}).get("place") or {}
    got = (p.get("model_sha256"), p.get("vecnormalize_sha256"))
    if got != lock["sha256"]:
        out.append(f"seed {seed}: the arm's place sha256 (model, normalization) {got}, not the "
                   f"v4.2 lock's {lock['sha256']} (configs/cell_locks.yaml)")
    if p.get("which") not in (None, lock["which"]):
        out.append(f"seed {seed}: the arm's place checkpoint {p.get('which')!r}, not "
                   f"{lock['which']!r}")
    return out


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
def bias_episode_problems(rows) -> list[str]:
    """Section 2: "the same 20 training-stream episodes in every cell and in both envs": every
    row of episode i (each env and cell) is the same episode, its target, tester and base hand-off
    (`where`, `tester`, `handoff_i`, as probes/replay_bias_check.py records them). Without rows
    there is nothing to compare here (the summary's residuals are judged as before)."""
    seen: dict = {}
    for r in rows or []:
        seen.setdefault(r.get("i"), set()).add((r.get("where"), r.get("tester"),
                                                r.get("handoff_i")))
    diff = sorted((i for i, s in seen.items() if len(s) > 1), key=str)
    if not diff:
        return []
    return [f"episodes {diff[:10]} differ between cells or envs (section 2: the same 20 "
            "episodes in every cell and in both envs)"]


def read_bias_check(checks: list[dict]) -> dict:
    """Section 2, the bias check (binding before any replay, top-up or grid hand-off): every
    check in the order run. Each must be probes/replay_bias_check.py's output with section 2's
    parameters: the six cells (x -5, 0, +5 at z 0; z -4 at x 0; x -5 and +5 at z -4), 20
    episodes per cell, the same episodes in every cell and in both envs (`place`, `script`;
    `bias_episode_problems`), not a rehearsal, the pad correction it ran with
    (`bias_pad_correction`: check 0 -0.8 mm, every later check "weld"), the tolerances
    0.3 (median) and 0.75 mm (p10 and p90) of the residual, the first check on 780000-780019 and
    each recheck on the next unused 20 (at most 9 rechecks, all within 780000-780199). Every cell
    and axis is re-judged here from the summary's residuals (not from its `pass`). PASS at the
    first check that passes; FAIL_FIX_AND_RECHECK while rechecks are left (the correction is fixed:
    tooling, not a round); TO_THE_USER after the tenth fails (nothing that uses `moved_handoff`
    runs, and nothing is drawn, until the user decides). INCOMPLETE (section 0, 0002; "REFUSED"
    before tools11): a check made with other parameters, or whose summary is malformed (a cell
    or a residual missing, a residual not over 20 episodes): no verdict, never a failed check,
    so it uses up no recheck; the check is rerun and the reading made again."""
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
        want_corr = bias_pad_correction(k)
        if c.get("pad_correction_mm") != want_corr:
            bad.append(f"pad correction {c.get('pad_correction_mm')}, not check {k}'s "
                       f"{want_corr}")
        s = c.get("summary") or {}
        if (s.get("median_tol_mm"), s.get("spread_tol_mm")) != (BIAS_MEDIAN_TOL_MM,
                                                                 BIAS_SPREAD_TOL_MM):
            bad.append("tolerances not 0.3 / 0.75 mm")
        if c.get("rehearsal"):
            bad.append("a rehearsal's output (throwaway seeds), not a check")
        bad += bias_episode_problems(c.get("rows"))
        fails = []
        envs = s.get("envs") or {}
        judged = []
        for env in ("place", "script"):
            cells = (envs.get(env) or {}).get("cells") or {}
            if not isinstance(cells, dict) or len(cells) != len(BIAS_CELLS):
                # section 0 (0002): a malformed reading is INCOMPLETE, never a failed check
                # (it used to count as one, using up a recheck)
                bad.append(f"{env}: {len(cells)} cells in the summary, not section 2's "
                           f"{len(BIAS_CELLS)}")
                continue
            for key, cell in cells.items():
                for ax in ("x", "z"):
                    r = (cell or {}).get(f"residual_{ax}") if isinstance(cell, dict) else None
                    if not isinstance(r, dict) or r.get("n") != BIAS_N or any(
                            not isinstance(r.get(q), (int, float)) or isinstance(r.get(q), bool)
                            for q in ("median", "p10", "p90")):
                        bad.append(f"{env} {key} {ax}: the residual {r!r} is not {BIAS_N} "
                                   "episodes' median, p10 and p90")
                        continue
                    judged.append((env, key, ax, r))
        ok = not bad
        if ok:
            for env, key, ax, r in judged:
                good = (abs(r["median"]) <= BIAS_MEDIAN_TOL_MM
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
        verdict = "INCOMPLETE"             # section 0 (0002): no verdict (was "REFUSED")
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
        verdict = "INCOMPLETE"
    return {"rule": f"{PREREG} section 2 (the bias check)", "verdict": verdict,
            "checks": history, "problems": problems,
            "rechecks_left": max(0, 1 + BIAS_RECHECKS - len(checks)),
            "next_seed": (BIAS_SEEDS[0] + len(checks) * BIAS_N
                          if verdict == "FAIL_FIX_AND_RECHECK" else None)}


# --- section 3: the place v2 pilot --------------------------------------------------------------
def _frac(s: str) -> tuple[int, int]:
    k, n = s.split("/")
    return int(k), int(n)


PLACE_PILOT_RUN = "cell_place_v2_r{rnd}_pilot_seed0"


def place_pilot_gate_problems(gate: dict) -> list[str]:
    """Why `gate` (a later place v2 round's pilot block, from its committed round sheet:
    {"round", "run", "steps", "seeds": {probe: [first, last]}}) cannot be read (empty: it can).
    Section 3: "a later round's pilot takes fresh reset seeds from 782400-782999, committed with
    its configs"; the gate is section 3's own (items 1 and 2), on the round's seeds, which must be
    v44_seeds.place_pilot_seeds(round) (tools5's split of 782400-782999)."""
    from polypanda.evaluation import v44_seeds as vss
    if not isinstance(gate, dict):
        return [f"the place pilot gate is {type(gate).__name__}, not a mapping"]
    try:
        rnd = int(gate.get("round"))
    except (TypeError, ValueError):
        return [f"the place pilot gate's round {gate.get('round')!r}"]
    if rnd not in (2, 3):
        return [f"the place pilot gate's round {rnd}: a later round's (2 or 3); round 1's is "
                "section 3's own"]
    out = []
    if gate.get("run") != PLACE_PILOT_RUN.format(rnd=rnd):
        out.append(f"the place pilot gate's run {gate.get('run')!r}, not "
                   f"{PLACE_PILOT_RUN.format(rnd=rnd)}")
    steps = gate.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < KEPT_FROM \
            or steps % PILOT_EVERY:
        out.append(f"the place pilot gate's steps {steps!r}: a whole number of validations "
                   f"({PILOT_EVERY}), at least {KEPT_FROM}")
    want = vss.place_pilot_seeds(rnd)
    got = gate.get("seeds") or {}
    for k, (lo, hi) in want.items():
        g = got.get(k)
        if not isinstance(g, (list, tuple)) or [int(x) for x in g] != [lo, hi]:
            out.append(f"the place pilot gate's {k} seeds {g!r}, not round {rnd}'s {lo}-{hi} "
                       "(v44_seeds.place_pilot_seeds)")
    return out


def read_pilot(cells: list[dict], flipped: dict, low_z: dict,
               steps: int = PILOT_STEPS, gate: dict | None = None) -> dict:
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
    other-bin probes, the 100 fresh): not read here.

    `gate`: a later round's pilot (section 3: fresh reset seeds from 782400-782999, committed with
    its configs; `place_pilot_gate_problems`): the same two items, on that round's seeds and its
    pilot's length, each probe's `run` (if recorded) that round's pilot. None: round 1's."""
    problems = []
    rnd, run, fl_spec, lz_spec = 1, PLACE_PILOT_RUN.format(rnd=1), FLIPPED, LOW_Z
    if gate is not None:
        gp = place_pilot_gate_problems(gate)
        problems += gp
        if not gp:
            rnd, run, steps = int(gate["round"]), gate["run"], int(gate["steps"])
            fl_spec = {**FLIPPED, "seed0": int(gate["seeds"]["flipped"][0])}
            lz_spec = {**LOW_Z, "seed0": int(gate["seeds"]["low_z"][0])}
            for what, rec in (("flipped bin", flipped), ("low z", low_z)):
                r = str(((rec or {}).get("meta") or {}).get("run") or "")
                if r and Path(r.split("@")[0]).name != run:
                    problems.append(f"{what}: run {r}, not round {rnd}'s pilot {run}")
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

    fl = probe_reading("flipped bin", flipped, fl_spec,
                       {"which": "final", "deterministic": True, "where": "fail_bin",
                        "flipped": True})
    lz = probe_reading("low z", low_z, lz_spec,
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
            "round": rnd, "run": run,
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
    if meta.get("reported_not_gating"):
        problems.append(f"{what}: a reported probe's record ({meta.get('probe')!r}), not the "
                        "gate's")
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
    `per_seed[s]`: {"dev", "dev_script", "dev_v42", "off", "off_script"}, each an evaluation.
    The v4.2 comparator's recorded checkpoint must be its lock's (`comparator_problems`), else
    the reading is INCOMPLETE."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        problems += comparator_problems(r["dev_v42"], s, f"seed {s}'s dev_v42")
        same_set(r["dev"], r["dev_script"], r["dev_v42"])
        same_set(r["off"], r["off_script"])
        P, S, V = (rows_of(r[k], PLACE_DEV) for k in ("dev", "dev_script", "dev_v42"))
        Q, QS = (rows_of(r[k], PLACE_OFF_DEV) for k in ("off", "off_script"))
        f, fv, fo = failures(P), failures(V), failures(Q)
        t = paired_time(P, V)
        dev = {"failures": f, "max": DEV_MAX_FAIL, "vs_script": not_worse(P, S),
               "v42_same_seed_failures": fv, "v42_margin": DEV_V42_MARGIN,
               "time_vs_v42": t,
               "time_bar": time_at_most(t, TIME_BAR_S)}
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
    "off_v42": the v4.2 place on the off-centre final set, reported, no bar). The v4.2
    comparator's recorded checkpoint must be its lock's (`comparator_problems`), else the reading
    is INCOMPLETE."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        problems += comparator_problems(r["final_v42"], s, f"seed {s}'s final_v42")
        if r.get("off_v42"):
            problems += comparator_problems(r["off_v42"], s, f"seed {s}'s off_v42")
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
        tb = time_at_most(t, TIME_BAR_S)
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


def assign(n_offsets: int, n_episodes: int, seed: int) -> list[int]:
    """Section 4 (b): place episode i's unload row, v4.2's fixed permutation of the seed's
    successful rows, repeated (probes/place_gap_replay.assign's)."""
    perm = np.random.default_rng([ASSIGN_SEED, seed]).permutation(n_offsets)
    return [int(perm[i % n_offsets]) for i in range(n_episodes)]


def _presented(rows: list[dict], who: str) -> tuple[list[dict], list[str]]:
    """The successful rows of an unload evaluation through the chain's first two stages, in
    episode order, and why not (a success without its presentation's outcome)."""
    ok = [r for r in rows if r["success"]]
    bad = [r["i"] for r in ok if not isinstance((r.get("present") or {}).get("success"), bool)]
    return ok, ([f"{who}: successful rows without their presentation (`present`), e.g. "
                 f"{bad[:5]}: not evaluated through the chain's first two stages (section 4)"]
                if bad else [])


def _present_failures(ok: list[dict]) -> dict:
    out: dict = {}
    for r in ok:
        if not r["present"]["success"]:
            k = str(r["present"].get("failure"))
            out[k] = out.get(k, 0) + 1
    return {"presented": len(ok), "failed": sum(out.values()), "by_kind": dict(sorted(out.items()))}


def replay_presentation_problems(s: int, dev_ok: list[dict], replay: dict, who: str
                                 ) -> list[str]:
    """Section 4 (b), revision 2: the replay presents each row first (`presented`), in the TCP
    frame (`u_frame` "tcp"); episode i takes the successful dev row assign(n, 312, s)[i], and
    is a failure at the presentation (`stage` "present") exactly where that row's presentation
    failed (for both arms); every other episode is placed."""
    out = []
    if replay.get("u_frame") != REPLAY_FRAME:
        out.append(f"seed {s}: {who} in the frame {replay.get('u_frame')!r}, not the TCP frame "
                   "(section 4 (b))")
    if replay.get("presented") is not True:
        out.append(f"seed {s}: {who} does not present each row first (section 4 (b))")
    rows = replay.get("rows") or []
    if not dev_ok or len(rows) != PLACE_DEV[1]:
        return out
    which = assign(len(dev_ok), PLACE_DEV[1], int(s))
    want = {i for i in range(PLACE_DEV[1]) if not dev_ok[which[i]]["present"]["success"]}
    got = {r["i"] for r in rows if r.get("stage") == PRESENT_STAGE}
    if got != want:
        out.append(f"seed {s}: {who}'s presentation failures at episodes {sorted(got)[:8]}, not "
                   f"where the assigned rows' presentations failed {sorted(want)[:8]}")
    if any(r["success"] for r in rows if r["i"] in want):
        out.append(f"seed {s}: {who} succeeds on an episode whose presentation failed")
    if any("unload_i" in r for r in rows):
        mism = [r["i"] for r in rows if r.get("unload_i") != dev_ok[which[r["i"]]]["i"]]
        if mism:
            out.append(f"seed {s}: {who}'s episodes {mism[:5]} replay other unload rows than "
                       "assign(n, 312, s) gives")
    return out


def read_unload_lock(per_seed: dict, place_locked: bool) -> dict:
    """Section 4's lock rule: all three `@final` or none, only if
    (a) every seed meets U1 on `unload_dev_v2`: at most 2 failures in 200, not significantly more
        than the script's (McNemar), judged on the unload alone; and
    (b) the corrected replay of the seed's successful dev rows, each presented first by section
        5's scripted presentation, through place v2's same seed, under C2, on all 312 of
        `place_dev_v2`, does not fire (T1, T2; `replay_fires`), after `check --n 40` reproduced
        the committed rows (no mismatch; a mismatch: INCOMPLETE, not NO_LOCK, 0002). Episode
        i takes the successful row assign(n, 312, s)[i]; if that row's presentation failed,
        episode i is a failure for both place arms (the row keeps its place in the
        permutation), so T1 counts presentation failures and T2 is unchanged by them
        (revision 2). The hand-off in the TCP frame, literal.
    `unload_dev_v2` is evaluated through the chain evaluator's first two stages: every successful
    row carries its presentation (`present`); the dev rows' and the scripted unload's
    presentation outcomes are reported (section 8). The replays' presentation failures are
    checked against the dev rows' (`replay_presentation_problems`).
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
        dev_ok, bad = _presented(U, f"seed {s} dev")
        problems += bad
        script_ok, bad_s = _presented(US, f"seed {s} dev_script")
        problems += bad_s
        problems += script_arm_env_problems(r["dev_script"], f"seed {s} dev_script")
        chk = r["check"] if isinstance(r.get("check"), dict) else {}
        mism = chk.get("mismatches")
        if chk.get("n") != CHECK_N or not isinstance(mism, list):
            problems.append(f"seed {s}: the check is not `check --n {CHECK_N}`")
        elif mism:
            # section 4 (b) (0002): "check --n 40 must reproduce the committed rows first; if it
            # does not, the lock is not read (INCOMPLETE, section 0): the mismatch goes to the user
            # and is not a round's failure" (v4_2_cell.md 10.2: "If any differ, nothing is run")
            problems.append(f"seed {s}: `check --n {CHECK_N}` did not reproduce the committed rows "
                            f"({len(mism)} mismatch(es), e.g. {mism[:3]}): the lock is not read "
                            "(INCOMPLETE, section 0); the mismatch goes to the user, not a round's "
                            "failure (section 4 (b))")
        try:
            chk_seed = int(chk.get("seed", -1))
        except (TypeError, ValueError):
            chk_seed = None
        if chk_seed != int(s):
            problems.append(f"seed {s}: the check is seed {chk.get('seed')}'s")
        if r["replay_policy"].get("unload_digest") != r["replay_script"].get("unload_digest"):
            problems.append(f"seed {s}: the policy's and the script's replays ran other offsets")
        for k in ("replay_policy", "replay_script"):
            if r[k].get("model") != "C2":
                problems.append(f"seed {s}: {k} under {r[k].get('model')!r}, not C2 (section 2: "
                                "only C2 decides)")
            if not bad:
                problems += replay_presentation_problems(s, dev_ok, r[k], k)
        b = replay_fires(*(rows_of(r[k], PLACE_DEV) for k in
                           ("place_dev", "place_dev_script", "replay_policy", "replay_script")))
        b["check_reproduced"] = mism == []          # reported; a mismatch is a problem above
        b["present_failed_episodes"] = sum(x.get("stage") == PRESENT_STAGE
                                           for x in rows_of(r["replay_policy"]))
        seeds[str(s)] = {"a_U1_dev": a, "b_replay": b,
                         "dev_presentations_reported": (None if bad
                                                        else _present_failures(dev_ok)),
                         "script_dev_presentations_reported": (None if bad_s else
                                                               _present_failures(script_ok)),
                         # the check is a precondition of the reading, not a part of the bar:
                         # its mismatch makes the reading INCOMPLETE, never NO_LOCK
                         "meets": a["holds"] and not b["fires"]}
    lock = not problems and all(v["meets"] for v in seeds.values())
    return {"rule": f"{PREREG} section 4 (unload v2's lock rule)",
            "verdict": "INCOMPLETE" if problems else ("LOCK" if lock else "NO_LOCK"),
            "problems": problems, "seeds": seeds,
            "on_incomplete": "section 0 (0002): no verdict; the inputs are fixed or rerun and the "
                             "reading made again; never a NO_LOCK and never a round (the ledger "
                             "records nothing)"}


# --- section 4: unload v2 round 1's pilot -------------------------------------------------------
def _validation_at(cells: list[dict], t: int) -> dict | None:
    hit = [c for c in cells if int(round(int(c["timesteps"]) / 100_000) * 100_000) == t]
    return hit[-1] if hit else None


def _run_name(spec) -> str:
    return Path(str(spec or "").removeprefix("run:").partition("@")[0].rstrip("/")).name


def _probe_problems(k: str, p: dict, probes: dict | None = None, run: str = UNLOAD_PILOT_RUN
                    ) -> list[str]:
    """probes/ur2_pilot_reading.py's output for probe k: the pilot's final checkpoint, section
    4's n, reset seeds and tester (a later round: its committed gate's), the script's rows
    paired."""
    want, s = (probes or UNLOAD_PROBES)[k], p.get("summary") or {}
    bad = []
    spec = str(s.get("spec", ""))
    if _run_name(spec) != run or not spec.endswith("@final"):
        bad.append(f"probe {k}: spec {s.get('spec')!r}, not {run}@final")
    P, S = p.get("policy_rows") or [], p.get("script_rows") or []
    if s.get("n") != want["n"] or len(P) != want["n"]:
        bad.append(f"probe {k}: n {s.get('n')} (rows {len(P)}), not {want['n']}")
    if s.get("seed0") != want["seed0"]:
        bad.append(f"probe {k}: seed0 {s.get('seed0')}, not {want['seed0']} (section 4's fresh "
                   "v4.4 seeds)")
    if s.get("tester") != want["tester"]:
        bad.append(f"probe {k}: tester {s.get('tester')!r}, not {want['tester']!r}")
    if len(S) != len(P):
        bad.append(f"probe {k}: the script's rows do not pair with the policy's")
    if [r.get("i") for r in P] != list(range(len(P))):
        bad.append(f"probe {k}: the policy's rows are not episodes 0-{len(P) - 1} in order")
    if any(r.get("peak_force") is None for r in P):
        bad.append(f"probe {k}: a row without its peak nest force")
    bad += _script_env_problems(k, s)
    return bad


def _script_env_problems(k: str, s: dict, who: str | None = None,
                         how: str | None = None, field: str | None = None) -> list[str]:
    """Probe k's script arm ran as U1's comparator (section 4's pilot, the final review of
    2026-12-19): `summary.script_env` names B2's env for evaluation (UNLOAD_SCRIPT_ENV, its sha256
    B2's) and its `grip_high` is +20 mm. A probe run without `--script-env` (the script in the
    pilot's own env, window G) is refused. `who`, `how`, `field`: the subject, the remedy and the
    record's field, for another script arm than a probe's (`script_arm_env_problems`,
    `scripted_chain_env_problems`)."""
    field = field or ("summary.script_env" if who is None else "actor.unload.script_env")
    who = who or f"probe {k}"
    se = s.get("script_env")
    if not isinstance(se, dict):
        return [f"{who}: no {field}: the script arm's env is not recorded ("
                + (how or f"run probes/ur2_pilot_reading.py with --script-env {UNLOAD_SCRIPT_ENV}")
                + ")"]
    bad = []
    gh = se.get("grip_high_m")
    if not isinstance(gh, (int, float)) or abs(float(gh) - UNLOAD_SCRIPT_GRIP_HIGH_M) > 1e-9:
        bad.append(f"{who}: the script arm's grip_high {gh!r} m, not "
                   f"{UNLOAD_SCRIPT_GRIP_HIGH_M} (U1's comparator: B2's window, +20 mm)")
    cfg = str(se.get("config") or "")
    if Path(cfg).name != Path(UNLOAD_SCRIPT_ENV).name:
        bad.append(f"{who}: the script arm ran in {cfg!r}, not {UNLOAD_SCRIPT_ENV} (U1's "
                   "comparator)")
    else:
        from polypanda.training.unload_v2_round import B2_ENV, B2_SHA256
        if se.get("sha256") != B2_SHA256[B2_ENV][:16]:
            bad.append(f"{who}: the script arm's {cfg} has sha256 {se.get('sha256')!r}, not "
                       "B2's")
    return bad


def script_arm_record() -> dict:
    """`actor.unload` as U1's comparator's rows carry it (v44_chain.ChainRunner's record with
    `script_unload_config`'s `script_env`): for rehearsals and tests."""
    from polypanda.training.unload_v2_round import B2_ENV, B2_SHA256
    return {"script": "ScriptedUnloadPolicy (env.standin_policy)", "fast_scripts": True,
            "script_env": {"config": UNLOAD_SCRIPT_ENV, "sha256": B2_SHA256[B2_ENV][:16],
                           "grip_high_m": UNLOAD_SCRIPT_GRIP_HIGH_M}}


def script_arm_env_problems(run, who: str) -> list[str]:
    """The script arm's rows `run` (an evaluator's JSON: scripts/evaluate_unload_v44.py or
    evaluate_unload_final_v44.py with --actor script) ran as U1's comparator: `actor.unload`
    is the script and its `script_env` B2's env for evaluation, +20 mm, as the pilot's probes
    (`_script_env_problems`; v44-code5, the final check's S5)."""
    actor = run.get("actor") if isinstance(run, dict) else None
    u = actor.get("unload") if isinstance(actor, dict) else None
    if not isinstance(u, dict) or "script" not in u:
        return [f"{who}: actor.unload is not the script's (U1's comparator: its rows from "
                "--actor script)"]
    return _script_env_problems("", u, who=who,
                                how="rerun with v44-code5's evaluator: ChainRunner records it")


def scripted_chain_record() -> dict:
    """The fields the scripted chain's output carries (scripts/evaluate_chain_v44.py --unload
    script --place script: `actor` from ChainActors.record(), `envs` from ChainRunner.record):
    for rehearsals and tests."""
    return {"actor": {"unload": "script", "place": "script", "arm": "scripted", "learned": False},
            "envs": {"unload": {**script_arm_record(), "distribution": "cell"}}}


def scripted_chain_env_problems(run, who: str) -> list[str]:
    """The scripted chain's rows `run` (scripts/evaluate_chain_v44.py's output, the comparator of
    section 5's win and of the baseline arm's paired time) ran with U1's comparator's unload:
    `actor.arm` "scripted" (both scripts), and `envs.unload` the script in B2's env for
    evaluation, +20 mm, in the cell's distribution (the review of v44-code5, SF2; §16 B1: "as
    ... in the scripted chain")."""
    actor = run.get("actor") if isinstance(run, dict) else None
    if not isinstance(actor, dict) or actor.get("arm") != "scripted":
        return [f"{who}: actor.arm is not \"scripted\" (the scripted chain: --unload script "
                "--place script)"]
    envs = run.get("envs")
    u = envs.get("unload") if isinstance(envs, dict) else None
    if not isinstance(u, dict) or "script" not in u:
        return [f"{who}: no envs.unload record of the script (rerun with v44-code5's evaluator: "
                "ChainRunner records it)"]
    bad = _script_env_problems("", u, who=who, field="envs.unload.script_env",
                               how="rerun with v44-code5's evaluator: ChainRunner records it")
    if u.get("distribution") != "cell":
        bad.append(f"{who}: the scripted chain's unload ran in the {u.get('distribution')!r} "
                   "distribution, not the cell's")
    return bad


PROBE_AGREE_KEYS = ("success", "failure", "time_s", "grip_belief_mm")
_ABSENT = object()


def _unload_differs(u: dict, q: dict, tol: float = 1e-6) -> list[str]:
    """The fields of PROBE_AGREE_KEYS on which the presentation's re-run unload `u` differs from
    the probe's row `q` (section 4's item 5, revision 3: success, failure kind, time and grip
    belief, episode by episode). A field absent from either side differs."""
    out = []
    for key in PROBE_AGREE_KEYS:
        a, b = u.get(key, _ABSENT), q.get(key, _ABSENT)
        if a is _ABSENT or b is _ABSENT:
            same = False
        elif key == "success":
            same = bool(a) == bool(b)
        elif a is None or b is None:
            same = a is None and b is None
        elif key == "time_s":
            same = abs(float(a) - float(b)) <= tol
        elif key == "grip_belief_mm":
            same = (len(a) == len(b)
                    and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b, strict=True)))
        else:
            same = str(a) == str(b)
        if not same:
            out.append(key)
    return out


def _present_problems(k: str, p: dict, probe: dict | None, probes: dict | None = None,
                      run: str = UNLOAD_PILOT_RUN) -> list[str]:
    """scripts/probe_unload_present.py --pilot-probe k's output: the pilot's final checkpoint,
    probe k's reset seeds and its presentation seeds one an episode, the rendered judge, every
    successful hand-off presented; its unloads the probe's own (the same draws, deterministic):
    each episode's success, failure kind, time and grip belief equal to probe k's row (revision
    3; PROBE_AGREE_KEYS), else INCOMPLETE. A later round: its committed gate's probes and run."""
    want = (probes or UNLOAD_PROBES)[k]
    bad = []
    e = p.get("episodes") or {}
    if (e.get("probe"), e.get("n"), e.get("seed0"), e.get("present0"), e.get("tester")) != (
            k, want["n"], want["seed0"], want["present0"], want["tester"]):
        bad.append(f"presentation {k}: episodes {e}, not probe {k}'s (n {want['n']}, reset "
                   f"seeds from {want['seed0']}, presentation seeds from {want['present0']})")
    if p.get("judge") != "render":
        bad.append(f"presentation {k}: judge {p.get('judge')!r}, not the rendered rule")
    arm = (p.get("arms") or {}).get("policy") or {}
    spec = str(arm.get("unload", ""))
    if _run_name(spec) != run or not spec.endswith("@final"):
        bad.append(f"presentation {k}: unload {spec!r}, not {run}@final")
    rows = arm.get("rows") or []
    if [r.get("i") for r in rows] != list(range(want["n"])):
        bad.append(f"presentation {k}: {len(rows)} rows, not episodes 0-{want['n'] - 1}")
        return bad
    if any((r.get("reset_seed"), r.get("present_seed")) != (want["seed0"] + r["i"],
                                                           want["present0"] + r["i"])
           for r in rows):
        bad.append(f"presentation {k}: a row's reset or presentation seed is not its own")
    unpresented = [r["i"] for r in rows if (r.get("unload") or {}).get("success")
                   and not isinstance((r.get("present") or {}).get("success"), bool)]
    if unpresented:
        bad.append(f"presentation {k}: successful hand-offs not presented: {unpresented[:5]}")
    if probe is not None and len(probe.get("policy_rows") or []) == len(rows):
        diff = {r["i"]: d for r, q in zip(rows, probe["policy_rows"], strict=True)
                if (d := _unload_differs(r.get("unload") or {}, q))}
        if diff:
            fields = sorted({f for d in diff.values() for f in d})
            bad.append(f"presentation {k}: its unloads differ from probe {k}'s at episodes "
                       f"{sorted(diff)[:5]} (on {', '.join(fields)}; not the probe's hand-offs)")
    return bad


def _by_tester(rows: list[dict]) -> dict:
    """Reported, not gating: the realized z (mm) and the twist (deg) at the hand-off by tester,
    over the presented hand-offs (median, and the count with z over 0 mm)."""
    out: dict = {}
    for r in rows:
        if "present" in r and r.get("true_mm") is not None:
            out.setdefault(str(r.get("tester")), []).append(r)
    res = {}
    for t, rs in sorted(out.items()):
        z = np.array([r["true_mm"][2] for r in rs], float)
        tw = np.array([r["twist_deg"] for r in rs if r.get("twist_deg") is not None], float)
        res[t] = {"n": len(rs), "z_median_mm": round(float(np.median(z)), 3),
                  "z_over_0mm": int((z > 0).sum()),
                  "twist_median_deg": round(float(np.median(tw)), 3) if len(tw) else None,
                  "abs_twist_over_1deg": int((np.abs(tw) > 1.0).sum()) if len(tw) else None,
                  "present_ok": sum(bool(r["present"]["success"]) for r in rs)}
    return res


def read_unload_pilot(cells: list[dict] | None, probe_a: dict | None, probe_b: dict | None,
                      present_a: dict | None, present_b: dict | None,
                      g_sweep: dict | None = None, gate: dict | None = None) -> dict:
    """Section 4, unload v2 round 1's pilot (`cell_unload_v2_r1_pilot_seed0`, 4M steps, training
    stream only). GO if round 3's items 1-4 (docs/v4_2_unload_r3.md section 4) hold on round 3's
    probes A and B drawn on fresh v4.4 reset seeds, and item 5:
    1. validation at least 58/60 at each of 3.9M and 4M, none over 50 N (`damage_episodes` 0);
    2. probe B (30 at the drawer TB, reset seeds 780700-780729) at least 29/30;
    3. no 2 ms spike over 50 N in probe A or B (the policy's 130 episodes);
    4. probe A (100, all testers, 780600-780699): at least 99/100, not significantly more
       failures than the script (exact McNemar), and the paired median time (policy - script,
       both successful) at most -0.5 s, its 95 % bootstrap CI below 0 (the probe's own
       `summary.paired.U2_time.all`, as round 3 read it); in probes A and B the script arm is
       U1's comparator, B2's env for evaluation (+20 mm), the policy arm in its own run's env
       (window G) (the final review of 2026-12-19; `_script_env_problems`);
    5. the presentation: section 5's scripted presentation, stitched as the chain evaluator
       does, from every successful hand-off of probes A and B at the final checkpoint
       (presentation noise seeds 780300-780429, probe A's 100 then B's 30): at most 1 failed
       presentation among probe A's and none among probe B's; any failure kind counts,
       `off_front` included. A failed unload is not presented: it counts in items 1-4 only. The
       presentation re-runs the probes' unloads and must reproduce them episode by episode
       (success, failure kind, time and grip belief; revision 3), else INCOMPLETE.
    Missing or malformed data makes the verdict INCOMPLETE, never NO-GO. Reported, not gating:
    the realized z and twist at the hand-off by tester, and G's sweep (`g_sweep`,
    scripts/measure_unload_g.py's reading). A NO-GO pilot ends round 1 (section 0).

    `gate`: a later round's pilot gate (section 4: "its pilot gate written before it runs";
    configs/cell_unload_v2_r<r>_pilot_gate.yaml, committed, approved, `pilot_gate_problems`):
    the same five items with that gate's run and probes (n, reset and presentation seeds, tester,
    the bars). None: round 1's, as above."""
    rnd, run, P_ = 1, UNLOAD_PILOT_RUN, UNLOAD_PROBES
    problems: list[str] = []
    if gate is not None:
        problems += pilot_gate_problems(gate)
        if not problems:
            rnd, run, P_ = int(gate["round"]), gate["run"], gate["probes"]
    missing = [k for k, v in (("cells", cells), ("probe_A", probe_a), ("probe_B", probe_b),
                              ("present_A", present_a), ("present_B", present_b)) if v is None]
    problems += [f"{k} missing" for k in missing]
    items: dict = {}
    if cells is not None:
        got, ok = {}, True
        for t in UNLOAD_VAL_AT:
            v = _validation_at(cells, t)
            if v is None or v.get("n") != UNLOAD_VAL_N or v.get("damage_episodes") is None \
                    or v.get("success") is None:
                problems.append(f"the validation at {t}: {'missing' if v is None else v}")
                ok = False
                continue
            got[t] = f"{v['success']}/{v['n']}, over 50 N: {v['damage_episodes']}"
            ok = ok and v["success"] >= UNLOAD_VAL_MIN and v["damage_episodes"] == 0
        items["1_validation"] = {"holds": ok, "value": got,
                                 "bar": f">= {UNLOAD_VAL_MIN}/{UNLOAD_VAL_N} at 3.9M and 4M, "
                                        "none over 50 N"}
    probes = {"A": probe_a, "B": probe_b}
    good = {}
    for k, p in probes.items():
        if p is not None:
            bad = _probe_problems(k, p, P_, run)
            problems += bad
            good[k] = not bad
    if good.get("B"):
        P = probe_b["policy_rows"]
        ok = sum(bool(r["success"]) for r in P)
        items["2_probe_B"] = {"holds": ok >= P_["B"]["min_success"],
                              "value": f"{ok}/{len(P)}",
                              "bar": f">= {P_['B']['min_success']}/{P_['B']['n']}"}
    if good.get("A") and good.get("B"):
        sp = {k: sum(r["peak_force"] > FORCE_LIMIT_N for r in probes[k]["policy_rows"])
              for k in ("A", "B")}
        items["3_no_spike"] = {"holds": sum(sp.values()) == 0, "value": sp,
                               "bar": "none over 50 N in 130"}
    if good.get("A"):
        P, S = probe_a["policy_rows"], probe_a["script_rows"]
        ok = sum(bool(r["success"]) for r in P)
        b = sum(not x["success"] and y["success"] for x, y in zip(P, S, strict=True))
        c = sum(x["success"] and not y["success"] for x, y in zip(P, S, strict=True))
        pv = mcnemar_exact(b, c)
        t = (((probe_a.get("summary") or {}).get("paired") or {}).get("U2_time") or {}).get("all")
        if not isinstance(t, dict) or t.get("median_s") is None \
                or not isinstance(t.get("ci95_s"), (list, tuple)) or len(t["ci95_s"]) != 2:
            problems.append("probe A: no paired time (summary.paired.U2_time.all)")
            t = {}
        med, ci = t.get("median_s"), t.get("ci95_s")
        # the probe's own summary (evaluate_unload_policy_dev.compare) holds 1 ms values only:
        # read as given (section 4: "the probe's own summary.paired.U2_time.all")
        faster = bool(t) and time_at_most(t, UNLOAD_TIME_MAX_S) and ci_below_zero(t)
        items["4_probe_A"] = {
            "holds": ok >= P_["A"]["min_success"] and not (b > c and pv < ALPHA)
            and faster,
            "value": {"policy": f"{ok}/{len(P)}", "only_policy": b, "only_script": c,
                      "mcnemar_p": round(pv, 4), "median_s": med, "ci95_s": ci},
            "bar": f">= {P_['A']['min_success']}/{P_['A']['n']}, McNemar; paired median "
                   "<= -0.5 s, 95 % CI below 0"}
    pres = {"A": present_a, "B": present_b}
    five, by_t = {}, {}
    for k, p in pres.items():
        if p is None:
            continue
        bad = _present_problems(k, p, probes[k] if good.get(k) else None, P_, run)
        problems += bad
        if bad:
            continue
        rows = p["arms"]["policy"]["rows"]
        shown = [r for r in rows if r["unload"]["success"]]
        failed = [r for r in shown if not r["present"]["success"]]
        kinds: dict = {}
        for r in failed:
            kinds[str(r["present"].get("failure"))] = kinds.get(
                str(r["present"].get("failure")), 0) + 1
        five[k] = {"presented": len(shown), "failed": len(failed),
                   "max": P_[k]["max_present_failed"],
                   "failed_by_kind": dict(sorted(kinds.items())),
                   "failed_episodes": [r["i"] for r in failed],
                   "holds": len(failed) <= P_[k]["max_present_failed"]}
        by_t[k] = _by_tester(rows)
    if set(five) == {"A", "B"}:
        items["5_presentation"] = {"holds": all(v["holds"] for v in five.values()),
                                   "value": five,
                                   "bar": f"at most {P_['A']['max_present_failed']} failed "
                                          "presentation(s) among probe A's successful "
                                          f"hand-offs, at most {P_['B']['max_present_failed']} "
                                          "among probe B's"}
    complete = not problems and len(items) == 5
    if not complete and not problems:
        problems.append(f"items read: {sorted(items)}, not all five")
    verdict = ("INCOMPLETE" if problems
               else "GO" if all(v["holds"] for v in items.values()) else "NO-GO")
    return {"rule": f"{PREREG} section 4 (unload v2 round {rnd}'s pilot"
                    + (", its committed gate)" if gate is not None else ")"),
            "round": rnd, "run": run, "verdict": verdict,
            "problems": problems, "items": dict(sorted(items.items())),
            "failed": sorted(k for k, v in items.items() if not v["holds"]),
            "reported": {"realized_z_and_twist_by_tester": by_t,
                         "g_sweep": None if g_sweep is None else
                         (g_sweep.get("reading") or g_sweep)},
            "on_no_go": f"section 0: a NO-GO pilot ends round {rnd} (no seed of the round "
                        "trains; the round counts as one of the three); the next round's one "
                        "change gets its own single pilot"}


# a later round's pilot gate (unload v2 rounds 2 and 3; section 4: "its pilot gate written
# before it runs"; section 6: round 2's pilot and probes on 783000-789999; round 3's on
# 780730-780999, §17 B8, decided by the user on 2026-12-19: v44_seeds.UNLOAD_ROUND3)
LATER_PILOT_SEEDS = {2: (783000, 789999), 3: (780730, 780999)}
GATE_PROBE_KEYS = ("n", "seed0", "tester", "min_success", "present0", "max_present_failed")


def pilot_gate_problems(gate: dict) -> list[str]:
    """Why `gate` (a later round's committed pilot gate, configs/cell_unload_v2_r<r>_pilot_gate
    .yaml loaded) cannot be read (empty: it can): round 2 or 3, its run that round's pilot, probes
    A and B with every GATE_PROBE_KEYS (B at one tester), their reset and presentation seeds
    inside the round's section 6 range and apart, the bars within n, no placeholder left (the
    user's approval written in)."""
    from polypanda.config import placeholders
    if not isinstance(gate, dict):
        return [f"the pilot gate is {type(gate).__name__}, not a mapping"]
    left = placeholders(gate)
    if left:
        return ["the pilot gate is not filled and approved: " + "; ".join(left)]
    out = []
    try:
        rnd = int(gate.get("round"))
    except (TypeError, ValueError):
        return [f"the pilot gate's round {gate.get('round')!r}"]
    if rnd not in (2, 3):
        return [f"the pilot gate's round {rnd}: a later round's (2 or 3); round 1's is section 4's"]
    if gate.get("run") != f"cell_unload_v2_r{rnd}_pilot_seed0":
        out.append(f"the pilot gate's run {gate.get('run')!r}, not "
                   f"cell_unload_v2_r{rnd}_pilot_seed0")
    if not gate.get("approved"):
        out.append("the pilot gate has no `approved` line (the user's)")
    rng = LATER_PILOT_SEEDS.get(rnd)
    if rng is None:
        out.append(f"section 6 assigns no reset or presentation seeds to round {rnd}'s pilot")
    probes = gate.get("probes") or {}
    if sorted(probes) != ["A", "B"]:
        return out + [f"the pilot gate's probes {sorted(probes)}, not A and B"]
    spans = []
    for k in ("A", "B"):
        p = probes[k] or {}
        miss = [x for x in GATE_PROBE_KEYS if x not in p]
        if miss:
            out.append(f"probe {k}: no {miss}")
            continue
        try:
            n, s0, p0 = int(p["n"]), int(p["seed0"]), int(p["present0"])
            mn, mx = int(p["min_success"]), int(p["max_present_failed"])
        except (TypeError, ValueError):
            out.append(f"probe {k}: n, seeds and bars are integers")
            continue
        if n <= 0 or not 0 <= mn <= n or not 0 <= mx <= n:
            out.append(f"probe {k}: n {n}, min_success {mn}, max_present_failed {mx}")
        if k == "B" and p["tester"] not in ("TA", "TB", "TC"):
            out.append(f"probe B: tester {p['tester']!r}, one tester (round 1's: TB)")
        for what, a in (("resets", s0), ("presentation seeds", p0)):
            spans.append((a, a + n - 1, f"probe {k}'s {what}"))
            if rng is not None and not (rng[0] <= a and a + n - 1 <= rng[1]):
                out.append(f"probe {k}'s {what} {a}-{a + n - 1} outside round {rnd}'s "
                           f"{rng[0]}-{rng[1]} (section 6)")
    spans.sort()
    for (_a0, a1, wa), (b0, _b1, wb) in zip(spans, spans[1:], strict=False):
        if b0 <= a1:
            out.append(f"{wa} and {wb} overlap")
    return out


def read_unload_oneshot(per_seed: dict) -> dict:
    """Section 4, U1 on the one-shot set: at least 297/300 out and held on `unload_final_v2`
    (every failure kind and the 15 s budget counted), not significantly worse than the script
    (`ScriptedUnloadPolicy`, `fast_scripts`; McNemar). U2, U3 recorded, no bar.
    `per_seed[s]`: {"final", "final_script"}. The script's rows must have run in B2's env for
    evaluation (`script_arm_env_problems`; else INCOMPLETE)."""
    problems = _need_seeds(per_seed)
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["final"], r["final_script"])
        problems += script_arm_env_problems(r["final_script"], f"seed {s} final_script")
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
# the guards of a seed's verdict, each read from a one-shot reading (the final review's M12):
# guard -> (the spec's key of the reading, the seed's field whose `holds` it is)
CHAIN_GUARDS = {"U1": ("unload_oneshot", "U1"), "PV1": ("place_oneshot", "PV1"),
                "PV2": ("place_oneshot", "PV2"), "time_bar": ("place_oneshot", "time")}
ONESHOT_GATES = {"unload_oneshot": "unload-oneshot", "place_oneshot": "place-oneshot"}


def chain_guards(unload_oneshot: dict | None, place_oneshot: dict | None
                 ) -> tuple[dict, list[str]]:
    """Section 5's guards per seed (U1, PV1, PV2 and the time bar hold), read from the one-shot
    readings this module wrote (`unload-oneshot`, `place-oneshot`), never typed into a spec (the
    final review of 2026-12-19, M12): seed s's `U1.holds`, and `PV1.holds`, `PV2.holds` and
    `time.holds`. A reading missing, of another gate or not READ is a problem and its guards are
    None (the chain's reading is then INCOMPLETE, never a miss). Returns ({seed: {guard: value}},
    problems)."""
    readings = {"unload_oneshot": unload_oneshot, "place_oneshot": place_oneshot}
    problems = []
    for key, gate in ONESHOT_GATES.items():
        r = readings[key]
        if not isinstance(r, dict):
            problems.append(f"no {key} reading (v44_gates {gate}'s output)")
            readings[key] = None
        elif r.get("gate") != gate or r.get("verdict") != "READ":
            problems.append(f"the {key} reading is gate {r.get('gate')!r}, verdict "
                            f"{r.get('verdict')!r}: not {gate}'s READ")
            readings[key] = None
    out = {}
    for s in SEEDS:
        g = {}
        for name, (key, field) in CHAIN_GUARDS.items():
            seed = ((readings[key] or {}).get("seeds") or {}).get(str(s)) or {}
            v = seed.get(field)
            g[name] = v.get("holds") if isinstance(v, dict) else None
        out[str(s)] = g
    return out, problems


def read_chain(per_seed: dict, oneshots: dict | None = None) -> dict:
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
    `per_seed[s]`: {"chain", "scripted"}. The guards (U1, PV1, PV2, the time bar) are read from
    the one-shot readings, `oneshots` = {"unload_oneshot": ..., "place_oneshot": ...}, as the CLI
    passes the spec's two files (`chain_guards`; the final review's M12); a guard also typed into
    `per_seed[s]` is then refused. Without `oneshots` (a caller already holding the readings'
    values, e.g. a test), `per_seed[s]` carries the four booleans itself."""
    problems = _need_seeds(per_seed)
    read = None
    if oneshots is not None:
        read, bad = chain_guards(oneshots.get("unload_oneshot"), oneshots.get("place_oneshot"))
        problems += bad
    seeds = {}
    for s, r in sorted(per_seed.items()):
        same_set(r["chain"], r["scripted"])
        # the win is paired against the scripted chain: its unload must be U1's comparator's
        problems += scripted_chain_env_problems(r["scripted"], f"seed {s} scripted")
        C, SC = rows_of(r["chain"], CHAIN), rows_of(r["scripted"], CHAIN)
        f = failures(C)
        floor = f <= CHAIN_MAX_FAIL
        t = paired_time(C, SC)
        win = time_at_most(t, WIN_S) and ci_below_zero(t)
        if read is None:
            guards = {k: r.get(k) for k in CHAIN_GUARDS}
        else:
            typed = [k for k in CHAIN_GUARDS if k in r]
            if typed:
                problems.append(f"seed {s}: {', '.join(typed)} typed into the spec; the guards "
                                "are read from the one-shot readings")
            guards = dict(read.get(str(s)) or dict.fromkeys(CHAIN_GUARDS))
        for k, v in guards.items():
            if not isinstance(v, bool):
                problems.append(f"seed {s}: {k} is {v!r}, not a one-shot reading's true/false")
        held = floor and all(v is True for v in guards.values())
        b, c = discordant(C, SC)
        seeds[str(s)] = {
            "floor": {"failures": f, "n": len(C), "max": CHAIN_MAX_FAIL, "holds": floor,
                      "wilson95": [round(x, 4) for x in wilson(f, len(C))]},
            "guards": guards,
            "guards_from": "the spec" if read is None else "the one-shot readings",
            "paired_time": t, "win": win,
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
    paired comparison, reported). The arm's place must be the locked v4.2 place seed s by its
    recorded bytes (`baseline_problems`), else ValueError. The scripted chain's rows must carry
    U1's comparator's unload env (`scripted_chain_env_problems`): else the reading is INCOMPLETE
    (its `problems`; with none, its verdict stays None)."""
    out, problems = {}, []
    for s, r in sorted(per_seed.items()):
        problems += scripted_chain_env_problems(r["scripted"], f"seed {s} scripted")
        A, SC = rows_of(r["arm"], CHAIN), rows_of(r["scripted"], CHAIN)
        meta = r["arm"].get("actor") or {} if isinstance(r["arm"], dict) else {}
        if meta.get("learned") is True:
            raise ValueError(f"seed {s}: the baseline arm's place is recorded as learned")
        bad = baseline_problems(r["arm"], s)
        if bad:
            raise ValueError("; ".join(bad))
        out[str(s)] = {"failures": failures(A), "n": len(A),
                       "failures_by_stage": by_stage(A),
                       "paired_time_vs_scripted": paired_time(A, SC),
                       **({"paired_time_vs_learned_chain": paired_time(
                           A, rows_of(r["chain"], CHAIN))} if r.get("chain") else {})}
    return {"rule": f"{PREREG} section 5 (the baseline arm)",
            "verdict": "INCOMPLETE" if problems else None, "problems": problems,
            "note":"the locked v4.2 place + the z input-only clamp: reported, no bar, never "
                    "the learned result", "seeds": out}


# --- the CLI -------------------------------------------------------------------------------------
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def prereg_stamp(root: Path = REPO) -> dict:
    """The pre-registration a reading applies, read from git at `root`'s HEAD, never a constant
    (the final review of 2026-12-19, S9): the commit that last changed PREREG, and the sha256
    (16 hex) of its text at HEAD. Outside a git checkout, or with no PREREG at HEAD: None each."""
    def git(*args):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None
    commit = (git("log", "-1", "--format=%H", "HEAD", "--", PREREG) or "").strip() or None
    text = git("show", f"HEAD:{PREREG}")
    return {"commit": commit,
            "sha256": hashlib.sha256(text.encode()).hexdigest()[:16] if text else None}


def _load_tree(spec, root: Path, seen: dict, missing_ok: bool = False):
    """Every string in the spec ending in .json/.jsonl is a file: read it (recorded with its
    sha256); everything else passes through. `missing_ok`: a file that does not exist is None
    (recorded "MISSING"), for a reader whose missing data is INCOMPLETE."""
    if isinstance(spec, dict):
        return {k: _load_tree(v, root, seen, missing_ok) for k, v in spec.items()}
    if isinstance(spec, list):
        return [_load_tree(v, root, seen, missing_ok) for v in spec]
    if isinstance(spec, str) and spec.endswith((".json", ".jsonl")):
        p = Path(spec).expanduser()
        p = p if p.is_absolute() else root / p
        if missing_ok and not p.exists():
            seen[str(p)] = "MISSING"
            return None
        seen[str(p)] = _sha(p)
        if spec.endswith(".jsonl"):
            return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
        return json.loads(p.read_text())
    return spec


GATES = {
    "bias": lambda d: read_bias_check(d["checks"]),
    "pilot": lambda d: read_pilot(d["cells"], d["flipped"], d["low_z"], gate=d.get("gate")),
    "place-lock": lambda d: read_place_lock(d["seeds"]),
    "place-oneshot": lambda d: read_place_oneshot(d["seeds"]),
    "unload-pilot": lambda d: read_unload_pilot(d.get("cells"), d.get("probe_A"),
                                                d.get("probe_B"), d.get("present_A"),
                                                d.get("present_B"), d.get("g_sweep"),
                                                d.get("gate")),
    "unload-lock": lambda d: read_unload_lock(d["seeds"], bool(d["place_locked"])),
    "unload-oneshot": lambda d: read_unload_oneshot(d["seeds"]),
    "chain": lambda d: read_chain(d["seeds"], oneshots={k: d.get(k) for k in ONESHOT_GATES}),
    "baseline": lambda d: read_baseline(d["seeds"]),
}


MISSING_OK = ("unload-pilot",)           # its missing data reads INCOMPLETE, never a miss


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
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        print(f"wrapped {len(rows)} rows: {res['meta']}")
        return 0
    spec_path = Path(a.spec)
    seen: dict = {}
    data = _load_tree(json.loads(spec_path.read_text()), spec_path.parent, seen,
                      missing_ok=a.cmd in MISSING_OK)
    try:
        res = GATES[a.cmd](data)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        # section 0 (0002): inputs missing, malformed or of other parameters give no verdict;
        # nothing is written, so the reading is made again at the same --out once they are fixed
        print(f"REFUSE: INCOMPLETE (section 0: no verdict, never a NO-GO, a miss or a round; fix "
              f"or rerun the inputs and read again): {type(e).__name__}: {e}")
        return 2
    st = prereg_stamp()
    res = {"gate": a.cmd, "prereg": f"{PREREG} at {(st['commit'] or 'no commit')[:7]}",
           "prereg_commit": st["commit"], "prereg_sha256": st["sha256"], "inputs_sha256": seen,
           **res}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("gate", "verdict", "problems") if k in res}, indent=1))
    if "report" in res:
        print(res["report"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
