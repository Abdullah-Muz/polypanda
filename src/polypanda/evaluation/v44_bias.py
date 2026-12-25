"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 2, the text at HEAD, is
the rule): the bias check's guard and its order. Shared by probes/replay_bias_check.py (the probe)
and scripts/run_v44_bias_check.py (runbook step 1, G1: the probe, its spec, the reading).

Section 2, the parts this module applies:
- "the same 20 training-stream episodes in every cell and in both envs (the place's env and the
  script's replay env); the first check on reset seeds 780000-780019, each recheck on the next
  unused 20 (at most 9 rechecks, all within 780000-780199)";
- the cells x -5, 0, +5 mm (z 0); z -4 mm (x 0); x -5 / z -4 and x +5 / z -4; per axis of each
  cell, in both envs, the median of the realized place minus the base hand-off's belief within
  +-0.3 mm of the target u, and its p10 and p90 within +-0.75 mm;
- `moved_handoff` "from v4.4 ... puts it at u - 0.8 mm" (the pad correction; check 0 ran it and
  failed, and it is fixed to each hand-off's own, "weld": v44_gates.PAD_CORRECTION_MM and
  bias_pad_correction);
- binding before any replay, top-up or grid hand-off; if a check fails, the correction is fixed
  (tooling, not a round) and rechecked on the next unused 20; if it cannot be met within
  780000-780199, the spread goes to the user before anything is drawn.
The parameters are v44_gates' (BIAS_*, PAD_CORRECTION_MM), the reader of the checks. A check run
with any other is refused there after its 20 seeds are spent, so it is refused here before it
runs.

A real check (any of its seeds in v44_seeds.BIAS_CHECK, 780000-780199) runs only:
- with section 2's parameters whole, its 20 seeds the k-th block 780000 + 20k (k 0-9), the env
  configs/cell_place_r2.yaml (the bias check's place env, section 3's A10);
- with the approved pre-registration at HEAD (no DRAFT or CANDIDATE banner, its approval line, no
  marker for the user: v44_sets.prereg_problems);
- with the user's GO line "bias <40-hex commit>" (HEAD or an ancestor) in ~/scratch/logs/v44/GO_V44
  (runbook G1; v44_ledger.go_point("bias"); read here, never written);
- as the ledger's next check: the ledger accepts a bias reading now (no PASS yet, not gone to the
  user, v4.4 not stopped) and holds exactly k bias readings (checks 0 to k-1 read and recorded).
Every other seed v44_seeds reserves is refused (the probe's `check_seed`); a seed free of all of
them is a rehearsal, marked so in its output (v44_gates refuses it: not a block of 780000-780199).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_ledger as vl
from polypanda.evaluation import v44_seeds as vss
from polypanda.evaluation import v44_sets as vs

GO_FILE = vl.LOGS / "v44" / "GO_V44"          # v44_ledger.go_point("bias"): "v44/GO_V44:bias"
GO_KEY = "bias"
ENV_CONFIG = "configs/cell_place_r2.yaml"     # the bias check's place env (section 3, A10)
ENVS = ("place", "script")
N = vg.BIAS_N                                 # 20 a check
CHECKS = 1 + vg.BIAS_RECHECKS                 # the first check and at most 9 rechecks


def seed0_of(k: int) -> int:
    """Check k's first reset seed: 780000 + 20k (k 0-9)."""
    if not 0 <= int(k) < CHECKS:
        raise ValueError(f"check {k}: section 2 allows checks 0-{CHECKS - 1} only")
    return vg.BIAS_SEEDS[0] + int(k) * N


def index_of(seed) -> int | None:
    """The check whose block starts at `seed` (780000 + 20k), or None."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        return None
    off = seed - vg.BIAS_SEEDS[0]
    if off < 0 or off % N or off // N >= CHECKS:
        return None
    return off // N


def is_real(seed: int, n: int) -> bool:
    """Whether any of the seeds seed .. seed + n - 1 is the bias check's (780000-780199)."""
    lo, hi = vss.BIAS_CHECK
    return any(lo <= s <= hi for s in range(int(seed), int(seed) + int(n)))


def params_problems(*, seed, n, pad_correction_mm, envs, cells, median_tol_mm, spread_tol_mm,
                    env_config) -> list[str]:
    """Why these are not section 2's parameters (empty: they are)."""
    bad = []
    if index_of(seed) is None:
        bad.append(f"seed {seed}: a check's seeds are one block 780000 + 20k, k 0-{CHECKS - 1} "
                   "(section 2)")
    if n != N:
        bad.append(f"n {n}: section 2 runs {N} episodes a check")
    k = index_of(seed)
    want = vg.bias_pad_correction(k) if k is not None else None
    if k is not None and pad_correction_mm != want:     # (not a block: refused above)
        bad.append(f"pad correction {pad_correction_mm!r}: check {k}'s is {want!r} (section 2's "
                   "-0.8 mm for check 0, fixed after it to each hand-off's own, 'weld')")
    if sorted(envs or []) != sorted(ENVS):
        bad.append(f"envs {list(envs or [])}: section 2 runs both, {list(ENVS)}")
    try:
        got = sorted(tuple(float(v) for v in c) for c in cells or [])
    except (TypeError, ValueError):
        got = None
    if got != sorted(vg.BIAS_CELLS):
        bad.append(f"cells {cells}: not section 2's six")
    if (median_tol_mm, spread_tol_mm) != (vg.BIAS_MEDIAN_TOL_MM, vg.BIAS_SPREAD_TOL_MM):
        bad.append(f"tolerances {median_tol_mm} / {spread_tol_mm} mm: section 2's are "
                   f"{vg.BIAS_MEDIAN_TOL_MM} / {vg.BIAS_SPREAD_TOL_MM}")
    if env_config != ENV_CONFIG:
        bad.append(f"env config {env_config}: the bias check's place env is {ENV_CONFIG}")
    return bad


def ledger_problems(events: list[dict], k: int) -> list[str]:
    """Why check k may not run as the ledger stands (empty: it may): the ledger must accept a bias
    reading now and hold exactly k of them (section 2: each recheck on the next unused 20)."""
    try:
        st = vl.replay(events)
    except ValueError as e:
        return [f"the ledger breaks the rules: {e}"]
    why = vl.refusal(st, {"kind": "bias", "verdict": "FAIL_FIX_AND_RECHECK"})
    if why:
        return [f"the ledger: {why}"]
    if st["bias_checks"] != k:
        return [f"check {k} is not the ledger's next: it holds {st['bias_checks']} bias "
                "reading(s) (section 2: each recheck on the next unused 20; each reading is "
                "recorded before the next check)"]
    return []


def read_events(ledger: Path) -> tuple[list[dict], list[str]]:
    try:
        return vl.read_ledger(Path(ledger)), []
    except (OSError, ValueError) as e:
        return [], [f"the ledger {ledger} cannot be read: {e}"]


def real_problems(*, seed, n, pad_correction_mm, envs, cells, median_tol_mm, spread_tol_mm,
                  env_config, text: str | None, go: Path = GO_FILE, ledger: Path = vl.LEDGER,
                  root: Path = vs.ROOT) -> list[str]:
    """Why a real check (its seeds the bias check's) may not run now (empty: it may): section 2's
    parameters, the approved text (`text`: the pre-registration at HEAD, "" or None if none), the
    GO line "bias <commit>", and the ledger's order."""
    bad = params_problems(seed=seed, n=n, pad_correction_mm=pad_correction_mm, envs=envs,
                          cells=cells, median_tol_mm=median_tol_mm, spread_tol_mm=spread_tol_mm,
                          env_config=env_config)
    bad += vs.approved_go_problems(text, Path(go), GO_KEY, root)
    k = index_of(seed)
    if k is not None:
        events, why = read_events(ledger)
        bad += why or ledger_problems(events, k)
    return bad


# --- the runner's own checks (scripts/run_v44_bias_check.py) ------------------------------------
def check_path(out_dir: Path, k: int) -> Path:
    return Path(out_dir) / f"check{int(k)}.json"


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def history_problems(out_dir: Path, k: int, events: list[dict]) -> list[str]:
    """Checks 0 to k-1 are in `out_dir` as check<j>.json, each on its own block of seeds and each
    the file the last recorded bias reading read (its sha256 in the reading's `inputs_sha256`, the
    reading the one the ledger recorded): the spec of check k lists every check so far, unchanged
    (section 2: each reading of a recheck reads every check before it)."""
    bad = []
    if k == 0:
        return bad
    files = [check_path(out_dir, j) for j in range(k)]
    for j, p in enumerate(files):
        if not p.is_file():
            bad.append(f"no {p} (check {j}, read and recorded before)")
            continue
        try:
            seed = json.loads(p.read_text()).get("seed")
        except (OSError, ValueError) as e:
            bad.append(f"{p} cannot be read: {e}")
            continue
        if seed != seed0_of(j):
            bad.append(f"{p}: seed {seed}, not check {j}'s {seed0_of(j)}")
    recorded = [e for e in events if e.get("kind") == "bias"]
    last = recorded[-1] if recorded else {}
    rp = Path(str(last.get("reading") or "")).expanduser()
    if not last.get("reading") or not rp.is_file():
        return bad + [f"the last recorded bias reading {last.get('reading')!r} cannot be read "
                      "(the files it read are compared with --out-dir's)"]
    raw = rp.read_bytes()
    if last.get("reading_sha256") and \
            hashlib.sha256(raw).hexdigest()[:16] != last["reading_sha256"]:
        bad.append(f"{rp} is not the reading the ledger recorded (sha256)")
    try:
        inputs = {Path(p).resolve(): h
                  for p, h in (json.loads(raw).get("inputs_sha256") or {}).items()}
    except (ValueError, TypeError) as e:
        return bad + [f"{rp} cannot be read: {e}"]
    for j, p in enumerate(files):
        if not p.is_file():
            continue
        want = inputs.get(p.resolve())
        if want is None:
            bad.append(f"{p} (check {j}) is not among the files the last recorded reading read")
        elif want != sha16(p):
            bad.append(f"{p} (check {j}) changed since its reading read it (sha256)")
    return bad


def output_problems(check: dict, k: int) -> list[str]:
    """Why the probe's output is not check k of section 2 (empty: it is): its parameters, its
    seeds, not a rehearsal, and the same episode i in every cell and env (`v44_gates`)."""
    s = check.get("summary") or {}
    bad = params_problems(seed=check.get("seed"), n=check.get("n"),
                          pad_correction_mm=check.get("pad_correction_mm"),
                          envs=check.get("envs"), cells=check.get("cells"),
                          median_tol_mm=s.get("median_tol_mm"),
                          spread_tol_mm=s.get("spread_tol_mm"),
                          env_config=check.get("env_config"))
    if check.get("seed") != seed0_of(k):
        bad.append(f"seed {check.get('seed')}: check {k}'s seeds start at {seed0_of(k)}")
    if check.get("rehearsal"):
        bad.append("a rehearsal's output, not a check")
    rows = check.get("rows") or []
    want = len(ENVS) * len(vg.BIAS_CELLS) * N
    if len(rows) != want:
        bad.append(f"{len(rows)} rows, not {want} (both envs, six cells, {N} episodes)")
    bad += vg.bias_episode_problems(rows)
    return bad
