"""v4.3 phases 1, 3 and 4: the scheduler's evaluation in the cell model, shared by the tools
(docs/v4_3_tooling.md; docs/v4_3_plan.md sections 6 and 7).

- **The scenario variants** a set is run under (`VARIANTS`): S-45 (`s45`) and S-v43 judged at
  5 % false fails (`v43`), with 2 % and 10 % reported (`v43_ff02`, `v43_ff10`): the user's
  decision of 2026-12-10. The stretch set adds the headroom check's sensitivity settings
  (`STRETCH_VARIANTS`: tests with CV 15 %, testers ±25 %), reported with no bar.
- **The players**: every dispatch rule (`rules.Rule`, both loads), decision 4's "svf without one
  tester" (`rules.SvfWithout`), the 8- and 32-future look-aheads (`search.Lookahead`), the
  offline best (`search.offline_best`, an upper bound), and a trained policy
  (`policy:run:<dir>@final`, through `control/cell_scheduler.load_policy`, deterministic).
- **One play** (`play_one`): the set's shift (its seed and length) on the cell's own Timing,
  **unchanged** (dev and final: no perturbation, no block; the stretch set: its blocks), the
  same for every player (common random numbers). Held-out seeds (final, stretch) are refused
  unless `held_out=True`, which only the one-shot evaluator passes, after its lock checks.
- **Per-shift results** are kept (judged modules per hour, skipped retests, makespan, modules
  not tested) so that any two players can be paired shift by shift, with a digest per block.
- **The judgement** (`judge`, plan 7.2): S1 non-inferiority (mean paired difference in judged
  modules per hour, per shift as a %, its 95 % t-interval's lower end above `S1_MARGIN`, and the
  share of the differing shifts that are worse not significantly above `S1_WORSE_SHARE`, 55 %:
  one-sided exact binomial test at `S1_SIGN_ALPHA`, 2.5 %; with 4,000 differing shifts, 2,263 or
  more worse misses), S2 win (mean at least `S2_MARGIN`, the interval wholly above 0), S3
  quality (skipped retests per shift at most the bar's + `S3_SKIP`); verdict win / tie / miss.
  The two-sided sign test (no margin) is still reported. Wilson 95 % intervals on every share.
  The margins are decision 9's (approved 2026-12-10); the sign clause's 55 % margin was decided
  by the user on 2026-12-19, before any v4.3 data (docs/v4_3_plan.md section 13). Nothing here
  depends on a Timing file.

The judged unit (`UNITS`): "pooled" judges each judged variant over every cell and both
lengths together (each (cell, shift) a paired unit, each against its own cell's bar);
"every_cell" requires the verdict's checks in each cell separately (a win only if every cell
wins); "hybrid" is no cell worse and the win pooled: a miss if any cell fails S1 or S3, a win
if no cell does and the pooled S2 and S3 hold, a tie otherwise (the pooled S1 is reported, not
part of the verdict). All three are always computed; which one is binding is fixed in
v4_3_targets.md and the scheduler lock (`judged_unit`): `JUDGED_UNIT`, "hybrid" (option (e) of
the verdict-rule analysis, decided by the user on 2026-12-19 before any v4.3 data and before
the targets' approval; it supersedes "every_cell", decided on 2026-12-11).

Decision 3's gate (`gate3_seed`, `gate3`; decided by the user on 2026-12-19, before any v4.3
data): the same hybrid rule, against svf-imm instead of the bar, in S-v43 at 5 %, on the final
set, with decision 3's +1 % as S2's margin; met only if every training seed meets it.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polypanda.scheduling import sets as model_sets
from polypanda.scheduling.cell import NONE, Cell, Scenario, Shift, play
from polypanda.scheduling.rules import CHOICES, LOADS, Rule, SvfWithout

ROOT = Path(__file__).resolve().parents[3]

# --- what is run ---------------------------------------------------------------------------------
# name -> (env scenario, false-fail rate, extra Scenario fields)
VARIANTS: dict[str, tuple[str, float | None, dict]] = {
    "s45": ("s45", None, {}),
    "v43": ("v43", 0.05, {}),
    "v43_ff02": ("v43", 0.02, {}),
    "v43_ff10": ("v43", 0.10, {}),
}
JUDGED = ("s45", "v43")                      # the judged scenarios (7.1; 2026-12-10: v43 at 5 %)
STRETCH_VARIANTS: dict[str, tuple[str, float | None, dict]] = {
    "s45": ("s45", None, {}),
    "v43": ("v43", 0.05, {}),
    "v43_cv15": ("v43", 0.05, {"test_cv": 0.15}),
    "v43_spread25": ("v43", 0.05, {"tester_spread": 0.25}),
}
# the planned evaluation cells (decision 8; 2026-12-10 five build choices, 3: the leave-one-out
# cells' fits are for training only, never evaluated here)
EVAL_CELLS = ("fair", "v42_seed0", "v42_seed1", "v42_seed2", "v41style_seed0", "v41style_seed1",
              "v41style_seed2")
# the set digests as committed on v43-dev (docs/v4_3_progress.md; tests/test_v43_sets.py)
DIGESTS = {"dev": "2d2b43967615", "final": "f994d06b39d1", "stretch": "ca9e64dde066"}

RULE_NAMES = tuple(f"{c}-{ld}" for c in CHOICES for ld in LOADS) + tuple(
    f"svf-{ld}-no{t}" for ld in LOADS for t in "ABC")
# decision 4: the bar is the best of these on the development set, per cell, before training
BAR_CANDIDATES = ("svf-imm", "lw-imm", "srt-imm", "ect-imm",
                  "svf-imm-noA", "svf-imm-noB", "svf-imm-noC")
SEARCHES = ("look8", "look32", "offline")    # model only, on a subset (section 6)
SVF, LW = "svf-imm", "lw-imm"
SEARCH_SUBSET = 100                          # per length: the 200-shift subset of section 6
# each search's shifts per length, as configured (configs/v43_baselines.yaml `search_subset`:
# decided by the user on 2026-12-11: look8 and offline the plan's 100, look32 25)
SEARCH_CONFIG = ROOT / "configs" / "v43_baselines.yaml"
PER_SHIFT = ("jph", "skipped", "makespan", "not_tested")

# --- decision 9's margins (approved 2026-12-10) ---------------------------------------------------
S1_MARGIN = -0.5          # % : the 95 % interval's lower end above this
S2_MARGIN = 0.5           # % : the mean at least this, the interval wholly above 0
S3_SKIP = 0.05            # skipped retests per shift above the bar's
ALPHA = 0.05              # the two-sided sign test's level (reported; no longer in S1)
# S1's sign clause (decided by the user on 2026-12-19, option (e), before any v4.3 data): a miss
# if the share of differing shifts worse is significantly above 55 % (one-sided exact binomial
# test at 2.5 %), replacing "more worse and two-sided p < 0.05", which failed level schedulers
S1_WORSE_SHARE = 0.55
S1_SIGN_ALPHA = 0.025
UNITS = ("pooled", "every_cell", "hybrid")
# the binding unit (docs/v4_3_targets.md section 5.3; docs/v4_3_plan.md section 13,
# 2026-12-19): "hybrid", no cell worse (S1 and S3 in every cell), the win pooled (S2 and S3
# pooled); every cell and pooled are computed and reported. Decided by the user on 2026-12-19,
# superseding "every_cell" (2026-12-11, U4).
JUDGED_UNIT = "hybrid"
# decision 3's gate (the v4.3 tester change built into physics only if the learned scheduler
# beats svf in S-v43 by at least +1 %, interval above 0, every seed), made computable by the user
# on 2026-12-19 before any v4.3 data: judged with the binding hybrid rule (`units_of`), against
# svf-imm in every cell (not the bar), in S-v43 at 5 % (`v43`), on the final set, S2's margin
# decision 3's +1 % (S1's and S3's decision 9's); met only if every training seed wins it
# (`gate3_seed`, `gate3`; scripts/scheduler_v43_report.py)
GATE3_VARIANT = "v43"
GATE3_AGAINST = SVF
GATE3_MARGIN = 1.0
GATE3_SET = "final"


def scenario_of(variant: str, n: int, stretch: bool = False) -> Scenario:
    from polypanda.environments.cell_scheduler import scenario
    table = STRETCH_VARIANTS if stretch else VARIANTS
    if variant not in table:
        raise ValueError(f"unknown variant {variant!r}: {sorted(table)}")
    name, pff, extra = table[variant]
    return scenario(name, n, pff).with_(**extra)


# --- the players ---------------------------------------------------------------------------------
def make_player(name: str, shift_seed: int, policy=None):
    """A fresh player for one shift (a rule's state, rnd's draws and the look-ahead's futures are
    seeded by the shift, so a result does not depend on the order shifts are run in)."""
    if name in RULE_NAMES:
        parts = name.split("-")
        if len(parts) == 3:
            return SvfWithout("ABC".index(parts[2][2]), parts[1])
        return Rule(parts[0], parts[1], seed=shift_seed)
    if name in ("look8", "look32"):
        from polypanda.scheduling.search import Lookahead
        return Lookahead(("svf", "imm"), samples=int(name[4:]), seed=shift_seed)
    if name.startswith("policy:"):
        return policy
    raise ValueError(f"unknown player {name!r}")


class Agreeing:
    """Wraps a player: counts its decisions, and those whose visit (tester, what it loads) is
    the one svf-imm would make in the same state (the gap check's "choices", section 5.2)."""

    def __init__(self, inner) -> None:
        self.inner, self.n, self.same = inner, 0, 0

    def __call__(self, c: Cell) -> tuple:
        a = self.inner(c)
        self.n += 1
        self.same += tuple(a) == tuple(Rule("svf", "imm")(c))
        return a


class Loads:
    """Wraps a player: counts the visits that load a module, per tester (figure 7.2: modules
    loaded per tester per shift, the policy against svf). Measures only."""

    def __init__(self, inner) -> None:
        self.inner, self.n = inner, [0, 0, 0]

    def __call__(self, c: Cell) -> tuple:
        a = self.inner(c)
        if a[0] != "wait" and a[1] != NONE:
            self.n[int(a[0])] += 1
        return a

    def kpis(self) -> dict:
        return {f"loads_{t}": n for t, n in zip("ABC", self.n, strict=True)}


def check_seeds(shifts: Sequence[dict], held_out: bool) -> None:
    if held_out:
        return
    problems = model_sets.held_out_problems([s["shift_seed"] for s in shifts])
    if problems:
        raise ValueError(f"{len(problems)} held-out shift(s), e.g. {problems[0]}")


def play_one(player: str, variant: str, tm, shift: dict, stretch: bool = False,
             policy=None) -> dict:
    """One set shift (`shift`: shift_seed, n_modules, block) under `variant`, on Timing `tm`
    unchanged, by `player`. The KPIs (cell.kpis) plus, for a policy, its decisions, invalid
    choices and agreement with svf."""
    from polypanda.scheduling.disturb import DisturbedCell, block_of
    sc = scenario_of(variant, shift["n_modules"], stretch)
    sh = Shift(sc, tm, int(shift["shift_seed"]))
    block = block_of(shift.get("block"))
    if player == "offline":
        if block is not None:
            raise ValueError("the offline search plays unblocked shifts only")
        from polypanda.scheduling.search import offline_best
        c = offline_best(sh)
        return dict(c.kpis())
    cell = DisturbedCell(sh, block) if block is not None else Cell(sh)
    p = make_player(player, int(shift["shift_seed"]), policy)
    extra = {}
    if player.startswith("policy:"):
        p.invalid = 0
        wrapped = Agreeing(p)
        loads = Loads(wrapped)
        play(sh, loads, cell=cell)
        extra = {"decisions": wrapped.n, "agree_svf": wrapped.same, "invalid": p.invalid}
    else:
        loads = Loads(p)
        play(sh, loads, cell=cell)
    return {**cell.kpis(), **extra, **loads.kpis()}


# --- running a block of shifts (one cell, one variant, one player) -------------------------------
@dataclass(frozen=True)
class CellTiming:
    """A cell's Timing file as it was run: its name, path, sha256 prefix, PLACEHOLDER or not."""
    name: str
    path: str
    sha256: str
    placeholder: bool

    def as_dict(self) -> dict:
        return {"file": self.path, "sha256": self.sha256, "placeholder": self.placeholder}


def sha16(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def resolve_cells(cells: Sequence[str] = (), files: Sequence[str] = (),
                  smoke: bool = False, defs: dict | None = None,
                  root: Path = ROOT) -> list[CellTiming]:
    """The cells' Timing files: by cell name through the v4.2 cell lock (configs/v42_cells.yaml
    cell_lock.visit_times, sha256 and source checked: scheduling/cell_timings.cell_lock_files),
    or by path (only with `smoke`, for the PLACEHOLDER fixtures). PLACEHOLDER refused unless
    `smoke`; a smoke run takes only files (never the cell lock's names)."""
    from polypanda.scheduling.cell_timings import cell_lock_files, is_placeholder, read_timing
    if smoke and cells:
        raise ValueError("a smoke run takes PLACEHOLDER files (--timing-files), not cell names")
    if files and not smoke:
        raise ValueError("Timing files by path are for --smoke only; the cells come from the "
                         "v4.2 cell lock (--cells)")
    out = []
    if cells:
        for name, path in cell_lock_files(cells, defs, root).items():
            tm = read_timing(path)
            out.append(CellTiming(name, str(Path(path).relative_to(root)), sha16(path),
                                  is_placeholder(tm)))
    for f in files:
        p = Path(f)
        p = p if p.is_absolute() else root / p
        tm = read_timing(p, allow_placeholder=smoke)
        rel = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        out.append(CellTiming(tm.name, rel, sha16(p), is_placeholder(tm)))
    if not out:
        raise ValueError("no cells: --cells (the cell lock's names) or, for a smoke, "
                         "--timing-files")
    names = [c.name for c in out]
    if len(set(names)) != len(names):
        raise ValueError(f"two cells with one name: {names}")
    return out


def _timing(ct: CellTiming, root: Path = ROOT):
    from polypanda.scheduling.cell_timings import read_timing
    p = Path(ct.path)
    p = p if p.is_absolute() else root / p
    if sha16(p) != ct.sha256:
        raise ValueError(f"{ct.path} changed since it was resolved (sha256)")
    return read_timing(p, allow_placeholder=ct.placeholder)


def _block(job: dict) -> dict:
    """A worker: one player on one cell under one variant, over `job["shifts"]`."""
    import torch
    torch.set_num_threads(1)
    ct = CellTiming(**job["cell"])
    tm = _timing(ct)
    policy = None
    if job["player"].startswith("policy:"):
        from polypanda.control.cell_scheduler import load_policy
        from polypanda.environments.cell_scheduler import ModelPolicyScheduler
        predict, visit, name = load_policy(job["player"][len("policy:"):])
        policy = ModelPolicyScheduler(predict, tm, visit, name)
    rows = [play_one(job["player"], job["variant"], tm, s, job["stretch"], policy)
            for s in job["shifts"]]
    return {"key": (job["variant"], ct.name, job["player"]), "rows": rows}


def summarize_rows(rows: list[dict]) -> dict:
    """Per-shift arrays of `PER_SHIFT`, the means of every KPI, and the block's digest."""
    per = {"jph": [round(r["judged_per_hour"], 4) for r in rows],
           "skipped": [int(r["skipped_retests"]) for r in rows],
           "makespan": [round(r["makespan_s"], 2) for r in rows],
           "not_tested": [int(r["not_tested"]) for r in rows]}
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and
            not isinstance(v, bool)] if rows else []
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    out = {"n": len(rows), "per_shift": per, "mean": mean,
           "digest": hashlib.sha256(json.dumps(per, sort_keys=True).encode()).hexdigest()[:12]}
    if rows and "decisions" in rows[0]:
        d = sum(r["decisions"] for r in rows)
        a = sum(r["agree_svf"] for r in rows)
        out["choices"] = {"decisions": d, "same_as_svf": a,
                          "share": round(a / d, 4) if d else None,
                          "wilson_95": [round(x, 4) for x in wilson(a, d)] if d else None,
                          "invalid": sum(r["invalid"] for r in rows),
                          "decisions_per_shift": round(d / len(rows), 3)}
    return out


def subset(shifts: list[dict], per_length: int) -> list[int]:
    """The first `per_length` shifts of each length (indices into the set's list)."""
    seen: dict[int, int] = {}
    out = []
    for i, s in enumerate(shifts):
        n = s["n_modules"]
        if seen.get(n, 0) < per_length:
            out.append(i)
            seen[n] = seen.get(n, 0) + 1
    return out


def search_subsets(path: str | Path = SEARCH_CONFIG) -> dict[str, int]:
    """Each search's (look8, look32, offline) shifts per length: configs/v43_baselines.yaml
    `search_subset`, every search named, each a whole number >= 1."""
    import yaml
    d = yaml.safe_load(Path(path).read_text()) or {}
    sub = d.get("search_subset") or {}
    if sorted(sub) != sorted(SEARCHES):
        raise ValueError(f"{path}: search_subset names {sorted(sub)}, not {sorted(SEARCHES)}")
    bad = {k: v for k, v in sub.items() if not isinstance(v, int) or isinstance(v, bool)
           or v < 1}
    if bad:
        raise ValueError(f"{path}: search_subset {bad}: shifts per length, whole numbers >= 1")
    return {p: int(sub[p]) for p in SEARCHES}


def search_index(shifts: list[dict], subsets: dict[str, int]) -> dict[str, list[int]]:
    """Each search's shifts: the first `subsets[p]` of each length (indices into `shifts`)."""
    return {p: subset(shifts, n) for p, n in subsets.items()}


def run(players: Sequence[str], cells: Sequence[CellTiming], variants: Sequence[str],
        shifts: list[dict], held_out: bool = False, stretch: bool = False, jobs: int = 1,
        search_index: Sequence[int] | dict[str, Sequence[int]] | None = None,
        search_variants: Sequence[str] | None = None,
        progress=None) -> dict:
    """Every player on every cell under every variant over `shifts` (a search player only on
    `search_index`, one list for every search or a list per search, and `search_variants`).
    {variant: {cell: {player: summary}}}; each summary
    has "index" (the set's indices its per-shift arrays follow)."""
    check_seeds(shifts, held_out)
    every = list(range(len(shifts)))
    if isinstance(search_index, dict):
        look = {p: list(i) for p, i in search_index.items()}
    else:
        one = list(search_index) if search_index is not None else every
        look = dict.fromkeys(SEARCHES, one)
    todo = []
    for v in variants:
        for ct in cells:
            for p in players:
                idx = look.get(p, every) if p in SEARCHES else every
                if p in SEARCHES and search_variants is not None and v not in search_variants:
                    continue
                todo.append({"player": p, "variant": v, "cell": ct.__dict__, "stretch": stretch,
                             "shifts": [shifts[i] for i in idx], "index": idx})
    results: dict = {}
    index = {(j["variant"], j["cell"]["name"], j["player"]): j["index"] for j in todo}

    def take(out: dict) -> None:
        v, c, p = out["key"]
        s = summarize_rows(out["rows"])
        s["index"] = "all" if index[out["key"]] == every else index[out["key"]]
        results.setdefault(v, {}).setdefault(c, {})[p] = s
        if progress:
            progress(v, c, p, s)

    if jobs <= 1:
        for j in todo:
            take(_block(j))
    else:
        from multiprocessing import get_context
        with get_context("forkserver").Pool(jobs, maxtasksperchild=4) as pool:
            for out in pool.imap_unordered(_block, todo):
                take(out)
    return results


# --- statistics ----------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The Wilson 95 % interval of k in n (as scripts/place_v42_report.py)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def sign_test(b: int, c: int) -> float:
    """The exact two-sided sign test (McNemar's exact test) on b against c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def worse_share_p(worse: int, differing: int, share: float = S1_WORSE_SHARE) -> float:
    """The one-sided exact binomial p-value of `worse` or more worse among `differing` shifts
    if each differing shift were worse with probability `share`: P(X >= worse)."""
    from scipy import stats
    if differing == 0 or worse == 0:
        return 1.0
    return float(stats.binom.sf(worse - 1, differing, share))


def worse_share_limit(differing: int, share: float = S1_WORSE_SHARE,
                      alpha: float = S1_SIGN_ALPHA) -> int:
    """The fewest worse shifts among `differing` that miss S1's sign clause (4,000: 2,263)."""
    from scipy import stats
    return int(stats.binom.isf(alpha, differing, share)) + 1


def t_interval(x: np.ndarray) -> list[float]:
    """[mean, low, high]: the 95 % t-interval of the mean (as the feasibility prototype)."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    m = float(np.mean(x))
    if len(x) < 2 or np.std(x) == 0:
        return [m, m, m]
    h = float(stats.t.ppf(0.975, len(x) - 1) * stats.sem(x))
    return [m, m - h, m + h]


def paired(pol: Sequence[float], base: Sequence[float]) -> dict:
    """The per-shift % difference in judged modules per hour, 100 (pol / base - 1), its mean and
    95 % t-interval, and the shifts better, worse and equal, with the sign test and Wilson."""
    p, b = np.asarray(pol, dtype=float), np.asarray(base, dtype=float)
    if p.shape != b.shape or not len(p):
        raise ValueError("pairing needs the same shifts on both sides")
    d = 100.0 * (p / b - 1.0)
    better, worse = int(np.sum(p > b)), int(np.sum(p < b))
    m, lo, hi = t_interval(d)
    diff = better + worse
    return {"n": int(len(p)), "mean_%": round(m, 4), "ci95_%": [round(lo, 4), round(hi, 4)],
            "better": better, "worse": worse, "equal": int(len(p)) - diff,
            "sign_test_p": round(sign_test(worse, better), 6),
            "better_share_of_differing": round(better / diff, 4) if diff else None,
            "better_share_wilson_95": [round(x, 4) for x in wilson(better, diff)]
            if diff else None}


def judge(pol_jph, bar_jph, pol_skipped, bar_skipped, s2_margin: float = S2_MARGIN) -> dict:
    """S1, S2, S3 and the verdict (plan 7.2, the margins of decision 9; S1's sign clause with
    the 55 % margin of 2026-12-19). `s2_margin`: decision 9's +0.5 % (decision 3's gate passes
    its +1 %)."""
    pr = paired(pol_jph, bar_jph)
    lo = pr["ci95_%"][0]
    diff = pr["better"] + pr["worse"]
    wp = worse_share_p(pr["worse"], diff)
    sign_ok = wp > S1_SIGN_ALPHA                 # p <= 2.5 %: significantly above 55 %
    s1 = lo > S1_MARGIN and sign_ok
    s2 = pr["mean_%"] >= s2_margin and lo > 0
    n = len(pol_skipped)
    sp, sb = float(np.sum(pol_skipped)) / n, float(np.sum(bar_skipped)) / n
    shifts_skip = int(np.sum(np.asarray(pol_skipped) > 0))
    s3 = sp <= sb + S3_SKIP + 1e-12
    return {"S1": {**pr, "margin_%": S1_MARGIN,
                   "worse_share_margin": S1_WORSE_SHARE,
                   "worse_share_of_differing": round(pr["worse"] / diff, 4) if diff else None,
                   "worse_share_p": round(wp, 6), "worse_share_limit":
                   worse_share_limit(diff) if diff else None,
                   "interval_met": bool(lo > S1_MARGIN), "sign_met": bool(sign_ok),
                   "met": bool(s1)},
            "S2": {"mean_%": pr["mean_%"], "ci95_%": pr["ci95_%"], "margin_%": s2_margin,
                   "met": bool(s2)},
            "S3": {"skipped_per_shift": round(sp, 4), "bar_skipped_per_shift": round(sb, 4),
                   "allowance": S3_SKIP, "shifts_with_a_skip": shifts_skip,
                   "shifts_with_a_skip_wilson_95": [round(x, 4) for x in wilson(shifts_skip, n)],
                   "met": bool(s3)},
            "verdict": verdict(s1, s2, s3)}


def verdict(s1: bool, s2: bool, s3: bool) -> str:
    return "win" if s1 and s2 and s3 else "tie" if s1 and s3 else "miss"


# --- the bar (decision 4) and the pairing --------------------------------------------------------
def choose_bar(results: dict, variants: Sequence[str] | None = None) -> dict:
    """Per variant and cell, the bar: the candidate with the highest mean judged modules per
    hour on these results (the development set's), ties to the earlier candidate (svf first)."""
    out: dict = {}
    for v, cells in results.items():
        if variants is not None and v not in variants:
            continue
        for c, players in cells.items():
            means = {p: players[p]["mean"]["judged_per_hour"] for p in BAR_CANDIDATES
                     if p in players}
            if len(means) != len(BAR_CANDIDATES):
                raise ValueError(f"{v}/{c}: not every bar candidate was run")
            best = max(BAR_CANDIDATES, key=lambda p: (means[p], -BAR_CANDIDATES.index(p)))
            out.setdefault(v, {})[c] = best
    return out


def best_rule_after_the_fact(results: dict, v: str, c: str) -> str:
    """The rule with the highest mean judged/h on these very shifts (S4: flatters the rules)."""
    players = results[v][c]
    rules = [p for p in RULE_NAMES if p in players]
    return max(rules, key=lambda p: (players[p]["mean"]["judged_per_hour"], -rules.index(p)))


def _arrays(results: dict, v: str, c: str, p: str, key: str) -> list:
    return results[v][c][p]["per_shift"][key]


def _aligned(pol: dict, base: dict, key: str) -> tuple[list, list]:
    """The policy's and a player's per-shift values on the player's shifts (a search player's
    subset: its "index")."""
    pv, bv = pol["per_shift"][key], base["per_shift"][key]
    if base["index"] == "all":
        return pv, bv
    return [pv[i] for i in base["index"]], bv


def judge_seed(policy: dict, rules: dict, bar: dict, variants: Sequence[str],
               judged: Sequence[str] = JUDGED) -> dict:
    """One training seed's judgement. `policy`: {variant: {cell: summary}} of the policy;
    `rules`: the same shape, {player: summary} per cell; `bar`: {variant: {cell: rule}}.
    Per variant: pooled S1-S3 and the every_cell and hybrid verdicts (`units_of`) against the
    bar (judged variants; the others reported the same way, no verdict), per cell and per
    length, and S4 (against svf, lw, the
    best rule picked on these shifts, the look-aheads and the offline best where run; the
    choices, decisions and invalid choices, utilisation and robot waiting)."""
    out: dict = {}
    for v in variants:
        cells = list(policy[v])
        pol_j, bar_j, pol_s, bar_s = [], [], [], []
        per_cell: dict = {}
        for c in cells:
            pol = policy[v][c]
            b = bar[v][c]
            base = rules[v][c][b]
            pj, bj = _aligned(pol, base, "jph")
            ps, bs = _aligned(pol, base, "skipped")
            pol_j += pj
            bar_j += bj
            pol_s += ps
            bar_s += bs
            s4 = {}
            for name in (SVF, LW, best_rule_after_the_fact(rules, v, c), *SEARCHES):
                if name in rules[v][c]:
                    a, z = _aligned(pol, rules[v][c][name], "jph")
                    s4[f"vs_{name}"] = paired(a, z)
            s4["best_rule_after_the_fact"] = best_rule_after_the_fact(rules, v, c)
            per_cell[c] = {"bar": b, **judge(pj, bj, ps, bs), "S4": s4,
                           "policy_mean": pol["mean"], "bar_mean": base["mean"],
                           "choices": pol.get("choices")}
        pooled = judge(pol_j, bar_j, pol_s, bar_s)
        res = {"judged": v in judged, "pooled": pooled,
               **units_of(per_cell, pooled),
               "per_cell": per_cell, "per_length": _per_length(policy[v], rules[v], bar[v])}
        if v not in judged:
            res["pooled"]["verdict"] = f"reported, no bar ({res['pooled']['verdict']} if judged)"
        out[v] = res
    return out


def units_of(per_cell: dict, pooled: dict) -> dict:
    """The verdicts of the cell-wise units from the per-cell and pooled judgements:
    - "every_cell": win if every cell wins, tie if no cell misses, else miss;
    - "hybrid" (binding, 2026-12-19): miss if any cell fails S1 or S3 (no cell worse); win if
      none does and the pooled S2 and S3 hold (the win judged pooled); tie otherwise. The pooled
      S1 is reported and not part of it."""
    cells = list(per_cell)
    verdicts = {c: per_cell[c]["verdict"] for c in cells}
    no_miss = all(v != "miss" for v in verdicts.values())
    every_win = all(v == "win" for v in verdicts.values())
    failed = [c for c in cells if not (per_cell[c]["S1"]["met"] and per_cell[c]["S3"]["met"])]
    pooled_win = bool(pooled["S2"]["met"] and pooled["S3"]["met"])
    return {"every_cell": {"verdict": "win" if every_win else "tie" if no_miss else "miss",
                           "cells": verdicts},
            "hybrid": {"verdict": "miss" if failed else "win" if pooled_win else "tie",
                       "cells": verdicts, "cells_failing_S1_or_S3": failed,
                       "pooled_S2": bool(pooled["S2"]["met"]),
                       "pooled_S3": bool(pooled["S3"]["met"]),
                       "pooled_mean_%": pooled["S2"]["mean_%"],
                       "pooled_ci95_%": pooled["S2"]["ci95_%"]}}


def gate3_seed(policy: dict, rules: dict, variant: str = GATE3_VARIANT) -> dict:
    """Decision 3's gate for one training seed (decided by the user on 2026-12-19): the binding
    hybrid rule (`units_of`) with svf-imm in place of the bar in every cell and S2's margin
    +1 % (`GATE3_MARGIN`): a miss if any cell fails S1 or S3 against svf; met ("win") if none
    does and the pooled mean against svf is at least +1 % with its interval above 0 and the
    pooled S3 holds. `policy`, `rules`: as `judge_seed`'s (the one-shot's final-set results)."""
    pol_j, svf_j, pol_s, svf_s = [], [], [], []
    per_cell: dict = {}
    for c, pol in policy[variant].items():
        base = rules[variant][c][GATE3_AGAINST]
        pj, bj = _aligned(pol, base, "jph")
        ps, bs = _aligned(pol, base, "skipped")
        pol_j += pj
        svf_j += bj
        pol_s += ps
        svf_s += bs
        per_cell[c] = judge(pj, bj, ps, bs, s2_margin=GATE3_MARGIN)
    pooled = judge(pol_j, svf_j, pol_s, svf_s, s2_margin=GATE3_MARGIN)
    hybrid = units_of(per_cell, pooled)["hybrid"]
    return {"variant": variant, "against": GATE3_AGAINST, "unit": "hybrid",
            "s2_margin_%": GATE3_MARGIN, "verdict": hybrid["verdict"],
            "met": hybrid["verdict"] == "win", "hybrid": hybrid, "pooled": pooled,
            "per_cell": per_cell}


def gate3(per_seed: dict[str, dict], n_seeds: int = 3) -> dict:
    """Decision 3's gate over the training seeds: met only if each of the `n_seeds` seeds
    meets it (`gate3_seed`); a seed not reported is not met."""
    every = len(per_seed) == n_seeds
    return {"met": bool(every and all(s["met"] for s in per_seed.values())),
            "every_seed_reported": every, "n_seeds": n_seeds,
            "seeds": {k: s["verdict"] for k, s in per_seed.items()},
            "rule": f"decision 3's gate (2026-12-19): the hybrid rule against {GATE3_AGAINST} in "
                    f"{GATE3_VARIANT} on the {GATE3_SET} set, S2 at +{GATE3_MARGIN} %, "
                    "every seed"}


def _per_length(pol_v: dict, rules_v: dict, bar_v: dict) -> dict:
    """The pooled judgement per shift length (reported)."""
    out: dict = {}
    for c, pol in pol_v.items():
        base = rules_v[c][bar_v[c]]
        for i, n in enumerate(pol["lengths"]):
            o = out.setdefault(str(n), [[], [], [], []])
            o[0].append(pol["per_shift"]["jph"][i])
            o[1].append(base["per_shift"]["jph"][i])
            o[2].append(pol["per_shift"]["skipped"][i])
            o[3].append(base["per_shift"]["skipped"][i])
    return {n: judge(*a) for n, a in out.items()}


def attach_lengths(results: dict, shifts: list[dict]) -> None:
    """Every summary over all shifts gets the shifts' lengths (for the per-length readings)."""
    lengths = [s["n_modules"] for s in shifts]
    for cells in results.values():
        for players in cells.values():
            for s in players.values():
                if s["index"] == "all":
                    s["lengths"] = lengths


# --- provenance ----------------------------------------------------------------------------------
def git_state(root: Path = ROOT) -> dict:
    def run_(*c):
        return subprocess.run(c, capture_output=True, text=True, cwd=root).stdout.strip()
    return {"commit": run_("git", "rev-parse", "HEAD"),
            "branch": run_("git", "branch", "--show-current"),
            "dirty": bool(run_("git", "status", "--porcelain", "--untracked-files=no"))}


def tree_problems(root: Path = ROOT) -> list[str]:
    """Why the tree is not clean for a binding run (nothing modified; nothing untracked in
    src/, scripts/, configs/, eval_sets/), as scripts/evaluate_pick_v42.py checks it."""
    git = ["git", "-C", str(root), "status", "--porcelain"]
    out = subprocess.run(git + ["--untracked-files=no"], capture_output=True, text=True).stdout
    new = subprocess.run(git + ["--", "src", "scripts", "configs", "eval_sets"],
                         capture_output=True, text=True).stdout
    return sorted({line for line in (out + new).splitlines() if line.strip()})


def load_set(name: str, path: Path | None = None) -> dict:
    """A committed set, its digest checked against its shifts and against `DIGESTS`."""
    d = model_sets.load(name, path)
    if d["digest"] != DIGESTS[name]:
        raise ValueError(f"the {name} set's digest {d['digest']} is not the committed "
                         f"{DIGESTS[name]}")
    return d


def dump(path: str | Path, data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=None, separators=(",", ":"), default=str))


def policy_record(run_spec: str) -> dict:
    """A trained scheduler run "run:<dir>@<which>" as recorded: its checkpoint's sha256
    prefixes (model, normalization) and task, and an averaged policy's sources."""
    import yaml
    path, _, which = run_spec[len("run:"):].partition("@")
    which = which or "final"
    run_dir = Path(path)
    meta = yaml.safe_load((run_dir / "metadata.yaml").read_text())
    return {"run": path, "checkpoint": which, "task": meta.get("skill"),
            "observation_schema": meta.get("observation_schema"),
            "model_sha256": sha16(run_dir / meta["checkpoints"][which]),
            "vecnormalize_sha256": sha16(run_dir / meta["normalization"][which]),
            "git": meta.get("git"),
            **({"averaged": meta["averaged"]} if which == "averaged" else {})}
