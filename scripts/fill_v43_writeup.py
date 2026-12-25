"""v4.3 release day: list every v4.3 placeholder left in the write-up (docs/v4_3_summary.md,
docs/results.md, docs/model_cards.md) and fill the ones whose values are in the committed final
reports given.

Placeholders are `TODO(v4.3 model)` (the model one-shot: the binding judgement, `hybrid`: no
cell worse, the win pooled; decided by the user on 2026-12-19, docs/v4_3_targets.md section 5.3),
`TODO(v4.3 physics)` (the physics cells' final shifts: C1, C2, C3, C6), `TODO(v4.3 release)` (the
model archive), `TODO(v4.3 figures)` and `TODO(v4.3 prose)`. Other releases' markers (e.g.
`TODO(v4.2 cell)`) are not read. Without --apply nothing is written: the script prints each
placeholder with file:line and what it needs, and the changes --apply would make.

Inputs (each optional):
- --model-report: the one-shot's judgement, scripts/scheduler_v43_report.py --out, over the
  rules' and each locked seed's one-shot runs on the final set. Refused (exit 2, nothing
  written) unless it is the final set (its committed digest) with its bars applied, the judged
  unit hybrid, seeds 0-2 each with S-45 and S-v43 judged in exactly the seven evaluation
  cells on 4,000 paired shifts each, the reported scenarios (S-v43 at 2 % and 10 %) present,
  S1 judged with the 55 % sign margin (2026-12-19), every verdict following from its S1-S3,
  each seed's binding verdict from its cells' S1 and S3 and the pooled S2 and S3 (a miss if any
  cell fails S1 or S3, a win if none does and the pooled S2 and S3 hold, a tie otherwise), the
  every-cell verdict (reported) from its weakest cell, decision 3's gate judged (U11: each
  seed's the hybrid rule against svf-imm in S-v43 at 5 %, S2 at +1 %; met only if every seed's
  is), the policy runs recorded, the trees clean and one commit throughout, and nothing PENDING.
- --physics-report: scripts/v43_physics_report.py --json on the final shifts, run with
  --model-rules and --model-policy. Refused unless its integrity check lists no problem and no
  note, it gives verdicts (the final shifts with docs/v4_3_targets.md approved; a development
  report never has them), all seven cells are in with nothing PENDING, C1, C2 and C6 are each
  seed's on shifts 3001-3006, the fair cell's numbers agree between seeds, C6's gap follows
  from its unrounded change (2026-12-19), and the model's prediction is there for every seed
  (its own v4.2 cell, S-45, 30 modules).
- the model archive: --archive PATH (its sha256, size and members read from the file), or
  --archive-sha256 and --archive-bytes as scripts/package_models.py prints them, with
  --archive-list (a `tar -tzf` listing) to confirm the scheduler's run directories are in it.

What --apply fills: table rows, verdict cells and number lists, copied from the inputs and
written as the documents write numbers (judged modules per hour and changes to 1 decimal, the
model's paired differences to 2, Wilson shares to 1, p-values to 3, skipped retests per shift at
the report's 4). A value that cannot be rounded without its unrounded number (a dropped 5) is
written from the report's unrounded `<key>_exact` when the report has it and it rounds to the
report's value (the physics rates and changes) or, for a share, from the report's own counts;
otherwise it is not written: the placeholder stays and is reported. The model's paired
differences and p-values are the exception: with hundreds of them in Tables 7.1-7.5 a dropped 5
is near certain somewhere, so such a number is written at the report's own precision (4 or 6
decimals) instead of holding back the table. So is an interval end or mean that would round onto
a margin it is not on (-0.50, 0.00, +0.50 %), so the text never contradicts S1 or S2. Prose
(what the numbers mean, lessons, limitations, captions, the status word), the figures and every
placeholder whose value is not in the inputs stay for a person.
Development numbers never fill the write-up: a development or stretch report is refused.

A second run with the same inputs changes nothing.

  python scripts/fill_v43_writeup.py [--root DIR] [--model-report JSON] [--physics-report JSON]
      [--archive PATH | --archive-sha256 HEX --archive-bytes N [--archive-list FILE]]
      [--apply] [--json OUT]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from math import sqrt
from pathlib import Path

# v4.3's summary: README.md's v4.3 block until 2026-12-22, when the README became a short page
PAGE = "docs/v4_3_summary.md"
FILES = (PAGE, "docs/results.md", "docs/model_cards.md")
TODO_RE = re.compile(r"TODO\((v4\.3[^)]*)\)")
SEEDS = ("seed0", "seed1", "seed2")
# scheduling/v43_eval.py (tests/test_fill_v43_writeup.py checks each against the code)
EVAL_CELLS = ("fair", "v42_seed0", "v42_seed1", "v42_seed2", "v41style_seed0", "v41style_seed1",
              "v41style_seed2")
JUDGED = ("s45", "v43")
REPORTED = ("v43_ff02", "v43_ff10")
FINAL_SET, FINAL_DIGEST = "final", "f994d06b39d1"
PER_CELL_SHIFTS = 4000                       # 2,000 of 30 modules and 2,000 of 40, each cell
JUDGED_UNIT = "hybrid"                       # no cell worse, the win pooled (2026-12-19)
S1_MARGIN, S2_MARGIN = -0.5, 0.5
S1_WORSE_SHARE, S1_SIGN_ALPHA = 0.55, 0.025  # S1's sign clause (2026-12-19)
# decision 3's gate (U11, decided by the user on 2026-12-19): the hybrid rule against svf-imm in
# every cell, in S-v43 at 5 %, on the final set, S2's margin +1 %; met only if every seed meets it
GATE3 = {"variant": "v43", "against": "svf-imm", "unit": "hybrid", "s2_margin_%": 1.0}
# evaluation/v43_cell.py: the physics cells and the final shifts (decision 11)
PHYSICS_CELLS = ("fair", "v42_seed0", "v42_seed1", "v42_seed2", "allrl_seed0", "allrl_seed1",
                 "allrl_seed2")
PHYSICS_SHIFTS = [3001, 3002, 3003, 3004, 3005, 3006]
PHYSICS_MODULES = 30
ARCHIVE_NAME = "polypanda-models-v4.3.tar.gz"
RUN_FILES = ("final_model.zip", "final_vecnormalize.pkl")    # training/runner.py's names
AVERAGED_FILES = ("averaged_model.zip", "averaged_vecnormalize.pkl")   # training/averaging.py's
RAW_SEED = 0                                 # scripts/train_scheduler_raw_v43.sh's one seed
SCENARIO = {"s45": "S-45", "v43": "S-v43 (5 %)", "v43_ff02": "S-v43 at 2 %",
            "v43_ff10": "S-v43 at 10 %"}
RANK = {"miss": 0, "tie": 1, "win": 2}       # (the every-cell verdict, reported: its weakest)
DASH = "–"                                   # the en dash the docs use in ranges
MINUS = "−"                                  # the minus sign the docs use


class Refused(Exception):
    """An input the write-up must not be filled from."""


class Unavailable(Exception):
    """This placeholder's value is not (exactly) in the inputs."""


# --------------------------------------------------------------------------- formatting
def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def rnd(x, places: int) -> str:
    """`x` to `places` decimals, half up, as the docs write it. Refuses when the digits dropped
    are exactly a 5: the input was itself rounded, so either neighbour could be right."""
    if not _num(x) and not isinstance(x, Decimal):
        raise Unavailable(f"{x!r} is not a number")
    d = x if isinstance(x, Decimal) else Decimal(str(x))
    frac = format(abs(d), "f").partition(".")[2]
    if len(frac) > places and frac[places:].rstrip("0") == "5":
        raise Unavailable(f"{x} cannot be written to {places} decimal(s) without its "
                          "unrounded value")
    return format(d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP), "f")


def exact_rnd(row: dict, key: str, places: int, given: int = 2) -> str:
    """row[key] (the report's `given` decimals) to `places`. On a tie the report's unrounded
    `<key>_exact` decides, provided it rounds to the report's value; without it the placeholder
    stays (Unavailable)."""
    try:
        return rnd(row[key], places)
    except Unavailable:
        exact = row.get(f"{key}_exact")
        if not _num(exact) or round(exact, given) != row[key]:
            raise
        return rnd(round(exact, 9), places)


def sign(s: str) -> str:
    """A decimal string with its sign as the docs write it: +0.12, −0.05, 0.00."""
    d = Decimal(s)
    if d == 0:
        return s.lstrip("-")
    return f"+{s}" if d > 0 else f"{MINUS}{s[1:]}"


def model_pct(x) -> str:
    """A paired difference (the report's 4 decimals) to 2, signed. Written at the report's own
    precision instead when 2 decimals would need its unrounded value (a dropped 5: about one
    number in a hundred, and Table 7.3 holds hundreds) or would land on a margin (-0.50, 0.00,
    +0.50) it is not on. Either way the number is the report's, never a guess."""
    try:
        s = rnd(x, 2)
    except Unavailable:
        return sign(format(Decimal(str(x)), "f"))
    if Decimal(s) in (Decimal(str(S1_MARGIN)), Decimal(0), Decimal(str(S2_MARGIN))) and \
            Decimal(str(x)) != Decimal(s):
        s = format(Decimal(str(x)), "f")
    return sign(s)


def model_ci(mean, ci, unit: str = " %") -> str:
    return f"{model_pct(mean)}{unit} ({model_pct(ci[0])} to {model_pct(ci[1])})"


def pval(p) -> str:
    if not _num(p):
        raise Unavailable(f"p {p!r} is not a number")
    if p < 0.0005:
        return "< 0.001"
    if p == 1:
        return "1"
    try:
        return rnd(p, 3)
    except Unavailable:                      # (a dropped 5: the report's own 6 decimals)
        return format(Decimal(str(p)), "f")


def fixed4(x) -> str:
    return rnd(x, 4)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """scheduling/v43_eval.wilson."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def pct(fraction, exact: float | None = None) -> str:
    """A share (a fraction, as a report rounds it to 4 decimals) as a percentage to 1 decimal;
    100 % as "100". If the report's 4 decimals end on a tie at 1 decimal, the share recomputed
    from the report's own counts decides, provided it rounds to the report's value."""
    if fraction == 1:
        return "100"
    if not _num(fraction):
        raise Unavailable(f"{fraction!r} is not a number")
    try:
        return rnd(Decimal(str(fraction)) * 100, 1)
    except Unavailable:
        if exact is None or round(exact, 4) != fraction:
            raise
        return rnd(round(exact * 100, 6), 1)


def span(lo: str, hi: str) -> str:
    return lo if lo == hi else f"{lo}{DASH}{hi}"


def slash(xs) -> str:
    return " / ".join(str(x) for x in xs)


def seed_list(idx: list[int]) -> str:
    if len(idx) == 1:
        return f"seed {idx[0]}"
    return "seeds " + ", ".join(str(i) for i in idx[:-1]) + f" and {idx[-1]}"


def phrase(flags: list[bool], yes: str = "met", no: str = "missed") -> str:
    """'met by every seed', 'missed by every seed' or 'met by seeds 0 and 2, missed by seed 1'."""
    if all(flags):
        return f"{yes} by every seed"
    if not any(flags):
        return f"{no} by every seed"
    a = [i for i, f in enumerate(flags) if f]
    b = [i for i, f in enumerate(flags) if not f]
    return f"{yes} by {seed_list(a)}, {no} by {seed_list(b)}"


def met(flag: bool) -> str:
    return "met" if flag else "missed"


def words(flags: list[bool]) -> str:
    return slash(met(f) for f in flags)


def margin_text(x) -> str:
    return format(Decimal(str(x)).normalize(), "f")


# --------------------------------------------------------------------------- the judgement
def verdict_of(s1: bool, s2: bool, s3: bool) -> str:
    """scheduling/v43_eval.verdict."""
    return "win" if s1 and s2 and s3 else "tie" if s1 and s3 else "miss"


def weakest(cells: dict) -> str:
    """The weakest cell under the binding unit (scripts/plot_v43_model.weakest, Figure 7.1's
    boxed cell): a cell that misses (S1 or S3 fails) first, then the lowest lower end of S1's
    95 % interval, then the cells' order."""
    return min(cells, key=lambda c: (cells[c]["verdict"] != "miss",
                                     cells[c]["S1"]["ci95_%"][0]))


def hybrid_of(per_cell: dict, pooled: dict) -> tuple[str, list[str]]:
    """scheduling/v43_eval.units_of's binding unit: a miss if any cell fails S1 or S3, a win if
    none does and the pooled S2 and S3 hold, a tie otherwise; and the cells that fail."""
    failed = [c for c in per_cell
              if not (per_cell[c]["S1"]["met"] and per_cell[c]["S3"]["met"])]
    win = pooled["S2"]["met"] and pooled["S3"]["met"]
    return ("miss" if failed else "win" if win else "tie"), failed


# --------------------------------------------------------------------------- inputs
def _pending_paths(x, path="") -> list[str]:
    if isinstance(x, str):
        return [path or "(top)"] if x.strip().upper().startswith("PENDING") else []
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in _pending_paths(v, f"{path}.{k}" if path else k)]
    if isinstance(x, list):
        return [p for i, v in enumerate(x) for p in _pending_paths(v, f"{path}[{i}]")]
    return []


def read_report(path: Path, what: str) -> dict:
    """Read a report JSON, or refuse with a named reason (missing, unreadable, not JSON)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Refused(f"the {what} report {path} does not exist") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise Refused(f"the {what} report {path} could not be read: {exc}") from None
    except json.JSONDecodeError as exc:
        raise Refused(f"the {what} report {path} is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise Refused(f"the {what} report {path} is not a JSON object")
    return data


def _judge_problems(x, where: str, n: int) -> list[str]:
    """One judge() block (scheduling/v43_eval.judge): its fields, its n, and its verdict
    following from S1-S3."""
    try:
        s1, s2, s3 = x["S1"], x["S2"], x["S3"]
        flags = (s1["met"], s2["met"], s3["met"])
        s1["mean_%"], s1["ci95_%"][1], s1["better"], s1["worse"], s1["sign_test_p"]
        s3["skipped_per_shift"], s3["bar_skipped_per_shift"]
        got = x["verdict"]
    except (KeyError, TypeError, IndexError) as exc:
        return [f"{where}: not a judgement ({exc!r})"]
    out = []
    if not all(isinstance(f, bool) for f in flags):
        out.append(f"{where}: S1-S3 'met' are not true or false")
    elif got != verdict_of(*flags):
        out.append(f"{where}: verdict {got!r} does not follow from S1-S3 "
                   f"({verdict_of(*flags)})")
    p = s1.get("worse_share_p")
    if s1.get("worse_share_margin") != S1_WORSE_SHARE or not _num(p):
        out.append(f"{where}: S1 without the 55 % sign margin (a report from before the verdict "
                   "rule of 2026-12-19)")
    elif s1["met"] != (s1.get("interval_met") is True and s1.get("sign_met") is True) or \
            (s1.get("sign_met") and p < S1_SIGN_ALPHA) or \
            (not s1.get("sign_met") and p > S1_SIGN_ALPHA):
        # (p is the report's 6 decimals: only a p on the 2.5 % itself is not checked)
        out.append(f"{where}: S1 does not follow from its interval and its sign clause (the "
                   "share worse against 55 %, one-sided at 2.5 %)")
    if s1.get("n") != n:
        out.append(f"{where}: {s1.get('n')} paired shifts, not {n:,}")
    return out


def check_model_report(rep: dict) -> list[str]:
    out = [f"PENDING at {p}" for p in _pending_paths(rep)]
    if rep.get("set") != FINAL_SET:
        out.append(f"set {rep.get('set')!r}, not {FINAL_SET!r}: only the final set's one-shot "
                   "fills the write-up (development and stretch readings never do)")
    if rep.get("set_digest") != FINAL_DIGEST:
        out.append(f"set digest {rep.get('set_digest')!r}, not the committed final set's "
                   f"{FINAL_DIGEST}")
    if rep.get("bars_apply") is not True:
        out.append("bars_apply is not true (the stretch set has no bar)")
    if rep.get("judged_unit") != JUDGED_UNIT:
        out.append(f"judged unit {rep.get('judged_unit')!r}, not {JUDGED_UNIT!r} (no cell "
                   "worse, the win pooled: decided by the user on 2026-12-19)")
    cells = rep.get("cells")
    if not isinstance(cells, dict) or sorted(cells) != sorted(EVAL_CELLS):
        out.append(f"cells {sorted(cells) if isinstance(cells, dict) else cells}, not the "
                   f"seven evaluation cells {list(EVAL_CELLS)}")
    bar = rep.get("bar") or {}
    for v in JUDGED:
        if not all(isinstance((bar.get(v) or {}).get(c), str) for c in EVAL_CELLS):
            out.append(f"the bar of {SCENARIO[v]} is not given for every evaluation cell")
    seeds = rep.get("seeds")
    if not isinstance(seeds, dict) or sorted(seeds) != list(SEEDS):
        out.append(f"seeds {sorted(seeds) if isinstance(seeds, dict) else seeds}, not "
                   f"{list(SEEDS)}")
        return out
    commits = {"rules": (rep.get("rules_git") or {}).get("commit")}
    if (rep.get("rules_git") or {}).get("dirty") is not False:
        out.append("the rules' one-shot was not run from a clean tree")
    for i, s in enumerate(SEEDS):
        r = seeds[s]
        if not isinstance(r, dict) or not isinstance(r.get("judgement"), dict):
            out.append(f"{s}: no judgement")
            continue
        j = r["judgement"]
        verdicts, pol, git = ((r.get(k) if isinstance(r.get(k), dict) else {})
                              for k in ("verdict", "policy", "git"))
        commits[s] = git.get("commit")
        if git.get("dirty") is not False:
            out.append(f"{s}: its one-shot was not run from a clean tree")
        run = Path(str(pol.get("run", ""))).name
        if not re.fullmatch(rf"\w+_seed{i}", run):
            out.append(f"{s}: its policy run {pol.get('run')!r} is not a seed-{i} run")
        if not (pol.get("model_sha256") and pol.get("vecnormalize_sha256")):
            out.append(f"{s}: its policy run has no checkpoint sha256")
        if sorted(verdicts) != sorted(JUDGED):
            out.append(f"{s}: verdicts for {sorted(verdicts)}, not {list(JUDGED)}")
        for v in (*JUDGED, *REPORTED):
            jv = j.get(v)
            if not isinstance(jv, dict):
                out.append(f"{s}: no {SCENARIO[v]} in its judgement")
                continue
            if v in REPORTED:
                pooled = jv.get("pooled") or {}
                if (pooled.get("S1") or {}).get("n") != PER_CELL_SHIFTS * len(EVAL_CELLS):
                    out.append(f"{s} {SCENARIO[v]}: not every cell's shifts")
                continue
            if jv.get("judged") is not True:
                out.append(f"{s} {SCENARIO[v]}: not judged")
            pc = jv.get("per_cell")
            if not isinstance(pc, dict) or sorted(pc) != sorted(EVAL_CELLS):
                out.append(f"{s} {SCENARIO[v]}: cells {sorted(pc or {})}, not the seven")
                continue
            bad = []
            for c in EVAL_CELLS:
                bad += _judge_problems(pc[c], f"{s} {SCENARIO[v]} {c}", PER_CELL_SHIFTS)
                if pc[c].get("bar") != (bar.get(v) or {}).get(c):
                    bad.append(f"{s} {SCENARIO[v]} {c}: bar {pc[c].get('bar')!r}, not the "
                               "report's")
            bad += _judge_problems(jv.get("pooled"), f"{s} {SCENARIO[v]} pooled",
                                   PER_CELL_SHIFTS * len(EVAL_CELLS))
            out += bad
            if bad:
                continue
            # the every-cell verdict (reported): its weakest cell's
            ec = jv.get("every_cell") or {}
            want = min((pc[c]["verdict"] for c in EVAL_CELLS), key=RANK.get)
            if ec.get("cells") != {c: pc[c]["verdict"] for c in EVAL_CELLS}:
                out.append(f"{s} {SCENARIO[v]}: every_cell's cells are not the per-cell "
                           "verdicts")
            if ec.get("verdict") != want:
                out.append(f"{s} {SCENARIO[v]}: every-cell verdict {ec.get('verdict')!r} is "
                           f"not its weakest cell's ({want})")
            # the binding unit, hybrid: no cell worse (S1, S3), the win pooled (S2, S3)
            hy = jv.get("hybrid") or {}
            got, failed = hybrid_of(pc, jv["pooled"])
            if hy.get("verdict") != got:
                out.append(f"{s} {SCENARIO[v]}: hybrid verdict {hy.get('verdict')!r} does not "
                           f"follow from the cells' S1 and S3 and the pooled S2 and S3 ({got})")
            if hy.get("cells_failing_S1_or_S3") != failed:
                out.append(f"{s} {SCENARIO[v]}: hybrid's failing cells "
                           f"{hy.get('cells_failing_S1_or_S3')} are not {failed}")
            if (hy.get("pooled_S2"), hy.get("pooled_S3"), hy.get("pooled_mean_%")) != (
                    jv["pooled"]["S2"]["met"], jv["pooled"]["S3"]["met"],
                    jv["pooled"]["S2"]["mean_%"]):
                out.append(f"{s} {SCENARIO[v]}: hybrid's pooled S2, S3 or mean is not the "
                           "pooled judgement's")
            if verdicts.get(v) != hy.get("verdict"):
                out.append(f"{s} {SCENARIO[v]}: verdict {verdicts.get(v)!r} is not the binding "
                           f"unit's ({hy.get('verdict')!r})")
    out += _gate3_problems(rep)
    if len(set(commits.values())) > 1:
        out.append(f"the one-shot's runs record different commits: {commits}")
    return out


def _gate3_problems(rep: dict) -> list[str]:
    """Decision 3's gate (U11): judged on the final set, each seed's from its own per-cell and
    pooled judgements against svf-imm (S2 at +1 %), the gate met only if every seed's is."""
    g = rep.get("gate3")
    if not isinstance(g, dict) or g.get("judged") is False or not isinstance(g.get("met"), bool):
        return ["decision 3's gate is not judged in the report (a report from before 219d32b, "
                "or not the final set's S-v43)"]
    out, verdicts = [], {}
    for s in SEEDS:
        sg = ((rep.get("seeds") or {}).get(s) or {}).get("gate3")
        if not isinstance(sg, dict):
            out.append(f"{s}: no decision-3 gate")
            continue
        if {k: sg.get(k) for k in GATE3} != GATE3:
            out.append(f"{s}: its gate is not {GATE3}")
            continue
        pc, po = sg.get("per_cell"), sg.get("pooled")
        if not isinstance(pc, dict) or sorted(pc) != sorted(EVAL_CELLS):
            out.append(f"{s}: its gate is not judged in the seven cells")
            continue
        bad = [p for c in EVAL_CELLS for p in _judge_problems(pc[c], f"{s} gate {c}",
                                                               PER_CELL_SHIFTS)]
        bad += _judge_problems(po, f"{s} gate pooled", PER_CELL_SHIFTS * len(EVAL_CELLS))
        if bad:
            out += bad
            continue
        if any(x["S2"].get("margin_%") != GATE3["s2_margin_%"] for x in (*pc.values(), po)):
            out.append(f"{s}: its gate's S2 margin is not +{GATE3['s2_margin_%']} %")
        got, failed = hybrid_of(pc, po)
        if (sg.get("verdict"), (sg.get("hybrid") or {}).get("cells_failing_S1_or_S3")) != (
                got, failed) or sg.get("met") is not (got == "win"):
            out.append(f"{s}: its gate's verdict {sg.get('verdict')!r} does not follow from its "
                       f"cells' S1 and S3 and the pooled S2 (+1 %) and S3 ({got})")
        verdicts[s] = sg.get("verdict")
    if not out:
        if g.get("seeds") != verdicts:
            out.append(f"the gate's seeds {g.get('seeds')} are not the seeds' own {verdicts}")
        if g.get("met") is not all(v == "win" for v in verdicts.values()):
            out.append(f"the gate's 'met' {g.get('met')} does not follow from its seeds "
                       "(met only if every seed meets it)")
    return out


def check_physics_report(rep: dict) -> list[str]:
    ig = rep.get("integrity")
    if not isinstance(ig, dict):
        return ["no integrity section: not a scripts/v43_physics_report.py --json report"]
    out = [f"integrity problem: {p}" for p in ig.get("problems") or []]
    out += [f"integrity note (a final report has none): {n}" for n in ig.get("notes") or []]
    if rep.get("verdicts") is not True:
        out.append(f"no verdicts ({rep.get('no_verdict_reason')}): only the final shifts "
                   "scored against approved targets fill the write-up")
    if rep.get("pending"):
        out.append(f"pending cells: {', '.join(map(str, rep['pending']))}")
    out += [f"PENDING at {p}" for p in _pending_paths(rep)]
    for k in ("C1", "C2", "C3", "C6"):
        if not isinstance(rep.get(k), dict):
            out.append(f"no {k} section")
    if out:
        return out
    bars = rep.get("bars") or {}
    if bars.get("apply") is not True or not _num(bars.get("C6_gap_pct")):
        out.append("the targets' bars were not applied, or C6's margin is not read")
    if sorted(rep["C3"]) != sorted(PHYSICS_CELLS):
        out.append(f"C3 holds {sorted(rep['C3'])}, not the seven cells {list(PHYSICS_CELLS)}")
    tilt = rep.get("tilt_descriptive")
    if isinstance(tilt, dict) and tilt.get("shifts") != "final":
        out.append(f"the tilt readings are on {tilt.get('shifts')!r} shifts, not the final")
    need = {"C1": ("allrl", "fair", "change_pct"), "C2": ("allrl", "fair"),
            "C6": ("allrl", "v42_svf", "change_pct", "gap_margin_pct")}
    for k in ("C1", "C2", "C6"):
        if sorted(rep[k]) != list(SEEDS):
            out.append(f"{k} has seeds {sorted(rep[k])}, not {list(SEEDS)}")
            continue
        for s in SEEDS:
            row = rep[k][s]
            if not isinstance(row, dict):
                out.append(f"{k}.{s} is not a result")
                continue
            if row.get("shifts") != PHYSICS_SHIFTS:
                out.append(f"{k}.{s} is on shifts {row.get('shifts')}, not the final "
                           f"{PHYSICS_SHIFTS}")
            if not all(_num(row.get(x)) for x in need[k]):
                out.append(f"{k}.{s} lacks {' / '.join(need[k])}")
            flag = "gap_found" if k == "C6" else "met"
            if not isinstance(row.get(flag), bool):
                out.append(f"{k}.{s}: {flag} is not true or false")
            if k == "C2" and not all(isinstance(row.get(x), int) for x in ("allrl", "fair")):
                out.append(f"{k}.{s}: not-tested counts are not whole numbers")
            if k == "C6":
                if row.get("gap_margin_pct") != bars.get("C6_gap_pct"):
                    out.append(f"C6.{s}: margin {row.get('gap_margin_pct')} is not the "
                               f"targets' {bars.get('C6_gap_pct')}")
                u = row.get("change_pct_unrounded")
                if not _num(u) or not _num(row.get("gap_margin_pct")):
                    out.append(f"C6.{s}: no unrounded change (a report from before C6 was "
                               "compared on it, 2026-12-19)")
                elif row.get("gap_found") is not (u < -row["gap_margin_pct"]):
                    out.append(f"C6.{s}: gap_found {row.get('gap_found')} does not follow from "
                               f"the unrounded change {u} against {row['gap_margin_pct']} %")
                m = row.get("model_prediction")
                if not isinstance(m, dict):
                    out.append(f"C6.{s}: no model prediction (run the report with "
                               "--model-rules and --model-policy)")
                elif (m.get("cell"), m.get("scenario"), m.get("modules")) != (
                        f"v42_{s}", "s45", PHYSICS_MODULES) or not _num(m.get("vs_svf_mean_%")):
                    out.append(f"C6.{s}: the model's prediction is not S-45 on v42_{s}, "
                               f"{PHYSICS_MODULES}-module shifts")
    if not out:
        for k in ("C1", "C2"):
            fair = {json.dumps(rep[k][s]["fair"]) for s in SEEDS}
            if len(fair) > 1:
                out.append(f"{k}: the fair cell's number differs between seeds ({sorted(fair)})")
    return out


def load_archive(a) -> dict | None:
    sha, size, members = a.archive_sha256, a.archive_bytes, None
    if a.archive:
        p = Path(a.archive)
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if sha and sha.lower() != h.hexdigest():
            raise Refused(f"--archive-sha256 {sha} is not {p.name}'s sha256 {h.hexdigest()}")
        if size is not None and size != p.stat().st_size:
            raise Refused(f"--archive-bytes {size} is not {p.name}'s size {p.stat().st_size}")
        sha, size = h.hexdigest(), p.stat().st_size
        with tarfile.open(p, "r:gz") as t:
            members = t.getnames()
    if a.archive_list:
        listed = [x.strip() for x in Path(a.archive_list).read_text().splitlines() if x.strip()]
        if members is not None and set(listed) != set(members):
            raise Refused("--archive-list does not match the archive's members")
        members = listed
    if sha is None and size is None:
        if members is not None:
            raise Refused("an archive listing needs --archive-sha256 and --archive-bytes")
        return None
    if sha is None or size is None:
        raise Refused("give both --archive-sha256 and --archive-bytes (or --archive)")
    if not re.fullmatch(r"[0-9a-f]{64}", sha.lower()):
        raise Refused(f"--archive-sha256 {sha!r} is not a sha256")
    if size <= 0:
        raise Refused(f"--archive-bytes {size} is not a size")
    return {"sha256": sha.lower(), "bytes": size, "members": members}


@dataclass
class Ctx:
    root: Path
    model: dict | None = None
    model_path: Path | None = None
    physics: dict | None = None
    physics_path: Path | None = None
    archive: dict | None = None
    applied: set = field(default_factory=set)


# --------------------------------------------------------------------------- values
def _model(ctx: Ctx) -> dict:
    if ctx.model is None:
        raise Unavailable("needs --model-report")
    return ctx.model


def _physics(ctx: Ctx) -> dict:
    if ctx.physics is None:
        raise Unavailable("needs --physics-report")
    return ctx.physics


def _j(ctx: Ctx, s: str, v: str) -> dict:
    return _model(ctx)["seeds"][s]["judgement"][v]


def _worse(s1: dict) -> str:
    """The sign clause: the share of differing shifts worse, its one-sided p against 55 %
    (S1 since 2026-12-19), and the two-sided sign test (reported)."""
    diff = s1["better"] + s1["worse"]
    if not diff:
        return "no shift differs"
    share = pct(s1["worse_share_of_differing"], s1["worse"] / diff)
    return (f"{share} % worse, p {pval(s1['worse_share_p'])} against 55 %; two-sided p "
            f"{pval(s1['sign_test_p'])}")


def _judge_cells(x: dict) -> str:
    """Mean (interval) | better / worse (the sign clause) | skipped policy / bar | S1 / S2 / S3."""
    s1, s3 = x["S1"], x["S3"]
    return (f"{model_ci(s1['mean_%'], s1['ci95_%'])} | {s1['better']:,} / {s1['worse']:,} "
            f"({_worse(s1)}) | {fixed4(s3['skipped_per_shift'])} / "
            f"{fixed4(s3['bar_skipped_per_shift'])} | "
            f"{met(s1['met'])} / {met(x['S2']['met'])} / {met(s3['met'])}")


def _rows(lines: list[str]) -> str:
    return "\n".join(lines)


def _t71_summary(ctx, text, pos):
    """The binding unit: the verdict, the cells failing S1 or S3, the weakest cell's S1 and
    the pooled S2 and S3."""
    out = []
    for s in SEEDS:
        for v in JUDGED:
            jv = _j(ctx, s, v)
            pc, po = jv["per_cell"], jv["pooled"]
            w = weakest(pc)
            s1 = pc[w]["S1"]
            failed = jv["hybrid"]["cells_failing_S1_or_S3"]
            out.append(f"| {s[-1]} | {SCENARIO[v]} | **{jv['hybrid']['verdict']}** | "
                       f"{', '.join(failed) or 'none'} | {w} ({pc[w]['bar']}) | "
                       f"{model_ci(s1['mean_%'], s1['ci95_%'])}; {_worse(s1)} | "
                       f"{model_ci(po['S2']['mean_%'], po['S2']['ci95_%'])} | "
                       f"{fixed4(po['S3']['skipped_per_shift'])} / "
                       f"{fixed4(po['S3']['bar_skipped_per_shift'])} | "
                       f"{met(po['S2']['met'])} / {met(po['S3']['met'])} |")
    return _rows(out)


def _t71_cells(ctx, text, pos):
    out = []
    for s in SEEDS:
        for v in JUDGED:
            pc = _j(ctx, s, v)["per_cell"]
            for c in EVAL_CELLS:
                out.append(f"| {s[-1]} | {SCENARIO[v]} | {c} | {pc[c]['bar']} | "
                           f"{_judge_cells(pc[c])} | **{pc[c]['verdict']}** |")
    return _rows(out)


def _t72_reported(ctx, text, pos):
    """The other units, reported beside the binding one: the every-cell verdict (a win only if
    every cell wins) and the pooled S1-S3 and verdict."""
    out = []
    for s in SEEDS:
        for v in JUDGED:
            jv = _j(ctx, s, v)
            pc, p = jv["per_cell"], jv["pooled"]
            n = [sum(pc[c]["verdict"] == k for c in EVAL_CELLS) for k in ("win", "tie", "miss")]
            out.append(f"| {s[-1]} | {SCENARIO[v]} | {jv['every_cell']['verdict']} | "
                       f"{slash(n)} | {_judge_cells(p)} | {p['verdict']} |")
    return _rows(out)


def _short(pr: dict | None) -> str:
    if pr is None:
        return "not run"
    return model_ci(pr["mean_%"], pr["ci95_%"], unit="")


def _choices(ch: dict | None) -> str:
    if not isinstance(ch, dict) or not _num(ch.get("share")):
        raise Unavailable("a cell's choices (the share svf would make) are not in the report")
    k, n = ch["same_as_svf"], ch["decisions"]
    lo, hi = ch["wilson_95"]
    ex = wilson(k, n)
    return (f"{pct(ch['share'], k / n)} % ({span(pct(lo, ex[0]), pct(hi, ex[1]))} %; "
            f"{n:,} decisions)")


def _t73_s4(ctx, text, pos):
    out = []
    for s in SEEDS:
        for v in JUDGED:
            pc = _j(ctx, s, v)["per_cell"]
            for c in EVAL_CELLS:
                s4 = pc[c]["S4"]
                best = s4["best_rule_after_the_fact"]
                out.append(f"| {s[-1]} | {SCENARIO[v]} | {c} | {_short(s4.get('vs_svf-imm'))} | "
                           f"{_short(s4.get('vs_lw-imm'))} | {_short(s4.get(f'vs_{best}'))} "
                           f"({best}) | {_short(s4.get('vs_look8'))} | "
                           f"{_short(s4.get('vs_look32'))} | {_short(s4.get('vs_offline'))} | "
                           f"{_choices(pc[c].get('choices'))} |")
    return _rows(out)


def _t74_reported(ctx, text, pos):
    out = []
    for s in SEEDS:
        for v in REPORTED:
            p = _j(ctx, s, v)["pooled"]
            s1, s3 = p["S1"], p["S3"]
            out.append(f"| {s[-1]} | {SCENARIO[v]} | {model_ci(s1['mean_%'], s1['ci95_%'])} | "
                       f"{s1['better']:,} / {s1['worse']:,} ({_worse(s1)}) | "
                       f"{fixed4(s3['skipped_per_shift'])} / "
                       f"{fixed4(s3['bar_skipped_per_shift'])} |")
    return _rows(out)


def _verdicts(ctx, v: str) -> list[str]:
    return [_model(ctx)["seeds"][s]["verdict"][v] for s in SEEDS]


def pooled_phrase(mean) -> str:
    """'better pooled by 0.62 %' (the user's wording of 2026-12-19), 'worse pooled by ...' or
    'level pooled (0.00 %)'."""
    s = model_pct(mean)
    if s.startswith("+"):
        return f"better pooled by {s[1:]} %"
    if s.startswith(MINUS):
        return f"worse pooled by {s[1:]} %"
    return f"level pooled ({s} %)"


def claim(jv: dict) -> str:
    """One seed's binding reading for the summary's table: whether every cell is within the
    margins (S1 and S3) or which cells fail, how many cells are behind their bars on average,
    the pooled change, and the weakest cell with its change. Reworded on 2026-12-24, after the
    final set: the wording decided on 2026-12-19, 'no cell worse than its best script, and
    better pooled by X %', is false for a tie whose cells are all behind, and the bar is the
    best of the candidate rules, not the best script."""
    pc = jv["per_cell"]
    w = weakest(pc)
    weak = f"the weakest cell {w}, {model_pct(pc[w]['S1']['mean_%'])} %"
    pooled = pooled_phrase(jv["pooled"]["S2"]["mean_%"])
    n, behind = len(pc), sum(c["S1"]["mean_%"] < 0 for c in pc.values())
    where = {0: "none behind its bar", n: f"all {n} behind their bars"}.get(
        behind, f"{behind} of {n} behind their bars")
    failed = jv["hybrid"]["cells_failing_S1_or_S3"]
    if not failed:
        return f"every cell within the margins, {where}, and {pooled} ({weak})"
    fails = "1 cell fails" if len(failed) == 1 else f"{len(failed)} cells fail"
    return f"{fails}, {', '.join(failed)}; {where}, and {pooled} ({weak})"


def _readme_model(v: str):
    def fn(ctx, text, pos):
        parts = [f"seed {s[-1]} **{_model(ctx)['seeds'][s]['verdict'][v]}**: "
                 f"{claim(_j(ctx, s, v))}" for s in SEEDS]
        return f"| {'; '.join(parts)} |"
    return fn


def _gate_word(met_: bool) -> str:
    return "met" if met_ else "not met"


def _readme_gate3(ctx, text, pos):
    m = _model(ctx)
    gs = [m["seeds"][s]["gate3"] for s in SEEDS]
    return (f"| **{_gate_word(m['gate3']['met'])}**; seeds 0 / 1 / 2: "
            f"{slash(g['verdict'] for g in gs)}; pooled against svf "
            f"{slash(model_pct(g['pooled']['S2']['mean_%']) for g in gs)} % |")


def _t75_gate3(ctx, text, pos):
    m = _model(ctx)
    out = []
    for s in SEEDS:
        g = m["seeds"][s]["gate3"]
        pc, po = g["per_cell"], g["pooled"]
        w = weakest(pc)
        out.append(f"| {s[-1]} | **{g['verdict']}** | "
                   f"{', '.join(g['hybrid']['cells_failing_S1_or_S3']) or 'none'} | {w} | "
                   f"{model_ci(pc[w]['S1']['mean_%'], pc[w]['S1']['ci95_%'])}; "
                   f"{_worse(pc[w]['S1'])} | "
                   f"{model_ci(po['S2']['mean_%'], po['S2']['ci95_%'])} | "
                   f"{fixed4(po['S3']['skipped_per_shift'])} / "
                   f"{fixed4(po['S3']['bar_skipped_per_shift'])} | "
                   f"{met(po['S2']['met'])} / {met(po['S3']['met'])} |")
    out.append(f"| all | **{_gate_word(m['gate3']['met'])}** (met only if every seed meets it) "
               "| | | | | | |")
    return _rows(out)


def _roadmap_model(ctx, text, pos):
    return (f"Scheduler (no cell worse, the win pooled; seeds 0 / 1 / 2): S-45 "
            f"**{slash(_verdicts(ctx, 's45'))}**, S-v43 **{slash(_verdicts(ctx, 'v43'))}**.")


def _card_verdicts(ctx, text, pos):
    return (f"S-45 **{slash(_verdicts(ctx, 's45'))}**, S-v43 **{slash(_verdicts(ctx, 'v43'))}** "
            "(seeds 0 / 1 / 2; a miss if S1 or S3 fails in any cell, a win if S1 and S3 hold in "
            "every cell and S2 and S3 pooled over the cells, otherwise a tie).")


def _run_stem(ctx: Ctx) -> str:
    runs = [Path(str(_model(ctx)["seeds"][s]["policy"]["run"])).name for s in SEEDS]
    stems = {re.sub(r"_seed\d+$", "", r) for r in runs}
    if len(stems) != 1 or not all(r.endswith(f"_seed{i}") for i, r in enumerate(runs)):
        raise Unavailable(f"the seeds' runs {runs} are not one round's seeds 0-2")
    return stems.pop()


def _card_heading(ctx, text, pos):
    return f"(`{_run_stem(ctx)}_seed{{0,1,2}}`)"


def _card_checkpoints(ctx, text, pos):
    parts = []
    for s in SEEDS:
        p = _model(ctx)["seeds"][s]["policy"]
        parts.append(f"seed {s[-1]} `{p['model_sha256']}` / `{p['vecnormalize_sha256']}`")
    return "; ".join(parts) + " (model / normalization, as the one-shot recorded them)."


# the physics side
def _phys_seeds(ctx: Ctx) -> dict:
    p = _physics(ctx)
    c1, c2, c6 = p["C1"], p["C2"], p["C6"]
    return {"rate": [exact_rnd(c1[s], "allrl", 1) for s in SEEDS],
            "fair": exact_rnd(c1[SEEDS[0]], "fair", 1),
            "change": [sign(exact_rnd(c1[s], "change_pct", 1)) for s in SEEDS],
            "nt": [c2[s]["allrl"] for s in SEEDS], "fair_nt": c2[SEEDS[0]]["fair"],
            "c1": [c1[s]["met"] for s in SEEDS], "c2": [c2[s]["met"] for s in SEEDS],
            "c6": [sign(exact_rnd(c6[s], "change_pct", 1)) for s in SEEDS],
            "gap": [c6[s]["gap_found"] for s in SEEDS],
            "margin": margin_text(c6[SEEDS[0]]["gap_margin_pct"]),
            "pred": [model_pct(c6[s]["model_prediction"]["vs_svf_mean_%"]) for s in SEEDS]}


def _gap_word(g: bool) -> str:
    return "GAP" if g else "no gap"


def _readme_c1c2(ctx, text, pos):
    v = _phys_seeds(ctx)
    return (f"| **{slash(v['rate'])}** against {v['fair']} judged modules per hour; "
            f"{slash(v['nt'])} against {v['fair_nt']} not tested; C1 **{words(v['c1'])}**; "
            f"C2 **{words(v['c2'])}** |")


def _readme_c6(ctx, text, pos):
    v = _phys_seeds(ctx)
    return (f"| **{slash(v['c6'])} %** against the v4.2 cell (the model predicted "
            f"{slash(v['pred'])} %); **{slash(_gap_word(g) for g in v['gap'])}** "
            f"(margin {v['margin']} %) |")


def _gap_phrase(gaps: list[bool]) -> str:
    if not any(gaps):
        return "no gap for any seed"
    return "a gap for " + seed_list([i for i, g in enumerate(gaps) if g])


def _roadmap_physics(ctx, text, pos):
    v = _phys_seeds(ctx)
    c = (f"C1 and C2 {phrase(v['c1'])}" if v["c1"] == v["c2"] else
         f"C1 {phrase(v['c1'])}; C2 {phrase(v['c2'])}")
    return f"Cell: {c}; C6 {_gap_phrase(v['gap'])}."


def _card_physics(ctx, text, pos):
    v = _phys_seeds(ctx)
    return (f"C1 (the all-RL cell against the fair scripted cell) {phrase(v['c1'])}; C6 "
            f"{_gap_phrase(v['gap'])} ({slash(v['c6'])} % against the v4.2 cell under svf; "
            f"6 shifts of 30 modules, seeds 3001{DASH}3006).")


def _t91(ctx, text, pos):
    v, c1 = _phys_seeds(ctx), _physics(ctx)["C1"]
    return _rows(f"| {s[-1]} | **{v['rate'][i]}** | {v['fair']} | {v['change'][i]} % | "
                 f"{c1[s]['shifts_above']} | **{met(v['c1'][i])}** | {v['nt'][i]} / "
                 f"{v['fair_nt']} | **{met(v['c2'][i])}** |" for i, s in enumerate(SEEDS))


def _t92(ctx, text, pos):
    v, c6 = _phys_seeds(ctx), _physics(ctx)["C6"]
    out = []
    for i, s in enumerate(SEEDS):
        r = c6[s]
        m = r["model_prediction"]
        out.append(f"| {s[-1]} | {exact_rnd(r, 'allrl', 1)} | {exact_rnd(r, 'v42_svf', 1)} | "
                   f"{v['c6'][i]} % | {r['shifts_above']} | {slash(r['not_tested'])} | "
                   f"**{_gap_word(r['gap_found'])}** (margin {v['margin']} %) | "
                   f"{model_ci(m['vs_svf_mean_%'], m['ci95_%'])} ({m['shifts']:,} shifts) |")
    return _rows(out)


def _t93(ctx, text, pos):
    c3 = _physics(ctx)["C3"]
    out = []
    for name in PHYSICS_CELLS:
        q = c3[name]
        sc = q.get("scheduler")
        dec = (f"{sc['decisions']:,} ({sc['per_shift']}; {sc['invalid']}; {sc['same_as_svf']})"
               if sc else "svf (a rule)")
        out.append(f"| {name} | {q['judged']:,} / {q['modules']:,} | {q['escapes']} | "
                   f"{q['false_rejects']} | {pct(q['sort_correct_rate'])} % | "
                   f"{q['not_tested']} | {q['operator_interventions']} | "
                   f"{pct(q['utilization_mean'])} % | {dec} |")
    return _rows(out)


MODEL_TABLES = ("results: Table 7.1 binding", "results: Table 7.1 each cell",
                "results: Table 7.2 every cell and pooled", "results: Table 7.3 S4",
                "results: Table 7.4", "results: Table 7.5 gate")
PHYSICS_TABLES = ("results: Table 9.1", "results: Table 9.2", "results: Table 9.3")


def _rel(ctx: Ctx, path: Path | None) -> str:
    try:
        return path.resolve().relative_to(ctx.root.resolve()).as_posix()
    except (ValueError, AttributeError) as exc:
        raise Unavailable("the report is not in the repository: commit it, or name its "
                          "committed path in the source comment by hand") from exc


def _source(names, what: str, path_of, tail):
    def fn(ctx, text, pos):
        missing = [n for n in names if n not in ctx.applied]
        if missing:
            raise Unavailable(f"the tables are not all filled ({', '.join(missing)})")
        return f"<!-- Source of {what}: {_rel(ctx, path_of(ctx))} ({tail(ctx)}). -->"
    return fn


def _model_tail(ctx):
    commit = (_model(ctx).get("rules_git") or {}).get("commit") or "?"
    return f"scripts/scheduler_v43_report.py over the one-shot runs at {commit[:7]}"


def _physics_tail(ctx):
    return "scripts/v43_physics_report.py --json, the final shifts 3001-3006"


# the release
def _card_archive(ctx, text, pos):
    if ctx.archive is None:
        raise Unavailable("needs the archive (--archive, or --archive-sha256 and "
                          "--archive-bytes with --archive-list)")
    if ctx.archive["members"] is None:
        raise Unavailable("needs --archive or --archive-list to confirm the run directories "
                          "are in the archive")
    head = [ln for ln in text[:pos].splitlines() if ln.startswith("## ")][-1]
    m = re.search(r"\(`(cell_scheduler_(r\d+[a-z]?))_seed\{0,1,2\}`\)", head)
    if not m:
        raise Unavailable(f"no run name in the card's heading {head!r} (fill it first: "
                          "--model-report)")
    # what the archive ships (decided by the user on 2026-12-19): the three locked runs and the
    # raw-observation ablation (one seed, against the locked round), each with its final
    # checkpoint and normalization; no intermediate checkpoint
    members = {x.rstrip("/") for x in ctx.archive["members"]}
    raw = f"cell_scheduler_raw_{m.group(2)}_seed{RAW_SEED}"
    from polypanda.scheduling.v43_lock import AVERAGED, judged_checkpoint
    averaged = judged_checkpoint(m.group(2)) == AVERAGED
    what = "averaged policy" if averaged else "final checkpoint"
    need = [f"runs/{n}/{f}" for n in (*(f"{m.group(1)}_seed{s}" for s in range(3)), raw)
            for f in (AVERAGED_FILES if averaged else RUN_FILES)]
    absent = [x for x in need if x not in members]
    if absent:
        raise Unavailable(f"not in the archive: {', '.join(absent)}")
    inter = sorted(x for x in members if "/checkpoints/" in f"{x}/")
    if inter:
        raise Unavailable(f"intermediate checkpoints in the archive (none ship): {inter[0]}"
                          + (f" and {len(inter) - 1} more" if len(inter) > 1 else ""))
    return (f"Its run directories, `{m.group(1)}_seed{{0,1,2}}`, and the raw-observation "
            f"ablation's, `{raw}`, each with its {what} and normalization, are in "
            f"the v4.3 model archive `{ARCHIVE_NAME}` ({ctx.archive['bytes'] / 1e6:.1f} MB, "
            f"sha256 `{ctx.archive['sha256']}`; `scripts/package_models.py --tag v4.3`).")


# --------------------------------------------------------------------------- the fills
@dataclass
class Fill:
    name: str
    file: str
    old: str
    new: Callable[[Ctx, str, int], str]
    inputs: str                       # what it copies from, for the listing
    follow_up: str | None = None      # what a person must still change beside it


M, P = "model report", "physics report"
FILLS = [
    # the summary page: the v4.3 table and the roadmap row
    Fill("readme: S-45 row", PAGE,
         "| TODO(v4.3 model): S-45, per seed: the verdict; no cell worse than its best script, "
         "and better pooled by X %; the weakest cell's name and its change |",
         _readme_model("s45"), f"{M} verdicts, the pooled mean, the weakest cells"),
    Fill("readme: S-v43 row", PAGE,
         "| TODO(v4.3 model): S-v43, per seed: the verdict; no cell worse than its best script, "
         "and better pooled by X %; the weakest cell's name and its change |",
         _readme_model("v43"), f"{M} verdicts, the pooled mean, the weakest cells"),
    Fill("readme: gate row", PAGE,
         "| TODO(v4.3 model): decision 3's gate: met or not; each seed's gate verdict and its "
         "pooled mean against svf |", _readme_gate3, f"{M} gate3"),
    Fill("readme: C1 and C2 row", PAGE, "| TODO(v4.3 physics): C1 and C2 |", _readme_c1c2,
         f"{P} C1, C2"),
    Fill("readme: C6 row", PAGE, "| TODO(v4.3 physics): C6 |", _readme_c6,
         f"{P} C6 and the model's prediction"),
    Fill("roadmap: scheduler", PAGE, "Scheduler: TODO(v4.3 model): the verdicts.",
         _roadmap_model, f"{M} verdicts"),
    Fill("roadmap: cell", PAGE, "Cell: TODO(v4.3 physics): C1, C2 and C6.",
         _roadmap_physics, f"{P} C1, C2, C6"),
    # docs/results.md: the tables
    Fill(MODEL_TABLES[0], "docs/results.md",
         "| TODO(v4.3 model): Table 7.1, the binding unit, one row per seed and judged scenario |",
         _t71_summary, f"{M} hybrid, per_cell, pooled"),
    Fill(MODEL_TABLES[1], "docs/results.md",
         "| TODO(v4.3 model): Table 7.1 each cell, one row per seed, judged scenario and cell |",
         _t71_cells, f"{M} per_cell"),
    Fill(MODEL_TABLES[2], "docs/results.md",
         "| TODO(v4.3 model): Table 7.2, the every-cell and pooled verdicts, one row per seed and "
         "judged scenario |", _t72_reported, f"{M} every_cell, pooled"),
    Fill(MODEL_TABLES[3], "docs/results.md",
         "| TODO(v4.3 model): Table 7.3 S4, one row per seed, judged scenario and cell |",
         _t73_s4, f"{M} per_cell S4, choices"),
    Fill(MODEL_TABLES[4], "docs/results.md",
         "| TODO(v4.3 model): Table 7.4, one row per seed and reported scenario |",
         _t74_reported, f"{M} v43_ff02, v43_ff10 pooled"),
    Fill(MODEL_TABLES[5], "docs/results.md",
         "| TODO(v4.3 model): Table 7.5, decision 3's gate, one row per seed and the gate |",
         _t75_gate3, f"{M} gate3"),
    Fill("results: model source", "docs/results.md",
         "<!-- TODO(v4.3 model): the source of Tables 7.1-7.5 (the committed report's path) -->",
         _source(MODEL_TABLES, "Tables 7.1-7.5", lambda c: c.model_path, _model_tail),
         "the model report's path"),
    Fill(PHYSICS_TABLES[0], "docs/results.md",
         "| TODO(v4.3 physics): Table 9.1, one row per seed |", _t91, f"{P} C1, C2"),
    Fill(PHYSICS_TABLES[1], "docs/results.md",
         "| TODO(v4.3 physics): Table 9.2, one row per seed |", _t92,
         f"{P} C6 and the model's prediction"),
    Fill(PHYSICS_TABLES[2], "docs/results.md",
         "| TODO(v4.3 physics): Table 9.3, one row per cell |", _t93, f"{P} C3"),
    Fill("results: physics source", "docs/results.md",
         "<!-- TODO(v4.3 physics): the source of Tables 9.1-9.3 (the committed report's path) -->",
         _source(PHYSICS_TABLES, "Tables 9.1-9.3", lambda c: c.physics_path, _physics_tail),
         "the physics report's path"),
    # docs/model_cards.md: the scheduler's card
    Fill("card: heading", "docs/model_cards.md", "(TODO(v4.3 model): the locked runs)",
         _card_heading, f"{M} policy runs"),
    Fill("card: checkpoints", "docs/model_cards.md",
         "TODO(v4.3 model): the sha256 prefixes per seed.", _card_checkpoints,
         f"{M} policy sha256"),
    Fill("card: verdicts", "docs/model_cards.md", "TODO(v4.3 model): the card's verdicts.",
         _card_verdicts, f"{M} verdicts"),
    Fill("card: physics", "docs/model_cards.md", "TODO(v4.3 physics): the card's C1 and C6.",
         _card_physics, f"{P} C1, C6"),
    Fill("card: archive", "docs/model_cards.md",
         "TODO(v4.3 release): its run directories and the raw-observation ablation's, each with "
         "its final checkpoint and normalization, in the v4.3 model archive "
         "(`scripts/package_models.py --tag v4.3`).", _card_archive,
         "archive sha256, size and members (the locked runs and the raw ablation)"),
]

MANUAL = {"v4.3 prose": "prose, for a person (first person in the summary)",
          "v4.3 figures": "a figure to render with scripts/plot_v43_model.py, then its link and "
                          "caption",
          "v4.3 model": "not in the model report's structured fields",
          "v4.3 physics": "not in the physics report's structured fields",
          "v4.3 release": "not in the inputs (the release steps)"}


# --------------------------------------------------------------------------- the listing
def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def needs_of(text: str, m: re.Match) -> str:
    e = text.find("\n", m.end())
    after = text[m.end():len(text) if e == -1 else e].lstrip(": ")
    cut = len(after)
    for d in (" TODO(", "|", "-->"):
        i = after.find(d)
        if i != -1:
            cut = min(cut, i)
    need = after[:cut].strip().rstrip(".")
    return (need or "(the placeholder's cell)")[:150]


def inventory(texts: dict[str, str]) -> list[dict]:
    out = []
    for f, text in texts.items():
        spans = [(mm.start(), mm.end(), fl) for fl in FILLS if fl.file == f
                 for mm in re.finditer(re.escape(fl.old), text)]
        for m in TODO_RE.finditer(text):
            fl = next((x for s, e, x in spans if s <= m.start() < e), None)
            status = (f"auto from {fl.inputs}" if fl else
                      "manual: " + MANUAL.get(m[1], "an unknown v4.3 tag"))
            out.append({"file": f, "line": line_of(text, m.start()), "tag": m[1],
                        "needs": needs_of(text, m), "status": status})
    return out


# --------------------------------------------------------------------------- the run
def run(ctx: Ctx, texts: dict[str, str]) -> tuple[dict[str, str], list[dict]]:
    new = dict(texts)
    actions = []
    for fl in FILLS:
        text = new[fl.file]
        n = text.count(fl.old)
        if n == 0:
            actions.append({"fill": fl.name, "file": fl.file, "status": "absent",
                            "why": "not in the file (already filled, or removed by hand)"})
            continue
        if n > 1:
            actions.append({"fill": fl.name, "file": fl.file, "status": "skipped",
                            "why": f"{n} matches; fill by hand"})
            continue
        pos = text.index(fl.old)
        try:
            rep = fl.new(ctx, text, pos)
        except Unavailable as exc:
            actions.append({"fill": fl.name, "file": fl.file, "line": line_of(text, pos),
                            "status": "manual", "why": str(exc)})
            continue
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise Refused(f"{fl.name}: the input lacks what the fill reads ({exc!r})") from exc
        new[fl.file] = text[:pos] + rep + text[pos + len(fl.old):]
        ctx.applied.add(fl.name)
        actions.append({"fill": fl.name, "file": fl.file, "line": line_of(text, pos),
                        "status": "filled", "old": fl.old, "new": rep,
                        "follow_up": fl.follow_up})
    return new, actions


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--model-report", type=Path,
                   help="scripts/scheduler_v43_report.py --out on the final set's one-shot")
    p.add_argument("--physics-report", type=Path,
                   help="scripts/v43_physics_report.py --json on the final shifts")
    p.add_argument("--archive", type=Path, help="the model archive itself")
    p.add_argument("--archive-sha256")
    p.add_argument("--archive-bytes", type=int)
    p.add_argument("--archive-list", type=Path, help="`tar -tzf` of the archive")
    p.add_argument("--apply", action="store_true", help="write the changes")
    p.add_argument("--json", type=Path, help="write the listing and actions as JSON")
    a = p.parse_args(argv)

    ctx = Ctx(root=a.root)
    try:
        texts = {f: (a.root / f).read_text(encoding="utf-8") for f in FILES}
        if a.model_report:
            ctx.model, ctx.model_path = read_report(a.model_report, "model"), a.model_report
            if probs := check_model_report(ctx.model):
                raise Refused(f"the model report {a.model_report}:\n  - "
                              + "\n  - ".join(probs))
        if a.physics_report:
            ctx.physics = read_report(a.physics_report, "physics")
            ctx.physics_path = a.physics_report
            if probs := check_physics_report(ctx.physics):
                raise Refused(f"the physics report {a.physics_report}:\n  - "
                              + "\n  - ".join(probs))
        ctx.archive = load_archive(a)
        inv = inventory(texts)
        new, actions = run(ctx, texts)
    except Refused as exc:
        print(f"REFUSED, nothing written: {exc}", file=sys.stderr)
        return 2

    why = {(x["file"], x.get("line")): x["why"] for x in actions if x["status"] == "manual"}
    remaining = []
    for f, text in new.items():
        for m in TODO_RE.finditer(text):
            ln = line_of(text, m.start())
            remaining.append({"file": f, "line": ln, "tag": m[1], "needs": needs_of(text, m),
                              "why": why.get((f, ln)) or MANUAL.get(m[1], "unknown tag")})
    counts: dict[str, int] = {}
    for x in inv:
        counts[x["tag"]] = counts.get(x["tag"], 0) + 1
    print(f"v4.3 placeholders in {', '.join(FILES)} under {a.root}: {len(inv)} "
          f"({'; '.join(f'TODO({k}) {v}' for k, v in sorted(counts.items()))})")
    for x in inv:
        print(f"  {x['file']}:{x['line']} [{x['tag']}] needs: {x['needs']}\n"
              f"      -> {x['status']}")
    print()
    for x in actions:
        if x["status"] == "filled":
            print(f"FILL   {x['file']}:{x['line']} {x['fill']}:\n       - {x['old']}\n"
                  + "\n".join(f"       + {ln}" for ln in x["new"].splitlines()))
            if x["follow_up"]:
                print(f"       FOLLOW-UP: {x['follow_up']}")
        elif x["status"] in ("manual", "skipped"):
            print(f"LEAVE  {x['file']}:{x.get('line', '?')} {x['fill']}: {x['why']}")
    changed = [f for f in FILES if new[f] != texts[f]]
    print(f"\n{len(remaining)} placeholders " + ("remain" if a.apply else
                                                 "would remain after this run"))
    for x in remaining:
        print(f"  {x['file']}:{x['line']} [{x['tag']}] {x['needs'][:90]}\n      ({x['why']})")
    if a.apply:
        for f in changed:
            (a.root / f).write_text(new[f], encoding="utf-8")
        print(f"\nwritten: {', '.join(changed) or 'nothing (no change)'}")
    else:
        print(f"\nnot written (no --apply); would change: {', '.join(changed) or 'nothing'}")
    if a.json:
        a.json.write_text(json.dumps({"inventory": inv, "counts": counts, "actions": actions,
                                      "remaining": remaining, "changed": changed,
                                      "applied": bool(a.apply)}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
