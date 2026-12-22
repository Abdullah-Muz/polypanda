"""v4.2 release day: list every placeholder left in the write-up (README.md, docs/results.md,
docs/model_cards.md) and fill the ones whose values are in the committed result files given.

Placeholders are `TODO(v4.2 cell)` (the cell's final shifts, C1-C5), `TODO(unload r3)` (the
unload's round 3: its verdicts and U1-U3) and `TODO(release)` (the model archive). Without
--apply nothing is written: the script prints each placeholder with file:line and what it needs,
and the changes --apply would make.

Inputs (each optional):
- --cell-report: the final shifts' JSON from scripts/v42_cell_report.py --json. Refused (exit 2,
  nothing written) if its integrity check lists a problem or a note (a final report has none),
  if any cell is PENDING, or if C1/C2 are not each training seed's on the final shifts
  2001-2006.
- --unload-report: the unload one-shot JSON from scripts/unload_v42_report.py --out, run once at
  the unload lock. Refused unless it is on unload_final_v1 with its bars applied, has seeds 0-2
  and nothing PENDING, and each seed's verdict follows from its U1-U3.
- the model archive: --archive PATH (its sha256, size and members read from the file), or
  --archive-sha256 and --archive-bytes as printed by scripts/package_models.py, with
  --archive-list (a `tar -tzf` listing) to confirm which run directories it holds. An --archive
  is refused unless it is named polypanda-models-v4.2.tar.gz and its runs/MANIFEST.json has
  tag v4.2 (an earlier release's archive would write its own size into the README).

What --apply fills: only table cells, verdict cells and number lists, copied from the inputs and
written as the neighbouring numbers are (rates to 1 decimal like "60.4 judged modules per hour",
times to 2, Wilson intervals as "98.4-99.8 %"). A value that cannot be rounded to the text's
precision without the unrounded number (e.g. 59.85 to 1 decimal) is not written: its
placeholder stays and is reported. Prose (headline clauses, what C3-C5 mean, lessons,
limitations, captions) always stays for a person, and so does every placeholder whose value is
not in the inputs.

The two-way drafts (`VARIANT L` / `VARIANT S` in README.md) are never touched unless
--outcome L|S is given; then each is resolved as the preview branches v42-readme-preview-L/-S
resolved them (the matching draft put in place, the other and its comment deleted, and the
previews' tense edits), and the cell and unload placeholders inside the kept draft are filled
like the others. An unload one-shot report with --outcome S is refused (S means no one-shot ran).
Once README.md is resolved (no drafts left), its outcome is read from its unload row: --outcome
may be left out, and a different --outcome is refused. The cell report must hold exactly the
outcome's cells (S, the unload scripted: 13, C5 for the pick and the place; L: 16, C5 also for
the unload); without an outcome either set is accepted.

A second run with the same inputs changes nothing.

  python scripts/fill_v42_writeup.py [--root DIR] [--cell-report JSON] [--unload-report JSON]
      [--archive PATH | --archive-sha256 HEX --archive-bytes N [--archive-list FILE]]
      [--outcome L|S] [--apply] [--json OUT]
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

FILES = ("README.md", "docs/results.md", "docs/model_cards.md")
TODO_RE = re.compile(r"TODO\(([^)]*)\)")
SEEDS = ("seed0", "seed1", "seed2")
FINAL_SHIFTS = [2001, 2002, 2003, 2004, 2005, 2006]
UNLOAD_SET = "unload_final_v1"
UNLOAD_N = 300
TAG = "v4.2"
ARCHIVE_NAME = f"polypanda-models-{TAG}.tar.gz"    # scripts/package_models.py --tag v4.2
MANIFEST = "runs/MANIFEST.json"                    # its {"tag": ..., "files": ...}
DASH = "–"                     # the en dash the docs use in ranges
# each outcome's cells (scripts/v42_cell_report.py's C3 keys and C5 skills; configs/v42_cells.yaml
# on v42-integration since D6 is S's): S the unload scripted, 13 cells; L the unload learned, 16
CELL_KINDS = {"S": ("v42", "v41style", "loo_pick", "loo_place"),
              "L": ("v42", "v41style", "loo_pick", "loo_unload", "loo_place")}
LOO = {"S": ("pick", "place"), "L": ("pick", "unload", "place")}


def cell_names(outcome: str) -> list[str]:
    return ["fair"] + [f"{k}_seed{i}" for k in CELL_KINDS[outcome] for i in range(len(SEEDS))]


class Refused(Exception):
    """An input the write-up must not be filled from."""


class Unavailable(Exception):
    """This placeholder's value is not (exactly) in the inputs."""


# --------------------------------------------------------------------------- formatting
def rnd(x, places: int) -> str:
    """`x` to `places` decimals, half up, as the docs write it. Refuses when the digits dropped
    are exactly a 5: the input was itself rounded, so either neighbour could be right."""
    if isinstance(x, bool) or not isinstance(x, (int, float, Decimal)):
        raise Unavailable(f"{x!r} is not a number")
    d = x if isinstance(x, Decimal) else Decimal(str(x))
    frac = format(abs(d), "f").partition(".")[2]
    if len(frac) > places and frac[places:].rstrip("0") == "5":
        raise Unavailable(f"{x} cannot be written to {places} decimal(s) without its "
                          "unrounded value")
    return format(d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP), "f")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """scripts/place_v42_report.py's wilson, which scripts/unload_v42_report.py uses."""
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def pct(fraction, exact: float | None = None) -> str:
    """A Wilson bound (a fraction, as the report rounds it to 4 decimals) as a percentage to 1
    decimal; 100 % as "100". If the report's 4 decimals end on a tie at 1 decimal, the bound
    recomputed from the report's own counts decides, provided it rounds to the report's value."""
    if fraction == 1:
        return "100"
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool):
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


def phrase(flags: list[bool]) -> str:
    """'met by every seed', 'missed by every seed' or 'met by seeds 0 and 2, missed by seed 1'."""
    if all(flags):
        return "met by every seed"
    if not any(flags):
        return "missed by every seed"
    met = [i for i, f in enumerate(flags) if f]
    missed = [i for i, f in enumerate(flags) if not f]
    return f"met by {seed_list(met)}, missed by {seed_list(missed)}"


def words(flags: list[bool]) -> str:
    return slash("met" if f else "missed" for f in flags)


# --------------------------------------------------------------------------- inputs
def _pending_paths(x, path="") -> list[str]:
    if isinstance(x, str):
        return [path or "(top)"] if x.strip().upper() == "PENDING" else []
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in _pending_paths(v, f"{path}.{k}" if path else k)]
    if isinstance(x, list):
        return [p for i, v in enumerate(x) for p in _pending_paths(v, f"{path}[{i}]")]
    return []


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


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


def check_cell_report(rep: dict, outcome: str | None = None) -> list[str]:
    out = []
    ig = rep.get("integrity")
    if not isinstance(ig, dict):
        return ["no integrity section: not a scripts/v42_cell_report.py report"]
    out += [f"integrity problem: {p}" for p in ig.get("problems") or []]
    out += [f"integrity note (a final report has none): {n}" for n in ig.get("notes") or []]
    if rep.get("pending"):
        out.append(f"pending cells: {', '.join(map(str, rep['pending']))}")
    out += [f"PENDING at {p}" for p in _pending_paths(rep)]
    for k in ("C1", "C2", "C3", "C4", "C5"):
        if not isinstance(rep.get(k), dict):
            out.append(f"no {k} section")
    if out:
        return out
    cells = set(rep.get("C3") or {})
    c5 = {s: sorted(v) if isinstance(v, dict) else v for s, v in rep["C5"].items()}
    fits = [o for o in ([outcome] if outcome else ["S", "L"])
            if cells == set(cell_names(o)) and c5 == {s: sorted(LOO[o]) for s in SEEDS}]
    if not fits:
        for o in [outcome] if outcome else ["S", "L"]:
            want = set(cell_names(o))
            out.append(f"not outcome {o}'s {len(want)} cells: {len(cells)} cells (missing "
                       f"{sorted(want - cells)}, extra {sorted(cells - want)}), C5 {c5}")
        return out
    for c in ("C1", "C2"):
        if sorted(rep[c]) != list(SEEDS):
            out.append(f"{c} has seeds {sorted(rep[c])}, not {list(SEEDS)}")
            continue
        for s in SEEDS:
            row = rep[c][s]
            if not isinstance(row, dict):
                out.append(f"{c}.{s} is not a result")
                continue
            if row.get("shifts") != FINAL_SHIFTS:
                out.append(f"{c}.{s} is on shifts {row.get('shifts')}, not the final "
                           f"{FINAL_SHIFTS}")
            if not (_num(row.get("v42")) and _num(row.get("fair"))
                    and isinstance(row.get("met"), bool)):
                out.append(f"{c}.{s} lacks v42 / fair / met")
    return out


def check_unload_report(rep: dict) -> list[str]:
    out = [f"PENDING at {p}" for p in _pending_paths(rep)]
    if rep.get("set") != UNLOAD_SET:
        out.append(f"set {rep.get('set')!r}, not {UNLOAD_SET} (only the one-shot fills the "
                   "write-up)")
    if rep.get("bars_apply") is not True:
        out.append("bars_apply is not true")
    seeds = rep.get("seeds")
    if not isinstance(seeds, dict) or sorted(seeds) != list(SEEDS):
        out.append(f"seeds {sorted(seeds) if isinstance(seeds, dict) else seeds}, not "
                   f"{list(SEEDS)}")
        return out
    for s in SEEDS:
        r = seeds[s]
        try:
            u1, u2, u3 = r["U1"]["met"], r["U2_time"]["met"], r["U3_nest_force_p90"]["met"]
            k, n = (int(v) for v in r["U1"]["success"].split("/"))
            r["U1"]["success_wilson_95"][1]
            r["U2_time"]["all"]["median_s"]
            r["U3_nest_force_p90"]["policy"], r["U3_nest_force_p90"]["script"]
            verdict = r["verdict"]
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            out.append(f"{s}: not an unload_v42_report.py seed ({exc!r})")
            continue
        if n != UNLOAD_N:
            out.append(f"{s}: {k}/{n}, not of {UNLOAD_N}")
        want = "win" if u1 and (u2 or u3) else "tie" if u1 else "miss"
        if verdict != want:
            out.append(f"{s}: verdict {verdict!r} does not follow from U1-U3 ({want})")
    if not out:
        for key, get in (("script success", lambda r: r.get("script_success")),
                         ("script p90", lambda r: r["U3_nest_force_p90"]["script"]),
                         ("commit", lambda r: r.get("git"))):
            vals = {json.dumps(get(seeds[s])) for s in SEEDS}
            if len(vals) > 1:
                out.append(f"the seeds disagree on the {key}: {sorted(vals)}")
    return out


def archive_tag(t: tarfile.TarFile, name: str) -> str:
    """The tag in the archive's runs/MANIFEST.json (scripts/package_models.py writes it)."""
    try:
        f = t.extractfile(MANIFEST)
        tag = json.loads(f.read().decode("utf-8")).get("tag") if f else None
    except KeyError:
        raise Refused(f"{name} has no {MANIFEST}: not a scripts/package_models.py "
                      "archive") from None
    except (ValueError, AttributeError) as exc:
        raise Refused(f"{name}'s {MANIFEST} is not a manifest ({exc!r})") from None
    return tag


def load_archive(a) -> dict | None:
    sha, size, members = a.archive_sha256, a.archive_bytes, None
    if a.archive:
        p = Path(a.archive)
        if p.name != ARCHIVE_NAME:
            raise Refused(f"--archive {p.name} is not {ARCHIVE_NAME}: only the {TAG} model "
                          "archive fills the write-up")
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
            tag = archive_tag(t, p.name)
        if tag != TAG:
            raise Refused(f"{p.name}'s {MANIFEST} has tag {tag!r}, not {TAG!r}")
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
    cell: dict | None = None
    unload: dict | None = None
    unload_path: Path | None = None
    archive: dict | None = None
    outcome: str | None = None
    applied: set = field(default_factory=set)


# --------------------------------------------------------------------------- values
def rate(row: dict, key: str) -> str:
    """A C1 pooled rate (the report's 2 decimals) to 1 decimal. On a tie (e.g. 59.85) the
    report's unrounded `<key>_exact` decides, provided it rounds to the report's value; without
    it the placeholder stays (Unavailable)."""
    try:
        return rnd(row[key], 1)
    except Unavailable:
        exact = row.get(f"{key}_exact")
        if not _num(exact) or round(exact, 2) != row[key]:
            raise
        return rnd(round(exact, 6), 1)


def cell_values(ctx: Ctx) -> dict:
    if ctx.cell is None:
        raise Unavailable("needs --cell-report")
    c1, c2 = ctx.cell["C1"], ctx.cell["C2"]
    fair = {json.dumps(c1[s]["fair"]) for s in SEEDS}
    fair_nt = {json.dumps(c2[s]["fair"]) for s in SEEDS}
    if len(fair) > 1 or len(fair_nt) > 1:
        raise Unavailable(f"the fair cell's numbers differ between seeds ({fair}, {fair_nt})")
    for s in SEEDS:
        if not (isinstance(c2[s]["v42"], int) and isinstance(c2[s]["fair"], int)):
            raise Unavailable(f"C2.{s}: not-tested counts are not whole numbers")
    return {"rate": [rate(c1[s], "v42") for s in SEEDS], "fair": rate(c1[SEEDS[0]], "fair"),
            "nt": [c2[s]["v42"] for s in SEEDS], "fair_nt": c2[SEEDS[0]]["fair"],
            "c1": [c1[s]["met"] for s in SEEDS], "c2": [c2[s]["met"] for s in SEEDS],
            "shifts": len(c1[SEEDS[0]]["shifts"])}


def c1c2_phrase(v: dict) -> str:
    if v["c1"] == v["c2"]:
        return f"C1 and C2 {phrase(v['c1'])}"
    return f"C1 {phrase(v['c1'])}; C2 {phrase(v['c2'])}"


def unload_seeds(ctx: Ctx) -> list[dict]:
    if ctx.unload is None:
        raise Unavailable("needs --unload-report")
    return [ctx.unload["seeds"][s] for s in SEEDS]


# --------------------------------------------------------------------------- the fills
@dataclass
class Fill:
    name: str
    file: str
    old: str
    new: Callable[[Ctx, str, int], str]
    inputs: str                       # what it copies from, for the listing
    outcome: str | None = None        # only with this --outcome (it sits in a draft)
    follow_up: str | None = None      # what a person must still change beside it


def _cell_row(ctx, text, pos):
    v = cell_values(ctx)
    return (f"| **{slash(v['rate'])}** judged modules per hour; {slash(v['nt'])} not tested | "
            f"Fair cell {v['fair']} per hour; {v['fair_nt']} not tested | C1 higher "
            "throughput, C2 no more modules untested, each seed: "
            f"C1 **{words(v['c1'])}**; C2 **{words(v['c2'])}** |")


def _roadmap_cell(ctx, text, pos):
    v = cell_values(ctx)
    return (f"Cell: {slash(v['rate'])} against {v['fair']} judged modules per hour on "
            f"{v['shifts']} held-out shifts, {c1c2_phrase(v)} (")


def _results_cell(ctx, text, pos):
    v = cell_values(ctx)
    return (f"| The cell (C1-C5) | not run | C1 **{words(v['c1'])}**; "
            f"C2 **{words(v['c2'])}** |")


def _headline_c1c2(ctx, text, pos):
    v = cell_values(ctx)
    return (f"{slash(v['rate'])} against {v['fair']} judged modules per hour and "
            f"{slash(v['nt'])} against {v['fair_nt']} modules not tested, {c1c2_phrase(v)}.")


def _results_unload(ctx, text, pos):
    seeds = unload_seeds(ctx)
    return ("| Unload from the nest | round 2 locked nothing; round 3 is the last | "
            f"**{slash(r['verdict'] for r in seeds)}** |")


def _unload_learned(ctx, text, pos):
    seeds = unload_seeds(ctx)
    held = [r["U1"]["success"].split("/")[0] for r in seeds]
    wil = []
    for r in seeds:
        k, n = (int(v) for v in r["U1"]["success"].split("/"))
        lo, hi = r["U1"]["success_wilson_95"]
        ex = wilson(k, n)
        wil.append(span(pct(lo, ex[0]), pct(hi, ex[1])))
    med = [r["U2_time"]["all"]["median_s"] for r in seeds]
    if any(not _num(m) or m >= 0 for m in med):
        raise Unavailable(f"a paired median is not below 0 ({med}): 'faster' would be wrong")
    try:
        pol = [r["policy"]["time_s_p50_p90_max"]["all"][0] for r in seeds]
        scr = ctx.unload["script"]["summary"]["time_s_p50_p90_max"]["all"][0]
    except (KeyError, TypeError, IndexError) as exc:
        raise Unavailable(f"the median times are not in the report ({exc!r})") from exc
    lo, hi = rnd(min(pol), 2), rnd(max(pol), 2)
    return (f"**{slash(held)}** of {UNLOAD_N} out and held ({slash(wil)} %); "
            f"**{slash(rnd(-m, 2) for m in med)} s faster** (paired median; "
            f"{span(lo, hi)} s against {rnd(scr, 2)} s)")


def _unload_script(ctx, text, pos):
    k, n = unload_seeds(ctx)[0]["script_success"].split("/")
    return f"{int(k)} / {int(n)}"


def _unload_u12(ctx, text, pos):
    seeds = unload_seeds(ctx)
    u1 = [r["U1"]["met"] for r in seeds]
    u2 = [r["U2_time"]["met"] for r in seeds]
    p = phrase(u1) if u1 == u2 else f"U1 {phrase(u1)}; U2 {phrase(u2)}"
    return f"U2 faster (at least 0.5 s): **{p}**."


def _unload_u3(ctx, text, pos):
    seeds = unload_seeds(ctx)
    u3 = [r["U3_nest_force_p90"]["met"] for r in seeds]
    p90 = [rnd(r["U3_nest_force_p90"]["policy"], 1) for r in seeds]
    return (f"U3 gentler (nest-force p90 at least 20 % lower): **{phrase(u3)}** (p90 nest force "
            f"{slash(p90)} against {rnd(seeds[0]['U3_nest_force_p90']['script'], 1)} N).")


def _unload_verdicts(ctx, text, pos):
    return f"**Verdicts: {slash(r['verdict'] for r in unload_seeds(ctx))}**"


UNLOAD_ROW_FILLS = ("unload row: learned", "unload row: script", "unload row: U1 and U2",
                    "unload row: U3", "unload row: verdicts")


def _unload_row_source(ctx, text, pos):
    missing = [n for n in UNLOAD_ROW_FILLS if n not in ctx.applied]
    if missing:
        raise Unavailable(f"the row is not all filled ({', '.join(missing)})")
    try:
        rel = ctx.unload_path.resolve().relative_to(ctx.root.resolve())
    except ValueError as exc:
        raise Unavailable("the unload report is not in the repository: name its committed "
                          "path in the row's source comment by hand") from exc
    return (f"<!-- Source of the unload row: {rel.as_posix()} (run once at "
            f"{ctx.unload['seeds'][SEEDS[0]]['git']}, the unload lock). -->")


def _archive_size(ctx, text, pos):
    if ctx.archive is None:
        raise Unavailable("needs the archive (--archive, or --archive-sha256 and "
                          "--archive-bytes)")
    return f"({ctx.archive['bytes'] / 1e6:.1f} MB)"     # as scripts/package_models.py prints it


def _card_runs(ctx, text, pos):
    if ctx.archive is None:
        raise Unavailable("needs the archive (--archive, or --archive-sha256 and "
                          "--archive-bytes with --archive-list)")
    if ctx.archive["members"] is None:
        raise Unavailable("needs --archive or --archive-list to confirm the run directories "
                          "are in the archive")
    head = [ln for ln in text[:pos].splitlines() if ln.startswith("## ")][-1]
    m = re.search(r"\(`(\w+)_seed\{0,1,2\}`\)", head)
    if not m:
        raise Unavailable(f"no run name in the card's heading {head!r}")
    names = [f"{m.group(1)}_seed{s}" for s in range(3)]
    absent = [n for n in names
              if not any(x.rstrip("/") == f"runs/{n}" or x.startswith(f"runs/{n}/")
                         for x in ctx.archive["members"])]
    if absent:
        raise Unavailable(f"not in the archive: {', '.join(absent)}")
    return (f"Its run directories, `{m.group(1)}_seed{{0,1,2}}`, are in the v4.2 model archive "
            f"`{ARCHIVE_NAME}` (sha256 `{ctx.archive['sha256']}`; "
            "`scripts/package_models.py --tag v4.2`).")


CARD_TODO = ("TODO(release): its run directories in the v4.2 model archive "
             "(`scripts/package_models.py --tag v4.2`).")


def _card(prefix: str):
    def fn(ctx, text, pos):
        return prefix + _card_runs(ctx, text, pos)
    return fn


FILLS = [
    Fill("cell row", "README.md",
         "| TODO(v4.2 cell) | TODO(v4.2 cell) | C1 higher throughput, C2 no more modules "
         "untested, each seed: TODO(v4.2 cell) |", _cell_row, "cell report C1, C2"),
    Fill("roadmap: cell", "README.md", "Cell: TODO(v4.2 cell) (", _roadmap_cell,
         "cell report C1, C2"),
    Fill("results: cell verdicts", "docs/results.md",
         "| The cell (C1-C5) | not run | TODO(v4.2 cell) |", _results_cell, "cell report C1, C2",
         follow_up="docs/results.md: the cell row's status cell still says 'not run' (and the "
         "table's 'Status on 2026-12-11' header); not a placeholder, update it by hand"),
    Fill("headline L: C1 and C2", "README.md",
         "TODO(v4.2 cell): C1 per seed (judged modules per hour, learned against scripted) and "
         "C2 (modules not tested).", _headline_c1c2, "cell report C1, C2", outcome="L"),
    Fill("headline S: C1 and C2", "README.md", "TODO(v4.2 cell): C1 per seed and C2.",
         _headline_c1c2, "cell report C1, C2", outcome="S"),
    Fill("results: unload verdicts", "docs/results.md",
         "| Unload from the nest | round 2 locked nothing; round 3 is the last | "
         "TODO(unload r3) |", _results_unload, "unload report verdicts",
         follow_up="docs/results.md: the unload row's status cell still says 'round 2 locked "
         "nothing; round 3 is the last' (its lock date and commit go there); update it by hand"),
    Fill("unload row: learned", "README.md",
         "TODO(unload r3): **a / b / c** of 300 out and held (Wilson %); **x / y / z s faster** "
         "(paired median; policy times against the script's)", _unload_learned,
         "unload report U1, U2", outcome="L"),
    Fill("unload row: script", "README.md", "TODO(unload r3): script / 300", _unload_script,
         "unload report script_success", outcome="L"),
    Fill("unload row: U1 and U2", "README.md",
         "U2 faster (at least 0.5 s): TODO(unload r3).", _unload_u12, "unload report U1, U2",
         outcome="L"),
    Fill("unload row: U3", "README.md",
         "U3 gentler (nest-force p90 at least 20 % lower): TODO(unload r3) (p90 nest force per "
         "seed against the script's).", _unload_u3, "unload report U3", outcome="L"),
    Fill("unload row: verdicts", "README.md", "**Verdicts: TODO(unload r3)**",
         _unload_verdicts, "unload report verdicts", outcome="L"),
    Fill("unload row: source", "README.md",
         "<!-- TODO(unload r3): every TODO in the unload row comes from the unload one-shot "
         "report (scripts/unload_v42_report.py --out <json>), run once at the unload lock "
         "commit on v42-unload-r2. -->", _unload_row_source, "the unload report's path",
         outcome="L"),
    Fill("archive size", "README.md", "(TODO(release): its size)", _archive_size,
         "archive bytes"),
    Fill("place card: archive", "docs/model_cards.md", "section 4.1). " + CARD_TODO,
         _card("section 4.1). "), "archive sha256 and members"),
    Fill("pick card: archive", "docs/model_cards.md", "section 4.2). " + CARD_TODO,
         _card("section 4.2). "), "archive sha256 and members"),
]


# --------------------------------------------------------------------------- the drafts
def draft_spans(text: str) -> list[tuple[int, int]]:
    """Each two-way draft comment (`<!-- TODO(...): TWO DRAFTS ... -->`) as (start, end)."""
    out, i = [], 0
    while (s := text.find("<!--", i)) != -1:
        e = text.find("-->", s)
        if e == -1:
            break
        e += 3
        if "TWO DRAFTS" in text[s:text.find("\n", s)]:
            out.append((s, e))
        i = e
    return out


def comment_spans(text: str) -> list[tuple[int, int]]:
    out, i = [], 0
    while (s := text.find("<!--", i)) != -1:
        e = text.find("-->", s)
        e = len(text) if e == -1 else e + 3
        out.append((s, e))
        i = e
    return out


def _inside(pos: int, spans) -> bool:
    return any(s <= pos < e for s, e in spans)


def _block(text: str, head: str) -> tuple[int, int, str] | None:
    s = text.find(head)
    if s == -1:
        return None
    e = text.index("-->", s) + 3
    return s, e, text[s:e]


def _one(pattern: str, block: str, what: str) -> re.Match:
    m = re.search(pattern, block, re.M)
    if not m:
        raise Refused(f"the README's {what} draft is not as expected; resolve it by hand")
    return m


def _replace_once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise Refused(f"{what}: expected one {old[:70]!r}, found {text.count(old)}")
    return text.replace(old, new)


def docs_outcome(readme: str) -> str | None:
    """The outcome README.md is already resolved to (its table's unload row, as resolve_drafts
    or a hand resolution leaves it), or None while its drafts are still there."""
    if draft_spans(readme):
        return None
    if re.search(r"^\| \*\*Unload\*\* from the tight nest \| \*\*Not learned:\*\*", readme, re.M):
        return "S"
    if re.search(r"^\| \*\*Unload\*\* from the tight nest, 300 per seed \(`unload_final_v1`\) "
                 r"\| (?!TODO\(unload r3\): one of)", readme, re.M):
        return "L"
    return None


def resolve_drafts(text: str, outcome: str) -> tuple[str, list[str]]:
    """README.md's two-way drafts resolved to `outcome` as v42-readme-preview-L/-S did."""
    log, X = [], outcome

    # 1. The status headline: the kept draft replaces the interim headline below the comment.
    b = _block(text, "<!-- TODO(unload r3) TODO(v4.2 cell): TWO DRAFTS of the v4.2 status "
                     "headline.")
    if b:
        s, e, blk = b
        keep = _one(rf"^VARIANT {X} \([^)]*\):\n(> \*\*Status:\*\* .*)$", blk, "headline")[1]
        rest = text[e:]
        interim = "\n> **Status:** v4.2: TODO(v4.2 cell) TODO(unload r3): the headline"
        if not rest.startswith(interim):
            raise Refused("the interim headline does not follow its drafts")
        line_end = rest.index("\n", 1)
        text = text[:s] + keep + rest[line_end:]
        text = text.replace("<!-- Source of the unload sentence: ",
                            "<!-- Source of the unload's round-2 seed-1 numbers: ")
        log.append(f"status headline: VARIANT {X} in place of the interim headline")
    else:
        log.append("status headline: no drafts (already resolved)")

    # 2. The table's unload row.
    b = _block(text, "<!-- TODO(unload r3): TWO DRAFTS of the table's unload row.")
    if b:
        s, e, blk = b
        row = _one(rf"^VARIANT {X} \([^)]*\):\n(\|.*\|)$", blk, "unload row")[1]
        if X == "L":
            note = ("<!-- TODO(unload r3): every TODO in the unload row comes from the unload "
                    "one-shot report (scripts/unload_v42_report.py --out <json>), run once at "
                    "the unload lock commit on v42-unload-r2. -->")
        else:
            src = _one(r"^Sources for VARIANT S's filled numbers: (.*?) -->$", blk, "row source")
            note = f"<!-- Sources of the unload row: {src[1]} -->"
        text = text[:s] + note + text[e:]
        old = re.search(r"^\| \*\*Unload\*\* from the tight nest, 300 per seed "
                        r"\(`unload_final_v1`\) \| TODO\(unload r3\): one of the two rows "
                        r"drafted below the table .*$", text, re.M)
        if not old:
            raise Refused("the table's unload row placeholder is not as expected")
        text = text[:old.start()] + row + text[old.end():]
        log.append(f"table: the unload row of VARIANT {X}")
    else:
        log.append("table: no unload-row drafts (already resolved)")

    # 3. The unload's sentence: its own paragraph before the C3-C5 placeholder.
    b = _block(text, "<!-- TODO(unload r3): TWO DRAFTS of the unload's sentence.")
    if b:
        s, e, blk = b
        sent = _one(rf"^VARIANT {X}: (.*?)(?: -->)?$", blk, "unload sentence")[1]
        if X == "S":
            sent = sent.replace("as the paragraph above says",
                                "as the place-gap paragraph above says")
        text = text[:s] + text[e + 2 if text[e:e + 2] == "\n\n" else e:]
        text = _replace_once(text, "TODO(unload r3): the unload's sentence, one of the two "
                             "drafts above. ", sent + "\n\n", "the unload's sentence")
        log.append(f"results: the unload's sentence of VARIANT {X}")
    else:
        log.append("results: no unload-sentence drafts (already resolved)")

    # 4. What I learned: the two comments keep only the matching outcome's note.
    m = re.search(r"<!-- TODO\(unload r3\): the unload's lesson\. Under VARIANT L, (.*?)\. "
                  r"Under VARIANT S, (.*?) -->", text)
    if m:
        new = (f"<!-- TODO(unload r3): the unload's lesson: {m[1]}. -->" if X == "L" else
               f"<!-- TODO(unload r3): the unload's lesson. {m[2][:1].upper()}{m[2][1:]} -->")
        text = text[:m.start()] + new + text[m.end():]
        if X == "S":
            text = re.sub(r" If the unload locks, candidate 1 should name it too \([^)]*\)\.",
                          "", text, count=1)
        log.append(f"lessons: the unload's note for VARIANT {X}")

    # 5. Limitations: the v4.2 sentence appended to "The cells are mostly scripted".
    b = _block(text, "<!-- TODO(unload r3): TWO DRAFTS of the v4.2 sentence to append to the "
                     "bullet")
    if b:
        s, e, blk = b
        src = _one(r"Sources: (.*)$", blk.splitlines()[0], "bullet sources")[1]
        if X == "L":
            m = _one(r"^VARIANT L \(retitle the bullet (\*\*.*?\*\*), since [^)]*\): (.*)$",
                     blk, "bullet")
            title, sent = m[1], m[2]
        else:
            title, sent = None, _one(r"^VARIANT S: (.*?) -->$", blk, "bullet")[1]
        text = text[:s] + f"<!-- Sources of the bullet's v4.2 sentence: {src} -->" + text[e:]
        bm = re.search(r"^- \*\*The cells are mostly scripted\.\*\* .*$", text, re.M)
        if not bm:
            raise Refused("the bullet 'The cells are mostly scripted' is not as expected")
        bullet = bm[0] + " " + sent
        if title:
            bullet = bullet.replace("**The cells are mostly scripted.**", title, 1)
        text = text[:bm.start()] + bullet + text[bm.end():]
        text = text.replace('**v4.2** (TODO(v4.2 cell) TODO(unload r3): complete; the '
                            'whole-project bullet "The cells are mostly scripted" also needs '
                            "v4.2's learned motions)",
                            "**v4.2** (TODO(v4.2 cell), TODO(unload r3): complete)")
        log.append(f"limitations: the v4.2 sentence of VARIANT {X}")

    # 6. Limitations: the unload's bullet.
    b = _block(text, "<!-- TODO(unload r3): TWO DRAFTS of the unload's limitation bullet.")
    if b:
        s, e, blk = b
        bullet = _one(rf"^VARIANT {X}: (- .*?)$", blk, "unload bullet")[1]
        if X == "L":
            src = _one(r"^Sources: (.*?) -->$", blk, "unload bullet sources")[1]
            text = (text[:s] + f"<!-- Sources of the unload's limitation bullet: {src} -->"
                    + text[e:])
        else:
            text = text[:s] + text[e + 1 if text[e:e + 1] == "\n" else e:]
        text = _replace_once(text, "- TODO(unload r3): the unload, learned and locked or "
                             "scripted for v4.2; one of the two drafts below.", bullet,
                             "the unload's limitation bullet")
        log.append(f"limitations: the unload's bullet of VARIANT {X}")

    # 7. The roadmap row's unload clause.
    b = _block(text, "<!-- TODO(unload r3): TWO DRAFTS of the v4.2 row's unload clause.")
    if b:
        s, e, blk = b
        src = _one(r"Sources: (.*)$", blk.splitlines()[0], "roadmap sources")[1]
        clause = _one(rf"^VARIANT {X}: (Unload: .*?)(?: -->)?$", blk, "roadmap clause")[1]
        text = text[:s] + f"<!-- Source of the v4.2 row's unload clause: {src} -->" + text[e:]
        text = _replace_once(text, "Unload: TODO(unload r3), one of the two drafts below the "
                             "table.", clause, "the roadmap's unload clause")
        log.append(f"roadmap: the unload clause of VARIANT {X}")

    # 8. The previews' tense edits: round 3 is over either way.
    for old, new in (("The unload's round 3 must clear the same replay",
                      "The unload's round 3 had to clear the same replay"),
                     ("Round 3 decays the rate to zero over twice the steps",
                      "Round 3 decayed the rate to zero over twice the steps")):
        if old in text:
            text = text.replace(old, new, 1)
            log.append(f"wording: {new[:45]}...")
    if X == "L":
        text, k = re.subn(r"Both locked skills are faster than their scripts, and neither is "
                          r"gentler\. The place and the pick (each )?trade",
                          r"The locked place and pick are both faster than their scripts, and "
                          r"neither is gentler. They \1trade", text, count=1)
        if k:
            log.append("wording: the place and the pick named (three skills locked)")
    return text, log


# --------------------------------------------------------------------------- the listing
def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def needs_of(text: str, m: re.Match) -> str:
    e = text.find("\n", m.end())
    after = text[m.end():len(text) if e == -1 else e]
    while (nxt := TODO_RE.match(after.lstrip(": "))):       # "TODO(a) TODO(b): what"
        after = after.lstrip(": ")[nxt.end():]
    after = after.lstrip(": ")
    cut = len(after)
    for d in (" TODO(", "|", "-->"):
        i = after.find(d)
        if i != -1:
            cut = min(cut, i)
    need = after[:cut].strip().rstrip(".")
    if not need or need[0] in ")., " or not re.search(r"\w", need):
        line_start = text.rfind("\n", 0, m.start()) + 1
        before = text[line_start:m.start()].rstrip(" (")
        if before.startswith("|"):
            label = before.strip("|").split("|")[0].strip()
            cell = before[before.rfind("|") + 1:].strip()
            need = f"row {label[:50]!r}, " + (f"after {cell[-70:]!r}" if cell else "a whole cell")
        else:
            need = "the clause: " + before[-90:].lstrip()
    return need[:150] + ("..." if len(need) > 150 else "")


MANUAL = [
    (r"figure|v4_2_cell_c1|_r3_learning|_r3_dev", "a figure to render with "
     "scripts/plot_v42_writeup.py, then its link and caption"),
    (r"CANDIDATES|lesson", "prose: the What-I-learned choice"),
    (r"C3|C4|C5", "prose: what the report's C3-C5 numbers say (a judgment)"),
    (r"replay|place-gap", "not in the inputs: round 3's place-gap replay under model C"),
    (r"card|rounds 1-3's runs", "prose: the unload's model card or run list"),
    (r"how round 3 (ended|failed)|round 3's miss|Round 3: |its numbers|round 3: ",
     "not in the inputs: round 3's development record (outcome S)"),
    (r"headline", "prose: the headline (resolve the drafts with --outcome)"),
    (r"confirm it also holds", "a check of the archive against v4.1's (the packaging "
     "rehearsal, docs/v4_2_packaging_rehearsal.md)"),
    (r"verdicts per seed|U3 from its one-shot|nest-force p90 against|one-shot in one",
     "prose built on the one-shot report's numbers"),
    (r"round 3's count", "not in the inputs: round 3's refused-grip count"),
    (r"outcome|complete", "prose: the section's status line"),
]


def manual_reason(tag: str, need: str) -> str:
    for pat, why in MANUAL:
        if re.search(pat, need):
            return why
    return {"v4.2 cell": "prose, or a value not in the cell report",
            "unload r3": "prose, or a value not in the unload one-shot report",
            "release": "not in the inputs"}.get(tag, "the release-draft banner: delete at the tag")


def replaced_by_outcome(text: str, pos: int) -> bool:
    """A placeholder that --outcome replaces with the kept draft (the interim headline, the
    table's unload row, the unload's sentence, its limitation bullet, the roadmap clause)."""
    line = text[text.rfind("\n", 0, pos) + 1:text.find("\n", pos)]
    return bool(re.search(r"one of the two rows drafted below the table|"
                          r"TODO\(unload r3\) TODO\(v4\.2 cell\): the headline", line)
                or re.search(r"^TODO\(unload r3\)(: the unload's sentence, one of|: the unload, "
                             r"learned and locked or scripted|, one of the two drafts)",
                             text[pos:pos + 120]))


def inventory(texts: dict[str, str]) -> list[dict]:
    out = []
    for f, text in texts.items():
        drafts, comments = draft_spans(text), comment_spans(text)
        fill_spans = []
        for fl in FILLS:
            if fl.file == f:
                for mm in re.finditer(re.escape(fl.old), text):
                    fill_spans.append((mm.start(), mm.end(), fl))
        for m in TODO_RE.finditer(text):
            tag, pos = m[1], m.start()
            kind = ("banner" if tag == "..." else "draft" if _inside(pos, drafts)
                    else "comment" if _inside(pos, comments) else "text")
            fl = next((x for s, e, x in fill_spans if s <= pos < e), None)
            head = any(s <= pos < text.find("\n", s) for s, _ in drafts)
            if head:
                status = "removed with its drafts by --outcome"
            elif fl:
                status = (f"auto from {fl.inputs}" + (f", after --outcome {fl.outcome}"
                                                      if fl.outcome else ""))
            elif kind == "draft":
                status = "in a VARIANT draft: manual once --outcome keeps it (" + \
                    manual_reason(tag, needs_of(text, m)) + ")"
            elif replaced_by_outcome(text, pos):
                status = "replaced by the kept draft (--outcome)"
            else:
                status = "manual: " + manual_reason(tag, needs_of(text, m))
            out.append({"file": f, "line": line_of(text, pos), "tag": tag, "kind": kind,
                        "needs": needs_of(text, m), "status": status})
    return out


# --------------------------------------------------------------------------- the run
def run(ctx: Ctx, texts: dict[str, str]) -> tuple[dict[str, str], list[dict], list[str]]:
    new = dict(texts)
    log: list[str] = []
    if ctx.outcome:
        new["README.md"], rl = resolve_drafts(new["README.md"], ctx.outcome)
        log += [f"README.md: {x}" for x in rl]
    actions = []
    for fl in FILLS:
        if fl.outcome and fl.outcome != ctx.outcome:
            continue
        text = new[fl.file]
        n = text.count(fl.old)
        if n == 0:
            actions.append({"fill": fl.name, "file": fl.file, "status": "absent",
                            "why": "not in the file (already filled, or its draft not kept)"})
            continue
        if n > 1:
            actions.append({"fill": fl.name, "file": fl.file, "status": "skipped",
                            "why": f"{n} matches; fill by hand"})
            continue
        pos = text.index(fl.old)
        if _inside(pos, draft_spans(text)):
            actions.append({"fill": fl.name, "file": fl.file, "status": "skipped",
                            "why": "inside a VARIANT draft (give --outcome)"})
            continue
        try:
            rep = fl.new(ctx, text, pos)
        except Unavailable as exc:
            actions.append({"fill": fl.name, "file": fl.file, "line": line_of(text, pos),
                            "status": "manual", "why": str(exc)})
            continue
        new[fl.file] = text[:pos] + rep + text[pos + len(fl.old):]
        ctx.applied.add(fl.name)
        actions.append({"fill": fl.name, "file": fl.file, "line": line_of(text, pos),
                        "status": "filled", "old": fl.old, "new": rep,
                        "follow_up": fl.follow_up})
    return new, actions, log


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cell-report", type=Path)
    p.add_argument("--unload-report", type=Path)
    p.add_argument("--archive", type=Path, help="the model archive itself")
    p.add_argument("--archive-sha256")
    p.add_argument("--archive-bytes", type=int)
    p.add_argument("--archive-list", type=Path, help="`tar -tzf` of the archive")
    p.add_argument("--outcome", choices=("L", "S"),
                   help="resolve README's two-way drafts: L the unload locked, S scripted "
                   "(read from README.md once it is resolved)")
    p.add_argument("--apply", action="store_true", help="write the changes")
    p.add_argument("--json", type=Path, help="write the listing and actions as JSON")
    a = p.parse_args(argv)

    ctx = Ctx(root=a.root, outcome=a.outcome)
    try:
        texts = {f: (a.root / f).read_text(encoding="utf-8") for f in FILES}
        docs = docs_outcome(texts["README.md"])
        if a.outcome and docs and a.outcome != docs:
            raise Refused(f"--outcome {a.outcome}, but README.md is already resolved to outcome "
                          f"{docs}")
        ctx.outcome = a.outcome or docs
        if a.cell_report:
            ctx.cell = read_report(a.cell_report, "cell")
            if probs := check_cell_report(ctx.cell, ctx.outcome):
                raise Refused(f"the cell report {a.cell_report}:\n  - " + "\n  - ".join(probs))
        if a.unload_report:
            if ctx.outcome == "S":
                raise Refused("an unload one-shot report with outcome S (--outcome S, or README.md "
                              "resolved to S): under S no one-shot was run")
            ctx.unload = read_report(a.unload_report, "unload")
            ctx.unload_path = a.unload_report
            if probs := check_unload_report(ctx.unload):
                raise Refused(f"the unload report {a.unload_report}:\n  - "
                              + "\n  - ".join(probs))
        ctx.archive = load_archive(a)
        inv = inventory(texts)
        new, actions, log = run(ctx, texts)
        if docs and not a.outcome:
            log.insert(0, f"README.md: already resolved to outcome {docs} (--outcome {docs} "
                          "implied)")
    except Refused as exc:
        print(f"REFUSED, nothing written: {exc}", file=sys.stderr)
        return 2

    remaining = []
    for f, text in new.items():
        drafts = draft_spans(text)
        why = {(x["file"], x.get("line")): x["why"] for x in actions if x["status"] == "manual"}
        for m in TODO_RE.finditer(text):
            ln = line_of(text, m.start())
            need = needs_of(text, m)
            reason = ("in a VARIANT draft (untouched without --outcome)"
                      if _inside(m.start(), drafts) else
                      "replaced by the kept draft (give --outcome)"
                      if replaced_by_outcome(text, m.start()) else
                      why.get((f, ln)) or manual_reason(m[1], need))
            remaining.append({"file": f, "line": ln, "tag": m[1], "needs": need,
                              "why": reason})

    counts: dict[str, int] = {}
    for x in inv:
        counts[x["tag"]] = counts.get(x["tag"], 0) + 1
    print(f"Placeholders in {', '.join(FILES)} under {a.root}: {len(inv)} "
          f"({'; '.join(f'TODO({k}) {v}' for k, v in sorted(counts.items()))})")
    for x in inv:
        print(f"  {x['file']}:{x['line']} [{x['tag']}] ({x['kind']}) needs: {x['needs']}\n"
              f"      -> {x['status']}")
    print()
    for line in log:
        print(f"draft  {line}")
    for x in actions:
        if x["status"] == "filled":
            print(f"FILL   {x['file']}:{x['line']} {x['fill']}:\n       - {x['old']}\n"
                  f"       + {x['new']}")
            if x["follow_up"]:
                print(f"       FOLLOW-UP: {x['follow_up']}")
        elif x["status"] in ("manual", "skipped"):
            print(f"LEAVE  {x['file']}:{x.get('line', '?')} {x['fill']}: {x['why']}")
    changed = [f for f in FILES if new[f] != texts[f]]
    print(f"\n{len(remaining)} placeholders would remain after this run" if not a.apply else
          f"\n{len(remaining)} placeholders remain")
    for x in remaining:
        print(f"  {x['file']}:{x['line']} [{x['tag']}] {x['needs'][:90]}\n      ({x['why']})")
    if a.apply:
        for f in changed:
            (a.root / f).write_text(new[f], encoding="utf-8")
        print(f"\nwritten: {', '.join(changed) or 'nothing (no change)'}")
    else:
        print(f"\nnot written (no --apply); would change: {', '.join(changed) or 'nothing'}")
    if a.json:
        a.json.write_text(json.dumps({"inventory": inv, "counts": counts, "drafts": log,
                                      "actions": actions, "remaining": remaining,
                                      "changed": changed, "applied": bool(a.apply)},
                                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
