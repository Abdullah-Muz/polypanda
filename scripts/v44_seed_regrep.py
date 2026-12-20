"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 11 is the rule): the
seed regrep at the drawing commit. Section 11, before approval: "[ ] Every seed regrepped as
unused at the drawing commit." Section 6 records how it was done before: "Grepped unused outside
v4.4's own files on all 74 local branches (2026-12-18; 782150-782999 appears only as `v44_seeds`'
bounds); revision 2's 780200-780729 regrepped on all 78 local branches (2026-12-18): only in v4.4's
own files (`v44_seeds`, the unload v2 template, `unload_present.py` and its test); rechecked when
drawn."

This helper does that grep and lists what it finds. It **decides nothing**: whether a hit is a use
is the user's reading, and ticking section 11's box is the user's. Its output carries
`"verdict": None` and "reported, not gating". It reads git objects only (no checkout, no
physics, no seed spent) and writes one JSON file, once.

**What is grepped.** Every blob of every local branch's tip (`refs/heads`), and the drawing
commit's tree (`--drawing`, named in the output), each blob read once (`git cat-file --batch`;
binary blobs, with a NUL in the first 8000 bytes as git's own test, skipped and counted).
**The seeds**: every v4.4 range `polypanda.evaluation.v44_seeds.RESERVED` names (its "v4.4 ..."
entries, the unassigned gaps included: they stay reserved) and section 6's set seeds
20261290-20261299 (the reserve included). With `--include-shifts`, also the v4.4 final shifts
4001-4006. **Not grepped:** the v4.4 development shifts 200-219 (as literals they match too much
to read; a tooling limit, stated in the output), and the training streams section 6 reuses
(PPO seeds 0-2, `eval_seed` 100000: "reused as v4.2 did, not reserved").
**A hit** is a literal integer token in a text blob (digits, or Python's `780_000` grouping; not
inside a longer number, a word or a decimal fraction) that lies in one of those ranges. A seed a
tool computes (`seed0 + i`) is found only by its literal base: a range is grepped by the numbers
written, as section 6's own greps were.
**Own files** (section 6: "only in v4.4's own files"): a hit's path is classified by `OWN` (and
any `--own-pattern`), a tooling list of v4.4's file names (`v44_`, `place_v2`, `unload_v2`, the
v4.4 sets' files, `unload_present`, ...); every hit elsewhere is listed whole (branch, path, line,
number, text) for the user to read. The list is a parameter, not a rule.

**§17 A7 (draft, pending approval).** The output states the tool's limits (`limits`: what is
searched, computed seeds found only by their literal base, "own files" a path-pattern list,
recorded with any pattern added, what is not grepped) and prints them. Every hit listed elsewhere
carries an `id` (its path, blob, line and number) and `"reading": null`: the tool decides
nothing and has **no default reading**. The user's reading of each hit is recorded with
`--record <the listing> --readings <the user's file>` (below), with the drawing commit, before
the set it concerns is drawn: each hit "use" or "not a use", by its id or for every hit at a
path; a hit left unread stays `null` (unread, counted and stated). **A hit read as a use stops
that set's drawing until the user decides**: the record is still written, and the tool exits 3
with a STOP message naming the hits and their ranges. Which shift seeds are grepped: §17 B1
(pending the user's approval), (i): the runbook's command (docs/v4_4_RUN_ORDER.md, step 4)
passes `--include-shifts`; the flag stays off by default here (B1 names the command, not the
tool's default), and 200-219 are never grepped (checked against the earlier releases' ranges).

The readings file (JSON, the user's):
  {"drawing_commit": "<the listing's>", "read_by": "<who>",
   "hits": {"<hit id>": {"reading": "use" | "not a use", "note": "..."}},
   "paths": {"<path>": {"reading": "not a use", "note": "every hit at this path"}}}

  python scripts/v44_seed_regrep.py --drawing <the drawing commit> --out <regrep.json> \\
      [--repo ~/projects/polypanda] [--include-shifts] [--own-pattern REGEX ...]
  python scripts/v44_seed_regrep.py --record <regrep.json> --readings <readings.json> \\
      --out <regrep_read.json>
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import v44_seeds as vss  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402

REPORTED = "reported, not gating"
RULE = "docs/v4_4_preregistration.md section 11 (every seed regrepped as unused at the drawing " \
       "commit); section 6 (how it was grepped before)"
SET_SEEDS = (min(s.seed for s in vs.SETS.values()), vs.RESERVE_SEED)   # 20261290-20261299
SHIFTS_FINAL = (4001, 4006)
NOT_GREPPED = {"200-219": "the v4.4 development shifts: as literals they match too much to read "
                          "(a tooling limit)",
               "0-2, 100000": "the training streams section 6 reuses (PPO seeds, eval_seed): "
                              "'reused as v4.2 did, not reserved'"}
OWN = (r"(^|/)v44_", r"(^|/)test_v44_", r"v4_4", r"place_v2", r"unload_v2",
       r"(^|/)unload_g\.py$", r"(^|/)test_unload_g\.py$", r"measure_unload_g",
       r"present_tolerance", r"replay_bias_check", r"draw_v44_sets", r"(^|/)unload_present\.py$",
       r"(^|/)test_unload_present", r"probe_unload_present", r"v4_x_learned_unload_proposal",
       r"results/v4/v44/",
       # the final check's M6 (v44-code5): the bias check's runner, and the hand-off builder
       # whose v4.4 streams v44_sets registers
       r"(^|/)run_v44_bias_check\.py$", r"(^|/)make_cell_place_handoffs\.py$",
       r"eval_sets/(REHEARSAL_)?(unload_(dev|final|stretch)_v2|place_(dev|final|stretch)_v2|"
       r"place_offcentre_(dev|final)_v1|chain_final_v1)\.json$")
TOKEN = re.compile(rb"(?<![0-9A-Za-z.])(\d{1,3}(?:_\d{3})+|\d+)(?![0-9A-Za-z]|\.\d)")
KEY = re.compile(rb"""["']?([A-Za-z_][\w-]*)["']?\s*(?::|=|\s)\s*[\[(]?\s*$""")
BINARY_PROBE = 8000
TEXT_MAX = 200
S17_A7 = "§17 A7 (draft, pending approval)"
READINGS = ("use", "not a use")            # the user's; no default (an unread hit stays None)
STOP_EXIT = 3


def limits(own_added=()) -> list[str]:
    """§17 A7 (draft, pending approval): the tool's limits, stated in its output."""
    return [
        "searched: every blob of every local branch's tip (refs/heads) and of the drawing "
        "commit's tree; not remote branches, tags, stashes, older commits than the tips, "
        "uncommitted or untracked files, other clones, nor binary blobs (counted)",
        "a seed a tool computes (seed0 + i) is found only by its literal base, as section 6's "
        "greps found it",
        "a hit is a literal integer token in a grepped range: a number written another way "
        "(hex, an expression, split across tokens) is not found",
        "'own files' is a list of path patterns (own_patterns, a tooling list): a hit in an own "
        "file is counted, not listed" + ("; patterns added for this run: " + ", ".join(own_added)
                                         if own_added else "; no pattern added for this run"),
        "not grepped: " + "; ".join(f"{k} ({v})" for k, v in NOT_GREPPED.items()),
        "the tool decides nothing: whether a hit is a use is the user's reading (no default)",
    ]


def hit_id(path: str, obj: str, line: int, n: int) -> str:
    """A hit's id: the same text at the same path on several branches is one id."""
    return hashlib.sha1(f"{path}\0{obj}\0{line}\0{n}".encode()).hexdigest()[:12]


def ranges(include_shifts: bool = False) -> list[tuple[int, int, str]]:
    """The (first, last, what) ranges grepped, inclusive (module docstring)."""
    out = [(lo, hi, what) for lo, hi, what in vss.RESERVED
           if what.startswith("v4.4") and lo >= 10_000]
    out.append((*SET_SEEDS, "v4.4 evaluation-set seeds (section 6; 20261299 the reserve)"))
    if include_shifts:
        out.append((*SHIFTS_FINAL, "v4.4 final shifts"))
    return sorted(out)


def range_of(n: int, rs) -> tuple[int, int, str] | None:
    for r in rs:
        if r[0] <= n <= r[1]:
            return r
    return None


def key_before(blob: bytes, start: int) -> str | None:
    """The name a number is written under, when its line says one (`"timesteps": 781020`,
    `size = 782150`, `--seed0 780600`): a hint for reading a hit, never a filter."""
    m = KEY.search(blob[max(0, start - 60):start])
    return m.group(1).decode("utf-8", "replace") if m else None


def hits_in(blob: bytes, rs) -> list[tuple[int, int, str, str | None]]:
    """(line number, the number, the line's text, the name it is written under or None) of every
    token of `blob` in a range of `rs`."""
    lo, hi = min(r[0] for r in rs), max(r[1] for r in rs)
    found = []
    nl = None
    for m in TOKEN.finditer(blob):
        tok = m.group(1)
        if len(tok) > 12:
            continue
        n = int(tok.replace(b"_", b""))
        if not lo <= n <= hi or range_of(n, rs) is None:
            continue
        if nl is None:
            nl = [x.start() for x in re.finditer(b"\n", blob)]
        k = bisect.bisect_left(nl, m.start())
        start = nl[k - 1] + 1 if k else 0
        end = nl[k] if k < len(nl) else len(blob)
        text = blob[start:end].decode("utf-8", "replace").strip()
        found.append((k + 1, n, text[:TEXT_MAX], key_before(blob, m.start())))
    return found


def is_own(path: str, patterns) -> bool:
    return any(re.search(p, path) for p in patterns)


def git(repo: Path, *args, input_=None) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, input=input_)
    if r.returncode != 0:
        raise ValueError(f"git {' '.join(args)}: {r.stderr.decode().strip()}")
    return r.stdout


def refs(repo: Path, drawing: str) -> list[tuple[str, str]]:
    """(name, commit) of every local branch tip, then the drawing commit (if not one of them)."""
    out = []
    for ln in git(repo, "for-each-ref", "--format=%(refname:short) %(objectname)",
                  "refs/heads").decode().splitlines():
        name, sha = ln.rsplit(" ", 1)
        out.append((name, sha))
    d = git(repo, "rev-parse", "--verify", f"{drawing}^{{commit}}").decode().strip()
    if d not in {s for _, s in out}:
        out.append((f"(the drawing commit {d[:12]})", d))
    return out


def tree_blobs(repo: Path, commit: str) -> list[tuple[str, str]]:
    """(blob, path) of every file in `commit`'s tree (submodules and links' targets skipped)."""
    out = []
    for ent in git(repo, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if not ent:
            continue
        meta, path = ent.split(b"\t", 1)
        mode, kind, obj = meta.decode().split()
        if kind == "blob" and mode != "120000":
            out.append((obj, path.decode("utf-8", "replace")))
    return out


def read_blobs(repo: Path, objs: list[str]):
    """(obj, bytes) of each blob, one `git cat-file --batch` stream."""
    p = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE)
    try:
        for obj in objs:
            p.stdin.write(obj.encode() + b"\n")
            p.stdin.flush()
            head = p.stdout.readline().split()
            if len(head) < 3 or head[1] == b"missing":
                yield obj, None
                continue
            data = p.stdout.read(int(head[2]))
            p.stdout.read(1)
            yield obj, data
    finally:
        p.stdin.close()
        p.wait()


def regrep(repo: Path, drawing: str, include_shifts: bool = False, own=OWN, log=print) -> dict:
    """The grep (module docstring): every hit, by range, own files apart; no verdict."""
    t0 = time.time()
    rs = ranges(include_shifts)
    tips = refs(repo, drawing)
    where: dict = {}                          # blob -> [(ref, path)]
    for name, sha in tips:
        for obj, path in tree_blobs(repo, sha):
            where.setdefault(obj, []).append((name, path))
    found: dict = {}
    binary = 0
    for obj, data in read_blobs(repo, sorted(where)):
        if data is None:
            continue
        if b"\0" in data[:BINARY_PROBE]:
            binary += 1
            continue
        h = hits_in(data, rs)
        if h:
            found[obj] = h
    by_range = {f"{lo}-{hi}": {"what": what, "own_files": {}, "elsewhere": []}
                for lo, hi, what in rs}
    for obj, hs in found.items():
        for ref, path in where[obj]:
            mine = is_own(path, own)
            for line, n, text, key in hs:
                lo, hi, _ = range_of(n, rs)
                r = by_range[f"{lo}-{hi}"]
                if mine:
                    r["own_files"][path] = r["own_files"].get(path, 0) + 1
                else:
                    r["elsewhere"].append({"id": hit_id(path, obj, line, n), "branch": ref,
                                           "path": path, "line": line, "number": n,
                                           "written_under": key, "text": text,
                                           "reading": None})
    for r in by_range.values():
        r["own_files"] = dict(sorted(r["own_files"].items()))
        r["elsewhere"].sort(key=lambda h: (h["path"], h["branch"], h["line"]))
        r["n_elsewhere"] = len(r["elsewhere"])
        r["n_elsewhere_paths"] = len({h["path"] for h in r["elsewhere"]})
        by_path: dict = {}
        for h in r["elsewhere"]:
            p = by_path.setdefault(h["path"], {"hits": 0, "branches": set(), "written_under": {}})
            p["hits"] += 1
            p["branches"].add(h["branch"])
            k = str(h["written_under"])
            p["written_under"][k] = p["written_under"].get(k, 0) + 1
        r["elsewhere_by_path"] = {k: {"hits": v["hits"], "branches": len(v["branches"]),
                                      "written_under": dict(sorted(v["written_under"].items()))}
                                  for k, v in sorted(by_path.items())}
    d = git(repo, "rev-parse", "--verify", f"{drawing}^{{commit}}").decode().strip()
    log(f"{len(tips)} refs, {len(where)} blobs ({binary} binary), {time.time() - t0:.0f}s")
    return {"what": "v4.4: the seed regrep at the drawing commit (scripts/v44_seed_regrep.py)",
            "rule": RULE, "reported": REPORTED, "verdict": None,
            "note": "a list for the user to read; whether a hit is a use, and section 11's box, "
                    "are the user's",
            "drawing_commit": d, "repo": str(repo), "when": time.strftime("%F %T"),
            "refs": [{"ref": n, "commit": s} for n, s in tips], "n_refs": len(tips),
            "n_blobs": len(where), "n_binary_skipped": binary,
            "ranges": [{"first": lo, "last": hi, "what": w} for lo, hi, w in rs],
            "include_shifts": bool(include_shifts),
            "limits": limits([p for p in own if p not in OWN]),
            "limits_rule": S17_A7,
            "not_grepped": NOT_GREPPED, "own_patterns": list(own),
            "own_patterns_added": [p for p in own if p not in OWN],
            "readings": None,
            "how_to_record": "each hit elsewhere carries `reading`: null (no default). The user's "
                             "reading is recorded with --record <this file> --readings <file> "
                             "(module docstring); a hit read as a use stops that set's drawing "
                             "until the user decides (" + S17_A7 + ")",
            "token": "a literal integer (digits, or 780_000 grouping), not inside a longer "
                     "number, a word or a decimal fraction",
            "by_range": by_range,
            "summary": {k: {"own_files": len(v["own_files"]), "elsewhere": v["n_elsewhere"],
                            "elsewhere_paths": v["n_elsewhere_paths"]}
                        for k, v in by_range.items()}}


def _sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def record(listing: dict, readings: dict) -> dict:
    """§17 A7 (draft, pending approval): the user's reading of each hit, recorded on the listing
    (a copy; the listing itself is not changed). Each reading is "use" or "not a use", given by
    the hit's id or for every hit at a path (a reading by id wins over its path's); a hit with
    no reading stays None (unread: stated, never filled in). Refused (ValueError): a listing that
    is not this tool's, a drawing commit other than the listing's, a reading other than READINGS,
    an id or path not in the listing. The result names every hit read as a use (`stops`)."""
    if not str(listing.get("what", "")).startswith("v4.4: the seed regrep"):
        raise ValueError("--record: not a seed regrep listing (scripts/v44_seed_regrep.py's)")
    if listing.get("readings") is not None:
        raise ValueError("--record: the listing already holds readings (record on the listing "
                         "itself)")
    d = listing["drawing_commit"]
    rd = readings.get("drawing_commit")
    if not rd or not str(d).startswith(str(rd)) or len(str(rd)) < 7:
        raise ValueError(f"the readings' drawing_commit {rd!r} is not the listing's {d} (at least "
                         "7 hex)")
    by_id = readings.get("hits") or {}
    by_path = readings.get("paths") or {}
    for where, got in (("hits", by_id), ("paths", by_path)):
        for k, v in got.items():
            if not isinstance(v, dict) or v.get("reading") not in READINGS:
                raise ValueError(f"readings {where}[{k!r}]: the reading must be one of "
                                 f"{list(READINGS)}, not {v!r} (no default)")
    out = json.loads(json.dumps(listing))
    ids, paths = set(), set()
    counts = dict.fromkeys(READINGS, 0) | {"unread": 0}
    stops = []
    for rng, r in out["by_range"].items():
        for h in r["elsewhere"]:
            ids.add(h["id"])
            paths.add(h["path"])
            got, src = by_id.get(h["id"]), "hit"
            if got is None:
                got, src = by_path.get(h["path"]), "path"
            if got is None:
                counts["unread"] += 1
                continue
            h["reading"] = got["reading"]
            h["reading_by"] = src
            if got.get("note"):
                h["reading_note"] = str(got["note"])
            counts[got["reading"]] += 1
            if got["reading"] == "use":
                stops.append({"range": rng, "what": r["what"], "id": h["id"], "branch": h["branch"],
                              "path": h["path"], "line": h["line"], "number": h["number"]})
        r["readings_count"] = {k: sum(h.get("reading") == k for h in r["elsewhere"])
                               for k in READINGS} | {
            "unread": sum(h.get("reading") is None for h in r["elsewhere"])}
    unknown = sorted(set(by_id) - ids) + sorted(set(by_path) - paths)
    if unknown:
        raise ValueError(f"readings for hits or paths not in the listing: {unknown[:5]}"
                         f"{' ...' if len(unknown) > 5 else ''}")
    out["readings"] = {"rule": S17_A7, "read_by": readings.get("read_by"),
                       "drawing_commit": d, "counts": counts,
                       "complete": counts["unread"] == 0,
                       "stops": stops,
                       "stop": (f"{len(stops)} hit(s) read as a use: the drawing of the set(s) "
                                f"they concern stops until the user decides ({S17_A7})"
                                if stops else None)}
    out["verdict"] = None
    return out


def print_limits(res: dict) -> None:
    print(f"limits ({S17_A7}):")
    for x in res.get("limits") or []:
        print(f"  - {x}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drawing", help="the drawing commit (section 11); required to grep")
    ap.add_argument("--record", help="a listing this tool wrote: record the user's readings on "
                                     "it (with --readings; no grep)")
    ap.add_argument("--readings", help="the user's readings of the listing's hits (JSON)")
    ap.add_argument("--repo", default=str(ROOT), help="the repository whose local branches are "
                                                     "grepped (default: this checkout's)")
    ap.add_argument("--include-shifts", action="store_true", help="also 4001-4006")
    ap.add_argument("--own-pattern", action="append", default=[],
                    help="a path regex added to OWN (v4.4's own files)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"REFUSE: {out} exists (written once)")
        return 2
    if a.record or a.readings:
        return main_record(a, out)
    if not a.drawing:
        print("REFUSE: --drawing <the drawing commit> is required to grep (or --record with "
              "--readings to record the user's readings)")
        return 2
    try:
        res = regrep(Path(a.repo).expanduser(), a.drawing, a.include_shifts,
                     (*OWN, *a.own_pattern))
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for k, v in res["summary"].items():
        print(f"{k}: {v['own_files']} own file(s); {v['elsewhere']} hit(s) elsewhere in "
              f"{v['elsewhere_paths']} path(s)")
    print_limits(res)
    print(f"-> {out} (reported, not gating: the reading is the user's; every hit's reading is "
          "null until the user records it with --record)")
    return 0


def main_record(a, out: Path) -> int:
    """--record <listing> --readings <file>: the user's readings recorded (§17 A7, draft, pending
    approval). Exit 0: recorded, no hit read as a use; 2: refused (nothing written); 3: recorded,
    and at least one hit read as a use: STOP."""
    if not (a.record and a.readings):
        print("REFUSE: --record and --readings go together")
        return 2
    if a.include_shifts or a.own_pattern:
        print("REFUSE: --include-shifts / --own-pattern are the grep's: --record reads the "
              "listing as it was written")
        return 2
    try:
        listing = json.loads(Path(a.record).read_text())
        readings = json.loads(Path(a.readings).read_text())
        if a.drawing and not str(listing.get("drawing_commit", "")).startswith(a.drawing):
            raise ValueError(f"--drawing {a.drawing}: not the listing's "
                             f"{listing.get('drawing_commit')}")
        res = record(listing, readings)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"REFUSE: {type(e).__name__}: {e}")
        return 2
    res["readings"]["listing"] = {"path": str(a.record), "sha256": _sha16(Path(a.record))}
    res["readings"]["file"] = {"path": str(a.readings), "sha256": _sha16(Path(a.readings))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    c = res["readings"]["counts"]
    print(f"readings recorded at the drawing commit {res['drawing_commit']}: {c['use']} use, "
          f"{c['not a use']} not a use, {c['unread']} unread (no default: an unread hit is "
          "read as nothing)")
    print_limits(res)
    print(f"-> {out}")
    if res["readings"]["stops"]:
        print(f"STOP: {res['readings']['stop']}:")
        for s in res["readings"]["stops"]:
            print(f"  {s['range']} ({s['what']}): {s['path']}:{s['line']} on {s['branch']}: "
                  f"{s['number']} [{s['id']}]")
        return STOP_EXIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
