"""scripts/fill_v42_writeup.py on stand-ins: a cell report built from the committed smoke report
(results/v4/v42_cell/smoke/report_dev.json) and a fake unload one-shot report. Every number in
these fixtures is test data, not a result; nothing here writes into the repository.

The filler runs on a pinned, unfilled copy of the three docs (tests/data/fill_v42/, the docs as
they were at PINNED), not on the live ones: the live docs are filled once on release day, and
these tests must pass before and after that. The live docs are checked separately
(`test_the_live_docs_are_unfilled_or_filled_from_the_committed_results`): either they hold the
pinned copy's placeholders (unfilled), or every placeholder the filler fills is filled, with the
values the committed final cell report and fetch_models.sh give."""

from __future__ import annotations

import difflib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "results/v4/v42_cell/smoke/report_dev.json"
# the unfilled docs the filler's tests run on: README.md, docs/results.md and docs/model_cards.md
# as at PINNED (v42-figures, 2026-12-19, before the release-day fill). To refresh them, copy the
# three docs from a commit before the fill and set PINNED to it.
PINNED = "d09aefa8883d6ae47bba2b5808fd9c551fc56da2"
DATA = ROOT / "tests/data/fill_v42"
UNFILLED = {"README.md": DATA / "README.md.unfilled",
            "docs/results.md": DATA / "results.md.unfilled",
            "docs/model_cards.md": DATA / "model_cards.md.unfilled"}
FINAL_REPORT = ROOT / "results/v4/v42_cell/final/report.json"
# v4.2's released model archive, as scripts/fetch_models.sh named it at tag v4.2. Later releases
# point that script at their own archive, so it is kept here.
V42_ARCHIVE_SHA256 = "9bee94a92aa53618efa866ba3cc2423c1ba43e0dc10e5e659e94075fd33c2c21"
_spec = importlib.util.spec_from_file_location("fill_v42_writeup",
                                               ROOT / "scripts/fill_v42_writeup.py")
fw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fw                    # (dataclasses look their module up)
_spec.loader.exec_module(fw)

SEEDS = ("seed0", "seed1", "seed2")
FINAL = [2001, 2002, 2003, 2004, 2005, 2006]


def cell_report(outcome: str = "S") -> dict:
    """The smoke report made to look final for `outcome`'s cells (S: 13, the unload scripted):
    its seed-0 rows copied to seeds 1 and 2 with made-up rates, a C3 entry for every cell, C5 for
    the outcome's leave-one-out skills, integrity and pending cleared, and every PENDING replaced
    by a made-up row."""
    rep = json.loads(SMOKE.read_text())
    rep["integrity"] = {"problems": [], "notes": []}
    rep["pending"] = []
    rep["C3"] = {n: rep["C3"]["v42_seed0" if n.startswith("v42_") else "fair"]
                 for n in fw.cell_names(outcome)}
    c1, c2 = rep["C1"]["seed0"], rep["C2"]["seed0"]          # seed 0: 59.84 against 60.22
    rates = {"seed0": c1["v42"], "seed1": 61.23, "seed2": 58.77}
    nts = {"seed0": 0, "seed1": 2, "seed2": 1}
    for s in SEEDS:
        rep["C1"][s] = dict(c1, shifts=FINAL, v42=rates[s], met=rates[s] > c1["fair"])
        rep["C2"][s] = dict(c2, shifts=FINAL, v42=nts[s], fair=1, met=nts[s] <= 1)
        rep["C4"][s] = {"v41style": {"per_hour": 55.0, "not_tested": 1},
                        "v42_minus_v41style_per_hour": 1.11}
        rep["C5"][s] = {k: {"loo": {"per_hour": 57.0}, "skill_adds_per_hour": 0.5}
                        for k in fw.LOO[outcome]}
    return rep


def _seed(k, wil, med, u2, p90, u3, verdict, t):
    return {"git": "fake000", "actor": {"policy": f"runs/fake_seed{k}", "which": "final"},
            "policy_success": f"{k}/300", "script_success": "300/300",
            "U1": {"failures": 300 - k, "allowed_on_this_set": 3, "only_policy_failed": 300 - k,
                   "only_script_failed": 0, "mcnemar_exact_p": 1.0, "met": True,
                   "success": f"{k}/300", "success_wilson_95": wil,
                   "script_success_wilson_95": [0.9874, 1.0]},
            "U2_time": {"all": {"n": k, "median_s": med, "ci95_s": [med - 0.05, med + 0.05]},
                        "win_at": -0.5, "met": u2},
            "U3_nest_force_p90": {"policy": p90, "script": 17.56, "difference_ci95_n": [1, 2],
                                  "win_at": 0.8, "met": u3},
            "verdict": verdict, "policy": {"time_s_p50_p90_max": {"all": [t, t + 0.3, 15.0]}},
            "in_hand_at_handoff": {}}


def unload_report() -> dict:
    return {"set": "unload_final_v1", "set_digest": "fake", "bars_apply": True,
            "script": {"git": "fake000", "actor": {},
                       "summary": {"time_s_p50_p90_max": {"all": [5.95, 6.1, 7.0]}}},
            "seeds": {"seed0": _seed(299, [0.9814, 0.9994], -1.45, True, 21.37, False, "win",
                                     4.5),
                      "seed1": _seed(300, [0.9874, 1.0], -1.5, True, 19.04, False, "win", 4.45),
                      "seed2": _seed(297, [0.9711, 0.9966], -0.45, False, 25.66, False, "tie",
                                     5.5)}}


PLACE = [f"runs/cell_place_r2_seed{s}/final_model.zip" for s in range(3)]
PICK = [f"runs/cell_pick_r3_seed{s}/final_model.zip" for s in range(3)]
SHA = "ab" * 32


@pytest.fixture
def tree(tmp_path):
    """The pinned unfilled docs (never the live ones) in a scratch root."""
    for f in fw.FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(UNFILLED[f], tmp_path / f)
    return tmp_path


def write(tmp, name, obj) -> Path:
    p = tmp / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)
    return p


def texts(root):
    return {f: (root / f).read_text(encoding="utf-8") for f in fw.FILES}


def live_texts():
    """The live docs. Since 2026-12-22 the filled README text is docs/readme_v4_2_full.md (README.md
    is a short page): it is read here with its relative links put back as they were at the root."""
    full = (ROOT / "docs" / "readme_v4_2_full.md").read_text(encoding="utf-8")
    full = re.sub(r"\]\((?!https?:|#|\.\./)", "](docs/", full).replace("](../", "](")
    return {f: full if f == "README.md" else (ROOT / f).read_text(encoding="utf-8")
            for f in fw.FILES}


def run(root, *args, cell=None, unload=None, apply=False, archive=True, outcome=None):
    out = root / "out.json"
    argv = ["--root", str(root), "--json", str(out)]
    if cell is not None:
        argv += ["--cell-report", str(write(root, "in/cell.json", cell))]
    if unload is not None:
        argv += ["--unload-report", str(write(root, "results/v4/fake/oneshot.json", unload))]
    if archive:
        argv += ["--archive-sha256", SHA, "--archive-bytes", "123456789",
                 "--archive-list", str(write(root, "in/list.txt", "\n".join(PLACE + PICK)))]
    if outcome:
        argv += ["--outcome", outcome]
    if apply:
        argv.append("--apply")
    code = fw.main(argv + list(args))
    return code, (json.loads(out.read_text()) if code == 0 else None)


def pinned_texts() -> dict[str, str]:
    return {f: p.read_text(encoding="utf-8") for f, p in UNFILLED.items()}


def tag_counts(t: dict[str, str]) -> Counter:
    """Each file's placeholders by tag, e.g. ("README.md", "v4.2 cell") -> 14."""
    return Counter((f, m[1]) for f, x in t.items() for m in fw.TODO_RE.finditer(x))


def written(old: str, new: str) -> str:
    """What a fill wrote: `new` without the start and end it shares with `old`."""
    i = 0
    while i < min(len(old), len(new)) and old[i] == new[i]:
        i += 1
    j = 0
    while j < min(len(old), len(new)) - i and old[-1 - j] == new[-1 - j]:
        j += 1
    return new[i:len(new) - j]


@pytest.mark.parametrize("which", ["pinned", "live"])
def test_the_docs_are_resolved_to_outcome_S(which):
    """The write-up is resolved to outcome S (round 3 failed; the unload stays scripted)."""
    t = pinned_texts() if which == "pinned" else live_texts()
    assert fw.docs_outcome(t["README.md"]) == "S"
    assert not any("TODO(unload r3)" in x for x in t.values())


def test_the_pinned_copy_is_the_docs_at_PINNED():
    """tests/data/fill_v42 is README.md, docs/results.md and docs/model_cards.md at PINNED
    (skipped where git or that commit is not there, e.g. a shallow CI checkout)."""
    for f, p in UNFILLED.items():
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"{PINNED}:{f}"],
                           capture_output=True)
        if r.returncode != 0:
            pytest.skip(f"git show {PINNED[:7]}:{f} is not available here")
        assert r.stdout == p.read_bytes(), f


def test_the_live_docs_are_unfilled_or_filled_from_the_committed_results(tmp_path):
    """The live docs are in one of two states. Unfilled (before release day): every placeholder
    the filler fills is there once, and each file holds as many placeholders of each tag as the
    pinned copy (24 TODO(v4.2 cell)), so the tests on the pinned copy describe the live docs.
    Filled (from the release-day docs commit on): no placeholder the filler fills is left; what
    each fill wrote is in the live docs, as the filler writes it from the committed final cell
    report and v4.2's archive sha256; and no file holds a placeholder the
    filler would not leave in the pinned copy (at most 18 TODO(v4.2 cell), fewer once the prose
    is written)."""
    live, pinned = live_texts(), pinned_texts()
    outcome = fw.docs_outcome(live["README.md"])
    fills = [fl for fl in fw.FILLS if fl.outcome in (None, outcome) and fl.old in pinned[fl.file]]
    assert len(fills) == 7
    left = [fl.name for fl in fills if fl.old in live[fl.file]]
    if left:
        assert left == [fl.name for fl in fills], f"partly filled: still placeholders: {left}"
        assert all(live[fl.file].count(fl.old) == 1 for fl in fills)
        assert tag_counts(live) == tag_counts(pinned), (
            "the live docs' placeholders differ from the pinned copy's: refresh "
            "tests/data/fill_v42 from the docs as they are now (see PINNED)")
        assert sum(x.count("TODO(v4.2 cell)") for x in live.values()) == 24
        return
    assert FINAL_REPORT.exists(), f"the docs are filled, but there is no {FINAL_REPORT}"
    sha = V42_ARCHIVE_SHA256
    size = re.search(r"`polypanda-models-v4\.2\.tar\.gz` \((\d+\.\d) MB\)", live["README.md"])
    assert size, "no archive size in README.md"
    root = tmp_path / "pinned"
    for f in fw.FILES:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(pinned[f], encoding="utf-8")
    listing = write(tmp_path, "list.txt", "\n".join(PLACE + PICK))
    out = tmp_path / "fill.json"
    assert fw.main(["--root", str(root), "--json", str(out), "--cell-report", str(FINAL_REPORT),
                    "--archive-sha256", sha, "--archive-bytes",
                    str(round(float(size[1]) * 1e6)), "--archive-list", str(listing),
                    "--apply"]) == 0
    rep = json.loads(out.read_text())
    acts = [x for x in rep["actions"] if x["fill"] in {fl.name for fl in fills}]
    # (a fill the filler leaves, e.g. a tie at the text's precision, is a person's: not checked)
    assert all(x["status"] in ("filled", "manual") for x in acts) and len(acts) == len(fills)
    filled = [x for x in acts if x["status"] == "filled"]
    for x in filled:
        assert written(x["old"], x["new"]) in live[x["file"]], (x["fill"], x["new"])
    over = tag_counts(live) - tag_counts(texts(root))
    assert not over, f"placeholders the filler does not leave: {dict(over)}"
    assert sum(x.count("TODO(v4.2 cell)") for x in live.values()) <= 18


def test_listing_writes_nothing_and_finds_every_placeholder(tree):
    before = texts(tree)
    code, rep = run(tree, cell=cell_report())
    assert code == 0 and texts(tree) == before
    n = sum(t.count("TODO(") for t in before.values())
    assert len(rep["inventory"]) == n
    for x in rep["inventory"]:
        assert "TODO(" + x["tag"] + ")" in before[x["file"]].splitlines()[x["line"] - 1]
    assert set(rep["counts"]) == {"v4.2 cell", "release", "..."}


def test_apply_changes_only_placeholders(tree):
    before = texts(tree)
    code, rep = run(tree, cell=cell_report(), apply=True)
    assert code == 0
    after = texts(tree)
    assert after != before
    for f in fw.FILES:
        a, b = before[f].splitlines(), after[f].splitlines()
        assert len(a) == len(b), f
        for old, new in zip(a, b, strict=True):
            if old == new:
                continue
            sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
            # the changed stretch of the old line, from the first to the last change, lies
            # inside one placeholder the script knows (each holds a TODO)
            ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
            lo, hi = ops[0][1], ops[-1][2]
            inside = [fl.name for fl in fw.FILLS if fl.file == f and fl.old in old
                      and old.index(fl.old) <= lo and hi <= old.index(fl.old) + len(fl.old)
                      and "TODO(" in fl.old]
            assert inside, (f, old[lo:hi])
        # the two-way drafts are untouched without --outcome
        assert [before[f][s:e] for s, e in fw.draft_spans(before[f])] == \
            [after[f][s:e] for s, e in fw.draft_spans(after[f])]


def test_numbers_copied_exactly(tree):
    code, rep = run(tree, cell=cell_report(), apply=True)
    assert code == 0
    t = texts(tree)
    assert ("against the fully scripted cell on six held-out shifts: 59.8 / 61.2 / 58.8 against "
            "60.2 judged modules per hour and 0 / 2 / 1 against 1 modules not tested, C1 met by "
            "seed 1, missed by seeds 0 and 2; C2 met by seeds 0 and 2, missed by seed 1. "
            "TODO(v4.2 cell): C4") in t["README.md"]
    assert ("| **59.8 / 61.2 / 58.8** judged modules per hour; 0 / 2 / 1 not tested | Fair cell "
            "60.2 per hour; 1 not tested | C1 higher throughput, C2 no more modules untested, "
            "each seed: C1 **missed / met / missed**; C2 **met / missed / met** |") \
        in t["README.md"]
    assert ("Cell: 59.8 / 61.2 / 58.8 against 60.2 judged modules per hour on 6 held-out "
            "shifts, C1 met by seed 1, missed by seeds 0 and 2; C2 met by seeds 0 and 2, missed "
            "by seed 1 ([v4.2 targets]") in t["README.md"]
    assert "| The cell (C1-C5) | not run | C1 **missed / met / missed**; C2 **met / missed / " \
        "met** |" in t["docs/results.md"]
    assert "`polypanda-models-v4.2.tar.gz` (123.5 MB), checks" in t["README.md"]
    assert ("section 4.1). Its run directories, `cell_place_r2_seed{0,1,2}`, are in the v4.2 "
            f"model archive `polypanda-models-v4.2.tar.gz` (sha256 `{SHA}`; "
            "`scripts/package_models.py --tag v4.2`).") in t["docs/model_cards.md"]
    assert "section 4.2). Its run directories, `cell_pick_r3_seed{0,1,2}`" in \
        t["docs/model_cards.md"]
    # outcome S: no unload row or unload verdicts to fill
    filled = {x["fill"] for x in rep["actions"] if x["status"] == "filled"}
    assert filled == {"cell row", "roadmap: cell", "results: cell verdicts",
                      "headline S: C1 and C2", "archive size", "place card: archive",
                      "pick card: archive"}
    assert rep["drafts"][0] == "README.md: already resolved to outcome S (--outcome S implied)"


def test_refuses_pending_and_integrity_problems(tree, capsys):
    before = texts(tree)
    smoke = json.loads(SMOKE.read_text())                 # as committed: dirty trees, pending
    assert run(tree, cell=smoke, apply=True)[0] == 2
    one = cell_report()
    one["C5"]["seed2"]["place"] = "PENDING"
    assert run(tree, cell=one, apply=True)[0] == 2
    assert "PENDING at C5.seed2.place" in capsys.readouterr().err
    bad = cell_report()
    bad["integrity"]["problems"] = ["v42_seed1: not run from a clean tree"]
    assert run(tree, cell=bad, apply=True)[0] == 2
    dev = cell_report()
    dev["C1"]["seed0"]["shifts"] = [4]
    assert run(tree, cell=dev, apply=True)[0] == 2
    # the unload report's own checks (the docs are outcome S, so main refuses any unload report)
    assert fw.check_unload_report(unload_report()) == []
    u = unload_report()
    u["bars_apply"] = False
    assert fw.check_unload_report(u)
    u = unload_report()
    u["seeds"]["seed2"]["verdict"] = "win"                # does not follow from U1-U3
    assert fw.check_unload_report(u)
    u = unload_report()
    u["seeds"]["seed1"]["U2_time"]["all"]["median_s"] = "PENDING"
    assert fw.check_unload_report(u)
    assert run(tree, unload=unload_report(), outcome="S", apply=True)[0] == 2
    assert run(tree, unload=unload_report(), apply=True)[0] == 2      # README.md is S
    assert "under S no one-shot was run" in capsys.readouterr().err
    assert texts(tree) == before


@pytest.mark.parametrize("outcome", [None, "S"])
def test_outcome_S_refuses_the_16_cell_report(tree, capsys, outcome):
    """Outcome S runs 13 cells (no loo_unload_seed*, C5 for the pick and the place only)."""
    before = texts(tree)
    assert run(tree, cell=cell_report("L"), outcome=outcome, apply=True)[0] == 2
    err = capsys.readouterr().err
    assert "not outcome S's 13 cells: 16 cells" in err and "loo_unload_seed0" in err
    one = cell_report()
    one["C5"]["seed1"]["unload"] = {"loo": {"per_hour": 57.0}, "skill_adds_per_hour": 0.5}
    assert run(tree, cell=one, outcome=outcome, apply=True)[0] == 2
    short = cell_report()
    del short["C3"]["loo_place_seed2"]
    assert run(tree, cell=short, outcome=outcome, apply=True)[0] == 2
    assert texts(tree) == before


def test_cell_sets_per_outcome():
    assert len(fw.cell_names("S")) == 13 and len(fw.cell_names("L")) == 16
    assert fw.check_cell_report(cell_report("S"), "S") == []
    assert fw.check_cell_report(cell_report("L"), "L") == []
    assert fw.check_cell_report(cell_report("S")) == []         # no outcome: either set
    assert fw.check_cell_report(cell_report("L")) == []
    assert fw.check_cell_report(cell_report("S"), "L")
    assert fw.check_cell_report(cell_report("L"), "S")


def test_outcome_L_on_the_resolved_docs_is_refused(tree, capsys):
    before = texts(tree)
    assert run(tree, cell=cell_report(), outcome="L", apply=True)[0] == 2
    assert "already resolved to outcome S" in capsys.readouterr().err
    assert texts(tree) == before


@pytest.mark.parametrize("outcome", [None, "S"])
def test_idempotent(tree, outcome):
    unload = None                                         # outcome S: no unload one-shot
    code, first = run(tree, cell=cell_report(), unload=unload, apply=True, outcome=outcome)
    assert code == 0 and first["changed"]
    once = texts(tree)
    code, second = run(tree, cell=cell_report(), unload=unload, apply=True, outcome=outcome)
    assert code == 0 and second["changed"] == [] and texts(tree) == once
    assert not any(x["status"] == "filled" for x in second["actions"])


def test_outcome_S_leaves_the_prose_for_a_person(tree):
    code, rep = run(tree, cell=cell_report(), apply=True)
    assert code == 0
    t = texts(tree)
    r = t["README.md"]
    assert r.count("> **Status:** v4.2:") == 1
    # the L-only wording edit is not made under S (two skills locked, not three)
    assert "Both locked skills are faster than their scripts, and neither is gentler." in r
    # the prose placeholders stay: 14 of the 20 TODO(v4.2 cell) (3 added 2026-12-12 for the
    # learned pick's second try); 2 of the 5 TODO(release)
    assert "TODO(v4.2 cell): C4 in one clause" in r and "TODO(v4.2 cell): C3–C5" in r
    # +1: unreadable picks. +3 (2026-12-19), all prose in the README's "What the full cell found
    # before its lock": the bug hunt's F1-F6 once each is a dated note, the rerun after the last
    # fix, and the cell lock's check of both sentences on voided stages. (On the pinned copy, 24
    # before; the live docs are held to the same counts by the live-docs test above.)
    assert sum(x.count("TODO(v4.2 cell)") for x in pinned_texts().values()) == 24
    assert sum(x.count("TODO(v4.2 cell)") for x in t.values()) == 18
    assert sum(x.count("TODO(release)") for x in t.values()) == 2


def test_outcome_S_resolves_drafts(tree):
    code, rep = run(tree, cell=cell_report(), apply=True, outcome="S")
    assert code == 0
    r = texts(tree)["README.md"]
    assert "VARIANT" not in r and "TWO DRAFTS" not in r
    assert "| **Unload** from the tight nest | **Not learned:**" in r
    assert "as the place-gap paragraph above says" in r
    assert "If the unload locks, candidate 1" not in r
    assert "<!-- Sources of the unload row: round 1, docs/v4_2_targets.md 4.3" in r
    assert "C2 met by seeds 0 and 2, missed by seed 1. TODO(v4.2 cell): C4" in r
    assert "unload's limitation bullet" not in r
    assert "- **The cells are mostly scripted.**" in r


def test_a_tie_at_the_texts_precision_is_left(tree):
    rep = cell_report()
    rep["C1"]["seed1"]["v42"] = 61.25
    code, out = run(tree, cell=rep, apply=True)
    assert code == 0
    t = texts(tree)["README.md"]
    assert "| TODO(v4.2 cell) | TODO(v4.2 cell) | C1 higher throughput" in t
    left = [x for x in out["actions"] if x["fill"] == "cell row"][0]
    assert left["status"] == "manual" and "61.25" in left["why"]


@pytest.mark.parametrize("exact, written", [(61.2468, "61.2"), (61.2531, "61.3")])
def test_a_tie_is_decided_by_the_reports_unrounded_rate(tree, exact, written):
    """scripts/v42_cell_report.py gives each C1 rate unrounded too (`v42_exact`, `fair_exact`):
    a tie at the text's precision is then written from it, as the Wilson bounds are."""
    rep = cell_report()
    rep["C1"]["seed1"]["v42"], rep["C1"]["seed1"]["v42_exact"] = 61.25, exact
    code, _ = run(tree, cell=rep, apply=True)
    assert code == 0
    assert f" / {written} / " in texts(tree)["README.md"]
    rep["C1"]["seed1"]["v42_exact"] = 61.2649                     # (not the report's 61.25)
    with pytest.raises(fw.Unavailable):
        fw.rate(rep["C1"]["seed1"], "v42")


def archive(where: Path, names, name: str = "polypanda-models-v4.2.tar.gz",
            manifest: bytes | None = b'{"tag": "v4.2", "files": {}}') -> Path:
    """A stand-in model archive: one byte per member, and runs/MANIFEST.json (None: none)."""
    where.mkdir(parents=True, exist_ok=True)
    arc = where / name
    with tarfile.open(arc, "w:gz") as tf:
        for n, data in [(n, b"x") for n in names] + (
                [("runs/MANIFEST.json", manifest)] if manifest is not None else []):
            ti = tarfile.TarInfo(n)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return arc


def test_only_the_v42_archive_fills(tree, capsys):
    """An --archive not named polypanda-models-v4.2.tar.gz, or whose runs/MANIFEST.json is not
    tag v4.2 (or is missing or unreadable), is refused and nothing is written: given v4.1's
    archive, the filler wrote v4.1's size into the README (rehearsal of 2026-12-19, D4)."""
    before = texts(tree)
    cases = [(archive(tree / "in/a", PLACE + PICK, "polypanda-models-v4.1.tar.gz"),
              "is not polypanda-models-v4.2.tar.gz"),
             (archive(tree / "in/b", PLACE + PICK, manifest=b'{"tag": "v4.1", "files": {}}'),
              "has tag 'v4.1', not 'v4.2'"),
             (archive(tree / "in/c", PLACE + PICK, manifest=None), "has no runs/MANIFEST.json"),
             (archive(tree / "in/d", PLACE + PICK, manifest=b"{not json"), "is not a manifest"),
             (archive(tree / "in/e", PLACE + PICK, "a.tar.gz"),
              "is not polypanda-models-v4.2.tar.gz")]
    for arc, why in cases:
        assert run(tree, "--archive", str(arc), cell=cell_report(), apply=True,
                   archive=False)[0] == 2, arc
        err = capsys.readouterr().err
        assert "REFUSED, nothing written" in err and why in err, (arc, err)
    assert texts(tree) == before
    code, out = run(tree, "--archive", str(archive(tree / "in/f", PLACE + PICK)), apply=True,
                    archive=False)
    assert code == 0
    assert {x["fill"] for x in out["actions"] if x["status"] == "filled"} == {
        "archive size", "place card: archive", "pick card: archive"}


def test_archive_needs_its_listing_for_the_cards(tree):
    code, _ = run(tree, "--archive-sha256", SHA, "--archive-bytes", "361972051", apply=True,
                  archive=False)
    assert code == 0
    t = texts(tree)
    assert "(362.0 MB)" in t["README.md"]
    assert t["docs/model_cards.md"].count("TODO(release)") == 2
    # the archive itself: its sha256, size and members read from the file
    arc = archive(tree / "in", PLACE)                      # the pick's runs are missing
    code, out = run(tree, "--archive", str(arc), apply=True, archive=False)
    assert code == 0
    cards = texts(tree)["docs/model_cards.md"]
    assert cards.count("TODO(release)") == 1 and "cell_pick_r3_seed2" in \
        [x for x in out["actions"] if x["fill"] == "pick card: archive"][0]["why"]
    assert run(tree, "--archive", str(arc), "--archive-sha256", SHA, archive=False)[0] == 2


def test_formatting_helpers():
    assert fw.rnd(59.84, 1) == "59.8" and fw.rnd(1.5, 2) == "1.50" and fw.rnd(-1.35, 2) == "-1.35"
    with pytest.raises(fw.Unavailable):
        fw.rnd(59.85, 1)
    assert fw.pct(1.0) == "100" and fw.pct(0.9874) == "98.7"
    lo, hi = fw.wilson(299, 300)
    assert fw.pct(round(lo, 4), lo) == fw.rnd(round(lo * 100, 6), 1)
    assert fw.phrase([True, False, True]) == "met by seeds 0 and 2, missed by seed 1"
    assert fw.phrase([False] * 3) == "missed by every seed"



def test_missing_or_bad_cell_report_is_refused_cleanly(tmp_path):
    """A missing, non-JSON or non-object --cell-report is REFUSED (exit 2), no traceback."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    arr = tmp_path / "arr.json"
    arr.write_text("[]")
    for path in (tmp_path / "missing.json", bad, arr):
        r = subprocess.run(
            [sys.executable, str(root / "scripts/fill_v42_writeup.py"), "--root", str(root),
             "--cell-report", str(path)],
            capture_output=True, text=True,
        )
        assert r.returncode == 2, (path, r.returncode, r.stderr)
        assert "REFUSED, nothing written" in r.stderr
        assert "Traceback" not in r.stderr
