"""scripts/fill_v42_writeup.py on stand-ins: a cell report built from the committed smoke report
(results/v4/v42_cell/smoke/report_dev.json) and a fake unload one-shot report. Every number in
these fixtures is test data, not a result; nothing here writes into the repository."""

from __future__ import annotations

import difflib
import importlib.util
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "results/v4/v42_cell/smoke/report_dev.json"
_spec = importlib.util.spec_from_file_location("fill_v42_writeup",
                                               ROOT / "scripts/fill_v42_writeup.py")
fw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fw                    # (dataclasses look their module up)
_spec.loader.exec_module(fw)

SEEDS = ("seed0", "seed1", "seed2")
FINAL = [2001, 2002, 2003, 2004, 2005, 2006]


def cell_report() -> dict:
    """The smoke report made to look final: its seed-0 rows copied to seeds 1 and 2 with made-up
    rates, integrity and pending cleared, and every PENDING replaced by a made-up row."""
    rep = json.loads(SMOKE.read_text())
    rep["integrity"] = {"problems": [], "notes": []}
    rep["pending"] = []
    c1, c2 = rep["C1"]["seed0"], rep["C2"]["seed0"]          # seed 0: 59.84 against 60.22
    rates = {"seed0": c1["v42"], "seed1": 61.23, "seed2": 58.77}
    nts = {"seed0": 0, "seed1": 2, "seed2": 1}
    for s in SEEDS:
        rep["C1"][s] = dict(c1, shifts=FINAL, v42=rates[s], met=rates[s] > c1["fair"])
        rep["C2"][s] = dict(c2, shifts=FINAL, v42=nts[s], fair=1, met=nts[s] <= 1)
        rep["C4"][s] = {"v41style": {"per_hour": 55.0, "not_tested": 1},
                        "v42_minus_v41style_per_hour": 1.11}
        rep["C5"][s] = {k: {"loo": {"per_hour": 57.0}, "skill_adds_per_hour": 0.5}
                        for k in rep["C5"][s]}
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
    for f in fw.FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    return tmp_path


def write(tmp, name, obj) -> Path:
    p = tmp / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)
    return p


def texts(root):
    return {f: (root / f).read_text(encoding="utf-8") for f in fw.FILES}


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


def test_listing_writes_nothing_and_finds_every_placeholder(tree):
    before = texts(tree)
    code, rep = run(tree, cell=cell_report(), unload=unload_report())
    assert code == 0 and texts(tree) == before
    n = sum(t.count("TODO(") for t in before.values())
    assert len(rep["inventory"]) == n
    for x in rep["inventory"]:
        assert "TODO(" + x["tag"] + ")" in before[x["file"]].splitlines()[x["line"] - 1]
    assert set(rep["counts"]) == {"v4.2 cell", "unload r3", "release", "..."}


def test_apply_changes_only_placeholders(tree):
    before = texts(tree)
    code, rep = run(tree, cell=cell_report(), unload=unload_report(), apply=True)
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
    code, rep = run(tree, cell=cell_report(), unload=unload_report(), apply=True)
    assert code == 0
    t = texts(tree)
    assert ("| **59.8 / 61.2 / 58.8** judged modules per hour; 0 / 2 / 1 not tested | Fair cell "
            "60.2 per hour; 1 not tested | C1 higher throughput, C2 no more modules untested, "
            "each seed: C1 **missed / met / missed**; C2 **met / missed / met** |") \
        in t["README.md"]
    assert ("Cell: 59.8 / 61.2 / 58.8 against 60.2 judged modules per hour on 6 held-out "
            "shifts, C1 met by seed 1, missed by seeds 0 and 2; C2 met by seeds 0 and 2, missed "
            "by seed 1 ([v4.2 targets]") in t["README.md"]
    assert "| The cell (C1-C5) | not run | C1 **missed / met / missed**; C2 **met / missed / " \
        "met** |" in t["docs/results.md"]
    assert "| Unload from the nest | round 2 locked nothing; round 3 is the last | **win / win / " \
        "tie** |" in t["docs/results.md"]
    assert "`polypanda-models-v4.2.tar.gz` (123.5 MB), checks" in t["README.md"]
    assert ("section 4.1). Its run directories, `cell_place_r2_seed{0,1,2}`, are in the v4.2 "
            f"model archive `polypanda-models-v4.2.tar.gz` (sha256 `{SHA}`; "
            "`scripts/package_models.py --tag v4.2`).") in t["docs/model_cards.md"]
    assert "section 4.2). Its run directories, `cell_pick_r3_seed{0,1,2}`" in \
        t["docs/model_cards.md"]
    # the unload row sits in a draft: without --outcome it is untouched
    assert "TODO(unload r3): script / 300" in t["README.md"]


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
    u = unload_report()
    u["bars_apply"] = False
    assert run(tree, unload=u, apply=True)[0] == 2
    u = unload_report()
    u["seeds"]["seed2"]["verdict"] = "win"                # does not follow from U1-U3
    assert run(tree, unload=u, apply=True)[0] == 2
    u = unload_report()
    u["seeds"]["seed1"]["U2_time"]["all"]["median_s"] = "PENDING"
    assert run(tree, unload=u, apply=True)[0] == 2
    assert run(tree, unload=unload_report(), outcome="S", apply=True)[0] == 2
    assert texts(tree) == before


@pytest.mark.parametrize("outcome", [None, "L", "S"])
def test_idempotent(tree, outcome):
    unload = unload_report() if outcome != "S" else None
    code, first = run(tree, cell=cell_report(), unload=unload, apply=True, outcome=outcome)
    assert code == 0 and first["changed"]
    once = texts(tree)
    code, second = run(tree, cell=cell_report(), unload=unload, apply=True, outcome=outcome)
    assert code == 0 and second["changed"] == [] and texts(tree) == once
    assert not any(x["status"] == "filled" for x in second["actions"])


def test_outcome_L_resolves_drafts_and_fills_the_unload_row(tree):
    code, rep = run(tree, cell=cell_report(), unload=unload_report(), apply=True, outcome="L")
    assert code == 0
    r = texts(tree)["README.md"]
    assert "VARIANT" not in r and "TWO DRAFTS" not in r
    assert ("| **Unload** from the tight nest, 300 per seed (`unload_final_v1`) | **299 / 300 / "
            "297** of 300 out and held (98.1–99.9 / 98.7–100 / 97.1–99.7 %); "
            "**1.45 / 1.50 / 0.45 s faster** (paired median; 4.45–5.50 s against 5.95 s) | "
            "300 / 300 | U1 reliable (at least 297/300, not significantly more failures than the "
            "script) and U2 faster (at least 0.5 s): **U1 met by every seed; U2 met by seeds 0 "
            "and 1, missed by seed 2**. U3 gentler (nest-force p90 at least 20 % lower): "
            "**missed by every seed** (p90 nest force 21.4 / 19.0 / 25.7 against 17.6 N). "
            "**Verdicts: win / win / tie** |") in r
    assert ("<!-- Source of the unload row: results/v4/fake/oneshot.json (run once at fake000, "
            "the unload lock). -->") in r
    assert ("six held-out shifts: 59.8 / 61.2 / 58.8 against 60.2 judged modules per hour and "
            "0 / 2 / 1 against 1 modules not tested, C1 met by seed 1, missed by seeds 0 and 2; "
            "C2 met by seeds 0 and 2, missed by seed 1. TODO(v4.2 cell): C4") in r
    assert "- **The cells' decisions are scripted, and so are some of their motions.**" in r
    assert "**v4.2** (TODO(v4.2 cell), TODO(unload r3): complete)" in r
    assert "Round 3 decayed the rate to zero over twice the steps" in r
    assert "TODO(unload r3): the unload's lesson: its one-shot against round 2's dev read. -->" \
        in r
    assert r.count("> **Status:** v4.2:") == 1
    # the prose placeholders stay for a person
    assert "TODO(unload r3): its one-shot verdicts per seed" in r
    assert "TODO(v4.2 cell): C3–C5" in r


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


def test_archive_needs_its_listing_for_the_cards(tree):
    code, _ = run(tree, "--archive-sha256", SHA, "--archive-bytes", "361972051", apply=True,
                  archive=False)
    assert code == 0
    t = texts(tree)
    assert "(362.0 MB)" in t["README.md"]
    assert t["docs/model_cards.md"].count("TODO(release)") == 2
    # the archive itself: its sha256, size and members read from the file
    arc = tree / "in/a.tar.gz"
    arc.parent.mkdir(exist_ok=True)
    with tarfile.open(arc, "w:gz") as tf:
        for name in PLACE:                                 # the pick's runs are missing
            data = b"x"
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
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
