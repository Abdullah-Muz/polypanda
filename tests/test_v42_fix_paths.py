"""scripts/v42_fix_paths.py: each path of docs/v4_2_cell.md section 21's fixes, recognised from
small hand-made shift records written as the controller at 1bb960c writes them, the directory
checks that refuse a stage, and one run on a copy of the readers242 SYNTHETIC development stage
(skipped where it is absent), whose counts must equal the scratch counter's. Every record here
is test data, not a result; no simulation runs and nothing is written into the repository."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("v42_fix_paths", ROOT / "scripts/v42_fix_paths.py")
fp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fp
_spec.loader.exec_module(fp)

TESTERS = {"TA": {"kind": "lid"}, "TB": {"kind": "drawer"}, "TC": {"kind": "pneumatic"}}
COMMIT = "1bb960c" + "0" * 33
READERS = Path.home() / "scratch/claude/readers242"
SYNTH_DEV = READERS / "stage_new/root/results/v4/v42_cell/dev"


def mod(index: int, **kw) -> dict:
    """A module tested and sorted PASS with nothing wrong, `kw` changed."""
    m = {"index": index, "tester": "TA", "inserts": [{"attempt": 0, "seated": True}],
         "unloads": [{"t": 400.0, "held": True}], "picks": [{"try": 0, "held": True}],
         "places": [{"where": "pass_tray", "t": 420.0, "s": 8.0, "ok": True}], "failures": [],
         "test_result": "pass", "verdict": "pass", "sorted_to": "pass_tray",
         "rework_reason": None, "t_test_start": 100.0}
    return m | kw


def ev(t: float, module: int | None, stage: str, **kw) -> dict:
    return {"t": t, "stage": stage, "module": module, **kw}


def op(t: float, module: int | None, why: str) -> dict:
    return ev(t, module, "operator", why=why)


def door(t: float, tester: str, command: str, ok: bool) -> dict:
    return {"t": t, "s": 5.0, "tester": tester, "kind": TESTERS[tester]["kind"],
            "command": command, "ok": ok}


def shift(modules=(), events=(), doors=(), timeline=None, shift_s=1000.0, seed=2001) -> dict:
    return {"config": {"seed": seed, "n": 30, "testers": TESTERS},
            "kpis": {"shift_s": shift_s, "modules": 30},
            "modules": list(modules), "events": sorted(events, key=lambda e: e["t"]),
            "doors": list(doors),
            "timeline": timeline or [[0.0, n, "empty", False] for n in TESTERS],
            "activities": [{"t0": 0.65, "t1": shift_s, "what": "sort", "tester": None,
                            "module": None}]}


def counts(sh: dict) -> Counter:
    return fp.count_shift(sh)[0]


def only(c: Counter, **want) -> None:
    """Exactly these keys are non-zero, with these values."""
    assert {k: v for k, v in c.items() if v} == want


# --------------------------------------------------------------------------- each path
def test_a_shift_with_no_failure_counts_nothing():
    sh = shift([mod(0), mod(1, tester="TB")],
               doors=[door(90.0, "TA", "close", True), door(300.0, "TA", "open", True),
                      door(95.0, "TB", "close", True), door(310.0, "TB", "open", True)],
               timeline=[[0.0, "TA", "empty", False], [100.0, "TA", "running", False],
                         [250.0, "TA", "done", False], [0.0, "TB", "empty", False]])
    only(counts(sh))


def test_f1_openings_at_fault_latch_released():
    """F1: any opening of a lid or drawer tester at FAULT (the timeline's state), whatever the
    door did; its second attempt is that opening's, and a pneumatic tester is not counted."""
    tl = [[0.0, n, "empty", False] for n in TESTERS] + [
        [100.0, "TB", "running", False], [150.0, "TB", "fault", False],
        [105.0, "TA", "running", False], [160.0, "TA", "fault", False]]
    tl.sort(key=lambda r: r[0])
    sh = shift(doors=[door(200.0, "TB", "open", True), door(300.0, "TA", "open", False),
                      door(310.0, "TA", "open", False), door(400.0, "TC", "open", False),
                      door(410.0, "TC", "open", True)], timeline=tl)
    only(counts(sh), f1_fault_openings=2, f1_fault_opened=1)


def test_f1_take_back_opening_and_other_second_attempts():
    """F1: take_back's opening after `not_running` (the close had latched it); elsewhere a
    second attempt after a failed first is only possible (counted apart); F2 at the drawer."""
    m3 = mod(3, tester="TB", failures=["not_running"], test_result=None, t_test_start=None,
             verdict="not_tested", rework_reason="not_running", sorted_to="rework_tray")
    sh = shift([m3], events=[ev(120.0, 3, "not_running", state="empty")],
               doors=[door(110.0, "TB", "close", True), door(121.0, "TB", "open", False),
                      door(131.0, "TB", "open", True), door(500.0, "TA", "open", False),
                      door(510.0, "TA", "open", True), door(600.0, "TA", "open", True)])
    only(counts(sh), f1_takeback_openings=1, f1_takeback_opened=1,
         f1_second_attempts_other=1, f1_second_attempts_other_opened=1,
         f2_takebacks_drawer=1, f2_takebacks_drawer_opened=1)


def test_f2_take_backs_at_a_drawer_only():
    """F2: a take_back after a close that failed (no latch: no F1) whose door would not open,
    at the drawer; a take_back at a lid tester is not counted."""
    m4 = mod(4, tester="TB", failures=["door_close", "door_open"], test_result=None,
             sorted_to=None, verdict=None, t_test_start=None)
    m5 = mod(5, tester="TA", failures=["not_running"], test_result=None, sorted_to="rework_tray",
             verdict="not_tested", rework_reason="not_running", t_test_start=None)
    sh = shift([m4, m5], events=[ev(200.0, 4, "door_close", tester="TB"),
                                 ev(230.0, 4, "door_open", tester="TB"),
                                 op(230.0, 4, "door would not open"),
                                 ev(300.0, 5, "not_running", state="empty")])
    only(counts(sh), f2_takebacks_drawer=1)


def test_f5_pick_second_tries():
    sh = shift([mod(1, picks=[{"try": 0, "held": False}, {"try": 1, "held": True}]),
                mod(2, picks=[{"try": 0, "held": False}, {"try": 1, "held": False}],
                    sorted_to=None, test_result=None)],
               events=[ev(10.0, 1, "pick"), ev(20.0, 2, "pick"), op(30.0, 2, "pick failed")])
    only(counts(sh), f5_second_picks=2, f5_second_picks_held=1)


def _not_seated(index: int, last_held: bool, **kw) -> dict:
    """Two insertions not seated, the unjam held, the final unload not, then F6's regrip."""
    return mod(index, inserts=[{"attempt": 0, "seated": False}, {"attempt": 1, "seated": False}],
               unloads=[{"t": 50.0, "held": True}, {"t": 80.0, "held": False},
                        {"t": 95.0, "held": last_held}],
               failures=["insert", "insert", "unload"], test_result=None, t_test_start=None,
               places=[], **({"sorted_to": None, "verdict": None} | kw))


def test_f6_second_final_unloads():
    """F6: the regrip's `unload` failure of a module that never seated; held then REWORK or
    fallen at the tray, or not held. Not counted: no second try after an unjam that did not
    hold, and take_out's regrip (a seated module)."""
    rework = _not_seated(1, True, sorted_to="rework_tray", verdict="not_tested",
                         rework_reason="not_seated")
    jammed = _not_seated(2, False)
    fallen = _not_seated(3, True, verdict="not_tested", rework_reason="not_seated")
    guard = mod(4, inserts=[{"attempt": 0, "seated": False}],
                unloads=[{"t": 50.0, "held": False}, {"t": 60.0, "held": False}],
                failures=["insert"], test_result=None, sorted_to=None, t_test_start=None)
    take_out = mod(5, unloads=[{"t": 500.0, "held": False}, {"t": 510.0, "held": True}],
                   failures=["unload"])
    events = [ev(t, k, "insert", attempt=a) for k in (1, 2, 3) for t, a in ((40.0, 0), (70.0, 1))]
    events += [ev(94.5, k, "unload") for k in (1, 2, 3)] + [
        op(110.0, 2, "jammed in the nest"), ev(120.0, 3, "sort_rework_tray"),
        op(120.0, 3, "fallen at the rework_tray"), ev(40.0, 4, "insert", attempt=0),
        op(70.0, 4, "jammed in the nest"), ev(509.0, 5, "unload")]
    only(counts(shift([rework, jammed, fallen, guard, take_out], events=events)),
         f6_second_unloads=3, f6_second_unloads_held=2, f6_held_rework=1, f6_held_fallen=1)


def test_fail_bin_knock_outs_by_when_they_were_found():
    """63eaaf9 at a later FAIL place's check (that place's end + 0.2 s) and at the shift's end
    with the bin at rest; c11875b after the settle; within shift_s's rounding: cannot be told;
    during the shift at no check: listed apart."""
    placed = mod(5, places=[{"where": "fail_bin", "t": 500.0, "s": 10.0, "ok": True}],
                 sorted_to="fail_bin", test_result="fail", verdict="fail")
    knocked = [mod(k, sorted_to=None, test_result="fail", verdict="fail",
                   failures=["sort_fail_bin"]) for k in (2, 6, 7, 8, 9)]
    events = []
    # (the last activity ends at 1000.0 and shift_s is 1000.0: the shift ended in 1000.0-1000.05)
    for k, t in ((2, 510.2), (6, 1000.0), (7, 1000.65), (8, 1000.05), (9, 700.0)):
        events += [ev(t, k, "sort_fail_bin", knocked_out=True),
                   op(t, k, "knocked out of the fail_bin")]
    only(counts(shift([placed, *knocked], events=events)), bin_ko_at_fail_place=1,
         bin_ko_end_at_rest=1, bin_ko_after_settle=1, bin_ko_ambiguous=1, bin_ko_unmatched=1)


def test_knocked_out_of_the_nest_by_path_and_tester():
    """f85f4ef at FAULT (test_result fault) and in take_back (not_running or door_close); the
    older guard: a take_out with no result."""
    mods = [mod(1, tester="TB", test_result="fault", sorted_to=None, verdict=None),
            mod(2, tester="TB", failures=["not_running"], test_result=None, sorted_to=None,
                verdict=None, t_test_start=None),
            mod(3, tester="TB", failures=["door_close"], test_result=None, sorted_to=None,
                verdict=None, t_test_start=None),
            mod(4, tester="TB", test_result=None, sorted_to=None, verdict=None)]
    events = [op(200.0 + k, k, "knocked out of the nest") for k in (1, 2, 3, 4)] + [
        ev(150.0, 2, "not_running", state="empty"), ev(160.0, 3, "door_close", tester="TB")]
    c, by_tester = fp.count_shift(shift(mods, events=events))
    assert {k: c[k] for k in fp.NEST_PATHS} == {"nest_ko_fault": 1, "nest_ko_takeback": 2,
                                                "nest_ko_no_result": 1}
    assert by_tester == Counter({("nest_ko_fault", "TB"): 1, ("nest_ko_takeback", "TB"): 2,
                                 ("nest_ko_no_result", "TB"): 1})


def test_no_key_turn_held_or_let_go():
    """906e2ac: held, then REWORK (not_seated) or fallen at the REWORK tray; let go, cleared
    "could not be turned to the slot"; an ordinary failed insertion is not counted."""
    base = {"test_result": None, "t_test_start": None, "failures": ["insert"]}
    nk = [{"attempt": 0, "seated": False, "no_key_turn": True}]
    mods = [mod(7, inserts=nk, sorted_to="rework_tray", verdict="not_tested",
                rework_reason="not_seated", **base),
            mod(8, inserts=nk, sorted_to=None, verdict=None, **base),
            mod(9, inserts=nk, sorted_to=None, verdict="not_tested", rework_reason="not_seated",
                **base),
            mod(10, inserts=[{"attempt": 0, "seated": False}, {"attempt": 1, "seated": True}],
                failures=["insert"])]
    events = [ev(50.0 + k, k, "insert", attempt=0, no_key_turn=True) for k in (7, 8, 9)] + [
        op(58.5, 8, "could not be turned to the slot"), ev(90.0, 9, "sort_rework_tray"),
        op(90.0, 9, "fallen at the rework_tray"), ev(60.0, 10, "insert", attempt=0)]
    only(counts(shift(mods, events=events)), nokey=3, nokey_held_rework=1,
         nokey_held_fallen=1, nokey_let_go=1)


# --------------------------------------------------------------------------- the directory
def result(name: str, kind: str = "final", commit: str = COMMIT, dirty=False, seeds=None,
           shifts=None) -> dict:
    seeds = seeds or (fp.FINAL_SEEDS if kind == "final" else fp.DEV_SEEDS[kind])
    return {"cell": {"name": name}, "git": {"commit": commit, "dirty": dirty}, "binding": True,
            "args": {"final_shift": kind == "final",
                     "scheduler": "svf" if kind == "final" else kind},
            "shifts": shifts or [shift(seed=s) for s in seeds]}


def write_stage(d: Path, kind: str = "final", outcome: str = "S") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for name in fp.cell_names(outcome):
        for k in (["final"] if kind == "final" else ["lw", "svf"]):
            (d / f"{name}_{k}.json").write_text(json.dumps(result(name, k)))
    return d


def run(d: Path, tmp_path: Path, outcome: str = "S") -> tuple[int, Path, Path]:
    js, md = tmp_path / "out.json", tmp_path / "out.md"
    return fp.main([str(d), "--outcome", outcome, "--json", str(js), "--md", str(md)]), js, md


def test_a_complete_final_stage_is_counted_and_headed_final(tmp_path, capsys):
    d = write_stage(tmp_path / "final")
    nk = mod(7, inserts=[{"attempt": 0, "seated": False, "no_key_turn": True}],
             sorted_to="rework_tray", verdict="not_tested", rework_reason="not_seated",
             test_result=None, failures=["insert"])
    shifts = [shift([nk], events=[ev(50.0, 7, "insert", attempt=0, no_key_turn=True)],
                    seed=2001)] + [shift(seed=s) for s in fp.FINAL_SEEDS[1:]]
    (d / "v42_seed0_final.json").write_text(json.dumps(result("v42_seed0", shifts=shifts)))
    (d / "report.json").write_text(json.dumps({"C1": {}}))        # (not a cell result)
    rc, js, md = run(d, tmp_path)
    assert rc == 0
    rep = json.loads(js.read_text())
    assert rep["header"].startswith("Final shifts 2001-2006, 13 cells (outcome S), at commit "
                                    + COMMIT)
    assert "DEVELOPMENT" not in rep["header"] and "NOT A RESULT" not in rep["header"]
    row = next(r for r in rep["rows"] if r["key"] == "nokey_held_rework")
    assert row["pooled"] == 1 and row["cells"]["v42_seed0"] == 1 and row["cells"]["fair"] == 0
    assert rep["shifts"] == {n: 6 for n in fp.cell_names("S")}
    assert rep["skipped"] == ["report.json"]
    text = md.read_text()
    assert text.splitlines()[2] == rep["header"] and text == capsys.readouterr().out[:-1]
    assert "| 906e2ac | ... held, then REWORK (`not_seated`) | 1 | 0 | 1 |" in text
    assert "## What the records cannot tell apart" in text


def test_a_development_stage_is_labelled_development_data(tmp_path):
    d = write_stage(tmp_path / "dev", "dev", outcome="L")
    rc, js, _ = run(d, tmp_path, outcome="L")
    rep = json.loads(js.read_text())
    assert rc == 0 and rep["stage"] == "development"
    assert rep["header"].startswith("DEVELOPMENT DATA, not a result") and COMMIT in rep["header"]
    assert rep["shifts"] == {n: 4 for n in fp.cell_names("L")} and len(rep["shifts"]) == 16


def _other_commit(d):
    p = d / "fair_final.json"
    p.write_text(json.dumps(result("fair", commit="f" * 40)))


def _missing(d):
    (d / "loo_place_seed2_final.json").unlink()


def _dirty(d):
    (d / "fair_final.json").write_text(json.dumps(result("fair", dirty=True)))


def _mixed(d):
    (d / "fair_final.json").write_text(json.dumps(result("fair", "svf")))


def _twice(d):
    (d / "fair_again.json").write_text(json.dumps(result("fair")))


def _corrupt(d):
    (d / "fair_final.json").write_text('{"cell": {"name": "fair"}, "shi')


def _seeds(d):
    (d / "fair_final.json").write_text(json.dumps(result("fair", seeds=[2001, 2002])))


def _not_of_outcome(d):
    (d / "loo_unload_seed0_final.json").write_text(json.dumps(result("loo_unload_seed0")))


@pytest.mark.parametrize("change, why", [
    (_other_commit, "different commits"), (_missing, "incomplete stage, no file for: "
                                                      "loo_place_seed2 (final)"),
    (_dirty, "not run from a clean tree"), (_mixed, "final and development files mixed"),
    (_twice, "two final results of fair"), (_corrupt, "does not parse"),
    (_seeds, "shifts [2001, 2002], not"), (_not_of_outcome, "not a cell of outcome S")])
def test_a_stage_is_refused_and_nothing_written(tmp_path, capsys, change, why):
    d = write_stage(tmp_path / "final")
    change(d)
    rc, js, md = run(d, tmp_path)
    out = capsys.readouterr().out
    assert rc == 2 and out.startswith("REFUSED") and why in out
    assert not js.exists() and not md.exists()


def test_a_synthetic_marker_makes_it_not_a_result(tmp_path):
    d = write_stage(tmp_path / "final")
    r = result("fair") | {"READERS242_SYNTHETIC": "injected"}
    (d / "fair_final.json").write_text(json.dumps(r))
    rc, js, _ = run(d, tmp_path)
    rep = json.loads(js.read_text())
    assert rc == 0 and rep["header"].startswith("NOT A RESULT (synthetic or stand-in markers")
    assert rep["markers"] == ["fair_final.json: key READERS242_SYNTHETIC"]


# --------------------------------------------------------------------------- the synthetic stage
@pytest.mark.skipif(not (SYNTH_DEV.is_dir() and (READERS / "new_paths.py").exists()),
                    reason="the readers242 SYNTHETIC stage is not on this machine")
def test_the_synthetic_stage_matches_the_scratch_counter(tmp_path):
    """A copy of the readers242 SYNTHETIC development stage (13 cells at 242ca0d, the new
    outcomes injected; never a result): every count the scratch counter makes (new_paths.py)
    is this script's too, cell by cell, and the injections' totals."""
    d = tmp_path / "dev"
    shutil.copytree(SYNTH_DEV, d)
    before = sorted(p.name for p in d.iterdir())
    rep = fp.count(fp.read_dir(d, "S"))
    assert sorted(p.name for p in d.iterdir()) == before             # (read only)
    assert rep["header"].startswith("NOT A RESULT") and "DEVELOPMENT DATA" in rep["header"]
    assert "242ca0d3665d97dbc6fe75238e0ae212823769c8" in rep["header"]
    spec = importlib.util.spec_from_file_location("readers242_new_paths",
                                                  READERS / "new_paths.py")
    np_ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(np_)
    theirs: dict = {}
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        x = np_.new_paths(r)
        t = theirs.setdefault(r["cell"]["name"], {"nk": Counter(), "nest": Counter(),
                                                  "tester": Counter(), "bin": Counter()})
        t["nk"].update(x["no_key_turn"])
        t["nest"].update(x["knocked_out_of_the_nest"])
        t["tester"].update(x["knocked_out_of_the_nest_by_tester"])
        t["bin"].update(x["fail_bin_knock_outs"])
    rows = {r["key"]: r["cells"] for r in rep["rows"]}
    nest = rep["nest_knock_outs_by_tester"]
    for cell, t in theirs.items():
        assert rows["nokey_held_rework"][cell] == t["nk"]["REWORK (not_seated)"], cell
        assert rows["nokey_let_go"][cell] == t["nk"][
            "cleared (could not be turned to the slot)"], cell
        assert rows["nokey"][cell] == sum(t["nk"].values()), cell
        assert rows["nest_ko_fault"][cell] == t["nest"]["take_out at FAULT"], cell
        assert rows["nest_ko_takeback"][cell] == t["nest"]["take_back (test not started)"], cell
        assert rows["nest_ko_no_result"][cell] == t["nest"]["take_out (DONE or no result)"], cell
        mine = Counter()
        for p in fp.NEST_PATHS:
            mine.update(nest[p]["cells"].get(cell, {}))
        assert mine == t["tester"], cell
        assert rows["bin_ko_after_settle"][cell] == t["bin"]["after the shift's end (settle)"]
        assert sum(rows[k][cell] for k in fp.KEYS if k.startswith("bin_ko_")) == sum(
            t["bin"].values()), cell
    pooled = {r["key"]: r["pooled"] for r in rep["rows"]}
    assert (pooled["nokey_held_rework"], pooled["nokey_let_go"], pooled["nest_ko_fault"],
            pooled["nest_ko_takeback"], pooled["bin_ko_after_settle"]) == (2, 2, 2, 2, 2)
    assert nest["nest_ko_fault"]["pooled"] == {"TB": 2}
    assert nest["nest_ko_takeback"]["pooled"] == {"TB": 2}
