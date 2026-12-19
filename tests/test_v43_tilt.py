"""The descriptive tilt report (evaluation/v43_tilt.py; docs/v4_3_plan.md section 13, note of
2026-12-19), on hand-made fixture records only: no simulation, nothing here is a result."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v43_tilt as vt

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "data" / "v43_physics"


def ins(seated: bool, failure: str | None = None, **kw) -> dict:
    return {"attempt": 0, "seated": seated, "s": 6.0,
            "skill": {"seated": seated, "failure": failure}, **kw}


def unl(tester: str, t: float, held: bool, tilt: float) -> dict:
    return {"tester": tester, "pull": "compliant", "t": t, "s": 5.0, "peak_force": 8.0,
            "peak_force_50ms": 3.0, "held": held, "tilt_deg": tilt}


def mod(i: int, inserts, unloads, sorted_to=None, judged=False) -> dict:
    return {"index": i, "inserts": inserts, "unloads": unloads, "sorted_to": sorted_to,
            "judged": judged}


def unjam(i: int, tester: str, t: float) -> dict:
    return {"t0": t, "t1": t + 5.0, "what": "unjam", "tester": tester, "module": i}


def shift(seed: int = 100) -> dict:
    """One shift with every case of the two readings."""
    modules = [
        # 0: unjam held upright, the second insertion seats, later tested and judged
        mod(0, [ins(False, "not_released"), ins(True)],
            [unl("TA", 10.0, True, 2.0), unl("TA", 100.0, True, 0.5)], "pass_tray", True),
        # 1: unjam held at 17.4 deg, second fails; serve's unload not held (57 deg in the
        #    nest), F6's try not held either: an operator
        mod(1, [ins(False, "damage"), ins(False, "not_released")],
            [unl("TB", 20.0, True, 17.4), unl("TB", 40.0, False, 57.1),
             unl("TB", 48.0, False, 60.0)]),
        # 2: unjam not held (70 deg in the nest); serve's extra unload holds; REWORK
        mod(2, [ins(False, "not_released")],
            [unl("TC", 30.0, False, 70.0), unl("TC", 36.0, True, 18.9)], "rework_tray"),
        # 3: unjam held at 86.7 deg; the next attempt has no wrist turn: an operator
        mod(3, [ins(False, "not_released"), ins(False, None, no_key_turn=True)],
            [unl("TA", 50.0, True, 86.7)]),
        # 4: no unjam; take_out's unload not held (12 deg in the nest), the regrip holds
        mod(4, [ins(True)], [unl("TB", 200.0, False, 12.0), unl("TB", 206.0, True, 3.0)],
            "fail_bin", True),
        # 5: unjam held at exactly 5 deg; the attempts ran out (no next insertion record)
        mod(5, [ins(False, "damage")], [unl("TC", 60.0, True, 5.0)], "rework_tray"),
        # 6: F6 after an unjam held upright, the module tipped exactly 45 deg in the nest; held
        mod(6, [ins(False, "not_released"), ins(False, "not_released")],
            [unl("TA", 70.0, True, 1.0), unl("TA", 110.0, False, 45.0),
             unl("TA", 118.0, True, 20.0)], "rework_tray"),
    ]
    acts = [unjam(0, "TA", 10.0), unjam(1, "TB", 20.0), unjam(2, "TC", 30.0),
            unjam(3, "TA", 50.0), unjam(5, "TC", 60.0), unjam(6, "TA", 70.0),
            {"t0": 200.0, "t1": 205.0, "what": "unload", "tester": "TB", "module": 4}]
    events = [{"t": 60.0, "stage": "operator", "why": "jammed in the nest", "module": 1},
              {"t": 70.0, "stage": "operator", "why": "no wrist turn", "module": 3}]
    return {"config": {"seed": seed}, "modules": modules, "activities": acts, "events": events}


def cell(*seeds) -> dict:
    return {"shifts": [shift(s) for s in seeds or (100,)]}


def test_the_bins_and_their_edges():
    assert [vt.bin_of(x) for x in (0.0, 4.99, 5.0, 44.99, 45.0, 90.0)] == [
        "<5", "<5", "5-45", "5-45", ">=45", ">=45"]
    assert [vt.bin_of(x, vt.NEST_BINS) for x in (0.0, 44.99, 45.0, 89.4)] == [
        "<45", "<45", ">=45", ">=45"]
    with pytest.raises(ValueError):
        vt.bin_of(-1.0)


def test_reading_i_the_insertion_after_an_unjam_by_the_held_tilt():
    uj, _, problems = vt.cases("allrl_seed0", cell())
    assert problems == []
    by = {r["module"]: r for r in uj}
    assert sorted(by) == [0, 1, 2, 3, 5, 6]          # module 4 had no unjam
    assert (by[0]["bin"], by[0]["next_insertion"], by[0]["end"]) == ("<5", "seated", "judged")
    assert (by[1]["bin"], by[1]["next_insertion"], by[1]["failure"], by[1]["end"]) == (
        "5-45", "not_seated", "not_released", "operator")
    assert by[2]["held"] is False and by[2]["bin"] is None
    assert (by[3]["bin"], by[3]["failure"], by[3]["end"]) == (">=45", "no_key_turn", "operator")
    assert (by[5]["bin"], by[5]["next_insertion"], by[5]["end"]) == ("5-45", "none", "rework")
    t = vt.table_i(uj)
    assert t["unjams"] == 6 and t["not_held"] == 1
    assert t["bins"]["<5"] == {"n": 2, "seated": 1, "not_seated": 1, "none": 0,
                               "failures": {"not_released": 1},
                               "end": {"judged": 1, "rework": 1}}
    assert t["bins"]["5-45"] == {"n": 2, "seated": 0, "not_seated": 1, "none": 1,
                                 "failures": {"not_released": 1},
                                 "end": {"operator": 1, "rework": 1}}
    assert t["bins"][">=45"]["n"] == 1 and t["bins"][">=45"]["failures"] == {"no_key_turn": 1}


def test_reading_ii_the_extra_unloads_by_the_tilt_in_the_nest():
    _, ex, _ = vt.cases("v42_seed1", cell())
    by = {r["module"]: r for r in ex}
    assert sorted(by) == [1, 2, 4, 6]       # serve's unload after an unjam that held is not one
    assert (by[2]["kind"], by[2]["bin"], by[2]["nest_tilt_deg"], by[2]["held"]) == (
        "after_unjam", ">=45", 70.0, True)
    assert (by[1]["kind"], by[1]["bin"], by[1]["held"], by[1]["end"]) == (
        "f6", ">=45", False, "operator")
    assert (by[6]["kind"], by[6]["bin"], by[6]["held"]) == ("f6", ">=45", True)
    assert (by[4]["kind"], by[4]["bin"], by[4]["held"]) == ("other", "<45", True)
    t = vt.table_ii(ex)
    assert t["f6"][">=45"] == {"n": 2, "held": 1, "not_held": 1,
                               "end": {"operator": 1, "rework": 1}}
    assert t["after_unjam"][">=45"]["held"] == 1 and t["after_unjam"]["<45"]["n"] == 0
    assert t["other"]["<45"] == {"n": 1, "held": 1, "not_held": 0, "end": {"judged": 1}}


def test_a_module_tested_after_its_second_insertion_seated_has_no_f6():
    sh = shift()
    m = sh["modules"][0]               # unjam held, seated, then take_out fails and regrips
    m["unloads"] += [unl("TA", 150.0, False, 30.0), unl("TA", 156.0, True, 1.0)]
    _, ex, _ = vt.cases("fair", {"shifts": [sh]})
    assert [r["kind"] for r in ex if r["module"] == 0] == ["other"]


def test_per_cell_pooled_and_distinct():
    cells = {"v42_seed0": cell(100, 101), "allrl_seed0": cell(100), "fair": cell(101)}
    rep = vt.report(cells, dev=True)
    assert rep["shifts"] == "development" and "no bar" in rep["note"]
    i = rep["second_insertion_by_held_tilt"]
    assert set(i["per_cell"]) == set(cells)
    assert i["per_cell"]["v42_seed0"]["unjams"] == 12 and i["per_cell"]["fair"]["unjams"] == 6
    assert i["pooled"]["unjams"] == 24
    assert i["pooled_distinct"]["unjams"] == 12      # the same events in shifts 100 and 101
    ii = rep["extra_unloads_by_nest_tilt"]
    assert ii["pooled"]["f6"][">=45"]["n"] == 8 and ii["pooled_distinct"]["f6"][">=45"]["n"] == 4
    assert vt.report(cells, dev=False)["shifts"] == "final"
    json.dumps(rep)                                   # (written into the report's JSON)


def test_an_unmatched_unjam_is_listed_and_skipped():
    sh = shift()
    sh["activities"].append(unjam(4, "TB", 999.0))
    rep = vt.report({"fair": {"shifts": [sh]}}, dev=True)
    assert len(rep["problems"]) == 1 and "module 4" in rep["problems"][0]
    assert rep["second_insertion_by_held_tilt"]["pooled"]["unjams"] == 6


def test_the_markdown_is_labelled_descriptive():
    md = "\n".join(vt.markdown(vt.report({"v42_seed0": cell(), "allrl_seed0": cell()}, True)))
    assert "descriptive only" in md and "no bar" in md and "never as a result" in md
    assert "| pooled, distinct | 1 of 2 | 0 of 2 (1 none) | 0 of 1 | 1 |" in md
    assert "| pooled | f6 | 0 of 0 | 2 of 4 |" in md


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod_ = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod_)
    return mod_


def test_the_physics_report_carries_it_beside_the_checks(tmp_path):
    r = _script("v43_physics_report")
    files = [str(FIX / f"{c}.json") for c in ("fair", "v42_seed0", "allrl_seed0")]
    out, md = tmp_path / "rep.json", tmp_path / "rep.md"
    assert r.main(["--dev", "--files", *files, "--json", str(out), "--md", str(md)]) == 0
    rep = json.loads(out.read_text())
    block = rep["tilt_descriptive"]
    assert block["shifts"] == "development" and block["problems"] == []
    assert set(block["second_insertion_by_held_tilt"]["per_cell"]) == {
        "fair", "v42_seed0", "allrl_seed0"}
    assert "Tilt after a failed insertion (development shifts" in md.read_text()
    # the same cells with a tilted unjam added: C1, C2 and C6 do not move
    base = {k: rep[k] for k in ("C1", "C2", "C6")}
    cells, _ = r.load_cells(files=[Path(f) for f in files])
    cells = copy.deepcopy(cells)
    sh = cells["allrl_seed0"]["shifts"][0]
    m = sh["modules"][0]
    m["unloads"].insert(0, unl("TA", 1.0, True, 30.0))
    sh["activities"].append(unjam(m["index"], "TA", 1.0))
    rep2 = r.report(cells, r.read_bars(), dev=True)
    assert json.loads(json.dumps({k: rep2[k] for k in ("C1", "C2", "C6")}, default=str)) == base
    assert rep2["tilt_descriptive"]["second_insertion_by_held_tilt"]["per_cell"][
        "allrl_seed0"]["bins"]["5-45"]["n"] == 1
