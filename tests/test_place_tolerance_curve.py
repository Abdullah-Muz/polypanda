"""The tolerance-curve reading (probes/place_tolerance_curve.py; docs/future_place_tolerance.md
section 4, a reading for an unapproved proposal): the parts with no simulation."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tol():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("place_tolerance_curve")
    finally:
        sys.path.remove(str(ROOT / "probes"))


def _handoff():
    from polypanda.simulation.panda import TCP_OFFSET
    return {"rel_pos": [-0.0008, 0.00002, TCP_OFFSET - 0.0013],
            "weld": [0.0, 0.0, 0.0, -0.0006, 0.00002, TCP_OFFSET - 0.0012, 1.0, 0.0, 0.0, 0.0, 5.0],
            "belief_offset": [0.0001, 0.0, -0.0011], "belief_rib": 0.0, "i": 7}


def test_wilson(tol):
    lo, hi = tol.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = tol.wilson(78, 78)
    assert hi == 1.0 and lo == pytest.approx(0.9531, abs=1e-3)
    assert tol.wilson(0, 0) == (0.0, 1.0)


def test_grid(tol):
    pol, scr = tol.cells("policy"), tol.cells("script")
    assert pol[0] == {"model": "C", "axis": "x", "u_mm": 0.0}
    assert len(pol) == 9 + 5 + 8 and len(scr) == 9 + 5
    assert {c["model"] for c in scr} == {"I"}
    keys = [tol.cell_key(c) for c in pol]
    assert len(set(keys)) == len(keys) and "C_x-2.0" in keys and "I_x+4.0" in keys
    assert all(c["axis"] == "x" for c in tol.cells("policy", "x"))
    assert len(tol.cells("policy", "cell")) == 14 and len(tol.cells("script", "cell")) == 14
    assert tol.u_vector({"axis": "z", "u_mm": 4.0, "model": "C"}) == [0.0, 0.0, 4.0]
    xz = tol.cells("policy", "xz")
    assert len(xz) == 4 and {c["model"] for c in xz} == {"C"}
    assert tol.u_vector(xz[0]) == [-3.0, 0.0, -2.0] and tol.cell_key(xz[0]) == "C_x-3.0z-2.0"
    assert {c["model"] for c in tol.cells("script", "xz")} == {"I"}


def test_subset_is_fixed_stratified_and_dev_only(tol):
    data = json.loads((ROOT / "eval_sets" / "place_dev_v1.json").read_text())
    eps = data["episodes"]
    a, b = tol.subset(eps, 6), tol.subset(eps, 6)
    assert a == b and a == sorted(a) and len(set(a)) == 6 * 13
    groups = {}
    for i in a:
        groups.setdefault(tol.target_key(eps[i]), []).append(i)
    assert len(groups) == 13 and all(len(v) == 6 for v in groups.values())
    assert tol.subset(eps, 6, seed=1) != a
    with pytest.raises(ValueError):
        tol.subset(eps, 25)
    load_dev = importlib.import_module("evaluate_v42_dev_scripts").load_dev
    for held_out in ("place_final_v1", "place_stretch_v1"):
        with pytest.raises(ValueError):
            load_dev(held_out)


def test_handoff_models(tol):
    from polypanda.simulation.panda import TCP_OFFSET
    h = _handoff()
    hi = tol.pgr.CLAMP_X[1]
    # the cell's case, 3 mm along the pads: the module at belief + 3 mm, the belief clamped
    c = tol.handoff_for(h, {"model": "C", "axis": "x", "u_mm": 3.0}, "policy")
    assert c["rel_pos"][0] == pytest.approx(0.0001 + 0.003)
    assert c["belief_offset"][0] == pytest.approx(hi)
    assert c["belief_offset"][2] == pytest.approx(-0.0011)
    # no clamp: told the full offset
    i = tol.handoff_for(h, {"model": "I", "axis": "x", "u_mm": 3.0}, "policy")
    assert i["belief_offset"][0] == pytest.approx(0.0031)
    # the script under C is handed I's belief
    s = tol.handoff_for(h, {"model": "C", "axis": "x", "u_mm": 3.0}, "script")
    assert s["belief_offset"] == i["belief_offset"]
    # along the fingers: told (no clamp on z), module moved with its weld
    z = tol.handoff_for(h, {"model": "C", "axis": "z", "u_mm": -4.0}, "policy")
    assert z["rel_pos"][2] - TCP_OFFSET == pytest.approx(-0.0011 - 0.004)
    assert z["belief_offset"][2] == pytest.approx(-0.0051)
    assert z["weld"][5] - h["weld"][5] == pytest.approx(z["rel_pos"][2] - h["rel_pos"][2])
    # u = 0: the module where it is believed, the set's own error removed
    o = tol.handoff_for(h, {"model": "C", "axis": "x", "u_mm": 0.0}, "policy")
    assert o["rel_pos"][0] == pytest.approx(0.0001)
    assert o["belief_offset"][0] == pytest.approx(0.0001)


def test_summarize_runs(tol):
    rows = [{"success": s, "failure": None if s else "not_released", "where": w, "tester": t,
             "error_mm": [1.0, 0.0, 0.0], "belief_mm": [0.1, 0.0, -1.0]}
            for s, w, t in [(True, "pass_tray", "TA"), (False, "pass_tray", "TB"),
                            (True, "fail_bin", "TA")]]
    run = {"actor": "policy", "seed": 1,
           "cells": {"C_x+1.0": {"cell": {"model": "C", "axis": "x", "u_mm": 1.0},
                                 "rows": rows, "wall_s": 3}}}
    out = tol.summarize_runs([run])["policy_seed1"]["C_x+1.0"]
    assert out["all"]["k"] == 2 and out["all"]["n"] == 3
    assert out["by_where"]["pass_tray"]["k"] == 1 and out["by_tester"]["TA"]["k"] == 2
    assert out["failures"] == {"not_released": 1}
    np.testing.assert_allclose(out["error_mm_median"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(out["truth_mm_median"], [1.1, 0.0, -1.0])
