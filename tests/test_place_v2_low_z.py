"""v4.4 tooling: the place v2 pilot's low-z probe (probes/place_v2_low_z.py), its parameters and
its record against the pilot gate's reader (polypanda.evaluation.v44_gates.read_pilot), on
synthetic rows only (no physics; no reserved seed is run)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_gates as g

ROOT = Path(__file__).resolve().parents[1]
THROWAWAY = 553500


@pytest.fixture(scope="module")
def lz():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("place_v2_low_z")
    finally:
        sys.path.remove(str(ROOT / "probes"))


def _cells():
    return [{"timesteps": t, "cells": {"fail_bin": "19/19", "pass_tray": "30/30",
                                       "rework_tray": "11/11"}}
            for t in range(50_000, 1_000_001, 50_000)]


def _flipped():
    return {"meta": {"seed0": 782150, "which": "final", "deterministic": True,
                     "where": "fail_bin", "flipped": True},
            "rows": [{"i": i, "success": True, "where": "fail_bin"} for i in range(24)]}


def _low_z(lz, k_ok: int, seed0: int = 782000, rehearsal: bool = False) -> dict:
    rows = [{"i": i, "success": i < k_ok, "realized_mm": [0.02, 0.0, -4.0]} for i in range(100)]
    return {"meta": lz.meta(seed0, 100, rehearsal, "runs/x@final"), "rows": rows}


def test_the_parameters_are_the_gates(lz):
    assert (lz.SEED0, lz.N) == (g.LOW_Z["seed0"], g.LOW_Z["n"])
    assert (lz.Z_MM, lz.X_MM) == (g.LOW_Z["z_mm"], g.LOW_Z["x_mm"])
    assert lz.PAD_CORRECTION_MM == g.PAD_CORRECTION_MM
    assert lz.OWN == (782000, 782099)


def test_the_record_feeds_the_pilot_gate(lz):
    r = g.read_pilot(_cells(), _flipped(), _low_z(lz, 95))
    assert r["problems"] == [] and r["verdict"] == "GO"
    assert r["item2_low_z"]["holds"] and r["item2_low_z"]["success"] == "95/100"
    assert r["item2_low_z"]["realized_by_sign"]["z"]["negative"] == 100
    r = g.read_pilot(_cells(), _flipped(), _low_z(lz, 94))
    assert r["problems"] == [] and r["verdict"] == "NO-GO" and not r["item2_low_z"]["holds"]


def test_a_rehearsal_record_is_refused_by_the_gate(lz):
    r = g.read_pilot(_cells(), _flipped(), _low_z(lz, 100, THROWAWAY, rehearsal=True))
    assert r["verdict"] == "INCOMPLETE" and any("seed0" in p for p in r["problems"])


def test_seed_refusals(lz):
    assert lz.seed_problems(782000, 100, rehearsal=False) == []
    assert lz.seed_problems(782000, 5, rehearsal=False)
    assert lz.seed_problems(THROWAWAY, 5, rehearsal=True) == []
    for bad in (782000, 782095, 780000, 790000, 730000):
        assert lz.seed_problems(bad, 5, rehearsal=True), bad
    assert lz.seed_problems(THROWAWAY, 0, rehearsal=True)
    assert lz.seed_problems(THROWAWAY, 101, rehearsal=True)


def test_the_hand_off_model_I_then_C2(lz):
    from polypanda.control.sensing import InHand
    from polypanda.simulation.panda import TCP_OFFSET
    # the module 0.9 mm along x off where its weld holds it (as the pool's usual hand-offs)
    h = {"rel_pos": [0.0003 - 0.0009, 0.00002, TCP_OFFSET - 0.0010],
         "weld": [0.0, 0.0, 0.0, 0.0003, 0.00002, TCP_OFFSET - 0.0010, 1.0, 0.0, 0.0, 0.0, 5.0],
         "belief_offset": [0.0002, 0.00001, -0.0012], "belief_rib": 0.0}

    def clip_x(b):                                       # C2's x clip, a stand-in range
        o = np.array(b.offset, float)
        o[0] = np.clip(o[0], -1e-4, 1e-4)
        return InHand(o, b.rib)

    moved, handed = lz.handed_handoff(h, clip_x)
    # model I: the belief is the intended place, the episode's belief plus (0, -4) mm, y 0
    assert np.allclose(moved["belief_offset"], [0.0002, 0.0, -0.0052])
    # the module put at the belief plus u, x less its own weld gap (0.9 mm), which the settle
    # returns: the weld holds it at the belief plus u
    assert moved["rel_pos"][2] - TCP_OFFSET == pytest.approx(-0.0052)
    assert moved["rel_pos"][0] == pytest.approx(0.0002 - 0.0009)
    assert moved["weld"][3] == pytest.approx(0.0002)
    # C2: x clipped in the handed belief; z (the interlock's) unclipped
    assert np.allclose(handed["belief_offset"], [0.0001, 0.0, -0.0052])
    assert handed["rel_pos"] == moved["rel_pos"]


def test_the_real_probe_refuses_a_candidate(lz, tmp_path, capsys):
    cand = tmp_path / "prereg.md"
    cand.write_text("# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n")
    assert lz.main(["runs/x", "--prereg", str(cand), "--out", str(tmp_path / "o.json")]) == 2
    assert "REFUSE" in capsys.readouterr().out
    assert lz.main(["runs/x", "--seed0", str(THROWAWAY), "--out", str(tmp_path / "o.json")]) == 2
    assert lz.main(["runs/x", "--rehearsal", "--out", str(tmp_path / "o.json")]) == 2
    assert not (tmp_path / "o.json").exists()
