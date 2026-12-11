"""The learned place's input clamp (docs/v4_2_cell.md section 14, approved 2026-12-10; model C
of section 13): PolicyPlace hands its env the cell's in-hand belief with x (along the pads)
clipped to its training pool's range; inside it, the belief itself; the scripted place never
goes through it."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control import cell_actors as ca
from polypanda.control.sensing import InHand

ROOT = Path(__file__).resolve().parents[1]


class _Env:
    def __init__(self, got: dict) -> None:
        self.got = got

    def begin_live(self, **kw):
        self.got.update(kw)
        return np.zeros(1)


def _handed(belief):
    got: dict = {}
    ctl = SimpleNamespace(belief_in_hand=lambda part: belief, q_cmd=np.zeros(7), grip=0.0)
    actor = ca.PolicyPlace("run:standin", act=lambda obs: obs, config=object(),
                           env_factory=lambda cfg, c: _Env(got))
    actor.begin(_Env(got), ctl, seed=0, part="p", target={"where": "pass_tray"})
    return got["belief"]


def test_the_range_is_section_13s_from_the_pool_itself():
    lo, hi = ca.place_clamp_range()
    assert lo < 0.0 < hi
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        gap = importlib.import_module("place_gap_replay")
    finally:
        sys.path.remove(str(ROOT / "probes"))
    assert (lo, hi) == gap.CLAMP_X and gap.CLAMP_POOL == ca.PLACE_CLAMP_POOL
    # every locked place seed was trained on that pool (its run's env_config names it), and its
    # actor reads it from there
    import yaml
    for s in (0, 1, 2):
        run = Path("runs") / f"cell_place_r2_seed{s}"
        if (ROOT / run / "env_config.yaml").exists():
            cfg = yaml.safe_load((ROOT / run / "env_config.yaml").read_text())
            assert cfg["variation"]["handoff_pool"] == ca.PLACE_CLAMP_POOL
            actor = ca.PolicyPlace(f"run:{ROOT / run}@final", act=lambda o: o)
            assert actor.training_pool() == ca.PLACE_CLAMP_POOL


def test_inside_the_range_the_clamp_is_an_exact_no_op():
    lo, hi = ca.place_clamp_range()
    for x in (lo, hi, 0.0, 0.5 * (lo + hi), 1e-5):
        b = InHand(np.array([x, 0.0, -0.0012]), np.pi / 2)
        assert _handed(b) is b
    assert _handed(None) is None


def test_outside_the_range_x_is_clipped_to_the_bound_and_nothing_else_changes():
    lo, hi = ca.place_clamp_range()
    for x, bound in ((0.004, hi), (-0.004, lo), (hi + 1e-9, hi), (lo - 1e-9, lo)):
        offset = np.array([x, 0.0003, 0.0047])
        b = InHand(offset.copy(), np.pi)
        got = _handed(b)
        assert got is not b and got.offset[0] == bound
        assert got.offset[1] == offset[1] and got.offset[2] == offset[2] and got.rib == b.rib
        np.testing.assert_array_equal(b.offset, offset)        # the cell's belief untouched


def test_a_scripted_place_shift_never_goes_through_the_clamp(monkeypatch):
    """The scripted place (every cell's script, and v4.1's) is not a PolicyPlace: a realistic
    one-module shift runs with the clamp made to fail if called. (Its bit-for-bit equality is the
    golden shifts': tests/test_cell_actors.py, tests/test_fast_scripts.py and the fair shift of
    tests/test_cell_watches.py, unchanged.)"""
    from polypanda.control.speed_limit import SpeedLimitConfig
    from polypanda.control.test_cell import TestCellController
    from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers

    def boom(*a, **k):
        raise AssertionError("the clamp was called by a scripted place")

    monkeypatch.setattr(ca.PolicyPlace, "clamp_belief", boom)
    monkeypatch.setattr(ca, "place_clamp_range", boom)
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False,
                                      testers=planned_testers(12.0)))
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), fast_scripts=True,
                                 check_contracts=True)
        try:
            ctl.run_shift([ModuleTruth("one", True)], seed=0)
        except Exception as exc:  # noqa: BLE001
            if "renderer" in repr(exc).lower() or " gl" in repr(exc).lower():
                pytest.skip(f"no offscreen renderer: {exc}")
            raise
        assert ctl.records[0].places, "no place"
    finally:
        cell.close()
