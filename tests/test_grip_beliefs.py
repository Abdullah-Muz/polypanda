"""The cell's in-hand belief at learned grips (docs/v4_2_cell.md section 11, 2026-12-10): a
learned unload's or pick's grip records the belief a scripted grasp records, from the same
information; no belief from an earlier grasp survives a grip; the place is handed the recorded
belief, not the module's true place."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.cell_actors import PolicyPick, PolicyPlace, PolicyUnload
from polypanda.control.sensing import InHand, in_hand_from_grasp, in_hand_truth
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.environments.cell_pick import CellPickConfig, ScriptedPickPolicy
from polypanda.environments.cell_unload import CellUnloadConfig, ScriptedUnloadPolicy
from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers


def _cell():
    return TestCell.build(cell_config(cycle_s=12.0, dressing=False,
                                      testers=planned_testers(12.0)))


def _instrument(ctl, actor):
    """Log every `grasped` (the belief recorded, and whether a learned actor's aim was
    registered), the camera estimate each learned grip was handed, and at the place slot the
    belief the cell holds and the module's true place."""
    log = {"grasped": [], "seen": [], "place": []}
    grasped, run_slot, gripping = ctl.grasped, ctl.run_slot, actor.gripping

    def logged_grasped(cube, centre, faces):
        expect = in_hand_from_grasp(ctl, centre, faces)       # the scripted grasp's rule, now
        grasped(cube, centre, faces)
        log["grasped"].append({"body": cube.body, "learned": cube.body in ctl.grip_aims,
                               "centre": np.array(centre, dtype=float), "faces": float(faces),
                               "belief": ctl.in_hand[cube.body], "expect": expect})

    def logged_gripping(c, part, seen):
        log["seen"].append((part.body, seen))
        return gripping(c, part, seen)

    def logged_run_slot(slot, **job):
        if slot == "place":
            part = job["part"]
            log["place"].append({"belief": ctl.belief_in_hand(part),
                                 "truth": in_hand_truth(ctl, part)})
        return run_slot(slot, **job)

    ctl.grasped, ctl.run_slot, actor.gripping = logged_grasped, logged_run_slot, logged_gripping
    return log


def _shift(ctl):
    try:
        ctl.run_shift([ModuleTruth("one", True)], seed=0)
    except Exception as exc:  # noqa: BLE001
        if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
            pytest.skip(f"no offscreen renderer: {exc}")
        raise


def test_a_grip_drops_an_earlier_belief_and_a_learned_one_records_its_own():
    cell = _cell()
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic")
        cube = cell.cubes[0]
        stale = InHand(np.array([0.009, 0.0, 0.009]), 0.0)
        # a grip with no learned aim (e.g. a scripted recovery grip that records none): the
        # old belief is gone
        ctl.in_hand[cube.body] = stale
        ctl._on_attach(cube)
        assert cube.body not in ctl.in_hand
        # a learned grip: the old belief dropped as the actor starts, its own recorded at the
        # grip, by the scripted grasp's rule and information (centre, faces' yaw)
        seen = (np.asarray(cell.data.xpos[cube.body]) + [0.001, -0.002, 0.0], 0.3)
        ctl.in_hand[cube.body] = stale
        with ctl.grip_aim(cube, lambda: seen):
            assert cube.body not in ctl.in_hand
            ctl._on_attach(cube)
            got = ctl.in_hand[cube.body]
        want = in_hand_from_grasp(ctl, seen[0], seen[1])
        np.testing.assert_array_equal(got.offset, want.offset)
        assert got.rib == want.rib and cube.body not in ctl.grip_aims
        # the cell's every verified grip goes through it
        assert cell.on_attach == ctl._on_attach
    finally:
        cell.close()


def test_a_learned_unload_records_the_scripted_grasps_belief_and_the_place_gets_it():
    """PolicyUnload in the unload slot (the env's scripted unload as its policy), realistic
    sensing, one module: the scripted pick records a belief first (the stale one to be); the
    learned unload's grip records its own from the camera estimate the slot handed it, by the
    scripted grasp's rule at that moment; the place slot sees that belief, not the pick's, not
    the module's true place."""
    cfg = CellUnloadConfig(fast_scripts=True).for_evaluation()
    actor = PolicyUnload("run:scripted_unload", act=ScriptedUnloadPolicy(cfg), config=cfg)
    cell = _cell()
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), fast_scripts=True,
                                 check_contracts=True, slots={"unload": actor})
        log = _instrument(ctl, actor)
        _shift(ctl)
        rec = ctl.records[0]
        assert rec.unloads[-1]["held"] and rec.unloads[-1]["skill"]["success"]
        pick = [g for g in log["grasped"] if not g["learned"]]
        learned = [g for g in log["grasped"] if g["learned"]]
        assert pick and learned, log["grasped"]
        body, seen = log["seen"][-1]
        assert seen is not None                       # (realistic: the cell's camera estimate)
        g = learned[-1]
        assert g["body"] == body
        np.testing.assert_array_equal(g["centre"], np.asarray(seen[0], dtype=float))
        assert g["faces"] == float(seen[1])
        np.testing.assert_array_equal(g["belief"].offset, g["expect"].offset)
        assert g["belief"].rib == g["expect"].rib
        assert log["place"], "no place"
        p = log["place"][-1]
        assert p["belief"] is g["belief"]              # the unload grip's, kept to the place
        assert p["belief"] is not pick[-1]["belief"]   # not the pick's (stale)
        assert np.abs(p["belief"].offset - p["truth"].offset).max() > 1e-5   # not the truth
    finally:
        cell.close()


def test_a_learned_pick_records_the_scripted_grasps_belief():
    cfg = CellPickConfig()
    actor = PolicyPick("run:scripted_pick", act=ScriptedPickPolicy(cfg), config=cfg)
    cell = _cell()
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), check_contracts=True,
                                 slots={"pick": actor})
        log = _instrument(ctl, actor)
        _shift(ctl)
        assert ctl.records[0].picks[0]["held"]
        learned = [g for g in log["grasped"] if g["learned"]]
        assert learned, log["grasped"]
        body, seen = log["seen"][0]
        g = learned[0]
        assert g["body"] == body and seen is not None
        np.testing.assert_array_equal(g["centre"], np.asarray(seen[0], dtype=float))
        assert g["faces"] == float(seen[1])
        np.testing.assert_array_equal(g["belief"].offset, g["expect"].offset)
    finally:
        cell.close()


def test_the_learned_place_is_handed_the_cells_belief():
    """PolicyPlace's hand-over passes the cell's recorded belief (not None, which would make
    the place env take the module's true place). (2026-12-10: its x inside the place's input
    clamp, docs/v4_2_cell.md section 14; outside it: tests/test_place_clamp.py.)"""
    belief = InHand(np.array([0.0001, 0.0, -0.002]), 0.0)
    got = {}

    class Env:
        def begin_live(self, **kw):
            got.update(kw)
            return np.zeros(1)

    ctl = SimpleNamespace(belief_in_hand=lambda part: belief, q_cmd=np.zeros(7), grip=0.0)
    actor = PolicyPlace("run:standin", act=lambda obs: obs, config=object(),
                        env_factory=lambda cfg, c: Env())
    actor.begin(Env(), ctl, seed=0, part="p", target={"where": "pass_tray"})
    assert got["belief"] is belief
