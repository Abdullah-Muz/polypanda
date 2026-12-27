"""The cell's in-hand belief at learned grips (docs/v4_2_cell.md section 11, 2026-12-10): a
learned unload's or pick's grip records the belief a scripted grasp records, from the same
information; no belief from an earlier grasp survives a grip; the place is handed the recorded
belief, not the module's true place."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.cell_actors import PolicyPick, PolicyPlace, PolicyUnload
from polypanda.control.sensing import InHand, in_hand_from_grasp, in_hand_truth
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.environments.cell_pick import OBS_SLICES, CellPickConfig, ScriptedPickPolicy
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

    def logged_grasped(cube, centre, faces, tcp_pose=None):
        # the scripted grasp's rule, from the pose a learned pick's env gives (None: now)
        expect = in_hand_from_grasp(ctl, centre, faces, tcp_pose)
        grasped(cube, centre, faces, tcp_pose)
        log["grasped"].append({"body": cube.body, "learned": cube.body in ctl.grip_aims,
                               "centre": np.array(centre, dtype=float), "faces": float(faces),
                               "belief": ctl.in_hand[cube.body], "expect": expect,
                               "tcp_pose": tcp_pose, "truth": in_hand_truth(ctl, cube),
                               "tcp_now": ctl.d.site_xpos[ctl.arm.tcp_site].copy()})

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


def test_a_learned_grips_belief_is_seen_from_the_pose_its_env_gives():
    """(2026-12-22) A learned grip's belief is recorded at the attach, at the end of the 0.6 s
    grasp cycle, but its policy acts on every step of the cycle and may carry the module on:
    the belief is the aim seen from the env's `grip_tcp_pose`, not from where the hand has
    carried the module since."""
    cell = _cell()
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic")
        cube = cell.cubes[0]
        d = cell.data
        tcp = d.site_xpos[ctl.arm.tcp_site].copy()
        R = d.site_xmat[ctl.arm.tcp_site].reshape(3, 3).copy()
        start = (tcp + np.array([0.006, -0.004, -0.005]), R)   # the pose the env gives
        seen = (start[0] + R @ np.array([0.002, 0.0, 0.004]), 0.3)
        with ctl.grip_aim(cube, lambda: (seen[0], seen[1], start)):
            ctl._on_attach(cube)
            got = ctl.in_hand[cube.body]
        np.testing.assert_allclose(got.offset, [0.002, 0.0, 0.004], atol=1e-12)
        now = in_hand_from_grasp(ctl, seen[0], seen[1])         # (the old rule: the TCP now)
        assert np.abs(now.offset - got.offset).max() > 0.004
        # an aim without a pose (a 2-tuple, as before): the TCP now
        with ctl.grip_aim(cube, lambda: seen):
            ctl._on_attach(cube)
            np.testing.assert_array_equal(ctl.in_hand[cube.body].offset, now.offset)
    finally:
        cell.close()


def test_the_chain_probe_passes_on_the_pose_a_learned_grip_gives(monkeypatch, tmp_path):
    """probes/c7_place_pocket4.py `chain` replaces TestCellController.grasped for its shift: a
    learned grip hands it the pose too (`_on_attach`), and the belief is the one the cell alone
    would record. No simulator: the shift is a stand-in making one learned grip, with a pose and
    then with none (an unload's)."""
    from polypanda.control import sensing
    from polypanda.evaluation import test_cell as shift
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "probes"))
    monkeypatch.setattr(sys, "path", list(sys.path))     # (the probe adds scripts/ to it)
    probe = importlib.import_module("c7_place_pocket4")
    original = TestCellController.grasped
    cube = SimpleNamespace(body=0)
    R = np.diag([1.0, -1.0, -1.0])                       # the hand pointing down
    now, start = np.array([0.5, 0.1, 0.30]), np.array([0.49, 0.1, 0.28])
    centre = start + R @ np.array([0.002, 0.0, 0.004])
    beliefs = []

    def run_shift(**kw):
        ctl = TestCellController.__new__(TestCellController)
        ctl.in_hand, ctl.grip_aims = {}, {}
        ctl.arm = SimpleNamespace(tcp_site=0)
        ctl.d = SimpleNamespace(site_xpos=now[None], site_xmat=R.reshape(1, 9), qpos=np.zeros(1),
                                time=0.0)
        ctl.cell = SimpleNamespace(module_of=lambda c: 3, rail=SimpleNamespace(joint_qpos=0))
        for pose in ((start, R), None):
            with ctl.grip_aim(cube, lambda pose=pose: (centre, 0.3, pose)):
                ctl._on_attach(cube)
                beliefs.append(ctl.in_hand[cube.body].offset)
        return {"doors": []}

    monkeypatch.setattr(shift, "run_shift", run_shift)
    monkeypatch.setattr(sensing, "in_hand_truth", lambda ctl, part: InHand(np.zeros(3), 0.0))
    monkeypatch.setattr(probe.vc, "resolve", lambda *a, **k: None)
    monkeypatch.setattr(probe.vc, "run_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(probe.vc, "build_kwargs", lambda kw: kw)
    out = tmp_path / "chain.json"
    probe.chain(SimpleNamespace(cell="standin", n=1, seed=0, visit_times=None, out=out))
    np.testing.assert_allclose(beliefs[0], [0.002, 0.0, 0.004], atol=1e-12)   # from the pose
    np.testing.assert_allclose(beliefs[1], R.T @ (centre - now), atol=1e-12)  # the TCP now
    log = json.loads(out.read_text())["log"]
    assert [(e["event"], e["module"]) for e in log] == [("grasped", 3)] * 2
    assert log[0]["belief_err_mm"] == [-2.0, 0.0, -4.0]
    assert TestCellController.grasped is original


class _LiftWhileClosing(ScriptedPickPolicy):
    """The cell's scripted pick, but in the last steps of its grasp cycle it raises the hand
    (as a learned pick may: it acts on every step while the fingers close)."""

    def __call__(self, obs):
        a = super().__call__(obs)
        if self.phase == "grip" and self.k >= 6 or self.phase == "lift" and self.k == 0:
            a = a.copy()
            a[2] = 0.4                                  # 4 mm up per step
        return a


class _CloseOnTheWayDown(ScriptedPickPolicy):
    """The cell's scripted pick down to 14 mm over the grasp height, then the locked learned
    picks' habit (measured on development shifts, 2026-12-22): the fingers close while the hand
    is still coming down, and the hand carries the module along the pads and up before the grasp
    assist engages."""

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float64)
        if obs[OBS_SLICES["time"]][0] == 0.0:
            self.closing = None
        a = super().__call__(obs)
        if self.closing is None and self.phase == "descend" and obs[OBS_SLICES["tcp"]][2] < 0.014:
            self.closing = 0
        if self.closing is None:
            return a
        self.closing += 1
        k = self.closing
        return np.array([0.0, 0.0, -0.6, 0.0, 1.0] if k <= 3 else     # 6 mm down per step
                        [0.3, 0.0, 0.4, 0.0, 1.0] if k <= 13 else     # 3 mm along, 4 mm up
                        [0.0, 0.0, 1.0, 0.0, 1.0])


@pytest.mark.parametrize("policy", [_LiftWhileClosing, _CloseOnTheWayDown])
def test_a_learned_pick_that_moves_while_closing_leaves_a_belief_off_by_the_camera_only(policy):
    """A learned pick that moves the module during its grasp cycle: the belief the grip leaves
    is off from the module's true place in the hand by about the camera's error only (within
    its 3 mm clip across the floor; along the fingers, where the camera keeps the true height,
    within 1 mm), as a scripted grasp's is; before 2026-12-22 it was off by the hand's travel up
    to the grasp assist engaging."""
    cfg = CellPickConfig()
    actor = PolicyPick("run:moves_while_closing", act=policy(cfg), config=cfg)
    cell = _cell()
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), check_contracts=True,
                                 slots={"pick": actor})
        log = _instrument(ctl, actor)
        _shift(ctl)
        learned = [g for g in log["grasped"] if g["learned"]]
        assert learned and learned[0]["tcp_pose"] is not None, log["grasped"]
        g = learned[0]
        # the hand did move while the fingers closed (else this tests nothing)
        assert np.linalg.norm(g["tcp_now"] - g["tcp_pose"][0]) > 0.003
        err = g["truth"].offset - g["belief"].offset
        assert abs(err[2]) < 0.001, err
        assert np.hypot(err[0], err[1]) < 0.0035, err
    finally:
        cell.close()
