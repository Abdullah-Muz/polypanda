"""The cell's own 2 ms force watches on every insertion and every tray place, whatever actor does
the job (TestCellController(force_watch="2ms"); docs/v4_2_cell.md, decisions 5 and 6), with each
place hand-off's in-hand belief error (decision (a) of check 7, section 7b); and the place slot's
hand-back of a module an actor left held (decision (c): set down just over the tray, not dropped).

They only measure: a shift with them is the shift without them exactly (records but the force
readings, logs, the final simulation state), and v4.1's default is unchanged (the golden shifts of
tests/test_cell_actors.py and tests/test_fast_scripts.py). A learned actor's live env calls the
cell's watch after each of its physics steps (control/cell_actors.LiveActor.run)."""

import copy
import os
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.cell_actors import LiveActor
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.control.tray_place import TrayPlaceConfig
from polypanda.simulation.test_cell import TestCell, cell_config, draw_truths, planned_testers

EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
                           reason="exact floating point of the project's WSL machine")
FORCES = {"inserts": ("peak_force", "peak_force_50ms"),
          "places": ("tray_force", "handoff_error_mm", "handoff_error_xy_mm")}


def _shift(force_watch: str, n: int = 2, **kw):
    """An `n`-module shift of the fair cell's conditions (tests of 12 s)."""
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False, testers=planned_testers(12.0),
                                      tray_walls=True, grasp_torquescale=5.0))
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=1,
                                 unload="compliant", sensing="realistic",
                                 place=TrayPlaceConfig(guarded=True, retries=2,
                                                       seat_check="camera"),
                                 speed_limit=SpeedLimitConfig.proposed(), fast_scripts=True,
                                 force_watch=force_watch, **kw)
        ctl.run_shift(draw_truths(n, 1, 0.05, 0.03, 0.04), seed=1)
        return ctl, (ctl.d.qpos.copy(), ctl.d.qvel.copy(), float(ctl.d.time))
    except Exception as exc:  # noqa: BLE001
        if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
            pytest.skip(f"no offscreen renderer: {exc}")
        raise
    finally:
        cell.close()


def _without_forces(recs: list[dict]) -> list[dict]:
    recs = copy.deepcopy(recs)
    for r in recs:
        for job, keys in FORCES.items():
            for j in r[job]:
                for k in keys:
                    j.pop(k, None)
    return recs


@EXACT
def test_the_2ms_watches_only_measure_and_watch_every_insertion_and_tray_place():
    a, sa = _shift("v4.1")
    b, sb = _shift("2ms")
    ra, rb = [r.as_dict() for r in a.records], [r.as_dict() for r in b.records]
    assert _without_forces(ra) == _without_forces(rb)
    assert (a.events, a.door_log, a.activities, a.timeline) == (
        b.events, b.door_log, b.activities, b.timeline)
    assert np.array_equal(sa[0], sb[0]) and np.array_equal(sa[1], sb[1]) and sa[2] == sb[2]
    inserts = [i for r in rb for i in r["inserts"]]
    places = [p for r in rb for p in r["places"] if p["where"] != "fail_bin"]
    assert inserts and places
    for i in inserts:              # (the 50 ms samples are some of the 2 ms steps)
        assert i["peak_force"] >= i["peak_force_50ms"] > 0.0
    for p in places:               # (the whole job, the scripted tray place's window inside it)
        assert p["tray_force"] >= p["peak_force"] > 0.0
    for p in (p for r in rb for p in r["places"]):      # (every place, the bin's too)
        e = np.asarray(p["handoff_error_mm"])
        assert e.shape == (3,) and np.isclose(p["handoff_error_xy_mm"], np.hypot(*e[:2]),
                                              atol=0.02)
    assert any(p["handoff_error_xy_mm"] > 0.0 for r in rb for p in r["places"])  # (realistic)
    assert all("tray_force" not in p and "handoff_error_mm" not in p
               for r in ra for p in r["places"])
    assert all("peak_force_50ms" not in i for r in ra for i in r["inserts"])
    cell = TestCell.build(cell_config(dressing=False))
    try:
        with pytest.raises(ValueError, match="force_watch"):
            TestCellController(cell, force_watch="50ms")
    finally:
        cell.close()


class _EnvCtl:
    def __init__(self):
        self.on_step = self.on_physics = self.governor = None
        self.q_cmd, self.grip, self.ik_failures = np.zeros(7), 0.0, 0


class _Env:
    """A live env with its own controller, stepping 25 physics steps per action."""

    def __init__(self, line):
        self.line, self.ctl, self.stats = line, _EnvCtl(), {}

    def begin_live(self, seed, q_cmd=None, grip=None, **job):
        self.n = 0
        return np.zeros(1)

    def step(self, action):
        for _ in range(25):
            if self.ctl.on_physics is not None:
                self.ctl.on_physics()
        self.n += 1
        done = self.n >= 3
        out = {"success": True, "failure": None, "steps": self.n, "time_s": 0.15}
        return np.zeros(1), 0.0, done, False, ({"outcome": out} if done else {})

    def outcome(self):
        return {}

    def end_live(self):
        pass


def test_a_learned_actors_live_env_calls_the_cells_watch_on_every_physics_step():
    calls = []
    ctl = SimpleNamespace(cell=object(), physics_hook=lambda: calls.append(1),
                          _tick=lambda: None, q_cmd=np.zeros(7), grip=0.0, ik_failures=0,
                          skill_rng=np.random.default_rng(0))
    actor = LiveActor("run:x@final", act=lambda obs: np.zeros(1),
                      env_factory=lambda config, c: _Env(c.cell))
    actor.run(ctl, part=None)
    assert len(calls) == 3 * 25
    assert actor._env.ctl.on_physics is None            # (the cell's hook taken off after)


class _HoldingPlace:
    """A place actor that returns with the module still in the hand, at the carry height (a
    learned place's episode ended unreleased)."""
    name = "holding"

    def place(self, ctl, part, target):
        return {"skill": {"outcome": "not_released"}}


@EXACT
def test_the_place_slot_sets_a_module_left_held_down_just_over_the_tray():
    """Decision (c): the slot's hand-back, the same for every actor, takes it over the target as
    believed and lowers it to just over the tray's walls (the bin: the cell's drop) before letting
    go; the contract after the job is kept, and it is recorded."""
    ctl, _ = _shift("2ms", n=1, slots={"place": _HoldingPlace()}, check_contracts=True)
    (p,) = [p for r in ctl.records for p in r.as_dict()["places"]]
    assert p["released_by_slot"] is True and p["hand_back"] == ["set_down", "carry"]
    assert p["contract"]["after"] == []
    if p["where"] != "fail_bin":               # (dropped from 30 cm it was 65.6 N, check 7)
        assert p["tray_force"] < 30.0
