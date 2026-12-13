"""Failure recovery of the test cell's controller (control/test_cell.TestCellController): every
failure branch driven by failure-injecting stand-in actors, a few modules per shift.

The stand-ins do each slot's job by **teleporting** the module (into the hand, welded; into the
nest, seated; into a pocket or the FAIL bin) and fail on a schedule (`Sched`: the k-th call,
always, or a predicate). The cameras are faked (`_Ctl.look`: the module's truth, and modules
made unreadable on purpose), so no renderer is needed. The arm's moves, the rail, the conveyor,
the testers' cycles and the pneumatic tester's cylinder are the cell's own physics, and every
decision is the controller's own code: what is tested is what the controller does after each
failure, not how well a skill works.

A shift **recovers** when it ends by itself (not at its time cap), every module taken off the
belt, and every module ends sorted (PASS, FAIL or REWORK) or cleared by an operator; no failure
repeats without progress (at most one "conveyor" failure) and no module collects more than a few
failures."""

from __future__ import annotations

import json
import os

import mujoco
import numpy as np
import pytest

from polypanda.control.ik import closing_yaw
from polypanda.control.test_cell import TestCellController
from polypanda.environments.grasp import GRIPPER_OPEN
from polypanda.perception.inspection import Inspection
from polypanda.scheduling.timing import PLACES, Timing
from polypanda.simulation.machine import DONE, RUNNING
from polypanda.simulation.test_cell import (
    ModuleTruth,
    TestCell,
    cell_config,
    planned_testers,
    tray_frame,
)
from polypanda.simulation.workcell import _yaw_quat

CYCLE = 12.0          # s per test: short, the shifts are about recovery, not throughput
N = 5                 # modules per shift
FAR = np.array([3.0, 3.0])


# --- the failure schedule -----------------------------------------------------------------------
class Sched:
    """Which calls of a stand-in fail: `on` a set of call numbers (0-based), "always", "never",
    or a predicate `on(ctl, k, **job)`."""

    def __init__(self, on=()) -> None:
        self.on, self.calls, self.failed = on, 0, 0

    def __call__(self, ctl=None, **job) -> bool:
        k, self.calls = self.calls, self.calls + 1
        if self.on == "always":
            out = True
        elif self.on == "never":
            out = False
        elif callable(self.on):
            out = bool(self.on(ctl, k, **job))
        else:
            out = k in self.on
        self.failed += out
        return out


def module_is(index: int, inner: Sched | None = None):
    """A predicate failing only jobs on module `index` (every call on it, or `inner`'s)."""
    inner = inner or Sched("always")

    def on(ctl, k, part=None, **job):
        if part is None or ctl.cell.module_of(part) != index:
            return False
        return inner(ctl, **job)
    return on


# --- teleports ----------------------------------------------------------------------------------
def _set_pose(cell, part, pos, yaw) -> None:
    d = cell.data
    d.qpos[part.qpos:part.qpos + 7] = [*pos, *_yaw_quat(yaw)]
    d.qvel[part.qvel:part.qvel + 6] = 0.0
    mujoco.mj_forward(cell.model, d)


def _weld(cell, part) -> None:
    """Workcell.attach without its grasp check: the part welded to the hand where it is."""
    m, d = cell.model, cell.data
    eq = m.equality(f"assist{cell.cubes.index(part)}").id
    hand = m.body("hand").id
    R = d.xmat[hand].reshape(3, 3)
    rel_quat, inv = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(inv, d.xquat[hand])
    mujoco.mju_mulQuat(rel_quat, inv, d.xquat[part.body])
    m.eq_data[eq, :3] = 0.0
    m.eq_data[eq, 3:6] = R.T @ (d.xpos[part.body] - d.xpos[hand])
    m.eq_data[eq, 6:10] = rel_quat
    m.eq_data[eq, 10] = cell.config.grasp_torquescale
    d.eq_active[eq] = 1
    if cell.on_attach is not None:
        cell.on_attach(part)


def to_hand(ctl, part) -> None:
    """The part between the open fingers at the TCP, its rib across the closing axis, welded."""
    cell = ctl.cell
    cell.detach(part)
    R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    _set_pose(cell, part, ctl.d.site_xpos[ctl.arm.tcp_site].copy(),
              closing_yaw(R) + np.pi / 2)
    _weld(cell, part)
    ctl.step(1)


def drop_far(ctl, part) -> None:
    """Let go of the part and put it on the floor out of the cell (a module dropped, lost)."""
    cell = ctl.cell
    cell.detach(part)
    k = cell.cubes.index(part)
    _set_pose(cell, part, [FAR[0] + 0.15 * k, FAR[1], part.half_size[2]], 0.0)


def _nest(ctl, tester):
    m = ctl.cell.machines[tester]
    R = ctl.d.xmat[m.nest_body].reshape(3, 3)
    return m, ctl.d.xpos[m.nest_body].copy(), R, float(np.arctan2(R[1, 0], R[0, 0]))


def seat(ctl, part, tester) -> None:
    """Let go of the part seated in the tester's nest, keyed the right way round."""
    m, origin, R, yaw = _nest(ctl, tester)
    ctl.cell.detach(part)
    _set_pose(ctl.cell, part, origin + R @ [0.0, 0.0, part.half_size[2] + 0.0003],
              yaw + m.cfg.key_yaw)


def unseat(ctl, part, tester) -> None:
    """Let go of the part cocked over the nest, turned a quarter from its key (not seated)."""
    m, origin, R, yaw = _nest(ctl, tester)
    ctl.cell.detach(part)
    _set_pose(ctl.cell, part, origin + R @ [0.0, 0.0, part.half_size[2] + 0.025],
              yaw + m.cfg.key_yaw + np.pi / 2)


# --- the stand-in actors ------------------------------------------------------------------------
class TelePick:
    """The pick slot: the module into the hand, or on a failing call left where it lies (on the
    belt at the pick point: the fingers closed on nothing). `knock` (m): a failing call also
    pushes it that far downstream along the belt."""
    name = "tele_pick"

    def __init__(self, fail: Sched | None = None, knock: float = 0.0) -> None:
        self.fail, self.knock = fail or Sched(), knock

    def pick(self, ctl, part, tester, again=False) -> dict:
        if self.fail(ctl, part=part, tester=tester, again=again):
            if self.knock:
                p = ctl.d.xpos[part.body].copy()
                p[:2] += self.knock * ctl.cell.conveyor.travel
                _set_pose(ctl.cell, part, p, float(np.arctan2(*ctl.cell.conveyor.travel[::-1])))
            ctl.step(2)
            return {"standin": "missed"}
        to_hand(ctl, part)
        return {}


class TeleUnload:
    """The unload slot (every unload of a nest): the module into the hand, or left where it is."""
    name = "tele_unload"

    def __init__(self, fail: Sched | None = None) -> None:
        self.fail = fail or Sched()

    def unload(self, ctl, part, tester, pull=None, seen=None) -> dict:
        if self.fail(ctl, part=part, tester=tester):
            ctl.step(2)
            return {"standin": "missed"}
        to_hand(ctl, part)
        return {}


class TeleInsert:
    """The insertion slot: the module seated, or on a failing call let go cocked over the nest."""
    name = "tele_insert"

    def __init__(self, fail: Sched | None = None) -> None:
        self.fail = fail or Sched()

    def insert(self, ctl, part, tester) -> dict:
        if self.fail(ctl, part=part, tester=tester):
            unseat(ctl, part, tester)
        else:
            seat(ctl, part, tester)
        ctl.grip = GRIPPER_OPEN
        ctl.step(6)
        return {}


class TelePresent:
    """The presentation slot: no move (the hand stays where it is); a failing call drops the
    module. `front_held`: a finger over the front (Sched: on which calls)."""
    name = "tele_present"

    def __init__(self, fail: Sched | None = None, front_held: Sched | None = None) -> None:
        self.fail, self.front_held = fail or Sched(), front_held or Sched()

    def present(self, ctl, part) -> dict:
        if self.fail(ctl, part=part):
            drop_far(ctl, part)
        ctl.step(2)
        return {"turn": 0.0, "front_held": self.front_held(ctl, part=part)}


class TelePlace:
    """The place slot: the module set into its pocket (or dropped into the FAIL bin), or on a
    failing call let go off its target (out of the cell)."""
    name = "tele_place"

    def __init__(self, fail: Sched | None = None) -> None:
        self.fail = fail or Sched()

    def place(self, ctl, part, target) -> dict:
        cell = ctl.cell
        if self.fail(ctl, part=part, where=target["where"]):
            drop_far(ctl, part)
            return {"standin": "missed"}
        cell.detach(part)
        if target["where"] == "fail_bin":
            n = sum(cell.in_bin(c) for c in cell.cubes if c is not part)
            off = 0.035 * np.array([(-1, -1), (1, -1), (-1, 1), (1, 1)][n % 4])
            z = part.half_size[2] + 0.02 + 0.07 * (n // 4)
            _set_pose(cell, part, [*(cell.reject_xy + off), z], 0.0)
        else:
            which = "pass" if target["where"] == "pass_tray" else "rework"
            origin, R = tray_frame(cell.cell_config, which, target["pocket"])
            floor = cell.cell_config.tray_floor_top if cell.cell_config.tray_walls else 0.0
            _set_pose(cell, part, [origin[0], origin[1], floor + part.half_size[2] + 0.0003],
                      float(np.arctan2(R[1, 0], R[0, 0])))
        ctl.grip = GRIPPER_OPEN
        ctl.step(4)
        return {}


class TeleDoor:
    """The door slot (lid and drawer testers): the door set open or shut and latched, or on a
    failing call left as it is. `knock_open`/`knock_close` (Sched): that move also knocks the
    tester's module out of its nest (out of the cell: the controller does not see where)."""
    name = "tele_door"

    def __init__(self, fail: Sched | None = None, knock_open: Sched | None = None,
                 knock_close: Sched | None = None) -> None:
        self.fail = fail or Sched()
        self.knock_open, self.knock_close = knock_open or Sched(), knock_close or Sched()

    @staticmethod
    def _slide(ctl, m, q: float) -> None:
        """The door to opening `q`; a module in a drawer's nest rides along with it."""
        d = ctl.d
        riders = []
        if m.cfg.kind == "drawer":
            R0, p0 = d.xmat[m.nest_body].reshape(3, 3).copy(), d.xpos[m.nest_body].copy()
            riders = [(c, R0.T @ (d.xpos[c.body] - p0)) for c in m.parts
                      if m.in_pocket(c)[0] and not ctl.cell.attached(c)]
        d.qpos[m.lid_qpos], d.qvel[m.lid_dof] = q, 0.0
        mujoco.mj_forward(ctl.m, d)
        for c, rel in riders:
            R = d.xmat[m.nest_body].reshape(3, 3)
            d.qpos[c.qpos:c.qpos + 3] = d.xpos[m.nest_body] + R @ rel
            d.qvel[c.qvel:c.qvel + 6] = 0.0
        mujoco.mj_forward(ctl.m, d)

    def move(self, ctl, tester, command) -> dict:
        m, d = ctl.cell.machines[tester], ctl.d
        if self.fail(ctl, tester=tester, command=command):
            ctl.step(2)
            return {"standin": "failed"}
        if command == "open":
            done = m.state == DONE and m.part is not None
            m.unlatch()
            self._slide(ctl, m, m.cfg.travel)
            if done and self.knock_open(ctl, tester=tester):
                drop_far(ctl, m.part)
        else:
            seated = m.seated_part()
            if seated is not None and self.knock_close(ctl, tester=tester):
                drop_far(ctl, seated)
            self._slide(ctl, m, 0.0)
            d.eq_active[m.latch_eq] = 1
            m.m.eq_data[m.latch_eq, 0] = 0.0
            m._armed, m._peak_closing = False, 0.0
        mujoco.mj_forward(ctl.m, d)
        ctl.step(3)
        return {}


# --- the controller, with faked cameras and injectable cell faults --------------------------------
class _Ctl(TestCellController):
    """The controller unchanged but for its cameras (`look`: the module's truth; `unreadable`
    module indices are not read at the scanner), a pneumatic signal that can fail
    (`signal_fail`), and tests aborted from outside (`abort`: tester -> s into its test when its
    lid is pulled open)."""
    unreadable: set = set()
    signal_fail: Sched | None = None
    abort: dict = {}

    def look(self, camera: str) -> Inspection:
        cell = self.cell
        if camera == "scanner":
            part = cell.conveyor.lead()
        else:
            part = next((c for c in cell.cubes if cell.attached(c)), None)
        k = None if part is None else cell.module_of(part)
        t = None if k is None else cell.truths[k]
        label = (t is not None and t.defect != "missing_label"
                 and not (camera == "scanner" and k in self.unreadable))
        mark = t is not None and t.defect == "red_mark"
        return Inspection(0.2 if label else 0.0, 0.02 if mark else 0.0, label, mark)

    def signal(self, name: str, command: str) -> dict:
        if self.signal_fail is not None and self.signal_fail(self, tester=name, command=command):
            self.step(2)
            return {"signal": command, "success": False}
        return super().signal(name, command)

    def _tick(self, exclude=None) -> None:
        for name, after in self.abort.items():
            m = self.cell.machines[name]
            if m.state == RUNNING and self.now - m.started > after:
                m.unlatch()
                self.d.qpos[m.lid_qpos] = m.cfg.travel
                self.d.qvel[m.lid_dof] = 0.0
                mujoco.mj_forward(self.m, self.d)
        super()._tick(exclude)


def standin_timing(names) -> Timing:
    """Rough visit times for svf (any plausible numbers: only the order they give matters)."""
    places = list(PLACES)
    return Timing(name="standin", open={n: [2.0] for n in names},
                  close={n: [[2.0, 0.0]] for n in names},
                  load={n: [[3.0, 1.0]] for n in names}, unload={n: 3.0 for n in names},
                  vision={n: 3.0 for n in names},
                  sort={"pass": 4.0, "fail": 4.0, "rework": 4.0},
                  fetch={p: 6.0 for p in places},
                  drive={p: {n: 3.0 for n in names} for p in places},
                  p_bad=0.05, p_vision_reject=0.03)


@pytest.fixture(scope="module")
def cell():
    c = TestCell.build(cell_config(cycle_s=CYCLE, dressing=False,
                                   testers=planned_testers(CYCLE), tray_walls=True))
    yield c
    c.close()


def truths(n: int = N, bad: tuple = ()) -> list[ModuleTruth]:
    """`n` good modules, those in `bad` failing their electrical test."""
    return [ModuleTruth(f"M{k:02d}", k not in bad) for k in range(n)]


def shift(cell, *, pick=None, unload=None, insert=None, present=None, place=None, door=None,
          unreadable=(), signal_fail=None, abort=None, n: int = N, bad=(),
          scheduler: str = "lw", max_time: float | None = None, insert_attempts: int = 2,
          lost_index: Sched | None = None):
    """One shift of `n` modules with the stand-ins (each defaulting to one that never fails).
    `lost_index` (Sched): which of the conveyor's index commands are lost (the belt stays put)."""
    kw = {}
    if scheduler == "svf":
        kw["visit_times"] = standin_timing(list(cell.machines))
    ctl = _Ctl(cell, door=door or TeleDoor(), insertion=insert or TeleInsert(),
               nest_belief="true", seed=0, force_watch="2ms", scheduler=scheduler,
               insert_attempts=insert_attempts,
               slots={"pick": pick or TelePick(), "unload": unload or TeleUnload(),
                      "present": present or TelePresent(), "place": place or TelePlace()},
               **kw)
    ctl.unreadable, ctl.signal_fail, ctl.abort = set(unreadable), signal_fail, dict(abort or {})
    conveyor = cell.conveyor
    if lost_index is not None:
        real = conveyor.index
        conveyor.index = lambda: True if lost_index(ctl) else real()
    try:
        ctl.run_shift(truths(n, bad), seed=0,
                      max_time=max_time if max_time is not None else 150.0 * n)
    finally:
        conveyor.__dict__.pop("index", None)
    if os.environ.get("RECOVERY_OUT"):      # (the matrix's record: one JSON line per shift)
        with open(os.environ["RECOVERY_OUT"], "a") as f:
            test = os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0]
            f.write(json.dumps({"test": test, **outcome(ctl),
                                "events": [e for e in ctl.events]}, default=str) + "\n")
    return ctl


def outcome(ctl) -> dict:
    """What became of each module, and the shift's failure counts."""
    cleared = {e["module"]: e["why"] for e in ctl.events
               if e["stage"] == "operator" and e["module"] is not None}
    mods = []
    for r in ctl.records:
        end = (r.sorted_to if r.sorted_to else
               f"cleared ({cleared[r.index]})" if r.index in cleared else
               f"STRANDED in {r.tester}" if r.tester else "STRANDED")
        mods.append({"module": r.index, "end": end, "reason": r.reject_reason or r.rework_reason,
                     "failures": list(r.failures)})
    stages = [e["stage"] for e in ctl.events if e["stage"] != "operator"]
    return {"timed_out": bool(ctl.timed_out), "t": round(ctl.t_end - ctl.t_start, 1),
            "untaken": ctl.to_fetch(), "blocked": sorted(ctl.blocked),
            "conveyor_failures": stages.count("conveyor"), "modules": mods,
            "stranded": [m["module"] for m in mods if m["end"].startswith("STRANDED")]}


def unaccounted(ctl) -> list[str]:
    """The shift's end invariant: every module taken off the belt ends sorted (PASS, FAIL, or
    REWORK: not tested) or cleared by an operator, and none still carrying a module lies in a
    tester, on the belt or in the hand. What breaks it, one line each."""
    cell = ctl.cell
    cleared = {e["module"] for e in ctl.events
               if e["stage"] == "operator" and e["module"] is not None}
    bad = [f"module {r.index}: taken, neither sorted nor cleared" for r in ctl.records
           if r.t_taken is not None and r.sorted_to is None and r.index not in cleared]
    for c in cell.cubes:
        k = cell.module_of(c)
        if k is None:                 # (in the hopper: cleared, collected, or never loaded)
            continue
        where = ([n for n, m in cell.machines.items() if m.in_pocket(c)[0]]
                 + (["belt"] if cell.conveyor.on_belt(c) else [])
                 + (["hand"] if cell.attached(c) else []))
        if where:
            bad.append(f"module {k}: still in {where}")
        if ctl.records[k].sorted_to is None and ctl.records[k].t_taken is not None:
            bad.append(f"module {k}: in the cell, not sorted")
        if k in cleared:
            bad.append(f"module {k}: cleared, yet still in the cell")
    return bad


def assert_recovers(ctl, max_failures: int = 6) -> dict:
    out = outcome(ctl)
    assert not out["timed_out"], out
    assert out["untaken"] == 0, out
    assert out["conveyor_failures"] <= 1, out
    assert not out["stranded"], out
    assert not unaccounted(ctl), (unaccounted(ctl), out)
    assert all(len(m["failures"]) <= max_failures for m in out["modules"]), out
    return out


def ends(out) -> list[str]:
    return [m["end"] for m in out["modules"]]


# --- the matrix -----------------------------------------------------------------------------------
@pytest.mark.parametrize("scheduler", ["lw", "svf"])
def test_no_failure_every_module_is_judged(cell, scheduler):
    out = assert_recovers(shift(cell, scheduler=scheduler, bad=(2,)))
    assert ends(out) == ["pass_tray", "pass_tray", "fail_bin", "pass_tray", "pass_tray"], out


def test_a_pick_that_fails_once_is_regripped(cell):
    pick = TelePick(Sched({1}))
    out = assert_recovers(shift(cell, pick=pick))
    assert pick.fail.failed == 1 and set(ends(out)) == {"pass_tray"}, out
    assert out["modules"][1]["failures"] == ["pick"], out


@pytest.mark.parametrize("scheduler", ["lw", "svf"])
def test_a_module_that_cannot_be_picked_is_cleared_and_the_shift_goes_on(cell, scheduler):
    pick = TelePick(Sched(module_is(1)))
    out = assert_recovers(shift(cell, pick=pick, scheduler=scheduler, max_time=400.0))
    assert ends(out)[1].startswith("cleared"), out


def test_an_unreadable_module_that_cannot_be_picked_is_cleared(cell):
    pick = TelePick(Sched(module_is(1)))
    assert_recovers(shift(cell, pick=pick, unreadable={1}, max_time=400.0))


def test_a_belt_that_stops_short_of_the_pick_point_is_indexed_again(cell):
    # the index after the first pick is lost: the next module stays upstream of the pick point
    out = assert_recovers(shift(cell, lost_index=Sched({1})))
    assert out["conveyor_failures"] == 1 and set(ends(out)) == {"pass_tray"}, out


def test_an_unreadable_module_goes_to_the_fail_bin(cell):
    out = assert_recovers(shift(cell, unreadable={1}))
    assert out["modules"][1]["end"] == "fail_bin" and out["modules"][1]["reason"] == "no_read"


def test_an_unload_that_fails_once_is_regripped(cell):
    out = assert_recovers(shift(cell, unload=TeleUnload(Sched({0}))))
    assert set(ends(out)) == {"pass_tray"}, out


def test_a_module_that_cannot_be_unloaded_is_cleared(cell):
    out = assert_recovers(shift(cell, unload=TeleUnload(Sched(module_is(0)))))
    assert ends(out)[0] == "cleared (unload failed)", out
    assert set(ends(out)[1:]) == {"pass_tray"}, out


def test_no_unload_ever_works(cell):
    out = assert_recovers(shift(cell, unload=TeleUnload(Sched("always"))))
    assert all(e == "cleared (unload failed)" for e in ends(out)), out


def test_an_insertion_that_fails_once_is_unjammed_and_retried(cell):
    out = assert_recovers(shift(cell, insert=TeleInsert(Sched({0}))))
    assert set(ends(out)) == {"pass_tray"}, out
    assert out["modules"][0]["failures"] == ["insert"], out


def test_a_module_that_never_seats_goes_to_rework(cell):
    out = assert_recovers(shift(cell, insert=TeleInsert(Sched(module_is(1)))))
    assert out["modules"][1]["end"] == "rework_tray", out
    assert out["modules"][1]["reason"] == "not_seated", out


def test_no_insertion_ever_works(cell):
    out = assert_recovers(shift(cell, insert=TeleInsert(Sched("always"))))
    assert all(m["end"] == "rework_tray" for m in out["modules"]), out


def test_a_module_jammed_in_the_nest_is_cleared(cell):
    # the insertion fails twice, and every unload of module 1 fails (the unjam, then serve's)
    out = assert_recovers(shift(cell, insert=TeleInsert(Sched(module_is(1))),
                                unload=TeleUnload(Sched(module_is(1)))))
    assert out["modules"][1]["end"] == "cleared (jammed in the nest)", out


@pytest.mark.parametrize("tester", ["TA", "TB"])
def test_a_door_that_will_not_open_blocks_its_tester_and_the_rest_go_on(cell, tester):
    door = TeleDoor(Sched(lambda ctl, k, tester=None, command=None, _t=tester:
                          tester == _t and command == "open"))
    out = assert_recovers(shift(cell, door=door))
    assert out["blocked"] == [tester], out


def test_a_pneumatic_signal_that_fails_blocks_its_tester(cell):
    fail = Sched(lambda ctl, k, tester=None, command=None: command == "open")
    out = assert_recovers(shift(cell, signal_fail=fail))
    assert out["blocked"] == ["TC"], out


def test_a_door_that_fails_to_reopen_on_a_tested_module(cell):
    # TA's second opening fails (both attempts): its module has been tested inside
    calls = {"n": 0}

    def on(ctl, k, tester=None, command=None):
        if tester == "TA" and command == "open":
            calls["n"] += 1
            return calls["n"] in (2, 3)
        return False
    out = assert_recovers(shift(cell, door=TeleDoor(Sched(on))))
    assert out["blocked"] == ["TA"], out
    assert ends(out)[0] == "cleared (door would not open)", out


def test_a_door_that_fails_to_reopen_on_a_module_knocked_out_by_the_close(cell):
    # TA's first close knocks its module out of its seat (its test does not start), and the
    # opening to take it back fails (both attempts): take_back's door_open branch
    calls = {"n": 0}

    def on(ctl, k, tester=None, command=None):
        if tester == "TA" and command == "open":
            calls["n"] += 1
            return calls["n"] in (2, 3)
        return False
    out = assert_recovers(shift(cell, door=TeleDoor(Sched(on), knock_close=Sched({0}))))
    assert out["blocked"] == ["TA"], out
    assert ends(out)[0] == "cleared (door would not open)", out


def test_a_door_that_will_not_close(cell):
    door = TeleDoor(Sched(lambda ctl, k, tester=None, command=None:
                          tester == "TA" and command == "close"))
    out = assert_recovers(shift(cell, door=door))
    assert out["blocked"] == ["TA"], out
    assert out["modules"][0]["end"] == "rework_tray", out
    assert out["modules"][0]["reason"] == "not_running", out


def test_a_door_that_will_not_close_on_a_module_that_cannot_be_unloaded(cell):
    door = TeleDoor(Sched(lambda ctl, k, tester=None, command=None:
                          tester == "TA" and command == "close"))
    out = assert_recovers(shift(cell, door=door, unload=TeleUnload(Sched(module_is(0)))))
    assert out["blocked"] == ["TA"], out
    assert ends(out)[0] == "cleared (stuck in the tester)", out


def test_a_module_knocked_out_by_the_close_goes_to_rework(cell):
    door = TeleDoor(knock_close=Sched({0}))
    out = assert_recovers(shift(cell, door=door))
    assert sum(m["reason"] == "not_running" for m in out["modules"]) == 1, out


def test_a_tested_module_knocked_out_by_the_opening(cell):
    # the controller still knows the module is in the tester (its own map, set at the
    # insertion): out of a lid tester's box it is picked, not tested (its result went with it)
    door = TeleDoor(knock_open=Sched({0}))
    out = assert_recovers(shift(cell, door=door))
    knocked = [m for m in out["modules"] if m["reason"] == "no_result"
               or m["end"] == "cleared (knocked out of the nest)"]
    assert len(knocked) == 1, out


def test_a_tested_module_knocked_out_of_a_drawer_by_the_opening(cell):
    # off the drawer's tray it lies under the box: an operator clears it
    first = []

    def on(ctl, k, tester=None):
        first.append(tester)
        return tester == "TB" and first.count("TB") == 1
    out = assert_recovers(shift(cell, door=TeleDoor(knock_open=Sched(on))))
    assert ends(out).count("cleared (knocked out of the nest)") == 1, out


def test_an_aborted_test_goes_to_rework(cell):
    out = assert_recovers(shift(cell, abort={"TA": 2.0}))
    assert any(m["reason"] == "test_aborted" for m in out["modules"]), out


def test_a_module_dropped_at_the_camera_is_cleared(cell):
    out = assert_recovers(shift(cell, present=TelePresent(Sched({1}))))
    assert sum(e == "cleared (dropped at the vision station)" for e in ends(out)) == 1, out


def test_a_front_under_a_finger_goes_to_rework(cell):
    out = assert_recovers(shift(cell, present=TelePresent(front_held=Sched({0}))))
    assert sum(m["reason"] == "not_inspected" for m in out["modules"]) == 1, out


@pytest.mark.parametrize("where", ["pass_tray", "fail_bin", "rework_tray"])
def test_a_place_that_misses_is_cleared(cell, where):
    fail = Sched(lambda ctl, k, part=None, where=None, _w=where: where == _w)
    kw = {"bad": (1, 3)} if where == "fail_bin" else {}
    if where == "rework_tray":
        kw["insert"] = TeleInsert(Sched(module_is(1)))
    out = assert_recovers(shift(cell, place=TelePlace(fail), **kw))
    assert any(e == f"cleared (fallen at the {where})" for e in ends(out)), out


@pytest.mark.parametrize("case", ["doors", "knocks"])
def test_every_module_taken_ends_sorted_not_tested_or_cleared(cell, case):
    """The end-of-shift invariant (`unaccounted`, in every assert_recovers) under several of
    the failures at once: "doors", TA's door will not reopen on its tested module and TB's will
    not close (both blocked, TC tests the rest); "knocks", the first tested module knocked out by
    the opening, the second seated one knocked out by the close, a lost belt index, a module
    dropped at the camera."""
    if case == "doors":
        calls = {"n": 0}

        def on(ctl, k, tester=None, command=None):
            if tester == "TA" and command == "open":
                calls["n"] += 1
                return calls["n"] in (2, 3)
            return tester == "TB" and command == "close"
        ctl = shift(cell, door=TeleDoor(Sched(on)))
    else:
        ctl = shift(cell, door=TeleDoor(knock_open=Sched({0}), knock_close=Sched({1})),
                    lost_index=Sched({2}), present=TelePresent(Sched({1})))
    out = assert_recovers(ctl)
    taken = [r for r in ctl.records if r.t_taken is not None]
    assert len(taken) == N, out
    assert sorted(out["blocked"]) == (["TA", "TB"] if case == "doors" else []), out


def test_no_place_ever_works(cell):
    out = assert_recovers(shift(cell, place=TelePlace(Sched("always"))))
    assert all(e.startswith("cleared (fallen") for e in ends(out)), out
