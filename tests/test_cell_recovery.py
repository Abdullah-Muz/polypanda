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
import sys

import mujoco
import numpy as np
import pytest

from polypanda.control.cell_actors import check_contract
from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.control.test_cell import EnvDoor, TestCellController, aim
from polypanda.environments.grasp import GRIPPER_OPEN
from polypanda.perception.inspection import Inspection
from polypanda.scheduling.timing import PLACES, Timing
from polypanda.simulation.machine import DONE, EMPTY, FAULT, RUNNING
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


class TeleAimInsert(TeleInsert):
    """TeleInsert after the cell's own aim (control/test_cell.aim, as the learned insertion's
    start and NestInsertion run it: the believed nest, and ScriptedTending.keyed_turn's wrist
    turn, its regrasp included)."""
    name = "tele_aim_insert"

    def insert(self, ctl, part, tester) -> dict:
        aim(ctl, part, tester)
        return super().insert(ctl, part, tester)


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


class TeleKnockPlace(TelePlace):
    """TelePlace, but a FAIL-bin place on `knock`'s schedule (counting FAIL-bin places only)
    also knocks the lowest-numbered other module in the bin out of it, onto the bench beside
    the bin (a drop that toppled the modules stacked there, as seen in the cell)."""
    name = "tele_knock_place"

    def __init__(self, knock: Sched) -> None:
        super().__init__()
        self.knock = knock

    def place(self, ctl, part, target) -> dict:
        out = super().place(ctl, part, target)
        cell = ctl.cell
        if target["where"] == "fail_bin" and self.knock(ctl, part=part):
            inside = [c for c in cell.cubes if c is not part
                      and cell.module_of(c) is not None and cell.in_bin(c)]
            if inside:
                c = min(inside, key=cell.module_of)
                away = cell.config.bin_size / 2 + 0.04
                _set_pose(cell, c, [*(cell.reject_xy + [away, 0.0]), c.half_size[2] + 0.0005],
                          0.0)
                ctl.step(2)
        return out


class TeleDoor:
    """The door slot (lid and drawer testers): the door set open or shut and latched, or on a
    failing call left as it is. `knock_open`/`knock_close` (Sched): that move also knocks the
    tester's module out of its nest (out of the cell: the controller does not see where). Like
    every real door actor, it cannot release a latch: an open of a latched lid or drawer fails
    (only the cell can unlatch a tester; before the d832398 bug hunt this stand-in unlatched it
    itself, which hid F1)."""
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
            if m.latched:
                ctl.step(3)
                return {"standin": "latched: cannot open"}
            done = m.state == DONE and m.part is not None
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
    lid is pulled open), and `cocked` module indices whose rib, while held, reads 45 deg off the
    fingers' faces (no wrist turn brings it to a slot; a regrasp does not mend it)."""
    unreadable: set = set()
    signal_fail: Sched | None = None
    abort: dict = {}
    cocked: set = set()

    def rib_yaw(self, cube) -> float:
        rib = super().rib_yaw(cube)
        held = self.cell.attached(cube) and self.cell.module_of(cube) in self.cocked
        return rib + np.pi / 4 if held else rib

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
          lost_index: Sched | None = None, cocked=()):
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
    ctl.cocked = set(cocked)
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
        if ctl.records[k].sorted_to == "fail_bin" and not cell.in_bin(c):
            bad.append(f"module {k}: sorted to the FAIL bin, not in it")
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


def test_each_place_into_the_fail_bin_records_the_modules_already_in_it(cell):
    """`bin_before` (2026-12-19, descriptive; the bug hunt's F4): the controller's own count of
    the modules in the FAIL bin when each place into it starts (not the one in the hand), the
    count by which `sort` has it emptied at `bin_capacity`; a place that misses adds none."""
    ctl = shift(cell, bad=(0, 1, 2, 3, 4), place=TelePlace(Sched(module_is(1))))
    assert_recovers(ctl)
    places = sorted((p for r in ctl.records for p in r.places), key=lambda p: p["t"])
    assert [p["where"] for p in places] == ["fail_bin"] * 5
    assert [p["bin_before"] for p in places] == [0, 1, 1, 2, 3]
    assert [bool(p["ok"]) for p in places] == [True, False, True, True, True]
    assert ctl.bin_emptied == 1 and ctl.in_bin_now() == []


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


def test_a_module_no_wrist_turn_brings_to_its_slot_goes_to_rework(cell):
    """The insertion's aim (`aim`: ScriptedTending.keyed_turn) finds no wrist turn that brings
    the held module's rib to the slot, even after its regrasp (in the a819b22 development stage,
    v42_seed2 seed 6: a module the unjam left held on its side): a recorded insert failure and
    the REWORK tray (not seated), not an exception that ends the shift."""
    ctl = shift(cell, insert=TeleAimInsert(), cocked={1})
    out = assert_recovers(ctl)
    assert out["modules"][1]["end"] == "rework_tray", out
    assert out["modules"][1]["reason"] == "not_seated", out
    assert out["modules"][1]["failures"] == ["insert"], out
    assert [e.get("no_key_turn") for e in ctl.events if e["stage"] == "insert"] == [True], out
    assert set(ends(out)[:1] + ends(out)[2:]) == {"pass_tray"}, out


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


def test_a_module_knocked_out_of_the_fail_bin_is_cleared_not_sorted(cell):
    """The bug hunt's F4 follow-up (2026-12-19): a drop into the FAIL bin that knocks a module
    placed there earlier out of it leaves that module outside the bin. An operator clears it
    ("knocked out of the fail_bin"): it is no longer sorted (not judged), its failure is
    counted, and its body goes back to the hopper; the other FAIL modules stay sorted."""
    place = TeleKnockPlace(Sched({2}))          # the third FAIL-bin place knocks one out
    ctl = shift(cell, bad=(0, 1, 2), place=place)
    out = assert_recovers(ctl)
    assert place.knock.failed == 1, out
    fails = ends(out)[:3]
    knocked = [k for k, e in enumerate(fails) if e == "cleared (knocked out of the fail_bin)"]
    assert len(knocked) == 1 and fails.count("fail_bin") == 2, out
    r = ctl.records[knocked[0]]
    assert not r.judged and "sort_fail_bin" in r.failures, out
    assert all(ctl.cell.module_of(c) != r.index for c in ctl.cell.cubes), out
    assert ends(out)[3:] == ["pass_tray", "pass_tray"], out


def test_no_place_ever_works(cell):
    out = assert_recovers(shift(cell, place=TelePlace(Sched("always"))))
    assert all(e.startswith("cleared (fallen") for e in ends(out)), out


# --- the bug hunt of d832398 and its review (2026-12-19) -----------------------------------------
# One test per finding, each failing before its fix: F1 the latch released before every door
# attempt at a tester with no test running (open_tester), F2 take_back measures before it re-opens,
# F5 the pick slot's second try faces the infeed, F6 the not-seated path's second unload. F1 also
# uses the real feel_v2 door (EnvDoor on the tester), and TeleDoor no longer unlatches by itself.
N3 = 3                # modules per shift in this section


def first_on(tester: str, command: str | None = None):
    """A Sched predicate true on the first call for `tester` (and `command`) only."""
    seen = {"n": 0}

    def on(ctl, k, tester=None, command=None, _t=tester, _c=command):
        if tester != _t or (_c is not None and command != _c):
            return False
        seen["n"] += 1
        return seen["n"] == 1
    return on


# --- F1: a latched tester whose test did not run to DONE is never unlatched ---------------------
class KnockingDoor:
    """The feel_v2 door (the fair cell's), whose `knock` closes knock the seated module out of
    the nest: "after" the close (the test starts, then faults, the lid latched) or "before" it
    (the lid latches on an empty nest)."""
    name = "knocking_feel_v2"

    def __init__(self, knock: Sched, when: str = "after") -> None:
        self.inner, self.knock, self.when = EnvDoor("feel_v2"), knock, when
        self.states: list = []

    def move(self, ctl, tester, command) -> dict:
        m = ctl.cell.machines[tester]
        part = m.seated_part() if command == "close" else None
        hit = part is not None and self.knock(ctl, tester=tester, command=command)
        if hit and self.when == "before":
            drop_far(ctl, part)
        out = self.inner.move(ctl, tester, command)
        if hit and self.when == "after":
            drop_far(ctl, part)
        if hit:
            ctl.step(2)
            self.states.append((tester, m.state, m.latched))
        return out


@pytest.mark.parametrize("tester", ["TA", "TB"])
@pytest.mark.parametrize("when", ["after", "before"])
def test_f1_a_tester_knocked_empty_by_the_close_reopens_with_a_real_door(cell, tester, when):
    door = KnockingDoor(Sched(first_on(tester)), when)
    out = assert_recovers(shift(cell, door=door, n=N3))
    (t, state, latched), = door.states
    assert latched and state == (FAULT if when == "after" else EMPTY), (door.states, out)
    assert out["blocked"] == [], out
    assert "cleared (door would not open)" not in ends(out), out
    knocked = [m for m in out["modules"] if "not_running" in m["failures"]]
    assert len(knocked) == 1, out
    # out of TA's lid box it is picked out, not tested; off TB's drawer tray it lies under the
    # box and an operator clears it (the fresh review of a819b22, finding 1)
    assert knocked[0]["end"] == ("cleared (knocked out of the nest)" if tester == "TB"
                                 else "rework_tray"), out


class _KnockMidTest(_Ctl):
    """The recovery controller, and a module knocked out of `knock_mid`'s tester `after` s into
    its test, the lid still latched (the test faults; nothing opens the lid)."""
    knock_mid: dict = {}

    def _tick(self, exclude=None) -> None:
        for name, after in list(self.knock_mid.items()):
            m = self.cell.machines[name]
            if m.state == RUNNING and self.now - m.started > after and m.part is not None:
                drop_far(self, m.part)
                del self.knock_mid[name]
        super()._tick(exclude)


def test_f1_a_test_faulted_under_a_latched_lid_reopens_with_a_real_door(cell, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_Ctl", _KnockMidTest)
    monkeypatch.setattr(_KnockMidTest, "knock_mid", {"TA": 6.0})
    out = assert_recovers(shift(cell, door=EnvDoor("feel_v2"), n=N3))
    assert out["blocked"] == [], out
    assert any(m["reason"] == "test_aborted" for m in out["modules"]), (ends(out), out["modules"])


class ProbeDoor(TeleDoor):
    """TeleDoor; right after TA's first close (its test running), the cell is asked to open TA:
    the probe door records whether the latch still holds when the door is called, and does
    nothing (a running test must keep its lid locked: open_tester must not release it)."""

    def __init__(self) -> None:
        super().__init__()
        self.probing, self.seen, self.after = False, [], None

    def move(self, ctl, tester, command) -> dict:
        m = ctl.cell.machines[tester]
        if self.probing:
            self.seen.append((m.state, m.latched))
            ctl.step(1)
            return {"probe": True}
        out = super().move(ctl, tester, command)
        if tester == "TA" and command == "close" and self.after is None:
            ctl.step_until(lambda: m.state == RUNNING, 1.0)
            self.probing = True
            try:
                ctl.open_tester("TA")
            finally:
                self.probing = False
            self.after = (m.state, m.latched)
        return out


def test_f1_open_tester_never_releases_a_running_test(cell):
    door = ProbeDoor()
    out = assert_recovers(shift(cell, door=door, n=N3))
    assert door.seen and all(s == (RUNNING, True) for s in door.seen), door.seen
    assert door.after == (RUNNING, True), door.after
    assert set(ends(out)) == {"pass_tray"}, out


# --- F2: take_back re-opens a drawer with the insertion's belief (taken with it open) -----------
class BeliefDoor(TeleDoor):
    """TeleDoor, recording at every drawer opening how far the cell's belief of the nest is from
    the nest as it stands (m)."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.errs: list = []

    def move(self, ctl, tester, command) -> dict:
        if command == "open" and ctl.cell.spots[tester].kind == "drawer":
            m = ctl.cell.machines[tester]
            b = ctl.beliefs[tester]
            self.errs.append(round(float(np.linalg.norm(b.origin[:2] - m.pocket_xyz()[:2])), 4))
        return super().move(ctl, tester, command)


def test_f2_every_drawer_opening_starts_from_a_belief_of_the_drawer_as_it_stands(cell):
    door = BeliefDoor(knock_close=Sched(first_on("TB")))
    out = assert_recovers(shift(cell, door=door, n=N3))
    # (off the drawer's tray, the knocked module is cleared by an operator, not reworked: the
    # fresh review of a819b22, finding 1)
    assert sum("not_running" in m["failures"] for m in out["modules"]) == 1, out
    assert len(door.errs) >= 2, door.errs
    assert max(door.errs) < 0.005, door.errs


# --- F5: the pick slot's second try starts facing the infeed ------------------------------------
class SidewaysMiss(TelePick):
    """TelePick, but module `module`'s first try misses with the hand moved `lateral` m sideways
    at the carry height (as a learned pick's episode can end); records the pick contract's
    before-checks at every call."""

    def __init__(self, module: int = 1, lateral: float = 0.04) -> None:
        super().__init__()
        self.module, self.lateral, self.before = module, lateral, []

    def pick(self, ctl, part, tester, again=False) -> dict:
        k = ctl.cell.module_of(part)
        job = {"part": part, "tester": tester, "again": again}
        self.before.append((k, bool(again), check_contract("pick", "before", ctl, job)))
        if k == self.module and not again:
            tcp = ctl.d.site_xpos[ctl.arm.tcp_site].copy()
            R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
            a = ctl.angle_of(tcp)
            side = np.array([-np.sin(a), np.cos(a), 0.0]) * self.lateral
            ctl.move_joints(ctl._solve(tcp + side, top_down_quat(closing_yaw(R)), ctl.q_cmd))
            return {"standin": "missed"}
        return super().pick(ctl, part, tester, again)


def test_f5_the_pick_slots_second_try_starts_facing_the_infeed(cell):
    pick = SidewaysMiss()
    out = assert_recovers(shift(cell, pick=pick, n=N3))
    again = [b for k, a, b in pick.before if a]
    assert len(again) == 1, pick.before
    assert all(b == [] for k, a, b in pick.before), pick.before
    assert set(ends(out)) == {"pass_tray"}, out


# --- F6: the not-seated path's final unload gets its second try ----------------------------------
def _unloads(ctl, k):
    return len(ctl.records[k].unloads)


def test_f6_a_module_not_seated_gets_a_second_unload_after_an_unjam_that_held(cell):
    # module 1 never seats; the unjam (its unload 0) holds, the final unload (1) does not
    ctl = shift(cell, insert=TeleInsert(Sched(module_is(1))),
                unload=TeleUnload(Sched(module_is(1, Sched({1})))), n=N3)
    out = assert_recovers(ctl)
    assert out["modules"][1]["end"] == "rework_tray", out
    assert out["modules"][1]["reason"] == "not_seated", out
    assert _unloads(ctl, 1) == 3, ctl.records[1].unloads


def test_f6_never_a_third_unload_after_an_unjam_that_did_not_hold(cell):
    ctl = shift(cell, insert=TeleInsert(Sched(module_is(1))),
                unload=TeleUnload(Sched(module_is(1))), n=N3)
    out = assert_recovers(ctl)
    assert out["modules"][1]["end"] == "cleared (jammed in the nest)", out
    assert _unloads(ctl, 1) == 2, ctl.records[1].unloads


class DropOffDrawer(TeleUnload):
    """TeleUnload, but the `knock_call`-th unload at the drawer TB fails and knocks the module off
    the drawer's tray (out of the hand's reach); records every unload the slot was sent on for a
    module that had fallen off a drawer (serve's comment: a pick there drove the arm round over
    the conveyor)."""

    def __init__(self, knock_call: int = 1) -> None:
        super().__init__()
        self.knock_call, self.tb_calls, self.sent_for_fallen = knock_call, 0, []

    def unload(self, ctl, part, tester, pull=None, seen=None) -> dict:
        if ctl.fell_out(part, tester):
            self.sent_for_fallen.append(ctl.cell.module_of(part))
        if tester == "TB":
            k, self.tb_calls = self.tb_calls, self.tb_calls + 1
            if k == self.knock_call:
                drop_far(ctl, part)
                ctl.step(2)
                return {"standin": "missed, knocked off"}
        return super().unload(ctl, part, tester, pull, seen)


def test_f6_no_second_unload_for_a_module_knocked_off_the_drawer(cell):
    # every insertion at TB fails; for TB's first module the unjam (TB unload 0) holds and the
    # final unload (TB unload 1) knocks it off the drawer's tray: no unload may be sent for it
    unload = DropOffDrawer(knock_call=1)
    insert = TeleInsert(Sched(lambda ctl, k, part=None, tester=None: tester == "TB"))
    ctl = shift(cell, insert=insert, unload=unload, n=N3)
    out = assert_recovers(ctl)
    assert any(r.tester == "TB" for r in ctl.records), out
    assert unload.tb_calls >= 2, out
    assert unload.sent_for_fallen == [], (unload.sent_for_fallen, out)


class RelatchingDoor(TeleDoor):
    """TeleDoor (which cannot release a latch), except that `fail`ing opens leave the lid pushed
    shut and latched, as the learned door's failed open did on TA at seed 551300 (d832398,
    v42_seed0: latched after the attempt, the second attempt never touched the handle); the
    second attempt opens only if the cell released the latch."""

    def __init__(self, fail: Sched) -> None:
        super().__init__()
        self.fail_open = fail

    def move(self, ctl, tester, command) -> dict:
        m = ctl.cell.machines[tester]
        if command == "open":
            if self.fail_open(ctl, tester=tester, command=command):
                self._slide(ctl, m, 0.0)
                ctl.d.eq_active[m.latch_eq] = 1
                m.m.eq_data[m.latch_eq, 0] = 0.0
                m._armed, m._peak_closing = False, 0.0
                ctl.step(3)
                return {"standin": "failed, latched"}
        return super().move(ctl, tester, command)


@pytest.mark.parametrize("state", ["empty", "done"])
def test_f1_a_second_door_attempt_after_a_failed_one_that_relatched(cell, state):
    # TA's first opening (at the shift's start: empty) or second (its module tested: done)
    # fails and leaves the lid latched; the second attempt must start unlatched
    calls = {"n": 0}

    def on(ctl, k, tester=None, command=None):
        if tester == "TA" and command == "open":
            calls["n"] += 1
            return calls["n"] == (1 if state == "empty" else 2)
        return False
    out = assert_recovers(shift(cell, door=RelatchingDoor(Sched(on)), n=N3))
    assert out["blocked"] == [], out
    assert set(ends(out)) == {"pass_tray"}, out


# --- the fresh review of a819b22 (2026-12-19) ------------------------------------------------------
# Finding 1: since F1 (open_tester releases the latch of a tester with no test running) two
# unloads are reachable with a module knocked off TB's drawer tray: take_back's, and take_out's at
# FAULT (a faulted tester keeps the module it lost, so take_out's guard, read only when the tester
# had no module, was skipped). Neither may send the unload slot under the box.
class FallenWatch(TeleUnload):
    """TeleUnload, recording every unload the slot is sent on for a module that has fallen off a
    drawer's tray (`fell_out`: on the bench under the box, out of the hand's reach; the stand-in
    would teleport it back into the hand)."""

    def __init__(self) -> None:
        super().__init__()
        self.sent_for_fallen: list = []

    def unload(self, ctl, part, tester, pull=None, seen=None) -> dict:
        if ctl.fell_out(part, tester):
            self.sent_for_fallen.append(ctl.cell.module_of(part))
        return super().unload(ctl, part, tester, pull, seen)


def test_r1_take_back_sends_no_unload_for_a_module_knocked_off_the_drawer(cell):
    # TB's first close knocks its module off the drawer's tray; the drawer latches on an empty
    # nest (its test does not start): take_back opens it, and an operator clears the module
    unload = FallenWatch()
    ctl = shift(cell, door=TeleDoor(knock_close=Sched(first_on("TB"))), unload=unload, n=N3)
    out = assert_recovers(ctl)
    assert unload.sent_for_fallen == [], (unload.sent_for_fallen, out)
    knocked = [m for m in out["modules"] if "not_running" in m["failures"]]
    assert [m["end"] for m in knocked] == ["cleared (knocked out of the nest)"], out
    assert out["blocked"] == [], out


def test_r1_take_out_at_fault_sends_no_unload_for_a_module_knocked_off_the_drawer(cell,
                                                                                 monkeypatch):
    # TB's module is knocked off the drawer's tray 6 s into its test, the drawer latched: the test
    # faults, and the tester keeps the module; open_tester releases the latch, and take_out has
    # an operator clear the module and acknowledges the tester (else it stays at FAULT)
    monkeypatch.setattr(sys.modules[__name__], "_Ctl", _KnockMidTest)
    monkeypatch.setattr(_KnockMidTest, "knock_mid", {"TB": 6.0})
    unload = FallenWatch()
    ctl = shift(cell, unload=unload, n=N3)
    out = assert_recovers(ctl)
    assert unload.sent_for_fallen == [], (unload.sent_for_fallen, out)
    tb = [r for r in ctl.records if r.tester == "TB"]
    assert [r.test_result for r in tb] == ["fault"], out
    assert out["modules"][tb[0].index]["end"] == "cleared (knocked out of the nest)", out
    assert out["blocked"] == [] and ctl.cell.machines["TB"].state == EMPTY, out


# Finding 4: the shift's end judged the FAIL bin without letting it come to rest. `sort` checks
# 0.2 s after a drop; a module still moving then (out of the bin later) kept its FAIL-bin record
# when that drop was the shift's last action, as nothing stepped before the end-of-shift check.
class TeleBouncePlace(TelePlace):
    """TelePlace, but the FAIL-bin place on `bounce`'s schedule (counting FAIL-bin places only)
    throws the lowest-numbered other module in the bin up and out over its wall (a drop that
    sent a module stacked there tumbling out): over the bin's footprint still when `sort` checks
    0.2 s after the drop, on the bench beside the bin about 0.36 s after it."""
    name = "tele_bounce_place"

    def __init__(self, bounce: Sched, out: float = 0.45, up: float = 1.5) -> None:
        super().__init__()
        self.bounce, self.out, self.up = bounce, out, up
        self.thrown, self.seen = None, []

    def place(self, ctl, part, target) -> dict:
        res = super().place(ctl, part, target)
        cell, d = ctl.cell, ctl.d
        if target["where"] == "fail_bin" and self.bounce(ctl, part=part):
            inside = [c for c in cell.cubes if c is not part
                      and cell.module_of(c) is not None and cell.in_bin(c)]
            if inside:
                c = min(inside, key=cell.module_of)
                u = d.xmat[ctl.m.body("reject_bin").id].reshape(3, 3)[:, 0]  # through a wall
                _set_pose(cell, c, [*cell.reject_xy, 0.12], 0.0)
                d.qvel[c.qvel:c.qvel + 3] = [self.out * u[0], self.out * u[1], self.up]
                self.thrown = cell.module_of(c)
        return res


def test_r4_a_module_still_moving_after_the_shifts_last_drop_is_judged_at_rest(cell):
    # every module fails its test; the shift's last action, its third place into the FAIL bin,
    # throws module 0 out over the bin's wall: in the air over the bin's footprint at sort's
    # check, on the bench after it. The shift's end judges the bin at rest: module 0 is cleared,
    # and the cell, left alone after the shift, still agrees with the shift's records
    place = TeleBouncePlace(Sched({2}))
    ctl = shift(cell, bad=(0, 1, 2), place=place, n=N3)
    assert place.bounce.failed == 1 and place.thrown == 0, place.thrown
    last = max(ctl.records, key=lambda r: r.t_sorted)
    assert last.sorted_to == "fail_bin" and last.places[-1]["ok"], ctl.records
    ctl.step(40)                  # the cell after the shift, left alone for 2 s
    out = assert_recovers(ctl)
    assert ends(out) == ["cleared (knocked out of the fail_bin)", "fail_bin", "fail_bin"], out
