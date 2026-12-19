"""Bug hunt review (d832398): one test per finding, each failing before its patch and passing
after it, in the failure-recovery suite's shifts (tests/test_cell_recovery.py's stand-ins,
teleports and faked cameras). F1 uses the real feel_v2 door (DoorEnv on the tester), because the
recovery suite's TeleDoor unlatches the door itself on every open and so cannot see F1."""

from __future__ import annotations

import numpy as np
import pytest
import test_cell_recovery as rc
from test_cell_recovery import (
    Sched,
    TeleDoor,
    TeleInsert,
    TelePick,
    TeleUnload,
    assert_recovers,
    drop_far,
    ends,
    module_is,
    shift,
)

from polypanda.control.cell_actors import check_contract
from polypanda.control.ik import closing_yaw, top_down_quat
from polypanda.control.test_cell import EnvDoor
from polypanda.simulation.machine import EMPTY, FAULT, RUNNING

N3 = 3


@pytest.fixture(scope="module")
def cell():
    c = rc.TestCell.build(rc.cell_config(cycle_s=rc.CYCLE, dressing=False,
                                         testers=rc.planned_testers(rc.CYCLE), tray_walls=True))
    yield c
    c.close()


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
    assert sum(m["reason"] == "not_running" for m in out["modules"]) == 1, out


class _KnockMidTest(rc._Ctl):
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
    monkeypatch.setattr(rc, "_Ctl", _KnockMidTest)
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
    assert sum(m["reason"] == "not_running" for m in out["modules"]) == 1, out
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
    """TeleDoor (which releases the latch itself on every open: the recovery suite's stand-in),
    except that `fail`ing opens leave the lid pushed shut and latched, as the learned door's
    failed open did on TA at seed 551300 (d832398, v42_seed0: latched after the attempt, the
    second attempt never touched the handle); the other opens do NOT release a latch (as the
    real door actors cannot), so the second attempt opens only if the cell released it."""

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
            if m.latched:
                ctl.step(3)
                return {"standin": "latched: cannot open"}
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
