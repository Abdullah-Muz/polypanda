"""v4.3 phase 2: the pluggable scheduler of the physics cell (control/cell_scheduler.py,
TestCellController(scheduler="policy")), docs/v4_3_plan.md section 5.2.

- **Bit for bit:** the existing schedulers' shifts are unchanged. tests/data/
  v43_reference_shifts.json holds the fingerprints of two 3-module shifts run before
  `scheduler="policy"` existed (scripts/v43_reference_shifts.py, at 3b4d2db): v4.1's scripted
  cell with longest waiting, and the v4.2 fair cell with svf.
- **The policy path:** a policy that serves the tester with the shortest expected visit (the
  observation's own visit times) plays the fair cell's svf shift exactly, bit for bit, through
  `scheduler="policy"`; every decision is logged, with svf's choice beside it.
- **Observation equivalence:** at every decision of that physics shift, the cell model's state
  rebuilt from the controller's raw readings gives the same observation, mask and abstract state
  as the physics cell's own builder (`physics_state`), so a policy trained in the model sees the
  physics cell as the model would.

The physics shifts need the project's machine's exact floating point and the cell's EGL
renderer (MUJOCO_GL=egl, as the cell's shifts run)."""

import importlib.util
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from polypanda.control.cell_scheduler import PolicyScheduler, make_scheduler
from polypanda.control.test_cell import SCHEDULERS, TestCellController
from polypanda.scheduling.cell import Cell, Scenario, Shift
from polypanda.scheduling.disturb import DisturbedCell
from polypanda.scheduling.observation import mask_of, observe_state, state_of
from polypanda.scheduling.timing import TESTERS, Timing
from polypanda.simulation.test_cell import TestCell, cell_config, planned_testers

ROOT = Path(__file__).resolve().parents[1]
EXACT = pytest.mark.skipif(os.environ.get("CI") == "true" or os.environ.get("MUJOCO_GL") != "egl",
                           reason="exact floating point of the project's WSL machine, MUJOCO_GL "
                                  "egl")
_spec = importlib.util.spec_from_file_location("v43_reference_shifts",
                                               ROOT / "scripts" / "v43_reference_shifts.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)
REFERENCE = __import__("json").loads((ROOT / "tests/data/v43_reference_shifts.json").read_text())


def shortest_visit(obs: np.ndarray, mask: np.ndarray) -> int:
    """A stand-in policy: the action whose expected visit time (the observation's last six) is
    shortest, among the valid ones: svf, read off the observation."""
    return int(np.argmin(np.where(mask, obs[-6:], np.inf)))


# --- the option ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cell():
    c = TestCell.build(cell_config(dressing=False, testers=planned_testers(), tray_walls=True,
                                   grasp_torquescale=5.0))
    yield c
    c.close()


def test_the_policy_scheduler_is_an_option_off_by_default(cell):
    assert SCHEDULERS == ("lw", "svf", "policy") and TestCellController.scheduler == "lw"
    timing = ROOT / ref.TIMING
    with pytest.raises(ValueError, match="visit_times"):
        TestCellController(cell, scheduler="policy", policy=shortest_visit)
    with pytest.raises(ValueError, match="needs a policy"):
        TestCellController(cell, scheduler="policy", visit_times=timing)
    with pytest.raises(ValueError, match="only with scheduler 'policy'"):
        TestCellController(cell, scheduler="svf", visit_times=timing, policy=shortest_visit)
    with pytest.raises(ValueError, match="run:"):
        make_scheduler("runs/x")
    ctl = TestCellController(cell, scheduler="policy", visit_times=timing, policy=shortest_visit)
    assert isinstance(ctl.policy, PolicyScheduler) and isinstance(ctl.visit_times, Timing)
    assert ctl.decisions == []

    class Fixed:                                    # any CellScheduler plugs in as it is
        name = "fixed"

        def choose(self, ctl):
            return "TB"

    assert TestCellController(cell, scheduler="policy", visit_times=timing,
                              policy=Fixed()).choose() == "TB"


# --- the existing schedulers, bit for bit ------------------------------------------------------
@EXACT
@pytest.mark.parametrize("name", ["v41_lw", "fair_svf"])
def test_the_existing_schedulers_shifts_are_unchanged_bit_for_bit(name):
    from polypanda.evaluation.test_cell import run_shift
    r = REFERENCE["shifts"][name]
    out = run_shift(**ref.build(r["kwargs"]))
    assert "decisions" not in out
    assert ref.fingerprint(out) == r["fingerprint"]


# --- the policy path, the decision log and the observation's equivalence ----------------------
def model_cell(raw: dict, tm: Timing) -> Cell:
    """The cell model in the state of the physics controller's raw readings at a decision (the
    model's own fields, set as the model keeps them)."""
    n = raw["n"]
    cycles = [raw["testers"][k]["cycle_s"] for k in TESTERS]
    sh = Shift(Scenario(name="replay", n_modules=n, fixed_test=cycles[0]), tm, 0)
    sh.nominal = [cycles]                             # (each tester's own test time)
    blocked = [TESTERS.index(b) for b in raw["blocked"]]
    c = Cell(sh)
    if blocked:
        c = DisturbedCell(sh)
        c.blocked = blocked[0]
    c.t, c.loc, c.conv = raw["now"], raw["where"], n - raw["to_fetch"]
    module = 0
    for k, name in enumerate(TESTERS):
        r = raw["testers"][name]
        if r["state"] == "running" and r["part"]:
            c.mod[k], c.latch[k] = module, r["started"]
            c.done[k] = max(r["started"] + r["cycle_s"], raw["now"] + 1e-6)   # (hidden)
        elif r["state"] in ("done", "fault"):
            c.mod[k], c.latch[k], c.done[k] = module, r["started"], r["ready_since"]
        elif r["state"] == "empty":
            c.mod[k], c.opened[k], c.since[k] = -1, r["opened"], r["ready_since"]
        else:
            raise AssertionError(f"tester {name} {r['state']} at a decision")
        if c.mod[k] >= 0:
            c.ntest[module] = 1
            module += 1
    return c


@EXACT
def test_a_policy_plays_svfs_shift_through_the_policy_path_and_the_model_sees_the_same():
    from polypanda.evaluation.test_cell import run_shift
    r = REFERENCE["shifts"]["fair_svf"]
    kw = ref.build(r["kwargs"]) | {"scheduler": "policy", "policy": shortest_visit}
    out = run_shift(**kw)
    assert out["config"]["scheduler"] == "policy"
    assert ref.fingerprint(out) == r["fingerprint"]          # svf's shift, bit for bit
    decisions = out["decisions"]
    assert len(decisions) >= 4
    assert any(d["wait"] for d in decisions)                 # (a running tester waited at)
    tm = Timing.read(kw["visit_times"])
    for d in decisions:
        assert d["valid"] and d["tester"] == d["svf"]
        assert d["tester"] == TESTERS[d["action"] // 2]
        c = model_cell(d["raw"], tm)
        s = state_of(c)
        np.testing.assert_array_equal(observe_state(s, tm),
                                      np.asarray(d["obs"], dtype=np.float32))
        assert mask_of(s).astype(int).tolist() == d["mask"]
        physics = dict(d["state"])
        model = asdict(s)
        assert (physics.pop("buffer_cap"), model.pop("buffer_cap")) == (0, 2)  # (no retests)
        assert _plain(model) == _plain(physics)


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    return x
