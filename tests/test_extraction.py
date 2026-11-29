"""v4.2: the unload's pull out of a tight test nest (control/extraction.py, ScriptedTending.unload's
`pull`) and the cell's nest-force watch during the unload (TestCellController.unload)."""

import mujoco
import numpy as np
import pytest

from polypanda.control.extraction import PULLS, CompliantPullConfig, NestForceWatch, part_bottom
from polypanda.control.ik import top_down_quat
from polypanda.control.test_cell import ModuleRecord, TestCellController
from polypanda.environments.grasp import GRIPPER_CLOSED
from polypanda.simulation.scenes import cube_yaw
from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers
from polypanda.simulation.workcell import _yaw_quat

TESTERS = ("TA", "TB", "TC")        # the planned lid, drawer and pneumatic testers


@pytest.fixture(scope="module")
def cell():
    c = TestCell.build(cell_config(dressing=False, testers=planned_testers()))
    yield c
    c.close()


def _seated(cell, name: str, unload: str = "script", offset=(0.8, -0.8)):
    """A controller at tester `name`'s stop in the carry posture, the tester open (a drawer held
    at its stop by its index pin), and a module seated in its nest, its key in the slot, moved
    within the nest's clearance by `offset` (times the clearance, nest frame: the test leaves a
    module wherever the insertion left it). Body 0 carries the shift's module 0."""
    m, d = cell.model, cell.data
    ctl = TestCellController(cell, nest_belief="true", unload=unload)
    cell.reset_shift([])
    cell.body_module[0] = 0
    ctl.records = [ModuleRecord.of(0, ModuleTruth("m0", True))]
    mach = cell.machines[name]
    ctl.to_carry()
    ctl.go_to(name)
    if mach.cfg.kind == "pneumatic":
        assert mach.request_open() and ctl.step_until(lambda: ctl.opened(name), 6.0)
    else:
        d.qpos[mach.door_qpos] = mach.cfg.travel
        mujoco.mj_forward(m, d)
        if mach.cfg.kind == "drawer":
            assert mach.index_open()
    ctl.measure(name)
    part = cell.cubes[0]
    p = mach.pocket_xyz()
    R = d.xmat[mach.nest_body].reshape(3, 3)
    yaw = np.arctan2(R[1, 0], R[0, 0]) + mach.cfg.key_yaw              # its rib in the slot
    off = R[:2, :2] @ np.asarray(offset, dtype=float) * mach.cfg.clearance
    d.qpos[part.qpos:part.qpos + 7] = [p[0] + off[0], p[1] + off[1],
                                       p[2] + part.half_size[2] + 0.0005, *_yaw_quat(yaw)]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    ctl.step(10)
    assert mach.in_pocket(part)[1]
    return ctl, part


def _v41_unload(ctl, cube, name) -> None:
    """ScriptedTending.unload as v4.1 shipped it (main at 94df9e8), verbatim: the reference that
    the default pull must reproduce step for step."""
    b = ctl.beliefs.get(name) if name is not None else None
    if b is None or b.config.kind != "drawer":
        ctl.pick(cube)
        return
    c = ctl.d.xpos[cube.body].copy()
    angle = ctl.angle_of(c)
    carry = ctl.carry_yaw(angle)
    faces = cube_yaw(ctl.d, cube)
    turns = [t for k in range(4) for t in ctl._wrist_turns(
        faces + k * np.pi / 2 - carry, ctl.q_cmd[6], carry, ctl.hand_axis(b))]
    if not turns:
        ctl.pick(cube)
        return
    turn = min(turns, key=abs)
    yaw = carry + turn
    z_carry = ctl.config.carry_height
    seed = ctl.q_cmd.copy()
    seed[6] -= turn
    ctl.move_joints(ctl._solve([c[0], c[1], z_carry], top_down_quat(yaw), seed))
    ctl.vertical(c[:2], c[2], yaw)
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    ctl.cell.attach(cube)
    ctl.vertical(c[:2], z_carry, yaw)
    q = ctl.carry.copy()
    q[0] += angle
    ctl.move_joints(q, rate=1.0)


def _state(ctl) -> tuple:
    d = ctl.d
    return (float(d.time), d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(),
            ctl.q_cmd.copy(), float(ctl.grip))


@pytest.mark.parametrize("name", TESTERS)
def test_the_default_unload_is_v41s_bit_for_bit(cell, name):
    """The default pull is v4.1's: from the same start, the cell's unload now (with its nest-force
    watch stepping the physics 2 ms at a time) leaves the simulation exactly (bit for bit) where
    v4.1's unload left it, so v4.1's results stay reproducible."""
    ctl, part = _seated(cell, name)
    _v41_unload(ctl, part, name)
    ref = _state(ctl)
    ctl, part = _seated(cell, name)
    assert ctl.pull == "script" and type(ctl).pull == "script"
    ctl.unload(part, name)
    now = _state(ctl)
    assert now[0] == ref[0] and now[-1] == ref[-1]
    for a, b in zip(now[1:-1], ref[1:-1], strict=True):
        assert np.array_equal(a, b)
    (u,) = ctl.records[0].unloads             # ... and the watch recorded what it saw
    assert u["tester"] == name and u["pull"] == "script" and u["held"]
    assert u["peak_force"] >= u["peak_force_50ms"] >= 0.0 and "compliant" not in u


@pytest.mark.parametrize("name", TESTERS)
def test_the_compliant_pull_clears_a_seated_module(cell, name):
    """The compliant pull takes a seated module (pushed within its clearance) out of a lid, a
    drawer and a pneumatic tester's nest, held, up to the carry height, gently: the nest force
    stays low at every 2 ms step, and the compliant phase hands over well before its limit."""
    ctl, part = _seated(cell, name, unload="compliant")
    mach = cell.machines[name]
    rim = mach.pocket_xyz()[2] + mach.cfg.pocket_depth
    ctl.unload(part, name)
    assert cell.attached(part)
    assert part_bottom(ctl.d, part) - rim > 0.15                     # up at the carry height
    (u,) = ctl.records[0].unloads
    assert u["pull"] == "compliant" and u["held"]
    assert u["peak_force"] < 15.0, u
    assert not u["compliant"]["timed_out"]
    assert 0 < u["compliant"]["steps"] < CompliantPullConfig().max_steps


def test_the_watch_measures_the_insertion_envs_nest_force(cell):
    """NestForceWatch's nest force is the insertion env's (InsertionEnv.nest_force: the module
    against the tester, a drawer's tray, the bench under a nest on the bench)."""
    from polypanda.environments.insertion import InsertionEnv
    env = InsertionEnv(scene=cell)
    for name in ("TA", "TB"):
        ctl, part = _seated(cell, name)
        env.use_part(part)
        env.tester = name
        watch = NestForceWatch(cell, part, name)
        ctl.physics_hook = watch.physics
        try:
            ctl.step(2)
        finally:
            ctl.physics_hook = None
        assert watch.force() > 0.0                                   # it rests on the floor
        assert watch.force() == pytest.approx(env.nest_force(), rel=1e-9, abs=1e-9)
        assert watch.peak >= watch.force()


def test_the_pull_is_checked(cell):
    assert PULLS == ("script", "compliant")
    with pytest.raises(ValueError):
        TestCellController(cell, unload="yank")
    ctl, part = _seated(cell, "TA")
    with pytest.raises(ValueError):
        ctl.unload(part, "TA", pull="yank")
