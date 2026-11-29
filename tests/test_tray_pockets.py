"""v4.2: the trays' physical pockets (simulation/test_cell.py, TestCellConfig.tray_walls) and the
place squared to the tray (control/test_cell.py, TestCellController.squared_yaw). The
defaults keep v4.1's drawn trays and v4.1's place."""

import mujoco
import numpy as np
import pytest

from polypanda.control.test_cell import TestCellController
from polypanda.simulation.scenes import cube_yaw
from polypanda.simulation.test_cell import (
    TestCell,
    TestCellConfig,
    pocket_holding,
    tray_frame,
)
from polypanda.simulation.workcell import _yaw_quat

C = 0.001                              # the v4.2 pockets' clearance per side


@pytest.fixture(scope="module")
def walled():
    cell = TestCell.build(TestCellConfig(dressing=False, tray_walls=True, tray_clearance=C))
    yield cell
    cell.close()


def _tray_geoms(model, which):
    root = model.body(f"{which}_tray").id
    return [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == root
            and model.geom_bodyid[g] != 0]


def _stand(cell, k, xy, z, yaw):
    cube, d = cell.cubes[k], cell.data
    if cell.attached(cube):
        cell.detach(cube)
    d.qpos[cube.qpos:cube.qpos + 7] = [*xy, z, *_yaw_quat(yaw)]
    d.qvel[cube.qvel:cube.qvel + 6] = 0.0
    mujoco.mj_forward(cell.model, d)
    return cube


def _settle(cell, steps=500):
    for _ in range(steps):
        mujoco.mj_step(cell.model, cell.data)


# --- the defaults: v4.1's drawn trays and place, unchanged -------------------------------------
def test_the_default_trays_are_drawn_only_and_ignore_the_pocket_fields():
    cfg = TestCellConfig(dressing=False)
    assert not cfg.tray_walls
    a = TestCell.build(cfg)
    # the pocket fields do nothing while the walls are off
    b = TestCell.build(TestCellConfig(dressing=False, tray_clearance=0.003, tray_chamfer=0.0,
                                      tray_wall=0.006, tray_wall_height=0.012))
    try:
        for which, n in (("pass", 1 + 3 + 5 + 1), ("rework", 1 + 3 + 3 + 1)):
            geoms = _tray_geoms(a.model, which)
            assert len(geoms) == n
            assert not a.model.geom_contype[geoms].any()
            assert not a.model.geom_conaffinity[geoms].any()
        assert a.model.nbody == b.model.nbody and a.model.ngeom == b.model.ngeom
        for name in ("geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
                     "geom_solref", "geom_solimp", "geom_rgba", "body_pos", "body_quat"):
            assert np.array_equal(getattr(a.model, name), getattr(b.model, name)), name
        ctl = TestCellController(a, nest_belief="true")
        assert ctl.square_place is False
    finally:
        a.close()
        b.close()


def test_pocket_fields_are_checked():
    with pytest.raises(ValueError):
        TestCellConfig(tray_walls=True, tray_clearance=0.0001)
    with pytest.raises(ValueError):
        TestCellConfig(tray_walls=True, tray_chamfer=0.007)
    with pytest.raises(ValueError):
        TestCellConfig(tray_walls=True, tray_clearance=0.02)
    TestCellConfig(tray_clearance=0.0001)          # (not checked with the walls off)


# --- in-pocket detection -------------------------------------------------------------------------
def test_in_pocket_is_on_the_floor_upright_and_inside_the_walls():
    cfg = TestCellConfig(tray_walls=True, tray_clearance=C)
    origin, R = tray_frame(cfg, "pass", 5)
    up = origin + [0.0, 0.0, 0.03]

    def at(local, tilt_deg=0.0, which="pass"):
        t = np.radians(tilt_deg)
        Rm = R @ np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        return pocket_holding(cfg, which, up + R @ np.asarray(local), Rm, 0.03)

    assert at([0.0, 0.0, 0.0]) == 5
    assert at([0.0009, -0.0009, 0.0]) == 5                 # anywhere within the clearance
    assert at([0.0, 0.0, 0.002]) is None                   # held up (on a wall or the lead-in)
    assert at([0.0, 0.0, 0.0], tilt_deg=5.0) is None       # leaning
    assert at([0.0, 0.0, 0.0], tilt_deg=2.0) == 5
    assert at([0.003, 0.0, 0.0]) is None                   # through a wall: not in it
    assert at([0.0, 0.075, 0.0]) == 6                      # the next pocket across
    assert pocket_holding(cfg, "rework", up, R, 0.03) is None


def test_a_module_dropped_in_rests_in_its_pocket_and_one_on_the_walls_does_not(walled):
    cell = walled
    cfg = cell.cell_config
    cell.reset_shift([])
    a = np.radians(cfg.tray.angle)
    origin, R = tray_frame(cfg, "pass", 0)
    inside = _stand(cell, 0, origin[:2], origin[2] + 0.0305, a)          # 0.5 mm over its floor
    o1, _ = tray_frame(cfg, "pass", 1)
    # one 4 mm off centre (past the clearance and the 1.5 mm lead-in), set on the walls' top
    stuck = _stand(cell, 1, o1[:2] + R[:2, 0] * 0.004, cfg.tray_wall_height + 0.0305, a)
    _settle(cell)
    assert cell.pocket_of(inside) == 0 and cell.in_pocket(inside) == 0
    z = cell.data.xpos[inside.body][2]
    assert z == pytest.approx(cfg.tray_floor_top + 0.03, abs=0.0005)      # on the tray's floor
    assert cell.pocket_of(stuck) is None
    assert cell.free_pocket() == 2               # 0 is taken, and so is 1 (stuck on its walls)
    for k in (0, 1):
        cell.release(k)
    assert cell.free_pocket() == 0


# --- the place, squared to the tray --------------------------------------------------------------
def _held(cell, ctl):
    """Body 0's module, picked off the REWORK tray's floor between its pockets, at the vision
    station (as tests/test_test_cell's _presented), the arm back in the carry posture."""
    cfg = cell.cell_config
    vision = cfg.vision
    z = cfg.tray_floor_top + 0.03
    cube = _stand(cell, 0, cell.vision_xy, z, np.radians(vision.angle))
    ctl.q_cmd = ctl.home.copy()
    ctl.to_carry()
    ctl.go_station(vision)
    _stand(cell, 0, cell.vision_xy, z, np.radians(vision.angle))
    ctl.pick(cube)
    assert cell.attached(cube)
    return cube


@pytest.mark.parametrize("pocket", [0, 5])          # an outer column (14 deg) and a middle one
def test_the_fixed_place_sets_a_module_into_a_real_pocket(walled, pocket):
    cell = walled
    cfg = cell.cell_config
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true")
    assert ctl.square_place is True                  # on with the walls
    cube = _held(cell, ctl)
    ctl.drive_to(cfg.tray.stop)
    ctl.place_at(cube, cell.tray("pass")[pocket], np.radians(cfg.tray.angle), cfg.tray_floor_top)
    ctl.step(ctl.settle_steps)
    assert cell.pocket_of(cube) == pocket
    rel = (cube_yaw(cell.data, cube) - np.radians(cfg.tray.angle) + np.pi / 4) % (np.pi / 2)
    assert abs(rel - np.pi / 4) < np.radians(1.0)    # square to the tray within 1 deg


def test_v41s_place_turns_the_module_by_the_pockets_bearing(walled):
    """Today's place (square_place off) on pocket 0, 14 deg off the tray's axis as seen from the
    base: the module arrives turned and does not go into a 1 mm pocket."""
    cell = walled
    cfg = cell.cell_config
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true", square_place=False)
    cube = _held(cell, ctl)
    ctl.drive_to(cfg.tray.stop)
    ctl.place_at(cube, cell.tray("pass")[0], None, cfg.tray_floor_top)
    ctl.step(ctl.settle_steps)
    rel = (cube_yaw(cell.data, cube) - np.radians(cfg.tray.angle) + np.pi / 4) % (np.pi / 2)
    assert abs(rel - np.pi / 4) > np.radians(5.0)
    assert cell.pocket_of(cube) is None
