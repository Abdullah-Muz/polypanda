"""v4.2's fair-baseline options (docs/v4_2_baselines.md): the stiffer grasp assist
(`grasp_torquescale`), realistic sensing (TestCellController(sensing="realistic"),
control/sensing.py) and the strengthened tray place (control/tray_place.py). All off by default;
the defaults reproduce v4.1 bit for bit (checked here against verbatim copies of v4.1's picks)."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from polypanda.control.ik import grasp_closing_yaw, top_down_quat
from polypanda.control.sensing import CameraModel, in_hand_truth
from polypanda.control.test_cell import ModuleRecord, TestCellController
from polypanda.control.tray_place import Pocket, TrayForceWatch, TrayPlaceConfig, place_in_pocket
from polypanda.environments.grasp import GRIPPER_CLOSED
from polypanda.environments.insertion import InsertionConfig, InsertionEnv
from polypanda.simulation.machine import rib_geom
from polypanda.simulation.scenes import cube_yaw
from polypanda.simulation.test_cell import ModuleTruth, TestCell, TestCellConfig, tray_frame
from polypanda.simulation.workcell import WorkcellConfig, _yaw_quat

C = 0.001                                   # the v4.2 pockets' clearance per side
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


@pytest.fixture(scope="module")
def walled():
    cell = TestCell.build(TestCellConfig(dressing=False, tray_walls=True, tray_clearance=C))
    yield cell
    cell.close()


def _stand(cell, xy, z, yaw):
    cube, d = cell.cubes[0], cell.data
    if cell.attached(cube):
        cell.detach(cube)
    d.qpos[cube.qpos:cube.qpos + 7] = [*xy, z, *_yaw_quat(yaw)]
    d.qvel[cube.qvel:cube.qvel + 6] = 0.0
    mujoco.mj_forward(cell.model, d)
    return cube


def _at_vision(cell, ctl, yaw_off=0.07):
    """Body 0's module standing on the REWORK tray's floor between its pockets at the vision
    station (turned `yaw_off` from the station's angle), the arm in the carry posture over it."""
    cfg = cell.cell_config
    z = cfg.tray_floor_top + 0.03
    yaw = np.radians(cfg.vision.angle) + yaw_off
    _stand(cell, cell.vision_xy, z, yaw)
    ctl.q_cmd = ctl.home.copy()
    ctl.to_carry()
    ctl.go_station(cfg.vision)
    return _stand(cell, cell.vision_xy, z, yaw)


# --- the defaults ---------------------------------------------------------------------------------
def test_the_options_are_off_by_default(walled):
    assert WorkcellConfig().grasp_torquescale == 1.0
    assert TestCellConfig().grasp_torquescale == 1.0
    assert TestCellConfig().line_config().cell.grasp_torquescale == 1.0
    assert not TrayPlaceConfig().guarded and TrayPlaceConfig().retries == 0
    ctl = TestCellController(walled, nest_belief="true")
    assert ctl.sensing == "truth" and not ctl.tray_place_on
    assert ctl.seen(walled.cubes[0]) is None
    with pytest.raises(ValueError):
        TestCellController(walled, sensing="exact")


def _v41_pick(ctl, cube) -> None:
    """ScriptedCell.pick as v4.1 shipped it (main at b451562), verbatim."""
    c = ctl.d.xpos[cube.body].copy()
    angle = ctl.angle_of(c)
    carry_yaw = ctl.carry_yaw(angle)
    yaw = grasp_closing_yaw(cube_yaw(ctl.d, cube), carry_yaw)
    z_carry = ctl.config.carry_height
    ctl.move_joints(ctl._solve([c[0], c[1], z_carry], top_down_quat(yaw), ctl.q_cmd))
    ctl.vertical(c[:2], c[2], yaw)
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    ctl.cell.attach(cube)
    ctl.vertical(c[:2], z_carry, yaw)
    q = ctl.carry.copy()
    q[0] += angle
    ctl.move_joints(q, rate=1.0)


def _v41_keyed_grasp(ctl, cube, name):
    """ScriptedTending.keyed_grasp as v4.1 shipped it, verbatim."""
    b = ctl.beliefs[name]
    slot = b.yaw + b.config.key_yaw
    rib = ctl.rib_yaw(cube)
    carry_pick = ctl.carry_yaw(ctl.angle_of(ctl.d.xpos[cube.body]))
    carry_load = ctl.carry_yaw(ctl.angle_of(b.origin))
    best = None
    for k in range(4):
        g = rib + k * np.pi / 2
        for pick_turn in ctl._wrist_turns(g - carry_pick, ctl.carry[6]):
            load_turns = ctl._wrist_turns(slot - (carry_load + rib - g), ctl.carry[6],
                                          carry_load, ctl.hand_axis(b))
            if load_turns:
                cost = abs(pick_turn) + abs(load_turns[0])
                if best is None or cost < best[0]:
                    best = (cost, carry_pick + pick_turn, pick_turn)
    return None if best is None else best[1:]


def _v41_pick_for(ctl, cube, name) -> None:
    """ScriptedTending.pick_for as v4.1 shipped it, verbatim (with the verbatim helpers)."""
    b = ctl.beliefs[name]
    grasp = (_v41_keyed_grasp(ctl, cube, name)
             if b.config.keyed and rib_geom(ctl.m, cube) >= 0 else None)
    if grasp is None:
        _v41_pick(ctl, cube)
        return
    yaw, pick_turn = grasp
    c = ctl.d.xpos[cube.body].copy()
    angle = ctl.angle_of(c)
    z_carry = ctl.config.carry_height
    seed = ctl.q_cmd.copy()
    seed[6] -= pick_turn
    ctl.move_joints(ctl._solve([c[0], c[1], z_carry], top_down_quat(yaw), seed))
    ctl.vertical(c[:2], c[2], yaw)
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    ctl.cell.attach(cube)
    ctl.vertical(c[:2], z_carry, yaw)
    q = ctl.carry.copy()
    q[0] += angle
    ctl.move_joints(q, rate=1.0)


def _snapshot(cell, ctl):
    s = np.zeros(mujoco.mj_stateSize(cell.model, SPEC))
    mujoco.mj_getState(cell.model, cell.data, s, SPEC)
    return s, ctl.q_cmd.copy(), ctl.grip


def _restore(cell, ctl, snap) -> None:
    mujoco.mj_setState(cell.model, cell.data, snap[0], SPEC)
    mujoco.mj_forward(cell.model, cell.data)
    ctl.q_cmd, ctl.grip = snap[1].copy(), snap[2]


def _after(cell, ctl):
    d = cell.data
    return (d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(), float(d.time),
            ctl.q_cmd.copy(), cell.model.eq_data.copy(), d.eq_active.copy())


@pytest.mark.parametrize("how", ["pick", "pick_for"])
def test_the_default_picks_are_v41s_bit_for_bit(walled, how):
    """TestCellController's pick and keyed pick (sensing "truth") against verbatim copies of
    v4.1's, from the same state: positions, velocities, warm start, time, commands, the weld."""
    cell = walled
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true")
    cube = _at_vision(cell, ctl)
    snap = _snapshot(cell, ctl)
    getattr(ctl, how)(*((cube,) if how == "pick" else (cube, "TA")))
    new = _after(cell, ctl)
    assert cell.attached(cube)
    _restore(cell, ctl, snap)
    cell.detach()
    (_v41_pick(ctl, cube) if how == "pick" else _v41_pick_for(ctl, cube, "TA"))
    old = _after(cell, ctl)
    for a, b in zip(new, old, strict=True):
        assert np.array_equal(a, b)


def test_the_grasp_assist_engages_with_its_torquescale():
    env = InsertionEnv(InsertionConfig(pick_pool="data/handoff/insertion_picks_train_v1.json"))
    ep = env.draw_episode(np.random.default_rng(3))
    env.reset(options={"episode": ep})
    assert env.model.eq_data[env._weld, 10] == 1.0                    # v4.1's
    env.line.config = replace(env.line.config, grasp_torquescale=5.0)
    env.reset(options={"episode": ep})
    assert env.model.eq_data[env._weld, 10] == 5.0


def test_every_grasp_in_the_cell_uses_the_configured_torquescale():
    cell = TestCell.build(TestCellConfig(dressing=False, grasp_torquescale=5.0))
    try:
        assert cell.config.grasp_torquescale == 5.0
        ctl = TestCellController(cell, nest_belief="true")
        cube = _at_vision(cell, ctl)
        ctl.pick(cube)
        assert cell.attached(cube)
        assert cell.model.eq_data[cell.model.equality("assist0").id, 10] == 5.0
    finally:
        cell.close()


# --- realistic sensing ----------------------------------------------------------------------------
def test_the_camera_model_is_the_insertions_belief():
    cam = CameraModel()
    rng = np.random.default_rng(0)
    draws = [cam.draw(rng) for _ in range(4000)]
    xy = np.array([e for e, _ in draws])
    yaw = np.degrees([y for _, y in draws])
    assert np.linalg.norm(xy, axis=1).max() <= 0.003 + 1e-12
    assert np.abs(yaw).max() <= 2.0 + 1e-9
    assert xy.std(axis=0) == pytest.approx([0.0008, 0.0008], rel=0.08)
    assert yaw.std() == pytest.approx(0.5, rel=0.08)


def test_realistic_sensing_aims_the_pick_at_an_estimate_and_keeps_a_belief(walled):
    cell = walled
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true", sensing="realistic", seed=4)
    cube = _at_vision(cell, ctl)
    rng0, sense0 = ctl.rng.bit_generator.state, ctl.sense_rng.bit_generator.state
    ctl.pick_for(cube, "TA")
    assert cell.attached(cube)
    assert ctl.rng.bit_generator.state == rng0            # v4.1's streams untouched
    assert ctl.sense_rng.bit_generator.state != sense0     # the camera's estimate drawn
    b, truth = ctl.belief_in_hand(cube), in_hand_truth(ctl, cube)
    assert b is not None and b.offset[1] == 0.0            # centred across the pads ...
    assert abs(truth.offset[1]) < 3e-4                     # ... as the fingers centre it
    assert 0.0 < np.linalg.norm(b.offset - truth.offset) < 0.0035
    rel = (ctl.rib_yaw(cube) - cube_yaw(cell.data, cube) + np.pi) % (2 * np.pi) - np.pi
    assert abs(rel) < np.radians(1.0)                      # square in the hand, the right face
    truth_ctl = TestCellController(cell, nest_belief="true")
    assert truth_ctl.belief_in_hand(cube) is None
    assert truth_ctl.rib_yaw(cube) == cube_yaw(cell.data, cube)


# --- the strengthened place -----------------------------------------------------------------------
POCKET = 5


def _place(cell, cfg: TrayPlaceConfig, err_mm: float, axis: int = 1) -> tuple[bool, dict, float]:
    """The module (held, its place in the hand known) set into PASS pocket POCKET believed
    `err_mm` off along the tray's `axis` (1: across the radius, where a 3 mm error leaves the
    plain place leaning on a wall), by place_in_pocket with `cfg`; returns (in its pocket after
    1 s, the record, the module-tray peak force)."""
    tc = cell.cell_config
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true")
    cube = _at_vision(cell, ctl, 0.0)
    ctl.pick(cube)
    a = np.radians(tc.tray.angle)
    ctl.drive_to(tc.tray.stop)
    ctl.swing_to(a)
    origin, R = tray_frame(tc, "pass", POCKET)
    pocket = Pocket(origin[:2] + R[:2, axis] * err_mm / 1000, a, tc.tray_floor_top,
                    tc.tray_wall_height, lambda: cell.in_pocket(cube) == POCKET)
    watch = TrayForceWatch(cell.model, cell.data, cube)
    ctl.physics_hook = watch.physics
    rec = place_in_pocket(ctl, cube, pocket, in_hand_truth(ctl, cube), cfg)
    ctl.physics_hook = None
    ctl.step(20)
    return cell.in_pocket(cube) == POCKET, rec, watch.peak


def test_the_guarded_descent_recentres_where_the_plain_place_jams(walled):
    seated, rec, _ = _place(walled, TrayPlaceConfig(), 3.0)
    assert not seated and rec["stops"] == 0
    seated, rec, force = _place(walled, TrayPlaceConfig(guarded=True), 3.0)
    assert seated and rec["stops"] >= 1


def test_the_check_and_retry_sets_a_leaning_module_down_again(walled):
    seated, rec, _ = _place(walled, TrayPlaceConfig(retries=2), 3.0)
    assert seated and rec["retries"] >= 1 and rec["checked"] is True


def test_a_seated_module_is_not_retried(walled):
    seated, rec, _ = _place(walled, TrayPlaceConfig(guarded=True, retries=2), 0.0)
    assert seated and rec["stops"] == 0 and rec["retries"] == 0 and rec["checked"] is True


def test_the_cells_sort_uses_the_tray_place_and_records_it(walled):
    cell = walled
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true", sensing="realistic",
                             place=TrayPlaceConfig(guarded=True, retries=2), seed=2)
    assert ctl.tray_place_on
    cell.body_module[0] = 0
    ctl.records = [ModuleRecord.of(0, ModuleTruth("m0", True))]
    cube = _at_vision(cell, ctl)
    ctl.pick(cube)
    ctl.sort(cube, ctl.records[0], "pass")
    rec = ctl.records[0]
    assert rec.sorted_to == "pass_tray" and len(rec.places) == 1
    p = rec.places[0]
    assert p["which"] == "pass" and p["checked"] is True and p["peak_force"] < 50.0
