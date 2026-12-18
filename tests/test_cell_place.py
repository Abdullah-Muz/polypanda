"""v4.2 the place (sort) skill: its environment (environments/cell_place.py), its scripted
baseline on the env's episodes (evaluation/cell_place.py), the realistic seat check of the
strengthened scripted place (control/tray_place.py, decision 6) and the place slot's learned
actor (control/cell_actors.PolicyPlace). docs/v4_2_place_env.md."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from polypanda.control.cell_actors import PolicyPlace, check_contract, in_carry_posture
from polypanda.control.sensing import in_hand_truth
from polypanda.control.test_cell import ModuleRecord, TestCellController
from polypanda.control.tray_place import (
    Pocket,
    TrayCamera,
    TrayForceWatch,
    TrayPlaceConfig,
    place_in_pocket,
    seat_seen,
    seen_raise,
    tray_camera,
)
from polypanda.environments.cell_place import (
    OBS_DIM,
    OBS_SLICES,
    CellPlaceConfig,
    CellPlaceEnv,
    standin_policy,
)
from polypanda.environments.tasks import TASKS
from polypanda.evaluation.cell_place import FAIR, cell_agrees, run_policy, run_script
from polypanda.simulation.test_cell import (
    ModuleTruth,
    TestCell,
    cell_config,
    planned_testers,
    tray_frame,
)
from polypanda.simulation.workcell import _yaw_quat


@pytest.fixture(scope="module")
def env():
    e = CellPlaceEnv(CellPlaceConfig().for_evaluation())
    yield e
    e.line.close()


@pytest.fixture(scope="module")
def walled():
    """tests/test_v42_baselines.py's cell (real 1 mm pockets)."""
    cell = TestCell.build(cell_config(dressing=False, tray_walls=True))
    yield cell
    cell.close()


@pytest.fixture(scope="module")
def fair_cell():
    """The v4.2 cell: the planned testers, real pockets, the stiffer grasp."""
    cell = TestCell.build(cell_config(dressing=False, testers=planned_testers(), tray_walls=True,
                                      grasp_torquescale=5.0))
    yield cell
    cell.close()


def _stand(cell, xy, z, yaw):
    """tests/test_v42_baselines.py's: body 0 standing at (xy, z), turned yaw."""
    cube, d = cell.cubes[0], cell.data
    if cell.attached(cube):
        cell.detach(cube)
    d.qpos[cube.qpos:cube.qpos + 7] = [*xy, z, *_yaw_quat(yaw)]
    d.qvel[cube.qvel:cube.qvel + 6] = 0.0
    mujoco.mj_forward(cell.model, d)
    return cube


def _at_vision(cell, ctl, yaw_off=0.07):
    """tests/test_v42_baselines.py's: body 0 on the REWORK tray's floor between its pockets at
    the vision station, the arm in the carry posture over it."""
    cfg = cell.cell_config
    z = cfg.tray_floor_top + 0.03
    yaw = np.radians(cfg.vision.angle) + yaw_off
    _stand(cell, cell.vision_xy, z, yaw)
    ctl.q_cmd = ctl.home.copy()
    ctl.to_carry()
    ctl.go_station(cfg.vision)
    return _stand(cell, cell.vision_xy, z, yaw)


def _episode(env, seed: int, where: str, pocket: int | None = None, **changes) -> dict:
    ep = env.draw_episode(np.random.default_rng(seed), where, pocket)
    return ep | changes


# --- the realistic seat check (decision 6) --------------------------------------------------
def test_the_seat_check_defaults_to_phase_1s_and_takes_the_camera():
    assert TrayPlaceConfig().seat_check == "sim"
    assert TrayPlaceConfig(seat_check="camera").seat_check == "camera"
    with pytest.raises(ValueError):
        TrayPlaceConfig(seat_check="exact")


def test_the_tray_camera_sees_a_lean_and_an_upright_module(walled):
    cell = walled
    cell.reset_shift([])
    cube, d = cell.cubes[0], cell.data
    origin, R = tray_frame(cell.cell_config, "pass", 2)
    cam = TrayCamera()
    pocket = Pocket(origin[:2], float(np.arctan2(R[1, 0], R[0, 0])), 0.0005, 0.008,
                    lambda: True)
    cfg = TrayPlaceConfig(seat_check="camera")
    rng = np.random.default_rng(0)
    for tilt, seated in ((0.0, True), (10.0, False)):
        a = np.radians(tilt)
        d.qpos[cube.qpos:cube.qpos + 7] = [*origin[:2], 0.0305, np.cos(a / 2), np.sin(a / 2),
                                           0.0, 0.0]
        mujoco.mj_kinematics(cell.model, d)
        calls = [seat_seen(cam.look(d, cube, rng), pocket, cfg) for _ in range(300)]
        assert all(c[0] == seated for c in calls)
        assert all(c[1] for c in calls)                       # near (worth a retry)
        if not seated:                                         # the top leans along -y here
            assert all(c[2] is not None and c[2][1] < -0.9 for c in calls)


def test_the_tray_camera_reads_the_height_and_rejects_a_module_on_a_wall_top(walled):
    """2026-11-30: a module standing upright on a wall's top, 5 mm off its pocket's centre
    (inside the 10 mm position limit, square, as the fast set-down's lost place left one), is
    called seated by phase 1's camera check (lean and position only) and not seated with the
    height reading; a seated module passes it in every draw (its top within the 1.5 mm clip of
    the 2.5 mm limit)."""
    cell = walled
    cell.reset_shift([])
    cube, d = cell.cubes[0], cell.data
    tc = cell.cell_config
    origin, R = tray_frame(tc, "pass", 2)
    pocket = Pocket(origin[:2], float(np.arctan2(R[1, 0], R[0, 0])), tc.tray_floor_top,
                    tc.tray_wall_height, lambda: True)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    on_wall = origin[:2] + R[:2, 0] * 0.005
    cases = (((origin[:2], tc.tray_floor_top + 0.03), True),
             ((on_wall, tc.tray_wall_height + 0.03), False))
    rng = np.random.default_rng(1)
    for (xy, z), seated in cases:
        d.qpos[cube.qpos:cube.qpos + 7] = [*xy, z, *_yaw_quat(yaw)]
        mujoco.mj_kinematics(cell.model, d)
        new = TrayPlaceConfig(seat_check="camera")
        old = TrayPlaceConfig(seat_check="camera", seat_height=False)
        for _ in range(300):
            seen = tray_camera(new).look(d, cube, rng)
            assert seat_seen(seen, pocket, new)[0] == seated
            assert seat_seen(seen, pocket, new)[1]                 # near: worth a retry
            if not seated:
                assert seen_raise(seen, pocket) > 0.005
                assert seat_seen(seen, pocket, old)[0]              # (phase 1's blind spot)
        assert "top_z" not in tray_camera(old).look(d, cube, rng)


def test_the_place_envs_judgement_takes_the_cameras_check_beside_the_physical_rule(env):
    ep = _episode(env, 4, "pass_tray", 3)
    env.reset(seed=4, options={"episode": ep})
    origin, R = env.target_frame()
    cube, d = env.part, env.data
    env.line.detach(cube)
    env.released = True
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    tc = env.cell_cfg
    for xy, z, seated in ((origin[:2], tc.tray_floor_top + 0.03, True),
                          (origin[:2] + R[:2, 0] * 0.005, tc.tray_wall_height + 0.03, False)):
        d.qpos[cube.qpos:cube.qpos + 7] = [*xy, z, *_yaw_quat(yaw)]
        mujoco.mj_forward(env.model, d)
        cam = env.camera_call()
        assert cam["seated"] == seated == env.seat()["seated"]
        out = env.outcome()
        assert out["camera"] == cam and out["seated"] == seated
        if not seated:
            assert cam["raised_mm"] > 5.0 and out["failure"] == "not_seated"


POCKET = 5


def _place(cell, cfg: TrayPlaceConfig, err_mm: float) -> tuple[bool, dict]:
    """tests/test_v42_baselines.py's place (the module held, the pocket believed `err_mm` off
    across the radius), with the tray camera's look."""
    tc = cell.cell_config
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true")
    cube = _at_vision(cell, ctl, 0.0)
    ctl.pick(cube)
    a = np.radians(tc.tray.angle)
    ctl.drive_to(tc.tray.stop)
    ctl.swing_to(a)
    origin, R = tray_frame(tc, "pass", POCKET)
    rng = np.random.default_rng(3)
    pocket = Pocket(origin[:2] + R[:2, 1] * err_mm / 1000, a, tc.tray_floor_top,
                    tc.tray_wall_height, lambda: cell.in_pocket(cube) == POCKET,
                    lambda: TrayCamera().look(cell.data, cube, rng))
    watch = TrayForceWatch(cell.model, cell.data, cube)
    ctl.physics_hook = watch.physics
    rec = place_in_pocket(ctl, cube, pocket, in_hand_truth(ctl, cube), cfg)
    ctl.physics_hook = None
    ctl.step(20)
    return cell.in_pocket(cube) == POCKET, rec


def test_the_camera_check_retries_a_leaning_module_and_leaves_a_seated_one(walled):
    seated, rec = _place(walled, TrayPlaceConfig(retries=2, seat_check="camera"), 3.0)
    assert seated and rec["retries"] >= 1 and rec["checked"] is True
    assert rec["seen"][0]["seated"] is False and rec["seen"][0]["tilt_deg"] > 5.0
    seated, rec = _place(walled, TrayPlaceConfig(guarded=True, retries=2,
                                                 seat_check="camera"), 0.0)
    assert seated and rec["retries"] == 0 and rec["checked"] is True


def test_the_cells_sort_takes_the_camera_check(walled):
    cell = walled
    cell.reset_shift([])
    ctl = TestCellController(cell, nest_belief="true", sensing="realistic", seed=2,
                             place=TrayPlaceConfig(guarded=True, retries=2,
                                                   seat_check="camera"))
    cell.body_module[0] = 0
    ctl.records = [ModuleRecord.of(0, ModuleTruth("m0", True))]
    cube = _at_vision(cell, ctl)
    ctl.pick(cube)
    ctl.sort(cube, ctl.records[0], "pass")
    p = ctl.records[0].places[0]
    assert p["ok"] and p["checked"] is True and len(p["seen"]) == 1


# --- the env -----------------------------------------------------------------------------------
def test_the_task_is_registered_and_the_env_passes_gymnasiums_checks(env):
    assert TASKS["cell_place"].env_cls is CellPlaceEnv
    assert env.observation_space.shape == (OBS_DIM,) == (54,)
    check_env(CellPlaceEnv(CellPlaceConfig()), skip_render_check=True)


@pytest.mark.parametrize("where,pocket", [("pass_tray", 0), ("pass_tray", 7),
                                          ("rework_tray", 3), ("fail_bin", None)])
def test_an_episode_starts_aimed_over_its_believed_target(env, where, pocket):
    ep = _episode(env, 1, where, pocket)
    obs, info = env.reset(seed=5, options={"episode": ep})
    assert info["where"] == where and info["pocket"] == pocket
    assert env.line.attached(env.part)
    module = obs[OBS_SLICES["module"]]
    assert np.abs(module[:2]).max() < 0.004              # the believed module over the target
    assert obs[OBS_SLICES["where"]].sum() == 1.0
    st = env.cell_cfg.tray if where == "pass_tray" else (
        env.cell_cfg.rework if where == "rework_tray" else env.cell_cfg.fail_bin)
    assert abs(env.data.qpos[env.line.rail.joint_qpos] - st.stop) < 0.002
    if where != "fail_bin":
        origin, _ = env.target_frame()
        assert np.linalg.norm(env.believed[0][:2] - origin[:2]) <= 0.003 + 1e-9
        assert len(env.neighbours) == len(ep["neighbours"])


def test_the_release_interlock_holds_a_release_high_up(env):
    env.reset(seed=6, options={"episode": _episode(env, 2, "pass_tray", 1)})
    _, _, term, _, info = env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    assert env.line.attached(env.part) and info["stats"]["release_blocked"] == 1


@pytest.mark.parametrize("where,pocket", [("pass_tray", 3), ("rework_tray", 0),
                                          ("fail_bin", None)])
def test_the_fair_script_on_the_envs_episodes_and_the_cell_agrees(env, where, pocket):
    ep = _episode(env, 3, where, pocket, tray={"offset": [0.0, 0.0], "turn": 0.0})
    env.reset(seed=7, options={"episode": ep})
    out = run_script(env, FAIR)
    assert out["success"], out
    assert out["peak_force"] < 50.0 and out["knocked"] == 0
    mine, cell = cell_agrees(env)
    assert mine and cell


def test_a_knocked_neighbour_fails_the_place(env):
    ep = _episode(env, 4, "pass_tray", 5)
    ep["neighbours"] = [{"pocket": 4, "offset": [0.0, 0.0], "yaw": 0.0, "quarter": 0},
                        {"pocket": 6, "offset": [0.0, 0.0], "yaw": 0.0, "quarter": 1}]
    env.reset(seed=8, options={"episode": ep})
    assert env.knocked() == 0
    nb = env.neighbours[0]
    env.data.qpos[nb.qpos] += 0.003
    mujoco.mj_kinematics(env.model, env.data)
    assert env.knocked() == 1
    assert env.outcome()["failure"] == "knocked"


def test_a_stand_in_policy_runs_an_episode_to_its_end(env):
    env.reset(seed=9, options={"episode": _episode(env, 5, "pass_tray", 2)})
    out = run_policy(env, standin_policy)
    assert out["steps"] <= env.config.horizon and "return" in out
    assert out["failure"] in (None, "damage", "knocked", "not_seated", "not_released",
                              "not_clear")


def test_the_curriculum_starts_engaged_in_the_true_pocket():
    e = CellPlaceEnv(CellPlaceConfig())
    try:
        ep = e.draw_episode(np.random.default_rng(6), "pass_tray", 4)
        e.reset(seed=1, options={"episode": ep, "start_height": -0.003})
        s = e.seat()
        assert e.start_height == -0.003 and e.line.attached(e.part)
        assert s["offset"] < e.cell_cfg.tray_clearance and abs(s["square_deg"]) < 1.0
        assert e.part_height_over_rim() == pytest.approx(-0.003, abs=0.002)
        assert e.stats["peak_force"] < 20.0
    finally:
        e.line.close()


# --- the place slot ----------------------------------------------------------------------------
def test_a_learned_place_in_the_cells_slot_keeps_the_contract(fair_cell):
    """PolicyPlace with a stand-in policy (no trained run yet) sorts a module in the real cell
    (realistic sensing, real pockets, the stiffer grasp): its env live on the cell's scene, the
    cell's in-hand belief handed over, the slot's contract kept, the env's judgement recorded."""
    cell = fair_cell
    cell.reset_shift([])
    cfg = replace(CellPlaceConfig().for_evaluation(), speed_limit=None)
    actor = PolicyPlace("run:standin_place", act=standin_policy, config=cfg)
    ctl = TestCellController(cell, nest_belief="true", sensing="realistic", seed=2,
                             slots={"place": actor}, check_contracts=True)
    cell.body_module[0] = 0
    ctl.records = [ModuleRecord.of(0, ModuleTruth("m0", True))]
    cube = _at_vision(cell, ctl)
    ctl.pick(cube)
    belief = ctl.belief_in_hand(cube)
    ctl.sort(cube, ctl.records[0], "pass")
    p = ctl.records[0].places[0]
    assert p["contract"]["before"] == [] and p["contract"]["after"] == []
    assert set(p["skill"]) >= {"success", "failure", "steps", "time_s", "peak_force"}
    assert actor._env.belief_hand is belief
    assert check_contract("place", "after", ctl, {"part": cube, "target": {}}) == []


@pytest.mark.parametrize("verdict", ["pass", "not_tested", "fail"])
def test_after_a_learned_place_the_next_pick_starts_in_the_carry_posture(fair_cell, verdict):
    """The hand-off from the place slot to the pick slot (dev stage 2026-12-13): a learned place's
    episode ends over the pocket with the wrist turned; the slot's hand-back puts the empty hand
    back into the carry posture (as every scripted place ends), so that at the infeed the pick's
    contract ("carry posture", the learned pick's trained start) holds. Without it the pick
    started 3.5-6.7 cm off the pick point with the wrist turned up to 0.28 rad."""
    cell = fair_cell
    cell.reset_shift([])
    cfg = replace(CellPlaceConfig().for_evaluation(), speed_limit=None)
    actor = PolicyPlace("run:standin_place", act=standin_policy, config=cfg)
    ctl = TestCellController(cell, nest_belief="true", sensing="realistic", seed=2,
                             slots={"place": actor}, check_contracts=True)
    cell.body_module[0] = 0
    ctl.records = [ModuleRecord.of(0, ModuleTruth("m0", True))]
    cube = _at_vision(cell, ctl)
    ctl.pick(cube)
    ctl.sort(cube, ctl.records[0], verdict, "test_fail" if verdict == "fail" else
             ("no_result" if verdict == "not_tested" else None))
    assert not cell.attached(cube)
    assert in_carry_posture(ctl)
    ctl.go_station(cell.cell_config.infeed)
    assert check_contract("pick", "before", ctl, {"part": cube}) == []


@pytest.mark.parametrize("where,pocket", [("pass_tray", 6), ("rework_tray", 1),
                                          ("fail_bin", None)])
def test_the_place_slots_actor_is_its_envs_episode_on_every_target(env, where, pocket):
    """tests/test_cell_actors.py's equivalence pattern on each kind of target, with a filled
    tray and the speed governor on: the actor in the place slot (through a live env on the same
    scene, the env's controller standing in for the cell's) and the env's own episode give
    identical observations, actions and outcome."""
    cfg = CellPlaceConfig().for_evaluation()
    e = CellPlaceEnv(cfg)
    try:
        ep = e.draw_episode(np.random.default_rng(11), where, pocket)
        if where != "fail_bin":
            ep["neighbours"] = [{"pocket": j, "offset": [0.0, 0.0], "yaw": 0.0, "quarter": j % 4}
                                for j in range(len(e._pockets[where])) if j != pocket]
        seed = int(np.random.default_rng(99).integers(2**31))   # (the live start's, below)
        obs, _ = e.reset(seed=seed, options={"episode": ep})
        trace, info = [], {}
        while True:
            a = standin_policy(obs)
            trace.append((obs.copy(), a))
            obs, _, term, trunc, info = e.step(a)
            if term or trunc:
                break
        out = info.get("outcome") or e.outcome()
        e.setup(ep)
        ctl = e.ctl
        ctl._tick = lambda exclude=None: None
        ctl.skill_rng = np.random.default_rng(99)
        actor = PolicyPlace("run:standin_place", act=standin_policy, config=cfg)
        actor.trace = []
        rec = actor.place(ctl, e.part, ep["target"])
        assert len(actor.trace) == len(trace)
        for (o1, a1), (o2, a2) in zip(trace, actor.trace, strict=True):
            assert np.array_equal(o1, o2) and np.array_equal(a1, a2)
        for k in ("success", "failure", "steps", "time_s"):
            assert rec["skill"][k] == out[k], k
    finally:
        e.line.close()
