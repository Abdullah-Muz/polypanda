"""v4.2's unload from the nest (environments/cell_unload.py, evaluation/cell_unload.py;
docs/v4_2_unload_env.md): the env's episodes, start, action layer, judgement and curriculum, its
scripted unload (the cell's speed-matched compliant unload, through the env's step loop) against
the cell's own unload from the same start, and a learned-unload actor in the test cell's unload
slot. (The actor's equivalence with the env's own episode is tests/test_cell_actors.py's
per-skill test.)"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.cell_actors import SKILL_TASKS, PolicyUnload
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.environments.cell_unload import (
    ACTION_SCHEMA,
    OBS_DIM,
    OBS_SCHEMA,
    OBS_SLICES,
    CellUnloadConfig,
    CellUnloadEnv,
    ScriptedUnloadPolicy,
)
from polypanda.environments.insertion import InsertionConfig, InsertionEnv
from polypanda.environments.tasks import TASKS
from polypanda.evaluation.cell_unload import (
    baseline_episode,
    run_actor,
    run_cell_script,
    summary,
)
from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAST = CellUnloadConfig(fast_scripts=True).for_evaluation()


@pytest.fixture(scope="module")
def env():
    return CellUnloadEnv(FAST)


def test_the_task_is_registered_with_its_spaces_limits_and_stiff_grasp(env):
    spec = TASKS["cell_unload"]
    assert SKILL_TASKS["unload"] == "cell_unload"
    assert spec.env_cls is CellUnloadEnv and spec.config_cls is CellUnloadConfig
    assert spec.obs_schema == OBS_SCHEMA == f"cell-unload-v1-{OBS_DIM}d"
    assert CellUnloadEnv.ACTION_SCHEMA == ACTION_SCHEMA
    assert env.observation_space.shape == (OBS_DIM,) and env.action_space.shape == (5,)
    assert sum(s.stop - s.start for s in OBS_SLICES.values()) == OBS_DIM
    assert env.ctl.speed_limit == SpeedLimitConfig.proposed() and env.ctl.governor is not None
    assert env.line.config.grasp_torquescale == 5.0 and env.ctl.fast is not None
    assert CellUnloadConfig().curriculum.enabled
    assert not CellUnloadConfig().for_evaluation().curriculum.enabled
    assert CellUnloadConfig().horizon == 300 and CellUnloadConfig().success.force_limit == 50.0
    # the task's config file is the defaults, written out
    assert CellUnloadConfig.from_yaml(os.path.join(ROOT, "configs", "cell_unload_v1.yaml")) == (
        CellUnloadConfig())


def test_an_episode_is_the_insertions_draw_and_starts_seated_released_and_open(env):
    ep = env.draw_episode(np.random.default_rng(3))
    json.dumps(ep)
    ins = InsertionEnv.draw_episode(SimpleNamespace(config=InsertionConfig(), pool=None),
                                    np.random.default_rng(3))
    assert {k: ep[k] for k in ins} == ins                 # InsertionEnv's draws, in its order
    assert max(abs(x) for x in ep["seat"]) <= 0.8 * ep["clearance"]
    assert np.hypot(*ep["seen_err"]["xy"]) <= 0.003 and abs(ep["seen_err"]["yaw"]) <= 0.035
    o1, i1 = env.reset(seed=5, options={"episode": ep})
    o2, _ = env.reset(seed=5, options={"episode": ep})
    assert np.array_equal(o1, o2) and i1["tester"] == ep["tester"]
    assert "start_height" not in i1                       # (evaluation: no curriculum)
    # seated in the true nest where the episode puts it, its key in the slot, released; the
    # hand open in the carry posture; nothing held, no time spent
    s = env.seat()
    assert s["seated"] and abs(s["key_error"]) < 1.0 and s["tilt"] < 0.5
    origin, R = env.nest_frame()
    rel = R.T @ (env.data.xpos[env.part.body] - origin)
    assert np.allclose(rel[:2], ep["seat"], atol=2e-4)
    assert not env.held and not env.line.attached(env.part) and env.ctl.finger_gap() > 0.075
    assert abs(env.data.site_xpos[env.arm.tcp_site][2] - env.ctl.config.carry_height) < 0.01
    assert env.steps == 0 and o1[OBS_SLICES["time"]][0] == 0.0
    mach = env.line.machines[ep["tester"]]
    assert env.data.qpos[mach.door_qpos] > 0.5 * mach.cfg.travel        # the tester open
    # the frame: the camera's estimate of the module, the commanded grasp's yaw
    seen, faces = env.module_estimate(ep)
    assert np.allclose(env.origin, seen) and np.allclose(o1[OBS_SLICES["kind"]].sum(), 1.0)


@pytest.mark.parametrize("tester", ["TA", "TB", "TC"])
def test_the_scripted_unload_takes_each_testers_module_out_as_the_cells_own_unload(env, tester):
    """The env's speed-matched scripted unload, through its step loop and action layer, unloads
    the module (out, held, no jam, not cocked, under 50 N) and leaves it in the hand where the
    cell's own speed-matched compliant unload from the same start leaves it."""
    ep = env.draw_episode(np.random.default_rng(11), tester)
    env.reset(seed=1, options={"episode": ep})
    cell = run_cell_script(env)
    env.reset(seed=1, options={"episode": ep})
    mine = run_actor(env, env.standin_policy)
    for out in (cell, mine):
        assert out["success"], out
        assert out["held"] and out["out"] and out["finished"] and out["peak_force"] < 50.0
        assert out["stretch_mm"] < 2.0 and out["tilt_deg"] < 2.0
    grasp = np.subtract(mine["grasp"]["rel_pos"], cell["grasp"]["rel_pos"])
    assert np.linalg.norm(grasp) < 5e-5                    # within 0.05 mm
    assert abs(mine["time_s"] - cell["time_s"]) <= 0.5
    assert abs(mine["peak_force"] - cell["peak_force"]) < 3.0
    assert mine["return"] > 10.0                           # (the reward pays a clean unload)


def test_phase_ones_pace_unloads_too():
    cfg = CellUnloadConfig().for_evaluation()
    e = CellUnloadEnv(cfg)
    assert isinstance(e.standin_policy, ScriptedUnloadPolicy) and e.standin_policy.fast is None
    e.reset(seed=2, options={"episode": e.draw_episode(np.random.default_rng(4), "TC")})
    out = run_actor(e, e.standin_policy)
    assert out["success"], out


def test_the_grip_interlock_and_the_time_budget(env):
    ep = env.draw_episode(np.random.default_rng(5), "TA")
    obs, _ = env.reset(seed=0, options={"episode": ep})
    # a grip at the carry height is blocked; a policy that never acts runs out of time
    info = {}
    for _ in range(env.config.horizon):
        obs, _, term, trunc, info = env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
        if term or trunc:
            break
    out = info["outcome"]
    assert trunc and not term and out["failure"] == "not_held" and not out["success"]
    assert out["grip_blocked"] == env.config.horizon and out["grip_closes"] == 0
    assert out["steps"] == env.config.horizon


def test_a_grip_off_the_module_misses_and_a_regrip_only_on_the_seat(env):
    ep = env.draw_episode(np.random.default_rng(6), "TC")
    env.reset(seed=0, options={"episode": ep, "start_height": 0.0})
    assert not env.held and env.ctl.finger_gap() > 0.075
    # at the grip height, closed: held after grip_steps
    for _ in range(env.ctl.config.grip_steps):
        env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    assert env.held and env.stats["grasps"] == 1
    # open again on the seat: a regrip is allowed (the module is let go, still seated)
    env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0]))
    assert not env.held and not env.line.attached(env.part) and not env._failure
    assert env.seat()["seated"]


def test_the_curriculums_starts_and_its_heights(env):
    cur = CellUnloadEnv(CellUnloadConfig())
    ep = cur.draw_episode(np.random.default_rng(8), "TB")
    # open hand 20 mm over the grip point, at the commanded yaw, not held
    obs, info = cur.reset(seed=0, options={"episode": ep, "start_height": 0.02})
    assert info["start_height"] == 0.02 and not cur.held
    assert np.abs(obs[OBS_SLICES["tcp"]] - [0.0, 0.0, 0.02]).max() < 0.002
    assert abs(obs[OBS_SLICES["turn"]][0]) < 0.02
    # held and pulled 8 mm out of its seat (the compliant layer at the pull's speed)
    obs, info = cur.reset(seed=0, options={"episode": ep, "start_height": -0.008})
    assert info["start_height"] == -0.008 and cur.held and obs[OBS_SLICES["held"]][0] == 1.0
    assert 0.006 < cur.rise() < 0.011 and cur.steps == 0
    assert cur.stats["stretch"] == 0.0
    # drawn between low and high (reverse: high grows with success), some from the carry start
    cur.set_start_high(0.04)
    heights = [cur.reset(seed=k, options={"episode": ep})[1]["start_height"]
               for k in range(12)]
    drawn = [h for h in heights if h is not None]
    assert drawn and all(-0.015 - 1e-9 <= h <= 0.04 + 1e-9 for h in drawn)


def test_the_baseline_episodes_are_the_fair_chains():
    """evaluation/cell_unload.baseline_episode draws the fair baselines' chain episodes: the
    same testers as their recorded unloads (results/v4/v42_fair_baselines/seatcheck)."""
    path = os.path.join(ROOT, "results/v4/v42_fair_baselines/seatcheck/chain_0.json")
    if not os.path.exists(path):
        pytest.skip("the fair baselines' results are not here")
    rows = json.loads(open(path).read())["rows"][:20]
    e = SimpleNamespace(ins_config=InsertionConfig())
    for r in rows:
        assert baseline_episode(e, r["i"])["tester"] == r["tester"]


def test_summary_counts_and_intervals():
    outs = [{"success": True, "failure": None, "time_s": 5.0, "peak_force": 9.0,
             "peak_force_held": 6.0, "peak_force_ctl": 2.0, "tilt_deg": 0.3,
             "tilt_in_nest_deg": 0.5, "stretch_mm": 0.2},
            {"success": False, "failure": "cocked", "time_s": 7.0, "peak_force": 31.0,
             "peak_force_held": 12.0, "peak_force_ctl": 3.0, "tilt_deg": 2.5,
             "tilt_in_nest_deg": 2.1, "stretch_mm": 0.4}]
    s = summary(outs)
    assert s["success"] == 1 and s["failures"] == {"cocked": 1} and s["over_30N"] == 1
    assert s["cocked_in_hand"] == 1 and s["cocked_in_nest"] == 1 and s["jammed"] == 0


def test_a_learned_unload_runs_live_in_the_cells_unload_slot_and_keeps_its_contract():
    """PolicyUnload in the test cell's unload slot (its policy here the env's speed-matched
    scripted unload): the env runs live on the cell's scene, handed the cell's camera estimate
    of the module (realistic sensing) and its belief of the tester, under the cell's speed
    limit; the cell's own 2 ms nest-force watch runs through it; the module comes out held, the
    slot's contract holds, and the shift goes on to sort it."""
    cfg = FAST
    actor = PolicyUnload("run:scripted_unload", act=ScriptedUnloadPolicy(cfg), config=cfg)
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False,
                                      testers=planned_testers(12.0)))
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), fast_scripts=True,
                                 check_contracts=True, slots={"unload": actor})
        try:
            ctl.run_shift([ModuleTruth("one", True)], seed=0)
        except Exception as exc:  # noqa: BLE001
            if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
                pytest.skip(f"no offscreen renderer: {exc}")
            raise
        rec = ctl.records[0]
        assert rec.unloads, rec.as_dict()
        u = rec.unloads[-1]
        assert u["held"] and u["skill"]["success"], u
        assert u["contract"] == {"before": [], "after": []} and "hand_back" not in u
        assert u["pull"] == "run:scripted_unload@final"
        # the cell's 2 ms watch and the env's own see the same nest force
        assert abs(u["peak_force"] - u["skill"]["peak_force"]) < 0.11
        assert u["peak_force"] < 50.0 and u["tilt_deg"] < 2.0
        assert rec.t_sorted is not None
        assert actor._env.live and actor._env.line is cell
    finally:
        cell.close()
