"""v4.2's pick for insertion (environments/cell_pick.py, evaluation/cell_pick.py;
docs/v4_2_pick_env.md): the env's episodes, start, action layer, judgement and speed limits, its
scripted pick (the cell's pick_for, through the env's step loop), the downstream insertion, and a
learned-pick actor in the test cell's pick slot. (The actor's equivalence with the env's own
episode is tests/test_cell_actors.py's per-skill test.)"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.cell_actors import PolicyPick
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.environments.cell_pick import (
    ACTION_SCHEMA,
    INSERTION_KEYS,
    OBS_DIM,
    OBS_SCHEMA,
    OBS_SLICES,
    CellPickConfig,
    CellPickEnv,
    ScriptedPickPolicy,
)
from polypanda.environments.insertion import InsertionConfig, InsertionEnv
from polypanda.environments.tasks import TASKS
from polypanda.evaluation.cell_pick import (
    Downstream,
    baseline_episode,
    insertion_episode,
    run_actor,
    run_cell_script,
)
from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers

EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
                           reason="exact floating point of the project's WSL machine")


@pytest.fixture(scope="module")
def env():
    return CellPickEnv()


def test_the_task_is_registered_with_its_spaces_limits_and_stiff_grasp(env):
    spec = TASKS["cell_pick"]
    assert spec.env_cls is CellPickEnv and spec.config_cls is CellPickConfig
    assert spec.obs_schema == OBS_SCHEMA == f"cell-pick-v1-{OBS_DIM}d"
    assert CellPickEnv.ACTION_SCHEMA == ACTION_SCHEMA
    assert env.observation_space.shape == (OBS_DIM,) and env.action_space.shape == (5,)
    assert sum(s.stop - s.start for s in OBS_SLICES.values()) == OBS_DIM
    # trained under the shared limits (the proposed ones) and the stiffer grasp (decision 5)
    assert env.ctl.speed_limit == SpeedLimitConfig.proposed() and env.ctl.governor is not None
    assert env.line.config.grasp_torquescale == 5.0
    assert CellPickConfig().for_evaluation() == CellPickConfig()
    # the task's config file is the defaults, written out
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert CellPickConfig.from_yaml(os.path.join(root, "configs", "cell_pick_v1.yaml")) == (
        CellPickConfig())


def test_an_episode_is_the_insertions_draw_and_replays_exactly(env):
    ep = env.draw_episode(np.random.default_rng(3))
    json.dumps(ep)
    ins = InsertionEnv.draw_episode(SimpleNamespace(config=InsertionConfig(), pool=None),
                                    np.random.default_rng(3))
    assert {k: ep[k] for k in ins} == ins                 # InsertionEnv's draws, in its order
    assert set(INSERTION_KEYS) == set(ins)
    assert np.hypot(*ep["seen_err"]["xy"]) <= 0.003 and abs(ep["seen_err"]["yaw"]) <= 0.035
    assert ep["unreadable"] is False and ep["rib_turn"] == 0          # (the cell's feeder)
    o1, i1 = env.reset(seed=5, options={"episode": ep})
    o2, _ = env.reset(seed=5, options={"episode": ep})
    assert np.array_equal(o1, o2) and i1["tester"] == ep["tester"]
    # the start: the module brought to the pick point and still, the hand open in the carry
    # posture over it, nothing held, no time spent
    p = env.data.xpos[env.part.body]
    assert np.linalg.norm(p[:2] - env.pick_xy) < 0.005 and env.line.conveyor.ready
    assert not env.held and env.ctl.finger_gap() > 0.07
    assert o1[OBS_SLICES["time"]][0] == 0.0 and o1[OBS_SLICES["keyed"]][0] == 1.0
    assert abs(o1[OBS_SLICES["tcp"]][2] - (0.32 - p[2])) < 0.02     # carry height over it
    # the frame's origin is the camera's estimate: the true module off it by the camera's error
    off = env.to_frame(p - env.origin)[:2]
    assert np.isclose(np.linalg.norm(off), np.hypot(*ep["seen_err"]["xy"]), atol=1e-9)


@EXACT
@pytest.mark.parametrize("tester", ["TA", "TB", "TC"])
def test_the_scripted_pick_is_the_cells_pick_for_through_the_env(env, tester):
    """The env's scripted policy picks the module the right way round, centred to the camera's
    error, in about the cell's 9.5 s; and its grasp is the cell's own pick_for's from the same
    start (within 0.05 mm)."""
    i = {"TA": 0, "TB": 3, "TC": 1}[tester]
    ep = baseline_episode(env, i)
    assert ep["tester"] == tester
    out = run_actor(env, ep, ScriptedPickPolicy(env.config), seed=i)
    assert out["success"] and out["held"] and out["right_way"] and out["failure"] is None
    assert out["offset_mm"] < 3.0 and abs(out["across_mm"]) < 0.05 and out["tilt_deg"] < 2.0
    assert 8.0 < out["time_s"] < 11.0 and out["reward_terms"]["success"] == 10.0
    assert env.ctl.governor.peak_speed <= 0.65 + 1e-9
    cell = run_cell_script(env, ep)
    assert cell["success"]
    d = np.subtract(out["grasp"]["rel_pos"], cell["grasp"]["rel_pos"])
    assert np.linalg.norm(d) < 5e-5


class _QuarterOff(ScriptedPickPolicy):
    """The scripted pick with the wrist a quarter turn off the commanded grasp (back toward the
    carry yaw: the other way, the wrist's range stops it at 33 deg off, and the closing fingers
    square the module onto the commanded faces, measured)."""

    def _act(self, obs, pos, yaw, grip):
        return super()._act(obs, pos, yaw - np.pi / 2, grip)


@EXACT
def test_a_grasp_the_wrong_way_round_fails_once_lifted(env):
    ep = baseline_episode(env, 0)
    out = run_actor(env, ep, _QuarterOff(env.config), seed=0)
    assert not out["success"] and out["failure"] == "wrong_way"
    assert out["reward_terms"]["wrong_way"] == -5.0 and out["reward_terms"]["grasp"] == 0.0


@EXACT
def test_an_unreadable_module_is_picked_by_any_face(env):
    ep = {**baseline_episode(env, 1), "unreadable": True}
    obs, info = env.reset(seed=1, options={"episode": ep})
    assert info["tester"] is None and not env.keyed and obs[OBS_SLICES["keyed"]][0] == 0.0
    out = run_actor(env, ep, ScriptedPickPolicy(env.config), seed=1)
    assert out["success"] and out["right_way"] and out["rib_err_deg"] is None


def test_the_grip_interlock_and_the_time_budget(env):
    """A close far over the module is ignored; doing nothing runs out of time, not held."""
    ep = env.draw_episode(np.random.default_rng(11))
    obs, _ = env.reset(seed=0, options={"episode": ep})
    steps = 0
    while True:
        obs, r, term, trunc, info = env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
        steps += 1
        if term or trunc:
            break
    out = info["outcome"]
    assert trunc and not term and steps == env.config.horizon
    assert out["failure"] == "not_held" and out["grip_blocked"] == steps
    assert out["grip_closes"] == 0 and obs[OBS_SLICES["grip"]][0] == 0.0


def test_the_speed_limit_and_the_compliant_layer_bind_a_plunging_policy(env):
    """Straight down at full action: the governor holds the commanded hand under the reach
    speed below the reach height, the target stays in its box, and pressing stays gentle."""
    ep = env.draw_episode(np.random.default_rng(12))
    env.reset(seed=0, options={"episode": ep})
    gov = env.ctl.governor
    lim = env.config.speed_limit
    for _ in range(60):
        env.step(np.array([0.0, 0.0, -1.0, 0.0, -1.0]))
    assert gov.engaged > 0 and gov.peak_speed <= lim.hand_speed + 1e-9
    assert env.to_frame(env.target - env.origin)[2] >= env.config.action.box_low - 1e-9
    assert env.stats["box_clips"] > 0 and env.stats["peak_force"] < 50.0


@EXACT
def test_the_downstream_insertion_runs_from_the_picks_grasp(env):
    ep = baseline_episode(env, 2)
    out = run_actor(env, ep, ScriptedPickPolicy(env.config), seed=2)
    ins = insertion_episode(ep, out["grasp"])
    assert set(ins) == set(INSERTION_KEYS) | {"grasp"}
    res = Downstream().insert(ep, out["grasp"], "search", noise_seed=2)
    assert set(res) == {"success", "failure", "seated", "time_s", "peak_force"}
    assert isinstance(res["success"], bool)


def test_a_learned_pick_runs_live_in_the_cells_pick_slot_and_keeps_its_contract():
    """PolicyPick in the test cell's pick slot (its policy here the env's scripted pick):
    the env runs live on the cell's scene, handed the cell's camera estimate (realistic sensing)
    and its belief of the tester, under the cell's speed limit; the module is held the right way
    round, the slot's contract holds, and the shift goes on."""
    cfg = CellPickConfig()
    actor = PolicyPick("run:scripted_pick", act=ScriptedPickPolicy(cfg), config=cfg)
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False,
                                      testers=planned_testers(12.0)))
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), check_contracts=True,
                                 slots={"pick": actor})
        try:
            ctl.run_shift([ModuleTruth("one", True)], seed=0)
        except Exception as exc:  # noqa: BLE001
            if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
                pytest.skip(f"no offscreen renderer: {exc}")
            raise
        pick = ctl.records[0].picks[0]
        assert pick["held"] and pick["skill"]["success"] and pick["skill"]["right_way"]
        assert pick["contract"] == {"before": [], "after": []} and "hand_back" not in pick
        assert pick["offset_mm"] < 3.0 and ctl.records[0].t_sorted is not None
        assert actor._env.live and actor._env.line is cell
    finally:
        cell.close()
