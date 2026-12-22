"""v4.2's presentation to the vision camera (environments/cell_present.py, perception/
presentation.py, evaluation/cell_present.py; docs/v4_2_present_env.md): the env's episodes,
start, action layer, capture and judgement, its scripted presentation (the cell's present,
through the env's step loop), the inspection rule's premise, and a learned presentation in the
test cell's present slot. (The actor's equivalence with the env's own episode is
tests/test_cell_actors.py's per-skill test.) The rendered judgement needs an offscreen renderer
(MUJOCO_GL=egl), as the cell's shifts do."""

import os
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from polypanda.control.cell_actors import PolicyPresent
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.environments.cell_present import (
    ACTION_SCHEMA,
    OBS_DIM,
    OBS_SCHEMA,
    OBS_SLICES,
    CellPresentConfig,
    CellPresentEnv,
    ScriptedPresentPolicy,
)
from polypanda.environments.tasks import TASKS
from polypanda.evaluation.cell_present import CellScript, run_actor
from polypanda.perception.inspection import inspect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
                           reason="exact floating point of the project's WSL machine")


def _render_or_skip(env):
    try:
        env.line.camera_image("vision")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no offscreen renderer: {exc}")


@pytest.fixture(scope="module")
def env():
    e = CellPresentEnv(CellPresentConfig(fast_scripts=True).for_evaluation())
    yield e
    e.line.close()


def _episode(env, k: int = 0) -> dict:
    return {"handoff": env.pool[k], "shift": [0.0, 0.0], "tilt": 0.0}


def test_the_task_is_registered_with_its_spaces_limits_and_stiff_grasp(env):
    spec = TASKS["cell_present"]
    assert spec.env_cls is CellPresentEnv and spec.config_cls is CellPresentConfig
    assert spec.obs_schema == OBS_SCHEMA == f"cell-present-v2-{OBS_DIM}d"     # (2026-12-08)
    assert CellPresentEnv.ACTION_SCHEMA == ACTION_SCHEMA
    assert env.observation_space.shape == (OBS_DIM,) and env.action_space.shape == (4,)
    assert sum(s.stop - s.start for s in OBS_SLICES.values()) == OBS_DIM
    assert env.ctl.speed_limit == SpeedLimitConfig.proposed() and env.ctl.governor is not None
    assert env.ctl.speed_limit.capture_speed == 0.02
    assert env.line.config.grasp_torquescale == 5.0
    # training judges by the geometric proxy, evaluation by the rendered rule
    assert CellPresentConfig().judge == "proxy"
    assert CellPresentConfig().for_evaluation().judge == "render"
    with pytest.raises(ValueError):
        CellPresentConfig(judge="vibes")
    # the task's config file is the defaults, written out
    assert CellPresentConfig.from_yaml(os.path.join(ROOT, "configs", "cell_present_v1.yaml")) == (
        CellPresentConfig())


def test_an_episode_replays_exactly_from_the_tester_stop_to_the_vision_stop(env):
    ep = env.draw_episode(np.random.default_rng(3))
    assert ep == env.draw_episode(np.random.default_rng(3))
    assert set(ep) == {"handoff", "shift", "tilt"} and ep["shift"] == [0.0, 0.0]
    o1, info = env.reset(seed=5, options={"episode": ep})
    assert info["tester"] == ep["handoff"]["tester"]
    stop = env.line.cell_config.vision.stop
    assert abs(env.data.qpos[env.line.rail.joint_qpos] - stop) < 0.001     # driven there
    assert env.line.attached(env.part)
    o2, _ = env.reset(seed=5, options={"episode": ep})
    assert np.array_equal(o1, o2)
    # observed: the arm and the belief, never the module's true pose
    b = env.ctl.belief_in_hand(env.part)
    assert np.allclose(o1[OBS_SLICES["in_hand"]], b.offset, atol=1e-6)


@EXACT
@pytest.mark.parametrize("k", [0, 1, 2])
def test_the_scripted_presentation_is_the_cells_present_through_the_env(env, k):
    """The env's ScriptedPresentPolicy (speed-matched) and TestCellController.present from the
    same start: the same image time, the same hand speed at the image, the same judgement."""
    _render_or_skip(env)
    ep = _episode(env, k)
    a = run_actor(env, ScriptedPresentPolicy(env), ep, 11)
    b = CellScript(env).run(ep, 11)
    assert a["success"] and b["success"], (a, b)
    assert a["time_s"] == b["time_s"] and a["drive_s"] == b["drive_s"]
    assert abs(a["capture_speed"] - b["capture_speed"]) < 1e-6
    assert a["capture_speed"] <= 0.02
    assert a["view"]["label_uv"] == b["view"]["label_uv"]
    assert np.abs(np.subtract(a["q_cmd_end"], b["q_cmd_end"])).max() < 1e-6


def _presented(env, ep):
    """The module presented by the script (not captured), the policy and the last obs."""
    pol = ScriptedPresentPolicy(env)
    obs, _ = env.reset(seed=1, options={"episode": ep})
    while True:
        a = pol(obs)
        if a[3] > 0:
            return pol, obs
        obs, *_ = env.step(a)


def test_the_rule_alone_is_fooled_off_the_front_and_the_premise_catches_it(env):
    """Swung 3 deg past the camera the window shows the robot's white links: the inspection
    rule reads a label (white over 8 %), but the window is off the module's front, so the
    presentation fails."""
    _render_or_skip(env)
    ep = _episode(env, 1)
    _presented(env, ep)
    env.ctl.q_cmd[0] += np.radians(3.0)
    env.swing += np.radians(3.0)
    env.ctl.step(30)
    v = env.view.look(env.data, env.part)
    assert not v["premise"] and v["front"] < 0.98
    assert inspect(env.line.camera_image("vision")).label        # fooled
    env.config = replace(env.config, action=replace(env.config.action, interlock=False))
    try:
        _, _, term, _, info = env.step(np.array([0.0, 0.0, 0.0, 1.0]))
    finally:
        env.config = replace(env.config, action=replace(env.config.action, interlock=True))
    assert term and info["outcome"]["failure"] == "off_front"
    assert info["outcome"]["label_render"] and not info["outcome"]["success"]


def test_the_capture_waits_for_the_capture_limit_and_the_interlock_holds_far_off(env):
    _render_or_skip(env)
    ep = _episode(env, 2)
    obs, _ = env.reset(seed=2, options={"episode": ep})
    # far from the station: the capture is ignored, the step goes on
    _, _, term, _, _ = env.step(np.array([0.0, 0.0, 0.0, 1.0]))
    assert not term and env.stats["capture_blocked"] == 1
    # presented at speed: the image waits for the hand to slow under 0.02 m/s
    pol, obs = _presented(env, ep)
    assert obs[OBS_SLICES["speed"]][0] > 0.02
    _, _, term, _, info = env.step(pol(obs))
    out = info["outcome"]
    assert term and out["capture_speed"] <= 0.02 and out["wait_steps"] >= 1
    assert out["success"] and out["label_proxy"] and out["premise"]


def test_the_shaping_rises_along_the_scripts_path_from_training_stream_starts():
    """The env amendment of 2026-12-08 (docs/v4_2_present_env.md section 11): the swing and turn
    potentials measure the way still to go along the joints' legal path (the base 240 deg the
    long way round), so the scripted presentation's potential rises at every step, from every
    tester's hand-offs, by the whole swing and turn."""
    e = CellPresentEnv(CellPresentConfig.from_yaml(os.path.join(ROOT, "configs",
                                                                "cell_present_r1.yaml")))
    try:
        rng = np.random.default_rng(7)
        testers = set()
        for k in range(5):
            ep = e.draw_episode(rng)
            testers.add(ep["handoff"]["tester"])
            pol = ScriptedPresentPolicy(e)
            obs, _ = e.reset(seed=700 + k, options={"episode": ep})
            go = obs[OBS_SLICES["swing"]] * np.pi
            assert go[0] == pytest.approx(e.q_goal[0] - e.swing) and go[0] > np.radians(230)
            phis = [e._phi]
            while True:
                obs, _, term, trunc, info = e.step(pol(obs))
                phis.append(e._phi)
                if term or trunc:
                    break
            assert info["outcome"]["captured"], info["outcome"]
            d = np.diff(phis)
            assert d.min() > -1e-3, (k, d.min())                    # (near-)monotone
            assert phis[-1] - phis[0] > np.radians(240)               # the whole swing at least
            assert abs(phis[-1]) < 0.2
        assert len(testers) >= 2
    finally:
        e.line.close()


def test_the_short_way_into_the_base_limit_no_longer_pays(env):
    """The pilot's trap (docs/v4_2_present_r1.md section 4): swinging the short way to the
    base's limit raised the old (wrapped) potential by about 1.1 and the long way first lowered
    it by about 2.1. Now the short way only lowers it, and the observation says the way to go is
    the long way, growing."""
    env.reset(seed=8, options={"episode": _episode(env, 5)})
    phi0, go0 = env._phi, env.to_go(commanded=True)[0]
    progress = 0.0
    for _ in range(40):
        obs, _, _, _, info = env.step(np.array([-1.0, 0.0, 0.0, -1.0]))
        progress += info["reward_terms"]["progress"]
    assert env.swing == pytest.approx(-2.89)
    assert env._phi < phi0 - 1.0 and progress < -1.0
    assert obs[OBS_SLICES["swing"]][0] * np.pi > go0 > 0


def test_the_command_never_leads_the_arm_by_more_than_the_cap(env):
    """The env amendment of 2026-12-08 (docs/v4_2_present_env.md section 12): at full command
    rate the base and wrist commands stay within max_lead of the measured joints; the script's
    command never comes near the cap."""
    cap = env.config.action.max_lead
    assert cap == 0.25
    _render_or_skip(env)
    env.reset(seed=9, options={"episode": _episode(env, 6)})
    for _ in range(40):
        q = env.data.qpos[env.arm.arm_qpos].copy()
        env.step(np.array([1.0, -1.0, 0.0, -1.0]))
        assert abs(env.swing - q[0]) <= cap + 1e-9 and abs(env.wrist - q[6]) <= cap + 1e-9
    pol = ScriptedPresentPolicy(env)
    obs, _ = env.reset(seed=9, options={"episode": _episode(env, 6)})
    lead = 0.0
    while True:
        q = env.data.qpos[env.arm.arm_qpos].copy()
        obs, _, term, trunc, _ = env.step(pol(obs))
        if term or trunc:
            break
        lead = max(lead, abs(env.swing - q[0]), abs(env.wrist - q[6]))
    assert lead < 0.75 * cap


def test_a_command_ahead_capture_is_no_longer_blurred_and_failing_early_saves_nothing(env):
    """Pilot 2's shortcut (docs/v4_2_present_r1.md section 8): swing at full command rate and
    ask for the image the moment the interlock passes. The command can no longer be far ahead,
    so the image waits for a hand under the capture limit; and a failure, early or late, pays the
    time cost of the whole budget."""
    _render_or_skip(env)
    r = env.config.reward
    budget = int(round(env.config.success.budget_s / env.dt))
    env.reset(seed=10, options={"episode": _episode(env, 7)})
    time_cost = 0.0
    while True:
        _, _, term, trunc, info = env.step(np.array([1.0, 0.0, 0.0, 1.0]))
        time_cost += info["reward_terms"]["time"]
        if term or trunc:
            break
    out = info["outcome"]
    assert term and out["captured"] and out["capture_speed"] <= 0.02
    assert out["failure"] != "blurred"
    if not out["success"]:
        assert time_cost == pytest.approx(-r.time * budget)
    # an image far off (the interlock off) fails at once and still pays the whole budget's time
    env.reset(seed=10, options={"episode": _episode(env, 7)})
    env.config = replace(env.config, action=replace(env.config.action, interlock=False))
    try:
        _, _, term, _, info = env.step(np.array([0.0, 0.0, 0.0, 1.0]))
    finally:
        env.config = replace(env.config, action=replace(env.config.action, interlock=True))
    assert term and not info["outcome"]["success"]
    assert info["reward_terms"]["time"] == pytest.approx(-r.time * budget)
    assert info["reward_terms"]["failure"] == -r.failure


def test_no_image_by_the_budget_fails(env):
    env.reset(seed=3, options={"episode": _episode(env, 0)})
    for _k in range(env.config.horizon):
        _, r, term, trunc, info = env.step(np.zeros(4))
        if term or trunc:
            break
    assert trunc and not term and _k == env.config.horizon - 1
    assert info["outcome"]["failure"] == "not_captured" and not info["outcome"]["success"]
    assert info["reward_terms"]["failure"] == -env.config.reward.failure


def test_the_hand_stays_level_and_near_the_carry_height():
    e = CellPresentEnv(CellPresentConfig())
    try:
        e.reset(seed=4, options={"episode": {"handoff": e.pool[3], "shift": [0.0, 0.0],
                                             "tilt": 0.0}})
        for _ in range(12):
            e.step(np.array([0.3, -0.2, 1.0, -1.0]))
        pos, R = e.ctl.ik.forward(e.ctl.q_cmd)
        assert abs(pos[2] - e.ctl.config.carry_height - 0.008) < 0.002
        assert -R[2, 2] > np.cos(np.radians(1.0))
        assert e.height == pytest.approx(0.008)
    finally:
        e.line.close()


def test_the_stretch_widens_the_place_in_the_hand_and_the_belief_follows():
    v = replace(CellPresentConfig().variation, hand_shift=0.004, hand_tilt=2.0)
    e = CellPresentEnv(CellPresentConfig(variation=v))
    try:
        ep = e.draw_episode(np.random.default_rng(1))
        assert any(ep["shift"]) and ep["tilt"] != 0.0
        base = {"handoff": ep["handoff"], "shift": [0.0, 0.0], "tilt": 0.0}

        def in_hand():
            d = e.data
            Rt = d.site_xmat[e.arm.tcp_site].reshape(3, 3)
            return Rt.T @ (d.xpos[e.part.body] - d.site_xpos[e.arm.tcp_site])

        e.setup(base)
        p0, b0 = in_hand(), e.ctl.in_hand[e.part.body].offset.copy()
        e.setup(ep)
        p1, b1 = in_hand(), e.ctl.in_hand[e.part.body].offset.copy()
        assert np.allclose(p1 - p0, [ep["shift"][0], 0.0, ep["shift"][1]], atol=3e-4)
        assert np.allclose(b1 - b0, [ep["shift"][0], 0.0, ep["shift"][1]], atol=1e-12)
        assert e.line.attached(e.part)
    finally:
        e.line.close()


def test_the_training_only_widening_is_the_stretchs_and_never_evaluated():
    """train_stretch (round 1's proposal): a training env draws the stretch's widened place in
    the hand; the config as evaluated (validation, the sets) keeps the variation as written."""
    from polypanda.environments.cell_present import STRETCH
    cfg = CellPresentConfig.from_yaml(os.path.join(ROOT, "configs", "cell_present_r1.yaml"))
    assert cfg.train_stretch and cfg.fast_scripts
    assert cfg.for_evaluation().train_stretch is False
    assert cfg.for_evaluation().variation == CellPresentConfig().variation
    assert replace(cfg, train_stretch=False, fast_scripts=False) == CellPresentConfig()
    e = CellPresentEnv(cfg)
    try:
        v = e.config.variation
        assert (v.hand_shift, v.hand_tilt, v.belief_follows) == (
            STRETCH["hand_shift"], STRETCH["hand_tilt"], STRETCH["belief_follows"])
        assert not e.config.train_stretch
        ep = e.draw_episode(np.random.default_rng(0))
        assert any(ep["shift"]) and ep["tilt"] != 0.0
    finally:
        e.line.close()


def test_validation_replays_fixed_episodes_with_the_presentations_cells(env):
    """Round 1's validation (eval_fixed_episodes): the same training-stream episodes each time,
    summarised per tester (training/fixed_eval.PRESENT)."""
    from polypanda.training.fixed_eval import PRESENT, FixedEpisodes, cells_for
    assert cells_for(env) is PRESENT
    _render_or_skip(env)
    w = FixedEpisodes(env, 2, 100000)
    pol = ScriptedPresentPolicy(env)
    for _ in range(2):
        obs, _ = w.reset()
        while True:
            obs, _, term, trunc, _ = w.step(pol(obs))
            if term or trunc:
                break
    s = w.summary()
    assert s["n"] == 2 and s["captured_episodes"] == 2 and set(s["cells"]) <= {"TA", "TB", "TC"}
    assert s["success"] == s["premise_episodes"] == 2 and s["failures"] == {}


def test_a_learned_presentation_in_the_cells_slot_keeps_the_contract(env):
    """PolicyPresent (its policy the env's scripted presentation) in a TestCellController's
    present slot on the same scene, from a real hand-off: the slot's contract holds before and
    after, the env judges the presentation a success, and the cell's own image then sees the
    label."""
    _render_or_skip(env)
    cfg = env.config
    actor = PolicyPresent("run:standin_present", act=ScriptedPresentPolicy(env), config=cfg)
    tc = TestCellController(env.line, door="line_camera", seed=0, sensing="realistic",
                            speed_limit=cfg.speed_limit, fast_scripts=True,
                            check_contracts=True, slots={"present": actor})
    ep = _episode(env, 4)
    env.setup(ep)
    tc.q_cmd, tc.grip = env.ctl.q_cmd.copy(), env.ctl.grip
    tc.in_hand = dict(env.ctl.in_hand)
    tc.governor.reset(tc.q_cmd)
    out = tc.run_slot("present", part=env.part)
    assert out["contract"] == {"before": [], "after": []}
    assert out["skill"]["success"] and out["skill"]["label_seen"] and out["skill"]["premise"]
    assert out["skill"]["capture_speed"] <= 0.02 and not out["front_held"]
    assert tc.capture_wait() == 0.0                    # the env already waited
    assert tc.look("vision").label
    mujoco.mj_forward(env.model, env.data)
