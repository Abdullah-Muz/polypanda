"""v4.2 unload round 2 (docs/v4_2_unload_r2.md; the user, 2026-12-08): the configs, the turned
hover starts (training only) and the grip's stillness rule, and that the speed-matched script is
untouched by the rule. Nothing is trained here."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
R1 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r1.yaml")
R2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r2.yaml")


def test_round_2s_env_is_round_1s_plus_the_two_changes():
    assert R2.train_hover_turn and R2.action.grip_speed == 0.015
    assert not R1.train_hover_turn and R1.action.grip_speed is None
    assert CellUnloadConfig().action.grip_speed is None and not CellUnloadConfig().train_hover_turn
    assert replace(R2, train_hover_turn=False,
                   action=replace(R2.action, grip_speed=None)) == R1
    ev = R2.for_evaluation()
    assert not ev.train_hover_turn and not ev.curriculum.enabled and not ev.train_stretch_camera
    assert ev.action.grip_speed == 0.015                 # the rule is the action layer's: kept


def test_round_2s_ppo_is_round_1s_at_2m_steps():
    r1 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r1.yaml")
    r2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r2.yaml")
    assert r2.env_config == "configs/cell_unload_r2.yaml" and r2.total_timesteps == 2_000_000
    assert replace(r2, env_config=r1.env_config, total_timesteps=r1.total_timesteps) == r1
    assert tuple(r2.ppo.log_std_init) == (-1.6, -1.6, -1.6, -1.6, -1.0)   # the grip's noise free
    assert r2.init_from is None and r2.torch_threads == 1 and r2.n_envs == 4


def _yaw_err_deg(env) -> float:
    return abs(float(np.degrees(env.yaw_cmd - env.hand_yaw())))


def test_the_hover_starts_are_part_turned_in_training_only():
    """At the drawer the commanded grasp is a large wrist turn from the carry start; round 2's
    hover starts put the wrist anywhere between, round 1's (and evaluation's) at the grasp."""
    errs = {}
    for name, cfg in (("r1", R1), ("r2", R2), ("r2_eval", R2.for_evaluation())):
        env = CellUnloadEnv(cfg)
        try:
            errs[name] = []
            for s in range(6):
                env.reset(seed=900 + s, options={"tester": "TB", "start_height": 0.05})
                errs[name].append(_yaw_err_deg(env))
            # held starts grip at the commanded yaw whatever the option
            env.reset(seed=950, options={"tester": "TB", "start_height": -0.005})
            assert env.held and _yaw_err_deg(env) < 3.0
        finally:
            env.close()
    assert max(errs["r1"]) < 3.0 and max(errs["r2_eval"]) < 3.0
    assert max(errs["r2"]) > 20.0 and len({round(e) for e in errs["r2"]}) > 3


def test_the_turn_lies_between_the_carry_yaw_and_the_grasps():
    # (no curriculum draw: a reset without a start height is the carry start)
    env = CellUnloadEnv(replace(R2, curriculum=replace(R2.curriculum, enabled=False)))
    try:
        for s in range(4):
            env.reset(seed=970 + s, options={"tester": "TB"})        # the carry start
            carry_err = _yaw_err_deg(env)
            env.reset(seed=970 + s, options={"tester": "TB", "start_height": 0.08})
            assert _yaw_err_deg(env) <= carry_err + 3.0
    finally:
        env.close()


@pytest.mark.parametrize("cfg_name", ["r1", "r2"])
def test_the_stillness_rule_refuses_a_moving_grip(cfg_name):
    cfg = {"r1": R1, "r2": R2}[cfg_name].for_evaluation()
    env = CellUnloadEnv(cfg)
    try:
        env.reset(seed=990, options={"tester": "TA", "start_height": 0.04})
        # down at the full 10 mm per step asking to grip all the way: in the window (20 mm and
        # under) the hand is still moving fast
        tcp = env.arm.tcp_site
        for _ in range(8):
            if env.grip_closed or env.data.site_xpos[tcp][2] - env.origin[2] < 0.012:
                break
            env.step(np.array([0.0, 0.0, -1.0, 0.0, 1.0], dtype=np.float32))
        assert env.data.site_xpos[tcp][2] - env.origin[2] < 0.02
        if cfg_name == "r1":
            assert env.grip_closed and env.stats["grip_moving"] == 0      # round 1: no rule
            return
        assert not env.grip_closed and env.stats["grip_moving"] >= 1
        # stop (the target ran on to the box's floor, 5 mm under the centre: 5 mm back up, into
        # the window); once still, the same request closes the fingers
        env.step(np.array([0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32))
        for _ in range(15):
            env.step(np.zeros(5, dtype=np.float32))
        assert env.tcp_speed() < cfg.action.grip_speed
        env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
        assert env.grip_closed
    finally:
        env.close()


def test_the_script_starts_its_grip_still():
    """The speed-matched scripted unload is never refused by the rule: its rows under round 2's
    env are round 1's (a few episodes here; the whole dev set in results/v4/v42_unload_r2)."""
    env = CellUnloadEnv(R2.for_evaluation())
    try:
        for s in range(3):
            env.reset(seed=5000 + s)
            act = env.standin_policy
            obs, done = env.observation(), False
            while not done:
                obs, _, term, trunc, info = env.step(act(obs))
                done = term or trunc
            assert info["outcome"]["success"] and env.stats["grip_moving"] == 0
            assert env.stats["grip_closes"] == 1
    finally:
        env.close()


def test_the_dev_evaluators_script_check_passes_in_round_2s_env(tmp_path):
    out = tmp_path / "check.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_unload_policy_dev.py"),
                    "--check-script", "--env", str(ROOT / "configs" / "cell_unload_r2.yaml"),
                    "--n", "3", "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    assert json.loads(out.read_text())["summary"]["check_script_rows_differ"] == []
