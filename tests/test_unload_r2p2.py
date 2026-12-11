"""v4.2 unload round 2, pilot 2 (docs/v4_2_unload_r2.md section 5; the user, 2026-12-09): the
configs, the turned hover starts only from 50 mm up, and the curriculum's raise on the hover
starts' own rate. Nothing is trained here."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
from polypanda.environments.insertion import InsertionCurriculumConfig
from polypanda.training.callbacks import ReverseCurriculumCallback
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
R2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r2.yaml")
P2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r2p2.yaml")


def test_pilot_2s_env_is_pilot_1s_plus_the_two_changes():
    assert P2.train_hover_turn_min == 0.05
    assert P2.curriculum.raise_on == "hover" and P2.curriculum.raise_above == 0.5
    assert P2.action.grip_speed == 0.015 and P2.train_hover_turn      # kept
    assert replace(P2, train_hover_turn_min=0.0,
                   curriculum=replace(P2.curriculum, raise_on="all", raise_above=0.7)) == R2
    # the defaults change nothing elsewhere
    assert CellUnloadConfig().train_hover_turn_min == 0.0
    assert InsertionCurriculumConfig().raise_on == "all"
    # as evaluated, pilot 2's env is pilot 1's (both changes are training-only)
    ev1, ev2 = R2.for_evaluation(), P2.for_evaluation()
    assert not ev2.train_hover_turn and not ev2.curriculum.enabled
    assert replace(ev2, train_hover_turn_min=0.0, curriculum=ev1.curriculum) == ev1


def test_pilot_2s_ppo_is_pilot_1s_with_its_env():
    r2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r2.yaml")
    p2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r2p2.yaml")
    assert p2.env_config == "configs/cell_unload_r2p2.yaml" and p2.total_timesteps == 2_000_000
    assert replace(p2, env_config=r2.env_config) == r2


def _yaw_err_deg(env) -> float:
    return abs(float(np.degrees(env.yaw_cmd - env.hand_yaw())))


def test_the_hover_starts_turn_only_from_50_mm_up():
    """At the drawer (a large turn from the carry start): under 50 mm pilot 2's hover starts are
    at the commanded yaw, as round 1's; from 50 mm up part-turned, as pilot 1's."""
    env = CellUnloadEnv(P2)
    try:
        low, high = [], []
        for s in range(6):
            env.reset(seed=900 + s, options={"tester": "TB", "start_height": 0.025})
            low.append(_yaw_err_deg(env))
            env.reset(seed=900 + s, options={"tester": "TB", "start_height": 0.08})
            high.append(_yaw_err_deg(env))
        env.reset(seed=950, options={"tester": "TB", "start_height": -0.005})
        assert env.held and _yaw_err_deg(env) < 3.0
    finally:
        env.close()
    assert max(low) < 3.0
    assert max(high) > 20.0 and len({round(e) for e in high}) > 3


class _Envs:
    def __init__(self):
        self.calls = []

    def env_method(self, name, *args):
        self.calls.append((name, *args))


def _callback(cur, tmp_path):
    envs, logged = _Envs(), {}
    model = SimpleNamespace(get_env=lambda: envs, num_timesteps=0,
                            logger=SimpleNamespace(record=logged.__setitem__))
    cb = ReverseCurriculumCallback(cur, cap=0.3, log_path=tmp_path / "c.jsonl")
    cb.init_callback(model)
    cb.on_training_start({}, {})

    def episodes(successes, height):
        for ok in successes:
            cb.locals = {"dones": [True], "infos": [{"is_success": ok, "start_height": height}]}
            cb.on_step()

    return cb, envs, logged, episodes


def test_the_raise_reads_the_hover_starts_only(tmp_path):
    cur = replace(P2.curriculum, window=4)
    cb, envs, logged, episodes = _callback(cur, tmp_path)
    episodes([True] * 10, height=-0.005)        # held starts: logged, not in the rule
    episodes([False] * 5, height=None)          # carry starts: neither
    assert cb.high == pytest.approx(0.005) and len(cb.successes) == 10
    episodes([True, True, False], height=0.003)
    assert cb.high == pytest.approx(0.005)      # 3 hover starts: no decision yet
    episodes([True], height=0.0)                # the 4th (h = 0 is a hover start): 75 % > 50 %
    assert cb.high == pytest.approx(0.0075) and envs.calls[-1] == ("set_start_high", 0.0075)
    rec = json.loads((tmp_path / "c.jsonl").read_text().splitlines()[0])
    assert rec["raise_on"] == "hover" and rec["hover_episodes"] == 4
    assert rec["success_rate"] == 0.75 and rec["all_success_rate"] == pytest.approx(13 / 14)
    assert rec["bins"] == {"inside": "10/10", "carry": "0/5", "0-5mm": "3/4"}
    assert logged["curriculum/success_rate"] == 0.75
    # exactly 50 % stays (the rule is "over"); however good the held starts
    episodes([True] * 20, height=-0.005)
    episodes([True, False, True, False], height=0.006)
    assert cb.high == pytest.approx(0.0075)
    # under 20 % lowers
    episodes([False] * 4, height=0.006)
    assert cb.high == pytest.approx(0.005)


def test_the_all_episode_rule_is_unchanged(tmp_path):
    """Pilot 1's rule ("all", 70 %): the held starts count, so a window of held successes raises
    whatever the hover starts do."""
    cur = replace(R2.curriculum, window=4)
    cb, envs, logged, episodes = _callback(cur, tmp_path)
    episodes([False] * 3, height=0.01)
    episodes([True], height=-0.005)             # 1/4: stays (above 20 %)
    assert cb.high == pytest.approx(0.005)
    episodes([True] * 4, height=-0.005)
    assert cb.high == pytest.approx(0.0075)
    rec = json.loads((tmp_path / "c.jsonl").read_text().splitlines()[-1])
    assert "raise_on" not in rec and rec["success_rate"] == 1.0


def test_a_bad_raise_on_is_refused():
    with pytest.raises(ValueError):
        ReverseCurriculumCallback(replace(P2.curriculum, raise_on="carry"))
