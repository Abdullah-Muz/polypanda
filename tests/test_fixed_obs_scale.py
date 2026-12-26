"""The fixed input scale (training/fixed_scale.py): off, the normalization is byte-identical;
on, only the named x and y are pinned, and a saved file carries them. No simulation, no training."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
    sync_envs_normalization,
)

from polypanda.environments import cell_place
from polypanda.training import fixed_scale
from polypanda.training.config import TrainConfig

N, NAMES = cell_place.OBS_DIM, TrainConfig().fixed_obs_scale_inputs
IDX = fixed_scale.pinned_index(cell_place.CellPlaceEnv, NAMES)


class Noise(gym.Env):
    """The place's observation shape, filled with seeded noise of very different spreads."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (N,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self):
        self.rng, self.t = np.random.default_rng(3), 0

    def _obs(self):
        return (self.rng.normal(size=N) * np.geomspace(1e-3, 10, N)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        return self._obs(), float(self.t % 3), self.t % 7 == 0, False, {}


def _stream(scale, touch=True, steps=60):
    env = VecNormalize(DummyVecEnv([Noise, Noise]), gamma=0.99)
    if touch:
        fixed_scale.apply(env, cell_place.CellPlaceEnv, scale, NAMES)
    norm, raw, rewards = [env.reset()], [env.get_original_obs()], []
    for _ in range(steps):
        o, r, _, _ = env.step([[0.0], [0.0]])
        norm.append(o)
        raw.append(env.get_original_obs())
        rewards.append(r)
    return env, np.array(norm), np.array(raw), np.array(rewards)


def test_off_by_default_and_byte_identical():
    assert TrainConfig().fixed_obs_scale_m is None
    a_env, a, _, ra = _stream(None, touch=False)
    b_env, b, _, rb = _stream(None)
    assert type(b_env.obs_rms) is RunningMeanStd
    assert a.tobytes() == b.tobytes() and ra.tobytes() == rb.tobytes()
    assert a_env.obs_rms.var.tobytes() == b_env.obs_rms.var.tobytes()


def test_on_pins_only_the_named_x_and_y():
    _, a, raw, ra = _stream(None)
    _, b, raw_b, rb = _stream(0.015)
    assert raw.tobytes() == raw_b.tobytes() and ra.tobytes() == rb.tobytes()
    other = np.setdiff1d(np.arange(N), IDX)
    assert a[..., other].tobytes() == b[..., other].tobytes()
    want = np.clip(raw[..., IDX] / 0.015, -10, 10)
    assert b[..., IDX] == pytest.approx(want, abs=1e-3)
    s = cell_place.OBS_SLICES
    assert sorted(IDX) == sorted(s[n].start + k for n in NAMES for k in (0, 1))


def test_validation_and_a_saved_file_carry_the_scale(tmp_path):
    env, *_ = _stream(0.015)
    val = VecNormalize(DummyVecEnv([Noise]), norm_reward=False, training=False)
    sync_envs_normalization(env, val)
    env.save(str(tmp_path / "v.pkl"))
    back = VecNormalize.load(str(tmp_path / "v.pkl"), DummyVecEnv([Noise]))
    for e in (val, back):
        assert np.all(e.obs_rms.mean[IDX] == 0) and np.all(e.obs_rms.var[IDX] == 0.015 ** 2)
        assert e.obs_rms.var.tobytes() == env.obs_rms.var.tobytes()


def test_bad_settings_are_refused():
    env = VecNormalize(DummyVecEnv([Noise]))
    for scale, names in ((0.0, NAMES), (0.015, ("force_x",)), (0.015, ("q",)), (0.015, ())):
        with pytest.raises(ValueError):
            fixed_scale.apply(env, cell_place.CellPlaceEnv, scale, names)
