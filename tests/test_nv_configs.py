"""The next version's six configs differ from the ones they start from in the named fields only,
and carry the pre-registration's values. No simulation."""

from __future__ import annotations

import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pytest

from polypanda.environments.cell_place import CellPlaceConfig
from polypanda.environments.cell_unload import CellUnloadConfig
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))
OLD_UNLOAD, OLD_PLACE = "cell_unload_v2", "cell_place_r2"


def flat(x, at="") -> dict:
    if not isinstance(x, dict):
        return {at: x}
    return {k: v for n, y in x.items() for k, v in flat(y, f"{at}.{n}" if at else n).items()}


def diff(cls, new: str, old: str) -> dict:
    """{field: the new value} where the two configs differ, every field of the class compared."""
    a, b = (flat(asdict(cls.from_yaml(ROOT / "configs" / f"{f}.yaml"))) for f in (new, old))
    return {k: a.get(k) for k in a.keys() | b.keys() if a.get(k, "absent") != b.get(k, "absent")}


def test_the_unload_is_v44s_with_the_final_grip_rule_and_without_the_height_cost():
    d = diff(CellUnloadConfig, "nv_unload_r1", OLD_UNLOAD)
    assert d.pop("reward.centre") == 0.0             # (the pads' and the twist's costs stay)
    rad = np.radians
    assert d == {"action." + k: v for k, v in dict(
        grip_low=-0.0015, grip_high=-0.0008, grip_pad=0.001, grip_yaw=float(rad(1.5)),
        grip_still=True, hold_low=-0.0022, hold_high=0.0, hold_pad=0.001,
        hold_yaw=float(rad(2.0)), reopen_steps=12, held_start_height=-0.00115).items()}
    import grip_rule_check
    a = CellUnloadConfig.from_yaml(ROOT / "configs" / "nv_unload_r1.yaml").action
    assert {k: getattr(a, k) for k in grip_rule_check.rule()} == grip_rule_check.rule()
    assert a.window_middle == pytest.approx(a.held_start_height)


def test_the_unloads_training_is_v44s_but_the_task_the_env_and_the_early_stop():
    assert diff(TrainConfig, "nv_unload_r1_ppo", OLD_UNLOAD + "_ppo") == {
        "task": "cell_unload_window", "env_config": "configs/nv_unload_r1.yaml",
        "stall_stop_at": (1_900_000, 2_000_000), "stall_stop_below": 45}
    c = TrainConfig.from_yaml(ROOT / "configs" / "nv_unload_r1_ppo.yaml")
    # the validations the stop reads exist: 60 fixed episodes, at whole steps of every env
    assert c.eval_episodes == 60 and c.eval_fixed_episodes and c.eval_freq % c.n_envs == 0
    assert all(a % c.eval_freq == 0 and a <= c.total_timesteps for a in c.stall_stop_at)
    assert c.checkpoint_freq == 100_000 and c.total_timesteps == 4_000_000


def test_the_unloads_round_2_adds_only_the_narrowing_window():
    assert diff(CellUnloadConfig, "nv_unload_r2", "nv_unload_r1") == {
        "train_window": None,                        # (the flattened old side's one entry)
        "train_window.grip_low": -0.0032, "train_window.grip_high": 0.0,
        "train_window.hold_low": -0.0032, "train_window.hold_high": 0.001,
        "train_window.steps": 1_500_000}
    assert diff(TrainConfig, "nv_unload_r2_ppo", "nv_unload_r1_ppo") == {
        "env_config": "configs/nv_unload_r2.yaml"}
    r1, r2 = (CellUnloadConfig.from_yaml(ROOT / "configs" / f"nv_unload_r{k}.yaml")
              for k in (1, 2))
    assert r1.for_evaluation() == r2.for_evaluation()


def test_the_place_is_v42s_with_the_new_handoffs_and_the_bin_fix():
    assert diff(CellPlaceConfig, "nv_place_r1", OLD_PLACE) == {
        "variation.handoff_pool": "data/handoff/nv_place_handoffs_train.json",
        "reward.bin_wait": "held"}
    fix = CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_v2_r2.yaml")
    new = CellPlaceConfig.from_yaml(ROOT / "configs" / "nv_place_r1.yaml")
    assert new.reward == fix.reward and new.for_evaluation().reward.bin_wait == "over"
    assert diff(TrainConfig, "nv_place_r1_ppo", "cell_place_ppo_r2") == {
        "env_config": "configs/nv_place_r1.yaml"}


def test_the_places_round_2_adds_only_the_fixed_scale():
    assert diff(TrainConfig, "nv_place_r2_ppo", "nv_place_r1_ppo") == {"fixed_obs_scale_m": 0.015}


def test_every_training_field_added_for_this_version_is_off_in_every_other_config():
    off = TrainConfig()
    assert (off.stall_stop_at, off.fixed_obs_scale_m) == (None, None)
    assert CellUnloadConfig().train_window is None
    n = 0
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        text = p.read_text()
        if not p.name.startswith("nv_"):
            n += 1
            assert "stall_stop" not in text and "train_window" not in text, p.name
    assert n > 100
    assert {f.name for f in fields(TrainConfig)} >= {"stall_stop_at", "stall_stop_below"}


def test_the_configs_mean_what_a_run_of_theirs_would_save():
    """A run writes its resolved config beside itself; the evaluators read that file."""
    import yaml

    from polypanda.config import from_dict
    from polypanda.training.runner import plain
    for name in ("nv_unload_r1", "nv_unload_r2"):
        c = CellUnloadConfig.from_yaml(ROOT / "configs" / f"{name}.yaml")
        assert from_dict(CellUnloadConfig, yaml.safe_load(yaml.safe_dump(plain(c)))) == c
    c = TrainConfig.from_yaml(ROOT / "configs" / "nv_unload_r2_ppo.yaml")
    assert from_dict(TrainConfig, yaml.safe_load(yaml.safe_dump(plain(c)))) == c
    assert replace(c, stall_stop_at=None) != c
