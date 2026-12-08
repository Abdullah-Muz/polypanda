"""v4.2 unload round 1's configs (configs/cell_unload_r1.yaml, configs/cell_unload_ppo_r1.yaml)
and the training-only stretch camera (CellUnloadConfig.train_stretch_camera; docs/v4_2_targets.md
4.3, decided 2026-12-01). Nothing is trained here."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
from polypanda.environments.insertion import STRETCH
from polypanda.environments.tasks import task_spec
from polypanda.training.config import TrainConfig
from polypanda.training.fixed_eval import FixedEpisodes

ROOT = Path(__file__).resolve().parents[1]
CELL = {"camera_xy": 0.0008, "camera_xy_clip": 0.003, "camera_yaw": 0.5, "camera_yaw_clip": 2.0}


def _cams(v) -> list[dict]:
    return [{k: getattr(c, k) for k in CELL} for c in (v, v.insertion)]


def test_round_1s_env_is_the_env_as_built_plus_the_decided_choices():
    v1 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_v1.yaml")
    r1 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r1.yaml")
    assert v1 == CellUnloadConfig() and not v1.fast_scripts and not v1.train_stretch_camera
    assert r1.fast_scripts and r1.train_stretch_camera and r1.horizon == 300
    assert replace(r1, fast_scripts=False, train_stretch_camera=False) == v1
    assert _cams(r1.variation) == [CELL, CELL]                 # as written: the cell's


def test_the_stretch_camera_is_for_training_only():
    r1 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r1.yaml")
    ev = r1.for_evaluation()
    assert not ev.train_stretch_camera and not ev.curriculum.enabled
    assert _cams(ev.variation) == [CELL, CELL]
    s = r1.stretched()
    assert not s.train_stretch_camera and _cams(s.variation) == [STRETCH, STRETCH]
    # the stretch set's distribution is the one training widens to (make_cell_unload_sets)
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(
        "make_cell_unload_sets", ROOT / "scripts" / "make_cell_unload_sets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_cell_unload_sets"] = mod
    spec.loader.exec_module(mod)
    assert asdict(mod.config("unload_stretch_v1").variation) == asdict(s.variation)
    # the training env draws at the stretch, the evaluation env at the cell's
    train, val = CellUnloadEnv(r1), CellUnloadEnv(ev)
    try:
        assert _cams(train.config.variation) == [STRETCH, STRETCH]
        assert _cams(val.config.variation) == [CELL, CELL]
        rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
        big = [np.hypot(*train.draw_episode(rng_a)["seen_err"]["xy"]) for _ in range(200)]
        small = [np.hypot(*val.draw_episode(rng_b)["seen_err"]["xy"]) for _ in range(200)]
        assert max(small) <= 0.003 + 1e-12 and max(big) > 0.003 and max(big) <= 0.004 + 1e-12
    finally:
        train.close()
        val.close()


def test_round_1s_ppo_is_the_insertions_round_2_at_4_envs():
    r1 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r1.yaml")
    ins = TrainConfig.from_yaml(ROOT / "configs" / "insertion_ppo_r2.yaml")
    assert r1.task == "cell_unload" and r1.init_from is None          # pure PPO from scratch
    assert r1.n_envs * r1.ppo.n_steps == ins.n_envs * ins.ppo.n_steps == 4096
    assert replace(r1.ppo, n_steps=ins.ppo.n_steps) == ins.ppo
    assert r1.eval_fixed_episodes and r1.eval_seed == 100000 and r1.eval_episodes == 60
    env_cfg = task_spec(r1.task).config_cls.from_yaml(ROOT / r1.env_config)
    assert isinstance(env_cfg, CellUnloadConfig) and env_cfg.train_stretch_camera


def test_round_1s_validation_rows_run_on_the_unload():
    """The runner's fixed-episode validation (training/fixed_eval) on the evaluated unload env:
    rows per tester (the unload's episodes carry the insertion's keys)."""
    r1 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r1.yaml")
    env = FixedEpisodes(CellUnloadEnv(replace(r1.for_evaluation(), horizon=2)), n=3,
                        seed=100000)
    try:
        for _ in range(3):
            env.reset()
            done = False
            while not done:
                _, _, term, trunc, _ = env.step(np.zeros(5, dtype=np.float32))
                done = term or trunc
        rows = env.get_rows()
        assert [r["tester"] for r in rows] == [e["tester"] for e in env.episodes]
        assert env.summary()["n"] == 3
    finally:
        env.unwrapped.close()
