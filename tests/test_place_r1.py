"""v4.2 the place skill's development round 1 (docs/v4_2_place_r1.md): its validation rows and
summary (training/fixed_eval.py, PLACE) and its configs (configs/cell_place_r1*.yaml,
configs/cell_place_ppo_r1*.yaml)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
from polypanda.environments.tasks import task_spec
from polypanda.training.config import TrainConfig
from polypanda.training.fixed_eval import (
    INSERTION,
    PLACE,
    FixedEpisodes,
    cells_for,
    summarize_place,
)

ROOT = Path(__file__).resolve().parents[1]


def test_place_rows_are_per_target_and_the_summary_counts_how_far_a_policy_gets():
    cfg = replace(CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_r1.yaml")
                  .for_evaluation(), horizon=2)
    env = FixedEpisodes(CellPlaceEnv(cfg), n=3, seed=100000)
    try:
        assert env.task_cells is PLACE and cells_for(env.unwrapped) is PLACE
        assert INSERTION is not PLACE     # (the place env subclasses the insertion's)
        hover = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        for _ in range(3):
            env.reset()
            done = False
            while not done:
                _, _, term, trunc, _ = env.step(hover)
                done = term or trunc
        rows = env.get_rows()
        assert [r["index"] for r in rows] == [0, 1, 2]
        assert [r["where"] for r in rows] == [e["target"]["where"] for e in env.episodes]
        assert all(not r["success"] and r["failure"] == "not_released" and r["steps"] == 2
                   for r in rows)
        s = env.summary()
        assert s == summarize_place(rows) and s["n"] == 3 and s["success"] == 0
        assert sum(int(v.split("/")[1]) for v in s["cells"].values()) == 3
        assert s["failures"] == {"not_released": 3} and s["hover_episodes"] == 3
        assert s["released_episodes"] == 0 and s["time_s_success"] is None
        assert json.loads(json.dumps(s)) == s
    finally:
        env.unwrapped.line.close()


def test_the_place_summary_counts_failures_damage_and_the_successes_spread():
    def row(where, ok, failure, force, time_s=None, released=True, seated=True):
        return {"where": where, "pocket": 0, "filled": 1, "success": ok, "failure": failure,
                "steps": 100, "time_s": time_s, "peak_force": force, "seated": seated,
                "camera": seated, "released": released, "gap_mm": 0.1, "release_blocked": 0,
                "peak_arm_force": 0.0}
    rows = [row("pass_tray", True, None, 10.0, 5.0), row("pass_tray", True, None, 20.0, 6.0),
            row("rework_tray", False, "damage", 61.0, released=False, seated=False),
            row("fail_bin", True, None, 0.0, 3.0),
            row("pass_tray", False, "not_released", 0.0, released=False, seated=False)]
    s = summarize_place(rows)
    assert s["cells"] == {"fail_bin": "1/1", "pass_tray": "2/3", "rework_tray": "0/1"}
    assert s["failures"] == {"damage": 1, "not_released": 1} and s["damage_episodes"] == 1
    assert s["hover_episodes"] == 1 and s["contact_episodes"] == 3 and s["released_episodes"] == 3
    assert s["time_s_success"][0] == 5.0 and s["time_s_success"][2] == 6.0
    assert s["tray_force_success"] == [15.0, 19.0, 20.0]     # the trays only, not the bin


def test_round_1s_configs_keep_the_envs_v4_2_conditions():
    v1 = CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_v1.yaml")
    r1 = CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_r1.yaml")
    # round 1 = the env as built + the speed-matched aim + the speed-matched training pool + the
    # FAIL bin's larger training share (pilot 1)
    assert r1.fast_scripts and r1.variation.handoff_pool.endswith("_train_v2.json")
    assert tuple(r1.variation.target_weights) == (0.5, 0.25, 0.25)
    assert replace(r1, fast_scripts=False,
                   variation=replace(r1.variation, handoff_pool=v1.variation.handoff_pool,
                                     target_weights=v1.variation.target_weights)) == v1
    pool = json.loads((ROOT / r1.variation.handoff_pool).read_text())
    assert pool["seed"] == 20261220 and pool["fast"] and len(pool["handoffs"]) == 600
    assert r1.tray_clearance == 0.001 and r1.grasp_torquescale == 5.0
    assert r1.speed_limit is not None and r1.success.force_limit == 50.0
    for name in ("cell_place_ppo_r1.yaml", "cell_place_ppo_r1_pilot.yaml"):
        cfg = TrainConfig.from_yaml(ROOT / "configs" / name)
        assert cfg.task == "cell_place" and cfg.algorithm == "ppo"
        assert cfg.init_from is None                          # pure PPO from scratch
        assert cfg.eval_fixed_episodes and cfg.eval_seed == 100000
        assert cfg.n_envs * cfg.ppo.n_steps == 4096
        assert isinstance(task_spec(cfg.task).config_cls.from_yaml(ROOT / cfg.env_config),
                          CellPlaceConfig)
    r1t = TrainConfig.from_yaml(ROOT / "configs" / "cell_place_ppo_r1.yaml")
    pt = TrainConfig.from_yaml(ROOT / "configs" / "cell_place_ppo_r1_pilot.yaml")
    assert r1t.env_config == "configs/cell_place_r1.yaml"
    assert pt.env_config == "configs/cell_place_r1.yaml"
    # the pilot is the round's run but for its length and its validation's pace
    assert replace(pt, total_timesteps=r1t.total_timesteps,
                   eval_freq=r1t.eval_freq, checkpoint_freq=r1t.checkpoint_freq) == r1t
