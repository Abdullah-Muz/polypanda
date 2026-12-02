"""v4.2 the place skill's development round 1 (docs/v4_2_place_r1.md): its validation rows and
summary (training/fixed_eval.py, PLACE), its configs (configs/cell_place_r1*.yaml,
configs/cell_place_ppo_r1*.yaml) and the speed-matched release-and-retract
(CellPlaceConfig.fast_retract, user 2026-12-01)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy
from polypanda.environments.tasks import task_spec
from polypanda.training.callbacks import LogStdCeilingCallback
from polypanda.training.config import PPOParams, TrainConfig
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
    # FAIL bin's larger training share and the speed-matched retract (both after pilot 1)
    assert r1.fast_scripts and r1.variation.handoff_pool.endswith("_train_v2.json")
    assert tuple(r1.variation.target_weights) == (0.5, 0.25, 0.25) and r1.fast_retract
    assert replace(r1, fast_scripts=False, fast_retract=False,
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


# --- the release's falling noise ceiling (user, 2026-12-01, after pilot 2) ----------------------
def test_round_1_caps_only_the_release_noise_and_only_late():
    for name in ("cell_place_ppo_r1.yaml", "cell_place_ppo_r1_pilot.yaml"):
        p = TrainConfig.from_yaml(ROOT / "configs" / name).ppo
        assert p.log_std_init == (-1.6, -1.6, -1.6, -1.6, -1.0)   # pilot 2's noise
        assert p.log_std_final == (None, None, None, None, -3.0)
        assert p.log_std_anneal_start == 300_000
        assert p.log_std_anneal_steps == 300_000
    assert PPOParams().log_std_final is None            # every earlier run: no ceiling
    assert PPOParams().log_std_anneal_start == 0        # pilot 3's: from step 0


def test_the_ceiling_falls_linearly_then_holds():
    cb = LogStdCeilingCallback((-1.6, -1.6), (None, -3.0), 300_000)
    assert cb.ceiling(0) == [None, pytest.approx(-1.6)]
    assert cb.ceiling(150_000) == [None, pytest.approx(-2.3)]
    assert cb.ceiling(300_000) == [None, pytest.approx(-3.0)]
    assert cb.ceiling(1_000_000) == [None, pytest.approx(-3.0)]


def test_a_late_ceiling_is_absent_until_it_starts_falling():
    import torch

    cb = LogStdCeilingCallback((-1.6, -1.0), (None, -3.0), 300_000, begin=300_000)
    assert cb.ceiling(0) == [None, None]
    assert cb.ceiling(299_999) == [None, None]
    assert cb.ceiling(300_000) == [None, pytest.approx(-1.0)]
    assert cb.ceiling(450_000) == [None, pytest.approx(-2.0)]
    assert cb.ceiling(600_000) == [None, pytest.approx(-3.0)]
    assert cb.ceiling(1_000_000) == [None, pytest.approx(-3.0)]
    log_std = torch.nn.Parameter(torch.tensor([-1.6, -0.5]))   # noise grown above its start
    cb.apply(log_std, 100_000)                                 # before: untouched
    np.testing.assert_allclose(log_std.detach().numpy(), [-1.6, -0.5])
    cb.apply(log_std, 300_000)                                 # from then on: capped
    np.testing.assert_allclose(log_std.detach().numpy(), [-1.6, -1.0])
    with pytest.raises(ValueError):
        LogStdCeilingCallback((-1.0,), (-3.0,), 100, begin=-1)


def test_the_ceiling_only_lowers_and_leaves_uncapped_actions():
    import torch

    cb = LogStdCeilingCallback((-1.6, -1.6, -1.6), (None, -3.0, -3.0), 100)
    log_std = torch.nn.Parameter(torch.tensor([-0.5, -1.0, -4.0]))
    cb.apply(log_std, 50)                                # ceiling -2.3
    np.testing.assert_allclose(log_std.detach().numpy(), [-0.5, -2.3, -4.0], atol=1e-6)
    assert log_std.requires_grad                         # still PPO's to learn


def test_the_ceiling_rejects_bad_settings():
    with pytest.raises(ValueError):
        LogStdCeilingCallback((-1.6, -1.6), (-3.0,), 100)
    with pytest.raises(ValueError):
        LogStdCeilingCallback((-1.6,), (-3.0,), 0)


def test_ppo_trains_under_the_ceiling():
    """End to end on a cheap env: the ceiling's settings do not reach PPO's constructor, and
    the noise ends at or under the held ceiling."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv

    from polypanda.training.runner import build_model, noise_ceiling

    cfg = TrainConfig(seed=0, ppo=PPOParams(n_steps=64, batch_size=64, n_epochs=1,
                                            log_std_init=(-1.6,), log_std_final=(-3.0,),
                                            log_std_anneal_steps=128))
    model = build_model(cfg, DummyVecEnv([lambda: gym.make("Pendulum-v1")]), None)
    assert float(model.policy.log_std.detach()[0]) == pytest.approx(-1.6)
    model.learn(total_timesteps=256, callback=noise_ceiling(cfg))
    assert float(model.policy.log_std.detach()[0]) <= -3.0 + 1e-6
    assert noise_ceiling(TrainConfig()) is None
    with pytest.raises(ValueError):
        noise_ceiling(replace(cfg, ppo=replace(cfg.ppo, log_std_init=-1.6)))
    late = noise_ceiling(replace(cfg, ppo=replace(cfg.ppo, log_std_anneal_start=1000)))
    assert late.begin == 1000 and late.ceiling(999) == [None]


# --- the speed-matched release-and-retract (user, 2026-12-01) -----------------------------------
# the stand-in policy's episodes as the env ran them before fast_retract existed (main 437eed6):
# (fast_scripts, where, pocket) -> (success, steps, time_s, peak tray force)
RETRACT_GOLDEN = {
    (False, "pass_tray", 3): (True, 107, 5.35, 28.94),
    (False, "rework_tray", 1): (True, 107, 5.35, 27.027),
    (False, "fail_bin", None): (True, 52, 2.6, 0.0),
    (True, "pass_tray", 3): (True, 107, 5.35, 29.853),
    (True, "rework_tray", 1): (True, 107, 5.35, 24.922),
    (True, "fail_bin", None): (True, 52, 2.6, 0.0),
}


def _standin_episode(env, where, pocket, spy=None):
    ep = env.draw_episode(np.random.default_rng(21), where, pocket)
    obs, _ = env.reset(seed=5, options={"episode": ep})
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(standin_policy(obs))
        done = term or trunc
    return info["outcome"]


@pytest.mark.parametrize("fast", [False, True])
def test_the_retract_as_built_is_unchanged_with_fast_retract_off(fast):
    cfg = replace(CellPlaceConfig().for_evaluation(), fast_scripts=fast)
    assert not cfg.fast_retract                                  # off by default
    env = CellPlaceEnv(cfg)
    try:
        for where, pocket in (("pass_tray", 3), ("rework_tray", 1), ("fail_bin", None)):
            o = _standin_episode(env, where, pocket)
            got = (o["success"], o["steps"], o["time_s"], round(float(o["peak_force"]), 3))
            assert got == RETRACT_GOLDEN[(fast, where, pocket)], (where, got)
    finally:
        env.line.close()


def test_fast_retract_needs_the_speed_matched_scripts():
    with pytest.raises(ValueError, match="fast_retract"):
        CellPlaceEnv(replace(CellPlaceConfig(), fast_retract=True))


def test_the_fast_retract_rises_on_the_fair_scripts_own_profile():
    """The retract's rise runs inside the place's speed-matched scope and takes exactly the
    profile the scripted place's own rise to the carry height takes for the same move
    (control/tray_place.place_from_aim: ScriptedCell.vertical inside ctl.moving("place")),
    commanded step by step; it ends with the hand at the carry height, sooner than as built."""
    cfg = replace(CellPlaceConfig().for_evaluation(), fast_scripts=True, fast_retract=True)
    env = CellPlaceEnv(cfg)
    try:
        ctl = env.ctl
        rises, orig = [], ctl._vertical_fast

        def spy(xy, z0, z_to, quat, fr, track):
            heights = []
            solve = ctl._solve

            def record(target, q, q0):
                heights.append(float(target[2]))
                return solve(target, q, q0)
            ctl._solve = record
            try:
                orig(xy, z0, z_to, quat, fr, track)
            finally:
                ctl._solve = solve
            rises.append({"job": ctl._fast_job, "z0": z0, "z1": z_to, "fr": list(fr),
                          "heights": heights})
        ctl._vertical_fast = spy
        for where, pocket in (("pass_tray", 3), ("rework_tray", 1)):
            rises.clear()
            o = _standin_episode(env, where, pocket)
            assert o["success"] and o["hand_up"]
            # the aim's moves are the place's too; the retract's rise is the last, upward one
            r = rises[-1]
            assert r["job"] == "place" and r["z1"] == ctl.config.carry_height > r["z0"]
            with ctl.moving("place"):                          # the fair script's own rise
                script = ctl._fast_profile(hand=abs(r["z1"] - r["z0"]), z0=r["z0"], z1=r["z1"])
            assert script is not None and r["fr"] == script
            want = [r["z0"] + (r["z1"] - r["z0"]) * s for s in script]
            assert np.allclose(r["heights"], want, atol=1e-12)
            assert o["steps"] < RETRACT_GOLDEN[(True, where, pocket)][1]
            assert abs(env.data.site_xpos[env.arm.tcp_site][2] - ctl.config.carry_height) < 0.01
    finally:
        env.line.close()
