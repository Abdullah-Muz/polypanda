"""v4.2 unload round 3, the last (docs/v4_2_unload_r3.md; the user, 2026-12-10): variant A (the
learning rate decayed linearly to 0, 4M steps, round 2's env) and variant B (A plus the
training-only centring cost at the hand-off, as amended on 2026-12-10 after the place-gap replay:
along the pads on the cell's in-hand belief at the grip). Nothing is trained here."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.sensing import in_hand_from_grasp
from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv, ScriptedUnloadPolicy
from polypanda.training.config import TrainConfig
from polypanda.training.runner import linear_schedule

ROOT = Path(__file__).resolve().parents[1]
P2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r2p2.yaml")
B = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r3b.yaml")
PPO_R2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r2p2.yaml")
PPO_A = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r3a.yaml")
PPO_B = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r3b.yaml")
# B's second and final pilot (the user, 2026-12-11; docs section 11): the corrected weights and cap
B2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r3b2.yaml")
PPO_B2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_unload_ppo_r3b2.yaml")
# B's first version (ab4e7a4, withdrawn 2026-12-10): both axes the true offset, 1 per mm past 1 mm
B_V1 = replace(B, reward=replace(B.reward, centre_x=None, centre_free_x_mm=None,
                                 centre_x_belief=False))
NO_CENTRE = dict(centre=0.0, centre_x=None, centre_free_x_mm=None, centre_x_belief=False)


# --- variant A ------------------------------------------------------------------------------------
def test_variant_a_is_round_2s_seeds_with_the_decay_and_the_length():
    assert PPO_A.env_config == "configs/cell_unload_r2p2.yaml"        # round 2's env, unchanged
    assert PPO_A.total_timesteps == 4_000_000
    assert PPO_A.ppo.learning_rate == pytest.approx(1e-4)
    assert PPO_A.ppo.learning_rate_final == 0.0 and PPO_A.ppo.learning_rate_final is not None
    assert PPO_A.n_envs == 4 and PPO_A.torch_threads == 1
    assert replace(PPO_A, total_timesteps=PPO_R2.total_timesteps,
                   ppo=replace(PPO_A.ppo, learning_rate_final=None)) == PPO_R2


def test_the_rate_falls_linearly_to_zero():
    """runner.build_model wraps the rate in linear_schedule whenever learning_rate_final is not
    None (0.0 included); SB3 calls it with the progress remaining, 1 at the start, 0 at the end."""
    lr, end = PPO_A.ppo.learning_rate, PPO_A.ppo.learning_rate_final
    assert linear_schedule(lr, end, 1.0) == pytest.approx(1e-4)
    assert linear_schedule(lr, end, 0.5) == pytest.approx(5e-5)
    assert linear_schedule(lr, end, 0.0) == 0.0
    # the whole run's rate x steps: 4M x 1e-4 / 2 = round 2's 2M x 1e-4 (docs section 2)
    assert PPO_A.total_timesteps * lr / 2 == pytest.approx(PPO_R2.total_timesteps * lr)


def test_round_2s_and_as_env_have_no_centring_cost():
    for r in (P2.reward, P2.for_evaluation().reward, CellUnloadConfig().reward):
        assert (r.centre, r.centre_x, r.centre_free_x_mm, r.centre_x_belief) == (0.0, None, None,
                                                                                 False)


# --- variant B ------------------------------------------------------------------------------------
def test_variant_b_is_a_with_its_env():
    assert PPO_B.env_config == "configs/cell_unload_r3b.yaml"
    assert replace(PPO_B, env_config=PPO_A.env_config) == PPO_A


def test_variant_bs_env_is_round_2s_plus_the_amended_centring_cost():
    r = B.reward
    assert (r.centre, r.centre_free_mm, r.centre_cap) == (1.0, 1.0, 8.0)          # z, the cap
    assert (r.centre_x, r.centre_free_x_mm, r.centre_x_belief) == (4.0, 0.5, True)  # x (amended)
    assert r.centre_cap < r.success                 # a hand-off never costs more than success pays
    assert replace(B, reward=replace(r, **NO_CENTRE)) == P2


def test_variant_b_is_training_only():
    """As evaluated (validation during training, the probes, unload_dev_v1, the one-shot sets,
    the cell's PolicyUnload) variant B's env is round 2's exactly."""
    assert B.for_evaluation() == P2.for_evaluation()
    assert B_V1.for_evaluation() == P2.for_evaluation()
    assert B.for_evaluation().reward.centre == 0.0 and B.for_evaluation().reward.centre_x is None
    assert B.reward.centre == 1.0 and B.reward.centre_x == 4.0      # the training env keeps it


def _stub(cfg, held: bool, mm, belief_mm=None, **reward) -> SimpleNamespace:
    cfg = replace(cfg, reward=replace(cfg.reward, **reward)) if reward else cfg
    return SimpleNamespace(config=cfg, part=object(),
                           line=SimpleNamespace(attached=lambda part: held),
                           in_hand=lambda: np.asarray(mm, dtype=float) / 1000.0,
                           grip_belief=(None if belief_mm is None
                                        else np.asarray(belief_mm, dtype=float) / 1000.0))


@pytest.mark.parametrize("mm, cost", [
    ((0.5, 9.0, -0.9), 0.0),            # inside the 1 mm band on x and z; y (across) not costed
    ((-1.29, 0.0, 4.27), 0.29 + 3.27),  # round 2 seed 0's medians
    ((-0.10, 0.0, -1.37), 0.37),        # the script's medians
    ((0.0, 0.0, 7.78), 6.78),           # round 2 seed 1's median along the fingers
    ((3.0, 0.0, 18.1), 8.0),            # capped
])
def test_the_first_versions_shape(mm, cost):
    """B's first version (withdrawn): still what the fields give with centre_x None."""
    assert CellUnloadEnv.centre_cost(_stub(B_V1, True, mm)) == pytest.approx(cost)


@pytest.mark.parametrize("true_mm, belief_mm, cost", [
    ((0.72, 0.0, -1.27), (0.02, 0.0, -1.27), 0.27),   # the script: belief x ~0, true x the camera's
    ((5.0, 0.0, 0.0), (0.3, 0.0, 0.0), 0.0),          # x is the belief's, not the true offset's
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2.0),          # 4 per mm past 0.5 mm along the pads
    ((0.0, 0.0, 0.0), (-2.0, 0.0, 0.0), 6.0),
    ((0.0, 0.0, 4.27), (-1.5, 0.0, 4.27), 4.0 + 3.27),  # z: the true offset, 1 per mm past 1 mm
    ((0.0, 0.0, 0.0), (3.0, 0.0, 0.0), 8.0),          # capped
    ((1.0, 0.0, 0.0), None, 2.0),                     # no grip noted: the true x
])
def test_the_amended_shape(true_mm, belief_mm, cost):
    assert CellUnloadEnv.centre_cost(_stub(B, True, true_mm, belief_mm)) == pytest.approx(cost)


def test_the_centring_cost_is_zero_when_not_held_and_scales_with_its_weights():
    assert CellUnloadEnv.centre_cost(_stub(B_V1, False, (0.0, 0.0, 10.0))) == 0.0
    assert CellUnloadEnv.centre_cost(_stub(B, False, (0.0, 0.0, 10.0), (5.0, 0.0, 0.0))) == 0.0
    assert CellUnloadEnv.centre_cost(_stub(B_V1, True, (0.0, 0.0, 3.0), centre=0.5)) == \
        pytest.approx(1.0)
    assert CellUnloadEnv.centre_cost(_stub(B, True, (0.0, 0.0, 0.0), (1.5, 0.0, 0.0),
                                           centre_x=2.0)) == pytest.approx(2.0)


# --- variant B, pilot 2 (2026-12-11): the corrected cost -----------------------------------------
def test_variant_b2_is_b_with_its_env():
    assert PPO_B2.env_config == "configs/cell_unload_r3b2.yaml"
    assert replace(PPO_B2, env_config=PPO_B.env_config) == PPO_B      # 4M, the decay, seed 0
    assert PPO_B.env_config == "configs/cell_unload_r3b.yaml"          # pilot 1's, as it ran


def test_variant_b2s_env_is_bs_with_three_values_changed():
    r = B2.reward
    assert (r.centre, r.centre_free_mm, r.centre_cap) == (1.5, 1.0, 9.0)
    assert (r.centre_x, r.centre_free_x_mm, r.centre_x_belief) == (1.5, 0.5, True)
    assert r.centre_cap < r.success
    assert replace(B2, reward=replace(r, centre=1.0, centre_cap=8.0, centre_x=4.0)) == B
    assert replace(B2, reward=replace(r, centre_cap=8.0, **NO_CENTRE)) == P2


def test_variant_b2_is_training_only():
    """for_evaluation clears the weights and the belief switch but not centre_cap, so B2's
    evaluated config keeps cap 9 where round 2's has the default 8. The cap is read only inside
    centre_cost, which runs only when centre or centre_x is set; as evaluated both are cleared.
    So that one field is inert, and everything else equals round 2's evaluated env."""
    ev = B2.for_evaluation()
    assert ev.reward.centre == 0.0 and ev.reward.centre_x is None and not ev.reward.centre_x_belief
    assert ev.reward.centre_cap == 9.0
    assert replace(ev, reward=replace(ev.reward, centre_cap=8.0)) == P2.for_evaluation()
    assert B.for_evaluation() == P2.for_evaluation()


@pytest.mark.parametrize("seed, tester", [(31, "TA"), (32, "TB")])
def test_b2_as_evaluated_runs_round_2s_evaluated_env(seed, tester):
    """Behaviourally: the same scripted episode in B2's evaluated env and round 2's gives the same
    observations, rewards, reward terms and outcome, with no centre term."""
    o0, r0, t0, out0, _ = _episode(P2.for_evaluation(), seed, tester)
    o1, r1, t1, out1, _ = _episode(B2.for_evaluation(), seed, tester)
    np.testing.assert_array_equal(o1, o0)
    assert r1 == r0 and t1 == t0 and out1 == out0
    assert not any("centre" in t for t in t1)


@pytest.mark.parametrize("true_mm, belief_mm, cost", [
    ((3.46, 0.0, -3.14), (-3.25, 0.0, -3.14), 1.5 * 2.75 + 1.5 * 2.14),   # pilot 1, probe B medians
    ((1.21, 0.0, 3.58), (0.69, 0.0, 3.58), 1.5 * 0.19 + 1.5 * 2.58),      # pilot 1, probe A medians
    ((0.0, 0.0, 3.6), (3.3, 0.0, 3.6), 1.5 * 2.8 + 1.5 * 2.6),            # the coordinator's 8.1
    ((0.72, 0.0, -1.27), (0.02, 0.0, -1.27), 1.5 * 0.27),                 # the script
    ((0.0, 0.0, 8.0), (5.0, 0.0, 8.0), 9.0),                              # capped
])
def test_the_pilot_2_shape(true_mm, belief_mm, cost):
    assert CellUnloadEnv.centre_cost(_stub(B2, True, true_mm, belief_mm)) == pytest.approx(cost)


@pytest.mark.parametrize("x_b, z", [(3.25, 3.14), (0.69, 3.58), (3.3, 3.6)])
def test_pilot_2_keeps_a_gradient_on_both_axes_at_pilot_1s_medians(x_b, z):
    """Pilot 1's failure: at probe B's medians its cost sat on the cap, flat in x and z. Under B2
    both axes still pay 1.5 per mm there; under B neither did at probe B's (the cap)."""
    def c(cfg, xb, zz):
        return CellUnloadEnv.centre_cost(_stub(cfg, True, (0.0, 0.0, zz), (xb, 0.0, zz)))
    here = c(B2, x_b, z)
    assert here < B2.reward.centre_cap
    assert c(B2, x_b - 0.1, z) == pytest.approx(here - 0.15)
    assert c(B2, x_b, z - 0.1) == pytest.approx(here - 0.15)
    if x_b > 3:      # probe B's medians under pilot 1's cost: capped, no gradient either way
        assert c(B, x_b, z) == c(B, x_b - 0.1, z) == c(B, x_b, z - 0.1) == B.reward.centre_cap


def _episode(cfg: CellUnloadConfig, seed: int, tester: str):
    env = CellUnloadEnv(cfg)
    try:
        obs, _ = env.reset(seed=seed, options={"tester": tester})
        act = ScriptedUnloadPolicy(cfg)
        act.reset()
        obs_seen, rewards, terms = [obs], [], []
        while True:
            obs, r, term, trunc, info = env.step(act(obs))
            obs_seen.append(obs)
            rewards.append(r)
            terms.append(info["reward_terms"])
            if term or trunc:
                break
        cost = env.centre_cost() if info["outcome"]["held"] else 0.0
        return np.asarray(obs_seen), rewards, terms, info["outcome"], cost
    finally:
        env.close()


@pytest.mark.parametrize("which", ["first", "amended", "pilot2"])
@pytest.mark.parametrize("seed, tester", [(31, "TA"), (32, "TB")])
def test_the_cost_comes_once_at_the_hand_off_and_changes_nothing_else(seed, tester, which):
    """The same scripted episode in round 2's evaluated env and with the centring cost switched
    on: the same observations, outcome and rewards at every step but the hand-off's, which
    differs by exactly the cost; round 2's env has no "centre" term at all."""
    e0 = P2.for_evaluation()
    e1 = replace(e0, reward={"first": B_V1, "amended": B, "pilot2": B2}[which].reward)
    o0, r0, t0, out0, _ = _episode(e0, seed, tester)
    o1, r1, t1, out1, cost = _episode(e1, seed, tester)
    assert out0["success"] and out1 == out0
    np.testing.assert_array_equal(o1, o0)
    assert not any("centre" in t for t in t0)
    assert [("centre" in t) for t in t1] == [False] * (len(t1) - 1) + [True]
    assert r1[:-1] == r0[:-1]
    assert t1[-1]["centre"] == pytest.approx(-cost)
    assert r1[-1] == pytest.approx(r0[-1] - cost)
    assert 0.0 <= cost < 2.0                 # the script hands over near the centre


def test_the_grip_notes_the_cells_belief():
    """The outcome carries the cell's in-hand belief from the grip (in_hand_from_grasp with the
    estimate the grip aimed by); the script aims at that estimate, so its belief along the pads
    is near 0 while the true offset keeps the camera's error."""
    env = CellUnloadEnv(P2.for_evaluation())
    try:
        env.reset(seed=33, options={"tester": "TC"})
        assert env.grip_belief is None
        seen = {}
        attach = env.line.attach

        def spy(part):
            ok = attach(part)
            if ok:
                seen["b"] = in_hand_from_grasp(env.ctl, env.seen[0], env.seen[1]).offset.copy()
            return ok
        env.line.attach = spy
        act = ScriptedUnloadPolicy(env.config)
        act.reset()
        obs = env.observation()
        while True:
            obs, _, term, trunc, info = env.step(act(obs))
            if term or trunc:
                break
        out = info["outcome"]
        assert out["success"]
        np.testing.assert_allclose(env.grip_belief, seen["b"])
        assert out["grip_belief_mm"] == [round(float(v) * 1000, 4) for v in seen["b"]]
        assert abs(out["grip_belief_mm"][0]) < 0.2 and out["grip_belief_mm"][1] == 0.0
    finally:
        env.close()


def test_a_held_curriculum_start_notes_its_grip_too():
    env = CellUnloadEnv(P2)
    try:
        env.reset(seed=34, options={"tester": "TA", "start_height": -0.01})
        assert env.held and env.grip_belief is not None
        assert env.outcome()["grip_belief_mm"] is not None
    finally:
        env.close()
