"""v4.2 the place skill's development round 2 (docs/v4_2_place_r2.md): round 1's recipe with
half the FAIL-bin training episodes from flipped hand-offs (PlaceVariationConfig.bin_flip_share,
user 2026-12-03), training only."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, flipped_handoff
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env():
    e = CellPlaceEnv(CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_r2.yaml"))
    yield e
    e.line.close()


def with_share(env, share):
    env.config = replace(env.config, variation=replace(env.config.variation,
                                                       bin_flip_share=share))
    return env


def test_round_2_is_round_1_with_the_flip_share_only():
    r1 = CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_r1.yaml")
    r2 = CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_r2.yaml")
    assert r1.variation.bin_flip_share is None and r2.variation.bin_flip_share == 0.5
    assert replace(r2, variation=replace(r2.variation, bin_flip_share=None)) == r1
    # training only: the task as evaluated (validation, probes) is round 1's exactly
    assert r2.for_evaluation() == r1.for_evaluation()
    assert r2.for_evaluation().variation.bin_flip_share is None
    for name in ("", "_pilot"):
        t1 = TrainConfig.from_yaml(ROOT / "configs" / f"cell_place_ppo_r1{name}.yaml")
        t2 = TrainConfig.from_yaml(ROOT / "configs" / f"cell_place_ppo_r2{name}.yaml")
        assert t2.env_config == "configs/cell_place_r2.yaml"
        assert replace(t2, env_config=t1.env_config) == t1        # the run itself unchanged
    t2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_place_ppo_r2.yaml")
    assert t2.total_timesteps == 1_000_000 and t2.ppo.log_std_anneal_start == 300_000


def test_the_pool_has_its_flipped_hand_offs(env):
    flips = [flipped_handoff(h) for h in env.pool]
    assert len(flips) == 600 and sum(flips) == 103             # round 1's diagnosis
    assert flipped_handoff({"belief_rib": np.pi}) and not flipped_handoff({"belief_rib": 0.0})
    assert not flipped_handoff({"belief_rib": np.pi / 2})       # a quarter turn is not


def test_without_a_share_the_draw_is_as_before(env):
    """Round 1's own draws, recorded before this change (probes/pr1_bin_handoffs.py): the same
    reset seeds still give the same hand-offs."""
    with_share(env, None)
    diag = json.loads((ROOT / "results/v4/v42_place_r1/seed2_bin_handoffs_diag.json").read_text())
    assert len(diag) == 48
    for d in diag:
        options = {"where": "fail_bin"} if d["probe"].endswith("bin24_det") else None
        _, info = env.reset(seed=d["seed"], options=options)
        assert info["where"] == "fail_bin"
        assert info["episode"]["handoff"]["i"] == d["pool"]


def test_the_share_sets_the_bins_flipped_hand_offs_and_leaves_the_trays(env):
    rng = np.random.default_rng(0)
    with_share(env, 1.0)
    assert all(flipped_handoff(env.draw_episode(rng, "fail_bin")["handoff"]) for _ in range(30))
    trays = [flipped_handoff(env.draw_episode(rng, "pass_tray")["handoff"]) for _ in range(300)]
    assert 0.08 < np.mean(trays) < 0.28                        # the pool's 17 %, unchanged
    with_share(env, 0.0)
    assert not any(flipped_handoff(env.draw_episode(rng, "fail_bin")["handoff"])
                   for _ in range(30))
    with_share(env, 0.5)
    bins = [flipped_handoff(env.draw_episode(rng, "fail_bin")["handoff"]) for _ in range(400)]
    assert 0.42 < np.mean(bins) < 0.58


def test_a_probe_can_ask_for_flipped_or_other_hand_offs(env):
    with_share(env, None)
    rng = np.random.default_rng(1)
    for where in ("fail_bin", "rework_tray"):
        assert all(flipped_handoff(env.draw_episode(rng, where, flipped=True)["handoff"])
                   for _ in range(10))
        assert not any(flipped_handoff(env.draw_episode(rng, where, flipped=False)["handoff"])
                       for _ in range(10))
    _, info = env.reset(seed=5, options={"where": "fail_bin", "flipped": True})
    assert flipped_handoff(info["episode"]["handoff"]) and info["where"] == "fail_bin"
