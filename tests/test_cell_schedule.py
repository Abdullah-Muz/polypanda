"""v4.3 feasibility (non-binding): the scheduler's Gymnasium environment over the cell model."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from polypanda.environments.cell_schedule import (
    N_ACTIONS,
    CellScheduleEnv,
    PolicyScheduler,
    mask,
    observe,
    to_action,
)
from polypanda.scheduling.cell import Cell, Scenario, Shift, play
from polypanda.scheduling.rules import Rule
from polypanda.scheduling.timing import Timing

TIMING = "results/v4/v43_headroom/timing_learned.json"
V43 = Scenario(name="t", n_modules=12, test_s=(60.0, 240.0), p_false_fail=0.10, retest=True,
               buffer=2)
V41 = Scenario(name="t41", n_modules=12)


@pytest.fixture(scope="module")
def tm():
    return Timing.read(TIMING)


def test_gymnasium_api(tm):
    check_env(CellScheduleEnv([V43, V41], tm), skip_render_check=True)


@pytest.mark.parametrize("rule", [("svf", "imm"), ("srt", "imm"), ("svf", "bat"), ("cyc", "imm")])
@pytest.mark.parametrize("sc", [V43, V41])
def test_env_is_the_cell_model(tm, sc, rule):
    """Driven by a rule's choices, the env plays exactly the model's shift under that rule, and
    its return is minus the makespan (plus the skip penalty)."""
    for seed in (900001, 900002, 900003):
        ref = play(Shift(sc, tm, seed), Rule(*rule)).kpis()
        env = CellScheduleEnv(sc, tm)
        env.reset(options={"shift_seed": seed, "scenario": 0})
        r, mirror, done = 0.0, Rule(*rule), False
        while not done:
            a = to_action(env.cell, mirror(env.cell))
            assert env.action_masks()[a]
            _, rew, done, _, info = env.step(a)
            r += rew
        assert info["kpis"] == ref
        assert info["invalid"] == 0
        expect = -(ref["makespan_s"] - 0.65 + 1000.0 * ref["skipped_retests"]) / 100.0
        assert r == pytest.approx(expect, abs=6e-5)      # (kpis round the makespan to 0.01 s)


def test_observation_holds_no_hidden_draw(tm):
    """Changing every draw the cell has not revealed (test times, outcomes, badness, the robot's
    times, the families still on the conveyor behind the pick point) leaves the observation
    unchanged, at the start and part way through a shift."""
    sh = Shift(V43, tm, 900010)
    c = Cell(sh)
    rule = Rule("svf", "imm")
    for steps in (0, 6):
        for _ in range(steps):
            c.act(rule(c))
        before = observe(c)
        sh.dur = [[[x * 1.7 for x in row] for row in mod] for mod in sh.dur]
        sh.bad = [not b for b in sh.bad]
        sh.uff = [[1.0 - u for u in mod] for mod in sh.uff]
        sh.vis = [not v for v in sh.vis]
        for pool in (sh.open_, sh.close, sh.load):
            for k in range(3):
                pool[k] = list(reversed(pool[k]))
        for m in range(c.conv + 1, sh.sc.n_modules):
            sh.fam[m] = (sh.fam[m] + 1) % len(sh.nominal)
        np.testing.assert_array_equal(observe(c), before)


def test_mask_and_invalid_actions(tm):
    env = CellScheduleEnv(V43, tm)
    env.reset(options={"shift_seed": 900020, "scenario": 0})
    assert env.action_masks().shape == (N_ACTIONS,)
    done, steps, chose_invalid = False, 0, 0
    while not done:
        m = env.action_masks()
        assert m.any()
        bad = [a for a in range(N_ACTIONS) if not m[a]]
        a = bad[0] if bad else 0
        chose_invalid += bool(bad)
        _, rew, done, _, info = env.step(a)
        steps += 1
    assert steps < 200
    assert info["invalid"] == chose_invalid


def test_policy_scheduler_plays_like_the_env(tm):
    """The same policy through `play` and through the env gives the same shift."""
    def first_valid(obs, m):
        return int(np.flatnonzero(m)[-1])

    sh = Shift(V43, tm, 900030)
    ref = play(sh, PolicyScheduler(first_valid)).kpis()
    env = CellScheduleEnv(V43, tm)
    obs, _ = env.reset(options={"shift_seed": 900030, "scenario": 0})
    done = False
    while not done:
        obs, _, done, _, info = env.step(first_valid(obs, mask(env.cell)))
    assert info["kpis"] == ref


def test_seeded_resets_repeat(tm):
    a, b = CellScheduleEnv([V43, V41], tm), CellScheduleEnv([V43, V41], tm)
    oa, ia = a.reset(seed=7)
    ob, ib = b.reset(seed=7)
    np.testing.assert_array_equal(oa, ob)
    assert ia["shift_seed"] == ib["shift_seed"] and 1_000_000 <= ia["shift_seed"] < 2_000_000
