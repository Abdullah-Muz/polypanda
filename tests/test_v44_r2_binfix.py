"""Place v2 round 2's one change under docs/v4_4_amendment_1.md: the bin's waiting cost
(PlaceRewardConfig.bin_wait; training only) instead of e2: off by default and then round 1's reward
exactly, evaluation unchanged, the trays untouched; and the sheet check that permits it. A few
episodes of a stand-in policy on throwaway reset seeds; nothing is trained."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.config import placeholders
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy
from polypanda.training import place_v2_later as pl
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / "configs/cell_place_v2.yaml"
R2 = ROOT / "configs/cell_place_v2_r2.yaml"


@pytest.fixture(scope="module")
def env():
    e = CellPlaceEnv(CellPlaceConfig.from_yaml(R1))
    yield e
    e.line.close()


def set_wait(env, mode):
    env.config = replace(env.config, reward=replace(env.config.reward, bin_wait=mode))


def play(env, mode, where, act, n=12, seed=553600):
    """n steps of `act`: per step the observation, the reward, its terms, over the bin or not,
    a release allowed or not (both after the step)."""
    set_wait(env, mode)
    obs, _ = env.reset(seed=seed, options={"where": where})
    out = []
    for _ in range(n):
        obs, r, term, trunc, info = env.step(act(obs))
        out.append((obs, r, dict(info["reward_terms"]), env.seat()["seated"],
                    env.release_allowed(), term))
        if term or trunc:
            break
    return out


def away(obs):
    a = np.zeros(5)
    a[1], a[4] = 1.0, -1.0
    return a


def down(obs):
    a = standin_policy(obs)
    a[4] = -1.0                      # held throughout
    return a


def test_off_by_default_and_in_every_earlier_config():
    assert CellPlaceConfig().reward.bin_wait == "over"
    for rel in ("cell_place_v1", "cell_place_r1", "cell_place_r2", "cell_place_v2"):
        assert CellPlaceConfig.from_yaml(ROOT / f"configs/{rel}.yaml").reward.bin_wait == "over"


def test_evaluation_is_unchanged():
    r1, r2 = CellPlaceConfig.from_yaml(R1), CellPlaceConfig.from_yaml(R2)
    assert r2.reward.bin_wait == "held"
    assert replace(r2, reward=replace(r2.reward, bin_wait="over")) == r1     # one change
    assert r2.for_evaluation() == r1.for_evaluation()
    assert r1.for_evaluation().reward == r1.reward


def test_over_is_the_inherited_reward_term_for_term(env, monkeypatch):
    """Off, the place's judge never reaches the change: the terms are InsertionEnv.judge's."""
    from polypanda.environments.insertion import InsertionEnv
    set_wait(env, "over")
    for where in ("fail_bin", "pass_tray"):
        env.reset(seed=553601, options={"where": where})
        prev, ever = dict(env._prev), env.ever_seated
        got = env.judge(np.zeros(5), False)[0]
        env._prev, env.ever_seated = prev, ever
        assert got == InsertionEnv.judge(env, np.zeros(5), False)[0]
        assert ("seated_wait" in got) == (where == "fail_bin")


@pytest.mark.parametrize("mode", ["held", "release_ready"])
def test_trays_are_untouched_and_the_physics_is_the_same(env, mode):
    for where, act in (("pass_tray", down), ("fail_bin", down)):
        a, b = play(env, "over", where, act), play(env, mode, where, act)
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x[0], y[0])
            if where == "pass_tray":
                assert x[1:3] == y[1:3]
            else:
                assert ({k: v for k, v in x[2].items() if k != "seated_wait"}
                        == {k: v for k, v in y[2].items() if k != "seated_wait"})


def test_held_pays_the_same_over_the_bin_and_also_away_from_it(env):
    wait = -env.config.reward.seated_wait
    a, b = play(env, "over", "fail_bin", down), play(env, "held", "fail_bin", down)
    assert all(x[3] for x in a) and [x[1] for x in a] == [x[1] for x in b]
    a, b = play(env, "over", "fail_bin", away, 40), play(env, "held", "fail_bin", away, 40)
    out = [i for i, x in enumerate(a) if not x[3]]
    assert out and "seated_wait" not in a[out[-1]][2]         # leaving the bin stopped the cost
    assert all(x[2]["seated_wait"] == wait for x in b)        # and no longer does


def test_release_ready_pays_only_where_the_interlock_lets_go(env):
    b = play(env, "release_ready", "fail_bin", down, 40)
    assert {x[4] for x in b} == {True, False}
    assert all(("seated_wait" in x[2]) == x[4] for x in b)


def test_nothing_is_paid_after_the_release(env):
    for mode in ("held", "release_ready"):
        b = play(env, mode, "fail_bin", standin_policy, 60)
        assert b[-1][5] and "success" in b[-1][2] and "seated_wait" not in b[-1][2]


def test_a_bad_value_is_refused():
    c = CellPlaceConfig()
    with pytest.raises(ValueError, match="bin_wait"):
        CellPlaceEnv(replace(c, reward=replace(c.reward, bin_wait="never")))


# --- the sheet -----------------------------------------------------------------------------------
def sheet():
    d = yaml.safe_load((ROOT / pl.files(2)["sheet"]).read_text())
    d["change"].update(why="a test's", amendment="docs/a_test.md")
    d["approval"] = "approved by the user on 2027-01-01 (a test), bin_wait 'held'"
    return d


def test_the_committed_sheet_passes_and_a_blank_one_is_refused():
    d = yaml.safe_load((ROOT / pl.files(2)["sheet"]).read_text())
    assert not placeholders(d) and pl.sheet_problems(d, 2) == []
    assert (ROOT / d["change"]["amendment"]).exists()
    d["approval"] = "[[THE USER]]"
    assert "placeholders" in pl.sheet_problems(d, 2)[0]


def test_the_check_permits_only_the_amended_change():
    assert pl.sheet_problems(sheet(), 2) == []
    for edit, why in ((lambda d: d["change"].update(bin_wait="release_ready"), "change.bin_wait"),
                      (lambda d: d["change"].update(release_over_pocket_mm=3.0), "one change"),
                      (lambda d: d["change"].update(amendment=None), "change.amendment"),
                      (lambda d: d["change"].update(why=""), "change.why"),
                      (lambda d: d.update(approval="yes, 'held'"), "approval"),
                      (lambda d: d.update(approval="2027-01-01, option 2"), "approval")):
        d = sheet()
        edit(d)
        assert any(why in b for b in pl.sheet_problems(d, 2)), why


def test_the_configs_are_round_1s_but_the_one_change():
    d = sheet()
    env, base = CellPlaceConfig.from_yaml(R2), CellPlaceConfig.from_yaml(R1)
    assert pl.env_problems(env, base, d, 2) == [] and pl.diff(env, base) == ["reward.bin_wait"]
    assert pl.env_problems(base, base, d, 2)
    for k in ("env", "ppo", "pilot"):
        assert d["base"][f"{k}_sha256"] == pl.sha256_of(ROOT / pl.files(1)[k])
    for k in ("ppo", "pilot"):
        a, b = (TrainConfig.from_yaml(ROOT / pl.files(n)[k]) for n in (2, 1))
        assert pl.ppo_problems(a, b, d, 2, k) == []


def test_the_e2_sheet_still_passes_as_before():
    d = yaml.safe_load((ROOT / pl.files(2)["sheet_template"]).read_text())
    d["change"]["why"] = "a test's"
    for k in ("env", "ppo", "pilot"):
        d["base"][f"{k}_sha256"] = "0" * 64
    assert pl.sheet_problems(d, 2) == []
    env = pl.env_expected_r2(CellPlaceConfig.from_yaml(R1), d["change"])
    assert env.release_over_pocket == 0.003 and env.reward.bin_wait == "over"
