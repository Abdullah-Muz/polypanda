"""v4.3 phase 1: the scheduler's environment over the cell model (environments/cell_scheduler.py),
its disturbances (scheduling/disturb.py), the cells' Timing files (scheduling/cell_timings.py)
and the training config through scripts/train.py.

The Timings here are PLACEHOLDER fixtures (tests/data/placeholder_timing_*.json: copies of the
headroom check's v4.1 fits, labelled): the v4.2 cell lock's files do not exist yet."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env

from polypanda.environments.cell_scheduler import (
    OBS_SCHEMA,
    OBS_SCHEMA_RAW,
    CellSchedulerConfig,
    CellSchedulerEnv,
    CellSchedulerRawEnv,
    ModelPolicyScheduler,
    scenario,
)
from polypanda.environments.tasks import TASKS
from polypanda.evaluation import v42_cell as vc
from polypanda.scheduling.cell import CONV, Cell, Shift, play
from polypanda.scheduling.cell_timings import (
    CellLockMissing,
    cell_lock_files,
    is_placeholder,
    load_timings,
    read_timing,
)
from polypanda.scheduling.disturb import (
    Block,
    DisturbedCell,
    draw_block,
    episode_disturbance,
    perturb,
    scales,
)
from polypanda.scheduling.observation import (
    N_ACTIONS,
    PER_TESTER,
    VISIT_SCALE,
    obs_size,
    observe_state,
    source_of,
    state_of,
)
from polypanda.scheduling.rules import Rule, visit_time
from polypanda.scheduling.timing import TESTERS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
PLACEHOLDERS = (str(DATA / "placeholder_timing_a.json"), str(DATA / "placeholder_timing_b.json"))
CFG = CellSchedulerConfig(timing_files=PLACEHOLDERS, allow_placeholder=True)
SEEDS = (1_500_001, 1_500_002, 1_500_003)          # (the training stream)


@pytest.fixture(scope="module")
def env():
    return CellSchedulerEnv(CFG)


def to_action(c: Cell, a: tuple) -> int:
    """The env's action for a rule's visit (k, source)."""
    k, src = a
    return 2 * k + 1 if (src == CONV and c.eligible(k)) else 2 * k


# --- the env ---------------------------------------------------------------------------------
def test_gymnasium_api_and_the_registry(env):
    check_env(CellSchedulerEnv(CFG), skip_render_check=True)
    assert TASKS["cell_scheduler"].obs_schema == OBS_SCHEMA
    assert TASKS["cell_scheduler_raw"].obs_schema == OBS_SCHEMA_RAW
    assert env.observation_space.shape == (obs_size(True),)
    assert env.action_space.n == N_ACTIONS == 6


@pytest.mark.parametrize("rule", [("svf", "imm"), ("srt", "imm"), ("svf", "bat"), ("cyc", "imm")])
@pytest.mark.parametrize("name", ["s45", "v43"])
def test_a_given_shift_is_the_cell_models_with_the_real_timing(env, name, rule):
    """Evaluation (a set's shift: options): the cell's timing unchanged, no block. Driven by a
    rule's choices the env plays exactly the model's shift under that rule; the return is minus
    the makespan (and the skip penalty)."""
    for cell in (0, 1):
        tm = env.timings[cell][1]
        for seed in (2_100_001, 2_100_002):            # (dev-set seeds: allowed)
            sc = scenario(name, 30)
            ref = play(Shift(sc, tm, seed), Rule(*rule)).kpis()
            env.reset(options={"shift_seed": seed, "scenario": name, "n_modules": 30,
                               "cell": cell})
            assert env.cell.tm is tm and not env.episode["factors"]
            r, mirror, done = 0.0, Rule(*rule), False
            while not done:
                a = to_action(env.cell, mirror(env.cell))
                assert env.action_masks()[a]
                _, rew, done, _, info = env.step(a)
                r += rew
            assert info["kpis"] == ref and info["invalid"] == 0
            expect = -(ref["makespan_s"] - 0.65 + 1000.0 * ref["skipped_retests"]) / 100.0
            assert r == pytest.approx(expect, abs=6e-5)


def test_the_expected_visit_times_are_svfs_numbers(env):
    """With the cell's real timing, the observation's six expected visit times are exactly
    what svf ranks by (rules.visit_time), at every decision of a shift."""
    for name in ("s45", "v43"):
        obs, _ = env.reset(options={"shift_seed": 2_100_010, "scenario": name, "n_modules": 30})
        rule, done = Rule("svf", "imm"), False
        while not done:
            c = env.cell
            s = state_of(c)
            for k in range(3):
                for pref in (0, 1):
                    got = obs[-6 + 2 * k + pref]
                    if c.has_work(k):
                        want = min(visit_time(c, k, source_of(s, k, pref)) / VISIT_SCALE, 6.0)
                        assert got == pytest.approx(want, rel=1e-6)
                    else:
                        assert got == 6.0
            obs, _, done, _, _ = env.step(to_action(c, rule(c)))


def test_the_observation_holds_no_hidden_draw_and_uses_the_believed_timing(env):
    """Changing every draw the cell has not revealed leaves the observation unchanged, at the
    start and part way through; a training shift's perturbed times never show (the expected
    visit times come from the cell's fit)."""
    env.reset(options={"shift_seed": 2_100_020, "scenario": "v43", "n_modules": 30})
    c, sh = env.cell, env.cell.sh
    rule = Rule("svf", "imm")
    for steps in (0, 6):
        for _ in range(steps):
            c.act(rule(c))
        before = env._observe()
        sh.dur = [[[x * 1.7 for x in row] for row in mod] for mod in sh.dur]
        sh.bad = [not b for b in sh.bad]
        sh.uff = [[1.0 - u for u in mod] for mod in sh.uff]
        sh.vis = [not v for v in sh.vis]
        for pool in (sh.open_, sh.close, sh.load):
            for k in range(3):
                pool[k] = list(reversed(pool[k]))
        for m in range(c.conv + 1, sh.sc.n_modules):
            sh.fam[m] = (sh.fam[m] + 1) % len(sh.nominal)
        np.testing.assert_array_equal(env._observe(), before)
    # the same shift, perturbed or not: the same first observation
    tm = env.timings[0][1]
    s0 = state_of(Cell(Shift(scenario("s45", 30), tm, 1_500_100)))
    s1 = state_of(Cell(Shift(scenario("s45", 30), perturb(tm, scales(np.random.default_rng(1))),
                             1_500_100)))
    np.testing.assert_array_equal(observe_state(s0, tm), observe_state(s1, tm))


def test_invalid_actions_fall_back_to_a_valid_tester_at_a_cost(env):
    """Decision 6 (plain PPO): an invalid choice is served as the first valid tester with the
    same load preference, costs the penalty, and is counted."""
    env.reset(options={"shift_seed": 2_100_030, "scenario": "v43", "n_modules": 20})
    done, chose_invalid = False, 0
    while not done:
        m = env.action_masks()
        assert m.any()
        bad = [a for a in range(N_ACTIONS) if not m[a]]
        if bad:
            twin = CellSchedulerEnv(CFG, env.timings)
            twin.cell, twin.believed, twin.episode = env.cell.copy(), env.believed, env.episode
            ok = int(np.flatnonzero(m)[0]) // 2 * 2 + bad[0] % 2
            _, r_ok, *_ = twin.step(ok)
            _, rew, done, _, info = env.step(bad[0])
            assert rew == pytest.approx(r_ok - CFG.invalid_penalty)
            chose_invalid += 1
        else:
            _, rew, done, _, info = env.step(0)
    assert chose_invalid > 0 and info["invalid"] == chose_invalid


def test_training_shifts_are_drawn_from_their_seed(env):
    """Decision 7: 20-60 modules; both scenarios and both cells; S-v43's false-fail rate in
    [0.02, 0.10]; perturbed (decision 8) and a tester blocked in about 0.2 of the shifts
    (2026-12-10); a shift is a function of its seed; seeded resets repeat."""
    eps = [env.draw_episode(s) for s in range(1_000_000, 1_002_000)]
    ns = [e["n_modules"] for e in eps]
    assert min(ns) == 20 and max(ns) == 60
    assert {e["scenario"] for e in eps} == {"s45", "v43"} and {e["cell"] for e in eps} == {0, 1}
    pff = [e["p_false_fail"] for e in eps if e["scenario"] == "v43"]
    assert all(0.02 <= p <= 0.10 for p in pff)
    assert all(e["p_false_fail"] is None for e in eps if e["scenario"] == "s45")
    assert all(e["factors"] and all(0.9 <= f <= 1.1 for f in e["factors"].values())
               for e in eps)
    share = np.mean([e["block"] is not None for e in eps])
    assert 0.17 < share < 0.23
    assert env.draw_episode(1_000_123) == env.draw_episode(1_000_123)
    a, b = CellSchedulerEnv(CFG), CellSchedulerEnv(CFG)
    oa, ia = a.reset(seed=7)
    ob, ib = b.reset(seed=7)
    np.testing.assert_array_equal(oa, ob)
    assert ia == ib and 1_000_000 <= ia["shift_seed"] < 2_000_000
    # validation: the real timing, no blocks, its own stream
    v = CFG.for_evaluation()
    assert v.timing_spread == 0 and v.block_share == 0 and v.seed_range == (2_000_000, 2_100_000)
    ve = CellSchedulerEnv(v).draw_episode(2_000_001)
    assert ve["factors"] is None and ve["block"] is None


def test_random_play_finishes_every_kind_of_training_shift():
    env = CellSchedulerEnv(CFG)
    rng = np.random.default_rng(0)
    blocked = 0
    for i in range(60):
        obs, info = env.reset(seed=i)
        done, steps = False, 0
        while not done:
            obs, rew, done, trunc, info = env.step(int(rng.integers(N_ACTIONS)))
            assert np.isfinite(obs).all() and np.isfinite(rew)
            steps += 1
            assert steps < 1000
        k = info["kpis"]
        assert k["judged"] + k["not_tested"] + k.get("lost", 0) <= info["n_modules"]
        blocked += info["blocked"] >= 0
    assert blocked > 0


# --- the disturbances -----------------------------------------------------------------------
def test_perturb_scales_each_group_and_keeps_the_shares():
    tm = read_timing(PLACEHOLDERS[0], allow_placeholder=True)
    f = scales(np.random.default_rng(3))
    p = perturb(tm, f)
    for k in TESTERS:
        assert p.open[k] == pytest.approx([x * f[k] for x in tm.open[k]])
        assert p.close[k][0] == pytest.approx([tm.close[k][0][0] * f[k],
                                               tm.close[k][0][1] * f[k]])
        assert [s for _, s in p.load[k]] == [s for _, s in tm.load[k]]
        assert p.unload[k] == pytest.approx(tm.unload[k] * f[k])
        assert p.vision[k] == pytest.approx(tm.vision[k] * f[k])
    assert p.drive["infeed"]["TA"] == pytest.approx(tm.drive["infeed"]["TA"] * f["drive"])
    assert p.fetch["tray"] == pytest.approx(tm.fetch["tray"] * f["fetch"])
    assert p.sort["pass"] == pytest.approx(tm.sort["pass"] * f["sort"])
    assert (p.p_bad, p.p_vision_reject) == (tm.p_bad, tm.p_vision_reject)
    f0, b0 = episode_disturbance(1_000_001, 40, spread=0.0, share=0.0)
    assert f0 is None and b0 is None


def test_the_block_window_and_share():
    rng = np.random.default_rng(5)
    blocks = [draw_block(rng, 40, 1.0) for _ in range(500)]
    assert {b.tester for b in blocks} == {0, 1, 2}
    assert min(b.after for b in blocks) == 8 and max(b.after for b in blocks) == 32
    assert all(draw_block(rng, 40, 0.0) is None for _ in range(50))


@pytest.mark.parametrize("rule", [("svf", "imm"), ("lw", "imm"), ("rnd", "imm"), ("ect", "bat")])
def test_a_blocked_tester_is_never_served_and_shows_its_flag(rule):
    tm = read_timing(PLACEHOLDERS[1], allow_placeholder=True)
    for name in ("s45", "v43"):
        for k in range(3):
            c = DisturbedCell(Shift(scenario(name, 30, 0.10), tm, 1_500_200 + k), Block(k, 10),
                              trace=True)
            r = Rule(*rule)
            while not c.finished:
                if c.blocked >= 0:
                    s = state_of(c)
                    assert s.testers[k].blocked and not c.has_work(k)
                    o = observe_state(s, tm)
                    assert o[k * PER_TESTER + PER_TESTER - 1] == 1.0
                    assert o[-6 + 2 * k] == o[-5 + 2 * k] == 6.0
                c.act(r(c))
            assert c.blocked == k
            at = next(i for i, e in enumerate(c.trace) if e[0] == "blocked")
            assert k not in [e[1] for e in c.trace[at:] if e[0] == "serve"]
            assert sum(e[0] == "serve" for e in c.trace[:at]) >= 10   # (after 10 modules)
            kp = c.kpis()
            assert kp["blocked"] == TESTERS[k]
            assert kp["judged"] + kp["not_tested"] + kp["lost"] == 30


def test_the_model_policy_scheduler_plays_like_the_env(env):
    def last_valid(obs, m):
        return int(np.flatnonzero(m)[-1])

    tm = env.timings[0][1]
    ref = play(Shift(scenario("v43", 30), tm, 2_100_040),
               ModelPolicyScheduler(last_valid, tm)).kpis()
    obs, _ = env.reset(options={"shift_seed": 2_100_040, "scenario": "v43", "n_modules": 30})
    done = False
    while not done:
        obs, _, done, _, info = env.step(last_valid(obs, env.action_masks()))
    assert info["kpis"] == ref


def test_the_raw_ablation_drops_only_the_expected_visit_times(env):
    raw = CellSchedulerRawEnv(replace(CFG, visit_features=False))
    o_raw, _ = raw.reset(options={"shift_seed": 2_100_050, "scenario": "v43", "n_modules": 30})
    o, _ = env.reset(options={"shift_seed": 2_100_050, "scenario": "v43", "n_modules": 30})
    assert o_raw.shape == (obs_size(False),) == (o.shape[0] - 6,)
    np.testing.assert_array_equal(o_raw, o[:-6])
    with pytest.raises(ValueError, match="visit_features"):
        CellSchedulerRawEnv(CFG)


def test_held_out_seeds_are_refused(env):
    for seed in (2_200_000, 2_211_999, 2_300_199):
        with pytest.raises(ValueError, match="held out"):
            env.reset(options={"shift_seed": seed, "scenario": "s45", "n_modules": 30})
    env.reset(options={"shift_seed": 2_200_000, "scenario": "s45", "n_modules": 30,
                       "held_out": True})


# --- the cells' Timing files -------------------------------------------------------------------
def test_placeholders_are_refused_outside_tests():
    with pytest.raises(ValueError, match="PLACEHOLDER"):
        read_timing(PLACEHOLDERS[0])
    tm = read_timing(PLACEHOLDERS[0], allow_placeholder=True)
    assert is_placeholder(tm)
    with pytest.raises(ValueError, match="PLACEHOLDER"):
        CellSchedulerEnv(CellSchedulerConfig(timing_files=PLACEHOLDERS))
    assert [n for n, _ in load_timings(files=PLACEHOLDERS, allow_placeholder=True)] == [
        "PLACEHOLDER-a", "PLACEHOLDER-b"]


def test_the_cells_timings_come_from_the_cell_lock(tmp_path, monkeypatch):
    """The committed config reads the cells' Timing files through the v4.2 cell lock, which
    lists none yet: building it says so. From the cell lock commit on, it builds on the lock's
    files, and the state before it is checked with the cell lock emptied. With a cell lock (here
    a test's, in a temporary repository) the files are checked by sha256 and their source, as
    the v4.2 final shifts check them."""
    cfg = CellSchedulerConfig.from_yaml(ROOT / "configs" / "cell_scheduler_v1.yaml")
    assert cfg.timing_cells and not cfg.timing_files and not cfg.allow_placeholder
    raw = CellSchedulerConfig.from_yaml(ROOT / "configs" / "cell_scheduler_raw_v1.yaml")
    assert raw == replace(cfg, visit_features=False)
    if vc.visit_times_lock("fair") is not None:          # (the cell lock commit and after)
        files = cell_lock_files(cfg.timing_cells)
        built = CellSchedulerEnv(cfg)
        assert built.cell_names == list(cfg.timing_cells) == list(files)
        assert [tm for _, tm in built.timings] == [read_timing(files[n]) for n in files]
        assert not any(is_placeholder(tm) for _, tm in built.timings)
    monkeypatch.setattr(vc, "DEFINITIONS", vc.DEFINITIONS | {"cell_lock": {"visit_times": {}}})
    with pytest.raises(CellLockMissing, match="fair: no visit times"):
        CellSchedulerEnv(cfg)
    # a cell lock of a test's own
    import hashlib
    import json
    d = json.loads(Path(PLACEHOLDERS[0]).read_text())
    d["name"] = "fit of cell fair (test)"
    d["observed"] = {"source": {"cell": "fair", "binding": True}}
    f = tmp_path / "results" / "fair.json"
    f.parent.mkdir()
    f.write_text(json.dumps(d))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    defs = {"cell_lock": {"visit_times": {"fair": {"file": "results/fair.json", "sha256": sha}}}}
    assert cell_lock_files(["fair"], defs, tmp_path) == {"fair": f}
    defs["cell_lock"]["visit_times"]["fair"]["sha256"] = "0" * 16
    with pytest.raises(CellLockMissing, match="not the cell lock's"):
        cell_lock_files(["fair"], defs, tmp_path)
    with pytest.raises(CellLockMissing, match="no visit times"):
        cell_lock_files(["v42_seed0"], defs, tmp_path)


# --- the training config, through scripts/train.py (a smoke run, not a round) --------------------
def test_a_smoke_run_through_scripts_train_and_its_policy_loads(tmp_path):
    """A few thousand PPO steps through the project's runner (scripts/train.py), on the
    PLACEHOLDER fixtures: the run directory, its metadata, and the run loaded as the physics
    cell's scheduler policy (control/cell_scheduler.load_policy). Means nothing as a policy."""
    env_cfg = yaml.safe_load((ROOT / "configs" / "cell_scheduler_v1.yaml").read_text())
    env_cfg.update(timing_cells=[], timing_files=list(PLACEHOLDERS), allow_placeholder=True)
    (tmp_path / "env.yaml").write_text(yaml.safe_dump(env_cfg))
    run_cfg = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo.yaml").read_text())
    run_cfg.update(env_config=str(tmp_path / "env.yaml"), total_timesteps=2048, eval_freq=1024,
                   eval_episodes=2, checkpoint_freq=2048)
    run_cfg["ppo"].update(n_steps=512, batch_size=128, n_epochs=2)
    (tmp_path / "ppo.yaml").write_text(yaml.safe_dump(run_cfg))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config",
                          str(tmp_path / "ppo.yaml"), "--name", "smoke", "--runs-dir",
                          str(tmp_path / "runs")], cwd=ROOT, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    run = tmp_path / "runs" / "smoke"
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    assert meta["skill"] == "cell_scheduler" and meta["observation_schema"] == OBS_SCHEMA
    assert meta["action_schema"] == CellSchedulerEnv.ACTION_SCHEMA
    assert meta["total_timesteps"] >= 2048

    from polypanda.control.cell_scheduler import load_policy
    predict, visit, name = load_policy(f"run:{run}@final")
    assert visit and name.endswith("@final")
    env = CellSchedulerEnv(CFG)
    obs, _ = env.reset(options={"shift_seed": 2_100_060, "scenario": "s45", "n_modules": 20})
    done = False
    while not done:
        a = predict(obs, env.action_masks())
        assert 0 <= a < N_ACTIONS
        obs, _, done, _, info = env.step(a)
    assert info["kpis"]["judged"] + info["kpis"]["not_tested"] == 20
