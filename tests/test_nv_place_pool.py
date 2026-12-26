"""The next version's place hand-off builder (scripts/make_nv_place_pool.py), on throwaway seeds:
the moved scripted half, the roll-outs with a stand-in unload, resuming, crashes and refusals."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv, CellUnloadWindowEnv
from polypanda.evaluation import nv_seeds, nv_sets
from polypanda.training.config import PPOParams, TrainConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_nv_place_pool as mp  # noqa: E402

HEADER = {"what": "a test"}


@pytest.fixture(scope="module")
def base():
    from polypanda.environments.cell_place import load_handoffs
    return load_handoffs(ROOT / nv_sets.ERRORS_POOL)


def test_the_moved_half_covers_the_texts_ranges_with_the_cameras_errors(base):
    errors = nv_sets.camera_errors_mm()
    hs = mp.scripted_half(base, errors, 999000, 300)
    told = np.array([h["told_mm"] for h in hs])
    assert len({h["base_i"] for h in hs}) == 300                    # each used once
    for k, (lo, hi) in ((0, (-1.5, 1.5)), (1, (-2.7, 0.5))):
        step = (hi - lo) / 300
        assert np.sort(told[:, k]) == pytest.approx(lo + step * (np.arange(300) + 0.5), abs=1e-4)
    assert abs(np.corrcoef(told.T)[0, 1]) < 0.2
    assert all(h["error_mm"] in errors for h in hs)
    assert np.array([h["belief_offset"] for h in hs])[:, [0, 2]] * 1000 == pytest.approx(told)
    assert hs == mp.scripted_half(base, errors, 999000, 300)
    assert hs != mp.scripted_half(base, errors, 999001, 300)


def test_the_moved_modules_sit_where_they_are_meant_to(base):
    hs = mp.scripted_half(base, nv_sets.camera_errors_mm(), 999000, 40)
    assert mp.wp.placed_problems(mp.realized(hs)) == []


def test_a_rehearsal_never_takes_the_real_seeds():
    for rehearsal, own in ((False, nv_seeds.PLACE_POOL), (True, nv_seeds.REHEARSAL)):
        blocks, scripted = mp.seeds_of(rehearsal)
        for lo, hi in blocks.values():
            nv_seeds.check([lo, hi, scripted], own=own)
    assert mp.seeds_of(False)[0] == nv_seeds.POOL_ROLLOUTS


def test_a_pool_of_the_script_is_one_the_place_env_takes(tmp_path):
    from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
    pool = mp.build(["script"] * 3, True, 1, 3, HEADER, tmp_path / "w", "proxy")
    hs = pool["handoffs"]
    assert [h["i"] for h in hs] == list(range(6)) and pool["n"] == 6
    assert [h["source"] for h in hs] == ["scripted_moved"] * 3 + ["unload_rollout"] * 3
    assert [h["unload_seed"] for h in hs[3:]] == [0, 1, 2]
    for s, h in enumerate(hs[3:]):
        lo, hi = mp.seeds_of(True)[0][s]
        assert lo <= h["reset_seed"] <= hi
        z = 1000 * h["belief_offset"][2]
        assert -2.2 <= z <= 0.0                            # the rule's hold limits
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(pool))
    cfg = CellPlaceConfig.from_yaml(ROOT / "configs" / "nv_place_r1.yaml")
    env = CellPlaceEnv(replace(cfg, variation=replace(cfg.variation, handoff_pool=str(path),
                                                      bin_flip_share=None)))
    try:
        assert env.pool == hs
        for h in hs:
            ep = {**env.draw_episode(np.random.default_rng(1), "pass_tray", 2), "handoff": h}
            env.reset(seed=5, options={"episode": ep})
            assert env.line.attached(env.part)
            env.step(np.zeros(5))
    finally:
        env.close()
    # the same command again reads the finished attempts and gives the same pool
    again = mp.build(["script"] * 3, True, 1, 3, HEADER, tmp_path / "w", "proxy")
    assert again == pool
    with pytest.raises(ValueError, match="other settings"):
        mp.build(["script"] * 3, True, 1, 3, {"what": "another"}, tmp_path / "w", "proxy")


class Stub:
    """A Rig whose unload fails on some attempts and raises on others."""
    built = 0
    raises: dict = {}

    def __init__(self, spec, judge):
        Stub.built += 1

    def attempt(self, i, seed):
        if Stub.raises.get(i, 0) > 0:
            Stub.raises[i] -= 1
            raise RuntimeError("no")
        why = "unload: not_held" if i % 3 == 0 else None
        return {"i": i, "reset_seed": seed, "tester": "TA", "why": why,
                **({} if why else {"handoff": {"x": i}})}

    def close(self):
        pass


def test_failed_attempts_are_skipped_and_a_second_crash_too(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "Rig", Stub)
    monkeypatch.setattr(Stub, "raises", {1: 1, 4: 2})

    def go(block=(990000, 990999)):
        return mp.rollouts(0, "script", 4, block, HEADER, tmp_path, "proxy")
    for i in (1, 4):                                       # the first raise stops it
        with pytest.raises(mp.wp.EpisodeCrash, match=f"attempt {i}"):
            go()
    rows = go()                                            # 1 came good, 4 raised twice
    assert [r["i"] for r in rows if r["why"] is None] == [1, 2, 5, 7]
    assert rows[4]["why"] == "crashed" and [r["reset_seed"] for r in rows] == list(
        range(990000, 990008))
    assert go() == rows
    with pytest.raises(ValueError, match="outside"):       # never past its block
        mp.rollouts(1, "script", 9, (991000, 991003), HEADER, tmp_path, "proxy")


def test_the_real_pool_is_refused_without_the_approved_text_or_finished_runs(tmp_path, capsys,
                                                                             monkeypatch):
    monkeypatch.setattr(mp, "build", lambda *a, **k: pytest.fail("it built"))
    monkeypatch.setattr(mp.nv_sets, "text_at_head", lambda *a: "# DRAFT\n")
    assert mp.main(["--round", "1", "--runs", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "DRAFT" in out and "not a finished run" in out
    reh = ["--rehearsal", "--n", "2", "--unload", "script", "script", "script"]
    for bad in (["--out-dir", str(ROOT / "data")], [], ["--out-dir", str(tmp_path), "--round",
                                                        "1"]):
        assert mp.main(reh + bad) == 2
    # a run of the wrong seed, or one the early stop ended
    run = tmp_path / "nv_unload_r1_seed0"
    run.mkdir()
    (run / "final_model.zip").write_text("")
    cfg = {"env_config": "configs/nv_unload_r1.yaml", "seed": 0, "total_timesteps": 4_000_000}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "metadata.yaml").write_text("git: {}\n")
    assert mp.run_problems(f"run:{run}", 1, 0) == []
    assert mp.run_problems(f"run:{run}", 1, 1) and mp.run_problems(f"run:{run}", 2, 0)
    named = {**cfg, "env_config": "configs/nv_unload_r2_named.yaml"}       # (section 6 [D3])
    (run / "config.yaml").write_text(yaml.safe_dump(named))
    assert mp.run_problems(f"run:{run}", 2, 0) == [] and mp.run_problems(f"run:{run}", 1, 0)
    assert mp.main(["--rehearsal", "--n", "2", "--out-dir", str(tmp_path / "o"), "--unload",
                    "script", "script", f"run:{run}"]) == 2
    assert "never runs a new skill" in capsys.readouterr().out
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "metadata.yaml").write_text("stopped: stalled\n")
    assert mp.run_problems(f"run:{run}", 1, 0)


@pytest.mark.parametrize("task,cls", [("cell_unload_window", CellUnloadWindowEnv),
                                      ("cell_unload", CellUnloadEnv)])
def test_a_trained_unload_runs_in_its_own_tasks_env(tmp_path, task, cls):
    """A new unload reads 63 inputs, an old one 60: an untrained network of each, one attempt."""
    from polypanda.training.runner import train
    cfg = TrainConfig(task=task, env_config="x", n_envs=1, vec_env="dummy", total_timesteps=8,
                      eval_freq=1000, checkpoint_freq=1000, torch_threads=1,
                      ppo=PPOParams(n_steps=8, batch_size=8, n_epochs=1, net_arch=(8, 8)))
    env = CellUnloadConfig.from_yaml(ROOT / "configs" / "nv_unload_r2.yaml")
    run = train(cfg, env, tmp_path / "run")
    rig = mp.Rig(f"run:{run}", "proxy")
    try:
        assert type(rig.env) is cls and rig.env.config == env.for_evaluation()
        r = rig.attempt(0, 990000)
        assert r["why"].startswith("unload: ") and "handoff" not in r
    finally:
        rig.close()
