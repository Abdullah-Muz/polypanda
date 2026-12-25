"""v4.3 round 2b (docs/v4_3_plan.md section 13, "2026-12-22: round 2 replaced"): its config, its
start, the averaged policy it is judged on, and a crashed seed's restart. The PPO runs here are a
few hundred steps on PLACEHOLDER timing in tmp, never a round."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_v43_decisions import _entry, _git, _reading, _runs, script

from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling import v43_lock as lk
from polypanda.training import averaging

ROOT = Path(__file__).resolve().parents[1]
R2B = ROOT / "configs" / "cell_scheduler_ppo_r2b.yaml"
SAVED = tuple(range(64, 641, 64))                     # the small runs' "500 k" steps
LATE = SAVED[4:]


def _train(folder: Path, seed: int = 0, normalize: bool = False, **over) -> Path:
    from polypanda.environments.cell_scheduler import CellSchedulerConfig
    from polypanda.training.config import TrainConfig
    from polypanda.training.runner import train
    env = CellSchedulerConfig(timing_files=(str(ROOT / "tests/data/placeholder_timing_a.json"),
                                            str(ROOT / "tests/data/placeholder_timing_b.json")),
                              allow_placeholder=True, modules=(3, 4))
    cfg = TrainConfig.from_yaml(R2B)
    # n_steps 100: the run overshoots its 640 steps (700), as 5 M does with 2,048
    cfg = replace(cfg, seed=seed, init_from=None, total_timesteps=640, eval_freq=640,
                  eval_episodes=1, eval_paired_svf=0, checkpoint_freq=64, normalize_obs=normalize,
                  ppo=replace(cfg.ppo, n_steps=100, batch_size=50, n_epochs=1))
    return train(replace(cfg, **over), env, folder)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    return _train(tmp_path_factory.mktemp("r2b") / "cell_scheduler_r2b_seed0")


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(averaging, "SAVED_STEPS", SAVED)
    monkeypatch.setattr(averaging, "AVERAGED_STEPS", LATE)


@pytest.fixture
def run(trained, tmp_path, small):
    import shutil
    return Path(shutil.copytree(trained, tmp_path / "runs" / trained.name))


# --- the config ----------------------------------------------------------------------------------
def test_round_2b_is_round_1_plus_the_start_and_the_decay():
    from polypanda.training.config import TrainConfig
    rc = script("scheduler_round_check")
    cfg = yaml.safe_load(R2B.read_text())
    assert rc.pinned_problems("r2b", cfg, ROOT) == []
    t = TrainConfig.from_yaml(R2B)
    assert (t.init_from.format(seed=2), t.init_checkpoint) == ("runs/cell_scheduler_r1_seed2",
                                                               "final")
    assert (t.ppo.learning_rate, t.ppo.learning_rate_final) == (3e-4, 1e-6)
    for change in ({"seed": 1}, {"checkpoint_freq": 250_000}, {"init_checkpoint": "best"},
                   {"ppo": {**cfg["ppo"], "ent_coef": 0.0}},
                   {"ppo": {**cfg["ppo"], "learning_rate_final": 0.0}}):
        assert len(rc.pinned_problems("r2b", {**cfg, **change}, ROOT)) == 1, change


def test_the_averaged_steps_are_the_checkpoints_the_config_saves():
    cfg = yaml.safe_load(R2B.read_text())
    n = cfg["total_timesteps"] // cfg["checkpoint_freq"]
    assert cfg["n_envs"] == 1
    assert lk.SAVED_STEPS == tuple(cfg["checkpoint_freq"] * i for i in range(1, n + 1))
    assert lk.AVERAGED_STEPS == (2_500_000, 3_000_000, 3_500_000, 4_000_000, 4_500_000, 5_000_000)


def test_the_learning_rate_stays_positive_past_the_end():
    """PPO stops at the first multiple of n_steps past the budget, 5,001,216: a decay to 0 would
    end below 0."""
    from polypanda.training.runner import linear_schedule
    cfg = yaml.safe_load(R2B.read_text())
    total, n = cfg["total_timesteps"], cfg["ppo"]["n_steps"]
    end = -(-total // n) * n
    assert end == 5_001_216
    left = 1 - end / total
    ppo = cfg["ppo"]
    assert linear_schedule(ppo["learning_rate"], 0.0, left) < 0
    assert 0 < linear_schedule(ppo["learning_rate"], ppo["learning_rate_final"], left) < 1e-6
    assert linear_schedule(ppo["learning_rate"], ppo["learning_rate_final"], 1.0) == 3e-4


# --- the averaged policy -------------------------------------------------------------------------
def test_the_averaged_policy_is_the_mean_and_loads_like_a_checkpoint(run):
    from stable_baselines3 import PPO

    from polypanda.control.cell_scheduler import load_policy
    before = {f: ev.sha16(run / f) for f in ("final_model.zip", "best_model.zip")}
    rec = averaging.write(run)
    assert [(s["steps"], s["weight"]) for s in rec["sources"]] == [(s, "1/6") for s in LATE]
    for s in rec["sources"]:
        assert s["model_sha256"] == ev.sha16(run / s["model"])
    got = PPO.load(run / "averaged_model.zip", device="cpu").policy.state_dict()
    src = [PPO.load(run / s["model"], device="cpu").policy.state_dict() for s in rec["sources"]]
    assert not np.array_equal(src[0]["action_net.weight"], src[-1]["action_net.weight"])
    for k, v in got.items():
        want = np.mean([x[k].numpy().astype(np.float64) for x in src], 0)
        np.testing.assert_allclose(v.numpy(), want, atol=1e-7, err_msg=k)
        assert v.dtype == src[0][k].dtype
    # read as any checkpoint is, and the run's own files untouched
    predict, visit, name = load_policy(f"run:{run}@averaged")
    assert visit and name.endswith("@averaged")
    size = src[0]["mlp_extractor.policy_net.0.weight"].shape[1]
    assert predict(np.zeros(size, dtype=np.float32), np.ones(6, dtype=bool)) in range(6)
    assert before == {f: ev.sha16(run / f) for f in before}
    assert averaging.problems(run, sources=True) == []
    r = ev.policy_record(f"run:{run}@averaged")
    assert r["checkpoint"] == "averaged" and r["model_sha256"] == rec["model_sha256"]
    assert r["averaged"] == rec and "averaged" not in ev.policy_record(f"run:{run}@final")
    with pytest.raises(ValueError, match="written once"):
        averaging.write(run)


@pytest.mark.parametrize("gone", [f"model_{SAVED[0]}_steps.zip", f"model_{LATE[0]}_steps.zip",
                                  f"model_vecnormalize_{LATE[-1]}_steps.pkl"])
def test_a_missing_checkpoint_is_refused(run, gone):
    (run / "checkpoints" / gone).unlink()
    with pytest.raises(ValueError, match=f"missing {gone}"):
        averaging.write(run)
    assert not (run / "averaged_model.zip").exists()


def test_an_extra_checkpoint_and_an_unfinished_run_are_refused(run, capsys):
    extra = run / "checkpoints" / "model_700_steps.zip"
    extra.write_bytes(b"x")
    tool = script("average_scheduler_checkpoints")
    assert tool.main([str(run)]) == 1
    assert "extra model_700_steps.zip" in capsys.readouterr().out
    extra.unlink()
    (run / "metadata.yaml").rename(run / "m.yaml")
    assert tool.main([str(run)]) == 1 and "did not finish" in capsys.readouterr().out
    (run / "m.yaml").rename(run / "metadata.yaml")
    assert tool.main([str(run)]) == 0 and tool.main([str(run), "--check"]) == 0


def test_a_run_that_normalized_its_observations_is_refused(tmp_path, small):
    run = _train(tmp_path / "cell_scheduler_r2b_seed0", normalize=True)
    with pytest.raises(ValueError, match="normalized its observations"):
        averaging.write(run)


def test_a_changed_source_or_average_is_found(run):
    averaging.write(run)
    src = run / "checkpoints" / f"model_{LATE[1]}_steps.zip"
    kept = src.read_bytes()
    src.write_bytes((run / "checkpoints" / f"model_{SAVED[0]}_steps.zip").read_bytes())
    assert averaging.problems(run) == []                    # (the archive has no sources)
    assert any(src.name in x for x in averaging.problems(run, sources=True))
    src.write_bytes(kept)
    # another model passed off as the average, its sha256 recorded to match
    (run / "averaged_model.zip").write_bytes((run / "final_model.zip").read_bytes())
    assert any("averaged_model.zip: sha256" in x for x in averaging.problems(run))
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    meta["averaged"]["model_sha256"] = ev.sha16(run / "averaged_model.zip")
    (run / "metadata.yaml").write_text(yaml.safe_dump(meta))
    assert any("does not hold the mean" in x for x in averaging.problems(run, sources=True))
    meta["averaged"]["sources"].pop()
    (run / "metadata.yaml").write_text(yaml.safe_dump(meta))
    assert any("not 1/6 each" in x for x in averaging.problems(run))


# --- the rounds, the round check and the lock ----------------------------------------------------
def test_which_checkpoint_each_round_is_judged_on():
    assert [lk.judged_checkpoint(r) for r in ("r1", "r2b", None)] == [
        "final", "averaged", "final"]
    for name, want in (("cell_scheduler_r1_seed0", "final"),
                       ("cell_scheduler_r2b_seed2", "averaged"),
                       ("cell_scheduler_raw_r2b_seed0", "averaged"),
                       ("cell_scheduler_launch_smoke_seed0", "final")):
        assert lk.judged_checkpoint_of(Path("runs") / name) == want


def test_the_voided_round_is_neither_run_nor_locked(tmp_path):
    rc = script("scheduler_round_check")
    got = rc.round_problems("r2", 5_000_000, tmp_path, build=False)
    assert len(got) == 1 and "voided" in got[0]
    got = rc.round_problems("r3", 5_000_000, tmp_path, build=False)
    assert len(got) == 1 and "its own dated entry" in got[0]
    _runs(tmp_path, "cell_scheduler_r1_seed0", "cell_scheduler_r2_seed0")
    assert lk.rounds_run(tmp_path / "runs") == ["r1"]
    e = {"run": "runs/cell_scheduler_r2_seed{seed}@final"}
    assert "voided" in lk.last_round_problems(e, tmp_path)[0]
    _runs(tmp_path, "cell_scheduler_r2b_seed0", "cell_scheduler_r3_seed0")
    assert lk.rounds_run(tmp_path / "runs") == ["r1", "r2b", "r3"]


def test_only_the_averaged_reading_decides_round_2b(tmp_path):
    rc = script("scheduler_round_check")
    for s in (0, 1, 2):
        _reading(tmp_path, "r2b", s, "miss", "tie")
    assert rc.previous_round_problems("r3", tmp_path) == []
    _reading(tmp_path, "r2b", 1, "miss", "tie", policy={
        "run": "runs/cell_scheduler_r2b_seed1", "checkpoint": "final"})
    got = rc.previous_round_problems("r3", tmp_path)
    assert len(got) == 1 and "not cell_scheduler_r2b_seed1@averaged" in got[0]


def test_round_2b_starts_from_the_checkpoints_round_1_was_read_on(tmp_path):
    rc = script("scheduler_round_check")
    for s in (0, 1, 2):
        d = tmp_path / "runs" / f"cell_scheduler_r1_seed{s}"
        d.mkdir(parents=True)
        for f in ("final_model.zip", "final_vecnormalize.pkl"):
            (d / f).write_bytes(f"{f}{s}".encode())
        _reading(tmp_path, "r1", s, "miss", policy={
            "run": str(d), "checkpoint": "final",
            "model_sha256": ev.sha16(d / "final_model.zip"),
            "vecnormalize_sha256": ev.sha16(d / "final_vecnormalize.pkl")})
    assert rc.start_problems("r2b", tmp_path, tmp_path) == []
    assert rc.start_problems("r1", tmp_path, tmp_path) == []
    (tmp_path / "runs" / "cell_scheduler_r1_seed1" / "final_model.zip").write_bytes(b"other")
    (tmp_path / "dev_cell_scheduler_r1_seed2.json").unlink()
    got = rc.start_problems("r2b", tmp_path, tmp_path)
    assert len(got) == 2 and "is not the checkpoint round 1 was read on" in got[0]
    assert "cannot be checked" in got[1]


def test_the_lock_names_the_averaged_policy(run):
    rec = averaging.write(run)
    root = run.parents[1]
    entry = _entry("r2b")
    assert entry["run"].endswith("@averaged") and lk.entry_problems(entry) == []
    wrong = {**entry, "run": entry["run"].replace("@averaged", "@final")}
    assert any("must name {seed} and @averaged" in x for x in lk.entry_problems(wrong))
    assert any("and @final" in x for x in lk.entry_problems(
        {**_entry("r1"), "run": "runs/cell_scheduler_r1_seed{seed}@averaged"}))
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    entry["observation_schema"] = meta["observation_schema"]
    entry["seeds"][0] = [rec["model_sha256"], rec["vecnormalize_sha256"]]
    assert lk.policy_problems(entry, 0, run, root) == []
    entry["seeds"][0] = [ev.sha16(run / "final_model.zip"), rec["vecnormalize_sha256"]]
    assert any("averaged checkpoint" in x for x in lk.policy_problems(entry, 0, run, root))


def test_the_archive_needs_the_averaged_policies():
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "scripts"))
    import fill_v43_writeup as fw
    head = "## The scheduler (`cell_scheduler_r2b_seed{0,1,2}`)\n"
    runs = [f"cell_scheduler_r2b_seed{s}" for s in (0, 1, 2)] + ["cell_scheduler_raw_r2b_seed0"]
    files = [f"runs/{r}/{f}" for r in runs for f in fw.AVERAGED_FILES]
    ctx = SimpleNamespace(archive={"members": files, "bytes": 1e6, "sha256": "x"})
    assert "each with its averaged policy" in fw._card_archive(ctx, head, len(head))
    ctx.archive["members"] = [f"runs/{r}/{f}" for r in runs for f in fw.RUN_FILES]
    with pytest.raises(fw.Unavailable, match="averaged_model.zip"):
        fw._card_archive(ctx, head, len(head))


# --- the launcher: a crashed seed ----------------------------------------------------------------
def _repo(tmp_path: Path) -> dict:
    """A small repository with the launcher and stand-ins for what it runs: each writes the files
    the real one would and logs its arguments. Seed 1's first training is killed."""
    repo, logs = tmp_path / "repo", tmp_path / "logs"
    for d in ("scripts", "src/polypanda/scheduling", "src/polypanda/training", "configs", "docs"):
        (repo / d).mkdir(parents=True)
    logs.mkdir()
    sh = (ROOT / "scripts" / "train_scheduler_v43.sh").read_text()
    assert sh.count("sleep 60") == 1
    (repo / "scripts" / "train_scheduler_v43.sh").write_text(sh.replace("sleep 60", "sleep 0.1"))
    (repo / "scripts" / "v43_jobcap.sh").write_text(
        'jobcap_count() { echo 0; }\njobcap_run() { "$@"; }\nJOBCAP_CAP=2\n')
    fake = (f"import sys\nfrom pathlib import Path\nL = Path({str(logs)!r})\n"
            "open(L / 'calls', 'a').write(' '.join(sys.argv) + '\\n')\n")
    (repo / "scripts" / "scheduler_round_check.py").write_text("")
    (repo / "scripts" / "train.py").write_text(fake + (
        "a = sys.argv\nn = a[a.index('--name') + 1]\nd = Path(a[a.index('--runs-dir') + 1]) / n\n"
        "d.mkdir(parents=True)\n(d / 'partial').write_text('x')\n"
        "if n.endswith('seed1') and not (L / 'killed').exists():\n"
        "    (L / 'killed').write_text('x')\n    sys.exit(137)\n"
        "(d / 'final_model.zip').write_text('x')\n(d / 'metadata.yaml').write_text('x: 1\\n')\n"))
    (repo / "scripts" / "average_scheduler_checkpoints.py").write_text(
        fake + "open(Path(sys.argv[1]) / 'metadata.yaml', 'a').write('averaged: 1\\n')\n")
    (repo / "scripts" / "evaluate_scheduler_dev.py").write_text(
        fake + "Path(sys.argv[sys.argv.index('--out') + 1]).write_text('{}')\n")
    (repo / ".gitignore").write_text("runs\n__pycache__\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "x")
    (logs / "GO_r2b").touch()
    env = {**os.environ, "V43_TRAIN_LOGDIR": str(logs), "V43_RUNS_DIR": str(repo / "runs"),
           "V43_PY": sys.executable, "PYTHONPATH": str(ROOT / "src")}
    return {"repo": repo, "logs": logs, "env": env}


def _launch(r: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "scripts/train_scheduler_v43.sh", "--round", "r2b", *args],
                          cwd=r["repo"], env=r["env"], capture_output=True, text=True, timeout=60)


def _wait(r: dict, text: str) -> str:
    import time
    for _ in range(300):
        log = (r["logs"] / "chain.log").read_text() if (r["logs"] / "chain.log").exists() else ""
        if text in log:
            return log
        time.sleep(0.1)
    raise AssertionError(f"no {text!r} in the chain log:\n{log}")


@pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="the launcher needs /usr/bin/time")
def test_a_crashed_seed_restarts_from_scratch_and_is_logged(tmp_path):
    r = _repo(tmp_path)
    logs, runs = r["logs"], r["repo"] / "runs"
    out = _launch(r, "--resume-seed", "1")
    assert out.returncode == 1 and "was never launched" in out.stdout
    out = _launch(r)
    assert out.returncode == 0, out.stdout + out.stderr
    _wait(r, "r2b ALL DONE")
    # a finished seed: averaged, its deciding reading, then the final checkpoint's
    calls = (logs / "calls").read_text()
    for s in (0, 2):
        n = f"cell_scheduler_r2b_seed{s}"
        a, b = (calls.index(f"{runs}/{n} --which {w}") for w in ("averaged", "final"))
        assert calls.index(f"average_scheduler_checkpoints.py {runs}/{n}") < a < b
        assert (logs / f"dev_{n}.json").exists() and (logs / f"dev_{n}_final.json").exists()
    assert not (logs / "dev_cell_scheduler_r2b_seed1.json").exists()
    out = _launch(r, "--resume-seed", "0")
    assert out.returncode == 1 and "is complete" in out.stdout
    # the crashed one
    n = "cell_scheduler_r2b_seed1"
    out = _launch(r, "--resume-seed", "1", "--dry-run")
    assert out.returncode == 0 and "from scratch" in out.stdout and (runs / n).exists()
    out = _launch(r, "--resume-seed", "1")
    assert out.returncode == 0, out.stdout + out.stderr
    log = _wait(r, "r2b seed 1 RESUME DONE")
    assert f"{n} RESUMED" in log and "the same seed, config and code" in log
    assert f"{n} RESUMED" in (logs / "r2b.restarts").read_text()
    kept = list((runs / "_crashed").glob(f"{n}_*"))
    assert len(kept) == 1 and (kept[0] / "partial").exists()
    assert len(list(logs.glob(f"{n}.log.crashed_*"))) == 1
    train = [x for x in (logs / "calls").read_text().splitlines()
             if "train.py" in x and f"--name {n} " in x]
    assert len(train) == 2 and train[0] == train[1]            # (the same command, seed 1)
    assert "--seed 1" in train[0] and (logs / f"dev_{n}.json").exists()
    assert lk.rounds_run(runs) == ["r2b"]
    out = _launch(r, "--resume-seed", "1")
    assert out.returncode == 1 and "is complete" in out.stdout


@pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="the launcher needs /usr/bin/time")
def test_a_restart_needs_the_launchs_own_code(tmp_path):
    r = _repo(tmp_path)
    assert _launch(r).returncode == 0
    _wait(r, "r2b ALL DONE")
    (r["repo"] / "configs" / "x.yaml").write_text("a: 1\n")
    _git(r["repo"], "add", "-A")
    _git(r["repo"], "commit", "-qm", "y")
    out = _launch(r, "--resume-seed", "1")
    assert out.returncode == 1 and "differ from the launch's commit" in out.stdout
    assert (r["repo"] / "runs" / "cell_scheduler_r2b_seed1" / "partial").exists()


# --- the entry -----------------------------------------------------------------------------------
def test_the_entry_fixes_what_the_code_does():
    text = (ROOT / "docs" / "v4_3_plan.md").read_text()
    entry = text[text.index("### 2026-12-22: round 2 replaced"):]
    for s in ("after round 1's development readings", "voided without a reading", "1e-6",
              "configs/cell_scheduler_ppo_r2b.yaml", "configs/cell_scheduler_ppo_r2.yaml",
              "2.5, 3, 3.5, 4, 4.5 and 5 M", "only the averaged policy decides", "5,001,216",
              "--resume-seed", "needs its own dated entry", "confirmed it the same evening"):
        assert s in entry, s
    assert json.dumps(list(lk.ROUNDS)) == '["r1", "r2b", "r3"]'
