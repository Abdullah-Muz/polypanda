"""v4.3 phases 1, 3 and 4: the tools (docs/v4_3_tooling.md): the baseline runner
(scripts/v43_baselines.py), the dev evaluator (scripts/evaluate_scheduler_dev.py), the one-shot
evaluator and its report (scripts/evaluate_scheduler_v43.py, scripts/scheduler_v43_report.py),
the round checks (scripts/scheduler_round_check.py), the training launcher
(scripts/train_scheduler_v43.sh) and the raw ablation's launcher
(scripts/train_scheduler_raw_v43.sh, dry runs only).

SMOKE ONLY, on PLACEHOLDER timing fixtures: the launcher's smoke trains 2,048 PPO steps (a
module fixture, once), the baselines play 2 dev shifts per length, the dev evaluator pairs the
smoke policy with them. Nothing here is a baseline, a target or a result. No held-out set is
played: the one-shot is tested for its refusals only, and its report on development shifts
dressed as one-shot outputs (labelled so)."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from polypanda.evaluation import v42_cell as vc
from polypanda.scheduling import v43_eval as ev

ROOT = Path(__file__).resolve().parents[1]
PH = ["tests/data/placeholder_timing_a.json", "tests/data/placeholder_timing_b.json"]
SMOKE_RUN = "cell_scheduler_launch_smoke_seed0"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


def refused(main, argv, capsys) -> str:
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code not in (0, None)
    return capsys.readouterr().err


def bash(args: list[str], env: dict, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", *args], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, **env}, timeout=timeout)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """The training launcher's --smoke, once: train (2,048 steps), the baselines, the dev
    evaluator, on the PLACEHOLDER fixtures."""
    logs = tmp_path_factory.mktemp("train_logs")
    # Every path the launcher would default to, in tmp (2026-12-20 test-safety audit): its runs,
    # the machine's job slot (else the shared ~/.cache/polypanda/jobslot.lock, which this test
    # would hold, or leave a waiting slot holder on, beside the real launches) and the jobs it
    # counts (an empty listing: 0 jobs, so the smoke never waits for the machine's slot and the
    # timeout never orphans a holder that starts the training hours later).
    (logs / "ps.txt").write_text("")
    out = bash(["scripts/train_scheduler_v43.sh", "--smoke"],
               {"V43_TRAIN_LOGDIR": str(logs), "V43_RUNS_DIR": str(logs / "runs"),
                "V44_JOBSLOT_LOCK": str(logs / "jobslot.lock"),
                "V43_JOBCAP_PS": str(logs / "ps.txt"), "V43_JOBCAP_SETTLE": "0"})
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "SMOKE ALL DONE" in out.stdout
    d = next(logs.glob("smoke_*"))
    return {"dir": d, "run": d / "runs" / SMOKE_RUN, "baselines": d / "baselines_smoke.json",
            "dev": d / "dev_smoke.json", "logs": logs}


# --- the training launcher -----------------------------------------------------------------------
def test_the_launcher_smoke_chain(smoke):
    b = json.loads(smoke["baselines"].read_text())
    assert b["smoke"] and "NOT a baseline" in b["what"]
    assert b["set"] == "dev" and b["set_digest"] == ev.DIGESTS["dev"]
    assert all(c["placeholder"] for c in b["cells"].values())
    assert set(b["bar"]) == {"s45", "v43"} and b["complete"]
    some = next(iter(b["results"]["s45"].values()))["svf-imm"]
    assert len(some["per_shift"]["jph"]) == 4 and some["lengths"] == [30, 30, 40, 40]
    d = json.loads(smoke["dev"].read_text())
    assert d["smoke"] and d["policy"]["task"] == "cell_scheduler"
    for v in ("s45", "v43"):
        j = d["judgement"][v]
        assert j["judged"] and j["pooled"]["verdict"] in ("win", "tie", "miss")
        assert {"S1", "S2", "S3"} <= set(j["pooled"])
        assert j["pooled"]["S1"]["n"] == 8                       # 4 shifts x 2 cells
        c = next(iter(j["per_cell"].values()))
        assert c["choices"]["decisions"] > 0 and len(c["choices"]["wilson_95"]) == 2


def test_a_round_is_not_armed_and_runs_once(tmp_path):
    # Its own runs dir, and a run dir there that always refuses: armed with GO_r1 below, this
    # launch (not a dry run) must never start a round, whatever the repository's state (once
    # round 1's config, the approved targets and the baselines are committed, every other check
    # passes; 2026-12-20 readiness audit).
    env = {"V43_TRAIN_LOGDIR": str(tmp_path), "V43_RUNS_DIR": str(tmp_path / "runs")}
    (tmp_path / "runs" / "cell_scheduler_r1_seed0").mkdir(parents=True)
    out = bash(["scripts/train_scheduler_v43.sh", "--round", "r1", "--dry-run"], env)
    assert out.returncode == 1 and "not armed" in out.stdout and "REFUSED" in out.stdout
    (tmp_path / "GO_r1").touch()
    out = bash(["scripts/train_scheduler_v43.sh", "--round", "r1"], env)
    assert out.returncode == 1 and "REFUSED" in out.stdout and "not armed" not in out.stdout
    assert "run dir cell_scheduler_r1_seed0 exists" in out.stdout
    if not (ROOT / "configs" / "cell_scheduler_ppo_r1.yaml").exists():
        assert "cell_scheduler_ppo_r1.yaml does not exist" in out.stdout
    assert not (tmp_path / "r1.started").exists()
    (tmp_path / "r1.started").touch()
    out = bash(["scripts/train_scheduler_v43.sh", "--round", "r1", "--dry-run"], env)
    assert "already launched once" in out.stdout
    out = bash(["scripts/train_scheduler_v43.sh", "--round", "r4", "--dry-run"], env)
    assert out.returncode == 1 and "at most three rounds" in out.stdout
    assert "refused r1" in (tmp_path / "chain.log").read_text()


def _git(root: Path, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def test_the_round_checks(tmp_path):
    rc = script("scheduler_round_check")
    assert rc.round_problems("r4", 5_000_000, tmp_path) == [
        "round 'r4': at most three rounds, ('r1', 'r2b', 'r3') (section 4.5)"]
    assert rc.training_cells()[:7] == list(ev.EVAL_CELLS)
    _git(tmp_path, "init", "-q")
    (tmp_path / "configs").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "configs" / "cell_scheduler_ppo_r1.yaml").write_text(yaml.safe_dump(
        {"algorithm": "ppo", "task": "cell_scheduler", "total_timesteps": 100,
         "init_from": "runs/door_v3_ppo_r3_seed{seed}", "env_config": "configs/env.yaml"}))
    (tmp_path / "configs" / "env.yaml").write_text(yaml.safe_dump(
        {"timing_cells": ["fair"], "timing_files": PH, "allow_placeholder": True}))
    (tmp_path / "docs" / "v4_3_targets.md").write_text("# targets\nS1: TBD\n")
    got = rc.round_problems("r1", 5_000_000, tmp_path, build=False)
    assert got == ["configs/cell_scheduler_ppo_r1.yaml is not committed"]
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "x")
    got = "\n".join(rc.round_problems("r1", 5_000_000, tmp_path, build=False))
    for msg in ("100 steps, the launcher's 5000000", "only an earlier round of the scheduler",
                "Timing files by path", "allow_placeholder", "cells ['fair']",
                "still holds TBD", "does not say it was approved by the user",
                "dev.json does not exist", "eval_paired_svf None"):
        assert msg in got, msg


def test_a_round_and_the_ablation_need_the_paired_validation(tmp_path):
    """A round's config, or the raw ablation's, copied without `eval_paired_svf` (or with 0)
    is refused before training: Figure 6.1 would have no input (decided by the user
    2026-12-11); the templates' 10 passes."""
    rc = script("scheduler_round_check")
    _git(tmp_path, "init", "-q")
    cfgs = tmp_path / "configs"
    cfgs.mkdir()
    main = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo.yaml").read_text())
    raw = yaml.safe_load((ROOT / "configs" / "cell_scheduler_raw_ppo.yaml").read_text())
    assert main["eval_paired_svf"] == raw["eval_paired_svf"] == 10
    for case, n in (("missing", None), ("zero", 0), ("decided", 10)):
        for name, cfg in (("cell_scheduler_ppo_r1.yaml", main),
                          ("cell_scheduler_raw_ppo_r1.yaml", raw)):
            c = {k: v for k, v in cfg.items() if k != "eval_paired_svf"}
            if n is not None:
                c["eval_paired_svf"] = n
            (cfgs / name).write_text(yaml.safe_dump(c))
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", case)
        got = rc.raw_problems("r1", 5_000_000, tmp_path, build=False)
        paired = [x for x in got if "eval_paired_svf" in x]
        if n == 10:
            assert not paired, paired
        else:
            assert any(x.startswith("configs/cell_scheduler_ppo_r1.yaml: eval_paired_svf "
                                    f"{n!r}") for x in paired), got
            assert any(x.startswith("configs/cell_scheduler_raw_ppo_r1.yaml: eval_paired_svf "
                                    f"{n!r}") for x in paired), got
            assert all("Figure 6.1" in x for x in paired)


# --- the raw ablation's launcher (decision 5: one seed, no bar) ----------------------------------
RAW_SH = "scripts/train_scheduler_raw_v43.sh"


def test_the_raw_ablation_is_not_armed_and_runs_once(tmp_path):
    """Dry runs only: its own GO marker (the round's does not arm it), run once (its marker,
    its run dir), at most three rounds, and every check of round R and of the ablation (today:
    no round config, so refused); nothing launched."""
    env = {"V43_TRAIN_LOGDIR": str(tmp_path), "V43_RUNS_DIR": str(tmp_path / "runs")}
    out = bash([RAW_SH, "--round", "r1", "--dry-run"], env)
    assert out.returncode == 1 and "REFUSED" in out.stdout
    assert "GO_raw_r1 marker (not armed" in out.stdout
    (tmp_path / "GO_r1").touch()                        # the round's marker: still not armed
    out = bash([RAW_SH, "--round", "r1", "--dry-run"], env)
    assert out.returncode == 1 and "GO_raw_r1 marker (not armed" in out.stdout
    (tmp_path / "GO_raw_r1").touch()
    out = bash([RAW_SH, "--round", "r1", "--dry-run"], env)
    assert "not armed" not in out.stdout
    if out.returncode == 0:     # (round 1 locked and the ablation's config committed: armed)
        assert "dry run: every check passed; nothing run" in out.stdout
    else:
        assert out.returncode == 1
        assert "REFUSED, the raw ablation of round r1" in out.stdout or \
            "the tree is not clean" in out.stdout
    # (round 1's config is committed before round 1; the ablation's only after the lock)
    if not (ROOT / "configs" / "cell_scheduler_ppo_r1.yaml").exists():
        assert "configs/cell_scheduler_ppo_r1.yaml does not exist" in out.stdout
    if not (ROOT / "configs" / "cell_scheduler_raw_ppo_r1.yaml").exists():
        assert "configs/cell_scheduler_raw_ppo_r1.yaml does not exist" in out.stdout
    (tmp_path / "runs" / "cell_scheduler_raw_r1_seed0").mkdir(parents=True)
    (tmp_path / "raw_r1.started").touch()
    out = bash([RAW_SH, "--round", "r1", "--dry-run"], env)
    assert "already launched once" in out.stdout
    assert "run dir cell_scheduler_raw_r1_seed0 exists" in out.stdout
    out = bash([RAW_SH, "--round", "r4", "--dry-run"], env)
    assert out.returncode == 1 and "at most three rounds" in out.stdout
    assert bash([RAW_SH, "--dry-run"], env).returncode == 2           # no round
    assert "refused raw_r1" in (tmp_path / "chain.log").read_text()
    assert not list(tmp_path.glob("*.out"))                            # nothing launched


def test_the_raw_ablation_checks(tmp_path):
    """The ablation is round R's PPO run on round R's env with the raw observation, nothing
    else (every reason at once, in a test repository); round R's own checks come with it; and
    without the v4.2 cell lock its env does not build."""
    rc = script("scheduler_round_check")
    assert rc.raw_problems("r4", 5_000_000, tmp_path) == [
        "round 'r4': at most three rounds, ('r1', 'r2b', 'r3') (section 4.5)"]
    _git(tmp_path, "init", "-q")
    cfgs = tmp_path / "configs"
    cfgs.mkdir()
    for f in ("cell_scheduler_v1.yaml", "cell_scheduler_raw_v1.yaml"):
        shutil.copy(ROOT / "configs" / f, cfgs / f)
    main = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo.yaml").read_text())
    raw = yaml.safe_load((ROOT / "configs" / "cell_scheduler_raw_ppo.yaml").read_text())
    (cfgs / "cell_scheduler_ppo_r1.yaml").write_text(yaml.safe_dump(main))
    (cfgs / "cell_scheduler_raw_ppo_r1.yaml").write_text(yaml.safe_dump(
        {**raw, "task": "cell_scheduler", "init_from": "runs/cell_scheduler_r1_seed{seed}",
         "ppo": {**raw["ppo"], "ent_coef": 0.02}}))
    renv = yaml.safe_load((cfgs / "cell_scheduler_raw_v1.yaml").read_text())
    (cfgs / "cell_scheduler_raw_v1.yaml").write_text(yaml.safe_dump(
        {**renv, "visit_features": True, "block_share": 0.1}))
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "x")
    got = "\n".join(rc.raw_problems("r1", 5_000_000, tmp_path, build=False))
    for msg in ("task 'cell_scheduler', the ablation's is cell_scheduler_raw",
                # from scratch even if the locked round warm-started (the user, 2026-12-19)
                "init_from 'runs/cell_scheduler_r1_seed{seed}': the raw ablation trains from "
                "scratch",
                # R the lock's round (the guard of 2026-12-19); no lock in this repository
                "no scheduler lock in configs/scheduler_locks.yaml",
                "cell_scheduler_raw_ppo_r1.yaml differs from configs/cell_scheduler_ppo_r1.yaml "
                "in ['ppo']",
                "visit_features True, the ablation's is false",
                "cell_scheduler_raw_v1.yaml differs from configs/cell_scheduler_v1.yaml in "
                "['block_share']",
                "docs/v4_3_targets.md does not exist", "dev.json does not exist"):
        assert msg in got, msg
    # the committed configs as they are: the ablation's own checks pass; its env needs the lock
    shutil.copy(ROOT / "configs" / "cell_scheduler_raw_v1.yaml", cfgs)
    (cfgs / "cell_scheduler_raw_ppo_r1.yaml").write_text(yaml.safe_dump(raw))
    _git(tmp_path, "commit", "-qam", "y")
    got = rc.raw_problems("r1", 5_000_000, tmp_path, build=True)
    assert not any("raw_ppo_r1" in x or "visit_features" in x for x in got), got
    built = [x for x in got if "cell_scheduler_raw_v1.yaml does not build" in x]
    if not (vc.DEFINITIONS.get("cell_lock") or {}).get("visit_times"):   # no cell lock (today)
        assert built and "cell lock" in built[0], got
    else:
        assert not built, built


# --- the baseline runner -------------------------------------------------------------------------
def test_the_baselines_refuse_the_held_out_sets_and_placeholders(capsys, monkeypatch, tmp_path):
    b = script("v43_baselines")
    for s in ("final", "stretch"):
        assert "held out" in refused(b.main, ["--set", s, "--dry-run"], capsys)
    monkeypatch.setattr(ev, "tree_problems", lambda root=ev.ROOT: [])
    out = str(tmp_path / "x.json")
    assert "--smoke only" in refused(b.main, ["--timing-files", *PH, "--out", out], capsys)
    assert "--smoke only" in refused(b.main, ["--limit", "3", "--out", out], capsys)
    assert "never writes the baselines' path" in refused(
        b.main, ["--smoke", "--timing-files", *PH, "--dry-run"], capsys)
    assert "not cell names" in refused(b.main, ["--smoke", "--cells", "fair", "--out", out],
                                       capsys)
    if vc.visit_times_lock("fair") is not None:          # (the cell lock commit and after)
        b.main(["--dry-run", "--out", out])               # (the binding run's checks pass)
        got = capsys.readouterr()
        assert "REFUSED" not in got.err and "BINDING (dev set)" in got.out
        assert "PLACEHOLDER" not in got.out and "dry run: every check passed" in got.out
        for c in ev.EVAL_CELLS:
            lock = vc.visit_times_lock(c)
            assert f"   {c}: {lock['file']} sha256 {lock['sha256']}\n" in got.out, c
        assert not Path(out).exists()
    monkeypatch.setattr(vc, "DEFINITIONS", vc.DEFINITIONS | {"cell_lock": {"visit_times": {}}})
    err = refused(b.main, ["--dry-run", "--out", out], capsys)     # (no cell lock yet)
    assert "REFUSED" in err and "cell lock" in err
    assert b.default_cells() == list(ev.EVAL_CELLS)              # (the loo cells: training only)


def test_the_baselines_run_svf_without_each_tester_and_the_bar_needs_them(capsys, tmp_path):
    """Decision 4's candidates are default players and bar candidates; a smoke dry run (PLACEHOLDER
    fixtures, nothing played) accepts all six svf-without names."""
    b = script("v43_baselines")
    names = [f"svf-{ld}-no{t}" for ld in ("imm", "bat") for t in "ABC"]
    assert set(names) <= set(ev.RULE_NAMES)
    assert {"svf-imm-noA", "svf-imm-noB", "svf-imm-noC"} <= set(ev.BAR_CANDIDATES)
    base = ["--smoke", "--timing-files", *PH, "--limit", "2", "--out", str(tmp_path / "x.json"),
            "--dry-run"]
    b.main(base)                                          # the default players: every one
    out = capsys.readouterr().out
    assert f"{len(ev.RULE_NAMES) + len(ev.SEARCHES)} players" in out
    b.main([*base, "--players", *names])
    out = capsys.readouterr().out
    assert "6 players" in out and "dry run: every check passed; nothing run" in out
    assert not (tmp_path / "x.json").exists()


def test_the_baselines_refuse_a_dirty_tree_when_binding(capsys, monkeypatch, tmp_path):
    b = script("v43_baselines")
    monkeypatch.setattr(ev, "tree_problems", lambda root=ev.ROOT: [" M src/x.py"])
    assert "clean tree" in refused(b.main, ["--dry-run", "--out", str(tmp_path / "x.json")],
                                   capsys)


# --- the dev evaluator ---------------------------------------------------------------------------
def test_the_dev_evaluator_refuses(smoke, capsys, tmp_path):
    d = script("evaluate_scheduler_dev")
    run, base = str(smoke["run"]), str(smoke["baselines"])
    out = str(tmp_path / "o.json")
    assert "smoke" in refused(d.main, [run, "--baselines", base, "--out", out], capsys)
    b = json.loads(smoke["baselines"].read_text())
    bad = dict(b, set="final", set_digest=ev.DIGESTS["final"])
    (tmp_path / "final.json").write_text(json.dumps(bad))
    assert "not the development set's" in refused(
        d.main, [run, "--smoke", "--baselines", str(tmp_path / "final.json"), "--out", out],
        capsys)
    v, c = "s45", next(iter(b["results"]["s45"]))
    b["results"][v][c]["svf-imm"]["per_shift"]["jph"][0] += 0.5
    (tmp_path / "edited.json").write_text(json.dumps(b))
    assert "do not reproduce" in refused(
        d.main, [run, "--smoke", "--baselines", str(tmp_path / "edited.json"), "--out", out],
        capsys)
    assert "exists" in refused(d.main, [run, "--smoke", "--baselines", base, "--out",
                                        str(smoke["dev"])], capsys)


# --- the one-shot evaluator ------------------------------------------------------------------
def _args(**kw):
    a = {"set": "final", "one_shot": True, "policy_seed": None, "policy": None,
         "out": "/nonexistent/x.json", "rules": True}
    return argparse.Namespace(**(a | kw))


def test_the_one_shot_refuses_without_a_lock_and_on_the_dev_set(capsys, tmp_path, monkeypatch):
    # The test's own state, no lock, whatever the repository's: from the lock commit on, the
    # stretch call below would otherwise pass every check and play the held-out set. The play
    # itself is blocked too.
    o = script("evaluate_scheduler_v43")
    monkeypatch.setattr(o.lk, "load_entry", lambda *a, **k: None)

    def never(*a, **k):
        raise AssertionError("a test started the one-shot")

    monkeypatch.setattr(o.ev, "run", never)
    out = str(tmp_path / "x.json")
    assert "not a one-shot set" in refused(
        o.main, ["--set", "dev", "--one-shot", "--rules", "--out", out], capsys)
    err = refused(o.main, ["--set", "final", "--rules", "--out", out], capsys)
    assert "(--one-shot)" in err and "no scheduler lock" in err
    err = refused(o.main, ["--set", "stretch", "--one-shot", "--policy-seed", "0", "--out", out],
                  capsys)
    assert "no scheduler lock" in err


def _entry_for(run: Path) -> dict:
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    sha = [ev.sha16(run / "final_model.zip"), ev.sha16(run / "final_vecnormalize.pkl")]
    h = "0123456789abcdef"
    return {"run": str(run.parent / "cell_scheduler_launch_smoke_seed{seed}") + "@final",
            "doc": "test", "task": "cell_scheduler",
            "observation_schema": meta["observation_schema"],
            "seeds": {0: sha, 1: [h, h], 2: [h, h]}, "timings": {c: h for c in ev.EVAL_CELLS},
            "training_timings": {}, "baselines": {"file": "results/none.json", "sha256": h},
            "sets": {"final": ev.DIGESTS["final"], "stretch": ev.DIGESTS["stretch"]},
            "judged_unit": "hybrid"}


def test_the_one_shot_checks_against_a_lock(smoke, tmp_path, monkeypatch):
    """A well-formed test lock (its policy the smoke run): every mismatch is named, all at
    once; nothing is played (the checks run before the held-out seeds are asked for). From the
    v4.2 cell lock commit on, the test lock's Timing digests are each named as not the cell
    lock's; the state before it is checked with the cell lock emptied."""
    o = script("evaluate_scheduler_v43")
    from polypanda.scheduling import v43_lock as lk
    entry = _entry_for(smoke["run"])
    out = tmp_path / "exists.json"
    out.write_text("{}")
    args = _args(policy_seed=0, rules=False, out=str(out))
    if vc.visit_times_lock("fair") is not None:          # (the cell lock commit and after)
        bad, got = o.problems(args, entry)
        assert [c.name for c in got["cells"]] == list(ev.EVAL_CELLS)
        assert not any("the cells' Timing files" in p for p in bad)
        for c in ev.EVAL_CELLS:
            want = (f"{c}: Timing sha256 {vc.visit_times_lock(c)['sha256']} is not the lock's "
                    f"{entry['timings'][c]}")
            assert want in bad, want
        assert any("never overwritten" in p for p in bad)
        assert not any("final checkpoint" in p for p in bad)
    monkeypatch.setattr(vc, "DEFINITIONS", vc.DEFINITIONS | {"cell_lock": {"visit_times": {}}})
    bad, _ = o.problems(args, entry)
    text = "\n".join(bad)
    assert "the cells' Timing files" in text                   # (no cell lock yet)
    assert "never overwritten" in text
    assert not any("final checkpoint" in p for p in bad)        # (the run is the lock's)
    assert lk.policy_problems(entry, 0, smoke["run"]) == []
    entry["seeds"][0] = ["f" * 16, "f" * 16]
    assert any("is not the lock's" in p for p in lk.policy_problems(entry, 0, smoke["run"]))
    assert "the scheduler lock has no seed 5" in lk.policy_problems(entry, 5, smoke["run"])[0]
    other = tmp_path / "elsewhere"
    assert any("not the lock's run" in p for p in lk.policy_problems(entry, 0, other))
    entry["sets"]["final"] = "000000000000"
    bad, _ = o.problems(_args(), entry)
    assert any("not the committed" in p for p in bad)


# --- the report ----------------------------------------------------------------------------------
def test_the_report_pairs_per_seed(smoke):
    """The report on DEVELOPMENT shifts dressed as one-shot outputs (a test of the pairing and
    the verdicts only: PLACEHOLDER timing, 2 shifts per length, the smoke policy)."""
    r = script("scheduler_v43_report")
    dev = ev.load_set("dev")
    shifts = [dev["shifts"][i] for i in ev.subset(dev["shifts"], 2)]
    cells = ev.resolve_cells([], PH, smoke=True)
    variants = ["s45", "v43"]
    rules = ev.run(list(ev.RULE_NAMES), cells, variants, shifts)
    ev.attach_lengths(rules, shifts)
    player = f"policy:run:{smoke['run']}@final"
    pol = ev.run([player], cells, variants, shifts)
    ev.attach_lengths(pol, shifts)
    pol = {v: {c: pol[v][c][player] for c in pol[v]} for v in pol}
    common = {"set": "final", "set_digest": "TEST", "cells": {c.name: c.as_dict() for c in cells},
              "lock": {"judged_unit": "hybrid"}, "variants": variants, "one_shot": True,
              "git": {}, "stretch": False}
    R = {**common, "kind": "rules", "results": rules, "bar": ev.choose_bar(rules)}
    P = {**common, "kind": "policy", "results": pol, "policy": {"run": "smoke"}}
    out = r.report(R, {"seed0": P})
    s = out["seeds"]["seed0"]
    assert out["bars_apply"] and out["judged_unit"] == "hybrid"
    assert set(s["verdict"]) == {"s45", "v43"}
    assert s["verdict"]["s45"] == s["judgement"]["s45"]["hybrid"]["verdict"]
    with pytest.raises(SystemExit, match="set_digest"):
        r.report(R, {"seed0": {**P, "set_digest": "OTHER"}})
    with pytest.raises(SystemExit, match="one-shot"):
        r.report(R, {"seed0": {**P, "one_shot": False}})
