"""v4.3: the user's decisions of 2026-12-19 (before any v4.3 data; docs/v4_3_plan.md section 13,
"the gate, the rounds, the raw ablation and the video's shift"; docs/v4_3_targets.md U11-U14),
each pinned on synthetic inputs (nothing trained, nothing played, no held-out seed opened):

1. decision 3's gate: the hybrid rule against svf-imm in S-v43 at 5 % on the final set, S2 at
   +1 %, every seed (scheduling/v43_eval.gate3_seed, gate3; scripts/scheduler_v43_report.py);
2. the rounds: round n+1 only after round n's development miss
   (scripts/scheduler_round_check.py), and the lock takes the last round run, not the best
   (scheduling/v43_lock.last_round_problems, checked by the one-shot and the physics guard);
3. the raw ablation against the locked round, from scratch, the budget difference disclosed;
4. the video's development shift seed: 100 (evaluation/v43_cell.VIDEO_DEV_SEED)."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.evaluation import v43_cell as v43
from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling import v43_lock as lk

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


def _git(root: Path, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


# --- 1. decision 3's gate ------------------------------------------------------------------------
def _summary(jph, skipped=None, lengths=None):
    rows = [{"judged_per_hour": j, "skipped_retests": s, "makespan_s": 1.0, "not_tested": 0}
            for j, s in zip(jph, skipped if skipped is not None else [0] * len(jph),
                            strict=True)]
    out = ev.summarize_rows(rows)
    out["index"] = "all"
    if lengths is not None:
        out["lengths"] = lengths
    return out


def _cells(means: dict[str, float], n: int = 400, spread: float = 0.2,
           bar_above_svf: float = 0.0) -> tuple[dict, dict]:
    """One variant's synthetic results on the seven evaluation cells: svf-imm flat at 40, lw-imm
    `bar_above_svf` % above it, the policy `means[c]` % above svf +/- `spread` % on alternate
    shifts. Returns (policy {cell: summary}, rules {cell: {player: summary}})."""
    lengths = [30] * (n // 2) + [40] * (n // 2)
    pol, rules = {}, {}
    for c in ev.EVAL_CELLS:
        svf = np.full(n, 40.0)
        d = means[c] + np.where(np.arange(n) % 2 == 0, spread, -spread)
        pol[c] = _summary(list(np.round(svf * (1 + d / 100), 4)), lengths=lengths)
        rules[c] = {ev.SVF: _summary(list(svf), lengths=lengths),
                    ev.LW: _summary(list(np.round(svf * (1 + bar_above_svf / 100), 4)),
                                    lengths=lengths)}
    return pol, rules


def _gate(means, **kw) -> dict:
    pol, rules = _cells(means, **kw)
    return ev.gate3_seed({"v43": pol}, {"v43": rules})


def test_the_gate_is_decided():
    assert (ev.GATE3_VARIANT, ev.GATE3_AGAINST, ev.GATE3_MARGIN, ev.GATE3_SET) == (
        "v43", "svf-imm", 1.0, "final")
    assert ev.VARIANTS["v43"][1] == 0.05                      # S-v43 at 5 % false fails


def test_the_gate_is_met_at_plus_1_against_svf_in_every_cell():
    g = _gate(dict.fromkeys(ev.EVAL_CELLS, 1.2))
    assert g["met"] and g["verdict"] == "win" and g["unit"] == "hybrid"
    assert g["against"] == "svf-imm" and g["s2_margin_%"] == 1.0
    assert g["pooled"]["S2"]["margin_%"] == 1.0 and g["pooled"]["S2"]["mean_%"] >= 1.0


def test_the_gate_needs_plus_1_not_decision_9s_plus_half():
    g = _gate(dict.fromkeys(ev.EVAL_CELLS, 0.8))
    assert not g["met"] and g["verdict"] == "tie"
    assert not g["pooled"]["S2"]["met"]
    pol, rules = _cells(dict.fromkeys(ev.EVAL_CELLS, 0.8))   # (a win under decision 9's +0.5 %)
    bar = {"v43": dict.fromkeys(ev.EVAL_CELLS, ev.SVF)}
    assert ev.judge_seed({"v43": pol}, {"v43": rules}, bar, ["v43"])["v43"]["hybrid"][
        "verdict"] == "win"


def test_the_gate_misses_if_any_cell_is_worse_than_svf():
    means = dict.fromkeys(ev.EVAL_CELLS, 2.0)
    means["v41style_seed2"] = -1.0
    g = _gate(means)
    assert g["pooled"]["S2"]["met"]                            # the pool alone would pass
    assert g["verdict"] == "miss" and not g["met"]
    assert g["hybrid"]["cells_failing_S1_or_S3"] == ["v41style_seed2"]


def test_the_gate_is_against_svf_not_the_bar():
    """The bar (here lw-imm, 2 % above svf) does not enter the gate."""
    g = _gate(dict.fromkeys(ev.EVAL_CELLS, 1.2), bar_above_svf=2.0)
    assert g["met"]
    pol, rules = _cells(dict.fromkeys(ev.EVAL_CELLS, 1.2), bar_above_svf=2.0)
    bar = {"v43": dict.fromkeys(ev.EVAL_CELLS, ev.LW)}
    j = ev.judge_seed({"v43": pol}, {"v43": rules}, bar, ["v43"])["v43"]
    assert j["hybrid"]["verdict"] == "miss"                    # against the bar: worse


def test_the_gate_needs_every_seed():
    met = {"met": True, "verdict": "win"}
    tie = {"met": False, "verdict": "tie"}
    assert ev.gate3({"seed0": met, "seed1": met, "seed2": met})["met"]
    assert not ev.gate3({"seed0": met, "seed1": tie, "seed2": met})["met"]
    g = ev.gate3({"seed0": met, "seed1": met})                # a seed not reported
    assert not g["met"] and not g["every_seed_reported"]


def _one_shot(set_name: str, seeds: dict[str, float], stretch: bool = False):
    variants = ["s45", "v43"]
    rules, pols = {}, {}
    for v in variants:
        rules[v] = _cells(dict.fromkeys(ev.EVAL_CELLS, 0.0))[1]
    for name, m in seeds.items():
        pols[name] = {v: _cells(dict.fromkeys(ev.EVAL_CELLS, m))[0] for v in variants}
    common = {"set": set_name, "set_digest": "SYNTHETIC", "cells": list(ev.EVAL_CELLS),
              "lock": {"judged_unit": "hybrid"}, "variants": variants, "one_shot": True,
              "git": {}, "stretch": stretch}
    R = {**common, "kind": "rules", "results": rules,
         "bar": {v: dict.fromkeys(ev.EVAL_CELLS, ev.SVF) for v in variants}}
    P = {n: {**common, "kind": "policy", "results": p, "policy": {"run": n}}
         for n, p in pols.items()}
    return R, P


def test_the_report_gives_the_gate_on_the_final_set():
    r = script("scheduler_v43_report")
    R, P = _one_shot("final", {"seed0": 1.2, "seed1": 1.3, "seed2": 1.5})
    out = r.report(R, P)
    assert out["gate3"]["met"] and out["gate3"]["seeds"] == dict.fromkeys(P, "win")
    assert all(out["seeds"][n]["gate3"]["against"] == "svf-imm" for n in P)
    R, P = _one_shot("final", {"seed0": 1.2, "seed1": 0.8, "seed2": 1.5})
    out = r.report(R, P)
    assert not out["gate3"]["met"] and out["gate3"]["seeds"]["seed1"] == "tie"
    assert out["seeds"]["seed1"]["verdict"]["v43"] == "win"   # the scheduler's own verdict
    R, P = _one_shot("final", {"seed0": 1.2, "seed1": 1.2})
    assert not r.report(R, P)["gate3"]["met"]                  # every seed


def test_the_report_gives_no_gate_on_the_stretch_set():
    r = script("scheduler_v43_report")
    R, P = _one_shot("stretch", {"seed0": 1.2, "seed1": 1.2, "seed2": 1.2}, stretch=True)
    out = r.report(R, P)
    assert out["gate3"]["met"] is None and not out["gate3"]["judged"]
    assert all("gate3" not in s for s in out["seeds"].values())


# --- 2. the rounds -------------------------------------------------------------------------------
def _reading(d: Path, rnd: str, seed: int, s45: str = "tie", v43_: str = "tie", **over):
    rec = {"tool": "scripts/evaluate_scheduler_dev.py", "smoke": False, "set": "dev",
           "set_digest": ev.DIGESTS["dev"],
           "policy": {"run": f"/somewhere/runs/cell_scheduler_{rnd}_seed{seed}",
                      "checkpoint": lk.judged_checkpoint(rnd), "task": "cell_scheduler"},
           "judgement": {"s45": {"hybrid": {"verdict": s45}},
                         "v43": {"hybrid": {"verdict": v43_}}}}
    rec.update(over)
    (d / f"dev_cell_scheduler_{rnd}_seed{seed}.json").write_text(json.dumps(rec))


def test_round_1_needs_no_reading_and_round_2_needs_round_1s(tmp_path):
    rc = script("scheduler_round_check")
    assert rc.previous_round_problems("r1", tmp_path) == []
    got = rc.previous_round_problems("r2b", tmp_path)
    assert len(got) == 3 and all("round r1's development reading" in p for p in got)


def test_a_further_round_only_after_a_miss(tmp_path):
    """Round 2 is armed only if round 1 missed on the development set (any seed's binding
    verdict a miss in a judged scenario); ties and wins end the rounds (2026-12-19)."""
    rc = script("scheduler_round_check")
    for s in (0, 1, 2):
        _reading(tmp_path, "r1", s, "tie", "win")
    got = rc.previous_round_problems("r2b", tmp_path)
    assert len(got) == 1 and "round r1 did not miss on the development set" in got[0]
    _reading(tmp_path, "r1", 1, "tie", "miss")
    assert rc.previous_round_problems("r2b", tmp_path) == []
    # round 3 reads round 2's, not round 1's
    got = rc.previous_round_problems("r3", tmp_path)
    assert len(got) == 3 and all("round r2b's development reading" in p for p in got)
    for s in (0, 1, 2):
        _reading(tmp_path, "r2b", s, "miss" if s == 2 else "tie", "tie")
    assert rc.previous_round_problems("r3", tmp_path) == []


def test_only_a_binding_reading_counts(tmp_path):
    rc = script("scheduler_round_check")
    _reading(tmp_path, "r1", 0, "miss", "miss", smoke=True)
    _reading(tmp_path, "r1", 1, "miss", "miss", set_digest="000000000000")
    _reading(tmp_path, "r1", 2, "miss", "miss",
             policy={"run": "runs/cell_scheduler_r1_seed0", "checkpoint": "best"})
    got = "\n".join(rc.previous_round_problems("r2b", tmp_path))
    for msg in ("a smoke reading", "not the development set's",
                "not cell_scheduler_r1_seed2@final"):
        assert msg in got, msg
    _reading(tmp_path, "r1", 0, "miss", "miss", judgement={"s45": {}})
    assert "no hybrid verdict in s45" in "\n".join(rc.previous_round_problems("r2b", tmp_path))


def test_the_round_check_and_its_launcher_read_the_readings(tmp_path, capsys):
    rc = script("scheduler_round_check")
    for s in (0, 1, 2):
        _reading(tmp_path, "r1", s)
    got = "\n".join(rc.round_problems("r2b", 5_000_000, tmp_path / "repo", build=False,
                                      dev_dir=tmp_path))
    assert "round r1 did not miss" in got and "cell_scheduler_ppo_r2b.yaml does not exist" in got
    assert not any("did not miss" in p for p in rc.round_problems(
        "r2b", 5_000_000, tmp_path / "repo", build=False, dev_dir=tmp_path, arming=False))
    assert rc.main(["--round", "r2b", "--steps", "5000000", "--dev-dir", str(tmp_path)]) == 1
    assert "round r1 did not miss" in capsys.readouterr().out
    sh = (ROOT / "scripts" / "train_scheduler_v43.sh").read_text()
    assert '--dev-dir "$L"' in sh


def test_the_lock_names_a_round():
    e = {"run": "runs/cell_scheduler_r2b_seed{seed}@final"}
    assert lk.round_of(e) == "r2b"
    assert lk.round_of({"run": "runs/cell_scheduler_raw_r2b_seed{seed}@final"}) is None
    assert lk.round_of({"run": "runs/smoke{seed}@final"}) is None
    assert "names no training round" in lk.last_round_problems({"run": "runs/x{seed}@final"})[0]


def _runs(root: Path, *names: str) -> None:
    for n in names:
        (root / "runs" / n).mkdir(parents=True, exist_ok=True)


def test_the_lock_takes_the_last_round_run_not_the_best(tmp_path):
    _runs(tmp_path, *[f"cell_scheduler_r1_seed{s}" for s in (0, 1, 2)],
          "cell_scheduler_raw_r3_seed0", "cell_scheduler_launch_smoke_seed0")
    assert lk.rounds_run(tmp_path / "runs") == ["r1"]          # (never the raw ablation's)
    r1 = {"run": "runs/cell_scheduler_r1_seed{seed}@final"}
    r2 = {"run": "runs/cell_scheduler_r2b_seed{seed}@final"}
    assert lk.last_round_problems(r1, tmp_path) == []
    assert "never run" in lk.last_round_problems(r2, tmp_path)[0]
    _runs(tmp_path, *[f"cell_scheduler_r2b_seed{s}" for s in (0, 1, 2)])
    assert lk.rounds_run(tmp_path / "runs") == ["r1", "r2b"]
    got = lk.last_round_problems(r1, tmp_path)
    assert len(got) == 1 and "['r2b'] ran after it" in got[0] and "not the best" in got[0]
    assert lk.last_round_problems(r2, tmp_path) == []


def _entry(rnd: str) -> dict:
    h = "0123456789abcdef"
    return {"run": f"runs/cell_scheduler_{rnd}_seed{{seed}}@{lk.judged_checkpoint(rnd)}",
            "doc": "test",
            "task": "cell_scheduler", "observation_schema": "x",
            "seeds": {s: [h, h] for s in (0, 1, 2)}, "timings": {c: h for c in ev.EVAL_CELLS},
            "training_timings": {}, "baselines": {"file": "x.json", "sha256": h},
            "sets": {"final": ev.DIGESTS["final"], "stretch": ev.DIGESTS["stretch"]},
            "judged_unit": "hybrid"}


def test_the_binding_consumers_refuse_a_lock_on_an_earlier_round(tmp_path):
    """The one-shot and the physics final shifts' scheduler check name the later round,
    with their other reasons, before anything is played."""
    _runs(tmp_path, "cell_scheduler_r1_seed0", "cell_scheduler_r2b_seed0")
    entry = _entry("r1")
    assert lk.entry_problems(entry) == []
    phys = v43.scheduler_problems(entry, 0, tmp_path / "runs" / "cell_scheduler_r1_seed0",
                                  tmp_path)
    assert any("ran after it" in p for p in phys)
    o = script("evaluate_scheduler_v43")
    a = argparse.Namespace(set="final", one_shot=True, policy_seed=None, policy=None,
                           out=str(tmp_path / "x.json"), rules=True)
    bad, _ = o.problems(a, entry, tmp_path)
    assert any("ran after it" in p for p in bad)
    bad, _ = o.problems(a, _entry("r2b"), tmp_path)
    assert not any("ran after it" in p or "never run" in p for p in bad)


# --- 3. the raw ablation against the locked round ------------------------------------------------
def _raw_repo(root: Path, lock_round: str | None, main_init=None, raw_init=None) -> None:
    _git(root, "init", "-q")
    cfgs = root / "configs"
    cfgs.mkdir()
    for f in ("cell_scheduler_v1.yaml", "cell_scheduler_raw_v1.yaml"):
        (cfgs / f).write_text((ROOT / "configs" / f).read_text())
    main = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo.yaml").read_text())
    raw = yaml.safe_load((ROOT / "configs" / "cell_scheduler_raw_ppo.yaml").read_text())
    (cfgs / "cell_scheduler_ppo_r1.yaml").write_text(yaml.safe_dump(main))
    # (round 2b's own keys: scheduler_round_check.PINNED)
    own = {"init_checkpoint": "final", "ppo": {**main["ppo"], "learning_rate_final": 1.0e-6}}
    (cfgs / "cell_scheduler_ppo_r2b.yaml").write_text(yaml.safe_dump(
        {**main, **own, **({"init_from": main_init} if main_init else {})}))
    (cfgs / "cell_scheduler_raw_ppo_r2b.yaml").write_text(yaml.safe_dump(
        {**raw, **own, **({"init_from": raw_init} if raw_init else {})}))
    if lock_round is not None:
        (cfgs / "scheduler_locks.yaml").write_text(yaml.safe_dump(
            {"scheduler": {"run": f"runs/cell_scheduler_{lock_round}_seed{{seed}}@final"}}))
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "x")


def test_the_raw_ablation_needs_the_lock_and_its_round(tmp_path):
    rc = script("scheduler_round_check")
    assert "no scheduler lock" in rc.lock_round_problems("r2b", tmp_path)[0]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "scheduler_locks.yaml").write_text("{}\n")
    assert "no scheduler lock" in rc.lock_round_problems("r2b", tmp_path)[0]
    (tmp_path / "configs" / "scheduler_locks.yaml").write_text(yaml.safe_dump(
        {"scheduler": {"run": "runs/cell_scheduler_r2b_seed{seed}@final"}}))
    assert rc.lock_round_problems("r2b", tmp_path) == []
    got = rc.lock_round_problems("r1", tmp_path)
    assert len(got) == 1 and "not the scheduler lock's round ('r2b'" in got[0]
    # the repository's own: no entry refuses every round; from the lock on, every other round
    locked = lk.load_entry()
    for r in rc.ROUNDS:
        got = rc.lock_round_problems(r, ROOT)
        if locked is None:
            assert "no scheduler lock" in got[0]
        else:
            assert (got == []) == (r == lk.round_of(locked)), (r, got)


def test_the_raw_ablation_of_a_warm_started_round_trains_from_scratch(tmp_path):
    """Round 2 warm-started from round 1: the ablation keeps the same 5 M steps from scratch
    (its init_from is refused), needs no development reading (the previous-round rule is the
    rounds'), and its budget difference is the note to disclose."""
    rc = script("scheduler_round_check")
    _raw_repo(tmp_path, "r2b", main_init="runs/cell_scheduler_r1_seed{seed}")
    got = rc.raw_problems("r2b", 5_000_000, tmp_path, build=False)
    assert not any("init_from" in p or "differs from" in p or "scheduler lock" in p
                   or "development reading" in p for p in got), got
    note = rc.raw_budget_note("r2b", tmp_path)
    assert note.startswith("DISCLOSE") and "r2b <- r1" in note and "10,000,000" in note
    assert "5,000,000 from scratch" in note
    assert rc.raw_budget_note("r1", tmp_path) == ""
    raw_sh = (ROOT / "scripts" / "train_scheduler_raw_v43.sh").read_text()
    assert "DISCLOSE" in raw_sh


def test_the_raw_ablation_refuses_a_warm_start_and_another_round(tmp_path):
    rc = script("scheduler_round_check")
    _raw_repo(tmp_path, "r1", raw_init="runs/cell_scheduler_raw_r1_seed{seed}")
    got = "\n".join(rc.raw_problems("r2b", 5_000_000, tmp_path, build=False))
    assert "trains from scratch" in got
    assert "round r2b is not the scheduler lock's round ('r1'" in got


# --- 4. the video's development shift ------------------------------------------------------------
def test_the_videos_shift_seed_is_declared():
    assert v43.VIDEO_DEV_SEED == 100 and v43.VIDEO_TRAINING_SEED == 0
    assert v43.VIDEO_DEV_SEED in v43.DEV_SEEDS and v43.VIDEO_DEV_SEED in v43.GAP_DEV_SEEDS
    assert v43.dev_seed_problems([v43.VIDEO_DEV_SEED]) == []
    assert "VIDEO_DEV_SEED" in (ROOT / "docs" / "v4_3_plan.md").read_text()


@pytest.mark.parametrize("doc", ["docs/v4_3_plan.md", "docs/v4_3_targets.md"])
def test_the_decisions_are_dated_in_the_docs(doc):
    text = (ROOT / doc).read_text()
    assert "2026-12-19" in text and "seed 100" in text and "last round run" in text


# --- 2026-12-22: rounds 2 and 3, decided before any round-1 data ---------------------------------
def test_round_2_is_round_1_warm_started_from_each_seeds_final_checkpoint():
    """configs/cell_scheduler_ppo_r2.yaml is round 1's config plus the warm start, nothing else
    (docs/v4_3_plan.md section 13, 2026-12-22, 1); "{seed}" resolves to the round-1 launcher's
    run dir of the same seed, and the checkpoint is the final one (the runner's default is
    best)."""
    from polypanda.training.config import TrainConfig
    r1 = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo_r1.yaml").read_text())
    r2 = yaml.safe_load((ROOT / "configs" / "cell_scheduler_ppo_r2.yaml").read_text())
    own = ("init_from", "init_checkpoint")
    assert "init_from" not in r1 and {k: v for k, v in r2.items() if k not in own} == r1
    cfg = TrainConfig.from_yaml(ROOT / "configs" / "cell_scheduler_ppo_r2.yaml")
    assert TrainConfig.init_checkpoint == "best" and cfg.init_checkpoint == "final"
    sh = (ROOT / "scripts" / "train_scheduler_v43.sh").read_text()
    assert 'N=cell_scheduler_${ROUND}_seed$1' in sh and "RUNS=${V43_RUNS_DIR:-$REPO/runs}" in sh
    for s in (0, 1, 2):
        assert cfg.init_from.format(seed=s) == f"runs/cell_scheduler_r1_seed{s}"
    # the round check's own form (an earlier round of the scheduler) and its budget note
    rc = script("scheduler_round_check")
    assert "cell_scheduler_r" in cfg.init_from
    # the raw ablation of a locked round 2, made as the runbook says (task, env, no init_from),
    # differs from round 2 only where the check allows
    raw = {**{k: v for k, v in r2.items() if k != "init_from"}, "task": "cell_scheduler_raw",
           "env_config": "configs/cell_scheduler_raw_v1.yaml"}
    assert rc._differ(r2, raw, rc.RAW_OWN) == []


def test_round_2s_warm_start_reads_a_run_that_normalized_no_observations(tmp_path):
    """Round 1's runs normalize no observations, so their final_vecnormalize.pkl has no
    obs_rms; the warm start read it anyway and raised a RecursionError (found 2026-12-22,
    before round 1 trained). A few hundred steps on PLACEHOLDER timing, in tmp: round 1's
    settings, then round 2's warm start from its final checkpoint."""
    from dataclasses import replace

    from polypanda.environments.cell_scheduler import CellSchedulerConfig
    from polypanda.training.config import TrainConfig
    from polypanda.training.runner import train
    env = CellSchedulerConfig(timing_files=(str(ROOT / "tests/data/placeholder_timing_a.json"),
                                            str(ROOT / "tests/data/placeholder_timing_b.json")),
                              allow_placeholder=True, modules=(3, 4))
    r1 = TrainConfig.from_yaml(ROOT / "configs" / "cell_scheduler_ppo_r1.yaml")
    r2 = TrainConfig.from_yaml(ROOT / "configs" / "cell_scheduler_ppo_r2.yaml")
    small = replace(r1, total_timesteps=128, eval_freq=64, eval_episodes=1, eval_paired_svf=0,
                    checkpoint_freq=1000, ppo=replace(r1.ppo, n_steps=64, batch_size=32,
                                                      n_epochs=1))
    src = train(small, env, tmp_path / "cell_scheduler_r1_seed0")
    warm = replace(small, init_from=str(tmp_path / "cell_scheduler_r1_seed{seed}"),
                   init_checkpoint=r2.init_checkpoint)
    run = train(warm, env, tmp_path / "cell_scheduler_r2_seed0")
    init = yaml.safe_load((run / "metadata.yaml").read_text())["init_from"]
    assert init["run"] == str(src) and init["checkpoint"] == "final"
    with pytest.raises(ValueError, match="normalized no observations"):
        train(replace(warm, normalize_obs=True), env, tmp_path / "normalizing")


def test_rounds_2_and_3_are_dated_in_the_plan():
    text = (ROOT / "docs" / "v4_3_plan.md").read_text()
    entry = text[text.index("### 2026-12-22: rounds 2 and 3"):]
    for s in ("before any round-1 data", "configs/cell_scheduler_ppo_r2.yaml",
              "configs/cell_scheduler_ppo_r3.yaml", "MaskablePPO", "at least 0.1 %",
              "cells_failing_S1_or_S3", "Otherwise there is no round 3"):
        assert s in entry, s
