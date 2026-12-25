"""v4.3: what only a first real run of the after-round-1 tools shows (audit of 2026-12-22): output
folders made before the hours of play or shifts, never after them; a scorer's markdown in a
folder of its own; the decision log of one training seed of the final shifts, which are read
whole. The physics launcher's one commit per phase is in tests/test_v43_forkaware.py.

Stand-ins only: no held-out set is opened, no shift is played and nothing trains."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "data" / "v43_physics"


def script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Started(Exception):
    """The long part began."""


def test_the_one_shot_makes_its_folder_before_it_plays(tmp_path, monkeypatch):
    o = script("evaluate_scheduler_v43")
    out = tmp_path / "not" / "there" / "rules_final.json"
    shifts = o.ev.load_set("dev")["shifts"][:2]
    got = {"data": {"name": "stand-in", "digest": "x", "shifts": shifts}, "cells": []}
    monkeypatch.setattr(o, "problems", lambda a, entry: ([], got))
    monkeypatch.setattr(o.lk, "load_entry", lambda *a, **k: {})

    def run(*a, **k):
        assert out.parent.is_dir(), "the output's folder is not there before the play"
        raise Started

    monkeypatch.setattr(o.ev, "run", run)
    argv = ["--set", "final", "--one-shot", "--rules", "--out", str(out)]
    o.main([*argv, "--dry-run"])
    assert not out.parent.exists()                         # (a dry run writes nothing)
    with pytest.raises(Started):
        o.main(argv)


def test_the_physics_runner_makes_its_folder_before_the_shifts(tmp_path, monkeypatch):
    rc = script("run_v43_cell")
    out = tmp_path / "not" / "there" / "cell.json"
    cell = SimpleNamespace(name="v42_seed0")
    monkeypatch.setattr(rc, "plan", lambda args, p, entry: (
        cell, {}, None, False, {"commit": "x", "dirty": False}, args.out,
        [{"seed": 100, "scheduler": "svf"}], "timing.json"))

    def pool(*a, **k):
        assert out.parent.is_dir(), "the output's folder is not there before the shifts"
        raise Started

    monkeypatch.setattr(rc, "Pool", pool)
    with pytest.raises(Started):
        rc.main(["--cell", "v42_seed0", "--seeds", "100", "--n", "2", "--out", str(out)])


def test_the_scorers_make_their_markdowns_folder(tmp_path, capsys):
    md = tmp_path / "a" / "report.md"
    assert script("v43_physics_report").main(
        ["--dev", "--files", str(FIX / "fair.json"), "--md", str(md)]) == 0
    assert md.exists()
    md = tmp_path / "b" / "log.md"
    assert script("v43_decision_log").main(
        ["--dev", "--files", str(FIX / "allrl_seed0.json"), "--env-config",
         "configs/cell_scheduler_launch_smoke.yaml", "--range-player", "svf", "--range-shifts",
         "2", "--md", str(md)]) == 0
    assert md.exists()
    capsys.readouterr()


@pytest.fixture
def three_seeds(tmp_path):
    """The all-RL fixture as the three training seeds' results, each with a run of its own."""
    d = tmp_path / "final"
    d.mkdir()
    for s in (0, 1, 2):
        c = json.loads((FIX / "allrl_seed0.json").read_text())
        c["v43_cell"], c["cell"]["name"] = f"allrl_seed{s}", f"v42_seed{s}"
        c["scheduler"]["run"] = f"/runs/cell_scheduler_r1_seed{s}"
        (d / f"allrl_seed{s}.json").write_text(json.dumps(c))
    return d


def test_the_decision_log_of_one_seed_of_the_final_shifts(three_seeds, tmp_path, monkeypatch,
                                                          capsys):
    """The final shifts are read whole (--files is for --dev) and the default training range is
    one run's: --seed S checks every seed's result and summarises seed S's own."""
    dl = script("v43_decision_log")
    checked, ranges = [], []
    monkeypatch.setattr(dl, "integrity", lambda cells, *a: (
        checked.append(sorted(cells)), {"problems": [], "notes": []})[1])
    real = dl.training_range

    def training_range(env_config, shifts, player, run=None, **k):
        ranges.append((player, run))
        return real(Path("configs/cell_scheduler_launch_smoke.yaml"), 2, "svf")

    monkeypatch.setattr(dl, "training_range", training_range)
    assert dl.main([str(three_seeds)]) == 1                 # three runs, one range: refused
    assert "--seed" in capsys.readouterr().out and ranges == []
    every = ["allrl_seed0", "allrl_seed1", "allrl_seed2"]
    for s in (0, 1, 2):
        out = tmp_path / f"log{s}.json"
        assert dl.main([str(three_seeds), "--seed", str(s), "--json", str(out)]) == 0
        assert list(json.loads(out.read_text())["seeds"]) == [f"seed{s}"]
        assert ranges[-1] == ("policy", f"/runs/cell_scheduler_r1_seed{s}")
    assert checked == [every] * 4                           # (each time, all of them)
    (three_seeds / "allrl_seed1.json").unlink()
    capsys.readouterr()
    assert dl.main([str(three_seeds), "--seed", "1"]) == 1
    assert "no allrl_seed1 among" in capsys.readouterr().out
