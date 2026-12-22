"""v4.4 tooling (v44-tools9; NOT pre-registered): the bias check's guard and runner (section 2;
runbook step 1, G1): polypanda.evaluation.v44_bias, probes/replay_bias_check.py's guard and its
one draw for both envs, v44_gates' same-episodes check, scripts/run_v44_bias_check.py. Nothing is
simulated: the envs and the probe are stand-ins, the checks made-up summaries; the GO files, the
ledgers and the approved text are temporary files."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v44_bias as vb
from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_ledger as vl

ROOT = Path(__file__).resolve().parents[1]
HEAD = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                      text=True).stdout.strip()
APPROVED = "Approved by the user on 2026-12-20.\n\n# v4.4 pre-registration\n\nThe text.\n"
CANDIDATE = "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n"


def _import(where: str, name: str):
    sys.path.insert(0, str(ROOT / where))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(ROOT / where))


@pytest.fixture(scope="module")
def rbc():
    return _import("probes", "replay_bias_check")


@pytest.fixture(scope="module")
def rb():
    return _import("scripts", "run_v44_bias_check")


@pytest.fixture
def go(tmp_path):
    p = tmp_path / "GO_V44"
    p.write_text(f"draw {HEAD}\nbias {HEAD}\n")
    return p


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "ledger.jsonl"


def good(**kw) -> dict:
    """Section 2's parameters, as v44_bias.params_problems takes them."""
    p = dict(seed=780000, n=20, pad_correction_mm=-0.8, envs=["place", "script"],
             cells=[list(c) for c in vg.BIAS_CELLS], median_tol_mm=0.3, spread_tol_mm=0.75,
             env_config="configs/cell_place_r2.yaml")
    return {**p, **kw}


def probe_args(tmp_path, go, ledger, **kw) -> argparse.Namespace:
    p = good(**kw)
    p["cells"] = [tuple(c) for c in p["cells"]]
    return argparse.Namespace(**p, go=str(go), ledger=str(ledger),
                              out=str(tmp_path / "out.json"))


def fake_check(rbc, k: int, off_x: float = 0.0, **extra) -> dict:
    """Check k as the probe writes it: both envs, six cells, 20 episodes (the same in each), the
    residual off_x along x in every cell."""
    seed = vb.seed0_of(k)
    rows = [{"env": env, "i": i, "reset_seed": seed + i, "where": "pass_tray",
             "tester": "TABC"[i % 3], "handoff_i": 100 + i, "u_mm": [ux, 0.0, uz],
             "realized_mm": [ux + off_x + 0.02 * (i - 10) / 10, 0.01, uz - 0.01]}
            for env in ("place", "script") for ux, uz in rbc.CELLS for i in range(20)]
    return {"seed": seed, "n": 20, "envs": ["place", "script"],
            "cells": [list(c) for c in rbc.CELLS], "pad_correction_mm": vg.bias_pad_correction(k),
            "env_config": "configs/cell_place_r2.yaml", "draw_env": "place", "rows": rows,
            "summary": rbc.summarize(rows), **extra}


# --- v44_bias ------------------------------------------------------------------------------------
def test_the_blocks_of_section_2():
    assert [vb.seed0_of(k) for k in (0, 1, 9)] == [780000, 780020, 780180]
    assert vb.seed0_of(9) + vb.N - 1 == 780199 and vb.CHECKS == 10
    with pytest.raises(ValueError):
        vb.seed0_of(10)
    assert vb.index_of(780040) == 2 and vb.index_of(780000) == 0
    for s in (780005, 780200, 779980, None, "780000", True):
        assert vb.index_of(s) is None
    assert vb.is_real(780190, 20) and vb.is_real(779990, 20)
    assert not vb.is_real(551000, 20) and not vb.is_real(780200, 5)


def test_params_are_section_2s_whole():
    assert vb.params_problems(**good()) == []
    assert vb.params_problems(**good(cells=list(reversed(vg.BIAS_CELLS)))) == []
    for kw in ({"seed": 780010}, {"n": 19}, {"pad_correction_mm": 0.0},
               {"pad_correction_mm": "weld"},
               {"envs": ["place"]}, {"cells": [list(c) for c in vg.BIAS_CELLS[:5]]},
               {"median_tol_mm": 0.5}, {"spread_tol_mm": 1.0},
               {"env_config": "configs/cell_place_r1.yaml"}, {"cells": None}):
        assert len(vb.params_problems(**good(**kw))) == 1, kw


def test_each_check_takes_its_own_correction():
    """Section 2: the correction is fixed after a failed check. Check 0 ran -0.8 mm (R2's
    constant) and failed; every later check runs each hand-off's own ("weld")."""
    assert vg.BIAS_PAD_CORRECTIONS == (-0.8,) and vg.PAD_CORRECTION_MM == "weld"
    assert vg.bias_pad_correction(0) == -0.8
    assert [vg.bias_pad_correction(k) for k in range(1, 10)] == ["weld"] * 9
    assert vb.params_problems(**good(seed=780020, pad_correction_mm="weld")) == []
    for c in (-0.8, -0.63, 0.0):
        assert len(vb.params_problems(**good(seed=780020, pad_correction_mm=c))) == 1, c


def test_the_ledger_order(tmp_path):
    assert vb.ledger_problems([], 0) == []
    assert "not the ledger's next" in vb.ledger_problems([], 1)[0]
    fail = {"kind": "bias", "verdict": "FAIL_FIX_AND_RECHECK"}
    assert vb.ledger_problems([fail], 1) == []
    assert vb.ledger_problems([fail], 0) and vb.ledger_problems([fail], 2)
    assert "already passed" in vb.ledger_problems([{"kind": "bias", "verdict": "PASS"}], 1)[0]
    user = [fail] * 9 + [{"kind": "bias", "verdict": "TO_THE_USER"}]
    assert "to the user" in vb.ledger_problems(user, 9)[0]


# --- the probe's guard ---------------------------------------------------------------------------
def test_a_real_check_needs_the_text_the_go_and_its_turn(rbc, tmp_path, go, ledger):
    a = probe_args(tmp_path, go, ledger)
    assert rbc.real_problems(a, APPROVED) == []
    assert any("no GO file" in b for b in rbc.real_problems(
        probe_args(tmp_path, tmp_path / "none", ledger), APPROVED))
    other = tmp_path / "GO_other"
    other.write_text(f"draw {HEAD}\n")
    assert any("'bias" in b for b in rbc.real_problems(probe_args(tmp_path, other, ledger),
                                                       APPROVED))
    assert any("CANDIDATE" in b for b in rbc.real_problems(a, CANDIDATE))
    assert any("no docs/" in b for b in rbc.real_problems(a, ""))
    assert any("[[FOR THE USER" not in b and "marker" in b
               for b in rbc.real_problems(a, APPROVED + "[[FOR THE USER: x]]\n"))
    assert any("pad correction" in b for b in rbc.real_problems(
        probe_args(tmp_path, go, ledger, pad_correction_mm=0.0), APPROVED))
    assert any("780000 + 20k" in b for b in rbc.real_problems(
        probe_args(tmp_path, go, ledger, seed=780010), APPROVED))
    # its turn: the second block only after the first's reading is recorded
    assert any("not the ledger's next" in b for b in rbc.real_problems(
        probe_args(tmp_path, go, ledger, seed=780020), APPROVED))
    ledger.write_text(json.dumps({"kind": "bias", "verdict": "FAIL_FIX_AND_RECHECK"}) + "\n")
    assert rbc.real_problems(probe_args(tmp_path, go, ledger, seed=780020,
                                        pad_correction_mm="weld"), APPROVED) == []
    assert any("pad correction" in b for b in rbc.real_problems(
        probe_args(tmp_path, go, ledger, seed=780020), APPROVED))      # -0.8 was check 0's
    assert rbc.real_problems(a, APPROVED)                       # 780000 is spent


def test_a_rehearsal_needs_nothing_and_other_reserved_seeds_are_refused(rbc, tmp_path, ledger):
    a = probe_args(tmp_path, tmp_path / "none", ledger, seed=551000, pad_correction_mm=0.0,
                   envs=["place"])
    assert rbc.real_problems(a, CANDIDATE) == []
    for seed in (782000, 790000, 730000, 20261290, 780260):
        with pytest.raises(SystemExit):
            rbc.check_seed(seed, 20)
    rbc.check_seed(780180, 20)
    with pytest.raises(SystemExit):
        rbc.check_seed(780190, 20)                              # runs into 780200


def test_the_probe_refuses_before_any_physics(rbc, tmp_path, monkeypatch, ledger):
    def boom(*a, **k):
        raise AssertionError("no physics on a refused check")
    monkeypatch.setattr(rbc, "run", boom)
    out = tmp_path / "check0.json"
    rc = rbc.main(["--seed", "780000", "--out", str(out), "--go", str(tmp_path / "none"),
                   "--ledger", str(ledger)])
    assert rc == 2 and not out.exists()
    assert rbc.PAD_CORRECTION_MM == vg.PAD_CORRECTION_MM == "weld"


class StubEnv:
    """A CellPlaceEnv stand-in whose draw depends on its config, as the two envs' target weights
    make the real draws differ."""
    made: list = []

    def __init__(self, cfg):
        self.cfg = cfg
        StubEnv.made.append(self)
        self.draws, self.resets = 0, []

    def draw_episode(self, rng):
        self.draws += 1
        x = int(rng.integers(1_000_000)) + (0 if self.cfg == "place" else 7)
        return {"target": {"where": f"{self.cfg}:{x}"},
                "handoff": {"i": x, "tester": "TB"}}

    def close(self):
        pass


def test_one_draw_the_same_episodes_in_every_cell_and_env(rbc, tmp_path, monkeypatch, ledger):
    StubEnv.made = []
    monkeypatch.setattr(rbc, "env_config", lambda which, path: which)
    monkeypatch.setattr(rbc.pgr, "moved_handoff", lambda h, u, m, c: {**h, "u": list(u), "c": c})

    def realized(env, e, seed):
        env.resets.append((e["target"]["where"], e["handoff"]["i"], e["handoff"]["u"], seed))
        return [e["handoff"]["u"][0], 0.0, e["handoff"]["u"][2]]
    monkeypatch.setattr(rbc, "realized", realized)
    a = probe_args(tmp_path, tmp_path / "none", ledger, seed=551000, n=4)
    res = rbc.run(a, make_env=StubEnv)
    drew = [e for e in StubEnv.made if e.draws]
    assert len(drew) == 1 and drew[0].cfg == "place" and drew[0].draws == 4
    assert {e.cfg for e in StubEnv.made if e.resets} == {"place", "script"}
    eps = [(e["where"], e["handoff_i"]) for e in res["episodes"]]
    for env in (e for e in StubEnv.made if e.resets):
        assert len(env.resets) == 4 * 6
        assert sorted({(w, i) for w, i, _, _ in env.resets}) == sorted(eps)
    assert all(w.startswith("place:") for w, _ in eps)
    assert len(res["rows"]) == 2 * 6 * 4 and vg.bias_episode_problems(res["rows"]) == []
    assert res["rehearsal"] is True and res["draw_env"] == "place"
    assert res["pad_correction_mm"] == -0.8 and res["summary"]["pass"] is True
    # the old way (each env its own draw) is what the gate now refuses
    old = [dict(r, where="script:9", handoff_i=9) if r["env"] == "script" and r["i"] == 2 else r
           for r in res["rows"]]
    assert "episodes [2] differ" in vg.bias_episode_problems(old)[0]


# --- the gate ------------------------------------------------------------------------------------
def test_the_gate_reads_the_same_episodes_and_no_rehearsal(rbc):
    assert vg.read_bias_check([fake_check(rbc, 0)])["verdict"] == "PASS"
    c = fake_check(rbc, 0)
    c["rows"][-1]["handoff_i"] = 7                            # one script row, another hand-off
    r = vg.read_bias_check([c])
    assert r["verdict"] == "INCOMPLETE" and "differ" in r["problems"][0]
    r = vg.read_bias_check([fake_check(rbc, 0, rehearsal=True)])
    assert r["verdict"] == "INCOMPLETE" and "rehearsal" in r["problems"][0]
    r = vg.read_bias_check([fake_check(rbc, 0, off_x=0.8), fake_check(rbc, 1)])
    assert r["verdict"] == "PASS" and r["checks"][0]["pass"] is False


# --- the runner ----------------------------------------------------------------------------------
def runner_args(tmp_path, go, ledger, **kw) -> argparse.Namespace:
    a = dict(out_dir=str(tmp_path / "bias"), readings=str(tmp_path / "readings"), nice=19,
             go=str(go), ledger=str(ledger), resume=False, dry_run=False)
    return argparse.Namespace(**{**a, **kw})


def stand_in(rbc, k, calls, **kw):
    """A runner that writes check k as the probe would (or nothing, `none`)."""
    none = kw.pop("none", False)

    def runner(cmd, log, env):
        calls.append(cmd)
        Path(log).write_text("stand-in\n")
        if not none:
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(fake_check(rbc, k, **kw)))
        return 0
    return runner


def record(reading: Path, ledger: Path) -> None:
    assert vl.main(["record", "--kind", "bias", "--reading", str(reading),
                    "--ledger", str(ledger)]) == 0


def test_the_runner_runs_check_0_reads_it_and_prints_the_record(rb, rbc, tmp_path, go, ledger):
    a = runner_args(tmp_path, go, ledger)
    k, bad = rb.preflight(a, text=APPROVED, jobs=0)
    assert (k, bad) == (0, [])
    calls: list = []
    res = rb.run_all(a, k, runner=stand_in(rbc, 0, calls))
    cmd = calls[0]
    assert cmd[:3] == ["nice", "-n", "19"] and cmd[4] == "probes/replay_bias_check.py"
    assert cmd[cmd.index("--seed") + 1] == "780000" and cmd[cmd.index("--n") + 1] == "20"
    assert cmd[cmd.index("--pad-correction-mm") + 1] == "-0.8"
    assert res["reading"]["verdict"] == "PASS" and res["problems"] == []
    P = rb.paths(a, 0)
    assert json.loads(P["spec"].read_text()) == {"checks": [str(P["check"].resolve())]}
    assert res["reading"]["inputs_sha256"] == {str(P["check"].resolve()): vb.sha16(P["check"])}
    assert "--kind bias --reading" in rb.record_cmd(a, 0)
    record(P["reading"], ledger)
    k, bad = rb.preflight(a, text=APPROVED, jobs=0)
    assert any("already passed" in b for b in bad)


def test_the_probe_takes_the_runners_command_as_section_2s(rb, rbc, tmp_path, go, ledger,
                                                          monkeypatch):
    seen = {}

    def capture(a, text=None):
        seen["a"] = a
        return ["stop here"]
    monkeypatch.setattr(rbc, "real_problems", capture)
    cmd = rb.probe_cmd(runner_args(tmp_path, go, ledger), 3)
    assert rbc.main(cmd[cmd.index("probes/replay_bias_check.py") + 1:]) == 2
    a = seen["a"]
    assert vb.params_problems(seed=a.seed, n=a.n, pad_correction_mm=a.pad_correction_mm,
                              envs=a.envs, cells=a.cells, median_tol_mm=a.median_tol_mm,
                              spread_tol_mm=a.spread_tol_mm, env_config=a.env_config) == []
    assert a.seed == 780060 and a.go == str(go) and a.ledger == str(ledger)
    assert a.pad_correction_mm == "weld" and cmd[cmd.index("--pad-correction-mm") + 1] == "weld"


def test_a_recheck_reads_every_check_so_far(rb, rbc, tmp_path, go, ledger):
    a = runner_args(tmp_path, go, ledger)
    res = rb.run_all(a, 0, runner=stand_in(rbc, 0, [], off_x=0.8))
    r = res["reading"]
    assert r["verdict"] == "FAIL_FIX_AND_RECHECK" and r["next_seed"] == 780020
    record(rb.paths(a, 0)["reading"], ledger)
    k, bad = rb.preflight(a, text=APPROVED, jobs=1)
    assert (k, bad) == (1, [])
    calls: list = []
    res = rb.run_all(a, 1, runner=stand_in(rbc, 1, calls))
    assert calls[0][calls[0].index("--seed") + 1] == "780020"
    assert res["reading"]["verdict"] == "PASS"
    assert [c["seed"] for c in res["reading"]["checks"]] == [780000, 780020]
    spec = json.loads(rb.paths(a, 1)["spec"].read_text())["checks"]
    assert [Path(p).name for p in spec] == ["check0.json", "check1.json"]


def test_the_runner_refuses(rb, rbc, tmp_path, go, ledger):
    a = runner_args(tmp_path, go, ledger)
    assert any("2 jobs running" in b for b in rb.preflight(a, text=APPROVED, jobs=2)[1])
    assert any("cannot be counted" in b for b in rb.preflight(a, text=APPROVED, jobs=None)[1])
    assert any("CANDIDATE" in b for b in rb.preflight(a, text=CANDIDATE, jobs=0)[1])
    assert any("no GO file" in b for b in rb.preflight(
        runner_args(tmp_path, tmp_path / "none", ledger), text=APPROVED, jobs=0)[1])
    # an output there already: never rerun; --resume reads it (no job slot needed to read)
    P = rb.paths(a, 0)
    P["check"].parent.mkdir(parents=True)
    P["check"].write_text(json.dumps(fake_check(rbc, 0)))
    assert any("never rerun" in b for b in rb.preflight(a, text=APPROVED, jobs=0)[1])
    ra = runner_args(tmp_path, go, ledger, resume=True)
    assert rb.preflight(ra, text=APPROVED, jobs=5) == (0, [])
    res = rb.run_all(ra, 0, runner=lambda *x: pytest.fail("the probe is not rerun"))
    assert res["probe"] == "kept (finished before)" and res["reading"]["verdict"] == "PASS"
    assert any("written once" in b for b in rb.preflight(ra, text=APPROVED, jobs=0)[1])


def test_a_changed_earlier_check_is_refused(rb, rbc, tmp_path, go, ledger):
    a = runner_args(tmp_path, go, ledger)
    rb.run_all(a, 0, runner=stand_in(rbc, 0, [], off_x=0.8))
    record(rb.paths(a, 0)["reading"], ledger)
    c0 = rb.paths(a, 0)["check"]
    c0.write_text(c0.read_text() + " ")
    assert any("changed since its reading read it" in b
               for b in rb.preflight(a, text=APPROVED, jobs=0)[1])
    c0.unlink()
    assert any("no " in b and "check 0" in b for b in rb.preflight(a, text=APPROVED, jobs=0)[1])


def test_a_crashed_probe_and_a_wrong_output(rb, rbc, tmp_path, go, ledger):
    a = runner_args(tmp_path, go, ledger)
    res = rb.run_all(a, 0, runner=stand_in(rbc, 0, [], none=True))
    assert res["reading"] is None and "--resume" in res["problems"][0]
    assert any("crashed" in b for b in rb.preflight(a, text=APPROVED, jobs=0)[1])
    ra = runner_args(tmp_path, go, ledger, resume=True)
    assert rb.preflight(ra, text=APPROVED, jobs=0) == (0, [])
    # an output that is not section 2's check 0 is not read, and no reading is written
    res = rb.run_all(ra, 0, runner=stand_in(rbc, 0, [], pad_correction_mm=0.0))
    assert res["reading"] is None and "pad correction" in res["problems"][0]
    assert not rb.paths(a, 0)["reading"].exists() and not rb.paths(a, 0)["spec"].exists()
    bad = vb.output_problems(fake_check(rbc, 0, rehearsal=True), 0)
    assert any("rehearsal" in b for b in bad)
    assert any("check 1's seeds" in b for b in vb.output_problems(fake_check(rbc, 0), 1))


def test_dry_run_and_main(rb, tmp_path, go, ledger, monkeypatch, capsys):
    monkeypatch.setattr(rb, "jobs_now", lambda root=None: 0)
    monkeypatch.setattr("polypanda.evaluation.v44_place.prereg_at_head", lambda root=None: APPROVED)
    argv = ["--out-dir", str(tmp_path / "bias"), "--readings", str(tmp_path / "r"), "--go",
            str(go), "--ledger", str(ledger)]
    assert rb.main([*argv, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "reset seeds 780000-780019" in out and "DRY RUN" in out
    assert not (tmp_path / "bias").exists()
    monkeypatch.setattr("polypanda.evaluation.v44_place.prereg_at_head",
                        lambda root=None: CANDIDATE)
    assert rb.main([*argv, "--dry-run"]) == 2
    assert "REFUSE" in capsys.readouterr().out
