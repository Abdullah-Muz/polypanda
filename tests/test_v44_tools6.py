"""v4.4 tools6 (NOT pre-registered): the v4.2 comparator checked byte for byte against
configs/cell_locks.yaml (the open questions' A8), at run time (the place evaluator, the chain
evaluator's baseline arm, the place lock reads) and at read time (v44_gates place-lock,
place-oneshot, baseline). No simulation; stand-in files in tmp dirs."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_place as vp

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(ROOT / "scripts"))


# --- the lock table ------------------------------------------------------------------------------
def test_v42_place_lock_is_cell_locks():
    import yaml
    data = yaml.safe_load((ROOT / "configs" / "cell_locks.yaml").read_text())["place"]
    for s in (0, 1, 2):
        lock = g.v42_place_lock(s)
        assert lock["run"] == f"runs/cell_place_r2_seed{s}" and lock["which"] == "final"
        assert lock["sha256"] == tuple(data["seeds"][s])
    with pytest.raises(ValueError):
        g.v42_place_lock(3)


# --- read time: the gates ------------------------------------------------------------------------
def v42_actor(s, **kw):
    m, n = g.v42_place_lock(s)["sha256"]
    return {"kind": "v42", "which": "final", "training_seed": s, "v42_clamp": "x",
            "model_sha256": m, "vecnormalize_sha256": n, **kw}


def ev(name, n, fail=(), t=5.0, actor=None):
    d = {"summary": {"set": name, "set_digest": "d"},
         "rows": [{"i": i, "success": i not in fail, "time_s": t,
                   "failure": "x" if i in fail else None} for i in range(n)]}
    if actor is not None:
        d["actor"] = actor
    return d


def test_comparator_problems():
    assert g.comparator_problems({"rows": []}, 0, "x") == []          # records no actor
    assert g.comparator_problems({"actor": v42_actor(1)}, 1, "x") == []
    for bad in (dict(kind="v2"), dict(which="best"), dict(training_seed=2),
                dict(v42_clamp=None), dict(model_sha256="0" * 16),
                dict(vecnormalize_sha256="0" * 16)):
        assert g.comparator_problems({"actor": v42_actor(1, **bad)}, 1, "x"), bad
    # seed 0's bytes read as seed 1's comparator
    assert g.comparator_problems({"actor": v42_actor(0, training_seed=None)}, 1, "x")


def test_place_lock_reads_the_comparators_bytes():
    def seed(s, **kw):
        d, o = g.PLACE_DEV[0], g.PLACE_OFF_DEV[0]
        return {"dev": ev(d, 312), "dev_script": ev(d, 312),
                "dev_v42": ev(d, 312, actor=v42_actor(s, **kw)),
                "off": ev(o, 312), "off_script": ev(o, 312)}
    assert g.read_place_lock({s: seed(s) for s in g.SEEDS})["verdict"] == "LOCK"
    r = g.read_place_lock({0: seed(0), 1: seed(1, vecnormalize_sha256="f" * 16), 2: seed(2)})
    assert r["verdict"] == "INCOMPLETE"
    assert [p for p in r["problems"] if "seed 1's dev_v42" in p], r["problems"]
    swapped = g.read_place_lock({0: seed(1), 1: seed(0), 2: seed(2)})
    assert swapped["verdict"] == "INCOMPLETE"


def test_place_oneshot_reads_the_comparators_bytes():
    def seed(s, off_v42=None, **kw):
        f, o = g.PLACE_FINAL[0], g.PLACE_OFF_FINAL[0]
        r = {"final": ev(f, 624), "final_script": ev(f, 624),
             "final_v42": ev(f, 624, actor=v42_actor(s, **kw)),
             "off": ev(o, 624), "off_script": ev(o, 624)}
        if off_v42 is not None:
            r["off_v42"] = ev(o, 624, actor=off_v42)
        return r
    ok = g.read_place_oneshot({s: seed(s, off_v42=v42_actor(s)) for s in g.SEEDS})
    assert ok["verdict"] == "READ" and ok["problems"] == []
    r = g.read_place_oneshot({0: seed(0), 1: seed(1), 2: seed(2, which="best")})
    assert r["verdict"] == "INCOMPLETE"
    r = g.read_place_oneshot({0: seed(0, off_v42=v42_actor(1, training_seed=0)), 1: seed(1),
                              2: seed(2)})
    assert r["verdict"] == "INCOMPLETE" and "seed 0's off_v42" in " ".join(r["problems"])


def chain_arm(s, sha=None, kind="baseline", seed=None, which="final"):
    m, n = sha or g.v42_place_lock(s)["sha256"]
    d = ev(g.CHAIN[0], 1200, fail={5})
    d["actor"] = {"place_kind": kind, "seed": s if seed is None else seed, "learned": False}
    d["envs"] = {"place": {"which": which, "model_sha256": m, "vecnormalize_sha256": n}}
    return d


def test_baseline_arm_is_the_v42_lock():
    sc = {**ev(g.CHAIN[0], 1200), **g.scripted_chain_record()}
    r = g.read_baseline({s: {"arm": chain_arm(s), "scripted": sc} for s in g.SEEDS})
    assert r["verdict"] is None and r["seeds"]["2"]["failures"] == 1
    for bad in (dict(sha=("0" * 16, "1" * 16)), dict(kind="v42"), dict(seed=2),
                dict(which="best")):
        with pytest.raises(ValueError):
            g.read_baseline({0: {"arm": chain_arm(0, **bad), "scripted": sc}})
    with pytest.raises(ValueError):                    # seed 1's bytes as seed 0's arm
        g.read_baseline({0: {"arm": chain_arm(0, sha=g.v42_place_lock(1)["sha256"]),
                             "scripted": sc}})


# --- run time: the files on disk -----------------------------------------------------------------
def stand_ins(tmp_path, monkeypatch, seeds=(0, 1, 2)):
    """Stand-in v4.2 place runs under tmp_path/runs and a lock table (tmp) with their prefixes;
    the working directory tmp_path (the evaluators read runs/ relative to it)."""
    table = {}
    for s in seeds:
        d = tmp_path / "runs" / f"cell_place_r2_seed{s}"
        d.mkdir(parents=True)
        hs = []
        for f in ("final_model.zip", "final_vecnormalize.pkl"):
            (d / f).write_bytes(f"stand-in {s} {f}".encode())
            hs.append(hashlib.sha256((d / f).read_bytes()).hexdigest()[:16])
        table[s] = hs
    locks = tmp_path / "cell_locks.yaml"
    locks.write_text(json.dumps({"place": {"run": "runs/cell_place_r2_seed{seed}@final",
                                           "seeds": table}}))
    monkeypatch.setattr(g, "V42_LOCKS", locks)
    monkeypatch.chdir(tmp_path)
    return tmp_path / "runs"


def test_v42_lock_problems_reads_the_bytes(tmp_path, monkeypatch):
    runs = stand_ins(tmp_path, monkeypatch)
    spec = "run:runs/cell_place_r2_seed1@final"
    assert vp.v42_lock_problems(spec) == []
    assert vp.v42_lock_problems(spec, seed=1) == []
    assert vp.v42_lock_problems("baseline-zo:" + spec, seed=1) == []
    assert vp.v42_lock_problems(spec, seed=2)                         # not the same seed
    assert vp.v42_lock_problems("run:runs/cell_place_r2_seed1@best")  # not the lock's checkpoint
    assert vp.v42_lock_problems("run:runs/cell_place_r2_seed7@final")  # no such locked seed
    assert vp.v42_lock_problems("run:runs/cell_place_r9@final")       # no seed in its name
    assert vp.v42_lock_problems("run:runs/other_seed1@final")         # not the lock's run
    (runs / "cell_place_r2_seed1" / "final_model.zip").write_bytes(b"retrained")
    bad = vp.v42_lock_problems(spec)
    assert len(bad) == 1 and "final_model.zip" in bad[0] and "not the v4.2 lock's" in bad[0]
    (runs / "cell_place_r2_seed1" / "final_model.zip").unlink()
    assert vp.v42_lock_problems(spec) == [f"no {Path('runs/cell_place_r2_seed1/final_model.zip')}"]
    # run_dir: read elsewhere (the lock reads' --runs-dir)
    assert vp.v42_lock_problems("run:runs/cell_place_r2_seed2@final",
                                run_dir=runs / "cell_place_r2_seed2") == []


def test_the_real_comparators_are_the_lock(monkeypatch):
    if not (ROOT / "runs" / "cell_place_r2_seed0" / "final_model.zip").exists():
        pytest.skip("no runs/ in this checkout")
    monkeypatch.chdir(ROOT)
    for s in (0, 1, 2):
        assert vp.v42_lock_problems(f"run:runs/cell_place_r2_seed{s}@final", seed=s) == []


def test_the_place_evaluator_refuses_a_changed_comparator(tmp_path, monkeypatch):
    runs = stand_ins(tmp_path, monkeypatch)
    ep = _script("evaluate_place_v44")

    def ns(actor):
        return argparse.Namespace(actor=actor, v42_clamp="x" if "baseline" not in actor else None,
                                  out=str(tmp_path / "out.json"), one_shot=False, n=0,
                                  go=tmp_path / "GO", ledger=str(tmp_path / "l.jsonl"),
                                  markers=str(tmp_path / "m"))
    data = {"set": "place_dev_v2"}
    spec = "run:runs/cell_place_r2_seed0@final"
    assert not [b for b in ep.problems(data, ns(spec)) if "v4.2 lock" in b]
    (runs / "cell_place_r2_seed0" / "final_vecnormalize.pkl").write_bytes(b"x")
    assert [b for b in ep.problems(data, ns(spec)) if "not the v4.2 lock's" in b]
    # a rehearsal set runs any stand-in (the readers refuse its rows)
    assert not [b for b in ep.problems({"set": "REHEARSAL_place_dev_v2", "rehearsal": True},
                                       ns(spec)) if "v4.2 lock" in b]


def test_the_chain_evaluator_checks_the_baseline_arms_place(tmp_path, monkeypatch):
    runs = stand_ins(tmp_path, monkeypatch)
    ec = _script("evaluate_chain_v44")
    spec = "baseline-zo:run:runs/cell_place_r2_seed1@final"
    assert ec.v42_problems(argparse.Namespace(place=spec, seed=1)) == []
    assert ec.v42_problems(argparse.Namespace(place=spec, seed=None))   # the pairing seed
    assert ec.v42_problems(argparse.Namespace(place=spec, seed=2))      # seed 1's arm as 2's
    assert ec.v42_problems(argparse.Namespace(place="script", seed=None)) == []
    (runs / "cell_place_r2_seed1" / "final_model.zip").write_bytes(b"x")
    assert ec.v42_problems(argparse.Namespace(place=spec, seed=1))


# --- the reported pilot probes (section 3: reported, not gating; section 8) ---------------------
APPROVED_TEXT = "Approved by the user on 2026-12-21 (rehearsal).\n\n# v4.4\n\nBinding.\n"


@pytest.fixture(scope="module")
def lz():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("place_v2_low_z")
    finally:
        sys.path.remove(str(ROOT / "probes"))


@pytest.fixture(scope="module")
def rp():
    return _script("run_place_v2_reported_probes")


def test_the_reported_probes_parameters(lz):
    assert lz.round_seed0(1, "corner") == 782100 and lz.round_seed0(2, "corner") == 782500
    assert lz.round_seed0(3, "corner") == 782800
    assert lz.round_seed0(1, "locked_zo") == lz.round_seed0(1) == 782000   # item 2's episodes
    assert lz.seed_problems(782100, 50, False, 1, "corner") == []
    assert "corner probe runs reset seeds 782100-782149" in \
        lz.seed_problems(782000, 50, False, 1, "corner")[0]
    assert lz.seed_problems(782100, 51, True, 1, "corner")             # at most 50
    assert lz.seed_problems(782000, 100, False, 1, "locked_zo") == []
    m = lz.meta(782100, 50, False, "runs/x@final", probe="corner")
    assert (m["x_mm"], m["z_mm"]) == (-4.0, -3.0)
    assert m["probe"] == "corner" and m["reported_not_gating"] is True
    m0 = lz.meta(782000, 100, False, "runs/x@final")
    assert "probe" not in m0 and "reported_not_gating" not in m0        # item 2's record as before


def test_the_gate_refuses_a_reported_record_as_item_2(lz):
    rows = [{"i": i, "success": True, "realized_mm": [0.0, 0.0, -4.0]} for i in range(100)]
    want = {"which": "final", "deterministic": True, "z_mm": -4.0, "x_mm": 0.0,
            "pad_correction_mm": g.PAD_CORRECTION_MM, "belief_model": "I", "clamp": "x+zo"}
    ok = g.probe_reading("low z", {"meta": lz.meta(782000, 100, False, "r@final"),
                                   "rows": rows}, g.LOW_Z, want)
    assert ok["holds"] and ok["problems"] == []
    # the locked place under Zo runs item 2's own seeds, u and clamp axes: refused by its mark
    rec = {"meta": lz.meta(782000, 100, False, "r@final", probe="locked_zo"), "rows": rows}
    r = g.probe_reading("low z", rec, g.LOW_Z, want)
    assert not r["holds"] and "a reported probe's record" in " ".join(r["problems"])


def test_the_corner_moves_the_hand_off_by_its_own_u(lz):
    from polypanda.control.sensing import InHand
    from polypanda.simulation.panda import TCP_OFFSET
    # the module 0.9 mm along x off where its weld holds it (as the pool's usual hand-offs)
    h = {"rel_pos": [0.0003 - 0.0009, 0.00002, TCP_OFFSET - 0.0010],
         "weld": [0.0, 0.0, 0.0, 0.0003, 0.00002, TCP_OFFSET - 0.0010, 1.0, 0.0, 0.0, 0.0, 5.0],
         "belief_offset": [0.0002, 0.00001, -0.0012], "belief_rib": 0.0}
    p = lz.PROBES["corner"]
    moved, handed = lz.handed_handoff(h, lambda b: InHand(np.asarray(b.offset), b.rib),
                                      (p["x_mm"], p["z_mm"]))
    assert np.allclose(moved["belief_offset"], [0.0002 - 0.004, 0.0, -0.0012 - 0.003])
    assert moved["weld"][3] == pytest.approx(0.0002 - 0.004)    # the weld at the corner's x
    assert moved["rel_pos"][0] == pytest.approx(0.0002 - 0.004 - 0.0009)   # its own correction
    assert moved["rel_pos"][2] - TCP_OFFSET == pytest.approx(-0.0042)
    assert handed["belief_offset"] == pytest.approx(moved["belief_offset"])


def test_the_probe_cli_refusals(lz, tmp_path, capsys):
    o = str(tmp_path / "o.json")
    assert lz.main(["runs/x", "--probe", "locked_zo", "--out", o]) == 2          # no --locked
    assert lz.main(["runs/x", "--locked", "run:runs/cell_place_r2_seed0@final", "--out", o]) == 2
    cand = tmp_path / "prereg.md"
    cand.write_text("# v4.4\n\n> **CANDIDATE for the user's approval**\n")
    capsys.readouterr()
    assert lz.main(["runs/cell_place_v2_r1_seed0", "--probe", "corner", "--prereg", str(cand),
                    "--out", o]) == 2
    out = capsys.readouterr().out
    assert "spends its seeds for cell_place_v2_r1_pilot_seed0 only" in out
    assert lz.main(["runs/cell_place_v2_r1_pilot_seed0", "--probe", "locked_zo", "--locked",
                    "run:runs/elsewhere_seed0@final", "--prereg", str(cand), "--out", o]) == 2
    assert "not the v4.2 place lock's run" in capsys.readouterr().out
    assert not Path(o).exists()


def test_the_reported_runner_plans_section_3s_probes(rp, tmp_path):
    run = tmp_path / "cell_place_v2_r1_pilot_seed0"
    a = {s["name"]: s["args"] for s in rp.plan(run, 1)}
    assert list(a) == ["corner", "locked_zo_seed0", "locked_zo_seed1", "locked_zo_seed2",
                       "flipped_stochastic_rows", "other_bin_rows", "fresh_rows"]
    assert a["corner"] == ["probes/place_v2_low_z.py", str(run), "--probe", "corner"]
    assert a["locked_zo_seed2"][-2:] == ["--locked", "run:runs/cell_place_r2_seed2@final"]
    assert a["flipped_stochastic_rows"][2:] == ["final", "--n", "24", "--seed0", "782150",
                                                "--where", "fail_bin", "--flipped", "yes",
                                                "--stochastic"]
    assert a["other_bin_rows"][-4:] == ["--where", "fail_bin", "--flipped", "no"]
    assert a["fresh_rows"][2:] == ["final", "--n", "100", "--seed0", "782200"]
    a2 = {s["name"]: s["args"] for s in rp.plan(run, 2, locked_seeds=(1,))}
    assert list(a2)[:2] == ["corner", "locked_zo_seed1"] and a2["corner"][-2:] == ["--round", "2"]
    assert "782600" in a2["fresh_rows"] and "782550" in a2["other_bin_rows"]
    assert rp.seed_problems(1) == rp.seed_problems(2) == rp.seed_problems(3) == []
    m = rp.wrap_meta(run, 1, "flipped_stochastic")
    assert "deterministic=false" in m and "reported_not_gating=true" in m and "seed0=782150" in m


def _repo(tmp_path, monkeypatch):
    """A throwaway checkout with round 1's env committed, the GO line, stand-in v4.2 runs (and a
    tmp lock table of their prefixes) and the pilot's run dir."""
    import shutil
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        p1 = importlib.import_module("test_place_v2_launch")
    finally:
        sys.path.remove(str(ROOT / "tests"))
    from polypanda.training import place_v2_round as pv
    repo = tmp_path / "root"
    (repo / "configs").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "cell_place_v2_TEMPLATE.yaml", repo / pv.ENV)
    p1._git(tmp_path, "init", "-q", "-b", "rehearsal", str(repo))
    p1._git(repo, "config", "user.email", "rehearsal@example.invalid")
    p1._git(repo, "config", "user.name", "rehearsal")
    head = p1._commit(repo, "rehearsal")
    go = tmp_path / "GO_PLACE_V2_R1"
    go.write_text(f"prereg {head}\npilot {head}\n")
    table = {}
    for s in (0, 1, 2):
        d = repo / "runs" / f"cell_place_r2_seed{s}"
        d.mkdir(parents=True)
        hs = []
        for f in ("final_model.zip", "final_vecnormalize.pkl"):
            (d / f).write_bytes(f"v42 {s} {f}".encode())
            hs.append(hashlib.sha256((d / f).read_bytes()).hexdigest()[:16])
        table[s] = hs
    locks = tmp_path / "cell_locks.yaml"
    locks.write_text(json.dumps({"place": {"run": "runs/cell_place_r2_seed{seed}@final",
                                           "seeds": table}}))
    monkeypatch.setattr(g, "V42_LOCKS", locks)
    run = repo / "runs" / "cell_place_v2_r1_pilot_seed0"
    run.mkdir()
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    (run / "env_config.yaml").write_text((repo / pv.ENV).read_text())
    return {"repo": repo, "go": go, "run": run, "out": tmp_path / "out"}


def _rns(r, **kw):
    return argparse.Namespace(**{"run": str(r["run"]), "round": 1, "out_dir": str(r["out"]),
                                 "go": str(r["go"]), "locked_seeds": [0, 1, 2], "resume": False,
                                 "nice": 19, "dry_run": False, **kw})


def test_the_reported_runner_refuses_before_any_physics(rp, tmp_path, monkeypatch):
    r = _repo(tmp_path, monkeypatch)
    a = _rns(r)
    assert rp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=0) == []
    assert any("Approved by the user" in b
               for b in rp.preflight(a, text="# a CANDIDATE\n", root=r["repo"], jobs=0))
    assert any("at most 2" in b
               for b in rp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=2))
    assert any("--locked-seeds" in b for b in rp.preflight(_rns(r, locked_seeds=[3]),
                                                           text=APPROVED_TEXT, root=r["repo"],
                                                           jobs=0))
    (r["repo"] / "runs" / "cell_place_r2_seed1" / "final_model.zip").write_bytes(b"retrained")
    bad = rp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=0)
    assert len(bad) == 1 and "the locked v4.2 place seed 1" in bad[0], bad
    assert rp.preflight(_rns(r, locked_seeds=[0, 2]), text=APPROVED_TEXT, root=r["repo"],
                        jobs=0) == []
    r["go"].write_text("prereg x\n")
    assert any("no line 'pilot" in b
               for b in rp.preflight(_rns(r, locked_seeds=[0]), text=APPROVED_TEXT,
                                     root=r["repo"], jobs=0))
    other = r["run"].parent / "cell_place_v2_r1_seed0"
    other.mkdir()
    assert any("for cell_place_v2_r1_pilot_seed0 only" in b
               for b in rp.preflight(_rns(r, run=str(other), locked_seeds=[0]),
                                     text=APPROVED_TEXT, root=r["repo"], jobs=0))


def _stand_in_runner(lz, calls, touch=None):
    def runner(cmd, log, env):
        out = Path(cmd[cmd.index("--out") + 1])
        calls.append(cmd)
        if "probes/place_v2_low_z.py" in cmd:
            probe = cmd[cmd.index("--probe") + 1]
            p = lz.PROBES[probe]
            s0 = 782100 if probe == "corner" else 782000
            rows = [{"i": i, "success": i != 3, "failure": None if i != 3 else "not_seated",
                     "where": "pass_tray",
                     "realized_mm": [p["x_mm"], 0.0, p["z_mm"]]} for i in range(p["n"])]
            out.write_text(json.dumps({"meta": lz.meta(s0, p["n"], False, "r@final",
                                                       probe=probe), "rows": rows}))
        else:
            n = int(cmd[cmd.index("--n") + 1])
            out.write_text(json.dumps([{"i": i, "where": "fail_bin", "success": True,
                                        "failure": None} for i in range(n)]))
        if touch is not None:
            touch.write_bytes(b"changed")
        log.write_text("stand-in\n")
        return 0
    return runner


def test_the_reported_runner_with_a_stand_in(rp, lz, tmp_path, monkeypatch):
    r = _repo(tmp_path, monkeypatch)
    calls = []
    res = rp.run_all(_rns(r), runner=_stand_in_runner(lz, calls), root=r["repo"])
    assert res["problems"] == [] and len(calls) == 7
    assert all(c[:3] == ["nice", "-n", "19"] for c in calls)
    s = json.loads((r["out"] / "summary.json").read_text())
    assert "No verdict" in s["what"] and "verdict" not in s
    assert s["probes"]["corner"]["success"] == "49/50"
    assert s["probes"]["corner"]["failures"] == {"not_seated": 1}
    assert s["probes"]["locked_zo_seed1"]["realized_by_sign"]["z"]["negative"] == 100
    assert s["probes"]["fresh"]["success"] == "100/100"
    w = json.loads((r["out"] / "flipped_stochastic.json").read_text())
    assert w["meta"]["deterministic"] is False and w["meta"]["reported_not_gating"] is True
    assert w["meta"]["seed0"] == 782150 and w["meta"]["n"] == 24
    assert json.loads((r["out"] / "other_bin.json").read_text())["meta"]["flipped"] is False
    # written once; --resume keeps every finished step
    assert any("written once" in b for b in rp.preflight(_rns(r), text=APPROVED_TEXT,
                                                         root=r["repo"], jobs=0))
    (r["out"] / "summary.json").unlink()
    (r["out"] / "fresh_rows.json").unlink()
    (r["out"] / "fresh.json").unlink()
    calls.clear()
    res = rp.run_all(_rns(r, resume=True), runner=_stand_in_runner(lz, calls), root=r["repo"])
    assert len(calls) == 1 and "--seed0" in calls[0] and "782200" in calls[0]
    assert res["steps"]["corner"] == "kept (finished before)"


def test_the_reported_runner_marks_a_changed_checkpoint(rp, lz, tmp_path, monkeypatch):
    r = _repo(tmp_path, monkeypatch)
    calls = []
    res = rp.run_all(_rns(r, locked_seeds=[0]),
                     runner=_stand_in_runner(lz, calls, touch=r["run"] / "final_model.zip"),
                     root=r["repo"])
    assert not res["consistency"]["checkpoint_unchanged"]
    assert "checkpoint changed" in res["summary"]["warning"]


def test_the_reported_runner_main_prints_its_plan(rp, tmp_path, capsys):
    rc = rp.main(["--run", str(tmp_path / "cell_place_v2_r1_pilot_seed0"), "--out-dir",
                  str(tmp_path / "o"), "--go", str(tmp_path / "GO"), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSE:" in out
    assert "step: corner" in out and "step: locked_zo_seed2" in out and "step: fresh_rows" in out
    assert "then: v44_gates wrap seed0=782150 n=24" in out


# --- B2's hook: round 2's window from a quantile rule of the user's parameters ------------------
def _source(tmp_path, name="dev.json", present=True):
    rows = []
    for i in range(100):
        r = {"i": i, "success": i != 0, "height_mm": -3.0 + 0.05 * i,
             "offset_mm": (-1) ** i * 0.03 * i}
        if present:
            r["present"] = {"success": i != 99}
        rows.append(r)
    p = tmp_path / name
    p.write_text(json.dumps({"rows": rows}))
    return p


def test_the_b2_hook_proposes_and_writes_nothing(tmp_path, capsys):
    from polypanda.training import unload_v2_later as ul
    p = _source(tmp_path)
    res = ul.propose_window([str(p)], low_q=5, pad_q=95)
    h = np.percentile([-3.0 + 0.05 * i for i in range(1, 100)], 5)
    o = np.percentile([0.03 * i for i in range(1, 100)], 95)
    assert res["grip_low_mm"] == np.floor(h / 0.5) * 0.5           # floored (toward -inf)
    assert res["grip_pad_mm"] == np.ceil(o / 0.5) * 0.5            # ceiled
    assert res["grip_low_mm"] == -3.0 and res["grip_pad_mm"] == 3.0
    assert res["n"] == {"height": 99, "offset": 99}                 # successful rows only
    assert res["files"][0]["sha256"] == ul.sha256_of(p) and "p5" in res["rule_text"]
    pres = ul.propose_window([str(p)], low_q=5, pad_q=95, presented_only=True)
    assert pres["n"]["height"] == 98 and "presented" in pres["rule_text"]
    # never below the window's lower edge today (-5 mm), and the parameters are the caller's
    assert ul.propose_window([str(p)], low_q=0, pad_q=50, low_min=-2.5)["grip_low_mm"] == -2.5
    assert ul.propose_window([str(p)], low_q=50, pad_q=50, grid=1.0)["grip_low_mm"] == -1.0
    with pytest.raises(ValueError):
        ul.propose_window([str(_source(tmp_path, "np.json", present=False))], low_q=5, pad_q=95,
                          presented_only=True)
    with pytest.raises(ValueError):
        ul.propose_window([str(p)], low_q=105, pad_q=95)
    before = sorted(x.name for x in tmp_path.iterdir())
    assert ul.main(["propose", str(p), "--low-q", "5", "--pad-q", "95"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["PROPOSED"].startswith("a hook for the user's choice B2")
    assert sorted(x.name for x in tmp_path.iterdir()) == before     # nothing written
    assert ul.main(["propose", str(p), "--low-q", "5", "--pad-q", "101"]) == 1
