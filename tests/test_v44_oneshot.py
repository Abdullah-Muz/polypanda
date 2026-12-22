"""v4.4: a one-shot's last steps before its shot is taken (2026-12-22). The chain takes a run-once
marker per arm and seed, as the place and unload one-shots do; a one-shot that renders its
presentation refuses before its marker where no offscreen renderer can be made. The guards' inputs,
the sets and the simulation are stand-ins: no real set is drawn or read."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v44_ledger as vl
from polypanda.evaluation import v44_oneshot as vo
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
U = "run:runs/cell_unload_v2_r1_seed{}@final"
P = "run:runs/cell_place_v2_r1_seed{}@final"
B = "baseline-zo:run:runs/cell_place_r2_seed{}@final"
SEVEN = {"scripted": ("script", "script", None),
         **{f"learned_seed{s}": (U.format(s), P.format(s), s) for s in (0, 1, 2)},
         **{f"baseline_seed{s}": (U.format(s), B.format(s), s) for s in (0, 1, 2)}}


class Runner:
    record = {"unload": {}, "present": {}, "place": {}}
    started = 0
    die = False

    def __init__(self, *a, **k):
        Runner.started += 1

    def episode(self, ep):
        if Runner.die:
            raise RuntimeError("crashed")
        return {"i": ep["i"], "tester": "TA", "where": "tray", "pocket": 0, "success": True,
                "failure": None, "time_s": 1.0}

    def close(self):
        pass


@pytest.fixture
def chain(monkeypatch, tmp_path):
    """The chain's main() on a stand-in of its set (its header, 2 bare episodes) with every guard
    but the marker's passing; `go(arm, out)` runs one of the seven."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    ev = importlib.import_module("evaluate_chain_v44")
    spec = vs.SETS["chain_final_v1"]
    data = {"name": "chain_final_v1", "n": spec.n, "seed": spec.seed,
            "episodes": [{"i": 0}, {"i": 1}]}
    (tmp_path / "set.json").write_text("{}")
    monkeypatch.setattr(ev.vc, "load_chain_set", lambda p: data)
    monkeypatch.setattr(ev.vc, "ChainRunner", Runner)
    monkeypatch.setattr(ev.vc, "chain_output",
                        lambda rows, *a: {"rows": rows, "summary": {"n": len(rows)}})
    monkeypatch.setattr(ev.vs, "prereg_problems", lambda text: [])
    monkeypatch.setattr(ev.vs, "go_problems", lambda *a: [])
    monkeypatch.setattr(ev, "v42_problems", lambda a: [])
    monkeypatch.setattr(ev, "ledger_problems", lambda a: [])
    monkeypatch.setattr(ev.vr, "under_slot_problems", lambda **k: [])
    monkeypatch.setattr(ev.vo, "renderer_problems", lambda: [])
    monkeypatch.setattr(Runner, "started", 0)
    monkeypatch.setattr(Runner, "die", False)

    def go(arm, out, *more):
        u, p, s = SEVEN[arm]
        return ev.main([str(tmp_path / "set.json"), "--unload", u, "--place", p, "--one-shot",
                        *(["--seed", str(s)] if s is not None else []), "--markers",
                        str(tmp_path / "m"), "--out", str(tmp_path / out), *more])

    return ev, data, go, tmp_path / "m"


def test_each_of_the_seven_chain_runs_runs_once(chain, tmp_path, capsys):
    _, _, go, m = chain
    for arm in SEVEN:
        assert go(arm, f"a/{arm}.json") == 0, arm
    assert sorted(p.name for p in m.iterdir()) == sorted(
        f"chain_final_v1_{arm}.started" for arm in SEVEN)
    text = (m / "chain_final_v1_baseline_seed2.started").read_text()
    assert B.format(2) in text and text.strip().endswith("a/baseline_seed2.json")
    n = Runner.started
    capsys.readouterr()
    for arm in SEVEN:                                       # the same arm and seed, another --out
        assert go(arm, f"b/{arm}.json") == 2, arm
        out = capsys.readouterr().out
        assert "already run once" in out and f"chain_final_v1_{arm}.started" in out
    assert Runner.started == n and not (tmp_path / "b").exists()
    assert go("scripted", "b/s.json", "--seed", "1") == 2   # a seed is no second scripted chain


def test_a_crashed_chain_run_is_not_started_again_by_the_tool(chain, tmp_path):
    _, _, go, m = chain
    Runner.die = True
    with pytest.raises(RuntimeError, match="crashed"):
        go("learned_seed0", "o.json")
    Runner.die = False
    assert go("learned_seed0", "o.json") == 2 and not (tmp_path / "o.json").exists()
    # the user's crash procedure: the marker kept under another name, the same command again
    mk = m / "chain_final_v1_learned_seed0.started"
    mk.rename(f"{mk}.crashed1")
    assert go("learned_seed0", "o.json") == 0


def test_the_chains_marker_comes_after_every_check_and_the_folder(chain, tmp_path, monkeypatch):
    ev, _, go, m = chain
    with monkeypatch.context() as c:
        for mod, name in ((ev, "ledger_problems"), (ev.vr, "under_slot_problems"),
                          (ev.vo, "renderer_problems")):
            c.setattr(mod, name, lambda *a, **k: ["a check refuses"])
            assert go("scripted", "o.json") == 2 and not m.exists(), name
            c.setattr(mod, name, lambda *a, **k: [])
    (tmp_path / "file").write_text("not a folder")
    with pytest.raises(OSError):
        go("scripted", "file/o.json")
    assert not m.exists() and Runner.started == 0

    def taken(path, line):
        assert (tmp_path / "missing" / "nested").is_dir()
        raise FileExistsError

    monkeypatch.setattr(ev.vo, "take_marker", taken)         # another run took it meanwhile
    assert go("scripted", "missing/nested/o.json") == 2 and Runner.started == 0


def test_a_rehearsal_neither_takes_nor_minds_the_chains_marker(chain, tmp_path, monkeypatch):
    ev, data, go, m = chain
    assert go("scripted", "real.json") == 0
    before = {p.name: p.read_text() for p in m.iterdir()}
    data.update(name="REHEARSAL_chain_final_v1", seed=553100, rehearsal=True)
    monkeypatch.setattr(ev.vo, "renderer_problems", lambda: pytest.fail("a real set's check"))
    for out in ("r1.json", "r2.json"):
        assert ev.main([str(tmp_path / "set.json"), "--unload", "script", "--place", "script",
                        "--markers", str(m), "--out", str(tmp_path / out)]) == 0
    assert {p.name: p.read_text() for p in m.iterdir()} == before


def test_the_chains_markers_are_beside_the_other_one_shots(chain):
    ev, *_ = chain
    assert ev.MARKERS == vl.LOGS / "v44" / "oneshots" == \
        importlib.import_module("evaluate_place_v44").MARKERS


# --- the renderer ---------------------------------------------------------------------------------
def test_the_renderer_check(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "disable")               # MuJoCo's own "no renderer"
    bad = vo.renderer_problems()
    assert len(bad) == 1 and "MUJOCO_GL=disable" in bad[0] and "set MUJOCO_GL=egl" in bad[0]
    # a probe that aborts, or hangs, is a refusal here, not the end of this process
    assert "exit -6" in vo.renderer_problems("import os; os.abort()")[0]
    assert "no answer" in vo.renderer_problems("import time; time.sleep(60)", timeout=0.5)[0]


def test_no_display_and_no_mujoco_gl_is_refused(monkeypatch):
    for k in ("MUJOCO_GL", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(k, raising=False)
    assert "MUJOCO_GL=(unset)" in vo.renderer_problems()[0]


def test_egl_passes_where_it_renders(monkeypatch):
    env = {**os.environ, "MUJOCO_GL": "egl"}
    if subprocess.run([sys.executable, "-c", vo.PROBE], env=env, capture_output=True).returncode:
        pytest.skip("no EGL on this machine")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    assert vo.renderer_problems() == []


def test_the_unload_one_shot_refuses_without_a_renderer_before_its_marker(monkeypatch, tmp_path,
                                                                          capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    ev = importlib.import_module("evaluate_unload_final_v44")
    monkeypatch.setattr(ev, "run_problems", lambda *a, **k: [])
    monkeypatch.setattr(ev.vr, "under_slot_problems", lambda **k: [])
    monkeypatch.setattr(ev.vc, "ChainRunner", lambda *a, **k: pytest.fail("the shot was taken"))
    monkeypatch.setenv("MUJOCO_GL", "disable")
    (tmp_path / "set.json").write_text(json.dumps(
        {"set": "unload_final_v2", "name": "unload_final_v2", "episodes": []}))
    assert ev.main([str(tmp_path / "set.json"), "--actor", "script", "--markers",
                    str(tmp_path / "m"), "--out", str(tmp_path / "o" / "o.json")]) == 2
    assert "no offscreen renderer" in capsys.readouterr().out
    assert not (tmp_path / "m").exists() and not (tmp_path / "o").exists()
