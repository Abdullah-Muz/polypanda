"""v4.4: a tool's first real run. Every run tool that saves as it goes makes its output's folder
before the first save, and a one-shot evaluator before its run-once marker, so a missing folder
(2026-12-22: results/v4/v44/ did not exist, and both readings died at their first partial save)
never ends a run, least of all a one-shot. No physics: the simulation, the guards' inputs and the
slot are stand-ins, and the outputs go to a nested folder that does not exist."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import pytest

from polypanda.evaluation import v44_gates as vg

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tool(monkeypatch):
    for d in ("probes", "scripts"):
        monkeypatch.syspath_prepend(str(ROOT / d))
    return importlib.import_module


@pytest.fixture
def out(tmp_path):
    return tmp_path / "missing" / "nested" / "out.json"


class Env:
    def close(self):
        pass


class Runner:
    """v44_chain.ChainRunner's stand-in."""
    record = {"unload": {}, "present": {}, "place": {}}

    def __init__(self, *a, **k):
        pass

    def episode(self, ep):
        return {"i": ep["i"], "tester": "TA", "where": "tray", "pocket": 0, "success": True,
                "failure": None, "time_s": 1.0}

    def close(self):
        pass


def saves(monkeypatch, out: Path) -> list[bool]:
    """Whether each partial save found its folder (the save itself still runs)."""
    seen, write = [], Path.write_text

    def spy(self, *a, **k):
        if self.name == out.name + ".part":
            seen.append(self.parent.is_dir())
        return write(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", spy)
    return seen


def finished(out: Path, seen: list[bool]) -> dict:
    assert seen and all(seen)
    assert not Path(f"{out}.part").exists()
    return json.loads(out.read_text())


def test_the_chain(tool, monkeypatch, tmp_path, out):
    ev = tool("evaluate_chain_v44")
    data = {"name": "REHEARSAL_chain_final_v1", "seed": 553100, "rehearsal": True,
            "episodes": [{"i": i} for i in range(25)]}
    (tmp_path / "set.json").write_text("{}")
    monkeypatch.setattr(ev.vc, "load_chain_set", lambda p: data)
    monkeypatch.setattr(ev.vc, "ChainRunner", Runner)
    monkeypatch.setattr(ev.vc, "chain_output",
                        lambda rows, *a: {"rows": rows, "summary": {"n": len(rows)}})
    seen = saves(monkeypatch, out)
    assert ev.main([str(tmp_path / "set.json"), "--unload", "script", "--place", "script",
                    "--out", str(out)]) == 0
    assert len(finished(out, seen)["rows"]) == 25


@pytest.mark.parametrize("name", ["evaluate_unload_v44", "evaluate_unload_final_v44"])
def test_the_unload_evaluators(tool, monkeypatch, tmp_path, out, name):
    ev, dev = tool(name), tool("evaluate_unload_v44")
    data = {"set": "unload_final_v2", "name": "REHEARSAL_x", "digest": "d", "seed": 553100,
            "rehearsal": True, "episodes": [{"noise_seed": 10**9 + i} for i in range(25)]}
    (tmp_path / "set.json").write_text(json.dumps(data))
    monkeypatch.setattr(ev, "run_problems", lambda *a, **k: [])
    monkeypatch.setattr(ev.vc, "ChainRunner", Runner)
    monkeypatch.setattr(dev, "episode", lambda r, i, ep: {"i": i, "tester": "TA",
                                                          "success": True, "failure": None})
    pres = {"presented": 0, "present_failed": 0}
    monkeypatch.setattr(ev, "summarize", lambda rows, d: {
        "success": len(rows), "n": len(rows), "presentation": pres,
        "presentation_reported": pres})
    seen = saves(monkeypatch, out)
    assert ev.main([str(tmp_path / "set.json"), "--actor", "script", "--out", str(out)]) == 0
    assert len(finished(out, seen)["rows"]) == 25


@pytest.mark.parametrize("name, set_name", [("evaluate_unload_final_v44", "unload_final_v2"),
                                            ("evaluate_place_v44", "place_final_v2")])
def test_a_one_shots_folder_comes_before_its_marker(tool, monkeypatch, tmp_path, name, set_name):
    """The real sets' path with every guard a stand-in (no set drawn, no episode): an output
    folder that cannot be made ends the run with the run-once marker not taken; one that can be is
    there when the marker is taken."""
    ev = tool(name)
    data = {"set": set_name, "name": set_name, "episodes": []}
    (tmp_path / "set.json").write_text(json.dumps(data))
    monkeypatch.setattr(ev, "run_problems" if "unload" in name else "problems",
                        lambda *a, **k: [])
    monkeypatch.setattr(ev.vr, "under_slot_problems", lambda **k: [])
    if hasattr(ev, "vo"):
        monkeypatch.setattr(ev.vo, "renderer_problems", lambda: [])
    if "place" in name:
        monkeypatch.setattr(ev.vp, "load_set", lambda p: data)
    (tmp_path / "file").write_text("not a folder")
    markers = tmp_path / "markers"

    def run(out):
        return ev.main([str(tmp_path / "set.json"), "--actor", "script", "--markers",
                        str(markers), "--out", str(out)])

    with pytest.raises(OSError):
        run(tmp_path / "file" / "nested" / "out.json")
    assert not markers.exists()

    class Taken(Exception):
        pass

    def taken(*a, **k):
        assert (tmp_path / "missing" / "nested").is_dir()
        raise Taken

    monkeypatch.setattr(ev, "take_marker", taken)
    with pytest.raises(Taken):
        run(tmp_path / "missing" / "nested" / "out.json")


def test_the_tolerance_reading(tool, monkeypatch, out):
    m = tool("measure_present_tolerance")

    class Reading(Env):
        record: dict = {}

        def __init__(self, judge):
            pass

        def episode(self, e):
            return {"i": e["i"], "tester": e["tester"],
                    "unload": {"success": False, "failure": "jammed"}}

    monkeypatch.setattr(m.ss, "in_slot_problems", lambda p: [])
    monkeypatch.setattr(m.up, "ToleranceReading", Reading)
    seen = saves(monkeypatch, out)
    assert m.main(["--rehearsal", "--seed0", "551300", "--present0", "551400", "--n", "2",
                   "--judge", "proxy", "--out", str(out), "--in-slot"]) == 0
    assert len(finished(out, seen)["rows"]) == 2


def test_gs_sweep(tool, monkeypatch, out):
    from polypanda.environments import cell_unload as cu
    m = tool("measure_unload_g")
    monkeypatch.setattr(m.ss, "in_slot_problems", lambda p: [])
    monkeypatch.setattr(cu, "CellUnloadEnv", lambda cfg: Env())
    monkeypatch.setattr(cu, "ScriptedUnloadPolicy", lambda cfg: None)
    monkeypatch.setattr(m.ug, "run_candidate", lambda env, pol, g, seeds: [
        {"z_mm": -1.0, "grip_close_mm": g, "success": True} for _ in seeds])
    seen = saves(monkeypatch, out)
    assert m.main(["--rehearsal", "--seed0", "551300", "--n", "2", "--candidates", "0,-1",
                   "--out", str(out), "--in-slot"]) == 0
    assert set(finished(out, seen)["candidates"]) == {"0", "-1"}


def test_the_replay(tool, monkeypatch, tmp_path, out):
    rp = tool("place_v2_replay")
    n = 25
    data = {"name": "REHEARSAL_place_dev_v2", "digest": "d", "rehearsal": True,
            "episodes": [{"handoff": {}} for _ in range(n)]}
    off = {"unload_i": 0, "realized_mm": [0, 0, 0], "grip_belief_mm": [0, 0, 0],
           "present_ok": True}
    (tmp_path / "unload.json").write_text("{}")
    monkeypatch.setattr(rp, "set_and_guard", lambda a: (data, []))
    monkeypatch.setattr(rp.vp, "unload_handoffs", lambda *a, **k: [off] * n)
    monkeypatch.setattr(rp.vp, "make_env", lambda *a, **k: (Env(), None, None, {}))
    monkeypatch.setattr(rp.vp, "row_head", lambda i, ep: {"i": i})
    monkeypatch.setattr(rp.vp, "model_handoff", lambda *a, **k: ({}, True))
    monkeypatch.setattr(rp.vp, "run_episode", lambda *a: {"success": True})
    monkeypatch.setattr(rp.vp, "output", lambda rows, *a: {
        "rows": rows, "summary": {"set": "x", "n": n, "success": n, "failures": 0}})
    seen = saves(monkeypatch, out)
    assert rp.main(["run", "--actor", "script", "--seed", "0", "--set", "x", "--place-run",
                    "runs/x_seed0@final", "--unload", str(tmp_path / "unload.json"), "--out",
                    str(out)]) == 0
    assert len(finished(out, seen)["rows"]) == n


def test_the_tools_that_save_once_at_their_end(tool, monkeypatch, tmp_path, out):
    """The hand-off builder's --merge, v44_gates wrap, and the write-up's Markdown in a folder of
    its own."""
    from polypanda.evaluation import v44_writeup as vw
    mh = tool("make_cell_place_handoffs")
    parts = []
    for start in (0, 1):
        parts.append(tmp_path / f"part{start}.json")
        parts[-1].write_text(json.dumps({"seed": 1, "start": start, "n": 1, "skipped": [],
                                         "handoffs": [{"i": start}]}))
    mh.main(["--merge", *map(str, parts), "--out", str(out)])
    assert json.loads(out.read_text())["n"] == 2

    rows = tmp_path / "rows.json"
    rows.write_text("[]")
    wrapped = tmp_path / "wrapped" / "nested" / "w.json"
    assert vg.main(["wrap", "--rows", str(rows), "--meta", "k=1", "--out", str(wrapped)]) == 0
    assert json.loads(wrapped.read_text())["meta"] == {"k": 1}

    (tmp_path / "manifest.json").write_text("{}")
    monkeypatch.setattr(vw, "collect", lambda *a: {"reported": [], "verdict": None,
                                                   "not_provided": [], "problems": []})
    monkeypatch.setattr(vw, "markdown", lambda res: "# x")
    md = tmp_path / "elsewhere" / "nested" / "w.md"
    assert vw.main(["collect", "--manifest", str(tmp_path / "manifest.json"), "--out",
                    str(tmp_path / "j" / "w.json"), "--md", str(md)]) == 0
    assert md.read_text() == "# x"


# --- relative paths (docs/v4_4_RUN_ORDER.md step 10 gives --place-reads as one) -------------------
def test_the_lock_reads_spec_reads_from_relative_folders(tool, monkeypatch, tmp_path):
    """v44_gates takes a spec's relative path from the spec's folder: the spec names every file so
    that it is found, not only after 11-15 hours of replays."""
    lr = tool("v44_lock_reads")
    monkeypatch.chdir(tmp_path)
    out, pr = Path("reads/unload_v2_r1"), Path("reads/place_v2_r1")
    names = ["dev_script", *(f"{k}_seed{s}" for s in lr.SEEDS for k in (
        "dev", "check", "replay_policy", "replay_script", "dev_v42", "off")), "off_script"]
    for d in (out, pr):
        d.mkdir(parents=True)
        for n in names:
            (d / f"{n}.json").write_text(json.dumps(f"{d.name}/{n}"))
    got = vg._load_tree(lr.gate_spec("unload_v2", out, pr), out, {})
    assert got["seeds"]["1"]["dev"] == "unload_v2_r1/dev_seed1"
    assert got["seeds"]["1"]["place_dev"] == "place_v2_r1/dev_seed1"
    assert vg._load_tree(lr.gate_spec("place_v2", pr), pr, {})["seeds"]["2"]["off"] == \
        "place_v2_r1/off_seed2"


@pytest.mark.parametrize("name", ["run_place_v2_pilot_probes", "run_unload_v2_pilot_probes"])
def test_the_pilot_probes_spec_reads_from_relative_folders(tool, monkeypatch, tmp_path, name):
    m = tool(name)
    monkeypatch.chdir(tmp_path)
    run = Path("runs/pilot")
    (run / m.CELLS).parent.mkdir(parents=True)
    (run / m.CELLS).write_text("1\n")
    if "place" in name:
        monkeypatch.setattr(m, "env_problems", lambda *a: [])
    real, read = vg.main, {}

    def gate(argv):
        if argv[0] == "wrap":
            return real(argv)
        p = Path(argv[argv.index("--in") + 1])
        read.update(vg._load_tree(json.loads(p.read_text()), p.parent, {}))
        return 2

    def runner(cmd, log, env):
        dest = Path(cmd[cmd.index("--out") + 1])
        dest.write_text("[]" if "rows" in dest.name else "{}")
        return 0

    monkeypatch.setattr(m.vg, "main", gate)
    m.run_all(argparse.Namespace(run=str(run), out_dir="out/probes", round=1, nice=19,
                                 g_sweep=None, gate=None), runner=runner)
    assert read["cells"] == [1] and len(read) > 1
