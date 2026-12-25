"""v4.4 tooling (v44-tools10; NOT pre-registered): three gaps of the run tools closed.

A. scripts/make_cell_place_handoffs.py, v4.2's builder of the scripted hand-off pools, refuses a
   v4.4 set's derived seed without the approved text at HEAD and the draw's GO line (section 6;
   runbook G2), and v44_sets registers those seeds for section 6's collision test; v4.2's seeds
   and rehearsals run as before.
B. v44_sets.stream_table lists the one-shot unload sets' `noise_present` streams (section 6's
   table; section 16, S5).
C. The tolerance reading and G's sweep run their physics as one job under the slot
   (polypanda.training.v44_selfslot, through v44_jobs' slot).

Nothing is simulated and no reserved seed is spent: the GO files, the approved text, the ps
listings and the slot lock are temporary stand-ins; physics entry points are replaced by stubs
that fail the test if reached."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_sets as vs
from polypanda.training import v44_jobs as vj
from polypanda.training import v44_selfslot as ss

ROOT = Path(__file__).resolve().parents[1]
HEAD = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                      text=True).stdout.strip()
THROWAWAY = 551000

SECTION6 = """# v4.4 pre-registration

## 6. Sets and seeds

| Set | Episodes | Set seed | Source |
|---|---|---|---|
| `unload_dev_v2` | 200 | 20261290 | x |
| `unload_final_v2` | 300 | 20261291 | x |
| `unload_stretch_v2` | 300 | 20261292 | x |
| `place_dev_v2` | 312 | 20261293 | x |
| `place_final_v2` | 624 | 20261294 | x |
| `place_stretch_v2` | 312 | 20261295 | x |
| `place_offcentre_dev_v1` | 312 | 20261296 | x |
| `place_offcentre_final_v1` | 624 | 20261297 | x |
| `chain_final_v1` | 1,200 | 20261298 | x |
| (reserve) | | 20261299 | unused |

## 7. Stopping rules
"""
APPROVED = "Approved by the user on 2027-01-02.\n\n" + SECTION6
CANDIDATE = SECTION6.replace("# v4.4 pre-registration",
                             "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**")
PLACE_SETS = ("place_dev_v2", "place_final_v2", "place_stretch_v2")
OFFCENTRE_SETS = ("place_offcentre_dev_v1", "place_offcentre_final_v1")
V42_POOL_SEEDS = (20261220, 20261221, 20261222, 20261223)


def _import(where: str, name: str):
    sys.path.insert(0, str(ROOT / where))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(ROOT / where))


@pytest.fixture(scope="module")
def mcph():
    return _import("scripts", "make_cell_place_handoffs")


@pytest.fixture
def go(tmp_path):
    p = tmp_path / "GO_V44"
    p.write_text(f"bias {HEAD}\ndraw {HEAD}\n")
    return p


def _boom(*a, **k):
    raise AssertionError("physics reached")


# --- A: the scripted hand-off streams' seeds ------------------------------------------------------
def test_the_hand_off_streams_are_registered_as_section_6_names_them():
    seeds = vs.handoff_seeds()
    assert sorted(seeds.values()) == sorted([f"{n}/handoffs" for n in PLACE_SETS]
                                            + [f"{n}/grid" for n in OFFCENTRE_SETS])
    for d, stream in seeds.items():
        name = stream.split("/")[0]
        assert d == vs.derived_seed(vs.SETS[name].seed, stream) == vs.handoff_seed(name)
        assert vs.handoff_owner(d) == name and vs.handoff_stream(name) == stream
        assert vs.NOISE_LOW <= d < vs.NOISE_HIGH
    for s in (*V42_POOL_SEEDS, None, "x", vs.handoff_seed("place_dev_v2", THROWAWAY)):
        assert vs.handoff_owner(s) is None, s
    with pytest.raises(ValueError):
        vs.handoff_seed("chain_final_v1")
    # the drawing tool prints the same seed for the builder
    dv = _import("scripts", "draw_v44_sets")
    for name in (*PLACE_SETS, *OFFCENTRE_SETS):
        assert dv.vs.handoff_seed(name) in seeds


def test_the_drawing_tool_prints_the_registered_seed(capsys):
    dv = _import("scripts", "draw_v44_sets")
    for name in ("place_final_v2", "place_offcentre_final_v1"):
        assert dv.main([name, "--handoff-seed"]) == 0
        assert int(capsys.readouterr().out.strip()) == vs.handoff_seed(name)


def test_a_bare_seed_is_the_builders_first_stream():
    """Why the derived seeds are checked against the noise seeds: numpy pads a short entropy
    with zeros, so the builder's default_rng([s, 0, 0]) is env.reset(seed=s)'s stream."""
    s = vs.handoff_seed("place_dev_v2")
    a = np.random.default_rng(s).integers(1 << 30, size=4)
    b = np.random.default_rng([s, 0, 0]).integers(1 << 30, size=4)
    c = np.random.default_rng([s, 1, 0]).integers(1 << 30, size=4)
    assert list(a) == list(b) and list(a) != list(c)


def test_section_6s_collision_test_covers_the_derived_seeds(monkeypatch):
    assert vs.handoff_collisions() == []
    noise = vs.set_noise_seeds()
    streams = {s for _, s in noise}
    assert {"unload_final_v2/noise_present", "unload_stretch_v2/noise_present",
            "chain_final_v1/noise_present", "place_offcentre_final_v1/noise"} <= streams
    assert len(noise) == sum(s.n * sum(n.split("/")[-1].startswith("noise")
                                       for n in (*vs.stream_names(s),
                                                 *vs.derived_stream_names(s)))
                             for s in vs.SETS.values())
    # each kind of collision is caught
    x, stream = noise[5]
    real = vs.handoff_seed
    monkeypatch.setattr(vs, "handoff_seed", lambda name, seed=None: x)
    bad = vs.handoff_collisions()
    assert any("the same derived seed" in b for b in bad)
    assert any(f"a noise seed of {stream}" in b for b in bad)
    monkeypatch.setattr(vs, "handoff_seed",
                        lambda name, seed=None: 780000 if name == "place_dev_v2" else real(name))
    bad = vs.handoff_collisions()
    assert any("outside [1e9" in b for b in bad) and any("reserved" in b for b in bad)
    monkeypatch.setattr(vs, "handoff_seed", real)
    monkeypatch.setattr(vs, "noise_seeds", lambda seed, stream, n: [1_500_000_000])
    assert any("the same noise seed" in b for b in vs.handoff_collisions())


def test_the_builder_refuses_a_v44_stream_without_the_text_and_the_go(mcph, tmp_path, go):
    for name in (*PLACE_SETS, *OFFCENTRE_SETS):
        d = vs.handoff_seed(name)
        assert mcph.v44_problems(d, True, go=go, text=APPROVED) == (name, [])
        _, bad = mcph.v44_problems(d, True, go=go, text=CANDIDATE)
        assert any("CANDIDATE" in b for b in bad)
        _, bad = mcph.v44_problems(d, True, go=go, text="")
        assert any("at HEAD" in b for b in bad)
        _, bad = mcph.v44_problems(d, False, go=go, text=APPROVED)
        assert any("--fast" in b for b in bad)
    d = vs.handoff_seed("place_final_v2")
    _, bad = mcph.v44_problems(d, True, go=tmp_path / "none", text=APPROVED)
    assert any("no GO file" in b for b in bad)
    only_bias = tmp_path / "GO_bias"
    only_bias.write_text(f"bias {HEAD}\n")             # the bias check's GO is not the draw's
    _, bad = mcph.v44_problems(d, True, go=only_bias, text=APPROVED)
    assert any("'draw <full 40-hex commit>'" in b for b in bad)
    other = tmp_path / "GO_other"
    other.write_text("draw " + "0" * 40 + "\n")
    assert mcph.v44_problems(d, True, go=other, text=APPROVED)[1]
    moved = APPROVED.replace("| 624 | 20261294", "| 624 | 20261284")
    _, bad = mcph.v44_problems(d, True, go=go, text=moved)
    assert any("section 6 says" in b or "not in section 6" in b for b in bad)


def test_the_builder_leaves_v42_and_rehearsals_alone_and_refuses_v44_seeds(mcph, tmp_path):
    nogo = tmp_path / "none"
    for s in (*V42_POOL_SEEDS, vs.handoff_seed("place_dev_v2", THROWAWAY),
              vs.handoff_seed("place_offcentre_dev_v1", THROWAWAY), None):
        assert mcph.v44_problems(s, True, go=nogo, text="") == (None, []), s
        assert mcph.v44_problems(s, False, go=nogo, text="") == (None, []), s
    for s in (20261293, 20261296, 20261299, 780000, 790000, 782100, 4001):
        name, bad = mcph.v44_problems(s, True, go=nogo, text="")
        assert name is None and bad, s


def test_the_builder_refuses_before_any_physics(mcph, tmp_path, monkeypatch, go):
    monkeypatch.setattr(mcph, "make_env", _boom)
    monkeypatch.setattr(mcph, "Presenter", _boom)
    monkeypatch.setattr(mcph.bl_chain, "SEED_CHAIN", mcph.bl_chain.SEED_CHAIN)   # restored
    out = tmp_path / "h.json"
    d = vs.handoff_seed("place_dev_v2")
    # at this HEAD the text is not the approved one: refused whatever the GO says
    with pytest.raises(SystemExit) as e:
        mcph.main(["--fast", "--seed", str(d), "--n", "1", "--out", str(out), "--go", str(go)])
    assert e.value.code == 2 and not out.exists()
    with pytest.raises(SystemExit) as e:
        mcph.main(["--fast", "--seed", "780000", "--n", "1", "--out", str(out)])
    assert e.value.code == 2 and not out.exists()
    # approved and GO'd (stand-ins) but not started under the slot: refused (v44-code5, S5)
    monkeypatch.setattr(mcph, "prereg_at_head", lambda root=mcph.ROOT: APPROVED)
    with pytest.raises(SystemExit) as e:
        mcph.main(["--fast", "--seed", str(d), "--n", "1", "--out", str(out), "--go", str(go)])
    assert e.value.code == 2 and not out.exists()
    # ... and under the slot (a stand-in): the guard lets it through to the physics
    monkeypatch.setattr(mcph.vr, "under_slot_problems", lambda **k: [])
    with pytest.raises(AssertionError, match="physics reached"):
        mcph.main(["--fast", "--seed", str(d), "--n", "1", "--out", str(out), "--go", str(go)])
    # a v4.2 seed goes straight to the physics, as before (no text, no GO)
    monkeypatch.setattr(mcph, "prereg_at_head", lambda root=mcph.ROOT: "")
    with pytest.raises(AssertionError, match="physics reached"):
        mcph.main(["--fast", "--seed", "20261221", "--n", "1", "--out", str(out),
                   "--go", str(tmp_path / "none")])


def _part(seed, start, hs, v44_set=None):
    d = {"seed": seed, "start": start, "fast": True, "how": "x", "n": len(hs), "skipped": [],
         "digest": "x", "handoffs": hs}
    return {**d, **({"v44_set": v44_set} if v44_set else {})}


def test_a_merge_keeps_the_set_and_never_mixes_sets(mcph, tmp_path):
    d = vs.handoff_seed("place_dev_v2")
    p1, p2, p3 = (tmp_path / f"p{k}.json" for k in (1, 2, 3))
    p1.write_text(json.dumps(_part(d, 0, [{"i": 0}], "place_dev_v2")))
    p2.write_text(json.dumps(_part(d, 1, [{"i": 1}], "place_dev_v2")))
    p3.write_text(json.dumps(_part(d, 2, [{"i": 2}])))
    out = tmp_path / "pool.json"
    mcph.merge([p2, p1], out)
    pool = json.loads(out.read_text())
    assert pool["v44_set"] == "place_dev_v2" and [h["i"] for h in pool["handoffs"]] == [0, 1]
    assert vs.check_handoff_pool(pool, d, "place_dev_v2")["kept"] == 2
    with pytest.raises(ValueError, match="different v4.4 sets"):
        mcph.merge([p1, p3], tmp_path / "mixed.json")
    # v4.2's parts merge as before, with no v4.4 key
    q1, q2 = tmp_path / "q1.json", tmp_path / "q2.json"
    q1.write_text(json.dumps(_part(20261221, 0, [{"i": 0}])))
    q2.write_text(json.dumps(_part(20261221, 1, [{"i": 1}])))
    mcph.merge([q1, q2], tmp_path / "v42.json")
    assert "v44_set" not in json.loads((tmp_path / "v42.json").read_text())


def test_the_real_draw_takes_only_a_pool_from_the_guarded_builder():
    d = vs.handoff_seed("place_dev_v2")
    hs = [{"i": 0}]
    pool = {"seed": d, "fast": True, "n": 1, "digest": vs.digest_of(hs), "handoffs": hs}
    assert vs.check_handoff_pool(pool, d)["kept"] == 1                 # a rehearsal's check
    with pytest.raises(ValueError, match="guarded builder"):
        vs.check_handoff_pool(pool, d, "place_dev_v2")
    with pytest.raises(ValueError, match="guarded builder"):
        vs.check_handoff_pool({**pool, "v44_set": "place_final_v2"}, d, "place_dev_v2")
    assert vs.check_handoff_pool({**pool, "v44_set": "place_dev_v2"}, d, "place_dev_v2")


def test_the_shared_guard_is_the_bias_checks_and_the_drawings(tmp_path, go):
    assert vs.approved_go_problems(APPROVED, go, "draw") == []
    assert vs.approved_go_problems(APPROVED, go, "chain")
    assert vs.approved_go_problems(None, go, "draw") == [f"no {vs.PREREG} at HEAD"]
    assert vs.approved_go_problems(CANDIDATE, go, "draw")


# --- B: the derived presentation streams --------------------------------------------------------
def test_the_one_shot_unload_sets_presentation_streams_are_in_the_table():
    table = vs.stream_table()
    for name, seed in (("unload_final_v2", 20261291), ("unload_stretch_v2", 20261292)):
        row = (f"{name}/noise_present", seed, vs.spawn_key(f"{name}/noise_present"))
        assert row in table
        # the set file records it nowhere (section 6: "the set file does not store it")
        assert row[0] not in vs.stream_names(vs.SETS[name])
        assert vs.header(vs.SETS[name], seed, 1, True)["streams"].keys() == set(
            vs.stream_names(vs.SETS[name]))
    assert vs.key_collisions(table) == []
    assert len({k for _, _, k in table}) == len(table)
    assert [n for n, _, _ in table].count("unload_dev_v2/noise_present") == 1


def test_the_table_is_the_one_shot_evaluators_streams():
    ev = _import("scripts", "evaluate_unload_final_v44")
    noise = vs.set_noise_seeds()
    for name in ev.SETS:
        spec = vs.SETS[name]
        stream = f"{name}/{ev.PRESENT_STREAM}"
        assert stream in vs.derived_stream_names(spec)
        data = {"seed": spec.seed, "set": name, "episodes": [{}] * spec.n}
        assert ev.present_seeds(data) == [x for x, s in noise if s == stream]


# --- C: the readings through the slot ------------------------------------------------------------
READINGS = {
    "measure_present_tolerance": ["--rehearsal", "--seed0", "551300", "--present0", "551400",
                                  "--n", "1", "--judge", "proxy"],
    "measure_unload_g": ["--rehearsal", "--seed0", "551000", "--n", "1", "--candidates", "20"],
}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"t10_{name}", ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_slot_command_is_a_slot_holder_running_the_script_as_its_job(tmp_path):
    script = ROOT / "scripts" / "measure_unload_g.py"
    argv = ss.slot_argv(script, ["--out", "x"], label="measure_unload_g", no_wait=True,
                        ps=tmp_path / "ps.txt", python="/usr/bin/python3")
    holder, job = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    # v44-code5: the wrapper (bash: the v4.2 rule, then v44_jobs' slot), never a job itself
    assert holder[:4] == ["bash", str(ss.WRAPPER), "--python", "/usr/bin/python3"]
    assert "--no-wait" in holder and holder[holder.index("--ps") + 1] == str(tmp_path / "ps.txt")
    assert job == ["/usr/bin/python3", str(script.resolve()), "--out", "x", ss.IN_SLOT]
    assert not vj.is_python(" ".join(argv))                   # the waiter is never a job
    pats = vj.patterns_from(None, env={})
    procs = [vj.Proc(10, 1, " ".join(argv), "/home/u/projects/polypanda_x"),
             vj.Proc(11, 10, " ".join(job), "/home/u/projects/polypanda_x")]
    assert [p.pid for p in vj.jobs(procs, pats)] == [11]      # its job is, once
    assert [p.pid for p in vj.jobs(procs[:1], pats)] == []    # waiting: nothing counted


def test_in_slot_needs_a_slot_holder_parent():
    assert ss.in_slot_problems(None)
    assert ss.in_slot_problems("bash")
    assert ss.in_slot_problems("python scripts/measure_unload_g.py --out x")
    assert ss.in_slot_problems(f"python -I {ss.JOBS_PY} slot -- python x.py") == []
    assert ss.in_slot_problems("python -m polypanda.training.v44_jobs slot -- x") == []
    me = ss.parent_args(os.getpid())
    assert me is not None and "python" in me.split()[0]


@pytest.mark.parametrize("name", sorted(READINGS))
def test_a_reading_execs_into_the_slot_after_its_checks(name, tmp_path, monkeypatch):
    m = _script(name)
    calls = []
    monkeypatch.setattr(m.ss, "exec_in_slot", lambda argv: calls.append(argv))
    out = tmp_path / "r.json"
    argv = [*READINGS[name], "--out", str(out), "--no-wait"]
    assert m.main(argv) == 0 and not out.exists()
    assert calls == [ss.slot_argv(ROOT / "scripts" / f"{name}.py", argv, label=name,
                                  no_wait=True)]
    # the real reading with a candidate text at HEAD (a stand-in; HEAD carries the approved
    # text since 739420d): refused, no slot taken
    from polypanda.evaluation import v44_place as vp
    calls.clear()
    monkeypatch.setattr(vp, "prereg_at_head", lambda root=ROOT: CANDIDATE)
    assert m.main(["--out", str(out)]) == 2 and calls == []
    # ... and with the approved text: its checks pass and it goes to the slot (the stand-in)
    monkeypatch.setattr(vp, "prereg_at_head", lambda root=ROOT: APPROVED)
    assert m.main(["--out", str(out)]) == 0 and not out.exists()
    assert calls == [ss.slot_argv(ROOT / "scripts" / f"{name}.py", ["--out", str(out)],
                                  label=name)]
    calls.clear()
    # an existing output: refused, no slot taken
    out.write_text("{}")
    assert m.main([*READINGS[name], "--out", str(out)]) == 2 and calls == []


@pytest.mark.parametrize("name", sorted(READINGS))
def test_a_real_reading_takes_the_machines_count_only(name, tmp_path):
    m = _script(name)
    real = {"measure_present_tolerance": dict(seed0=780200, present0=780430, n=60,
                                              judge="render"),
            "measure_unload_g": dict(seed0=780500, n=100, candidates=None)}[name]
    ns = argparse.Namespace(rehearsal=False, out="x", **real)
    assert m.problems(ns, text=APPROVED) == []
    ns.slot_ps = tmp_path / "ps.txt"
    assert any("--slot-ps" in p for p in m.problems(ns, text=APPROVED))


@pytest.mark.parametrize("name", sorted(READINGS))
def test_in_slot_by_hand_is_refused_before_any_physics(name, tmp_path, monkeypatch):
    m = _script(name)
    if name == "measure_unload_g":
        monkeypatch.setattr(m.ug, "sweep_config", _boom)
    else:
        monkeypatch.setattr(m.up, "ToleranceReading", _boom)
    monkeypatch.setattr(m.ss, "parent_args", lambda pid=None: "bash")
    out = tmp_path / "r.json"
    assert m.main([*READINGS[name], "--out", str(out), ss.IN_SLOT]) == 2 and not out.exists()


def _env(tmp_path) -> dict:
    return {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
            "V44_JOBSLOT_LOCK": str(tmp_path / "jobslot.lock"), "OMP_NUM_THREADS": "1",
            "V44_SLOT_TEST": "1"}       # the wrapper's --ps: a test's only (the review's SF3)


@pytest.mark.parametrize("name", sorted(READINGS))
def test_no_slot_starts_nothing(name, tmp_path):
    """The script as a person runs it: its checks, then the slot (a throwaway lock), which finds
    two jobs on the stand-in listing and, with --no-wait, starts nothing (exit 75)."""
    ps = tmp_path / "ps.txt"
    ps.write_text("101 1 python scripts/train.py --config a\n"
                  "102 1 python scripts/evaluate_place_v44.py x\n")
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{name}.py"), *READINGS[name],
                        "--out", str(out), "--no-wait", "--slot-ps", str(ps)],
                       capture_output=True, text=True, env=_env(tmp_path), cwd=ROOT, timeout=300)
    assert r.returncode == vj.NO_SLOT, r.stdout + r.stderr
    assert "no job slot: 2 jobs" in r.stderr and f"{name}: " in r.stderr
    assert not out.exists() and not Path(str(out) + ".part").exists()
    # v44-code5: scripts/v44_slot.sh's plan finds no slot first (no v4.2 stage on the listing:
    # with --no-wait, exit 75), before the lock is ever taken


def test_the_slots_job_sees_its_slot_holder_parent(tmp_path):
    """The slot (v44_jobs' CLI, a throwaway lock, an empty stand-in listing) starts the job, and
    the job's parent passes in_slot_problems."""
    ps = tmp_path / "ps.txt"
    ps.write_text("")
    job = tmp_path / "job.py"
    job.write_text("import sys\nfrom polypanda.training import v44_selfslot as ss\n"
                   "bad = ss.in_slot_problems(ss.parent_args())\nprint(bad)\n"
                   "sys.exit(3 if bad or sys.argv[1:] != ['--x', ss.IN_SLOT] else 0)\n")
    r = subprocess.run(ss.slot_argv(job, ["--x"], label="t10", ps=ps, per_mb=1, reserve_mb=1),
                       capture_output=True,
                       text=True, env=_env(tmp_path), timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "t10: a job slot: 0 jobs" in r.stderr
