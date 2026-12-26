"""The next version's launcher (scripts/nv_launch.py) on a made-up checkout: every refusal, the dry
run, the supervisor's starts, ends, hours and stops with small stand-in jobs, and a launch that
outlives the process that made it."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from _nv_world import DRAFT, ROOT, World, approved, ng, script, write_sets

TESTS = Path(__file__).resolve().parent
L = script("nv_launch")
PASS = "PASS"


def git(root: Path, *c: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *c],
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(root: Path, what: str = "x") -> str:
    git(root, "add", "-A")
    git(root, "commit", "-qm", what)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """A clean, approved checkout with every set drawn, and its commit."""
    root = tmp_path_factory.mktemp("tree") / "polypanda_x"
    (root / "docs").mkdir(parents=True)
    write_sets(root)
    for f in (ROOT / "configs").glob("nv_*_r?*.yaml"):
        shutil.copy(f, root / "configs")
    (root / "docs/nv_preregistration.md").write_text(approved(), encoding="utf-8")
    (root / ".gitignore").write_text("results/\nruns/\n")
    git(root.parent, "init", "-q", str(root))
    return root, commit(root)


@pytest.fixture
def p(tmp_path, monkeypatch, tree):
    """A copy of that checkout with its GO file, on a free machine."""
    root, c = tmp_path / "polypanda_x", tree[1]
    shutil.copytree(tree[0], root)
    (root / "runs").mkdir()
    monkeypatch.setattr(L, "import_problems", lambda p: [])
    # (made-up verdicts, without files; tests/test_nv_review.py keeps the real check)
    monkeypatch.setattr(L.Place, "state", lambda self, f: ng.State(f, None).next())
    x = L.Place(root=root, runs=root / "runs", logs=tmp_path / "logs", go=tmp_path / "logs/GO_NV",
                python=sys.executable, jobs=lambda: 0, free_mb=lambda: 12000,
                windows_mb=lambda: None)
    x.logs.mkdir()
    x.go.write_text(f"prereg {c}\ncode {c}\n")
    return x


def regit(p, what="x") -> None:
    """A new commit that the user has approved in the GO file."""
    p.go.write_text(p.go.read_text() + f"code {commit(p.root, what)}\n")


def refusals(p, capsys, step="unload_r1_seed0") -> str:
    """What a dry run and a real launch refuse, the same; neither writes anything."""
    before = {f: f.read_bytes() for f in p.logs.rglob("*") if f.is_file()}
    out = []
    for dry in (True, False):
        capsys.readouterr()
        assert L.start(step, p, dry) == 2
        out.append(capsys.readouterr().out.split("REFUSE:")[1])
    assert out[0] == out[1]
    after = {f: f.read_bytes() for f in p.logs.rglob("*") if f.is_file()}
    after.pop(p.logs / "launch.lock", None)
    assert after == before and not p.ledger.path.exists() and not any(p.runs.iterdir())
    return out[0]


# --- the refusals --------------------------------------------------------------------------------
def test_a_dry_run_passes_and_writes_nothing(p, capsys):
    before = sorted(p.logs.iterdir())
    assert L.start("unload_r1_seed0", p, dry=True) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: every check passed" in out
    assert "scripts/train.py --config configs/nv_unload_r1_ppo.yaml --seed 0 --name " \
           "nv_unload_r1_seed0" in out
    assert sorted(p.logs.iterdir()) == before and not p.results.exists()


def _text(p, text):
    (p.root / "docs/nv_preregistration.md").write_text(text, encoding="utf-8")
    c = commit(p.root)
    p.go.write_text(f"prereg {c}\ncode {c}\n")


def _moved(p):
    (p.root / "src").mkdir()
    (p.root / "src/x.py").write_text("1")
    commit(p.root)


def _late_text(p):
    _text(p, approved() + "\nOne more line.\n")
    p.go.write_text(p.go.read_text().replace("prereg ", "prereg " + "0" * 40 + "\nold "))


def _dirty(p):
    (p.root / "configs/nv_unload_r1.yaml").write_text("variation: {x: 1}\n")


def _untracked(p):
    (p.root / "scripts").mkdir()
    (p.root / "scripts/new.py").write_text("1")


def _other_dirty(p):
    (p.root / ".gitignore").write_text("results/\nruns/\n#\n")


def _set_gone(p):
    (p.root / "eval_sets/nv_chain_r1.json").unlink()
    regit(p)


def _set_changed(p):
    f = p.root / "eval_sets/nv_chain_r1.json"
    f.write_text(f.read_text() + " ")
    regit(p)


def _no_config(p):
    (p.root / "configs/nv_unload_r1.yaml").unlink()
    regit(p)


REFUSED = {
    "no GO file": (lambda p: p.go.unlink(), "the user writes it"),
    "a GO file with no code line": (lambda p: p.go.write_text(p.go.read_text().split("\n")[0]),
                                    "no line 'code"),
    "a GO file with a short hash": (lambda p: p.go.write_text("prereg abc\ncode abc\n"),
                                    "no line 'prereg"),
    "a DRAFT text": (lambda p: _text(p, DRAFT), "DRAFT"),
    "a DRAFT text with an approval line": (
        lambda p: _text(p, "Approved by the user on 2026-12-27.\n\n" + DRAFT), "DRAFT"),
    "a text that is not approved": (lambda p: _text(p, approved().split("\n", 1)[1]),
                                    "Approved by the user"),
    "a text with another bar": (lambda p: _text(p, approved().replace(
        "| 565 | 10 |", "| 565 | 12 |")), "unload gate: the text has"),
    "no text": (lambda p: ((p.root / "docs/nv_preregistration.md").unlink(), regit(p)),
                "nothing is approved"),
    "a text changed since": (_late_text, "last changed at"),
    "another commit": (_moved, "not the GO file's"),
    "changed code": (_dirty, "changed or untracked"),
    "a new code file": (_untracked, "changed or untracked"),
    "another tracked file changed": (_other_dirty, "a tracked file is changed"),
    "a set not drawn": (_set_gone, "is not drawn"),
    "a set changed": (_set_changed, "nv_chain_r1"),
    "no config": (_no_config, "configs/nv_unload_r1.yaml"),
    "two jobs running": (lambda p: setattr(p, "jobs", lambda: 2), "at most 2 at once"),
    "jobs that cannot be counted": (lambda p: setattr(p, "jobs", lambda: None), "at most 2"),
    "too little memory": (lambda p: setattr(p, "free_mb", lambda: 6499), "6500 needed"),
    "memory that cannot be read": (lambda p: setattr(p, "free_mb", lambda: None), "6500 needed"),
    "too little memory in Windows": (lambda p: setattr(p, "windows_mb", lambda: 5000),
                                     "Windows has"),
}


@pytest.mark.parametrize("what", REFUSED)
def test_it_refuses(p, capsys, what):
    change, says = REFUSED[what]
    change(p)
    go = p.go.read_bytes() if p.go.exists() else None
    assert says in refusals(p, capsys)
    assert (p.go.read_bytes() if p.go.exists() else None) == go             # (never written)


@pytest.mark.parametrize("step", ["unload_r1_check", "unload_r1_seeds12", "unload_r1_gate",
                                  "unload_r2_seed0", "step5_r1", "place_pool", "place_r1_seed0",
                                  "place_v42_gates", "chain_u1_p1", "unload_r1_ruleoff"])
def test_no_step_out_of_order(p, capsys, step):
    assert "out of order: start, start unload_r1_seed0" in refusals(p, capsys, step)


def test_an_unknown_step_or_run_folder(p, capsys):
    assert L.start("unload_r3_seed0", p, True) == 2
    (p.runs / "nv_unload_r1_seed0").mkdir()
    assert L.start("unload_r1_seed0", p, True) == 2
    assert "the ledger never started it" in capsys.readouterr().out


def _known(p, w: World) -> None:
    """The made-up events as the checkout's ledger."""
    for e in w.events:
        p.ledger.append(e["event"], **{"kind": "train", "boot": "", "born": "",
                                       **{k: v for k, v in e.items() if k not in ("n", "event")}})


def test_too_few_hours(p, capsys):
    w = World(p.root)
    w.job("other", "done", 77.6)
    _known(p, w)
    assert L.start("unload_r1_seed0", p, True) == 2        # 79.6 + 5.5 = 85.1
    assert "out of time" not in capsys.readouterr().out.split("REFUSE")[0]
    n = ng.State(ng.Facts(p.ledger.events()), None).next()
    assert n.result["headline"] == "Missed, out of time"


def test_two_seeds_need_two_slots_and_the_memory(p, capsys):
    w = World(p.root)
    w.train("nv_unload_r1_seed0")
    w.verdict("continue_unload_r1", PASS)
    c = git(p.root, "rev-parse", "HEAD")
    for e in w.events:
        if "commit" in e:
            e["commit"] = c
    _known(p, w)
    assert L.start("unload_r1_seeds12", p, True) == 0
    p.jobs = lambda: 1
    p.free_mb = lambda: 9999
    assert L.start("unload_r1_seeds12", p, True) == 2
    out = capsys.readouterr().out
    assert "1 jobs run and this starts 2" in out and "10000 needed" in out


def test_a_round_trains_on_one_config_and_a_test_stays_at_its_commit(p, capsys):
    old = git(p.root, "rev-parse", "HEAD")
    w = World(p.root)
    w.train("nv_unload_r1_seed0")
    w.job("continue_unload_r1/seed0", "crashed", 0.1)
    w.events[0]["sets_lock"] = ng.sha256(p.root / L.nv_sets.LOCK)
    for e in w.events:
        if "commit" in e:
            e["commit"] = old
    _known(p, w)
    assert L.start("unload_r1_check", p, True) == 0        # goes on at the same commit
    (p.root / "configs/nv_unload_r1.yaml").write_text("variation: {seat: 0.7}\n")
    regit(p)
    capsys.readouterr()
    assert L.start("unload_r1_check", p, True) == 2
    assert "a test goes on at the same commit" in capsys.readouterr().out
    facts = ng.Facts(p.ledger.events())
    assert any("not as at" in x for x in L.config_problems("nv_unload_r1_seed1", p, facts))


def pool(p, w: World, u: int = 1, noted: bool = True, **over) -> None:
    """The hand-off builder's file for the unload of round `u`, committed and approved; `noted`: the
    ledger has its job and its hash."""
    f = p.root / L.POOL_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    sha = [w.facts.trained(f"nv_unload_r{u}_seed{s}")["models"]["model_sha256"] for s in ng.SEEDS]
    f.write_text(json.dumps({"rehearsal": False, "round": u, "handoffs": [], "rollouts": {
        f"seed{s}": {"final_model.zip": x} for s, x in enumerate(sha)}, **over}))
    if noted:
        p.ledger.append("start", job="place_pool", step="place_pool", kind="pool", commit="c",
                        t=0.0, pid=1, born="", boot="")
        p.ledger.append("end", job="place_pool", outcome="done", hours=0.0,
                        files={f.name: ng.sha256(f)})
    regit(p)


@pytest.mark.parametrize("gate", [None, "INCOMPLETE", "FAIL", "PASS"])
def test_nothing_of_a_new_place_starts_before_the_unload_gate_passed(p, capsys, gate):
    """Three finished unload runs are not enough."""
    w = World(p.root)
    for s in ng.SEEDS:
        w.train(f"nv_unload_r1_seed{s}")
    w.verdict("continue_unload_r1", PASS)
    if gate:
        w.verdict("gate_unload_r1", gate)
    _known(p, w)
    for step in ("place_pool", "place_r1_seed0"):
        ok = step == "place_pool" and gate == "PASS"
        assert L.start(step, p, True) == (0 if ok else 2)
        out = capsys.readouterr().out
        assert ("--round 1" in out) if ok else ("out of order" in out)
        assert ("is not locked" in out) == (gate != "PASS")


def test_a_new_place_trains_only_on_the_locked_unloads_hand_offs(p, capsys):
    w = World(p.root)
    w.train("nv_unload_r1_seed0", "stopped_2M")
    for s in ng.SEEDS:
        w.train(f"nv_unload_r2_seed{s}")
    for name in ("continue_unload_r2", "gate_unload_r2"):
        w.verdict(name, PASS)
    w.job("place_pool", "done")
    _known(p, w)
    assert L.start("place_r1_seed0", p, True) == 2         # no file
    assert "not the file its builder left" in capsys.readouterr().out
    pool(p, w, 2)
    assert L.start("place_r1_seed0", p, True) == 0
    for wrong in ({"round": 1}, {"rehearsal": True},
                  {"rollouts": {f"seed{s}": {"final_model.zip": "0"} for s in ng.SEEDS}}):
        pool(p, w, 2, **wrong)
        capsys.readouterr()
        assert L.start("place_r1_seed0", p, True) == 2
        assert "not rolled out from the locked unload" in capsys.readouterr().out


def test_every_job_is_one_the_machine_counts(p):
    from polypanda.training import v44_jobs
    w = World(p.root)
    for sk in ("unload", "place"):
        w.verdict(f"gate_{sk}_r1" if sk == "unload" else "gate_place_normal_r1", PASS)
    for name in ("unload_r1_seed0", "unload_r2_gate", "place_pool", "place_r1_gates",
                 "chain_u1_p1", "step5_r1", "unload_r1_ruleoff"):
        jobs = L.make_jobs(ng.step(name), p, w.facts, "c" * 40)
        assert jobs and L.countable(p, jobs) == []
        for j in jobs:
            cmd = " ".join(j["cmd"][3:])
            assert len(v44_jobs.jobs([v44_jobs.Proc(9, 1, cmd, str(p.root))])) == 1
    assert L.countable(p, [{"job": "x", "cmd": ["nice", "-n", "10", "python", "scripts/x.py"]}])


def test_the_imported_package_must_be_the_checkouts(tmp_path):
    mod = script("nv_launch")                              # (without the fixture's stand-in)
    root = tmp_path / "polypanda_y"
    (root / "src/polypanda").mkdir(parents=True)
    (root / "src/polypanda/__init__.py").write_text("")
    x = mod.Place(root=root, python=sys.executable)
    assert mod.import_problems(x) == []
    (root / "src/polypanda/__init__.py").unlink()
    (root / "src/polypanda").rmdir()
    assert mod.import_problems(x)
    assert mod.import_problems(mod.Place(root=root, python=str(tmp_path / "none")))


# --- the supervisor ------------------------------------------------------------------------------
FAKE_RUN = textwrap.dedent("""
    import json, sys, time, numpy as np, pathlib
    d, passed, then = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    (d / "eval").mkdir(parents=True)
    ok = np.zeros((2, 60), dtype=bool); ok[:, :passed] = True
    np.savez(d / "eval" / "evaluations.npz", timesteps=[1900000, 2000000], successes=ok)
    if then == "hang":
        time.sleep(600)
    if passed < 45:                                        # (what training/runner.py leaves then)
        (d / "stall_stop.json").write_text(json.dumps({"stopped": True}))
        for f in ("stopped_model.zip", "metadata.yaml"):
            (d / f).write_text("stopped: stalled")
""")


def quick(monkeypatch) -> None:
    def take(cmd, *, wait, min_avail_mb, label, say, **popen):
        return subprocess.Popen(cmd, **popen)
    monkeypatch.setattr(L.v44_jobs, "take", take)
    for k, v in (("POLL", 0.05), ("BEAT", 0.05), ("SLOT_POLL", 0.1), ("STOP_POLL", 0.0),
                 ("GRACE", 0.3), ("KILL", 1.0)):
        monkeypatch.setattr(L, k, v)


def supervise(p, jobs: list[dict], at_once=2, step="unload_r1_seeds12") -> list[dict]:
    """The plan's jobs run to their ends, with the locks a launch holds; the ledger's events."""
    locks = {}
    for j in jobs:
        f = os.open(p.file(j["job"], ".lock"), os.O_CREAT | os.O_RDWR)
        L.fcntl.flock(f, L.fcntl.LOCK_EX)
        locks[j["job"]] = f
        j["log"] = str(p.file(j["job"], ".1.log"))
    L.Supervisor({"step": step, "launch": 1, "commit": "c" * 40, "at_once": at_once, "jobs": jobs,
                  "locks": locks}, p).run()
    assert not any(L.held(p.file(j["job"], ".lock")) for j in jobs)
    return p.ledger.events()


def ends(events) -> dict:
    return {e["job"]: e for e in events if e["event"] == "end"}


def run_job(p, s: int, passed: int, then: str) -> dict:
    run = f"nv_unload_r1_seed{s}"
    return {"job": run, "kind": "train", "config": "configs/nv_unload_r1_ppo.yaml",
            "cmd": [sys.executable, "-c", FAKE_RUN,
                                                 str(p.runs / run), str(passed), then]}


def test_starts_ends_and_hours(p, monkeypatch):
    quick(monkeypatch)
    out = p.results / "continue_unload_r1"
    write = f"import time, pathlib; time.sleep(0.4); d = pathlib.Path({str(out)!r}); " \
            "d.mkdir(parents=True, exist_ok=True); (d / 'seed0.json').write_text('x')"
    ev = supervise(p, [
        {"job": "continue_unload_r1/seed0", "kind": "test", "cmd": [sys.executable, "-c", write]},
        {"job": "gate_unload_r1/seed1", "kind": "test", "cmd": [sys.executable, "-c",
                                                                "raise SystemExit(3)"]}])
    e = ends(ev)
    assert e["continue_unload_r1/seed0"]["outcome"] == "done"
    assert 0.4 <= e["continue_unload_r1/seed0"]["hours"] * 3600 < 30
    assert (e["gate_unload_r1/seed1"]["outcome"], e["gate_unload_r1/seed1"]["exit"]) == (
        "crashed", 3)
    s = next(x for x in ev if x["event"] == "start")
    assert s["commit"] == "c" * 40 and s["born"] and not L.alive(s)


@pytest.mark.parametrize("at_once", [1, 2])
def test_at_most_so_many_at_once(p, monkeypatch, at_once):
    quick(monkeypatch)
    ev = supervise(p, [{"job": f"chain_u1_p1/seed{s}", "kind": "test",
                        "cmd": [sys.executable, "-c", "import time; time.sleep(0.2)"]}
                       for s in range(3)], at_once)
    live = most = 0
    for e in ev:
        live += {"start": 1, "end": -1}.get(e["event"], 0)
        most = max(most, live)
    assert most == at_once and len(ends(ev)) == 3


def test_the_2m_stop_in_one_seed_stops_the_other(p, monkeypatch):
    quick(monkeypatch)
    e = ends(supervise(p, [run_job(p, 1, 60, "hang"), run_job(p, 2, 44, "end")]))
    assert {j: x["outcome"] for j, x in e.items()} == {
        "nv_unload_r1_seed1": "stopped_other", "nv_unload_r1_seed2": "stopped_2M"}
    assert e["nv_unload_r1_seed2"]["validations"] == {"1900000": [44, 60], "2000000": [44, 60]}


def test_a_run_that_ignores_the_2m_stop_is_ended(p, monkeypatch):
    quick(monkeypatch)
    e = ends(supervise(p, [run_job(p, 1, 45, "end"), run_job(p, 2, 44, "hang")]))
    assert e["nv_unload_r1_seed2"]["outcome"] == "stopped_2M"
    assert e["nv_unload_r1_seed1"]["outcome"] in ("crashed", "stopped_other")   # (had no model)


def test_the_users_stop_ends_running_and_waiting_jobs(p, monkeypatch):
    import threading
    quick(monkeypatch)
    w = threading.Thread(target=supervise, args=(p, [run_job(p, 1, 60, "hang"),
                                                     run_job(p, 2, 60, "hang")], 1))
    w.start()
    while not p.ledger.path.exists() or len(p.ledger.events()) < 2:
        time.sleep(0.05)
    assert L.stop("enough for today", p, wait_s=20) == 0
    w.join(20)
    ev = p.ledger.events()
    assert ends(ev)["nv_unload_r1_seed1"]["outcome"] == "stopped_by_user" and len(ends(ev)) == 1
    d = next(e for e in ev if e["event"] == "decision")
    assert (d["about"], d["words"]) == ("stop", "enough for today")
    n = ng.State(ng.Facts(ev), None).next()
    assert n.do == "done" and "stopped early" in n.result["headline"]


# --- a lost supervisor ---------------------------------------------------------------------------
def test_an_end_nobody_saw_is_noted_from_the_last_sign_of_life(p, capsys):
    run, t = "nv_unload_r1_seed0", time.time() - 7200
    dead = subprocess.Popen(["true"])
    dead.wait()
    p.ledger.append("start", job=run, step="unload_r1_seed0", kind="train",
                    config="configs/nv_unload_r1_ppo.yaml", pid=dead.pid, born="1",
                    commit=git(p.root, "rev-parse", "HEAD"),
                    boot=L.boot_id(), t=t, log="")
    (p.runs / run).mkdir()
    beat = p.file(run, ".beat")
    beat.write_text("")
    os.utime(beat, (t + 3600, t + 3600))
    n = len(p.ledger.events())
    assert L.current_facts(p, write=False).last(run)["end"]["hours"] == pytest.approx(1.0, abs=1e-3)
    assert len(p.ledger.events()) == n                     # (a dry run only imagines it)
    f = L.current_facts(p, write=True)
    e = p.ledger.events()[-1]
    assert (e["event"], e["outcome"], e["unseen"]) == ("end", "crashed", True)
    assert f.live() == []
    assert L.start("unload_r1_seed0", p, True) == 0        # rerun from scratch, the old one aside
    assert f"{run} -> {run}.ended1" in capsys.readouterr().out
    assert (p.runs / run).is_dir()


def test_a_living_job_is_left_alone(p):
    p.ledger.append("start", job="nv_unload_r1_seed0", step="unload_r1_seed0", kind="train",
                    commit="c" * 40, pid=os.getpid(), born=L.born(os.getpid()), boot=L.boot_id(),
                    t=time.time(), log="")
    assert L.current_facts(p, write=True).live() == ["nv_unload_r1_seed0"]
    assert L.start("unload_r1_seed0", p, True) == 2


# --- the whole way -------------------------------------------------------------------------------
WRAP = textwrap.dedent("""
    import subprocess, sys
    sys.path[:0] = [{tests!r}, {src!r}]
    from _nv_world import script
    L = script("nv_launch")
    L.v44_jobs.take = lambda cmd, *, wait, min_avail_mb, label, say, **popen: \\
        subprocess.Popen(cmd, **popen)
    L.POLL = 0.1
    sys.exit(L.main(sys.argv[1:]))
""")


def test_a_launch_outlives_its_terminal_and_runs_once(p, tmp_path, monkeypatch):
    """`start` in a session that is then killed whole: the job goes on, ends, and is noted."""
    wrap = tmp_path / "wrap.py"
    wrap.write_text(WRAP.format(tests=str(TESTS), src=str(TESTS.parent / "src")))
    monkeypatch.setattr(L, "SUPERVISE", (sys.executable, str(wrap), "supervise"))
    out = p.results / "continue_unload_r1"
    code = f"import time, pathlib; time.sleep(3); d = pathlib.Path({str(out)!r}); " \
           "d.mkdir(parents=True, exist_ok=True); (d / 'seed0.json').write_text('x')"
    monkeypatch.setattr(L, "make_jobs", lambda *a: [{
        "job": "nv_unload_r1_seed0", "kind": "train", "config": "configs/nv_unload_r1_ppo.yaml",
        "cmd": [sys.executable, "-c", code]}])
    monkeypatch.setattr(L, "countable", lambda *a: [])
    pid = os.fork()                                        # the "terminal"
    if pid == 0:
        try:
            os.setsid()
            L.start("unload_r1_seed0", p, dry=False)
            os.killpg(0, signal.SIGKILL)
        finally:
            os._exit(1)
    os.waitpid(pid, 0)
    assert L.held(p.file("nv_unload_r1_seed0", ".lock"))
    assert L.start("unload_r1_seed0", p, dry=True) == 2    # (not twice)
    end = time.time() + 60
    while time.time() < end and not ends(p.ledger.events()):
        time.sleep(0.2)
    ev = p.ledger.events()
    assert [e["event"] for e in ev] == ["opened", "launch", "start", "end"], \
        next(p.logs.glob("*.1.log")).read_text()
    assert ev[1]["sets_lock"] == ng.sha256(p.root / L.nv_sets.LOCK) and ev[2]["launch"] == 1
    assert ev[1]["charge"] == 5.5 and ev[1]["used"] == 2.0
    assert (out / "seed0.json").exists() and ev[3]["hours"] * 3600 >= 3
    plan = json.loads(next(p.logs.glob("*.plan.json")).read_text())
    assert plan["commit"] == ev[1]["commit"] == git(p.root, "rev-parse", "HEAD")
