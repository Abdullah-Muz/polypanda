"""The machine's job slot (polypanda.training.v44_jobs: `take`, `run`, `slot`; 2026-12-19), shared
by v4.3's and v4.4's launchers and runners: the jobs are counted and the job started under one
lock, held until the job is on the process list. On stand-in process listings (a file re-read at
each look; each stand-in job puts itself on it as it starts) and a real flock on a temporary
lock file; no heavy process is started. The same file, byte for byte, on v43-jobcap2 and
v44-jobslot, as the module is."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from polypanda.training import v44_jobs as J

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "polypanda" / "training" / "v44_jobs.py"
PP = "/home/u/projects/polypanda_x"
ONE = "  103     1 python scripts/train.py --config a.yaml --seed 0\n"
TWO = ONE + "  104     1 python scripts/evaluate_chain_v44.py s.json --seed 1\n"


def until(cond, timeout=30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def rig(tmp_path):
    ps = tmp_path / "ps.txt"
    ps.write_text(ONE)
    r = SimpleNamespace(tmp=tmp_path, ps=ps, lock=tmp_path / "jobslot.lock",
                        log=tmp_path / "slot.log", said=[], procs=[])
    yield r
    for p in list(tmp_path.glob("*.started")):
        (tmp_path / p.name.replace(".started", ".stop")).touch()
    for p in r.procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                p.kill()
            p.wait(timeout=30)


def listing(r):
    return lambda: J.parse_ps(r.ps.read_text())


def kw(r, **over) -> dict:
    """take()'s arguments on the rig: its lock, its listing, short waits."""
    return {"lock": r.lock, "ps": listing(r), "poll": 0.1, "settle": 10.0,
            "say": r.said.append, "start_new_session": True, **over}


def job(r, who: str) -> list[str]:
    """A stand-in job: it puts itself on the listing as a training, marks itself started and runs
    until told to stop."""
    return ["sh", "-c", f'echo "$$ 1 python scripts/train.py --who {who}" >> {r.ps}; '
                        f"touch {r.tmp}/{who}.started; "
                        f"while [ ! -e {r.tmp}/{who}.stop ]; do sleep 0.05; done"]


def started(r, *who) -> list[str]:
    return [w for w in who if (r.tmp / f"{w}.started").exists()]


def ends(r, who: str) -> None:
    """The job stops and leaves the listing."""
    (r.tmp / f"{who}.stop").touch()
    text = "".join(ln for ln in r.ps.read_text().splitlines(True) if f"--who {who}" not in ln)
    (r.tmp / "ps.new").write_text(text)
    os.replace(r.tmp / "ps.new", r.ps)


def lock_free(path: Path) -> bool:
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(f, fcntl.LOCK_UN)
        return True


def cli(r, who: str, *extra: str, cmd: list[str] | None = None) -> subprocess.Popen:
    """A shell launcher's start, as scripts/v43_jobcap.sh and launch_{place,unload}_v2.sh run it."""
    p = subprocess.Popen([sys.executable, "-I", str(MODULE), "slot", "--label", who, "--log",
                          str(r.log), "--poll", "0.1", "--settle", "10", "--lock", str(r.lock),
                          "--ps", str(r.ps), *extra, "--", *(cmd or job(r, who))],
                         start_new_session=True)
    r.procs.append(p)
    return p


def in_thread(r, who: str, **over):
    """A Python runner's start (take, in this process), in a thread: (thread, [its Popen])."""
    out: list = []

    def go():
        p = J.take(job(r, who), **kw(r, **over))
        out.append(p)
        if p is not None:
            r.procs.append(p)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t, out


# --- what the counter leaves out ------------------------------------------------------------------
def test_a_slot_holder_is_never_a_job_its_job_is():
    """A launcher waiting in `slot` names its job's script on its command line, but only the job
    it starts counts, once it runs (2026-12-19)."""
    waiting = [
        J.Proc(500, 1, f"{PP}/.venv/bin/python -I {PP}/src/polypanda/training/v44_jobs.py slot "
                       "--label s0 -- nice -n 10 /usr/bin/time -v .venv/bin/python "
                       "scripts/train.py --seed 0", PP),
        J.Proc(600, 1, ".venv/bin/python -m polypanda.training.v44_jobs slot -- .venv/bin/python "
                       "scripts/run_v43_cell.py --cell fair --jobs 3", PP),
        J.Proc(103, 1, f"{PP}/.venv/bin/python scripts/evaluate_chain_v44.py s.json", PP)]
    assert [p.pid for p in J.jobs(waiting)] == [103]
    assert J.fits(len(J.jobs(waiting)))
    running = waiting + [
        J.Proc(501, 500, "/usr/bin/time -v .venv/bin/python scripts/train.py --seed 0", PP),
        J.Proc(502, 501, ".venv/bin/python scripts/train.py --seed 0", PP),
        J.Proc(503, 502, ".venv/bin/python scripts/train.py --seed 0", PP)]     # a worker
    assert [p.pid for p in J.jobs(running)] == [103, 502]
    assert J.visible(running, 500) and not J.visible(waiting, 500)
    for args in ("python scripts/train.py polypanda/training/v44_jobs.py",
                 "python -m pytest tests/test_v44_jobs.py", "python scripts/train.py -m x"):
        assert not J.is_slot_holder(args)
    assert J.is_slot_holder("python -m polypanda.training.v44_jobs count")


def test_the_counter_leaves_out_the_waiting_launcher():
    """The launcher counting (and its ancestors) is never counted, even when its own command line
    looks like a job's."""
    me = os.getpid()
    procs = J.parse_ps(f"  {me}   700 python scripts/evaluate_place_v2.py --x\n"
                       "  700     1 bash scripts/launch_place_v2.sh seeds\n" + TWO)
    assert J.count_now(lambda: procs) == 2
    assert J.count_now(lambda: procs, me=999) == 3          # another caller: this one counts

    def broken():
        raise OSError("no ps")

    assert J.count_now(broken) is None


def test_the_lock_file_is_the_home_directorys():
    assert J.lock_path({}) == Path.home() / ".cache" / "polypanda" / "jobslot.lock"
    assert J.lock_path({J.LOCK_ENV: "/x/y.lock"}) == Path("/x/y.lock")


# --- the protocol ---------------------------------------------------------------------------------
def test_a_start_releases_the_lock_once_the_job_is_listed(rig):
    rig.lock = rig.tmp / "new_dir" / "jobslot.lock"          # its directory is made
    t0 = time.monotonic()
    p = J.take(job(rig, "a"), **kw(rig, settle=20.0))
    rig.procs.append(p)
    assert time.monotonic() - t0 < 10 and p.poll() is None
    assert lock_free(rig.lock)
    assert until(lambda: started(rig, "a") == ["a"])   # (listed first, then marked started)
    assert J.count_now(listing(rig)) == 2
    assert rig.said == ["a job slot: 1 jobs on the machine before it, at most 2 at once; "
                        "starting"]
    ends(rig, "a")
    assert p.wait(timeout=30) == 0


def test_a_start_releases_the_lock_after_the_timeout(rig):
    """A job never listed (here not a job at all) holds the lock `settle` seconds at most; and it
    never holds the lock itself."""
    t0 = time.monotonic()
    p = J.take(["sleep", "30"], **kw(rig, settle=1.0))
    rig.procs.append(p)
    took = time.monotonic() - t0
    assert 1.0 <= took < 10 and p.poll() is None
    assert lock_free(rig.lock)
    assert rig.said[-1] == "the lock released: the job is not listed after 1 s"
    p.kill()
    p.wait(timeout=30)
    p = J.take(["true"], **kw(rig, settle=20.0))
    assert p.wait(timeout=30) == 0 and lock_free(rig.lock)
    assert rig.said[-1] == "the lock released: the job ended before it was listed"


def test_the_lock_serialises_two_starts_from_different_families(rig):
    """One job on the machine: a shell launcher's start (`slot`, v4.3's jobcap_run or a v4.4
    launcher) and a Python runner's (take) queue on the lock together. Exactly one starts; the
    other waits at the cap, then starts once the first has ended."""
    with open(rig.lock, "a") as f:                          # both queue behind a third start
        fcntl.flock(f, fcntl.LOCK_EX)
        cli(rig, "sh")
        t, out = in_thread(rig, "py")
        time.sleep(1.0)
        assert started(rig, "sh", "py") == []
        fcntl.flock(f, fcntl.LOCK_UN)
    assert until(lambda: len(started(rig, "sh", "py")) == 1)
    first = started(rig, "sh", "py")[0]
    other = "py" if first == "sh" else "sh"
    waiting = "waiting for a job slot: 2 jobs on the machine, at most 2 at once"
    assert until(lambda: any(waiting in m for m in rig.said)
                 or (rig.log.exists() and waiting in rig.log.read_text()))
    time.sleep(1.0)
    assert started(rig, "sh", "py") == [first]
    ends(rig, first)
    assert until(lambda: len(started(rig, "sh", "py")) == 2)
    assert J.count_now(listing(rig)) == 2
    ends(rig, other)
    t.join(timeout=30)
    assert out and out[0] is not None
    for p in rig.procs:
        assert p.wait(timeout=30) == 0


def test_two_python_starts_on_one_free_slot_start_one(rig):
    """The race inside one family too: two runners at once, one slot."""
    with open(rig.lock, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        a = in_thread(rig, "a")
        b = in_thread(rig, "b")
        time.sleep(0.5)
        fcntl.flock(f, fcntl.LOCK_UN)
    assert until(lambda: len(started(rig, "a", "b")) == 1)
    time.sleep(1.0)
    assert len(started(rig, "a", "b")) == 1
    first = started(rig, "a", "b")[0]
    ends(rig, first)
    assert until(lambda: len(started(rig, "a", "b")) == 2)
    ends(rig, "b" if first == "a" else "a")
    for t, _ in (a, b):
        t.join(timeout=30)


def test_a_crash_while_holding_the_lock_does_not_wedge_the_next_start(rig):
    """flock goes with its holder's process: a launcher killed while it holds the lock (here a
    bare holder, then a `slot` killed while it settles) frees it at once."""
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl, sys, time; "
                               f"f = open({str(rig.lock)!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX); "
                               "print('held', flush=True); time.sleep(300)"],
                              stdout=subprocess.PIPE, text=True, start_new_session=True)
    rig.procs.append(holder)
    assert holder.stdout.readline().strip() == "held"
    t, out = in_thread(rig, "a")
    time.sleep(1.0)
    assert out == [] and started(rig, "a") == []             # it waits on the holder
    holder.kill()
    t.join(timeout=10)
    assert out and until(lambda: started(rig, "a") == ["a"])
    ends(rig, "a")
    # a `slot` killed (SIGKILL: no clean-up) while it holds the lock for a job never listed
    p = cli(rig, "k", "--settle", "60", cmd=["sleep", "300"])
    assert until(lambda: rig.log.exists() and "k: a job slot" in rig.log.read_text())
    assert not lock_free(rig.lock)
    os.killpg(p.pid, signal.SIGKILL)
    p.wait(timeout=30)
    assert until(lambda: lock_free(rig.lock), 5.0)
    q = J.take(["true"], **kw(rig))
    assert q.wait(timeout=30) == 0


def test_no_slot_without_waiting_starts_nothing(rig):
    rig.ps.write_text(TWO)
    assert J.take(job(rig, "a"), **kw(rig, wait=False)) is None
    assert J.run(job(rig, "a"), **kw(rig, wait=False)) == J.NO_SLOT
    p = cli(rig, "a", "--no-wait")
    assert p.wait(timeout=30) == J.NO_SLOT == 75
    assert started(rig, "a") == [] and lock_free(rig.lock)
    assert rig.said[0] == "no job slot: 2 jobs on the machine, at most 2 at once"


def test_an_uncountable_machine_or_too_little_memory_is_no_slot(rig):
    def broken():
        raise OSError("ps failed")

    assert J.take(job(rig, "a"), **kw(rig, wait=False, ps=broken)) is None
    assert rig.said[-1] == "no job slot: ? jobs on the machine, at most 2 at once"
    assert J.take(job(rig, "a"), **kw(rig, wait=False, min_avail_mb=2000,
                                      mem=lambda: 1000)) is None
    assert rig.said[-1] == ("no job slot: 1 jobs on the machine, at most 2 at once; 1000 MB "
                            "available, 2000 needed")
    assert J.take(job(rig, "a"), **kw(rig, wait=False, min_avail_mb=2000,
                                      mem=lambda: None)) is None
    assert started(rig, "a") == []
    p = J.take(job(rig, "a"), **kw(rig, wait=False, min_avail_mb=2000, mem=lambda: 3000))
    rig.procs.append(p)
    assert p is not None and until(lambda: started(rig, "a") == ["a"])
    ends(rig, "a")
    assert p.wait(timeout=30) == 0


def test_waiting_counts_again_until_a_slot_frees(rig):
    rig.ps.write_text(TWO)
    t, out = in_thread(rig, "a")
    assert until(lambda: sum("waiting for a job slot: 2 jobs" in m for m in rig.said) >= 2)
    assert out == [] and until(lambda: lock_free(rig.lock), 5.0)   # not held while waiting
    rig.ps.write_text(ONE)
    t.join(timeout=30)
    assert out and until(lambda: started(rig, "a") == ["a"])
    ends(rig, "a")


def test_the_command_line_passes_the_jobs_status_and_signals(rig):
    rig.ps.write_text("")
    assert cli(rig, "x", cmd=["sh", "-c", "exit 7"]).wait(timeout=30) == 7
    assert cli(rig, "x", cmd=["sh", "-c", "kill -TERM $$"]).wait(timeout=30) == 128 + 15
    assert cli(rig, "x", cmd=["/no/such/program"]).wait(timeout=30) == 127
    p = cli(rig, "t")
    assert until(lambda: started(rig, "t") == ["t"])
    time.sleep(1.5)                                         # listed: the slot waits on its job
    os.kill(p.pid, signal.SIGTERM)                          # the wrapper only: passed on
    assert p.wait(timeout=30) == 128 + 15
    bad = subprocess.run([sys.executable, "-I", str(MODULE), "slot", "--label", "x", "true"],
                         capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "usage" in bad.stderr
