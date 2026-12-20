"""v4.3's launchers under the machine's job cap, shared with v4.4 (scripts/v43_jobcap.sh, counting
with polypanda.training.v44_jobs): at most two heavy PolyPanda jobs at once, whichever release
started them. On stand-in process listings only: no job is started or read; the shell helper's
tests start bash, the counter on a listing, and `touch`/`sleep` as the "job".

What counts on v4.3's side (a round's trainings and dev evaluations under /usr/bin/time, the raw
ablation, the physics shifts, each forked shift a job (§17 B2, pending the user's approval), the
baselines, the fixtures), each once;
that every v4.3 launcher starting a heavy job waits for a slot through the helper; and the helper:
its count is the module's, an uncountable machine is no slot, it waits at the cap and starts once
a slot frees, its lock (the module's slot lock, shared with v4.4: 2026-12-19) serializes the
launchers' starts and is not held by the job, and a v4.3 start and a v4.4 start never both take
the last slot (tests/test_v44_jobslot.py tests the slot itself)."""

from __future__ import annotations

import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from polypanda.training import v44_jobs as J

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts" / "v43_jobcap.sh"
LAUNCHERS = ["scripts/train_scheduler_v43.sh", "scripts/train_scheduler_raw_v43.sh",
             "scripts/final_cell_v43.sh", "probes/v43_physics_fixture.sh"]
PP = "/home/u/projects/polypanda_v43train"         # a v4.3 checkout
V = f"{PP}/.venv/bin/python"
TRAIN = (f"{V} scripts/train.py --config configs/cell_scheduler_ppo_r1.yaml --seed {{s}} --name "
         f"cell_scheduler_r1_seed{{s}} --runs-dir {PP}/runs")
CELL = (f"{V} scripts/run_v43_cell.py --cell allrl_seed0 --seeds 100 101 --n 30 --jobs 3 --out "
        "results/v4/v43_cell/dev/allrl_seed0_n30_seeds100-101.json")

# A round of scripts/train_scheduler_v43.sh as `ps -eo pid=,ppid=,args=` lists it: the detached
# child, seed 0 training under /usr/bin/time, seed 1's dev evaluation, and seed 2's subshell
# counting the jobs (the counter and its callers are never counted).
ROUND_PS = f"""\
  100     1 bash {PP}/scripts/train_scheduler_v43.sh --round r1
  101   100 bash {PP}/scripts/train_scheduler_v43.sh --round r1
  102   101 /usr/bin/time -v {TRAIN.format(s=0)}
  103   102 {TRAIN.format(s=0)}
  104   100 bash {PP}/scripts/train_scheduler_v43.sh --round r1
  105   104 {V} scripts/evaluate_scheduler_dev.py {PP}/runs/cell_scheduler_r1_seed1 --which final
  106   100 bash {PP}/scripts/train_scheduler_v43.sh --round r1
  107   106 bash {PP}/scripts/train_scheduler_v43.sh --round r1
  108   107 {V} -m polypanda.training.v44_jobs count
"""
# scripts/final_cell_v43.sh running one cell with three parallel shifts (forks of the runner: three
# jobs, §17 B2, pending the user's approval; one job before it).
CELL_PS = f"""\
  200     1 bash -l scripts/final_cell_v43.sh --phase dev
  201   200 {CELL}
  202   201 {CELL}
  203   201 {CELL}
  204   201 {CELL}
"""
ONE_PS = f"  103     1 {TRAIN.format(s=0)}\n"


def P(pid, ppid, args, cwd=PP):
    return J.Proc(pid, ppid, args, cwd)


def pids(procs, **kw):
    return [p.pid for p in J.jobs(procs, **kw)]


# --- what counts on v4.3's side ----------------------------------------------------------------
def test_a_round_counts_its_trainings_and_evaluations_once():
    procs = J.parse_ps(ROUND_PS)
    got = pids(procs, exclude=J.lineage(procs, 108))
    assert got == [103, 105]                    # not the time wrapper, the shells, the counter
    assert not J.fits(len(got))                 # seed 2 waits: two jobs, the cap


def test_a_cells_parallel_shifts_are_each_a_job():
    """§17 B2 (pending the user's approval): each forked shift is a job; a cell at --jobs 3 is
    over the cap by itself (final_cell_v43.sh's MAX_JOBS=3 then needs the free slots)."""
    assert pids(J.parse_ps(CELL_PS)) == [202, 203, 204]
    assert pids(J.parse_ps(CELL_PS)[:2]) == [201]               # the runner before its forks
    assert J.fits(1) and not J.fits(2) and not J.fits(3)


def test_the_physics_fixture_under_nice_counts_once():
    args = ("scripts/run_v43_cell.py --cell fair --seeds 100 101 --n 2 --candidates --visit-times "
            "tests/data/placeholder_timing_a.json --jobs 2 --out tests/data/v43_physics/fair.json")
    procs = [P(300, 1, "bash probes/v43_physics_fixture.sh runs/x"),
             P(301, 300, f"nice -n 19 .venv/bin/python {args}"),       # before nice's exec
             P(302, 300, f".venv/bin/python {args}"),                  # after it
             P(303, 302, f".venv/bin/python {args}")]                  # a fork: §17 B2
    assert pids(procs) == [303]
    assert pids(procs[:3]) == [302]


@pytest.mark.parametrize("script", [
    "scripts/train.py --config configs/cell_scheduler_ppo_r2.yaml --seed 2",
    "scripts/train.py --config configs/cell_scheduler_raw_ppo_r1.yaml --seed 0",
    "scripts/train.py --config configs/cell_scheduler_ppo_launch_smoke.yaml --seed 0",
    "scripts/evaluate_scheduler_dev.py runs/cell_scheduler_r1_seed0 --which final",
    "scripts/evaluate_scheduler_v43.py --set final --one-shot",
    "scripts/v43_baselines.py --jobs 4 --players svf-imm",
    "scripts/v43_feasibility.py --steps 200000",
    "scripts/v43_reference_shifts.py --out tests/data/v43_reference_shifts.json",
    "scripts/run_v43_cell.py --cell fair --seeds 3001 3002 --n 30 --final-shift --jobs 3",
    "scripts/make_v43_sets.py --sets dev",
    "probes/v43_throughput.py --steps 45000",
])
def test_every_v43_job_kind_counts(script):
    assert pids([P(9, 1, f"{V} {script}")]) == [9]
    assert pids([P(9, 1, f"python {script}")]) == [9]                  # relative, its cwd
    assert pids([P(9, 1, f"python {script}", None)]) == [9]            # cwd unknown: counted


@pytest.mark.parametrize("args", [
    f"bash {PP}/scripts/train_scheduler_v43.sh --round r1",            # the launchers themselves
    "bash -l scripts/final_cell_v43.sh --phase final",
    "/usr/bin/time -v .venv/bin/python scripts/train.py --seed 0",     # a wrapper, not Python
    f"{V} scripts/scheduler_round_check.py --round r1 --steps 5000000",
    f"{V} scripts/v43_physics_report.py",
    f"{V} scripts/v43_decision_log.py",
    f"{V} scripts/scheduler_v43_report.py",
    f"{V} -m polypanda.training.v44_jobs count",
    f"{V} -m pytest tests/test_v43_tools.py",
    "/home/u/.venvs/other/bin/python scripts/train.py --config big.yaml",   # another project
])
def test_what_is_not_a_job(args):
    assert pids([P(9, 1, args, None)]) == []


def test_v43_and_v44_share_one_cap():
    """A v4.4 training in its checkout and a v4.3 round's training: two jobs, so neither family's
    launcher starts a third."""
    procs = [P(10, 1, f"{TRAIN.format(s=0)}"),
             P(20, 1, "/home/u/projects/polypanda_v44code/.venv/bin/python scripts/train.py "
                      "--config configs/cell_place_v2_ppo.yaml --seed 0",
               "/home/u/projects/polypanda_v44code")]
    assert pids(procs) == [10, 20] and not J.fits(2)
    assert not J.fits(len(J.jobs(procs + J.parse_ps(CELL_PS))))
    assert not J.fits(None)                                            # not countable: no slot


# --- every v4.3 launcher waits for a slot ---------------------------------------------------------
def test_the_helper_cap_is_the_counters():
    m = re.search(r"^JOBCAP_CAP=(\d+)", HELPER.read_text(), re.M)
    assert m and int(m.group(1)) == J.CAP == 2


def test_the_v43_launchers_are_all_listed():
    found = {str(p.relative_to(ROOT)) for d in ("scripts", "probes")
             for p in (ROOT / d).glob("*.sh") if "v43" in p.name}
    assert found == set(LAUNCHERS) | {"scripts/v43_jobcap.sh"}


@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_every_heavy_job_a_v43_launcher_starts_waits_for_a_slot(launcher):
    text = (ROOT / launcher).read_text()
    assert 'source "$REPO/scripts/v43_jobcap.sh"' in text
    rx = [re.compile(p) for p in J.DEFAULT_PATTERNS]
    starts = 0
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("#"):
            continue
        # 2026-12-19: the helper's own lock and its start are gone; the module's slot starts
        assert not re.search(r"\bjobcap_(lock|wait|start)\b|\bflock\b", s), f"{launcher}: {s}"
        if "--dry-run" in s or not any(r.search(s) for r in rx):
            continue
        # a heavy job (a guard's --dry-run excepted): through jobcap_run, the shared slot
        assert re.search(r"\bjobcap_run ", s), f"{launcher}: {s}"
        starts += 1
    assert starts >= 1


def test_the_helper_starts_through_the_shared_slot():
    """The helper has no lock of its own (v4.3's /tmp/polypanda_v43_jobcap.lock, which v4.4 never
    took): jobcap_run hands the job to the module's slot, run isolated (-I) so the job's
    environment is the launcher's."""
    code = [ln for ln in HELPER.read_text().splitlines() if not ln.lstrip().startswith("#")]
    body = "\n".join(code)
    assert "flock" not in body and "polypanda_v43_jobcap.lock" not in body
    assert '"$PY" -I "$REPO/src/polypanda/training/v44_jobs.py" slot "${opt[@]}" -- "$@"' in body
    assert J.is_slot_holder(f"{V} -I {PP}/src/polypanda/training/v44_jobs.py slot --label "
                            f"scripts/train.py -- /usr/bin/time -v {TRAIN.format(s=0)}")


def test_a_count_that_cannot_be_made_refuses_the_launch():
    for launcher in LAUNCHERS[:3]:
        assert "cannot be counted (polypanda.training.v44_jobs)" in (ROOT / launcher).read_text()


def test_the_memory_checks_stay():
    """The memory rule is final_cell_v43.sh's own (a shift 2 GB, 3 GB kept free, at most
    MAX_JOBS asked for); since §17 B2 (pending the user's approval) the helper's jobcap_plan
    applies it per cell (tests/test_v43_forkaware.py)."""
    text = (ROOT / "scripts/final_cell_v43.sh").read_text()
    assert "MAX_JOBS=3" in text and "PER_JOB_GB=2" in text and "RESERVE_GB=3" in text
    assert 'jobcap_plan "$WANT" "$PER_JOB_GB" "$RESERVE_GB"' in text
    helper = HELPER.read_text()
    assert "free -g" in helper and "JOBCAP_V42_FLOOR_GB=7" in helper


# --- the helper, on listings ----------------------------------------------------------------------
def _env(tmp_path, listing: str | None, py: str = sys.executable) -> dict:
    ps = tmp_path / ("ps.txt" if listing is not None else "no_such_listing.txt")
    if listing is not None:
        ps.write_text(listing)
    return {**os.environ, "REPO": str(ROOT), "PY": py, "V43_JOBCAP_PS": str(ps),
            J.LOCK_ENV: str(tmp_path / "jobslot.lock"), "V43_JOBCAP_POLL": "0.2",
            "V43_JOBCAP_SETTLE": "0", "JOBCAP_LOG": str(tmp_path / "jobcap.log")}


def sh(script: str, env: dict):
    src = f'set -u; source "$REPO/scripts/v43_jobcap.sh"; {script}'
    return subprocess.Popen(["bash", "-c", src], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)


def done(p, timeout=60) -> str:
    out, err = p.communicate(timeout=timeout)
    assert p.returncode == 0, err
    return out


def stop(p):
    os.killpg(p.pid, signal.SIGTERM)
    p.communicate(timeout=30)


def until(cond, timeout=30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def put(tmp_path, listing: str):
    """The machine's listing changes at once (never read half written)."""
    (tmp_path / "ps.new").write_text(listing)
    os.replace(tmp_path / "ps.new", tmp_path / "ps.txt")


def logged(tmp_path, text: str) -> bool:
    log = tmp_path / "jobcap.log"
    return log.exists() and text in log.read_text()


def test_the_helper_counts_as_the_module(tmp_path):
    for listing, n in ((ROUND_PS, 2), (CELL_PS, 3), (ONE_PS, 1), ("", 0)):    # CELL_PS: §17 B2
        assert done(sh("jobcap_count", _env(tmp_path, listing))).strip() == str(n)
        assert len(J.jobs(J.parse_ps(listing))) == n
    assert done(sh("jobcap_count", _env(tmp_path, None))).strip() == "?"          # no listing
    assert done(sh("jobcap_count", _env(tmp_path, "", "/bin/false"))).strip() == "?"
    out = done(sh('for n in 0 1 2 "?"; do jobcap_fits "$n" && echo "$n fits"; done; :',
                  _env(tmp_path, "")))
    assert out.split("\n")[:-1] == ["0 fits", "1 fits"]


def test_the_helper_waits_at_the_cap_then_starts(tmp_path):
    env = _env(tmp_path, ROUND_PS + CELL_PS)                           # 5 jobs (§17 B2)
    mark = tmp_path / "mark"
    p = sh(f'jobcap_run touch {mark} {tmp_path}/job.py; echo "rc=$?"', env)
    try:
        assert until(lambda: logged(tmp_path, f"{tmp_path}/job.py: waiting for a job slot: "
                                              "5 jobs on the machine, at most 2 at once"))
        put(tmp_path, ROUND_PS)                                        # two: still the cap
        assert until(lambda: logged(tmp_path, "waiting for a job slot: 2 jobs on the machine"))
        assert p.poll() is None and not mark.exists()
    except BaseException:
        stop(p)
        raise
    put(tmp_path, ONE_PS)                                              # one job left: a slot
    assert done(p).strip() == "rc=0" and mark.exists()


def test_an_uncountable_machine_is_no_slot(tmp_path):
    mark = tmp_path / "mark"
    p = sh(f"jobcap_run touch {mark}", _env(tmp_path, None))          # no listing to read
    try:
        assert until(lambda: logged(tmp_path, "waiting for a job slot: ? jobs"))
        assert p.poll() is None and not mark.exists()
    finally:
        stop(p)
    assert not mark.exists()


def test_the_lock_serializes_the_starts_and_the_job_does_not_hold_it(tmp_path):
    env = _env(tmp_path, "")
    lock = tmp_path / "jobslot.lock"
    mark = tmp_path / "mark"
    with open(lock, "a") as f:                                         # another launcher's start
        fcntl.flock(f, fcntl.LOCK_EX)
        p = sh(f"jobcap_run touch {mark}", env)
        time.sleep(1.5)
        assert p.poll() is None and not mark.exists()
        fcntl.flock(f, fcntl.LOCK_UN)
    done(p)
    assert mark.exists()
    # a long job: the lock is free while it runs; its exit status is the helper's
    started = tmp_path / "started"
    p = sh(f'jobcap_run sh -c "touch {started}; sleep 4; exit 7"; echo "rc=$?"', env)
    assert until(started.exists)

    def lock_free() -> bool:
        with open(lock, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(f, fcntl.LOCK_UN)
            return True

    assert until(lock_free, 3.0) and p.poll() is None                  # the job still running
    assert done(p).strip() == "rc=7"


def test_a_v43_start_and_a_v44_start_never_both_take_the_last_slot(tmp_path):
    """The race closed on 2026-12-19. One job on the machine; a v4.3 launcher's jobcap_run and a
    v4.4 launcher's start (`v44_jobs.py slot`, as launch_place_v2.sh's train() runs it) queue on
    the lock together. Each stand-in job puts itself on the listing as a training when it starts.
    Exactly one starts; the other waits at the cap and starts once the first has ended."""
    env = {**_env(tmp_path, ONE_PS), "V43_JOBCAP_SETTLE": "10"}
    ps, lock = tmp_path / "ps.txt", tmp_path / "jobslot.lock"

    def job(who: str) -> str:
        return (f'echo "$$ 1 python scripts/train.py --who {who}" >> {ps}; '
                f"touch {tmp_path}/{who}.started; "
                f"while [ ! -e {tmp_path}/{who}.stop ]; do sleep 0.05; done")

    def started() -> list[str]:
        return [w for w in ("v43", "v44") if (tmp_path / f"{w}.started").exists()]

    procs = []
    try:
        with open(lock, "a") as f:                     # both queue behind a third start
            fcntl.flock(f, fcntl.LOCK_EX)
            procs.append(sh(f"jobcap_run sh -c '{job('v43')}'", env))
            procs.append(subprocess.Popen(
                [sys.executable, "-I", str(ROOT / "src/polypanda/training/v44_jobs.py"), "slot",
                 "--label", "v44", "--log", str(tmp_path / "jobcap.log"), "--poll", "0.2",
                 "--settle", "10", "--ps", str(ps), "--", "sh", "-c", job("v44")],
                env=env, start_new_session=True))
            time.sleep(1.0)
            assert started() == []
            fcntl.flock(f, fcntl.LOCK_UN)
        assert until(lambda: len(started()) == 1)
        first = started()[0]
        other = "v44" if first == "v43" else "v43"
        assert until(lambda: logged(tmp_path, "waiting for a job slot: 2 jobs on the machine, "
                                              "at most 2 at once"))
        time.sleep(1.0)
        assert started() == [first]                   # still: the cap holds across families
        (tmp_path / f"{first}.stop").touch()          # the first ends and leaves the listing
        put(tmp_path, "".join(ln for ln in ps.read_text().splitlines(True)
                              if f"--who {first}" not in ln))
        assert until(lambda: started() == ["v43", "v44"])
        (tmp_path / f"{other}.stop").touch()
        for p in procs:
            p.wait(timeout=30)
            assert p.returncode == 0
    finally:
        for w in ("v43", "v44"):
            (tmp_path / f"{w}.stop").touch()
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
