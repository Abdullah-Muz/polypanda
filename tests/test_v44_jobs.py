"""v4.4 plumbing: the jobs that count against section 9's cap of two processes
(polypanda.training.v44_jobs), on stand-in process listings. The cap counts trainings,
evaluations, probes and v4.2/v4.3 cell shifts (not only `scripts/train.py`), each job once:
wrappers (`/usr/bin/time`, `uv run`, `bash`) and a job's own workers are not jobs; a cell
runner's `--jobs N` forks are each a job (§17 B2, pending the user's approval). The section 17
choices B2-B6 (pending the user's approval) are pinned at the end. The same file, byte for byte,
on v44-code and v43-train-ready, as the module is."""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

from polypanda.training import v44_jobs as J

VENV = "/home/u/projects/polypanda/.venv/bin/python"
# a listing as `ps -eo pid=,ppid=,args=` prints it: a v4.4 training under /usr/bin/time with its
# four SubprocVecEnv workers (forkserver: their own command line), a v4.2 cell stage started by
# its shell wrapper through `uv run`, forking three shifts of the same command line (three jobs,
# §17 B2), an unload evaluator, an unrelated project's Python and this machine's own tools.
PS = f"""\
  100     1 bash scripts/launch_unload_v2.sh pilot
  101   100 /usr/bin/time -v .venv/bin/python scripts/train.py --config c.yaml --seed 0
  102   101 .venv/bin/python scripts/train.py --config c.yaml --seed 0
  103   102 .venv/bin/python -c from multiprocessing.forkserver import main; main(8, 9)
  104   103 .venv/bin/python -c from multiprocessing.forkserver import main; main(8, 9)
  200     1 bash -l scripts/dev_cell_v42.sh --cells fair v42_seed0
  201   200 uv run python scripts/run_v42_cell.py --cell v41style_seed0 --jobs 3
  202   201 {VENV} scripts/run_v42_cell.py --cell v41style_seed0 --jobs 3
  203   202 {VENV} scripts/run_v42_cell.py --cell v41style_seed0 --jobs 3
  204   202 {VENV} scripts/run_v42_cell.py --cell v41style_seed0 --jobs 3
  205   202 {VENV} scripts/run_v42_cell.py --cell v41style_seed0 --jobs 3
  300     1 nice -n 19 bash -c cd x && python3 scripts/evaluate_unload_v44.py eval_sets/a.json
  301   300 python3 scripts/evaluate_unload_v44.py eval_sets/a.json --actor script --out o.json
  400     1 /home/u/.venvs/other/bin/python -u experiments/E9/run.py smoke
  500     1 /usr/bin/python3 /usr/share/unattended-upgrades/unattended-upgrade-shutdown
  600     1 grep -E scripts/train.py
"""


def test_each_job_once_wrappers_and_workers_not_counted():
    got = J.jobs(J.parse_ps(PS))
    assert [p.pid for p in got] == [102, 203, 204, 205, 301]     # §17 B2: the stage's 3 forks


def test_the_old_count_was_trainings_only():
    """`pgrep -fc scripts/train.py` (launch_place_v2.sh before) saw neither the cell shift nor
    the evaluation, and counted the time wrapper and grep: the patterns now cover them."""
    procs = J.parse_ps(PS)
    assert sum("scripts/train.py" in p.args for p in procs) == 3          # 101, 102 and grep
    assert [p.pid for p in J.jobs(procs, (r"scripts/train\.py",))] == [102]


@pytest.mark.parametrize("args, counted", [
    ("python scripts/train.py --config c.yaml", True),
    ("python scripts/evaluate_chain_v44.py s.json --one-shot", True),
    ("python scripts/evaluate_unload_final_v44.py --actor script", True),
    ("python scripts/evaluate_cell.py --cell x", True),
    ("python scripts/run_v42_cell.py --cell x", True),
    ("python scripts/run_test_cell.py --place script", True),
    ("python scripts/measure_unload_g.py --out g.json", True),
    ("python scripts/measure_present_tolerance.py --out t.json", True),
    ("python scripts/probe_unload_present.py --pilot-probe A", True),
    ("python probes/ur2_pilot_reading.py runs/x@final --n 100", True),
    ("python probes/place_v2_low_z.py --run x", True),
    ("python scripts/make_place_v2_offcentre.py rollouts", True),
    ("python scripts/draw_v44_sets.py unload_dev_v2", True),
    ("python -m polypanda.evaluation.v44_gates unload-pilot --in s", False),   # a reading only
    ("python -m pytest tests/test_v44_jobs.py", False),
    ("python scripts/aggregate_results.py", False),
    ("bash scripts/train.py", False),                                       # not Python
])
def test_the_default_patterns(args, counted):
    assert bool(J.jobs([J.Proc(9, 1, args)])) is counted


def test_patterns_configurable(monkeypatch):
    assert J.patterns_from(None, {}) == J.DEFAULT_PATTERNS
    assert J.patterns_from(["a", "b"], {J.ENV_VAR: "c"}) == ("a", "b")
    assert J.patterns_from(None, {J.ENV_VAR: r"x\.py;;y\.py"}) == (r"x\.py", r"y\.py")
    assert J.patterns_from(None, {J.ENV_VAR: "x\n\ny"}) == ("x", "y")
    with pytest.raises(re.error):
        J.patterns_from(["("], {})
    procs = J.parse_ps(PS)
    assert [p.pid for p in J.jobs(procs, (r"scripts/run_v42_cell\.py",))] == [203, 204, 205]
    # another project's Python never counts, even under a pattern made for it (v44-proccap)
    assert J.jobs(procs, (r"experiments/\w+/run\.py",)) == []


def test_excluded_pid_is_not_counted():
    procs = J.parse_ps(PS)
    assert [p.pid for p in J.jobs(procs, exclude={102})] == [203, 204, 205, 301]
    assert [p.pid for p in J.jobs(procs, exclude={202})] == [102, 301]   # and its forks with it


def test_cli_on_a_listing(tmp_path):
    ps = tmp_path / "ps.txt"
    ps.write_text(PS)
    out = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count",
                          "--ps", str(ps), "--list"], capture_output=True, text=True, check=True)
    lines = out.stdout.splitlines()
    assert lines[0] == "5" and sum(ln.startswith("job: ") for ln in lines) == 5
    assert sum("[a fork of 202: each fork a job, §17 B2]" in ln for ln in lines) == 3
    out = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count",
                          "--ps", str(ps), "--pattern", r"scripts/train\.py"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.split()[0] == "1"
    bad = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count",
                          "--ps", str(ps), "--pattern", "("], capture_output=True, text=True)
    assert bad.returncode == 2 and "bad job pattern" in bad.stderr


def test_this_machine_counts_without_error():
    assert J.jobs(J.machine_ps()) is not None


# --- section 17's choices B2-B6 (each pending the user's approval) ------------------------------
PP = "/home/u/projects/polypanda_v43train"
PY = f"{PP}/.venv/bin/python"


def P(pid, ppid, args, cwd=PP):
    return J.Proc(pid, ppid, args, cwd)


def pids(procs, **kw):
    return [p.pid for p in J.jobs(procs, **kw)]


def stage(runner: str, n_forks: int, pid: int = 300, cmd_extra: str = "--jobs 3") -> list:
    """A cell stage as `ps -eo pid=,ppid=,args=` lists it under Python 3.12's fork start method
    (seen on this machine: a `multiprocessing.Pool(N, maxtasksperchild=1)`'s workers carry the
    runner's own command line, the runner their parent, and a finished worker is replaced by a
    new pid): bash -> the runner -> `n_forks` forks."""
    cmd = f"{PY} scripts/{runner} --cell fair --seeds 3001 3002 3003 --n 30 {cmd_extra}"
    return [P(pid - 1, 1, "bash -l scripts/final_cell_v43.sh --phase final"),
            P(pid, pid - 1, cmd),
            *(P(pid + 1 + k, pid, cmd) for k in range(n_forks))]


@pytest.mark.parametrize("runner", ["run_v42_cell.py", "run_v43_cell.py", "run_test_cell.py"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_b2_each_fork_of_a_cell_stage_is_a_job(runner, n):
    """§17 B2 (pending the user's approval): each of a `--jobs N` cell stage's forks runs one cell
    shift, so each is a job; the runner is not counted beside them."""
    procs = stage(runner, n)
    assert pids(procs) == [301 + k for k in range(n)]
    assert J.fits(len(J.jobs(procs))) is (n == 1)       # a stage at --jobs 2 fills the cap alone


@pytest.mark.parametrize("runner", ["run_v42_cell.py", "run_v43_cell.py", "run_test_cell.py"])
def test_b2_a_runner_without_forks_is_one_job(runner):
    """Planning, between two shifts (a finished fork replaced), writing its result: one job."""
    assert pids(stage(runner, 0)) == [300]


def test_b2_only_the_runners_own_forks():
    """A fork is the runner's child with the runner's own command line: a grandchild, a child
    with another command line (a forkserver, a resource tracker) or another runner's process is
    not one of its forks; and a training's forks stay its workers (B2 names cell shifts only)."""
    procs = stage("run_v43_cell.py", 2) + [
        P(310, 301, f"{PY} scripts/run_v43_cell.py --cell fair --seeds 3001 3002 3003 --n 30 "
                    "--jobs 3"),                                       # a fork's own child
        P(311, 300, f"{PY} -c from multiprocessing.resource_tracker import main;main(5)"),
        P(400, 1, f"{PY} scripts/train.py --config c.yaml --seed 0"),
        P(401, 400, f"{PY} scripts/train.py --config c.yaml --seed 0"),           # a fork
        P(402, 400, f"{PY} -c from multiprocessing.forkserver import main; main(8, 9)")]
    assert pids(procs) == [301, 302, 400]


def test_b2_two_stages_and_a_training():
    """Two v4.2/v4.3 stages side by side, each its own forks, beside a training."""
    procs = (stage("run_v42_cell.py", 2, 300) + stage("run_v43_cell.py", 1, 500)
             + [P(700, 1, f"{PY} scripts/train.py --seed 1")])
    assert pids(procs) == [301, 302, 501, 700]


def test_b2_wrappers_still_count_once():
    """uv run -> the .venv's Python (the runner) -> its forks: the forks only, the wrapper never."""
    cmd = "scripts/run_v42_cell.py --cell v41style_seed0 --seeds 4 5 6 --n 30 --jobs 2"
    procs = [P(100, 1, f"uv run python {cmd}"), P(101, 100, f"{PY} {cmd}"),
             P(102, 101, f"{PY} {cmd}"), P(103, 101, f"{PY} {cmd}")]
    assert pids(procs) == [102, 103]


def test_b2_the_caller_and_its_stage_never_counted():
    """A runner's own lineage (its forks included) is left out whole, as any job's workers."""
    procs = stage("run_v43_cell.py", 3)
    assert pids(procs, exclude=J.lineage(procs, 300)) == []
    assert pids(procs, exclude={302}) == [301, 303]       # an excluded fork alone is left out


def test_b2_fork_rule_configurable():
    procs = stage("run_v43_cell.py", 3)
    assert pids(procs, fork_jobs=()) == [300]             # the rule before §17 B2
    assert J.FORK_JOBS == (r"scripts/run_\w*cell\w*\.py\b",)


def test_b2_the_started_stage_is_visible():
    """The slot's settle step sees a stage once its runner or a fork is listed."""
    procs = stage("run_v43_cell.py", 2)
    assert J.visible(procs, 300) and J.visible(procs, 299)
    assert J.visible(stage("run_v43_cell.py", 0), 300)


def test_b2_a_stage_asks_for_its_slots(tmp_path):
    """`take(slots=N)` / `slot --slots N`: a stage at --jobs N starts only with N free slots."""
    one = lambda: J.parse_ps(f"  9     1 {PY} scripts/train.py --seed 0\n")      # noqa: E731
    said: list[str] = []
    kw = {"lock": tmp_path / "jobslot.lock", "poll": 0.01, "settle": 0.5, "say": said.append}
    assert J.take(["true"], ps=one, slots=2, wait=False, **kw) is None
    assert said[-1] == "no 2 job slots: 1 jobs on the machine, at most 2 at once"
    p = J.take(["true"], ps=lambda: [], slots=2, **kw)
    assert p.wait(timeout=30) == 0
    assert said[-2] == "2 job slots: 0 jobs on the machine before it, at most 2 at once; starting"
    for bad in (0, 3):
        with pytest.raises(ValueError, match="slots"):
            J.take(["true"], ps=lambda: [], slots=bad, **kw)
    ps = tmp_path / "ps.txt"
    ps.write_text(f"  9     1 {PY} scripts/train.py --seed 0\n")
    base = [sys.executable, "-m", "polypanda.training.v44_jobs", "slot", "--lock",
            str(tmp_path / "jobslot.lock"), "--ps", str(ps), "--no-wait"]
    assert subprocess.run([*base, "--slots", "2", "--", "true"], capture_output=True,
                          text=True).returncode == J.NO_SLOT
    assert subprocess.run([*base, "--slots", "1", "--", "true"], capture_output=True,
                          text=True).returncode == 0
    bad = subprocess.run([*base, "--slots", "3", "--", "true"], capture_output=True, text=True)
    assert bad.returncode == 2 and "--slots 3" in bad.stderr


@pytest.mark.parametrize("args", [
    "-m polypanda.evaluation.v44_gates unload-pilot --in s.json",
    "-m polypanda.evaluation.v44_gates place-lock --in s.json --dry-run",
    "-m polypanda.evaluation.v44_ledger status",
    "-m polypanda.evaluation.v44_ledger record --kind drawn --ref abc",
    "-m polypanda.evaluation.v44_writeup --out w.md",
    "scripts/run_place_v2_pilot_probes.py --run r --out-dir o --dry-run",
    "scripts/run_unload_v2_pilot_probes.py --run r --out-dir o --dry-run",
    "scripts/run_place_v2_reported_probes.py --dry-run",
    "scripts/run_place_v2_replay_models.py --dry-run",
    "scripts/v44_lock_reads.py place_v2 --round 1 --dry-run",
])
def test_b3_gate_readers_and_dry_runs_are_not_jobs(args):
    """§17 B3 (pending the user's approval): (i), as the counter already has it: the gate
    readers, the ledger, the write-up and the launchers' and runners' `--dry-run` checks run no
    physics and are not jobs (docs/v4_4_RUN_ORDER.md, "What is free")."""
    assert pids([P(9, 1, f"{PY} {args}")]) == []
    assert pids([P(9, 1, f"bash scripts/launch_place_v2.sh {args}")]) == []   # a launcher


def test_b3_a_matched_script_counts_whatever_its_options():
    """The counter reads no options: a cell runner's own `--dry-run` (v4.3's final-shift check)
    is counted, the safe side; B3's readers are the ones no pattern names."""
    assert pids([P(9, 1, f"{PY} scripts/run_v43_cell.py --cell fair --seeds 3001 3002 3003 "
                         "3004 3005 3006 --final-shift --dry-run")]) == [9]


@pytest.mark.parametrize("script", [
    "record_cell.py", "record_demo.py", "record_door_demos.py", "record_insertion_demos.py",
    "record_line_door.py", "record_pick_compare.py", "record_recovery.py", "record_v41_short.py",
    "record_v42_clip.py", "record_v42_shift.py", "render_keyed_part.py", "render_test_cell.py",
    "render_cell_video.py",
])
def test_b4_the_clip_recorders_and_renderers_count(script):
    """§17 B4 (pending the user's approval): every scripts/record_*.py and render_*.py on
    clip-overlay-work and v42-figures (their names as of 2026-12-19) runs the simulation: a job."""
    assert pids([P(9, 1, f"{PY} scripts/{script} --out clip.mp4")]) == [9]
    assert pids([P(9, 1, f"python scripts/{script}", None)]) == [9]       # cwd unknown: counted
    assert pids([P(9, 1, f"/home/u/.venvs/other/bin/python scripts/{script}", "/home/u/x")]) == []


def test_b4_patterns_added_none_dropped():
    pats = J.DEFAULT_PATTERNS
    assert r"scripts/record_\w+\.py\b" in pats and r"scripts/render_\w+\.py\b" in pats
    assert r"scripts/(?:render_cell_video|record_v42_shift)\.py\b" in pats    # kept as it was


@pytest.mark.parametrize("args", [
    "-m pytest tests/test_v44_jobs.py",
    "-m pytest -q tests/test_v43_tools.py -k preflight",
    "-m pytest",
])
def test_b5_pytest_itself_is_not_a_job(args):
    """§17 B5 (pending the user's approval): (i), as now: pytest itself is not a job (v4.2's
    suites ran under their own limit, nice 19 and at most 4 pytest processes)."""
    assert pids([P(9, 1, f"{PY} {args}")]) == []
    entry = f"/home/u/projects/polypanda/.venv/bin/pytest{args.removeprefix('-m pytest')}"
    assert pids([P(9, 1, entry)]) == []                    # the pytest entry point: not Python


def test_b5_a_job_a_test_starts_counts():
    """...but a training (or any job) a test starts counts as that job, its pytest parent not."""
    procs = [P(10, 1, f"{PY} -m pytest tests/test_train_smoke.py"),
             P(11, 10, f"{PY} scripts/train.py --config configs/smoke.yaml --seed 0"),
             P(12, 10, f"{PY} scripts/run_v43_cell.py --cell fair --seeds 100 --n 2 --jobs 2"),
             P(13, 12, f"{PY} scripts/run_v43_cell.py --cell fair --seeds 100 --n 2 --jobs 2")]
    assert pids(procs) == [11, 13]


@pytest.mark.parametrize("args, cwd", [
    (f"{PY} scripts/v43_train_preflight.py", PP),
    ("python scripts/v43_train_preflight.py", PP),
    ("python scripts/v43_train_preflight.py", None),                    # cwd unknown: counted
    (f"nice -n 19 {PY} scripts/v43_train_preflight.py", PP),            # nice before its exec
])
def test_b6_v43_train_preflight_counts(args, cwd):
    """§17 B6 (pending the user's approval): v4.3's training preflight plays one model shift per
    cell and scenario to its end: a job."""
    assert pids([P(9, 1, args, cwd)]) == ([] if args.startswith("nice") else [9])
    assert r"scripts/v43_train_preflight\.py\b" in J.DEFAULT_PATTERNS
