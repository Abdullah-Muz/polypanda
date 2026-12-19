"""v4.4 plumbing: the jobs that count against section 9's cap of two processes
(polypanda.training.v44_jobs), on stand-in process listings. The cap counts trainings,
evaluations, probes and v4.2/v4.3 cell shifts (not only `scripts/train.py`), each job once:
wrappers (`/usr/bin/time`, `uv run`, `bash`) and a job's own workers are not jobs."""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

from polypanda.training import v44_jobs as J

VENV = "/home/u/projects/polypanda/.venv/bin/python"
# a listing as `ps -eo pid=,ppid=,args=` prints it: a v4.4 training under /usr/bin/time with its
# four SubprocVecEnv workers (forkserver: their own command line), a v4.3 cell shift started by
# its shell wrapper through `uv run`, forking three workers of the same command line, an unload
# evaluator, an unrelated project's Python and this machine's own tools.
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
    assert [p.pid for p in got] == [102, 202, 301]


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
    assert [p.pid for p in J.jobs(procs, (r"scripts/run_v42_cell\.py",))] == [202]
    # another project's Python never counts, even under a pattern made for it (v44-proccap)
    assert J.jobs(procs, (r"experiments/\w+/run\.py",)) == []


def test_excluded_pid_is_not_counted():
    procs = J.parse_ps(PS)
    assert [p.pid for p in J.jobs(procs, exclude={102})] == [202, 301]


def test_cli_on_a_listing(tmp_path):
    ps = tmp_path / "ps.txt"
    ps.write_text(PS)
    out = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count",
                          "--ps", str(ps), "--list"], capture_output=True, text=True, check=True)
    lines = out.stdout.splitlines()
    assert lines[0] == "3" and sum(ln.startswith("job: ") for ln in lines) == 3
    out = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count",
                          "--ps", str(ps), "--pattern", r"scripts/train\.py"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.split()[0] == "1"
    bad = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count",
                          "--ps", str(ps), "--pattern", "("], capture_output=True, text=True)
    assert bad.returncode == 2 and "bad job pattern" in bad.stderr


def test_this_machine_counts_without_error():
    assert J.jobs(J.machine_ps()) is not None
