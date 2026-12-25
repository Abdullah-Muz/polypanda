"""Section 9's cap of two jobs across releases (polypanda.training.v44_jobs, v44-proccap), on
stand-in process listings only (no real process is started or read but this test's own): what
counts (v4.4 trainings, evaluations, probes, chain evaluations, readings, set and pool builds;
v4.3 training and evaluation; v4.2/v4.3 cell shifts), each job once (a `uv run` wrapper and its
Python child, a job's forked workers), never another project's Python, never the counter's own
process tree, and the cap's boundary; and that every v4.4 launcher enforces the cap through this
one counter."""

from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path

import pytest

from polypanda.training import v44_jobs as J

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))      # (its tests import the scripts by name)
PP = "/home/u/projects/polypanda_integ"            # a PolyPanda checkout
VENV = f"{PP}/.venv/bin/python"
OTHER = "/home/u/.venvs/rubiknetic/bin/python"     # another project's interpreter


def P(pid, ppid, args, cwd=None):
    return J.Proc(pid, ppid, args, cwd)


def pids(procs, **kw):
    return [p.pid for p in J.jobs(procs, **kw)]


# --- what counts ----------------------------------------------------------------------------------
@pytest.mark.parametrize("script", [
    # v4.4
    "scripts/train.py --config configs/cell_place_v2_ppo.yaml --seed 0",
    "scripts/evaluate_unload_v44.py eval_sets/unload_dev_v2.json --actor script",
    "scripts/evaluate_place_v44.py eval_sets/place_final_v2.json --one-shot",
    "scripts/evaluate_unload_final_v44.py eval_sets/unload_final_v2.json --seed 0",
    "scripts/evaluate_chain_v44.py eval_sets/chain_final_v1.json --one-shot --seed 0",
    "probes/place_v2_low_z.py runs/cell_place_v2_r1_pilot_seed0",
    "probes/ur2_pilot_reading.py runs/x@final --n 100 --seed0 780600",
    "probes/place_v2_replay.py --rows r.json",
    "probes/replay_bias_check.py --seed 780000 --out B",
    "scripts/probe_unload_present.py --pilot-probe A",
    "scripts/measure_unload_g.py --out G",
    "scripts/measure_present_tolerance.py --out T",
    "scripts/make_place_v2_offcentre.py rollouts",
    "scripts/make_place_v2_pool.py",
    "scripts/draw_v44_sets.py unload_dev_v2",
    # v4.3: training and evaluation, its cell shifts and set build
    "scripts/train.py --config configs/cell_scheduler_ppo_r1.yaml --seed 1",
    "scripts/v43_feasibility.py --run fair45 --steps 200000",
    "scripts/evaluate_scheduler_dev.py runs/cell_scheduler_r1_seed0",
    "scripts/evaluate_scheduler_v43.py --set final --one-shot --rules",
    "scripts/v43_baselines.py --jobs 4 --players svf",
    "scripts/run_v43_cell.py --cell allrl_seed0 --seeds 100 101 --jobs 2",
    "scripts/v43_reference_shifts.py --out tests/data/v43_reference_shifts.json",
    "scripts/render_cell_video.py --seed 100",
    "probes/v43_throughput.py",
    "scripts/make_v43_sets.py --sets dev",
    # v4.2 and v4.1 cell shifts, evaluators
    "scripts/run_v42_cell.py --cell fair --seeds 4 5 6 --n 30 --scheduler lw --jobs 3",
    "scripts/run_test_cell.py --n 30 --seeds 1 --testers planned",
    "scripts/record_v42_shift.py --seed 551000 --n 5",
    "scripts/evaluate_pick_v42.py --one-shot",
    "scripts/evaluate.py --run runs/x",
])
def test_every_job_kind_counts(script):
    assert pids([P(9, 1, f"{VENV} {script}")]) == [9]


@pytest.mark.parametrize("args", [
    "-m polypanda.evaluation.v44_gates unload-pilot --in s.json",     # gate readers: no physics
    "-m polypanda.evaluation.v44_ledger status",
    "-m polypanda.training.v44_jobs count",
    "-m polypanda.training.place_v2_round check --repo . --mode pilot",
    "-m pytest tests/test_v44_jobs.py",
    "scripts/run_place_v2_pilot_probes.py --run r --out-dir o",      # runners: their steps count
    "scripts/run_unload_v2_pilot_probes.py --run r --out-dir o",
    "scripts/v44_lock_reads.py place_v2 --round 1",
    "scripts/v42_cell_report.py",
    "scripts/aggregate_results.py",
])
def test_what_is_not_a_job(args):
    assert pids([P(9, 1, f"{VENV} {args}")]) == []


# --- each job once ------------------------------------------------------------------------------
def test_uv_run_and_its_python_child_count_once():
    """The v4.2 dev stage as it runs: bash -> uv run -> the .venv's Python -> three forked shifts
    (same command line): the wrapper never, the forks each a job (§17 B2, pending the user's
    approval; one job, the runner, before it), the runner alone one job while it has none."""
    cmd = "scripts/run_v42_cell.py --cell v41style_seed0 --seeds 4 5 6 --n 30 --jobs 3"
    procs = [P(100, 1, "bash -l scripts/dev_cell_v42.sh --cells fair v42_seed0", PP),
             P(101, 100, f"uv run python {cmd}", PP),
             P(102, 101, f"{VENV} {cmd}", PP),
             *(P(103 + k, 102, f"{VENV} {cmd}", PP) for k in range(3))]
    assert pids(procs) == [103, 104, 105]
    assert pids(procs[:3]) == [102]


def test_time_wrapper_and_vecenv_workers_count_with_their_training():
    procs = [P(200, 1, "bash scripts/launch_place_v2.sh seeds", PP),
             P(201, 200, "/usr/bin/time -v .venv/bin/python scripts/train.py --seed 0", PP),
             P(202, 201, ".venv/bin/python scripts/train.py --seed 0", PP),
             P(203, 202, ".venv/bin/python -c from multiprocessing.forkserver import main", PP),
             P(204, 202, ".venv/bin/python scripts/train.py --seed 0", PP)]          # a fork
    assert pids(procs) == [202]


def test_two_releases_side_by_side():
    """A v4.3 training and a v4.2 shift stage, each from its own checkout, and a v4.4 probe:
    three jobs, whichever checkout started them."""
    procs = [P(1, 0, "init"),
             P(10, 1, "/home/u/projects/polypanda_v43train/.venv/bin/python scripts/train.py "
                      "--config configs/cell_scheduler_ppo_r1.yaml --seed 0"),
             P(20, 1, "uv run python scripts/run_v42_cell.py --cell fair", PP),
             P(21, 20, f"{VENV} scripts/run_v42_cell.py --cell fair", PP),
             P(30, 1, ".venv/bin/python probes/place_v2_low_z.py runs/x",
               "/home/u/projects/polypanda_v44code")]
    assert pids(procs) == [10, 21, 30]
    assert not J.fits(len(J.jobs(procs)))


# --- other projects -----------------------------------------------------------------------------
def test_another_projects_python_never_counts():
    procs = [P(400, 1, f"{OTHER} -m pytest tests -x", "/home/u/projects/rubiknetic"),
             P(401, 1, f"{OTHER} -m pytest tests/test_train.py scripts/train.py"),
             P(402, 1, f"{OTHER} scripts/train.py --cfg big.yaml"),                 # a job's name
             P(403, 1, f"{OTHER} -B experiments/D47/evaluate_noise.py A"),
             P(404, 1, "python scripts/evaluate_model.py", "/home/u/projects/AstraMesh"),
             P(405, 1, "/usr/bin/python3 probes/x.py"),
             P(406, 1, "/usr/bin/python3 /usr/share/unattended-upgrades/unattended-upgrade")]
    assert pids(procs) == []
    assert [J.project(p) for p in procs] == ["other"] * 7


@pytest.mark.parametrize("proc, who", [
    (P(1, 0, f"{VENV} scripts/train.py"), "polypanda"),                       # its interpreter
    (P(1, 0, "python3 /home/u/projects/polypanda/scripts/train.py"), "polypanda"),   # its script
    (P(1, 0, "python scripts/train.py", "/home/u/projects/polypanda_v44code"), "polypanda"),
    (P(1, 0, "python scripts/train.py", "/home/u/projects/polypanda"), "polypanda"),
    (P(1, 0, "python scripts/train.py", "/home/u/projects/polypanda/sub"), "polypanda"),
    (P(1, 0, "python scripts/train.py", "/home/u/projects/rubiknetic"), "other"),
    (P(1, 0, "python scripts/train.py", "/home/u/projects/notpolypanda"), "other"),
    (P(1, 0, f"{OTHER} scripts/train.py"), "other"),
    (P(1, 0, "python scripts/train.py"), "unknown"),          # a rehearsal listing: counted
    (P(1, 0, ".venv/bin/python scripts/train.py"), "unknown"),
])
def test_whose_process(proc, who):
    assert J.project(proc) == who
    assert bool(J.jobs([proc])) is (who != "other")


def test_another_projects_parent_does_not_hide_a_polypanda_job():
    procs = [P(500, 1, f"{OTHER} scripts/train.py"),
             P(501, 500, f"{VENV} scripts/train.py --seed 0")]
    assert pids(procs) == [501]


# --- never itself -------------------------------------------------------------------------------
def test_the_counter_never_counts_itself_or_its_callers():
    """The counter, called from a launcher (bash) or from inside a job's process tree, excludes
    its own lineage, and an excluded job's workers with it; other jobs still count."""
    procs = [P(1, 0, "init"),
             P(600, 1, "bash scripts/launch_unload_v2.sh pilot", PP),
             P(601, 600, "bash scripts/launch_unload_v2.sh pilot", PP),             # $( ) subshell
             P(602, 601, f"{VENV} -m polypanda.training.v44_jobs count", PP),
             P(700, 1, f"{VENV} scripts/evaluate_place_v44.py s.json", PP),
             P(701, 700, f"{VENV} scripts/evaluate_place_v44.py s.json", PP),       # its worker
             P(702, 700, f"{VENV} -m polypanda.training.v44_jobs count", PP),
             P(800, 1, f"{VENV} scripts/train.py --seed 1", PP)]
    assert J.lineage(procs, 602) == {602, 601, 600, 1}
    assert pids(procs, exclude=J.lineage(procs, 602)) == [700, 800]
    assert J.lineage(procs, 702) == {702, 700, 1}
    assert pids(procs, exclude=J.lineage(procs, 702)) == [800]
    assert J.lineage(procs, 999) == {999}                            # not in the listing


def test_the_cli_excludes_its_own_lineage(tmp_path, capsys):
    me = os.getpid()
    ps = tmp_path / "ps.txt"
    ps.write_text(f"{me + 1000000} 1 {VENV} scripts/train.py --seed 0\n"
                  f"{me} {me + 1000000} {VENV} -m polypanda.training.v44_jobs count\n"
                  f"{me + 1000001} 1 {VENV} scripts/run_v43_cell.py --cell x\n")
    assert J.main(["count", "--ps", str(ps), "--list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "1" and out[1].startswith(f"job: {me + 1000001} ")


# --- the cap's boundary -------------------------------------------------------------------------
def _running(n):
    return [P(10 + k, 1, f"{VENV} scripts/evaluate_chain_v44.py s.json --seed {k}", PP)
            for k in range(n)]


@pytest.mark.parametrize("running, starting, ok", [
    (0, 1, True), (1, 1, True), (2, 1, False), (3, 1, False),
    (0, 2, True), (1, 2, False), (2, 2, False),
])
def test_the_cap_boundary(running, starting, ok):
    n = len(J.jobs(_running(running)))
    assert n == running
    assert J.fits(n, starting) is ok
    # the launchers' own arithmetic: the check (n + at-once <= cap) and the slot (n < cap)
    assert (n + starting <= J.CAP) is ok
    if starting == 1:
        assert (n < J.CAP) is ok


def test_not_countable_is_no_room():
    assert J.CAP == 2 and J.fits(None) is False


# --- every launcher enforces the cap through this counter ---------------------------------------
LAUNCHERS = ("scripts/launch_place_v2.sh", "scripts/launch_unload_v2.sh",
             "scripts/run_place_v2_pilot_probes.py", "scripts/run_unload_v2_pilot_probes.py",
             "scripts/v44_lock_reads.py")


@pytest.mark.parametrize("rel", LAUNCHERS)
def test_every_launcher_counts_with_v44_jobs(rel):
    text = (ROOT / rel).read_text()
    assert '"polypanda.training.v44_jobs"' in text or "polypanda.training.v44_jobs count" in text
    assert not re.search(r"pgrep -f?c", text)         # no pgrep count of its own
    caps = re.findall(r"\bMAX_(?:JOBS|TRAININGS)\s*=\s*(\d+)", text)
    assert caps and set(caps) == {str(J.CAP)}, caps


@pytest.mark.parametrize("mod", ["run_place_v2_pilot_probes", "run_unload_v2_pilot_probes",
                                 "v44_lock_reads"])
def test_the_python_launchers_cap_is_the_counters(mod):
    assert importlib.import_module(mod).MAX_JOBS == J.CAP


def test_this_process_working_directory_is_read():
    assert J.proc_cwd(os.getpid()) == os.getcwd()
    assert J.proc_cwd(-1) is None
