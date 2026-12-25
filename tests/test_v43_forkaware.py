"""v4.3's cell launchers when each fork of a `--jobs N` cell stage is a job (§17 B2 of the v4.4
text, pending the user's approval): scripts/final_cell_v43.sh and probes/v43_physics_fixture.sh
set each cell's --jobs to the fewest of the shifts asked for, the free slots and the shifts the
memory allows, take that many slots at once (scripts/v43_jobcap.sh: jobcap_plan, `slot --slots N
--no-wait`), and never exceed the cap; beside a v4.2 stage at most one shift, only with 7 GB
available, and no waiting. The shifts' seeds and outputs do not depend on --jobs.

On stand-in process listings and a stand-in memory reading only. No shift runs: the launchers run
in a throwaway copy of themselves with a stand-in python (the MuJoCo check passes, the runner's
`--dry-run` passes, the runner itself is a stand-in writing what it was asked), the shared slot
lock is a throwaway one, and the runner's own pooling is checked with a stand-in shift."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from polypanda.training import v44_jobs as J

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts" / "v43_jobcap.sh"
PP = "/home/u/projects/polypanda_v43train"         # a v4.3 checkout
IG = "/home/u/projects/polypanda_integ"            # v4.2's
V = f"{PP}/.venv/bin/python"
TRAIN = f"{V} scripts/train.py --config configs/cell_scheduler_ppo_r1.yaml --seed {{s}}"
V44 = ("/home/u/projects/polypanda_v44code/.venv/bin/python scripts/train.py --config "
       "configs/cell_place_v2_ppo.yaml --seed 0")
V42 = (f"{IG}/.venv/bin/python scripts/run_v42_cell.py --cell fair --seeds 4 5 6 --n 30 "
       "--jobs {j} --out results/v4/v42_cell/dev/fair_n30_seeds4-5-6.json")

ONE_PS = f"  103     1 {TRAIN.format(s=0)}\n"                                  # 1 slot free
TWO_PS = ONE_PS + f"  104     1 {TRAIN.format(s=1)}\n"                         # none free
V42_LAUNCHER = f"  500     1 bash -l {IG}/scripts/final_cell_v42.sh --phase dev\n"
V42_BETWEEN = V42_LAUNCHER                                    # the stage between two cells
V42_AT_1 = V42_LAUNCHER + (f"  501   500 {V42.format(j=1)}\n"
                           f"  502   501 {V42.format(j=1)}\n")                # one shift
V42_AT_2 = V42_LAUNCHER + (f"  501   500 {V42.format(j=2)}\n"
                           f"  502   501 {V42.format(j=2)}\n  503   501 {V42.format(j=2)}\n")
V42_BY_HAND = f"  501     1 {V42.format(j=1)}\n"              # a runner with no launcher
V44_PS = f"  600     1 {V44}\n"


# --- jobcap_plan, on listings ---
def _env(tmp_path, listing, avail=16, **kw) -> dict:
    ps = tmp_path / "ps.txt"
    if listing is not None:
        ps.write_text(listing)
    env = {**os.environ, "REPO": str(ROOT), "PY": sys.executable,
           "V43_JOBCAP_PS": str(ps if listing is not None else tmp_path / "no_listing.txt"),
           "V43_JOBCAP_AVAIL_GB": str(avail), J.LOCK_ENV: str(tmp_path / "jobslot.lock"),
           "V43_JOBCAP_POLL": "0.2", "V43_JOBCAP_SETTLE": "0",
           "JOBCAP_LOG": str(tmp_path / "jobcap.log")}
    env.update({k: str(v) for k, v in kw.items()})
    return env


def plan(tmp_path, listing, avail=16, want=3):
    src = (f'set -u; source "$REPO/scripts/v43_jobcap.sh"; st=0; jobcap_plan {want} 2 3 || st=$?; '
           'echo "$st|$JOBCAP_PLAN_JOBS|$JOBCAP_PLAN_SLOTS|$JOBCAP_PLAN_FLOOR_MB|$JOBCAP_PLAN_V42|'
           '$JOBCAP_PLAN_WHY"')
    out = subprocess.run(["bash", "-c", src], env=_env(tmp_path, listing, avail),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    st, jobs, slots, floor, v42, why = out.stdout.strip().split("|", 5)
    return SimpleNamespace(st=int(st), jobs=int(jobs), slots=int(slots), floor=int(floor),
                           v42=int(v42), why=why)


@pytest.mark.parametrize("listing,avail,want,expect", [
    # (status, --jobs, slots taken, MemAvailable floor in MB, a v4.2 stage)
    ("", 16, 3, (0, 2, 2, 7 * 1024, 0)),            # 2 free: 2 shifts, never 3 (the cap)
    ("", 16, 2, (0, 2, 2, 7 * 1024, 0)),
    ("", 16, 1, (0, 1, 1, 5 * 1024, 0)),            # never more than asked for
    (ONE_PS, 16, 3, (0, 1, 1, 5 * 1024, 0)),        # 1 free: one at a time
    (V44_PS, 16, 3, (0, 1, 1, 5 * 1024, 0)),        # (a v4.4 job takes a slot as well)
    (TWO_PS, 16, 3, (1, 0, 0, 0, 0)),               # 0 free: nothing now, look again
    ("", 6, 3, (0, 1, 1, 5 * 1024, 0)),             # the memory: (6 - 3) // 2 = 1 shift
    ("", 5, 3, (0, 1, 1, 5 * 1024, 0)),
    ("", 4, 3, (1, 0, 0, 0, 0)),                    # under 5 GB: none, look again
    ("", 7, 3, (0, 2, 2, 7 * 1024, 0)),
])
def test_the_plan_with_two_one_or_no_slot_free_and_the_memory(tmp_path, listing, avail, want,
                                                               expect):
    p = plan(tmp_path, listing, avail, want)
    assert (p.st, p.jobs, p.slots, p.floor, p.v42) == expect, p.why
    assert p.slots <= J.CAP and p.jobs <= J.CAP


@pytest.mark.parametrize("listing,avail,expect", [
    # a v4.2 stage: one shift at most, 7 GB at least, never "look again" (status 2: stop)
    (V42_BETWEEN, 16, (0, 1, 2, 7 * 1024)),    # between its cells: it keeps a slot (1 + 1)
    (V42_BETWEEN, 7, (0, 1, 2, 7 * 1024)),
    (V42_AT_1, 16, (0, 1, 1, 7 * 1024)),       # one v4.2 shift running: one beside it
    (V42_BY_HAND, 9, (0, 1, 1, 7 * 1024)),     # a runner started by hand is a stage too
    (V42_AT_2, 16, (2, 0, 0, 0)),              # v4.2 at --jobs 2: the cap; stop, no waiting
    (V42_AT_1 + V44_PS, 16, (2, 0, 0, 0)),     # one v4.4 job beside it already
    (V42_BETWEEN + V44_PS, 16, (2, 0, 0, 0)),  # ... even between its cells
    (V42_BETWEEN, 6, (2, 0, 0, 0)),            # the floor: 6 GB < 7 (without v4.2: 1 shift)
    (V42_AT_1, 6, (2, 0, 0, 0)),
])
def test_the_plan_beside_a_v42_stage(tmp_path, listing, avail, expect):
    p = plan(tmp_path, listing, avail)
    assert (p.st, p.jobs, p.slots, p.floor) == expect, p.why
    assert p.v42 == 1
    if p.st == 2:
        assert "v4.2 stage" in p.why


def test_the_memory_floor_beside_v42_is_the_rule_not_the_shifts(tmp_path):
    """6 GB lets one shift start with no v4.2 stage (2 GB + 3 GB kept), not beside one."""
    assert plan(tmp_path, "", 6).st == 0
    p = plan(tmp_path, V42_BETWEEN, 6)
    assert p.st == 2 and "6 GB available, at least 7 GB needed" in p.why


def test_an_uncountable_machine(tmp_path):
    p = plan(tmp_path, None)                    # no listing: no count, no v4.2 stage ruled out
    assert (p.st, p.jobs, p.v42) == (2, 0, 1) and "cannot be counted" in p.why


def test_what_is_a_v42_stage(tmp_path):
    for listing in (f"  9 1 /usr/bin/bash {IG}/scripts/dev_cell_v42.sh --cells fair\n",
                    "  9 1 bash scripts/final_cell_v42.sh --phase final\n",
                    "  9 1 sh -c bash scripts/final_cell_v42.sh\n"):
        assert plan(tmp_path, listing).v42 == 1, listing
    for listing in ("  9 1 less scripts/final_cell_v42.sh\n",              # a reader
                    "  9 1 bash scripts/final_cell_v43.sh --phase dev\n",  # v4.3's own
                    f"  9 1 {V} -m pytest tests/test_v42_cell.py\n", ""):
        assert plan(tmp_path, listing).v42 == 0, listing


# --- jobcap_run: N slots at once, no waiting ---
def test_the_helper_takes_n_slots_or_none(tmp_path):
    mark = tmp_path / "mark"
    run = (f'source "$REPO/scripts/v43_jobcap.sh"; JOBCAP_SLOTS={{n}} JOBCAP_NO_WAIT=1 '
           f'jobcap_run touch {mark}; echo "rc=$?"')
    env = _env(tmp_path, ONE_PS)
    out = subprocess.run(["bash", "-c", run.format(n=2)], env=env, capture_output=True,
                         text=True, timeout=60)
    assert out.stdout.strip() == f"rc={J.NO_SLOT}" and not mark.exists()    # 1 + 2 > the cap
    assert "no 2 job slots: 1 jobs on the machine" in (tmp_path / "jobcap.log").read_text()
    out = subprocess.run(["bash", "-c", run.format(n=1)], env=env, capture_output=True,
                         text=True, timeout=60)
    assert out.stdout.strip() == "rc=0" and mark.exists()
    mark.unlink()
    out = subprocess.run(["bash", "-c", run.format(n=2)], env=_env(tmp_path, ""),
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "rc=0" and mark.exists()
    assert "2 job slots: 0 jobs on the machine before it" in (tmp_path / "jobcap.log").read_text()
    assert f'JOBCAP_NO_SLOT={J.NO_SLOT}' in HELPER.read_text()


# --- the launchers, in a throwaway copy with a stand-in python ---
STANDIN_PY = """#!/bin/bash
# a stand-in for the checkout's python: no MuJoCo, no shift
echo "$*" >> {log}
if [ "$1" = -c ] && [[ "$2" == "import mujoco"* ]]; then exit 0; fi
if [ "$1" = scripts/run_v43_cell.py ]; then
  case " $* " in *" --dry-run "*) echo "dry run: every check passed; nothing run"; exit 0 ;; esac
  exec {real} {runner} "$@"
fi
if [ "$1" = -I ] && [ "$3" = slot ]; then        # the slot: its memory floor read from the
  args=(); prev=""                               # stand-in memory, not this machine's
  for a in "$@"; do
    if [ "$prev" = --min-avail-mb ]; then a=0; fi
    args+=("$a"); prev=$a
  done
  exec {real} "${{args[@]}}"
fi
exec {real} "$@"
"""

STANDIN_RUNNER = """import hashlib, json, os, shutil, sys
a = sys.argv[1:]
def opt(name, many=False):
    i = a.index(name)
    if not many:
        return a[i + 1]
    out = []
    for x in a[i + 1:]:
        if x.startswith("--"):
            break
        out.append(x)
    return out
cell, seeds = opt("--cell"), [int(s) for s in opt("--seeds", True)]
n, jobs, out = int(opt("--n")), int(opt("--jobs")), opt("--out")
with open(os.environ["STANDIN_RUNS"], "a") as f:
    f.write(json.dumps({"cell": cell, "seeds": seeds, "n": n, "jobs": jobs}) + "\\n")
shifts = [{"seed": s, "result": hashlib.sha256(f"{cell}:{s}:{n}".encode()).hexdigest()}
          for s in seeds]
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump({"v43_cell": cell, "shifts": shifts}, open(out, "w"))
then = os.environ.get("STANDIN_THEN_PS")
if then:                                     # the machine changes after this cell
    shutil.copy(then, os.environ["V43_JOBCAP_PS"])
if os.environ.get("STANDIN_THEN_COMMIT"):    # HEAD moves after this cell
    import subprocess
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit",
                    "-q", "--allow-empty", "-m", "moved"], check=True)
"""


@pytest.fixture
def repo(tmp_path):
    """A throwaway, committed copy of the launchers, the helper and the counter."""
    r = tmp_path / "repo"
    for f in ("scripts/final_cell_v43.sh", "scripts/v43_jobcap.sh",
              "probes/v43_physics_fixture.sh", "src/polypanda/__init__.py",
              "src/polypanda/training/__init__.py", "src/polypanda/training/v44_jobs.py"):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, r / f)
    git = ["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "copy"], check=True)
    for s in (0, 1, 2):                                # the final phase's development results
        d = r / "results/v4/v43_cell/dev" / f"allrl_seed{s}_n30_seeds100-101.json"
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text("{}")
    (tmp_path / "runner.py").write_text(STANDIN_RUNNER)
    py = tmp_path / "bin" / "python"
    py.parent.mkdir()
    py.write_text(STANDIN_PY.format(log=tmp_path / "py.log", real=sys.executable,
                                    runner=tmp_path / "runner.py"))
    py.chmod(0o755)
    return r


def launch_env(tmp_path, listing, avail=16, **kw):
    return _env(tmp_path, listing, avail, **{
        "V43_PY": tmp_path / "bin" / "python", "V43_CELL_LOGDIR": tmp_path / "logs",
        "V43_PLAN_POLL": "0.3", "STANDIN_RUNS": tmp_path / "runs.jsonl", **kw})


def runs(tmp_path) -> list[dict]:
    f = tmp_path / "runs.jsonl"
    return [json.loads(ln) for ln in f.read_text().splitlines()] if f.exists() else []


def slot_calls(tmp_path) -> list[str]:
    return [ln for ln in (tmp_path / "py.log").read_text().splitlines()
            if " slot " in ln and "run_v43_cell.py" in ln]


def opt_of(line: str, name: str) -> str:
    f = line.split()
    return f[f.index(name) + 1]


def launcher_log(tmp_path) -> str:
    return "".join(p.read_text() for p in sorted((tmp_path / "logs").glob("launcher_*")))


def final(repo, env, cells="fair allrl_seed0", timeout=120):
    return subprocess.run(["bash", str(repo / "scripts/final_cell_v43.sh"), "--phase", "final",
                           "--cells", cells], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=timeout)


def outputs(repo, phase="final") -> dict:
    return {p.name: json.loads(p.read_text())
            for p in sorted((repo / "results/v4/v43_cell" / phase).glob("*.json"))}


SEEDS = [3001, 3002, 3003, 3004, 3005, 3006]


@pytest.mark.parametrize("listing,avail,jobs", [
    ("", 16, 2),            # 2 slots free: 2 shifts at once (MAX_JOBS=3 is over the cap)
    (ONE_PS, 16, 1),        # 1 free: one at a time
    ("", 6, 1),             # the memory allows one
])
def test_final_cell_sets_each_cells_jobs(repo, tmp_path, listing, avail, jobs):
    out = final(repo, launch_env(tmp_path, listing, avail))
    assert out.returncode == 0, out.stdout + out.stderr
    got = runs(tmp_path)
    assert [r["cell"] for r in got] == ["fair", "allrl_seed0"]
    assert all(r["jobs"] == jobs and r["seeds"] == SEEDS and r["n"] == 30 for r in got)
    calls = slot_calls(tmp_path)
    assert len(calls) == 2
    for c in calls:                                     # the slots taken are the shifts run
        assert opt_of(c, "--slots") == str(jobs) and "--no-wait" in c.split()
        assert opt_of(c, "--min-avail-mb") == str((jobs * 2 + 3) * 1024)
        assert opt_of(c, "--jobs") == str(jobs)
    assert f"with {jobs} parallel shift(s) of 6" in launcher_log(tmp_path)


def test_the_outputs_do_not_depend_on_the_parallel_shifts(repo, tmp_path):
    """The same cells, seeds and sizes asked of the runner at 2 shifts at once and at 1."""
    assert final(repo, launch_env(tmp_path, "")).returncode == 0
    two = outputs(repo)
    shutil.rmtree(repo / "results/v4/v43_cell/final")
    (tmp_path / "runs.jsonl").rename(tmp_path / "runs_two.jsonl")
    assert final(repo, launch_env(tmp_path, ONE_PS)).returncode == 0
    one = outputs(repo)
    assert two == one and len(one) == 2
    strip = lambda rs: [{k: v for k, v in r.items() if k != "jobs"} for r in rs]  # noqa: E731
    two_runs = [json.loads(ln) for ln in (tmp_path / "runs_two.jsonl").read_text().splitlines()]
    assert strip(two_runs) == strip(runs(tmp_path))
    assert {r["jobs"] for r in two_runs} == {2} and {r["jobs"] for r in runs(tmp_path)} == {1}


def test_final_cell_waits_with_no_slot_then_runs_one_at_a_time(repo, tmp_path):
    env = launch_env(tmp_path, TWO_PS)
    p = subprocess.Popen(["bash", str(repo / "scripts/final_cell_v43.sh"), "--phase", "final",
                          "--cells", "fair"], cwd=repo, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert until(lambda: "fair waits: 2 jobs on the machine, at most 2" in
                     launcher_log(tmp_path))
        assert p.poll() is None and runs(tmp_path) == []
    except BaseException:
        os.killpg(p.pid, signal.SIGTERM)
        p.communicate(timeout=30)
        raise
    put(tmp_path, ONE_PS)                                   # one slot frees
    p.communicate(timeout=60)
    assert p.returncode == 0
    assert [(r["cell"], r["jobs"]) for r in runs(tmp_path)] == [("fair", 1)]


@pytest.mark.parametrize("listing,slots", [(V42_BETWEEN, 2), (V42_AT_1, 1)])
def test_final_cell_beside_a_v42_stage_runs_one_shift(repo, tmp_path, listing, slots):
    out = final(repo, launch_env(tmp_path, listing, 9))
    assert out.returncode == 0, out.stdout + out.stderr
    assert [r["jobs"] for r in runs(tmp_path)] == [1, 1]
    for c in slot_calls(tmp_path):
        assert opt_of(c, "--slots") == str(slots)          # between cells: the stage's slot
        assert opt_of(c, "--min-avail-mb") == str(7 * 1024) and "--no-wait" in c.split()
    assert "beside a v4.2 stage" in launcher_log(tmp_path)


@pytest.mark.parametrize("listing,avail,why", [
    (V42_AT_2, 16, "no slot beside it"),
    (V42_AT_1 + V44_PS, 16, "1 other job(s) already beside it"),
    (V42_BETWEEN, 6, "6 GB available, at least 7 GB needed beside it"),
])
def test_final_cell_beside_a_v42_stage_stops_instead_of_waiting(repo, tmp_path, listing, avail,
                                                                why):
    t0 = time.time()
    out = final(repo, launch_env(tmp_path, listing, avail, V43_PLAN_POLL=600), timeout=120)
    assert out.returncode == 7, out.stdout + out.stderr
    assert time.time() - t0 < 100                         # it never slept a PLAN_POLL
    log = launcher_log(tmp_path)
    assert "STOPPED before fair" in log and why in log and " waits: " not in log
    assert runs(tmp_path) == [] and slot_calls(tmp_path) == []


def test_final_cell_stops_when_a_v42_stage_starts_and_keeps_what_ran(repo, tmp_path):
    then = tmp_path / "then.txt"
    then.write_text(V42_AT_2)
    out = final(repo, launch_env(tmp_path, "", 16, STANDIN_THEN_PS=then))
    assert out.returncode == 7, out.stdout + out.stderr
    assert [(r["cell"], r["jobs"]) for r in runs(tmp_path)] == [("fair", 2)]
    assert list(outputs(repo)) == ["fair_n30_seeds3001-3002-3003-3004-3005-3006.json"]
    assert "STOPPED before allrl_seed0" in launcher_log(tmp_path)


# --- one commit for a phase's cells: scripts/v43_physics_report.py refuses more ---
def _kept(repo, commit) -> Path:
    p = repo / "results/v4/v43_cell/final/fair_n30_seeds3001-3002-3003-3004-3005-3006.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"v43_cell": "fair", "git": {"commit": commit}} if commit else {}))
    return p


def _resume(repo, tmp_path):
    return subprocess.run(["bash", str(repo / "scripts/final_cell_v43.sh"), "--phase", "final",
                           "--cells", "fair allrl_seed0", "--resume-after-crash"], cwd=repo,
                          env=launch_env(tmp_path, ""), capture_output=True, text=True,
                          timeout=120)


def test_a_resume_keeps_a_result_of_this_commit(repo, tmp_path):
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    kept = _kept(repo, head)
    before = kept.read_text()
    out = _resume(repo, tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert [r["cell"] for r in runs(tmp_path)] == ["allrl_seed0"] and kept.read_text() == before


@pytest.mark.parametrize("commit", ["0" * 40, None])
def test_a_resume_refuses_a_kept_result_of_another_commit(repo, tmp_path, commit):
    _kept(repo, commit)
    out = _resume(repo, tmp_path)
    assert out.returncode == 3, out.stdout + out.stderr
    assert f"records commit {commit or '?'}" in out.stdout and runs(tmp_path) == []


def test_the_launcher_stops_if_head_moves_between_cells(repo, tmp_path):
    out = final(repo, launch_env(tmp_path, "", STANDIN_THEN_COMMIT=1))
    assert out.returncode == 8, out.stdout + out.stderr
    assert "STOPPED before allrl_seed0: HEAD moved" in out.stdout
    assert [r["cell"] for r in runs(tmp_path)] == ["fair"]


def test_the_dev_phase_asks_for_its_two_shifts(repo, tmp_path):
    shutil.rmtree(repo / "results/v4/v43_cell/dev")         # the dev phase runs once
    out = subprocess.run(["bash", str(repo / "scripts/final_cell_v43.sh"), "--phase", "dev",
                          "--cells", "allrl_seed0"], cwd=repo, env=launch_env(tmp_path, ""),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert [(r["seeds"], r["jobs"]) for r in runs(tmp_path)] == [([100, 101], 2)]


def fixture_run(repo, tmp_path, listing, avail=16, **kw):
    return subprocess.run(["bash", str(repo / "probes/v43_physics_fixture.sh"),
                           str(tmp_path / "sched_run"), str(tmp_path / "fx")], cwd=repo,
                          env=launch_env(tmp_path, listing, avail, **kw), capture_output=True,
                          text=True, timeout=120)


@pytest.mark.parametrize("listing,avail,jobs", [("", 16, 2), (ONE_PS, 16, 1), ("", 5, 1),
                                                (V42_AT_1, 9, 1)])
def test_the_physics_fixture_sets_each_cells_jobs(repo, tmp_path, listing, avail, jobs):
    out = fixture_run(repo, tmp_path, listing, avail)
    assert out.returncode == 0, out.stdout + out.stderr
    assert [(r["cell"], r["seeds"], r["n"], r["jobs"]) for r in runs(tmp_path)] == [
        (c, [100, 101], 2, jobs) for c in ("fair", "v42_seed0", "allrl_seed0")]
    for c in slot_calls(tmp_path):
        assert opt_of(c, "--slots") == str(jobs) and "--no-wait" in c.split()
        assert " nice -n 19 " in c
    assert sorted(p.name for p in (tmp_path / "fx").iterdir()) == [
        "allrl_seed0.json", "fair.json", "v42_seed0.json"]


@pytest.mark.parametrize("listing,avail", [(V42_AT_2, 16), (V42_BETWEEN, 6)])
def test_the_physics_fixture_stops_beside_a_full_v42_stage(repo, tmp_path, listing, avail):
    out = fixture_run(repo, tmp_path, listing, avail, V43_PLAN_POLL=600)
    assert out.returncode == 7 and "STOPPED before fair" in out.stderr
    assert runs(tmp_path) == []


# --- the runner: its results do not depend on --jobs ---
def standin_shift(kw: dict) -> dict:
    """A stand-in for run_v42_cell._shift: a function of the shift's own arguments only (as
    test_cell.run_shift is of its seed), plus the process it ran in."""
    h = hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()
    return {"config": {"seed": kw["seed"]}, "result": h, "pid": os.getpid(), "wall_s": 0.0,
            "kpis": {"sorted": kw["n"], "modules": kw["n"], "shift_s": 100.0,
                     "modules_per_hour": 1.0, "not_tested": 0}}


def test_the_runners_results_do_not_depend_on_jobs(tmp_path, monkeypatch):
    """scripts/run_v43_cell.py's pooling at --jobs 1, 2 and 3: the same shifts, in the seeds'
    order, each in a fresh process of its own whatever --jobs (maxtasksperchild=1, even at 1);
    only args.jobs and the wall times differ."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_v43_cell as rc

    from polypanda.scheduling import v43_lock as lk
    visit = tmp_path / "timing.json"
    visit.write_text("{}")
    cell = SimpleNamespace(name="v42_seed0", as_dict=lambda: {"name": "v42_seed0"})

    def fake_plan(args, p, entry):
        jobs = [{"seed": s, "n": args.n, "scheduler": "svf", "visit_times": str(visit)}
                for s in args.seeds]
        return cell, {}, None, False, {"commit": "x", "dirty": False}, args.out, jobs, str(visit)

    monkeypatch.setattr(rc, "plan", fake_plan)
    monkeypatch.setattr(rc, "_shift", standin_shift)
    monkeypatch.setattr(rc, "pooled", lambda shifts: {"seeds": [s["config"]["seed"]
                                                                for s in shifts]})
    monkeypatch.setattr(lk, "load_entry", lambda *a, **k: None)
    got = {}
    for jobs in (1, 2, 3):
        out = tmp_path / f"jobs{jobs}.json"
        rc.main(["--cell", "v42_seed0", "--seeds", *map(str, SEEDS), "--n", "2",
                 "--jobs", str(jobs), "--out", str(out)])
        got[jobs] = json.loads(out.read_text())
    pid_sets = [{s["pid"] for s in d["shifts"]} for d in got.values()]
    assert all(len(p) == len(SEEDS) for p in pid_sets)      # one fresh process per shift
    for d in got.values():
        for s in d["shifts"]:
            del s["pid"], s["wall_s"]
        del d["wall_s"]
        assert d["args"].pop("jobs") in (1, 2, 3)
        d["args"].pop("out")
    assert got[1] == got[2] == got[3]
    assert [s["config"]["seed"] for s in got[1]["shifts"]] == SEEDS
    assert got[1]["summary"] == {"seeds": SEEDS}


def test_the_runner_pools_one_fresh_fork_per_shift():
    """What the check above relies on, in the runner's text: a fresh process per shift
    (maxtasksperchild=1) at every --jobs, results in the seeds' order (map), and every shift's
    arguments built from its seed alone, before the pool."""
    text = (ROOT / "scripts/run_v43_cell.py").read_text()
    assert "with Pool(min(args.jobs, len(jobs)), maxtasksperchild=1) as pool:" in text
    assert "shifts = pool.map(_shift, jobs, chunksize=1)" in text
    assert "kw = vc.run_kwargs(cell, args.n, s, \"svf\", visit)" in text
    assert text.count("args.jobs") == 1


# --- helpers ---
def until(cond, timeout=60.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def put(tmp_path, listing: str):
    (tmp_path / "ps.new").write_text(listing)
    os.replace(tmp_path / "ps.new", tmp_path / "ps.txt")
