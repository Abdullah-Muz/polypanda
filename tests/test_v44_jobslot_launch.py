"""v4.4's launchers and runners start their jobs through the machine's slot (polypanda.training.
v44_jobs `slot`/`run`, 2026-12-19), the one lock v4.3's launchers take too (scripts/v43_jobcap.sh
on v43-jobcap2): before, they counted and started without it, so a v4.3 and a v4.4 start could
both see one job and both start. The slot itself is tests/test_v44_jobslot.py's; here, that every
v4.4 start goes through it, on stand-ins (`sh`, `true`), a temporary lock, and a job pattern no
process matches."""

from __future__ import annotations

import importlib
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from polypanda.training import v44_jobs as J

ROOT = Path(__file__).resolve().parents[1]
SHELL = ("scripts/launch_place_v2.sh", "scripts/launch_unload_v2.sh")
RUNNERS = ("run_place_v2_pilot_probes", "run_unload_v2_pilot_probes", "v44_lock_reads")
USERS = {"run_place_v2_reported_probes": "run_place_v2_pilot_probes",
         "run_place_v2_replay_models": "v44_lock_reads"}


def slot_fn(rel: str) -> str:
    m = re.search(r"^slot\(\) \{.*?^\}\n", (ROOT / rel).read_text(), re.M | re.S)
    assert m, f"{rel}: no slot()"
    return m.group(0)


@pytest.mark.parametrize("rel", SHELL)
def test_a_shell_launchers_trainings_start_through_the_slot(rel):
    text = (ROOT / rel).read_text()
    fn = slot_fn(rel)
    assert ".venv/bin/python -I src/polypanda/training/v44_jobs.py slot" in fn
    assert '--min-avail-mb $((PER_RUN_MB + RESERVE_MB)) "${JOBPAT[@]}" -- "$@"' in fn
    assert '--log "$CHAIN"' in fn
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    starts = [ln for ln in code if re.search(r"/usr/bin/time -v \.venv/bin/python", ln)
              and "echo" not in ln]
    assert starts and all(re.search(r'\bslot "\$3" nice -n "\$NICE" /usr/bin/time', ln)
                          for ln in starts), starts
    assert J.is_slot_holder(".venv/bin/python -I src/polypanda/training/v44_jobs.py slot --label "
                            "cell_place_v2_r1_seed0 -- nice -n 10 /usr/bin/time -v "
                            ".venv/bin/python scripts/train.py --seed 0")


@pytest.mark.parametrize("rel", SHELL)
def test_the_shell_launchers_slot_runs_the_job_with_our_environment(rel, tmp_path):
    """The launcher's own slot() (its text), in a stand-in checkout: the job runs from it, with the
    PYTHONPATH the launcher gives it (the slot itself runs isolated), and its status returns."""
    repo = tmp_path / "polypanda_rig"
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (repo / "src" / "polypanda" / "training").mkdir(parents=True)
    (repo / "src" / "polypanda" / "training" / "v44_jobs.py").symlink_to(
        ROOT / "src" / "polypanda" / "training" / "v44_jobs.py")
    out = tmp_path / "env.txt"
    src = (f"set -u\nCHAIN={tmp_path}/chain.log\nPER_RUN_MB=1; RESERVE_MB=1\n"
           r"JOBPAT=(--pattern 'no_such_script_v44\.py')" + "\n" + slot_fn(rel)
           + f'cd {repo} && PYTHONPATH=/the/launchers/src slot lbl sh -c '
           f'\'echo "$PYTHONPATH $PWD" > {out}; exit 4\'')
    p = subprocess.run(["bash", "-c", src], capture_output=True, text=True, timeout=60,
                       env={**os.environ, J.LOCK_ENV: str(tmp_path / "jobslot.lock")})
    assert p.returncode == 4, p.stderr
    assert out.read_text().split() == ["/the/launchers/src", str(repo)]
    log = (tmp_path / "chain.log").read_text()
    assert "lbl: a job slot: 0 jobs on the machine before it, at most 2 at once" in log


@pytest.mark.parametrize("mod", RUNNERS)
def test_a_python_runners_steps_start_through_the_slot(mod, tmp_path, monkeypatch):
    m = importlib.import_module(mod)
    src = inspect.getsource(m.subprocess_runner)
    assert "vj.run(cmd" in src and "subprocess.run(" not in src
    monkeypatch.setenv(J.LOCK_ENV, str(tmp_path / "jobslot.lock"))
    monkeypatch.setattr(J, "machine_ps", lambda: [])               # an empty machine
    log = tmp_path / "step_a.log"
    rc = m.subprocess_runner(["sh", "-c", "echo ran in $PWD; exit 3"], log, dict(os.environ))
    assert rc == 3 and log.read_text().strip() == f"ran in {ROOT}"
    # a full machine: the step waits (polled), nothing starts until a slot frees
    full = J.parse_ps("  103     1 python scripts/train.py --seed 0\n"
                      "  104     1 python scripts/train.py --seed 1\n")
    looks: list = []

    def machine():
        looks.append(1)
        return full if len(looks) < 3 else full[:1]

    monkeypatch.setattr(J, "machine_ps", machine)
    monkeypatch.setattr(J, "POLL", 0.01)
    rc = m.subprocess_runner(["true"], tmp_path / "step_b.log", dict(os.environ))
    assert rc == 0 and len(looks) >= 3


@pytest.mark.parametrize("mod, base", USERS.items())
def test_the_other_runners_use_those_runners(mod, base):
    m, b = importlib.import_module(mod), importlib.import_module(base)
    assert inspect.signature(m.run_all).parameters["runner"].default is b.subprocess_runner
