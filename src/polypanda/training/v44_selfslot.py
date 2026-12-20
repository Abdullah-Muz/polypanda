"""v4.4 plumbing (v44-tools10; NOT pre-registered): a reading script run as ONE job under the
machine's slot (polypanda.training.v44_jobs, section 9's cap), for the readings a person starts by
hand: scripts/measure_present_tolerance.py (runbook step 2) and scripts/measure_unload_g.py (step
3). Before, they were refused without the approved text but took no slot (docs/v4_4_RUN_ORDER.md:
"steps run by hand are not guarded").

How (the probe runners' protocol, v44_jobs.take, through its `slot` CLI):
1. the script, as started, makes its cheap checks (the approved text, the seeds, an existing
   output) and refuses before anything else;
2. it then REPLACES ITSELF (os.execv) with `python -I .../v44_jobs.py slot --label <script> --
   python <script> <its arguments> --in-slot`: the slot holder, never a job itself (v44_jobs
   `is_slot_holder`), waits for a slot under the shared lock and starts the script again as the
   one job, then exits with its status (NO_SLOT, 75, with --no-wait and no slot);
3. the script started by the slot (`--in-slot`) checks that its parent is a slot holder
   (`in_slot_problems`), makes its checks again and runs the physics.
Why exec and not v44_jobs.run in the script itself: a `scripts/measure_*.py` process is a job by
v44_jobs' patterns, so a script waiting in `run` would be counted as a job by every other starter
while it waits; the slot holder is not. v44_jobs.py is not changed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from polypanda.training import v44_jobs as vj

IN_SLOT = "--in-slot"
JOBS_PY = Path(vj.__file__).resolve()          # run as a file with -I: stdlib only


def slot_argv(script: Path, argv: list[str], *, label: str, no_wait: bool = False,
              ps: Path | None = None, python: str = sys.executable) -> list[str]:
    """The slot holder's command line: `script argv --in-slot` as one job once a slot is free.
    `ps`: a `ps -eo pid=,ppid=,args=` listing in place of the machine's (rehearsals and tests)."""
    cmd = [python, "-I", str(JOBS_PY), "slot", "--label", label]
    if no_wait:
        cmd.append("--no-wait")
    if ps is not None:
        cmd += ["--ps", str(ps)]
    return [*cmd, "--", python, str(Path(script).resolve()), *argv, IN_SLOT]


def parent_args(pid: int | None = None) -> str | None:
    """The parent process's command line (its arguments joined by spaces), None if unreadable."""
    ppid = os.getppid() if pid is None else pid
    try:
        raw = Path(f"/proc/{ppid}/cmdline").read_bytes()
    except OSError:
        return None
    return raw.rstrip(b"\0").replace(b"\0", b" ").decode(errors="replace")


def in_slot_problems(parent: str | None) -> list[str]:
    """Why a script started with --in-slot is not the slot's job (empty: it is): its parent must
    be v44_jobs' slot holder."""
    if parent is not None and vj.is_slot_holder(parent):
        return []
    return [f"{IN_SLOT} is the slot's own flag: this process was not started by the v44_jobs slot "
            f"(its parent: {parent!r}); run the script without it"]


def exec_in_slot(argv: list[str], execv=os.execv) -> None:
    """Replace this process with the slot holder (`slot_argv`'s command line)."""
    sys.stdout.flush()
    sys.stderr.flush()
    execv(argv[0], argv)
