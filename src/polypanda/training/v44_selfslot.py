"""v4.4 plumbing (v44-tools10; NOT pre-registered): a reading script run as ONE job under the
machine's slot (polypanda.training.v44_jobs, section 9's cap), for the readings a person starts by
hand: scripts/measure_present_tolerance.py (runbook step 2) and scripts/measure_unload_g.py (step
3). Before, they were refused without the approved text but took no slot (docs/v4_4_RUN_ORDER.md:
"steps run by hand are not guarded").

How (the probe runners' protocol, v44_jobs.take, through its `slot` CLI):
1. the script, as started, makes its cheap checks (the approved text, the seeds, an existing
   output) and refuses before anything else;
2. it then REPLACES ITSELF (os.execv) with `bash scripts/v44_slot.sh --python python --label
   <script> -- python <script> <its arguments> --in-slot` (v44-code5; before, `v44_jobs.py slot`
   directly): the wrapper, bash and never a job itself, plans under the user's rule beside a v4.2
   stage (polypanda.training.v44_v42rule: no room beside a v4.2 stage, nothing starts and nothing
   waits, exit 76), else waits for a slot (exit 75 with --no-wait and no slot), then runs
   `v44_jobs.py slot --no-wait ...`, the slot holder, which starts the script again as the one
   job, and exits with its status;
3. the script started by the slot (`--in-slot`) checks that its parent is a slot holder
   (`in_slot_problems`), makes its checks again and runs the physics.
Why exec and not v44_jobs.run in the script itself: a `scripts/measure_*.py` process is a job by
v44_jobs' patterns, so a script waiting in `run` would be counted as a job by every other starter
while it waits; the wrapper and the slot holder are not. v44_jobs.py is not changed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from polypanda.training import v44_jobs as vj
from polypanda.training import v44_v42rule as vr

IN_SLOT = "--in-slot"
JOBS_PY = Path(vj.__file__).resolve()          # run as a file with -I: stdlib only
WRAPPER = vr.WRAPPER                           # scripts/v44_slot.sh (v44-code5)


def slot_argv(script: Path, argv: list[str], *, label: str, no_wait: bool = False,
              ps: Path | None = None, python: str = sys.executable,
              per_mb: int | None = None, reserve_mb: int | None = None) -> list[str]:
    """The wrapper's command line: `script argv --in-slot` as one job once a slot is free and the
    user's rule beside a v4.2 stage allows it. `ps`: a `ps -eo pid=,ppid=,args=` listing in place
    of the machine's (rehearsals and tests); `per_mb`, `reserve_mb`: the memory (default §9's)."""
    cmd = ["bash", str(WRAPPER), "--python", python, "--label", label]
    if no_wait:
        cmd.append("--no-wait")
    if ps is not None:
        cmd += ["--ps", str(ps)]
    if per_mb is not None:
        cmd += ["--per-mb", str(per_mb)]
    if reserve_mb is not None:
        cmd += ["--reserve-mb", str(reserve_mb)]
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


def exec_in_slot(argv: list[str], execv=os.execvp) -> None:
    """Replace this process with the wrapper (`slot_argv`'s command line; bash from PATH)."""
    sys.stdout.flush()
    sys.stderr.flush()
    execv(argv[0], argv)
