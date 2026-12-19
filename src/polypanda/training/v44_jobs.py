"""v4.4 plumbing (NOT pre-registered): the jobs that count against the machine's cap.

docs/v4_4_preregistration.md section 9: "At most two processes at once, budgeted at 3.5 GB each
plus 3 GB free ..., the machine's cap, shared with v4.3". A process here is a JOB: a training, an
evaluation, a probe or reading that runs physics, or a v4.2/v4.3 cell shift, whichever release
or checkout started it. v4.4's first launcher (scripts/launch_place_v2.sh) counted only
`scripts/train.py`, so an evaluation or a v4.3 cell shift running beside two trainings went
uncounted; and `pgrep -fc` also counted a `/usr/bin/time` wrapper or a forked worker of the same
job as a second one. This counter fixes both:

- a job is a process whose program is a Python interpreter (argv[0]'s base name starts with
  "python") and whose command line matches one of the PATTERNS (regular expressions, searched);
- a matching process with a matching ancestor is that ancestor's worker (a SubprocVecEnv env, a
  cell shift's `--jobs` fork), not a job of its own;
- wrappers (`/usr/bin/time`, `uv run`, `bash -c`, `nice` before its exec) are not Python, so they
  are never counted; the Python they start is.

The pattern list is configurable (`--pattern`, repeated, or the environment variable
V44_JOB_PATTERNS, patterns separated by newlines or `;;`); the default covers the trainings, the
evaluators, the probes and readings, the set and pool builders that run physics, and the cell
shifts of v4.1-v4.4 (DEFAULT_PATTERNS).

  python -m polypanda.training.v44_jobs count [--pattern RE ...] [--list] [--ps FILE]
  (FILE: `ps -eo pid=,ppid=,args=` output, for a rehearsal; default: this machine's)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Each pattern is searched in the whole command line (re.search).
DEFAULT_PATTERNS: tuple[str, ...] = (
    r"scripts/train\.py\b",                              # every training (v4.x)
    r"scripts/evaluate_\w+\.py\b",                       # every evaluator (unload, place, chain,
    #                                                      cell, pick, the v4.2 one-shots)
    r"scripts/run_\w*cell\w*\.py\b",                     # cell shifts: run_v42_cell.py,
    #                                                      run_test_cell.py, a v4.3/v4.4 run_*cell*
    r"scripts/(?:measure|probe)_\w+\.py\b",              # readings: G's sweep, the tolerance
    #                                                      reading, probe_unload_present.py, ...
    r"probes/\w+\.py\b",                                 # probes: ur2_pilot_reading.py,
    #                                                      place_v2_low_z.py, the replays, ...
    r"scripts/(?:make_place_v2_\w+|make_cell_\w+|draw_v44_sets)\.py\b",   # builders with physics
)
ENV_VAR = "V44_JOB_PATTERNS"


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    args: str


def patterns_from(cli: list[str] | None = None, env: dict | None = None) -> tuple[str, ...]:
    """The patterns in force: the CLI's if any, else the environment variable's, else the
    defaults. Each is compiled here, so a bad one is refused before anything is counted."""
    env = os.environ if env is None else env
    if cli:
        pats = tuple(cli)
    elif env.get(ENV_VAR, "").strip():
        pats = tuple(p.strip() for p in re.split(r"\n|;;", env[ENV_VAR]) if p.strip())
    else:
        pats = DEFAULT_PATTERNS
    for p in pats:
        re.compile(p)
    return pats


def parse_ps(text: str) -> list[Proc]:
    """`ps -eo pid=,ppid=,args=` lines as Procs (lines that do not parse are skipped)."""
    out = []
    for ln in text.splitlines():
        f = ln.strip().split(None, 2)
        if len(f) == 3 and f[0].isdigit() and f[1].isdigit():
            out.append(Proc(int(f[0]), int(f[1]), f[2]))
    return out


def machine_ps() -> list[Proc]:
    r = subprocess.run(["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True,
                       check=True)
    return parse_ps(r.stdout)


def is_python(args: str) -> bool:
    prog = args.split(None, 1)[0] if args.strip() else ""
    return Path(prog).name.startswith("python")


def jobs(procs: list[Proc], patterns=DEFAULT_PATTERNS, exclude: set[int] = frozenset()
         ) -> list[Proc]:
    """The jobs among `procs`: Python processes matching a pattern, none of whose ancestors is
    one (a worker counts with its job). `exclude`: pids never counted (and not ancestors that
    hide their workers either: the caller itself)."""
    rx = [re.compile(p) for p in patterns]
    match = {p.pid for p in procs if p.pid not in exclude and is_python(p.args)
             and any(r.search(p.args) for r in rx)}
    parent = {p.pid: p.ppid for p in procs}
    out = []
    for p in procs:
        if p.pid not in match:
            continue
        q, seen, worker = parent.get(p.pid), set(), False
        while q and q not in seen:
            if q in match:
                worker = True
                break
            seen.add(q)
            q = parent.get(q)
        if not worker:
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count", help="print the number of jobs (and with --list, which)")
    c.add_argument("--pattern", action="append", help="a job pattern (repeat); default: "
                   f"${ENV_VAR}, else the defaults")
    c.add_argument("--list", action="store_true")
    c.add_argument("--ps", type=Path, help="a `ps -eo pid=,ppid=,args=` listing (rehearsal)")
    c.add_argument("--patterns", action="store_true", help="print the patterns in force")
    a = ap.parse_args(argv)
    try:
        pats = patterns_from(a.pattern)
    except re.error as e:
        print(f"REFUSE: a bad job pattern: {e}", file=sys.stderr)
        return 2
    procs = parse_ps(a.ps.read_text()) if a.ps else machine_ps()
    found = jobs(procs, pats, exclude={os.getpid()})
    print(len(found))
    if a.patterns:
        for p in pats:
            print(f"pattern: {p}")
    if a.list:
        for p in found:
            print(f"job: {p.pid} {p.args[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
