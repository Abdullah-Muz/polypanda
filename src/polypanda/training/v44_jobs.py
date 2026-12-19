"""v4.4 plumbing (NOT pre-registered): the jobs that count against the machine's cap.

docs/v4_4_preregistration.md section 9: "At most two jobs at once on the machine (a job: a
training, evaluation, probe, reading, set or pool build, or v4.2/v4.3 cell shift, counted with its
own workers, as `polypanda.training.v44_jobs` counts them) ..., the machine's cap, shared with
v4.3" (section 16, S4: "two processes" is two jobs). A job counts whichever PolyPanda release or
checkout started it. v4.4's first launcher (scripts/launch_place_v2.sh) counted only
`scripts/train.py`, so an evaluation or a v4.3 cell shift running beside two trainings went
uncounted; and `pgrep -fc` also counted a `/usr/bin/time` wrapper or a forked worker of the same
job as a second one. This counter is the one every v4.4 launcher uses (launch_place_v2.sh,
launch_unload_v2.sh, run_place_v2_pilot_probes.py, run_unload_v2_pilot_probes.py,
v44_lock_reads.py):

- a job is a process whose program is a Python interpreter (argv[0]'s base name starts with
  "python") and whose command line matches one of the PATTERNS (regular expressions, searched);
- a matching process with a matching ancestor is that ancestor's worker (a SubprocVecEnv env, a
  cell shift's `--jobs` fork), not a job of its own;
- wrappers (`/usr/bin/time`, `uv run`, `bash -c`, `nice` before its exec) are not Python, so they
  are never counted; the Python they start is (a `uv run python ...` pair counts once);
- only PolyPanda's processes count (`project`): a command line naming a PolyPanda checkout (a
  path with a `polypanda*` directory, as the `.venv` python `uv run` starts), else the process's
  working directory in one (`/proc/<pid>/cwd`). Another project's Python (an absolute interpreter
  elsewhere, e.g. ~/.venvs/<other>/bin/python, or a working directory elsewhere) never counts,
  even when its script has a job's name. A relative command line whose working directory cannot
  be read (a rehearsal listing) counts: the cap errs on the safe side;
- the counter never counts itself or the process tree that called it (`lineage`): a launcher
  counts the jobs already running and adds its own.

The pattern list is configurable (`--pattern`, repeated, or the environment variable
V44_JOB_PATTERNS, patterns separated by newlines or `;;`); the default covers the trainings, the
evaluators, the probes and readings, the set and pool builds, and the cell shifts of v4.1-v4.4,
v4.3's scheduler work included (DEFAULT_PATTERNS).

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

# Section 9's cap: at most two jobs at once on the machine, the one about to start included.
CAP = 2

# Each pattern is searched in the whole command line (re.search).
DEFAULT_PATTERNS: tuple[str, ...] = (
    # trainings
    r"scripts/train\.py\b",                              # every training (v4.x; v4.3's scheduler)
    r"scripts/v43_feasibility\.py\b",                    # v4.3's PPO feasibility smoke
    # evaluations
    r"scripts/evaluate(?:_\w+)?\.py\b",                  # every evaluator (unload, place, chain,
    #                                                      cell, pick, scheduler, the one-shots)
    r"scripts/v43_baselines\.py\b",                      # v4.3's baselines on the model's dev set
    # cell shifts (v4.1-v4.4), filmed ones included
    r"scripts/run_\w*cell\w*\.py\b",                     # run_v42_cell.py, run_v43_cell.py,
    #                                                      run_test_cell.py
    r"scripts/v43_reference_shifts\.py\b",               # v4.3's reference shifts
    r"scripts/(?:render_cell_video|record_v42_shift)\.py\b",   # one shift (or two) on film
    # probes and readings
    r"scripts/(?:measure|probe)_\w+\.py\b",              # G's sweep, the tolerance reading,
    #                                                      probe_unload_present.py, ...
    r"probes/\w+\.py\b",                                 # ur2_pilot_reading.py, place_v2_low_z.py,
    #                                                      the replays, v43_throughput.py, ...
    # set and pool builds
    r"scripts/(?:make_\w+|draw_\w+_sets)\.py\b",         # make_place_v2_pool.py, make_v43_sets.py,
    #                                                      draw_v44_sets.py, ...
)
ENV_VAR = "V44_JOB_PATTERNS"
# A PolyPanda checkout: a directory named polypanda* (~/projects/polypanda, polypanda_v44code, ...)
ROOT_RE = re.compile(r"(?:^|/)polypanda[\w.-]*(?:/|$)", re.IGNORECASE)


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    args: str
    cwd: str | None = None            # the working directory, None if unknown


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


def proc_cwd(pid: int) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return None


def machine_ps() -> list[Proc]:
    r = subprocess.run(["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True,
                       check=True)
    return [Proc(p.pid, p.ppid, p.args, proc_cwd(p.pid)) for p in parse_ps(r.stdout)]


def is_python(args: str) -> bool:
    prog = args.split(None, 1)[0] if args.strip() else ""
    return Path(prog).name.startswith("python")


def project(p: Proc) -> str:
    """"polypanda", "other" or "unknown": whose process `p` is. Its command line naming a
    PolyPanda checkout decides first, then its working directory, then an absolute interpreter
    outside every checkout ("other"); a relative command line with no known directory is
    "unknown" (counted)."""
    if any(ROOT_RE.search(tok) for tok in p.args.split()):
        return "polypanda"
    if p.cwd is not None:
        return "polypanda" if ROOT_RE.search(p.cwd.rstrip("/") + "/") else "other"
    prog = p.args.split(None, 1)[0] if p.args.strip() else ""
    return "other" if prog.startswith("/") else "unknown"


def lineage(procs: list[Proc], pid: int) -> set[int]:
    """`pid` and its ancestors in `procs`: the caller's own process tree, never counted."""
    parent = {p.pid: p.ppid for p in procs}
    out, q = set(), pid
    while q and q not in out:
        out.add(q)
        q = parent.get(q)
    return out


def jobs(procs: list[Proc], patterns=DEFAULT_PATTERNS, exclude: set[int] = frozenset()
         ) -> list[Proc]:
    """The jobs among `procs`: PolyPanda's Python processes matching a pattern, none of whose
    ancestors is one (a worker counts with its job). `exclude`: pids never counted (the caller
    and its ancestors); an excluded job's workers are not counted either."""
    rx = [re.compile(p) for p in patterns]
    match = {p.pid for p in procs if is_python(p.args) and any(r.search(p.args) for r in rx)
             and project(p) != "other"}
    parent = {p.pid: p.ppid for p in procs}
    out = []
    for p in procs:
        if p.pid not in match or p.pid in exclude:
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


def fits(running: int | None, starting: int = 1, cap: int = CAP) -> bool:
    """Section 9: `starting` more jobs fit beside `running` (None: not countable, no room)."""
    return running is not None and running + starting <= cap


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
    found = jobs(procs, pats, exclude=lineage(procs, os.getpid()))
    print(len(found))
    if a.patterns:
        for p in pats:
            print(f"pattern: {p}")
    if a.list:
        for p in found:
            how = " [working directory unknown: counted]" if project(p) == "unknown" else ""
            print(f"job: {p.pid} {p.args[:200]}{how}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
