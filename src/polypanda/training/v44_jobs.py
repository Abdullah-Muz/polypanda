"""v4.4 plumbing (NOT pre-registered): the jobs that count against the machine's cap, and the one
slot lock every release's launchers start them under.

docs/v4_4_preregistration.md section 9: "At most two jobs at once on the machine (a job: a
training, evaluation, probe, reading, set or pool build, or v4.2/v4.3 cell shift, counted with its
own workers, as `polypanda.training.v44_jobs` counts them) ..., the machine's cap, shared with
v4.3" (section 16, S4: "two processes" is two jobs). A job counts whichever PolyPanda release or
checkout started it. v4.4's first launcher (scripts/launch_place_v2.sh) counted only
`scripts/train.py`, so an evaluation or a v4.3 cell shift running beside two trainings went
uncounted; and `pgrep -fc` also counted a `/usr/bin/time` wrapper or a forked worker of the same
job as a second one. This counter is the one every v4.4 launcher uses (launch_place_v2.sh,
launch_unload_v2.sh, run_place_v2_pilot_probes.py, run_unload_v2_pilot_probes.py,
run_place_v2_reported_probes.py, run_place_v2_replay_models.py, v44_lock_reads.py), and v4.3's
(scripts/v43_jobcap.sh):

- a job is a process whose program is a Python interpreter (argv[0]'s base name starts with
  "python") and whose command line matches one of the PATTERNS (regular expressions, searched);
- a matching process with a matching ancestor is that ancestor's worker (a SubprocVecEnv env, a
  training's fork), not a job of its own;
- except a cell runner's forks (FORK_JOBS; §17 B2, pending the user's approval): a cell stage run
  with `--jobs N` (run_v42_cell.py, run_v43_cell.py, run_test_cell.py: a `multiprocessing.Pool`,
  the fork start method under Python 3.12) forks up to N processes with the runner's own command
  line, the runner their parent, and each fork plays one cell shift. Each such fork is a job of
  its own, and the runner is then not counted beside them; a runner with no fork at the moment
  (planning, between two shifts, writing its result) is one job. A stage at `--jobs 2` fills the
  cap by itself, so its launcher asks the slot for N slots (`take(slots=N)`, `slot --slots N`);
- wrappers (`/usr/bin/time`, `uv run`, `bash -c`, `nice` before its exec) are not Python, so they
  are never counted; the Python they start is (a `uv run python ...` pair counts once);
- not jobs (§17 B3 and B5, pending the user's approval; the counter as it was): the gate
  readers (`v44_gates`, the ledger, the write-up), the launchers' and runners' `--dry-run` checks
  (no pattern names them; a matched script counts whatever its options, `--dry-run` included),
  and pytest itself (a training or other job a test starts counts as that job);
- only PolyPanda's processes count (`project`): a command line naming a PolyPanda checkout (a
  path with a `polypanda*` directory, as the `.venv` python `uv run` starts), else the process's
  working directory in one (`/proc/<pid>/cwd`). Another project's Python (an absolute interpreter
  elsewhere, e.g. ~/.venvs/<other>/bin/python, or a working directory elsewhere) never counts,
  even when its script has a job's name. A relative command line whose working directory cannot
  be read (a rehearsal listing) counts: the cap errs on the safe side;
- the counter never counts itself or the process tree that called it (`lineage`): a launcher
  counts the jobs already running and adds its own;
- this module's own processes are never jobs (`is_slot_holder`): `count`, and `slot` waiting for
  a slot or waiting on the job it started (its command line names the job's script, but only the
  job it starts counts, once it runs).

THE SLOT (2026-12-19; `take`, `run`, and `slot` on the command line): counting and starting are
one step under one lock, the same for every release and every checkout, so a v4.3 and a v4.4
start never both see the last free slot. The lock is the file LOCK (~/.cache/polypanda/
jobslot.lock, under the home directory, not a checkout; $V44_JOBSLOT_LOCK overrides it, for
tests). The protocol:

  1. take the lock (flock, exclusive; blocking);
  2. count the jobs (the caller's own process tree and every slot holder left out) and, with
     `min_avail_mb`, read MemAvailable;
  3. a slot (fewer than CAP jobs, and the memory; with `slots` N, at most CAP - N jobs): start
     the job. No slot: release the lock,
     sleep `poll` seconds and go to 1 (with `wait` false: start nothing, NO_SLOT);
  4. hold the lock until the job is on the process list as a job (it or a descendant counted),
     or it has ended, or `settle` seconds have passed;
  5. release the lock. The job never holds it (the descriptor is close-on-exec), and a holder
     that dies releases it with its process (flock), so a crash never wedges the next start.

The lock is not held while waiting: a launcher going straight on to its next job (a stage's next
cell, a round's next seed) usually takes a freed slot before a waiter's next count. Beyond that
the order is not FIFO. v4.2's launchers (dev_cell_v42.sh, final_cell_v42.sh) do not take the lock.

The pattern list is configurable (`--pattern`, repeated, or the environment variable
V44_JOB_PATTERNS, patterns separated by newlines or `;;`); the default covers the trainings, the
evaluators, the probes and readings, the set and pool builds, and the cell shifts of v4.1-v4.4,
v4.3's scheduler work included, the clip recorders and renderers (§17 B4) and v4.3's training
preflight (§17 B6) (DEFAULT_PATTERNS).

  python -m polypanda.training.v44_jobs count [--pattern RE ...] [--list] [--ps FILE]
  python -m polypanda.training.v44_jobs slot [--label TEXT] [--log FILE] [--poll S] [--settle S]
      [--min-avail-mb M] [--slots N] [--no-wait] [--lock FILE] [--pattern RE ...] [--ps FILE]
      -- CMD ...
  (FILE: `ps -eo pid=,ppid=,args=` output, for a rehearsal; default: this machine's.) `slot` runs
  CMD once it has the slot (with `--slots N`, N slots: a cell stage at `--jobs N`), and exits
  with CMD's status (128 + N if signal N ended it; SIGTERM and SIGHUP are passed on to CMD), or
  NO_SLOT (75) with --no-wait and no slot. A
  shell launcher runs it as `$PY -I <checkout>/src/polypanda/training/v44_jobs.py slot ...`
  (stdlib only), so CMD's environment is the launcher's own.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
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
    r"scripts/nv_evaluate\.py\b",                        # the next version's readings
    # cell shifts (v4.1-v4.4), filmed ones included
    r"scripts/run_\w*cell\w*\.py\b",                     # run_v42_cell.py, run_v43_cell.py,
    #                                                      run_test_cell.py
    r"scripts/v43_reference_shifts\.py\b",               # v4.3's reference shifts
    r"scripts/(?:render_cell_video|record_v42_shift)\.py\b",   # one shift (or two) on film
    # §17 B4 (pending the user's approval): the older clip recorders and renderers, which run the
    # simulation too (record_cell, record_demo, record_door_demos, record_insertion_demos,
    # record_line_door, record_pick_compare, record_recovery, record_v41_short, record_v42_clip;
    # render_keyed_part, render_test_cell; on clip-overlay-work and v42-figures)
    r"scripts/record_\w+\.py\b",
    r"scripts/render_\w+\.py\b",
    # §17 B6 (pending the user's approval): v4.3's training preflight, which plays one model shift
    # per cell and scenario to its end (rehearsal-S-v43, v43-train-ready)
    r"scripts/v43_train_preflight\.py\b",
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
# §17 B2 (pending the user's approval): the cell runners whose `--jobs N` forks are each a job
# (searched in a counted runner's command line; its forks: its children with its command line).
FORK_JOBS: tuple[str, ...] = (r"scripts/run_\w*cell\w*\.py\b",)
# A PolyPanda checkout: a directory named polypanda* (~/projects/polypanda, polypanda_v44code, ...)
ROOT_RE = re.compile(r"(?:^|/)polypanda[\w.-]*(?:/|$)", re.IGNORECASE)
# This module run by an interpreter (its options first): `count`, or `slot` and its CMD
SELF_RE = re.compile(r"^\S+(?:\s+-\S+)*\s+(?:-m\s+polypanda\.training\.v44_jobs|"
                     r"\S*polypanda/training/v44_jobs\.py)(?:\s|$)")

# The slot
LOCK_ENV = "V44_JOBSLOT_LOCK"
NO_SLOT = 75            # `slot --no-wait` (take(wait=False)) found no slot: nothing started
POLL = 120.0            # seconds between counts while waiting for a slot
SETTLE = 60.0           # seconds the lock is held at most after a start, until the job is listed
SETTLE_STEP = 0.25      # seconds between looks at the process list while settling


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


def is_slot_holder(args: str) -> bool:
    """This module's own process (`count`, or `slot` waiting or holding its job): never a job,
    whatever CMD it names."""
    return SELF_RE.search(args) is not None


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


def jobs(procs: list[Proc], patterns=DEFAULT_PATTERNS, exclude: set[int] = frozenset(),
         fork_jobs=FORK_JOBS) -> list[Proc]:
    """The jobs among `procs`: PolyPanda's Python processes matching a pattern, none of whose
    ancestors is one (a worker counts with its job), this module's own processes never; but a
    cell runner's forks (`fork_jobs`; §17 B2, pending the user's approval) each a job in the
    runner's place (the runner itself while it has none). `exclude`: pids never counted (the
    caller and its ancestors); an excluded job's workers and forks are not counted either."""
    rx = [re.compile(p) for p in patterns]
    fx = [re.compile(p) for p in fork_jobs]
    match = {p.pid for p in procs if is_python(p.args) and any(r.search(p.args) for r in rx)
             and not is_slot_holder(p.args) and project(p) != "other"}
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
        if worker:
            continue
        forks = []
        if any(f.search(p.args) for f in fx):      # §17 B2: a cell runner's forks, one by one
            forks = [c for c in procs if c.ppid == p.pid and c.pid in match and c.args == p.args
                     and c.pid not in exclude]
        out.extend(forks or [p])
    return out


def fits(running: int | None, starting: int = 1, cap: int = CAP) -> bool:
    """Section 9: `starting` more jobs fit beside `running` (None: not countable, no room)."""
    return running is not None and running + starting <= cap


# --- the slot ---------------------------------------------------------------------------------
def lock_path(env: dict | None = None) -> Path:
    """The one lock file of every launcher: $V44_JOBSLOT_LOCK, else ~/.cache/polypanda/
    jobslot.lock (the home directory's, so every checkout and worktree shares it)."""
    env = os.environ if env is None else env
    p = env.get(LOCK_ENV, "").strip()
    return Path(p).expanduser() if p else Path.home() / ".cache" / "polypanda" / "jobslot.lock"


def mem_available_mb(meminfo: str = "/proc/meminfo") -> int | None:
    """MemAvailable in MiB, None if it cannot be read."""
    try:
        with open(meminfo) as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def count_now(ps=machine_ps, patterns=DEFAULT_PATTERNS, me: int | None = None) -> int | None:
    """The jobs on the machine as `ps()` lists it, the process tree of `me` (default: this
    process) left out; None if the list cannot be read."""
    try:
        procs = ps()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return len(jobs(procs, patterns, exclude=lineage(procs, os.getpid() if me is None else me)))


def visible(procs: list[Proc], pid: int, patterns=DEFAULT_PATTERNS) -> bool:
    """A job on the list is `pid` or one of its descendants (the started job is counted)."""
    return any(pid in lineage(procs, j.pid) for j in jobs(procs, patterns))


def _stderr(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _settle(p: subprocess.Popen, patterns, ps, settle: float, sleep, clock) -> str:
    """Step 4: "listed", "ended" or "timeout"."""
    end = clock() + settle
    while p.poll() is None:
        try:
            if visible(ps(), p.pid, patterns):
                return "listed"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if clock() >= end:
            return "timeout"
        sleep(SETTLE_STEP)
    return "ended"


def take(cmd: list[str], *, patterns=None, cap: int = CAP, lock: str | Path | None = None,
         wait: bool = True, poll: float | None = None, settle: float | None = None,
         min_avail_mb: int = 0, label: str = "", say=None, ps=None, mem=None, sleep=None,
         clock=None, slots: int = 1, **popen) -> subprocess.Popen | None:
    """THE SLOT PROTOCOL (the module's docstring, steps 1-5): `cmd` started as one job
    (subprocess.Popen(cmd, **popen)) once there is a slot; returns it running, the lock
    released. None: `wait` false and no slot (nothing started). `patterns`: as `patterns_from`'s
    `cli` (None: the environment's or the defaults); `ps()`: the process list (default: this
    machine's); `mem()`: MemAvailable in MiB; `say(msg)`: the waiting and starting lines; `poll`,
    `settle`: POLL, SETTLE by default (each None default is the module's at the call); `slots`:
    the jobs `cmd` becomes (a cell stage at `--jobs N`: N, §17 B2, pending the user's approval),
    1 to `cap` (ValueError otherwise: more could never start)."""
    if not 1 <= int(slots) <= cap:
        raise ValueError(f"slots {slots}: 1 to {cap} (the cap)")
    pats = patterns_from(list(patterns) if patterns else None)
    poll = POLL if poll is None else poll
    settle = SETTLE if settle is None else settle
    ps = machine_ps if ps is None else ps
    mem = mem_available_mb if mem is None else mem
    say = _stderr if say is None else say
    sleep = time.sleep if sleep is None else sleep
    clock = time.monotonic if clock is None else clock
    path = Path(lock) if lock else lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    what = f"{label}: " if label else ""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)
    try:
        while True:
            fcntl.flock(fd, fcntl.LOCK_EX)                                   # 1
            try:
                n = count_now(ps, pats)                                      # 2
                avail = mem() if min_avail_mb else None
                memory_ok = not min_avail_mb or (avail is not None and avail >= min_avail_mb)
                if fits(n, slots, cap) and memory_ok:                        # 3
                    say(f"{what}{'a job slot' if slots == 1 else f'{slots} job slots'}: {n} "
                        f"jobs on the machine before it, at most {cap} at once; starting")
                    p = subprocess.Popen(list(cmd), **popen)
                    how = _settle(p, pats, ps, settle, sleep, clock)         # 4
                    if how != "listed":
                        say(f"{what}the lock released: the job "
                            + ("ended before it was listed" if how == "ended" else
                               f"is not listed after {settle:g} s"))
                    return p
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)                               # 5
            line = (f"{'?' if n is None else n} jobs on the machine, at most {cap} at once"
                    + (f"; {'?' if avail is None else avail} MB available, {min_avail_mb} "
                       "needed" if min_avail_mb else ""))
            want = "job slot" if slots == 1 else f"{slots} job slots"
            if not wait:
                say(f"{what}no {want}: {line}")
                return None
            say(f"{what}waiting for {'a ' if slots == 1 else ''}{want}: {line}")
            sleep(poll)
    finally:
        os.close(fd)


def run(cmd: list[str], **kw) -> int:
    """`take`, then wait for the job: its exit status (NO_SLOT if `wait` false found none)."""
    p = take(cmd, **kw)
    return NO_SLOT if p is None else p.wait()


def _slot_main(argv: list[str]) -> int:
    if "--" not in argv:
        print("usage: v44_jobs slot [options] -- CMD ...", file=sys.stderr)
        return 2
    i = argv.index("--")
    opts, cmd = argv[:i], argv[i + 1:]
    sp = argparse.ArgumentParser(prog="v44_jobs slot", description="run CMD as one job once a "
                                 "slot is free, counted and started under the shared lock")
    sp.add_argument("--label", default="", help="what waits, for the log lines")
    sp.add_argument("--log", type=Path, help="append the waiting/starting lines here "
                                             "(default: stderr)")
    sp.add_argument("--poll", type=float, default=POLL)
    sp.add_argument("--settle", type=float, default=SETTLE)
    sp.add_argument("--min-avail-mb", type=int, default=0)
    sp.add_argument("--slots", type=int, default=1, help="the jobs CMD becomes (a cell stage at "
                    "--jobs N: N; §17 B2, pending the user's approval), 1 to the cap")
    sp.add_argument("--no-wait", action="store_true")
    sp.add_argument("--lock", type=Path, help=f"default: ${LOCK_ENV}, else {lock_path({})}")
    sp.add_argument("--pattern", action="append")
    sp.add_argument("--ps", type=Path, help="a `ps -eo pid=,ppid=,args=` listing, re-read at "
                                            "each look (rehearsal)")
    a = sp.parse_args(opts)
    if not cmd:
        print("REFUSE: no CMD after --", file=sys.stderr)
        return 2
    try:
        pats = patterns_from(a.pattern)
    except re.error as e:
        print(f"REFUSE: a bad job pattern: {e}", file=sys.stderr)
        return 2
    if not 1 <= a.slots <= CAP:
        print(f"REFUSE: --slots {a.slots}: 1 to {CAP} (the cap)", file=sys.stderr)
        return 2

    def say(msg: str) -> None:
        if a.log is None:
            _stderr(msg)
            return
        with open(a.log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

    ps = (lambda: parse_ps(a.ps.read_text())) if a.ps else None
    try:
        p = take(cmd, patterns=pats, lock=a.lock, wait=not a.no_wait, poll=a.poll,
                 settle=a.settle, min_avail_mb=a.min_avail_mb, label=a.label, say=say, ps=ps,
                 slots=a.slots)
    except OSError as e:
        say(f"{a.label + ': ' if a.label else ''}cannot start {cmd[0]}: {e}")
        return 127
    if p is None:
        return NO_SLOT

    def forward(sig, _frame):
        p.send_signal(sig)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGHUP, forward)
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # a terminal's ^C reaches the job itself
    rc = p.wait()
    return 128 - rc if rc < 0 else rc


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["slot"]:
        return _slot_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count", help="print the number of jobs (and with --list, which)")
    c.add_argument("--pattern", action="append", help="a job pattern (repeat); default: "
                   f"${ENV_VAR}, else the defaults")
    c.add_argument("--list", action="store_true")
    c.add_argument("--ps", type=Path, help="a `ps -eo pid=,ppid=,args=` listing (rehearsal)")
    c.add_argument("--patterns", action="store_true", help="print the patterns in force")
    sub.add_parser("slot", help="run CMD as one job once a slot is free (slot [options] -- CMD; "
                                "`slot -h --` for the options)")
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
        for p in FORK_JOBS:
            print(f"fork jobs: {p}")
    if a.list:
        args_of = {p.pid: p.args for p in procs}
        for p in found:
            how = " [working directory unknown: counted]" if project(p) == "unknown" else ""
            if args_of.get(p.ppid) == p.args:
                how += f" [a fork of {p.ppid}: each fork a job, §17 B2]"
            print(f"job: {p.pid} {p.args[:200]}{how}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
