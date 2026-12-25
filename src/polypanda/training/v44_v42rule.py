"""v4.4 plumbing (v44-code5; NOT pre-registered): the user's rule for running beside a v4.2 stage,
on top of the machine's slot (polypanda.training.v44_jobs, which is not changed: it stays byte for
byte v4.3's copy).

THE RULE (the user's; the v4.3 start runbook, ~/scratch/claude/v43start/V43_START_RUNBOOK.md, as
v4.3 enforces it in scripts/v43_jobcap.sh `jobcap_plan` on v43-train-ready 4e31905): while a v4.2
stage runs,
- at most ONE v4.3/v4.4 heavy job beside it;
- started only with at least FLOOR_GB (7) GB available;
- and NO launcher left waiting: v4.2's launchers (dev_cell_v42.sh, final_cell_v42.sh) take no
  slot, so a waiting launcher would take the next free slot on its own, e.g. the moment v4.2 is
  between two cells. A v4.4 launcher or runner that finds no room beside a v4.2 stage STOPS with
  the reason (V42_STOP, 76) instead of waiting.
A v4.2 stage is its launcher (a shell running dev_cell_v42.sh or final_cell_v42.sh) or a counted
`scripts/run_v42_cell.py` job. Between two of its cells the stage keeps one slot: a start asks the
slot for one more slot than it takes (`slots`), as jobcap_plan does. With no v4.2 stage the
machine's cap and §9's memory decide as before, and waiting is allowed (status 1).

`plan` is jobcap_plan's port (the same branches, statuses and reasons), for one v4.4 job at a time
(`want`, 1 by default; a launcher's --at-once 2 asks for 2 and gets at most 1 beside a v4.2
stage): status 0 start now (with `slots` slots and `floor_mb` available), 1 nothing now (look
again later), 2 nothing now and no waiting either (a v4.2 stage runs): stop. Memory is §9's, 3.5 GB
a job plus 3 GB free (PER_MB, RESERVE_MB), counted in MiB from MemAvailable; the 7 GB floor in
whole GiB of it (never above `free -g`'s figure: on the safe side).

`run` is v44_jobs.run under the rule: it plans, starts through `v44_jobs.take(wait=False)` (so a
slot found taken under the lock is planned again, never waited for with a stale plan), waits only
while no v4.2 stage runs, and returns V42_STOP when one does and there is no room.

scripts/v44_slot.sh is the same for a shell (the launchers, the hand-run steps, the readings that
exec into the slot): a bash loop (bash is never a job) around `plan --shell` and `v44_jobs.py slot
--no-wait`.

  python -m polypanda.training.v44_v42rule plan [--want N] [--per-mb M] [--reserve-mb M]
      [--ps FILE] [--avail-mb M] [--pattern RE ...] [--shell]
  (exit status: the plan's status; --shell prints PLAN_* assignments for a shell's eval)

`under_slot_problems`: the hand-run steps (the set and pool builds, the one-shots, the chain)
refuse to run their real sets unless started under scripts/v44_slot.sh (an ancestor is the
wrapper and an ancestor is v44_jobs' slot holder).
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from polypanda.training import v44_jobs as vj

FLOOR_GB = 7                 # beside a v4.2 stage: at least this much available (v43_jobcap.sh)
V42_STOP = 76                # no room beside a v4.2 stage: nothing started, nothing waits
PER_MB = 3584                # §9: 3.5 GB a job ...
RESERVE_MB = 3072            # ... plus 3 GB free
# a v4.2 stage's launcher, on a process's command line (v43_jobcap.sh JOBCAP_V42_LAUNCHER_RE)
V42_LAUNCHER_RE = re.compile(r"^(?:\S*/)?(?:ba)?sh\s(?:.*[\s/])?(?:dev|final)_cell_v42\.sh(?:\s|$)")
# a v4.2 stage's runner, on a counted job's command line (v43_jobcap.sh JOBCAP_V42_RUNNER_RE)
V42_RUNNER_RE = re.compile(r"scripts/run_v42_cell\.py(?:\s|$)")
WRAPPER = Path(__file__).resolve().parents[3] / "scripts" / "v44_slot.sh"
WRAPPER_RE = re.compile(r"(?:^|[\s/])v44_slot\.sh(?:\s|$)")
RULE = ("the user's rule beside a v4.2 stage: at most one v4.3/v4.4 job beside it, at least "
        f"{FLOOR_GB} GB available, no launcher left waiting (scripts/v43_jobcap.sh jobcap_plan)")


@dataclass(frozen=True)
class Plan:
    status: int                  # 0 start now; 1 nothing now, look again; 2 stop (v4.2 stage)
    jobs: int                    # the jobs to start now (0 unless status 0)
    slots: int                   # the slots to take (jobs, plus one the v4.2 stage keeps)
    floor_mb: int                # MemAvailable the start needs (the slot's --min-avail-mb)
    v42: bool                    # a v4.2 stage runs
    n: int | None                # the jobs on the machine (None: not countable)
    v42_jobs: int                # of them, the v4.2 stage's shifts
    avail_mb: int                # MemAvailable, MiB (0 if unreadable)
    why: str                     # why nothing starts now ("" at status 0)


def v42_launcher(procs: list[vj.Proc]) -> bool:
    return any(V42_LAUNCHER_RE.search(p.args) for p in procs)


MACHINE = object()           # `plan(procs=MACHINE)`: read this machine's process list


def machine_procs() -> list[vj.Proc] | None:
    """This machine's process list (v44_jobs' reader, looked up at the call), None if unreadable."""
    try:
        return vj.machine_ps()
    except (OSError, ValueError, vj.subprocess.SubprocessError):
        return None


def plan(want: int = 1, per_mb: int = PER_MB, reserve_mb: int = RESERVE_MB, *,
         procs=MACHINE, avail_mb: int | None = None, patterns=None,
         me: int | None = None, cap: int = vj.CAP) -> Plan:
    """jobcap_plan's branches (module docstring). `procs`: the process list (default: this
    machine's; None, unreadable: a v4.2 stage may run, the safe side); `avail_mb`: MemAvailable
    (default: read); `me`: whose process tree is left out of the count (default: this process)."""
    pats = vj.patterns_from(list(patterns) if patterns else None)
    if procs is MACHINE:
        procs = machine_procs()
    if avail_mb is None:
        avail_mb = vj.mem_available_mb()
    avail = int(avail_mb) if avail_mb is not None else 0
    avail_gb = avail // 1024
    if procs is None:
        n, v42jobs, launcher = None, 0, True
    else:
        found = vj.jobs(procs, pats, exclude=vj.lineage(procs, os.getpid() if me is None else me))
        n = len(found)
        v42jobs = sum(bool(V42_RUNNER_RE.search(j.args)) for j in found)
        launcher = v42_launcher(procs)
    v42 = launcher or v42jobs > 0

    def out(status, jobs=0, slots=0, floor=0, why=""):
        return Plan(status, jobs, slots, floor, v42, n, v42jobs, avail, why)

    if n is None:
        return out(2 if v42 else 1,
                   why="the jobs on the machine cannot be counted (polypanda.training.v44_jobs)")
    free = max(cap - n, 0)
    mem = (avail - reserve_mb) // per_mb if avail >= reserve_mb else 0
    if v42:
        held = 1 if v42jobs == 0 else 0           # the stage between two cells keeps its slot
        others = n - v42jobs
        if others > 0:
            return out(2, why=f"a v4.2 stage runs and {others} other job(s) already beside it "
                              "(at most one v4.3/v4.4 job beside a v4.2 stage)")
        if avail_gb < FLOOR_GB:
            return out(2, why=f"a v4.2 stage runs: {avail_gb} GB available, at least {FLOOR_GB} "
                              "GB needed beside it")
        jobs = min(want, 1, free - held, mem)
        if jobs < 1:
            return out(2, why=f"a v4.2 stage runs ({v42jobs} of its shifts now, {n} jobs on the "
                              f"machine, at most {cap}): no slot beside it, {avail_gb} GB "
                              "available")
        return out(0, jobs, jobs + held, max(jobs * per_mb + reserve_mb, FLOOR_GB * 1024))
    jobs = min(want, free, mem)
    if jobs < 1:
        return out(1, why=f"{n} jobs on the machine, at most {cap} at once; {avail} MB available, "
                          f"{per_mb + reserve_mb} needed for one job")
    return out(0, jobs, jobs, jobs * per_mb + reserve_mb)


def stop_reason(want: int = 1, **kw) -> str | None:
    """Why nothing may start now and nothing may wait either (a v4.2 stage runs and there is no
    room beside it), else None: a preflight's refusal."""
    p = plan(want, **kw)
    return f"{p.why} ({RULE})" if p.status == 2 else None


def run(cmd: list[str], *, per_mb: int = PER_MB, reserve_mb: int = RESERVE_MB, wait: bool = True,
        poll: float | None = None, label: str = "", say=None, ps=None, mem=None, sleep=None,
        patterns=None, **popen) -> int:
    """`cmd` as one job under the rule (module docstring): its exit status, v44_jobs.NO_SLOT
    (`wait` false and no slot) or V42_STOP (a v4.2 stage runs and there is no room beside it:
    nothing started). `ps()`, `mem()`: the process list and MemAvailable (default: this machine's,
    v44_jobs' own readers looked up at the call)."""
    poll = vj.POLL if poll is None else poll
    ps = (lambda: vj.machine_ps()) if ps is None else ps
    mem = (lambda: vj.mem_available_mb()) if mem is None else mem
    say = vj._stderr if say is None else say
    sleep = time.sleep if sleep is None else sleep
    what = f"{label}: " if label else ""
    pats = vj.patterns_from(list(patterns) if patterns else None)
    while True:
        try:
            procs = ps()
        except (OSError, ValueError, vj.subprocess.SubprocessError):
            procs = None
        p = plan(1, per_mb, reserve_mb, procs=procs, avail_mb=mem(), patterns=pats)
        if p.status == 2:
            say(f"{what}NOT STARTED: {p.why} ({RULE})")
            return V42_STOP
        if p.status == 1:
            if not wait:
                say(f"{what}no job slot: {p.why}")
                return vj.NO_SLOT
            say(f"{what}waiting for a job slot: {p.why}")
            sleep(poll)
            continue
        proc = vj.take(list(cmd), patterns=list(pats), wait=False, slots=p.slots,
                       min_avail_mb=p.floor_mb, label=label, say=say, ps=ps, mem=mem, sleep=sleep,
                       **popen)
        if proc is not None:
            return proc.wait()
        if p.v42:                                 # beside a v4.2 stage: stop now, no pause (M1)
            say(f"{what}NOT STARTED: the slot beside the v4.2 stage was taken meanwhile ({RULE})")
            return V42_STOP
        if not wait:
            return vj.NO_SLOT
        sleep(poll)                               # the slot was taken under the lock: plan again


# --- the hand-run steps --------------------------------------------------------------------------
def ancestors(pid: int | None = None) -> list[str]:
    """The command lines of `pid`'s ancestors (default: this process's), nearest first."""
    out, seen = [], set()
    q = os.getppid() if pid is None else pid
    while q and q > 1 and q not in seen:
        seen.add(q)
        try:
            raw = Path(f"/proc/{q}/cmdline").read_bytes()
            stat = Path(f"/proc/{q}/stat").read_text()
        except OSError:
            break
        out.append(raw.rstrip(b"\0").replace(b"\0", b" ").decode(errors="replace"))
        try:
            q = int(stat.rpartition(")")[2].split()[1])
        except (IndexError, ValueError):
            break
    return out


TEST_ENV = "V44_SLOT_TEST"         # the wrapper's --ps/--avail-mb: only with this =1 under pytest
TEST_OPTS = ("--ps", "--avail-mb")


def overrides_allowed(env=None) -> bool:
    """Whether a wrapper's --ps/--avail-mb (a stand-in listing and MemAvailable, which would hide
    a v4.2 stage or the cap) are allowed: only under pytest with the test-only switch set."""
    env = os.environ if env is None else env
    return env.get(TEST_ENV) == "1" and bool(env.get("PYTEST_CURRENT_TEST"))


def wrapper_test_opts(args: str) -> list[str]:
    """The wrapper's own --ps/--avail-mb on the command line `args` (before its `--`; CMD's
    arguments after it are not the wrapper's)."""
    words = args.split()
    at = next((i for i, w in enumerate(words) if WRAPPER_RE.search(f" {w} ")), None)
    if at is None:
        return []
    opts = words[at + 1:]
    opts = opts[:opts.index("--")] if "--" in opts else opts
    return [o for o in opts if o in TEST_OPTS or o.startswith(tuple(f"{t}=" for t in TEST_OPTS))]


def under_slot_problems(chain: list[str] | None = None, what: str = "this step",
                        env=None) -> list[str]:
    """Why this process is not a hand-run step started under the slot (empty: it is): one of its
    ancestors (`chain`, default: read from /proc) is scripts/v44_slot.sh (the v4.2 rule and the
    cap) and one is v44_jobs' slot holder (the count and the start under the shared lock). A
    wrapper that carries --ps or --avail-mb (a test's stand-in for the machine, the review's SF3)
    does not count, unless `overrides_allowed(env)`."""
    chain = ancestors() if chain is None else chain
    wrappers = [a for a in chain if WRAPPER_RE.search(a)]
    rehearsed = sorted({o for a in wrappers for o in wrapper_test_opts(a)})
    if rehearsed and not overrides_allowed(env):
        return [f"{what}: the slot wrapper above it carries {', '.join(rehearsed)} (a test's "
                "stand-in for the machine, which hides a v4.2 stage or the cap): start it as "
                "`bash scripts/v44_slot.sh --label <name> -- <this command>`"]
    if wrappers and any(vj.is_slot_holder(a) for a in chain):
        return []
    return [f"{what} runs as one job under the machine's slot (§9; the user's rule beside a v4.2 "
            f"stage): start it as `bash scripts/v44_slot.sh --label <name> -- <this command>`"]


# --- the command line --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="whether one more v4.4 job may start now (exit: the status)")
    p.add_argument("--want", type=int, default=1)
    p.add_argument("--per-mb", type=int, default=PER_MB)
    p.add_argument("--reserve-mb", type=int, default=RESERVE_MB)
    p.add_argument("--ps", type=Path, help="a `ps -eo pid=,ppid=,args=` listing (rehearsal)")
    p.add_argument("--avail-mb", type=int, help="MemAvailable in MiB (rehearsal)")
    p.add_argument("--pattern", action="append")
    p.add_argument("--shell", action="store_true", help="PLAN_* assignments for a shell's eval")
    a = ap.parse_args(argv)
    try:
        pats = vj.patterns_from(a.pattern)
    except re.error as e:
        print(f"REFUSE: a bad job pattern: {e}", file=sys.stderr)
        return 3
    procs = MACHINE
    if a.ps is not None:
        try:
            procs = vj.parse_ps(a.ps.read_text())
        except OSError:
            procs = None                          # unreadable: the safe side (a v4.2 stage may run)
    # the caller (a shell) is our ancestor: its tree is left out of the count (lineage)
    r = plan(a.want, a.per_mb, a.reserve_mb, procs=procs, avail_mb=a.avail_mb, patterns=pats)
    if a.shell:
        for k, v in (("STATUS", r.status), ("JOBS", r.jobs), ("SLOTS", r.slots),
                     ("FLOOR_MB", r.floor_mb), ("V42", int(r.v42)),
                     ("N", "?" if r.n is None else r.n), ("V42_JOBS", r.v42_jobs),
                     ("AVAIL_MB", r.avail_mb), ("WHY", r.why)):
            print(f"PLAN_{k}={shlex.quote(str(v))}")
    else:
        state = {0: "start", 1: "not now", 2: "STOP"}[r.status]
        print(f"{state}: jobs {r.jobs}, slots {r.slots}, floor {r.floor_mb} MB; v4.2 stage "
              f"{'running' if r.v42 else 'none'}; {r.n if r.n is not None else '?'} jobs, "
              f"{r.avail_mb} MB available" + (f"; {r.why}" if r.why else ""))
    return r.status


if __name__ == "__main__":
    sys.exit(main())
