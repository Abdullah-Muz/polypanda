"""The next version's launcher: starts the step that section 4 of its pre-registration has come to
(polypanda.evaluation.nv_gates.State), detached, and writes starts, ends and hours to the ledger.

  python scripts/nv_launch.py start unload_r1_seed0 --dry-run     # every check, starts nothing
  python scripts/nv_launch.py start unload_r1_seed0
  python scripts/nv_launch.py stop --words "<the user's own words>"      # section 7
  python scripts/nv_launch.py status

(run it with the checkout's .venv python, from anywhere)

**It refuses** (`problems`): no GO file; a text that is a DRAFT, not approved, changed since its
approval, or that says other numbers than the reader; code that is not the GO file's commit, byte
for byte; a set that is not the drawn one; a step out of order; too few hours left; more than two
jobs with this one's; too little memory; a run folder it does not know.

**The GO file** (~/scratch/logs/nv/GO_NV) is the user's, never written here. Two lines, the last of
each kind counting: `prereg <commit>`, the full hash of the commit that last changed the approved
text, and `code <commit>`, the commit to run (a new line whenever the sets, the hand-offs or a fix
were committed).

**The jobs** run under a supervisor in a session of its own, so they outlive the terminal. It starts
at most two at once, each in the machine's shared job slot (polypanda.training.v44_jobs), writes
`start` and `end` with the process-hours, and stops the other training when section 7's 2M stop
fires. If the supervisor dies too (a WSL restart), the next command notes the end from the last
sign of life. A crashed training starts again from scratch, its folder moved aside; a crashed test
continues at the same commit."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import nv_gates as ng  # noqa: E402
from polypanda.evaluation import nv_sets  # noqa: E402
from polypanda.training import v44_jobs  # noqa: E402

MAX_JOBS = 2                               # section 9; v44_jobs.CAP, the machine's, is the same
JOB_MB, RESERVE_MB = 3500, 3000            # v4.4's: 3.5 GB a job and 3 GB left
WINDOWS_MB = 5120
POLL, BEAT, SLOT_POLL, STOP_POLL = 5.0, 30.0, 60.0, 60.0
GRACE, KILL = 900.0, 30.0                  # a run past the 2M stop may end by itself; then SIGTERM
POOL_FILE = "data/handoff/nv_place_handoffs_train.json"
HASH = re.compile(r"^[0-9a-f]{40}$")
SUPERVISE = (sys.executable, str(Path(__file__).resolve()), "supervise")


# --- the machine ---------------------------------------------------------------------------------
def windows_free_mb() -> int | None:
    """Windows' free memory, None if it does not answer."""
    exe = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    env = {**os.environ, "WSL_INTEROP": os.environ.get("WSL_INTEROP", "/run/WSL/1_interop")}
    try:
        r = subprocess.run([exe, "-NoProfile", "-Command", "[int]((Get-CimInstance "
                            "Win32_OperatingSystem).FreePhysicalMemory/1024)"], env=env,
                           capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        return int(r.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def born(pid: int) -> str | None:
    """A process's start time since boot: with its number and the boot, it names it for good."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def alive(start: dict) -> bool:
    return start.get("boot") == boot_id() and born(int(start["pid"])) == start.get("born")


@dataclass
class Place:
    """Where things are, and how the machine is asked (tests put their own in)."""
    root: Path = ROOT
    runs: Path = ROOT / "runs"
    logs: Path = Path.home() / "scratch" / "logs" / "nv"
    go: Path = Path.home() / "scratch" / "logs" / "nv" / "GO_NV"
    python: str = str(ROOT / ".venv" / "bin" / "python")
    jobs: Callable[[], int | None] = v44_jobs.count_now
    free_mb: Callable[[], int | None] = v44_jobs.mem_available_mb
    windows_mb: Callable[[], int | None] = windows_free_mb

    @property
    def results(self) -> Path:
        return self.root / ng.RESULTS

    @property
    def ledger(self) -> ng.Ledger:
        return ng.Ledger(self.results / "ledger.jsonl", self.logs / "ledger_tip.json")

    def state(self, facts: ng.Facts) -> ng.Next:
        """What section 4 has come to, every verdict checked against its files."""
        return ng.State(facts, ng.backed(facts, self.root, self.results, self.runs)).next()

    def file(self, job: str, suffix: str) -> Path:
        return self.logs / (job.replace("/", ".") + suffix)


def _git(root: Path, *c: str) -> str | None:
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *c], capture_output=True,
                       text=True)
    return r.stdout.strip() if r.returncode == 0 else None


# --- a step's jobs -------------------------------------------------------------------------------
def train_config(run: str, facts: ng.Facts) -> str:
    """The run's training config. An unload's round 2 has the text's own change after a stall, and
    the one the user named otherwise."""
    skill, rnd = re.fullmatch(r"nv_(unload|place)_(r[12])_seed[012]", run).groups()
    if (skill, rnd) == ("unload", "r2") and facts.named_round2() is not None:
        return ng.NAMED_R2[0]
    return f"configs/nv_{skill}_{rnd}_ppo.yaml"


def run_seed(run: str) -> int:
    return int(run[-1])


def locked_round(facts: ng.Facts) -> int | None:
    """The round whose unload gate PASSED (all three seeds), None if none did."""
    return next((r for r in (1, 2) if (v := facts.readings(f"gate_unload_r{r}"))
                 and v[-1]["verdict"] == ng.PASS), None)


def make_jobs(st: ng.Step, p: Place, facts: ng.Facts, commit: str) -> list[dict]:
    """The step's jobs that are still to run: {"job", "kind", "cmd"}."""
    runs, out = str(p.runs.resolve()), []
    for run in st.runs:
        a = facts.last(run)
        if a is not None and (a["end"] is None or a["end"]["outcome"] in ("finished", "done")):
            continue
        if run == ng.POOL:
            cmd = ["scripts/make_nv_place_pool.py", "--round", str(locked_round(facts)),
                   "--runs", runs, "--work", str(p.logs / "place_pool_work")]
        else:
            cmd = ["scripts/train.py", "--config", train_config(run, facts), "--seed",
                   str(run_seed(run)), "--name", run, "--runs-dir", runs]
        out.append({"job": run, "kind": "pool", "cmd": cmd} if run == ng.POOL else
                   {"job": run, "kind": "train", "cmd": cmd, "config": train_config(run, facts)})
    for name in st.readings:
        for arm in ng.reading(name).arms:
            job = facts.job(name, arm)
            a = facts.last(job)
            if a is not None and (a["end"] is None or a["end"]["outcome"] == "done"
                                  and (p.results / f"{job}.json").exists()):
                continue
            out.append({"job": job, "kind": "test", "reading": name, "cmd": [
                "scripts/evaluate_nv.py", name, "--arm", arm, "--commit", commit, "--runs", runs]})
    for j in out:
        j["cmd"] = ["nice", "-n", "10", p.python, "-u", *j["cmd"]]
    return out


# --- the checks ----------------------------------------------------------------------------------
def go_lines(path: Path) -> dict[str, str]:
    """The GO file's last `prereg` and `code` line."""
    out = {}
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            w = ln.split()
            if len(w) == 2 and w[0] in ("prereg", "code"):
                out[w[0]] = w[1]
    return out


def config_drift(p: Place, prereg: str | None) -> list[str]:
    """Section 12: every configs/nv_*.yaml is the one committed with the approved text. Not meant:
    the sets' lock (made after it) and the change the user names (the ledger has its hashes)."""
    out = _git(p.root, "diff", "--name-only", prereg or "", "HEAD", "--", "configs/nv_*.yaml")
    if not prereg or out is None:
        return ["git cannot compare the configs with the approved commit's"]
    changed = sorted(set(out.splitlines()) - {nv_sets.LOCK, *ng.NAMED_R2})
    return [f"not as committed with the approved text: {', '.join(changed)}"] if changed else []


def code_problems(p: Place) -> list[str]:
    """The approval, the text and the code."""
    go, bad = go_lines(p.go), []
    if not p.go.is_file():
        bad.append(f"no GO file {p.go}: the user writes it")
    for k in ("prereg", "code"):
        if p.go.is_file() and not HASH.match(go.get(k, "")):
            bad.append(f"{p.go}: no line '{k} <full 40-hex commit>'")
    text = nv_sets.text_at_head(p.root)
    if not text:
        bad.append(f"no {nv_sets.PREREG} at HEAD: nothing is approved")
    else:
        bad += [f"{nv_sets.PREREG}: {x}" for x in
                (*nv_sets.text_problems(text), *ng.text_problems(text))]
        last = _git(p.root, "log", "-1", "--format=%H", "HEAD", "--", nv_sets.PREREG)
        if last != go.get("prereg"):
            bad.append(f"{nv_sets.PREREG} last changed at {last}, not at the GO file's "
                       f"{go.get('prereg')}")
        bad += config_drift(p, go.get("prereg"))
    state = ng.code_state(p.root)
    if state["commit"] != go.get("code"):
        bad.append(f"HEAD is {state['commit']}, not the GO file's {go.get('code')}")
    if state["changed_code"] != []:
        bad.append(f"changed or untracked against HEAD: {state['changed_code']}")
    elif _git(p.root, "status", "--porcelain", "--untracked-files=no") != "":
        bad.append("a tracked file is changed: a training would be marked as run on dirty code")
    return bad


def import_problems(p: Place) -> list[str]:
    """The jobs' python must import this checkout's polypanda."""
    r = subprocess.run([p.python, "-c", "import os, polypanda; print(os.path.realpath("
                        "os.path.dirname(polypanda.__file__)))"], capture_output=True, text=True,
                       env=job_env(p), cwd=p.root) if Path(p.python).exists() else None
    want = str((p.root / "src" / "polypanda").resolve())
    if r is None or r.stdout.strip() != want:
        return [f"{p.python} imports polypanda from "
                f"{'nowhere' if r is None else r.stdout.strip() or r.stderr.strip()[-200:]}, not "
                f"{want}"]
    return []


def step_problems(st: ng.Step, p: Place, facts: ng.Facts, jobs: list[dict]) -> list[str]:
    """Order, hours, sets and folders."""
    n, bad = p.state(facts), []
    if st.name not in n.steps and st.name not in n.owed:
        what = [f"start {s}" for s in n.steps] + [f"read {r}" for r in n.readings]
        bad.append(f"{st.name} is out of order: {n.do}, {' or '.join(what) or n.why}")
    elif not jobs:
        bad.append(f"{st.name}: nothing is left to run; read it")
    trains = [j["job"] for j in jobs if j["kind"] == "train"]
    if trains:
        for kind, copy in nv_sets.all_sets():              # section 5: drawn before any training
            f = nv_sets.set_path(kind, copy, p.root)      # (none is drawn for v4.2's place)
            bad += nv_sets.lock_problems(f, f.stem, p.root / nv_sets.LOCK) if f.exists() else [
                f"{f.name} is not drawn: every set is drawn before any training"]
    if facts.sets_lock is not None or not trains:          # (the first training notes the lock)
        bad += ng.sets_lock_problems(facts, p.root)
    for run in trains:
        if (p.runs / run).exists() and run not in facts.jobs:
            bad.append(f"{p.runs / run} exists, but the ledger never started it")
        bad += config_problems(run, p, facts)
    todo = {j["reading"] for j in jobs if "reading" in j}
    if any("place" in j["job"] for j in jobs if j["kind"] != "test"):
        bad += place_problems(st, p, facts)
    for name in [r for r in st.readings if r in todo]:     # (one already read may be older)
        k = facts.attempt(name)
        for arm in ng.reading(name).arms:
            a = facts.last(facts.job(name, arm))
            bad += ng.kept_problems(name, arm, a and a["end"], k, p.results)
        if facts.crashed_twice(name) is not None:
            bad.append(f"{name} crashed twice: you decide (decide \"crash {name}\")")
        was, head = facts.commits(name), _git(p.root, "rev-parse", "HEAD")
        if was and was != {head}:
            bad.append(f"{name} was started at {sorted(map(str, was))}: a test goes on at the same "
                       "commit; for a code fix, you decide (decide \"code_fix " + name + "\")")
    return bad


def place_problems(st: ng.Step, p: Place, facts: ng.Facts) -> list[str]:
    """Section 4: nothing of a new place starts before the unload is locked, and its training
    hand-offs come from that unload's own three seeds."""
    u = locked_round(facts)
    if u is None:
        return ["no unload gate has PASSED for all three seeds: the unload is not locked"]
    if ng.POOL in st.runs:
        return []
    f = p.root / POOL_FILE
    made = ((facts.last(ng.POOL) or {}).get("end") or {}).get("files")
    if not f.is_file() or made != {f.name: ng.sha256(f)}:
        return [f"{POOL_FILE}: not the file its builder left (the ledger)"]
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        made = (d["rehearsal"], d["round"], [d["rollouts"][f"seed{s}"]["final_model.zip"]
                                             for s in ng.SEEDS])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"{POOL_FILE}: not the hand-off builder's ({type(e).__name__})"]
    want = [(facts.trained(ng.run_name("unload", u, s)) or {}).get("models", {}).get("model_sha256")
            for s in ng.SEEDS]
    return [] if made == (False, u, want) else [
        f"{POOL_FILE}: not rolled out from the locked unload of round {u}"]


def config_problems(run: str, p: Place, facts: ng.Facts) -> list[str]:
    """A round's seeds, and a rerun, train on one config (section 8), whose files are committed, for
    the text's steps, and an unload's is evaluated under section 2's rule."""
    import yaml
    c, skill = train_config(run, facts), "unload" if "unload" in run else "place"
    if not (p.root / c).is_file():
        return [f"no {c}"]
    cfg = yaml.safe_load((p.root / c).read_text(encoding="utf-8"))
    env, steps = cfg.get("env_config"), ng.RULES["steps"][skill]
    if not env or not (p.root / env).is_file():
        return [f"{c}: no {env}"]
    named = []
    if c == ng.NAMED_R2[0]:
        got = {f: ng.sha256(p.root / f) for f in ng.NAMED_R2 if (p.root / f).is_file()}
        if env != ng.NAMED_R2[1] or got != facts.named_round2().get("configs"):
            named = [f"{' and '.join(ng.NAMED_R2)}: not the files the user's decision names"]
    if cfg.get("total_timesteps") != steps:
        named.append(f"{c}: {cfg.get('total_timesteps')} steps, not the text's {steps}")
    if skill == "unload" and not evaluated_under_the_rule(p.root / env):
        named.append(f"{env}: its evaluation is not under section 2's grip rule")
    var = (yaml.safe_load((p.root / env).read_text(encoding="utf-8")) or {}).get("variation") or {}
    files = [c, env, *([var["handoff_pool"]] if var.get("handoff_pool") else [])]
    bad = named + [f"not committed: {f}" for f in files
                   if _git(p.root, "ls-files", "--error-unmatch", f) is None]
    first = {a["start"].get("commit") for s in ng.SEEDS
             for a in facts.jobs.get(f"{run[:-1]}{s}", [])}
    for old in sorted(first - {None}):
        if _git(p.root, "diff", "--quiet", old, "HEAD", "--", *files) is None:
            bad.append(f"{', '.join(files)}: not as at {old[:12]}, where this round's training "
                       "started")
    return bad


def evaluated_under_the_rule(env: Path) -> bool:
    from polypanda.environments.cell_unload import CellUnloadConfig
    try:
        a = CellUnloadConfig.from_yaml(env).for_evaluation().action
    except (TypeError, ValueError, KeyError):
        return False
    return ng.same_rule({k: getattr(a, k) for k in ng.GRIP_RULE})


def machine_problems(p: Place, k: int) -> list[str]:
    """`k` jobs of this step at once, beside what runs."""
    n, mb, win, bad = p.jobs(), p.free_mb(), p.windows_mb(), []
    if n is None or n + k > MAX_JOBS:
        bad.append(f"{'?' if n is None else n} jobs run and this starts {k}: at most {MAX_JOBS} at "
                   "once")
    need = k * JOB_MB + RESERVE_MB
    if mb is None or mb < need:
        bad.append(f"{mb} MB free, {need} needed")
    if win is not None and win < WINDOWS_MB:
        bad.append(f"Windows has {win} MB free, {WINDOWS_MB} needed")
    return bad


def countable(p: Place, jobs: list[dict]) -> list[str]:
    """Every job must be one the machine's counter counts, or a third could start beside two."""
    rx = [re.compile(x) for x in v44_jobs.DEFAULT_PATTERNS]
    out = []
    for j in jobs:
        proc = v44_jobs.Proc(0, 0, " ".join(j["cmd"][3:]), str(p.root))
        if not any(r.search(proc.args) for r in rx) or v44_jobs.project(proc) != "polypanda":
            out.append(f"{j['job']}: the machine's job counter would not count it")
    return out


# --- ends nobody noted ---------------------------------------------------------------------------
def outcome_of(j: dict, p: Place, commit: str, code: int | None) -> dict:
    """How a job (a plan's, or its `start` line) that is no longer running ended. `code`: its exit
    status, None if unknown. A test's files go into the ledger by their hashes, finished or not,
    and so do the place's training hand-offs."""
    job = j["job"]
    if j["kind"] == "train":
        skill = "unload" if "unload" in job else "place"
        return ng.training_result(p.runs / job, skill, run_seed(job), commit,
                                  config=p.root / j["config"])
    f = p.root / POOL_FILE if j["kind"] == "pool" else p.results / f"{job}.json"
    if not f.exists() or code not in (0, None):
        return {"outcome": "crashed", **({"files": ng.arm_files(f.parent, f.stem)}
                                         if j["kind"] == "test" else {})}
    return {"outcome": "done", "files": {f.name: ng.sha256(f)} if j["kind"] == "pool" else
            ng.arm_files(f.parent, f.stem)}


def last_sign(job: str, kind: str, start: dict, p: Place) -> float:
    """When a job whose end nobody saw last gave a sign of life."""
    files = [p.file(job, ".beat"), Path(start.get("log") or "")]
    if kind == "train":
        d = p.runs / job
        files += [d / "metadata.yaml", d / "eval" / "evaluations.npz", d / "curriculum.jsonl"]
    elif kind == "test":
        files.append(p.results / f"{job}.part.jsonl")
    t = [f.stat().st_mtime for f in files if f.is_file()]
    return max([float(start["t"]), *t])


def unnoted(facts: ng.Facts, p: Place) -> list[dict]:
    """The `end` of every job the ledger thinks is running, but that neither runs nor has a
    supervisor (a WSL restart, a kill)."""
    out = []
    for job in facts.live():
        s = facts.last(job)["start"]
        if alive(s) or held(p.file(job, ".lock")):
            continue
        res = outcome_of(s, p, s["commit"], None)
        hours = (last_sign(job, s["kind"], s, p) - float(s["t"])) / 3600.0
        out.append({"job": job, "step": s["step"], "hours": round(hours, 6), "exit": None,
                    "unseen": True, **res})
    return out


def held(lock: Path) -> bool:
    """A supervisor holds this job's lock."""
    if not lock.exists():
        return False
    with open(lock) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def current_facts(p: Place, write: bool) -> ng.Facts:
    """The ledger's facts with the ends nobody noted: written, or (a dry run) only imagined."""
    events = p.ledger.events()
    for e in unnoted(ng.Facts(events), p):
        if write:
            p.ledger.append("end", **e)
        events.append({"n": len(events), "event": "end", **e})
    return ng.Facts(events)


# --- starting ------------------------------------------------------------------------------------
def job_env(p: Place) -> dict:
    return {**os.environ, "PYTHONPATH": str(p.root / "src"), "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}


def start(name: str, p: Place, dry: bool, one: bool = False) -> int:
    """Every check, then the step's jobs under a detached supervisor."""
    try:
        st = ng.step(name)
        if dry:
            return _start(st, p, dry, one)
        p.logs.mkdir(parents=True, exist_ok=True)
        with open(p.logs / "launch.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("REFUSE: another launch is being checked")
                return 2
            return _start(st, p, dry, one)
    except (ValueError, ng.LedgerError) as e:
        print(f"REFUSE:\n  {e}")
        return 2


def _start(st: ng.Step, p: Place, dry: bool, one: bool) -> int:
    facts = current_facts(p, write=not dry)
    commit = _git(p.root, "rev-parse", "HEAD") or ""
    jobs = make_jobs(st, p, facts, commit)
    together = st.runs and len(st.runs) > 1                # (seeds 1 and 2: section 4, step 3)
    at_once = 1 if one and not together else min(MAX_JOBS, max(1, len(jobs)))
    used = facts.hours()
    bad = code_problems(p) + import_problems(p) + step_problems(st, p, facts, jobs) \
        + countable(p, jobs) + machine_problems(p, at_once)
    locks = [p.file(j["job"], ".lock") for j in jobs]
    bad += [f"{f.name}: a supervisor still holds it" for f in locks if held(f)]
    print(f"{st.name}: {used:.2f} h used, its charge in section 9 is {st.charge:g} h; "
          f"{len(jobs)} jobs, {at_once} at once, at {commit}")
    for j in jobs:
        a = facts.jobs.get(j["job"], [])
        j["log"] = str(p.file(j["job"], f".{len(a) + 1}.log"))
        if j["kind"] == "train" and a:                     # from scratch: the crashed run aside
            j["aside"] = f"{j['job']}.ended{len(a)}"
            if (p.runs / j["aside"]).exists():
                bad.append(f"{p.runs / j['aside']} exists")
        print(f"  {j['job']}: {' '.join(j['cmd'])}"
              + (f"\n    first: {j['job']} -> {j['aside']}" if "aside" in j else ""))
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if dry:
        print("DRY RUN: every check passed; nothing started, nothing written")
        return 0
    for j in jobs:
        if "aside" in j and (p.runs / j["job"]).exists():
            os.rename(p.runs / j["job"], p.runs / j["aside"])
        p.file(j["job"], ".stop").unlink(missing_ok=True)
        p.file(j["job"], ".beat").unlink(missing_ok=True)
    fds = [open(f, "w") for f in locks]                    # (the supervisor inherits the locks)
    for f in fds:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock = {"sets_lock": ng.sha256(p.root / nv_sets.LOCK)} \
        if facts.sets_lock is None and any(j["kind"] == "train" for j in jobs) else {}
    e = p.ledger.append("launch", step=st.name, commit=commit, prereg=go_lines(p.go).get("prereg"),
                        charge=st.charge,
                        used=round(used, 4), jobs=[j["job"] for j in jobs], **lock)
    plan = p.logs / f"{st.name}.{e['n']}.plan.json"
    plan.write_text(json.dumps({
        "step": st.name, "launch": e["n"], "commit": commit, "at_once": at_once, "jobs": jobs,
        "locks": {j["job"]: f.fileno() for j, f in zip(jobs, fds, strict=True)},
        "place": {"root": str(p.root), "runs": str(p.runs), "logs": str(p.logs),
                  "go": str(p.go), "python": p.python}}, indent=1), encoding="utf-8")
    log = p.logs / f"{st.name}.{e['n']}.log"
    sup = detach([*SUPERVISE, str(plan)], log, job_env(p), [f.fileno() for f in fds])
    for f in fds:
        f.close()
    try:                                                   # (it lives as long as its jobs do)
        code = sup.wait(3.0)
    except subprocess.TimeoutExpired:
        code = None
    if code:
        print(f"FAILED: the supervisor ended at once (exit {code}): {log}")
        return 3
    print(f"STARTED under a supervisor of its own: {log}\n"
          "watch: python scripts/nv_launch.py status")
    return 0


def detach(cmd: list[str], log: Path, env: dict, fds: list[int]) -> subprocess.Popen:
    """`cmd` in a session of its own, with no terminal: closing this one does not reach it."""
    with open(log, "a") as f:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=f, env=env,
                                pass_fds=fds, start_new_session=True, cwd="/")


# --- the supervisor ------------------------------------------------------------------------------
class Supervisor:
    """Runs a plan's jobs, at most `at_once` together, and writes their starts and ends."""

    def __init__(self, plan: dict, p: Place) -> None:
        self.plan, self.p = plan, p
        self.queue, self.running = list(plan["jobs"]), {}
        self.next_slot = 0.0

    def say(self, msg: str) -> None:
        print(f"{ng.now_iso()} {msg}", flush=True)

    def run(self) -> None:
        while self.queue or self.running:
            for job in list(self.running):
                self.look(job)
            for j in [j for j in self.queue if self.p.file(j["job"], ".stop").exists()]:
                self.queue.remove(j)
                self.say(f"{j['job']}: not started, a stop was asked for")
                self.unlock(j["job"])
            if self.queue and len(self.running) < self.plan["at_once"] \
                    and time.time() >= self.next_slot:
                self.try_start(self.queue[0])
            if self.queue or self.running:
                time.sleep(POLL)

    def unlock(self, job: str) -> None:
        fd = self.plan.get("locks", {}).get(job)
        if fd is not None:
            os.close(fd)

    def try_start(self, j: dict) -> None:
        with open(j["log"], "a") as f:
            proc = v44_jobs.take(j["cmd"], wait=False, min_avail_mb=JOB_MB + RESERVE_MB,
                                 label=j["job"], say=self.say, cwd=str(self.p.root),
                                 env=job_env(self.p), stdin=subprocess.DEVNULL, stdout=f,
                                 stderr=f, start_new_session=True)
        if proc is None:                                   # (no slot, or too little memory)
            self.next_slot = time.time() + SLOT_POLL
            return
        self.queue.remove(j)
        now = time.time()
        self.p.ledger.append("start", job=j["job"], step=self.plan["step"], kind=j["kind"],
                             launch=self.plan["launch"], config=j.get("config"),
                             commit=self.plan["commit"], pid=proc.pid, born=born(proc.pid),
                             boot=boot_id(), t=now, log=j["log"])
        self.running[j["job"]] = {**j, "proc": proc, "t": now, "beat": 0.0, "stop": None,
                                  "term": None, "low_since": None, "next_look": 0.0}

    def look(self, job: str) -> None:
        r, now = self.running[job], time.time()
        code = r["proc"].poll()
        if code is not None:
            return self.end(job, code)
        if now - r["beat"] >= BEAT:
            self.p.file(job, ".beat").write_text(f"{now}\n")
            r["beat"] = now
        stop = self.p.file(job, ".stop")
        if r["stop"] is None and stop.exists():
            r["stop"] = stop.read_text().strip() or "stopped_by_user"
        if r["kind"] == "train" and "unload" in job and now >= r["next_look"]:
            r["next_look"] = now + STOP_POLL
            self.two_m(job, now)
        if r["stop"] is not None:
            if r["term"] is None:
                self.say(f"{job}: {r['stop']}, asked to end")
                r["term"] = now
                _signal(r["proc"].pid, signal.SIGTERM)
            elif now - r["term"] >= KILL:
                _signal(r["proc"].pid, signal.SIGKILL)

    def two_m(self, job: str, now: float) -> None:
        """Section 7 while the run is still going: it stops, and so does the seed beside it."""
        r = self.running[job]
        try:
            low = ng.two_m_stop(ng.validations(self.p.runs / job))
        except Exception:                                  # (the file is being written)
            return
        if low:
            self.stop_others(job)
            r["low_since"] = r["low_since"] or now
            if now - r["low_since"] >= GRACE and r["stop"] is None:
                r["stop"] = "stopped_2M"

    def stop_others(self, job: str) -> None:
        for s in ng.SEEDS:
            other = f"{job[:-1]}{s}"
            if other != job and held(self.p.file(other, ".lock")):
                f = self.p.file(other, ".stop")
                if not f.exists():
                    self.say(f"{other}: the 2M stop fired in {job}, so it stops too")
                    f.write_text("stopped_other\n")

    def end(self, job: str, code: int) -> None:
        r = self.running.pop(job)
        hours = (time.time() - r["t"]) / 3600.0
        res = outcome_of(r, self.p, self.plan["commit"], code)
        if r["stop"] is not None and res["outcome"] in ("crashed", "invalid"):
            res = {**res, "outcome": r["stop"]} if r["stop"] != "stopped_2M" else res
        self.p.ledger.append("end", job=job, step=self.plan["step"], hours=round(hours, 6),
                             exit=code, **res)
        self.say(f"{job}: {res['outcome']} after {hours:.2f} h (exit {code})")
        if res["outcome"] == "stopped_2M":
            self.stop_others(job)
        self.unlock(job)


def _signal(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)                                # (the job's session: its workers too)
    except ProcessLookupError:
        pass


def supervise(plan_file: Path) -> int:
    plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    for s in (signal.SIGHUP, signal.SIGINT):
        signal.signal(s, signal.SIG_IGN)
    for fd in plan["locks"].values():
        os.set_inheritable(fd, False)                      # (its jobs must not hold the locks)
    x = plan["place"]
    p = Place(root=Path(x["root"]), runs=Path(x["runs"]), logs=Path(x["logs"]), go=Path(x["go"]),
              python=x["python"])
    Supervisor(plan, p).run()
    return 0


# --- stopping ------------------------------------------------------------------------------------
def stop(words: str, p: Place, wait_s: float = 180.0) -> int:
    """Section 7: the decision into the ledger, then every running job of ours ended. Their partial
    output stays; nothing reads it as a result."""
    facts = current_facts(p, write=True)
    if facts.decided("stop") is None:
        p.ledger.append("decision", about="stop", answer="yes", words=words,
                        read=[f"{k}: {v[-1]['verdict']}" for k, v in facts.verdicts.items()])
    pending = [f.name.removesuffix(".lock") for f in p.logs.glob("*.lock")
               if f.name != "launch.lock" and held(f)]
    for name in pending:                                   # (running, or waiting for a slot)
        (p.logs / f"{name}.stop").write_text("stopped_by_user\n")
    for job in facts.live():
        s = facts.last(job)["start"]
        if not held(p.file(job, ".lock")) and alive(s):    # (its supervisor is gone)
            _signal(int(s["pid"]), signal.SIGTERM)
    end = time.time() + wait_s
    while time.time() < end:
        live = current_facts(p, write=True).live()
        if not live and not any(held(p.logs / f"{n}.lock") for n in pending):
            print("stopped; the decision and the ends are in the ledger")
            return 0
        time.sleep(1.0)
    print(f"still running: {current_facts(p, write=True).live()}; the decision is in the ledger")
    return 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("step")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--one", action="store_true", help="a test's arms one after another, not two "
                   "at once")
    sub.add_parser("stop").add_argument("--words", required=True)
    sub.add_parser("status")
    sub.add_parser("supervise").add_argument("plan", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "supervise":
        return supervise(a.plan)
    p = Place()
    if a.cmd == "start":
        return start(a.step, p, a.dry_run, a.one)
    if a.cmd == "stop":
        try:
            return stop(a.words, p)
        except ng.LedgerError as e:
            print(f"REFUSE: {e}")
            return 2
    try:
        facts = current_facts(p, write=False)
        n = p.state(facts)
    except ng.LedgerError as e:
        print(f"REFUSE: {e}")
        return 2
    print(f"{n.do}: {n.why}; {n.hours:.2f} h used; start {n.steps}, read {n.readings}, owed "
          f"{n.owed}")
    for job in facts.live():
        h = (time.time() - float(facts.last(job)["start"]["t"])) / 3600.0
        print(f"running: {job}, {h:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
