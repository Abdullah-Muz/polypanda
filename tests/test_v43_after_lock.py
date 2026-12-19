"""scripts/v43_after_lock.sh (and its helper scripts/v43_after_lock.py) in a SANDBOX repository:
no real baseline, no training, nothing in this repository touched.

The sandbox is a small git repository with this tree's src/, scripts/, configs/ and the dev set;
a v42-integration branch (a "trialled" commit standing for d832398, then a lock commit adding
visit-time files made from the PLACEHOLDER fixture and the cell lock's entries) and a
v43-train-ready branch. STUBS: scripts/v43_baselines.py is the real runner with the dev set cut
to 2 shifts per length and every play a made-up row (seconds, tiny JSONs); the preflight prints
READY; the training launcher only records that it was called; the tests are trivial. The
orchestrator runs from this tree with --repo <sandbox>; memory comes from a fake meminfo
(V43P_MEMINFO); GO markers would go to a sandbox directory, and none is ever written.

Shown: the refusals without the lock (no --lock, an unknown commit, not on the trialled commit,
more than the lock, a commit after it, code or a mode change in it, a dirty tree, another
branch); the base read from the lock's parent (--base auto: refused when no v43-trial-* branch
holds it, or for a merge lock, ambiguous; a merge lock of one commit with an explicit --base);
the dry run (every command, in order; nothing run, nothing written); the order of the
steps; a SIGTERM in a part (its runner stopped) and the resume (finished parts skipped); a
runner left alive by a SIGKILL refused until it is gone; the memory wait and its time limit; the
go-points (the merge without --merge; the targets: nothing committed by the script; round 1
without GO_r1: the launcher never called); the merge of parts equal to one run of the real
runner (smoke, PLACEHOLDER fixtures) and the merge's refusals; no GO marker written anywhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "scripts" / "v43_after_lock.sh"
HELPER = ROOT / "scripts" / "v43_after_lock.py"
PY = ROOT / ".venv" / "bin" / "python"
EVAL = ["fair", "v42_seed0", "v42_seed1", "v42_seed2", "v41style_seed0", "v41style_seed1",
        "v41style_seed2"]
PARTS = {"svf": ["svf-imm", "svf-bat"], "lw": ["lw-imm", "lw-bat"],
         "rules": ["ect-imm", "ect-bat", "srt-imm", "srt-bat", "cyc-imm", "cyc-bat", "rnd-imm",
                   "rnd-bat", "svf-imm-noA", "svf-imm-noB", "svf-imm-noC", "svf-bat-noA",
                   "svf-bat-noB", "svf-bat-noC"],
         "look8": ["look8"], "look32": ["look32"], "offline": ["offline"]}
MEM = "MemTotal:       15179644 kB\nMemFree:         1000000 kB\nMemAvailable:   {kb} kB\n"

STUB = '''"""TEST STUB (tests/test_v43_after_lock.py): the dev set cut to 2 shifts per length, every
play a made-up row, so a baselines run takes seconds and writes a tiny JSON. Sandbox only."""
import os
import sys
import time
import zlib


def install(ev):
    calls = os.environ.get("V43STUB_CALLS")
    if calls and sys.argv[0].endswith("v43_baselines.py"):
        with open(calls, "a") as f:
            f.write("v43_baselines " + " ".join(sys.argv[1:]) + "\\n")
    real_load = ev.load_set
    slept = set()

    def load_set(name, path=None):
        d = real_load(name, path)
        seen, keep = {}, []
        for s in d["shifts"]:
            if seen.get(s["n_modules"], 0) < 2:
                keep.append(s)
                seen[s["n_modules"]] = seen.get(s["n_modules"], 0) + 1
        d["shifts"] = keep
        return d

    def play_one(player, variant, tm, shift, stretch=False, policy=None):
        for spec in filter(None, os.environ.get("V43STUB_SLEEP", "").split(",")):
            p, _, sec = spec.partition("=")
            if p == player and p not in slept:
                slept.add(p)
                time.sleep(float(sec))
        if player in os.environ.get("V43STUB_FAIL", "").split(","):
            raise SystemExit(f"stub: {player} told to fail")
        h = zlib.crc32(f"{player}|{variant}|{tm.name}|{shift['shift_seed']}".encode())
        off = {"svf-imm": 0.0, "lw-imm": -2.0, "ect-imm": -0.6,
               "srt-imm": 0.4 if tm.name == "v42_seed1" else -0.4}.get(player, -1.0 - h % 7 / 10)
        if player in ev.SEARCHES:
            off = 1.0
        jph = 40.0 + zlib.crc32(tm.name.encode()) % 20 + off + h % 100 / 1000
        return {"judged_per_hour": jph, "skipped_retests": int(h % 3 == 0),
                "makespan_s": 3000.0 + h % 500, "not_tested": 0, "loads_A": 1, "loads_B": 1,
                "loads_C": 1}

    ev.load_set = load_set
    ev.play_one = play_one
'''
PREFLIGHT = 'print("READY for training (TEST STUB: the sandbox\'s preflight)")\n'
TRAIN = """#!/bin/bash
# TEST STUB: records the call, never trains
SEEDS="0 1 2"
echo "train_scheduler_v43.sh $*" >> "${V43STUB_CALLS:-/dev/null}"
case " $* " in *" --dry-run "*) echo "dry run: every check passed" ;; esac
exit 0
"""
TESTS = ["test_v43_stub.py", "test_cell_scheduler.py", "test_cell_scheduler_env.py",
         "test_test_cell.py", "test_grip_beliefs.py", "test_v42_cell.py"]


def git(repo: Path, *a: str, check: bool = True, env: dict | None = None) -> str:
    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if check and r.returncode:
        raise AssertionError(f"git {a}: {r.stderr}")
    return r.stdout.strip()


def commit(repo: Path, paths: list[str], msg: str) -> str:
    git(repo, "add", "--", *paths)
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def fake_timing(cell: str, tray: bool) -> str:
    d = json.loads((ROOT / "tests/data/placeholder_timing_a.json").read_text())
    d["name"] = cell
    d["observed"] = {"source": {"cell": cell, "binding": True, "note": "TEST STUB"}}
    d["estimated"] = [*(d.get("estimated") or []),
                      *(["drive tray->TB (TEST STUB estimate)"] if tray else [])]
    return json.dumps(d)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    t = tmp_path_factory.mktemp("v43_after_lock") / "repo"
    t.mkdir()
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    for d in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / d, t / d, ignore=ign)
    (t / "eval_sets").mkdir()
    for n in ("dev", "final", "stretch"):
        shutil.copy(ROOT / f"eval_sets/scheduler_{n}_v1.json", t / "eval_sets")
    (t / "docs").mkdir()
    shutil.copy(ROOT / "docs/v4_3_targets.md", t / "docs")
    shutil.copy(ROOT / ".gitignore", t / ".gitignore")
    (t / "tests").mkdir()
    for n in TESTS:
        (t / "tests" / n).write_text("def test_stub():\n    pass\n")
    vb = (ROOT / "scripts/v43_baselines.py").read_text()
    anchor = "from polypanda.scheduling import v43_eval as ev\n"
    assert anchor in vb
    (t / "scripts/v43_baselines.py").write_text(
        vb.replace(anchor, anchor + "import _v43stub  # TEST STUB\n_v43stub.install(ev)\n"))
    (t / "scripts/_v43stub.py").write_text(STUB)
    (t / "scripts/v43_train_preflight.py").write_text(PREFLIGHT)
    (t / "scripts/train_scheduler_v43.sh").write_text(TRAIN)
    for n in ("v43_after_lock.sh", "v43_after_lock.py"):       # runs from this tree, --repo
        (t / "scripts" / n).unlink(missing_ok=True)
    git(t, "init", "-q", "-b", "main")
    git(t, "config", "user.name", "sandbox")
    git(t, "config", "user.email", "sandbox@invalid")
    root = commit(t, ["."], "sandbox root")
    git(t, "checkout", "-q", "-b", "v42-integration")
    (t / "docs/v4_2_cell.md").write_text("the trialled fixes (stub)\n")
    base = commit(t, ["docs/v4_2_cell.md"], "the trialled v4.2 commit (stands for d832398)")
    loo = [c for c in yaml.safe_load((t / "configs/cell_scheduler_v1.yaml").read_text())
           ["timing_cells"] if c.startswith("loo_")]
    lines = []
    for i, c in enumerate([*EVAL, *loo]):
        p = t / f"results/v4/v42_cell/visit_times/{c}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(fake_timing(c, tray=i % 2 == 0))
        lines.append(f"    {c}: {{file: {p.relative_to(t)}, sha256: '{sha16(p)}'}}\n")
    y = (t / "configs/v42_cells.yaml").read_text()
    assert "cell_lock:\n  visit_times: {}" in y
    (t / "configs/v42_cells.yaml").write_text(
        y.replace("cell_lock:\n  visit_times: {}", "cell_lock:\n  visit_times:\n" + "".join(lines)))
    (t / "docs/v4_2_targets.md").write_text("the v4.2 cell lock (stub)\n")
    lock = commit(t, ["configs/v42_cells.yaml", "docs/v4_2_targets.md", "results"],
                  "the v4.2 cell lock (stub)")
    git(t, "checkout", "-q", "-b", "v43-train-ready", root)
    (t / "docs/v4_3_progress.md").write_text("v4.3 work (stub)\n")
    commit(t, ["docs/v4_3_progress.md"], "v4.3 work (stub)")
    (t / ".venv").symlink_to(ROOT / ".venv")
    return SimpleNamespace(dir=t, root=root, base=base, lock=lock)


@pytest.fixture
def sb(template, tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(template.dir, repo, symlinks=True)
    logs = tmp_path / "trainlogs"
    logs.mkdir()
    s = SimpleNamespace(repo=repo, state=tmp_path / "state", logs=logs, calls=tmp_path / "calls",
                        mem=tmp_path / "meminfo", tmp=tmp_path, root=template.root,
                        base=template.base, lock=template.lock)
    set_mem(s, 100.0)
    return s


def set_mem(s, gb: float) -> None:
    tmp = s.mem.with_suffix(".tmp")
    tmp.write_text(MEM.format(kb=int(gb * 1048576)))
    os.replace(tmp, s.mem)


def argv(s, *args, lock: str | None = "", base: str | None = "") -> list[str]:
    """base "": --base, the trialled commit; None: no --base (auto, the lock's parent)."""
    a = ["bash", str(SH), "--repo", str(s.repo), "--state", str(s.state), "--poll", "1",
         "--jobs", "1"]
    if base is not None:
        a += ["--base", base or s.base]
    if lock is not None:
        a += ["--lock", lock or s.lock]
    return [*a, *args]


def environ(s, **kw) -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in ("PYTHONPATH", "V43STUB_SLEEP", "V43STUB_FAIL", "V43_TRAIN_LOGDIR")}
    return {**e, "V43P_MEMINFO": str(s.mem), "V43_TRAIN_LOGDIR": str(s.logs),
            "V43STUB_CALLS": str(s.calls), **kw}


def run(s, *args, lock: str | None = "", base: str | None = "", **kw) -> tuple[int, str]:
    r = subprocess.run(argv(s, *args, lock=lock, base=base), env=environ(s, **kw),
                       capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def popen(s, *args, **kw) -> tuple[subprocess.Popen, Path]:
    out = s.tmp / f"bg_{time.time_ns()}.out"
    p = subprocess.Popen(argv(s, *args), env=environ(s, **kw), stdout=out.open("w"),
                         stderr=subprocess.STDOUT)
    return p, out


def wait_for(cond, what: str, timeout: float = 300, p: subprocess.Popen | None = None,
             out: Path | None = None):
    """Poll `cond` until true; fail early if the background run `p` has ended."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        if p is not None and p.poll() is not None:
            raise AssertionError(f"the run ended (exit {p.returncode}) before {what}:\n"
                                 + (out.read_text() if out else ""))
        time.sleep(0.5)
    raise AssertionError(f"timed out waiting for {what}:\n" + (out.read_text() if out else ""))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    st = Path(f"/proc/{pid}/stat")
    return st.exists() and st.read_text().split(") ")[-1][:1] != "Z"


def part_calls(s) -> list[str]:
    """The baselines parts run, in order (the stub's record; dry runs left out)."""
    out = []
    if not s.calls.exists():
        return out
    for line in s.calls.read_text().splitlines():
        if line.startswith("v43_baselines ") and "--players" in line:
            ps = line.split("--players ")[1].split(" --")[0].split()
            out.append(next(k for k, v in PARTS.items() if v == ps))
    return out


def steps(s) -> list[str]:
    return [ln.split(" step ", 1)[1] for ln in (s.state / "steps.log").read_text().splitlines()
            if " step " in ln]


def in_order(text: str, needles: list[str]) -> None:
    pos = -1
    for n in needles:
        i = text.find(n, pos + 1)
        assert i > pos, f"{n!r} not after position {pos}:\n{text}"
        pos = i


# --- refusals ------------------------------------------------------------------------------------
def test_refuses_without_the_lock_commit(sb):
    head = git(sb.repo, "rev-parse", "HEAD")
    rc, out = run(sb, lock=None)
    assert rc == 1 and "no --lock" in out
    rc, out = run(sb, lock="0" * 40)
    assert rc == 1 and "no commit" in out
    rc, out = run(sb, lock="v43-train-ready")
    assert rc == 1 and "does not descend from the trialled" in out
    rc, out = run(sb, base=sb.root)                     # the lock is not the only commit
    assert rc == 1 and "2 commits from" in out
    rc, out = run(sb, lock=sb.base)                     # the trialled commit itself
    assert rc == 1 and "0 commits from" in out
    # a commit after the lock on v42-integration
    after = git(sb.repo, "commit-tree", f"{sb.lock}^{{tree}}", "-p", sb.lock, "-m", "after")
    git(sb.repo, "update-ref", "refs/heads/v42-integration", after)
    rc, out = run(sb)
    assert rc == 1 and "v42-integration is at" in out and "not trialled" in out
    git(sb.repo, "update-ref", "refs/heads/v42-integration", sb.lock)
    # nothing ran, nothing changed
    assert git(sb.repo, "rev-parse", "HEAD") == head
    assert not sb.calls.exists() and not list((sb.state / "parts").iterdir())


def alt_lock(s, path: str, mode: str, content: bytes | None) -> str:
    """A lock commit on the trialled one with one more file changed (plumbing; nothing checked
    out), made the tip of v42-integration."""
    idx = {"GIT_INDEX_FILE": str(s.tmp / "alt.index")}
    git(s.repo, "read-tree", s.lock, env=idx)
    blob = (git(s.repo, "rev-parse", f"{s.lock}:{path}") if content is None else
            subprocess.run(["git", "-C", str(s.repo), "hash-object", "-w", "--stdin"],
                           input=content, capture_output=True).stdout.decode().strip())
    git(s.repo, "update-index", "--cacheinfo", f"{mode},{blob},{path}", env=idx)
    tree = git(s.repo, "write-tree", env=idx)
    c = git(s.repo, "commit-tree", tree, "-p", s.base, "-m", "lock with more")
    git(s.repo, "update-ref", "refs/heads/v42-integration", c)
    return c


def test_refuses_a_lock_that_changes_code_or_modes(sb):
    c = alt_lock(sb, "src/polypanda/__init__.py", "100644", b"# changed\n")
    rc, out = run(sb, lock=c)
    assert rc == 1 and "changes more than configs/v42_cells.yaml" in out
    c = alt_lock(sb, "docs/v4_3_targets.md", "100755", None)
    rc, out = run(sb, lock=c)
    assert rc == 1 and "changes file modes" in out
    rc, out = run(sb, "--accept-lock-diff", "--through", "ancestry", lock=c)
    assert rc == 0, out


def test_refuses_a_dirty_tree_or_another_branch(sb):
    (sb.repo / "configs/v43_baselines.yaml").write_text("changed\n")
    rc, out = run(sb)
    assert rc == 1 and "not clean" in out
    git(sb.repo, "checkout", "-q", "--", "configs/v43_baselines.yaml")
    git(sb.repo, "checkout", "-q", "main")
    rc, out = run(sb)
    assert rc == 1 and "not v43-train-ready" in out


def test_the_base_read_from_the_locks_parent(sb):
    """--base auto (the default): the base is the lock's parent, taken only if a v43-trial-*
    branch holds it; a merge lock is ambiguous (refused) unless --base names its first parent
    and its other side is one commit."""
    head = git(sb.repo, "rev-parse", "HEAD")
    # the dry run shows the base it would read, and refuses nothing
    rc, out = run(sb, "--dry-run", base=None)
    assert rc == 0 and f"read from the lock's parent: {sb.base[:12]}" in out, out
    assert "for-each-ref --contains" in out and not sb.state.exists()
    # no trial branch holds the lock's parent: not trialled
    rc, out = run(sb, "--through", "ancestry", base=None)
    assert rc == 1 and "is on no v43-trial-* branch" in out and sb.base[:12] in out, out
    # a trial merge of the base into v43-train-ready (plumbing; nothing checked out)
    trial = git(sb.repo, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-p", sb.base, "-m", "trial")
    git(sb.repo, "update-ref", "refs/heads/v43-trial-sandbox", trial)
    rc, out = run(sb, "--through", "ancestry", base=None)
    assert rc == 0, out
    assert f"read from the lock's parent: {sb.base[:12]}" in out and "v43-trial-sandbox" in out
    assert f"ancestry ok: lock {sb.lock} (one commit) on {sb.base}" in (
        sb.state / "steps.log").read_text()
    # a commit after the trialled one (not trialled), then the lock on it: refused
    mid = git(sb.repo, "commit-tree", f"{sb.base}^{{tree}}", "-p", sb.base, "-m", "untrialled")
    lk = git(sb.repo, "commit-tree", f"{sb.lock}^{{tree}}", "-p", mid, "-m", "lock on it")
    git(sb.repo, "update-ref", "refs/heads/v42-integration", lk)
    rc, out = run(sb, "--through", "ancestry", lock=lk, base=None)
    assert rc == 1 and f"lock's parent {mid[:12]} is on no v43-trial-* branch" in out, out
    # the lock as a merge of one commit (made on a side branch) into the trialled base
    side = git(sb.repo, "commit-tree", f"{sb.lock}^{{tree}}", "-p", sb.base, "-m", "lock, side")
    m = git(sb.repo, "commit-tree", f"{sb.lock}^{{tree}}", "-p", sb.base, "-p", side, "-m", "merge")
    git(sb.repo, "update-ref", "refs/heads/v42-integration", m)
    rc, out = run(sb, "--through", "ancestry", lock=m, base=None)
    assert rc == 1 and "is a merge (2 parents" in out and "ambiguous" in out, out
    rc, out = run(sb, "--through", "ancestry", lock=m)              # --base: its first parent
    assert rc == 0 and f"a merge of one commit, {side[:12]}" in out, out
    # a merge whose other side is two commits: more than the lock
    side2 = git(sb.repo, "commit-tree", f"{sb.lock}^{{tree}}", "-p", side, "-m", "lock, side 2")
    m2 = git(sb.repo, "commit-tree", f"{sb.lock}^{{tree}}", "-p", sb.base, "-p", side2, "-m", "m2")
    git(sb.repo, "update-ref", "refs/heads/v42-integration", m2)
    rc, out = run(sb, "--through", "ancestry", lock=m2)
    assert rc == 1 and "3 commits from" in out, out
    # nothing ran, nothing changed
    assert git(sb.repo, "rev-parse", "HEAD") == head and not sb.calls.exists()
    assert not git(sb.repo, "status", "--porcelain", "-uno")


# --- the dry run ---------------------------------------------------------------------------------
def test_dry_run_prints_every_command_and_runs_nothing(sb):
    head = git(sb.repo, "rev-parse", "HEAD")
    rc, out = run(sb, "--dry-run")
    assert rc == 0, out
    in_order(out, ["merge-base --is-ancestor", "lock-yaml", "python-check",
                   "git merge-tree --write-tree", "STOP at a go-point: the re-merge",
                   "git merge --no-ff", "wait until MemAvailable", "-m pytest",
                   "v43_train_preflight.py", " drives ", "parts-check",
                   "scripts/v43_baselines.py --dry-run",
                   "--players svf-imm svf-bat", "--players lw-imm lw-bat",
                   "--players " + " ".join(PARTS["rules"]), "--players look8",
                   "--players look32", "--players offline", " merge --repo", " validate ",
                   " table ", "STOP at a go-point: the targets", "r1-check", "GO_r1",
                   "STOP at a go-point: round 1",
                   "train_scheduler_v43.sh --round r1 --dry-run",
                   "train_scheduler_v43.sh --round r1\n"])
    assert out.count("wait until MemAvailable") == 1 + len(PARTS)
    assert not sb.state.exists() and not sb.calls.exists()
    assert git(sb.repo, "rev-parse", "HEAD") == head and not git(sb.repo, "status",
                                                                 "--porcelain", "-uno")


# --- the whole way, with a kill and a resume ------------------------------------------------------
def test_order_kill_resume_and_the_go_points(sb):
    head0 = git(sb.repo, "rev-parse", "HEAD")
    # 1. no --merge: the report, then the re-merge's go-point
    rc, out = run(sb)
    assert rc == 3 and "STOP at a go-point: the re-merge" in out, out
    assert "result: NO CONFLICT" in (sb.state / "merge_report.txt").read_text()
    assert git(sb.repo, "rev-parse", "HEAD") == head0 and not sb.calls.exists()
    # 2. --merge, look32's part sleeping: SIGTERM while it runs
    p, bg = popen(sb, "--merge", V43STUB_SLEEP="look32=120")
    pidf = sb.state / "parts/look32.pid"
    pid = int(wait_for(lambda: pidf.exists() and pidf.read_text().strip(), "look32 to start",
                       p=p, out=bg))
    time.sleep(1)
    for k in ("svf", "lw", "rules", "look8"):
        assert (sb.state / f"parts/{k}.done").exists()
    assert not (sb.state / "parts/offline.json").exists()
    p.send_signal(signal.SIGTERM)
    assert p.wait(60) == 130, bg.read_text()
    wait_for(lambda: not alive(pid), "the look32 runner to stop", 30)
    assert not pidf.exists() and not (sb.state / "parts/look32.done").exists()
    assert "interrupted during part look32" in (sb.state / "steps.log").read_text()
    merge_sha = git(sb.repo, "rev-parse", "HEAD")
    assert git(sb.repo, "rev-parse", "HEAD^1") == head0
    assert git(sb.repo, "rev-parse", "HEAD^2") == sb.lock
    # 3. the resume: finished parts skipped, then dev.json, the table, the targets' go-point
    rc, out = run(sb, "--merge")
    assert rc == 3 and "STOP at a go-point: the targets" in out, out
    for k in ("svf", "lw", "rules", "look8"):
        assert f"part {k}: done before" in out
    assert part_calls(sb) == ["svf", "lw", "rules", "look8", "look32", "look32", "offline"]
    in_order("\n".join(steps(sb)), [
        "1 ancestry", "2 merge report", "3 the re-merge", "4 the v4.3 tests",
        "5 preflight", "6 the baselines", "6 part svf", "6 part lw", "6 part rules",
        "6 part look8", "6 part look32",                         # killed
        "1 ancestry", "6 the baselines", "6 part look32", "6 part offline",
        "7 merge the parts", "8 the targets table", "9 go-point: the targets"])
    dev = sb.repo / "results/v4/v43_baselines/dev.json"
    b = json.loads(dev.read_text())
    assert b["complete"] and sorted(b["parts"]) == sorted(PARTS)
    assert b["bar"]["s45"]["v42_seed1"] == "srt-imm" and b["bar"]["s45"]["fair"] == "svf-imm"
    assert "## 4. The bar" in out and "drive tray->TB" in out
    assert (sb.state / "targets_table.md").exists()
    # the script committed nothing: HEAD is the merge, dev.json untracked
    assert git(sb.repo, "rev-parse", "HEAD") == merge_sha
    assert "?? results/" in git(sb.repo, "status", "--porcelain")
    # 4. the user's go: dev.json committed, the targets filled, approved, committed
    commit(sb.repo, ["results/v4/v43_baselines/dev.json"], "the baselines (sandbox user)")
    t = sb.repo / "docs/v4_3_targets.md"
    t.write_text("*Approved by the user on 2026-12-19*\n" + t.read_text().replace("TBD", "x"))
    commit(sb.repo, ["docs/v4_3_targets.md"], "the targets (sandbox user)")
    rc, out = run(sb, "--merge")
    assert rc == 3 and "STOP at a go-point: round 1" in out, out
    assert "cell_scheduler_ppo_r1.yaml is not committed" in out and "GO_r1" in out
    assert "dev.json exists: the baselines are not rerun" in out
    # 5. round 1's config committed: still no GO_r1 (only the user writes it): stops again
    shutil.copy(sb.repo / "configs/cell_scheduler_ppo.yaml",
                sb.repo / "configs/cell_scheduler_ppo_r1.yaml")
    commit(sb.repo, ["configs/cell_scheduler_ppo_r1.yaml"], "round 1's config (sandbox user)")
    rc, out = run(sb, "--merge")
    assert rc == 3 and f"no {sb.logs}/GO_r1" in out, out
    assert "round 1's settings" not in out                  # r1-check passed
    assert "train_scheduler_v43.sh" not in sb.calls.read_text()
    assert not list(sb.logs.iterdir())


def test_a_runner_left_alive_is_refused_until_it_is_gone(sb):
    a = ("--merge", "--skip-tests", "--through", "baselines")
    p, bg = popen(sb, *a, V43STUB_SLEEP="svf=120")
    pidf = sb.state / "parts/svf.pid"
    pid = int(wait_for(lambda: pidf.exists() and pidf.read_text().strip(), "svf to start",
                       p=p, out=bg))
    p.send_signal(signal.SIGKILL)                        # the orchestrator only
    p.wait(30)
    try:
        assert alive(pid)
        rc, out = run(sb, *a)
        assert rc == 1 and "part svf is still running" in out, out
    finally:
        os.killpg(pid, signal.SIGKILL)
    wait_for(lambda: not alive(pid), "the svf runner to die", 30)
    rc, out = run(sb, *a)
    assert rc == 0 and "stopping after step 'baselines'" in out, out
    assert part_calls(sb) == ["svf", *PARTS]


def test_a_failed_part_reruns_alone(sb):
    a = ("--merge", "--skip-tests", "--through", "baselines")
    rc, out = run(sb, *a, V43STUB_FAIL="ect-imm")
    assert rc == 1 and "part rules failed" in out, out
    rc, out = run(sb, *a)
    assert rc == 0, out
    assert part_calls(sb) == ["svf", "lw", "rules", "rules", "look8", "look32", "offline"]


def test_waits_for_memory_before_a_part(sb):
    set_mem(sb, 1.0)
    p, bg = popen(sb, "--merge", "--skip-tests", "--through", "baselines", "--reserve-gb", "2")
    log = sb.state / "steps.log"
    wait_for(lambda: log.exists() and "waiting for memory" in log.read_text(), "the wait",
             p=p, out=bg)
    time.sleep(3)
    assert part_calls(sb) == [] and p.poll() is None
    set_mem(sb, 10.0)
    assert p.wait(300) == 0, bg.read_text()
    assert "memory 10.0 GB >= 2.5 GB: baselines part svf" in log.read_text()
    assert part_calls(sb) == list(PARTS)


def test_gives_up_waiting_after_max_wait(sb):
    set_mem(sb, 1.0)
    rc, out = run(sb, "--merge", "--skip-tests", "--max-wait", "2")
    assert rc == 1 and "memory: waited 2s" in out
    assert part_calls(sb) == []


def test_never_writes_a_go_marker():
    for f in (SH, HELPER):
        for line in f.read_text().splitlines():
            code = line.split("#")[0] if f == SH else line
            assert not re.search(r"\btouch\b[^\n]*GO_", code), line
            assert not re.search(r">>?\s*\"?[^\s;|&]*GO_", code), line
    assert "GO_" not in HELPER.read_text()


# --- the merge against one run of the real runner (smoke, PLACEHOLDER fixtures) ------------------
CHOSEN = ["lw-imm", "lw-bat", "ect-imm", "srt-imm", "svf-imm", "svf-bat", "rnd-imm",
          "svf-imm-noA", "svf-imm-noB", "svf-imm-noC", "look8"]      # the code's order
SPLIT = {"a": ["svf-imm", "svf-bat"], "b": ["lw-imm", "lw-bat"],
         "c": ["ect-imm", "srt-imm", "rnd-imm", "svf-imm-noA", "svf-imm-noB", "svf-imm-noC"],
         "d": ["look8"]}


def baselines(out: Path, players: list[str]) -> None:
    r = subprocess.run([str(PY), "scripts/v43_baselines.py", "--smoke", "--timing-files",
                        "tests/data/placeholder_timing_a.json", "--limit", "1", "--variants",
                        "s45", "v43", "--search-variants", "s45", "--search-subset", "1",
                        "--players", *players, "--out", str(out)], cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr


def helper(*a: str) -> tuple[int, str]:
    r = subprocess.run([str(PY), str(HELPER), *a], cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                       capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


def test_the_merge_of_parts_is_the_one_run(tmp_path):
    whole = tmp_path / "whole.json"
    baselines(whole, CHOSEN)
    parts = tmp_path / "parts"
    parts.mkdir()
    for k, ps in SPLIT.items():
        baselines(parts / f"{k}.json", ps)
    merged = tmp_path / "merged.json"
    rc, out = helper("merge", "--repo", str(ROOT), "--parts-dir", str(parts), "--names",
                     *SPLIT, "--out", str(merged), "--smoke")
    assert rc == 0, out
    w, m = json.loads(whole.read_text()), json.loads(merged.read_text())
    assert m["complete"] and m["bar"]
    for k in ("results", "bar", "summary", "complete", "players", "search", "cells", "set",
              "set_name", "set_digest", "set_index", "n_shifts", "variants", "judged",
              "bar_candidates", "smoke", "what", "tool", "git"):
        assert m[k] == w[k], k
    # merged again: unchanged; another output in its place: refused
    rc, out = helper("merge", "--repo", str(ROOT), "--parts-dir", str(parts), "--names",
                     *SPLIT, "--out", str(merged), "--smoke")
    assert rc == 0 and "unchanged" in out
    merged.write_text("{}")
    rc, out = helper("merge", "--repo", str(ROOT), "--parts-dir", str(parts), "--names",
                     *SPLIT, "--out", str(merged), "--smoke")
    assert rc == 1 and "exists and differs" in out
    # a player in two parts; a part from another commit; never the binding path when smoke
    shutil.copy(parts / "a.json", parts / "e.json")
    rc, out = helper("merge", "--repo", str(ROOT), "--parts-dir", str(parts), "--names",
                     *SPLIT, "e", "--out", str(tmp_path / "m2.json"), "--smoke")
    assert rc == 1 and "in parts a and e" in out
    b = json.loads((parts / "d.json").read_text())
    b["git"]["commit"] = "0" * 40
    (parts / "d.json").write_text(json.dumps(b))
    rc, out = helper("merge", "--repo", str(ROOT), "--parts-dir", str(parts), "--names",
                     *SPLIT, "--out", str(tmp_path / "m3.json"), "--smoke")
    assert rc == 1 and "git" in out and "differs" in out
    rc, out = helper("merge", "--repo", str(ROOT), "--parts-dir", str(parts), "--names",
                     *SPLIT, "--out", str(ROOT / "results/v4/v43_baselines/dev.json"), "--smoke")
    assert rc == 1 and "never writes the baselines' path" in out
