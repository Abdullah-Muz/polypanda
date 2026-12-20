"""v4.3 phase 4: the physics cells' guard (evaluation/v43_cell.py), their runner
(scripts/run_v43_cell.py) and the launcher (scripts/final_cell_v43.sh). DRY RUNS ONLY: no
physics shift runs here. The scheduler is a 2,048-step smoke run on the PLACEHOLDER fixtures
(configs/cell_scheduler_ppo_launch_smoke.yaml), never a candidate; the lock tables and cell locks
that let a guard pass are a test's own, in temporary directories."""

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from polypanda.evaluation import test_cell as tc
from polypanda.evaluation import v42_cell as vc
from polypanda.evaluation import v43_cell as v43
from polypanda.scheduling.v43_eval import DIGESTS, EVAL_CELLS, sha16

ROOT = Path(__file__).resolve().parents[1]
PH = "tests/data/placeholder_timing_a.json"
FINAL = [str(s) for s in v43.FINAL_SEEDS]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    out = subprocess.run([sys.executable, "scripts/train.py", "--config",
                          "configs/cell_scheduler_ppo_launch_smoke.yaml", "--name", "smoke",
                          "--runs-dir", str(d)], cwd=ROOT, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    return d / "smoke"


# the runner as it is, but with the v4.2 cell lock emptied: the state before the cell lock commit
NO_CELL_LOCK = ("import runpy, sys; from polypanda.evaluation import v42_cell as vc; "
                "vc.DEFINITIONS = vc.DEFINITIONS | {'cell_lock': {'visit_times': {}}}; "
                "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def runner(*args, env=None, timeout=600, cell_lock=True) -> subprocess.CompletedProcess:
    pre = [] if cell_lock else ["-c", NO_CELL_LOCK]
    return subprocess.run([sys.executable, *pre, "scripts/run_v43_cell.py", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "MUJOCO_GL": "egl", **(env or {})})


def refusals(stderr: str) -> list[str]:
    """The runner's "REFUSED, the final shifts" list."""
    return [x[4:] for x in stderr.splitlines() if x.startswith("  - ")]


def _lock_checkpoints_here() -> bool:
    """Every lock's checkpoints, which the runner hashes (runs/ is in neither git nor CI)."""
    for lock in tc.LOCK_TABLE.values():
        path, _, which = lock["run"].partition("@")
        for seed in lock["seeds"]:
            run = ROOT / path.format(seed=seed)
            names = (f"{which}_model.zip", f"{which}_vecnormalize.pkl")
            if not all((run / n).exists() for n in names):
                return False
    return True


# --- the cells and the seeds ---------------------------------------------------------------------
def test_the_seven_cells():
    assert v43.cell_names() == ["fair", "v42_seed0", "v42_seed1", "v42_seed2", "allrl_seed0",
                                "allrl_seed1", "allrl_seed2"]
    assert v43.parse("allrl_seed2") == ("allrl", "v42_seed2", 2)
    assert v43.parse("fair") == ("fair", "fair", None)
    assert v43.scheduler_of("allrl_seed1") == "policy" and v43.scheduler_of("v42_seed1") == "svf"
    with pytest.raises(ValueError):
        v43.parse("v41style_seed0")


def test_the_development_seeds():
    assert v43.dev_seed_problems([100, 101, 119]) == []
    msgs = dict(zip([3001, 2001, 1001, 50, 150], v43.dev_seed_problems([3001, 2001, 1001, 50,
                                                                         150]), strict=True))
    assert "--final-shift" in msgs[3001] and "never in v4.3" in msgs[2001]
    assert "1001-1006" in msgs[1001] and "v4.2's" in msgs[50] and "100-119" in msgs[150]
    assert set(v43.FINAL_SEEDS).isdisjoint(vc.FINAL_SEEDS)


# --- the guard with a test's own locks -----------------------------------------------------------
def _world(tmp_path):
    defs = copy.deepcopy(vc.DEFINITIONS)
    entries = {}
    for name in EVAL_CELLS:
        d = json.loads((ROOT / PH).read_text())
        d["name"], d["observed"] = f"fit of {name} (test)", {"source": {"cell": name,
                                                                         "binding": True}}
        f = tmp_path / "results" / f"{name}.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(d))
        entries[name] = {"file": f"results/{name}.json", "sha256": sha16(f)}
    defs["cell_lock"] = {"visit_times": entries}
    locks = {s: {"run": f"runs/{s}_seed{{seed}}@final", "doc": "test",
                 "seeds": {k: ("a" * 16, "b" * 16) for k in (0, 1, 2)}} for s in vc.SKILLS}
    return defs, locks


def _skills(cell):
    return {slot: ({"actor": a, "run": a[4:], "locked_seed": cell.policy_seed}
                   if a.startswith("run:") else {"actor": a}) for slot, a in cell.actors.items()}


def test_the_final_guard_is_v42s_plus_v43s(tmp_path, monkeypatch):
    defs, locks = _world(tmp_path)
    monkeypatch.setattr(tc, "LOCK_TABLE", locks)
    cell = vc.resolve("v42_seed0", defs=defs, locks=locks)
    sk = _skills(cell)
    ok = v43.final_problems("allrl_seed0", cell, sk, v43.FINAL_SEEDS, 30, "policy", [], defs,
                            locks, tmp_path)
    assert ok == []
    assert v43.final_problems("v42_seed0", cell, sk, v43.FINAL_SEEDS, 30, "svf", [], defs,
                              locks, tmp_path) == []
    bad = "\n".join(v43.final_problems("allrl_seed0", cell, sk, vc.FINAL_SEEDS, 6, "svf",
                                       ["the scheduler: X"], defs, locks, tmp_path))
    for msg in ("seeds [3001", "30 modules (not 6)", "runs policy (not svf)", "the scheduler: X"):
        assert msg in bad, msg
    assert "runs svf (not policy)" in "\n".join(v43.final_problems(
        "v42_seed0", cell, sk, v43.FINAL_SEEDS, 30, "policy", [], defs, locks, tmp_path))
    # a v4.2 guard still applies: a learned slot running another seed's lock
    sk["door"] = dict(sk["door"], locked_seed=1)
    assert any("runs seed 1's lock" in p for p in v43.final_problems(
        "allrl_seed0", cell, sk, v43.FINAL_SEEDS, 30, "policy", [], defs, locks, tmp_path))
    # and an unlocked skill refuses every cell: each skill some cell learns, as the tree's
    # definitions have it (the unload among them under outcome A, not under outcome B)
    learned = vc.learned_skills(defs)
    assert {"pick", "insertion", "door", "place"} <= set(learned)
    assert ("unload" in learned) == ("unload" in defs["cells"]["v42"]["learned"])
    for skill in learned:
        fewer = {k: v for k, v in locks.items() if k != skill}
        assert any(f"the {skill} is not locked" in p for p in v43.final_problems(
            "fair", vc.resolve("fair", defs=defs, locks=fewer), {}, v43.FINAL_SEEDS, 30, "svf",
            [], defs, fewer, tmp_path)), skill


def _entry(run: Path, defs: dict) -> dict:
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    sha = [sha16(run / "final_model.zip"), sha16(run / "final_vecnormalize.pkl")]
    vt = defs["cell_lock"]["visit_times"]
    return {"run": str(run.parent / "cell_scheduler_r1_seed") + "{seed}@final", "doc": "test",
            "task": "cell_scheduler", "observation_schema": meta["observation_schema"],
            "seeds": {0: sha, 1: sha, 2: sha}, "timings": {c: vt[c]["sha256"] for c in EVAL_CELLS},
            "training_timings": {}, "baselines": {"file": "x.json", "sha256": "c" * 16},
            "sets": {"final": DIGESTS["final"], "stretch": DIGESTS["stretch"]},
            "judged_unit": "hybrid"}


def test_the_scheduler_check(run, tmp_path):
    defs, _ = _world(tmp_path)
    alias = run.parent / "cell_scheduler_r1_seed0"     # (the lock's run for seed 0: a copy)
    if not alias.exists():
        shutil.copytree(run, alias)
    entry = _entry(run, defs)
    assert v43.scheduler_problems(None, 0, alias)[0].startswith("no scheduler lock")
    assert v43.scheduler_problems(entry, 0, alias, defs=defs) == []
    later = run.parent / "cell_scheduler_r2_seed0"     # a later round run: the lock takes it
    later.mkdir()
    assert any("ran after it" in p for p in v43.scheduler_problems(entry, 0, alias, defs=defs))
    later.rmdir()
    assert any("not the lock's run" in p for p in v43.scheduler_problems(entry, 0, run,
                                                                         defs=defs))
    e = copy.deepcopy(entry)
    e["timings"]["v42_seed0"] = "d" * 16
    assert any("not the cell lock's" in p for p in v43.scheduler_problems(e, 0, alias, defs=defs))
    e = copy.deepcopy(entry)
    e["training_timings"] = {"loo_pick_seed0": "d" * 16}
    assert any("loo_pick_seed0" in p for p in v43.scheduler_problems(e, 0, alias, defs=defs))
    e = copy.deepcopy(entry)
    e["seeds"][0] = ["e" * 16, "e" * 16]
    assert any("final checkpoint" in p for p in v43.scheduler_problems(e, 0, alias, defs=defs))


# --- the runner's dry runs (no shift runs) -------------------------------------------------------
def test_the_final_shifts_are_refused_today():
    """No v4.2 cell lock (and, under outcome A, the unload not locked), no scheduler lock:
    every cell refused. From the cell lock commit on, an svf cell's guard passes on the cell
    lock's visit times and the all-RL cell is refused for its scheduler lock, not its visit
    times; the state before it is checked with the cell lock emptied."""
    lock = vc.visit_times_lock("fair")
    if lock is not None:                                   # (the cell lock commit and after)
        out = runner("--cell", "allrl_seed0", "--seeds", *FINAL, "--final-shift", "--dry-run")
        assert out.returncode == 2 and "REFUSED, the final shifts" in out.stderr, out.stderr
        assert any(p.startswith("no scheduler lock") for p in refusals(out.stderr)), out.stderr
        assert not any("visit times" in p for p in refusals(out.stderr)), out.stderr
        out = runner("--cell", "fair", "--seeds", *FINAL, "--final-shift", "--dry-run")
        if out.returncode == 0:
            assert "(the v4.2 cell fair, BINDING)" in out.stdout
            assert f"svf with {lock['file']} ->" in out.stdout
            assert "dry run: every check passed" in out.stdout
        else:                                              # (only a working tree with changes)
            assert refusals(out.stderr) == ["a final shift runs from a clean, committed tree"], \
                out.stderr
    for cell in ("allrl_seed0", "fair"):
        out = runner("--cell", cell, "--seeds", *FINAL, "--final-shift", "--dry-run",
                     cell_lock=False)
        assert out.returncode == 2 and "REFUSED, the final shifts" in out.stderr, out.stderr
        assert f"{v43.parse(cell)[1]}: no visit times in the cell lock" in out.stderr
    out = runner("--cell", "v42_seed1", "--seeds", *FINAL, "--final-shift", "--candidates",
                 "--dry-run")
    assert "--candidates is never used on a final shift" in out.stderr


@pytest.mark.skipif(not _lock_checkpoints_here(), reason="the locked runs are not here")
def test_the_development_shifts_dry_run(run):
    out = runner("--cell", "allrl_seed0", "--seeds", "100", "--candidates", "--dry-run")
    assert out.returncode == 2 and "needs the scheduler lock" in out.stderr
    out = runner("--cell", "allrl_seed0", "--seeds", "2001", "--candidates", "--scheduler-run",
                 str(run), "--visit-times", PH, "--dry-run")
    assert out.returncode == 2 and "v4.2's final shift" in out.stderr
    out = runner("--cell", "v42_seed0", "--seeds", "100", "--candidates", "--scheduler-run",
                 str(run), "--dry-run")
    assert out.returncode == 2 and "runs svf: no --scheduler-run" in out.stderr
    out = runner("--cell", "allrl_seed0", "--seeds", "100", "101", "--candidates",
                 "--scheduler-run", str(run), "--visit-times", PH, "--dry-run")
    assert out.returncode == 0, out.stderr[-2000:]
    assert "NON-BINDING" in out.stdout and "NOT the lock" in out.stdout
    assert "policy with" in out.stdout and "dry run: every check passed" in out.stdout


def test_the_launcher_refuses_today(tmp_path):
    env = {**os.environ, "V43_CELL_LOGDIR": str(tmp_path)}
    for phase in ("final", "dev"):
        out = subprocess.run(["bash", "scripts/final_cell_v43.sh", "--phase", phase,
                              "--dry-run"], cwd=ROOT, capture_output=True, text=True, env=env,
                             timeout=900)
        assert out.returncode == 3, out.stdout[-2000:]
        assert "REFUSED: nothing run" in out.stdout
    assert "no development result" in out.stdout or "no development result" in "".join(
        p.read_text() for p in tmp_path.glob("launcher_*"))
    out = subprocess.run(["bash", "scripts/final_cell_v43.sh", "--phase", "x"], cwd=ROOT,
                         capture_output=True, text=True, env=env)
    assert out.returncode == 2
    assert not (ROOT / "results" / "v4" / "v43_cell").exists()
