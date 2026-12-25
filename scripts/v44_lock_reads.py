"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 3 and 4 are the rules):
from "the round's seeds are trained" to the lock reading, for place v2 or unload v2, in one
command. It runs the dev reads each lock rule needs, one process at a time (each niced,
OMP_NUM_THREADS=1, PYTHONPATH this checkout's src, each after a slot under section 9's cap:
polypanda.training.v44_jobs), then the lock gate reader, and PRINTS the ledger command; it never
records the lock (the user's step) and never writes a GO.

**place_v2 --round R** (section 3's lock rule, v44_gates `place-lock`):
- `place_dev_v2` (312): place v2 seed s (cell_place_v2_r<R>_seed<s>@final, C2), the script, and
  the v4.2 place's same seed (runs/cell_place_r2_seed<s>@final, the comparator, --v42-clamp x);
- `place_offcentre_dev_v1` (312): place v2 seed s and the script (the v4.2 place is not run there);
- then `v44_gates place-lock` on them.
**unload_v2 --round R** (section 4's lock rule, v44_gates `unload-lock`; after place v2's lock):
- `unload_dev_v2` (200) through the chain evaluator's first two stages (the unload, then the
  presentation; scripts/evaluate_unload_v44.py): unload v2 seed s and the script;
- per seed s, through place v2's LOCKED same seed (the run the ledger's place v2 lock recorded):
  `check --n 40` against place v2's committed `place_dev_v2` rows (--place-reads: the place lock
  reads' directory, its rows committed), then the corrected C2 replay of the seed's successful
  dev rows, each presented first, for place v2 and for the script (probes/place_v2_replay.py);
- then `v44_gates unload-lock` (place_locked from the ledger).

Refused (nothing run): the ledger does not have the round's pilot GO, open and unread (v44_ledger
may_start ... seeds), or (unload v2) place v2 is not locked; a seed's final checkpoint is missing;
a set file is missing; (place v2) a v4.2 comparator whose final checkpoint is not, byte for byte,
configs/cell_locks.yaml's for its seed (tools6, the open questions' A8); (unload v2) place v2's
rows not committed in git (section 4 (b): "check
--n 40 must reproduce the committed rows"); an output already there (written once; --resume
keeps the finished steps, section 0: a crashed evaluation job only is rerun). The evaluators
refuse the real sets themselves unless the approved text is at HEAD.

  python scripts/v44_lock_reads.py place_v2 --round 1 [--out-dir D] [--dry-run] [--resume]
  python scripts/v44_lock_reads.py unload_v2 --round 1 --place-reads <place lock reads dir> \\
      [--out-dir D] [--dry-run] [--resume]
Run from the checkout holding runs/ and eval_sets/ (MUJOCO_GL=egl: the presentation's rendered
judge). Default output: results/v4/v44/lock_reads/<skill>_r<R>/ (commit it before the lock).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import v44_gates as vg  # noqa: E402
from polypanda.evaluation import v44_ledger as vl  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

SEEDS = (0, 1, 2)
SETS = {"place_dev": "eval_sets/place_dev_v2.json",
        "place_off": "eval_sets/place_offcentre_dev_v1.json",
        "unload_dev": "eval_sets/unload_dev_v2.json"}
V42_RUN = "runs/cell_place_r2_seed{s}@final"        # configs/cell_locks.yaml's place
CHECK_N = vg.CHECK_N
MAX_JOBS = 2                                        # section 9


def out_dir_default(skill: str, rnd: int) -> Path:
    return ROOT / "results" / "v4" / "v44" / "lock_reads" / f"{skill}_r{rnd}"


def run_spec(name: str) -> str:
    return f"run:runs/{name}@final"


def plan(skill: str, rnd: int, out: Path, st: dict | None = None,
         place_reads: Path | None = None) -> list[dict]:
    """The steps in order: {name, args (after the interpreter), out}."""
    steps = []

    def step(name, args):
        steps.append({"name": name, "args": [*args, "--out", str(out / f"{name}.json")],
                      "out": out / f"{name}.json"})
    if skill == "place_v2":
        ev = "scripts/evaluate_place_v44.py"
        step("dev_script", [ev, SETS["place_dev"], "--actor", "script"])
        step("off_script", [ev, SETS["place_off"], "--actor", "script"])
        for s in SEEDS:
            v2 = run_spec(vl.seed_run("place_v2", rnd, s))
            step(f"dev_seed{s}", [ev, SETS["place_dev"], "--actor", v2])
            step(f"dev_v42_seed{s}", [ev, SETS["place_dev"], "--actor",
                                      "run:" + V42_RUN.format(s=s), "--v42-clamp", "x"])
            step(f"off_seed{s}", [ev, SETS["place_off"], "--actor", v2])
        return steps
    ev = "scripts/evaluate_unload_v44.py"
    rp = "probes/place_v2_replay.py"
    step("dev_script", [ev, SETS["unload_dev"], "--actor", "script"])
    for s in SEEDS:
        step(f"dev_seed{s}", [ev, SETS["unload_dev"], "--actor",
                              run_spec(vl.seed_run("unload_v2", rnd, s))])
    for s in SEEDS:
        place = run_spec(locked_place_run(st, s))
        pr = Path(place_reads)
        step(f"check_seed{s}", [rp, "check", "--seed", str(s), "--n", str(CHECK_N), "--set",
                                SETS["place_dev"], "--place-run", place,
                                "--policy-rows", str(pr / f"dev_seed{s}.json"),
                                "--script-rows", str(pr / "dev_script.json")])
        for who in ("policy", "script"):
            step(f"replay_{who}_seed{s}", [rp, "run", "--actor", who, "--seed", str(s), "--set",
                                           SETS["place_dev"], "--place-run", place, "--unload",
                                           str(out / f"dev_seed{s}.json")])
    return steps


def locked_place_run(st: dict | None, s: int) -> str:
    """Place v2 seed s's locked run (the ledger's lock record); its round-1 name before one."""
    cp = (((st or {}).get("place_v2") or {}).get("checkpoints") or {}).get(str(s))
    return cp["run"] if cp else vl.seed_run("place_v2", 1, s)


def gate_spec(skill: str, out: Path, place_reads: Path | None = None) -> dict:
    """The spec v44_gates reads (paths), per seed. Absolute: v44_gates takes a relative path from
    the spec's own folder, not from the working directory --out-dir and --place-reads are in."""
    out = Path(out).absolute()
    o = {k: str(out / f"{k}.json") for k in ("dev_script", "off_script")}
    if skill == "place_v2":
        return {"seeds": {str(s): {"dev": str(out / f"dev_seed{s}.json"),
                                   "dev_script": o["dev_script"],
                                   "dev_v42": str(out / f"dev_v42_seed{s}.json"),
                                   "off": str(out / f"off_seed{s}.json"),
                                   "off_script": o["off_script"]} for s in SEEDS}}
    pr = Path(place_reads).absolute()
    return {"place_locked": True,
            "seeds": {str(s): {"dev": str(out / f"dev_seed{s}.json"),
                               "dev_script": o["dev_script"],
                               "check": str(out / f"check_seed{s}.json"),
                               "replay_policy": str(out / f"replay_policy_seed{s}.json"),
                               "replay_script": str(out / f"replay_script_seed{s}.json"),
                               "place_dev": str(pr / f"dev_seed{s}.json"),
                               "place_dev_script": str(pr / "dev_script.json")}
                      for s in SEEDS}}


def tracked(root: Path, path: Path) -> bool:
    r = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", str(path)],
                       capture_output=True)
    return r.returncode == 0


def preflight(a, root: Path = ROOT) -> tuple[dict | None, list[str]]:
    """The ledger's state and every refusal before anything runs (empty: run)."""
    bad: list[str] = []
    try:
        st = vl.replay(vl.read_ledger(Path(a.ledger)))
    except ValueError as e:
        return None, [f"the ledger breaks the rules: {e}"]
    why = vl.may_start(st, a.skill, a.round, "seeds")
    if why:
        bad.append(f"the ledger: {why}")
    if a.skill == "unload_v2":
        if st["place_v2"]["status"] != "locked":
            bad.append("the ledger: place v2 is not locked (section 4: unload v2 cannot lock "
                       "before it; its replay runs through place v2's locked seeds)")
        if not a.place_reads:
            bad.append("--place-reads: the place lock reads' directory (place v2's committed "
                       "place_dev_v2 rows)")
        else:
            for f in ("dev_script.json", *(f"dev_seed{s}.json" for s in SEEDS)):
                p = Path(a.place_reads) / f
                if not p.exists():
                    bad.append(f"no {p}")
                elif not tracked(root, p):
                    bad.append(f"{p} is not committed (section 4 (b): the committed rows)")
    runs = Path(a.runs_dir)
    for s in SEEDS:
        name = vl.seed_run(a.skill, a.round, s)
        if not (runs / name / "final_model.zip").exists():
            bad.append(f"no {runs / name / 'final_model.zip'} (the seed has not finished)")
    if a.skill == "place_v2":
        # A8 (tools6): the comparator's bytes are the v4.2 lock's, before any dev read
        from polypanda.evaluation import v44_place as vp
        for s in SEEDS:
            spec = "run:" + V42_RUN.format(s=s)
            run = runs / Path(spec.removeprefix("run:").partition("@")[0]).name
            bad += [f"the v4.2 comparator seed {s}: {b}"
                    for b in vp.v42_lock_problems(spec, seed=s, run_dir=run)]
    if a.skill == "unload_v2" and st["place_v2"]["status"] == "locked":
        for s in SEEDS:
            run = runs / locked_place_run(st, s)
            bad += [f"place v2's locked seed {s}: {b}"
                    for b in vl.verify_locked(st, "place_v2", s, run)]
    for k in (("place_dev", "place_off") if a.skill == "place_v2"
              else ("unload_dev", "place_dev")):
        if not (root / SETS[k]).exists():
            bad.append(f"no {SETS[k]} (drawn and committed)")
    out = Path(a.out_dir)
    have = sorted(p.name for p in out.glob("*.json")) if out.exists() else []
    if have and not a.resume:
        bad.append(f"{out} already holds {have[:4]}: outputs are written once (--resume keeps the "
                   "finished steps)")
    if (out / "reading.json").exists():
        bad.append(f"{out / 'reading.json'} exists: the reading is written once")
    return st, bad


def child_env(root: Path = ROOT) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"]
                                             if env.get("PYTHONPATH") else "")
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    env.setdefault("MUJOCO_GL", "egl")
    return env


def subprocess_runner(cmd: list[str], log: Path, env: dict) -> int:
    """One step as one job: planned under the user's rule beside a v4.2 stage and counted and
    started under the machine's slot lock, shared with v4.3's and every v4.4 launcher
    (v44_v42rule.run, v44-code5: with no v4.2 stage it waits for a slot; the waiting lines on
    stderr; §9's 3.5 GB plus 3 GB free). A v4.2 stage with no room beside it: nothing starts and
    nothing waits; this runner stops (exit 76) and is run again with --resume later."""
    with open(log, "w") as f:
        rc = vr.run(cmd, label=Path(log).stem, stdout=f, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, env=env, cwd=str(ROOT))
    if rc == vr.V42_STOP:
        print(f"STOPPED: {Path(log).stem} NOT STARTED: a v4.2 stage runs and there is no room "
              f"beside it ({vr.RULE}); the finished steps are kept: run again with --resume "
              "later", flush=True)
        raise SystemExit(vr.V42_STOP)
    return rc


def count_jobs(python: str = sys.executable) -> int | None:
    r = subprocess.run([python, "-m", "polypanda.training.v44_jobs", "count"],
                       capture_output=True, text=True, env=child_env(), cwd=str(ROOT))
    first = (r.stdout.strip().splitlines() or [""])[0]
    return int(first) if first.isdigit() else None


def wait_slot(count=count_jobs, sleep=time.sleep, log=print, v42=None) -> None:
    """Fewer than MAX_JOBS jobs on the machine (section 9's cap, shared with v4.3): a first wait
    (the runner plans and takes the slot itself). `v42()`: why nothing may start or wait now (a
    v4.2 stage runs and there is no room beside it: the user's rule, v44_v42rule.stop_reason),
    else None; then this runner stops (exit 76) instead of waiting (v44-code5)."""
    while True:
        why = v42() if v42 is not None else None
        if why:
            print(f"STOPPED: nothing started: {why}; the finished steps are kept: run again with "
                  "--resume later", flush=True)
            raise SystemExit(vr.V42_STOP)
        n = count()
        if n is not None and n < MAX_JOBS:
            return
        log(f"waiting for a slot: {n} jobs")
        sleep(120)


def run_all(a, st: dict, runner=subprocess_runner, count=count_jobs, python=sys.executable,
            root: Path = ROOT, sleep=time.sleep, v42=None) -> dict:
    """The steps, then the lock reader. `v42`: wait_slot's (default: the machine's v4.2 rule when
    `count` is the machine's, none for a stand-in count)."""
    if v42 is None and count is count_jobs:
        v42 = vr.stop_reason
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = child_env(root)
    status = {}
    for stp in plan(a.skill, a.round, out, st, a.place_reads and Path(a.place_reads)):
        if stp["out"].exists():
            status[stp["name"]] = "kept (finished before)"
            continue
        wait_slot(count, sleep, v42=v42)
        cmd = ["nice", "-n", str(a.nice), python, *stp["args"]]
        print("run:", " ".join(cmd), flush=True)
        rc = runner(cmd, out / f"{stp['name']}.log", env)
        status[stp["name"]] = f"exit {rc}" + ("" if stp["out"].exists() else " (no output)")
        print(f"{stp['name']}: {status[stp['name']]}", flush=True)
    spec = gate_spec(a.skill, out, a.place_reads and Path(a.place_reads))
    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    gate = "place-lock" if a.skill == "place_v2" else "unload-lock"
    rc = vg.main([gate, "--in", str(spec_path), "--out", str(out / "reading.json")])
    reading = json.loads((out / "reading.json").read_text()) if rc == 0 else None
    return {"steps": status, "reading": reading}


def record_command(a) -> str:
    return (f"python -m polypanda.evaluation.v44_ledger record --kind lock --skill {a.skill} "
            f"--round {a.round} --reading {Path(a.out_dir) / 'reading.json'} --runs "
            f"{a.runs_dir}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("skill", choices=vl.SKILLS)
    ap.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--place-reads", help="unload v2: the place lock reads' directory")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.out_dir = a.out_dir or str(out_dir_default(a.skill, a.round))
    st, bad = preflight(a)
    why = vr.stop_reason()                 # the user's rule beside a v4.2 stage (v44-code5)
    if why:
        bad.append(f"nothing starts now and nothing waits: {why}")
    if st is not None:
        for stp in plan(a.skill, a.round, Path(a.out_dir), st,
                        Path(a.place_reads) if a.place_reads else Path("<place reads>")):
            print("step:", stp["name"], "nice -n", a.nice, sys.executable, *stp["args"])
        print(f"then: v44_gates {'place-lock' if a.skill == 'place_v2' else 'unload-lock'} -> "
              f"{Path(a.out_dir) / 'reading.json'}")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if a.dry_run:
        print("DRY RUN: every check passed; nothing run")
        return 0
    res = run_all(a, st)
    r = res["reading"] or {}
    print(json.dumps({"steps": res["steps"], "verdict": r.get("verdict"),
                      "problems": r.get("problems")}, indent=1))
    if r.get("verdict") in ("LOCK", "NO_LOCK"):
        print(f"commit {a.out_dir} (the rows; section 3: the lock commit names each checkpoint), "
              f"then, the user's step:\n  {record_command(a)}")
    elif r.get("verdict") == "INCOMPLETE":
        # section 0 (0002); section 4 (b): a `check --n 40` mismatch goes to the user
        print("INCOMPLETE (section 0): no verdict, nothing to record, not a round; the problems "
              "above go to the user, the inputs are fixed or rerun and the lock read again")
    return 0 if res["reading"] is not None else 2


if __name__ == "__main__":
    sys.exit(main())
