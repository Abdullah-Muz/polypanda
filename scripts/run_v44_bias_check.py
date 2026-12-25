"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 2 is the rule): the bias
check (runbook step 1, G1), one check in one command: the probe on the ledger's next 20 seeds,
the spec of every check so far, the gate's reading, and the line that records it.

1. Before any physics (polypanda.evaluation.v44_bias): the approved pre-registration at HEAD; the
   user's GO line "bias <40-hex commit>" (HEAD or an ancestor) in ~/scratch/logs/v44/GO_V44 (read,
   never written); the ledger accepting a bias reading now; the check's number k = the bias
   readings the ledger holds (k 0-9: the first check and at most 9 rechecks), its reset seeds
   780000 + 20k to 780000 + 20k + 19 (section 2: "the first check on reset seeds 780000-780019,
   each recheck on the next unused 20"); checks 0 to k-1 in --out-dir, each the file the last
   recorded reading read (sha256); fewer than two jobs on the machine (section 9).
2. The probe, as one job under the machine's slot lock (polypanda.training.v44_jobs.run, shared
   with v4.3), niced, OMP_NUM_THREADS=1: probes/replay_bias_check.py --seed 780000+20k --n 20
   --pad-correction-mm <check k's: v44_gates.bias_pad_correction(k), -0.8 for check 0 and
   "weld" after it> --out <out-dir>/check<k>.json. Section 2's six cells, both envs, the
   same 20 episodes in each, the tolerances 0.3 / 0.75 mm and configs/cell_place_r2.yaml are the
   probe's defaults; on these seeds it refuses any other (and re-checks the GO and the ledger).
3. The output checked as check k of section 2 (v44_bias.output_problems: its parameters, its
   seeds, not a rehearsal, the same episode i in every cell and env). A check that is not is not
   read: it goes to the user.
4. The spec {"checks": [check0, ..., check<k>]} (every check so far, in order, as v44_gates
   reads them) and `v44_gates bias` -> <readings>/bias_<k>.json (a reader: no physics, not a job).
5. The command that records the reading is printed (the user's step), and what the verdict leads
   to: PASS, then G2 (the draw); FAIL_FIX_AND_RECHECK, the correction fixed in the code (tooling,
   not a round; the gate takes each check's own, v44_gates.bias_pad_correction) and this
   command again for check k+1; TO_THE_USER,
   stop: the spread goes to the user before anything is drawn.

No ledger line and no GO file is written. Outputs are written once: a probe whose output exists
is never rerun (--resume reads it, when its reading did not finish); a probe that stopped before
writing its output (its log, no output) is rerun alone only with --resume (section 0: "a crashed
evaluation job only is rerun alone"; with no output there is no result to rerun for).

  python scripts/run_v44_bias_check.py [--out-dir ~/scratch/logs/v44/bias] \\
      [--readings ~/scratch/logs/v44/readings] [--nice 19] [--dry-run] [--resume]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import v44_bias as vb  # noqa: E402
from polypanda.evaluation import v44_gates as vg  # noqa: E402
from polypanda.evaluation import v44_ledger as vl  # noqa: E402
from polypanda.training import v44_jobs as vj  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

OUT_DIR = vl.LOGS / "v44" / "bias"
READINGS = vl.LOGS / "v44" / "readings"
PROBE = "probes/replay_bias_check.py"
MAX_JOBS = vj.CAP                                 # section 9: at most two jobs at once


def paths(a, k: int) -> dict[str, Path]:
    out = Path(a.out_dir).expanduser()
    return {"check": vb.check_path(out, k), "log": out / f"check{k}.log",
            "spec": out / f"spec{k}.json",
            "reading": Path(a.readings).expanduser() / f"bias_{k}.json"}


def probe_cmd(a, k: int, python: str = sys.executable) -> list[str]:
    """Check k's probe: section 2's parameters (the probe's defaults, spelled out)."""
    return ["nice", "-n", str(a.nice), python, PROBE, "--seed", str(vb.seed0_of(k)),
            "--n", str(vb.N), "--pad-correction-mm", str(vg.bias_pad_correction(k)),
            "--env-config", vb.ENV_CONFIG, "--go", str(a.go), "--ledger", str(a.ledger),
            "--out", str(paths(a, k)["check"])]


def child_env(root: Path = ROOT) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"]
                                             if env.get("PYTHONPATH") else "")
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    env.setdefault("MUJOCO_GL", "egl")
    return env


def jobs_now(root: Path = ROOT) -> int | None:
    """The jobs on the machine (polypanda.training.v44_jobs count), None if it cannot count."""
    p = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count"],
                       capture_output=True, text=True, env=child_env(root), cwd=str(root))
    first = (p.stdout.strip().splitlines() or [""])[0]
    return int(first) if first.isdigit() else None


def preflight(a, text: str | None = None, root: Path = ROOT, jobs: int | None = -1
              ) -> tuple[int | None, list[str]]:
    """(k, every refusal before any physics; empty: run). `text`: the pre-registration at HEAD
    (default: read from git); `jobs`: the jobs running (-1: count them)."""
    events, bad = vb.read_events(Path(a.ledger))
    if bad:
        return None, bad
    try:
        st = vl.replay(events)
    except ValueError as e:
        return None, [f"the ledger breaks the rules: {e}"]
    k = st["bias_checks"]
    why = vl.refusal(st, {"kind": "bias", "verdict": "FAIL_FIX_AND_RECHECK"})
    if why:
        return k, [f"the ledger: {why}"]
    if k >= vb.CHECKS:
        return k, [f"the ledger holds {k} bias readings: section 2 allows {vb.CHECKS} checks"]
    if text is None:
        from polypanda.evaluation.v44_place import prereg_at_head
        text = prereg_at_head(root)
    bad += vb.real_problems(seed=vb.seed0_of(k), n=vb.N,
                            pad_correction_mm=vg.bias_pad_correction(k), envs=vb.ENVS,
                            cells=vg.BIAS_CELLS, median_tol_mm=vg.BIAS_MEDIAN_TOL_MM,
                            spread_tol_mm=vg.BIAS_SPREAD_TOL_MM, env_config=vb.ENV_CONFIG,
                            text=text, go=Path(a.go), ledger=Path(a.ledger), root=root)
    bad += vb.history_problems(Path(a.out_dir).expanduser(), k, events)
    P = paths(a, k)
    if P["reading"].exists():
        bad.append(f"{P['reading']} exists: a reading is written once (record it: "
                   f"{record_cmd(a, k)})")
    probe_needed = not P["check"].exists()
    if not probe_needed and not a.resume:
        bad.append(f"{P['check']} exists: a probe is never rerun (--resume reads it, if its "
                   "reading did not finish)")
    if probe_needed and P["log"].exists() and not a.resume:
        bad.append(f"{P['log']} exists with no output: if that probe crashed, --resume reruns "
                   "it alone (section 0)")
    if not (root / vb.ENV_CONFIG).exists():
        bad.append(f"no {vb.ENV_CONFIG} in {root} (the bias check's place env)")
    if probe_needed:
        n = jobs_now(root) if jobs == -1 else jobs
        if n is None:
            bad.append("the jobs on the machine cannot be counted "
                       "(polypanda.training.v44_jobs)")
        elif n >= MAX_JOBS:
            bad.append(f"{n} jobs running: at most {MAX_JOBS} at once with this one (section 9)")
        if jobs == -1:                         # the machine's: the user's rule beside a v4.2 stage
            why = vr.stop_reason()
            if why:
                bad.append(f"nothing starts now and nothing waits: {why}")
    return k, bad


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


def record_cmd(a, k: int) -> str:
    return (f"python -m polypanda.evaluation.v44_ledger record --kind bias --reading "
            f"{paths(a, k)['reading']} --ledger {a.ledger}")


def run_all(a, k: int, runner=subprocess_runner, python: str = sys.executable,
            root: Path = ROOT) -> dict:
    """Steps 2-4 (after `preflight`). `runner(cmd, log, env) -> exit code` runs the probe."""
    P = paths(a, k)
    P["check"].parent.mkdir(parents=True, exist_ok=True)
    status = "kept (finished before)"
    if not P["check"].exists():
        cmd = probe_cmd(a, k, python)
        print("run:", " ".join(cmd), flush=True)
        rc = runner(cmd, P["log"], child_env(root))
        status = f"exit {rc}" + ("" if P["check"].exists() else " (no output)")
        print(f"check {k}: {status}", flush=True)
    if not P["check"].exists():
        return {"k": k, "probe": status, "reading": None,
                "problems": [f"the probe wrote no {P['check']} (its log: {P['log']}); a crashed "
                             "probe is rerun alone with --resume (section 0)"]}
    bad = vb.output_problems(json.loads(P["check"].read_text()), k)
    if bad:
        return {"k": k, "probe": status, "reading": None,
                "problems": [f"{P['check']} is not check {k} of section 2 (not read; to the "
                             "user): " + "; ".join(bad)]}
    out = Path(a.out_dir).expanduser()
    spec = {"checks": [str(vb.check_path(out, j).resolve()) for j in range(k + 1)]}
    P["spec"].write_text(json.dumps(spec, indent=1))
    rc = vg.main(["bias", "--in", str(P["spec"]), "--out", str(P["reading"])])
    reading = json.loads(P["reading"].read_text()) if rc == 0 and P["reading"].exists() else None
    return {"k": k, "probe": status, "reading": reading,
            "problems": [] if reading is not None else ["the gate wrote no reading"]}


NEXT = {
    "PASS": "the bias check passed (section 2): then G2, the draw (GO_V44 'draw <commit>')",
    "FAIL_FIX_AND_RECHECK": "fix the correction in the code (tooling, not a round; section 2), "
                            "commit it, then run this command again for the next check",
    "TO_THE_USER": "stop: the spread goes to the user before anything is drawn (section 2)",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="the checks and their specs")
    ap.add_argument("--readings", default=str(READINGS), help="where the reading is written")
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--go", default=str(vb.GO_FILE), help="the GO file (line 'bias <commit>')")
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--resume", action="store_true",
                    help="read a finished probe's output, or rerun a crashed one alone")
    ap.add_argument("--dry-run", action="store_true", help="the checks and the commands only")
    a = ap.parse_args(argv)
    k, bad = preflight(a)
    if k is not None and k < vb.CHECKS:
        P = paths(a, k)
        print(f"check {k} of at most {vb.CHECKS}: reset seeds {vb.seed0_of(k)}-"
              f"{vb.seed0_of(k) + vb.N - 1}")
        print("step: probe", " ".join(probe_cmd(a, k)))
        print(f"then: the spec {P['spec']} (checks 0-{k}) and v44_gates bias -> {P['reading']}")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if a.dry_run:
        print("DRY RUN: every check passed; nothing run")
        return 0
    res = run_all(a, k)
    r = res["reading"] or {}
    print(json.dumps({"check": k, "probe": res["probe"], "verdict": r.get("verdict"),
                      "next_seed": r.get("next_seed"), "rechecks_left": r.get("rechecks_left"),
                      "problems": res["problems"] or r.get("problems")}, indent=1))
    if r.get("verdict") in NEXT:
        print("to record it (the user's step):", record_cmd(a, k))
        print("then:", NEXT[r["verdict"]])
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
