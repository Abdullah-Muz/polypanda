"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 3 is the rule): place v2's
pilot probes and gate reading, in one command, at the pilot's final checkpoint. Mirrors
scripts/run_unload_v2_pilot_probes.py (docs/v4_4_code_notes_tools5.md).

In order, one process at a time (each niced, OMP_NUM_THREADS=1, PYTHONPATH this checkout's src,
each counted and started under the machine's slot lock, shared with v4.3: it waits for a slot,
polypanda.training.v44_jobs.run, 2026-12-19):
1. the low-z probe (item 2): probes/place_v2_low_z.py <run> [--round R] (100 episodes moved to
   z -4 mm, x 0, model I under C2, deterministic; round 1's reset seeds 782000-782099, a later
   round's its own, v44_seeds.place_pilot_seeds);
2. the flipped-bin probe (item 1): probes/pr1_probe_ckpt.py <run> final --n 24 --seed0 S
   --where fail_bin --flipped yes (deterministic; round 1's S 782150, a later round's its own);
3. `v44_gates wrap` of the flipped-bin rows with the parameters they ran with (no physics);
4. the consistency checks: the checkpoint (model, normalization, env config) unchanged across the
   probes; the run's env the round's committed env (configs/cell_place_v2.yaml, or a later
   round's configs/cell_place_v2_r<R>.yaml);
5. the gate: v44_gates pilot on the run's eval/cells.jsonl (item 1's validations), the flipped
   bin and the low-z probe (a later round: with its committed round sheet's pilot block as the
   gate), written to <out-dir>/reading.json. A changed checkpoint makes any verdict INCOMPLETE.
Reported, not gating (the corner, the locked place under Zo, the stochastic and other-bin probes,
the 100 fresh) are not run here.

The reading is not recorded in the ledger and no GO is written: the command to record it is
printed (the user's step).

Real seeds are spent only for that round's pilot run (`cell_place_v2_r<R>_pilot_seed0`), with the
approved pre-registration at HEAD, the user's GO line "pilot <40-hex commit>" (HEAD or an ancestor)
in the round's GO file (round 1: ~/scratch/logs/v44_place_v2_r1/GO_PLACE_V2_R1, the launcher's;
later: ~/scratch/logs/v44/GO_PLACE_V2_R<R>, v44_ledger.go_point), the ledger letting the round's
pilot reading be recorded (v44_ledger may), and fewer than two jobs on the machine (section 9's
cap, polypanda.training.v44_jobs). Outputs are written once; `--resume` keeps the outputs of steps
that finished (section 0: a crashed evaluation job only is rerun alone) and runs the rest.

  python scripts/run_place_v2_pilot_probes.py --run runs/cell_place_v2_r1_pilot_seed0 \\
      --out-dir ~/scratch/logs/v44_place_v2_r1/pilot_probes [--round 1|2|3] [--nice 10] \\
      [--dry-run] [--resume]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import v44_gates as vg  # noqa: E402
from polypanda.evaluation import v44_ledger as vl  # noqa: E402
from polypanda.evaluation import v44_seeds as vss  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

CHECKPOINT = ("final_model.zip", "final_vecnormalize.pkl", "env_config.yaml")
CELLS = "eval/cells.jsonl"
STEPS = ("low_z", "flipped_rows")
OUTPUTS = (*STEPS, "flipped", "spec", "reading")
MAX_JOBS = 2


def round_names(rnd: int) -> dict:
    """Place v2 round `rnd`'s pilot run, GO file, committed env and (a later round) round sheet."""
    rnd = int(rnd)
    if rnd == 1:
        return {"run": "cell_place_v2_r1_pilot_seed0",
                "go": vl.LOGS / "v44_place_v2_r1" / "GO_PLACE_V2_R1",
                "env": "configs/cell_place_v2.yaml", "sheet": None}
    return {"run": f"cell_place_v2_r{rnd}_pilot_seed0",
            "go": vl.LOGS / "v44" / f"GO_PLACE_V2_R{rnd}",
            "env": f"configs/cell_place_v2_r{rnd}.yaml",
            "sheet": f"configs/cell_place_v2_r{rnd}_sheet.yaml"}


def round_seeds(rnd: int) -> dict:
    """{probe: (seed0, n)} of the gating probes, from v44_seeds' named layout."""
    s = vss.place_pilot_seeds(rnd)
    return {k: (s[k][0], s[k][1] - s[k][0] + 1) for k in ("low_z", "flipped")}


def load_gate(root: Path, rnd: int) -> dict | None:
    """A later round's gate: its committed round sheet's pilot block (place_v2_later)."""
    if int(rnd) == 1:
        return None
    from polypanda.training import place_v2_later as pl
    d = pl.load_sheet(root / round_names(rnd)["sheet"], int(rnd))
    return pl.pilot_gate(d)


def plan(run: Path, rnd: int) -> list[dict]:
    """The two probes: name, the command (after the interpreter), its output name."""
    seeds = round_seeds(rnd)
    fs, fn = seeds["flipped"]
    return [{"name": "low_z",
             "args": ["probes/place_v2_low_z.py", str(run),
                      *(["--round", str(rnd)] if int(rnd) > 1 else [])]},
            {"name": "flipped_rows",
             "args": ["probes/pr1_probe_ckpt.py", str(run), "final", "--n", str(fn),
                      "--seed0", str(fs), "--where", "fail_bin", "--flipped", "yes"]}]


def wrap_meta(run: Path, rnd: int) -> list[str]:
    """The flipped-bin rows' parameters as the gate checks them (v44_gates read_pilot)."""
    fs, fn = round_seeds(rnd)["flipped"]
    return [f"seed0={fs}", f"n={fn}", "which=final", "deterministic=true", "where=fail_bin",
            "flipped=true", f"run={run}@final"]


def seed_problems(rnd: int) -> list[str]:
    """The gating probes' seeds: round 1's are section 3's and v44_gates' (LOW_Z, FLIPPED); every
    round's lie in that round's named v44_seeds range, one an episode."""
    bad = []
    seeds = round_seeds(rnd)
    if int(rnd) == 1:
        for k, spec in (("low_z", vg.LOW_Z), ("flipped", vg.FLIPPED)):
            if seeds[k] != (spec["seed0"], spec["n"]):
                bad.append(f"{k}: seeds {seeds[k]}, not section 3's {spec['seed0']} x {spec['n']}")
        own = {"low_z": vss.PLACE_PILOT, "flipped": vss.PLACE_PILOT_PROBES}
    else:
        rng = vss.PLACE_PILOT_RANGES[int(rnd)]
        own = {"low_z": rng, "flipped": rng}
    for k, (s0, n) in seeds.items():
        try:
            vss.check_seeds(range(s0, s0 + n), own=own[k])
        except ValueError as e:
            bad.append(f"{k}: {e}")
    return bad


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def checkpoint_sha(run: Path) -> dict:
    return {f: (sha16(run / f) if (run / f).exists() else None) for f in CHECKPOINT}


def env_problems(run: Path, root: Path, env: str) -> list[str]:
    """The run trained on its round's committed env (its env_config.yaml loads equal to it)."""
    import yaml

    from polypanda.config import from_dict
    from polypanda.environments.cell_place import CellPlaceConfig
    if not (root / env).exists():
        return [f"no {env} in {root} (the round's env, committed before its pilot)"]
    try:
        got = from_dict(CellPlaceConfig, yaml.safe_load((run / "env_config.yaml").read_text()))
        want = CellPlaceConfig.from_yaml(root / env)
    except (OSError, ValueError, TypeError) as e:
        return [f"the run's env or {env} does not load: {e}"]
    return [] if got == want else [f"{run}/env_config.yaml is not {env} (the pilot trained on "
                                   "another env)"]


def jobs_now(root: Path) -> int | None:
    """The jobs on the machine (polypanda.training.v44_jobs), None if it cannot count."""
    p = subprocess.run([sys.executable, "-m", "polypanda.training.v44_jobs", "count"],
                       capture_output=True, text=True, env=child_env(root), cwd=str(root))
    first = (p.stdout.strip().splitlines() or [""])[0]
    return int(first) if first.isdigit() else None


def preflight(a, text: str | None = None, root: Path = ROOT, jobs: int | None = -1
              ) -> list[str]:
    """Every refusal before any physics (empty: run). `text`: the pre-registration at HEAD
    (default: read from git). `jobs`: the jobs running (-1: count them)."""
    run, rnd = Path(a.run), int(a.round)
    names = round_names(rnd)
    bad = []
    if run.name != names["run"]:
        bad.append(f"--run {run}: section 3's probes spend round {rnd}'s named seeds for "
                   f"{names['run']} only")
    gate = None
    if rnd > 1:
        try:
            gate = load_gate(root, rnd)
        except (OSError, ValueError) as e:
            bad.append(f"round {rnd}: its committed round sheet does not load ({e})")
        else:
            bad += [f"the gate: {x}" for x in vg.place_pilot_gate_problems(gate)]
    for f in (*CHECKPOINT, CELLS):
        if not (run / f).exists():
            bad.append(f"no {run / f}")
    out = Path(a.out_dir)
    have = [s for s in OUTPUTS if (out / f"{s}.json").exists()]
    if have and not a.resume:
        bad.append(f"{out} already holds {have}: outputs are written once (--resume keeps the "
                   "finished steps and runs the rest)")
    if (out / "reading.json").exists():
        bad.append(f"{out / 'reading.json'} exists: the reading is written once")
    bad += seed_problems(rnd)
    if text is None:
        from polypanda.evaluation.v44_place import prereg_at_head
        text = prereg_at_head(root)
    bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    bad += vs.go_problems(Path(a.go), "pilot", root)
    try:
        st = vl.replay(vl.read_ledger(Path(a.ledger)))
        why = vl.may_start(st, "place_v2", rnd, "pilot")
        if why:
            bad.append(f"the ledger: {why}")
    except ValueError as e:
        bad.append(f"the ledger breaks the rules: {e}")
    n = jobs_now(root) if jobs == -1 else jobs
    if n is None:
        bad.append("the jobs on the machine cannot be counted (polypanda.training.v44_jobs)")
    elif n >= MAX_JOBS:
        bad.append(f"{n} jobs running: at most {MAX_JOBS} at once with this one (section 9)")
    if jobs == -1:                         # the machine's: the user's rule beside a v4.2 stage
        why = vr.stop_reason()
        if why:
            bad.append(f"nothing starts now and nothing waits: {why}")
    if not bad:
        bad += env_problems(run, root, names["env"])
    return bad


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


def child_env(root: Path = ROOT) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"]
                                             if env.get("PYTHONPATH") else "")
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    return env


def run_all(a, runner=subprocess_runner, python: str = sys.executable, root: Path = ROOT
            ) -> dict:
    """Steps 1-5 (after `preflight`). `runner(cmd, log, env) -> exit code` runs one probe."""
    run, out, rnd = Path(a.run), Path(a.out_dir), int(a.round)
    out.mkdir(parents=True, exist_ok=True)
    before = checkpoint_sha(run)
    env = child_env(root)
    status = {}
    for st in plan(run, rnd):
        dest = out / f"{st['name']}.json"
        if dest.exists():
            status[st["name"]] = "kept (finished before)"
            continue
        cmd = ["nice", "-n", str(a.nice), python, *st["args"], "--out", str(dest)]
        print("run:", " ".join(cmd), flush=True)
        rc = runner(cmd, out / f"{st['name']}.log", env)
        status[st["name"]] = f"exit {rc}" + ("" if dest.exists() else " (no output)")
        print(f"{st['name']}: {status[st['name']]}", flush=True)
    rows, flipped = out / "flipped_rows.json", out / "flipped.json"
    if rows.exists() and not flipped.exists():
        vg.main(["wrap", "--rows", str(rows), "--meta", *wrap_meta(run, rnd), "--out",
                 str(flipped)])
    after = checkpoint_sha(run)
    cons = {"checkpoint_before": before, "checkpoint_after": after,
            "checkpoint_unchanged": before == after,
            "env": env_problems(run, root, round_names(rnd)["env"]) or "the round's committed env"}
    cons["ok"] = cons["checkpoint_unchanged"] and isinstance(cons["env"], str)
    (out / "consistency.json").write_text(json.dumps(cons, indent=1))
    missing = [s for s in ("low_z", "flipped") if not (out / f"{s}.json").exists()]
    if missing:
        return {"steps": status, "consistency": cons, "reading": None,
                "problems": [f"{m} missing: rerun with --resume" for m in missing]}
    # absolute: v44_gates takes a relative path from the spec's own folder
    spec = {"cells": str((run / CELLS).absolute()), "flipped": str(flipped.absolute()),
            "low_z": str((out / "low_z.json").absolute()),
            **({"gate": load_gate(root, rnd)} if rnd > 1 else {})}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    rc = vg.main(["pilot", "--in", str(out / "spec.json"), "--out", str(out / "reading.json")])
    reading = json.loads((out / "reading.json").read_text()) if rc == 0 else None
    if reading is not None and not cons["ok"] and reading.get("verdict") != "INCOMPLETE":
        # the probes did not all read one checkpoint, or not the committed env: never a GO or
        # NO-GO
        reading["verdict_as_read"] = reading["verdict"]
        reading["verdict"] = "INCOMPLETE"
        reading.setdefault("problems", []).append(
            "the checkpoint changed while the probes ran, or the run's env is not the round's "
            "(consistency.json)")
        (out / "reading.json").write_text(json.dumps(reading, indent=1))
    return {"steps": status, "consistency": cons, "reading": reading, "problems": []}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="the pilot's run dir (.../cell_place_v2_r<R>_"
                                                 "pilot_seed0)")
    ap.add_argument("--round", type=int, choices=(1, 2, 3), default=1,
                    help="place v2's round (2, 3: the gate from its committed round sheet)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--go", help="the GO file (default: the round's, see the header)")
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--resume", action="store_true",
                    help="keep the finished steps' outputs (a crashed step only is rerun)")
    ap.add_argument("--dry-run", action="store_true", help="the checks and the commands only")
    a = ap.parse_args(argv)
    if a.go is None:
        a.go = str(round_names(a.round)["go"])
    bad = preflight(a)
    for st in plan(Path(a.run), a.round):
        print("step:", st["name"], "nice -n", a.nice, sys.executable, *st["args"], "--out",
              str(Path(a.out_dir) / f"{st['name']}.json"))
    print("then: v44_gates wrap", *wrap_meta(Path(a.run), a.round), "->",
          Path(a.out_dir) / "flipped.json")
    print("then: the consistency checks, and v44_gates pilot ->", Path(a.out_dir) / "reading.json")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if a.dry_run:
        print("DRY RUN: every check passed; nothing run")
        return 0
    res = run_all(a)
    r = res["reading"] or {}
    print(json.dumps({"steps": res["steps"], "consistency_ok": res["consistency"]["ok"],
                      "verdict": r.get("verdict"), "problems": r.get("problems")
                      or res["problems"]}, indent=1))
    if r.get("verdict") in ("GO", "NO-GO"):
        print("to record it (the user's step): python -m polypanda.evaluation.v44_ledger record "
              f"--kind pilot --skill place_v2 --round {a.round} --reading "
              f"{Path(a.out_dir) / 'reading.json'}")
    return 0 if res["reading"] is not None else 2


if __name__ == "__main__":
    sys.exit(main())
