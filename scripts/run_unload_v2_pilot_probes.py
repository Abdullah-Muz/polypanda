"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 4 is the rule): unload v2
round 1's pilot probes and gate reading, in one command, at the pilot's final checkpoint.

In order, one process at a time (each niced, OMP_NUM_THREADS=1, PYTHONPATH this checkout's src,
each counted and started under the machine's slot lock, shared with v4.3: it waits for a slot,
polypanda.training.v44_jobs.run, 2026-12-19):
1. probe A: probes/ur2_pilot_reading.py <run>@final --n 100 --seed0 780600 --script-env
   configs/cell_unload_r3b2.yaml (all testers, the env's own draw; the policy in its run's env
   for evaluation, window G, and the speed-matched script as U1's comparator, B2's env for
   evaluation, +20 mm, paired on the same draws: the final review of 2026-12-19, B1);
2. probe B: the same with --n 30 --tester TB --seed0 780700;
3. the presentation of A's and B's hand-offs: scripts/probe_unload_present.py --pilot-probe A,
   then B (presentation noise seeds 780300-780399 and 780400-780429, one an episode; the rendered
   judge; it re-runs the probes' unloads from the same checkpoint, reset seeds and testers);
4. the consistency checks: the checkpoint (model, normalization, env config) unchanged across the
   four runs; the run's env the round's committed env (configs/cell_unload_v2.yaml); each
   presentation's re-run unloads equal to its probe's rows, episode by episode, on success,
   failure kind, time and grip belief (revision 3; v44_gates.PROBE_AGREE_KEYS: the reader marks a
   mismatch INCOMPLETE, and this command says where);
5. the gate: v44_gates unload-pilot on the run's eval/cells.jsonl (items 1), the probes (2-4), the
   presentations (5) and, reported, G's sweep (`--g-sweep`), written to <out-dir>/reading.json.
The reading is not recorded in the ledger and no GO is written: the command to record it is
printed (the user's step).

Real seeds (780300-780429, 780600-780729) are spent only for `cell_unload_v2_r1_pilot_seed0`,
with the approved pre-registration at HEAD, the user's GO line "pilot <40-hex commit>" (HEAD or an
ancestor) in ~/scratch/logs/v44/GO_UNLOAD_V2_R1, the ledger letting round 1's pilot reading be
recorded (v44_ledger may), and fewer than two jobs on the machine (section 9's cap,
polypanda.training.v44_jobs; as run_place_v2_pilot_probes.py, it refuses rather than waits). Outputs
are written once; `--resume` keeps the outputs of steps that
finished (section 0: a crashed evaluation job only is rerun alone) and runs the rest.

  python scripts/run_unload_v2_pilot_probes.py --run runs/cell_unload_v2_r1_pilot_seed0 \\
      --out-dir ~/scratch/logs/v44_unload_v2_r1/pilot_probes [--g-sweep <G reading json>] \\
      [--nice 10] [--dry-run] [--resume]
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

RUN = vg.UNLOAD_PILOT_RUN                         # cell_unload_v2_r1_pilot_seed0
GO_FILE = vl.LOGS / "v44" / "GO_UNLOAD_V2_R1"     # v44_ledger.go_point("pilot", "unload_v2", 1)
GO_KEY = "pilot"
ENV = "configs/cell_unload_v2.yaml"
CHECKPOINT = ("final_model.zip", "final_vecnormalize.pkl", "env_config.yaml")
CELLS = "eval/cells.jsonl"
STEPS = ("probe_A", "probe_B", "present_A", "present_B")
PROBE_RESETS = {"A": vss.PROBE_A, "B": vss.PROBE_B}
SCRIPT_ENV = vg.UNLOAD_SCRIPT_ENV                 # the script arm: U1's comparator, B2's env
MAX_JOBS = 2                                      # section 9 (polypanda.training.v44_jobs.CAP)


def round_names(rnd: int) -> tuple[str, Path, str]:
    """(the pilot's run, its GO file, the round's committed env) of unload v2's round `rnd`."""
    if int(rnd) == 1:
        return RUN, GO_FILE, ENV
    return (f"cell_unload_v2_r{rnd}_pilot_seed0", vl.LOGS / "v44" / f"GO_UNLOAD_V2_R{rnd}",
            f"configs/cell_unload_v2_r{rnd}.yaml")


def load_gate(path) -> dict | None:
    """A later round's committed pilot gate (YAML), or None (round 1)."""
    if not path:
        return None
    import yaml
    return yaml.safe_load(Path(path).read_text())


def plan(run: Path, gate_path: str | None = None) -> list[dict]:
    """The four steps: name, the command (after the interpreter), its output, its log. A later
    round: its committed gate's probes (`gate_path`)."""
    gate = load_gate(gate_path)
    probes = gate["probes"] if gate else vg.UNLOAD_PROBES
    out = []
    for k in ("A", "B"):
        p = probes[k]
        args = ["probes/ur2_pilot_reading.py", f"{run}@final", "--n", str(p["n"])]
        if p["tester"]:
            args += ["--tester", p["tester"]]
        args += ["--seed0", str(p["seed0"]), "--script-env", SCRIPT_ENV]
        out.append({"name": f"probe_{k}", "args": args})
    for k in ("A", "B"):
        out.append({"name": f"present_{k}",
                    "args": ["scripts/probe_unload_present.py", "--unload", f"run:{run}@final",
                             "--pilot-probe", k, *(["--gate", str(gate_path)] if gate else [])]})
    return out


def gate_seed_problems(gate: dict) -> list[str]:
    """A later round's probes: its gate readable (v44_gates.pilot_gate_problems) and every seed
    inside the round's section 6 range (v44_seeds)."""
    bad = vg.pilot_gate_problems(gate)
    if bad:
        return bad
    rng = vg.LATER_PILOT_SEEDS[int(gate["round"])]
    for k, p in gate["probes"].items():
        n = int(p["n"])
        try:
            vss.check_seeds(list(range(int(p["seed0"]), int(p["seed0"]) + n))
                            + list(range(int(p["present0"]), int(p["present0"]) + n)), own=rng)
        except ValueError as e:
            bad.append(f"probe {k}: {e}")
    return bad


def seed_problems() -> list[str]:
    """The probes' seeds are section 4's named sub-ranges (v44_seeds), one an episode."""
    bad = []
    for k, rng in PROBE_RESETS.items():
        p = vg.UNLOAD_PROBES[k]
        resets = range(p["seed0"], p["seed0"] + p["n"])
        presents = range(p["present0"], p["present0"] + p["n"])
        try:
            vss.check_seeds(resets, own=rng)
            vss.check_seeds(presents, own=vss.PILOT_PRESENT)
        except ValueError as e:
            bad.append(f"probe {k}: {e}")
        if (resets[0], resets[-1]) != rng:
            bad.append(f"probe {k}: resets {resets[0]}-{resets[-1]}, not {rng}")
    a, b = vg.UNLOAD_PROBES["A"], vg.UNLOAD_PROBES["B"]
    if (a["present0"], b["present0"] + b["n"] - 1) != vss.PILOT_PRESENT or \
            a["present0"] + a["n"] != b["present0"]:
        bad.append("the presentation seeds are not probe A's 100 then B's 30 on 780300-780429")
    return bad


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def checkpoint_sha(run: Path) -> dict:
    return {f: (sha16(run / f) if (run / f).exists() else None) for f in CHECKPOINT}


def script_env_problems(root: Path = ROOT) -> list[str]:
    """The script arm's env (SCRIPT_ENV, B2's) is in the checkout, its sha256 B2's
    (unload_v2_round.B2_SHA256) and its window's upper edge +20 mm."""
    from polypanda.environments.cell_unload import CellUnloadConfig
    from polypanda.training.unload_v2_round import B2_ENV, B2_SHA256
    p = root / SCRIPT_ENV
    if not p.exists():
        return [f"no {SCRIPT_ENV} in {root} (the script arm's env, U1's comparator)"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != B2_SHA256[B2_ENV]:
        return [f"{p} is not B2's (sha256)"]
    gh = CellUnloadConfig.from_yaml(p).for_evaluation().action.grip_high
    if abs(gh - vg.UNLOAD_SCRIPT_GRIP_HIGH_M) > 1e-9:
        return [f"{p}: grip_high {gh}, not +20 mm"]
    return []


def env_problems(run: Path, root: Path = ROOT, env: str = ENV) -> list[str]:
    """The run trained on its round's committed env (its env_config.yaml loads equal to
    configs/cell_unload_v2.yaml, or a later round's configs/cell_unload_v2_r<r>.yaml)."""
    import yaml

    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig
    if not (root / env).exists():
        return [f"no {env} in {root} (the round's env, committed before its pilot)"]
    try:
        got = from_dict(CellUnloadConfig, yaml.safe_load((run / "env_config.yaml").read_text()))
        want = CellUnloadConfig.from_yaml(root / env)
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
    (default: read from git). A later round (--round 2|3) needs its committed pilot gate
    (--gate, the file the round sheet names) and spends that gate's seeds for its pilot only.
    `jobs`: the jobs running (-1: count them)."""
    run = Path(a.run)
    rnd = int(getattr(a, "round", 1) or 1)
    want_run, _, env = round_names(rnd)
    bad = []
    gate_path = getattr(a, "gate", None)
    if rnd == 1 and gate_path:
        bad.append("--gate is a later round's (round 1's gate is section 4's)")
    if rnd > 1:
        if not gate_path or not Path(gate_path).exists():
            bad.append(f"round {rnd}: no committed pilot gate (--gate; section 4: written before "
                       "it runs)")
        else:
            gate = load_gate(gate_path)
            bad += gate_seed_problems(gate)
            if not bad and int(gate["round"]) != rnd:
                bad.append(f"--gate is round {gate['round']}'s, not round {rnd}'s")
    if run.name != want_run:
        bad.append(f"--run {run}: section 4's probes spend their named seeds for {want_run} only")
    for f in (*CHECKPOINT, CELLS):
        if not (run / f).exists():
            bad.append(f"no {run / f}")
    out = Path(a.out_dir)
    have = [s for s in (*STEPS, "spec", "reading") if (out / f"{s}.json").exists()]
    if have and not a.resume:
        bad.append(f"{out} already holds {have}: outputs are written once (--resume keeps the "
                   "finished steps and runs the rest)")
    if (out / "reading.json").exists():
        bad.append(f"{out / 'reading.json'} exists: the reading is written once")
    if rnd == 1:
        bad += seed_problems()
    if a.g_sweep and not Path(a.g_sweep).exists():
        bad.append(f"no G reading {a.g_sweep}")
    if text is None:
        from polypanda.evaluation.v44_place import prereg_at_head
        text = prereg_at_head(root)
    bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    bad += vs.go_problems(Path(a.go), GO_KEY, root)
    try:
        st = vl.replay(vl.read_ledger(Path(a.ledger)))
        why = vl.may_start(st, "unload_v2", rnd, "pilot")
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
        bad += env_problems(run, root, env)
        bad += script_env_problems(root)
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
    env.setdefault("MUJOCO_GL", "egl")
    return env


def consistency(run: Path, before: dict, files: dict) -> dict:
    """Step 4: the checkpoint unchanged; each presentation's re-run unloads against its probe's
    rows (v44_gates._unload_differs, the reader's own comparison)."""
    after = checkpoint_sha(run)
    out: dict = {"checkpoint_before": before, "checkpoint_after": after,
                 "checkpoint_unchanged": before == after, "agreement": {}}
    for k in ("A", "B"):
        probe, pres = files.get(f"probe_{k}"), files.get(f"present_{k}")
        if probe is None or pres is None:
            out["agreement"][k] = "missing"
            continue
        P = probe.get("policy_rows") or []
        R = ((pres.get("arms") or {}).get("policy") or {}).get("rows") or []
        if len(P) != len(R):
            out["agreement"][k] = f"{len(R)} presentation rows, {len(P)} probe rows"
            continue
        diff = {r.get("i"): d for r, q in zip(R, P, strict=True)
                if (d := vg._unload_differs(r.get("unload") or {}, q))}
        out["agreement"][k] = ("the same unloads, episode by episode" if not diff else
                               {"episodes": sorted(diff)[:20],
                                "fields": sorted({f for d in diff.values() for f in d})})
    out["ok"] = out["checkpoint_unchanged"] and all(
        v == "the same unloads, episode by episode" for v in out["agreement"].values())
    return out


def run_all(a, runner=subprocess_runner, python: str = sys.executable, root: Path = ROOT
            ) -> dict:
    """Steps 1-5 (after `preflight`). `runner(cmd, log, env) -> exit code` runs one step."""
    run, out = Path(a.run), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    before = checkpoint_sha(run)
    env = child_env(root)
    status = {}
    gate_path = getattr(a, "gate", None)
    for st in plan(run, gate_path):
        dest = out / f"{st['name']}.json"
        if dest.exists():
            status[st["name"]] = "kept (finished before)"
            continue
        cmd = ["nice", "-n", str(a.nice), python, *st["args"], "--out", str(dest)]
        print("run:", " ".join(cmd), flush=True)
        rc = runner(cmd, out / f"{st['name']}.log", env)
        status[st["name"]] = f"exit {rc}" + ("" if dest.exists() else " (no output)")
        print(f"{st['name']}: {status[st['name']]}", flush=True)
    files = {}
    for s in STEPS:
        p = out / f"{s}.json"
        files[s] = json.loads(p.read_text()) if p.exists() else None
    cons = consistency(run, before, files)
    # absolute: v44_gates takes a relative path from the spec's own folder
    spec = {"cells": str((run / CELLS).absolute()),
            **{s: str((out / f"{s}.json").absolute()) for s in STEPS},
            **({"g_sweep": str(Path(a.g_sweep).resolve())} if a.g_sweep else {}),
            **({"gate": load_gate(gate_path)} if gate_path else {})}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    (out / "consistency.json").write_text(json.dumps(cons, indent=1))
    rc = vg.main(["unload-pilot", "--in", str(out / "spec.json"), "--out",
                  str(out / "reading.json")])
    reading = json.loads((out / "reading.json").read_text()) if rc == 0 else None
    if reading is not None and not cons["checkpoint_unchanged"] \
            and reading.get("verdict") != "INCOMPLETE":
        # the probes did not all read one checkpoint: never a GO or NO-GO
        reading["verdict_as_read"] = reading["verdict"]
        reading["verdict"] = "INCOMPLETE"
        reading.setdefault("problems", []).append(
            "the checkpoint changed while the probes ran (consistency.json)")
        (out / "reading.json").write_text(json.dumps(reading, indent=1))
    return {"steps": status, "consistency": cons, "reading": reading}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help=f"the pilot's run dir (.../{RUN})")
    ap.add_argument("--round", type=int, choices=(1, 2, 3), default=1,
                    help="unload v2's round (2, 3: the pilot gate --gate, committed before it ran)")
    ap.add_argument("--gate", help="a later round's committed pilot gate "
                                   "(configs/cell_unload_v2_r<r>_pilot_gate.yaml)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--g-sweep", help="G's sweep reading (scripts/measure_unload_g.py), reported")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--go", help="the GO file (default ~/scratch/logs/v44/GO_UNLOAD_V2_R<r>)")
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--resume", action="store_true",
                    help="keep the finished steps' outputs (a crashed step only is rerun)")
    ap.add_argument("--dry-run", action="store_true", help="the checks and the commands only")
    a = ap.parse_args(argv)
    if a.go is None:
        a.go = str(round_names(a.round)[1])
    bad = preflight(a)
    if a.round > 1 and (not a.gate or not Path(a.gate).exists()):
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    for st in plan(Path(a.run), a.gate if a.round > 1 else None):
        print("step:", st["name"], "nice -n", a.nice, sys.executable, *st["args"], "--out",
              str(Path(a.out_dir) / f"{st['name']}.json"))
    print("then: the consistency checks, and v44_gates unload-pilot ->",
          Path(a.out_dir) / "reading.json")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if a.dry_run:
        print("DRY RUN: every check passed; nothing run")
        return 0
    res = run_all(a)
    r = res["reading"] or {}
    print(json.dumps({"steps": res["steps"], "consistency_ok": res["consistency"]["ok"],
                      "verdict": r.get("verdict"), "failed": r.get("failed"),
                      "problems": r.get("problems")}, indent=1))
    if r.get("verdict") in ("GO", "NO-GO"):
        print("to record it (the user's step): python -m polypanda.evaluation.v44_ledger record "
              f"--kind pilot --skill unload_v2 --round {a.round} --reading "
              f"{Path(a.out_dir) / 'reading.json'}")
    return 0 if res["reading"] is not None else 2


if __name__ == "__main__":
    sys.exit(main())
