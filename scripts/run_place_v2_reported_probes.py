"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 3 and 8 are the rules):
place v2's pilot probes that are REPORTED, NOT GATING, in one command, at the pilot's final
checkpoint (tools6; tools5's open question 7, the open questions' A14: "run by hand from the run
order"; this is that hand, scripted). The gating probes and the gate are
scripts/run_place_v2_pilot_probes.py's; this runner reads and decides nothing.

Section 3: "Reported, not gating (decided by the user 2026-12-12): the corner x -4 / z -3 mm, 50
episodes (782100-782149); the locked place under Zo on item 2's 100 episodes; as round 2's, the
same 24 flipped seeds stochastic, the other bin on the same 24 seeds (--flipped no), and 100 fresh
episodes deterministic (reset seeds 782200-782299)." Section 8 reports the corner and the locked
place under Zo.

In order, one process at a time (each niced, OMP_NUM_THREADS=1, PYTHONPATH this checkout's src):
1. `corner`: probes/place_v2_low_z.py <run> --probe corner (the round's corner seeds; round 1
   782100-782149; the module moved to x -4 / z -3 mm, model I under C2, deterministic);
2. `locked_zo_seed<s>`, for each locked seed s (--locked-seeds, default 0 1 2: §17 A9 (draft,
   pending approval) defines section 3's "the locked place under Zo on item 2's 100 episodes" as
   each of the three locked v4.2 place seeds, deterministic, reported, not gating, as R2 read all
   three; a subset is still accepted, and recorded, but is not that definition): probes/
   place_v2_low_z.py <run> --probe locked_zo --locked run:runs/cell_place_r2_seed<s>@final
   (item 2's 100 episodes, the locked v4.2 place with the Zo input clamp, its bytes the lock's);
3. `flipped_stochastic_rows`: probes/pr1_probe_ckpt.py <run> final --n 24 --seed0 F
   --where fail_bin --flipped yes --stochastic (round 1's F 782150; the gate's own 24 seeds);
4. `other_bin_rows`: the same seeds, --flipped no, deterministic;
5. `fresh_rows`: probes/pr1_probe_ckpt.py <run> final --n 100 --seed0 R (round 1's R 782200),
   deterministic, the env's own draw;
6. `v44_gates wrap` of the three row files with the parameters they ran with, each marked
   `reported_not_gating` (no physics);
7. `summary.json`: per probe the success count, failure kinds, where, and the realized offsets by
   sign (moved hand-offs), plus the consistency checks (the checkpoint unchanged across the
   probes). No verdict.

Real seeds are spent only for that round's pilot run (`cell_place_v2_r<R>_pilot_seed0`), with the
approved pre-registration at HEAD, the user's GO line "pilot <40-hex commit>" in the round's GO
file (the seeds are the pilot's; scripts/run_place_v2_pilot_probes.py reads the same line), and
fewer than two jobs on the machine (section 9, polypanda.training.v44_jobs). The v4.2 places'
bytes must be configs/cell_locks.yaml's. Outputs are written once; `--resume` keeps the finished
steps' outputs and runs the rest (section 0: a crashed evaluation job only is rerun alone). The
ledger is not read or written: nothing here is recorded.

  python scripts/run_place_v2_reported_probes.py --run runs/cell_place_v2_r1_pilot_seed0 \\
      --out-dir ~/scratch/logs/v44_place_v2_r1/reported_probes [--round 1|2|3] \\
      [--locked-seeds 0 1 2] [--nice 10] [--dry-run] [--resume]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_place_v2_pilot_probes as rpp  # noqa: E402

from polypanda.evaluation import v44_gates as vg  # noqa: E402
from polypanda.evaluation import v44_seeds as vss  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402

V42_RUN = "runs/cell_place_r2_seed{s}@final"         # configs/cell_locks.yaml's place
LOCKED_SEEDS = (0, 1, 2)
MAX_JOBS = rpp.MAX_JOBS
ROWS = {  # the pr1_probe_ckpt probes: (seeds key, extra args, wrap meta)
    "flipped_stochastic": ("flipped", ["--where", "fail_bin", "--flipped", "yes",
                                       "--stochastic"],
                           ["deterministic=false", "where=fail_bin", "flipped=true"]),
    "other_bin": ("flipped", ["--where", "fail_bin", "--flipped", "no"],
                  ["deterministic=true", "where=fail_bin", "flipped=false"]),
    "fresh": ("fresh", [], ["deterministic=true"]),
}


def round_seeds(rnd: int) -> dict:
    """{probe: (seed0, n)} from v44_seeds' named layout (the round's own range)."""
    s = vss.place_pilot_seeds(rnd)
    return {k: (s[k][0], s[k][1] - s[k][0] + 1) for k in s}


def step_names(locked_seeds) -> list[str]:
    return (["corner", *(f"locked_zo_seed{s}" for s in locked_seeds)]
            + [f"{k}_rows" for k in ROWS])


def outputs(locked_seeds) -> list[str]:
    return [*step_names(locked_seeds), *ROWS, "summary"]


def plan(run: Path, rnd: int, locked_seeds=LOCKED_SEEDS) -> list[dict]:
    """The probes: name and the command (after the interpreter; --out is added)."""
    seeds = round_seeds(rnd)
    rflag = ["--round", str(rnd)] if int(rnd) > 1 else []
    steps = [{"name": "corner",
              "args": ["probes/place_v2_low_z.py", str(run), "--probe", "corner", *rflag]}]
    for s in locked_seeds:
        steps.append({"name": f"locked_zo_seed{s}",
                      "args": ["probes/place_v2_low_z.py", str(run), "--probe", "locked_zo",
                               "--locked", "run:" + V42_RUN.format(s=s), *rflag]})
    for k, (key, extra, _) in ROWS.items():
        s0, n = seeds[key]
        steps.append({"name": f"{k}_rows",
                      "args": ["probes/pr1_probe_ckpt.py", str(run), "final", "--n", str(n),
                               "--seed0", str(s0), *extra]})
    return steps


def wrap_meta(run: Path, rnd: int, k: str) -> list[str]:
    key, _, meta = ROWS[k]
    s0, n = round_seeds(rnd)[key]
    return [f"seed0={s0}", f"n={n}", "which=final", *meta, f"run={run}@final", f"probe={k}",
            "reported_not_gating=true"]


def seed_problems(rnd: int) -> list[str]:
    """The reported probes' seeds lie in the round's own pilot range, one an episode; round 1's
    are section 3's (the corner 782100-782149, the flipped and other bin 782150-782173, the 100
    fresh 782200-782299)."""
    bad = []
    seeds = round_seeds(rnd)
    if int(rnd) == 1:
        want = {"corner": (782100, 50), "flipped": (782150, 24), "fresh": (782200, 100)}
        for k, v in want.items():
            if seeds[k] != v:
                bad.append(f"{k}: seeds {seeds[k]}, not section 3's {v[0]} x {v[1]}")
        own = {"corner": vss.PLACE_PILOT, "flipped": vss.PLACE_PILOT_PROBES,
               "fresh": vss.PLACE_PILOT_PROBES}
    else:
        rng = vss.PLACE_PILOT_RANGES[int(rnd)]
        own = dict.fromkeys(("corner", "flipped", "fresh"), rng)
    for k, rng in own.items():
        s0, n = seeds[k]
        try:
            vss.check_seeds(range(s0, s0 + n), own=rng)
        except ValueError as e:
            bad.append(f"{k}: {e}")
    return bad


def preflight(a, text: str | None = None, root: Path = ROOT, jobs: int | None = -1
              ) -> list[str]:
    """Every refusal before any physics (empty: run). `text`: the pre-registration at HEAD
    (default: read from git). `jobs`: the jobs running (-1: count them)."""
    run, rnd = Path(a.run), int(a.round)
    names = rpp.round_names(rnd)
    bad = []
    if run.name != names["run"]:
        bad.append(f"--run {run}: section 3's reported probes spend round {rnd}'s named seeds "
                   f"for {names['run']} only")
    for f in rpp.CHECKPOINT:
        if not (run / f).exists():
            bad.append(f"no {run / f}")
    bad_seeds = sorted(set(a.locked_seeds) - set(LOCKED_SEEDS))
    if bad_seeds or not a.locked_seeds:
        bad.append(f"--locked-seeds {a.locked_seeds}: one or more of the v4.2 lock's seeds "
                   f"{list(LOCKED_SEEDS)}")
    out = Path(a.out_dir)
    have = [s for s in outputs(a.locked_seeds) if (out / f"{s}.json").exists()]
    if have and not a.resume:
        bad.append(f"{out} already holds {have}: outputs are written once (--resume keeps the "
                   "finished steps and runs the rest)")
    if (out / "summary.json").exists():
        bad.append(f"{out / 'summary.json'} exists: the summary is written once")
    bad += seed_problems(rnd)
    from polypanda.evaluation import v44_place as vp
    for s in a.locked_seeds if not bad_seeds else ():
        bad += [f"the locked v4.2 place seed {s}: {b}"
                for b in vp.v42_lock_problems("run:" + V42_RUN.format(s=s), seed=s,
                                              run_dir=root / Path(V42_RUN.format(s=s)
                                                                  .partition("@")[0]))]
    if text is None:
        text = vp.prereg_at_head(root)
    bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    bad += vs.go_problems(Path(a.go), "pilot", root)
    n = rpp.jobs_now(root) if jobs == -1 else jobs
    if n is None:
        bad.append("the jobs on the machine cannot be counted (polypanda.training.v44_jobs)")
    elif n >= MAX_JOBS:
        bad.append(f"{n} jobs running: at most {MAX_JOBS} at once with this one (section 9)")
    if jobs == -1:                         # the machine's: the user's rule beside a v4.2 stage
        why = rpp.vr.stop_reason()
        if why:
            bad.append(f"nothing starts now and nothing waits: {why}")
    if not bad:
        bad += rpp.env_problems(run, root, names["env"])
    return bad


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def describe(rec) -> dict | None:
    """A probe record's reported numbers (no verdict): success, failure kinds, where, and the
    realized offsets by sign when the rows carry them."""
    if rec is None:
        return None
    rows = rec["rows"] if isinstance(rec, dict) else rec
    fails: dict = {}
    where: dict = {}
    for r in rows:
        if not r["success"]:
            fails[str(r.get("failure"))] = fails.get(str(r.get("failure")), 0) + 1
        if "where" in r:
            ok, n = where.get(r["where"], (0, 0))
            where[r["where"]] = (ok + bool(r["success"]), n + 1)
    out = {"success": f"{sum(bool(r['success']) for r in rows)}/{len(rows)}",
           "failures": dict(sorted(fails.items())),
           "by_where": {w: f"{ok}/{n}" for w, (ok, n) in sorted(where.items())}}
    if isinstance(rec, dict):
        out["meta"] = rec.get("meta")
    rbs = vg._realized_by_sign(rows)
    if rbs is not None:
        out["realized_by_sign"] = rbs
    return out


def locked_zo_note(locked_seeds) -> dict:
    """The locked-under-Zo seeds run, against §17 A9 (draft, pending approval): section 3's "the
    locked place under Zo on item 2's 100 episodes" is each of the three locked v4.2 place seeds,
    deterministic, reported, not gating. A subset is recorded as not that definition."""
    got = sorted(int(s) for s in locked_seeds)
    whole = got == sorted(LOCKED_SEEDS)
    return {"locked_seeds": got, "deterministic": True, "reported": "reported, not gating",
            "rule": "§17 A9 (draft, pending approval): all three locked v4.2 place seeds",
            "as_defined": whole,
            **({} if whole else {"note": f"seeds {got} only: not §17 A9's all three "
                                         f"{list(LOCKED_SEEDS)}"})}


def run_all(a, runner=rpp.subprocess_runner, python: str = sys.executable, root: Path = ROOT
            ) -> dict:
    """Steps 1-7 (after `preflight`). `runner(cmd, log, env) -> exit code` runs one probe."""
    run, out, rnd = Path(a.run), Path(a.out_dir), int(a.round)
    out.mkdir(parents=True, exist_ok=True)
    before = rpp.checkpoint_sha(run)
    env = rpp.child_env(root)
    status = {}
    for st in plan(run, rnd, a.locked_seeds):
        dest = out / f"{st['name']}.json"
        if dest.exists():
            status[st["name"]] = "kept (finished before)"
            continue
        cmd = ["nice", "-n", str(a.nice), python, *st["args"], "--out", str(dest)]
        print("run:", " ".join(cmd), flush=True)
        rc = runner(cmd, out / f"{st['name']}.log", env)
        status[st["name"]] = f"exit {rc}" + ("" if dest.exists() else " (no output)")
        print(f"{st['name']}: {status[st['name']]}", flush=True)
    for k in ROWS:
        rows, wrapped = out / f"{k}_rows.json", out / f"{k}.json"
        if rows.exists() and not wrapped.exists():
            vg.main(["wrap", "--rows", str(rows), "--meta", *wrap_meta(run, rnd, k), "--out",
                     str(wrapped)])
    after = rpp.checkpoint_sha(run)
    cons = {"checkpoint_before": before, "checkpoint_after": after,
            "checkpoint_unchanged": before == after}
    probes = [*(s for s in step_names(a.locked_seeds) if not s.endswith("_rows")), *ROWS]
    missing = [p for p in probes if not (out / f"{p}.json").exists()]
    if missing:
        return {"steps": status, "consistency": cons, "summary": None,
                "problems": [f"{m} missing: rerun with --resume" for m in missing]}
    summary = {"what": "v4.4 place v2 pilot: the reported probes (section 3: reported, not "
                       "gating; section 8). No verdict: nothing here gates or is recorded.",
               "round": rnd, "run": f"{run}@final", "consistency": cons,
               "locked_zo": locked_zo_note(a.locked_seeds),
               "probes": {p: describe(_load(out / f"{p}.json")) for p in probes}}
    if not cons["checkpoint_unchanged"]:
        summary["warning"] = "the checkpoint changed while the probes ran: they did not all " \
                             "read one checkpoint"
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"steps": status, "consistency": cons, "summary": summary, "problems": []}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="the pilot's run dir (.../cell_place_v2_r<R>_"
                                                 "pilot_seed0)")
    ap.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--out-dir", required=True)
    # §17 A9 (draft, pending approval): the default is all three locked v4.2 place seeds
    ap.add_argument("--locked-seeds", type=int, nargs="+", default=list(LOCKED_SEEDS),
                    help="the locked v4.2 place seeds run under Zo on item 2's episodes "
                         "(default all three: §17 A9, draft, pending approval)")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--go", help="the GO file (default: the round's, as the gating runner's)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the finished steps' outputs (a crashed step only is rerun)")
    ap.add_argument("--dry-run", action="store_true", help="the checks and the commands only")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    print("locked place under Zo:", json.dumps(locked_zo_note(a.locked_seeds)))
    if a.go is None:
        a.go = str(rpp.round_names(a.round)["go"])
    bad = preflight(a)
    for st in plan(Path(a.run), a.round, a.locked_seeds):
        print("step:", st["name"], "nice -n", a.nice, sys.executable, *st["args"], "--out",
              str(Path(a.out_dir) / f"{st['name']}.json"))
    for k in ROWS:
        print("then: v44_gates wrap", *wrap_meta(Path(a.run), a.round, k), "->",
              Path(a.out_dir) / f"{k}.json")
    print("then: the consistency check and", Path(a.out_dir) / "summary.json", "(no verdict)")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if a.dry_run:
        print("DRY RUN: every check passed; nothing run")
        return 0
    res = run_all(a)
    print(json.dumps({"steps": res["steps"], "checkpoint_unchanged":
                      res["consistency"]["checkpoint_unchanged"],
                      "problems": res["problems"]}, indent=1))
    return 0 if res["summary"] is not None else 2


if __name__ == "__main__":
    sys.exit(main())
