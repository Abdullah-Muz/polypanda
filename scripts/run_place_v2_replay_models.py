"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 2 and 8 are the rules):
the replays under the REPORTED models E, I, C and Cb, for every seed, in one command, and their
table (REPORTED, NOT GATING). The C2 replays, the ones that decide (section 4 (b)), are
scripts/v44_lock_reads.py unload_v2's; this runner never runs C2, reads no gate and records
nothing.

Section 2: "E, I, C and Cb, v4.2's belief models (v4_2_cell.md sections 10.2 and 13;
v4_2_r3_post.md section 6.1 on v42-r3-post), are run and reported for place v2, with C2's clamps
where v4.2's had C's: E the place told the set's own belief; I told the module's true place (y 0),
its x not clipped; C told I's belief, clipped as C2; Cb told the recorded grip belief clipped as
C2, the module and that belief both put relative to the set's own belief as v4.2 did ... Only C2
decides." Section 8: "every replay under C2, Cb, C, E and I with the script's own net loss and
success by offset band."

**The runs** (one process at a time, each niced, OMP_NUM_THREADS=1, PYTHONPATH this checkout's src,
each after a slot under section 9's cap, scripts/v44_lock_reads.wait_slot): for each seed s and
each model M (default E, I, C, Cb), place v2's locked seed s and the script,
`probes/place_v2_replay.py run --actor policy|script --seed s --model M --set
eval_sets/place_dev_v2.json --place-run run:runs/<place v2's locked seed s>@final --unload
<the unload lock reads>/dev_seed<s>.json` -> `replay_<actor>_seed<s>_<M>.json`: the same 312
`place_dev_v2` episodes, the same successful `unload_dev_v2` rows (each presented first, section 4
(b)) and the same assignment as the C2 replay; place_v2_replay puts the module and tells the belief
as v44_place.model_handoff's table does.
**The table** (`v44_report.replay_summary`, `summary.json`, written once): per seed and model
(C2 included, read from the unload lock reads' own replays), each actor's places, its net loss
against its committed `place_dev_v2` rows (the place lock reads'), the failure kinds, success by
offset band (v4_2_cell.md section 13.4's |offset| bins, and by sign) and place v2 against the
script (exact McNemar p). No T1, no T2, no verdict. The band and the net loss are read as §17 A1
(draft, pending approval: lo <= |offset| < hi on the unload row's realized place, by sign beside,
a failed presentation counted apart, its number per seed and model) and §17 A2 (draft, pending
approval: v4_2_cell.md sections 10.3 and 12.3's net loss, every model), in v44_report.

Refused (nothing run): the ledger does not hold place v2's lock (the replay runs through its
locked seeds: section 4 (b)), a locked seed's checkpoint is not, file by file, the one the lock
recorded (v44_ledger.verify_locked), a model other than the reported four, a missing set or
unload row file, an output already there (written once; --resume keeps the finished steps:
section 0, a crashed evaluation job only is rerun). place_v2_replay itself refuses the real set
unless the approved pre-registration is at HEAD.

Cost (not in section 9's rows as such; its "Replays per unload round, 11-15" process-hours): 24
replays of 312 place episodes, at v4.2's measured 7.5 min a policy run and 15 min a script run
(v4_2_cell.md section 10.2), about 4.5 process-hours an unload round.

  python scripts/run_place_v2_replay_models.py --round R \\
      --lock-reads results/v4/v44/lock_reads/unload_v2_r<R> \\
      --place-reads results/v4/v44/lock_reads/place_v2_r<P> [--models E I C Cb] \\
      [--seeds 0 1 2] [--out-dir D] [--dry-run] [--resume]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v44_lock_reads as lr  # noqa: E402

from polypanda.evaluation import v44_ledger as vl  # noqa: E402
from polypanda.evaluation import v44_report as vr  # noqa: E402

SEEDS = (0, 1, 2)
MODELS = vr.REPORTED_MODELS
SET = lr.SETS["place_dev"]
REPLAY = "probes/place_v2_replay.py"


def out_dir_default(rnd: int) -> Path:
    return ROOT / "results" / "v4" / "v44" / "replay_models" / f"unload_v2_r{rnd}"


def plan(out: Path, lock_reads: Path, st: dict | None, seeds=SEEDS, models=MODELS
         ) -> list[dict]:
    """The replays in order (seed, then model, then policy before script): name, args (after the
    interpreter), out."""
    steps = []
    for s in seeds:
        place = lr.run_spec(lr.locked_place_run(st, s))
        for m in models:
            for who in ("policy", "script"):
                name = f"replay_{who}_seed{s}_{m}"
                dest = out / f"{name}.json"
                steps.append({"name": name, "out": dest,
                              "args": [REPLAY, "run", "--actor", who, "--seed", str(s),
                                       "--model", m, "--set", SET, "--place-run", place,
                                       "--unload", str(Path(lock_reads) / f"dev_seed{s}.json"),
                                       "--out", str(dest)]})
    return steps


def preflight(a, root: Path = ROOT) -> tuple[dict | None, list[str]]:
    """The ledger's state and every refusal before anything runs (empty: run)."""
    bad: list[str] = []
    try:
        st = vl.replay(vl.read_ledger(Path(a.ledger)))
    except ValueError as e:
        return None, [f"the ledger breaks the rules: {e}"]
    extra = sorted(set(a.models) - set(MODELS))
    if extra or not a.models:
        bad.append(f"--models {a.models}: the reported models {list(MODELS)} only (C2 is the "
                   "lock reads' replay, section 4 (b))")
    if sorted(set(a.seeds) - set(SEEDS)) or not a.seeds:
        bad.append(f"--seeds {a.seeds}: of {list(SEEDS)}")
    if st["place_v2"]["status"] != "locked":
        bad.append("the ledger: place v2 is not locked (the replays run through its locked "
                   "seeds, section 4 (b))")
    else:
        for s in a.seeds:
            run = Path(a.runs_dir) / lr.locked_place_run(st, s)
            bad += [f"place v2's locked seed {s}: {b}"
                    for b in vl.verify_locked(st, "place_v2", s, run)]
    if not (root / SET).exists():
        bad.append(f"no {SET} (drawn and committed)")
    for s in a.seeds:
        p = Path(a.lock_reads) / f"dev_seed{s}.json"
        if not p.exists():
            bad.append(f"no {p} (unload v2 seed {s}'s unload_dev_v2 rows, presented: the unload "
                       "lock reads')")
    for f in ("dev_script.json", *(f"dev_seed{s}.json" for s in a.seeds)):
        if not (Path(a.place_reads) / f).exists():
            bad.append(f"no {Path(a.place_reads) / f} (the place lock reads' committed rows)")
    out = Path(a.out_dir)
    names = {p["out"].name for p in plan(out, Path(a.lock_reads), st, a.seeds, a.models)}
    have = sorted(p.name for p in out.glob("*.json") if p.name in names) if out.exists() else []
    if have and not a.resume:
        bad.append(f"{out} already holds {have[:4]}: outputs are written once (--resume keeps the "
                   "finished steps)")
    if (out / "summary.json").exists():
        bad.append(f"{out / 'summary.json'} exists: the summary is written once")
    return st, bad


def run_all(a, st: dict, runner=lr.subprocess_runner, count=lr.count_jobs,
            python: str = sys.executable, root: Path = ROOT, sleep=lr.time.sleep,
            v42=None) -> dict:
    """The replays, then the table (after `preflight`). `v42`: lr.wait_slot's (default: the
    machine's v4.2 rule when `count` is the machine's; v44-code5)."""
    if v42 is None and count is lr.count_jobs:
        v42 = lr.vr.stop_reason
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = lr.child_env(root)
    status = {}
    for stp in plan(out, Path(a.lock_reads), st, a.seeds, a.models):
        if stp["out"].exists():
            status[stp["name"]] = "kept (finished before)"
            continue
        lr.wait_slot(count, sleep, v42=v42)
        cmd = ["nice", "-n", str(a.nice), python, *stp["args"]]
        print("run:", " ".join(cmd), flush=True)
        rc = runner(cmd, out / f"{stp['name']}.log", env)
        status[stp["name"]] = f"exit {rc}" + ("" if stp["out"].exists() else " (no output)")
        print(f"{stp['name']}: {status[stp['name']]}", flush=True)
    summary = vr.replay_summary(out, Path(a.place_reads), Path(a.lock_reads), a.seeds,
                                ("C2", *a.models))
    summary.update(round=int(a.round), steps=status, lock_reads=str(a.lock_reads),
                   place_reads=str(a.place_reads))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--round", type=int, choices=(1, 2, 3), required=True,
                    help="the unload v2 round whose lock reads' rows are replayed")
    ap.add_argument("--lock-reads", required=True, help="the unload lock reads' dir (its "
                                                        "dev_seed<s>.json, and its C2 replays)")
    ap.add_argument("--place-reads", required=True, help="the place lock reads' dir (place v2's "
                                                         "and the script's place_dev_v2 rows)")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out-dir")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.out_dir = a.out_dir or str(out_dir_default(a.round))
    st, bad = preflight(a)
    why = lr.vr.stop_reason()              # the user's rule beside a v4.2 stage (v44-code5)
    if why:
        bad.append(f"nothing starts now and nothing waits: {why}")
    if st is not None:
        for stp in plan(Path(a.out_dir), Path(a.lock_reads), st, a.seeds, a.models):
            print("step:", stp["name"], "nice -n", a.nice, sys.executable, *stp["args"])
    print(f"then: v44_report.replay_summary -> {Path(a.out_dir) / 'summary.json'} (reported, not "
          "gating; no verdict)")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if a.dry_run:
        print("DRY RUN: every check passed; nothing run")
        return 0
    res = run_all(a, st)
    print(json.dumps({"steps": res["steps"], "missing": res["missing"],
                      "problems": res["problems"], "verdict": res["verdict"]}, indent=1))
    return 0 if not res["missing"] and not res["problems"] else 2


if __name__ == "__main__":
    sys.exit(main())
