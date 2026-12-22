"""v4.4 tooling (NOT pre-registered): the chained evaluation of docs/v4_4_preregistration.md
section 5 on a chain set (polypanda.evaluation.v44_chain: the unload, the same scripted
presentation, the place, under C2, failures by stage), written as polypanda.evaluation.v44_gates
`chain` / `baseline` read it.

The real set (`chain_final_v1`, eval_sets/chain_final_v1.json) runs only:
- with --one-shot, whole (no --n) and once: an existing output is never overwritten, and each arm
  and seed takes a run-once marker, ~/scratch/logs/v44/oneshots/chain_final_v1_<arm>.started
  (scripted, learned_seed<s>, baseline_seed<s>), after every check and before any physics;
- where an offscreen renderer can be made (v44_oneshot.renderer_problems);
- at the APPROVED pre-registration (HEAD's text: no DRAFT/CANDIDATE banner, its approval line);
- with the user's GO line "chain <40-hex commit>" (HEAD or an ancestor) in
  ~/scratch/logs/v44/GO_V44 (runbook G9; read here, never written);
- in section 5's order by the ledger (both locks, both one-shots read), each learned skill's run
  being the final checkpoint its lock recorded for --seed (sha256, file by file).
A REHEARSAL set (scripts/draw_v44_sets.py --rehearsal) runs at any banner, any --n; its output
names the rehearsal set, so v44_gates refuses it as the chain's reading.

  python scripts/evaluate_chain_v44.py <set.json> --unload run:runs/cell_unload_v2_r1_seed0 \\
      --place run:runs/cell_place_v2_r1_seed0 --seed 0 --one-shot --out <json>     (learned)
  ... --unload script --place script --out <json>                                  (scripted)
  ... --unload run:<unload v2 seed s> \\
      --place baseline-zo:run:runs/cell_place_r2_seed{s}@final --seed s ...        (baseline arm)
Run from a checkout holding runs/ (the runs are named by relative path); MUJOCO_GL=egl for the
presentation's rendered rule.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import v44_chain as vc  # noqa: E402
from polypanda.evaluation import v44_ledger as vl  # noqa: E402
from polypanda.evaluation import v44_oneshot as vo  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()
MARKERS = vl.LOGS / "v44" / "oneshots"


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    return r.stdout.strip()


def marker(a) -> Path:
    """The run-once marker of this arm and seed. The scripted chain has no seed: one marker,
    whatever --seed says."""
    who = vc.arm_of(a.unload, a.place)
    if who == "other":
        who = f"{vc.unload_kind(a.unload)}-{vc.place_kind(a.place)}"
    if who != "scripted":
        who += f"_seed{a.seed}"
    return Path(a.markers) / f"{vc.CHAIN_SET}_{who}.started"


def preflight(a, data: dict) -> list[str]:
    """Every refusal before any physics (empty: run)."""
    bad = []
    if Path(a.out).exists():
        bad.append(f"{a.out} exists: an evaluation is written once")
    if data.get("rehearsal"):
        bad += vs.rehearsal_problems(int(data["seed"]))
        if a.one_shot:
            bad.append("--one-shot is the real set's, not a rehearsal's")
        return bad
    if not a.one_shot:
        bad.append(f"{vc.CHAIN_SET} is a one-shot set: --one-shot, after both locks and G9")
    if a.n:
        bad.append("the one-shot set runs whole: no --n")
    if data["n"] != vs.SETS[vc.CHAIN_SET].n or data["seed"] != vs.SETS[vc.CHAIN_SET].seed:
        bad.append("the set is not section 6's size and seed")
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{vs.PREREG}"],
                       capture_output=True, text=True)
    bad += (vs.prereg_problems(r.stdout) if r.returncode == 0
            else [f"no {vs.PREREG} at HEAD"])
    bad += vs.go_problems(a.go, "chain", ROOT)
    bad += v42_problems(a)
    bad += ledger_problems(a)
    if marker(a).exists():
        bad.append(f"already run once: {marker(a)} ({marker(a).read_text().strip()})")
    return bad


def v42_problems(a) -> list[str]:
    """The real set: a place that runs the locked v4.2 place (the baseline arm, section 5; or a
    v4.2 place given as run:) must be, byte for byte, configs/cell_locks.yaml's for the pairing
    seed --seed (v44_place.v42_lock_problems; tools6, the open questions' A8)."""
    place, seed = getattr(a, "place", None), getattr(a, "seed", None)
    if not place or vc.place_kind(place) not in ("baseline", "v42"):
        return []
    from polypanda.evaluation import v44_place as vp
    if seed is None:
        return [f"{place}: --seed s, the seed whose locked v4.2 place it is (section 5: the "
                "locked v4.2 place seed s)"]
    return vp.v42_lock_problems(place, seed=seed)


def ledger_problems(a) -> list[str]:
    """The real set: section 5's order from the ledger (both skills locked, both one-shots read;
    v44_ledger.refusal for a `chain` line), and each learned skill's run the final checkpoint
    its lock recorded for training seed --seed (v44_ledger.verify_locked, file by file; the
    baseline arm's place is the v4.2 lock's, configs/cell_locks.yaml, checked by
    `v42_problems`)."""
    try:
        st = vl.replay(vl.read_ledger(Path(getattr(a, "ledger", None) or vl.LEDGER)))
    except ValueError as e:
        return [f"the ledger breaks the rules: {e}"]
    why = vl.refusal(st, {"kind": "chain", "verdict": "READ"})
    if why:
        return [f"the ledger: {why}"]
    bad = []
    for skill, spec in (("unload_v2", getattr(a, "unload", None)),
                        ("place_v2", getattr(a, "place", None))):
        if not spec or not spec.startswith("run:"):
            continue                                   # the script, or the baseline's place
        if skill == "place_v2" and vc.place_kind(spec) != "v2":
            continue
        if spec.partition("@")[2] != "final":
            bad.append(f"{spec}: the final checkpoint (@final) is binding (section 0)")
            continue
        if a.seed is None:
            bad.append(f"{spec}: --seed s, the training seed the lock recorded")
            continue
        run = Path(spec.removeprefix("run:").partition("@")[0].rstrip("/"))
        bad += [f"{skill}'s locked checkpoint: {b}"
                for b in vl.verify_locked(st, skill, a.seed, run)]
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set", type=Path, help="the chain set's JSON (scripts/draw_v44_sets.py)")
    ap.add_argument("--unload", required=True, help="script | run:<path>[@final]")
    ap.add_argument("--place", required=True,
                    help="script | run:<path>[@final] | baseline-zo:run:<path>[@final]")
    ap.add_argument("--seed", type=int, help="the training seed s (the pairing), recorded")
    ap.add_argument("--one-shot", action="store_true")
    ap.add_argument("--n", type=int, default=0, help="the first n episodes (a rehearsal only)")
    ap.add_argument("--present-judge", choices=("render", "proxy"), default="render",
                    help="proxy: a rehearsal without a renderer only (recorded)")
    ap.add_argument("--go", type=Path, default=GO_FILE)
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--markers", default=str(MARKERS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        data = vc.load_chain_set(a.set)
        actors = vc.ChainActors(a.unload, a.place, a.seed)
        actors.record()
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    bad = preflight(a, data)
    if a.present_judge != "render" and not data.get("rehearsal"):
        bad.append("the real set is judged by the rendered rule")
    if not data.get("rehearsal"):            # one job, under the machine's slot (S5 v44-code5)
        bad += vr.under_slot_problems(what="the chain's one-shot")
        bad = bad or vo.renderer_problems()
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    # the output's folder (the partial saves go beside it) before the run-once marker: if it
    # cannot be made, no marker is taken
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if not data.get("rehearsal"):
        try:
            vo.take_marker(marker(a), f"{time.strftime('%F %T')} unload {a.unload} place "
                                      f"{a.place} seed {a.seed} at {git_head()} -> {a.out}")
        except FileExistsError:
            print(f"REFUSE: {marker(a)} appeared meanwhile (run once)")
            return 2
    runner = vc.ChainRunner(actors, present_judge=a.present_judge)
    rows, t0 = [], time.time()
    try:
        for ep in eps:
            r = runner.episode(ep)
            rows.append(r)
            print(r["i"], r["tester"], r["where"], r["pocket"], r["success"], r["failure"],
                  r["time_s"], f"{time.time() - t0:.0f}s", flush=True)
            if len(rows) % 25 == 0:
                Path(a.out + ".part").write_text(json.dumps({"rows": rows}))
    finally:
        runner.close()
    res = vc.chain_output(rows, data, actors, {
        "git": git_head(), "set_file": str(a.set), "set_sha256": vc.sha16(a.set),
        "one_shot": bool(a.one_shot), "envs": runner.record,
        "wall_s": round(time.time() - t0)})
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out + ".part").unlink(missing_ok=True)
    print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
