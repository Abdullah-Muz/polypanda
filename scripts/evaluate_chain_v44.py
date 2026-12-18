"""v4.4 tooling (NOT pre-registered): the chained evaluation of docs/v4_4_preregistration.md
section 5 on a chain set (polypanda.evaluation.v44_chain: the unload, the same scripted
presentation, the place, under C2, failures by stage), written as polypanda.evaluation.v44_gates
`chain` / `baseline` read it.

The real set (`chain_final_v1`, eval_sets/chain_final_v1.json) runs only:
- with --one-shot, whole (no --n) and once (an existing output is never overwritten);
- at the APPROVED pre-registration (HEAD's text: no DRAFT/CANDIDATE banner, its approval line);
- with the user's GO line "chain <40-hex commit>" (HEAD or an ancestor) in
  ~/scratch/logs/v44/GO_V44 (runbook G9; read here, never written).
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
from polypanda.evaluation import v44_sets as vs  # noqa: E402

GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    return r.stdout.strip()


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
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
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
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out + ".part").unlink(missing_ok=True)
    print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
