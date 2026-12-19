"""v4.4 unload v2 tooling (docs/v4_4_preregistration.md section 4, revision 2; the CANDIDATE, not
yet approved): score an unload's hand-offs through the chain's scripted presentation
(polypanda.evaluation.unload_present: v44_chain.ChainRunner's unload and presentation stages, no
place). A probe, never an evaluation set.

  # a training stream (the seeds checked against v44_seeds' reserved ranges):
  python scripts/probe_unload_present.py --unload run:runs/<run>@final \\
      --stream 556000 --n 5 [--tester TB] --present0 556100 --out <json> [--with-script]
  # a rehearsal chain set's first n episodes (its unload episodes and present seeds):
  python scripts/probe_unload_present.py --unload script --set <rehearsal.json> --n 5 --out <json>
  # section 4's pilot item 5: probe A (reset seeds 780600-780699) or B (780700-780729, TB) with
  # the presentation seeds 780300-780429, only for unload v2's round-1 pilot run
  # (runs/cell_unload_v2_r1_pilot_seed*); its gate: v44_gates unload-pilot:
  python scripts/probe_unload_present.py --unload run:runs/cell_unload_v2_r1_pilot_seed0@final \\
      --pilot-probe A --out <json>

Run from a checkout holding runs/; MUJOCO_GL=egl for the rendered judge (--judge proxy: a smoke
without a renderer, recorded). An existing output is never overwritten.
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

from polypanda.evaluation import unload_present as up  # noqa: E402
from polypanda.evaluation.v44_seeds import (  # noqa: E402
    PILOT_PRESENT,
    PROBE_A,
    PROBE_B,
    check_seeds,
)

PILOT_RUN = "cell_unload_v2_r1_pilot_seed"
PROBE_RESETS = {"A": PROBE_A, "B": PROBE_B}          # v44_seeds' named sub-ranges


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    return r.stdout.strip()


def plan(a) -> tuple[list[dict], dict, int | None]:
    """The episodes [{i, seed | ep, tester, present_seed}], what they are, the item-5 bound."""
    if a.pilot_probe and getattr(a, "gate", None):
        # a later round's pilot (unload v2 round 2): its committed gate's probe and seeds
        import yaml

        from polypanda.evaluation.v44_gates import LATER_PILOT_SEEDS, pilot_gate_problems
        gate = yaml.safe_load(Path(a.gate).read_text())
        bad = pilot_gate_problems(gate)
        if bad:
            raise ValueError("the pilot gate: " + "; ".join(bad))
        rnd, g = int(gate["round"]), gate["probes"][a.pilot_probe]
        run = a.unload.removeprefix("run:").partition("@")[0].rstrip("/")
        if Path(run).name != gate["run"]:
            raise ValueError(f"--pilot-probe with round {rnd}'s gate spends its seeds for "
                             f"{gate['run']} only, not {a.unload}")
        if a.n or a.stream is not None or a.set:
            raise ValueError("--pilot-probe runs its probe whole: no --n, --stream or --set")
        n = int(g["n"])
        resets = range(int(g["seed0"]), int(g["seed0"]) + n)
        presents = range(int(g["present0"]), int(g["present0"]) + n)
        check_seeds(list(resets) + list(presents), own=LATER_PILOT_SEEDS[rnd])
        p = {"n": n, "tester": g["tester"], "seed0": int(g["seed0"]),
             "present0": int(g["present0"]), "max_failed": int(g["max_present_failed"])}
        eps = [{"i": k, "seed": s, "tester": p["tester"], "present_seed": ps}
               for k, (s, ps) in enumerate(zip(resets, presents, strict=True))]
        return eps, {"probe": a.pilot_probe, "round": rnd, **p}, p["max_failed"]
    if a.pilot_probe:
        p = up.PILOT_PROBES[a.pilot_probe]
        run = a.unload.removeprefix("run:").partition("@")[0].rstrip("/")
        if not Path(run).name.startswith(PILOT_RUN):
            raise ValueError(f"--pilot-probe spends section 4's named seeds: only unload v2's "
                             f"round-1 pilot ({PILOT_RUN}*), not {a.unload}")
        if a.n or a.stream is not None or a.set:
            raise ValueError("--pilot-probe runs its probe whole: no --n, --stream or --set")
        n = p["n"]
        resets = range(p["seed0"], p["seed0"] + n)
        presents = range(p["present0"], p["present0"] + n)
        # each range checked against v44_seeds: the resets in the probe's own named sub-range,
        # the presentation seeds in the pilot's (and inside it, this probe's share)
        check_seeds(resets, own=PROBE_RESETS[a.pilot_probe])
        check_seeds(presents, own=PILOT_PRESENT)
        if (resets[0], resets[-1]) != PROBE_RESETS[a.pilot_probe]:
            raise ValueError(f"probe {a.pilot_probe}'s resets {resets[0]}-{resets[-1]}, not "
                             f"v44_seeds' {PROBE_RESETS[a.pilot_probe]}")
        eps = [{"i": k, "seed": s, "tester": p["tester"], "present_seed": ps}
               for k, (s, ps) in enumerate(zip(resets, presents, strict=True))]
        return eps, {"probe": a.pilot_probe, **p}, p["max_failed"]
    if a.set:
        from polypanda.evaluation.v44_chain import load_chain_set
        data = load_chain_set(Path(a.set))
        if not data.get("rehearsal"):
            raise ValueError("a chain set here: a rehearsal only")
        sel = data["episodes"][: a.n] if a.n else data["episodes"]
        eps = [{"i": e["i"], "ep": e["unload"], "tester": e["unload"]["tester"],
                "present_seed": int(e["present_seed"])} for e in sel]
        return eps, {"set": a.set, "set_name": data["name"]}, None
    if a.stream is None or not a.n or a.present0 is None:
        raise ValueError("--stream SEED0 --n N --present0 P0, --set, or --pilot-probe")
    resets = range(a.stream, a.stream + a.n)
    presents = range(a.present0, a.present0 + a.n)
    check_seeds(list(resets) + list(presents))
    if set(resets) & set(presents):
        raise ValueError("the reset and presentation seeds overlap")
    eps = [{"i": k, "seed": s, "tester": a.tester, "present_seed": ps}
           for k, (s, ps) in enumerate(zip(resets, presents, strict=True))]
    return eps, {"stream": a.stream, "n": a.n, "tester": a.tester, "present0": a.present0}, None


def run_arm(spec: str, eps: list[dict], judge: str, label: str) -> tuple[list[dict], dict]:
    probe = up.UnloadPresentProbe(spec, present_judge=judge)
    rows, t0 = [], time.time()
    try:
        for e in eps:
            row = probe.episode(e["i"], e["tester"], e["present_seed"], seed=e.get("seed"),
                                ep=e.get("ep"))
            rows.append(row)
            p = row.get("present")
            print(label, row["i"], row["tester"], "unload", row["unload"]["success"],
                  row["unload"]["failure"], "| present",
                  None if p is None else (p["success"], p["failure"]),
                  "z", row.get("true_mm", [None] * 3)[2], "twist", row.get("twist_deg"),
                  f"{time.time() - t0:.0f}s", flush=True)
    finally:
        probe.close()
    return rows, probe.record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--unload", required=True, help="script | run:<path>[@final]")
    ap.add_argument("--stream", type=int, help="the first reset seed of a training stream")
    ap.add_argument("--present0", type=int, help="the first presentation noise seed (stream)")
    ap.add_argument("--tester", default=None, help="one tester only (stream)")
    ap.add_argument("--set", help="a rehearsal chain set (scripts/draw_v44_sets.py --rehearsal)")
    ap.add_argument("--pilot-probe", choices=sorted(up.PILOT_PROBES))
    ap.add_argument("--gate", help="with --pilot-probe: a later round's committed pilot gate "
                                   "(configs/cell_unload_v2_r<r>_pilot_gate.yaml)")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--with-script", action="store_true",
                    help="also the env's speed-matched scripted unload on the same episodes")
    ap.add_argument("--judge", choices=("render", "proxy"), default="render")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        print(f"REFUSE: {a.out} exists")
        return 2
    try:
        eps, what, max_failed = plan(a)
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    t0 = time.time()
    arms = {"policy": a.unload} if a.unload != "script" else {"script": "script"}
    if a.with_script and a.unload != "script":
        arms["script"] = "script"
    res: dict = {"what": "an unload's hand-offs through the chain's scripted presentation "
                         "(v44_chain.ChainRunner's first two stages; no place): a probe, not an "
                         "evaluation (section 4's pilot item 5 with --pilot-probe)",
                 "git": git_head(), "judge": a.judge, "episodes": what,
                 "twist": "true rib in the hand minus the grip belief's, deg, wrapped",
                 "arms": {}}
    for label, spec in arms.items():
        rows, record = run_arm(spec, eps, a.judge, label)
        res["arms"][label] = {"unload": spec, "record": record,
                              "summary": up.summarize(rows, max_failed if label == "policy"
                                                      else None),
                              "rows": rows}
        print(label, json.dumps(res["arms"][label]["summary"], indent=1), flush=True)
    res["wall_s"] = round(time.time() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
