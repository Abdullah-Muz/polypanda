"""A READING for an UNAPPROVED proposal (docs/v4_x_learned_unload_proposal.md on v44-candidates,
section 2, reading 2; docs/future_place_tolerance.md section 5): the locked v4.2 place with the
module LOW along the fingers, with and without its z input clamped to the trained range.
Evaluation only (no training), on `place_dev_v1` only (through place_gap_replay.place_dev ->
evaluate_v42_dev_scripts.load_dev, which refuses the final and stretch sets). It decides nothing
and changes no lock, rule, target or set. The z clamp lives in THIS probe only; src is untouched.

Method as probes/place_tolerance_curve.py (section 4): its 78 paired episodes (6 per target of
place_dev_v1's 13, default_rng(20261211)), the replay's `moved_handoff` and `one` unchanged, the
cell's model C (told the module's true place, x clipped to the x clamp [-0.114, +0.135] mm).
The module is put at the set's belief plus u_z along the fingers.

The replay's bias along the pads (section 4.1: the moved module settles about +0.8 mm along x
from where it is put) is CORRECTED here as the proposal specifies (section 4, "the bias
correction": put at u - 0.8 mm): the module is put at x - BIAS_MM and the place is told the
set's belief x (as if put where it settles). `--bias-mm 0` runs the uncorrected replay of
section 4. Every row records the realized offset (`error_mm`, `belief_mm`).

The z input, three variants (the x clamp is on in all three, as in the cell):
  N   none: the place is told z as it is (model C; below the trained range for u_z < 0).
  Zc  the cell's way, as the x clamp is done (PolicyPlace.begin hands the env the clamped
      belief): the hand-off's belief z clipped to the place pool's belief-z range, so the
      observation AND the release interlock (which reads the believed bottom) both see it.
  Zo  the observation only: the env keeps the true belief (the interlock reads the true
      bottom); the policy's observation (`belief_hand.offset` and the believed module place
      derived from it) sees z clipped.
The range: min and max of `belief_offset` z over the locked place's pool
(data/handoff/cell_place_handoffs_train_v2.json), read from the file (-2.199 to -0.283 mm).

  uv run python probes/place_zclamp_reading.py run --actor policy --seed 0 --variants N Zc \\
      --z -1 -2 -3 -4 -6 --out <raw>.json
  uv run python probes/place_zclamp_reading.py summarize --raw <dir> --out <summary>.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))

import place_gap_replay as pgr  # noqa: E402
import place_tolerance_curve as ptc  # noqa: E402

VARIANTS = ("N", "Zc", "Zo")
BIAS_MM = 0.8          # the proposal's correction (section 4): put at u - 0.8 mm along x
KEEP = ptc.KEEP


# --- no simulation (tests/test_place_zclamp_reading.py) ----------------------------------------
def z_range(pool: str = pgr.CLAMP_POOL) -> tuple[float, float]:
    """(min, max) m of the in-hand belief's z over a place training pool, read from the file."""
    from polypanda.environments.cell_place import load_handoffs
    z = [float(h["belief_offset"][2]) for h in load_handoffs(pool)]
    return min(z), max(z)


def clip_z(offset, lo: float, hi: float) -> np.ndarray:
    o = np.array(offset, dtype=float)
    o[2] = float(np.clip(o[2], lo, hi))
    return o


def handoff_for(h: dict, u_z_mm: float, variant: str, zr: tuple[float, float],
                bias_mm: float = BIAS_MM, actor: str = "policy") -> dict:
    """The set's hand-off `h` with the module put at belief + (-bias_mm, 0, u_z_mm) (the weld
    with it), the belief the module's intended place (x: the set's belief, z: belief + u_z), then
    the x clamp (the learned place's only) and, for Zc, the z clamp on the belief itself."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: one of {VARIANTS}")
    out = pgr.moved_handoff(h, [-bias_mm, 0.0, u_z_mm], "I")
    b = [float(x) for x in out["belief_offset"]]
    b[0] = b[0] + bias_mm / 1000.0          # told where it settles, not where it was put
    out["belief_offset"] = b
    if actor == "script":
        return out                          # the script: the full belief, no clamp
    out = pgr.clamped(out)
    if variant == "Zc":
        out = copy.deepcopy(out)
        out["belief_offset"] = [float(x) for x in clip_z(out["belief_offset"], *zr)]
    return out


def cell_key(variant: str, u_z: float, bias_mm: float) -> str:
    return f"{variant}_z{u_z:+.1f}" + ("" if bias_mm == BIAS_MM else f"_bias{bias_mm:g}")


class ObsClamp:
    """Zo: the env's observation with its belief's z clipped (the env's own belief, which the
    release interlock reads, untouched). Installed on the env instance; `on` switches it."""

    def __init__(self, env, zr: tuple[float, float]) -> None:
        from polypanda.control.sensing import InHand
        self.env, self.zr, self.on, self._InHand = env, zr, False, InHand
        self._orig = env.observation
        env.observation = self

    def __call__(self):
        env = self.env
        if not self.on:
            return self._orig()
        real = env.belief_hand
        env.belief_hand = self._InHand(clip_z(real.offset, *self.zr), real.rib)
        try:
            return self._orig()
        finally:
            env.belief_hand = real


# --- the simulation ----------------------------------------------------------------------------
def run(a) -> None:
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    data = pgr.place_dev()
    eps = data["episodes"]
    idx = ptc.subset(eps, a.per_group)
    zr = z_range()
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {
        "what": "A READING for an UNAPPROVED proposal (v4_x_learned_unload_proposal.md 2.2): "
                "the locked place, low along the fingers, z input clamped or not, on "
                f"place_dev_v1 ({data['digest']}); decides nothing",
        "git": git_head(), "actor": a.actor, "seed": a.seed, "set": data["name"],
        "set_digest": data["digest"], "per_group": a.per_group, "subset_seed": ptc.SUBSET_SEED,
        "episodes": idx, "clamp_x_m": list(pgr.CLAMP_X), "clamp_z_m": list(zr), "cells": {}}
    if res["episodes"] != idx or res["actor"] != a.actor or res["seed"] != a.seed:
        raise SystemExit(f"{out}: another subset or actor")
    todo = [(v, z) for v in a.variants for z in a.z
            if cell_key(v, z, a.bias_mm) not in res["cells"]]
    env, act = pgr.actor_env(a.actor, a.seed)
    oc = ObsClamp(env, zr)
    t_start = time.time()
    for v, z in todo:
        if a.deadline_s and time.time() - t_start > a.deadline_s:
            print(f"deadline: stopped before {cell_key(v, z, a.bias_mm)}", flush=True)
            break
        oc.on = (v == "Zo" and a.actor == "policy")
        t0, rows = time.time(), []
        for i in idx[: a.limit or None]:
            ep = eps[i]
            e = {**ep, "handoff": handoff_for(ep["handoff"], z, v, zr, a.bias_mm, a.actor)}
            r = pgr.one(env, act, e)
            rows.append({"i": i, "where": ep["target"]["where"],
                         "pocket": ep["target"]["pocket"], "tester": ep["handoff"]["tester"],
                         **{k: r.get(k) for k in KEEP},
                         "error_mm": r["error_mm"], "belief_mm": r["belief_mm"]})
        key = cell_key(v, z, a.bias_mm)
        res["cells"][key] = {"cell": {"variant": v, "axis": "z", "u_mm": z, "model": v,
                                      "bias_mm": a.bias_mm},
                             "wall_s": round(time.time() - t0), "rows": rows}
        tmp = out.with_suffix(".tmp")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(res, indent=0))
        tmp.replace(out)
        k = sum(bool(r["success"]) for r in rows)
        print(f"{key} {k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    env.close()


def summarize(a) -> None:
    runs = [json.loads(p.read_text()) for p in sorted(Path(a.raw).glob("*.json"))]
    if len({r["set_digest"] for r in runs}) != 1 or len({tuple(r["episodes"]) for r in runs}) != 1:
        raise SystemExit("the runs are not on the same episodes")
    results: dict = {}
    for run_ in runs:
        label = "script" if run_["actor"] == "script" else f"policy_seed{run_['seed']}"
        per = results.setdefault(label, {})
        for key, cell in run_["cells"].items():
            rows = cell["rows"]
            err = np.asarray([r["error_mm"] for r in rows], dtype=float)
            bel = np.asarray([r["belief_mm"] for r in rows], dtype=float)
            per[key] = {**cell["cell"], "all": ptc.rate(rows),
                        "failures": dict(Counter(str(r["failure"]) for r in rows
                                                 if not r["success"])),
                        "error_mm_median": [round(float(x), 2) for x in np.median(err, 0)],
                        "belief_mm_median": [round(float(x), 2) for x in np.median(bel, 0)],
                        "truth_mm_median": [round(float(x), 2)
                                            for x in np.median(bel + err, 0)],
                        "wall_s": cell.get("wall_s")}
    res = {"what": "A READING for an UNAPPROVED proposal (v4_x_learned_unload_proposal.md 2.2; "
                   "docs/future_place_tolerance.md section 5): the locked place low along the "
                   "fingers, z input clamped (Zc, Zo) or not (N); decides nothing, changes no "
                   "lock, rule, target or set",
           "set": runs[0]["set"], "set_digest": runs[0]["set_digest"],
           "n_episodes": len(runs[0]["episodes"]), "episodes": runs[0]["episodes"],
           "clamp_x_m": runs[0]["clamp_x_m"], "clamp_z_m": runs[0]["clamp_z_m"],
           "git": sorted({r["git"] for r in runs}),
           "variants": {"N": "model C: x clamped, z as it is",
                        "Zc": "x and z clamped in the belief handed to the env (observation "
                              "and release interlock)",
                        "Zo": "x clamped; z clamped in the policy's observation only (the "
                              "interlock reads the true belief)",
                        "script": "the full belief, no clamp"},
           "bias": "x put at -0.8 mm, told the set's belief x (the proposal's correction); "
                   "cells suffixed _bias0 are uncorrected",
           "interval": "Wilson 95 %", "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for label, per in results.items():
        print(label, " ".join(f"{k}:{v['all']['k']}/{v['all']['n']}" for k, v in per.items()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--actor", choices=("policy", "script"), required=True)
    r.add_argument("--seed", type=int, choices=pgr.SEEDS, default=0)
    r.add_argument("--per-group", type=int, default=6)
    r.add_argument("--variants", nargs="+", choices=VARIANTS, default=["N", "Zc"])
    r.add_argument("--z", nargs="+", type=float, default=[-1.0, -2.0, -3.0, -4.0, -6.0])
    r.add_argument("--bias-mm", type=float, default=BIAS_MM)
    r.add_argument("--limit", type=int, default=0, help="first N episodes only (a smoke test)")
    r.add_argument("--deadline-s", type=float, default=0.0)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--raw", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
