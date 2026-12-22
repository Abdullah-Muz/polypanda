"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 3, the pilot's item 2,
is the rule): the place v2 pilot's low-z probe. It writes the record the pilot's gate reads
(polypanda.evaluation.v44_gates.read_pilot, `low_z`: {"meta": ..., "rows": [{"i", "success",
"realized_mm", ...}]}); it judges nothing (the gate's rule, at least 95/100, is the reader's).

Section 3, item 2: "at least 95/100 placed at z -4 mm realized (downward), corrected x at 0,
reset seeds 782000-782099, deterministic, told model I's belief under C2 (section 2)".

Episode i (reset seed seed0 + i):
1. the run's own env for evaluation (its env_config.yaml: place v2's trained-in Zo input clamp
   on its pool) draws its episode, as probes/pr1_probe_ckpt.py's (`env.reset(seed=seed0 + i)`:
   the target, the tray, the neighbours and the hand-off from the run's training pool);
2. the hand-off is moved (probes/place_gap_replay.moved_handoff, belief model I, the pad
   correction of section 2 as fixed after bias check 0, "weld": each hand-off's own): the
   module put at u = (x 0, z -4 mm) from the episode's own belief (x at u less the hand-off's
   own weld gap, which the reset's settle returns), the belief model I's, the
   intended place (the episode's belief plus u, y 0);
3. C2 (section 2): the belief as place v2 is handed it, x clipped to its pool's range
   (control/cell_actors.PolicyPlace.clamp_belief with PlaceClamp "x+zo"), z clipped in its
   observation only (`input_clamp`, the env's obs_z_range), the release interlock reading the
   unclipped z;
4. the env reset on the same seed with that episode, then the final checkpoint's deterministic
   policy to the episode's end (evaluation/cell_place.run_policy), judged by the env's rule.
`realized_mm` is the module's true place in the TCP frame after the reset less the episode's
own belief (probes/replay_bias_check.realized's sense: the realized u), by sign in the reading.

**The real probe** (no --rehearsal): seed0 782000, n 100, the final checkpoint, refused unless
the pre-registration at HEAD is APPROVED (v44_sets.prereg_problems), the run was trained with
the Zo input clamp (its env config's `obs_z_clamp_pool`: place v2) and the output is new. **A
rehearsal** (--rehearsal; at any banner): a THROWAWAY seed0 (none of its reset seeds reserved by
v44_seeds), n at most 100, any place run (a v4.2 place stands in: its own pool's ranges), the
record marked "rehearsal": true, so the gate refuses it (its seed0 is not 782000).

**A later round** (--round 2|3; tools5): the same probe on that round's fresh reset seeds
(section 3: "a later round's pilot takes fresh reset seeds from 782400-782999, committed with its
configs"), v44_seeds.place_pilot_seeds(round)["low_z"] (round 2: 782400-782499, round 3:
782700-782799), for that round's pilot run only.

**The reported probes of the same kind** (--probe; tools6; section 3: "Reported, not gating ...:
the corner x -4 / z -3 mm, 50 episodes (782100-782149); the locked place under Zo on item 2's 100
episodes"; section 8 reports both). Each record carries `"probe"` and `"reported_not_gating":
true`, which v44_gates' pilot gate refuses as item 2's record:
- `--probe corner`: the same probe on the round's corner seeds (round 1: 782100-782149, 50), the
  module moved to u = (x -4, z -3) mm, place v2 under C2;
- `--probe locked_zo --locked run:runs/cell_place_r2_seed<s>@final`: item 2's 100 episodes (the
  same reset seeds, the same draw by the pilot run's env, the same moved hand-off), run by the
  LOCKED v4.2 place seed s with the Zo input clamp and x as v4.2 (control/cell_actors.
  ZoBaselinePlace: z clipped in its observation only, to its own pool's range; the release
  interlock unclipped), in its own env for evaluation. On a real run its bytes must be
  configs/cell_locks.yaml's (v44_place.v42_lock_problems). Which locked seeds run is the
  caller's (scripts/run_place_v2_reported_probes.py runs all three by default: the text says
  "the locked place"; R2 read all three).

  python probes/place_v2_low_z.py runs/cell_place_v2_r1_pilot_seed0 --out <low_z.json>
  python probes/place_v2_low_z.py runs/cell_place_v2_r2_pilot_seed0 --round 2 --out <low_z.json>
  python probes/place_v2_low_z.py runs/cell_place_v2_r1_pilot_seed0 --probe corner --out <json>
  python probes/place_v2_low_z.py runs/cell_place_v2_r1_pilot_seed0 --probe locked_zo \\
      --locked run:runs/cell_place_r2_seed0@final --out <json>
  python probes/place_v2_low_z.py runs/cell_place_r2_seed0 --rehearsal --seed0 <s> --n 5 \\
      --out <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))

from polypanda.evaluation import v44_seeds  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402

# section 3, item 2 (v44_gates.LOW_Z and its meta: the reader checks every one)
SEED0, N = 782000, 100
OWN = (782000, 782099)                   # v44_seeds: "v4.4 place v2 pilot" (782000-782149)
Z_MM, X_MM = -4.0, 0.0
PAD_CORRECTION_MM = "weld"               # section 2's, fixed after bias check 0 (v44_gates')
WHICH = "final"
CLAMP = "x+zo"                           # C2
BELIEF_MODEL = "I"
KEEP = ("success", "failure", "seated", "released", "hand_up", "time_s", "steps", "peak_force",
        "knocked")
# the probes of this kind (section 3): item 2 (gating) and two reported ones (tools6). `seeds`:
# the round's v44_seeds.place_pilot_seeds key; locked_zo reruns item 2's own episodes.
PROBES = {
    "low_z": {"x_mm": X_MM, "z_mm": Z_MM, "seeds": "low_z", "n": N, "gating": True},
    "corner": {"x_mm": -4.0, "z_mm": -3.0, "seeds": "corner", "n": 50, "gating": False},
    "locked_zo": {"x_mm": X_MM, "z_mm": Z_MM, "seeds": "low_z", "n": N, "gating": False},
}


# --- no simulation (tests/test_place_v2_low_z.py) -----------------------------------------------
def round_seed0(rnd: int = 1, probe: str = "low_z") -> int:
    """The real probe's first reset seed in place v2's round `rnd` (round 1: section 3's 782000;
    a later round: its fresh seeds, v44_seeds.place_pilot_seeds); the corner's on its own seeds
    (round 1: 782100), the locked place under Zo on item 2's."""
    p = PROBES[probe]
    lo, hi = v44_seeds.place_pilot_seeds(rnd)[p["seeds"]]
    assert hi - lo + 1 == p["n"]
    return lo


def seed_problems(seed0: int, n: int, rehearsal: bool, rnd: int = 1,
                  probe: str = "low_z") -> list[str]:
    full = PROBES[probe]["n"]
    if not 0 < n <= full:
        return [f"n {n}: 1-{full}"]
    seeds = range(seed0, seed0 + n)
    if not rehearsal:
        want = round_seed0(rnd, probe)
        if (seed0, n) != (want, full):
            what = "probe" if probe == "low_z" else f"{probe} probe"
            return [f"round {rnd}'s real {what} runs reset seeds {want}-{want + full - 1} "
                    f"(section 3), not {seed0}-{seed0 + n - 1}"]
        return []
    try:
        v44_seeds.check_seeds(seeds)
    except ValueError as e:
        return [f"{e} (a rehearsal's seeds must all be free)"]
    return []


def meta(seed0: int, n: int, rehearsal: bool, run: str, extra: dict | None = None,
         probe: str = "low_z") -> dict:
    """The record's parameters, as v44_gates.read_pilot checks them for the low-z probe (a
    reported probe adds `probe` and `reported_not_gating`, which the gate refuses as item 2)."""
    p = PROBES[probe]
    m = {"seed0": seed0, "n": n, "which": WHICH, "deterministic": True, "z_mm": p["z_mm"],
         "x_mm": p["x_mm"], "pad_correction_mm": PAD_CORRECTION_MM,
         "belief_model": BELIEF_MODEL, "clamp": CLAMP, "run": run}
    if not p["gating"]:
        m |= {"probe": probe, "reported_not_gating": True}
    if rehearsal:
        m |= {"rehearsal": True, "not_the_probe": f"a REHEARSAL on throwaway reset seeds "
                                                  f"{seed0}-{seed0 + n - 1}: never the pilot's "
                                                  + ("item 2" if p["gating"] else probe)}
    return {**m, **(extra or {})}


def handed_handoff(h: dict, clamp_belief, u_mm=(X_MM, Z_MM)) -> tuple[dict, dict]:
    """(the moved hand-off with model I's belief, the same as the place is handed it: C2's x
    clip by `clamp_belief`, an InHand -> InHand function). `u_mm`: (x, z) of the move (item 2's
    by default)."""
    import place_gap_replay as pgr

    from polypanda.control.sensing import InHand
    moved = pgr.moved_handoff(h, [float(u_mm[0]), 0.0, float(u_mm[1])], BELIEF_MODEL,
                              PAD_CORRECTION_MM)
    b = clamp_belief(InHand(np.asarray(moved["belief_offset"], float),
                            float(moved["belief_rib"])))
    return moved, {**moved, "belief_offset": [float(x) for x in b.offset]}


def summary(rows: list[dict]) -> dict:
    ok = sum(bool(r["success"]) for r in rows)
    fails: dict = {}
    for r in rows:
        if not r["success"]:
            fails[str(r.get("failure"))] = fails.get(str(r.get("failure")), 0) + 1
    real = np.asarray([r["realized_mm"] for r in rows], dtype=float).reshape(-1, 3)
    return {"success": f"{ok}/{len(rows)}", "failures": dict(sorted(fails.items())),
            "realized_median_mm": ([round(float(np.median(real[:, k])), 3) for k in range(3)]
                                   if len(rows) else None),
            "note": "the gate (v44_gates pilot) reads the rows; this summary decides nothing"}


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def approval_problems(prereg: str | None) -> list[str]:
    if prereg is not None:
        text = Path(prereg).read_text()
    else:
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{vs.PREREG}"],
                           capture_output=True, text=True)
        text = r.stdout if r.returncode == 0 else ""
    return vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]


# --- the simulation -------------------------------------------------------------------------------
def run(run_dir: str, seed0: int, n: int, rehearsal: bool, probe: str = "low_z",
        locked: str | None = None) -> dict:
    """The probe's episodes. Each is drawn by `run_dir`'s env for evaluation at its reset seed
    (the pilot run's own draw, as item 2's); the place that runs it is `run_dir`'s policy under
    C2, or for locked_zo the locked v4.2 place `locked` with the Zo input clamp
    (ZoBaselinePlace), in its own env for evaluation, reset on the same seed with that
    episode."""
    import torch

    from polypanda.control.cell_actors import BASELINE_ZO, PlaceClamp, PolicyPlace, make_slot
    from polypanda.control.sensing import in_hand_truth
    from polypanda.environments.cell_place import CellPlaceEnv
    from polypanda.evaluation.cell_place import run_policy
    torch.set_num_threads(1)
    p = PROBES[probe]
    u_mm = (p["x_mm"], p["z_mm"])
    spec = f"{run_dir}@{WHICH}"
    actor = PolicyPlace(spec, clamp=PlaceClamp.parse(CLAMP))
    cfg = actor.env_config()
    trained_zo = getattr(cfg, "obs_z_clamp_pool", None)
    if not rehearsal and trained_zo is None:
        raise SystemExit(f"REFUSE: {run_dir} was not trained with the Zo input clamp "
                         "(obs_z_clamp_pool): not place v2")
    env = CellPlaceEnv(cfg)
    draw = env                                    # the env whose draw makes the episodes
    if probe == "locked_zo":
        place = make_slot("place", BASELINE_ZO + locked)     # ZoBaselinePlace (refuses non-locks)
        env = CellPlaceEnv(place.env_config())
    else:
        place = actor
    place.input_clamp(env)
    act = place.load_policy()
    run_p, place_p = Path(run_dir), Path(place.run_dir)
    rows, t0 = [], time.time()
    try:
        for i in range(n):
            rs = seed0 + i
            draw.reset(seed=rs)                      # the env's own draw at this reset seed
            ep = dict(draw.episode)
            own = np.asarray(ep["handoff"]["belief_offset"], dtype=float)
            moved, handed = handed_handoff(ep["handoff"], place.clamp_belief, u_mm)
            env.reset(seed=rs, options={"episode": {**ep, "handoff": handed}})
            truth = np.asarray(in_hand_truth(env.ctl, env.part).offset, dtype=float)
            out = run_policy(env, act)
            rows.append({"i": i, "reset_seed": rs, "where": ep["target"]["where"],
                         "pocket": ep["target"]["pocket"],
                         **{k: out.get(k) for k in KEEP},
                         "realized_mm": [round(1000 * float(x), 3) for x in truth - own],
                         "belief_mm": [round(1000 * float(x), 3)
                                       for x in moved["belief_offset"]],
                         "handed_mm": [round(1000 * float(x), 3)
                                       for x in handed["belief_offset"]]})
            print(json.dumps({k: rows[-1][k] for k in ("i", "where", "success", "failure",
                                                       "realized_mm")}),
                  f"{time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()
        if draw is not env:
            draw.close()
    extra = {"model_sha256": sha16(run_p / f"{WHICH}_model.zip"),
             "vecnormalize_sha256": sha16(run_p / f"{WHICH}_vecnormalize.pkl"),
             "env_config_sha256": sha16(run_p / "env_config.yaml"),
             "obs_z_clamp_pool": trained_zo,
             "obs_z_range_m": None if env.obs_z_range is None else list(env.obs_z_range),
             "clamp_pool": place.clamp.pool or place.training_pool()}
    if probe == "locked_zo":
        # the place that ran is the locked v4.2 place; `run` stays the pilot whose draw it reran
        extra |= {"place": place.name, "place_label": place.label,
                  "place_model_sha256": sha16(place_p / f"{WHICH}_model.zip"),
                  "place_vecnormalize_sha256": sha16(place_p / f"{WHICH}_vecnormalize.pkl"),
                  "place_env_config_sha256": sha16(place_p / "env_config.yaml"),
                  "clamp_x_pool_and_zo_pool": "the locked place's own training pool (v4.2's)"}
    what = {"low_z": "item 2: the low-z probe",
            "corner": "the corner (x -4 / z -3 mm; reported, not gating)",
            "locked_zo": "the locked v4.2 place under Zo on item 2's episodes (reported, not "
                         "gating)"}[probe]
    who = ("the locked v4.2 place with the Zo input clamp (ZoBaselinePlace)"
           if probe == "locked_zo" else "under C2")
    return {"what": f"v4.4 place v2 pilot, {what} (probes/place_v2_low_z.py; section 3)"
                    + (" -- REHEARSAL" if rehearsal else ""),
            "meta": meta(seed0, n, rehearsal, spec, extra, probe),
            "episode": f"the pilot run's env's own draw at reset seed seed0 + i, its hand-off "
                       f"moved (moved_handoff, model I, u = (x {u_mm[0]:g}, z {u_mm[1]:g}) mm, "
                       f"pad correction {PAD_CORRECTION_MM}), handed {who}, reset again on the same seed",
            "wall_s": round(time.time() - t0), "summary": summary(rows), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="the place run's directory (the final checkpoint is read)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--seed0", type=int, help="a rehearsal's throwaway first reset seed")
    ap.add_argument("--n", type=int, help="a rehearsal's episode count (at most 100)")
    ap.add_argument("--prereg", help="(tests) the pre-registration's text file; default HEAD's")
    ap.add_argument("--round", type=int, choices=(1, 2, 3), default=1,
                    help="place v2's round: its pilot's own reset seeds (a later round's fresh "
                         "ones from 782400-782999)")
    ap.add_argument("--probe", choices=sorted(PROBES), default="low_z",
                    help="low_z (item 2, gating; the default), corner or locked_zo (reported)")
    ap.add_argument("--locked", help="locked_zo: the locked v4.2 place, "
                                     "run:runs/cell_place_r2_seed<s>@final")
    a = ap.parse_args(argv)
    full = PROBES[a.probe]["n"]
    if a.out.exists():
        print(f"REFUSE: {a.out} exists (a probe record is written once)")
        return 2
    if (a.probe == "locked_zo") != (a.locked is not None):
        print("REFUSE: --locked is locked_zo's, and locked_zo needs it")
        return 2
    if a.rehearsal:
        if a.seed0 is None:
            print("REFUSE: a rehearsal needs its own throwaway --seed0")
            return 2
        seed0, n = a.seed0, (a.n or full)
        bad = seed_problems(seed0, n, True, probe=a.probe)
    else:
        if a.seed0 is not None or a.n is not None:
            print("REFUSE: --seed0 and --n are a rehearsal's only (section 3: round 1's "
                  "782000-782099, a later round's from v44_seeds.place_pilot_seeds)")
            return 2
        seed0, n = round_seed0(a.round, a.probe), full
        bad = seed_problems(seed0, n, False, a.round, a.probe) + approval_problems(a.prereg)
        want = f"cell_place_v2_r{a.round}_pilot_seed0"
        if (a.round > 1 or a.probe != "low_z") and Path(a.run).name != want:
            bad.append(f"round {a.round}'s {a.probe} probe spends its seeds for {want} only, "
                       f"not {Path(a.run).name}")
        if a.probe == "locked_zo":
            from polypanda.evaluation import v44_place as vp
            bad += vp.v42_lock_problems(a.locked)     # A8: the lock's bytes (configs/cell_locks)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    res = run(a.run, seed0, n, a.rehearsal, a.probe, a.locked)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"]), f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
