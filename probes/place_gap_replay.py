"""v4.2 cell, the place-gap rule (docs/v4_2_cell.md section 10, check 7's deferred (b)): the
locked learned place on its DEVELOPMENT set with the module's place in the hand taken from a
learned unload's development evaluation.

Written and committed before any unload development number existed; the rule (the trigger and
what follows it) is section 10's, not this script's.

Only `place_dev_v1` (through evaluate_v42_dev_scripts.load_dev, which refuses the final and
stretch sets), and only an unload evaluation on `unload_dev_v1` (`unload_offsets` refuses any
other). Every episode as the set gives it (its target, neighbours, tray, hand-off and noise
seed), but for the module's place in the hand: moved, with the grasp weld, so that its true
centre in the TCP frame is the cell's belief plus the offset `u` a successful unload left
(`in_hand_mm`: x along the pads, z along the fingers; y, the fingers' closing axis, is left as
the hand-off has it: the fingers centre it and the cell's grasp model takes it as centred; the
tilt is not replayed: U1 holds it under 2 degrees). Two belief models (the cell's belief after a
learned unload is section 10.1's open point):

  E  the error: the cell's belief stays the set's (the scripted chain's), so the module is
     off by `u` from where the place is told it is (check 7's case);
  I  the input: the cell's belief is the module's true place (y centred, as the grasp model
     has it), so the place is told the offset in its in-hand input, beyond its training range.

The unload seed s pairs with the place seed s (the v4.2 cell of seed s chains them). Episode i
of the 312 takes offset `assign(...)[i]`: a fixed permutation of the unload seed's successful
episodes, repeated. The script place runs the same episodes with the same offsets, in the
script's own development env (as results/v4/v42_sets/place_dev.json).

  check  the plumbing: the first --n episodes as they are (no offset), the locked place of
         --seed and the script, must give their committed development rows exactly
  run    the replay: --actor policy|script, --seed (the pairing), --model E|I, --unload the
         unload seed's development JSON
  judge  section 10.3's trigger, per seed and model, from the runs in --runs

  uv run python probes/place_gap_replay.py check --seed 0 --n 40 --out <json>
  uv run python probes/place_gap_replay.py run --actor policy --seed 0 --model E \\
      --unload <dev_seed0.json> --out <dir>/policy_seed0_E.json
  uv run python probes/place_gap_replay.py judge --runs <dir> --out <dir>/judge.json

v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered, every default v4.2's exactly):
  --pad-correction-mm c  (run) the module is put at u + c along x (the pads), so that after the
         reset's settle it sits at about u (the replay leaves it about +0.8 mm along x from where
         it is put: docs/future_place_tolerance.md 4.1); default 0: v4.2's replay. Model I's
         belief is the intended place (the set's belief plus u), not where the module is put.
         c "weld" (v4.4, after bias check 0): the hand-off's own correction, its module's place
         less its weld's along x (`pad_correction_m`): the module settles where the weld holds
         it, and the pool's hand-offs hold it about +0.87 mm from rel_pos (the usual ones) or
         about +0.08 mm (the flipped ones, presented the other way round), so no constant fits.
  --clamp-axes x|z|xz|none, --clamp-pool <pool>  (run, model C) the belief's axes clipped and
         the pool whose min/max per axis is the range; default x and CLAMP_POOL: section 13's.
         probes/replay_bias_check.py measures the realized offset (no place run).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RUN = "runs/cell_place_r2_seed{seed}@final"
POLICY_DEV = ROOT / "results" / "v4" / "v42_place_r2" / "seed{seed}_final_place_dev.json"
SCRIPT_DEV = ROOT / "results" / "v4" / "v42_sets" / "place_dev.json"
SEEDS = (0, 1, 2)
MODELS = ("E", "I")         # section 10's belief models (the rule's)
# section 13 (2026-12-10, pre-registered at 3735d6f): model C, model I's belief with its x (along
# the pads) clamped, for the learned place only, to the locked place's training pool's min/max
CLAMP_POOL = "data/handoff/cell_place_handoffs_train_v2.json"     # sha256 8db7647748ae341e
CLAMP_X = (-0.00011415107608961382, 0.00013503417952182177)       # m
ALL_MODELS = (*MODELS, "C")
# v4.4 plumbing (docs/v4_4_code_notes.md): the pad-axis (x) correction of the module's put place,
# mm; 0 is v4.2's replay (the value is the caller's, from the CLI, never this constant)
PAD_CORRECTION_MM = 0.0
# v4.4 (bias check 0, 2026-12-22): the correction "weld", each hand-off's own (`pad_correction_m`)
WELD = "weld"
AXES ={"x": 0, "z": 2}           # the belief's clampable axes (y: the closing axis, centred)
ASSIGN_SEED = 20261209
LOSS_MIN = 4             # section 10.3, T1: a net loss of 4 of 312 (over 1 %)
ALPHA = 0.05             # section 10.3, T2: exact McNemar
SAME = ("success", "failure", "time_s", "steps", "peak_force")   # what `check` compares
KEEP = ("success", "failure", "seated", "released", "hand_up", "time_s", "steps", "peak_force",
        "knocked")


# --- the parts with no simulation (tests/test_place_gap_replay.py) ----------------------------
def unload_offsets(data: dict) -> np.ndarray:
    """The successful unloads' `in_hand_mm` ([x, y, z] mm, the TCP frame) of an unload
    development evaluation (scripts/evaluate_unload_policy_dev.py's JSON, its `rows`)."""
    import re
    what = str(data.get("what", ""))
    # the sets it names (unload_<name>_v<k>) must be exactly the development set. (2026-12-10:
    # before, any "final" in `what` refused it, and so the checkpoint's own name, "@final".)
    sets = set(re.findall(r"\bunload_[a-z]+_v\d+\b", what))
    if sets != {"unload_dev_v1"}:
        raise ValueError(f"not an unload development evaluation: {what!r}")
    ok = [r["in_hand_mm"] for r in data["rows"]
          if r.get("success") and r.get("in_hand_mm") is not None]
    if not ok:
        raise ValueError("no successful unload with its in-hand place")
    return np.asarray(ok, dtype=float)


def assign(n_offsets: int, n_episodes: int, seed: int) -> list[int]:
    """Episode i's offset: a fixed permutation of the unload seed's successes, repeated."""
    perm = np.random.default_rng([ASSIGN_SEED, seed]).permutation(n_offsets)
    return [int(perm[i % n_offsets]) for i in range(n_episodes)]


def parse_pad_correction(s) -> float | str:
    """A pad correction as given on a command line: "weld" (WELD) or a number of mm."""
    if isinstance(s, str) and s.strip() == WELD:
        return WELD
    try:
        return float(s)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"a pad correction is {WELD!r} or mm, not {s!r}") \
            from None


def pad_correction_m(h: dict, pad_correction_mm: float | str) -> float:
    """The correction c (m, along x, the pads) by which `moved_handoff` puts the module off the
    place it is meant to settle at: a number of mm as given (0: v4.2's replay; -0.8: R2's
    constant, bias check 0), or WELD: the hand-off's own, its module's place (`rel_pos`) less its
    weld's (`weld[3:6]`, the module's centre as the grasp weld holds it; the weld's anchor must
    be the centre, as Workcell.attach sets it). The reset's settle brings the module to the weld
    along x (bias check 0: realized minus the weld's place -0.18 to +0.06 mm, median -0.05), and
    the pool's hand-offs hold it off rel_pos by +0.72 to +0.94 mm (p10-p90; the 497 presented
    with the wrist turned +90 deg) or -0.01 to +0.14 mm (the 103 flipped ones, turned -90 deg):
    no one constant puts both at u. `moved_handoff` moves the module and the weld together, so a
    moved hand-off's own WELD correction is its base's."""
    if isinstance(pad_correction_mm, str):
        if pad_correction_mm != WELD:
            raise ValueError(f"pad correction {pad_correction_mm!r}: {WELD!r} or mm")
        weld = [float(x) for x in h["weld"]]
        if any(abs(a) > 1e-12 for a in weld[:3]):
            raise ValueError(f"hand-off {h.get('i')}: its weld's anchor {weld[:3]} is not the "
                             "module's centre: the weld's relpos is not the module's held place")
        return float(h["rel_pos"][0]) - weld[3]
    return float(pad_correction_mm) / 1000.0


def moved_handoff(h: dict, u_mm, model: str, pad_correction_mm: float | str = PAD_CORRECTION_MM,
                  clamp_ranges: dict | None = None) -> dict:
    """The hand-off `h` (as the place env stores one) with the module moved in the hand so that
    its true centre (TCP frame) is the belief plus `u_mm` along x and z (y kept), the weld moved
    with it; model "E" keeps the belief, "I" makes it the module's new place (y 0), "C" (section
    13) is I with the belief's x clamped to CLAMP_X (`clamped`; `clamp_ranges`: other axes and
    ranges, v4.4 plumbing).

    `pad_correction_mm` (v4.4 plumbing, default 0: v4.2's replay exactly): the module is put at
    u + c along x (so that it settles at about u); model I's belief stays the intended place,
    the belief plus u (y 0), not the put place. c is `pad_correction_m`'s: a constant (mm), or
    WELD, the hand-off's own (the weld is then put at the belief plus u along x: where the
    settle brings the module)."""
    from polypanda.simulation.panda import TCP_OFFSET
    if model not in ALL_MODELS:
        raise ValueError(f"model {model!r}: one of {ALL_MODELS}")
    if model == "C":
        return clamped(moved_handoff(h, u_mm, "I", pad_correction_mm), clamp_ranges)
    h = copy.deepcopy(h)
    u = np.asarray(u_mm, dtype=float) / 1000.0
    c = pad_correction_m(h, pad_correction_mm)
    rel = np.asarray(h["rel_pos"], dtype=float)
    truth = rel - [0.0, 0.0, TCP_OFFSET]
    belief = np.asarray(h["belief_offset"], dtype=float)
    delta = np.zeros(3)
    for k in (0, 2):
        put = u[k] + c if (k == 0 and c != 0.0) else u[k]
        delta[k] = belief[k] + put - truth[k]
    h["rel_pos"] = [float(x) for x in rel + delta]
    weld = list(h["weld"])
    weld[3:6] = [float(weld[3 + k] + delta[k]) for k in range(3)]
    h["weld"] = weld
    if model == "I":
        new = truth + delta
        if c != 0.0:
            new[0] -= c                 # (the intended place: the belief plus u)
        h["belief_offset"] = [float(new[0]), 0.0, float(new[2])]
    return h


def clamped(h: dict, ranges: dict | None = None) -> dict:
    """Section 13's clamp: the hand-off with its belief's x (along the pads) clipped to CLAMP_X;
    everything else (the module, the weld, the belief's y and z, its rib) as it is. Inside the
    range, the identity. `ranges` (v4.4 plumbing): {axis index: (lo, hi) m} instead, e.g.
    `clamp_ranges("xz", pool)`; {} clips nothing; None is section 13's {0: CLAMP_X}."""
    if ranges is None:
        ranges = {0: CLAMP_X}
    h = copy.deepcopy(h)
    b = [float(x) for x in h["belief_offset"]]
    for k, (lo, hi) in sorted(ranges.items()):
        b[k] = float(np.clip(b[k], lo, hi))
    h["belief_offset"] = b
    return h


def clamp_ranges(axes: str = "x", pool: str = CLAMP_POOL) -> dict:
    """{axis index: (lo, hi)} for `clamped`: the belief's axes in `axes` ("x", "z", "xz" or
    "none") clipped to `pool`'s min/max on each (control/cell_actors.place_clamp_range). The
    default ("x", CLAMP_POOL) is section 13's, CLAMP_X itself."""
    if axes == "none":
        return {}
    if not axes or set(axes) - set(AXES) or len(set(axes)) != len(axes):
        raise ValueError(f"clamp axes {axes!r}: x, z, xz or none")
    if axes == "x" and pool == CLAMP_POOL:
        return {0: CLAMP_X}
    from polypanda.control.cell_actors import place_clamp_range
    return {AXES[a]: place_clamp_range(pool, AXES[a]) for a in sorted(axes)}


def clamp_unused(actor: str, model: str, axes: str = "x", pool: str = CLAMP_POOL) -> str | None:
    """Why a clamp option other than the default would have no effect (v4.4 plumbing: `run`
    refuses it rather than ignore it), or None: the clamp is only on the learned place's input
    under model C."""
    if (axes, pool) == ("x", CLAMP_POOL):
        return None
    if handoff_model(actor, model) != "C":
        return (f"--clamp-axes/--clamp-pool have no effect for the {actor} under model {model}: "
                "the clamp is the learned place's input under model C only")
    return None


def handoff_model(actor: str, model: str) -> str:
    """The model the actor's hand-off is built by: the clamp is on the learned place's input
    only, so the script under C is handed model I's (the cell's own) belief."""
    return "I" if (model == "C" and actor == "script") else model


def mcnemar_exact(b: int, c: int) -> float:
    from evaluate_place_policy_dev import mcnemar_exact as m
    return m(b, c)


def discordant(a: list[dict], b: list[dict]) -> tuple[int, int]:
    """(failed in `a` only, failed in `b` only), episode by episode."""
    if [r["i"] for r in a] != [r["i"] for r in b]:
        raise ValueError("not the same episodes")
    only_a = sum(not x["success"] and y["success"] for x, y in zip(a, b, strict=True))
    only_b = sum(x["success"] and not y["success"] for x, y in zip(a, b, strict=True))
    return only_a, only_b


def judge_seed(ref_policy: list[dict], ref_script: list[dict], policy: list[dict],
               script: list[dict]) -> dict:
    """Section 10.3 for one paired seed under one belief model: T1, the policy's net loss
    against itself on the same episodes as the set gives them (at least LOSS_MIN); T2, the
    policy significantly worse than the script under the same offsets, where it is not already
    so on the set as it is."""
    lost, won = discordant(policy, ref_policy)
    b, c = discordant(policy, script)
    rb, rc = discordant(ref_policy, ref_script)
    p, rp = mcnemar_exact(b, c), mcnemar_exact(rb, rc)
    already = rp < ALPHA and rb > rc
    t1 = lost - won >= LOSS_MIN
    t2 = p < ALPHA and b > c and not already
    s_lost, s_won = discordant(script, ref_script)
    n = len(policy)
    return {"n": n, "policy_success": sum(bool(r["success"]) for r in policy),
            "reference_success": sum(bool(r["success"]) for r in ref_policy),
            "lost": lost, "won": won, "net_loss": lost - won, "T1": t1,
            "vs_script": {"only_policy": b, "only_script": c, "p": round(p, 4)},
            "reference_vs_script": {"only_policy": rb, "only_script": rc, "p": round(rp, 4)},
            "T2_already_significant": already, "T2": t2,
            "script_success": sum(bool(r["success"]) for r in script),
            "script_net_loss": s_lost - s_won, "fires": bool(t1 or t2)}


def judge(runs: Path, refs: dict, seeds=SEEDS, models=MODELS) -> dict:
    """Every seed (of `seeds`; 2026-12-10: seeds 0 and 1 are judged before seed 2's unload
    evaluation exists, the rule per seed unchanged) and model (of `models`: section 10's E and I;
    section 13's C alone, by the same rule) from the run files in `runs`
    ({actor}_seed{s}_{model}.json) and the committed references (`refs[(actor, s)]`: rows);
    fires if any seed judged fires under any model."""
    out: dict = {"rule": "docs/v4_2_cell.md section 10.3", "loss_min": LOSS_MIN,
                 "alpha": ALPHA, "judged_seeds": list(seeds), "models": list(models),
                 "seeds": {}}
    for s in seeds:
        for m in models:
            pol = json.loads((runs / f"policy_seed{s}_{m}.json").read_text())
            scr = json.loads((runs / f"script_seed{s}_{m}.json").read_text())
            if pol["unload_digest"] != scr["unload_digest"]:
                raise ValueError(f"seed {s} {m}: the policy and the script ran other offsets")
            out["seeds"][f"seed{s}_{m}"] = judge_seed(refs[("policy", s)], refs[("script", s)],
                                                      pol["rows"], scr["rows"])
    out["fires"] = any(v["fires"] for v in out["seeds"].values())
    out["fires_under"] = sorted({k.split("_")[1] for k, v in out["seeds"].items()
                                 if v["fires"]})
    return out


# --- the simulation ---------------------------------------------------------------------------
def actor_env(actor: str, seed: int):
    """(env, act) for the locked place of `seed` (its run's env for evaluation) or the script
    (its own development env, as results/v4/v42_sets/place_dev.json; act None)."""
    from dataclasses import replace

    from polypanda.environments.cell_place import CellPlaceEnv
    if actor == "policy":
        from polypanda.control import cell_actors as ca
        a = ca.PolicyPlace(RUN.format(seed=seed))
        return CellPlaceEnv(a.env_config()), a.load_policy()
    from evaluate_v42_dev_scripts import DEV
    from make_cell_place_sets import config
    return CellPlaceEnv(replace(config(DEV["place"]).for_evaluation(), fast_scripts=True)), None


def one(env, act, ep: dict) -> dict:
    from polypanda.control.sensing import in_hand_truth
    from polypanda.evaluation.cell_place import FAIR, run_policy, run_script
    env.reset(seed=ep["noise_seed"], options={"episode": ep})
    err = np.asarray(in_hand_truth(env.ctl, env.part).offset) - np.asarray(env.belief_hand.offset)
    out = run_script(env, FAIR) if act is None else run_policy(env, act)
    return {**{k: out.get(k) for k in KEEP},
            "error_mm": [round(1000 * float(x), 2) for x in err],
            "belief_mm": [round(1000 * float(x), 2) for x in env.belief_hand.offset]}


def place_dev() -> dict:
    from evaluate_v42_dev_scripts import DEV, load_dev
    return load_dev(DEV["place"])


def reference(actor: str, seed: int) -> list[dict]:
    path = SCRIPT_DEV if actor == "script" else Path(str(POLICY_DEV).format(seed=seed))
    return json.loads(path.read_text())["rows"]


def check(a) -> None:
    import torch
    torch.set_num_threads(1)
    eps = place_dev()["episodes"][: a.n]
    res: dict = {"what": "place-gap replay: the plumbing check", "n": a.n, "seed": a.seed,
                 "model": a.model}
    bad = []
    for actor in ("policy", "script"):
        env, act = actor_env(actor, a.seed)
        ref = reference(actor, a.seed)
        for i, ep in enumerate(eps):
            if a.model == "C" and handoff_model(actor, "C") == "C":
                ep = {**ep, "handoff": clamped(ep["handoff"])}   # (section 13: the identity here)
            r = one(env, act, ep)
            if any(r[k] != ref[i][k] for k in SAME):
                bad.append({"actor": actor, "i": i, "got": {k: r[k] for k in SAME},
                            "committed": {k: ref[i][k] for k in SAME}})
        env.close()
    res["mismatches"] = bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{len(bad)} mismatches in {2 * len(eps)} episodes")
    if bad:
        sys.exit(1)


def run(a) -> None:
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    raw = Path(a.unload).read_bytes()
    U = unload_offsets(json.loads(raw))
    data = place_dev()
    eps = data["episodes"]
    which = assign(len(U), len(eps), a.seed)
    env, act = actor_env(a.actor, a.seed)
    built = handoff_model(a.actor, a.model)
    default_clamp = (a.clamp_axes, a.clamp_pool) == ("x", CLAMP_POOL)
    ranges = clamp_ranges(a.clamp_axes, a.clamp_pool)
    rows, t0 = [], time.time()
    for i, ep in enumerate(eps):
        u = U[which[i]]
        e = {**ep, "handoff": moved_handoff(ep["handoff"], u, built, a.pad_correction_mm,
                                            None if default_clamp else ranges)}
        rows.append({"i": i, "where": ep["target"]["where"], "pocket": ep["target"]["pocket"],
                     "offset": which[i], "u_mm": [round(float(x), 3) for x in u],
                     **one(env, act, e)})
        if (i + 1) % 25 == 0:
            Path(a.out + ".part").write_text(json.dumps({"rows": rows}))
            print(i + 1, sum(bool(r["success"]) for r in rows), f"{time.time() - t0:.0f}s",
                  flush=True)
    env.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "what": f"place-gap replay: {a.actor} seed {a.seed}, belief model {a.model}, on "
                f"place_dev_v1 ({data['digest']})", "git": git_head(), "actor": a.actor,
        "seed": a.seed, "model": a.model, "handoff_model": built,
        **({"clamp_x_m": list(CLAMP_X), "clamp_pool": CLAMP_POOL}
           if built == "C" and default_clamp else {}),
        # (v4.4 plumbing: recorded only when not v4.2's)
        **({"clamp_axes": a.clamp_axes, "clamp_pool": a.clamp_pool,
            "clamp_ranges_m": {k: list(v) for k, v in ranges.items()}}
           if built == "C" and not default_clamp else {}),
        **({"pad_correction_mm": a.pad_correction_mm} if a.pad_correction_mm != 0.0 else {}),
        "unload": str(a.unload),
        "unload_digest": hashlib.sha256(raw).hexdigest()[:16], "n_offsets": len(U),
        "assign_seed": [ASSIGN_SEED, a.seed], "wall_s": round(time.time() - t0),
        "rows": rows}, indent=1))
    Path(a.out + ".part").unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--seed", type=int, choices=SEEDS, required=True)
    c.add_argument("--n", type=int, default=40)
    c.add_argument("--out", required=True)
    c.add_argument("--model", choices=("C",), default=None,
                   help="section 13: the clamp applied (inside the range: the identity)")
    r = sub.add_parser("run")
    r.add_argument("--actor", choices=("policy", "script"), required=True)
    r.add_argument("--seed", type=int, choices=SEEDS, required=True)
    r.add_argument("--model", choices=ALL_MODELS, required=True)
    r.add_argument("--unload", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--pad-correction-mm", type=parse_pad_correction, default=PAD_CORRECTION_MM,
                   help="v4.4 plumbing: put the module at u + this along x (mm, or 'weld': the "
                        "hand-off's own; default 0: v4.2)")
    r.add_argument("--clamp-axes", choices=("x", "z", "xz", "none"), default="x",
                   help="v4.4 plumbing, model C: the belief's axes clipped (default x: v4.2)")
    r.add_argument("--clamp-pool", default=CLAMP_POOL,
                   help="v4.4 plumbing, model C: the pool whose min/max is the range")
    j = sub.add_parser("judge")
    j.add_argument("--runs", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True)
    j.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    j.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(MODELS))
    a = p.parse_args()
    if a.cmd == "check":
        check(a)
    elif a.cmd == "run":
        if Path(a.out).exists():
            p.error(f"{a.out} exists: a replay runs once")
        why = clamp_unused(a.actor, a.model, a.clamp_axes, a.clamp_pool)
        if why:
            p.error(why)
        run(a)
    else:
        refs = {(actor, s): reference(actor, s) for actor in ("policy", "script")
                for s in a.seeds}
        res = judge(a.runs, refs, tuple(sorted(set(a.seeds))),
                    tuple(m for m in ALL_MODELS if m in a.models))
        if a.out.exists():
            p.error(f"{a.out} exists")
        a.out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
