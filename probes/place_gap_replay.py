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

2026-12-11 (the user; docs/v4_2_r3_post.md section 6): model Cb, round 3's deciding model. The
module is moved exactly as under E, I and C (true centre = the set's belief plus `in_hand_mm`),
and the learned place is handed the cell's belief from the unload's GRIP (`grip_belief_mm`: the
set's belief plus it, along x and z; y 0), its x clamped as under C. The script place is handed
the same belief unclamped (hand-off model "Ib"). Rows without `grip_belief_mm` are refused for
Cb. E, I and C are unchanged, byte for byte. Also: `run --unload-probe` takes the unload's
training-stream probe files (probes/ur2_pilot_reading.py's output, the policy's rows) instead of
a development evaluation, for a diagnostic reading only (never an evaluation set); `recheck`
re-runs a committed run's first episodes and compares its rows exactly.

  uv run python probes/place_gap_replay.py check --seed 0 --n 40 --out <json>
  uv run python probes/place_gap_replay.py run --actor policy --seed 0 --model E \\
      --unload <dev_seed0.json> --out <dir>/policy_seed0_E.json
  uv run python probes/place_gap_replay.py judge --runs <dir> --out <dir>/judge.json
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
# 2026-12-11: model Cb (the module as under C, the place's input from the grip's belief) and the
# script's unclamped counterpart Ib (a hand-off model only, never a run's --model)
BELIEF_MODELS = ("Cb",)
RUN_MODELS = (*ALL_MODELS, *BELIEF_MODELS)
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


def unload_beliefs(data: dict, key: str = "rows") -> np.ndarray:
    """The cell's grip belief (`grip_belief_mm`, [x, y, z] mm) of exactly the rows
    `unload_offsets` takes, in the same order; refuses rows without it (model Cb needs it)."""
    ok = [r for r in data[key] if r.get("success") and r.get("in_hand_mm") is not None]
    lack = [r.get("i") for r in ok if r.get("grip_belief_mm") is None]
    if lack:
        raise ValueError(f"model Cb needs grip_belief_mm: {len(lack)} of {len(ok)} successful "
                         f"rows lack it (e.g. episodes {lack[:5]})")
    return np.asarray([r["grip_belief_mm"] for r in ok], dtype=float)


def probe_offsets(datas: list[dict]) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """A diagnostic's offsets from the unload's TRAINING-STREAM probes (ur2_pilot_reading.py's
    output; its policy's rows), concatenated in the order given: (in_hand_mm, grip_belief_mm or
    None if any row lacks it, the source of each). Refuses anything that names a set."""
    import re
    U, B, src = [], [], []
    for d in datas:
        what = str(d.get("what", ""))
        if ("training-stream" not in what or "(not an evaluation set)" not in what
                or re.findall(r"\bunload_[a-z]+_v\d+\b", what) or "policy_rows" not in d):
            raise ValueError(f"not an unload training-stream probe: {what!r}")
        ok = [r for r in d["policy_rows"] if r.get("success") and r.get("in_hand_mm") is not None]
        U += [r["in_hand_mm"] for r in ok]
        B += [r.get("grip_belief_mm") for r in ok]
        s = d.get("summary", {})
        src += [f"{s.get('seed0')}/{s.get('tester') or 'all'}"] * len(ok)
    if not U:
        raise ValueError("no successful unload with its in-hand place")
    beliefs = None if any(b is None for b in B) else np.asarray(B, dtype=float)
    return np.asarray(U, dtype=float), beliefs, src


def assign(n_offsets: int, n_episodes: int, seed: int) -> list[int]:
    """Episode i's offset: a fixed permutation of the unload seed's successes, repeated."""
    perm = np.random.default_rng([ASSIGN_SEED, seed]).permutation(n_offsets)
    return [int(perm[i % n_offsets]) for i in range(n_episodes)]


def moved_handoff(h: dict, u_mm, model: str, b_mm=None) -> dict:
    """The hand-off `h` (as the place env stores one) with the module moved in the hand so that
    its true centre (TCP frame) is the belief plus `u_mm` along x and z (y kept), the weld moved
    with it; model "E" keeps the belief, "I" makes it the module's new place (y 0), "C" (section
    13) is I with the belief's x clamped to CLAMP_X (`clamped`). 2026-12-11: "Ib" moves the
    module as I does but makes the belief the set's belief plus the grip's belief `b_mm` (x, z;
    y 0); "Cb" is Ib with the belief's x clamped."""
    if model in ("Ib", "Cb"):
        if b_mm is None:
            raise ValueError(f"model {model} needs the grip's belief (grip_belief_mm)")
        m = moved_handoff(h, u_mm, "I")
        b = np.asarray(h["belief_offset"], dtype=float) + np.asarray(b_mm, dtype=float) / 1000.0
        m["belief_offset"] = [float(b[0]), 0.0, float(b[2])]
        return clamped(m) if model == "Cb" else m
    from polypanda.simulation.panda import TCP_OFFSET
    if model not in ALL_MODELS:
        raise ValueError(f"model {model!r}: one of {ALL_MODELS}")
    if model == "C":
        return clamped(moved_handoff(h, u_mm, "I"))
    h = copy.deepcopy(h)
    u = np.asarray(u_mm, dtype=float) / 1000.0
    rel = np.asarray(h["rel_pos"], dtype=float)
    truth = rel - [0.0, 0.0, TCP_OFFSET]
    belief = np.asarray(h["belief_offset"], dtype=float)
    delta = np.zeros(3)
    for k in (0, 2):
        delta[k] = belief[k] + u[k] - truth[k]
    h["rel_pos"] = [float(x) for x in rel + delta]
    weld = list(h["weld"])
    weld[3:6] = [float(weld[3 + k] + delta[k]) for k in range(3)]
    h["weld"] = weld
    if model == "I":
        new = truth + delta
        h["belief_offset"] = [float(new[0]), 0.0, float(new[2])]
    return h


def clamped(h: dict) -> dict:
    """Section 13's clamp: the hand-off with its belief's x (along the pads) clipped to CLAMP_X;
    everything else (the module, the weld, the belief's y and z, its rib) as it is. Inside the
    range, the identity."""
    h = copy.deepcopy(h)
    b = [float(x) for x in h["belief_offset"]]
    b[0] = float(np.clip(b[0], *CLAMP_X))
    h["belief_offset"] = b
    return h


def handoff_model(actor: str, model: str) -> str:
    """The model the actor's hand-off is built by: the clamp is on the learned place's input
    only, so the script under C is handed model I's (the cell's own) belief, and under Cb model
    Ib's (the grip's belief, unclamped)."""
    if model == "Cb" and actor == "script":
        return "Ib"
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


def offsets(unload, probe: bool, model: str):
    """A run's inputs: (the raw bytes digested, in_hand_mm U, grip_belief_mm B or None, each
    offset's source or None, the run's `unload` field). A development evaluation (`--unload`)
    or, for a diagnostic, training-stream probes (`--unload-probe`)."""
    if probe:
        raws = [Path(p).read_bytes() for p in unload]
        U, B, src = probe_offsets([json.loads(r) for r in raws])
        if model in BELIEF_MODELS and B is None:
            raise ValueError("model Cb needs grip_belief_mm in every successful probe row")
        return b"".join(raws), U, (B if model in BELIEF_MODELS else None), src, \
            [str(p) for p in unload]
    raw = Path(unload).read_bytes()
    data = json.loads(raw)
    U = unload_offsets(data)
    B = unload_beliefs(data) if model in BELIEF_MODELS else None
    return raw, U, B, None, str(unload)


def replay_row(env, act, ep: dict, i: int, k: int, U, B, src, built: str) -> dict:
    """Episode `ep` (the i-th) with offset k: its row, as `run` writes it."""
    u = U[k]
    if B is None:
        e = {**ep, "handoff": moved_handoff(ep["handoff"], u, built)}
    else:
        e = {**ep, "handoff": moved_handoff(ep["handoff"], u, built, B[k])}
    extra = {} if B is None else {"b_mm": [round(float(x), 3) for x in B[k]]}
    if src is not None:
        extra["source"] = src[k]
    return {"i": i, "where": ep["target"]["where"], "pocket": ep["target"]["pocket"],
            "offset": k, "u_mm": [round(float(x), 3) for x in u], **extra, **one(env, act, e)}


def recheck(a) -> None:
    """A committed run's first --n episodes again, from its own recorded inputs: every row must
    be the committed one exactly (the replay unchanged for that model)."""
    import torch
    torch.set_num_threads(1)
    run_ = json.loads(Path(a.run).read_text())
    probe = isinstance(run_["unload"], list)
    raw, U, B, src, _ = offsets(run_["unload"], probe, run_["model"])
    if hashlib.sha256(raw).hexdigest()[:16] != run_["unload_digest"]:
        raise SystemExit("the run's unload input is not the file it was built from")
    built = handoff_model(run_["actor"], run_["model"])
    # (the runs of 2026-12-10 before model C, seeds 0 and 1 under E and I, record no
    # handoff_model: theirs was the model itself)
    if built != run_.get("handoff_model", run_["model"]):
        raise SystemExit(f"hand-off model {built}, the run's {run_.get('handoff_model')}")
    eps = place_dev()["episodes"]
    which = assign(len(U), len(eps), run_["seed"])
    env, act = actor_env(run_["actor"], run_["seed"])
    bad = []
    for i in range(a.n):
        r = replay_row(env, act, eps[i], i, which[i], U, B, src, built)
        if r != run_["rows"][i]:
            bad.append({"i": i, "got": r, "committed": run_["rows"][i]})
    env.close()
    print(f"{Path(a.run).name}: {len(bad)} rows differ of {a.n}")
    if bad:
        print(json.dumps(bad[:3], indent=1))
        sys.exit(1)


def run(a) -> None:
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    probe = a.unload_probe is not None
    raw, U, B, src, unload_field = offsets(a.unload_probe if probe else a.unload, probe, a.model)
    data = place_dev()
    eps = data["episodes"]
    which = assign(len(U), len(eps), a.seed)
    env, act = actor_env(a.actor, a.seed)
    built = handoff_model(a.actor, a.model)
    rows, t0 = [], time.time()
    for i, ep in enumerate(eps):
        rows.append(replay_row(env, act, ep, i, which[i], U, B, src, built))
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
        **({"clamp_x_m": list(CLAMP_X), "clamp_pool": CLAMP_POOL} if built in ("C", "Cb")
           else {}),
        **({"belief_from": "grip_belief_mm (the set's belief plus the grip's)"}
           if B is not None else {}),
        **({"unload_kind": "the unload's training-stream probes (a diagnostic; not an "
                           "evaluation set)"} if probe else {}),
        "unload": unload_field,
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
    r.add_argument("--model", choices=RUN_MODELS, required=True)
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--unload", help="the unload seed's development evaluation (JSON)")
    src.add_argument("--unload-probe", nargs="+", default=None,
                     help="(a diagnostic only) the unload's training-stream probe JSONs")
    r.add_argument("--out", required=True)
    k = sub.add_parser("recheck")
    k.add_argument("--run", required=True, help="a committed run's JSON")
    k.add_argument("--n", type=int, default=3)
    j = sub.add_parser("judge")
    j.add_argument("--runs", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True)
    j.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    j.add_argument("--models", nargs="+", choices=RUN_MODELS, default=list(MODELS))
    a = p.parse_args()
    if a.cmd == "check":
        check(a)
    elif a.cmd == "run":
        if Path(a.out).exists():
            p.error(f"{a.out} exists: a replay runs once")
        run(a)
    elif a.cmd == "recheck":
        recheck(a)
    else:
        refs = {(actor, s): reference(actor, s) for actor in ("policy", "script")
                for s in a.seeds}
        res = judge(a.runs, refs, tuple(sorted(set(a.seeds))),
                    tuple(m for m in RUN_MODELS if m in a.models))
        if a.out.exists():
            p.error(f"{a.out} exists")
        a.out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
