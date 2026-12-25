"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 4 (b) is the rule, and
section 2's C2): the corrected replay of an unload v2 seed's successful `unload_dev_v2` rows, each
presented first by section 5's scripted presentation, through place v2's same seed, under C2, on
all 312 of `place_dev_v2`. It writes what v44_gates.read_unload_lock reads per seed: `check` (the
plumbing check, `check --n 40`) and the policy's and the script's replays (`replay_policy`,
`replay_script`: `model` "C2", `u_frame` "tcp", `presented` true, the same `unload_digest`, rows
i = 0..311 with `success`, `stage`, `unload_i`, `summary.set` place_dev_v2). The rule (T1, T2) is
the reader's (v44_gates.replay_fires, probes/place_gap_replay.judge_seed's arithmetic).

v4.2's probes/place_gap_replay.py, re-pointed (that file is v4.2's sets, runs and models, and
stays as it ran):
- the set: `place_dev_v2` (v44_place.load_set), not place_dev_v1;
- the unload rows: an `unload_dev_v2` evaluation through the chain evaluator's first two stages
  (v44_place.unload_handoffs): each success's presentation outcome, its realized place at the end
  of its presentation (`present.realized_mm`) and its `grip_belief_mm`;
- episode i takes the success `assign(n, 312, s)[i]` (place_gap_replay.assign: v4.2's fixed
  permutation, its seed 20261209 with s) of the n successful rows in episode order;
- **a row whose presentation failed: episode i is a failure for both place arms** (`stage`
  "present", `failure` "present:<kind>"; no place is run; the row keeps its place in the
  permutation), so T1 counts it and T2 is unchanged by it;
- the hand-off (v44_place.replay_handoff), **the TCP frame, literal** (the user, 2026-12-18; the
  only frame, `--u-frame tcp`; v4.2's "set-belief" frame, the module put relative to the set's
  own belief, is neither v4.2's Cb nor the chain's case and is gone): the set's hand-off, the
  module's true centre put at the row's realized place (x less the pad correction, "weld",
  section 2; y the set's), the cell's belief the row's grip belief (y 0), the rib the set's;
- C2: place v2 (`--place-run`, its run's env, the trained-in Zo) is handed the belief with x
  clipped to its pool's range, z clipped in its observation only, the interlock reading the
  unclipped z; the script (FAIR, fast_scripts, the set's env) is handed it unclipped
  (v44_place.make_env / handed / run_episode: exactly as scripts/evaluate_place_v44.py runs them).
- `--model` E, I, C or Cb (section 2: reported, never deciding; v44_place.model_handoff): the
  module put relative to the set's own belief as v4.2's replay did, the place told the set's
  belief (E, x not clipped), the module's place (I, x not clipped), I's clipped as C2 (C), or
  the set's belief plus the grip belief clipped as C2 (Cb); v44_gates reads only C2.
- `check`: the first --n (40) episodes as they are, place v2 under C2 and the script, must give
  their committed place_dev_v2 rows (scripts/evaluate_place_v44.py's, --policy-rows,
  --script-rows) exactly: `mismatches` [] (the reader requires it).

  python probes/place_v2_replay.py check --seed 0 --n 40 --set eval_sets/place_dev_v2.json \\
      --place-run run:runs/cell_place_v2_r1_seed0@final --policy-rows <dev.json> \\
      --script-rows <dev_script.json> --out <check_seed0.json>
  python probes/place_v2_replay.py run --actor policy|script --seed 0 [--u-frame tcp] \\
      --set eval_sets/place_dev_v2.json --place-run run:runs/cell_place_v2_r1_seed0@final \\
      --unload <unload v2 seed 0's unload_dev_v2 rows, presented> --out <replay_policy_seed0.json>

The real replay (a set that is not a rehearsal) needs the approved pre-registration at HEAD, the
place run's name ending in _seed<s> (the pairing) and the unload rows of `unload_dev_v2` itself.
A rehearsal (a REHEARSAL_place_dev_v2 set, scripts/draw_v44_sets.py --rehearsal) takes any
stand-in place run and any presented unload rows; its output carries the rehearsal's set name,
which the reader refuses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))
sys.path.insert(0, str(ROOT / "scripts"))

from polypanda.evaluation import v44_place as vp  # noqa: E402


def _pad_correction(s):
    """A pad correction: "weld" or mm (place_gap_replay.parse_pad_correction)."""
    import place_gap_replay as pgr
    return pgr.parse_pad_correction(s)


SEEDS = (0, 1, 2)


def set_and_guard(a) -> tuple[dict, list[str]]:
    data = vp.load_set(a.set)
    bad = []
    if data["set"] != vp.REPLAY_SET:
        bad.append(f"the replay runs on {vp.REPLAY_SET}, not {data['set']}")
    reh = bool(data.get("rehearsal"))
    if not reh:
        bad += vp.real_problems(data["set"])
        if vp.run_seed(a.place_run) != a.seed:
            bad.append(f"{a.place_run}: not place v2's seed {a.seed} (the pairing)")
        if vp.actor_kind(a.place_run) != "v2":
            bad.append(f"{a.place_run}: not a place v2 run")
    if Path(a.out).exists():
        bad.append(f"{a.out} exists (written once)")
    return data, bad


def check(a) -> int:
    data, bad = set_and_guard(a)
    committed = {"policy": json.loads(Path(a.policy_rows).read_text()),
                 "script": json.loads(Path(a.script_rows).read_text())}
    bad += vp.committed_problems(committed["policy"], data, a.place_run)
    bad += vp.committed_problems(committed["script"], data, None)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    import torch
    torch.set_num_threads(1)
    reh = bool(data.get("rehearsal"))
    eps = data["episodes"][: a.n]
    res: dict = {"what": f"place v2 replay: the plumbing check on {data['name']} "
                         "(probes/place_v2_replay.py)", "n": a.n, "seed": a.seed,
                 "model": vp.REPLAY_MODEL, "place_run": a.place_run,
                 "committed": {"policy": {"path": a.policy_rows, "sha256": vp.sha16(a.policy_rows)},
                               "script": {"path": a.script_rows,
                                          "sha256": vp.sha16(a.script_rows)}},
                 "set_digest": data["digest"],
                 **({"rehearsal": True} if reh else {})}
    mism = []
    for who, spec in (("policy", a.place_run), ("script", "script")):
        env, act, actor, _ = vp.make_env(spec, False, rehearsal=reh)
        try:
            got = [{"i": i, **vp.run_episode(env, act, actor, ep)} for i, ep in enumerate(eps)]
        finally:
            env.close()
        mism += [{"actor": who, **m} for m in vp.check_mismatches(got,
                                                                  committed[who]["rows"])]
    res["mismatches"] = mism
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{len(mism)} mismatches in {2 * len(eps)} episodes -> {a.out}")
    return 1 if mism else 0


def run(a) -> int:
    data, bad = set_and_guard(a)
    reh = bool(data.get("rehearsal"))
    raw = Path(a.unload).read_bytes()
    try:
        offs = vp.unload_handoffs(json.loads(raw), rehearsal=reh)
    except ValueError as e:
        bad.append(f"the unload rows: {e}")
    if not reh and a.pad_correction_mm != vp.PAD_CORRECTION_MM:
        bad.append(f"the pad correction {a.pad_correction_mm}, not section 2's "
                   f"{vp.PAD_CORRECTION_MM}")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    import place_gap_replay as pgr
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    eps = data["episodes"]
    which = pgr.assign(len(offs), len(eps), a.seed)
    # the output's folder before any physics: the partial saves go beside it
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    spec = a.place_run if a.actor == "policy" else "script"
    env, act, actor, rec = vp.make_env(spec, False, rehearsal=reh)
    rec = {**rec, "spec": spec}
    rows, t0 = [], time.time()
    try:
        for i, ep in enumerate(eps):
            off = offs[which[i]]
            head = {**vp.row_head(i, ep), "offset": which[i], "unload_i": off["unload_i"],
                    "unload_realized_mm": off["realized_mm"],
                    "grip_belief_mm": off["grip_belief_mm"]}
            if not off["present_ok"]:       # section 4 (b): a failure for both arms, not placed
                rows.append({**head, **vp.present_failed_row(off)})
                continue
            h, clip = vp.model_handoff(ep["handoff"], off, a.model,
                                       pad_correction_mm=a.pad_correction_mm)
            out = vp.run_episode(env, act, actor if clip else None, {**ep, "handoff": h})
            rows.append({**head, "stage": None if out["success"] else "place", **out})
            if (i + 1) % 25 == 0:
                Path(a.out + ".part").write_text(json.dumps({"rows": rows}))
                print(i + 1, sum(bool(r["success"]) for r in rows), f"{time.time() - t0:.0f}s",
                      flush=True)
    finally:
        env.close()
    res = vp.output(rows, data, rec, {
        "what": f"place v2 replay: {a.actor} seed {a.seed}, model {a.model}, on {data['name']} "
                f"({data['digest']}) (probes/place_v2_replay.py)",
        "git": git_head(), "actor_kind": a.actor, "seed": a.seed, "model": a.model,
        "decides": a.model == vp.REPLAY_MODEL, "x_clipped": vp.CLIPS_X[a.model],
        "pad_correction_mm": a.pad_correction_mm,
        "u_frame": a.u_frame if a.model == vp.REPLAY_MODEL else "set-belief (v4.2's, reported)",
        "presented": True,
        "n_present_failed": sum(not o["present_ok"] for o in offs),
        "place_run": a.place_run, "unload": str(a.unload),
        "unload_digest": hashlib.sha256(raw).hexdigest()[:16], "n_offsets": len(offs),
        "assign_seed": [pgr.ASSIGN_SEED, a.seed], "wall_s": round(time.time() - t0)})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    Path(a.out + ".part").unlink(missing_ok=True)
    print(json.dumps({k: res["summary"][k] for k in ("set", "n", "success", "failures")}),
          f"-> {a.out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=40)
    c.add_argument("--policy-rows", required=True, help="place v2 seed s's committed rows")
    c.add_argument("--script-rows", required=True, help="the script's committed rows")
    r = sub.add_parser("run")
    r.add_argument("--actor", choices=("policy", "script"), required=True)
    r.add_argument("--unload", required=True, help="unload v2 seed s's unload_dev_v2 rows")
    r.add_argument("--u-frame", choices=vp.U_FRAMES, default="tcp",
                   help="the TCP frame, literal (section 4 (b); the only frame)")
    r.add_argument("--pad-correction-mm", type=_pad_correction, default=vp.PAD_CORRECTION_MM,
                   help="mm, or 'weld' (each hand-off's own; section 2's, fixed after bias "
                        "check 0)")
    r.add_argument("--model", choices=vp.REPLAY_MODELS, default=vp.REPLAY_MODEL,
                   help="C2 (section 4 (b), the one that decides) or a reported model, E, I, C, "
                        "Cb (section 2; v44_place.model_handoff)")
    for q in (c, r):
        q.add_argument("--seed", type=int, choices=SEEDS, required=True)
        q.add_argument("--set", required=True, help="place_dev_v2's file (or a rehearsal's)")
        q.add_argument("--place-run", required=True, help="place v2 seed s: run:<path>@final")
        q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if not a.place_run.startswith("run:"):
        a.place_run = "run:" + a.place_run
    try:
        return check(a) if a.cmd == "check" else run(a)
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
