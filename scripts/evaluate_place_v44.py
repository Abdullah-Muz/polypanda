"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 2, 3 and 5 are the
rules): one place actor on one v4.4 place set, the rows v44_gates' `place-lock` and
`place-oneshot` readers read. The episode loop and the rows are scripts/evaluate_place_v42.py's
(each episode from its own noise seed, judged by the env: seated by the physical rule and the
tray camera's call, released, hand up, no neighbour knocked, tray force <= 50 N, within 15 s);
the actors and C2 are polypanda.evaluation.v44_place's (its docstring).

  # the runbook's step 4, per seed s (dev; the readers pair them):
  python scripts/evaluate_place_v44.py eval_sets/place_dev_v2.json \\
      --actor run:runs/cell_place_v2_r1_seed0@final --out <dev.json>
  python scripts/evaluate_place_v44.py eval_sets/place_dev_v2.json --actor script --out <..>
  python scripts/evaluate_place_v44.py eval_sets/place_dev_v2.json \\
      --actor run:runs/cell_place_r2_seed0@final --out <dev_v42.json>    # (--v42-clamp x)
  python scripts/evaluate_place_v44.py eval_sets/place_offcentre_dev_v1.json --actor ... --out
  # one-shots (section 5's order, after both locks): add --one-shot; the GO line
  # "oneshots <commit>" in ~/scratch/logs/v44/GO_V44 is required (read, never written)

Refused: a set that is not a v4.4 place set as drawn (digest, size, name, off-centre quarters);
a real set unless the pre-registration at HEAD is approved; a one-shot set without --one-shot,
without the GO line, with --n, or run twice (an existing output); the v4.2 place on
place_offcentre_dev_v1 or with a clamp other than x (section 3 fixes the comparator at
--v42-clamp x, its default); place v2 not trained with the Zo input clamp. A
rehearsal set (REHEARSAL_<set>, scripts/draw_v44_sets.py --rehearsal) runs at any banner, with
any stand-in place run; its rows carry its rehearsal name, which the readers refuse.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from polypanda.evaluation import v44_place as vp  # noqa: E402


def problems(data: dict, a) -> list[str]:
    s, reh = data["set"], bool(data.get("rehearsal"))
    bad = vp.actor_problems(vp.actor_kind(a.actor), s, a.v42_clamp)
    if Path(a.out).exists():
        bad.append(f"{a.out} exists (an evaluation is written once)")
    if s in vp.ONE_SHOT and not reh:
        if not a.one_shot:
            bad.append(f"{s} is a one-shot set: only after both locks, with --one-shot")
        if a.n:
            bad.append("a one-shot set runs whole: no --n")
    if a.one_shot and (s not in vp.ONE_SHOT or reh):
        bad.append("--one-shot names a real one-shot set only")
    if not reh:
        bad += vp.real_problems(s, a.go)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set", help="the set's file (eval_sets/<set>.json, or a rehearsal's)")
    ap.add_argument("--actor", required=True,
                    help="script | run:<path>[@final] | baseline-zo:run:<path>[@final]")
    ap.add_argument("--v42-clamp", choices=vp.V42_CLAMPS,
                    help="the locked v4.2 place's belief: x (v4.2's cell clamp, section 3; the "
                         "default for it), refused for any other actor")
    ap.add_argument("--one-shot", action="store_true")
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check; not a "
                                                     "one-shot set)")
    ap.add_argument("--go", type=Path, default=vp.GO_FILE)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        data = vp.load_set(a.set)
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    if vp.actor_kind(a.actor) == "v42" and a.v42_clamp is None:
        a.v42_clamp = vp.V42_CLAMP          # section 3: the comparator, x as v4.2's cell
    bad = problems(data, a)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    import torch
    from evaluate_v42_dev_scripts import dump, git_head
    torch.set_num_threads(1)
    stretch = bool(vs_stretch(data))
    env, act, actor, rec = vp.make_env(a.actor, stretch, a.v42_clamp,
                                       rehearsal=bool(data.get("rehearsal")))
    rec = {**rec, "spec": a.actor, "training_seed": vp.run_seed(a.actor)}
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    rows, t0 = [], time.time()
    try:
        for i, ep in enumerate(eps):
            rows.append({**vp.row_head(i, ep), **vp.run_episode(env, act, actor, ep)})
            r = rows[-1]
            print(i, r["where"], r["pocket"], r.get("part", ""), r["success"], r["failure"],
                  r["time_s"], r["peak_force"], r["handed_mm"], f"{time.time() - t0:.0f}s",
                  flush=True)
            if (i + 1) % 25 == 0:
                dump(a.out + ".part", {"rows": rows})
    finally:
        env.close()
    res = vp.output(rows, data, rec, {"git": git_head(), "set_file": str(a.set),
                                      "set_sha256": vp.sha16(a.set), "n_run": len(rows),
                                      "wall_s": round(time.time() - t0)})
    dump(a.out, res)
    Path(a.out + ".part").unlink(missing_ok=True)
    print(json.dumps({k: res["summary"][k] for k in ("set", "n", "success", "failures")}),
          f"-> {a.out}")
    return 0


def vs_stretch(data: dict) -> bool:
    from polypanda.evaluation import v44_sets as vs
    return vs.SETS[data["set"]].stretch


if __name__ == "__main__":
    sys.exit(main())
