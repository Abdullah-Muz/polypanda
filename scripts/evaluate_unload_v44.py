"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 4 is the rule): an unload
(unload v2 seed s, deterministic, or the speed-matched script) on `unload_dev_v2` through **the
chain evaluator's first two stages**: the unload, then section 5's scripted presentation of every
successful hand-off, stitched as `v44_chain.ChainRunner` does (it is ChainRunner's own unload and
`ChainPresenter`, not a copy), each episode on its own presentation noise seed (`present_seed`,
drawn on the set's named key `unload_dev_v2/noise_present`, section 6). No place is run.

It writes what `v44_gates.read_unload_lock` reads as a seed's `dev` (unload v2 seed s) and
`dev_script` (the script on the same set): `rows` i = 0..199, each with the unload's outcome
(U1's rule: `success`, `failure`, every measure v4.2's unload rows keep), `grip_belief_mm` (the
belief the grip that held leaves in the cell, C2's input), and for a successful unload
`present` = {`success`, `failure`, the presentation's measures, `realized_mm`: section 2's
realized place, the module's true centre in the TCP frame at the end of the presentation}, which
probes/place_v2_replay.py replays (section 4 (b)). U1 (a) is judged on the unload alone (the
reader's); the presentations are reported (section 8: "every unload dev row's presentation
outcome and the scripted unload's on the same rows"). Each row also keeps the hand-off's true
place and twist at the unload's end (`true_mm`, `twist_deg`, as unload_present measures them),
for the presentation's outcome by z band and twist band (section 5).

The real set (not a rehearsal) needs the approved pre-registration at HEAD and the rendered
judge, whole (no --n). A rehearsal set (scripts/draw_v44_sets.py unload_dev_v2 --rehearsal) runs
at any banner, any judge, any --n; its rows carry its REHEARSAL_ name, which the reader refuses.
The one-shot unload sets are not run here.

  python scripts/evaluate_unload_v44.py eval_sets/unload_dev_v2.json \\
      --actor run:runs/cell_unload_v2_r1_seed0@final --out <dev_seed0.json>
  python scripts/evaluate_unload_v44.py eval_sets/unload_dev_v2.json --actor script \\
      --out <dev_script.json>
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

from polypanda.evaluation import v44_chain as vc  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402

UNLOAD_SET = "unload_dev_v2"
JUDGES = ("render", "proxy")
# v4.2's unload row measures (scripts/evaluate_v42_dev_scripts.UNLOAD_KEYS, tested equal)
ROW_KEYS = ("success", "failure", "held", "out", "finished", "steps", "time_s", "tester",
            "tilt_deg", "tilt_in_nest_deg", "stretch_mm", "offset_mm", "height_mm",
            "peak_force", "peak_force_held", "peak_force_ctl", "peak_ext_force",
            "peak_arm_force", "comply_steps", "grip_closes", "grasps", "missed", "lead_clips",
            "box_clips", "yaw_clips", "return")


# --- no simulation ---------------------------------------------------------------------------
def set_problems(data: dict) -> list[str]:
    """Why `data` is not `unload_dev_v2` as drawn (or a rehearsal of it): its set and kind, its
    name, its digest, its size (the real set whole) and every episode's presentation seed."""
    out = []
    if data.get("set") != UNLOAD_SET or data.get("kind") != "unload":
        return [f"set {data.get('set')!r} ({data.get('kind')}): this evaluator runs {UNLOAD_SET} "
                "only (the one-shot unload sets are not presented here)"]
    reh = bool(data.get("rehearsal"))
    if reh and data.get("name") != vs.REHEARSAL + UNLOAD_SET:
        out.append(f"a rehearsal named {data.get('name')!r}")
    if not reh and data.get("name") != UNLOAD_SET:
        out.append(f"named {data.get('name')!r}, neither {UNLOAD_SET} nor a rehearsal")
    eps = data.get("episodes") or []
    if vs.digest_of(eps) != data.get("digest"):
        out.append("the digest does not match its episodes")
    if not reh and len(eps) != vs.SETS[UNLOAD_SET].n:
        out.append(f"{len(eps)} episodes, not section 6's {vs.SETS[UNLOAD_SET].n}")
    lack = [i for i, e in enumerate(eps) if not isinstance(e.get("present_seed"), int)]
    if lack:
        out.append(f"episodes {lack[:5]} carry no presentation seed (section 6: each its own, on "
                   "a named spawn key)")
    return out


def run_problems(data: dict, a, text: str | None = None) -> list[str]:
    """Why this run may not go (empty: it may)."""
    bad = set_problems(data)
    if Path(a.out).exists():
        bad.append(f"{a.out} exists (written once)")
    if a.actor != vc.SCRIPT and not a.actor.startswith("run:"):
        bad.append(f"actor {a.actor!r}: script or run:<path>[@final]")
    if not data.get("rehearsal"):
        if a.n:
            bad.append("the real set runs whole (no --n)")
        if a.judge != "render":
            bad.append("the real set is judged by the rendered rule (section 5), not "
                       f"{a.judge!r}")
        if text is None:
            from polypanda.evaluation.v44_place import prereg_at_head
            text = prereg_at_head(ROOT)
        bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    return bad


def present_rows(rows: list[dict]) -> list[dict]:
    """The rows in unload_present.summarize's form (the unload's outcome nested; the hand-off's
    true place and twist at the unload's end)."""
    out = []
    for r in rows:
        x = {"i": r["i"], "tester": r["tester"],
             "unload": {"success": r["success"], "failure": r["failure"]}}
        if "present" in r:
            x.update(present=r["present"], true_mm=r["true_mm"], twist_deg=r["twist_deg"])
        out.append(x)
    return out


def summarize(rows: list[dict], data: dict) -> dict:
    """The set's name and digest (the reader pairs on them), U1's counts on the unload alone,
    and the presentations reported (unload_present.summarize: by kind, tester, z band, twist
    band; the realized place at the end of the presentation, p10/50/90)."""
    from polypanda.evaluation import unload_present as up
    fails: dict = {}
    for r in rows:
        if not r["success"]:
            fails[str(r["failure"])] = fails.get(str(r["failure"]), 0) + 1
    pres = up.summarize(present_rows(rows))
    shown = [r for r in rows if "present" in r]
    real = [r["present"]["realized_mm"] for r in shown if r["present"].get("realized_mm")]
    return {"set": data["name"], "set_digest": data["digest"], "n": len(rows),
            "success": sum(bool(r["success"]) for r in rows),
            "failures": len(rows) - sum(bool(r["success"]) for r in rows),
            "failure_kinds": dict(sorted(fails.items())),
            "U1_dev_reported": {"failures": len(rows) - sum(bool(r["success"]) for r in rows),
                                "max": 2, "note": "judged by v44_gates.read_unload_lock "
                                                  "(with the script's rows, McNemar)"},
            "presentation": {**{k: v for k, v in pres.items()
                                if k not in ("n", "unload_success", "unload_failures")},
                             "realized_end_x_mm_p10_50_90": up._q(v[0] for v in real),
                             "realized_end_z_mm_p10_50_90": up._q(v[2] for v in real)}}


# --- the simulation --------------------------------------------------------------------------
def episode(runner: vc.ChainRunner, i: int, ep: dict) -> dict:
    """Episode i: the chain's unload stage on the set's episode, then, for a success, its
    presentation stage on the episode's own presentation seed (ChainRunner.present)."""
    import numpy as np

    from polypanda.control.sensing import in_hand_truth
    from polypanda.evaluation.unload_present import wrap_deg
    out = runner.unload_outcome(ep)
    env = runner.uenv
    row = {"i": int(i), **{k: out.get(k) for k in ROW_KEYS}, "tester": ep["tester"],
           "grip_belief_mm": out.get("grip_belief_mm"),
           "present_seed": int(ep["present_seed"])}
    row["in_hand_mm"] = ([round(float(v) * 1000, 4) for v in env.in_hand()]
                         if out.get("held") else None)          # (v4.2's measure)
    if out["success"]:
        gb, rib = env.grip_belief, env.grip_rib
        if gb is None or rib is None:
            raise RuntimeError(f"episode {i}: a held unload left no grip belief")
        t = in_hand_truth(env.ctl, env.part)
        row["true_mm"] = [round(1000 * float(x), 3) for x in t.offset]
        row["twist_deg"] = round(wrap_deg(t.rib - rib), 3)
        row["belief_mm"] = [round(1000 * float(x), 3) for x in np.asarray(gb)]
        row["present"], _ = runner.present(ep["tester"], gb, rib, int(ep["present_seed"]))
    return row


def evaluate(runner: vc.ChainRunner, eps: list[dict], log=None, part: str | None = None
             ) -> list[dict]:
    rows, t0 = [], time.time()
    for i, ep in enumerate(eps):
        rows.append(episode(runner, i, ep))
        r = rows[-1]
        if log:
            log(f"{i} {r['tester']} unload {r['success']} {r['failure']} present "
                f"{(r.get('present') or {}).get('success')} "
                f"{(r.get('present') or {}).get('failure')} {time.time() - t0:.0f}s")
        if part and (i + 1) % 25 == 0:
            Path(part).write_text(json.dumps({"rows": rows}))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set", help="unload_dev_v2's file (or a rehearsal's)")
    ap.add_argument("--actor", required=True, help="script, or run:<path>[@final] (unload v2)")
    ap.add_argument("--judge", choices=JUDGES, default="render",
                    help="the presentation's judge (the real set: render)")
    ap.add_argument("--n", type=int, default=0, help="a rehearsal's first n episodes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.actor != vc.SCRIPT and not a.actor.startswith("run:"):
        a.actor = "run:" + a.actor
    data = json.loads(Path(a.set).read_text())
    bad = run_problems(data, a)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    t0 = time.time()
    runner = vc.ChainRunner(vc.ChainActors(a.actor, vc.SCRIPT), present_judge=a.judge)
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    try:
        rows = evaluate(runner, eps, log=lambda s: print(s, flush=True), part=a.out + ".part")
    finally:
        runner.close()
    rec = {k: v for k, v in runner.record.items() if k != "place"}
    res = {"what": f"unload {a.actor} on {data['name']} ({data['digest']}) through the chain "
                   "evaluator's first two stages: the unload, then section 5's scripted "
                   "presentation (scripts/evaluate_unload_v44.py)",
           "git": git_head(), "actor": {"spec": a.actor, "kind": vc.unload_kind(a.actor),
                                        "deterministic": True, **rec},
           "judge": a.judge, "wall_s": round(time.time() - t0),
           **({"rehearsal": True, "not_the_set": data.get("not_the_set")}
              if data.get("rehearsal") else {}),
           "summary": summarize(rows, data), "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    Path(a.out + ".part").unlink(missing_ok=True)
    s = res["summary"]
    print(f"{s['success']}/{s['n']} unloaded; presented {s['presentation']['presented']}, "
          f"failed {s['presentation']['present_failed']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
