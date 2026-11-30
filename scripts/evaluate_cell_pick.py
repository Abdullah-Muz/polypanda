"""v4.2 pick for insertion (docs/v4_2_pick_env.md): CellPickEnv's scripted pick checked against
the fair baselines' pick, and picks judged downstream by the insertion they lead to.

  # the env's scripted pick (ScriptedPickPolicy, through the env's step loop) and the cell's own
  # pick_for from the same start, on the baselines' pick episodes i = start..start+n-1
  # (docs/v4_2_baselines.md 4.2: [20261211, i, k]), paired with the baselines' picks.json rows
  uv run python scripts/evaluate_cell_pick.py reproduce --n 60 --out <json> \
      [--baseline results/v4/v42_baselines/picks.json] [--no-limit] [--fast chosen] [--seed S]
  # (--fast: the speed-matched pick, docs/v4_2_fair_baselines.md: "chosen" or a JSON dict of
  # control/fast_scripts.FastScripts settings; --seed: another episode stream)
  # the insertion from those picks' grasps (the frozen search, the locked learned insertion)
  uv run python scripts/evaluate_cell_pick.py downstream --picks <json> --pick actor \
      --who search --k 60 --out <json>

No training, no evaluation set: the baselines' development stream only.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv, ScriptedPickPolicy
from polypanda.evaluation.cell_pick import (
    SEED_PICK,
    Downstream,
    baseline_episode,
    mcnemar,
    rate,
    run_actor,
    run_cell_script,
    summarize_picks,
)
from polypanda.evaluation.insertion import NOISE_SEED

KEYS = ("success", "failure", "held", "right_way", "steps", "time_s", "offset_mm", "along_mm",
        "across_mm", "height_mm", "tilt_deg", "rib_err_deg", "pushed_mm", "peak_force",
        "comply_steps", "grasp", "return")


def dump(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


def fast_setting(spec: str | None):
    """`--fast`: None (off), "chosen" (FastScripts()'s settings), or a JSON dict of settings."""
    from polypanda.control.fast_scripts import FastScripts
    if spec is None:
        return None
    return FastScripts() if spec == "chosen" else FastScripts(**json.loads(spec))


def reproduce(a) -> None:
    cfg = CellPickConfig()
    if a.no_limit:
        cfg = replace(cfg, speed_limit=None)
    fast = fast_setting(a.fast)
    if fast is not None:            # (v4.2: the speed-matched pick, at `fast`'s settings)
        cfg = replace(cfg, fast_scripts=True)
    env = CellPickEnv(cfg)
    act = ScriptedPickPolicy(cfg, fast=fast)
    if fast is not None:
        env.ctl.fast = fast
    base = {}
    if a.baseline and Path(a.baseline).exists():
        base = {r["i"]: r for r in json.loads(Path(a.baseline).read_text())["rows"]}
    rows, t0 = [], time.time()
    for i in range(a.start, a.start + a.n):
        ep = baseline_episode(env, i, a.seed)
        actor = {k: v for k, v in run_actor(env, ep, act, seed=i).items() if k in KEYS}
        cell = {k: v for k, v in run_cell_script(env, ep).items() if k in KEYS}
        row = {"i": i, "episode": ep, "actor": actor, "cell": cell}
        b = base.get(i)
        if b is not None:
            row["baseline"] = {"held": b["camera"]["held"], "time_s": b["camera"]["time_s"],
                               "grasp": b["camera"]["grasp"]}
            for who in ("actor", "cell"):
                if row[who]["held"] and b["camera"]["held"]:
                    d = (np.asarray(row[who]["grasp"]["rel_pos"])
                         - np.asarray(b["camera"]["grasp"]["rel_pos"])) * 1000
                    row[f"{who}_vs_baseline_mm"] = [round(float(x), 4) for x in d]
        if actor["held"] and cell["held"]:
            d = (np.asarray(actor["grasp"]["rel_pos"]) - np.asarray(cell["grasp"]["rel_pos"]))
            row["actor_vs_cell_mm"] = [round(float(x) * 1000, 4) for x in d]
        rows.append(row)
        print(i, ep["tester"], actor["success"], actor["time_s"], actor["offset_mm"],
              cell["held"], cell["time_s"], cell["offset_mm"], row.get("actor_vs_cell_mm"),
              row.get("cell_vs_baseline_mm"), f"{time.time() - t0:.0f}s", flush=True)
    summary = {"actor": summarize_picks([r["actor"] for r in rows]),
               "cell": summarize_picks([r["cell"] for r in rows])}
    for key in ("actor_vs_cell_mm", "actor_vs_baseline_mm", "cell_vs_baseline_mm"):
        ds = [np.linalg.norm(r[key]) for r in rows if key in r]
        if ds:
            summary[key + "_p50_p90_max"] = [round(float(np.percentile(ds, q)), 4)
                                             for q in (50, 90, 100)]
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": "reproduce", "speed_limit": cfg.speed_limit is not None,
                 "seed": a.seed, "fast": None if fast is None else fast.__dict__,
                 "summary": summary, "rows": rows})


def downstream(a) -> None:
    data = [r for p in a.picks for r in json.loads(Path(p).read_text())["rows"]]
    ds = Downstream(torquescale=a.torquescale)
    rows, t0 = [], time.time()
    for r in data:
        if len(rows) >= a.k:
            break
        pick = r[a.pick]
        if not pick["held"]:
            continue
        res = ds.insert(r["episode"], pick["grasp"], a.who, NOISE_SEED + r["i"])
        rows.append({"i": r["i"], "tester": r["episode"]["tester"],
                     "offset_mm": pick["offset_mm"], **res})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    n = len(rows)
    summary = {"who": a.who, "pick": a.pick, "n": n,
               "success": rate(sum(bool(x["success"]) for x in rows), n)}
    if a.pair:
        # (a baselines' insert_*.json row holds its camera pick's insertion under "camera")
        other = {x["i"]: x.get("camera", x) for x in json.loads(Path(a.pair).read_text())["rows"]}
        both = [(x, other[x["i"]]) for x in rows if x["i"] in other]
        gained = sum(bool(x["success"]) and not y["success"] for x, y in both)
        lost = sum(not x["success"] and bool(y["success"]) for x, y in both)
        summary["paired_with"] = {"file": a.pair, "n": len(both), "gained": gained,
                                  "lost": lost, "p": round(mcnemar(gained, lost), 4)}
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": "downstream", "summary": summary, "rows": rows})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reproduce")
    r.add_argument("--n", type=int, default=60)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--baseline", default="results/v4/v42_baselines/picks.json")
    r.add_argument("--no-limit", action="store_true")
    r.add_argument("--fast", help="the speed-matched pick (docs/v4_2_fair_baselines.md): "
                                  "'chosen' or a JSON dict of FastScripts settings")
    r.add_argument("--seed", type=int, default=SEED_PICK,
                   help="the episodes' stream (default the baselines' pick stream)")
    r.add_argument("--out", required=True)
    d = sub.add_parser("downstream")
    d.add_argument("--picks", nargs="+", required=True)
    d.add_argument("--pick", choices=("actor", "cell"), default="actor")
    d.add_argument("--who", choices=("search", "policy"), required=True)
    d.add_argument("--k", type=int, default=60)
    d.add_argument("--torquescale", type=float, default=5.0)
    d.add_argument("--pair", help="another downstream json, paired by episode (McNemar)")
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    reproduce(a) if a.cmd == "reproduce" else downstream(a)


if __name__ == "__main__":
    main()
