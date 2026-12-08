"""v4.2: the speed-matched fair scripts on the place's and the pick's DEVELOPMENT sets
(docs/v4_2_targets.md section 2: "Each script is re-measured on its skill's development set once
that set is drawn, before the skill trains").

**Development sets only.** The final and stretch sets are one-shot, run once after a lock; this
script refuses them.

  # the place: the fair scripted place (evaluation/cell_place.run_script, FAIR: the guarded
  # descent and the check-and-retry with the height-aware tray camera) inside CellPlaceEnv with
  # the speed-matched scripts (fast_scripts), on every episode of place_dev_v1, each from its own
  # hand-off and noise seed, judged by the env (seated by the physical rule and the camera's
  # call, released, hand up, no neighbour knocked, tray force <= 50 N, within 15 s)
  uv run python scripts/evaluate_v42_dev_scripts.py place --out results/v4/v42_sets/place_dev.json
  # the pick: the env's speed-matched scripted pick (ScriptedPickPolicy, the actor a learned pick
  # is paired with) and, for reference, the cell's own speed-matched pick_for from the same start,
  # on every episode of cell_pick_dev_v1; then the insertion from each held pick's grasp by the
  # locked learned insertion (insertion_ppo_r2_seed0@final, deterministic) and the frozen search,
  # the insertion's noise NOISE_SEED + the episode's index
  uv run python scripts/evaluate_v42_dev_scripts.py pick --out results/v4/v42_sets/pick_dev.json
  # the unload: the env's speed-matched scripted unload (ScriptedUnloadPolicy, the actor a learned
  # unload is paired with: docs/v4_2_targets.md 4.3, decided 2026-12-01) inside CellUnloadEnv
  # with fast_scripts, on every episode of unload_dev_v1, each from its own noise seed, judged by
  # the env's U1 rule (out and held in the carry posture, no jam, not cocked over 2 deg in the
  # hand, nest force <= 50 N at every 2 ms step, within 15 s)
  uv run python scripts/evaluate_v42_dev_scripts.py unload \\
      --out results/v4/v42_sets/unload_dev.json
  # the presentation: the env's speed-matched scripted presentation (ScriptedPresentPolicy, the
  # actor a learned presentation is paired with: docs/v4_2_targets.md 4.4, decided 2026-12-08)
  # inside CellPresentEnv with fast_scripts, judged as evaluated (the rendered rule with the
  # premise, the capture limit, the 8 s budget), on every episode of present_dev_v1, each from its
  # own hand-off and noise seed; beside it the cell's own present from the same start
  MUJOCO_GL=egl uv run python scripts/evaluate_v42_dev_scripts.py present \\
      --out results/v4/v42_sets/present_dev.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = {"place": "place_dev_v1", "pick": "cell_pick_dev_v1", "unload": "unload_dev_v1",
       "present": "present_dev_v1"}


def load_dev(name: str) -> dict:
    if name not in DEV.values():
        raise ValueError(f"{name} is not a development set: final and stretch sets run once, "
                         "after a lock")
    data = json.loads((ROOT / "eval_sets" / f"{name}.json").read_text())
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_cell_place_sets import digest_of
    if digest_of(data["episodes"]) != data["digest"]:
        raise ValueError(f"{name}: the digest does not match its episodes")
    return data


def dump(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


def q3(xs) -> list[float] | None:
    xs = [x for x in xs if x is not None]
    return [round(float(np.percentile(xs, q)), 3) for q in (50, 90, 100)] if xs else None


def git_head() -> str:
    import subprocess
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src"],
                           capture_output=True, text=True).stdout.strip()
    return out.stdout.strip() + ("+dirty-src" if dirty else "")


# --- the place ----------------------------------------------------------------------------------
def place(a) -> None:
    from make_cell_place_sets import config

    from polypanda.environments.cell_place import CellPlaceEnv
    from polypanda.evaluation.cell_pick import rate
    from polypanda.evaluation.cell_place import FAIR, run_script
    data = load_dev(DEV["place"])
    cfg = replace(config(DEV["place"]).for_evaluation(), fast_scripts=True)
    env = CellPlaceEnv(cfg)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        env.reset(seed=ep["noise_seed"], options={"episode": ep})
        out = run_script(env, FAIR)
        s = out.pop("script")
        rows.append({"i": i, "where": ep["target"]["where"], "pocket": ep["target"]["pocket"],
                     "handoff": ep["handoff"]["i"], "tester": ep["handoff"]["tester"],
                     "neighbours": len(ep["neighbours"]),
                     **{k: out.get(k) for k in ("success", "failure", "seated", "camera",
                                                "released", "hand_up", "time_s", "steps",
                                                "peak_force", "knocked", "seat")},
                     "retries": s.get("retries"), "stops": s.get("stops"),
                     "seen": s.get("seen"), "released_by_slot": s.get("released_by_slot")})
        r = rows[-1]
        print(i, r["where"], r["pocket"], r["success"], r["failure"], r["time_s"],
              r["peak_force"], r["retries"], f"{time.time() - t0:.0f}s", flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})
    n = len(rows)
    trays = [r for r in rows if r["where"] != "fail_bin"]
    fails: dict = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    by_target = {}
    for r in rows:
        key = f"{r['where']}:{r['pocket']}" if r["pocket"] is not None else r["where"]
        k, m = by_target.get(key, (0, 0))
        by_target[key] = (k + bool(r["success"]), m + 1)
    retries = [r["retries"] or 0 for r in trays]
    summary = {
        "set": DEV["place"], "set_digest": data["digest"], "n": n,
        "success": rate(sum(bool(r["success"]) for r in rows), n),
        "failures": fails,
        "failed_episodes": [{k: r[k] for k in ("i", "where", "pocket", "handoff", "tester",
                                               "failure", "seated", "camera", "peak_force",
                                               "retries", "time_s")}
                            for r in rows if not r["success"]],
        "by_target": {k: f"{s}/{m}" for k, (s, m) in sorted(by_target.items())},
        "seated_physically_not_camera": sum(bool(r["seated"]) and not r["camera"]["seated"]
                                            for r in trays),
        "time_s_p50_p90_max": {"all": q3([r["time_s"] for r in rows]),
                               "trays": q3([r["time_s"] for r in trays]),
                               "bin": q3([r["time_s"] for r in rows
                                          if r["where"] == "fail_bin"])},
        "tray_force_n_p50_p90_max": q3([r["peak_force"] for r in trays]),
        "tray_force_over_30_50": [sum(r["peak_force"] > 30 for r in trays),
                                  sum(r["peak_force"] > 50 for r in trays)],
        "retries_none_one_two": [retries.count(0), retries.count(1), retries.count(2)],
        "descents_stopped_on_a_wall": sum(bool(r["stops"]) for r in trays),
        "handoffs_used": len({r["handoff"] for r in rows}),
    }
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": "the speed-matched fair place (FAIR, fast_scripts) on place_dev_v1",
                 "git": git_head(), "config": {"fast_scripts": True, "place": dict(FAIR.__dict__),
                                               "speed_limit": True, "torquescale":
                                               cfg.grasp_torquescale},
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


# --- the pick -----------------------------------------------------------------------------------
PICK_KEYS = ("success", "failure", "held", "right_way", "steps", "time_s", "offset_mm",
             "along_mm", "across_mm", "height_mm", "tilt_deg", "rib_err_deg", "pushed_mm",
             "peak_force", "grasp")


def pick(a) -> None:
    from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv, ScriptedPickPolicy
    from polypanda.evaluation.cell_pick import (
        Downstream,
        rate,
        run_actor,
        run_cell_script,
        summarize_picks,
    )
    from polypanda.evaluation.insertion import NOISE_SEED
    data = load_dev(DEV["pick"])
    cfg = replace(CellPickConfig(), fast_scripts=True)
    if data["variation"] != json.loads(json.dumps(asdict(cfg.variation))):
        raise ValueError("the set's distribution is not the env's default (the cell's)")
    env = CellPickEnv(cfg)
    act = ScriptedPickPolicy(cfg)
    ds = Downstream(torquescale=cfg.grasp_torquescale)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        actor = {k: v for k, v in run_actor(env, ep, act, seed=ep["noise_seed"]).items()
                 if k in PICK_KEYS}
        cell = {k: v for k, v in run_cell_script(env, ep).items() if k in PICK_KEYS}
        row = {"i": i, "tester": ep["tester"], "actor": actor, "cell": cell}
        if actor["held"]:
            for who in ("policy", "search"):
                row[f"insert_{who}"] = ds.insert(ep, actor["grasp"], who, NOISE_SEED + i)
        rows.append(row)
        print(i, ep["tester"], actor["success"], actor["failure"], actor["time_s"],
              actor["offset_mm"], actor["peak_force"], cell["success"], cell["time_s"],
              row.get("insert_policy", {}).get("success"),
              row.get("insert_search", {}).get("success"), f"{time.time() - t0:.0f}s",
              flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})
    n = len(rows)

    def down(who: str) -> dict:
        rs = [r[f"insert_{who}"] for r in rows if f"insert_{who}" in r]
        fails: dict = {}
        for x in rs:
            if not x["success"]:
                fails[x["failure"]] = fails.get(x["failure"], 0) + 1
        return {"n": len(rs), "success": rate(sum(bool(x["success"]) for x in rs), len(rs)),
                "failures": fails,
                "failed_episodes": [r["i"] for r in rows if f"insert_{who}" in r
                                    and not r[f"insert_{who}"]["success"]],
                "time_s_successes_p50_p90_max": q3([x["time_s"] for x in rs if x["success"]]),
                "peak_force_p50_p90_max": q3([x["peak_force"] for x in rs])}

    summary = {"set": DEV["pick"], "set_digest": data["digest"], "n": n,
               "actor": summarize_picks([r["actor"] for r in rows]),
               "cell": summarize_picks([r["cell"] for r in rows]),
               "actor_vs_cell_grasp_mm_p50_p90_max": q3([
                   float(np.linalg.norm(np.subtract(r["actor"]["grasp"]["rel_pos"],
                                                    r["cell"]["grasp"]["rel_pos"])) * 1000)
                   for r in rows if r["actor"]["held"] and r["cell"]["held"]]),
               "downstream": {"policy": down("policy"), "search": down("search")}}
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": "the speed-matched fair pick on cell_pick_dev_v1, and the insertion "
                         "from its grasps", "git": git_head(),
                 "config": {"fast_scripts": True, "torquescale": cfg.grasp_torquescale,
                            "speed_limit": True, "insertion": ds.run + "@final",
                            "insertion_noise": "NOISE_SEED + i"},
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


# --- the unload ---------------------------------------------------------------------------------
UNLOAD_KEYS = ("success", "failure", "held", "out", "finished", "steps", "time_s", "tester",
               "tilt_deg", "tilt_in_nest_deg", "stretch_mm", "offset_mm", "height_mm",
               "peak_force", "peak_force_held", "peak_force_ctl", "peak_ext_force",
               "peak_arm_force", "comply_steps", "grip_closes", "grasps", "missed", "lead_clips",
               "box_clips", "yaw_clips", "return")


def unload(a) -> None:
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    from polypanda.evaluation.cell_pick import rate
    from polypanda.evaluation.cell_unload import run_actor
    data = load_dev(DEV["unload"])
    cfg = replace(CellUnloadConfig(), fast_scripts=True).for_evaluation()
    if data["variation"] != json.loads(json.dumps(asdict(cfg.variation))):
        raise ValueError("the set's distribution is not the env's default (the cell's)")
    env = CellUnloadEnv(cfg)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        env.reset(seed=ep["noise_seed"], options={"episode": ep})
        out = run_actor(env, env.standin_policy)
        rows.append({"i": i, **{k: out.get(k) for k in UNLOAD_KEYS}})
        r = rows[-1]
        print(i, r["tester"], r["success"], r["failure"], r["time_s"], r["peak_force"],
              r["tilt_deg"], f"{time.time() - t0:.0f}s", flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})
    n = len(rows)
    fails: dict = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    testers = sorted({r["tester"] for r in rows})
    summary = {
        "set": DEV["unload"], "set_digest": data["digest"], "n": n,
        "success": rate(sum(bool(r["success"]) for r in rows), n),
        "failures": fails,
        "failed_episodes": [{k: r[k] for k in ("i", "tester", "failure", "time_s", "peak_force",
                                               "tilt_deg", "stretch_mm")}
                            for r in rows if not r["success"]],
        "by_tester": {t: f"{sum(bool(r['success']) for r in rows if r['tester'] == t)}/"
                         f"{sum(r['tester'] == t for r in rows)}" for t in testers},
        "time_s_p50_p90_max": {"all": q3([r["time_s"] for r in rows]),
                               **{t: q3([r["time_s"] for r in rows if r["tester"] == t])
                                  for t in testers}},
        "nest_force_n_p50_p90_max": q3([r["peak_force"] for r in rows]),
        "nest_force_held_n_p50_p90_max": q3([r["peak_force_held"] for r in rows]),
        "nest_force_50ms_n_p50_p90_max": q3([r["peak_force_ctl"] for r in rows]),
        "nest_force_over_30_50": [sum(r["peak_force"] > 30 for r in rows),
                                  sum(r["peak_force"] > 50 for r in rows)],
        "tilt_in_hand_deg_p50_p90_max": q3([r["tilt_deg"] for r in rows]),
        "tilt_in_nest_deg_p50_p90_max": q3([r["tilt_in_nest_deg"] for r in rows]),
        "weld_stretch_mm_p50_p90_max": q3([r["stretch_mm"] for r in rows]),
        "over_budget_steps": sum(r["steps"] > cfg.horizon for r in rows),
    }
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": "the env's speed-matched scripted unload (ScriptedUnloadPolicy, "
                         "fast_scripts) on unload_dev_v1", "git": git_head(),
                 "config": {"fast_scripts": True, "speed_limit": True,
                            "torquescale": cfg.grasp_torquescale, "horizon": cfg.horizon},
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


# --- the presentation ---------------------------------------------------------------------------
PRESENT_KEYS = ("success", "failure", "time_s", "drive_s", "steps", "captured", "held",
                "hand_ok", "front_held", "capture_speed", "capture_wait_s", "judge", "premise",
                "label_proxy", "white", "label_render", "view")


def present(a) -> None:
    from make_cell_present_sets import config

    from polypanda.environments.cell_present import CellPresentEnv, ScriptedPresentPolicy
    from polypanda.evaluation.cell_pick import rate
    from polypanda.evaluation.cell_present import CellScript, run_actor
    data = load_dev(DEV["present"])
    cfg = replace(config(False), fast_scripts=True)       # (as evaluated: the rendered rule)
    want = json.loads(json.dumps(asdict(cfg.variation)))
    got = {k: v for k, v in data["variation"].items() if k != "handoff_pool"}
    if got != {k: v for k, v in want.items() if k != "handoff_pool"}:
        raise ValueError("the set's distribution is not the env's default (the cell's)")
    env = CellPresentEnv(cfg)
    pol, cell = ScriptedPresentPolicy(env), CellScript(env)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        e = run_actor(env, pol, ep, ep["noise_seed"])
        c = cell.run(ep, ep["noise_seed"])
        rows.append({"i": i, "tester": ep["handoff"]["tester"], "handoff": ep["handoff"]["i"],
                     **{k: e.get(k) for k in PRESENT_KEYS},
                     "cell": {k: c.get(k) for k in ("success", "failure", "time_s",
                                                    "capture_speed", "label_render")},
                     "dq_cell": float(np.abs(np.subtract(e["q_cmd_end"], c["q_cmd_end"])).max())})
        r = rows[-1]
        print(i, r["tester"], r["success"], r["failure"], r["time_s"], r["capture_speed"],
              r["white"], r["cell"]["success"], r["cell"]["time_s"], f"{time.time() - t0:.0f}s",
              flush=True)
    n = len(rows)
    fails: dict = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    testers = sorted({r["tester"] for r in rows})
    views = [r["view"] for r in rows if r["view"]]
    summary = {
        "set": DEV["present"], "set_digest": data["digest"], "n": n,
        "success": rate(sum(bool(r["success"]) for r in rows), n),
        "failures": fails,
        "failed_episodes": [{k: r[k] for k in ("i", "tester", "failure", "time_s", "view")}
                            for r in rows if not r["success"]],
        "by_tester": {t: f"{sum(bool(r['success']) for r in rows if r['tester'] == t)}/"
                         f"{sum(r['tester'] == t for r in rows)}" for t in testers},
        "time_s_p50_p90_max": q3([r["time_s"] for r in rows]),
        "slot_time_s_p50_p90_max": q3([r["time_s"] + r["drive_s"] for r in rows]),
        "capture_wait_s_p50_p90_max": q3([r["capture_wait_s"] for r in rows]),
        "capture_speed_mm_s_p50_p90_max": q3([1000 * r["capture_speed"] for r in rows]),
        "over_capture_limit": sum(r["capture_speed"] > 0.02 for r in rows),
        "premise": sum(bool(r["premise"]) for r in rows),
        "label_proxy": sum(bool(r["label_proxy"]) for r in rows),
        "label_render": sum(bool(r["label_render"]) for r in rows),
        "front_share_min": min(v["front"] for v in views) if views else None,
        "label_uv_abs_max": ([round(float(x), 3) for x in
                              np.abs([v["label_uv"] for v in views]).max(0)] if views else None),
        "cell_own": {"success": sum(bool(r["cell"]["success"]) for r in rows),
                     "same_success": sum(r["cell"]["success"] == r["success"] for r in rows),
                     "same_time": sum(r["cell"]["time_s"] == r["time_s"] for r in rows),
                     "dq_max": max(r["dq_cell"] for r in rows)},
    }
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": "the env's speed-matched scripted presentation (ScriptedPresentPolicy, "
                         "fast_scripts) on present_dev_v1, and the cell's own present from the "
                         "same start", "git": git_head(),
                 "config": {"fast_scripts": True, "speed_limit": True, "judge": cfg.judge,
                            "budget_s": cfg.success.budget_s,
                            "torquescale": cfg.grasp_torquescale},
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    env.line.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("place", "pick", "unload", "present"))
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    {"place": place, "pick": pick, "unload": unload, "present": present}[a.what](a)


if __name__ == "__main__":
    main()
