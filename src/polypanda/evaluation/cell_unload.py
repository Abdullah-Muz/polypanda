"""v4.2: the unload skill's scripted baseline and policies on CellUnloadEnv's episodes
(environments/cell_unload.py; docs/v4_2_unload_env.md).

- **The fair baselines' episodes** (`baseline_episode`): the unload-and-place chain's stream of
  docs/v4_2_baselines.md and docs/v4_2_fair_baselines.md ([20261210, i, k]: InsertionEnv's
  episode from k = 0, the module's place in its nest from k = 1 as probes/pr_extract.seated_start
  draws it, the camera's error on it from k = 2 as control/sensing.CameraModel.see draws it), so
  the env's unloads pair episode by episode with the measured speed-matched baseline
  (results/v4/v42_fair_baselines/seatcheck/chain_{0,150}.json).
- **The cell's own unload from the env's start** (`run_cell_script`), as evaluation/insertion
  .run_script runs the search and evaluation/cell_place.run_script the place: the cell's
  ScriptedTending.unload with the compliant pull, aimed at the env's camera estimate of the
  module, on the env's own controller (the speed limits and, with the config's fast_scripts, the
  speed-matched moves), the env's watches running (the nest force every 2 ms, the jam watch
  every control step) and the env's judgement at the end (`CellUnloadEnv.outcome`), exactly as
  it judges a policy.
- **A policy** (`run_actor`): any (obs) -> action stepped through the env, e.g. the env's
  ScriptedUnloadPolicy (the speed-matched compliant unload through the env's action layer).
- `summary`: success, failures, time, the nest force, tilts and the jam measure of a list of
  outcomes; `paired`: two actors on the same episodes.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from polypanda.control.sensing import CameraModel
from polypanda.environments.insertion import InsertionEnv

FAIR_SEED = 20261210        # the fair baselines' unload-and-place chain: [FAIR_SEED, i, k]
NOISE_SEED = 20261269       # the env's sensors (not used by the scripted actors' decisions)
SEAT = 0.8                  # probes/pr_extract.seated_start: uniform +-0.8 x the clearance


def baseline_episode(env, i: int, seed: int = FAIR_SEED) -> dict:
    """Episode i of the fair baselines' chain stream as a CellUnloadEnv episode: the same tester,
    nest and nest camera error (InsertionEnv.draw_episode from [seed, i, 0]: its pick pool's draw
    comes last, so the fields before it are the same with or without the pool), the module's
    place in its nest ([seed, i, 1]) and the camera's error on it ([seed, i, 2])."""
    ep = InsertionEnv.draw_episode(SimpleNamespace(config=env.ins_config, pool=None),
                                   np.random.default_rng([seed, i, 0]))
    off = np.random.default_rng([seed, i, 1]).uniform(-SEAT, SEAT, 2) * ep["clearance"]
    ep["seat"] = [float(x) for x in off]
    e, yaw = CameraModel().draw(np.random.default_rng([seed, i, 2]))
    ep["seen_err"] = {"xy": [float(e[0]), float(e[1])], "yaw": float(yaw)}
    return ep


def run_actor(env, act) -> dict:
    """Step `act` (obs -> action) from the env's current start to the end of the episode."""
    obs = env.observation()
    info: dict = {}
    total = 0.0
    while True:
        obs, r, term, trunc, info = env.step(act(obs))
        total += r
        if term or trunc:
            break
    out = info.get("outcome") or env.outcome()
    out["return"] = round(total, 3)
    return out


def run_cell_script(env) -> dict:
    """The cell's own compliant unload (ScriptedTending.unload, pull "compliant") from the env's
    current start (after reset or begin_live), aimed at the env's camera estimate of the module;
    returns the env's outcome with the pull's record under "script"."""
    ctl, part = env.ctl, env.part
    ctl.unload(part, env.tester, pull="compliant", seen=env.seen)
    env._set_held(env.line.attached(part))
    env.finished = env.held       # (ScriptedTending.unload ends in the carry posture)
    out = env.outcome()
    out["script"] = ctl.last_pull
    return out


def _stats(xs) -> dict | None:
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None
    return {"median": round(float(np.median(xs)), 3), "p90": round(float(np.percentile(xs, 90)), 3),
            "max": round(float(np.max(xs)), 3), "n": len(xs)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, float(c - h)), min(1.0, float(c + h)))


def summary(outs: list[dict], testers: list[str] | None = None) -> dict:
    """The measures of a list of outcomes (one actor)."""
    n = len(outs)
    k = sum(bool(o["success"]) for o in outs)
    fails: dict[str, int] = {}
    for o in outs:
        if o["failure"]:
            fails[o["failure"]] = fails.get(o["failure"], 0) + 1
    res = {"n": n, "success": k, "wilson": [round(x, 4) for x in wilson(k, n)],
           "failures": fails,
           "time_s": _stats(o["time_s"] for o in outs),
           "nest_force": _stats(o["peak_force"] for o in outs),
           "nest_force_held": _stats(o["peak_force_held"] for o in outs),
           "nest_force_50ms": _stats(o["peak_force_ctl"] for o in outs),
           "over_30N": sum(o["peak_force"] > 30.0 for o in outs),
           "over_50N": sum(o["peak_force"] > 50.0 for o in outs),
           "tilt_in_hand": _stats(o["tilt_deg"] for o in outs),
           "tilt_in_nest": _stats(o["tilt_in_nest_deg"] for o in outs),
           "stretch_mm": _stats(o["stretch_mm"] for o in outs),
           "cocked_in_hand": sum((o["tilt_deg"] or 0.0) > 2.0 for o in outs),
           "cocked_in_nest": sum(o["tilt_in_nest_deg"] > 2.0 for o in outs),
           "jammed": sum(o["stretch_mm"] > 2.0 for o in outs)}
    if testers is not None:
        res["time_by_tester"] = {t: _stats(o["time_s"] for o, tt in zip(outs, testers, strict=True)
                                           if tt == t) for t in sorted(set(testers))}
    return res


def paired(a: list[dict], b: list[dict]) -> dict:
    """Two actors on the same episodes: the paired time difference (a - b), the discordant
    successes, and how far apart their grasps are (the module's place in the hand, mm)."""
    dt = [x["time_s"] - y["time_s"] for x, y in zip(a, b, strict=True)]
    df = [x["peak_force"] - y["peak_force"] for x, y in zip(a, b, strict=True)]
    grasp = [float(np.linalg.norm(np.subtract(x["grasp"]["rel_pos"], y["grasp"]["rel_pos"])))
             * 1000 for x, y in zip(a, b, strict=True) if "grasp" in x and "grasp" in y]
    return {"time_diff_s": _stats(dt), "time_diff_p10": round(float(np.percentile(dt, 10)), 3),
            "force_diff_N": _stats(df), "force_diff_p10": round(float(np.percentile(df, 10)), 3),
            "a_only": sum(x["success"] and not y["success"] for x, y in zip(a, b, strict=True)),
            "b_only": sum(y["success"] and not x["success"] for x, y in zip(a, b, strict=True)),
            "grasp_mm": _stats(grasp)}
