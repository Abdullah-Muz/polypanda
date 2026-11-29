"""v4.2 probe 1 re-run through the cell's own code: ScriptedTending.unload with `pull` "script"
(v4.1's) or "compliant" (control/extraction.py), aimed at the camera's estimate of the module
(`seen`), on probe 1's 150 episodes (same seeds: the same testers, nests, seated starts and
camera errors as pr_extract.py --aim camera).

Measured per unload (from the call to the carry posture):
- the nest force every 2 ms physics step and at the 50 ms control steps (control/extraction
  .NestForceWatch: the watch the cell now runs during its unloads), whole unload;
- jammed: the weld stretched > 2 mm while the module is still in the nest (as pr_extract.Watch);
- cocked in the nest: the module's tilt > 2 deg while still in the nest, after the grip;
- the module's tilt in the hand (its vertical against the hand's) at the end, and again after
  1 s held still in the carry posture (as pr_drawer_tilt.py);
- the unload's time.

`--weld-torquescale X` (a diagnostic, not the cell's): the grasp-assist weld engaged with its
rotational weight X instead of the cell's 1 (Workcell.attach), to test the drawer tilt's cause.

Usage: uv run python probes/pr_extract_cell.py --pull compliant --n 150 --out <json>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import camera_error, dump, tilt_deg, true_pose  # noqa: E402
from pr_extract import POOL, SEED, seated_start  # noqa: E402

from polypanda.control.extraction import NestForceWatch  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv  # noqa: E402


def in_hand_tilt(env: InsertionEnv) -> float:
    d = env.data
    up = d.xmat[env.part.body].reshape(3, 3)[:, 2]
    down = -d.xmat[env.model.body("hand").id].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(abs(up @ down), -1.0, 1.0))))


def run(env: InsertionEnv, ep: dict, i: int, pull: str) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    name = ep["tester"]
    start = seated_start(env, ep, np.random.default_rng([SEED, i, 1]))
    c_true, faces_true = true_pose(d, part)
    err, err_yaw = camera_error(np.random.default_rng([SEED, i, 2]))
    c = c_true.copy()
    c[:2] += err
    hand = env.model.body("hand").id
    watch = NestForceWatch(env.line, part, name)
    st = {"rel": None, "stretch_in": 0.0, "tilt_in": 0.0}

    def control() -> None:
        watch.control()
        if not env.line.attached(part):
            return
        if st["rel"] is None:
            st["rel"] = np.asarray(env.model.eq_data[env._weld][3:6]).copy()
        if env.part_height_over_rim() < 0.0:
            pred = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ st["rel"]
            st["stretch_in"] = max(st["stretch_in"], float(np.linalg.norm(d.xpos[part.body] - pred)))
            st["tilt_in"] = max(st["tilt_in"], tilt_deg(d, part.body))

    ctl.physics_hook, ctl.control_hook = watch.physics, control
    t0 = float(d.time)
    try:
        ctl.unload(part, name, pull=pull, seen=(c, faces_true + err_yaw))
    finally:
        ctl.physics_hook = ctl.control_hook = None
    t1 = float(d.time)
    tilt_end = in_hand_tilt(env)
    ctl.step(20)
    held = bool(env.line.attached(part))
    return {"i": i, "tester": name, "start": start, "held": held,
            "height_over_rim_mm": round(env.part_height_over_rim() * 1000, 2),
            "peak_force": round(watch.peak, 2), "peak_force_50ms": round(watch.peak_ctl, 2),
            "stretch_in_nest_mm": round(st["stretch_in"] * 1000, 3),
            "tilt_in_nest_deg": round(st["tilt_in"], 3),
            "tilt_in_hand_end_deg": round(tilt_end, 3),
            "tilt_in_hand_1s_deg": round(in_hand_tilt(env), 3),
            "time_unload_s": round(t1 - t0, 2), "compliant": ctl.last_pull}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", choices=("script", "compliant"), required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--testers", nargs="+", default=["TA", "TB", "TC"])
    ap.add_argument("--weld-torquescale", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = InsertionEnv(InsertionConfig(pick_pool=POOL))
    if a.weld_torquescale is not None:
        attach = env.line.attach

        def stiff_attach(cube) -> bool:
            ok = attach(cube)
            if ok:
                env.model.eq_data[env._weld, 10] = a.weld_torquescale
            return ok
        env.line.attach = stiff_attach
    rows, t_start = [], time.time()
    for i in range(a.start, a.start + a.n):
        ep = env.draw_episode(np.random.default_rng([SEED, i, 0]))
        if ep["tester"] not in a.testers:
            continue
        row = run(env, ep, i, a.pull)
        rows.append(row)
        print(f"{i} {row['tester']} held={row['held']} pk={row['peak_force']} "
              f"stretch_in={row['stretch_in_nest_mm']} tilt_in={row['tilt_in_nest_deg']} "
              f"hand={row['tilt_in_hand_1s_deg']} t={row['time_unload_s']} "
              f"{time.time() - t_start:.0f}s", flush=True)
    dump(a.out, {"pull": a.pull, "aim": "camera", "seed": SEED,
                 "weld_torquescale": a.weld_torquescale, "rows": rows})


if __name__ == "__main__":
    main()
