"""v4.2 fair baselines: the unload, then the place into a real PASS-tray pocket
(docs/v4_2_baselines.md, sections 2 and 3).

Per episode i (InsertionEnv's distribution: tester A/B/C moved +-1.5 cm and turned +-10 deg, nest
clearance 0.25-0.5 mm, chamfer 0.5-1 mm), from the stream [SEED_CHAIN, i, k]:
1. **Seated start** (pr_extract.seated_start, k = 1): the module seated and released in the nest,
   moved within its clearance, the arm in the carry posture facing the tester.
2. **The unload** (ScriptedTending.unload, `--pull` compliant by default: the v4.2 baseline),
   aimed at the camera's estimate of the seated module (control/sensing.CameraModel, k = 2), every
   grasp engaging the weld with `--torquescale` (5: the stiffer grasp). Watched: the nest force
   every 2 ms physics step and at the 50 ms control steps (NestForceWatch), the weld's stretch and
   the module's tilt while still in the nest (a jam: stretched > 2 mm), its tilt in the hand at the
   end and after 1 s held still, the time. The cell's belief of the module's place in the hand is
   the grip's (sensing.in_hand_from_grasp).
3. **The place** (`--place`; needs the module out and held) into pocket i mod 8 of the PASS tray
   with real walls (`--clearance` per side, 1.5 mm lead-in), from the same state for every
   variant (paired): the pocket's centre and the tray's yaw as the camera sees them (k = 3), the
   module's place in the hand as believed, control/tray_place.place_in_pocket with
   - "fixed": the yaw-fixed place only;
   - "guard": (a) the guarded, re-centring descent;
   - "retry": (b) the check-and-retry (2 retries; a retry's grip aimed at a camera estimate, k = 4);
   - "both": (a) + (b).
   Outcome after the hand has risen and 1 s of settling, by the cell's physical rule
   (pr_tray_place.classify: seated, jammed, tipped, neighbour, off); the module-tray force every
   2 ms (TrayForceWatch); the place's time from arriving at the tray's stop to the hand back at
   the carry height; the descents' stops and the retries used.
`--state`: also store the module's pose in the hand and the cell's belief after the unload (for
bl_present.py).
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np
from bl_common import (
    CAMERA,
    SEED_CHAIN,
    BeliefRecorder,
    dump,
    hand_tilt,
    in_hand_tilt,
    make_env,
    tilt_deg,
)
from pr_extract import seated_start
from pr_tray_place import classify, patch_scene, tray_config

from polypanda.control.extraction import NestForceWatch
from polypanda.control.sensing import in_hand_truth
from polypanda.control.tray_place import Pocket, TrayForceWatch, TrayPlaceConfig, place_in_pocket
from polypanda.simulation.test_cell import pocket_holding, tray_frame

VARIANTS = {"fixed": TrayPlaceConfig(), "guard": TrayPlaceConfig(guarded=True),
            "retry": TrayPlaceConfig(retries=2), "both": TrayPlaceConfig(guarded=True, retries=2)}


def unload(env, ep: dict, i: int, pull: str, rec: BeliefRecorder) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    name = ep["tester"]
    start = seated_start(env, ep, np.random.default_rng([SEED_CHAIN, i, 1]))
    seen = CAMERA.see(d, part, np.random.default_rng([SEED_CHAIN, i, 2]))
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
            st["stretch_in"] = max(st["stretch_in"],
                                   float(np.linalg.norm(d.xpos[part.body] - pred)))
            st["tilt_in"] = max(st["tilt_in"], tilt_deg(d, part.body))

    rec.last = None
    ctl.physics_hook, ctl.control_hook = watch.physics, control
    t0 = float(d.time)
    try:
        ctl.unload(part, name, pull=pull, seen=seen)
    finally:
        ctl.physics_hook = ctl.control_hook = None
    t1 = float(d.time)
    tilt_end, tilt_end_abs, hand_end = in_hand_tilt(env), tilt_deg(d, part.body), hand_tilt(env)
    ctl.step(20)
    held = bool(env.line.attached(part))
    out_h = env.part_height_over_rim()
    belief = rec.last
    truth = in_hand_truth(ctl, part) if held else None
    err = (None if belief is None or truth is None
           else [round(float(x) * 1000, 3) for x in belief.offset - truth.offset])
    return {"start": start, "held": held, "cleared": bool(held and out_h > 0.002),
            "peak_force": round(watch.peak, 2), "peak_force_50ms": round(watch.peak_ctl, 2),
            "stretch_in_nest_mm": round(st["stretch_in"] * 1000, 3),
            "tilt_in_nest_deg": round(st["tilt_in"], 3),
            "tilt_in_hand_end_deg": round(tilt_end, 3),
            "tilt_in_hand_1s_deg": round(in_hand_tilt(env), 3),
            "tilt_abs_end_deg": round(tilt_end_abs, 3),
            "tilt_abs_1s_deg": round(tilt_deg(d, part.body), 3),
            "hand_tilt_end_deg": round(hand_end, 3), "hand_tilt_1s_deg": round(hand_tilt(env), 3),
            "time_unload_s": round(t1 - t0, 2), "compliant": ctl.last_pull,
            "belief_err_mm": err}


def place(env, tc, i: int, variant: str, belief) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    cfg = VARIANTS[variant]
    pocket = i % 8
    st = tc.tray
    a = np.radians(st.angle)
    err, err_yaw = CAMERA.draw(np.random.default_rng([SEED_CHAIN, i, 3]))
    centre = np.asarray(tc.tray_pockets("pass")[pocket], float) + err
    see_rng = np.random.default_rng([SEED_CHAIN, i, 4])
    hz = float(part.half_size[2])

    def check() -> bool:
        return pocket_holding(tc, "pass", d.xpos[part.body], d.xmat[part.body], hz) == pocket

    target = Pocket(centre, a + err_yaw, tc.tray_floor_top, tc.tray_wall_height, check)
    ctl.drive_to(st.stop)
    ctl.swing_to(a)
    t_arrive = float(d.time)
    watch = TrayForceWatch(env.model, d, part, "pass_tray")
    ctl.physics_hook = watch.physics
    try:
        out = place_in_pocket(ctl, part, target, belief, cfg,
                              lambda: CAMERA.see(d, part, see_rng))
    finally:
        ctl.physics_hook = None
    t_done = float(d.time)
    ctl.step(20)                                     # 1 s
    pos, R = d.xpos[part.body].copy(), d.xmat[part.body].reshape(3, 3).copy()
    origin, Rtray = tray_frame(tc, "pass", pocket)
    local = Rtray.T @ (pos - origin)
    held = pocket_holding(tc, "pass", pos, R, hz)
    tilt = tilt_deg(d, part.body)
    outcome = classify(held, pocket, tilt, False, local, tc)
    myaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return {"variant": variant, "pocket": pocket, "outcome": outcome,
            "pocket_err_mm": [round(float(x) * 1000, 3) for x in err],
            "pocket_yaw_err_deg": round(float(np.degrees(err_yaw)), 3),
            "radial_mm": round(float(local[0]) * 1000, 3),
            "tangential_mm": round(float(local[1]) * 1000, 3),
            "raised_mm": round(float(pos[2] - tc.tray_floor_top - hz) * 1000, 3),
            "tilt_deg": round(tilt, 3),
            "yaw_deg": round(float(np.degrees((myaw - a + np.pi / 4) % (np.pi / 2) - np.pi / 4)),
                             3),
            "peak_force": round(watch.peak, 2), "time_place_s": round(t_done - t_arrive, 2),
            "stops": out["stops"], "retries": out["retries"], "checked": out["checked"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--torquescale", type=float, default=5.0)
    ap.add_argument("--pull", choices=("script", "compliant"), default="compliant")
    ap.add_argument("--clearance", type=float, default=1.0, help="mm per side")
    ap.add_argument("--place", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--state", action="store_true")
    ap.add_argument("--belief", choices=("centred", "probe"), default="centred",
                    help="the in-hand belief: the cell's (centred across the pads) or the "
                         "probes' (the camera's error across the pads too)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tc = tray_config(a.clearance / 1000, 0.0015)
    patch_scene(tc, False)
    env = make_env(a.torquescale)
    rec = BeliefRecorder(env.ctl)
    m, d = env.model, env.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rows, t_start = [], time.time()
    for i in range(a.start, a.start + a.n):
        ep = env.draw_episode(np.random.default_rng([SEED_CHAIN, i, 0]))
        un = unload(env, ep, i, a.pull, rec)
        row = {"i": i, "tester": ep["tester"], "unload": un}
        belief = rec.last if a.belief == "centred" else rec.raw
        if a.state and un["held"]:
            hand = m.body("hand").id
            Rh = d.xmat[hand].reshape(3, 3)
            row["state"] = {
                "rel_pos": (Rh.T @ (d.xpos[env.part.body] - d.xpos[hand])).tolist(),
                "rel_R": (Rh.T @ d.xmat[env.part.body].reshape(3, 3)).tolist(),
                "fingers": [float(d.qpos[q]) for q in env._finger_qpos],
                "weld": [float(x) for x in m.eq_data[env._weld][:11]],
                "belief_offset": belief.offset.tolist() if belief else None,
                "belief_rib": belief.rib if belief else None}
        if un["cleared"] and a.place and belief is not None:
            state = np.zeros(mujoco.mj_stateSize(m, spec))
            mujoco.mj_getState(m, d, state, spec)
            q_cmd, grip = env.ctl.q_cmd.copy(), env.ctl.grip
            row["place"] = {}
            for v in a.place:
                mujoco.mj_setState(m, d, state, spec)
                mujoco.mj_forward(m, d)
                env.ctl.q_cmd, env.ctl.grip = q_cmd.copy(), grip
                row["place"][v] = place(env, tc, i, v, belief)
        rows.append(row)
        p = row.get("place", {})
        print(f"{i} {ep['tester']} pk={un['peak_force']} jam={un['stretch_in_nest_mm']} "
              f"hand={un['tilt_in_hand_1s_deg']} t={un['time_unload_s']} "
              + " ".join(f"{k}:{v['outcome'][:4]}/{v['stops']}/{v['retries']}/{v['peak_force']}"
                         f"/{v['time_place_s']}" for k, v in p.items())
              + f" {time.time() - t_start:.0f}s", flush=True)
    dump(a.out, {"seed": SEED_CHAIN, "torquescale": a.torquescale, "pull": a.pull,
                 "belief": a.belief,
                 "clearance_mm": a.clearance, "chamfer_mm": 1.5,
                 "variants": {k: dict(VARIANTS[k].__dict__) for k in a.place},
                 "rows": rows})


if __name__ == "__main__":
    main()
