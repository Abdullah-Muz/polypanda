"""v4.2 decision 6: the strengthened scripted place's check-and-retry with a check a real cell has
(the tray camera, control/tray_place.TrayCamera, seat_check "camera") against phase 1's check (the
simulator's exact in-pocket rule, seat_check "sim"), paired on the same states.

The setup is docs/v4_2_baselines.md's (probes/bl_chain.py): InsertionEnv's distribution, the same
stream [SEED_CHAIN, i, k] (i = 0..299), the compliant camera-aimed unload with the stiffer grasp
(torque scale 5), then the place into the PASS tray's pocket i mod 8 with real 1 mm pockets (1.5 mm
lead-in), the pocket and the module in the hand known as estimates (k = 3), a retry's grip aimed
at a camera estimate (k = 4). Both variants are (a) the guarded descent + (b) the check-and-retry
(2 retries); "cam" draws the tray camera's view from [SEED_CHAIN, i, 5].

Every check is logged with the truth beside it (the physical rule, the module's true tilt and its
top face's true distance from the true pocket's centre), so false "seated" calls and needless
retries are counted.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bl_chain import unload  # noqa: E402
from bl_common import CAMERA, SEED_CHAIN, BeliefRecorder, dump, make_env, tilt_deg  # noqa: E402
from pr_tray_place import classify, patch_scene, tray_config  # noqa: E402

from polypanda.control.tray_place import (  # noqa: E402
    Pocket,
    TrayCamera,
    TrayForceWatch,
    TrayPlaceConfig,
    place_in_pocket,
)
from polypanda.simulation.test_cell import pocket_holding, tray_frame  # noqa: E402

VARIANTS = {"sim": TrayPlaceConfig(guarded=True, retries=2),
            "cam": TrayPlaceConfig(guarded=True, retries=2, seat_check="camera")}


def place(env, tc, i: int, variant: str, belief) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    cfg = VARIANTS[variant]
    pocket = i % 8
    st = tc.tray
    a = np.radians(st.angle)
    err, err_yaw = CAMERA.draw(np.random.default_rng([SEED_CHAIN, i, 3]))
    centre = np.asarray(tc.tray_pockets("pass")[pocket], float) + err
    see_rng = np.random.default_rng([SEED_CHAIN, i, 4])
    look_rng = np.random.default_rng([SEED_CHAIN, i, 5])
    hz = float(part.half_size[2])
    origin, Rtray = tray_frame(tc, "pass", pocket)
    checks: list[dict] = []

    def truth() -> dict:
        R = d.xmat[part.body].reshape(3, 3)
        top = d.xpos[part.body] + R[:, 2] * hz
        held = pocket_holding(tc, "pass", d.xpos[part.body], R, hz) == pocket
        return {"truth": bool(held), "tilt_deg": round(tilt_deg(d, part.body), 3),
                "top_off_mm": round(float(np.linalg.norm(top[:2] - origin[:2])) * 1000, 3),
                "raised_mm": round(float(top[2] - (tc.tray_floor_top + 2 * hz)) * 1000, 3)}

    def check() -> bool:
        t = truth()
        checks.append({**t, "called": t["truth"]})
        return t["truth"]

    camera = TrayCamera()

    def look() -> dict:
        seen = camera.look(d, part, look_rng)
        checks.append({**truth(), "seen_tilt_deg": round(seen["tilt"], 3),
                       "seen_off_mm": round(float(np.linalg.norm(seen["top"] - centre)) * 1000,
                                            3)})
        return seen

    target = Pocket(centre, a + err_yaw, tc.tray_floor_top, tc.tray_wall_height, check, look)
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
    if variant == "cam":          # the camera's call at each check, from the place's record
        for c, s in zip(checks, out.get("seen", []), strict=True):
            c["called"] = bool(s["seated"])
    ctl.step(20)                                     # 1 s
    pos, R = d.xpos[part.body].copy(), d.xmat[part.body].reshape(3, 3).copy()
    local = Rtray.T @ (pos - origin)
    held = pocket_holding(tc, "pass", pos, R, hz)
    outcome = classify(held, pocket, tilt_deg(d, part.body), False, local, tc)
    return {"variant": variant, "pocket": pocket, "outcome": outcome,
            "peak_force": round(watch.peak, 2), "time_place_s": round(t_done - t_arrive, 2),
            "stops": out["stops"], "retries": out["retries"], "checked": out["checked"],
            "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--only", type=int, nargs="*", help="run only these episodes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tc = tray_config(0.001, 0.0015)
    patch_scene(tc, False)
    env = make_env(5.0)
    rec = BeliefRecorder(env.ctl)
    m, d = env.model, env.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rows, t0 = [], time.time()
    for i in (a.only if a.only else range(a.start, a.start + a.n)):
        ep = env.draw_episode(np.random.default_rng([SEED_CHAIN, i, 0]))
        un = unload(env, ep, i, "compliant", rec)
        row = {"i": i, "tester": ep["tester"], "unload_held": un["held"],
               "cleared": un["cleared"]}
        belief = rec.last
        if un["cleared"] and belief is not None:
            state = np.zeros(mujoco.mj_stateSize(m, spec))
            mujoco.mj_getState(m, d, state, spec)
            q_cmd, grip = env.ctl.q_cmd.copy(), env.ctl.grip
            # the welds' relative poses are the model's (a retry's re-grip rewrites them), not
            # in the state: restored too, so every variant starts from the same grasp
            weld = m.eq_data.copy()
            row["place"] = {}
            for v in VARIANTS:
                m.eq_data[:] = weld
                mujoco.mj_setState(m, d, state, spec)
                mujoco.mj_forward(m, d)
                env.ctl.q_cmd, env.ctl.grip = q_cmd.copy(), grip
                row["place"][v] = place(env, tc, i, v, belief)
        rows.append(row)
        p = row.get("place", {})
        print(i, ep["tester"], " ".join(f"{k}:{v['outcome'][:4]}/{v['retries']}/"
                                        f"{v['peak_force']}/{v['time_place_s']}"
                                        for k, v in p.items()),
              f"{time.time() - t0:.0f}s", flush=True)
    dump(a.out, {"seed": SEED_CHAIN, "variants": {k: dict(v.__dict__) for k, v in
                                                  VARIANTS.items()}, "rows": rows})


if __name__ == "__main__":
    main()
