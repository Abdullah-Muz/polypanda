"""v4.2 speed-matched scripts: the unload, then the place into a real PASS-tray pocket, under the
shared speed limits, at each speed setting (docs/v4_2_fair_baselines.md).

The setup is the fair baselines' (probes/bl_chain.py, pe_seat_check.py; docs/v4_2_baselines.md
sections 2-4, docs/v4_2_place_env.md section 1): per episode i of the stream [seed, i, k]
(InsertionEnv's distribution), the seated start (k = 1), the compliant unload aimed at the camera's
estimate (k = 2) with the stiffer grasp (torque scale 5), then the fair place ((a) the guarded
descent + (b) the check-and-retry, 2 retries, the tray camera's check) into pocket i mod 8 of the
PASS tray with real 1 mm pockets (1.5 mm lead-in), the pocket believed from the camera (k = 3), a
retry's grip aimed at a camera estimate (k = 4), the tray camera's view (k = 5).

Each setting (`--settings`, fs_common.SETTINGS) runs the chain from the same seated start
(paired): its unload, then its place from where its unload left the module, both under the
proposed speed limits (the scripts' profiles and the governor). Recorded as bl_chain.py and
pe_seat_check.py record them (outcome, forces every 2 ms, times, tilts, stops, retries, every
check with the truth beside it), plus the governor's count of slowed control steps per job.
`--state`: the module's pose in the hand after each setting's unload (for fs_present.py).
"""

from __future__ import annotations

import argparse
import time

import bl_chain
import mujoco
import numpy as np
import pe_seat_check
from bl_common import BeliefRecorder, make_env
from fs_common import SEED_TUNE, dump, limited, setting
from pr_extract import seated_start
from pr_tray_place import patch_scene, tray_config

from polypanda.control.extraction import NestForceWatch

FAIR = pe_seat_check.VARIANTS["cam"]


def run(seed: int, start: int, n: int, names: list[str], state: bool, out: str,
        unload_with: str | None = None) -> None:
    # the probes' streams are seeded by their module's SEED_CHAIN: point them at `seed`
    bl_chain.SEED_CHAIN = pe_seat_check.SEED_CHAIN = seed
    tc = tray_config(0.001, 0.0015)
    patch_scene(tc, False)
    env = make_env(5.0)
    rec = BeliefRecorder(env.ctl)
    m, d, ctl = env.model, env.data, env.ctl
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rows, t0 = [], time.time()
    for i in range(start, start + n):
        ep = env.draw_episode(np.random.default_rng([seed, i, 0]))
        start_info = seated_start(env, ep, np.random.default_rng([seed, i, 1]))
        s0 = np.zeros(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, s0, spec)
        q0, g0, weld0 = ctl.q_cmd.copy(), ctl.grip, m.eq_data.copy()
        row = {"i": i, "tester": ep["tester"], "start": start_info, "by": {}}
        for name in names:
            fast = setting(name)
            m.eq_data[:] = weld0
            mujoco.mj_setState(m, d, s0, spec)
            mujoco.mj_forward(m, d)
            ctl.q_cmd, ctl.grip = q0.copy(), g0
            # (bl_chain.unload draws the seated start again: the same draw, so the same state)
            with limited(ctl, fast if unload_with is None else setting(unload_with)) as gov:
                un = _unload(env, ep, i, rec)
                un["governed_steps"] = gov.engaged
            r = {"unload": un}
            belief = rec.last
            if state and un["held"]:
                hand = m.body("hand").id
                Rh = d.xmat[hand].reshape(3, 3)
                r["state"] = {
                    "rel_pos": (Rh.T @ (d.xpos[env.part.body] - d.xpos[hand])).tolist(),
                    "rel_R": (Rh.T @ d.xmat[env.part.body].reshape(3, 3)).tolist(),
                    "fingers": [float(d.qpos[q]) for q in env._finger_qpos],
                    "weld": [float(x) for x in m.eq_data[env._weld][:11]],
                    "belief_offset": belief.offset.tolist() if belief else None,
                    "belief_rib": belief.rib if belief else None}
            if un["cleared"] and belief is not None:
                r["place"] = _place(env, tc, i, belief, fast)
            row["by"][name] = r
        rows.append(row)
        print(i, ep["tester"], " | ".join(
            f"{k}: u {v['unload']['time_unload_s']}s {v['unload']['peak_force']}N"
            + (f" p {v['place']['outcome'][:4]} {v['place']['time_place_s']}s "
               f"{v['place']['peak_force']}N r{v['place']['retries']}" if "place" in v else "")
            for k, v in row["by"].items()), f"{time.time() - t0:.0f}s", flush=True)
    dump(out, {"seed": seed, "settings": {k: (None if setting(k) is None
                                              else setting(k).__dict__) for k in names},
               "place": dict(FAIR.__dict__), "rows": rows})


class PhaseWatch(NestForceWatch):
    """The nest-force watch, its peak also split by phase: before the grasp holds (the approach
    and the fingers closing) and while it holds (the pull)."""
    last_made = None

    def __init__(self, line, part, tester) -> None:
        super().__init__(line, part, tester)
        self.line, self.part = line, part
        self.peak_grip = self.peak_held = 0.0
        PhaseWatch.last_made = self

    def physics(self) -> None:
        super().physics()
        if self.line.attached(self.part):
            self.peak_held = max(self.peak_held, self.last)
        else:
            self.peak_grip = max(self.peak_grip, self.last)


def _unload(env, ep, i, rec) -> dict:
    """bl_chain.unload without its seated start (already in place, restored), with the nest
    force split by phase (PhaseWatch)."""
    real = bl_chain.seated_start, bl_chain.NestForceWatch
    bl_chain.seated_start = lambda *a, **k: None
    bl_chain.NestForceWatch = PhaseWatch
    try:
        out = bl_chain.unload(env, ep, i, "compliant", rec)
    finally:
        bl_chain.seated_start, bl_chain.NestForceWatch = real
    out.pop("start", None)
    w = PhaseWatch.last_made
    out["peak_force_grip"] = round(w.peak_grip, 2)
    out["peak_force_held"] = round(w.peak_held, 2)
    return out


def _place(env, tc, i, belief, fast) -> dict:
    """pe_seat_check.place's "cam" variant (the fair place, the tray camera's check), the place
    itself under the limits (the drive to the tray's stop and the swing are the probe's, as
    there, and not counted in its time)."""
    ctl = env.ctl
    real = pe_seat_check.place_in_pocket

    def governed(*a, **k):
        with limited(ctl, fast) as gov:
            res = real(*a, **k)
            res["governed_steps"] = gov.engaged
        return res

    pe_seat_check.place_in_pocket = governed
    try:
        out = pe_seat_check.place(env, tc, i, "cam", belief)
    finally:
        pe_seat_check.place_in_pocket = real
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED_TUNE)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--settings", nargs="+", default=["today", "A", "B", "C"])
    ap.add_argument("--state", action="store_true")
    ap.add_argument("--unload-with", help="one setting for every unload (the places paired)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.seed, a.start, a.n, a.settings, a.state, a.out, a.unload_with)


if __name__ == "__main__":
    main()
