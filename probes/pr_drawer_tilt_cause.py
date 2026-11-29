"""v4.2 diagnostic: why the drawer (TB) module ends up cocked in the hand after the unload.

The module is not cocked in the nest (0.2 deg there with the compliant pull); it turns in the hand
during the cell's vertical move up to the carry height, about the fingers' closing axis. This
script separates the candidate causes on the **bare bench**: no tester, no nest, no drawer. A
module stands on the bench at TB's rail stop (station angle -30 deg, the regrasp spot), and is
lifted as the unload lifts it (the cell's pick moves: down to its centre, grip, the weld, the
cell's vertical up to the carry height), the fingers closing
- "radial": along the station's radial (as at a lid or pneumatic tester: the cell's pick), or
- "across": turned 90 deg, tangential (as across the drawer: ScriptedTending.unload's drawer
  grasp).
Then counterfactuals on the "across" lift: the vertical move's speed, the friction cone, the
module's torsional friction, and the grasp-assist weld's rotational weight (torquescale) and
stiffness. Each row: the module's rotation away from where the weld holds it (deg, about the
hand's x, y (the closing axis), z), at the top and after 1 s held still.

Usage: uv run python probes/pr_drawer_tilt_cause.py --out <json>
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import GRIPPER_CLOSED, dump  # noqa: E402
from pr_extract import POOL, SEED, seated_start  # noqa: E402

from polypanda.control.ik import grasp_closing_yaw, top_down_quat  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv  # noqa: E402
from polypanda.simulation.scenes import cube_yaw  # noqa: E402
from polypanda.simulation.workcell import _yaw_quat  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = InsertionEnv(InsertionConfig(pick_pool=POOL))
    m, d, ctl, part = env.model, env.data, env.ctl, env.part
    hand = m.body("hand").id
    weld = env._weld

    def weld_error() -> list[float]:
        """The module's rotation from the weld's target, as a rotation vector in the hand frame
        (deg)."""
        target = np.zeros(4)
        mujoco.mju_mulQuat(target, d.xquat[hand], m.eq_data[weld, 6:10])
        inv, dq, v = np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_negQuat(inv, target)
        mujoco.mju_mulQuat(dq, inv, d.xquat[part.body])
        mujoco.mju_quat2Vel(v, dq, 1.0)
        Rt = np.zeros(9)
        mujoco.mju_quat2Mat(Rt, target)
        w = d.xmat[hand].reshape(3, 3).T @ (Rt.reshape(3, 3) @ v)
        return [round(float(x), 3) for x in np.degrees(w)]

    # a TB episode's start puts the robot at TB's rail stop; the module then stands on the bench
    ep = next(e for e in (env.draw_episode(np.random.default_rng([SEED, i, 0]))
                          for i in range(20)) if e["tester"] == "TB")
    seated_start(env, ep, np.random.default_rng([SEED, 0, 1]))
    angle = np.radians(-30.0)
    spot = ctl.base_xy() + 0.5 * np.array([np.cos(angle), np.sin(angle)])
    ctl.swing_to(angle)
    d.qpos[part.qpos:part.qpos + 7] = [spot[0], spot[1], part.half_size[2] + 0.0005,
                                       *_yaw_quat(angle + 0.1)]
    d.qvel[part.qvel:part.qvel + 6] = 0.0
    mujoco.mj_forward(m, d)
    ctl.step(10)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, state, spec)
    q0, grip0 = ctl.q_cmd.copy(), ctl.grip
    cone0, condim0 = m.opt.cone, int(m.geom_condim[part.geom])
    solref0 = m.eq_solref[weld].copy()

    def lift(turn: float, speed: float = 0.1, torquescale: float | None = None) -> dict:
        mujoco.mj_setState(m, d, state, spec)
        mujoco.mj_forward(m, d)
        ctl.q_cmd, ctl.grip = q0.copy(), grip0
        c = d.xpos[part.body].copy()
        yaw = grasp_closing_yaw(cube_yaw(d, part), ctl.carry_yaw(ctl.angle_of(c))) + turn
        seed = ctl.q_cmd.copy()
        seed[6] -= turn
        ctl.move_joints(ctl._solve([c[0], c[1], ctl.config.carry_height], top_down_quat(yaw),
                                   seed))
        ctl.vertical(c[:2], c[2], yaw)
        ctl.grip = GRIPPER_CLOSED
        ctl.step(ctl.config.grip_steps)
        held = bool(env.line.attach(part))
        if torquescale is not None:
            m.eq_data[weld, 10] = torquescale
        config = ctl.config
        ctl.config = replace(config, vertical_speed=speed)
        try:
            ctl.vertical(c[:2], config.carry_height, yaw)
        finally:
            ctl.config = config
        top = weld_error()
        ctl.step(20)
        axis = d.xmat[hand].reshape(3, 3)[:, 1]
        return {"held": held, "closing_axis_world": [round(float(x), 3) for x in axis],
                "weld_error_top_deg": top, "weld_error_1s_deg": weld_error()}

    rows = {}

    def row(name: str, **kw) -> None:
        rows[name] = lift(**kw)
        print(f"{name:45s} {rows[name]}", flush=True)

    row("radial (as at a lid)", turn=0.0)
    row("across (as at the drawer)", turn=np.pi / 2)
    row("across, turned the other way", turn=-np.pi / 2)
    for v in (0.025, 0.05, 0.075):
        row(f"across, rise at {v} m/s", turn=np.pi / 2, speed=v)
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    row("across, elliptic friction cones", turn=np.pi / 2)
    m.opt.cone = cone0
    m.geom_condim[part.geom] = 3
    row("across, no torsional friction (condim 3)", turn=np.pi / 2)
    m.geom_condim[part.geom] = condim0
    m.eq_solref[weld] = [0.005, 1.0]
    row("across, weld solref 0.005 (stiffer)", turn=np.pi / 2)
    m.eq_solref[weld] = solref0
    for ts in (5.0, 20.0):
        row(f"across, weld torquescale {ts:g}", turn=np.pi / 2, torquescale=ts)
        row(f"radial, weld torquescale {ts:g}", turn=0.0, torquescale=ts)
    dump(a.out, {"what": "bench lift at TB's stop (no tester), the cell's pick moves",
                 "weld_solref": [float(x) for x in solref0],
                 "part_mass_kg": float(m.body_mass[part.body]),
                 "part_inertia": [float(x) for x in m.body_inertia[part.body]], "rows": rows})


if __name__ == "__main__":
    main()
