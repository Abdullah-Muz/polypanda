"""v4.2 probe 2: the cell's keyed pick off the conveyor (ScriptedTending.pick_for) aimed at the
camera's estimate of the module's pose instead of the truth.

Per episode (InsertionEnv.draw_episode: the tester the module is for, the belt's placement noise
+-3 mm across and +-5 deg; the nest's draws are kept for the insertion check), from the same
start as InsertionEnv.simulate_pick (the module on the belt, the robot at rail stop 0 facing the
infeed): the pick aimed at the truth (today's) and, from the same start again, aimed at the camera
estimate (position sigma 0.8 mm per horizontal axis clipped at 3 mm; the rib's direction sigma
0.5 deg clipped at 2 deg, the insertion's camera belief). Recorded: whether the weld engaged (the
grip verified), the module's tilt in the hand, how far the module was pushed on the belt before
the grip closed, the grasp (the module's pose in the hand) and its difference from the truth
pick's, and whether the rib sits where the truth pick put it (the keyed face pair).

`--insert K`: then, for the first K episodes, the insertion from each grasp (paired: the same
episode, nest, camera error and sensor-noise seed): the frozen search script and the locked
learned insertion (runs/insertion_ppo_r2_seed0@final, deterministic).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import (  # noqa: E402
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    camera_error,
    dump,
    quat_angle_deg,
    tilt_deg,
    weld_rel,
)

from polypanda.control.ik import top_down_quat  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv, _order  # noqa: E402
from polypanda.simulation.scenes import cube_yaw  # noqa: E402
from polypanda.simulation.workcell import _yaw_quat, belt_direction, queue_xy  # noqa: E402

SEED = 20261202
RUN = "runs/insertion_ppo_r2_seed0"


def belt_start(env: InsertionEnv, ep: dict) -> None:
    """InsertionEnv.simulate_pick up to the pick: the module on the belt, the robot facing the
    infeed, the conveyor ready."""
    line, d, ctl = env.line, env.data, env.ctl
    env._detach_hooks()
    line.reset_line(_order())
    env._layout(ep)
    mujoco.mj_forward(env.model, d)
    cfg = line.config
    travel = belt_direction(cfg)
    normal = np.array([-travel[1], travel[0]])
    heading = float(np.arctan2(travel[1], travel[0]))
    start = queue_xy(cfg)[0]
    p = env.part
    d.qpos[p.qpos:p.qpos + 7] = [*(start + ep["pick"]["lateral"] * normal),
                                 p.half_size[2] + cfg.belt_lift,
                                 *_yaw_quat(heading + ep["pick"]["yaw"])]
    d.qvel[p.qvel:p.qvel + 6] = 0.0
    mujoco.mj_forward(env.model, d)
    ctl.q_cmd, ctl.grip = ctl.home.copy(), GRIPPER_OPEN
    ctl.beliefs[ep["tester"]] = env.camera_belief(ep)
    line.conveyor.index()
    ctl.to_carry()
    ctl.swing_to(np.radians(cfg.infeed_angle))
    for _ in range(int(30.0 / ctl.dt)):
        if line.conveyor.ready:
            break
        ctl.step()
    if not line.conveyor.ready:
        raise RuntimeError("the conveyor did not bring the module")


def pick_aimed(env: InsertionEnv, name: str, err: np.ndarray, err_yaw: float) -> dict:
    """ScriptedTending.pick_for's moves, aimed at the module's true pose plus (err, err_yaw)."""
    ctl, d, cube = env.ctl, env.data, env.part
    c_true = d.xpos[cube.body].copy()
    rib_true = cube_yaw(d, cube)
    c = c_true.copy()
    c[:2] += err
    rib = rib_true + err_yaw
    ctl.rib_yaw = lambda _cube: rib          # what the camera says the rib's direction is
    try:
        grasp = ctl.keyed_grasp(cube, name)
    finally:
        del ctl.rib_yaw
    yaw, pick_turn = grasp
    z_carry = ctl.config.carry_height
    seed = ctl.q_cmd.copy()
    seed[6] -= pick_turn
    ctl.move_joints(ctl._solve([c[0], c[1], z_carry], top_down_quat(yaw), seed))
    ctl.vertical(c[:2], c[2], yaw)
    before = d.xpos[cube.body].copy()
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    pushed = d.xpos[cube.body][:2] - before[:2]
    tilt_grip = tilt_deg(d, cube.body)
    held = bool(env.line.attach(cube))
    g = weld_rel(env.model, d, env._weld, env._finger_qpos) if held else None
    ctl.vertical(c[:2], z_carry, yaw)
    q = ctl.carry.copy()
    q[0] += ctl.angle_of(c)
    ctl.move_joints(q, rate=1.0)
    hand = env.model.body("hand").id
    Rh = d.xmat[hand].reshape(3, 3)
    rib_hand = Rh.T @ d.xmat[cube.body].reshape(3, 3)[:, 0]
    return {"held": held, "attached_end": bool(env.line.attached(cube)),
            "aim_err_mm": [round(float(x) * 1000, 3) for x in err],
            "aim_err_yaw_deg": round(float(np.degrees(err_yaw)), 3),
            "pushed_mm": [round(float(x) * 1000, 3) for x in pushed],
            "tilt_at_grip_deg": round(tilt_grip, 3),
            "tilt_end_deg": round(tilt_deg(d, cube.body), 3),
            "module_z_end": round(float(d.xpos[cube.body][2]), 4),
            "rib_in_hand_deg": round(float(np.degrees(np.arctan2(rib_hand[1], rib_hand[0]))), 2),
            "grasp": g}


def compare(gt: dict | None, gc: dict | None) -> dict | None:
    if gt is None or gc is None:
        return None
    dp = (np.asarray(gc["rel_pos"]) - np.asarray(gt["rel_pos"])) * 1000
    return {"dpos_mm": [round(float(x), 4) for x in dp],
            "dpos_norm_mm": round(float(np.linalg.norm(dp)), 4),
            "drot_deg": round(quat_angle_deg(gt["rel_quat"], gc["rel_quat"]), 4)}


def picks(n: int, out: str) -> None:
    env = InsertionEnv(InsertionConfig())
    rows = []
    t0 = time.time()
    for i in range(n):
        ep = env.draw_episode(np.random.default_rng([SEED, i, 0]))
        err, err_yaw = camera_error(np.random.default_rng([SEED, i, 2]))
        belt_start(env, ep)
        tr = pick_aimed(env, ep["tester"], np.zeros(2), 0.0)
        belt_start(env, ep)
        ca = pick_aimed(env, ep["tester"], err, err_yaw)
        drib = None
        if tr["held"] and ca["held"]:
            drib = round((ca["rib_in_hand_deg"] - tr["rib_in_hand_deg"] + 180) % 360 - 180, 3)
        rows.append({"i": i, "episode": ep, "truth": tr, "camera": ca,
                     "diff": compare(tr["grasp"], ca["grasp"]), "rib_diff_deg": drib})
        print(i, ep["tester"], tr["held"], ca["held"], rows[-1]["diff"], drib,
              f"{time.time() - t0:.0f}s", flush=True)
    dump(out, {"seed": SEED, "rows": rows})


def inserts(picks_path: str, k: int, who: str, out: str) -> None:
    import json

    from polypanda.evaluation.insertion import NOISE_SEED, policy_env_config, run_policy, run_script
    data = json.loads(Path(picks_path).read_text())
    if who == "policy":
        from polypanda.evaluation.policies import load_run_policy
        env = InsertionEnv(policy_env_config(RUN))
        act = load_run_policy(f"{RUN}@final")
    else:
        env = InsertionEnv(InsertionConfig())
    rows = []
    t0 = time.time()
    for r in data["rows"][:k]:
        if not (r["truth"]["held"] and r["camera"]["held"]):
            continue
        row = {"i": r["i"], "tester": r["episode"]["tester"]}
        for which in ("truth", "camera"):
            ep = {**r["episode"], "grasp": r[which]["grasp"]}
            env.reset(seed=NOISE_SEED + r["i"], options={"episode": ep})
            res = run_policy(env, act) if who == "policy" else run_script(env, "search")
            row[which] = {key: res.get(key) for key in ("success", "failure", "seated",
                                                       "time_s", "peak_force")}
        rows.append(row)
        print(row, f"{time.time() - t0:.0f}s", flush=True)
    dump(out, {"who": who, "rows": rows})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--insert", choices=("search", "policy"))
    ap.add_argument("--picks")
    ap.add_argument("--k", type=int, default=60)
    a = ap.parse_args()
    if a.insert:
        inserts(a.picks, a.k, a.insert, a.out)
    else:
        picks(a.n, a.out)


if __name__ == "__main__":
    main()
