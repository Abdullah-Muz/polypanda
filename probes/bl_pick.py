"""v4.2 fair baselines: the keyed pick off the conveyor, camera-aimed, and the insertion from its
grasps (docs/v4_2_baselines.md, section 4).

`picks`: per episode i (InsertionEnv.draw_episode from [SEED_PICK, i, 0]: the tester the module is
for, its nest and the camera's error on it, the belt's placement noise +-3 mm across and +-5 deg),
from the same start as InsertionEnv.simulate_pick (the module on the belt, the robot facing the
infeed): the cell's keyed pick (ScriptedTending.pick_for) aimed at the truth and, from the same
start again, aimed at the camera's estimate ([SEED_PICK, i, 2]; control/sensing.CameraModel),
every grasp engaging the weld with `--torquescale`. Recorded: held (the weld engaged and still
holding in the carry posture), the rib in the hand against the truth pick's (right way round: within
45 deg), the grasp (the module's pose in the hand) against the truth pick's, the cell's belief of
it against the truth (sensing.in_hand_from_grasp).

`inserts`: for the first K episodes held both ways, the insertion from each grasp, paired (the
same episode, nest, camera error and sensor-noise seed): the frozen search script and the locked
learned insertion (runs/insertion_ppo_r2_seed0@final, deterministic), every episode's weld
engaged with `--torquescale` (InsertionEnv.setup).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from bl_common import CAMERA, SEED_PICK, BeliefRecorder, dump, make_env, stiff, tilt_deg
from pr_pick import belt_start

from polypanda.control.sensing import in_hand_truth
from polypanda.environments.insertion import InsertionConfig, InsertionEnv
from polypanda.simulation.scenes import cube_yaw

RUN = "runs/insertion_ppo_r2_seed0"


def weld(env) -> dict:
    eq = env.model.eq_data[env._weld]
    return {"rel_pos": [float(x) for x in eq[3:6]], "rel_quat": [float(x) for x in eq[6:10]],
            "fingers": [float(env.data.qpos[a]) for a in env._finger_qpos]}


def pick(env, ep: dict, seen, rec: BeliefRecorder) -> dict:
    ctl, d, cube = env.ctl, env.data, env.part
    rec.last = None
    before = d.xpos[cube.body].copy()
    t0 = float(d.time)
    if seen is None:
        ctl.pick_for(cube, ep["tester"])
    else:
        ctl.pick_for(cube, ep["tester"], seen)
    t1 = float(d.time)
    held = bool(env.line.attached(cube))
    hand = env.model.body("hand").id
    Rh = d.xmat[hand].reshape(3, 3)
    rib_hand = Rh.T @ d.xmat[cube.body].reshape(3, 3)[:, 0]
    out = {"held": held, "time_s": round(t1 - t0, 2), "tilt_end_deg": round(tilt_deg(d, cube.body), 3),
           "rib_in_hand_deg": round(float(np.degrees(np.arctan2(rib_hand[1], rib_hand[0]))), 2),
           "start_xy": [float(x) for x in before[:2]], "grasp": weld(env) if held else None}
    if held and rec.last is not None:
        truth = in_hand_truth(ctl, cube)
        out["true_offset_mm"] = [round(float(x) * 1000, 3) for x in truth.offset]
        out["belief_offset_mm"] = [round(float(x) * 1000, 3) for x in rec.last.offset]
        rel = (truth.rib - rec.last.rib + np.pi) % (2 * np.pi) - np.pi
        out["belief_rib_err_deg"] = round(float(np.degrees(rel)), 3)
    return out


def picks(n: int, start: int, torquescale: float, out: str) -> None:
    env = make_env(torquescale, pool=None, config=InsertionConfig())
    rec = BeliefRecorder(env.ctl)
    rows, t0 = [], time.time()
    for i in range(start, start + n):
        ep = env.draw_episode(np.random.default_rng([SEED_PICK, i, 0]))
        belt_start(env, ep)
        tr = pick(env, ep, None, rec)
        belt_start(env, ep)
        seen = CAMERA.see(env.data, env.part, np.random.default_rng([SEED_PICK, i, 2]))
        err = [round(float(x) * 1000, 3) for x in seen[0][:2] - env.data.xpos[env.part.body][:2]]
        err_yaw = round(float(np.degrees(seen[1] - cube_yaw(env.data, env.part))), 3)
        ca = pick(env, ep, seen, rec)
        row = {"i": i, "episode": ep, "camera_err_mm": err, "camera_err_yaw_deg": err_yaw,
               "truth": tr, "camera": ca}
        if tr["held"] and ca["held"]:
            dp = (np.asarray(ca["grasp"]["rel_pos"]) - np.asarray(tr["grasp"]["rel_pos"])) * 1000
            row["dpos_mm"] = [round(float(x), 4) for x in dp]
            row["rib_diff_deg"] = round((ca["rib_in_hand_deg"] - tr["rib_in_hand_deg"] + 180)
                                        % 360 - 180, 3)
        rows.append(row)
        print(i, ep["tester"], tr["held"], ca["held"], row.get("dpos_mm"), row.get("rib_diff_deg"),
              f"{time.time() - t0:.0f}s", flush=True)
    dump(out, {"seed": SEED_PICK, "torquescale": torquescale, "rows": rows})


def inserts(paths: list[str], k: int, who: str, torquescale: float, out: str) -> None:
    from polypanda.evaluation.insertion import NOISE_SEED, policy_env_config, run_policy, run_script
    data = [r for p in paths for r in json.loads(Path(p).read_text())["rows"]]
    if who == "policy":
        from polypanda.evaluation.policies import load_run_policy
        env = InsertionEnv(policy_env_config(RUN))
        act = load_run_policy(f"{RUN}@final")
    else:
        env = InsertionEnv(InsertionConfig())
    stiff(env, torquescale)
    rows, t0 = [], time.time()
    for r in data:
        if len(rows) >= k:
            break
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
    dump(out, {"who": who, "torquescale": torquescale, "run": RUN if who == "policy" else None,
               "rows": rows})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--torquescale", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--insert", choices=("search", "policy"))
    ap.add_argument("--picks", nargs="+")
    ap.add_argument("--k", type=int, default=100)
    a = ap.parse_args()
    if a.insert:
        inserts(a.picks, a.k, a.insert, a.torquescale, a.out)
    else:
        picks(a.n, a.start, a.torquescale, a.out)


if __name__ == "__main__":
    main()
