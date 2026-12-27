"""v4.2 cell, check 7 (docs/v4_2_cell.md, decision 7): the locked learned place's carried-away
module in the smoke shifts (seed 4, 6 modules: the fifth module, from the drawer B, into PASS
pocket 4, held unreleased for the place's 15 s budget in both the lw and the svf shift).

Never an evaluation set's hand-off (no place_dev/final/stretch pool): the hand-offs are the
cell's own, captured in a development shift, and the place's TRAINING pool (its run's
env_config.yaml: data/handoff/cell_place_handoffs_train_v2.json).

  capture   the v4.2 cell of seed 0 (non-binding stand-ins for the unlocked skills), svf,
            seed 4, 6 modules, as the smoke shift ran: at every PASS or REWORK place the
            hand-off as the place env stores one (the arm, the fingers, the module in the hand
            and its weld, the cell's in-hand belief), the tray's other modules (as an episode's
            neighbours: pocket, offset, yaw), the live outcome, and per policy step the true
            state (the module's bottom over the pocket's floor, its offset from the pocket's
            centre in the tray frame, its tilt, held, the tray force). Stops after module
            `--until`'s place.
  replay    each captured hand-off as an explicit episode of the place env's own scene
            (CellPlaceEnv(run's env config, for_evaluation)), the locked policies of `--seeds`
            and the fair script, `--draws` noise seeds each (the pocket's camera estimate).
  chain     the same shift: the module in its nest after each insertion and before each
            unload, the unload's camera estimate, and after every grasp the in-hand belief's
            error (where a hand-off's error comes from).
  sweep     the training pool's hand-offs from `--tester` into PASS `--pocket` (filled before
            it), the module moved in the hand by `--errors-mm` (the belief kept): the place
            against the in-hand belief's error.

  uv run python probes/c7_place_pocket4.py capture --out results/v4/v42_cell/check7/capture.json
  uv run python probes/c7_place_pocket4.py replay --capture ... --out ...
  uv run python probes/c7_place_pocket4.py chain --out ...
  uv run python probes/c7_place_pocket4.py sweep --script --out ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from polypanda.control import cell_actors as ca  # noqa: E402
from polypanda.evaluation import v42_cell as vc  # noqa: E402

RUN = "runs/cell_place_r2_seed{seed}@final"
VISIT = "results/v4/v42_cell/smoke/visit_times_v42_seed0.json"


def _quat(R) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return [float(x) for x in q]


class Stop(Exception):
    pass


# --- capture ---------------------------------------------------------------------------------
def tray_state(ctl, part, where: str) -> tuple[list[dict], dict]:
    """The tray's other modules as an episode's neighbours (in the pocket frames of the true
    tray), and the tray's pose against its nominal one."""
    cell, d, m = ctl.cell, ctl.d, ctl.m
    which = "pass" if where == "pass_tray" else "rework"
    out = []
    root = m.body(where).id
    R = d.xmat[root].reshape(3, 3)
    tray_yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    for c in cell.cubes:
        if c is part or cell.module_of(c) is None:
            continue
        j = cell.pocket_of(c, which=which)
        if j is None:
            continue
        centre = np.asarray(cell.tray(which)[j], dtype=float)
        rel = R[:2, :2].T @ (d.xpos[c.body][:2] - centre)
        Rc = d.xmat[c.body].reshape(3, 3)
        yaw = float(np.arctan2(Rc[1, 0], Rc[0, 0])) - tray_yaw
        quarter = int(np.round(yaw / (np.pi / 2))) % 4
        rest = float((yaw - quarter * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi)
        out.append({"pocket": int(j), "offset": [float(x) for x in rel], "yaw": rest,
                    "quarter": quarter})
    return sorted(out, key=lambda n: n["pocket"]), {"yaw_deg": round(np.degrees(tray_yaw), 3)}


def handoff_of(ctl, part) -> dict:
    """The hand-off as make_cell_place_handoffs.Presenter.handoff stores one."""
    m, d, cell = ctl.m, ctl.d, ctl.cell
    hand = m.body("hand").id
    Rh = d.xmat[hand].reshape(3, 3)
    weld = m.equality(f"assist{cell.cubes.index(part)}").id
    fq = [int(m.joint(f"finger_joint{k}").qposadr[0]) for k in (1, 2)]
    b = ctl.belief_in_hand(part)
    return {"arm_q": [float(x) for x in d.qpos[ctl.arm.arm_qpos]],
            "q_cmd": [float(x) for x in ctl.q_cmd],
            "fingers": [float(d.qpos[a]) for a in fq],
            "rel_pos": [float(x) for x in Rh.T @ (d.xpos[part.body] - d.xpos[hand])],
            "rel_quat": _quat(Rh.T @ d.xmat[part.body].reshape(3, 3)),
            "weld": [float(x) for x in m.eq_data[weld][:11]],
            "belief_offset": [float(x) for x in b.offset], "belief_rib": float(b.rib),
            "rail": float(d.qpos[cell.rail.joint_qpos])}


def true_state(env, obs) -> dict:
    """The module against its true pocket now (the env's own seat measures), and what the
    policy is told of the module (its believed bottom centre in the believed target frame)."""
    from polypanda.environments.cell_place import OBS_SLICES
    s = env.seat()
    return {"t": round(float(env.data.time), 3), "held": bool(env.line.attached(env.part)),
            "gap_mm": round(1000 * float(s["gap"]), 2),
            "xy_mm": [round(1000 * float(x), 2) for x in s["xy"]],
            "tilt_deg": round(float(s["tilt"]), 2), "square_deg": round(float(s["square_deg"]), 2),
            "seated": bool(s["seated"]), "force": round(float(env._last_force), 2),
            "obs_module": [round(float(x), 4) for x in obs[OBS_SLICES["module"]]],
            "obs_force": [round(float(x), 2) for x in obs[OBS_SLICES["force"]]]}


def capture(a) -> None:
    import torch

    from polypanda.evaluation.test_cell import run_shift
    torch.set_num_threads(1)
    cell = vc.resolve("v42_seed0", candidates=True)
    kw = vc.build_kwargs(vc.run_kwargs(cell, a.n, a.seed, visit_times=a.visit_times))
    caught: list[dict] = []
    orig = ca.PolicyPlace.place

    def place(self, ctl, part, target):
        where, rec = target["where"], target.get("record")
        item = {"module": None if rec is None else rec.index, "where": where,
                "pocket": target["pocket"], "t": round(ctl.now, 2)}
        if where in ("pass_tray", "rework_tray"):
            item["handoff"] = handoff_of(ctl, part)
            item["neighbours"], item["tray"] = tray_state(ctl, part, where)
        steps: list[dict] = []
        self.env(ctl)                       # (the env and the policy, loaded on first use)
        act = self._act

        def watched(obs):
            a_ = act(obs)
            steps.append({**true_state(self._env, obs),
                          "action": [round(float(x), 3) for x in np.asarray(a_).ravel()]})
            return a_
        self._act = act if where == "fail_bin" else watched
        try:
            out = orig(self, ctl, part, target)
        finally:
            self._act = act
        item["live"] = out
        item["steps"] = steps
        caught.append(item)
        print(f"module {item['module']} -> {where} {target['pocket']}: {out.get('skill')}",
              flush=True)
        if rec is not None and rec.index == a.until:
            raise Stop
        return out

    ca.PolicyPlace.place = place
    t = time.perf_counter()
    try:
        run_shift(**kw)
    except Stop:
        pass
    finally:
        ca.PolicyPlace.place = orig
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"what": "check 7 capture", "seed": a.seed, "n": a.n,
                                 "cell": "v42_seed0 (non-binding)", "visit_times": a.visit_times,
                                 "wall_s": round(time.perf_counter() - t, 1),
                                 "places": caught}, indent=1))
    print(f"wrote {a.out} ({len(caught)} places, {time.perf_counter() - t:.0f} s)")


# --- where the in-hand error comes from ---------------------------------------------------------
def chain(a) -> None:
    """The same shift, the module's pose in its nest after each insertion and before each
    unload (in the nest body's frame, mm and deg), the camera's estimate the unload is aimed at
    against the truth, and after every grasp the cell's in-hand belief against the truth."""
    import torch

    from polypanda.control.sensing import in_hand_truth
    from polypanda.control.test_cell import TestCellController as T
    from polypanda.evaluation.test_cell import run_shift
    torch.set_num_threads(1)
    cell = vc.resolve(a.cell, candidates=True)
    kw = vc.build_kwargs(vc.run_kwargs(cell, a.n, a.seed, visit_times=a.visit_times))
    log: list[dict] = []

    def in_nest(ctl, part, name) -> dict:
        mach = ctl.cell.machines[name]
        nest = getattr(mach, "nest_body", mach.body)
        R = ctl.d.xmat[nest].reshape(3, 3)
        rel = R.T @ (ctl.d.xpos[part.body] - ctl.d.xpos[nest])
        Rp = R.T @ ctl.d.xmat[part.body].reshape(3, 3)
        return {"xy_mm": [round(1000 * float(x), 2) for x in rel[:2]],
                "z_mm": round(1000 * float(rel[2]), 2),
                "yaw_deg": round(float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0]))), 2),
                "tilt_deg": round(float(np.degrees(np.arccos(np.clip(Rp[2, 2], -1, 1)))), 2)}

    o_insert, o_unload, o_grasped = T.insert, T.unload, T.grasped

    def insert(self, part, name, rec):
        ok = o_insert(self, part, name, rec)
        log.append({"t": round(self.now, 2), "event": "inserted", "module": rec.index,
                    "tester": name, "seated": ok, **in_nest(self, part, name)})
        return ok

    def unload(self, cube, name=None, pull=None, seen=None):
        if name is not None:
            k = self.cell.module_of(cube)
            e = {"t": round(self.now, 2), "event": "before unload", "module": k, "tester": name,
                 **in_nest(self, cube, name)}
            if seen is None:
                seen = self.seen(cube)
            if seen is not None:
                e["seen_err_mm"] = [round(1000 * float(x), 2)
                                    for x in (np.asarray(seen[0])[:2]
                                              - self.d.xpos[cube.body][:2])]
            log.append(e)
        return o_unload(self, cube, name, pull, seen)

    def grasped(self, cube, centre, faces, tcp_pose=None):
        o_grasped(self, cube, centre, faces, tcp_pose)
        b = self.in_hand[cube.body]
        t = in_hand_truth(self, cube)
        log.append({"t": round(self.now, 2), "event": "grasped",
                    "module": self.cell.module_of(cube),
                    "rail": round(float(self.d.qpos[self.cell.rail.joint_qpos]), 3),
                    "belief_err_mm": [round(1000 * float(x), 2)
                                      for x in np.asarray(t.offset) - np.asarray(b.offset)],
                    "rib": round(float(b.rib), 3)})

    T.insert, T.unload, T.grasped = insert, unload, grasped
    try:
        out = run_shift(**kw)
    finally:
        T.insert, T.unload, T.grasped = o_insert, o_unload, o_grasped
    for e in log:
        print(json.dumps(e))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"what": "check 7 chain", "cell": a.cell, "seed": a.seed,
                                 "n": a.n, "log": log, "doors": out["doors"]}, indent=1))


# --- replay in the env's own scene -------------------------------------------------------------
def make(seed: int):
    from polypanda.environments.cell_place import CellPlaceEnv
    actor = ca.PolicyPlace(RUN.format(seed=seed))
    env = CellPlaceEnv(actor.env_config())
    return env, actor.load_policy()


def episode_of(item: dict) -> dict:
    h = {k: v for k, v in item["handoff"].items() if k != "rail"}
    return {"target": {"where": item["where"], "pocket": item["pocket"]},
            "neighbours": item["neighbours"], "tray": {"offset": [0.0, 0.0], "turn": 0.0},
            "handoff": h}


def _full_target(env, ep: dict) -> dict:
    xy, floor = env._nominal_target(ep["target"]["where"], ep["target"]["pocket"])
    ep = dict(ep)
    ep["target"] = {**ep["target"], "xy": [float(x) for x in xy], "floor": floor}
    return ep


def one(env, act, ep: dict, draw: int, script: bool = False) -> dict:
    from polypanda.evaluation.cell_place import run_policy, run_script
    env.reset(seed=draw, options={"episode": _full_target(env, ep)})
    out = run_script(env) if script else run_policy(env, act)
    keep = ("success", "failure", "seated", "released", "time_s", "steps", "peak_force")
    return {k: out.get(k) for k in keep}


def belief_error_mm(env, ep: dict) -> list[float]:
    """The cell's in-hand belief against the truth at the episode's start (TCP frame, mm)."""
    from polypanda.control.sensing import in_hand_truth
    env.reset(seed=0, options={"episode": _full_target(env, ep)})
    truth = in_hand_truth(env.ctl, env.part)
    return [round(1000 * float(x), 2) for x in np.asarray(truth.offset)
            - np.asarray(env.belief_hand.offset)]


def summarise(rows: list[dict]) -> dict:
    return {"n": len(rows), "success": sum(bool(r["success"]) for r in rows),
            "failures": dict(Counter(r["failure"] for r in rows if not r["success"]))}


def replay(a) -> None:
    import torch
    torch.set_num_threads(1)
    cap = json.loads(a.capture.read_text())
    items = [p for p in cap["places"] if p["where"] != "fail_bin"]
    res: dict = {"what": "check 7 replay", "capture": str(a.capture), "draws": a.draws,
                 "rows": []}
    t = time.perf_counter()
    for seed in a.seeds:
        env, act = make(seed)
        for it in items:
            ep = episode_of(it)
            err = belief_error_mm(env, ep)
            for script in ([False, True] if seed == a.seeds[0] else [False]):
                rows = [one(env, act, ep, k, script) for k in range(a.draws)]
                r = {"actor": "script" if script else f"seed{seed}", "module": it["module"],
                     "where": it["where"], "pocket": it["pocket"],
                     "live": (it["live"].get("skill") or {}).get("failure", "ok"),
                     "belief_error_mm": err, **summarise(rows), "episodes": rows}
                res["rows"].append(r)
                print(f"{r['actor']:7s} module {it['module']} {it['where']} {it['pocket']} "
                      f"(live: {r['live']}; belief error {err} mm): "
                      f"{r['success']}/{r['n']} {r['failures']} "
                      f"[{time.perf_counter() - t:.0f} s]", flush=True)
        env.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


# --- the place against the in-hand belief's error (the training pool) ---------------------
def sweep(a) -> None:
    """The training pool's hand-offs from `--tester` into PASS `--pocket` (filled before it),
    **the module moved in the hand** by each of `--errors-mm` along the hand's x (the finger
    pads' direction: its pose in the hand and the grasp weld), the cell's belief kept: the
    belief's error (truth minus belief) grows by that much, as in the captured hand-off (-4.3
    mm there), while what the policy is told stays in its training range. (Shifting the belief
    instead would show it an in-hand belief it never saw in training: x within 0.14 mm.)"""
    import torch
    torch.set_num_threads(1)
    res: dict = {"what": "check 7 sweep: the module moved in the hand", "tester": a.tester,
                 "pocket": a.pocket, "n": a.n, "errors_mm": a.errors_mm, "rows": []}
    t = time.perf_counter()
    for seed in a.seeds:
        env, act = make(seed)
        hs = [h for h in env.pool if h["tester"] == a.tester]
        rng = np.random.default_rng([a.stream, 0])        # (the same hand-offs for every seed)
        pick = rng.choice(len(hs), size=min(a.n, len(hs)), replace=False)
        actors = [False, True] if (a.script and seed == a.seeds[0]) else [False]
        for script in actors:
            for e in a.errors_mm:
                rows = []
                for k, i in enumerate(pick):
                    h = dict(hs[int(i)])
                    h["rel_pos"] = [h["rel_pos"][0] + e / 1000.0, *h["rel_pos"][1:]]
                    weld = list(h["weld"])
                    weld[3] += e / 1000.0          # (the weld's pose of the module in the hand)
                    h["weld"] = weld
                    ep = {"target": {"where": "pass_tray", "pocket": a.pocket},
                          "neighbours": [{"pocket": j, "offset": [0.0, 0.0], "yaw": 0.0,
                                          "quarter": 0} for j in range(a.pocket)],
                          "tray": {"offset": [0.0, 0.0], "turn": 0.0}, "handoff": h}
                    rows.append({"handoff": int(h["i"]), **one(env, act, ep, k, script)})
                r = {"actor": "script" if script else f"seed{seed}", "error_mm": e,
                     **summarise(rows), "episodes": rows}
                res["rows"].append(r)
                print(f"{r['actor']:7s} module moved {e:+.1f} mm: {r['success']}/{r['n']} "
                      f"{r['failures']} [{time.perf_counter() - t:.0f} s]", flush=True)
        env.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--seed", type=int, default=4)
    c.add_argument("--n", type=int, default=6)
    c.add_argument("--until", type=int, default=4)
    c.add_argument("--visit-times", default=VISIT)
    c.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("chain")
    k.add_argument("--cell", default="v42_seed0")
    k.add_argument("--seed", type=int, default=4)
    k.add_argument("--n", type=int, default=6)
    k.add_argument("--visit-times", default=VISIT)
    k.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("replay")
    r.add_argument("--capture", type=Path, required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--draws", type=int, default=10)
    r.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("sweep")
    w.add_argument("--tester", default="TB")
    w.add_argument("--pocket", type=int, default=4)
    w.add_argument("--n", type=int, default=8)
    w.add_argument("--errors-mm", type=float, nargs="+",
                   default=[-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
    w.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    w.add_argument("--script", action="store_true")
    w.add_argument("--stream", type=int, default=20261208)
    w.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.cmd in ("capture", "chain") and a.seed in vc.FINAL_SEEDS:
        p.error("never a final shift")
    {"capture": capture, "chain": chain, "replay": replay, "sweep": sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
