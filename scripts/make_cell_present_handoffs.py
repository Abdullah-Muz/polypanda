"""v4.2: a pool of the presentation skill's hand-offs from the cell's real states
(environments/cell_present.py, CellPresentConfig.variation.handoff_pool; docs/v4_2_present_env.md).

Each hand-off is what the cell hands to the present slot: the module just unloaded from a
tester's nest, held in the hand, the robot at the tester's rail stop in the carry posture. Per i,
from the stream [seed, i, k], exactly as scripts/make_cell_place_handoffs.py --fast makes the
place's (the fair cell's upstream, docs/v4_2_targets.md section 4.1): an InsertionEnv episode
(k = 0: tester A, B or C, moved and turned, its nest), the module seated and released (k = 1),
unloaded by the **speed-matched** compliant pull aimed at the camera's estimate of it (k = 2) under
the shared speed limits (probes/fs_common.limited with control/fast_scripts.FastScripts()), torque
scale 5; the cell's belief of its place in the hand is the grip's
(control/sensing.in_hand_from_grasp). Stored **before** the presentation (the place's pools keep
the state after it): the module's pose in the hand (rel_pos, rel_quat: in the hand body's frame),
the weld, the fingers, the belief, the tester. With the same seed the unloads are the place
pool's own (`cell_place_handoffs_train_v2.json` for seed 20261220: the same i, the same unload).

`--from-chain`: the same entries from the fair baselines' chain runs (probes/fs_chain.py
`--state`, e.g. results/v4/v42_fair_baselines/seatcheck/chain_{0,150}.json: the baselines'
development stream [20261210, i, k], from which the fair baseline's presentation was measured,
probes/fs_present.py), no simulation: the presentation's script-match stream (not an evaluation
set).

Usage:
  uv run python scripts/make_cell_present_handoffs.py --seed 20261220 --start 0 --n 300 \\
      --out part1.json     (and --start 300 --n 300 --out part2.json)
  uv run python scripts/make_cell_present_handoffs.py --merge part1.json part2.json \\
      --out data/handoff/cell_present_handoffs_train_v1.json
  uv run python scripts/make_cell_present_handoffs.py --from-chain \\
      results/v4/v42_fair_baselines/seatcheck/chain_0.json \\
      results/v4/v42_fair_baselines/seatcheck/chain_150.json \\
      --out data/handoff/cell_present_handoffs_fairdev_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))

HOW = ("the speed-matched compliant camera-aimed unload under the proposed speed limits with "
       "FastScripts() (probes/fs_common.limited, probes/fs_chain._unload), realistic sensing, "
       "grasp torque scale 5; the state before the presentation")


def _quat(R) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return [float(x) for x in q]


def entry(i: int, tester: str, s: dict, **extra) -> dict:
    """A pool entry from a chain state (rel_pos, rel_R, fingers, weld, belief_offset,
    belief_rib)."""
    return {"i": int(i), "tester": tester, **extra,
            "rel_pos": [float(x) for x in s["rel_pos"]], "rel_quat": _quat(s["rel_R"]),
            "fingers": [float(x) for x in s["fingers"]],
            "weld": [float(x) for x in s["weld"]],
            "belief_offset": [float(x) for x in s["belief_offset"]],
            "belief_rib": float(s["belief_rib"])}


def digest_of(handoffs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(handoffs, sort_keys=True).encode()).hexdigest()[:12]


def write(out: Path, head: dict, handoffs: list[dict], skipped: list[int]) -> None:
    digest = digest_of(handoffs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**head, "skipped": skipped, "digest": digest,
                               "handoffs": handoffs}, indent=1))
    print(f"{len(handoffs)} hand-offs, {len(skipped)} skipped, digest {digest}: {out}")


def from_chain(paths: list[Path], setting: str, out: Path) -> None:
    rows = [r for p in paths for r in json.loads(p.read_text())["rows"]]
    rows.sort(key=lambda r: r["i"])
    handoffs, skipped = [], []
    for r in rows:
        b = r["by"].get(setting, {})
        st = b.get("state")
        if st is None or st.get("belief_offset") is None or not b["unload"]["cleared"]:
            skipped.append(int(r["i"]))
            continue
        un = b["unload"]
        handoffs.append(entry(r["i"], r["tester"], st,
                              unload_time_s=un.get("time_unload_s"),
                              unload_peak_force=un.get("peak_force"),
                              belief_err_mm=un.get("belief_err_mm")))
    seed = json.loads(paths[0].read_text()).get("seed")
    write(out, {"seed": seed, "source": [str(p) for p in paths], "setting": setting,
                "how": "the fair baselines' chain states (probes/fs_chain.py --state)",
                "n": len(rows)}, handoffs, skipped)


def merge(parts: list[Path], out: Path) -> None:
    data = [json.loads(p.read_text()) for p in parts]
    if len({d["seed"] for d in data}) != 1:
        raise ValueError("the parts are from different seeds")
    data.sort(key=lambda d: d["start"])
    handoffs = [h for d in data for h in d["handoffs"]]
    skipped = [i for d in data for i in d["skipped"]]
    write(out, {"seed": data[0]["seed"], "start": data[0]["start"], "how": data[0]["how"],
                "n": sum(d["n"] for d in data)}, handoffs, skipped)


def generate(seed: int, start: int, n: int, out: Path) -> None:
    import bl_chain
    import fs_chain
    from bl_common import BeliefRecorder, make_env
    from fs_common import limited
    from pr_extract import seated_start

    from polypanda.control.fast_scripts import FastScripts
    bl_chain.SEED_CHAIN = seed               # (bl_chain.unload draws from [SEED_CHAIN, i, k])
    env = make_env(5.0)
    rec = BeliefRecorder(env.ctl)
    m, d = env.model, env.data
    handoffs, skipped, t0 = [], [], time.time()
    for i in range(start, start + n):
        ep = env.draw_episode(np.random.default_rng([seed, i, 0]))
        seated_start(env, ep, np.random.default_rng([seed, i, 1]))
        with limited(env.ctl, FastScripts()):
            un = fs_chain._unload(env, ep, i, rec)
        belief = rec.last
        if not (un["cleared"] and belief is not None):
            skipped.append(i)
            continue
        hand = m.body("hand").id
        Rh = d.xmat[hand].reshape(3, 3)
        s = {"rel_pos": Rh.T @ (d.xpos[env.part.body] - d.xpos[hand]),
             "rel_R": Rh.T @ d.xmat[env.part.body].reshape(3, 3),
             "fingers": [float(d.qpos[q]) for q in env._finger_qpos],
             "weld": [float(x) for x in m.eq_data[env._weld][:11]],
             "belief_offset": belief.offset, "belief_rib": belief.rib}
        handoffs.append(entry(i, ep["tester"], s, unload_time_s=un["time_unload_s"],
                              unload_peak_force=un["peak_force"],
                              unload_tilt_in_hand_deg=un["tilt_in_hand_1s_deg"],
                              belief_err_mm=un["belief_err_mm"]))
        print(i, ep["tester"], un["belief_err_mm"], f"{time.time() - t0:.0f}s", flush=True)
    write(out, {"seed": seed, "start": start, "n": n, "how": HOW}, handoffs, skipped)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merge", type=Path, nargs="+", help="join these parts into --out")
    ap.add_argument("--from-chain", type=Path, nargs="+",
                    help="convert fs_chain.py --state runs instead of simulating")
    ap.add_argument("--setting", default="chosen", help="the chain's setting (--from-chain)")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.out)
    elif a.from_chain:
        from_chain(a.from_chain, a.setting, a.out)
    else:
        if a.seed is None:
            ap.error("--seed is needed")
        generate(a.seed, a.start, a.n, a.out)


if __name__ == "__main__":
    main()
