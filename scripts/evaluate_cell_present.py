"""v4.2: the presentation env's scripted presentation against the cell's own, and the geometric
proxy against the rendered rule (docs/v4_2_present_env.md sections 4 and 3). Never an evaluation
set: the episodes come from a hand-off pool's entries in order (the training pool, or the fair
baselines' development stream converted by scripts/make_cell_present_handoffs.py --from-chain).

  reproduce: per hand-off, the env's ScriptedPresentPolicy (through the env's step loop) and
    TestCellController.present (evaluation/cell_present.CellScript) from the same start, both
    judged by the env (rendered rule and proxy); with --pair, the fair baseline's own recorded
    presentations (probes/fs_present.py's rows, by i) beside them.
  agreement: the scripted presentation with its final pose perturbed per episode (the base's
    swing, the wrist's turn, the hand's height: half the episodes a little, half widely, so the
    episodes straddle the premise's edges), captured through the env and judged both ways: the
    geometric proxy (premise, lighting, the label's white share from the ray cast) against the
    rendered rule (the premise and the cell's rule on the noisy image), and the rendered rule
    alone.

  MUJOCO_GL=egl uv run python scripts/evaluate_cell_present.py reproduce \\
      --pool data/handoff/cell_present_handoffs_fairdev_v1.json --n 100 --fast \\
      --pair results/v4/v42_fair_baselines/seatcheck/present.json --out <json>
  MUJOCO_GL=egl uv run python scripts/evaluate_cell_present.py agreement --n 300 --out <json>
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_present import (
    CellPresentConfig,
    CellPresentEnv,
    ScriptedPresentPolicy,
)
from polypanda.evaluation.cell_present import CellScript, run_actor, summary, wilson

SEED = 20261279          # the imaging noise's stream here (not an evaluation set's)
KEYS = ("success", "failure", "time_s", "drive_s", "capture_speed", "capture_wait_s", "white",
        "label_render", "label_proxy", "premise", "front_held", "steps", "wait_steps",
        "capture_blocked")


def make_env(pool: str | None, fast: bool, **variation) -> CellPresentEnv:
    cfg = CellPresentConfig(fast_scripts=fast)
    v = cfg.variation
    if pool:
        v = replace(v, handoff_pool=pool)
    if variation:
        v = replace(v, **variation)
    return CellPresentEnv(replace(cfg, variation=v).for_evaluation())


def _row(out: dict) -> dict:
    r = {k: out.get(k) for k in KEYS}
    r["view"] = out.get("view")
    return r


def reproduce(a) -> None:
    env = make_env(a.pool, a.fast)
    pol, cs = ScriptedPresentPolicy(env), CellScript(env)
    pair = {}
    if a.pair:
        for r in json.loads(Path(a.pair).read_text())["rows"]:
            pair[r["i"]] = r["by"].get("chosen") or next(iter(r["by"].values()))
    rows, t0 = [], time.time()
    for k, h in enumerate(env.pool[:a.n]):
        ep = {"handoff": h, "shift": [0.0, 0.0], "tilt": 0.0}
        seed = int(np.random.default_rng([SEED, k]).integers(2**31))
        t = time.time()
        e = run_actor(env, pol, ep, seed)
        t_env = time.time() - t
        c = cs.run(ep, seed)
        row = {"k": k, "i": h.get("i"), "tester": h["tester"], "env": _row(e), "cell": _row(c),
               "dq_max": float(np.abs(np.subtract(e["q_cmd_end"], c["q_cmd_end"])).max()),
               "wall_s": round(t_env, 3)}
        if h.get("i") in pair:
            p = pair[h["i"]]
            row["recorded"] = {"label_seen": p["label_seen"], "white": p["white"],
                               "time_s": p["time_s"], "capture_wait_s": p["capture_wait_s"],
                               "v_tcp_capture_mm_s": p["v_tcp_capture_mm_s"]}
        rows.append(row)
        print(k, h["tester"], e["success"], c["success"], e["time_s"], c["time_s"],
              e["drive_s"], round(1000 * e["capture_speed"], 2), e.get("white"),
              row.get("recorded", {}).get("time_s"), f"{time.time() - t0:.0f}s", flush=True)
    env.line.close()
    res = {"pool": a.pool, "fast": a.fast, "n": len(rows),
           "env": summary([r["env"] | {"drive_s": r["env"]["drive_s"]} for r in rows]),
           "cell": summary([r["cell"] for r in rows]),
           "agree_success": sum(r["env"]["success"] == r["cell"]["success"] for r in rows),
           "same_time": sum(r["env"]["time_s"] == r["cell"]["time_s"] for r in rows),
           "capture_speed_diff_max": max(abs(r["env"]["capture_speed"] - r["cell"]["capture_speed"])
                                         for r in rows),
           "dq_max": max(r["dq_max"] for r in rows), "rows": rows}
    if pair:
        rec = [r for r in rows if "recorded" in r]
        res["recorded"] = {
            "n": len(rec), "label_seen": sum(r["recorded"]["label_seen"] for r in rec),
            "same_slot_time": sum(abs(r["env"]["time_s"] + r["env"]["drive_s"]
                                      - r["recorded"]["time_s"]) < 1e-6 for r in rec),
            "same_capture_wait": sum(abs(r["env"]["capture_wait_s"]
                                         - r["recorded"]["capture_wait_s"]) < 1e-6 for r in rec),
            "capture_speed_diff_mm_s_max": max(abs(1000 * r["env"]["capture_speed"]
                                                   - r["recorded"]["v_tcp_capture_mm_s"])
                                               for r in rec)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


class PerturbedScript(ScriptedPresentPolicy):
    """The scripted presentation with its final pose moved by (swing, wrist) rad and the hand's
    height by `dz` m (the height moved by the height action during the swing)."""

    def __init__(self, env, swing: float, wrist: float, dz: float) -> None:
        super().__init__(env)
        self.d_swing, self.d_wrist, self.dz = swing, wrist, dz
        self.max_dz = env.config.action.max_dz

    def goal(self, q_cmd, rib):
        q = super().goal(q_cmd, rib)
        q[0] += self.d_swing
        q[6] = float(np.clip(q[6] + self.d_wrist, self.lo, self.hi))
        return q

    def __call__(self, obs):
        a = super().__call__(obs)
        done = self.k - 1
        n = int(np.ceil(abs(self.dz) / self.max_dz))
        if done < n and a[3] < 0:
            left = abs(self.dz) - done * self.max_dz
            a[2] = np.sign(self.dz) * min(1.0, left / self.max_dz)
        return a


def agreement(a) -> None:
    env = make_env(a.pool, True)
    rng = np.random.default_rng([SEED, 1])
    rows, t0 = [], time.time()
    for k in range(a.n):
        h = env.pool[k % len(env.pool)]
        ep = {"handoff": h, "shift": [0.0, 0.0], "tilt": 0.0}
        wide = k % 2 == 1
        if wide:
            sw, wr, dz = (np.radians(rng.uniform(-1.5, 1.5)), np.radians(rng.uniform(-25, 25)),
                          rng.uniform(-0.008, 0.008))
        else:
            sw, wr, dz = (np.radians(rng.normal(0, 0.15)), np.radians(rng.normal(0, 3.0)),
                          float(np.clip(rng.normal(0, 0.002), -0.008, 0.008)))
        env.config = replace(env.config, action=replace(env.config.action, interlock=False))
        pol = PerturbedScript(env, sw, wr, dz)
        seed = int(rng.integers(2**31))
        out = run_actor(env, pol, ep, seed)
        geo = bool(out.get("label_proxy"))
        ren = bool(out.get("premise") and out.get("label_render"))
        rows.append({"k": k, "wide": wide, "swing_deg": float(np.degrees(sw)),
                     "wrist_deg": float(np.degrees(wr)), "dz_mm": 1000 * dz,
                     "proxy": geo, "render": ren, "rule_alone": bool(out.get("label_render")),
                     **_row(out)})
        if k % 25 == 0:
            print(k, f"{time.time() - t0:.0f}s", flush=True)
    env.line.close()
    n = len(rows)
    both = sum(r["proxy"] and r["render"] for r in rows)
    neither = sum(not r["proxy"] and not r["render"] for r in rows)
    agree = both + neither
    alone = sum(r["rule_alone"] == r["proxy"] for r in rows)
    res = {"n": n, "agree": agree, "agree_wilson95": [round(x, 4) for x in wilson(agree, n)],
           "both_seen": both, "neither": neither,
           "proxy_only": sum(r["proxy"] and not r["render"] for r in rows),
           "render_only": sum(r["render"] and not r["proxy"] for r in rows),
           "premise": sum(bool(r["premise"]) for r in rows),
           "rule_alone_says_label": sum(r["rule_alone"] for r in rows),
           "rule_alone_false_label": sum(r["rule_alone"] and not r["premise"] for r in rows),
           "rule_alone_agrees_with_proxy": alone,
           "success_env": sum(bool(r["success"]) for r in rows), "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reproduce")
    r.add_argument("--pool")
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--fast", action="store_true")
    r.add_argument("--pair")
    r.add_argument("--out", required=True)
    g = sub.add_parser("agreement")
    g.add_argument("--pool")
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    {"reproduce": reproduce, "agreement": agreement}[a.cmd](a)


if __name__ == "__main__":
    main()
