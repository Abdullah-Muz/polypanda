"""v4.2 pick for insertion: running CellPickEnv's episodes, and judging a pick downstream by the
insertion it leads to (docs/v4_2_pick_env.md; docs/v4_2_plan.md section 4.2).

- `baseline_episode(env, i)`: episode i of the fair baselines' pick stream
  (docs/v4_2_baselines.md section 4.2, probes/bl_pick.py: InsertionEnv.draw_episode from
  [SEED_PICK, i, 0], the camera's error on the module from [SEED_PICK, i, 2]), so a pick in the
  env pairs with the baselines' own pick of the same module.
- `run_actor(env, ep, act, seed)`: one episode by a policy (obs -> action), e.g. the env's
  ScriptedPickPolicy or a trained run's; `run_cell_script(env, ep)`: the cell's own keyed pick
  (ScriptedTending.pick_for, aimed at the camera's estimate) on the env's controller from the
  episode's same start, judged by the env (the reference the scripted policy reproduces).
- `Downstream`: the insertion from the grasp a pick left (the frozen search script and the locked
  learned insertion, `insertion_ppo_r2_seed0@final`, deterministic), on the pick's own
  InsertionEnv episode (its tester, nest and camera error), the weld at the pick's torque scale,
  the insertion's sensor noise seeded as its evaluation seeds it (NOISE_SEED + i): probes/
  bl_pick.py's `inserts`, as a helper.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from polypanda.control.sensing import CameraModel
from polypanda.environments.cell_pick import INSERTION_KEYS, CellPickEnv
from polypanda.environments.insertion import InsertionConfig, InsertionEnv

SEED_PICK = 20261211          # the fair baselines' pick stream (probes/bl_common.py)
LOCKED_INSERTION = "runs/insertion_ppo_r2_seed0"
INSERT_KEYS = ("success", "failure", "seated", "time_s", "peak_force")


def baseline_episode(env: CellPickEnv, i: int, seed: int = SEED_PICK) -> dict:
    """Episode i of the baselines' pick stream (probes/bl_pick.py): InsertionEnv's draw from
    [seed, i, 0], the camera's error on the module on the belt from [seed, i, 2]."""
    from types import SimpleNamespace
    ep = InsertionEnv.draw_episode(SimpleNamespace(config=env.ins_config, pool=None),
                                   np.random.default_rng([seed, i, 0]))
    e, yaw = CameraModel().draw(np.random.default_rng([seed, i, 2]))
    ep["seen_err"] = {"xy": [float(e[0]), float(e[1])], "yaw": float(yaw)}
    ep["unreadable"], ep["rib_turn"] = False, 0
    return ep


def run_actor(env: CellPickEnv, ep: dict, act, seed: int | None = None) -> dict:
    """One episode of `ep` by policy `act` (obs -> action): the outcome, its return and the
    reward terms summed."""
    obs, _ = env.reset(seed=seed, options={"episode": ep})
    total, terms = 0.0, {}
    while True:
        obs, r, term, trunc, info = env.step(act(obs))
        total += r
        for k, v in info["reward_terms"].items():
            terms[k] = terms.get(k, 0.0) + v
        if term or trunc:
            break
    out = dict(info["outcome"])
    out["return"] = round(total, 3)
    out["reward_terms"] = {k: round(v, 3) for k, v in terms.items()}
    return out


def run_cell_script(env: CellPickEnv, ep: dict) -> dict:
    """The cell's own keyed pick (ScriptedTending.pick_for, aimed at the camera's estimate) on
    the env's controller, from the episode's start (env.setup), judged by the env."""
    env.setup(ep)
    env.episode = ep
    tester = None if ep.get("unreadable") else ep["tester"]
    seen = env.belt_estimate(ep)
    env._begin_pick(tester, seen)
    # the env counts the module as the robot's once held (its external force), as its own
    # grasp cycle does: the cell's grip hook (ScriptedCell.grasped, right after the weld)
    env.ctl.grasped = lambda cube, centre, faces: env._set_held(env.line.attached(cube))
    try:
        if tester is None:
            env.ctl.pick(env.part, seen)
        else:
            env.ctl.pick_for(env.part, tester, seen)
    finally:
        del env.ctl.grasped
    env._set_held(env.line.attached(env.part))
    env.finished = True
    out = env.outcome()
    env._detach_hooks()
    return out


def insertion_episode(ep: dict, grasp: dict) -> dict:
    """The pick's InsertionEnv episode with the grasp the pick left."""
    return {**{k: ep[k] for k in INSERTION_KEYS}, "grasp": grasp}


class Downstream:
    """The insertion from a pick's grasp, by the frozen search script ("search") or the locked
    learned insertion ("policy", `run`'s final checkpoint, deterministic), each with the weld at
    `torquescale` (the pick's: 5 for v4.2)."""

    def __init__(self, torquescale: float = 5.0, run: str = LOCKED_INSERTION) -> None:
        self.torquescale, self.run = float(torquescale), run
        self._envs: dict = {}
        self._act = None

    def env(self, who: str) -> InsertionEnv:
        if who not in ("search", "policy"):
            raise ValueError(f"who must be 'search' or 'policy', not {who!r}")
        if who not in self._envs:
            from polypanda.evaluation.insertion import policy_env_config
            cfg = policy_env_config(self.run) if who == "policy" else InsertionConfig()
            env = InsertionEnv(cfg)
            env.line.config = replace(env.line.config, grasp_torquescale=self.torquescale)
            self._envs[who] = env
        return self._envs[who]

    def act(self):
        if self._act is None:
            from polypanda.evaluation.policies import load_run_policy
            self._act = load_run_policy(f"{self.run}@final")
        return self._act

    def insert(self, ep: dict, grasp: dict, who: str, noise_seed: int) -> dict:
        """The insertion of pick episode `ep` from `grasp`, by `who`; its outcome's keys."""
        from polypanda.evaluation.insertion import run_policy, run_script
        env = self.env(who)
        env.reset(seed=noise_seed, options={"episode": insertion_episode(ep, grasp)})
        res = run_policy(env, self.act()) if who == "policy" else run_script(env, "search")
        return {k: res.get(k) for k in INSERT_KEYS}


# --- summaries ------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f} % ({100 * lo:.1f}-{100 * hi:.1f})"


def quantiles(xs, qs=(50, 90, 100)) -> list[float] | None:
    xs = [x for x in xs if x is not None]
    return [round(float(np.percentile(xs, q)), 3) for q in qs] if xs else None


def mcnemar(gained: int, lost: int) -> float:
    """Exact two-sided McNemar p on the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    p = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize_picks(outs: list[dict]) -> dict:
    """Held, right way round, success, offset in the hand, time, force: the pick's measures."""
    n = len(outs)
    return {"n": n,
            "success": rate(sum(o["success"] for o in outs), n),
            "held": rate(sum(o["held"] for o in outs), n),
            "right_way": rate(sum(o["right_way"] for o in outs), n),
            "failures": {f: sum(o["failure"] == f for o in outs)
                         for f in sorted({o["failure"] for o in outs if o["failure"]})},
            "offset_mm_p50_p90_max": quantiles([o["offset_mm"] for o in outs if o["held"]]),
            "along_abs_mm_p50_p90_max": quantiles([abs(o["along_mm"]) for o in outs
                                                    if o["held"]]),
            "across_abs_mm_p50_p90_max": quantiles([abs(o["across_mm"]) for o in outs
                                                     if o["held"]]),
            "tilt_deg_p50_p90_max": quantiles([o["tilt_deg"] for o in outs if o["held"]]),
            "time_s_p50_p90_max": quantiles([o["time_s"] for o in outs]),
            "peak_force_p50_p90_max": quantiles([o["peak_force"] for o in outs])}
