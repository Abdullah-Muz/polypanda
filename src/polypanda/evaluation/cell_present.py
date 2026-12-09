"""v4.2: the presentation env's actors run and judged (environments/cell_present.py;
docs/v4_2_present_env.md).

- `run_actor(env, act, ep, seed)`: one episode of the env (reset with the episode, the policy
  stepped to the end), its outcome.
- `CellScript(env)`: **the cell's own presentation** from the same start, for the script match:
  a TestCellController on the env's scene (realistic sensing, the env's speed limits, the
  speed-matched scripts as the env's config says), handed the env's start state after
  `env.setup(ep)` (the arm's command, the grip, the in-hand belief, the governor reset), then
  `TestCellController.present` (the drive to the vision stop, the swing and wrist turn, the stop)
  and `capture_wait`, judged by the env's own judgement (`env.outcome(captured=True)`, its clock
  started at the vision stop as the env's is).
- `summary(rows)`: rates with Wilson intervals, the times, the capture speeds, failures.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from polypanda.control.speed_limit import SpeedGovernor
from polypanda.environments.cell_present import CellPresentEnv


def run_actor(env: CellPresentEnv, act, ep: dict, seed: int) -> dict:
    """One episode from `ep` (its imaging noise seeded by `seed`); the outcome, with the
    episode's tester and the rail drive's time (from the tester's stop to the vision stop)."""
    obs, _ = env.reset(seed=seed, options={"episode": ep})
    info: dict = {}
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        if term or trunc:
            break
    out = dict(info["outcome"])
    out["tester"] = ep["handoff"]["tester"]
    out["drive_s"] = env.drive_s
    out["q_cmd_end"] = [float(x) for x in env.ctl.q_cmd]
    return out


class CellScript:
    """TestCellController.present on the env's scene from the env's start (see the module's
    docstring)."""

    def __init__(self, env: CellPresentEnv) -> None:
        from polypanda.control.test_cell import TestCellController
        cfg = env.config
        self.env = env
        self.tc = TestCellController(env.line, door="line_camera", seed=0, sensing="realistic",
                                     speed_limit=cfg.speed_limit,
                                     fast_scripts=bool(cfg.fast_scripts))

    def run(self, ep: dict, seed: int) -> dict:
        env, tc = self.env, self.tc
        env.np_random = np.random.default_rng(seed)        # (the render's noise, as reset's)
        env.setup(ep)
        part = env.part
        belief = env.ctl.in_hand[part.body]
        tc.q_cmd, tc.grip = env.ctl.q_cmd.copy(), env.ctl.grip
        tc.in_hand = {part.body: belief}
        if isinstance(tc.governor, SpeedGovernor):
            tc.governor.reset(tc.q_cmd)
            tc.governor.engaged = 0
        t_start = float(env.data.time)
        drive = tc.drive_to

        def drive_and_start(position, speed=0.5):
            drive(position, speed)
            env._begin(belief)                 # (the env's clock: from the vision stop)

        tc.drive_to = drive_and_start          # (present drives to the vision stop first)
        try:
            turn, held = tc.present(part)
        finally:
            del tc.drive_to
        env.ctl.q_cmd, env.ctl.grip = tc.q_cmd.copy(), tc.grip
        env.steps = int(round((float(env.data.time) - env.t0) / env.dt))
        waited = tc.capture_wait()
        env.stats["wait_steps"] = int(round((waited or 0.0) / env.dt))
        out = env.outcome(captured=True)
        out["tester"] = ep["handoff"]["tester"]
        out["drive_s"] = round(env.t0 - t_start, 3)
        out["wrist_turn_deg"] = round(float(np.degrees(turn)), 3)
        out["cell_front_held"] = bool(held)
        out["q_cmd_end"] = [float(x) for x in tc.q_cmd]
        return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def _q(x, qs=(50, 90, 100)) -> list[float]:
    return [round(float(np.percentile(x, q)), 3) for q in qs] if len(x) else []


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["success"] for r in rows)
    times = [r["time_s"] for r in rows]
    return {"n": n, "success": k, "rate": round(k / n, 4) if n else None,
            "wilson95": [round(x, 4) for x in wilson(k, n)],
            "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
            "time_s_median_p90_max": _q(times),
            "slot_time_s_median_p90_max": _q([r["time_s"] + r.get("drive_s", 0.0)
                                              for r in rows]),
            "capture_speed_mm_s_median_p90_max": _q([1000 * r["capture_speed"] for r in rows]),
            "capture_wait_s_median_max": _q([r["capture_wait_s"] for r in rows], (50, 100)),
            "premise": sum(bool(r.get("premise")) for r in rows),
            "label_proxy": sum(bool(r.get("label_proxy")) for r in rows),
            "label_render": sum(bool(r.get("label_render")) for r in rows)}
