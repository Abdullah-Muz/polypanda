"""v4.3 plan, feasibility check (FEASIBILITY, NON-BINDING): a short PPO smoke on the scheduler's
environment (`environments/cell_schedule.py`) over the cell model, and a sanity comparison with
the dispatch rules on a handful of model shifts. docs/v4_3_plan.md, section 10.

Not a training round, not a result: no target, set or seed is fixed by it. Model shift seeds
only (`scheduling/cell.Shift`): training draws from 1,000,000-1,999,999; the checkpoints are
scored on model seeds 910001-910020 and the end on 920001-920050. None is a physics seed, and
none was used by the headroom check (0-49, 5000-5019, 6000-6007).

    uv run python scripts/v43_feasibility.py --run fair45 --steps 200000
    uv run python scripts/v43_feasibility.py --summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from polypanda.environments.cell_schedule import CellScheduleEnv, PolicyScheduler, to_action
from polypanda.scheduling.cell import Cell, Scenario, Shift, play
from polypanda.scheduling.rules import Rule
from polypanda.scheduling.timing import Timing

OUT = Path("results/v4/v43_feasibility")
TIMINGS = {"fair": "results/v4/v42_fair_baselines/shifts/timing_fair_lw.json",
           "learned": "results/v4/v43_headroom/timing_learned.json"}
V43 = dict(test_s=(60.0, 240.0), p_false_fail=0.05, retest=True, buffer=2)
RUNS = {
    # the v4.2 fair scripted cell's own times (svf check's refit), v4.1/v4.2 tests (45 s):
    # robot-bound, svf about 6 % over lw in the model: is that structure learnable?
    "fair45": dict(timing="fair", scenario=Scenario(name="fair45", n_modules=40),
                   visit_features=True),
    "fair45_raw": dict(timing="fair", scenario=Scenario(name="fair45", n_modules=40),
                       visit_features=False),
    # the approved v4.3 cell (60-240 s, 5 % false fails, 2-place retest buffer), v4.1's learned
    # cell's times: tester-bound, offline best about 3.9 % over svf, online about 0-1 %
    "learned_v43": dict(timing="learned",
                        scenario=Scenario(name="learned_60-240s_ff5", n_modules=40, **V43),
                        visit_features=True),
}
CURVE_SEEDS = list(range(910001, 910021))
EVAL_SEEDS = list(range(920001, 920051))
RULES = (("svf", "imm"), ("lw", "imm"), ("srt", "imm"), ("cyc", "imm"), ("rnd", "imm"))


def _ci(x: np.ndarray) -> list[float]:
    m = float(np.mean(x))
    if len(x) < 2 or np.std(x) == 0:
        return [round(m, 3), round(m, 3), round(m, 3)]
    h = float(stats.t.ppf(0.975, len(x) - 1) * stats.sem(x))
    return [round(m, 3), round(m - h, 3), round(m + h, 3)]


def score(sc: Scenario, tm: Timing, policy_factory, seeds) -> list[dict]:
    return [play(Shift(sc, tm, s), policy_factory(s)).kpis() for s in seeds]


def agreement(sc: Scenario, tm: Timing, sched: PolicyScheduler, seeds) -> float:
    """Share of the policy's decisions that are svf-imm's own (on the policy's trajectory)."""
    same = tot = 0
    for s in seeds:
        c = Cell(Shift(sc, tm, s))
        while not c.finished:
            a = sched(c)
            same += to_action(c, a) == to_action(c, Rule("svf", "imm")(c))
            tot += 1
            c.serve(*a)
    return round(same / tot, 4)


def env_speed(env: CellScheduleEnv, seconds: float = 5.0) -> dict:
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    n = eps = 0
    t0 = time.time()
    while time.time() - t0 < seconds:
        m = env.action_masks()
        _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        n += 1
        if done:
            eps += 1
            env.reset()
    dt = time.time() - t0
    return {"steps_per_s": round(n / dt), "shifts_per_s": round(eps / dt, 1),
            "decisions_per_shift": round(n / max(eps, 1), 1)}


def run(name: str, steps: int, seed: int, threads: int) -> dict:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(threads)
    spec = RUNS[name]
    tm = Timing.read(TIMINGS[spec["timing"]])
    sc, vf = spec["scenario"], spec["visit_features"]
    env = CellScheduleEnv(sc, tm, visit_features=vf)
    speed = env_speed(CellScheduleEnv(sc, tm, visit_features=vf))
    model = PPO("MlpPolicy", env, n_steps=2048, batch_size=256, n_epochs=10, learning_rate=3e-4,
                gamma=0.999, gae_lambda=0.95, ent_coef=0.01, seed=seed, verbose=0,
                policy_kwargs={"net_arch": [64, 64]}, device="cpu")

    def sched():
        def predict(obs, _mask):
            a, _ = model.predict(obs, deterministic=True)
            return int(a)
        return PolicyScheduler(predict, vf)

    svf_curve = np.array([k["judged_per_hour"]
                          for k in score(sc, tm, lambda s: Rule("svf", "imm"), CURVE_SEEDS)])
    curve = []

    def point(t_steps: int, wall: float) -> None:
        jph = np.array([k["judged_per_hour"] for k in score(sc, tm, lambda s: sched(),
                                                            CURVE_SEEDS)])
        curve.append({"steps": t_steps, "wall_s": round(wall, 1),
                      "judged_per_hour": round(float(jph.mean()), 3),
                      "vs_svf_%": _ci(100 * (jph / svf_curve - 1))})
        print(f"{name} {t_steps:>7d} steps {wall:6.0f} s  {jph.mean():6.2f}/h  "
              f"vs svf {curve[-1]['vs_svf_%']}", flush=True)

    class Curve(BaseCallback):
        def __init__(self, every: int, t0: float) -> None:
            super().__init__()
            self.every, self.t0, self.next = every, t0, every

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next:
                self.next += self.every
                point(self.num_timesteps, time.time() - self.t0)
            return True

    point(0, 0.0)
    initial = score(sc, tm, lambda s: sched(), EVAL_SEEDS)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=Curve(max(steps // 8, 2048), t0))
    train_s = time.time() - t0
    final = score(sc, tm, lambda s: sched(), EVAL_SEEDS)
    pol = sched()
    agree = agreement(sc, tm, pol, EVAL_SEEDS[:10])
    rules = {f"{c}-{ld}": score(sc, tm, lambda s, c=c, ld=ld: Rule(c, ld, s), EVAL_SEEDS)
             for c, ld in RULES}
    base = np.array([k["judged_per_hour"] for k in rules["svf-imm"]])

    def summ(ks):
        j = np.array([k["judged_per_hour"] for k in ks])
        return {"judged_per_hour": round(float(j.mean()), 3),
                "vs_svf_%": _ci(100 * (j / base - 1)),
                "shifts_above_svf": int((j > base + 1e-9).sum()),
                "shifts_tied_svf": int((np.abs(j - base) <= 1e-9).sum()),
                "skipped_retests_per_shift": round(float(np.mean(
                    [k["skipped_retests"] for k in ks])), 3),
                "utilization": round(float(np.mean([k["utilization"] for k in ks])), 4),
                "robot_wait_share": round(float(np.mean([k["robot_wait_share"] for k in ks])),
                                          4),
                "not_tested_per_shift": round(float(np.mean([k["not_tested"] for k in ks])), 3)}

    out = {"label": "FEASIBILITY, NON-BINDING (docs/v4_3_plan.md section 10)",
           "run": name, "timing": TIMINGS[spec["timing"]], "scenario": sc.__dict__,
           "visit_features": vf, "ppo_seed": seed, "torch_threads": threads,
           "steps": steps, "train_wall_s": round(train_s, 1),
           "train_steps_per_s": round(steps / train_s), "env_speed_random_actions": speed,
           "curve_seeds": [CURVE_SEEDS[0], CURVE_SEEDS[-1]],
           "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]], "curve": curve,
           "eval": {"ppo_untrained": summ(initial), "ppo_final": summ(final),
                    **{k: summ(v) for k, v in rules.items()}},
           "ppo_final_agreement_with_svf": agree, "ppo_final_invalid": pol.invalid}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    return out


def summary() -> str:
    lines = ["# v4.3 feasibility smoke (FEASIBILITY, NON-BINDING)", "",
             "Judged modules per hour on model shifts 920001-920050 (40 modules), paired "
             "with svf-imm; mean and 95 % t-interval of the per-shift % difference.", "",
             "| run | PPO steps | train steps/s | env steps/s (random) | untrained vs svf | "
             "PPO vs svf | lw vs svf | srt vs svf | rnd vs svf | agreement with svf | "
             "PPO shifts above / tied svf |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text())
        e = d["eval"]

        def ci(k, e=e):
            m, lo, hi = e[k]["vs_svf_%"]
            return f"{m:+.2f} % ({lo:+.2f}, {hi:+.2f})"

        lines.append(f"| {d['run']} | {d['steps']} | {d['train_steps_per_s']} | "
                     f"{d['env_speed_random_actions']['steps_per_s']} | {ci('ppo_untrained')} | "
                     f"**{ci('ppo_final')}** | {ci('lw-imm')} | {ci('srt-imm')} | "
                     f"{ci('rnd-imm')} | {d['ppo_final_agreement_with_svf']:.2f} | "
                     f"{e['ppo_final']['shifts_above_svf']} / "
                     f"{e['ppo_final']['shifts_tied_svf']} of 50 |")
    lines += ["", "Learning curves (20 model shifts 910001-910020, PPO vs svf-imm, %):", ""]
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text())
        pts = ", ".join(f"{p['steps'] // 1000}k: {p['vs_svf_%'][0]:+.1f}" for p in d["curve"])
        lines.append(f"- {d['run']}: {pts}")
    md = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(RUNS))
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        print(summary())
        return
    if a.run is None:
        ap.error("--run or --summary")
    r = run(a.run, a.steps, a.seed, a.torch_threads)
    print(json.dumps({k: r[k] for k in ("run", "train_steps_per_s", "env_speed_random_actions",
                                        "ppo_final_agreement_with_svf")}),
          json.dumps({k: v["vs_svf_%"] for k, v in r["eval"].items()}))


if __name__ == "__main__":
    main()
