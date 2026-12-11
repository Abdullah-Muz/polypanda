"""v4.3 training readiness: a THROUGHPUT PROBE of the scheduler's training, before the v4.2 cell
lock exists (docs/v4_3_training_readiness.md). PROBE ONLY, ON THE PLACEHOLDER TIMING FIXTURES:
not a training round, not a baseline, nothing here is a scheduler.

What it measures, on this machine, one process, one core (torch and BLAS one thread each):
1. **env steps/s**: `CellSchedulerEnv` with random valid actions on training shifts (the
   training draws: 20-60 modules, both scenarios, timing perturbation, blocked testers);
2. **PPO steps/s**: the round-1 settings (configs/cell_scheduler_ppo.yaml, the prototype's PPO
   settings kept for round 1, build choice 5) through the project's runner
   (training/runner.train), the env config configs/cell_scheduler_v1.yaml with ONLY its cells
   replaced by the fixtures; at most 50,000 steps (refused above);
3. **one validation pass** as the runner's EvalCallback does it (`eval_episodes` deterministic
   episodes of the validation stream, real timing, no blocks), timed;
4. **the dev evaluator's main cost**: the probe's policy played on dev shifts
   (scheduling/v43_eval.run, as scripts/evaluate_scheduler_dev.py plays it), per shift;
5. optionally (`--searches N`) the costly baselines' cost per shift (look8, look32, offline) on
   N dev shifts per length, for the subset decision (docs/v4_3_training_readiness.md).
Then the wall-clock estimate of a round (3 seeds side by side, the planned steps) from them.

The production guard is untouched: the fixtures are refused everywhere unless a caller says
`allow_placeholder` (tests, the launcher's --smoke, and this probe, explicitly and labelled).
This probe also refuses: more than 50,000 PPO steps; a runs dir inside the repository's runs/
(where rounds train); a run name of a round (cell_scheduler_r*). Only dev shifts are played
(the held-out seeds are refused by the evaluation code itself).

  nice -n 19 .venv/bin/python probes/v43_throughput.py --runs-dir ~/scratch/v43_probe_runs \
      --out results/v4/v43_readiness/throughput_probe.json --searches 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDERS = ("tests/data/placeholder_timing_a.json", "tests/data/placeholder_timing_b.json")
PPO_CONFIG = ROOT / "configs" / "cell_scheduler_ppo.yaml"     # round 1's settings (B5)
ENV_CONFIG = ROOT / "configs" / "cell_scheduler_v1.yaml"
MAX_PPO_STEPS = 50_000
SEEDS = 3                     # a round: seeds 0, 1, 2 side by side (scripts/train_scheduler_v43.sh)
LAUNCH_STAGGER_S = 60         # the launcher starts them 60 s apart


def refusals(a) -> list[str]:
    out = []
    if a.ppo_steps > MAX_PPO_STEPS:
        out.append(f"--ppo-steps {a.ppo_steps}: a probe trains at most {MAX_PPO_STEPS:,} steps")
    runs = a.runs_dir.resolve()
    if runs == (ROOT / "runs").resolve() or (ROOT / "runs").resolve() in runs.parents:
        out.append(f"--runs-dir {a.runs_dir}: inside the repository's runs/ (rounds train there)")
    if a.name.startswith("cell_scheduler_r"):
        out.append(f"--name {a.name}: a round's name")
    if (runs / a.name).exists():
        out.append(f"{runs / a.name} exists")
    if a.out and a.out.exists() and not a.force:
        out.append(f"{a.out} exists (--force to overwrite)")
    return out


def probe_env_config():
    """configs/cell_scheduler_v1.yaml with only its cells replaced by the PLACEHOLDER fixtures
    (explicitly: allow_placeholder, this probe only)."""
    from polypanda.environments.cell_scheduler import CellSchedulerConfig
    cfg = CellSchedulerConfig.from_yaml(ENV_CONFIG)
    return replace(cfg, timing_cells=(), timing_files=PLACEHOLDERS, allow_placeholder=True)


def env_rate(env_cfg, steps: int, seed: int = 0) -> dict:
    """Random valid actions on training shifts: decisions per second."""
    from polypanda.environments.cell_scheduler import CellSchedulerEnv
    env = CellSchedulerEnv(env_cfg)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    n = eps = 0
    t0 = time.perf_counter()
    while n < steps:
        m = env.action_masks()
        _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        n += 1
        if done:
            eps += 1
            env.reset()
    wall = time.perf_counter() - t0
    return {"steps": n, "episodes": eps, "wall_s": round(wall, 2),
            "steps_per_s": round(n / wall, 1), "decisions_per_episode": round(n / max(eps, 1), 1)}


def ppo_run(env_cfg, steps: int, runs_dir: Path, name: str) -> tuple[Path, dict]:
    """The round-1 settings, through the project's runner, for `steps` steps."""
    from polypanda.training.config import TrainConfig
    from polypanda.training.runner import train
    cfg = TrainConfig.from_yaml(PPO_CONFIG)
    full = cfg.total_timesteps
    cfg = replace(cfg, total_timesteps=int(steps))
    t0 = time.perf_counter()
    run = train(cfg, env_cfg, runs_dir / name)
    wall = time.perf_counter() - t0
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    return run, {"config": str(PPO_CONFIG.relative_to(ROOT)), "planned_steps": full,
                 "steps": meta["total_timesteps"], "learn_wall_s": meta["wall_clock_s"],
                 "steps_per_s": meta["steps_per_s"], "total_wall_s": round(wall, 1),
                 "ppo": {k: v for k, v in vars(cfg.ppo).items()}, "n_envs": cfg.n_envs,
                 "torch_threads": meta["torch_threads"], "eval_freq": cfg.eval_freq,
                 "eval_episodes": cfg.eval_episodes, "checkpoint_freq": cfg.checkpoint_freq,
                 "run_dir": str(run)}


def episode_returns(run: Path) -> dict:
    """The training episodes' returns (the Monitor's log), first and last 200: a learning
    sign only (PLACEHOLDER cells, a probe's few rollouts)."""
    f = next(run.rglob("*monitor.csv"), None)
    if f is None:
        return {}
    r = np.loadtxt(f, delimiter=",", skiprows=2, usecols=0, ndmin=1)
    k = min(200, len(r) // 2)
    return {"episodes": int(len(r)), "first_mean": round(float(r[:k].mean()), 2),
            "last_mean": round(float(r[-k:].mean()), 2)} if k else {"episodes": int(len(r))}


def validation_pass(run: Path, env_cfg, episodes: int) -> dict:
    """One validation pass as the runner's EvalCallback does it: `episodes` deterministic
    episodes of the validation stream (env_config.for_evaluation())."""
    from stable_baselines3 import PPO

    from polypanda.environments.cell_scheduler import CellSchedulerEnv
    model = PPO.load(run / "final_model.zip", device="cpu")
    env = CellSchedulerEnv(env_cfg.for_evaluation())
    env.reset(seed=100_000)
    n = 0
    t0 = time.perf_counter()
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(int(a))
            n += 1
    wall = time.perf_counter() - t0
    return {"episodes": episodes, "decisions": n, "wall_s": round(wall, 2),
            "decisions_per_s": round(n / wall, 1)}


def dev_play(run: Path, per_length: int) -> dict:
    """The dev evaluator's main cost: the policy on dev shifts, as scripts/
    evaluate_scheduler_dev.py plays them (scheduling/v43_eval.run, one job)."""
    from polypanda.scheduling import v43_eval as ev
    cells = ev.resolve_cells([], list(PLACEHOLDERS), smoke=True)[:1]
    data = ev.load_set("dev")
    idx = ev.subset(data["shifts"], per_length)
    shifts = [data["shifts"][i] for i in idx]
    variants = ["s45", "v43"]
    player = f"policy:run:{run}@final"
    t0 = time.perf_counter()
    res = ev.run([player], cells, variants, shifts, held_out=False, jobs=1)
    wall = time.perf_counter() - t0
    n = len(shifts) * len(variants) * len(cells)
    dec = sum(s["choices"]["decisions_per_shift"] * len(shifts)
              for v in res.values() for c in v.values() for s in c.values()
              if s.get("choices"))
    # a learning sign only (a probe's few rollouts on a PLACEHOLDER cell): against svf, paired
    svf = ev.run([ev.SVF], cells, variants, shifts, held_out=False, jobs=1)
    sign = {}
    for v in variants:
        c = cells[0].name
        pr = ev.paired(res[v][c][player]["per_shift"]["jph"], svf[v][c][ev.SVF]["per_shift"]["jph"])
        sign[v] = {"vs_svf_mean_%": pr["mean_%"], "ci95_%": pr["ci95_%"]}
    return {"shifts": n, "wall_s": round(wall, 2), "s_per_shift": round(wall / n, 4),
            "decisions": int(dec) if dec else None, "probe_policy_vs_svf": sign}


def search_costs(per_length: int) -> dict:
    """The costly baselines' CPU seconds per shift (look8, look32, offline) on dev shifts under
    the judged scenarios, on the first PLACEHOLDER fixture."""
    from polypanda.scheduling import v43_eval as ev
    cells = ev.resolve_cells([], list(PLACEHOLDERS), smoke=True)[:1]
    data = ev.load_set("dev")
    idx = ev.subset(data["shifts"], per_length)
    shifts = [data["shifts"][i] for i in idx]
    out = {}
    for p in ev.SEARCHES:
        t0 = time.perf_counter()
        ev.run([p], cells, list(ev.JUDGED), shifts, held_out=False, jobs=1)
        wall = time.perf_counter() - t0
        n = len(shifts) * len(ev.JUDGED)
        out[p] = {"shifts": n, "wall_s": round(wall, 1), "s_per_shift": round(wall / n, 2)}
    return out


def dev_eval_shifts() -> int:
    """Shifts the dev evaluator plays per seed: every dev shift, every evaluation cell, every
    variant (scripts/evaluate_scheduler_dev.py)."""
    from polypanda.scheduling import v43_eval as ev
    return len(ev.load_set("dev")["shifts"]) * len(ev.EVAL_CELLS) * len(ev.VARIANTS)


def estimate(ppo: dict, val: dict, dev: dict, full_steps: int) -> dict:
    """One round (3 seeds side by side, one core each), from the probe's rates."""
    sps = ppo["steps_per_s"]
    train_s = full_steps / sps
    n_val = full_steps // ppo["eval_freq"]
    val_s = n_val * val["wall_s"]
    dev_s = dev_eval_shifts() * dev["s_per_shift"]
    seed_s = train_s + val_s + dev_s
    round_s = seed_s + (SEEDS - 1) * LAUNCH_STAGGER_S
    h = lambda s: round(s / 3600, 2)  # noqa: E731
    return {"steps_per_seed": full_steps, "ppo_steps_per_s": sps,
            "train_h_per_seed": h(train_s), "validation_passes": n_val,
            "validation_h_per_seed": h(val_s), "dev_eval_shifts_per_seed": dev_eval_shifts(),
            "dev_eval_h_per_seed": h(dev_s), "cpu_h_per_seed": h(seed_s),
            "round_wall_h_3_seeds_side_by_side": h(round_s), "round_cpu_h": h(SEEDS * seed_s),
            "three_rounds_wall_h_upper": h(3 * round_s),
            "note": "seeds side by side on one core each, as the launcher runs them; the "
                    "probe ran one process (the machine shared, load in 'machine')"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-dir", type=Path, default=Path.home() / "scratch" / "v43_probe_runs")
    p.add_argument("--name", default=f"v43_throughput_probe_{time.strftime('%Y%m%d_%H%M%S')}")
    p.add_argument("--env-steps", type=int, default=20_000)
    p.add_argument("--ppo-steps", type=int, default=49_152)     # 24 rollouts of 2,048
    p.add_argument("--dev-shifts", type=int, default=20, help="dev shifts per length")
    p.add_argument("--searches", type=int, default=0,
                   help="dev shifts per length for the searches' cost (0: skip)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    bad = refusals(a)
    if bad:
        p.error("REFUSED:\n  - " + "\n  - ".join(bad))
    import torch
    torch.set_num_threads(1)
    env_cfg = probe_env_config()
    full = yaml.safe_load(PPO_CONFIG.read_text())["total_timesteps"]
    print(f"PROBE on PLACEHOLDER timing (not a round): {PLACEHOLDERS}", flush=True)
    out: dict = {
        "what": "v4.3 training throughput PROBE on PLACEHOLDER timing fixtures: not a training "
                "round, not a baseline, not a scheduler",
        "tool": "probes/v43_throughput.py", "placeholder": True, "timing_files": PLACEHOLDERS,
        "machine": {"host": platform.node(), "cpus": os.cpu_count(),
                    "load_before": os.getloadavg(), "nice": os.nice(0),
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")}}
    out["env"] = env_rate(env_cfg, a.env_steps)
    print(f"env: {out['env']}", flush=True)
    run, out["ppo"] = ppo_run(env_cfg, a.ppo_steps, a.runs_dir, a.name)
    out["ppo"]["returns"] = episode_returns(run)
    print(f"ppo: {out['ppo']}", flush=True)
    out["validation"] = validation_pass(run, env_cfg, out["ppo"]["eval_episodes"])
    print(f"validation pass: {out['validation']}", flush=True)
    out["dev_play"] = dev_play(run, a.dev_shifts)
    print(f"dev play: {out['dev_play']}", flush=True)
    if a.searches:
        out["searches"] = search_costs(a.searches)
        print(f"searches: {out['searches']}", flush=True)
    out["estimate"] = estimate(out["ppo"], out["validation"], out["dev_play"], full)
    out["machine"]["load_after"] = os.getloadavg()
    print(json.dumps(out["estimate"], indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, default=str) + "\n")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
