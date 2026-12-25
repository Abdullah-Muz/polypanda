"""v4.3: the scheduler's validation paired with svf during training (the write-up's Figure 6.1).

SB3's EvalCallback (training/runner.py) logs the return of whatever validation shifts the eval env
draws next: minus the makespan, over random cells, scenarios and lengths, different shifts at
each validation, never against a rule. Figure 6.1 needs the learning curve the targets judge:
judged modules per hour, **paired shift by shift with svf**. This callback adds that reading,
and only adds it:

- **What it plays:** at every validation (`eval_freq`, the EvalCallback's), the current policy,
  deterministic, on a fixed list of validation-stream shifts (`validation_shifts`: the first
  `per_length` seeds of 2,000,000-2,049,999 at 30 modules and of 2,050,000-2,099,999 at 40, the
  judged lengths; never a set's seed), on every evaluation cell of the training env (its Timings
  less the leave-one-out cells, which are for training only), under the judged scenarios (S-45;
  S-v43 at 5 %), each cell's Timing unchanged, exactly as `scheduling/v43_eval.play_one` plays an
  evaluation shift. svf-imm plays the same shifts once, before training.
- **What it writes:** `eval/paired_svf.json` (the shifts, the cells, svf's per-shift judged/h)
  and one line per validation in `eval/paired_svf.jsonl` (the timesteps; per scenario the
  policy's per-shift judged/h, `v43_eval.paired` against svf pooled and per cell, its decisions,
  choices svf would make and invalid choices), and `eval_svf/<scenario>_*` scalars to
  TensorBoard.
- **What it does not touch:** the training env, the eval env, the model's parameters or any
  random generator (the cell model draws from `default_rng([shift seed, 4300])` of its own; the
  policy's deterministic action is an argmax, no sample). A run with it is a run without it plus
  the files above: same steps, same updates, same checkpoints
  (tests/test_v43_paired_svf.py checks a short run bit for bit).

On by `TrainConfig.eval_paired_svf` (shifts per length; 0, the default, off), for the tasks
cell_scheduler and cell_scheduler_raw only.
"""

from __future__ import annotations

import json
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from polypanda.scheduling import sets as model_sets

LENGTHS = (30, 40)                       # the judged lengths (decision 7)
TASKS = ("cell_scheduler", "cell_scheduler_raw")
PLAYER = "policy:training"


def validation_shifts(per_length: int) -> list[dict]:
    """The fixed validation-stream shifts: `per_length` at 30 modules, then at 40."""
    lo, hi = model_sets.VALIDATION_SEEDS
    half = (hi - lo) // len(LENGTHS)
    if not 1 <= per_length <= half:
        raise ValueError(f"eval_paired_svf {per_length}: 1-{half} shifts per length")
    return [{"shift_seed": lo + k * half + i, "n_modules": n}
            for k, n in enumerate(LENGTHS) for i in range(per_length)]


def evaluation_cells(env_config) -> list[tuple[str, object, bool]]:
    """The training env's evaluation cells (its Timings less the leave-one-out cells): (name,
    Timing, PLACEHOLDER)."""
    from polypanda.environments.cell_scheduler import is_loo
    from polypanda.scheduling.cell_timings import is_placeholder, load_timings
    timings = load_timings(env_config.timing_cells, env_config.timing_files,
                           env_config.allow_placeholder)
    return [(n, tm, is_placeholder(tm)) for n, tm in timings if not is_loo(n)]


class PairedSvfCallback(BaseCallback):
    """The policy against svf on fixed validation shifts at every validation (module doc)."""

    def __init__(self, env_config, per_length: int, eval_freq: int, log_dir: Path) -> None:
        super().__init__()
        from polypanda.scheduling import v43_eval as ev
        self.ev = ev
        self.visit = bool(env_config.visit_features)
        self.eval_freq = int(eval_freq)
        self.log_dir = Path(log_dir)
        self.shifts = validation_shifts(per_length)
        ev.check_seeds(self.shifts, held_out=False)
        self.cells = evaluation_cells(env_config)
        if not self.cells:
            raise ValueError("eval_paired_svf: the training env has no evaluation cell")
        self.variants = list(ev.JUDGED)
        self.svf = {v: {n: [round(ev.play_one(ev.SVF, v, tm, s)["judged_per_hour"], 4)
                            for s in self.shifts] for n, tm, _ in self.cells}
                    for v in self.variants}

    def _on_training_start(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        head = {"what": "the scheduler's validation paired with svf during training "
                        "(training/scheduler_eval.py; the write-up's Figure 6.1): a "
                        "development reading, never a result",
                "stream": "validation", "shifts": self.shifts, "variants": self.variants,
                "cells": {n: {"placeholder": ph} for n, _, ph in self.cells},
                "baseline": self.ev.SVF, "svf_jph": self.svf,
                "eval_freq_calls": self.eval_freq}
        (self.log_dir / "paired_svf.json").write_text(json.dumps(head, indent=1) + "\n")

    def _predict(self):
        model, norm = self.model, self.model.get_vec_normalize_env()
        use = norm is not None and norm.norm_obs

        def predict(obs, mask) -> int:
            a, _ = model.predict(norm.normalize_obs(obs) if use else obs, deterministic=True)
            return int(a)
        return predict

    def reading(self) -> dict:
        """The current policy on every shift, cell and judged scenario, paired with svf."""
        from polypanda.environments.cell_scheduler import ModelPolicyScheduler
        ev, predict = self.ev, self._predict()
        out = {}
        for v in self.variants:
            jph, pol_all, svf_all, cells = {}, [], [], {}
            d = a = inv = 0
            for n, tm, _ in self.cells:
                pol = ModelPolicyScheduler(predict, tm, self.visit, PLAYER)
                rows = [ev.play_one(PLAYER, v, tm, s, policy=pol) for s in self.shifts]
                jph[n] = [round(r["judged_per_hour"], 4) for r in rows]
                d += sum(r["decisions"] for r in rows)
                a += sum(r["agree_svf"] for r in rows)
                inv += sum(r["invalid"] for r in rows)
                pr = ev.paired(jph[n], self.svf[v][n])
                cells[n] = {"mean_%": pr["mean_%"], "ci95_%": pr["ci95_%"]}
                pol_all += jph[n]
                svf_all += self.svf[v][n]
            out[v] = {"pooled": ev.paired(pol_all, svf_all), "cells": cells,
                      "decisions": d, "same_as_svf": a, "invalid": inv, "policy_jph": jph}
        return out

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            r = self.reading()
            with open(self.log_dir / "paired_svf.jsonl", "a") as f:
                f.write(json.dumps({"timesteps": int(self.num_timesteps), "variants": r}) + "\n")
            for v, x in r.items():
                self.logger.record(f"eval_svf/{v}_mean_pct", x["pooled"]["mean_%"])
                self.logger.record(f"eval_svf/{v}_worst_cell_mean_pct",
                                   min(c["mean_%"] for c in x["cells"].values()))
        return True
