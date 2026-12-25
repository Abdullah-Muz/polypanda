"""v4.3 phase 1: the scheduler's environment over the cell model (docs/v4_3_plan.md sections 4-5,
decisions 5-8, and the user's approvals of 2026-12-10).

The feasibility prototype (`environments/cell_schedule.py`, section 10) made proper; the
prototype is kept unchanged as the record of section 10.

**One episode is one shift** of the discrete-event cell model (`scheduling/cell.py`); **one step
is one decision**, made whenever the robot is free (section 4.1). The action is
``2 * tester + load`` (section 4.2): tester A, B or C (a running one is driven to and waited
at); load a parked module first (the rules' `imm`) or the conveyor first.

**Invalid actions (decision 6): plain PPO with the env's fallback.** `action_masks()` gives the
mask (the form sb3-contrib's MaskablePPO would read, unused), but the policy is plain PPO: an
invalid choice (a tester with nothing to do, or a blocked one) becomes the first valid tester
with the same load preference and costs `invalid_penalty` (counted in `info["invalid"]`).

**Observation (decision 5): only what a real cell controller knows**
(`scheduling/observation.py`, the same builder the physics cell uses), with the controller's own
expected visit times from the cell's *believed* Timing (its fit, never the shift's perturbed
times); `visit_features: false` is the raw-observation ablation (task `cell_scheduler_raw`).

**Reward (section 4.4):** minus the shift time the visit took (s / `reward_scale`), minus
`skip_penalty` s per skipped retest, minus the invalid-action penalty. The return is minus the
makespan.

**What a training shift is** (drawn from its shift seed, `seed_range`, so a shift is a function
of its seed and the config): a cell (one of the Timings, uniformly by default; `loo_weight`
weighs the leave-one-out cells: 0.75 in the committed configs, decided by the user on
2026-12-11), a scenario (`scenarios`,
uniformly), a length (`modules`, 20-60, decision 7), for the v4.3 scenario a false-fail rate
(`false_fail`), and the disturbances (decision 8, `scheduling/disturb.py`): every robot time
scaled ±10 % (`timing_spread`) and, in 20 % of shifts (`block_share`), a tester blocked part way.
**Evaluation** (`reset(options={"shift_seed": ...})`, a set's shift): the cell's real timing
unchanged, no block unless the options give one (the stretch set's), the scenario, cell and
false-fail rate as given. The held-out final and stretch seeds are refused unless the options
say `held_out: True` (`scheduling/sets.py`).

**The cells' Timings** (`scheduling/cell_timings.py`): by cell name through the v4.2 cell lock
(`timing_cells`), or by path (`timing_files`); PLACEHOLDER fixtures only with
`allow_placeholder` (tests).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from polypanda.config import load_yaml
from polypanda.scheduling import sets as model_sets
from polypanda.scheduling.cell import Cell, Scenario, Shift
from polypanda.scheduling.cell_timings import load_timings
from polypanda.scheduling.disturb import (
    BLOCK_SHARE,
    SPREAD,
    DisturbedCell,
    block_of,
    episode_disturbance,
    perturb,
)
from polypanda.scheduling.observation import (
    N_ACTIONS,
    decode,
    mask_of,
    obs_schema,
    obs_size,
    observe_state,
    source_of,
    state_of,
)
from polypanda.scheduling.search import SKIP_PENALTY
from polypanda.scheduling.timing import Timing

OBS_SCHEMA = obs_schema(True)
OBS_SCHEMA_RAW = obs_schema(False)
ACTION_SCHEMA = "cell-scheduler-v1: 6 = 2 x tester (A, B, C) + load (0 parked first, 1 conveyor)"
EPISODE_STREAM = 4300 + 2       # default_rng([shift seed, EPISODE_STREAM]): cell, scenario, ...

# The judged scenarios (section 7.1; decision 3 keeps S-v43 in the model only):
# - "s45": the v4.2 cell, 45 s tests, no false fails, no retests (each cell's own Timing);
# - "v43": the approved v4.3 cell, 4 families at 60-240 s, each tester +-10 %, tests +-5 % (CV),
#   false fails (judged at 5 %, 2 % and 10 % reported: 2026-12-10), a 2-place retest buffer.
SCENARIOS = {
    "s45": Scenario(name="s45"),
    "v43": Scenario(name="v43", test_s=(60.0, 240.0), p_false_fail=0.05, retest=True, buffer=2),
}


def scenario(name: str, n: int, p_false_fail: float | None = None) -> Scenario:
    """Scenario `name` with `n` modules (and, for one with false fails, that rate)."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}: {sorted(SCENARIOS)}")
    sc = SCENARIOS[name].with_(n_modules=int(n))
    if p_false_fail is not None and sc.test_s is not None:
        sc = sc.with_(p_false_fail=float(p_false_fail))
    return sc


def is_loo(name: str) -> bool:
    """A leave-one-out cell's fit (`loo_<skill>_seed<S>`): training only (build choice 3)."""
    return name.startswith("loo_")


def cell_probabilities(names, loo_weight: float) -> np.ndarray | None:
    """Each training cell's draw probability for `loo_weight` (see CellSchedulerConfig), or
    None when every cell is drawn equally (loo_weight 1, or no loo cell): the plan's draw."""
    w = float(loo_weight)
    if not np.isfinite(w) or w < 0:
        raise ValueError(f"loo_weight {loo_weight!r}: a weight >= 0")
    weights = np.array([w if is_loo(n) else 1.0 for n in names], dtype=float)
    if not len(weights) or weights.sum() <= 0:
        raise ValueError(f"loo_weight {loo_weight!r} leaves no cell to draw from {list(names)}")
    if np.all(weights == weights[0]):
        return None
    return weights / weights.sum()


def cell_shares(names, loo_weight: float) -> dict[str, float]:
    """The training mix: the share of shifts from the evaluation cells and from the loo cells."""
    p = cell_probabilities(names, loo_weight)
    p = np.full(len(names), 1 / len(names)) if p is None else p
    loo = sum(float(x) for x, n in zip(p, names, strict=True) if is_loo(n))
    return {"evaluation": round(1 - loo, 4), "loo": round(loo, 4)}


@dataclass(frozen=True)
class CellSchedulerConfig:
    # the cells' Timings: by name through the v4.2 cell lock, and/or by path
    timing_cells: tuple[str, ...] = ()
    timing_files: tuple[str, ...] = ()
    allow_placeholder: bool = False          # tests only: PLACEHOLDER fixtures
    # the training shifts
    scenarios: tuple[str, ...] = ("s45", "v43")
    modules: tuple[int, int] = (20, 60)      # inclusive (decision 7)
    false_fail: tuple[float, float] = (0.02, 0.10)   # v43's rate, uniform per training shift
    timing_spread: float = SPREAD            # decision 8: ±10 % per shift (training only)
    block_share: float = BLOCK_SHARE         # 2026-12-10: 0.2 of training shifts (training only)
    seed_range: tuple[int, int] = model_sets.TRAINING_SEEDS
    # The training mix of the evaluation cells and the leave-one-out cells (`loo_*`, training
    # only: build choice 3): each loo cell's draw weight relative to each other cell's. The
    # committed configs set 0.75, decided by the user on 2026-12-11
    # (docs/v4_3_training_readiness.md section 3 (a)): 7 evaluation and 6 loo cells -> 60.9 %
    # of the shifts an evaluation cell's (loo_unload removed 2026-12-12, v4.2 outcome S: the
    # unload scripted; 50.9 % with all 9 loo cells). The default here stays 1.0 (the plan as
    # written: "one of the Timings, uniformly", every cell equally, the plan's draw bit for
    # bit). 0 never draws a loo cell.
    loo_weight: float = 1.0
    # the observation (decision 5) and the reward
    visit_features: bool = True              # False: the raw-observation ablation
    reward_scale: float = 100.0
    skip_penalty: float = SKIP_PENALTY
    invalid_penalty: float = 0.5

    @classmethod
    def from_yaml(cls, path: str | Path) -> CellSchedulerConfig:
        return load_yaml(cls, path)

    def for_evaluation(self) -> CellSchedulerConfig:
        """Validation during training: the cells' real timing, no blocks, shifts from the
        validation stream (never a set's)."""
        return replace(self, timing_spread=0.0, block_share=0.0,
                       seed_range=model_sets.VALIDATION_SEEDS)


class CellSchedulerEnv(gym.Env):
    """The scheduler's environment (see the module doc)."""

    metadata = {"render_modes": []}
    ACTION_SCHEMA = ACTION_SCHEMA
    VISIT_FEATURES: bool | None = None          # (a subclass fixes it: the raw ablation's task)

    def __init__(self, config: CellSchedulerConfig | None = None,
                 timings: list[tuple[str, Timing]] | None = None) -> None:
        super().__init__()
        self.config = cfg = config or CellSchedulerConfig()
        if self.VISIT_FEATURES is not None and cfg.visit_features != self.VISIT_FEATURES:
            raise ValueError(f"{type(self).__name__} needs visit_features={self.VISIT_FEATURES}")
        for s in cfg.scenarios:
            scenario(s, 1)
        lo, hi = cfg.modules
        if not 1 <= lo <= hi:
            raise ValueError(f"modules {cfg.modules}: 1 <= low <= high")
        self.timings = timings if timings is not None else load_timings(
            cfg.timing_cells, cfg.timing_files, cfg.allow_placeholder)
        self.cell_names = [n for n, _ in self.timings]
        self.cell_p = cell_probabilities(self.cell_names, cfg.loo_weight)
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size(cfg.visit_features),),
                                            np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.cell: Cell | None = None
        self.believed: Timing | None = None
        self.invalid = 0
        self.episode: dict = {}

    # --- one shift ------------------------------------------------------------------------------
    def draw_episode(self, shift_seed: int) -> dict:
        """A training shift from its seed (see the module doc)."""
        cfg = self.config
        rng = np.random.default_rng([shift_seed, EPISODE_STREAM])
        if self.cell_p is None:          # every cell equally (the plan's draw, unchanged)
            cell = int(rng.integers(len(self.timings)))
        else:                            # loo_weight != 1: one uniform draw, the weights' CDF
            cell = int(min(np.searchsorted(np.cumsum(self.cell_p), rng.random(), side="right"),
                           len(self.cell_p) - 1))
        name = cfg.scenarios[int(rng.integers(len(cfg.scenarios)))]
        n = int(rng.integers(cfg.modules[0], cfg.modules[1] + 1))
        pff = float(rng.uniform(*cfg.false_fail))
        factors, block = episode_disturbance(shift_seed, n, cfg.timing_spread, cfg.block_share)
        return {"shift_seed": int(shift_seed), "cell": cell, "scenario": name, "n_modules": n,
                "p_false_fail": pff if SCENARIOS[name].test_s is not None else None,
                "factors": factors, "block": block}

    def episode_from(self, options: dict) -> dict:
        """A given shift (evaluation): the cell's real timing, the options' block (or none)."""
        seed = int(options["shift_seed"])
        if not options.get("held_out", False):
            problems = model_sets.held_out_problems([seed])
            if problems:
                raise ValueError("; ".join(problems))
        cell = options.get("cell", 0)
        cell = self.cell_names.index(cell) if isinstance(cell, str) else int(cell)
        name = options.get("scenario", self.config.scenarios[0])
        n = int(options.get("n_modules", self.config.modules[0]))
        pff = options.get("p_false_fail")
        return {"shift_seed": seed, "cell": cell, "scenario": name, "n_modules": n,
                "p_false_fail": None if pff is None else float(pff), "factors": None,
                "block": block_of(options.get("block"))}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "shift_seed" in options:
            ep = self.episode_from(options)
        else:
            ep = self.draw_episode(int(self.np_random.integers(*self.config.seed_range)))
        sc = scenario(ep["scenario"], ep["n_modules"], ep["p_false_fail"])
        believed = self.timings[ep["cell"]][1]
        actual = perturb(believed, ep["factors"]) if ep["factors"] else believed
        sh = Shift(sc, actual, ep["shift_seed"])
        self.cell = DisturbedCell(sh, ep["block"]) if ep["block"] else Cell(sh)
        self.believed, self.episode, self.invalid = believed, ep, 0
        return self._observe(), self._info()

    def _observe(self) -> np.ndarray:
        return observe_state(state_of(self.cell), self.believed, self.config.visit_features)

    def action_masks(self) -> np.ndarray:
        return mask_of(state_of(self.cell))

    def step(self, action):
        c, cfg = self.cell, self.config
        s = state_of(c)
        m = mask_of(s)
        k, pref = decode(action)
        penalty = 0.0
        if not m[int(action)]:
            k = int(np.flatnonzero(m)[0]) // 2
            self.invalid += 1
            penalty = cfg.invalid_penalty
        src = source_of(s, k, pref)
        t0, skipped0 = c.t, c.skipped
        c.serve(k, src)
        reward = -((c.t - t0) + cfg.skip_penalty * (c.skipped - skipped0)) / cfg.reward_scale
        reward -= penalty
        done = c.finished
        info = self._info()
        if done:
            info["kpis"] = c.kpis()
        return self._observe(), float(reward), done, False, info

    def _info(self) -> dict:
        ep = self.episode
        b = ep.get("block")
        return {"shift_seed": ep["shift_seed"], "cell": self.cell_names[ep["cell"]],
                "scenario": ep["scenario"], "n_modules": ep["n_modules"],
                "p_false_fail": ep["p_false_fail"], "perturbed": ep["factors"] is not None,
                "block": b.as_dict() if b else None,
                "blocked": getattr(self.cell, "blocked", -1), "invalid": self.invalid,
                "t": self.cell.t}


class CellSchedulerRawEnv(CellSchedulerEnv):
    """The raw-observation ablation (decision 5): no expected visit times."""
    VISIT_FEATURES = False


class ModelPolicyScheduler:
    """A policy as a dispatch rule on the cell model (`scheduling.cell.play`), for paired
    comparisons with the rules on the same shifts. `predict(obs, mask) -> action`; `believed`:
    the cell's fitted Timing (the observation's expected visit times)."""

    def __init__(self, predict, believed: Timing, visit_features: bool = True,
                 name: str = "policy") -> None:
        self.predict, self.believed, self.visit_features = predict, believed, visit_features
        self.name, self.invalid = name, 0

    def __call__(self, c: Cell) -> tuple[int, int]:
        s = state_of(c)
        m = mask_of(s)
        a = int(self.predict(observe_state(s, self.believed, self.visit_features), m))
        k, pref = decode(a)
        if not m[a]:
            self.invalid += 1
            k = int(np.flatnonzero(m)[0]) // 2
        return (k, source_of(s, k, pref))
