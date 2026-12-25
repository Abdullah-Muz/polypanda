"""v4.3 phase 2: the learned scheduler in the physics cell (docs/v4_3_plan.md section 5.2).

`TestCellController(scheduler="policy", policy=..., visit_times=...)` asks a **cell scheduler**
(`CellScheduler`: `choose(ctl) -> tester name or None`) which tester to serve next, wherever
`choose` is asked; longest waiting ("lw") and shortest visit first ("svf") stay the controller's
own code, unchanged. A tester chosen while its test runs is waited at, as svf's is.

`PolicyScheduler` is the learned one: at each decision it builds the scheduler's observation
from the controller's own state (`physics_state`: the testers, their timers, the robot's place,
the conveyor's count, the blocked testers) with the **same** builder as the cell model's env
(`scheduling/observation.py`), the expected visit times from the controller's believed Timing
(`visit_times`: the cell lock's fit), asks the policy, and applies decision 6's fallback (an
invalid choice becomes the first valid tester). The physics cell has no retest buffer (G1), so
the load preference never matters there.

**The decision log** (`ctl.decisions`, one entry per decision, also in run_shift's result):
the time, the robot's place, the abstract state (`SchedState`) and the observation, the mask,
the action, whether it was valid, the tester served and whether it was waited at, svf's choice
in the same state (the gap check's "choices", section 5.2), and the controller's raw readings
(`raw_state`: each tester's state, its test's start, since when it waited, its door; the
modules left), from which the observation-equivalence test rebuilds the cell model's state.

`policy` may be: a `CellScheduler` (anything with `choose(ctl)`), a callable
`predict(obs, mask) -> action`, or "run:<run dir>[@final|@best]" (a trained run of task
`cell_scheduler` or `cell_scheduler_raw`, loaded with its observation normalization; the raw
ablation's run gets the observation without the expected visit times).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from polypanda.scheduling.observation import (
    SchedState,
    TesterView,
    decode,
    mask_of,
    obs_schema,
    observe_state,
)
from polypanda.scheduling.timing import TESTERS, Timing

if TYPE_CHECKING:
    from polypanda.control.test_cell import TestCellController


class CellScheduler(Protocol):
    name: str

    def choose(self, ctl: TestCellController) -> str | None: ...


# --- the controller's state, as the scheduler sees it ----------------------------------------
def _view(ctl: TestCellController, name: str) -> TesterView:
    from polypanda.simulation.machine import DONE, EMPTY, FAULT, RUNNING
    m = ctl.cell.machines[name]
    if name in ctl.blocked:
        return TesterView("empty", False, True, False, False)
    needs = ctl.needs_robot(name)
    ready = ctl.ready_since.get(name, 0.0) if needs else 0.0
    if m.state == EMPTY:
        return TesterView("empty", bool(ctl.opened(name)), False, needs, needs, ready=ready)
    if m.state == RUNNING and m.part is not None:
        return TesterView("running", False, False, needs, True, latch=float(m.started),
                          nominal=float(m.cfg.cycle_s), ready=ready)
    if m.state in (DONE, FAULT):
        return TesterView("done", False, False, needs, True, latch=float(m.started or 0.0),
                          nominal=float(m.cfg.cycle_s), ready=ready)
    return TesterView("other", False, False, needs, needs, ready=ready)


def physics_state(ctl: TestCellController) -> SchedState:
    """The physics controller's state in the scheduler's abstract form (the cell model's is
    observation.state_of): one family (every module's test is its tester's `cycle_s`), no false
    fails, no retest buffer (G1)."""
    names = list(ctl.cell.machines)
    if tuple(names) != TESTERS:
        raise ValueError(f"the scheduler expects testers {TESTERS}, the cell has {names}")
    left = ctl.to_fetch()
    return SchedState(
        t=float(ctl.now), loc=ctl.where(), testers=tuple(_view(ctl, n) for n in names),
        n=len(ctl.cell.truths), left=left, lead_family=0 if left > 0 else None, buffer=(),
        eligible=((), (), ()),
        family_table=(tuple(float(ctl.cell.machines[n].cfg.cycle_s) for n in names),),
        p_false_fail=0.0, retest=False, buffer_cap=0)


def raw_state(ctl: TestCellController) -> dict:
    """The controller's own readings at a decision (plain data), for the decision log and the
    observation-equivalence test."""
    return {"now": float(ctl.now), "where": ctl.where(), "to_fetch": ctl.to_fetch(),
            "n": len(ctl.cell.truths), "blocked": sorted(ctl.blocked),
            "testers": {n: {"state": m.state, "part": m.part is not None,
                            "started": None if m.started is None else float(m.started),
                            "cycle_s": float(m.cfg.cycle_s),
                            "ready_since": float(ctl.ready_since.get(n, 0.0)),
                            "opened": bool(ctl.opened(n)), "needs": ctl.needs_robot(n)}
                        for n, m in ctl.cell.machines.items()}}


# --- the learned scheduler ---------------------------------------------------------------------
class PolicyScheduler:
    """A policy `predict(obs, mask) -> action` as the physics cell's scheduler (module doc)."""

    def __init__(self, predict: Callable[[np.ndarray, np.ndarray], int],
                 visit_features: bool = True, name: str = "policy") -> None:
        self.predict, self.visit_features, self.name = predict, visit_features, name
        self._last: tuple | None = None

    def choose(self, ctl: TestCellController) -> str | None:
        last = self._last
        if last is not None and last[0] == ctl.now and last[1] == len(ctl.decisions):
            return last[2]                 # (asked again at the same moment: one decision)
        s = physics_state(ctl)
        m = mask_of(s)
        if not m.any():                    # nothing to do (run_shift then waits for a test)
            return None
        tm: Timing = ctl.visit_times
        obs = observe_state(s, tm, self.visit_features)
        a = int(self.predict(obs, m))
        valid = bool(0 <= a < len(m) and m[a])
        k = decode(a)[0] if valid else int(np.flatnonzero(m)[0]) // 2
        name = TESTERS[k]
        ctl.decisions.append({
            "i": len(ctl.decisions), "t": round(float(ctl.now), 3), "loc": s.loc,
            "action": a, "valid": valid, "tester": name, "wait": not ctl.needs_robot(name),
            "svf": ctl.choose_svf(), "mask": m.astype(int).tolist(),
            "obs": [float(x) for x in obs], "state": asdict(s), "raw": raw_state(ctl)})
        self._last = (ctl.now, len(ctl.decisions), name)
        return name


def load_policy(spec: str) -> tuple[Callable[[np.ndarray, np.ndarray], int], bool, str]:
    """A trained scheduler run "run:<dir>[@final|@best|@averaged]" as (predict, visit_features,
    name) (averaged: training/averaging.py, loaded like any checkpoint):
    its model and observation normalization, deterministic. The run's task must be
    cell_scheduler (with the expected visit times) or cell_scheduler_raw (without)."""
    import yaml
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    if not spec.startswith("run:"):
        raise ValueError(f"a policy run is \"run:<dir>[@final|@best|@averaged]\", not {spec!r}")
    path, _, which = spec[4:].partition("@")
    which = which or "final"
    run = Path(path)
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    task = meta.get("skill")
    if task not in ("cell_scheduler", "cell_scheduler_raw"):
        raise ValueError(f"{run}: a {task!r} run, not a scheduler")
    visit = task == "cell_scheduler"
    if meta.get("observation_schema") != obs_schema(visit):
        raise ValueError(f"{run}: observation {meta.get('observation_schema')!r}, the cell's "
                         f"{obs_schema(visit)!r}")
    model = PPO.load(run / meta["checkpoints"][which], device="cpu")
    norm = None
    stats = run / meta["normalization"][which]
    if stats.exists():
        import pickle
        with open(stats, "rb") as f:
            norm = pickle.load(f)
        if not isinstance(norm, VecNormalize) or not norm.norm_obs:
            norm = None

    def predict(obs: np.ndarray, mask: np.ndarray) -> int:
        x = obs if norm is None else norm.normalize_obs(obs)
        a, _ = model.predict(x, deterministic=True)
        return int(a)

    return predict, visit, f"run:{run}@{which}"


def make_scheduler(policy) -> CellScheduler:
    """The controller's scheduler for `scheduler="policy"` from `policy` (module doc)."""
    if policy is None:
        raise ValueError("scheduler 'policy' needs a policy (a scheduler, a predict callable or "
                         "\"run:<dir>\")")
    if hasattr(policy, "choose"):
        return policy
    if isinstance(policy, str):
        predict, visit, name = load_policy(policy)
        return PolicyScheduler(predict, visit, name)
    if callable(policy):
        return PolicyScheduler(policy)
    raise ValueError(f"not a scheduler policy: {policy!r}")
