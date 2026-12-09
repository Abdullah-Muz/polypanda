"""v4.3 feasibility (non-binding): the cell's scheduler as a Gymnasium environment.

**Feasibility, non-binding.** Built for the v4.3 plan's feasibility check
([docs/v4_3_plan.md](../../../docs/v4_3_plan.md), section 10): no target, set or seed of any
kind is fixed here, and nothing trained on it is a result.

One episode is one **shift** of the discrete-event model of the test cell
(`scheduling/cell.py`, built for the headroom check, [docs/v4_3_headroom.md]). One step is one
**decision**: at every moment the robot is free (a visit has just ended, or the shift starts),
the policy chooses the next visit, as the dispatch rules do:

- **which tester** (A lid, B drawer, C pneumatic); a tester whose test is still running is
  driven to and waited at, as svf does;
- **what to load** into it: a parked module first (a retest at once, the rules' `imm`) or the
  next module off the conveyor first (each falls back to the other, then to nothing).

So ``action = 2 * tester + load`` (6 actions). An action is valid when its tester has work
(`Cell.has_work`); `action_masks()` gives the mask (the form sb3-contrib's MaskablePPO reads).
Plain PPO may still choose an invalid one: it is replaced by the first valid tester with the same
load preference and costs `invalid_penalty` (counted in `info["invalid"]`).

**Reward:** minus the shift time the visit took (s / `reward_scale`), minus
`skip_penalty` s per skipped retest (as the headroom check's searches, so no policy buys time by
binning first fails). Every module of a shift is judged except the insertion misses, which are
drawn per module whatever the policy does, so the return is minus the makespan: maximizing it is
maximizing judged modules per hour.

**Observation: only what a real cell controller knows** (the same information the rules and the
look-ahead get, `scheduling/cell.py`): each tester's state (empty, running, done, door open),
how long its test has run and is expected to run (the family table's time, never the drawn one),
the family's nominal time and whether it is a retest, how long the tester has waited; the robot's
place; the modules left on the conveyor and the family at the pick point (the barcode camera);
the buffer's modules and the tester each failed on; the time into the shift; the family table
and the false-fail rate (process knowledge). With `visit_features` on, also the controller's own
expected robot time of each of the six visits, from its mean fitted times (exactly what svf
ranks by; computed from the above, no hidden draw). Never: drawn test times, drawn outcomes, a
module's true badness, whether a load will seat, the robot's drawn times.
"""

from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from polypanda.scheduling.cell import CONV, NONE, Cell, Scenario, Shift
from polypanda.scheduling.rules import visit_time
from polypanda.scheduling.search import SKIP_PENALTY
from polypanda.scheduling.timing import PLACES, Timing

N_ACTIONS = 6
MAX_FAMILIES = 4
MAX_BUFFER = 2
T_SCALE = 300.0          # s: test times and waits are given in units of 300 s
VISIT_SCALE = 100.0      # s: expected visit times in units of 100 s


def decode(action: int) -> tuple[int, int]:
    """(tester, load preference: 0 parked module first, 1 conveyor first)."""
    a = int(action)
    return a // 2, a % 2


def source(c: Cell, k: int, pref: int) -> int:
    """What a visit to tester k loads under load preference `pref` (0 is the rules' `imm`)."""
    el = c.eligible(k)
    conv = c.conv < c.n
    if pref == 0:
        return el[0] if el else (CONV if conv else NONE)
    return CONV if conv else (el[0] if el else NONE)


def to_action(c: Cell, a: tuple) -> int:
    """The env action of a rule's visit `a` = (tester, source) (a rule loads the first eligible
    parked module, as `source` does)."""
    k, src = a
    return 2 * k + 1 if (src == CONV and c.eligible(k)) else 2 * k


def mask(c: Cell) -> np.ndarray:
    ok = np.array([c.has_work(k) for k in range(3)], dtype=bool)
    return np.repeat(ok, 2)


def obs_size(visit_features: bool = True) -> int:
    per_tester = 4 + 2 + 2 + 1 + 1
    glob = len(PLACES) + 2 + MAX_FAMILIES + MAX_BUFFER * 4 + 1 + MAX_FAMILIES * 3 + 2
    return 3 * per_tester + glob + (N_ACTIONS if visit_features else 0)


def observe(c: Cell, visit_features: bool = True) -> np.ndarray:
    """The observation of cell state `c` (see the module doc). Reads only `Cell` state a rule may
    read and the shift's family table; never a drawn duration or outcome."""
    sh, t = c.sh, c.t
    out: list[float] = []
    for k in range(3):
        m = c.mod[k]
        running, done = c.running(k), c.is_done(k)
        empty = m < 0
        out += [float(empty), float(running), float(done), float(c.opened[k])]
        if m >= 0:
            nominal = sh.nominal[sh.fam[m]][k]
            elapsed = t - c.latch[k]
            # done is a signal the cell sees; a running test's end is only expected
            remaining = 0.0 if done else max(c.expected_done(k) - t, -T_SCALE)
            out += [min(elapsed / T_SCALE, 3.0), remaining / T_SCALE,
                    nominal / T_SCALE, float(c.ntest[m] >= 2)]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
        waited = (t - c.ready_key(k)) if c.needs(k) else 0.0
        out += [min(max(waited, 0.0) / T_SCALE, 3.0), float(c.has_work(k))]
    out += [float(c.loc == p) for p in PLACES]
    out += [(c.n - c.conv) / max(c.n, 1), float(c.conv < c.n)]
    lead = c.lead_family()
    out += [float(lead == f) for f in range(MAX_FAMILIES)]
    for i in range(MAX_BUFFER):
        if i < len(c.buf):
            _, failed_on = c.buf[i]
            out += [1.0] + [float(failed_on == k) for k in range(3)]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
    out += [min(t / 3600.0, 4.0)]
    table = np.zeros((MAX_FAMILIES, 3))
    nom = np.asarray(sh.nominal, dtype=float)[:MAX_FAMILIES]
    table[: nom.shape[0]] = nom / T_SCALE
    out += table.ravel().tolist()
    out += [c.sc.p_false_fail * 10.0, len(c.buf) / max(c.cap, 1)]
    if visit_features:
        for k in range(3):
            for pref in (0, 1):
                if c.has_work(k):
                    out.append(min(visit_time(c, k, source(c, k, pref)) / VISIT_SCALE, 6.0))
                else:
                    out.append(6.0)
    return np.asarray(out, dtype=np.float32)


class CellScheduleEnv(gym.Env):
    """The scheduler's environment (see the module doc). **Feasibility, non-binding.**

    `scenarios` / `timings`: one is drawn per episode (uniformly; a Timing per scenario, or one
    for all). `seed_range`: the shift seeds training draws from (half-open); `reset(options=
    {"shift_seed": s, "scenario": i})` plays a given shift (evaluation)."""

    metadata = {"render_modes": []}

    def __init__(self, scenarios: Scenario | Sequence[Scenario], timings: Timing | Sequence[Timing],
                 seed_range: tuple[int, int] = (1_000_000, 2_000_000), reward_scale: float = 100.0,
                 skip_penalty: float = SKIP_PENALTY, invalid_penalty: float = 0.5,
                 visit_features: bool = True) -> None:
        super().__init__()
        self.scenarios = [scenarios] if isinstance(scenarios, Scenario) else list(scenarios)
        tms = [timings] if isinstance(timings, Timing) else list(timings)
        if len(tms) == 1:
            tms = tms * len(self.scenarios)
        if len(tms) != len(self.scenarios):
            raise ValueError("one Timing, or one per scenario")
        self.timings = tms
        self.seed_range = seed_range
        self.reward_scale, self.skip_penalty = reward_scale, skip_penalty
        self.invalid_penalty, self.visit_features = invalid_penalty, visit_features
        n = obs_size(visit_features)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.cell: Cell | None = None
        self.invalid = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        i = options.get("scenario")
        if i is None:
            i = int(self.np_random.integers(len(self.scenarios)))
        s = options.get("shift_seed")
        if s is None:
            s = int(self.np_random.integers(*self.seed_range))
        self.scenario_index, self.shift_seed = int(i), int(s)
        self.cell = Cell(Shift(self.scenarios[i], self.timings[i], self.shift_seed))
        self.invalid = 0
        return observe(self.cell, self.visit_features), self._info()

    def action_masks(self) -> np.ndarray:
        return mask(self.cell)

    def step(self, action):
        c = self.cell
        k, pref = decode(action)
        penalty = 0.0
        if not c.has_work(k):
            k = next(j for j in range(3) if c.has_work(j))
            self.invalid += 1
            penalty = self.invalid_penalty
        t0, skipped0 = c.t, c.skipped
        c.serve(k, source(c, k, pref))
        reward = -((c.t - t0) + self.skip_penalty * (c.skipped - skipped0)) / self.reward_scale
        reward -= penalty
        done = c.finished
        info = self._info()
        if done:
            info["kpis"] = c.kpis()
        return observe(c, self.visit_features), float(reward), done, False, info

    def _info(self) -> dict:
        return {"scenario": self.scenario_index, "shift_seed": self.shift_seed,
                "invalid": self.invalid, "t": self.cell.t}


class PolicyScheduler:
    """A trained policy as a dispatch rule on the cell model (`scheduling.cell.play`), for paired
    comparisons with the rules on the same shifts. `predict(obs, mask) -> action`."""

    def __init__(self, predict, visit_features: bool = True, name: str = "policy") -> None:
        self.predict, self.visit_features, self.name = predict, visit_features, name
        self.invalid = 0

    def __call__(self, c: Cell) -> tuple[int, int]:
        m = mask(c)
        a = int(self.predict(observe(c, self.visit_features), m))
        k, pref = decode(a)
        if not m[a]:
            self.invalid += 1
            k = next(j for j in range(3) if c.has_work(j))
        return (k, source(c, k, pref))
