"""A discrete-event model of the test cell: one robot on a rail serving three testers.

The robot works in **visits**, as v4.1's `TestCellController.serve` does. A visit to tester k:
drive to k (and wait there if its test is still running); open the door (a pneumatic tester
opens itself when its test ends); if a tested module is in the nest, unload it, show it to the
vision camera and sort it (PASS tray or FAIL bin), or, new in v4.3, **park** it on the buffer
spot to be retested; then fetch the next module (off the conveyor, or a parked one off the
buffer), drive back to k, insert it (the load phase, with its retries), close the door (the test
starts when the latch catches, part way through the close). The door stays open and the tester
idle for the whole visit: one gripper, and the door is worked with an empty hand.

Every duration and every outcome of a shift is drawn up front (`Shift`), indexed by module and
tester, so every policy plays the same shift (common random numbers) and the offline search can
know it all in advance.

**Tests (v4.3's approved change).** Each module belongs to a product family; a family has a
nominal test time, spread evenly over the scenario's range (e.g. 60-240 s), and each tester runs
it a little faster or slower (a factor drawn once per shift in [1 - spread, 1 + spread]); each
test then varies around that (lognormal, `test_cv`). A bad module fails every test; a good one
fails a test falsely with probability `p_false_fail`, independently per test. A module that fails
its first test is parked and retested once, on a different tester: fail-fail is FAIL, fail-pass
is PASS. If the buffer is full, it is sorted FAIL without a retest (a "skipped retest").

**What policies know** (`Cell` fields a rule may read): the testers' states, when each running
test started and the family table (so the *expected* end of each test, not the drawn one), the
family of the module at the pick point (the barcode camera over it is fixed), the buffer's
modules and the testers they failed on, and the results of finished tests. The offline search
(`search.offline_best`) is the only policy that reads the drawn future.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from polypanda.scheduling.timing import KIND, TESTERS, Timing

AUTO_OPEN_S = 0.15


def drive_s(tm: Timing, src: str, name: str) -> float:
    """The fitted drive from `src` to tester `name`. A cell lock's fit can lack one: a drive
    between two testers its development shifts never made (scripts/fit_cell_visit_times.py
    estimates none of those, only a tester's drive to itself). Such a drive is taken as the
    physics controller (TestCellController.visit_time) and the observation
    (observation.expected_visit) take it: the longest drive from the PASS tray."""
    d = tm.drive.get(src, {}).get(name)
    return max(tm.drive.get("tray", {}).values()) if d is None else d
NONE, CONV = -2, -1          # a visit's source: nothing to load, the conveyor (>= 0: buffer slot)


@dataclass(frozen=True)
class Scenario:
    """One cell setting. `test_s` None: every test lasts `fixed_test` (v4.1)."""
    name: str = "v41"
    n_modules: int = 30
    test_s: tuple[float, float] | None = None
    fixed_test: float = 45.0
    families: int = 4
    tester_spread: float = 0.10
    test_cv: float = 0.05
    p_false_fail: float = 0.0
    p_bad: float | None = None             # None: as fitted (v4.1's tests)
    p_vision_reject: float | None = None   # None: as fitted
    retest: bool = False
    buffer: int = 2

    def with_(self, **kw) -> Scenario:
        return replace(self, **kw)


class Shift:
    """Every draw of one shift: the modules (family, bad, rejected by the camera, the false-fail
    draws of their two tests), the test times per module and tester, and the robot's variable
    times (opening tester k to take module m out, its load phase and close into k)."""

    def __init__(self, sc: Scenario, timing: Timing, seed: int) -> None:
        self.sc, self.timing, self.seed = sc, timing, seed
        rng = np.random.default_rng([seed, 4300])
        n = sc.n_modules
        self.p_bad = timing.p_bad if sc.p_bad is None else sc.p_bad
        self.p_vis = timing.p_vision_reject if sc.p_vision_reject is None else sc.p_vision_reject
        if sc.test_s is None:
            self.nominal = [[sc.fixed_test] * 3]
            self.fam = [0] * n
        else:
            lo, hi = sc.test_s
            base = np.linspace(lo, hi, sc.families) if sc.families > 1 else [0.5 * (lo + hi)]
            f = rng.uniform(1 - sc.tester_spread, 1 + sc.tester_spread, (len(base), 3))
            self.nominal = [[float(b * f[i, k]) for k in range(3)] for i, b in enumerate(base)]
            self.fam = [int(x) for x in rng.integers(0, len(base), n)]
        self.noise = self._noise(rng, n)
        self.bad = [bool(x) for x in rng.random(n) < self.p_bad]
        self.vis = [bool(x) for x in rng.random(n) < self.p_vis]
        self.uff = [[float(a), float(b)] for a, b in rng.random((n, 2))]
        self._robot(rng, n)
        self._durations()

    def _durations(self) -> None:
        """dur[m][j][k]: test j of module m in tester k: the family table's time for k, times
        the test's own deviation (one per test, wherever it runs)."""
        self.dur = [[[self.nominal[self.fam[m]][k] * self.noise[m][j] for k in range(3)]
                     for j in range(2)] for m in range(self.sc.n_modules)]

    def _noise(self, rng: np.random.Generator, n: int) -> list[list[float]]:
        cv = self.sc.test_cv if self.sc.test_s is not None else 0.0
        if cv <= 0:
            return [[1.0, 1.0] for _ in range(n)]
        s = math.sqrt(math.log(1 + cv * cv))
        return np.exp(rng.normal(-s * s / 2, s, (n, 2))).tolist()

    def _robot(self, rng: np.random.Generator, n: int) -> None:
        """The robot's variable times, per module and test j (first, retest): one quantile per
        (module, test) for each of the door opening, the close and the load phase, read off
        each tester's own pool, so a tester's times keep their own spread but no schedule can
        pick a tester for a lucky draw that only exists there (an offline search would). A
        load seats or not with the pooled not-seated share, whatever the tester."""
        t = self.timing
        u = rng.random((n, 2, 4))

        def q(pool, x):
            return pool[min(int(x * len(pool)), len(pool) - 1)]

        opens = [sorted(t.open[k]) for k in TESTERS]
        closes = [sorted(t.close[k]) for k in TESTERS]
        seated = [sorted(d for d, s in t.load[k] if s) for k in TESTERS]
        missed = sorted(d for k in TESTERS for d, s in t.load[k] if not s)
        p_miss = len(missed) / sum(len(t.load[k]) for k in TESTERS)
        self.open_ = [[[q(opens[k], u[m, j, 0]) for j in range(2)] for m in range(n)]
                      for k in range(3)]                                  # [k][m][j]
        self.close = [[[q(closes[k], u[m, j, 1]) for j in range(2)] for m in range(n)]
                      for k in range(3)]                                  # -> [dur, latch]
        self.load = [[[[q(seated[k], u[m, j, 2]), 1.0] if u[m, j, 3] >= p_miss
                       else [q(missed, u[m, j, 2]), 0.0] for j in range(2)] for m in range(n)]
                     for k in range(3)]                                   # -> [dur, seated]
        self.open0 = [q(opens[k], x) for k, x in enumerate(rng.random(3))]

    def fails(self, m: int, j: int) -> bool:
        """Does test j (0: first, 1: retest) of module m fail?"""
        return self.bad[m] or self.uff[m][j] < self.sc.p_false_fail

    def believed(self, cell: Cell, rng: np.random.Generator) -> Shift:
        """A copy of this shift as an online policy may imagine it from `cell`'s state: what
        it has seen kept (the families up to the module at the pick point, the results of
        finished tests), everything else drawn afresh (test times, outcomes, robot times). A
        parked module is bad with its posterior probability given its failed first test."""
        b = Shift.__new__(Shift)
        b.__dict__.update(self.__dict__)
        n = self.sc.n_modules
        b.fam = list(self.fam)
        if self.sc.test_s is not None:
            known = min(cell.conv + 1, n)
            new = rng.integers(0, len(self.nominal), n)
            for m in range(known, n):
                b.fam[m] = int(new[m])
        b.noise = b._noise(rng, n)
        prior, pff = self.p_bad, self.sc.p_false_fail
        post = prior / (prior + (1 - prior) * pff) if prior + pff > 0 else 0.0
        u = rng.random((n, 4))
        b.bad, b.vis, b.uff = list(self.bad), list(self.vis), [list(x) for x in self.uff]
        failed_first = {m for m, _ in cell.buf} | {
            cell.mod[k] for k in range(3) if cell.mod[k] >= 0 and cell.ntest[cell.mod[k]] == 2}
        for m in range(n):
            if cell.seen[m]:                  # its first result is known (and it failed)
                b.bad[m] = bool(u[m, 0] < post) if m in failed_first else self.bad[m]
                b.vis[m] = False
                b.uff[m][1] = float(u[m, 3])
            elif not cell.done_with[m]:
                b.bad[m] = bool(u[m, 0] < prior)
                b.vis[m] = bool(u[m, 1] < self.p_vis)
                b.uff[m] = [float(u[m, 2]), float(u[m, 3])]
        b._robot(rng, n)
        b._durations()
        return b


class Cell:
    """The cell's state, advanced one visit at a time (`serve`) or by a wait (`wait_any`)."""

    __slots__ = ("sh", "sc", "tm", "t", "loc", "mod", "done", "latch", "opened", "since",
                 "conv", "buf", "ntest", "first", "seen", "done_with", "judged", "not_tested",
                 "false_rejects", "escapes", "retests", "recovered", "skipped", "wait", "run",
                 "visits", "trace", "_bfetch", "cap", "n")

    def __init__(self, sh: Shift, trace: bool = False) -> None:
        self.sh, self.sc, self.tm = sh, sh.sc, sh.timing
        self.n, self.cap = sh.sc.n_modules, sh.sc.buffer
        self.t, self.loc = 0.65, "home"            # (v4.1: the first move starts at 0.65 s)
        self.mod = [-1, -1, -1]
        self.done = [0.0, 0.0, 0.0]
        self.latch = [0.0, 0.0, 0.0]
        self.opened = [False, False, False]
        self.since = [0.0, 0.001, 0.002]           # A, then B, then C (v4.1's run_shift)
        self.conv = 0
        self.buf: tuple = ()                       # ((module, tester it failed on), ...)
        self.ntest = [0] * self.n
        self.first = [-1] * self.n
        self.seen = [False] * self.n               # first result known (to a policy)
        self.done_with = [False] * self.n          # sorted or sent to rework
        self.judged = self.not_tested = self.false_rejects = self.escapes = 0
        self.retests = self.recovered = self.skipped = self.visits = 0
        self.wait = self.run = 0.0
        self.trace = [] if trace else None
        tm = self.tm
        self._bfetch = {p: tm.sort["rework"] + tm.fetch[p] - tm.fetch["vision"] for p in tm.fetch}

    def copy(self, sh: Shift | None = None) -> Cell:
        c = Cell.__new__(Cell)
        for s in Cell.__slots__:
            setattr(c, s, getattr(self, s))
        for s in ("mod", "done", "latch", "opened", "since", "ntest", "first", "seen",
                  "done_with"):
            setattr(c, s, list(getattr(self, s)))
        c.trace = None
        if sh is not None:
            c.sh = sh
        return c

    # --- what a policy may ask ------------------------------------------------------------
    def is_done(self, k: int) -> bool:
        return self.mod[k] >= 0 and self.done[k] <= self.t

    def running(self, k: int) -> bool:
        return self.mod[k] >= 0 and self.done[k] > self.t

    def eligible(self, k: int) -> list[int]:
        """Buffer slots whose module may be retested in tester k (not the one it failed on)."""
        return [i for i, (_, f) in enumerate(self.buf) if f != k]

    def sources(self, k: int) -> list[int]:
        """What a visit to k may load: the conveyor (CONV), a buffer slot, or nothing (NONE,
        only to unload a tester when nothing can be loaded into it)."""
        out = [CONV] if self.conv < self.n else []
        out += self.eligible(k)
        if not out and self.mod[k] >= 0:
            out = [NONE]
        return out

    def needs(self, k: int) -> bool:
        """Tester k needs the robot now: its test is done, or it is empty and something can be
        loaded into it."""
        if self.mod[k] >= 0:
            return self.done[k] <= self.t
        return self.conv < self.n or bool(self.eligible(k))

    def has_work(self, k: int) -> bool:
        """A visit to k (now or after its test) does something."""
        return self.mod[k] >= 0 or self.needs(k)

    def actions(self) -> list[tuple[int, int]]:
        """Every visit the robot can make now, as (tester, source): to a tester that needs it,
        or to a running one (the robot waits there until its test ends)."""
        return [(k, s) for k in range(3) if self.has_work(k) for s in self.sources(k)]

    def expected_done(self, k: int) -> float:
        """When tester k's running test is expected to end (the family table's time)."""
        m = self.mod[k]
        return self.latch[k] + self.sh.nominal[self.sh.fam[m]][k]

    def ready_key(self, k: int) -> float:
        """Since when tester k has needed the robot (v4.1's ready_since)."""
        return self.done[k] if self.mod[k] >= 0 else self.since[k]

    def lead_family(self) -> int | None:
        return self.sh.fam[self.conv] if self.conv < self.n else None

    def module_of(self, k: int, src: int) -> int | None:
        if src == CONV:
            return self.conv if self.conv < self.n else None
        if src >= 0:
            return self.buf[src][0]
        return None

    @property
    def finished(self) -> bool:
        return self.conv >= self.n and not self.buf and self.mod == [-1, -1, -1]

    # --- moving the cell on -----------------------------------------------------------------
    def wait_any(self, k: int) -> None:
        """v4.1's wait_for_testers: drive to tester k and wait until any running test ends."""
        tm = self.tm
        t = self.t + drive_s(tm, self.loc, TESTERS[k])
        ends = [self.done[j] for j in range(3) if self.mod[j] >= 0]
        t_end = max(t, min(ends)) if ends else t
        self.wait += t_end - t
        self.t, self.loc = t_end, TESTERS[k]
        if self.trace is not None:
            self.trace.append(("wait", k, round(self.t, 2)))

    def serve(self, k: int, src: int) -> None:
        """One visit to tester k loading `src` (see `sources`); waits for a running test."""
        sh, tm, name = self.sh, self.tm, TESTERS[k]
        t = self.t + drive_s(tm, self.loc, name)
        loc = name
        m = self.mod[k]
        self.visits += 1
        if m >= 0:
            j = self.ntest[m] - 1
            if self.done[k] > t:
                self.wait += self.done[k] - t
                t = self.done[k]
            if KIND[name] == "pneumatic":
                t = max(t, self.done[k] + AUTO_OPEN_S)
            else:
                t += sh.open_[k][m][j]
            t += tm.unload[name] + tm.vision[name]
            self.seen[m] = True
            fail = sh.fails(m, j)
            if not fail:
                self.recovered += j == 1
                t, loc = self._sort(m, t, sh.vis[m])
            elif j == 0 and self.sc.retest and not sh.vis[m]:
                if len(self.buf) < self.cap:
                    t += tm.sort["rework"]
                    loc = "vision"
                    self.buf = self.buf + ((m, k),)
                else:
                    self.skipped += 1
                    t, loc = self._sort(m, t, True)
            else:
                t, loc = self._sort(m, t, True)
            self.mod[k] = -1
            self.opened[k] = True
        elif not self.opened[k]:
            t += sh.open0[k]
            self.opened[k] = True
        if src == NONE:
            self.since[k] = t
            self.t, self.loc = t, loc
            self._log(k, src, None)
            return
        if src == CONV:
            m2 = self.conv
            self.conv += 1
            t += tm.fetch[loc] + tm.drive["infeed"][name]
        else:
            m2 = self.buf[src][0]
            self.buf = self.buf[:src] + self.buf[src + 1:]
            t += self._bfetch[loc] + tm.drive["vision"][name]
            self.retests += 1
        j2 = self.ntest[m2]
        ld, seated = sh.load[k][m2][j2]
        t += ld
        if seated:
            cd, off = sh.close[k][m2][j2]
            start = t + off
            t += cd
            self.mod[k], self.latch[k] = m2, start
            self.done[k] = start + sh.dur[m2][j2][k]
            self.run += sh.dur[m2][j2][k]
            self.opened[k] = False
            self.ntest[m2] += 1
            if self.first[m2] < 0:
                self.first[m2] = k
            loc = name
        else:                         # would not seat: to the REWORK tray, not tested
            self.not_tested += 1
            self.done_with[m2] = True
            self.since[k] = t
            loc = "vision"
        self.t, self.loc = t, loc
        self._log(k, src, m2)

    def _sort(self, m: int, t: float, fail: bool) -> tuple[float, str]:
        self.judged += 1
        self.done_with[m] = True
        if fail and not self.sh.bad[m]:
            self.false_rejects += 1
        if not fail and self.sh.bad[m]:
            self.escapes += 1
        return t + self.tm.sort["fail" if fail else "pass"], "bin" if fail else "tray"

    def _log(self, k: int, src: int, m: int | None) -> None:
        if self.trace is not None:
            self.trace.append(("serve", k, src, m, round(self.t, 2)))

    def act(self, a: tuple) -> None:
        """Apply an action: (k, src) a visit; ("wait", k) v4.1's wait."""
        if a[0] == "wait":
            self.wait_any(a[1])
        else:
            self.serve(*a)

    # --- results ------------------------------------------------------------------------------
    def kpis(self) -> dict:
        span = self.t
        return {"makespan_s": round(span, 2), "judged": self.judged,
                "judged_per_hour": round(3600.0 * self.judged / span, 3),
                "not_tested": self.not_tested, "utilization": round(self.run / (3 * span), 4),
                "robot_wait_share": round(self.wait / span, 4), "retests": self.retests,
                "recovered": self.recovered, "skipped_retests": self.skipped,
                "false_rejects": self.false_rejects, "escapes": self.escapes,
                "visits": self.visits}


def play(sh: Shift, policy, trace: bool = False, cell: Cell | None = None,
         max_steps: int = 10_000) -> Cell:
    """Play shift `sh` (from `cell`, or its start) with `policy(cell) -> action` to its end."""
    c = cell if cell is not None else Cell(sh, trace)
    for _ in range(max_steps):
        if c.finished:
            return c
        c.act(policy(c))
    raise RuntimeError("the shift did not finish (a policy that never serves?)")
