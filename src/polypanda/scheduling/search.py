"""The schedules the rules are measured against: the best found offline with every draw known
(`offline_best`, and `exact_best` for small shifts), an online look-ahead that knows only what
the rules know (`Lookahead`), and bounds no schedule can beat (`makespan_bound`, `ceiling`).

Every search minimizes the makespan plus `SKIP_PENALTY` per skipped retest (a first fail sorted
FAIL because the buffer was full): no schedule may buy time by not retesting.

**Offline best: a pilot beam search.** The search tree's nodes are cell states, its edges the
robot's visits (every tester with something to do, waited at if running, and every load it may
take). Each child is scored by completing the shift from it with the base rules on the *true*
draws (a pilot: every such completion is itself a feasible schedule, so the best one seen is
kept); the `width` best children per level are expanded. It is a heuristic: it finds a feasible
schedule, never a better one than exists, so "offline best - best rule" is a lower bound on the
headroom; `makespan_bound` gives the other side, and `exact_best` (exhaustive, small shifts
only) measures how far the beam falls short.

**Look-ahead (online).** At each decision, every possible visit is tried, each followed by the
base rule to the end of the shift, on `samples` imagined futures (`Shift.believed`: what has not
been seen yet is drawn afresh), the same futures for every candidate; the visit with the
shortest mean makespan is taken. `depth=2` tries every pair of next visits instead.
"""

from __future__ import annotations

import numpy as np

from polypanda.scheduling.cell import AUTO_OPEN_S, Cell, Shift, play
from polypanda.scheduling.rules import Rule
from polypanda.scheduling.timing import KIND, TESTERS, Timing

PILOTS = (("svf", "imm"), ("svf", "bat"), ("srt", "imm"), ("lw", "imm"))
SKIP_PENALTY = 1000.0      # s per skipped retest


def cost(c: Cell) -> float:
    return c.t + SKIP_PENALTY * c.skipped


def _complete(c: Cell, pilots) -> tuple[float, Cell]:
    best = None
    for ch, ld in pilots:
        d = play(c.sh, Rule(ch, ld), cell=c.copy())
        if best is None or cost(d) < best[0]:
            best = (cost(d), d)
    return best


def _key(c: Cell, exact: bool = False) -> tuple:
    done = tuple(c.done[k] if c.mod[k] >= 0 else 0.0 for k in range(3))
    return (c.conv, c.buf, c.loc, tuple(c.mod), tuple(c.ntest[m] if m >= 0 else 0 for m in c.mod),
            done if exact else tuple(round(x, 1) for x in done), tuple(c.opened), c.skipped)


def offline_best(sh: Shift, width: int = 6, pilots=PILOTS) -> Cell:
    """The best complete shift found by a pilot beam search on the true draws of `sh`."""
    start = Cell(sh)
    best_c, best = _complete(start, pilots)
    beam = [start]
    while beam:
        kids: dict = {}
        for c in beam:
            for a in c.actions():
                d = c.copy()
                d.serve(*a)
                if d.finished:
                    if cost(d) < best_c:
                        best_c, best = cost(d), d
                    continue
                k = _key(d)
                if k in kids and kids[k][1].t <= d.t:
                    continue
                score, done = _complete(d, pilots)
                if score < best_c:
                    best_c, best = score, done
                kids[k] = (score, d)
        beam = [d for _, d in sorted(kids.values(), key=lambda x: (x[0], x[1].t))[:width]]
    return best


def _remaining(c: Cell, w_min: float, u_min: float) -> float:
    """A lower bound on the makespan still to come from state `c` (for pruning)."""
    left = (c.n - c.conv + len(c.buf)) * w_min + sum(m >= 0 for m in c.mod) * u_min
    ends = [c.done[k] + u_min for k in range(3) if c.mod[k] >= 0]
    return max(c.t + left, max(ends) if ends else 0.0)


def exact_best(sh: Shift, limit: int = 5_000_000) -> tuple[Cell, int, bool]:
    """The best schedule of a small shift, by depth-first search of every visit sequence (states
    reached again later are cut, and so are those that cannot beat the best so far). Returns
    (the best finished cell, nodes searched, whether the search completed within `limit`)."""
    tm = sh.timing
    u_min = (min(tm.unload.values()) + min(tm.vision.values())
             + min(tm.sort["pass"], tm.sort["fail"]))
    w_min = (min(tm.fetch.values()) + min(min(v.values()) for v in tm.drive.values())
             + min(min(d for d, s in tm.load[k] if s) for k in TESTERS)
             + min(min(c[0] for c in tm.close[k]) for k in TESTERS) + u_min)
    best = offline_best(sh, 8)
    best_c = cost(best)
    seen: dict = {}
    stack, nodes = [Cell(sh)], 0
    while stack:
        c = stack.pop()
        for a in c.actions():
            d = c.copy()
            d.serve(*a)
            nodes += 1
            if d.finished:
                if cost(d) < best_c - 1e-9:
                    best_c, best = cost(d), d
                continue
            if _remaining(d, w_min, u_min) + SKIP_PENALTY * d.skipped >= best_c - 1e-9:
                continue
            k = _key(d, exact=True)
            if seen.get(k, float("inf")) <= d.t:
                continue
            seen[k] = d.t
            stack.append(d)
        if nodes > limit:
            return best, nodes, False
    return best, nodes, True


class Lookahead:
    """The online look-ahead policy (see the module's doc)."""

    def __init__(self, base: tuple[str, str] = ("svf", "imm"), samples: int = 8, depth: int = 1,
                 seed: int = 0, margin: float = 2.0, clairvoyant: bool = False) -> None:
        """`margin` (s of mean makespan): how much better another visit must look on the
        sampled futures to be taken over the base rule's own (sampling noise otherwise makes
        the look-ahead worse than its base). `clairvoyant`: a diagnostic, not a policy: the
        roll-outs play the true future (one, with no margin), to tell what the look-ahead
        misses for lack of information from what it misses by its one-step structure."""
        self.base, self.samples, self.depth, self.margin = base, samples, depth, margin
        self.clairvoyant = clairvoyant
        if clairvoyant:
            self.samples, self.margin = 1, 0.0
        self.rng = np.random.default_rng([seed, 99])
        self.name = f"look{depth}-{base[0]}-{base[1]}"

    def _imagine(self, c: Cell) -> Cell:
        if self.clairvoyant:
            return c.copy()
        sh = c.sh.believed(c, self.rng)
        d = c.copy(sh)
        for k in range(3):                       # a running test's end, as drawn afresh
            m = d.mod[k]
            if m >= 0 and c.done[k] > c.t:
                d.done[k] = max(d.latch[k] + sh.dur[m][d.ntest[m] - 1][k], c.t + 0.05)
        return d

    def _value(self, d: Cell, first: tuple) -> float:
        d.act(first)
        if self.depth > 1 and not d.finished:
            return min(self._roll(d.copy(), a) for a in d.actions())
        return self._roll(d, None)

    def _roll(self, d: Cell, a) -> float:
        if a is not None:
            d.act(a)
        return cost(play(d.sh, Rule(*self.base), cell=d))

    def __call__(self, c: Cell) -> tuple:
        acts = c.actions()
        if len(acts) == 1:
            return acts[0]
        worlds = [self._imagine(c) for _ in range(self.samples)]
        score = [np.mean([self._value(w.copy(), a) for w in worlds]) for a in acts]
        best = int(np.argmin(score))
        mine = Rule(*self.base)(c)
        if mine in acts and score[acts.index(mine)] <= score[best] + self.margin:
            return mine           # the base rule's own choice, unless clearly beaten
        return acts[best]


# --- bounds ---------------------------------------------------------------------------------
def makespan_bound(sh: Shift) -> dict:
    """Lower bounds on the makespan of shift `sh` with every draw known (no schedule can end
    sooner), on the assumption that no retest is skipped.

    - **robot**: the sum, over the visits every schedule must make, of their robot work, each
      part at its cheapest tester and its cheapest drive;
    - **testers**: the testers' busy time shared over the three. In the v4.1 visit a tester is
      open and idle from the moment its door opens until the next module's latch, so each test
      holds its tester for the fetch of its module, the drive back, its load phase and latch,
      the test, and after it the door opening, the unload, the vision camera and the sort (or
      park) of the module, during which the tester cannot start another test; each at its
      cheapest tester."""
    tm, sc, n = sh.timing, sh.sc, sh.sc.n_modules
    fetch_min = min(tm.fetch.values())
    bfetch_min = tm.sort["rework"] + fetch_min - tm.fetch["vision"]
    hop = min(min(v.values()) for k, v in tm.drive.items() if k in TESTERS)

    def opened(k, m, j):
        return AUTO_OPEN_S if KIND[TESTERS[k]] == "pneumatic" else sh.open_[k][m][j]

    robot = tester = 0.0
    for m in range(n):
        tests = 2 if (sc.retest and sh.fails(m, 0) and not sh.vis[m]) else 1
        for j in range(tests):
            src = (fetch_min if j == 0 else bfetch_min)
            out = (tm.sort["rework"] if j < tests - 1
                   else tm.sort["fail" if (sh.fails(m, j) or sh.vis[m]) else "pass"])
            back = tm.drive["infeed" if j == 0 else "vision"]
            if not sh.load[0][m][j][1]:          # it will not seat, wherever it goes
                robot += min(src + back[nm] + sh.load[k][m][j][0]
                             for k, nm in enumerate(TESTERS))
                break
            per_k, busy_k = [], []
            for k, nm in enumerate(TESTERS):
                ld = sh.load[k][m][j][0]
                cd, off = sh.close[k][m][j]
                after = opened(k, m, j) + tm.unload[nm] + tm.vision[nm] + out
                per_k.append(hop + src + back[nm] + ld + cd + after)
                busy_k.append(src + back[nm] + ld + off + sh.dur[m][j][k] + after)
            robot += min(per_k)
            tester += min(busy_k)
    return {"robot": round(0.65 + robot, 2), "testers": round(0.65 + tester / 3, 2)}


def ceiling(sc, tm: Timing, sh_means: dict) -> dict:
    """The steady-state throughput ceiling (judged modules per hour) of a scenario, from mean
    times: min(robot-bound, tester-bound). `sh_means`: the mean test time per tester (s) and
    the mean tests per judged module (1 + retest share), measured over the scenario's shifts.

    Each test needs one visit (drive, open, unload, vision, sort or park, fetch, drive back,
    load, close), and visits cost the robot different times at different testers. Each tester's
    cycle is its test plus the part of the visit during which it is open and idle (from the
    open to the latch).

    - robot-bound: every visit at the cheapest tester (no tester limit);
    - tester-bound: every tester cycling flat out (no robot limit);
    - ceiling: the best mix of visits per hour x_k under both limits (sum x_k V_k <= 3600,
      x_k <= 3600 / cycle_k), a small linear programme solved greedily (cheapest visits
      first), per judged module."""
    r = sh_means["tests_per_module"]
    sort = (1 - tm.p_bad) * tm.sort["pass"] + tm.p_bad * tm.sort["fail"]
    visit, idle = {}, {}
    for k in TESTERS:
        op = 0.0 if KIND[k] == "pneumatic" else tm.mean_open(k)
        cl = tm.mean_close(k)
        off = float(np.mean([c[1] for c in tm.close[k]]))
        common = (op + tm.unload[k] + tm.vision[k] + sort + tm.fetch["tray"]
                  + tm.drive["infeed"][k] + tm.mean_load(k))
        visit[k] = 1.5 + common + cl
        idle[k] = common + off
    cap = {k: 3600.0 / (sh_means["test_s"][k] + idle[k]) for k in TESTERS}
    robot = 3600.0 / (min(visit.values()) * r)
    testers = sum(cap.values()) / r
    left, total = 3600.0, 0.0
    for k in sorted(TESTERS, key=visit.get):
        x = min(cap[k], left / visit[k])
        total += x
        left -= x * visit[k]
    return {"robot_bound": round(float(robot), 2), "tester_bound": round(float(testers), 2),
            "ceiling": round(float(total / r), 2),
            "visit_s": {k: round(v, 1) for k, v in visit.items()},
            "tester_cycle_s": {k: round(3600.0 / c, 1) for k, c in cap.items()}}
