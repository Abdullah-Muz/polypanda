"""Simple dispatch rules for the cell model, all given the same information (see `cell`).

A rule is two choices: **which tester** to visit next, and, on a visit, **what to load**:

Tester choice:
- ``lw``: longest waiting first (v4.1's `choose`): of the testers that need the robot now, the one
  that has waited longest; if none does, drive to the tester expected to finish first and wait
  for any test to end, then choose again (v4.1's `wait_for_testers`).
- ``ect``: soonest available, counting the drive (pre-positioning): the tester the robot could
  start on soonest, max(arrival, expected end of its test); a running one is waited at.
- ``srt``: shortest remaining test: the tester whose test is expected to end soonest (a tester
  that needs the robot now counts as 0), and among those that need it now, the one whose next
  test (of the module it would be loaded with) is expected to be shortest.
- ``svf``: shortest visit first: the tester whose visit (counting the drive there and any wait
  for its test to end) would free the robot again soonest, from the mean fitted times. The
  robot is the cell's bottleneck when tests are short, and visits differ a lot by tester (a
  pneumatic door opens itself and shuts in 1.6 s; a lid takes about 19 s to open and close in
  the scripted cell), so this rule favours the cheap testers.
- ``cyc``: a fixed cycle A -> B -> C -> A, waiting at the next tester if its test is running.
- ``rnd``: a random tester with something to do (a floor).

What to load (the retest policy):
- ``imm``: retest at once: a parked module goes into the first tester it may be retested in;
- ``bat``: batch: parked modules wait until the buffer is full or the conveyor is empty.
"""

from __future__ import annotations

import numpy as np

from polypanda.scheduling.cell import CONV, NONE, Cell, drive_s
from polypanda.scheduling.timing import KIND, TESTERS, Timing

CHOICES = ("lw", "ect", "srt", "svf", "cyc", "rnd")
LOADS = ("imm", "bat")


def load_choice(c: Cell, k: int, how: str) -> int:
    """What a visit to tester k loads under retest policy `how`."""
    el = c.eligible(k)
    conv = c.conv < c.n
    if how == "imm" or not conv or len(c.buf) >= c.cap:
        if el:
            return el[0]
    if conv:
        return CONV
    return el[0] if el else NONE


def _next_test(c: Cell, k: int, how: str) -> float:
    m = c.module_of(k, load_choice(c, k, how))
    return c.sh.nominal[c.sh.fam[m]][k] if m is not None else 0.0


def _expected_ready(c: Cell, k: int) -> float:
    return c.t if c.needs(k) else c.expected_done(k)


_MEANS: dict[int, tuple] = {}


def _means(tm: Timing) -> tuple:
    """Mean door opening, load phase and close per tester (cached per Timing)."""
    if id(tm) not in _MEANS:
        _MEANS[id(tm)] = (tm, {k: (tm.mean_open(k), tm.mean_load(k), tm.mean_close(k))
                               for k in TESTERS})
    return _MEANS[id(tm)][1]


def visit_time(c: Cell, k: int, src: int) -> float:
    """The expected robot time from now until a visit to tester k loading `src` ends: the
    drive, any wait for its test, the door, the unload, the camera and a PASS sort (the likely
    case), the fetch and the load phase and close, from the mean fitted times (a drive the fit
    lacks as `cell.drive_s` estimates it: its reverse, a rail estimate, or else the physics
    controller's longest drive from the PASS tray)."""
    tm, name = c.tm, TESTERS[k]
    op, ld, cl = _means(tm)[name]
    t = max(c.t + drive_s(tm, c.loc, name), _expected_ready(c, k)) - c.t
    loc = name
    if c.mod[k] >= 0:
        t += (0.0 if KIND[name] == "pneumatic" else op) + tm.unload[name] + tm.vision[name]
        t += tm.sort["pass"]
        loc = "tray"
    elif not c.opened[k]:
        t += op
    if src == NONE:
        return t
    if src == CONV:
        t += tm.fetch[loc] + tm.drive["infeed"][name]
    else:
        t += tm.sort["rework"] + tm.fetch[loc] - tm.fetch["vision"] + tm.drive["vision"][name]
    return t + ld + cl


class Rule:
    """A dispatch rule: `choice` in CHOICES, `load` in LOADS; callable on a Cell."""

    def __init__(self, choice: str = "lw", load: str = "imm", seed: int = 0) -> None:
        if choice not in CHOICES or load not in LOADS:
            raise ValueError(f"unknown rule {choice}/{load}")
        self.choice, self.load = choice, load
        self.name = f"{choice}-{load}"
        self.rng = np.random.default_rng([seed, 77])
        self._next = 0

    def __call__(self, c: Cell) -> tuple:
        k = getattr(self, "_" + self.choice)(c)
        if isinstance(k, tuple):
            return k
        return (k, load_choice(c, k, self.load))

    def _lw(self, c: Cell):
        need = [k for k in range(3) if c.needs(k)]
        if need:
            return min(need, key=c.ready_key)
        run = [k for k in range(3) if c.mod[k] >= 0]
        return ("wait", min(run, key=c.expected_done))

    def _ect(self, c: Cell):
        tm = c.tm

        def key(k):
            arrive = c.t + drive_s(tm, c.loc, TESTERS[k])
            return (max(arrive, _expected_ready(c, k)), c.ready_key(k))

        return min((k for k in range(3) if c.has_work(k)), key=key)

    def _srt(self, c: Cell):
        def key(k):
            return (_expected_ready(c, k) - c.t, _next_test(c, k, self.load), c.ready_key(k))

        return min((k for k in range(3) if c.has_work(k)), key=key)

    def _svf(self, c: Cell):
        def key(k):
            return (visit_time(c, k, load_choice(c, k, self.load)), c.ready_key(k))

        return min((k for k in range(3) if c.has_work(k)), key=key)

    def _cyc(self, c: Cell):
        for i in range(3):
            k = (self._next + i) % 3
            if c.has_work(k):
                self._next = (k + 1) % 3
                return k
        raise RuntimeError("no tester has work")

    def _rnd(self, c: Cell):
        ks = [k for k in range(3) if c.has_work(k)]
        return ks[int(self.rng.integers(len(ks)))]


def all_rules(seed: int = 0) -> list[Rule]:
    return [Rule(ch, ld, seed) for ch in CHOICES for ld in LOADS]


class SvfWithout:
    """v4.3 decision 4's candidate for the bar: svf that never serves tester `skip` (0 A, 1 B,
    2 C) while another tester has work (docs/v4_3_plan.md sections 6 and 10.3; the feasibility
    prototype's probe in scripts/v43_feasibility.py, made a rule). Only if no other tester has
    work (never in an unblocked shift) is `skip` considered, so a shift always finishes."""

    def __init__(self, skip: int, load: str = "imm") -> None:
        if skip not in (0, 1, 2) or load not in LOADS:
            raise ValueError(f"unknown rule svf-{load}-no{skip}")
        self.skip, self.load = skip, load
        self.name = f"svf-{load}-no{'ABC'[skip]}"

    def __call__(self, c: Cell) -> tuple:
        ks = ([k for k in range(3) if c.has_work(k) and k != self.skip]
              or [k for k in range(3) if c.has_work(k)])
        k = min(ks, key=lambda j: (visit_time(c, j, load_choice(c, j, self.load)),
                                   c.ready_key(j)))
        return (k, load_choice(c, k, self.load))
