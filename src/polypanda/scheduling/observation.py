"""v4.3: the scheduler's observation, one definition for the cell model and the physics cell.

docs/v4_3_plan.md sections 4.3 and 5.2 (decision 5). A scheduler sees only what a real cell
controller knows. Both cells describe that in the same abstract form, `SchedState`:
- the cell model (`scheduling/cell.Cell`) through `state_of`;
- the physics cell (`control/test_cell.TestCellController`) through
  `control/cell_scheduler.physics_state`.

`observe_state` turns a `SchedState` into the policy's vector, so the two cells give the same
vector for the same state by construction; what has to be shown (tests/test_cell_scheduler.py)
is that the two extractions read the same state the same way (`state_of` on a model cell built
from a recorded physics decision gives the physics observation).

**Per tester** (A lid, B drawer, C pneumatic): empty, running or done (a finished or aborted
test: it needs the robot); its door open (an empty tester's door, as the robot left it); blocked
(taken out of the shift: door failures in physics, decision 8's random blocks in training); how
long its test has run and is **expected** to run (the family table's nominal time, never the
drawn one), the nominal time and whether its module is on its retest; how long it has waited
for the robot; whether a visit to it does anything. A blocked tester shows only its flag.

**The robot:** where it is (`timing.PLACES`). **The conveyor:** modules left (as a share of the
shift and in units of 60 modules), and the family of the module at the pick point (the barcode
camera over it). **The buffer:** each parked module and the tester it failed on. **The shift:**
time into it; the family table, the false-fail rate and whether retests are on with their
buffer's size (process knowledge).

**Optional (decision 5): the controller's own expected time of each of the six visits**
(`expected_visit`, from the cell's mean fitted times, the numbers svf ranks by). The Timing used
is the controller's *believed* one (the cell lock's fit), never the shift's drawn or perturbed
times. `visit_features=False` is the raw-observation ablation.

**Never:** drawn test times or outcomes, a module's true badness, whether a load will seat, the
robot's drawn times, the families behind the pick point, when a hidden test really ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from polypanda.scheduling.cell import CONV, NONE, Cell, drive_s
from polypanda.scheduling.timing import KIND, PLACES, TESTERS, Timing

OBS_SCHEMA = "cell-schedule-v1"          # (+ "-raw" without the expected visit times)
N_ACTIONS = 6                            # 2 * tester + load preference
MAX_FAMILIES = 4
MAX_BUFFER = 2
T_SCALE = 300.0          # s: test times and waits in units of 300 s
VISIT_SCALE = 100.0      # s: expected visit times in units of 100 s
VISIT_CLIP = 6.0         # (600 s; also the value of a visit that does nothing)
MODULES_SCALE = 60.0     # modules left in units of the longest training shift
PER_TESTER = 11


@dataclass(frozen=True)
class TesterView:
    """One tester as the controller knows it. Times are seconds into the shift."""
    state: str                  # "empty", "running", "done" or "other" (physics: loaded, shut)
    door_open: bool             # an empty tester's door left open
    blocked: bool
    needs: bool                 # needs the robot now (test ended, or empty with work)
    has_work: bool              # a visit (now, or after its test) does something
    latch: float | None = None  # when its test started
    nominal: float | None = None  # its test's expected duration (the family table's)
    retest: bool = False        # its module is on its retest
    ready: float = 0.0          # since when it has needed the robot (only when `needs`)


@dataclass(frozen=True)
class SchedState:
    t: float                                   # s into the shift
    loc: str                                   # timing.PLACES
    testers: tuple[TesterView, ...]
    n: int                                     # modules in the shift
    left: int                                  # modules not yet taken off the conveyor
    lead_family: int | None                    # the family at the pick point
    buffer: tuple[int, ...]                    # per parked module: the tester it failed on
    eligible: tuple[tuple[int, ...], ...]      # per tester: buffer slots it may retest
    family_table: tuple[tuple[float, ...], ...]
    p_false_fail: float
    retest: bool
    buffer_cap: int


def obs_size(visit_features: bool = True) -> int:
    glob = len(PLACES) + 3 + MAX_FAMILIES + MAX_BUFFER * 4 + 1 + MAX_FAMILIES * 3 + 3
    return 3 * PER_TESTER + glob + (N_ACTIONS if visit_features else 0)


def feature_names(visit_features: bool = True) -> list[str]:
    """Each observation feature's name, in `observe_state`'s order (the decision log's range
    check reads them)."""
    out = []
    for k in TESTERS:
        out += [f"{k}_{x}" for x in ("empty", "running", "done", "door_open", "elapsed",
                                     "remaining", "nominal", "retest", "waited", "has_work",
                                     "blocked")]
    out += [f"robot_at_{p}" for p in PLACES]
    out += ["left_share", "left_per_60", "left_any"]
    out += [f"pick_family_{f}" for f in range(MAX_FAMILIES)]
    for i in range(MAX_BUFFER):
        out += [f"buffer{i}_full"] + [f"buffer{i}_failed_{k}" for k in TESTERS]
    out += ["shift_h"]
    out += [f"family{f}_nominal_{k}" for f in range(MAX_FAMILIES) for k in TESTERS]
    out += ["p_false_fail_x10", "retest_on", "buffer_fill"]
    if visit_features:
        out += [f"visit_{k}_{s}" for k in TESTERS for s in ("parked_first", "conveyor_first")]
    return out


def obs_schema(visit_features: bool = True) -> str:
    return f"{OBS_SCHEMA}{'' if visit_features else '-raw'}-{obs_size(visit_features)}d"


def decode(action: int) -> tuple[int, int]:
    """(tester, load preference: 0 a parked module first, 1 the conveyor first)."""
    a = int(action)
    return a // 2, a % 2


# --- the model's state ----------------------------------------------------------------------------
def state_of(c: Cell) -> SchedState:
    """The cell model's state as the controller knows it (reads only what a rule may read and the
    shift's family table). A `disturb.DisturbedCell` adds its blocked tester."""
    sh, t = c.sh, c.t
    blocked = getattr(c, "blocked", -1)
    testers = []
    for k in range(3):
        if k == blocked:
            testers.append(TesterView("empty", False, True, False, False))
            continue
        m = c.mod[k]
        needs = c.needs(k)
        if m < 0:
            testers.append(TesterView("empty", bool(c.opened[k]), False, needs, c.has_work(k),
                                      ready=c.ready_key(k) if needs else 0.0))
            continue
        testers.append(TesterView("running" if c.running(k) else "done", False, False, needs,
                                  c.has_work(k), latch=c.latch[k],
                                  nominal=sh.nominal[sh.fam[m]][k], retest=c.ntest[m] >= 2,
                                  ready=c.ready_key(k) if needs else 0.0))
    sc = c.sc
    return SchedState(
        t=t, loc=c.loc, testers=tuple(testers), n=c.n, left=c.n - c.conv,
        lead_family=c.lead_family(), buffer=tuple(f for _, f in c.buf),
        eligible=tuple(tuple(c.eligible(k)) if k != blocked else () for k in range(3)),
        family_table=tuple(tuple(float(x) for x in row) for row in sh.nominal),
        p_false_fail=float(sc.p_false_fail), retest=bool(sc.retest), buffer_cap=int(c.cap))


# --- what a visit loads, and what it costs -----------------------------------------------------
def source_of(s: SchedState, k: int, pref: int) -> int:
    """What a visit to tester k loads under load preference `pref` (0 is the rules' `imm`):
    a buffer slot, the conveyor (CONV) or nothing (NONE)."""
    el = s.eligible[k]
    conv = s.left > 0
    if pref == 0:
        return el[0] if el else (CONV if conv else NONE)
    return CONV if conv else (el[0] if el else NONE)


def mask_of(s: SchedState) -> np.ndarray:
    ok = np.array([tv.has_work and not tv.blocked for tv in s.testers], dtype=bool)
    return np.repeat(ok, 2)


_MEANS: dict[int, tuple] = {}


def _means(tm: Timing) -> dict:
    if id(tm) not in _MEANS:
        _MEANS[id(tm)] = (tm, {k: (tm.mean_open(k), tm.mean_load(k), tm.mean_close(k))
                               for k in TESTERS})
    return _MEANS[id(tm)][1]


def expected_visit(s: SchedState, tm: Timing, k: int, src: int) -> float:
    """The expected robot time (s) from now until a visit to tester k loading `src` ends, from
    the mean fitted times `tm` (the controller's believed Timing): the drive, any wait for its
    test's expected end, the door, the unload, the camera and a PASS sort (the likely case), the
    fetch, the load phase and the close. svf's number: the model's `rules.visit_time` and the
    physics controller's `TestCellController.visit_time`, on the abstract state (a drive the
    Timing lacks as the model's `cell.drive_s` estimates it, so the physics cell's policy sees
    the numbers the model's did; the physics controller's own svf plans such a drive as the
    longest drive from the PASS tray)."""
    name = TESTERS[k]
    tv = s.testers[k]
    op, ld, cl = _means(tm)[name]
    drive = drive_s(tm, s.loc, name)
    ready = s.t if (tv.needs or tv.latch is None) else tv.latch + tv.nominal
    t = max(s.t + drive, ready) - s.t
    loc = name
    if tv.state != "empty":                      # (a module in it: running, done or other)
        t += (0.0 if KIND[name] == "pneumatic" else op) + tm.unload[name] + tm.vision[name]
        t += tm.sort["pass"]
        loc = "tray"
    elif not tv.door_open:
        t += op
    if src == NONE:
        return t
    if src == CONV:
        t += tm.fetch[loc] + tm.drive["infeed"][name]
    else:
        t += tm.sort["rework"] + tm.fetch[loc] - tm.fetch["vision"] + tm.drive["vision"][name]
    return t + ld + cl


def visit_features(s: SchedState, tm: Timing) -> list[float]:
    """The six expected visit times (in VISIT_SCALE, clipped at VISIT_CLIP; a visit that does
    nothing, or to a blocked tester, reads VISIT_CLIP)."""
    out = []
    for k in range(3):
        tv = s.testers[k]
        for pref in (0, 1):
            if tv.has_work and not tv.blocked:
                v = expected_visit(s, tm, k, source_of(s, k, pref)) / VISIT_SCALE
                out.append(min(v, VISIT_CLIP))
            else:
                out.append(VISIT_CLIP)
    return out


# --- the vector -----------------------------------------------------------------------------------
def observe_state(s: SchedState, tm: Timing | None = None,
                  visit_features_on: bool = True) -> np.ndarray:
    """The policy's observation of `s` (see the module doc); `tm`, the controller's believed
    Timing, is needed with `visit_features_on`."""
    t = s.t
    out: list[float] = []
    for tv in s.testers:
        if tv.blocked:
            out += [0.0] * (PER_TESTER - 1) + [1.0]
            continue
        has_module = tv.state in ("running", "done")
        out += [float(tv.state == "empty"), float(tv.state == "running"),
                float(tv.state == "done"), float(tv.door_open)]
        if has_module:
            elapsed = t - tv.latch
            remaining = 0.0 if tv.state == "done" else max(tv.latch + tv.nominal - t, -T_SCALE)
            out += [min(elapsed / T_SCALE, 3.0), remaining / T_SCALE, tv.nominal / T_SCALE,
                    float(tv.retest)]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
        waited = (t - tv.ready) if tv.needs else 0.0
        out += [min(max(waited, 0.0) / T_SCALE, 3.0), float(tv.has_work), 0.0]
    out += [float(s.loc == p) for p in PLACES]
    out += [s.left / max(s.n, 1), min(s.left / MODULES_SCALE, 3.0), float(s.left > 0)]
    out += [float(s.lead_family == f) for f in range(MAX_FAMILIES)]
    for i in range(MAX_BUFFER):
        if i < len(s.buffer):
            out += [1.0] + [float(s.buffer[i] == k) for k in range(3)]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
    out += [min(t / 3600.0, 4.0)]
    table = np.zeros((MAX_FAMILIES, 3))
    nom = np.asarray(s.family_table, dtype=float)[:MAX_FAMILIES]
    table[: nom.shape[0]] = nom / T_SCALE
    out += table.ravel().tolist()
    on = s.retest
    out += [s.p_false_fail * 10.0, float(on), (len(s.buffer) / max(s.buffer_cap, 1)) if on else 0.0]
    if visit_features_on:
        if tm is None:
            raise ValueError("the expected visit times need the controller's Timing")
        out += visit_features(s, tm)
    return np.asarray(out, dtype=np.float32)
