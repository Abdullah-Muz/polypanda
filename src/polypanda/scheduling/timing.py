"""The robot's and the testers' times for the cell model, fitted from the v4.1 physics shifts.

Every result JSON of `scripts/run_test_cell.py` keeps each shift's robot `activities` (what,
tester, module, start and end), the testers' `timeline` (state changes) and the module records.
From them, per cell (scripted or learned robot skills):

- **pools** (every observed value, drawn from with replacement) for what varies: opening a door,
  closing it (with the moment in the close at which the latch catches and the test starts), and
  the **load phase** (the insertion, with its retries and unjams, up to the close; or, when the
  module would not seat, up to the end of its trip to the REWORK tray);
- **medians** for what the cell's scripts do the same way every time: the unload per tester, the
  trip to the vision camera from each tester, the sort into the PASS tray or the FAIL bin, the
  place into the REWORK tray, the fetch from the conveyor from each place the robot can be, and
  the drives between stations.

Durations are measured start to start (an activity's time includes the short gap before the
next), so a modelled visit adds up to the logged one. Places the physics never drove between are
estimated from the nearest logged ones (`_fill`), and listed in `Timing.estimated`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TESTERS = ("TA", "TB", "TC")
KIND = {"TA": "lid", "TB": "drawer", "TC": "pneumatic"}
# where the robot can be: a tester's stop (facing it), the vision camera (also the REWORK tray and
# the v4.3 buffer spot: the same rail stop and swing), the PASS tray, the FAIL bin, the infeed
PLACES = ("home", "TA", "TB", "TC", "vision", "tray", "bin", "infeed")
# rail stops (m) of the places a drive to a tester starts from (TestCellConfig's defaults: the
# testers at simulation.test_cell.STOPS, the infeed at 0, the vision station at -0.45 and the PASS
# tray at -0.9, both at 150 deg, so that both swing the same 120 deg to every tester)
STOP = {"TA": -0.9, "TB": -0.45, "TC": 0.0, "infeed": 0.0, "vision": -0.45, "tray": -0.9}
AUTO_OPEN_S = 0.15        # a pneumatic tester opens itself this long after its test ends (logged)


@dataclass
class Timing:
    """Fitted times (s) of one cell. Pools are lists of observed values; the rest are medians."""
    name: str
    open: dict[str, list[float]]                 # tester -> opening a shut door
    close: dict[str, list[list[float]]]          # tester -> [duration, latch offset]
    load: dict[str, list[list[float]]]           # tester -> [duration, seated (1/0)]
    unload: dict[str, float]
    vision: dict[str, float]                     # from the tester just unloaded
    sort: dict[str, float]                       # "pass" (tray), "fail" (bin), "rework"
    fetch: dict[str, float]                      # from place -> picked off the conveyor
    drive: dict[str, dict[str, float]]           # from place -> tester -> drive
    p_bad: float                                 # share of tests that fail (a bad module)
    p_vision_reject: float                       # share of passed modules the camera rejects
    observed: dict = field(default_factory=dict)  # the physics shifts' own numbers
    estimated: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=1))

    @classmethod
    def read(cls, path: str | Path) -> Timing:
        return cls(**json.loads(Path(path).read_text()))

    # --- what the model's rules and bounds use ----------------------------------------------
    def mean_open(self, k: str) -> float:
        return float(np.mean(self.open[k]))

    def mean_close(self, k: str) -> float:
        return float(np.mean([c[0] for c in self.close[k]]))

    def mean_load(self, k: str) -> float:
        return float(np.mean([s[0] for s in self.load[k]]))


def _place_after(a: dict, mods: dict) -> str | None:
    """Where the robot is at the end of activity `a` (None: unchanged)."""
    w = a["what"]
    if w in ("drive", "open", "unload", "insert", "close", "wait", "unjam"):
        return a["tester"]
    if w == "vision":
        return "vision"
    if w == "rework":
        return "vision"
    if w == "fetch":
        return "infeed"
    if w == "sort":
        to = mods[a["module"]]["sorted_to"] if a["module"] is not None else None
        return {"pass_tray": "tray", "fail_bin": "bin"}.get(to, "bin")
    return None


def _latch(timeline: list, tester: str, t0: float, t1: float) -> float | None:
    for t, name, state, _ in timeline:
        if name == tester and state == "running" and t0 - 0.01 <= t <= t1 + 0.3:
            return t - t0
    return None


def collect(paths: list[str | Path]) -> dict:
    """Every observed sample of the shifts in the result files `paths` (see the module doc)."""
    s: dict = {k: defaultdict(list) for k in ("open", "close", "load", "unload", "vision", "sort",
                                               "fetch", "drive")}
    tests = vision_n = vision_bin = 0
    fails = 0
    shifts = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        for sh in d["shifts"]:
            k = sh["kpis"]
            shifts.append({"file": Path(p).name, "seed": sh["config"]["seed"],
                           "modules_per_hour": k["modules_per_hour"],
                           "utilization_mean": k["utilization_mean"], "shift_s": k["shift_s"],
                           "judged": k["sorted"], "not_tested": k["not_tested"],
                           "testers_blocked": k["doors"]["testers_blocked"],
                           "cycle_s": sh["config"]["cycle_s"]})
            mods = {m["index"]: m for m in sh["modules"]}
            for m in sh["modules"]:
                if m["test_result"] in ("pass", "fail"):
                    tests += 1
                    fails += m["test_result"] == "fail"
                if m["test_result"] == "pass" and m["sorted_to"] in ("pass_tray", "fail_bin"):
                    vision_n += 1
                    vision_bin += m["sorted_to"] == "fail_bin"
            _shift(sh, mods, s)
    s["p_bad"] = fails / max(tests, 1)
    s["p_vision_reject"] = vision_bin / max(vision_n, 1)
    s["shifts"] = shifts
    return s


def _shift(sh: dict, mods: dict, s: dict) -> None:
    acts, tl = sh["activities"], sh["timeline"]
    place, i, n = "home", 0, len(acts)

    def start(j: int) -> float:
        return acts[j]["t0"] if j < n else acts[n - 1]["t1"]

    while i < n:
        a = acts[i]
        w, T = a["what"], a["tester"]
        if w == "open":                          # repeated attempts: one opening
            j = i
            while j + 1 < n and acts[j + 1]["what"] == "open" and acts[j + 1]["tester"] == T:
                j += 1
            s["open"][T].append(start(j + 1) - a["t0"])
            place, i = T, j + 1
            continue
        if w == "insert":                        # the load phase: to the close, or to rework
            j = i
            while j + 1 < n and acts[j + 1]["what"] in ("insert", "unjam"):
                j += 1
            nxt = acts[j + 1] if j + 1 < n else None
            if nxt is not None and nxt["what"] == "close" and nxt["tester"] == T:
                s["load"][T].append([start(j + 1) - a["t0"], 1.0])
                place, i = T, j + 1
            elif nxt is not None and nxt["what"] == "rework":
                s["load"][T].append([start(j + 2) - a["t0"], 0.0])
                place, i = "vision", j + 2
            else:                                # an operator cleared it: not modelled
                place, i = T, j + 1
            continue
        dur = start(i + 1) - a["t0"]
        if w == "close":
            off = _latch(tl, T, a["t0"], a["t1"])
            if off is not None:
                s["close"][T].append([dur, off])
        elif w == "drive":
            s["drive"][(place, T)].append(dur)
        elif w == "unload":
            s["unload"][T].append(dur)
        elif w == "vision" and place in TESTERS:
            s["vision"][place].append(dur)
        elif w == "sort" and place == "vision" and a["module"] is not None:
            to = mods[a["module"]]["sorted_to"]
            if to in ("pass_tray", "fail_bin"):
                s["sort"]["pass" if to == "pass_tray" else "fail"].append(dur)
        elif w == "rework" and place == "vision":
            s["sort"]["rework"].append(dur)
        elif w == "fetch":
            nxt = acts[i + 1] if i + 1 < n else None
            if nxt is not None and nxt["what"] == "drive":      # not a no-read (sorted at once)
                s["fetch"][place].append(dur)
        after = _place_after(a, mods)
        if after is not None:
            place = after
        i += 1


def _median(xs) -> float:
    return round(float(np.median(xs)), 3)


def _fill(drive: dict, fetch: dict, sort: dict, estimated: list) -> None:
    """Places the physics never drove between, from the nearest logged ones:
    - the fetch from the vision station (after a place into the REWORK tray or the buffer):
      the fetch from the PASS tray, less the rail time of the 0.45 m it does not drive
      (from the tester stops: the TA-TB difference of the fetch);
    - drives from the vision station (REWORK tray, buffer) to a tester missing from the logs,
      and from the FAIL bin (the robot always fetched next): as from the PASS tray (to TB, at
      the vision station's own stop: as from the PASS tray to TA, at the tray's stop); from
      home (only TA is logged: v4.1 starts there): as to TA;
    - a drive from the PASS tray to a tester, if never logged (the robot drives from the tray
      only in the end-of-shift drain, to the testers still loaded after the first, which it
      reaches from the tester it last loaded; a cell whose drains always start at a tester never
      drives tray->it): as the logged drives from the tray or the vision station (the same 120 deg
      swing, then the rail) over the nearest rail distance, plus the rail time of the difference
      (the infeed's drives to the testers: 0.45 m and 0.9 m more than to TC); at the same
      distance (tray->TA as vision->TB; tray->TB as vision->TA, vision->TC) it is that drive, the
      converse of the vision->TB estimate. A drive with none of them is refused (ValueError);
    - the place into the REWORK tray, if never logged: 12.2 s (v4.1's scripted cell)."""
    rail = fetch["TA"] - fetch["TB"]                      # 0.45 m less of rail
    if "vision" not in fetch:
        fetch["vision"] = round(fetch["tray"] - rail, 3)
        estimated.append("fetch from vision = fetch from tray - 0.45 m of rail")

    def logged(src: str, k: str) -> float:
        if k not in drive.get(src, {}):
            raise ValueError(f"no drive {src}->{k} logged, nor one to estimate it from")
        return drive[src][k]

    _fill_tray(drive, estimated)
    for k in TESTERS:
        for src, ref in (("vision", "tray"), ("bin", "tray"), ("home", None)):
            drive.setdefault(src, {})
            if k in drive[src]:
                continue
            if src == "home":
                drive[src][k] = logged("home", "TA")
            elif src == "vision" and k == "TB":
                # the same rail stop, swung round as from the PASS tray to TA (its stop)
                drive[src][k] = logged("tray", "TA")
            else:
                drive[src][k] = logged(ref, k)
            estimated.append(f"drive {src}->{k}")
    for k in TESTERS:
        drive.setdefault(k, {})
        drive[k].setdefault(k, 0.5)
    if "rework" not in sort:
        sort["rework"] = 12.2
        estimated.append("place into the REWORK tray")


def _fill_tray(drive: dict, estimated: list) -> None:
    """The drives from the PASS tray to testers never logged (see `_fill`), from the logged ones
    only (none estimated here is used for another)."""
    def gap(src: str, k: str) -> float:
        return round(abs(STOP[src] - STOP[k]), 2)

    def rail(d: float) -> float:                 # the rail time of d m (the infeed's drives)
        if d == 0:
            return 0.0
        k = next(k for k in TESTERS if gap("infeed", k) == d)
        if k not in drive.get("infeed", {}) or "TC" not in drive.get("infeed", {}):
            raise ValueError(f"no drive infeed->{k} or infeed->TC logged, for the rail time "
                             f"of {d} m")
        return drive["infeed"][k] - drive["infeed"]["TC"]

    swung = [(s, j) for s in ("tray", "vision") for j in TESTERS if j in drive.get(s, {})]
    for k in TESTERS:
        if k in drive.get("tray", {}) or not swung:
            continue
        d = gap("tray", k)
        near = min(abs(gap(s, j) - d) for s, j in swung)
        use = [(s, j) for s, j in swung if abs(gap(s, j) - d) == near]
        vals = [drive[s][j] + rail(d) - rail(gap(s, j)) for s, j in use]
        drive.setdefault("tray", {})[k] = round(float(np.mean(vals)), 3)
        parts = [f"drive {s}->{j}" + ("" if gap(s, j) == d else
                                      f" {'+' if d > gap(s, j) else '-'} {near} m of rail")
                 for s, j in use]
        estimated.append(f"drive tray->{k} = " + ("" if len(parts) == 1 else "mean of ")
                         + ", ".join(parts))


def fit(paths: list[str | Path], name: str, other: dict | None = None) -> Timing:
    """The Timing of the cell whose shifts are in `paths`. `other`: samples (`collect`) of
    another cell running the same scripts, to fill a fixed-script median this cell never
    logged."""
    s = collect(paths)
    est: list[str] = []

    def med(group: str, key) -> float | None:
        xs = s[group].get(key) or (other[group].get(key) if other else None)
        return _median(xs) if xs else None

    drive: dict[str, dict[str, float]] = {}
    keys = set(s["drive"]) | (set(other["drive"]) if other else set())
    for (src, k) in keys:
        v = med("drive", (src, k))
        if v is not None:
            drive.setdefault(src, {})[k] = v
    fetch = {p: med("fetch", p) for p in PLACES if med("fetch", p) is not None}
    sort = {v: med("sort", v) for v in ("pass", "fail", "rework") if med("sort", v) is not None}
    _fill(drive, fetch, sort, est)
    open_ = {k: [round(x, 3) for x in s["open"][k]] for k in TESTERS}
    close = {k: [[round(a, 3), round(b, 3)] for a, b in s["close"][k]] for k in TESTERS}
    load = {k: [[round(a, 3), b] for a, b in s["load"][k]] for k in TESTERS}
    sh = s["shifts"]
    observed = {
        "shifts": sh,
        "modules_per_hour": round(3600 * sum(x["judged"] for x in sh)
                                  / sum(x["shift_s"] for x in sh), 2),
        "utilization_mean": round(float(np.mean([x["utilization_mean"] for x in sh])), 4),
        "insert_not_seated": int(sum(1 - b for k in TESTERS for _, b in load[k])),
        "loads": int(sum(len(load[k]) for k in TESTERS)),
    }
    return Timing(name=name, open=open_, close=close, load=load,
                  unload={k: med("unload", k) for k in TESTERS},
                  vision={k: med("vision", k) for k in TESTERS}, sort=sort, fetch=fetch,
                  drive=drive, p_bad=round(s["p_bad"], 4),
                  p_vision_reject=round(s["p_vision_reject"], 4), observed=observed,
                  estimated=est)
