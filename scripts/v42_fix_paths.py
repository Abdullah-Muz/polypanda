"""v4.2 release: how often each controller fix of docs/v4_2_cell.md section 21 fired, per cell
and pooled, from a cell results directory (read only; stdlib only).

The cell report (scripts/v42_cell_report.py) folds these paths into existing counts, correctly:
"knocked out of the nest" is one operator reason for three paths, a no_key_turn module held goes
to REWORK as any `not_seated`, and so on. This separates them for the write-up's disclosure of
section 21. Each path is recognised from the records alone, as the controller at 1bb960c
(`v42-cell`, src/polypanda/control/test_cell.py) writes them:

- F1 (654d073), `open_tester` releases the latch of a tester latched with no test running,
  before every door attempt. The release is not recorded; it is certain at an opening of a lid
  or drawer tester at FAULT (the timeline's state: a test aborted under its latch, and only DONE
  unlatches) and at `take_back`'s opening after a `not_running` failure (the close had latched
  it). Second open attempts after a failed first are counted apart (possible, not certain).
- F2 (654d073), `take_back` measures the tester before it re-opens it: every take_back (a module
  with a `not_running` or `door_close` failure) at a drawer tester; opened unless the module has
  its own `door_open` failure.
- F5 (654d073), the pick's second try starts facing the infeed: every pick with `try` 1; held.
- F6 (654d073), the not-seated path's final unload gets a second try: the `unload` failure (the
  regrip's) of a module none of whose insertions seated (take_out and take_back follow a seated
  insertion); held if an unload from that failure on held, then REWORK or fallen at its tray.
- 63eaaf9, a module knocked out of the FAIL bin is cleared ("knocked out of the fail_bin"): found
  at a later FAIL place's check (its time is that place's end + `sort`'s 0.2 s settle), or by
  the end-of-shift check with the bin at rest (at the shift's end).
- c11875b, the FAIL bin settles after `t_end` before that check: the knock-outs found later
  than the shift's end (beyond the rounding of `kpis.shift_s`).
- f85f4ef, no unload for a module knocked off a drawer's tray ("knocked out of the nest"): at
  FAULT (`test_result` "fault"), or in take_back (a `not_running` or `door_close` failure); the
  rest is the older guard (take_out with no result: a DONE tester that had dropped it). By tester.
- 906e2ac, `no_key_turn`: an `insert` failure with `no_key_turn`; let go if an operator cleared
  the module "could not be turned to the slot", else held (then REWORK, `not_seated`).

What the records cannot tell apart is printed with the counts (NOT_TOLD_APART), never guessed.

Reads RESULTS_DIR's *.json, the files the cell report and the dev reader read
(scripts/run_v42_cell.py results; other JSON, such as a report, is skipped): the final shifts
(results/v4/v42_cell/final: one file per cell, shifts 2001-2006) or the development stage
(results/v4/v42_cell/dev: per cell its lw fitting file, seeds 4-6, and its svf check, seed 7).
Refused (exit 2, nothing written), as the dev reader refuses a stage: a file that does not
parse, results at more than one commit, a dirty tree, final and development files mixed, a cell
of the outcome missing a file (an incomplete stage), a cell's file twice, a cell not of the
outcome, or shifts other than the stage's. Development files are labelled DEVELOPMENT DATA in
the header line, and files with a synthetic or stand-in marker NOT A RESULT.

  python scripts/v42_fix_paths.py RESULTS_DIR --outcome S|L [--json PATH] [--md PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

FINAL_SEEDS = [2001, 2002, 2003, 2004, 2005, 2006]     # evaluation/v42_cell.FINAL_SEEDS
DEV_SEEDS = {"lw": [4, 5, 6], "svf": [7]}              # scripts/dev_cell_v42.sh
N_MODULES = 30
CELL_KINDS = {"S": ("v42", "v41style", "loo_pick", "loo_place"),            # (as
              "L": ("v42", "v41style", "loo_pick", "loo_unload", "loo_place")}  # fill_v42_writeup)
DT = 0.05             # the cell's control step (ScriptedCell.dt: 25 physics steps of 2 ms)
SORT_SETTLE = 0.2     # `sort`: settle_steps (4 control steps) from a FAIL place to its check
TOL = 0.02            # records' times are rounded to 0.01 s
SHIFT_ROUND = 0.05    # kpis.shift_s is rounded to 0.1 s
MARKERS = ("SYNTHETIC", "STAND_IN", "STANDIN")
SECTION = "docs/v4_2_cell.md section 21"

ROWS = [  # (fix, key, path)
    ("F1 654d073", "f1_fault_openings",
     "openings of a lid or drawer tester at FAULT (latch released)"),
    ("F1 654d073", "f1_fault_opened", "... of which opened"),
    ("F1 654d073", "f1_takeback_openings",
     "take_back openings after `not_running` (latch released)"),
    ("F1 654d073", "f1_takeback_opened", "... of which opened"),
    ("F1 654d073", "f1_second_attempts_other",
     "other second open attempts after a failed first (released only if re-latched: "
     "not recorded)"),
    ("F1 654d073", "f1_second_attempts_other_opened", "... of which opened"),
    ("F2 654d073", "f2_takebacks_drawer",
     "take_backs at a drawer tester (measured before re-opening)"),
    ("F2 654d073", "f2_takebacks_drawer_opened", "... of which opened"),
    ("F5 654d073", "f5_second_picks", "pick second tries (from facing the infeed)"),
    ("F5 654d073", "f5_second_picks_held", "... of which held"),
    ("F6 654d073", "f6_second_unloads", "not-seated path: second final unloads"),
    ("F6 654d073", "f6_second_unloads_held", "... of which held"),
    ("F6 654d073", "f6_held_rework", "... held, then REWORK (`not_seated`)"),
    ("F6 654d073", "f6_held_fallen", "... held, then fallen at the REWORK tray (operator)"),
    ("F6 654d073", "f6_held_other", "... held, then other"),
    ("63eaaf9", "bin_ko_at_fail_place",
     "knocked out of the FAIL bin: found at a later FAIL place's check"),
    ("63eaaf9", "bin_ko_end_at_rest",
     "knocked out of the FAIL bin: end-of-shift check, bin at rest (no settle step)"),
    ("c11875b", "bin_ko_after_settle",
     "knocked out of the FAIL bin: found after the shift's end (after the settle)"),
    ("63eaaf9 / c11875b", "bin_ko_ambiguous",
     "knocked out of the FAIL bin: at the shift's end, settle or not cannot be told"),
    ("63eaaf9", "bin_ko_unmatched",
     "knocked out of the FAIL bin: during the shift at no FAIL place's check (not expected)"),
    ("f85f4ef", "nest_ko_fault", "knocked out of the nest: take_out at FAULT"),
    ("f85f4ef", "nest_ko_takeback", "knocked out of the nest: take_back"),
    ("older", "nest_ko_no_result",
     "knocked out of the nest: take_out with no result (the older guard, DONE)"),
    ("906e2ac", "nokey", "`no_key_turn` insertions"),
    ("906e2ac", "nokey_held_rework", "... held, then REWORK (`not_seated`)"),
    ("906e2ac", "nokey_held_fallen", "... held, then fallen at the REWORK tray (operator)"),
    ("906e2ac", "nokey_held_other", "... held, then other"),
    ("906e2ac", "nokey_let_go", "... let go: operator (\"could not be turned to the slot\")"),
]
KEYS = [k for _, k, _ in ROWS]
NEST_PATHS = {"nest_ko_fault": "take_out at FAULT", "nest_ko_takeback": "take_back",
              "nest_ko_no_result": "take_out, no result (older)"}

NOT_TOLD_APART = [
    "F1: the latch's release leaves no record, and the door log does not say whether a tester "
    "was latched. It is certain only at an opening at FAULT and at take_back's opening after "
    "`not_running`. A second open attempt after a failed first had its latch released only if "
    "the failed attempt left the door latched again (the re-latch): not recorded, so those are "
    "counted apart, as possible. An empty tester shut and latched cannot be recognised at all.",
    "F2: the measure and the belief are not recorded: every take_back at a drawer is counted, "
    "whether or not its belief of the drawer was off.",
    "F5: every pick second try is counted; how far the base was off the infeed is not recorded.",
    "63eaaf9 / c11875b: kpis.shift_s is rounded to 0.1 s, so a knock-out found by the shift's "
    "last check up to about 0.1 s after the shift's end cannot be put either side of the settle "
    "(counted apart). A knock-out found after the settle may have been out of the bin already "
    "at the shift's end (63eaaf9's check would have found it too): the bin at the shift's end "
    "is not recorded, so every one found after the settle is counted for c11875b.",
    "f85f4ef: a take_out with no test result is one record for a DONE tester that had dropped "
    "its module (the older guard) and any other take_out without a result.",
]


class Refused(Exception):
    """A directory this must not count from (the problems in args[0])."""


def cell_names(outcome: str) -> list[str]:
    return ["fair"] + [f"{k}_seed{i}" for k in CELL_KINDS[outcome] for i in range(3)]


# --------------------------------------------------------------------------- one shift
def _state_at(timeline: list, tester: str, t: float) -> str | None:
    """Tester `tester`'s state (the controller's timeline) at time `t`."""
    state = None
    for row in timeline:
        if row[1] == tester and row[0] <= t + 0.005:
            state = row[2]
    return state


def _openings(sh: dict, kinds: dict) -> list[dict]:
    """The door log's openings of lid and drawer testers: an "open" move, and its second
    attempt when the move before it, of the same tester, was an "open" that failed."""
    out, last, current = [], {}, {}
    for d in sh.get("doors", []):
        name = d["tester"]
        prev = last.get(name)
        last[name] = d
        if d.get("command") != "open" or kinds.get(name) not in ("lid", "drawer"):
            continue
        cur = current.get(name)
        if (prev is not None and prev.get("command") == "open" and not prev.get("ok")
                and cur is not None and len(cur["attempts"]) < 2):
            cur["attempts"].append(d)
            continue
        current[name] = {"tester": name, "t": d["t"], "attempts": [d]}
        out.append(current[name])
    return out


def count_shift(sh: dict) -> tuple[Counter, Counter]:
    """(counts by ROWS key, knocked out of the nest by (path key, tester)) for one shift."""
    c, by_tester = Counter(), Counter()
    mods = {m["index"]: m for m in sh.get("modules", [])}
    events = sh.get("events", [])
    ops: dict = {}
    for e in events:
        if e["stage"] == "operator":
            ops.setdefault(e.get("module"), []).append(e.get("why"))
    kinds = {n: (t or {}).get("kind") for n, t in (sh["config"].get("testers") or {}).items()}
    for d in sh.get("doors", []):
        kinds.setdefault(d["tester"], d.get("kind"))
    timeline = sh.get("timeline", [])

    # F1: the openings where the latch was certainly released, and the other second attempts
    openings = _openings(sh, kinds)
    takeback = set()
    for e in events:
        if e["stage"] == "not_running" and e.get("module") in mods:
            name = mods[e["module"]].get("tester")
            first = next((i for i, o in enumerate(openings)
                          if o["tester"] == name and o["t"] >= e["t"] - 0.005), None)
            if first is not None:
                takeback.add(first)
    for i, o in enumerate(openings):
        opened = bool(o["attempts"][-1].get("ok"))
        if i in takeback:
            key = "f1_takeback"
        elif _state_at(timeline, o["tester"], o["t"]) == "fault":
            key = "f1_fault"
        elif len(o["attempts"]) == 2:
            c["f1_second_attempts_other"] += 1
            c["f1_second_attempts_other_opened"] += opened
            continue
        else:
            continue
        c[f"{key}_openings"] += 1
        c[f"{key}_opened"] += opened

    for idx, m in mods.items():
        fails = m.get("failures") or []
        # F2: take_back (after not_running or door_close) at a drawer
        if ({"not_running", "door_close"} & set(fails)
                and kinds.get(m.get("tester")) == "drawer"):
            c["f2_takebacks_drawer"] += 1
            c["f2_takebacks_drawer_opened"] += "door_open" not in fails
        # F5: the pick's second try
        for p in m.get("picks") or []:
            if p.get("try") == 1:
                c["f5_second_picks"] += 1
                c["f5_second_picks_held"] += bool(p.get("held"))
        # F6: the regrip of the not-seated path's final unload
        ins = m.get("inserts") or []
        regrips = [e for e in events if e["stage"] == "unload" and e.get("module") == idx]
        if ins and not any(i.get("seated") for i in ins) and regrips:
            t0 = regrips[0]["t"]
            held = any(u.get("held") and u.get("t", -1.0) >= t0 - 0.005
                       for u in m.get("unloads") or [])
            c["f6_second_unloads"] += 1
            if held:
                c["f6_second_unloads_held"] += 1
                c["f6_held_rework" if m.get("sorted_to") == "rework_tray"
                  else "f6_held_fallen" if "fallen at the rework_tray" in ops.get(idx, [])
                  else "f6_held_other"] += 1

    # 63eaaf9 / c11875b: modules knocked out of the FAIL bin
    k = sh.get("kpis") or {}
    t_start = timeline[0][0] if timeline else 0.0
    acts = [a["t1"] for a in sh.get("activities", [])]
    lo = max([t_start + k.get("shift_s", 0.0) - SHIFT_ROUND] + acts)     # t_end is in [lo, hi]
    hi = t_start + k.get("shift_s", 0.0) + SHIFT_ROUND
    checks = [(p["t"] + p["s"] + SORT_SETTLE, i) for i, m in mods.items()
              for p in m.get("places") or []
              if p.get("where") == "fail_bin" and "t" in p and "s" in p]
    for e in events:
        if e["stage"] != "operator" or e.get("why") != "knocked out of the fail_bin":
            continue
        t = e["t"]
        if t > hi + 0.005:
            c["bin_ko_after_settle"] += 1
        elif any(abs(t - x) <= TOL and i != e.get("module") for x, i in checks):
            c["bin_ko_at_fail_place"] += 1
        elif lo - 0.005 <= t < lo + DT - 0.005:
            c["bin_ko_end_at_rest"] += 1
        elif t < lo - 0.005:
            c["bin_ko_unmatched"] += 1
        else:
            c["bin_ko_ambiguous"] += 1

    # f85f4ef: knocked out of the nest, by path and tester
    for e in events:
        if e["stage"] != "operator" or e.get("why") != "knocked out of the nest":
            continue
        m = mods.get(e.get("module")) or {}
        if {"not_running", "door_close"} & set(m.get("failures") or []):
            key = "nest_ko_takeback"
        elif m.get("test_result") == "fault":
            key = "nest_ko_fault"
        else:
            key = "nest_ko_no_result"
        c[key] += 1
        by_tester[(key, m.get("tester"))] += 1

    # 906e2ac: no_key_turn, held or let go
    for e in events:
        if e["stage"] != "insert" or not e.get("no_key_turn"):
            continue
        idx = e.get("module")
        m = mods.get(idx) or {}
        c["nokey"] += 1
        if "could not be turned to the slot" in ops.get(idx, []):
            c["nokey_let_go"] += 1
        elif m.get("sorted_to") == "rework_tray":
            c["nokey_held_rework"] += 1
        elif "fallen at the rework_tray" in ops.get(idx, []):
            c["nokey_held_fallen"] += 1
        else:
            c["nokey_held_other"] += 1
    return c, by_tester


# --------------------------------------------------------------------------- the directory
def _markers(results: Path, files: list[tuple[Path, dict]]) -> list[str]:
    """Signs that the files are synthetic or stand-ins, not results."""
    out = []
    for f, d in files:
        out += [f"{f.name}: key {k}" for k in d if any(x in k.upper() for x in MARKERS)]
        if d.get("binding") is not True or (d.get("cell") or {}).get("non_binding"):
            out.append(f"{f.name}: non-binding")
    for p in [results, *list(results.resolve().parents)[:4]]:     # (a stage's marker files)
        try:
            names = [x.name for x in p.iterdir() if x.is_file()]
        except OSError:
            continue
        out += [str(p / n) for n in names if any(x in n.upper() for x in MARKERS)]
    return out


def read_dir(results: Path, outcome: str) -> dict:
    """The directory's cell results, checked as a whole stage; Refused otherwise."""
    problems, files, skipped = [], [], []
    for f in sorted(Path(results).glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError) as exc:
            problems.append(f"{f.name}: does not parse ({type(exc).__name__})")
            continue
        if not (isinstance(d, dict) and isinstance(d.get("shifts"), list)
                and (d.get("cell") or {}).get("name")):
            skipped.append(f.name)
            continue
        files.append((f, d))
    if not files:
        raise Refused(problems + [f"no cell results in {results}"])
    stages = {f.name: "final" if (d.get("args") or {}).get("final_shift") is True
              else "development" for f, d in files}
    if len(set(stages.values())) > 1:
        problems.append(f"final and development files mixed: {stages}")
    stage = "final" if set(stages.values()) == {"final"} else "development"
    commits = {f.name: (d.get("git") or {}).get("commit") for f, d in files}
    if len(set(commits.values())) > 1 or None in commits.values():
        problems.append(f"the files record different commits: {commits}")
    names = cell_names(outcome)
    want = {"final": FINAL_SEEDS} if stage == "final" else DEV_SEEDS
    slots: dict = {}
    for f, d in files:
        name = d["cell"]["name"]
        if (d.get("git") or {}).get("dirty") is not False:
            problems.append(f"{f.name}: not run from a clean tree (git.dirty)")
        if name not in names:
            problems.append(f"{f.name}: {name!r} is not a cell of outcome {outcome}")
        kind = "final" if stage == "final" else (d.get("args") or {}).get("scheduler")
        if kind not in want:
            problems.append(f"{f.name}: scheduler {kind!r}, not one of {sorted(want)}")
            continue
        if (name, kind) in slots:
            problems.append(f"two {kind} results of {name}: {slots[name, kind].name}, {f.name}")
        slots[name, kind] = f
        seeds = sorted(s["config"]["seed"] for s in d["shifts"])
        if seeds != want[kind]:
            problems.append(f"{f.name}: shifts {seeds}, not {want[kind]}")
        if any(s["config"].get("n") != N_MODULES for s in d["shifts"]):
            problems.append(f"{f.name}: shifts not of {N_MODULES} modules")
    missing = [f"{n} ({kind})" for n in names for kind in want if (n, kind) not in slots]
    if missing:
        problems.append(f"incomplete stage, no file for: {', '.join(missing)}")
    if problems:
        raise Refused(problems)
    cells: dict = {}
    for _, d in files:
        cells.setdefault(d["cell"]["name"], []).append(d)
    return {"stage": stage, "commit": next(iter(commits.values())), "outcome": outcome,
            "cells": {n: cells[n] for n in names},
            "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                      for f, _ in files},
            "skipped": skipped, "markers": _markers(Path(results), files)}


def header(data: dict) -> str:
    n, commit = len(data["cells"]), data["commit"]
    if data["stage"] == "final":
        h = (f"Final shifts {FINAL_SEEDS[0]}-{FINAL_SEEDS[-1]}, {n} cells (outcome "
             f"{data['outcome']}), at commit {commit}.")
    else:
        h = (f"DEVELOPMENT DATA, not a result: the development stage (lw fitting shifts, seeds "
             f"4-6, and svf check shifts, seed 7), {n} cells (outcome {data['outcome']}), at "
             f"commit {commit}.")
    if data["markers"]:
        h = f"NOT A RESULT (synthetic or stand-in markers: {len(data['markers'])}). " + h
    return h


def count(data: dict) -> dict:
    rows = {k: {} for k in KEYS}
    tester: dict = {p: {} for p in NEST_PATHS}
    shifts = {}
    for name, results in data["cells"].items():
        c, bt = Counter(), Counter()
        for d in results:
            for sh in d["shifts"]:
                a, b = count_shift(sh)
                c.update(a)
                bt.update(b)
        shifts[name] = sum(len(d["shifts"]) for d in results)
        for k in KEYS:
            rows[k][name] = c[k]
        for (p, t), v in bt.items():
            tester[p].setdefault(name, {})[t] = v
    pooled_tester = {p: dict(sum((Counter(v) for v in per.values()), Counter()))
                     for p, per in tester.items()}
    return {
        "header": header(data), "stage": data["stage"], "outcome": data["outcome"],
        "commit": data["commit"], "section": SECTION, "shifts": shifts,
        "rows": [{"fix": fix, "key": k, "path": label, "pooled": sum(rows[k].values()),
                  "cells": rows[k]} for fix, k, label in ROWS],
        "nest_knock_outs_by_tester": {p: {"pooled": pooled_tester[p], "cells": tester[p]}
                                      for p in NEST_PATHS},
        "not_told_apart": NOT_TOLD_APART, "markers": data["markers"], "files": data["files"],
        "skipped": data["skipped"]}


def markdown(rep: dict) -> str:
    cells = list(rep["shifts"])
    L = [f"# v4.2 cell: how often each fix of {rep['section']} fired", "", rep["header"], "",
         "Counted from every shift's records (per cell over its shifts: "
         + ", ".join(f"{n} {rep['shifts'][n]}" for n in cells) + "; pooled over the cells).", "",
         "| fix | path | pooled | " + " | ".join(cells) + " |",
         "|---|---|---|" + "---|" * len(cells)]
    for r in rep["rows"]:
        L.append(f"| {r['fix']} | {r['path']} | {r['pooled']} | "
                 + " | ".join(str(r["cells"][n]) for n in cells) + " |")
    L += ["", "Knocked out of the nest, by tester:", ""]
    for p, label in NEST_PATHS.items():
        e = rep["nest_knock_outs_by_tester"][p]
        per = "; ".join(f"{n} {v}" for n, v in e["cells"].items())
        L.append(f"- {label}: {e['pooled'] or 0}" + (f" ({per})" if per else ""))
    L += ["", "## What the records cannot tell apart", ""]
    L += [f"- {x}" for x in rep["not_told_apart"]]
    if rep["markers"]:
        L += ["", "## Not a result: synthetic or stand-in markers", ""]
        L += [f"- {x}" for x in rep["markers"]]
    L += ["", "## Files (sha256, first 16)", ""]
    L += [f"- {n} {h}" for n, h in rep["files"].items()]
    if rep["skipped"]:
        L.append(f"- skipped, not cell results: {', '.join(rep['skipped'])}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", type=Path)
    ap.add_argument("--outcome", choices=sorted(CELL_KINDS), required=True,
                    help="S: 13 cells (the unload scripted), L: 16")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    try:
        data = read_dir(a.results, a.outcome)
    except Refused as exc:
        print(f"REFUSED: {a.results} (nothing written)")
        for p in exc.args[0]:
            print(f"- {p}")
        return 2
    rep = count(data)
    md = markdown(rep)
    print(md)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, default=str))
    if a.md:
        a.md.write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
