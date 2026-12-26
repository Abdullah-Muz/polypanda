"""The next version's reader, from the command line (polypanda.evaluation.nv_gates holds the rules).

  python scripts/nv_gates.py status                    # what follows, the hours, what is owed
  python scripts/nv_gates.py check gate_unload_r1      # are its files complete? records nothing
  python scripts/nv_gates.py read gate_unload_r1       # PASS, FAIL or INCOMPLETE, into the ledger
  python scripts/nv_gates.py decide <about> yes|no --words "<the user's own words>"
  python scripts/nv_gates.py note --words "..."        # a line for the ledger, no effect
  python scripts/nv_gates.py text <file>               # does the text say what the reader applies?
  python scripts/nv_gates.py spread <run folder>       # the x/y inputs' spread at each checkpoint

**read** takes a reading only when section 4 has come to it, its jobs have ended and it has no
PASS or FAIL yet, with this reader's own code committed. **decide** records the user's decision
where the text says "you decide" (`status` names it), an approved code fix (`code_fix <reading>`:
every arm of it then runs again in a new folder), or `stop`. Only the user decides; to stop running
jobs as well, use scripts/nv_launch.py stop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import nv_gates as ng  # noqa: E402


def show(n: ng.Next) -> str:
    out = [f"{n.hours:.2f} h used of {ng.RULES['max_h']:g}"]
    if n.do == "done":
        r = n.result
        out += [f"RESULT: {r['headline']}", *([f"  time: {r['speed']}"] if "speed" in r else []),
                *(f"  also: {x}" for x in r.get("also", ())), f"  why: {n.why}",
                f"  rounds: {r['rounds']}; passed: {', '.join(r['passed']) or 'nothing'}"]
    elif n.do == "user":
        out.append(f"YOU DECIDE: {n.why}\n  record it with: decide \"{n.about}\" yes|no --words "
                   "\"...\"")
    else:
        what = [f"start {s}" for s in n.steps] + [f"read {r}" for r in n.readings]
        out.append(f"NEXT: {' or '.join(what) or 'wait'} ({n.why})")
    return "\n".join(out + [f"OWED: {s} (section 10)" for s in n.owed])


def readable(name: str, facts: ng.Facts, n: ng.Next) -> list[str]:
    """Why the reading may not be read now (empty: it may)."""
    rd, a = ng.reading(name), facts.readings(name)
    if a and a[-1]["verdict"] != ng.INCOMPLETE:
        return [f"it was read: {a[-1]['verdict']}. Nothing is read or rerun because of its result"]
    jobs = [facts.last(facts.job(name, arm)) for arm in rd.arms]
    if not any(jobs):
        return ["it was never started"]
    if any(j is not None and j["end"] is None for j in jobs):
        return ["one of its jobs is still running (or the launcher has not yet noted its end)"]
    owed = rd.kind == "rule_off" and f"unload_r{rd.round}_ruleoff" in n.owed
    if name not in n.readings and not owed and any(j is None for j in jobs):
        return ["not all its arms were started"]
    if name not in n.readings and not owed:
        return [f"section 4 is not there: {n.do}, {n.why}"]
    return []


def decidable(about: str, answer: str, facts: ng.Facts, n: ng.Next) -> list[str]:
    """Why this is not the user's to decide now (empty: it is)."""
    if about == "stop":
        return [] if answer == "yes" else ["stop: yes, or say nothing"]
    if about.startswith("code_fix "):
        name = about.removeprefix("code_fix ")
        try:
            ng.reading(name)
        except ValueError as e:
            return [str(e)]
        a = facts.readings(name)
        if a and a[-1]["verdict"] != ng.INCOMPLETE:
            return [f"{name} was read: {a[-1]['verdict']}. Nothing is rerun because of its result"]
        if not facts.commits(name):
            return [f"{name} was not started: there is no test to fix"]
        if any((j := facts.last(facts.job(name, arm))) and j["end"] is None
               for arm in ng.reading(name).arms):
            return [f"{name} is still running"]
    elif n.do != "user" or n.about != about:
        return [f"nobody asked: {n.do}, {n.why}"]
    if answer != "yes" and about != "unload_round2":
        return [f"{about}: yes goes on; if not, the decision is stop"]
    return []


def spreads(run_dir: Path) -> list[tuple[str, dict[str, float]]]:
    """Section 10: [(checkpoint, {input: its running spread, mm})] for the x and y of the position
    inputs, from the normalization saved beside each checkpoint."""
    import pickle
    import re

    import numpy as np
    import yaml

    from polypanda.environments.tasks import task_spec
    cls = task_spec(yaml.safe_load((run_dir / "config.yaml").read_text())["task"]).env_cls
    slices = sys.modules[cls.__module__].OBS_SLICES
    names = [k for k in ("tcp", "target", "module") if k in slices]
    files = sorted((run_dir / "checkpoints").glob("model_vecnormalize_*_steps.pkl"),
                   key=lambda p: int(re.search(r"(\d+)_steps", p.name)[1]))
    out = []
    for p in [*files, run_dir / "final_vecnormalize.pkl"]:
        if p.exists():
            with open(p, "rb") as f:
                sd = 1000.0 * np.sqrt(pickle.load(f).obs_rms.var)
            out.append((p.stem, {f"{k}_{ax}": round(float(sd[slices[k].start + j]), 1)
                                 for k in names for j, ax in enumerate("xy")}))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    for k in ("check", "read"):
        sub.add_parser(k).add_argument("reading")
    d = sub.add_parser("decide")
    d.add_argument("about")
    d.add_argument("answer", choices=("yes", "no"))
    for p in (d, sub.add_parser("note")):
        p.add_argument("--words", required=True)
    sub.add_parser("text").add_argument("file", type=Path)
    sub.add_parser("spread").add_argument("run", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "text":
        bad = ng.text_problems(a.file.read_text(encoding="utf-8"))
        print("\n".join(bad) or "the text and the reader agree")
        return 2 if bad else 0
    if a.cmd == "spread":
        for name, sd in spreads(a.run):
            print(name, json.dumps(sd))
        return 0
    ledger = ng.Ledger(ROOT / ng.RESULTS / "ledger.jsonl", ng.tip_path())
    try:
        facts = ng.Facts(ledger.events())
        n = ng.State(facts).next()
        if a.cmd == "status":
            print(show(n))
            return 0
        if a.cmd == "note":
            ledger.append("note", words=a.words)
            return 0
        if a.cmd == "decide":
            bad = decidable(a.about, a.answer, facts, n)
            if not bad:
                ledger.append("decision", about=a.about, answer=a.answer, words=a.words)
                print(show(ng.State(ng.Facts(ledger.events())).next()))
        else:
            bad, code = readable(a.reading, facts, n), ng.code_state(ROOT)
            if code["changed_code"] != []:
                bad.append(f"the reader's code is not committed: {code['changed_code']}")
            if not bad:
                r = ng.read(a.reading, facts)
                if a.cmd == "check":
                    print("\n".join(r["why"]) if r["verdict"] == ng.INCOMPLETE else
                          "complete: `read` gives and records its verdict")
                    return 0
                ledger.append("reading", **r, reader_git=code["commit"])
                print(f"{a.reading}: {r['verdict']}", *(f"  {w}" for w in r["why"]), sep="\n")
                print(json.dumps({k: r[k] for k in ("failures", "not_held", "stalled", "win",
                                                    "against_script", "reported", "crashes")
                                  if k in r}, indent=1))
                print(show(ng.State(ng.Facts(ledger.events())).next()))
    except (ng.LedgerError, ValueError) as e:
        bad = [str(e)]
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
