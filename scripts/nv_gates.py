"""The next version's reader, from the command line (polypanda.evaluation.nv_gates holds the rules).

  python scripts/nv_gates.py status                    # what follows, the hours, what is owed
  python scripts/nv_gates.py check gate_unload_r1      # are its files complete? records nothing
  python scripts/nv_gates.py read gate_unload_r1       # PASS, FAIL or INCOMPLETE, into the ledger
  python scripts/nv_gates.py decide <about> yes|no --words "<the user's own words>"
  python scripts/nv_gates.py note --words "..."        # a line for the ledger, no effect
  python scripts/nv_gates.py text <file>               # does the text say what the reader applies?
  python scripts/nv_gates.py report                    # section 10's list: present or MISSING
  python scripts/nv_gates.py spread <run folder>       # the x/y inputs' spread at each checkpoint

**read** takes a reading only when section 4 has come to it, its jobs have ended and it has no
PASS or FAIL yet, with this reader's own code committed and the approved text at HEAD saying the
same numbers. **decide** records the user's decision where the text says "you decide" (`status`
names it) or `stop`. `code_fix <reading>` is for a test that crashed and could not finish, or
that finished and read INCOMPLETE twice: what it left goes into the ledger, and every arm of it runs
again in a new folder. `unload_round2 yes`
takes the named change's two configs, committed, with their hashes. Only the user decides; to stop
running jobs as well, use scripts/nv_launch.py stop."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import nv_gates as ng  # noqa: E402
from polypanda.evaluation import nv_sets  # noqa: E402


def show(n: ng.Next, items: list[tuple[bool, str]] = ()) -> str:
    out = [f"{n.hours:.2f} h used of {ng.RULES['max_h']:g} (and {n.hours_apart:.2f} h of the "
           "rule-off reading, not counted)"]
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
    out += [f"OWED: {s} (section 10)" for s in n.owed]
    if n.do == "done":
        out += ["ALWAYS REPORTED (section 10):", *listed(items)]
    return "\n".join(out)


def listed(items: list[tuple[bool, str]]) -> list[str]:
    return [f"  [{'present' if ok else 'MISSING'}] {what}" for ok, what in items]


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


def decidable(about: str, answer: str, facts: ng.Facts, n: ng.Next, results: Path) -> list[str]:
    """Why this is not the user's to decide now (empty: it is)."""
    if about == "stop":
        return ["stop: yes, or say nothing"]
    if about.startswith("code_fix "):
        name = about.removeprefix("code_fix ")
        try:
            ng.reading(name)
        except ValueError as e:
            return [str(e)]
        a = facts.readings(name)
        if a and a[-1]["verdict"] != ng.INCOMPLETE:
            return [f"{name} was read: {a[-1]['verdict']}. Nothing is rerun because of its result"]
        jobs = {arm: facts.last(facts.job(name, arm)) for arm in ng.reading(name).arms}
        if any(j is not None and j["end"] is None for j in jobs.values()):
            return [f"{name} is still running"]
        k = facts.attempt(name)
        bad = [x for arm, j in jobs.items()
               for x in ng.kept_problems(name, arm, j and j["end"], k, results)]
        if bad:
            return bad
        left = ng.attempt_record(name, facts, results)
        if any(j is not None and j["end"]["outcome"] == "crashed" and not left[arm]["all"]
               for arm, j in jobs.items()):
            return []
        # (section 8's other way: all finished, INCOMPLETE twice in this attempt, and still so)
        if not all(j is not None and j["end"]["outcome"] == "done" for j in jobs.values()) \
                or len(a) < 2:
            return [f"{name}: a fix is only for a test that crashed and could not finish, or that "
                    "finished and read INCOMPLETE twice"]
        if ng.read(name, facts, results.parents[1])["verdict"] != ng.INCOMPLETE:
            return [f"{name} can be read now: read it"]
    elif about in {f"crash {k}" for k in facts_readings(facts) if facts.crashed_twice(k)}:
        pass
    elif about == "unload_round2" and facts.named_round2() is not None \
            and ng.run_name("unload", 2, 0) not in facts.jobs:
        pass                                               # (named again before it trains)
    elif n.do != "user" or n.about != about:
        return [f"nobody asked: {n.do}, {n.why}"]
    if answer != "yes" and about != "unload_round2":
        return [f"{about}: yes goes on; if not, the decision is stop"]
    return []


def facts_readings(facts: ng.Facts) -> set[str]:
    """Every reading a job was started for."""
    return {j.partition("/")[0].partition(".fix")[0] for j in facts.jobs if "/" in j}


def named_configs(root: Path) -> tuple[list[str], dict[str, str]]:
    """(problems, {config: sha256}) of the change the user names for the unload's round 2."""
    import yaml
    bad, out = [], {}
    for c in ng.NAMED_R2:
        if not (root / c).is_file():
            bad.append(f"no {c}: commit the named change's two configs first")
        else:
            out[c] = ng.sha256(root / c)
    if not bad and yaml.safe_load((root / ng.NAMED_R2[0]).read_text()).get("env_config") \
            != ng.NAMED_R2[1]:
        bad.append(f"{ng.NAMED_R2[0]}: its env_config is not {ng.NAMED_R2[1]}")
    if not bad and (diff := ng.code_state(root)["changed_code"]) != []:
        bad.append(f"not committed: {diff}")
    return bad, out


def text_problems(root: Path, facts: ng.Facts, name: str) -> list[str]:
    """Why the text at HEAD is not the approved one with this reader's numbers, or not the one the
    reading was launched under."""
    text = nv_sets.text_at_head(root)
    if not text:
        return [f"no {nv_sets.PREREG} at HEAD: nothing is approved"]
    bad = [*nv_sets.text_problems(text), *ng.text_problems(text)]
    for c in facts.preregs(name):
        r = subprocess.run(["git", "-C", str(root), "show", f"{c}:{nv_sets.PREREG}"],
                           capture_output=True, text=True, encoding="utf-8")
        if not c or r.returncode or r.stdout != text:
            bad.append(f"{nv_sets.PREREG} at HEAD is not the text {name} was launched under ({c})")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("report")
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
        for name, sd in ng.spreads(a.run):
            print(name, json.dumps(sd))
        return 0
    ledger = ng.Ledger(ROOT / ng.RESULTS / "ledger.jsonl", ng.tip_path())

    def now() -> tuple[ng.Facts, ng.Next, str]:
        f = ng.Facts(ledger.events())
        n = ng.State(f, ng.backed(f, ROOT)).next()
        return f, n, show(n, ng.always_reported(f, ROOT / "runs") if n.do == "done" else [])
    try:
        if a.cmd == "decide" and (a.about, a.answer) == ("stop", "yes"):       # (at any time)
            ledger.append("decision", about="stop", answer="yes", words=a.words)
            print("the decision is in the ledger; scripts/nv_launch.py stop also ends the jobs")
            return 0
        facts, n, said = now()
        if a.cmd == "status":
            print(said)
            return 0
        if a.cmd == "report":
            print("\n".join(listed(ng.always_reported(facts, ROOT / "runs"))))
            return 0
        if a.cmd == "note":
            ledger.append("note", words=a.words)
            return 0
        if a.cmd == "decide":
            results, more = ROOT / ng.RESULTS, {}
            bad = decidable(a.about, a.answer, facts, n, results)
            if not bad and a.about.startswith("code_fix "):
                name = a.about.removeprefix("code_fix ")
                more = {"attempt": facts.attempt(name),
                        "earlier": ng.attempt_record(name, facts, results)}
            if not bad and (a.about, a.answer) == ("unload_round2", "yes"):
                bad, configs = named_configs(ROOT)
                more = {"configs": configs}
            if not bad:
                ledger.append("decision", about=a.about, answer=a.answer, words=a.words, **more)
                print(now()[2])
        else:
            bad, code = readable(a.reading, facts, n), ng.code_state(ROOT)
            if code["changed_code"] != []:
                bad.append(f"the reader's code is not committed: {code['changed_code']}")
            if a.cmd == "read":
                bad += text_problems(ROOT, facts, a.reading)
            if not bad:
                r = ng.read(a.reading, facts, ROOT)
                if a.cmd == "check":
                    print("\n".join(r["why"]) if r["verdict"] == ng.INCOMPLETE else
                          "complete: `read` gives and records its verdict")
                    return 0
                ledger.append("reading", **r, reader_git=code["commit"])
                print(f"{a.reading}: {r['verdict']}", *(f"  {w}" for w in r["why"]), sep="\n")
                print(json.dumps({k: r[k] for k in (
                    "failures", "half_turned_failed", "not_held", "stalled", "win",
                    "against_script", "reported", "crashes") if k in r}, indent=1))
                print(now()[2])
    except (ng.LedgerError, ValueError) as e:
        bad = [str(e)]
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
