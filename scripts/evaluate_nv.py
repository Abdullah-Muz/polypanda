"""Run one arm of one of the next version's readings (polypanda.evaluation.nv_run says how, and
nv_gates what a reading is). Real readings are started by scripts/nv_launch.py, which checks the
approval, the commit, the order and the hours, and writes the ledger; this script refuses a real
reading the ledger does not know. The same command continues an interrupted one.

  python scripts/evaluate_nv.py gate_unload_r1 --arm seed0 --commit <full hash> \\
      --runs ~/projects/polypanda/runs
  python scripts/evaluate_nv.py chain_u1_p1 --arm seed0 --rehearsal --set <file> --n 3 \\
      --unload script --place run:<path>@final --out-dir <outside the repository>
  python scripts/evaluate_nv.py step5_r1 --arm seed0 --rehearsal --seed0 990000 --n 4 --count 3 \\
      --unload script --place script --out-dir <...>

A rehearsal reads only a rehearsal set, or seeds in 990000-999999; an older run or the script stands
in for the learned skills (`--unload`, `--place`), never a new one's own run; the reader never gives
it a verdict. A real run prints its progress only: its results are first seen when it is read.

Exit: 0 done, 2 refused, 3 an episode raised (run it again: it tries that episode once more)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import nv_gates as ng  # noqa: E402
from polypanda.evaluation import nv_run, nv_seeds, nv_sets  # noqa: E402

WAIT_S = 90.0


def real_problems(rd: ng.Reading, arm: str, commit: str | None, state: dict, facts: ng.Facts,
                  text: str, results: Path) -> list[str]:
    """Why this real arm may not run now (empty: it may)."""
    bad = nv_sets.text_problems(text) + ng.text_problems(text) if text else [
        f"no {nv_sets.PREREG} at HEAD"]
    if not commit or len(commit) != 40 or state["commit"] != commit:
        bad.append(f"HEAD is {state['commit']}, not --commit {commit} (the full hash)")
    if state["changed_code"] != []:
        bad.append(f"the code is not HEAD's: {state['changed_code']}")
    a = facts.last(facts.job(rd.name, arm))
    if a is None or a["end"] is not None:
        bad.append("the ledger has no running start of it: scripts/nv_launch.py starts it")
    elif len(facts.jobs[facts.job(rd.name, arm)]) > 1 and (why := ng.kept_problems(
            rd.name, arm, facts.jobs[facts.job(rd.name, arm)][-2]["end"], facts.attempt(rd.name),
            results)):
        bad += why                                         # (never built on a changed part file)
    elif facts.commits(rd.name) != {commit}:
        bad.append(f"the ledger has {rd.name} at {sorted(map(str, facts.commits(rd.name)))}: a "
                   "test stays at one commit")
    return bad


def known(ledger: ng.Ledger, name: str, arm: str, wait_s: float = WAIT_S) -> ng.Facts:
    """The ledger's facts, once the launcher has noted this start (it does so just after it)."""
    end = time.monotonic() + wait_s
    while True:
        facts = ng.Facts(ledger.events())
        a = facts.last(facts.job(name, arm))
        if a is not None and a["end"] is None or time.monotonic() >= end:
            return facts
        time.sleep(1.0)


def rehearsal_problems(rd: ng.Reading, a) -> list[str]:
    if a.out_dir is None or a.n is None or a.n < 1:
        return ["a rehearsal names --out-dir and --n"]
    out, bad = a.out_dir.expanduser().resolve(), []
    if out == ROOT or ROOT in out.parents:
        bad.append("a rehearsal's --out-dir lies outside the repository")
    if rd.set is not None and (a.set is None or a.seed0 is not None):
        bad.append("this reading runs a set: --set <a rehearsal set>, no --seed0")
    if rd.set is None:
        lo, hi = nv_seeds.REHEARSAL
        if a.set is not None or a.seed0 is None or not lo <= a.seed0 <= a.seed0 + a.n - 1 <= hi:
            bad.append(f"this reading runs seeds: --seed0, all in {lo}-{hi}, no --set")
    want = {"unload": "unload" in rd.stages, "place": "place" in rd.stages}
    for part, needed in want.items():
        if (why := ng.rehearsal_run_problem(getattr(a, part))) is not None:
            bad.append(why)
        if (getattr(a, part) is not None) != (needed and a.arm != ng.SCRIPT):
            bad.append(f"--{part}: " + ("name what stands in for it" if needed
                                        else "this arm has none"))
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reading")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--commit", help="the full hash HEAD must be at (a real reading)")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--set", type=Path, help="a rehearsal's set")
    ap.add_argument("--seed0", type=int, help="a rehearsal's first reset seed")
    ap.add_argument("--n", type=int, help="a rehearsal's episodes (step 5: hand-offs to try)")
    ap.add_argument("--count", type=int, help="a step-5 rehearsal's hand-offs to present")
    ap.add_argument("--unload", help="a rehearsal's unload: script or run:<path>@final")
    ap.add_argument("--place", help="a rehearsal's place: script or run:<path>@final")
    ap.add_argument("--judge", choices=("render", "proxy"), default="render")
    ap.add_argument("--out-dir", type=Path, help="a rehearsal's folder of results")
    a = ap.parse_args(argv)
    try:
        rd = ng.reading(a.reading)
        if a.arm not in rd.arms:
            raise ValueError(f"{a.reading} has the arms {', '.join(rd.arms)}")
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    os.chdir(ROOT)                                          # (the runs name their pools from here)
    state, attempt, seed = ng.code_state(ROOT), 1, ng.arm_seed(a.arm)
    if a.rehearsal:
        bad, results = rehearsal_problems(rd, a), a.out_dir
    else:
        given = [f"--{k.replace('_', '-')}" for k in ("set", "seed0", "n", "count", "unload",
                                                      "place", "out_dir")
                 if getattr(a, k) is not None]
        bad = [f"{', '.join(given)}: a rehearsal's"] if given else []
        if a.judge != "render":
            bad.append("the text's presentation is judged by the rendered rule")
        results = ROOT / ng.RESULTS
        try:
            facts = known(ng.Ledger(results / "ledger.jsonl", ng.tip_path()), rd.name, a.arm)
            attempt = facts.attempt(rd.name)
            bad += real_problems(rd, a.arm, a.commit, state, facts, nv_sets.text_at_head(ROOT),
                                 results)
        except ng.LedgerError as e:
            bad.append(str(e))
    if not bad and "present" in rd.stages and a.judge == "render":
        from polypanda.evaluation.v44_oneshot import renderer_problems
        bad += renderer_problems()
    data, set_path = None, None
    if not bad and rd.set is not None:
        set_path = a.set if a.rehearsal else ng.set_file(rd, ROOT)
        try:
            if not a.rehearsal:
                bad += nv_sets.lock_problems(set_path, set_path.stem, ROOT / nv_sets.LOCK)
            if not bad:
                data = nv_sets.load_set(set_path, *rd.set, rehearsal=a.rehearsal)
                if a.rehearsal and a.n > data["n"]:
                    bad.append(f"--n {a.n}: the set has {data['n']} episodes")
        except (OSError, ValueError) as e:
            bad.append(str(e))
    specs, models = {}, {}
    if not bad:
        if a.rehearsal:
            script = ng.SCRIPT if a.arm == ng.SCRIPT else None
            specs = {p: script or getattr(a, p) for p in ("unload", "place") if p in rd.stages}
            models = {p: s for p, s in specs.items() if s != ng.SCRIPT}
        elif seed is None:
            specs = dict.fromkeys(("unload", "place"), ng.SCRIPT)
        else:
            models, bad = ng.expected_models(rd, a.arm, facts, a.runs)
            specs = {p: nv_run.run_spec(a.runs.expanduser().resolve(), r)
                     for p, r in rd.runs(a.arm).items()}
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    span = None if seed is None else rd.seeds(seed)
    if a.rehearsal and span is not None:
        span = (a.seed0, a.seed0 + a.n - 1)
    todo = nv_run.plan(rd, a.arm, data and data["episodes"], a.seed0, a.n)
    n = rd.n if not a.rehearsal else (a.count or a.n) if rd.kind == "step5" else a.n
    rule = rd.kind != "rule_off"
    header = {
        "reading": rd.name, "skill": rd.skill, "round": rd.round, "arm": a.arm, "attempt": attempt,
        "set": None if data is None else data["name"],
        "set_sha256": None if data is None else ng.sha256(set_path),
        "seeds": None if span is None else list(span), "n": n, "models": models,
        "grip_rule": ng.GRIP_RULE if rule and "unload" in rd.stages else None,
        "judge": a.judge if "present" in rd.stages else None,
        "git": state["commit"], "changed_code": state["changed_code"],
        "rehearsal": bool(a.rehearsal), "stand_in": bool(a.rehearsal)}
    print(json.dumps(header, indent=1), flush=True)

    def rig():
        return nv_run.Rig(specs.get("unload"), specs.get("place"), rule=rule, judge=a.judge,
                          stand_in=bool(a.rehearsal) and specs.get("unload") != ng.SCRIPT)
    out_dir = ng.folder(rd.name, attempt, results.expanduser().resolve())
    try:
        rows = nv_run.run_arm(rd, a.arm, todo, header, out_dir, rig,
                              log=lambda s: print(s, flush=True), outcomes=a.rehearsal)
    except ValueError as e:
        print(f"REFUSE: {e}")
        return 2
    except nv_run.EpisodeCrash as e:
        print(f"CRASHED: {e}\nNothing is lost; the same command tries that episode once more")
        return 3
    if a.rehearsal:
        k = ng.counted(rd, rows)
        print(f"{sum(not r['success'] for r in k)} failures of {len(k)} (REHEARSAL)")
    print(f"done: {len(rows)} episodes -> {out_dir / a.arm}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
