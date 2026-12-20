"""v44-code5, the independent review's follow-ups (v4_4_code5_review_20261220.md) and the user's
decision D2 of 2026-12-20:

- SF1: a training that dies before its run directory exists keeps its log (and traceback) on a
  rerun: the log is moved aside whenever it is non-empty, never truncated or overwritten (mv -n,
  M3), and the state is "crashed before its run dir" when its last chain event is a train end;
- SF2: the chain readers (`read_chain`, `read_baseline`) check the scripted chain's unload env
  (U1's comparator, B2's env) and are INCOMPLETE without it;
- SF3: scripts/v44_slot.sh's --ps/--avail-mb are a test's only (V44_SLOT_TEST=1 under pytest), and
  a hand-run step under a wrapper that carries them refuses its real set;
- M1: beside a v4.2 stage a slot found taken under the lock stops at once (76), no pause;
- M2: the plan's stdout only is eval'd, and only if it is PLAN_*=<shlex-quoted> lines;
- D2: `v44_ledger record --kind regrep-decision` records the user's dated decision on a regrep hit
  read as a use; `record --kind drawn` accepts such a hit only with it, and cites it (M4: the
  commits between the regrep and the drawing are shown and counted).

Stand-ins only: process listings, a throwaway slot lock, stub interpreters, throwaway git repos.
No training, no evaluation, no simulation, no seed drawn."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
import test_place_v2_launch as p1
import test_unload_v2_launch as u1
import test_v44_gates as tg
import test_v44_ledger as tl
from test_unload_v2_launch import rig  # noqa: F401  (the unload launcher's rig fixture)

from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_ledger as L
from polypanda.training import v44_jobs as vj
from polypanda.training import v44_v42rule as vr

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "v44_slot.sh"
LAUNCHERS = ("scripts/launch_place_v2.sh", "scripts/launch_unload_v2.sh")
PILOT = "cell_place_v2_r1_pilot_seed0"
STAGE = "200 1 bash -l scripts/final_cell_v42.sh\n"


# --- SF1: the earlier log is kept on a rerun ------------------------------------------------------
def _place_rerun_rig(tmp_path, reruns=1):
    r = p1.make_rig(tmp_path)
    h = r["head"]
    (r["logs"] / "pilot.started").write_text(
        f"2026-12-20 10:00:00 pilot at {h} (v44-code, {r['repo']}) prereg {h} nice 10\n")
    (r["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {h}\npilot {h}\nseeds {h}\n"
                                              + f"rerun {PILOT} {h}\n" * reruns)
    return r


def _chain(r, *lines):
    (r["logs"] / "chain.log").write_text("".join(f"2026-12-20 10:0{k}:00 {ln}\n"
                                                 for k, ln in enumerate(lines)))


def test_a_training_that_died_before_its_run_dir_keeps_its_log(tmp_path):
    r = _place_rerun_rig(tmp_path)
    _chain(r, "pilot launched at x", f"{PILOT} train start (once it has the slot)",
           f"{PILOT} train ended exit 1", f"{PILOT} NO final_model")
    log = r["logs"] / f"{PILOT}.log"
    log.write_text("Traceback (most recent call last):\nImportError: x\n")
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0, out
    assert f"ok: {PILOT} crashed before its run dir (" in out and "train ended exit 1" in out
    keep = r["logs"] / f"{PILOT}.crashed1.log"
    assert f"its log {log} kept: moved aside to {keep}" in out
    assert f"first: mv -n {log} {keep} (logged in" in out
    assert "mv -n -T" not in out                                       # no run dir to move
    assert log.read_text().startswith("Traceback") and not keep.exists()   # a dry run


def test_a_run_never_started_with_a_log_keeps_it_apart(tmp_path):
    r = _place_rerun_rig(tmp_path)
    _chain(r, f"{PILOT} NOT STARTED: a v4.2 stage runs")
    (r["logs"] / f"{PILOT}.log").write_text("something\n")
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0 and f"ok: {PILOT} never started" in out, out
    assert f"{PILOT}.before_rerun1.log" in out
    (r["logs"] / f"{PILOT}.log").write_text("")                         # empty: nothing kept
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0 and "first: mv" not in out and "before_rerun" not in out, out


def test_the_last_chain_event_decides_the_state(tmp_path):
    """A second rerun after the first never started: the first attempt's train end is older
    than the rerun's line and its NOT STARTED, so it is "never started"."""
    r = _place_rerun_rig(tmp_path, reruns=2)
    (r["logs"] / f"rerun_{PILOT}.1.started").write_text("x\n")
    _chain(r, f"{PILOT} train ended exit 1",
           f"RERUN: rerun 1 of {PILOT} (crashed before its run dir) at x",
           f"{PILOT} NOT STARTED: a v4.2 stage runs")
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0 and f"ok: {PILOT} never started" in out, out
    _chain(r, f"{PILOT} NOT STARTED: a v4.2 stage runs",
           f"RERUN: rerun 1 of {PILOT} (never started) at x", f"{PILOT} train ended exit 137")
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0 and f"ok: {PILOT} crashed before its run dir" in out, out


def test_a_kept_log_is_never_overwritten(tmp_path):
    r = _place_rerun_rig(tmp_path)
    (r["runs"] / PILOT).mkdir()                                         # crashed in its run dir
    (r["logs"] / f"{PILOT}.log").write_text("Traceback\n")
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0, out
    assert (f"first: mv -n -T {r['runs']}/{PILOT} {r['runs']}/{PILOT}.crashed1; mv -n "
            f"{r['logs']}/{PILOT}.log {r['logs']}/{PILOT}.crashed1.log") in out
    (r["logs"] / f"{PILOT}.crashed1.log").write_text("an older log\n")
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 3 and "the earlier log is never overwritten" in out, out


def test_the_unload_launcher_keeps_the_log_too(rig):  # noqa: F811
    name = "cell_unload_v2_r1_pilot_seed0"
    h = rig["head"]
    (rig["logs"] / "pilot.started").write_text(f"x pilot at {h} (v44-code) prereg {h}\n")
    rig["go"].write_text(f"prereg {h}\npilot {h}\nseeds {h}\nrerun {name} {h}\n")
    (rig["logs"] / "chain.log").write_text(f"2026-12-20 10:00:00 {name} train ended exit 1\n")
    (rig["logs"] / f"{name}.log").write_text("Traceback\n")
    rc, out = u1.dry(rig, "rerun", "--run", name)
    assert rc == 0 and f"ok: {name} crashed before its run dir" in out, out
    assert f"first: mv -n {rig['logs']}/{name}.log {rig['logs']}/{name}.crashed1.log" in out


def _launch_moves(rel: str) -> str:
    text = (ROOT / rel).read_text()
    m = re.search(r'^  if \[ -n "\$OLDLOG" \]; then.*?the crashed run moved to [^\n]*\n  fi\n',
                  text, re.M | re.S)
    assert m, rel
    return m.group(0)


@pytest.mark.parametrize("rel", LAUNCHERS)
def test_the_launchs_moves_keep_both_and_never_overwrite(rel, tmp_path):
    """The launch's own text (the part a dry run cannot reach), run on throwaway dirs."""
    here, runs = tmp_path / "logs", tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    here.mkdir()

    def run(state, oldlog):
        (here / "r1.log").write_text("Traceback\n")
        started = here / "rerun_r1.1.started"
        started.write_text("x\n")
        src = (f"set -u\nHERE={here}; RUNS={runs}; RERUN=r1; RERUN_K=1; RSTARTED={started}\n"
               f"RERUN_STATE='{state}'; OLDLOG={oldlog}; note=n\n"
               'say() { echo "$*"; }\n' + _launch_moves(rel) + 'echo "NOTE: $note"\n')
        return subprocess.run(["bash", "-c", src], capture_output=True, text=True, timeout=60)

    p = run("crashed", here / "r1.crashed1.log")
    assert p.returncode == 0, p.stderr
    assert (here / "r1.crashed1.log").read_text() == "Traceback\n"
    assert not (here / "r1.log").exists()
    assert (runs / "r1.crashed1").is_dir() and not (runs / "r1").exists()
    assert "its earlier log moved to" in p.stdout and "the crashed run moved to" in p.stdout
    # the target appeared after the checks: refused, nothing overwritten, the marker taken back
    (here / "r1.crashed2.log").write_text("older\n")
    p = run("crashed before its run dir", here / "r1.crashed2.log")
    assert p.returncode == 3 and "REFUSED: cannot move" in p.stdout
    assert (here / "r1.crashed2.log").read_text() == "older\n"
    assert (here / "r1.log").read_text() == "Traceback\n"
    assert not (here / "rerun_r1.1.started").exists()
    # a run dir target that exists (r1.crashed1, from the first) is never moved into
    (runs / "r1").mkdir()
    p = run("crashed", "''")
    assert p.returncode == 3 and "cannot move" in p.stdout and (runs / "r1").is_dir()
    assert not (runs / "r1.crashed1" / "r1").exists()


@pytest.mark.parametrize("rel", LAUNCHERS)
def test_no_plain_mv_is_left_in_the_rerun(rel):
    text = (ROOT / rel).read_text()
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if re.search(r'(^|[;{&|]\s*)mv "', ln)], rel
    assert 'mv -n "$HERE/$RERUN.log" "$OLDLOG"' in text
    assert 'mv -n -T "$RUNS/$RERUN" "$RUNS/$RERUN.crashed$RERUN_K"' in text


# --- SF2: the chain readers check the scripted chain's env ---------------------------------------
def _chain_seeds(scripted_extra=None):
    out = {}
    for s in g.SEEDS:
        d = tg.chain_seed()
        if scripted_extra is not None:
            d["scripted"] = {k: v for k, v in d["scripted"].items() if k not in ("actor", "envs")}
            d["scripted"].update(scripted_extra)
        out[s] = d
    return out


def _rec(**unload):
    rec = g.scripted_chain_record()
    return {**rec, "envs": {"unload": {**rec["envs"]["unload"], **unload}}}


def test_read_chain_needs_the_scripted_chains_env():
    assert g.read_chain(_chain_seeds())["verdict"] == "READ"
    se = g.script_arm_record()["script_env"]
    for extra, why in (({}, 'actor.arm is not "scripted"'),
                       ({"actor": {"arm": "scripted"}}, "no envs.unload record of the script"),
                       ({**_rec(script_env=None)}, "no envs.unload.script_env"),
                       ({**_rec(script_env={**se, "grip_high_m": 0.012})}, "grip_high"),
                       ({**_rec(script_env={**se, "sha256": "0" * 16})}, "not B2's"),
                       ({**_rec(distribution="stretch")}, "not the cell's"),
                       ({**g.scripted_chain_record(),
                         "actor": {"arm": "learned"}}, 'actor.arm is not "scripted"')):
        r = g.read_chain(_chain_seeds(extra))
        assert r["verdict"] == "INCOMPLETE" and r["headline"] is None, why
        assert any(p.startswith("seed 0 scripted: ") and why in p for p in r["problems"]), \
            (why, r["problems"])


def test_read_baseline_needs_the_scripted_chains_env():
    import test_v44_tools6 as t6
    sc = {**t6.ev(g.CHAIN[0], 1200), **g.scripted_chain_record()}
    ok = g.read_baseline({s: {"arm": t6.chain_arm(s), "scripted": sc} for s in g.SEEDS})
    assert ok["verdict"] is None and ok["problems"] == []
    bare = t6.ev(g.CHAIN[0], 1200)
    r = g.read_baseline({s: {"arm": t6.chain_arm(s), "scripted": bare} for s in g.SEEDS})
    assert r["verdict"] == "INCOMPLETE" and len(r["problems"]) == 3
    with pytest.raises(ValueError, match="INCOMPLETE"):          # never recorded as read
        L.event_from_reading("baseline", {"gate": "baseline", **r})


# --- SF3: the wrapper's stand-ins are a test's only ----------------------------------------------
def _wrap(tmp_path, *opts, env_drop=(), env_add=None):
    mark = tmp_path / "ran"
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
           vj.LOCK_ENV: str(tmp_path / "jobslot.lock"), "OMP_NUM_THREADS": "1",
           vr.TEST_ENV: "1", **(env_add or {})}
    for k in env_drop:
        env.pop(k, None)
    r = subprocess.run(["bash", str(WRAPPER), "--python", sys.executable, "--label", "lbl",
                        "--per-mb", "1", "--reserve-mb", "1", *opts, "--", sys.executable, "-c",
                        f"open({str(mark)!r}, 'w')"],
                       capture_output=True, text=True, env=env, timeout=120)
    return r, mark


@pytest.mark.parametrize("opts", [("--ps", "/dev/null"), ("--avail-mb", "99999"),
                                  ("--ps", "/dev/null", "--avail-mb", "99999")])
def test_the_wrapper_refuses_stand_ins_outside_a_test(tmp_path, opts):
    for drop in ((vr.TEST_ENV,), ("PYTEST_CURRENT_TEST",)):
        r, mark = _wrap(tmp_path, *opts, env_drop=drop)
        assert r.returncode == 2 and "REFUSED:" in r.stderr and "Nothing started" in r.stderr
        assert not mark.exists() and not (tmp_path / "jobslot.lock").exists()
    r, mark = _wrap(tmp_path, *opts, env_add={vr.TEST_ENV: "yes"})
    assert r.returncode == 2 and not mark.exists()


def test_the_wrapper_takes_stand_ins_in_a_test(tmp_path):
    (tmp_path / "ps.txt").write_text("")
    r, mark = _wrap(tmp_path, "--ps", str(tmp_path / "ps.txt"), "--avail-mb", "100000")
    assert r.returncode == 0 and mark.exists(), r.stderr


def test_a_step_under_a_rehearsed_wrapper_refuses_its_real_set():
    holder = "python -I /r/src/polypanda/training/v44_jobs.py slot --no-wait -- python x.py"
    real = "bash /r/scripts/v44_slot.sh --label x -- python x.py"
    for opt in ("--ps /dev/null", "--avail-mb 99999", "--ps=/dev/null"):
        fake = f"bash /r/scripts/v44_slot.sh --label x {opt} -- python x.py"
        bad = vr.under_slot_problems([holder, fake, "bash"], what="the draw", env={})
        assert bad and "a test's stand-in for the machine" in bad[0], opt
        assert vr.under_slot_problems([holder, fake], env={vr.TEST_ENV: "1",
                                                           "PYTEST_CURRENT_TEST": "t"}) == []
        assert vr.under_slot_problems([holder, fake], env={vr.TEST_ENV: "1"})
        assert vr.under_slot_problems([holder, real, fake], env={})        # any of them
    assert vr.under_slot_problems([holder, real, "bash"], env={}) == []
    cmd_ps = "bash /r/scripts/v44_slot.sh --label x -- python x.py --ps a.txt"   # CMD's own
    assert vr.under_slot_problems([holder, cmd_ps], env={}) == []
    assert not vr.overrides_allowed({}) and not vr.overrides_allowed({vr.TEST_ENV: "1"})


# --- M1: beside a v4.2 stage a slot taken meanwhile stops at once ---------------------------------
def test_run_stops_at_once_when_the_slot_beside_a_stage_was_taken(tmp_path, monkeypatch):
    monkeypatch.setenv(vj.LOCK_ENV, str(tmp_path / "jobslot.lock"))
    monkeypatch.setattr(vr.vj, "take", lambda *a, **k: None)          # taken under the lock
    said = []
    rc = vr.run(["true"], label="step", ps=lambda: vj.parse_ps(STAGE), mem=lambda: 100_000,
                say=said.append, sleep=lambda s: pytest.fail("paused beside a v4.2 stage"))
    assert rc == vr.V42_STOP and "taken meanwhile" in said[-1]
    rc = vr.run(["true"], wait=False, ps=lambda: [], mem=lambda: 100_000, say=said.append,
                sleep=lambda s: pytest.fail("waited"))
    assert rc == vj.NO_SLOT                                             # no stage: as before


def _stub(tmp_path, body: str) -> Path:
    p = tmp_path / "stubpy"
    p.write_text("#!/bin/bash\n" + body)
    p.chmod(0o755)
    return p


def test_the_wrapper_stops_at_once_when_the_slot_beside_a_stage_was_taken(tmp_path):
    ps = tmp_path / "ps.txt"
    py = _stub(tmp_path, f'[ "$1" = -I ] && exit 75\nexec {sys.executable} "$@"\n')
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), vr.TEST_ENV: "1",
           vj.LOCK_ENV: str(tmp_path / "jobslot.lock")}

    def run(listing):
        ps.write_text(listing)
        return subprocess.run(["bash", str(WRAPPER), "--python", str(py), "--label", "lbl",
                               "--ps", str(ps), "--avail-mb", "100000", "--poll", "0",
                               "--no-wait", "--", "true"],
                              capture_output=True, text=True, env=env, timeout=120)
    r = run(STAGE)
    assert r.returncode == vr.V42_STOP and "taken meanwhile" in r.stderr, r.stderr
    r = run("")
    assert r.returncode == vj.NO_SLOT, r.stderr


# --- M2: only the plan's stdout, only PLAN_* assignments, is eval'd -------------------------------
def _plan_eval_src(rel: str) -> str:
    text = (ROOT / rel).read_text()
    m = re.search(r'^PLAN_LINE_RE=.*?\n^plan_eval\(\) \{.*?^\}\n', text, re.M | re.S)
    assert m, rel
    return m.group(0)


@pytest.mark.parametrize("rel", ["scripts/v44_slot.sh", *LAUNCHERS])
def test_plan_eval_takes_only_plan_assignments(rel, tmp_path):
    mark = tmp_path / "m"
    fn = _plan_eval_src(rel)

    def ev(out: str):
        src = (fn + 'out=$(cat "$1")\nPLAN_WHY=""\nplan_eval "$out" || exit 9\n'
               'printf "%s" "$PLAN_WHY"\n')
        f = tmp_path / "out.txt"
        f.write_text(out)
        return subprocess.run(["bash", "-c", src, "x", str(f)], capture_output=True, text=True,
                              timeout=60)
    real = vr.plan(procs=vj.parse_ps(STAGE), avail_mb=1000)
    lines = "".join(f"PLAN_{k}={v}\n" for k, v in (
        ("STATUS", real.status), ("N", "'?'"), ("WHY", "'it'\"'\"'s 6 GB; a \"stage\" $(x)'")))
    p = ev(lines)
    assert p.returncode == 0 and p.stdout == "it's 6 GB; a \"stage\" $(x)", p.stdout
    for bad in (f"PLAN_STATUS=0; touch {mark}\n", f"PLAN_STATUS=$(touch {mark})\n",
                f"PLAN_STATUS='0' ; touch {mark}\n", f"PLAN_STATUS=0\ntouch {mark}\n",
                "warning: x\nPLAN_STATUS=0\n", "", f"PLAN_WHY='a'\"'\"'$(touch {mark})\n"):
        p = ev(bad)
        assert p.returncode == 9 and not mark.exists(), bad


def test_the_wrapper_never_evals_the_plans_stderr(tmp_path):
    mark = tmp_path / "m"
    out = tmp_path / "plan_out.txt"
    py = _stub(tmp_path, f'echo "PLAN_STATUS=0; touch {mark}" >&2\ncat {out}\nexit 1\n')
    env = {**os.environ, vj.LOCK_ENV: str(tmp_path / "jobslot.lock")}

    def run():
        return subprocess.run(["bash", str(WRAPPER), "--python", str(py), "--label", "lbl",
                               "--no-wait", "--", "true"], capture_output=True, text=True,
                              env=env, timeout=60)
    out.write_text("PLAN_STATUS=1\nPLAN_WHY='no slot'\n")
    r = run()
    assert r.returncode == vj.NO_SLOT and "no job slot: no slot" in r.stderr, r.stderr
    assert not mark.exists()
    out.write_text(f"PLAN_STATUS=1; touch {mark}\n")
    r = run()
    assert r.returncode == 2 and "not PLAN_* assignments" in r.stderr and not mark.exists()


@pytest.mark.parametrize("rel", LAUNCHERS)
def test_the_launchers_eval_only_checked_plan_output(rel):
    text = (ROOT / rel).read_text()
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if re.search(r'\beval "\$p?out"', ln)]
    assert 'plan_eval "$pout"' in text and 'plan_eval "$out"' in text
    assert not [ln for ln in code if "v44_v42rule plan" in ln and "2>&1" in ln]


# --- D2: the user's dated decision on a regrep hit read as a use ----------------------------------
HIT = "abcdef012345"
DAY = date.today().isoformat()                 # a decision is never dated after today
STOP = {"range": "780000-780199", "what": "x", "id": HIT, "branch": "refs/heads/x",
        "path": "x.py", "line": 3, "number": 780001}


def _dec(**kw):
    return {"kind": "regrep-decision", "verdict": None, "hit": HIT,
            "decision": "a v4.2 note, not a use: draw", "date": "2026-12-20", **kw}


def test_a_decision_is_well_formed_or_refused():
    assert L.regrep_decision_problems(_dec()) == []
    for bad, why in ((dict(hit="ABCDEF012345"), "--hit"), (dict(hit="abc"), "--hit"),
                     (dict(hit=None), "--hit"), (dict(decision=""), "--decision"),
                     (dict(decision="  "), "--decision"), (dict(decision="a\nb"), "--decision"),
                     (dict(decision=None), "--decision"), (dict(date="2026-02-30"), "--date"),
                     (dict(date="20261220"), "--date"), (dict(date="2026-12-2"), "--date"),
                     (dict(date=None), "--date")):
        assert any(why in p for p in L.regrep_decision_problems(_dec(**bad))), bad
    assert L.regrep_decision_problems(_dec(date="2026-12-21"), today=date(2026, 12, 20))


def test_the_ledger_rules_for_a_decision():
    st = L.replay([_dec()])                                  # before the bias check: allowed
    assert st["regrep_decisions"][HIT]["date"] == "2026-12-20"
    with pytest.raises(ValueError, match="one per hit"):
        L.replay([_dec(), _dec(decision="another")])
    with pytest.raises(ValueError, match="already drawn"):
        L.replay([tl.BIAS, tl.DRAWN, _dec()])
    with pytest.raises(ValueError, match="--date"):
        L.replay([_dec(date="2026-13-01")])
    cite = {"hit": HIT, "date": "2026-12-20", "decision": "a v4.2 note, not a use: draw"}
    L.replay([tl.BIAS, _dec(), {**tl.DRAWN, "regrep_decisions": [cite]}])
    for bad in ({**cite, "date": "2026-12-19"}, {**cite, "hit": "0" * 12}, "x"):
        with pytest.raises(ValueError, match="does not hold"):
            L.replay([tl.BIAS, _dec(), {**tl.DRAWN, "regrep_decisions": [bad]}])
    # the usual order is untouched
    assert any("place_v2 round 1: its pilot" in x for x in tl.steps([tl.BIAS, _dec(), tl.DRAWN]))


def test_drawing_past_a_hit_read_as_a_use_needs_the_users_dated_decision(tmp_path, capsys):
    repo, first, second = tl._two_commits(tmp_path)
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps(tl.BIAS) + "\n")
    rg = tl._regrep(tmp_path, first, stops=[STOP])
    drawn = ["record", "--ledger", str(led), "--kind", "drawn", "--ref", second,
             "--regrep", str(rg), "--repo", str(repo)]
    dec = ["record", "--ledger", str(led), "--kind", "regrep-decision", "--hit", HIT,
           "--decision", "a v4.2 note, not a use: draw", "--date", DAY]

    def refused(argv, why):
        capsys.readouterr()
        assert L.main(argv) == 2, argv
        out = capsys.readouterr().out
        assert why in out, out
    refused(drawn, "with no dated decision of the user's")
    refused(drawn, f"(id {HIT})")
    refused(dec, "needs --regrep")
    refused([*dec[:6], "abcdef999999", *dec[7:], "--regrep", str(rg)], "is not among")
    refused([*dec[:-1], (date.today() + timedelta(days=1)).isoformat(), "--regrep", str(rg)],
            "is after today")
    refused([*dec, "--regrep", str(rg), "--ref", first], "--ref are not `regrep-decision`'s")
    refused([*dec, "--regrep", str(tmp_path / "nope.json")], "nope.json")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"what": "something else"}))
    refused([*dec, "--regrep", str(other)], "not the seed regrep's output")
    refused([*drawn, "--hit", HIT], "--hit are `regrep-decision`'s, not `drawn`'s")
    assert L.read_ledger(led) == [tl.BIAS]                                # nothing recorded
    assert L.main([*dec, "--regrep", str(rg)]) == 0
    e = L.read_ledger(led)[-1]
    assert (e["kind"], e["hit"], e["date"], e["number"], e["path"]) == (
        "regrep-decision", HIT, DAY, 780001, "x.py")
    assert e["regrep"] == str(rg) and len(e["regrep_sha256"]) == 16
    refused([*dec, "--regrep", str(rg)], "one per hit")
    capsys.readouterr()
    assert L.main(drawn) == 0
    out = capsys.readouterr().out
    assert f"hit {HIT} read as a use: the user's decision of {DAY}" in out
    assert "1 commit(s) before --ref" in out                              # M4: shown
    d = L.read_ledger(led)[-1]
    assert d["kind"] == "drawn" and d["regrep_decisions"] == [
        {"hit": HIT, "date": DAY, "decision": "a v4.2 note, not a use: draw"}]
    assert d["regrep_commits_to_ref"] == 1
    L.replay(L.read_ledger(led))                                          # the ledger holds
    refused([*dec[:-3], "another", *dec[-2:], "--regrep", str(rg)], "already drawn")


def test_a_decision_covers_only_its_own_hit(tmp_path, capsys):
    repo, first, _ = tl._two_commits(tmp_path)
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps(tl.BIAS) + "\n" + json.dumps(_dec()) + "\n")
    two = tl._regrep(tmp_path, first, stops=[STOP, {**STOP, "id": "0123456789ab"}])
    assert L.main(["record", "--ledger", str(led), "--kind", "drawn", "--ref", first,
                   "--regrep", str(two), "--repo", str(repo)]) == 2
    assert "1 hit(s) read as a use with no dated decision" in capsys.readouterr().out
    assert L.regrep_problems(json.loads(two.read_text()), first, repo,
                             {HIT: {}, "0123456789ab": {}}) == []
    no_id = tl._regrep(tmp_path, first, stops=[{"number": 780001, "path": "x.py"}])
    assert L.regrep_problems(json.loads(no_id.read_text()), first, repo, {HIT: {}})
