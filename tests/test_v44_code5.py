"""v44-code5: the final check's S4 and S5 (v4_4_final_check_20261220.md).

S4: the user's rule beside a v4.2 stage (at most one v4.3/v4.4 job beside it, 7 GB available, no
launcher left waiting), as v4.3's scripts/v43_jobcap.sh `jobcap_plan` enforces it, ported to
polypanda.training.v44_v42rule and scripts/v44_slot.sh (v44_jobs.py unchanged), in the launchers,
the runners and the readings that exec into the slot.
S5: (a) the place round-1 sheet's exact values (tests/test_place_v2_launch.py); (b) section 0's
rerun of a crashed training (the launchers' `rerun`); (c) U1's comparator's env on the unload
lock's and one-shot's script rows; (d) `record --kind drawn` needs the regrep read
(tests/test_v44_ledger.py); (e) the hand-run steps under the slot.

Everything here runs on stand-ins: process listings, a throwaway slot lock, `python -c` jobs. No
training, no evaluation, no simulation, no seed drawn."""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import test_place_v2_launch as p1
import test_unload_v2_launch as u1
from test_unload_v2_launch import rig  # noqa: F401  (the unload launcher's rig fixture)

from polypanda.evaluation import v44_gates as g
from polypanda.training import v44_jobs as vj
from polypanda.training import v44_selfslot as ss
from polypanda.training import v44_v42rule as vr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))      # (its tests import the scripts by name)
WRAPPER = ROOT / "scripts" / "v44_slot.sh"
PY = ".venv/bin/python"
STAGE = "200 1 bash -l scripts/final_cell_v42.sh\n"                  # between two of its cells
RUNNER = f"201 200 {PY} scripts/run_v42_cell.py --jobs 3 --stage final\n"
FORKS = "".join(f"{p} 201 {PY} scripts/run_v42_cell.py --jobs 3 --stage final\n"
                for p in (202, 203, 204))
OTHER = f"300 1 {PY} scripts/train.py --config configs/x.yaml --seed 0\n"
OTHER2 = f"301 1 {PY} scripts/evaluate_place_v44.py eval_sets/x.json\n"


def procs(text: str) -> list[vj.Proc]:
    return vj.parse_ps(text)


# --- S4: the plan (jobcap_plan's port) ------------------------------------------------------------
def test_no_v42_stage_the_cap_and_memory_decide_and_waiting_is_allowed():
    p = vr.plan(procs=[], avail_mb=100_000)
    assert (p.status, p.jobs, p.slots, p.floor_mb, p.v42) == (0, 1, 1, 3584 + 3072, False)
    assert vr.plan(2, procs=[], avail_mb=100_000).jobs == 2
    p = vr.plan(procs=procs(OTHER + OTHER2), avail_mb=100_000)
    assert p.status == 1 and "2 jobs on the machine" in p.why          # wait, never stop
    assert vr.plan(procs=[], avail_mb=6000).status == 1                 # below 3.5 + 3 GB
    assert vr.stop_reason(procs=procs(OTHER + OTHER2), avail_mb=100_000) is None


def test_a_v42_stage_between_its_cells_keeps_a_slot_and_needs_7_gb():
    p = vr.plan(procs=procs(STAGE), avail_mb=8 * 1024)
    assert (p.status, p.jobs, p.slots, p.v42, p.n) == (0, 1, 2, True, 0)
    assert p.floor_mb == 7 * 1024                                       # max(6.5 GB, 7 GB)
    p = vr.plan(2, procs=procs(STAGE), avail_mb=100_000)
    assert p.status == 0 and p.jobs == 1                                # one beside it, never 2
    p = vr.plan(procs=procs(STAGE), avail_mb=7 * 1024 - 1)              # 6 whole GB
    assert p.status == 2 and "7 GB needed" in p.why
    assert "the user's rule beside a v4.2 stage" in vr.stop_reason(procs=procs(STAGE),
                                                                   avail_mb=7000)


def test_a_v42_stage_with_one_shift_or_another_job_beside_it():
    one = f"201 200 {PY} scripts/run_v42_cell.py --jobs 1 --stage final\n"
    p = vr.plan(procs=procs(STAGE + one), avail_mb=100_000)
    assert (p.status, p.slots, p.v42_jobs, p.n) == (0, 1, 1, 1)         # its shift holds a slot
    p = vr.plan(procs=procs(STAGE + OTHER), avail_mb=100_000)
    assert p.status == 2 and "1 other job(s) already beside it" in p.why
    p = vr.plan(procs=procs(STAGE + RUNNER + FORKS), avail_mb=100_000)  # today's final stage
    assert p.status == 2 and p.v42 and p.v42_jobs == p.n >= 2
    p = vr.plan(procs=procs(RUNNER + FORKS), avail_mb=100_000)          # its runner alone
    assert p.status == 2 and p.v42


def test_an_unreadable_machine_is_the_safe_side():
    assert vr.plan(procs=None, avail_mb=100_000).status == 2


def test_the_launcher_pattern_is_v43s():
    for line in ("bash -l scripts/final_cell_v42.sh", "/bin/bash scripts/dev_cell_v42.sh --x",
                 "sh /home/u/projects/polypanda_integ/scripts/final_cell_v42.sh"):
        assert vr.V42_LAUNCHER_RE.search(line), line
    for line in ("vim scripts/final_cell_v42.sh", "bash -c 'cat final_cell_v42.sh.bak'",
                 "python scripts/final_cell_v42.py"):
        assert not vr.V42_LAUNCHER_RE.search(line), line


def test_the_plan_cli_for_a_shell(tmp_path, capsys):
    ps = tmp_path / "ps.txt"
    ps.write_text(STAGE + RUNNER + FORKS)
    assert vr.main(["plan", "--shell", "--ps", str(ps), "--avail-mb", "100000"]) == 2
    out = capsys.readouterr().out
    assert "PLAN_STATUS=2" in out and "PLAN_V42=1" in out and "PLAN_WHY='a v4.2 stage" in out
    ps.write_text("")
    assert vr.main(["plan", "--shell", "--ps", str(ps), "--avail-mb", "100000"]) == 0
    assert vr.main(["plan", "--shell", "--ps", str(tmp_path / "none.txt")]) == 2   # unreadable


def test_the_shared_slot_module_is_untouched():
    """v44_jobs.py stays v4.3's copy byte for byte (blob 8dd44d2 on f7d2772 and 4e31905)."""
    r = subprocess.run(["git", "-C", str(ROOT), "hash-object",
                        "src/polypanda/training/v44_jobs.py"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("no git here")
    assert r.stdout.startswith("8dd44d2")


# --- S4: v44_v42rule.run (the Python runners) -----------------------------------------------------
def test_run_stops_beside_a_full_v42_stage_and_starts_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(vj.LOCK_ENV, str(tmp_path / "jobslot.lock"))
    mark = tmp_path / "ran"
    said = []
    rc = vr.run([sys.executable, "-c", f"open({str(mark)!r}, 'w')"], label="step",
                ps=lambda: procs(STAGE + RUNNER + FORKS), mem=lambda: 100_000, say=said.append,
                sleep=lambda s: pytest.fail("waited beside a v4.2 stage"))
    assert rc == vr.V42_STOP and not mark.exists()
    assert "step: NOT STARTED: " in said[0] and "no launcher left waiting" in said[0]


def test_run_waits_without_a_v42_stage_and_starts_under_the_lock(tmp_path, monkeypatch):
    monkeypatch.setenv(vj.LOCK_ENV, str(tmp_path / "jobslot.lock"))
    looks = []

    def ps():
        looks.append(1)
        return procs(OTHER + OTHER2) if len(looks) < 3 else []

    rc = vr.run([sys.executable, "-c", "raise SystemExit(4)"], label="step", ps=ps,
                mem=lambda: 100_000, say=lambda s: None, sleep=lambda s: None, settle=0.0)
    assert rc == 4 and len(looks) >= 3
    assert vr.run(["true"], wait=False, ps=lambda: procs(OTHER + OTHER2), mem=lambda: 100_000,
                  say=lambda s: None) == vj.NO_SLOT


@pytest.mark.parametrize("mod", ["run_v44_bias_check", "run_place_v2_pilot_probes",
                                 "run_unload_v2_pilot_probes", "v44_lock_reads"])
def test_a_runner_stops_with_76_and_keeps_its_finished_steps(mod, tmp_path, monkeypatch):
    m = importlib.import_module(mod)
    assert "vr.run(cmd" in inspect.getsource(m.subprocess_runner)
    monkeypatch.setattr(m.vr, "run", lambda cmd, **kw: vr.V42_STOP)
    with pytest.raises(SystemExit) as e:
        m.subprocess_runner(["true"], tmp_path / "step.log", dict(os.environ))
    assert e.value.code == vr.V42_STOP


def test_the_lock_reads_first_wait_never_waits_beside_a_v42_stage():
    lr = importlib.import_module("v44_lock_reads")
    with pytest.raises(SystemExit) as e:
        lr.wait_slot(count=lambda: 0, sleep=lambda s: pytest.fail("waited"),
                     v42=lambda: "a v4.2 stage runs")
    assert e.value.code == vr.V42_STOP
    lr.wait_slot(count=lambda: 0, sleep=lambda s: pytest.fail("waited"))     # no rule: as before
    assert inspect.signature(lr.run_all).parameters["v42"].default is None
    src = inspect.getsource(lr.run_all)
    assert "count is count_jobs" in src and "vr.stop_reason" in src         # the machine's only
    rm = importlib.import_module("run_place_v2_replay_models")
    assert "lr.vr.stop_reason" in inspect.getsource(rm.run_all)


@pytest.mark.parametrize("mod", ["run_v44_bias_check", "run_place_v2_pilot_probes",
                                 "run_unload_v2_pilot_probes", "run_place_v2_reported_probes",
                                 "v44_lock_reads", "run_place_v2_replay_models"])
def test_every_runners_preflight_reads_the_rule(mod):
    m = importlib.import_module(mod)
    src = inspect.getsource(m)
    assert "stop_reason()" in src and "nothing starts now and nothing waits" in src


# --- S4: scripts/v44_slot.sh (the launchers, the hand-run steps, the readings) --------------------
def _env(tmp_path) -> dict:
    return {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
            vj.LOCK_ENV: str(tmp_path / "jobslot.lock"), "OMP_NUM_THREADS": "1",
            vr.TEST_ENV: "1"}


def wrapped(tmp_path, listing: str, *opts: str, cmd=None, avail="100000"):
    ps = tmp_path / "ps.txt"
    ps.write_text(listing)
    mark = tmp_path / "ran"
    cmd = cmd or [sys.executable, "-c", f"open({str(mark)!r}, 'w'); raise SystemExit(5)"]
    r = subprocess.run(["bash", str(WRAPPER), "--python", sys.executable, "--label", "lbl",
                        "--ps", str(ps), "--avail-mb", avail, "--per-mb", "1", "--reserve-mb",
                        "1", *opts, "--", *cmd], capture_output=True, text=True,
                       env=_env(tmp_path), timeout=120)
    return r, mark


def test_the_wrapper_refuses_beside_a_full_v42_stage_and_never_waits(tmp_path):
    r, mark = wrapped(tmp_path, STAGE + RUNNER + FORKS)                  # no --no-wait: no wait
    assert r.returncode == vr.V42_STOP, r.stderr
    assert "lbl: NOT STARTED: " in r.stderr and not mark.exists()
    r, mark = wrapped(tmp_path, STAGE, avail="7000")                     # 6 whole GB
    assert r.returncode == vr.V42_STOP and "7 GB needed" in r.stderr and not mark.exists()


def test_the_wrapper_without_a_v42_stage(tmp_path):
    r, mark = wrapped(tmp_path, OTHER + OTHER2, "--no-wait")
    assert r.returncode == vj.NO_SLOT and "lbl: no job slot: 2 jobs" in r.stderr
    assert not mark.exists()
    r, mark = wrapped(tmp_path, "")
    assert r.returncode == 5 and mark.exists(), r.stderr
    assert "lbl: a job slot: 0 jobs" in r.stderr
    assert (tmp_path / "jobslot.lock").exists()


def test_the_wrapper_is_never_a_job_and_its_child_is_under_the_slot(tmp_path):
    probe = ("import sys\nfrom polypanda.training import v44_v42rule as vr\n"
             "sys.exit(0 if vr.under_slot_problems() == [] else 3)\n")
    r, _ = wrapped(tmp_path, "", cmd=[sys.executable, "-c", probe])
    assert r.returncode == 0, r.stderr
    assert vr.under_slot_problems()                                     # pytest is not
    line = f"bash {WRAPPER} --label x -- {PY} scripts/draw_v44_sets.py unload_dev_v2"
    assert vj.jobs(procs(f"10 1 {line}\n"), vj.patterns_from(None, env={})) == []


def test_under_slot_needs_the_wrapper_and_the_slot_holder():
    holder = "python -I /r/src/polypanda/training/v44_jobs.py slot --no-wait -- python x.py"
    wrapper = "bash /r/scripts/v44_slot.sh --label x -- python x.py"
    assert vr.under_slot_problems([holder, wrapper, "bash"]) == []
    assert vr.under_slot_problems([holder, "bash"])                     # v4.2's rule skipped
    assert vr.under_slot_problems([wrapper, "bash"])                    # no count under the lock
    assert vr.under_slot_problems(["bash", "-bash"])
    assert "scripts/v44_slot.sh --label" in vr.under_slot_problems([], what="x")[0]


def test_the_readings_exec_into_the_wrapper(tmp_path):
    argv = ss.slot_argv(ROOT / "scripts" / "measure_unload_g.py", ["--out", "x"], label="g",
                        python="/py", per_mb=1, reserve_mb=2)
    assert argv[:2] == ["bash", str(vr.WRAPPER)] and vr.WRAPPER == WRAPPER
    assert argv[argv.index("--per-mb") + 1] == "1" and argv[argv.index("--reserve-mb") + 1] == "2"
    assert argv[argv.index("--") + 1:] == ["/py", str(ROOT / "scripts" / "measure_unload_g.py"),
                                           "--out", "x", ss.IN_SLOT]


def test_the_wrapper_is_always_run_by_bash():
    """scripts/v44_slot.sh is committed 100644 (as launch_unload_v2.sh is): every caller and every
    command the docs print runs it with bash."""
    for rel in ("scripts/launch_place_v2.sh", "scripts/launch_unload_v2.sh"):
        assert "bash scripts/v44_slot.sh --no-wait" in (ROOT / rel).read_text(), rel
    assert "`scripts/v44_slot.sh" not in (ROOT / "docs" / "v4_4_RUN_ORDER.md").read_text()
    assert "`bash scripts/v44_slot.sh --label" in vr.under_slot_problems([], what="x")[0]


# --- S4: the launchers refuse beside a v4.2 stage, never wait -------------------------------------
def _ps(tmp_path, text):
    p = tmp_path / "v42_ps.txt"
    p.write_text(text)
    return str(p)


def test_the_place_launcher_beside_a_v42_stage(tmp_path):
    r = p1.make_rig(tmp_path)
    rc, out = p1.dry(r, "pilot", "--ps", _ps(tmp_path, STAGE + RUNNER + FORKS))
    assert rc == 3 and "a v4.2 stage runs: " in out and "no launcher left waiting" in out
    assert "nothing starts beside it now and nothing waits" in out
    rc, out = p1.dry(r, "pilot", "--ps", _ps(tmp_path, STAGE))
    assert rc == 0, out
    assert "ok: a v4.2 stage runs; one job fits beside it now" in out
    rc, out = p1.dry(r, "pilot", "--ps", _ps(tmp_path, STAGE), mem="6.8")
    assert rc == 3 and "7 GB needed beside it" in out
    rc, out = p1.dry(r, "seeds", "--ps", _ps(tmp_path, STAGE))
    assert rc == 3 and "not 2 at once (--at-once 1; the user's rule)" in out
    rc, out = p1.dry(r, "pilot", "--ps", _ps(tmp_path, ""))
    assert rc == 0 and "ok: no v4.2 stage running" in out
    assert "bash scripts/v44_slot.sh --no-wait --python .venv/bin/python --label " in out


def test_the_unload_launcher_beside_a_v42_stage(rig, tmp_path):  # noqa: F811
    rc, out = u1.dry(rig, "pilot", "--ps", _ps(tmp_path, STAGE + RUNNER + FORKS))
    assert rc == 3 and "a v4.2 stage runs: " in out
    rc, out = u1.dry(rig, "pilot", "--ps", _ps(tmp_path, STAGE))
    assert rc == 0 and "one job fits beside it now" in out, out


@pytest.mark.parametrize("rel", ["scripts/launch_place_v2.sh", "scripts/launch_unload_v2.sh"])
def test_the_launchers_chain_stops_instead_of_waiting(rel):
    text = (ROOT / rel).read_text()
    assert "pgrep -af run_v42_cell" not in text                        # the note is gone
    assert "wait_plan ||" in text and '[ "$PLAN_STATUS" = 2 ] && return 1' in text
    assert "if [ $rc = 76 ]" in text and "start it later with: rerun --run" in text


# --- S5 (b): section 0's rerun of a crashed training ----------------------------------------------
PILOT = "cell_place_v2_r1_pilot_seed0"


def _launched(r, mode="pilot", at=None):
    (r["logs"] / f"{mode}.started").write_text(
        f"2026-12-20 10:00:00 {mode} at {at or r['head']} (v44-code, {r['repo']}) prereg "
        f"{r['head']} nice 10 at-once 1\n")


def _go(r, reruns=1, at=None):
    h = r["head"]
    (r["logs"] / "GO_PLACE_V2_R1").write_text(
        f"prereg {h}\npilot {h}\nseeds {h}\n" + f"rerun {PILOT} {at or h}\n" * reruns)


def test_a_crashed_pilot_is_rerun_from_scratch_under_the_users_go(tmp_path):
    r = p1.make_rig(tmp_path)
    _launched(r)
    _go(r)
    (r["runs"] / PILOT).mkdir()                                          # no final_model.zip
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0, out
    assert f"ok: {PILOT} crashed: " in out and "the user's GO for rerun 1 of" in out
    assert f"first: mv -n -T {r['runs']}/{PILOT} {r['runs']}/{PILOT}.crashed1" in out
    assert f"--seed 0 --name {PILOT} --runs-dir" in out                  # the same seed
    assert "configs/cell_place_v2_ppo_pilot.yaml" in out                 # the same config
    assert (r["runs"] / PILOT).exists() and not (r["logs"] / "reruns.log").exists()   # dry


def test_a_run_that_never_started_is_started_by_a_rerun(tmp_path):
    r = p1.make_rig(tmp_path)
    _launched(r)
    _go(r)
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 0 and f"ok: {PILOT} never started" in out, out
    assert "first: mv" not in out


@pytest.mark.parametrize("case, why", [
    ("finished", "nothing is rerun because of its result (section 0)"),
    ("no_go_line", "needs 1 (one per rerun, the user's)"),
    ("second_rerun", "needs 2 (one per rerun, the user's)"),
    ("never_launched", "was never launched"),
    ("moved_head", "a rerun runs the same config"),
    ("other_commit", "the same config: the same commit"),
    ("seeds_started", "the pilot is not rerun after its seeds")])
def test_a_rerun_is_refused(tmp_path, case, why):
    r = p1.make_rig(tmp_path)
    _launched(r, at="f" * 40 if case == "moved_head" else None)
    _go(r, reruns=0 if case == "no_go_line" else 1, at="e" * 40 if case == "other_commit" else None)
    (r["runs"] / PILOT).mkdir()
    if case == "finished":
        (r["runs"] / PILOT / "final_model.zip").write_text("x")
    if case == "second_rerun":
        (r["logs"] / f"rerun_{PILOT}.1.started").write_text("x\n")
    if case == "never_launched":
        (r["logs"] / "pilot.started").unlink()
    if case == "seeds_started":
        (r["runs"] / "cell_place_v2_r1_seed0").mkdir()
    rc, out = p1.dry(r, "rerun", "--run", PILOT)
    assert rc == 3 and "REFUSED: nothing launched" in out and why in out, out


def test_a_rerun_names_one_of_the_rounds_runs(tmp_path):
    r = p1.make_rig(tmp_path)
    rc, out = p1.dry(r, "rerun", "--run", "cell_place_r2_seed0")
    assert rc == 2 and "not one of round 1's runs" in out
    rc, out = p1.dry(r, "rerun")
    assert rc == 2 and "rerun needs --run NAME" in out
    rc, out = p1.dry(r, "pilot", "--run", PILOT)
    assert rc == 2 and "--run is rerun's" in out


@pytest.mark.parametrize("skill", ["place", "unload"])
def test_a_rerun_never_takes_itself_for_another_launch(skill):
    """The check for another launch, on listings: this launch's own family is not one (seen on
    2026-12-22: a pipeline's subshell listed before its exec, a grandchild with the launcher's
    command line, refused a rerun); a launch outside it is."""
    sh = (ROOT / "scripts" / f"launch_{skill}_v2.sh").read_text()
    fn = sh[sh.index("other_launches() {"):]
    fn = fn[:fn.index("\n}\n") + 3]
    me = f"bash /r/scripts/launch_{skill}_v2.sh rerun --run x"
    family = ["1 0 /sbin/init", f"40 1 bash -lc cd /r && {me[5:]}; echo done", f"100 40 {me}",
              f"101 100 {me}", f"102 101 {me}", "103 101 ps -eo pid=,ppid=,args="]

    def others(lines):
        out = subprocess.run(["bash", "-c", fn + "other_launches 100"], input="\n".join(lines),
                             capture_output=True, text=True, check=True)
        return out.stdout.splitlines()

    assert others(family) == []
    seen = [f"200 1 bash scripts/launch_{skill}_v2.sh seeds", f"201 200 {me}"]
    assert others(family + seen) == seen


def test_the_unload_launchers_rerun(rig):  # noqa: F811
    name = "cell_unload_v2_r1_pilot_seed0"
    h = rig["head"]
    (rig["logs"] / "pilot.started").write_text(f"x pilot at {h} (v44-code) prereg {h}\n")
    rig["go"].write_text(f"prereg {h}\npilot {h}\nseeds {h}\nrerun {name} {h}\n")
    (rig["runs"] / name).mkdir()
    rc, out = u1.dry(rig, "rerun", "--run", name)
    assert rc == 0 and f"ok: {name} crashed: " in out, out
    (rig["runs"] / name / "final_model.zip").write_text("x")
    rc, out = u1.dry(rig, "rerun", "--run", name)
    assert rc == 3 and "nothing is rerun because of its result" in out


# --- S5 (c): U1's comparator's env on the lock's and the one-shot's script rows -------------------
def test_the_script_arm_runs_in_b2s_env_and_records_it():
    from polypanda.evaluation import v44_chain as vc
    from polypanda.evaluation.v44_sets import unload_config
    cfg, rec = vc.script_unload_config(False)
    assert rec == g.script_arm_record()["script_env"]                   # B2's bytes, +20 mm
    assert cfg.fast_scripts and cfg.action.grip_high == 0.02 and cfg.action.grip_speed == 0.015
    assert cfg.variation == unload_config(False).variation               # the cell's distribution
    st, rec_s = vc.script_unload_config(True)
    assert rec_s == rec and st.variation == unload_config(True).variation
    assert st.action == cfg.action


def test_the_readers_refuse_a_script_arm_not_in_b2s_env():
    import test_v44_gates as tg
    u = g.UNLOAD_FINAL[0]

    def oneshot(actor):
        scr = tg.ev(u, 300)
        if actor is not None:
            scr["actor"] = actor
        return g.read_unload_oneshot({s: {"final": tg.ev(u, 300), "final_script": scr}
                                      for s in g.SEEDS})
    assert oneshot({"unload": g.script_arm_record()})["verdict"] == "READ"
    rec = g.script_arm_record()
    for actor, why in ((None, "actor.unload is not the script's"),
                       ({"unload": {"script": "x"}}, "no actor.unload.script_env"),
                       ({"unload": {**rec, "script_env": {**rec["script_env"],
                                                          "grip_high_m": 0.012}}}, "grip_high"),
                       ({"unload": {**rec, "script_env": {**rec["script_env"],
                                                          "config": "cell_unload.yaml"}}},
                        "not configs/cell_unload_r3b2.yaml"),
                       ({"unload": {**rec, "script_env": {**rec["script_env"],
                                                          "sha256": "0" * 16}}}, "not B2's")):
        res = oneshot(actor)
        assert res["verdict"] == "INCOMPLETE" and any(why in p for p in res["problems"]), why
    ok = {s: tg.unload_seed(s) for s in g.SEEDS}
    assert g.read_unload_lock(ok, place_locked=True)["verdict"] != "INCOMPLETE"
    ok[1]["dev_script"].pop("actor")
    res = g.read_unload_lock(ok, place_locked=True)
    assert res["verdict"] == "INCOMPLETE"
    assert any("seed 1 dev_script: actor.unload" in p for p in res["problems"])


# --- S5 (e): the hand-run steps refuse their real sets outside the slot ---------------------------
@pytest.mark.parametrize("script", ["draw_v44_sets", "make_place_v2_offcentre",
                                    "make_cell_place_handoffs", "make_place_v2_pool",
                                    "evaluate_unload_final_v44", "evaluate_place_v44",
                                    "evaluate_chain_v44"])
def test_each_hand_run_step_checks_the_slot(script):
    assert "vr.under_slot_problems(" in (ROOT / "scripts" / f"{script}.py").read_text()


def test_the_real_draw_outside_the_slot_is_refused(monkeypatch, capsys):
    d = importlib.import_module("draw_v44_sets")
    monkeypatch.setattr(d, "prereg_text", lambda path: "text")
    for f in ("spec_problems", "prereg_problems"):
        monkeypatch.setattr(d.vs, f, lambda *a, **k: [])
    monkeypatch.setattr(d.vs, "go_problems", lambda *a, **k: [])
    monkeypatch.setattr(d.vs, "draw", lambda *a, **k: pytest.fail("drawn outside the slot"))
    assert d.main(["unload_dev_v2"]) == 2
    out = capsys.readouterr().out
    assert "the draw of unload_dev_v2 runs as one job under the machine's slot" in out
    assert "`bash scripts/v44_slot.sh --label <name> -- <this command>`" in out


def test_the_run_order_starts_the_hand_run_steps_under_the_slot():
    text = (ROOT / "docs" / "v4_4_RUN_ORDER.md").read_text()
    assert "not guarded: check the count first" not in text
    for step in ("draw_v44_sets.py", "make_place_v2_pool.py", "evaluate_chain_v44.py",
                 "evaluate_unload_final_v44.py", "evaluate_place_v44.py"):
        assert f"scripts/v44_slot.sh --label {step.removesuffix('.py')} -- " in text, step
    assert "--regrep" in text and "rerun --run" in text
