"""The next version's test runner (polypanda.evaluation.nv_run) and its command line: what a
reading runs, the text's limits, resuming, crashes, refusals; and a few episodes with the scripts,
whose rows the reader must accept."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from _nv_world import COMMIT, SEEDS_MOD, approved, make_set, ng, script

from polypanda.evaluation import nv_run

E = script("evaluate_nv")


# --- what runs -----------------------------------------------------------------------------------
def test_the_plans_are_the_texts_episodes():
    for name, arm, first, n in (("continue_unload_r1", "seed0", 812000, 200),
                                ("continue_unload_r2", "seed0", 812200, 200),
                                ("continue_place_r1", "seed0", 812400, 200),
                                ("continue_place_r2", "seed0", 812600, 200),
                                ("step5_r1", "seed0", 813000, 300),
                                ("step5_r2", "seed2", 813600, 300)):
        d = nv_run.plan(ng.reading(name), arm, None)
        assert [x["i"] for x in d] == list(range(n))
        assert [x["reset_seed"] for x in d] == list(range(first, first + n))
        if "place" not in name:
            assert d[7]["present_seed"] == SEEDS_MOD.present_seed(first + 7)
    eps = make_set("unload", "r1")["episodes"]
    whole = nv_run.plan(ng.reading("gate_unload_r1"), "seed1", eps)
    first = nv_run.plan(ng.reading("ruleoff_unload_r1"), "rule_off_seed1", eps)
    assert [d["ep"] for d in whole] == eps and first == whole[:200]
    assert all(d["episode_sha"] == ng.episode_sha(d["ep"]) for d in whole)


@pytest.mark.parametrize("time_s, force, failure", [
    (15.0, 50.0, None), (15.05, 5.0, "over_time"), (5.0, 50.1, "damage")])
def test_the_texts_limits_hold_for_policy_and_script(time_s, force, failure):
    out = nv_run.limited({"success": True, "failure": None, "time_s": time_s, "peak_force": force})
    assert (out["success"], out["failure"]) == (failure is None, failure)
    lost = {"success": False, "failure": "jammed", "time_s": 16.0, "peak_force": 60.0}
    assert nv_run.limited(lost) == lost


@pytest.mark.parametrize("rule", [True, False])
def test_a_grip_counter_the_env_does_not_keep_is_not_a_zero(rule):
    """With the rule off the env keeps only grip_moving; the others were summed to 0."""
    rig, rows = nv_run.Rig.__new__(nv_run.Rig), []
    kept = ng.GRIP_COUNTS if rule else ("grip_moving",)
    for i in range(3):
        rig.uenv = SimpleNamespace(stats={"peak_force": 1.0, **dict.fromkeys(kept, i)})
        out = rig._unload_record({"success": True, "time_s": 4.0, "peak_force": 9.0})
        rows.append({"i": i, "success": True, "failure": None, "stage": None, "time_s": 4.0,
                     "unload": out, **rig.grips})
    rd = ng.reading("gate_unload_r1" if rule else "ruleoff_unload_r1")
    got = ng.report(rd, json.loads(json.dumps(rows)))["grips"]
    assert got.pop("episodes") == 3 and set(got) == set(ng.GRIP_COUNTS)
    assert got == {c: 3 if c in kept else None for c in ng.GRIP_COUNTS}


# --- files, resuming, crashes --------------------------------------------------------------------
class FakeRig:
    made = 0

    def __init__(self) -> None:
        FakeRig.made += 1

    def close(self) -> None:
        pass


@pytest.fixture
def fake(monkeypatch):
    """Episodes without physics: i's row, or whatever `act[i]` does first."""
    act = {}

    def episode(rd, rig, d, k):
        if d["i"] in act:
            act[d["i"]]()
        r = {"i": d["i"], "success": d["i"] % 3 != 0, "failure": None, "stage": None, "k": k,
             "time_s": 1.0}
        if rd.kind == "step5":
            r["counted"] = d["i"] % 2 == 0
        return r
    monkeypatch.setattr(nv_run, "episode", episode)
    FakeRig.made = 0
    return act


def run(out, name="continue_unload_r1", n=8, count=None, **header):
    rd = ng.reading(name)
    todo = nv_run.plan(rd, "seed0", None, 990000, n)
    head = {"reading": name, "n": count or n, "git": COMMIT, **header}
    return nv_run.run_arm(rd, "seed0", todo, head, out, FakeRig, log=lambda s: None)


def files(d):
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.suffix in (".json", ".jsonl")}


@pytest.mark.parametrize("name, count", [("continue_unload_r1", None), ("step5_r1", 3)])
@pytest.mark.parametrize("cut", ["", '{"i": 4, "succ'])
def test_a_resumed_run_is_the_same_byte_for_byte(tmp_path, fake, name, count, cut):
    rows = run(tmp_path / "a", name, count=count)
    if name == "step5_r1":                                 # stops at the third counted
        assert [(r["i"], r["k"]) for r in rows] == [(0, 0), (1, 1), (2, 1), (3, 2), (4, 2)]

    def kill():
        raise KeyboardInterrupt
    fake[3] = kill
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "b", name, count=count)
    assert "seed0.json" not in files(tmp_path / "b")
    with open(tmp_path / "b" / "seed0.part.jsonl", "a") as f:
        f.write(cut)
    del fake[3]
    run(tmp_path / "b", name, count=count)
    assert files(tmp_path / "a") == files(tmp_path / "b")
    made = FakeRig.made
    run(tmp_path / "b", name, count=count)                 # once more: nothing runs again
    assert files(tmp_path / "a") == files(tmp_path / "b") and FakeRig.made == made


def test_a_part_made_with_other_settings_is_refused(tmp_path, fake):
    run(tmp_path)
    before = files(tmp_path)
    for kw in ({"git": "b" * 40}, {"models": {}}, {"n": 9}):
        with pytest.raises(ValueError, match="other settings"):
            run(tmp_path, **{**({"count": kw.pop("n")} if "n" in kw else {}), **kw})
    assert files(tmp_path) == before
    lines = (tmp_path / "seed0.part.jsonl").read_text().splitlines(keepends=True)
    (tmp_path / "seed0.part.jsonl").write_text("".join(lines[:3] + lines[4:]))
    with pytest.raises(ValueError, match="are not episodes"):
        run(tmp_path)


def test_an_episode_that_raises_twice_is_a_failure(tmp_path, fake):
    def bad():
        raise RuntimeError("boom")
    fake[2] = bad
    with pytest.raises(nv_run.EpisodeCrash, match="episode 2: RuntimeError: boom"):
        run(tmp_path)
    assert "seed0.json" not in files(tmp_path)
    rows = run(tmp_path)
    assert (rows[2]["success"], rows[2]["failure"], rows[2]["episode_sha"]) == (
        False, "crashed", None)
    assert len(rows) == 8 and [x["i"] for x in ng.crash_notes(
        tmp_path / "seed0.crashes.jsonl")] == [2, 2]
    assert FakeRig.made == 3                               # a fresh one after the crashed episode


def test_a_crash_that_does_not_repeat_is_no_failure(tmp_path, fake):
    left = [1]

    def once():
        if left:
            left.pop()
            raise RuntimeError("boom")
    fake[2] = once
    with pytest.raises(nv_run.EpisodeCrash):
        run(tmp_path / "b")
    run(tmp_path / "b")
    fake.clear()
    run(tmp_path / "a")
    assert files(tmp_path / "a")["seed0.json"] == files(tmp_path / "b")["seed0.json"]


def test_a_row_with_a_nan_is_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(nv_run, "episode", lambda rd, rig, d, k: {"i": d["i"], "success": True,
                                                                  "time_s": float("nan")})
    with pytest.raises(nv_run.EpisodeCrash):
        run(tmp_path)


def test_one_arm_runs_in_one_process(tmp_path, fake):
    import fcntl
    tmp_path.joinpath("seed0.lock").touch()
    with open(tmp_path / "seed0.lock") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="another process"):
            run(tmp_path)


# --- the command line ----------------------------------------------------------------------------
def test_a_real_reading_needs_the_text_the_commit_and_the_ledger(tmp_path):
    rd = ng.reading("continue_unload_r1")
    led = ng.Ledger(tmp_path / "l.jsonl")
    ok, good = {"commit": COMMIT, "changed_code": []}, approved()

    def why(commit=COMMIT, state=ok, text=good):
        return E.real_problems(rd, "seed0", commit, state, ng.Facts(led.events()), text,
                               tmp_path)
    assert any("nv_launch.py starts it" in x for x in why())
    led.append("start", job="continue_unload_r1/seed0", commit=COMMIT, t=0)
    assert why() == []
    assert why(text="") and why(text=approved().split("\n", 1)[1])
    assert why(text=approved().replace("| 600 | 21 |", "| 600 | 30 |"))
    assert why(commit="b" * 40) and why(commit=None) and why(commit=COMMIT[:12])
    assert why(state={**ok, "changed_code": ["src/x"]}) and why(state={**ok, "changed_code": None})
    led.append("end", job="continue_unload_r1/seed0", outcome="crashed", hours=0,
               files={})
    assert why()
    led.append("start", job="continue_unload_r1/seed0", commit="b" * 40, t=0)
    assert any("stays at one commit" in x for x in why())


@pytest.mark.parametrize("args", [
    ["continue_unload_r1", "--arm", "seed0", "--n", "3"],                       # a real one's size
    ["continue_unload_r1", "--arm", "seed0", "--unload", "script"],
    ["gate_unload_r1", "--arm", "seed3"], ["nonsense", "--arm", "seed0"],
    ["continue_unload_r1", "--arm", "seed0", "--rehearsal", "--n", "2", "--unload", "script",
     "--out-dir", "OUT"],                                                       # no seeds
    ["continue_unload_r1", "--arm", "seed0", "--rehearsal", "--n", "2", "--unload", "script",
     "--seed0", "812000", "--out-dir", "OUT"],                                  # the text's seeds
    ["continue_unload_r1", "--arm", "seed0", "--rehearsal", "--n", "2", "--unload", "script",
     "--seed0", "999999", "--out-dir", "OUT"],
    ["continue_unload_r1", "--arm", "seed0", "--rehearsal", "--n", "2", "--unload", "script",
     "--seed0", "990000", "--out-dir", str(ng.ROOT / "results" / "x")],
    ["continue_unload_r1", "--arm", "seed0", "--rehearsal", "--n", "2", "--seed0", "990000",
     "--out-dir", "OUT"],                                                       # what stands in?
    ["chain_u1_p1", "--arm", "script", "--rehearsal", "--n", "2", "--unload", "script", "--set",
     "x", "--out-dir", "OUT"]])
def test_the_command_line_refuses(args, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(E, "WAIT_S", 0.0)
    monkeypatch.setattr(E.known, "__defaults__", (0.0,))
    monkeypatch.chdir(tmp_path)
    assert E.main([str(tmp_path / "out") if x == "OUT" else x for x in args]) == 2
    assert "REFUSE" in capsys.readouterr().out and not (tmp_path / "out").exists()


def test_a_rehearsal_never_opens_a_real_set(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.json").write_text(json.dumps(make_set("place_normal", "r1")))
    assert E.main(["gate_place_normal_r1", "--arm", "seed0", "--rehearsal", "--n", "2", "--place",
                   "script", "--set", str(tmp_path / "s.json"), "--out-dir",
                   str(tmp_path / "out")]) == 2
    assert "REFUSE" in capsys.readouterr().out and not (tmp_path / "out").exists()


# --- a little physics ----------------------------------------------------------------------------
@pytest.mark.parametrize("name, n, count, place", [("continue_unload_r1", 1, None, None),
                                                   ("step5_r1", 2, 1, "script")])
def test_the_reader_accepts_the_scripts_rows(name, n, count, place, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = [name, "--arm", "seed0", "--rehearsal", "--seed0", "990000", "--n", str(n), "--unload",
            "script", "--judge", "proxy", "--out-dir", str(tmp_path / "out")]
    args += ["--count", str(count)] if count else []
    assert E.main(args + (["--place", place] if place else [])) == 0
    d = json.loads((tmp_path / "out" / name / "seed0.json").read_text())
    rd = ng.reading(name)
    assert d["header"]["rehearsal"] is d["header"]["stand_in"] is True
    assert ng.same_rule(d["header"]["grip_rule"])
    for r in d["rows"]:
        assert ng.row_problem(rd, r) is None
        assert r["stats"]["grip_requests"] >= 1 and r["present_seed"] == 500000 + r["reset_seed"]
    assert ng.report(rd, d["rows"])["grips"]["episodes"] == len(d["rows"])
    if place:
        assert d["rows"][-1]["counted"] and d["rows"][-1]["place"]["time_s"] > 0


def test_a_run_evaluated_under_another_rule_is_refused(monkeypatch):
    from dataclasses import replace

    from polypanda.control import cell_actors
    from polypanda.environments.cell_unload import CellUnloadConfig
    base = CellUnloadConfig.from_yaml(ng.ROOT / "configs/nv_unload_r2.yaml").for_evaluation()

    class Fake(cell_actors.PolicyUnload):
        rule: dict = {}
        _run_task = "cell_unload_window"

        def __init__(self, spec):
            pass

        def env_config(self):
            return replace(base, action=replace(base.action, **self.rule))

        def load_policy(self):
            raise RuntimeError("the rule was accepted")
    monkeypatch.setattr(cell_actors, "PolicyUnload", Fake)
    with pytest.raises(RuntimeError, match="accepted"):
        nv_run.Rig("run:x@final", None)
    for other in ({"grip_high": 0.02}, {"hold_low": None}, {"grip_still": False},
                  {"reopen_steps": 0}):
        Fake.rule = other
        with pytest.raises(ValueError, match="not section 2's grip rule"):
            nv_run.Rig("run:x@final", None)


@pytest.mark.parametrize("rule", [True, False])
@pytest.mark.parametrize("rnd", [1, 2])
def test_a_new_unload_keeps_its_63_inputs_with_the_rule_on_and_off(rnd, rule, monkeypatch):
    from polypanda.control import cell_actors
    from polypanda.environments.cell_unload import CellUnloadConfig
    cfg = CellUnloadConfig.from_yaml(ng.ROOT / f"configs/nv_unload_r{rnd}.yaml").for_evaluation()

    class Fake(cell_actors.PolicyUnload):
        _run_task = "cell_unload_window"                   # (what its config.yaml says)

        def env_config(self):
            return cfg

        def load_policy(self):
            return lambda obs: seen.append(obs) or [0.0] * 5
    seen: list = []
    monkeypatch.setattr(cell_actors, "PolicyUnload", Fake)
    rig = nv_run.Rig("run:x@final", None, rule=rule, judge="proxy")
    try:
        a = rig.uenv.config.action
        assert a.grip_rule is rule and a.window_middle == pytest.approx(-0.00115)
        assert (a.grip_low, a.grip_high) == ((-0.0015, -0.0008) if rule else (-0.005, 0.02))
        rig.uenv.reset(seed=990000)
        rig.uact(rig.uenv.observation())
        assert seen[0].shape == rig.uenv.observation_space.shape == (63,)
    finally:
        rig.close()
