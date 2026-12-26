"""The independent review's findings of 2026-12-26 (numbered as there), each with the way to a wrong
result that must now be refused and the legitimate run that must not be blocked. Made-up files; the
launcher's and the command line's checks are the real ones, verdicts read again from the files."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time

import pytest
import test_nv_launch as tl
import yaml
from _nv_world import World, approved, fail, make_set, ng, script
from test_nv_launch import git, regit, tree  # noqa: F401  (a fixture)

from polypanda.evaluation import nv_run, nv_sets

L, CLI, EV = tl.L, script("nv_gates"), script("evaluate_nv")
PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"
REAL_STATE = L.Place.state
GATE = "gate_unload_r1"

p = tl.p                                                   # (the made-up checkout)


@pytest.fixture
def real(p, monkeypatch):
    """That checkout with the launcher's and the reader's real checks of every verdict."""
    monkeypatch.setattr(L.Place, "state", REAL_STATE)
    monkeypatch.setattr(CLI, "ROOT", p.root)
    monkeypatch.setattr(ng, "tip_path", lambda: p.logs / "ledger_tip.json")
    return p


def finish(w: World, name: str, verdict: str | None = PASS, **fails) -> None:
    """The reading's files, its jobs and (by the reader itself) its verdict."""
    for arm in ng.reading(name).arms:
        w.write(name, arm, w.rows(name, arm, fails.get(arm, 0), 13.0 if arm == "script" else 12.0))
    if verdict:
        r = w.read(name)
        assert r["verdict"] == verdict, r["why"]
        w.log("reading", **json.loads(json.dumps(r)))


def world(p, *steps: str) -> World:
    """The checkout after some steps, every file as it should be."""
    w = World(p.root, commit=git(p.root, "rev-parse", "HEAD"))
    for s in steps:
        if s in ("nv_unload_r1", "nv_place_r1", "nv_unload_r2"):
            for k in ng.SEEDS:
                w.train(f"{s}_seed{k}")
        elif s == "place_pool":
            w.job(s, "done")
        elif s.startswith("nv_"):
            w.train(s)
        else:
            finish(w, s)
    return w


def save(p, w: World) -> None:
    """The made-up events as the checkout's ledger."""
    for e in w.events:
        p.ledger.append(e["event"], **{"kind": "train", "boot": "", "born": "",
                                       **{k: v for k, v in e.items() if k not in ("n", "event")}})


def ledger(p) -> list[dict]:
    return p.ledger.events()


def cli(capsys, *args) -> tuple[int, str]:
    capsys.readouterr()
    return CLI.main(list(args)), capsys.readouterr().out


# --- 1: the sets ---------------------------------------------------------------------------------
def test_1_training_starts_without_sets_for_v42s_place(real):
    assert not list((real.root / "eval_sets").glob("*v42*"))
    assert L.start("unload_r1_seed0", real, True) == 0


def test_1_a_round_2_set_is_still_asked_for(real, capsys):
    (real.root / "eval_sets/nv_place_corners_r2.json").unlink()
    regit(real)
    assert L.start("unload_r1_seed0", real, True) == 2
    assert "nv_place_corners_r2.json is not drawn" in capsys.readouterr().out


# --- 2: the reader and the text ------------------------------------------------------------------
@pytest.mark.parametrize("text", [None, "draft", "other number"])
def test_2_no_reading_without_the_approved_text_with_the_same_numbers(real, capsys, text,
                                                                      monkeypatch):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None, seed0=40, seed1=40, seed2=40)
    save(real, w)
    f, n = real.root / nv_sets.PREREG, len(ledger(real))
    if text is None:
        f.unlink()
    elif text == "draft":
        f.write_text("# DRAFT\n" + approved())
    else:                                                  # (the reader's bar, not the text's)
        monkeypatch.setitem(ng.RULES["bars"]["unload"], "max", 100)
    if text != "other number":
        regit(real)
    rc, out = cli(capsys, "read", GATE)
    assert rc == 2 and "PASS" not in out and len(ledger(real)) == n


@pytest.mark.parametrize("k, verdict", [(10, PASS), (11, FAIL)])
def test_2_with_it_the_reading_is_recorded(real, capsys, k, verdict):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None, seed1=k)
    save(real, w)
    rc, out = cli(capsys, "read", GATE)
    assert rc == 0 and f"{GATE}: {verdict}" in out and ledger(real)[-1]["verdict"] == verdict


# --- 3: a code fix -------------------------------------------------------------------------------
def crash(w: World, name: str, arm: str, rows: int = 0, n_fail: int = 0, end: str = "crashed"):
    """The arm's job ended `end`, with `rows` episodes in its part file."""
    d = w.folder(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{arm}.part.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
        w.header(name, arm), *w.rows(name, arm, n_fail)[:rows])))
    w.job(w.facts.job(name, arm), end, 0.1)
    w.note(name, arm)


@pytest.mark.parametrize("last", ["finished", "crashed once, then finished", "stopped", "running",
                                  "crashed after its last episode"])
def test_3_no_fix_for_a_test_that_did_not_crash_and_stay_unfinished(real, capsys, last):
    """The review's case: 40 failures seen, not yet read, and the set run again."""
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    if last == "crashed once, then finished":
        crash(w, GATE, "seed0", 7)
    finish(w, GATE, None, seed0=40, seed1=40, seed2=40)
    if last == "crashed once, then finished":
        w.job(f"{GATE}/seed0", "done")
        w.note(GATE, "seed0")
    if last == "crashed after its last episode":
        (w.folder(GATE) / "seed2.json").unlink()
        w.job(f"{GATE}/seed2", "crashed")
        w.note(GATE, "seed2")
    if last == "stopped":
        (w.folder(GATE) / "seed2.json").unlink()
        w.job(f"{GATE}/seed2", "stopped_by_user")
        w.note(GATE, "seed2")
    if last == "running":
        w.start(f"{GATE}/seed2")
    save(real, w)
    n = len(ledger(real))
    rc, out = cli(capsys, "decide", f"code_fix {GATE}", "yes", "--words", "x")
    assert rc == 2 and len(ledger(real)) == n
    assert "still running" in out if last == "running" else "could not finish" in out


def test_3_a_crashed_test_is_fixed_and_what_it_left_is_kept(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    w.write(GATE, "seed0", w.rows(GATE, "seed0", 40))
    crash(w, GATE, "seed1", rows=100, n_fail=7)
    save(real, w)
    part = w.folder(GATE) / "seed1.part.jsonl"
    rc, out = cli(capsys, "decide", f"code_fix {GATE}", "yes", "--words", "fix it")
    assert rc == 0 and "40" not in out                     # (the counts are not shown)
    d = ledger(real)[-1]
    assert d["attempt"] == 1 and {a: (x["episodes"], x["failures"]) for a, x in
                                  d["earlier"].items()} == {"seed0": (565, 40), "seed1": (100, 7),
                                                            "seed2": (0, 0)}
    assert d["earlier"]["seed1"]["files"] == {part.name: ng.sha256(part)}
    assert "seed0.json" in d["earlier"]["seed0"]["files"]
    facts = ng.Facts(ledger(real))
    assert facts.attempt(GATE) == 2 and real.state(facts).steps == ["unload_r1_gate"]
    rc, _ = cli(capsys, "decide", f"code_fix {GATE}", "yes", "--words", "again")
    assert rc == 2                                         # (the new attempt did not crash)
    said = [x for ok, x in ng.always_reported(facts, real.runs) if "a fix replaced" in x]
    assert "'seed0': '40 of 565'" in said[0]


def test_3_a_real_run_shows_its_progress_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(nv_run, "episode", lambda rd, rig, d, k: {
        "i": d["i"], "success": d["i"] % 2 == 0, "failure": "not_held", "stage": "unload"})

    class Rig:
        def close(self):
            pass
    rd = ng.reading("continue_unload_r1")
    todo = nv_run.plan(rd, "seed0", None, 990000, 4)
    for outcomes in (False, True):
        said: list[str] = []
        nv_run.run_arm(rd, "seed0", todo, {"n": 4}, tmp_path / str(outcomes), Rig, said.append,
                       outcomes)
        assert len(said) == 4 and said[-1].startswith("seed0: 4 episodes")
        assert any("not_held" in x for x in said) is outcomes
    src = (ng.ROOT / "scripts" / "evaluate_nv.py").read_text()
    assert "outcomes=a.rehearsal" in src and src.count("failures of") == 1
    assert src.index("if a.rehearsal:\n        k = ") < src.index("failures of")


# --- 4: one place gate read, the other fixed -----------------------------------------------------
@pytest.mark.parametrize("fixed", [True, False])
def test_4_only_the_gate_still_to_run_is_held_to_its_commit(real, capsys, fixed):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE, "place_pool", "nv_place_r1",
              "continue_place_r1", "gate_place_normal_r1")
    crash(w, "gate_place_corners_r1", "seed0", 5)
    save(real, w)
    tl.pool(real, w, 1)                                    # (a new commit: the fix, or the pool's)
    if fixed:
        decide = ("decide", "code_fix gate_place_corners_r1", "yes", "--words", "x")
        assert cli(capsys, *decide)[0] == 0
    rc = L.start("place_r1_gates", real, True)
    out = capsys.readouterr().out
    if fixed:                                              # the normal gate stands, at the old one
        assert rc == 0, out
        assert "evaluate_nv.py gate_place_corners_r1" in out and "gate_place_normal" not in out
    else:                                                  # the same attempt never changes commit
        assert rc == 2 and "gate_place_corners_r1 was started at" in out
        assert "gate_place_normal_r1 was started at" not in out


# --- 5: the change the user names ----------------------------------------------------------------
def named(p, steps=4_000_000, env="configs/nv_unload_r2_named.yaml", **action) -> None:
    c = yaml.safe_load((p.root / "configs/nv_unload_r1_ppo.yaml").read_text())
    e = yaml.safe_load((p.root / "configs/nv_unload_r1.yaml").read_text())
    e["reward"]["time"] = 0.02                             # the one named change
    e["action"] |= action
    (p.root / ng.NAMED_R2[0]).write_text(yaml.safe_dump(
        c | {"env_config": env, "total_timesteps": steps}))
    (p.root / ng.NAMED_R2[1]).write_text(yaml.safe_dump(e))


def no_stall(p) -> World:
    w = world(p, "nv_unload_r1_seed0")
    finish(w, "continue_unload_r1", FAIL, seed0=6)
    assert w.state().about == "unload_round2"
    save(p, w)
    return w


def test_5_a_named_change_trains_on_its_own_configs_only(real, capsys):
    no_stall(real)
    decide = ("decide", "unload_round2", "yes", "--words", "the time cost doubled")
    n = len(ledger(real))
    assert cli(capsys, *decide)[0] == 2                    # nothing named yet
    named(real)
    assert cli(capsys, *decide)[0] == 2                    # not committed
    regit(real)
    named(real, env="configs/nv_unload_r2.yaml")
    regit(real)
    assert cli(capsys, *decide)[0] == 2                    # it would train the stall remedy
    assert len(ledger(real)) == n
    named(real)
    regit(real)
    assert cli(capsys, *decide)[0] == 0
    assert ledger(real)[-1]["configs"] == {c: ng.sha256(real.root / c) for c in ng.NAMED_R2}
    assert L.start("unload_r2_seed0", real, True) == 0     # the legitimate way
    out = capsys.readouterr().out
    assert "--config configs/nv_unload_r2_named_ppo.yaml" in out
    named(real, grip_above=0.1)                            # changed after the decision
    regit(real)
    assert L.start("unload_r2_seed0", real, True) == 2
    assert "not the files the user's decision names" in capsys.readouterr().out
    assert cli(capsys, *decide)[0] == 0                    # named again, before it trains
    assert L.start("unload_r2_seed0", real, True) == 0


@pytest.mark.parametrize("change, says", [({"grip_high": 0.02}, "grip rule"),
                                          ({"steps": 6_000_000}, "steps, not the text's")])
def test_5_the_named_change_moves_neither_the_rule_nor_the_steps(real, capsys, change, says):
    no_stall(real)
    named(real, **change)
    regit(real)
    assert cli(capsys, "decide", "unload_round2", "yes", "--words", "x")[0] == 0
    assert L.start("unload_r2_seed0", real, True) == 2 and says in capsys.readouterr().out


def test_5_after_a_stall_it_is_the_texts_own_change(real, capsys):
    w = world(real)
    w.train("nv_unload_r1_seed0", "stopped_2M")
    save(real, w)
    assert L.start("unload_r2_seed0", real, True) == 0
    assert "--config configs/nv_unload_r2_ppo.yaml" in capsys.readouterr().out


# --- 6: the configs ------------------------------------------------------------------------------
@pytest.mark.parametrize("name, old, new", [
    ("nv_unload_r1.yaml", "time: 0.01", "time: 0.02"),
    ("nv_unload_r2.yaml", "time: 0.01", "time: 0.02"),
    ("nv_place_r2_ppo.yaml", "total_timesteps: 1000000", "total_timesteps: 2000000"),
    ("nv_place_r1_ppo.yaml", "eval_episodes: 60", "eval_episodes: 61")])
def test_6_a_config_changed_after_the_approval_is_refused(real, capsys, name, old, new):
    f = real.root / "configs" / name
    assert f.read_text().count(old) == 1
    f.write_text(f.read_text().replace(old, new))
    regit(real)
    assert L.start("unload_r1_seed0", real, True) == 2
    assert f"not as committed with the approved text: configs/{name}" in capsys.readouterr().out


def test_6_other_commits_and_the_sets_lock_do_not_block(real):
    (real.root / "notes.txt").write_text("x")
    f = real.root / nv_sets.LOCK                           # (made after the approval)
    f.write_text("# drawn\n" + f.read_text())
    regit(real)
    assert L.start("unload_r1_seed0", real, True) == 0


def test_6_the_steps_are_the_texts_even_in_an_approved_config(real, capsys):
    f = real.root / "configs/nv_unload_r1_ppo.yaml"
    f.write_text(f.read_text().replace("total_timesteps: 4000000", "total_timesteps: 9000000"))
    c = tl.commit(real.root)
    (real.root / nv_sets.PREREG).write_text(approved() + "\n")
    c = tl.commit(real.root)                               # (approved together with it)
    real.go.write_text(f"prereg {c}\ncode {c}\n")
    assert L.start("unload_r1_seed0", real, True) == 2
    assert "9000000 steps, not the text's 4000000" in capsys.readouterr().out


# --- 7: results and the ledger -------------------------------------------------------------------
def test_7_results_edited_after_the_run_are_seen(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None, seed0=40, seed1=40, seed2=40)
    for a in ng.reading(GATE).arms:
        good = w.rows(GATE, a)
        w.edit(GATE, a, lambda d, good=good: d.update(rows=good), noted=False)
    r = w.read(GATE)
    assert r["verdict"] == INCOMPLETE and "not the ones its job left" in r["why"][0]


def test_7_a_total_time_is_its_stages(real):
    w = world(real, "nv_unload_r1", "nv_place_r1")
    finish(w, "chain_u1_p1", None)
    assert w.read("chain_u1_p1")["win"] is True
    w.edit("chain_u1_p1", "seed0", lambda d: [x.update(time_s=x["time_s"] - 3) for x in d["rows"]])
    r = w.read("chain_u1_p1")
    assert r["verdict"] == INCOMPLETE and "is not its stages'" in r["why"][0]


def test_7_a_drive_counts_in_the_time(real):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None)
    w.edit(GATE, "seed0", lambda d: [(x["present"].update(drive_s=1.25),
                                      x.update(time_s=round(x["time_s"] + 1.25, 3)))
                                     for x in d["rows"]])
    assert w.read(GATE)["verdict"] == PASS


def test_7_a_verdict_added_by_hand_is_refused(real, capsys):
    save(real, world(real, "nv_unload_r1", "continue_unload_r1"))
    raw = real.ledger.path.read_text().splitlines()[-1]
    with open(real.ledger.path, "a") as f:
        f.write(json.dumps({"n": json.loads(raw)["n"] + 1, "prev": ng._line_sha(raw), "at": "x",
                            "event": "reading", "reading": GATE, "attempt": 1, "verdict": PASS,
                            "stalled": False}) + "\n")
    with pytest.raises(ng.LedgerError, match="added by hand"):
        real.ledger.events()


@pytest.mark.parametrize("written", [True, False])
def test_7_a_machine_that_went_down_while_writing_a_line_is_no_forgery(real, monkeypatch, written):
    """Between the tip's announcement, the line and the tip's confirmation."""
    real.ledger.append("note", words="1")
    led, calls = real.ledger, []
    remember = ng.Ledger._remember

    def down(self, last, then):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        remember(self, last, then)
        if not written:
            raise KeyboardInterrupt
    monkeypatch.setattr(ng.Ledger, "_remember", down)
    with pytest.raises(KeyboardInterrupt):
        led.append("note", words="2")
    monkeypatch.setattr(ng.Ledger, "_remember", remember)
    assert [e.get("words") for e in ledger(real)] == [None, "1", *["2"] * written]
    led.append("note", words="3")
    assert ledger(real)[-1]["words"] == "3"


@pytest.mark.parametrize("how", ["bare", "gone", "changed", "model gone", "intact"])
def test_7_the_state_reads_every_verdict_again(real, capsys, how):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    if how == "bare":                                      # a PASS with nothing behind it
        shutil.rmtree(w.folder(GATE))
        w.events = [e for e in w.events if not str(e.get("job", "")).startswith(GATE)]
    elif how == "gone":
        (w.folder(GATE) / "seed1.json").unlink()
    elif how == "changed":
        w.edit(GATE, "seed1", lambda d: d["rows"][0].update(tester="TB"), noted=False)
    elif how == "model gone":
        (w.runs / "nv_unload_r1_seed1/final_model.zip").unlink()
    save(real, w)
    rc = L.start("place_pool", real, True)
    out = capsys.readouterr().out
    assert (rc == 0) if how == "intact" else (rc == 2 and "read again differ" in out)
    assert cli(capsys, "status")[0] == (0 if how == "intact" else 2)


def test_7_a_failure_cannot_be_turned_into_a_second_round_by_hand(real, capsys):
    """A FAIL line is checked too: its files say PASS."""
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    w.events[-1] |= {"verdict": FAIL, "stalled": True}
    save(real, w)
    assert L.start("unload_r2_seed0", real, True) == 2
    assert "read again differ in verdict, stalled" in capsys.readouterr().out


# --- 9: three seeds ------------------------------------------------------------------------------
@pytest.mark.parametrize("file, key", [("final_model.zip", "model_sha256"),
                                       ("final_vecnormalize.pkl", "vecnormalize_sha256")])
def test_9_one_model_under_two_seeds_is_no_reading(real, file, key):
    w = World(real.root)
    for s in ng.SEEDS:
        w.train(f"nv_unload_r1_seed{s}")
    shutil.copy(w.runs / "nv_unload_r1_seed0" / file, w.runs / "nv_unload_r1_seed2" / file)
    w.facts.last("nv_unload_r1_seed2")["end"]["models"] = ng.model_record(
        w.runs / "nv_unload_r1_seed2")
    finish(w, GATE, None)
    r = w.read(GATE)
    assert r["verdict"] == INCOMPLETE and r["why"] == [f"two seeds have one unload file ({key})"]


# --- 10: the sets, once training has started -----------------------------------------------------
def test_10_a_set_and_its_lock_replaced_together_are_seen(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    f, lock = real.root / "eval_sets/nv_unload_r1.json", real.root / nv_sets.LOCK
    save(real, w)
    assert L.start("unload_r1_gate", real, True) == 0      # as drawn
    d = make_set("unload", "r1")
    d["episodes"][0]["present_seed"] = 77
    f.write_text(json.dumps(d))
    y = yaml.safe_load(lock.read_text()) | {f.stem: hashlib.sha256(f.read_bytes()).hexdigest()}
    lock.write_text(yaml.safe_dump(y))
    regit(real)
    capsys.readouterr()
    assert L.start("unload_r1_gate", real, True) == 2
    assert "a set was replaced" in capsys.readouterr().out
    finish(w, GATE, None)
    r = w.read(GATE)
    assert r["verdict"] == INCOMPLETE and "a set was replaced" in r["why"][0]


# --- 11: crash notes -----------------------------------------------------------------------------
def test_11_killed_after_the_second_note_the_failure_is_recorded_without_a_third_try(tmp_path,
                                                                                     monkeypatch):
    tried = []

    def episode(rd, rig, d, k):
        tried.append(d["i"])
        return {"i": d["i"], "success": True, "failure": None, "stage": None, "time_s": 1.0}
    monkeypatch.setattr(nv_run, "episode", episode)

    class Rig:
        def close(self):
            pass
    rd, notes = ng.reading("continue_unload_r1"), tmp_path / "seed0.crashes.jsonl"
    nv_run.note_crash(notes, 1, RuntimeError("1"))
    nv_run.note_crash(notes, 1, RuntimeError("2"))         # (and the machine went down here)
    nv_run.note_crash(notes, 2, RuntimeError("once"))      # once is no failure
    todo = nv_run.plan(rd, "seed0", None, 990000, 4)
    rows = nv_run.run_arm(rd, "seed0", todo, {"n": 4}, tmp_path, Rig, lambda s: None)
    assert tried == [0, 2, 3] and [r["failure"] for r in rows] == [None, "crashed", None, None]
    assert ng.part_problems(tmp_path, "seed0", {"header": {"n": 4}, "rows": rows}) == []
    nv_run.note_crash(notes, 1, RuntimeError("3"))         # an older tool's third one
    assert ng.part_problems(tmp_path, "seed0", {"header": {"n": 4}, "rows": rows}) == []
    notes.write_text(json.dumps({"i": 1, "error": "x"}) + "\n")
    assert ng.part_problems(tmp_path, "seed0", {"header": {"n": 4}, "rows": rows})


# --- 12: the rule-off reading's hours ------------------------------------------------------------
def test_12_the_rule_off_reading_is_not_blocked_by_the_hours_nor_counted(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    w.job("other", "done", 90.0)
    save(real, w)
    n = real.state(ng.Facts(ledger(real)))
    assert n.result["headline"] == "Missed, out of time" and n.hours > 85
    assert L.start("unload_r1_ruleoff", real, True) == 0
    assert L.start("place_pool", real, True) == 2          # (nothing else gets through)
    f = w.facts
    w.job("ruleoff_unload_r1/rule_off_seed0", "done", 3.0)
    assert w.facts.hours(0.0) == f.hours(0.0) and w.facts.hours_apart(0.0) == 3.0
    n = w.state()
    assert n.hours_apart == 3.0 and "3.00 h of the rule-off" in CLI.show(n)


# --- 13: rehearsals ------------------------------------------------------------------------------
def test_13_a_rehearsal_never_runs_a_new_skills_own_training(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old, new = tmp_path / "cell_unload_r3b2_pilot_seed0", tmp_path / "nv_unload_r1_seed0"
    for d, env in ((old, "configs/cell_unload_r3b2.yaml"), (new, "configs/nv_unload_r1.yaml")):
        d.mkdir()
        (d / "config.yaml").write_text(yaml.safe_dump({"env_config": env}))
    link, copy = tmp_path / "innocent", tmp_path / "copy"
    os.symlink(new, link)
    shutil.copytree(new, copy)
    for d in (new, link, copy):
        assert ng.rehearsal_run_problem(f"run:{d}@final"), d
        assert EV.main(["continue_unload_r1", "--arm", "seed0", "--rehearsal", "--seed0", "990000",
                        "--n", "2", "--unload", f"run:{d}@final", "--out-dir",
                        str(tmp_path / "out")]) == 2
        assert "never runs a new skill" in capsys.readouterr().out
    for ok in (f"run:{old}@final", "script", None):
        assert ng.rehearsal_run_problem(ok) is None


# --- 14, 15: what goes to the user ---------------------------------------------------------------
def test_14_a_training_that_does_not_match_is_rerun_or_the_end(real, capsys):
    w = world(real)
    w.job("nv_unload_r1_seed0", "invalid", why="another seed")
    w.log("launch", sets_lock=ng.sha256(real.root / nv_sets.LOCK))
    save(real, w)
    about = "crash nv_unload_r1_seed0"
    rc, out = cli(capsys, "status")
    assert "never kept: yes reruns it from scratch, else stop" in out
    assert cli(capsys, "decide", about, "no", "--words", "keep it")[0] == 2
    assert L.start("unload_r1_seed0", real, True) == 2     # not before the decision
    assert cli(capsys, "decide", about, "yes", "--words", "again")[0] == 0
    assert L.start("unload_r1_seed0", real, True) == 0


def test_15_a_test_that_crashed_twice_waits_for_the_user(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    for launch, arms in ((7, ("seed0", "seed1")), (8, ("seed0",))):
        for a in arms:                                     # one restart took two arms: one crash
            w.log("start", job=f"{GATE}/{a}", commit=w.commit, t=0.0, launch=launch)
        for a in arms:
            w.end(f"{GATE}/{a}", "crashed", 0.1)
        assert w.state().do == ("start" if launch == 7 else "user")
    save(real, w)
    assert L.start("unload_r1_gate", real, True) == 2
    assert "crashed twice" in capsys.readouterr().out
    assert cli(capsys, "decide", f"crash {GATE}", "yes", "--words", "go on")[0] == 0
    assert L.start("unload_r1_gate", real, True) == 0
    assert cli(capsys, "decide", f"crash {GATE}", "yes", "--words", "once more")[0] == 2


def test_15_neither_gate_of_a_step_slips_past_it(real, capsys):
    """The other place gate still has jobs to run, and the launcher starts both together."""
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE, "place_pool", "nv_place_r1",
              "continue_place_r1")
    for _ in range(2):
        crash(w, "gate_place_corners_r1", "seed0", 5)
    n = w.state()
    assert (n.do, n.about) == ("user", "crash gate_place_corners_r1")
    save(real, w)
    assert L.start("place_r1_gates", real, True) == 2


def test_15_the_rule_off_reading_too(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    for _ in range(2):
        crash(w, "ruleoff_unload_r1", "rule_off_seed0", 5)
    save(real, w)
    assert L.start("unload_r1_ruleoff", real, True) == 2
    assert "crashed twice" in capsys.readouterr().out
    assert cli(capsys, "decide", "crash ruleoff_unload_r1", "yes", "--words", "go on")[0] == 0
    assert L.start("unload_r1_ruleoff", real, True) == 0


# --- the final output ----------------------------------------------------------------------------
def items(out: str) -> dict[str, bool]:
    return {x.split("] ", 1)[1]: "[present]" in x for x in out.splitlines() if "[present]" in x
            or "[MISSING]" in x}


def test_the_user_may_stop_even_when_a_file_is_broken(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    (w.folder(GATE) / "seed1.json").unlink()
    save(real, w)
    assert cli(capsys, "status")[0] == 2
    assert cli(capsys, "decide", "stop", "yes", "--words", "enough")[0] == 0
    assert ledger(real)[-1]["about"] == "stop"


def test_the_final_output_lists_what_is_always_reported(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE, "place_pool", "nv_place_r1",
              "continue_place_r1", "gate_place_normal_r1", "gate_place_corners_r1", "chain_u1_p1")
    save(real, w)
    rc, out = cli(capsys, "status")
    assert rc == 0 and ng.CLAIM in out
    assert "time: faster than the scripted chain under the same grip rule" in out
    got = items(out)

    def one(what: str) -> bool:
        return next(ok for x, ok in got.items() if x.startswith(what))
    for what in ("every gate and check per seed", "every change, crash", "grip requests",
                 "failures by stage beside the script's", "true against believed", "force p90",
                 "half-turned modules that failed: {'gate_place_corners_r1': {'seed0': '0 of 24'"):
        assert one(what), what
    assert not one("the unload with the rule switched off: ruleoff_unload_r1, not run")
    assert not one("the x/y inputs' spread at every checkpoint, nv_place_r1_seed2")
    assert "OWED: unload_r1_ruleoff" in out


def test_a_finished_rule_off_reading_is_present_in_it(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    finish(w, "ruleoff_unload_r1", ng.READ, rule_off_seed0=99)
    save(real, w)
    rc, out = cli(capsys, "report")
    assert rc == 0 and items(out)[
        "the unload with the rule switched off: ruleoff_unload_r1, failures "
        "{'rule_off_seed0': 99, 'rule_off_seed1': 0, 'rule_off_seed2': 0}"]
    assert not any(ok for x, ok in items(out).items() if x.startswith("half-turned"))


def test_a_reported_item_that_is_not_there_is_marked_missing(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    what = "true against believed offsets"

    def there() -> bool:
        return next(ok for ok, x in ng.always_reported(w.facts, w.runs) if x.startswith(what))
    assert there()
    arm = w.events[-1]["reported"]["seed1"]
    del arm["true_minus_believed_mm"]
    assert not there()
    arm["failures"] = arm["n"]                             # (no module was ever held)
    assert there()


def test_a_failed_row_keeps_its_time_and_the_reader_takes_it():
    rd = ng.reading("chain_u1_p1")
    from _nv_world import good_row
    r = fail(good_row(rd, {"i": 0}), "present", "not_seen")
    assert r["time_s"] == 8.0 and ng.row_problem(rd, r) is None


# --- the second look -----------------------------------------------------------------------------
def unreadable(w: World, name: str = GATE, n_fail: int = 0) -> None:
    """All arms finished, but the runner left out what the reader needs: a fault, no crash."""
    for arm in ng.reading(name).arms:
        rows = w.rows(name, arm, n_fail)
        rows[-1].pop("stats")
        w.write(name, arm, rows)


def go_on(p) -> World:
    """The world as the real ledger has it now, at HEAD; `add` puts what follows into the ledger."""
    w = World(p.root, commit=git(p.root, "rev-parse", "HEAD"))
    w.events = ledger(p)
    return w


def add(p, w: World) -> None:
    for e in w.events[len(ledger(p)):]:
        p.ledger.append(e["event"], **{"kind": "test", "boot": "", "born": "",
                                       **{k: v for k, v in e.items() if k not in ("n", "event")}})


FIX = ("decide", f"code_fix {GATE}", "yes", "--words", "the runner left out a field")


@pytest.mark.parametrize("k, verdict", [(0, PASS), (11, FAIL)])
def test_s1_a_finished_test_nobody_can_read_is_fixed_and_ends_in_a_verdict(real, capsys, k,
                                                                           verdict):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    unreadable(w, n_fail=7)
    save(real, w)
    assert INCOMPLETE in cli(capsys, "read", GATE)[1]
    rc, out = cli(capsys, *FIX)
    assert rc == 2 and "read INCOMPLETE twice" in out      # (once is not enough)
    assert INCOMPLETE in cli(capsys, "read", GATE)[1]
    assert f"code_fix {GATE}" in cli(capsys, "status")[1]
    assert cli(capsys, *FIX)[0] == 0
    d = ledger(real)[-1]
    assert [x["failures"] for x in d["earlier"].values()] == [7, 7, 7]
    assert cli(capsys, *FIX)[0] == 2                       # (the new attempt has not run)
    (real.root / "notes.txt").write_text("the fix")
    regit(real)
    assert L.start("unload_r1_gate", real, True) == 0
    w = go_on(real)
    finish(w, GATE, None, seed2=k)
    assert w.folder(GATE).name == f"{GATE}.fix2"
    add(real, w)
    rc, out = cli(capsys, "read", GATE)
    assert rc == 0 and f"{GATE}: {verdict}" in out
    assert cli(capsys, *FIX)[0] == 2
    if verdict == PASS:
        assert L.start("place_pool", real, True) == 0


@pytest.mark.parametrize("verdict, k", [(PASS, 0), (FAIL, 40)])
def test_s1_never_for_a_test_that_was_read(real, capsys, verdict, k):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None, seed0=k)
    bad = {"reading": GATE, "attempt": 1, "verdict": INCOMPLETE}
    w.log("reading", **bad)                                # (its inputs were wrong twice at first)
    w.log("reading", **bad)
    save(real, w)
    rc, out = cli(capsys, *FIX)
    assert rc == 2 and "can be read now" in out            # nor for one that could be
    cli(capsys, "decide", f"incomplete {GATE}", "yes", "--words", "the inputs are right again")
    assert f"{GATE}: {verdict}" in cli(capsys, "read", GATE)[1]
    rc, out = cli(capsys, *FIX)
    assert rc == 2 and f"it was read: {verdict}" in out.replace("was read", "it was read", 1)


def test_s1_nor_on_files_that_were_changed(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None, seed0=40)
    save(real, w)
    w.edit(GATE, "seed0", lambda d: d["rows"].pop(), noted=False)          # (made unreadable)
    for _ in range(2):
        assert INCOMPLETE in cli(capsys, "read", GATE)[1]
    rc, out = cli(capsys, *FIX)
    assert rc == 2 and "changed since its job ended" in out


@pytest.mark.parametrize("go", [False, True])
def test_s2_a_bar_changed_in_the_code_and_the_text_together(real, capsys, monkeypatch, go):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None, seed0=40)
    save(real, w)
    monkeypatch.setitem(ng.RULES["bars"]["unload"], "max", 100)
    f, row = real.root / nv_sets.PREREG, "| Unload, including the presentation | 565 | {} |"
    f.write_text(f.read_text().replace(row.format(10), row.format(100)))
    c = tl.commit(real.root)
    if go:
        real.go.write_text(f"prereg {c}\ncode {c}\n")
    rc, out = cli(capsys, "read", GATE)
    assert rc == 2 and "is not the text gate_unload_r1 was launched under" in out


def test_s2_other_commits_since_the_launch_do_not_matter(real, capsys):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    finish(w, GATE, None)
    save(real, w)
    (real.root / "notes.txt").write_text("x")
    regit(real)
    assert f"{GATE}: PASS" in cli(capsys, "read", GATE)[1]


class Killed(BaseException):
    pass


def run(p, w: World, arm: str, good: list[dict], stop_at: int | None = None) -> None:
    """The real runner on made-up episodes, `stop_at`: the machine goes down there."""
    rd, d = ng.reading(GATE), p.results / GATE

    class Rig:
        def close(self):
            pass

    def episode(rd, rig, d, k):
        if d["i"] == stop_at:
            raise Killed
        return good[d["i"]]
    old, nv_run.episode = nv_run.episode, episode
    eps = json.loads(ng.set_file(rd, p.root).read_text())["episodes"]
    try:
        nv_run.run_arm(rd, arm, nv_run.plan(rd, arm, eps), w.header(GATE, arm), d, Rig,
                       log=lambda s: None)
    except Killed:
        pass
    finally:
        nv_run.episode = old


def started(p, arm: str, launch: int) -> None:
    """A job whose machine is gone."""
    p.ledger.append("start", job=f"{GATE}/{arm}", step="unload_r1_gate", kind="test", config=None,
                    launch=launch, commit=git(p.root, "rev-parse", "HEAD"), pid=1, born="0",
                    boot="another", t=time.time() - 60, log="")


def last_launch(p) -> int:
    return [e["n"] for e in ledger(p) if e["event"] == "launch"][-1]


def runner_says(p, arm: str) -> list[str]:
    """What the runner itself refuses once the launcher has noted a start."""
    facts, head = ng.Facts(ledger(p)), git(p.root, "rev-parse", "HEAD")
    return EV.real_problems(ng.reading(GATE), arm, head, {"commit": head, "changed_code": []},
                            facts, nv_sets.text_at_head(p.root), p.results)


@pytest.mark.parametrize("changed", ["part", "notes", None])
def test_s3_a_restart_in_the_middle_resumes_unless_a_file_was_changed(real, capsys, changed):
    """One arm finished but not noted, one half done, one not started; then on to the verdict."""
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    save(real, w)
    launch = last_launch(real)
    good = {a: w.rows(GATE, a, 40 if a == "seed1" and changed else 0)
            for a in ng.reading(GATE).arms}
    started(real, "seed0", launch)
    started(real, "seed1", launch)
    run(real, w, "seed0", good["seed0"])
    run(real, w, "seed1", good["seed1"], stop_at=300)
    part = real.results / GATE / "seed1.part.jsonl"
    with open(part, "a") as f:
        f.write('{"i": 300, "succ')                        # (cut off in the middle of a row)
    L.current_facts(real, write=True)                      # the next command notes both ends
    ends = {e["job"]: e for e in ledger(real) if e["event"] == "end"}
    assert ends[f"{GATE}/seed0"]["outcome"] == "done"
    assert ends[f"{GATE}/seed1"]["outcome"] == "crashed" and ends[f"{GATE}/seed1"]["files"] == {
        part.name: ng.sha256(part)}
    if changed == "part":                                  # 40 failures edited away
        part.write_text("".join(json.dumps(x) + "\n" for x in (
            w.header(GATE, "seed1"), *w.rows(GATE, "seed1")[:300])))
    elif changed == "notes":
        (part.parent / "seed1.crashes.jsonl").write_text('{"i": 300, "error": "x"}\n')
    capsys.readouterr()
    rc = L.start("unload_r1_gate", real, True)
    out = capsys.readouterr().out
    started(real, "seed1", launch)
    if changed:
        assert rc == 2 and "changed since its job ended" in out
        assert any("changed since its job ended" in x for x in runner_says(real, "seed1"))
        return
    assert rc == 0, out
    assert runner_says(real, "seed1") == []
    started(real, "seed2", launch)
    for a in ("seed1", "seed2"):
        run(real, w, a, good[a])
    L.current_facts(real, write=True)
    assert f"{GATE}: PASS" in cli(capsys, "read", GATE)[1]


@pytest.mark.parametrize("edited", [True, False])
def test_s3_a_finished_file_is_rebuilt_only_from_its_own_part(real, capsys, edited):
    w = world(real, "nv_unload_r1", "continue_unload_r1")
    save(real, w)
    launch, bad = last_launch(real), w.rows(GATE, "seed0", 40)
    for a in ng.reading(GATE).arms:
        started(real, a, launch)
        run(real, w, a, bad)
    L.current_facts(real, write=True)
    done = real.results / GATE / "seed0.json"
    was = done.read_bytes()
    done.unlink()                                          # lost, or on purpose
    if edited:
        done.with_name("seed0.part.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
            w.header(GATE, "seed0"), *w.rows(GATE, "seed0"))))
    assert INCOMPLETE in cli(capsys, "read", GATE)[1]      # (then it may be finished again)
    assert L.start("unload_r1_gate", real, True) == (2 if edited else 0)
    started(real, "seed0", launch)
    assert bool(runner_says(real, "seed0")) is edited
    if not edited:
        run(real, w, "seed0", bad)
        L.current_facts(real, write=True)
        assert done.read_bytes() == was
        assert f"{GATE}: FAIL" in cli(capsys, "read", GATE)[1]


@pytest.mark.parametrize("edited", [True, False])
def test_s4_the_places_hand_offs_are_the_ones_their_builder_left(real, capsys, edited):
    w = world(real, "nv_unload_r1", "continue_unload_r1", GATE)
    save(real, w)
    tl.pool(real, w, 1)
    if edited:
        tl.pool(real, w, 1, noted=False, handoffs=[1])
    assert L.start("place_r1_seed0", real, True) == (2 if edited else 0)
    assert ("not the file its builder left" in capsys.readouterr().out) is edited


def test_s4_the_builders_end_carries_the_hash_even_if_nobody_saw_it(real):
    save(real, world(real, "nv_unload_r1", "continue_unload_r1", GATE))
    real.ledger.append("start", job="place_pool", step="place_pool", kind="pool", launch=0,
                       config=None, commit="c", pid=1, born="0", boot="another", t=time.time())
    f = real.root / L.POOL_FILE
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    e = L.current_facts(real, write=True).last("place_pool")["end"]
    assert (e["outcome"], e["files"]) == ("done", {f.name: ng.sha256(f)})


@pytest.mark.parametrize("first", [True, False])
def test_s5_a_cut_off_last_line_says_what_to_do_and_that_works(real, capsys, monkeypatch, first):
    """The machine goes down inside the write: the tip knows of the line, half of it is there."""
    led = real.ledger
    if not first:
        save(real, world(real, "nv_unload_r1_seed0"))
    n, remember, calls = len(led.events()) if not first else 0, ng.Ledger._remember, []

    def down(self, last, then):
        calls.append(1)
        if len(calls) == 2:
            raise Killed
        remember(self, last, then)
    monkeypatch.setattr(ng.Ledger, "_remember", down)
    with pytest.raises(Killed):
        led.append("note", words="x")
    monkeypatch.setattr(ng.Ledger, "_remember", remember)
    raw = led.path.read_bytes()
    led.path.write_bytes(raw[:-20])
    ways = (lambda: CLI.main(["status"]),
            lambda: CLI.main(["decide", "stop", "yes", "--words", "x"]),
            lambda: L.start("unload_r1_seed0", real, True))
    for way in ways:
        capsys.readouterr()
        assert way() == 2
        out = capsys.readouterr().out
        assert f"line {n + 1}, is cut off" in out and "Remove that one partial line by hand" in out
    raw = led.path.read_bytes()
    led.path.write_bytes(raw[:raw.rfind(b"\n") + 1])       # what the message says
    assert len(led.events()) == n
    assert CLI.main(["decide", "stop", "yes", "--words", "x"]) == 0
    assert ledger(real)[-1]["about"] == "stop"


def test_s5_a_whole_line_taken_away_is_still_refused(real, capsys):
    save(real, world(real, "nv_unload_r1_seed0"))
    lines = real.ledger.path.read_text().splitlines(keepends=True)
    real.ledger.path.write_text("".join(lines[:-1]))
    assert cli(capsys, "status")[0] == 2


def test_the_new_jobs_are_counted_by_v44s_own_patterns():
    """src/polypanda/training/v44_jobs.py is pinned (tests/test_v44_code5.py): the names fit it."""
    from polypanda.training import v44_jobs
    for x in ("evaluate_nv.py gate_unload_r1", "make_nv_place_pool.py --round 1", "train.py"):
        cmd = f"/x/polypanda/.venv/bin/python -u scripts/{x}"
        assert len(v44_jobs.jobs([v44_jobs.Proc(9, 1, cmd, "/x/polypanda")])) == 1, x
