"""The next version's reader (polypanda.evaluation.nv_gates) on made-up files: its numbers against
the text, every way a file can be wrong (never a PASS), the bars, the 2M stop, the ledger and the
command line. Section 4's order is tests/test_nv_order.py."""

from __future__ import annotations

import json

import pytest
from _nv_world import (
    COMMIT,
    DRAFT,
    ROOT,
    SEEDS_MOD,
    World,
    approved,
    fail,
    ng,
    script,
    write_sets,
)

PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"


# --- the text ------------------------------------------------------------------------------------
def test_the_reader_has_the_texts_numbers():
    assert ng.text_problems(DRAFT) == [] == ng.text_problems(approved())


@pytest.mark.parametrize("old, new", [
    ("Continue check: 200 fresh", "Continue check: 100 fresh"),
    ("**[A]** | at most 5 failures | 3", "**[A]** | at most 6 failures | 3"),
    ("fails at most 5 of 200", "fails at most 5 of 300"),
    ("up to 300 a seed", "up to 400 a seed"),
    ("including the presentation | 565 | 10 |", "including the presentation | 565 | 11 |"),
    ("(scripted) | 565 | 10 |", "(scripted) | 600 | 10 |"),
    ("| 435 | 14, of which at most 2 half", "| 435 | 15, of which at most 2 half"),
    ("at most 2 half-turned", "at most 3 half-turned"), ("(411) and", "(410) and"),
    ("| Full chain | 600 | 21 |", "| Full chain | 600 | 22 |"),
    ("at least 0.5 s shorter", "at least 0.2 s shorter"), ("15 s limit", "20 s limit"),
    ("contact over 50 N", "contact over 60 N"), ("seed 0: 4M steps", "seed 0: 3M steps"),
    ("place:** 1M steps", "place:** 2M steps"), ("at 1.9M **and** 2.0M", "at 1.8M **and** 2.0M"),
    ("fewer than 45 of 60", "fewer than 40 of 60"), ("are at most 85.", "are at most 90."),
    ("takes over 8 h", "takes over 9 h"),
    ("first 200 episodes of its", "first 100 episodes of its"),
    ("At most two jobs", "At most three jobs"), ("At most two rounds", "At most three rounds"),
    ("at least half the failures", "at least a third of the failures"),
    ("| Week 1 | 2 ", "| Week 1 | 3 "), ("three seeds at 5.5", "three seeds at 6"),
    ("gate 1 | 17.5", "gate 2 | 17.5"), ("chain 4 **[J]** | 7", "chain 5 **[J]** | 7"),
    ("three seeds at 5.7", "three seeds at 6.7"), ("check 0.5 |", "check 1.5 |"),
    ("−1.5 to −0.8 mm **[W1]**", "−2.2 to −1.0 mm **[W1]**"),
    ("−2.2 to 0 mm |", "−2.2 to 1 mm |"), ("| ±1 mm | ±1 mm |", "| ±1 mm | ±2 mm |"),
    ("±1.5° | ±2°", "±1.5° | ±3°"), ("at most 15 mm/s", "at most 25 mm/s"),
    ("for 12 steps", "for 10 steps"), ("**Result, 2026-12-25: it does not stand.**", "It stands."),
    ("under the same grip rule\" |", "\" |"), ("more than 15.0 s is", "more than 16.0 s is"),
    ("A test that has crashed twice", "A test that has crashed ten times"),
    ("are off centre. The camera", "are bad. The camera")])
def test_a_text_with_another_number_is_seen(old, new):
    assert DRAFT.count(old) >= 1
    assert ng.text_problems(DRAFT.replace(old, new))


def test_section_9_adds_up():
    c = ng.RULES["charge"]

    def total(*steps):
        return sum(ng.step(s).charge for s in steps)
    unload = total("unload_r1_seed0", "unload_r1_check", "unload_r1_seeds12", "unload_r1_gate")
    place = total("place_r1_seed0", "place_r1_check", "place_r1_seeds12")
    assert unload == 17.5 and place == pytest.approx(17.5, abs=0.11)       # (the text rounds 17.6)
    assert total("place_r1_gates", "chain_u1_p1") == 7
    assert c["week1"] + unload + 7 == 26.5
    assert c["week1"] + 2 * unload + 2 * place + 2 * 3 + 4 == pytest.approx(82, abs=0.3)


@pytest.mark.parametrize("k, n, lo, hi", [(0, 10, 0.0, 0.30850), (10, 10, 0.69150, 1.0),
                                          (5, 300, 0.0054, 0.0385)])
def test_exact_interval(k, n, lo, hi):
    assert ng.interval(k, n) == pytest.approx((lo, hi), abs=6e-5)


def test_seed_s_is_always_paired_with_seed_s():
    for name in ("step5_r2", "chain_u1_p2", "chain_u2_pv42", "gate_unload_r1"):
        rd = ng.reading(name)
        for arm in rd.arms:
            assert {r[-1] for r in rd.runs(arm).values()} <= {arm[-1]}
    assert ng.reading("chain_u2_p1").runs("seed1") == {"unload": "nv_unload_r2_seed1",
                                                       "place": "nv_place_r1_seed1"}
    assert ng.reading("step5_r2").runs("seed2") == {"unload": "nv_unload_r2_seed2",
                                                    "place": "cell_place_r2_seed2"}
    assert ng.reading("chain_u1_p1").runs("script") == {}


# --- bars, on files ------------------------------------------------------------------------------
@pytest.fixture
def lock_ok(monkeypatch):
    """v4.2's place files are its locked ones."""
    from polypanda.evaluation import v44_place
    monkeypatch.setattr(v44_place, "v42_lock_problems", lambda *a, **k: [])


NAMES = {"continue_unload_r1": [], "continue_place_r2": [], "step5_r1": [],
         "gate_unload_r1": [("unload", "r1")], "gate_place_normal_r2": [("place_normal", "r2")],
         "gate_place_corners_r1": [("place_corners", "r1")], "chain_u1_p1": [("chain", "r1")],
         "ruleoff_unload_r1": [("unload", "r1")]}


def world(tmp_path, name: str, **fails) -> World:
    """A complete reading, `fails[arm]` failures in an arm."""
    w = World(tmp_path, NAMES[name])
    rd = ng.reading(name)
    for run in sorted({r for a in rd.arms for r in rd.runs(a).values()}):
        w.train(run)
    for arm in rd.arms:
        w.write(name, arm, w.rows(name, arm, fails.get(arm, 0), 13.0 if arm == "script" else 12.0))
    return w


@pytest.mark.parametrize("name", NAMES)
def test_the_bar_is_where_the_text_puts_it(name, tmp_path, lock_ok):
    rd = ng.reading(name)
    if rd.kind == "rule_off":
        assert world(tmp_path, name, rule_off_seed0=100).read(name)["verdict"] == ng.READ
        return
    b, arms = ng.RULES["bars"][rd.kind], [a for a in rd.arms if a != "script"]
    r = world(tmp_path / "a", name, **dict.fromkeys(arms, b["max"])).read(name)
    assert (r["verdict"], r["why"]) == (PASS, [])
    assert r["failures"] == {**dict.fromkeys(arms, b["max"]),
                             **({"script": 0} if rd.kind == "chain" else {})}
    last = arms[-1]                                        # one seed, one failure too many
    r = world(tmp_path / "b", name, **{last: b["max"] + 1}).read(name)
    assert r["verdict"] == FAIL and r["why"] == [
        f"{last}: {b['max'] + 1} failures of {b['n']}, at most {b['max']}"]


@pytest.mark.parametrize("k, verdict", [(2, PASS), (3, FAIL)])
def test_half_turned_modules_have_their_own_limit(k, verdict, tmp_path, lock_ok):
    name = "gate_place_corners_r1"
    w = world(tmp_path, name)
    w.write(name, "seed1", [fail(r) if r["i"] >= 435 - k else r for r in w.rows(name, "seed1")])
    r = w.read(name)
    assert r["verdict"] == verdict and r["half_turned_failed"]["seed1"] == f"{k} of 24"


def test_a_script_that_fails_more_has_no_bar(tmp_path):
    r = world(tmp_path, "chain_u1_p1", script=200).read("chain_u1_p1")
    assert r["verdict"] == PASS and r["against_script"]["seed0"]["only_script_failed"] == 200


@pytest.mark.parametrize("script_s, win", [(12.6, True), (12.5, True), (12.4, False),
                                           (11.0, False)])
def test_the_time_win_needs_half_a_second(script_s, win, tmp_path):
    w = world(tmp_path, "chain_u1_p1")
    w.write("chain_u1_p1", "script", w.rows("chain_u1_p1", "script", 0, script_s))
    r = w.read("chain_u1_p1")
    assert r["verdict"] == PASS and r["win"] is win


def test_the_time_win_needs_every_seed_and_its_interval():
    a = [{"i": i, "success": True, "time_s": 10.0} for i in range(600)]
    b = [{"i": i, "success": True, "time_s": 10.6} for i in range(600)]
    assert ng.against_script(a, b)["win"]
    wide = [{**x, "time_s": 10.6 if x["i"] % 100 < 51 else 5.0} for x in b]
    v = ng.against_script(a, wide)                         # median over 0.5 s, interval across 0
    assert v["paired_time"]["median_s"] <= -0.5 < 0 < v["paired_time"]["ci95_s"][1]
    assert not v["win"]
    rows = {"seed0": a, "seed1": b, "seed2": a, "script": b}
    rd = ng.reading("chain_u1_p1")
    assert ng.judge(rd, rows)["win"] is False
    assert ng.judge(rd, {**rows, "seed1": a})["win"] is True


@pytest.mark.parametrize("held, other, stalled", [(6, 6, True), (5, 6, False), (11, 0, True),
                                                  (0, 11, False)])
def test_a_stall_is_half_the_failures_not_held(held, other, stalled, tmp_path):
    name = "gate_unload_r1"
    w = world(tmp_path, name)
    w.write(name, "seed0", [fail(r, "unload", "not_held") if r["i"] < held else
                            fail(r, "unload", "damage") if r["i"] < held + other else r
                            for r in w.rows(name, "seed0")])
    r = w.read(name)
    assert (r["verdict"], r["stalled"], r["not_held"]) == (FAIL, stalled, held)


def test_step_5_counts_only_the_presented(tmp_path, lock_ok):
    name = "step5_r1"
    w = world(tmp_path, name)
    lo = SEEDS_MOD.STEP5[1][0]
    more = w.rows(name, "seed1")
    more += [{**more[0], "i": i, "reset_seed": lo + i, "present_seed": lo + i + 500000,
              "episode_sha": f"x{i}"} for i in range(200, 300)]

    def not_presented(k):
        return [{**fail(r, "present", "not_seen"), "counted": False} if r["i"] < k else r
                for r in more]
    w.write(name, "seed1", not_presented(100))
    r = w.read(name)
    assert (r["verdict"], r["failures"]["seed1"], r["reported"]["seed1"]["tried"]) == (PASS, 0, 300)
    w.write(name, "seed1", not_presented(101))
    r = w.read(name)
    assert r["verdict"] == INCOMPLETE and "199 hand-offs presented of 300" in r["why"][0]
    w.write(name, "seed1", more[:201])
    assert "did not stop" in w.read(name)["why"][0]


# --- nothing wrong is ever a PASS ----------------------------------------------------------------
def _row(k, **kw):
    return lambda d: d["rows"][k].update(kw)


def _head(**kw):
    return lambda d: d["header"].update(kw)


def _swap(d):
    d["rows"][3], d["rows"][4] = d["rows"][4], d["rows"][3]


TAMPER = {
    "a missing row": lambda d: d["rows"].pop(),
    "a missing row in the middle": lambda d: d["rows"].pop(7),
    "a duplicate": lambda d: d["rows"].__setitem__(7, d["rows"][6]),
    "a duplicate under another number": lambda d: d["rows"].__setitem__(7, {**d["rows"][6],
                                                                            "i": 7}),
    "one row too many": lambda d: d["rows"].append({**d["rows"][0], "i": len(d["rows"])}),
    "rows out of order": _swap,
    "another episode": _row(5, episode_sha="0" * 16),
    "a number as text": _row(5, i="5"),
    "true for 1": _row(1, i=True),
    "success as text": _row(5, success="True"),
    "a failure called a success": lambda d: d["rows"][5].update(success=True, failure="damage"),
    "a success without its stage": lambda d: d["rows"][5].pop("unload"),
    "a stage that contradicts its row": lambda d: d["rows"][5]["unload"].update(success=False),
    "a success over 50 N": lambda d: d["rows"][5]["unload"].update(peak_force=50.1),
    "a success over 15 s": lambda d: (d["rows"][5]["unload"].update(time_s=15.05), d["rows"][
        5].update(time_s=15.05 + d["rows"][5]["present"]["time_s"])),
    "a total time that is not its stages'": _row(5, time_s=9.0),
    "a success with no force": lambda d: d["rows"][5]["unload"].update(peak_force=None),
    "no time": _row(5, time_s=None),
    "no grip counts": _row(5, stats=None),
    "a crash that was not noted": lambda d: d["rows"][5].update(success=False, failure="crashed",
                                                                stage=None),
    "a rehearsal": _head(rehearsal=True),
    "no word on rehearsal": lambda d: d["header"].pop("rehearsal"),
    "a stand-in": _head(stand_in=True), "another commit": _head(git="b" * 40),
    "no commit": _head(git=None), "changed code": _head(changed_code=["src/x.py"]),
    "unknown code": _head(changed_code=None), "another set": _head(set="nv_unload_r2"),
    "another set digest": _head(set_sha256="0" * 64), "another arm": _head(arm="seed0"),
    "another round": _head(round=2), "another reading": _head(reading="gate_unload_r2"),
    "another size": _head(n=564), "another attempt": _head(attempt=2),
    "another judge": _head(judge="proxy"), "a grip rule off": _head(grip_rule=None),
    "another grip rule": lambda d: d["header"]["grip_rule"].update(grip_high=0.02),
    "seeds beside a set": _head(seeds=[1, 2]),
    "another model": lambda d: d["header"]["models"]["unload"].update(model_sha256="0" * 64),
    "another seed's model": lambda d: d["header"]["models"]["unload"].update(
        run="nv_unload_r1_seed0"),
    "no models": _head(models={}),
}


@pytest.mark.parametrize("what", TAMPER)
def test_a_wrong_file_is_incomplete(what, tmp_path):
    name = "gate_unload_r1"
    w = world(tmp_path, name)
    assert w.read(name)["verdict"] == PASS
    w.edit(name, "seed1", TAMPER[what])
    r = w.read(name)
    assert r["verdict"] == INCOMPLETE and all(x.startswith("seed1: ") for x in r["why"])


@pytest.mark.parametrize("name, what", [
    ("continue_unload_r1", _head(seeds=[812200, 812399])),
    ("continue_unload_r1", _row(5, reset_seed=812199)),
    ("continue_unload_r1", _row(5, present_seed=1)),
    ("continue_unload_r1", _row(5, episode_sha="seed00")),
    ("continue_unload_r1", _row(5, episode_sha=None)),
    ("continue_place_r2", _head(seeds=[812400, 812599])),
    ("step5_r1", _row(5, counted=False)), ("step5_r1", lambda d: d["rows"].pop()),
    ("step5_r1", _row(5, reset_seed=813300)),
    ("gate_place_corners_r1", _row(434, group="corner")),
    ("gate_place_corners_r1", _head(round=2)),
    ("ruleoff_unload_r1", _head(grip_rule=dict(ng.GRIP_RULE)))])
def test_a_wrong_seed_or_group_is_incomplete(name, what, tmp_path, lock_ok):
    w = world(tmp_path, name)
    w.edit(name, ng.reading(name).arms[0], what)
    assert w.read(name)["verdict"] == INCOMPLETE


def test_files_that_are_not_there_or_not_whole(tmp_path):
    name = "gate_unload_r1"
    w = world(tmp_path, name)
    d, f = w.folder(name), w.folder(name) / "seed2.json"
    good = f.read_text()

    def passes(text) -> bool:
        f.write_text(text)
        w.note(name, "seed2")
        return w.read(name)["verdict"] == PASS
    assert passes(good)
    assert not passes(good[:-20])
    assert not passes("[]")
    assert not passes('{"header": {}, "rows": [1]}')
    assert not passes(good.replace('"peak_force": 9.0', '"peak_force": NaN', 1))
    f.unlink()
    assert w.read(name)["why"] == ["seed2: not finished, or unreadable (FileNotFoundError)"]
    assert passes(good)
    part = d / "seed2.part.jsonl"
    whole = part.read_text()
    part.write_text(whole.replace('"success": true', '"success": false', 1))   # (they differ)
    w.note(name, "seed2")
    assert w.read(name)["why"] == ["seed2: it is not what its part file holds"]
    part.write_text(whole)
    w.note(name, "seed2")
    (d / "seed3.json").write_text(good)
    assert "not a file of this reading" in w.read(name)["why"][0]


def test_seeds_run_at_two_commits_are_incomplete(tmp_path):
    name = "gate_unload_r1"
    w = world(tmp_path, name)
    w.job(f"{name}/seed2", "done", commit="b" * 40)
    w.note(name, "seed2")
    assert "2 commits" in w.read(name)["why"][0]


def test_the_set_must_be_the_drawn_one(tmp_path):
    name = "gate_unload_r1"
    w = world(tmp_path, name)
    p = ng.set_file(ng.reading(name), tmp_path)
    good = p.read_text()
    p.write_text(good + " ")
    assert w.read(name)["verdict"] == INCOMPLETE
    p.write_text(good)
    (tmp_path / "configs/nv_sets_lock.yaml").write_text("{}")
    assert w.read(name)["verdict"] == INCOMPLETE
    write_sets(tmp_path, [("unload", "r1")])
    assert w.read(name)["verdict"] == PASS
    p.unlink()
    assert w.read(name)["verdict"] == INCOMPLETE


def test_the_model_must_be_the_one_trained_and_tested(tmp_path):
    name = "gate_unload_r1"
    w = world(tmp_path, name)
    f = w.runs / "nv_unload_r1_seed1" / "final_model.zip"
    good = f.read_text()
    f.write_text("another")                                # changed after the test
    assert w.read(name)["verdict"] == INCOMPLETE
    w.edit(name, "seed1", lambda d: d["header"]["models"].update(
        unload=ng.model_record(f.parent)))                 # tested, but not what was trained
    r = w.read(name)
    assert r["verdict"] == INCOMPLETE and "its training left" in r["why"][0]
    f.write_text(good)
    f.with_name("final_vecnormalize.pkl").unlink()
    assert w.read(name)["verdict"] == INCOMPLETE


def test_v42s_place_must_be_the_locked_one(tmp_path):
    name = "step5_r1"                                      # (no lock_ok: the files are made up)
    r = world(tmp_path, name).read(name)
    assert r["verdict"] == INCOMPLETE and "v4.2 lock's" in r["why"][0]


def test_a_reading_on_v42s_sets_is_never_a_pass(tmp_path, lock_ok):
    """They are not drawn: section 4."""
    w = World(tmp_path, [("place_normal", "r1")])
    w.train("nv_unload_r1_seed0")
    w.verdict("gate_place_normal_v42", PASS)
    r = w.read("gate_place_normal_v42")
    assert r["verdict"] == INCOMPLETE and "nv_place_normal_v42.json" in r["why"][0]


def test_a_crashed_episode_counts_when_it_raised_twice(tmp_path):
    name = "continue_unload_r1"
    w = world(tmp_path, name)
    rows = w.rows(name, "seed0")
    rows[4] = {k: rows[4][k] for k in ("i", "reset_seed", "present_seed")} | {
        "episode_sha": None, "success": False, "failure": "crashed", "stage": None, "time_s": None}
    w.write(name, "seed0", rows, crashes=(4,))
    assert w.read(name)["verdict"] == INCOMPLETE
    w.write(name, "seed0", rows, crashes=(4, 4))
    r = w.read(name)
    assert (r["verdict"], r["failures"], len(r["crashes"]["seed0"])) == (PASS, {"seed0": 1}, 2)


# --- the ledger ----------------------------------------------------------------------------------
def test_the_ledger_only_grows(tmp_path):
    led = ng.Ledger(tmp_path / "l.jsonl", tmp_path / "tip.json")
    before = ""
    for k in range(4):
        led.append("note", words=str(k))
        text = led.path.read_text()
        assert text.startswith(before) and len(text) > len(before)
        before = text
    ev = led.events()
    assert [e["event"] for e in ev] == ["opened", *["note"] * 4] and ev[0]["rehearsal"] is False
    with pytest.raises(ng.LedgerError, match="not a rehearsal"):
        ng.Ledger(led.path, rehearsal=True).events()


@pytest.mark.parametrize("change", [
    lambda x: x[:2] + x[3:], lambda x: x[1:], lambda x: x[:-1], lambda x: [*x, x[-1]],
    lambda x: [x[0], x[2], x[1], *x[3:]], lambda x: [*x[:3], x[3].replace("w3", "wx"), *x[4:]],
    lambda x: [*x, '{"event": "note"}'], lambda x: [*x, json.dumps(
        {"n": len(x), "prev": ng._line_sha(x[-1]), "event": "note", "words": "by hand"})],
    lambda x: [*x[:-1], x[-1][:-4]], lambda x: []])
def test_a_changed_ledger_is_refused(change, tmp_path):
    led = ng.Ledger(tmp_path / "l.jsonl", tmp_path / "tip.json")
    for k in range(1, 5):
        led.append("note", words=f"w{k}")
    led.path.write_text("".join(x + "\n" for x in change(led.path.read_text().splitlines())))
    for f in (led.events, lambda: led.append("note", words="more")):
        with pytest.raises(ng.LedgerError):
            f()


def test_a_lost_cut_or_second_ledger_is_refused(tmp_path):
    led = ng.Ledger(tmp_path / "l.jsonl", tmp_path / "tip.json")
    led.append("note", words="x")
    other = ng.Ledger(tmp_path / "other.jsonl", tmp_path / "tip.json")
    other.path.write_text(led.path.read_text())
    with pytest.raises(ng.LedgerError, match="another ledger"):
        other.events()
    led.path.write_text(led.path.read_text()[:-1])
    with pytest.raises(ng.LedgerError, match="cut off"):
        led.events()
    led.path.unlink()
    with pytest.raises(ng.LedgerError, match="missing"):
        led.append("note", words="y")


# --- training ------------------------------------------------------------------------------------
def made_run(d, passed=(50, 50), n=60, steps=4_000_000, final=True, asked=None, **meta):
    import numpy as np
    import yaml
    (d / "eval").mkdir(parents=True)
    ok = np.zeros((2, n), dtype=bool)
    for k, p in enumerate(passed):
        ok[k, :p] = True
    np.savez(d / "eval" / "evaluations.npz", timesteps=np.array([1_900_000, 2_000_000]),
             results=np.zeros((2, n)), ep_lengths=np.zeros((2, n)), successes=ok)
    for f in ("final_model.zip", "final_vecnormalize.pkl") if final else ():
        (d / f).write_text("x")
    (d / "env_config.yaml").write_text("{}")
    (d / "config.yaml").write_text(yaml.safe_dump({
        "total_timesteps": asked or steps, "n_envs": 4, "ppo": {"n_steps": 1024}}))
    m = {"seed": 1, "total_timesteps": steps, "git": {"commit": COMMIT, "dirty": False}, **meta}
    (d / "metadata.yaml").write_text(yaml.safe_dump(m))
    return d


@pytest.mark.parametrize("passed, outcome", [
    ((44, 44), "stopped_2M"), ((44, 45), "finished"), ((45, 44), "finished"),
    ((45, 45), "finished"), ((0, 60), "finished")])
def test_the_2m_stop_needs_both_validations(tmp_path, passed, outcome):
    assert ng.training_result(made_run(tmp_path / "r", passed), "unload", 1,
                              COMMIT)["outcome"] == outcome


def test_the_2m_stop_is_the_unloads_only(tmp_path):
    d = made_run(tmp_path / "r", (0, 0), steps=1_000_000)
    assert ng.training_result(d, "place", 1, COMMIT)["outcome"] == "finished"


@pytest.mark.parametrize("kw", [
    {"steps": 3_999_999}, {"steps": 9_000_000}, {"steps": 4_000_000, "asked": 9_000_000},
    {"steps": 4_004_096, "asked": 4_000_000}, {"seed": 0},
    {"git": {"commit": "b" * 40, "dirty": False}},
    {"git": {"commit": COMMIT, "dirty": True}}, {"init_from": {"run": "x"}}, {"n": 50},
    {"final": False}])
def test_a_run_that_is_not_the_texts_is_invalid(tmp_path, kw):
    assert ng.training_result(made_run(tmp_path / "r", **kw), "unload", 1,
                              COMMIT)["outcome"] == "invalid"


@pytest.mark.parametrize("passed, outcome", [((30, 44), "stopped_2M"), ((30, 45), "invalid")])
def test_a_run_the_training_stopped_itself(tmp_path, passed, outcome):
    """What training/runner.py leaves then: stopped_* files, no final ones. Where the reader's own
    count disagrees, it is neither a stop nor a crash: the user decides."""
    d = made_run(tmp_path / "r", passed, steps=2_000_000, final=False, stopped="stalled: ...")
    (d / "stopped_model.zip").write_text("x")
    (d / "stall_stop.json").write_text('{"stopped": true}')
    assert ng.training_result(d, "unload", 1, COMMIT)["outcome"] == outcome


def test_ppo_may_finish_its_last_rollout(tmp_path):
    d = made_run(tmp_path / "r", steps=4_001_792, asked=4_000_000)
    assert ng.training_result(d, "unload", 1, COMMIT)["outcome"] == "finished"


def test_a_run_without_an_end_crashed(tmp_path):
    d = made_run(tmp_path / "r", final=False)
    (d / "metadata.yaml").unlink()
    assert ng.training_result(d, "unload", 1, COMMIT)["outcome"] == "crashed"
    assert ng.training_result(tmp_path / "none", "unload", 1, COMMIT)["outcome"] == "crashed"


def test_a_run_must_have_trained_on_the_committed_config(tmp_path):
    from dataclasses import replace

    import yaml

    from polypanda.environments.cell_unload import CellUnloadConfig
    from polypanda.training.config import TrainConfig
    from polypanda.training.runner import plain
    config = ROOT / "configs/nv_unload_r1_ppo.yaml"
    d = made_run(tmp_path / "r")
    cfg = replace(TrainConfig.from_yaml(config), seed=1)
    env = CellUnloadConfig.from_yaml(ROOT / cfg.env_config)

    def result(**kw):
        (d / "config.yaml").write_text(yaml.safe_dump(plain(replace(cfg, **kw))))
        (d / "env_config.yaml").write_text(yaml.safe_dump(plain(env)))
        return ng.training_result(d, "unload", 1, COMMIT, config=config)
    assert result()["outcome"] == "finished"
    assert result(eval_freq=50_000)["outcome"] == "invalid"
    env = replace(env, horizon=600)
    assert "env_config.yaml" in result()["why"]


# --- the command line ----------------------------------------------------------------------------
@pytest.fixture
def cli(tmp_path, monkeypatch):
    """scripts/nv_gates.py on a made-up tree whose code is committed."""
    mod = script("nv_gates")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod.ng, "tip_path", lambda: tmp_path / "tip.json")
    monkeypatch.setattr(mod.ng, "code_state", lambda r: {"commit": COMMIT, "changed_code": []})
    monkeypatch.setattr(mod, "text_problems", lambda root: [])     # (tests/test_nv_review.py's)
    return mod


def into(w: World):
    """The made-up events as a real ledger."""
    led = ng.Ledger(w.root / ng.RESULTS / "ledger.jsonl", w.root / "tip.json")
    for e in w.events:
        led.append(e["event"], **{k: v for k, v in e.items() if k not in ("n", "event")})
    return led


def test_reading_and_deciding_from_the_command_line(tmp_path, cli, capsys):
    w = world(tmp_path, "continue_unload_r1", seed0=6)
    led = into(w)
    n = len(led.events())
    assert cli.main(["check", "continue_unload_r1"]) == 0
    assert "FAIL" not in capsys.readouterr().out and len(led.events()) == n
    assert cli.main(["read", "gate_unload_r1"]) == 2       # never started
    assert cli.main(["read", "continue_unload_r1"]) == 0
    out = capsys.readouterr().out
    assert "continue_unload_r1: FAIL" in out and "YOU DECIDE" in out
    assert led.events()[-1]["verdict"] == FAIL
    n = len(led.events())
    assert cli.main(["read", "continue_unload_r1"]) == 2   # once
    assert cli.main(["decide", "code_fix continue_unload_r1", "yes", "--words", "x"]) == 2
    assert cli.main(["decide", "slow_training r1", "yes", "--words", "x"]) == 2
    assert len(led.events()) == n
    assert cli.main(["decide", "unload_round2", "no", "--words", "that is it"]) == 0
    assert cli.main(["status"]) == 0
    assert "RESULT: Missed (1 round used)" in capsys.readouterr().out


def test_an_unfinished_reading_is_not_read(tmp_path, cli):
    w = world(tmp_path, "continue_unload_r1")
    w.start("continue_unload_r1/seed0")
    led = into(w)
    n = len(led.events())
    assert cli.main(["read", "continue_unload_r1"]) == 2 and len(led.events()) == n


def test_uncommitted_reader_code_is_refused(tmp_path, cli, monkeypatch):
    into(world(tmp_path, "continue_unload_r1"))
    monkeypatch.setattr(cli.ng, "code_state", lambda r: {"commit": COMMIT,
                                                         "changed_code": ["src/x.py"]})
    assert cli.main(["read", "continue_unload_r1"]) == 2


def test_a_verdict_survives_the_ledger(tmp_path):
    w = world(tmp_path, "chain_u1_p1")
    led = into(w)
    r = json.loads(json.dumps(ng.read("chain_u1_p1", ng.Facts(led.events()), root=tmp_path)))
    led.append("reading", **r)
    got = led.events()[-1]
    assert {k: got[k] for k in r} == r and r["verdict"] == PASS
