"""What follows each result (polypanda.evaluation.nv_gates.State): every row of the next version's
section 4, both round limits, the 85 hours with section 9's charges, crashes and INCOMPLETE, and
section 10's headlines. Ledgers made up in memory."""

from __future__ import annotations

import pytest
from _nv_world import DRAFT, World, ng

PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"


def at(w: World, do: str, what=None, **kw):
    """The state is `do`, about `what`."""
    n = w.state(**kw)
    assert n.do == do, (n.do, n.why)
    if do == "start":
        assert n.steps == [what]
    elif do == "read":
        assert n.readings == [what]
    elif do == "user":
        assert n.about == what
    elif do == "done":
        assert what in n.result["headline"]
    return n


def unload(w: World, r: int = 1, upto: str = "gate", h: float = 1.0) -> World:
    """The unload's round r, passed up to a step."""
    w.train(f"nv_unload_r{r}_seed0", hours=h)
    w.verdict(f"continue_unload_r{r}", PASS)
    if upto == "check":
        return w
    for s in (1, 2):
        w.train(f"nv_unload_r{r}_seed{s}", hours=h)
    if upto == "gate":
        w.verdict(f"gate_unload_r{r}", PASS)
    return w


def place(w: World, r: int = 1, upto: str = "gates", h: float = 1.0) -> World:
    if w.facts.last("place_pool") is None:
        w.job("place_pool", "done", h)
    w.train(f"nv_place_r{r}_seed0", hours=h)
    if upto == "seed0":
        return w
    w.verdict(f"continue_place_r{r}", PASS)
    if upto == "check":
        return w
    for s in (1, 2):
        w.train(f"nv_place_r{r}_seed{s}", hours=h)
    if upto == "gates":
        for k in ("normal", "corners"):
            w.verdict(f"gate_place_{k}_r{r}", PASS)
    return w


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


# --- section 4, step by step ---------------------------------------------------------------------
def test_steps_1_and_2_the_first_seed_and_its_check(w):
    at(w, "start", "unload_r1_seed0")
    w.start("nv_unload_r1_seed0")
    at(w, "wait")
    w.end("nv_unload_r1_seed0", "finished")
    at(w, "start", "unload_r1_check")
    w.start("continue_unload_r1/seed0")
    at(w, "wait")
    w.end("continue_unload_r1/seed0", "done")
    at(w, "read", "continue_unload_r1")
    w.verdict("continue_unload_r1", PASS)
    at(w, "start", "unload_r1_seeds12")


def test_step_1_the_2m_stop_fails_the_round(w):
    w.train("nv_unload_r1_seed0", "stopped_2M")
    at(w, "start", "unload_r2_seed0")                      # (it stalled: the one change is named)


@pytest.mark.parametrize("stalled", [True, False])
def test_step_2_a_failed_check_fails_the_round_and_seeds_1_and_2_do_not_train(w, stalled):
    w.train("nv_unload_r1_seed0")
    w.verdict("continue_unload_r1", FAIL, stalled=stalled)
    if stalled:
        at(w, "start", "unload_r2_seed0")
    else:
        at(w, "user", "unload_round2")


def test_step_3_either_stop_stops_the_other_and_fails_the_round(w):
    unload(w, upto="check")
    w.start("nv_unload_r1_seed1")
    w.start("nv_unload_r1_seed2")
    at(w, "wait")
    w.end("nv_unload_r1_seed2", "stopped_2M")
    assert "stops too" in at(w, "wait").why
    w.end("nv_unload_r1_seed1", "stopped_other")
    at(w, "start", "unload_r2_seed0")


def test_step_3_a_finished_seed_does_not_save_the_round(w):
    unload(w, upto="check")
    w.train("nv_unload_r1_seed1")
    w.train("nv_unload_r1_seed2", "stopped_2M")
    at(w, "start", "unload_r2_seed0")


def test_step_4_the_gate(w):
    unload(w, upto="seeds")
    at(w, "start", "unload_r1_gate")
    w.verdict("gate_unload_r1", PASS)
    n = at(w, "start", "place_pool")                       # (W3 did not pass: step 5 leads to 6)
    assert n.owed == ["unload_r1_ruleoff"]
    w.verdict("ruleoff_unload_r1", ng.READ)
    assert w.state().owed == []


def test_step_4_a_failed_gate_fails_the_round(w):
    unload(w, upto="seeds")
    w.verdict("gate_unload_r1", FAIL, stalled=True)
    at(w, "start", "unload_r2_seed0")


def test_step_5_the_place_decision_needs_both(w):
    unload(w)
    at(w, "start", "step5_r1", w3_stands=True)
    at(w, "start", "place_pool", w3_stands=False)
    w.verdict("step5_r1", PASS)
    at(w, "start", "place_v42_gates", w3_stands=True)
    at(w, "start", "place_pool", w3_stands=False)


def test_step_5_v42s_place_fails_on_the_new_hand_offs(w):
    unload(w)
    w.verdict("step5_r1", FAIL)
    at(w, "start", "place_pool", w3_stands=True)


def test_step_6_the_new_place(w):
    unload(w)
    w.job("place_pool", "done")
    at(w, "start", "place_r1_seed0")
    place(w, upto="seed0")
    at(w, "start", "place_r1_check")
    w.verdict("continue_place_r1", PASS)
    at(w, "start", "place_r1_seeds12")
    for s in (1, 2):
        w.train(f"nv_place_r1_seed{s}")
    at(w, "start", "place_r1_gates")


def test_step_6_a_failed_check_fails_the_round(w):
    place(unload(w), upto="seed0")
    w.verdict("continue_place_r1", FAIL)
    at(w, "start", "place_r2_seed0")                       # (any reason: section 6)


def test_step_7_both_gates_decide(w):
    place(unload(w), upto="seeds")
    w.verdict("gate_place_normal_r1", PASS)
    at(w, "start", "place_r1_gates")
    w.verdict("gate_place_corners_r1", PASS)
    at(w, "start", "chain_u1_p1")


@pytest.mark.parametrize("bad", ["normal", "corners"])
def test_step_7_a_new_place_that_fails_a_gate_fails_the_round(w, bad):
    place(unload(w), upto="seeds")
    for k in ("normal", "corners"):
        w.verdict(f"gate_place_{k}_r1", FAIL if k == bad else PASS)
    at(w, "start", "place_r2_seed0")


def test_step_7_v42s_place(w):
    unload(w)
    w.verdict("step5_r1", PASS)
    w.verdict("gate_place_normal_v42", PASS)
    w.verdict("gate_place_corners_v42", FAIL)
    n = at(w, "start", "place_pool", w3_stands=True)       # (reported, then 6, on fresh sets)
    assert n.result is None and w.state(w3_stands=True).steps != ["place_v42_gates"]
    w.events[-1]["verdict"] = PASS
    at(w, "start", "chain_u1_pv42", w3_stands=True)


def test_a_failed_v42_place_uses_no_round(w):
    unload(w)
    w.verdict("step5_r1", PASS)
    for k in ("normal", "corners"):
        w.verdict(f"gate_place_{k}_v42", FAIL)
    place(w, 1, upto="seed0")
    w.verdict("continue_place_r1", FAIL)
    at(w, "start", "place_r2_seed0", w3_stands=True)


# --- section 6 -----------------------------------------------------------------------------------
def test_at_most_two_unload_rounds(w):
    w.train("nv_unload_r1_seed0", "stopped_2M")
    w.train("nv_unload_r2_seed0", "stopped_2M")
    r = at(w, "done", "Missed (2 rounds used)").result
    assert r["missed"] and r["rounds"] == {"unload": 2, "place": 0}


def test_at_most_two_place_rounds(w):
    place(unload(w), upto="seed0")
    w.verdict("continue_place_r1", FAIL)
    place(w, 2, upto="seeds")
    w.verdict("gate_place_normal_r2", PASS)
    w.verdict("gate_place_corners_r2", FAIL)
    n = at(w, "done", "Missed: the learned unload passed, the place did not")
    assert n.why == "neither skill is adopted" and n.result["rounds"]["place"] == 2


@pytest.mark.parametrize("answer, what", [("yes", ("start", "unload_r2_seed0")),
                                          ("no", ("done", "Missed (1 round used)"))])
def test_a_second_unload_round_without_a_stall_is_the_users(w, answer, what):
    unload(w, upto="seeds")
    w.verdict("gate_unload_r1", FAIL)
    at(w, "user", "unload_round2")
    w.log("decision", about="unload_round2", answer=answer, words="...")
    at(w, *what)


def test_the_chain_is_the_rounds_that_passed(w):
    w.train("nv_unload_r1_seed0", "stopped_2M")
    unload(w, 2)
    place(w, 1, upto="seed0")
    w.verdict("continue_place_r1", FAIL)
    place(w, 2)
    at(w, "start", "chain_u2_p2")


# --- section 7: the hours, the stop --------------------------------------------------------------
@pytest.mark.parametrize("prepare, step, charge", [
    (lambda w: w, "unload_r1_seed0", 5.5),
    (lambda w: unload(w, upto="check", h=0), "unload_r1_seeds12", 11.0),
    (lambda w: unload(w, upto="seeds", h=0), "unload_r1_gate", 0.5),
    (lambda w: place(unload(w, h=0), upto="check", h=0), "place_r1_seeds12", 11.4),
    (lambda w: place(unload(w, h=0), upto="seeds", h=0), "place_r1_gates", 3.0),
    (lambda w: place(unload(w, h=0), h=0), "chain_u1_p1", 4.0)])
def test_the_85_hours_with_each_steps_charge(w, prepare, step, charge):
    prepare(w)
    w.job("other", "done", 85.0 - charge - w.facts.hours(0.0))
    at(w, "start", step)                                   # exactly 85: it may start
    w.job("other", "done", 0.01)
    r = at(w, "done", "Missed, out of time").result
    assert r["missed"] and r["passed"] == [e["reading"] for e in w.events
                                           if e["event"] == "reading"]


def test_hours_count_crashes_running_jobs_and_both_of_two(w):
    w.job("nv_unload_r1_seed0", "crashed", 3.0)
    assert w.facts.hours(0.0) == 5.0                       # (2 for week 1)
    w.start("a", t=0.0)
    w.start("b", t=0.0)
    assert w.facts.hours(3600.0) == 7.0


def test_a_running_step_may_finish(w):
    unload(w, upto="seeds")
    w.job("gate_unload_r1/seed0", "done", 90.0)
    at(w, "start", "unload_r1_gate")                       # its other two seeds
    w.verdict("gate_unload_r1", PASS)
    at(w, "done", "Missed, out of time")


def test_a_crashed_training_is_not_running_so_its_rerun_is_charged(w):
    w.job("nv_unload_r1_seed0", "crashed", 78.0)
    at(w, "done", "Missed, out of time")


@pytest.mark.parametrize("h, asks", [(8.0, False), (8.01, True)])
def test_a_slow_first_seed_goes_to_the_user(w, h, asks):
    w.train("nv_unload_r1_seed0", hours=h)
    w.verdict("continue_unload_r1", PASS)
    if asks:
        at(w, "user", "slow_training r1")
        w.log("decision", about="slow_training r1", answer="yes", words="go on")
    at(w, "start", "unload_r1_seeds12")


def test_the_user_may_stop_at_any_time(w):
    unload(w)
    w.start("place_pool")
    w.log("decision", about="stop", answer="yes", words="enough")
    at(w, "wait")
    w.end("place_pool", "stopped_by_user")
    n = at(w, "done", "Missed, stopped early after 1 round")
    assert n.why == "enough" and n.result["passed"] == ["continue_unload_r1", "gate_unload_r1"]
    assert n.owed == ["unload_r1_ruleoff"]                 # run, or listed as not run


# --- section 8: crashes, INCOMPLETE, fixes -------------------------------------------------------
def test_a_second_training_crash_goes_to_the_user(w):
    run = "nv_unload_r1_seed0"
    w.job(run, "crashed")
    assert "from scratch" in at(w, "start", "unload_r1_seed0").why
    w.job(run, "crashed")
    at(w, "user", f"crash {run}")
    w.log("decision", about=f"crash {run}", answer="yes", words="again")
    at(w, "start", "unload_r1_seed0")
    w.job(run, "crashed")
    at(w, "user", f"crash {run}")


def test_a_training_that_is_not_the_texts_goes_to_the_user(w):
    w.job("nv_unload_r1_seed0", "invalid", why="another seed")
    assert "another seed" in at(w, "user", "crash nv_unload_r1_seed0").why


def test_one_seed_crashes_beside_the_other(w):
    unload(w, upto="check")
    w.start("nv_unload_r1_seed1")
    w.job("nv_unload_r1_seed2", "crashed")
    at(w, "start", "unload_r1_seeds12")


def test_a_second_incomplete_goes_to_the_user_and_uses_no_round(w):
    name = "continue_unload_r1"
    w.train("nv_unload_r1_seed0")
    w.verdict(name, INCOMPLETE)
    n = w.state()
    assert (n.do, n.steps, n.readings) == ("start", ["unload_r1_check"], [name])
    for _ in range(2):
        w.verdict(name, INCOMPLETE)
        at(w, "user", f"incomplete {name}")
        w.log("decision", about=f"incomplete {name}", answer="yes", words="read again")
        assert w.state().readings == [name]
    w.verdict(name, PASS)
    assert at(w, "start", "unload_r1_seeds12") and ng.State(w.facts).rounds["unload"] == 1


def test_a_code_fix_reruns_every_arm_elsewhere(w):
    unload(w, upto="seeds")
    w.verdict("gate_unload_r1", INCOMPLETE)
    w.log("decision", about="code_fix gate_unload_r1", answer="yes", words="...")
    f = w.facts
    assert f.attempt("gate_unload_r1") == 2 and f.commits("gate_unload_r1") == set()
    assert f.job("gate_unload_r1", "seed0") == "gate_unload_r1.fix2/seed0"
    at(w, "start", "unload_r1_gate")
    w.verdict("gate_unload_r1", PASS)
    at(w, "start", "place_pool")


# --- section 10 ----------------------------------------------------------------------------------
@pytest.mark.parametrize("win, said", [(True, "faster than the script"),
                                       (False, "not shown to be faster")])
def test_the_chain_passes(w, win, said):
    place(unload(w))
    w.verdict("chain_u1_p1", PASS, win=win)
    r = at(w, "done", ng.CLAIM).result
    assert (r["speed"], r["missed"], r["also"]) == (said, False, [])
    assert len(r["always_said"]) == 5


def test_the_chain_misses(w):
    place(unload(w))
    w.verdict("chain_u1_p1", FAIL, failures={"seed0": 22, "seed1": 3, "seed2": 4})
    r = at(w, "done", "Missed: each skill passed alone, the chain did not").result
    assert r["failures"]["seed0"] == 22                    # (no retraining after it)


@pytest.mark.parametrize("verdict", [PASS, FAIL])
def test_v42s_place_is_named(w, verdict):
    unload(w)
    for name in ("step5_r1", "gate_place_normal_v42", "gate_place_corners_v42"):
        w.verdict(name, PASS)
    w.verdict("chain_u1_pv42", verdict)
    assert w.state(w3_stands=True).result["also"] == ["v4.2's learned place, unchanged"]


def test_section_10s_words_are_the_texts():
    for x in ("faster than the script", "not shown to be faster",
              "Missed: each skill passed alone, the chain did not",
              "Missed: the learned unload passed, the place did not", ng.V42_NOTE, *ng.ALWAYS_SAID,
              "missed, out of time", "missed, stopped early after N rounds"):
        assert x in DRAFT, x
