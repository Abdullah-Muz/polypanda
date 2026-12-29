"""scripts/nv_fill_results.py: one made-up project for each way the rules can end, its files read by
the real reader, and the refusals. No physics, no real result, no evaluation set of the repo's."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

import pytest
from _nv_world import ROOT, World, ng, script

from polypanda.evaluation import v44_gates as vg

F = script("nv_fill_results")
PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"
SETS = [("unload", "r1"), ("unload", "r2"), ("place_normal", "r1"), ("place_normal", "r2"),
        ("place_corners", "r1"), ("place_corners", "r2"), ("chain", "r1")]
GOOD, BAD = {"1900000": [50, 60], "2000000": [55, 60]}, {"1900000": [30, 60], "2000000": [44, 60]}


class Project(World):
    """A made-up checkout with its rules, a ledger on disk and saved spreads."""

    def __init__(self, root) -> None:
        super().__init__(root, SETS)
        (root / "docs").mkdir()
        shutil.copy(ROOT / "docs" / "nv_preregistration.md", root / "docs")

    def rows(self, name: str, arm: str, *args, **kw) -> list[dict]:
        out = super().rows(name, arm, *args, **kw)
        for r in out:                                      # (the envs measure these, always)
            if "unload" in r:
                r["unload"]["peak_arm_force"] = 1.5
                r["stats"] = {**dict.fromkeys(ng.GRIP_COUNTS, 0), **r["stats"]}
            if "place" in r:                               # (0.0: never touched by the script)
                r["place"]["peak_arm_force"] = 0.0 if arm == ng.SCRIPT else 2.5
        return out

    def trained(self, run: str, outcome: str = "finished", hours: float = 2.0) -> None:
        self.train(run, outcome, hours)
        if "unload" in run and outcome in ("finished", "stopped_2M"):
            self.facts.last(run)["end"]["validations"] = dict(
                GOOD if outcome == "finished" else BAD)

    def tested(self, name: str, verdict: str = PASS, how=None, script_s: float = 13.0,
               **fails) -> None:
        """The reading's files, and its verdict by the real reader."""
        for arm in ng.reading(name).arms:
            self.write(name, arm, self.rows(name, arm, fails.get(arm, 0),
                                            script_s if arm == "script" else 12.0, **(how or {})))
        r = self.read(name)
        assert r["verdict"] == verdict, r["why"]
        self.log("reading", **json.loads(json.dumps(r)))

    def unload(self, r: int = 1, ruleoff: bool = True) -> None:
        """The unload's round r, passed."""
        self.trained(f"nv_unload_r{r}_seed0")
        self.tested(f"continue_unload_r{r}", seed0=2)
        for s in (1, 2):
            self.trained(f"nv_unload_r{r}_seed{s}")
        self.tested(f"gate_unload_r{r}", seed0=3, seed1=10)
        if ruleoff:
            self.tested(f"ruleoff_unload_r{r}", ng.READ, rule_off_seed0=99)

    def place(self, r: int = 1, upto: str = "gates") -> None:
        if r == 1:
            self.job("place_pool", "done")
        self.trained(f"nv_place_r{r}_seed0")
        if upto == "seed0":
            return
        self.tested(f"continue_place_r{r}", seed0=1)
        for s in (1, 2):
            self.trained(f"nv_place_r{r}_seed{s}")
        if upto == "gates":
            self.tested(f"gate_place_normal_r{r}", seed2=4)
            self.tested(f"gate_place_corners_r{r}", seed1=14)

    def save(self) -> None:
        """The events as the ledger on disk, and a spread file for every run."""
        led, tip = self.results / "ledger.jsonl", self.root / "tip.json"
        led.unlink(missing_ok=True)
        tip.unlink(missing_ok=True)
        for e in self.events:
            ng.Ledger(led, tip).append(e["event"], **{k: v for k, v in e.items()
                                                      if k not in ("n", "event")})
        (self.root / "spreads").mkdir(exist_ok=True)
        for d in self.runs.iterdir() if self.runs.is_dir() else ():
            stems = [p.stem for p in sorted((d / "checkpoints").glob("*.pkl"))]
            (self.root / "spreads" / f"{d.name}.txt").write_text("".join(
                f"{k} {json.dumps({'tcp_x': 12.5 + i, 'tcp_y': 40.0})}\n"
                for i, k in enumerate([*stems, "final_vecnormalize"])))

    def run(self, *args, template=None) -> int:
        return F.main(["--root", str(self.root), "--tip", str(self.root / "tip.json"), "--out",
                       str(self.root / "docs" / "nv_results.md"), "--spreads",
                       str(self.root / "spreads"), *(["--template", str(template)] if template
                                                     else []), *args])


@pytest.fixture
def w(tmp_path):
    return Project(tmp_path)


def page(w: Project, *args) -> str:
    """The page written from what `w` has come to, on one line without bold marks."""
    w.save()
    assert w.run("--write", "--replace", *args) == 0
    text = (w.root / "docs" / "nv_results.md").read_text(encoding="utf-8")
    assert not re.search(r"\{\{|\}\}|TODO|\bNone\b|\x02|\x03|/home/", text)
    if "--interim" not in args:
        assert text.split("\n\n")[1].startswith("**" + ("Missed" if "Missed" in text.split(
            "\n\n")[1] else "In simulation"))              # (the first line says which it is)
    for said in ng.ALWAYS_SAID:
        assert said.lower() in text.replace("**", "").lower()
    return re.sub(r"\s+", " ", text.replace("**", ""))


def refused(w: Project, capsys, why: str, *args, **kw) -> None:
    out = w.root / "docs" / "nv_results.md"
    capsys.readouterr()
    assert w.run("--write", *args, **kw) == 2
    err = capsys.readouterr().err
    assert err.startswith("REFUSE: ") and why in err, err
    assert not out.exists()


def no_claim(text: str) -> None:
    assert ng.CLAIM not in text and ng.FASTER not in text


# --- the wording, fixed in advance ---------------------------------------------------------------
def test_every_block_is_used_and_every_used_block_is_there():
    code = (ROOT / "scripts" / "nv_fill_results.py").read_text(encoding="utf-8")
    for key in F.Template(F.TEMPLATE).blocks:
        head, _, tail = key.partition(".")
        assert f'"{key}"' in code or f'"{head}.' in code and any(
            f'"{x}"' in code for x in (tail, tail.rpartition("_")[2], tail.partition("_")[2])), key


def test_the_wordings_numbers_are_the_rules():
    t, b = F.TEMPLATE.read_text(encoding="utf-8"), ng.RULES["bars"]
    c = b["place_corners"]
    for want in (f"Failures of {b['unload']['n']}, at most {b['unload']['max']} each",
                 f"Failures of {b['place_normal']['n']} normal hand-offs, at most "
                 f"{b['place_normal']['max']} each",
                 f"Failures of {c['n']} at the window's corners, at most {c['max']} each",
                 f"at most {c['max_flipped']} of {c['n_flipped']} each",
                 f"Chain failures of {b['chain']['n']}, at most {b['chain']['max']} allowed",
                 f"at most {b['continue']['max']} allowed",
                 f"fewer than {ng.RULES['stop']['need']} of {ng.RULES['stop']['of']}",
                 f"process-hours were used, the limit is {ng.RULES['max_h']:g},",
                 f"with the hand at {1000 * ng.GRIP_RULE['grip_speed']:g} mm/s or slower",
                 f"bootstrap of {vg.BOOT_N:,} resamples",
                 f"The first {ng.RULES['rule_off_n']} episodes"):
        assert want in t, want
    assert {b[k]["max"] for k in ("continue",)} == {5} and b["place_normal"]["n"] == 565


def test_week_1_is_the_rules_own_result():
    t = F.TEMPLATE.read_text(encoding="utf-8")
    rules = (ROOT / "docs" / "nv_preregistration.md").read_text(encoding="utf-8")
    assert "Failures of 300: seed 0 19, seed 1 6, seed 2 1 (limit 5 each)" in rules
    assert "Refused: normal 9 of 200, low edge 5 of 100 (limit 3 each), high edge 0 of 100" in rules
    assert "Refused 0 of 200, 0 of 100, 0 of 100; failed none" in rules
    for k, n in ((19, 300), (6, 300), (1, 300), (9, 200), (5, 100), (0, 100), (0, 200)):
        lo, hi = ng.interval(k, n)
        assert f"{F.pct(lo)}–{F.pct(hi)} %" in t, (k, n, lo, hi)


# --- every way the rules can end -----------------------------------------------------------------
def test_the_unload_fails_twice_at_the_2m_stop(w):
    w.trained("nv_unload_r1_seed0", "stopped_2M")
    w.trained("nv_unload_r2_seed0")
    w.tested("continue_unload_r2", seed0=5)
    w.trained("nv_unload_r2_seed1")
    w.trained("nv_unload_r2_seed2", "stopped_2M")
    t = page(w)
    no_claim(t)
    assert "Missed (2 rounds used). The learned unload did not pass, and neither skill is" in t
    assert ("Unload, round 1: failed at the 2M stop Seed 0 passed 30 of 60 validation episodes at "
            "1.9M steps and 44 of 60 at 2.0M") in t
    assert "Unload, round 2: failed at the 2M stop" in t and "seed 2 passed 30 of 60" in t
    assert "Seed 1 had already finished." in t and "wider grip window" in t
    assert "5 of 200 (0.8–5.7 %)" in t and "Not owed" in t and "Not run. There is no number" in t


def test_the_unload_fails_its_checks(w):
    for r in (1, 2):
        w.trained(f"nv_unload_r{r}_seed0")
        w.tested(f"continue_unload_r{r}", FAIL, {"kind": "not_held"}, seed0=6 + r)
    t = page(w)
    no_claim(t)
    assert "Missed (2 rounds used)" in t
    for r, k in ((1, 7), (2, 8)):
        assert f"Unload, round {r}: failed its continue check" in t
        assert f"{k} of the {k} failures were `not_held` (the module was not in the hand at the " \
            "end), at least half" in t
    assert "A new place trains only after the unload has passed its gate, and it did not." in t


@pytest.mark.parametrize("named", [False, True])
def test_the_unload_fails_its_gate_without_a_stall(w, named):
    w.unload()
    w.events = [e for e in w.events if e.get("reading") not in ("gate_unload_r1",
                                                                "ruleoff_unload_r1")]
    w.events = [{**e, "n": i} for i, e in enumerate(w.events)]
    w.tested("gate_unload_r1", FAIL, seed1=11, seed2=30)
    w.tested("ruleoff_unload_r1", ng.READ)
    w.log("decision", about="unload_round2", answer="yes" if named else "no", words="try X",
          **({"configs": {c: "0" * 64 for c in ng.NAMED_R2}} if named else {}))
    if named:
        w.trained("nv_unload_r2_seed0", "stopped_2M")
    t = page(w)
    no_claim(t)
    assert "Unload, round 1: failed its gate" in t and "Over the bar: seed 1, seed 2." in t
    assert "0 of the 41 failures were `not_held` (the module was not in the hand at the " \
        "end), under half" in t
    if named:
        assert "Missed (2 rounds used)" in t and 'before training: "try X" Its configs are' in t
        assert "does not show that the change was the reason" in t and "wider grip" not in t
    else:
        assert "Missed (1 round used)" in t and "There was no second unload round." in t


def test_v42s_place_does_not_stand_and_the_new_place_fails_twice(w):
    w.unload()
    w.place(1, upto="seed0")
    w.tested("continue_place_r1", FAIL, seed0=6)
    w.place(2, upto="seeds")
    w.tested("gate_place_normal_r2")
    n = ng.reading("gate_place_corners_r2").n
    for arm in ng.reading("gate_place_corners_r2").arms:   # (3 of the 24 half-turned)
        rows = w.rows("gate_place_corners_r2", arm)
        if arm == "seed2":
            from _nv_world import fail
            rows = [fail(r) if r["i"] >= n - 3 else r for r in rows]
        w.write("gate_place_corners_r2", arm, rows)
    r = w.read("gate_place_corners_r2")
    assert r["verdict"] == FAIL
    w.log("reading", **json.loads(json.dumps(r)))
    t = page(w)
    no_claim(t)
    assert "Missed: the learned unload passed, the place did not. Neither is adopted." in t
    assert "v4.2's place does not stand on this window, as expected" in t
    assert "New place, round 1: failed its continue check" in t
    assert "New place, round 2: failed its gates" in t and "fixed scale of 15 mm" in t
    assert "Normal hand-offs, PASS" in t and "Window corners, FAIL" in t
    assert "Over a bar: seed 2 (half-turned)." in t and "seed 2: 3. Over" in t
    assert "3 of 24 (2.7–32.4 %)" in t and "56 % of the time" in t


@pytest.mark.parametrize("seed0", [22, 40])
def test_the_chain_misses(w, seed0):
    w.unload()
    w.place()
    w.tested("chain_u1_p1", FAIL, seed0=seed0, script=2)
    t = page(w)
    no_claim(t)
    assert "Missed: each skill passed alone, the chain did not. Neither skill is adopted." in t
    assert "No round had failed." in t
    assert f"at most 21 allowed for each seed: seed 0: {seed0}, seed 1: 0, seed 2: 0." in t
    assert "2 of 600 (0.0–1.2 %)" in t and "no speed is claimed" in t
    assert "| place: damage |" in t                        # (by stage, beside the script's)


@pytest.mark.parametrize("script_s, faster", [(13.0, True), (12.4, False)])
def test_the_chain_passes(w, script_s, faster):
    w.unload()
    w.place()
    w.tested("chain_u1_p1", seed0=21, script=30, script_s=script_s)
    t = page(w)
    assert ng.CLAIM in t and "Missed: each" not in t and "no speed is claimed" not in t
    if faster:
        assert f"The learned chain is {ng.FASTER}." in t and ng.NOT_FASTER not in t
        assert "seed 1: −1.000 s (−1.000 to −1.000)" in t
    else:
        assert f"The learned chain is {ng.NOT_FASTER}." in t and ng.FASTER not in t
        assert "Not met by: seed 0, seed 1, seed 2." in t
    assert "1 unload round and 1 place round. No round had failed." in t and "21 of 600" in t
    assert F.of(99, 200, ng.interval(99, 200)) in t        # (the rule switched off)


def test_out_of_time(w):
    w.unload()
    w.job("place_pool", "done", 75.0)
    t = page(w)
    no_claim(t)
    assert "Missed, out of time. Neither skill is adopted. " in t
    assert "process-hours were used, the limit is 85, and" in t
    assert "place_r1_seed0:" in t and "are over 85 h" in t
    assert "What had passed: unload round 1's continue check, unload round 1's gate." in t
    assert "the work ended before a new place began training" in t


@pytest.mark.parametrize("skill", ["unload", "place"])
def test_out_of_time_in_the_middle_of_a_round(w, skill):
    if skill == "unload":
        w.trained("nv_unload_r1_seed0")
        w.tested("continue_unload_r1")
    else:
        w.unload()
        w.place(upto="seeds")
    w.job("place_pool", "done", 85.0 - w.facts.hours(0.0))
    t = page(w)
    no_claim(t)
    name = "Unload" if skill == "unload" else "New place"
    assert f"{name}, round 1: not finished This round has no verdict. Trained to the end: " in t
    assert f"{skill} round 1's continue check: PASS (failures: seed 0: ".lower() in t.lower()
    assert "Not run. There is no number for the chain" in t


def test_out_of_time_before_the_chain_says_what_had_passed(w):
    w.unload()
    w.place()
    w.job("place_pool", "done", 84.0 - w.facts.hours(0.0))
    t = page(w)
    no_claim(t)
    assert "Missed, out of time." in t and "New place, round 1: passed" in t
    assert "place round 1's normal gate, place round 1's corner gate." in t


def test_stopped_early_in_the_chain_test_gives_no_number(w):
    w.unload()
    w.place()
    w.start("chain_u1_p1/seed0")
    w.log("decision", about="stop", answer="yes", words="enough")
    w.end("chain_u1_p1/seed0", "stopped_by_user", 0.5)
    t = page(w)
    no_claim(t)
    assert "Missed, stopped early after 2 rounds." in t and "Started, but it has no verdict" in t
    assert "after 2 rounds. Neither skill is adopted." in t


def test_stopped_early_with_the_owed_reading_not_run(w):
    w.unload(ruleoff=False)
    w.start("place_pool")
    w.log("decision", about="stop", answer="yes",
          words="enough | see /home/someone/notes, a.b@example.org")
    w.end("place_pool", "stopped_by_user", 0.5)
    t = page(w)
    no_claim(t)
    assert "Missed, stopped early after 1 round." in t and "Not run: unload round 1." in t
    assert '"enough \\| see ~/notes, [address]"' in t
    assert "Read before the stop: unload round 1's continue check (PASS)" in t
    assert "`place_pool`, attempt 1: stopped_by_user after 0.50 h" in t


def failed_gate(w: Project) -> None:
    """The unload's first round, failed at its gate by a stall."""
    w.trained("nv_unload_r1_seed0")
    w.tested("continue_unload_r1", seed0=2)
    for s in (1, 2):
        w.trained(f"nv_unload_r1_seed{s}")
    w.tested("gate_unload_r1", FAIL, {"kind": "not_held"}, seed0=30)
    w.tested("ruleoff_unload_r1", ng.READ)


def test_a_pass_after_a_failed_round_does_not_say_that_every_gate_passed(w):
    failed_gate(w)
    w.unload(2)
    w.place()
    w.tested("chain_u2_p1", seed0=21, script=30)
    t = page(w)
    assert ng.CLAIM in t and "Every gate and the chain passed" not in t
    assert "2 unload rounds and 1 place round. What failed on the way: unload round 1's gate." in t


def test_out_of_time_says_what_had_failed_too(w):
    failed_gate(w)
    w.job("place_pool", "done", 90.0)
    t = page(w)
    no_claim(t)
    assert "What had passed: unload round 1's continue check. What failed on the way: unload " \
        "round 1's gate." in t
    assert "of the 85" not in t                            # (98.40 of the 85 were used)


def test_the_arms_own_contact_is_the_learned_places_number_and_never_the_scripts_zero(w):
    w.unload()
    w.place()
    w.tested("chain_u1_p1")
    t = page(w)
    assert "| The chain test | seed 0 | place | 9 / 9 | 2.5 / 2.5 |" in t
    assert "| Place round 1's corner gate | seed 2 | place | 9 / 9 | 2.5 / 2.5 |" in t
    assert "| The chain test | script | place | 9 / 9 | not measured |" in t
    assert "| The chain test | script | unload | 9 / 9 | 1.5 / 1.5 |" in t


def test_what_stays_on_with_the_rule_off_is_the_envs():
    from polypanda.environments.cell_unload import CellUnloadConfig
    a = CellUnloadConfig.from_yaml(ROOT / "configs" / "nv_unload_r1.yaml").action
    off, t = a.without_grip_rule(), F.TEMPLATE.read_text(encoding="utf-8")
    assert not off.grip_rule and off.grip_pad is None
    assert f"from −{-1000 * off.grip_low:g} to +{1000 * off.grip_high:g} mm in height" in t
    assert f"with the hand at {1000 * off.grip_speed:g} mm/s or slower" in t


def test_an_episode_that_raised_in_a_test_never_read_is_listed(w, capsys):
    w.unload()
    w.place(upto="seeds")
    w.start("gate_place_normal_r1/seed0")
    d = w.folder("gate_place_normal_r1")
    d.mkdir(parents=True)
    notes = d / "seed0.crashes.jsonl"
    notes.write_text(json.dumps({"i": 3, "error": "x"}) + "\n")
    w.end("gate_place_normal_r1/seed0", "crashed", 0.5, files=ng.arm_files(d, "seed0"))
    w.log("decision", about="stop", answer="yes", words="enough")
    assert "Place round 1's normal gate, seed 0, episode 3: raised 1 time" in page(w)
    (w.root / "docs" / "nv_results.md").unlink()
    notes.unlink()
    refused(w, capsys, "changed since its job ended")


def test_an_unfinished_round_gives_the_half_turned_count_beside_a_failed_corner_gate(w):
    from _nv_world import fail
    w.unload()
    w.place(upto="seeds")
    name = "gate_place_corners_r1"
    for arm in ng.reading(name).arms:
        rows = w.rows(name, arm)
        w.write(name, arm, [fail(r) if arm == "seed2" and r["i"] >= len(rows) - 3 else r
                            for r in rows])
    w.log("reading", **json.loads(json.dumps(w.read(name))))
    w.log("decision", about="stop", answer="yes", words="enough")
    t = page(w)
    assert "corner gate: FAIL (failures: seed 0: 0, seed 1: 0, seed 2: 3; at most 14 of 435 each;" \
        " half-turned bin modules among them: seed 0: 0, seed 1: 0, seed 2: 3; at most 2 of 24" in t


# --- before the end ------------------------------------------------------------------------------
@pytest.mark.parametrize("times", [1, 2])
def test_an_incomplete_reading_is_no_verdict(w, capsys, times):
    w.trained("nv_unload_r1_seed0")
    w.write("continue_unload_r1", "seed0", w.rows("continue_unload_r1", "seed0")[:-1])
    for _ in range(times):
        r = w.read("continue_unload_r1")
        assert r["verdict"] == INCOMPLETE
        w.log("reading", **json.loads(json.dumps(r)))
    w.save()
    refused(w, capsys, "the rules have not ended")
    t = page(w, "--interim")
    no_claim(t)
    assert "No result yet: unload round 1's continue check read INCOMPLETE " \
        f"({times} time{'s' * (times > 1)})" in t
    assert "Missed (" not in t and "199 rows, not episodes 0 to 199" in t
    assert "Unload, round 1: not finished" in t and "started, no verdict" in t


def test_between_the_rounds_there_is_no_result(w):
    w.trained("nv_unload_r1_seed0", "stopped_2M")
    t = page(w, "--interim")
    assert "No result yet. " in t and "start `unload_r2_seed0`" in t
    assert "Unload, round 1: failed at the 2M stop" in t


def test_an_open_decision_is_said(w):
    w.trained("nv_unload_r1_seed0")
    w.tested("continue_unload_r1", FAIL, seed0=6)
    assert "No result yet: a decision is open." in page(w, "--interim")


def test_every_crash_change_and_fix_is_listed(w):
    w.job("nv_unload_r1_seed0", "crashed", 1.5)
    w.trained("nv_unload_r1_seed0")
    w.log("note", words="a note")
    name = "continue_unload_r1"
    rows = w.rows(name, "seed0")
    rows[3] = {**{k: rows[3][k] for k in ("i", "reset_seed", "present_seed")}, "success": False,
               "failure": "crashed", "stage": None, "time_s": None, "episode_sha": None}
    w.write(name, "seed0", rows[:-1])
    for _ in range(2):
        w.log("reading", **json.loads(json.dumps(w.read(name))))
    w.log("decision", about=f"code_fix {name}", answer="yes", words="fix it", attempt=1,
          earlier={"seed0": {"episodes": 199, "all": False, "failures": 1, "crash_notes": 2,
                             "files": {}}})
    w.write(name, "seed0", rows, crashes=[3, 3, 7])
    r = w.read(name)
    assert r["verdict"] == PASS, r["why"]
    w.log("reading", **json.loads(json.dumps(r)))
    w.trained("nv_unload_r1_seed1", "stopped_2M")
    w.trained("nv_unload_r1_seed2", "stopped_other")
    w.trained("nv_unload_r2_seed0", "stopped_2M")
    t = page(w)
    assert "`nv_unload_r1_seed0`, attempt 1: crashed after 1.50 h" in t
    assert "seed 0: 1 failure in 199 episodes, 2 crash notes." in t and '"a note"' in t
    assert "episode 3: raised 2 times" in t and "episode 7: raised 1 time" in t
    assert t.count("unload round 1's continue check, attempt 1: ") == 2
    assert "Unload round 1's continue check (attempt 2)" in t
    assert "Seed 2 was stopped with it." in t


# --- refusals ------------------------------------------------------------------------------------
@pytest.fixture
def done(w):
    """The shortest finished project with a check in it."""
    w.trained("nv_unload_r1_seed0")
    w.tested("continue_unload_r1", FAIL, {"kind": "not_held"}, seed0=6)
    w.trained("nv_unload_r2_seed0", "stopped_2M")
    return w


def test_a_rule_off_reading_that_is_owed_is_asked_for(w, capsys):
    w.unload(ruleoff=False)
    w.job("place_pool", "done", 75.0)
    w.save()
    refused(w, capsys, "the reading with the rule off is owed (unload round 1)")


def test_a_second_verdict_is_refused(done, capsys):
    """A FAIL whose files were made again and read as a PASS."""
    name = "continue_unload_r1"
    done.write(name, "seed0", done.rows(name, "seed0", 2))
    r = done.read(name)
    assert r["verdict"] == PASS
    done.log("reading", **json.loads(json.dumps(r)))
    done.save()
    refused(done, capsys, "read again after its verdict")


def test_a_ledger_without_its_tip_is_refused(done, capsys):
    """Its last lines could be gone, and the lines left would still follow one another."""
    done.save()
    f = done.results / "ledger.jsonl"
    f.write_text("".join(f.read_text().splitlines(True)[:-1]))
    refused(done, capsys, "put back to an earlier state")
    (done.root / "tip.json").unlink()
    refused(done, capsys, "tip.json")


def test_a_grip_count_the_run_never_kept_is_not_a_zero(done, capsys):
    done.edit("continue_unload_r1", "seed0",
              lambda d: d["rows"][50]["stats"].pop("refused_yaw"))
    e = next(e for e in done.events if e["event"] == "reading")
    again = json.loads(json.dumps(done.read("continue_unload_r1")))
    e["files"], e["reported"] = again["files"], again["reported"]
    done.save()
    refused(done, capsys, "episode 50: no count of refused_yaw")


def test_spreads_older_than_the_run_are_refused(done, capsys):
    done.save()
    os.utime(done.root / "spreads" / "nv_unload_r1_seed0.txt", (1, 1))
    refused(done, capsys, "older than nv_unload_r1_seed0's checkpoints")


@pytest.mark.parametrize("key", ["rate_95", "failure_kinds", "grips", "off_mm",
                                 "true_minus_believed_mm", "unload_peak_force_n",
                                 "unload_peak_arm_force_n", "n"])
def test_a_number_that_is_not_there_is_refused(done, capsys, monkeypatch, key):
    real = ng.report

    def without(rd, rows):
        return {k: v for k, v in real(rd, rows).items() if k != key}
    monkeypatch.setattr(ng, "report", without)
    for e in done.events:
        if e["event"] == "reading":
            del e["reported"]["seed0"][key]
    done.save()
    refused(done, capsys, key)


def test_missing_validations_are_refused(done, capsys):
    del done.facts.last("nv_unload_r2_seed0")["end"]["validations"]["2000000"]
    done.save()
    refused(done, capsys, "missing: nv_unload_r2_seed0 > validations > 2000000")


@pytest.mark.parametrize("how", ["ledger", "file", "gone"])
def test_a_verdict_its_files_do_not_give_is_refused(done, capsys, how):
    e = next(e for e in done.events if e["event"] == "reading")
    if how == "ledger":
        e["reported"]["seed0"]["rate_95"] = [0.0, 0.001]
    elif how == "file":
        done.edit("continue_unload_r1", "seed0",
                  lambda d: d["rows"][50].update(true_mm=[9.0, 0.0, 0.0]))
    else:
        (done.results / "continue_unload_r1" / "seed0.json").unlink()
    done.save()
    refused(done, capsys, "read again differ")


def test_a_changed_ledger_is_refused(done, capsys):
    done.save()
    f = done.results / "ledger.jsonl"
    f.write_text(f.read_text().replace('"hours": 2.0', '"hours": 1.0', 1))
    refused(done, capsys, "does not follow the one before it")


def test_other_rules_are_refused(done, capsys):
    done.save()
    f = done.root / "docs" / "nv_preregistration.md"
    f.write_text(f.read_text(encoding="utf-8").replace("| 565 | 10 |", "| 565 | 12 |"),
                 encoding="utf-8")
    refused(done, capsys, "nv_preregistration.md")


@pytest.mark.parametrize("how", ["no file", "a checkpoint left out", "not numbers"])
def test_a_spread_at_every_checkpoint_or_none(done, capsys, how):
    d = done.runs / "nv_unload_r1_seed0" / "checkpoints"
    d.mkdir()
    for k in (100000, 200000):
        (d / f"model_vecnormalize_{k}_steps.pkl").write_text("x")
    done.save()
    f = done.root / "spreads" / "nv_unload_r1_seed0.txt"
    if how == "no file":
        f.unlink()
    elif how == "a checkpoint left out":
        f.write_text("".join(f.read_text().splitlines(True)[1:]))
    else:
        f.write_text(f.read_text().replace("40.0", '"wide"', 1))
    refused(done, capsys, "nv_unload_r1_seed0")


def test_every_checkpoint_has_its_line(done):
    d = done.runs / "nv_unload_r1_seed0" / "checkpoints"
    d.mkdir()
    (d / "model_vecnormalize_100000_steps.pkl").write_text("x")
    page(done)
    other = (done.root / "docs" / "nv_results_spreads.md").read_text(encoding="utf-8")
    assert "| 100000 | 12.5 | 40 |" in other and "| final | 13.5 | 40 |" in other


@pytest.mark.parametrize("old, new, why", [
    ("Rounds begun", "TODO", None),
    ("I stopped", "{{who}} stopped", None),
    ("- **Simulation only.**", "-", "simulation only"),
    ("**What this does", "TBD **What this does", "a placeholder is left"),
    ("**What this does", "{{nobody}} **What this does", "nothing for {{nobody}}"),
    ("**What this does", ng.CLAIM + " **What this does", "a claim this result does not allow"),
    ("<!-- block: unload.stop_seed0 -->", "<!-- block: x -->", "no block 'unload.stop_seed0'")])
def test_the_template_is_held_to_the_rules(done, capsys, tmp_path, old, new, why):
    done.save()
    t = F.TEMPLATE.read_text(encoding="utf-8")
    assert old in t
    f = tmp_path / "template.md"
    f.write_text(t.replace(old, new), encoding="utf-8")
    if why is None:                                        # (a block this outcome does not use)
        assert done.run(template=f) == 0
    else:
        refused(done, capsys, why, template=f)


def test_it_loads_no_simulator(done):
    done.save()
    code = ("import runpy, sys\n"
            "sys.argv = sys.argv[1:]\n"
            "try:\n    runpy.run_path(sys.argv[0], run_name='__main__')\n"
            "except SystemExit as e:\n    assert e.code == 0, e.code\n"
            "assert not {'mujoco', 'torch', 'stable_baselines3'} & set(sys.modules)\n")
    r = subprocess.run([sys.executable, "-c", code, ROOT / "scripts" / "nv_fill_results.py",
                        "--root", done.root, "--tip", done.root / "tip.json", "--spreads",
                        done.root / "spreads"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert "**Missed (2 rounds used).**" in r.stdout


def test_a_running_job_or_a_page_that_is_there_is_refused(done, capsys):
    out = done.root / "docs" / "nv_results.md"
    page(done)
    assert done.run("--write") == 2 and "there already" in capsys.readouterr().err
    out.unlink()
    assert done.run() == 0 and not out.exists()            # (without --write it only prints)
    refused(done, capsys, "the rules have ended", "--interim")
    done.start("ruleoff_unload_r1/rule_off_seed0")
    done.save()
    refused(done, capsys, "still running")


def test_v42s_place_has_no_wording(w, capsys):
    w.unload()
    w.verdict("step5_r1", PASS)
    w.save()
    refused(w, capsys, "v4.2's place did not stand")


@pytest.mark.parametrize("x, border, said", [
    (-0.5, -0.5, "−0.500"), (-0.4996, -0.5, "−0.499600000"), (-0.5004, -0.5, "−0.500400000"),
    (-0.0002, 0.0, "−0.000200000"), (-1.2344, -0.5, "−1.234"), (0.3, 0.0, "+0.300")])
def test_no_time_is_rounded_onto_its_border(x, border, said):
    assert F.secs(x, border) == said
