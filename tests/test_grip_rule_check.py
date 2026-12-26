"""probes/grip_rule_check.py (the next version's week-1 check W2): its episodes, counts and verdict
on made-up rows. No simulation."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))
sys.path.insert(0, str(ROOT / "tests"))

import grip_rule_check as gc  # noqa: E402
import window_place_check as wp  # noqa: E402


def good(d: dict) -> dict:
    if d["group"] == "held_start":
        return {**d, "tester": "TA", "missed": 0, "held": True}
    grip = {"start": {"height_mm": -1.2}, "hold": {"height_mm": -0.9}, "result": "held"}
    return {**d, "tester": "TA", "success": True, "failure": None, "grips": [grip], "stats": {},
            "present": {"success": True, "failure": None}}


def rows(lower=0, refuse=None, fail=None, present=None):
    """The check's rows, the first k of a group refused (failed, or badly presented after them)."""
    out = [good(d) for d in gc.design(lower)]
    for g in gc.GROUPS:
        rs = [r for r in out if r["group"] == g]
        a, b, c = ((x or {}).get(g, 0) for x in (refuse, fail, present))
        for r in rs[:a]:
            r["stats"] = {"hold_rejected_height": 1}
        for r in rs[a:a + b]:
            r.update(success=False, failure="jammed", present=None)
        for r in rs[a + b:a + b + c]:
            r["present"] = {"success": False, "failure": "off_front"}
    return out


def test_the_design_is_the_texts_and_its_seeds_are_free():
    d = gc.design()
    assert [sum(r["group"] == g for r in d) for g in (*gc.GROUPS, "held_start")] == [
        200, 100, 100, 100]
    assert [r["i"] for r in d] == list(range(500))
    seeds = [r["reset_seed"] for r in d] + [r["present_seed"] for r in d if "present_seed" in r]
    for k in (1, 2, 3):
        e = gc.design(k)
        assert len(e) == 100 and {r["group"] for r in e} == {"high_edge"}
        assert e[0]["aim_mm"] == pytest.approx(0.65 - 0.1 * k)
        assert min(r["reset_seed"] for r in e) >= 815000
        assert max(r["present_seed"] for r in e) <= 815999
        seeds += [r["reset_seed"] for r in e] + [r["present_seed"] for r in e]
    assert len(set(seeds)) == len(seeds) == 900 + 600
    assert not set(seeds) & set(range(810000, 811324))              # the first version's and W3's
    for s in seeds:
        assert wp.seed_problems(s, 1) == []


def test_the_rule_is_the_tested_one_with_the_new_window_and_only_the_top_start_limit_moves():
    from test_unload_grip_rule import RULE as FIRST
    RULE = {**FIRST, "grip_low": -0.0015, "grip_high": -0.0008, "held_start_height": -0.00115}
    assert gc.rule() == RULE
    for k in (1, 2, 3):
        r = gc.rule(k)
        assert r.pop("grip_high") == pytest.approx(-0.0008 - 0.0001 * k)
        assert r == {x: v for x, v in RULE.items() if x != "grip_high"}
    with pytest.raises(ValueError):
        gc.rule(4)


def test_every_bar_is_the_texts():
    at = dict(normal=3, low_edge=3, high_edge=3), dict(normal=3, low_edge=2, high_edge=2)
    assert gc.verdict(rows(refuse=at[0], fail=at[1]))["verdict"] == "PASS"
    assert gc.verdict(rows(refuse=at[0], present=at[1]))["verdict"] == "PASS"
    for g in gc.GROUPS:
        over = gc.verdict(rows(refuse={g: 4}))
        assert over["verdict"] == ("LOWER TOP LIMIT" if g == "high_edge" else "USER DECIDES")
        for how in ("fail", "present"):
            v = gc.verdict(rows(**{how: {g: at[1][g] + 1}}))
            assert v["verdict"] == "USER DECIDES" and v["why"][0].startswith(g)
        assert gc.verdict(rows(fail={g: 1}, present={g: at[1][g]}))["verdict"] == "USER DECIDES"


def test_only_a_miss_of_the_top_edge_on_refusals_alone_lowers_the_limit():
    v = gc.verdict(rows(refuse={"high_edge": 4}))
    assert v["next"] == "--lower 1"
    assert gc.verdict(rows(refuse={"high_edge": 4, "normal": 4}))["verdict"] == "USER DECIDES"
    assert gc.verdict(rows(refuse={"high_edge": 4}, fail={"high_edge": 3}))["verdict"] == \
        "USER DECIDES"
    assert gc.verdict(rows(1, refuse={"high_edge": 4}), 1)["next"] == "--lower 2"
    assert gc.verdict(rows(3, refuse={"high_edge": 4}), 3)["verdict"] == "USER DECIDES"
    assert gc.verdict(rows(2), 2)["verdict"] == "PASS"


@pytest.mark.parametrize("key", gc.REFUSALS)
def test_every_refusal_and_rejection_counts_and_a_refused_episode_is_not_also_a_failure(key):
    r = good(gc.design()[0])
    assert not gc.refused(r)
    r["stats"] = {key: 2}
    assert gc.refused(r)
    r.update(success=False, failure="jammed")
    t = gc.group_table([r])
    assert (t["refused"], t["failed"], t["refused_and_failed"]) == (1, 0, 1)


def test_the_refusals_are_all_the_environments_counters():
    from polypanda.environments.cell_unload import GRIP_RULE_STATS
    want = {k for k in GRIP_RULE_STATS if k.startswith(("refused_", "hold_rejected_"))}
    assert set(gc.REFUSALS) == want | {"grip_moving"}


def test_missing_or_other_rows_give_no_verdict():
    full = rows()
    assert gc.verdict(full[:-1])["verdict"] == "INCOMPLETE"
    assert gc.verdict(full, lower=1)["verdict"] == "INCOMPLETE"
    assert gc.verdict(full[1:] + full[:1])["verdict"] == "INCOMPLETE"
    assert gc.verdict(full, rehearsal=True)["verdict"] is None


def test_an_episode_that_crashed_twice_is_a_failure_and_the_tables_take_it():
    full = rows()
    for k in range(4):
        full[k] = gc.crashed(gc.design()[k])
    assert gc.verdict(full)["verdict"] == "USER DECIDES"
    full[-1] = gc.crashed(gc.design()[-1])
    v = gc.verdict(full)
    assert "Held training starts let go (not judged): 1 of 100" in gc.markdown(full, v)
    json.dumps(gc.group_table(full[:200]))


def test_the_rise_while_closing_is_the_hold_less_the_start():
    t = gc.group_table(rows()[:200])
    assert t["rise_mm"]["TA"]["median"] == pytest.approx(0.3)
    assert t["rise_mm"]["TB"] is None


def test_a_real_run_needs_its_commit_and_takes_no_rehearsal_settings(tmp_path, capsys):
    assert gc.main(["--out-dir", str(tmp_path / "a"), "--dry-run"]) == 2
    assert "--commit" in capsys.readouterr().out
    assert gc.main(["--out-dir", str(tmp_path / "a"), "--dry-run", "--n", "3"]) == 2
    assert gc.main(["--out-dir", str(tmp_path / "a"), "--dry-run", "--rehearsal", "--n", "3",
                    "--seed0", "810000"]) == 2
    assert gc.main(["--out-dir", str(tmp_path / "a"), "--dry-run", "--rehearsal", "--n", "3",
                    "--seed0", "990000"]) == 0
    assert not (tmp_path / "a").exists()
