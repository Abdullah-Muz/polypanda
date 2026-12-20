"""The v4.3 cell model (polypanda.scheduling): fitted times, the model against v4.1's physics,
bookkeeping, retests, and the searches' guarantees."""

import glob

import numpy as np
import pytest

from polypanda.scheduling.cell import CONV, Cell, Scenario, Shift, play
from polypanda.scheduling.rules import Rule, all_rules
from polypanda.scheduling.search import Lookahead, cost, exact_best, makespan_bound, offline_best
from polypanda.scheduling.timing import TESTERS, collect, fit

FINAL = "results/v4/test_cell/v41_cell_final"
V43 = Scenario(name="t", n_modules=10, test_s=(60.0, 240.0), p_false_fail=0.10, retest=True,
               buffer=2)


@pytest.fixture(scope="module")
def tm():
    s = sorted(glob.glob(f"{FINAL}/scripted*.json"))
    lr = sorted(glob.glob(f"{FINAL}/learned*.json"))
    if not s or not lr:
        pytest.skip("the v4.1 final shifts are not in this checkout")
    return fit(s, "scripted", collect(lr))


def test_fit_has_every_time(tm):
    for k in TESTERS:
        assert tm.open[k] and tm.close[k] and tm.load[k]
        assert tm.unload[k] > 0 and tm.vision[k] > 0
        for src in ("infeed", "vision", "tray", "bin", "home", *TESTERS):
            assert tm.drive[src][k] > 0
    assert {"pass", "fail", "rework"} <= set(tm.sort)
    assert 0 < tm.p_bad < 0.2


def test_model_matches_v41_scripted_shifts(tm):
    ks = [play(Shift(Scenario(n_modules=30), tm, s), Rule("lw", "imm")).kpis()
          for s in range(100)]
    jph = 3600 * sum(k["judged"] for k in ks) / sum(k["makespan_s"] for k in ks)
    assert abs(jph / tm.observed["modules_per_hour"] - 1) < 0.03
    util = np.mean([k["utilization"] for k in ks])
    assert abs(util / tm.observed["utilization_mean"] - 1) < 0.05


def test_same_seed_same_shift_and_every_module_accounted(tm):
    for r in all_rules(3):
        a = play(Shift(V43, tm, 3), Rule(r.choice, r.load, 3)).kpis()
        b = play(Shift(V43, tm, 3), Rule(r.choice, r.load, 3)).kpis()
        assert a == b
        assert a["judged"] + a["not_tested"] == V43.n_modules


def test_retest_goes_to_another_tester(tm):
    found = 0
    for s in range(30):
        c = play(Shift(V43, tm, s), Rule("lw", "imm"), trace=True)
        first = {}
        for e in c.trace:
            if e[0] != "serve" or e[3] is None:
                continue
            _, k, src, m, _ = e
            if src == CONV:
                first[m] = k
            else:
                found += 1
                assert first[m] != k
    assert found > 0


def test_no_retest_means_none(tm):
    c = play(Shift(V43.with_(retest=False), tm, 1), Rule("lw", "imm"))
    assert c.retests == 0 and c.skipped == 0


def test_offline_beats_rules_and_bound_holds(tm):
    sh = Shift(V43, tm, 7)
    off = offline_best(sh, 4)
    for r in all_rules(7):
        if r.choice != "rnd":
            assert cost(off) <= cost(play(sh, r)) + 1e-9
    assert max(makespan_bound(sh).values()) <= off.t + 1e-6


def test_exact_is_no_worse_than_the_beam(tm):
    sh = Shift(V43.with_(n_modules=6), tm, 2)
    ex, _, complete = exact_best(sh)
    assert complete
    assert cost(ex) <= cost(offline_best(sh, 4)) + 1e-9


def test_lookahead_imagines_only_the_unseen(tm):
    sh = Shift(V43, tm, 5)
    c = Cell(sh)
    for _ in range(4):
        c.act(Rule("lw", "imm")(c))
    b = sh.believed(c, np.random.default_rng(0))
    assert b.fam[: c.conv + 1] == sh.fam[: c.conv + 1]
    assert b.nominal == sh.nominal
    k = play(sh, Lookahead(samples=2, seed=5)).kpis()
    assert k["judged"] + k["not_tested"] == V43.n_modules


def test_a_drive_the_fit_lacks_is_taken_as_the_physics_controller_takes_it(tm):
    """A cell lock's fit can lack drives between testers (its development shifts never made
    them; the fitter estimates only a tester's drive to itself): 4 of the 13 fits of the void
    4a1e48c stage did, and every rule raised KeyError 'TA' on such a fit. With no drive between
    two testers at all (nothing to estimate one from: rule (c) of cell.missing_drive), the
    model, svf and ect take such a drive as the physics controller does (the longest drive from
    the PASS tray); a drive the fit has is unchanged."""
    import copy

    from polypanda.scheduling.cell import drive_s
    from polypanda.scheduling.rules import SvfWithout, visit_time

    lack = copy.deepcopy(tm)
    for a in TESTERS:
        for b in TESTERS:
            if a != b:
                del lack.drive[a][b]
    longest = max(tm.drive["tray"].values())
    assert drive_s(lack, "TB", "TA") == longest
    assert drive_s(lack, "TB", "TB") == tm.drive["TB"]["TB"]
    assert drive_s(lack, "infeed", "TA") == tm.drive["infeed"]["TA"] == drive_s(tm, "infeed", "TA")
    for rule in [*all_rules(5), SvfWithout(1)]:
        c = play(Shift(V43, lack, 5), rule)
        k = c.kpis()
        assert k["judged"] + k["not_tested"] == V43.n_modules, rule.name
    c = Cell(Shift(V43, lack, 5))
    c.loc = "TB"
    assert visit_time(c, 0, CONV) == pytest.approx(
        visit_time(Cell(Shift(V43, tm, 5)), 0, CONV) - tm.drive["home"]["TA"] + longest)


def _without(tm, *pairs):
    import copy

    lack = copy.deepcopy(tm)
    for a, b in pairs:
        del lack.drive[a][b]
    return lack


def test_a_missing_drive_between_testers_is_its_reverse(tm):
    """(a) A drive X->Y the fit lacks is the fitted Y->X (the rail drive is symmetric): the 4
    cells of the v4.2 cell lock 27b1b08 that lack TB->TA or TA->TC all have the reverse."""
    from polypanda.scheduling.cell import REVERSE, drive_s, missing_drive

    lack = _without(tm, ("TB", "TA"), ("TA", "TC"))
    assert missing_drive(lack, "TB", "TA")[:2] == (tm.drive["TA"]["TB"], REVERSE)
    assert drive_s(lack, "TB", "TA") == tm.drive["TA"]["TB"]
    assert drive_s(lack, "TA", "TC") == tm.drive["TC"]["TA"]
    assert drive_s(lack, "TC", "TA") == tm.drive["TC"]["TA"]          # (fitted: unchanged)


def test_a_missing_drive_and_its_reverse_are_a_rail_estimate(tm):
    """(b) Neither X->Y nor Y->X fitted: the mean of the fit's drives between two testers over
    the nearest rail distance, plus the rail time of the difference (the infeed's drives), as the
    v4.2 fit estimates a drive from the PASS tray (docs/v4_2_cell.md section 18)."""
    from polypanda.scheduling.cell import RAIL, drive_s, missing_drive

    d, inf = tm.drive, tm.drive["infeed"]
    # 0.45 m with others at 0.45 m: their mean, no correction
    lack = _without(tm, ("TB", "TA"), ("TA", "TB"))
    v, rule, how = missing_drive(lack, "TB", "TA")
    assert rule == RAIL and how == "mean of drive TB->TC, drive TC->TB"
    assert v == pytest.approx(round((d["TB"]["TC"] + d["TC"]["TB"]) / 2, 3))
    assert drive_s(lack, "TA", "TB") == v
    # 0.9 m with only 0.45 m drives left: their mean plus the rail time of 0.45 m
    lack = _without(tm, ("TA", "TC"), ("TC", "TA"))
    v, rule, how = missing_drive(lack, "TA", "TC")
    near = [d["TA"]["TB"], d["TB"]["TA"], d["TB"]["TC"], d["TC"]["TB"]]
    assert rule == RAIL and how.endswith("+ 0.45 m of rail")
    assert v == pytest.approx(round(float(np.mean(near)) + inf["TA"] - inf["TB"], 3))
    # 0.45 m with only 0.9 m drives left: less the rail time of 0.45 m
    lack = _without(tm, ("TA", "TB"), ("TB", "TA"), ("TB", "TC"), ("TC", "TB"))
    v, rule, how = missing_drive(lack, "TC", "TB")
    assert rule == RAIL
    assert how == "mean of drive TA->TC - 0.45 m of rail, drive TC->TA - 0.45 m of rail"
    assert v == pytest.approx(round((d["TA"]["TC"] + d["TC"]["TA"]) / 2
                                    - (inf["TA"] - inf["TB"]), 3))


def test_a_missing_drive_with_nothing_to_estimate_it_from_is_the_fallback(tm):
    """(c) No reverse and no rail estimate (no drive between two testers, or no infeed drive
    for a rail difference), or a place that is not a tester: the longest drive from the PASS
    tray, the physics controller's planning rule (dcb1c45)."""
    from polypanda.scheduling.cell import FALLBACK, missing_drive

    longest = max(tm.drive["tray"].values())
    pairs = [(a, b) for a in TESTERS for b in TESTERS if a != b]
    assert missing_drive(_without(tm, *pairs), "TB", "TA")[:2] == (longest, FALLBACK)
    lack = _without(tm, ("TA", "TB"), ("TB", "TA"), ("TB", "TC"), ("TC", "TB"))
    del lack.drive["infeed"]["TB"]                     # (the rail time of 0.45 m unknown)
    assert missing_drive(lack, "TC", "TB")[:2] == (longest, FALLBACK)
    lack = _without(tm, ("home", "TB"))
    assert missing_drive(lack, "home", "TB")[:2] == (longest, FALLBACK)


def test_the_fit_derived_timing_records_which_rule_supplied_each_drive(tm, tmp_path):
    """cell_timings.read_timing fills every drive between two testers the fit lacks and records
    each, with its rule, in the Timing's `estimated`; a raw Timing (the physics controller's
    `Timing.read`) gives the same numbers through `drive_s` and the observation; a complete fit
    is unchanged."""
    import copy

    from polypanda.scheduling.cell import complete_tester_drives, drive_s
    from polypanda.scheduling.cell_timings import read_timing
    from polypanda.scheduling.observation import expected_visit, state_of
    from polypanda.scheduling.rules import visit_time

    lack = _without(tm, ("TB", "TA"), ("TA", "TC"), ("TC", "TA"))
    p = tmp_path / "lack.json"
    lack.save(p)
    got = read_timing(p)
    notes = [e for e in got.estimated if e.startswith("v4.3 drive")]
    rail = ("mean of drive TA->TB + 0.45 m of rail, drive TB->TC + 0.45 m of rail, "
            "drive TC->TB + 0.45 m of rail [rail]")
    assert notes == [
        f"v4.3 drive TA->TC = {got.drive['TA']['TC']} s: {rail}",
        f"v4.3 drive TB->TA = {tm.drive['TA']['TB']} s: drive TA->TB (the rail drive is "
        "symmetric) [reverse]",
        f"v4.3 drive TC->TA = {got.drive['TC']['TA']} s: {rail}"]
    assert got.drive["TA"]["TC"] == got.drive["TC"]["TA"]
    # (b) from the fit's own drives: TB->TA's reverse estimate is not one of its inputs
    assert got.drive["TA"]["TC"] == pytest.approx(round(float(np.mean(
        [tm.drive["TA"]["TB"], tm.drive["TB"]["TC"], tm.drive["TC"]["TB"]]))
        + tm.drive["infeed"]["TA"] - tm.drive["infeed"]["TB"], 3))
    assert complete_tester_drives(got) == []           # (once only)
    for a in TESTERS:
        for b in TESTERS:
            assert drive_s(lack, a, b) == got.drive[a][b]
    c_raw, c_got = Cell(Shift(V43, lack, 5)), Cell(Shift(V43, got, 5))
    c_raw.loc = c_got.loc = "TB"
    for k in range(3):
        assert visit_time(c_raw, k, CONV) == visit_time(c_got, k, CONV)
        assert (expected_visit(state_of(c_raw), lack, k, CONV)
                == expected_visit(state_of(c_got), got, k, CONV))
    full = copy.deepcopy(tm)
    assert complete_tester_drives(full) == [] and full.drive == tm.drive
    assert full.estimated == tm.estimated
