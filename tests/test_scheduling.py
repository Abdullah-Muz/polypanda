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
    4a1e48c stage did, and every rule raised KeyError 'TA' on such a fit. The model, svf and
    ect now take such a drive as the physics controller and the observation do (the longest
    drive from the PASS tray); a drive the fit has is unchanged."""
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
