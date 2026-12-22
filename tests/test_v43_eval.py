"""v4.3: the scheduler's evaluation core (scheduling/v43_eval.py), the scheduler lock's checks
(scheduling/v43_lock.py) and decision 4's "svf without one tester" (scheduling/rules.SvfWithout).

Every Timing here is a PLACEHOLDER fixture (tests/data/placeholder_timing_*.json, labelled):
nothing here is a baseline or a result. Only development-set shifts are played; held-out seeds
appear only to show they are refused before anything is played."""

import json
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v42_cell as vc
from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling import v43_lock as lk
from polypanda.scheduling.cell import Shift, play
from polypanda.scheduling.cell_timings import read_timing
from polypanda.scheduling.disturb import Block, DisturbedCell
from polypanda.scheduling.rules import Rule, SvfWithout

ROOT = Path(__file__).resolve().parents[1]
PH = ("tests/data/placeholder_timing_a.json", "tests/data/placeholder_timing_b.json")


@pytest.fixture(scope="module")
def dev():
    return ev.load_set("dev")


@pytest.fixture(scope="module")
def cells():
    return ev.resolve_cells([], PH, smoke=True)


# --- svf without one tester (decision 4) ---------------------------------------------------------
@pytest.mark.parametrize("variant", ["s45", "v43"])
@pytest.mark.parametrize("skip", [0, 1, 2])
def test_svf_without_a_tester_never_serves_it(dev, variant, skip):
    tm = read_timing(ROOT / PH[0], allow_placeholder=True)
    s = dev["shifts"][0]
    sh = Shift(ev.scenario_of(variant, s["n_modules"]), tm, s["shift_seed"])
    c = play(sh, SvfWithout(skip), trace=True)
    served = {e[1] for e in c.trace if e[0] == "serve"}
    assert skip not in served and served == {0, 1, 2} - {skip}
    assert c.judged + c.not_tested == s["n_modules"]
    assert SvfWithout(skip).name == f"svf-imm-no{'ABC'[skip]}"
    with pytest.raises(ValueError):
        SvfWithout(3)


@pytest.mark.parametrize("name", [f"svf-{ld}-no{t}" for ld in ("imm", "bat") for t in "ABC"])
def test_every_svf_without_name_builds_its_rule(name):
    """The six names the baselines and the one-shot run (RULE_NAMES) build the rule they name."""
    p = ev.make_player(name, 2_100_000)
    assert isinstance(p, SvfWithout) and p.name == name and name in ev.RULE_NAMES
    assert (p.skip, p.load) == ("ABC".index(name[-1]), name.split("-")[1])


@pytest.mark.parametrize("load", ["imm", "bat"])
def test_svf_without_a_tester_is_svf_where_svf_picks_another(dev, load):
    """At every decision where svf (same load, same state) picks another tester, the rule makes
    svf's visit exactly; and it never serves its tester on an unblocked shift. (Checked per
    decision: on the PLACEHOLDER fixtures svf serves all three testers in every shift tried, so
    comparing whole shifts "where svf never picks the tester" would compare nothing.) S-v43, so
    retests make the two loads differ."""
    tm = read_timing(ROOT / PH[0], allow_placeholder=True)
    svf, same = Rule("svf", load), 0
    for s in dev["shifts"][:2]:
        sh = Shift(ev.scenario_of("v43", s["n_modules"]), tm, s["shift_seed"])
        for skip in range(3):
            rule = SvfWithout(skip, load)

            def checked(c, rule=rule, skip=skip):
                nonlocal same
                a, ref = rule(c), svf(c)
                if ref[0] != skip:
                    assert a == ref
                    same += 1
                return a

            c = play(sh, checked, trace=True)
            assert skip not in {e[1] for e in c.trace if e[0] == "serve"}
            assert c.judged + c.not_tested == s["n_modules"]
    assert same > 0


@pytest.mark.parametrize("skip", [0, 1, 2])
def test_svf_without_a_tester_serves_it_only_when_nothing_else_can_be_done(skip):
    """With another tester blocked (the stretch set's case; the one-shot runs the rules there), a
    parked module may have nowhere left but the skipped tester: only then is it served, and the
    shift still finishes with every module accounted for."""
    tm = read_timing(ROOT / PH[1], allow_placeholder=True)
    rule, fallbacks = SvfWithout(skip), 0
    for seed in range(2_100_000, 2_100_010):                        # (development seeds)
        c = DisturbedCell(Shift(ev.scenario_of("v43", 30), tm, seed), Block((skip + 1) % 3, 6))
        while not c.finished:
            k, src = rule(c)
            if k == skip:
                assert not any(c.has_work(j) for j in range(3) if j != skip)
                fallbacks += 1
            c.act((k, src))
        kp = c.kpis()
        assert kp["judged"] + kp["not_tested"] + kp["lost"] == 30
    assert fallbacks > 0


# --- the players and the runs --------------------------------------------------------------------
def test_every_named_rule_plays_a_dev_shift(dev):
    tm = read_timing(ROOT / PH[1], allow_placeholder=True)
    s = dev["shifts"][0]
    assert len(ev.RULE_NAMES) == 18 and set(ev.BAR_CANDIDATES) <= set(ev.RULE_NAMES)
    for name in ev.RULE_NAMES:
        for v in ev.VARIANTS:
            k = ev.play_one(name, v, tm, s)
            assert k["judged"] + k["not_tested"] == s["n_modules"]


def test_the_searches_play_a_dev_shift(dev):
    tm = read_timing(ROOT / PH[0], allow_placeholder=True)
    s = dev["shifts"][0]
    svf = ev.play_one("svf-imm", "s45", tm, s)
    look = ev.play_one("look8", "s45", tm, s)
    off = ev.play_one("offline", "s45", tm, s)
    assert off["makespan_s"] <= svf["makespan_s"] + 1e-9        # (the pilot includes svf)
    assert look["judged"] + look["not_tested"] == s["n_modules"]


def test_the_variants():
    assert ev.JUDGED == ("s45", "v43")
    assert ev.scenario_of("v43", 30).p_false_fail == 0.05          # judged at 5 % (2026-12-10)
    assert ev.scenario_of("v43_ff02", 30).p_false_fail == 0.02
    assert ev.scenario_of("v43_ff10", 40).p_false_fail == 0.10
    assert ev.scenario_of("s45", 40).test_s is None and not ev.scenario_of("s45", 40).retest
    assert ev.scenario_of("v43_cv15", 120, stretch=True).test_cv == 0.15
    assert ev.scenario_of("v43_spread25", 120, stretch=True).tester_spread == 0.25
    with pytest.raises(ValueError):
        ev.scenario_of("v43_cv15", 30)                    # (a stretch setting only there)


def test_held_out_seeds_are_refused_before_anything_is_played(cells):
    """Final and stretch seeds (here only their numbers: nothing is played) are refused unless
    held_out=True, which only the one-shot evaluator passes after its checks."""
    final = [{"shift_seed": 2_200_000, "n_modules": 30, "block": None}]
    stretch = [{"shift_seed": 2_300_005, "n_modules": 120, "block": None}]
    for shifts in (final, stretch):
        with pytest.raises(ValueError, match="held out"):
            ev.run(["svf-imm"], cells, ["s45"], shifts)
    assert ev.DIGESTS == {"dev": "2d2b43967615", "final": "f994d06b39d1",
                          "stretch": "ca9e64dde066"}


def test_a_run_is_deterministic_and_parallel_safe(dev, cells):
    shifts = [dev["shifts"][i] for i in ev.subset(dev["shifts"], 2)]
    players = ["svf-imm", "rnd-imm", "cyc-bat", "svf-imm-noB"]
    a = ev.run(players, cells, ["s45", "v43"], shifts, jobs=1)
    b = ev.run(players, cells, ["s45", "v43"], shifts, jobs=2)
    for v in a:
        for c in a[v]:
            for p in players:
                assert a[v][c][p]["digest"] == b[v][c][p]["digest"]
                assert len(a[v][c][p]["per_shift"]["jph"]) == 4
    assert [s["n_modules"] for s in shifts] == [30, 30, 40, 40]


def test_cells_resolve_only_from_the_cell_lock_unless_smoke(monkeypatch):
    """Before the v4.2 cell lock, a cell name is refused. From the cell lock commit on, it
    resolves to the lock's file and sha256, and the state before it is checked with the cell
    lock emptied."""
    with pytest.raises(ValueError, match="--smoke only"):
        ev.resolve_cells([], PH, smoke=False)
    with pytest.raises(ValueError, match="not cell names"):
        ev.resolve_cells(["fair"], [], smoke=True)
    lock = vc.visit_times_lock("fair")
    if lock is not None:                                   # (the cell lock commit and after)
        (c,) = ev.resolve_cells(["fair"], [], smoke=False)
        assert (c.name, c.path, c.sha256) == ("fair", lock["file"], lock["sha256"])
        assert not c.placeholder
    monkeypatch.setattr(vc, "DEFINITIONS", vc.DEFINITIONS | {"cell_lock": {"visit_times": {}}})
    with pytest.raises(RuntimeError, match="cell lock"):
        ev.resolve_cells(["fair"], [], smoke=False)        # (the cell lock lists nothing yet)
    c = ev.resolve_cells([], PH, smoke=True)
    assert all(x.placeholder for x in c) and len({x.sha256 for x in c}) == 2


# --- statistics and the judgement (section 7.2) --------------------------------------------------
def test_wilson_and_the_sign_test():
    lo, hi = ev.wilson(297, 300)
    assert 0.97 < lo < 0.99 < hi <= 1.0
    assert ev.wilson(0, 0) == (0.0, 1.0)
    assert ev.sign_test(0, 0) == 1.0
    assert ev.sign_test(5, 5) == 1.0
    assert ev.sign_test(0, 6) == pytest.approx(2 / 64)
    assert ev.sign_test(9, 1) == ev.sign_test(1, 9) == pytest.approx(22 / 1024)


def _pair(diff_pct, n=400, seed=0, noise=0.2):
    rng = np.random.default_rng(seed)
    bar = 40 + rng.normal(0, 1, n)
    pol = bar * (1 + (diff_pct + rng.normal(0, noise, n)) / 100)
    return pol, bar


def test_the_verdicts():
    z = np.zeros(400)
    pol, bar = _pair(+1.0)
    assert ev.judge(pol, bar, z, z)["verdict"] == "win"
    pol, bar = _pair(0.0)
    r = ev.judge(pol, bar, z, z)
    assert r["verdict"] == "tie" and r["S1"]["met"] and not r["S2"]["met"]
    pol, bar = _pair(-1.0)
    assert ev.judge(pol, bar, z, z)["verdict"] == "miss"          # S1's margin
    pol, bar = _pair(+1.0)
    r = ev.judge(pol, bar, z + 0.1, z)                              # skips 0.1 per shift above
    assert not r["S3"]["met"] and r["verdict"] == "miss"
    # the sign test: tiny losses on most shifts, inside the margin, still miss S1
    bar = np.full(400, 40.0)
    pol = bar.copy()
    pol[:300] *= 0.999
    pol[300:] *= 1.002
    r = ev.judge(pol, bar, z, z)
    assert r["S1"]["ci95_%"][0] > ev.S1_MARGIN and r["S1"]["sign_test_p"] < 0.05
    assert not r["S1"]["met"] and r["verdict"] == "miss"
    assert r["S1"]["better_share_wilson_95"][1] < 0.5
    assert r["S1"]["interval_met"] and not r["S1"]["sign_met"]


# --- S1's sign clause with the 55 % margin (option (e), decided by the user on 2026-12-19) ------
def _split(n: int, worse: int, down: float = 0.1, up: float = 0.1) -> tuple:
    """n shifts against a flat bar of 40: `worse` of them `down` % below it, the rest `up` %
    above (numbers that survive summarize_rows' rounding)."""
    bar = np.full(n, 40.0)
    pol = bar.copy()
    pol[:worse] *= 1 - down / 100
    pol[worse:] *= 1 + up / 100
    return pol, bar


def test_s1_sign_clause_margin_boundary():
    # the analysis's threshold (v4_3_verdict_rule_options.md section 4): 2,263 of 4,000 misses
    assert ev.S1_WORSE_SHARE == 0.55 and ev.S1_SIGN_ALPHA == 0.025
    assert ev.worse_share_limit(4000) == 2263
    for n in (400, 4000, 28000):
        k = ev.worse_share_limit(n)
        assert ev.worse_share_p(k, n) <= ev.S1_SIGN_ALPHA < ev.worse_share_p(k - 1, n)
    assert ev.worse_share_p(0, 0) == 1.0 and ev.worse_share_p(0, 10) == 1.0
    z = np.zeros(4000)
    for worse, met in ((2262, True), (2263, False)):
        pol, bar = _split(4000, worse)
        r = ev.judge(pol, bar, z, z)
        s1 = r["S1"]
        assert s1["interval_met"] and s1["ci95_%"][0] > ev.S1_MARGIN
        assert (s1["sign_met"], s1["met"]) == (met, met), (worse, s1)
        assert s1["worse"] == worse and s1["worse_share_limit"] == 2263
        assert r["verdict"] == ("tie" if met else "miss")
    # as written before 2026-12-19 (two-sided sign test, no margin), 2,262 of 4,000 worse
    # (56.6 %) and even 2,063 (51.6 %) missed: a level scheduler failed on noise
    assert ev.sign_test(2063, 1937) < ev.ALPHA
    r = ev.judge(*_split(4000, 2063), z, z)
    assert r["S1"]["met"] and r["verdict"] == "tie"
    # small frequent losses, rare large gains: 56 % of shifts worse, mean about +0.6 %: a win
    r = ev.judge(*_split(4000, 2240, down=0.1, up=1.5), z, z)
    assert r["S1"]["met"] and r["S2"]["met"] and r["verdict"] == "win"


def _summary(jph, skipped=None, index="all", lengths=None):
    rows = [{"judged_per_hour": j, "skipped_retests": s, "makespan_s": 1.0, "not_tested": 0}
            for j, s in zip(jph, skipped if skipped is not None else [0] * len(jph),
                            strict=True)]
    out = ev.summarize_rows(rows)
    out["index"] = index
    if lengths is not None:
        out["lengths"] = lengths
    return out


def test_the_bar_is_the_best_candidate_ties_to_svf():
    base = {p: _summary([40.0, 40.0]) for p in ev.RULE_NAMES}
    res = {"s45": {"a": dict(base), "b": dict(base)}}
    res["s45"]["b"]["svf-imm-noB"] = _summary([41.0, 41.0])
    res["s45"]["b"]["rnd-bat"] = _summary([45.0, 45.0])               # (not a candidate)
    assert ev.choose_bar(res) == {"s45": {"a": "svf-imm", "b": "svf-imm-noB"}}
    assert ev.best_rule_after_the_fact(res, "s45", "b") == "rnd-bat"
    del res["s45"]["a"]["ect-imm"]
    with pytest.raises(ValueError, match="every bar candidate"):
        ev.choose_bar(res)


def test_judge_seed_pools_cells_and_reads_each_cell():
    n = 200
    lengths = [30] * 100 + [40] * 100
    rules, policy = {}, {}
    for c, d in (("a", 1.0), ("b", -2.0)):
        pol, bar = _pair(d, n=n, seed=1)
        rules[c] = {p: _summary(list(bar), lengths=lengths) for p in ev.RULE_NAMES}
        rules[c]["look8"] = _summary(list(bar[:10]), index=list(range(10)))
        policy[c] = _summary(list(pol), lengths=lengths)
    bar = {"s45": {"a": "svf-imm", "b": "svf-imm"}}
    j = ev.judge_seed({"s45": policy}, {"s45": rules}, bar, ["s45"])["s45"]
    assert j["judged"] and j["per_cell"]["a"]["verdict"] == "win"
    assert j["per_cell"]["b"]["verdict"] == "miss"
    assert j["every_cell"]["verdict"] == "miss"
    assert j["hybrid"]["verdict"] == "miss" and j["hybrid"]["cells_failing_S1_or_S3"] == ["b"]
    assert j["pooled"]["S1"]["n"] == 2 * n
    assert set(j["per_length"]) == {"30", "40"}
    assert j["per_cell"]["a"]["S4"]["vs_look8"]["n"] == 10


# --- the binding unit: no cell worse, the win pooled (option (e), the user, 2026-12-19) ---------
def _seven(means: dict[str, float], n: int = 400, skipped: dict[str, float] | None = None,
           spread: float = 0.2) -> dict:
    """judge_seed on the seven evaluation cells, each cell's per-shift difference its mean
    +/- `spread` % on alternate shifts (so half the shifts sit each side of the mean), a flat
    bar of 40; `skipped`: the policy's extra skipped retests per shift in a cell."""
    lengths = [30] * (n // 2) + [40] * (n // 2)
    rules, policy = {}, {}
    for c in ev.EVAL_CELLS:
        d = means[c] + np.where(np.arange(n) % 2 == 0, spread, -spread)
        bar = np.full(n, 40.0)
        pol = np.round(bar * (1 + d / 100), 4)
        sk = [skipped.get(c, 0.0) if skipped else 0.0] * n
        rules[c] = {"svf-imm": _summary(list(bar), lengths=lengths)}
        policy[c] = _summary(list(pol), skipped=[0] * n, lengths=lengths)
        policy[c]["per_shift"]["skipped"] = sk
    bar = {"s45": dict.fromkeys(ev.EVAL_CELLS, "svf-imm")}
    return ev.judge_seed({"s45": policy}, {"s45": rules}, bar, ["s45"])["s45"]


def test_the_binding_unit_is_hybrid():
    assert ev.JUDGED_UNIT == "hybrid" and ev.UNITS == ("pooled", "every_cell", "hybrid")


def test_hybrid_a_level_scheduler_ties():
    j = _seven(dict.fromkeys(ev.EVAL_CELLS, 0.0))
    assert j["hybrid"]["verdict"] == "tie" and j["hybrid"]["cells_failing_S1_or_S3"] == []
    assert j["every_cell"]["verdict"] == "tie" and j["pooled"]["verdict"] == "tie"
    assert all(pc["S1"]["met"] for pc in j["per_cell"].values())
    j = _seven(dict.fromkeys(ev.EVAL_CELLS, 0.0), spread=0.0)       # identical to the bar
    assert j["hybrid"]["verdict"] == "tie" and j["per_cell"]["fair"]["S1"]["equal"] == 400


def test_hybrid_one_cell_at_minus_1_misses_whatever_the_pool():
    means = dict.fromkeys(ev.EVAL_CELLS, 0.8)
    means["v42_seed1"] = -1.0
    j = _seven(means)
    pooled = j["pooled"]
    assert pooled["S2"]["mean_%"] >= 0.5 and pooled["S2"]["met"] and pooled["verdict"] == "win"
    assert j["hybrid"]["pooled_S2"]                    # the pool alone would call it a win
    assert j["hybrid"]["verdict"] == "miss"
    assert j["hybrid"]["cells_failing_S1_or_S3"] == ["v42_seed1"]
    assert j["per_cell"]["v42_seed1"]["S1"]["ci95_%"][0] < ev.S1_MARGIN
    assert j["every_cell"]["verdict"] == "miss"


def test_hybrid_one_cell_over_the_skip_allowance_misses():
    j = _seven(dict.fromkeys(ev.EVAL_CELLS, 1.0), skipped={"fair": 0.1})
    assert j["pooled"]["S3"]["met"] and j["pooled"]["verdict"] == "win"   # 0.1 / 7 pooled
    assert not j["per_cell"]["fair"]["S3"]["met"]
    assert j["hybrid"]["verdict"] == "miss" and j["hybrid"]["cells_failing_S1_or_S3"] == ["fair"]


def test_hybrid_uneven_gains_win_pooled():
    means = dict.fromkeys(ev.EVAL_CELLS, 0.4)
    means["fair"] = 1.5                                 # the analysis's uneven case
    j = _seven(means)
    assert j["per_cell"]["fair"]["verdict"] == "win"
    assert all(j["per_cell"][c]["verdict"] == "tie" for c in ev.EVAL_CELLS if c != "fair")
    assert j["every_cell"]["verdict"] == "tie"          # as written: no win
    assert j["hybrid"]["pooled_S2"] and j["hybrid"]["pooled_S3"]
    assert j["hybrid"]["verdict"] == "win"
    assert j["hybrid"]["pooled_mean_%"] == j["pooled"]["S2"]["mean_%"] >= ev.S2_MARGIN


def test_hybrid_no_win_below_the_pooled_margin():
    j = _seven(dict.fromkeys(ev.EVAL_CELLS, 0.45))
    assert not j["hybrid"]["pooled_S2"] and j["hybrid"]["verdict"] == "tie"


# --- the scheduler lock --------------------------------------------------------------------------
def good_entry() -> dict:
    h = "0123456789abcdef"
    return {"run": "runs/cell_scheduler_r1_seed{seed}@final", "doc": "test", "task":
            "cell_scheduler", "observation_schema": "x", "seeds": {s: [h, h] for s in (0, 1, 2)},
            "timings": {c: h for c in ev.EVAL_CELLS}, "training_timings": {"loo_pick_seed0": h},
            "baselines": {"file": "results/v4/v43_baselines/dev.json", "sha256": h},
            "sets": {"final": ev.DIGESTS["final"], "stretch": ev.DIGESTS["stretch"]},
            "judged_unit": "hybrid"}


def test_the_lock_file_and_its_form_are_checked(tmp_path):
    entry = lk.load_entry()              # the repository's: none before the lock, then a good one
    assert entry is None or lk.entry_problems(entry) == []
    empty = tmp_path / "locks.yaml"
    empty.write_text("# no entry\n{}\n")
    assert lk.load_entry(empty) is None
    with pytest.raises(lk.NoSchedulerLock):
        lk.require_entry(empty)
    assert lk.entry_problems(good_entry()) == []
    for change, msg in (({"seeds": {0: ["a", "b"]}}, "training seeds"),
                        ({"task": "cell_scheduler_raw"}, "only cell_scheduler"),
                        ({"run": "runs/x@final"}, "{seed}"),
                        ({"timings": {"fair": "0123456789abcdef"}}, "evaluation cells"),
                        ({"training_timings": {"fair": "0123456789abcdef"}}, "leave-one-out"),
                        ({"sets": {"final": "000000000000", "stretch": ev.DIGESTS["stretch"]}},
                         "not the committed"),
                        ({"judged_unit": "best_cell"}, "judged_unit"),
                        # the binding unit, decided by the user on 2026-12-19 (superseding
                        # every_cell, 2026-12-11)
                        ({"judged_unit": "pooled"}, "the binding unit is 'hybrid'"),
                        ({"judged_unit": "every_cell"}, "the binding unit is 'hybrid'")):
        e = {**good_entry(), **change}
        assert any(msg in p for p in lk.entry_problems(e)), (change, lk.entry_problems(e))
    e = good_entry()
    del e["baselines"]
    assert lk.entry_problems(e) == ["the lock has no 'baselines'"]


def test_timing_and_baselines_checks(tmp_path, cells):
    e = good_entry()
    e["timings"] = {c.name: c.sha256 for c in cells}
    probs = lk.timing_problems(e, cells)
    assert probs and all("PLACEHOLDER" in p for p in probs)
    e["timings"][cells[0].name] = "f" * 16
    assert any("not the lock's" in p for p in lk.timing_problems(e, cells))
    f = tmp_path / "results" / "v4" / "v43_baselines" / "dev.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"set": "dev"}))
    e["baselines"]["sha256"] = ev.sha16(f)
    assert lk.baselines_problems(e, tmp_path) == []
    f.write_text(json.dumps({"set": "dev", "edited": True}))
    assert "not the lock's" in lk.baselines_problems(e, tmp_path)[0]
