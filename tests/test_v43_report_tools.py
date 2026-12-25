"""v4.3 report tooling (docs/v4_3_tooling.md section 11): the physics scorer
(scripts/v43_physics_report.py), figures 5.1 and 7.1-7.3 (scripts/plot_v43_model.py; 6.1 in
tests/test_v43_paired_svf.py) and the decision-log summary (scripts/v43_decision_log.py).

FIXTURES ONLY, nothing here is a result:
- the physics outputs (tests/data/v43_physics/) are scripts/run_v43_cell.py's own, made by
  probes/v43_physics_fixture.sh on DEVELOPMENT seeds 100-101, 2 modules a shift, NON-BINDING
  (--candidates, the PLACEHOLDER visit times, a PLACEHOLDER-trained scheduler);
- the one-shot outputs are DEVELOPMENT shifts dressed as one-shot outputs (labelled so, as
  tests/test_v43_tools.py does), the "policy" a fixed svf-like rule standing in for a run;
- the baselines for figure 5.1 are scripts/v43_baselines.py's --smoke on the PLACEHOLDER
  fixtures (rules only, 2 shifts per length), labelled NOT a baseline.
Every figure is drawn with --smoke into a temporary directory, never under docs/.
No held-out set is opened; no final shift seed is run; nothing trains."""

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.scheduling import v43_eval as ev
from polypanda.scheduling.observation import (
    VISIT_CLIP,
    VISIT_SCALE,
    expected_visit,
    feature_names,
    obs_size,
    source_of,
)
from polypanda.scheduling.timing import TESTERS, Timing

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "data" / "v43_physics"
PH = ["tests/data/placeholder_timing_a.json", "tests/data/placeholder_timing_b.json"]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


def fixture(cell: str) -> dict:
    return json.loads((FIX / f"{cell}.json").read_text())


def write(tmp: Path, cells: dict[str, dict]) -> list[str]:
    out = []
    for name, d in cells.items():
        f = tmp / f"{name}.json"
        f.write_text(json.dumps(d))
        out.append(str(f))
    return out


def approved_targets(tmp: Path, gap: str = "3") -> Path:
    """docs/v4_3_targets.md as it would be once filled and approved (a test's copy)."""
    text = (ROOT / "docs" / "v4_3_targets.md").read_text().replace("TBD", "filled")
    text = text.replace("more than **3 %** below", f"more than **{gap} %** below")
    f = tmp / "targets.md"
    f.write_text("*Approved by the user on 2027-01-01*\n\n" + text)
    return f


def skeleton_targets(tmp: Path) -> Path:
    """docs/v4_3_targets.md as it was before its approval (a test's copy): no approval line and a
    placeholder left. The repository's own file is approved from 9e1797c (2026-12-22) on, so the
    tests read a skeleton from here and the repository's file as it is."""
    text = (ROOT / "docs" / "v4_3_targets.md").read_text()
    text = re.sub(r"^\*Approved by the user on \d{4}-\d{2}-\d{2}.*\n?", "", text,
                  flags=re.MULTILINE)
    f = tmp / "skeleton.md"
    f.write_text(text + "\n| S0 | TBD (after baselines on dev) |\n")
    return f


# --- the model side: loads per tester, feature names ----------------------------------------------
def test_each_play_counts_the_loads_per_tester():
    cells = ev.resolve_cells([], PH[:1], smoke=True)
    tm = ev._timing(cells[0])
    sh = ev.load_set("dev")["shifts"][0]
    k = ev.play_one("svf-imm", "s45", tm, sh)
    assert k["loads_A"] + k["loads_B"] + k["loads_C"] == sh["n_modules"]   # no retests in S-45
    k = ev.play_one("svf-imm", "v43", tm, sh)
    assert k["loads_A"] + k["loads_B"] + k["loads_C"] == sh["n_modules"] + k["retests"]


def test_the_feature_names():
    for v in (True, False):
        assert len(feature_names(v)) == obs_size(v)
    assert feature_names()[-6:] == [f"visit_{k}_{s}" for k in TESTERS
                                    for s in ("parked_first", "conveyor_first")]


# --- the physics scorer ---------------------------------------------------------------------------
def test_the_bars_are_read_from_the_targets_file(tmp_path):
    r = script("v43_physics_report")
    b = r.read_bars(skeleton_targets(tmp_path))               # before the approval: a skeleton
    assert (b["C1"], b["C2"], b["C6_gap_pct"]) == ("higher", "no more than", 3.0)
    assert b["tbd"] and not b["approved"] and not b["apply"] and not b["problems"]
    text = (ROOT / "docs" / "v4_3_targets.md").read_text()     # the repository's, as it is now
    b = r.read_bars(ROOT / "docs" / "v4_3_targets.md")
    assert (b["C1"], b["C2"], b["C6_gap_pct"]) == ("higher", "no more than", 3.0)
    assert b["approved"] == bool(r.APPROVED.search(text)) and b["tbd"] == ("TBD" in text)
    assert b["apply"] == (b["approved"] and not b["tbd"]) and not b["problems"]
    b = r.read_bars(approved_targets(tmp_path, "2.5"))
    assert b["apply"] and b["C6_gap_pct"] == 2.5              # read from the file, not hard-coded
    f = tmp_path / "broken.md"
    f.write_text(approved_targets(tmp_path).read_text().replace("more than **3 %** below",
                                                                 "far below"))
    b = r.read_bars(f)
    assert b["C6_gap_pct"] is None and any("C6's gap margin" in p for p in b["problems"])


def test_the_dev_report_on_the_fixture_has_numbers_and_no_verdict(tmp_path, capsys):
    r = script("v43_physics_report")
    files = [str(FIX / f"{c}.json") for c in ("fair", "v42_seed0", "allrl_seed0")]
    out = tmp_path / "rep.json"
    for targets in (ROOT / "docs" / "v4_3_targets.md", approved_targets(tmp_path)):
        assert r.main(["--dev", "--files", *files, "--targets", str(targets),
                       "--json", str(out)]) == 0
        rep = json.loads(out.read_text())
        assert rep["verdicts"] is False and "DEVELOPMENT" in rep["no_verdict_reason"]
        c1, c6 = rep["C1"]["seed0"], rep["C6"]["seed0"]
        assert c1["met"] is None and rep["C2"]["seed0"]["met"] is None and c6["gap_found"] is None
        assert c1["shifts"] == [100, 101] and c6["shifts"] == [100, 101]
        assert rep["C1"]["seed1"] == "PENDING" and "allrl_seed2" in rep["pending"]
        assert rep["C3"]["allrl_seed0"]["scheduler"]["decisions"] == 13
    al, fa = fixture("allrl_seed0"), fixture("fair")
    rate = lambda d: sum(s["kpis"]["sorted"] for s in d["shifts"]) / sum(   # noqa: E731
        s["kpis"]["shift_s"] for s in d["shifts"]) * 3600
    assert c1["change_pct"] == pytest.approx(100 * (rate(al) / rate(fa) - 1), abs=0.02)


def test_the_verdicts_follow_the_files_bars(tmp_path):
    """report() with the bars of an approved file (the integrity checks bypassed: the fixture is
    development shifts): C1, C2 and C6 as section 5.4 reads, C6's margin from the file."""
    r = script("v43_physics_report")
    cells = {c: fixture(c) for c in ("fair", "v42_seed0", "allrl_seed0")}
    change = r.report(cells, r.read_bars(approved_targets(tmp_path)))["C6"]["seed0"]["change_pct"]
    for gap in ("3", "50"):
        bars = r.read_bars(approved_targets(tmp_path, gap))
        rep = r.report(cells, bars)
        assert rep["verdicts"]
        c6 = rep["C6"]["seed0"]
        assert c6["gap_margin_pct"] == float(gap)
        assert c6["gap_found"] == (change < -float(gap))
        c1 = rep["C1"]["seed0"]
        assert c1["met"] == (c1["allrl"] > c1["fair"])
        c2 = rep["C2"]["seed0"]
        assert c2["met"] == (c2["allrl"] <= c2["fair"])
    assert r.report(cells, r.read_bars(skeleton_targets(tmp_path)))["verdicts"] is False
    repo = r.read_bars(ROOT / "docs" / "v4_3_targets.md")       # as the repository's file is
    assert bool(r.report(cells, repo)["verdicts"]) == repo["apply"]


def test_c6_compares_the_unrounded_change(tmp_path, monkeypatch):
    """2026-12-19: C6's bar is compared with the unrounded change (rounded first, -3.004 %
    read "no gap" against 3 %); the rounded change is still reported."""
    r = script("v43_physics_report")
    cells = {c: fixture(c) for c in ("fair", "v42_seed0", "allrl_seed0")}
    cmp_ = r._compare(cells["allrl_seed0"], cells["v42_seed0"])
    assert cmp_["change_pct"] == round(cmp_["change_pct_unrounded"], 2)
    real = r._compare

    def near(a, b):
        out = real(a, b)
        if b is cells["v42_seed0"]:
            out = {**out, "change_pct": -3.0, "change_pct_unrounded": -3.004}
        return out

    monkeypatch.setattr(r, "_compare", near)
    c6 = r.report(cells, r.read_bars(approved_targets(tmp_path)))["C6"]["seed0"]
    assert c6["change_pct"] == -3.0 and c6["change_pct_unrounded"] == -3.004
    assert c6["gap_margin_pct"] == 3.0 and c6["gap_found"] is True


def refused(main, argv, capsys) -> str:
    assert main(argv) == 1
    out = capsys.readouterr().out
    assert out.startswith("REFUSED")
    return out


def test_the_physics_report_refuses(tmp_path, capsys, monkeypatch):
    from polypanda.scheduling import v43_lock as lk
    monkeypatch.setattr(lk, "load_entry", lambda *a, **k: None)    # (before the lock, always)
    r = script("v43_physics_report")
    names = ("fair", "v42_seed0", "allrl_seed0")
    # the fixture read as final shifts: every final check fails, by name
    d = tmp_path / "final"
    d.mkdir()
    write(d, {c: fixture(c) for c in names})
    out = refused(r.main, [str(d)], capsys)
    for msg in ("not run with --final-shift", "shifts [100, 101], not [3001", "[2] modules per "
                "shift, not 30", "non-binding", "are not the cell lock's", "no scheduler lock"):
        assert msg in out, msg
    # development shifts, each kind of mismatch
    cases = {
        "other hidden truths": lambda c: c["v42_seed0"]["shifts"][0]["modules"][0].update(
            good=not c["v42_seed0"]["shifts"][0]["modules"][0]["good"]),
        "no decision log": lambda c: c["allrl_seed0"]["shifts"][1].pop("decisions"),
        "does not reproduce its summary": lambda c: c["fair"]["summary"].update(
            modules_per_hour=99.0),
        "scheduler 'svf', not policy": lambda c: c["allrl_seed0"]["shifts"][0]["config"].update(
            scheduler="svf"),
        "different commits": lambda c: c["fair"]["git"].update(commit="0" * 40),
        "not egl": lambda c: c["fair"]["env"].update(MUJOCO_GL="osmesa"),
        "are never v4.3's": lambda c: c["fair"]["shifts"][0]["config"].update(seed=2001),
        "only with --final-shift": lambda c: [s["config"].update(seed=3001 + i) for i, s in
                                              enumerate(c["fair"]["shifts"])],
        "runs the v4.2 cell": lambda c: c["allrl_seed0"]["cell"].update(name="fair"),
        "other conditions": lambda c: c["fair"]["cell"]["conditions"].update(cycle_s=60.0),
    }
    for msg, edit in cases.items():
        cells = {c: fixture(c) for c in names}
        edit(cells)
        sub = tmp_path / re.sub(r"\W", "_", msg)
        sub.mkdir()
        out = refused(r.main, ["--dev", "--files", *write(sub, cells)], capsys)
        assert msg in out, (msg, out)
    out = refused(r.main, ["--dev", "--files", str(FIX / "fair.json"), str(FIX / "fair.json")],
                  capsys)
    assert "two results of fair" in out


def _dressed_one_shot(rules: dict, pol: dict, seed: int = 0) -> tuple[dict, dict]:
    common = {"set": "final", "set_digest": ev.DIGESTS["final"], "cells": {}, "git": {},
              "lock": {"judged_unit": "pooled"}, "variants": ["s45"], "one_shot": True,
              "stretch": False}
    return ({**common, "kind": "rules", "results": rules},
            {**common, "kind": "policy", "policy_seed": seed, "results": pol})


def test_the_model_prediction_is_the_one_shots_30_module_shifts():
    """Synthetic one-shot outputs (numbers only: no set is played or opened)."""
    r = script("v43_physics_report")
    lengths = [30, 30, 40]
    svf = {"index": "all", "per_shift": {"jph": [50.0, 40.0, 60.0]}, "lengths": lengths}
    pol = {"index": "all", "per_shift": {"jph": [51.0, 40.0, 30.0]}, "lengths": lengths}
    R, P = _dressed_one_shot({"s45": {"v42_seed0": {ev.SVF: svf}}}, {"s45": {"v42_seed0": pol}})
    got, bad = r.model_prediction(R, {"seed0": P})
    assert not bad
    assert got["seed0"]["shifts"] == 2 and got["seed0"]["vs_svf_mean_%"] == 1.0
    _, bad = r.model_prediction(R, {"seed1": P})
    assert any("holds seed 0's run" in b for b in bad)
    _, bad = r.model_prediction({**R, "set_digest": "x"}, {"seed0": {**P, "set_digest": "x"}})
    assert any("not the committed" in b for b in bad)
    _, bad = r.model_prediction(R, {"seed0": {**P, "one_shot": False}})
    assert any("one-shot" in b for b in bad)


# --- figures 7.1-7.3 --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def one_shot(tmp_path_factory):
    """DEVELOPMENT shifts dressed as one-shot outputs: the rules on 2 shifts per length of the
    two PLACEHOLDER cells, and a fixed svf-like stand-in as the "policy" (no run, no training)."""
    import polypanda.control.cell_scheduler as cs

    def predict(obs, mask):                 # the cheapest valid visit, conveyor first
        v = np.where(mask.astype(bool), obs[-6:], np.inf)
        v[0::2] += 1e-6
        return int(np.argmin(v))

    real = cs.load_policy
    cs.load_policy = lambda spec: (predict, True, "fixture-stand-in")
    try:
        dev = ev.load_set("dev")
        shifts = [dev["shifts"][i] for i in ev.subset(dev["shifts"], 2)]
        cells = ev.resolve_cells([], PH, smoke=True)
        variants = ["s45", "v43"]
        rules = ev.run(list(ev.BAR_CANDIDATES), cells, variants, shifts)
        ev.attach_lengths(rules, shifts)
        player = "policy:run:fixture@final"
        pol = ev.run([player], cells, variants, shifts)
        ev.attach_lengths(pol, shifts)
    finally:
        cs.load_policy = real
    pol = {v: {c: pol[v][c][player] for c in pol[v]} for v in pol}
    common = {"set": "final", "set_digest": ev.DIGESTS["final"],
              "cells": {c.name: c.as_dict() for c in cells}, "lock": {"judged_unit": "hybrid"},
              "variants": variants, "one_shot": True, "git": {}, "stretch": False}
    R = {**common, "kind": "rules", "results": rules, "bar": ev.choose_bar(rules)}
    P = {**common, "kind": "policy", "policy_seed": 0, "results": pol, "policy": {}}
    d = tmp_path_factory.mktemp("one_shot")
    (d / "rules.json").write_text(json.dumps(R))
    (d / "seed0.json").write_text(json.dumps(P))
    return {"dir": d, "R": R, "P": P}


def test_figures_7_1_to_7_3(one_shot, tmp_path):
    f = script("plot_v43_model")
    d = one_shot["dir"]
    assert f.main(["--rules", str(d / "rules.json"), "--policy", f"seed0={d / 'seed0.json'}",
                   "--smoke", "--out-dir", str(tmp_path)]) == 0
    for n in ("v43_fig7_1", "v43_fig7_2", "v43_fig7_3"):
        assert (tmp_path / f"{n}.png").stat().st_size > 10_000
    d71, d72, d73 = (json.loads((tmp_path / f"v43_fig7_{k}.json").read_text()) for k in "123")
    j = ev.judge_seed(one_shot["P"]["results"], one_shot["R"]["results"], one_shot["R"]["bar"],
                      ["s45", "v43"])
    assert d71["unit"] == "hybrid" and d73["unit"] == "pooled" and not d73["binding"]
    for v in ("s45", "v43"):
        # 7.1, the binding unit: each cell the report's per-cell judgement against its own bar
        s = d71["scenarios"][v]["seed0"]
        assert set(s["cells"]) == set(j[v]["per_cell"]) and len(s["cells"]) == 2
        for c, x in s["cells"].items():
            pc = j[v]["per_cell"][c]
            assert x["bar"] == pc["bar"] == one_shot["R"]["bar"][v][c]
            assert x["mean_%"] == pc["S1"]["mean_%"] and x["ci95_%"] == pc["S1"]["ci95_%"]
            assert x["verdict"] == pc["verdict"] and x["n"] == 4      # 2 shifts x 2 lengths
            assert (x["S1"], x["S2"], x["S3"]) == (pc["S1"]["met"], pc["S2"]["met"],
                                                   pc["S3"]["met"])
        # the seed's verdict is the binding unit's (hybrid, 2026-12-19): a miss if any cell
        # misses, and then the figure's weakest cell is a miss; the win from the pooled S2
        assert s["verdict"] == j[v]["hybrid"]["verdict"]
        assert s["every_cell_verdict"] == j[v]["every_cell"]["verdict"]
        assert s["pooled_mean_%"] == j[v]["pooled"]["S2"]["mean_%"]
        assert s["pooled_S2"] == j[v]["pooled"]["S2"]["met"]
        any_miss = any(x["verdict"] == "miss" for x in s["cells"].values())
        assert (s["verdict"] == "miss") == any_miss
        assert (s["cells"][s["weakest_cell"]]["verdict"] == "miss") == any_miss
        assert s["cells"][s["weakest_cell"]]["ci95_%"][0] == min(
            x["ci95_%"][0] for x in s["cells"].values()
            if (x["verdict"] == "miss") == any_miss)
        # 7.3, the pooled reading (Table 7.2): the report's pooled pairing
        p = d73["scenarios"][v]["seed0"]
        assert p["mean_%"] == pytest.approx(j[v]["pooled"]["S1"]["mean_%"], abs=1e-3)
        assert p["n"] == 8                    # 2 cells x 4 shifts
        ch = d72["share_as_svf"][v]["seed0"]
        cells = one_shot["P"]["results"][v]
        assert ch["decisions"] == sum(c["choices"]["decisions"] for c in cells.values())
        assert set(d72["loads_per_shift"][v]) == {"svf-imm", "seed0"}
    assert d71["margins_%"] == d73["margins_%"] == {"S1": -0.5, "S2": 0.5}


def test_figure_7_1_marks_the_weakest_cell():
    f = script("plot_v43_model")
    cells = {"fair": {"verdict": "win", "ci95_%": [0.6, 0.9]},
             "v42_seed0": {"verdict": "tie", "ci95_%": [-0.1, 0.4]},
             "v42_seed1": {"verdict": "tie", "ci95_%": [-0.3, 0.6]}}
    assert f.weakest(cells) == "v42_seed1"
    cells["fair"]["verdict"] = "miss"            # a miss decides, whatever its interval
    assert f.weakest(cells) == "fair"


def test_the_figures_refuse(one_shot, tmp_path, capsys):
    f = script("plot_v43_model")
    R, P = one_shot["R"], one_shot["P"]
    cases = {"the stretch set has no bar": ({**R, "stretch": True}, P),
             "is not the committed one": ({**R, "set_digest": "x"}, {**P, "set_digest": "x"}),
             "set_digest: the rules'": (R, {**P, "set_digest": "y"}),
             "holds the run of seed 1": (R, {**P, "policy_seed": 1}),
             "no per-tester loads": (R, copy.deepcopy(P)),
             "not 'hybrid'": ({**R, "lock": {"judged_unit": "every_cell"}},
                              {**P, "lock": {"judged_unit": "every_cell"}})}
    for c in cases["no per-tester loads"][1]["results"]["s45"].values():
        c["mean"].pop("loads_A")
    for msg, (r_, p_) in cases.items():
        (tmp_path / "r.json").write_text(json.dumps(r_))
        (tmp_path / "p.json").write_text(json.dumps(p_))
        out = refused(f.main, ["--rules", str(tmp_path / "r.json"), "--policy",
                               f"seed0={tmp_path / 'p.json'}", "--smoke", "--out-dir",
                               str(tmp_path)], capsys)
        assert msg in out, (msg, out)
    # stand-in data: PLACEHOLDER cells only with --smoke, and --smoke never under docs/
    d = one_shot["dir"]
    base = ["--rules", str(d / "rules.json"), "--policy", f"seed0={d / 'seed0.json'}"]
    assert "PLACEHOLDER" in refused(f.main, [*base, "--out-dir", str(tmp_path)], capsys)
    assert "never committed" in refused(f.main, [*base, "--smoke", "--out-dir",
                                                 str(ROOT / "docs" / "figures")], capsys)
    assert not (tmp_path / "v43_fig7_1.png").exists()


# --- figure 5.1 -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def smoke_baselines(tmp_path_factory):
    """scripts/v43_baselines.py --smoke on the PLACEHOLDER fixtures: every rule (the searches
    left out: costly), 2 shifts per length, every variant. NOT a baseline."""
    out = tmp_path_factory.mktemp("baselines") / "smoke.json"
    script("v43_baselines").main(["--smoke", "--timing-files", *PH, "--limit", "2",
                                  "--players", *ev.RULE_NAMES, "--out", str(out)])
    return out


def test_figure_5_1(smoke_baselines, tmp_path):
    f = script("plot_v43_model")
    assert f.main(["--baselines", str(smoke_baselines), "--smoke", "--out-dir",
                   str(tmp_path)]) == 0
    assert (tmp_path / "v43_fig5_1.png").stat().st_size > 10_000
    d = json.loads((tmp_path / "v43_fig5_1.json").read_text())
    b = json.loads(smoke_baselines.read_text())
    assert d["source"]["smoke"] and d["against"] == "svf-imm"
    assert d["players"][:6] == list(ev.BAR_CANDIDATES[1:]) and "svf-imm" not in d["players"]
    for v in ev.JUDGED:
        for c, x in d["scenarios"][v].items():
            assert x["bar"] == b["bar"][v][c]
            assert set(x["players"]) == set(ev.RULE_NAMES) - {"svf-imm"}
            for p, s in x["players"].items():   # the baselines' own summary, every rule
                assert [s["mean_%"], *s["ci95_%"]] == b["summary"][v][c]["players"][p]["vs_svf_%"]
                assert s["n"] == 4


def test_figure_5_1_refuses(smoke_baselines, tmp_path, capsys):
    f = script("plot_v43_model")
    out = ["--out-dir", str(tmp_path / "figs")]
    assert f.main(["--baselines", str(tmp_path / "dev.json"), *out]) == 1
    assert "not yet" in capsys.readouterr().out
    b = json.loads(smoke_baselines.read_text())
    cases = {"--smoke": (b, []),                             # a smoke baseline without --smoke
             "not the development set's": ({**b, "set_digest": "x"}, ["--smoke"]),
             "no bar": ({**b, "complete": False, "bar": {}}, ["--smoke"]),
             "nothing to pair against": (copy.deepcopy(b), ["--smoke"])}
    del cases["nothing to pair against"][0]["results"]["s45"][next(iter(b["cells"]))]["svf-imm"]
    for msg, (data, flags) in cases.items():
        (tmp_path / "b.json").write_text(json.dumps(data))
        assert f.main(["--baselines", str(tmp_path / "b.json"), *flags, *out]) == 1
        got = capsys.readouterr().out
        assert msg in got, (msg, got)
    assert f.main(["--baselines", str(smoke_baselines), "--smoke", "--out-dir",
                   str(ROOT / "docs" / "figures")]) == 1
    assert "never committed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        f.main(["--baselines", str(smoke_baselines), "--runs", "x", *out])
    assert not (tmp_path / "figs").exists()


# --- the decision log -----------------------------------------------------------------------------
def test_the_logged_states_rebuild_the_observed_visit_times():
    """Each logged decision's state, rebuilt, gives exactly the observation's six expected visit
    times with the result's visit-times file: the durations' 'expected' is the policy's own."""
    dl = script("v43_decision_log")
    res = fixture("allrl_seed0")
    tm = Timing.read(ROOT / res["visit_times"]["file"])
    n = 0
    for s in res["shifts"]:
        for d in s["decisions"]:
            st = dl.state_from_log(d["state"])
            for k in range(3):
                for pref in (0, 1):
                    got = d["obs"][-6 + 2 * k + pref]
                    if not (st.testers[k].has_work and not st.testers[k].blocked):
                        assert got == VISIT_CLIP
                        continue
                    want = min(expected_visit(st, tm, k, source_of(st, k, pref)) / VISIT_SCALE,
                               VISIT_CLIP)
                    assert got == pytest.approx(want, abs=1e-5)
                    n += 1
    assert n > 20


def test_the_decision_log_summary(tmp_path, capsys):
    dl = script("v43_decision_log")
    out = tmp_path / "log.json"
    pol = {"set": "final", "set_digest": ev.DIGESTS["final"], "results": {"s45": {"v42_seed0": {
        "choices": {"share": 0.9, "wilson_95": [0.8, 0.95], "decisions": 100}}}}}
    (tmp_path / "pol.json").write_text(json.dumps(pol))
    assert dl.main(["--dev", "--files", str(FIX / "allrl_seed0.json"), "--env-config",
                    "configs/cell_scheduler_launch_smoke.yaml", "--range-player", "svf",
                    "--range-shifts", "10", "--model-policy", f"seed0={tmp_path / 'pol.json'}",
                    "--json", str(out)]) == 0
    rep = json.loads(out.read_text())
    s = rep["seeds"]["seed0"]
    dec = [d for sh in fixture("allrl_seed0")["shifts"] for d in sh["decisions"]]
    assert s["decisions"] == len(dec) == 13 and s["invalid"] == sum(not d["valid"] for d in dec)
    assert s["choices"]["same_as_svf"] == sum(d["tester"] == d["svf"] for d in dec)
    assert s["choices"]["model"]["share"] == 0.9 and s["choices"]["model"]["set_digest_ok"]
    assert sum(v["visits"] for v in s["visits"].values()) == len(dec) - 2   # (one per shift ends)
    inp = s["inputs"]
    assert inp["decisions"] == 13 and len(inp["physics_range"]) == obs_size(True)
    rng = rep["training_range"]["range"]
    for name, f in inp["features_outside"].items():
        j = rng["names"].index(name)
        assert f["physics"][0] < rng["min"][j] - 1e-6 or f["physics"][1] > rng["max"][j] + 1e-6
    # a range made before is reused as is
    (tmp_path / "range.json").write_text(json.dumps(rng))
    assert dl.main(["--dev", "--files", str(FIX / "allrl_seed0.json"), "--range-json",
                    str(tmp_path / "range.json"), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["seeds"]["seed0"]["inputs"] == inp
    capsys.readouterr()


def test_the_decision_log_refuses(tmp_path, capsys):
    dl = script("v43_decision_log")
    base = ["--env-config", "configs/cell_scheduler_launch_smoke.yaml", "--range-player", "svf",
            "--range-shifts", "2"]
    out = refused(dl.main, ["--dev", "--files", str(FIX / "fair.json"), *base], capsys)
    assert "not an all-RL cell" in out
    d = fixture("allrl_seed0")
    d["visit_times"]["sha256"] = "0" * 16
    f = tmp_path / "allrl_seed0.json"
    f.write_text(json.dumps(d))
    assert "are not the ones it ran" in refused(dl.main, ["--dev", "--files", str(f), *base],
                                                capsys)
    raw = ["--env-config", "configs/cell_scheduler_raw_v1.yaml"]
    out = refused(dl.main, ["--dev", "--files", str(FIX / "allrl_seed0.json"), "--range-player",
                            "svf", "--range-shifts", "2", *raw], capsys)
    assert "the training range" in out              # (the raw config needs the cell lock)
    out = refused(dl.main, [str(FIX)], capsys)        # final checks on development shifts
    assert "not run with --final-shift" in out
