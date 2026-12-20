"""scripts/fill_v43_writeup.py on synthetic reports. FIXTURES ONLY, nothing here is a result:
- the model report is scripts/scheduler_v43_report.py's own report() over SYNTHETIC one-shot
  outputs (made-up per-shift numbers in the final set's shape: 2,000 shifts of 30 and 2,000 of 40
  modules per evaluation cell; no set is opened or played, nothing trains);
- the physics report is scripts/v43_physics_report.py's own report() over the committed
  development fixtures (tests/data/v43_physics/, NON-BINDING, 2 modules a shift), copied to the
  seven cells and relabelled as shifts 3001-3006, with the bars of an approved copy of the
  targets file (in a temporary directory).
Every write goes to a temporary copy of the three documents, never into the repository."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v43_cell as v43c
from polypanda.scheduling import v43_eval as ev

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "data" / "v43_physics"
SEEDS = ("seed0", "seed1", "seed2")


def script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                        # (dataclasses look their module up)
    spec.loader.exec_module(mod)
    return mod


fw = script("fill_v43_writeup")
phys = script("v43_physics_report")
svr = script("scheduler_v43_report")

RUNS = [f"runs/cell_scheduler_r2_seed{s}/final_model.zip" for s in range(3)]
SHA = "cd" * 32


# --------------------------------------------------------------------------- the model report
LENGTHS = [30] * 2000 + [40] * 2000
N = len(LENGTHS)
# per judged scenario and seed: each cell's planned verdict (the synthetic policy is built to it)
PLAN = {"s45": {"seed0": {}, "seed1": dict.fromkeys(ev.EVAL_CELLS, "win"),
                "seed2": {"v41style_seed2": "miss"}},
        "v43": {"seed0": {}, "seed1": dict(dict.fromkeys(ev.EVAL_CELLS, "win"), fair="tie"),
                "seed2": dict.fromkeys(ev.EVAL_CELLS, "win")}}


def _summary(jph, skipped, index="all", choices=None) -> dict:
    s = {"n": len(jph), "index": index,
         "per_shift": {"jph": [round(float(x), 4) for x in jph],
                       "skipped": [int(x) for x in skipped]},
         "mean": {"judged_per_hour": round(float(np.mean(jph)), 4)}}
    if index == "all":
        s["lengths"] = LENGTHS
    if choices:
        s["choices"] = choices
    return s


def _policy_jph(bar, plan: str, rng) -> np.ndarray:
    """The bar's shifts, changed on a few: a tie (+-2 % on 200 each), a win (+5 % on 800), a
    miss (-5 % on 800)."""
    p = bar.copy()
    idx = rng.choice(N, 800 if plan != "tie" else 400, replace=False)
    if plan == "tie":
        p[idx[:200]] *= 1.02
        p[idx[200:]] *= 0.98
    else:
        p[idx] *= 1.05 if plan == "win" else 0.95
    return p


def one_shot() -> tuple[dict, dict[str, dict]]:
    """SYNTHETIC one-shot outputs in evaluate_scheduler_v43.py's shape (rules and 3 policies)."""
    rng = np.random.default_rng(43)
    rules: dict = {}
    for v in ev.VARIANTS:
        for c in ev.EVAL_CELLS:
            base = rng.uniform(50, 60, N).round(4)
            skip = (rng.random(N) < (0.05 if v != "s45" else 0)).astype(int)
            players = {}
            for p in ev.BAR_CANDIDATES:
                x = base.copy()
                # (jittered changes: round ones give means that end on a dropped 5, which the
                # filler rightly leaves; test_a_tie_without_its_unrounded_rate_stays covers that)
                if p != "svf-imm":
                    x[rng.choice(N, 300, replace=False)] *= rng.uniform(0.985, 0.995, 300)
                if p == "svf-imm-noA" and c == "fair":       # a bar other than svf
                    x = base.copy()
                    x[rng.choice(N, 300, replace=False)] *= rng.uniform(1.005, 1.015, 300)
                players[p] = _summary(x, skip)
            if v in ev.JUDGED:
                for p, per in (("look8", 100), ("look32", 25), ("offline", 100)):
                    idx = list(range(per)) + list(range(2000, 2000 + per))
                    players[p] = _summary(base[idx] * rng.uniform(1.005, 1.015, 2 * per),
                                          skip[idx], index=idx)
            rules.setdefault(v, {})[c] = players
    bar = ev.choose_bar(rules)
    common = {"set": "final", "set_digest": ev.DIGESTS["final"],
              "cells": {c: {"name": c} for c in ev.EVAL_CELLS},
              "lock": {"judged_unit": "every_cell"}, "variants": list(ev.VARIANTS),
              "one_shot": True, "stretch": False, "git": {"commit": "a" * 40, "dirty": False}}
    R = {**common, "kind": "rules", "results": rules, "bar": bar}
    pols = {}
    for i, s in enumerate(SEEDS):
        res: dict = {}
        for v in ev.VARIANTS:
            for c in ev.EVAL_CELLS:
                b = rules[v][c][bar[v][c]]
                plan = PLAN.get(v, {}).get(s, {}).get(c, "tie")
                jph = _policy_jph(np.asarray(b["per_shift"]["jph"]), plan, rng)
                k, n = 110_000 + 1000 * i, 120_000
                ch = {"decisions": n, "same_as_svf": k, "share": round(k / n, 4),
                      "wilson_95": [round(x, 4) for x in ev.wilson(k, n)], "invalid": 0,
                      "decisions_per_shift": 30.0}
                res.setdefault(v, {})[c] = _summary(jph, b["per_shift"]["skipped"], choices=ch)
        pols[s] = {**common, "kind": "policy", "policy_seed": i, "results": res,
                   "policy": {"run": f"runs/cell_scheduler_r2_seed{i}", "checkpoint": "final",
                              "model_sha256": f"{i}" * 16, "vecnormalize_sha256": f"{i}f" * 8}}
    return R, pols


@pytest.fixture(scope="module")
def model():
    R, pols = one_shot()
    rep = json.loads(json.dumps(svr.report(R, pols), default=str))
    return {"report": rep, "rules": R, "policies": pols}


# --------------------------------------------------------------------------- the physics report
def approved_targets(tmp: Path) -> Path:
    """docs/v4_3_targets.md as it would be once filled and approved (a test's copy)."""
    text = (ROOT / "docs" / "v4_3_targets.md").read_text().replace("TBD", "filled")
    f = tmp / "targets.md"
    f.write_text("*Approved by the user on 2027-01-01*\n\n" + text)
    return f


def physics_cells(names=None) -> dict[str, dict]:
    """The development fixtures copied to the seven cells and relabelled as the final shifts
    (stand-ins: report() is given them directly, the integrity checks bypassed)."""
    names = v43c.cell_names() if names is None else names
    src = {c: json.loads((FIX / f"{c}.json").read_text())
           for c in ("fair", "v42_seed0", "allrl_seed0")}
    cells = {}
    for name in names:
        kind, base, seed = v43c.parse(name)
        d = copy.deepcopy(src["fair" if kind == "fair" else f"{kind}_seed0"])
        d["v43_cell"], d["cell"]["name"] = name, base
        shifts = []
        for k, sd in enumerate(v43c.FINAL_SEEDS):
            sh = copy.deepcopy(d["shifts"][k % len(d["shifts"])])
            sh["config"]["seed"] = sd
            sh["kpis"]["shift_s"] *= 1 + 0.03 * (seed or 0) + 0.01 * k
            shifts.append(sh)
        d["shifts"] = shifts
        cells[name] = d
    return cells


def physics_report(tmp: Path, model_rep=None, dev=False, cells=None, targets=None) -> dict:
    bars = phys.read_bars(targets or approved_targets(tmp))
    rep = phys.report(cells or physics_cells(), bars, dev, model_rep)
    rep["integrity"] = {"problems": [], "notes": []}
    return json.loads(json.dumps(rep, default=str))


@pytest.fixture(scope="module")
def prediction(model):
    got, bad = phys.model_prediction(model["rules"], model["policies"])
    assert not bad
    return got


@pytest.fixture(scope="module")
def physics(tmp_path_factory, prediction):
    return physics_report(tmp_path_factory.mktemp("targets"), prediction)


# --------------------------------------------------------------------------- the runs
@pytest.fixture
def tree(tmp_path):
    for f in fw.FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    return tmp_path


def write(root: Path, name: str, obj) -> Path:
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return p


def texts(root: Path) -> dict[str, str]:
    return {f: (root / f).read_text(encoding="utf-8") for f in fw.FILES}


def run(root, model=None, physics=None, archive=True, members=None, apply=False):
    out = root / "out.json"
    argv = ["--root", str(root), "--json", str(out)]
    if model is not None:
        argv += ["--model-report", str(write(root, "results/v4/v43_final/report.json", model))]
    if physics is not None:
        argv += ["--physics-report",
                 str(write(root, "results/v4/v43_cell/final/report.json", physics))]
    if archive:
        argv += ["--archive-sha256", SHA, "--archive-bytes", "234567890", "--archive-list",
                 str(write(root, "in/list.txt", "\n".join(RUNS if members is None
                                                          else members)))]
    if apply:
        argv.append("--apply")
    code = fw.main(argv)
    return code, (json.loads(out.read_text()) if code == 0 else None)


def status(rep: dict) -> dict[str, str]:
    return {a["fill"]: a["status"] for a in rep["actions"]}


# --------------------------------------------------------------------------- the tests
def test_the_constants_are_the_codes():
    plot = script("plot_v43_model")
    assert fw.EVAL_CELLS == ev.EVAL_CELLS and fw.JUDGED == ev.JUDGED
    assert set(fw.REPORTED) == set(ev.VARIANTS) - set(ev.JUDGED)
    assert fw.FINAL_DIGEST == ev.DIGESTS["final"] and fw.JUDGED_UNIT == ev.JUDGED_UNIT
    assert (fw.S1_MARGIN, fw.S2_MARGIN) == (ev.S1_MARGIN, ev.S2_MARGIN)
    assert list(fw.PHYSICS_CELLS) == v43c.cell_names()
    assert fw.PHYSICS_SHIFTS == list(v43c.FINAL_SEEDS)
    assert fw.PHYSICS_MODULES == v43c.FINAL_MODULES == phys.PHYSICS_MODULES
    assert fw.RANK == plot.RANK
    assert fw.wilson(37, 50) == ev.wilson(37, 50)
    assert [fw.verdict_of(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)] == \
        [ev.verdict(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def test_the_docs_hold_each_marker_once():
    t = texts(ROOT)
    for fl in fw.FILLS:
        assert t[fl.file].count(fl.old) == 1, fl.name
    tags = {m[1] for x in t.values() for m in fw.TODO_RE.finditer(x)}
    assert tags <= set(fw.MANUAL), tags


def test_the_synthetic_model_report_is_as_planned(model):
    rep = model["report"]
    assert not fw.check_model_report(rep)
    v = {s: rep["seeds"][s]["verdict"] for s in SEEDS}
    assert [v[s]["s45"] for s in SEEDS] == ["tie", "win", "miss"]
    assert [v[s]["v43"] for s in SEEDS] == ["tie", "tie", "win"]
    assert rep["bar"]["s45"]["fair"] == "svf-imm-noA"


def test_the_weakest_cell_is_the_figures(model):
    plot = script("plot_v43_model")
    for s in SEEDS:
        for v in ev.JUDGED:
            pc = model["report"]["seeds"][s]["judgement"][v]["per_cell"]
            fig = {c: {"verdict": x["verdict"], "ci95_%": x["S1"]["ci95_%"]} for c, x in pc.items()}
            assert fw.weakest(pc) == plot.weakest(fig)
    pc = model["report"]["seeds"]["seed2"]["judgement"]["s45"]["per_cell"]
    assert fw.weakest(pc) == "v41style_seed2"


def test_the_physics_report_carries_its_unrounded_rates(physics):
    assert not fw.check_physics_report(physics)
    for k, a, b in (("C1", "allrl", "fair"), ("C6", "allrl", "v42_svf")):
        for s in SEEDS:
            r = physics[k][s]
            assert round(r[f"{a}_exact"], 2) == r[a] and round(r[f"{b}_exact"], 2) == r[b]
            assert r["change_pct_exact"] == pytest.approx(
                100 * (r[f"{a}_exact"] / r[f"{b}_exact"] - 1))
            assert abs(r["change_pct_exact"] - r["change_pct"]) < 0.05


def test_listing_writes_nothing_and_finds_every_marker(tree):
    before = texts(tree)
    code, rep = run(tree, archive=False)
    assert code == 0 and texts(tree) == before and rep["changed"] == []
    inv = rep["inventory"]
    assert len(inv) == sum(len(list(fw.TODO_RE.finditer(x))) for x in before.values())
    assert sum(x["status"].startswith("auto") for x in inv) == len(fw.FILLS)
    assert all(a["status"] == "manual" for a in rep["actions"])


def test_both_reports_and_the_archive_fill_every_structured_marker(tree, model, physics):
    code, rep = run(tree, model["report"], physics, apply=True)
    assert code == 0
    assert set(status(rep).values()) == {"filled"}, rep["actions"]
    t = texts(tree)
    for tag in ("v4.3 model", "v4.3 physics", "v4.3 release"):
        assert not any(f"TODO({tag})" in x for x in t.values()), tag
    assert {x["tag"] for x in rep["remaining"]} == {"v4.3 prose", "v4.3 figures"}
    readme, results, cards = t["README.md"], t["docs/results.md"], t["docs/model_cards.md"]
    assert "| **tie / win / miss**; the weakest cell against its bar" in readme
    assert " / v41style_seed2) | as good as" in readme.split("| **tie / win / miss**")[1]
    assert "S-45 **tie / win / miss**, S-v43 **tie / tie / win**." in readme
    # the physics numbers, each the report's to 1 decimal
    c1 = physics["C1"]
    rates = " / ".join(fw.rnd(c1[s]["allrl"], 1) for s in SEEDS)
    assert f"| **{rates}** against {fw.rnd(c1['seed0']['fair'], 1)} judged modules" in readme
    # Table 7.1: 6 summary rows and 42 cell rows, the fair cell's own bar
    rows = [ln for ln in results.splitlines() if ln.startswith(("| 0 |", "| 1 |", "| 2 |"))]
    cell_rows = [ln for ln in rows if ln.count("|") == 10 and "| **" in ln]
    assert len(cell_rows) == 42
    assert sum("| fair | svf-imm-noA |" in ln for ln in cell_rows) == 6
    pc = model["report"]["seeds"]["seed2"]["judgement"]["s45"]["per_cell"]["v41style_seed2"]
    want = (f"| 2 | S-45 | v41style_seed2 | {pc['bar']} | "
            f"{fw.model_ci(pc['S1']['mean_%'], pc['S1']['ci95_%'])} |")
    assert any(ln.startswith(want) and ln.endswith("| **miss** |") for ln in cell_rows)
    assert "<!-- Source of Tables 7.1-7.4: results/v4/v43_final/report.json" in results
    assert "<!-- Source of Tables 9.1-9.3: results/v4/v43_cell/final/report.json" in results
    assert "(`cell_scheduler_r2_seed{0,1,2}`)" in cards and f"sha256 `{SHA}`" in cards
    assert "234.6 MB" in cards and "seed 1 `1111111111111111` / `1f1f1f1f1f1f1f1f`" in cards
    # a second run changes nothing
    code, rep2 = run(tree, model["report"], physics, apply=True)
    assert code == 0 and rep2["changed"] == [] and texts(tree) == t
    assert set(status(rep2).values()) == {"absent"}


def test_one_report_fills_only_its_own(tree, model, physics):
    code, rep = run(tree, model=model["report"], archive=False, apply=True)
    st = status(rep)
    assert st["readme: S-45 row"] == "filled" and st["results: Table 7.3 S4"] == "filled"
    assert st["readme: C6 row"] == "manual" and st["card: archive"] == "manual"
    code, rep = run(tree, physics=physics, archive=False, apply=True)
    st = status(rep)
    assert st["results: Table 9.3"] == "filled" and st["readme: S-45 row"] == "absent"


def test_a_tie_is_written_from_the_unrounded_rate(tree, model, physics):
    p = copy.deepcopy(physics)
    p["C1"]["seed0"].update(allrl=59.85, allrl_exact=59.8497)
    code, rep = run(tree, model["report"], p, apply=True)
    assert status(rep)["readme: C1 and C2 row"] == "filled"
    assert "| **59.8 / " in texts(tree)["README.md"]


def test_a_tie_without_its_unrounded_rate_stays(tree, model, physics):
    p = copy.deepcopy(physics)
    p["C1"]["seed0"].update(allrl=59.85)
    p["C1"]["seed0"].pop("allrl_exact")
    code, rep = run(tree, model["report"], p, apply=True)
    st = status(rep)
    assert st["readme: C1 and C2 row"] == "manual" and st["results: Table 9.1"] == "manual"
    assert st["results: physics source"] == "manual"          # (its tables are not all filled)
    assert "| TODO(v4.3 physics): C1 and C2 |" in texts(tree)["README.md"]


def test_numbers_never_round_onto_a_margin():
    assert fw.model_pct(-0.4996) == "−0.4996" and fw.model_pct(0.4951) == "+0.4951"
    assert fw.model_pct(0.0004) == "+0.0004" and fw.model_pct(0.0) == "0.00"
    assert fw.model_pct(-0.4949) == "−0.49" and fw.model_pct(0.1234) == "+0.12"
    assert fw.model_pct(0.125) == "+0.125" and fw.model_pct(-0.955) == "−0.955"   # a dropped 5
    assert fw.pval(1.0) == "1" and fw.pval(0.0001) == "< 0.001" and fw.pval(0.0421) == "0.042"
    assert fw.pval(0.0125) == "0.0125"
    with pytest.raises(fw.Unavailable):                    # a rate's tie without its exact
        fw.exact_rnd({"allrl": 59.85}, "allrl", 1)


def test_the_archive_must_hold_the_locked_runs(tree, model):
    code, rep = run(tree, model["report"], members=RUNS[:2], apply=True)
    a = next(x for x in rep["actions"] if x["fill"] == "card: archive")
    assert a["status"] == "manual" and "cell_scheduler_r2_seed2" in a["why"]


def test_a_report_outside_the_repository_leaves_its_source_comment(tree, model, tmp_path_factory):
    out = tmp_path_factory.mktemp("elsewhere") / "report.json"
    out.write_text(json.dumps(model["report"]))
    assert fw.main(["--root", str(tree), "--model-report", str(out), "--apply"]) == 0
    t = texts(tree)["docs/results.md"]
    assert "<!-- TODO(v4.3 model): the source of Tables 7.1-7.4" in t
    assert "| TODO(v4.3 model): Table 7.2" not in t


def _refused(tree, capsys, **kw) -> str:
    before = texts(tree)
    code, _ = run(tree, apply=True, **kw)
    assert code == 2 and texts(tree) == before
    err = capsys.readouterr().err
    assert err.startswith("REFUSED, nothing written")
    return err


def _set(d: dict, path: str, value) -> None:
    *head, last = path.split(".")
    for k in head:
        d = d[k]
    if value is KeyError:
        del d[last]
    else:
        d[last] = value


def test_the_model_report_is_refused(tree, model, capsys):
    pc = "seeds.seed0.judgement.s45.per_cell"
    cases = {
        "only the final set's one-shot": ("set", "dev"),
        "not the committed final set's": ("set_digest", "x"),
        "bars_apply is not true": ("bars_apply", False),
        "judged unit 'pooled'": ("judged_unit", "pooled"),
        "seeds ['seed0', 'seed1'], not": ("seeds.seed2", KeyError),
        "not the seven": (f"{pc}.fair", KeyError),
        "does not follow from S1-S3": (f"{pc}.fair.verdict", "win"),
        "paired shifts, not 4,000": (f"{pc}.fair.S1.n", 2000),
        "not its weakest cell's": ("seeds.seed2.judgement.s45.every_cell.verdict", "tie"),
        "is not the binding unit's": ("seeds.seed1.verdict.v43", "win"),
        "PENDING at seeds.seed1.policy": ("seeds.seed1.policy", "PENDING"),
        "not run from a clean tree": ("seeds.seed0.git.dirty", True),
        "record different commits": ("seeds.seed1.git.commit", "b" * 40),
        "no S-v43 at 2 % in its judgement": ("seeds.seed0.judgement.v43_ff02", KeyError),
        "is not a seed-2 run": ("seeds.seed2.policy.run", "runs/cell_scheduler_r2_seed0"),
    }
    for msg, (path, value) in cases.items():
        rep = copy.deepcopy(model["report"])
        _set(rep, path, value)
        assert msg in _refused(tree, capsys, model=rep), msg


def test_the_physics_report_is_refused(tree, physics, prediction, capsys, tmp_path):
    cases = {
        "DEVELOPMENT shifts: never a verdict": physics_report(tmp_path, prediction, dev=True),
        "docs/v4_3_targets.md is not approved": physics_report(
            tmp_path, prediction, targets=ROOT / "docs" / "v4_3_targets.md"),
        "pending cells: allrl_seed2": physics_report(
            tmp_path, prediction, cells=physics_cells(v43c.cell_names()[:-1])),
        "PENDING at C6.seed0.model_prediction": physics_report(tmp_path, None),
    }
    edits = {
        "integrity note (a final report has none)": ("integrity.notes", ["x: NON-BINDING"]),
        "not the final [3001": ("C1.seed0.shifts", [100, 101]),
        "the fair cell's number differs": ("C1.seed1.fair", 1.0),
        "on 'development' shifts": ("tilt_descriptive.shifts", "development"),
        "not a scripts/v43_physics_report.py": ("integrity", KeyError),
        "is not S-45 on v42_seed1": ("C6.seed1.model_prediction.cell", "v42_seed0"),
    }
    for msg, (path, value) in edits.items():
        rep = copy.deepcopy(physics)
        _set(rep, path, value)
        cases[msg] = rep
    for msg, rep in cases.items():
        assert msg in _refused(tree, capsys, physics=rep), msg
