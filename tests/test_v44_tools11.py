"""v4.4 tools11 (NOT pre-registered): the code follow-ups of the whole review of 2026-12-19, as
patch 0002 writes them into docs/v4_4_preregistration.md (contingent on the user confirming it).
Stand-ins only: nothing is simulated beyond a rehearsal draw's env resets, trained or evaluated.

1. Section 4 (b) and section 0's INCOMPLETE: a `check --n 40` that does not reproduce the
   committed rows is INCOMPLETE (no verdict), never NO_LOCK; the ledger records nothing and the
   round is not used up. Every gate's malformed input is INCOMPLETE, never a verdict.
2. Section 6: the off-centre grid's cells within place v2's pool belief range, checked when the
   set is drawn (`v44_grid_range`, hooked into v44_sets.draw_offcentre_set).
3. Section 0's statistics: two-sided exact McNemar by its formula; the bootstrap interval the
   2.5th / 97.5th percentiles of the 10,000 resampled medians (numpy's default interpolation);
   "CI below 0" its upper end below 0; every bar read on the unrounded values.
(4. The approval line: tests/test_v44_approval_line.py and the launchers' tests.)"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_grid_range as vgr
from polypanda.evaluation import v44_ledger as L
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
THROWAWAY = 551_000


def rows(n, fail=(), t=5.0, dt=None):
    return [{"i": i, "success": i not in fail, "failure": "x" if i in fail else None,
             "time_s": t + (dt[i] if dt is not None else 0.0)} for i in range(n)]


def ev(name, n, fail=(), t=5.0, digest="d", dt=None):
    return {"summary": {"set": name, "set_digest": digest}, "rows": rows(n, fail, t, dt)}


# --- 1. INCOMPLETE ------------------------------------------------------------------------------
def unload_seed(s, mism=(), dev_fail=(), lost=()):
    """Seed s's unload-lock inputs (as tests/test_v44_gates.unload_seed builds them): every
    successful dev row presented, the replays in the TCP frame under C2."""
    p = g.PLACE_DEV[0]
    dev = ev(g.UNLOAD_DEV[0], 200, dev_fail)
    for r in dev["rows"]:
        if r["success"]:
            r["present"] = {"success": True, "failure": None}
    dev_s = ev(g.UNLOAD_DEV[0], 200)
    dev_s["actor"] = {"unload": g.script_arm_record()}   # B2's env (v44-code5)
    for r in dev_s["rows"]:
        r["present"] = {"success": True, "failure": None}
    ok = [r for r in dev["rows"] if r["success"]]
    which = g.assign(len(ok), 312, s)
    rp, rs = ev(p, 312, set(lost)), ev(p, 312)
    for run in (rp, rs):
        for r in run["rows"]:
            r["unload_i"] = ok[which[r["i"]]]["i"]
            r["stage"] = None if r["success"] else "place"
        run.update({"model": "C2", "unload_digest": "u", "u_frame": "tcp", "presented": True})
    return {"dev": dev, "dev_script": dev_s,
            "check": {"n": 40, "seed": s, "mismatches": list(mism)},
            "replay_policy": rp, "replay_script": rs,
            "place_dev": ev(p, 312), "place_dev_script": ev(p, 312)}


def test_a_check_mismatch_is_incomplete_not_no_lock():
    """Section 4 (b) (0002): "check --n 40 must reproduce the committed rows first; if it does
    not, the lock is not read (INCOMPLETE, section 0): the mismatch goes to the user and is not a
    round's failure". Before tools11 the mismatch was folded into the seed's verdict: NO_LOCK."""
    ok = {s: unload_seed(s) for s in (0, 1, 2)}
    assert g.read_unload_lock(ok, True)["verdict"] == "LOCK"
    bad = {**ok, 1: unload_seed(1, mism=[{"i": 3, "actor": "policy"}])}
    r = g.read_unload_lock(bad, True)
    assert r["verdict"] == "INCOMPLETE"
    assert any("did not reproduce the committed rows" in p and "not a round's failure" in p
               for p in r["problems"])
    assert r["seeds"]["1"]["b_replay"]["check_reproduced"] is False      # reported
    assert r["seeds"]["1"]["meets"] is True                              # not a miss
    # even where the seed would also miss, the mismatch gives no verdict: it is read again
    worse = {**ok, 1: unload_seed(1, mism=[{"i": 3}], dev_fail={1, 2, 3})}
    assert g.read_unload_lock(worse, True)["verdict"] == "INCOMPLETE"
    for chk in ({"n": 40, "seed": 1}, {"n": 40, "seed": 1, "mismatches": "none"},
                {"n": 20, "seed": 1, "mismatches": []}, {"n": 40, "seed": "x", "mismatches": []}):
        r = g.read_unload_lock({**ok, 1: {**unload_seed(1), "check": chk}}, True)
        assert r["verdict"] == "INCOMPLETE", chk


def _ledger_at_unload_seeds() -> list[dict]:
    return [{"kind": "bias", "verdict": "PASS"}, {"kind": "drawn", "verdict": None, "ref": "x"},
            {"kind": "pilot", "verdict": "GO", "skill": "place_v2", "round": 1},
            {"kind": "lock", "verdict": "LOCK", "skill": "place_v2", "round": 1,
             "checkpoints": {str(s): {"run": f"cell_place_v2_r1_seed{s}",
                                      "sha256": dict.fromkeys(L.CHECKPOINT_FILES, "a" * 64)}
                             for s in (0, 1, 2)}},
            {"kind": "pilot", "verdict": "GO", "skill": "unload_v2", "round": 1}]


def test_the_ledger_counts_no_round_for_an_incomplete_lock(tmp_path):
    """The round counter never sees the mismatch: the reading cannot be recorded, the round
    stays open and its lock may be read again; a NO_LOCK, by contrast, uses the round up."""
    st = L.replay(_ledger_at_unload_seeds())
    r = g.read_unload_lock({**{s: unload_seed(s) for s in (0, 2)},
                            1: unload_seed(1, mism=[{"i": 0}])}, True)
    reading = {"gate": "unload-lock", **r}
    with pytest.raises(ValueError, match="INCOMPLETE"):
        L.event_from_reading("lock", reading, "unload_v2", 1)
    assert st["unload_v2"]["round"] == 1 and st["unload_v2"]["rounds_used"] == 0
    assert L.may_start(st, "unload_v2", 1, "seeds") is None
    # the CLI: nothing written to the ledger
    led = tmp_path / "ledger.jsonl"
    led.write_text("".join(json.dumps(e) + "\n" for e in _ledger_at_unload_seeds()))
    rp = tmp_path / "reading.json"
    rp.write_text(json.dumps(reading))
    before = led.read_text()
    assert L.main(["record", "--kind", "lock", "--skill", "unload_v2", "--round", "1",
                   "--reading", str(rp), "--ledger", str(led)]) == 2
    assert led.read_text() == before
    # a NO_LOCK is a round
    no = L.replay(_ledger_at_unload_seeds() + [L.event_from_reading(
        "lock", {"gate": "unload-lock", "verdict": "NO_LOCK", "problems": []}, "unload_v2", 1)])
    assert no["unload_v2"]["round"] == 2 and no["unload_v2"]["rounds_used"] == 1


def test_the_ledger_refuses_a_verdict_beside_problems():
    with pytest.raises(ValueError, match="INCOMPLETE"):
        L.event_from_reading("lock", {"gate": "unload-lock", "verdict": "NO_LOCK",
                                      "problems": ["seed 1: the check ..."]}, "unload_v2", 1)


def bias_check(k=0, n=20, drop=None):
    cells = {}
    for x, z in g.BIAS_CELLS:
        r = {"n": n, "median": 0.0, "p10": -0.5, "p90": 0.5}
        cells[f"x{x:+.1f}_z{z:+.1f}"] = {"residual_x": dict(r), "residual_z": dict(r)}
    if drop:
        cells.pop(drop)
    return {"seed": 780000 + 20 * k, "n": 20, "envs": ["place", "script"],
            "cells": [list(c) for c in g.BIAS_CELLS],
            "pad_correction_mm": g.bias_pad_correction(k),
            "summary": {"median_tol_mm": 0.3, "spread_tol_mm": 0.75,
                        "envs": {e: {"cells": cells} for e in ("place", "script")}}}


def test_a_malformed_bias_check_is_incomplete_and_uses_no_recheck():
    """Before tools11 a summary missing a cell, or a residual over other than 20 episodes,
    counted as a failed check (FAIL_FIX_AND_RECHECK, a recheck used up); and a check of other
    parameters read "REFUSED". Both are section 0's INCOMPLETE now: no verdict."""
    assert g.read_bias_check([bias_check()])["verdict"] == "PASS"
    for bad in (bias_check(drop="x+0.0_z+0.0"), bias_check(n=19)):
        r = g.read_bias_check([bad])
        assert r["verdict"] == "INCOMPLETE" and r["next_seed"] is None, r
        with pytest.raises(ValueError, match="INCOMPLETE"):
            L.event_from_reading("bias", {"gate": "bias", **r})
    c = bias_check()
    c["summary"]["envs"]["script"]["cells"]["x+5.0_z+0.0"]["residual_z"] = None
    assert g.read_bias_check([c])["verdict"] == "INCOMPLETE"
    c = bias_check()
    c["pad_correction_mm"] = 0.0
    assert g.read_bias_check([c])["verdict"] == "INCOMPLETE"


GATE_VERDICTS = {v for vs_ in L.KINDS.values() for v in vs_ if v is not None} | {"READ"}


@pytest.mark.parametrize("gate", sorted(g.GATES))
def test_no_gate_gives_a_verdict_on_an_empty_spec(gate, tmp_path, capsys):
    """Every gate, handed a spec with nothing in it: no verdict the ledger could count (an
    INCOMPLETE reading, or no reading and the CLI's INCOMPLETE refusal)."""
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    out = tmp_path / "reading.json"
    rc = g.main([gate, "--in", str(spec), "--out", str(out)])
    if out.exists():
        r = json.loads(out.read_text())
        assert rc == 0 and r["verdict"] in ("INCOMPLETE", None), r["verdict"]
        assert r["verdict"] not in GATE_VERDICTS
    else:
        assert rc == 2 and "INCOMPLETE" in capsys.readouterr().out


def test_a_malformed_gate_input_reads_incomplete_at_the_cli(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"seeds": {"0": {"final": {"rows": [{"i": 0}]}}}}))
    out = tmp_path / "reading.json"
    assert g.main(["unload-oneshot", "--in", str(spec), "--out", str(out)]) == 2
    assert "REFUSE: INCOMPLETE (section 0" in capsys.readouterr().out and not out.exists()


# --- 2. the grid inside place v2's pool belief range ---------------------------------------------
def _pool(root: Path, x_mm=(-5.0, 5.0), z_mm=(-7.0, 9.0)) -> Path:
    from polypanda.training.place_v2_round import POOL
    hs = [{"i": 0, "belief_offset": [x_mm[0] / 1000, 0.0, z_mm[0] / 1000]},
          {"i": 1, "belief_offset": [x_mm[1] / 1000, 0.0, z_mm[1] / 1000]},
          {"i": 2, "belief_offset": [0.0, 0.0, 0.0]}]
    p = root / POOL
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"digest": vs.digest_of(hs), "handoffs": hs}))
    return p


def test_every_grid_cell_inside_the_range_passes_and_is_recorded(tmp_path):
    _pool(tmp_path)
    rec = vgr.check_grid(vs.grid_cells(78), rehearsal=False, root=tmp_path)
    assert rec["checked"] and rec["outside"] == [] and rec["cells"] == 15
    assert rec["belief_range_mm"] == {"x": [-5.0, 5.0], "z": [-7.0, 9.0]}
    # the borders are inside (C2's clip leaves a value on its edge unchanged)
    _pool(tmp_path, x_mm=(-4.0, 4.0), z_mm=(-6.0, 8.0))
    assert vgr.check_grid(vs.grid_cells(156), rehearsal=False, root=tmp_path)["outside"] == []


@pytest.mark.parametrize("x_mm, z_mm, cell", [((-5.0, 5.0), (-7.0, 7.9), "z 8.0"),
                                              ((-5.0, 5.0), (-5.9, 9.0), "z -6.0"),
                                              ((-3.9, 5.0), (-7.0, 9.0), "x -4.0"),
                                              ((-5.0, 3.99), (-7.0, 9.0), "x 4.0")])
def test_a_cell_outside_the_range_stops_the_drawing(tmp_path, x_mm, z_mm, cell):
    """Section 6 (0002): "if any cell lies outside it nothing is drawn and the user decides". The
    review's case: no roll-out's belief reaches +8 mm, so C2 would clip the z +8 row."""
    _pool(tmp_path, x_mm, z_mm)
    with pytest.raises(ValueError, match="outside place v2's pool belief range") as e:
        vgr.check_grid(vs.grid_cells(78), rehearsal=False, root=tmp_path)
    assert cell in str(e.value) and "the user decides" in str(e.value)


def test_the_real_draw_needs_place_v2s_pool_a_rehearsal_records_its_absence(tmp_path):
    with pytest.raises(ValueError, match="no place v2 pool"):
        vgr.check_grid(vs.grid_cells(78), rehearsal=False, root=tmp_path)
    rec = vgr.check_grid(vs.grid_cells(78), rehearsal=True, root=tmp_path)
    assert rec["checked"] is False and "rehearsal" in rec["why"]


def _offcentre_inputs(tmp_path, name="place_offcentre_dev_v1", seed=THROWAWAY, n_roll=3):
    """As tests/test_v44_sets.py's (a copy: that file is also edited on v44-tools10)."""
    base = json.loads((ROOT / "data/handoff/cell_place_handoffs_train_v2.json").read_text())
    hs = base["handoffs"][:4]
    pool = {"seed": vs.derived_seed(seed, f"{name}/grid"), "fast": True, "n": len(hs),
            "digest": vs.digest_of(hs), "handoffs": hs}
    p = tmp_path / "grid_base.json"
    p.write_text(json.dumps(pool))
    rs = []
    for k in range(n_roll):
        rs.append({**hs[k], "i": k, "stream_j": 2 * k, "pool_part": "set_rollout",
                   "rollout_reset_seed": 1_500_000_000 + k,
                   "grip_belief_mm": [round(1000 * float(v), 4) for v in hs[k]["belief_offset"]],
                   "capture": {"success": True, "failure": None,
                               "present_seed": 1_600_000_000 + k, "judge": "proxy"}})
    roll = {"part": "set_rollouts", "set": name, "seed": seed, "rehearsal": True, "judge": "proxy",
            "run": {"run": "script"}, "digest": vs.digest_of(rs), "handoffs": rs}
    return pool, str(p), roll


def test_the_drawing_calls_the_check_before_it_draws(tmp_path, monkeypatch):
    """The hook in v44_sets.draw_offcentre_set: a 4-episode rehearsal (its one grid cell, z -6
    x -4) is drawn with the check recorded in its header when the cell is inside place v2's pool
    range, and nothing is drawn when it is not."""
    root = tmp_path / "checkout"
    monkeypatch.setattr(vgr, "ROOT", root)
    pool, path, roll = _offcentre_inputs(tmp_path)
    _pool(root)
    d = vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4, pool=pool,
                pool_path=path, rollouts=roll)
    rec = d["grid_in_pool_belief_range"]
    assert rec["checked"] and rec["outside"] == [] and rec["cells"] == 1
    _pool(root, z_mm=(-5.5, 9.0))                       # the cell's z -6 now outside
    calls = []
    monkeypatch.setattr("polypanda.environments.cell_place.CellPlaceEnv",
                        lambda *a, **k: calls.append(a) or pytest.fail("drawn"))
    with pytest.raises(ValueError, match="nothing is drawn|Nothing is drawn"):
        vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4, pool=pool,
                pool_path=path, rollouts=roll)
    assert calls == []


# --- 3. section 0's statistics, pinned -----------------------------------------------------------
def _binom_two_sided(b: int, c: int) -> float:
    """Section 0's formula, written out: p = 2 · P(X ≤ min(b, c)), X ~ Binomial(b + c, 1/2),
    capped at 1."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) * 0.5 ** n for i in range(min(b, c) + 1)))


def test_mcnemar_is_two_sided_by_section_0s_formula():
    for b in range(0, 13):
        for c in range(0, 13):
            assert g.mcnemar_exact(b, c) == pytest.approx(_binom_two_sided(b, c), abs=1e-15)
            assert g.mcnemar_exact(b, c) == g.mcnemar_exact(c, b)          # symmetric
    assert g.mcnemar_exact(5, 0) == 0.0625                    # the appendix: "p >= 0.0625"
    assert g.mcnemar_exact(6, 0) == 0.03125
    assert g.mcnemar_exact(0, 0) == 1.0 and g.mcnemar_exact(3, 3) == 1.0
    # one-sided would be half: 5:0 at 0.031 would fail PV1, PV2, U1 at their caps; it holds
    assert g.not_worse(rows(624, fail=set(range(5))), rows(624))["holds"] is True
    assert g.not_worse(rows(624, fail=set(range(6))), rows(624))["holds"] is False
    # "more failures with p < 0.05 fails": fewer failures never fails, whatever p
    assert g.not_worse(rows(624), rows(624, fail=set(range(20))))["holds"] is True


def test_mcnemar_matches_scipys_two_sided_binomial_test():
    stats = pytest.importorskip("scipy.stats")
    for b, c in ((5, 0), (6, 0), (6, 1), (10, 3), (0, 9), (12, 12), (1, 0)):
        want = stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
        assert g.mcnemar_exact(b, c) == pytest.approx(want, rel=1e-12)


def test_the_bootstrap_interval_is_section_0s():
    """10,000 resamples of the both-success differences in episode order, a fresh
    default_rng(20261204), the 2.5th and 97.5th percentiles of the resampled medians with numpy's
    default (linear) interpolation; scripts/place_v42_report.py's own paired() agrees."""
    rng = np.random.default_rng(7)
    a, b = rows(80, fail={2, 9}, dt=rng.normal(-0.6, 0.3, 80)), rows(80, fail={11})
    t = g.paired_time(a, b)
    d = np.array([x["time_s"] - y["time_s"] for x, y in zip(a, b, strict=True)
                  if x["success"] and y["success"]])
    r = np.random.default_rng(20261204)
    meds = np.median(d[r.integers(len(d), size=(10_000, len(d)))], axis=1)
    want = np.quantile(meds, [0.025, 0.975], method="linear")
    assert t["n"] == 77 and t["exact"]["median_s"] == float(np.median(d))
    assert t["exact"]["ci95_s"] == [float(x) for x in want]
    assert t["ci95_s"] == [round(float(x), 3) for x in want]
    assert t["median_s"] == round(float(np.median(d)), 3)
    # a second interval draws from a fresh generator: the same numbers again
    assert g.paired_time(a, b) == t


def test_every_bar_reads_the_unrounded_values():
    """The whole review's nit: rounding to 1 ms before the comparison could carry a value over a
    border. +0.2004 s rounds to +0.2 (the time bar would hold) and -0.4996 s to -0.5 (the win
    would hold); an upper end of -0.0004 s rounds to -0.0 (not below 0)."""
    over = g.paired_time(rows(50, t=5.2004), rows(50))
    assert over["median_s"] == 0.2 and not g.time_at_most(over, g.TIME_BAR_S)
    at = g.paired_time(rows(50, t=5.2), rows(50))            # 0.20000000000000018: float noise
    assert at["exact"]["median_s"] > 0.2 and g.time_at_most(at, g.TIME_BAR_S)
    short = g.paired_time(rows(50, t=4.5004), rows(50))
    assert short["median_s"] == -0.5 and not g.time_at_most(short, g.WIN_S)
    near = g.paired_time(rows(50, t=4.9996), rows(50))
    assert near["ci95_s"][1] == -0.0 and g.ci_below_zero(near)
    # a reading or a probe summary without `exact` is read as given
    assert g.time_at_most({"median_s": 0.2, "ci95_s": [0.1, 0.3]}, g.TIME_BAR_S)
    assert not g.ci_below_zero({"median_s": -1.0, "ci95_s": [-1.2, 0.0]})
    assert not g.ci_below_zero({"median_s": None, "ci95_s": None})


def test_the_chain_win_reads_the_unrounded_median():
    """Section 5: a median of -0.4996 s is not "at least 0.5 s shorter", rounded or not."""
    n = g.CHAIN[1]
    seeds = {s: {"chain": ev(g.CHAIN[0], n, t=4.5004),
                 "scripted": {**ev(g.CHAIN[0], n), **g.scripted_chain_record()},
                 "U1": True, "PV1": True, "PV2": True, "time_bar": True} for s in (0, 1, 2)}
    r = g.read_chain(seeds)
    assert r["verdict"] == "READ" and all(v["verdict"] == "tie" for v in r["seeds"].values())
    seeds = {s: {**v, "chain": ev(g.CHAIN[0], n, t=4.4996)} for s, v in seeds.items()}
    assert all(v["verdict"] == "win" for v in g.read_chain(seeds)["seeds"].values())
