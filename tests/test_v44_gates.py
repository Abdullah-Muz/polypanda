"""v4.4 orchestration: the gate readers (polypanda.evaluation.v44_gates) on stub inputs only.
Nothing is simulated, trained or evaluated; every row here is made up to sit on a rule's edge."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_gates as g

ROOT = Path(__file__).resolve().parents[1]


def rows(n, fail=(), t=5.0, stage=None, where=None, dt=None):
    """n rows i = 0..n-1, failing at the indices in `fail`, time t (+ dt[i])."""
    out = []
    for i in range(n):
        r = {"i": i, "success": i not in fail, "failure": "x" if i in fail else None,
             "time_s": t + (dt[i] if dt is not None else 0.0)}
        if stage is not None:
            r["stage"] = stage if i in fail else None
        if where is not None:
            r["where"] = where
        out.append(r)
    return out


def ev(name, n, fail=(), t=5.0, digest="d", **kw):
    return {"summary": {"set": name, "set_digest": digest}, "rows": rows(n, fail, t, **kw)}


def sev(name, n, **kw):
    """The unload script arm's rows, as U1's comparator ran them (B2's env; v44-code5)."""
    return {**ev(name, n, **kw), "actor": {"unload": g.script_arm_record()}}


# --- statistics ---------------------------------------------------------------------------------
def test_mcnemar_and_wilson_match_v42():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        rep = importlib.import_module("place_v42_report")
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    for b, c in ((0, 0), (0, 6), (1, 6), (6, 0), (3, 10)):
        assert g.mcnemar_exact(b, c) == rep.mcnemar_exact(b, c)
    assert g.wilson(15, 1200) == rep.wilson(15, 1200)
    assert round(g.wilson(1185, 1200)[0] * 100, 2) == 97.95     # section 5's floor
    assert round(g.wilson(594, 600)[0] * 100, 2) == 97.84


def test_paired_time_is_place_v42_reports():
    rng = np.random.default_rng(1)
    dt = rng.normal(-0.3, 0.2, 50)
    a, b = rows(50, fail={3}, dt=dt), rows(50, fail={7})
    t = g.paired_time(a, b)
    d = np.array([x["time_s"] - y["time_s"] for x, y in zip(a, b, strict=True)
                  if x["success"] and y["success"]])
    r2 = np.random.default_rng(20261204)
    meds = np.median(d[r2.integers(len(d), size=(10000, len(d)))], axis=1)
    assert t["n"] == 48 and t["median_s"] == round(float(np.median(d)), 3)
    assert t["ci95_s"] == [round(float(x), 3) for x in np.percentile(meds, [2.5, 97.5])]
    with pytest.raises(ValueError):
        g.paired_time(a, rows(49))


def test_not_worse():
    assert g.not_worse(rows(312, fail=set(range(6))), rows(312))["holds"] is False   # 6/0 p .03
    assert g.not_worse(rows(312, fail=set(range(5))), rows(312))["holds"] is True    # p .0625


# --- section 2: the bias check -----------------------------------------------------------------
def bias_check(k=0, med=0.0, p10=-0.5, p90=0.5, seed=None, corr=None):
    cells = {}
    for x, z in g.BIAS_CELLS:
        r = {"n": 20, "median": med, "p10": p10, "p90": p90}
        cells[f"x{x:+.1f}_z{z:+.1f}"] = {"residual_x": dict(r), "residual_z": dict(r)}
    return {"seed": 780000 + 20 * k if seed is None else seed, "n": 20,
            "envs": ["place", "script"], "cells": [list(c) for c in g.BIAS_CELLS],
            "pad_correction_mm": g.bias_pad_correction(k) if corr is None else corr,
            "summary": {"median_tol_mm": 0.3, "spread_tol_mm": 0.75,
                        "envs": {e: {"cells": cells} for e in ("place", "script")}}}


def test_bias_pass_on_the_edges():
    assert g.read_bias_check([bias_check(med=0.3, p10=-0.75, p90=0.75)])["verdict"] == "PASS"
    assert g.read_bias_check([])["verdict"] == "NOT_RUN"


def test_bias_fail_then_recheck_then_user():
    r = g.read_bias_check([bias_check(med=0.31)])
    assert r["verdict"] == "FAIL_FIX_AND_RECHECK" and r["next_seed"] == 780020
    assert g.read_bias_check([bias_check(p90=0.76)])["verdict"] == "FAIL_FIX_AND_RECHECK"
    r = g.read_bias_check([bias_check(0, med=0.4), bias_check(1)])
    assert r["verdict"] == "PASS" and r["checks"][-1]["seed"] == 780020
    ten = [bias_check(k, med=0.5) for k in range(10)]
    r = g.read_bias_check(ten)
    assert r["verdict"] == "TO_THE_USER" and r["rechecks_left"] == 0
    assert ten[-1]["seed"] + 19 == 780199


def test_bias_refuses_other_parameters():
    assert g.read_bias_check([bias_check(seed=780040)])["verdict"] == "INCOMPLETE"   # not next
    assert g.read_bias_check([bias_check(corr=0.0)])["verdict"] == "INCOMPLETE"
    assert g.read_bias_check([bias_check(corr="weld")])["verdict"] == "INCOMPLETE"   # check 0: -0.8
    # a recheck runs the fixed correction, not check 0's -0.8 mm
    r = g.read_bias_check([bias_check(0, med=0.4), bias_check(1, corr=-0.8)])
    assert r["verdict"] == "INCOMPLETE" and "check 1's weld" in " ".join(r["problems"])
    c = bias_check()
    c["envs"] = ["place"]
    assert g.read_bias_check([c])["verdict"] == "INCOMPLETE"
    assert g.read_bias_check([bias_check(), bias_check(1)])["verdict"] == "INCOMPLETE"


# --- section 3: the pilot -----------------------------------------------------------------------
def cells(tray_fail=None, bin_fail=None, split=(19, 30, 11), steps=1_000_000):
    """One validation every 50k; tray_fail / bin_fail: {timesteps: failures} (default 0)."""
    out = []
    b, p, w = split
    for t in range(50_000, steps + 1, 50_000):
        tf = (tray_fail or {}).get(t, 0)
        bf = (bin_fail or {}).get(t, 0)
        out.append({"timesteps": t, "cells": {"fail_bin": f"{b - bf}/{b}",
                                              "pass_tray": f"{p - min(tf, p)}/{p}",
                                              "rework_tray": f"{w - max(0, tf - p)}/{w}"}})
    return out


def flipped(ok=24, seed0=782150, **meta):
    m = {"seed0": seed0, "which": "final", "deterministic": True, "where": "fail_bin",
         "flipped": True, **meta}
    return {"meta": m, "rows": rows(24, fail=set(range(24 - ok)), where="fail_bin")}


def low_z(ok=100, **meta):
    m = {"seed0": 782000, "which": "final", "deterministic": True, "z_mm": -4.0, "x_mm": 0.0,
         "pad_correction_mm": g.PAD_CORRECTION_MM, "belief_model": "I", "clamp": "x+zo", **meta}
    return {"meta": m, "rows": rows(100, fail=set(range(100 - ok)))}


def round2_like():
    """Round 2's GO pilot's shape: trays 1/41 failing at 300k, 17 at 400k, none from 500k."""
    tf = {t: 41 for t in range(50_000, 300_000, 50_000)}
    tf.update({300_000: 40, 350_000: 32, 400_000: 17, 450_000: 4, 500_000: 0})
    bf = {300_000: 3, 350_000: 16, 400_000: 19, 450_000: 17, 500_000: 3}
    return cells(tf, bf)


def test_pilot_go():
    r = g.read_pilot(round2_like(), flipped(), low_z())
    assert r["verdict"] == "GO", r
    assert r["item1"]["trays_reached_at_or_before_500k"] == [500_000]
    assert r["split_first_validation"] == {"fail_bin": 19, "pass_tray": 30, "rework_tray": 11}


def test_pilot_trays_by_500k():
    tf = {t: 41 for t in range(50_000, 550_000, 50_000)}     # trays first reached at 550k
    assert g.read_pilot(cells(tf), flipped(), low_z())["verdict"] == "NO-GO"
    tf[500_000] = 1                                          # 1 failure at 500k: reached
    assert g.read_pilot(cells(tf), flipped(), low_z())["verdict"] == "GO"


def test_pilot_trays_kept_and_bin():
    assert g.read_pilot(cells({700_000: 1}), flipped(), low_z())["verdict"] == "GO"
    assert g.read_pilot(cells({700_000: 2}), flipped(), low_z())["verdict"] == "NO-GO"
    assert g.read_pilot(cells({550_000: 9}), flipped(), low_z())["verdict"] == "GO"  # not kept yet
    assert g.read_pilot(cells(bin_fail={1_000_000: 5}), flipped(), low_z())["verdict"] == "GO"
    assert g.read_pilot(cells(bin_fail={600_000: 6}), flipped(), low_z())["verdict"] == "NO-GO"
    assert g.read_pilot(cells(bin_fail={550_000: 19}), flipped(), low_z())["verdict"] == "GO"
    # another split: at most 5 bin failures still
    r = g.read_pilot(cells(bin_fail={800_000: 5}, split=(21, 28, 11)), flipped(), low_z())
    assert r["verdict"] == "GO" and r["split_first_validation"]["fail_bin"] == 21


def test_pilot_probes():
    assert g.read_pilot(cells(), flipped(23), low_z())["verdict"] == "GO"
    assert g.read_pilot(cells(), flipped(22), low_z())["verdict"] == "NO-GO"
    assert g.read_pilot(cells(), flipped(), low_z(95))["verdict"] == "GO"
    assert g.read_pilot(cells(), flipped(), low_z(94))["verdict"] == "NO-GO"


def test_pilot_incomplete():
    c = cells()
    assert g.read_pilot(c[:-1], flipped(), low_z())["verdict"] == "INCOMPLETE"
    assert g.read_pilot(c + c[-1:], flipped(), low_z())["verdict"] == "INCOMPLETE"
    c2 = cells()
    c2[5]["cells"]["fail_bin"] = "18/18"
    assert g.read_pilot(c2, flipped(), low_z())["verdict"] == "INCOMPLETE"
    for bad in (flipped(seed0=730000), flipped(deterministic=False), flipped(which="900000")):
        assert g.read_pilot(cells(), bad, low_z())["verdict"] == "INCOMPLETE"
    for bad in (low_z(belief_model="E"), low_z(clamp="x"), low_z(pad_correction_mm=0.0),
                low_z(pad_correction_mm=-0.8)):
        assert g.read_pilot(cells(), flipped(), bad)["verdict"] == "INCOMPLETE"


# --- section 3: the lock and the one-shots ------------------------------------------------------
def place_dev_seed(dev_fail=(), v42_fail=(), off_fail=(), dt=0.0, n=312, names=None):
    d, o = names or (g.PLACE_DEV[0], g.PLACE_OFF_DEV[0])
    return {"dev": ev(d, n, dev_fail, 5.0 + dt), "dev_script": ev(d, n),
            "dev_v42": ev(d, n, v42_fail), "off": ev(o, n, off_fail), "off_script": ev(o, n)}


def test_place_lock():
    ok = {s: place_dev_seed() for s in (0, 1, 2)}
    assert g.read_place_lock(ok)["verdict"] == "LOCK"
    edge = {0: place_dev_seed(dev_fail={1, 2, 3}, v42_fail={1}, off_fail={4, 5, 6}, dt=0.2),
            1: place_dev_seed(), 2: place_dev_seed()}
    assert g.read_place_lock(edge)["verdict"] == "LOCK"
    for bad in (dict(dev_fail={1, 2, 3, 4}, v42_fail={1, 2, 3, 4}),  # 4 > 3
                dict(dev_fail={1, 2, 3}),                            # 3 > v4.2's 0 + 2
                dict(off_fail={1, 2, 3, 4}),
                dict(dt=0.25)):                                      # the time bar
        r = g.read_place_lock({0: place_dev_seed(), 1: place_dev_seed(**bad), 2: place_dev_seed()})
        assert r["verdict"] == "NO_LOCK" and not r["seeds"]["1"]["meets"], bad
    assert g.read_place_lock({0: place_dev_seed(), 1: place_dev_seed()})["verdict"] == "INCOMPLETE"
    with pytest.raises(ValueError):
        g.read_place_lock({s: place_dev_seed(names=("place_dev_v1", "place_offcentre_dev_v1"))
                           for s in (0, 1, 2)})
    with pytest.raises(ValueError):
        g.read_place_lock({s: place_dev_seed(n=311) for s in (0, 1, 2)})


def place_final_seed(fail=(), v42_fail=(), off_fail=(), dt=0.0):
    f, o = g.PLACE_FINAL[0], g.PLACE_OFF_FINAL[0]
    return {"final": ev(f, 624, fail, 5.0 + dt), "final_script": ev(f, 624),
            "final_v42": ev(f, 624, v42_fail), "off": ev(o, 624, off_fail),
            "off_script": ev(o, 624)}


def test_place_oneshot():
    r = g.read_place_oneshot({0: place_final_seed(fail={1, 2, 3, 4}, v42_fail={9}),
                              1: place_final_seed(fail={1, 2, 3, 4, 5}, v42_fail={9}),
                              2: place_final_seed(off_fail=set(range(6)), dt=0.21)})
    s = r["seeds"]
    assert s["0"]["PV1"]["holds"] and not s["1"]["PV1"]["holds"]      # 5 > 1 + 3
    assert not s["2"]["PV2"]["holds"] and not s["2"]["time"]["holds"]
    assert s["0"]["time"]["holds"] and s["0"]["PV3_vs_script_reported"]["median_s"] == 0.0


# --- section 4: unload v2 -----------------------------------------------------------------------
def unload_seed(s, dev_fail=(), lost=(), won=(), mism=(), model="C2", present_fail=(),
                frame="tcp", presented=True):
    """Seed s's unload-lock inputs: the dev rows presented (`present_fail`: the dev episodes
    whose presentation failed), the replays failing at the presentation exactly where the
    assigned row's presentation failed (both arms), plus the place's `lost` / `won`."""
    p = g.PLACE_DEV[0]
    place_fail = {100, 101}
    dev = ev(g.UNLOAD_DEV[0], 200, dev_fail)
    for r in dev["rows"]:
        if r["success"]:
            r["present"] = {"success": r["i"] not in present_fail,
                            "failure": "off_front" if r["i"] in present_fail else None}
    dev_s = sev(g.UNLOAD_DEV[0], 200)
    for r in dev_s["rows"]:
        r["present"] = {"success": True, "failure": None}
    ok = [r for r in dev["rows"] if r["success"]]
    which = g.assign(len(ok), 312, s)
    pf = {i for i in range(312) if not ok[which[i]]["present"]["success"]}
    rp = ev(p, 312, (place_fail | set(lost) | pf) - set(won))
    rs = ev(p, 312, pf)
    for run in (rp, rs):
        for r in run["rows"]:
            r["unload_i"] = ok[which[r["i"]]]["i"]
            r["stage"] = "present" if r["i"] in pf else (None if r["success"] else "place")
        run.update({"model": model, "unload_digest": "u", "u_frame": frame,
                    "presented": presented})
    return {"dev": dev, "dev_script": dev_s,
            "check": {"n": 40, "seed": s, "mismatches": list(mism)},
            "replay_policy": rp, "replay_script": rs,
            "place_dev": ev(p, 312, place_fail), "place_dev_script": ev(p, 312)}


def test_unload_lock():
    ok = {s: unload_seed(s) for s in (0, 1, 2)}
    assert g.read_unload_lock(ok, place_locked=True)["verdict"] == "LOCK"
    assert g.read_unload_lock(ok, place_locked=False)["verdict"] == "INCOMPLETE"
    edge = {0: unload_seed(0, dev_fail={1, 2}, lost={1, 2, 3, 4}, won={100}), 1: unload_seed(1),
            2: unload_seed(2)}
    r = g.read_unload_lock(edge, True)
    assert r["verdict"] == "LOCK" and r["seeds"]["0"]["b_replay"]["net_loss"] == 3
    for kw in (dict(dev_fail={1, 2, 3}), dict(lost={1, 2, 3, 4})):
        r = g.read_unload_lock({0: unload_seed(0), 1: unload_seed(1, **kw), 2: unload_seed(2)},
                               True)
        assert r["verdict"] == "NO_LOCK", kw
    r = g.read_unload_lock({s: unload_seed(s, model="I") for s in (0, 1, 2)}, True)
    assert r["verdict"] == "INCOMPLETE"


def test_assign_is_place_gap_replays():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        gap = importlib.import_module("place_gap_replay")
    finally:
        sys.path.remove(str(ROOT / "probes"))
    assert g.ASSIGN_SEED == gap.ASSIGN_SEED == 20261209
    for n, s in ((200, 0), (197, 1), (150, 2), (7, 0)):
        assert g.assign(n, 312, s) == gap.assign(n, 312, s)


def test_unload_lock_a_failed_presentation_fails_both_arms():
    """Revision 2: episode i whose assigned row's presentation failed is a failure for both
    place arms (T1 counts it; T2 is unchanged by it: concordant); the row keeps its place."""
    for pf_rows in ({5}, {5, 6, 7, 8}):
        seeds = {s: unload_seed(s, present_fail=pf_rows) for s in (0, 1, 2)}
        r = g.read_unload_lock(seeds, True)
        assert r["problems"] == []
        for s in ("0", "1", "2"):
            b = r["seeds"][s]["b_replay"]
            ok = [x for x in seeds[int(s)]["dev"]["rows"] if x["success"]]
            which = g.assign(len(ok), 312, int(s))
            pf = {i for i in range(312) if ok[which[i]]["i"] in pf_rows}
            assert b["present_failed_episodes"] == len(pf) > 0
            assert b["net_loss"] == len(pf - {100, 101})
            assert b["T1"] == (len(pf - {100, 101}) >= 4)
            assert b["vs_script"]["only_policy"] == len({100, 101} - pf)
            assert b["vs_script"]["only_script"] == 0
            assert r["seeds"][s]["dev_presentations_reported"]["failed"] == len(pf_rows)
            assert r["seeds"][s]["a_U1_dev"]["failures"] == 0          # (a): the unload alone
    four = g.read_unload_lock({s: unload_seed(s, present_fail={5, 6, 7, 8}) for s in (0, 1, 2)},
                              True)
    assert four["verdict"] == "NO_LOCK"


def test_unload_lock_refuses_a_replay_without_the_presentation_or_in_another_frame():
    base = {s: unload_seed(s, present_fail={5}) for s in (0, 1, 2)}
    for kw, why in ((dict(frame="set-belief"), "TCP frame"), (dict(presented=False), "present"),
                    (dict(frame=None), "TCP frame")):
        r = g.read_unload_lock({**base, 1: unload_seed(1, present_fail={5}, **kw)}, True)
        assert r["verdict"] == "INCOMPLETE" and any(why in p for p in r["problems"]), kw
    # the presentation failures elsewhere than the assigned rows': refused
    bad = unload_seed(1, present_fail={5})
    for row in bad["replay_policy"]["rows"]:
        row["stage"] = "present" if row["i"] == 0 else row["stage"]
    r = g.read_unload_lock({**base, 1: bad}, True)
    assert r["verdict"] == "INCOMPLETE" and any("presentation failures" in p
                                                for p in r["problems"])
    # another row replayed at an episode
    bad = unload_seed(1)
    bad["replay_script"]["rows"][3]["unload_i"] = 199 - bad["replay_script"]["rows"][3]["unload_i"]
    assert any("other unload rows" in p for p in g.read_unload_lock({**base, 1: bad},
                                                                     True)["problems"])
    # dev rows not evaluated through the presentation
    bare = unload_seed(2)
    for row in bare["dev"]["rows"]:
        row.pop("present", None)
    r = g.read_unload_lock({**base, 2: bare}, True)
    assert r["verdict"] == "INCOMPLETE" and any("first two stages" in p for p in r["problems"])


def test_replay_fires_is_place_gap_replays_judge_seed():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        gap = importlib.import_module("place_gap_replay")
    finally:
        sys.path.remove(str(ROOT / "probes"))
    rng = np.random.default_rng(3)
    for _ in range(30):
        a, b, c, d = (rows(312, set(np.flatnonzero(rng.random(312) < q)))
                      for q in rng.uniform(0, 0.05, 4))
        mine, theirs = g.replay_fires(a, b, c, d), gap.judge_seed(a, b, c, d)
        for k in ("lost", "won", "net_loss", "T1", "T2", "T2_already_significant", "fires",
                  "vs_script", "reference_vs_script", "script_net_loss"):
            assert mine[k] == theirs[k], k


def test_unload_oneshot():
    u = g.UNLOAD_FINAL[0]
    r = g.read_unload_oneshot({0: {"final": ev(u, 300, {1, 2, 3}), "final_script": sev(u, 300)},
                               1: {"final": ev(u, 300, {1, 2, 3, 4}), "final_script": sev(u, 300)},
                               2: {"final": ev(u, 300), "final_script": sev(u, 300)}})
    assert [r["seeds"][s]["U1"]["holds"] for s in "012"] == [True, False, True]
    assert r["verdict"] == "READ", r["problems"]


# --- section 5: the chain -----------------------------------------------------------------------
def chain_seed(fail=(), dt=-1.0, guards=True, n=1200):
    c = g.CHAIN[0]
    jitter = np.random.default_rng(5).normal(0, 0.1, n)
    out = {"chain": ev(c, n, fail, 20.0, stage="place", dt=dt + jitter),
           "scripted": {**ev(c, n, (), 20.0, stage="place"), **g.scripted_chain_record()}}
    out.update({k: guards for k in ("U1", "PV1", "PV2", "time_bar")})
    return out


def test_chain_floor_win_tie_miss():
    r = g.read_chain({0: chain_seed(fail=set(range(15))), 1: chain_seed(dt=-0.4),
                      2: chain_seed()})
    v = {s: r["seeds"][s]["verdict"] for s in "012"}
    assert v == {"0": "win", "1": "tie", "2": "win"}
    assert r["headline"] == g.HEADLINE and r["counts_of_3"] == {"win": 2, "tie": 1, "miss": 0}
    assert r["seeds"]["0"]["failures_by_stage"] == {"place": 15}
    r = g.read_chain({0: chain_seed(fail=set(range(16))), 1: chain_seed(), 2: chain_seed()})
    assert r["seeds"]["0"]["verdict"] == "miss" and r["headline"] is None
    assert r["report"] == "2/3 win, 0/3 tie, 1/3 miss"


def test_chain_one_shot_miss_makes_a_miss():
    s1 = chain_seed()
    s1["PV2"] = False
    r = g.read_chain({0: chain_seed(), 1: s1, 2: chain_seed()})
    assert r["seeds"]["1"]["verdict"] == "miss" and r["headline"] is None
    s1["PV2"] = None
    assert g.read_chain({0: chain_seed(), 1: s1, 2: chain_seed()})["verdict"] == "INCOMPLETE"


def test_chain_no_pooled_verdict_and_whole_set():
    r = g.read_chain({0: chain_seed(), 1: chain_seed()})
    assert r["verdict"] == "INCOMPLETE" and r["headline"] is None
    with pytest.raises(ValueError):
        g.read_chain({s: chain_seed(n=600) for s in (0, 1, 2)})


def oneshot_readings(u1_miss=None, pv2_miss=None):
    """The two one-shot readings as `main` writes them (the gate named), every seed holding but
    U1 at seed `u1_miss` (296/300) and PV2 at seed `pv2_miss` (6 failures)."""
    u = g.UNLOAD_FINAL[0]
    U = g.read_unload_oneshot({s: {"final": ev(u, 300, set(range(4)) if s == u1_miss else ()),
                                   "final_script": sev(u, 300)} for s in g.SEEDS})
    P = g.read_place_oneshot({s: place_final_seed(off_fail=set(range(6)) if s == pv2_miss
                                                  else ()) for s in g.SEEDS})
    return {"unload_oneshot": {"gate": "unload-oneshot", **U},
            "place_oneshot": {"gate": "place-oneshot", **P}}


def test_chain_guards_are_read_from_the_oneshot_readings():
    """The final review's M12: the guards come from the one-shot readings, never typed."""
    def bare():
        return {k: v for k, v in chain_seed().items() if k not in g.CHAIN_GUARDS}

    one = oneshot_readings()
    r = g.read_chain({s: bare() for s in g.SEEDS}, oneshots=one)
    assert r["verdict"] == "READ" and r["headline"] == g.HEADLINE
    for s in "012":
        assert r["seeds"][s]["guards"] == dict.fromkeys(g.CHAIN_GUARDS, True)
        assert r["seeds"][s]["guards_from"] == "the one-shot readings"
    r = g.read_chain({s: bare() for s in g.SEEDS}, oneshots=oneshot_readings(u1_miss=1,
                                                                             pv2_miss=2))
    assert [r["seeds"][s]["verdict"] for s in "012"] == ["win", "miss", "miss"]
    assert r["seeds"]["1"]["guards"]["U1"] is False and r["seeds"]["2"]["guards"]["PV2"] is False
    # a guard typed into the spec beside the readings is refused
    typed = {s: chain_seed() for s in g.SEEDS}
    r = g.read_chain(typed, oneshots=one)
    assert r["verdict"] == "INCOMPLETE" and any("typed into the spec" in p for p in r["problems"])
    # a reading missing, of another gate or not READ: INCOMPLETE, never a miss
    r = g.read_chain({s: bare() for s in g.SEEDS},
                     oneshots={"unload_oneshot": one["unload_oneshot"]})
    assert r["verdict"] == "INCOMPLETE" and r["headline"] is None
    assert r["seeds"]["0"]["guards"]["PV1"] is None and r["seeds"]["0"]["guards"]["U1"] is True
    for bad in ({"gate": "unload-oneshot"}, {"verdict": "INCOMPLETE"}):
        wrong = {**one, "place_oneshot": {**one["place_oneshot"], **bad}}
        assert g.read_chain({s: bare() for s in g.SEEDS}, oneshots=wrong)["verdict"] == \
            "INCOMPLETE"
    # the CLI's chain gate always takes them from the spec's two files
    assert g.GATES["chain"]({"seeds": {s: bare() for s in g.SEEDS}, **one})["verdict"] == "READ"
    assert g.GATES["chain"]({"seeds": typed})["verdict"] == "INCOMPLETE"


def test_baseline_never_the_learned_result():
    b = {"arm": ev(g.CHAIN[0], 1200, {3}),
         "scripted": {**ev(g.CHAIN[0], 1200), **g.scripted_chain_record()}}
    r = g.read_baseline({0: b})
    assert r["verdict"] is None and "headline" not in r and r["seeds"]["0"]["failures"] == 1
    b["arm"]["actor"] = {"learned": True}
    with pytest.raises(ValueError):
        g.read_baseline({0: b})


# --- the CLI ------------------------------------------------------------------------------------
def test_cli_wrap_and_pilot(tmp_path):
    (tmp_path / "cells.jsonl").write_text("\n".join(json.dumps(c) for c in round2_like()))
    (tmp_path / "flip_rows.json").write_text(json.dumps(flipped()["rows"]))
    assert g.main(["wrap", "--rows", str(tmp_path / "flip_rows.json"), "--meta", "seed0=782150",
                   "which=final", "deterministic=true", "where=fail_bin", "flipped=yes",
                   "--out", str(tmp_path / "flipped.json")]) == 0
    (tmp_path / "low_z.json").write_text(json.dumps(low_z()))
    spec = {"cells": "cells.jsonl", "flipped": "flipped.json", "low_z": "low_z.json"}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "reading.json"
    assert g.main(["pilot", "--in", str(tmp_path / "spec.json"), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["verdict"] == "GO" and len(res["inputs_sha256"]) == 3
    assert g.main(["pilot", "--in", str(tmp_path / "spec.json"), "--out", str(out)]) == 2
    assert not list(tmp_path.glob("GO*"))


def test_cli_spec_paths_expand_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "c0.json").write_text(json.dumps(bias_check()))
    (tmp_path / "spec.json").write_text(json.dumps({"checks": ["~/c0.json"]}))
    out = tmp_path / "r.json"
    assert g.main(["bias", "--in", str(tmp_path / "spec.json"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "PASS"
