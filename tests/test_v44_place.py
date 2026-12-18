"""v4.4 place evaluators (polypanda.evaluation.v44_place, scripts/evaluate_place_v44.py,
probes/place_v2_replay.py): the sets they take, the actors and C2, the hand-offs they build, and
their output against v44_gates' place-lock, place-oneshot and unload-lock readers (synthetic rows
and v4.2's committed training pool: no physics, no set of the pre-registration)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_place as vp
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
POOL = "data/handoff/cell_place_handoffs_train_v2.json"
V42 = "run:runs/cell_place_r2_seed0@final"
APPROVED = "Approved by the user on 2026-12-20\n# v4.4 pre-registration\n"
CANDIDATE = "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n"


@pytest.fixture(scope="module")
def pool():
    return json.loads((ROOT / POOL).read_text())["handoffs"]


def _ep(h, k=0, **extra):
    return {"target": {"where": "pass_tray", "pocket": k % 8, "floor": 0.0005, "xy": [0.0, 0.0]},
            "tray": {"offset": [0.0, 0.0], "turn": 0.0}, "neighbours": [],
            "noise_seed": 1_000_000_000 + k, "handoff": h, **extra}


def _set(name, eps, rehearsal=False):
    d = {"name": (vs.REHEARSAL + name) if rehearsal else name, "set": name, "kind": "place",
         "n": len(eps), "episodes": eps, "digest": vs.digest_of(eps)}
    return {**d, "rehearsal": True} if rehearsal else d


def _offcentre(pool, name):
    counts = vp.OFFCENTRE_PARTS[name]
    eps = []
    for k in range(counts["rollout"]):
        h = copy.deepcopy(pool[k % len(pool)])
        h["grip_belief_mm"] = [round(1000 * x, 4) for x in h["belief_offset"]]
        h["belief_offset"] = [x / 1000 for x in h["grip_belief_mm"]]
        eps.append(_ep(h, k, offcentre={"part": "rollout"}))
    for j, (z, x) in enumerate(vs.grid_cells(counts["grid"])):
        h = {**pool[j % len(pool)], "belief_model": "I", "pad_correction_mm": -0.8}
        eps.append(_ep(h, j, offcentre={"part": "grid", "cell_mm": [z, x]}))
    return eps


# --- the sets ------------------------------------------------------------------------------------
def test_a_scripted_set_as_drawn(pool):
    eps = [_ep(pool[k], k) for k in range(312)]
    assert vp.set_problems(_set("place_dev_v2", eps)) == []
    assert any("312" in p for p in vp.set_problems(_set("place_dev_v2", eps[:311])))
    assert vp.set_problems(_set("place_dev_v2", eps[:5], rehearsal=True)) == []
    bad = _set("place_dev_v2", eps)
    bad["episodes"] = eps[:-1] + [_ep(pool[0], 9)]
    assert any("digest" in p for p in vp.set_problems(bad))
    assert any("not one of" in p for p in vp.set_problems(_set("place_dev_v1", eps)))
    named = {**_set("place_dev_v2", eps[:5], rehearsal=True), "name": "place_dev_v2"}
    assert any("REHEARSAL_" in p for p in vp.set_problems(named))


def test_an_offcentre_set_holds_section_6s_quarters_and_grid_order(pool):
    for name in vp.OFFCENTRE_PARTS:
        eps = _offcentre(pool, name)
        assert vp.set_problems(_set(name, eps)) == [], name
    eps = _offcentre(pool, "place_offcentre_dev_v1")
    swapped = eps[:234] + [eps[235], eps[234]] + eps[236:]          # two grid cells swapped
    assert any("grid 0" in p for p in vp.set_problems(_set("place_offcentre_dev_v1", swapped)))
    short = eps[:233] + eps[234:]
    assert any("quarters" in p or "312" in p
               for p in vp.set_problems(_set("place_offcentre_dev_v1", short)))
    lying = copy.deepcopy(eps)
    lying[0]["handoff"]["grip_belief_mm"][0] += 1.0                 # the belief is not the grip's
    assert any("grip_belief_mm" in p
               for p in vp.set_problems(_set("place_offcentre_dev_v1", lying)))
    # a rehearsal: the contract per episode, not section 6's counts
    assert vp.set_problems(_set("place_offcentre_dev_v1", eps[230:240], rehearsal=True)) == []
    mixed = [_ep(pool[0], 0, offcentre={"part": "rollout"})] + [_ep(pool[1], 1)]
    assert vp.set_problems(_set("place_dev_v2", mixed, rehearsal=True))


# --- the actors and C2 ---------------------------------------------------------------------------
def test_the_actors():
    assert vp.actor_kind("script") == "script"
    assert vp.actor_kind(V42) == "v42"
    assert vp.actor_kind("run:runs/cell_place_v2_r1_seed1@final") == "v2"
    assert vp.actor_kind("baseline-zo:" + V42) == "baseline"
    assert vp.actor_problems("v42", "place_dev_v2", None)               # --v42-clamp needed
    assert vp.actor_problems("v42", "place_dev_v2", "none") == []
    assert any("not run on place_offcentre_dev_v1" in p
               for p in vp.actor_problems("v42", "place_offcentre_dev_v1", "x"))
    assert vp.actor_problems("v42", "place_offcentre_final_v1", "none") == []   # reported
    assert vp.actor_problems("v2", "place_dev_v2", "x")                 # v4.2's only
    assert vp.run_seed("run:runs/cell_place_v2_r1_seed2@final") == 2
    assert vp.run_seed("baseline-zo:" + V42) == 0
    assert vp.run_seed("script") is None


def test_c2_clips_x_to_the_pool_and_leaves_z_and_the_script_unclipped(pool):
    from polypanda.control.cell_actors import PlaceClamp, PolicyPlace, place_clamp_range
    a = PolicyPlace("run:runs/whatever_seed0@final", clamp=PlaceClamp.parse(vp.C2, POOL))
    lo, hi = place_clamp_range(POOL, 0)
    h = {**pool[0], "belief_offset": [0.004, 0.0, -0.006]}
    got = vp.handed(h, a)
    assert got["belief_offset"] == [hi, 0.0, -0.006]                     # x clipped, z not
    assert h["belief_offset"] == [0.004, 0.0, -0.006]                    # the set's untouched
    assert vp.handed({**h, "belief_offset": [-0.004, 0.0, 0.0]}, a)["belief_offset"][0] == lo
    assert vp.handed(h, None) is h                                       # the script


def test_a_grid_handoff_is_put_at_its_cell_with_model_is_belief(pool):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_place_v2_offcentre as mo
    for z, x in vs.grid_cells(15):
        h = vp.grid_handoff(pool[3], [z, x])
        assert h["belief_model"] == "I" and h["pad_correction_mm"] == -0.8
        assert np.allclose(1000 * np.asarray(h["belief_offset"]), [x, 0.0, z], atol=1e-9)
        assert np.allclose(mo.intended_mm(h, -0.8), [x, mo.realized_mm(pool[3])[1], z],
                           atol=1e-3)


def test_the_replay_handoff_moves_the_module_and_tells_the_grip_belief(pool):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_place_v2_offcentre as mo
    h = pool[5]
    b = 1000 * np.asarray(h["belief_offset"])
    off = {"unload_i": 7, "in_hand_mm": [2.0, 0.1, -3.0], "grip_belief_mm": [0.3, 0.0, -0.5]}
    m = vp.replay_handoff(h, off, "set-belief")
    assert m["belief_offset"] == [0.0003, 0.0, -0.0005]
    assert m["belief_rib"] == h["belief_rib"]
    real = mo.realized_mm(m)                    # where the module is put (x less the correction)
    assert np.allclose([real[0], real[2]], [b[0] + 2.0 - 0.8, b[2] - 3.0], atol=1e-3)
    t = mo.realized_mm(vp.replay_handoff(h, {**off, "grip_rib": 0.25}, "tcp"))
    assert np.allclose([t[0], t[2]], [2.0 - 0.8, -3.0], atol=1e-3)
    assert vp.replay_handoff(h, {**off, "grip_rib": 0.25}, "tcp")["belief_rib"] == 0.25
    with pytest.raises(ValueError):
        vp.replay_handoff(h, off, "belief")


def test_the_unload_rows_the_replay_takes():
    rows = [{"i": i, "success": i % 10 != 3, "in_hand_mm": [0.1 * i, 0.0, -1.0],
             "grip_belief_mm": [0.01, 0.0, -0.2]} for i in range(200)]
    run = {"what": "unload v2 seed 0 on unload_dev_v2", "rows": rows}
    offs = vp.unload_handoffs(run, rehearsal=False)
    assert len(offs) == 180 and offs[0]["unload_i"] == 0 and offs[3]["unload_i"] == 4
    with pytest.raises(ValueError, match="unload_dev_v1"):
        vp.unload_handoffs({**run, "what": "on unload_dev_v1"}, rehearsal=False)
    with pytest.raises(ValueError, match="episodes 0-199"):
        vp.unload_handoffs({**run, "rows": rows[:50]}, rehearsal=False)
    gap = copy.deepcopy(rows)
    gap[0]["grip_belief_mm"] = None
    with pytest.raises(ValueError, match="grip_belief_mm"):
        vp.unload_handoffs({**run, "rows": gap}, rehearsal=False)
    assert len(vp.unload_handoffs({"summary": {"set": "REHEARSAL_unload_dev_v2"},
                                   "rows": rows[:5]}, rehearsal=True)) == 4
    with pytest.raises(ValueError):
        vp.unload_handoffs({"summary": {"set": "REHEARSAL_unload_dev_v2"}, "rows": rows},
                           rehearsal=False)


# --- the output, read by the gates ---------------------------------------------------------------
def _rows(n, fail=(), t=5.0, part=False):
    out = []
    for i in range(n):
        r = {"i": i, "where": "pass_tray", "pocket": i % 8, "handoff": i, "tester": "TA",
             "success": i not in fail, "failure": "not_seated" if i in fail else None,
             "seated": i not in fail, "camera": True, "time_s": t, "peak_force": 10.0,
             "seat": {}}
        if part:
            r |= ({"part": "rollout", "cell_mm": None} if i < n * 3 // 4
                  else {"part": "grid", "cell_mm": [-4.0, 0.0]})
        out.append(r)
    return out


def _data(name, n=None):
    n = vs.SETS[name].n if n is None else n
    return {"name": name, "set": name, "digest": "a" * 12, "n": n}


def _run(name, rows, spec="script", **kw):
    return json.loads(json.dumps(vp.output(rows, _data(name, len(rows)),
                                           {"spec": spec, "script": "FAIR"}, kw)))


def test_the_dev_rows_feed_the_place_lock_reader():
    per = {}
    for s in vg.SEEDS:
        per[str(s)] = {"dev": _run("place_dev_v2", _rows(312, fail=(1, 2), t=5.1)),
                       "dev_script": _run("place_dev_v2", _rows(312)),
                       "dev_v42": _run("place_dev_v2", _rows(312, fail=(4,))),
                       "off": _run("place_offcentre_dev_v1", _rows(312, fail=(300,), part=True)),
                       "off_script": _run("place_offcentre_dev_v1", _rows(312, part=True))}
    res = vg.read_place_lock(per)
    assert res["verdict"] == "LOCK" and res["problems"] == []
    assert per["0"]["off"]["summary"]["by_part"]["grid z-4 x0"] == "77/78"
    per["2"]["dev"] = _run("place_dev_v2", _rows(312, fail=(1, 2, 3, 4)))
    assert vg.read_place_lock(per)["verdict"] == "NO_LOCK"
    other = _run("place_dev_v2", _rows(312))
    other["summary"]["set_digest"] = "b" * 12
    per["2"]["dev_script"] = other
    with pytest.raises(ValueError, match="digests"):
        vg.read_place_lock(per)


def test_a_rehearsal_or_a_short_run_is_never_a_reading(pool):
    reh = vp.output(_rows(312), {**_data("place_dev_v2"), "name": "REHEARSAL_place_dev_v2",
                                 "rehearsal": True}, {"script": "FAIR"})
    assert reh["rehearsal"] is True and reh["one_shot"] is False
    with pytest.raises(ValueError, match="not place_dev_v2"):
        vg.rows_of(reh, vg.PLACE_DEV)
    with pytest.raises(ValueError, match="episodes 0-311"):
        vg.rows_of(_run("place_dev_v2", _rows(40)), vg.PLACE_DEV)
    assert _run("place_final_v2", _rows(624))["one_shot"] is True


def test_the_oneshot_rows_feed_the_place_oneshot_reader():
    per = {str(s): {"final": _run("place_final_v2", _rows(624, fail=(1,))),
                    "final_script": _run("place_final_v2", _rows(624)),
                    "final_v42": _run("place_final_v2", _rows(624)),
                    "off": _run("place_offcentre_final_v1", _rows(624, part=True)),
                    "off_script": _run("place_offcentre_final_v1", _rows(624, part=True)),
                    "off_v42": _run("place_offcentre_final_v1", _rows(624, fail=(9,),
                                                                     part=True))}
           for s in vg.SEEDS}
    res = vg.read_place_oneshot(per)
    assert res["verdict"] == "READ"
    assert all(v["PV1"]["holds"] and v["PV2"]["holds"] for v in res["seeds"].values())
    assert res["seeds"]["0"]["v42_on_offcentre_reported"] == 1


def test_the_replay_and_check_feed_the_unload_lock_reader():
    def replay(fail, model="C2", digest="u" * 16):
        return _run("place_dev_v2", _rows(312, fail=fail), model=model, unload_digest=digest)

    def seed(s, fail=()):
        return {"dev": {"summary": {"set": "unload_dev_v2"},
                        "rows": [{"i": i, "success": True, "time_s": 9.0, "failure": None}
                                 for i in range(200)]},
                "dev_script": {"summary": {"set": "unload_dev_v2"},
                               "rows": [{"i": i, "success": True, "time_s": 9.5,
                                         "failure": None} for i in range(200)]},
                "check": {"n": 40, "seed": s, "model": "C2", "mismatches": []},
                "replay_policy": replay(fail), "replay_script": replay(()),
                "place_dev": _run("place_dev_v2", _rows(312)),
                "place_dev_script": _run("place_dev_v2", _rows(312))}

    per = {str(s): seed(s) for s in vg.SEEDS}
    res = vg.read_unload_lock(per, place_locked=True)
    assert res["verdict"] == "LOCK", res["problems"]
    per["1"] = seed(1, fail=(1, 2, 3, 4))
    res = vg.read_unload_lock(per, place_locked=True)
    assert res["verdict"] == "NO_LOCK" and res["seeds"]["1"]["b_replay"]["T1"]
    per["1"] = seed(1)
    per["1"]["replay_script"] = replay((), digest="v" * 16)
    assert any("other offsets" in p for p in vg.read_unload_lock(per, True)["problems"])


def test_the_check_compares_the_committed_rows():
    got = [{"i": i, "success": True, "failure": None, "time_s": 5.0, "steps": 100,
            "peak_force": 9.0} for i in range(3)]
    assert vp.check_mismatches(got, got) == []
    off = copy.deepcopy(got)
    off[1]["time_s"] = 5.002
    assert [m["i"] for m in vp.check_mismatches(got, off)] == [1]
    data = {"name": "place_dev_v2", "digest": "a" * 12}
    run = {"summary": {"set": "place_dev_v2", "set_digest": "a" * 12},
           "actor": {"spec": "run:runs/p_seed0@final"}}
    assert vp.committed_problems(run, data, "run:runs/p_seed0@final") == []
    assert vp.committed_problems(run, data, "run:runs/p_seed1@final")
    assert vp.committed_problems(run, data, None)                     # not the script's
    assert vp.committed_problems({**run, "summary": {"set": "place_dev_v2",
                                                     "set_digest": "b" * 12}}, data,
                                 "run:runs/p_seed0@final")


# --- the guards ----------------------------------------------------------------------------------
def test_a_real_set_needs_the_approved_text_and_a_one_shot_the_go(tmp_path):
    assert vp.real_problems("place_dev_v2", tmp_path / "GO", text=CANDIDATE)
    assert vp.real_problems("place_dev_v2", tmp_path / "GO", text=APPROVED) == []
    assert any("GO file" in p for p in vp.real_problems("place_final_v2", tmp_path / "GO",
                                                         text=APPROVED))


def test_the_evaluator_refuses(tmp_path, pool):
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_place_v44 as ev

    def args(**kw):
        d = {"actor": "script", "v42_clamp": None, "one_shot": False, "n": 0,
             "go": tmp_path / "GO", "out": str(tmp_path / "out.json")}
        return argparse.Namespace(**{**d, **kw})

    reh = _set("place_final_v2", [_ep(pool[0])], rehearsal=True)
    assert ev.problems(reh, args()) == []                       # a rehearsal: any banner
    assert ev.problems(reh, args(one_shot=True))                # --one-shot is the real set's
    assert ev.problems(reh, args(actor=V42))                    # --v42-clamp needed
    assert ev.problems(reh, args(actor=V42, v42_clamp="x")) == []
    (tmp_path / "out.json").write_text("{}")
    assert any("exists" in p for p in ev.problems(reh, args()))
    real = _set("place_final_v2", [_ep(pool[0])] * 624)
    bad = ev.problems(real, args(out=str(tmp_path / "o2.json")))
    assert any("one-shot" in p for p in bad)
    assert any("preregistration" in p or "banner" in p or "Approved" in p for p in bad)
    f = tmp_path / "real.json"
    f.write_text(json.dumps(real))
    assert ev.main([str(f), "--actor", "script", "--out", str(tmp_path / "o3.json")]) == 2
    assert not (tmp_path / "o3.json").exists()
