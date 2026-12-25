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
        h = {**pool[j % len(pool)], "belief_model": "I", "pad_correction_mm": vp.PAD_CORRECTION_MM}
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
    assert vp.actor_problems("v42", "place_dev_v2", None) == []         # x, section 3's
    assert vp.actor_problems("v42", "place_dev_v2", "x") == []
    assert vp.actor_problems("v42", "place_dev_v2", "none")             # fixed at x
    assert vp.V42_CLAMPS == ("x",)
    with pytest.raises(ValueError):
        vp.place_actor(V42, "none")
    assert any("not run on place_offcentre_dev_v1" in p
               for p in vp.actor_problems("v42", "place_offcentre_dev_v1", "x"))
    assert vp.actor_problems("v42", "place_offcentre_final_v1", "x") == []      # reported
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
        assert h["belief_model"] == "I" and h["pad_correction_mm"] == "weld"
        assert np.allclose(1000 * np.asarray(h["belief_offset"]), [x, 0.0, z], atol=1e-9)
        assert np.allclose(mo.intended_mm(h, "weld"), [x, mo.realized_mm(pool[3])[1], z],
                           atol=1e-3)
        assert np.isclose(1000 * h["weld"][3], x, atol=1e-6)       # the weld holds it at x


def test_the_replay_handoff_is_the_tcp_frame_literal_and_keeps_the_sets_rib(pool):
    """Section 4 (b): the module's true centre put at the row's realized place (the end of its
    presentation) in the TCP frame, x less the pad correction, y the set's; the belief the row's
    grip belief (y 0); the rib, the orientation, the arm the set's hand-off's."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_place_v2_offcentre as mo
    assert vp.U_FRAMES == ("tcp",)
    for k in (5, 17):
        h = pool[k]
        off = {"unload_i": 7, "present_ok": True, "realized_mm": [2.0, 0.1, -3.0],
               "grip_belief_mm": [0.3, 0.02, -0.5], "grip_rib": 0.25}
        m = vp.replay_handoff(h, off)
        assert m["belief_offset"] == [0.0003, 0.0, -0.0005]
        assert m["belief_rib"] == h["belief_rib"]                     # the set's rib, not 0.25
        real = mo.realized_mm(m)    # where the module is put: x less its own weld gap
        gap = 1000 * (h["rel_pos"][0] - h["weld"][3])
        assert np.allclose([real[0], real[2]], [2.0 + gap, -3.0], atol=1e-3)
        assert np.isclose(1000 * m["weld"][3], 2.0, atol=1e-6)    # where the settle brings it
        assert np.isclose(real[1], mo.realized_mm(h)[1], atol=1e-6)    # y as the set's
        assert m["arm_q"] == h["arm_q"] and m["rel_quat"] == h["rel_quat"]
        # the cell's error is the row's: realized place minus grip belief (x before settling)
        assert np.isclose(real[2] - 1000 * m["belief_offset"][2], -3.0 + 0.5, atol=1e-3)
    with pytest.raises(ValueError, match="presentation failed"):
        vp.replay_handoff(pool[5], {**off, "present_ok": False, "realized_mm": None})
    with pytest.raises(TypeError):
        vp.replay_handoff(pool[5], off, "set-belief")                 # no other frame


def _unload_rows(n=200, present_fail=(), drop_real=()):
    rows = []
    for i in range(n):
        r = {"i": i, "success": i % 10 != 3, "in_hand_mm": [0.1 * i, 0.0, -1.0],
             "grip_belief_mm": [0.01, 0.0, -0.2]}
        if r["success"]:
            ok = i not in present_fail
            r["present"] = {"success": ok, "failure": None if ok else "off_front",
                            "realized_mm": None if (not ok or i in drop_real)
                            else [0.1 * i, 0.0, -0.8]}
        rows.append(r)
    return rows


def test_the_unload_rows_the_replay_takes():
    rows = _unload_rows(present_fail={4})
    run = {"what": "unload v2 seed 0 on unload_dev_v2", "rows": rows}
    offs = vp.unload_handoffs(run, rehearsal=False)
    assert len(offs) == 180 and offs[0]["unload_i"] == 0 and offs[3]["unload_i"] == 4
    assert offs[3]["present_ok"] is False and offs[3]["present_failure"] == "off_front"
    assert offs[3]["realized_mm"] is None                  # (keeps its place in the order)
    assert offs[0]["realized_mm"] == [0.0, 0.0, -0.8]      # the presentation's end, not in_hand
    with pytest.raises(ValueError, match="unload_dev_v1"):
        vp.unload_handoffs({**run, "what": "on unload_dev_v1"}, rehearsal=False)
    with pytest.raises(ValueError, match="episodes 0-199"):
        vp.unload_handoffs({**run, "rows": rows[:50]}, rehearsal=False)
    gap = copy.deepcopy(rows)
    gap[0]["grip_belief_mm"] = None
    with pytest.raises(ValueError, match="grip_belief_mm"):
        vp.unload_handoffs({**run, "rows": gap}, rehearsal=False)
    bare = copy.deepcopy(rows)
    bare[1].pop("present")
    with pytest.raises(ValueError, match="presentation"):
        vp.unload_handoffs({**run, "rows": bare}, rehearsal=False)
    with pytest.raises(ValueError, match="realized"):
        vp.unload_handoffs({**run, "rows": _unload_rows(drop_real={5})}, rehearsal=False)
    assert len(vp.unload_handoffs({"summary": {"set": "REHEARSAL_unload_dev_v2"},
                                   "rows": rows[:5]}, rehearsal=True)) == 4
    with pytest.raises(ValueError):
        vp.unload_handoffs({"summary": {"set": "REHEARSAL_unload_dev_v2"}, "rows": rows},
                           rehearsal=False)


def test_the_replay_fails_both_arms_where_the_presentation_failed(pool, tmp_path, monkeypatch):
    """probes/place_v2_replay.py run on a rehearsal set with the place stubbed out (no physics):
    episode i takes assign(n, 312, s)[i]; where that row's presentation failed, the episode is a
    failure at the presentation and no place runs, for the policy and the script alike; the
    output carries the TCP frame and `presented`, and the unload-lock reader accepts it."""
    sys.path.insert(0, str(ROOT / "probes"))
    import place_gap_replay as pgr
    import place_v2_replay as rp
    eps = [_ep(pool[k % len(pool)], k) for k in range(312)]
    set_path = tmp_path / "set.json"
    set_path.write_text(json.dumps(_set("place_dev_v2", eps, rehearsal=True)))
    unload = tmp_path / "unload.json"
    unload.write_text(json.dumps({"summary": {"set": "REHEARSAL_unload_dev_v2"},
                                  "rows": _unload_rows(present_fail={4, 11})}))
    placed = []

    def fake_episode(env, act, actor, ep):
        placed.append(ep["handoff"])
        return {"success": True, "failure": None, "seated": True, "camera": True,
                "released": True, "hand_up": True, "time_s": 5.0, "steps": 100,
                "peak_force": 10.0, "knocked": False, "seat": {}, "belief_mm": [0, 0, 0],
                "handed_mm": [0, 0, 0], "realized_mm": [0, 0, 0]}

    class Env:
        def close(self):
            pass

    monkeypatch.setattr(vp, "make_env", lambda *a, **k: (Env(), None, None, {"stub": True}))
    monkeypatch.setattr(vp, "run_episode", fake_episode)
    outs = {}
    for actor in ("policy", "script"):
        out = tmp_path / f"{actor}.json"
        assert rp.main(["run", "--actor", actor, "--seed", "1", "--set", str(set_path),
                        "--place-run", "runs/stand_in_seed1@final", "--unload", str(unload),
                        "--out", str(out)]) == 0
        outs[actor] = json.loads(out.read_text())
    offs = vp.unload_handoffs(json.loads(unload.read_text()), rehearsal=True)
    which = pgr.assign(len(offs), 312, 1)
    want = {i for i in range(312) if offs[which[i]]["unload_i"] in (4, 11)}
    assert want
    for res in outs.values():
        assert res["u_frame"] == "tcp" and res["presented"] is True and res["n_present_failed"] == 2
        rows = res["rows"]
        assert {r["i"] for r in rows if r["stage"] == "present"} == want
        assert all(r["failure"] == "present:off_front" and not r["success"]
                   for r in rows if r["i"] in want)
        assert [r["unload_i"] for r in rows] == [offs[which[i]]["unload_i"] for i in range(312)]
        assert res["summary"]["n"] == 312 and res["summary"]["present_failed"] == len(want)
        assert res["summary"]["placed"] == 312 - len(want)
    assert len(placed) == 2 * (312 - len(want))
    # the set's rib kept in every replayed hand-off
    ribs = [eps[i]["handoff"]["belief_rib"] for i in range(312) if i not in want]
    assert [h["belief_rib"] for h in placed] == ribs * 2
    # what the unload-lock reader checks of a replay (the rehearsal's name aside)
    dev_ok = [r for r in _unload_rows(present_fail={4, 11}) if r["success"]]
    for k in ("policy", "script"):
        assert vg.replay_presentation_problems(1, dev_ok, outs[k], k) == []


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


def _run_v42(name, rows, s):
    """The locked v4.2 place seed s's rows, its actor recorded as make_env records it (the
    lock's sha256 prefixes: v44_gates.comparator_problems reads them; tools6)."""
    m, n = vg.v42_place_lock(s)["sha256"]
    actor = {"spec": f"run:runs/cell_place_r2_seed{s}@final", "kind": "v42", "which": "final",
             "training_seed": s, "v42_clamp": "x", "model_sha256": m, "vecnormalize_sha256": n}
    return json.loads(json.dumps(vp.output(rows, _data(name, len(rows)), actor)))


def test_the_dev_rows_feed_the_place_lock_reader():
    per = {}
    for s in vg.SEEDS:
        per[str(s)] = {"dev": _run("place_dev_v2", _rows(312, fail=(1, 2), t=5.1)),
                       "dev_script": _run("place_dev_v2", _rows(312)),
                       "dev_v42": _run_v42("place_dev_v2", _rows(312, fail=(4,)), s),
                       "off": _run("place_offcentre_dev_v1", _rows(312, fail=(300,), part=True)),
                       "off_script": _run("place_offcentre_dev_v1", _rows(312, part=True))}
    res = vg.read_place_lock(per)
    assert res["verdict"] == "LOCK" and res["problems"] == []
    # the script's rows given as the comparator's (tools6: its recorded actor is read)
    wrong = {**per, "1": {**per["1"], "dev_v42": _run("place_dev_v2", _rows(312, fail=(4,)))}}
    assert vg.read_place_lock(wrong)["verdict"] == "INCOMPLETE"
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
                    "final_v42": _run_v42("place_final_v2", _rows(624), s),
                    "off": _run("place_offcentre_final_v1", _rows(624, part=True)),
                    "off_script": _run("place_offcentre_final_v1", _rows(624, part=True)),
                    "off_v42": _run_v42("place_offcentre_final_v1", _rows(624, fail=(9,),
                                                                         part=True), s)}
           for s in vg.SEEDS}
    res = vg.read_place_oneshot(per)
    assert res["verdict"] == "READ"
    assert all(v["PV1"]["holds"] and v["PV2"]["holds"] for v in res["seeds"].values())
    assert res["seeds"]["0"]["v42_on_offcentre_reported"] == 1


def test_the_replay_and_check_feed_the_unload_lock_reader():
    def replay(fail, model="C2", digest="u" * 16):
        return _run("place_dev_v2", _rows(312, fail=fail), model=model, unload_digest=digest,
                    u_frame="tcp", presented=True)

    shown = {"success": True, "failure": None}

    def seed(s, fail=()):
        return {"dev": {"summary": {"set": "unload_dev_v2"},
                        "rows": [{"i": i, "success": True, "time_s": 9.0, "failure": None,
                                  "present": shown} for i in range(200)]},
                "dev_script": {"summary": {"set": "unload_dev_v2"},
                               "actor": {"unload": vg.script_arm_record()},
                               "rows": [{"i": i, "success": True, "time_s": 9.5,
                                         "failure": None, "present": shown}
                                        for i in range(200)]},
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


def test_the_evaluator_refuses(tmp_path, pool, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_place_v44 as ev

    # the text "at HEAD" is a stand-in: HEAD carries the approved text since 739420d
    monkeypatch.setattr(vp, "prereg_at_head", lambda root=vp.ROOT: CANDIDATE)

    def args(**kw):
        d = {"actor": "script", "v42_clamp": None, "one_shot": False, "n": 0,
             "go": tmp_path / "GO", "out": str(tmp_path / "out.json"),
             "ledger": str(tmp_path / "ledger.jsonl"), "markers": str(tmp_path / "m")}
        return argparse.Namespace(**{**d, **kw})

    reh = _set("place_final_v2", [_ep(pool[0])], rehearsal=True)
    assert ev.problems(reh, args()) == []                       # a rehearsal: any banner
    assert ev.problems(reh, args(one_shot=True))                # --one-shot is the real set's
    assert ev.problems(reh, args(actor=V42)) == []              # x, section 3's (the default)
    assert ev.problems(reh, args(actor=V42, v42_clamp="x")) == []
    assert ev.problems(reh, args(actor=V42, v42_clamp="none"))  # fixed at x
    (tmp_path / "out.json").write_text("{}")
    assert any("exists" in p for p in ev.problems(reh, args()))
    real = _set("place_final_v2", [_ep(pool[0])] * 624)
    bad = ev.problems(real, args(out=str(tmp_path / "o2.json")))
    assert any("one-shot" in p for p in bad)
    assert any("preregistration" in p or "banner" in p or "Approved" in p for p in bad)
    # approved: still a one-shot set without --one-shot, and no GO line in the stand-in GO file
    monkeypatch.setattr(vp, "prereg_at_head", lambda root=vp.ROOT: APPROVED)
    bad = ev.problems(real, args(out=str(tmp_path / "o2.json")))
    assert any("one-shot" in p for p in bad) and any("GO file" in p for p in bad)
    assert not any("preregistration" in p or "banner" in p for p in bad)
    f = tmp_path / "real.json"
    f.write_text(json.dumps(real))
    # never the machine's GO file, ledger or run-once markers (main's defaults)
    assert ev.main([str(f), "--actor", "script", "--out", str(tmp_path / "o3.json"),
                    "--go", str(tmp_path / "GO"), "--ledger", str(tmp_path / "ledger.jsonl"),
                    "--markers", str(tmp_path / "m")]) == 2
    assert not (tmp_path / "o3.json").exists() and not (tmp_path / "m").exists()


def test_a_one_shot_follows_the_ledger_the_lock_and_runs_once(tmp_path, pool):
    """Section 5's order and section 0's final checkpoint: place v2 on a one-shot set only after
    both locks and unload_final_v2's reading, with the bytes its lock recorded; the stretch set
    after the same actor's place_final_v2 and before the chain; each set and actor once."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_place_v44 as ev

    from polypanda.evaluation import v44_ledger as vl

    runs = tmp_path / "runs"
    cps = {}
    for skill in ("place_v2", "unload_v2"):
        for s in vl.SEEDS:
            d = runs / vl.seed_run(skill, 1, s)
            d.mkdir(parents=True)
            for f in vl.CHECKPOINT_FILES:
                (d / f).write_bytes(f"{d.name}/{f}".encode())
        cps[skill] = vl.lock_checkpoints(runs, skill, 1)
    base = [{"kind": "bias", "verdict": "PASS"}, {"kind": "drawn", "verdict": None, "ref": "x"},
            {"kind": "pilot", "skill": "place_v2", "round": 1, "verdict": "GO"},
            {"kind": "lock", "skill": "place_v2", "round": 1, "verdict": "LOCK",
             "checkpoints": cps["place_v2"]},
            {"kind": "pilot", "skill": "unload_v2", "round": 1, "verdict": "GO"},
            {"kind": "lock", "skill": "unload_v2", "round": 1, "verdict": "LOCK",
             "checkpoints": cps["unload_v2"]}]
    led = tmp_path / "ledger.jsonl"

    def write(events):
        led.write_text("".join(json.dumps(e) + "\n" for e in events))

    actor = f"run:{runs}/cell_place_v2_r1_seed1@final"
    a = argparse.Namespace(actor=actor, ledger=str(led), markers=str(tmp_path / "m"))
    final = {"set": "place_final_v2"}
    stretch = {"set": "place_stretch_v2"}
    write(base)
    assert any("unload" in b for b in ev.oneshot_problems(final, a))   # U1 reads first
    write(base + [{"kind": "unload_oneshot", "verdict": "READ"}])
    assert ev.oneshot_problems(final, a) == []
    assert any("place_final_v2 first" in b for b in ev.oneshot_problems(stretch, a))
    ev.take_marker(a.markers, "place_final_v2", actor, "x")
    assert any("already run once" in b for b in ev.oneshot_problems(final, a))
    assert ev.oneshot_problems(stretch, a) == []
    write(base + [{"kind": "unload_oneshot", "verdict": "READ"},
                  {"kind": "place_oneshot", "verdict": "READ"}])
    assert ev.oneshot_problems(stretch, a) == []                     # after the place's reading
    write(base + [{"kind": "unload_oneshot", "verdict": "READ"}])
    (runs / "cell_place_v2_r1_seed1" / "final_model.zip").write_bytes(b"retrained")
    assert any("the locked checkpoint" in b for b in ev.oneshot_problems(stretch, a))
    best = argparse.Namespace(**{**vars(a), "actor": actor.replace("@final", "@best")})
    assert any("@final" in b for b in ev.oneshot_problems(final, best))
    write(base[:-1])
    assert ev.oneshot_problems(final, argparse.Namespace(**{**vars(a), "actor": "script"}))
