"""The place-gap replay (probes/place_gap_replay.py, docs/v4_2_cell.md section 10), on synthetic
offsets only; of the real unload evaluations only seed 0's header is read, to check the input
guard (its offsets are not used)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gap():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("place_gap_replay")
    finally:
        sys.path.remove(str(ROOT / "probes"))


def _handoff():
    from polypanda.simulation.panda import TCP_OFFSET
    return {"rel_pos": [-0.0008, 0.00002, TCP_OFFSET - 0.0013],
            "weld": [0.0, 0.0, 0.0, -0.0006, 0.00002, TCP_OFFSET - 0.0012, 1.0, 0.0, 0.0, 0.0, 5.0],
            "belief_offset": [0.0001, 0.0, -0.0011], "belief_rib": 0.0, "i": 7}


def test_unload_offsets_successes_only_and_dev_only(gap):
    rows = [{"i": 0, "success": True, "in_hand_mm": [1.0, 0.1, 4.7]},
            {"i": 1, "success": False, "in_hand_mm": [9.0, 0.0, 9.0]},
            {"i": 2, "success": True, "in_hand_mm": None},
            {"i": 3, "success": True, "in_hand_mm": [-3.5, 0.0, 2.0]}]
    data = {"what": "the learned unload x (deterministic) on unload_dev_v1, paired", "rows": rows}
    np.testing.assert_allclose(gap.unload_offsets(data), [[1.0, 0.1, 4.7], [-3.5, 0.0, 2.0]])
    for what in ("x on unload_final_v1", "x on unload_stretch_v1", "x on place_dev_v1",
                 "x on unload_dev_v1 then unload_final_v1"):
        with pytest.raises(ValueError):
            gap.unload_offsets({"what": what, "rows": rows})
    with pytest.raises(ValueError):
        gap.unload_offsets({"what": data["what"], "rows": rows[1:3]})


# the real development evaluation's header (scripts/evaluate_unload_policy_dev.py, unload round 2
# seed 0): the checkpoint's own "@final" and the script's "unload_dev.json" path are in it
REAL_WHAT = ("cell_unload_r2_seed0@final (deterministic) on unload_dev_v1, paired with the "
             "speed-matched script (/home/fwdev/projects/polypanda_unloadr1/results/v4/v42_sets/"
             "unload_dev.json)")
REAL_DEV = Path("/home/fwdev/scratch/logs/v42_unload_r2/dev_seed0.json")


def test_unload_offsets_takes_the_real_development_header(gap):
    """(2026-12-10: the first launch refused these files, whose checkpoint is "@final".)"""
    rows = [{"i": 0, "success": True, "in_hand_mm": [1.0, 0.1, 4.7]}]
    np.testing.assert_allclose(gap.unload_offsets({"what": REAL_WHAT, "rows": rows}),
                               [[1.0, 0.1, 4.7]])
    for bad in (REAL_WHAT.replace("unload_dev_v1", "unload_final_v1"),
                REAL_WHAT.replace("unload_dev_v1", "unload_stretch_v1"),
                REAL_WHAT.replace("unload_dev_v1", "unload_dev_v1 and unload_final_v1"),
                REAL_WHAT.replace("on unload_dev_v1", "on its training stream")):
        with pytest.raises(ValueError):
            gap.unload_offsets({"what": bad, "rows": rows})
    if REAL_DEV.exists():           # the file itself, read as the replay reads it
        import json
        data = json.loads(REAL_DEV.read_bytes())
        assert data["what"] == REAL_WHAT
        assert len(gap.unload_offsets(data)) == sum(
            bool(r.get("success")) and r.get("in_hand_mm") is not None for r in data["rows"])


def test_assign_is_fixed_and_covers_every_offset(gap):
    a = gap.assign(198, 312, 0)
    assert a == gap.assign(198, 312, 0) and a != gap.assign(198, 312, 1)
    assert sorted(set(a)) == list(range(198)) and a[198:] == a[:312 - 198]


def test_model_c_clamps_only_the_learned_places_belief_along_the_pads(gap):
    """Section 13 (pre-registered at 3735d6f): model C is model I with the belief's x clipped to
    the locked place's training pool's min/max; the module, the weld, the belief's y, z and rib
    as under I; inside the range the identity; the script is handed I's."""
    h = _handoff()
    lo, hi = gap.CLAMP_X
    for u, want_x in (([-4.0, 0.3, 4.7], lo), ([4.0, 0.0, 9.0], hi)):
        mi, mc = gap.moved_handoff(h, u, "I"), gap.moved_handoff(h, u, "C")
        assert mc["rel_pos"] == mi["rel_pos"] and mc["weld"] == mi["weld"]
        assert mc["belief_offset"][0] == want_x
        assert mc["belief_offset"][1:] == mi["belief_offset"][1:]
        assert mc["belief_rib"] == mi["belief_rib"]
    # an offset leaving the belief inside the range: C is I exactly
    small = [0.02, 0.0, 3.0]
    mi, mc = gap.moved_handoff(h, small, "I"), gap.moved_handoff(h, small, "C")
    assert lo < mi["belief_offset"][0] < hi and mc == mi
    # the clamp on the set's own hand-off (check --model C): the identity
    assert lo < h["belief_offset"][0] < hi and gap.clamped(h) == h
    assert gap.handoff_model("policy", "C") == "C" and gap.handoff_model("script", "C") == "I"
    assert gap.handoff_model("script", "E") == "E" and gap.handoff_model("policy", "I") == "I"
    # the range is the pool's min/max, exactly
    pool = ROOT / gap.CLAMP_POOL
    if pool.exists():
        import json
        x = [b["belief_offset"][0] for b in json.loads(pool.read_text())["handoffs"]]
        assert (min(x), max(x)) == gap.CLAMP_X


def test_judge_model_c_alone(gap, tmp_path):
    import json
    for s in (0, 1):
        for actor in ("policy", "script"):
            fails = set(range(4)) if (actor, s) == ("policy", 1) else set()
            (tmp_path / f"{actor}_seed{s}_C.json").write_text(
                json.dumps({"unload_digest": "a", "rows": _rows(fails)}))
    refs = {(a, s): _rows(set()) for a in ("policy", "script") for s in (0, 1)}
    res = gap.judge(tmp_path, refs, (0, 1), ("C",))
    assert set(res["seeds"]) == {"seed0_C", "seed1_C"} and res["models"] == ["C"]
    assert res["fires_under"] == ["C"] and res["seeds"]["seed1_C"]["T1"]
    assert not res["seeds"]["seed0_C"]["fires"]


@pytest.mark.parametrize("model", ["E", "I"])
def test_moved_handoff(gap, model):
    from polypanda.simulation.panda import TCP_OFFSET
    h = _handoff()
    before = {k: list(v) if isinstance(v, list) else v for k, v in h.items()}
    u = [-4.0, 0.3, 4.7]
    m = gap.moved_handoff(h, u, model)
    assert h == before                                     # the set's hand-off is not touched
    truth = np.asarray(m["rel_pos"]) - [0.0, 0.0, TCP_OFFSET]
    belief0 = np.asarray(h["belief_offset"])
    # the module's true place: the (original) belief plus u along x and z; y as it was
    np.testing.assert_allclose(truth[[0, 2]] * 1000, belief0[[0, 2]] * 1000 + [-4.0, 4.7],
                               atol=1e-9)
    assert truth[1] == pytest.approx(h["rel_pos"][1])
    # the weld moved by the same amount as the module
    d = np.asarray(m["rel_pos"]) - np.asarray(h["rel_pos"])
    np.testing.assert_allclose(np.asarray(m["weld"][3:6]) - np.asarray(h["weld"][3:6]), d,
                               atol=1e-12)
    assert m["weld"][:3] == h["weld"][:3] and m["weld"][6:] == h["weld"][6:]
    if model == "E":
        assert m["belief_offset"] == h["belief_offset"]
    else:
        np.testing.assert_allclose(m["belief_offset"], [truth[0], 0.0, truth[2]], atol=1e-12)
    with pytest.raises(ValueError):
        gap.moved_handoff(h, u, "X")


def _rows(fail: set[int], n: int = 312) -> list[dict]:
    return [{"i": i, "success": i not in fail} for i in range(n)]


def test_judge_seed_t1_net_loss(gap):
    ref_p, ref_s = _rows({1, 2}), _rows(set())
    three = gap.judge_seed(ref_p, ref_s, _rows({1, 10, 11, 12, 13}), _rows(set()))
    assert three["lost"] == 4 and three["won"] == 1 and three["net_loss"] == 3
    assert not three["T1"] and not three["fires"]
    four = gap.judge_seed(ref_p, ref_s, _rows({1, 2, 10, 11, 12, 13}), _rows(set()))
    assert four["net_loss"] == 4 and four["T1"] and four["fires"]
    assert four["policy_success"] == 306 and four["reference_success"] == 310


def test_judge_seed_t2_against_the_script(gap):
    # the reference clean; under the offsets the policy alone fails 6: T2 (and T1)
    ref = _rows(set())
    r = gap.judge_seed(ref, ref, _rows(set(range(6))), _rows(set()))
    assert r["vs_script"]["p"] < 0.05 and r["T2"] and r["T1"]
    # T2 alone: the policy already failed those episodes in the reference (no net loss), and
    # the reference was not significantly worse than the script (the script failed them too)
    ref_p, ref_s = _rows(set(range(6))), _rows(set(range(6)))
    r = gap.judge_seed(ref_p, ref_s, _rows(set(range(6))), _rows(set()))
    assert not r["T1"] and r["T2"] and r["fires"]
    # seed 0's case: already significantly worse than the script on the set as it is (7 / 0):
    # T2 cannot fire; only T1 can
    ref_p = _rows(set(range(7)))
    r = gap.judge_seed(ref_p, _rows(set()), _rows(set(range(9))), _rows(set()))
    assert r["T2_already_significant"] and not r["T2"] and not r["T1"] and not r["fires"]
    r = gap.judge_seed(ref_p, _rows(set()), _rows(set(range(11))), _rows(set()))
    assert r["T1"] and not r["T2"] and r["fires"]


def test_judge_needs_the_same_offsets(gap, tmp_path):
    import json
    for s in gap.SEEDS:
        for m in gap.MODELS:
            for actor, dig in (("policy", "a"), ("script", "a" if s else "b")):
                (tmp_path / f"{actor}_seed{s}_{m}.json").write_text(
                    json.dumps({"unload_digest": dig, "rows": _rows(set())}))
    refs = {(a, s): _rows(set()) for a in ("policy", "script") for s in gap.SEEDS}
    with pytest.raises(ValueError):
        gap.judge(tmp_path, refs)
    for m in gap.MODELS:
        (tmp_path / f"script_seed0_{m}.json").write_text(
            json.dumps({"unload_digest": "a", "rows": _rows(set())}))
    (tmp_path / "policy_seed2_I.json").write_text(
        json.dumps({"unload_digest": "a", "rows": _rows(set(range(4)))}))
    res = gap.judge(tmp_path, refs)
    assert res["fires"] and res["fires_under"] == ["I"]
    assert [k for k, v in res["seeds"].items() if v["fires"]] == ["seed2_I"]
    # seeds judged before seed 2's runs exist (2026-12-10): only those, the rule per seed the same
    for f in tmp_path.glob("*_seed2_*.json"):
        f.unlink()
    with pytest.raises(FileNotFoundError):
        gap.judge(tmp_path, refs)
    res = gap.judge(tmp_path, refs, (0, 1))
    assert res["judged_seeds"] == [0, 1] and set(res["seeds"]) == {
        f"seed{s}_{m}" for s in (0, 1) for m in gap.MODELS}
    assert not res["fires"] and res["fires_under"] == []


@pytest.mark.skipif(not (ROOT / "runs" / "cell_place_r2_seed0" / "env_config.yaml").exists(),
                    reason="the locked place's run is not here")
def test_the_env_holds_the_moved_module(gap):
    """In the place env (seed 0's run env, a training-pool hand-off, synthetic offsets): after
    the reset's settle the module's true place against the belief is `u` (model E) or the
    belief is the module's place (model I)."""
    from polypanda.control import cell_actors as ca
    from polypanda.control.sensing import in_hand_truth
    from polypanda.environments.cell_place import CellPlaceEnv
    env = CellPlaceEnv(ca.PolicyPlace(gap.RUN.format(seed=0)).env_config())
    try:
        h = dict(env.pool[0])
        xy, floor = env._nominal_target("pass_tray", 4)
        ep = {"target": {"where": "pass_tray", "pocket": 4, "xy": [float(x) for x in xy],
                         "floor": floor},
              "neighbours": [], "tray": {"offset": [0.0, 0.0], "turn": 0.0}}
        for u in ([-4.0, 0.0, 0.0], [0.0, 0.0, 4.7], [2.0, 0.0, -1.5]):
            for model in gap.MODELS:
                env.reset(seed=0, options={"episode": {**ep, "handoff":
                                                       gap.moved_handoff(h, u, model)}})
                truth = np.asarray(in_hand_truth(env.ctl, env.part).offset) * 1000
                belief = np.asarray(env.belief_hand.offset) * 1000
                if model == "E":
                    np.testing.assert_allclose(belief, np.asarray(h["belief_offset"]) * 1000)
                    np.testing.assert_allclose((truth - belief)[[0, 2]], [u[0], u[2]], atol=0.5)
                else:
                    np.testing.assert_allclose((truth - belief)[[0, 2]], [0.0, 0.0], atol=0.5)
                    assert belief[1] == 0.0
    finally:
        env.close()
