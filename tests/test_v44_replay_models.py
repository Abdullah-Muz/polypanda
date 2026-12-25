"""v4.4: the reported replay models E, I, C and Cb for place v2 (section 2;
v44_place.model_handoff, probes/place_v2_replay.py --model) on synthetic rows: where each puts
the module, what each tells the place, which clips place v2's x, and that only C2 decides (no
physics)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_place as vp

ROOT = Path(__file__).resolve().parents[1]
C = -0.8                                   # section 2's pad correction


@pytest.fixture(scope="module")
def h():
    pool = json.loads((ROOT / "data/handoff/cell_place_handoffs_train_v2.json").read_text())
    return pool["handoffs"][7]


def _put_mm(m):
    from polypanda.simulation.panda import TCP_OFFSET
    r = np.asarray(m["rel_pos"], float) - [0.0, 0.0, TCP_OFFSET]
    return 1000 * r


OFF = {"unload_i": 4, "present_ok": True, "realized_mm": [2.0, 0.3, 3.0],
       "grip_belief_mm": [0.5, 0.0, 1.0]}


def test_the_models_and_their_clips():
    assert vp.REPLAY_MODELS == ("C2", "E", "I", "C", "Cb")
    assert vp.CLIPS_X == {"C2": True, "E": False, "I": False, "C": True, "Cb": True}
    with pytest.raises(ValueError):
        vp.model_handoff({}, OFF, "Ib")


def test_c2_is_the_tcp_frame_literal(h):
    m, clip = vp.model_handoff(h, OFF, "C2", pad_correction_mm=C)
    assert clip and m == vp.replay_handoff(h, OFF, pad_correction_mm=C)
    p = _put_mm(m)
    assert (p[0], p[2]) == pytest.approx((2.0 + C, 3.0), abs=1e-6)           # the realized place
    assert m["belief_offset"] == pytest.approx([0.0005, 0.0, 0.001])          # the grip's


@pytest.mark.parametrize("model", ["E", "I", "C", "Cb"])
def test_the_reported_models_put_the_module_relative_to_the_sets_belief(h, model):
    b = 1000 * np.asarray(h["belief_offset"], float)
    m, clip = vp.model_handoff(h, OFF, model, pad_correction_mm=C)
    p = _put_mm(m)
    assert (p[0], p[2]) == pytest.approx((b[0] + 2.0 + C, b[2] + 3.0), abs=1e-6)
    assert m["belief_rib"] == h["belief_rib"]                                # the set's rib
    told = 1000 * np.asarray(m["belief_offset"], float)
    want = {"E": b,                                                           # the set's own
            "I": [b[0] + 2.0, 0.0, b[2] + 3.0],                               # the intended place
            "C": [b[0] + 2.0, 0.0, b[2] + 3.0],
            "Cb": [b[0] + 0.5, 0.0, b[2] + 1.0]}[model]                       # set + grip belief
    assert told == pytest.approx(want, abs=1e-6)
    assert clip == (model in ("C", "Cb"))


def test_a_failed_presentation_is_not_replayed_under_any_model(h):
    for model in vp.REPLAY_MODELS:
        with pytest.raises(ValueError, match="presentation failed"):
            vp.model_handoff(h, {**OFF, "present_ok": False, "realized_mm": None}, model)


def test_the_clip_reaches_place_v2_only_where_the_model_says(h):
    """The replay hands place v2 its actor's clamp (C2's x) only under C2, C and Cb; under E
    and I the belief itself (z is the env's observation clamp under every model)."""
    from polypanda.control.cell_actors import PLACE_CLAMP_POOL, PlaceClamp, PolicyPlace
    a = PolicyPlace("run:runs/whatever_seed0@final",
                    clamp=PlaceClamp.parse(vp.C2, PLACE_CLAMP_POOL))
    off = {**OFF, "grip_belief_mm": [3.0, 0.0, 1.0], "realized_mm": [3.0, 0.0, 1.0]}
    for model in vp.REPLAY_MODELS:
        m, clip = vp.model_handoff(h, off, model, pad_correction_mm=C)
        got = vp.handed(m, a if clip else None)
        if clip:
            assert got["belief_offset"][0] < m["belief_offset"][0]           # x clipped
        else:
            assert got["belief_offset"] == m["belief_offset"]
        assert got["belief_offset"][2] == m["belief_offset"][2]               # z never here


def test_only_c2_decides_the_lock():
    """v44_gates.read_unload_lock refuses a replay under a reported model."""
    rows = [{"i": i, "success": True, "stage": None, "failure": None} for i in range(312)]
    dev = {"summary": {"set": "unload_dev_v2"},
           "rows": [{"i": i, "success": True, "failure": None,
                     "present": {"success": True, "failure": None}} for i in range(200)]}
    rep = {"model": "Cb", "u_frame": "tcp", "presented": True, "unload_digest": "d",
           "summary": {"set": "place_dev_v2"}, "rows": rows}
    per = {str(s): {"dev": dev, "dev_script": dev,
                    "check": {"n": 40, "mismatches": [], "seed": s},
                    "replay_policy": rep, "replay_script": rep,
                    "place_dev": {"rows": rows}, "place_dev_script": {"rows": rows}}
           for s in (0, 1, 2)}
    res = vg.read_unload_lock(per, place_locked=True)
    assert res["verdict"] == "INCOMPLETE"
    assert any("not C2" in p for p in res["problems"])


def test_the_replay_cli_offers_the_models():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        import place_v2_replay as pr
    finally:
        sys.path.remove(str(ROOT / "probes"))
    with pytest.raises(SystemExit):
        pr.main(["run", "--actor", "script", "--seed", "0", "--set", "x", "--place-run", "r",
                 "--unload", "u", "--model", "Ib", "--out", "o"])
