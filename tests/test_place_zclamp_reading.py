"""The take-two proposal's readings (docs/future_place_tolerance.md section 5; readings for an
UNAPPROVED proposal): the parts with no simulation of probes/place_zclamp_reading.py and
probes/regrip_trigger_e1.py."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def zc():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("place_zclamp_reading")
    finally:
        sys.path.remove(str(ROOT / "probes"))


@pytest.fixture(scope="module")
def e1():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("regrip_trigger_e1")
    finally:
        sys.path.remove(str(ROOT / "probes"))


def _handoff():
    from polypanda.simulation.panda import TCP_OFFSET
    return {"rel_pos": [-0.0008, 0.00002, TCP_OFFSET - 0.0013],
            "weld": [0.0, 0.0, 0.0, -0.0006, 0.00002, TCP_OFFSET - 0.0012, 1.0, 0.0, 0.0, 0.0, 5.0],
            "belief_offset": [0.0001, 0.0, -0.0011], "belief_rib": 0.0, "i": 7}


def test_z_range_is_the_pools(zc):
    lo, hi = zc.z_range()
    assert lo == pytest.approx(-0.002199, abs=2e-6) and hi == pytest.approx(-0.000283, abs=2e-6)


def test_variants_and_the_bias_correction(zc):
    from polypanda.simulation.panda import TCP_OFFSET
    h, zr = _handoff(), zc.z_range()
    n = zc.handoff_for(h, -4.0, "N", zr)
    c = zc.handoff_for(h, -4.0, "Zc", zr)
    o = zc.handoff_for(h, -4.0, "Zo", zr)
    truth = np.asarray(n["rel_pos"]) - [0.0, 0.0, TCP_OFFSET]
    # the module put 0.8 mm short along x and 4 mm low along z; the weld moved with it
    assert truth[0] == pytest.approx(0.0001 - 0.0008, abs=1e-9)
    assert truth[2] == pytest.approx(-0.0011 - 0.004, abs=1e-9)
    assert n["rel_pos"] == c["rel_pos"] == o["rel_pos"] and n["weld"] == c["weld"]
    # told x where it settles (the set's belief), z the truth; Zc clips z to the pool's min
    assert n["belief_offset"][0] == pytest.approx(0.0001, abs=1e-9)
    assert n["belief_offset"][2] == pytest.approx(-0.0051, abs=1e-9)
    assert c["belief_offset"][2] == pytest.approx(zr[0])
    assert c["belief_offset"][0] == n["belief_offset"][0]
    assert o == n                       # Zo clamps the observation in the env, not the hand-off
    # inside the range the z clamp is the identity; the script gets the full belief, unclamped
    assert zc.handoff_for(h, 0.0, "Zc", zr) == zc.handoff_for(h, 0.0, "N", zr)
    s = zc.handoff_for({**h, "belief_offset": [0.002, 0.0, -0.0011]}, -4.0, "Zc", zr,
                       actor="script")
    assert s["belief_offset"][0] == pytest.approx(0.002) and s["belief_offset"][2] < zr[0]
    # bias 0: the replay as section 4 ran it
    u = zc.handoff_for(h, -2.0, "N", zr, bias_mm=0.0)
    assert (np.asarray(u["rel_pos"]) - [0, 0, TCP_OFFSET])[0] == pytest.approx(0.0001, abs=1e-9)
    assert zc.cell_key("Zc", -2.0, 0.8) == "Zc_z-2.0"
    assert zc.cell_key("N", -2.0, 0.0) == "N_z-2.0_bias0"
    with pytest.raises(ValueError):
        zc.handoff_for(h, -2.0, "Q", zr)


def test_obs_clamp_only_while_on_and_restores_the_belief(zc):
    from polypanda.control.sensing import InHand

    class Env:
        def __init__(self):
            self.belief_hand = InHand(np.array([0.0, 0.0, -0.005]), 0.0)

        def observation(self):
            return np.array(self.belief_hand.offset)

    env = Env()
    oc = zc.ObsClamp(env, (-0.0022, -0.0003))
    assert env.observation()[2] == pytest.approx(-0.005)
    oc.on = True
    assert env.observation()[2] == pytest.approx(-0.0022)
    assert env.belief_hand.offset[2] == pytest.approx(-0.005)     # the interlock's belief kept


def test_e1_trigger(e1):
    assert e1.trigger([2.1, 0, -1.0], 2.0, -2.2) and e1.trigger([-2.1, 0, -1.0], 2.0, -2.2)
    assert e1.trigger([0.0, 0, -2.3], 2.0, -2.2) and not e1.trigger([1.9, 0, -2.1], 2.0, -2.2)
    assert not e1.trigger([5.0, 0, -5.0], None, None)
    assert e1.rule_name(2.0, -2.2) == "|x_b|>2 or z_b<-2.2" and e1.rule_name(None, None) == "never"
