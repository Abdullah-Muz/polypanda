"""v4.4 plumbing (docs/v4_4_code_notes.md; not pre-registered): the learned place's belief clamp
per axis (control/cell_actors.PlaceClamp). The default is v4.2's x-only clamp exactly (its own
tests: tests/test_place_clamp.py, unchanged); no simulation."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control import cell_actors as ca
from polypanda.control.sensing import InHand

XS = [-0.0011, 0.0002, 0.0013]
ZS = [-0.0030, -0.0012, -0.0004]


class _Env:
    def __init__(self, got: dict) -> None:
        self.got = got

    def begin_live(self, **kw):
        self.got.update(kw)
        return np.zeros(1)


@pytest.fixture
def pool(tmp_path) -> str:
    p = tmp_path / "pool_v44_axes.json"
    p.write_text(json.dumps({"handoffs": [{"belief_offset": [x, 0.0, z]}
                                          for x, z in zip(XS, ZS, strict=True)]}))
    return str(p)


def _handed(belief, clamp=None, config=None):
    got: dict = {}
    ctl = SimpleNamespace(belief_in_hand=lambda part: belief, q_cmd=np.zeros(7), grip=0.0)
    actor = ca.PolicyPlace("run:standin", act=lambda obs: obs, config=config or object(),
                           env_factory=lambda cfg, c: _Env(got), clamp=clamp)
    actor.begin(_Env(got), ctl, seed=0, part="p", target={"where": "pass_tray"})
    return got["belief"]


def _v42(belief, lo, hi):
    """v4.2's clamp_belief (d8505b0), verbatim but for the range argument."""
    if belief is None:
        return None
    x = float(belief.offset[0])
    if lo <= x <= hi:
        return belief
    offset = np.array(belief.offset, dtype=float)
    offset[0] = lo if x < lo else hi
    return InHand(offset, belief.rib)


def test_the_default_is_v42s_x_clamp():
    assert ca.PlaceClamp() == ca.PlaceClamp(x=True, z=False, pool=None)
    assert ca.PlaceClamp.parse("x") == ca.PlaceClamp()
    actor = ca.PolicyPlace("run:standin", act=lambda o: o, config=object())
    assert actor.clamp == ca.PlaceClamp()
    assert ca.place_clamp_range() == ca.place_clamp_range(ca.PLACE_CLAMP_POOL, 0)
    lo, hi = ca.place_clamp_range()
    for x in (lo, hi, 0.0, -0.004, 0.004, lo - 1e-9, hi + 1e-9, float("nan")):
        for z in (-0.006, 0.0, 0.009):
            b = InHand(np.array([x, 0.0003, z]), np.pi / 2)
            got, want = _handed(b), _v42(b, lo, hi)
            if want is b:
                assert got is b
            else:
                assert got is not b and got.rib == want.rib
                np.testing.assert_array_equal(got.offset, want.offset)
    assert _handed(None) is None


def test_z_range_from_the_pool(pool):
    assert ca.place_clamp_range(pool) == (min(XS), max(XS))
    assert ca.place_clamp_range(pool, 2) == (min(ZS), max(ZS))
    with pytest.raises(ValueError):
        ca.place_clamp_range(pool, 1)


def test_per_axis(pool):
    b = InHand(np.array([0.004, 0.0003, -0.006]), np.pi)
    x_only = _handed(b, ca.PlaceClamp(pool=pool))
    np.testing.assert_array_equal(x_only.offset, [max(XS), 0.0003, -0.006])
    z_only = _handed(b, ca.PlaceClamp(x=False, z=True, pool=pool))
    np.testing.assert_array_equal(z_only.offset, [0.004, 0.0003, min(ZS)])
    both = _handed(b, ca.PlaceClamp.parse("xz", pool))
    np.testing.assert_array_equal(both.offset, [max(XS), 0.0003, min(ZS)])
    assert both.rib == b.rib
    np.testing.assert_array_equal(b.offset, [0.004, 0.0003, -0.006])   # the cell's untouched
    # off on both axes: the belief itself, the pool never read
    assert _handed(b, ca.PlaceClamp.parse("none", "/nonexistent.json")) is b
    # inside both ranges: the belief itself
    inside = InHand(np.array([0.0, 0.0, -0.001]), 0.0)
    assert _handed(inside, ca.PlaceClamp.parse("xz", pool)) is inside


def test_the_pool_defaults_to_the_training_pool(pool):
    cfg = SimpleNamespace(variation=SimpleNamespace(handoff_pool=pool))
    b = InHand(np.array([0.0, 0.0, 0.002]), 0.0)
    got = _handed(b, ca.PlaceClamp.parse("z"), config=cfg)
    np.testing.assert_array_equal(got.offset, [0.0, 0.0, max(ZS)])


def test_parse_refuses_other_axes():
    for bad in ("", "y", "xy", "zz", "xzx", "all"):
        with pytest.raises(ValueError):
            ca.PlaceClamp.parse(bad)
    assert ca.PlaceClamp.parse("zx") == ca.PlaceClamp(x=True, z=True)
    assert ca.PlaceClamp.parse("none") == ca.PlaceClamp(x=False, z=False)


def test_make_slot_still_builds_v42s_actor():
    actor = ca.make_slot("place", "run:runs/whatever@final")
    assert isinstance(actor, ca.PolicyPlace) and actor.clamp == ca.PlaceClamp()
    assert isinstance(ca.standin("place"), ca.PolicyPlace)
