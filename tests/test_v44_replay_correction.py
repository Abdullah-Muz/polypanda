"""v4.4 plumbing (docs/v4_4_code_notes.md; not pre-registered): the place-gap replay's pad-axis
correction and per-axis clamp (probes/place_gap_replay.py). Defaults are v4.2's exactly; no
simulation."""

from __future__ import annotations

import importlib
import json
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


OFFSETS = ([-4.0, 0.3, 4.7], [4.0, 0.0, 9.0], [0.02, 0.0, 3.0], [0.0, 0.0, 0.0], [-2.0, 0.0, -4.0])


def test_the_defaults_are_v42s(gap):
    assert gap.PAD_CORRECTION_MM == 0.0
    assert gap.clamp_ranges() == {0: gap.CLAMP_X}
    assert gap.clamp_ranges("x", gap.CLAMP_POOL) == {0: gap.CLAMP_X}
    h = _handoff()
    for u in OFFSETS:
        for m in gap.ALL_MODELS:
            want = gap.moved_handoff(h, u, m)
            assert gap.moved_handoff(h, u, m, 0.0) == want
            assert gap.moved_handoff(h, u, m, 0.0, None) == want
            assert gap.moved_handoff(h, u, m, pad_correction_mm=-0.0) == want
        assert gap.clamped(h) == gap.clamped(h, None) == gap.clamped(h, {0: gap.CLAMP_X})


@pytest.mark.parametrize("model", ["E", "I", "C"])
def test_the_correction_moves_the_module_and_weld_along_x_only(gap, model):
    h = _handoff()
    before = json.loads(json.dumps(h))
    for u in OFFSETS:
        base = gap.moved_handoff(h, u, model)
        corr = gap.moved_handoff(h, u, model, -0.8)
        d = np.asarray(corr["rel_pos"]) - np.asarray(base["rel_pos"])
        np.testing.assert_allclose(d, [-0.0008, 0.0, 0.0], atol=1e-12)
        dw = np.asarray(corr["weld"][3:6]) - np.asarray(base["weld"][3:6])
        np.testing.assert_allclose(dw, d, atol=1e-12)
        assert corr["weld"][:3] == base["weld"][:3] and corr["weld"][6:] == base["weld"][6:]
        # the belief is where the module is meant to be, not where it is put
        np.testing.assert_allclose(corr["belief_offset"], base["belief_offset"], atol=1e-12)
    assert h == before


def test_model_i_with_the_correction_is_told_the_intended_place(gap):
    from polypanda.simulation.panda import TCP_OFFSET
    h = _handoff()
    u = [-3.0, 0.0, 2.0]
    m = gap.moved_handoff(h, u, "I", 0.8)
    put = np.asarray(m["rel_pos"]) - [0.0, 0.0, TCP_OFFSET]
    b0 = np.asarray(h["belief_offset"])
    np.testing.assert_allclose(put[[0, 2]] * 1000, b0[[0, 2]] * 1000 + [-3.0 + 0.8, 2.0],
                               atol=1e-9)
    np.testing.assert_allclose(np.asarray(m["belief_offset"]) * 1000,
                               [b0[0] * 1000 - 3.0, 0.0, b0[2] * 1000 + 2.0], atol=1e-9)


def test_clamp_ranges_per_axis_from_a_pool(gap, tmp_path):
    pool = tmp_path / "pool.json"
    xs, zs = [-0.001, 0.0005, 0.002], [-0.003, -0.0004, 0.001]
    pool.write_text(json.dumps({"handoffs": [{"belief_offset": [x, 0.0, z]}
                                             for x, z in zip(xs, zs, strict=True)]}))
    assert gap.clamp_ranges("none", str(pool)) == {}
    assert gap.clamp_ranges("x", str(pool)) == {0: (min(xs), max(xs))}
    assert gap.clamp_ranges("z", str(pool)) == {2: (min(zs), max(zs))}
    assert gap.clamp_ranges("xz", str(pool)) == {0: (min(xs), max(xs)), 2: (min(zs), max(zs))}
    for bad in ("", "y", "xx", "xyz"):
        with pytest.raises(ValueError):
            gap.clamp_ranges(bad, str(pool))


def test_model_c_with_other_ranges(gap):
    h = _handoff()
    u = [-4.0, 0.3, 4.7]
    mi = gap.moved_handoff(h, u, "I")
    # no axis clipped: C is I
    assert gap.moved_handoff(h, u, "C", 0.0, {}) == mi
    # z clipped as well: x to its range, z to its own, the module and weld as under I
    rng = {0: (-0.0002, 0.0002), 2: (-0.002, -0.0003)}
    mc = gap.moved_handoff(h, u, "C", 0.0, rng)
    assert mc["rel_pos"] == mi["rel_pos"] and mc["weld"] == mi["weld"]
    assert mc["belief_offset"] == [-0.0002, 0.0, -0.0003]
    # z only: x passed unclamped (beyond v4.2's range)
    mz = gap.moved_handoff(h, u, "C", 0.0, {2: (-0.002, -0.0003)})
    assert mz["belief_offset"][0] == mi["belief_offset"][0] < gap.CLAMP_X[0]
    assert mz["belief_offset"][2] == -0.0003


def test_the_run_cli_defaults(gap, monkeypatch):
    seen = {}
    monkeypatch.setattr(gap, "run", lambda a: seen.update(vars(a)))
    monkeypatch.setattr(sys, "argv", ["x", "run", "--actor", "policy", "--seed", "0", "--model",
                                      "C", "--unload", "u.json", "--out", "/nonexistent/o.json"])
    gap.main()
    assert seen["pad_correction_mm"] == 0.0 and seen["clamp_axes"] == "x"
    assert seen["clamp_pool"] == gap.CLAMP_POOL


def test_run_refuses_a_clamp_option_with_no_effect(gap, monkeypatch, tmp_path):
    assert gap.clamp_unused("policy", "C", "xz", "p.json") is None
    for actor, model in (("script", "C"), ("policy", "I"), ("policy", "E"), ("script", "E")):
        assert gap.clamp_unused(actor, model) is None             # the defaults: never refused
        for axes, pool in (("xz", gap.CLAMP_POOL), ("x", "other.json"), ("none", gap.CLAMP_POOL)):
            assert gap.clamp_unused(actor, model, axes, pool)
    ran = []
    monkeypatch.setattr(gap, "run", lambda a: ran.append(a))
    base = ["x", "run", "--seed", "0", "--unload", "u.json", "--out", str(tmp_path / "o.json")]
    for extra in (["--actor", "script", "--model", "C", "--clamp-axes", "xz"],
                  ["--actor", "policy", "--model", "I", "--clamp-pool", "p.json"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            gap.main()
    assert not ran
    for extra in (["--actor", "policy", "--model", "C", "--clamp-axes", "xz"],
                  ["--actor", "script", "--model", "C"], ["--actor", "policy", "--model", "E"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        gap.main()
    assert len(ran) == 3
