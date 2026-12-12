"""v4.4 plumbing (docs/v4_4_code_notes.md; not pre-registered): the replay bias check
(probes/replay_bias_check.py), its parts without simulation."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rbc():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("replay_bias_check")
    finally:
        sys.path.remove(str(ROOT / "probes"))


def test_the_defaults_are_the_drafts_bias_check(rbc):
    assert set(rbc.CELLS) == {(-5.0, 0.0), (0.0, 0.0), (5.0, 0.0), (0.0, -4.0), (-5.0, -4.0),
                              (5.0, -4.0)} and len(rbc.CELLS) == 6
    assert (rbc.MEDIAN_TOL_MM, rbc.SPREAD_TOL_MM, rbc.N) == (0.3, 0.75, 20)
    assert rbc.ENVS == ("place", "script")
    assert rbc.parse_cell("-5,-4") == (-5.0, -4.0)
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        rbc.parse_cell("5")
    assert rbc.cell_key([-2.0, 0.0, 4.0]) == "x-2.0_z+4.0"


def test_the_draw_and_the_reset_are_different_streams(rbc):
    s = 613579
    for i in range(3):
        draw = rbc.draw_rng(s, i).random(4)
        reset = np.random.default_rng(s + i).random(4)          # gymnasium's from the integer
        assert not np.allclose(draw, reset)
        np.testing.assert_array_equal(draw, rbc.draw_rng(s, i).random(4))
    assert not np.allclose(rbc.draw_rng(s, 1).random(4), rbc.draw_rng(s + 1, 0).random(4))


def test_spread_and_verdict(rbc):
    s = rbc.spread(np.arange(11.0))
    assert s == {"n": 11, "median": 5.0, "p10": 1.0, "p90": 9.0}
    assert rbc.spread([])["median"] is None and not rbc.verdict(rbc.spread([]))
    ok = {"n": 20, "median": 0.3, "p10": -0.75, "p90": 0.75}
    assert rbc.verdict(ok)
    for k, v in (("median", 0.301), ("median", -0.31), ("p10", -0.76), ("p90", 0.751)):
        assert not rbc.verdict({**ok, k: v})
    assert rbc.verdict({**ok, "median": 0.5}, median_tol=0.5)


def _rows(env, u, realized, n=10):
    return [{"env": env, "u_mm": u, "realized_mm": realized(k)} for k in range(n)]


def test_summarize_residuals_and_verdicts(rbc):
    rows = (_rows("place", [-2.0, 0.0, 4.0], lambda k: [-2.0 + 0.1 * k, 0.01, 4.05])
            + _rows("place", [0.0, 0.0, 0.0], lambda k: [0.8, 0.0, -0.02])
            + _rows("script", [0.0, 0.0, 0.0], lambda k: [0.05, 0.0, 0.0]))
    s = rbc.summarize(rows)
    pl = s["envs"]["place"]["cells"]
    a, b = pl["x-2.0_z+4.0"], pl["x+0.0_z+0.0"]
    assert a["n"] == 10 and a["u_mm"] == [-2.0, 4.0]
    assert a["residual_x"]["median"] == pytest.approx(0.45)
    assert a["residual_x"]["p10"] == pytest.approx(0.09) and a["residual_x"]["p90"] == 0.81
    assert a["residual_z"]["median"] == pytest.approx(0.05)
    assert a["realized_x"]["median"] == pytest.approx(-1.55)
    assert a["verdict"] == {"x": False, "z": True}         # median 0.45 > 0.3; p90 0.81 > 0.75
    assert b["residual_x"] == {"n": 10, "median": 0.8, "p10": 0.8, "p90": 0.8}
    assert b["verdict"] == {"x": False, "z": True}
    assert s["envs"]["place"]["all"]["residual_x"]["n"] == 20
    assert s["envs"]["script"]["cells"]["x+0.0_z+0.0"]["verdict"] == {"x": True, "z": True}
    assert s["pass"] is False and (s["median_tol_mm"], s["spread_tol_mm"]) == (0.3, 0.75)
    good = rbc.summarize(_rows("script", [5.0, 0.0, -4.0], lambda k: [5.1, 0.0, -4.1]))
    assert good["pass"] is True
    assert rbc.summarize([])["pass"] is False


def test_seeds_and_output_are_guarded(rbc, tmp_path):
    rbc.check_seed(613579, 20)
    rbc.check_seed(780000, 200)                            # the bias check's own sub-range
    for seed, n in ((780190, 20), (781000, 1), (782000, 1), (790000, 1), (770000, 1),
                    (20261290, 1), (20261199, 2), (700000, 1), (4001, 1), (200, 1)):
        with pytest.raises(SystemExit):
            rbc.check_seed(seed, n)
    out = tmp_path / "exists.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        rbc.main(["--seed", "613579", "--n", "1", "--out", str(out)])
    with pytest.raises(SystemExit):                       # no default seed
        rbc.main(["--out", str(tmp_path / "x.json")])
    for seed in ("20261293", "781000", "790005"):
        with pytest.raises(SystemExit):
            rbc.main(["--seed", seed, "--n", "1", "--out", str(tmp_path / "y.json")])
    with pytest.raises(SystemExit):
        rbc.main(["--seed", "613579", "--envs", "cell", "--out", str(tmp_path / "z.json")])
    assert not any((tmp_path / f).exists() for f in ("x.json", "y.json", "z.json"))


def test_the_script_env_is_the_scripts_replay_env_on_the_training_pool(rbc):
    from polypanda.environments.cell_place import CellPlaceConfig
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        import place_gap_replay as pgr
        from evaluate_v42_dev_scripts import DEV
        from make_cell_place_sets import config
        # the script's replay env, as place_gap_replay.actor_env("script", ...) builds it
        script = replace_pool(config(DEV["place"]).for_evaluation(), fast_scripts=True)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
        sys.path.remove(str(ROOT / "probes"))
    got = rbc.env_config("script", rbc.ENV_CONFIG)
    train = CellPlaceConfig.from_yaml(ROOT / rbc.ENV_CONFIG).variation.handoff_pool
    assert got.variation.handoff_pool == train == pgr.CLAMP_POOL
    assert got == replace_pool(script, pool=train)
    place = rbc.env_config("place", rbc.ENV_CONFIG)
    assert place == CellPlaceConfig.from_yaml(ROOT / rbc.ENV_CONFIG).for_evaluation()
    assert place.fast_scripts and got.fast_scripts
    with pytest.raises(ValueError):
        rbc.env_config("cell", rbc.ENV_CONFIG)


def replace_pool(cfg, pool=None, **kw):
    from dataclasses import replace
    if pool is not None:
        cfg = replace(cfg, variation=replace(cfg.variation, handoff_pool=pool))
    return replace(cfg, **kw)
