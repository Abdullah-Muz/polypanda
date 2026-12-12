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


def test_grid_and_keys(rbc):
    assert rbc.grid([-2, 0], [1.5]) == [(-2.0, 1.5), (0.0, 1.5)]
    assert len(rbc.grid(rbc.X_MM, rbc.Z_MM)) == len(rbc.X_MM) * len(rbc.Z_MM)
    assert rbc.cell_key([-2.0, 0.0, 4.0]) == "x-2.0_z+4.0"


def test_spread(rbc):
    s = rbc.spread(np.arange(11.0))
    assert s == {"n": 11, "median": 5.0, "p10": 1.0, "p90": 9.0}
    assert rbc.spread([])["median"] is None


def test_summarize_residuals(rbc):
    rows = []
    for k in range(10):
        rows.append({"u_mm": [-2.0, 0.0, 4.0], "realized_mm": [-2.0 + 0.1 * k, 0.01, 4.05]})
        rows.append({"u_mm": [0.0, 0.0, 0.0], "realized_mm": [0.8, 0.0, -0.02]})
    s = rbc.summarize(rows)
    a, b = s["cells"]["x-2.0_z+4.0"], s["cells"]["x+0.0_z+0.0"]
    assert a["n"] == 10 and a["u_mm"] == [-2.0, 4.0]
    assert a["residual_x"]["median"] == pytest.approx(0.45)
    assert a["residual_x"]["p10"] == pytest.approx(0.09) and a["residual_x"]["p90"] == 0.81
    assert a["residual_z"]["median"] == pytest.approx(0.05)
    assert a["realized_x"]["median"] == pytest.approx(-1.55)
    assert b["residual_x"] == {"n": 10, "median": 0.8, "p10": 0.8, "p90": 0.8}
    assert s["all"]["residual_x"]["n"] == 20


def test_seeds_and_output_are_guarded(rbc, tmp_path):
    rbc.check_seed(613579, 20)
    for seed, n in ((20261290, 1), (20261199, 2), (20261299, 1)):
        with pytest.raises(SystemExit):
            rbc.check_seed(seed, n)
    rbc.check_seed(20261180, 20)
    out = tmp_path / "exists.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        rbc.main(["--seed", "613579", "--n", "1", "--out", str(out)])
    with pytest.raises(SystemExit):                       # no default seed
        rbc.main(["--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        rbc.main(["--seed", "20261293", "--n", "1", "--out", str(tmp_path / "y.json")])
    assert not (tmp_path / "x.json").exists() and not (tmp_path / "y.json").exists()
