"""v4.4 plumbing (docs/v4_4_code_notes.md; not pre-registered): the place pool builder
(scripts/make_place_v2_pool.py), on tiny synthetic hand-off files only."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mk():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("make_place_v2_pool")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _h(i: int, x: float, tag: str) -> dict:
    return {"i": i, "tester": "TA", "arm_q": [0.0] * 7, "q_cmd": [0.0] * 7,
            "fingers": [0.02, 0.02], "rel_pos": [x, 0.0, 0.1], "rel_quat": [1.0, 0.0, 0.0, 0.0],
            "weld": [0.0] * 11, "belief_offset": [x, 0.0, -0.001], "belief_rib": 0.0, "tag": tag}


def _write(path: Path, n: int, tag: str, x0: float = 0.0) -> Path:
    path.write_text(json.dumps({"seed": 1, "handoffs": [_h(i, x0 + 1e-4 * i, tag)
                                                        for i in range(n)]}))
    return path


@pytest.fixture
def inputs(tmp_path):
    return (_write(tmp_path / "scripted.json", 10, "s"),
            [_write(tmp_path / "off_a.json", 4, "a", 0.003),
             _write(tmp_path / "off_b.json", 5, "b", -0.003)])


def test_the_share_and_the_provenance(mk, inputs):
    scr, off = inputs
    pool = mk.build(scr, off, 0.5, 8, seed=613011)
    hs = pool["handoffs"]
    assert pool["n"] == len(hs) == 8 and pool["n_offcentre"] == 4 and pool["n_scripted"] == 4
    assert [h["i"] for h in hs] == list(range(8))
    assert sum(h["pool_source"] == "offcentre" for h in hs) == 4
    for h in hs:
        assert (h["pool_source"] == "scripted") == (h["pool_input"] == 0)
        assert h["tag"] == {0: "s", 1: "a", 2: "b"}[h["pool_input"]]
    # each source drawn without replacement
    keys = [(h["pool_input"], h["pool_input_i"]) for h in hs]
    assert len(set(keys)) == len(keys)
    # every input's sha256, of its bytes
    assert [i["path"] for i in pool["inputs"]] == [str(p) for p in (scr, *off)]
    assert [i["kind"] for i in pool["inputs"]] == ["scripted", "offcentre", "offcentre"]
    for rec, p in zip(pool["inputs"], (scr, *off), strict=True):
        assert rec["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert [i["n_available"] for i in pool["inputs"]] == [10, 4, 5]
    assert pool["digest"] == hashlib.sha256(
        json.dumps(hs, sort_keys=True).encode()).hexdigest()[:12]


def test_fixed_by_the_seed(mk, inputs):
    scr, off = inputs
    assert mk.build(scr, off, 0.5, 8, 613011) == mk.build(scr, off, 0.5, 8, 613011)
    a = mk.build(scr, off, 0.5, 8, 613011)["handoffs"]
    assert a != mk.build(scr, off, 0.5, 8, 613012)["handoffs"]


def test_the_share_rounds_and_its_ends(mk, inputs):
    scr, off = inputs
    assert mk.build(scr, off, 0.25, 6, 0)["n_offcentre"] == 2          # round(1.5) -> 2
    assert mk.build(scr, off, 0.0, 10, 0)["n_offcentre"] == 0
    assert mk.build(scr, [], 0.0, 3, 0)["n_scripted"] == 3
    all_off = mk.build(scr, off, 1.0, 9, 0)
    assert all_off["n_scripted"] == 0
    assert {h["pool_source"] for h in all_off["handoffs"]} == {"offcentre"}


def test_refusals(mk, inputs, tmp_path):
    scr, off = inputs
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            mk.build(scr, off, bad, 8, 0)
    with pytest.raises(ValueError):
        mk.build(scr, off, 0.5, 0, 0)
    with pytest.raises(ValueError):
        mk.build(scr, [], 0.5, 4, 0)                       # a share with no off-centre input
    with pytest.raises(ValueError):
        mk.build(scr, off, 0.5, 30, 0)                     # 15 off-centre asked, 9 there
    with pytest.raises(ValueError):
        mk.build(scr, off, 0.1, 20, 0)                     # 18 scripted asked, 10 there
    broken = tmp_path / "broken.json"
    h = _h(0, 0.0, "x")
    del h["weld"]
    broken.write_text(json.dumps({"handoffs": [h]}))
    with pytest.raises(ValueError, match="weld"):
        mk.build(scr, [broken], 0.5, 2, 0)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"handoffs": []}))
    with pytest.raises(ValueError):
        mk.build(scr, [empty], 0.5, 2, 0)


def test_the_output_name(mk, inputs, tmp_path):
    scr, off = inputs
    for name in mk.V42_POOL_NAMES:
        for where in (tmp_path, tmp_path / "data" / "handoff"):
            with pytest.raises(ValueError, match="v4.2"):
                mk.check_out(where / name, [scr, *off])
    assert "cell_place_handoffs_train_v2.json" in mk.V42_POOL_NAMES
    with pytest.raises(ValueError):
        mk.check_out(scr, [scr, *off])                     # exists (and is an input)
    mk.check_out(tmp_path / "cell_place_v2_handoffs_train_v1.json", [scr, *off])


def test_main_writes_a_pool_the_place_env_reads(mk, inputs, tmp_path):
    from polypanda.environments.cell_place import load_handoffs
    scr, off = inputs
    out = tmp_path / "new" / "pool.json"
    args = ["--scripted", str(scr), "--offcentre", *map(str, off), "--share", "0.5", "--n", "6",
            "--seed", "613003", "--out", str(out)]
    mk.main(args)
    data = json.loads(out.read_text())
    assert data["share_offcentre"] == 0.5 and data["seed"] == 613003 and "git" in data
    assert len(load_handoffs(out)) == 6
    with pytest.raises(SystemExit):
        mk.main(args)                                      # it exists now
    with pytest.raises(SystemExit):
        mk.main([*args[:-1], str(tmp_path / "cell_place_handoffs_train_v2.json")])
    assert not (tmp_path / "cell_place_handoffs_train_v2.json").exists()


def test_halves_round_up(mk, inputs, tmp_path):
    assert [mk.n_offcentre(0.5, n) for n in (601, 600, 3, 1)] == [301, 300, 2, 1]
    assert round(0.5 * 601) == 300                         # (Python's, which it does not use)
    assert mk.n_offcentre(0.25, 6) == 2 and mk.n_offcentre(0.1, 5) == 1
    scr = _write(tmp_path / "big_s.json", 400, "s")
    off = _write(tmp_path / "big_o.json", 400, "o", 0.003)
    pool = mk.build(scr, [off], 0.5, 601, 613011)
    assert (pool["n_offcentre"], pool["n_scripted"]) == (301, 300)


def test_the_same_input_twice_is_refused(mk, inputs, tmp_path):
    scr, off = inputs
    with pytest.raises(ValueError, match="same input"):
        mk.build(scr, [off[0], off[0]], 0.5, 4, 613011)
    with pytest.raises(ValueError, match="same input"):
        mk.build(scr, [scr], 0.5, 4, 613011)
    copy = tmp_path / "copy_of_a.json"
    copy.write_bytes(off[0].read_bytes())
    with pytest.raises(ValueError, match="same input"):
        mk.build(scr, [off[0], copy], 0.5, 4, 613011)
    alias = tmp_path / "sub" / ".." / "off_a.json"
    (tmp_path / "sub").mkdir()
    with pytest.raises(ValueError, match="same input"):
        mk.build(scr, [off[0], alias], 0.5, 4, 613011)


def test_the_seed_guard(mk, inputs, tmp_path):
    scr, off = inputs
    for seed in (11, 20261294, 780000, 781005, 782100, 700001, 770000, 4003):
        with pytest.raises(ValueError, match="reserved"):
            mk.build(scr, off, 0.5, 4, seed)
    from polypanda.evaluation import v44_seeds
    v44_seeds.check_seeds([790000, 799999], own=mk.POOL_STREAMS)   # its own: the pool streams
    with pytest.raises(SystemExit):
        mk.main(["--scripted", str(scr), "--offcentre", str(off[0]), "--share", "0.5", "--n",
                 "2", "--seed", "20261290", "--out", str(tmp_path / "p.json")])
    assert not (tmp_path / "p.json").exists()
