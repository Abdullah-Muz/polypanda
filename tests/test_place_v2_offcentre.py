"""v4.4 tooling: the off-centre half of place v2's pool (scripts/make_place_v2_offcentre.py) and
the real pool's guard in scripts/make_place_v2_pool.py, on synthetic hand-offs only (no physics,
no real seed drawn: the rehearsal seeds are throwaway ones)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import v44_seeds
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
THROWAWAY = 553000            # outside every v44_seeds range and every set seed


@pytest.fixture(scope="module")
def mo():
    for d in ("scripts", "probes"):
        sys.path.insert(0, str(ROOT / d))
    try:
        yield importlib.import_module("make_place_v2_offcentre")
    finally:
        for d in ("scripts", "probes"):
            sys.path.remove(str(ROOT / d))


@pytest.fixture(scope="module")
def mk():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("make_place_v2_pool")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _h(i: int, x_mm: float = 0.1, z_mm: float = -1.0) -> dict:
    from polypanda.simulation.panda import TCP_OFFSET
    return {"i": i, "tester": "TA", "arm_q": [0.0] * 7, "q_cmd": [0.0] * 7,
            "fingers": [0.02, 0.02],
            "rel_pos": [x_mm / 1000, 0.00002, TCP_OFFSET + z_mm / 1000],
            "rel_quat": [1.0, 0.0, 0.0, 0.0],
            "weld": [0.0, 0.0, 0.0, x_mm / 1000, 0.00002, TCP_OFFSET + z_mm / 1000,
                     1.0, 0.0, 0.0, 0.0, 5.0],
            "belief_offset": [x_mm / 1000, 0.0, z_mm / 1000], "belief_rib": 0.0}


# --- streams and seeds ----------------------------------------------------------------------------
def test_section_3_numbers(mo):
    assert mo.POOL_SEED == 790000 and len(mo.SOURCES) == 5 and mo.PER_SOURCE == 90
    assert mo.PER_SOURCE * len(mo.SOURCES) == 450 and mo.N_TOPUPS == 150
    assert mo.BOUND_X_MM == (-5.0, 5.0) and mo.BOUND_Z_MM == (-7.0, 22.0)
    assert mo.TOPUP_Z_MM == (-7.0, -2.0) and mo.PAD_CORRECTION_MM == "weld"
    runs = [r for _, r in mo.SOURCES]
    assert runs == [f"runs/cell_unload_r2_seed{s}@final" for s in (0, 1, 2)] + [
        "runs/cell_unload_r3b_pilot_seed0@final", "runs/cell_unload_r3b2_pilot_seed0@final"]


def test_the_reset_seeds_fill_the_pool_range_by_source(mo):
    lo, hi = mo.reset_span(mo.POOL_SEED)
    assert (lo, hi) == v44_seeds.POOL_STREAMS == (790000, 799999)
    blocks = [{mo.reset_seed(mo.POOL_SEED, k, j) for j in range(mo.BLOCK)}
              for k in range(len(mo.SOURCES))]
    assert sum(len(b) for b in blocks) == len(set().union(*blocks)) == 10000
    with pytest.raises(ValueError):
        mo.reset_seed(mo.POOL_SEED, 0, mo.BLOCK)


def test_no_stream_collides_with_a_set_or_another_pool_stream(mo):
    table = mo.stream_table() + vs.stream_table()
    assert vs.key_collisions(table) == []
    assert all(key for _, _, key in mo.stream_table())
    assert len({n for n, _, _ in mo.stream_table()}) == len(mo.SOURCES) + 1
    # the pool's seed is none of the sets'; its bare reset seeds none of the probes'
    assert mo.POOL_SEED not in {s.seed for s in vs.SETS.values()}
    for lo, hi, what in v44_seeds.RESERVED:
        if "pool" not in what:
            assert hi < 790000 or lo > 799999


def test_seed_refusals(mo):
    assert mo.seed_problems(790000, rehearsal=False) == []
    assert mo.seed_problems(790001, rehearsal=False)
    assert mo.seed_problems(THROWAWAY, rehearsal=True) == []
    for bad in (790000, 782000, 20261290, 1):     # the pool's, the pilot's, a set's, shifts'
        assert mo.seed_problems(bad, rehearsal=True), bad


def test_rollouts_differ_by_source_and_attempt(mo):
    a = vs.episode_rng(THROWAWAY, mo.stream_name("unload_r2_seed0"), 0).random()
    b = vs.episode_rng(THROWAWAY, mo.stream_name("unload_r2_seed1"), 0).random()
    c = vs.episode_rng(THROWAWAY, mo.stream_name("unload_r2_seed0"), 1).random()
    assert len({a, b, c}) == 3
    assert a == vs.episode_rng(THROWAWAY, mo.stream_name("unload_r2_seed0"), 0).random()


# --- the hand-offs --------------------------------------------------------------------------------
def test_realized_and_the_bounds(mo):
    assert mo.realized_mm(_h(0, 1.0, 2.0)) == pytest.approx([1.0, 0.02, 2.0], abs=1e-6)
    assert mo.in_bounds([5.0, 0, -7.0]) and mo.in_bounds([-5.0, 0, 22.0])
    assert not mo.in_bounds([5.01, 0, 0]) and not mo.in_bounds([0, 0, -7.01])
    assert not mo.in_bounds([0, 0, 22.01])


def test_a_topup_is_model_I_at_its_target_put_with_the_correction(mo):
    base = _h(3, 0.1, -1.0)
    h = mo.topup_handoff(base, [2.0, 0.0, -5.0], -0.8)
    assert np.allclose(h["belief_offset"], [0.002, 0.0, -0.005])          # model I: the target
    assert mo.intended_mm(h, -0.8) == pytest.approx([2.0, 0.02, -5.0], abs=1e-4)
    assert mo.realized_mm(h)[0] == pytest.approx(2.0 - 0.8, abs=1e-4)      # put at u - 0.8
    assert h["u_mm"] == pytest.approx([1.9, 0.0, -4.0])
    # the weld moved with the module
    assert h["weld"][5] - base["weld"][5] == pytest.approx(-0.004)


def test_a_topup_with_the_weld_correction(mo):
    base = _h(3, 0.1, -1.0)
    base["rel_pos"][0] -= 0.0009             # the module 0.9 mm off where its weld holds it
    h = mo.topup_handoff(base, [2.0, 0.0, -5.0], "weld")
    assert np.allclose(h["belief_offset"], [0.002, 0.0, -0.005])          # model I: the target
    assert h["weld"][3] == pytest.approx(0.002)                           # held at the target
    assert mo.realized_mm(h)[0] == pytest.approx(2.0 - 0.9, abs=1e-4)      # put at its own gap
    assert mo.intended_mm(h, "weld") == pytest.approx([2.0, 0.02, -5.0], abs=1e-4)


def test_topups_spread_jointly_in_bounds_and_repeatable(mo):
    base = [_h(i, 0.1 * i, -0.3 - 0.1 * i) for i in range(10)]
    kept, skipped = mo.build_topups(base, THROWAWAY, 40, (-4.0, 4.0), -0.8)
    again, _ = mo.build_topups(base, THROWAWAY, 40, (-4.0, 4.0), -0.8)
    assert kept == again and len(kept) == 40 and skipped == []
    z = [h["target_mm"][2] for h in kept]
    x = [h["target_mm"][0] for h in kept]
    assert min(z) >= -7.0 and max(z) <= -2.0 and min(x) >= -4.0 and max(x) <= 4.0
    assert len({round(v, 6) for v in x}) == 40          # x drawn with z, not fixed
    assert all(mo.in_bounds(h["realized_mm"]) for h in kept)
    assert [h["i"] for h in kept] == list(range(40))
    assert all(h["belief_model"] == "I" and h["pool_part"] == "topup" for h in kept)
    # a range past the bounds: dropped and the next on the stream taken
    k2, s2 = mo.build_topups(base, THROWAWAY, 20, (-9.0, 9.0), -0.8)
    assert len(k2) == 20 and s2 and all(s["why"] == "out of bounds" for s in s2)
    assert all(abs(h["realized_mm"][0]) <= 5.0 for h in k2)


def test_topups_fit_the_pool_builders_input(mo, mk, tmp_path):
    base = [_h(i) for i in range(5)]
    kept, _ = mo.build_topups(base, THROWAWAY, 6, (-4.0, 4.0), -0.8)
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"handoffs": kept}))
    assert len(mk.read_input(p)) == 6


# --- the merge ------------------------------------------------------------------------------------
def _part(mo, source: str, n: int, rehearsal: bool = False, seed: int = 790000) -> dict:
    hs = [{**_h(i), "source": source} for i in range(n)]
    d = {"source": source, "source_index": mo.source_index(source), "run": {"run": "x"},
         "stream": {}, "reset_seeds": [0, 0], "n": n, "skipped": [], "seed": seed,
         "digest": mo.digest_of(hs), "handoffs": hs}
    return {**d, "rehearsal": True} if rehearsal else d


def test_merge_needs_all_five_sources_of_90(mo):
    names = [s for s, _ in mo.SOURCES]
    full = [_part(mo, s, 90) for s in reversed(names)]
    res = mo.merge_parts(full, rehearsal=False)
    assert res["n"] == 450 and [h["i"] for h in res["handoffs"]] == list(range(450))
    assert [h["source"] for h in res["handoffs"][::90]] == names        # SOURCES order
    assert res["digest"] == mo.digest_of(res["handoffs"]) and "rehearsal" not in res
    with pytest.raises(ValueError, match="five"):
        mo.merge_parts(full[:4], rehearsal=False)
    with pytest.raises(ValueError, match="not 90"):
        mo.merge_parts(full[:4] + [_part(mo, names[0], 89)], rehearsal=False)
    with pytest.raises(ValueError, match="twice"):
        mo.merge_parts(full + [full[0]], rehearsal=False)
    bad = dict(full[0], digest="0" * 12)
    with pytest.raises(ValueError, match="digest"):
        mo.merge_parts([bad, *full[1:]], rehearsal=False)


def test_merge_keeps_rehearsals_apart(mo):
    r = [_part(mo, "unload_r2_seed0", 2, True, THROWAWAY)]
    res = mo.merge_parts(r, rehearsal=True)
    assert res["rehearsal"] is True and res["n"] == 2
    with pytest.raises(ValueError, match="rehearsal"):
        mo.merge_parts(r, rehearsal=False)
    with pytest.raises(ValueError, match="rehearsal"):
        mo.merge_parts([_part(mo, "unload_r2_seed0", 2)], rehearsal=True)


# --- the refusals ---------------------------------------------------------------------------------
def test_out_refusals(mo, tmp_path):
    assert mo.out_problems(tmp_path / "REHEARSAL_t.json", True) == []
    assert mo.out_problems(tmp_path / "t.json", True)
    assert mo.out_problems(ROOT / "data" / "handoff" / "REHEARSAL_t.json", True)
    assert mo.out_problems(tmp_path / "REHEARSAL_t.json", False)


def test_the_real_builder_refuses_without_approval_go_and_bias(mo, tmp_path, capsys):
    # the text at HEAD is not the approved pre-registration (a CANDIDATE, or none), and there is
    # no GO or ledger here: every real command is refused before anything runs
    args = ["--out", str(tmp_path / "t.json"), "--go", str(tmp_path / "GO_V44"),
            "--ledger", str(tmp_path / "ledger.jsonl")]
    assert mo.main(["topups", "--x-mm", "-4", "4", "--pad-correction-mm", "-0.8", *args]) == 2
    out = capsys.readouterr().out
    assert "REFUSE" in out and "GO" in out and "bias" in out
    assert mo.main(["rollouts", "--source", "unload_r2_seed0", *args]) == 2
    assert mo.main(["topups", "--x-mm", "-4", "4", "--pad-correction-mm", "-0.8", "--seed",
                    str(THROWAWAY), *args]) == 2           # a throwaway seed is a rehearsal's
    assert not (tmp_path / "t.json").exists()


def test_a_candidate_text_is_refused(mo):
    cand = "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n"
    assert vs.prereg_problems(cand)


def test_a_rehearsal_topups_run_writes_a_marked_file(mo, tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"digest": "x", "handoffs": [_h(i) for i in range(4)]}))
    out = tmp_path / "REHEARSAL_topups.json"
    assert mo.main(["topups", "--rehearsal", "--seed", str(THROWAWAY), "--n", "3", "--base",
                    str(base), "--x-mm", "-4", "4", "--pad-correction-mm", "-0.8", "--measure",
                    "intended", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["rehearsal"] is True and d["n"] == 3 and d["part"] == "topups"
    assert d["seed"] == THROWAWAY and d["digest"] == mo.digest_of(d["handoffs"])
    assert "intended" in d["realized"]


def test_section_3s_topup_x_range_and_measure_for_the_real_builder(mo, tmp_path, capsys):
    assert mo.TOPUP_X_MM == (-5.0, 5.0)
    args = ["--out", str(tmp_path / "t.json"), "--go", str(tmp_path / "GO_V44"),
            "--ledger", str(tmp_path / "ledger.jsonl"), "--pad-correction-mm", "weld"]
    assert mo.main(["topups", "--x-mm", "-4", "4", "--measure", "intended", *args]) == 2
    out = capsys.readouterr().out
    assert "x range" in out and "reset of the place env" in out
    assert mo.main(["topups", *args]) == 2                 # the defaults: no x / measure word
    out = capsys.readouterr().out
    assert "x range" not in out and "reset of the place env" not in out


def test_a_topup_is_filtered_on_its_place_env_reset(mo):
    """Physics (2 top-ups, a throwaway seed): the realized place is the place env's settle of
    the moved hand-off, near its target (section 2's correction), and the bounds filter it."""
    base = json.loads((ROOT / mo.SCRIPTED_POOL).read_text())["handoffs"]
    meas = mo.PlaceReset()
    try:
        kept, skipped = mo.build_topups(base, THROWAWAY, 2, mo.TOPUP_X_MM, mo.PAD_CORRECTION_MM,
                                        measure=meas)
        again, _ = mo.build_topups(base, THROWAWAY, 2, mo.TOPUP_X_MM, mo.PAD_CORRECTION_MM,
                                   measure=meas)
    finally:
        meas.close()
    assert kept == again and len(kept) == 2
    for h in kept:
        assert h["realized_mm"] != h["intended_mm"] and "reset_noise_seed" in h
        assert np.allclose(h["realized_mm"][::2], h["target_mm"][::2], atol=1.5)
        assert mo.in_bounds(h["realized_mm"])
    stub = lambda h, rng: ([9.0, 0.0, -3.0], {})                # noqa: E731  out of bounds
    with pytest.raises(RuntimeError):
        mo.build_topups(base[:3], THROWAWAY, 1, mo.TOPUP_X_MM, -0.8, measure=stub)


def test_set_rollouts_rehearsed_with_the_scripted_stand_in(mo, tmp_path):
    """Physics (1 kept roll-out, the stand-in scripted unload, the proxy judge): attempt j on
    the set's own stream, the capture verdict recorded, the file the set's drawing takes."""
    out = tmp_path / "REHEARSAL_rollouts.json"
    assert mo.main(["set-rollouts", "--set", "place_offcentre_dev_v1", "--rehearsal", "--seed",
                    str(THROWAWAY), "--n", "1", "--run", "script", "--judge", "proxy",
                    "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["part"] == "set_rollouts" and d["rehearsal"] and d["n"] == 1
    h = d["handoffs"][0]
    assert isinstance(h["capture"]["success"], bool) and h["capture"]["judge"] == "proxy"
    assert vs.NOISE_LOW <= h["rollout_reset_seed"] < vs.NOISE_HIGH
    assert np.allclose(np.asarray(h["grip_belief_mm"]) / 1000, h["belief_offset"], atol=1e-6)
    assert mo.in_bounds(h["realized_mm"])
    head = vs.check_set_rollouts(d, vs.SETS["place_offcentre_dev_v1"], THROWAWAY, 1, True)
    assert head["n"] == 1
    # the real set's roll-outs are refused here (no approval, no GO) before any physics
    assert mo.main(["set-rollouts", "--set", "place_offcentre_dev_v1", "--out",
                    str(tmp_path / "real.json"), "--go", str(tmp_path / "GO_V44")]) == 2
    assert mo.main(["set-rollouts", "--set", "place_offcentre_dev_v1", "--rehearsal", "--seed",
                    "20261296", "--out", str(tmp_path / "REHEARSAL_x.json")]) == 2


# --- the real pool's guard in make_place_v2_pool.py ---------------------------------------------
def _pool_inputs(tmp_path, rehearsal=False, n_roll=4, n_top=2):
    scr = tmp_path / "scripted.json"
    scr.write_text(json.dumps({"handoffs": [_h(i) for i in range(10)]}))
    files = []
    for part, n in (("rollouts", n_roll), ("topups", n_top)):
        hs = [_h(i, 2.0, -5.0) for i in range(n)]
        p = tmp_path / f"{part}.json"
        d = {"part": part, "seed": 790000, "digest": "", "handoffs": hs}
        d["digest"] = __import__("hashlib").sha256(
            json.dumps(hs, sort_keys=True).encode()).hexdigest()[:12]
        if rehearsal:
            d["rehearsal"] = True
        p.write_text(json.dumps(d))
        files.append(p)
    return scr, files


def test_the_real_pool_is_refused_under_a_candidate(mk, tmp_path):
    scr, off = _pool_inputs(tmp_path)
    out = tmp_path / mk.REAL_POOL
    with pytest.raises(SystemExit):
        mk.main(["--scripted", str(scr), "--offcentre", *map(str, off), "--share", "0.5",
                 "--n", "8", "--seed", "790000", "--out", str(out), "--go",
                 str(tmp_path / "GO_V44")])
    assert not out.exists()
    bad = mk.real_pool_problems(scr, off, 0.5, 8, 790000)
    assert any("1200" in b for b in bad) and any("scripted input" in b for b in bad)
    assert any("not 450" in b for b in bad) and any("not 150" in b for b in bad)


def test_rehearsal_inputs_only_in_a_rehearsal(mk, tmp_path):
    scr, off = _pool_inputs(tmp_path, rehearsal=True)
    common = ["--scripted", str(scr), "--offcentre", *map(str, off), "--share", "0.5", "--n",
              "8", "--seed", str(THROWAWAY)]
    with pytest.raises(SystemExit):
        mk.main([*common, "--out", str(tmp_path / "pool.json")])
    with pytest.raises(SystemExit):                       # a rehearsal not named as one
        mk.main([*common, "--rehearsal", "--out", str(tmp_path / "pool2.json")])
    out = tmp_path / "REHEARSAL_pool.json"
    mk.main([*common, "--rehearsal", "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["rehearsal"] is True and d["n"] == 8 and d["n_offcentre"] == 4
