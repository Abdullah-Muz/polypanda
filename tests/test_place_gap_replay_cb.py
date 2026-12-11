"""The place-gap replay's model Cb and training-stream probe input (probes/place_gap_replay.py,
2026-12-11; docs/v4_2_r3_post.md section 6). E, I and C must be unchanged: every hand-off they
build on place_dev_v1, every offset assignment and every committed round-2 judgement is compared
with the probe as committed at 50d5bc4. No simulation here (`recheck` re-runs committed rows; its
runs are recorded in the doc)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PLACE_GAP = ROOT / "results" / "v4" / "v42_cell" / "place_gap"
R2_LOGS = Path.home() / "scratch" / "logs" / "v42_unload_r2"
BASE = "50d5bc4"
TRAIN_WHAT = ("/x/runs/cell_unload_r3b_pilot_seed0@final and the env's scripted unload on "
              "training-stream reset seeds 730000+ (not an evaluation set), the carry start")
DEV_WHAT = ("cell_unload_r3b2_seed0@final (deterministic) on unload_dev_v1, paired with the "
            "speed-matched script (/x/results/v4/v42_sets/unload_dev.json)")


@pytest.fixture(scope="module")
def gap():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("place_gap_replay")
    finally:
        sys.path.remove(str(ROOT / "probes"))


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """The probe as committed at 50d5bc4 (before Cb)."""
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:probes/place_gap_replay.py"],
                         capture_output=True, text=True, check=True).stdout
    f = tmp_path_factory.mktemp("old") / "old_place_gap_replay.py"
    f.write_text(src)
    spec = importlib.util.spec_from_file_location("old_place_gap_replay", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def handoffs(gap):
    return [ep["handoff"] for ep in gap.place_dev()["episodes"]]


def _offsets():
    """Round 2's real offsets if on this machine, else a synthetic spread up to 18 mm."""
    out = {}
    for s in (0, 1, 2):
        f = R2_LOGS / f"dev_seed{s}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    if len(out) == 3:
        return out
    rng = np.random.default_rng(7)
    rows = [{"i": i, "success": True, "in_hand_mm": [float(x) for x in rng.normal(0, 4, 3)]}
            for i in range(198)]
    return {s: {"what": DEV_WHAT, "rows": rows} for s in (0, 1, 2)}


def test_e_i_c_hand_offs_are_byte_identical_to_50d5bc4(gap, old, handoffs):
    """Every one of the 312 hand-offs, under each seed's assignment, for E, I and C and both
    actors: the same JSON, byte for byte, as the committed probe builds."""
    for s, data in _offsets().items():
        U_new, U_old = gap.unload_offsets(data), old.unload_offsets(data)
        assert np.array_equal(U_new, U_old)
        which = gap.assign(len(U_new), len(handoffs), s)
        assert which == old.assign(len(U_old), len(handoffs), s)
        for m in ("E", "I", "C"):
            for actor in ("policy", "script"):
                bn, bo = gap.handoff_model(actor, m), old.handoff_model(actor, m)
                assert bn == bo
                for i, h in enumerate(handoffs):
                    assert json.dumps(gap.moved_handoff(h, U_new[which[i]], bn)) == \
                        json.dumps(old.moved_handoff(h, U_old[which[i]], bo))


def test_round_2s_committed_judgements_reproduce(gap):
    """The judge on round 2's committed runs gives the committed judge files exactly."""
    refs = {(a, s): gap.reference(a, s) for a in ("policy", "script") for s in (0, 1, 2)}
    for f, seeds, models in (("judge_seeds01.json", (0, 1), ("E", "I")),
                             ("judge_C_seeds01.json", (0, 1), ("C",)),
                             ("judge_seed2.json", (2,), ("E", "I")),
                             ("judge_C_seed2.json", (2,), ("C",))):
        got = json.loads(json.dumps(gap.judge(PLACE_GAP, refs, seeds, models)))
        kept = json.loads((PLACE_GAP / f).read_text())
        # (judge_seeds01.json predates the judge's `models` key, 2026-12-10; nothing else differs)
        assert {k: v for k, v in got.items() if k in kept} == kept, f
        assert set(got) - set(kept) <= {"models"}


def test_round_2s_committed_runs_used_these_offsets(gap):
    """Each committed round-2 run's rows carry the offset `offsets()` and `assign` give today."""
    if not all((R2_LOGS / f"dev_seed{s}.json").exists() for s in (0, 1, 2)):
        pytest.skip("round 2's dev files are not on this machine")
    import hashlib
    for s in (0, 1, 2):
        for m in ("E", "I", "C"):
            for actor in ("policy", "script"):
                r = json.loads((PLACE_GAP / f"{actor}_seed{s}_{m}.json").read_text())
                raw, U, B, src, field = gap.offsets(r["unload"], False, m)
                assert B is None and src is None and field == r["unload"]
                assert hashlib.sha256(raw).hexdigest()[:16] == r["unload_digest"]
                which = gap.assign(len(U), len(r["rows"]), s)
                assert [row["offset"] for row in r["rows"]] == which
                assert [row["u_mm"] for row in r["rows"]] == \
                    [[round(float(x), 3) for x in U[k]] for k in which]
                assert "b_mm" not in r["rows"][0] and "source" not in r["rows"][0]


def test_cb_moves_the_module_as_c_and_takes_the_grip_belief(gap, handoffs):
    h = handoffs[5]
    u, b = [-3.8, -0.05, 0.87], [-3.81, 0.0, 2.2]
    c, cb, ib = (gap.moved_handoff(h, u, "C"), gap.moved_handoff(h, u, "Cb", b),
                 gap.moved_handoff(h, u, "Ib", b))
    for k in ("rel_pos", "weld"):                      # the module and the weld: C's exactly
        assert cb[k] == c[k] and ib[k] == c[k]
    set_b = np.asarray(h["belief_offset"])
    assert ib["belief_offset"][1] == 0.0
    assert np.allclose(ib["belief_offset"], [set_b[0] + b[0] / 1000, 0, set_b[2] + b[2] / 1000])
    assert cb["belief_offset"][0] == gap.CLAMP_X[0]     # -3.8 mm along the pads: clamped
    assert cb["belief_offset"][1:] == ib["belief_offset"][1:]
    assert h["belief_offset"] == list(handoffs[5]["belief_offset"])   # the set's untouched
    i = gap.moved_handoff(h, u, "I")                   # Ib with the grip's belief = u is I
    assert np.allclose(gap.moved_handoff(h, u, "Ib", u)["belief_offset"], i["belief_offset"],
                       atol=1e-12)
    small = gap.moved_handoff(h, u, "Cb", [0.05, 0.0, 2.2])
    assert small["belief_offset"] == gap.moved_handoff(h, u, "Ib", [0.05, 0.0, 2.2])[
        "belief_offset"]                                # inside the range: no clamp
    with pytest.raises(ValueError):
        gap.moved_handoff(h, u, "Cb")
    assert gap.handoff_model("policy", "Cb") == "Cb"
    assert gap.handoff_model("script", "Cb") == "Ib"


def test_cb_refuses_rows_without_the_grip_belief(gap, tmp_path):
    rows = [{"i": 0, "success": True, "in_hand_mm": [1, 0, 2], "grip_belief_mm": [0.9, 0, 3]},
            {"i": 1, "success": False, "in_hand_mm": None},
            {"i": 2, "success": True, "in_hand_mm": [2, 0, 1], "grip_belief_mm": [1.8, 0, 2]}]
    d = {"what": DEV_WHAT, "rows": rows}
    assert gap.unload_beliefs(d).tolist() == [[0.9, 0, 3], [1.8, 0, 2]]
    f = tmp_path / "dev.json"
    f.write_text(json.dumps(d))
    raw, U, B, _, _ = gap.offsets(str(f), False, "Cb")
    assert U.tolist() == [[1, 0, 2], [2, 0, 1]] and B.tolist() == [[0.9, 0, 3], [1.8, 0, 2]]
    assert gap.offsets(str(f), False, "C")[2] is None
    rows[2] = {**rows[2], "grip_belief_mm": None}
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="grip_belief_mm"):
        gap.offsets(str(f), False, "Cb")
    gap.offsets(str(f), False, "C")                    # C does not need it
    r2 = R2_LOGS / "dev_seed0.json"
    if r2.exists():                                    # round 2's rows have no grip belief
        with pytest.raises(ValueError, match="grip_belief_mm"):
            gap.offsets(str(r2), False, "Cb")


def test_training_stream_probes_only_as_a_diagnostic(gap, tmp_path):
    row = {"i": 0, "success": True, "in_hand_mm": [1, 0, 2], "grip_belief_mm": [0.5, 0, 3]}
    A = {"what": TRAIN_WHAT, "summary": {"seed0": 730000, "tester": None},
         "policy_rows": [row, {**row, "i": 1, "success": False}]}
    B = {"what": TRAIN_WHAT.replace("730000", "740000"),
         "summary": {"seed0": 740000, "tester": "TB"}, "policy_rows": [row]}
    U, Bel, src = gap.probe_offsets([A, B])
    assert U.shape == (2, 3) and Bel.shape == (2, 3) and src == ["730000/all", "740000/TB"]
    for bad in ({**A, "what": DEV_WHAT}, {**A, "what": TRAIN_WHAT + " unload_final_v1"},
                {"what": TRAIN_WHAT, "rows": [row]}):
        with pytest.raises(ValueError):
            gap.probe_offsets([bad])
    with pytest.raises(ValueError):                    # a dev file is not a probe either way
        gap.unload_offsets({"what": TRAIN_WHAT, "rows": [row]})
    A2 = {**A, "policy_rows": [{**row, "grip_belief_mm": None}]}
    assert gap.probe_offsets([A2])[1] is None
    fa = tmp_path / "a.json"
    fa.write_text(json.dumps(A2))
    with pytest.raises(ValueError, match="grip_belief_mm"):
        gap.offsets([str(fa)], True, "Cb")
    raw, U, B_, src, field = gap.offsets([str(fa)], True, "C")
    assert B_ is None and field == [str(fa)] and raw == fa.read_bytes()


def test_judge_takes_cb_runs(gap, tmp_path):
    """The judge reads {actor}_seed{s}_Cb.json like any model (section 10.3, unchanged)."""
    for actor in ("policy", "script"):
        r = json.loads((PLACE_GAP / f"{actor}_seed2_C.json").read_text())
        r["model"] = "Cb"
        (tmp_path / f"{actor}_seed2_Cb.json").write_text(json.dumps(r))
    refs = {(a, 2): gap.reference(a, 2) for a in ("policy", "script")}
    got = gap.judge(tmp_path, refs, (2,), ("Cb",))
    want = json.loads((PLACE_GAP / "judge_C_seed2.json").read_text())["seeds"]["seed2_C"]
    assert json.loads(json.dumps(got["seeds"]["seed2_Cb"])) == want
    assert got["fires_under"] == ["Cb"]
