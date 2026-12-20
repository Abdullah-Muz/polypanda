"""v44-code4: section 17's B7 and B8, decided by the user on 2026-12-19 (stand-ins only; nothing
trained, drawn or spent).

- B7: later rounds are not cumulative across a failed round. A later round builds on the configs of
  the last round whose pilot was GO, else round 1's (v44_ledger.later_base_round); a NO-GO round's
  change is dropped. The sheets' checks are in test_v44_tools4 (unload) and test_v44_tools5
  (place).
- B8: unload v2 round 3's pilot and probe seeds are the next free block of v4.4's reserved range,
  780730-780999 (v44_seeds.UNLOAD_ROUND3), registered, and section 6's collision checks extended
  to it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_ledger as vl
from polypanda.evaluation import v44_seeds as vss
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "rehearsal"}
R3_GATE = ROOT / "configs" / "cell_unload_v2_r3_pilot_gate_TEMPLATE.yaml"


def _pilot(skill, rnd, verdict):
    return {"kind": "pilot", "skill": skill, "round": rnd, "verdict": verdict}


def _nolock(skill, rnd):
    return {"kind": "lock", "skill": skill, "round": rnd, "verdict": "NO_LOCK"}


# --- B7 ------------------------------------------------------------------------------------
@pytest.mark.parametrize("pilots, rnd, want", [
    ({1: "NO-GO"}, 2, 1),
    ({1: "GO"}, 2, 1),                       # round 2 always builds on round 1
    ({1: "GO", 2: "GO"}, 3, 2),              # round 2's pilot passed: its change kept
    ({1: "NO-GO", 2: "GO"}, 3, 2),
    ({1: "GO", 2: "NO-GO"}, 3, 1),           # round 2's pilot failed: its change dropped
    ({1: "NO-GO", 2: "NO-GO"}, 3, 1),        # no later pilot passed: round 1's configs
    ({1: "GO", 2: "GO (post hoc)"}, 3, 2),   # the verdict's first word, as the ledger reads it
    ({1: "GO", 2: "GOOD"}, 3, 1),
])
def test_b7_the_base_round_is_the_last_round_whose_pilot_was_go(pilots, rnd, want):
    for skill in vl.SKILLS:
        st = {skill: {"pilot": pilots}}
        assert vl.later_base_round(st, skill, rnd) == want


def test_b7_from_a_replayed_ledger():
    r1 = [BIAS, DRAWN, _pilot("place_v2", 1, "GO"), _nolock("place_v2", 1)]
    st = vl.replay([*r1, _pilot("place_v2", 2, "NO-GO")])
    assert st["place_v2"]["round"] == 3 and vl.later_base_round(st, "place_v2", 3) == 1
    st = vl.replay([*r1, _pilot("place_v2", 2, "GO"), _nolock("place_v2", 2)])
    assert st["place_v2"]["round"] == 3 and vl.later_base_round(st, "place_v2", 3) == 2
    st = vl.replay([BIAS, DRAWN, _pilot("unload_v2", 1, "NO-GO")])
    assert st["unload_v2"]["round"] == 2 and vl.later_base_round(st, "unload_v2", 2) == 1


def test_b7_the_ledger_says_which_configs_a_later_round_builds_on():
    st = vl.replay([BIAS, DRAWN, _pilot("place_v2", 1, "NO-GO"), _pilot("place_v2", 2, "NO-GO")])
    steps = [s["step"] for s in vl.next_steps(st) if s["step"].startswith("place_v2 round 3")]
    assert steps and "its configs are round 1's with its one change" in steps[0]
    assert "§17 B7" in steps[0]


# --- B8 ------------------------------------------------------------------------------------
def _spans(gate):
    out = []
    for k, p in gate["probes"].items():
        n = int(p["n"])
        out += [(int(p["seed0"]), int(p["seed0"]) + n - 1, f"{k} resets"),
                (int(p["present0"]), int(p["present0"]) + n - 1, f"{k} presentations")]
    return sorted(out)


def test_b8_round_3s_seeds_are_registered():
    assert vss.UNLOAD_ROUND3 == (780730, 780999) == g.LATER_PILOT_SEEDS[3]
    assert g.LATER_PILOT_SEEDS[2] == vss.UNLOAD_ROUND2
    for s in (780730, 780860, 780999):
        assert vss.reserved_by(s).startswith("v4.4 unload round-3 pilot"), s
    assert "unassigned" not in vss.reserved_by(780730)
    # it was the first unassigned gap of the reserved range that holds round 1's layout (260 seeds)
    gaps = [(lo, hi) for lo, hi, what in vss.RESERVED if "v4.4 unassigned" in what]
    need = sum(int(p["n"]) * 2 for p in g.UNLOAD_PROBES.values())
    assert need == 260 <= vss.UNLOAD_ROUND3[1] - vss.UNLOAD_ROUND3[0] + 1
    assert all(hi - lo + 1 < need for lo, hi in gaps if lo < vss.UNLOAD_ROUND3[0])


def test_b8_round_3s_range_collides_with_nothing():
    lo, hi = vss.UNLOAD_ROUND3
    others = [(a, b, w) for a, b, w in vss.RESERVED if (a, b) != (lo, hi)]
    assert not [w for a, b, w in others if a <= hi and lo <= b]
    for name in ("BIAS_CHECK", "TOLERANCE_RESETS", "PILOT_PRESENT", "TOLERANCE_PRESENT",
                 "G_SWEEP", "PROBE_A", "PROBE_B", "R1_REGRIP", "PLACE_PILOT",
                 "PLACE_PILOT_PROBES", "PLACE_R2_PILOT", "PLACE_R3_PILOT", "UNLOAD_ROUND2",
                 "POOL_STREAMS"):
        a, b = getattr(vss, name)
        assert b < lo or hi < a, name
    # section 6's streams: no set's noise seed and no scripted hand-off seed is a reset seed of it
    # (each lies in [1e9, 2**31)); the collision test itself still finds nothing
    assert not [x for x, _ in vs.set_noise_seeds() if lo <= x <= hi]
    assert not [x for x in vs.handoff_seeds() if lo <= x <= hi]
    assert vs.handoff_collisions() == []
    assert vs.key_collisions(vs.stream_table()) == []


def test_b8_round_3s_gate_template_lies_in_its_range_and_is_spent_only_there():
    gate = yaml.safe_load(R3_GATE.read_text())
    spans = _spans(gate)
    lo, hi = vss.UNLOAD_ROUND3
    assert all(lo <= a and b <= hi for a, b, _ in spans), spans
    for (_, a1, wa), (b0, _, wb) in zip(spans, spans[1:], strict=False):
        assert a1 < b0, (wa, wb)
    for k in ("A", "B"):                     # round 1's probes and bars, on round 3's seeds
        for key in ("n", "tester", "min_success", "max_present_failed"):
            assert gate["probes"][k][key] == g.UNLOAD_PROBES[k][key]
    seeds = [s for a, b, _ in spans for s in range(a, b + 1)]
    vss.check_seeds(seeds, own=vss.UNLOAD_ROUND3)
    for own in (vss.UNLOAD_ROUND2, vss.PROBE_A, vss.PILOT_PRESENT, None):
        with pytest.raises(ValueError, match="reserved"):
            vss.check_seeds(seeds, own=own)
    # the gate reader: the template is a template until approved; then it reads
    assert "not filled and approved" in g.pilot_gate_problems(gate)[0]
    filled = {**gate, "approved": "approved by the user on 2026-12-21 (rehearsal)"}
    assert g.pilot_gate_problems(filled) == []
    off = yaml.safe_load(R3_GATE.read_text())
    off["approved"] = filled["approved"]
    off["probes"]["B"]["present0"] = 781020              # the next gap: not round 3's
    assert any("outside round 3's 780730-780999" in b for b in g.pilot_gate_problems(off))
    assert any("outside round 3's" in b for b in g.pilot_gate_problems(
        {**filled, "probes": {**filled["probes"], "A": {**filled["probes"]["A"],
                                                        "seed0": 783000}}}))


# --- B9 ------------------------------------------------------------------------------------
def test_b9_e2s_value_is_pinned_at_3_mm():
    from dataclasses import replace

    from polypanda.environments.cell_place import CellPlaceConfig
    from polypanda.training import place_v2_later as pl
    assert pl.E2_RELEASE_OVER_POCKET_MM == 3.0
    tmpl = yaml.safe_load((ROOT / pl.files(2)["sheet_template"]).read_text())
    assert tmpl["change"]["release_over_pocket_mm"] == pl.E2_RELEASE_OVER_POCKET_MM
    # the sheet's other markers filled as after round 1 (stand-ins), so the value is what is read
    tmpl["change"]["why"] = "rehearsal: wall-top releases"
    for k in ("env", "ppo", "pilot"):
        tmpl["base"][f"{k}_sha256"] = "0" * 64
    assert pl.sheet_problems(tmpl, 2) == []
    env = pl.env_expected_r2(replace(CellPlaceConfig(), release_over_pocket=None), tmpl["change"])
    assert env.release_over_pocket == 0.003
    for v, why in ((2.5, "not e2's pinned 3.0 mm"), (4.0, "not e2's pinned 3.0 mm"),
                   (0.0, "over 0"), ("3", "not a number")):   # M7 (v44-code5)
        d = {**tmpl, "change": {**tmpl["change"], "release_over_pocket_mm": v}}
        assert any(why in b for b in pl.sheet_problems(d, 2)
                   if b.startswith("change.release_over_pocket_mm")), v
    d = {**tmpl, "change": {**tmpl["change"], "release_over_pocket_mm": 3}}
    assert not [b for b in pl.sheet_problems(d, 2) if "release_over_pocket_mm" in b]
