"""v4.4 set drawing (polypanda.evaluation.v44_sets, scripts/draw_v44_sets.py): the named spawn
keys, the collision checks, section 6's spec read from the document, the refusals (a CANDIDATE
text, reserved seeds, a rehearsal into eval_sets/) and a deterministic draw on THROWAWAY seeds
only (no section 6 seed is ever drawn here)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

THROWAWAY = 551000            # outside every v44_seeds range and every set seed

SECTION6 = """# v4.4 pre-registration

## 6. Sets and seeds

| Set | Episodes | Set seed | Source |
|---|---|---|---|
| `unload_dev_v2` | 200 | 20261290 | x |
| `unload_final_v2` | 300 | 20261291 | x |
| `unload_stretch_v2` | 300 | 20261292 | x |
| `place_dev_v2` | 312 | 20261293 | x |
| `place_final_v2` | 624 | 20261294 | x |
| `place_stretch_v2` | 312 | 20261295 | x |
| `place_offcentre_dev_v1` | 312 | 20261296 | x |
| `place_offcentre_final_v1` | 624 | 20261297 | x |
| `chain_final_v1` | 1,200 | 20261298 | x |
| (reserve) | | 20261299 | unused |

## 7. Stopping rules
"""
CANDIDATE = ("# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval as the v4.4 "
             "pre-registration; nothing may run against it.**\n\n" + SECTION6.split("\n", 2)[2])
APPROVED = "Approved by the user on 2027-01-02.\n\n" + SECTION6


def test_every_stream_of_every_set_has_its_own_seed_and_key():
    table = vs.stream_table()
    assert len(table) == sum(len(vs.STREAMS[s.kind]) + s.present
                             + len(vs.DERIVED_STREAMS.get(s.name, ())) for s in vs.SETS.values())
    assert [s.name for s in vs.SETS.values() if s.present] == ["unload_dev_v2"]
    assert "unload_dev_v2/noise_present" in {n for n, _, _ in table}
    assert vs.key_collisions(table) == []
    assert len({k for _, _, k in table}) == len(table)          # distinct even across seeds
    assert all(k[0] == vs.V44_KEY and len(k) == 2 for _, _, k in table)


def test_a_collision_or_an_empty_key_is_caught():
    t = vs.stream_table()
    assert vs.key_collisions(t + [("other/x", t[0][1], t[0][2])])
    assert vs.key_collisions([("bare", 790000, ())])


def test_section_6_is_read_from_the_document_and_matches_the_code():
    assert vs.prereg_specs(SECTION6) == {n: (s.n, s.seed) for n, s in vs.SETS.items()}
    for name in vs.SETS:
        assert vs.spec_problems(SECTION6, name) == []
    wrong = SECTION6.replace("| 1,200 | 20261298", "| 600 | 20261298")
    assert vs.spec_problems(wrong, "chain_final_v1")


def test_a_candidate_or_draft_text_is_refused_and_the_approved_one_passes():
    assert vs.prereg_problems(CANDIDATE)
    assert vs.prereg_problems(SECTION6.replace("# v4.4", "# v4.4 DRAFT"))
    assert vs.prereg_problems(APPROVED + "\n[[FOR THE USER: x]]\n")
    assert vs.prereg_problems(APPROVED) == []


def test_a_rehearsal_seed_must_be_free():
    assert vs.rehearsal_problems(THROWAWAY) == []
    for s in (20261298, 20261299, 782000, 790000, 780000, 2001, 50):
        assert vs.rehearsal_problems(s), s
    with pytest.raises(ValueError):
        vs.draw("chain_final_v1", rehearsal=True, seed=20261298, n=2)
    with pytest.raises(ValueError):
        vs.draw("chain_final_v1", rehearsal=True, seed=None, n=2)
    with pytest.raises(ValueError):                 # the real set: its own seed, whole
        vs.draw("chain_final_v1", rehearsal=False, seed=THROWAWAY)
    with pytest.raises(ValueError):
        vs.draw("unload_dev_v2", rehearsal=True, seed=THROWAWAY, n=201)


def test_the_grid_quarter_is_allocated_as_section_6_says():
    cells = vs.grid_cells(78)
    assert cells[:4] == [(-6.0, -4.0), (-6.0, 0.0), (-6.0, 4.0), (-4.0, -4.0)]   # z first
    assert sorted(Counter(Counter(cells).values()).items()) == [(5, 12), (6, 3)]
    assert sorted(Counter(Counter(vs.grid_cells(156)).values()).items()) == [(10, 9), (11, 6)]


def test_noise_and_derived_seeds_stay_out_of_every_reserved_range():
    ns = vs.noise_seeds(THROWAWAY, "unload_dev_v2/noise", 300)
    assert len(set(ns)) == 300 and all(vs.NOISE_LOW <= x < vs.NOISE_HIGH for x in ns)
    d = vs.derived_seed(THROWAWAY, "place_dev_v2/handoffs")
    assert vs.NOISE_LOW <= d < vs.NOISE_HIGH and vs.rehearsal_problems(d) == []
    a = {"name": "a", "episodes": [{"noise_seed": ns[0]}]}
    b = {"name": "b", "episodes": [{"unload": {"noise_seed": ns[0]}}]}
    assert vs.noise_collisions(a, [b]) and vs.noise_collisions(a, [a]) == []


def test_the_testers_are_the_insertions():
    from polypanda.environments.insertion import TESTERS
    assert tuple(TESTERS) == vs.TESTERS


def test_an_off_centre_set_needs_its_rollouts_and_grid_base():
    with pytest.raises(ValueError, match="roll-outs"):
        vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4)
    assert vs.offcentre_split(312) == (234, 78) and vs.offcentre_split(624) == (468, 156)
    assert "place_offcentre_dev_v1/rollouts" in {n for n, _, _ in vs.stream_table()}


def _offcentre_inputs(tmp_path, name="place_offcentre_dev_v1", seed=THROWAWAY, n_roll=3):
    base = json.loads((ROOT / "data/handoff/cell_place_handoffs_train_v2.json").read_text())
    hs = base["handoffs"][:4]
    pool = {"seed": vs.derived_seed(seed, f"{name}/grid"), "fast": True, "n": len(hs),
            "digest": vs.digest_of(hs), "handoffs": hs}
    p = tmp_path / "grid_base.json"
    p.write_text(json.dumps(pool))
    rs = []
    for k in range(n_roll):
        h = {**hs[k], "i": k, "stream_j": 2 * k, "pool_part": "set_rollout",
             "rollout_reset_seed": 1_500_000_000 + k,
             "grip_belief_mm": [round(1000 * float(v), 4) for v in hs[k]["belief_offset"]],
             "capture": {"success": k != 1, "failure": None if k != 1 else "off_front",
                         "present_seed": 1_600_000_000 + k, "judge": "proxy"}}
        rs.append(h)
    roll = {"part": "set_rollouts", "set": name, "seed": seed, "rehearsal": True, "judge": "proxy",
            "run": {"run": "script"}, "digest": vs.digest_of(rs), "handoffs": rs}
    return pool, str(p), roll


def test_an_off_centre_set_is_assembled_as_section_6_orders_it(tmp_path):
    """Roll-outs first in their stream order, then the grid (base hand-off k at cell k mod 15
    in the TCP frame, model I), the targets in turn; the set passes v44_place's contract."""
    from polypanda.evaluation import v44_place as vp
    from polypanda.simulation.panda import TCP_OFFSET
    pool, path, roll = _offcentre_inputs(tmp_path)
    d = vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4, pool=pool,
                pool_path=path, rollouts=roll)
    assert vp.set_problems(d) == []
    eps = d["episodes"]
    assert [e["offcentre"]["part"] for e in eps] == ["rollout"] * 3 + ["grid"]
    assert [e["target"]["where"] for e in eps] == ["pass_tray"] * 4          # 13 in turn
    assert [e["target"]["pocket"] for e in eps] == [0, 1, 2, 3]
    assert eps[1]["offcentre"]["capture"]["failure"] == "off_front"          # reported
    assert "capture" not in eps[1]["handoff"]
    assert eps[0]["handoff"]["belief_offset"] == pool["handoffs"][0]["belief_offset"]
    g = eps[3]["handoff"]
    assert eps[3]["offcentre"]["cell_mm"] == [-6.0, -4.0]                    # cell 0: z first
    put = 1000 * (g["rel_pos"][0]), 1000 * (g["rel_pos"][2] - TCP_OFFSET)
    own = g["rel_pos"][0] - g["weld"][3]                                 # the hand-off's own c
    assert put == pytest.approx((-4.0 + 1000 * own, -6.0), abs=1e-6)      # x less its own c
    assert 1000 * g["weld"][3] == pytest.approx(-4.0, abs=1e-6)            # the weld at the cell
    assert g["belief_offset"] == pytest.approx([-0.004, 0.0, -0.006])       # model I: the cell
    assert d["capture_verdicts_reported"] == {**d["capture_verdicts_reported"], "captured": 2,
                                              "n": 3}
    assert d["comparator_belief_x_outside"]["n"] == 4
    again = vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4, pool=pool,
                    pool_path=path, rollouts=roll)
    assert again["digest"] == d["digest"]
    for bad in ({"seed": THROWAWAY + 1}, {"set": "place_offcentre_final_v1"},
                {"digest": "0" * 12}, {"rehearsal": False}):
        with pytest.raises(ValueError):
            vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4, pool=pool,
                    pool_path=path, rollouts={**roll, **bad})
    with pytest.raises(ValueError, match="roll-outs kept"):                 # 3 needed, 2 given
        r2 = {**roll, "handoffs": roll["handoffs"][:2]}
        vs.draw("place_offcentre_dev_v1", rehearsal=True, seed=THROWAWAY, n=4, pool=pool,
                pool_path=path, rollouts={**r2, "digest": vs.digest_of(r2["handoffs"])})
    with pytest.raises(ValueError, match="pilot 2"):                         # the real set's
        vs.check_set_rollouts({**roll, "rehearsal": False, "judge": "render"},
                              vs.SETS["place_offcentre_dev_v1"], THROWAWAY, 3, False)


def test_the_comparators_clip_range_count():
    """Section 3: the scripted beliefs outside the v4.2 comparator's x range, counted at
    drawing time (the range from the v4.2 pool itself)."""
    from polypanda.control.cell_actors import PLACE_CLAMP_POOL, place_clamp_range
    lo, hi = place_clamp_range(PLACE_CLAMP_POOL, 0)
    assert round(1000 * lo, 4) == -0.1142 and round(1000 * hi, 3) == 0.135   # section 3's
    eps = [{"handoff": {"belief_offset": [x, 0.0, 0.0]}} for x in (lo, hi, 0.0, hi + 1e-6,
                                                                    lo - 1e-3)]
    c = vs.comparator_outside(eps)
    assert (c["n"], c["outside"], c["episodes"]) == (5, 2, [3, 4])
    assert c["range_mm"][0] == -0.1142


def test_a_place_set_needs_its_own_pool():
    with pytest.raises(ValueError, match="hand-off pool"):
        vs.draw("place_dev_v2", rehearsal=True, seed=THROWAWAY, n=2)
    with pytest.raises(ValueError, match="seed"):
        vs.check_handoff_pool({"seed": 1, "fast": True, "handoffs": [], "digest": "x"}, 2)


@pytest.mark.parametrize("name", ["unload_dev_v2", "chain_final_v1"])
def test_a_rehearsal_draw_is_deterministic_and_marked(name):
    a = vs.draw(name, rehearsal=True, seed=THROWAWAY, n=3)
    b = vs.draw(name, rehearsal=True, seed=THROWAWAY, n=3)
    c = vs.draw(name, rehearsal=True, seed=THROWAWAY + 1, n=3)
    assert a == b and a["digest"] != c["digest"]
    assert a["name"] == "REHEARSAL_" + name and a["rehearsal"] is True and a["seed"] == THROWAWAY
    assert "not_the_set" in a and a["digest"] == vs.digest_of(a["episodes"])
    if name == "unload_dev_v2":            # section 6: a presentation seed per episode
        ps = [e["present_seed"] for e in a["episodes"]]
        assert ps == vs.noise_seeds(THROWAWAY, "unload_dev_v2/noise_present", 3)
        assert not set(ps) & {e["noise_seed"] for e in a["episodes"]}
        assert "present_seed" not in vs.draw("unload_final_v2", rehearsal=True,
                                             seed=THROWAWAY, n=1)["episodes"][0]
    if name == "chain_final_v1":
        ep = a["episodes"][1]
        assert ep["unload"]["tester"] == "TB" and "handoff" not in ep["place"]
        assert ep["place"]["target"] == {**ep["place"]["target"], "where": "pass_tray",
                                         "pocket": 1}
    # episode i is its own stream: the first 2 of 3 are the 2 of a 2-episode draw
    assert vs.draw(name, rehearsal=True, seed=THROWAWAY, n=2)["episodes"] == a["episodes"][:2]


def test_the_cli_refuses_a_real_draw_and_writes_a_rehearsal_outside_eval_sets(tmp_path):
    import draw_v44_sets as cli
    cand = tmp_path / "prereg.md"
    cand.write_text(CANDIDATE)
    with pytest.raises(SystemExit):                       # the real draw takes no --prereg
        cli.main(["chain_final_v1", "--prereg", str(cand)])
    with pytest.raises(SystemExit):                       # never into eval_sets/
        cli.main(["unload_dev_v2", "--rehearsal", "--seed", str(THROWAWAY), "--n", "1",
                  "--prereg", str(cand), "--out-dir", str(ROOT / "eval_sets")])
    assert cli.main(["unload_dev_v2", "--rehearsal", "--seed", "20261290", "--n", "1",
                     "--prereg", str(cand), "--out-dir", str(tmp_path)]) == 2
    assert cli.main(["unload_dev_v2", "--rehearsal", "--seed", str(THROWAWAY), "--n", "2",
                     "--prereg", str(cand), "--out-dir", str(tmp_path)]) == 0
    out = json.loads((tmp_path / "REHEARSAL_unload_dev_v2.json").read_text())
    assert out["rehearsal"] and out["n"] == 2
    with pytest.raises(SystemExit):                       # drawn once
        cli.main(["unload_dev_v2", "--rehearsal", "--seed", str(THROWAWAY), "--n", "2",
                  "--prereg", str(cand), "--out-dir", str(tmp_path)])


def test_go_lines_are_read_not_written(tmp_path):
    go = tmp_path / "GO_V44"
    assert vs.go_problems(go, "draw")
    go.write_text("draw " + "0" * 40 + "\n")
    assert vs.go_problems(go, "draw")                      # not an ancestor of HEAD
    import subprocess
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    go.write_text(f"draw {head}\n")
    assert vs.go_problems(go, "draw") == [] and vs.go_problems(go, "chain")
