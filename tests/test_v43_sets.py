"""v4.3 phase 1: the cell model's development, final and stretch sets (scheduling/sets.py,
eval_sets/scheduler_*_v1.json): sizes as approved (2026-12-10), digests as committed, seeds
apart from every other stream, and independent of the cells' Timing files. Nothing is played
on the final or stretch sets here (only the dev set's first shifts, below)."""

from pathlib import Path

import pytest

from polypanda.scheduling import sets
from polypanda.scheduling.cell import Shift
from polypanda.scheduling.cell_timings import read_timing
from polypanda.scheduling.disturb import episode_disturbance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
DIGESTS = {"dev": "2d2b43967615", "final": "f994d06b39d1", "stretch": "ca9e64dde066"}


@pytest.mark.parametrize("name", list(sets.SETS))
def test_the_committed_sets_are_the_draw(name):
    d = sets.load(name)
    assert d["digest"] == sets.build(name)["digest"] == DIGESTS[name]
    assert d["held_out"] == (name in ("final", "stretch"))


def test_the_approved_sizes():
    """Dev 500 per length (30, 40); final 2,000 per length; stretch 200 of 120 modules, some
    with a blocked tester (0.2 drawn per shift), dev and final with none."""
    count = lambda d, n: sum(s["n_modules"] == n for s in d["shifts"])  # noqa: E731
    dev, final, stretch = (sets.load(n) for n in ("dev", "final", "stretch"))
    assert (count(dev, 30), count(dev, 40), dev["n"]) == (500, 500, 1000)
    assert (count(final, 30), count(final, 40), final["n"]) == (2000, 2000, 4000)
    assert (count(stretch, 120), stretch["n"]) == (200, 200)
    assert all(s["block"] is None for s in dev["shifts"] + final["shifts"])
    blocked = [s["block"] for s in stretch["shifts"] if s["block"]]
    assert 20 <= len(blocked) <= 60 and stretch["blocked_shifts"] == len(blocked)
    assert {b["tester"] for b in blocked} == {0, 1, 2}
    assert all(24 <= b["after"] <= 96 for b in blocked)


def test_the_seeds_are_apart_from_every_other_stream():
    seeds = {n: [s["shift_seed"] for s in sets.load(n)["shifts"]] for n in sets.SETS}
    allsets = [s for v in seeds.values() for s in v]
    assert len(allsets) == len(set(allsets))
    lo, hi = sets.TRAINING_SEEDS
    vlo, vhi = sets.VALIDATION_SEEDS
    for s in allsets:
        assert not lo <= s < hi and not vlo <= s < vhi
        for ranges in sets.USED_ELSEWHERE.values():
            assert not any(a <= s < b for a, b in ranges)
    assert sets.held_out_problems(seeds["dev"]) == []
    assert len(sets.held_out_problems(seeds["final"][:3] + seeds["stretch"][:2])) == 5


def test_a_set_is_seeds_only_independent_of_the_timing_files():
    """A shift's draws come from its seed alone; a cell's Timing only maps them onto times and
    outcomes. So the same set serves every cell, and the cell lock's files (not there yet)
    change no digest."""
    ta = read_timing(DATA / "placeholder_timing_a.json", allow_placeholder=True)
    tb = read_timing(DATA / "placeholder_timing_b.json", allow_placeholder=True)
    from polypanda.environments.cell_scheduler import scenario
    for s in sets.load("dev")["shifts"][:5]:
        for name in ("s45", "v43"):
            sc = scenario(name, s["n_modules"])
            a, b = Shift(sc, ta, s["shift_seed"]), Shift(sc, tb, s["shift_seed"])
            assert a.fam == b.fam and a.noise == b.noise and a.uff == b.uff
            assert a.nominal == b.nominal
    # the stretch blocks are training's draw from the shift's seed (no timing in it)
    for s in sets.load("stretch")["shifts"][:40]:
        _, blk = episode_disturbance(s["shift_seed"], s["n_modules"], share=0.2)
        assert (blk.as_dict() if blk else None) == s["block"]


def test_an_edited_set_is_refused(tmp_path):
    import json
    d = json.loads(sets.path_of("dev").read_text())
    d["shifts"][0]["n_modules"] = 31
    p = tmp_path / "dev.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="digest"):
        sets.load("dev", p)
