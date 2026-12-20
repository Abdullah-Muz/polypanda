"""v4.4 seeds (polypanda.evaluation.v44_seeds): section 6's named sub-ranges (revision 2), each
accepted as its own tool's range and refused to every other tool; earlier releases' and banned
seeds refused."""

from __future__ import annotations

import pytest

from polypanda.evaluation import v44_seeds as s

NAMED = {
    "TOLERANCE_RESETS": (780200, 780259),
    "TOLERANCE_PRESENT": (780430, 780489),
    "PILOT_PRESENT": (780300, 780429),
    "G_SWEEP": (780500, 780599),
    "PROBE_A": (780600, 780699),
    "PROBE_B": (780700, 780729),
    "BIAS_CHECK": (780000, 780199),
    "POOL_STREAMS": (790000, 799999),
    "UNLOAD_ROUND3": (780730, 780999),          # §17 B8 (decided by the user on 2026-12-19)
}
BANNED = [1, 2, 3, 7, 99, 1001, 1006, 2001, 2006, 3001, 3006, 4001, 100, 119, 200, 219,
          730000, 730099, 739999, 740000, 740029, 749999, 700000, 760000, 20261290, 20261299]


def test_section_6s_named_sub_ranges():
    for name, rng in NAMED.items():
        assert getattr(s, name) == rng, name


@pytest.mark.parametrize("name", sorted(NAMED))
def test_a_tool_may_spend_its_own_range_whole(name):
    lo, hi = NAMED[name]
    s.check_seeds(range(lo, hi + 1), own=(lo, hi))
    s.check_seeds([lo, hi], own=(lo, hi))
    with pytest.raises(ValueError, match="reserved"):
        s.check_seeds([lo])                             # nobody else's
    for other, (a, b) in NAMED.items():
        if other != name:
            with pytest.raises(ValueError, match="reserved"):
                s.check_seeds([a, b], own=(lo, hi))


def test_a_share_inside_a_named_range():
    s.check_seeds(range(780300, 780400), own=(780300, 780399))   # probe A's presentation share
    s.check_seeds(range(780400, 780430), own=(780400, 780429))   # probe B's


def test_own_must_lie_inside_one_named_range():
    for own in ((780200, 780300), (780250, 780260), (780590, 780610), (730000, 730099),
                (551000, 551010), (780260, 780299), (781020, 781999), (780700, 780740),
                (4, 99)):
        with pytest.raises(ValueError, match="own range"):
            s.check_seeds([own[0]], own=own)


def test_the_unassigned_gaps_stay_reserved():
    for seed in (780260, 780299, 780490, 780499, 781020, 781999, 782300, 782399):
        assert "unassigned" in s.reserved_by(seed), seed
    # §17 B8: 780730-780999, unassigned before, is unload v2 round 3's
    for seed in (780730, 780999):
        assert s.reserved_by(seed).startswith("v4.4 unload round-3"), seed


@pytest.mark.parametrize("seed", BANNED)
def test_earlier_releases_and_banned_seeds_are_refused(seed):
    assert s.reserved_by(seed) is not None
    with pytest.raises(ValueError, match="reserved"):
        s.check_seeds([seed])
    for own in NAMED.values():
        with pytest.raises(ValueError, match="reserved"):
            s.check_seeds([seed], own=own)


def test_780000_to_799999_is_all_v44s_and_nothing_overlaps():
    spans = sorted((lo, hi) for lo, hi, _ in s.RESERVED)
    for (a, b), (c, d) in zip(spans, spans[1:], strict=False):
        assert b < c, ((a, b), (c, d))
    for seed in range(780000, 800000, 7):
        assert s.reserved_by(seed).startswith("v4.4"), seed


def test_throwaway_seeds_stay_free():
    for seed in (551000, 553000, 556000, 556999, 0, 120, 999, 1007, 2000, 5000):
        assert s.reserved_by(seed) is None, seed
    s.check_seeds(range(551000, 551100))
