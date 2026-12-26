"""The next version's seeds (its pre-registration, section 8): the evaluation sets' seeds, the
reset-seed blocks of the checks and of the new place's training hand-offs, and one guard, `check`.

A presentation's noise seed is its unload's reset seed plus PRESENT_OFFSET. On 2026-12-26 neither
the blocks here nor the same blocks plus the offset were used in the code, configs, docs or tests
of any of the 271 branch refs (JSON not searched; two hits, a process number and a test's sample
text). `scripts/draw_nv_sets.py search` repeats that search; run it just before the draw."""

from __future__ import annotations

from collections.abc import Iterable

from polypanda.evaluation import v44_seeds

SET_SEEDS: dict[tuple[str, int | str], int] = {
    ("unload", 1): 20261300, ("unload", 2): 20261301,
    ("place_normal", "v42"): 20261302, ("place_normal", 1): 20261303,
    ("place_normal", 2): 20261304,
    ("place_corners", "v42"): 20261305, ("place_corners", 1): 20261306,
    ("place_corners", 2): 20261307,
    ("chain", 1): 20261308,
}

# reset seeds, (first, last), inclusive
CONTINUE = {("unload", 1): (812000, 812199), ("unload", 2): (812200, 812399),
            ("place", 1): (812400, 812599), ("place", 2): (812600, 812799)}
STEP5 = {s: (813000 + 300 * s, 813299 + 300 * s) for s in (0, 1, 2)}
PLACE_POOL = (820000, 829999)
# inside PLACE_POOL (scripts/make_nv_place_pool.py): the unload's roll-outs by training seed, and
# the seed the scripted half is drawn with
POOL_ROLLOUTS = {s: (820000 + 1000 * s, 820999 + 1000 * s) for s in (0, 1, 2)}
POOL_SCRIPTED = 829000

PRESENT_OFFSET = 500_000
REHEARSAL = (990000, 999999)               # throwaway seeds: never a reading's


def present_seed(reset_seed: int) -> int:
    """The presentation's noise seed after the unload reset with `reset_seed`."""
    return int(reset_seed) + PRESENT_OFFSET


def check(seeds: Iterable[int], own: tuple[int, int]) -> None:
    """ValueError if a seed lies outside `own` (first, last), or in a range v4.4's v44_seeds
    reserves."""
    lo, hi = int(own[0]), int(own[1])
    for s in seeds:
        if not lo <= int(s) <= hi:
            raise ValueError(f"seed {s} is outside {lo}-{hi}")
        why = v44_seeds.reserved_by(int(s))
        if why is not None:
            raise ValueError(f"seed {s} is reserved: {why}")
