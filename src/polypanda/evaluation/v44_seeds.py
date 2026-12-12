"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): the seed ranges the v4.4 draft
pre-registration reserves (docs/v4_4_preregistration_DRAFT.md section 6, v44-candidates 7c9c485),
and earlier releases' ranges it names, so that a tool refuses any of them except its own
sub-range. A "N+" range of the draft is taken as N to N + 9999."""

from __future__ import annotations

from collections.abc import Iterable

# (first, last, what), inclusive
RESERVED: tuple[tuple[int, int, str], ...] = (
    (20261200, 20261299, "v4.x evaluation-set seeds (v4.4: 20261290-20261299)"),
    (700000, 709999, "v4.2 probe streams"),
    (730000, 739999, "v4.2 probe streams"),
    (740000, 749999, "v4.2 probe streams"),
    (760000, 769999, "ur2_diag.py's streams"),
    (770000, 770000, "reserved"),
    (780000, 780199, "v4.4 bias check"),
    (780200, 780999, "v4.4 probe streams"),
    (781000, 781019, "v4.4 R1 re-grip time"),
    (781020, 781999, "v4.4 probe streams"),
    (782000, 782149, "v4.4 place v2 pilot"),
    (782150, 782999, "v4.4 probe streams"),
    (783000, 789999, "v4.4 unload round-2 pilot and probe streams"),
    (790000, 799999, "v4.4 pool streams"),
    (4, 99, "v4.2 development shifts"),
    (100, 119, "v4.3 development shifts"),
    (200, 219, "v4.4 development shifts"),
    (2001, 2006, "v4.2 final shifts"),
    (3001, 3006, "v4.3 final shifts"),
    (4001, 4006, "v4.4 final shifts"),
)
BIAS_CHECK = (780000, 780199)
POOL_STREAMS = (790000, 799999)


def reserved_by(seed: int) -> str | None:
    """What reserves `seed`, or None."""
    for lo, hi, what in RESERVED:
        if lo <= seed <= hi:
            return f"{what} ({lo}-{hi})"
    return None


def check_seeds(seeds: Iterable[int], own: tuple[int, int] | None = None) -> None:
    """ValueError if any seed is reserved, unless it lies in the caller's own sub-range `own`."""
    for s in seeds:
        s = int(s)
        if own is not None and own[0] <= s <= own[1]:
            continue
        why = reserved_by(s)
        if why is not None:
            raise ValueError(f"seed {s} is reserved: {why}")
