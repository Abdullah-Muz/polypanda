"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): the seed ranges the v4.4
pre-registration reserves (docs/v4_4_preregistration.md section 6, the text at HEAD; written
against the CANDIDATE at 229fd43, revision 2, and first the DRAFT at 7c9c485), and earlier
releases' ranges it names, so that a tool refuses any of them except its own sub-range. A "N+"
range of the text is taken as N to N + 9999.

Section 6's named reset-seed sub-ranges of 780000-780999 (revision 2) are separate entries below,
each with a constant a tool passes as its `own`; the gaps the text leaves unassigned stay
reserved ("v4.4 unassigned"), so nothing spends them without a change here."""

from __future__ import annotations

from collections.abc import Iterable

# section 6, revision 2: the named sub-ranges (inclusive)
BIAS_CHECK = (780000, 780199)            # section 2: 20 a check, at most 9 rechecks
TOLERANCE_RESETS = (780200, 780259)      # section 8: the presentation-tolerance reading's resets
PILOT_PRESENT = (780300, 780429)         # section 4: unload v2 round 1's pilot, item 5's
#                                          presentation noise seeds (probe A's 100, then B's 30)
TOLERANCE_PRESENT = (780430, 780489)     # section 8: the tolerance reading's presentation noise
#                                          seeds (one an episode, the same across its shifts)
G_SWEEP = (780500, 780599)               # section 4 item 1: G's sweep, 100 training-stream resets
PROBE_A = (780600, 780699)               # section 4: unload v2 round 1's pilot, probe A's resets
PROBE_B = (780700, 780729)               # section 4: probe B's resets (the drawer TB)
R1_REGRIP = (781000, 781019)             # held for R1's re-grip timing (not used)
PLACE_PILOT = (782000, 782149)           # section 3: item 2 782000-782099, the corner -782149
PLACE_PILOT_PROBES = (782150, 782299)    # section 3: the flipped and other bin, the 100 fresh
PLACE_LATER_PILOTS = (782400, 782999)    # section 3: a later round's pilot
UNLOAD_ROUND2 = (783000, 789999)         # section 4: unload round 2's pilot and probes
POOL_STREAMS = (790000, 799999)          # section 3: the pool's builder and its streams

# (first, last, what), inclusive
RESERVED: tuple[tuple[int, int, str], ...] = (
    (20261200, 20261299, "v4.x evaluation-set seeds (v4.4: 20261290-20261299)"),
    (700000, 709999, "v4.2 probe streams"),
    (730000, 739999, "v4.2 probe streams"),
    (740000, 749999, "v4.2 probe streams"),
    (760000, 769999, "ur2_diag.py's streams"),
    (770000, 770000, "reserved"),
    (*BIAS_CHECK, "v4.4 bias check"),
    (*TOLERANCE_RESETS, "v4.4 presentation-tolerance reading: reset seeds"),
    (780260, 780299, "v4.4 unassigned"),
    (*PILOT_PRESENT, "v4.4 unload v2 round-1 pilot: presentation noise seeds"),
    (*TOLERANCE_PRESENT, "v4.4 presentation-tolerance reading: presentation noise seeds"),
    (780490, 780499, "v4.4 unassigned"),
    (*G_SWEEP, "v4.4 unload v2 round 1: G's sweep"),
    (*PROBE_A, "v4.4 unload v2 round-1 pilot: probe A reset seeds"),
    (*PROBE_B, "v4.4 unload v2 round-1 pilot: probe B reset seeds"),
    (780730, 780999, "v4.4 unassigned"),
    (*R1_REGRIP, "v4.4 R1 re-grip time"),
    (781020, 781999, "v4.4 unassigned"),
    (*PLACE_PILOT, "v4.4 place v2 pilot"),
    (*PLACE_PILOT_PROBES, "v4.4 place v2 pilot probes"),
    (782300, 782399, "v4.4 unassigned"),
    (*PLACE_LATER_PILOTS, "v4.4 place v2 later pilots"),
    (*UNLOAD_ROUND2, "v4.4 unload round-2 pilot and probe streams"),
    (*POOL_STREAMS, "v4.4 pool streams"),
    (1, 3, "v4.2 development shifts (the svf check's)"),
    (4, 99, "v4.2 development shifts"),
    (100, 119, "v4.3 development shifts"),
    (200, 219, "v4.4 development shifts"),
    (1001, 1006, "v4.1 final shifts"),
    (2001, 2006, "v4.2 final shifts"),
    (3001, 3006, "v4.3 final shifts"),
    (4001, 4006, "v4.4 final shifts"),
)


def reserved_by(seed: int) -> str | None:
    """What reserves `seed`, or None."""
    for lo, hi, what in RESERVED:
        if lo <= seed <= hi:
            return f"{what} ({lo}-{hi})"
    return None


def check_seeds(seeds: Iterable[int], own: tuple[int, int] | None = None) -> None:
    """ValueError if any seed is reserved, unless it lies in the caller's own sub-range `own`.
    `own` must be one of the named sub-ranges (or lie inside one): a tool cannot claim a range
    that spans two of them or reaches into an earlier release's."""
    if own is not None and not _inside_one(own):
        raise ValueError(f"own range {own[0]}-{own[1]} is not inside one named v4.4 sub-range")
    for s in seeds:
        s = int(s)
        if own is not None and own[0] <= s <= own[1]:
            continue
        why = reserved_by(s)
        if why is not None:
            raise ValueError(f"seed {s} is reserved: {why}")


def _inside_one(own: tuple[int, int]) -> bool:
    lo, hi = int(own[0]), int(own[1])
    return lo <= hi and any(a <= lo and hi <= b and what.startswith("v4.4")
                            and "unassigned" not in what for a, b, what in RESERVED)
