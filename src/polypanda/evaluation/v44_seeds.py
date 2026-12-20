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
# §17 B8 (decided by the user on 2026-12-19): unload v2 round 3's pilot and probes take the next
# free block of the reserved range, the unassigned 780730-780999 (270 seeds: first fit for round
# 1's layout of 260, after round 1's probes; no literal use outside v4.4's own files on any local
# branch, regrep 2026-12-19). The template configs/cell_unload_v2_r3_pilot_gate_TEMPLATE.yaml lays
# it out as round 1's: resets A 780730-780829, B 780830-780859; presentations A 780860-780959, B
# 780960-780989 (780990-780999 spare); the committed gate decides (v44_gates.LATER_PILOT_SEEDS).
UNLOAD_ROUND3 = (780730, 780999)
R1_REGRIP = (781000, 781019)             # held for R1's re-grip timing (not used)
PLACE_PILOT = (782000, 782149)           # section 3: item 2 782000-782099, the corner -782149
PLACE_PILOT_PROBES = (782150, 782299)    # section 3: the flipped and other bin, the 100 fresh
PLACE_LATER_PILOTS = (782400, 782999)    # section 3: a later round's pilot (the two below)
# section 3: "a later round's pilot takes fresh reset seeds from 782400-782999, committed with its
# configs" (tools5): round 2's 782400-782699, round 3's 782700-782999, each laid out as round 1's
# (PLACE_PILOT_LAYOUT from the round's first seed: 782000 for round 1)
PLACE_R2_PILOT = (782400, 782699)
PLACE_R3_PILOT = (782700, 782999)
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
    (*UNLOAD_ROUND3, "v4.4 unload round-3 pilot and probe streams (§17 B8)"),
    (*R1_REGRIP, "v4.4 R1 re-grip time"),
    (781020, 781999, "v4.4 unassigned"),
    (*PLACE_PILOT, "v4.4 place v2 pilot"),
    (*PLACE_PILOT_PROBES, "v4.4 place v2 pilot probes"),
    (782300, 782399, "v4.4 unassigned"),
    (*PLACE_R2_PILOT, "v4.4 place v2 round-2 pilot and probes"),
    (*PLACE_R3_PILOT, "v4.4 place v2 round-3 pilot and probes"),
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


# A place v2 pilot's reset seeds, by probe: (offset from the round's first seed, episodes). Round
# 1's as section 3 assigns them (item 2 782000-782099, the corner 782100-782149, the flipped and
# the other bin 782150-782173, the 100 fresh 782200-782299); a later round's the same layout on its
# own range (fresh seeds, section 3).
PLACE_PILOT_LAYOUT = {"low_z": (0, 100), "corner": (100, 50), "flipped": (150, 24),
                      "fresh": (200, 100)}
PLACE_PILOT_FIRST = {1: PLACE_PILOT[0], 2: PLACE_R2_PILOT[0], 3: PLACE_R3_PILOT[0]}
PLACE_PILOT_RANGES = {1: (PLACE_PILOT[0], PLACE_PILOT_PROBES[1]), 2: PLACE_R2_PILOT,
                      3: PLACE_R3_PILOT}


def place_pilot_seeds(rnd: int) -> dict[str, tuple[int, int]]:
    """Place v2 round `rnd`'s pilot probes' reset seeds {probe: (first, last)}, inclusive."""
    first = PLACE_PILOT_FIRST[int(rnd)]
    return {k: (first + off, first + off + n - 1) for k, (off, n) in PLACE_PILOT_LAYOUT.items()}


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
