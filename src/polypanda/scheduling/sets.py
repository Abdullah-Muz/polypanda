"""v4.3 phase 1: the cell model's shift sets (docs/v4_3_plan.md section 7.1; sizes approved by
the user 2026-12-10, section 13).

A model shift is fixed by its **shift seed** and its **length**: every draw of a shift
(`scheduling/cell.Shift`: families, test-time deviations, the modules' badness, camera rejects
and false-fail draws, the robot's time quantiles) comes from ``default_rng([seed, 4300])``, in
an order that does not depend on the cell; a cell's Timing only maps those draws onto times and
outcomes (common random numbers). So a set is a list of seeds and lengths (and, for the stretch
set, blocks), **independent of the Timing files**, and can be drawn and its digest committed
before the v4.2 cell lock exists. The cell (its Timing), the scenario (S-45, S-v43) and the
false-fail rate are applied when a set is run, the same for every policy.

- **dev**: 500 shifts per length (30, 40 modules), seeds 2,100,000+ (30) and 2,110,000+ (40),
  no blocks: the rounds, the baselines and the bar (decision 4);
- **final**: 2,000 shifts per length (30, 40), seeds 2,200,000+ and 2,210,000+, no blocks:
  **run once, after the scheduler lock**;
- **stretch**: 200 shifts of 120 modules, seeds 2,300,000+, a tester blocked part way in a share
  0.2 of them: reported, no bar (the sensitivity settings, and the blocks).

Dev and final run each cell's real timing unchanged (2026-12-10); the stretch set's blocks are
drawn as training's (`disturb.draw_block`, from the shift's seed) with no timing perturbation.

Other streams: training draws from 1,000,000-1,999,999 (`TRAINING_SEEDS`); validation during
training from 2,000,000-2,099,999 (`VALIDATION_SEEDS`). None reuses the headroom check's seeds
(0-49, 5000-5019, 6000-6007) or the feasibility prototype's (910001-910020, 920001-920050), and
none is a physics seed (those are a different stream: `TestCell` shifts).

**Final and stretch are held out:** the env refuses their seeds unless asked with
`held_out=True` (`held_out_problems`); nothing is run on them before the scheduler lock.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from polypanda.scheduling.disturb import BLOCK_SHARE, DISTURB_STREAM, draw_block, scales

ROOT = Path(__file__).resolve().parents[3]
VERSION = "v1"
TRAINING_SEEDS = (1_000_000, 2_000_000)        # half-open
VALIDATION_SEEDS = (2_000_000, 2_100_000)
LENGTH_OFFSET = 10_000                          # each length's seeds start this far apart
SETS = {
    "dev": {"first_seed": 2_100_000, "lengths": {30: 500, 40: 500}, "block_share": 0.0},
    "final": {"first_seed": 2_200_000, "lengths": {30: 2000, 40: 2000}, "block_share": 0.0},
    "stretch": {"first_seed": 2_300_000, "lengths": {120: 200}, "block_share": BLOCK_SHARE},
}
HELD_OUT = ("final", "stretch")
USED_ELSEWHERE = {"headroom check": [(0, 50), (5000, 5020), (6000, 6008)],
                  "feasibility prototype": [(910001, 910021), (920001, 920051)]}


def path_of(name: str) -> Path:
    return ROOT / "eval_sets" / f"scheduler_{name}_{VERSION}.json"


def seed_ranges(name: str) -> dict[int, tuple[int, int]]:
    """Per length, the set's seeds (half-open)."""
    spec = SETS[name]
    out = {}
    for i, (n, count) in enumerate(spec["lengths"].items()):
        first = spec["first_seed"] + i * LENGTH_OFFSET
        out[n] = (first, first + count)
    return out


def draw(name: str) -> list[dict]:
    """The set's shifts: {"shift_seed", "n_modules", "block"} (the block: None, or the stretch
    set's {"tester", "after"}, drawn from the shift's seed as training draws its blocks)."""
    spec = SETS[name]
    out = []
    for n, (a, b) in seed_ranges(name).items():
        for s in range(a, b):
            block = None
            if spec["block_share"] > 0:
                rng = np.random.default_rng([s, DISTURB_STREAM])
                scales(rng)                       # (as training: the factors' draws first)
                blk = draw_block(rng, n, spec["block_share"])
                block = blk.as_dict() if blk else None
            out.append({"shift_seed": s, "n_modules": n, "block": block})
    return out


def digest_of(shifts: list[dict]) -> str:
    return hashlib.sha256(json.dumps(shifts, sort_keys=True).encode()).hexdigest()[:12]


def build(name: str) -> dict:
    shifts = draw(name)
    spec = SETS[name]
    return {"name": f"scheduler_{name}_{VERSION}", "set": name, "n": len(shifts),
            "lengths": {str(n): c for n, c in spec["lengths"].items()},
            "seed_ranges": {str(n): list(r) for n, r in seed_ranges(name).items()},
            "block_share": spec["block_share"],
            "blocked_shifts": sum(s["block"] is not None for s in shifts),
            "held_out": name in HELD_OUT,
            "about": ("v4.3 cell-model shifts (docs/v4_3_plan.md 7.1, 13): seeds and lengths "
                      "only; the cell, the scenario and the false-fail rate are applied when "
                      "the set is run" + ("; HELD OUT: run once, after the scheduler lock"
                                          if name in HELD_OUT else "")),
            "digest": digest_of(shifts), "shifts": shifts}


def load(name: str, path: Path | None = None) -> dict:
    """A committed set, its digest checked."""
    d = json.loads(Path(path or path_of(name)).read_text())
    if digest_of(d["shifts"]) != d["digest"]:
        raise ValueError(f"{path or path_of(name)}: digest mismatch (edited or corrupted)")
    return d


def held_out_problems(seeds) -> list[str]:
    """Seeds of the held-out sets (final, stretch): refused unless asked for."""
    out = []
    for s in seeds:
        for name in HELD_OUT:
            for a, b in seed_ranges(name).values():
                if a <= s < b:
                    out.append(f"shift seed {s} is the {name} set's: held out (held_out=True "
                               "only after the scheduler lock)")
    return out
