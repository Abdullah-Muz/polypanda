"""v4.3: the training-only disturbances of the cell model (docs/v4_3_plan.md decision 8 and the
user's approvals of 2026-12-10, section 13).

**Timing randomisation** (`perturb`): each training shift runs on its cell's Timing with every
robot time scaled by a factor drawn for that shift, uniform in [1 - spread, 1 + spread]
(spread 0.10, "±10 % per shift"): one factor per tester for everything done at it (the door's
opening, the load phase, the close with its latch offset, the unload, the trip to the camera),
one for the drives, one for the fetches off the conveyor, one for the sorts. The controller's
*believed* times (the expected visit times in the observation) stay the cell's own fit: the
scheduler is trained for a cell whose real times are a little off its logged means (G5).

**A blocked tester** (`Block`, `DisturbedCell`): in a share of the training shifts (0.2, as
often as v4.1's final shifts lost a tester), one tester, drawn uniformly, is taken out of the
shift part way through, as the physics controller drops a tester whose door fails twice
(`TestCellController.blocked`, G4): from the first decision after `after` modules have been
taken off the conveyor (drawn uniformly over the middle 60 % of the shift), the tester has no
work, is masked, and shows its blocked flag; a module in it then is lost (not judged, as in the
physics cell, where it stays behind the failed door).
(Noted 2026-12-19: v4.1's lost testers, in 4 of its 18 learned final shifts, were each lost to a
second door attempt that the controller started against a latch it never released (F1 of the
v4.2 cell's bug hunt), so "as often as v4.1's final shifts lost a tester" overstates how often
the door itself fails. The share stays 0.2, a robustness setting for training and the stretch
set: docs/v4_3_plan.md section 13, 2026-12-19.)

**Only for training.** The development and final sets run each cell's real timing unchanged and
no blocks; the stretch set adds blocked-tester shifts (no perturbation) as a robustness reading
with no bar (2026-12-10). `episode_disturbance` draws both from the shift's own seed, so a
training shift is a function of its seed and the config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from polypanda.scheduling.cell import Cell, Shift
from polypanda.scheduling.timing import TESTERS, Timing

SPREAD = 0.10              # decision 8: each cell's times perturbed ±10 % per shift
BLOCK_SHARE = 0.2          # 2026-12-10: the share of training shifts with a blocked tester
BLOCK_WINDOW = (0.2, 0.8)  # the block comes after this share of the shift's modules were taken
DISTURB_STREAM = 4301      # default_rng([shift seed, DISTURB_STREAM]): the shift's disturbances


@dataclass(frozen=True)
class Block:
    """Tester `tester` (0 A, 1 B, 2 C) is blocked from the first decision after `after` modules
    have been taken off the conveyor."""
    tester: int
    after: int

    def as_dict(self) -> dict:
        return {"tester": self.tester, "after": self.after}


def block_of(spec) -> Block | None:
    """A Block from None, a Block, a dict {"tester", "after"} or a pair."""
    if spec is None or isinstance(spec, Block):
        return spec
    if isinstance(spec, dict):
        return Block(int(spec["tester"]), int(spec["after"]))
    k, after = spec
    return Block(int(k), int(after))


def draw_block(rng: np.random.Generator, n: int, share: float = BLOCK_SHARE) -> Block | None:
    """With probability `share`, a block of a uniformly drawn tester after a number of modules
    drawn uniformly in BLOCK_WINDOW of the shift's `n` (three draws, always made)."""
    u, k, w = rng.random(), int(rng.integers(3)), rng.random()
    lo, hi = math.ceil(BLOCK_WINDOW[0] * n), max(math.ceil(BLOCK_WINDOW[0] * n),
                                                 math.floor(BLOCK_WINDOW[1] * n))
    after = lo + min(int(w * (hi - lo + 1)), hi - lo)
    return Block(k, after) if u < share else None


def scales(rng: np.random.Generator, spread: float = SPREAD) -> dict[str, float]:
    """One factor per group (see the module doc), uniform in [1 - spread, 1 + spread]."""
    keys = (*TESTERS, "drive", "fetch", "sort")
    f = rng.uniform(1.0 - spread, 1.0 + spread, len(keys))
    return {k: float(x) for k, x in zip(keys, f, strict=True)}


def perturb(tm: Timing, factors: dict[str, float]) -> Timing:
    """A copy of `tm` with its robot times scaled by `factors` (`scales`). The modules' shares
    (bad, rejected by the camera) and whether a load seats are unchanged."""
    def per_tester(d: dict, f) -> dict:
        return {k: f(v, factors[k]) for k, v in d.items()}

    return Timing(
        name=f"{tm.name} (perturbed)",
        open=per_tester(tm.open, lambda xs, s: [x * s for x in xs]),
        close=per_tester(tm.close, lambda xs, s: [[d * s, off * s] for d, off in xs]),
        load=per_tester(tm.load, lambda xs, s: [[d * s, seated] for d, seated in xs]),
        unload=per_tester(tm.unload, lambda x, s: x * s),
        vision=per_tester(tm.vision, lambda x, s: x * s),
        sort={k: v * factors["sort"] for k, v in tm.sort.items()},
        fetch={k: v * factors["fetch"] for k, v in tm.fetch.items()},
        drive={a: {b: v * factors["drive"] for b, v in row.items()}
               for a, row in tm.drive.items()},
        p_bad=tm.p_bad, p_vision_reject=tm.p_vision_reject,
        observed={"perturbed_from": tm.name, "factors": factors},
        estimated=list(tm.estimated))


def episode_disturbance(shift_seed: int, n: int, spread: float = SPREAD,
                        share: float = BLOCK_SHARE) -> tuple[dict[str, float] | None,
                                                             Block | None]:
    """The shift's timing factors (None: spread 0) and block (None: none), from its seed."""
    rng = np.random.default_rng([shift_seed, DISTURB_STREAM])
    f = scales(rng, spread)                  # (always drawn: the block's draws come after)
    b = draw_block(rng, n, share)
    return (f if spread > 0 else None), b


class DisturbedCell(Cell):
    """The cell model with a tester blocked part way through (`block`; None: as `Cell`)."""

    __slots__ = ("block", "blocked", "lost")

    def __init__(self, sh: Shift, block: Block | None = None, trace: bool = False) -> None:
        super().__init__(sh, trace)
        self.block, self.blocked, self.lost = block_of(block), -1, 0
        self._check()

    def _check(self) -> None:
        b = self.block
        if b is None or self.blocked >= 0 or self.conv < b.after:
            return
        k = self.blocked = b.tester
        m = self.mod[k]
        if m >= 0:                              # behind the failed door: never judged
            self.lost += 1
            self.done_with[m] = True
            self.mod[k] = -1
        if self.trace is not None:
            self.trace.append(("blocked", k, round(self.t, 2)))

    # --- what a policy may ask: a blocked tester has no work -----------------------------------
    def eligible(self, k: int) -> list[int]:
        return [] if k == self.blocked else super().eligible(k)

    def needs(self, k: int) -> bool:
        return k != self.blocked and super().needs(k)

    def has_work(self, k: int) -> bool:
        return k != self.blocked and super().has_work(k)

    # --- moving the cell on -------------------------------------------------------------------
    def serve(self, k: int, src: int) -> None:
        if k == self.blocked:
            raise ValueError(f"tester {TESTERS[k]} is blocked")
        super().serve(k, src)
        self._check()

    def wait_any(self, k: int) -> None:
        super().wait_any(k)
        self._check()

    def copy(self, sh: Shift | None = None) -> DisturbedCell:
        base = Cell.copy(self, sh)
        c = DisturbedCell.__new__(DisturbedCell)
        for s in Cell.__slots__:
            setattr(c, s, getattr(base, s))
        c.block, c.blocked, c.lost = self.block, self.blocked, self.lost
        return c

    def kpis(self) -> dict:
        out = super().kpis()
        out["blocked"] = TESTERS[self.blocked] if self.blocked >= 0 else None
        out["lost"] = self.lost
        return out
