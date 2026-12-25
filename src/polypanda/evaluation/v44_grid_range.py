"""v4.4 orchestration (NOT pre-registered): the off-centre grid inside place v2's pool belief range.

`docs/v4_4_preregistration.md` section 6's `place_offcentre_dev_v1` row (the whole review of
2026-12-19, patch 0002, item 9, for the user to confirm): the grid's cells lie "inside the pool's
range (each cell's x and z within place v2's pool belief range, C2's clip range, section 2;
checked when the set is drawn, and if any cell lies outside it nothing is drawn and the user
decides)". `place_offcentre_final_v1` is "the same".

Before this module `v44_sets.draw_offcentre_set` checked the cells only against the pool's
*bounds* (realized, x -5..+5, z -7..+22 mm), never against the range of the beliefs the pool
holds, which is what C2 clips place v2's input to (section 2; `cell_actors.place_clamp_range`,
axis 0 for x, axis 2 for z, read from the pool file itself). A grid episode is told model I's
belief, the cell itself (y 0), so a cell outside that range would be clipped silently and "PV2 is
in distribution" would be false for it.

The pool is place v2's training pool, `place_v2_round.POOL`
(data/handoff/cell_place_v2_handoffs_train_v1.json, built by scripts/make_place_v2_pool.py and
committed with its digest before the pilot; the ledger's `drawn` milestone holds the sets and the
pool together), read at the checkout the set is drawn from. The real draw needs it: without it
nothing is drawn. A rehearsal checks it when it exists and otherwise records that it was not
checked. `draw_offcentre_set` calls `check_grid` before it draws anything (a one-line hook;
v44_sets is also edited on v44-tools10, so the rule lives here).

Inside means lo <= v <= hi on each axis, in mm, as C2's `np.clip` leaves a value unchanged; a
tolerance of 1e-6 mm (1 nm) absorbs the m-to-mm float conversion only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOL_MM = 1e-6
RULE = ("docs/v4_4_preregistration.md section 6 (0002): each grid cell's x and z within place "
        "v2's pool belief range (C2's clip range, section 2), checked when the set is drawn; if "
        "any cell lies outside it nothing is drawn and the user decides")


def pool_path(root: Path | None = None) -> Path:
    from polypanda.training.place_v2_round import POOL
    return Path(root or ROOT) / POOL


def belief_range_mm(handoffs: list[dict]) -> dict[str, tuple[float, float]]:
    """{"x": (min, max), "z": (min, max)} in mm of the pool's `belief_offset` (m; axis 0 along
    the pads, axis 2 along the fingers), as cell_actors.place_clamp_range reads them."""
    if not handoffs:
        raise ValueError("place v2's pool holds no hand-offs: no belief range to check the grid "
                         "against")
    out = {}
    for name, axis in (("x", 0), ("z", 2)):
        v = [1000.0 * float(h["belief_offset"][axis]) for h in handoffs]
        out[name] = (min(v), max(v))
    return out


def outside(cells, rng: dict[str, tuple[float, float]], tol: float = TOL_MM) -> list[dict]:
    """The grid cells ((z, x) mm, as v44_sets.grid_cells gives them) outside `rng` on either
    axis, each once, in the grid's order, with the axis or axes that fail."""
    seen, out = set(), []
    for z, x in cells:
        if (z, x) in seen:
            continue
        seen.add((z, x))
        bad = [ax for ax, v in (("x", float(x)), ("z", float(z)))
               if not rng[ax][0] - tol <= v <= rng[ax][1] + tol]
        if bad:
            out.append({"cell_mm": {"z": z, "x": x}, "axes": bad})
    return out


def check_grid(cells, rehearsal: bool, root: Path | None = None) -> dict:
    """The grid against place v2's pool belief range, before anything is drawn: the record for
    the set's header, or ValueError (nothing drawn; the user decides) when a cell lies outside,
    or when the real draw finds no pool."""
    import json
    p = pool_path(root)
    if not p.is_file():
        if rehearsal:
            return {"rule": RULE, "checked": False,
                    "why": f"a rehearsal: no {p.name} at {p.parent} (checked on the real draw)"}
        raise ValueError(f"no place v2 pool at {p}: the off-centre grid is checked against its "
                         "belief range before the set is drawn (section 6); build and commit the "
                         "pool first")
    raw = p.read_bytes()
    data = json.loads(raw)
    hs = data["handoffs"] if isinstance(data, dict) else data
    rng = belief_range_mm(hs)
    bad = outside(cells, rng)
    rec = {"rule": RULE, "checked": True, "pool": str(p.relative_to(Path(root or ROOT))),
           "pool_sha256": hashlib.sha256(raw).hexdigest()[:16],
           "pool_digest": data.get("digest") if isinstance(data, dict) else None,
           "belief_range_mm": {k: [round(a, 4), round(b, 4)] for k, (a, b) in rng.items()},
           "cells": len({(float(z), float(x)) for z, x in cells}), "outside": bad}
    if bad:
        shown = ", ".join(f"z {c['cell_mm']['z']} x {c['cell_mm']['x']} ({'+'.join(c['axes'])})"
                          for c in bad)
        raise ValueError(f"grid cell(s) outside place v2's pool belief range x "
                         f"{rec['belief_range_mm']['x']} z {rec['belief_range_mm']['z']} mm: "
                         f"{shown}. Nothing is drawn; the user decides (section 6)")
    return rec
