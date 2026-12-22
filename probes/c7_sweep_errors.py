"""v4.2 cell, check 7: the sweep's episodes (probes/c7_place_pocket4.py sweep) by their actual
in-hand belief error (each hand-off's own, truth minus belief in the TCP frame, plus the module's
move in the hand): success per error bin along the TCP's x, per actor.

  uv run python probes/c7_sweep_errors.py results/v4/v42_cell/check7/sweep_*.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c7_place_pocket4 as c7  # noqa: E402


def main() -> None:
    files = [Path(f) for f in sys.argv[1:]]
    data = [json.loads(f.read_text()) for f in files]
    env, _ = c7.make(0)
    base: dict[int, float] = {}
    hs = {int(h["i"]): h for h in env.pool}
    for d in data:
        for r in d["rows"]:
            for e in r["episodes"]:
                i = e["handoff"]
                if i not in base:
                    ep = {"target": {"where": "pass_tray", "pocket": d["pocket"]},
                          "neighbours": [{"pocket": j, "offset": [0.0, 0.0], "yaw": 0.0,
                                          "quarter": 0} for j in range(d["pocket"])],
                          "tray": {"offset": [0.0, 0.0], "turn": 0.0}, "handoff": hs[i]}
                    base[i] = c7.belief_error_mm(env, ep)[0]
    env.close()
    print("the hand-offs' own errors (truth - belief, TCP x, mm):",
          {i: base[i] for i in sorted(base)})
    bins = defaultdict(lambda: [0, 0])
    edges = [-6, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 6]
    for d in data:
        for r in d["rows"]:
            for e in r["episodes"]:
                err = base[e["handoff"]] + r["error_mm"]
                k = int(np.searchsorted(edges, err))
                b = bins[(r["actor"], k)]
                b[0] += bool(e["success"])
                b[1] += 1
    actors = sorted({a for a, _ in bins})
    print("| error (mm) | " + " | ".join(actors) + " |")
    print("|---|" + "---|" * len(actors))
    for k in range(1, len(edges)):
        cells = []
        for a in actors:
            s, n = bins.get((a, k), [0, 0])
            cells.append(f"{s}/{n}" if n else "-")
        if any(c != "-" for c in cells):
            print(f"| {edges[k - 1]} to {edges[k]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
