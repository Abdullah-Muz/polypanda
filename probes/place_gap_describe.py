"""v4.2 cell, the place-gap replay's descriptive tables (docs/v4_2_cell.md sections 10.3
"reported either way" and 12.3): per run, the failure kinds, the offsets' median and p90, and
success by the offset's size along the pads (x) and the fingers (z); per seed and model the exact
McNemar p of the policy against the script. It only reads the runs; the rule is `judge`'s
(probes/place_gap_replay.py).

  uv run python probes/place_gap_describe.py [--seeds 0 1] [--out <json>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probes"))
sys.path.insert(0, str(ROOT / "scripts"))

import place_gap_replay as g  # noqa: E402

RUNS = ROOT / "results" / "v4" / "v42_cell" / "place_gap"
X_BINS = [(-99, -3), (-3, -2), (-2, 2), (2, 3), (3, 99)]
Z_BINS = [(-99, 0), (0, 2.6), (2.6, 5), (5, 8), (8, 12), (12, 99)]
# section 13.4 (pre-registered): |offset| bins, the same along the pads and along the fingers
ABS_BINS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 99)]


def by_offset(rows: list[dict], k: int, edges, absolute: bool = False) -> list[dict]:
    out = []
    for lo, hi in edges:
        sel = [r for r in rows
               if lo <= (abs(r["u_mm"][k]) if absolute else r["u_mm"][k]) < hi]
        out.append({"range_mm": [lo, hi], "n": len(sel),
                    "success": sum(bool(r["success"]) for r in sel)})
    return out


def describe(seeds, models=g.MODELS) -> dict:
    out: dict = {"what": "place-gap replay: descriptive tables (docs/v4_2_cell.md 10.3, 12.3, "
                         "13.4)", "runs": {}}
    for s in seeds:
        for m in models:
            rows = {}
            for actor in ("policy", "script"):
                d = json.loads((RUNS / f"{actor}_seed{s}_{m}.json").read_text())
                rows[actor] = d["rows"]
                u = np.array([r["u_mm"] for r in d["rows"]])
                fails = Counter(str(r["failure"]) for r in d["rows"] if not r["success"])
                out["runs"][f"{actor}_seed{s}_{m}"] = {
                    "git": d["git"], "unload_digest": d["unload_digest"],
                    "n_offsets": d["n_offsets"], "wall_s": d["wall_s"], "n": len(d["rows"]),
                    "success": sum(bool(r["success"]) for r in d["rows"]),
                    "failures": dict(fails.most_common()),
                    "u_mm_median": np.round(np.median(u, 0), 2).tolist(),
                    "u_mm_p90_abs": np.round(np.percentile(np.abs(u), 90, 0), 2).tolist(),
                    "by_x": by_offset(d["rows"], 0, X_BINS),
                    "by_z": by_offset(d["rows"], 2, Z_BINS),
                    "by_abs_x": by_offset(d["rows"], 0, ABS_BINS, absolute=True),
                    "by_abs_z": by_offset(d["rows"], 2, ABS_BINS, absolute=True)}
            b, c = g.discordant(rows["policy"], rows["script"])
            out["runs"][f"policy_seed{s}_{m}"]["mcnemar_vs_script_exact_p"] = g.mcnemar_exact(b, c)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", choices=g.SEEDS, default=[0, 1])
    p.add_argument("--models", nargs="+", choices=g.ALL_MODELS, default=list(g.MODELS))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    seeds = sorted(set(a.seeds))
    models = tuple(m for m in g.ALL_MODELS if m in a.models)
    tag = "" if models == g.MODELS else "_" + "".join(models)
    out = a.out or RUNS / f"describe{tag}_seeds{''.join(map(str, seeds))}.json"
    res = describe(seeds, models)
    out.write_text(json.dumps(res, indent=1))
    for k, v in res["runs"].items():
        print(k, v["success"], "/", v["n"], v["failures"], v.get("mcnemar_vs_script_exact_p", ""))


if __name__ == "__main__":
    main()
