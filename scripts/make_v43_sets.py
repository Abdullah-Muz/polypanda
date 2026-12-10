"""v4.3 phase 1: draw the cell model's development, final and stretch sets
(scheduling/sets.py; docs/v4_3_plan.md section 7.1 and the sizes of 2026-12-10).

Writes eval_sets/scheduler_{dev,final,stretch}_v1.json (seeds, lengths and the stretch set's
blocks, with their digests) and prints the digests for docs/v4_3_progress.md (and, later,
v4_3_targets.md). A set file that exists is checked against a fresh draw, never overwritten.
Drawing runs nothing: no shift is played here.

Usage: uv run python scripts/make_v43_sets.py [--sets dev final stretch]
"""

import argparse
import json

from polypanda.scheduling import sets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=list(sets.SETS), choices=list(sets.SETS))
    args = p.parse_args()
    for name in args.sets:
        d = sets.build(name)
        path = sets.path_of(name)
        if path.exists():
            old = sets.load(name)
            if old["digest"] != d["digest"]:
                raise SystemExit(f"{path}: digest {old['digest']}, a fresh draw gives "
                                 f"{d['digest']}: not overwritten")
            state = "exists, same draw"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(d, indent=1) + "\n")
            state = "written"
        print(f"{d['name']}: {d['n']} shifts, lengths {d['lengths']}, seeds {d['seed_ranges']}, "
              f"blocked {d['blocked_shifts']}, digest {d['digest']} ({path.name} {state})")


if __name__ == "__main__":
    main()
