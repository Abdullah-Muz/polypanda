"""Write a finished scheduler run's averaged policy: the equal-weight mean of its checkpoints at
2.5, 3, 3.5, 4, 4.5 and 5 M steps (v4.3 round 2b; docs/v4_3_plan.md section 13, "2026-12-22:
round 2 replaced"; training/averaging.py says what is written and what is refused).

The steps and the weights are the round's rules, not options. Run by
scripts/train_scheduler_v43.sh after each seed's training; written once per run.

  uv run python scripts/average_scheduler_checkpoints.py runs/cell_scheduler_r2b_seed0
  uv run python scripts/average_scheduler_checkpoints.py runs/cell_scheduler_r2b_seed0 --check
Exit 0: written (or, with --check, right); 1: refused (the reasons printed).
"""

from __future__ import annotations

import argparse
import sys

import yaml

from polypanda.training import averaging


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", help="the finished run's directory")
    p.add_argument("--check", action="store_true",
                   help="write nothing: check the averaged policy against its sources")
    a = p.parse_args(argv)
    if a.check:
        bad = averaging.problems(a.run, sources=True)
        print("\n".join(bad) if bad else f"{a.run}: the averaged policy is right")
        return 1 if bad else 0
    try:
        record = averaging.write(a.run)
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 1
    print(yaml.safe_dump(record, sort_keys=False).rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
