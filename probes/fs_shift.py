"""v4.2 speed-matched scripts and v4.3's shortest visit first: physics dev shifts of the fully fair
scripted cell (docs/v4_2_fair_baselines.md, section 5).

The fair scripted cell: the planned lid, drawer and pneumatic testers (45 s tests), the feel_v2
door, the frozen search insertion, the compliant unload, realistic sensing, real 1 mm pockets with
the fair place ((a)+(b), the tray camera's check), the stiffer grasp (torque scale 5), the shared
speed limits (proposed), and the speed-matched scripts (`--fast`, default on); the bare cell (no
dressing), as the baselines' fair-cell smoke shift. `--scheduler lw` (v4.1's longest waiting) or
`svf` (shortest visit first, with `--visit-times`: a scheduling Timing JSON). Dev seeds only (never
the final shifts' 1001-1006). One shift per process; the result is written in
scripts/run_test_cell.py's format, so scheduling/timing.fit reads it.

  MUJOCO_GL=egl uv run python probes/fs_shift.py --seed 1 --scheduler lw --out <json>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from polypanda.control.tray_place import TrayPlaceConfig
from polypanda.evaluation.test_cell import run_shift
from polypanda.simulation.test_cell import planned_testers

FINAL_SEEDS = (*range(1001, 1007), *range(2001, 2007))    # v4.1's and v4.2's final shifts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--scheduler", choices=("lw", "svf"), default="lw")
    ap.add_argument("--visit-times")
    ap.add_argument("--no-fast", action="store_true", help="the phase-1 scripts")
    ap.add_argument("--cycle-s", type=float, default=45.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seed in FINAL_SEEDS:
        ap.error("seeds 1001-1006 and 2001-2006 are the final shifts': not here")
    t0 = time.perf_counter()
    sh = run_shift(a.n, seed=a.seed, door="feel_v2", insertion="search", unload="compliant",
                   cycle_s=a.cycle_s, dressing=False, testers=planned_testers(a.cycle_s),
                   tray_walls=True, grasp_torquescale=5.0, sensing="realistic",
                   place=TrayPlaceConfig(guarded=True, retries=2, seat_check="camera"),
                   speed_limit="proposed", fast_scripts=not a.no_fast,
                   scheduler=a.scheduler, visit_times=a.visit_times)
    sh["wall_s"] = round(time.perf_counter() - t0, 1)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "git": git, "shifts": [sh]}, indent=1,
                                      default=str))
    k = sh["kpis"]
    print(f"seed {a.seed} {a.scheduler}: {k['modules_per_hour']} judged/h, shift {k['shift_s']} s,"
          f" lead time {k.get('lead_time_median_s')} s, sorted {k['sorted']}, "
          f"not tested {k['not_tested']}, wall {sh['wall_s']} s")


if __name__ == "__main__":
    main()
