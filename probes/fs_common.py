"""v4.2 speed-matched scripts (docs/v4_2_fair_baselines.md): shared helpers for the fs_*.py runs.

As the fair baselines' bl_*.py runs (docs/v4_2_baselines.md): InsertionEnv's bare scene with the
cell's own code, every grasp at torque scale 5, realistic sensing (the camera's estimates, the
grasp's in-hand belief). Added here: **the shared speed limits** (control/speed_limit.py, the
proposed v4.2 values) on the measured jobs (the scripts' profiles and the governor on the arm's
command), and **the speed setting** of the scripts (`SETTINGS`: None, the phase-1 scripts as they
are; or a control/fast_scripts.FastScripts).

The limits are installed around each measured job only (`limited`), with the governor started
from the arm's command at rest, so the scene's set-up moves (teleports and the probes' own moves)
are never governed.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bl_common import dump, pct, rate, wilson  # noqa: E402,F401

from polypanda.control.fast_scripts import FastScripts  # noqa: E402
from polypanda.control.speed_limit import SpeedGovernor, SpeedLimitConfig  # noqa: E402

LIMIT = SpeedLimitConfig.proposed()
SEED_TUNE = 20261240     # the tuning stream: [SEED_TUNE, i, k], as SEED_CHAIN's k (not the
#                          baselines' streams, so the final numbers are not tuned on)
SEED_TUNE_PICK = 20261241

# the speed settings tried (each a combination: the share of the limits for the moves, and the
# jobs' own slow phases at a matching pace); "today": the phase-1 scripts under the limits
SETTINGS: dict[str, FastScripts | None] = {
    "today": None,
    "A": FastScripts(pick=0.6, unload=0.6, present=0.6, place=0.6, pull_speed=0.03,
                     present_settle=4, place_set_down=True, guard_speed=0.01, guard_approach=0.004),
    "B": FastScripts(pick=0.8, unload=0.8, present=0.8, place=0.8, pull_speed=0.06,
                     present_settle=2, place_set_down=True, guard_speed=0.02, guard_approach=0.003),
    "C": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.10,
                     present_settle=0, place_set_down=True, guard_speed=0.04, guard_approach=0.002),
    # the second round: C's moves with the phase-1 pull and guarded descent (D), and with a
    # halfway pull and guard speed (E), to separate the moves' effect from the slow phases'
    "D": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.01, guard_approach=0.004),
    "E": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.05,
                     present_settle=0, place_set_down=True, guard_speed=0.02, guard_approach=0.004),
    # the third round (the place): D and E with the moves' acceleration ramped over 3 steps
    "F": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.01, guard_approach=0.004, smooth_steps=3),
    "H": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.02, guard_approach=0.004, smooth_steps=3),
    # the fourth round (the place): D's moves, the guarded descent starting higher (6 mm)
    "J": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.01, guard_approach=0.006),
    "K": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.02, guard_approach=0.006),
    # the fifth round (the place): starting at 8 mm, at 20 and 30 mm/s
    "L": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.03, guard_approach=0.008),
    "M": FastScripts(pick=0.95, unload=0.95, present=0.95, place=0.95, pull_speed=0.03,
                     present_settle=0, place_set_down=True, guard_speed=0.02, guard_approach=0.008),
    # the sixth round (the place, after the speed-matched unload, which leaves the module 0.7 mm
    # lower in the hand than phase 1's): the paced set-down from 5 or 6 mm, the fast one from 10
    "P5": FastScripts(guard_speed=0.01, guard_approach=0.005),
    "P6": FastScripts(guard_speed=0.02, guard_approach=0.006),
    "L10": FastScripts(place_set_down=True, guard_speed=0.03, guard_approach=0.010),
    # 2026-11-30: the unload's last 10 or 20 mm to the grip at phase 1's pace
    "U10": FastScripts(unload_approach=0.010),
    "U20": FastScripts(unload_approach=0.020),
    "chosen": FastScripts(),
}


def setting(name: str) -> FastScripts | None:
    if name.startswith("{"):
        import json
        return FastScripts(**json.loads(name))
    return SETTINGS[name]


@contextmanager
def limited(ctl, fast: FastScripts | None):
    """The shared limits (and the speed setting) on `ctl` for the job inside: the moves'
    profiles and a governor started from the arm's command at rest. Yields the governor."""
    gov = SpeedGovernor(LIMIT, ctl.ik, ctl.dt)
    gov.reset(ctl.q_cmd)
    old = (ctl.speed_limit, ctl.governor, ctl.fast)
    ctl.speed_limit, ctl.governor, ctl.fast = LIMIT, gov, fast
    try:
        yield gov
    finally:
        ctl.speed_limit, ctl.governor, ctl.fast = old
