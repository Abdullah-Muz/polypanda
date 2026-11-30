"""v4.2: the speed-matched scripts (docs/v4_2_fair_baselines.md): the four scripted jobs a learned
skill is compared with (the pick, the unload, the presentation and the place) moving as fast as
the cell's shared speed limits (control/speed_limit.py) allow, so that a learned skill's time win
is a better decision, not the script's slow moves (docs/v4_2_plan.md, section 9, decision 6).

Off by default (`ScriptedCell.fast = None`): every script moves as in v4.1 and phase 1, bit for
bit. With a `FastScripts` set (TestCellController(fast_scripts=...), which needs the speed limits
on; the env-side actors through their configs' `fast_scripts`), **inside one of the four jobs**
(`ScriptedCell.moving(job)`, entered by the job's own script):

- **every scripted move is the fastest the limits allow** (`profile`): instead of a cosine
  profile at the script's own pace (0.1 m/s on average down and up, 1 rad/s on the largest joint,
  0.8 rad/s for a swing), the time-optimal (trapezoidal) profile under `fraction` of the shared
  limits: the hand's speed (0.65 m/s; 0.20 m/s below the reach height, with `reach_margin` to
  spare) and acceleration (3 m/s^2), and for joint moves the joints' speed and acceleration
  (`joint_speed`, `joint_accel`: the cell's own peak wrist rate, 1.6 rad/s, which is also the
  learned pick's action limit, and the Franka arm's lowest joint acceleration limit, 7.5 rad/s^2,
  times the same fraction). The moves keep their paths (the same straight lines and joint
  interpolations, the same closed loop on the hand going down);
- **the job's own slow phases** take their tuned settings: the unload's compliant rise
  (`pull_speed`, CompliantPullConfig.speed: 30 mm/s in phase 1), the presentation's stop before
  the image (`present_settle` control steps; the cell's capture limit then waits for the hand to
  be slower than 0.02 m/s), the place's guarded descent (`guard_speed`, from `guard_approach` over
  the walls' top: TrayPlaceConfig.speed and approach, 10 mm/s from 4 mm in phase 1);
- **the place's set-down stays at phase 1's pace** (`place_set_down` False, ScriptedCell.paced):
  the descent towards the tray and a retry's reach for a leaning module; a job that ends on a
  fast rise lets the hand arrive first (ScriptedCell.arrive).

Grips (0.6 s), settles before a check and the rail drives are not moves of these jobs' own and
are unchanged; the rail is the cell's motion command, already at its limit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOBS = ("pick", "unload", "present", "place")


@dataclass(frozen=True)
class FastScripts:
    """The speed-matched scripts' settings (docs/v4_2_fair_baselines.md has why each value)."""
    # the share of the shared limits each job's moves use (hand speed, reach speed, hand and
    # joint acceleration, joint speed)
    pick: float = 0.95
    unload: float = 0.95
    present: float = 0.95
    place: float = 0.95
    joint_speed: float = 1.6        # rad/s: the joints' peak speed in a joint move (at fraction 1)
    joint_accel: float = 7.5        # rad/s^2: their acceleration (at fraction 1)
    reach_margin: float = 0.01      # m: the reach limit applies this far above the reach height
    smooth_steps: int = 0           # control steps over which a move's acceleration ramps (its
    #                                 velocity averaged over smooth_steps + 1 steps: a bounded jerk)
    pull_speed: float = 0.03        # m/s: the unload's compliant rise (phase 1's: faster doubles
    #                                 the pull's force for 0.3-0.5 s)
    unload_approach: float = 0.0    # m: the unload's last this much down to the grip at phase 1's
    #                                 own pace (0: speed-matched all the way, kept: 10 mm, tried
    #                                 2026-11-30, failed 2 grips in 300)
    present_settle: int = 0         # control steps stopped before the image (then the capture
    #                                 limit's own wait)
    # the place's set-down (down towards the tray: the descent to the guarded descent's start, a
    # retry's reach for a leaning module): speed-matched too (True), or at phase 1's pace (False,
    # chosen: a fast descent arrives with a 4-5 mm dip, and every speed-matched set-down tried
    # cost reliability or force; the rest of the place, the swing, the rises and the move back, is
    # speed-matched either way)
    place_set_down: bool = False
    guard_speed: float = 0.02       # m/s: the guarded descent (phase 1: 0.01)
    guard_approach: float = 0.006   # m: where it starts, over the walls' top (phase 1: 4 mm; the
    #                                 speed-matched unload grips the module 0.7 mm lower in the
    #                                 hand than phase 1's, which this gives back)

    def __post_init__(self) -> None:
        for job in JOBS:
            f = getattr(self, job)
            if not 0.0 < f <= 1.0:
                raise ValueError(f"{job}: the share of the limits must be in (0, 1], not {f!r}")
        for name in ("joint_speed", "joint_accel", "pull_speed", "guard_speed"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0")

    def share(self, job: str) -> float:
        return float(getattr(self, job))


def fast_scripts_of(spec) -> FastScripts | None:
    """A FastScripts from an option: None or False (off), True (the chosen settings), a dict of
    settings, or a FastScripts."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return FastScripts()
    if isinstance(spec, dict):
        return FastScripts(**spec)
    if isinstance(spec, FastScripts):
        return spec
    raise ValueError(f"fast_scripts must be a bool, a dict or a FastScripts, not {spec!r}")


def profile(limit, fast: FastScripts, job: str, dt: float, *, hand: float = 0.0,
            z0: float | None = None, z1: float | None = None, low: float | None = None,
            joints: float = 0.0, max_rate: float | None = None) -> list[float]:
    """The fastest profile (control/speed_limit.fastest_fractions) of one move of `job` under the
    shared `limit` (a SpeedLimitConfig) at the job's share: `hand`, the hand's path length (m;
    0: it does not move); a straight vertical move goes from height `z0` to `z1` (the reach limit
    where it is below the reach height, with the margin), any other move stays above `low` (the
    reach limit for all of it if `low` is under the reach height); `joints`, the largest joint
    travel (rad; 0: not a joint move); `max_rate`, a further cap on the profile's rate (1/s:
    an env's action layer's own step limit)."""
    from polypanda.control.speed_limit import fastest_fractions
    f = fast.share(job)
    caps, accels = [], []
    # (a smoothed profile averages a step's speed with the next ones': the reach limit then
    # applies further up, by as far as the hand can go in those steps)
    margin = fast.reach_margin + fast.smooth_steps * f * (limit.hand_speed or 0.0) * dt
    if hand > 1e-9:
        a = limit.hand_accel
        if a is not None:
            accels.append(f * a / hand)
        if z0 is not None and z1 is not None:
            def speed_at(z: float) -> float | None:
                return limit.hand_speed_at(z - margin)
            caps.append(lambda s: _over(speed_at(z0 + (z1 - z0) * s), f, hand))
        else:
            v = limit.hand_speed_at(low - margin if low is not None else np.inf)
            caps.append(lambda s: _over(v, f, hand))
    if joints > 1e-9:
        caps.append(lambda s: f * fast.joint_speed / joints)
        accels.append(f * fast.joint_accel / joints)
    if max_rate is not None and caps:
        caps.append(lambda s: max_rate)
    if not caps:
        return [1.0, 1.0]
    accel = min(accels) if accels else 1e9
    return fastest_fractions(lambda s: min(c(s) for c in caps), accel, dt,
                             smooth=fast.smooth_steps)


def _over(v: float | None, f: float, length: float) -> float:
    return np.inf if v is None else f * v / length
