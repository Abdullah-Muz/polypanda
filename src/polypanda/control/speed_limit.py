"""v4.2: the cell's shared speed limits (docs/v4_2_plan.md, section 3 item 2; docs/v4_2_actors.md,
"The speed limits").

**One limit for every actor, scripted and learned,** so that a learned skill's speed win comes from
better decisions, not faster motion. Off by default (`speed_limit=None` everywhere): v4.1 runs
exactly as before. With a `SpeedLimitConfig` given (TestCellController(speed_limit=...)):

- **the hand** (the TCP, relative to the robot's base: the rail's motion is the rail's limit): its
  commanded speed at most `hand_speed` and its commanded acceleration at most `hand_accel`;
  **reaching down** (the TCP below `reach_height`: into a tester, onto the belt, a tray or the
  bin, where contact happens), at most `reach_speed`;
- **the rail** (the 7th axis): its commanded speed at most `rail_speed`, its acceleration at most
  `rail_accel`;
- **the capture** (the vision camera's image, `capture_speed`): the cell takes the image only once
  the hand moves slower than this (the renderer has no motion blur: docs/v4_2_plan.md, 4.4).

Two layers enforce it:
1. **The scripts' own profiles** (ScriptedCell.move_joints, vertical, line, drive_to): every
   scripted move is a cosine profile; with a limit its duration is stretched, when needed, to
   the shortest that keeps the profile's peak speed and acceleration within the limit
   (`cosine_steps`). So a script stays the same motion, only slower where it was faster than the
   limit: no lag, no cut corners.
2. **The governor** (`SpeedGovernor`): one per cell, shared by every actor that moves the arm
   (the scripts through ScriptedCell.step, a learned skill's live env through its controller's
   step, a door env through its action adapter). Each 50 ms control step it scales the step from
   the last applied joint command toward the actor's command so that the commanded hand moves at
   most `hand_speed` (`reach_speed` low down) and changes its velocity by at most `hand_accel`
   per second. A command that
   stops dead is let stop (the governor never overshoots a target). The actor's own command is
   not changed (a script's IK seeds from it, a policy's action layer keeps its target): the
   governor writes only what reaches the servos. A learned skill cannot outrun it; a script
   stretched by layer 1 never meets it.

The limits are on the **commanded** motion (the servos' targets, the forward kinematics of the
joint command), which is what an industrial controller limits (a robot controller's programmed
TCP speed and acceleration); the measured hand lags it slightly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeedLimitConfig:
    """The shared limits (None: that one is off). Units: m/s and m/s^2."""
    hand_speed: float | None = None     # the TCP's commanded speed, relative to the base
    hand_accel: float | None = None     # the TCP's commanded acceleration
    reach_speed: float | None = None    # the TCP's commanded speed below `reach_height`
    reach_height: float = 0.27          # m (world z of the TCP): 5 cm under the carry height
    rail_speed: float | None = None     # the rail's commanded speed
    rail_accel: float | None = None     # the rail's commanded acceleration
    capture_speed: float | None = None  # the hand's largest speed when the vision image is taken
    capture_wait: float = 1.0           # s at most the cell waits for the hand to slow down

    def __post_init__(self) -> None:
        for name in ("hand_speed", "hand_accel", "reach_speed", "rail_speed", "rail_accel",
                     "capture_speed"):
            v = getattr(self, name)
            if v is not None and not v > 0:
                raise ValueError(f"{name} must be > 0 or None, not {v!r}")

    @classmethod
    def proposed(cls) -> SpeedLimitConfig:
        """The proposed v4.2 limits (docs/v4_2_actors.md, "The speed limits": from the v4.1
        scripts' measured peaks; to be confirmed with the v4.2 targets)."""
        return cls(**PROPOSED)

    @property
    def on(self) -> bool:
        return any(getattr(self, k) is not None for k in
                   ("hand_speed", "hand_accel", "reach_speed", "rail_speed", "rail_accel",
                    "capture_speed"))

    def hand_speed_at(self, z: float) -> float | None:
        """The hand's speed limit with the TCP at height `z` (m)."""
        if self.reach_speed is not None and z < self.reach_height:
            return (self.reach_speed if self.hand_speed is None
                    else min(self.reach_speed, self.hand_speed))
        return self.hand_speed


# the proposed limits (docs/v4_2_actors.md has the measurements behind them)
PROPOSED = {"hand_speed": 0.65, "hand_accel": 3.0, "reach_speed": 0.2, "rail_speed": 0.8,
            "rail_accel": 3.0, "capture_speed": 0.02}


def cosine_steps(distance: float, speed: float | None, accel: float | None, dt: float) -> int:
    """The fewest control steps of `dt` s in which a cosine profile (x(t) = D (1 - cos(pi t/T))
    / 2, as every scripted move) covers `distance` with its peak speed (pi D / 2T) at most
    `speed` and its peak acceleration (pi^2 D / 2T^2) at most `accel` (None: no bound)."""
    d = abs(float(distance))
    if d == 0.0:
        return 0
    t = 0.0
    if speed:
        t = max(t, math.pi * d / (2.0 * speed))
    if accel:
        t = max(t, math.pi * math.sqrt(d / (2.0 * accel)))
    return int(math.ceil(t / dt - 1e-9))


def fastest_fractions(speed_cap, accel: float, dt: float, grid: int = 400,
                      min_steps: int = 2, smooth: int = 0) -> list[float]:
    """v4.2 speed-matched scripts (control/fast_scripts.py): the fastest profile of a move's path
    parameter s (0 to 1) under a speed cap that may depend on where the move is (`speed_cap(s)`,
    in s per second, > 0) and an acceleration bound (`accel`, in s per second^2), from rest to
    rest: the time-optimal (trapezoidal) profile, by a forward and a backward pass over `grid`
    points. Returns s at each of the n control steps of `dt` s (the last 1.0), n the fewest that
    cover it (at least `min_steps`); the profile is stretched to n whole steps, so its speeds and
    accelerations only fall. `smooth` > 0: the steps' velocities averaged over a window of
    `smooth` + 1 steps (`smooth` more steps in all): the acceleration ramps over the window
    instead of jumping (a bounded jerk), its peak and the speeds only fall."""
    s = np.linspace(0.0, 1.0, grid + 1)
    ds = 1.0 / grid
    cap = np.array([float(speed_cap(x)) for x in s])
    v = np.zeros_like(s)
    for i in range(grid):                       # forward: accelerate as allowed
        v[i + 1] = min(cap[i + 1], math.sqrt(v[i] ** 2 + 2.0 * accel * ds))
    v[-1] = 0.0
    for i in range(grid - 1, -1, -1):           # backward: brake in time
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * accel * ds))
    v[0] = 0.0
    t = np.concatenate([[0.0], np.cumsum(2.0 * ds / np.maximum(v[:-1] + v[1:], 1e-12))])
    total = float(t[-1])
    n = max(min_steps, int(math.ceil(total / dt - 1e-9)))
    out = [float(np.interp(total * k / n, t, s)) for k in range(1, n + 1)]
    out[-1] = 1.0
    if smooth > 0:
        steps = np.diff(np.concatenate([[0.0], out]))
        steps = np.convolve(steps, np.full(smooth + 1, 1.0 / (smooth + 1)))
        out = [float(x) for x in np.cumsum(steps)]
        out[-1] = 1.0
    return out


def hand_path(ik, q0, q1, samples: int = 8) -> tuple[float, float]:
    """The hand's path length (m, relative to the base) along a joint-space move from q0 to q1,
    as `samples` times its longest chord (so a move whose hand runs faster in one part than
    another is bounded by that part), and the lowest the TCP goes on it (m)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    pts = [ik.forward(q0 + (q1 - q0) * s)[0] for s in np.linspace(0.0, 1.0, samples + 1)]
    chords = [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:], strict=True)]
    return samples * max(chords), float(min(p[2] for p in pts))


class SpeedGovernor:
    """The shared limit on the commanded hand (see the module's docstring), one per cell: call
    it with the actor's joint command each control step; it returns the command to apply.

    `ik`: forward kinematics relative to the base (control/ik.PoseIK); `dt`: the control step
    (s). Counts the control steps it slowed a command (`engaged`) and the largest commanded
    speed and acceleration it let through (`peak_speed`, `peak_accel`)."""

    def __init__(self, limit: SpeedLimitConfig, ik, dt: float) -> None:
        self.limit, self.ik, self.dt = limit, ik, float(dt)
        self.reset()

    def reset(self, q=None) -> None:
        """Start from joint command `q` at rest (None: from the next command, as it is)."""
        self.q = None if q is None else np.array(q, dtype=float)
        self.p = None if q is None else self.ik.forward(self.q)[0]
        self.v = np.zeros(3)
        self.engaged = 0
        self.peak_speed = self.peak_accel = 0.0

    def _scale(self, u: np.ndarray, speed: float | None) -> float:
        """The share s in [0, 1] of the step whose hand velocity s*u (m/s) keeps the limits
        (`speed`: the speed limit where the hand is)."""
        lim = self.limit
        n = float(np.linalg.norm(u))
        if n < 1e-12:
            return 1.0
        s = 1.0
        if speed is not None:
            s = min(s, speed / n)
        if lim.hand_accel is not None:
            r = lim.hand_accel * self.dt                # the largest velocity change per step
            uv, uu = float(u @ self.v), n * n
            disc = uv * uv - uu * (float(self.v @ self.v) - r * r)
            if disc < 0.0:          # no share keeps the acceleration: the nearest velocity
                s = min(s, max(uv / uu, 0.0))
            else:
                s = min(s, (uv + math.sqrt(disc)) / uu)   # (below the range's low end: a stop)
        return max(s, 0.0)

    def __call__(self, q_cmd) -> np.ndarray:
        q_des = np.asarray(q_cmd, dtype=float)
        if self.q is None:
            self.reset(q_des)
            return q_des
        p_des = self.ik.forward(q_des)[0]
        speed = self.limit.hand_speed_at(min(float(self.p[2]), float(p_des[2])))
        s = self._scale((p_des - self.p) / self.dt, speed)
        if s < 1.0:
            q = self.q + s * (q_des - self.q)
            p = self.ik.forward(q)[0]
            for _ in range(3):       # (the hand's path is curved in the joints: rescale it)
                over = float(np.linalg.norm(p - self.p)) / self.dt / (speed or np.inf)
                if over <= 1.0:
                    break
                s /= over * 1.0001
                q = self.q + s * (q_des - self.q)
                p = self.ik.forward(q)[0]
            self.engaged += 1
        else:
            q, p = q_des.copy(), p_des
        v = (p - self.p) / self.dt
        self.peak_speed = max(self.peak_speed, float(np.linalg.norm(v)))
        self.peak_accel = max(self.peak_accel, float(np.linalg.norm(v - self.v)) / self.dt)
        self.q, self.p, self.v = q, p, v
        return q

    def stats(self) -> dict:
        return {"engaged_steps": int(self.engaged), "peak_speed": round(self.peak_speed, 3),
                "peak_accel": round(self.peak_accel, 2)}
