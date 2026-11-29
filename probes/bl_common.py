"""v4.2 fair scripted baselines (docs/v4_2_baselines.md): shared helpers for the bl_*.py runs.

The runs use InsertionEnv's bare scene (the cell's robot, rail, conveyor and planned testers; the
PASS tray with real walls added for the place), as the v4.2 probes did, with the cell's own code:
the unload (ScriptedTending.unload, the compliant pull), the keyed pick (ScriptedTending.pick_for),
the sensing (control/sensing.py) and the place (control/tray_place.py). Every grasp engages the
grasp assist with the configured rotational weight (WorkcellConfig.grasp_torquescale; 5 for the
baselines). Episodes come from fresh streams (`SEED_CHAIN`, `SEED_PICK`), not the probes'.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from polypanda.control.sensing import CameraModel, InHand, in_hand_from_grasp  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv  # noqa: E402

POOL = "data/handoff/insertion_picks_train_v1.json"   # the seated start's grasp (released)
SEED_CHAIN = 20261210      # unload -> place -> presentation: [SEED_CHAIN, i, k]
SEED_PICK = 20261211       # the pick and the insertion from its grasps: [SEED_PICK, i, k]
CAMERA = CameraModel()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f} % ({100 * lo:.1f}-{100 * hi:.1f})"


def dump(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


def stiff(env: InsertionEnv, torquescale: float) -> None:
    """Every grasp in the env's scene engages the weld with `torquescale` (Workcell.attach and
    InsertionEnv.setup read the scene's WorkcellConfig.grasp_torquescale)."""
    env.line.config = replace(env.line.config, grasp_torquescale=float(torquescale))


def make_env(torquescale: float, pool: str | None = POOL, config=None) -> InsertionEnv:
    env = InsertionEnv(config or InsertionConfig(pick_pool=pool))
    stiff(env, torquescale)
    return env


class BeliefRecorder:
    """Installed as the controller's `grasped` hook: the belief of the module's place in the
    hand that each grip leaves (sensing.in_hand_from_grasp), as TestCellController keeps it."""

    def __init__(self, ctl) -> None:
        self.ctl = ctl
        self.last: InHand | None = None
        self.raw: InHand | None = None
        ctl.grasped = self

    def __call__(self, cube, centre, faces) -> None:
        self.last = in_hand_from_grasp(self.ctl, centre, faces)
        # the probes' belief (docs/v4_2_trays.md): the believed centre seen from the TCP, the
        # camera's error kept across the pads too (not centred by the fingers)
        tcp = self.ctl.d.site_xpos[self.ctl.arm.tcp_site]
        R = self.ctl.d.site_xmat[self.ctl.arm.tcp_site].reshape(3, 3)
        self.raw = InHand(R.T @ (np.asarray(centre, dtype=float) - tcp), self.last.rib)


def tilt_deg(d, body: int) -> float:
    return float(np.degrees(np.arccos(np.clip(d.xmat[body].reshape(3, 3)[2, 2], -1.0, 1.0))))


def in_hand_tilt(env: InsertionEnv) -> float:
    """The module's vertical against the hand's (deg)."""
    d = env.data
    up = d.xmat[env.part.body].reshape(3, 3)[:, 2]
    down = -d.xmat[env.model.body("hand").id].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(abs(up @ down), -1.0, 1.0))))


def hand_tilt(env: InsertionEnv) -> float:
    """The hand's own tilt from pointing straight down (deg)."""
    z = env.data.xmat[env.model.body("hand").id].reshape(3, 3)[:, 2]   # (points down)
    return float(np.degrees(np.arccos(np.clip(-z[2], -1.0, 1.0))))


def pct(xs, q) -> float | None:
    return float(np.percentile(xs, q)) if len(xs) else None
