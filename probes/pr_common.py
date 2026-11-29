"""v4.2 feasibility probes: shared helpers (not part of the package; nothing here changes the cell).

Camera estimate of a pose: the insertion's camera belief (environments/insertion.draw_episode):
position normal sigma 0.8 mm per horizontal axis clipped at 3 mm radially, yaw normal sigma 0.5 deg
clipped at 2 deg.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from polypanda.control.ik import grasp_closing_yaw, top_down_quat
from polypanda.environments.grasp import GRIPPER_CLOSED, GRIPPER_OPEN
from polypanda.simulation.scenes import cube_yaw

CAM_XY, CAM_XY_CLIP, CAM_YAW, CAM_YAW_CLIP = 0.0008, 0.003, 0.5, 2.0


def camera_error(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """(xy error in m, yaw error in rad), as the insertion's camera belief draws them."""
    e = rng.normal(0.0, CAM_XY, 2)
    r = float(np.linalg.norm(e))
    if r > CAM_XY_CLIP:
        e *= CAM_XY_CLIP / r
    yaw = float(np.clip(rng.normal(0.0, CAM_YAW), -CAM_YAW_CLIP, CAM_YAW_CLIP))
    return e, math.radians(yaw)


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
    return f"{k}/{n} = {100 * k / max(n, 1):.1f} % (95 % CI {100 * lo:.1f}-{100 * hi:.1f})"


def tilt_deg(d, body: int) -> float:
    return float(np.degrees(np.arccos(np.clip(d.xmat[body].reshape(3, 3)[2, 2], -1.0, 1.0))))


def weld_rel(model, data, weld: int, fingers_qpos) -> dict:
    eq = model.eq_data[weld]
    return {"rel_pos": [float(x) for x in eq[3:6]], "rel_quat": [float(x) for x in eq[6:10]],
            "fingers": [float(data.qpos[a]) for a in fingers_qpos]}


def quat_angle_deg(q1, q2) -> float:
    q1, q2 = np.asarray(q1, float), np.asarray(q2, float)
    dot = abs(float(q1 @ q2)) / (np.linalg.norm(q1) * np.linalg.norm(q2))
    return float(np.degrees(2 * np.arccos(min(1.0, dot))))


def dump(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


# --- the cell's grasp moves, aimed at a given (estimated) module pose ----------------------------
def grasp_down(ctl, cube, c, yaw, z_carry, seed_turn: float | None = None) -> bool:
    """The cell's pick/unload motion up to the weld: over `c` at the carry height with closing yaw
    `yaw` (the IK seeded with joint 7 pre-turned by `seed_turn`, as pick_for and the drawer's
    unload seed it; the plain pick seeds with the command as it is), vertical down to the
    module's centre height, close, attach. Returns whether the weld engaged (grip verified)."""
    seed = ctl.q_cmd.copy()
    if seed_turn is not None:
        seed[6] -= seed_turn
    ctl.move_joints(ctl._solve([c[0], c[1], z_carry], top_down_quat(yaw), seed))
    ctl.vertical(c[:2], c[2], yaw)
    ctl.grip = GRIPPER_CLOSED
    ctl.step(ctl.config.grip_steps)
    return bool(ctl.cell.attach(cube))


def unload_yaw(ctl, cube, name, c, faces) -> tuple[float, float | None]:
    """ScriptedTending.unload's choice of closing yaw (and the IK seed's wrist turn: None for the
    plain pick, which seeds with the command as it is), for a module believed at `c` with its
    faces at yaw `faces` (rad): a drawer's across it (hand_axis), else the cell's plain pick
    (grasp_closing_yaw)."""
    b = ctl.beliefs.get(name) if name is not None else None
    angle = ctl.angle_of(c)
    carry = ctl.carry_yaw(angle)
    if b is not None and b.config.kind == "drawer":
        turns = [t for k in range(4) for t in ctl._wrist_turns(
            faces + k * np.pi / 2 - carry, ctl.q_cmd[6], carry, ctl.hand_axis(b))]
        if turns:
            turn = min(turns, key=abs)
            return carry + turn, turn
    return grasp_closing_yaw(faces, carry), None


def to_carry_at(ctl, angle: float) -> None:
    q = ctl.carry.copy()
    q[0] += angle
    ctl.move_joints(q, rate=1.0)


def true_pose(d, cube) -> tuple[np.ndarray, float]:
    return d.xpos[cube.body].copy(), float(cube_yaw(d, cube))


__all__ = ["GRIPPER_OPEN", "GRIPPER_CLOSED", "mujoco"]
