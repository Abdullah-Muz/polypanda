"""v4.2: the place skill's scripted baseline and policies on CellPlaceEnv's episodes
(environments/cell_place.py; docs/v4_2_place_env.md).

- **The scripted place on the env's episodes** (`run_script`), as evaluation/insertion.run_script
  runs the insertion's search: from the env's start (the module held, the place aimed: the
  scripted place's own first move, control/tray_place.aim_at_pocket), the rest of the
  strengthened scripted place (control/tray_place.place_from_aim: the guarded, re-centring
  descent and the check-and-retry, `FAIR`: with the tray camera's check, decision 6) runs on the
  env's own controller, through the cell's own control path, unchanged; the env's hooks watch
  every physics step (the tray force) and count every control step, and the env judges the end
  (`CellPlaceEnv.outcome`) exactly as it judges a policy. The pocket and the module in the hand
  are the env's estimates (the believed pocket, the hand-off's in-hand belief); the retry's
  grip and the tray camera draw from the env's own stream. The FAIL bin: the cell's drop
  (TestCellController.reject: the module's bottom 5 cm over the walls, let go, up) over the
  believed bin.
- **A policy** (`run_policy`): any (obs) -> action, stepped through the env.
- `cell_agrees`: the cell's own judgement of the same end state (TestCell.in_pocket, in_bin),
  to check that the env's success rule is the cell's.
"""

from __future__ import annotations

from functools import partial

from polypanda.control.ik import closing_yaw
from polypanda.control.sensing import CameraModel
from polypanda.control.tray_place import (
    TrayPlaceConfig,
    _tcp_rotation,
    place_from_aim,
    tray_camera,
)
from polypanda.environments.cell_place import standin_policy  # noqa: F401  (re-exported)
from polypanda.environments.grasp import GRIPPER_OPEN

# the fair scripted place (docs/v4_2_baselines.md, (a) + (b); decision 6's realistic check)
FAIR = TrayPlaceConfig(guarded=True, retries=2, seat_check="camera")
PHASE1 = TrayPlaceConfig(guarded=True, retries=2)      # the simulator's check (phase 1)


def _camera(env) -> CameraModel:
    v = env.config.variation
    return CameraModel(v.camera_xy, v.camera_xy_clip, v.camera_yaw, v.camera_yaw_clip)


def drop_in_bin(env) -> dict:
    """The cell's FAIL-bin drop (TestCellController.reject) over the believed bin, from the
    aimed start: down until the module's bottom is 5 cm over the walls, let go, up."""
    ctl, d, part = env.ctl, env.data, env.part
    yaw = closing_yaw(d.site_xmat[env.arm.tcp_site].reshape(3, 3))
    c = env.believed[0]
    xy = c[:2] - (_tcp_rotation(yaw) @ env.belief_hand.offset)[:2]
    offset = d.site_xpos[env.arm.tcp_site][2] - d.xpos[part.body][2]
    drop = env.line.config.bin_height + 0.05 + float(part.half_size[2])
    with ctl.moving("place"):        # (speed-matched with the config's fast_scripts)
        ctl.vertical(xy, drop + offset, yaw)
        env.line.detach(part)
        ctl.grip = GRIPPER_OPEN
        ctl.step(ctl.config.grip_steps)
        ctl.vertical(d.site_xpos[env.arm.tcp_site][:2].copy(), ctl.config.carry_height, yaw)
        ctl.arrive()
    return {}


def run_script(env, place: TrayPlaceConfig = FAIR) -> dict:
    """The scripted place from the env's current start (after reset or begin_live); returns the
    env's outcome with the script's own record under "script"."""
    ctl, d, part = env.ctl, env.data, env.part
    rng = env.np_random
    camera = _camera(env)
    if env.where == "fail_bin":
        info = drop_in_bin(env)
    else:
        look = (partial(tray_camera(place, camera).look, d, part, rng)
                if place.seat_check == "camera"
                else None)
        pocket = env.pocket_belief(look=look)
        info = place_from_aim(ctl, part, pocket, env.belief_hand, env.aim_yaw, place,
                              lambda: camera.see(d, part, rng))
    info = dict(info or {})
    if env.line.attached(part):        # the slot's contract: let go, up
        info["released_by_slot"] = True
        env.line.detach(part)
        ctl.grip = GRIPPER_OPEN
        ctl.step(ctl.config.grip_steps)
        tcp = d.site_xpos[env.arm.tcp_site][:2].copy()
        ctl.vertical(tcp, ctl.config.carry_height, env.aim_yaw)
    out = env.outcome()
    out["script"] = info
    return out


def run_policy(env, act) -> dict:
    """Step `act` (obs -> action) from the env's current start to the end of the episode."""
    obs = env.observation()
    info: dict = {}
    total = 0.0
    while True:
        obs, r, term, trunc, info = env.step(act(obs))
        total += r
        if term or trunc:
            break
    out = info.get("outcome") or env.outcome()
    out["return"] = round(total, 3)
    return out


def cell_agrees(env, settle: int = 4) -> tuple[bool, bool]:
    """(the env's "in its place", the cell's) for the end state, after the cell's settle
    (TestCellController.sort's `settle_steps`): the cell's rule is TestCell.in_pocket on its
    nominal trays, Workcell.in_bin for the bin. (The env's rule reads the true tray's frame;
    with the tray at its nominal pose the two are the same rule.)"""
    env.ctl.step(settle)
    mine = bool(env.seat()["seated"])
    if env.where == "fail_bin":
        cell = bool(env.line.in_bin(env.part))
    else:
        which = "pass" if env.where == "pass_tray" else "rework"
        cell = env.line.in_pocket(env.part, which) == env.pocket
    return mine, bool(cell)
