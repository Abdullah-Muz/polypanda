"""v4.2: the fixed scripted place into physical PASS-tray pockets, under camera sensing.

The scripted baseline a learned place will face (docs/v4_2_trays.md). Per episode, pr_extract's
episodes and chain (same seeds and seated start): the unload aimed at the camera's estimate of
the module in the nest (`--pull`: the compliant pull by default, the v4.2 baseline's), then the
place into the PASS tray's pocket `i mod 8`, which here has real walls
(TestCellConfig(tray_walls=True, tray_clearance=c, tray_chamfer=ch)):
- the pocket as the camera sees it: its centre with the insertion's camera error (sigma 0.8 mm
  per axis, clipped at 3 mm), its yaw with the insertion's yaw belief error (sigma 0.5 deg,
  clipped at 2 deg);
- the module's place in the hand as the cell believed it at the grasp (its believed centre
  under its believed grasp point), not where it really is after the pull;
- the fixed place (`--align on`): the hand turned so that the module's faces (believed square in
  the hand: the fingers square it) line up with the believed pocket, by the smallest turn
  (TestCellController.squared_yaw); `--align off` is today's place, turned to the pocket's
  bearing from the robot's base;
- ScriptedCell.place's moves: over the believed pocket at the carry height, straight down with
  the hand in closed loop on its believed target, released 4 mm over the pocket's floor, up.
`--filled`: the tray's other seven pockets hold modules (seated, ribs out) before the place.

Outcome after the hand has risen and 1 s of settling, by the cell's physical rule
(simulation/test_cell.pocket_holding): seated (in its pocket: on the floor, upright within 3 deg,
inside the walls), jammed (near its pocket but not in it: on a wall top or chamfer, or leaning),
tipped (> 10 deg), in or on a neighbour. The module-tray (and module-neighbour) normal force is
watched every 2 ms physics step during the place.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import GRIPPER_OPEN, camera_error, dump, tilt_deg  # noqa: E402
from pr_extract import POOL, SEED, Watch, seated_start, unload  # noqa: E402

import polypanda.environments.insertion as ins  # noqa: E402
from polypanda.control.ik import top_down_quat  # noqa: E402
from polypanda.control.scripted_cell import CUBE_HEIGHT  # noqa: E402
from polypanda.environments.insertion import InsertionConfig, InsertionEnv  # noqa: E402
from polypanda.simulation.contacts import contact  # noqa: E402
from polypanda.simulation.line import LineConfig  # noqa: E402
from polypanda.simulation.test_cell import (  # noqa: E402
    TestCellConfig,
    _add_tray,
    pocket_holding,
    tray_frame,
)
from polypanda.simulation.workcell import _yaw_quat  # noqa: E402

PARK = np.array([1.6, -1.6])          # where an unused neighbour waits (far off the bench's use)


def tray_config(clearance: float, chamfer: float) -> TestCellConfig:
    return TestCellConfig(dressing=False, tray_walls=True, tray_clearance=clearance,
                          tray_chamfer=chamfer)


def patch_scene(tc: TestCellConfig, filled: bool) -> None:
    """InsertionEnv's own bare scene, with the PASS tray (walls) added, and with `filled` eight
    free neighbour modules (40 x 40 x 60 mm, ribbed, stiff, as the line's parts)."""
    orig = ins.build_line_spec

    def build(cfg: LineConfig):
        spec = orig(cfg)
        _add_tray(spec, tc, "pass")
        if filled:
            rib = cfg.rib
            for j in range(len(tc.tray_pockets("pass"))):
                b = spec.worldbody.add_body(name=f"neighbour{j}", pos=[*PARK + [0.0, 0.1 * j],
                                                                       0.03])
                b.add_freejoint()
                kw = {**contact("stiff"), "rgba": [0.13, 0.14, 0.15, 1.0]}
                b.add_geom(name=f"neighbour{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=[0.02, 0.02, 0.03], mass=0.096, **kw)
                b.add_geom(name=f"neighbour{j}_rib", type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=[rib.proud / 2, rib.width / 2, rib.height / 2],
                           pos=[0.02 + rib.proud / 2, 0.0, -0.03 + rib.height / 2],
                           mass=0.096 * rib.proud * rib.width * rib.height / 0.000096,
                           **kw)                 # (the part's density: 96 g per 96 cm3)
        return spec

    ins.build_line_spec = build


class PlaceWatch:
    """Physics hook: the largest normal force between the module and the tray (and the
    neighbours), every physics step, by phase."""

    def __init__(self, env: InsertionEnv) -> None:
        m = env.model
        tray = m.body("pass_tray").id
        others = {b for b in range(m.nbody) if m.body_rootid[b] == tray}
        others |= {b for b in range(m.nbody) if m.body(b).name.startswith("neighbour")}
        self.env, self.phase, self.peak = env, "idle", {}
        self.other = np.isin(m.geom_bodyid, list(others))
        self.part = m.geom_bodyid == env.part.body
        self._f6 = np.zeros(6)

    def physics(self) -> None:
        m, d = self.env.model, self.env.data
        peak = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if ((self.part[c.geom1] and self.other[c.geom2])
                    or (self.part[c.geom2] and self.other[c.geom1])):
                mujoco.mj_contactForce(m, d, i, self._f6)
                peak = max(peak, abs(self._f6[0]))
        if peak > self.peak.get(self.phase, 0.0):
            self.peak[self.phase] = peak


def neighbours(env: InsertionEnv) -> list[int]:
    m = env.model
    return [m.body(f"neighbour{j}").id for j in range(8)
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"neighbour{j}") >= 0]


def seat_neighbours(env: InsertionEnv, tc: TestCellConfig, pocket: int) -> None:
    """Every pocket but `pocket` holds a module, seated on its floor, its rib pointing out."""
    m, d = env.model, env.data
    a = np.radians(tc.tray.angle)
    for j, b in enumerate(neighbours(env)):
        q = m.jnt_qposadr[m.body_jntadr[b]]
        v = m.jnt_dofadr[m.body_jntadr[b]]
        xy = PARK + [0.0, 0.1 * j] if j == pocket else tc.tray_pockets("pass")[j]
        d.qpos[q:q + 7] = [*xy, tc.tray_floor_top + 0.03 + 1e-4, *_yaw_quat(a)]
        d.qvel[v:v + 6] = 0.0
    mujoco.mj_forward(m, d)


TIPPED = 30.0        # deg: fallen over (a module leaning on its pocket's wall is jammed, not this)


def classify(held, pocket: int, tilt: float, on_neighbour: bool, local, tc) -> str:
    """seated (in its own pocket, by pocket_holding), neighbour (in another pocket, or resting
    on a neighbouring module), tipped (fallen over: tilt > TIPPED), jammed (near its pocket but
    not in it: held up on a wall's top or lead-in, or leaning on a wall), off (elsewhere)."""
    if held == pocket:
        return "seated"
    if held is not None or on_neighbour:
        return "neighbour"
    if tilt > TIPPED:
        return "tipped"
    if np.abs(np.asarray(local)[:2]).max() < 0.02 + tc.tray_clearance + tc.tray_wall + 0.005:
        return "jammed"
    return "off"


def place(env: InsertionEnv, tc: TestCellConfig, pocket: int, o_bel: np.ndarray,
          rng: np.random.Generator, align: bool, filled: bool) -> dict:
    ctl, d, part = env.ctl, env.data, env.part
    st = tc.tray
    a = np.radians(st.angle)
    p_true = np.asarray(tc.tray_pockets("pass")[pocket], float)
    err, err_yaw = camera_error(rng)
    p_bel = p_true + err
    nb = neighbours(env) if filled else []
    if filled:
        seat_neighbours(env, tc, pocket)
    watch = PlaceWatch(env)
    ctl.physics_hook = watch.physics
    t0 = float(d.time)
    watch.phase = "travel"
    ctl.drive_to(st.stop)
    ctl.swing_to(a)
    t_arrive = float(d.time)
    ref = {b: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b in nb}
    carry = ctl.carry_yaw(ctl.angle_of(p_bel))
    yaw = carry
    if align:      # the module's faces (square in the hand) to the believed pocket's sides
        yaw = carry + ((a + err_yaw - carry + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    watch.phase = "over"
    ctl.swing_to(ctl.angle_of(p_bel))
    ctl.move_joints(ctl._solve([p_bel[0], p_bel[1], ctl.config.carry_height],
                               top_down_quat(yaw), ctl.q_cmd))
    tcp = d.site_xpos[env.arm.tcp_site]
    Rt = d.site_xmat[env.arm.tcp_site].reshape(3, 3)
    bel = (Rt @ o_bel)[:2]                      # the believed module centre from the TCP
    offset = tcp[2] - d.xpos[part.body][2]
    rest = tc.tray_floor_top + CUBE_HEIGHT * 0.5
    z_to = rest + ctl.config.release_clearance + offset
    watch.phase = "descent"
    ctl.vertical(p_bel - bel, z_to, yaw)
    short = float(d.xpos[part.body][2] - (rest + ctl.config.release_clearance))
    watch.phase = "release"
    env.line.detach(part)
    ctl.grip = GRIPPER_OPEN
    ctl.step(ctl.config.grip_steps)
    ctl.vertical(d.site_xpos[env.arm.tcp_site][:2].copy(), ctl.config.carry_height, yaw)
    t_done = float(d.time)
    watch.phase = "settle"
    ctl.step(20)                                # 1 s
    ctl.physics_hook = None
    pos, R = d.xpos[part.body].copy(), d.xmat[part.body].reshape(3, 3).copy()
    origin, Rtray = tray_frame(tc, "pass", pocket)
    local = Rtray.T @ (pos - origin)
    myaw = float(np.arctan2(R[1, 0], R[0, 0]))
    rel_yaw = (myaw - a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    tilt = tilt_deg(d, part.body)
    held = pocket_holding(tc, "pass", pos, R, part.half_size[2])
    raised = float(pos[2] - rest)
    on_nb = False
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = env.model.geom_bodyid[c.geom1], env.model.geom_bodyid[c.geom2]
        if (b1 == part.body and b2 in nb) or (b2 == part.body and b1 in nb):
            on_nb = True
    outcome = classify(held, pocket, tilt, on_nb, local, tc)
    moved = [float(np.linalg.norm(d.xpos[b] - p0) * 1000) for b, (p0, _) in ref.items()]
    turned = [tilt_deg(d, b) for b in ref]
    peak = {k: round(v, 2) for k, v in watch.peak.items()}
    return {"pocket": pocket, "pocket_err_mm": [round(float(x) * 1000, 3) for x in err],
            "pocket_yaw_err_deg": round(float(np.degrees(err_yaw)), 3),
            "turn_deg": round(float(np.degrees(yaw - carry)), 3),
            "outcome": outcome, "held_in": held,
            "radial_mm": round(float(local[0]) * 1000, 3),
            "tangential_mm": round(float(local[1]) * 1000, 3),
            "raised_mm": round(raised * 1000, 3), "tilt_deg": round(tilt, 3),
            "yaw_deg": round(float(np.degrees(rel_yaw)), 3),
            "short_at_release_mm": round(short * 1000, 3),
            "peak": peak, "peak_place": round(max([v for k, v in watch.peak.items()
                                                    if k in ("descent", "release")] or [0.0]), 2),
            "time_place_s": round(t_done - t_arrive, 2), "time_total_s": round(t_done - t0, 2),
            "neighbour_moved_mm": round(max(moved), 3) if moved else None,
            "neighbour_tilt_deg": round(max(turned), 3) if turned else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clearance", type=float, required=True, help="mm per side")
    ap.add_argument("--chamfer", type=float, default=1.5, help="mm, 45 deg")
    ap.add_argument("--align", choices=("on", "off"), default="on")
    ap.add_argument("--pull", choices=("script", "compliant"), default="compliant")
    ap.add_argument("--filled", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tc = tray_config(a.clearance / 1000, a.chamfer / 1000)
    patch_scene(tc, a.filled)
    env = InsertionEnv(InsertionConfig(pick_pool=POOL))
    rows = []
    t_start = time.time()
    for i in range(a.start, a.start + a.n):
        ep = env.draw_episode(np.random.default_rng([SEED, i, 0]))
        start = seated_start(env, ep, np.random.default_rng([SEED, i, 1]))
        watch = Watch(env)
        env.ctl.physics_hook, env.ctl.control_hook = watch.physics, watch.control
        un = unload(env, ep, "camera", a.pull, np.random.default_rng([SEED, i, 2]), watch)
        env.ctl.physics_hook = env.ctl.control_hook = None
        o_bel = un.pop("_o_bel")
        row = {"i": i, "tester": ep["tester"], "start": start,
               "unload": {k: un[k] for k in ("held", "cleared", "final_tilt_deg", "o_bel_mm",
                                             "o_true_mm", "time_unload_s")}}
        if un["cleared"]:
            row["place"] = place(env, tc, i % 8, o_bel, np.random.default_rng([SEED, i, 3]),
                                 a.align == "on", a.filled)
        rows.append(row)
        p = row.get("place", {})
        print(f"{i} {ep['tester']} {p.get('outcome')} r={p.get('radial_mm')} "
              f"t={p.get('tangential_mm')} up={p.get('raised_mm')} tilt={p.get('tilt_deg')} "
              f"F={p.get('peak_place')} {time.time() - t_start:.0f}s", flush=True)
    dump(a.out, {"clearance_mm": a.clearance, "chamfer_mm": a.chamfer, "align": a.align,
                 "pull": a.pull, "filled": a.filled, "seed": SEED,
                 "tray": {k: getattr(tc, k) for k in ("tray_clearance", "tray_chamfer",
                                                     "tray_wall_height", "tray_wall",
                                                     "tray_friction", "tray_pitch")},
                 "rows": rows})


if __name__ == "__main__":
    main()
