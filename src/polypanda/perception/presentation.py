"""v4.2: what the vision camera sees of a presented module, from geometry alone (no rendering):
the presentation skill's reward, its training judgement, and the premise the cell's inspection
rule needs (docs/v4_2_present_env.md; environments/cell_present.py).

**Why the rule alone cannot judge a presentation.** The cell's inspection rule
(perception/inspection.py) reads only colours inside a central window of the vision camera's
image. It assumes the robot shows the module's front at the fixed pose the cell computes, so that
the window lies on the front, clear of the fingers, the palm and the background. Measured
(docs/v4_2_present_env.md section 3): turn the wrist 20 deg off, or swing the base 5 deg off, and
the window fills with a white finger or the robot's white links: the rule reads 60-100 % white, a
"label", with no label in the window at all (a module with a missing label would pass as
labelled). A learned presentation must therefore be judged on that premise too.

`PresentationView(cell)` casts one ray from the vision camera through the centre of every pixel
of the rule's window (MuJoCo's ray cast on the drawn geoms, mj_multiRay; about 1 ms for the 1512
pixels) and projects the module's label-and-mark layout into the image:

- `front`: the share of the window's pixels that land on the module's **front** (its housing's
  front face or anything drawn on it: the label, the barcode, a mark, the board edge);
- `label`: the share that land on the **label's white** (not a bar of the barcode);
- `finger`: the share that land on the hand or the fingers;
- `layout_in`: the label and the largest red mark project wholly inside the window (so a defect
  could be seen);
- `face_deg`: the angle between the front's outward normal and the direction to the camera
  (24-25 deg when presented square: the camera looks 25 deg down at it);
- `turn_deg`: that angle's horizontal part (the front's yaw off the camera's bearing);
- `label_uv`: the label's centre in the image, in window half-sizes from the window's centre
  (x to the right, y down).

**The premise** (`premise`): the window on the front (`front` at least `front_min`), the layout in
the window. **The geometric label call** (`label_seen`, the proxy for the rendered rule): the
premise, and the label's white share at least the rule's `label_min` once the label's lighting is
counted: the camera's own light falls on the front at the angle `face_deg`, and a white label
under it renders under the rule's white threshold beyond `max_face_deg` (fitted to the renders,
docs/v4_2_present_env.md section 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from polypanda.perception.inspection import RULE, InspectionRule
from polypanda.simulation.test_cell import (
    FRONT_UP,
    HIDDEN_GROUP,
    MARK_HALF,
    TestCell,
)

LABEL_C = FRONT_UP + 0.005          # m: the label's centre over the front's centre
LABEL_HALF = (0.014, 0.008)         # m: its half width and half height
MARK_C = FRONT_UP - 0.012           # m: the red mark's centre (its largest: MARK_HALF)


@dataclass(frozen=True)
class ViewConfig:
    """The geometric view's limits."""
    front_min: float = 0.98         # share of the window on the module's front (the rule's premise;
    #                                 2 % for the pixels on the front's edge)
    max_face_deg: float = 45.0      # deg: beyond this the label's white renders under the rule's
    #                                 threshold (the camera's own light at a slant; fitted)
    cutoff: float = 1.0             # m: rays further than this see nothing


class PresentationView:
    """The vision camera's view of a held module, by ray casting (see the module's docstring)."""

    def __init__(self, cell: TestCell, rule: InspectionRule = RULE,
                 config: ViewConfig | None = None) -> None:
        self.cell, self.rule = cell, rule
        self.config = config or ViewConfig()
        m = cell.model
        cam = cell.cell_config.camera("vision")
        self.cam_pos = np.asarray(cam.pos, dtype=float)
        self.cam_R = cam.rotation()
        intr = cam.intrinsics
        self.f, self.w, self.h = intr.fy, intr.width, intr.height
        mw = int(self.w * (1 - rule.window[0]) / 2)
        mh = int(self.h * (1 - rule.window[1]) / 2)
        self.window = (mw, self.w - mw, mh, self.h - mh)     # columns, rows (row 0 at the top)
        rays = intr.rays()[mh:self.h - mh, mw:self.w - mw].reshape(-1, 3)
        dirs = rays @ self.cam_R.T
        self.dirs = (dirs / np.linalg.norm(dirs, axis=1, keepdims=True)).astype(np.float64)
        self.n = len(self.dirs)
        self._vec = np.ascontiguousarray(self.dirs.reshape(-1))
        self._geom = np.zeros(self.n, dtype=np.int32)
        self._dist = np.zeros(self.n, dtype=np.float64)
        # the renderer's groups (0-2), not the hidden one (a hidden mark or label)
        self._groups = np.array([g != HIDDEN_GROUP and g < 3 for g in range(6)], dtype=np.uint8)
        hand_root = m.body_rootid[m.body("hand").id]
        self._hand_bodies = np.array([m.body_rootid[b] == hand_root and b >= m.body("hand").id
                                      for b in range(m.nbody)])
        self._label = {cell.cubes[k].body: cell.looks[k].label[0] for k in range(len(cell.cubes))}

    # --- the image's geometry ---------------------------------------------------------------
    def pixel(self, p) -> np.ndarray:
        """World point `p` in the image (column, row; row 0 at the top), in pixels."""
        c = self.cam_R.T @ (np.asarray(p, dtype=float) - self.cam_pos)
        return np.array([self.w / 2 + self.f * c[0] / -c[2], self.h / 2 - self.f * c[1] / -c[2]])

    def window_uv(self, p) -> np.ndarray:
        """World point `p` in the window: half-sizes from its centre (x right, y down)."""
        u0, u1, v0, v1 = self.window
        px = self.pixel(p)
        return np.array([(px[0] - (u0 + u1) / 2) / ((u1 - u0) / 2),
                         (px[1] - (v0 + v1) / 2) / ((v1 - v0) / 2)])

    def inside(self, p) -> bool:
        u0, u1, v0, v1 = self.window
        px = self.pixel(p)
        return bool(u0 <= px[0] <= u1 and v0 <= px[1] <= v1)

    @staticmethod
    def front_point(pos, R, half, x: float, z: float) -> np.ndarray:
        """A point on a module's front (its local -y face) at (x along its local -x as seen from
        the front, z up from its centre), world."""
        return np.asarray(pos) + np.asarray(R) @ np.array([-x, -float(half[1]), z])

    def layout(self, pos, R, half) -> list[np.ndarray]:
        """The corners of the label and of the largest red mark on a module's front (world)."""
        pts = []
        for cz, hx, hz in ((LABEL_C, *LABEL_HALF), (MARK_C, *MARK_HALF)):
            for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                pts.append(self.front_point(pos, R, half, sx * hx, cz + sz * hz))
        return pts

    def front_angles(self, pos, R, half) -> tuple[float, float]:
        """The front's outward normal against the direction to the camera from the label's
        centre: (the whole angle, its horizontal part: the front's yaw off the camera's
        bearing, signed), deg."""
        n = -np.asarray(R)[:, 1]
        c = self.front_point(pos, R, half, 0.0, LABEL_C)
        to = self.cam_pos - c
        face = float(np.degrees(np.arccos(np.clip(n @ to / np.linalg.norm(to), -1.0, 1.0))))
        cross, dot = n[0] * to[1] - n[1] * to[0], n[0] * to[0] + n[1] * to[1]
        turn = float(np.degrees(np.arctan2(cross, dot)))
        return face, turn

    # --- the view ------------------------------------------------------------------------------
    def look(self, data: mujoco.MjData, part) -> dict:
        """What the camera sees of module `part` now (see the module's docstring)."""
        m, d = self.cell.model, data
        mujoco.mj_multiRay(m, d, self.cam_pos, self._vec, self._groups, 0, -1, self._geom,
                           self._dist, None, self.n, self.config.cutoff)
        g = self._geom
        hit = g >= 0
        body = np.where(hit, m.geom_bodyid[np.maximum(g, 0)], -1)
        pos, R = d.xpos[part.body], d.xmat[part.body].reshape(3, 3)
        half = part.half_size
        on = hit & (body == part.body)
        pts = self.cam_pos + self._dist[:, None] * self.dirs
        local_y = (pts - pos) @ R[:, 1]
        front = on & (local_y <= -float(half[1]) + 0.001)
        label = front & (g == self._label[part.body])
        finger = hit & self._hand_bodies[np.maximum(body, 0)]
        face, turn = self.front_angles(pos, R, half)
        layout_in = all(self.inside(p) for p in self.layout(pos, R, half))
        uv = self.window_uv(self.front_point(pos, R, half, 0.0, LABEL_C))
        out = {"front": float(front.mean()), "label": float(label.mean()),
               "finger": float(finger.mean()), "layout_in": bool(layout_in),
               "face_deg": face, "turn_deg": turn, "label_uv": uv}
        out["premise"] = bool(out["front"] >= self.config.front_min and layout_in)
        out["label_seen"] = bool(out["premise"] and face <= self.config.max_face_deg
                                 and out["label"] >= self.rule.label_min)
        return out
