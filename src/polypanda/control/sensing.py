"""v4.2: realistic sensing for the cell's scripted jobs (docs/v4_2_plan.md section 3, item 1;
docs/v4_2_baselines.md).

v4.1's scripts read a module's pose from the simulator wherever they need it (the pick off the
belt, the unload out of a nest, the module's place in the hand, the presentation's wrist turn),
and the place aims at the pocket's true centre while tracking the module's true position. Under
**realistic sensing** each of these is an estimate instead:

- **a camera's estimate of a pose** (`CameraModel`, the insertion's camera belief,
  environments/insertion.InsertionVariationConfig): the true position with a horizontal error,
  normal sigma 0.8 mm per axis, clipped at 3 mm radially, and the true yaw with an error, normal
  sigma 0.5 deg, clipped at 2 deg; heights are the cell's programmed ones (the bench, a nest's
  floor, the belt), so the true height is kept. It is used for the module on the belt (the pick),
  the module seated in a nest (the unload), and a tray's pocket (the place).
- **the module's place in the hand** (`InHand`), from the grasp: where the grasp was aimed (the
  module's believed centre) as seen from the hand when the fingers closed (the robot's own
  kinematics), along the finger pads; across them the closing fingers centre it (the gripper's
  fingers are coupled), so the belief there is the hand's centre. Its yaw is believed square to
  the fingers (they square it), with the rib on the face the grasp was aimed to put it on.
  Nothing is measured again later: the cell carries this belief to the place and the
  presentation (the probes found a second camera look adds error, docs/v4_2_probes.md).

The draws come from a stream of their own (control/test_cell.TestCellController.sense_rng), so the
controller's v4.1 streams (its nest camera, the images, a learned skill's sensors) are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from polypanda.control.ik import closing_yaw
from polypanda.simulation.scenes import CubeIndices, cube_yaw

SENSING = ("truth", "realistic")


@dataclass(frozen=True)
class CameraModel:
    """A camera's error on a pose: the insertion's camera belief (InsertionVariationConfig's
    camera_xy, camera_xy_clip, camera_yaw, camera_yaw_clip)."""
    xy: float = 0.0008            # m, sigma per horizontal axis
    xy_clip: float = 0.003        # m, radially
    yaw: float = 0.5              # deg, sigma
    yaw_clip: float = 2.0         # deg

    def draw(self, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        """(the horizontal error (m, world x and y), the yaw error (rad)): three normal draws,
        in the order InsertionEnv.draw_episode draws its camera error."""
        e = rng.normal(0.0, self.xy, 2)
        r = float(np.linalg.norm(e))
        if r > self.xy_clip:
            e *= self.xy_clip / r
        yaw = float(np.clip(rng.normal(0.0, self.yaw), -self.yaw_clip, self.yaw_clip))
        return e, math.radians(yaw)

    def see(self, d, part: CubeIndices, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        """A camera's estimate of `part`'s pose: (centre (x, y, z), its rib's yaw (rad)), the
        true ones with an error drawn from `rng` (the height kept)."""
        e, yaw = self.draw(rng)
        c = d.xpos[part.body].copy()
        c[:2] += e
        return c, cube_yaw(d, part) + yaw


@dataclass(frozen=True)
class InHand:
    """What the cell believes of a held module's place in the hand: its centre in the TCP frame
    (m) and its rib's direction from the hand's closing direction (rad, a multiple of pi/2)."""
    offset: np.ndarray
    rib: float


def in_hand_from_grasp(ctl, centre, rib: float, tcp_pose=None) -> InHand:
    """The belief of a module just gripped (called at the grip, the fingers closed): the grasp
    aimed at the module's believed `centre` with its rib believed at yaw `rib` (world). Its
    place along the pads: the believed centre seen from the TCP; across the pads (the TCP's y,
    the fingers' closing axis): centred; its rib: square to the fingers, on the nearest face.
    `tcp_pose`: the TCP's (position, rotation matrix) from which the module still sat where the
    grasp aimed (a learned pick's, CellPickEnv.grip_tcp_pose: its policy acts on every step of
    the 0.6 s grasp cycle, and the belief is recorded only at the cycle's end, when the grasp
    assist engages, by when the hand may have carried the module on); None: the TCP now (a
    scripted grasp holds the hand still while the fingers close)."""
    if tcp_pose is None:
        tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
        R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    else:
        tcp = np.asarray(tcp_pose[0], dtype=float)
        R = np.asarray(tcp_pose[1], dtype=float).reshape(3, 3)
    offset = R.T @ (np.asarray(centre, dtype=float) - tcp)
    offset[1] = 0.0
    rel = rib - closing_yaw(R)
    return InHand(offset, float(round(rel / (np.pi / 2)) % 4 * (np.pi / 2)))


def in_hand_truth(ctl, part: CubeIndices) -> InHand:
    """The held module's true place in the hand (the simulator's), as an InHand."""
    tcp = ctl.d.site_xpos[ctl.arm.tcp_site]
    R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    rel = cube_yaw(ctl.d, part) - closing_yaw(R)
    return InHand(R.T @ (ctl.d.xpos[part.body] - tcp), float(rel % (2 * np.pi)))


def believed_centre(ctl, belief: InHand) -> np.ndarray:
    """Where the held module's centre is believed to be now (world)."""
    R = ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)
    return ctl.d.site_xpos[ctl.arm.tcp_site] + R @ belief.offset


def believed_rib(ctl, belief: InHand) -> float:
    """Which way the held module's rib is believed to face now (rad, world)."""
    return closing_yaw(ctl.d.site_xmat[ctl.arm.tcp_site].reshape(3, 3)) + belief.rib
