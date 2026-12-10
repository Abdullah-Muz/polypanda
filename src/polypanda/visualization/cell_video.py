"""v4.3: the full-process video's recorder (docs/v4_3_plan.md section 9; scaffolding, phase 2).

`CellRecorder(ctl)` films a TestCellController's shift: every `every`-th control step it renders
the cell from a fixed camera (off-screen, the cell's own model and data: MUJOCO_GL=egl as the
cell's shifts run) and writes over it **what is running and whether it is learned or
scripted**. It is off unless attached, and it only reads the simulation: it is called after the
controller's own per-step work (the testers' cycles, the logs, the watches), renders, and returns;
a shift recorded moves exactly as one that is not (tests/test_cell_video.py).

**Captions (amendment 1, section 13: the claim and the video say what is scripted).** Each
motion is labelled by the actor in its slot: a trained policy ("run:...") is "LEARNED (PPO)", any
other actor "SCRIPTED"; the **presentation is scripted in every v4.2 cell** and is labelled
"SCRIPTED: presentation to the vision camera (the learned one was stopped, v4.2)" while it runs.
The rail drives, the waits and the operator's work are labelled as what they are. With
`scheduler="policy"` the last decision is shown ("scheduler (learned): serve TB; svf: TC").

The video itself (section 9: one module through the cell, then a sped-up shift beside the
scripted cell) is phase 5, rendered from a development seed with training seed 0; here only the
recorder, its captions and `write_mp4` (imageio, the `media` dependency group).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

# what each activity of the controller is, and which slot's actor does it
SLOT_OF = {"fetch": "pick", "unload": "unload", "vision": "present", "sort": "place",
           "rework": "place", "insert": "insertion", "unjam": "insertion",
           "open": "door", "close": "door"}
SKILL = {"pick": "pick off the conveyor", "unload": "unload from the nest",
         "present": "presentation to the vision camera", "place": "place (sort)",
         "insertion": "insertion into the nest", "door": "door"}
OTHER = {"drive": "SCRIPTED: rail drive to {tester}", "wait": "waiting for {tester}'s test",
         None: "SCRIPTED"}
SCRIPTED_NOTE = {"present": " (the learned one was stopped, v4.2)"}
VIEW = ((-0.6, 0.0, 0.05), 90.0, -52.0, 2.05)        # scripts/render_test_cell.py "overview"


def learned(actor) -> bool:
    return str(getattr(actor, "name", "")).startswith("run:")


def caption_of(ctl, what: str | None, tester: str | None) -> str:
    """The on-screen label of activity `what` at `tester` (module doc)."""
    slot = SLOT_OF.get(what)
    if slot is None:
        return OTHER.get(what, "SCRIPTED: {what}").format(tester=tester or "", what=what)
    at = f" ({tester})" if tester else ""
    if slot == "door" and tester and ctl.cell.spots[tester].kind == "pneumatic":
        return f"cell signal: pneumatic lid {what}{at}"
    actor = ctl.slot_actor(slot)
    if learned(actor):
        return f"LEARNED (PPO): {SKILL[slot]}{at}"
    return f"SCRIPTED: {SKILL[slot]}{SCRIPTED_NOTE.get(slot, '')}{at}"


@dataclass
class CellRecorder:
    ctl: object
    every: int = 10                     # control steps (50 ms) per frame
    width: int = 640
    height: int = 360
    view: tuple = VIEW
    title: str = ""
    frames: list[np.ndarray] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._stack: list[tuple] = []
        self._steps = 0
        self._renderer: mujoco.Renderer | None = None
        self._saved: dict = {}

    # --- what is running ----------------------------------------------------------------------
    def label(self) -> str:
        if not self._stack:
            return "SCRIPTED: the cell starts" if not self.ctl.activities else "SCRIPTED"
        what, tester, _ = self._stack[-1]
        return caption_of(self.ctl, what, tester)

    def decision(self) -> str | None:
        d = getattr(self.ctl, "decisions", None)
        if not d:
            return None
        last = d[-1]
        return f"scheduler (learned): serve {last['tester']}; svf: {last['svf']}"

    # --- hooks (only reads; the controller's own step work runs first) -----------------------
    @contextmanager
    def attached(self):
        """Record while inside."""
        ctl = self.ctl
        doing, tick = ctl.doing, ctl._tick
        self._saved = {"doing": doing, "_tick": tick, "on_step": ctl.on_step}

        @contextmanager
        def doing_(what, tester=None, module=None):
            self._stack.append((what, tester, module))
            try:
                with doing(what, tester, module):
                    yield
            finally:
                self._stack.pop()

        def tick_(exclude=None):
            tick(exclude)
            self._steps += 1
            if self._steps % self.every == 0:
                self.capture()

        ctl.doing, ctl._tick = doing_, tick_
        if ctl.on_step == tick:
            ctl.on_step = tick_
        try:
            yield self
        finally:
            for k in ("doing", "_tick"):
                if k in ctl.__dict__:
                    delattr(ctl, k)
            ctl.on_step = self._saved["on_step"]
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None

    def capture(self) -> None:
        m = self.ctl.m
        if self._renderer is None:
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
            m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
            self._renderer = mujoco.Renderer(m, self.height, self.width)
            self._cam = mujoco.MjvCamera()
            lookat, az, el, dist = self.view
            self._cam.lookat[:] = lookat
            self._cam.azimuth, self._cam.elevation, self._cam.distance = az, el, dist
        self._renderer.update_scene(self.ctl.d, self._cam)
        label = self.label()
        lines = [label, f"t = {self.ctl.now:6.1f} s"]
        if (dec := self.decision()) is not None:
            lines.append(dec)
        if self.title:
            lines.insert(0, self.title)
        self.frames.append(captioned(self._renderer.render().copy(), lines))
        self.labels.append(label)


def captioned(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """`frame` with `lines` written over its top left on a dark band."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    size = max(10, img.height // 24)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    y = 6
    for text in lines:
        box = draw.textbbox((8, y), text, font=font)
        draw.rectangle((box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2), fill=(0, 0, 0, 150))
        draw.text((8, y), text, font=font, fill=(255, 255, 255))
        y = box[3] + 6
    return np.asarray(img)


def write_mp4(frames: list[np.ndarray], path: str | Path, fps: int = 20) -> Path:
    """The frames as an MP4 (needs imageio and imageio-ffmpeg: `uv sync --group media`)."""
    import imageio.v2 as imageio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    return path
