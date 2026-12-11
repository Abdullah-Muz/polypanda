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
            self.after_tick()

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
            self.close()

    def after_tick(self) -> None:
        """After every control step (the controller's own work done): a frame every `every`."""
        if self._steps % self.every == 0:
            self.capture()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def capture(self) -> None:
        m = self.ctl.m
        if self._renderer is None:
            self._renderer = renderer(m, self.width, self.height)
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


def renderer(m: mujoco.MjModel, width: int, height: int, shadowsize: int | None = None
             ) -> mujoco.Renderer:
    """An off-screen renderer of `width` x `height` on model `m`, **leaving the model as it
    was**: the off-screen buffer's size (and the shadow map's) are the model's visual settings,
    read when a rendering context is made, so they are set for this one and put back at once
    (the cell's own cameras, made later, get exactly the context they would have had)."""
    g, q = m.vis.global_, m.vis.quality
    saved = (g.offwidth, g.offheight, q.shadowsize)
    g.offwidth, g.offheight = max(g.offwidth, width), max(g.offheight, height)
    if shadowsize is not None:
        q.shadowsize = shadowsize
    try:
        return mujoco.Renderer(m, height, width)
    finally:
        g.offwidth, g.offheight, q.shadowsize = saved


# --- v4.3 phase 5: the film of a whole shift (scripts/render_cell_video.py) -----------------------
def cell_views(cell) -> dict[str, tuple]:
    """The film's cameras (lookat, azimuth, elevation, distance), from the cell's own layout:
    the whole cell, the conveyor's pick point (the barcode read and the pick), each tester (its
    door, the insertion, the test, the unload), the vision station (the presentation) and the
    output side (the PASS tray, the REWORK tray, the FAIL bin: the place and the sort)."""
    px, py = (float(v) for v in cell.pick_xy)
    vx, vy = (float(v) for v in cell.vision_xy)
    out = {"overview": VIEW,
           "conveyor": ((px, py - 0.05, 0.08), -75.0, -48.0, 1.0),
           "inspect": ((vx, vy, 0.3), -50.0, -22.0, 0.85),
           "output": ((-1.15, 0.03, 0.05), 0.0, -52.0, 1.3)}
    xs = sorted(float(m.pocket_xyz()[0]) for m in cell.machines.values())
    for name, m in cell.machines.items():
        x, y, _ = (float(v) for v in m.pocket_xyz())
        # the end testers from their open side (along the rail), the middle one from above
        az = 0.0 if x == xs[0] else 180.0 if x == xs[-1] else -90.0
        el = -40.0 if az != -90.0 else -68.0
        out[f"tester:{name}"] = ((x, y + 0.08, 0.12), az, el, 1.0)
    return out


def view_of(what: str | None, tester: str | None) -> str:
    """Which camera shows activity `what` (at `tester`)."""
    if what == "fetch":
        return "conveyor"
    if what == "vision":
        return "inspect"
    if what in ("sort", "rework"):
        return "output"
    if what in ("open", "close", "insert", "unjam", "unload", "wait") and tester:
        return f"tester:{tester}"
    return "overview"


def camera(view: tuple) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    lookat, az, el, dist = view
    cam.lookat[:] = lookat
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    return cam


def featured_now(ctl, f: int, stack: list[tuple]) -> bool:
    """Whether the robot is working on module `f` now (the part filmed in real time): from the
    visit that fetches it (the shift's start for the first module: the first door) until its
    test starts (or it is sorted), and again from the moment its tester needs the robot with
    it inside and the robot is at that tester, until it is sorted."""
    if f >= len(ctl.records):
        return False
    rec = ctl.records[f]
    if rec.t_sorted is not None:
        return False
    if rec.t_taken is None:
        return ctl.taken == f and (f == 0 or any(w == "fetch" for w, _, _ in stack))
    if rec.t_test_start is None:
        return ctl.taken == f + 1                  # (loading it; or moved on: it is lost)
    if any(mod == f for _, _, mod in stack):
        return True
    m = ctl.cell.machines.get(rec.tester)
    return bool(m is not None and m.part is not None and ctl.record_of(m.part) is rec
                and ctl.needs_robot(rec.tester) and stack and stack[-1][1] == rec.tester)


@dataclass
class FilmRecorder(CellRecorder):
    """The film's recorder (v4.3 phase 5). Two streams of raw frames, no text on them (the
    captions, the timeline and the decisions are drawn afterwards, visualization/cell_film.py,
    from the frames' records and the shift's own logs):

    - "overview": the whole cell on a fixed grid of the shift's time, one frame every
      `speed / fps` simulated seconds (frame k at the first control step at or after
      t_start + k * speed / fps): the sped-up shift, the same grid in every shift, so two
      shifts of a seed line up frame by frame;
    - "featured": while the robot works on module `featured` (`featured_now`), a frame every
      1 / fps simulated seconds (real time) from the activity's own camera (`view_of`), with
      the vision camera's image (or the barcode scanner's, at the fetch) in a corner.

    `sink(stream, frame)` takes each frame as it is made (an MP4 writer); each frame's record
    (its time, what runs, whether learned or scripted, the decisions so far) is kept in
    `records`. Like CellRecorder it only reads: rendering reads the simulation's state, and the
    renderers are its own (the model's visual settings are put back: `renderer`)."""
    every: int = 1
    width: int = 960
    height: int = 540
    fps: int = 20
    speed: float = 20.0
    featured: int | None = 0
    max_featured_s: float = 300.0       # simulated s of real-time film at most
    sink: object = None
    quality: str = "fast"               # "fast": no shadows, reflections or antialiasing
    inset_scale: int = 2
    records: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._views: dict | None = None
        self._small: mujoco.Renderer | None = None
        self._t0: float | None = None
        self._k = 0                     # the next grid frame
        self._next_feat = -1.0
        self._feat_s = 0.0
        self._last_feat: float | None = None
        self.counts = {"overview": 0, "featured": 0}
        self.render_s = 0.0             # wall s spent rendering (and handing frames on)

    def label(self) -> str:
        if not self._stack and self.ctl.activities:
            return "SCRIPTED: the controller's own moves between the jobs"
        return super().label()

    def close(self) -> None:
        super().close()
        if self._small is not None:
            self._small.close()
            self._small = None

    def after_tick(self) -> None:
        ctl = self.ctl
        now = float(ctl.now)
        if self._t0 is None:
            self._t0 = now
        dt = self.speed / self.fps
        if now + 1e-9 >= self._t0 + self._k * dt:
            self._capture("overview", "overview", k=self._k)
            self._k = int(np.floor((now - self._t0) / dt + 1e-9)) + 1
        if self.featured is None or self._feat_s >= self.max_featured_s:
            return
        if featured_now(ctl, self.featured, self._stack):
            if self._last_feat is not None:
                self._feat_s += now - self._last_feat
            self._last_feat = now
            if now + 1e-9 >= self._next_feat:
                what, tester, _ = self._stack[-1] if self._stack else (None, None, None)
                self._capture("featured", view_of(what, tester))
                self._next_feat = now + 1.0 / self.fps
        else:
            self._last_feat = None

    # --- rendering -------------------------------------------------------------------------
    def _render(self, view: str) -> np.ndarray:
        ctl = self.ctl
        if self._renderer is None:
            self._renderer = renderer(ctl.m, self.width, self.height)
            self._views = cell_views(ctl.cell)
        r = self._renderer
        r.update_scene(ctl.d, camera(self._views[view]))
        if self.quality == "fast":
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return r.render().copy()

    def _camera_image(self, name: str) -> np.ndarray:
        """What cell camera `name` sees now, at its own resolution (as TestCell.camera_image,
        through this recorder's own renderer)."""
        ctl = self.ctl
        if self._small is None:
            px = ctl.cell.cell_config.camera_px
            self._small = renderer(ctl.m, px, px)
        r = self._small
        r.update_scene(ctl.d, camera=name)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return r.render().copy()

    def _capture(self, stream: str, view: str, k: int | None = None) -> None:
        import time
        start = time.perf_counter()
        try:
            self._capture_(stream, view, k)
        finally:
            self.render_s += time.perf_counter() - start

    def _capture_(self, stream: str, view: str, k: int | None) -> None:
        ctl = self.ctl
        frame = self._render(view)
        what, tester, module = self._stack[-1] if self._stack else (None, None, None)
        inset = None
        if stream == "featured" and what in ("vision", "fetch"):
            inset = "vision" if what == "vision" else "scanner"
            frame = with_corner(frame, self._camera_image(inset), self.inset_scale,
                                f"{inset} camera")
        slot = SLOT_OF.get(what)
        actor = getattr(ctl.slot_actor(slot), "name", None) if slot else None
        self.records.append({
            "stream": stream, "i": self.counts[stream], "k": k, "t": round(float(ctl.now), 3),
            "view": view, "what": what, "tester": tester, "module": module, "slot": slot,
            "actor": actor, "learned": learned(ctl.slot_actor(slot)) if slot else False,
            "caption": self.label(), "decisions": len(getattr(ctl, "decisions", []) or []),
            "inset": inset})
        self.counts[stream] += 1
        if self.sink is not None:
            self.sink(stream, frame)
        else:
            self.frames.append(frame)
            self.labels.append(self.records[-1]["caption"])


def with_corner(frame: np.ndarray, image: np.ndarray, scale: int, title: str) -> np.ndarray:
    """`frame` with a small camera `image` (scaled `scale` times, nearest) in its top right
    corner, titled."""
    from PIL import Image, ImageDraw
    big = Image.fromarray(image).resize((image.shape[1] * scale, image.shape[0] * scale),
                                        Image.NEAREST)
    out = Image.fromarray(frame)
    pad = 10
    x0 = out.width - big.width - pad
    out.paste(big, (x0, pad))
    d = ImageDraw.Draw(out)
    d.rectangle([x0 - 1, pad - 1, x0 + big.width, pad + big.height], outline=(0, 230, 255))
    d.rectangle([x0, pad + big.height, x0 + big.width, pad + big.height + 18], fill=(0, 0, 0))
    d.text((x0 + 5, pad + big.height + 3), title, fill=(255, 255, 255))
    return np.asarray(out)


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
