"""Record a v4.2 whole-cell shift clip (PROTOTYPE): the learned cell beside the scripted cell on
the same shift (same seed, same modules), sped up, synchronised by simulated time.

Usage (one process at a time; the integration venv's python, PYTHONPATH=src:scripts):
  MUJOCO_GL=egl python scripts/record_v42_shift.py --seed 551000 --n 5 \\
      --visit-times-learned results/v4/v42_cell/smoke/visit_times_v42_seed0.json \\
      --visit-times-scripted results/v4/v42_cell/smoke/visit_times_fair.json \\
      --out media/shift_proto [--speed 20] [--fps 30] [--gif] [--ffmpeg <path>] [--dry-run]

Each pane is one shift of a named cell (configs/v42_cells.yaml, evaluation/v42_cell.py; default
the learned `v42_seed0` and the scripted `fair`), run exactly as scripts/run_v42_cell.py runs it
(run_kwargs, build_kwargs, evaluation/test_cell.run_shift, svf with the given visit times) in a
process of its own (one torch thread). The only addition is a frame grabber on the controller's
control-step hook (TestCellController._tick, which every actor's stepping reaches, the learned
envs' and the door's included): once the shift has started, whenever the simulated clock has
passed the next frame time (every speed/fps simulated seconds), it copies the cell's MjData into
a data of its own (mj_copyData: the simulation's data is only read) and renders that from a fixed
free camera on the simulation's own model (the bare v4.2 cell, electronics theme; the model's
offscreen buffer is enlarged only while the renderer is created and then restored, and the
renderer's scene has no shadows or reflections). Frames are JPEGs on disk, with the simulated
time of each.

The check (before a frame is composed): each pane's shift is run again WITHOUT the grabber, in a
fresh process, and its whole record (config, KPIs, every module's record, every event, the door
log, the activities, the testers' timeline) must equal the rendered run's; otherwise the script
stops (nothing composed). With --reference CELL=PATH a pane is compared instead with that shift
(same seed) in a committed scripts/run_v42_cell.py result, and not run again.

The clip (1920x1080, --fps, by default 30 fps at 20x: a frame every 0.667 s simulated): the two
panes at the same simulated time (a pane whose shift has ended holds its last frame), a shared
shift clock, per pane the modules sorted (PASS or FAIL, the KPI `sorted`) so far of the shift's,
counters of failures, operator interventions and modules not tested, and a ticker of those events
(from the shift's own record: `events`, the modules' `sorted_to`/`t_sorted`). Then an end card
with each shift's own KPIs (modules/h, sorted, shift time, not tested, operator interventions,
failures, sorted correctly). Every number drawn comes from the shift's result, which equals the
unrendered run's.

Seeds: the throwaway range 551000-556999 (prototypes) or development seeds 4-99. The final shifts
(2001-2006) and v4.1's (1001-1006) are REFUSED: this prototype never renders a final shift (the
release clip's plan, which replays a committed final shift against its own result: README of the
preview). Writes <out>.mp4, <out>_report.json (KPIs, the check, render costs), <out>_records.json
(each pane's whole record and frame times), <out>_mid.png, <out>_end_card.png (and <out>.gif
with --gif), and the panes' frames under <out>_frames/ (deleted unless --keep-frames).
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import shutil
import subprocess
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

# --- the look (record_v42_clip.py's, v42-figures branch) ------------------------------------------
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BLUE, ORANGE, GREEN, RED = (40, 110, 210), (225, 120, 20), (30, 140, 60), (180, 40, 40)
AMBER, GREY = (200, 140, 20), (110, 115, 125)
BG = (24, 26, 30)
W, H = 1920, 1080          # the canvas
PW, PH = 952, 714          # one panel
TOP = 150                  # the panels' top edge
CRF = 10                   # libx264 crf: imageio's quality=8, as record_v42_clip.py writes it
# the whole cell from above the front, looking at the robot's base (lookat x, y, z; azimuth,
# elevation in deg; distance in m); --camera overrides
CAMERA = {"lookat": [-0.25, 0.05, 0.15], "azimuth": 180.0, "elevation": -55.0, "distance": 2.1}

THROWAWAY = range(551000, 557000)       # prototype seeds, never a result
RECORD_KEYS = ("config", "kpis", "modules", "events", "doors", "activities", "timeline")
ROUTINE = ("tray swap", "rework collected")   # evaluation/test_cell.ROUTINE (not interventions)


def seed_problems(seed: int) -> list[str]:
    from polypanda.evaluation import v42_cell as vc
    if seed in vc.FINAL_SEEDS:
        return [f"seed {seed} is a v4.2 final shift's: this prototype never renders a final shift"]
    if seed in vc.V41_FINAL_SEEDS:
        return [f"seed {seed} is a v4.1 final shift's: never"]
    if seed in THROWAWAY:
        return []
    return vc.dev_seed_problems([seed])


# --- the grabber, inside the shift's process ------------------------------------------------------
class Grabber:
    """Called after every control step (the controller's `_tick`): renders a frame whenever the
    simulated time since the shift's start has passed the next frame time. It reads the
    simulation (mj_copyData into its own MjData) and never writes it."""

    def __init__(self, folder: str, frame_dt: float, camera: dict, quality: int = 92) -> None:
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frame_dt, self.camera, self.quality = frame_dt, camera, quality
        self.renderer = self.data = self.cam = None
        self.next: float | None = None
        self.t0: float | None = None
        self.meta: list[list] = []           # [index, simulated s since the shift's start]
        self.seconds = 0.0                   # wall time spent grabbing (render + JPEG)
        self.render_seconds = 0.0            # of which rendering alone

    def _setup(self, ctl) -> None:
        import mujoco
        m = ctl.m
        vis = m.vis.global_
        ow, oh = vis.offwidth, vis.offheight
        vis.offwidth, vis.offheight = max(ow, PW), max(oh, PH)
        try:
            self.renderer = mujoco.Renderer(m, PH, PW)
        finally:                                     # the model as it was (render-only fields)
            vis.offwidth, vis.offheight = ow, oh
        self.data = mujoco.MjData(m)
        c = mujoco.MjvCamera()
        c.lookat[:] = self.camera["lookat"]
        c.azimuth, c.elevation = self.camera["azimuth"], self.camera["elevation"]
        c.distance = self.camera["distance"]
        self.cam = c

    def render(self, ctl) -> np.ndarray:
        import mujoco
        if self.renderer is None:
            self._setup(ctl)
        mujoco.mj_copyData(self.data, ctl.m, ctl.d)
        r = self.renderer
        r.update_scene(self.data, self.cam)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return r.render()

    def __call__(self, ctl, final: bool = False) -> None:
        t0 = ctl.__dict__.get("t_start")
        if t0 is None:                               # (before the shift's start)
            return
        now = float(ctl.d.time)
        if self.next is None:
            self.t0, self.next = t0, t0
        if not final and now < self.next - 1e-9:
            return
        if final and self.meta and abs(self.meta[-1][1] - round(now - t0, 4)) < 1e-9:
            return
        tic = time.perf_counter()
        img = self.render(ctl)
        self.render_seconds += time.perf_counter() - tic
        k = len(self.meta)
        Image.fromarray(img).save(self.dir / f"{k:06d}.jpg", quality=self.quality)
        self.meta.append([k, round(now - t0, 4)])
        while self.next <= now + 1e-9:
            self.next += self.frame_dt
        self.seconds += time.perf_counter() - tic

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def recording_controller(base: type, grab: Grabber) -> type:
    """`base` (TestCellController) with `grab` after every control step and once at the end."""

    class Recording(base):
        def _tick(self, exclude: str | None = None) -> None:
            super()._tick(exclude)
            grab(self)

        def run_shift(self, truths, seed: int = 0, max_time: float | None = None) -> None:
            super().run_shift(truths, seed=seed, max_time=max_time)
            grab(self, final=True)

    Recording.__name__ = Recording.__qualname__ = "Recording" + base.__name__
    return Recording


def shift_worker(job: dict) -> dict:
    """One shift of `job["cell"]`, as scripts/run_v42_cell.py runs it, with the grabber when
    `job["render"]` is set. Runs in a process of its own."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch

    from polypanda.evaluation import test_cell as etc
    from polypanda.evaluation import v42_cell as vc
    torch.set_num_threads(1)
    cell = vc.resolve(job["cell"], candidates=job["candidates"])
    kw = vc.run_kwargs(cell, job["n"], job["seed"], "svf", job["visit_times"])
    if job.get("max_time") is not None:
        kw["max_time"] = job["max_time"]
    grab = None
    if job.get("render"):
        grab = Grabber(**job["render"])
        etc.TestCellController = recording_controller(etc.TestCellController, grab)
    t = time.perf_counter()
    out = etc.run_shift(**vc.build_kwargs(kw))
    wall = time.perf_counter() - t
    res = {"cell": cell.as_dict(), "wall_s": round(wall, 2),
           "record": json.loads(json.dumps({k: out[k] for k in RECORD_KEYS}, default=str))}
    if grab is not None:
        res |= {"frames": grab.meta, "t0": grab.t0, "grab_s": round(grab.seconds, 2),
                "render_only_s": round(grab.render_seconds, 2)}
        grab.close()
    return res


def run_in_process(job: dict) -> dict:
    with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        return pool.apply(shift_worker, (job,))


def differences(a: dict, b: dict) -> list[str]:
    """The record keys whose content differs (and, for the KPIs, which KPIs)."""
    out = []
    for k in RECORD_KEYS:
        if a.get(k) != b.get(k):
            if k == "kpis" and isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
                out += [f"kpis.{x}" for x in sorted(set(a[k]) | set(b[k]))
                        if a[k].get(x) != b[k].get(x)]
            else:
                out.append(k)
    return out


def reference_record(path: Path, cell: str, seed: int, n: int) -> dict:
    """The shift `seed` of `cell` in a committed scripts/run_v42_cell.py result."""
    d = json.loads(path.read_text())
    if d.get("cell", {}).get("name") != cell:
        raise ValueError(f"{path} is cell {d.get('cell', {}).get('name')!r}, not {cell!r}")
    shifts = [s for s in d["shifts"] if s["config"]["seed"] == seed]
    if len(shifts) != 1 or shifts[0]["config"]["n"] != n:
        raise ValueError(f"{path} has no shift of seed {seed} with {n} modules")
    return json.loads(json.dumps({k: shifts[0][k] for k in RECORD_KEYS}, default=str))


# --- the overlays, from the shift's own record ----------------------------------------------------
def mmss(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def timeline_of(rec: dict, t0: float) -> dict:
    """Each pane's counted events over simulated time since the shift's start."""
    sorted_t = sorted(m["t_sorted"] - t0 for m in rec["modules"] if m["judged"])
    ticker = []
    for e in rec["events"]:
        t = e["t"] - t0
        mod = f" (module {e['module'] + 1})" if e.get("module") is not None else ""
        if e["stage"] == "operator":
            kind = "routine" if e["why"] in ROUTINE else "operator"
            ticker.append((t, kind, f"OPERATOR: {e['why']}{mod}" if kind == "operator"
                           else f"operator: {e['why']}"))
        else:
            where = f" at {e['tester']}" if e.get("tester") else ""
            ticker.append((t, "failure", f"{e['stage'].replace('_', ' ')} failed{where}{mod}"))
    for m in rec["modules"]:
        if m["sorted_to"] == "rework_tray" and m["t_sorted"] is not None:
            ticker.append((m["t_sorted"] - t0, "not_tested",
                           f"NOT TESTED: module {m['index'] + 1} "
                           f"({(m['rework_reason'] or '').replace('_', ' ')}) to rework"))
    ticker.sort(key=lambda x: x[0])
    return {"sorted": sorted_t, "ticker": ticker, "n": len(rec["modules"]),
            "end": rec["kpis"]["shift_s"], "kpis": rec["kpis"]}


def count(times: list[float], t: float) -> int:
    return bisect.bisect_right(times, t + 1e-9)


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size=size)


def tag(draw: ImageDraw.ImageDraw, xy, text: str, colour, size: int = 30) -> None:
    f = font(size, True)
    b = draw.textbbox(xy, text, font=f)
    draw.rectangle((b[0] - 10, b[1] - 7, b[2] + 10, b[3] + 7), fill=colour + (235,))
    draw.text(xy, text, font=f, fill=(255, 255, 255))


def centred(dr: ImageDraw.ImageDraw, y: int, text: str, f, fill, box=None) -> None:
    b = dr.textbbox((0, 0), text, font=f)
    x = (W - (b[2] - b[0])) // 2
    if box is not None:
        dr.rectangle((x - 22, y + b[1] - 12, x + b[2] - b[0] + 22, y + b[3] + 12), fill=box)
    dr.text((x, y), text, font=f, fill=fill)


KIND_COLOUR = {"failure": AMBER, "operator": RED, "not_tested": GREY, "routine": (70, 75, 85)}


class PaneFrames:
    """A pane's JPEG frames, looked up by simulated time (the last frame at or before it)."""

    def __init__(self, folder: Path, meta: list[list]) -> None:
        self.folder, self.times = folder, [m[1] for m in meta]
        self._k, self._img = None, None

    def at(self, t: float) -> Image.Image:
        k = max(0, bisect.bisect_right(self.times, t + 1e-6) - 1)
        if k != self._k:
            self._k, self._img = k, Image.open(self.folder / f"{k:06d}.jpg").convert("RGB")
        return self._img


def compose(t: float, panes, tls, labels, head: dict, ticker_s: float, speed: float
            ) -> np.ndarray:
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.text((40, 18), head["title"], font=font(46, True), fill=(240, 240, 240))
    dr.text((40, 84), head["sub"], font=font(28), fill=(185, 190, 200))
    clock = f"{mmss(min(t, max(tl['end'] for tl in tls)))}"
    f = font(64, True)
    b = dr.textbbox((0, 0), clock, font=f)
    dr.text((W - 40 - (b[2] - b[0]), 14), clock, font=f, fill=(255, 255, 255))
    sub = f"shift time (simulated), {speed:g}x"
    b2 = dr.textbbox((0, 0), sub, font=font(24))
    dr.text((W - 40 - (b2[2] - b2[0]), 96), sub, font=font(24), fill=(185, 190, 200))
    for k, (pf, tl, lab, col) in enumerate(zip(panes, tls, labels, (BLUE, ORANGE), strict=True)):
        x0 = 6 + k * (PW + 4)
        tt = min(t, tl["end"])
        img.paste(pf.at(tt), (x0, TOP))
        done = t >= tl["end"]
        recent = [e for e in tl["ticker"] if tt - ticker_s <= e[0] <= tt]
        flash = any(e[1] == "operator" and tt - e[0] <= ticker_s / 3 for e in recent)
        if flash:
            dr.rectangle((x0 - 3, TOP - 3, x0 + PW + 2, TOP + PH + 2), outline=RED + (255,),
                         width=6)
        tag(dr, (x0 + 20, TOP + 18), lab, col, 30)
        # the ticker: the last events, newest at the bottom, inside the panel
        y = TOP + PH - 20
        for e in reversed(recent[-3:]):
            fnt = font(26, True)
            bb = dr.textbbox((0, 0), e[2], font=fnt)
            y -= (bb[3] - bb[1]) + 22
            dr.rectangle((x0 + 14, y - 8, x0 + 34 + bb[2] - bb[0], y + bb[3] - bb[1] + 10),
                         fill=KIND_COLOUR[e[1]] + (225,))
            dr.text((x0 + 24, y - bb[1]), e[2], font=fnt, fill=(255, 255, 255))
        # the counters, under the panel
        yb = TOP + PH + 14
        n_sorted = count(tl["sorted"], tt)
        dr.text((x0 + 20, yb), f"{n_sorted}", font=font(78, True), fill=(250, 250, 250))
        wn = dr.textbbox((0, 0), f"{n_sorted}", font=font(78, True))[2]
        dr.text((x0 + 32 + wn, yb + 36), f"/ {tl['n']} modules sorted", font=font(34),
                fill=(200, 205, 215))
        seen = [e for e in tl["ticker"] if e[0] <= tt]
        cnt = {kd: sum(e[1] == kd for e in seen) for kd in ("failure", "operator", "not_tested")}
        line = (f"failures {cnt['failure']}    operator {cnt['operator']}    not tested "
                f"{cnt['not_tested']}")
        dr.text((x0 + 22, yb + 104), line, font=font(30), fill=(200, 205, 215))
        if done:
            kp = tl["kpis"]
            tag(dr, (x0 + PW - 470, yb + 30), f"DONE {mmss(tl['end'])}  {kp['modules_per_hour']}"
                f" /h", GREEN, 34)
    if head.get("banner"):
        centred(dr, H - 50, head["banner"], font(28, True), (255, 255, 255), box=RED + (230,))
    return np.asarray(img)


def end_card(tls, labels, head: dict) -> np.ndarray:
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    centred(dr, 40, head["card_title"], font(50, True), (240, 240, 240))
    centred(dr, 112, head["card_sub"], font(28), (185, 190, 200))
    rows = [("modules per hour", lambda k: f"{k['modules_per_hour']}"),
            ("modules sorted (PASS or FAIL)", lambda k: f"{k['sorted']} / {k['modules']}"),
            ("shift time (simulated)", lambda k: f"{mmss(k['shift_s'])}  ({k['shift_s']:.0f} s)"),
            ("sorted correctly", lambda k: f"{k['sort_correct']}"),
            ("not tested (to rework)", lambda k: f"{k['not_tested']}"),
            ("operator interventions", lambda k: f"{k['operator_interventions']}"),
            ("failures (retried or cleared)", lambda k: f"{sum(k['failures_by_stage'].values())}")]
    xs = (120, 900, 1420)
    y = 210
    for k, (lab, col) in enumerate(zip(labels, (BLUE, ORANGE), strict=True)):
        tag(dr, (xs[k + 1], y), lab.split(" (")[0], col, 34)
    y += 90
    for i, (name, fn) in enumerate(rows):
        big = i == 0
        dr.text((xs[0], y + (14 if big else 0)), name, font=font(36 if big else 32),
                fill=(175, 180, 190))
        for k, tl in enumerate(tls):
            dr.text((xs[k + 1], y), fn(tl["kpis"]), font=font(64 if big else 38, True),
                    fill=(250, 250, 250))
        y += 100 if big else 62
    centred(dr, y + 30, head["card_note"], font(28), (200, 205, 215))
    if head.get("banner"):
        centred(dr, H - 60, head["banner"], font(30, True), (255, 255, 255), box=RED + (230,))
    return np.asarray(img)


def open_writer(ffmpeg: str, path: Path, fps: int, crf: int) -> subprocess.Popen:
    return subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                             "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-an",
                             "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def find_ffmpeg(given: str | None) -> str:
    if given:
        return given
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
    if exe is None:
        raise SystemExit("no ffmpeg: --ffmpeg <path> (or the media group's imageio-ffmpeg)")
    return exe


# --- main -----------------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[1:]))
    p.add_argument("--seed", type=int, required=True,
                   help="the shift's seed: throwaway 551000-556999 or development 4-99")
    p.add_argument("--n", type=int, default=5, help="modules in the shift")
    p.add_argument("--learned-cell", default="v42_seed0")
    p.add_argument("--scripted-cell", default="fair")
    p.add_argument("--candidates", action="store_true",
                   help="unlocked skills by their candidates (non-binding; marked)")
    p.add_argument("--visit-times-learned", default=None,
                   help="svf's visit times for the learned cell (default: the cell lock's)")
    p.add_argument("--visit-times-scripted", default=None,
                   help="svf's visit times for the scripted cell (default: the cell lock's)")
    p.add_argument("--reference", action="append", default=[], metavar="CELL=PATH",
                   help="check that pane against the shift in a committed run_v42_cell.py "
                        "result instead of running it again without rendering")
    p.add_argument("--max-time", type=float, default=None,
                   help="stop each shift at this simulated time (prototypes only)")
    p.add_argument("--speed", type=float, default=20.0, help="simulated s per video s")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--camera", type=float, nargs=6, default=None,
                   metavar=("X", "Y", "Z", "AZIMUTH", "ELEVATION", "DISTANCE"))
    p.add_argument("--ticker-s", type=float, default=3.0,
                   help="how long (video s) an event stays in the ticker")
    p.add_argument("--hold-s", type=float, default=2.0, help="the hold after both shifts end")
    p.add_argument("--card-s", type=float, default=6.0, help="the end card's length")
    p.add_argument("--crf", type=int, default=CRF)
    p.add_argument("--ffmpeg", default=None)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--gif-width", type=int, default=720)
    p.add_argument("--gif-fps", type=int, default=10)
    p.add_argument("--keep-frames", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="check the arguments, run nothing")
    args = p.parse_args()

    from polypanda.evaluation import v42_cell as vc
    problems = seed_problems(args.seed)
    if problems:
        p.error("; ".join(problems))
    for d in ("results", "runs"):
        if Path(os.path.abspath(args.out)).is_relative_to((ROOT / d).absolute()):
            p.error(f"--out inside {d}/")
    sides = {"learned": args.learned_cell, "scripted": args.scripted_cell}
    cells, visits = {}, {}
    for side, name in sides.items():
        try:
            cells[side] = vc.resolve(name, candidates=args.candidates)
        except ValueError as e:
            p.error(str(e))
        v = getattr(args, f"visit_times_{side}")
        if v is None:
            entry = vc.visit_times_lock(name)
            if entry is None:
                p.error(f"{name}: no visit times in the cell lock: --visit-times-{side}")
            v = entry["file"]
        visits[side] = v
    if cells["scripted"].learned:
        p.error(f"{args.scripted_cell} has learned slots: the scripted pane is a fully scripted "
                "cell (fair)")
    if not cells["learned"].learned:
        p.error(f"{args.learned_cell} has no learned slot")
    refs = {}
    for r in args.reference:
        name, _, path = r.partition("=")
        if name not in sides.values():
            p.error(f"--reference {r}: {name} is neither pane's cell")
        refs[name] = Path(path)
    frame_dt = args.speed / args.fps
    camera = CAMERA if args.camera is None else {
        "lookat": list(args.camera[:3]), "azimuth": args.camera[3],
        "elevation": args.camera[4], "distance": args.camera[5]}
    for side, c in cells.items():
        status = "BINDING" if c.binding else f"NON-BINDING {c.non_binding}"
        print(f"{side}: {c.name} ({status}), learned {list(c.learned) or 'none'}, "
              f"visit times {visits[side]}", flush=True)
    print(f"seed {args.seed}, {args.n} modules, {args.speed:g}x at {args.fps} fps: a frame every "
          f"{frame_dt:.3f} s simulated", flush=True)
    if args.dry_run:
        print("dry run: nothing run")
        return

    frames_dir = args.out.parent / f"{args.out.name}_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    wall0 = time.perf_counter()
    runs, checks = {}, {}
    for side, c in cells.items():
        job = {"cell": c.name, "candidates": args.candidates, "n": args.n, "seed": args.seed,
               "visit_times": visits[side], "max_time": args.max_time}
        print(f"{side}: the shift with frames ...", flush=True)
        rendered = run_in_process(job | {"render": {"folder": str(frames_dir / side),
                                                    "frame_dt": frame_dt, "camera": camera}})
        k = rendered["record"]["kpis"]
        print(f"   {k['sorted']}/{k['modules']} sorted in {k['shift_s']} s simulated "
              f"({k['modules_per_hour']} /h); {len(rendered['frames'])} frames; "
              f"{rendered['wall_s']:.0f} s wall, of it grabbing {rendered['grab_s']:.0f} s",
              flush=True)
        if c.name in refs:
            ref, plain_wall, how = (reference_record(refs[c.name], c.name, args.seed, args.n),
                                    None, f"the committed {refs[c.name]}")
        else:
            print(f"{side}: the same shift without frames ...", flush=True)
            plain = run_in_process(job)
            ref, plain_wall, how = plain["record"], plain["wall_s"], "the same shift run again " \
                "without rendering, in a fresh process"
            print(f"   {plain_wall:.0f} s wall", flush=True)
        diff = differences(rendered["record"], ref)
        checks[side] = {"against": how, "identical": not diff, "differences": diff,
                        "keys": list(RECORD_KEYS)}
        print(f"   the record {'IDENTICAL to' if not diff else 'DIFFERS from'} {how}"
              + (f": {diff}" if diff else ""), flush=True)
        runs[side] = rendered | {"plain_wall_s": plain_wall}
    bad = [s for s, ch in checks.items() if not ch["identical"]]
    if bad:
        raise SystemExit(f"{bad}: the rendered shift is not the unrendered one; nothing composed")

    # --- the clip (from here on, only the shifts' records and the frames) ---
    tls = [timeline_of(runs[s]["record"], runs[s]["t0"]) for s in ("learned", "scripted")]
    for s, tl in zip(("learned", "scripted"), tls, strict=True):
        if count(tl["sorted"], tl["end"]) != tl["kpis"]["sorted"]:
            raise SystemExit(f"{s}: the counter does not end at the KPI's sorted")
    lc = cells["learned"]
    labels = (f"learned cell ({lc.name}{', NON-BINDING' if not lc.binding else ''})",
              f"scripted cell ({cells['scripted'].name}, all scripted)")
    # every pane's record and frame times, so the clip can be re-composed or audited later
    (args.out.parent / f"{args.out.name}_records.json").write_text(json.dumps(
        {s: {"cell": runs[s]["cell"], "t0": runs[s]["t0"], "frames": runs[s]["frames"],
             "record": runs[s]["record"]} for s in runs}, default=str))
    proto = args.seed in THROWAWAY
    head = {"title": "One shift, two cells: learned vs scripted",
            "sub": f"same {args.n}-module shift (seed {args.seed}); learned: "
                   f"{', '.join(lc.learned)}; counts from each shift's record",
            "banner": (f"PROTOTYPE: throwaway seed {args.seed}, {args.n} modules, "
                       "dev visit times - not a result") if proto else
                      f"development shift {args.seed} - not the final result",
            "card_title": "The shift's own KPIs",
            "card_sub": f"seed {args.seed}, {args.n} modules; each pane's record identical to "
                        "the shift run without rendering",
            "card_note": "modules per hour = modules sorted PASS or FAIL / shift time "
                         "(evaluation/test_cell.kpis)"}
    panes = [PaneFrames(frames_dir / s, runs[s]["frames"]) for s in ("learned", "scripted")]
    ffmpeg = find_ffmpeg(args.ffmpeg)
    out = args.out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = open_writer(ffmpeg, out, args.fps, args.crf)
    t_end = max(tl["end"] for tl in tls)
    n_run = int(np.ceil(t_end / frame_dt)) + 1
    n_hold, n_card = round(args.hold_s * args.fps), round(args.card_s * args.fps)
    tic = time.perf_counter()
    mid = None
    for i in range(n_run + n_hold):
        frame = compose(min(i * frame_dt, t_end), panes, tls, labels, head,
                        args.ticker_s * args.speed, args.speed)
        writer.stdin.write(frame.tobytes())
        if i == n_run // 2:
            mid = frame
    card = end_card(tls, labels, head)
    for _ in range(n_card):
        writer.stdin.write(card.tobytes())
    writer.stdin.close()
    if writer.wait() != 0:
        raise SystemExit("ffmpeg failed")
    compose_s = time.perf_counter() - tic
    stills = {"mid": args.out.parent / f"{args.out.name}_mid.png",
              "end_card": args.out.parent / f"{args.out.name}_end_card.png"}
    Image.fromarray(mid).save(stills["mid"])
    Image.fromarray(card).save(stills["end_card"])
    files = [out, *stills.values()]
    if args.gif:
        gif = args.out.with_suffix(".gif")
        vf = (f"fps={args.gif_fps},scale={args.gif_width}:-1:flags=lanczos,split[x][y];"
              "[x]palettegen=max_colors=128[pl];[y][pl]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(out), "-vf", vf, str(gif)],
                       check=True)
        files.append(gif)

    # --- the report: the KPIs, the check, the costs ---
    report = {"what": __doc__.split("\n")[0], "seed": args.seed, "n": args.n,
              "prototype": proto, "speed": args.speed, "fps": args.fps,
              "frame_dt_s": round(frame_dt, 4), "camera": camera, "crf": args.crf,
              "panes": {}, "clip": {"frames": n_run + n_hold + n_card,
                                    "seconds": round((n_run + n_hold + n_card) / args.fps, 2),
                                    "compose_encode_s": round(compose_s, 1)},
              "files": {str(f): f.stat().st_size for f in files},
              "wall_s": round(time.perf_counter() - wall0, 1)}
    for s in ("learned", "scripted"):
        r = runs[s]
        k = r["record"]["kpis"]
        sim = k["shift_s"]
        nf = len(r["frames"])
        report["panes"][s] = {
            "cell": r["cell"], "visit_times": visits[s], "check": checks[s],
            "kpis": {x: k[x] for x in ("modules", "sorted", "shift_s", "modules_per_hour",
                                       "not_tested", "operator_interventions",
                                       "failures_by_stage", "sort_correct", "timed_out")},
            "frames": nf, "wall_rendered_s": r["wall_s"], "wall_plain_s": r["plain_wall_s"],
            "grab_s": r["grab_s"], "render_only_s": r["render_only_s"],
            "grab_s_per_frame": round(r["grab_s"] / max(nf, 1), 4),
            "render_s_per_frame": round(r["render_only_s"] / max(nf, 1), 4),
            "wall_plain_per_sim_s": (round(r["plain_wall_s"] / sim, 4)
                                     if r["plain_wall_s"] else None),
            "wall_rendered_per_sim_s": round(r["wall_s"] / sim, 4),
            "sim_s_per_module": round(sim / k["modules"], 1)}
    rp = args.out.parent / f"{args.out.name}_report.json"
    rp.write_text(json.dumps(report, indent=1, default=str))
    if not args.keep_frames:
        shutil.rmtree(frames_dir)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {report['clip']['seconds']} s) and "
          f"{rp.name}; {report['wall_s']:.0f} s in all", flush=True)


if __name__ == "__main__":
    main()
