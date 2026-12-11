"""v4.3 phase 5: the full-process video put together (docs/v4_3_plan.md section 9;
docs/v4_3_video.md; scripts/render_cell_video.py).

The physics is filmed once (visualization/cell_video.FilmRecorder: raw frames, no text); here,
from those frames, their records and the shift's own logs (run_shift's result), the video:

1. **a title card**: the cells, the seed, every slot and the scheduler with their locks, and the
   legend: LEARNED (PPO) in blue, SCRIPTED in orange (the user's rule: the learned chain is the
   headline, the scripted cell its baseline; amendment 1: the presentation is scripted);
2. **one module through the cell** (the featured module, real time while the robot works on it,
   the shift sped up in between, its test included): the activity's own camera on the left, the
   whole cell and the module's journey on the right;
3. **the whole shift, sped up** (`speed` x), beside the baseline shift of the same seed when there
   is one (the all-RL cell left, the scripted cell right), else beside the scheduler's panel;
4. **an end card**: each shift's numbers.

On every frame: per shift, the step's caption (the skill, LEARNED (PPO) with its lock or
SCRIPTED), the scheduler's last decision (the learned policy's choice with svf's beside it, or
the scripted rule's), a running count (judged modules, judged per hour, not tested), and the
shift's **timeline** (each tester's state, the robot's work coloured learned or scripted, the
scheduler's decisions; red ticks where the policy chose other than svf). A NON-BINDING film says
so on every frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LEARNED_C = (40, 120, 230)
SCRIPTED_C = (230, 130, 20)
NEUTRAL_C = (110, 110, 120)
OPERATOR_C = (200, 40, 40)
STATE_C = {"empty": (70, 70, 78), "loaded": (90, 120, 170), "running": (235, 180, 40),
           "done": (60, 170, 80), "fault": (210, 50, 50)}
BG = (18, 20, 26)
BAND = 210                                     # px under the views: captions' second row, timeline
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def band_height(height: int) -> int:
    """The band's height under views `height` high: the video's height a multiple of 8 (the
    codec's macro blocks: no resizing)."""
    return BAND + (-(height + BAND)) % 8


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


@dataclass
class Reel:
    """One take's footage: the take (evaluation/v43_video.Take.as_dict()), run_shift's result,
    the frames' records (FilmRecorder.records), the two streams' MP4s, and for a learned
    scheduler its action probabilities at each decision (None: not a trained policy)."""
    take: dict
    result: dict
    records: list[dict]
    overview: Path
    featured: Path | None = None
    probs: list | None = None

    @property
    def grid(self) -> list[dict]:
        return [r for r in self.records if r["stream"] == "overview"]

    @property
    def feats(self) -> list[dict]:
        return [r for r in self.records if r["stream"] == "featured"]


# --- what the captions say ---------------------------------------------------------------------
def cell_title(take: dict) -> str:
    name = take["name"]
    if name.startswith("allrl"):
        s = take["cell"]["policy_seed"]
        sched = ("the learned scheduler" if take["scheduler"].get("learned")
                 else "a STAND-IN scheduler, not learned")
        what = f"all-RL cell (the v4.2 cell of training seed {s} + {sched})"
    elif name == "fair":
        what = "fair scripted cell (every motion scripted, svf)"
    else:
        what = f"v4.2 cell of training seed {take['cell']['policy_seed']} (svf)"
    return what


def tag_of(rec: dict) -> tuple[str, str, tuple]:
    """(tag, text, colour) of a frame's caption."""
    cap = rec.get("caption") or ""
    head, sep, rest = cap.partition(": ")
    if not sep:
        return "", cap, NEUTRAL_C
    if head == "LEARNED (PPO)":
        return head, rest, LEARNED_C
    if head == "SCRIPTED":
        return head, rest, SCRIPTED_C if rec.get("slot") else NEUTRAL_C
    return head.upper(), rest, NEUTRAL_C


def lock_of(rec: dict, take: dict) -> str | None:
    from polypanda.evaluation.v43_video import lock_label
    slot = rec.get("slot")
    if not rec.get("learned") or slot not in take["skills"]:
        return None
    return lock_label(take["skills"][slot])


def decisions_of(result: dict, take: dict) -> list[dict]:
    """The scheduler's decisions: the learned (or stand-in) policy's log, or for a rule the
    visits it chose (each visit's first drive: run_shift's loop serves or waits at the chosen
    tester)."""
    if "decisions" in result:
        return [{"t": d["t"], "tester": d["tester"], "svf": d["svf"], "i": d["i"],
                 "valid": d["valid"], "wait": d["wait"], "raw": d.get("raw")}
                for d in result["decisions"]]
    out = []
    for a in result["activities"]:
        if a["what"] == "drive" and a.get("module") is None:
            out.append({"t": a["t0"], "tester": a["tester"], "svf": None, "i": len(out)})
    return out


def last_before(items: list[dict], t: float, key: str = "t") -> dict | None:
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid][key] <= t + 1e-9:
            lo = mid + 1
        else:
            hi = mid
    return items[lo - 1] if lo else None


def counts_at(result: dict, t: float) -> dict:
    mods = result["modules"]
    t0 = result.get("t_start", 0.0)
    judged = sum(m["t_sorted"] is not None and m["t_sorted"] <= t
                 and m["sorted_to"] in ("pass_tray", "fail_bin") for m in mods)
    rework = sum(m["t_sorted"] is not None and m["t_sorted"] <= t
                 and m["sorted_to"] == "rework_tray" for m in mods)
    span = max(t - t0, 1e-9)
    return {"judged": judged, "per_hour": judged / span * 3600.0 if t - t0 > 30 else None,
            "not_tested": rework, "n": len(mods)}


def scheduler_line(take: dict, dec: dict | None) -> str:
    label = take["scheduler"].get("label", take["scheduler"]["kind"])
    if dec is None:
        return f"scheduler: {label}"
    if take["scheduler"]["kind"] == "policy":
        svf = ""
        if dec.get("svf"):
            differs = "" if dec["svf"] == dec["tester"] else "  (differs)"
            svf = f" | svf would: {dec['svf']}{differs}"
        return f"scheduler {label}: serve {dec['tester']}{svf}"
    return f"scheduler {label}: serve {dec['tester']}"


# --- drawing ----------------------------------------------------------------------------------
def text_box(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill=(255, 255, 255),
             bg=(0, 0, 0, 170), pad: int = 4) -> tuple[int, int, int, int]:
    x, y = xy
    box = draw.textbbox((x, y), text, font=fnt)
    draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=bg)
    draw.text((x, y), text, font=fnt, fill=fill)
    return box


def caption_view(img: Image.Image, take: dict, result: dict, rec: dict | None, t: float,
                 speed: float, decisions: list[dict]) -> None:
    """The captions over one shift's view (its top left), in place."""
    d = ImageDraw.Draw(img, "RGBA")
    s = max(12, img.height // 30)
    f, fb = font(s), font(s, True)
    y = 8
    if not take.get("binding", True):
        b = text_box(d, (8, y), "NON-BINDING (development film: stand-ins named on the title)",
                     fb, bg=(170, 20, 20, 220))
        y = b[3] + 8
    b = text_box(d, (8, y), cell_title(take), fb)
    y = b[3] + 8
    if rec is not None:
        tag, text, colour = tag_of(rec)
        x = 8
        if tag:
            b = text_box(d, (x, y), tag, fb, bg=(*colour, 235))
            x = b[2] + 10
        lock = lock_of(rec, take)
        b = text_box(d, (x, y), text + (f"  [{lock}]" if lock else ""), f)
        y = b[3] + 8
    dec = last_before(decisions, t)
    learned = take["scheduler"].get("learned")
    sched = scheduler_line(take, dec)
    b = text_box(d, (8, y), sched, f, bg=(*(LEARNED_C if learned else (60, 60, 60)), 200))
    y = b[3] + 8
    c = counts_at(result, t)
    rate = f"{c['per_hour']:.1f} judged/h" if c["per_hour"] is not None else "-- judged/h"
    text_box(d, (8, y), f"t = {t:6.1f} s   x{speed:g}   judged {c['judged']}/{c['n']}   {rate}"
             f"   not tested {c['not_tested']}", f)
    ops = [e for e in result["events"] if e["stage"] == "operator" and t - 6.0 <= e["t"] <= t]
    if ops:
        text_box(d, (8, img.height - 2 * s - 8), f"OPERATOR: {ops[-1]['why']}", fb,
                 bg=(*OPERATOR_C, 230))


def activity_colour(a: dict, take: dict, kinds: dict) -> tuple:
    from polypanda.visualization.cell_video import SLOT_OF
    slot = SLOT_OF.get(a["what"])
    if slot is None:
        return NEUTRAL_C
    if slot == "door" and kinds.get(a.get("tester")) == "pneumatic":
        return NEUTRAL_C
    actor = take["skills"].get(slot, {}).get("actor", "")
    return LEARNED_C if str(actor).startswith("run:") else SCRIPTED_C


def timeline(draw: ImageDraw.ImageDraw, rect, take: dict, result: dict, t: float,
             t_total: float, decisions: list[dict]) -> None:
    """The shift's timeline in `rect` (x0, y0, x1, y1), drawn up to `t` of `t_total`."""
    x0, y0, x1, y1 = rect
    fs = font(12)
    label_w = 52
    span = max(t_total, 1.0)
    X = lambda s: x0 + label_w + (x1 - x0 - label_w) * min(max(s, 0.0), span) / span  # noqa
    testers = list((result.get("config") or {}).get("testers") or ["TA", "TB", "TC"])
    kinds = {k: v.get("kind") for k, v in ((result.get("config") or {}).get("testers")
                                           or {}).items()}
    rows = testers + ["robot", "sched"]
    h = (y1 - y0) / len(rows)
    for i, name in enumerate(rows):
        draw.text((x0 + 2, y0 + i * h + h / 2 - 7), name, font=fs, fill=(220, 220, 220))
        draw.rectangle((X(0), y0 + i * h + 2, X(span), y0 + (i + 1) * h - 2), fill=(32, 34, 42))
    for i, name in enumerate(testers):
        rows_ = [r for r in result["timeline"] if r[1] == name]
        for j, (ts, _, state, lid) in enumerate(rows_):
            if ts > t:
                break
            te = min(rows_[j + 1][0] if j + 1 < len(rows_) else t, t)
            top, bot = y0 + i * h + 2, y0 + (i + 1) * h - 2
            draw.rectangle((X(ts), top, max(X(te), X(ts) + 1), bot),
                           fill=STATE_C.get(state, (90, 90, 140)))
            if lid:
                draw.rectangle((X(ts), top, max(X(te), X(ts) + 1), top + 3), fill=(230, 230, 230))
    i = len(testers)
    for a in result["activities"]:
        if a["t0"] > t:
            continue
        draw.rectangle((X(a["t0"]), y0 + i * h + 2, max(X(min(a["t1"], t)), X(a["t0"]) + 1),
                        y0 + (i + 1) * h - 2), fill=activity_colour(a, take, kinds))
    i += 1
    for dec in decisions:
        if dec["t"] > t:
            break
        bad = dec.get("svf") is not None and dec["svf"] != dec["tester"]
        x = X(dec["t"])
        draw.line((x, y0 + i * h + 2, x, y0 + (i + 1) * h - 2),
                  fill=(240, 60, 60) if bad else (230, 230, 230), width=2 if bad else 1)
    draw.line((X(t), y0, X(t), y1), fill=(255, 255, 255), width=1)


def band(width: int, height: int, takes: list[tuple], t: float, t_total: float) -> Image.Image:
    """The band under the views: one timeline per shift, side by side, with the legend."""
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    fs = font(13)
    w = width // len(takes)
    for k, (take, result, decisions) in enumerate(takes):
        timeline(d, (k * w + 8, 8, (k + 1) * w - 8, height - 30), take, result, t, t_total,
                 decisions)
    x = 10
    for text, c in (("learned (PPO)", LEARNED_C), ("scripted", SCRIPTED_C),
                    ("drive / wait / cell signal", NEUTRAL_C), ("tester empty", STATE_C["empty"]),
                    ("testing", STATE_C["running"]), ("test done", STATE_C["done"]),
                    ("fault", STATE_C["fault"])):
        d.rectangle((x, height - 20, x + 14, height - 8), fill=c)
        d.text((x + 18, height - 22), text, font=fs, fill=(220, 220, 220))
        x += 30 + int(d.textlength(text, font=fs))
    d.text((x, height - 22), "| sched: a decision (red: not svf's)", font=fs, fill=(220, 220, 220))
    return img


def decision_panel(img: Image.Image, rect, take: dict, result: dict, decisions: list[dict],
                   probs: list | None, t: float, k: float = 1.0) -> None:
    """The scheduler's last decision, made visible: the testers' states, the policy's
    probabilities per tester and svf's choice beside it."""
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = rect
    d.rectangle(rect, fill=(10, 12, 18, 215))
    f, fb = font(round(15 * k)), font(round(16 * k), True)
    line = round(24 * k)
    dec = last_before(decisions, t)
    learned = take["scheduler"].get("learned")
    d.text((x0 + 10, y0 + 8), "THE SCHEDULER", font=fb,
           fill=LEARNED_C if learned else (235, 235, 235))
    d.text((x0 + 10, y0 + 8 + line), take["scheduler"].get("label", ""), font=f,
           fill=LEARNED_C if learned else (235, 235, 235))
    if dec is None:
        d.text((x0 + 10, y0 + 8 + 2 * line), "(no decision yet)", font=f, fill=(200, 200, 200))
        return
    d.text((x0 + 10, y0 + 8 + 2 * line), f"decision {dec['i'] + 1} at t = {dec['t']:.1f} s",
           font=f, fill=(220, 220, 220))
    raw = dec.get("raw") or {}
    p = probs[dec["i"]] if probs is not None and dec["i"] < len(probs) else None
    y = y0 + 8 + 3 * line + 4
    for j, name in enumerate(("TA", "TB", "TC")):
        r = (raw.get("testers") or {}).get(name)
        if r is None:
            state = ""
        elif r["state"] == "running" and r.get("started") is not None:
            state = f"testing, {max(r['started'] + r['cycle_s'] - raw['now'], 0):.0f} s left"
        else:
            state = r["state"] + (" (open)" if r.get("opened") else "")
        mark = ("  <- chosen" if dec["tester"] == name else "") + (
            "  <- svf" if dec.get("svf") == name else "")
        d.text((x0 + 10, y), f"{name}  {state}{mark}", font=f, fill=(230, 230, 230))
        if p is not None:
            q = float(p[2 * j] + p[2 * j + 1])
            bx, bw = x0 + 10, round(200 * k)
            d.rectangle((bx, y + line - 4, bx + bw, y + line + 8), fill=(50, 50, 60))
            d.rectangle((bx, y + line - 4, bx + int(bw * q), y + line + 8), fill=LEARNED_C)
            d.text((bx + bw + 8, y + line - 6), f"p = {q:.2f}", font=f, fill=(230, 230, 230))
            y += round(1.7 * line)
        else:
            y += line
    if p is None and take["scheduler"]["kind"] == "policy":
        d.text((x0 + 10, y + 4), "(no probabilities: not a trained policy)", font=f,
               fill=(200, 200, 200))
    if take["scheduler"]["kind"] != "policy":
        d.text((x0 + 10, y + 4), "a scripted rule: no learned choice", font=f,
               fill=(200, 200, 200))


JOURNEY = (("fetch", "barcode read + pick off the conveyor"), ("open", "door opened"),
           ("insert", "insertion into the nest"), ("close", "door closed"), ("test", "the test"),
           ("unload", "unload from the nest"), ("vision", "presentation to the vision camera"),
           ("sort", "place (sort)"))


def journey_panel(img: Image.Image, rect, take: dict, result: dict, f_idx: int, t: float,
                  rec: dict | None, k: float = 1.0) -> None:
    """The featured module's steps so far, each learned or scripted."""
    from polypanda.visualization.cell_video import SLOT_OF
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = rect
    d.rectangle(rect, fill=(10, 12, 18, 215))
    f, fb = font(round(15 * k)), font(round(16 * k), True)
    line = round(24 * k)
    m = result["modules"][f_idx] if f_idx < len(result["modules"]) else {}
    d.text((x0 + 10, y0 + 8), f"ONE MODULE THROUGH THE CELL: {m.get('serial', '')}", font=fb,
           fill=(240, 240, 240))
    acts = [a for a in result["activities"] if a.get("module") == f_idx or (
        a["what"] in ("open", "close", "fetch") and m.get("tester") == a.get("tester"))]
    y = y0 + 8 + round(1.4 * line)
    tester = m.get("tester")
    for key, text in JOURNEY:
        if key == "test":
            done = m.get("t_test_start") is not None and m["t_test_start"] <= t
            colour, who = STATE_C["running"], "the tester"
        else:
            done = any(a["what"] == key and a["t0"] <= t for a in acts)
            slot = SLOT_OF.get(key)
            actor = str(take["skills"].get(slot, {}).get("actor", ""))
            if slot == "door" and tester == "TC":
                colour, who = NEUTRAL_C, "cell signal (pneumatic lid)"
            elif actor.startswith("run:"):
                colour, who = LEARNED_C, "LEARNED (PPO)"
            else:
                colour, who = SCRIPTED_C, "SCRIPTED"
        box = round(14 * k)
        d.rectangle((x0 + 10, y + 3, x0 + 10 + box, y + 3 + box),
                    fill=colour if done else (50, 50, 60))
        d.text((x0 + 18 + box, y), f"{text}: {who}", font=f,
               fill=(240, 240, 240) if done else (130, 130, 140))
        y += line
    if m.get("sorted_to") and m.get("t_sorted") is not None and m["t_sorted"] <= t:
        d.text((x0 + 10, y + 6), f"-> {m['sorted_to']} at t = {m['t_sorted']:.1f} s", font=fb,
               fill=(240, 240, 240))


def card(width: int, height: int, lines: list[tuple[str, int, tuple]]) -> np.ndarray:
    """A still card of `lines` (text, size at a 750 px high video, colour), scaled to fit."""
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    need = 80 + sum(int(size * 1.45) for _, size, _ in lines)
    k = min(height / 750, (height - 20) / need, width / 1920 * 1.4)
    y = int(40 * k)
    for text, size, colour in lines:
        px = max(8, round(size * k))
        d.text((int(40 * k), y), text, font=font(px, size >= 22), fill=colour)
        y += int(px * 1.45)
    return np.asarray(img)


def title_lines(reels: list[Reel], info: dict) -> list[tuple[str, int, tuple]]:
    from polypanda.evaluation.v43_video import lock_label
    out = [("PolyPanda v4.3: the test cell, filmed through a whole shift", 30, (255, 255, 255)),
           (f"development seed {info['seed']}, {info['n']} modules; the film only watches: "
            "the shift is the same as unfilmed", 17, (210, 210, 210))]
    for r in reels:
        take = r.take
        out.append((cell_title(take), 22, (255, 255, 255)))
        for slot, rec in take["skills"].items():
            lock = lock_label(rec)
            colour = LEARNED_C if lock else SCRIPTED_C
            who = f"LEARNED (PPO), {lock}" if lock else f"SCRIPTED ({rec['actor']})"
            if slot == "present" and not lock:
                who += ": the learned presentation was stopped in v4.2"
            out.append((f"   {slot}: {who}", 16, colour))
        s = take["scheduler"]
        out.append((f"   scheduler: {s.get('label', s['kind'])}", 16,
                    LEARNED_C if s.get("learned") else SCRIPTED_C))
        for nb in take.get("non_binding") or []:
            out.append((f"   NON-BINDING: {nb}", 15, (240, 90, 90)))
    out.append(("blue: learned (PPO)   orange: scripted   grey: drives, waits, cell signals",
                17, (220, 220, 220)))
    return out


def end_lines(reels: list[Reel]) -> list[tuple[str, int, tuple]]:
    out = [("The shift's numbers", 30, (255, 255, 255))]
    for r in reels:
        k = r.result["kpis"]
        out.append((cell_title(r.take), 22, (255, 255, 255)))
        out.append((f"   judged {k['sorted']}/{k['modules']} in {k['shift_s']:.0f} s: "
                    f"{k['modules_per_hour']} judged/h; not tested {k['not_tested']}; "
                    f"escapes {k['escapes']}; false rejects {k['false_rejects']}; operator "
                    f"interventions {k['operator_interventions']}", 17, (220, 220, 220)))
    out.append(("(a development shift: a film, not a result)", 16, (180, 180, 180)))
    return out


# --- the film ---------------------------------------------------------------------------------
class _Frames:
    """A stream's frames in order (an MP4 read once, front to back)."""

    def __init__(self, path: Path | None):
        import imageio.v2 as imageio
        self._r = imageio.get_reader(str(path)) if path is not None and Path(path).exists() \
            else None
        self._it = iter(self._r) if self._r is not None else iter(())
        self.last: np.ndarray | None = None

    def next(self) -> np.ndarray | None:
        try:
            self.last = np.asarray(next(self._it))
        except StopIteration:
            pass
        return self.last

    def close(self) -> None:
        if self._r is not None:
            self._r.close()


def _fit(frame: np.ndarray, w: int, h: int) -> Image.Image:
    img = Image.fromarray(frame)
    return img if img.size == (w, h) else img.resize((w, h), Image.BILINEAR)


def compose(main: Reel, baseline: Reel | None, out: Path, info: dict, width: int = 960,
            height: int = 540, fps: int = 20, speed: float = 20.0, title_s: float = 4.0,
            end_s: float = 5.0, featured: int | None = 0) -> dict:
    """The video (module doc) from the reels, to `out` (MP4). Returns its frame counts."""
    import imageio.v2 as imageio
    bh = band_height(height)
    W, H = 2 * width, height + bh
    sc = height / 540                         # (text and panels scale with the views)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8,
                                macro_block_size=8, pixelformat="yuv420p")
    reels = [main] + ([baseline] if baseline is not None else [])
    decs = [decisions_of(r.result, r.take) for r in reels]
    t_total = max(r.result["kpis"]["shift_s"] + r.result.get("t_start", 0.0) for r in reels)
    counts = {"title": 0, "module": 0, "shift": 0, "end": 0}

    def emit(frame, part):
        writer.append_data(np.asarray(frame))
        counts[part] += 1

    def canvas(left: Image.Image, right: Image.Image, t: float, takes) -> Image.Image:
        c = Image.new("RGB", (W, H), BG)
        c.paste(left, (0, 0))
        c.paste(right, (width, 0))
        c.paste(band(W, bh, takes, t, t_total), (0, height))
        return c

    try:
        tc = card(W, H, title_lines(reels, info))
        for _ in range(int(title_s * fps)):
            emit(tc, "title")
        # part 1: one module through the cell
        feats, grid = main.feats, main.grid
        if featured is not None and feats:
            t_end = feats[-1]["t"] + 1.0
            ov, fe = _Frames(main.overview), _Frames(main.featured)
            fi = 0
            for k, g in enumerate(grid):
                if g["t"] > t_end:
                    break
                ovf = ov.next()
                t_next = grid[k + 1]["t"] if k + 1 < len(grid) else float("inf")
                inside = []
                while fi < len(feats) and feats[fi]["t"] < t_next:
                    inside.append(feats[fi])
                    fi += 1
                shots = [(r, fe.next(), 1.0) for r in inside] or [(g, ovf, speed)]
                for r, frame, sp in shots:
                    left = _fit(frame, width, height)
                    caption_view(left, main.take, main.result, r, r["t"], sp, decs[0])
                    right = Image.new("RGB", (width, height), BG)
                    thumb = _fit(ovf, width // 2 - 12, height // 2 - 12)
                    right.paste(thumb, (width - thumb.width - 8, 8))
                    decision_panel(right, (8, 8, width // 2 - 4, height // 2 - 4), main.take,
                                   main.result, decs[0], main.probs, r["t"], sc * 0.85)
                    journey_panel(right, (8, height // 2 + 4, width - 8, height - 8), main.take,
                                  main.result, featured, r["t"], r, sc)
                    emit(canvas(left, right, r["t"], [(main.take, main.result, decs[0])]),
                         "module")
            ov.close()
            fe.close()
        # part 3: the whole shift, sped up, beside the baseline (or the scheduler's panel)
        streams = [_Frames(r.overview) for r in reels]
        grids = [r.grid for r in reels]
        n = max(len(g) for g in grids)
        for k in range(n):
            views = []
            t = None
            for r, s, g, dl in zip(reels, streams, grids, decs, strict=True):
                frame = s.next()
                rec = g[min(k, len(g) - 1)]
                img = _fit(frame, width, height)
                tk = rec["t"] if k < len(g) else g[-1]["t"]
                caption_view(img, r.take, r.result, rec if k < len(g) else None, tk, speed, dl)
                if k >= len(g):
                    ImageDraw.Draw(img).text((width // 2 - 120, height // 2), "SHIFT DONE",
                                             font=font(36, True), fill=(255, 255, 255))
                views.append(img)
                t = rec["t"] if t is None else max(t, rec["t"])
            if len(views) == 1:
                right = Image.new("RGB", (width, height), BG)
                decision_panel(right, (8, 8, width - 8, height - 8), main.take, main.result,
                               decs[0], main.probs, t, sc * 1.2)
                views.append(right)
            emit(canvas(views[0], views[1], t, [(r.take, r.result, dl)
                                                for r, dl in zip(reels, decs, strict=True)]),
                 "shift")
        for s in streams:
            s.close()
        ec = card(W, H, end_lines(reels))
        for _ in range(int(end_s * fps)):
            emit(ec, "end")
    finally:
        writer.close()
    return counts | {"width": W, "height": H, "fps": fps,
                     "seconds": round(sum(counts.values()) / fps, 1)}
