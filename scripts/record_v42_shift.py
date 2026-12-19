"""Record a v4.2 whole-cell shift clip (PROTOTYPE): the learned cell beside the scripted cell on
the same shift (same seed, same modules), sped up, synchronised by simulated time.

Usage (one process at a time; the integration venv's python, PYTHONPATH=src:scripts):
  MUJOCO_GL=egl python scripts/record_v42_shift.py --seed 551000 --n 5 \\
      --visit-times-learned results/v4/v42_cell/smoke/visit_times_v42_seed0.json \\
      --visit-times-scripted results/v4/v42_cell/smoke/visit_times_fair.json \\
      --out media/shift_proto [--speed 20] [--fps 30] [--gif] [--ffmpeg <path>] [--dry-run]
  # the release clip (after the final report; see RELEASE MODE below)
  MUJOCO_GL=egl python scripts/record_v42_shift.py --release --select median \\
      --median-tie <lower|upper|lower-seed> \\
      --reference v42_seed0=results/v4/v42_cell/final/v42_seed0_n30_seeds2001-...-2006.json \\
      --reference fair=results/v4/v42_cell/final/fair_n30_seeds2001-...-2006.json \\
      --ffmpeg <path> --out <dir>/v42_shift_final [--dry-run]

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
unrendered run's. An event after the shift's end (the FAIL bin's settle and last knock-out check),
or a module sorted after the rounded kpis.shift_s, is shown at the end. Every pane counter must
end at its end card KPI (modules sorted, modules, failures, operator interventions, not tested),
or nothing is composed.

Seeds: the throwaway range 551000-556999 (prototypes) or development seeds 4-99. v4.1's final
shifts (1001-1006) are always refused. The v4.2 final shifts (2001-2006) are refused except in
release mode. Writes <out>.mp4, <out>_report.json (KPIs, the check, render costs),
<out>_records.json (each pane's whole record and frame times), <out>_mid.png, <out>_end_card.png
(and <out>.gif with --gif), and the panes' frames under <out>_frames/ (deleted unless
--keep-frames).

RELEASE MODE (--release; the rule of docs/v4_2_release_checklist.md, decided by the user
2026-12-18): a checked replay of one committed final shift, `v42_seed0` beside `fair`, 30
modules, never a new measurement. It is refused, with every reason named, unless:
- both panes have --reference CELL=PATH (no pane is re-run without one) to a file that is under
  results/v4/v42_cell/final/, tracked by git at HEAD and unchanged from its committed copy;
- each file's own fields say final: `cell.name` the pane's cell, `args.final_shift` true,
  `git.dirty` false, `git.commit` an ancestor of HEAD (the same commit for both panes),
  `binding` true, the shifts exactly the seeds 2001-2006 with 30 modules each;
- the committed final report (--final-report, default results/v4/v42_cell/final/report.json,
  scripts/v42_cell_report.py --json; tracked and unchanged as above) has no integrity problem,
  neither cell pending, and was made from these files: its C1 pooled rates and C3
  judged/modules/not tested for both cells are the files' (a check only: nothing drawn is
  recomputed);
- each cell's visit times in the cell lock are the ones its final result ran with (sha256);
- no --candidates, --max-time or --visit-times-* (the panes run the cell lock's visit times).
Outside release mode a final seed stays refused.

The shift: --seed 200X, or --select median --median-tie lower|upper|lower-seed, which reads the
two reference files (after the checks above) and orders the six shifts by the learned minus the
scripted judged modules per hour (kpis.sorted / kpis.shift_s * 3600, unrounded; equal
differences by the lower shift seed). Six shifts have no single median, so --median-tie has no
default: `lower` takes the 3rd of the six, `upper` the 4th, `lower-seed` whichever of the 3rd and
4th has the lower shift seed. The order and the pick are printed (and kept in the report and the
sidecar). The banner reads "final shift <seed>, one of six; ..."; the end card shows the shift's
own KPIs above the final report's pooled numbers for the learned cell's training seed (C1 pooled
rates, the change, shifts above; C2 not tested; C3 judged/modules), read from the report's JSON
as they are. <out>.sources.json names each number's source: file, JSON path, git blob sha at
HEAD and sha256.

ffmpeg (--ffmpeg, else imageio-ffmpeg, else PATH) is found and checked (runs, has libx264)
before anything is simulated; without it the script stops at once.

Recommended release settings (estimates scaled from the throwaway trial of 2026-12-19, nothing
rendered at these settings: MP4 1920x1080 at crf 10 was 0.41 MB per clip second; the GIF at 720
px, 10 fps, 128 colours 0.13 MB per clip second; a 30-module final shift is 1500-2100 s
simulated, so at the default 20x the clip is ~85-115 s and the GIF ~11-15 MB):
  --speed 30 --card-s 10 --crf 20 --gif --gif-width 640 --gif-fps 8
gives a clip of ~60-80 s; MP4 ~0.13 MB/s (x264 roughly halves per +6 crf) so ~8-10 MB; GIF
~0.13 x (640/720)^2 x 8/10 = ~0.08 MB/s, so ~5-7 MB (<= 10 MB with margin). If the GIF is still
over 10 MB, remake it from the MP4 alone (no rerun), e.g. at 560 px and 8 fps:
  ffmpeg -y -i <out>.mp4 -vf "fps=8,scale=560:-1:flags=lanczos,split[x][y];
      [x]palettegen=max_colors=128[pl];[y][pl]paletteuse=dither=bayer:bayer_scale=4" <out>.gif
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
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

# --- release mode (docs/v4_2_release_checklist.md, the shift clip, decided 2026-12-18) -----------
FINAL_DIR = "results/v4/v42_cell/final"            # scripts/final_cell_v42.sh's OUTDIR
FINAL_REPORT = f"{FINAL_DIR}/report.json"           # scripts/v42_cell_report.py --json
RELEASE_CELLS = ("v42_seed0", "fair")               # the rule's cells: training seed 0's
MEDIAN_TIES = ("lower", "upper", "lower-seed")
MEDIAN_TIE_HELP = (
    "--median-tie is required with --select median (no default): the median of six shifts is "
    "the mean of the 3rd and 4th and matches no shift, so the user states which: lower (the "
    "3rd of six by learned-minus-scripted modules per hour), upper (the 4th), or lower-seed "
    "(of the 3rd and 4th, the lower shift seed)")


def seed_problems(seed: int, release: bool = False) -> list[str]:
    from polypanda.evaluation import v42_cell as vc
    if seed in vc.V41_FINAL_SEEDS:
        return [f"seed {seed} is a v4.1 final shift's: never"]
    if seed in vc.FINAL_SEEDS:
        if release:
            return []
        return [f"seed {seed} is a v4.2 final shift's: only in release mode (--release, a checked "
                "replay of the committed final result)"]
    if release:
        return [f"seed {seed}: release mode is for a v4.2 final shift "
                f"({vc.FINAL_SEEDS[0]}-{vc.FINAL_SEEDS[-1]}) only"]
    if seed in THROWAWAY:
        return []
    return vc.dev_seed_problems([seed])


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def committed_file(root: Path, path: str | Path) -> tuple[dict, list[str]]:
    """`path` as a committed final file: under FINAL_DIR, tracked at HEAD, unchanged on disk.
    Returns (its record: repo-relative path, git blob sha at HEAD, sha256; the problems)."""
    root = Path(root).resolve()
    p = Path(path)
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    try:
        rel = p.relative_to(root).as_posix()
    except ValueError:
        return {"path": str(path)}, [f"{path} is not inside the repository {root}"]
    out = []
    if not rel.startswith(FINAL_DIR + "/"):
        out.append(f"{rel} is not under {FINAL_DIR}/ (the committed final results)")
    if not p.is_file():
        return {"path": rel}, out + [f"{rel} does not exist"]
    info = {"path": rel, "git_blob": None,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    head = _git(root, "rev-parse", "--verify", "--quiet", f"HEAD:{rel}")
    if head.returncode != 0:
        out.append(f"{rel} is not tracked by git at HEAD (not committed)")
    else:
        info["git_blob"] = head.stdout.strip()
        disk = _git(root, "hash-object", "--", rel).stdout.strip()
        if disk != info["git_blob"]:
            out.append(f"{rel} differs from its committed copy at HEAD")
    return info, out


def final_result_problems(doc: dict, cell: str) -> list[str]:
    """Why `doc` (a scripts/run_v42_cell.py result) is not `cell`'s final-shift result, by its own
    fields (empty: it is)."""
    from polypanda.evaluation import v42_cell as vc
    out = []
    name = (doc.get("cell") or {}).get("name")
    if name != cell:
        out.append(f"is cell {name!r}, not {cell!r}")
    if (doc.get("args") or {}).get("final_shift") is not True:
        out.append("was not run with --final-shift (args.final_shift)")
    g = doc.get("git") or {}
    if g.get("dirty") is not False:
        out.append("was not run from a clean tree (git.dirty)")
    if not g.get("commit"):
        out.append("records no commit (git.commit)")
    if doc.get("binding") is not True:
        out.append("is not binding")
    shifts = doc.get("shifts") or []
    seeds = sorted(s["config"]["seed"] for s in shifts)
    if seeds != list(vc.FINAL_SEEDS):
        out.append(f"has the shifts {seeds}, not the final shifts {list(vc.FINAL_SEEDS)}")
    sizes = sorted({s["config"]["n"] for s in shifts})
    if sizes != [vc.FINAL_MODULES]:
        out.append(f"has {sizes} modules per shift, not {vc.FINAL_MODULES}")
    return out


def pooled_rate(doc: dict) -> float:
    """scripts/v42_cell_report.throughput's per_hour over every shift (to check the report was
    made from `doc`; nothing drawn comes from here)."""
    judged = sum(s["kpis"]["sorted"] for s in doc["shifts"])
    span = sum(s["kpis"]["shift_s"] for s in doc["shifts"])
    return round(judged / span * 3600.0, 2)


def report_problems(rep: dict, docs: dict[str, dict], learned: str, scripted: str,
                    policy_seed: int) -> list[str]:
    """Why `rep` (scripts/v42_cell_report.py --json) is not the final report made from `docs`
    (cell name -> its final result) for training seed `policy_seed` (empty: it is)."""
    from polypanda.evaluation import v42_cell as vc
    out = []
    ig = rep.get("integrity")
    if not isinstance(ig, dict) or "problems" not in ig:
        out.append("has no integrity section")
    elif ig["problems"]:
        out.append(f"has integrity problems: {ig['problems'][:3]}")
    for c in (learned, scripted):
        if c in (rep.get("pending") or []):
            out.append(f"has {c} pending")
    key = f"seed{policy_seed}"
    c1, c2 = (rep.get("C1") or {}).get(key), (rep.get("C2") or {}).get(key)
    if not isinstance(c1, dict) or not isinstance(c2, dict):
        return out + [f"has no C1/C2 result for {key} ({c1!r}, {c2!r})"]
    if c1.get("shifts") != list(vc.FINAL_SEEDS):
        out.append(f"C1.{key} is over the shifts {c1.get('shifts')}, not {list(vc.FINAL_SEEDS)}")
    for cell, field in ((learned, "v42"), (scripted, "fair")):
        doc = docs[cell]
        rate = pooled_rate(doc)
        if c1.get(field) != rate:
            out.append(f"C1.{key}.{field} is {c1.get(field)}, not {cell}'s pooled rate in its "
                       f"result ({rate}): the report was not made from that file")
        q = (rep.get("C3") or {}).get(cell)
        s = doc.get("summary") or {}
        if not isinstance(q, dict):
            out.append(f"has no C3 entry for {cell}")
        elif (q.get("judged"), q.get("modules"), q.get("not_tested")) != (
                s.get("sorted"), s.get("modules"), s.get("not_tested")):
            out.append(f"C3.{cell} judged/modules/not tested are not its result's summary")
    return out


def release_check(root: Path, refs: dict[str, Path], learned: str, scripted: str,
                  report_path: str | Path, lock_entries: dict[str, dict | None]
                  ) -> tuple[list[str], dict]:
    """Every reason release mode refuses (empty: allowed), and what it read: {"docs": cell ->
    result, "report": the report, "files": the sources' records, "policy_seed"}.
    `lock_entries`: each cell's visit times in the cell lock (vc.visit_times_lock)."""
    from polypanda.evaluation import v42_cell as vc
    problems, docs, files = [], {}, {}
    for side, cell in (("learned", learned), ("scripted", scripted)):
        if cell not in refs:
            problems.append(f"the {side} pane ({cell}) has no --reference {cell}=PATH: release "
                            "mode replays committed final results only")
            continue
        info, probs = committed_file(root, refs[cell])
        files[f"{side}_result"] = info
        problems += [f"--reference {cell}: {x}" for x in probs]
        p = Path(refs[cell])
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text())
        except ValueError as exc:
            problems.append(f"--reference {cell}: not JSON ({exc})")
            continue
        info["result_commit"] = (doc.get("git") or {}).get("commit")
        try:
            problems += [f"--reference {cell}: {info['path']} {x}"
                         for x in final_result_problems(doc, cell)]
        except (KeyError, TypeError, AttributeError) as exc:
            problems.append(f"--reference {cell}: not a scripts/run_v42_cell.py result ({exc!r})")
            continue
        c = info["result_commit"]
        if c and _git(root, "merge-base", "--is-ancestor", c, "HEAD").returncode != 0:
            problems.append(f"--reference {cell}: its commit {c} is not an ancestor of HEAD")
        entry = lock_entries.get(cell)
        ran = (doc.get("visit_times") or {}).get("sha256")
        if entry is None:
            problems.append(f"{cell}: no visit times in the cell lock")
        elif entry.get("sha256") != ran:
            problems.append(f"{cell}: the cell lock's visit times (sha256 {entry.get('sha256')})"
                            f" are not the ones its final result ran with ({ran})")
        docs[cell] = doc
    if len(docs) == 2:
        commits = {c: (d.get("git") or {}).get("commit") for c, d in docs.items()}
        if len(set(commits.values())) != 1:
            problems.append(f"the two final results record different commits: {commits}")
    info, probs = committed_file(root, report_path)
    files["final_report"] = info
    problems += [f"--final-report: {x}" for x in probs]
    rep = None
    policy_seed = vc.parse_name(learned)[1]
    if Path(report_path).is_file():
        try:
            rep = json.loads(Path(report_path).read_text())
        except ValueError as exc:
            problems.append(f"--final-report: not JSON ({exc})")
        if rep is not None and len(docs) == 2:
            try:
                problems += [f"--final-report {info['path']} {x}" for x in
                             report_problems(rep, docs, learned, scripted, policy_seed)]
            except (KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
                problems.append(f"--final-report: cannot be checked against the results "
                                f"({exc!r})")
    return problems, {"docs": docs, "report": rep, "files": files, "policy_seed": policy_seed}


def shift_rates(doc: dict) -> dict[int, dict]:
    """Each shift's judged modules per hour: exact (kpis.sorted / kpis.shift_s * 3600) and the
    KPI as recorded (rounded)."""
    return {s["config"]["seed"]: {"exact": s["kpis"]["sorted"] / s["kpis"]["shift_s"] * 3600.0,
                                  "kpi": s["kpis"]["modules_per_hour"]} for s in doc["shifts"]}


def median_shift(learned_doc: dict, scripted_doc: dict, tie: str | None) -> dict:
    """The rule's shift: the median learned-minus-scripted judged modules per hour over the
    final shifts (equal differences ordered by the lower shift seed). An even count has two
    middle shifts: `tie` picks lower (the lower difference), upper, or lower-seed (the lower
    shift seed of the two)."""
    a, b = shift_rates(learned_doc), shift_rates(scripted_doc)
    if sorted(a) != sorted(b):
        raise ValueError(f"the two results have other shifts: {sorted(a)} and {sorted(b)}")
    rows = sorted(({"seed": k, "learned": a[k]["kpi"], "scripted": b[k]["kpi"],
                    "difference": a[k]["exact"] - b[k]["exact"]} for k in a),
                  key=lambda r: (r["difference"], r["seed"]))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    n = len(rows)
    if n == 0:
        raise ValueError("no shifts")
    if n % 2:
        middle = [rows[n // 2]]
        pick = middle[0]
    else:
        middle = [rows[n // 2 - 1], rows[n // 2]]
        if tie not in MEDIAN_TIES:
            raise ValueError(MEDIAN_TIE_HELP)
        pick = {"lower": middle[0], "upper": middle[1],
                "lower-seed": min(middle, key=lambda r: r["seed"])}[tie]
    return {"seed": pick["seed"], "tie": tie, "middle": [r["seed"] for r in middle],
            "ordered_by": "learned minus scripted judged modules per hour, kpis.sorted / "
                          "kpis.shift_s * 3600 unrounded; equal differences by the lower seed",
            "rows": rows}


def pooled_rows(rep: dict, policy_seed: int, learned: str, scripted: str, report_rel: str
                ) -> list[dict]:
    """The end card's pooled rows, as the final report's JSON has them (nothing recomputed):
    [{"label", "big", "cells": [learned, scripted] each {"text", "from": [JSON pointers]}}]."""
    key = f"seed{policy_seed}"
    c1, c2, c3 = rep["C1"][key], rep["C2"][key], rep["C3"]
    ptr = lambda *p: f"{report_rel}#/" + "/".join(str(x) for x in p)  # noqa: E731
    verdict = lambda met: "MET" if met else "MISSED"  # noqa: E731
    cell = lambda text, *ps: {"text": text, "from": list(ps)}  # noqa: E731
    empty = cell("")
    return [
        {"label": "modules per hour, pooled", "big": True,
         "cells": [cell(f"{c1['v42']}", ptr("C1", key, "v42")),
                   cell(f"{c1['fair']}", ptr("C1", key, "fair"))]},
        {"label": "change in modules per hour", "big": False,
         "cells": [cell(f"{c1['change_pct']:+.1f} %  (C1 {verdict(c1['met'])})",
                        ptr("C1", key, "change_pct"), ptr("C1", key, "met")), empty]},
        {"label": "shifts where the learned cell was faster", "big": False,
         "cells": [cell(f"{c1['shifts_above']}", ptr("C1", key, "shifts_above")), empty]},
        {"label": "not tested (to rework), pooled", "big": False,
         "cells": [cell(f"{c2['v42']}  (C2 {verdict(c2['met'])})", ptr("C2", key, "v42"),
                        ptr("C2", key, "met")),
                   cell(f"{c2['fair']}", ptr("C2", key, "fair"))]},
        {"label": "modules sorted (PASS or FAIL), pooled", "big": False,
         "cells": [cell(f"{c3[learned]['judged']} / {c3[learned]['modules']}",
                        ptr("C3", learned, "judged"), ptr("C3", learned, "modules")),
                   cell(f"{c3[scripted]['judged']} / {c3[scripted]['modules']}",
                        ptr("C3", scripted, "judged"), ptr("C3", scripted, "modules"))]},
    ]


def heading(seed: int, n: int, learned: tuple[str, ...], release: bool, all_referenced: bool
            ) -> dict:
    """The clip's title, subtitle, banner and the end card's texts."""
    skills = ", ".join(learned)
    checked = ("each pane's record identical to its committed final result" if release else
               "each pane's record identical to the committed result" if all_referenced else
               "each pane's record identical to the shift run without rendering")
    note = ("modules per hour = modules sorted PASS or FAIL / shift time "
            "(evaluation/test_cell.kpis)")
    if release:
        banner = (f"final shift {seed}, one of six; the pooled numbers on the end card are "
                  "the final result")
        return {"title": "One final shift, two cells: learned vs scripted",
                "sub": f"final shift {seed}, {n} modules; learned: {skills}; counts from each "
                       "shift's record",
                "banner": banner, "banner_box": (55, 60, 72),
                "card_title": f"Final shift {seed}, and the pooled final result",
                "card_sub": f"{n} modules; {checked}",
                "card_note": note + "; pooled: over the six final shifts "
                                    "(scripts/v42_cell_report.py)"}
    proto = seed in THROWAWAY
    banner = (f"PROTOTYPE: throwaway seed {seed}, {n} modules, dev visit times - not a result"
              if proto else f"development shift {seed} - not the final result")
    return {"title": "One shift, two cells: learned vs scripted",
            "sub": f"same {n}-module shift (seed {seed}); learned: {skills}; counts from each "
                   "shift's record",
            "banner": banner, "banner_box": RED,
            "card_title": "The shift's own KPIs",
            "card_sub": f"seed {seed}, {n} modules; {checked}", "card_note": note}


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
    end = rec["kpis"]["shift_s"]
    # kpis.shift_s is rounded to 0.1 s: a module sorted (or sent to rework) in the shift's last
    # 0.05 s comes after it, and is shown at the end, as an event after the end is
    sorted_t = sorted(min(m["t_sorted"] - t0, end) for m in rec["modules"] if m["judged"])
    ticker = []
    for e in rec["events"]:
        # an event after the shift's end (the FAIL bin's settle and last knock-out check after
        # t_end, 242ca0d c11875b) is shown at the end, so the counters end at the KPIs
        t = min(e["t"] - t0, end)
        mod = f" (module {e['module'] + 1})" if e.get("module") is not None else ""
        if e["stage"] == "operator":
            # a routine visit (a tray swap, the rework tray collected) is not an intervention:
            # labelled so, and not counted (evaluation/test_cell.ROUTINE)
            kind = "routine" if e["why"] in ROUTINE else "operator"
            ticker.append((t, kind, f"OPERATOR INTERVENTION: {e['why']}{mod}"
                           if kind == "operator" else routine_label(e["why"])))
        else:
            where = f" at {e['tester']}" if e.get("tester") else ""
            ticker.append((t, "failure", f"{e['stage'].replace('_', ' ')} failed{where}{mod}"))
    for m in rec["modules"]:
        if m["sorted_to"] == "rework_tray" and m["t_sorted"] is not None:
            ticker.append((min(m["t_sorted"] - t0, end), "not_tested",
                           f"NOT TESTED: module {m['index'] + 1} "
                           f"({(m['rework_reason'] or '').replace('_', ' ')}) to rework"))
    ticker.sort(key=lambda x: x[0])
    return {"sorted": sorted_t, "ticker": ticker, "n": len(rec["modules"]),
            "end": end, "kpis": rec["kpis"]}


def routine_label(why: str) -> str:
    return f"routine: {why} (not an intervention)"


def counter_line(failures: int, operator: int, not_tested: int) -> str:
    return (f"failures {failures}    operator interventions {operator}    "
            f"not tested {not_tested}")


COUNTER_SIZE = 28          # the counter line's font size (fits a pane with two-digit counts)


def count(times: list[float], t: float) -> int:
    return bisect.bisect_right(times, t + 1e-9)


def counts_at(tl: dict, t: float) -> dict:
    """What a pane's counters show at simulated time t (compose's, t at most the shift's end)."""
    seen = [e for e in tl["ticker"] if e[0] <= t]
    return {"sorted": count(tl["sorted"], t), "modules": tl["n"],
            **{kd: sum(e[1] == kd for e in seen) for kd in ("failure", "operator", "not_tested")}}


COUNTER_NAMES = {"sorted": "modules sorted", "modules": "modules", "failure": "failures",
                 "operator": "operator interventions", "not_tested": "not tested"}


def counter_problems(tl: dict) -> list[str]:
    """Every counter a pane shows whose value at the shift's end (where the pane stops) is not the
    end card's KPI (empty: all equal). The clip is refused otherwise."""
    shown, k = counts_at(tl, tl["end"]), tl["kpis"]
    kpi = {"sorted": k["sorted"], "modules": k["modules"],
           "failure": sum(k["failures_by_stage"].values()),
           "operator": k["operator_interventions"], "not_tested": k["not_tested"]}
    return [f"{COUNTER_NAMES[c]}: the counter ends at {shown[c]}, the KPI is {kpi[c]}"
            for c in COUNTER_NAMES if shown[c] != kpi[c]]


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
        cnt = counts_at(tl, tt)
        n_sorted = cnt["sorted"]
        dr.text((x0 + 20, yb), f"{n_sorted}", font=font(78, True), fill=(250, 250, 250))
        wn = dr.textbbox((0, 0), f"{n_sorted}", font=font(78, True))[2]
        dr.text((x0 + 32 + wn, yb + 36), f"/ {tl['n']} modules sorted", font=font(34),
                fill=(200, 205, 215))
        line = counter_line(cnt["failure"], cnt["operator"], cnt["not_tested"])
        dr.text((x0 + 22, yb + 104), line, font=font(COUNTER_SIZE), fill=(200, 205, 215))
        if done:
            kp = tl["kpis"]
            tag(dr, (x0 + PW - 470, yb + 30), f"DONE {mmss(tl['end'])}  {kp['modules_per_hour']}"
                f" /h", GREEN, 34)
    if head.get("banner"):
        centred(dr, H - 50, head["banner"], font(28, True), (255, 255, 255),
                box=tuple(head.get("banner_box", RED)) + (230,))
    return np.asarray(img)


SHIFT_ROWS = [("modules per hour", lambda k: f"{k['modules_per_hour']}"),
              ("modules sorted (PASS or FAIL)", lambda k: f"{k['sorted']} / {k['modules']}"),
              ("shift time (simulated)", lambda k: f"{mmss(k['shift_s'])}  ({k['shift_s']:.0f} s)"),
              ("sorted correctly", lambda k: f"{k['sort_correct']}"),
              ("not tested (to rework)", lambda k: f"{k['not_tested']}"),
              ("operator interventions", lambda k: f"{k['operator_interventions']}"),
              ("failures (retried or cleared)",
               lambda k: f"{sum(k['failures_by_stage'].values())}")]


def end_card(tls, labels, head: dict, pooled: list[dict] | None = None) -> np.ndarray:
    """The shift's own KPIs per pane; with `pooled` (release mode: pooled_rows), below them the
    final report's pooled numbers, in a compact layout."""
    if pooled is not None:
        return _release_card(tls, labels, head, pooled)
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    centred(dr, 40, head["card_title"], font(50, True), (240, 240, 240))
    centred(dr, 112, head["card_sub"], font(28), (185, 190, 200))
    rows = SHIFT_ROWS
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
        centred(dr, H - 60, head["banner"], font(30, True), (255, 255, 255),
                box=tuple(head.get("banner_box", RED)) + (230,))
    return np.asarray(img)


def _release_card(tls, labels, head: dict, pooled: list[dict]) -> np.ndarray:
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    centred(dr, 26, head["card_title"], font(46, True), (240, 240, 240))
    centred(dr, 90, head["card_sub"], font(26), (185, 190, 200))
    xs = (120, 900, 1420)
    for k, (lab, col) in enumerate(zip(labels, (BLUE, ORANGE), strict=True)):
        tag(dr, (xs[k + 1], 150), lab.split(" (")[0], col, 30)

    def section(y: int, text: str) -> None:
        dr.text((xs[0] - 40, y), text, font=font(28, True), fill=(235, 200, 120))
        dr.line((xs[0] - 40, y + 38, W - 80, y + 38), fill=(70, 75, 85), width=2)

    def rows(y: int, items) -> int:
        for name, texts, big in items:
            dr.text((xs[0], y + (10 if big else 0)), name, font=font(32 if big else 28),
                    fill=(175, 180, 190))
            for k, txt in enumerate(texts):
                dr.text((xs[k + 1], y), txt, font=font(52 if big else 32, True),
                        fill=(250, 250, 250))
            y += 74 if big else 44
        return y

    section(205, head.get("card_shift", "this shift"))
    y = rows(255, [(name, [fn(tl["kpis"]) for tl in tls], i == 0)
                   for i, (name, fn) in enumerate(SHIFT_ROWS)])
    section(y + 12, head.get("card_pooled", "pooled over the six final shifts"))
    y = rows(y + 62, [(r["label"], [c["text"] for c in r["cells"]], r["big"]) for r in pooled])
    centred(dr, y + 8, head["card_note"], font(22), (200, 205, 215))
    if head.get("banner"):
        centred(dr, H - 56, head["banner"], font(28, True), (255, 255, 255),
                box=tuple(head.get("banner_box", RED)) + (230,))
    return np.asarray(img)


def open_writer(ffmpeg: str, path: Path, fps: int, crf: int) -> subprocess.Popen:
    return subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                             "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-an",
                             "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def find_ffmpeg(given: str | None) -> str | None:
    """--ffmpeg (a path, or a name on PATH), else imageio-ffmpeg's, else ffmpeg on PATH."""
    if given:
        return given if Path(given).exists() or os.sep in given else shutil.which(given) or given
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg")


def ffmpeg_problems(exe: str | None) -> list[str]:
    """Why `exe` cannot encode the clip (empty: it can): missing, not executable, not running,
    or without libx264."""
    hint = "--ffmpeg <path> (or the media group's imageio-ffmpeg, or ffmpeg on PATH)"
    if exe is None:
        return [f"no ffmpeg found: {hint}"]
    p = Path(exe)
    if not p.is_file():
        return [f"ffmpeg {exe}: no such file: {hint}"]
    if not os.access(p, os.X_OK):
        return [f"ffmpeg {exe}: not executable"]
    try:
        r = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True,
                           timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"ffmpeg {exe} does not run: {exc}"]
    if r.returncode != 0:
        return [f"ffmpeg {exe} -encoders exited {r.returncode}: {r.stderr.strip()[:200]}"]
    if "libx264" not in r.stdout:
        return [f"ffmpeg {exe} has no libx264 encoder (the clip is H.264)"]
    return []


def sources_record(seed: int, selection: dict | None, ctx: dict, pooled: list[dict],
                   learned: str, scripted: str, root: Path) -> dict:
    """<out>.sources.json: every number on the release end card and where it comes from."""
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    shift = {}
    for side, cell in (("learned", learned), ("scripted", scripted)):
        f = ctx["files"][f"{side}_result"]
        i = [s["config"]["seed"] for s in ctx["docs"][cell]["shifts"]].index(seed)
        shift[side] = {"cell": cell, "from": f"{f['path']}#/shifts/{i}/kpis",
                       "note": "the rendered shift's KPIs, its record identical to this shift"}
    return {"what": "the sources of the numbers on the release clip's end card",
            "head": head, "seed": seed, "selection": selection, "files": ctx["files"],
            "end_card": {"this_shift": shift,
                         "pooled": [{"label": r["label"],
                                     "learned": r["cells"][0], "scripted": r["cells"][1]}
                                    for r in pooled]}}


# --- main -----------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[1:]))
    p.add_argument("--seed", type=int, default=None,
                   help="the shift's seed: throwaway 551000-556999 or development 4-99; with "
                        "--release a final shift 2001-2006 (or --select)")
    p.add_argument("--release", action="store_true",
                   help="release mode: a checked replay of a committed final shift (see the "
                        "docstring's RELEASE MODE)")
    p.add_argument("--select", choices=("median",), default=None,
                   help="pick the final shift by the approved rule instead of --seed "
                        "(--release; needs --median-tie)")
    p.add_argument("--median-tie", choices=MEDIAN_TIES, default=None,
                   help="which of the two middle shifts (no default: " + MEDIAN_TIE_HELP + ")")
    p.add_argument("--final-report", default=None,
                   help=f"the committed final report (release mode; default {FINAL_REPORT})")
    p.add_argument("--n", type=int, default=None,
                   help="modules in the shift (default 5; release mode 30)")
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
    args = p.parse_args(argv)

    from polypanda.evaluation import v42_cell as vc
    # --- the arguments (nothing read yet) ---
    if (args.seed is None) == (args.select is None):
        p.error("give --seed, or --select median (release mode)")
    if args.select and not args.release:
        p.error("--select picks one of the final shifts: release mode only (--release)")
    if args.median_tie and not args.select:
        p.error("--median-tie is --select median's")
    if args.select == "median" and args.median_tie is None:
        p.error(MEDIAN_TIE_HELP)
    if args.final_report and not args.release:
        p.error("--final-report is release mode's")
    if args.n is None:
        args.n = vc.FINAL_MODULES if args.release else 5
    sides = {"learned": args.learned_cell, "scripted": args.scripted_cell}
    refs = {}
    for r in args.reference:
        name, _, path = r.partition("=")
        if name not in sides.values() or not path:
            p.error(f"--reference {r}: {name} is neither pane's cell (CELL=PATH)")
        refs[name] = Path(path)
    if args.release:
        bad = []
        if (args.learned_cell, args.scripted_cell) != RELEASE_CELLS:
            bad.append(f"the cells are {args.learned_cell} beside {args.scripted_cell}: the "
                       f"approved rule's are {RELEASE_CELLS[0]} beside {RELEASE_CELLS[1]}")
        if args.n != vc.FINAL_MODULES:
            bad.append(f"--n {args.n}: a final shift has {vc.FINAL_MODULES} modules")
        if args.candidates:
            bad.append("--candidates: a final shift never runs non-binding stand-ins")
        if args.max_time is not None:
            bad.append("--max-time: a final shift runs to its end")
        for side in sides:
            if getattr(args, f"visit_times_{side}") is not None:
                bad.append(f"--visit-times-{side}: a final shift runs the cell lock's visit times")
        for side, name in sides.items():
            if name not in refs:
                bad.append(f"the {side} pane ({name}) has no --reference {name}=PATH: release "
                           "mode replays committed final results only")
        if bad:
            p.error("REFUSED, release mode:\n  - " + "\n  - ".join(bad))
    for d in ("results", "runs"):
        if Path(os.path.abspath(args.out)).is_relative_to((ROOT / d).absolute()):
            p.error(f"--out inside {d}/")
    # --- ffmpeg, before anything is simulated ---
    ffmpeg = find_ffmpeg(args.ffmpeg)
    problems = ffmpeg_problems(ffmpeg)
    if problems:
        p.error("; ".join(problems))
    print(f"ffmpeg: {ffmpeg}", flush=True)
    # --- release mode: the committed final results and report; the shift ---
    ctx, selection = None, None
    if args.release:
        report_path = args.final_report or str(ROOT / FINAL_REPORT)
        lock = {c: vc.visit_times_lock(c) for c in sides.values()}
        problems, ctx = release_check(ROOT, refs, args.learned_cell, args.scripted_cell,
                                      report_path, lock)
        for c in sides.values():              # the lock's file on disk is the lock's (sha256)
            if lock[c] is not None:
                problems += vc.visit_times_problems(c)
        if problems:
            p.error("REFUSED, release mode:\n  - " + "\n  - ".join(problems))
        if args.select == "median":
            selection = median_shift(ctx["docs"][args.learned_cell],
                                     ctx["docs"][args.scripted_cell], args.median_tie)
            print(f"--select median, --median-tie {args.median_tie}: ordered by "
                  f"{selection['ordered_by']}", flush=True)
            for r in selection["rows"]:
                mark = ("  <- picked" if r["seed"] == selection["seed"] else
                        "  (middle)" if r["seed"] in selection["middle"] else "")
                print(f"   {r['rank']}. shift {r['seed']}: {r['learned']} - {r['scripted']} "
                      f"= {r['difference']:+.2f} /h{mark}", flush=True)
            args.seed = selection["seed"]
    problems = seed_problems(args.seed, args.release)
    if problems:
        p.error("; ".join(problems))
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
    if args.release and not all(c.binding for c in cells.values()):
        p.error("REFUSED, release mode: a cell is non-binding")
    for name, path in refs.items():         # the shift is in each reference (before any run)
        try:
            reference_record(path, name, args.seed, args.n)
        except (OSError, ValueError, KeyError) as exc:
            p.error(f"--reference {name}: {exc}")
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
    if args.release:
        print(f"RELEASE: final shift {args.seed}, every check passed; the end card's pooled "
              "numbers from:", flush=True)
        for k, f in ctx["files"].items():
            print(f"   {k}: {f['path']} (blob {f['git_blob']}, sha256 {f['sha256'][:16]})",
                  flush=True)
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
        off = counter_problems(tl)
        if off:
            raise SystemExit(f"{s}: the counters do not end at the end card's KPIs: "
                             + "; ".join(off))
    lc = cells["learned"]
    labels = (f"learned cell ({lc.name}{', NON-BINDING' if not lc.binding else ''})",
              f"scripted cell ({cells['scripted'].name}, all scripted)")
    # every pane's record and frame times, so the clip can be re-composed or audited later
    (args.out.parent / f"{args.out.name}_records.json").write_text(json.dumps(
        {s: {"cell": runs[s]["cell"], "t0": runs[s]["t0"], "frames": runs[s]["frames"],
             "record": runs[s]["record"]} for s in runs}, default=str))
    proto = args.seed in THROWAWAY
    head = heading(args.seed, args.n, lc.learned, args.release,
                   all(c in refs for c in sides.values()))
    pooled = None
    if args.release:
        pooled = pooled_rows(ctx["report"], ctx["policy_seed"], args.learned_cell,
                             args.scripted_cell, ctx["files"]["final_report"]["path"])
        head |= {"card_shift": f"this shift (final shift {args.seed}, one of six)",
                 "card_pooled": "pooled over the six final shifts (the final report, "
                                f"{ctx['files']['final_report']['path']})"}
    panes = [PaneFrames(frames_dir / s, runs[s]["frames"]) for s in ("learned", "scripted")]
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
    card = end_card(tls, labels, head, pooled)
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
    if args.release:
        src = args.out.parent / f"{args.out.name}.sources.json"
        src.write_text(json.dumps(sources_record(args.seed, selection, ctx, pooled,
                                                 args.learned_cell, args.scripted_cell, ROOT),
                                  indent=1, default=str))
        files.append(src)

    # --- the report: the KPIs, the check, the costs ---
    report = {"what": __doc__.split("\n")[0], "seed": args.seed, "n": args.n,
              "prototype": proto, "release": args.release, "selection": selection,
              "speed": args.speed, "fps": args.fps,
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
