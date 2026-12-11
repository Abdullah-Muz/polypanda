"""v4.3 phase 5: render the full-process video of the test cell (docs/v4_3_plan.md section 9;
docs/v4_3_video.md).

One physics shift of a v4.3 cell (default the all-RL cell of training seed 0, decision 12) on a
v4.3 development seed (default 100), filmed (visualization/cell_video.FilmRecorder: it only
reads; the shift is the same as unfilmed), and beside it the baseline cell's shift of the same
seed (default the fair scripted cell), put together into one MP4
(visualization/cell_film.compose): a title card naming every slot's lock, one module through the
cell in real time, the whole shift sped up beside the baseline with captions (each step LEARNED
(PPO) with its lock, or SCRIPTED), the scheduler's decisions and the shift's timeline, and an end
card.

The inputs come from the lock files, resolved and checked as scripts/run_v43_cell.py does
(evaluation/v43_video.plan_take): the skill locks (configs/cell_locks.yaml), the v4.2 cell lock's
visit times (configs/v42_cells.yaml cell_lock), the scheduler lock
(configs/scheduler_locks.yaml). **Binding** (the default) refuses unless every guard of the v4.3
final shifts but their seeds holds, and a clean tree; `--non-binding` allows named stand-ins
(`--candidates`, `--visit-times`, `--scheduler-run`, `--stand-in-scheduler svf`, `--scheduler
lw`), shown on every frame. Always refused: a seed outside 100-119, any lock or digest mismatch.

  # the video of section 9, once the v4.2 cell lock and the scheduler lock exist:
  MUJOCO_GL=egl nice -n 19 uv run python scripts/render_cell_video.py --verify
  # a smoke film today (stand-ins, short):
  MUJOCO_GL=egl nice -n 19 uv run python scripts/render_cell_video.py --non-binding \
      --candidates --visit-times results/v4/v43_headroom/timing_scripted.json \
      --stand-in-scheduler svf --seed 110 --n 3 --out ~/scratch/v43_video/sample_smoke.mp4
  # put the film together again from its takes (no physics):
  uv run python scripts/render_cell_video.py --compose-only <out>.json

Writes <out> (MP4), <out>.json (the takes, their locks, the fingerprints, the timings) and
<out>_takes/ (each shift's raw frames, frame records and result: what --compose-only reads).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("LP_NUM_THREADS", "1")     # Mesa's llvmpipe: one thread per renderer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path.home() / "scratch" / "v43_video"


def _roundtrip(x):
    return json.loads(json.dumps(x, default=str))


def _film(job: dict) -> dict:
    """One take: its shift, filmed (job["record"]) or not (the check run)."""
    import imageio.v2 as imageio
    import torch

    from polypanda.evaluation.test_cell import run_shift
    from polypanda.evaluation.v43_video import build_run_kwargs, fingerprint
    from polypanda.visualization.cell_video import FilmRecorder
    torch.set_num_threads(1)
    kw = build_run_kwargs(job["kwargs"])
    if job.get("max_time") is not None:
        kw["max_time"] = job["max_time"]
    start = time.perf_counter()
    if not job["record"]:
        out = _roundtrip(run_shift(**kw))
        return {"role": job["role"], "recorded": False, "fingerprint": fingerprint(out),
                "wall_s": round(time.perf_counter() - start, 1)}
    work = Path(job["work"])
    work.mkdir(parents=True, exist_ok=True)
    writers: dict = {}

    def sink(stream: str, frame) -> None:
        if stream not in writers:
            writers[stream] = imageio.get_writer(
                str(work / f"{stream}.mp4"), fps=job["fps"], codec="libx264", quality=9,
                macro_block_size=8, pixelformat="yuv420p")
        writers[stream].append_data(frame)

    held: dict = {}

    def recorder(ctl):
        held["r"] = FilmRecorder(ctl, width=job["width"], height=job["height"], fps=job["fps"],
                                 speed=job["speed"], featured=job["featured"], sink=sink)
        held["ctl"] = ctl
        return held["r"].attached()

    try:
        out = run_shift(**kw, recorder=recorder)
    finally:
        for w in writers.values():
            w.close()
    out["t_start"] = float(held["ctl"].t_start)
    out = _roundtrip(out)
    r = held["r"]
    (work / "shift.json").write_text(json.dumps(out))
    (work / "frames.json").write_text(json.dumps(r.records))
    wall = time.perf_counter() - start
    return {"role": job["role"], "recorded": True, "fingerprint": fingerprint(out),
            "wall_s": round(wall, 1), "render_s": round(r.render_s, 1),
            "physics_s": round(wall - r.render_s, 1), "frames": dict(r.counts),
            "shift_s": out["kpis"]["shift_s"],
            "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}


def git_state() -> dict:
    run = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=ROOT  # noqa: E731
                                    ).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def plan(args, p: argparse.ArgumentParser) -> list:
    """The takes (main, then the baseline), every check done; refusals through p.error."""
    from polypanda.evaluation.v43_video import plan_take
    from polypanda.scheduling import v43_lock as lk
    entry = lk.load_entry()
    takes, problems = [], []
    for role, name in (("main", args.cell), ("baseline", args.baseline)):
        if name is None:
            continue
        policy_opts = {"scheduler_run": args.scheduler_run, "stand_in": args.stand_in_scheduler}
        if not name.startswith("allrl"):
            policy_opts = {"scheduler": args.scheduler} if args.scheduler else {}
        take, bad = plan_take(name, args.seed, args.n, non_binding=args.non_binding,
                              candidates=args.candidates, visit_times=args.visit_times,
                              entry=entry, **policy_opts)
        problems += [f"{role} ({name}): {b}" for b in bad]
        takes.append((role, take))
    if not args.non_binding:
        if args.max_time is not None:
            problems.append("--max-time cuts the shift short: a development film only "
                            "(--non-binding)")
        if git_state()["dirty"]:
            problems.append("a binding film is rendered from a clean, committed tree")
    if os.environ.get("MUJOCO_GL") != "egl":
        problems.append("MUJOCO_GL=egl: the film and the cell's own cameras render off-screen "
                        "with EGL, as every physics shift runs")
    if problems:
        p.error("REFUSED:\n  - " + "\n  - ".join(dict.fromkeys(problems)))
    return takes


def compose_from(meta_path: Path, out: Path | None = None) -> dict:
    """The film put together from a rendered film's takes (<out>.json, <out>_takes/)."""
    from polypanda.evaluation.v43_video import action_probs
    from polypanda.visualization.cell_film import Reel, compose
    meta = json.loads(Path(meta_path).read_text())
    reels = []
    for t in meta["takes"]:
        work = Path(t["work"])
        result = json.loads((work / "shift.json").read_text())
        probs = None
        pol = t["take"]["scheduler"].get("policy", "")
        if str(pol).startswith("run:") and "decisions" in result:
            probs = action_probs(pol, [d["obs"] for d in result["decisions"]])
        reels.append(Reel(t["take"] | {"binding": t["take"]["binding"]}, result,
                          json.loads((work / "frames.json").read_text()),
                          work / "overview.mp4", work / "featured.mp4", probs))
    a = meta["args"]
    start = time.perf_counter()
    counts = compose(reels[0], reels[1] if len(reels) > 1 else None, out or Path(a["out"]),
                     {"seed": a["seed"], "n": a["n"]}, width=a["width"], height=a["height"],
                     fps=a["fps"], speed=a["speed"],
                     featured=None if a["featured"] < 0 else a["featured"])
    return counts | {"compose_s": round(time.perf_counter() - start, 1)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cell", default="allrl_seed0", help="the filmed v4.3 cell (left)")
    p.add_argument("--baseline", default="fair",
                   help="the cell beside it, same seed (right); 'none' for none")
    p.add_argument("--seed", type=int, default=100, help="a v4.3 development seed (100-119)")
    p.add_argument("--n", type=int, default=30, help="modules in the shift")
    p.add_argument("--featured", type=int, default=0,
                   help="the module followed in real time (-1: none)")
    p.add_argument("--speed", type=float, default=20.0, help="the sped-up shift: x real time")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--width", type=int, default=960, help="each view's width (the video: 2x)")
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--non-binding", action="store_true",
                   help="a development film: allow the stand-ins below, named on every frame")
    p.add_argument("--candidates", action="store_true",
                   help="non-binding: an unlocked v4.2 skill's candidate stands in")
    p.add_argument("--visit-times", default=None,
                   help="non-binding: the visit times (default: the v4.2 cell lock's)")
    p.add_argument("--scheduler-run", default=None,
                   help="non-binding: a candidate scheduler run (default: the scheduler lock's)")
    p.add_argument("--stand-in-scheduler", choices=("svf",), default=None,
                   help="non-binding: svf through the policy path, labelled NOT learned")
    p.add_argument("--scheduler", choices=("lw", "svf"), default=None,
                   help="non-binding: another rule for the svf cells")
    p.add_argument("--max-time", type=float, default=None,
                   help="non-binding: stop the shifts at this simulated time (s)")
    p.add_argument("--verify", action="store_true",
                   help="also run each shift unfilmed and require the same fingerprint")
    p.add_argument("--check-against", type=Path, default=None,
                   help="a scripts/run_v43_cell.py result of the main cell with this seed: the "
                        "filmed shift must have its fingerprint")
    p.add_argument("--jobs", type=int, default=2, help="processes at once (at most 4)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--compose-only", type=Path, default=None,
                   help="put a rendered film together again from its <out>.json")
    args = p.parse_args(argv)
    if args.compose_only is not None:
        counts = compose_from(args.compose_only)
        print(f"composed {counts}")
        return
    args.baseline = None if args.baseline in (None, "none") else args.baseline
    args.jobs = max(1, min(args.jobs, 4))
    takes = plan(args, p)
    tag = f"{args.cell}_seed{args.seed}_n{args.n}" + (f"_vs_{args.baseline}" if args.baseline
                                                       else "")
    out = Path(args.out or DEFAULT_OUT / f"{tag}.mp4").expanduser()
    meta_path = out.with_suffix(".json")
    work = out.parent / f"{out.stem}_takes"
    binding = all(t.binding for _, t in takes)
    print(f"{'BINDING' if binding else 'NON-BINDING'} film: seed {args.seed}, {args.n} modules "
          f"-> {out}")
    for role, t in takes:
        print(f"  {role}: {t.name} (scheduler: {t.scheduler.get('label', t.scheduler['kind'])})")
        for slot, rec in t.skills.items():
            print(f"     {slot:9s} {rec['actor']}"
                  + (f" (lock of seed {rec['locked_seed']})" if rec.get("locked_seed") is not None
                     else ""))
        print(f"     visit times {t.visit_times.get('file')} ({t.visit_times.get('sha256')}, "
              f"{'the cell lock' if t.visit_times.get('locked') else 'NOT the cell lock'})")
        for nb in t.non_binding:
            print(f"     NON-BINDING: {nb}")
    if args.dry_run:
        print("dry run: every check passed; nothing run")
        return
    if (out.exists() or meta_path.exists()) and not args.force:
        p.error(f"{out} exists (--out another file, or --force)")
    if work.exists():
        shutil.rmtree(work)
    jobs = []
    for role, t in takes:
        base = {"role": role, "kwargs": t.kwargs, "max_time": args.max_time}
        jobs.append(base | {"record": True, "work": str(work / role), "width": args.width,
                            "height": args.height, "fps": args.fps, "speed": args.speed,
                            "featured": (args.featured if role == "main" and args.featured >= 0
                                         else None)})
        if args.verify:
            jobs.append(base | {"record": False})
    start = time.perf_counter()
    with Pool(min(args.jobs, len(jobs)), maxtasksperchild=1) as pool:
        done = pool.map(_film, jobs, chunksize=1)
    physics_wall = time.perf_counter() - start
    checks = []
    for role, _ in takes:
        rec = next(d for d in done if d["role"] == role and d["recorded"])
        for d in done:
            if d["role"] == role and not d["recorded"]:
                checks.append({"role": role, "against": "the same shift, unfilmed",
                               "same": d["fingerprint"] == rec["fingerprint"],
                               "filmed": rec["fingerprint"], "unfilmed": d["fingerprint"]})
    if args.check_against is not None:
        from polypanda.evaluation.v43_video import fingerprint
        ref = json.loads(args.check_against.read_text())
        rec = next(d for d in done if d["role"] == "main" and d["recorded"])
        if ref.get("v43_cell") != args.cell:
            p.error(f"{args.check_against} is {ref.get('v43_cell')}'s, not {args.cell}'s")
        shift = next((s for s in ref["shifts"] if s["config"]["seed"] == args.seed), None)
        if shift is None:
            p.error(f"{args.check_against} has no shift of seed {args.seed}")
        checks.append({"role": "main", "against": str(args.check_against),
                       "same": fingerprint(shift) == rec["fingerprint"],
                       "filmed": rec["fingerprint"], "unfilmed": fingerprint(shift)})
    meta = {"about": "v4.3 full-process video (scripts/render_cell_video.py)",
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
            | {"out": str(out)}, "git": git_state(),
            "env": {k: os.environ.get(k) for k in ("MUJOCO_GL", "LP_NUM_THREADS")},
            "binding": binding,
            "takes": [{"role": role, "take": t.as_dict(), "work": str(work / role),
                       "run": next(d for d in done if d["role"] == role and d["recorded"])}
                      for role, t in takes],
            "checks": checks, "physics_and_render_wall_s": round(physics_wall, 1)}
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    for d in done:
        what = (f"filmed: {d['frames']}, physics {d['physics_s']} s + render {d['render_s']} s"
                if d["recorded"] else "unfilmed check")
        print(f"  {d['role']}: {d['fingerprint']} ({what}, {d['wall_s']} s wall)")
    bad = [c for c in checks if not c["same"]]
    for c in checks:
        print(f"  check {c['role']} against {c['against']}: "
              f"{'SAME' if c['same'] else 'DIFFERENT'} ({c['filmed']} / {c['unfilmed']})")
    if bad:
        print("REFUSED: the filmed shift is not the shift (see the checks); no video written")
        sys.exit(1)
    counts = compose_from(meta_path, out)
    meta["video"] = counts | {"file": str(out), "bytes": out.stat().st_size}
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {counts['seconds']} s of video; "
          f"compose {counts['compose_s']} s)")


if __name__ == "__main__":
    main()
