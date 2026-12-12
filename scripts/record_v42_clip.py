"""Record the v4.2 clip (about 20 s): the locked learned pick and place, each beside its
speed-matched scripted baseline on the same development episode, side by side in real time.

Usage: MUJOCO_GL=egl PYTHONPATH=scripts uv run --group media python scripts/record_v42_clip.py \\
           --out media/v42_clip [--seed 0] [--look electronics|plain] [--gif] [--dry-run]
Run it from the checkout holding the locked runs (runs/). It writes <out>.mp4,
<out>_report.json and the stills <out>_{pick,place}_{mid,end}.png (and <out>.gif with --gif);
--out may not lie inside results/ or runs/. --dry-run prints the episodes the rule picks and
stops (no simulation, nothing written).

Segments (20 fps: one frame per 50 ms control step, real time):
  1. the pick, on cell_pick_dev_v1: the locked learned pick (runs/cell_pick_r3_seed<S>, final,
     deterministic, in its run's env, as scripts/evaluate_pick_policy_dev.py runs it) beside the
     env's speed-matched scripted pick (ScriptedPickPolicy, fast_scripts, as
     scripts/evaluate_v42_dev_scripts.py pick runs it), both from the episode's noise seed;
  2. the place, on place_dev_v1: the locked learned place (runs/cell_place_r2_seed<S>, final,
     as scripts/evaluate_place_policy_dev.py runs it) beside the fair scripted place
     (evaluation/cell_place.run_script FAIR, fast_scripts, as evaluate_v42_dev_scripts.py place).
The shorter take holds its last frame; both then hold --hold-s with the env's outcome.

Episodes: development sets only (the final and stretch sets are refused), chosen by a rule fixed
in this script before any frame is drawn, from the committed development results of the locked
seed and of the script: the pick's results/v4/v42_pick_r3/dev_seed<S>.json and
results/v4/v42_sets/pick_dev.json; the place's results/v4/v42_place_r2/seed<S>_final_place_dev.json
and results/v4/v42_sets/place_dev.json.
- The candidates: the episodes both actors succeed on (the place: the tray pockets only, not the
  fail bin).
- The most typical by time: the smallest score
      |t_l - t_l~| / t_l~ + |t_s - t_s~| / t_s~
  (t_l, t_s: the learned and the scripted time to success; t~: their medians over the
  candidates); ties to the lower index.
For seed 0 this is cell_pick_dev_v1 #3 and place_dev_v1 #10, the episodes of the 2026-12-11 clip.
Each learned checkpoint is checked against configs/cell_locks.yaml, and each actor's outcome
(success, failure, time) against its committed row: if any differs, the script stops before
drawing a frame.

The look (render only; the physics never sees any of it): every episode is simulated in its
evaluator's own scene, and the full integration state is recorded after every control step
(through the env's own control hook). --look electronics (the default) draws the recorded states
in a separately compiled TWIN of that scene with v4.1's electronics look, as
scripts/record_v41_short.py does: the same scene builder with the cell's dressing on (and, for
the pick's scene, the electronics theme and the sensor-module look on the held part,
test_cell.add_module_look), visual geoms only, a 25 deg field of view. The twin gets the
episode's layout (body placements, joint axes and ranges, and every geom the episode changed
from a fresh build of the plain scene, by name) and the states joint by joint, by name.
--look plain draws them in the evaluator's own scene. No reflections or shadows either way.
Deterministic given its arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np
import yaml
from evaluate_v42_dev_scripts import DEV, load_dev
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v4"
LOCKS = ROOT / "configs" / "cell_locks.yaml"
SKILLS = ("pick", "place")
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BLUE, ORANGE, GREEN, RED = (40, 110, 210), (225, 120, 20), (30, 140, 60), (180, 40, 40)
BG = (24, 26, 30)
W, H = 1920, 1080          # the canvas
PW, PH = 952, 714          # one panel
TOP = 150                  # the panels' top edge
LOOKS = ("electronics", "plain")
CAMERAS = {    # per look: azimuth, elevation (deg), distance (m)
    "plain": {"pick": (225.0, -22.0, 1.15), "place": (225.0, -32.0, 0.85)},
    "electronics": {"pick": (225.0, -22.0, 1.8), "place": (210.0, -40.0, 1.5)},
}
FOVY = 25.0                # the electronics look's vertical field of view (deg), as v4.1's
PLACE_LOOK_DZ = 0.08       # the place camera looks this far over the pocket (m)


# --- the episodes, by the rule fixed in advance -------------------------------------------------
def dev_set(skill: str, name: str) -> str:
    """`name`, if it is `skill`'s development set; held-out (final, stretch) sets are refused."""
    if "_final_" in name or "stretch" in name:
        raise ValueError(f"{name} is a held-out set (one-shot, run once after a lock), not for "
                         f"videos: use the development set {DEV[skill]}")
    if name != DEV[skill]:
        raise ValueError(f"{name} is not the {skill}'s development set ({DEV[skill]})")
    return name


def lock_of(skill: str, seed: int) -> tuple[Path, str, list[str]]:
    """The locked run, checkpoint and sha256 prefixes of `skill` for training seed `seed`."""
    locks = yaml.safe_load(LOCKS.read_text())[skill]
    if seed not in locks["seeds"]:
        raise ValueError(f"the {skill} has no locked seed {seed} ({sorted(locks['seeds'])})")
    run, which = locks["run"].format(seed=seed).split("@")
    return Path(run), which, locks["seeds"][seed]


def result_files(skill: str, seed: int, results: Path = RESULTS) -> tuple[Path, Path]:
    """The committed dev results: the locked seed's, the script's."""
    if skill == "pick":
        return results / "v42_pick_r3" / f"dev_seed{seed}.json", results / "v42_sets/pick_dev.json"
    return (results / "v42_place_r2" / f"seed{seed}_final_place_dev.json",
            results / "v42_sets" / "place_dev.json")


def _outcome(skill: str, row: dict) -> dict:
    return row["actor"] if skill == "pick" else row


def _rel(p: Path) -> str:
    return os.path.relpath(p, ROOT)


def choose(skill: str, seed: int, set_name: str, results: Path = RESULTS) -> tuple[int, dict]:
    """The rule (module docstring) on the committed dev results: the episode's index, and what
    the choice rests on (with the two committed rows' outcomes)."""
    dev_set(skill, set_name)
    run, which, _ = lock_of(skill, seed)
    lp, sp = result_files(skill, seed, results)
    learned, script = json.loads(lp.read_text()), json.loads(sp.read_text())
    for p, d in ((lp, learned), (sp, script)):
        if d["summary"]["set"] != set_name:
            raise ValueError(f"{_rel(p)} is on {d['summary']['set']}, not {set_name}")
    if learned["summary"]["set_digest"] != script["summary"]["set_digest"]:
        raise ValueError(f"{_rel(lp)} and {_rel(sp)} are not on the same episodes")
    if Path(learned["run"]).name != run.name or learned["which"] != which:
        raise ValueError(f"{_rel(lp)} is {Path(learned['run']).name}@{learned['which']}, not the "
                         f"lock's {run.name}@{which}")
    lrows, srows = learned["rows"], script["rows"]
    if len(lrows) != len(srows) or any(a["i"] != i or b["i"] != i
                                       for i, (a, b) in enumerate(zip(lrows, srows, strict=True))):
        raise ValueError(f"{_rel(lp)} and {_rel(sp)}: the rows are not aligned")
    L = [_outcome(skill, r) for r in lrows]
    S = [_outcome(skill, r) for r in srows]
    cands = [i for i in range(len(L)) if L[i]["success"] and S[i]["success"]
             and (skill == "pick" or srows[i]["where"] != "fail_bin")]
    if not cands:
        raise ValueError(f"{skill}, seed {seed}: no episode meets the rule")
    ml = float(np.median([L[i]["time_s"] for i in cands]))
    ms = float(np.median([S[i]["time_s"] for i in cands]))
    scored = sorted((round(abs(L[i]["time_s"] - ml) / ml + abs(S[i]["time_s"] - ms) / ms, 4), i)
                    for i in cands)
    score, index = scored[0]
    where = (f" ({srows[index]['where'].replace('_', ' ')} pocket {srows[index]['pocket']})"
             if skill == "place" else f" (tester {srows[index]['tester']})")
    print(f"{skill}: rule over {len(cands)} candidates of {len(L)} {set_name} episodes (learned "
          f"seed {seed} and script both succeed{', tray pockets only' if skill == 'place' else ''}"
          f"). Medians over them: learned {ml:.2f} s, scripted {ms:.2f} s. Score = |t_l - "
          f"{ml:.2f}|/{ml:.2f} + |t_s - {ms:.2f}|/{ms:.2f}, ties to the lower index. Chosen "
          f"#{index}{where}: learned {L[index]['time_s']} s, scripted {S[index]['time_s']} s, "
          f"score {score:.4f} (next: {', '.join(f'#{i} {s:.4f}' for s, i in scored[1:4])})",
          flush=True)
    keys = ("success", "failure", "time_s")
    return index, {"set": set_name, "index": index, "seed": seed, "rule_candidates": len(cands),
                   "episodes": len(L), "median_time_s": {"learned": ml, "scripted": ms},
                   "score": score, "next": [[i, s] for s, i in scored[1:4]],
                   "files": [_rel(lp), _rel(sp)],
                   "committed": {"learned": {k: L[index][k] for k in keys},
                                 "scripted": {k: S[index][k] for k in keys}}}


# --- recording the simulations ------------------------------------------------------------------
@dataclass
class Take:
    """One actor on one episode: the env, the integration state after every control step, the
    env's outcome."""
    env: object
    dt: float
    actor: dict
    states: list = field(default_factory=list)
    out: dict = field(default_factory=dict)


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def check_lock(skill: str, seed: int) -> tuple[Path, str, dict]:
    run, which, want = lock_of(skill, seed)
    got = [sha16(run / f"{which}_model.zip"), sha16(run / f"{which}_vecnormalize.pkl")]
    if got != want:
        raise SystemExit(f"{skill} seed {seed}: {run} has {got}, not the lock's {want}")
    return run, which, {"run": str(run), "checkpoint": which, "sha256_16": got, "lock": "match"}


def record(env, take: Take) -> Take:
    """Record the full integration state after every control step, through the env's own hook
    (its _attach_hooks reads self._after_control_step at reset)."""
    orig, m, d = env._after_control_step, env.model, env.data
    n = mujoco.mj_stateSize(m, SPEC)

    def hook():
        orig()
        s = np.empty(n)
        mujoco.mj_getState(m, d, s, SPEC)
        take.states.append(s)

    env._after_control_step = hook
    return take


def run_pick(index: int, seed: int) -> dict[str, Take]:
    from evaluate_pick_policy_dev import load_policy

    from polypanda.config import from_dict
    from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv, ScriptedPickPolicy
    from polypanda.evaluation.cell_pick import run_actor
    data = load_dev(DEV["pick"])
    ep = data["episodes"][index]
    run, which, rec = check_lock("pick", seed)
    cfg = from_dict(CellPickConfig,
                    yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    if data["variation"] != json.loads(json.dumps(asdict(cfg.variation))):
        raise ValueError("the run's env distribution is not the set's (the cell's)")
    env = CellPickEnv(cfg)
    learned = record(env, Take(env, env.ctl.dt, rec))
    learned.out = run_actor(env, ep, load_policy(run, which), seed=ep["noise_seed"])
    cfg = replace(CellPickConfig(), fast_scripts=True)
    env = CellPickEnv(cfg)
    scripted = record(env, Take(env, env.ctl.dt, {"actor": "ScriptedPickPolicy, fast_scripts"}))
    scripted.out = run_actor(env, ep, ScriptedPickPolicy(cfg), seed=ep["noise_seed"])
    return {"pick_learned": learned, "pick_scripted": scripted}


def run_place(index: int, seed: int) -> dict[str, Take]:
    from evaluate_pick_policy_dev import load_policy
    from make_cell_place_sets import config as set_config

    from polypanda.config import from_dict
    from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
    from polypanda.evaluation.cell_place import FAIR, run_policy, run_script
    data = load_dev(DEV["place"])
    ep = data["episodes"][index]
    run, which, rec = check_lock("place", seed)
    cfg = from_dict(CellPlaceConfig,
                    yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
    env = CellPlaceEnv(cfg)
    learned = record(env, Take(env, env.dt, rec))
    env.reset(seed=ep["noise_seed"], options={"episode": ep})
    learned.out = run_policy(env, load_policy(run, which))
    env = CellPlaceEnv(replace(set_config(DEV["place"]).for_evaluation(), fast_scripts=True))
    scripted = record(env, Take(env, env.dt, {"actor": "run_script FAIR, fast_scripts"}))
    env.reset(seed=ep["noise_seed"], options={"episode": ep})
    scripted.out = run_script(env, FAIR)
    return {"place_learned": learned, "place_scripted": scripted}


def verify(takes: dict[str, Take], chosen: dict[str, dict]) -> list[str]:
    """Each take's outcome against its committed row; the takes that differ."""
    bad = []
    for key, tk in takes.items():
        skill, who = key.split("_")
        o, c = tk.out, chosen[skill]["committed"][who]
        same = (bool(o["success"]) == bool(c["success"]) and o["failure"] == c["failure"]
                and abs(float(o["time_s"]) - float(c["time_s"])) < 1e-6)
        print(f"  {key}: success {o['success']}, failure {o['failure']}, time {o['time_s']} s"
              + ("  (as the committed row)" if same else f"  DIFFERS from the committed row {c}"),
              flush=True)
        if not same:
            bad.append(key)
    return bad


# --- rendering ----------------------------------------------------------------------------------
def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size=size)


def make_renderer(model: mujoco.MjModel) -> mujoco.Renderer:
    """Render-only: no reflections, no shadows, the buffer the panel's size."""
    model.mat_reflectance[:] = 0.0
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, PW)
    model.vis.global_.offheight = max(model.vis.global_.offheight, PH)
    r = mujoco.Renderer(model, PH, PW)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    return r


def camera(lookat, az: float, el: float, dist: float) -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.azimuth, c.elevation, c.distance = az, el, dist
    return c


class PlainView:
    """--look plain: recorded states drawn in the simulated model itself, from its own MjData."""

    def __init__(self, skill: str, env) -> None:
        self.model, self.data = env.model, mujoco.MjData(env.model)
        self.renderer = make_renderer(self.model)
        self.info: dict = {}

    def frame(self, state: np.ndarray, cam: mujoco.MjvCamera) -> np.ndarray:
        mujoco.mj_setState(self.model, self.data, state, SPEC)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, cam)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


_QSIZE = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4,
          mujoco.mjtJoint.mjJNT_SLIDE: 1, mujoco.mjtJoint.mjJNT_HINGE: 1}
_EPISODE_GEOM = ("geom_pos", "geom_quat", "geom_size", "geom_rgba", "geom_group")


def _id(model: mujoco.MjModel, kind, name: str) -> int:
    return mujoco.mj_name2id(model, kind, name) if name else -1


def electronics_twin(skill: str, env) -> tuple[mujoco.MjModel, mujoco.MjModel]:
    """(twin, plain): the env's scene builder with the cell's dressing on and the electronics
    look (render only), and a fresh plain build, the reference for what the episode changed."""
    from polypanda.simulation.test_cell import HOUSING_RGBA, add_module_look
    part = env.model.body(env.part.body).name
    if skill == "pick":
        from polypanda.environments.insertion import scene_config
        from polypanda.simulation.line import build_line_spec
        cfg = scene_config()
        spec = build_line_spec(cfg)
        spec.add_exclude(bodyname1="left_finger", bodyname2="right_finger")
        plain = spec.compile()
        spec = build_line_spec(replace(cfg, cell=replace(cfg.cell, dressing=True),
                                       theme="electronics"))
        add_module_look(spec, part)
        twin = spec.compile()
        twin.geom_rgba[twin.geom(part).id] = HOUSING_RGBA     # (the test cell sets it at reset)
    else:
        from polypanda.environments.cell_place import scene_config
        from polypanda.simulation.test_cell import build_test_cell_spec
        cfg = scene_config(env.config)
        if cfg.theme != "electronics" or cfg.dressing:
            raise ValueError("the place's scene is not the undressed electronics test cell")
        plain = build_test_cell_spec(cfg).compile()
        twin = build_test_cell_spec(replace(cfg, dressing=True)).compile()
    src = env.model
    if (plain.ngeom, plain.nbody, plain.njnt) != (src.ngeom, src.nbody, src.njnt):
        raise ValueError(f"{skill}: the plain rebuild is not the env's scene")
    return twin, plain


class ElectronicsView:
    """--look electronics: recorded states drawn in the electronics twin, joint by joint and
    mocap body by mocap body, by name, with the episode's layout copied in (as
    scripts/record_v41_short.py's mirror_layout and state_map)."""

    def __init__(self, skill: str, env) -> None:
        src = self.src = env.model
        twin, plain = electronics_twin(skill, env)
        obj = mujoco.mjtObj
        for b in range(1, src.nbody):
            k = _id(twin, obj.mjOBJ_BODY, src.body(b).name)
            if k >= 0:
                twin.body_pos[k], twin.body_quat[k] = src.body_pos[b], src.body_quat[b]
        for j in range(src.njnt):
            k = _id(twin, obj.mjOBJ_JOINT, src.joint(j).name)
            if k >= 0:
                twin.jnt_axis[k], twin.jnt_range[k] = src.jnt_axis[j], src.jnt_range[j]
        copied = unmapped = 0
        for g in range(src.ngeom):
            if all(np.array_equal(getattr(src, f)[g], getattr(plain, f)[g])
                   for f in _EPISODE_GEOM):
                continue
            k = _id(twin, obj.mjOBJ_GEOM, src.geom(g).name)
            if k < 0:
                unmapped += 1
                continue
            for f in (*_EPISODE_GEOM, "geom_rbound", "geom_aabb"):
                getattr(twin, f)[k] = getattr(src, f)[g]
            copied += 1
        twin.mat_reflectance[:] = 0.0
        twin.light_castshadow[:] = 0
        twin.vis.global_.fovy = FOVY
        twin.vis.global_.offwidth = max(twin.vis.global_.offwidth, PW)
        twin.vis.global_.offheight = max(twin.vis.global_.offheight, PH)
        twin.vis.map.znear = min(twin.vis.map.znear, 0.05 / twin.stat.extent)
        si, di = [], []
        for j in range(src.njnt):
            k = _id(twin, obj.mjOBJ_JOINT, src.joint(j).name)
            if k < 0:
                raise ValueError(f"joint {src.joint(j).name!r} is not in the twin")
            n = _QSIZE[mujoco.mjtJoint(src.jnt_type[j])]
            si += range(src.jnt_qposadr[j], src.jnt_qposadr[j] + n)
            di += range(twin.jnt_qposadr[k], twin.jnt_qposadr[k] + n)
        if twin.njnt != src.njnt:
            raise ValueError(f"the twin has {twin.njnt} joints, the simulation {src.njnt}")
        ms, md = [], []
        for b in range(src.nbody):
            if src.body_mocapid[b] >= 0:
                k = _id(twin, obj.mjOBJ_BODY, src.body(b).name)
                if k >= 0 and twin.body_mocapid[k] >= 0:
                    ms.append(src.body_mocapid[b])
                    md.append(twin.body_mocapid[k])
        self.map = (np.array(si), np.array(di), np.array(ms, int), np.array(md, int))
        self.model, self.data, self.sd = twin, mujoco.MjData(twin), mujoco.MjData(src)
        self.renderer = mujoco.Renderer(twin, PH, PW)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        self.info = {"twin_ngeom": int(twin.ngeom), "sim_ngeom": int(src.ngeom),
                     "episode_geoms_copied": copied, "unmapped": unmapped, "fovy": FOVY}

    def frame(self, state: np.ndarray, cam: mujoco.MjvCamera) -> np.ndarray:
        si, di, ms, md = self.map
        mujoco.mj_setState(self.src, self.sd, state, SPEC)
        self.data.qpos[di] = self.sd.qpos[si]
        if len(ms):
            self.data.mocap_pos[md] = self.sd.mocap_pos[ms]
            self.data.mocap_quat[md] = self.sd.mocap_quat[ms]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, cam)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


VIEWS = {"plain": PlainView, "electronics": ElectronicsView}


def frames_of(look: str, skill: str, take: Take, cam: mujoco.MjvCamera
              ) -> tuple[list[np.ndarray], dict]:
    view = VIEWS[look](skill, take.env)
    try:
        return [view.frame(s, cam) for s in take.states], view.info
    finally:
        view.close()


def part_track(take: Take) -> np.ndarray:
    m = take.env.model
    d = mujoco.MjData(m)
    b, xs = take.env.part.body, []
    for s in take.states:
        mujoco.mj_setState(m, d, s, SPEC)
        mujoco.mj_kinematics(m, d)
        xs.append(d.xpos[b].copy())
    return np.array(xs)


def tag(draw: ImageDraw.ImageDraw, xy, text: str, colour, size: int = 30) -> None:
    f = font(size, True)
    b = draw.textbbox(xy, text, font=f)
    draw.rectangle((b[0] - 10, b[1] - 7, b[2] + 10, b[3] + 7), fill=colour + (235,))
    draw.text(xy, text, font=f, fill=(255, 255, 255))


def compose(title: str, sub: str, panes, i: int, labels, outs, dt: float) -> np.ndarray:
    """One canvas frame: the learned (left) and scripted (right) panels, the shorter held at its
    end, each with its clock and, once ended, the env's outcome."""
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.text((40, 22), title, font=font(46, True), fill=(240, 240, 240))
    dr.text((40, 88), sub, font=font(28), fill=(185, 190, 200))
    for k, (fr, lab, col, o) in enumerate(zip(panes, labels, (BLUE, ORANGE), outs, strict=True)):
        x0 = 6 + k * (PW + 4)
        j = min(i, len(fr) - 1)
        img.paste(Image.fromarray(fr[j]), (x0, TOP))
        tag(dr, (x0 + 20, TOP + 18), lab, col)
        f = font(30, True)
        s = f"t = {(j + 1) * dt:5.2f} s"
        b = dr.textbbox((0, 0), s, font=f)
        dr.rectangle((x0 + PW - (b[2] - b[0]) - 40, TOP + 12, x0 + PW - 12, TOP + 62),
                     fill=(0, 0, 0, 150))
        dr.text((x0 + PW - (b[2] - b[0]) - 26, TOP + 18), s, font=f, fill=(255, 255, 255))
        yb = TOP + PH + 22
        if i >= len(fr) - 1:
            ok = o["success"]
            txt = (f"SUCCESS in {o['time_s']:.2f} s" if ok
                   else f"FAILED ({o['failure']}) at {o['time_s']:.2f} s")
            tag(dr, (x0 + 20, yb + 8), txt, GREEN if ok else RED, 36)
            dr.text((x0 + 20, yb + 78), "outcome from the env's own info", font=font(24),
                    fill=(170, 175, 185))
        else:
            dr.text((x0 + 20, yb + 14), "running ...", font=font(32), fill=(170, 175, 185))
    return np.asarray(img)


def check_out(out: Path) -> Path:
    """`out`, refused inside results/ or runs/ (the committed results, the locked runs)."""
    for p in {Path(os.path.abspath(out)), out.resolve()}:
        for d in ("results", "runs"):
            for base in {(ROOT / d).absolute(), (ROOT / d).resolve()}:
                if p == base or p.is_relative_to(base):
                    raise ValueError(f"--out {out} is inside {d}/: write the clip elsewhere "
                                     "(e.g. media/, untracked)")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[1:]))
    p.add_argument("--seed", type=int, default=0, help="the locked training seed (default 0)")
    p.add_argument("--out", type=Path, required=True,
                   help="output stem (<out>.mp4, ...); not inside results/ or runs/")
    p.add_argument("--pick-set", default=DEV["pick"])
    p.add_argument("--place-set", default=DEV["place"])
    p.add_argument("--look", choices=LOOKS, default="electronics",
                   help="v4.1's electronics look in a render-only twin (default), or the "
                        "evaluator's plain scene")
    p.add_argument("--pick-camera", type=float, nargs=3, default=None,
                   metavar=("AZIMUTH", "ELEVATION", "DISTANCE"),
                   help="looking at the middle of the part's paths (default: the look's, "
                        f"{CAMERAS['electronics']['pick']} or plain {CAMERAS['plain']['pick']})")
    p.add_argument("--place-camera", type=float, nargs=3, default=None,
                   metavar=("AZIMUTH", "ELEVATION", "DISTANCE"),
                   help=f"looking {PLACE_LOOK_DZ} m over where the scripted place leaves the part "
                        f"(default: the look's, {CAMERAS['electronics']['place']} or plain "
                        f"{CAMERAS['plain']['place']})")
    p.add_argument("--hold-s", type=float, default=1.75, help="the end hold of each segment")
    p.add_argument("--gif", action="store_true", help="also write <out>.gif")
    p.add_argument("--gif-width", type=int, default=720)
    p.add_argument("--gif-fps", type=int, default=10)
    p.add_argument("--dry-run", action="store_true",
                   help="print the episodes the rule picks, and stop")
    args = p.parse_args()
    try:
        check_out(args.out)
        chosen = {"pick": choose("pick", args.seed, args.pick_set)[1],
                  "place": choose("place", args.seed, args.place_set)[1]}
    except ValueError as e:
        p.error(str(e))
    if args.dry_run:
        return
    import torch
    torch.set_num_threads(1)
    wall = time.perf_counter()

    # --- the simulations, checked against the committed rows ---
    takes = {**run_pick(chosen["pick"]["index"], args.seed),
             **run_place(chosen["place"]["index"], args.seed)}
    print(f"simulated in {time.perf_counter() - wall:.0f} s; the outcomes:", flush=True)
    bad = verify(takes, chosen)
    if bad:
        raise SystemExit(f"{', '.join(bad)}: not the committed outcome; nothing drawn")

    # --- the views (render only from here on) ---
    tracks = {k: part_track(tk) for k, tk in takes.items()}
    looks = {"pick": (np.concatenate([tracks["pick_learned"], tracks["pick_scripted"]]).min(0)
                      + np.concatenate([tracks["pick_learned"],
                                        tracks["pick_scripted"]]).max(0)) / 2,
             "place": tracks["place_scripted"][-1] + np.array([0.0, 0.0, PLACE_LOOK_DZ])}
    views = {sk: tuple(getattr(args, f"{sk}_camera") or CAMERAS[args.look][sk]) for sk in SKILLS}
    cams = {sk: camera(looks[sk], *views[sk]) for sk in SKILLS}
    t0 = time.perf_counter()
    frames, twins = {}, {}
    for k, tk in takes.items():
        frames[k], twins[k] = frames_of(args.look, k.split("_")[0], tk, cams[k.split("_")[0]])
    t_render = time.perf_counter() - t0
    print(f"rendered {sum(len(f) for f in frames.values())} panel frames ({args.look} look) in "
          f"{t_render:.0f} s", flush=True)
    dt = takes["pick_learned"].dt
    if any(abs(tk.dt - dt) > 1e-9 for tk in takes.values()):
        raise ValueError("the takes' control steps differ")
    fps = round(1 / dt)
    pk, pl = chosen["pick"], chosen["place"]
    ep_place = load_dev(DEV["place"])["episodes"][pl["index"]]["target"]
    ep_pick = load_dev(DEV["pick"])["episodes"][pk["index"]]
    seg = {"pick": ("Pick: locked learned policy vs scripted baseline",
                    f"same DEV episode ({pk['set']} #{pk['index']}, module for tester "
                    f"{ep_pick['tester']}), real time (1x)"),
           "place": ("Place: locked learned policy vs scripted baseline",
                     f"same DEV episode ({pl['set']} #{pl['index']}, "
                     f"{ep_place['where'].replace('_', ' ')} pocket {ep_place['pocket']}), "
                     "real time (1x)")}
    labels = (f"learned (PPO), locked seed {args.seed}", "scripted baseline")

    # --- the video ---
    import imageio.v2 as imageio
    out = args.out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    hold = round(args.hold_s / dt)
    stills, n_out = [], 0
    for sk in SKILLS:
        panes = (frames[f"{sk}_learned"], frames[f"{sk}_scripted"])
        outs = (takes[f"{sk}_learned"].out, takes[f"{sk}_scripted"].out)
        n = max(len(f) for f in panes) + hold
        want = {len(panes[0]) // 2: "mid", n - 1: "end"}
        for i in range(n):
            frame = compose(*seg[sk], panes, i, labels, outs, dt)
            writer.append_data(frame)
            n_out += 1
            if i in want:
                still = args.out.parent / f"{args.out.name}_{sk}_{want[i]}.png"
                Image.fromarray(frame).save(still)
                stills.append(still)
    writer.close()
    files = [out, *stills]
    if args.gif:
        gif = args.out.with_suffix(".gif")
        # From the mp4, with one 128-colour palette and ordered dither: about 2 MB at 720 px
        # (a per-frame palette, as imageio writes it, comes out about 12 MB).
        import subprocess

        import imageio_ffmpeg
        vf = (f"fps={args.gif_fps},scale={args.gif_width}:-1:flags=lanczos,split[x][y];"
              "[x]palettegen=max_colors=128[pl];[y][pl]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(out),
                        "-vf", vf, str(gif)], check=True)
        files.append(gif)
    report = {"what": __doc__.split("\n")[0], "seed": args.seed, "look": args.look,
              "twins": twins, "episodes": chosen,
              "takes": {k: {"actor": tk.actor, "frames": len(tk.states),
                            "outcome": {key: tk.out.get(key) for key in
                                        ("success", "failure", "time_s", "steps", "peak_force")},
                            "matches_committed": True} for k, tk in takes.items()},
              "cameras": {sk: {"lookat": looks[sk].round(4).tolist(),
                               "az_el_dist": list(views[sk])}
                          for sk in SKILLS},
              "fps": fps, "frames": n_out, "clip_s": round(n_out * dt, 2),
              "render_s": round(t_render, 1), "wall_s": round(time.perf_counter() - wall, 1),
              "files": {str(f): f.stat().st_size for f in files}}
    rp = args.out.parent / f"{args.out.name}_report.json"
    rp.write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n_out} frames, "
          f"{n_out * dt:.1f} s), {len(stills)} stills, {rp.name} in "
          f"{time.perf_counter() - wall:.0f} s", flush=True)


if __name__ == "__main__":
    main()
