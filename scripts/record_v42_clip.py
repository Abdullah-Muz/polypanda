"""Record the v4.2 clip (about 30 s): the locked learned pick and place, each beside its
speed-matched scripted baseline on the same development episode, side by side in real time.

Usage: MUJOCO_GL=egl PYTHONPATH=scripts uv run --group media python scripts/record_v42_clip.py \\
           --out media/v42_clip [--seed 0] [--look electronics|plain] [--gif] [--dry-run]
Run it from the checkout holding the locked runs (runs/). It writes <out>.mp4,
<out>_report.json, <out>_numbers.json and the stills <out>_{pick,place}_{mid,end,tally}.png and
<out>_end_card.png (and <out>.gif with --gif); --out may not lie inside results/ or runs/.
--dry-run prints the episodes the rule picks and the overlays' text, and stops (no simulation,
nothing written).

Segments (20 fps: one frame per 50 ms control step, real time):
  1. the pick, on cell_pick_dev_v1: the locked learned pick (runs/cell_pick_r3_seed<S>, final,
     deterministic, in its run's env, as scripts/evaluate_pick_policy_dev.py runs it) beside the
     env's speed-matched scripted pick (ScriptedPickPolicy, fast_scripts, as
     scripts/evaluate_v42_dev_scripts.py pick runs it), both from the episode's noise seed;
  2. the place, on place_dev_v1: the locked learned place (runs/cell_place_r2_seed<S>, final,
     as scripts/evaluate_place_policy_dev.py runs it) beside the fair scripted place
     (evaluation/cell_place.run_script FAIR, fast_scripts, as evaluate_v42_dev_scripts.py place).
The shorter take holds its last frame; both then hold --hold-s with the env's outcome.
Each pane has a simulated-time clock from the episode's start, frozen at that take's own finish
(frames x dt, refused unless it is the env's time_s); once both have finished, a line gives the
two times and their difference.
After each segment, a tally sweeps through the same committed development rows the episode rule
reads (every episode of the set, the locked seed's and the script's) and counts up the successes
and each actor's simulated time summed over the episodes both succeed on (a place counts only
within the env's 15 s budget), with the file's own paired median time difference and force
ratio. Then an end card: the pre-registered held-out (one-shot) results of the locked place and
pick for every seed, from results/v4/v42_place_oneshot/report_place_final_v1.json and
results/v4/v42_pick_oneshot/report_cell_pick_final_v1.json (success, paired median time with its
95 % interval, force ratio, verdict, seed 0's pick miss included), refused if a source or a
number is missing. Every number drawn, with its file and key, goes to <out>_numbers.json.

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
from decimal import ROUND_HALF_UP, Decimal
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


def _paired(skill: str, seed: int, set_name: str, results: Path = RESULTS
            ) -> tuple[Path, Path, dict, dict]:
    """The committed dev results of the locked seed and of the script, checked to be on the same
    episodes, row by row, and the learned file to be the lock's run."""
    dev_set(skill, set_name)
    run, which, _ = lock_of(skill, seed)
    lp, sp = result_files(skill, seed, results)
    for p in (lp, sp):
        if not p.is_file():
            raise ValueError(f"source missing: {_rel(p)}")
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
    return lp, sp, learned, script


def choose(skill: str, seed: int, set_name: str, results: Path = RESULTS) -> tuple[int, dict]:
    """The rule (module docstring) on the committed dev results: the episode's index, and what
    the choice rests on (with the two committed rows' outcomes)."""
    lp, sp, learned, script = _paired(skill, seed, set_name, results)
    lrows, srows = learned["rows"], script["rows"]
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


# --- the overlays' numbers: each read from a committed file, its source kept beside the render --
REPO_URL = "github.com/Abdullah-Muz/polypanda"
TARGETS = ROOT / "docs" / "v4_2_targets.md"
ONESHOT = {"place": ("v42_place_oneshot/report_place_final_v1.json", "place_final_v1", 624),
           "pick": ("v42_pick_oneshot/report_cell_pick_final_v1.json", "cell_pick_final_v1", 300)}
TARGET_HEADINGS = ("#### The place lock", "#### The place one-shot, as it came",
                   "#### The pick lock", "#### The pick one-shot, as it came")
PLACE_BUDGET_S = 15.0   # docs/v4_2_targets.md: the env's 15 s budget judges script and policy alike
MINUS = "\u2212"
TALLY_SWEEP_S, TALLY_HOLD_S, END_HOLD_S = 2.0, 4.0, 6.0


def signed(x: float, nd: int = 2) -> str:
    """`x` with a true minus sign (or a plus), rounded half away from zero as the docs' tables
    are (-2.125 -> -2.13)."""
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = f"{abs(q):.{nd}f}"
    return MINUS + s if q < 0 else ("+" + s if q > 0 else s)


def num(x: float, nd: int = 2) -> str:
    """`x` (not negative) rounded as signed() rounds."""
    return signed(x, nd).lstrip("+")


def _get(d: dict, key: str, src: Path):
    """d[a][b]... for key "a.b...", refused with the source's name if any part is missing."""
    for k in key.split("."):
        if not isinstance(d, dict) or k not in d:
            raise ValueError(f"source {_rel(src)} lacks {key}")
        d = d[k]
    return d


def clock_s(i: int, n: int, dt: float) -> float:
    """A pane's simulated time at canvas frame i: its frame j is the state after control step
    j + 1, at (j + 1) dt from the episode's start; frozen at the take's last frame."""
    return round((min(i, n - 1) + 1) * dt, 6)


def finish_times(ns, outs, dt: float) -> tuple[float, ...]:
    """Each pane's clock at its end, refused unless it is the env's own time for the take."""
    ts = []
    for n, o in zip(ns, outs, strict=True):
        t = clock_s(n - 1, n, dt)
        if abs(t - float(o["time_s"])) > 1e-6:
            raise ValueError(f"the clock ends at {t:.2f} s, the env's time is {o['time_s']} s")
        ts.append(round(t, 2))
    return tuple(ts)


def callout(ns, outs, dt: float) -> str:
    """The both-finished line, from the takes' own clocks (checked against the env's times)."""
    tl, ts = finish_times(ns, outs, dt)
    if not (outs[0]["success"] and outs[1]["success"]):
        return (f"learned: {'success' if outs[0]['success'] else 'FAILED'} {tl:.2f} s  /  "
                f"script: {'success' if outs[1]['success'] else 'FAILED'} {ts:.2f} s")
    return f"learned: {tl:.2f} s  /  script: {ts:.2f} s  /  {signed(tl - ts)} s"


def tally(skill: str, seed: int, results: Path = RESULTS) -> dict:
    """The whole development set behind the shown episode, per episode, from the same committed
    files the episode rule reads (each actor's success and time), and the file's own paired
    summary for the median time difference and the force. A place counts as a success only
    within the env's 15 s budget, whoever does it (docs/v4_2_targets.md)."""
    lp, sp, learned, script = _paired(skill, seed, DEV[skill], results)
    L = [_outcome(skill, r) for r in learned["rows"]]
    S = [_outcome(skill, r) for r in script["rows"]]

    def ok(o: dict) -> bool:
        return bool(o["success"]) and (skill == "pick" or float(o["time_s"]) <= PLACE_BUDGET_S)

    over = [[who, i, float(o["time_s"])] for who, X in (("learned", L), ("script", S))
            for i, o in enumerate(X) if o["success"] and not ok(o)]
    if skill == "pick":
        med_key = "summary.paired_with_script.K3_time.median_policy_minus_script_s"
        fk, names, what = "summary.paired_with_script.K4_force", ("median_policy",
                                                                  "median_script"), "median peak"
    else:
        med_key = "summary.paired_with_script.P2_time.all.median_policy_minus_script_s"
        fk, names, what = "summary.paired_with_script.P3_tray_force_p90", ("policy",
                                                                           "script"), "p90 tray"
    f = _get(learned, fk, lp)
    return {"skill": skill, "seed": seed, "set": DEV[skill], "n": len(L),
            "ok_l": [ok(o) for o in L], "ok_s": [ok(o) for o in S],
            "t_l": [float(o["time_s"]) for o in L], "t_s": [float(o["time_s"]) for o in S],
            "over_budget": over, "median_diff_s": float(_get(learned, med_key, lp)),
            "median_key": med_key,
            "force": {"what": what, "learned": float(_get(f, names[0], lp)),
                      "scripted": float(_get(f, names[1], lp)),
                      "ratio": float(_get(f, "policy_over_script", lp)), "key": fk},
            "files": [_rel(lp), _rel(sp)]}


def tally_at(t: dict, k: int) -> dict:
    """The tally after the first k episodes: successes, and the simulated time of each actor
    summed over the episodes both succeed on."""
    both = [i for i in range(k) if t["ok_l"][i] and t["ok_s"][i]]
    tl = sum(t["t_l"][i] for i in both)
    ts = sum(t["t_s"][i] for i in both)
    return {"swept": k, "learned_ok": sum(t["ok_l"][:k]), "script_ok": sum(t["ok_s"][:k]),
            "both": len(both), "learned_s": round(tl, 2), "script_s": round(ts, 2),
            "saved_s": round(ts - tl, 2), "faster": sum(t["t_l"][i] < t["t_s"][i] for i in both)}


def tally_text(t: dict, k: int) -> dict:
    """The tally's on-screen text after k episodes (the notes once the sweep is through)."""
    a, n = tally_at(t, k), t["n"]
    pct = 100 * a["saved_s"] / a["script_s"] if a["script_s"] else 0.0
    rows = [("episodes swept", f"{k} / {n}"),
            ("successes", f"learned {a['learned_ok']}   script {a['script_ok']}   (of {k})"),
            ("learned faster", f"on {a['faster']} of the {a['both']} both succeed on"),
            ("simulated time, summed", f"learned {a['learned_s']:.1f} s   script "
                                       f"{a['script_s']:.1f} s"),
            ("time saved", f"{a['saved_s']:.1f} s  ({pct:.0f} % less)")]
    f = t["force"]
    notes = [f"median per episode, learned {MINUS} script: {signed(t['median_diff_s'])} s",
             f"{f['what']} force: learned {f['learned']:.1f} N, script {f['scripted']:.1f} N, "
             f"{num(f['ratio'])}× the script's: the learned {t['skill']} is harsher"]
    if t["over_budget"]:
        notes.append("not counted, over the 15 s budget: " + ", ".join(
            f"{who} #{i} ({s:.2f} s)" for who, i, s in t["over_budget"]))
    title = f"{t['skill'].capitalize()}: the whole development set behind that episode"
    sub = (f"{t['set']}, {n} episodes, locked seed {t['seed']} vs the script "
           "(development set, not the held-out one-shot)")
    src = f"source: {t['files'][0]} and {t['files'][1]} (per-episode rows)"
    return {"title": title, "sub": sub, "rows": rows, "notes": notes if k == n else [],
            "source": src}


def end_card(results: Path = RESULTS, targets: Path = TARGETS) -> dict:
    """The pre-registered held-out (one-shot) results of the locked place and pick, every seed,
    from the committed one-shot reports; refused if a source or a number is missing."""
    if not targets.is_file():
        raise ValueError(f"source missing: {_rel(targets)}")
    doc = targets.read_text()
    for h in TARGET_HEADINGS:
        if h not in doc:
            raise ValueError(f"source {_rel(targets)} has no {h!r}")
    card = {"targets": _rel(targets), "skills": {}, "numbers": []}
    ratios = []
    for skill in ("place", "pick"):
        rel, set_name, n = ONESHOT[skill]
        p = results / rel
        if not p.is_file():
            raise ValueError(f"source missing: {_rel(p)}")
        d = json.loads(p.read_text())
        if _get(d, "set", p) != set_name or _get(d, "bars_apply", p) is not True:
            raise ValueError(f"{_rel(p)} is not the binding one-shot on {set_name}")
        cells: dict[str, list] = {}

        def put(row: str, key: str, text: str, value, *, src=p, cells=cells,
                skill=skill) -> None:
            cells.setdefault(row, []).append(text)
            card["numbers"].append({"where": f"end card, {skill}, {row}", "text": text,
                                    "value": value, "file": _rel(src), "key": key})

        for s in range(3):
            k = f"seeds.seed{s}"
            if skill == "place":
                put("success", f"{k}.success", _get(d, f"{k}.success", p),
                    _get(d, f"{k}.success", p))
                med = _get(d, f"{k}.paired_time.all.median_s", p)
                ci = _get(d, f"{k}.paired_time.all.ci95_s", p)
                put("time", f"{k}.paired_time.all", f"{signed(med)} s|({signed(ci[0])}, "
                    f"{signed(ci[1])})", [med, ci])
                r = _get(d, f"{k}.tray_force_p90.ratio", p)
                put("force", f"{k}.tray_force_p90.ratio", f"{num(r)}×", r)
            else:
                a = _get(d, f"{k}.actor", p)
                _, _, want = lock_of("pick", s)
                if not a.get("locked") or [a.get("model_sha256"),
                                           a.get("vecnormalize_sha256")] != want:
                    raise ValueError(f"{_rel(p)}: seed {s}'s actor is not the lock's")
                put("held", f"{k}.K1.success", _get(d, f"{k}.K1.success", p),
                    _get(d, f"{k}.K1.success", p))
                put("inserted", f"{k}.K2.from_policy", _get(d, f"{k}.K2.from_policy", p),
                    _get(d, f"{k}.K2.from_policy", p))
                med = _get(d, f"{k}.K3.median_policy_minus_script_s", p)
                ci = _get(d, f"{k}.K3.ci95_s", p)
                put("time", f"{k}.K3", f"{signed(med)} s|({signed(ci[0])}, {signed(ci[1])})",
                    [med, ci])
                r = _get(d, f"{k}.K4.ratio", p)
                put("force", f"{k}.K4.ratio", f"{num(r)}×", r)
            ratios.append(r)
            v = _get(d, f"{k}.verdict", p)
            if v == "miss":
                crit = ("P1", "P2") if skill == "place" else ("K1", "K2")
                failed = [c for c in crit if not _get(d, f"{k}.{c}", p) or (
                    isinstance(_get(d, f"{k}.{c}", p), dict) and not _get(d, f"{k}.{c}.met", p))]
                v = "MISS" + (f" ({', '.join(failed)})" if failed else "")
            put("verdict", f"{k}.verdict", v, _get(d, f"{k}.verdict", p))
        if skill == "place":
            sc = _get(d, "script.success", p).split(" ")[0]
            put("script success", "script.success", sc, sc)
        else:
            sc = {_get(d, f"seeds.seed{s}.K1.script_success", p) for s in range(3)}
            si = {_get(d, f"seeds.seed{s}.K2.from_script", p) for s in range(3)}
            if len(sc) != 1 or len(si) != 1:
                raise ValueError(f"{_rel(p)}: the script's numbers differ between seeds")
            put("script held", "seeds.seed0.K1.script_success", sc.pop(), None)
            put("script inserted", "seeds.seed0.K2.from_script", si.pop(), None)
        card["skills"][skill] = {"file": _rel(p), "set": set_name, "n": n, "cells": cells}
    card["force_range"] = [min(ratios), max(ratios)]
    return card


def end_card_text(card: dict) -> dict:
    """The end card's text: a title, two tables (rows of label + three seeds), the notes."""
    pl, pk = card["skills"]["place"], card["skills"]["pick"]
    c1, c2 = pl["cells"], pk["cells"]
    lo, hi = card["force_range"]
    tables = [
        (f"Place: {pl['set']}, {pl['n']} held-out episodes", [
            (f"placed (script {c1['script success'][0]})", c1["success"]),
            ("time vs script, median (95 % CI)", c1["time"]),
            ("p90 tray force vs script", c1["force"]),
            ("verdict", c1["verdict"])]),
        (f"Pick: {pk['set']}, {pk['n']} held-out episodes", [
            (f"held right way (script {c2['script held'][0]})", c2["held"]),
            (f"then inserted (script {c2['script inserted'][0]})", c2["inserted"]),
            ("time vs script, median (95 % CI)", c2["time"]),
            ("median peak force vs script", c2["force"]),
            ("verdict", c2["verdict"])])]
    return {"title": "Held-out results: pre-registered bars, one-shot on the locked policies",
            "sub": "every training seed, each paired with the speed-matched script on the same "
                   "episodes",
            "tables": tables,
            "force": f"Neither learned skill is gentler: {num(lo)}–{num(hi)}× the "
                     "script's force",
            "source": f"sources: {pl['file']}, {pk['file']}; bars and locks: {card['targets']}",
            "url": REPO_URL}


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


def centred(dr: ImageDraw.ImageDraw, y: int, text: str, f, fill, box=None) -> None:
    b = dr.textbbox((0, 0), text, font=f)
    x = (W - (b[2] - b[0])) // 2
    if box is not None:
        dr.rectangle((x - 22, y + b[1] - 12, x + b[2] - b[0] + 22, y + b[3] + 12), fill=box)
    dr.text((x, y), text, font=f, fill=fill)


def compose(title: str, sub: str, panes, i: int, labels, outs, dt: float) -> np.ndarray:
    """One canvas frame: the learned (left) and scripted (right) panels, the shorter held at its
    end, each with its simulated-time clock (frozen at its own finish) and, once ended, the
    env's outcome; once both have ended, the two times and their difference."""
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.text((40, 22), title, font=font(46, True), fill=(240, 240, 240))
    dr.text((40, 88), sub, font=font(30), fill=(185, 190, 200))
    ns = [len(fr) for fr in panes]
    for k, (fr, lab, col, o) in enumerate(zip(panes, labels, (BLUE, ORANGE), outs, strict=True)):
        x0 = 6 + k * (PW + 4)
        j = min(i, len(fr) - 1)
        img.paste(Image.fromarray(fr[j]), (x0, TOP))
        tag(dr, (x0 + 20, TOP + 18), lab, col, 32)
        f = font(48, True)
        s = f"{clock_s(i, len(fr), dt):5.2f} s"
        b = dr.textbbox((0, 0), s, font=f)
        done = i >= len(fr) - 1
        dr.rectangle((x0 + PW - (b[2] - b[0]) - 44, TOP + 10, x0 + PW - 12, TOP + 78),
                     fill=(GREEN if o["success"] else RED) + (215,) if done else (0, 0, 0, 160))
        dr.text((x0 + PW - (b[2] - b[0]) - 28, TOP + 14), s, font=f, fill=(255, 255, 255))
        sf = font(26)
        sw = dr.textbbox((0, 0), "simulated time", font=sf)[2]
        dr.text((x0 + PW - sw - 20, TOP + 84), "simulated time", font=sf, fill=(255, 255, 255),
                stroke_width=2, stroke_fill=(0, 0, 0))
        yb = TOP + PH + 18
        if done:
            ok = o["success"]
            txt = (f"SUCCESS in {o['time_s']:.2f} s" if ok
                   else f"FAILED ({o['failure']}) at {o['time_s']:.2f} s")
            tag(dr, (x0 + 20, yb + 8), txt, GREEN if ok else RED, 36)
        else:
            dr.text((x0 + 20, yb + 10), "running ...", font=font(34), fill=(170, 175, 185))
    if i >= max(ns) - 1:
        centred(dr, H - 112, callout(ns, outs, dt), font(46, True), (255, 255, 255),
                box=(60, 64, 72, 255))
    centred(dr, H - 42, "simulated time; outcomes and times from the env's own info",
            font(26), (160, 165, 175))
    return np.asarray(img)


def draw_tally(text: dict, frac: float, a: dict) -> np.ndarray:
    """A tally frame: the sweep's rows, a bar per actor's summed time (scaled to the script's
    final sum), the notes and the source."""
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.text((60, 34), text["title"], font=font(50, True), fill=(240, 240, 240))
    dr.text((60, 106), text["sub"], font=font(30), fill=(185, 190, 200))
    y = 190
    for label, value in text["rows"]:
        dr.text((60, y), label, font=font(40), fill=(175, 180, 190))
        dr.text((640, y), value, font=font(44, True), fill=(250, 250, 250))
        y += 74
    full = max(a["script_final"], 1e-9)
    for who, v, col in (("learned", a["learned_s"], BLUE), ("script", a["script_s"], ORANGE)):
        dr.text((60, y + 8), who, font=font(34, True), fill=col)
        dr.rectangle((260, y, 260 + int(1560 * v / full), y + 52), fill=col)
        y += 70
    y += 16
    for note in text["notes"]:
        dr.text((60, y), note, font=font(34), fill=(235, 225, 200))
        y += 52
    dr.rectangle((0, H - 6, int(W * frac), H), fill=(120, 125, 135))
    dr.text((60, H - 62), text["source"], font=font(26), fill=(150, 155, 165))
    return np.asarray(img)


def draw_end_card(text: dict, seed: int) -> np.ndarray:
    """The end card: the two held-out tables (the clip's seed's column marked), the force line,
    the sources and the repository."""
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img, "RGBA")
    centred(dr, 26, text["title"], font(48, True), (240, 240, 240))
    centred(dr, 92, text["sub"], font(30), (185, 190, 200))
    xs = (60, 720, 1120, 1520)          # the label column, then seeds 0, 1, 2
    y = 150
    for head, rows in text["tables"]:
        dr.text((xs[0], y), head, font=font(36, True), fill=(240, 240, 240))
        y += 50
        dr.rectangle((xs[seed + 1] - 14, y - 4, xs[seed + 1] + 380, y + 38 + 50 * len(rows)),
                     fill=(255, 255, 255, 18))
        for s in range(3):
            dr.text((xs[s + 1], y), f"seed {s}" + (" (the clip's)" if s == seed else ""),
                    font=font(28, s == seed), fill=(200, 205, 215))
        y += 40
        for label, cells in rows:
            dr.text((xs[0], y + 4), label, font=font(30), fill=(175, 180, 190))
            for s, cell in enumerate(cells):
                main, _, ci = cell.partition("|")
                bad = main.startswith("MISS")
                f = font(34, True)
                dr.text((xs[s + 1], y), main, font=f, fill=(255, 120, 110) if bad else
                        (250, 250, 250))
                if ci:
                    w = dr.textbbox((0, 0), main, font=f)[2]
                    dr.text((xs[s + 1] + w + 10, y + 8), ci, font=font(24), fill=(185, 190, 200))
            y += 50
        y += 26
    centred(dr, y, text["force"], font(36, True), (255, 200, 120))
    centred(dr, y + 56, "pre-registered bars; held-out sets run once (one-shot) after the lock",
            font(28), (200, 205, 215))
    centred(dr, H - 128, text["url"], font(44, True), (255, 255, 255))
    for k, line in enumerate(text["source"].split("; ")):
        centred(dr, H - 70 + 32 * k, line, font(24), (150, 155, 165))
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
        tallies = {sk: tally(sk, args.seed) for sk in SKILLS}
        card = end_card()
    except ValueError as e:
        p.error(str(e))
    card_text = end_card_text(card)
    if args.dry_run:
        for sk in SKILLS:
            tt = tally_text(tallies[sk], tallies[sk]["n"])
            print("\n".join([tt["title"], tt["sub"], *(f"  {a}: {b}" for a, b in tt["rows"]),
                             *(f"  {x}" for x in tt["notes"]), f"  {tt['source']}"]))
        print(card_text["title"])
        for head, rows in card_text["tables"]:
            print(f"  {head}")
            for label, cells in rows:
                print(f"    {label}: " + " | ".join(c.replace("|", " ") for c in cells))
        print("\n".join(f"  {card_text[k]}" for k in ("force", "source", "url")))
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
    clocks = {}
    for sk in SKILLS:
        pair = (takes[f"{sk}_learned"], takes[f"{sk}_scripted"])
        try:
            ends = finish_times([len(tk.states) for tk in pair], [tk.out for tk in pair],
                                pair[0].dt)
        except ValueError as e:
            raise SystemExit(f"{sk}: {e}; nothing drawn") from e
        clocks[sk] = {"learned_s": ends[0], "scripted_s": ends[1],
                      "text": callout([len(tk.states) for tk in pair], [tk.out for tk in pair],
                                      pair[0].dt),
                      "source": "the takes' frames x dt, equal to the env's time_s, equal to "
                                "the committed rows in " + ", ".join(chosen[sk]["files"])}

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

    def emit(frame: np.ndarray, still: str | None = None) -> None:
        nonlocal n_out
        writer.append_data(frame)
        n_out += 1
        if still:
            path = args.out.parent / f"{args.out.name}_{still}.png"
            Image.fromarray(frame).save(path)
            stills.append(path)

    tally_shown = {}
    for sk in SKILLS:
        panes = (frames[f"{sk}_learned"], frames[f"{sk}_scripted"])
        outs = (takes[f"{sk}_learned"].out, takes[f"{sk}_scripted"].out)
        n = max(len(f) for f in panes) + hold
        want = {len(panes[0]) // 2: f"{sk}_mid", n - 1: f"{sk}_end"}
        for i in range(n):
            emit(compose(*seg[sk], panes, i, labels, outs, dt), want.get(i))
        # the tally: a sweep through the committed dev rows, then a hold
        t = tallies[sk]
        final = tally_at(t, t["n"])
        sweep, tail = round(TALLY_SWEEP_S / dt), round(TALLY_HOLD_S / dt)
        for f in range(sweep + tail):
            k = min(t["n"], -(-t["n"] * (f + 1) // sweep))
            a = {**tally_at(t, k), "script_final": final["script_s"]}
            emit(draw_tally(tally_text(t, k), k / t["n"], a),
                 f"{sk}_tally" if f == sweep + tail - 1 else None)
        tt = tally_text(t, t["n"])
        tally_shown[sk] = {"text": tt, "values": final, "median_key": t["median_key"],
                           "force_key": t["force"]["key"], "over_budget": t["over_budget"],
                           "files": t["files"]}
    card_frame = draw_end_card(card_text, args.seed)
    for f in range(round(END_HOLD_S / dt)):
        emit(card_frame, "end_card" if f == 0 else None)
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
    used = sorted({*chosen["pick"]["files"], *chosen["place"]["files"],
                   *(e["file"] for e in card["numbers"]), card["targets"]})
    numbers = {"what": "every number drawn on the clip, with its source (paths from the repo)",
               "seed": args.seed, "clock": clocks, "tally": tally_shown,
               "end_card": {"text": card_text, "numbers": card["numbers"],
                            "force_range": card["force_range"]},
               "sha256_16": {f: sha16(ROOT / f) for f in used}}
    np_ = args.out.parent / f"{args.out.name}_numbers.json"
    np_.write_text(json.dumps(numbers, indent=1, ensure_ascii=False))
    report["numbers"] = str(np_)
    rp = args.out.parent / f"{args.out.name}_report.json"
    rp.write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n_out} frames, "
          f"{n_out * dt:.1f} s), {len(stills)} stills, {rp.name} in "
          f"{time.perf_counter() - wall:.0f} s", flush=True)


if __name__ == "__main__":
    main()
