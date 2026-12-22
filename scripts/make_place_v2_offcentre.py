"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 3 and 6 are the spec):
the off-centre half of place v2's training pool, the input of scripts/make_place_v2_pool.py
(`--offcentre <rollouts.json> <topups.json>`), and the off-centre sets' roll-outs (`set-rollouts`,
the input of scripts/draw_v44_sets.py place_offcentre_{dev,final}_v1 --rollouts).

Section 3 (the text at HEAD; written against the CANDIDATE at 229fd43, revision 2):
- **450 rolled out**: 90 from each of five learned unloads (round 2's seeds 0-2,
  `cell_unload_r2_seed{0,1,2}`; round 3's pilots 1 and 2, `cell_unload_r3b_pilot_seed0`,
  `cell_unload_r3b2_pilot_seed0`; each `@final`, each named with its sha256), on fresh training
  streams, the builder seeded at 790000, its streams within 790000-799999, each source on its own
  named spawn key; "each roll-out's capture verdict under section 5's rule is recorded with it
  (reported, not a filter)";
- **150 top-ups**, z uniform on -7 to -2 mm and x uniform on -5 to +5 mm (targets, realized as
  section 2; the x range decided by the user 2026-12-18), drawn jointly on "place_v2_pool/topups"
  and put through the corrected `moved_handoff` (model I);
- **the bounds, a filter**: realized -7 to +22 mm along the fingers (z) and +-5 mm along the
  pads (x) ("for a top-up, realized as measured by a reset of the place env, no policy run"); a
  hand-off outside them is dropped and the next on its stream taken.

**A roll-out attempt** (`attempt`, physics; the pool's and the sets' alike): the unload (the
run's own env for evaluation, its deterministic policy, cell_actors.PolicyUnload; in a rehearsal
the stand-in "script", the chain's speed-matched scripted unload) on its episode and reset seed;
the cell's grip belief and its rib recorded at the grip that held (v44_chain.note_grip_rib);
**the capture verdict**: section 5's scripted presentation (v44_chain.ChainPresenter, the chain's
own stitching and capture rule; `--judge`, the real builders the rendered rule) of the same
hand-off on the attempt's own presentation seed, recorded (`capture`), never a filter; then the
module's place in the hand, the fingers and the weld carried into v4.2's speed-matched
presentation (scripts/make_cell_place_handoffs.Presenter(fast=True), the pool's presenter, which
applies no capture rule), whose end state is the hand-off (the place env's format; its belief the
grip belief, recorded as `grip_belief_mm`; C2 clips it at run time). Skipped, recorded with why,
and the next attempt taken: a failed unload (U1's rule), a module dropped by the presentation, a
realized place out of bounds.
- The pool's source k, attempt j: its episode the training env's own draw on
  "place_v2_pool/<source>" (`v44_sets.episode_rng(seed, stream, j)`; the tester drawn), then its
  presentation seed on the same generator; reset on the bare seed `seed + 2000 k + j`.
- An off-centre set's attempt j (`set-rollouts`, section 6): its episode, its reset seed and its
  presentation seed drawn in that order on the set's named stream "<set>/rollouts" under its set
  seed (the seeds in [1e9, 2**31), outside every reserved range); pilot 2
  (`cell_unload_r3b2_pilot_seed0@final`) unloads it; three quarters of the set kept (234 / 468).

**A top-up** (`topups`): attempt j draws, on "place_v2_pool/topups", the target along the fingers
uniform on -7 to -2 mm, along the pads uniform on `--x-mm` (-5 to +5 mm, section 3; a rehearsal
may give another), a base hand-off of v4.2's training pool (`--base`, uniform), then (`--measure
reset`) a place episode and its noise seed. The base is moved by `moved_handoff(base, u, "I",
pad_correction)` with u = target - base belief (x, z; y kept), so the module is put at the target
(x less the pad correction, "weld": the hand-off's own, so that the reset's settle brings it
there; section 2's bias check) and its
belief is model I's, the intended place (the target, y 0).

**Realized** (the filter's, section 2): the module's centre in the TCP frame, mm: for a roll-out,
where its presentation left it (`rel_pos` of the presented hand-off less the TCP offset); for a
top-up, measured by a reset of the place env on the moved hand-off, no policy run (`--measure
reset`: the locked place's training env for evaluation, configs/cell_place_r2.yaml, as the bias
check's "place" env, its settle; `in_hand_truth`). `--measure intended` (a rehearsal's only, no
physics) takes the intended place instead.

**Refusals.** The real builder (seed 790000, the five sources, 90 each, 150 top-ups, the pad
correction "weld", section 2's as fixed after bias check 0) runs only from the APPROVED
pre-registration at HEAD (no DRAFT/CANDIDATE banner, the approval line, no marker:
v44_sets.prereg_problems), with the user's GO line "draw <40-hex commit>" in
~/scratch/logs/v44/GO_V44 (runbook G2; read, never written), and the
bias check PASS in the ledger (section 2: nothing that uses moved_handoff runs before it). A
**rehearsal** (`--rehearsal`, at any banner) runs the same code on a THROWAWAY seed (`--seed`,
refused if v44_seeds reserves any seed it would use or it is a section 6 set seed), optionally
fewer hand-offs (`--n`), any runs (`--run`, a stand-in), its file marked "rehearsal": true and
named REHEARSAL_*, never under data/handoff/; make_place_v2_pool.py refuses a rehearsal input to
the real pool.

  python scripts/make_place_v2_offcentre.py rollouts --source unload_r2_seed0 --out <part.json>
  python scripts/make_place_v2_offcentre.py merge --parts <5 parts> --out <rollouts.json>
  python scripts/make_place_v2_offcentre.py topups \\
      --base data/handoff/cell_place_handoffs_train_v2.json --pad-correction-mm weld \\
      --out <topups.json>
  python scripts/make_place_v2_offcentre.py set-rollouts --set place_offcentre_dev_v1 \\
      --out <place_offcentre_dev_v1_rollouts.json>
  (a rehearsal: add --rehearsal --seed <throwaway> [--n k] [--run <path@final>|script]
   [--judge proxy] [--measure intended])

The real set roll-outs need the same as the real builder but the bias check (they use no
moved_handoff; the set's grid does, and scripts/draw_v44_sets.py checks it there).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))
sys.path.insert(0, str(ROOT / "scripts"))

from polypanda.evaluation import v44_seeds  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402


def _pad_correction(s):
    """A pad correction: "weld" or mm (place_gap_replay.parse_pad_correction)."""
    import place_gap_replay as pgr
    return pgr.parse_pad_correction(s)


# --- section 3, as the code reads it ----------------------------------------------------------
POOL_SEED = 790000                       # "the builder seeded at 790000"
SOURCES = (                              # (name, run): round 2's three seeds, round 3's pilots 1, 2
    ("unload_r2_seed0", "runs/cell_unload_r2_seed0@final"),
    ("unload_r2_seed1", "runs/cell_unload_r2_seed1@final"),
    ("unload_r2_seed2", "runs/cell_unload_r2_seed2@final"),
    ("unload_r3_pilot1", "runs/cell_unload_r3b_pilot_seed0@final"),
    ("unload_r3_pilot2", "runs/cell_unload_r3b2_pilot_seed0@final"),
)
PER_SOURCE = 90
N_TOPUPS = 150
TOPUP_Z_MM = (-7.0, -2.0)                # "spread over -2 to -7 mm" along the fingers
TOPUP_X_MM = (-5.0, 5.0)                 # revision 2: x uniform on -5 to +5 mm (the user)
MEASURES = ("reset", "intended")         # a top-up's realized place: the place env's reset, or
#                                          (a rehearsal only) the intended place
PLACE_ENV = "configs/cell_place_r2.yaml"  # the reset's env (the bias check's "place" env)
JUDGES = ("render", "proxy")             # the capture verdict's judge (the real: render)
OFFCENTRE_SETS = ("place_offcentre_dev_v1", "place_offcentre_final_v1")
BOUND_X_MM = (-5.0, 5.0)                 # the bounds, a filter: along the pads
BOUND_Z_MM = (-7.0, 22.0)                # along the fingers
PAD_CORRECTION_MM = "weld"               # section 2's correction, fixed after bias check 0
BLOCK = 2000                             # reset seeds per source: seed + BLOCK k + j
STREAM = "place_v2_pool"                 # the named streams: "place_v2_pool/<source>", "/topups"
SCRIPTED_POOL = "data/handoff/cell_place_handoffs_train_v2.json"   # v4.2's 600 (the base)
GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()
REHEARSAL = "REHEARSAL_"


# --- streams and seeds (no simulation) ---------------------------------------------------------
def source_index(name: str) -> int:
    names = [s for s, _ in SOURCES]
    if name not in names:
        raise ValueError(f"source {name!r}: one of {names}")
    return names.index(name)


def stream_name(part: str) -> str:
    """The named stream of a source (its name) or of the top-ups ("topups")."""
    return f"{STREAM}/{part}"


def reset_seed(seed: int, k: int, j: int) -> int:
    """Source k's attempt j's bare reset seed: seed + BLOCK k + j (j < BLOCK)."""
    if not 0 <= j < BLOCK:
        raise ValueError(f"attempt {j}: a source has {BLOCK} attempts (its seed block)")
    return seed + BLOCK * k + j


def reset_span(seed: int) -> tuple[int, int]:
    return seed, seed + BLOCK * len(SOURCES) - 1


def stream_table(seed: int = POOL_SEED) -> list[tuple[str, int, tuple[int, int]]]:
    """(stream, seed, spawn key) of every named stream of the builder (as v44_sets.stream_table)."""
    names = [stream_name(s) for s, _ in SOURCES] + [stream_name("topups")]
    return [(n, seed, vs.spawn_key(n)) for n in names]


def seed_problems(seed: int, rehearsal: bool) -> list[str]:
    """The real builder: seed 790000 (its reset seeds then lie in the pool's 790000-799999). A
    rehearsal: a throwaway seed, every reset seed it may use free of v44_seeds' ranges, not a
    section 6 set seed."""
    lo, hi = reset_span(seed)
    if not rehearsal:
        if seed != POOL_SEED:
            return [f"the real builder is seeded at {POOL_SEED} (section 3), not {seed}"]
        try:
            v44_seeds.check_seeds(range(lo, hi + 1), own=v44_seeds.POOL_STREAMS)
        except ValueError as e:
            return [str(e)]
        return []
    out = []
    try:
        v44_seeds.check_seeds(range(lo, hi + 1))
    except ValueError as e:
        out.append(f"{e} (a rehearsal's seeds {lo}-{hi} must all be free)")
    if seed in {s.seed for s in vs.SETS.values()} | {vs.RESERVE_SEED}:
        out.append(f"seed {seed} is a v4.4 set seed")
    return out


# --- the hand-offs (no simulation) ---------------------------------------------------------------
def realized_mm(h: dict) -> list[float]:
    """The module's centre in the TCP frame (mm) from a stored hand-off: rel_pos less the TCP
    offset (probes/place_gap_replay.moved_handoff's "truth")."""
    from polypanda.simulation.panda import TCP_OFFSET
    rel = np.asarray(h["rel_pos"], dtype=float) - [0.0, 0.0, TCP_OFFSET]
    return [round(1000.0 * float(x), 4) for x in rel]


def in_bounds(real_mm) -> bool:
    x, z = float(real_mm[0]), float(real_mm[2])
    return BOUND_X_MM[0] <= x <= BOUND_X_MM[1] and BOUND_Z_MM[0] <= z <= BOUND_Z_MM[1]


def _topup_draw(rng: np.random.Generator, x_mm: tuple[float, float], n_base: int) -> dict:
    z = float(rng.uniform(*TOPUP_Z_MM))
    x = float(rng.uniform(*x_mm))
    return {"target_mm": [x, 0.0, z], "base": int(rng.integers(n_base))}


def topup_draw(seed: int, j: int, x_mm: tuple[float, float], n_base: int) -> dict:
    """Top-up attempt j's target (mm, realized) and base index, on its own generator (the first
    draws of attempt j's generator; a reset's episode and noise seed come after them)."""
    return _topup_draw(vs.episode_rng(seed, stream_name("topups"), j), x_mm, n_base)


class PlaceReset:
    """Section 3: a top-up's realized place "as measured by a reset of the place env, no policy
    run": the moved hand-off reset in the locked place's training env for evaluation (the bias
    check's "place" env), on a place episode and noise seed drawn from the attempt's own
    generator after its target; the module's true centre in the TCP frame after the settle."""

    def __init__(self, env_config: str = PLACE_ENV) -> None:
        import replay_bias_check as rbc

        from polypanda.environments.cell_place import CellPlaceEnv
        self.env = CellPlaceEnv(rbc.env_config("place", env_config))
        self.record = {"how": "a reset of the place env, no policy run (section 3)",
                       "env_config": env_config, "env": "the bias check's 'place' env"}

    def __call__(self, h: dict, rng: np.random.Generator) -> tuple[list[float], dict]:
        from polypanda.control.sensing import in_hand_truth
        ep = self.env.draw_episode(rng)
        ns = int(rng.integers(vs.NOISE_LOW, vs.NOISE_HIGH))
        self.env.reset(seed=ns, options={"episode": {**ep, "handoff": h}})
        t = in_hand_truth(self.env.ctl, self.env.part).offset
        return ([round(1000.0 * float(x), 4) for x in t],
                {"reset_noise_seed": ns, "reset_where": ep["target"]["where"]})

    def close(self) -> None:
        self.env.close()


def intended_measure(pad_correction_mm: float | str):
    """A rehearsal's no-physics measure: the intended place."""
    def m(h: dict, rng) -> tuple[list[float], dict]:
        return intended_mm(h, pad_correction_mm), {}
    return m


def topup_handoff(base: dict, target_mm, pad_correction_mm: float | str) -> dict:
    """The base hand-off moved so that the module's intended place is `target_mm` (x, z; y as
    the base has it), its belief model I's (the target, y 0): moved_handoff(base, u, "I", c)
    with u = target - the base's belief."""
    import place_gap_replay as pgr
    b = 1000.0 * np.asarray(base["belief_offset"], dtype=float)
    t = np.asarray(target_mm, dtype=float)
    u = [float(t[0] - b[0]), 0.0, float(t[2] - b[2])]
    h = pgr.moved_handoff(base, u, "I", pad_correction_mm)
    return {**h, "u_mm": [round(x, 4) for x in u]}


def intended_mm(h: dict, pad_correction_mm: float | str) -> list[float]:
    """A top-up's intended place: its put place (realized_mm) with the pad correction undone
    (place_gap_replay.pad_correction_m: "weld" is the moved hand-off's own, its base's)."""
    import place_gap_replay as pgr
    r = realized_mm(h)
    return [round(r[0] - 1000.0 * pgr.pad_correction_m(h, pad_correction_mm), 4), r[1], r[2]]


def build_topups(base: list[dict], seed: int, n: int, x_mm: tuple[float, float],
                 pad_correction_mm: float | str, measure=None) -> tuple[list[dict], list[dict]]:
    """n top-ups (kept, skipped): attempt j on the top-up stream, dropped if its realized place
    is out of bounds. `measure(h, rng)` -> (realized mm, record): PlaceReset (section 3: a reset
    of the place env), or None / intended_measure (no physics: the intended place, a rehearsal's
    or a unit test's)."""
    if not x_mm[0] < x_mm[1]:
        raise ValueError(f"--x-mm {x_mm}: low below high")
    measure = intended_measure(pad_correction_mm) if measure is None else measure
    kept, skipped, j = [], [], 0
    while len(kept) < n:
        if j >= BLOCK * len(SOURCES):
            raise RuntimeError(f"{len(kept)} top-ups in bounds after {j} attempts")
        rng = vs.episode_rng(seed, stream_name("topups"), j)
        d = _topup_draw(rng, x_mm, len(base))
        h = topup_handoff(base[d["base"]], d["target_mm"], pad_correction_mm)
        real, how = measure(h, rng)
        if not in_bounds(real):
            skipped.append({"j": j, "why": "out of bounds", "realized_mm": real, **how})
        else:
            kept.append({**h, "i": len(kept), "pool_part": "topup", "stream_j": j,
                         "base_i": int(base[d["base"]].get("i", d["base"])),
                         "target_mm": [round(x, 4) for x in d["target_mm"]],
                         "intended_mm": intended_mm(h, pad_correction_mm),
                         "realized_mm": real, **how, "belief_model": "I",
                         "pad_correction_mm": _pad_correction(pad_correction_mm)})
        j += 1
    return kept, skipped


# --- files ---------------------------------------------------------------------------------------
def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_of(items: list[dict]) -> str:
    """As v4.2's pool makers: sha256 of the sorted-key JSON, 12 hex."""
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def run_shas(spec: str) -> dict:
    """A run named with its sha256: the checkpoint's model, normalization and env config."""
    path, _, which = spec.removeprefix("run:").partition("@")
    which = which or "final"
    run = ROOT / path if not Path(path).is_absolute() else Path(path)
    return {"run": f"{path}@{which}",
            "model_sha256": sha256_file(run / f"{which}_model.zip"),
            "vecnormalize_sha256": sha256_file(run / f"{which}_vecnormalize.pkl"),
            "env_config_sha256": sha256_file(run / "env_config.yaml")}


def merge_parts(parts: list[dict], rehearsal: bool) -> dict:
    """The roll-outs' file from the five sources' parts: one part per source, the same seed and
    mode, each part's digest intact; the real file needs every source with 90 hand-offs. The
    hand-offs are joined in SOURCES order and renumbered (`i`), each keeping its source."""
    if not parts:
        raise ValueError("no parts")
    if {bool(p.get("rehearsal")) for p in parts} != {bool(rehearsal)}:
        raise ValueError("the parts' rehearsal marks differ from the merge's")
    if len({p["seed"] for p in parts}) != 1:
        raise ValueError("the parts are from different seeds")
    names = [p["source"] for p in parts]
    if len(set(names)) != len(names):
        raise ValueError(f"a source twice: {names}")
    for p in parts:
        if digest_of(p["handoffs"]) != p["digest"]:
            raise ValueError(f"{p['source']}: the digest does not match its hand-offs")
    if not rehearsal:
        if sorted(names) != sorted(s for s, _ in SOURCES):
            raise ValueError(f"sources {sorted(names)}, not section 3's five")
        short = [f"{p['source']} {len(p['handoffs'])}" for p in parts
                 if len(p["handoffs"]) != PER_SOURCE]
        if short:
            raise ValueError(f"not {PER_SOURCE} a source: {short}")
    parts = sorted(parts, key=lambda p: source_index(p["source"]))
    hs = [{**h, "i": n} for n, h in enumerate(h for p in parts for h in p["handoffs"])]
    head = {"what": "v4.4 place v2 pool: the rolled-out off-centre hand-offs "
                    "(scripts/make_place_v2_offcentre.py; section 3)",
            "part": "rollouts", "seed": parts[0]["seed"], "n": len(hs),
            "sources": [{k: p[k] for k in ("source", "source_index", "run", "stream",
                                           "reset_seeds", "n", "skipped", "digest")}
                        for p in parts],
            "bounds_mm": {"x": list(BOUND_X_MM), "z": list(BOUND_Z_MM)}}
    if rehearsal:
        head |= {"rehearsal": True, "name": REHEARSAL + "rollouts",
                 "not_the_pool": "a REHEARSAL: never an input of the real pool"}
    return {**head, "digest": digest_of(hs), "handoffs": hs}


# --- the real builder's checks -------------------------------------------------------------------
def prereg_text(path: str | None) -> str:
    if path is not None:
        return Path(path).read_text()
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{vs.PREREG}"],
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def bias_passed(ledger: Path) -> bool:
    from polypanda.evaluation import v44_ledger
    try:
        return v44_ledger.replay(v44_ledger.read_ledger(ledger))["bias"] == "PASS"
    except ValueError:
        return False


def real_problems(go: Path, ledger: Path, need_bias: bool = True) -> list[str]:
    """Why the real builder may not run (empty: it may): the approved text at HEAD, the GO's
    draw line, the bias check passed in the ledger (not for the sets' roll-outs, which use no
    moved_handoff)."""
    text = prereg_text(None)
    bad = vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    bad += vs.go_problems(go, "draw", ROOT)
    if need_bias and not bias_passed(ledger):
        bad.append(f"{ledger}: no bias check PASS (section 2: nothing that uses moved_handoff "
                   "runs before it)")
    return bad


def out_problems(out: Path, rehearsal: bool) -> list[str]:
    bad = []
    if out.exists():
        bad.append(f"{out} exists")
    if rehearsal:
        if not out.name.startswith(REHEARSAL):
            bad.append(f"a rehearsal's file is named {REHEARSAL}*, not {out.name}")
        hd = (ROOT / "data" / "handoff").resolve()
        if hd in [out.resolve().parent, *out.resolve().parents]:
            bad.append("a rehearsal is never written under data/handoff/")
    elif out.name.startswith(REHEARSAL):
        bad.append(f"{out.name}: a rehearsal's name for the real builder's file")
    return bad


def git_head() -> str | None:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    return r.stdout.strip() if r.returncode == 0 else None


# --- the simulation: one source's roll-outs ------------------------------------------------
def in_hand_state(env) -> dict:
    """The held module's pose in the hand body's frame, the fingers and the weld
    (make_cell_place_handoffs.main's state `s`)."""
    m, d = env.model, env.data
    Rh = d.xmat[env._hand].reshape(3, 3)
    body = env.part.body
    return {"rel_pos": (Rh.T @ (d.xpos[body] - d.xpos[env._hand])).tolist(),
            "rel_R": (Rh.T @ d.xmat[body].reshape(3, 3)).tolist(),
            "fingers": [float(d.qpos[q]) for q in env._finger_qpos],
            "weld": [float(x) for x in m.eq_data[env._weld][:11]]}


STAND_IN_SCRIPT = "script"              # a rehearsal's stand-in unload: the chain's scripted one


def unload_actor(spec: str):
    """(env, act, record) of a roll-out's unload: a run (its env for evaluation, deterministic,
    named with its sha256s) or, a rehearsal's stand-in, "script" (the chain's speed-matched
    scripted unload in the cell's env); the grip's rib noted beside its offset."""
    from polypanda.environments.cell_unload import CellUnloadEnv
    from polypanda.evaluation.v44_chain import note_grip_rib
    if spec == STAND_IN_SCRIPT:
        from dataclasses import replace
        env = CellUnloadEnv(replace(vs.unload_config(False), fast_scripts=True))
        act, rec = env.standin_policy, {"run": STAND_IN_SCRIPT,
                                        "what": "ScriptedUnloadPolicy (env.standin_policy), "
                                                "fast_scripts: a rehearsal's stand-in"}
    else:
        from polypanda.control.cell_actors import PolicyUnload
        ua = PolicyUnload(spec)
        env = CellUnloadEnv(ua.env_config())
        act, rec = ua.load_policy(), run_shas(spec)
    note_grip_rib(env)
    return env, act, rec


def attempt(env, act, pr, capture, ep: dict, rs: int, present_seed: int) -> tuple[dict | None,
                                                                                 dict]:
    """One roll-out attempt (the module docstring): (the kept hand-off's fields, or None; the
    attempt's record, with `why` if skipped). `capture` (a v44_chain.ChainPresenter, or None:
    no verdict) presents the unload's hand-off by section 5's rule; `pr` (make_cell_place_handoffs
    .Presenter(fast=True)) makes the hand-off."""
    from polypanda.evaluation.cell_unload import run_actor
    env.grip_rib = None
    env.reset(seed=int(rs), options={"episode": ep})
    if hasattr(act, "reset"):
        act.reset()
    out = run_actor(env, act)
    rec = {"reset_seed": int(rs), "tester": ep["tester"]}
    if not out.get("success"):
        return None, {**rec, "why": f"unload: {out.get('failure')}"}
    if env.grip_belief is None or env.grip_rib is None:
        return None, {**rec, "why": "unload: no grip belief"}
    gb, rib = env.grip_belief, env.grip_rib
    verdict = None
    if capture is not None:
        p, _ = capture.run(env, ep["tester"], gb, rib, int(present_seed))
        verdict = {"success": bool(p["success"]), "failure": p.get("failure"),
                   "present_seed": int(present_seed), "judge": capture.judge,
                   "realized_mm": p.get("realized_mm")}
    s = {**in_hand_state(env), "belief_offset": [float(x) for x in gb], "belief_rib": float(rib)}
    try:
        h = pr.handoff(ep["tester"], s)
    except RuntimeError as e:
        return None, {**rec, "why": f"present: {e}", "capture": verdict}
    real = realized_mm(h)
    if not in_bounds(real):
        return None, {**rec, "why": "out of bounds", "realized_mm": real, "capture": verdict}
    return {"tester": ep["tester"], "unload_time_s": out.get("time_s"),
            "unload_peak_force": out.get("peak_force"), "unload_tilt_deg": out.get("tilt_deg"),
            "grip_belief_mm": [round(1000 * float(x), 4) for x in gb],
            "realized_mm": real, "capture": verdict, **h}, rec


def _loop(env, act, judge: str, n: int, draw, label: str, log, max_attempts: int):
    """Attempts j = 0, 1, ... (`draw(j)` -> (episode, reset seed, presentation seed)) until n
    are kept: (kept, skipped, attempts)."""
    import make_cell_place_handoffs as mcph

    from polypanda.evaluation.v44_chain import ChainPresenter
    pr = mcph.Presenter(fast=True)
    capture = ChainPresenter(judge)
    kept, skipped, j, t0 = [], [], 0, time.time()
    try:
        while len(kept) < n:
            if j >= max_attempts:
                raise RuntimeError(f"{label}: {len(kept)} kept after {j} attempts")
            ep, rs, ps = draw(j)
            h, rec = attempt(env, act, pr, capture, ep, rs, ps)
            if h is None:
                skipped.append({"j": j, **rec})
            else:
                kept.append({"i": len(kept), "stream_j": j, "reset_seed": int(rs), **h})
            log(f"{label} j {j} seed {rs}: {rec.get('why') or 'kept'} ({len(kept)}/{n}, "
                f"{time.time() - t0:.0f}s)")
            j += 1
    finally:
        capture.close()
    return kept, skipped, j


def rollouts(source: str, run: str, seed: int, n: int, log=print, judge: str = "render") -> dict:
    """One source's roll-outs for the pool (section 3): attempt j on "place_v2_pool/<source>",
    reset on seed + 2000 k + j."""
    import make_cell_place_handoffs as mcph
    import torch
    torch.set_num_threads(1)
    k = source_index(source)
    stream = stream_name(source)
    env, act, rec = unload_actor(run)

    def draw(j):
        rng = vs.episode_rng(seed, stream, j)
        ep = env.draw_episode(rng)
        return ep, reset_seed(seed, k, j), int(rng.integers(vs.NOISE_LOW, vs.NOISE_HIGH))

    t0 = time.time()
    try:
        kept, skipped, j = _loop(env, act, judge, n, draw, source, log, BLOCK)
    finally:
        env.close()
    kept = [{**h, "pool_part": "rollout", "source": source} for h in kept]
    return {"what": "v4.4 place v2 pool: one source's rolled-out off-centre hand-offs "
                    "(scripts/make_place_v2_offcentre.py; section 3)",
            "part": "rollout_source", "source": source, "source_index": k,
            "run": rec, "seed": seed, "stream": {stream: list(vs.spawn_key(stream))},
            "episode": "attempt j: env.draw_episode(SeedSequence(seed, spawn_key=(*stream, j))), "
                       "then its presentation seed integers(1e9, 2**31) on the same generator; "
                       "env.reset(seed=seed + 2000 k + j)",
            "reset_seeds": [reset_seed(seed, k, 0), reset_seed(seed, k, max(j - 1, 0))],
            "deterministic": True, "presentation": mcph.FAST_HOW,
            "capture": {"judge": judge, "how": "section 5's scripted presentation "
                                               "(v44_chain.ChainPresenter), reported, not a "
                                               "filter"},
            "bounds_mm": {"x": list(BOUND_X_MM), "z": list(BOUND_Z_MM)},
            "n": len(kept), "attempts": j, "skipped": skipped, "wall_s": round(time.time() - t0),
            "digest": digest_of(kept), "handoffs": kept}


def set_rollouts(set_name: str, run: str, seed: int, n: int, log=print,
                 judge: str = "render") -> dict:
    """An off-centre set's roll-outs (section 6): attempt j draws its episode, its reset seed
    and its presentation seed, in that order, on "<set>/rollouts" under the set seed; `run`
    (pilot 2) unloads it; n kept (the set's three quarters)."""
    import make_cell_place_handoffs as mcph
    import torch
    torch.set_num_threads(1)
    stream = f"{set_name}/rollouts"
    env, act, rec = unload_actor(run)

    def draw(j):
        rng = vs.episode_rng(seed, stream, j)
        ep = env.draw_episode(rng)
        rs = int(rng.integers(vs.NOISE_LOW, vs.NOISE_HIGH))
        return ep, rs, int(rng.integers(vs.NOISE_LOW, vs.NOISE_HIGH))

    t0 = time.time()
    try:
        kept, skipped, j = _loop(env, act, judge, n, draw, set_name, log, 20 * max(n, 1))
    finally:
        env.close()
    # (the reset seed keyed so that v44_sets' seed checks walk it: it is a set's noise-range seed)
    kept = [{**{k: v for k, v in h.items() if k != "reset_seed"}, "pool_part": "set_rollout",
             "rollout_reset_seed": h["reset_seed"]} for h in kept]
    return {"what": f"v4.4 {set_name}: its rolled-out quarter (scripts/make_place_v2_offcentre.py "
                    "set-rollouts; section 6)",
            "part": "set_rollouts", "set": set_name, "seed": seed, "run": rec,
            "stream": {stream: list(vs.spawn_key(stream))},
            "episode": "attempt j on SeedSequence(seed, spawn_key=(*stream, j)): env.draw_episode,"
                       " then the reset seed and the presentation seed, each integers(1e9, "
                       "2**31)",
            "deterministic": True, "presentation": mcph.FAST_HOW, "judge": judge,
            "capture": "section 5's scripted presentation (v44_chain.ChainPresenter) of each "
                       "attempt's unload hand-off on its presentation seed: reported, not a filter",
            "bounds_mm": {"x": list(BOUND_X_MM), "z": list(BOUND_Z_MM)},
            "n": len(kept), "attempts": j, "skipped": skipped, "wall_s": round(time.time() - t0),
            "digest": digest_of(kept), "handoffs": kept}


# --- the CLI ---------------------------------------------------------------------------------
def set_seed_problems(set_name: str, seed: int, rehearsal: bool) -> list[str]:
    """The real set roll-outs: the set's own seed (section 6). A rehearsal: a throwaway one."""
    if not rehearsal:
        want = vs.SETS[set_name].seed
        return [] if seed == want else [f"{set_name}'s roll-outs are drawn on its set seed "
                                        f"{want}, not {seed}"]
    return vs.rehearsal_problems(seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollouts", help="one source's roll-outs for the pool (physics)")
    r.add_argument("--source", required=True, choices=[s for s, _ in SOURCES])
    t = sub.add_parser("topups", help="the top-ups (a reset of the place env each)")
    t.add_argument("--base", default=SCRIPTED_POOL)
    t.add_argument("--x-mm", type=float, nargs=2, default=list(TOPUP_X_MM), metavar=("LO", "HI"),
                   help="the top-ups' x range, mm (section 3: -5 to +5; a rehearsal may vary it)")
    t.add_argument("--pad-correction-mm", type=_pad_correction, required=True,
                   help="mm, or 'weld' (each hand-off's own; section 2's, fixed after bias "
                        "check 0)")
    t.add_argument("--measure", choices=MEASURES, default="reset",
                   help="the realized place: a reset of the place env (section 3), or (a "
                        "rehearsal only) the intended place")
    m = sub.add_parser("merge", help="the five sources' parts into the roll-outs' file")
    m.add_argument("--parts", type=Path, nargs="+", required=True)
    s = sub.add_parser("set-rollouts", help="an off-centre set's roll-outs (physics; section 6)")
    s.add_argument("--set", required=True, choices=OFFCENTRE_SETS)
    for p in (r, t, m, s):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--rehearsal", action="store_true")
        p.add_argument("--go", type=Path, default=GO_FILE)
        p.add_argument("--ledger", type=Path, default=None)
    for p in (r, t, s):
        p.add_argument("--seed", type=int, help="a rehearsal's throwaway seed (real: section 3's "
                                                "790000, or the set's own)")
        p.add_argument("--n", type=int, help="a rehearsal's count (real: the text's)")
    for p in (r, s):
        p.add_argument("--run", help="a rehearsal's stand-in run, or 'script' (real: the text's)")
        p.add_argument("--judge", choices=JUDGES, default="render",
                       help="the capture verdict's judge (real: render, section 5's rule)")
    a = ap.parse_args(argv)

    real_seed = vs.SETS[a.set].seed if a.cmd == "set-rollouts" else POOL_SEED
    if not a.rehearsal and (getattr(a, "seed", None) not in (None, real_seed)
                            or getattr(a, "n", None) is not None
                            or getattr(a, "run", None) is not None):
        print("REFUSE: --seed, --n and --run are a rehearsal's only")
        return 2
    if a.rehearsal and a.cmd != "merge" and a.seed is None:
        print("REFUSE: a rehearsal needs its own throwaway --seed")
        return 2
    bad = out_problems(a.out, a.rehearsal)
    seed = (a.seed if a.rehearsal else real_seed) if a.cmd != "merge" else None
    if a.cmd in ("rollouts", "topups"):
        bad += seed_problems(seed, a.rehearsal)
    elif a.cmd == "set-rollouts":
        bad += set_seed_problems(a.set, seed, a.rehearsal)
    if not a.rehearsal:
        from polypanda.evaluation.v44_ledger import LEDGER
        bad += real_problems(a.go, a.ledger or LEDGER, need_bias=a.cmd != "set-rollouts")
        if a.cmd in ("rollouts", "set-rollouts") and a.judge != "render":
            bad.append("the real capture verdicts are judged by the rendered rule (section 5)")
        if a.cmd == "topups":
            if a.pad_correction_mm != PAD_CORRECTION_MM:
                bad.append(f"the pad correction {a.pad_correction_mm}, not section 2's "
                           f"{PAD_CORRECTION_MM}")
            if tuple(a.x_mm) != TOPUP_X_MM:
                bad.append(f"the top-ups' x range {a.x_mm}, not section 3's {list(TOPUP_X_MM)}")
            if a.measure != "reset":
                bad.append("the real top-ups' realized place is a reset of the place env")
        if a.cmd != "merge":                 # one job, under the machine's slot (S5 v44-code5)
            bad += vr.under_slot_problems(what=f"the real {a.cmd}")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2

    log = lambda s: print(s, flush=True)  # noqa: E731
    mark = ({"rehearsal": True, "not_the_pool": "a REHEARSAL on a throwaway seed: never an "
                                                "input of the real pool"} if a.rehearsal else {})
    if a.cmd == "rollouts":
        run = a.run if (a.rehearsal and a.run) else dict(SOURCES)[a.source]
        n = PER_SOURCE if a.n is None else a.n
        if not 0 < n <= PER_SOURCE:
            print(f"REFUSE: --n 1-{PER_SOURCE}")
            return 2
        res = {**rollouts(a.source, run, seed, n, log=log, judge=a.judge), **mark}
        if a.rehearsal and run != dict(SOURCES)[a.source]:
            res["stand_in"] = f"{run} in place of {dict(SOURCES)[a.source]}"
    elif a.cmd == "set-rollouts":
        want = vs.offcentre_split(vs.SETS[a.set].n)[0]
        n = want if a.n is None else a.n
        if not 0 < n <= want:
            print(f"REFUSE: --n 1-{want}")
            return 2
        run = a.run if (a.rehearsal and a.run) else vs.PILOT2
        res = set_rollouts(a.set, run, seed, n, log=log, judge=a.judge)
        if a.rehearsal:
            res |= {"rehearsal": True, "not_the_set": "a REHEARSAL on a throwaway seed: never "
                                                      "the set's roll-outs"}
            if run != vs.PILOT2:
                res["stand_in"] = f"{run} in place of {vs.PILOT2}"
    elif a.cmd == "topups":
        n = N_TOPUPS if a.n is None else a.n
        if not 0 < n <= N_TOPUPS:
            print(f"REFUSE: --n 1-{N_TOPUPS}")
            return 2
        base_data = json.loads(Path(a.base).read_text())
        if not a.rehearsal and Path(a.base).resolve() != (ROOT / SCRIPTED_POOL).resolve():
            print(f"REFUSE: the real top-ups' base is v4.2's training pool {SCRIPTED_POOL}")
            return 2
        meas = PlaceReset() if a.measure == "reset" else None
        try:
            kept, skipped = build_topups(base_data["handoffs"], seed, n, tuple(a.x_mm),
                                         a.pad_correction_mm, measure=meas)
        finally:
            if meas is not None:
                meas.close()
        res = {"what": "v4.4 place v2 pool: the top-ups (scripts/make_place_v2_offcentre.py; "
                       "section 3)", "part": "topups", "seed": seed,
               "stream": {stream_name("topups"): list(vs.spawn_key(stream_name("topups")))},
               "draw": "attempt j on SeedSequence(seed, spawn_key=(*stream, j)): z "
                       f"U{list(TOPUP_Z_MM)}, x U{list(a.x_mm)} (mm, targets), the base "
                       "uniform; moved_handoff(base, target - belief, 'I', pad correction); "
                       "then (a reset) the place episode and its noise seed",
               "realized": (meas.record if meas is not None else
                            "the intended place (a rehearsal, no physics)"),
               "x_mm": list(a.x_mm), "z_mm": list(TOPUP_Z_MM),
               "pad_correction_mm": a.pad_correction_mm,
               "base": {"path": str(a.base), "sha256": sha256_file(a.base),
                        "digest": base_data.get("digest")},
               "bounds_mm": {"x": list(BOUND_X_MM), "z": list(BOUND_Z_MM)},
               "n": len(kept), "skipped": skipped, "digest": digest_of(kept), "handoffs": kept,
               **mark}
    else:
        try:
            res = merge_parts([json.loads(p.read_text()) for p in a.parts], a.rehearsal)
        except ValueError as e:
            print(f"REFUSE: {e}")
            return 2
        res["parts"] = [{"path": str(p), "sha256": sha256_file(p)} for p in a.parts]
    res["git"] = git_head()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['n']} hand-offs, digest {res['digest']}: {a.out}"
          + (" (REHEARSAL)" if a.rehearsal else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
