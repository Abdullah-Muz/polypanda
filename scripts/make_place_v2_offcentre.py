"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 3 is the spec): the
off-centre half of place v2's training pool, the input of scripts/make_place_v2_pool.py
(`--offcentre <rollouts.json> <topups.json>`).

Section 3 (the CANDIDATE at v44-candidates 7a55ac1, counts made exact 2026-12-18):
- **450 rolled out**: 90 from each of five learned unloads (round 2's seeds 0-2,
  `cell_unload_r2_seed{0,1,2}`; round 3's pilots 1 and 2, `cell_unload_r3b_pilot_seed0`,
  `cell_unload_r3b2_pilot_seed0`; each `@final`, each named with its sha256), on fresh training
  streams, the builder seeded at 790000, its streams within 790000-799999, each source on its own
  named spawn key;
- **150 top-ups** below -2 mm along the fingers, spread over -2 to -7 mm, drawn jointly with x
  through the corrected `moved_handoff` (probes/place_gap_replay.py, model I);
- **the bounds, a filter**: realized -7 to +22 mm along the fingers (z) and +-5 mm along the
  pads (x); a hand-off outside them is dropped and the next on its stream taken.

**A roll-out** (`rollouts`, physics): source k's attempt j draws its unload episode from the
training env's own draw (`draw_episode`, the tester drawn too) on the named stream
"place_v2_pool/<source>" (`v44_sets.episode_rng(seed, stream, j)`) and resets on the bare seed
`seed + 2000 k + j` (so 790000-799999 for the real builder, 2,000 attempts a source). The run's
own env for evaluation and its deterministic policy (cell_actors.PolicyUnload) unload the module;
the cell's grip belief and its rib are recorded at the grip that held (`grip_belief`,
v44_chain.note_grip_rib); the module's place in the hand, the fingers and the weld are carried
into v4.2's speed-matched presentation (scripts/make_cell_place_handoffs.Presenter(fast=True):
the presentation and the capture wait in the place env's scene, as the 600 scripted hand-offs of
cell_place_handoffs_train_v2.json were made). The hand-off is in the place env's format; its
belief is the grip belief (C2 clips it at run time, section 2), recorded as `grip_belief_mm`. An
attempt whose unload fails (U1's rule), whose presentation drops the module, or whose realized
place is out of bounds is skipped (recorded with why) and the next attempt taken.

**A top-up** (`topups`, no physics): top-up attempt j draws, on the named stream
"place_v2_pool/topups", the realized place along the fingers uniform on -7 to -2 mm, along the
pads uniform on `--x-mm LO HI` (section 3 says "jointly with x" and gives no range: the caller's,
recorded), and a base hand-off of v4.2's training pool (`--base`, uniform). The base is moved by
`moved_handoff(base, u, "I", pad_correction)` with u = target - base belief (x, z; y kept), so
the module is put at the target (x less the pad correction, which the reset's settle returns:
section 2's bias check) and its belief is model I's, the intended place (the target, y 0).

**Realized** (the filter's): the module's centre in the TCP frame, mm, from the hand-off itself
(`rel_pos` less the TCP offset, moved_handoff's own "truth"): for a roll-out, where the
presentation left it; for a top-up, the intended place (moved_handoff's put place plus the pad
correction).

**Refusals.** The real builder (seed 790000, the five sources, 90 each, 150 top-ups, the pad
correction -0.8 mm) runs only from the APPROVED pre-registration at HEAD (no DRAFT/CANDIDATE
banner, the approval line, no marker: v44_sets.prereg_problems), with the user's GO line
"draw <40-hex commit>" in ~/scratch/logs/v44/GO_V44 (runbook G2; read, never written), and the
bias check PASS in the ledger (section 2: nothing that uses moved_handoff runs before it). A
**rehearsal** (`--rehearsal`, at any banner) runs the same code on a THROWAWAY seed (`--seed`,
refused if v44_seeds reserves any seed it would use or it is a section 6 set seed), optionally
fewer hand-offs (`--n`), any runs (`--run`, a stand-in), its file marked "rehearsal": true and
named REHEARSAL_*, never under data/handoff/; make_place_v2_pool.py refuses a rehearsal input to
the real pool.

  python scripts/make_place_v2_offcentre.py rollouts --source unload_r2_seed0 --out <part.json>
  python scripts/make_place_v2_offcentre.py merge --parts <5 parts> --out <rollouts.json>
  python scripts/make_place_v2_offcentre.py topups \\
      --base data/handoff/cell_place_handoffs_train_v2.json \\
      --x-mm <lo> <hi> --pad-correction-mm -0.8 --out <topups.json>
  (a rehearsal: add --rehearsal --seed <throwaway> [--n k] [--run <path@final>] [--prereg <file>])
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
BOUND_X_MM = (-5.0, 5.0)                 # the bounds, a filter: along the pads
BOUND_Z_MM = (-7.0, 22.0)                # along the fingers
PAD_CORRECTION_MM = -0.8                 # section 2: "it puts it at u - 0.8 mm"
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


def topup_draw(seed: int, j: int, x_mm: tuple[float, float], n_base: int) -> dict:
    """Top-up attempt j's target (mm, realized) and base index, on its own generator."""
    rng = vs.episode_rng(seed, stream_name("topups"), j)
    z = float(rng.uniform(*TOPUP_Z_MM))
    x = float(rng.uniform(*x_mm))
    return {"target_mm": [x, 0.0, z], "base": int(rng.integers(n_base))}


def topup_handoff(base: dict, target_mm, pad_correction_mm: float) -> dict:
    """The base hand-off moved so that the module's intended place is `target_mm` (x, z; y as
    the base has it), its belief model I's (the target, y 0): moved_handoff(base, u, "I", c)
    with u = target - the base's belief."""
    import place_gap_replay as pgr
    b = 1000.0 * np.asarray(base["belief_offset"], dtype=float)
    t = np.asarray(target_mm, dtype=float)
    u = [float(t[0] - b[0]), 0.0, float(t[2] - b[2])]
    h = pgr.moved_handoff(base, u, "I", pad_correction_mm)
    return {**h, "u_mm": [round(x, 4) for x in u]}


def intended_mm(h: dict, pad_correction_mm: float) -> list[float]:
    """A top-up's intended place: its put place (realized_mm) with the pad correction undone."""
    r = realized_mm(h)
    return [round(r[0] - float(pad_correction_mm), 4), r[1], r[2]]


def build_topups(base: list[dict], seed: int, n: int, x_mm: tuple[float, float],
                 pad_correction_mm: float) -> tuple[list[dict], list[dict]]:
    """n top-ups (kept, skipped): attempt j on the top-up stream, dropped if its intended place
    is out of bounds."""
    if not x_mm[0] < x_mm[1]:
        raise ValueError(f"--x-mm {x_mm}: low below high")
    kept, skipped, j = [], [], 0
    while len(kept) < n:
        if j >= BLOCK * len(SOURCES):
            raise RuntimeError(f"{len(kept)} top-ups in bounds after {j} attempts")
        d = topup_draw(seed, j, x_mm, len(base))
        h = topup_handoff(base[d["base"]], d["target_mm"], pad_correction_mm)
        real = intended_mm(h, pad_correction_mm)
        if not in_bounds(real):
            skipped.append({"j": j, "why": "out of bounds", "realized_mm": real})
        else:
            kept.append({**h, "i": len(kept), "pool_part": "topup", "stream_j": j,
                         "base_i": int(base[d["base"]].get("i", d["base"])),
                         "target_mm": [round(x, 4) for x in d["target_mm"]],
                         "realized_mm": real, "belief_model": "I",
                         "pad_correction_mm": float(pad_correction_mm)})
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


def real_problems(go: Path, ledger: Path) -> list[str]:
    """Why the real builder may not run (empty: it may): the approved text at HEAD, the GO's
    draw line, the bias check passed in the ledger."""
    text = prereg_text(None)
    bad = vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    bad += vs.go_problems(go, "draw", ROOT)
    if not bias_passed(ledger):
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


def rollouts(source: str, run: str, seed: int, n: int, log=print) -> dict:
    import make_cell_place_handoffs as mcph
    import torch

    from polypanda.control.cell_actors import PolicyUnload
    from polypanda.environments.cell_unload import CellUnloadEnv
    from polypanda.evaluation.cell_unload import run_actor
    from polypanda.evaluation.v44_chain import note_grip_rib
    torch.set_num_threads(1)
    k = source_index(source)
    stream = stream_name(source)
    ua = PolicyUnload(run)
    env = CellUnloadEnv(ua.env_config())
    act = ua.load_policy()
    note_grip_rib(env)
    pr = mcph.Presenter(fast=True)
    kept, skipped, j, t0 = [], [], 0, time.time()
    try:
        while len(kept) < n:
            rs = reset_seed(seed, k, j)
            ep = env.draw_episode(vs.episode_rng(seed, stream, j))
            env.grip_rib = None
            env.reset(seed=rs, options={"episode": ep})
            out = run_actor(env, act)
            why = None
            if not out.get("success"):
                why = f"unload: {out.get('failure')}"
            elif env.grip_belief is None or env.grip_rib is None:
                why = "unload: no grip belief"
            if why is None:
                s = {**in_hand_state(env),
                     "belief_offset": [float(x) for x in env.grip_belief],
                     "belief_rib": float(env.grip_rib)}
                try:
                    h = pr.handoff(ep["tester"], s)
                except RuntimeError as e:
                    why = f"present: {e}"
            if why is None:
                real = realized_mm(h)
                if not in_bounds(real):
                    why = "out of bounds"
            if why is not None:
                skipped.append({"j": j, "reset_seed": rs, "tester": ep["tester"], "why": why,
                                **({"realized_mm": real} if why == "out of bounds" else {})})
            else:
                kept.append({"i": len(kept), "tester": ep["tester"], "pool_part": "rollout",
                             "source": source, "stream_j": j, "reset_seed": rs,
                             "unload_time_s": out.get("time_s"),
                             "unload_peak_force": out.get("peak_force"),
                             "unload_tilt_deg": out.get("tilt_deg"),
                             "grip_belief_mm": [round(1000 * float(x), 4)
                                                for x in env.grip_belief],
                             "realized_mm": real, **h})
            log(f"{source} j {j} seed {rs}: {why or 'kept'} ({len(kept)}/{n}, "
                f"{time.time() - t0:.0f}s)")
            j += 1
    finally:
        env.close()
    return {"what": "v4.4 place v2 pool: one source's rolled-out off-centre hand-offs "
                    "(scripts/make_place_v2_offcentre.py; section 3)",
            "part": "rollout_source", "source": source, "source_index": k,
            "run": run_shas(run), "seed": seed, "stream": {stream: list(vs.spawn_key(stream))},
            "episode": "attempt j: env.draw_episode(SeedSequence(seed, spawn_key=(*stream, j))), "
                       "env.reset(seed=seed + 2000 k + j)",
            "reset_seeds": [reset_seed(seed, k, 0), reset_seed(seed, k, max(j - 1, 0))],
            "deterministic": True, "presentation": mcph.FAST_HOW,
            "bounds_mm": {"x": list(BOUND_X_MM), "z": list(BOUND_Z_MM)},
            "n": len(kept), "attempts": j, "skipped": skipped, "wall_s": round(time.time() - t0),
            "digest": digest_of(kept), "handoffs": kept}


# --- the CLI ---------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollouts", help="one source's roll-outs (physics)")
    r.add_argument("--source", required=True, choices=[s for s, _ in SOURCES])
    t = sub.add_parser("topups", help="the top-ups (no physics)")
    t.add_argument("--base", default=SCRIPTED_POOL)
    t.add_argument("--x-mm", type=float, nargs=2, required=True, metavar=("LO", "HI"),
                   help="the top-ups' realized x range (section 3 gives none: the caller's)")
    t.add_argument("--pad-correction-mm", type=float, required=True)
    m = sub.add_parser("merge", help="the five sources' parts into the roll-outs' file")
    m.add_argument("--parts", type=Path, nargs="+", required=True)
    for p in (r, t, m):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--rehearsal", action="store_true")
        p.add_argument("--go", type=Path, default=GO_FILE)
        p.add_argument("--ledger", type=Path, default=None)
    for p in (r, t):
        p.add_argument("--seed", type=int, help="a rehearsal's throwaway seed (real: 790000)")
        p.add_argument("--n", type=int, help="a rehearsal's count (real: section 3's)")
    r.add_argument("--run", help="a rehearsal's stand-in run (real: the source's own)")
    a = ap.parse_args(argv)

    if not a.rehearsal and (getattr(a, "seed", None) not in (None, POOL_SEED)
                            or getattr(a, "n", None) is not None
                            or getattr(a, "run", None) is not None):
        print("REFUSE: --seed, --n and --run are a rehearsal's only")
        return 2
    if a.rehearsal and a.cmd != "merge" and a.seed is None:
        print("REFUSE: a rehearsal needs its own throwaway --seed")
        return 2
    bad = out_problems(a.out, a.rehearsal)
    if a.cmd != "merge":
        seed = a.seed if a.rehearsal else POOL_SEED
        bad += seed_problems(seed, a.rehearsal)
    if not a.rehearsal:
        from polypanda.evaluation.v44_ledger import LEDGER
        bad += real_problems(a.go, a.ledger or LEDGER)
    if a.cmd == "topups" and not a.rehearsal and a.pad_correction_mm != PAD_CORRECTION_MM:
        bad.append(f"the pad correction {a.pad_correction_mm}, not section 2's "
                   f"{PAD_CORRECTION_MM}")
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2

    mark = ({"rehearsal": True, "not_the_pool": "a REHEARSAL on a throwaway seed: never an "
                                                "input of the real pool"} if a.rehearsal else {})
    if a.cmd == "rollouts":
        run = a.run if (a.rehearsal and a.run) else dict(SOURCES)[a.source]
        n = PER_SOURCE if a.n is None else a.n
        if not 0 < n <= PER_SOURCE:
            print(f"REFUSE: --n 1-{PER_SOURCE}")
            return 2
        res = {**rollouts(a.source, run, seed, n, log=lambda s: print(s, flush=True)), **mark}
        if a.rehearsal and run != dict(SOURCES)[a.source]:
            res["stand_in"] = f"{run} in place of {dict(SOURCES)[a.source]}"
    elif a.cmd == "topups":
        n = N_TOPUPS if a.n is None else a.n
        if not 0 < n <= N_TOPUPS:
            print(f"REFUSE: --n 1-{N_TOPUPS}")
            return 2
        base_data = json.loads(Path(a.base).read_text())
        if not a.rehearsal and Path(a.base).resolve() != (ROOT / SCRIPTED_POOL).resolve():
            print(f"REFUSE: the real top-ups' base is v4.2's training pool {SCRIPTED_POOL}")
            return 2
        kept, skipped = build_topups(base_data["handoffs"], seed, n, tuple(a.x_mm),
                                     a.pad_correction_mm)
        res = {"what": "v4.4 place v2 pool: the top-ups (scripts/make_place_v2_offcentre.py; "
                       "section 3)", "part": "topups", "seed": seed,
               "stream": {stream_name("topups"): list(vs.spawn_key(stream_name("topups")))},
               "draw": "attempt j on SeedSequence(seed, spawn_key=(*stream, j)): z "
                       f"U{list(TOPUP_Z_MM)}, x U{list(a.x_mm)} (mm, realized), the base "
                       "uniform; moved_handoff(base, target - belief, 'I', pad correction)",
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
    a.out.write_text(json.dumps(res, indent=1))
    print(f"{res['n']} hand-offs, digest {res['digest']}: {a.out}"
          + (" (REHEARSAL)" if a.rehearsal else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
