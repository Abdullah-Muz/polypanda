"""The 600 hand-offs the next version's new place trains on (its pre-registration, section 4).

- **300 scripted ones, moved:** v4.2's scripted training hand-offs, 300 of its 600, each moved in
  the hand. The place is told a height of -2.7 to +0.5 mm and a pad offset of -1.5 to +1.5 mm,
  each spread evenly over its range; the module truly sits there plus a camera error drawn from
  the same 600 (as the evaluation's corners, nv_sets.camera_errors_mm).
- **300 rolled out from the locked unload:** its training seeds 0, 1 and 2, each on training-stream
  episodes in order until 100 are unloaded and presented. The hand-off is the chain's own.

  python scripts/make_nv_place_pool.py --round 1             # the real pool, once; again: resumes
  python scripts/make_nv_place_pool.py --rehearsal --n 8 --unload script script script \\
      --out-dir ~/scratch/rehearsal

**The real pool** is data/handoff/nv_place_handoffs_train.json. It needs the approved
pre-registration at HEAD, HEAD's code, and the three finished unload runs of --round. The unload's
gate is not read here: the launcher (step 6) does that. The file records the runs' digests.

**A rehearsal** uses seeds 990000-999999, writes outside the repository, and takes any unload run
(run:<path>) or the speed-matched script under the grip rule in its place.

Each attempt is kept as it finishes (<work>/rollout_seed<s>.part.jsonl). One that raises stops the
builder; the same command tries it once more, and a second time it is skipped and counted."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))

import window_place_check as wp  # noqa: E402

from polypanda.evaluation import nv_seeds, nv_sets, v44_sets  # noqa: E402

OUT = "data/handoff/nv_place_handoffs_train.json"
N_SCRIPTED, N_ROLLOUTS = 300, 100                 # in all; and for each unload seed
HEIGHT_MM, PADS_MM = (-2.7, 0.5), (-1.5, 1.5)     # what the place is told
SEEDS = (0, 1, 2)
SCRIPT, SCRIPT_AIM_MM = "script", 0.5             # the stand-in: week 1's check, its middle aim
SCRIPT_ENV = "configs/nv_unload_r1.yaml"
SHIFT = nv_seeds.REHEARSAL[0] - nv_seeds.PLACE_POOL[0]


def seeds_of(rehearsal: bool) -> tuple[dict[int, tuple[int, int]], int]:
    """({training seed: its roll-outs' reset seeds, first and last}, the scripted half's seed)."""
    d = SHIFT if rehearsal else 0
    return ({s: (lo + d, hi + d) for s, (lo, hi) in nv_seeds.POOL_ROLLOUTS.items()},
            nv_seeds.POOL_SCRIPTED + d)


# --- the scripted half -------------------------------------------------------------------------
def even(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    """The middles of n equal steps from lo to hi, shuffled."""
    return lo + (hi - lo) * (rng.permutation(n) + 0.5) / n


def scripted_half(base: list[dict], errors_mm: list, seed: int, n: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(base), n, replace=False)
    z, x = even(rng, *HEIGHT_MM, n), even(rng, *PADS_MM, n)
    e = rng.integers(len(errors_mm), size=n)
    out = []
    for k in range(n):
        told = [round(float(x[k]), 4), round(float(z[k]), 4)]
        error = [float(v) for v in errors_mm[int(e[k])]]
        out.append({**wp.told_handoff(base[int(pick[k])], told, error), "source": "scripted_moved",
                    "base_i": int(pick[k]), "told_mm": told, "error_mm": error})
    return out


def realized(handoffs: list[dict]) -> list[dict]:
    """Where the place env truly holds each moved hand-off's module after its reset, beside where
    it was meant to be (window_place_check.placed_problems reads these)."""
    from polypanda.control.sensing import in_hand_truth
    from polypanda.environments.cell_place import CellPlaceEnv
    env = CellPlaceEnv(v44_sets.place_config(False))
    env.pool, out = [{"i": None}], []
    try:
        for k, h in enumerate(handoffs):
            ep = {**env.draw_episode(np.random.default_rng(k), "pass_tray", k % 8), "handoff": h}
            env.reset(seed=k, options={"episode": ep})
            t = 1000.0 * in_hand_truth(env.ctl, env.part).offset
            out.append({"realized_mm": [float(v) for v in t], "told_mm": h["told_mm"],
                        "error_mm": h["error_mm"]})
    finally:
        env.close()
    return out


# --- the unload's half -------------------------------------------------------------------------
class Rig:
    """An unload in its own evaluated env, then the chain's scripted presentation."""

    def __init__(self, spec: str, judge: str) -> None:
        from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadWindowEnv
        from polypanda.evaluation import v44_chain as vc
        if spec == SCRIPT:
            from polypanda.environments.cell_unload import ScriptedUnloadPolicy
            from polypanda.evaluation.unload_g import GripAt
            cfg = CellUnloadConfig.from_yaml(ROOT / SCRIPT_ENV).for_evaluation()
            cls, act = CellUnloadWindowEnv, GripAt(ScriptedUnloadPolicy(cfg), SCRIPT_AIM_MM)
        else:
            from polypanda.control.cell_actors import PolicyUnload
            actor = PolicyUnload(spec)
            cfg = actor.env_config()              # (read first: it says which task the run is)
            cls, act = actor.env_cls(), actor.load_policy()
        vc.ChainRunner._check_unload_config(cfg)
        self.runner = vc.ChainRunner(vc.ChainActors(vc.SCRIPT, vc.SCRIPT), present_judge=judge)
        self.runner.uenv.close()
        self.env = self.runner.uenv = cls(cfg)
        self.runner.uact = act
        vc.note_grip_rib(self.env)

    def close(self) -> None:
        self.runner.close()

    def attempt(self, i: int, reset_seed: int) -> dict:
        """The unload on the training-stream episode of `reset_seed`, presented: its hand-off, or
        why there is none."""
        from polypanda.evaluation.cell_unload import run_actor
        env, r = self.env, self.runner
        env.grip_rib = None
        env.reset(seed=reset_seed)
        if hasattr(r.uact, "reset"):
            r.uact.reset()
        out = run_actor(env, r.uact)
        row = {"i": i, "reset_seed": reset_seed, "tester": env.tester, "why": None}
        if not out["success"]:
            return {**row, "why": f"unload: {out['failure']}"}
        p, h = r.present(env.tester, env.grip_belief, env.grip_rib,
                         nv_seeds.present_seed(reset_seed))
        if not p["success"]:
            return {**row, "why": f"present: {p['failure']}"}
        return {**row, "handoff": r.place_handoff(h)}


def rollouts(s: int, spec: str, n: int, block: tuple[int, int], header: dict, work: Path,
             judge: str) -> list[dict]:
    """Every attempt of training seed s's unload until n are kept, continuing its part file."""
    part, notes = work / f"rollout_seed{s}.part.jsonl", work / f"rollout_seed{s}.crashes.jsonl"
    header = json.loads(json.dumps({**header, "unload_seed": s, "unload": spec}))
    if part.exists():
        rows = wp.read_part(part, header)
    else:
        work.mkdir(parents=True, exist_ok=True)
        rows = []
        wp.write_once(part, json.dumps(header) + "\n")

    def kept():
        return sum(r["why"] is None for r in rows)
    if kept() >= n:
        return rows
    rig = Rig(spec, judge)
    try:
        with open(part, "a", encoding="utf-8") as f:
            while kept() < n:
                i, seed = len(rows), block[0] + len(rows)
                nv_seeds.check([seed], own=block)
                try:
                    r = rig.attempt(i, seed)
                except Exception as e:
                    with open(notes, "a", encoding="utf-8") as g:
                        g.write(json.dumps({"i": i, "error": f"{type(e).__name__}: {e}"}) + "\n")
                    if wp.crash_count(notes, i) < wp.CRASHES:
                        raise wp.EpisodeCrash(f"seed {s}, attempt {i}: {e!r}") from e
                    r = {"i": i, "reset_seed": seed, "tester": None, "why": "crashed"}
                    rig.close()
                    rig = Rig(spec, judge)
                f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())
                rows.append(json.loads(json.dumps(r)))
                print(f"seed {s}: {r['why'] or 'kept'} ({kept()} of {n})", flush=True)
    finally:
        rig.close()
    return rows


# --- the pool ----------------------------------------------------------------------------------
def run_problems(spec: str, rnd: int, s: int) -> list[str]:
    """Why `spec` is not training seed s's finished unload of round `rnd` (empty: it is)."""
    run = Path(spec.removeprefix("run:"))
    try:
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        meta = yaml.safe_load((run / "metadata.yaml").read_text())
    except OSError as e:
        return [f"{run}: not a finished run ({e})"]
    bad = []
    want = f"configs/nv_unload_r{rnd}.yaml"
    named = ("configs/nv_unload_r2_named.yaml",) if rnd == 2 else ()       # (section 6 [D3])
    if (cfg["seed"], cfg["total_timesteps"]) != (s, 4_000_000) \
            or cfg["env_config"] not in (want, *named):
        bad.append(f"{run}: not {want}, seed {s}, 4M steps")
    if "stopped" in meta or not (run / "final_model.zip").exists():
        bad.append(f"{run}: no final checkpoint")
    return bad


def models(spec: str) -> dict:
    if spec == SCRIPT:
        return {"unload": SCRIPT, "env": SCRIPT_ENV, "aim_mm": SCRIPT_AIM_MM}
    run = Path(spec.removeprefix("run:"))
    return {"unload": spec, **{f: nv_sets.sha256_file(run / f) for f in (
        "final_model.zip", "final_vecnormalize.pkl", "env_config.yaml")}}


def problems(a, specs: list[str], out: Path, state: dict) -> list[str]:
    if a.rehearsal:
        bad = [] if a.n is not None and 1 <= a.n <= N_ROLLOUTS else ["--n: 1 to 100, a rehearsal's"]
        if a.unload is None or a.round is not None or a.out_dir is None:
            bad.append("a rehearsal names --unload (three) and --out-dir, and no --round")
        from polypanda.evaluation.nv_gates import rehearsal_run_problem
        bad += [w for u in a.unload or () if (w := rehearsal_run_problem(u))]
        if out == ROOT or ROOT in out.parents:
            bad.append("--out-dir lies inside the repository")
    else:
        text = nv_sets.text_at_head()
        bad = nv_sets.text_problems(text) if text else [f"no {nv_sets.PREREG} at HEAD"]
        if state["changed_code"] != []:
            bad.append(f"the code is not HEAD's: {state['changed_code']}")
        if a.round is None or a.unload or a.n is not None or a.out_dir or a.judge != "render":
            bad.append("the real pool takes --round, --runs and --work only")
        else:
            bad += [p for s in SEEDS for p in run_problems(specs[s], a.round, s)]
    return bad + ([f"{out} exists"] if out.exists() else [])


def build(specs: list[str], rehearsal: bool, n: int, n_scripted: int, header: dict, work: Path,
          judge: str) -> dict:
    """The pool, as written: n roll-outs a seed after the n_scripted moved ones."""
    from polypanda.environments.cell_place import flipped_handoff, load_handoffs
    blocks, scripted_seed = seeds_of(rehearsal)
    nv_seeds.check([scripted_seed], own=nv_seeds.REHEARSAL if rehearsal else nv_seeds.PLACE_POOL)
    base = load_handoffs(ROOT / nv_sets.ERRORS_POOL)
    moved = scripted_half(base, nv_sets.camera_errors_mm(), scripted_seed, n_scripted)
    places = realized(moved)
    bad = wp.placed_problems(places)
    if bad:
        raise ValueError("; ".join(bad))
    handoffs, rolled = moved, {}
    for s in SEEDS:
        rows = rollouts(s, specs[s], n, blocks[s], header, work, judge)
        skipped: dict[str, int] = {}
        for r in rows:
            if r["why"] is None:
                handoffs.append({**r["handoff"], "source": "unload_rollout", "unload_seed": s,
                                 "reset_seed": r["reset_seed"]})
            else:
                skipped[r["why"]] = skipped.get(r["why"], 0) + 1
        rolled[f"seed{s}"] = {**models(specs[s]), "attempts": len(rows), "skipped": skipped}
    handoffs = json.loads(json.dumps([{**h, "i": i} for i, h in enumerate(handoffs)]))
    return {**header, "n": len(handoffs), "n_scripted_moved": n_scripted, "n_rollouts_a_seed": n,
            "half_turned": sum(map(flipped_handoff, handoffs)),
            "told_height_mm": list(HEIGHT_MM), "told_pads_mm": list(PADS_MM),
            "scripted_seed": scripted_seed, "rollout_seeds": {f"seed{s}": list(blocks[s])
                                                              for s in SEEDS},
            "moved_placed_error_mm": wp.placed_error(places), "rollouts": rolled,
            "digest": v44_sets.digest_of(handoffs), "handoffs": handoffs}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--round", type=int, choices=(1, 2), help="the locked unload's round")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--work", type=Path, help="where the attempts are kept")
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--unload", nargs=3, help="a rehearsal's: script or run:<path>, by seed")
    ap.add_argument("--n", type=int, help="a rehearsal's roll-outs a seed; three times it moved")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--judge", choices=("render", "proxy"), default="render")
    a = ap.parse_args(argv)
    specs = a.unload or [f"run:{a.runs.expanduser().resolve()}/nv_unload_r{a.round}_seed{s}"
                         for s in SEEDS]
    out = (a.out_dir.expanduser().resolve() / f"REHEARSAL_{Path(OUT).name}"
           if a.rehearsal and a.out_dir else ROOT / OUT)
    state = wp.git_head()
    bad = problems(a, specs, out, state)
    bad += wp.machine_problems() if not a.rehearsal else []
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    header = {"what": ("REHEARSAL, never trained on: " if a.rehearsal else "")
              + "the next version's place training hand-offs (scripts/make_nv_place_pool.py)",
              "rehearsal": a.rehearsal, "round": a.round, "judge": a.judge, "git": state["commit"],
              "changed_code": state["changed_code"],
              "script_sha256": nv_sets.sha256_file(__file__),
              "base": {"path": nv_sets.ERRORS_POOL,
                       "sha256": nv_sets.sha256_file(ROOT / nv_sets.ERRORS_POOL)}}
    work = a.work or (out.parent / "pool_parts" if a.rehearsal else
                      Path.home() / "scratch" / "nv_place_pool" / f"r{a.round}")
    import torch
    torch.set_num_threads(1)
    n = a.n if a.rehearsal else N_ROLLOUTS
    try:
        pool = build(specs, a.rehearsal, n, 3 * n if a.rehearsal else N_SCRIPTED, header,
                     work.expanduser().resolve(), a.judge)
    except wp.EpisodeCrash as e:
        print(f"CRASHED: {e}\nNothing is lost; the same command tries that episode again")
        return 3
    except ValueError as e:                               # (a part file's, a seed's, a place's)
        print(f"REFUSE: {e}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    wp.write_once(out, json.dumps(pool, indent=1) + "\n")
    print(json.dumps({k: v for k, v in pool.items() if k != "handoffs"}, indent=1))
    print(f"{pool['n']} hand-offs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
