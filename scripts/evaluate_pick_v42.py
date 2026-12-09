"""v4.2 the pick skill on its sets: a locked policy (deterministic, binding) or the speed-matched
fair script, each episode from its own start and noise seed, judged by the env (held the right way
round in the carry posture, nothing knocked), then the insertion from each held pick's grasp by
the locked learned insertion and by the frozen search (NOISE_SEED + the episode's index).
docs/v4_2_targets.md section 4.2 and the pick lock there.

The one-shot sets (`cell_pick_final_v1`, `cell_pick_stretch_v1`) run only with --one-shot, and
only:
- at a clean tree (nothing modified, nothing untracked in src/, scripts/, configs/, eval_sets/),
  the pick's lock in configs/cell_locks.yaml;
- a policy only as its lock: the run the lock names for --seed, its final checkpoint's model and
  normalization sha256 prefixes the lock's;
- whole (no --n), and once: an existing output is never overwritten.

- **The script:** the env's speed-matched scripted pick (ScriptedPickPolicy, CellPickConfig with
  fast_scripts) on the set's distribution, exactly as scripts/evaluate_v42_dev_scripts.py ran it
  on the development set.
- **A policy:** its run's final checkpoint in its own run's env (env_config.yaml,
  for_evaluation), which must be the cell's distribution; on the stretch set with the set's
  distribution (make_cell_pick_sets.config); stepped as scripts/evaluate_pick_policy_dev.py did
  on the development set (the same rows on the same episodes).

Pairing the two (K1-K5) is scripts/pick_v42_report.py's. Run from the main checkout (the one
holding runs/: the downstream insertion loads the locked run by its relative path).

  python scripts/evaluate_pick_v42.py cell_pick_final_v1 --one-shot --script --out <json>
  python scripts/evaluate_pick_v42.py cell_pick_final_v1 --one-shot \
      --policy runs/cell_pick_r3_seed0 --seed 0 --out <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_v42_dev_scripts import PICK_KEYS, dump, git_head  # noqa: E402
from make_cell_pick_sets import SETS, config, digest_of  # noqa: E402

ONE_SHOT = ("cell_pick_final_v1", "cell_pick_stretch_v1")
LOCKS = ROOT / "configs" / "cell_locks.yaml"


def load_set(name: str, one_shot: bool) -> dict:
    if name not in SETS:
        raise SystemExit(f"{name}: not a pick set")
    if name in ONE_SHOT and not one_shot:
        raise SystemExit(f"{name} is a one-shot set: run it only after the lock commit "
                         "(--one-shot)")
    data = json.loads((ROOT / "eval_sets" / f"{name}.json").read_text())
    if digest_of(data["episodes"]) != data["digest"] or len(data["episodes"]) != SETS[name].n:
        raise SystemExit(f"{name}: the digest or the size does not match its episodes")
    if data["variation"] != json.loads(json.dumps(asdict(config(name).variation))):
        raise SystemExit(f"{name}: the set's distribution is not make_cell_pick_sets.config's")
    return data


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def tree_problems() -> list[str]:
    """Why the tree is not clean for a one-shot run (empty: clean)."""
    git = ["git", "-C", str(ROOT), "status", "--porcelain"]
    out = subprocess.run(git + ["--untracked-files=no"], capture_output=True, text=True).stdout
    new = subprocess.run(git + ["--", "src", "scripts", "configs", "eval_sets"],
                         capture_output=True, text=True).stdout
    return [line for line in (out + new).splitlines() if line.strip()]


def pick_lock() -> dict:
    locks = yaml.safe_load(LOCKS.read_text())
    if "pick" not in locks:
        raise SystemExit(f"no pick lock in {LOCKS}: the one-shot runs only after the lock commit")
    return locks["pick"]


def lock_problems(run: Path, seed: int | None, lock: dict) -> list[str]:
    """Why `run` is not the pick lock's policy for training seed `seed` (empty: it is)."""
    if seed is None:
        return ["a policy on a one-shot set needs --seed (its lock's training seed)"]
    if seed not in lock["seeds"]:
        return [f"the pick lock has no seed {seed}"]
    path, _, which = lock["run"].format(seed=seed).partition("@")
    out = []
    if which != "final":
        out.append(f"the lock names checkpoint {which!r}; this evaluator runs the final")
    if run.resolve() != (Path.cwd() / path).resolve():
        out.append(f"{run} is not the lock's run {path} (from {Path.cwd()})")
    sha = [sha16(run / "final_model.zip"), sha16(run / "final_vecnormalize.pkl")]
    if sha != [str(h) for h in lock["seeds"][seed]]:
        out.append(f"{run}'s final checkpoint {sha} is not the lock's {lock['seeds'][seed]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--script", action="store_true")
    who.add_argument("--policy", help="the run's directory (its final checkpoint)")
    ap.add_argument("--seed", type=int, help="the policy's training seed (its lock)")
    ap.add_argument("--one-shot", action="store_true",
                    help="allow a one-shot set (final, stretch): only after the lock commit")
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check; "
                                                     "not on a one-shot set)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load_set(a.set, a.one_shot)
    one_shot = a.set in ONE_SHOT
    lock = None
    if one_shot:
        if a.n or Path(a.out).exists():
            raise SystemExit(f"a one-shot set runs whole and once: no --n, no overwriting {a.out}")
        bad = tree_problems()
        if bad:
            raise SystemExit("a one-shot set runs at a clean tree:\n  " + "\n  ".join(bad))
        lock = pick_lock()
        if a.policy:
            bad = lock_problems(Path(a.policy), a.seed, lock)
            if bad:
                raise SystemExit("not the pick lock's policy:\n  " + "\n  ".join(bad))
    import torch
    torch.set_num_threads(1)
    from polypanda.config import from_dict
    from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv, ScriptedPickPolicy
    from polypanda.evaluation.cell_pick import (
        LOCKED_INSERTION,
        Downstream,
        rate,
        run_actor,
        summarize_picks,
    )
    from polypanda.evaluation.insertion import NOISE_SEED
    if not (Path(LOCKED_INSERTION) / "env_config.yaml").exists():
        raise SystemExit(f"{LOCKED_INSERTION} not found from {Path.cwd()}: run this from the main "
                         "checkout (the one holding runs/)")

    if a.script:
        cfg = replace(config(a.set), fast_scripts=True)
        act = ScriptedPickPolicy(cfg)
        actor = {"script": "ScriptedPickPolicy", "fast_scripts": True}
    else:
        from stable_baselines3 import PPO
        run = Path(a.policy)
        model = PPO.load(run / "final_model.zip", device="cpu")
        norm = pickle.load(open(run / "final_vecnormalize.pkl", "rb"))
        mean, var, eps_, clip = (norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon,
                                 norm.clip_obs)

        def act(obs):
            x = np.clip((obs - mean) / np.sqrt(var + eps_), -clip, clip).astype(np.float32)
            return model.predict(x, deterministic=True)[0]

        cfg = from_dict(CellPickConfig,
                        yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
        cell = json.loads(json.dumps(asdict(CellPickConfig().variation)))
        if json.loads(json.dumps(asdict(cfg.variation))) != cell:
            raise SystemExit("the run's env for evaluation is not the cell's distribution")
        if not cfg.fast_scripts:
            raise SystemExit("the run's env does not use the speed-matched scripts")
        cfg = replace(cfg, variation=config(a.set).variation)      # (the stretch's, on it)
        actor = {"policy": str(run), "which": "final", "deterministic": True, "seed": a.seed,
                 "model_sha256": sha16(run / "final_model.zip"),
                 "vecnormalize_sha256": sha16(run / "final_vecnormalize.pkl"),
                 "locked": lock is not None}
    env = CellPickEnv(cfg)
    ds = Downstream(torquescale=cfg.grasp_torquescale)
    rows, t0 = [], time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    for i, ep in enumerate(eps):
        out ={k: v for k, v in run_actor(env, ep, act, seed=ep["noise_seed"]).items()
               if k in PICK_KEYS}
        row = {"i": i, "tester": ep["tester"], "actor": out}
        if out["held"]:
            for w in ("policy", "search"):
                row[f"insert_{w}"] = ds.insert(ep, out["grasp"], w, NOISE_SEED + i)
        rows.append(row)
        print(i, ep["tester"], out["success"], out["failure"], out["time_s"], out["offset_mm"],
              out["peak_force"], row.get("insert_policy", {}).get("success"),
              row.get("insert_search", {}).get("success"), f"{time.time() - t0:.0f}s",
              flush=True)
        if (i + 1) % 25 == 0:
            dump(a.out + ".part", {"rows": rows})

    def down(w: str) -> dict:
        ok = sum(bool(r.get(f"insert_{w}", {}).get("success")) for r in rows)
        return {"n": sum(f"insert_{w}" in r for r in rows), "success": rate(ok, len(rows)),
                "failed_episodes": [r["i"] for r in rows
                                    if not r.get(f"insert_{w}", {}).get("success")]}

    summary = {"set": a.set, "set_digest": data["digest"], "n": len(rows),
               "pick": summarize_picks([r["actor"] for r in rows]),
               "downstream": {"policy": down("policy"), "search": down("search")}}
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": f"the pick on {a.set}", "actor": actor, "git": git_head(),
                 "one_shot": one_shot, "lock": lock,
                 "config": {"fast_scripts": True, "torquescale": cfg.grasp_torquescale,
                            "insertion": ds.run + "@final", "insertion_noise": "NOISE_SEED + i"},
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
