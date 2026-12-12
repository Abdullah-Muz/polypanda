"""v4.2 the unload skill on its ONE-SHOT sets: a locked policy (deterministic, binding) or the
speed-matched script, each episode from its own noise seed, judged by the env's U1 rule (out and
held in the carry posture, no jam, not cocked over 2 deg in the hand, nest force never over 50 N
at any 2 ms step, within the 15 s budget). docs/v4_2_targets.md section 4.3 and the unload lock
there. As scripts/evaluate_pick_v42.py for the pick.

It runs `unload_final_v1` and `unload_stretch_v1` only, and only:
- with --one-shot;
- at a clean tree (nothing modified, nothing untracked in src/, scripts/, configs/, eval_sets/);
- with the unload's lock in configs/cell_locks.yaml, and a policy only as its lock (the run the
  lock names for --seed, its final checkpoint's model and normalization sha256 prefixes the
  lock's);
- on the set as drawn: its episodes' digest its own and the one docs/v4_2_targets.md recorded
  (DIGESTS), its distribution make_cell_unload_sets.config's;
- whole (no --n), and once: an existing output is never overwritten.
The development set is refused: it is scripts/evaluate_unload_policy_dev.py's.

- **The script:** the env's speed-matched scripted unload (ScriptedUnloadPolicy through the env's
  action layer, `env.standin_policy`) in the set's env with fast_scripts, exactly as
  scripts/evaluate_v42_dev_scripts.py ran it on the development set (results/v4/v42_sets/
  unload_dev.json).
- **A policy:** its run's final checkpoint in its own run's env for evaluation (env_config.yaml,
  for_evaluation: no curriculum, no training-only camera or turned starts; its action layer, the
  grip's stillness rule included), which must be the cell's distribution; on the stretch set
  with the set's distribution.
Both through scripts/evaluate_unload_policy_dev.run_rows, the development read's own episode
loop: each row the outcome's measures and the module's place in the hand at the end (the
hand-off, `in_hand_mm`). Pairing (U1-U3, the in-hand report) is scripts/unload_v42_report.py's.

  python scripts/evaluate_unload_v42.py unload_final_v1 --one-shot --script --out <json>
  python scripts/evaluate_unload_v42.py unload_final_v1 --one-shot \\
      --policy runs/cell_unload_r2_seed0 --seed 0 --out <json>

Run from the main checkout (the one holding runs/: the lock names the run by its relative path).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unload_policy_dev import (  # noqa: E402
    IN_HAND_BELIEF,
    actor_summary,
    in_hand_summary,
    load_policy,
    run_rows,
)
from evaluate_v42_dev_scripts import dump, git_head  # noqa: E402
from make_cell_unload_sets import SETS, config, digest_of  # noqa: E402

ONE_SHOT = ("unload_final_v1", "unload_stretch_v1")
# the digests docs/v4_2_targets.md section 4.3 recorded when the sets were drawn (2026-12-01)
DIGESTS = {"unload_final_v1": "105d3ec223ab", "unload_stretch_v1": "95834bbdad81"}
LOCKS = ROOT / "configs" / "cell_locks.yaml"


def load_set(name: str, one_shot: bool, path: Path | None = None) -> dict:
    """A one-shot set, checked: refused without --one-shot, the development set (and any other
    name) refused; its episodes' digest its own and the recorded one, its size and its
    distribution the generator's."""
    if name not in ONE_SHOT:
        raise SystemExit(f"{name}: this evaluator runs the unload's one-shot sets only "
                         f"({', '.join(ONE_SHOT)}); the development set is "
                         "scripts/evaluate_unload_policy_dev.py's")
    if not one_shot:
        raise SystemExit(f"{name} is a one-shot set: run it only after the lock commit "
                         "(--one-shot)")
    data = json.loads((path or ROOT / "eval_sets" / f"{name}.json").read_text())
    if (digest_of(data["episodes"]) != data["digest"] or data["digest"] != DIGESTS[name]
            or len(data["episodes"]) != SETS[name].n):
        raise SystemExit(f"{name}: the digest or the size does not match its episodes and the "
                         "recorded digest")
    if data["variation"] != json.loads(json.dumps(asdict(config(name).variation))):
        raise SystemExit(f"{name}: the set's distribution is not make_cell_unload_sets.config's")
    return data


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def tree_problems() -> list[str]:
    """Why the tree is not clean for a one-shot run (empty: clean)."""
    git = ["git", "-C", str(ROOT), "status", "--porcelain"]
    out = subprocess.run(git + ["--untracked-files=no"], capture_output=True, text=True).stdout
    new = subprocess.run(git + ["--", "src", "scripts", "configs", "eval_sets"],
                         capture_output=True, text=True).stdout
    return sorted({line for line in (out + new).splitlines() if line.strip()})


def unload_lock(path: Path = LOCKS) -> dict:
    locks = yaml.safe_load(Path(path).read_text())
    if "unload" not in locks:
        raise SystemExit(f"no unload lock in {path}: the one-shot runs only after the lock commit")
    return locks["unload"]


def lock_problems(run: Path, seed: int | None, lock: dict) -> list[str]:
    """Why `run` is not the unload lock's policy for training seed `seed` (empty: it is)."""
    if seed is None:
        return ["a policy on a one-shot set needs --seed (its lock's training seed)"]
    if seed not in lock["seeds"]:
        return [f"the unload lock has no seed {seed}"]
    path, _, which = lock["run"].format(seed=seed).partition("@")
    out = []
    if which != "final":
        out.append(f"the lock names checkpoint {which!r}; this evaluator runs the final")
    if run.resolve() != (Path.cwd() / path).resolve():
        out.append(f"{run} is not the lock's run {path} (from {Path.cwd()})")
    try:
        sha = [sha16(run / "final_model.zip"), sha16(run / "final_vecnormalize.pkl")]
    except FileNotFoundError as e:
        return out + [f"{run}: {e.filename} missing"]
    if sha != [str(h) for h in lock["seeds"][seed]]:
        out.append(f"{run}'s final checkpoint {sha} is not the lock's {lock['seeds'][seed]}")
    return out


def preflight(a) -> tuple[dict, dict]:
    """Every refusal before anything is loaded: the set, the run's size and output, the tree,
    the lock and the policy's checkpoint. Returns the set and the lock."""
    data = load_set(a.set, a.one_shot)
    if a.n or Path(a.out).exists():
        raise SystemExit(f"a one-shot set runs whole and once: no --n, no overwriting {a.out}")
    bad = tree_problems()
    if bad:
        raise SystemExit("a one-shot set runs at a clean tree:\n  " + "\n  ".join(bad))
    lock = unload_lock()
    if a.policy:
        bad = lock_problems(Path(a.policy), a.seed, lock)
        if bad:
            raise SystemExit("not the unload lock's policy:\n  " + "\n  ".join(bad))
    return data, lock


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--script", action="store_true")
    who.add_argument("--policy", help="the run's directory (its final checkpoint)")
    ap.add_argument("--seed", type=int, help="the policy's training seed (its lock)")
    ap.add_argument("--one-shot", action="store_true",
                    help="allow a one-shot set (final, stretch): only after the lock commit")
    ap.add_argument("--n", type=int, default=0, help="refused: a one-shot set runs whole")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, lock = preflight(a)
    import torch
    torch.set_num_threads(1)
    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv

    set_cfg = config(a.set)
    if a.script:
        cfg = replace(set_cfg, fast_scripts=True)
        env = CellUnloadEnv(cfg)
        act = env.standin_policy
        actor = {"script": "ScriptedUnloadPolicy (env.standin_policy)", "fast_scripts": True}
    else:
        run = Path(a.policy)
        cfg = from_dict(CellUnloadConfig,
                        yaml.safe_load((run / "env_config.yaml").read_text())).for_evaluation()
        cell = json.loads(json.dumps(asdict(CellUnloadConfig().variation)))
        if json.loads(json.dumps(asdict(cfg.variation))) != cell:
            raise SystemExit("the run's env for evaluation is not the cell's distribution")
        if (not cfg.fast_scripts or cfg.horizon != set_cfg.horizon
                or cfg.grasp_torquescale != set_cfg.grasp_torquescale or cfg.speed_limit is None):
            raise SystemExit("the run's env does not match the script's (fast_scripts, the 15 s "
                             "budget, the torque scale, the speed limits)")
        cfg = replace(cfg, variation=set_cfg.variation)          # (the stretch's, on it)
        env = CellUnloadEnv(cfg)
        act = load_policy(run, "final")
        actor = {"policy": str(run), "which": "final", "deterministic": True, "seed": a.seed,
                 "model_sha256": sha16(run / "final_model.zip"),
                 "vecnormalize_sha256": sha16(run / "final_vecnormalize.pkl"),
                 "env_config_sha256": sha16(run / "env_config.yaml"), "locked": True}
    t0 = time.time()
    rows = run_rows(env, act, data["episodes"], "rows", a.out + ".part")
    env.close()
    summary = {"set": a.set, "set_digest": data["digest"], "n": len(rows),
               "actor": actor_summary(rows, cfg.horizon),
               "in_hand_at_handoff": {"belief": IN_HAND_BELIEF,
                                      "at": "the episode's end (the carry posture, the hand-off)",
                                      "summary": in_hand_summary(rows)}}
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": f"the unload on {a.set}", "actor": actor, "git": git_head(),
                 "one_shot": True, "lock": lock,
                 "config": {"fast_scripts": cfg.fast_scripts, "torquescale": cfg.grasp_torquescale,
                            "horizon": cfg.horizon,
                            "grip_speed": cfg.action.grip_speed},
                 "wall_s": round(time.time() - t0), "summary": summary, "rows": rows})
    Path(a.out + ".part").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
