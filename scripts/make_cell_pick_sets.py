"""v4.2: generate the pick skill's evaluation sets (docs/v4_2_targets.md section 4.2), before any
pick training.

Each episode is a full CellPickEnv.draw_episode record: InsertionEnv's episode (the tester the
module is for, where it stands and its nest, the nest camera's error, the module's placement on
the belt), so that each pick episode is also its downstream insertion's episode
(evaluation/cell_pick.insertion_episode), then the camera's error on the module on the belt, and
whether it is unreadable and how it is turned on the belt; plus **its own sensor-noise seed**
(`noise_seed`: run it as env.reset(seed=ep["noise_seed"], options={"episode": ep})). The
downstream insertion keeps its own convention (evaluation/insertion.NOISE_SEED + the episode's
index, as docs/v4_2_targets.md 4.2 says).

- **The episodes' stream:** np.random.SeedSequence(seed, spawn_key=(SET_SPAWN_KEY,)); the noise
  seeds from SeedSequence(seed, spawn_key=(SET_SPAWN_KEY, NOISE_KEY)). No env.reset(seed=n)
  (training) and no other stream of the project reproduces them.
- **The distribution:** dev and final, the cell's (CellPickConfig's defaults: every module keyed,
  rib leading, the belt +-3 mm / +-5 deg, the camera sigma 0.8 mm clipped at 3 mm, 0.5 deg clipped
  at 2 deg); stretch (`STRETCH`): the camera on the module at sigma 1.5 mm clipped at 4 mm, 1 deg
  clipped at 3 deg; the belt +-5 mm / +-10 deg; any quarter turn of the module on the belt; 10 %
  unreadable (each module drawn unreadable with probability 0.1).

Usage:
  uv run python scripts/make_cell_pick_sets.py --name cell_pick_dev_v1
  uv run python scripts/make_cell_pick_sets.py --name cell_pick_final_v1
  uv run python scripts/make_cell_pick_sets.py --name cell_pick_stretch_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv

ROOT = Path(__file__).resolve().parents[1]
SET_SPAWN_KEY = 0x91A1       # the pick sets' streams (the place sets' is 0x91A0)
NOISE_KEY = 1                # ... and their episodes' noise seeds
# the stretch set (docs/v4_2_targets.md 4.2): the camera on the module at the insertion's stretch
STRETCH = {"camera_xy": 0.0015, "camera_xy_clip": 0.004, "camera_yaw": 1.0,
           "camera_yaw_clip": 3.0, "rib_turns": (0, 1, 2, 3), "unreadable": 0.1}
STRETCH_BELT = {"pick_lateral": 0.005, "pick_yaw": 10.0}      # the belt +-5 mm / +-10 deg


@dataclass(frozen=True)
class SetSpec:
    seed: int
    n: int
    stretch: bool = False


SETS = {
    "cell_pick_dev_v1": SetSpec(20261250, 200),
    "cell_pick_final_v1": SetSpec(20261251, 300),
    "cell_pick_stretch_v1": SetSpec(20261252, 300, stretch=True),
}


def digest_of(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def config(name: str) -> CellPickConfig:
    """The env the set is drawn with: the cell's distribution, or the stretch's."""
    cfg = CellPickConfig()
    if SETS[name].stretch:
        v = cfg.variation
        v = replace(v, insertion=replace(v.insertion, **STRETCH_BELT), **STRETCH)
        cfg = replace(cfg, variation=v)
    return cfg


def make_set(name: str) -> dict:
    spec = SETS[name]
    cfg = config(name)
    env = CellPickEnv(cfg)
    rng = np.random.default_rng(np.random.SeedSequence(spec.seed, spawn_key=(SET_SPAWN_KEY,)))
    noise = np.random.default_rng(np.random.SeedSequence(spec.seed,
                                                         spawn_key=(SET_SPAWN_KEY, NOISE_KEY)))
    seeds = noise.integers(1_000_000_000, 2**31, size=spec.n)
    if len(set(seeds.tolist())) != spec.n:
        raise RuntimeError("two episodes drew the same noise seed")
    episodes = []
    for k in range(spec.n):
        ep = env.draw_episode(rng)
        ep["noise_seed"] = int(seeds[k])
        episodes.append(ep)
    env.close()
    return {"name": name, "seed": spec.seed, "spawn_key": SET_SPAWN_KEY, "n": spec.n,
            "stretch": spec.stretch, "variation": asdict(cfg.variation),
            "noise": "each episode's own: env.reset(seed=ep['noise_seed'], "
                     "options={'episode': ep}); the downstream insertion NOISE_SEED + index",
            "digest": digest_of(episodes), "episodes": episodes}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, choices=sorted(SETS))
    p.add_argument("--out-dir", type=Path, default=ROOT / "eval_sets")
    a = p.parse_args()
    out = make_set(a.name)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    path = a.out_dir / f"{a.name}.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    eps = out["episodes"]
    testers = {t: sum(e["tester"] == t for e in eps) for t in sorted({e["tester"] for e in eps})}
    cam = np.array([np.hypot(*e["seen_err"]["xy"]) for e in eps]) * 1000
    turns = {t: sum(e["rib_turn"] == t for e in eps) for t in sorted({e["rib_turn"] for e in eps})}
    print(f"{path}: {out['n']} episodes, digest {out['digest']}, testers {testers}, camera error "
          f"mean {cam.mean():.2f} mm (max {cam.max():.2f}), unreadable "
          f"{sum(e['unreadable'] for e in eps)}, quarter turns {turns}")


if __name__ == "__main__":
    main()
