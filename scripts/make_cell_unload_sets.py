"""v4.2: generate the unload skill's evaluation sets (docs/v4_2_targets.md section 4.3), before any
unload training. **Not run yet:** the distribution below is proposed in docs/v4_2_unload_env.md
section 6 and is drawn only after the user approves it (the targets' dated amendment).

Each episode is a full CellUnloadEnv.draw_episode record: InsertionEnv's episode (the tester,
where it stands and its nest, the nest camera's error), where the module sits in its nest, and the
camera's error on the module; plus **its own sensor-noise seed** (`noise_seed`: run it as
env.reset(seed=ep["noise_seed"], options={"episode": ep})). The testers are taken in turn (A, B,
C, A, ...), so each is a third of every set (the drawer's unload is the slowest).

- **The episodes' stream:** np.random.SeedSequence(seed, spawn_key=(SET_SPAWN_KEY,)); the noise
  seeds from SeedSequence(seed, spawn_key=(SET_SPAWN_KEY, NOISE_KEY)). No env.reset(seed=n)
  (training) and no other stream of the project reproduces them.
- **The distribution:** dev and final, the cell's (CellUnloadConfig's defaults); stretch
  (`STRETCH`): the camera at the insertion's stretch (sigma 1.5 mm clipped at 4 mm, 1 deg clipped
  at 3 deg) on the module and on the nest.

Usage (after approval):
  uv run python scripts/make_cell_unload_sets.py --name unload_dev_v1
  uv run python scripts/make_cell_unload_sets.py --name unload_final_v1
  uv run python scripts/make_cell_unload_sets.py --name unload_stretch_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
from polypanda.environments.insertion import STRETCH as INSERTION_STRETCH
from polypanda.environments.insertion import TESTERS

ROOT = Path(__file__).resolve().parents[1]
SET_SPAWN_KEY = 0x91A2       # the unload sets' streams (the place's is 0x91A0, the pick's 0x91A1)
NOISE_KEY = 1                # ... and their episodes' noise seeds
STRETCH = dict(INSERTION_STRETCH)      # camera_xy 1.5 mm, clip 4 mm; camera_yaw 1 deg, clip 3 deg


@dataclass(frozen=True)
class SetSpec:
    seed: int
    n: int
    stretch: bool = False


SETS = {
    "unload_dev_v1": SetSpec(20261260, 200),
    "unload_final_v1": SetSpec(20261261, 300),
    "unload_stretch_v1": SetSpec(20261262, 300, stretch=True),
}


def digest_of(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def config(name: str) -> CellUnloadConfig:
    """The env the set is drawn with: the cell's distribution, or the stretch's (the module's
    and the nest's camera at the insertion's stretch)."""
    cfg = CellUnloadConfig().for_evaluation()
    if SETS[name].stretch:
        v = cfg.variation
        v = replace(v, insertion=replace(v.insertion, **STRETCH), **STRETCH)
        cfg = replace(cfg, variation=v)
    return cfg


def make_set(name: str) -> dict:
    spec = SETS[name]
    cfg = config(name)
    env = CellUnloadEnv(cfg)
    rng = np.random.default_rng(np.random.SeedSequence(spec.seed, spawn_key=(SET_SPAWN_KEY,)))
    noise = np.random.default_rng(np.random.SeedSequence(spec.seed,
                                                         spawn_key=(SET_SPAWN_KEY, NOISE_KEY)))
    seeds = noise.integers(1_000_000_000, 2**31, size=spec.n)
    if len(set(seeds.tolist())) != spec.n:
        raise RuntimeError("two episodes drew the same noise seed")
    episodes = []
    for k in range(spec.n):
        ep = env.draw_episode(rng, TESTERS[k % len(TESTERS)])
        ep["noise_seed"] = int(seeds[k])
        episodes.append(ep)
    env.close()
    return {"name": name, "seed": spec.seed, "spawn_key": SET_SPAWN_KEY, "n": spec.n,
            "stretch": spec.stretch, "variation": asdict(cfg.variation),
            "noise": "each episode's own: env.reset(seed=ep['noise_seed'], "
                     "options={'episode': ep})",
            "digest": digest_of(episodes), "episodes": episodes}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, choices=sorted(SETS))
    p.add_argument("--out-dir", type=Path, default=ROOT / "eval_sets")
    a = p.parse_args()
    out = make_set(a.name)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    path = a.out_dir / f"{a.name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: a set is drawn once")
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    eps = out["episodes"]
    testers = {t: sum(e["tester"] == t for e in eps) for t in TESTERS}
    cam = np.array([np.hypot(*e["seen_err"]["xy"]) for e in eps]) * 1000
    print(f"{path}: {out['n']} episodes, digest {out['digest']}, testers {testers}, camera error "
          f"on the module mean {cam.mean():.2f} mm (max {cam.max():.2f})")


if __name__ == "__main__":
    main()
