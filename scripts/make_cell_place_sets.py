"""v4.2: generate the place skill's evaluation sets (docs/v4_2_targets.md section 4.1), before any
place training.

Each episode is a full CellPlaceEnv.draw_episode record (the target: the PASS or REWORK pocket or
the FAIL bin; the tray's fill, each neighbour's place in its pocket and the tray's pose error; the
hand-off, copied in, so the episode replays with env.reset(options={"episode": ep}) without the
pool) plus **its own sensor-noise seed** (`noise_seed`: run it as
env.reset(seed=ep["noise_seed"], options={"episode": ep}); the pocket's camera estimate, the
sensors' noise, the scripted place's retry grip and tray camera all draw from that stream).

- **Targets, stratified:** the 13 targets (8 PASS pockets, 4 REWORK pockets, the FAIL bin) in
  turn, `per` rounds: dev and stretch 24 per target (312), final 48 per target (624).
- **The episodes' stream:** np.random.SeedSequence(seed, spawn_key=(SET_SPAWN_KEY,)); the noise
  seeds from SeedSequence(seed, spawn_key=(SET_SPAWN_KEY, NOISE_KEY)). No env.reset(seed=n)
  (training) and no other stream of the project reproduces them.
- **The hand-offs:** each set draws from its **own** pool of the cell's real hand-offs, made by
  scripts/make_cell_place_handoffs.py `--fast` from its own unload stream [seed, i, k]: the
  speed-matched scripted unload and presentation, as the fair cell runs them (the place's
  upstream; speed limits on, realistic sensing, torque scale 5). dev 300 from seed 20261221,
  final 600 from 20261222, stretch 300 from 20261223. Training uses its own pool (seed 20261220),
  so no evaluation episode starts from a hand-off the policy trained from.
- **The distribution:** dev and final, the training distribution (CellPlaceConfig's defaults);
  stretch (`STRETCH`): the camera on the pocket at sigma 1.5 mm clipped at 4 mm, 1 deg clipped at
  3 deg; the tray's pose +-4 mm and +-2 deg; every other pocket of the target tray filled.

Usage (the three sets, once their hand-off pools exist):
  uv run python scripts/make_cell_place_sets.py --name place_dev_v1
  uv run python scripts/make_cell_place_sets.py --name place_final_v1
  uv run python scripts/make_cell_place_sets.py --name place_stretch_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv

ROOT = Path(__file__).resolve().parents[1]
SET_SPAWN_KEY = 0x91A0       # the place sets' streams (docs/v4_2_place_env.md section 6)
NOISE_KEY = 1                # ... and their episodes' noise seeds
TRAIN_HANDOFF_SEED = 20261220
TARGETS = ([("pass_tray", k) for k in range(8)] + [("rework_tray", k) for k in range(4)]
           + [("fail_bin", None)])
# the stretch set's distribution (docs/v4_2_targets.md 4.1): the camera at the insertion's
# stretch, the tray's pose doubled, every pocket of the target tray other than the target filled
STRETCH = {"camera_xy": 0.0015, "camera_xy_clip": 0.004, "camera_yaw": 1.0,
           "camera_yaw_clip": 3.0, "tray_offset": 0.004, "tray_turn": 2.0,
           "fill_cell": 0.0, "fill_each": 1.0}


@dataclass(frozen=True)
class SetSpec:
    seed: int
    per: int                  # episodes per target (13 targets)
    handoff_seed: int
    handoff_n: int
    stretch: bool = False

    @property
    def n(self) -> int:
        return self.per * len(TARGETS)


SETS = {
    "place_dev_v1": SetSpec(20261230, 24, 20261221, 300),
    "place_final_v1": SetSpec(20261231, 48, 20261222, 600),
    "place_stretch_v1": SetSpec(20261232, 24, 20261223, 300, stretch=True),
}


def handoff_path(name: str) -> Path:
    """The set's own hand-off pool: data/handoff/cell_place_handoffs_{dev,final,stretch}_v1.json."""
    kind = name.split("_")[1]
    return ROOT / "data" / "handoff" / f"cell_place_handoffs_{kind}_v1.json"


def digest_of(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def check_pool(name: str) -> dict:
    """The set's pool as the targets fix it: its own seed and size, the speed-matched upstream,
    an intact digest; returns its header."""
    spec, path = SETS[name], handoff_path(name)
    pool = json.loads(path.read_text())
    hs = pool["handoffs"]
    if pool["seed"] != spec.handoff_seed or pool["seed"] == TRAIN_HANDOFF_SEED:
        raise ValueError(f"{path.name}: seed {pool['seed']}, the targets say {spec.handoff_seed}")
    if pool["start"] != 0 or pool["n"] != spec.handoff_n:
        raise ValueError(f"{path.name}: {pool['n']} from {pool['start']}, the targets say "
                         f"{spec.handoff_n} from 0")
    if not pool.get("fast"):
        raise ValueError(f"{path.name} is not from the speed-matched unload (--fast)")
    if digest_of(hs) != pool["digest"]:
        raise ValueError(f"{path.name}: the digest does not match its hand-offs")
    return {"file": str(path.relative_to(ROOT)), "seed": pool["seed"], "n": pool["n"],
            "kept": len(hs), "skipped": pool["skipped"], "digest": pool["digest"],
            "how": pool["how"]}


def config(name: str) -> CellPlaceConfig:
    """The env the set is drawn with: the defaults (the training distribution), the set's own
    hand-off pool, and the stretch's changes."""
    cfg = CellPlaceConfig()
    v = replace(cfg.variation, handoff_pool=str(handoff_path(name).relative_to(ROOT)))
    if SETS[name].stretch:
        v = replace(v, **STRETCH)
    return replace(cfg, variation=v)


# Training-only fields added to PlaceVariationConfig after the sets were drawn: a set never draws
# with them (CellPlaceConfig's default and for_evaluation leave them off), so its recorded
# distribution leaves them out, as the sets were written.
TRAINING_ONLY = ("bin_flip_share",)     # place round 2 (docs/v4_2_place_r2.md section 2)


def set_variation(cfg: CellPlaceConfig) -> dict:
    v = asdict(cfg.variation)
    for k in TRAINING_ONLY:
        if v.pop(k) is not None:
            raise ValueError(f"a set is drawn without the training-only {k}")
    return v


def make_set(name: str) -> dict:
    spec = SETS[name]
    pool = check_pool(name)
    cfg = config(name)
    env = CellPlaceEnv(cfg)
    rng = np.random.default_rng(np.random.SeedSequence(spec.seed, spawn_key=(SET_SPAWN_KEY,)))
    noise = np.random.default_rng(np.random.SeedSequence(spec.seed,
                                                         spawn_key=(SET_SPAWN_KEY, NOISE_KEY)))
    seeds = noise.integers(1_000_000_000, 2**31, size=spec.n)
    if len(set(seeds.tolist())) != spec.n:
        raise RuntimeError("two episodes drew the same noise seed")
    episodes = []
    for r in range(spec.per):
        for k, (where, pocket) in enumerate(TARGETS):
            ep = env.draw_episode(rng, where, pocket)
            ep["noise_seed"] = int(seeds[r * len(TARGETS) + k])
            episodes.append(ep)
    env.close()
    return {"name": name, "seed": spec.seed, "spawn_key": SET_SPAWN_KEY, "n": spec.n,
            "per_target": spec.per, "stretch": spec.stretch,
            "variation": set_variation(cfg), "handoffs": pool,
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
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    eps = out["episodes"]
    where = {t: sum(e["target"]["where"] == t for e in eps)
             for t in ("pass_tray", "rework_tray", "fail_bin")}
    used = len({e["handoff"]["i"] for e in eps})
    nb = [len(e["neighbours"]) for e in eps if e["target"]["where"] != "fail_bin"]
    print(f"{path}: {out['n']} episodes, digest {out['digest']}, targets {where}, hand-offs "
          f"{used} of {out['handoffs']['kept']} used (pool {out['handoffs']['digest']}), "
          f"neighbours per tray episode mean {np.mean(nb):.2f}")


if __name__ == "__main__":
    main()
