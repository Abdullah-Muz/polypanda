"""v4.2: generate the presentation skill's evaluation sets (docs/v4_2_targets.md section 4.4),
before any presentation training. **Not run on the sets' seeds:** the distribution below is
proposed in docs/v4_2_present_env.md section 9 and is drawn only after the user approves it (the
targets' dated amendment); until then `APPROVED` is False and the script refuses to draw a set
(`--preview` draws a set-like stream from any other seed, never written to eval_sets/).

Each episode is a full CellPresentEnv.draw_episode record: **its own hand-off** (the k-th entry
of the set's own hand-off pool, in order: every episode a different module, none from the
training pool), the stretch's widened place in the hand (zero outside the stretch), and **its own
imaging-noise seed** (`noise_seed`: run it as env.reset(seed=ep["noise_seed"],
options={"episode": ep}); the vision camera's exposure gain and pixel noise,
perception/inspection.NOISE, are drawn from it at the image).

- **The hand-off pools:** one per set, made before the set by scripts/make_cell_present_handoffs.py
  from an unload stream of its own (`POOLS`: seeds 20261273, 20261274, 20261275), with the
  speed-matched scripted unload, the fair cell's upstream (as the training pool, seed 20261220,
  and the place's pools); each set takes its pool's first n hand-offs in order.
- **The episodes' stream:** np.random.SeedSequence(seed, spawn_key=(SET_SPAWN_KEY,)) (the
  stretch's widening); the noise seeds from SeedSequence(seed, spawn_key=(SET_SPAWN_KEY,
  NOISE_KEY)). No env.reset(seed=n) (training) and no other stream of the project reproduces
  them.
- **The distribution:** dev and final, the cell's (CellPresentConfig's defaults, judged as
  evaluated: the rendered rule and the premise); stretch (`STRETCH`): the module's place in the
  hand widened, shifted up to 4 mm along the pads and in height and tilted up to 2 deg about the
  fingers' closing axis (uniform), the cell's belief moving with it.

Usage (after approval, and after the pools exist):
  uv run python scripts/make_cell_present_handoffs.py --seed 20261273 --n 100 \\
      --out data/handoff/cell_present_handoffs_dev_v1.json        (likewise final, stretch)
  uv run python scripts/make_cell_present_sets.py --name present_dev_v1
  uv run python scripts/make_cell_present_sets.py --name present_final_v1
  uv run python scripts/make_cell_present_sets.py --name present_stretch_v1
  uv run python scripts/make_cell_present_sets.py --preview 20261278 --n 100 [--stretch] \\
      [--pool data/handoff/cell_present_handoffs_train_v1.json --pool-start 300] --out <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from polypanda.environments.cell_present import (
    DEFAULT_POOL,
    STRETCH,
    CellPresentConfig,
    CellPresentEnv,
    load_handoffs,
)

ROOT = Path(__file__).resolve().parents[1]
APPROVED = False             # set True only in the commit that records the user's approval
SET_SPAWN_KEY = 0x91A3       # the presentation sets' streams (place 0x91A0, pick 0x91A1,
#                              unload 0x91A2)
NOISE_KEY = 1                # ... and their episodes' imaging-noise seeds
TRAINING_POOL_SEED = 20261220


@dataclass(frozen=True)
class SetSpec:
    seed: int
    n: int
    pool: str                # the set's own hand-off pool (repository-relative)
    pool_seed: int           # its unload stream's seed
    stretch: bool = False


SETS = {
    "present_dev_v1": SetSpec(20261270, 100, "data/handoff/cell_present_handoffs_dev_v1.json",
                              20261273),
    "present_final_v1": SetSpec(20261271, 300,
                                "data/handoff/cell_present_handoffs_final_v1.json", 20261274),
    "present_stretch_v1": SetSpec(20261272, 300,
                                  "data/handoff/cell_present_handoffs_stretch_v1.json", 20261275,
                                  stretch=True),
}
SET_SEEDS = {s.seed for s in SETS.values()} | {s.pool_seed for s in SETS.values()}


def digest_of(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def config(stretch: bool, pool: str = DEFAULT_POOL) -> CellPresentConfig:
    """The env a set is drawn (and evaluated) with: the cell's distribution as evaluated (the
    rendered rule), or the stretch's widened place in the hand."""
    cfg = CellPresentConfig().for_evaluation()
    v = replace(cfg.variation, handoff_pool=pool)
    if stretch:
        v = replace(v, **STRETCH)
    return replace(cfg, variation=v)


def draw(seed: int, n: int, handoffs: list[dict], stretch: bool) -> tuple[CellPresentConfig,
                                                                           list[dict]]:
    """n episodes from stream `seed`, the k-th on hand-off k of `handoffs` (in order)."""
    if len(handoffs) < n:
        raise ValueError(f"the pool has {len(handoffs)} hand-offs, the set needs {n}")
    cfg = config(stretch)
    env = CellPresentEnv(cfg)
    try:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(SET_SPAWN_KEY,)))
        noise = np.random.default_rng(np.random.SeedSequence(seed,
                                                             spawn_key=(SET_SPAWN_KEY, NOISE_KEY)))
        seeds = noise.integers(1_000_000_000, 2**31, size=n)
        if len(set(seeds.tolist())) != n:
            raise RuntimeError("two episodes drew the same noise seed")
        episodes = []
        for k in range(n):
            ep = env.draw_episode(rng, handoff=handoffs[k])
            ep["noise_seed"] = int(seeds[k])
            episodes.append(ep)
    finally:
        env.line.close()
    return cfg, episodes


def load_pool(spec: SetSpec) -> list[dict]:
    """The set's own pool, checked: made from its own unload stream, never the training pool."""
    p = ROOT / spec.pool
    if not p.exists():
        raise SystemExit(f"{p} does not exist: make the set's hand-off pool first "
                         "(scripts/make_cell_present_handoffs.py)")
    head = json.loads(p.read_text())
    if head.get("seed") != spec.pool_seed or spec.pool_seed == TRAINING_POOL_SEED:
        raise SystemExit(f"{p}: made from seed {head.get('seed')}, the set needs {spec.pool_seed}")
    if head.get("start", 0) != 0 or digest_of(head["handoffs"]) != head.get("digest"):
        raise SystemExit(f"{p}: not a whole pool from its stream's start, or not its digest")
    return head["handoffs"]


def make_set(name: str, handoffs: list[dict] | None = None) -> dict:
    spec = SETS[name]
    if handoffs is None:
        handoffs = load_pool(spec)
    cfg, episodes = draw(spec.seed, spec.n, handoffs, spec.stretch)
    # (the env that drew them loaded the training pool, unused: the hand-offs are the set's own)
    variation = asdict(replace(cfg.variation, handoff_pool=spec.pool))
    return {"name": name, "seed": spec.seed, "spawn_key": SET_SPAWN_KEY, "n": spec.n,
            "stretch": spec.stretch, "variation": variation,
            "pool": {"path": spec.pool, "seed": spec.pool_seed,
                     "digest": digest_of(handoffs), "used": spec.n},
            "noise": "each episode's own: env.reset(seed=ep['noise_seed'], "
                     "options={'episode': ep})",
            "digest": digest_of(episodes), "episodes": episodes}


def preview(seed: int, n: int, stretch: bool, pool: str, start: int) -> dict:
    """A set-like stream (never an evaluation set): `n` episodes drawn as a set is, from a seed
    that is not a set's, on hand-offs `start`.. of `pool` (by default the training pool)."""
    if seed in SET_SEEDS:
        raise SystemExit(f"{seed} is an evaluation set's seed: not for a preview")
    handoffs = load_handoffs(pool)[start:start + n]
    cfg, episodes = draw(seed, n, handoffs, stretch)
    return {"preview": True, "seed": seed, "spawn_key": SET_SPAWN_KEY, "n": n,
            "stretch": stretch, "variation": asdict(cfg.variation), "pool_start": start,
            "digest": digest_of(episodes), "episodes": episodes}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", choices=sorted(SETS))
    p.add_argument("--out-dir", type=Path, default=ROOT / "eval_sets")
    p.add_argument("--preview", type=int, metavar="SEED",
                   help="draw a set-like stream from this (non-set) seed instead")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--stretch", action="store_true")
    p.add_argument("--pool", default=DEFAULT_POOL)
    p.add_argument("--pool-start", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.preview is not None:
        if a.out is None:
            p.error("--preview needs --out")
        out = preview(a.preview, a.n, a.stretch, a.pool, a.pool_start)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, sort_keys=True))
        print(f"{a.out}: preview, {out['n']} episodes, digest {out['digest']}")
        return
    if a.name is None:
        p.error("--name or --preview is needed")
    if not APPROVED:
        raise SystemExit("the presentation sets' distribution is not approved yet "
                         "(docs/v4_2_present_env.md section 9): nothing drawn")
    path = a.out_dir / f"{a.name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: a set is drawn once")
    out = make_set(a.name)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    eps = out["episodes"]
    testers = {t: sum(e["handoff"]["tester"] == t for e in eps) for t in ("TA", "TB", "TC")}
    print(f"{path}: {out['n']} episodes, digest {out['digest']}, testers {testers}")


if __name__ == "__main__":
    main()
