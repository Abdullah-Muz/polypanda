"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): place v2's round sheet and the
content checks scripts/launch_place_v2.sh runs before it launches anything.

The round sheet (`configs/cell_place_v2_r1.yaml`, filled in from
`configs/cell_place_v2_r1_TEMPLATE.yaml`) holds round 1's values from the pre-registration's
section 3 (`docs/v4_4_preregistration.md` at HEAD; written against the DRAFT at 7c9c485): the
run names and
seeds, the steps, the pool, the C2 clamp, the pilot's gate. A value the readings R1/R2 decide, or
that the draft leaves open, is a placeholder (`"[[AFTER READINGS: ...]]"`, `"[[TO DECIDE: ...]]"`,
`"[[AFTER POOL: ...]]"`): `polypanda.config.refuse_placeholders` refuses the file until every one
is filled, as `load_yaml` refuses any config that still has one.

The checks return the reasons they refuse (empty: none). They read files only: nothing is
trained, evaluated, drawn or built here.

  python -m polypanda.training.place_v2_round prereg - < docs/v4_4_preregistration.md
  python -m polypanda.training.place_v2_round check --repo . [--mode pilot|seeds]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from polypanda.config import from_dict, refuse_placeholders

PREREG = "docs/v4_4_preregistration.md"
PREREG_DRAFT = "docs/v4_4_preregistration_DRAFT.md"
ROUND = 1
ROUND_SHEET = f"configs/cell_place_v2_r{ROUND}.yaml"
ENV = "configs/cell_place_v2.yaml"                    # draft section 3's names
PPO = "configs/cell_place_v2_ppo.yaml"
PILOT = "configs/cell_place_v2_ppo_pilot.yaml"
ROUND2_ENV = "configs/cell_place_r2.yaml"             # what each is "round 2's with one change" of
ROUND2_PPO = "configs/cell_place_ppo_r2.yaml"
ROUND2_PILOT = "configs/cell_place_ppo_r2_pilot.yaml"
POOL = "data/handoff/cell_place_v2_handoffs_train_v1.json"
SEEDS = (0, 1, 2)
PILOT_SEED = 0
PILOT_RESETS = (782000, 782149)                       # draft section 6: the place v2 pilot's
POOL_STREAMS = (790000, 799999)
# v4.2's pools stay v4.2's (draft section 3): never place v2's pool
V42_POOL_NAMES = frozenset({f"cell_place_handoffs_{s}.json" for s in
                            ("train_v1", "train_v2", "dev_v1", "final_v1", "stretch_v1")})
V42_POOL_DIGEST = "2199608dfae5"                      # cell_place_handoffs_train_v2.json's
# the cell's input clamp (the user, 2026-12-12: design (ii)): x as v4.2's, z in the policy's input
# only (control/cell_actors.PlaceClamp.parse; the env's obs_z_clamp_pool, trained in)
C2_AXES = "x+zo"


def pilot_run(seed: int = PILOT_SEED, rnd: int = ROUND) -> str:
    return f"cell_place_v2_r{rnd}_pilot_seed{seed}"


def seed_run(seed: int, rnd: int = ROUND) -> str:
    return f"cell_place_v2_r{rnd}_seed{seed}"


# --- the round sheet -----------------------------------------------------------------------------
@dataclass(frozen=True)
class RoundConfigs:
    env: str
    ppo: str
    pilot: str


@dataclass(frozen=True)
class LowZGate:              # pilot gate item 2
    z_mm: float
    x_mm: float
    min_placed: int
    episodes: int
    reset_seeds: tuple[int, int]
    deterministic: bool


@dataclass(frozen=True)
class CornerProbe:           # pilot gate item 3
    x_mm: float
    z_mm: float
    episodes: int
    reset_seeds: tuple[int, int]
    gates: bool


@dataclass(frozen=True)
class PilotSpec:
    run: str
    seed: int
    steps: int
    round2_gate: str         # item 1: docs/v4_2_place_r2.md section 3, as it is
    low_z: LowZGate
    corner: CornerProbe


@dataclass(frozen=True)
class SeedsSpec:
    seeds: tuple[int, ...]
    runs: tuple[str, ...]
    steps: int


@dataclass(frozen=True)
class PoolSpec:
    path: str
    digest: str              # the hand-offs' digest (make_place_v2_pool.digest_of), 12 hex
    n: int
    seed: int
    offcentre_share: float
    z_range_mm: tuple[float, float]
    x_range_mm: tuple[float, float]
    topup_below_z_mm: float
    topups: int
    pad_correction_mm: float
    offcentre_streams_from: int


@dataclass(frozen=True)
class C2Spec:
    clamp_axes: str          # C2_AXES: x as v4.2's, z in the input only (Zo)
    range_from: str
    zo_z_range_mm: tuple[float, float]   # the pool's belief-z min/max, mm (3 decimals)


@dataclass(frozen=True)
class Resources:
    per_run_gb: float
    reserve_gb: float
    max_trainings: int


@dataclass(frozen=True)
class PlaceV2Round:
    skill: str
    round: int
    preregistration: str
    configs: RoundConfigs
    pilot: PilotSpec
    seeds: SeedsSpec
    pool: PoolSpec
    c2: C2Spec
    resources: Resources


def round_problems(r: PlaceV2Round) -> list[str]:
    """What in a loaded round sheet disagrees with the draft's section 3 (empty: nothing)."""
    bad = []
    if r.skill != "cell_place_v2" or r.round != ROUND:
        bad.append(f"skill/round {r.skill}/{r.round}, not cell_place_v2/{ROUND}")
    if r.preregistration != PREREG:
        bad.append(f"preregistration {r.preregistration}, not {PREREG}")
    if (r.configs.env, r.configs.ppo, r.configs.pilot) != (ENV, PPO, PILOT):
        bad.append(f"configs {dataclasses.astuple(r.configs)}, not {(ENV, PPO, PILOT)}")
    p = r.pilot
    if p.seed != PILOT_SEED or p.run != pilot_run(p.seed):
        bad.append(f"pilot {p.run} seed {p.seed}, not {pilot_run()} seed {PILOT_SEED}")
    if tuple(r.seeds.seeds) != SEEDS or tuple(r.seeds.runs) != tuple(seed_run(s) for s in SEEDS):
        bad.append(f"seeds {r.seeds.seeds} {r.seeds.runs}, not {SEEDS} cell_place_v2_r1_seed*")
    if not isinstance(p.steps, int) or p.steps <= 0 or r.seeds.steps != p.steps:
        bad.append(f"the seeds train the pilot's length: pilot {p.steps}, seeds {r.seeds.steps}")
    for what, (lo, hi), n in (("low-z gate", p.low_z.reset_seeds, p.low_z.episodes),
                              ("corner", p.corner.reset_seeds, p.corner.episodes)):
        if not (PILOT_RESETS[0] <= lo <= hi <= PILOT_RESETS[1]) or hi - lo + 1 != n:
            bad.append(f"{what}: reset seeds {lo}-{hi} for {n} episodes, outside the pilot's "
                       f"{PILOT_RESETS[0]}-{PILOT_RESETS[1]} or not one per episode")
    lo_z, hi_z = p.low_z.reset_seeds
    lo_c, hi_c = p.corner.reset_seeds
    if lo_z <= hi_c and lo_c <= hi_z:
        bad.append("the low-z gate's and the corner's reset seeds overlap")
    if not 0 < p.low_z.min_placed <= p.low_z.episodes:
        bad.append(f"low-z gate {p.low_z.min_placed}/{p.low_z.episodes}")
    if not isinstance(p.corner.gates, bool) or not isinstance(p.low_z.deterministic, bool):
        bad.append("corner.gates and low_z.deterministic are true or false")
    q = r.pool
    if q.path != POOL or Path(q.path).name in V42_POOL_NAMES:
        bad.append(f"pool {q.path}, not {POOL}")
    if not re.fullmatch(r"[0-9a-f]{12}", str(q.digest)) or q.digest == V42_POOL_DIGEST:
        bad.append(f"pool digest {q.digest!r}: 12 hex, and not v4.2's pool's {V42_POOL_DIGEST}")
    if not 0.0 < q.offcentre_share < 1.0:
        bad.append(f"pool off-centre share {q.offcentre_share} not in (0, 1)")
    if not (q.z_range_mm[0] < q.z_range_mm[1] and q.x_range_mm[0] < q.x_range_mm[1]):
        bad.append(f"pool ranges z {q.z_range_mm} x {q.x_range_mm}")
    if not (POOL_STREAMS[0] <= q.seed <= POOL_STREAMS[1]
            and POOL_STREAMS[0] <= q.offcentre_streams_from <= POOL_STREAMS[1]):
        bad.append(f"pool seed {q.seed} / streams {q.offcentre_streams_from} outside "
                   f"{POOL_STREAMS[0]}-{POOL_STREAMS[1]}")
    if not (isinstance(q.n, int) and q.n > 0 and isinstance(q.topups, int) and q.topups >= 0):
        bad.append(f"pool n {q.n}, top-ups {q.topups}")
    if r.c2.clamp_axes != C2_AXES or r.c2.range_from != "pool":
        bad.append(f"C2 clamp {r.c2.clamp_axes!r} from {r.c2.range_from!r}: {C2_AXES!r} (the "
                   "user's design (ii), 2026-12-12), from the pool")
    zr = r.c2.zo_z_range_mm
    if len(zr) != 2 or not zr[0] < zr[1]:
        bad.append(f"C2 Zo z range {zr} mm: (min, max)")
    if r.resources.max_trainings > 2 or r.resources.per_run_gb < 3.5 or r.resources.reserve_gb < 3:
        bad.append(f"resources {dataclasses.astuple(r.resources)}: at most 2 trainings, "
                   "at least 3.5 GB a run and 3 GB kept free")
    bad += pinned_problems(r)
    return bad


# --- section 3's exact values (v44-code5, the final check's S5: the ranges above are not enough) --
# Each as the pre-registration's section 3 states it (docs/v4_4_preregistration.md at 1abbdbc):
# "1,200 hand-offs ... (share 0.5)", "450 rolled out and 150 top-ups", "the builder seeded at
# 790000", "realized -7 to +22 mm along the fingers and +-5 mm along the pads", "150 [top-ups]
# below -2 mm along the fingers", "1M steps" (pilot and seeds), item 2 "at least 95/100 placed,
# z -4 mm and x 0 ... reset seeds 782000-782099, deterministic", "Reported, not gating: the corner
# x -4 / z -3 mm, 50 episodes (782100-782149)", item 1 as round 2's section 3. Not pinned here:
# the pad correction (section 2 lets it be fixed after a failed bias check: the sheet's value is
# the bias check's) and the off-centre streams' start (the text gives the range only); the
# digest and the C2 range come from the built pool.
PINNED_STEPS = 1_000_000
PINNED_ROUND2_GATE = "docs/v4_2_place_r2.md section 3"
PINNED_LOW_Z = LowZGate(z_mm=-4.0, x_mm=0.0, min_placed=95, episodes=100,
                        reset_seeds=(782000, 782099), deterministic=True)
PINNED_CORNER = CornerProbe(x_mm=-4.0, z_mm=-3.0, episodes=50, reset_seeds=(782100, 782149),
                            gates=False)
PINNED_POOL = {"n": 1200, "seed": 790000, "offcentre_share": 0.5, "topups": 150,
               "z_range_mm": (-7.0, 22.0), "x_range_mm": (-5.0, 5.0), "topup_below_z_mm": -2.0}
PINNED_RESOURCES = Resources(per_run_gb=3.5, reserve_gb=3.0, max_trainings=2)


def _same(a, b) -> bool:
    """Equal as section 3 states it: numbers as numbers (1200 == 1200.0), tuples and lists alike;
    a bool is never a number here."""
    if isinstance(b, bool) or isinstance(a, bool):
        return type(a) is type(b) and a == b
    if isinstance(b, (tuple, list)):
        return (isinstance(a, (tuple, list)) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b, strict=True)))
    if isinstance(b, (int, float)):
        return isinstance(a, (int, float)) and float(a) == float(b)
    return a == b


def pinned_problems(r: PlaceV2Round) -> list[str]:
    """Where the sheet's value is not section 3's exact one (empty: none)."""
    bad = []
    p = r.pilot
    if not _same(p.steps, PINNED_STEPS) or not _same(r.seeds.steps, PINNED_STEPS):
        bad.append(f"steps: pilot {p.steps}, seeds {r.seeds.steps}, not section 3's 1M "
                   f"({PINNED_STEPS})")
    if p.round2_gate != PINNED_ROUND2_GATE:
        bad.append(f"pilot.round2_gate {p.round2_gate!r}, not section 3's {PINNED_ROUND2_GATE!r}")
    for what, got, want in (("pilot.low_z", p.low_z, PINNED_LOW_Z),
                            ("pilot.corner", p.corner, PINNED_CORNER)):
        for f in dataclasses.fields(want):
            g, w = getattr(got, f.name), getattr(want, f.name)
            if not _same(g, w):
                bad.append(f"{what}.{f.name} {g!r}, not section 3's {w!r}"
                           + (" (the corner is reported, not gating)"
                              if what == "pilot.corner" and f.name == "gates" else ""))
    for k, w in PINNED_POOL.items():
        g = getattr(r.pool, k)
        if not _same(g, w):
            bad.append(f"pool.{k} {g!r}, not section 3's {w!r}")
    for f in dataclasses.fields(PINNED_RESOURCES):
        g, w = getattr(r.resources, f.name), getattr(PINNED_RESOURCES, f.name)
        if not _same(g, w):
            bad.append(f"resources.{f.name} {g!r}, not section 9's {w!r}")
    return bad


def load_round(path: str | Path) -> PlaceV2Round:
    """The round sheet, or ValueError: a placeholder left, a key unknown or missing, or a value
    the draft's section 3 does not allow."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    refuse_placeholders(data, path)
    try:
        r = from_dict(PlaceV2Round, data)
    except TypeError as e:              # a missing key
        raise ValueError(f"{path}: {e}") from e
    bad = round_problems(r)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return r


# --- the pre-registration ------------------------------------------------------------------------
_MARKERS = ("[[AFTER READINGS", "[[TO DECIDE", "[[FOR THE USER", "[[AFTER POOL")
def prereg_problems(text: str) -> list[str]:
    """Why `text` is not yet the binding pre-registration (section 11): its approval line, the
    one form section 11 names (the literal first line of the file, `Approved by the user on
    YYYY-MM-DD`, above the title and without emphasis; `v44_approval`, which v44_sets reads too:
    v4.2's italic line under the title is refused), no DRAFT or CANDIDATE banner or heading (the
    candidate, v44-candidates 20918fa, is for the user's approval: its banner goes when it is
    approved), no marker left."""
    from polypanda.evaluation.v44_approval import approval_problems
    bad = list(approval_problems(text))
    for i, ln in enumerate(text.splitlines(), 1):
        for word in ("DRAFT", "CANDIDATE"):
            if re.match(rf"^#.*\b{word}\b", ln) or f"**{word}" in ln:
                bad.append(f"line {i}: a {word} heading or banner: {ln.strip()[:80]}")
        for phrase in ("nothing may run against it", "not yet pre-registered"):
            if phrase in ln.lower():
                bad.append(f"line {i}: '{phrase}'")
        for m in _MARKERS:
            if m in ln:
                bad.append(f"line {i}: a marker left: {m}...]]")
    return bad


# --- the configs and the pool --------------------------------------------------------------------
def digest_of(handoffs: list[dict]) -> str:
    """As scripts/make_place_v2_pool.digest_of (and make_cell_place_handoffs.digest_of)."""
    return hashlib.sha256(json.dumps(handoffs, sort_keys=True).encode()).hexdigest()[:12]


def pool_z_range_mm(handoffs: list[dict]) -> tuple[float, float]:
    """The hand-offs' belief-z min and max in mm, 3 decimals (the Zo clamp's range, as
    control/cell_actors.place_clamp_range(pool, 2) reads it in m)."""
    z = [float(h["belief_offset"][2]) for h in handoffs]
    return round(min(z) * 1000, 3), round(max(z) * 1000, 3)


def repo_problems(repo: str | Path, mode: str = "pilot") -> list[str]:
    """Every content check of the round's files under `repo` (empty: all pass): the round sheet;
    the env config = round 2's but the pool and the Zo input clamp (on the pool); the PPO configs
    = round 2's but the env path (the pilot's also its length); their lengths the round sheet's;
    the pool's digest and its belief-z range (the round sheet's c2.zo_z_range_mm)."""
    from polypanda.environments.cell_place import CellPlaceConfig
    from polypanda.training.config import TrainConfig

    root = Path(repo)
    bad: list[str] = []

    def load(what, fn, rel):
        p = root / rel
        if not p.exists():
            bad.append(f"no {rel}" + (" (only its _TEMPLATE)" if
                                      p.with_name(p.stem + "_TEMPLATE.yaml").exists() else ""))
            return None
        try:
            return fn(p)
        except (ValueError, TypeError) as e:
            bad.append(f"{what} {rel} does not load: {e}")
            return None

    r = load("round sheet", load_round, ROUND_SHEET)
    env = load("env config", CellPlaceConfig.from_yaml, ENV)
    ppo = load("PPO config", TrainConfig.from_yaml, PPO)
    pilot = load("pilot config", TrainConfig.from_yaml, PILOT)
    env2 = load("round 2's env", CellPlaceConfig.from_yaml, ROUND2_ENV)
    ppo2 = load("round 2's PPO", TrainConfig.from_yaml, ROUND2_PPO)
    pilot2 = load("round 2's pilot", TrainConfig.from_yaml, ROUND2_PILOT)
    if env is not None:
        if env.variation.handoff_pool != POOL:
            bad.append(f"{ENV}: handoff_pool {env.variation.handoff_pool}, not {POOL}")
        if env.obs_z_clamp_pool != POOL:
            bad.append(f"{ENV}: obs_z_clamp_pool {env.obs_z_clamp_pool}, not {POOL} (the Zo "
                       "input clamp, trained in)")
        if env2 is not None and replace(env, obs_z_clamp_pool=env2.obs_z_clamp_pool,
                                        variation=replace(env.variation,
                                                          handoff_pool=env2.variation.handoff_pool)
                                        ) != env2:
            bad.append(f"{ENV} differs from {ROUND2_ENV} in more than the pool and the Zo clamp")
    for rel, t, t2, steps in ((PPO, ppo, ppo2, r and r.seeds.steps),
                              (PILOT, pilot, pilot2, r and r.pilot.steps)):
        if t is None:
            continue
        if t.env_config != ENV:
            bad.append(f"{rel}: env_config {t.env_config}, not {ENV}")
        if steps is not None and t.total_timesteps != steps:
            bad.append(f"{rel}: {t.total_timesteps} steps, the round sheet's {steps}")
        if t2 is not None:
            same = replace(t, env_config=t2.env_config)
            if rel == PILOT:     # its length is the round sheet's (draft section 3: 1M)
                same = replace(same, total_timesteps=t2.total_timesteps)
            if same != t2:
                base = ROUND2_PILOT if rel == PILOT else ROUND2_PPO
                bad.append(f"{rel} differs from {base} in more than the env path"
                           + (" and its length" if rel == PILOT else ""))
    pool = root / POOL
    if not pool.exists():
        bad.append(f"no pool {POOL} (built and its digest committed before the pilot)")
    else:
        try:
            data = json.loads(pool.read_text())
            d = digest_of(data["handoffs"])
        except (ValueError, KeyError, TypeError) as e:
            bad.append(f"pool {POOL} does not read: {e}")
        else:
            if d == V42_POOL_DIGEST:
                bad.append(f"pool {POOL} is v4.2's pool (digest {d})")
            if data.get("digest") != d:
                bad.append(f"pool {POOL}: its recorded digest {data.get('digest')} is not its "
                           f"hand-offs' {d}")
            if r is not None and r.pool.digest != d:
                bad.append(f"pool {POOL}: digest {d}, the round sheet's {r.pool.digest}")
            if r is not None:
                try:
                    zr = pool_z_range_mm(data["handoffs"])
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    bad.append(f"pool {POOL}: no belief z to read the Zo range from ({e})")
                else:
                    if zr != tuple(float(v) for v in r.c2.zo_z_range_mm):
                        bad.append(f"pool {POOL}: belief z {zr[0]} to {zr[1]} mm, the round "
                                   f"sheet's c2.zo_z_range_mm {list(r.c2.zo_z_range_mm)}")
    if mode not in ("pilot", "seeds"):
        bad.append(f"mode {mode}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prereg", help="check a pre-registration's text (a path, or - for stdin)")
    pr.add_argument("path")
    ck = sub.add_parser("check", help="check the round's configs and pool under --repo")
    ck.add_argument("--repo", default=".")
    ck.add_argument("--mode", default="pilot", choices=("pilot", "seeds"))
    a = ap.parse_args(argv)
    if a.cmd == "prereg":
        text = sys.stdin.read() if a.path == "-" else Path(a.path).read_text()
        bad = prereg_problems(text)
        what = "the pre-registration's text"
    else:
        bad = repo_problems(a.repo, a.mode)
        what = f"round {ROUND}'s sheet, configs and pool"
    for b in bad:
        print(f"REFUSE: {b}")
    if not bad:
        print(f"ok: {what}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
