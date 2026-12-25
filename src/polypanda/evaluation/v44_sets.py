"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 6 is the spec): the
v4.4 evaluation sets drawn deterministically on **named spawn keys** under each set's seed.

The pre-registration names each set, its size and its set seed (section 6's table); this module
reads them from the document itself (`prereg_specs`) and refuses to draw a set whose size or seed
there differs from the code's (`SETS`). Each set's streams are named ("<set>/<stream>", e.g.
"chain_final_v1/unload") and turned into a spawn key (`spawn_key`): episode i of a stream draws
from `np.random.SeedSequence(set_seed, spawn_key=(*spawn_key(name), i))`, its own stream, so no
episode's draws depend on another's (or on a hand-off pool's size). The noise seeds of a set come
from its own named "noise" streams, one per kind.

Collisions (section 6: "no two streams of any set, the pool or a probe collide"):
- every (set seed, spawn key) pair of every set is distinct (`stream_table`, `key_collisions`);
- every set's streams carry a non-empty spawn key, so none is the stream of a bare integer seed
  (the pool's 790000-799999 and every probe's reset seeds are bare seeds: `env.reset(seed=n)`);
- every noise seed lies in [1e9, 2**31) (never a reserved reset seed, all < 1e6 or the set seeds
  2026xxxx), unique within its set and across the sets already drawn (`noise_collisions`);
- (v44-tools10) the table lists the streams a tool derives without the set file recording them
  (`DERIVED_STREAMS`: the one-shot unload sets' `noise_present`, section 6 and section 16 S5);
  the scripted hand-off streams' derived builder seeds (`handoff_seeds`) are distinct, in
  [1e9, 2**31), and no noise seed of any set, and no two sets' noise seeds coincide, all computed
  before any draw (`handoff_collisions`).

The drawing (`draw_unload_set`, `draw_place_set`, `draw_chain_set`) is refused while the
pre-registration carries a DRAFT or CANDIDATE banner or lacks its approval line
(`prereg_problems`, scripts/launch_place_v2.sh's rule), unless it is a **rehearsal**: then the
set seed is a throwaway seed the caller gives (refused if v44_seeds reserves it or if it is any
set seed of section 6), the set's name is prefixed "REHEARSAL_", and the header says so; no
rehearsal set is ever the set (v44_gates refuses its name).

The off-centre sets (`draw_offcentre_set`, section 6) are assembled from two inputs made with
physics beforehand: the set's roll-outs (scripts/make_place_v2_offcentre.py set-rollouts: pilot
2 on the set's named stream "<set>/rollouts", the skip rule, each kept roll-out's capture verdict)
and the grid's base hand-offs (the set's own scripted hand-off stream "<set>/grid":
scripts/make_cell_place_handoffs.py --fast --seed <derived_seed(seed, "<set>/grid")>). The place
episodes are drawn with the 13 targets in turn on "<set>/episodes" (section 6 names no stream for
them: this one is the code's, as every place set's), their noise seeds on "<set>/noise"; episodes
0 to 3n/4 - 1 take the roll-outs in their stream order, the rest the grid (grid episode k = base
hand-off k, moved to cell k mod 15 in the TCP frame, model I, the pad correction)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from polypanda.evaluation import v44_seeds

ROOT = Path(__file__).resolve().parents[3]
PREREG = "docs/v4_4_preregistration.md"
V44_KEY = 0x4444                     # the first element of every v4.4 set's spawn key
NOISE_LOW, NOISE_HIGH = 1_000_000_000, 2**31
REHEARSAL = "REHEARSAL_"
TESTERS = ("TA", "TB", "TC")         # environments/insertion.TESTERS (checked in the tests)


@dataclass(frozen=True)
class SetSpec:
    name: str
    n: int
    seed: int
    kind: str                        # "unload", "place", "offcentre", "chain"
    stretch: bool = False
    present: bool = False            # an unload set whose episodes carry a presentation seed


# Section 6's table, as the code reads it (checked against the document by `spec_problems`).
# unload_dev_v2: "each episode also carries its own presentation noise seed on a named spawn key
# (for the replay's presentation, section 4 (b))": the stream "<set>/noise_present"; the other
# unload sets carry none (section 6 asks it of the dev set only).
SETS = {s.name: s for s in (
    SetSpec("unload_dev_v2", 200, 20261290, "unload", present=True),
    SetSpec("unload_final_v2", 300, 20261291, "unload"),
    SetSpec("unload_stretch_v2", 300, 20261292, "unload", stretch=True),
    SetSpec("place_dev_v2", 312, 20261293, "place"),
    SetSpec("place_final_v2", 624, 20261294, "place"),
    SetSpec("place_stretch_v2", 312, 20261295, "place", stretch=True),
    SetSpec("place_offcentre_dev_v1", 312, 20261296, "offcentre"),
    SetSpec("place_offcentre_final_v1", 624, 20261297, "offcentre"),
    SetSpec("chain_final_v1", 1200, 20261298, "chain"),
)}
RESERVE_SEED = 20261299              # section 6: "(reserve) ... unused"

# each kind's named streams (the episodes' draws, then one per kind of noise seed)
STREAMS = {
    "unload": ("episodes", "noise"),
    "place": ("episodes", "noise", "handoffs"),
    "offcentre": ("rollouts", "grid", "episodes", "noise"),
    "chain": ("unload", "place", "noise_unload", "noise_present", "noise_place"),
}

# section 6, the off-centre sets' grid quarter: realized z first, then x (mm, bias corrected)
GRID_Z_MM = (-6.0, -4.0, -2.0, 0.0, 8.0)
GRID_X_MM = (-4.0, 0.0, 4.0)


# --- names, keys, streams -------------------------------------------------------------------------
def spawn_key(stream: str) -> tuple[int, int]:
    """A named stream's spawn key: (V44_KEY, the first 4 bytes of sha256(name), as an int)."""
    return (V44_KEY, int.from_bytes(hashlib.sha256(stream.encode()).digest()[:4], "big"))


def stream_names(spec: SetSpec) -> list[str]:
    """The named streams the set file records (its header's `streams`)."""
    extra = ("noise_present",) if spec.present else ()
    return [f"{spec.name}/{s}" for s in (*STREAMS[spec.kind], *extra)]


# Streams of a set that a tool derives from its set seed and a named key but the set file does not
# record. Section 6's table: unload_final_v2's presentation noise seed of episode i "is the i-th
# seed of the named spawn key `unload_final_v2/noise_present` under the set seed, fixed by the set
# seed and the key before the draw (the one-shot evaluator derives it; the set file does not store
# it)", and unload_stretch_v2's "likewise on `unload_stretch_v2/noise_present`" (section 16, S5;
# scripts/evaluate_unload_final_v44.present_seeds). They are the set's streams all the same, so
# section 6's collision test ("no two streams of any set, the pool or a probe collide") lists them.
DERIVED_STREAMS = {"unload_final_v2": ("noise_present",),
                   "unload_stretch_v2": ("noise_present",)}


def derived_stream_names(spec: SetSpec) -> list[str]:
    return [f"{spec.name}/{s}" for s in DERIVED_STREAMS.get(spec.name, ())]


def stream_table(specs=None) -> list[tuple[str, int, tuple[int, int]]]:
    """(stream name, set seed, spawn key) of every named stream of `specs` (default: SETS): the
    ones the set file records and the ones a tool derives (DERIVED_STREAMS)."""
    specs = SETS.values() if specs is None else specs
    return [(name, s.seed, spawn_key(name)) for s in specs
            for name in (*stream_names(s), *derived_stream_names(s))]


def key_collisions(table) -> list[str]:
    """Any two streams on the same (seed, spawn key); any empty key (a bare seed's stream)."""
    seen: dict = {}
    out = []
    for name, seed, key in table:
        if not key:
            out.append(f"{name}: an empty spawn key (a bare seed's stream)")
        if (seed, key) in seen:
            out.append(f"{name} and {seen[(seed, key)]}: the same seed {seed} and key {key}")
        seen[(seed, key)] = name
    return out


def episode_rng(seed: int, stream: str, i: int) -> np.random.Generator:
    """Episode i's own generator on the named stream of the set seeded `seed`."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(*spawn_key(stream), i)))


def noise_seeds(seed: int, stream: str, n: int) -> list[int]:
    """n noise seeds in [1e9, 2**31) from the named stream (one generator), all distinct."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key(stream)))
    out = [int(x) for x in rng.integers(NOISE_LOW, NOISE_HIGH, size=n)]
    if len(set(out)) != n:
        raise RuntimeError(f"{stream}: two episodes drew the same noise seed")
    return out


def derived_seed(seed: int, stream: str) -> int:
    """A plain integer seed from a named stream (for a tool that takes one, e.g.
    scripts/make_cell_place_handoffs.py --seed for a place set's hand-off pool), in
    [1e9, 2**31): outside every reserved range."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key(stream)))
    return int(rng.integers(NOISE_LOW, NOISE_HIGH))


# --- the scripted hand-off streams (section 6) ---------------------------------------------------
# Section 6's table: each scripted place set's "new scripted hand-off stream" (`<set>/handoffs`)
# and each off-centre set's grid base, "the set's own scripted hand-off stream (named key
# `<set>/grid`), made as place_dev_v2's (make_cell_place_handoffs.py --fast ...)". That v4.2
# builder takes a plain --seed and draws hand-off i from np.random.default_rng([seed, i, k]), so
# the stream is spent under the derived seed (`derived_seed`), not under a named spawn key. These
# seeds are registered here so that:
# - the builder refuses to spend one before the approval and the draw's GO (section 6's sets are
#   drawn at G2, the runbook's `GO_V44: draw`), as every other v4.4 drawing tool does
#   (scripts/make_cell_place_handoffs.py, `handoff_owner`);
# - section 6's collision test covers them (`handoff_collisions`): each lies in [1e9, 2**31), so
#   it is no reserved reset seed (v44_seeds) and no v4.2 pool seed (20261220-20261223); no two sets
#   share one; and none is a noise seed of any set. A noise seed is spent as env.reset(seed=s),
#   the stream of the bare seed s, and numpy pads a short entropy with zeros, so the builder's
#   default_rng([s, 0, 0]) (hand-off 0's first draw) IS default_rng(s): a shared value would be a
#   shared stream.
HANDOFF_STREAM = {"place": "handoffs", "offcentre": "grid"}


def handoff_stream(name: str) -> str | None:
    """The set's scripted hand-off stream ("<set>/handoffs" or "<set>/grid"), None if it has
    none."""
    s = HANDOFF_STREAM.get(SETS[name].kind)
    return None if s is None else f"{name}/{s}"


def handoff_seed(name: str, seed: int | None = None) -> int:
    """The builder's --seed for set `name`'s hand-off stream under `seed` (default: section 6's
    set seed; a rehearsal gives its throwaway seed)."""
    stream = handoff_stream(name)
    if stream is None:
        raise ValueError(f"{name} has no scripted hand-off stream")
    return derived_seed(SETS[name].seed if seed is None else int(seed), stream)


def handoff_seeds(specs=None) -> dict[int, str]:
    """{the builder's --seed: its stream} for every real set with a hand-off stream."""
    specs = SETS.values() if specs is None else specs
    return {handoff_seed(s.name): handoff_stream(s.name) for s in specs
            if s.kind in HANDOFF_STREAM}


def handoff_owner(seed) -> str | None:
    """The real v4.4 set whose hand-off stream the builder's --seed `seed` would spend, or None
    (v4.2's pools, a rehearsal's throwaway set seed's)."""
    try:
        stream = handoff_seeds().get(int(seed))
    except (TypeError, ValueError):
        return None
    return None if stream is None else stream.split("/")[0]


def set_noise_seeds(specs=None) -> list[tuple[int, str]]:
    """(noise seed, stream) of every noise stream of every set of `specs` (default: SETS), whole:
    the recorded ones and the derived ones (DERIVED_STREAMS), each `noise_seeds(set seed, stream,
    n)`. Fixed by the set seeds and the keys, so known before any draw."""
    specs = SETS.values() if specs is None else specs
    return [(x, name) for s in specs
            for name in (*stream_names(s), *derived_stream_names(s))
            if name.split("/")[-1].startswith("noise")
            for x in noise_seeds(s.seed, name, s.n)]


def handoff_collisions(specs=None) -> list[str]:
    """Section 6's collision test for the scripted hand-off streams' seeds (the block comment
    above) and for the sets' noise seeds among themselves: empty if none collides."""
    from polypanda.evaluation import v44_seeds as vss
    out = []
    owners: dict[int, str] = {}
    specs = list(SETS.values() if specs is None else specs)
    for s in specs:
        if s.kind not in HANDOFF_STREAM:
            continue
        d, stream = handoff_seed(s.name), handoff_stream(s.name)
        if not NOISE_LOW <= d < NOISE_HIGH:
            out.append(f"{stream}: derived seed {d} outside [1e9, 2**31)")
        why = vss.reserved_by(d)
        if why is not None:
            out.append(f"{stream}: derived seed {d} is reserved: {why}")
        if d in owners:
            out.append(f"{stream} and {owners[d]}: the same derived seed {d}")
        owners[d] = stream
    noise: dict[int, str] = {}
    for x, stream in set_noise_seeds(specs):
        if x in noise:
            out.append(f"{stream} and {noise[x]}: the same noise seed {x}")
        noise.setdefault(x, stream)
    for d, stream in owners.items():
        if d in noise:
            out.append(f"{stream}'s derived seed {d} is a noise seed of {noise[d]}")
    return out


def noise_collisions(new: dict, drawn: list[dict]) -> list[str]:
    """Noise seeds of the set `new` that another set in `drawn` already uses, or that fall
    outside [1e9, 2**31)."""
    def seeds_of(s: dict) -> set[int]:
        return {int(v) for ep in s["episodes"] for k, v in _walk_noise(ep)}
    mine = seeds_of(new)
    out = [f"{new['name']}: noise seed {x} outside [1e9, 2**31)" for x in sorted(mine)
           if not NOISE_LOW <= x < NOISE_HIGH]
    for s in drawn:
        if s.get("name") == new.get("name"):
            continue
        both = mine & seeds_of(s)
        if both:
            out.append(f"{new['name']} and {s['name']} share noise seeds {sorted(both)[:5]}")
    return out


def _walk_noise(ep: dict):
    """Every (key, value) of an episode whose key names a noise or present seed, nested."""
    for k, v in ep.items():
        if isinstance(v, dict):
            yield from _walk_noise(v)
        elif k in ("noise_seed", "present_seed", "rollout_reset_seed"):
            yield k, v


def digest_of(items: list[dict]) -> str:
    """As v4.2's set makers: sha256 of the sorted-key JSON, 12 hex."""
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def grid_cells(n_grid: int) -> list[tuple[float, float]]:
    """Section 6: grid episode i goes to cell i mod 15, the cells in order z first, then x:
    (z, x) mm."""
    cells = [(z, x) for z in GRID_Z_MM for x in GRID_X_MM]
    return [cells[i % len(cells)] for i in range(n_grid)]


# --- the pre-registration -------------------------------------------------------------------------
BANNER = re.compile(r"^#.*\b(DRAFT|CANDIDATE)\b|\*\*(DRAFT|CANDIDATE)", re.M)
MARKER = "[[FOR THE USER"


def prereg_problems(text: str) -> list[str]:
    """Why the text is not the approved pre-registration (empty: it is): a DRAFT or CANDIDATE
    banner or heading (scripts/launch_place_v2.sh's pattern), no first line "Approved by the user
    on YYYY-MM-DD" (section 11's one form, `v44_approval`: the launchers read the same), a marker
    left for the user."""
    from polypanda.evaluation.v44_approval import approval_problems
    out = []
    if BANNER.search(text):
        out.append("a DRAFT or CANDIDATE banner or heading")
    out += approval_problems(text)
    if MARKER in text:
        out.append("a marker for the user is left")
    return out


ROW = re.compile(r"^\|\s*`(?P<name>[a-z0-9_]+)`\s*\|\s*(?P<n>[\d,]+)\s*\|\s*(?P<seed>\d{8})\s*\|",
                 re.M)


def prereg_specs(text: str) -> dict[str, tuple[int, int]]:
    """Section 6's table as written: {set name: (episodes, set seed)}."""
    m = re.search(r"^## 6\. .*?$(?P<body>.*?)^## ", text, re.M | re.S)
    if m is None:
        raise ValueError("no section 6 in the pre-registration")
    return {r["name"]: (int(r["n"].replace(",", "")), int(r["seed"]))
            for r in ROW.finditer(m["body"])}


def spec_problems(text: str, name: str) -> list[str]:
    """Why the code's spec of `name` is not section 6's (empty: it is)."""
    doc = prereg_specs(text)
    s = SETS[name]
    if name not in doc:
        return [f"{name}: not in section 6's table"]
    if doc[name] != (s.n, s.seed):
        return [f"{name}: section 6 says {doc[name][0]} episodes on seed {doc[name][1]}, the code "
                f"{s.n} on {s.seed}"]
    return []


def go_problems(go_file: Path, key: str, root: Path = ROOT) -> list[str]:
    """Why the GO file has no line "<key> <40-hex commit>" naming HEAD or an ancestor of it (the
    user writes GO files; this only reads one)."""
    if not go_file.exists():
        return [f"{go_file}: no GO file (the user writes it)"]
    lines = [ln.split() for ln in go_file.read_text().splitlines()]
    want = [p[1] for p in lines if len(p) == 2 and p[0] == key]
    if not want or not re.fullmatch(r"[0-9a-f]{40}", want[-1]):
        return [f"{go_file}: no line '{key} <full 40-hex commit>'"]
    r = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", want[-1], "HEAD"],
                       capture_output=True)
    return [] if r.returncode == 0 else [f"{go_file}: {key} {want[-1][:12]} is not HEAD or an "
                                         "ancestor of it"]


def approved_go_problems(text: str | None, go_file: Path, key: str, root: Path = ROOT
                         ) -> list[str]:
    """The guard the real v4.4 drawings and readings share (empty: they may run): the approved
    pre-registration (`text`, the document at HEAD; "" or None if there is none) and the user's
    GO line "<key> <commit>" (HEAD or an ancestor)."""
    bad = prereg_problems(text) if text else [f"no {PREREG} at HEAD"]
    return bad + go_problems(Path(go_file), key, root)


def rehearsal_problems(seed: int) -> list[str]:
    """Why `seed` cannot be a rehearsal's throwaway set seed (empty: it can)."""
    out = []
    try:
        v44_seeds.check_seeds([seed])
    except ValueError as e:
        out.append(str(e))
    if seed in {s.seed for s in SETS.values()} | {RESERVE_SEED}:
        out.append(f"seed {seed} is a v4.4 set seed")
    return out


# --- the drawing ----------------------------------------------------------------------------------
def header(spec: SetSpec, seed: int, n: int, rehearsal: bool) -> dict:
    name = (REHEARSAL + spec.name) if rehearsal else spec.name
    h = {"name": name, "set": spec.name, "seed": seed, "n": n, "kind": spec.kind,
         "stretch": spec.stretch,
         "streams": {s: list(spawn_key(s)) for s in stream_names(spec)},
         "spawn": "episode i of stream S: np.random.SeedSequence(seed, spawn_key=(*streams[S], "
                  "i)); noise seeds: SeedSequence(seed, spawn_key=streams[S]).integers(1e9, 2**31)",
         "prereg": PREREG}
    if rehearsal:
        h["rehearsal"] = True
        h["not_the_set"] = (f"a REHEARSAL on throwaway seed {seed} (not section 6's "
                            f"{spec.seed}){'' if n == spec.n else f', {n} of {spec.n} episodes'}"
                            ": never an evaluation set of the pre-registration")
    return h


def unload_config(stretch: bool):
    """The env an unload set is drawn with: the cell's distribution, or the stretch's (as
    scripts/make_cell_unload_sets.config: the insertion's stretch camera on module and nest)."""
    from dataclasses import replace

    from polypanda.environments.cell_unload import CellUnloadConfig
    from polypanda.environments.insertion import STRETCH
    cfg = CellUnloadConfig().for_evaluation()
    if stretch:
        v = cfg.variation
        cfg = replace(cfg, variation=replace(v, insertion=replace(v.insertion, **STRETCH),
                                             **STRETCH))
    return cfg


PLACE_TARGETS = ([("pass_tray", k) for k in range(8)] + [("rework_tray", k) for k in range(4)]
                 + [("fail_bin", None)])
# v4.2's place stretch (scripts/make_cell_place_sets.STRETCH; section 6: "place_stretch_v1's
# changes")
PLACE_STRETCH = {"camera_xy": 0.0015, "camera_xy_clip": 0.004, "camera_yaw": 1.0,
                 "camera_yaw_clip": 3.0, "tray_offset": 0.004, "tray_turn": 2.0,
                 "fill_cell": 0.0, "fill_each": 1.0}


def place_config(stretch: bool, pool: str | None = None):
    from dataclasses import replace

    from polypanda.environments.cell_place import CellPlaceConfig
    cfg = CellPlaceConfig()
    v = cfg.variation
    if pool is not None:
        v = replace(v, handoff_pool=pool)
    if stretch:
        v = replace(v, **PLACE_STRETCH)
    return replace(cfg, variation=v)


def _variation(cfg) -> dict:
    from dataclasses import asdict
    v = asdict(cfg.variation)
    v.pop("bin_flip_share", None)        # training only (scripts/make_cell_place_sets)
    v.pop("handoff_pool", None)          # a set records its pool by digest, not by path
    return json.loads(json.dumps(v))


def draw_unload_episodes(env, seed: int, stream: str, n: int, testers=TESTERS) -> list[dict]:
    """n CellUnloadEnv episodes, episode i on its own generator, testers in turn."""
    return [env.draw_episode(episode_rng(seed, stream, i), testers[i % len(testers)])
            for i in range(n)]


def draw_place_targets(env, seed: int, stream: str, n: int) -> list[dict]:
    """n CellPlaceEnv episodes without their hand-off, the 13 targets in turn, episode i on its
    own generator (the env's hand-off draw, last, is discarded)."""
    out = []
    for i in range(n):
        where, pocket = PLACE_TARGETS[i % len(PLACE_TARGETS)]
        ep = env.draw_episode(episode_rng(seed, stream, i), where, pocket)
        ep.pop("handoff")
        out.append(ep)
    return out


def draw_unload_set(spec: SetSpec, seed: int, n: int, rehearsal: bool) -> dict:
    from polypanda.environments.cell_unload import CellUnloadEnv
    cfg = unload_config(spec.stretch)
    env = CellUnloadEnv(cfg)
    try:
        eps = draw_unload_episodes(env, seed, f"{spec.name}/episodes", n)
    finally:
        env.close()
    for ep, ns in zip(eps, noise_seeds(seed, f"{spec.name}/noise", n), strict=True):
        ep["noise_seed"] = ns
    how = "each episode's own: env.reset(seed=ep['noise_seed'], options={'episode': ep})"
    if spec.present:
        for ep, ps in zip(eps, noise_seeds(seed, f"{spec.name}/noise_present", n), strict=True):
            ep["present_seed"] = ps
        seen = [x for e in eps for _, x in _walk_noise(e)]
        if len(set(seen)) != len(seen):
            raise RuntimeError(f"two of {spec.name}'s noise seeds are the same")
        how += ("; each successful unload's presentation (section 5's scripted presentation, "
                "the chain's second stage) on its own seed ep['present_seed']")
    return {**header(spec, seed, n, rehearsal), "variation": _variation(cfg), "noise": how,
            "digest": digest_of(eps), "episodes": eps}


def check_handoff_pool(pool: dict, want_seed: int, real_set: str | None = None) -> dict:
    """A place set's own hand-off pool (scripts/make_cell_place_handoffs.py --fast, its seed the
    set's derived `handoffs` seed): its seed, the speed-matched upstream, an intact digest; for
    the real set (`real_set`), built by the guarded builder (its `v44_set`: the approved text and
    the draw's GO were checked before the stream was spent)."""
    hs = pool["handoffs"]
    if pool.get("seed") != want_seed:
        raise ValueError(f"the hand-off pool's seed {pool.get('seed')} is not the set's derived "
                         f"hand-off seed {want_seed}")
    if real_set is not None and pool.get("v44_set") != real_set:
        raise ValueError(f"the hand-off pool records v44_set {pool.get('v44_set')!r}, not "
                         f"{real_set!r}: not built by the guarded builder (scripts/"
                         "make_cell_place_handoffs.py, v44-tools10)")
    if not pool.get("fast"):
        raise ValueError("the hand-off pool is not from the speed-matched scripts (--fast)")
    if digest_of(hs) != pool["digest"]:
        raise ValueError("the hand-off pool's digest does not match its hand-offs")
    return {"seed": pool["seed"], "n": pool["n"], "kept": len(hs), "digest": pool["digest"]}


def comparator_outside(eps: list[dict], lo_hi: tuple[float, float] | None = None) -> dict:
    """Section 3: the v4.2 comparator is told the belief x-clipped to its own pool's range
    (cell_actors.place_clamp_range of PLACE_CLAMP_POOL, -0.1142 to +0.1350 mm), the identity for
    every belief inside it; "the number of place_dev_v2 and place_final_v2 episodes whose belief x
    lies outside it is counted from the set files at the drawing commit and stated". Counted
    here for every place set drawn (the header's `comparator_belief_x_outside`)."""
    from polypanda.control.cell_actors import PLACE_CLAMP_POOL, place_clamp_range
    lo, hi = place_clamp_range(PLACE_CLAMP_POOL, 0) if lo_hi is None else lo_hi
    out = [i for i, e in enumerate(eps)
           if not lo <= float(e["handoff"]["belief_offset"][0]) <= hi]
    return {"what": "episodes whose hand-off belief x (along the pads) lies outside the v4.2 "
                    "comparator's clip range (section 3; --v42-clamp x clips them)",
            "pool": PLACE_CLAMP_POOL, "range_mm": [round(1000 * lo, 4), round(1000 * hi, 4)],
            "n": len(eps), "outside": len(out), "episodes": out}


def draw_place_set(spec: SetSpec, seed: int, n: int, rehearsal: bool, pool: dict,
                   pool_path: str) -> dict:
    """A scripted-hand-off place set: the 13 targets in turn, each episode's hand-off drawn from
    the set's own pool on the episode's own `handoffs` generator."""
    from polypanda.environments.cell_place import CellPlaceEnv
    head = check_handoff_pool(pool, derived_seed(seed, f"{spec.name}/handoffs"),
                              None if rehearsal else spec.name)
    cfg = place_config(spec.stretch, pool_path)
    env = CellPlaceEnv(cfg)
    try:
        eps = draw_place_targets(env, seed, f"{spec.name}/episodes", n)
    finally:
        env.close()
    hs = pool["handoffs"]
    for i, (ep, ns) in enumerate(zip(eps, noise_seeds(seed, f"{spec.name}/noise", n),
                                     strict=True)):
        rng = episode_rng(seed, f"{spec.name}/handoffs", i)
        ep["handoff"] = dict(hs[int(rng.integers(len(hs)))])
        ep["noise_seed"] = ns
    return {**header(spec, seed, n, rehearsal),
            "variation": _variation(cfg), "handoffs": head,
            "comparator_belief_x_outside": comparator_outside(eps),
            "noise": "each episode's own: env.reset(seed=ep['noise_seed'], "
                     "options={'episode': ep})",
            "digest": digest_of(eps), "episodes": eps}


PILOT2 = "runs/cell_unload_r3b2_pilot_seed0@final"   # section 6: the roll-outs' unload
OFFCENTRE_BOUND_X_MM = (-5.0, 5.0)       # section 3's pool bounds (realized, the TCP frame)
OFFCENTRE_BOUND_Z_MM = (-7.0, 22.0)


def offcentre_split(n: int) -> tuple[int, int]:
    """(roll-outs, grid) of an n-episode off-centre set: three quarters and one (234 / 78 of
    312, 468 / 156 of 624)."""
    k = (3 * int(n)) // 4
    return k, int(n) - k


def check_set_rollouts(r: dict, spec: SetSpec, seed: int, n_roll: int, rehearsal: bool) -> dict:
    """The set's roll-outs (make_place_v2_offcentre.py set-rollouts): this set, this seed, the
    same rehearsal mark, an intact digest, enough kept hand-offs (the real set: exactly its
    quarters, pilot 2's, the rendered capture judge), each with its grip belief and verdict."""
    if r.get("part") != "set_rollouts" or r.get("set") != spec.name:
        raise ValueError(f"the roll-outs are not {spec.name}'s (part {r.get('part')!r}, set "
                         f"{r.get('set')!r})")
    if r.get("seed") != seed:
        raise ValueError(f"the roll-outs' seed {r.get('seed')} is not the set's {seed}")
    if bool(r.get("rehearsal")) != bool(rehearsal):
        raise ValueError("the roll-outs' rehearsal mark differs from the draw's")
    hs = r.get("handoffs") or []
    if digest_of(hs) != r.get("digest"):
        raise ValueError("the roll-outs' digest does not match their hand-offs")
    if len(hs) < n_roll or (not rehearsal and len(hs) != n_roll):
        raise ValueError(f"{len(hs)} roll-outs kept, not the set's {n_roll}")
    if [h.get("stream_j") for h in hs] != sorted(h.get("stream_j") for h in hs):
        raise ValueError("the roll-outs are not in their stream order")
    for h in hs:
        if h.get("grip_belief_mm") is None or "capture" not in h:
            raise ValueError(f"roll-out {h.get('i')}: no grip belief or capture verdict")
    if not rehearsal:
        if r.get("judge") != "render":
            raise ValueError("the real roll-outs' capture verdicts are the rendered rule's")
        if (r.get("run") or {}).get("run") != PILOT2:
            raise ValueError(f"the real roll-outs are pilot 2's ({PILOT2}), not "
                             f"{(r.get('run') or {}).get('run')!r}")
    return {"n": len(hs), "digest": r["digest"], "run": r.get("run"), "judge": r.get("judge"),
            "attempts": r.get("attempts"), "skipped": len(r.get("skipped") or [])}


def draw_offcentre_set(spec: SetSpec, seed: int, n: int, rehearsal: bool, pool: dict,
                       pool_path: str, rollouts: dict) -> dict:
    """Section 6's off-centre set from its roll-outs and its grid's base hand-offs (both
    checked): the 13 targets in turn on "<set>/episodes" (no hand-off), the noise seeds on
    "<set>/noise"; episode i < 3n/4 takes roll-out i (stream order; its recorded grip belief is
    its belief, `offcentre.capture` its verdict), episode 3n/4 + k the grid: base hand-off k moved
    so that the module's centre is cell k mod 15 in the TCP frame (v44_place.grid_handoff: the
    corrected moved_handoff, model I's belief, the cell with y 0)."""
    from polypanda.environments.cell_place import CellPlaceEnv
    from polypanda.evaluation.v44_grid_range import check_grid
    from polypanda.evaluation.v44_place import grid_handoff
    n_roll, n_grid = offcentre_split(n)
    head_r = check_set_rollouts(rollouts, spec, seed, n_roll, rehearsal)
    head_g = check_handoff_pool(pool, derived_seed(seed, f"{spec.name}/grid"),
                                None if rehearsal else spec.name)
    base = pool["handoffs"]
    if len(base) < n_grid:
        raise ValueError(f"the grid's base pool holds {len(base)} hand-offs, not the {n_grid} the "
                         "grid takes in order (grid episode k = base hand-off k)")
    cells = grid_cells(n_grid)
    for z, x in set(cells):
        if not (OFFCENTRE_BOUND_X_MM[0] <= x <= OFFCENTRE_BOUND_X_MM[1]
                and OFFCENTRE_BOUND_Z_MM[0] <= z <= OFFCENTRE_BOUND_Z_MM[1]):
            raise ValueError(f"grid cell z {z} x {x} outside the pool's bounds")
    in_range = check_grid(cells, rehearsal)      # section 6 (0002): place v2's belief range
    env = CellPlaceEnv(place_config(spec.stretch, pool_path))
    try:
        eps = draw_place_targets(env, seed, f"{spec.name}/episodes", n)
    finally:
        env.close()
    rs = rollouts["handoffs"]
    for i, (ep, ns) in enumerate(zip(eps, noise_seeds(seed, f"{spec.name}/noise", n),
                                     strict=True)):
        if i < n_roll:
            h = {k: v for k, v in rs[i].items() if k != "capture"}
            ep["handoff"] = h
            ep["offcentre"] = {"part": "rollout", "rollout_i": i, "attempt": h.get("stream_j"),
                               "capture": rs[i]["capture"]}
        else:
            k = i - n_roll
            z, x = cells[k]
            ep["handoff"] = {**grid_handoff(base[k], (z, x)), "base_i": base[k].get("i", k)}
            ep["offcentre"] = {"part": "grid", "grid_k": k, "cell_mm": [z, x]}
        ep["noise_seed"] = ns
    seen = [x for e in eps for _, x in _walk_noise(e)]
    if len(set(seen)) != len(seen):
        raise RuntimeError(f"two of {spec.name}'s seeds are the same")
    caps = [e["offcentre"]["capture"] for e in eps if e["offcentre"]["part"] == "rollout"]
    return {**header(spec, seed, n, rehearsal), "variation": _variation(place_config(spec.stretch)),
            "rollouts": head_r, "grid_base": head_g, "grid_in_pool_belief_range": in_range,
            "quarters": {"rollout": n_roll, "grid": n_grid},
            "capture_verdicts_reported": {
                "what": "each roll-out's capture verdict under section 5's rule (reported, not a "
                        "filter)", "captured": sum(bool(c and c.get("success")) for c in caps),
                "n": len(caps)},
            "comparator_belief_x_outside": comparator_outside(eps),
            "noise": "each episode's own: env.reset(seed=ep['noise_seed'], "
                     "options={'episode': ep})",
            "digest": digest_of(eps), "episodes": eps}


def draw_chain_set(spec: SetSpec, seed: int, n: int, rehearsal: bool) -> dict:
    """Section 6's chain set: unload and place episodes drawn together, episode i = (an unload
    episode, tester i mod 3; a place target, target i mod 13, its tray and neighbours, no
    hand-off: the chain's own unload and presentation make it), with the unload's, the
    presentation's and the place's noise seeds, each from its own named stream."""
    from polypanda.environments.cell_place import CellPlaceEnv
    from polypanda.environments.cell_unload import CellUnloadEnv
    ucfg, pcfg = unload_config(False), place_config(False)
    uenv = CellUnloadEnv(ucfg)
    try:
        U = draw_unload_episodes(uenv, seed, f"{spec.name}/unload", n)
    finally:
        uenv.close()
    penv = CellPlaceEnv(pcfg)
    penv.pool = [{"i": None}]           # (the hand-off is the chain's own: its draw discarded)
    try:
        P = draw_place_targets(penv, seed, f"{spec.name}/place", n)
    finally:
        penv.close()
    nu, npr, npl = (noise_seeds(seed, f"{spec.name}/{k}", n)
                    for k in ("noise_unload", "noise_present", "noise_place"))
    eps = []
    for i in range(n):
        eps.append({"i": i, "unload": {**U[i], "noise_seed": nu[i]}, "present_seed": npr[i],
                    "place": {**P[i], "noise_seed": npl[i]}})
    seen = [x for e in eps for _, x in _walk_noise(e)]
    if len(set(seen)) != len(seen):
        raise RuntimeError("two of the chain set's noise seeds are the same")
    return {**header(spec, seed, n, rehearsal),
            "variation": {"unload": _variation(ucfg), "place": _variation(pcfg)},
            "noise": "per episode: the unload env.reset(seed=ep['unload']['noise_seed']), the "
                     "presentation's seed ep['present_seed'], the place "
                     "env.reset(seed=ep['place']['noise_seed']); the place's hand-off is the "
                     "chain's own",
            "digest": digest_of(eps), "episodes": eps}


def draw(name: str, *, rehearsal: bool, seed: int | None = None, n: int | None = None,
         pool: dict | None = None, pool_path: str | None = None,
         rollouts: dict | None = None) -> dict:
    """Set `name` drawn: the real one (section 6's seed and size; the caller has checked the
    pre-registration and the GO), or a rehearsal on the throwaway `seed`, `n` episodes."""
    spec = SETS[name]
    if rehearsal:
        if seed is None:
            raise ValueError("a rehearsal needs its own throwaway seed")
        bad = rehearsal_problems(seed)
        if bad:
            raise ValueError("; ".join(bad))
        n = spec.n if n is None else int(n)
        if not 0 < n <= spec.n:
            raise ValueError(f"{name}: a rehearsal of 1-{spec.n} episodes, not {n}")
    else:
        if (seed is not None and seed != spec.seed) or (n is not None and n != spec.n):
            raise ValueError(f"{name} is drawn on its own seed {spec.seed}, whole ({spec.n})")
        seed, n = spec.seed, spec.n
    if spec.kind == "unload":
        return draw_unload_set(spec, seed, n, rehearsal)
    if spec.kind == "chain":
        return draw_chain_set(spec, seed, n, rehearsal)
    if spec.kind == "place":
        if pool is None:
            raise ValueError(f"{name} needs its own hand-off pool (scripts/"
                             "make_cell_place_handoffs.py --fast --seed "
                             f"{derived_seed(seed, f'{name}/handoffs')})")
        return draw_place_set(spec, seed, n, rehearsal, pool, pool_path or "")
    if pool is None or rollouts is None:
        raise ValueError(f"{name} needs its roll-outs (scripts/make_place_v2_offcentre.py "
                         f"set-rollouts --set {name}) and its grid's base hand-offs (scripts/"
                         "make_cell_place_handoffs.py --fast --seed "
                         f"{derived_seed(seed, f'{name}/grid')})")
    return draw_offcentre_set(spec, seed, n, rehearsal, pool, pool_path or "", rollouts)
