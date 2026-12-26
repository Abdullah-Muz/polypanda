"""The next version's evaluation sets (its pre-registration, sections 5 and 8): what they are, how
they are drawn, and `load_set`, the one way a tool reads one. scripts/draw_nv_sets.py draws them.

| Kind | Episodes | Copies | An episode, beside `i` |
|---|---|---|---|
| unload | 565 | r1, r2 | `unload` (the env's episode with its noise seed), `present_seed` |
| place_normal | 565 | v42, r1, r2 | `group`, `place` (the env's episode: hand-off, noise seed) |
| place_corners | 435 | v42, r1, r2 | the same, `told_mm` and `error_mm` ([pads, height]) |
| chain | 600 | r1 | `unload`, `present_seed`, `place` (without a hand-off), as v4.4's |

- **Streams** are v4.4's (v44_sets.episode_rng, noise_seeds, derived_seed): named
  "<set>/<stream>" under the set's seed, so no two sets or episodes share one.
- **Place hand-offs** are new scripted ones for each set (scripts/make_cell_place_handoffs.py
  --fast on the set's derived seed), taken in their order.
- **Corners:** 411 episodes, the four told places and the 13 targets each in turn; then 24 in the
  FAIL bin with a hand-off held half a turn round, at the same four places. The module truly sits
  at its told place plus a camera error drawn from v4.2's 600 scripted training hand-offs, as in
  probes/window_place_check.py.
- **A rehearsal set** is small, on a throwaway seed (990000-999999), says so, and never lies
  inside the repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from polypanda.evaluation import nv_seeds

ROOT = Path(__file__).resolve().parents[3]
PREREG = "docs/nv_preregistration.md"          # the approved text, read at HEAD
LOCK = "configs/nv_sets_lock.yaml"             # {name: sha256}, made at the draw
SIZES = {"unload": 565, "place_normal": 565, "place_corners": 435, "chain": 600}
N_FLIPPED = 24                                 # of place_corners: the half-turned bin, last
COPIES = {"unload": ("r1", "r2"), "place_normal": ("v42", "r1", "r2"),
          "place_corners": ("v42", "r1", "r2"), "chain": ("r1",)}
CORNERS_MM = ((-1.0, -2.2), (-1.0, 0.0), (1.0, -2.2), (1.0, 0.0))      # told: pads, height
ERRORS_POOL = "data/handoff/cell_place_handoffs_train_v2.json"         # v4.2's 600
KEYS = ("name", "kind", "copy", "set_seed", "n", "rehearsal", "git", "script_sha256", "episodes")
EPISODE_KEYS = {"unload": {"i", "unload", "present_seed"},
                "place_normal": {"i", "group", "place"},
                "place_corners": {"i", "group", "told_mm", "error_mm", "place"},
                "chain": {"i", "unload", "present_seed", "place"}}


# --- names, seeds, files ---------------------------------------------------------------------------
def set_name(kind: str, copy: str) -> str:
    if copy not in COPIES.get(kind, ()):
        raise ValueError(f"no set {kind!r} {copy!r}")
    return f"nv_{kind}_{copy}"


def set_seed(kind: str, copy: str) -> int:
    set_name(kind, copy)
    return nv_seeds.SET_SEEDS[kind, copy if copy == "v42" else int(copy[1:])]


def set_path(kind: str, copy: str, root: Path = ROOT) -> Path:
    return Path(root) / "eval_sets" / f"{set_name(kind, copy)}.json"


def all_sets() -> list[tuple[str, str]]:
    return [(k, c) for k, cs in COPIES.items() for c in cs]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def n_flipped(n: int) -> int:
    """How many of a corner set's n episodes are the half-turned bin's (24 of 435; a small
    rehearsal keeps the share, at least one)."""
    return max(1, round(n * N_FLIPPED / SIZES["place_corners"]))


def group_of(kind: str, i: int, n: int) -> str:
    if kind == "place_normal":
        return "normal"
    return "corner" if i < n - n_flipped(n) else "flipped_bin"


# --- reading one -----------------------------------------------------------------------------------
def set_problems(data: dict, kind: str, copy: str, rehearsal: bool = False) -> list[str]:
    """Why `data` is not the set (kind, copy), or not a rehearsal of it (empty: it is)."""
    name, bad = set_name(kind, copy), []
    if not isinstance(data, dict) or set(data) != set(KEYS):
        return [f"{name}: its keys are not {', '.join(KEYS)}"]
    if (data["kind"], data["copy"]) != (kind, copy):
        bad.append(f"it is {data['kind']!r} {data['copy']!r}, not {kind!r} {copy!r}")
    if data["name"] != name:
        bad.append(f"it is named {data['name']!r}, not {name!r}")
    if data["rehearsal"] is not bool(rehearsal):
        bad.append("it is a rehearsal set" if data["rehearsal"]
                   else "it is not marked as a rehearsal set")
    eps, n = data["episodes"], data["n"]
    lo, hi = nv_seeds.REHEARSAL
    if rehearsal:
        if not lo <= data["set_seed"] <= hi:
            bad.append(f"set seed {data['set_seed']}: a rehearsal's is {lo}-{hi}")
        if not 1 <= n <= SIZES[kind]:
            bad.append(f"{n} episodes: a rehearsal has 1-{SIZES[kind]}")
    else:
        if data["set_seed"] != set_seed(kind, copy):
            bad.append(f"set seed {data['set_seed']}, not {set_seed(kind, copy)}")
        if n != SIZES[kind]:
            bad.append(f"{n} episodes, not {SIZES[kind]}")
    if [e.get("i") for e in eps] != list(range(n)):
        bad.append(f"its episodes are not 0 to {n - 1} in order")
    elif any(set(e) != EPISODE_KEYS[kind] for e in eps):
        bad.append(f"an episode's keys are not {sorted(EPISODE_KEYS[kind])}")
    elif kind.startswith("place") and any(e["group"] != group_of(kind, e["i"], n) for e in eps):
        bad.append("its groups are not the set's, in order")
    return [f"{name}: {b}" for b in bad]


def load_set(path: str | Path, kind: str, copy: str, rehearsal: bool = False) -> dict:
    """The set at `path`; ValueError unless it is (kind, copy)'s: its size, seed, keys and order.
    With `rehearsal`, only a rehearsal set (a rehearsal never opens a real one); without, never."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    bad = set_problems(data, kind, copy, rehearsal)
    if rehearsal and ROOT in path.resolve().parents:
        bad.append("a rehearsal set does not lie inside the repository")
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return data


def lock_problems(path: str | Path, name: str, lock: str | Path = ROOT / LOCK) -> list[str]:
    """Why the file at `path` is not the set the lock names `name` (empty: it is)."""
    import yaml
    if not Path(lock).exists():
        return [f"{lock}: no lock of the sets"]
    want = (yaml.safe_load(Path(lock).read_text(encoding="utf-8")) or {}).get(name)
    if want is None:
        return [f"{name}: not in {lock}"]
    return [] if sha256_file(path) == want else [f"{path}: its sha256 is not {name}'s in {lock}"]
