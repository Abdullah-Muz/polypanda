"""The next version's evaluation sets (its pre-registration, sections 5 and 8): what they are, how
they are drawn, and `load_set`, the one way a tool reads one. scripts/draw_nv_sets.py draws them.

| Kind | Episodes | Copies | An episode, beside `i` |
|---|---|---|---|
| unload | 565 | r1, r2 | `unload` (the env's episode with its noise seed), `present_seed` |
| place_normal | 565 | r1, r2 | `group`, `place` (the env's episode: hand-off, noise seed) |
| place_corners | 435 | r1, r2 | the same, `told_mm` and `error_mm` ([pads, height]) |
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
import re
import subprocess
import sys
from pathlib import Path

from polypanda.evaluation import nv_seeds, v44_sets

ROOT = Path(__file__).resolve().parents[3]
PREREG = "docs/nv_preregistration.md"          # the approved text, read at HEAD
LOCK = "configs/nv_sets_lock.yaml"             # {name: sha256}, made at the draw
SIZES = {"unload": 565, "place_normal": 565, "place_corners": 435, "chain": 600}
N_FLIPPED = 24                                 # of place_corners: the half-turned bin, last
# (none for v4.2's place, which did not stand: its two seeds in nv_seeds stay unused)
COPIES = {"unload": ("r1", "r2"), "place_normal": ("r1", "r2"), "place_corners": ("r1", "r2"),
          "chain": ("r1",)}
CORNERS_MM = ((-1.0, -2.2), (-1.0, 0.0), (1.0, -2.2), (1.0, 0.0))      # told: pads, height
ERRORS_POOL = "data/handoff/cell_place_handoffs_train_v2.json"         # v4.2's 600
KEYS = ("name", "kind", "copy", "set_seed", "n", "rehearsal", "git", "script_sha256", "episodes")
EPISODE_KEYS = {"unload": {"i", "unload", "present_seed"},
                "place_normal": {"i", "group", "place"},
                "place_corners": {"i", "group", "told_mm", "error_mm", "place"},
                "chain": {"i", "unload", "present_seed", "place"}}


# --- names, seeds, files ----------------------------------------------------------
def set_name(kind: str, copy: str) -> str:
    if copy not in COPIES.get(kind, ()):
        raise ValueError(f"no set {kind!r} {copy!r}")
    return f"nv_{kind}_{copy}"


def set_seed(kind: str, copy: str) -> int:
    set_name(kind, copy)
    return nv_seeds.SET_SEEDS[kind, int(copy[1:])]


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


# --- reading one ----------------------------------------------------------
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


# --- the approved text -------------------------------------------------------------------------
TABLE = {"Unload gate": "unload", "Place, normal": "place_normal",
         "Place, corners and bin": "place_corners", "Chain": "chain"}
ROW = re.compile(r"^\|\s*(?P<what>[^|]+?)\s*\|\s*(?P<n>[\d,]+)\s*\|[^|]*\|\s*(?P<first>\d{8})"
                 r"(?:\s*[-–]\s*(?P<last>\d{3}))?\s*\|", re.M)


def text_problems(text: str) -> list[str]:
    """Why `text` is not the approved pre-registration these sets belong to (empty: it is): a
    DRAFT mark, no approval line first (v44_sets.prereg_problems), or a table of the sets
    (section 8) that gives another size or seed."""
    bad = v44_sets.prereg_problems(text)
    if re.search(r"\bthis is a draft\b", text, re.I):
        bad.append("it still says that it is a draft")
    rows = {TABLE[m["what"]]: m for m in ROW.finditer(text) if m["what"] in TABLE}
    for kind, copies in COPIES.items():
        m, seeds = rows.get(kind), [set_seed(kind, c) for c in copies]
        if m is None:
            bad.append(f"no row for {kind} in its table of the sets")
            continue
        first = int(m["first"])
        last = first if m["last"] is None else first - first % 1000 + int(m["last"])
        got = (int(m["n"].replace(",", "")), list(range(first, last + 1)))
        if got != (SIZES[kind], seeds):
            bad.append(f"{kind}: the text has {got[0]} episodes on seeds {got[1]}, the code "
                       f"{SIZES[kind]} on {seeds}")
    return bad


def text_at_head(root: Path = ROOT) -> str:
    """The pre-registration at HEAD, "" if there is none."""
    r = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{PREREG}"], capture_output=True,
                       text=True, encoding="utf-8")
    return r.stdout if r.returncode == 0 else ""


# --- the draws ---------------------------------------------------------------------------------
NOISE = {"unload": ("noise", "noise_present"), "place_normal": ("noise",),
         "place_corners": ("noise",), "chain": ("noise_unload", "noise_present", "noise_place")}


def collisions() -> list[str]:
    """Noise seeds and derived hand-off seeds that two of these sets, or one of them and one of
    v4.4's, share (empty: none). Known from the set seeds alone, before any draw."""
    seen = {x: s for x, s in v44_sets.set_noise_seeds()} | v44_sets.handoff_seeds()
    out = []
    for kind, copy in all_sets():
        name, seed = set_name(kind, copy), set_seed(kind, copy)
        new = [(x, f"{name}/{s}") for s in NOISE[kind]
               for x in v44_sets.noise_seeds(seed, f"{name}/{s}", SIZES[kind])]
        if kind.startswith("place"):
            new.append((handoff_seed(kind, copy, seed), f"{name}/handoffs"))
        for x, stream in new:
            if x in seen:
                out.append(f"{stream} and {seen[x]}: the same seed {x}")
            seen[x] = stream
    return out


def handoff_seed(kind: str, copy: str, seed: int) -> int:
    """The --seed scripts/make_cell_place_handoffs.py makes a place set's hand-offs with."""
    return v44_sets.derived_seed(seed, f"{set_name(kind, copy)}/handoffs")


def camera_errors_mm() -> list[list[float]]:
    """[pads, height] mm, true minus believed, of v4.2's 600 scripted training hand-offs."""
    from polypanda.environments.cell_place import load_handoffs
    return _window().errors_from_pool(load_handoffs(ROOT / ERRORS_POOL))


def _window():
    """probes/window_place_check.py, whose told places and errors the corner sets take over."""
    if str(ROOT / "probes") not in sys.path:
        sys.path.insert(0, str(ROOT / "probes"))
    import window_place_check
    return window_place_check


def enough_handoffs(kind: str, n: int, handoffs: list[dict]) -> bool:
    if kind == "place_normal":
        return len(handoffs) >= n
    from polypanda.environments.cell_place import flipped_handoff
    m = n_flipped(n)
    return len(handoffs) >= n - m and sum(map(flipped_handoff, handoffs)) >= m


def draw_episodes(kind: str, copy: str, seed: int, n: int,
                  handoffs: list[dict] | None = None) -> list[dict]:
    """The n episodes of the set (kind, copy) under `seed`; a place set's `handoffs` are its own
    scripted ones (`handoff_seed`), in order."""
    name = set_name(kind, copy)

    def noise(stream):
        return v44_sets.noise_seeds(seed, f"{name}/{stream}", n)
    if kind in ("unload", "chain"):
        U = _unload_episodes(seed, f"{name}/{'episodes' if kind == 'unload' else 'unload'}", n)
        nu = noise("noise" if kind == "unload" else "noise_unload")
        eps = [{"i": i, "unload": {**U[i], "noise_seed": nu[i]}, "present_seed": s}
               for i, s in enumerate(noise("noise_present"))]
        if kind == "chain":
            P, npl = _place_targets(seed, f"{name}/place", [None] * n), noise("noise_place")
            for i, e in enumerate(eps):
                e["place"] = {**P[i], "noise_seed": npl[i]}
        return eps
    if handoffs is None or not enough_handoffs(kind, n, handoffs):
        raise ValueError(f"{name}: too few scripted hand-offs for {n} episodes")
    groups = [group_of(kind, i, n) for i in range(n)]
    P = _place_targets(seed, f"{name}/episodes",
                       [("fail_bin", None) if g == "flipped_bin" else None for g in groups])
    from polypanda.environments.cell_place import flipped_handoff
    turned = iter([h for h in handoffs if flipped_handoff(h)])
    errors = camera_errors_mm() if kind == "place_corners" else None
    eps, first_flipped = [], n - n_flipped(n)
    for i, ns in enumerate(noise("noise")):
        e = {"i": i, "group": groups[i]}
        h = next(turned) if groups[i] == "flipped_bin" else handoffs[i]
        if kind == "place_corners":
            k = i - first_flipped if groups[i] == "flipped_bin" else i
            pick = v44_sets.episode_rng(seed, f"{name}/errors", i).integers(len(errors))
            e |= {"told_mm": list(CORNERS_MM[k % len(CORNERS_MM)]),
                  "error_mm": list(errors[int(pick)])}
            h = _window().told_handoff(h, e["told_mm"], e["error_mm"])
        eps.append({**e, "place": {**P[i], "handoff": h, "noise_seed": ns}})
    return eps


def _unload_episodes(seed: int, stream: str, n: int) -> list[dict]:
    from polypanda.environments.cell_unload import CellUnloadEnv
    env = CellUnloadEnv(v44_sets.unload_config(False))
    try:
        return v44_sets.draw_unload_episodes(env, seed, stream, n)
    finally:
        env.close()


def _place_targets(seed: int, stream: str, where: list) -> list[dict]:
    """A place episode without its hand-off for each entry of `where`: a (target, pocket), or
    None for the 13 targets in turn."""
    from polypanda.environments.cell_place import CellPlaceEnv
    env = CellPlaceEnv(v44_sets.place_config(False))
    env.pool = [{"i": None}]                      # (the env's own hand-off draw is discarded)
    out, turn = [], v44_sets.PLACE_TARGETS
    try:
        for i, w in enumerate(where):
            ep = env.draw_episode(v44_sets.episode_rng(seed, stream, i),
                                  *(turn[i % len(turn)] if w is None else w))
            ep.pop("handoff")
            out.append(ep)
    finally:
        env.close()
    return out


def make_set(kind: str, copy: str, episodes: list[dict], seed: int, rehearsal: bool, git: str,
             script_sha256: str) -> dict:
    """The set file's content, checked as `load_set` checks it."""
    data = {"name": set_name(kind, copy), "kind": kind, "copy": copy, "set_seed": seed,
            "n": len(episodes), "rehearsal": bool(rehearsal), "git": git,
            "script_sha256": script_sha256, "episodes": episodes}
    data = json.loads(json.dumps(data))
    bad = set_problems(data, kind, copy, rehearsal)
    if bad:
        raise ValueError("; ".join(bad))
    return data
