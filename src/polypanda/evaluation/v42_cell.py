"""v4.2: the cell's comparison (docs/v4_2_targets.md section 6; docs/v4_2_cell.md).

The cells are **named definitions** (configs/v42_cells.yaml): `fair` (the fully scripted fair
cell) and, per training seed S, `v42_seedS` (the learned pick,
insertion, door and place), `v41style_seedS` (the
learned door and insertion, C4) and `loo_<skill>_seedS` (the v4.2 cell with one v4.2 skill back
to its script, C5). Each runs with every v4.2 condition and the svf scheduler.

`resolve(name)` turns a name into the actors of its slots and run_shift's arguments. A learned
slot takes its lock from configs/cell_locks.yaml (evaluation/test_cell.LOCK_TABLE); a skill not
locked yet is refused, or with `candidates=True` (development and smoke shifts only) stands in
by its entry in the definitions' `candidates` (the fair script, or a current candidate run), and
the cell is then marked **non-binding** (`Cell.non_binding`). Once a skill's lock is in the
table, every cell runs it, with no change here.

`final_problems` is the guard of the final shifts (seeds 2001-2006, 30 modules, run once): every
skill some cell learns locked for every training seed (a skill scripted in every cell, as the
presentation since 2026-12-09 and the unload after its round 3 failed, needs none), the cell
binding, each learned slot running its
lock of the cell's own training seed (evaluation/test_cell.lock_problems and the seed), the
cell's visit times fixed at the cell lock (sha256), and nothing else than the final shifts' seeds
and size.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from polypanda.evaluation import test_cell as tc

ROOT = Path(__file__).resolve().parents[3]
CELLS_FILE = ROOT / "configs" / "v42_cells.yaml"

SKILLS = ("pick", "insertion", "door", "unload", "present", "place")   # every motion skill
NEW_SKILLS = ("pick", "unload", "present", "place")                     # v4.2's four
FINAL_SEEDS = (2001, 2002, 2003, 2004, 2005, 2006)     # the final shifts, run once
FINAL_MODULES = 30
SVF_CHECK_SEEDS = (1, 2, 3)                             # used for the svf check: not again
DEV_SEEDS = range(4, 100)                               # development shifts
V41_FINAL_SEEDS = tc.FINAL_SEEDS                         # v4.1's final shifts: never here


def load_definitions(path: Path = CELLS_FILE) -> dict:
    return yaml.safe_load(Path(path).read_text())


DEFINITIONS = load_definitions()


def kinds(defs: dict | None = None) -> list[str]:
    return list((defs or DEFINITIONS)["cells"])


def cell_names(defs: dict | None = None) -> list[str]:
    """Every cell's name: `fair`, then each per-seed kind for each training seed."""
    defs = defs or DEFINITIONS
    out = []
    for kind, c in defs["cells"].items():
        if c.get("per_seed", True):
            out += [f"{kind}_seed{s}" for s in defs["policy_seeds"]]
        else:
            out.append(kind)
    return out


def parse_name(name: str, defs: dict | None = None) -> tuple[str, int | None]:
    """A cell's name as (kind, training seed or None)."""
    defs = defs or DEFINITIONS
    m = re.fullmatch(r"(.+)_seed(\d+)", name)
    kind, seed = (m.group(1), int(m.group(2))) if m else (name, None)
    if kind not in defs["cells"]:
        raise ValueError(f"unknown cell {name!r} (kinds: {', '.join(defs['cells'])})")
    per_seed = defs["cells"][kind].get("per_seed", True)
    if per_seed and seed is None:
        raise ValueError(f"the {kind} cell is per training seed: {kind}_seed<S>")
    if not per_seed and seed is not None:
        raise ValueError(f"the {kind} cell has no training seed")
    if seed is not None and seed not in defs["policy_seeds"]:
        raise ValueError(f"training seed {seed} is not one of {defs['policy_seeds']}")
    return kind, seed


@dataclass
class Cell:
    """A resolved cell: what each slot runs and the shift's conditions."""
    name: str
    kind: str
    policy_seed: int | None
    learned: tuple[str, ...]                     # the slots the definition has learned
    actors: dict[str, str]                       # slot -> actor ("run:..." for a policy)
    conditions: dict
    non_binding: dict[str, str] = field(default_factory=dict)   # slot -> its stand-in

    @property
    def binding(self) -> bool:
        return not self.non_binding

    def as_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "policy_seed": self.policy_seed,
                "learned": list(self.learned), "actors": dict(self.actors),
                "conditions": self.conditions, "non_binding": dict(self.non_binding),
                "binding": self.binding}


def _candidate(slot: str, seed: int, defs: dict) -> str:
    spec = (defs.get("candidates") or {}).get(slot)
    if spec is None:
        raise ValueError(f"no candidate for the {slot} slot in {CELLS_FILE.name}")
    if spec == "script":
        return defs["scripts"][slot]
    if not str(spec).startswith("run:"):
        raise ValueError(f"the {slot} candidate {spec!r}: \"script\" or \"run:<path>\"")
    return str(spec).format(seed=seed)


def resolve(name: str, candidates: bool = False, defs: dict | None = None,
            locks: dict | None = None) -> Cell:
    """The cell `name` (see the module's docstring). `candidates`: a skill without a lock for
    the cell's training seed stands in by its candidate (non-binding); else it is refused.
    `defs`, `locks`: the definitions and the lock table (tests)."""
    defs = defs or DEFINITIONS
    locks = tc.LOCK_TABLE if locks is None else locks
    kind, seed = parse_name(name, defs)
    learned = tuple(defs["cells"][kind]["learned"])
    actors = {slot: defs["scripts"][slot] for slot in SKILLS}
    non_binding, missing = {}, []
    final = lambda a: a + "@final" if a.startswith("run:") and "@" not in a else a  # noqa: E731
    for slot in learned:
        if slot in locks and seed in locks[slot]["seeds"]:
            actors[slot] = final("run:" + locks[slot]["run"].format(seed=seed))
        elif candidates:
            actors[slot] = non_binding[slot] = final(_candidate(slot, seed, defs))
        else:
            missing.append(slot)
    if missing:
        raise ValueError(f"{name}: no lock for training seed {seed} of {', '.join(missing)} "
                         "(configs/cell_locks.yaml); --candidates runs a non-binding stand-in")
    return Cell(name, kind, seed, learned, actors, dict(defs["conditions"]), non_binding)


def run_kwargs(cell: Cell, n: int, seed: int, scheduler: str | None = None,
               visit_times: str | None = None) -> dict:
    """run_shift's arguments for one shift of `cell` (plain data: `testers` "planned" and the
    place's settings are built in the worker, `build_kwargs`). `scheduler`: the cell's (svf) by
    default; "lw" for the development shifts its visit times are fitted from."""
    c = dict(cell.conditions)
    sched = scheduler or c.pop("scheduler")
    c.pop("scheduler", None)
    if sched == "svf" and visit_times is None:
        raise ValueError(f"{cell.name}: svf needs the cell's visit times")
    a = cell.actors
    return {"n": n, "seed": seed, "door": a["door"], "insertion": a["insertion"],
            "unload": a["unload"],
            "slots": {"pick": a["pick"], "present": a["present"], "place": a["place"]},
            "scheduler": sched, "visit_times": visit_times if sched == "svf" else None, **c}


def build_kwargs(kw: dict) -> dict:
    """`run_kwargs`' plain data as run_shift takes it."""
    from polypanda.control.tray_place import TrayPlaceConfig
    from polypanda.simulation.test_cell import planned_testers
    kw = dict(kw)
    if kw.get("testers") == "planned":
        kw["testers"] = planned_testers(kw["cycle_s"])
    if isinstance(kw.get("place"), dict):
        kw["place"] = TrayPlaceConfig(**kw["place"])
    return kw


# --- the shift's own record, against its cell ---------------------------------------------------
def config_problems(config: dict, cell: Cell, check_watches: bool = True) -> list[str]:
    """Where a shift's recorded config (run_shift's "config") is not `cell`'s: the actors and
    the conditions the config records (the scheduler is not checked: the visit times are fitted
    from lw shifts). `check_watches` False: the force watches not checked (they only measure:
    a shift without them moves exactly as with them; for the visit-time fit's own test on the
    svf check's shifts, which predate them)."""
    out = []
    a = cell.actors
    slots = config.get("slots") or {}            # (named only when one is not the script)
    got = {"door": config.get("door"), "insertion": config.get("insertion"),
           "unload": config.get("unload"),
           **{s: slots.get(s, "script") for s in ("pick", "present", "place")}}
    for slot, actor in got.items():
        if actor != a[slot]:
            out.append(f"{slot}: {actor!r}, the cell's {a[slot]!r}")
    c = cell.conditions
    checks = {"sensing": c["sensing"], "cycle_s": c["cycle_s"], "dressing": c["dressing"],
              "handover": c["handover"], "nest_belief": c["nest_belief"],
              "grasp_torquescale": c["grasp_torquescale"], "tray_walls": c["tray_walls"]}
    for k, v in checks.items():
        if config.get(k) != v:
            out.append(f"{k}: {config.get(k)!r}, the cell's {v!r}")
    if check_watches and config.get("force_watch", "v4.1") != c.get("force_watch", "v4.1"):
        out.append(f"force_watch: {config.get('force_watch', 'v4.1')!r}, "
                   f"the cell's {c.get('force_watch', 'v4.1')!r}")
    if "speed_limit" not in config:
        out.append("no speed limit")
    if "fast_scripts" not in config:
        out.append("not the speed-matched scripts")
    place = config.get("place") or {}
    for k, v in c["place"].items():
        if place.get(k) != v:
            out.append(f"place.{k}: {place.get(k)!r}, the cell's {v!r}")
    testers = config.get("testers") or {}
    kinds_ = {t["kind"] for t in testers.values()}
    if c["testers"] == "planned" and kinds_ != {"lid", "drawer", "pneumatic"}:
        out.append(f"testers {sorted(kinds_)}, the cell's planned lid, drawer, pneumatic")
    return out


# --- the cell lock and the final shifts' guard ---------------------------------------------------
def sha16(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def learned_skills(defs: dict | None = None) -> list[str]:
    """The skills some cell has learned (in SKILLS' order): the ones the final shifts need
    locked. A skill no cell learns (the presentation, stopped 2026-12-09; the unload, round 3
    failed) runs its script in every cell and needs no lock."""
    defs = defs or DEFINITIONS
    learned = {s for c in defs["cells"].values() for s in c["learned"]}
    return [s for s in SKILLS if s in learned]


def loo_skills(defs: dict | None = None) -> list[str]:
    """The skills with a leave-one-out cell (`loo_<skill>`), in SKILLS' order (C5)."""
    kinds_ = set(kinds(defs))
    return [s for s in SKILLS if f"loo_{s}" in kinds_]


def missing_locks(defs: dict | None = None, locks: dict | None = None) -> list[str]:
    """Every skill a cell has learned (`learned_skills`) must be locked for every training seed
    before any final shift; a skill scripted in every cell needs no lock."""
    defs = defs or DEFINITIONS
    locks = tc.LOCK_TABLE if locks is None else locks
    out = []
    for skill in learned_skills(defs):
        if skill not in locks:
            out.append(f"the {skill} is not locked (no entry in configs/cell_locks.yaml)")
            continue
        seeds = [s for s in defs["policy_seeds"] if s not in locks[skill]["seeds"]]
        if seeds:
            out.append(f"the {skill}'s lock has no training seed {seeds}")
    return out


def visit_times_lock(name: str, defs: dict | None = None) -> dict | None:
    defs = defs or DEFINITIONS
    return ((defs.get("cell_lock") or {}).get("visit_times") or {}).get(name)


def visit_times_problems(name: str, defs: dict | None = None, root: Path = ROOT) -> list[str]:
    """The cell's visit times as the cell lock fixed them: an entry, the file, its sha256
    prefix, fitted for this cell from binding development shifts."""
    entry = visit_times_lock(name, defs)
    if entry is None:
        return [f"{name}: no visit times in the cell lock (configs/v42_cells.yaml cell_lock)"]
    path = root / entry["file"]
    if not path.exists():
        return [f"{name}: the cell lock's visit times {entry['file']} are missing"]
    out = []
    if sha16(path) != entry["sha256"]:
        out.append(f"{name}: {entry['file']} is not the cell lock's (sha256 {sha16(path)}, "
                   f"locked {entry['sha256']})")
    src = (json.loads(path.read_text()).get("observed") or {}).get("source") or {}
    if src.get("cell") != name:
        out.append(f"{name}: {entry['file']} was fitted for {src.get('cell')!r}")
    if src.get("binding") is not True:
        out.append(f"{name}: {entry['file']} was fitted from non-binding shifts")
    return out


def final_problems(cell: Cell, skills: dict[str, dict], seeds, n: int, scheduler: str,
                   defs: dict | None = None, locks: dict | None = None,
                   root: Path = ROOT) -> list[str]:
    """Why `cell` may not run final shifts `seeds` of `n` modules (empty: it may). `skills`:
    each slot's evaluation/test_cell.skill_record."""
    out = list(missing_locks(defs, locks))
    if not cell.binding:
        out.append(f"{cell.name}: non-binding stand-ins {cell.non_binding}")
    out += tc.lock_problems(skills)
    for slot in cell.learned:
        rec = skills.get(slot, {})
        if "run" not in rec:
            out.append(f"{cell.name}: the {slot} slot is learned in the cell but runs "
                       f"{rec.get('actor')!r}")
        elif rec.get("locked_seed") is not None and rec["locked_seed"] != cell.policy_seed:
            out.append(f"{cell.name}: the {slot} runs seed {rec['locked_seed']}'s lock, the "
                       f"cell's training seed is {cell.policy_seed}")
    for slot, rec in skills.items():
        if slot not in cell.learned and "run" in rec:
            out.append(f"{cell.name}: the {slot} slot is scripted in the cell but runs "
                       f"{rec['actor']}")
    out += visit_times_problems(cell.name, defs, root)
    if sorted(seeds) != list(FINAL_SEEDS):
        out.append(f"the final shifts are seeds {list(FINAL_SEEDS)}, together (not {seeds})")
    if n != FINAL_MODULES:
        out.append(f"the final shifts have {FINAL_MODULES} modules (not {n})")
    if scheduler != "svf":
        out.append(f"the final shifts run svf (not {scheduler})")
    return out


def dev_seed_problems(seeds) -> list[str]:
    out = []
    for s in seeds:
        if s in FINAL_SEEDS or s in V41_FINAL_SEEDS:
            out.append(f"seed {s} is a final shift's: only with --final-shift (v4.2: 2001-2006;"
                       " v4.1's 1001-1006 never)")
        elif s in SVF_CHECK_SEEDS:
            out.append(f"seed {s} was used for the svf check: development shifts are 4-99")
        elif s not in DEV_SEEDS:
            out.append(f"seed {s} is not a development shift's (4-99)")
    return out
