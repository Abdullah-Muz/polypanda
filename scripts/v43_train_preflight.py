"""v4.3 phase 3: the training PREFLIGHT, run as soon as the v4.2 cell lock exists
(docs/v4_3_training_readiness.md; docs/v4_3_tooling.md section 9).

Given the v4.2 cell lock (configs/v42_cells.yaml: the cells and `cell_lock.visit_times`) and the
skills' lock table (configs/cell_locks.yaml), checks that everything the scheduler's training
reads is there and consistent, and prints every problem at once:

1. **The cells** the v4.2 cell defines: the evaluation kinds (fair, v42, v41style), training
   seeds 0-2, and its leave-one-out cells.
2. **The unload** (amendment 2): if the v4.2 cell defines no `loo_unload` (the unload stays
   scripted) while a training config still names `loo_unload_seed0-2`, that is a PROBLEM that
   says which explicit, committed edit is due (plan section 13, five build choices 3); it is
   never dropped silently. A loo cell that learns exactly what the v4.2 cell learns (the unload
   scripted but `loo_unload` kept) is a WARNING: it is the v4.2 cell again, twice the weight.
3. **The training configs** (configs/cell_scheduler_v1.yaml and _raw_v1.yaml): the seven
   evaluation cells, then every loo cell the v4.2 cell defines per training seed; no Timing
   file by path, no PLACEHOLDER; the training mix (`loo_weight`) valid, its shares printed.
4. **The visit-times files** of every cell named (evaluation and loo): the cell lock's entry,
   the file, its sha256 prefix, fitted for that cell from binding shifts
   (evaluation/v42_cell.visit_times_problems), readable as a Timing and not PLACEHOLDER; then
   the env built on them and one model shift per cell and scenario played to its end.
   Entries no config names are a WARNING.
5. **The skills' locks**: every skill a v4.2 cell learns locked for every training seed, each
   seed's two sha256 prefixes well formed (evaluation/v42_cell.missing_locks). Their run
   directories are read by the physics shifts only: missing ones are a WARNING here.
6. **The sets' digests**: the dev set's recomputed (scheduling/v43_eval.load_set); the held-out
   sets (final, stretch) are NEVER OPENED: their files must be tracked, unmodified, and the
   very blobs committed with the digests (git's index).
7. **Pending user decisions**: every "PENDING USER DECISION" left in the training and baseline
   configs, with its current value (a WARNING: the user decides before round 1's commit).

Later gates are not checked here (the approved targets, the baselines, round 1's config, the
GO marker): `bash scripts/train_scheduler_v43.sh --round r1 --dry-run` checks those.

  uv run python scripts/v43_train_preflight.py
  uv run python scripts/v43_train_preflight.py --cells-file <v42_cells.yaml> \
      --locks-file <cell_locks.yaml> --root <dir the lock's files are relative to>
Exit 0: ready for training (warnings printed); 1: not ready (every problem printed).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ENV_CONFIGS = ("configs/cell_scheduler_v1.yaml", "configs/cell_scheduler_raw_v1.yaml")
PENDING_FILES = (*ENV_CONFIGS, "configs/v43_baselines.yaml")
PENDING = "PENDING USER DECISION"
EVAL_KINDS = ("fair", "v42", "v41style")
SEEDS = [0, 1, 2]
HEX16 = re.compile(r"^[0-9a-f]{16}$")
# the held-out sets' committed blobs (git), with the digests of scheduling/v43_eval.DIGESTS
# (v43-dev 9460e17): checked through git's index, never opened
HELD_OUT_BLOBS = {"final": "51e9189f82ac4b38c19673c84b91acb6e27a6adc",
                  "stretch": "6119d301021f3f8af60402760a4c231824d0b35f"}


class Report:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.warnings: list[str] = []
        self.notes: list[str] = []

    def as_dict(self) -> dict:
        return {"ready": not self.problems, "problems": self.problems,
                "warnings": self.warnings, "notes": self.notes}


def eval_cells() -> list[str]:
    from polypanda.scheduling.v43_eval import EVAL_CELLS
    return list(EVAL_CELLS)


def loo_kinds(defs: dict) -> list[str]:
    return [k for k in defs.get("cells") or {} if k.startswith("loo_")]


def expected_training_cells(defs: dict) -> list[str]:
    """The evaluation cells, then every loo cell the v4.2 cell defines, per training seed (as
    scripts/scheduler_round_check.training_cells, for these definitions)."""
    seeds = defs.get("policy_seeds") or []
    return [*eval_cells(), *(f"{k}_seed{s}" for k in loo_kinds(defs) for s in seeds)]


# --- 1, 2: the cells and the unload --------------------------------------------------------------
def check_definitions(defs: dict, rep: Report) -> None:
    cells = defs.get("cells") or {}
    for k in EVAL_KINDS:
        if k not in cells:
            rep.problems.append(f"the v4.2 cell defines no {k!r} cell (an evaluation cell)")
    if list(defs.get("policy_seeds") or []) != SEEDS:
        rep.problems.append(f"the v4.2 cell's training seeds {defs.get('policy_seeds')}, "
                            f"not {SEEDS}")
    if not loo_kinds(defs):
        rep.warnings.append("the v4.2 cell defines no leave-one-out cell: training is on the "
                            "seven evaluation cells only")
    rep.notes.append(f"loo cells defined: {loo_kinds(defs) or 'none'}")


def check_unload(defs: dict, configs: dict[str, dict], rep: Report,
                 unread: list[str] | None = None) -> None:
    """`unread`: the training configs that could not be read. Then nothing is said to be
    consistent: what they name is unknown, so that is a problem, never a note."""
    cells = defs.get("cells") or {}
    v42 = set((cells.get("v42") or {}).get("learned") or [])
    unload_learned = "unload" in v42
    rep.notes.append("the unload is " + ("learned in the v4.2 cell" if unload_learned else
                                         "SCRIPTED in the v4.2 cell (amendment 2)"))
    named = {p: [c for c in cfg.get("timing_cells") or [] if c.startswith("loo_unload_")]
             for p, cfg in configs.items()}
    if "loo_unload" not in cells:
        for p, cs in named.items():
            if cs:
                rep.problems.append(
                    f"{p} names {cs}, but the v4.2 cell defines no loo_unload (the unload "
                    "stays scripted, amendment 2): remove them from "
                    f"{' and '.join(ENV_CONFIGS)} in an explicit, committed edit (plan "
                    "section 13, five build choices 3); never dropped silently")
        if unread:
            rep.problems.append(
                f"loo_unload: not defined, and {unread} could not be read, so whether the "
                "training configs still name loo_unload_seed0-2 is NOT checked")
        elif not any(named.values()):
            rep.notes.append("loo_unload: not defined and not in the training configs "
                             "(removed explicitly: consistent)")
    for k in loo_kinds(defs):
        learned = set(cells[k].get("learned") or [])
        if v42 and learned == v42:
            rep.warnings.append(
                f"{k} learns exactly what the v4.2 cell learns ({sorted(learned)}): it is the "
                "v4.2 cell again (the unload scripted but its loo cell kept?), so its fits "
                "double the v4.2 cell's weight in training; the user decides whether it stays")


# --- 3: the training configs ---------------------------------------------------------------------
def check_configs(defs: dict, configs: dict[str, dict], rep: Report) -> None:
    from polypanda.environments.cell_scheduler import cell_shares
    want = expected_training_cells(defs)
    for p, cfg in configs.items():
        got = list(cfg.get("timing_cells") or [])
        if got != want:
            missing = [c for c in want if c not in got]
            extra = [c for c in got if c not in want]
            rep.problems.append(
                f"{p}: timing_cells are not the evaluation cells then every loo cell the v4.2 "
                f"cell defines; missing {missing}, not defined {extra}"
                + ("" if missing or extra else ", the order differs"))
        if cfg.get("timing_files"):
            rep.problems.append(f"{p}: Timing files by path {cfg['timing_files']}: the cells "
                                "come from the cell lock")
        if cfg.get("allow_placeholder"):
            rep.problems.append(f"{p}: allow_placeholder (PLACEHOLDER timing is for tests)")
        try:
            w = cfg.get("loo_weight", 1.0)
            sh = cell_shares(got or want, w)
            rep.notes.append(f"{p}: training mix loo_weight {w}: evaluation cells "
                             f"{100 * sh['evaluation']:.1f} %, loo cells {100 * sh['loo']:.1f} "
                             f"% of the shifts ({len(got)} cells)")
        except ValueError as exc:
            rep.problems.append(f"{p}: {exc}")


# --- 4: the visit-times files, and the env on them -----------------------------------------------
def check_visit_times(defs: dict, configs: dict[str, dict], root: Path, rep: Report) -> list[str]:
    """Every named cell's file; the names whose file is good."""
    from polypanda.evaluation import v42_cell as vc
    from polypanda.scheduling.cell_timings import read_timing
    entries = (defs.get("cell_lock") or {}).get("visit_times") or {}
    if not entries:
        rep.problems.append("the v4.2 cell lock lists no visit times yet "
                            "(configs/v42_cells.yaml cell_lock.visit_times)")
    names: list[str] = []
    for c in [*expected_training_cells(defs),
              *(c for cfg in configs.values() for c in cfg.get("timing_cells") or [])]:
        if c not in names:
            names.append(c)
    good = []
    for n in names:
        bad = vc.visit_times_problems(n, defs, root)
        e = entries.get(n)
        if e is not None and not HEX16.match(str(e.get("sha256", ""))):
            bad.append(f"{n}: the cell lock's sha256 {e.get('sha256')!r} is not 16 hex digits")
        if not bad:
            try:
                read_timing(root / e["file"])
            except (ValueError, TypeError, KeyError, OSError) as exc:
                bad.append(f"{n}: {e['file']} is not a usable Timing: {exc}")
        rep.problems += bad
        if not bad:
            good.append(n)
    extra = [n for n in entries if n not in names]
    if extra:
        rep.warnings.append(f"the cell lock has visit times no training config names: {extra}")
    rep.notes.append(f"visit times: {len(good)} of {len(names)} cells good")
    return good


def check_env_builds(defs: dict, configs: dict[str, dict], root: Path, rep: Report) -> None:
    """Each training config's env on the cell lock's files; one model shift per cell and
    scenario (svf, from the validation stream: never a set's seed) played to its end."""
    from polypanda.environments.cell_scheduler import (
        CellSchedulerConfig,
        CellSchedulerEnv,
        CellSchedulerRawEnv,
    )
    from polypanda.scheduling.cell import CONV
    from polypanda.scheduling.cell_timings import load_timings
    from polypanda.scheduling.rules import Rule
    from polypanda.scheduling.sets import VALIDATION_SEEDS
    for p, raw in configs.items():
        try:
            cfg = CellSchedulerConfig(**{k: tuple(v) if isinstance(v, list) else v
                                         for k, v in raw.items()})
            tms = load_timings(cfg.timing_cells, (), False, defs, root)
            cls = CellSchedulerEnv if cfg.visit_features else CellSchedulerRawEnv
            env = cls(cfg, timings=tms)
            seed = VALIDATION_SEEDS[0]
            for cell in env.cell_names:
                for sc in cfg.scenarios:
                    env.reset(options={"shift_seed": seed, "cell": cell, "scenario": sc,
                                       "n_modules": cfg.modules[0]})
                    svf, done, steps = Rule("svf", "imm"), False, 0
                    while not done and steps < 10 * cfg.modules[0] + 50:
                        k, src = svf(env.cell)
                        a = 2 * k + (1 if src == CONV else 0)
                        _, _, done, _, _ = env.step(a)
                        steps += 1
                    if not done:
                        rep.problems.append(f"{p}: the {cell} {sc} shift did not finish")
            rep.notes.append(f"{p}: the env builds on {len(env.cell_names)} cells; a shift per "
                             f"cell and scenario played")
        except Exception as exc:  # noqa: BLE001  (every reason is reported, nothing raised)
            rep.problems.append(f"{p} does not build on the cell lock: {exc}")


# --- 5: the skills' locks ------------------------------------------------------------------------
def check_skill_locks(defs: dict, locks: dict, runs_dir: Path, rep: Report) -> None:
    from polypanda.evaluation import v42_cell as vc
    rep.problems += vc.missing_locks(defs, locks)
    learned = vc.learned_skills(defs)
    rep.notes.append(f"skills learned in some v4.2 cell: {sorted(learned)}")
    missing_runs = []
    for skill in learned:
        lock = locks.get(skill)
        if not lock:
            continue
        if "{seed}" not in str(lock.get("run", "")):
            rep.problems.append(f"the {skill}'s lock run {lock.get('run')!r} has no {{seed}}")
        for s, pair in (lock.get("seeds") or {}).items():
            if (not isinstance(pair, list | tuple) or len(pair) != 2
                    or not all(HEX16.match(str(x)) for x in pair)):
                rep.problems.append(f"the {skill}'s lock, seed {s}: {pair!r} is not two sha256 "
                                    "prefixes of 16 hex digits")
        for s in defs.get("policy_seeds") or []:
            d = str(lock.get("run", "")).split("@")[0].format(seed=s)
            d = d[len("runs/"):] if d.startswith("runs/") else d
            if not (runs_dir / d).is_dir():
                missing_runs.append(f"{skill} seed {s} ({runs_dir / d})")
    if missing_runs:
        rep.warnings.append("locked run directories not found (read by the physics shifts "
                            f"only, not by training): {missing_runs}")


# --- 6: the sets ---------------------------------------------------------------------------------
def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def check_sets(root: Path, rep: Report) -> None:
    from polypanda.scheduling import sets as model_sets
    from polypanda.scheduling import v43_eval as ev
    dev = root / "eval_sets" / f"scheduler_dev_{model_sets.VERSION}.json"
    try:
        d = ev.load_set("dev", dev)
        rep.notes.append(f"the dev set: digest {d['digest']} (recomputed)")
    except (ValueError, OSError, KeyError) as exc:
        rep.problems.append(f"the dev set: {exc}")
    for name, blob in HELD_OUT_BLOBS.items():
        rel = f"eval_sets/scheduler_{name}_{model_sets.VERSION}.json"
        staged = git(root, "ls-files", "-s", "--", rel).stdout.split()
        if len(staged) < 2:
            rep.problems.append(f"the {name} set {rel} is not tracked")
            continue
        if staged[1] != blob:
            rep.problems.append(f"the {name} set {rel} is not the committed one (blob "
                                f"{staged[1][:12]}, committed {blob[:12]}; digest "
                                f"{ev.DIGESTS[name]})")
        if git(root, "status", "--porcelain", "--", rel).stdout.strip():
            rep.problems.append(f"the {name} set {rel} has uncommitted changes")
    rep.notes.append("the held-out sets: checked through git only, never opened "
                     f"(digests {ev.DIGESTS['final']}, {ev.DIGESTS['stretch']})")


# --- 7: pending decisions ------------------------------------------------------------------------
def check_pending(root: Path, rep: Report, files=PENDING_FILES) -> None:
    """Every setting marked so on its own line (`key: value  # PENDING USER DECISION`)."""
    for f in files:
        p = root / f
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            value, _, comment = line.partition("#")
            if PENDING in comment and value.strip():
                rep.warnings.append(f"{PENDING}: {f}:{i}: {value.strip()}")


def preflight(cells_file: Path, locks_file: Path, root: Path, runs_dir: Path,
              env_configs=ENV_CONFIGS, sets_root: Path = ROOT,
              pending_root: Path | None = None) -> Report:
    rep = Report()
    defs = yaml.safe_load(Path(cells_file).read_text()) or {}
    locks = yaml.safe_load(Path(locks_file).read_text()) or {}
    configs, unread = {}, []
    for p in env_configs:
        f = Path(p) if Path(p).is_absolute() else root / p
        try:
            cfg = yaml.safe_load(f.read_text()) or {}
            if not isinstance(cfg, dict):
                raise ValueError(f"not a mapping ({type(cfg).__name__})")
            configs[str(p)] = cfg
        except (OSError, yaml.YAMLError, ValueError) as exc:
            unread.append(str(p))
            rep.problems.append(f"{p}: the training config could not be read ({exc}): its "
                                "timing cells, training mix and loo_unload are not checked")
    check_definitions(defs, rep)
    check_unload(defs, configs, rep, unread)
    check_configs(defs, configs, rep)
    good = check_visit_times(defs, configs, root, rep)
    named = {c for cfg in configs.values() for c in cfg.get("timing_cells") or []}
    if configs and named and named <= set(good):
        check_env_builds(defs, configs, root, rep)
    check_skill_locks(defs, locks, runs_dir, rep)
    check_sets(sets_root, rep)
    check_pending(pending_root or root, rep)
    seen: set[str] = set()
    rep.warnings = [w for w in rep.warnings if not (w in seen or seen.add(w))]
    return rep


def training_configs(root: Path, explicit: list[str] | None) -> tuple[list[str], Path, str]:
    """The training configs to read, the root of the pending-decision files, and a note.
    Explicit --env-configs are used as given (relative to --root, as before). The defaults are
    v4.3's own files: under --root when --root has any of them (this repository, or a test's
    copy; one missing there is then a problem, never replaced), else this script's repository
    (--root a v4.2 tree, which has none of them)."""
    if explicit:
        return list(explicit), root, ""
    if any((root / p).exists() for p in ENV_CONFIGS):
        return list(ENV_CONFIGS), root, ""
    return ([str(ROOT / p) for p in ENV_CONFIGS], ROOT,
            f"the training configs and pending decisions read from this script's repository "
            f"({ROOT}): --root {root} has no {' / '.join(ENV_CONFIGS)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells-file", type=Path, default=ROOT / "configs" / "v42_cells.yaml")
    ap.add_argument("--locks-file", type=Path, default=ROOT / "configs" / "cell_locks.yaml")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="the directory the cell lock's files are under (and the training "
                         "configs, if it has them: see --env-configs)")
    ap.add_argument("--runs-dir", type=Path, default=None,
                    help="where the locked skills' runs are (default <root>/runs)")
    ap.add_argument("--env-configs", nargs="+", default=None,
                    help="the training configs (absolute, or relative to --root); default the "
                         "two scheduler configs, read under --root if they are there, else "
                         "from this script's own repository (--root a v4.2 tree)")
    ap.add_argument("--json", type=Path, default=None, help="also write the report here")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    env_configs, pending_root, where = training_configs(root, a.env_configs)
    rep = preflight(a.cells_file, a.locks_file, root, a.runs_dir or root / "runs",
                    env_configs, ROOT, pending_root)
    if where:
        rep.notes.insert(0, where)
    for title, items in (("notes", rep.notes), ("WARNINGS", rep.warnings),
                         ("PROBLEMS", rep.problems)):
        if items:
            print(f"{title}:\n  - " + "\n  - ".join(items))
    if a.json:
        a.json.write_text(json.dumps(rep.as_dict(), indent=1) + "\n")
    if rep.problems:
        print(f"NOT READY: {len(rep.problems)} problem(s)")
        return 1
    print("READY for training (the cell lock's inputs); next: "
          "bash scripts/train_scheduler_v43.sh --round r1 --dry-run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
