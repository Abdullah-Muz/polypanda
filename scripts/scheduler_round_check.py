"""v4.3 phase 3: the checks a scheduler training round must pass before it is launched
(scripts/train_scheduler_v43.sh runs them; docs/v4_3_plan.md section 4.5; docs/v4_3_tooling.md).

For round R (r1, r2b or r3: at most three rounds; r2 was voided on 2026-12-22 without a reading
and replaced by r2b, and nothing is decided about r3: docs/v4_3_plan.md section 13), every reason
at once:
- the round's PPO config `configs/cell_scheduler_ppo_<R>.yaml` exists and is committed; pure PPO
  (algorithm ppo, task cell_scheduler; no warm start except from an earlier round of the
  scheduler itself, never a rule or demonstrations); its total steps the launcher's; its
  validation paired with svf (`eval_paired_svf` >= 1: Figure 6.1's input, decided by the user
  2026-12-11; training/scheduler_eval.py);
- round 2b's config is round 1's plus the three keys its entry fixes (`PINNED`), and each seed's
  start is the very file round 1 was judged on: the round-1 run's final checkpoint with the
  sha256 that seed's round-1 reading recorded;
- its env config is committed, takes the cells by name from the v4.2 cell lock (no files by
  path, no PLACEHOLDER), names decision 8's cells and every leave-one-out cell the v4.2 cell
  defines (training only, 2026-12-10), and builds (the cell lock lists each cell's visit times,
  sha256 and source checked: scheduling/cell_timings.cell_lock_files);
- `docs/v4_3_targets.md` is approved (a line "*Approved by the user on <date>", as
  v4_2_targets.md's header, and no TBD left);
- the baselines (the bar, decision 4) are committed, a complete binding dev run on the seven
  evaluation cells' Timing files as the cell lock has them now (sha256);
- round 2b or 3 only if the round before it MISSED on the model's development set (decided by
  the user on 2026-12-19, before any v4.3 data): its three seeds' development readings
  (`<dev-dir>/dev_cell_scheduler_<R-1>_seed<S>.json`, scripts/evaluate_scheduler_dev.py's, as
  scripts/train_scheduler_v43.sh writes them) all exist, are binding (not smoke, the dev set's
  digest, the round's judged checkpoints: round 1's final ones, round 2b's averaged
  policies, scheduling/v43_lock.judged_checkpoint), and at least one seed's binding verdict
  (`hybrid`) is a miss in a judged scenario. A round whose readings are all ties or wins is
  not followed by another.

With --raw, the raw-observation ablation of round R (decision 5: one seed, no bar;
scripts/train_scheduler_raw_v43.sh): every check of round R above but the previous-round rule,
and R the round the scheduler lock names (configs/scheduler_locks.yaml: the lock must exist;
decided by the user on 2026-12-11 and guarded since 2026-12-19); its own config
`configs/cell_scheduler_raw_ppo_<R>.yaml` committed, task cell_scheduler_raw, every other setting
round R's config's (but its env config), from scratch (no `init_from`, even if round R
warm-started: the same 5 M steps, the budget difference disclosed; decided by the user on
2026-12-19), its `eval_paired_svf` >= 1 too; its env
config committed, `visit_features: false`, every other setting round R's env config's, and
building on the cell lock.

  uv run python scripts/scheduler_round_check.py --round r1 --steps 5000000
  uv run python scripts/scheduler_round_check.py --round r2b --steps 5000000 --dev-dir <logs>
  uv run python scripts/scheduler_round_check.py --raw --round r1 --steps 5000000
Exit 0: every check passed; 1: refused (the reasons printed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from polypanda.scheduling.v43_lock import (
    ROUNDS,
    UNDECIDED_ROUNDS,
    VOID_ROUNDS,
    judged_checkpoint,
    round_of,
)

ROOT = Path(__file__).resolve().parents[1]
# What round 2b's config changes from round 1's, and to what (docs/v4_3_plan.md section 13,
# "2026-12-22: round 2 replaced"); every other key is round 1's.
PINNED = {"r2b": {"init_from": "runs/cell_scheduler_r1_seed{seed}", "init_checkpoint": "final",
                  "ppo.learning_rate_final": 1.0e-6}}
CELLS = ("fair", "v42_seed0", "v42_seed1", "v42_seed2", "v41style_seed0", "v41style_seed1",
         "v41style_seed2")                       # decision 8: the evaluation cells
TARGETS = "docs/v4_3_targets.md"


def training_cells() -> list[str]:
    """The cells a round trains on: the evaluation cells, then every leave-one-out cell the v4.2
    cell defines, per training seed (2026-12-10, five build choices, 3: training only). A loo
    cell the definitions drop (the unload's, if it stays scripted) must leave the config too."""
    from polypanda.evaluation import v42_cell as vc
    d = vc.DEFINITIONS
    loo = [f"{k}_seed{s}" for k in d["cells"] if k.startswith("loo_") for s in d["policy_seeds"]]
    return [*CELLS, *loo]
BASELINES = "results/v4/v43_baselines/dev.json"
APPROVED = re.compile(r"^\*Approved by the user on \d{4}-\d{2}-\d{2}", re.MULTILINE)
SEEDS = (0, 1, 2)                                # a round trains every seed (the launcher's)
# where the round launcher writes each seed's development reading (its $L)
DEV_DIR = Path(os.environ.get("V43_TRAIN_LOGDIR")
               or Path.home() / "scratch" / "logs" / "v43_sched_train")
LOCK = "configs/scheduler_locks.yaml"


def dev_reading_problems(d: dict, rnd: str, seed: int) -> list[str]:
    """Why `d` is not round `rnd`'s binding development reading of training seed `seed`."""
    from polypanda.scheduling.v43_eval import DIGESTS, JUDGED, JUDGED_UNIT
    out = []
    if d.get("smoke"):
        out.append("a smoke reading (PLACEHOLDER timing), not a round's")
    if d.get("set") != "dev" or d.get("set_digest") != DIGESTS["dev"]:
        out.append(f"set {d.get('set')!r} digest {d.get('set_digest')!r}, not the development "
                   f"set's {DIGESTS['dev']}")
    pol = d.get("policy") or {}
    want = f"cell_scheduler_{rnd}_seed{seed}"
    which = judged_checkpoint(rnd)
    if Path(str(pol.get("run", ""))).name != want or pol.get("checkpoint") != which:
        out.append(f"the policy read is {pol.get('run')!r}@{pol.get('checkpoint')}, not {want}"
                   f"@{which}")
    for v in JUDGED:
        if not (((d.get("judgement") or {}).get(v) or {}).get(JUDGED_UNIT) or {}).get("verdict"):
            out.append(f"no {JUDGED_UNIT} verdict in {v}")
    return out


def previous_round_problems(rnd: str, dev_dir: Path) -> list[str]:
    """Round n+1 is run only if round n misses on the model's development set (decided by the
    user on 2026-12-19): every reason it may not be armed (empty: round n's readings are
    complete and at least one seed's binding verdict is a miss in a judged scenario)."""
    from polypanda.scheduling.v43_eval import JUDGED, JUDGED_UNIT
    n = ROUNDS.index(rnd)
    if n == 0:
        return []
    prev = ROUNDS[n - 1]
    out, verdicts = [], {}
    for s in SEEDS:
        p = Path(dev_dir) / f"dev_cell_scheduler_{prev}_seed{s}.json"
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError) as exc:
            out.append(f"round {prev}'s development reading of seed {s} cannot be read ({p}: "
                       f"{type(exc).__name__}): round {rnd} needs round {prev}'s readings")
            continue
        bad = dev_reading_problems(d, prev, s)
        if bad:
            out += [f"{p}: {x}" for x in bad]
            continue
        verdicts[s] = {v: d["judgement"][v][JUDGED_UNIT]["verdict"] for v in JUDGED}
    if out:
        return out
    if not any(v == "miss" for vs in verdicts.values() for v in vs.values()):
        return [f"round {rnd}: round {prev} did not miss on the development set ({JUDGED_UNIT} "
                f"verdicts per seed {verdicts}): a further round is run only if the previous "
                "round misses there (decided by the user on 2026-12-19)"]
    return []


def pinned_problems(rnd: str, cfg: dict, root: Path) -> list[str]:
    """Round `rnd`'s config against round 1's: only the keys its entry fixes differ (`PINNED`)."""
    def flat(d: dict) -> dict:
        ppo = {f"ppo.{k}": v for k, v in (d.get("ppo") or {}).items()}
        return {**{k: v for k, v in d.items() if k != "ppo"}, **ppo}

    if rnd not in PINNED:
        return []
    first = root / "configs/cell_scheduler_ppo_r1.yaml"
    if not first.exists():
        return [f"configs/cell_scheduler_ppo_r1.yaml does not exist: round {rnd}'s config is "
                "checked against it"]
    want = {**flat(yaml.safe_load(first.read_text()) or {}), **PINNED[rnd]}
    got = flat(cfg)
    return [f"configs/cell_scheduler_ppo_{rnd}.yaml: {k} is {got.get(k)!r}, not "
            f"{want.get(k)!r} (docs/v4_3_plan.md section 13, 2026-12-22: round 1's settings "
            f"plus {sorted(PINNED[rnd])})"
            for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)]


def start_problems(rnd: str, dev_dir: Path, root: Path) -> list[str]:
    """Round `rnd`'s start: each seed's round-1 final checkpoint, the file its round-1 reading
    played (sha256 of the model and the normalization)."""
    from polypanda.scheduling.v43_eval import sha16
    if rnd not in PINNED:
        return []
    out = []
    for s in SEEDS:
        run = root / PINNED[rnd]["init_from"].format(seed=s)
        try:
            pol = json.loads((Path(dev_dir) / f"dev_cell_scheduler_r1_seed{s}.json").read_text()
                             )["policy"]
            want = [pol["model_sha256"], pol["vecnormalize_sha256"]]
            got = [sha16(run / f) for f in ("final_model.zip", "final_vecnormalize.pkl")]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            out.append(f"seed {s}'s start {run}@final cannot be checked against its round-1 "
                       f"reading ({type(exc).__name__}: {exc})")
            continue
        if got != want:
            out.append(f"seed {s}'s start {run}@final {got} is not the checkpoint round 1 was "
                       f"read on {want}")
    return out


def lock_round_problems(rnd: str, root: Path) -> list[str]:
    """The raw ablation runs against the locked round (decided by the user on 2026-12-11; the
    guard 2026-12-19): the scheduler lock exists and its `run` names round `rnd`."""
    from polypanda.scheduling.v43_lock import load_entry
    p = root / LOCK
    try:
        entry = load_entry(p) if p.exists() else None
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [f"{LOCK} cannot be read ({exc}): the raw ablation runs against the locked round"]
    if entry is None:
        return [f"no scheduler lock in {LOCK}: the raw ablation runs only against the locked "
                "round, after the lock"]
    locked = round_of(entry)
    if locked != rnd:
        return [f"round {rnd} is not the scheduler lock's round ({locked!r}, run "
                f"{entry.get('run')!r}): the raw ablation runs against the locked round"]
    return []


def paired_problems(cfg: dict, cfg_path: str) -> list[str]:
    """Figure 6.1's input: the run's validation paired with svf (`eval_paired_svf`, shifts per
    judged length, >= 1; decided by the user 2026-12-11: 10)."""
    n = cfg.get("eval_paired_svf")
    if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
        return []
    return [f"{cfg_path}: eval_paired_svf {n!r}: the validation is not paired with svf, so the "
            "run would log no input for Figure 6.1 (>= 1 shifts per length; decided by the "
            "user 2026-12-11: 10, as configs/cell_scheduler_ppo.yaml)"]


def tracked(path: str, root: Path = ROOT) -> bool:
    return subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", path],
                          capture_output=True).returncode == 0


def changed(path: str, root: Path = ROOT) -> bool:
    return bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", path],
                               capture_output=True, text=True).stdout.strip())


def committed_problems(path: str, root: Path) -> list[str]:
    if not (root / path).exists():
        return [f"{path} does not exist"]
    if not tracked(path, root):
        return [f"{path} is not committed"]
    if changed(path, root):
        return [f"{path} has uncommitted changes"]
    return []


def round_problems(rnd: str, steps: int, root: Path = ROOT, build: bool = True,
                   dev_dir: Path | None = None, arming: bool = True) -> list[str]:
    """Every reason round `rnd` may not launch (the module doc). `arming`: with the rule that
    round n+1 needs round n's development miss (the ablation's check of round R skips it)."""
    if rnd in VOID_ROUNDS:
        return [f"round {rnd!r} was voided on 2026-12-22 without a reading and replaced by r2b "
                "(docs/v4_3_plan.md section 13): it is never run again"]
    if rnd not in ROUNDS:
        return [f"round {rnd!r}: at most three rounds, {ROUNDS} (section 4.5)"]
    if rnd in UNDECIDED_ROUNDS:
        return [f"round {rnd!r}: nothing is decided about it: it needs its own dated entry in "
                "docs/v4_3_plan.md section 13 before it trains (2026-12-22), and that entry's "
                "settings in scheduling/v43_lock and here"]
    dev_dir = DEV_DIR if dev_dir is None else dev_dir
    out = previous_round_problems(rnd, dev_dir) + start_problems(rnd, dev_dir, root) if arming \
        else []
    cfg_path = f"configs/cell_scheduler_ppo_{rnd}.yaml"
    bad = committed_problems(cfg_path, root)
    if bad:
        return out + bad
    cfg = yaml.safe_load((root / cfg_path).read_text())
    if cfg.get("algorithm") != "ppo":
        out.append(f"{cfg_path}: algorithm {cfg.get('algorithm')!r}, pure PPO only")
    if cfg.get("task") != "cell_scheduler":
        out.append(f"{cfg_path}: task {cfg.get('task')!r}, the judged scheduler is "
                   "cell_scheduler (the raw ablation has its own launcher, --raw)")
    if cfg.get("total_timesteps") != steps:
        out.append(f"{cfg_path}: {cfg.get('total_timesteps')} steps, the launcher's {steps}")
    out += paired_problems(cfg, cfg_path)
    out += pinned_problems(rnd, cfg, root)
    init = cfg.get("init_from")
    if init is not None and "cell_scheduler_r" not in str(init):
        out.append(f"{cfg_path}: init_from {init!r}: only an earlier round of the scheduler "
                   "(no rule, no demonstrations)")
    env_path = cfg.get("env_config", "")
    env_bad = committed_problems(env_path, root)
    out += env_bad
    if not env_bad:
        env = yaml.safe_load((root / env_path).read_text())
        before = len(out)
        if env.get("timing_files"):
            out.append(f"{env_path}: Timing files by path; the cells come from the cell lock")
        if env.get("allow_placeholder"):
            out.append(f"{env_path}: allow_placeholder (PLACEHOLDER timing is for tests)")
        want = training_cells()
        if list(env.get("timing_cells") or ()) != want:
            out.append(f"{env_path}: cells {env.get('timing_cells')}, not {want} (decision 8's "
                       "and every leave-one-out cell configs/v42_cells.yaml defines: 2026-12-10)")
        if build and len(out) == before:
            try:
                from polypanda.environments.cell_scheduler import (
                    CellSchedulerConfig,
                    CellSchedulerEnv,
                )
                CellSchedulerEnv(CellSchedulerConfig.from_yaml(root / env_path))
            except (RuntimeError, ValueError, OSError) as exc:
                out.append(f"{env_path} does not build: {exc}")
    out += committed_problems(TARGETS, root)
    if (root / TARGETS).exists():
        text = (root / TARGETS).read_text()
        if "TBD" in text:
            out.append(f"{TARGETS} still holds TBD: the targets are not filled in")
        if not APPROVED.search(text):
            out.append(f"{TARGETS} does not say it was approved by the user (a line "
                       "\"*Approved by the user on <YYYY-MM-DD>\", as v4_2_targets.md's)")
    out += committed_problems(BASELINES, root)
    if (root / BASELINES).exists():
        b = json.loads((root / BASELINES).read_text())
        if b.get("smoke") or not b.get("complete") or not b.get("bar"):
            out.append(f"{BASELINES} is not a complete binding run with a bar")
        if sorted(b.get("cells") or {}) != sorted(CELLS):
            out.append(f"{BASELINES} ran cells {sorted(b.get('cells') or {})}, decision 8's "
                       f"{sorted(CELLS)}")
        else:
            try:
                from polypanda.scheduling.v43_eval import resolve_cells
                now = {c.name: c.sha256 for c in resolve_cells(list(CELLS), root=root)}
                then = {c: v["sha256"] for c, v in b["cells"].items()}
                if now != then:
                    out.append(f"{BASELINES} ran other Timing files than the cell lock's now")
            except (RuntimeError, ValueError, OSError) as exc:
                out.append(f"the cell lock: {exc}")
    return out


RAW_TASK = "cell_scheduler_raw"
RAW_OWN = ("task", "env_config", "init_from")    # the ablation's own settings; the rest round R's


def _differ(a: dict, b: dict, own) -> list[str]:
    return sorted(k for k in set(a) | set(b) if k not in own and a.get(k) != b.get(k))


def raw_problems(rnd: str, steps: int, root: Path = ROOT, build: bool = True) -> list[str]:
    """The raw-observation ablation of round R (decision 5: one seed, no bar), every reason at
    once: round R's own checks (`round_problems`), then the ablation's config and env config
    (the module doc)."""
    out = round_problems(rnd, steps, root, build, arming=False)
    if rnd not in ROUNDS:
        return out
    out += lock_round_problems(rnd, root)
    main_path = f"configs/cell_scheduler_ppo_{rnd}.yaml"
    raw_path = f"configs/cell_scheduler_raw_ppo_{rnd}.yaml"
    bad = committed_problems(raw_path, root)
    out += bad
    if bad:
        return out
    raw = yaml.safe_load((root / raw_path).read_text()) or {}
    main = (yaml.safe_load((root / main_path).read_text()) or {}) if (root / main_path).exists() \
        else {}
    before = len(out)
    if raw.get("task") != RAW_TASK:
        out.append(f"{raw_path}: task {raw.get('task')!r}, the ablation's is {RAW_TASK}")
    out += paired_problems(raw, raw_path)
    init = raw.get("init_from")
    if init is not None:
        out.append(f"{raw_path}: init_from {init!r}: the raw ablation trains from scratch, the "
                   "same 5 M steps, even if the locked round warm-started (decided by the user "
                   "on 2026-12-19)")
    if main:
        diff = _differ(main, raw, RAW_OWN)
        if diff:
            out.append(f"{raw_path} differs from {main_path} in {diff}: the ablation is round "
                       f"{rnd}'s PPO run with the raw observation, nothing else")
    env_path = raw.get("env_config", "")
    env_bad = committed_problems(env_path, root)
    out += env_bad
    if env_bad:
        return out
    env = yaml.safe_load((root / env_path).read_text()) or {}
    if env.get("visit_features") is not False:
        out.append(f"{env_path}: visit_features {env.get('visit_features')!r}, the ablation's is "
                   "false (decision 5)")
    main_env = main.get("env_config", "")
    if main_env and (root / main_env).exists():
        diff = _differ(yaml.safe_load((root / main_env).read_text()) or {}, env,
                       ("visit_features",))
        if diff:
            out.append(f"{env_path} differs from {main_env} in {diff}: the ablation's env is "
                       "round R's without the expected visit times, nothing else")
    if build and len(out) == before:
        try:
            from polypanda.environments.cell_scheduler import (
                CellSchedulerConfig,
                CellSchedulerRawEnv,
            )
            CellSchedulerRawEnv(CellSchedulerConfig.from_yaml(root / env_path))
        except (RuntimeError, ValueError, OSError) as exc:
            out.append(f"{env_path} does not build: {exc}")
    return out


def raw_budget_note(rnd: str, root: Path = ROOT) -> str:
    """The budget difference to disclose beside the ablation's reading (decided by the user on
    2026-12-19), or "" if round `rnd` trained from scratch too."""
    def cfg_of(r: str) -> dict:
        p = root / f"configs/cell_scheduler_ppo_{r}.yaml"
        return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}

    first = cfg_of(rnd)
    if first.get("init_from") is None:
        return ""
    chain, total, cur = [], 0, rnd
    while cur and cur not in chain:
        cfg = cfg_of(cur)
        chain.append(cur)
        total += int(cfg.get("total_timesteps") or 0)
        m = re.search(r"cell_scheduler_(r\d+[a-z]?)_seed", str(cfg.get("init_from") or ""))
        cur = m.group(1) if m else None
    own = int(first.get("total_timesteps") or 0)
    return (f"DISCLOSE: the locked round {rnd} warm-started ({' <- '.join(chain)}): its policy "
            f"trained {total:,} PPO steps, the raw ablation {own:,} "
            "from scratch (decided by the user on 2026-12-19): state the difference beside the "
            "ablation's reading")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--raw", action="store_true",
                    help="the raw-observation ablation of the round (decision 5)")
    ap.add_argument("--dev-dir", type=Path, default=DEV_DIR,
                    help="where the rounds' development readings are (the launcher's logs)")
    a = ap.parse_args(argv)
    what = f"the raw ablation of round {a.round}" if a.raw else f"round {a.round}"
    bad = (raw_problems(a.round, a.steps) if a.raw
           else round_problems(a.round, a.steps, dev_dir=a.dev_dir))
    if bad:
        print(f"REFUSED, {what}:\n  - " + "\n  - ".join(bad))
        return 1
    print(f"{what}: every check passed")
    if a.raw:
        note = raw_budget_note(a.round)
        if note:
            print(note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
