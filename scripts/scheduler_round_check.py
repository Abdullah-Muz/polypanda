"""v4.3 phase 3: the checks a scheduler training round must pass before it is launched
(scripts/train_scheduler_v43.sh runs them; docs/v4_3_plan.md section 4.5; docs/v4_3_tooling.md).

For round R (r1, r2 or r3: at most three rounds), every reason at once:
- the round's PPO config `configs/cell_scheduler_ppo_<R>.yaml` exists and is committed; pure PPO
  (algorithm ppo, task cell_scheduler; no warm start except from an earlier round of the
  scheduler itself, never a rule or demonstrations); its total steps the launcher's; its
  validation paired with svf (`eval_paired_svf` >= 1: Figure 6.1's input, decided by the user
  2026-12-11; training/scheduler_eval.py);
- its env config is committed, takes the cells by name from the v4.2 cell lock (no files by
  path, no PLACEHOLDER), names decision 8's cells and every leave-one-out cell the v4.2 cell
  defines (training only, 2026-12-10), and builds (the cell lock lists each cell's visit times,
  sha256 and source checked: scheduling/cell_timings.cell_lock_files);
- `docs/v4_3_targets.md` is approved (a line "*Approved by the user on <date>", as
  v4_2_targets.md's header, and no TBD left);
- the baselines (the bar, decision 4) are committed, a complete binding dev run on the seven
  evaluation cells' Timing files as the cell lock has them now (sha256).

With --raw, the raw-observation ablation of round R (decision 5: one seed, no bar;
scripts/train_scheduler_raw_v43.sh): every check of round R above, and its own config
`configs/cell_scheduler_raw_ppo_<R>.yaml` committed, task cell_scheduler_raw, every other setting
round R's config's (but its env config, and a warm start only from an earlier ablation), its
`eval_paired_svf` >= 1 too; its env
config committed, `visit_features: false`, every other setting round R's env config's, and
building on the cell lock.

  uv run python scripts/scheduler_round_check.py --round r1 --steps 5000000
  uv run python scripts/scheduler_round_check.py --raw --round r1 --steps 5000000
Exit 0: every check passed; 1: refused (the reasons printed).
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
ROUNDS = ("r1", "r2", "r3")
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


def round_problems(rnd: str, steps: int, root: Path = ROOT, build: bool = True) -> list[str]:
    if rnd not in ROUNDS:
        return [f"round {rnd!r}: at most three rounds, {ROUNDS} (section 4.5)"]
    out = []
    cfg_path = f"configs/cell_scheduler_ppo_{rnd}.yaml"
    out += committed_problems(cfg_path, root)
    if out:
        return out
    cfg = yaml.safe_load((root / cfg_path).read_text())
    if cfg.get("algorithm") != "ppo":
        out.append(f"{cfg_path}: algorithm {cfg.get('algorithm')!r}, pure PPO only")
    if cfg.get("task") != "cell_scheduler":
        out.append(f"{cfg_path}: task {cfg.get('task')!r}, the judged scheduler is "
                   "cell_scheduler (the raw ablation has its own launcher, --raw)")
    if cfg.get("total_timesteps") != steps:
        out.append(f"{cfg_path}: {cfg.get('total_timesteps')} steps, the launcher's {steps}")
    out += paired_problems(cfg, cfg_path)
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
    out = round_problems(rnd, steps, root, build)
    if rnd not in ROUNDS:
        return out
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
    if init is not None and "cell_scheduler_raw_r" not in str(init):
        out.append(f"{raw_path}: init_from {init!r}: only an earlier round of the raw ablation")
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--raw", action="store_true",
                    help="the raw-observation ablation of the round (decision 5)")
    a = ap.parse_args(argv)
    what = f"the raw ablation of round {a.round}" if a.raw else f"round {a.round}"
    bad = (raw_problems if a.raw else round_problems)(a.round, a.steps)
    if bad:
        print(f"REFUSED, {what}:\n  - " + "\n  - ".join(bad))
        return 1
    print(f"{what}: every check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
