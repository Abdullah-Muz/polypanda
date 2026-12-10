"""v4.3 phase 3: the checks a scheduler training round must pass before it is launched
(scripts/train_scheduler_v43.sh runs them; docs/v4_3_plan.md section 4.5; docs/v4_3_tooling.md).

For round R (r1, r2 or r3: at most three rounds), every reason at once:
- the round's PPO config `configs/cell_scheduler_ppo_<R>.yaml` exists and is committed; pure PPO
  (algorithm ppo, task cell_scheduler; no warm start except from an earlier round of the
  scheduler itself, never a rule or demonstrations); its total steps the launcher's;
- its env config is committed, takes the cells by name from the v4.2 cell lock (no files by
  path, no PLACEHOLDER), names decision 8's cells and every leave-one-out cell the v4.2 cell
  defines (training only, 2026-12-10), and builds (the cell lock lists each cell's visit times,
  sha256 and source checked: scheduling/cell_timings.cell_lock_files);
- `docs/v4_3_targets.md` is approved (a line "*Approved by the user on <date>", as
  v4_2_targets.md's header, and no TBD left);
- the baselines (the bar, decision 4) are committed, a complete binding dev run on the seven
  evaluation cells' Timing files as the cell lock has them now (sha256).

  uv run python scripts/scheduler_round_check.py --round r1 --steps 5000000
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
                   "cell_scheduler (the raw ablation has its own launch)")
    if cfg.get("total_timesteps") != steps:
        out.append(f"{cfg_path}: {cfg.get('total_timesteps')} steps, the launcher's {steps}")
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round", required=True)
    ap.add_argument("--steps", type=int, required=True)
    a = ap.parse_args(argv)
    bad = round_problems(a.round, a.steps)
    if bad:
        print("REFUSED, round " + a.round + ":\n  - " + "\n  - ".join(bad))
        return 1
    print(f"round {a.round}: every check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
