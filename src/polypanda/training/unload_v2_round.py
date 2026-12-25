"""v4.4 plumbing (NOT pre-registered; docs/v4_4_preregistration.md section 4 is the rule): unload v2
round 1's round sheet, B2's configs as brought from `v42-unload-r2`, and the content checks
scripts/launch_unload_v2.sh runs before it launches anything. It reads files only: nothing is
trained, evaluated, drawn or measured here.

**B2's configs** (section 4: "`configs/cell_unload_v2.yaml` = `cell_unload_r3b2.yaml` (from
`v42-unload-r2`, sha256 recorded)"): `configs/cell_unload_r3b2.yaml` and
`configs/cell_unload_ppo_r3b2.yaml`, byte for byte `v42-unload-r2`'s (its config commit 02a5ba0,
the branch at 049f66c); their sha256 are B2_SHA256 below and the round sheet's `b2`.

**Round 1's configs** (section 4):
- `configs/cell_unload_v2.yaml` = `configs/cell_unload_v2_r1_TEMPLATE.yaml` with G in
  `action.grip_high` (m), and nothing else changed; that is B2's env with the one coupled change:
  `action.grip_high` G (from +20 mm; G on the 0.5 mm grid within the window, -5 to +20 mm), the
  twist cost (`reward.twist` 1.5, `twist_free_deg` 1, `twist_cap` 3), the success bonus 13, the
  hand-off z term off;
- `configs/cell_unload_v2_ppo.yaml` = `cell_unload_ppo_r3b2.yaml` but the env path (4M steps, the
  rate 1e-4 decayed to 0, 4 envs), from `configs/cell_unload_v2_ppo_TEMPLATE.yaml`;
- G committed with them: the round sheet names G (mm) and the sweep's reading
  (scripts/measure_unload_g.py's output, committed), whose verdict is "G" and whose `G_mm` is the
  sheet's and the env's (section 4 item 1 as changed on 2026-12-18, section 15: G = min(g*, the
  close median at g* rounded down to 0.5 mm); unload_g.select_g is the rule's code, not re-run
  here).

**The round sheet** (`configs/cell_unload_v2_r1_sheet.yaml`, filled from
`configs/cell_unload_v2_r1_sheet_TEMPLATE.yaml`): the runs, the seeds, the steps, B2's sha256, G
and its reading, the machine's cap. A placeholder left refuses it.

  python -m polypanda.training.unload_v2_round prereg - < docs/v4_4_preregistration.md
  python -m polypanda.training.unload_v2_round check --repo . [--mode pilot|seeds]
  python -m polypanda.training.unload_v2_round b2 --repo .       (B2's sha256 only)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from polypanda.config import from_dict, placeholders, refuse_placeholders
from polypanda.training.place_v2_round import PREREG, prereg_problems

ROUND = 1
SKILL = "cell_unload_v2"
B2_BRANCH = "v42-unload-r2"
B2_ENV = "configs/cell_unload_r3b2.yaml"
B2_PPO = "configs/cell_unload_ppo_r3b2.yaml"
# sha256 of B2's two configs on v42-unload-r2 (049f66c; both last changed at 02a5ba0)
B2_SHA256 = {B2_ENV: "9c5794f5898a282d222ec475f1addcd7da9314c5897becb49d21dc0f12232473",
             B2_PPO: "3907bf2da791575656b0d1e51c5a6a6a4e2a5293b0801194290f122c22b5740d"}
ENV = "configs/cell_unload_v2.yaml"                   # section 4's names
PPO = "configs/cell_unload_v2_ppo.yaml"
ENV_TEMPLATE = "configs/cell_unload_v2_r1_TEMPLATE.yaml"
PPO_TEMPLATE = "configs/cell_unload_v2_ppo_TEMPLATE.yaml"
ROUND_SHEET = "configs/cell_unload_v2_r1_sheet.yaml"
SHEET_TEMPLATE = "configs/cell_unload_v2_r1_sheet_TEMPLATE.yaml"
SEEDS = (0, 1, 2)
PILOT_SEED = 0
STEPS = 4_000_000                                     # section 4: the pilot and the seeds
LR, LR_FINAL, N_ENVS = 1e-4, 0.0, 4
# section 4 (option (a), the user 2026-12-18; the bonus 10 -> 13, option (i))
SUCCESS_BONUS = 13.0
TWIST = {"twist": 1.5, "twist_free_deg": 1.0, "twist_cap": 3.0}
B2_GRIP_HIGH_M = 0.02                                 # B2's window's upper edge, +20 mm
GRIP_LOW_M = -0.005                                   # the window's lower edge, -5 mm
G_GRID_MM = 0.5
# section 9: at most two processes at once, 3.5 GB each plus 3 GB free
PER_PROCESS_GB, RESERVE_GB, MAX_PROCESSES = 3.5, 3.0, 2


def pilot_run(seed: int = PILOT_SEED, rnd: int = ROUND) -> str:
    return f"cell_unload_v2_r{rnd}_pilot_seed{seed}"


def seed_run(seed: int, rnd: int = ROUND) -> str:
    return f"cell_unload_v2_r{rnd}_seed{seed}"


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- the round sheet -----------------------------------------------------------------------------
@dataclass(frozen=True)
class B2Spec:
    branch: str
    env: str
    env_sha256: str
    ppo: str
    ppo_sha256: str


@dataclass(frozen=True)
class RoundConfigs:
    env: str
    ppo: str


@dataclass(frozen=True)
class GSpec:
    mm: float                 # G, mm over the believed centre (action.grip_high = mm / 1000)
    reading: str              # scripts/measure_unload_g.py's output, committed


@dataclass(frozen=True)
class PilotSpec:
    run: str
    seed: int
    steps: int


@dataclass(frozen=True)
class SeedsSpec:
    seeds: tuple[int, ...]
    runs: tuple[str, ...]
    steps: int


@dataclass(frozen=True)
class Resources:
    per_process_gb: float
    reserve_gb: float
    max_processes: int


@dataclass(frozen=True)
class UnloadV2Round:
    skill: str
    round: int
    preregistration: str
    b2: B2Spec
    configs: RoundConfigs
    g: GSpec
    pilot: PilotSpec
    seeds: SeedsSpec
    resources: Resources


def g_problems(g_mm) -> list[str]:
    """Why `g_mm` cannot be G (section 4 item 1): a number on the 0.5 mm grid, within the window
    (at or above its lower edge, -5 mm; at or below B2's +20 mm: G only lowers the edge)."""
    try:
        g = float(g_mm)
    except (TypeError, ValueError):
        return [f"G {g_mm!r} is not a number (mm)"]
    bad = []
    if not math.isfinite(g) or not GRIP_LOW_M * 1000 <= g <= B2_GRIP_HIGH_M * 1000:
        bad.append(f"G {g} mm outside the window, {GRIP_LOW_M * 1000:g} to "
                   f"{B2_GRIP_HIGH_M * 1000:g} mm (G only lowers the edge; below -5 mm nothing "
                   "trains and the user decides)")
    elif abs(g / G_GRID_MM - round(g / G_GRID_MM)) > 1e-9:
        bad.append(f"G {g} mm is not on the 0.5 mm grid")
    return bad


def round_problems(r: UnloadV2Round) -> list[str]:
    """What in a loaded round sheet disagrees with section 4 (empty: nothing)."""
    bad = []
    if r.skill != SKILL or r.round != ROUND:
        bad.append(f"skill/round {r.skill}/{r.round}, not {SKILL}/{ROUND}")
    if r.preregistration != PREREG:
        bad.append(f"preregistration {r.preregistration}, not {PREREG}")
    b = r.b2
    if (b.branch, b.env, b.ppo) != (B2_BRANCH, B2_ENV, B2_PPO):
        bad.append(f"b2 {b.branch} {b.env} {b.ppo}, not {B2_BRANCH} {B2_ENV} {B2_PPO}")
    if (b.env_sha256, b.ppo_sha256) != (B2_SHA256[B2_ENV], B2_SHA256[B2_PPO]):
        bad.append("b2's sha256 are not v42-unload-r2's (B2_SHA256)")
    if (r.configs.env, r.configs.ppo) != (ENV, PPO):
        bad.append(f"configs {dataclasses.astuple(r.configs)}, not {(ENV, PPO)}")
    bad += g_problems(r.g.mm)
    if not str(r.g.reading).endswith(".json") or Path(str(r.g.reading)).is_absolute():
        bad.append(f"g.reading {r.g.reading!r}: the sweep's reading, a .json path in the repo")
    p = r.pilot
    if (p.run, p.seed, p.steps) != (pilot_run(), PILOT_SEED, STEPS):
        bad.append(f"pilot {p.run} seed {p.seed} {p.steps} steps, not {pilot_run()} seed "
                   f"{PILOT_SEED} {STEPS}")
    s = r.seeds
    if (tuple(s.seeds), tuple(s.runs), s.steps) != (SEEDS, tuple(seed_run(x) for x in SEEDS),
                                                    STEPS):
        bad.append(f"seeds {s.seeds} {s.runs} {s.steps}, not {SEEDS} cell_unload_v2_r1_seed* "
                   f"{STEPS}")
    q = r.resources
    if q.max_processes > MAX_PROCESSES or q.per_process_gb < PER_PROCESS_GB \
            or q.reserve_gb < RESERVE_GB:
        bad.append(f"resources {dataclasses.astuple(q)}: at most {MAX_PROCESSES} processes, at "
                   f"least {PER_PROCESS_GB} GB each and {RESERVE_GB} GB kept free (section 9)")
    return bad


def load_round(path: str | Path) -> UnloadV2Round:
    """The round sheet, or ValueError: a placeholder left, a key unknown or missing, or a value
    section 4 does not allow."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    refuse_placeholders(data, path)
    try:
        r = from_dict(UnloadV2Round, data)
    except TypeError as e:
        raise ValueError(f"{path}: {e}") from e
    bad = round_problems(r)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return r


# --- B2, the configs, G --------------------------------------------------------------------------
def b2_problems(root: str | Path) -> list[str]:
    """Why B2's two configs under `root` are not v42-unload-r2's, byte for byte (empty: they
    are)."""
    bad = []
    for rel, want in B2_SHA256.items():
        p = Path(root) / rel
        if not p.exists():
            bad.append(f"no {rel} (B2's, from {B2_BRANCH})")
        elif sha256_of(p) != want:
            bad.append(f"{rel}: sha256 {sha256_of(p)[:16]}..., not {B2_BRANCH}'s {want[:16]}...")
    return bad


def env_expected(template: dict, g_mm: float) -> dict:
    """The env template's data with G (m) in action.grip_high: what configs/cell_unload_v2.yaml
    must load as."""
    d = json.loads(json.dumps(template))
    d["action"]["grip_high"] = round(float(g_mm) / 1000.0, 6)
    return d


def env_problems(env, b2, g_mm: float | None) -> list[str]:
    """Section 4's one coupled change, field by field: `env` (CellUnloadConfig) is `b2` but
    action.grip_high G, the twist cost, the success bonus 13; the hand-off z term off."""
    bad = []
    if g_mm is not None and abs(env.action.grip_high - float(g_mm) / 1000.0) > 1e-9:
        bad.append(f"action.grip_high {env.action.grip_high} m, not G {g_mm} mm")
    if env.reward.success != SUCCESS_BONUS:
        bad.append(f"reward.success {env.reward.success}, not {SUCCESS_BONUS} (section 4 (3))")
    for k, v in TWIST.items():
        if getattr(env.reward, k) != v:
            bad.append(f"reward.{k} {getattr(env.reward, k)}, not {v} (section 4 (2))")
    if env.reward.handoff_z_mode != "off":
        bad.append(f"reward.handoff_z_mode {env.reward.handoff_z_mode!r}, not off (section 4)")
    back = replace(env, action=replace(env.action, grip_high=b2.action.grip_high),
                   reward=replace(env.reward, success=b2.reward.success,
                                  **{k: getattr(b2.reward, k) for k in TWIST}))
    if back != b2:
        bad.append(f"{ENV} differs from {B2_ENV} in more than G, the twist cost and the bonus")
    if b2.action.grip_high != B2_GRIP_HIGH_M:
        bad.append(f"B2's window's upper edge {b2.action.grip_high} m, not +20 mm")
    return bad


def ppo_problems(t, b2t) -> list[str]:
    """`configs/cell_unload_v2_ppo.yaml` (TrainConfig `t`) is B2's PPO config `b2t` but the env
    path: 4M steps, the rate 1e-4 decayed to 0, 4 envs."""
    bad = []
    if t.env_config != ENV:
        bad.append(f"{PPO}: env_config {t.env_config}, not {ENV}")
    if (t.total_timesteps, t.ppo.learning_rate, t.ppo.learning_rate_final, t.n_envs) != (
            STEPS, LR, LR_FINAL, N_ENVS):
        bad.append(f"{PPO}: {t.total_timesteps} steps, rate {t.ppo.learning_rate} -> "
                   f"{t.ppo.learning_rate_final}, {t.n_envs} envs; not section 4's 4M, 1e-4 -> 0, "
                   "4")
    if replace(t, env_config=b2t.env_config) != b2t:
        bad.append(f"{PPO} differs from {B2_PPO} in more than the env path")
    return bad


def g_reading_problems(reading: dict, g_mm: float) -> list[str]:
    """The committed sweep (scripts/measure_unload_g.py's output) gives G = `g_mm`: its reading's
    verdict "G" and its G_mm the same (unload_g.select_g; a rehearsal has no G)."""
    rd = reading.get("reading") if isinstance(reading.get("reading"), dict) else reading
    bad = []
    if reading.get("rehearsal"):
        bad.append("the G reading is a rehearsal's")
    if rd.get("verdict") != "G":
        bad.append(f"the G reading's verdict is {rd.get('verdict')!r}, not 'G' (no G: nothing "
                   "trains)")
    elif rd.get("G_mm") is None or abs(float(rd["G_mm"]) - float(g_mm)) > 1e-9:
        bad.append(f"the G reading's G_mm {rd.get('G_mm')} is not the round sheet's {g_mm} mm")
    return bad


def repo_problems(repo: str | Path, mode: str = "pilot") -> list[str]:
    """Every content check of round 1's files under `repo` (empty: all pass): B2's configs
    byte-for-byte; the round sheet; the env config the template filled with G, and B2's but for
    section 4's change; the PPO config B2's but the env path; G's committed reading."""
    from polypanda.environments.cell_unload import CellUnloadConfig
    from polypanda.training.config import TrainConfig

    root = Path(repo)
    bad: list[str] = b2_problems(root)

    def load(what, fn, rel):
        p = root / rel
        if not p.exists():
            tmpl = {ENV: ENV_TEMPLATE, PPO: PPO_TEMPLATE, ROUND_SHEET: SHEET_TEMPLATE}.get(rel)
            bad.append(f"no {rel}" + (f" (only its template {tmpl})" if tmpl and
                                      (root / tmpl).exists() else ""))
            return None
        try:
            return fn(p)
        except (ValueError, TypeError, KeyError) as e:
            bad.append(f"{what} {rel} does not load: {e}")
            return None

    r = load("round sheet", load_round, ROUND_SHEET)
    env = load("env config", CellUnloadConfig.from_yaml, ENV)
    ppo = load("PPO config", TrainConfig.from_yaml, PPO)
    b2 = load("B2's env", CellUnloadConfig.from_yaml, B2_ENV)
    b2t = load("B2's PPO", TrainConfig.from_yaml, B2_PPO)
    g_mm = r.g.mm if r is not None else None
    if env is not None and b2 is not None:
        bad += env_problems(env, b2, g_mm)
    if env is not None and g_mm is not None and (root / ENV_TEMPLATE).exists():
        tmpl = yaml.safe_load((root / ENV_TEMPLATE).read_text())
        left = [p for p in placeholders(tmpl) if not p.startswith("action.grip_high:")]
        if left:
            bad.append(f"{ENV_TEMPLATE}: placeholders other than G: {left}")
        elif from_dict(CellUnloadConfig, env_expected(tmpl, g_mm)) != env:
            bad.append(f"{ENV} is not {ENV_TEMPLATE} with G {g_mm} mm in action.grip_high")
    if ppo is not None and b2t is not None:
        bad += ppo_problems(ppo, b2t)
    if r is not None:
        rp = root / r.g.reading
        if not rp.exists():
            bad.append(f"no G reading {r.g.reading} (G's sweep, committed with the configs)")
        else:
            try:
                bad += g_reading_problems(json.loads(rp.read_text()), r.g.mm)
            except (ValueError, TypeError, AttributeError) as e:
                bad.append(f"the G reading {r.g.reading} does not read: {e}")
    if mode not in ("pilot", "seeds"):
        bad.append(f"mode {mode}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prereg", help="check a pre-registration's text (a path, or - for stdin)")
    pr.add_argument("path")
    ck = sub.add_parser("check", help="check round 1's sheet, configs, B2's and G under --repo")
    ck.add_argument("--repo", default=".")
    ck.add_argument("--mode", default="pilot", choices=("pilot", "seeds"))
    b2 = sub.add_parser("b2", help="B2's configs' sha256 against v42-unload-r2's")
    b2.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    if a.cmd == "prereg":
        text = sys.stdin.read() if a.path == "-" else Path(a.path).read_text()
        bad, what = prereg_problems(text), "the pre-registration's text"
    elif a.cmd == "b2":
        bad, what = b2_problems(a.repo), f"B2's configs are {B2_BRANCH}'s"
    else:
        bad, what = repo_problems(a.repo, a.mode), f"unload v2 round {ROUND}'s sheet, configs, " \
                                                   "B2's and G"
    for b in bad:
        print(f"REFUSE: {b}")
    if not bad:
        print(f"ok: {what}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
