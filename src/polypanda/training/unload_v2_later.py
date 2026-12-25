"""v4.4 plumbing (NOT pre-registered; docs/v4_4_preregistration.md sections 0 and 4 are the rules):
unload v2's rounds 2 and 3, their round sheets and the content checks scripts/launch_unload_v2.sh
--round 2|3 runs before it launches anything. It reads files only: nothing is trained, evaluated,
drawn or measured here. Round 1 is polypanda.training.unload_v2_round's.

**One change per round, committed before it trains** (section 0). Each later round's configs are
its base round's committed configs (`base`: its round, and the sha256 recorded in the sheet) with
that round's one change and nothing else; its PPO config is the base round's but the env path;
its pilot is seed 0 of its configs at the same 4M steps; its seeds 0, 1, 2. The ledger's round
counter (v44_ledger may) decides whether its pilot or seeds may start; the launcher asks it.
**The base round** (§17 B7, decided by the user on 2026-12-19: later rounds are not cumulative
across a failed round) is the last earlier round whose pilot was GO, else round 1
(`v44_ledger.later_base_round`): a round that ended at a NO-GO pilot has its change dropped, so
round 3 builds on round 1 (without round 2's narrower window) when round 2's pilot was NO-GO,
and on round 2 when round 2's pilot was GO (its seeds then failed to lock). Round 2 always builds
on round 1. The sheet's `base.round` names it; `check --ledger` refuses any other.

**Round 2** (section 4): "the rest of the narrower grip window (its lower edge along the fingers,
today -5 mm, and aimed along the pads at the camera estimate; the upper edge is round 1's G), its
values set only if round 1 fails, from round 1's dev rows, or, if round 1 ended at its pilot, from
the pilot's probe rows; its pilot gate written before it runs; probes on 783000-789999":
- the env: round 1's (`configs/cell_unload_v2.yaml`) with `action.grip_low` raised to the
  sheet's `grip_low_mm` (at or above -5 mm, below G) and `action.grip_pad` (the window along the
  pads around the camera's estimate, CellUnloadEnv.pad_offset; new, None before) set to the
  sheet's `grip_pad_mm`; `action.grip_high` stays G;
- the values' source: `change.source.kind` "pilot_probes" if round 1 ended at a NO-GO pilot,
  "dev" if at its lock reading (NO_LOCK), as the ledger says; its files (the rows the values were
  read from) committed and their sha256 in the sheet; `change.source.rule` says how the values
  were set (the text gives no formula: the user's). `rows` prints those rows' distributions, the
  inputs of that rule; it sets nothing;
- the pilot gate `configs/cell_unload_v2_r2_pilot_gate.yaml`, committed, the user's approval in
  it, its seeds in 783000-789999 (v44_gates.pilot_gate_problems).

**Round 3** (section 4): "only after place v2 locks and with the user's approval: a training
reward from place v2's critic at the hand-off". A placeholder: its sheet names the change's
fields (dotted CellUnloadConfig paths), the commit holding its code and the user's approval; it
is refused while any of them is missing, while a field does not exist in the env's config (the
change's code is not committed), or while the env differs from its base round's anywhere else.
Its pilot gate's seeds lie in 780730-780999 (§17 B8, decided by the user on 2026-12-19:
v44_seeds.UNLOAD_ROUND3, the next unassigned block, laid out as round 1's).

  python -m polypanda.training.unload_v2_later check --repo . --round 2|3 [--ledger L]
  python -m polypanda.training.unload_v2_later env --repo . --round 2   (the env round 2's
      sheet implies, printed as YAML; written by hand into configs/cell_unload_v2_r2.yaml)
  python -m polypanda.training.unload_v2_later rows <rows.json> ...    (the source rows'
      distributions and sha256, for round 2's sheet)
  python -m polypanda.training.unload_v2_later propose <rows.json> ... --low-q Q --pad-q Q \\
      [--grid 0.5] [--low-min -5] [--presented-only]   (tools6: a HOOK for the user's open
      choice B2. It prints the values a quantile rule with the user's parameters would give,
      and that rule's text. It writes nothing, and the sheet's markers stay the user's.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

from polypanda.config import placeholders
from polypanda.training import unload_v2_round as r1

SKILL = r1.SKILL
ROUNDS = (2, 3)
SEEDS = (0, 1, 2)
STEPS = r1.STEPS
SOURCE_KINDS = ("dev", "pilot_probes")
GRIP_LOW_MIN_MM = r1.GRIP_LOW_M * 1000.0          # -5 mm: the window's lower edge today


def files(rnd: int) -> dict:
    """The round's committed files (round 1's: unload_v2_round's names)."""
    if int(rnd) == 1:
        return {"env": r1.ENV, "ppo": r1.PPO, "sheet": r1.ROUND_SHEET}
    return {"env": f"configs/cell_unload_v2_r{rnd}.yaml",
            "ppo": f"configs/cell_unload_v2_r{rnd}_ppo.yaml",
            "sheet": f"configs/cell_unload_v2_r{rnd}_sheet.yaml",
            "gate": f"configs/cell_unload_v2_r{rnd}_pilot_gate.yaml",
            "sheet_template": f"configs/cell_unload_v2_r{rnd}_sheet_TEMPLATE.yaml",
            "gate_template": f"configs/cell_unload_v2_r{rnd}_pilot_gate_TEMPLATE.yaml"}


def pilot_run(rnd: int) -> str:
    return r1.pilot_run(rnd=rnd)


def seed_run(seed: int, rnd: int) -> str:
    return r1.seed_run(seed, rnd=rnd)


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- the sheet -----------------------------------------------------------------------------------
B7_RULE = ("section 0, §17 B7: the last earlier round whose pilot was GO, else round 1; a NO-GO "
           "round's change is dropped")


def base_round_of(d: dict, rnd: int) -> int | None:
    """The sheet's `base.round` (the round whose committed configs round `rnd` builds on), or None
    if it is not a whole number from 1 to rnd - 1."""
    br = (d.get("base") or {}).get("round")
    ok = isinstance(br, int) and not isinstance(br, bool) and 1 <= br < int(rnd)
    return br if ok else None


def base_ledger_problems(d: dict, st: dict, rnd: int) -> list[str]:
    """§17 B7: the sheet's base round is the one the ledger implies (later_base_round)."""
    from polypanda.evaluation.v44_ledger import later_base_round
    want = later_base_round(st, "unload_v2", rnd)
    br = base_round_of(d, rnd)
    if br == want:
        return []
    return [f"the ledger: round {rnd} builds on round {want}'s configs, not round {br}'s "
            f"({B7_RULE})"]


def sheet_problems(d: dict, rnd: int) -> list[str]:
    """What in a loaded later round's sheet disagrees with sections 0 and 4 (structure only; the
    files it names are `repo_problems`')."""
    left = placeholders(d)
    if left:
        return ["the round sheet has unfilled placeholders (a template, not a sheet): "
                + "; ".join(left)]
    bad = []
    f = files(rnd)
    if (d.get("skill"), d.get("round")) != (SKILL, rnd):
        bad.append(f"skill/round {d.get('skill')}/{d.get('round')}, not {SKILL}/{rnd}")
    if d.get("preregistration") != r1.PREREG:
        bad.append(f"preregistration {d.get('preregistration')}, not {r1.PREREG}")
    b = d.get("base") or {}
    br = base_round_of(d, rnd)
    if br is None:
        bad.append(f"base.round {b.get('round')!r}: the round whose committed configs round {rnd} "
                   f"builds on, 1 to {rnd - 1} ({B7_RULE})")
    else:
        fb = files(br)
        if (b.get("env"), b.get("ppo")) != (fb["env"], fb["ppo"]):
            bad.append(f"base {b.get('env')} {b.get('ppo')}, not round {br}'s {fb['env']} "
                       f"{fb['ppo']} (one change per round, on the base round's configs)")
    for k in ("env_sha256", "ppo_sha256"):
        v = b.get(k)
        if not (isinstance(v, str) and len(v) == 64):
            bad.append(f"base.{k}: the base round's committed file's full sha256")
    c = d.get("configs") or {}
    if (c.get("env"), c.get("ppo")) != (f["env"], f["ppo"]):
        bad.append(f"configs {c.get('env')} {c.get('ppo')}, not {f['env']} {f['ppo']}")
    if d.get("pilot_gate") != f["gate"]:
        bad.append(f"pilot_gate {d.get('pilot_gate')!r}, not {f['gate']}")
    p = d.get("pilot") or {}
    if (p.get("run"), p.get("seed"), p.get("steps")) != (pilot_run(rnd), 0, STEPS):
        bad.append(f"pilot {p}, not {pilot_run(rnd)} seed 0 {STEPS} steps")
    s = d.get("seeds") or {}
    if (list(s.get("seeds") or []), list(s.get("runs") or []), s.get("steps")) != (
            list(SEEDS), [seed_run(x, rnd) for x in SEEDS], STEPS):
        bad.append(f"seeds {s}, not {list(SEEDS)} cell_unload_v2_r{rnd}_seed* {STEPS}")
    q = d.get("resources") or {}
    if (q.get("max_processes", 99) > r1.MAX_PROCESSES
            or q.get("per_process_gb", 0) < r1.PER_PROCESS_GB
            or q.get("reserve_gb", 0) < r1.RESERVE_GB):
        bad.append(f"resources {q}: at most {r1.MAX_PROCESSES} processes, at least "
                   f"{r1.PER_PROCESS_GB} GB each and {r1.RESERVE_GB} GB kept free (section 9)")
    ch = d.get("change") or {}
    if rnd == 2:
        for k in ("grip_low_mm", "grip_pad_mm"):
            v = ch.get(k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                bad.append(f"change.{k} {v!r}: a number (mm)")
        if isinstance(ch.get("grip_pad_mm"), (int, float)) and not ch["grip_pad_mm"] > 0:
            bad.append(f"change.grip_pad_mm {ch['grip_pad_mm']}: the window along the pads is a "
                       "half-width over 0 mm")
        if isinstance(ch.get("grip_low_mm"), (int, float)) and \
                ch["grip_low_mm"] < GRIP_LOW_MIN_MM:
            bad.append(f"change.grip_low_mm {ch['grip_low_mm']}: below today's "
                       f"{GRIP_LOW_MIN_MM:g} mm (the window narrows)")
        src = ch.get("source") or {}
        if src.get("kind") not in SOURCE_KINDS:
            bad.append(f"change.source.kind {src.get('kind')!r}, not one of {SOURCE_KINDS}")
        fl = src.get("files")
        if not isinstance(fl, list) or not fl or any(
                not isinstance(x, dict) or not x.get("path") or not x.get("sha256") for x in fl):
            bad.append("change.source.files: the committed rows the values were read from, "
                       "each {path, sha256}")
        if not src.get("rule"):
            bad.append("change.source.rule: how the values were set from those rows")
    else:
        fields = ch.get("fields")
        if not isinstance(fields, list) or not fields or not all(
                isinstance(x, str) for x in fields):
            bad.append("change.fields: the env config's dotted fields round 3's change sets")
        if not (isinstance(ch.get("code_commit"), str) and len(ch["code_commit"]) == 40):
            bad.append("change.code_commit: the full commit holding the change's code")
        if not ch.get("what"):
            bad.append("change.what: the change, in words")
        if not d.get("approval"):
            bad.append("approval: the user's approval of round 3 (section 4)")
    return bad


def load_sheet(path, rnd: int) -> dict:
    d = yaml.safe_load(Path(path).read_text()) or {}
    bad = sheet_problems(d, rnd)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return d


# --- the configs ---------------------------------------------------------------------------------
def env_expected_r2(base_env, ch: dict):
    """Round 2's env from round 1's (`base_env`, CellUnloadConfig) and its sheet's change."""
    return replace(base_env, action=replace(base_env.action,
                                            grip_low=round(float(ch["grip_low_mm"]) / 1000.0, 6),
                                            grip_pad=round(float(ch["grip_pad_mm"]) / 1000.0, 6)))


def _flat(d: dict, where: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{where}.{k}" if where else str(k)
        if isinstance(v, dict):
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def env_diff(a, b) -> list[str]:
    """The dotted fields on which two CellUnloadConfig differ."""
    fa = _flat(json.loads(json.dumps(asdict(a))))
    fb = _flat(json.loads(json.dumps(asdict(b))))
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, object()) != fb.get(k, object()))


def env_fields() -> set[str]:
    from polypanda.environments.cell_unload import CellUnloadConfig
    return set(_flat(json.loads(json.dumps(asdict(CellUnloadConfig())))))


def env_problems(env, base_env, d: dict, rnd: int) -> list[str]:
    """The round's env is its base round's with its one change and nothing else."""
    ch = d["change"]
    br = base_round_of(d, rnd) or rnd - 1
    if rnd == 2:
        bad = []
        if ch["grip_low_mm"] / 1000.0 >= base_env.action.grip_high:
            bad.append(f"change.grip_low_mm {ch['grip_low_mm']} is not below round 1's G "
                       f"({base_env.action.grip_high * 1000:g} mm)")
        if base_env.action.grip_pad is not None:
            bad.append("round 1's env already has a window along the pads")
        want = env_expected_r2(base_env, ch)
        diff = env_diff(env, want)
        if diff:
            bad.append(f"{files(2)['env']} is not round 1's env with the sheet's window "
                       f"(differs in {diff[:6]})")
        return bad
    known = env_fields()
    fields = ch["fields"]
    unknown = [f for f in fields if f not in known]
    if unknown:
        return [f"change.fields {unknown}: not fields of the env's config (the change's code is "
                "not committed)"]
    diff = env_diff(env, base_env)
    if not diff:
        return [f"{files(3)['env']} is round {br}'s env (its base) unchanged: round 3 has no "
                "change"]
    extra = [k for k in diff if k not in fields]
    return [f"{files(3)['env']} differs from round {br}'s (its base) beyond change.fields: "
            f"{extra[:6]}"] if extra else []


def ppo_problems(t, base_t, rnd: int, base_rnd: int | None = None) -> list[str]:
    """The round's PPO config is its base round's (`base_rnd`; the previous round if not given)
    but the env path."""
    br = base_rnd or rnd - 1
    bad = []
    if t.env_config != files(rnd)["env"]:
        bad.append(f"{files(rnd)['ppo']}: env_config {t.env_config}, not {files(rnd)['env']}")
    if replace(t, env_config=base_t.env_config) != base_t:
        bad.append(f"{files(rnd)['ppo']} differs from round {br}'s PPO config (its base) in more "
                   "than the env path")
    return bad


def source_problems(d: dict, root: Path, ledger_state: dict | None) -> list[str]:
    """Round 2's values' source rows: committed, their sha256 the sheet's, and of the kind the
    ledger's round 1 ended with (a NO-GO pilot: its probe rows; a NO_LOCK: its dev rows)."""
    src = d["change"]["source"]
    bad = []
    for x in src["files"]:
        p = root / x["path"]
        if Path(x["path"]).is_absolute() or not p.exists():
            bad.append(f"no source rows {x['path']} in the repo")
        elif sha256_of(p) != x["sha256"]:
            bad.append(f"{x['path']}: sha256 is not the sheet's")
    if ledger_state is not None:
        u = ledger_state["unload_v2"]
        ended = ("pilot_probes" if u["pilot"].get(1) == "NO-GO" else
                 "dev" if u["lock"].get(1) == "NO_LOCK" else None)
        if ended is None:
            bad.append("the ledger: round 1 has not failed (section 4: round 2's values are set "
                       "only if round 1 fails)")
        elif src["kind"] != ended:
            bad.append(f"change.source.kind {src['kind']!r}, but round 1 ended "
                       f"{'at its pilot' if ended == 'pilot_probes' else 'at its lock reading'}"
                       f" (section 4: the values from {ended.replace('_', ' ')} rows)")
    return bad


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def repo_problems(repo, rnd: int, ledger_state: dict | None = None) -> list[str]:
    """Every content check of round `rnd`'s files under `repo` (empty: all pass)."""
    from polypanda.environments.cell_unload import CellUnloadConfig
    from polypanda.evaluation.v44_gates import pilot_gate_problems
    from polypanda.training.config import TrainConfig

    if rnd not in ROUNDS:
        return [f"round {rnd}: this module checks rounds {ROUNDS} (round 1: unload_v2_round)"]
    root = Path(repo)
    f = files(rnd)
    bad: list[str] = []
    if not (root / f["sheet"]).exists():
        return [f"no {f['sheet']}" + (f" (only its template {f['sheet_template']})"
                                     if (root / f["sheet_template"]).exists() else "")]
    try:
        d = load_sheet(root / f["sheet"], rnd)
    except (ValueError, yaml.YAMLError) as e:
        return [f"round sheet {f['sheet']} does not load: {e}"]
    br = base_round_of(d, rnd)                    # load_sheet refuses a sheet without one
    fb = files(br)
    if ledger_state is not None:
        bad += base_ledger_problems(d, ledger_state, rnd)
    for k in ("env", "ppo"):
        p = root / fb[k]
        if not p.exists():
            bad.append(f"no {fb[k]} (round {br}'s, the base)")
        elif sha256_of(p) != d["base"][f"{k}_sha256"]:
            bad.append(f"{fb[k]}: sha256 is not the sheet's base (round {br}'s configs "
                       "changed)")

    def load(what, fn, rel):
        try:
            return fn(root / rel)
        except (OSError, ValueError, TypeError, KeyError) as e:
            bad.append(f"{what} {rel} does not load: {e}")
            return None
    env = load("env config", CellUnloadConfig.from_yaml, f["env"])
    base_env = load("base env", CellUnloadConfig.from_yaml, fb["env"])
    ppo = load("PPO config", TrainConfig.from_yaml, f["ppo"])
    base_ppo = load("base PPO", TrainConfig.from_yaml, fb["ppo"])
    if env is not None and base_env is not None:
        bad += env_problems(env, base_env, d, rnd)
    if ppo is not None and base_ppo is not None:
        bad += ppo_problems(ppo, base_ppo, rnd, br)
    gp = root / f["gate"]
    if not gp.exists():
        bad.append(f"no pilot gate {f['gate']} (section 4: written before the round runs)")
    else:
        gate = yaml.safe_load(gp.read_text())
        bad += [f"the pilot gate: {b}" for b in pilot_gate_problems(gate)]
        if isinstance(gate, dict) and gate.get("round") != rnd:
            bad.append(f"the pilot gate is round {gate.get('round')}'s, not round {rnd}'s")
    if rnd == 2:
        bad += source_problems(d, root, ledger_state)
    else:
        c = d["change"]["code_commit"]
        if _git(root, "merge-base", "--is-ancestor", c, "HEAD").returncode != 0:
            bad.append(f"change.code_commit {c[:12]} is not HEAD or an ancestor of it (the "
                       "change's code is not committed)")
        if ledger_state is not None and ledger_state["place_v2"]["status"] != "locked":
            bad.append("the ledger: round 3 only after place v2 locks (section 4)")
    return bad


# --- round 2's source rows (descriptive only) ----------------------------------------------------
def _q(vals) -> dict | None:
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return None
    return {"n": int(len(v)), **{f"p{p}": round(float(np.percentile(v, p)), 3)
                                 for p in (1, 5, 10, 50, 90, 95, 99)},
            "min": round(float(v.min()), 3), "max": round(float(v.max()), 3)}


def rows_of(data: dict) -> list[dict]:
    """The rows of a dev evaluation (`rows`) or a pilot probe (`policy_rows`)."""
    return list(data.get("rows") or data.get("policy_rows") or [])


def rows_report(paths: list[str]) -> dict:
    """Per file: its sha256, and over the successful rows the grip belief along the pads (x) and
    the fingers (z), the module's true place at the unload's end, and the grip's offset and
    height (v4.2's row measures) where the rows carry them. Descriptive: the rule that sets round
    2's values from these is the user's (section 4 gives none)."""
    out = {}
    for p in paths:
        data = json.loads(Path(p).read_text())
        ok = [r for r in rows_of(data) if r.get("success")]
        rep: dict = {"sha256": sha256_of(p), "rows": len(rows_of(data)), "successes": len(ok)}
        for key, label in (("grip_belief_mm", "grip_belief"), ("true_mm", "unload_end_true")):
            if any(r.get(key) for r in ok):
                rep[f"{label}_x_mm"] = _q(r[key][0] for r in ok if r.get(key))
                rep[f"{label}_z_mm"] = _q(r[key][2] for r in ok if r.get(key))
        for key in ("height_mm", "offset_mm"):
            vals = [r.get(key) for r in ok if isinstance(r.get(key), (int, float))]
            if vals:
                rep[key] = _q(vals)
        out[str(p)] = rep
    return out


def _floor_to(v: float, grid: float) -> float:
    return round(float(np.floor(v / grid + 1e-9) * grid), 6)


def _ceil_to(v: float, grid: float) -> float:
    return round(float(np.ceil(v / grid - 1e-9) * grid), 6)


def propose_window(paths: list[str], *, low_q: float, pad_q: float, grid: float = 0.5,
                   low_min: float = GRIP_LOW_MIN_MM, presented_only: bool = False) -> dict:
    """A HOOK for the user's open choice B2 (round 2's window values; section 4 gives no rule):
    the values a quantile rule of the given parameters would put in round 2's sheet, from the
    source rows' successful rows. Every parameter is the caller's (the user's rule); nothing is
    written, and the sheet's `change.source.rule` stays the user's to write.
    - grip_low_mm: the `low_q` percentile of the grip's height over the believed centre
      (`height_mm`), rounded DOWN (toward -inf) to `grid`, and never below `low_min`;
    - grip_pad_mm: the `pad_q` percentile of |the grip's offset along the pads| (`offset_mm`),
      rounded UP to `grid`.
    Rounding is in the safe direction, as G's (section 4 item 1, section 15): a lower edge
    floored and a half-width ceiled leave the window no narrower than the quantiles.
    `presented_only`: only rows whose presentation succeeded (`present.success`); refused when
    no row carries a presentation."""
    if not (0 <= low_q <= 100 and 0 <= pad_q <= 100) or not grid > 0:
        raise ValueError("quantiles in [0, 100] and a grid over 0")
    heights, offsets, files = [], [], []
    for p in paths:
        data = json.loads(Path(p).read_text())
        ok = [r for r in rows_of(data) if r.get("success")]
        if presented_only:
            if not any(isinstance(r.get("present"), dict) for r in ok):
                raise ValueError(f"{p}: no row carries a presentation (present.success)")
            ok = [r for r in ok if (r.get("present") or {}).get("success")]
        files.append({"path": str(p), "sha256": sha256_of(p), "rows_used": len(ok)})
        heights += [float(r["height_mm"]) for r in ok
                    if isinstance(r.get("height_mm"), (int, float))]
        offsets += [abs(float(r["offset_mm"])) for r in ok
                    if isinstance(r.get("offset_mm"), (int, float))]
    if not heights or not offsets:
        raise ValueError("no successful row carries height_mm and offset_mm")
    qh = float(np.percentile(heights, low_q))
    qo = float(np.percentile(offsets, pad_q))
    low = max(_floor_to(qh, grid), float(low_min))
    pad = _ceil_to(qo, grid)
    rule = (f"grip_low_mm = the p{low_q:g} of the grip's height over the believed centre "
            f"(height_mm) over the {'successful and presented' if presented_only else 'successful'}"
            f" source rows, floored to {grid:g} mm, never below {low_min:g} mm; grip_pad_mm = the "
            f"p{pad_q:g} of |offset_mm| over the same rows, ceiled to {grid:g} mm")
    return {"PROPOSED": "a hook for the user's choice B2: nothing is written to any sheet",
            "parameters": {"low_q": low_q, "pad_q": pad_q, "grid_mm": grid, "low_min_mm": low_min,
                           "presented_only": presented_only},
            "grip_low_mm": low, "grip_pad_mm": pad,
            "quantiles_mm": {"height": round(qh, 3), "abs_offset": round(qo, 3)},
            "n": {"height": len(heights), "offset": len(offsets)},
            "rule_text": rule, "files": files,
            "note": "round 1's G bounds grip_low_mm from above (unload_v2_later check refuses a "
                    "grip_low_mm at or above G)"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check", help="check a later round's sheet, configs, gate and source")
    ck.add_argument("--repo", default=".")
    ck.add_argument("--round", type=int, choices=ROUNDS, required=True)
    ck.add_argument("--ledger", type=Path, help="the ledger (round 1's end, place v2's lock)")
    ev = sub.add_parser("env", help="print the env round 2's sheet implies (YAML)")
    ev.add_argument("--repo", default=".")
    ev.add_argument("--round", type=int, choices=(2,), default=2)
    rw = sub.add_parser("rows", help="the source rows' distributions and sha256 (round 2)")
    rw.add_argument("paths", nargs="+")
    pr = sub.add_parser("propose", help="B2's hook: the window a quantile rule of YOUR "
                                        "parameters gives (prints; writes nothing)")
    pr.add_argument("paths", nargs="+")
    pr.add_argument("--low-q", type=float, required=True, help="height_mm's percentile")
    pr.add_argument("--pad-q", type=float, required=True, help="|offset_mm|'s percentile")
    pr.add_argument("--grid", type=float, default=0.5)
    pr.add_argument("--low-min", type=float, default=GRIP_LOW_MIN_MM)
    pr.add_argument("--presented-only", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "rows":
        print(json.dumps(rows_report(a.paths), indent=1))
        return 0
    if a.cmd == "propose":
        try:
            res = propose_window(a.paths, low_q=a.low_q, pad_q=a.pad_q, grid=a.grid,
                                 low_min=a.low_min, presented_only=a.presented_only)
        except (OSError, ValueError) as e:
            print(f"REFUSE: {e}")
            return 1
        print(json.dumps(res, indent=1))
        return 0
    if a.cmd == "env":
        from polypanda.environments.cell_unload import CellUnloadConfig
        root = Path(a.repo)
        try:
            d = load_sheet(root / files(2)["sheet"], 2)
            base = CellUnloadConfig.from_yaml(root / files(1)["env"])
        except (OSError, ValueError) as e:
            print(f"REFUSE: {e}")
            return 1
        print(yaml.safe_dump(json.loads(json.dumps(asdict(env_expected_r2(base, d["change"])))),
                             sort_keys=False), end="")
        return 0
    st = None
    if a.ledger is not None:
        from polypanda.evaluation import v44_ledger as vl
        try:
            st = vl.replay(vl.read_ledger(a.ledger))
        except ValueError as e:
            print(f"REFUSE: the ledger breaks the rules: {e}")
            return 1
    bad = repo_problems(a.repo, a.round, st)
    for b in bad:
        print(f"REFUSE: {b}")
    if not bad:
        print(f"ok: unload v2 round {a.round}'s sheet, configs, pilot gate"
              + (" and source rows" if a.round == 2 else " and change"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
