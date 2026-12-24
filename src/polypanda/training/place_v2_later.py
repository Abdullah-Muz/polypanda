"""v4.4 plumbing (NOT pre-registered; docs/v4_4_preregistration.md sections 0 and 3 are the rules):
place v2's rounds 2 and 3, their round sheets and the content checks scripts/launch_place_v2.sh
--round 2|3 runs before it launches anything. It reads files only: nothing is trained, evaluated,
drawn or measured here. Round 1 is polypanda.training.place_v2_round's. Mirrors
polypanda.training.unload_v2_later (docs/v4_4_code_notes_tools5.md).

**One change per round, committed before it trains** (section 0). Each later round's configs are
its base round's committed configs (`base`: its round, and the sha256 of the env, the PPO config
and the pilot's PPO config recorded in the sheet) with that round's one change and nothing else:
its env the base env but the change, its PPO and pilot configs the base ones but the env path.
**The base round** (§17 B7, decided by the user on 2026-12-19: later rounds are not cumulative
across a failed round) is the last earlier round whose pilot was GO, else round 1
(`v44_ledger.later_base_round`): a round that ended at a NO-GO pilot has its change dropped, so
round 3 builds on round 1 when round 2's pilot was NO-GO, and on round 2 when round 2's pilot was
GO (its seeds then failed to lock). Round 2 always builds on round 1. The sheet's `base.round`
names it; `check --ledger` refuses any other. Its
pilot seed 0 of its configs, its seeds 0, 1, 2 at the pilot's length (section 3: "the seeds train
the pilot's length"); the training pool the same file with round 1's digest. The ledger's round
counter (v44_ledger may) decides whether its pilot or seeds may start; the launcher asks it.

**Round 2** (section 3: "round 2's candidate change is the release interlock (e2)", decided by the
user 2026-12-12; section 0: "place v2's round 2 change stays the pre-named interlock (e2)"): the
env's `release_over_pocket` (CellPlaceConfig; None before) set to the sheet's
`change.release_over_pocket_mm` / 1000. e2 as docs/v4_2_place_r2.md section 9 item 1 names it: "the
tray's interlock could also require the module believed within a few mm of the believed pocket's
centre in x and y". Its value is pinned at 3.0 mm (E2_RELEASE_OVER_POCKET_MM; section 3, §17 B9,
decided by the user on 2026-12-19): the sheet must carry exactly that value.
Or, only under a dated amendment (docs/v4_4_amendment_1.md, 2026-12-24), the bin's waiting cost
instead of e2 (`change.bin_wait`, the env's training-only `reward.bin_wait`): its value is
R2_BIN_WAIT, the sheet names the amendment's file, which must be in the repo, and the user's
approval, dated and naming that value. A sheet with both changes is refused.

**Round 3** (section 3: "round 3's change is committed before it trains"): a placeholder. Its
sheet names the change's fields (dotted, `env.<CellPlaceConfig field>` or `ppo.<TrainConfig
field>`; section 3: "a longer run is a later round's one change"), the commit holding its code and
the user's approval; refused while any is missing, while a field does not exist (its code is not
committed), or while the configs differ from its base round's anywhere else.

**Its pilot** (section 3: "a later round's pilot takes fresh reset seeds from 782400-782999,
committed with its configs"): section 3's own gate (items 1 and 2: the validations, the flipped
bin, the low-z probe), on the round's seeds, which must be v44_seeds.place_pilot_seeds(round)
(round 2: 782400-782699, round 3: 782700-782999, each laid out as round 1's); the sheet's `pilot`
block is the gate v44_gates `pilot` reads (`place_pilot_gate_problems`).

  python -m polypanda.training.place_v2_later check --repo . --round 2|3 [--ledger L]
  python -m polypanda.training.place_v2_later print --repo . --round 2 --what env|ppo|pilot
      (the config round 2's sheet implies, as YAML, written by hand into its file)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from polypanda.config import placeholders
from polypanda.training import place_v2_round as r1

SKILL = "cell_place_v2"
ROUNDS = (2, 3)
SEEDS = r1.SEEDS
E2_FIELD = "release_over_pocket"         # CellPlaceConfig: round 2's change (e2)
# e2's half-width, pinned before approval (section 3; §17 B9, decided by the user on 2026-12-19):
# the pocket's 1 mm clearance plus its 1.5 mm chamfer put the wall's flat top at about 2.5-6.5 mm
# off centre; 3 mm blocks almost all wall-top releases and leaves 0.5 mm for in-hand belief error
E2_RELEASE_OVER_POCKET_MM = 3.0
# round 2's change under amendment 1, instead of e2 (reward.bin_wait's value)
R2_BIN_WAIT = "held"
PILOT_GATE = "section 3"                 # the round's pilot gate is section 3's own
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def files(rnd: int) -> dict:
    """The round's committed files (round 1's: place_v2_round's names)."""
    if int(rnd) == 1:
        return {"env": r1.ENV, "ppo": r1.PPO, "pilot": r1.PILOT, "sheet": r1.ROUND_SHEET}
    return {"env": f"configs/cell_place_v2_r{rnd}.yaml",
            "ppo": f"configs/cell_place_v2_r{rnd}_ppo.yaml",
            "pilot": f"configs/cell_place_v2_r{rnd}_ppo_pilot.yaml",
            "sheet": f"configs/cell_place_v2_r{rnd}_sheet.yaml",
            "sheet_template": f"configs/cell_place_v2_r{rnd}_sheet_TEMPLATE.yaml"}


def pilot_run(rnd: int) -> str:
    return r1.pilot_run(rnd=rnd)


def seed_run(seed: int, rnd: int) -> str:
    return r1.seed_run(seed, rnd=rnd)


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    want = later_base_round(st, "place_v2", rnd)
    br = base_round_of(d, rnd)
    if br == want:
        return []
    return [f"the ledger: round {rnd} builds on round {want}'s configs, not round {br}'s "
            f"({B7_RULE})"]


def pilot_gate(d: dict) -> dict:
    """The sheet's pilot block as the gate v44_gates `pilot` reads it (`gate` in its spec)."""
    p = d.get("pilot") or {}
    return {"round": d.get("round"), "run": p.get("run"), "steps": p.get("steps"),
            "seeds": p.get("seeds")}


# --- the sheet -----------------------------------------------------------------------------------
def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sheet_problems(d: dict, rnd: int) -> list[str]:
    """What in a loaded later round's sheet disagrees with sections 0 and 3 (structure only; the
    files it names are `repo_problems`')."""
    from polypanda.evaluation.v44_gates import place_pilot_gate_problems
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
        if (b.get("env"), b.get("ppo"), b.get("pilot")) != (fb["env"], fb["ppo"], fb["pilot"]):
            bad.append(f"base {b.get('env')} {b.get('ppo')} {b.get('pilot')}, not round {br}'s "
                       f"{fb['env']} {fb['ppo']} {fb['pilot']} (one change per round, on the base "
                       "round's configs)")
    for k in ("env_sha256", "ppo_sha256", "pilot_sha256"):
        if not HEX64.fullmatch(str(b.get(k))):
            bad.append(f"base.{k}: the base round's committed file's full sha256")
    c = d.get("configs") or {}
    if (c.get("env"), c.get("ppo"), c.get("pilot")) != (f["env"], f["ppo"], f["pilot"]):
        bad.append(f"configs {c.get('env')} {c.get('ppo')} {c.get('pilot')}, not {f['env']} "
                   f"{f['ppo']} {f['pilot']}")
    p = d.get("pilot") or {}
    if (p.get("run"), p.get("seed")) != (pilot_run(rnd), 0):
        bad.append(f"pilot {p.get('run')} seed {p.get('seed')}, not {pilot_run(rnd)} seed 0")
    if p.get("gate") != PILOT_GATE:
        bad.append(f"pilot.gate {p.get('gate')!r}, not {PILOT_GATE!r} (section 3's gate, items 1 "
                   "and 2, on the round's fresh seeds)")
    bad += [f"pilot: {x}" for x in place_pilot_gate_problems(pilot_gate(d))]
    s = d.get("seeds") or {}
    if (list(s.get("seeds") or []), list(s.get("runs") or [])) != (
            list(SEEDS), [seed_run(x, rnd) for x in SEEDS]):
        bad.append(f"seeds {s.get('seeds')} {s.get('runs')}, not {list(SEEDS)} "
                   f"cell_place_v2_r{rnd}_seed*")
    if s.get("steps") != p.get("steps"):
        bad.append(f"the seeds train the pilot's length (section 3): pilot {p.get('steps')}, "
                   f"seeds {s.get('steps')}")
    q = d.get("resources") or {}
    if (not _number(q.get("max_trainings")) or q["max_trainings"] > 2
            or not _number(q.get("per_run_gb")) or q["per_run_gb"] < 3.5
            or not _number(q.get("reserve_gb")) or q["reserve_gb"] < 3):
        bad.append(f"resources {q}: at most 2 trainings, at least 3.5 GB a run and 3 GB kept "
                   "free (section 9)")
    ch = d.get("change") or {}
    if not ch.get("what"):
        bad.append("change.what: the change, in words")
    if rnd == 2 and "bin_wait" in ch:
        bad += bin_wait_problems(d)
    elif rnd == 2:
        v = ch.get("release_over_pocket_mm")
        if not _number(v):                 # the final check's M7 (v44-code5): say so
            bad.append(f"change.release_over_pocket_mm {v!r}: not a number (e2's half-width "
                       "around the believed pocket's centre, mm)")
        elif not v > 0:
            bad.append(f"change.release_over_pocket_mm {v!r}: e2's half-width around the believed "
                       "pocket's centre, mm, over 0")
        elif v != E2_RELEASE_OVER_POCKET_MM:
            bad.append(f"change.release_over_pocket_mm {v!r}: not e2's pinned "
                       f"{E2_RELEASE_OVER_POCKET_MM} mm (section 3, §17 B9)")
        if not ch.get("why"):
            bad.append("change.why: what in round 1 the change answers (its failure kinds)")
    else:
        fields = ch.get("fields")
        if not isinstance(fields, list) or not fields or not all(
                isinstance(x, str) and x.split(".", 1)[0] in ("env", "ppo") and "." in x
                for x in fields):
            bad.append("change.fields: the dotted fields round 3's change sets, each "
                       "env.<CellPlaceConfig field> or ppo.<TrainConfig field>")
        if not HEX40.fullmatch(str(ch.get("code_commit"))):
            bad.append("change.code_commit: the full commit holding the change's code (or, for a "
                       "config-only change, the commit that adds its field)")
        if not d.get("approval"):
            bad.append("approval: the user's approval of round 3")
    return bad


def bin_wait_problems(d: dict) -> list[str]:
    """Round 2's sheet with amendment 1's change, the bin's waiting cost, instead of e2."""
    ch, bad = d["change"], []
    if E2_FIELD + "_mm" in ch:
        bad.append("change: both bin_wait and e2's release_over_pocket_mm: one change per round "
                   "(section 0)")
    if ch["bin_wait"] != R2_BIN_WAIT:
        bad.append(f"change.bin_wait {ch['bin_wait']!r}: not the amendment's {R2_BIN_WAIT!r}")
    if not ch.get("why"):
        bad.append("change.why: what in round 1 the change answers (its failure kinds)")
    if not re.fullmatch(r"docs/[\w.-]+\.md", str(ch.get("amendment"))):
        bad.append("change.amendment: the dated amendment's file (docs/*.md): section 0 names e2 "
                   "as round 2's change, so another one needs an amendment")
    ok = str(d.get("approval") or "")
    if not re.search(r"\b\d{4}-\d{2}-\d{2}\b", ok) or f"'{R2_BIN_WAIT}'" not in ok:
        bad.append(f"approval: the user's approval of the amendment, dated and naming "
                   f"'{R2_BIN_WAIT}'")
    return bad


def load_sheet(path, rnd: int) -> dict:
    d = yaml.safe_load(Path(path).read_text()) or {}
    bad = sheet_problems(d, rnd)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return d


# --- the configs ---------------------------------------------------------------------------------
def _flat(d: dict, where: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{where}.{k}" if where else str(k)
        if isinstance(v, dict):
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def diff(a, b) -> list[str]:
    """The dotted fields on which two config dataclasses differ."""
    fa = _flat(json.loads(json.dumps(asdict(a))))
    fb = _flat(json.loads(json.dumps(asdict(b))))
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, object()) != fb.get(k, object()))


def known_fields(kind: str) -> set[str]:
    from polypanda.environments.cell_place import CellPlaceConfig
    from polypanda.training.config import TrainConfig
    obj = CellPlaceConfig() if kind == "env" else TrainConfig(task="cell_place")
    return set(_flat(json.loads(json.dumps(asdict(obj)))))


def env_expected_r2(base_env, ch: dict):
    """Round 2's env from round 1's (`base_env`, CellPlaceConfig) and its sheet's change (e2, or
    amendment 1's: the bin's waiting cost)."""
    if "bin_wait" in ch:
        return replace(base_env, reward=replace(base_env.reward, bin_wait=str(ch["bin_wait"])))
    return replace(base_env, **{E2_FIELD: round(float(ch["release_over_pocket_mm"]) / 1000.0, 6)})


def _fields(d: dict, kind: str) -> list[str]:
    return [x.split(".", 1)[1] for x in d["change"].get("fields") or []
            if x.split(".", 1)[0] == kind]


def env_problems(env, base_env, d: dict, rnd: int) -> list[str]:
    """The round's env is its base round's with its one change and nothing else."""
    rel = files(rnd)["env"]
    br = base_round_of(d, rnd) or rnd - 1
    if rnd == 2:
        bad = []
        if getattr(base_env, E2_FIELD) is not None:
            bad.append(f"round 1's env already has the interlock over the pocket ({E2_FIELD})")
        dd = diff(env, env_expected_r2(base_env, d["change"]))
        if dd:
            what = "bin_wait" if "bin_wait" in d["change"] else "interlock over the pocket"
            bad.append(f"{rel} is not round 1's env with the sheet's {what} "
                       f"(differs in {dd[:6]})")
        return bad
    fields = _fields(d, "env")
    unknown = [x for x in fields if x not in known_fields("env")]
    if unknown:
        return [f"change.fields env.{unknown}: not fields of the env's config (the change's code "
                "is not committed)"]
    extra = [k for k in diff(env, base_env) if k not in fields]
    return [f"{rel} differs from round {br}'s (its base) beyond change.fields: {extra[:6]}"] \
        if extra else []


def ppo_problems(t, base_t, d: dict, rnd: int, which: str) -> list[str]:
    """The round's PPO (or pilot) config is its base round's but the env path (round 3: and its
    change's ppo fields)."""
    rel = files(rnd)[which]
    br = base_round_of(d, rnd) or rnd - 1
    bad = []
    if t.env_config != files(rnd)["env"]:
        bad.append(f"{rel}: env_config {t.env_config}, not {files(rnd)['env']}")
    fields = _fields(d, "ppo") if rnd == 3 else []
    unknown = [x for x in fields if x not in known_fields("ppo")]
    if unknown:
        return bad + [f"change.fields ppo.{unknown}: not fields of the PPO config"]
    extra = [k for k in diff(t, base_t) if k != "env_config" and k not in fields]
    if extra:
        bad.append(f"{rel} differs from round {br}'s (its base) in more than the env path"
                   + (" and change.fields" if fields else "") + f": {extra[:6]}")
    return bad


def pool_problems(root: Path, env) -> list[str]:
    """The training pool the round trains on is round 1's: the same file, its hand-offs' digest
    still round 1's sheet's (section 3: the digest committed before the pilot)."""
    try:
        sheet = r1.load_round(root / r1.ROUND_SHEET)
    except (OSError, ValueError) as e:
        return [f"round 1's sheet {r1.ROUND_SHEET} does not load: {e}"]
    if env.variation.handoff_pool != r1.POOL:
        return [f"the env's pool {env.variation.handoff_pool}, not {r1.POOL}"]
    try:
        d = r1.digest_of(json.loads((root / r1.POOL).read_text())["handoffs"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"the pool {r1.POOL} does not read: {e}"]
    return [] if d == sheet.pool.digest else [f"the pool {r1.POOL}: digest {d}, round 1's sheet's "
                                              f"{sheet.pool.digest}"]


def ledger_problems(st: dict, rnd: int) -> list[str]:
    """Section 0: round `rnd`'s configs only once round rnd - 1 ended (a NO-GO pilot or a
    NO_LOCK), and while place v2 is open."""
    s = st["place_v2"]
    if st.get("stopped"):
        return [f"the ledger: v4.4 stopped: {st['stopped']}"]
    if s["status"] != "open":
        return [f"the ledger: place v2 is {s['status']}"]
    if s["round"] != rnd:
        return [f"the ledger: place v2's current round is {s['round']}, not {rnd} (section 0: a "
                "later round only after the previous one ended)"]
    return []


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def repo_problems(repo, rnd: int, ledger_state: dict | None = None) -> list[str]:
    """Every content check of round `rnd`'s files under `repo` (empty: all pass)."""
    from polypanda.environments.cell_place import CellPlaceConfig
    from polypanda.training.config import TrainConfig

    if rnd not in ROUNDS:
        return [f"round {rnd}: this module checks rounds {ROUNDS} (round 1: place_v2_round)"]
    root = Path(repo)
    f = files(rnd)
    if not (root / f["sheet"]).exists():
        return [f"no {f['sheet']}" + (f" (only its template {f['sheet_template']})"
                                     if (root / f["sheet_template"]).exists() else "")]
    try:
        d = load_sheet(root / f["sheet"], rnd)
    except (ValueError, yaml.YAMLError) as e:
        return [f"round sheet {f['sheet']} does not load: {e}"]
    br = base_round_of(d, rnd)                    # load_sheet refuses a sheet without one
    fb = files(br)
    bad: list[str] = []
    if ledger_state is not None:
        bad += base_ledger_problems(d, ledger_state, rnd)
    for k in ("env", "ppo", "pilot"):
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
    env = load("env config", CellPlaceConfig.from_yaml, f["env"])
    base_env = load("base env", CellPlaceConfig.from_yaml, fb["env"])
    cfg = {k: load(f"{k} config", TrainConfig.from_yaml, f[k]) for k in ("ppo", "pilot")}
    base = {k: load(f"base {k} config", TrainConfig.from_yaml, fb[k]) for k in ("ppo", "pilot")}
    if env is not None and base_env is not None:
        bad += env_problems(env, base_env, d, rnd)
    for k in ("ppo", "pilot"):
        if cfg[k] is not None and base[k] is not None:
            bad += ppo_problems(cfg[k], base[k], d, rnd, k)
    amendment = d["change"].get("amendment") if rnd == 2 else None
    if amendment and not (root / amendment).exists():
        bad.append(f"no {amendment}: the amendment the sheet names is not in the repo")
    if rnd == 3 and env is not None and base_env is not None and all(cfg.values()) \
            and all(base.values()) and not diff(env, base_env) and not any(
            [k for k in diff(cfg[w], base[w]) if k != "env_config"] for w in ("ppo", "pilot")):
        bad.append(f"round 3's configs are round {br}'s (its base) unchanged: round 3 has no "
                   "change")
    steps = {"pilot": d["pilot"]["steps"], "ppo": d["seeds"]["steps"]}
    for k, want in steps.items():
        if cfg[k] is not None and cfg[k].total_timesteps != want:
            bad.append(f"{f[k]}: {cfg[k].total_timesteps} steps, the round sheet's {want}")
    if env is not None:
        bad += pool_problems(root, env)
    if rnd == 3:
        c = d["change"]["code_commit"]
        if _git(root, "merge-base", "--is-ancestor", c, "HEAD").returncode != 0:
            bad.append(f"change.code_commit {c[:12]} is not HEAD or an ancestor of it (the "
                       "change's code is not committed)")
    if ledger_state is not None:
        bad += ledger_problems(ledger_state, rnd)
    return bad


def implied(repo, what: str) -> str:
    """Round 2's `what` config (env, ppo or pilot) as its sheet and round 1's files imply it,
    YAML (comments not kept: copy round 1's file's notes by hand)."""
    from polypanda.environments.cell_place import CellPlaceConfig
    from polypanda.training.config import TrainConfig
    root = Path(repo)
    d = load_sheet(root / files(2)["sheet"], 2)
    if what == "env":
        obj = env_expected_r2(CellPlaceConfig.from_yaml(root / files(1)["env"]), d["change"])
    else:
        obj = replace(TrainConfig.from_yaml(root / files(1)[what]), env_config=files(2)["env"])
    return yaml.safe_dump(json.loads(json.dumps(asdict(obj))), sort_keys=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check", help="check a later round's sheet, configs, pool and ledger")
    ck.add_argument("--repo", default=".")
    ck.add_argument("--round", type=int, choices=ROUNDS, required=True)
    ck.add_argument("--ledger", type=Path, help="the ledger (the round counter)")
    pr = sub.add_parser("print", help="print a config round 2's sheet implies (YAML)")
    pr.add_argument("--repo", default=".")
    pr.add_argument("--round", type=int, choices=(2,), default=2)
    pr.add_argument("--what", choices=("env", "ppo", "pilot"), required=True)
    a = ap.parse_args(argv)
    if a.cmd == "print":
        try:
            print(implied(a.repo, a.what), end="")
        except (OSError, ValueError) as e:
            print(f"REFUSE: {e}")
            return 1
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
        print(f"ok: place v2 round {a.round}'s sheet, configs, pool"
              + (" and ledger" if st is not None else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
