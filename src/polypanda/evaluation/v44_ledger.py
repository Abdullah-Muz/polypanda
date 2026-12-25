"""v4.4 orchestration (NOT pre-registered; reads, and appends only to its own ledger): the round
counter and the stop rules of the v4.4 pre-registration (`docs/v4_4_preregistration.md`, the
text at HEAD; written against the CANDIDATE at v44-candidates 7a55ac1).

The ledger (`~/scratch/logs/v44/ledger.jsonl`) holds one line per reading (a file written by
`polypanda.evaluation.v44_gates`, or a pilot gate written before its round runs) or milestone,
each tagged with its skill and round. `record` refuses any line the rules do not allow at that
point; `status` replays the ledger and says what may run next, and which GO the user must write
first. **Nothing here writes a GO file**: a missing GO is reported as the next go-point, never
filled.

The rules (cited by section):
- section 0: at most 3 rounds per skill, one change per round; one pilot per round; a NO-GO pilot
  ends its round (no seed of it trains; it counts as one of the three); all-or-none locks.
- section 2: nothing that uses `moved_handoff` (the pool's top-ups, the pilot's item 2, the
  off-centre sets' grid, every replay) runs before the bias check passes; if it cannot pass within
  780000-780199, the spread goes to the user before anything is drawn.
- section 3: place v2 locks first; its round 2's change is the interlock (e2); round 3's is
  committed before it trains.
- section 4 (revision 2): unload v2's round 1 has its own pilot (`cell_unload_v2_r1_pilot_seed0`,
  read by v44_gates `unload-pilot`); pilot 2 (`cell_unload_r3b2_pilot_seed0`) is disclosed
  development evidence, not a pilot of unload v2. Its seeds may train beside place v2 but cannot
  lock before it; round 2 (the narrower window) only if round 1 fails; round 3 only after place
  v2 locks and with the user's approval.
- section 5: the one-shots and the chain after both locks, in order: unload_final_v2 (then
  unload_stretch_v2); place_final_v2 and place_offcentre_final_v1 (then place_stretch_v2); then
  chain_final_v1 (and the baseline arm on the same 1,200).
- section 7: place v2 fails its three rounds: stop (the unload stays scripted; place v2 reported
  as a miss; fallbacks (d) then (e1), each its own pre-registration). Unload v2 fails its three:
  the unload stays scripted, place v2's one-shots still run, no learned chain runs and the
  primary endpoint is a miss. No round 4.

  python -m polypanda.evaluation.v44_ledger status [--ledger L] [--go-dir D]
  python -m polypanda.evaluation.v44_ledger record --kind K [--skill S --round R] \\
      [--reading <json>] [--ref <commit>] [--runs <runs dir>] [--ledger L]
      (a LOCK line also records each seed's checkpoint: --runs holds cell_<skill>_r<R>_seed<s>/,
       and the sha256 of its final_model.zip, final_vecnormalize.pkl and env_config.yaml go into
       the line, with its metadata.yaml's training commit; the one-shot evaluators verify the
       checkpoint they load against it, `verify_locked`)
  python -m polypanda.evaluation.v44_ledger may --skill S --round R --step pilot|seeds \\
      [--ledger L]        (a launcher's check: exit 0 if the rules let that step start now)
  python -m polypanda.evaluation.v44_ledger record --kind regrep-decision --hit <id> \\
      --decision "<the user's text>" --date YYYY-MM-DD --regrep <regrep_read.json> [--ledger L]
      (§17 A7, the user's D2 of 2026-12-20: a seed regrep hit read as a use stops the drawing
       until the user decides; this records that decision, dated, for one hit of the listing's
       `stops`, before the drawing. `record --kind drawn` then accepts a hit read as a use only
       with such a decision, and its line cites it. The code reads no meaning into the text.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date as _date
from pathlib import Path

MAX_ROUNDS = 3
SKILLS = ("place_v2", "unload_v2")
SEEDS = (0, 1, 2)
# section 0: "the last round's final checkpoint (final_model.zip, final_vecnormalize.pkl) binding";
# section 3: "the lock commit names each checkpoint (run, sha256 prefixes of model and
# normalization, env_config.yaml hash, training commit)"
CHECKPOINT_FILES = ("final_model.zip", "final_vecnormalize.pkl", "env_config.yaml")
LOGS = Path.home() / "scratch" / "logs"
LEDGER = LOGS / "v44" / "ledger.jsonl"

# kinds of ledger lines, and the verdicts each may carry
KINDS = {
    "bias": ("PASS", "FAIL_FIX_AND_RECHECK", "TO_THE_USER"),
    "drawn": (None,),                 # the v4.4 sets, chain_final_v1 and the pool committed
    "pilot": ("GO", "NO-GO"),
    "lock": ("LOCK", "NO_LOCK"),
    "unload_oneshot": ("READ",),
    "place_oneshot": ("READ",),
    "chain": ("READ",),
    "baseline": (None,),
    # the user's dated decision on a regrep hit read as a use (§17 A7: "until the user decides";
    # the user's D2 of 2026-12-20), recorded before the drawing; `drawn` cites it
    "regrep-decision": (None,),
}
# the reading's gate (v44_gates) each kind is read from
GATE_OF = {"bias": "bias", "pilot": "pilot", "unload_oneshot": "unload-oneshot",
           "place_oneshot": "place-oneshot", "chain": "chain", "baseline": "baseline"}


# --- go-points: the GO files the user writes (never this code) -----------------------------------
def go_point(step: str, skill: str | None = None, rnd: int | None = None) -> str:
    """The GO a step waits for: "<path under ~/scratch/logs>[:<line key>]"."""
    if skill == "place_v2" and rnd == 1 and step in ("pilot", "seeds"):
        # scripts/launch_place_v2.sh's own marker: lines `prereg`, `pilot`, `seeds` <40-hex>
        return f"v44_place_v2_r1/GO_PLACE_V2_R1:{step}"
    if skill is not None:
        return f"v44/GO_{skill.upper()}_R{rnd}:{step}"
    return f"v44/GO_V44:{step}"


def go_present(token: str, root: Path = LOGS) -> bool:
    """Whether the user's GO file holds the line `<key> <40-hex>` (or, with no key, exists)."""
    path, _, key = token.partition(":")
    p = root / path
    if not p.is_file():
        return False
    if not key:
        return True
    for ln in p.read_text().splitlines():
        f = ln.split()
        if len(f) >= 2 and f[0] == key and len(f[1]) == 40 and all(
                c in "0123456789abcdef" for c in f[1]):
            return True
    return False


# --- the lock's checkpoints (section 0: the last round's final checkpoint binding) ---------------
def seed_run(skill: str, rnd: int, seed: int) -> str:
    """The run of `skill`'s round `rnd`, training seed `seed` (the launchers' names)."""
    return f"cell_{skill}_r{int(rnd)}_seed{int(seed)}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_record(run_dir: Path) -> dict:
    """One run's final checkpoint as a lock records it: the run's name, the full sha256 of each
    CHECKPOINT_FILES, and the training commit (and its dirty flag) from the run's metadata.yaml
    (scripts/train.py's), None if it has none. FileNotFoundError if a checkpoint file is missing."""
    run_dir = Path(run_dir)
    sha = {}
    for f in CHECKPOINT_FILES:
        p = run_dir / f
        if not p.is_file():
            raise FileNotFoundError(f"{p}: no {f} (the run has no final checkpoint)")
        sha[f] = _sha256(p)
    commit = dirty = None
    meta = run_dir / "metadata.yaml"
    if meta.is_file():
        import yaml
        git = (yaml.safe_load(meta.read_text()) or {}).get("git") or {}
        commit, dirty = git.get("commit"), git.get("dirty")
    return {"run": run_dir.name, "sha256": sha, "training_commit": commit, "git_dirty": dirty}


def lock_checkpoints(runs: Path, skill: str, rnd: int) -> dict:
    """{"0", "1", "2"}: each seed's `checkpoint_record` of runs/cell_<skill>_r<rnd>_seed<s>."""
    return {str(s): checkpoint_record(Path(runs) / seed_run(skill, rnd, s)) for s in SEEDS}


def checkpoints_problems(cp, skill: str, rnd: int) -> list[str]:
    """Why a LOCK line's `checkpoints` is not every seed's final checkpoint of that round (empty:
    it is)."""
    if not isinstance(cp, dict) or sorted(cp) != [str(s) for s in SEEDS]:
        return [f"a LOCK records seeds {list(SEEDS)}' checkpoints (all-or-none), not "
                f"{sorted(cp) if isinstance(cp, dict) else cp!r}"]
    out = []
    for s in SEEDS:
        r = cp[str(s)] or {}
        if r.get("run") != seed_run(skill, rnd, s):
            out.append(f"seed {s}: run {r.get('run')!r}, not {seed_run(skill, rnd, s)}")
        sha = r.get("sha256") or {}
        for f in CHECKPOINT_FILES:
            v = sha.get(f)
            if not (isinstance(v, str) and len(v) == 64
                    and all(c in "0123456789abcdef" for c in v)):
                out.append(f"seed {s}: no full sha256 of {f}")
    return out


def verify_locked(st: dict, skill: str, seed: int, run_dir: Path) -> list[str]:
    """Why the checkpoint in `run_dir` is not the one `skill`'s lock recorded for training seed
    `seed` (empty: it is, file by file). A one-shot evaluator's check before it loads anything."""
    s = st.get(skill) or {}
    if s.get("status") != "locked":
        return [f"{skill} is not locked in the ledger"]
    rec = (s.get("checkpoints") or {}).get(str(int(seed)))
    if not rec:
        return [f"the ledger's {skill} lock records no checkpoint for seed {seed}"]
    run_dir = Path(run_dir)
    out = []
    if run_dir.name != rec["run"]:
        out.append(f"{run_dir.name}: not the locked run {rec['run']}")
    for f, want in rec["sha256"].items():
        p = run_dir / f
        if not p.is_file():
            out.append(f"no {p}")
        elif _sha256(p) != want:
            out.append(f"{p}: sha256 is not the lock's ({want[:16]}...)")
    return out


# --- the state ------------------------------------------------------------------------------------
def later_base_round(st: dict, skill: str, rnd: int) -> int:
    """The round whose committed configs round `rnd` of `skill` builds on (section 0; §17 B7,
    decided by the user on 2026-12-19: later rounds are not cumulative across a failed round):
    the last round before `rnd` whose pilot was GO, else round 1. A round that ended at a NO-GO
    pilot has its change dropped; a round whose pilot was GO keeps its change even when its
    seeds did not lock. Round 1's configs are the floor (round 2 always builds on them)."""
    pilots = st[skill]["pilot"]
    for r in range(int(rnd) - 1, 1, -1):
        if str(pilots.get(r, "")).split(" ")[0] == "GO":
            return r
    return 1


def _skill_state() -> dict:
    return {"round": 1, "rounds_used": 0, "pilot": {}, "lock": {}, "status": "open"}


def replay(events: list[dict]) -> dict:
    """The state after the ledger's lines, or ValueError at the first line the rules refuse."""
    st = {"bias": None, "bias_checks": 0, "drawn": False,
          "place_v2": _skill_state(), "unload_v2": _skill_state(),
          "oneshots": [], "stopped": None, "regrep_decisions": {}}
    # section 4, revision 2: unload v2's round 1 has its own pilot; pilot 2 is not one (it was
    # read here as round 1's pilot, GO post hoc, before revision 2)
    for n, e in enumerate(events, 1):
        why = refusal(st, e)
        if why:
            raise ValueError(f"ledger line {n} ({e.get('kind')}): {why}")
        apply(st, e)
    return st


def refusal(st: dict, e: dict) -> str | None:
    """Why the rules refuse ledger line `e` in state `st` (None: allowed)."""
    k, v = e.get("kind"), e.get("verdict")
    if k not in KINDS:
        return f"unknown kind {k!r}"
    if v not in KINDS[k]:
        return f"verdict {v!r} is not one of {KINDS[k]}"
    if st["stopped"]:
        return f"v4.4 stopped: {st['stopped']}"
    if k == "regrep-decision":
        if st["drawn"]:
            return "already drawn: a decision on a regrep hit is recorded before the drawing " \
                   "(§17 A7)"
        bad = regrep_decision_problems(e)
        if bad:
            return "; ".join(bad)
        if e["hit"] in st["regrep_decisions"]:
            return f"hit {e['hit']} already has the user's decision (one per hit)"
        return None
    if k == "bias":
        if st["bias"] == "PASS":
            return "the bias check already passed (a pass ends the checks)"
        if st["bias"] == "TO_THE_USER":
            return "the bias check went to the user (section 2)"
        return None
    if st["bias"] != "PASS":
        return "the bias check has not passed: nothing that uses moved_handoff runs and " \
               "nothing is drawn (section 2)"
    if k == "drawn":
        if st["drawn"]:
            return "already drawn"
        for c in e.get("regrep_decisions") or []:
            d = st["regrep_decisions"].get(c.get("hit")) if isinstance(c, dict) else None
            if d is None or any(d.get(f) != c.get(f) for f in ("date", "decision")):
                return (f"the drawing cites a decision on regrep hit "
                        f"{c.get('hit') if isinstance(c, dict) else c!r} that the ledger does not "
                        "hold")
        return None
    if not st["drawn"]:
        return "the sets and the pool are not drawn and committed (section 0: sets before the " \
               "skill they measure trains; section 3: the pool's digest before the pilot)"
    skill, rnd = e.get("skill"), e.get("round")
    if k in ("pilot", "lock"):
        if skill not in SKILLS:
            return f"skill {skill!r}"
        s = st[skill]
        if s["status"] != "open":
            return f"{skill} is {s['status']}"
        if rnd != s["round"]:
            return f"round {rnd}, but {skill}'s current round is {s['round']} (section 0)"
        if skill == "unload_v2" and rnd == 3 and st["place_v2"]["status"] != "locked":
            return "unload v2's round 3 only after place v2 locks (section 4)"
        if k == "pilot":
            if rnd in s["pilot"]:
                return f"round {rnd} already had its pilot (section 0: one pilot per round)"
            return None
        if s["pilot"].get(rnd, "").split(" ")[0] != "GO":
            return f"round {rnd}'s pilot is not GO: no seed of it trains (section 0)"
        if skill == "unload_v2" and st["place_v2"]["status"] != "locked":
            return "unload v2 cannot lock before place v2 (section 4)"
        if v == "LOCK":
            bad = checkpoints_problems(e.get("checkpoints"), skill, rnd)
            if bad:
                return "the lock must record each seed's final checkpoint: " + "; ".join(bad)
        return None
    # the one-shots (section 5's order), after the locks
    p, u = st["place_v2"]["status"], st["unload_v2"]["status"]
    if k == "unload_oneshot":
        if not (p == "locked" and u == "locked"):
            return "the one-shots run after both locks (section 5)"
        return None if not st["oneshots"] else "unload_final_v2 runs first (section 5)"
    if k == "place_oneshot":
        if p != "locked" or u not in ("locked", "failed"):
            return "place v2's one-shots after both locks, or after unload v2 fails its three " \
                   "rounds (sections 5, 7)"
        if u == "locked" and st["oneshots"] != ["unload_oneshot"]:
            return "section 5's order: unload_final_v2, then the place's final sets"
        return None if "place_oneshot" not in st["oneshots"] else "already read"
    if k == "chain":
        if not (p == "locked" and u == "locked"):
            return "no learned chain runs unless both skills lock (sections 5, 7)"
        if st["oneshots"] != ["unload_oneshot", "place_oneshot"]:
            return "section 5's order: the skills' one-shots, then chain_final_v1"
        return None
    if k == "baseline":
        return None if "chain" in st["oneshots"] else "the baseline arm runs with the chain, " \
                                                      "on the same 1,200 (section 5)"
    return None


def apply(st: dict, e: dict) -> None:
    k, v = e["kind"], e.get("verdict")
    if k == "regrep-decision":
        st["regrep_decisions"][e["hit"]] = {f: e.get(f) for f in ("date", "decision", "number",
                                                                   "path", "regrep")}
        return
    if k == "bias":
        st["bias_checks"] += 1
        st["bias"] = v
        return
    if k == "drawn":
        st["drawn"] = True
        return
    if k in ("pilot", "lock"):
        s = st[e["skill"]]
        rnd = e["round"]
        ends = False
        if k == "pilot":
            s["pilot"][rnd] = v
            ends = v == "NO-GO"           # section 0: a NO-GO pilot ends its round
        else:
            s["lock"][rnd] = v
            if v == "LOCK":
                s["status"] = "locked"
                s["rounds_used"] = rnd
                s["checkpoints"] = e["checkpoints"]
                return
            ends = True
        if ends:
            s["rounds_used"] = rnd
            if rnd >= MAX_ROUNDS:
                s["status"] = "failed"
                if e["skill"] == "place_v2":
                    st["stopped"] = ("place v2 failed its three rounds (section 7): the unload "
                                     "stays scripted; place v2 is reported as a miss; fallbacks "
                                     "(d) then (e1) need their own pre-registration")
            else:
                s["round"] = rnd + 1
        return
    st["oneshots"].append(k)


def next_steps(st: dict, have_go=lambda token: False) -> list[dict]:
    """What may run next (several may run at once, at most two processes), each with the GO it
    waits for and whether that GO is present. Empty with `st["stopped"]` set: v4.4 stops."""
    out: list[dict] = []

    def step(what, go, cmd, why):
        out.append({"step": what, "go": go, "go_present": bool(go and have_go(go)),
                    "runbook": cmd, "rule": why})

    if st["stopped"]:
        return out
    if st["bias"] in (None, "FAIL_FIX_AND_RECHECK"):
        step("bias check" + (f" (recheck {st['bias_checks']})" if st["bias_checks"] else ""),
             go_point("bias"), "runbook step 1", "section 2")
        return out
    if st["bias"] == "TO_THE_USER":
        return [{"step": "the bias check's spread goes to the user", "go": None,
                 "go_present": False, "runbook": "-", "rule": "section 2"}]
    if not st["drawn"]:
        step("draw the v4.4 sets and chain_final_v1, build the pool, commit their digests",
             go_point("draw"), "runbook step 2", "sections 0, 3, 6")
        return out
    p, u = st["place_v2"], st["unload_v2"]
    for name, s in (("place_v2", p), ("unload_v2", u)):
        if s["status"] != "open":
            continue
        r = s["round"]
        if name == "unload_v2" and r == 3 and p["status"] != "locked":
            out.append({"step": "unload v2 round 3 waits for place v2's lock (section 4)",
                        "go": None, "go_present": False, "runbook": "-", "rule": "section 4"})
            continue
        if r not in s["pilot"]:
            what = f"{name} round {r}: its pilot"
            if name == "unload_v2":
                what += {1: " (round 1: the presentable hand-off, G committed with the configs; "
                            "its gate v44_gates unload-pilot, items 1-5)",
                         2: " (round 2: the narrower window, set from round 1's dev rows or its "
                            "pilot's probe rows; its pilot gate written before it runs)",
                         3: " (round 3: place v2's critic at the hand-off; the user's "
                            "approval)"}[r]
            elif r == 2:
                what += " (round 2's change: the release interlock (e2))"
            elif r == 3:
                what += " (round 3's change committed before it trains)"
            if r > 1:
                what += (f"; its configs are round {later_base_round(st, name, r)}'s with its one "
                         "change (section 0, §17 B7: a NO-GO round's change is dropped)")
            step(what, go_point("pilot", name, r), f"runbook {name} pilot", "sections 0, 3, 4")
        elif s["pilot"][r].startswith("GO") and r not in s["lock"]:
            if name == "unload_v2" and p["status"] != "locked":
                step(f"unload_v2 round {r}: train the seeds (beside place v2, two processes at "
                     "most); the lock read waits for place v2's lock", go_point("seeds", name, r),
                     "runbook unload seeds", "section 4")
            else:
                step(f"{name} round {r}: the seeds, then the dev reads and the lock reading",
                     go_point("seeds", name, r), f"runbook {name} seeds", "sections 3, 4")
    if p["status"] == "locked" and u["status"] in ("locked", "failed"):
        done = st["oneshots"]
        if u["status"] == "failed":
            if "place_oneshot" not in done:
                step("place v2's one-shots (unload v2 failed: no learned chain; optional "
                     "descriptive chain of the scripted unload and place v2, no bar)",
                     go_point("oneshots"), "runbook step 7", "section 7")
            else:
                out.append({"step": "done: the primary endpoint is reported as a miss",
                            "go": None, "go_present": False, "runbook": "-",
                            "rule": "section 7"})
        elif not done:
            step("unload_final_v2 (then unload_stretch_v2)", go_point("oneshots"),
                 "runbook step 7a", "section 5")
        elif done == ["unload_oneshot"]:
            step("place_final_v2 and place_offcentre_final_v1 with the script and the v4.2 place "
                 "(then place_stretch_v2)", go_point("oneshots"), "runbook step 7b", "section 5")
        elif done == ["unload_oneshot", "place_oneshot"]:
            step("chain_final_v1: the 3 learned seeds, the scripted chain, the baseline arm",
                 go_point("chain"), "runbook step 8", "section 5")
        elif "chain" in done and "baseline" not in done:
            step("the baseline arm's reading (reported, no bar)", None, "runbook step 8",
                 "section 5")
        else:
            out.append({"step": "done: write up (section 8)", "go": None, "go_present": False,
                        "runbook": "-", "rule": "section 8"})
    return out


def event_from_reading(kind: str, reading: dict, skill=None, rnd=None, ref=None) -> dict:
    """A ledger line from a reading: its verdict, checked against the kind's gate."""
    gate = GATE_OF.get(kind)
    if kind == "lock":
        gate = {"place_v2": "place-lock", "unload_v2": "unload-lock"}.get(skill)
    if kind == "pilot" and skill == "unload_v2":
        # round 1's gate is section 4's (revision 2: v44_gates unload-pilot); a later round's is
        # written before that round runs (section 4) and read by the same reader with that
        # round's committed gate sheet (unload_v2_later; the reading names its round)
        gate = "unload-pilot"
    if gate and reading.get("gate") != gate:
        raise ValueError(f"a {reading.get('gate')!r} reading, not {gate!r}")
    if gate in ("unload-pilot", "pilot") and rnd is not None \
            and int(reading.get("round", 1)) != int(rnd):
        # a later place v2 round's reading names its round (v44_gates read_pilot with the round
        # sheet's gate, tools5), as unload v2's does
        raise ValueError(f"round {reading.get('round', 1)}'s pilot reading, not round {rnd}'s")
    v = reading.get("verdict")
    if v in ("INCOMPLETE", "REFUSED", "NOT_RUN"):
        # section 0 (0002): an INCOMPLETE reading is never a NO-GO, a miss or a round
        raise ValueError(f"the reading is {v}: {reading.get('problems')}; nothing is recorded "
                         "(section 0: INCOMPLETE is no verdict and not a round)")
    if reading.get("problems"):
        # a verdict beside problems is not one v44_gates writes (a reader with problems is
        # INCOMPLETE); refused rather than counted
        raise ValueError(f"the reading says {v!r} but lists problems {reading['problems']}: "
                         "INCOMPLETE (section 0); nothing is recorded")
    e = {"kind": kind, "verdict": v}
    if skill is not None:
        e["skill"] = skill
    if rnd is not None:
        e["round"] = int(rnd)
    if ref is not None:
        e["ref"] = ref
    return e


def may_start(st: dict, skill: str, rnd: int, step: str) -> str | None:
    """Why the rules forbid starting `step` ("pilot" or "seeds") of `skill`'s round `rnd` now
    (None: they allow it). A launcher's check, before it trains anything:
    - the pilot: the line the pilot's reading will become must be one the ledger accepts now
      (the bias check passed, the sets and the pool drawn, `rnd` the skill's current open round,
      no pilot yet in it; unload v2's round 3 after place v2's lock);
    - the seeds: `rnd` the skill's current open round, its pilot recorded GO, not yet locked or
      ended (section 0: a NO-GO pilot ends its round; no seed of it trains)."""
    if skill not in SKILLS:
        return f"skill {skill!r}"
    if step == "pilot":
        return refusal(st, {"kind": "pilot", "verdict": "GO", "skill": skill, "round": int(rnd)})
    if step != "seeds":
        return f"step {step!r}: pilot or seeds"
    if st["stopped"]:
        return f"v4.4 stopped: {st['stopped']}"
    s = st[skill]
    if s["status"] != "open":
        return f"{skill} is {s['status']}"
    if int(rnd) != s["round"]:
        return f"round {rnd}, but {skill}'s current round is {s['round']} (section 0)"
    v = s["pilot"].get(int(rnd))
    if v is None:
        return f"{skill} round {rnd}'s pilot has no reading in the ledger (record it first)"
    if v.split(" ")[0] != "GO":
        return f"{skill} round {rnd}'s pilot is {v}: no seed of the round trains (section 0)"
    if int(rnd) in s["lock"]:
        return f"{skill} round {rnd} already has its lock reading"
    return None


REGREP_WHAT = "v4.4: the seed regrep"          # scripts/v44_seed_regrep.py's listings
REPO = Path(__file__).resolve().parents[3]


def _is_ancestor(repo: Path, a: str, b: str) -> bool | None:
    """Whether commit `a` is `b` or an ancestor of it in `repo` (None: git cannot tell)."""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", a, b],
                           capture_output=True, text=True)
    except OSError:
        return None
    return {0: True, 1: False}.get(r.returncode)


HIT_ID_RE = re.compile(r"^[0-9a-f]{12}$")     # v44_seed_regrep.hit_id
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def regrep_decision_problems(e: dict, today: _date | None = None) -> list[str]:
    """Why ledger line `e` is not a well-formed decision of the user's on a regrep hit read as a
    use (empty: it is): `hit` a regrep hit id (12 hex), `decision` the user's text (one non-empty
    line), `date` a real YYYY-MM-DD (with `today`, not after it). Anything else is refused, not
    guessed (the user's D2, 2026-12-20)."""
    bad = []
    if not isinstance(e.get("hit"), str) or not HIT_ID_RE.match(e["hit"]):
        bad.append(f"--hit {e.get('hit')!r} is not a regrep hit id (12 hex, the listing's `id`)")
    dec = e.get("decision")
    if not isinstance(dec, str) or not dec.strip() or "\n" in dec or "\r" in dec:
        bad.append("--decision is the user's decision as one non-empty line")
    d = e.get("date")
    try:
        when = _date.fromisoformat(d) if isinstance(d, str) and DATE_RE.match(d) else None
    except ValueError:
        when = None
    if when is None:
        bad.append(f"--date {d!r} is not a date YYYY-MM-DD")
    elif today is not None and when > today:
        bad.append(f"--date {d} is after today ({today.isoformat()})")
    return bad


def regrep_hit_problems(regrep: dict, hit: str) -> list[str]:
    """Why `hit` is not a hit read as a use on `regrep` (scripts/v44_seed_regrep.py --record's
    output; empty: it is): a decision names exactly such a hit, never a guess."""
    if not isinstance(regrep, dict) or not str(regrep.get("what", "")).startswith(REGREP_WHAT):
        return ["--regrep: not the seed regrep's output (scripts/v44_seed_regrep.py)"]
    rd = regrep.get("readings")
    stops = rd.get("stops") if isinstance(rd, dict) else None
    if not isinstance(stops, list) or not any(isinstance(h, dict) and h.get("id") == hit
                                              for h in stops):
        return [f"--regrep: hit {hit} is not among the listing's hits read as a use (`stops`)"]
    return []


def _commits_between(repo: Path, a: str, b: str) -> list[str] | None:
    """The commits after `a` up to `b` in `repo` (`git log --oneline a..b`), None if git cannot
    tell."""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(repo), "log", "--format=%h %s", f"{a}..{b}"],
                           capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.splitlines() if r.returncode == 0 else None


def regrep_problems(regrep: dict, ref: str, repo: Path = REPO,
                    decisions: dict | None = None) -> list[str]:
    """Why `regrep` (scripts/v44_seed_regrep.py --record's output) does not show the seed regrep
    read before the drawing at `ref` (empty: it does). Section 11 ("Every seed regrepped as unused
    at the drawing commit") and §17 A7 ("a hit read as a use stops that set's drawing until the
    user decides"; the reading recorded "before the set it concerns is drawn"): the user's
    readings recorded on the listing, every hit read (none unread), every hit read as a use
    decided by the user (a dated `regrep-decision` line in the ledger, `decisions` by hit id; the
    user's D2 of 2026-12-20), and the listing's drawing commit `ref` itself or an ancestor of it
    (v44-code5, the final check's S5)."""
    if not isinstance(regrep, dict) or not str(regrep.get("what", "")).startswith(REGREP_WHAT):
        return ["--regrep: not the seed regrep's output (scripts/v44_seed_regrep.py)"]
    rd = regrep.get("readings")
    if not isinstance(rd, dict):
        return ["--regrep: the listing holds no readings: the user's reading is recorded first "
                "(scripts/v44_seed_regrep.py --record <listing> --readings <file> --out <file>)"]
    bad = []
    counts = rd.get("counts") or {}
    if rd.get("complete") is not True or counts.get("unread", 1) != 0:
        bad.append(f"--regrep: {counts.get('unread', '?')} hit(s) unread: every hit is read "
                   "before the drawing (§17 A7)")
    stops = rd.get("stops") or []
    if not isinstance(stops, list):
        stops = [stops]
    undecided = [h if isinstance(h, dict) else {} for h in stops
                 if not isinstance(h, dict) or h.get("id") not in (decisions or {})]
    if undecided:
        h = undecided[0]
        bad.append(f"--regrep: {len(undecided)} hit(s) read as a use with no dated decision of "
                   f"the user's, e.g. {h.get('number')} at {h.get('path')} (id {h.get('id')}): "
                   "the drawing stops until the user decides (§17 A7); record it first with "
                   "`v44_ledger record --kind regrep-decision --hit <id> --decision \"<text>\" "
                   "--date YYYY-MM-DD --regrep <this file>`")
    d = str(regrep.get("drawing_commit") or "")
    if rd.get("drawing_commit") not in (None, d):
        bad.append("--regrep: the readings' drawing commit is not the listing's")
    if not d:
        bad.append("--regrep: no drawing commit in the listing")
    else:
        anc = _is_ancestor(Path(repo), d, ref)
        if anc is None:
            bad.append(f"--regrep: git cannot tell whether the regrep's drawing commit {d[:12]} "
                       f"is --ref {ref} or an ancestor of it (in {repo})")
        elif not anc:
            bad.append(f"--regrep: the regrep's drawing commit {d[:12]} is not --ref {ref} nor "
                       "an ancestor of it: the regrep was not read at the commit the sets were "
                       "drawn from")
    return bad


def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("--ledger", type=Path, default=LEDGER)
    s.add_argument("--go-dir", type=Path, default=LOGS)
    r = sub.add_parser("record")
    r.add_argument("--ledger", type=Path, default=LEDGER)
    r.add_argument("--kind", choices=tuple(KINDS), required=True)
    r.add_argument("--skill", choices=SKILLS)
    r.add_argument("--round", type=int, choices=(1, 2, 3))
    r.add_argument("--reading", type=Path, help="the reading (a v44_gates output)")
    r.add_argument("--ref", help="a commit or file the line points at (e.g. the drawing commit)")
    r.add_argument("--runs", type=Path, help="a LOCK: the runs dir holding the round's seed runs "
                                             "(their final checkpoints are recorded)")
    r.add_argument("--regrep", type=Path, help="`drawn`: the seed regrep with the user's readings "
                                               "(scripts/v44_seed_regrep.py --record's output)")
    r.add_argument("--repo", type=Path, default=REPO, help="`drawn`: the repo --ref is in")
    r.add_argument("--hit", help="`regrep-decision`: the regrep hit's id (the listing's `id`)")
    r.add_argument("--decision", help="`regrep-decision`: the user's decision, one line")
    r.add_argument("--date", help="`regrep-decision`: the decision's date, YYYY-MM-DD")
    m = sub.add_parser("may", help="whether the rules let a skill's pilot or seeds start now")
    m.add_argument("--ledger", type=Path, default=LEDGER)
    m.add_argument("--skill", choices=SKILLS, required=True)
    m.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    m.add_argument("--step", choices=("pilot", "seeds"), required=True)
    a = ap.parse_args(argv)
    events = read_ledger(a.ledger)
    try:
        st = replay(events)
    except ValueError as e:
        print(f"REFUSE: the ledger itself breaks the rules: {e}")
        return 2
    if a.cmd == "may":
        why = may_start(st, a.skill, a.round, a.step)
        if why:
            print(f"REFUSE: {a.skill} round {a.round} {a.step}: {why} (ledger {a.ledger})")
            return 1
        print(f"ok: the ledger lets {a.skill} round {a.round}'s {a.step} start ({a.ledger}, "
              f"{len(events)} lines)")
        return 0
    if a.cmd == "status":
        print(json.dumps({k: st[k] for k in ("bias", "bias_checks", "drawn", "stopped",
                                             "oneshots", "regrep_decisions")}, indent=1))
        for name in SKILLS:
            x = st[name]
            print(f"{name}: {x['status']}, round {x['round']}, rounds used {x['rounds_used']}/"
                  f"{MAX_ROUNDS}, pilots {x['pilot']}, locks {x['lock']}")
            for s, c in sorted((x.get("checkpoints") or {}).items()):
                print(f"  locked seed {s}: {c['run']} model "
                      f"{c['sha256']['final_model.zip'][:16]} vecnormalize "
                      f"{c['sha256']['final_vecnormalize.pkl'][:16]}")
        for n in next_steps(st, lambda t: go_present(t, a.go_dir)):
            state = ("GO present" if n["go_present"] else
                     f"WAITING for the user's GO {n['go']}" if n["go"] else "")
            print(f"NEXT: {n['step']} [{n['rule']}] {state}")
        if st["stopped"]:
            print(f"STOPPED: {st['stopped']}")
        return 0
    given = [f"--{f}" for f in ("hit", "decision", "date") if getattr(a, f) is not None]
    if a.kind != "regrep-decision" and given:
        print(f"REFUSE: {', '.join(given)} are `regrep-decision`'s, not `{a.kind}`'s")
        return 2
    if a.kind == "regrep-decision":
        others = [f"--{f}" for f in ("reading", "ref", "runs", "skill", "round")
                  if getattr(a, f) is not None]
        if others:
            print(f"REFUSE: {', '.join(others)} are not `regrep-decision`'s")
            return 2
        if a.regrep is None:
            print("REFUSE: `regrep-decision` needs --regrep <the seed regrep with the user's "
                  "readings>: the hit is one of its hits read as a use")
            return 2
        e = {"kind": "regrep-decision", "verdict": None, "hit": a.hit, "decision": a.decision,
             "date": a.date}
        bad = regrep_decision_problems(e, today=_date.today())
        if not bad:
            try:
                raw = a.regrep.read_bytes()
                regrep = json.loads(raw)
                bad = regrep_hit_problems(regrep, a.hit)
            except (OSError, ValueError) as exc:
                bad = [f"--regrep {a.regrep}: {exc}"]
        if bad:
            print("REFUSE:\n  " + "\n  ".join(bad))
            return 2
        h = next(h for h in regrep["readings"]["stops"] if h.get("id") == a.hit)
        e.update({"number": h.get("number"), "path": h.get("path"), "regrep": str(a.regrep),
                  "regrep_sha256": hashlib.sha256(raw).hexdigest()[:16]})
    elif a.kind == "drawn":
        if not a.ref:
            print("REFUSE: `drawn` needs --ref <the drawing commit>")
            return 2
        if a.regrep is None:
            print("REFUSE: `drawn` needs --regrep <the seed regrep with the user's readings> "
                  "(section 11, §17 A7: the regrep read before the drawing)")
            return 2
        try:
            raw = a.regrep.read_bytes()
            regrep = json.loads(raw)
            bad = regrep_problems(regrep, a.ref, a.repo, st["regrep_decisions"])
        except (OSError, ValueError) as exc:
            bad = [f"--regrep {a.regrep}: {exc}"]
        if bad:
            print("REFUSE:\n  " + "\n  ".join(bad))
            return 2
        e = {"kind": "drawn", "verdict": None, "ref": a.ref, "regrep": str(a.regrep),
             "regrep_sha256": hashlib.sha256(raw).hexdigest()[:16]}
        cited = sorted({h["id"] for h in regrep["readings"].get("stops") or []})
        if cited:              # every hit read as a use has the user's dated decision: cited
            e["regrep_decisions"] = [{"hit": i, "date": st["regrep_decisions"][i]["date"],
                                      "decision": st["regrep_decisions"][i]["decision"]}
                                     for i in cited]
            for c in e["regrep_decisions"]:
                print(f"hit {c['hit']} read as a use: the user's decision of {c['date']}: "
                      f"{c['decision']}")
        between = _commits_between(a.repo, str(regrep["drawing_commit"]), a.ref)
        if between is not None:       # the review's M4: the commits since the regrep, shown
            e["regrep_commits_to_ref"] = len(between)
            print(f"the regrep's drawing commit is {len(between)} commit(s) before --ref"
                  + "".join(f"\n  {c}" for c in between[:20])
                  + ("\n  ..." if len(between) > 20 else ""))
    else:
        if a.reading is None:
            print(f"REFUSE: `{a.kind}` is recorded from its reading (--reading)")
            return 2
        raw = a.reading.read_bytes()
        try:
            e = event_from_reading(a.kind, json.loads(raw), a.skill, a.round, a.ref)
        except ValueError as exc:
            print(f"REFUSE: {exc}")
            return 2
        e["reading"] = str(a.reading)
        e["reading_sha256"] = hashlib.sha256(raw).hexdigest()[:16]
        if e["kind"] == "lock" and e["verdict"] == "LOCK":
            if a.runs is None or a.skill is None or a.round is None:
                print("REFUSE: a LOCK records each seed's final checkpoint: --skill, --round and "
                      "--runs <the runs dir> are needed")
                return 2
            try:
                e["checkpoints"] = lock_checkpoints(a.runs, a.skill, a.round)
            except FileNotFoundError as exc:
                print(f"REFUSE: {exc}")
                return 2
            for s, c in e["checkpoints"].items():
                print(f"seed {s}: {c['run']} " + ", ".join(
                    f"{f} {h[:16]}" for f, h in c["sha256"].items())
                      + f", trained at {c['training_commit']}")
    why = refusal(st, e)
    if why:
        print(f"REFUSE: {why}")
        return 2
    a.ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(a.ledger, "a") as f:
        f.write(json.dumps(e) + "\n")
    print(f"recorded: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
