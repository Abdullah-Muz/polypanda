"""The next version's reader (its pre-registration, `nv_sets.PREREG`: "the text"). It decides every
rule of the text except where the text says "you decide"; there it waits for the user's words in the
ledger. scripts/nv_gates.py is its command line.

- **`RULES`** is the one table of bars, limits and charges; `text_problems` compares it with the
  text, and the launcher refuses to run when they differ.
- **`read`** checks a reading's files (polypanda.evaluation.nv_run writes them) and gives PASS,
  FAIL or INCOMPLETE. INCOMPLETE wins: whatever is missing, mixed, or not the text's (set, seeds,
  commit, model files, a rehearsal, a duplicate, a row that contradicts itself) is never a PASS and
  never a FAIL.
- **`Ledger`** is results/nv/ledger.jsonl: one line per event, appended only. Each line carries the
  hash of the line before it, so a changed or removed line is seen.
- **`State`** replays the ledger through section 4's table: what may run next, or the result with
  section 10's headline. It does not take a verdict's word for it: `backed` reads the files again.

Readings (a folder each under results/nv/): `continue_unload_r1`, `gate_unload_r1`,
`ruleoff_unload_r1`, `step5_r1` (the unload's round), `continue_place_r1`,
`gate_place_normal_r1|v42`, `gate_place_corners_r1|v42`, `chain_u1_p1|pv42`."""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from polypanda.evaluation import nv_seeds, nv_sets
from polypanda.evaluation import v44_gates as vg

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path("results/nv")
SEEDS = (0, 1, 2)
PASS, FAIL, INCOMPLETE = "PASS", "FAIL", "INCOMPLETE"
FASTER, NOT_FASTER = ("faster than the scripted chain under the same grip rule",
                      "not shown to be faster")
READ = "READ"                              # a reading with no bar (the rule switched off)
SCRIPT = "script"
FLIPPED = "flipped_bin"

# --- the text's numbers, once --------------------------------------------------------------------
RULES = {
    "bars": {                              # sections 4 and 5: episodes and most failures, a seed
        "continue": {"n": 200, "max": 5},
        "step5": {"n": 200, "max": 5, "tried": 300},
        "unload": {"n": 565, "max": 10},
        "place_normal": {"n": 565, "max": 10},
        "place_corners": {"n": 435, "max": 14, "n_flipped": 24, "max_flipped": 2},
        "chain": {"n": 600, "max": 21},
    },
    "rule_off_n": 200,                     # section 10: the first episodes of the gate's set
    "win_s": -0.5,                         # section 5: the paired median; its interval below 0
    "limit_s": 15.0, "limit_n": 50.0,      # "Terms": the skill's time, a contact
    "steps": {"unload": 4_000_000, "place": 1_000_000},
    "stop": {"at": (1_900_000, 2_000_000), "need": 45, "of": 60},      # section 7
    "slow_h": 8.0, "max_h": 85.0,
    # Section 9. An unload round's check and gate have 1 h together there; it is split evenly here.
    "charge": {"week1": 2.0, "unload_seed": 5.5, "unload_check": 0.5, "unload_gate": 0.5,
               "place_seed": 5.7, "place_check": 0.5, "place_gates": 3.0, "chain": 4.0},
}
# section 2, as UnloadActionConfig's fields (m, rad, m/s, steps)
GRIP_RULE = {"grip_low": -0.0015, "grip_high": -0.0008, "grip_pad": 0.001,
             "grip_yaw": math.radians(1.5), "grip_speed": 0.015, "grip_still": True,
             "hold_low": -0.0022, "hold_high": 0.0, "hold_pad": 0.001,
             "hold_yaw": math.radians(2.0), "reopen_steps": 12}
W3_STANDS = False                          # section 3's result: v4.2's place does not stand
# section 6 [D3]: the one change the user names for a second unload round without a stall
NAMED_R2 = ("configs/nv_unload_r2_named_ppo.yaml", "configs/nv_unload_r2_named.yaml")
CLAIM = ("In simulation, a learned unload hands modules to a learned place. The unload works "
         "inside a grip rule that refuses grips the cell believes are off centre. The camera "
         "presentation between them is scripted.")
V42_NOTE = "v4.2's learned place, unchanged"
ALWAYS_SAID = (
    "simulation only", "the rule does part of the centring", "the presentation is scripted",
    "the chain bar (21 of 600) is looser than v4.4's (15 of 1,200)",
    "nothing here shows that the full cell got better")
GRIP_COUNTS = ("grip_requests", "first_request_accepted", "refused_height", "refused_pad",
               "refused_yaw", "refused_reopening", "grip_moving", "hold_rejected_height",
               "hold_rejected_pad", "hold_rejected_yaw")


def interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) interval for k failures of n."""
    from scipy.stats import beta
    if not 0 <= k <= n or n < 1:
        raise ValueError(f"{k} of {n}")
    a = (1.0 - conf) / 2.0
    return (0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k)))


# --- the text against RULES ----------------------------------------------------------------------
def text_problems(text: str) -> list[str]:
    """Where the text and this module's numbers differ, or the text no longer says one of them as
    this reader expects (empty: they agree). Whether it is approved is nv_sets.text_problems'."""
    b, c, bad = RULES["bars"], RULES["charge"], []
    flat = re.sub(r"\s+", " ", text.replace("**", "").replace("\n> ", "\n"))
    n = r"([−-]?[\d,]*\.?\d+)"

    def says(what: str, pattern: str, *want: float) -> None:
        m = re.search(pattern, flat)
        if m is None:
            bad.append(f"{what}: the text does not say it as expected")
            return
        got = [float(x.replace(",", "").replace("−", "-")) for x in m.groups()]
        if len(got) != len(want) or not all(
                math.isclose(g, w, abs_tol=1e-9) for g, w in zip(got, want, strict=True)):
            bad.append(f"{what}: the text has {got}, the reader {list(want)}")
    says("continue check", rf"Continue check: {n} fresh training-stream episodes[^|]*\| "
         rf"at most {n} failures", b["continue"]["n"], b["continue"]["max"])
    says("step 5", rf"fails at most {n} of {n} of the locked unload's hand-offs",
         b["step5"]["max"], b["step5"]["n"])
    says("step 5, tried", rf"Step 5, up to {n} a seed\. Fewer than {n} presented is INCOMPLETE",
         b["step5"]["tried"], b["step5"]["n"])
    says("unload gate", rf"\| Unload, including the presentation \| {n} \| {n} \|",
         b["unload"]["n"], b["unload"]["max"])
    says("place, normal", rf"\| Place, normal hand-offs \(scripted\) \| {n} \| {n} \|",
         b["place_normal"]["n"], b["place_normal"]["max"])
    k = b["place_corners"]
    says("place, corners", rf"\| Place, window corners \({n}\) and half-turned bin \({n}\) \| {n} "
         rf"\| {n}, of which at most {n} half-turned", k["n"] - k["n_flipped"], k["n_flipped"],
         k["n"], k["max"], k["max_flipped"])
    says("chain", rf"\| Full chain \| {n} \| {n} \|", b["chain"]["n"], b["chain"]["max"])
    says("the time win", rf"paired median time to be at least {n} s shorter than the scripted "
         r"chain's, its 95 % interval below zero", -RULES["win_s"])
    says("the failure limits", rf"the skill's {n} s limit, or a contact over {n} N",
         RULES["limit_s"], RULES["limit_n"])
    says("unload steps", rf"Unload seed 0: {n}M steps from scratch", RULES["steps"]["unload"] / 1e6)
    says("place steps", rf"new place: {n}M steps from scratch", RULES["steps"]["place"] / 1e6)
    s = RULES["stop"]
    says("the 2M stop", rf"validations at {n}M and {n}M both pass fewer than {n} of {n}",
         s["at"][0] / 1e6, s["at"][1] / 1e6, s["need"], s["of"])
    says("the hours", rf"plus its charge in section 9 are at most {n}\. ", RULES["max_h"])
    says("slow training", rf"if unload seed 0 takes over {n} h, you decide", RULES["slow_h"])
    says("the rule-off reading", rf"rule switched off, on the first {n} episodes of its gate set",
         RULES["rule_off_n"])
    says("two jobs", r"At most two jobs at once")
    says("two rounds", r"At most two rounds per skill")
    says("a stall", r"at least half the failures in the reading that failed it are `not_held`")
    says("week 1's charge", rf"\| Week 1 \| {n} ", c["week1"])
    says("an unload round's charge", rf"\| Unload round: three seeds at {n} \[M\], continue check "
         rf"and gate {n} \| {n} \|", c["unload_seed"], c["unload_check"] + c["unload_gate"],
         3 * c["unload_seed"] + c["unload_check"] + c["unload_gate"])
    says("the gates' and the chain's charge", rf"\| Place gates {n}, chain {n} \[J\] \| {n} \|",
         c["place_gates"], c["chain"], c["place_gates"] + c["chain"])
    says("a place round's charge", rf"three seeds at {n} \(measured [^)]*\) \[M\], check {n} \|",
         c["place_seed"], c["place_check"])
    g, mm, deg = GRIP_RULE, 1000.0, 180.0 / math.pi
    says("the height limits", rf"\| Height along the fingers \| {n} to {n} mm[^|]*\| {n} to {n} mm "
         r"\|", mm * g["grip_low"], mm * g["grip_high"], mm * g["hold_low"], mm * g["hold_high"])
    says("the pad limits", rf"\| Offset along the pads \| ±{n} mm \| ±{n} mm \|",
         mm * g["grip_pad"], mm * g["hold_pad"])
    says("the turn limits", rf"\| Hand turn against the commanded turn \| ±{n}° \| ±{n}° \|",
         deg * g["grip_yaw"], deg * g["hold_yaw"])
    says("the hand's speed", rf"\| Hand speed \| at most {n} mm/s \| not checked \|",
         mm * g["grip_speed"])
    says("the reopening", rf"no new grip starts for {n} steps", g["reopen_steps"])
    says("the time limit", rf"more than {n} s is a failure even if", RULES["limit_s"])
    says("a test's crashes", r"A test that has crashed twice goes to you before it is started")
    for x in (FASTER, NOT_FASTER):
        if f'"{x}"' not in flat:
            bad.append(f"the headline: the text does not have {x!r}")
    if CLAIM not in flat:
        bad.append("the claim: not section 1's words")
    if ("it does not stand" not in flat) != W3_STANDS:
        bad.append("W3's result: the text and the reader differ")
    return bad


# --- readings and steps --------------------------------------------------------------------------
READING = re.compile(r"^(?:(?P<k1>continue_unload|continue_place|gate_unload|ruleoff_unload|step5)"
                     r"_r(?P<r>[12])|(?P<k2>gate_place_normal|gate_place_corners)_(?P<c>r[12]|v42)"
                     r"|chain_u(?P<u>[12])_p(?P<p>[12]|v42))$")


@dataclass(frozen=True)
class Reading:
    """What a reading is, from its name alone."""
    name: str
    kind: str                              # RULES["bars"]'s key, or "rule_off"
    skill: str                             # unload, place, chain
    round: int | str | dict                # a round, "v42", or the chain's {"unload", "place"}
    arms: tuple[str, ...]
    set: tuple[str, str] | None            # (kind, copy) of its evaluation set

    @property
    def n(self) -> int:
        return RULES["rule_off_n"] if self.kind == "rule_off" else RULES["bars"][self.kind]["n"]

    @property
    def stages(self) -> tuple[str, ...]:
        """The stages an episode of it runs."""
        if self.skill == "chain" or self.kind == "step5":
            return ("unload", "present", "place")
        return ("place",) if self.skill == "place" else ("unload", "present")

    def seeds(self, seed: int) -> tuple[int, int] | None:
        """(first, last) reset seed of its episodes for training seed `seed`; None: a set."""
        if self.kind == "continue":
            return nv_seeds.CONTINUE[self.skill, self.round]
        return nv_seeds.STEP5[seed] if self.kind == "step5" else None

    def runs(self, arm: str) -> dict[str, str]:
        """{learned part: the run it must be}: seed s of one always with seed s of the other."""
        s = arm_seed(arm)
        if s is None:
            return {}
        if self.skill == "chain":
            return {"unload": run_name("unload", self.round["unload"], s),
                    "place": run_name("place", self.round["place"], s)}
        out = {}
        if "unload" in self.stages:
            out["unload"] = run_name("unload", self.round, s)
        if "place" in self.stages:
            out["place"] = run_name("place", "v42" if self.kind == "step5" else self.round, s)
        return out


def reading(name: str) -> Reading:
    m = READING.match(name)
    if m is None:
        raise ValueError(f"{name!r}: not a reading")
    three = tuple(f"seed{s}" for s in SEEDS)
    if m["k1"]:
        r = int(m["r"])
        kind, skill, arms, kset = {
            "continue_unload": ("continue", "unload", ("seed0",), None),
            "continue_place": ("continue", "place", ("seed0",), None),
            "gate_unload": ("unload", "unload", three, ("unload", f"r{r}")),
            "ruleoff_unload": ("rule_off", "unload", tuple(f"rule_off_{a}" for a in three),
                               ("unload", f"r{r}")),
            "step5": ("step5", "unload", three, None)}[m["k1"]]
        return Reading(name, kind, skill, r, arms, kset)
    if m["k2"]:
        kind, c = m["k2"].removeprefix("gate_"), m["c"]
        return Reading(name, kind, "place", c if c == "v42" else int(c[1]), three, (kind, c))
    p = m["p"] if m["p"] == "v42" else int(m["p"])
    return Reading(name, "chain", "chain", {"unload": int(m["u"]), "place": p}, (*three, SCRIPT),
                   ("chain", "r1"))


def arm_seed(arm: str) -> int | None:
    m = re.fullmatch(r"(?:rule_off_)?seed([012])", arm)
    if m is None and arm != SCRIPT:
        raise ValueError(f"{arm!r}: not an arm")
    return None if m is None else int(m[1])


def run_name(skill: str, rnd: int | str, seed: int) -> str:
    return f"cell_place_r2_seed{seed}" if rnd == "v42" else f"nv_{skill}_r{rnd}_seed{seed}"


def folder(name: str, attempt: int, results: Path) -> Path:
    """A reading's folder; a rerun after an approved code fix gets its own (section 8)."""
    return Path(results) / (name if attempt == 1 else f"{name}.fix{attempt}")


STEP = re.compile(r"^(?:unload_r(?P<u>[12])_(?P<uw>seed0|check|seeds12|gate|ruleoff)"
                  r"|place_r(?P<p>[12])_(?P<pw>seed0|check|seeds12|gates)|(?P<v42>place_v42_gates)"
                  r"|(?P<pool>place_pool)|(?P<same>step5_r[12]|chain_u[12]_p(?:[12]|v42)))$")
POOL = "place_pool"


@dataclass(frozen=True)
class Step:
    """One launchable step: training runs (or the hand-off builder), or readings to run."""
    name: str
    runs: tuple[str, ...] = ()
    readings: tuple[str, ...] = ()
    charge: float = 0.0                    # section 9's; 0 where it has none


def step(name: str) -> Step:
    m, c = STEP.match(name), RULES["charge"]
    if m is None:
        raise ValueError(f"{name!r}: not a step")
    if m["pool"]:
        return Step(name, runs=(POOL,))
    if m["same"]:                          # a step that is one reading
        return Step(name, readings=(name,), charge=c["chain"] if name[0] == "c" else 0.0)
    if m["v42"]:
        sk, r, what = "place", "v42", "gates"
    else:
        sk = "unload" if m["u"] else "place"
        r, what = m["u"] or m["p"], m["uw"] or m["pw"]
    if what in ("seed0", "seeds12"):
        ss = (0,) if what == "seed0" else (1, 2)
        return Step(name, runs=tuple(run_name(sk, r, s) for s in ss),
                    charge=len(ss) * c[f"{sk}_seed"])
    if what == "check":
        return Step(name, readings=(f"continue_{sk}_r{r}",), charge=c[f"{sk}_check"])
    if what == "gates":
        copy = r if r == "v42" else f"r{r}"
        return Step(name, readings=tuple(f"gate_place_{k}_{copy}" for k in ("normal", "corners")),
                    charge=c["place_gates"])
    if what == "ruleoff":
        return Step(name, readings=(f"ruleoff_unload_r{r}",))
    return Step(name, readings=(f"gate_unload_r{r}",), charge=c["unload_gate"])


# --- the ledger ----------------------------------------------------------------------------------
class LedgerError(RuntimeError):
    """The ledger was altered, cut off or is another one: nothing is decided from it."""


def _line_sha(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class Ledger:
    """An append-only file of events. `tip` (outside the checkout) remembers its last line, so a
    ledger put back to an earlier state, or a second ledger, is refused."""

    def __init__(self, path: Path, tip: Path | None = None, rehearsal: bool = False) -> None:
        self.path, self.rehearsal = Path(path), bool(rehearsal)
        self.tip = None if tip is None else Path(tip)

    def events(self) -> list[dict]:
        if not self.path.exists():
            self._not_lost()
            return []
        with open(self.path, encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return self._parse(f.read())

    def _not_lost(self) -> None:
        if self.tip is not None and self.tip.exists():
            raise LedgerError(f"{self.path} is missing, but {self.tip} remembers a ledger")

    def _parse(self, text: str) -> list[dict]:
        if text and not text.endswith("\n"):
            k = text.count("\n") + 1
            raise LedgerError(f"{self.path}: its last line, line {k}, is cut off (the machine went "
                              "down while writing it). Remove that one partial line by hand, "
                              "everything after the last line break, and nothing else; then run "
                              "the command again")
        out, prev, lines = [], "", text.splitlines()
        for k, raw in enumerate(lines):
            try:
                e = json.loads(raw)
                ok = e["n"] == k and e["prev"] == prev
            except (ValueError, KeyError, TypeError):
                ok = False
            if not ok:
                raise LedgerError(f"{self.path}: line {k + 1} does not follow the one before it "
                                  "(a line was changed, removed or added by hand)")
            prev = _line_sha(raw)
            out.append(e)
        if out and (out[0].get("event") != "opened"
                    or out[0].get("rehearsal") is not self.rehearsal):
            raise LedgerError(f"{self.path}: not a {'rehearsal' if self.rehearsal else 'real'} "
                              "ledger")
        if self.tip is not None and self.tip.exists():
            t = json.loads(self.tip.read_text(encoding="utf-8"))
            if t["path"] != str(self.path.resolve()):
                raise LedgerError(f"{self.tip} remembers another ledger, {t['path']}")
            # (`next`: the line being written when the machine went down, there or not)
            if [len(lines) - 1, prev] not in (t["last"], t["next"]):
                raise LedgerError(f"{self.path}: its last line is not the one {self.tip} remembers "
                                  "(put back to an earlier state, or a line added by hand)")
        return out

    def _remember(self, last: list, then: list | None) -> None:
        if self.tip is None:
            return
        self.tip.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.tip.with_name(self.tip.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"path": str(self.path.resolve()), "last": last, "next": then}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.tip)

    def append(self, event: str, **fields) -> dict:
        """One more line, on disk before this returns."""
        if not self.path.exists():
            self._not_lost()
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if event != "opened" and not self.events():
            self.append("opened", rehearsal=self.rehearsal)
        with open(self.path, "a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            lines = f.read()
            n, prev = len(self._parse(lines)), _line_sha(lines.splitlines()[-1]) if lines else ""
            raw = json.dumps({"n": n, "prev": prev, "at": now_iso(), "event": event, **fields})
            self._remember([n - 1, prev], [n, _line_sha(raw)])
            f.write(raw + "\n")
            f.flush()
            os.fsync(f.fileno())
            self._remember([n, _line_sha(raw)], None)
        return json.loads(raw)


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def tip_path() -> Path:
    return Path.home() / "scratch" / "logs" / "nv" / "ledger_tip.json"


# how a job may end: a training finished ... invalid; a test or the hand-off builder done, crashed
OUTCOMES = ("finished", "stopped_2M", "crashed", "stopped_other", "stopped_by_user", "invalid",
            "done")


class Facts:
    """What the ledger says happened, with no rule applied."""

    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.jobs: dict[str, list[dict]] = {}          # job: its attempts, {"start", "end"|None}
        self.verdicts: dict[str, list[dict]] = {}      # reading: its "reading" events
        self.decisions = [e for e in events if e["event"] == "decision"]
        # section 5: the drawn sets, as the first training found them
        self.sets_lock = next((e["sets_lock"] for e in events if e.get("sets_lock")), None)
        for e in events:
            if e["event"] == "start":
                a = self.jobs.setdefault(e["job"], [])
                if a and a[-1]["end"] is None:
                    raise LedgerError(f"ledger line {e['n'] + 1}: {e['job']} started twice")
                a.append({"start": e, "end": None})
            elif e["event"] == "end":
                a = self.jobs.get(e["job"])
                if not a or a[-1]["end"] is not None or e.get("outcome") not in OUTCOMES:
                    raise LedgerError(f"ledger line {e['n'] + 1}: an end without its start")
                a[-1]["end"] = e
            elif e["event"] == "reading":
                self.verdicts.setdefault(e["reading"], []).append(e)

    def decided(self, about: str, after: int = -1) -> dict | None:
        """The user's last decision on `about` after ledger line `after`."""
        return next((d for d in reversed(self.decisions)
                     if d["about"] == about and d["n"] > after), None)

    def attempt(self, name: str) -> int:
        """1, and one more for each approved code fix of the reading (section 8)."""
        return 1 + sum(d["about"] == f"code_fix {name}" for d in self.decisions)

    def readings(self, name: str) -> list[dict]:
        """The verdicts of the reading's current attempt, in order."""
        a = self.attempt(name)
        return [e for e in self.verdicts.get(name, []) if e["attempt"] == a]

    def read_out(self, name: str) -> bool:
        """The current attempt has its PASS or FAIL (or READ)."""
        v = self.readings(name)
        return bool(v) and v[-1]["verdict"] != INCOMPLETE

    def job(self, name: str, arm: str) -> str:
        return f"{folder(name, self.attempt(name), Path())}/{arm}"

    def last(self, job: str) -> dict | None:
        return (self.jobs.get(job) or [None])[-1]

    def live(self) -> list[str]:
        return [j for j, a in self.jobs.items() if a[-1]["end"] is None]

    def commits(self, name: str) -> set:
        """The commits the arms of the reading's current attempt were started at."""
        return {a["start"].get("commit") for arm in reading(name).arms
                for a in self.jobs.get(self.job(name, arm), [])}

    def preregs(self, name: str) -> set:
        """The approved text's commits that the reading's current attempt was launched under."""
        sent = {e["n"]: e.get("prereg") for e in self.events if e["event"] == "launch"}
        return {sent.get(a["start"].get("launch")) for arm in reading(name).arms
                for a in self.jobs.get(self.job(name, arm), [])}

    def crashed_twice(self, name: str) -> int | None:
        """Section 8: the ledger line of the crash that sends the reading to the user, None if none
        does. Arms that crash in one launch (a WSL restart) are one crash of the test."""
        bad = [a for arm in reading(name).arms for a in self.jobs.get(self.job(name, arm), [])
               if a["end"] is not None and a["end"]["outcome"] == "crashed"]
        if len({a["start"].get("launch", a["start"]["n"]) for a in bad}) < 2:
            return None
        last = max(a["end"]["n"] for a in bad)
        return None if self.decided(f"crash {name}", last) else last

    def named_round2(self) -> dict | None:
        """The user's decision that names round 2's change of the unload, with its configs."""
        d = self.decided("unload_round2")
        return d if d is not None and d["answer"] == "yes" else None

    def trained(self, run: str) -> dict | None:
        """The end event of `run`'s finished training."""
        a = self.last(run)
        return a["end"] if a and a["end"] and a["end"]["outcome"] == "finished" else None

    def hours(self, now: float | None = None) -> float:
        """The process-hours used: week 1's charge, every ended job, every running one so far. The
        rule-off reading decides nothing and is left out (section 12)."""
        return RULES["charge"]["week1"] + self._hours(now, apart=False)

    def hours_apart(self, now: float | None = None) -> float:
        """The rule-off reading's own hours: reported, not counted."""
        return self._hours(now, apart=True)

    def _hours(self, now: float | None, apart: bool) -> float:
        now = time.time() if now is None else now
        return sum(float(a["end"]["hours"]) if a["end"] is not None
                   else max(0.0, now - float(a["start"]["t"])) / 3600.0
                   for job, attempts in self.jobs.items() for a in attempts
                   if job.startswith("ruleoff_") is apart)


# --- training ------------------------------------------------------------------------------------
def validations(run_dir: Path) -> dict[int, tuple[int, int]]:
    """{step: (passed, episodes)} of a run's validations."""
    import numpy as np
    p = Path(run_dir) / "eval" / "evaluations.npz"
    if not p.exists():
        return {}
    with np.load(p) as d:
        if "successes" not in d.files:
            return {}
        return {int(t): (int(np.sum(s)), int(np.size(s)))
                for t, s in zip(d["timesteps"], d["successes"], strict=True)}


def two_m_stop(vals: dict[int, tuple[int, int]]) -> bool | None:
    """Section 7: both validations passed fewer than 45 of 60. None: not both there, not of 60."""
    r = RULES["stop"]
    got = [vals.get(t) for t in r["at"]]
    if any(g is None or g[1] != r["of"] for g in got):
        return None
    return all(g[0] < r["need"] for g in got)


def config_problem(run_dir: Path, config: Path, seed: int) -> str | None:
    """Why a run's own record of its settings is not the committed `config` with this seed."""
    from dataclasses import replace

    import yaml

    from polypanda.environments.tasks import task_spec
    from polypanda.training.config import TrainConfig
    from polypanda.training.runner import plain
    cfg = replace(TrainConfig.from_yaml(config), seed=seed)
    env = task_spec(cfg.task).config_cls.from_yaml(Path(config).parents[1] / cfg.env_config)
    for name, want in (("config.yaml", cfg), ("env_config.yaml", env)):
        got = yaml.safe_load((Path(run_dir) / name).read_text(encoding="utf-8"))
        if got != yaml.safe_load(yaml.safe_dump(plain(want))):
            return f"its {name} is not {config.name}'s"
    return None


def training_result(run_dir: Path, skill: str, seed: int, commit: str,
                    config: Path | None = None) -> dict:
    """How a training that is no longer running ended: stopped_2M (whatever else it left), finished
    (the final checkpoint, all steps, this seed, this config, clean code at `commit`), invalid (it
    ended by itself, but not as the text's run: the user decides) or crashed."""
    import yaml
    d, vals = Path(run_dir), validations(run_dir)
    out = {"validations": {str(t): list(vals[t]) for t in RULES["stop"]["at"] if t in vals}}
    stop = two_m_stop(vals) if skill == "unload" else False
    if stop:
        return {"outcome": "stopped_2M", **out}
    if not all((d / f).is_file() for f in ("final_model.zip", "final_vecnormalize.pkl",
                                           "env_config.yaml", "metadata.yaml")):
        # (metadata is written last: it ended by itself, e.g. its own 2M stop where ours says no)
        ended = (d / "metadata.yaml").is_file()
        return {"outcome": "invalid" if ended else "crashed", "why": "no final checkpoint", **out}
    meta, bad = yaml.safe_load((d / "metadata.yaml").read_text(encoding="utf-8")) or {}, []
    g = meta.get("git") or {}
    if g.get("commit") != commit or g.get("dirty") is not False:
        bad.append(f"trained at {g.get('commit')}, dirty {g.get('dirty')}, not clean at {commit}")
    if meta.get("seed") != seed:
        bad.append(f"training seed {meta.get('seed')}, not {seed}")
    if (why := steps_problem(d, RULES["steps"][skill], int(meta.get("total_timesteps") or 0))):
        bad.append(why)
    if meta.get("init_from"):
        bad.append("not from scratch")
    if stop is None:
        bad.append("not two validations of 60 at 1.9M and 2.0M")
    if config is not None and (why := config_problem(d, config, seed)):
        bad.append(why)
    if bad:
        return {"outcome": "invalid", "why": "; ".join(bad), **out}
    return {"outcome": "finished", "models": model_record(d), **out}


def steps_problem(run_dir: Path, want: int, ran: int) -> str | None:
    """Why a run is not the text's `want` steps: neither fewer nor more were asked for, and it ran
    them (PPO always finishes its last rollout)."""
    import yaml
    try:
        c = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        asked, rollout = c["total_timesteps"], c["n_envs"] * c["ppo"]["n_steps"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return "no config.yaml to say how long it was to train"
    if asked != want or not want <= ran < want + rollout:
        return f"asked for {asked} steps and ran {ran}, not {want}"
    return None


def model_record(run_dir: Path) -> dict:
    d = Path(run_dir)
    return {"run": d.name, "which": "final",
            "model_sha256": sha256(d / "final_model.zip"),
            "vecnormalize_sha256": sha256(d / "final_vecnormalize.pkl"),
            "env_config_sha256": sha256(d / "env_config.yaml")}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_sha(ep: dict) -> str:
    return hashlib.sha256(json.dumps(ep, sort_keys=True).encode()).hexdigest()[:16]


# --- one arm's file ------------------------------------------------------------------------------
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def row_problem(rd: Reading, r: dict) -> str | None:
    """Why a row contradicts itself or the text's terms (None: it does not)."""
    ok, fail, stage = r.get("success"), r.get("failure"), r.get("stage")
    if not isinstance(ok, bool):
        return "success is not true or false"
    if fail == "crashed":
        return "a crashed success" if ok else None
    if ok != (fail is None) or ok != (stage is None):
        return f"success {ok} with failure {fail!r} at {stage!r}"
    if not ok and stage not in rd.stages:
        return f"it failed at {stage!r}"
    for st in rd.stages:
        out = r.get(st)
        if not isinstance(out, dict) or not isinstance(out.get("success"), bool):
            return f"no {st} outcome"
        if out["success"] != (st != stage):
            return f"its {st} outcome contradicts it"
        if not out["success"]:
            break
        if st != "present" and not (_is_num(out.get("time_s")) and _is_num(out.get("peak_force"))
                                    and 0 < out["time_s"] <= RULES["limit_s"]
                                    and out["peak_force"] <= RULES["limit_n"]):
            return f"a successful {st} not within {RULES['limit_s']:g} s and {RULES['limit_n']:g} N"
    ran = [r[st] for st in rd.stages if isinstance(r.get(st), dict)]
    if not _is_num(r.get("time_s")) or not all(_is_num(o.get("time_s")) for o in ran):
        return "no time"
    if abs(r["time_s"] - sum(o["time_s"] + float(o.get("drive_s") or 0.0) for o in ran)) > 0.002:
        return f"its time, {r['time_s']} s, is not its stages'"
    if "unload" in rd.stages and not isinstance(r.get("stats"), dict):
        return "no grip counts"
    return None


def load_json(path: Path):
    def refuse(x):
        raise ValueError(f"{x} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=refuse)


def set_file(rd: Reading, root: Path) -> Path:
    return Path(root) / "eval_sets" / "nv_{}_{}.json".format(*rd.set)


def sets_lock_problems(facts: Facts, root: Path) -> list[str]:
    """Why the lock of the sets is not the one the first training found (section 5)."""
    f = Path(root) / nv_sets.LOCK
    if facts.sets_lock is None:
        return ["the ledger does not say which sets were drawn when training started"]
    if not f.is_file() or sha256(f) != facts.sets_lock:
        return [f"{nv_sets.LOCK} is not the one the first training found: a set was replaced"]
    return []


def _set_episodes(rd: Reading, root: Path, facts: Facts
                  ) -> tuple[list[str], str | None, list[dict]]:
    """(problems, the set file's sha256, its episodes' identities) for a reading on a set."""
    p = set_file(rd, root)
    if not p.is_file():
        return [f"no {p}"], None, []
    bad = sets_lock_problems(facts, root) + nv_sets.lock_problems(p, p.stem,
                                                                  Path(root) / nv_sets.LOCK)
    try:
        eps = nv_sets.load_set(p, *rd.set)["episodes"]
    except (ValueError, KeyError) as e:
        return [*bad, str(e)], None, []
    return bad, sha256(p), [{"sha": episode_sha(e), "group": e.get("group")} for e in eps[:rd.n]]


def same_rule(got, want: dict = GRIP_RULE) -> bool:
    """`got` is section 2's rule, number for number."""
    return isinstance(got, dict) and set(got) == set(want) and all(
        v is want[k] if isinstance(want[k], bool) else
        _is_num(v) and math.isclose(v, want[k], abs_tol=1e-9) for k, v in got.items())


def arm_problems(rd: Reading, arm: str, data, *, commit: str | None, attempt: int,
                 set_sha: str | None, episodes: list[dict], models: dict) -> list[str]:
    """Why an arm's file is not the text's reading of it (empty: it is)."""
    if not (isinstance(data, dict) and set(data) == {"header", "rows"}
            and isinstance(data["header"], dict) and isinstance(data["rows"], list)
            and all(isinstance(r, dict) for r in data["rows"])):
        return ["not a header and rows"]
    h, rows, bad = data["header"], data["rows"], []
    if h.get("rehearsal") is not False:
        bad.append("a rehearsal")
    if h.get("stand_in") is not False:
        bad.append("something stood in for a learned skill")
    s = arm_seed(arm)
    span = None if s is None else rd.seeds(s)
    want = {"reading": rd.name, "skill": rd.skill, "round": rd.round, "arm": arm,
            "attempt": attempt, "n": rd.n, "judge": "render" if "present" in rd.stages else None,
            "set": None if rd.set is None else "nv_{}_{}".format(*rd.set), "set_sha256": set_sha,
            "seeds": None if span is None else list(span)}
    bad += [f"its {k} is {h.get(k)!r}, not {v!r}" for k, v in want.items()
            if k not in h or h[k] != v]
    if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
        bad.append("the ledger has no one commit it was started at")
    elif h.get("git") != commit:
        bad.append(f"run at {h.get('git')}, not {commit}")
    if h.get("changed_code") != []:
        bad.append(f"the code differed from its commit: {h.get('changed_code')}")
    if h.get("models") != models:
        bad.append("its model files are not the ones on disk, locked or trained")
    if "unload" in rd.stages:
        g = h.get("grip_rule", 0)
        if g is not None if rd.kind == "rule_off" else not same_rule(g):
            bad.append(f"its grip rule is {g}")
    ids = [r.get("i") for r in rows]
    if rd.kind == "step5":
        bad += step5_problems(rows)
    elif json.dumps(ids) != json.dumps(list(range(rd.n))):
        bad.append(f"{len(rows)} rows, not episodes 0 to {rd.n - 1} once each, in order")
    first = next(((r.get("i"), w) for r in rows if (w := row_problem(rd, r))), None)
    if first:
        bad.append(f"episode {first[0]}: {first[1]}")
    if rd.set is not None:
        if [(r.get("episode_sha"), r.get("group")) for r in rows] != \
                [(e["sha"], e["group"]) for e in episodes]:
            bad.append("its episodes are not the set's")
    elif span is not None:
        if [r.get("reset_seed") for r in rows] != [span[0] + i for i in range(len(rows))]:
            bad.append("its reset seeds are not the text's")
        elif "present" in rd.stages and any(
                r.get("present_seed") != nv_seeds.present_seed(r["reset_seed"]) for r in rows):
            bad.append("its presentation seeds are not the reset seeds'")
        shas = [r.get("episode_sha") for r in rows if r.get("failure") != "crashed"]
        if None in shas or len(set(shas)) != len(shas):
            bad.append("two episodes are the same, or one has no identity")
    return bad


def step5_problems(rows: list[dict]) -> list[str]:
    """Section 4's note on step 5: in order, until 200 are presented, at most 300 tried."""
    b = RULES["bars"]["step5"]
    if [r.get("i") for r in rows] != list(range(len(rows))) or len(rows) > b["tried"]:
        return [f"{len(rows)} rows, not hand-offs tried once each, in order"]
    if any(r.get("counted") is not (r.get("stage") not in ("unload", "present")) for r in rows):
        return ["a hand-off is counted that was not presented, or the other way round"]
    k = sum(r["counted"] for r in rows)
    if k < b["n"]:
        return [f"{k} hand-offs presented of {len(rows)} tried, not {b['n']}"]
    if k > b["n"] or not rows[-1]["counted"]:
        return [f"it did not stop at the {b['n']}th presented hand-off"]
    return []


def counted(rd: Reading, rows: list[dict]) -> list[dict]:
    """The rows a bar counts: all, but in step 5 only the presented hand-offs."""
    return [r for r in rows if r["counted"]] if rd.kind == "step5" else rows


def expected_models(rd: Reading, arm: str, facts: Facts, runs: Path) -> tuple[dict, list[str]]:
    """({part: its model files}, problems): the files on disk now, which must also be the ones the
    ledger saw at the end of their training, or v4.2's locked ones."""
    out, bad = {}, []
    for part, run in rd.runs(arm).items():
        d = Path(runs) / run
        try:
            out[part] = model_record(d)
        except OSError as e:
            bad.append(f"{run}: {e}")
            continue
        if run.startswith("nv_"):
            t = facts.trained(run)
            if t is None or t.get("models") != out[part]:
                bad.append(f"{run}: its files are not the ones its training left (the ledger)")
        else:
            from polypanda.evaluation.v44_place import v42_lock_problems
            bad += v42_lock_problems(f"run:{d}@final", seed=arm_seed(arm))
    return out, bad


def crash_notes(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def arm_files(d: Path, arm: str) -> dict[str, str]:
    """{name: sha256} of an arm's files: what the launcher writes into the ledger at the job's end,
    and what must still be there when it is read."""
    names = [f"{arm}{x}" for x in (".json", ".part.jsonl", ".crashes.jsonl")]
    return {n: sha256(d / n) for n in names if (d / n).is_file()}


def kept_problems(name: str, arm: str, end: dict | None, attempt: int, results: Path) -> list[str]:
    """Why an arm's files are not the ones its last job left, by its `end` line (empty: they are, or
    it never ran). Only a finished `<arm>.json` may be gone: its part file makes the same again."""
    if end is None:
        return []
    now, was = arm_files(folder(name, attempt, results), arm), end.get("files") or {}
    off = sorted(k for k in now.keys() | was.keys() if now.get(k) != was.get(k)
                 and not (k == f"{arm}.json" and k in was and k not in now))
    return [f"{name}, {arm}: {', '.join(off)} changed since its job ended (the ledger): put back "
            "what it left"] if off else []


def all_done(rd: Reading, rows: list[dict]) -> bool:
    """Every episode of the arm is on disk, whether or not its file was finished."""
    if rd.kind != "step5":
        return len(rows) >= rd.n
    return len(rows) >= RULES["bars"]["step5"]["tried"] or sum(
        r.get("counted") is True for r in rows) >= rd.n


def attempt_record(name: str, facts: Facts, results: Path) -> dict:
    """What a test's current attempt left, for the ledger when a code fix replaces it (section 8):
    {arm: the episodes on disk, how many failed, crash notes, the files' hashes}."""
    d, out = folder(name, facts.attempt(name), results), {}
    for arm in reading(name).arms:
        part, rows = d / f"{arm}.part.jsonl", []
        for x in part.read_text(encoding="utf-8").splitlines()[1:] if part.is_file() else ():
            try:
                rows.append(json.loads(x))
            except ValueError:
                break                                      # (a last line cut off)
        out[arm] = {"episodes": len(rows), "all": all_done(reading(name), rows),
                    "failures": sum(r.get("success") is not True for r in rows),
                    "crash_notes": len(crash_notes(d / f"{arm}.crashes.jsonl")),
                    "files": arm_files(d, arm)}
    return out


def part_problems(d: Path, arm: str, data: dict) -> list[str]:
    """The finished file must be what its part file holds, and a crashed episode raised twice."""
    try:
        lines = [json.loads(x) for x in
                 (d / f"{arm}.part.jsonl").read_text(encoding="utf-8").splitlines()]
        notes = [x["i"] for x in crash_notes(d / f"{arm}.crashes.jsonl")]
    except (OSError, ValueError, KeyError, TypeError):
        return ["its part file or crash notes are missing or unreadable"]
    if lines != [data["header"], *data["rows"]]:
        return ["it is not what its part file holds"]
    return [f"episode {r.get('i')}: crashed, but not twice" for r in data["rows"]
            if r.get("failure") == "crashed" and notes.count(r.get("i")) < 2]


# --- a reading -----------------------------------------------------------------------------------
def read(name: str, facts: Facts, root: Path = ROOT, results: Path | None = None,
         runs: Path | None = None) -> dict:
    """The reading's verdict from its files, and what the text always reports about it."""
    rd, root = reading(name), Path(root)
    results = root / RESULTS if results is None else Path(results)
    runs = root / "runs" if runs is None else Path(runs)
    attempt, commits = facts.attempt(name), facts.commits(name)
    d, bad, set_sha, episodes, rows, files = folder(name, attempt, results), [], None, [], {}, {}
    used: list[dict] = []                                  # (each arm's models)
    commit = next(iter(commits)) if len(commits) == 1 else None
    if commit is None:
        bad.append(f"its arms were started at {len(commits)} commits, not one")
    if rd.set is not None:
        more, set_sha, episodes = _set_episodes(rd, root, facts)
        bad += more
    known = {a + x for a in rd.arms for x in (".json", ".part.jsonl", ".crashes.jsonl", ".lock")}
    if d.is_dir():
        bad += [f"{p.name}: not a file of this reading" for p in sorted(d.iterdir())
                if p.name not in known]
    for arm in rd.arms:
        p = d / f"{arm}.json"
        try:
            data = load_json(p)
        except (OSError, ValueError) as e:
            bad.append(f"{arm}: not finished, or unreadable ({type(e).__name__})")
            continue
        models, why = expected_models(rd, arm, facts, runs)
        shape = arm_problems(rd, arm, data, commit=commit, attempt=attempt, set_sha=set_sha,
                             episodes=episodes, models=models)
        why += shape
        if shape != ["not a header and rows"]:
            why += part_problems(d, arm, data)
        end = (facts.last(facts.job(name, arm)) or {}).get("end") or {}
        if end.get("outcome") != "done" or end.get("files") != arm_files(d, arm):
            why.append("its files are not the ones its job left (the ledger)")
        bad += [f"{arm}: {w}" for w in why]
        used.append(models)
        files[p.name] = sha256(p)
        if not why:
            rows[arm] = data["rows"]
    for part in ("unload", "place"):                       # three seeds are three trainings
        for k in ("model_sha256", "vecnormalize_sha256"):
            got = [m[part][k] for m in used if part in m]
            if len(set(got)) != len(got):
                bad.append(f"two seeds have one {part} file ({k})")
    out = {"reading": name, "attempt": attempt, "commit": commit, "files": files}
    if bad:
        return {**out, "verdict": INCOMPLETE, "why": bad}
    return {**out, **judge(rd, rows), "reported": {a: report(rd, r) for a, r in rows.items()},
            "crashes": {a: c for a in rd.arms if (c := crash_notes(d / f"{a}.crashes.jsonl"))}}


def judge(rd: Reading, rows: dict[str, list[dict]]) -> dict:
    """The bar, on files already checked. Every seed must pass."""
    fails = {a: sum(not r["success"] for r in counted(rd, rs)) for a, rs in rows.items()}
    if rd.kind == "rule_off":
        return {"verdict": READ, "why": [], "failures": fails}
    b, why, turned = RULES["bars"][rd.kind], [], {}
    learned = [a for a in rd.arms if a != SCRIPT]
    for a in learned:
        if fails[a] > b["max"]:
            why.append(f"{a}: {fails[a]} failures of {b['n']}, at most {b['max']}")
        if "max_flipped" in b:
            k = sum(not r["success"] for r in rows[a] if r["group"] == FLIPPED)
            turned[a] = f"{k} of {b['n_flipped']}"
            if k > b["max_flipped"]:
                why.append(f"{a}: {k} failures of {b['n_flipped']} half-turned, at most "
                           f"{b['max_flipped']}")
    out = {"verdict": FAIL if why else PASS, "why": why, "failures": fails,
           **({"half_turned_failed": turned} if turned else {})}
    if rd.skill == "unload" and rd.kind != "step5":        # section 6: did it stall?
        lost = [r for a in learned for r in rows[a] if not r["success"]]
        held = sum(r["failure"] == "not_held" for r in lost)
        out |= {"not_held": held, "stalled": bool(why) and 2 * held >= len(lost)}
    if rd.kind == "chain":
        out["against_script"] = {a: against_script(rows[a], rows[SCRIPT]) for a in learned}
        out["win"] = all(v["win"] for v in out["against_script"].values())
    return out


def against_script(learned: list[dict], script: list[dict]) -> dict:
    """Section 5's time win (v4.4's paired median and bootstrap, v44_gates.paired_time) and
    McNemar's test, which has no bar."""
    t = vg.paired_time(learned, script)
    b, c = vg.discordant(learned, script)
    return {"paired_time": t, "win": vg.time_at_most(t, RULES["win_s"]) and vg.ci_below_zero(t),
            "only_learned_failed": b, "only_script_failed": c, "mcnemar_p": vg.mcnemar_exact(b, c)}


def report(rd: Reading, all_rows: list[dict]) -> dict:
    """Section 10's "always reported" for one arm: no bar reads it."""
    import numpy as np

    def spread(xs, q=(50, 90, 100)):
        xs = [float(x) for x in xs if x is not None]
        return None if not xs else {("max" if p == 100 else "min" if p == 0 else f"p{p}"):
                                    round(float(np.percentile(xs, p)), 3) for p in q}
    rows, kinds = counted(rd, all_rows), {}
    k = sum(not r["success"] for r in rows)
    for r in rows:
        if not r["success"]:
            w = f"{r['stage'] or 'episode'}: {r['failure']}"
            kinds[w] = kinds.get(w, 0) + 1
    out = {"failures": k, "n": len(rows), "rate_95": [round(v, 5) for v in interval(k, len(rows))],
           "failure_kinds": dict(sorted(kinds.items()))}
    if rd.kind == "step5":
        out["tried"] = len(all_rows)
    for g in sorted({r["group"] for r in rows if r.get("group")}):
        rs = [r for r in rows if r["group"] == g]
        out[f"group {g}"] = {"failures": sum(not r["success"] for r in rs), "n": len(rs)}
    for st in ("unload", "place"):
        got = [r[st] for r in all_rows if isinstance(r.get(st), dict)]
        for key in ("peak_force", "peak_arm_force"):
            v = spread(o.get(key) for o in got)
            if v is not None:
                out[f"{st}_{key}_n"] = v
    out["time_s"] = spread(r["time_s"] for r in rows if r["success"])
    both = [r for r in all_rows if r.get("true_mm") and r.get("belief_mm")]
    if both:
        out["off_mm"] = {f"{what} {ax}": spread((f(r) for r in both), (0, 10, 50, 90, 100))
                         for ax, j in (("pads", 0), ("height", 2))
                         for what, f in (("true", lambda r, j=j: r["true_mm"][j]),
                                         ("believed", lambda r, j=j: r["belief_mm"][j]))}
        out["true_minus_believed_mm"] = {ax: spread(abs(r["true_mm"][j] - r["belief_mm"][j])
                                                    for r in both)
                                         for ax, j in (("pads", 0), ("height", 2))}
    stats = [r["stats"] for r in all_rows if r.get("stats")]
    if stats:                                              # (null: not counted, never a 0)
        out["grips"] = {"episodes": len(stats), **{
            c: None if any(s.get(c) is None for s in stats) else sum(s[c] for s in stats)
            for c in GRIP_COUNTS}}
    return out


# --- section 4 -----------------------------------------------------------------------------------
@dataclass
class Next:
    """What follows. `do`: "start" (`steps`), "wait", "read" (`readings`), "user" (the text says
    "you decide": `about` names the decision) or "done" (`result`)."""
    do: str
    why: str
    steps: list[str] = field(default_factory=list)
    readings: list[str] = field(default_factory=list)
    about: str | None = None
    result: dict | None = None
    owed: list[str] = field(default_factory=list)
    hours: float = 0.0
    hours_apart: float = 0.0               # the rule-off reading's, not counted


class _Halt(Exception):
    def __init__(self, nxt: Next) -> None:
        super().__init__(nxt.why)
        self.next = nxt


def backed(facts: Facts, root: Path = ROOT, results: Path | None = None,
           runs: Path | None = None) -> Callable[[dict], None]:
    """What `State` asks about every verdict it builds on: LedgerError unless the files are still
    there and give the same again."""
    seen: dict[str, dict] = {}

    def check(e: dict) -> None:
        name = e["reading"]
        if name not in seen:
            seen[name] = json.loads(json.dumps(read(name, facts, root, results, runs)))
        r = seen[name]
        off = [k for k in ("verdict", "attempt", "failures", "files", "stalled", "win")
               if r.get(k) != e.get(k)]
        if off:
            raise LedgerError(f"{name}: the ledger says {e['verdict']}, but its files read again "
                              f"differ in {', '.join(off)} ({r['verdict']}: "
                              f"{'; '.join(r['why'][:2]) or 'no reason'})")
    return check


class State:
    """Section 4's table, walked from its start over the ledger's facts. `check` sees every verdict
    before it counts (`backed`; None trusts the ledger, for made-up ones)."""

    def __init__(self, facts: Facts, check: Callable[[dict], None] | None,
                 now: float | None = None, w3_stands: bool = W3_STANDS) -> None:
        self.f, self.w3, self.used = facts, w3_stands, facts.hours(now)
        self.check, self.apart = check, facts.hours_apart(now)
        self.passed: list[str] = []
        self.rounds = {sk: sum(run_name(sk, r, 0) in facts.jobs for r in (1, 2))
                       for sk in ("unload", "place")}

    def next(self) -> Next:
        try:
            self._walk()
        except _Halt as e:
            n = e.next
        stop = self.f.decided("stop")
        if stop is not None and n.do != "done":
            live = self.f.live()
            if live:
                n = Next("wait", f"stopped by the user, but {', '.join(live)} still running")
            else:
                k = _rounds(sum(self.rounds.values()))
                n = self._missed(f"Missed, stopped early after {k}", stop.get("words", ""))
        n.owed, n.hours, n.hours_apart = self._owed(), round(self.used, 3), round(self.apart, 3)
        return n

    # --- the pieces ------------------------------------------------------------------------------
    def _halt(self, do: str, why: str, **kw):
        raise _Halt(Next(do, why, **kw))

    def _missed(self, headline: str, why: str = "", **more) -> Next:
        return Next("done", why or headline, result={
            "headline": headline, "missed": True, "rounds": dict(self.rounds),
            "passed": list(self.passed), "always_said": list(ALWAYS_SAID), **more})

    def _start(self, name: str, why: str, charge: float, checked: bool = False):
        """`name` may start, unless section 7's 85 hours forbid it (`checked`: it has started
        before and may finish)."""
        if not checked and self.used + charge > RULES["max_h"] + 1e-9:
            raise _Halt(self._missed("Missed, out of time", f"{name}: {self.used:.1f} h used and a "
                                     f"charge of {charge:g} h are over {RULES['max_h']:g} h"))
        self._halt("start", why, steps=[name])

    def _user(self, about: str, why: str, after: int = -1) -> dict:
        d = self.f.decided(about, after)
        if d is None:
            self._halt("user", why, about=about)
        return d

    def _train(self, name: str) -> bool:
        """The step's trainings: True when all have finished, False when the 2M stop fired."""
        st, todo, live, stopped = step(name), [], [], False
        for run in st.runs:
            a = self.f.last(run)
            if a is not None and a["end"] is None:
                live.append(run)
            elif a is not None and a["end"]["outcome"] == "stopped_2M":
                stopped = True
            elif a is None or a["end"]["outcome"] not in ("finished", "done"):
                todo.append(run)
        if live and stopped:
            self._halt("wait", f"the 2M stop fired, so {', '.join(live)} stops too")
        if stopped:
            return False
        for run in todo:                                   # section 8: a training crash
            bad = [a["end"] for a in self.f.jobs.get(run, [])
                   if a["end"]["outcome"] in ("crashed", "invalid")]
            if len(bad) >= 2 or bad and bad[-1]["outcome"] == "invalid":
                self._user(f"crash {run}", f"{run}: ended {len(bad)} times without a run the text "
                           f"can use ({bad[-1].get('why', 'a crash')}). It is never kept: yes "
                           "reruns it from scratch, else stop", bad[-1]["n"])
        charge = len(todo) * st.charge / len(st.runs)
        if live and (not todo or self.used + charge > RULES["max_h"]):
            self._halt("wait", f"{', '.join(live)} still running")
        if todo:
            again = any(run in self.f.jobs for run in todo)
            self._start(name, "rerun from scratch, same seed and config" if again
                        else "the next step", charge)
        return True

    def _reading(self, name: str, st: str) -> dict:
        """The reading's PASS or FAIL, or what is still to do for it."""
        got = self.f.readings(name)
        if got and got[-1]["verdict"] != INCOMPLETE:
            if self.check is not None:
                self.check(got[-1])
            if got[-1]["verdict"] == PASS:
                self.passed.append(name)
            return got[-1]
        arms = {a: self.f.last(self.f.job(name, a)) for a in reading(name).arms}
        live = [a for a, x in arms.items() if x is not None and x["end"] is None]
        if live:
            self._halt("wait", f"{name}: {', '.join(live)} still running")
        missed = [e for e in got if e["verdict"] == INCOMPLETE]
        if len(missed) >= 2:
            self._user(f"incomplete {name}", f"{name}: INCOMPLETE {len(missed)} times. Yes reads "
                       "it again once its inputs are put right; if the tools are at fault, a code "
                       f"fix (code_fix {name}) reruns it", missed[-1]["n"])
        todo = [a for a, x in arms.items() if x is None or x["end"]["outcome"] != "done"]
        for n in step(st).readings if todo else ():        # (the step would start these too)
            if not self.f.read_out(n) and (last := self.f.crashed_twice(n)) is not None:
                self._user(f"crash {n}", f"{n}: crashed twice. Yes starts it again where it "
                           "stopped; a code fix or stop are the other ways", last)
        if got:
            self._halt("start", f"{name} was INCOMPLETE, no round used: fix the inputs, finish it "
                       "if arms are missing, and read it again", steps=[st], readings=[name])
        if todo:
            begun = any(self.f.last(self.f.job(n, a)) is not None
                        for n in step(st).readings for a in reading(n).arms)
            self._start(st, f"{name}: {', '.join(todo)} to run", step(st).charge, checked=begun)
        self._halt("read", f"{name}: finished, not read yet", readings=[name])

    def _unload_round(self, r: int) -> tuple[bool, bool]:
        """(locked, stalled)."""
        if not self._train(f"unload_r{r}_seed0"):
            return False, True
        v = self._reading(f"continue_unload_r{r}", f"unload_r{r}_check")
        if v["verdict"] != PASS:
            return False, v["stalled"]
        h = float(self.f.last(run_name("unload", r, 0))["end"]["hours"])
        if h > RULES["slow_h"]:
            self._user(f"slow_training r{r}", f"unload seed 0 took {h:.1f} h, over "
                       f"{RULES['slow_h']:g}: you decide before seeds 1 and 2 start")
        if not self._train(f"unload_r{r}_seeds12"):
            return False, True
        v = self._reading(f"gate_unload_r{r}", f"unload_r{r}_gate")
        return v["verdict"] == PASS, v["stalled"]

    def _gates(self, copy: str) -> bool:
        """Both place gates, both read whatever the first one gave."""
        return all([self._reading(f"gate_place_{k}_{copy}", f"place_{copy}_gates")["verdict"]
                    == PASS for k in ("normal", "corners")])

    def _place_round(self, r: int) -> bool:
        self._train(POOL)                  # (made once; both rounds train on it)
        self._train(f"place_r{r}_seed0")
        if self._reading(f"continue_place_r{r}", f"place_r{r}_check")["verdict"] != PASS:
            return False
        self._train(f"place_r{r}_seeds12")
        return self._gates(f"r{r}")

    def _walk(self) -> None:
        u = p = None
        for r in (1, 2):
            locked, stalled = self._unload_round(r)
            if locked:
                u = r
                break
            if r == 1 and not stalled and self._user(      # section 6 [D3]
                    "unload_round2", "the unload failed, but did not stall: a second round only "
                    f"with one change that you name, committed as {' and '.join(NAMED_R2)}"
                    )["answer"] != "yes":
                break
        if u is None:
            raise _Halt(self._missed(f"Missed ({_rounds(self.rounds['unload'])} used)",
                                     "the unload failed"))
        if self.w3 and self._reading(f"step5_r{u}", f"step5_r{u}")["verdict"] == PASS \
                and self._gates("v42"):
            p = "v42"
        if p is None:
            p = next((r for r in (1, 2) if self._place_round(r)), None)
        if p is None:
            raise _Halt(self._missed("Missed: the learned unload passed, the place did not",
                                     "neither skill is adopted"))
        also = [V42_NOTE] if p == "v42" else []
        v = self._reading(f"chain_u{u}_p{p}", f"chain_u{u}_p{p}")
        if v["verdict"] != PASS:
            raise _Halt(self._missed("Missed: each skill passed alone, the chain did not",
                                     also=also, failures=v["failures"]))
        said = FASTER if v["win"] else NOT_FASTER
        self._halt("done", said, result={
            "headline": CLAIM, "speed": said, "missed": False, "also": also,
            "rounds": dict(self.rounds), "passed": list(self.passed), "failures": v["failures"],
            "always_said": list(ALWAYS_SAID)})

    def _owed(self) -> list[str]:
        """Section 10: the unload with the rule off, once its gate has been read."""
        out = []
        for r in (1, 2):
            gate, off = (self.f.readings(f"{k}_unload_r{r}") for k in ("gate", "ruleoff"))
            if gate and gate[-1]["verdict"] in (PASS, FAIL) \
                    and not (off and off[-1]["verdict"] == READ):
                out.append(f"unload_r{r}_ruleoff")
        return out


def spreads(run_dir: Path) -> list[tuple[str, dict[str, float]]]:
    """Section 10: [(checkpoint, {input: its running spread, mm})] for the x and y of the position
    inputs, from the normalization saved beside each checkpoint."""
    import pickle
    import sys

    import numpy as np
    import yaml

    from polypanda.environments.tasks import task_spec
    d = Path(run_dir)
    cls = task_spec(yaml.safe_load((d / "config.yaml").read_text())["task"]).env_cls
    slices = sys.modules[cls.__module__].OBS_SLICES
    names = [k for k in ("tcp", "target", "module") if k in slices]
    files = sorted((d / "checkpoints").glob("model_vecnormalize_*_steps.pkl"),
                   key=lambda p: int(p.name.split("_")[2]))
    out = []
    for p in [*files, d / "final_vecnormalize.pkl"]:
        if p.exists():
            with open(p, "rb") as f:
                sd = 1000.0 * np.sqrt(pickle.load(f).obs_rms.var)
            out.append((p.stem, {f"{k}_{ax}": round(float(sd[slices[k].start + j]), 1)
                                 for k in names for j, ax in enumerate("xy")}))
    return out


def always_reported(facts: Facts, runs: Path) -> list[tuple[bool, str]]:
    """Section 10's "always reported" items: (it is there, what it is and where)."""
    read = {k: v[-1] for k, v in facts.verdicts.items() if v[-1]["verdict"] != INCOMPLETE}
    judged = {k: v for k, v in read.items() if v["verdict"] != READ}
    kinds = {k: reading(k) for k in judged}

    def has(key: str, of: dict) -> bool:
        """Every arm reports it; one whose every episode failed may have nothing to report."""
        arms = [v.get("reported", {}).get(a, {}) for k, v in of.items() for a in reading(k).arms]
        return bool(arms) and all(key in x or x.get("failures", 0) == x.get("n") for x in arms)
    ends = [a["end"] for x in facts.jobs.values() for a in x if a["end"] is not None]
    crashes = [e["job"] for e in ends if e["outcome"] in ("crashed", "invalid")]
    incomplete = sum(e["verdict"] == INCOMPLETE for v in facts.verdicts.values() for e in v)
    fixes = [d for d in facts.decisions if d["about"].startswith("code_fix ")]
    out = [(has("rate_95", judged), "every gate and check per seed, with exact intervals: "
            + (", ".join(f"{k} {v['verdict']}" for k, v in judged.items()) or "none was read")),
           (True, f"every change, crash and INCOMPLETE: {len(facts.decisions)} decisions "
            f"({', '.join(d['about'] for d in facts.decisions) or 'none'}), {len(crashes)} crashes "
            f"({', '.join(crashes) or 'none'}), {incomplete} INCOMPLETE")]
    for d in fixes:
        n = {a: f"{x['failures']} of {x['episodes']}" for a, x in d.get("earlier", {}).items()}
        out.append((bool(n), f"the attempt a fix replaced, {d['about'].split()[1]}: failures {n}"))
    grips = {k: v for k, v in judged.items() if "unload" in kinds[k].stages}
    out.append((has("grips", grips), "grip requests, refusals, rejections, and first requests "
                f"accepted: {', '.join(grips) or 'no reading with an unload'}"))
    for r in (1, 2):
        if f"gate_unload_r{r}" in judged:
            k = f"ruleoff_unload_r{r}"
            out.append((k in read, f"the unload with the rule switched off: {k}, failures "
                        f"{read[k]['failures']}" if k in read else f"the unload with the rule "
                        f"switched off: {k}, not run"))
    out.append((True, f"the rule-off reading's hours, not counted: {facts.hours_apart():.2f}"))
    chain = {k: v for k, v in judged.items() if kinds[k].kind == "chain"}
    out.append((has("failure_kinds", chain), "failures by stage beside the script's: "
                f"{', '.join(chain) or 'no chain was read'}"))
    out.append((has("true_minus_believed_mm", grips), "true against believed offsets: "
                f"{', '.join(grips) or 'no reading with an unload'}"))
    forced = all(any(f"{st}_peak_force_n" in v["reported"][a] for st in ("unload", "place"))
                 for v in judged.values() for a in v.get("reported", {}))
    out.append((bool(judged) and forced, "force p90 and maximum: every reading above"))
    turned = {k: v.get("half_turned_failed") for k, v in judged.items()
              if kinds[k].kind == "place_corners"}
    out.append((bool(turned) and all(turned.values()), "half-turned modules that failed: "
                f"{turned or 'no corner gate was read'}"))
    for run in sorted(j for j in facts.jobs if re.fullmatch(r"nv_\w+_seed\d", j)):
        try:
            s = spreads(Path(runs) / run)
        except Exception as e:                             # (reported as missing, never fatal)
            s, why = [], type(e).__name__
        else:
            why = "no checkpoint"
        out.append((bool(s), f"the x/y inputs' spread at every checkpoint, {run}: " + (
            f"{len(s)} checkpoints, last {s[-1][1]}" if s else why)))
    return out


def rehearsal_run_problem(spec: str | None) -> str | None:
    """Why a rehearsal may not run `spec`: a new skill is tried on the text's episodes only."""
    if not spec or spec == SCRIPT:
        return None
    d = Path(spec.removeprefix("run:").partition("@")[0]).expanduser()
    c = d / "config.yaml"
    text = c.read_text(encoding="utf-8") if c.is_file() else ""
    if d.name.startswith("nv_") or d.resolve().name.startswith("nv_") or "configs/nv_" in text:
        return f"{spec}: a rehearsal never runs a new skill's own training"
    return None


def _rounds(k: int) -> str:
    return f"{k} round{'' if k == 1 else 's'}"


# --- the code ------------------------------------------------------------------------------------
CODE_PATHS = ("src", "scripts", "probes", "configs", "data/handoff", "eval_sets", "docs")


def code_state(root: Path = ROOT) -> dict:
    """HEAD, and what differs from it or is new under CODE_PATHS (None: git could not say)."""
    def git(*c):
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *c],
                           capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    tracked = git("diff", "--name-only", "HEAD", "--", *CODE_PATHS)
    new = git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    return {"commit": git("rev-parse", "HEAD"),
            "changed_code": None if tracked is None or new is None
            else sorted({*tracked.splitlines(), *new.splitlines()})}
