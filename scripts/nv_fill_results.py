"""Fills the next version's results page, docs/nv_results.md, from the ledger and the result files.
The wording of every outcome is in docs/nv_results_template.md, fixed before any result was read;
this script picks the blocks the ledger calls for and copies the numbers into them.

  python scripts/nv_gates.py spread runs/<run> > <dir>/<run>.txt       # first, for every run
  python scripts/nv_fill_results.py --spreads <dir>                    # prints, writes nothing
  python scripts/nv_fill_results.py --spreads <dir> --write            # the page, and its spreads
  python scripts/nv_fill_results.py --interim                          # before the rules have ended

The outcome is the reader's own (polypanda.evaluation.nv_gates.State); no verdict is made here.
Every verdict in the ledger is read again from its files, and all of it must come out the same.

**It refuses** (exit 2, nothing written): a ledger that was changed, or whose tip file is gone; a
reading with a second verdict after its PASS or FAIL; rules that have not ended (use
--interim, whose page says "No result yet"); a job still running; a rule-off reading that is owed
(it may be listed as not run only after an early stop); a spread file that is missing, older than
its run or without a checkpoint; any number that is not there; a placeholder left over; a missed
result with a claim in it. It never fills in a number of its own. Home folders and e-mail
addresses are cut out of quoted words; read the quotes before publishing all the same."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import nv_gates as ng  # noqa: E402
from polypanda.evaluation import nv_sets  # noqa: E402

TEMPLATE = ROOT / "docs" / "nv_results_template.md"
BLOCK = re.compile(r"<!-- block: (\S+) -->\n(.*?)<!-- /block -->", re.S)
HOLE = re.compile(r"\{\{(\w+)\}\}")
LEFT = re.compile(r"\{\{|\}\}|TODO|TBD|<!-- /?block|\bNone\b|\bnan\b")
PRIVATE = re.compile(r"/home/\w|[/\\]Users[/\\]\w|[\w.+-]+@[\w-]+\.\w")
Q0, Q1 = "\x02", "\x03"                     # around quoted words, until the page is checked
MARKER = "*Filled by `scripts/nv_fill_results.py`; not edited by hand.*"
GRIPS = (("Requests", "grip_requests"), ("First accepted", "first_request_accepted"),
         ("Refused: height", "refused_height"), ("pads", "refused_pad"), ("turn", "refused_yaw"),
         ("reopening", "refused_reopening"), ("moving", "grip_moving"),
         ("Let go: height", "hold_rejected_height"), ("pads", "hold_rejected_pad"),
         ("turn", "hold_rejected_yaw"))


class Refuse(RuntimeError):
    """The page cannot be filled from what is there."""


def need(d, *path):
    """d[path[0]][path[1]]..., refused when it is not there or empty."""
    got = d
    for k in path:
        try:
            got = got[k]
        except (KeyError, IndexError, TypeError):
            got = None
        if got is None:
            raise Refuse(f"missing: {' > '.join(map(str, path))}")
    return got


class Template:
    def __init__(self, path: Path) -> None:
        found = BLOCK.findall(path.read_text(encoding="utf-8"))
        self.blocks = {k: v.strip() for k, v in found}
        if len(self.blocks) != len(found):
            raise Refuse(f"{path}: a block is there twice")

    def fill(self, key: str, **values) -> str:
        if key not in self.blocks:
            raise Refuse(f"the template has no block {key!r}")

        def put(m: re.Match) -> str:
            v = values.get(m[1])
            if v is None:
                raise Refuse(f"{key}: nothing for {{{{{m[1]}}}}}")
            return str(v)
        return HOLE.sub(put, self.blocks[key])


# --- how things are written ----------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{100.0 * x:.1f}"


def of(k: int, n: int, ci) -> str:
    return f"{k} of {n} ({pct(ci[0])}–{pct(ci[1])} %)"


def num(x) -> str:
    return f"{x:g}".replace("-", "−")


def secs(x: float, border: float) -> str:
    """To 1 ms; in full where the rounding would put it on `border` and it is not."""
    r = round(x, 3)
    return (f"{x:+.9f}" if r == border and round(x, 9) != border else f"{r:+.3f}").replace("-", "−")


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in
                     [head, ["---"] * len(head), *rows])


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) or "- none"


def day(e: dict) -> str:
    return need(e, "at")[:10]


def nth(k: int, what: str) -> str:
    return f"{k} {what}{'' if k == 1 else 's'}"


def label(name: str) -> str:
    """A reading's name in words."""
    rd = ng.reading(name)
    if rd.skill == "chain":
        return "the chain test"
    what = {"continue": "continue check", "unload": "gate", "place_normal": "normal gate",
            "place_corners": "corner gate", "rule_off": "gate set with the rule off"}[rd.kind]
    return f"{rd.skill} round {rd.round}'s {what}"


def arm_label(arm: str) -> str:
    s = ng.arm_seed(arm)
    return "script" if s is None else f"seed {s}"


class Filler:
    def __init__(self, root: Path, runs: Path, spreads: Path | None, tip: Path | None,
                 template: Path, interim: bool, out_name: str = "nv_results.md") -> None:
        self.root, self.runs, self.spreads_dir = root, runs, spreads
        self.interim, self.out_name = interim, out_name
        self.t, self.template = Template(template), template
        self.ledger = root / ng.RESULTS / "ledger.jsonl"
        self.text = root / nv_sets.PREREG
        words = self.text.read_text(encoding="utf-8") if self.text.is_file() else ""
        if bad := [*nv_sets.text_problems(words), *ng.text_problems(words)]:
            raise Refuse(f"{nv_sets.PREREG}: {'; '.join(bad[:3])}")
        if not self.ledger.is_file():
            raise Refuse(f"no ledger at {self.ledger}")
        if tip is None or not tip.is_file():
            raise Refuse(f"no {tip}: without it, lines cut off the ledger's end go unseen")
        self.facts = ng.Facts(ng.Ledger(self.ledger, tip).events())
        self.got = self._verified()
        # (every verdict it builds on was just read again)
        self.next = ng.State(self.facts, None).next()

    def _verified(self) -> dict[str, dict]:
        """{reading: its verdict}, each read again from its files: every field the same."""
        out = {}
        for name in self.facts.verdicts:
            if ng.reading(name).kind == "step5" or name.endswith("v42"):
                raise Refuse(f"{name}: v4.2's place did not stand, so the rules never reach this "
                             "reading and no wording is ready for it")
            if any(e["verdict"] != ng.INCOMPLETE for e in self.facts.verdicts[name][:-1]):
                raise Refuse(f"{name}: read again after its verdict. The rules read it once")
            if not self.facts.read_out(name):
                continue
            e = self.facts.readings(name)[-1]
            r = json.loads(json.dumps(ng.read(name, self.facts, self.root, None, self.runs)))
            off = sorted(k for k in r if r[k] != e.get(k))
            if off:
                raise Refuse(f"{name}: its files read again differ from the ledger in "
                             f"{', '.join(off)}")
            out[name] = r
        return out

    # --- pieces ----------------------------------------------------------------------------------
    def quote(self, words) -> str:
        """Words from the ledger, on one line, home folders and addresses cut out."""
        s = " ".join(str(words).split()).replace(f"{self.root}/", "")
        s = re.sub(r"(?:/home|(?:/mnt/\w|\w:)?[/\\]Users)[/\\][^/\\\s'\",;:)]+", "~", s)
        s = re.sub(r"[\w.+-]+@[\w-]+(\.\w+)+", "[address]", s)
        return Q0 + s.replace("<", "&lt;").replace("|", "\\|") + Q1

    def fails(self, name: str, arms=None) -> str:
        f = need(self.got, name, "failures")
        return ", ".join(f"{arm_label(a)}: {need(f, a)}" for a in arms or
                         [a for a in ng.reading(name).arms if a != ng.SCRIPT])

    def rate(self, name: str, arm: str) -> str:
        r = need(self.got, name, "reported", arm)
        return of(need(r, "failures"), need(r, "n"), need(r, "rate_95"))

    def verdict(self, name: str) -> str | None:
        return self.got[name]["verdict"] if name in self.got else None

    def bar(self, name: str) -> dict:
        return ng.RULES["bars"][ng.reading(name).kind]

    def turned(self, name: str) -> dict[str, tuple[int, int]]:
        """{arm: (half-turned modules that failed, of)}."""
        return {a: (need(g, "failures"), need(g, "n")) for a in ng.reading(name).arms
                for g in [need(self.got, name, "reported", a, f"group {ng.FLIPPED}")]}

    def turned_of(self, name: str) -> str:
        return ", ".join(f"{arm_label(a)}: {k}" for a, (k, _) in self.turned(name).items())

    def over(self, *names: str) -> str:
        """The seeds over a bar."""
        out = []
        for n in names:
            b, f = self.bar(n), need(self.got, n, "failures")
            what = f" ({label(n).split()[-2]})" if len(names) > 1 else ""
            out += [f"{arm_label(a)}{what}" for a, k in f.items() if k > b["max"]]
            if "max_flipped" in b:
                out += [f"{arm_label(a)} (half-turned)" for a, (k, _) in self.turned(n).items()
                        if k > b["max_flipped"]]
        return ", ".join(out)

    def stall(self, name: str) -> str:
        v = self.got[name]
        return self.t.fill(f"stall.{'yes' if need(v, 'stalled') else 'no'}",
                           held=need(v, "not_held"), lost=sum(need(v, "failures").values()))

    # --- the rounds ------------------------------------------------------------------------------
    def end(self, skill: str, r: int, seed: int) -> dict | None:
        a = self.facts.last(ng.run_name(skill, r, seed))
        return None if a is None else a["end"] or {"outcome": "running"}

    def begun(self, skill: str, r: int) -> bool:
        return ng.run_name(skill, r, 0) in self.facts.jobs

    def reached(self, skill: str, r: int) -> str:
        """What of an unfinished round was done."""
        ends = {s: self.end(skill, r, s) for s in ng.SEEDS}
        done = [f"seed {s}" for s, e in ends.items() if e and e["outcome"] == "finished"]
        out = [f"Trained to the end: {', '.join(done) or 'no seed'}."]
        for n in (f"continue_{skill}_r{r}", *((f"gate_unload_r{r}",) if skill == "unload" else
                                              (f"gate_place_normal_r{r}",
                                               f"gate_place_corners_r{r}"))):
            if n in self.got:
                b, said = self.bar(n), self.fails(n)
                said = f"failures: {said}; at most {b['max']} of {b['n']} each"
                if "max_flipped" in b:
                    said += (f"; half-turned bin modules among them: {self.turned_of(n)}; at most "
                             f"{b['max_flipped']} of {b['n_flipped']} each")
                out.append(f"{label(n).capitalize()}: {self.verdict(n)} ({said}).")
            elif n in {j.partition("/")[0].partition(".fix")[0] for j in self.facts.jobs}:
                out.append(f"{label(n).capitalize()}: started, no verdict.")
        return " ".join(out)

    def change(self, skill: str, r: int) -> str:
        if r == 1:
            return ""
        d = self.facts.named_round2()
        if skill == "place":
            said = self.t.fill("place.change_r2")
        elif d is None:
            said = self.t.fill("unload.change_stall")
        else:
            said = self.t.fill("unload.change_named", date=day(d), words=self.quote(need(
                d, "words")), configs=" and ".join(f"`{c}`" for c in need(d, "configs")))
        return said + "\n\n"

    def validated(self, r: int, seed: int) -> str:
        run = ng.run_name("unload", r, seed)
        a, b = (need({run: self.end("unload", r, seed)}, run, "validations", str(t))
                for t in ng.RULES["stop"]["at"])
        return (f"seed {seed} passed {a[0]} of {a[1]} validation episodes at 1.9M steps and "
                f"{b[0]} of {b[1]} at 2.0M")

    def unload_round(self, r: int) -> str:
        chk, gate = f"continue_unload_r{r}", f"gate_unload_r{r}"
        how = {s: (self.end("unload", r, s) or {"outcome": "not started"})["outcome"]
               for s in ng.SEEDS}
        stopped = [s for s in ng.SEEDS if how[s] == "stopped_2M"]
        x = {"round": r, "change": self.change("unload", r)}
        if chk in self.got:
            x["check"] = self.rate(chk, "seed0")
        if stopped:
            x["stopped"] = " and ".join(self.validated(r, s) for s in stopped)
            if 0 in stopped:
                x["stopped"] = x["stopped"][0].upper() + x["stopped"][1:]
                return self.t.fill("unload.stop_seed0", **x)
            said = {"stopped_other": "was stopped with it", "finished": "had already finished",
                    "crashed": "had crashed", "invalid": "had ended without a usable run",
                    "stopped_by_user": "was stopped by me", "not started": "never started",
                    "running": "is still being stopped"}
            return self.t.fill("unload.stop_seeds12", others=" ".join(
                f"Seed {s} {said[how[s]]}." for s in (1, 2) if s not in stopped), **x)
        if self.verdict(chk) == ng.FAIL:
            return self.t.fill("unload.check_fail", stall=self.stall(chk), **x)
        if self.verdict(gate) == ng.FAIL:
            return self.t.fill("unload.gate_fail", stall=self.stall(gate), over=self.over(gate),
                               failures=self.fails(gate), **x)
        if self.verdict(gate) == ng.PASS:
            return self.t.fill("unload.pass", failures=self.fails(gate), **x)
        return self.t.fill("unload.unfinished", reached=self.reached("unload", r), **x)

    def place_round(self, r: int) -> str:
        chk = f"continue_place_r{r}"
        gates = [f"gate_place_{k}_r{r}" for k in ("normal", "corners")]
        x = {"round": r, "change": self.change("place", r)}
        if chk in self.got:
            x["check"] = self.rate(chk, "seed0")
        if self.verdict(chk) == ng.FAIL:
            return self.t.fill("place.check_fail", **x)
        if all(g in self.got for g in gates):
            v = [self.verdict(g) for g in gates]
            x |= {"normal": self.fails(gates[0]), "corners": self.fails(gates[1]),
                  "turned": self.turned_of(gates[1])}
            if ng.FAIL not in v:
                return self.t.fill("place.pass", **x)
            return self.t.fill("place.gate_fail", normal_verdict=v[0], corners_verdict=v[1],
                               over=self.over(*gates), **x)
        return self.t.fill("place.unfinished", reached=self.reached("place", r), **x)

    def rounds(self) -> str:
        out = [self.unload_round(r) for r in (1, 2) if self.begun("unload", r)]
        d = self.facts.decided("unload_round2")
        if d is not None and d["answer"] == "no" and not self.begun("unload", 2):
            out.append(self.t.fill("unload.declined", date=day(d),
                                   words=self.quote(need(d, "words"))))
        places = [self.place_round(r) for r in (1, 2) if self.begun("place", r)]
        if not places:
            locked = ng.PASS in (self.verdict(f"gate_unload_r{r}") for r in (1, 2))
            why = "ended" if locked else "unload"
            places = [self.t.fill("place.not_begun", why=self.t.fill(
                "place.not_begun_" + ("interim" if self.next.do != "done" else why)))]
        return "\n\n".join([*out, *places])

    # --- the chain -------------------------------------------------------------------------------
    @property
    def chain_name(self) -> str | None:
        return next((n for n in self.got if ng.reading(n).kind == "chain"), None)

    def median(self, arm: str, ci: bool = True) -> str:
        t = need(self.got, self.chain_name, "against_script", arm, "paired_time")
        if need(t, "n") == 0:
            return "no episode that both completed"
        m, (lo, hi) = need(t, "exact", "median_s"), need(t, "exact", "ci95_s")
        said = f"{secs(m, ng.RULES['win_s'])} s"
        return f"{said} ({secs(lo, 0.0)} to {secs(hi, 0.0)})" if ci else said

    def chain(self) -> str:
        if (n := self.chain_name) is None:
            ran = any(j.startswith("chain_") for j in self.facts.jobs)
            return self.t.fill("chain.unfinished" if ran else "chain.not_run")
        v, rows = self.got[n], []
        for a in ng.reading(n).arms:
            if a == ng.SCRIPT:
                rows.append(["script (baseline)", self.rate(n, a), "", "", "", "", ""])
                continue
            s = need(v, "against_script", a)
            p = need(s, "mcnemar_p")
            rows.append([arm_label(a), self.rate(n, a), self.median(a),
                         need(s, "paired_time", "n"), need(s, "only_learned_failed"),
                         need(s, "only_script_failed"), "< 0.001" if p < 0.001 else f"{p:.3f}"])
        head = ["Chain", "Failures (at most 21 a seed)", "Time against the script (95 % interval)",
                "Episodes both complete", "Only this one failed", "Only the script failed",
                "McNemar p"]
        miss = v["verdict"] != ng.PASS
        return self.t.fill("chain.read", verdict="Missed" if miss else "Passed",
                           table=table(head, rows),
                           time_note="\n" + self.t.fill("chain.time_note_miss") if miss else "")

    # --- the headline ----------------------------------------------------------------------------
    def used(self) -> str:
        return (f"{nth(need(self.next.result, 'rounds', 'unload'), 'unload round')} and "
                f"{nth(need(self.next.result, 'rounds', 'place'), 'place round')}")

    def passed(self) -> str:
        names = need(self.next.result, "passed")
        return self.t.fill("passed.some", list=", ".join(map(label, names))) if names else \
            self.t.fill("passed.none")

    def failed(self) -> str:
        """Every 2M stop and every FAIL, in order: a pass or a miss never hides them."""
        out = []
        for sk in ("unload", "place"):
            for r in (1, 2):
                if any((self.end(sk, r, s) or {}).get("outcome") == "stopped_2M" for s in ng.SEEDS):
                    out.append(f"{sk} round {r} (the 2M stop)")
                out += [label(n) for n in self.judged() if self.verdict(n) == ng.FAIL and
                        (ng.reading(n).skill, ng.reading(n).round) == (sk, r)]
        return self.t.fill("failed.some", list=", ".join(out)) if out else \
            self.t.fill("failed.none")

    def headline(self) -> str:
        n = self.next
        if n.do != "done":
            return self.no_result()
        r, said = n.result, need(n.result, "headline")
        x = {"headline_words": said, "rounds_used": self.used(), "failed": self.failed()}
        if (c := self.chain_name) is not None and (not r["missed"] or "the chain did not" in said):
            learned = [a for a in ng.reading(c).arms if a != ng.SCRIPT]
            x |= {"failures": self.fails(c), "script": self.rate(c, ng.SCRIPT)}
        if not r["missed"]:
            wins = {a: need(self.got, c, "against_script", a, "win") for a in learned}
            return self.t.fill(
                "headline.pass_faster" if r["speed"] == ng.FASTER else "headline.pass_not_faster",
                claim=said, speed=r["speed"],
                medians=", ".join(f"{arm_label(a)}: {self.median(a)}" for a in learned),
                no_win=", ".join(arm_label(a) for a in learned if not wins[a]) or "no seed", **x)
        if said == "Missed: each skill passed alone, the chain did not":
            return self.t.fill("headline.chain_miss", **x)
        if said == "Missed: the learned unload passed, the place did not":
            return self.t.fill("headline.place_miss",
                               place_rounds=nth(r["rounds"]["place"], "round"), **x)
        if said.startswith("Missed ("):
            last = "last_two" if r["rounds"]["unload"] == 2 else "last_declined"
            return self.t.fill("headline.unload_miss", last_round=self.t.fill(f"unload.{last}"),
                               **x)
        if said == "Missed, out of time":
            return self.t.fill("headline.out_of_time", hours_used=f"{n.hours:.2f}", why=n.why,
                               passed=self.passed(), **x)
        if said.startswith("Missed, stopped early after "):
            d = self.facts.decided("stop")
            before = [f"{label(e['reading'])} ({e['verdict']})" for v in
                      self.facts.verdicts.values() for e in v if e["n"] < d["n"]]
            return self.t.fill("headline.stopped", date=day(d), words=self.quote(need(d, "words")),
                               read_before=", ".join(before) or "no gate or check",
                               passed=self.passed(), **x)
        raise Refuse(f"no wording for the reader's headline {said!r}")

    def no_result(self) -> str:
        n = self.next
        name = n.readings[0] if n.readings else (n.about or "").removeprefix("incomplete ")
        bad = [e for e in self.facts.readings(name) if e["verdict"] == ng.INCOMPLETE]
        if bad:
            return self.t.fill("headline.interim_incomplete", what=label(name),
                               times=f"{len(bad)} time{'' if len(bad) == 1 else 's'}")
        if n.do == "user":
            return self.t.fill("headline.interim_decision", why=self.quote(n.why))
        what = [f"start `{s}`" for s in n.steps] + [f"read {label(r)}" for r in n.readings]
        return self.t.fill("headline.interim", next=" or ".join(what) or self.quote(n.why))

    # --- always reported -------------------------------------------------------------------------
    def judged(self) -> list[str]:
        return [n for n in self.got if ng.reading(n).kind != "rule_off"]

    def name(self, n: str) -> str:
        k = self.facts.attempt(n)
        return label(n)[0].upper() + label(n)[1:] + (f" (attempt {k})" if k > 1 else "")

    def all_failed(self, n: str, a: str) -> bool:
        r = need(self.got, n, "reported", a)
        return need(r, "failures") == need(r, "n")

    def gates(self) -> tuple[str, str]:
        rows, turned = [], False
        for n in self.judged():
            b = self.bar(n)
            flip = self.turned(n) if "max_flipped" in b else {}
            turned |= bool(flip)
            for a in ng.reading(n).arms:
                extra, bar = "", f"{b['max']} of {b['n']}"
                if a in flip:
                    extra = of(*flip[a], ng.interval(*flip[a]))
                    bar += f", half-turned {b['max_flipped']} of {b['n_flipped']}"
                rows.append([self.name(n), arm_label(a), self.rate(n, a), extra,
                             "no bar" if a == ng.SCRIPT else bar,
                             "" if a == ng.SCRIPT else self.verdict(n)])
        if not rows:
            return self.t.fill("gates.none"), ""
        return table(["Test", "Arm", "Failures (95 % interval)", "Half-turned that failed",
                      "Most allowed", "Verdict of the test, all seeds together"], rows), \
            self.t.fill("gates.turned_note") if turned else ""

    def ruleoff(self) -> str:
        owed = [r for r in (1, 2) if f"unload_r{r}_ruleoff" in self.next.owed]
        names, out = [n for n in self.got if ng.reading(n).kind == "rule_off"], []
        if names:
            rows = [[self.name(n), arm_label(a), self.rate(n, a), self.kinds_of(n, a)]
                    for n in names for a in ng.reading(n).arms]
            out.append(self.t.fill("ruleoff.read", table=table(
                ["Policy", "Arm", "Failures (95 % interval)", "By stage"], rows)))
        if owed:
            which = ", ".join(f"unload round {r}" for r in owed)
            early = self.next.do == "done" and "stopped early" in self.next.result["headline"]
            if not early and not self.interim:
                raise Refuse(f"the reading with the rule off is owed ({which}): run and read it "
                             "first. It can be listed as not run only after an early stop")
            out.append(self.t.fill("ruleoff.not_run" if early else "ruleoff.interim", which=which))
        return "\n\n".join(out) or self.t.fill("ruleoff.none")

    def counted(self, n: str, a: str) -> None:
        """Refused unless every episode that ran has every grip counter: the reader adds a missing
        one as 0."""
        f = ng.folder(n, self.facts.attempt(n), self.root / ng.RESULTS) / f"{a}.json"
        for r in ng.load_json(f)["rows"]:
            if r.get("failure") != "crashed" and (
                    lost := [c for _, c in GRIPS if c not in (r.get("stats") or {})]):
                raise Refuse(f"{n}, {a}, episode {r['i']}: no count of {', '.join(lost)}")

    def grips(self) -> str:
        rows = []
        for n in self.judged():
            for a in ng.reading(n).arms if "unload" in ng.reading(n).stages else ():
                g = need(self.got, n, "reported", a).get("grips")
                if g is None and self.all_failed(n, a):
                    rows.append([self.name(n), arm_label(a), "none recorded",
                                 *[""] * len(GRIPS)])
                    continue
                self.counted(n, a)
                k = need(self.got, n, "reported", a, "grips", "episodes")
                rows.append([self.name(n), arm_label(a), k, *(
                    f"{need(g, c)} ({need(g, c) / k:.2f})" for _, c in GRIPS)])
        return self.t.fill("grips.intro") + "\n\n" + table(
            ["Test", "Arm", "Episodes", *(h for h, _ in GRIPS)], rows) if rows else \
            self.t.fill("grips.none")

    def kinds_of(self, n: str, a: str) -> str:
        r = need(self.got, n, "reported", a)
        k = need(r, "failure_kinds")
        if sum(k.values()) != need(r, "failures"):
            raise Refuse(f"{n}, {a}: its failures by stage do not add up")
        return ", ".join(f"{w} {c}" for w, c in k.items()) or "none"

    def kinds(self) -> str:
        out, alone = [], [n for n in self.judged() if n != self.chain_name]
        if (c := self.chain_name) is not None:
            arms = ng.reading(c).arms
            every = {a: need(self.got, c, "reported", a, "failure_kinds") for a in arms}
            for a in arms:
                self.kinds_of(c, a)
            ks = sorted({k for v in every.values() for k in v})
            out.append("**The chain, beside the script** (failures of "
                       f"{self.bar(c)['n']} episodes each)\n\n" + (table(
                ["Stage: failure", *map(arm_label, arms)],
                [[k, *(every[a].get(k, 0) for a in arms)] for k in ks]) if ks else
                "No episode failed in any arm."))
        else:
            out.append(self.t.fill("kinds.no_chain"))
        if alone:
            out.append(table(["Test", "Arm", "Failures by stage"], [
                [self.name(n), arm_label(a), self.kinds_of(n, a)] for n in alone
                for a in ng.reading(n).arms]))
        return "\n\n".join(out)

    def offsets(self) -> str:
        rows = []
        for n in self.judged():
            unload = "unload" in ng.reading(n).stages
            for a in ng.reading(n).arms:
                r = need(self.got, n, "reported", a)
                if "off_mm" not in r and (not unload or self.all_failed(n, a)):
                    continue                               # (no module was ever held)
                row = [self.name(n), arm_label(a)]
                for ax in ("pads", "height"):
                    row += [" / ".join(num(need(r, "off_mm", f"{w} {ax}", q)) for q in
                                       ("min", "p10", "p50", "p90", "max"))
                            for w in ("true", "believed")]
                    row.append(" / ".join(num(need(r, "true_minus_believed_mm", ax, q))
                                          for q in ("p50", "p90", "max")))
                rows.append(row)
        return self.t.fill("offsets.intro") + "\n\n" + table(
            ["Test", "Arm", "Pads: true", "Pads: believed", "Pads: error", "Height: true",
             "Height: believed", "Height: error"], rows) if rows else self.t.fill("offsets.none")

    def forces(self) -> str:
        rows = []
        for n in self.got:
            for a in ng.reading(n).arms:
                r = need(self.got, n, "reported", a)
                for st in ("unload", "place"):
                    if st not in ng.reading(n).stages or \
                            f"{st}_peak_force_n" not in r and self.all_failed(n, a):
                        continue
                    # (the scripted place never runs the code that measures the arm: its 0 is none)
                    measured = st == "unload" or a != ng.SCRIPT
                    rows.append([self.name(n), arm_label(a), st, *(
                        " / ".join(num(need(r, f"{st}_{k}_n", q)) for q in ("p90", "max"))
                        if k == "peak_force" or measured else "not measured"
                        for k in ("peak_force", "peak_arm_force"))])
        return self.t.fill("forces.intro") + "\n\n" + table(
            ["Test", "Arm", "Skill", "Contact", "The arm itself"], rows) if rows else \
            self.t.fill("gates.none")

    def spread_of(self, run: str) -> list[tuple[str, dict]]:
        """The run's saved spreads: every checkpoint on disk, and no other."""
        d = self.runs / run
        want = [p.stem for p in (d / "checkpoints").glob("model_vecnormalize_*_steps.pkl")]
        want += ["final_vecnormalize"] if (d / "final_vecnormalize.pkl").exists() else []
        if not want:
            if (self.facts.last(run)["end"] or {}).get("outcome") == "finished":
                raise Refuse(f"{run} finished, but no checkpoint is in {d}")
            return []
        f = None if self.spreads_dir is None else self.spreads_dir / f"{run}.txt"
        if f is None or not f.is_file():
            raise Refuse(f"no spread of the x/y inputs for {run}: save `python scripts/nv_gates.py "
                         f"spread {d}` as <dir>/{run}.txt and give --spreads <dir>")
        if f.stat().st_mtime < max(p.stat().st_mtime for p in (
                *(d / "checkpoints").glob("*.pkl"), *d.glob("final_vecnormalize.pkl"))):
            raise Refuse(f"{f}: older than {run}'s checkpoints (another attempt's?): save it again")
        try:
            got = [(k, json.loads(v)) for k, v in (x.split(" ", 1) for x in
                                                   f.read_text(encoding="utf-8").splitlines())]
            ok = all(v and set(v) == set(got[0][1]) and all(map(ng._is_num, v.values()))
                     for _, v in got)
        except (ValueError, TypeError, IndexError):
            got, ok = [], False
        if not ok or sorted(k for k, _ in got) != sorted(want):
            raise Refuse(f"{f}: not the spread at every checkpoint of {d}")
        return got

    def spreads(self) -> tuple[str, str]:
        """(the page's section, the page with every checkpoint or "")."""
        if self.next.do != "done":
            return self.t.fill("spreads.interim"), ""
        rows, tables = [], []
        for run in sorted(j for j in self.facts.jobs if re.fullmatch(r"nv_\w+_seed\d", j)):
            got = self.spread_of(run)
            if not got:
                rows.append([f"`{run}`", "no checkpoint", "", "", ""])
                continue
            for k in got[0][1]:
                xs = [v[k] for _, v in got]
                rows.append([f"`{run}`", k, num(xs[0]), num(xs[-1]),
                             f"{num(min(xs))} to {num(max(xs))}"])
            tables.append(f"## `{run}`\n\n" + table(["Checkpoint", *got[0][1]], [
                [k.removeprefix("model_vecnormalize_").removesuffix("_vecnormalize").replace(
                    "_steps", ""), *map(num, v.values())] for k, v in got]))
        if not tables:
            return self.t.fill("spreads.none"), ""
        other = f"{Path(self.out_name).stem}_spreads.md"
        return self.t.fill("spreads.done", file=other, table=table(
            ["Run", "Input", "First", "Last", "Range"], rows)), \
            self.t.fill("spreads.page", file=self.out_name, marker=MARKER,
                        tables="\n\n".join(tables))

    def trainings(self) -> str:
        rows = []
        for job, tries in self.facts.jobs.items():
            if "/" in job:
                continue
            for k, a in enumerate(tries, 1):
                e = a["end"]
                if e is None:
                    rows.append([f"`{job}`", k, "running", "", "", "", ""])
                    continue
                v, out = e.get("validations") or {}, need(e, "outcome")
                if "unload" in job and out in ("finished", "stopped_2M"):
                    for t in ng.RULES["stop"]["at"]:
                        need({job: e}, job, "validations", str(t))
                at = ["{} of {}".format(*v[str(t)]) if str(t) in v else
                      "" if "unload" not in job else "none" for t in ng.RULES["stop"]["at"]]
                rows.append([f"`{job}`", k, out, f"{need(e, 'hours'):.2f}", *at,
                             self.quote(e["why"]) if e.get("why") else ""])
        return table(["Run", "Attempt", "Ended", "Hours", "Validation at 1.9M", "at 2.0M", "Note"],
                     rows) if rows else "No run was started."

    def raised(self) -> list[str]:
        """The episodes whose code raised, in every attempt of every test, read or not."""
        out, results = [], self.root / ng.RESULTS
        for job in (j for j in self.facts.jobs if "/" in j):
            d, arm = job.split("/")
            n, _, k = d.partition(".fix")
            end = self.facts.last(job)["end"]
            if bad := ng.kept_problems(n, arm, end, int(k or 1), results):
                raise Refuse("; ".join(bad))
            per = [x["i"] for x in ng.crash_notes(results / f"{job}.crashes.jsonl")]
            out += [f"{label(n)[0].upper()}{label(n)[1:]}{f' (attempt {k})' if k else ''}, "
                    f"{arm_label(arm)}, episode {i}: raised {nth(per.count(i), 'time')}"
                    for i in sorted(set(per))]
        return out

    def events(self) -> str:
        f, decisions = self.facts, []
        for d in f.decisions:
            x = f"{day(d)}, `{need(d, 'about')}`: {need(d, 'answer')}. \"" \
                f"{self.quote(need(d, 'words'))}\""
            if d["about"].startswith("code_fix "):
                x += " The attempt it replaced: " + "; ".join(
                    f"{arm_label(a)}: {nth(need(v, 'failures'), 'failure')} in "
                    f"{nth(need(v, 'episodes'), 'episode')}, "
                    f"{nth(need(v, 'crash_notes'), 'crash note')}"
                    for a, v in need(d, "earlier").items()) + "."
            decisions.append(x)
        ended = [(job, k, a["end"]) for job, tries in f.jobs.items()
                 for k, a in enumerate(tries, 1) if a["end"] is not None
                 and a["end"]["outcome"] not in ("finished", "done", "stopped_2M")]
        return self.t.fill(
            "events", decisions=bullets(decisions), raised=bullets(self.raised()),
            notes=bullets([f"{day(e)}: \"{self.quote(need(e, 'words'))}\"" for e in f.events
                           if e["event"] == "note"]),
            crashes=bullets([f"{day(e)}, `{job}`, attempt {k}: {e['outcome']} after "
                             f"{need(e, 'hours'):.2f} h" + (f" ({self.quote(e['why'])})"
                                                            if e.get("why") else "")
                             for job, k, e in ended]),
            incomplete=bullets([f"{day(e)}, {label(n)}, attempt {e['attempt']}: "
                                + self.quote("; ".join(need(e, "why")))
                                for n, v in f.verdicts.items() for e in v
                                if e["verdict"] == ng.INCOMPLETE]))

    # --- the page --------------------------------------------------------------------------------
    def page(self) -> tuple[str, str]:
        n = self.next
        if n.do != "done" and not self.interim:
            raise Refuse(f"the rules have not ended ({n.do}: {n.why}): there is no result to write "
                         "up. --interim gives a page that says so")
        if n.do == "done" and self.interim:
            raise Refuse("the rules have ended: run it without --interim")
        if n.do == "done" and (live := self.facts.live()):
            raise Refuse(f"still running, or their end is not noted: {', '.join(live)}")
        gates, notes = self.gates()
        spreads, other = self.spreads()
        commits = sorted({need(r, "commit") for r in self.got.values()})
        page = self.t.fill(
            "page", headline=self.headline(), before=self.t.fill("before"), rounds=self.rounds(),
            chain=self.chain(), gates=gates, gate_notes=notes, ruleoff=self.ruleoff(),
            grips=self.grips(), kinds=self.kinds(), offsets=self.offsets(), forces=self.forces(),
            spreads=spreads, trainings=self.trainings(), events=self.events(),
            hours=self.t.fill("hours", used=f"{n.hours:.2f}", apart=f"{n.hours_apart:.2f}"),
            sources=self.t.fill(
                "sources", marker=MARKER, lines=len(self.facts.events),
                ledger_sha=ng.sha256(self.ledger), text_sha=ng.sha256(self.text),
                template=f"docs/{self.template.name}", template_sha=ng.sha256(self.template),
                commits=", ".join(f"`{c}`" for c in commits) or "none: no test was read"))
        page, other = (re.sub(r"\n{3,}", "\n\n", x).strip() + "\n" if x else "" for x in
                       (page, other))
        self.look_over(page, other)
        return page.replace(Q0, "").replace(Q1, ""), other

    def look_over(self, page: str, other: str) -> None:
        """The filled page against section 10, the ledger's quoted words left out."""
        own = page + other
        if m := PRIVATE.search(own):
            raise Refuse(f"a personal detail is in the page: {m[0]!r}")
        own = re.sub(f"{Q0}[^{Q1}]*{Q1}", "", own)
        if m := LEFT.search(own):
            raise Refuse(f"a placeholder is left in the page: {m[0]!r}")
        flat = re.sub(r"\s+", " ", own.replace("**", "")).lower()
        lost = [x for x in ng.ALWAYS_SAID if x.lower() not in flat]
        r = self.next.result
        if r is None:
            if "no result yet" not in flat:
                lost.append("No result yet")
        else:
            lost += [x for x in (r["headline"], r.get("speed", "")) if x.lower() not in flat]
        if lost:
            raise Refuse(f"section 10's words are not in the page: {'; '.join(lost)}")
        claims = [x for x in (ng.CLAIM, ng.FASTER) if x.lower() in flat]
        may = () if r is None or r["missed"] else (ng.CLAIM, r["speed"])
        if extra := [x for x in claims if x not in may]:
            raise Refuse(f"a claim this result does not allow: {extra[0]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="the checkout the tests ran in")
    ap.add_argument("--runs", type=Path, help="its runs folder (default: <root>/runs)")
    ap.add_argument("--spreads", type=Path, help="a folder of <run>.txt from nv_gates.py spread")
    ap.add_argument("--tip", type=Path, default=ng.tip_path(), help="the ledger's tip file")
    ap.add_argument("--template", type=Path, default=TEMPLATE)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "nv_results.md")
    ap.add_argument("--interim", action="store_true")
    ap.add_argument("--write", action="store_true", help="write the page (default: print it)")
    ap.add_argument("--replace", action="store_true", help="over a page that is there")
    a = ap.parse_args(argv)
    try:
        page, other = Filler(a.root.resolve(), (a.runs or a.root / "runs").resolve(), a.spreads,
                             a.tip, a.template, a.interim, a.out.name).page()
        files = {a.out: page}
        if other:
            files[a.out.with_name(f"{a.out.stem}_spreads.md")] = other
        if there := [str(f) for f in files if a.write and f.exists() and not a.replace]:
            raise Refuse(f"{', '.join(there)}: there already (--replace writes over it)")
    except (Refuse, ng.LedgerError, OSError, ValueError) as e:
        print(f"REFUSE: {e}", file=sys.stderr)
        return 2
    if not a.write:
        print(page)
        return 0
    for f, x in files.items():
        f.write_text(x, encoding="utf-8")
        print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
