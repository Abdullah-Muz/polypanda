"""What the next version's judging tests share: stand-ins for nv_seeds and nv_sets where the
checkout does not have them yet, the draft text, and a made-up tree (sets, runs, result files, a
ledger) that a correct set of readings could have left behind. No physics."""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = (ROOT / "tests" / "data" / "nv_prereg_draft.md").read_text(encoding="utf-8")
COMMIT = "a" * 40


def _seeds_standin() -> types.ModuleType:
    m = types.ModuleType("polypanda.evaluation.nv_seeds")
    m.SET_SEEDS = {("unload", 1): 20261300, ("unload", 2): 20261301,
                   ("place_normal", "v42"): 20261302, ("place_normal", 1): 20261303,
                   ("place_normal", 2): 20261304, ("place_corners", "v42"): 20261305,
                   ("place_corners", 1): 20261306, ("place_corners", 2): 20261307,
                   ("chain", 1): 20261308}
    m.CONTINUE = {("unload", 1): (812000, 812199), ("unload", 2): (812200, 812399),
                  ("place", 1): (812400, 812599), ("place", 2): (812600, 812799)}
    m.STEP5 = {s: (813000 + 300 * s, 813299 + 300 * s) for s in (0, 1, 2)}
    m.REHEARSAL = (990000, 999999)
    m.present_seed = lambda s: int(s) + 500000

    def check(seeds, own):
        if any(not own[0] <= s <= own[1] for s in seeds):
            raise ValueError("outside")
    m.check = check
    return m


def _sets_standin(seeds) -> types.ModuleType:
    m = types.ModuleType("polypanda.evaluation.nv_sets")
    m.PREREG, m.LOCK = "docs/nv_preregistration.md", "configs/nv_sets_lock.yaml"
    m.SIZES = {"unload": 565, "place_normal": 565, "place_corners": 435, "chain": 600}
    m.COPIES = {"unload": ("r1", "r2"), "place_normal": ("v42", "r1", "r2"),
                "place_corners": ("v42", "r1", "r2"), "chain": ("r1",)}
    m.all_sets = lambda: [(k, c) for k, cs in m.COPIES.items() for c in cs]
    m.set_name = lambda kind, c: f"nv_{kind}_{c}"
    m.set_path = lambda kind, c, root=ROOT: Path(root) / "eval_sets" / f"nv_{kind}_{c}.json"
    m.set_seed = lambda kind, c: seeds.SET_SEEDS[kind, c if c == "v42" else int(c[1:])]

    def load_set(path, kind, c, rehearsal=False):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if (d["kind"], d["copy"], d["rehearsal"]) != (kind, c, rehearsal) or not rehearsal and (
                d["set_seed"], d["n"]) != (m.set_seed(kind, c), m.SIZES[kind]) \
                or [e["i"] for e in d["episodes"]] != list(range(d["n"])):
            raise ValueError(f"{path}: not that set")
        return d

    def lock_problems(path, name, lock):
        import yaml
        if not Path(lock).exists():
            return [f"{lock}: no lock"]
        want = (yaml.safe_load(Path(lock).read_text()) or {}).get(name)
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return [] if got == want else [f"{path}: not {name}'s sha256"]

    def text_problems(text):
        from polypanda.evaluation.v44_sets import prereg_problems
        return prereg_problems(text)

    def text_at_head(root=ROOT):
        import subprocess
        r = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{m.PREREG}"],
                           capture_output=True, text=True, encoding="utf-8")
        return r.stdout if r.returncode == 0 else ""
    m.load_set, m.lock_problems = load_set, lock_problems
    m.text_problems, m.text_at_head = text_problems, text_at_head
    return m


def modules():
    """(nv_seeds, nv_sets, nv_gates): the checkout's own, or stand-ins for the first two."""
    sys.path[:0] = [p for p in (str(ROOT / "src"),) if p not in sys.path]
    import polypanda.evaluation as pkg
    for name in ("nv_seeds", "nv_sets"):
        full = f"polypanda.evaluation.{name}"
        try:
            importlib.import_module(full)
        except ModuleNotFoundError:
            mod = _seeds_standin() if name == "nv_seeds" else _sets_standin(pkg.nv_seeds)
            sys.modules[full] = mod
            setattr(pkg, name, mod)
    from polypanda.evaluation import nv_gates
    return pkg.nv_seeds, pkg.nv_sets, nv_gates


SEEDS_MOD, SETS_MOD, ng = modules()


def script(name: str):
    """scripts/<name>.py as a module."""
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def approved(text: str = DRAFT) -> str:
    """The draft as it would read once approved."""
    lines = text.split("\n")
    at = next(i for i, x in enumerate(lines) if x.startswith("**Marks:**"))
    return "\n".join(["Approved by the user on 2026-12-27.", "",
                      "# Pre-registration: a learned unload and a learned place", "", *lines[at:]])


# --- sets ------------------------------------------------------------------------------------
def make_set(kind: str, c: str) -> dict:
    n, eps = SETS_MOD.SIZES[kind], []
    for i in range(n):
        e = {"i": i}
        if kind in ("unload", "chain"):
            e |= {"unload": {"tester": "TA", "x": i, "noise_seed": i}, "present_seed": 10_000 + i}
        if kind == "chain":
            e["place"] = {"target": {"where": "fail_bin", "pocket": None}, "y": i}
        if kind.startswith("place"):
            flipped = kind == "place_corners" and i >= n - 24
            e |= {"group": "normal" if kind == "place_normal" else
                  "flipped_bin" if flipped else "corner", "place": {"y": i}}
        if kind == "place_corners":
            e |= {"told_mm": [1.0, 0.0], "error_mm": [0.1, 0.1]}
        eps.append(e)
    return {"name": f"nv_{kind}_{c}", "kind": kind, "copy": c,
            "set_seed": SETS_MOD.set_seed(kind, c), "n": n, "rehearsal": False, "git": COMMIT,
            "script_sha256": "0" * 64, "episodes": eps}


def write_sets(root: Path, which=None) -> None:
    import yaml
    (root / "eval_sets").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(exist_ok=True)
    f = root / SETS_MOD.LOCK
    lock = (yaml.safe_load(f.read_text()) or {}) if f.exists() else {}
    for kind, c in which or SETS_MOD.all_sets():
        p = root / "eval_sets" / f"nv_{kind}_{c}.json"
        p.write_text(json.dumps(make_set(kind, c)), encoding="utf-8")
        lock[p.stem] = hashlib.sha256(p.read_bytes()).hexdigest()
    f.write_text(yaml.safe_dump(lock))


# --- result files ----------------------------------------------------------------------------
def good_row(rd, d: dict, time_s: float = 12.0) -> dict:
    r = {**d, "success": True, "failure": None, "stage": None, "time_s": time_s,
         "true_mm": [0.5, 0.0, -1.0], "belief_mm": [0.0, 0.0, -1.2]}
    for st in rd.stages:
        r[st] = {"success": True, "failure": None, "time_s": 5.0, "peak_force": 9.0}
    if "unload" in rd.stages:
        r |= {"stats": {"grip_requests": 1, "first_request_accepted": 1}, "grips": []}
    return r


def fail(r: dict, stage: str = "place", kind: str = "not_seated") -> dict:
    """The row failed at `stage`, the stages after it never run."""
    r = copy.deepcopy(r) | {"success": False, "failure": kind, "stage": stage}
    r[stage] |= {"success": False, "failure": kind}
    for later in ("unload", "present", "place")[("unload", "present", "place").index(stage) + 1:]:
        r.pop(later, None)
    return r


class World:
    """A made-up checkout after some of the readings."""

    def __init__(self, root: Path, sets=()) -> None:
        self.root, self.results, self.runs = root, root / ng.RESULTS, root / "runs"
        if sets:
            write_sets(root, sets)
        self.events: list[dict] = []

    # the ledger, in memory
    def log(self, event: str, **kw) -> dict:
        self.events.append({"n": len(self.events), "event": event, **kw})
        return self.events[-1]

    @property
    def facts(self):
        return ng.Facts(self.events)

    def state(self, now: float = 0.0, **kw):
        return ng.State(self.facts, now=now, **kw).next()

    def start(self, job: str, commit: str = COMMIT, t: float = 0.0) -> None:
        self.log("start", job=job, step="?", commit=commit, t=t, pid=1)

    def end(self, job: str, outcome: str, hours: float = 1.0, **kw) -> None:
        self.log("end", job=job, outcome=outcome, hours=hours, **kw)

    def job(self, job: str, outcome: str, hours: float = 1.0, commit: str = COMMIT, **kw) -> None:
        self.start(job, commit)
        self.end(job, outcome, hours, **kw)

    def train(self, run: str, outcome: str = "finished", hours: float = 5.0) -> None:
        """A run's files, and its start and end in the ledger."""
        d = self.runs / run
        d.mkdir(parents=True, exist_ok=True)
        for f in ("final_model.zip", "final_vecnormalize.pkl", "env_config.yaml"):
            (d / f).write_text(f"{run} {f}")
        more = {"models": ng.model_record(d)} if outcome == "finished" else {}
        self.job(run, outcome, hours, **more)

    def verdict(self, name: str, verdict: str, **kw) -> None:
        """A reading's verdict, its jobs run, without files."""
        rd, f = ng.reading(name), self.facts
        for arm in rd.arms:
            if f.last(f.job(name, arm)) is None:
                self.job(f.job(name, arm), "done", 0.1)
        self.log("reading", reading=name, attempt=f.attempt(name), verdict=verdict,
                 **{"failures": {}, "stalled": False, "win": False, **kw})

    # files
    def rows(self, name: str, arm: str, n_fail: int = 0, time_s: float = 12.0, **how) -> list[dict]:
        rd = ng.reading(name)
        if rd.set is not None:
            eps = make_set(*rd.set)["episodes"][:rd.n]
            heads = [{"i": e["i"], "episode_sha": ng.episode_sha(e),
                      **{k: e[k] for k in ("group", "told_mm", "error_mm") if k in e}} for e in eps]
        else:
            lo, _ = rd.seeds(ng.arm_seed(arm))
            heads = [{"i": i, "episode_sha": f"{arm}{i}", "reset_seed": lo + i,
                      **({"present_seed": SEEDS_MOD.present_seed(lo + i)}
                         if "present" in rd.stages else {})} for i in range(rd.n)]
        out = [good_row(rd, h, time_s + 0.001 * (h["i"] % 7)) for h in heads]
        how = {"stage": rd.stages[-1] if rd.stages != ("unload", "present") else "unload",
               "kind": "damage", **how}
        out = [fail(r, **how) if r["i"] < n_fail else r for r in out]
        return [{**r, "counted": True} for r in out] if rd.kind == "step5" else out

    def header(self, name: str, arm: str, **over) -> dict:
        rd, s = ng.reading(name), ng.arm_seed(arm)
        p = None if rd.set is None else ng.set_file(rd, self.root)
        span = None if s is None else rd.seeds(s)
        return {"reading": name, "skill": rd.skill, "round": rd.round, "arm": arm,
                "attempt": self.facts.attempt(name), "set": None if p is None else p.stem,
                "set_sha256": None if p is None else ng.sha256(p),
                "seeds": None if span is None else list(span), "n": rd.n,
                "models": {k: ng.model_record(self.runs / r) for k, r in rd.runs(arm).items()},
                "grip_rule": None if rd.kind == "rule_off" or "unload" not in rd.stages
                else dict(ng.GRIP_RULE),
                "judge": "render" if "present" in rd.stages else None, "git": COMMIT,
                "changed_code": [], "rehearsal": False, "stand_in": False, **over}

    def folder(self, name: str) -> Path:
        return ng.folder(name, self.facts.attempt(name), self.results)

    def write(self, name: str, arm: str, rows: list[dict] | None = None, header: dict | None = None,
              crashes=()) -> Path:
        """An arm's finished files, and its job in the ledger."""
        d = self.folder(name)
        d.mkdir(parents=True, exist_ok=True)
        rows = self.rows(name, arm) if rows is None else rows
        header = self.header(name, arm) if header is None else header
        (d / f"{arm}.part.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in (header, *rows)))
        (d / f"{arm}.json").write_text(json.dumps({"header": header, "rows": rows}))
        if crashes:
            (d / f"{arm}.crashes.jsonl").write_text(
                "".join(json.dumps({"i": i, "error": "x"}) + "\n" for i in crashes))
        job = self.facts.job(name, arm)
        if self.facts.last(job) is None:
            self.job(job, "done", 0.1)
        return d / f"{arm}.json"

    def read(self, name: str) -> dict:
        return ng.read(name, self.facts, root=self.root)


def edit(path: Path, change) -> None:
    """Change a finished arm's file and its part file alike: only the change itself can be seen."""
    d = json.loads(path.read_text())
    change(d)
    path.write_text(json.dumps(d))
    path.with_name(path.name.replace(".json", ".part.jsonl")).write_text(
        "".join(json.dumps(x) + "\n" for x in (d["header"], *d["rows"])))
