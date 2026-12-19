"""v4.4 reporting (NOT pre-registered; docs/v4_4_preregistration.md section 8 is the rule): the
write-up's aggregator. It collects every reading, gate and probe record a manifest names into the
tables section 8 says will be reported, each with its sources (path, sha256, the commit that last
changed it), and computes nothing beyond what section 8 itself names (counts, failure kinds, the
by-sign and band tables, U3's and P3's force p90, time and force p90 and max). It **emits no
verdict**: its output carries `"verdict": None` and "reported, not gating"; a gate's verdict (a
lock, a pilot, the chain's win / tie / miss and its headline) appears only quoted from the
v44_gates reading that made it, with that reading's sha256. It runs no physics, reads no GO, writes
no ledger line, and writes its output once.

Section 8, in full: "R1 and R2; the bias check; every pilot's reading (pilot 2's as disclosed
development evidence, section 4) and every NO-GO's diagnosis; every seed's dev read per round with
failure kinds; the v4.2 comparator's rows; realized offsets on both axes, by sign; every replay
under C2, Cb, C, E and I with the script's own net loss and success by offset band; the chain's
failures by stage and the scripted chain's; McNemar on the chain; the baseline arm; the pilot's
corner and the locked place under Zo; PV3, U2, U3, P3; time and force p90 and max; the stretch
sets; misses and ties; the presentation-tolerance reading, a diagnostic, never gating (...); G's
sweep (section 4); every unload dev row's presentation outcome and the scripted unload's on the
same rows; the capture verdict of every rolled-out pool and off-centre hand-off, and PV2 split by
it; the presentation finding of section 13 (development, pilot 2)."

**The manifest** (JSON; `template` prints one with every key): each key one of section 8's items
(`ITEMS`), its value the files that hold it. A "read" is a directory holding `reading.json` and
`spec.json` (scripts/v44_lock_reads.py's), or {"reading": <v44_gates output>, "spec": <the spec it
read>}; a "ref" is {"doc": <path>, "commit": <commit>} (a text read from git, its blob's id
recorded) or {"path": <file or directory>}. Relative paths are taken from the manifest's
directory, as v44_gates takes a spec's. An item the manifest leaves out is listed as NOT PROVIDED,
never filled in.

**Choices made here, not in the text** (tooling, stated in the output): U3 is v4.2's (docs/
v4_2_targets.md: "the nest force's p90", the unload's `peak_force`, against the script's); P3 is
section 3's "tray-force p90" (scripts/evaluate_place_v42.summarize's `tray_force_n_p50_p90_max`);
"time and force p90 and max" are taken over every row that carries the value, from each
evaluation the manifest names; the realized offsets are read from each row's own key (a place
evaluation's `realized_mm`, a replay's `unload_realized_mm`, a presented row's
`present.realized_mm`), by sign as v44_gates counts them.

  python -m polypanda.evaluation.v44_writeup template > manifest.json
  python -m polypanda.evaluation.v44_writeup collect --manifest manifest.json --out writeup.json \\
      [--md writeup.md]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_report as vr

REPO = vg.REPO
REPORTED = vr.REPORTED
RULE = vr.SECTION8

# section 8's items, in its order: (manifest key, section 8's words, what the key holds)
ITEMS = (
    ("r1_r2", "R1 and R2", "refs"),
    ("bias", "the bias check", "read"),
    ("pilots", "every pilot's reading", "reads"),
    ("pilot2", "pilot 2's [reading] as disclosed development evidence, section 4", "refs"),
    ("no_go_diagnoses", "every NO-GO's diagnosis", "refs"),
    ("dev_reads", "every seed's dev read per round with failure kinds", "reads"),
    ("v42_comparator", "the v4.2 comparator's rows", "(from dev_reads and place_oneshot)"),
    ("realized", "realized offsets on both axes, by sign", "(from every evaluation read)"),
    ("replays", "every replay under C2, Cb, C, E and I with the script's own net loss and "
                "success by offset band", "files"),
    ("chain", "the chain's failures by stage and the scripted chain's; McNemar on the chain",
     "read"),
    ("baseline", "the baseline arm", "read"),
    ("reported_probes", "the pilot's corner and the locked place under Zo", "files"),
    ("oneshots", "PV3, U2, U3, P3", "(place_oneshot, unload_oneshot)"),
    ("place_oneshot", "(the place one-shot reading: PV3, P3)", "read"),
    ("unload_oneshot", "(the unload one-shot reading: U2, U3)", "read"),
    ("time_force", "time and force p90 and max", "(from every evaluation read)"),
    ("stretch", "the stretch sets", "files"),
    ("misses_and_ties", "misses and ties", "(from chain)"),
    ("tolerance", "the presentation-tolerance reading, a diagnostic, never gating", "file"),
    ("g_sweep", "G's sweep (section 4)", "file"),
    ("unload_dev_presentations", "every unload dev row's presentation outcome and the scripted "
                                 "unload's on the same rows", "(from dev_reads)"),
    ("capture_verdicts", "the capture verdict of every rolled-out pool and off-centre hand-off",
     "files"),
    ("pv2_by_capture", "and PV2 split by it", "files"),
    ("presentation_finding", "the presentation finding of section 13 (development, pilot 2)",
     "refs"),
)
INPUT_KEYS = [k for k, _, what in ITEMS if not what.startswith("(")]
WORDS = {k: w for k, w, _ in ITEMS}
TEMPLATE = {
    "r1_r2": [{"doc": "docs/future_place_tolerance.md", "commit": "9f79be6"}],
    "bias": "<the bias reading: v44_gates bias --out>",
    "pilots": ["<a pilot reading (place-pilot or unload-pilot), every round>"],
    "pilot2": [{"doc": "docs/v4_2_unload_r3.md", "commit": "<v42-unload-r2's>"}],
    "no_go_diagnoses": [],
    "dev_reads": ["results/v4/v44/lock_reads/place_v2_r1",
                  "results/v4/v44/lock_reads/unload_v2_r1"],
    "replays": ["results/v4/v44/replay_models/unload_v2_r1/summary.json"],
    "chain": {"reading": "<v44_gates chain --out>", "spec": "<its spec>"},
    "baseline": {"reading": "<v44_gates baseline --out>", "spec": "<its spec>"},
    "reported_probes": ["~/scratch/logs/v44_place_v2_r1/reported_probes/summary.json"],
    "place_oneshot": {"reading": "<v44_gates place-oneshot --out>", "spec": "<its spec>"},
    "unload_oneshot": {"reading": "<v44_gates unload-oneshot --out>", "spec": "<its spec>"},
    "stretch": ["<unload_stretch_v2 and place_stretch_v2 evaluations>"],
    "tolerance": "<scripts/measure_present_tolerance.py --out>",
    "g_sweep": "<scripts/measure_unload_g.py --out>",
    "capture_verdicts": ["data/handoff/cell_place_v2_handoffs_train_v1.json",
                         "eval_sets/place_offcentre_dev_v1.json",
                         "eval_sets/place_offcentre_final_v1.json"],
    "pv2_by_capture": ["<python -m polypanda.evaluation.v44_report pv2-capture --out>"],
    "presentation_finding": [{"path": "~/scratch/claude/chainpres/"}],
}
DEV_KEYS = ("dev", "dev_script", "dev_v42", "off", "off_script")


# --- sources ------------------------------------------------------------------------------------
def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def _git(*args, root: Path = REPO) -> str | None:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


class Sources:
    """Every file read, once: its sha256 (16 hex), whether git tracks it at the checkout, the
    commit that last changed it, and a reading's own pre-registration stamp."""

    def __init__(self, base: Path, root: Path = REPO) -> None:
        self.base, self.root, self.seen = Path(base), Path(root), {}

    def path(self, p) -> Path:
        q = Path(str(p)).expanduser()
        return q if q.is_absolute() else self.base / q

    def load(self, p):
        q = self.path(p)
        if not q.is_file():
            raise FileNotFoundError(str(q))
        if str(q) not in self.seen:
            rel = None
            try:
                rel = str(q.resolve().relative_to(self.root.resolve()))
            except ValueError:
                pass
            tracked = bool(rel) and _git("ls-files", "--error-unmatch", rel,
                                         root=self.root) is not None
            commit = _git("log", "-1", "--format=%H", "--", rel, root=self.root) if tracked \
                else None
            self.seen[str(q)] = {"sha256": sha16(q), "tracked": tracked,
                                 "last_commit": commit or None}
        if q.suffix == ".jsonl":
            return [json.loads(ln) for ln in q.read_text().splitlines() if ln.strip()]
        data = json.loads(q.read_text())
        if isinstance(data, dict) and "prereg_commit" in data:
            self.seen[str(q)]["prereg_commit"] = data.get("prereg_commit")
            self.seen[str(q)]["gate"] = data.get("gate")
        return data

    def tag(self, p) -> str:
        """A source's short label: its path and sha256."""
        q = self.path(p)
        return f"{q} ({self.seen.get(str(q), {}).get('sha256', '?')})"


def read_of(entry, src: Sources) -> dict:
    """A "read" entry (module docstring): {"reading", "spec", "spec_dir", "label"} loaded."""
    if isinstance(entry, str):
        p = src.path(entry)
        entry = ({"reading": str(p / "reading.json"), "spec": str(p / "spec.json"),
                  "label": p.name} if p.is_dir() else {"reading": str(p)})
    out = {"label": entry.get("label") or Path(str(entry["reading"])).parent.name,
           "reading": src.load(entry["reading"]), "reading_path": str(src.path(entry["reading"]))}
    if entry.get("spec"):
        sp = src.path(entry["spec"])
        out["spec"], out["spec_dir"] = src.load(sp), sp.parent
    return out


def spec_file(r: dict, key_path: list, src: Sources):
    """The evaluation a read's spec names at `key_path` (e.g. ["seeds", "0", "dev"]), loaded, and
    its path; (None, None) when the spec names none."""
    v = r.get("spec")
    for k in key_path:
        v = v.get(k) if isinstance(v, dict) else None
    if not isinstance(v, str):
        return None, None
    q = Path(v).expanduser()
    q = q if q.is_absolute() else r["spec_dir"] / q
    return src.load(q), q


# --- small tables -------------------------------------------------------------------------------
def rows_of(run) -> list[dict]:
    return run["rows"] if isinstance(run, dict) else run


def actor_label(run) -> str | None:
    a = run.get("actor") if isinstance(run, dict) else None
    if not isinstance(a, dict):
        return None
    for k in ("spec", "policy", "unload", "place", "script"):
        if a.get(k):
            return str(a[k])
    return None


def set_label(run) -> str | None:
    return ((run.get("summary") or {}).get("set") if isinstance(run, dict) else None)


def q_p90_max(xs) -> dict | None:
    v = np.asarray([float(x) for x in xs if isinstance(x, (int, float))], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "p90": round(float(np.percentile(v, 90)), 3),
            "max": round(float(v.max()), 3)}


def realized_keys(rows: list[dict]) -> dict:
    """Section 8's realized offsets, by sign, of every realized key the rows carry."""
    out = {}
    for key, get in (("realized_mm", lambda r: r.get("realized_mm")),
                     ("unload_realized_mm", lambda r: r.get("unload_realized_mm")),
                     ("present.realized_mm", lambda r: (r.get("present") or {}).get(
                         "realized_mm") if isinstance(r.get("present"), dict) else None)):
        got = [{"realized_mm": get(r)} for r in rows if get(r) is not None]
        if got:
            out[key] = vg._realized_by_sign(got)
    return out


# --- the collection -----------------------------------------------------------------------------
class Writeup:
    def __init__(self, manifest: dict, base: Path, root: Path = REPO) -> None:
        self.m, self.src = manifest, Sources(base, root)
        self.root = Path(root)
        self.sections: dict = {}
        self.evaluations: list[tuple[str, dict]] = []     # (label, run) for realized / time_force
        self.problems: list[str] = []

    def section(self, key: str, tables: dict | None, notes: list[str] | None = None,
                quoted: dict | None = None, sources: list[str] | None = None) -> None:
        s = {"section8": WORDS[key], "status": "reported" if tables else "NOT PROVIDED",
             "tables": tables or {}}
        if notes:
            s["notes"] = notes
        if quoted:
            s["quoted_from_gate_readings"] = quoted
        if sources:
            s["sources"] = sources
        self.sections[key] = s

    def _eval(self, label: str, run) -> None:
        if isinstance(run, (dict, list)) and rows_of(run):
            self.evaluations.append((label, run))

    def _try(self, key: str, fn) -> None:
        if not self.m.get(key):
            self.section(key, None)
            return
        try:
            fn()
        except (FileNotFoundError, KeyError, ValueError, TypeError, AttributeError) as e:
            self.problems.append(f"{key}: {type(e).__name__}: {e}")
            self.section(key, None, [f"not read: {type(e).__name__}: {e}"])

    # refs ----------------------------------------------------------------------------------------
    def refs(self, key: str) -> None:
        rows = []
        for r in self.m[key]:
            if "doc" in r:
                blob = _git("rev-parse", f"{r['commit']}:{r['doc']}", root=self.root)
                commit = _git("rev-parse", f"{r['commit']}^{{commit}}", root=self.root)
                rows.append({"doc": r["doc"], "commit": commit or r["commit"],
                             "blob": blob, "found": blob is not None})
            else:
                p = self.src.path(r["path"])
                row = {"path": str(p), "found": p.exists()}
                if p.is_file():
                    row["sha256"] = sha16(p)
                elif p.is_dir():
                    row["files"] = sum(1 for x in p.rglob("*") if x.is_file())
                rows.append(row)
        self.section(key, {"refs": rows}, ["cited, not re-read: the numbers are the source's"])

    # readings ------------------------------------------------------------------------------------
    def bias(self) -> None:
        r = read_of(self.m["bias"], self.src)
        rd = r["reading"]
        rows = [{"check": c.get("check"), "seed": c.get("seed"), "pass": c.get("pass"),
                 "failing": len(c.get("failing") or []), "refused": len(c.get("refused") or [])}
                for c in rd.get("checks") or []]
        self.section("bias", {"checks": rows},
                     quoted={self.src.tag(r["reading_path"]): rd.get("verdict")})

    def pilots(self) -> None:
        rows, quoted = [], {}
        for e in self.m["pilots"]:
            r = read_of(e, self.src)
            rd = r["reading"]
            quoted[self.src.tag(r["reading_path"])] = {"gate": rd.get("gate"),
                                                       "round": rd.get("round"),
                                                       "verdict": rd.get("verdict")}
            items = rd.get("items") or {k: rd[k] for k in ("item1", "item2_low_z") if k in rd}
            for name, it in items.items():
                rows.append({"reading": r["label"], "gate": rd.get("gate"),
                             "round": rd.get("round"), "run": rd.get("run"), "item": name,
                             "holds": it.get("holds"),
                             "value": it.get("value", {k: v for k, v in it.items()
                                                       if k not in ("holds", "problems")})})
        self.section("pilots", {"items": rows}, quoted=quoted)

    def dev_reads(self) -> None:
        rows, pres, comp, quoted = [], [], [], {}
        for e in self.m["dev_reads"]:
            r = read_of(e, self.src)
            rd = r["reading"]
            quoted[self.src.tag(r["reading_path"])] = {"gate": rd.get("gate"),
                                                       "verdict": rd.get("verdict")}
            for s in sorted((r.get("spec") or {}).get("seeds") or {}):
                runs = {}
                for k in DEV_KEYS:
                    run, path = spec_file(r, ["seeds", s, k], self.src)
                    if run is None:
                        continue
                    runs[k] = run
                    rs = rows_of(run)
                    self._eval(f"{r['label']} seed {s} {k}", run)
                    rows.append({"read": r["label"], "gate": rd.get("gate"), "seed": int(s),
                                 "input": k, "set": set_label(run), "actor": actor_label(run),
                                 "success": vr.ok_n(rs), "failure_kinds": vr.kinds(rs),
                                 "source": self.src.tag(path)})
                    if k.endswith("v42"):
                        comp.append(self._comparator(r["label"], s, k, run, path))
                if rd.get("gate") == "unload-lock" and "dev" in runs:
                    pres += self._presentations(r["label"], s, runs)
        self.section("dev_reads", {"dev_reads": rows}, quoted=quoted)
        self._v42_rows += comp
        if pres:
            self.section("unload_dev_presentations",
                         {"rows": pres, "counts": self._pres_counts(pres)},
                         ["every successful dev row's presentation (section 4: the chain "
                          "evaluator's first two stages), place v2's unload and the scripted "
                          "unload on the same episodes; a failed unload is not presented"])

    def _comparator(self, label, s, k, run, path) -> dict:
        a = run.get("actor") or {}
        rs = rows_of(run)
        return {"read": label, "seed": int(s), "input": k, "set": set_label(run),
                "success": vr.ok_n(rs), "failure_kinds": vr.kinds(rs),
                "model_sha256": a.get("model_sha256"),
                "vecnormalize_sha256": a.get("vecnormalize_sha256"),
                "v42_clamp": a.get("v42_clamp"), "source": self.src.tag(path)}

    @staticmethod
    def _presentations(label, s, runs) -> list[dict]:
        P, S = rows_of(runs["dev"]), rows_of(runs.get("dev_script") or [])
        by_i = {r["i"]: r for r in S}
        out = []
        for r in P:
            q = by_i.get(r["i"], {})

            def pres(x):
                p = x.get("present")
                return None if not isinstance(p, dict) else (
                    "ok" if p.get("success") else f"failed: {p.get('failure')}")
            out.append({"read": label, "seed": int(s), "i": r["i"], "tester": r.get("tester"),
                        "unload_v2": "ok" if r["success"] else f"failed: {r.get('failure')}",
                        "unload_v2_presentation": pres(r),
                        "script": (None if not q else
                                   "ok" if q["success"] else f"failed: {q.get('failure')}"),
                        "script_presentation": pres(q) if q else None})
        return out

    @staticmethod
    def _pres_counts(rows: list[dict]) -> list[dict]:
        out: dict = {}
        for r in rows:
            k = (r["read"], r["seed"])
            c = out.setdefault(k, {"read": k[0], "seed": k[1], "unload_v2_presented": 0,
                                   "unload_v2_presentation_failed": 0, "script_presented": 0,
                                   "script_presentation_failed": 0})
            for who in ("unload_v2", "script"):
                p = r[f"{who}_presentation"]
                if p is not None:
                    c[f"{who}_presented"] += 1
                    c[f"{who}_presentation_failed"] += p != "ok"
        return list(out.values())

    def replays(self) -> None:
        rows, bands, sources, missing = [], [], [], []
        for f in self.m["replays"]:
            d = self.src.load(f)
            sources.append(self.src.tag(f))
            missing += d.get("missing") or []
            for s, models in (d.get("seeds") or {}).items():
                for m, t in models.items():
                    for who in ("policy", "script"):
                        a = t[who]
                        rows.append({"round": d.get("round"), "seed": int(s), "model": m,
                                     "decides": t.get("decides"), "actor": who,
                                     "success": a["success"],
                                     "reference_success": a["reference_success"],
                                     "lost": a["lost"], "won": a["won"],
                                     "net_loss": a["net_loss"],
                                     "failure_kinds": a["failure_kinds"]})
                        b = a["by_offset_band"]
                        for ax in vr.AXES:
                            for kind in ("abs", "sign"):
                                for band, v in b[ax][kind].items():
                                    bands.append({"round": d.get("round"), "seed": int(s),
                                                  "model": m, "actor": who, "axis": ax,
                                                  "band": ("|offset| " if kind == "abs" else
                                                           "sign ") + band, "ok_n": v})
                    pv = t["policy_vs_script"]
                    rows.append({"round": d.get("round"), "seed": int(s), "model": m,
                                 "decides": t.get("decides"), "actor": "policy vs script",
                                 "only_policy": pv["only_policy"],
                                 "only_script": pv["only_script"],
                                 "mcnemar_p": pv["mcnemar_p"],
                                 "present_failed": t.get("present_failed")})
        notes = ["only C2 decides (v44_gates unload-lock, T1/T2); every model here is reported",
                 "the offset band: v4_2_cell.md section 13.4's |offset| bins on the unload row's "
                 "realized place (v44_report)"]
        if missing:
            notes.append(f"files missing from the replay summaries: {missing}")
        self.section("replays", {"replays": rows, "success_by_offset_band": bands}, notes,
                     sources=sources)

    def chain(self) -> None:
        r = read_of(self.m["chain"], self.src)
        rd = r["reading"]
        rows, mc = [], []
        for s, x in sorted((rd.get("seeds") or {}).items()):
            rows.append({"seed": int(s), "arm": "learned chain", "failures": x["floor"]["failures"],
                         "n": x["floor"]["n"], "failures_by_stage": x["failures_by_stage"]})
            rows.append({"seed": int(s), "arm": "scripted chain",
                         "failures": x["scripted_chain"]["failures"],
                         "failures_by_stage": x["scripted_chain"]["failures_by_stage"]})
            mc.append({"seed": int(s), **x["mcnemar_vs_scripted_reported"]})
            for k in ("chain", "scripted"):
                run, _ = spec_file(r, ["seeds", s, k], self.src)
                if run is not None:
                    self._eval(f"chain seed {s} {k}", run)
        tag = self.src.tag(r["reading_path"])
        self.section("chain", {"failures_by_stage": rows, "mcnemar_reported": mc},
                     ["McNemar on the chain is reported, not deciding (section 5)"],
                     quoted={tag: {"verdict": rd.get("verdict")}})
        self.section("misses_and_ties",
                     {"per_seed": [{"seed": int(s), "chain_reading_says": x.get("verdict")}
                                   for s, x in sorted((rd.get("seeds") or {}).items())]},
                     ["each seed's win / tie / miss is the chain reading's (v44_gates chain), "
                      "quoted"],
                     quoted={tag: {"counts_of_3": rd.get("counts_of_3"),
                                   "headline": rd.get("headline"), "report": rd.get("report")}})

    def baseline(self) -> None:
        r = read_of(self.m["baseline"], self.src)
        rd = r["reading"]
        rows = [{"seed": int(s), "failures": x["failures"], "n": x["n"],
                 "failures_by_stage": x["failures_by_stage"],
                 "paired_time_vs_scripted": x["paired_time_vs_scripted"],
                 **({"paired_time_vs_learned_chain": x["paired_time_vs_learned_chain"]}
                    if "paired_time_vs_learned_chain" in x else {})}
                for s, x in sorted((rd.get("seeds") or {}).items())]
        for s in sorted((r.get("spec") or {}).get("seeds") or {}):
            run, _ = spec_file(r, ["seeds", s, "arm"], self.src)
            if run is not None:
                self._eval(f"baseline seed {s}", run)
        self.section("baseline", {"baseline_arm": rows},
                     ["the locked v4.2 place + the z input-only clamp: reported, no bar, never the "
                      "learned result (section 5)"])

    def reported_probes(self) -> None:
        rows = []
        for f in self.m["reported_probes"]:
            d = self.src.load(f)
            for name, p in (d.get("probes") or {}).items():
                if p is None:
                    continue
                rb = p.get("realized_by_sign") or {}
                rows.append({"round": d.get("round"), "run": d.get("run"), "probe": name,
                             "success": p.get("success"), "failures": p.get("failures"),
                             "by_where": p.get("by_where"),
                             "realized_x_median_mm": (rb.get("x") or {}).get("median_mm"),
                             "realized_z_median_mm": (rb.get("z") or {}).get("median_mm"),
                             "source": self.src.tag(f)})
        self.section("reported_probes", {"probes": rows},
                     ["section 3: reported, not gating; section 8 names the corner and the "
                      "locked place under Zo (the other reported probes are listed beside them)"])

    def oneshots(self) -> None:
        tables: dict = {}
        notes = ["U3: v4.2's 'the nest force's p90' (docs/v4_2_targets.md), the unload rows' "
                 "peak_force; P3: section 3's 'tray-force p90' (evaluate_place_v42.summarize's "
                 "tray_force_n_p50_p90_max); both reported, no bar"]
        quoted = {}
        if self.m.get("place_oneshot"):
            r = read_of(self.m["place_oneshot"], self.src)
            rd = r["reading"]
            quoted[self.src.tag(r["reading_path"])] = {"gate": rd.get("gate"),
                                                       "verdict": rd.get("verdict")}
            tables["PV3"] = [{"seed": int(s), **x["PV3_vs_script_reported"]}
                             for s, x in sorted((rd.get("seeds") or {}).items())]
            p3 = []
            for s in sorted((r.get("spec") or {}).get("seeds") or {}):
                for k in ("final", "final_script", "final_v42", "off", "off_script", "off_v42"):
                    run, path = spec_file(r, ["seeds", s, k], self.src)
                    if run is None:
                        continue
                    self._eval(f"place one-shot seed {s} {k}", run)
                    if k.endswith("v42"):
                        self._v42_rows.append(self._comparator("place one-shot", s, k, run, path))
                    if k.startswith("final"):
                        p3.append({"seed": int(s), "input": k, "actor": actor_label(run),
                                   "tray_force_n_p50_p90_max": (run.get("summary") or {}).get(
                                       "tray_force_n_p50_p90_max")})
            tables["P3"] = p3
        if self.m.get("unload_oneshot"):
            r = read_of(self.m["unload_oneshot"], self.src)
            rd = r["reading"]
            quoted[self.src.tag(r["reading_path"])] = {"gate": rd.get("gate"),
                                                       "verdict": rd.get("verdict")}
            tables["U2"] = [{"seed": int(s), **x["U2_paired_time_reported"]}
                            for s, x in sorted((rd.get("seeds") or {}).items())]
            u3 = []
            for s in sorted((r.get("spec") or {}).get("seeds") or {}):
                pair = {}
                for k in ("final", "final_script"):
                    run, _ = spec_file(r, ["seeds", s, k], self.src)
                    if run is not None:
                        self._eval(f"unload one-shot seed {s} {k}", run)
                        pair[k] = q_p90_max(x.get("peak_force") for x in rows_of(run))
                if pair:
                    pol, scr = pair.get("final"), pair.get("final_script")
                    u3.append({"seed": int(s), "nest_force_p90_n": pol and pol["p90"],
                               "script_nest_force_p90_n": scr and scr["p90"],
                               "lower_than_script_pct": (
                                   round(100 * (1 - pol["p90"] / scr["p90"]), 1)
                                   if pol and scr and scr["p90"] else None)})
            tables["U3"] = u3
        self.section("oneshots", tables or None, notes, quoted=quoted)

    def files_section(self, key: str, fn) -> None:
        files = self.m[key] if isinstance(self.m[key], list) else [self.m[key]]
        rows = []
        for f in files:
            d = self.src.load(f)
            rows += fn(d, self.src.tag(f))
        self.section(key, {key: rows})

    def stretch(self) -> None:
        def one(d, tag):
            self._eval(f"stretch {set_label(d)}", d)
            rs = rows_of(d)
            return [{"set": set_label(d), "actor": actor_label(d), "success": vr.ok_n(rs),
                     "failure_kinds": vr.kinds(rs), "source": tag}]
        self.files_section("stretch", one)

    def tolerance(self) -> None:
        def one(d, tag):
            s = d.get("summary") or {}
            return [{"shift": k, "ok_n": v.get("ok_n"), "by_tester_ok_n": v.get("by_tester_ok_n"),
                     "failures": v.get("failures"), "source": tag}
                    for k, v in (s.get("shifts") or {}).items()]
        self.files_section("tolerance", one)
        self.sections["tolerance"]["notes"] = ["a diagnostic, never gating (section 8); the "
                                               "unshifted presentation beside the shifts"]

    def g_sweep(self) -> None:
        d = self.src.load(self.m["g_sweep"])
        rd = d.get("reading") or {}
        rows = [{k: v for k, v in c.items()} for c in rd.get("sweep") or []]
        tag = self.src.tag(self.m["g_sweep"])
        self.section("g_sweep", {"sweep": rows},
                     ["the sweep, reported whole (section 4 item 1, section 15)"],
                     quoted={tag: {k: rd.get(k) for k in ("verdict", "G_mm", "g_star_mm",
                                                          "close_median_at_g_star_mm")
                                   if k in rd}})

    def capture(self) -> None:
        def one(d, tag):
            eps = d.get("episodes") if isinstance(d.get("episodes"), list) else None
            hs = eps if eps is not None else d.get("handoffs") or []
            c = vr.capture_verdicts(hs, d.get("name") or d.get("what") or "?")
            return [{**c, "source": tag}]
        self.files_section("capture_verdicts", one)

    def pv2(self) -> None:
        def one(d, tag):
            out = []
            for s, parts in (d.get("seeds") or {}).items():
                for p, cell in parts.items():
                    row = {"set": d.get("what"), "seed": int(s), "part": p, "n": cell["n"]}
                    for k in ("off", "off_script", "off_v42"):
                        if k in cell:
                            row[k] = cell[k]["success"]
                            row[f"{k}_failure_kinds"] = cell[k]["failure_kinds"]
                    if "v2_vs_script_same_belief" in cell:
                        row.update(cell["v2_vs_script_same_belief"])
                    out.append({**row, "source": tag})
            return out
        self.files_section("pv2_by_capture", one)
        self.sections["pv2_by_capture"]["notes"] = [
            "PV2's bar is v44_gates place-oneshot's on the whole set; not applied to a part"]

    # derived ------------------------------------------------------------------------------------
    def derived(self) -> None:
        if self._v42_rows:
            self.section("v42_comparator", {"rows": self._v42_rows},
                         ["the locked v4.2 place (configs/cell_locks.yaml), --v42-clamp x; its "
                          "recorded sha256 prefixes beside its rows"])
        else:
            self.section("v42_comparator", None)
        real, tf = [], []
        for label, run in self.evaluations:
            rs = rows_of(run)
            for key, by in realized_keys(rs).items():
                for ax, v in (by or {}).items():
                    real.append({"evaluation": label, "key": key, "axis": ax, **v})
            t = q_p90_max(r.get("time_s") for r in rs)
            f = q_p90_max(r.get("peak_force") for r in rs)
            if t or f:
                tf.append({"evaluation": label, "set": set_label(run), "time_s": t,
                           "force_n": f})
        self.section("realized", {"by_sign": real} if real else None,
                     ["each row's own realized key (place evaluations: realized_mm; replays: "
                      "unload_realized_mm; presented rows: present.realized_mm), by sign as "
                      "v44_gates counts it"])
        self.section("time_force", {"p90_max": tf} if tf else None,
                     ["over every row that carries the value (time_s, peak_force)"])

    def collect(self) -> dict:
        self._v42_rows: list[dict] = []
        unknown = sorted(set(self.m) - set(INPUT_KEYS))
        if unknown:
            self.problems.append(f"manifest keys not in section 8's list: {unknown}")
        for key in ("r1_r2", "pilot2", "no_go_diagnoses", "presentation_finding"):
            self._try(key, lambda key=key: self.refs(key))
        self._try("bias", self.bias)
        self._try("pilots", self.pilots)
        self._try("dev_reads", self.dev_reads)
        if "unload_dev_presentations" not in self.sections:
            self.section("unload_dev_presentations", None)
        self._try("replays", self.replays)
        self._try("chain", self.chain)
        if "misses_and_ties" not in self.sections:
            self.section("misses_and_ties", None)
        self._try("baseline", self.baseline)
        self._try("reported_probes", self.reported_probes)
        if self.m.get("place_oneshot") or self.m.get("unload_oneshot"):
            try:
                self.oneshots()
            except (FileNotFoundError, KeyError, ValueError, TypeError, AttributeError) as e:
                self.problems.append(f"oneshots: {type(e).__name__}: {e}")
                self.section("oneshots", None, [f"not read: {e}"])
        else:
            self.section("oneshots", None)
        self._try("stretch", self.stretch)
        self._try("tolerance", self.tolerance)
        self._try("g_sweep", self.g_sweep)
        self._try("capture_verdicts", self.capture)
        self._try("pv2_by_capture", self.pv2)
        self.derived()
        order = [k for k, _, what in ITEMS if k not in ("place_oneshot", "unload_oneshot")]
        sections = {k: self.sections[k] for k in order if k in self.sections}
        stamps = sorted({v.get("prereg_commit") for v in self.src.seen.values()
                         if v.get("prereg_commit")})
        return {"what": "the v4.4 write-up's tables (section 8; v44_writeup)",
                "rule": RULE, "reported": REPORTED, "verdict": None,
                "note": "no verdict is made here: a gate's verdict appears only quoted from its "
                        "v44_gates reading, with that reading's sha256",
                "prereg_at_head": vg.prereg_stamp(self.root),
                "readings_prereg_commits": stamps,
                **({"warning": "the readings applied different pre-registration commits"}
                   if len(stamps) > 1 else {}),
                "not_provided": [k for k, v in sections.items() if v["status"] != "reported"],
                "problems": self.problems, "sections": sections,
                "sources": dict(sorted(self.src.seen.items()))}


def collect(manifest: dict, base: Path, root: Path = REPO) -> dict:
    return Writeup(manifest, base, root).collect()


# --- markdown -----------------------------------------------------------------------------------
MD_ROWS_MAX = 60


def _cell(v) -> str:
    if isinstance(v, (dict, list)):
        v = json.dumps(v, separators=(", ", ": "))
    return "" if v is None else str(v).replace("|", "\\|").replace("\n", " ")


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "(none)\n"
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows[:MD_ROWS_MAX]:
        out.append("| " + " | ".join(_cell(r.get(c)) for c in cols) + " |")
    if len(rows) > MD_ROWS_MAX:
        out.append(f"\n({len(rows) - MD_ROWS_MAX} more rows in the JSON)")
    return "\n".join(out) + "\n"


def markdown(res: dict) -> str:
    out = [f"# v4.4 write-up tables (section 8): {REPORTED}", "",
           f"*{res['rule']}. No verdict is made here; a gate's verdict appears only quoted "
           f"from its reading. Pre-registration at HEAD: {res['prereg_at_head']}.*", ""]
    if res.get("not_provided"):
        out += [f"**Not provided:** {', '.join(res['not_provided'])}", ""]
    if res.get("problems"):
        out += ["**Problems:**", *[f"- {p}" for p in res["problems"]], ""]
    for key, s in res["sections"].items():
        out += [f"## {s['section8']}", "", f"`{key}`: {s['status']}", ""]
        for n in s.get("notes") or []:
            out.append(f"- {n}")
        if s.get("notes"):
            out.append("")
        for name, rows in s["tables"].items():
            out += [f"### {name}", "", md_table(rows)]
        if s.get("quoted_from_gate_readings"):
            out += ["Quoted from the gate readings:", ""]
            out += [f"- {k}: {_cell(v)}" for k, v in s["quoted_from_gate_readings"].items()]
            out.append("")
    out += ["## Sources", "", md_table([{"path": k, **v} for k, v in res["sources"].items()])]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("template", help="print a manifest with every key")
    c = sub.add_parser("collect")
    c.add_argument("--manifest", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--md", help="also the tables as Markdown")
    a = ap.parse_args(argv)
    if a.cmd == "template":
        print(json.dumps({"_section8": {k: w for k, w, _ in ITEMS}, **TEMPLATE}, indent=1))
        return 0
    outs = [Path(a.out), *([Path(a.md)] if a.md else [])]
    for o in outs:
        if o.exists():
            print(f"REFUSE: {o} exists (written once)")
            return 2
    mp = Path(a.manifest)
    manifest = {k: v for k, v in json.loads(mp.read_text()).items() if not k.startswith("_")}
    res = collect(manifest, mp.parent)
    res["manifest"] = {"path": str(mp), "sha256": sha16(mp)}
    outs[0].parent.mkdir(parents=True, exist_ok=True)
    outs[0].write_text(json.dumps(res, indent=1, default=float))
    if a.md:
        Path(a.md).write_text(markdown(res))
    print(json.dumps({"reported": res["reported"], "verdict": res["verdict"],
                      "not_provided": res["not_provided"], "problems": res["problems"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
