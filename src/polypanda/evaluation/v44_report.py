"""v4.4 reporting (NOT pre-registered; docs/v4_4_preregistration.md section 8 is the rule): the
reported tables that are neither a gate nor a reading, computed from rows other tools wrote. No
physics, no verdict: every output carries `"verdict": None` and "reported, not gating". Nothing
here is recorded in the ledger, and no GO is read or written.

Section 8, "Reported regardless of outcome", names (among others):
- "every replay under C2, Cb, C, E and I with the script's own net loss and success by offset
  band" (`replay_table`, `replay_summary`; the runs: scripts/run_place_v2_replay_models.py);
- "the capture verdict of every rolled-out pool and off-centre hand-off, and PV2 split by it"
  (`capture_verdicts`, `pv2_by_capture`).

**The readings of section 17** (A1-A6: draft, pending approval; nothing in section 17 binds until
the user approves the text whole): A1 the offset band, A2 the net loss, A3 U3 (`u3`), A4 P3
(`p3`), A6 PV2's four parts. Each place in the code they touch cites its item.

**The offset band** (the text names no bands for v4.4). v4.2 pre-registered its replay's
reported bands in `docs/v4_2_cell.md` section 13.4 ("success, policy against script, by |offset|
along the fingers (z) and along the pads (x), in the bins at most 1, 1-2, 2-3, 3-5 and over 5
mm"; probes/place_gap_describe.py's ABS_BINS, `lo <= |u| < hi`); this module takes the same bins.
The offset of a v4.4 replay episode is the place it replays, the unload row's realized place at
the end of its presentation (section 2's realized, `unload_realized_mm`: what place_v2_replay
puts through every model), so that every model's bands hold the same episodes. Section 2's "by
sign" is reported beside them (`< 0`, `0`, `> 0` per axis). An episode whose row's presentation
failed has no realized place: it is counted apart ("presentation failed"), as section 4 (b)
counts it (a failure for both place arms).

**The net loss** (section 8: "the script's own net loss"; v4_2_cell.md section 10.3's "the
script's own net loss", v44_gates.replay_fires' arithmetic): the episodes an actor fails under
the replay but places on `place_dev_v2` as it is (its committed rows), minus the reverse. Place
v2's net loss and the exact McNemar of place v2 against the script under the same offsets are
reported beside it, for every model. T1 and T2 are NOT applied here: only C2 decides, and its
decision is v44_gates `unload-lock`'s (section 4 (b)).

**PV2 split by the capture verdict** (`pv2_by_capture`): each episode of
`place_offcentre_final_v1` falls in one part, by its hand-off: a roll-out whose recorded capture
verdict (section 3 / 6: section 5's scripted presentation of that hand-off, reported, not a
filter) captured, one that did not, a roll-out with no verdict, or the grid quarter (a moved
hand-off: no presentation, no verdict). In each part: each actor's places, failures and failure
kinds, and place v2 against the script told the same belief (discordant pairs, exact McNemar p),
reported. PV2's bar (at most 5 failures, McNemar) is v44_gates `place-oneshot`'s, on the whole
set, and is not applied to a part.

  python -m polypanda.evaluation.v44_report pv2-capture \\
      --set eval_sets/place_offcentre_final_v1.json --spec <the place-oneshot spec.json> \\
      [--reading <its reading.json>] --out <pv2_capture.json>
  python -m polypanda.evaluation.v44_report replays --dir <run_place_v2_replay_models out dir> \\
      --place-reads <place lock reads dir> [--c2-dir <unload lock reads dir>] --out <summary.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from math import inf
from pathlib import Path

import numpy as np

from polypanda.evaluation import v44_gates as vg

PREREG = vg.PREREG
REPORTED = "reported, not gating"
SECTION8 = f"{PREREG} section 8 (reported regardless of outcome)"
# v4_2_cell.md section 13.4's |offset| bins (pre-registered for v4.2's replay), lo <= |u| < hi
ABS_BANDS_MM = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, inf))
AXES = {"x": 0, "z": 2}
OFFSET_KEY = "unload_realized_mm"
PRESENT_FAILED = "presentation failed"
MODELS = ("C2", "E", "I", "C", "Cb")          # section 8's order: C2, Cb, C, E and I (all five)
REPORTED_MODELS = ("E", "I", "C", "Cb")
SEEDS = vg.SEEDS
CAPTURE_PARTS = ("rollout_captured", "rollout_not_captured", "rollout_no_verdict", "grid")


def sha16(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def band_name(lo: float, hi: float) -> str:
    return f">= {lo:g}" if hi == inf else f"{lo:g}-{hi:g}"


def ok_n(rows: list[dict]) -> str:
    return f"{sum(bool(r['success']) for r in rows)}/{len(rows)}"


def kinds(rows: list[dict]) -> dict:
    """Failures by kind (v44_gates' own count)."""
    return vg._kinds(rows)


# --- success by offset band (section 8) ----------------------------------------------------------
def offset_of(row: dict, key: str = OFFSET_KEY):
    v = row.get(key)
    return None if v is None else [float(x) for x in v]


def present_failed(row: dict, key: str = OFFSET_KEY) -> bool:
    """A row whose presentation failed (section 4 (b): `stage` "present"), or one without the
    realized place: it never reached the place, so it has no offset to bin.
    §17 A1 (draft, pending approval): counted apart, never in a band."""
    return row.get("stage") == vg.PRESENT_STAGE or offset_of(row, key) is None


def by_offset_band(rows: list[dict], key: str = OFFSET_KEY) -> dict:
    """Success (ok/n) by |offset| band and by sign, per axis (x along the pads, z along the
    fingers), the offset `row[key]` (mm, [x, y, z]); rows whose presentation failed counted apart.

    §17 A1 (draft, pending approval): the offset is the unload row's realized place at the end of
    its presentation (`unload_realized_mm`, the same under every model); the bands are
    v4_2_cell.md section 13.4's |offset| bins, each holding its lower edge and not its upper
    (`lo <= |offset| < hi`, as probes/place_gap_describe.py's ABS_BINS binned v4.2's tables), along
    x and along z separately; by sign beside them; a failed presentation is counted apart, its
    number stated (`present_failed_n`)."""
    placed = [r for r in rows if not present_failed(r, key)]
    apart = [r for r in rows if present_failed(r, key)]
    out: dict = {"offset": key, "bands_mm": [band_name(*b) for b in ABS_BANDS_MM],
                 "edges": "lo <= |offset| < hi (the lower edge in, the upper out)",
                 PRESENT_FAILED: ok_n(apart), "present_failed_n": len(apart)}
    for ax, k in AXES.items():
        absb, sign = {}, {}
        for lo, hi in ABS_BANDS_MM:
            absb[band_name(lo, hi)] = ok_n([r for r in placed
                                            if lo <= abs(offset_of(r, key)[k]) < hi])
        for name, sel in (("< 0", lambda v: v < 0), ("0", lambda v: v == 0),
                          ("> 0", lambda v: v > 0)):
            sign[name] = ok_n([r for r in placed if sel(offset_of(r, key)[k])])
        out[ax] = {"abs": absb, "sign": sign}
    return out


def realized_by_sign(rows: list[dict], key: str = OFFSET_KEY) -> dict | None:
    """Section 2 / 8's realized offsets, by sign, on both axes (v44_gates' count), of `key`."""
    return vg._realized_by_sign([{"realized_mm": offset_of(r, key)} for r in rows
                                 if offset_of(r, key) is not None])


# --- U3 and P3, reported, no bar (section 8) -----------------------------------------------------
U3_COMPARATOR = ("U1's comparator: the speed-matched ScriptedUnloadPolicy (section 4), the read's "
                 "script rows on the same episodes")
P3_COMPARATORS = ("the script told the same belief", "the v4.2 place's same seed (the lock's)")
TRAY_EXCLUDED = "fail_bin"


def _p90(xs) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), 90))


def _values(rows: list[dict], key: str, what: str) -> list[float]:
    """`key` of every row; a row without it is refused (the measure is over every row)."""
    bad = [r.get("i") for r in rows if not isinstance(r.get(key), (int, float))
           or isinstance(r.get(key), bool)]
    if bad:
        raise ValueError(f"{what}: {len(bad)} row(s) without {key} (e.g. i {bad[:3]}): the "
                         "measure is over every row")
    return [float(r[key]) for r in rows]


def _same_episodes(a: list[dict], b: list[dict], what: str) -> None:
    if [r.get("i") for r in a] != [r.get("i") for r in b] or \
            [r.get("tester") for r in a] != [r.get("tester") for r in b]:
        raise ValueError(f"{what}: not the same episodes (i / tester differ)")


def _below_pct(x: float, ref: float) -> float | None:
    return round(100 * (1 - x / ref), 1) if ref else None


def u3(policy_rows: list[dict], script_rows: list[dict]) -> dict:
    """§17 A3 (draft, pending approval): U3 as v4.2's (docs/v4_2_targets.md section 4.3, as
    scripts/evaluate_unload_policy_dev.py's `compare` computes it): the nest force's p90 (the 2 ms
    watch, the whole unload: the rows' `peak_force`), over every row, of the policy against U1's
    comparator on the same episodes; both p90s and the policy's percentage below the script's.
    v4.2's 20 % is not applied: no bar, no `met`."""
    _same_episodes(policy_rows, script_rows, "U3")
    pf = _p90(_values(policy_rows, "peak_force", "U3 policy"))
    sf = _p90(_values(script_rows, "peak_force", "U3 script"))
    return {"n": len(policy_rows), "nest_force_p90_n": round(pf, 2),
            "script_nest_force_p90_n": round(sf, 2), "below_script_pct": _below_pct(pf, sf),
            "comparator": U3_COMPARATOR, "rows": "every row (successes and failures)",
            "bar": None}


def tray_rows(rows: list[dict], what: str) -> list[dict]:
    """The tray rows of a place evaluation: pass and rework, not the bin
    (scripts/evaluate_place_v42.summarize's `where != "fail_bin"`)."""
    if any("where" not in r for r in rows):
        raise ValueError(f"{what}: rows without `where` (the tray rows cannot be told)")
    return [r for r in rows if r["where"] != TRAY_EXCLUDED]


def p3(place_rows: list[dict], script_rows: list[dict] | None = None,
       v42_rows: list[dict] | None = None) -> dict:
    """§17 A4 (draft, pending approval): P3 as v4.2's (docs/v4_2_targets.md;
    scripts/place_v42_report.py): the tray force's p90 (`peak_force`) over the tray rows (pass and
    rework, not the bin), every tray row, of a place v2 seed against the script's and the v4.2
    place's same seed on the same episodes of `place_final_v2`. v4.2's 20 % is not applied: no
    bar."""
    out: dict = {"rows": "every tray row (pass and rework, not the bin)", "bar": None}
    P = tray_rows(place_rows, "P3 place v2")
    pf = _p90(_values(P, "peak_force", "P3 place v2")) if P else None
    out.update(n_tray=len(P), tray_force_p90_n=None if pf is None else round(pf, 2))
    for name, rows, label in (("script", script_rows, P3_COMPARATORS[0]),
                              ("v42", v42_rows, P3_COMPARATORS[1])):
        if rows is None:
            out[f"{name}_tray_force_p90_n"] = None
            out[f"{name}_comparator"] = f"{label}: NOT PROVIDED"
            continue
        _same_episodes(place_rows, rows, f"P3 against {name}")
        R = tray_rows(rows, f"P3 {name}")
        rf = _p90(_values(R, "peak_force", f"P3 {name}")) if R else None
        out[f"{name}_tray_force_p90_n"] = None if rf is None else round(rf, 2)
        out[f"{name}_comparator"] = label
        out[f"below_{name}_pct"] = (_below_pct(pf, rf) if pf is not None and rf is not None
                                    else None)
    return out


# --- the replays under every model (section 8) ---------------------------------------------------
def _rows(run) -> list[dict]:
    return run["rows"] if isinstance(run, dict) else run


def replay_problems(policy: dict, script: dict, seed: int, model: str) -> list[str]:
    """Why a policy/script replay pair is not seed `seed`'s replay under `model` on the same
    offsets (empty: it is)."""
    out = []
    for who, run in (("policy", policy), ("script", script)):
        if run.get("model") != model:
            out.append(f"seed {seed} {model}: the {who}'s replay is under {run.get('model')!r}")
        if run.get("seed") is not None and int(run["seed"]) != int(seed):
            out.append(f"seed {seed} {model}: the {who}'s replay is seed {run.get('seed')}'s")
        if run.get("actor_kind") not in (None, who):
            out.append(f"seed {seed} {model}: the {who} file is the {run.get('actor_kind')}'s")
    if policy.get("unload_digest") != script.get("unload_digest"):
        out.append(f"seed {seed} {model}: the policy's and the script's replays ran other "
                   "unload rows")
    return out


def replay_table(policy: dict, script: dict, ref_policy: dict, ref_script: dict) -> dict:
    """One seed and model: each actor's places, its net loss against its own committed rows on
    `place_dev_v2` as it is (lost, won, net), its failure kinds and its success by offset band;
    place v2 against the script under the same offsets (discordant pairs, exact McNemar p).
    Reported: no T1, no T2 (only C2 decides, in v44_gates `unload-lock`).

    §17 A2 (draft, pending approval): the script's own net loss is v4_2_cell.md sections 10.3 and
    12.3's: its failures in the replay on episodes its committed `place_dev_v2` rows placed, minus
    the reverse (same episodes, same noise seeds), of the set's n; reported for every model beside
    place v2's own net loss and its McNemar against the script."""
    P, S = vg.rows_of(policy, vg.PLACE_DEV), vg.rows_of(script, vg.PLACE_DEV)
    RP, RS = vg.rows_of(ref_policy, vg.PLACE_DEV), vg.rows_of(ref_script, vg.PLACE_DEV)
    vg.same_set(policy, script, ref_policy, ref_script)
    out = {}
    for who, rows, ref in (("policy", P, RP), ("script", S, RS)):
        lost, won = vg.discordant(rows, ref)
        out[who] = {"success": ok_n(rows), "reference_success": ok_n(ref),
                    "lost": lost, "won": won, "net_loss": lost - won, "of": len(rows),
                    "failure_kinds": kinds(rows), "by_offset_band": by_offset_band(rows)}
    b, c = vg.discordant(P, S)
    out["policy_vs_script"] = {"only_policy": b, "only_script": c,
                               "mcnemar_p": round(vg.mcnemar_exact(b, c), 4)}
    out["present_failed"] = sum(present_failed(r) for r in P)     # §17 A1: stated per seed, model
    out["realized_by_sign"] = realized_by_sign(P)
    return out


def replay_files(dir_: Path, seed: int, model: str, c2_dir: Path | None = None
                 ) -> tuple[Path, Path]:
    """Where seed s's replays under `model` are: the reported models in
    scripts/run_place_v2_replay_models.py's out dir (replay_<actor>_seed<s>_<M>.json), C2 in the
    unload lock reads' dir (scripts/v44_lock_reads.py's replay_<actor>_seed<s>.json)."""
    if model == "C2":
        if c2_dir is None:
            raise ValueError("C2's replays are the unload lock reads' (--c2-dir)")
        d = Path(c2_dir)
        return d / f"replay_policy_seed{seed}.json", d / f"replay_script_seed{seed}.json"
    return (Path(dir_) / f"replay_policy_seed{seed}_{model}.json",
            Path(dir_) / f"replay_script_seed{seed}_{model}.json")


def replay_summary(dir_: Path, place_reads: Path, c2_dir: Path | None = None,
                   seeds=SEEDS, models=MODELS) -> dict:
    """Section 8's replays table, every seed and model found: `replay_table` per (seed, model),
    each file's sha256 recorded; a missing file is listed (`missing`), never invented."""
    sources: dict = {}
    missing: list[str] = []
    problems: list[str] = []

    def load(p: Path):
        if not p.is_file():
            missing.append(str(p))
            return None
        sources[str(p)] = sha16(p)
        return json.loads(p.read_text())

    refs = {"script": load(Path(place_reads) / "dev_script.json")}
    table: dict = {}
    for s in seeds:
        refs[s] = load(Path(place_reads) / f"dev_seed{s}.json")
        for m in models:
            if m == "C2" and c2_dir is None:
                continue
            fp, fs = replay_files(dir_, s, m, c2_dir)
            pol, scr = load(fp), load(fs)
            if pol is None or scr is None or refs[s] is None or refs["script"] is None:
                continue
            bad = replay_problems(pol, scr, s, m)
            if bad:
                problems += bad
                continue
            try:
                table.setdefault(str(s), {})[m] = {
                    "decides": m == "C2",
                    **({"decided_by": "v44_gates unload-lock (T1, T2): not applied here"}
                       if m == "C2" else {}),
                    **replay_table(pol, scr, refs[s], refs["script"])}
            except ValueError as e:
                problems.append(f"seed {s} {m}: {e}")
    return {"what": "v4.4: every replay under C2, Cb, C, E and I with the script's own net loss "
                    "and success by offset band (section 8)",
            "rule": SECTION8, "reported": REPORTED, "verdict": None,
            "bands": {"abs_mm": [band_name(*b) for b in ABS_BANDS_MM],
                      "source": "docs/v4_2_cell.md section 13.4's |offset| bins (v4.2's replay)",
                      "offset": f"`{OFFSET_KEY}`: the unload row's realized place at the end of "
                                "its presentation (section 2), the same episodes in every model"},
            "net_loss": "the actor's failures under the replay where it placed on place_dev_v2 "
                        "as it is (its committed rows), minus the reverse",
            "seeds": table, "sources_sha256": sources, "missing": missing, "problems": problems}


# --- the capture verdicts and PV2 split by them (section 8) --------------------------------------
def capture_part(ep: dict) -> str:
    """The part of an off-centre episode by its hand-off's capture verdict (CAPTURE_PARTS)."""
    oc = ep.get("offcentre") or {}
    if oc.get("part") == "grid":
        return "grid"
    cap = oc.get("capture")
    if not isinstance(cap, dict) or not isinstance(cap.get("success"), bool):
        return "rollout_no_verdict"
    return "rollout_captured" if cap["success"] else "rollout_not_captured"


def capture_verdicts(handoffs: list[dict], where: str) -> dict:
    """The capture verdicts of rolled-out hand-offs (a pool's `handoffs` with their `capture`, or
    an off-centre set's episodes' `offcentre.capture`): captured, not, none; the failures by kind;
    by tester."""
    caps = []
    for h in handoffs:
        oc = h.get("offcentre")
        if oc is not None:
            if oc.get("part") != "rollout":
                continue
            caps.append((h.get("handoff", {}).get("tester"), oc.get("capture")))
        elif "capture" in h or h.get("pool_part") in ("rollout", "set_rollout"):
            caps.append((h.get("tester"), h.get("capture")))
    fails: dict = {}
    by_t: dict = {}
    for t, c in caps:
        got = c.get("success") if isinstance(c, dict) else None
        k = by_t.setdefault(str(t), [0, 0])
        k[1] += 1
        k[0] += got is True
        if got is False:
            fails[str(c.get("failure"))] = fails.get(str(c.get("failure")), 0) + 1
    return {"where": where, "rolled_out": len(caps),
            "captured": sum(isinstance(c, dict) and c.get("success") is True for _, c in caps),
            "not_captured": sum(isinstance(c, dict) and c.get("success") is False
                                for _, c in caps),
            "no_verdict": sum(not (isinstance(c, dict) and isinstance(c.get("success"), bool))
                              for _, c in caps),
            "not_captured_by_kind": dict(sorted(fails.items())),
            "captured_by_tester": {t: f"{a}/{n}" for t, (a, n) in sorted(by_t.items())}}


def _set_rows(run: dict, data: dict, what: str) -> list[dict]:
    s = run.get("summary") or {}
    if (s.get("set"), s.get("set_digest")) != (data["name"], data["digest"]):
        raise ValueError(f"{what}: rows of {s.get('set')} ({s.get('set_digest')}), not "
                         f"{data['name']} ({data['digest']})")
    rows = run["rows"]
    if [r["i"] for r in rows] != list(range(len(data["episodes"]))):
        raise ValueError(f"{what}: {len(rows)} rows, not the set's episodes in order")
    return rows


def pv2_by_capture(data: dict, per_seed: dict) -> dict:
    """PV2 split by the capture verdict (module docstring). `data`: the off-centre set (its
    episodes' `offcentre`); `per_seed[s]`: {"off", "off_script"[, "off_v42"]}, evaluations of
    that set (scripts/evaluate_place_v44.py's), paired on the set's name and digest.

    §17 A6 (draft, pending approval): four parts, every one always listed (an empty part with
    n 0): the roll-outs captured, not captured, with no recorded verdict (none expected, sections
    3 and 6; their number stated), and the grid (moved hand-offs, never presented: no verdict).
    Per part and actor (place v2's seed, the script told the same belief, the v4.2 place): places,
    failures and their kinds, and McNemar of place v2 against the script, reported. PV2's bar
    applies to the whole set only, never to a part."""
    if not str(data.get("set", "")).startswith("place_offcentre"):
        raise ValueError(f"set {data.get('set')!r}: not an off-centre place set")
    part = [capture_part(ep) for ep in data["episodes"]]
    seeds = {}
    for s, r in sorted(per_seed.items()):
        rows = {k: _set_rows(r[k], data, f"seed {s} {k}") for k in ("off", "off_script", "off_v42")
                if r.get(k) is not None}
        res = {}
        for p in CAPTURE_PARTS:
            idx = [i for i, x in enumerate(part) if x == p]
            sub = {k: [v[i] for i in idx] for k, v in rows.items()}
            cell: dict = {"n": len(idx)}
            for k, v in sub.items():
                cell[k] = {"success": ok_n(v), "failures": vg.failures(v),
                           "failure_kinds": kinds(v)}
            if idx and "off" in sub and "off_script" in sub:
                b, c = vg.discordant(sub["off"], sub["off_script"])
                cell["v2_vs_script_same_belief"] = {"only_v2": b, "only_script": c,
                                                    "mcnemar_p": round(vg.mcnemar_exact(b, c), 4)}
            res[p] = cell
        seeds[str(s)] = res
    return {"what": f"PV2 split by the capture verdict, on {data['name']} ({data['digest']})",
            "rule": SECTION8, "reported": REPORTED, "verdict": None,
            "parts": {p: sum(x == p for x in part) for p in CAPTURE_PARTS},
            "parts_rule": "§17 A6 (draft, pending approval): roll-outs captured / not captured / "
                          "with no recorded verdict (none expected; the number stated: "
                          f"{sum(x == 'rollout_no_verdict' for x in part)}), and the grid "
                          "(moved, never presented: no verdict) as its own part",
            "capture_verdicts": capture_verdicts(data["episodes"], data["name"]),
            "note": "PV2's bar (at most 5 failures, McNemar) is v44_gates place-oneshot's, on the "
                    "whole set; it is not applied to a part",
            "seeds": seeds}


# --- the CLI -------------------------------------------------------------------------------------
def _resolve(p: str, root: Path) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else root / q


def pv2_cli(a) -> dict:
    spec_path = Path(a.spec)
    spec = json.loads(spec_path.read_text())
    data = json.loads(Path(a.set).read_text())
    sources = {str(Path(a.set)): sha16(a.set), str(spec_path): sha16(spec_path)}
    per_seed = {}
    for s, r in (spec.get("seeds") or {}).items():
        per_seed[s] = {}
        for k in ("off", "off_script", "off_v42"):
            if r.get(k):
                p = _resolve(r[k], spec_path.parent)
                sources[str(p)] = sha16(p)
                per_seed[s][k] = json.loads(p.read_text())
    problems = []
    if a.reading:
        rd = json.loads(Path(a.reading).read_text())
        sources[str(Path(a.reading))] = sha16(a.reading)
        if rd.get("gate") != "place-oneshot":
            problems.append(f"{a.reading}: gate {rd.get('gate')!r}, not place-oneshot")
        read_in = rd.get("inputs_sha256") or {}
        for p, h in sources.items():
            if p in read_in and read_in[p] != h:
                problems.append(f"{p}: sha256 {h}, not the place-oneshot reading's {read_in[p]}")
        for s, r in per_seed.items():
            for k in r:
                p = str(_resolve(spec["seeds"][s][k], spec_path.parent))
                if p not in read_in:
                    problems.append(f"{p}: not among the place-oneshot reading's inputs")
    res = pv2_by_capture(data, per_seed)
    return {**res, "sources_sha256": sources, "problems": problems,
            "prereg_at_head": vg.prereg_stamp()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pv2-capture", help="PV2 split by the capture verdict")
    p.add_argument("--set", required=True, help="the off-centre set's file")
    p.add_argument("--spec", required=True, help="the place-oneshot spec (seeds -> off, "
                                                 "off_script[, off_v42])")
    p.add_argument("--reading", help="the place-oneshot reading: its inputs' sha256 checked")
    p.add_argument("--out", required=True)
    r = sub.add_parser("replays", help="every replay's table (section 8)")
    r.add_argument("--dir", required=True, help="scripts/run_place_v2_replay_models.py's out dir")
    r.add_argument("--place-reads", required=True, help="the place lock reads' dir (place v2's "
                                                        "and the script's place_dev_v2 rows)")
    r.add_argument("--c2-dir", help="the unload lock reads' dir (the C2 replays)")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"REFUSE: {out} exists (written once)")
        return 2
    try:
        if a.cmd == "pv2-capture":
            res = pv2_cli(a)
        else:
            res = replay_summary(Path(a.dir), Path(a.place_reads),
                                 Path(a.c2_dir) if a.c2_dir else None)
            res["prereg_at_head"] = vg.prereg_stamp()
    except (ValueError, KeyError) as e:
        print(f"REFUSE: {e}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res.get(k) for k in ("what", "reported", "verdict", "problems",
                                              "missing") if k in res}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
