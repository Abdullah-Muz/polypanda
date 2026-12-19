"""v4.4 reporting (NOT pre-registered; docs/v4_4_preregistration.md section 8 is the rule): the
reported tables that are neither a gate nor a reading, computed from rows other tools wrote. No
physics, no verdict: every output carries `"verdict": None` and "reported, not gating". Nothing
here is recorded in the ledger, and no GO is read or written.

Section 8, "Reported regardless of outcome", names (among others):
- "every replay under C2, Cb, C, E and I with the script's own net loss and success by offset
  band" (`replay_table`, `replay_summary`; the runs: scripts/run_place_v2_replay_models.py);
- "the capture verdict of every rolled-out pool and off-centre hand-off, and PV2 split by it"
  (`capture_verdicts`, `pv2_by_capture`).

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


def by_offset_band(rows: list[dict], key: str = OFFSET_KEY) -> dict:
    """Success (ok/n) by |offset| band and by sign, per axis (x along the pads, z along the
    fingers), the offset `row[key]` (mm, [x, y, z]); rows without one counted apart."""
    placed = [r for r in rows if offset_of(r, key) is not None]
    out: dict = {"offset": key, "bands_mm": [band_name(*b) for b in ABS_BANDS_MM],
                 PRESENT_FAILED: ok_n([r for r in rows if offset_of(r, key) is None])}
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
    Reported: no T1, no T2 (only C2 decides, in v44_gates `unload-lock`)."""
    P, S = vg.rows_of(policy, vg.PLACE_DEV), vg.rows_of(script, vg.PLACE_DEV)
    RP, RS = vg.rows_of(ref_policy, vg.PLACE_DEV), vg.rows_of(ref_script, vg.PLACE_DEV)
    vg.same_set(policy, script, ref_policy, ref_script)
    out = {}
    for who, rows, ref in (("policy", P, RP), ("script", S, RS)):
        lost, won = vg.discordant(rows, ref)
        out[who] = {"success": ok_n(rows), "reference_success": ok_n(ref),
                    "lost": lost, "won": won, "net_loss": lost - won,
                    "failure_kinds": kinds(rows), "by_offset_band": by_offset_band(rows)}
    b, c = vg.discordant(P, S)
    out["policy_vs_script"] = {"only_policy": b, "only_script": c,
                               "mcnemar_p": round(vg.mcnemar_exact(b, c), 4)}
    out["present_failed"] = sum(r.get("stage") == vg.PRESENT_STAGE for r in P)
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
    that set (scripts/evaluate_place_v44.py's), paired on the set's name and digest."""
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
            if idx:
                b, c = vg.discordant(sub["off"], sub["off_script"])
                cell["v2_vs_script_same_belief"] = {"only_v2": b, "only_script": c,
                                                    "mcnemar_p": round(vg.mcnemar_exact(b, c), 4)}
            res[p] = cell
        seeds[str(s)] = res
    return {"what": f"PV2 split by the capture verdict, on {data['name']} ({data['digest']})",
            "rule": SECTION8, "reported": REPORTED, "verdict": None,
            "parts": {p: sum(x == p for x in part) for p in CAPTURE_PARTS},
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
