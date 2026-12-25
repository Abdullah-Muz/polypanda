"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 2, 3 and 6 are the
rules): the place on the v4.4 place sets, and the C2 replay of an unload's hand-offs through
place v2. The physics is v4.2's (scripts/evaluate_place_v42.py's episode loop and rows,
probes/place_gap_replay.py's moved hand-off); this module holds the parts with no simulation
(tests/test_v44_place.py) and the env/actor builder both tools share, so that a replay's `check`
runs the place exactly as the set evaluator ran it.

**The sets** (section 6; drawn by scripts/draw_v44_sets.py, `v44_sets`): `place_dev_v2`,
`place_final_v2`, `place_stretch_v2` (scripted hand-offs), `place_offcentre_dev_v1`,
`place_offcentre_final_v1`. The one-shot sets (final, stretch, off-centre final) run whole and
once, after both locks (section 5's order; the GO line "oneshots <commit>", runbook G8). A
rehearsal set (name REHEARSAL_<set>, "rehearsal": true) runs at any banner; its rows carry its
own name, so v44_gates refuses them.

**The actors** (`actor_kind`, v44_chain.place_kind's names):
- "script": the FAIR scripted place, fast_scripts, in the set's own env (the training
  distribution, or the stretch's changes), told the hand-off's belief UNCLIPPED (section 2: "the
  script gets the same belief unclipped");
- "run:<path>[@final]" not a locked v4.2 place: **place v2 under C2** (section 2): its run's env
  for evaluation (env_config.yaml: the trained-in Zo, `obs_z_clamp_pool`), the handed belief's x
  clipped to its own training pool's range (cell_actors.PolicyPlace, PlaceClamp "x+zo"), z
  clipped in its observation only, the release interlock reading the unclipped z;
- "run:runs/cell_place_r2_seed{s}@final" (a locked v4.2 place): **the comparator**, fixed at
  `v42_clamp` "x" (section 3, revision 2: "told the belief as the v4.2 cell hands it over since
  v4_2_cell.md section 14, x clipped to its own pool's range (-0.1142 to +0.1350 mm) and z
  unclipped (as v44_chain runs it)"; "none", evaluate_place_v42.py's unclipped way, is refused).
  The number of a set's beliefs outside that range is counted when the set is drawn
  (v44_sets.comparator_outside). It is refused on `place_offcentre_dev_v1` (section 3: "It is
  not run on place_offcentre_dev_v1");
- "baseline-zo:run:runs/cell_place_r2_seed{s}@final": the (iii) baseline arm (ZoBaselinePlace:
  x as v4.2, z in the input only on the v4.2 pool's range), reported only, never learned.

**The off-centre sets' episodes** (the contract this evaluator reads; drawn by
v44_sets.draw_offcentre_set): a place episode (target, tray, neighbours, noise seed) whose
`handoff` is the hand-off as the cell hands it, ready to reset, with `offcentre` =
{"part": "rollout" | "grid", ...}:
- a rolled-out quarter's hand-off (scripts/make_place_v2_offcentre.py's roll-out format) carries
  the cell's recorded grip belief as its `belief_offset`, and `grip_belief_mm` (the same, mm);
- a grid quarter's hand-off is moved (moved_handoff, model I, the pad correction "weld": each
  hand-off's own, section 2's -0.8 mm as fixed after bias check 0) so its intended place is its
  cell, `offcentre.cell_mm` = [z, x] mm (`grid_cells`' order), its belief model I's
  (`belief_model` "I", `pad_correction_mm` "weld"): `grid_handoff`, the cell in the TCP
  frame (section 6, revision 2).
C2 is then the same for every episode and every set: the policy is handed `clamp_belief` of the
hand-off's belief; the script the belief as it is.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[3]
PLACE_SETS = ("place_dev_v2", "place_final_v2", "place_stretch_v2", "place_offcentre_dev_v1",
              "place_offcentre_final_v1")
ONE_SHOT = ("place_final_v2", "place_stretch_v2", "place_offcentre_final_v1")
OFFCENTRE_PARTS = {"place_offcentre_dev_v1": {"rollout": 234, "grid": 78},
                   "place_offcentre_final_v1": {"rollout": 468, "grid": 156}}
PAD_CORRECTION_MM = "weld"               # section 2's, fixed after bias check 0 (v44_gates')
C2 ="x+zo"                              # section 2: x clipped as v4.2 (its pool), z input only
V42_CLAMP = "x"                          # section 3: the comparator's belief, x as v4.2's cell
V42_CLAMPS = (V42_CLAMP,)
GO_FILE = Path("~/scratch/logs/v44/GO_V44").expanduser()
GO_KEY = "oneshots"                      # runbook G8
# as scripts/evaluate_place_v42.py (its POLICY_KEYS) and probes/place_gap_replay.py (its SAME)
KEEP = ("success", "failure", "seated", "camera", "released", "hand_up", "time_s", "steps",
        "peak_force", "knocked")
SAME = ("success", "failure", "time_s", "steps", "peak_force")


# --- the set -------------------------------------------------------------------------------------
def set_problems(data: dict) -> list[str]:
    """Why `data` is not a v4.4 place set as drawn (empty: it is): its kind, its name (the set's,
    or a rehearsal's REHEARSAL_<set>), its digest, its size (the real set whole), and for an
    off-centre set its episodes' `offcentre` parts (`offcentre_problems`)."""
    out = []
    s = data.get("set")
    if s not in PLACE_SETS:
        return [f"set {s!r}: not one of {PLACE_SETS}"]
    reh = bool(data.get("rehearsal"))
    if reh and data.get("name") != vs.REHEARSAL + s:
        out.append(f"a rehearsal named {data.get('name')!r}, not {vs.REHEARSAL + s}")
    if not reh and data.get("name") != s:
        out.append(f"named {data.get('name')!r}, neither {s} nor a rehearsal")
    if vs.digest_of(data.get("episodes") or []) != data.get("digest"):
        out.append("the digest does not match its episodes")
    n = len(data.get("episodes") or [])
    if not reh and n != vs.SETS[s].n:
        out.append(f"{n} episodes, not section 6's {vs.SETS[s].n}")
    if s.startswith("place_offcentre"):
        out += offcentre_problems(data["episodes"], None if reh else OFFCENTRE_PARTS[s])
    elif any("offcentre" in ep for ep in data.get("episodes") or []):
        out.append("a scripted-hand-off set with off-centre episodes")
    return out


def offcentre_problems(eps: list[dict], counts: dict | None) -> list[str]:
    """An off-centre set's episodes against the contract (module docstring) and, for the real
    set, section 6's quarters (`counts`) and the grid's cells in order (`grid_cells`)."""
    out, grid = [], []
    for k, ep in enumerate(eps):
        oc = ep.get("offcentre") or {}
        h = ep.get("handoff") or {}
        part = oc.get("part")
        if part == "rollout":
            g = h.get("grip_belief_mm")
            b = 1000.0 * np.asarray(h.get("belief_offset", [np.nan] * 3), dtype=float)
            if g is None or not np.allclose(np.asarray(g, float), b, atol=1e-3):
                out.append(f"episode {k}: a roll-out whose belief is not its grip_belief_mm")
        elif part == "grid":
            if h.get("belief_model") != "I" or h.get("pad_correction_mm") != PAD_CORRECTION_MM:
                out.append(f"episode {k}: a grid hand-off not model I with the pad correction "
                           f"{PAD_CORRECTION_MM} mm")
            grid.append((k, oc.get("cell_mm")))
        else:
            out.append(f"episode {k}: offcentre part {part!r}, not rollout or grid")
    if counts is not None:
        got = {p: sum((ep.get("offcentre") or {}).get("part") == p for ep in eps)
               for p in ("rollout", "grid")}
        if got != counts:
            out.append(f"quarters {got}, not section 6's {counts}")
        want = vs.grid_cells(len(grid))
        for j, ((k, cell), (z, x)) in enumerate(zip(grid, want, strict=True)):
            if cell is None or [float(c) for c in cell] != [z, x]:
                out.append(f"episode {k} (grid {j}): cell {cell}, not section 6's [z {z}, x {x}]")
                break
    return out


def load_set(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    bad = set_problems(data)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return data


def grid_handoff(base: dict, cell_mm, pad_correction_mm: float | str = PAD_CORRECTION_MM) -> dict:
    """A grid quarter's hand-off (section 6; the contract above): `base` moved so that the
    module's intended place is the cell (`cell_mm` = [z, x] mm, realized, the TCP frame; y as the
    base has it), the module put at x less the pad correction, the belief model I's (the cell,
    y 0): make_place_v2_offcentre.topup_handoff's construction. The frame is the TCP frame, as
    section 6 (revision 2) decides it (the user, 2026-12-18): "a grid of module places in the TCP
    frame (realized, section 2: the module's centre at the cell, not the base's belief plus the
    cell)", u = the cell minus the base's belief, as the top-ups."""
    import sys
    sys.path.insert(0, str(ROOT / "probes"))
    import place_gap_replay as pgr
    z, x = (float(c) for c in cell_mm)
    b = 1000.0 * np.asarray(base["belief_offset"], dtype=float)
    u = [x - float(b[0]), 0.0, z - float(b[2])]
    h = pgr.moved_handoff(base, u, "I", pad_correction_mm)
    return {**h, "u_mm": [round(v, 4) for v in u], "belief_model": "I",
            "pad_correction_mm": pgr.parse_pad_correction(pad_correction_mm)}


# --- the actors --------------------------------------------------------------------------------
def actor_kind(spec: str) -> str:
    """"script", "v2" (place v2), "v42" (a locked v4.2 place) or "baseline" (v44_chain's)."""
    from polypanda.evaluation.v44_chain import place_kind
    return place_kind(spec)


def actor_problems(kind: str, set_name: str, v42_clamp: str | None) -> list[str]:
    out = []
    if kind == "v42":
        if v42_clamp not in (None, *V42_CLAMPS):
            out.append(f"the locked v4.2 place is told the belief x-clipped (--v42-clamp "
                       f"{V42_CLAMP}, section 3), not {v42_clamp!r}")
        if set_name == "place_offcentre_dev_v1":
            out.append("section 3: the v4.2 place is not run on place_offcentre_dev_v1")
    elif v42_clamp is not None:
        out.append("--v42-clamp is the locked v4.2 place's only")
    return out


def place_actor(spec: str, v42_clamp: str | None = None):
    """The cell_actors place actor for `spec` (None for the script), with its clamp."""
    from polypanda.control.cell_actors import PlaceClamp, PolicyPlace, ZoBaselinePlace
    kind = actor_kind(spec)
    if kind == "script":
        return None
    if kind == "baseline":
        return ZoBaselinePlace(spec)
    if kind == "v42":
        if v42_clamp not in (None, *V42_CLAMPS):
            raise ValueError(f"the comparator's clamp is {V42_CLAMP!r} (section 3)")
        return PolicyPlace(spec, clamp=PlaceClamp.parse(V42_CLAMP))
    return PolicyPlace(spec, clamp=PlaceClamp.parse(C2))


def make_env(spec: str, stretch: bool, v42_clamp: str | None = None, rehearsal: bool = False):
    """(env, act, actor, record) for the place `spec` on a set (stretch: the stretch's changes).
    The script: the set's own env (v44_sets.place_config, for evaluation, fast_scripts; act None).
    A policy: its run's env for evaluation, the stretch's changes on a stretch set (as
    scripts/evaluate_place_v42.py), its input clamp installed (`input_clamp`: Zo for place v2 and
    the baseline arm). Place v2 (not a rehearsal) must have been trained with the Zo input clamp."""
    from polypanda.environments.cell_place import CellPlaceEnv
    a = place_actor(spec, v42_clamp)
    if a is None:
        from polypanda.evaluation.cell_place import FAIR
        cfg = replace(vs.place_config(stretch).for_evaluation(), fast_scripts=True)
        rec = {"script": "FAIR", "place": dict(FAIR.__dict__), "fast_scripts": True,
               "belief": "unclipped (section 2)", "stretch_applied": bool(stretch)}
        return CellPlaceEnv(cfg), None, None, rec
    kind = actor_kind(spec)
    cfg = a.env_config()
    trained_zo = getattr(cfg, "obs_z_clamp_pool", None)
    if kind == "v2" and not rehearsal and trained_zo is None:
        raise ValueError(f"{a.run_dir}: not trained with the Zo input clamp (obs_z_clamp_pool): "
                         "not place v2")
    if stretch:
        cfg = replace(cfg, variation=replace(cfg.variation, **vs.PLACE_STRETCH))
    env = CellPlaceEnv(cfg)
    a.input_clamp(env)
    from polypanda.control.cell_actors import place_clamp_range
    run = Path(a.run_dir)
    which = a.spec.partition("@")[2]
    pool = a.clamp.pool or a.training_pool()
    rec = {"policy": str(run), "which": which, "deterministic": True, "kind": kind,
           "learned": kind == "v2", "clamp": a.clamp.axes, "clamp_pool": pool,
           "clamp_x_m": list(place_clamp_range(pool, 0)) if a.clamp.x else None,
           "obs_z_range_m": None if env.obs_z_range is None else list(env.obs_z_range),
           "obs_z_clamp_pool": trained_zo, "stretch_applied": bool(stretch),
           "model_sha256": sha16(run / f"{which}_model.zip"),
           "vecnormalize_sha256": sha16(run / f"{which}_vecnormalize.pkl"),
           "env_config_sha256": sha16(run / "env_config.yaml"),
           **({"v42_clamp": V42_CLAMP} if kind == "v42" else {}),
           **({"label": a.label} if kind == "baseline" else {})}
    return env, a.load_policy(), a, rec


def handed(handoff: dict, actor) -> dict:
    """The hand-off as the place is told it: the script (actor None), the belief as it is; a
    policy, its actor's clamp of the belief (C2 for place v2: x to its pool's range; z left to the
    observation's clamp)."""
    if actor is None:
        return handoff
    from polypanda.control.sensing import InHand
    b = actor.clamp_belief(InHand(np.asarray(handoff["belief_offset"], float),
                                  float(handoff["belief_rib"])))
    return {**handoff, "belief_offset": [float(x) for x in b.offset]}


def mm(v) -> list[float]:
    return [round(1000.0 * float(x), 3) for x in v]


def run_episode(env, act, actor, ep: dict) -> dict:
    """One episode: the hand-off as the actor is told it, the env reset on the episode's own
    noise seed, the policy (or the FAIR script) to the end; the outcome's KEEP, the seat, the
    belief (unclipped), the handed belief and the module's true place in the TCP frame."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from evaluate_place_v42 import seat_row

    from polypanda.control.sensing import in_hand_truth
    from polypanda.evaluation.cell_place import FAIR, run_policy, run_script
    h = handed(ep["handoff"], actor)
    env.reset(seed=ep["noise_seed"], options={"episode": {**ep, "handoff": h}})
    truth = in_hand_truth(env.ctl, env.part).offset
    if act is None:
        out = run_script(env, FAIR)
        s = out.pop("script")
        extra = {"retries": s.get("retries"), "stops": s.get("stops"),
                 "released_by_slot": s.get("released_by_slot")}
    else:
        out = run_policy(env, act)
        extra = {}
    return {**{k: out.get(k) for k in KEEP}, "seat": seat_row(env.seat()),
            "belief_mm": mm(ep["handoff"]["belief_offset"]), "handed_mm": mm(h["belief_offset"]),
            "realized_mm": mm(truth), **extra}


def row_head(i: int, ep: dict) -> dict:
    oc = ep.get("offcentre")
    return {"i": i, "where": ep["target"]["where"], "pocket": ep["target"]["pocket"],
            "handoff": ep["handoff"].get("i"), "tester": ep["handoff"].get("tester"),
            "neighbours": len(ep["neighbours"]),
            **({"part": oc.get("part"), "cell_mm": oc.get("cell_mm")} if oc else {})}


# --- the output --------------------------------------------------------------------------------
def by_part(rows: list[dict]) -> dict | None:
    """An off-centre set's success by quarter, and the grid's by cell (section 8: success by
    offset band)."""
    if not any("part" in r for r in rows):
        return None
    out: dict = {}
    for r in rows:
        k = r["part"] if r["part"] != "grid" else f"grid z{r['cell_mm'][0]:g} x{r['cell_mm'][1]:g}"
        ok, n = out.get(k, (0, 0))
        out[k] = (ok + bool(r["success"]), n + 1)
    return {k: f"{ok}/{n}" for k, (ok, n) in sorted(out.items())}


def output(rows: list[dict], data: dict, actor: dict, extra: dict | None = None) -> dict:
    """The JSON v44_gates' place-lock and place-oneshot readers read: `rows` (`i`, `success`,
    `time_s`, `failure`), `summary.set` (the set's own name: a rehearsal's is REHEARSAL_..., which
    the readers refuse) and `summary.set_digest` (paired runs must share it); the summary is
    scripts/evaluate_place_v42.summarize's, plus the off-centre quarters."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from evaluate_place_v42 import summarize

    from polypanda.evaluation.cell_pick import rate
    placed = [r for r in rows if r.get("stage") != PRESENT_STAGE]
    summary = summarize(placed, data)
    if len(placed) != len(rows):        # (the replay: rows whose presentation failed, section 4)
        fails: dict = {}
        for r in rows:
            if r["failure"]:
                fails[r["failure"]] = fails.get(r["failure"], 0) + 1
        summary.update(
            n=len(rows), success=rate(sum(bool(r["success"]) for r in rows), len(rows)),
            failures=fails, placed=len(placed),
            present_failed=len(rows) - len(placed),
            present_failed_episodes=[r["i"] for r in rows if r.get("stage") == PRESENT_STAGE])
    bp = by_part(rows)
    if bp is not None:
        summary["by_part"] = bp
    return {"what": f"the place on {data['name']} (v4.4; scripts/evaluate_place_v44.py)",
            "actor": actor, "one_shot": data["set"] in ONE_SHOT and not data.get("rehearsal"),
            **({"rehearsal": True, "not_the_set": data.get("not_the_set")}
               if data.get("rehearsal") else {}),
            **(extra or {}), "summary": summary, "rows": rows}


# --- the C2 replay (section 4 (b)) ---------------------------------------------------------------
REPLAY_SET = "place_dev_v2"
UNLOAD_SET = "unload_dev_v2"
U_FRAMES = ("tcp",)                      # section 4 (b): the TCP frame, literal (the user)
REPLAY_MODEL = "C2"
PRESENT_STAGE = "present"


def unload_set_name(data: dict) -> str | None:
    """The set an unload evaluation names: its `summary.set`, else its `set`, else the one
    unload_<name>_v<k> its `what` names (None if none or several)."""
    s = (data.get("summary") or {}).get("set") or data.get("set")
    if s:
        return str(s)
    found = set(re.findall(r"\b(?:REHEARSAL_)?unload_[a-z]+_v\d+\b", str(data.get("what", ""))))
    return found.pop() if len(found) == 1 else None


def unload_handoffs(data: dict, rehearsal: bool) -> list[dict]:
    """The successful unloads of an `unload_dev_v2` evaluation, in episode order (section 4 (b):
    the permutation's rows, each keeping its place whatever its presentation did), each with
    - `present_ok` / `present_failure`: its presentation's outcome (section 4: `unload_dev_v2` is
      evaluated through the chain evaluator's first two stages, so every successful row carries
      `present`, `v44_chain.PRESENT_KEYS` with at least `success` and `failure`);
    - `realized_mm`: for a presented row, the module's true centre in the TCP frame at the end of
      its presentation (section 2's realized place for a rolled-out hand-off; the row's
      `present.realized_mm`);
    - `grip_belief_mm`: the cell's belief left by the grip that held (section 2's recorded
      belief, which C2 clips).
    The real replay takes only `unload_dev_v2`'s 200 rows; a rehearsal any unload rows (a
    stand-in, recorded). A success without its presentation, or a presented one without its
    realized place or belief, is refused (the replay would have to invent it)."""
    name = unload_set_name(data)
    rows = data.get("rows") or []
    if not rehearsal:
        if name != UNLOAD_SET:
            raise ValueError(f"an evaluation of {name!r}, not {UNLOAD_SET}")
        if [r.get("i") for r in rows] != list(range(vs.SETS[UNLOAD_SET].n)):
            raise ValueError(f"{len(rows)} rows, not {UNLOAD_SET}'s episodes 0-199 in order")
    out = []
    for r in rows:
        if not r.get("success"):
            continue
        p = r.get("present")
        if not isinstance(p, dict) or not isinstance(p.get("success"), bool):
            raise ValueError(f"unload row {r.get('i')}: a success without its presentation "
                             "(`present`: the chain evaluator's first two stages, section 4)")
        if r.get("grip_belief_mm") is None:
            raise ValueError(f"unload row {r.get('i')}: a success without grip_belief_mm")
        real = p.get("realized_mm")
        if p["success"] and (real is None or len(real) != 3):
            raise ValueError(f"unload row {r.get('i')}: a presented hand-off without its realized "
                             "place at the end of its presentation (present.realized_mm)")
        out.append({"unload_i": r.get("i"), "present_ok": p["success"],
                    "present_failure": None if p["success"] else p.get("failure"),
                    "realized_mm": [float(x) for x in real] if p["success"] else None,
                    "grip_belief_mm": [float(x) for x in r["grip_belief_mm"]]})
    if not out:
        raise ValueError("no successful unload with its presentation and grip belief")
    return out


def replay_handoff(h: dict, off: dict, *,
                   pad_correction_mm: float | str = PAD_CORRECTION_MM) -> dict:
    """Section 4 (b)'s hand-off, in the TCP frame, literal (the user, 2026-12-18): the set's
    hand-off `h` (its target, neighbours, tray, arm, noise seed, the module's orientation and the
    belief's rib all the set's) with
    - the module's true centre put at the row's realized place `off["realized_mm"]` (the end of
      its presentation) along x and z, x put at it less the pad correction (section 2:
      probes/place_gap_replay.moved_handoff, so that it settles there), y as the set's hand-off
      has it;
    - the cell's belief the row's recorded grip belief itself, y 0 (C2 clips it for place v2, the
      script gets it unclipped; the rib unchanged, the set's, as v4.2's Cb).
    The cell's error, realized place minus grip belief, is the row's exactly. Tilt and twist are
    not replayed."""
    import sys
    sys.path.insert(0, str(ROOT / "probes"))
    import place_gap_replay as pgr
    real = off.get("realized_mm")
    if real is None:
        raise ValueError(f"unload row {off.get('unload_i')}: no realized place (its presentation "
                         "failed: the episode is a failure for both arms, not replayed)")
    r = np.asarray(real, dtype=float)
    b = 1000.0 * np.asarray(h["belief_offset"], dtype=float)
    u = [float(r[0] - b[0]), 0.0, float(r[2] - b[2])]
    m = pgr.moved_handoff(h, u, "E", pad_correction_mm)
    g = [float(x) for x in off["grip_belief_mm"]]
    m["belief_offset"] = [g[0] / 1000.0, 0.0, g[2] / 1000.0]
    m["belief_rib"] = h["belief_rib"]
    return m


# Section 2: "E, I, C and Cb, v4.2's belief models (v4_2_cell.md sections 10.2 and 13;
# v4_2_r3_post.md section 6.1), are run and reported for place v2, with C2's clamps where v4.2's
# had C's ... Only C2 decides." The reported models put the module as v4.2's replay did, relative
# to the set's own belief (the set's belief plus the row's realized place, x less the pad
# correction); they differ in what the place is told and whether place v2's x is clipped (z is
# clipped in its observation under every model, by its env; the script is told every belief
# unclipped):
#   E   the set's own belief                                  x not clipped (as v4.2's E)
#   I   the module's place (the set's belief plus u, y 0)     x not clipped ("its x not clipped")
#   C   I's belief                                            x clipped as C2
#   Cb  the set's belief plus the row's grip belief (y 0)     x clipped as C2
# C2 itself (`replay_handoff`): the TCP frame, literal; the grip belief; x clipped.
REPORTED_MODELS = ("E", "I", "C", "Cb")
REPLAY_MODELS = (REPLAY_MODEL, *REPORTED_MODELS)
CLIPS_X = {"C2": True, "E": False, "I": False, "C": True, "Cb": True}


def model_handoff(h: dict, off: dict, model: str, *,
                  pad_correction_mm: float | str = PAD_CORRECTION_MM) -> tuple[dict, bool]:
    """Section 2's replay models for place v2 (the table above): (the hand-off, whether place
    v2's handed belief x is clipped by C2). `off` is a presented unload row
    (`unload_handoffs`): its `realized_mm` at the end of its presentation, its `grip_belief_mm`."""
    import sys
    if model not in REPLAY_MODELS:
        raise ValueError(f"model {model!r}: one of {REPLAY_MODELS}")
    if model == REPLAY_MODEL:
        return replay_handoff(h, off, pad_correction_mm=pad_correction_mm), True
    sys.path.insert(0, str(ROOT / "probes"))
    import place_gap_replay as pgr
    real = off.get("realized_mm")
    if real is None:
        raise ValueError(f"unload row {off.get('unload_i')}: no realized place (its presentation "
                         "failed: the episode is a failure for both arms, not replayed)")
    u = [float(real[0]), 0.0, float(real[2])]
    m = pgr.moved_handoff(h, u, "E" if model == "E" else "I", pad_correction_mm)
    if model == "Cb":
        g = np.asarray(off["grip_belief_mm"], dtype=float) / 1000.0
        b = np.asarray(h["belief_offset"], dtype=float)
        m["belief_offset"] = [float(b[0] + g[0]), 0.0, float(b[2] + g[2])]
    m["belief_rib"] = h["belief_rib"]
    return m, CLIPS_X[model]


def present_failed_row(off: dict) -> dict:
    """Section 4 (b): episode i whose row's presentation failed is a failure for both place arms
    (the same presentation precedes both); no place is run."""
    return {"success": False, "failure": f"{PRESENT_STAGE}:{off.get('present_failure')}",
            "stage": PRESENT_STAGE, "seated": None, "camera": None, "released": None,
            "hand_up": None, "time_s": None, "steps": None, "peak_force": None, "knocked": None}


def check_mismatches(got: list[dict], committed: list[dict]) -> list[dict]:
    """The `check`'s comparison (probes/place_gap_replay.check's): every row's SAME fields equal
    to the committed row of the same episode."""
    bad = []
    by_i = {r["i"]: r for r in committed}
    for r in got:
        c = by_i.get(r["i"])
        if c is None or any(r[k] != c[k] for k in SAME):
            bad.append({"i": r["i"], "got": {k: r[k] for k in SAME},
                        "committed": None if c is None else {k: c[k] for k in SAME}})
    return bad


def committed_problems(run: dict, data: dict, spec: str | None) -> list[str]:
    """Why committed rows are not this evaluator's run of `spec` (None: the script) on `data`."""
    s = run.get("summary") or {}
    out = []
    if (s.get("set"), s.get("set_digest")) != (data["name"], data["digest"]):
        out.append(f"committed rows of {s.get('set')} ({s.get('set_digest')}), not "
                   f"{data['name']} ({data['digest']})")
    a = run.get("actor") or {}
    if spec is None and a.get("script") != "FAIR":
        out.append("the script's committed rows are not the FAIR script's")
    if spec is not None and a.get("spec") != spec:
        out.append(f"committed rows of {a.get('spec')!r}, not {spec!r}")
    return out


# --- the guards ----------------------------------------------------------------------------------
def prereg_at_head(root: Path = ROOT) -> str:
    r = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{vs.PREREG}"],
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def real_problems(set_name: str, go: Path = GO_FILE, root: Path = ROOT,
                  text: str | None = None) -> list[str]:
    """Why a real (not rehearsal) set may not be run now (empty: it may): the pre-registration at
    HEAD approved; a one-shot set also the user's GO line "oneshots <commit>"."""
    text = prereg_at_head(root) if text is None else text
    bad = vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    if set_name in ONE_SHOT:
        bad += vs.go_problems(go, GO_KEY, root)
    return bad


def sha16(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


RUN_SEED = re.compile(r"_seed(\d+)(?:@|$)")


def run_seed(spec: str) -> int | None:
    """The training seed a run's name ends with (..._seed<s>[@which]), or None."""
    m = RUN_SEED.search(spec.removeprefix("baseline-zo:").removeprefix("run:"))
    return int(m.group(1)) if m else None


V42_FILES = ("model.zip", "vecnormalize.pkl")


def v42_lock_problems(spec: str, seed: int | None = None, run_dir: str | Path | None = None,
                      locks: Path | None = None) -> list[str]:
    """Why the place `spec` ("[baseline-zo:]run:<path>[@final]") is not, byte for byte, the
    locked v4.2 place of configs/cell_locks.yaml (empty: it is). Section 0 keeps that lock
    (dbf9f6d) untouched, and section 3 makes it the comparator (the open questions' A8: its bytes
    checked against the lock's prefixes before step 9); the baseline arm (section 5) runs it too.
    - the run is the lock's run for its training seed (`run_seed`), and for `seed` when given (the
      same seed as the place v2 / unload v2 seed it is paired with);
    - its checkpoint is the lock's (@final);
    - its model's and normalization's sha256 prefixes are the lock's for that seed.
    `run_dir`: where the run's files are read (default: the spec's path, as the loaders read it).
    Reads two files and hashes them; no simulation (a guard before any physics)."""
    from polypanda.evaluation.v44_gates import v42_place_lock
    path, _, which = spec.removeprefix("baseline-zo:").removeprefix("run:").partition("@")
    s = run_seed(spec)
    if s is None:
        return [f"{spec}: no training seed in its name (the v4.2 lock's runs end _seed<s>)"]
    try:
        lock = v42_place_lock(s, locks)
    except ValueError as e:
        return [f"{spec}: {e}"]
    out = []
    if seed is not None and int(seed) != s:
        out.append(f"{spec}: the v4.2 place of training seed {s}, not the same seed {seed}")
    if Path(path.rstrip("/")).name != Path(lock["run"]).name:
        out.append(f"{spec}: not the v4.2 place lock's run {lock['run']}")
    if (which or "final") != lock["which"]:
        out.append(f"{spec}: checkpoint {which!r}, not the lock's {lock['which']!r}")
        return out
    d = Path(run_dir) if run_dir is not None else Path(path)
    for f, want in zip(V42_FILES, lock["sha256"], strict=True):
        p = d / f"{lock['which']}_{f}"
        if not p.is_file():
            out.append(f"no {p}")
        elif sha16(p) != want:
            out.append(f"{p}: sha256 {sha16(p)}, not the v4.2 lock's {want} for seed {s} "
                       "(configs/cell_locks.yaml)")
    return out
