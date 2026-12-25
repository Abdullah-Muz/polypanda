"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md section 5 is the rule): the
chained evaluation, one episode = the unload, then the same scripted presentation, then the place,
under C2, with failures attributed by stage. It writes the JSON that
polypanda.evaluation.v44_gates.read_chain / read_baseline read (`chain_output`).

**The actors** (`ChainActors.parse`):
- unload: "script" (the env's speed-matched compliant unload, ScriptedUnloadPolicy with
  fast_scripts: U1's comparator, in B2's env for evaluation, `script_unload_config`) or
  "run:<path>[@final]" (a learned unload, deterministic, its
  own run's env for evaluation, which must be the cell's distribution and the script's budget);
- place: "script" (the FAIR scripted place with fast_scripts, told the cell's belief UNCLIPPED),
  "run:<path>[@final]" (place v2: told C2's belief, x clipped to its own training pool's range in
  the handed belief, z clipped in its observation only, the release interlock reading the
  unclipped z: control/cell_actors.PolicyPlace with PlaceClamp "x+zo"), a LOCKED v4.2 place given
  as "run:..." (v4.2's own clamp, x only: reported, never v4.4's learned result), or
  "baseline-zo:run:runs/cell_place_r2_seed{s}@final" (section 5's baseline arm,
  ZoBaselinePlace: the locked v4.2 place with the Zo input clamp, x as v4.2; not learned).
- the arm (`arm`): "learned" (a learned unload and place v2), "scripted" (both scripts),
  "baseline" (a learned unload and the baseline arm), else "other" (descriptive only, e.g.
  section 7's scripted unload + place v2). `actor.learned` is True only for "learned".

**One episode** (`ChainRunner.episode`; the physics is the existing envs', stitched by the state
transfer v4.2's hand-off pools use, scripts/make_cell_place_handoffs.py):
1. the unload: CellUnloadEnv on the set's unload episode and noise seed; U1's rule (the env's
   outcome: every failure kind, the 50 N limit, the 15 s budget). The cell's in-hand belief is the
   grip's (`grip_belief`, with its rib: sensing.in_hand_from_grasp at the grip that held).
2. the presentation: the module's pose in the hand, the fingers and the weld carried into
   CellPresentEnv's scene at the tester's stop; the cell's own scripted presentation
   (evaluation/cell_present.CellScript: the drive to the vision stop, the swing and wrist turn,
   the capture wait) judged by the env's capture rule (`outcome(captured=True)`, the rendered
   inspection for evaluation).
3. the place: the arm, the module in the hand and the weld after the presentation carried into
   CellPlaceEnv (the target's station, as v4.2's place hand-offs), the set's target, tray,
   neighbours and noise seed; the place's rule (seated and the tray camera's check, released,
   the hand up, no damage, no knock) within its own budget.
A failure ends the episode at its stage: `stage` "unload", "present" or "place", `failure`
"<stage>:<kind>". `time_s` runs from the unload's start to the hand up after the place: the
unload's time, the drive to the vision stop and the presentation to its image, and the place's
time. Not simulated (the place env starts at the target's station, as v4.2's hand-offs): the rail
drive from the vision stop to the target's station, the same for every arm on the same episode
(the same target), so a paired time difference does not contain it.

Signed offsets at the hand-off (section 5, secondary): `present.realized_mm`, section 2's
realized place (revision 2: for a rolled-out hand-off, the module's true centre in the TCP frame
at the end of its presentation; x along the pads, z along the fingers); `place_start_mm`, the
same measure at the place's start (after the place env's reset; recorded, not called realized:
section 5, the final review's M8; before it, `realized_mm`); `belief_mm`, the
cell's grip belief; `handed_mm` is the belief as the place was handed it (C2's x clip).
The module at the unload's end, where the presentation starts (section 5's bands, revision 3,
as section 4's pilot reports it): `true_mm` (its true centre in the TCP frame) and `twist_deg`
(its true rib minus the cell's belief of it from the grip, wrapped), for every successful unload
(`unload_end_place`, the same measure as scripts/evaluate_unload_v44.py's rows); the summary's
`presentation` gives the presentation's outcome by tester, z band and |twist| band on them.

The presentation stage (`ChainPresenter`) is shared with the unload's dev evaluator
(scripts/evaluate_unload_v44.py: section 4's "the chain evaluator's first two stages") and the
off-centre sets' capture verdicts, so the stitching is one code path."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

CHAIN_SET = "chain_final_v1"
STAGES = ("unload", "present", "place")
SCRIPT = "script"
BASELINE_ZO = "baseline-zo:"
UNLOAD_KEYS = ("success", "failure", "time_s", "steps", "peak_force", "tilt_deg", "stretch_mm",
               "offset_mm", "height_mm", "grip_belief_mm")
PRESENT_KEYS = ("success", "failure", "time_s", "drive_s", "capture_speed", "capture_wait_s",
                "label_seen", "premise", "front_held", "wrist_turn_deg", "view")
PLACE_KEYS = ("success", "failure", "seated", "released", "hand_up", "time_s", "steps",
              "peak_force", "knocked")
WHAT_TIME = ("from the unload's start to the hand up after the place: the unload, the drive to "
             "the vision stop and the presentation to its image, the place; the rail drive from "
             "the vision stop to the target's station is not simulated (the same on every arm "
             "for the same episode)")


# --- the actors -----------------------------------------------------------------------------------
def place_kind(spec: str) -> str:
    """"script", "baseline" (baseline-zo:...), "v42" (a locked v4.2 place given as run:...) or
    "v2" (any other run: place v2)."""
    if spec == SCRIPT:
        return "script"
    if spec.startswith(BASELINE_ZO):
        return "baseline"
    if not spec.startswith("run:"):
        raise ValueError(f"place {spec!r}: script, run:<path>[@final] or "
                         "baseline-zo:run:<path>[@final]")
    from polypanda.control.cell_actors import locked_place_seed
    try:
        locked_place_seed(spec)
    except ValueError:
        return "v2"
    return "v42"


def unload_kind(spec: str) -> str:
    if spec == SCRIPT:
        return "script"
    if not spec.startswith("run:"):
        raise ValueError(f"unload {spec!r}: script or run:<path>[@final]")
    return "learned"


def arm_of(unload: str, place: str) -> str:
    u, p = unload_kind(unload), place_kind(place)
    if (u, p) == ("script", "script"):
        return "scripted"
    if (u, p) == ("learned", "v2"):
        return "learned"
    if (u, p) == ("learned", "baseline"):
        return "baseline"
    return "other"


@dataclass(frozen=True)
class ChainActors:
    unload: str
    place: str
    seed: int | None = None             # the training seed s (the pairing), recorded

    @property
    def arm(self) -> str:
        return arm_of(self.unload, self.place)

    def record(self) -> dict:
        p = place_kind(self.place)
        clamp = {"script": "none (the belief unclipped)", "v2": "C2: x+zo (its own pool)",
                 "v42": "x (v4.2's clamp)", "baseline": "x+zo (the v4.2 pool): the baseline arm"}
        return {"unload": self.unload, "place": self.place, "arm": self.arm, "seed": self.seed,
                "learned": self.arm == "learned", "place_kind": p, "place_clamp": clamp[p],
                **({"label": "baseline (no training): the locked v4.2 place with the Zo input "
                             "clamp; reported, never the learned result"}
                   if p == "baseline" else {})}


# --- rows and the output ------------------------------------------------------------------------
def chain_row(i: int, stage_outs: dict, extra: dict | None = None) -> dict:
    """Episode i's row from its stages' outcomes (in order; a stage absent: not reached). The
    first failed stage ends it; the time is the reached stages' sum (the presentation's with its
    drive)."""
    row: dict = {"i": int(i), "success": True, "failure": None, "stage": None}
    t = 0.0
    for st in STAGES:
        out = stage_outs.get(st)
        if out is None:
            raise ValueError(f"episode {i}: no {st} outcome after a successful stage")
        t += float(out["time_s"]) + float(out.get("drive_s") or 0.0)
        row[st] = out
        if not out["success"]:
            row.update(success=False, stage=st, failure=f"{st}:{out.get('failure')}")
            break
    row["time_s"] = round(t, 3)
    if extra:
        row.update(extra)
    return row


def present_summary(rows: list[dict]) -> dict:
    """Section 5 (secondary, reported for every arm): the presentation's outcome over the
    presented hand-offs, by tester, by z band and by |twist| band, the module taken at the
    unload's end where the presentation starts (`true_mm`, `twist_deg`; revision 3, as section
    4's pilot reports it), with unload_present.summarize's bands. Rows that carry no unload-end
    place (an output from before revision 3) give no bands."""
    from polypanda.evaluation import unload_present as up
    shown = [r for r in rows if "present" in r]
    if any(r.get("true_mm") is None or r.get("twist_deg") is None for r in shown):
        return {"note": "a presented row without the unload-end place (true_mm, twist_deg): "
                        "no bands"}
    s = up.summarize([{"i": r["i"], "tester": r.get("tester"), "unload": r["unload"],
                       **{k: r[k] for k in ("present", "true_mm", "twist_deg") if k in r}}
                      for r in rows])
    return {k: v for k, v in s.items() if k not in ("n", "unload_success", "unload_failures")}


def summarize(rows: list[dict], set_name: str, digest: str) -> dict:
    by_stage: dict = {}
    kinds: dict = {}
    for r in rows:
        if not r["success"]:
            by_stage[r["stage"]] = by_stage.get(r["stage"], 0) + 1
            kinds[r["failure"]] = kinds.get(r["failure"], 0) + 1
    t = [r["time_s"] for r in rows if r["success"]]
    return {"set": set_name, "set_digest": digest, "n": len(rows),
            "success": sum(bool(r["success"]) for r in rows),
            "failures": len(rows) - sum(bool(r["success"]) for r in rows),
            "failures_by_stage": dict(sorted(by_stage.items())),
            "failure_kinds": dict(sorted(kinds.items())),
            "time_s_successes": (None if not t else
                                 {"median": round(float(np.median(t)), 3),
                                  "p90": round(float(np.percentile(t, 90)), 3),
                                  "max": round(float(max(t)), 3)}),
            "presentation": present_summary(rows)}


def chain_output(rows: list[dict], data: dict, actors: ChainActors, extra: dict | None = None
                 ) -> dict:
    """The JSON v44_gates reads: `rows` (each `i`, `success`, `time_s`, `failure`, `stage`),
    `summary.set` / `summary.set_digest` (the set's own name: a rehearsal's is
    REHEARSAL_chain_final_v1, which the gate refuses), `actor` (its `learned` False for the
    baseline arm, as read_baseline requires)."""
    return {"what": f"the v4.4 chain ({actors.arm}) on {data['name']}: unload {actors.unload}, "
                    f"the scripted presentation, place {actors.place}",
            "time": WHAT_TIME, "actor": actors.record(),
            **({"rehearsal": True, "not_the_set": data.get("not_the_set")}
               if data.get("rehearsal") else {}),
            **(extra or {}),
            "summary": summarize(rows, data["name"], data["digest"]), "rows": rows}


def load_chain_set(path: Path) -> dict:
    """A chain set (scripts/draw_v44_sets.py), its digest checked."""
    from polypanda.evaluation.v44_sets import digest_of
    data = json.loads(Path(path).read_text())
    if data.get("kind") != "chain" or data.get("set") != CHAIN_SET:
        raise ValueError(f"{path}: not a {CHAIN_SET} set")
    if digest_of(data["episodes"]) != data["digest"]:
        raise ValueError(f"{path}: the digest does not match its episodes")
    if [e["i"] for e in data["episodes"]] != list(range(len(data["episodes"]))):
        raise ValueError(f"{path}: the episodes are not 0..n-1 in order")
    if not data.get("rehearsal") and data["name"] != CHAIN_SET:
        raise ValueError(f"{path}: named {data['name']!r}, neither the set nor a rehearsal")
    if data.get("rehearsal") and not str(data["name"]).startswith("REHEARSAL_"):
        raise ValueError(f"{path}: a rehearsal not named as one")
    return data


def sha16(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# U1's comparator's env (section 4; section 16's revision 3: "the speed-matched
# ScriptedUnloadPolicy in B2's env for evaluation (cell_unload_r3b2.yaml, +20 mm), as on
# unload_dev_v2, unload_final_v2, in the scripted chain and in G's sweep"). Before v44-code5 the
# script ran in CellUnloadConfig()'s defaults for evaluation, which differ from B2's in
# action.grip_speed (None, not 0.015: a command rule the script meets) and in training-only fields.
UNLOAD_SCRIPT_ENV = "configs/cell_unload_r3b2.yaml"
REPO = Path(__file__).resolve().parents[3]


def script_unload_config(stretch: bool = False, root: Path = REPO):
    """(the script arm's CellUnloadConfig, its record): B2's env for evaluation with fast_scripts,
    checked to be the cell's distribution and the 15 s budget (`_check_unload_config`); for the
    stretch set the stretch's distribution put in (v44_sets.unload_config(True)), as a learned
    unload's. The record (`script_env`: its config, the file's sha256, 16 hex, and its window's
    upper edge in m) is what v44_gates checks on the script's rows."""
    from polypanda.environments.cell_unload import CellUnloadConfig
    from polypanda.evaluation.v44_sets import unload_config
    path = Path(root) / UNLOAD_SCRIPT_ENV
    cfg = replace(CellUnloadConfig.from_yaml(path).for_evaluation(), fast_scripts=True)
    ChainRunner._check_unload_config(cfg)
    if stretch:
        cfg = replace(cfg, variation=unload_config(True).variation)
    return cfg, {"config": UNLOAD_SCRIPT_ENV, "sha256": sha16(path),
                 "grip_high_m": cfg.action.grip_high}


# --- the physics ----------------------------------------------------------------------------------
def _quat(R) -> list[float]:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return [float(x) for x in q]


def _in_hand_state(env) -> dict:
    """The held module's pose in the hand body's frame, the fingers and the grasp weld (the
    state scripts/make_cell_place_handoffs.py carries between scenes)."""
    m, d = env.model, env.data
    Rh = d.xmat[env._hand].reshape(3, 3)
    body = env.part.body
    return {"rel_pos": [float(x) for x in Rh.T @ (d.xpos[body] - d.xpos[env._hand])],
            "rel_quat": _quat(Rh.T @ d.xmat[body].reshape(3, 3)),
            "fingers": [float(d.qpos[a]) for a in env._finger_qpos],
            "weld": [float(x) for x in m.eq_data[env._weld][:11]]}


def note_grip_rib(env) -> None:
    """Record, at each grip that holds, the rib of the cell's in-hand belief beside its offset
    (CellUnloadEnv._note_grip keeps the offset only): the same call, a read only."""
    from polypanda.control.sensing import in_hand_from_grasp
    orig = env._note_grip

    def note() -> None:
        orig()
        env.grip_rib = float(in_hand_from_grasp(env.ctl, env.seen[0], env.seen[1]).rib)

    env._note_grip = note


def unload_end_place(uenv, rib: float) -> dict:
    """The module at the unload's end, where the presentation starts (section 5's z and twist
    bands, revision 3): `true_mm`, its true centre in the TCP frame (in_hand_truth's offset, mm;
    x along the pads, z along the fingers), and `twist_deg`, its true rib minus the cell's belief
    of it from the grip (`rib`), wrapped to +-180 deg. Read from the unload env (a read only)."""
    from polypanda.control.sensing import in_hand_truth
    from polypanda.evaluation.unload_present import wrap_deg
    t = in_hand_truth(uenv.ctl, uenv.part)
    return {"true_mm": [round(1000 * float(x), 3) for x in t.offset],
            "twist_deg": round(wrap_deg(t.rib - rib), 3)}


def present_realized_mm(penv) -> list[float]:
    """Section 2's realized place of a rolled-out hand-off: the module's true centre in the TCP
    frame (in_hand_truth's offset, mm; x along the pads, z along the fingers) at the end of its
    presentation (after the capture wait), read from the presentation env (a read only)."""
    from polypanda.control.sensing import in_hand_truth
    return [round(1000 * float(x), 3) for x in in_hand_truth(penv.ctl, penv.part).offset]


class ChainPresenter:
    """Section 5's scripted presentation, the same in every arm and every tool that presents an
    unload's hand-off (the chain, the unload's dev evaluator, the off-centre sets' capture
    verdicts): CellPresentEnv for evaluation with fast_scripts and the cell's own script
    (evaluation/cell_present.CellScript), the hand-off carried over from the unload env's end
    state (`run`)."""

    def __init__(self, judge: str = "render") -> None:
        from polypanda.environments.cell_present import CellPresentConfig, CellPresentEnv
        from polypanda.evaluation.cell_present import CellScript
        cfg = replace(CellPresentConfig(fast_scripts=True).for_evaluation(), judge=judge)
        self.env = CellPresentEnv(cfg)
        self.script = CellScript(self.env)
        self.judge = judge
        self.record = {"script": "evaluation/cell_present.CellScript "
                                 "(TestCellController.present, fast_scripts)", "judge": judge}

    def close(self) -> None:
        self.env.close()

    def run(self, uenv, tester: str, belief, rib: float, seed: int,
            shift_m: tuple[float, float] = (0.0, 0.0)) -> tuple[dict, dict]:
        """The presentation of the module the unload env `uenv` holds now, with the cell's
        belief (`belief`, m, and its `rib`), on presentation noise seed `seed`: its outcome
        (PRESENT_KEYS, and `realized_mm` at the end of the presentation) and the hand-off it
        started from. `shift_m` (a diagnostic's only, e.g. the presentation-tolerance reading;
        the chain's is 0): the module moved in the hand along x (the pads) and z (the fingers)
        before the presentation (CellPresentEnv.setup's `shift`), the belief unchanged."""
        h = {"i": None, "tester": tester, **_in_hand_state(uenv),
             "belief_offset": [float(x) for x in belief], "belief_rib": float(rib)}
        out = self.script.run({"handoff": h, "shift": [float(shift_m[0]), float(shift_m[1])],
                               "tilt": 0.0}, int(seed))
        res = {k: out.get(k) for k in PRESENT_KEYS}
        res["realized_mm"] = present_realized_mm(self.env)
        return res, h


class ChainRunner:
    """The three envs and the actors, built once; `episode(ep)` runs one chain episode.

    `present_judge`: the presentation's judge ("render", the evaluation rule, needs MUJOCO_GL;
    "proxy" for a smoke where no renderer exists, recorded)."""

    def __init__(self, actors: ChainActors, present_judge: str = "render",
                 unload_stretch: bool = False) -> None:
        """`unload_stretch`: the unload in the stretch distribution (`unload_stretch_v2`, section
        6: the stretch camera on module and nest; v44_sets.unload_config(True)), as v4.2's
        scripts/evaluate_unload_v42.py ran `unload_stretch_v1`: the script in the set's env, a
        learned unload in its own run's env for evaluation (checked to be the cell's
        distribution) with the stretch's distribution put in. The chain itself never uses it."""
        import torch

        from polypanda.control.cell_actors import PlaceClamp, PolicyPlace, PolicyUnload
        from polypanda.environments.cell_place import CellPlaceEnv
        from polypanda.environments.cell_unload import CellUnloadEnv
        from polypanda.evaluation.v44_sets import place_config, unload_config
        torch.set_num_threads(1)
        self.actors = actors
        self.record: dict = {}
        # the unload
        if unload_kind(actors.unload) == "script":
            ucfg, env_rec = script_unload_config(unload_stretch)
            self.uenv = CellUnloadEnv(ucfg)
            self.uact = self.uenv.standin_policy
            self.record["unload"] = {"script": "ScriptedUnloadPolicy (env.standin_policy)",
                                     "fast_scripts": True, "script_env": env_rec}
        else:
            ua = PolicyUnload(actors.unload)
            ucfg = ua.env_config()
            self._check_unload_config(ucfg)
            if unload_stretch:
                ucfg = replace(ucfg, variation=unload_config(True).variation)
            self.uenv = CellUnloadEnv(ucfg)
            self.uact = ua.load_policy()
            run = Path(ua.run_dir)
            which = ua.spec.partition("@")[2]
            self.record["unload"] = {
                "run": str(run), "which": which, "deterministic": True,
                "model_sha256": sha16(run / f"{which}_model.zip"),
                "vecnormalize_sha256": sha16(run / f"{which}_vecnormalize.pkl"),
                "env_config_sha256": sha16(run / "env_config.yaml")}
        self.record["unload"]["distribution"] = "stretch" if unload_stretch else "cell"
        note_grip_rib(self.uenv)
        # the presentation: the cell's script, the same in every arm
        self.chain_presenter = ChainPresenter(present_judge)
        self.penv = self.chain_presenter.env
        self.presenter = self.chain_presenter.script
        self.record["present"] = dict(self.chain_presenter.record)
        # the place
        kind = place_kind(actors.place)
        self.place_actor = None
        if kind == "script":
            from polypanda.evaluation.cell_place import FAIR
            self.lenv = CellPlaceEnv(replace(place_config(False).for_evaluation(),
                                             fast_scripts=True))
            self.lact = None
            self.record["place"] = {"script": "FAIR", "place": dict(FAIR.__dict__),
                                    "fast_scripts": True, "belief": "unclipped"}
        else:
            from polypanda.control.cell_actors import make_slot
            if kind == "v2":
                a = PolicyPlace(actors.place, clamp=PlaceClamp.parse("x+zo"))
            else:
                a = make_slot("place", actors.place)   # v42: v4.2's clamp; baseline: Zo
            self.place_actor = a
            self.lenv = CellPlaceEnv(a.env_config())
            a.input_clamp(self.lenv)
            self.lact = a.load_policy()
            run = Path(a.run_dir)
            which = a.spec.partition("@")[2]
            pool = a.clamp.pool or a.training_pool()
            from polypanda.control.cell_actors import place_clamp_range
            self.record["place"] = {
                "run": str(run), "which": which, "deterministic": True, "kind": kind,
                "clamp": a.clamp.axes, "clamp_pool": pool,
                "clamp_x_m": list(place_clamp_range(pool, 0)) if a.clamp.x else None,
                "obs_z_range_m": (None if self.lenv.obs_z_range is None
                                  else list(self.lenv.obs_z_range)),
                "model_sha256": sha16(run / f"{which}_model.zip"),
                "vecnormalize_sha256": sha16(run / f"{which}_vecnormalize.pkl"),
                "env_config_sha256": sha16(run / "env_config.yaml")}

    @staticmethod
    def _check_unload_config(cfg) -> None:
        """A learned unload's env for evaluation must be the cell's distribution and the
        script's budget, torque scale and speed limits (scripts/evaluate_unload_v42.py's)."""
        from dataclasses import asdict

        from polypanda.evaluation.v44_sets import unload_config
        want = unload_config(False)
        if json.loads(json.dumps(asdict(cfg.variation))) != \
                json.loads(json.dumps(asdict(want.variation))):
            raise ValueError("the unload run's env for evaluation is not the cell's distribution")
        if (not cfg.fast_scripts or cfg.horizon != want.horizon
                or cfg.grasp_torquescale != want.grasp_torquescale or cfg.speed_limit is None):
            raise ValueError("the unload run's env does not match the script's (fast_scripts, "
                             "the 15 s budget, the torque scale, the speed limits)")

    def close(self) -> None:
        for e in (self.uenv, self.penv, self.lenv):
            e.close()

    # --- one episode ------------------------------------------------------------------------
    def unload_outcome(self, ep: dict) -> dict:
        """The unload on the set's unload episode `ep` from its own noise seed: the env's whole
        outcome (cell_unload.run_actor's)."""
        from polypanda.evaluation.cell_unload import run_actor
        env = self.uenv
        env.grip_rib = None
        env.reset(seed=ep["noise_seed"], options={"episode": ep})
        if hasattr(self.uact, "reset"):
            self.uact.reset()
        return run_actor(env, self.uact)

    def unload(self, ep: dict) -> dict:
        out = self.unload_outcome(ep)
        return {k: out.get(k) for k in UNLOAD_KEYS}

    def present(self, tester: str, belief, rib: float, seed: int) -> tuple[dict, dict]:
        """The presentation of the unload's hand-off (ChainPresenter.run): PRESENT_KEYS and
        `realized_mm`, section 2's realized place at the end of the presentation."""
        return self.chain_presenter.run(self.uenv, tester, belief, rib, seed)

    def place_handoff(self, h: dict) -> dict:
        """The place's hand-off from the presentation env's state (make_cell_place_handoffs
        .Presenter.handoff's fields)."""
        env = self.penv
        d = env.data
        return {"i": None, "tester": h["tester"],
                "arm_q": [float(x) for x in d.qpos[env.arm.arm_qpos]],
                "q_cmd": [float(x) for x in env.ctl.q_cmd], **_in_hand_state(env),
                "belief_offset": list(h["belief_offset"]), "belief_rib": h["belief_rib"]}

    def handed(self, handoff: dict) -> dict:
        """The hand-off as the place is told it: the script, the belief unclipped; a learned
        place, its actor's clamp of the belief (C2: x to its pool's range; z left to the
        observation's clamp, `input_clamp`)."""
        if self.place_actor is None:
            return handoff
        from polypanda.control.sensing import InHand
        b = self.place_actor.clamp_belief(InHand(np.asarray(handoff["belief_offset"], float),
                                                 float(handoff["belief_rib"])))
        return {**handoff, "belief_offset": [float(x) for x in b.offset]}

    def place(self, ep: dict, handoff: dict) -> tuple[dict, list]:
        from polypanda.control.sensing import in_hand_truth
        from polypanda.evaluation.cell_place import FAIR, run_policy, run_script
        env = self.lenv
        env.reset(seed=ep["noise_seed"], options={"episode": {**ep, "handoff": handoff}})
        truth = [round(1000 * float(x), 3) for x in in_hand_truth(env.ctl, env.part).offset]
        out = run_script(env, FAIR) if self.lact is None else run_policy(env, self.lact)
        return {k: out.get(k) for k in PLACE_KEYS}, truth

    def episode(self, ep: dict) -> dict:
        outs: dict = {}
        extra: dict = {"tester": ep["unload"]["tester"], "where": ep["place"]["target"]["where"],
                       "pocket": ep["place"]["target"]["pocket"]}
        outs["unload"] = self.unload(ep["unload"])
        if outs["unload"]["success"]:
            gb, rib = self.uenv.grip_belief, self.uenv.grip_rib
            if gb is None or rib is None:
                raise RuntimeError(f"episode {ep['i']}: a held unload left no grip belief")
            extra["belief_mm"] = [round(1000 * float(x), 3) for x in gb]
            extra.update(unload_end_place(self.uenv, rib))
            outs["present"], h = self.present(ep["unload"]["tester"], gb, rib,
                                              int(ep["present_seed"]))
            if outs["present"]["success"]:
                handoff = self.handed(self.place_handoff(h))
                extra["handed_mm"] = [round(1000 * float(x), 3)
                                      for x in handoff["belief_offset"]]
                outs["place"], extra["place_start_mm"] = self.place(ep["place"], handoff)
        return chain_row(ep["i"], outs, extra)
