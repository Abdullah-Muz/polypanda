"""The next version's test runner (its pre-registration, `nv_sets.PREREG`: "the text"): one arm of
one reading, written for the reader (polypanda.evaluation.nv_gates, which also says what a reading
is). scripts/evaluate_nv.py is its command line.

**An episode** is v4.4's chain, or its first or last part (v44_chain.ChainRunner's own steps): the
unload under section 2's grip rule, the cell's scripted presentation, the place. It fails at the
first step that fails. The text's limits hold for policy and script alike: an unload or a place that
took over 15 s, or a contact the env measured over 50 N, is a failure whatever the env said
(`limited`; a script has no time limit of its own in the env).

**The arms.** `seed0`-`seed2`: unload and place of the same training seed, final checkpoints,
deterministic. `script`: the scripted unload under the same rule, aimed at the middle of the start
window as in week 1's check (probes/grip_rule_check.py), and the FAIR scripted place, told the
cell's belief as it is. `rule_off_seed0`-`2`: the learned unload with the rule switched off
(UnloadActionConfig.without_grip_rule). A learned place is told the belief as the v4.2 cell hands it
over: along the pads clipped to its own training hand-offs' range.

**Step 5** joins the unload's training-stream episodes to v4.2's place: the k-th presented hand-off
goes to target k mod 13 (as the sets do), its tray and neighbours drawn from the reset seed.

**Files**, in the reading's folder: `<arm>.part.jsonl` (the header, then a row an episode, on disk
before the next one starts), `<arm>.crashes.jsonl`, and `<arm>.json` when all are done, written
once. Resuming skips the finished episodes and refuses a part made with other settings. An episode
that raises stops the run; the second time it is recorded as a failure (section 8)."""

from __future__ import annotations

import fcntl
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from polypanda.evaluation import nv_gates as ng
from polypanda.evaluation import nv_seeds
from polypanda.evaluation import v44_chain as vc

CRASHES = 2                                # an episode that raises this often is a failure
SCRIPT_ENV = "configs/nv_unload_r1.yaml"    # the scripted unload's env, the rule in it
SCRIPT_AIM_MM = 0.5                        # week 1's normal group: it closes near -1.15 mm
UNLOAD_KEYS = (*vc.UNLOAD_KEYS, "tilt_in_nest_deg", "peak_arm_force", "peak_ext_force")
PLACE_KEYS = (*vc.PLACE_KEYS, "peak_arm_force")
STEP5_TAG = 732                            # step 5's place draws: a stream of their own


class _Again(Exception):
    """An episode that has already raised twice: not tried a third time."""


class EpisodeCrash(RuntimeError):
    """An episode raised; it is noted, and the same command tries it again."""


def limited(out: dict) -> dict:
    """An unload's or a place's outcome under the text's limits."""
    if out["success"]:
        lim = ng.RULES
        why = ("over_time" if out["time_s"] > lim["limit_s"] else
               "damage" if out["peak_force"] > lim["limit_n"] else None)
        if why:
            return {**out, "success": False, "failure": why}
    return out


# --- the envs and the actors ---------------------------------------------------------------------
def run_spec(runs: Path, name: str) -> str:
    return f"run:{Path(runs) / name}@final"


class Rig(vc.ChainRunner):
    """ChainRunner with only the stages a reading needs, the unload in the env of its own run (which
    has the rule and may have the window's extra inputs) and the place as the v4.2 cell runs it.

    `unload`, `place`: "script", a run's spec, or None (the stage is not run). `rule`: section 2's
    grip rule on. `stand_in` (rehearsals only): the unload's run was not trained under the rule, so
    the rule is put on its env."""

    def __init__(self, unload: str | None, place: str | None, *, rule: bool = True,
                 judge: str = "render", stand_in: bool = False) -> None:
        import torch
        torch.set_num_threads(1)
        self.uenv = self.penv = self.lenv = self.place_actor = self.lact = None
        try:
            if unload is not None:
                self._unload(unload, rule, stand_in)
                self.chain_presenter = vc.ChainPresenter(judge)
                self.penv, self.presenter = self.chain_presenter.env, self.chain_presenter.script
            if place is not None:
                self._place(place)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for e in (self.uenv, self.penv, self.lenv):
            if e is not None:
                e.close()

    def _unload(self, spec: str, rule: bool, stand_in: bool) -> None:
        from polypanda.environments.cell_unload import (
            CellUnloadConfig,
            CellUnloadEnv,
            ScriptedUnloadPolicy,
        )
        if spec == vc.SCRIPT:
            cfg = CellUnloadConfig.from_yaml(ng.ROOT / SCRIPT_ENV).for_evaluation()
            cls = CellUnloadEnv
        else:
            from polypanda.control.cell_actors import PolicyUnload
            actor = PolicyUnload(spec)
            cfg, cls = actor.env_config(), actor.env_cls()
            if stand_in:
                cfg = replace(cfg, action=replace(cfg.action, **ng.GRIP_RULE))
        if not ng.same_rule(rule_of(cfg)):
            raise ValueError(f"{spec}: evaluated under {rule_of(cfg)}, not section 2's grip rule")
        self._check_unload_config(cfg)
        if not rule:
            cfg = replace(cfg, action=cfg.action.without_grip_rule())
        self.uenv = cls(cfg)
        vc.note_grip_rib(self.uenv)
        if spec == vc.SCRIPT:
            from polypanda.evaluation.unload_g import GripAt
            self.uact = GripAt(ScriptedUnloadPolicy(cfg), SCRIPT_AIM_MM)
        else:
            self.uact = actor.load_policy()

    def _place(self, spec: str) -> None:
        from polypanda.environments.cell_place import CellPlaceEnv
        from polypanda.evaluation.v44_sets import place_config
        if spec == vc.SCRIPT:
            self.lenv = CellPlaceEnv(replace(place_config(False).for_evaluation(),
                                             fast_scripts=True))
            return
        from polypanda.control.cell_actors import PlaceClamp, PolicyPlace
        a = PolicyPlace(spec, clamp=PlaceClamp.parse("x"))
        cfg = a.env_config()
        if cfg.horizon != place_config(False).horizon:
            raise ValueError(f"{spec}: a horizon of {cfg.horizon} steps, not the 15 s")
        self.lenv = CellPlaceEnv(cfg)
        a.input_clamp(self.lenv)
        self.place_actor, self.lact = a, a.load_policy()

    # --- the stages (ChainRunner.episode and .unload_outcome call these) ------------------
    def _unload_record(self, out: dict) -> dict:
        # (with the rule off the env keeps only grip_moving: a counter it does not keep is null)
        st = self.uenv.stats
        self.grips = {"stats": {k: int(st[k]) if k in st else None for k in ng.GRIP_COUNTS},
                      "grips": out.get("grips", [])}
        return limited({k: out.get(k) for k in UNLOAD_KEYS})

    def unload(self, ep: dict) -> dict:
        return self._unload_record(self.unload_outcome(ep))

    def unload_from(self, seed: int) -> tuple[dict, dict]:
        """(the training-stream episode the env draws from `seed`, its outcome)."""
        from polypanda.evaluation.cell_unload import run_actor
        env = self.uenv
        env.grip_rib = None
        _, info = env.reset(seed=int(seed))
        ep = json.loads(json.dumps(info["episode"]))
        if hasattr(self.uact, "reset"):
            self.uact.reset()
        return ep, self._unload_record(run_actor(env, self.uact))

    def place(self, ep: dict, handoff: dict) -> tuple[dict, list]:
        from polypanda.control.sensing import in_hand_truth
        from polypanda.evaluation.cell_place import FAIR, run_policy, run_script
        env = self.lenv
        env.reset(seed=ep["noise_seed"], options={"episode": {**ep, "handoff": handoff}})
        truth = [round(1000 * float(x), 3) for x in in_hand_truth(env.ctl, env.part).offset]
        out = run_script(env, FAIR) if self.lact is None else run_policy(env, self.lact)
        return limited({k: out.get(k) for k in PLACE_KEYS}), truth

    # --- rows ------------------------------------------------------------------------------------
    def chain_episode(self, ep: dict) -> dict:
        r = self.episode(ep)
        return _row(r, **self.grips)

    def presented(self, ep: dict | None, present_seed: int, seed: int | None = None
                  ) -> tuple[dict, dict | None]:
        """The unload (the set's episode `ep`, or the training stream's at `seed`) and its
        presentation: (the row's fields, the hand-off for a place or None)."""
        extra: dict = {}
        if ep is None:
            drawn, out = self.unload_from(seed)
            extra["episode_sha"] = ng.episode_sha(drawn)
            tester = drawn["tester"]
        else:
            out, tester = self.unload(ep), ep["tester"]
        extra["tester"] = tester
        outs, h = {"unload": out}, None
        if out["success"]:
            env = self.uenv
            if env.grip_belief is None or env.grip_rib is None:
                raise RuntimeError("a held unload left no grip belief")
            extra["belief_mm"] = [round(1000.0 * float(x), 3) for x in env.grip_belief]
            extra |= vc.unload_end_place(env, env.grip_rib)
            outs["present"], h = self.present(tester, env.grip_belief, env.grip_rib,
                                              int(present_seed))
        ok = out["success"] and outs["present"]["success"]
        return {"outs": outs, "extra": {**extra, **self.grips}}, \
            self.handed(self.place_handoff(h)) if ok and self.lenv is not None else None

    def place_episode(self, ep: dict) -> dict:
        """A place alone on `ep`, which carries its hand-off."""
        h = self.handed(ep["handoff"])
        out, truth = self.place(ep, h)
        mm = [round(1000.0 * float(x), 3) for x in ep["handoff"]["belief_offset"]]
        return _row(_stages({"place": out}), where=ep["target"]["where"],
                    pocket=ep["target"]["pocket"], true_mm=truth, belief_mm=mm,
                    handed_mm=[round(1000.0 * float(x), 3) for x in h["belief_offset"]])


def rule_of(cfg) -> dict:
    return {k: getattr(cfg.action, k) for k in ng.GRIP_RULE}


def _stages(outs: dict) -> dict:
    """The row of the stages that ran (v44_chain.chain_row's rules, for any of its stages)."""
    row: dict = {"success": True, "failure": None, "stage": None}
    t = 0.0
    for st, out in outs.items():
        t += float(out["time_s"]) + float(out.get("drive_s") or 0.0)
        row[st] = out
        if not out["success"]:
            row.update(success=False, stage=st, failure=f"{st}:{out.get('failure')}")
            break
    return {**row, "time_s": round(t, 3)}


def _row(r: dict, **more) -> dict:
    """The reader's row: the failure's own name, its stage beside it."""
    fail = r["failure"] if r["stage"] is None else str(r["failure"]).removeprefix(r["stage"] + ":")
    return {**r, "failure": fail, **more}


# --- what a reading runs -------------------------------------------------------------------------
def plan(rd: ng.Reading, arm: str, episodes: list[dict] | None, seed0: int | None = None,
         n: int | None = None) -> list[dict]:
    """The episodes in order: {"i", "ep", "episode_sha"} from the set's `episodes`, or
    {"i", "reset_seed", "present_seed"} from the text's seeds (a rehearsal: `n` from `seed0`)."""
    if rd.set is not None:
        eps = episodes[:rd.n] if n is None else episodes[:n]
        return [{"i": e["i"], "ep": e, "episode_sha": ng.episode_sha(e),
                 **{k: e[k] for k in ("group", "told_mm", "error_mm") if k in e}} for e in eps]
    first, last = rd.seeds(ng.arm_seed(arm)) if seed0 is None else (seed0, seed0 + n - 1)
    if seed0 is None:
        nv_seeds.check(range(first, last + 1), own=(first, last))
    return [{"i": k, "reset_seed": s, **({"present_seed": nv_seeds.present_seed(s)}
                                         if "present" in rd.stages else {})}
            for k, s in enumerate(range(first, last + 1))]


def episode(rd: ng.Reading, rig: Rig, d: dict, k: int) -> dict:
    """One row. `k`: the hand-offs counted before this one (step 5's target)."""
    head = {a: b for a, b in d.items() if a != "ep"}
    if rd.skill == "chain":
        return {**rig.chain_episode(d["ep"]), **head}
    if rd.skill == "place":
        if "ep" in d:
            return {**head, **rig.place_episode(d["ep"]["place"])}
        _, info = rig.lenv.reset(seed=d["reset_seed"])
        ep = {**json.loads(json.dumps(info["episode"])), "noise_seed": d["reset_seed"]}
        return {**head, "episode_sha": ng.episode_sha(ep), **rig.place_episode(ep)}
    if "ep" in d:
        got, _ = rig.presented(d["ep"]["unload"], d["ep"]["present_seed"])
        return {**head, **_row(_stages(got["outs"]), **got["extra"])}
    got, handoff = rig.presented(None, d["present_seed"], d["reset_seed"])
    if rd.kind == "step5" and handoff is not None:
        from polypanda.evaluation.v44_sets import PLACE_TARGETS
        where, pocket = PLACE_TARGETS[k % len(PLACE_TARGETS)]
        ep = rig.lenv.draw_episode(np.random.default_rng([STEP5_TAG, d["reset_seed"]]), where,
                                   pocket)
        out, truth = rig.place({**ep, "noise_seed": d["reset_seed"]}, handoff)
        got["outs"]["place"] = out
        got["extra"] |= {"where": where, "pocket": pocket, "place_start_mm": truth}
    r = {**head, **_row(_stages(got["outs"]), **got["extra"])}
    if rd.kind == "step5":
        r["counted"] = r["stage"] not in ("unload", "present")
    return r


def crashed(rd: ng.Reading, d: dict) -> dict:
    """The row of an episode whose code raised twice: a failure (in step 5, of a hand-off)."""
    r = {**{a: b for a, b in d.items() if a != "ep"}, "success": False, "failure": "crashed",
         "stage": None, "time_s": None}
    if "ep" not in d:
        r["episode_sha"] = None
    return {**r, "counted": True} if rd.kind == "step5" else r


def finished(rd: ng.Reading, rows: list[dict], todo: list[dict], n: int) -> bool:
    """All episodes are done; in step 5, `n` hand-offs were counted, or none is left to try."""
    return len(rows) >= len(todo) or rd.kind == "step5" and sum(r["counted"] for r in rows) >= n


# --- the files -----------------------------------------------------------------------------------
def write_once(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def read_part(path: Path, header: dict) -> list[dict]:
    """The finished rows. ValueError if the part was made with other settings, or its rows are not
    episodes 0, 1, 2, ...; a last line cut off by a crash is dropped from the file."""
    text = path.read_text(encoding="utf-8")
    whole = text[: text.rfind("\n") + 1]
    lines = [json.loads(x) for x in whole.splitlines()]
    if not lines or lines[0] != header:
        raise ValueError(f"{path}: made with other settings, or cut off in its first line")
    if [r["i"] for r in lines[1:]] != list(range(len(lines) - 1)):
        raise ValueError(f"{path}: its rows are not episodes 0 to {len(lines) - 2}")
    if whole != text:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(whole, encoding="utf-8")
        os.replace(tmp, path)
    return lines[1:]


def raised(path: Path, i: int) -> int:
    """How often episode i has raised."""
    return sum(x["i"] == i for x in ng.crash_notes(path))


def note_crash(path: Path, i: int, e: Exception) -> int:
    """How often episode i has raised, this time included."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"i": i, "error": f"{type(e).__name__}: {e}"}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return raised(path, i)


def run_arm(rd: ng.Reading, arm: str, todo: list[dict], header: dict, out_dir: Path, make_rig,
            log=print, outcomes: bool = False) -> list[dict]:
    """The arm's rows, continuing its part file if there is one, and `<arm>.json` when all are
    done. EpisodeCrash: an episode raised for the first time. `log` gets the progress only, unless
    a rehearsal asks for the `outcomes`: a real test's are first seen when it is read."""
    header = json.loads(json.dumps(header))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{arm}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{out_dir / arm}: another process is running it") from None
        part, done = out_dir / f"{arm}.part.jsonl", out_dir / f"{arm}.json"
        if part.exists() and part.stat().st_size:
            rows = read_part(part, header)
        else:
            rows = []
            part.unlink(missing_ok=True)
            write_once(part, json.dumps(header) + "\n")
        if not finished(rd, rows, todo, header["n"]):
            _run(rd, arm, todo, rows, header["n"], part, out_dir / f"{arm}.crashes.jsonl",
                 make_rig, log, outcomes)
        text = json.dumps({"header": header, "rows": rows}, indent=1)
        if done.exists():
            if done.read_text(encoding="utf-8") != text:
                raise ValueError(f"{done}: exists, and is not what its part file holds")
        else:
            tmp = done.with_name(done.name + ".tmp")         # (never a half-written result)
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, done)
    return rows


def _run(rd, arm, todo, rows, n, part, notes, make_rig, log, outcomes) -> None:
    rig, t0 = make_rig(), time.time()
    try:
        with open(part, "a", encoding="utf-8") as f:
            while not finished(rd, rows, todo, n):
                d, bad = todo[len(rows)], False
                try:                                       # (a NaN in a row raises here too)
                    if raised(notes, d["i"]) >= CRASHES:   # (killed before its row was written)
                        raise _Again
                    r = episode(rd, rig, d, sum(bool(x.get("counted")) for x in rows))
                    line = json.dumps(r, default=float, allow_nan=False)
                except Exception as e:
                    if not isinstance(e, _Again) and note_crash(notes, d["i"], e) < CRASHES:
                        raise EpisodeCrash(f"episode {d['i']}: {type(e).__name__}: {e}") from e
                    r, bad = crashed(rd, d), True
                    line = json.dumps(r)
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
                rows.append(json.loads(line))
                told = f"{'ok' if r['success'] else r['stage']} {r['failure'] or ''}"
                log(f"{arm}: {len(rows)} episodes, {time.time() - t0:.0f}s"
                    + (f", {r['i']} {told}" if outcomes else ""))
                if bad:                                    # a fresh env for the episodes after it
                    rig.close()
                    rig = make_rig()
    finally:
        rig.close()
