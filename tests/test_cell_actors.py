"""v4.2's plumbing for learned actors in the test cell (docs/v4_2_actors.md): the slots, the
generic live actor and its stand-ins, the slots' contracts, the lock table and the final-shift
guard, the per-skill records and the shared speed limits.

**Defaults unchanged:** v4.1's shifts reproduce bit for bit. GOLDEN holds the fingerprint of a
whole short scripted shift and of the learned cell's shift as v4.1's code ran them (main at
b451562, before this work): the records' v4.1 fields, the events, door moves, activities and
timeline, and the simulation's final state, exactly."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control.cell_actors import (
    CONTRACTS,
    NEW_SLOTS,
    SKILL_TASKS,
    PolicyPick,
    PolicyPlace,
    PolicyPresent,
    PolicyUnload,
    ScriptedPick,
    ScriptedPlace,
    ScriptedPresent,
    ScriptedUnload,
    ScriptStandInEnv,
    StandInPlace,
    make_slot,
    standin,
)
from polypanda.control.speed_limit import (
    PROPOSED,
    SpeedGovernor,
    SpeedLimitConfig,
    cosine_steps,
)
from polypanda.control.test_cell import PolicyInsertion, TestCellController
from polypanda.evaluation import test_cell as ev
from polypanda.simulation.test_cell import (
    ModuleTruth,
    TestCell,
    cell_config,
    draw_truths,
    planned_testers,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LOCKED_RUNS = all((RUNS / f"{n}_seed0" / "final_model.zip").exists()
                  for n in ("door_v3_ppo_r3", "insertion_ppo_r2"))
EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
                           reason="exact floating point of the project's WSL machine")

# --- v4.1, bit for bit ---------------------------------------------------------------------------
V41_KEYS = ("index", "serial", "good", "electrical_pass", "defect", "electrical_defect",
            "severity", "residue", "scan", "tester", "inserts", "unloads", "test_result",
            "vision", "verdict", "reject_reason", "rework_reason", "sorted_to", "failures",
            "t_taken", "t_test_start", "t_sorted", "judged", "correct")
# (n modules, seed, door, insertion) on the planned testers, tests of 12 s, the bare cell, the
# camera's belief (the default); and each shift's fingerprint at b451562 (scratch ac_fp.py)
CASES = {"scripted": (3, 1, "feel_v2", "search"),
         "learned": (2, 2, "run:runs/door_v3_ppo_r3_seed0@final",
                     "run:runs/insertion_ppo_r2_seed0@final")}
GOLDEN = {"scripted": "d17a497586515088", "learned": "42953f0fe156bb29"}


# what a learned actor adds to an unload's record (beside v4.1's), and the script's pull name
ACTOR_KEYS = ("skill", "contract", "hand_back", "released_by_slot")


def fingerprint(ctl, as_script: bool = False) -> str:
    """A shift's v4.1 content: the records' v4.1 fields, events, door moves, activities and
    timeline, and the final simulation state (qpos, qvel, time) exactly. `as_script`: an
    unload's record read without what a learned actor adds to it (its judgement, the contract
    checks) and with the script's pull name, so a stand-in's shift compares with the script's."""
    h = hashlib.sha256()
    recs = [{k: r.as_dict()[k] for k in V41_KEYS} for r in ctl.records]
    if as_script:
        for r in recs:
            r["unloads"] = [{k: v for k, v in u.items() if k not in ACTOR_KEYS}
                            | {"pull": "script"} for u in r["unloads"]]
    for part in (recs, ctl.events, ctl.door_log, ctl.activities, ctl.timeline):
        h.update(json.dumps(part, sort_keys=True, default=str).encode())
    h.update(np.ascontiguousarray(ctl.d.qpos).tobytes())
    h.update(np.ascontiguousarray(ctl.d.qvel).tobytes())
    h.update(repr(float(ctl.d.time)).encode())
    return h.hexdigest()[:16]


def _run(n, seed, door, insertion, truths=None, as_script=False, **kw):
    """A shift on the planned testers (tests of 12 s, the bare cell) by the controller itself
    (its final state kept for the fingerprint); skipped without an offscreen renderer (a shift
    images every module, as in tests/test_test_cell.py)."""
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False,
                                      testers=planned_testers(12.0)))
    try:
        ctl = TestCellController(cell, door=door, insertion=insertion, seed=seed, **kw)
        ctl.run_shift(truths or draw_truths(n, seed, 0.05, 0.03, 0.04), seed=seed)
        return ctl, fingerprint(ctl, as_script)
    except Exception as exc:  # noqa: BLE001
        if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
            pytest.skip(f"no offscreen renderer: {exc}")
        raise
    finally:
        cell.close()


@EXACT
def test_the_default_scripted_shift_is_v41s_bit_for_bit():
    """A whole short scripted shift (the feel_v2 door, the search insertion, every v4.2 slot at
    its default) is v4.1's exactly; each job is also recorded per slot."""
    ctl, fp = _run(*CASES["scripted"])
    assert fp == GOLDEN["scripted"]
    assert ctl.governor is None and ctl.speed_limit is None
    for r in ctl.records:
        if r.t_taken is not None:
            assert r.picks and r.picks[0]["held"] and r.picks[0]["offset_mm"] < 5.0
        if r.vision is not None:
            assert len(r.presents) == 1 and r.presents[0]["capture_speed"] < 0.5
        if r.sorted_to is not None:
            assert r.places[-1]["ok"] and r.places[-1]["where"] == r.sorted_to


@EXACT
@pytest.mark.skipif(not LOCKED_RUNS, reason="the locked runs are not here")
def test_the_learned_cell_shift_is_v41s_bit_for_bit():
    """The learned cell (seed 0's locked door and insertion, through PolicyInsertion, now a
    LiveActor) is v4.1's exactly."""
    _, fp = _run(*CASES["learned"])
    assert fp == GOLDEN["learned"]


@EXACT
def test_every_new_slot_takes_a_stand_in_learned_actor_and_keeps_its_contract():
    """The four v4.2 slots each filled by their stand-in learned actor (a LiveActor through the
    env-less stand-in env, doing the job at once): the shift is the scripted one bit for bit
    (the plumbing adds nothing: no step, no draw from another stream, no hand-back move), every
    job is judged by its "env" and every slot's contract holds before and after."""
    actors = {s: standin(s) for s in NEW_SLOTS}
    ctl, fp = _run(*CASES["scripted"], check_contracts=True, as_script=True, slots=actors)
    assert fp == GOLDEN["scripted"]
    jobs = {"pick": [j for r in ctl.records for j in r.picks],
            "unload": [j for r in ctl.records for j in r.unloads],
            "present": [j for r in ctl.records for j in r.presents],
            "place": [j for r in ctl.records for j in r.places]}
    for slot, js in jobs.items():
        assert js, slot
        for j in js:
            assert j["skill"]["steps"] == 1 and j["contract"] == {"before": [], "after": []}, (
                slot, j)
            assert "hand_back" not in j and "released_by_slot" not in j
    assert all(j["skill"]["success"] for j in jobs["pick"] + jobs["unload"] + jobs["place"])
    assert {j["pull"] for j in jobs["unload"]} == {"run:standin_unload@final"}


class _NoPlace:
    """A place that never lets go (a learned place whose episode ran out)."""
    name = "no_place"

    def place(self, ctl, part, target):
        return {}


def test_a_stand_in_that_waits_lets_the_cell_run_on_and_the_hand_back_keeps_the_contract():
    """A stand-in pick that waits 3 control steps before the job (the cell ticks on meanwhile)
    and a learned place that never lets go: the slot's hand-back lets the module go and the
    contract holds after it; the cell carries on to the end of the shift."""
    place = StandInPlace()
    place._env_factory = lambda config, ctl: ScriptStandInEnv("place", ctl, script=_NoPlace())
    ctl, _ = _run(1, 0, "feel_v2", "search", truths=[ModuleTruth("one", True)],
                  nest_belief="true", slots={"pick": standin("pick", wait=3), "place": place},
                  check_contracts=True)
    rec = ctl.records[0]
    pick = rec.picks[0]
    assert pick["skill"]["steps"] == 4 and pick["skill"]["success"] and pick["held"]
    assert pick["skill"]["time_s"] >= 3 * ctl.dt - 1e-9
    assert pick["contract"] == {"before": [], "after": []}
    pl = rec.places[0]
    assert pl["released_by_slot"] and not pl["skill"]["success"]
    assert pl["contract"]["after"] == []
    assert rec.t_sorted is not None                    # judged by the cell, the shift ran on


# --- the slots by name ---------------------------------------------------------------------------
def test_the_new_slots_default_to_todays_scripts_and_take_runs():
    for slot, cls in (("pick", ScriptedPick), ("present", ScriptedPresent),
                      ("place", ScriptedPlace), ("unload", ScriptedUnload)):
        assert isinstance(make_slot(slot), cls) and make_slot(slot, "script").name == "script"
    assert make_slot("unload", "compliant").pull == "compliant"
    for slot, cls in (("pick", PolicyPick), ("unload", PolicyUnload),
                      ("present", PolicyPresent), ("place", PolicyPlace)):
        actor = make_slot(slot, "run:runs/x")
        assert isinstance(actor, cls) and actor.spec == "runs/x@final" and actor.skill == slot
        assert make_slot(slot, "run:runs/x@best").spec == "runs/x@best"
        from polypanda.environments.tasks import TASKS
        if actor.task in TASKS:                        # (built: its env, e.g. the place's)
            assert actor.env_cls() is TASKS[actor.task].env_cls
        else:
            with pytest.raises(NotImplementedError, match="not built yet"):
                actor.env_cls()                        # (until the skill's env exists)
    custom = ScriptedPick()
    assert make_slot("pick", custom) is custom
    with pytest.raises(ValueError):
        make_slot("pick", "bogus")
    with pytest.raises(ValueError):
        make_slot("door", "script")
    assert PolicyInsertion("run:runs/insertion_ppo_r2_seed1").spec == (
        "runs/insertion_ppo_r2_seed1@final")
    assert set(CONTRACTS) == set(NEW_SLOTS) == set(SKILL_TASKS)


def test_the_controller_takes_every_slot_and_gives_each_skill_its_own_stream():
    cell = TestCell.build(cell_config(dressing=False, testers=planned_testers()))
    try:
        ctl = TestCellController(cell, slots={"unload": "run:runs/u", "pick": "run:runs/p",
                                              "present": "run:runs/s", "place": "run:runs/q"})
        assert ctl.pull == "script" and ctl.unloader.name == "run:runs/u@final"
        assert [ctl.slot_actor(s).skill for s in NEW_SLOTS] == list(NEW_SLOTS)
        assert ctl.skill_stream("insertion") is ctl.skill_rng
        draws = {s: ctl.skill_stream(s).integers(2**31) for s in NEW_SLOTS}
        assert len(set(draws.values())) == 4
        assert ctl.skill_stream("pick") is ctl.skill_stream("pick")
        assert TestCellController(cell, unload="compliant").unloader.name == "compliant"
        with pytest.raises(ValueError):
            TestCellController(cell, unload="yank")
        with pytest.raises(ValueError):
            TestCellController(cell, slots={"door": "feel_v2"})
    finally:
        cell.close()


# --- the equivalence pattern, per skill -----------------------------------------------------------
def _cell_like(env, noise: int = 99):
    """The env's own controller standing in for the cell's (after env.setup), as
    tests/test_cell_learned.py does: the cell's tick a no-op, the skill stream seeded."""
    ctl = env.ctl
    ctl._tick = lambda exclude=None: None
    ctl.skill_rng = np.random.default_rng(noise)
    return ctl


# How each skill's actor is called from an episode's start (env.setup(ep) done): the hand-over
# the cell gives it (its slot's contract). The new skills' envs are not built yet: each case
# runs as soon as its task (SKILL_TASKS) is in environments/tasks.TASKS, with an env providing
# draw_episode, reset(options={"episode": ep}), setup(ep), the live start (begin_live) and
# `part` (control/cell_actors.LiveEnv; docs/v4_2_actors.md).
def _insert(actor, ctl, env, ep):
    ctl.beliefs = {ep["tester"]: env.camera_belief(ep)}
    return actor.insert(ctl, env.part, ep["tester"])


def _pick(actor, ctl, env, ep):
    # the cell's camera estimate of the module on the belt (its realistic sensing's `seen`) is
    # the episode's, as _insert hands over the episode's camera belief of the nest
    ctl.seen = lambda part: env.belt_estimate(ep)
    return actor.pick(ctl, env.part, None if ep.get("unreadable") else ep.get("tester"))


def _unload(actor, ctl, env, ep):
    # the cell's camera belief of the tester, and its camera estimate of the module in the nest
    # (the realistic sensing's `seen`, which the cell hands to the unload slot) is the episode's
    ctl.beliefs = {ep["tester"]: env.camera_belief(ep)}
    return actor.unload(ctl, env.part, ep["tester"], seen=env.module_estimate(ep))


def _present(actor, ctl, env, ep):
    return actor.present(ctl, env.part)


def _place(actor, ctl, env, ep):
    return actor.place(ctl, env.part, ep["target"])


SKILLS = {"insertion": ("insertion", PolicyInsertion, _insert),
          **{s: (SKILL_TASKS[s], cls, call) for s, cls, call in (
              ("pick", PolicyPick, _pick), ("unload", PolicyUnload, _unload),
              ("present", PolicyPresent, _present), ("place", PolicyPlace, _place))}}


def _standin_policy(env):
    """A deterministic policy from the obs: a skill env provides its own (`standin_policy`); the
    insertion's is tests/test_cell_learned.py's (toward the believed nest and down, the release
    once pressed on: through the whole action layer)."""
    if hasattr(env, "standin_policy"):
        return env.standin_policy
    from polypanda.environments.insertion import OBS_SLICES

    def act(obs):
        tcp, force = obs[OBS_SLICES["tcp"]], obs[OBS_SLICES["force"]]
        a = np.zeros(5)
        a[:2] = np.clip(-tcp[:2] / 0.01, -1.0, 1.0)
        a[2] = -1.0
        a[4] = 1.0 if force[2] > 8.0 else -1.0
        return a

    return act


@pytest.mark.parametrize("skill", list(SKILLS))
def test_a_skills_actor_through_its_live_env_is_its_envs_episode(skill):
    """The equivalence pattern for every learned skill: from the same start, the actor in its
    slot (through a live env on the same scene, the env's controller standing in for the cell's)
    and the env's own episode give the same observations, actions and outcome."""
    from polypanda.environments.tasks import TASKS
    task, cls, call = SKILLS[skill]
    if task not in TASKS:
        pytest.skip(f"the {skill} skill's environment ({task}) is not built yet")
    spec = TASKS[task]
    cfg = spec.config_cls.from_yaml(ROOT / "configs" / "insertion_v2.yaml").for_evaluation() \
        if skill == "insertion" else spec.config_cls().for_evaluation()
    env = spec.env_cls(cfg)
    act = _standin_policy(env)
    ep = env.draw_episode(np.random.default_rng(7), *(("TA",) if skill == "insertion" else ()))
    if skill == "insertion":
        ep |= {"camera_xy": [0.0, 0.0], "camera_yaw": 0.0}
    seed = int(np.random.default_rng(99).integers(2**31))
    obs, _ = env.reset(seed=seed, options={"episode": ep})
    trace, info = [], {}
    while True:
        a = np.array(act(obs), dtype=float)
        trace.append((obs.copy(), a))
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    out = info.get("outcome") or env.outcome()
    env.setup(ep)
    ctl = _cell_like(env)
    actor = cls(f"run:standin_{skill}", act=act, config=cfg)
    actor.trace = []
    rec = call(actor, ctl, env, ep)
    assert len(actor.trace) == len(trace)
    for (o1, a1), (o2, a2) in zip(trace, actor.trace, strict=True):
        assert np.array_equal(o1, o2) and np.array_equal(a1, a2)
    for k in ("success", "failure", "steps", "time_s"):
        assert rec["skill"][k] == out[k], k


# --- per-skill records ----------------------------------------------------------------------------
def test_skill_kpis_compare_cells_skill_by_skill():
    mods = [{"picks": [{"held": True, "s": 3.0, "offset_mm": 0.4},
                       {"held": False, "s": 2.0, "offset_mm": None}],
             "inserts": [{"seated": True, "s": 5.0, "peak_force": 12.0,
                          "skill": {"success": True, "failure": None}}],
             "unloads": [{"held": True, "s": 4.0, "peak_force": 9.1}],
             "presents": [{"label_seen": True, "s": 1.5, "capture_speed": 0.003}],
             "places": [{"ok": False, "s": 2.5}]}]
    doors = [{"ok": True, "s": 6.0, "peak_force": 20.0}, {"ok": False, "s": 7.0}]
    k = ev.skill_kpis(mods, doors)
    assert k["pick"]["offset_mm_max"] == 0.4 and k["pick"]["ok"] == 1
    assert k["pick"]["n"] == 2 and k["pick"]["ok_rate"] == 0.5 and k["pick"]["total_s"] == 5.0
    assert k["insertion"]["skill"] == {"success": 1, "failures": {}}
    assert k["unload"]["peak_force_max"] == 9.1 and k["door"]["peak_force_max"] == 20.0
    assert k["present"]["capture_speed_max"] == 0.003 and k["place"]["ok"] == 0
    assert k["door"]["ok_rate"] == 0.5


# --- locks and the final-shift guard -------------------------------------------------------------
def test_the_lock_table_is_the_v41_locks():
    """configs/cell_locks.yaml holds the two v4.1 locks as docs/v4_1_targets.md recorded them."""
    doc = (ROOT / "docs/v4_1_targets.md").read_text()
    for slot, heading in (("insertion", "### The insertion lock"),
                          ("door", "### The door lock")):
        section = doc.split(heading)[1].split("\n### ")[0]
        assert set(ev.LOCKED[slot]) == {0, 1, 2}
        for seed, (model, norm) in ev.LOCKED[slot].items():
            assert f"seed {seed} `{model}` / `{norm}`" in section
    assert ev.LEARNED_DOOR == "runs/door_v3_ppo_r3_seed{seed}@final"
    assert ev.LEARNED_INSERTION == "runs/insertion_ppo_r2_seed{seed}@final"


def test_the_place_lock_is_the_one_docs_v4_2_targets_recorded():
    """configs/cell_locks.yaml's place entry is the place lock of docs/v4_2_targets.md: the run,
    and each seed's model and normalization sha256 prefixes as the lock wrote them."""
    doc = (ROOT / "docs/v4_2_targets.md").read_text()
    section = doc.split("#### The place lock")[1].split("\n#### ")[0]
    assert ev.LOCK_TABLE["place"]["run"] == "runs/cell_place_r2_seed{seed}@final"
    assert "`runs/cell_place_r2_seed{0,1,2}/final_model.zip`" in section
    assert set(ev.LOCKED["place"]) == {0, 1, 2}
    for seed, (model, norm) in ev.LOCKED["place"].items():
        assert f"seed {seed} `{model}` / `{norm}`" in section


def test_the_pick_lock_is_the_one_docs_v4_2_targets_recorded():
    """configs/cell_locks.yaml's pick entry is the pick lock of docs/v4_2_targets.md: the run,
    and each seed's model and normalization sha256 prefixes as the lock wrote them."""
    doc = (ROOT / "docs/v4_2_targets.md").read_text()
    section = doc.split("#### The pick lock")[1].split("\n#### ")[0].split("\n### ")[0]
    assert ev.LOCK_TABLE["pick"]["run"] == "runs/cell_pick_r3_seed{seed}@final"
    assert "`runs/cell_pick_r3_seed{0,1,2}/final_model.zip`" in section
    assert set(ev.LOCKED["pick"]) == {0, 1, 2}
    for seed, (model, norm) in ev.LOCKED["pick"].items():
        assert f"seed {seed} `{model}` / `{norm}`" in section


def test_the_unload_lock_is_the_one_docs_v4_2_targets_recorded():
    """configs/cell_locks.yaml's unload entry is the unload lock of docs/v4_2_targets.md: the
    run, and each seed's model and normalization sha256 prefixes as the lock wrote them.
    (Prepared before the lock: the heading and the line format follow the place's and the pick's
    locks; adjust them to the lock's text as committed, never the other way round.)"""
    doc = (ROOT / "docs/v4_2_targets.md").read_text()
    section = doc.split("#### The unload lock")[1].split("\n#### ")[0].split("\n### ")[0]
    run = ev.LOCK_TABLE["unload"]["run"]
    assert run.startswith("runs/cell_unload_r3") and run.endswith("_seed{seed}@final")
    assert set(ev.LOCKED["unload"]) == {0, 1, 2}
    for seed, (model, norm) in ev.LOCKED["unload"].items():
        assert model in section and norm in section, seed


def test_the_learned_cell_takes_a_seed_a_seed_per_skill_and_leave_one_out():
    # (the place joined the lock table, 2026-12-04, the pick, 2026-12-08, and the unload (round
    # 3): a seed's learned cell now includes all three; the presentation has no lock, its
    # learned version stopped)
    unload = "run:" + ev.LOCK_TABLE["unload"]["run"]
    assert ev.learned_cell(1) == {"door": "run:runs/door_v3_ppo_r3_seed1@final",
                                  "insertion": "run:runs/insertion_ppo_r2_seed1@final",
                                  "place": "run:runs/cell_place_r2_seed1@final",
                                  "pick": "run:runs/cell_pick_r3_seed1@final",
                                  "unload": unload.format(seed=1)}
    assert ev.learned_cell(seeds={"door": 0, "insertion": 2}) == {
        "door": "run:runs/door_v3_ppo_r3_seed0@final",
        "insertion": "run:runs/insertion_ppo_r2_seed2@final"}
    assert ev.learned_cell(0, script=("insertion",)) == {
        "door": "run:runs/door_v3_ppo_r3_seed0@final", "insertion": "search",
        "place": "run:runs/cell_place_r2_seed0@final",
        "pick": "run:runs/cell_pick_r3_seed0@final", "unload": unload.format(seed=0)}
    assert ev.learned_cell(0, script=("place",))["place"] == "script"
    assert ev.learned_cell(0, script=("pick",))["pick"] == "script"
    assert ev.learned_cell(0, script=("unload",))["unload"] == "script"
    assert ev.learned_cell(0, skills=("door",)) == {"door": "run:runs/door_v3_ppo_r3_seed0@final"}
    with pytest.raises(ValueError):
        ev.learned_cell(0, skills=("present",))        # (no lock for the presentation)
    with pytest.raises(ValueError):
        ev.learned_cell(3)
    with pytest.raises(ValueError):
        ev.learned_cell(0, script=("present",))
    assert ev.parse_learned("2") == {"door": 2, "insertion": 2, "place": 2, "pick": 2,
                                     "unload": 2}
    assert ev.parse_learned("door=1,insertion=0") == {"door": 1, "insertion": 0}
    assert ev.parse_learned("place=0,pick=1") == {"place": 0, "pick": 1}
    with pytest.raises(ValueError):
        ev.parse_learned("door=0,present=0")


def _fake_run(path: Path, seed: bytes) -> tuple[str, str]:
    path.mkdir(parents=True)
    (path / "final_model.zip").write_bytes(b"model" + seed)
    (path / "final_vecnormalize.pkl").write_bytes(b"norm" + seed)
    return (hashlib.sha256(b"model" + seed).hexdigest()[:16],
            hashlib.sha256(b"norm" + seed).hexdigest()[:16])


def test_any_learned_slot_is_checked_against_its_locks_hashes(tmp_path, monkeypatch):
    """The lock check is the table's, for any slot: a run whose sha256 prefixes are its skill's
    lock for a seed is that lock; any other checkpoint, or a skill with no lock, is refused."""
    locked = _fake_run(tmp_path / "place_seed5", b"5")
    _fake_run(tmp_path / "place_other", b"x")
    monkeypatch.setitem(ev.LOCKED, "place", {5: locked})
    monkeypatch.setitem(ev.LOCK_TABLE, "place", {"run": str(tmp_path / "place_seed{seed}@final"),
                                                 "doc": None, "seeds": {5: locked}})
    good = ev.skill_record(f"run:{tmp_path / 'place_seed5'}@final", "place")
    bad = ev.skill_record(f"run:{tmp_path / 'place_other'}@final", "place")
    assert good["locked_seed"] == 5 and bad["locked_seed"] is None
    assert ev.lock_problems({"place": good, "door": {"actor": "feel_v2"}}) == []
    assert ev.lock_problems({"place": bad}) == [
        f"the place run run:{tmp_path / 'place_other'}@final is not its lock's checkpoint"]
    present = ev.skill_record(f"run:{tmp_path / 'place_seed5'}@final", "present")
    assert "no lock" in ev.lock_problems({"present": present})[0]   # (the presentation: never)
    assert ev.learned_cell(seeds={"place": 5}) == {
        "place": f"run:{tmp_path / 'place_seed5'}@final"}


def test_the_final_shift_guard_refuses_a_learned_slot_that_is_not_its_lock(tmp_path, monkeypatch):
    """scripts/run_test_cell.py --final-shift checks every learned slot (here the place) against
    the lock table before anything runs."""
    _fake_run(tmp_path / "place_x", b"x")
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_test_cell
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))
    monkeypatch.setattr(sys, "argv", ["run_test_cell.py", "--seeds", "1001", "--final-shift",
                                      "--place", f"run:{tmp_path / 'place_x'}",
                                      "--out", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit):
        run_test_cell.main()
    assert not (tmp_path / "out.json").exists()


# --- the speed limits -----------------------------------------------------------------------------
def test_a_cosine_profile_of_cosine_steps_keeps_the_limits():
    dt = 0.05
    for dist, v, a in ((0.3, 0.5, 2.0), (0.01, 0.5, 2.0), (1.2, 0.8, 1.0), (0.05, 0.1, None)):
        n = cosine_steps(dist, v, a, dt)
        x = dist * (1 - np.cos(np.pi * np.arange(n + 1) / n)) / 2
        vel = np.diff(x) / dt
        assert vel.max() <= v + 1e-9
        if a is not None:
            assert np.abs(np.diff(np.concatenate([[0.0], vel, [0.0]]))).max() / dt <= a + 1e-9
        assert cosine_steps(dist, v, a, dt) == n and n >= 1
    assert cosine_steps(0.0, 0.5, 2.0, dt) == 0
    with pytest.raises(ValueError):
        SpeedLimitConfig(hand_speed=0.0)
    assert not SpeedLimitConfig().on and SpeedLimitConfig.proposed().on
    assert SpeedLimitConfig.proposed() == SpeedLimitConfig(**PROPOSED)


class _FK:
    """Forward kinematics where the hand is the first three joints (m)."""

    @staticmethod
    def forward(q):
        return np.asarray(q, dtype=float)[:3].copy(), np.eye(3)


def test_the_governor_holds_the_hands_speed_and_acceleration():
    """A command that jumps 0.3 m at once, then a reversal: the applied command moves at most
    hand_speed and changes its velocity by at most hand_accel; it reaches the target, and the
    actor's own command is untouched."""
    lim = SpeedLimitConfig(hand_speed=0.5, hand_accel=2.0)
    gov, dt = SpeedGovernor(lim, _FK(), 0.05), 0.05
    q = np.zeros(7)
    assert np.array_equal(gov(q), q)                   # (the first command, as it is)
    target = np.array([0.3, 0.0, 0.0, 0, 0, 0, 0.7])
    applied, prev, v_prev = [], np.zeros(3), np.zeros(3)
    for k in range(60):
        cmd = target if k < 40 else np.zeros(7)
        out = gov(cmd)
        assert cmd is not out
        v = (out[:3] - prev) / dt
        assert np.linalg.norm(v) <= 0.5 + 1e-9
        assert np.linalg.norm(v - v_prev) / dt <= 2.0 + 1e-6 or np.allclose(out[:3], cmd[:3])
        prev, v_prev = out[:3], v
        applied.append(out.copy())
    assert np.allclose(applied[39], target) and gov.engaged > 0
    assert gov.stats()["peak_speed"] <= 0.5


@EXACT
def test_the_speed_limit_binds_every_actor_in_a_shift():
    """One module through the planned cell (the feel_v2 door's env, the search insertion, the
    scripts) under the proposed limits: the governor lets no commanded hand speed over the limit
    through, the image is taken with the hand slower than the capture limit, and the module is
    tested and sorted. Off (the default) the controller has no governor."""
    lim = SpeedLimitConfig.proposed()
    ctl, _ = _run(1, 0, "feel_v2", "search", truths=[ModuleTruth("one", True)],
                  nest_belief="true", speed_limit=lim)
    st = ctl.governor.stats()
    assert st["peak_speed"] <= lim.hand_speed + 1e-6, st
    rec = ctl.records[0]
    assert rec.sorted_to == "pass_tray", rec
    assert rec.presents[0]["capture_speed"] <= lim.capture_speed + 1e-9
    assert "capture_wait_s" in rec.presents[0]
