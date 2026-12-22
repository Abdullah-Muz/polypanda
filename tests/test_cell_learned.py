"""v4.1 Part III: the learned skills in the test cell (docs/v4_1_targets.md, Part III).

The learned insertion runs in the cell through a live InsertionEnv on the cell's scene
(control/test_cell.PolicyInsertion): these tests check that it is the env exactly (from the same
start, the actor and the env's own episode give the same observations, actions and outcome, with
a stand-in policy and, where the locked runs are present, the locked policy), that it keeps the
slot's contract, and that it works in a shift. Also the learned cell's names and records, and the
door's hand-over measure."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polypanda.control.test_cell import (
    WIDE_START,
    PolicyInsertion,
    TestCellController,
    handover_pose,
    make_insertion,
)
from polypanda.environments.insertion import OBS_SLICES, InsertionConfig, InsertionEnv
from polypanda.evaluation.test_cell import learned_cell, run_shift, skill_record
from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "configs" / "insertion_v2.yaml"
RUN = ROOT / "runs" / "insertion_ppo_r2_seed0"
NOISE = 99                                    # the actor's skill_rng seed in these tests


def standin(obs: np.ndarray) -> np.ndarray:
    """A deterministic stand-in policy that goes through the whole action layer from the obs:
    toward the believed nest's centre and down (the compliant layer, the slow zone, the
    reflex), the release asked for once the module is pressed on (the interlock, then the
    release-and-retract)."""
    tcp, force = obs[OBS_SLICES["tcp"]], obs[OBS_SLICES["force"]]
    a = np.zeros(5)
    a[:2] = np.clip(-tcp[:2] / 0.01, -1.0, 1.0)
    a[2] = -1.0
    a[4] = 1.0 if force[2] > 8.0 else -1.0
    return a


@pytest.fixture(scope="module")
def cfg():
    return InsertionConfig.from_yaml(V2).for_evaluation()


@pytest.fixture(scope="module")
def env(cfg):
    return InsertionEnv(cfg)


def _cell_like(env):
    """The env's own controller standing in for the cell's (after env.setup): the module held
    at the tester's stop in the carry posture, the tester open; the cell's tick a no-op."""
    ctl = env.ctl
    ctl._tick = lambda exclude=None: None
    ctl.skill_rng = np.random.default_rng(NOISE)
    return ctl


def _env_episode(env, ep, act):
    """The env's own episode: (observations, actions, outcome, final qpos)."""
    seed = int(np.random.default_rng(NOISE).integers(2**31))
    obs, _ = env.reset(seed=seed, options={"episode": ep})
    trace, info = [], {}
    while True:
        a = np.array(act(obs), dtype=float)
        trace.append((obs.copy(), a))
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return trace, info.get("outcome") or env.outcome(), env.data.qpos.copy()


def _actor_insertion(env, ep, act, cfg):
    """The same episode set up again (env.setup) and inserted by the cell's actor through a
    live env on the same scene."""
    env.setup(ep)
    ctl = _cell_like(env)
    ctl.beliefs = {ep["tester"]: env.camera_belief(ep)}
    actor = PolicyInsertion("run:standin", act=act, config=cfg)
    actor.trace = []
    rec = actor.insert(ctl, env.part, ep["tester"])
    return actor, rec, env.data.qpos.copy()


def _same(env, ep, act, cfg):
    trace, out, q_env = _env_episode(env, ep, act)
    actor, rec, q_actor = _actor_insertion(env, ep, act, cfg)
    assert len(actor.trace) == len(trace)
    for (o1, a1), (o2, a2) in zip(trace, actor.trace, strict=True):
        assert np.array_equal(o1, o2) and np.array_equal(a1, a2)
    skill = rec["skill"]
    for k in ("success", "failure", "seated", "released", "steps", "time_s"):
        assert skill[k] == out[k], k
    assert abs(skill["peak_force"] - out["peak_force"]) < 0.006     # (each rounded)
    if "released_by_slot" not in rec:               # (else the slot's hand-back moved on)
        assert np.array_equal(q_env, q_actor)       # and the scene ends the same
    return out, rec


@pytest.mark.parametrize("tester", ["TA", "TB", "TC"])
def test_the_actor_is_the_env_from_the_same_start(env, cfg, tester):
    """Through the live env, the cell's actor gives exactly the env's own episode: the same
    observations (the wrist sensor's noise included), actions, outcome and final state."""
    ep = env.draw_episode(np.random.default_rng(7), tester)
    # (the camera's error left out: on the lids the stand-in's straight push then seats,
    # releases and retracts, through every part of the action layer; in the drawer, its nest
    # on the tray, the module's offset in the hand keeps it on the rim to the budget's end)
    ep |= {"camera_xy": [0.0, 0.0], "camera_yaw": 0.0}
    out, rec = _same(env, ep, standin, cfg)
    assert out["steps"] > 20
    if tester != "TB":
        assert out["success"] and "released_by_slot" not in rec


@pytest.mark.skipif(not (RUN / "final_model.zip").exists(), reason="the locked runs are not here")
@pytest.mark.parametrize("tester", ["TA", "TB", "TC"])
def test_the_locked_policy_acts_in_the_cell_as_in_its_env(tester):
    """The locked insertion policy (seed 0, final), with its own env config as evaluated."""
    from polypanda.evaluation.insertion import policy_env_config
    from polypanda.evaluation.policies import load_run_policy
    cfg = policy_env_config(RUN)
    env = InsertionEnv(replace(cfg, pick_pool=str(ROOT / cfg.pick_pool)))
    act = load_run_policy(f"{RUN}@final")
    ep = env.draw_episode(np.random.default_rng(11), tester)
    out, _ = _same(env, ep, act, cfg)
    assert out["success"]


def test_a_module_still_held_is_let_go_and_the_hand_rises_to_the_carry_height(cfg):
    """The slot's contract when the policy never releases (the budget runs out): the actor
    lets go where the module is and the hand comes back to the carry height, empty."""
    env = InsertionEnv(replace(cfg, horizon=30))
    ep = env.draw_episode(np.random.default_rng(3), "TA")
    _, rec, _ = _actor_insertion(env, ep, lambda obs: np.array([0, 0, -1.0, 0, -1.0]),
                                 replace(cfg, horizon=30))
    assert rec["released_by_slot"] and rec["skill"]["failure"] == "not_released"
    assert not env.line.attached(env.part)
    tcp = env.data.site_xpos[env.arm.tcp_site]
    assert tcp[2] >= env.ctl.config.carry_height - 0.01


def test_a_live_env_is_not_reset_and_a_plain_one_does_not_begin_live(env, cfg):
    live = InsertionEnv(cfg, scene=env.line)
    with pytest.raises(ValueError, match="begin_live"):
        live.reset(seed=0)
    with pytest.raises(ValueError, match="live env"):
        env.begin_live(env.part, "TA", None, env.ctl.q_cmd, env.ctl.grip)


def test_the_learned_insertion_by_name_is_the_final_checkpoint():
    ins = make_insertion("run:runs/insertion_ppo_r2_seed1")
    assert isinstance(ins, PolicyInsertion)
    assert ins.spec == "runs/insertion_ppo_r2_seed1@final"
    assert make_insertion("run:x@best").spec == "x@best"


def test_the_learned_cell_names_the_locked_runs():
    cell = learned_cell(2, skills=("door", "insertion"))      # (v4.1's two)
    assert cell == {"door": "run:runs/door_v3_ppo_r3_seed2@final",
                    "insertion": "run:runs/insertion_ppo_r2_seed2@final"}
    with pytest.raises(ValueError):
        learned_cell(3)
    assert skill_record("feel_v2", "door") == {"actor": "feel_v2"}


@pytest.mark.skipif(not (RUN / "final_model.zip").exists(), reason="the locked runs are not here")
def test_a_locked_run_is_recorded_as_its_lock():
    rec = skill_record(learned_cell(0)["insertion"], "insertion")
    assert rec["locked_seed"] == 0 and rec["model_sha256"] == "d9fec7fab3dbe8dc"
    assert skill_record("run:" + str(RUN) + "@best", "insertion")["locked_seed"] is None


def _shift(*args, **kwargs):
    """run_shift, skipped where MuJoCo cannot render offscreen (no OpenGL context, as on CI's
    headless runners): a shift images every module at the scanner and the vision camera (as in
    tests/test_test_cell.py)."""
    try:
        return run_shift(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
            pytest.skip(f"no offscreen renderer: {exc}")
        raise


def test_the_learned_insertion_seats_in_a_shift_and_the_cell_runs_on(cfg):
    """One module through the planned cell with the stand-in policy in the insertion slot
    (the nest's true pose, so the stand-in's straight push seats it): seated at the first try,
    judged by the env (`skill`), tested and sorted."""
    actor = PolicyInsertion("run:standin", act=standin, config=cfg)
    # (a test of 12 s: a shorter one ends, and unlatches the lid, before the door actor has
    # handed back after closing it; tests/test_test_cell.py)
    out = _shift(1, seed=0, truths=[ModuleTruth("one", True)], cycle_s=12.0,
                    nest_belief="true", insertion=actor, dressing=False,
                    testers=planned_testers(12.0))
    ins = out["modules"][0]["inserts"]
    assert ins[0]["seated"] and ins[0]["skill"]["success"]
    assert out["modules"][0]["sorted_to"] == "pass_tray"
    assert out["kpis"]["insertion"]["skill"]["success"] == 1
    assert out["config"]["insertion"] == "run:standin@final"


def test_the_cells_door_handover_is_inside_the_doors_trained_range():
    """The cell's "door_start" hand-over at the lid tester (A) and the drawer tester (B), shut:
    inside the door skill's wide-start range (docs/door_env.md)."""
    cell = TestCell.build(cell_config(dressing=False, testers=planned_testers()))
    try:
        ctl = TestCellController(cell, nest_belief="true")
        ctl.q_cmd = ctl.home.copy()
        ctl.to_carry()
        for name, height in (("TA", 0.10), ("TB", 0.15)):
            ctl.go_to(name)
            ctl.measure(name)
            ctl.lower_to_door_start(name)
            pose = handover_pose(ctl, name)
            assert pose["inside"], pose
            assert abs(pose["height"] - height) < 0.01
            assert WIDE_START["radial"][0] <= pose["radial"] <= WIDE_START["radial"][1]
            ctl.to_carry()
    finally:
        cell.close()
