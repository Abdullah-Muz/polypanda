"""The next version's grip rule (a DRAFT, not approved): UnloadActionConfig.grip_yaw, grip_still,
hold_*, reopen_steps and held_start_height, its counters, and CellUnloadWindowEnv. With every
field at its default the env is the one before the rule, bit for bit. Nothing is trained here."""

import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.control.cell_actors import PolicyUnload
from polypanda.control.speed_limit import SpeedLimitConfig
from polypanda.control.test_cell import TestCellController
from polypanda.environments import cell_unload as after
from polypanda.environments.cell_unload import (
    GRIP_RULE_STATS,
    OBS_DIM,
    OBS_DIM_WINDOW,
    OBS_SCHEMA_WINDOW,
    CellUnloadConfig,
    CellUnloadEnv,
    CellUnloadWindowEnv,
    ScriptedUnloadPolicy,
    UnloadActionConfig,
)
from polypanda.environments.tasks import TASKS
from polypanda.simulation.test_cell import ModuleTruth, TestCell, cell_config, planned_testers

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "d2991a5"                      # the commit the rule was written on
V2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_v2.yaml")      # v4.4's
RULE = dict(grip_low=-0.0022, grip_high=-0.0010, grip_pad=0.001, grip_speed=0.015,
            grip_yaw=float(np.radians(1.5)), grip_still=True, hold_low=-0.0022, hold_high=0.0,
            hold_pad=0.001, hold_yaw=float(np.radians(2.0)), reopen_steps=12,
            held_start_height=-0.0016)
RULED = replace(V2, action=replace(V2.action, **RULE))
GRIP = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
STAY = np.array([0.0, 0.0, 0.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def env():
    """One env for the tests that set the action layer's limits themselves (`limits`)."""
    e = CellUnloadEnv(V2.for_evaluation())
    yield e
    e.close()


def limits(env, **kw) -> None:
    """The action layer as v4.2's window with no rule at all, but for `kw`."""
    base = replace(V2.action.without_grip_rule(), grip_speed=None)
    env.config = replace(V2.for_evaluation(), action=replace(base, **kw))


def over_the_module(env, tester="TA", seed=3) -> None:
    """The open hand at rest at the believed module's centre, at the commanded yaw."""
    env.reset(seed=seed, options={"tester": tester, "start_height": 0.0})


# --- off: as before --------------------------------------------------------------------------
def module_before(tmp_path):
    src = subprocess.run(["git", "show", f"{BEFORE}:src/polypanda/environments/cell_unload.py"],
                         cwd=ROOT, capture_output=True, text=True)
    if src.returncode:
        pytest.skip(f"{BEFORE} is not in this clone")
    path = tmp_path / "cell_unload_before.py"
    path.write_text(src.stdout)
    spec = importlib.util.spec_from_file_location("cell_unload_before", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cell_unload_before"] = mod
    spec.loader.exec_module(mod)
    assert not hasattr(mod.UnloadActionConfig, "grip_rule")      # (the file before the rule)
    return mod


def rollout(mod, cfg_file, evaluated, starts):
    """Fixed actions, the same for every call: from each start, 3 mm down, a grip asked for from
    step 8 on, and small moves after it, 45 steps; then (evaluated) one episode of the scripted
    unload."""
    cfg = mod.CellUnloadConfig.from_yaml(ROOT / "configs" / cfg_file)
    e = mod.CellUnloadEnv(cfg.for_evaluation() if evaluated else cfg)
    log = []

    def step(a):
        obs, rew, term, trunc, info = e.step(a)
        log.append((obs.tobytes(), rew, term, trunc, json.dumps(info, sort_keys=True,
                                                                default=float)))
        return obs, term or trunc
    try:
        for k, (tester, height) in enumerate(starts):
            options = {"tester": tester} | ({} if height is None else {"start_height": height})
            obs, info = e.reset(seed=40 + k, options=options)
            log.append((obs.tobytes(), json.dumps(info, sort_keys=True, default=float)))
            rng = np.random.default_rng(k)
            for t in range(45):
                move = rng.uniform(-0.15, 0.15, 4) if t > 8 else [0.0, 0.0, -0.1 * (t < 3), 0.0]
                a = np.append(move, 1.0 if t >= 8 else 0.0)
                if step(a)[1]:
                    break
            log.append(json.dumps(e.outcome(), sort_keys=True, default=float))
        if evaluated:
            obs, _ = e.reset(seed=60, options={"tester": "TA"})
            act, done = mod.ScriptedUnloadPolicy(e.config), False
            while not done:
                obs, done = step(act(obs))
            assert e.outcome()["success"]
    finally:
        e.close()
    return log


@pytest.mark.parametrize("cfg_file,evaluated,starts", [
    ("cell_unload_v2.yaml", True, [("TB", 0.0), ("TC", None)]),
    ("cell_unload_v2.yaml", False, [("TA", 0.0), ("TC", -0.008), ("TB", 0.02)]),
    ("cell_unload_r3b2.yaml", True, [("TC", 0.0)]),
    ("cell_unload_r3b2.yaml", False, [("TB", -0.004), ("TA", 0.01)]),
])
def test_with_the_defaults_a_fixed_action_rollout_is_as_before_the_rule(tmp_path, cfg_file,
                                                                        evaluated, starts):
    """v4.4's (cell_unload_v2) and v4.2's last (r3b2) unload envs, trained and evaluated: every
    observation, reward, end flag, info (its reward terms and stats) and outcome, bit for bit."""
    before = rollout(module_before(tmp_path), cfg_file, evaluated, starts)
    now = rollout(after, cfg_file, evaluated, starts)
    assert len(before) == len(now) > 45
    assert any(isinstance(x, str) and json.loads(x)["grasps"] for x in now)       # (it gripped)
    for i, (x, y) in enumerate(zip(before, now, strict=True)):
        assert x == y, f"record {i} differs"


def test_every_field_is_off_by_default_and_the_rule_is_kept_for_evaluation():
    for name in ("cell_unload_v1", "cell_unload_r1", "cell_unload_r2p2", "cell_unload_r3b2",
                 "cell_unload_v2"):
        a = CellUnloadConfig.from_yaml(ROOT / "configs" / f"{name}.yaml").action
        assert not a.grip_rule and not a.holds_checked and a.held_start_height == 0.0
        assert a.window_centre is None
    assert RULED.action.grip_rule and RULED.for_evaluation().action == RULED.action
    off = RULED.action.without_grip_rule()
    assert not off.grip_rule and (off.grip_low, off.grip_high, off.grip_pad) == (-0.005, 0.02, None)
    assert off.grip_speed == 0.015                        # the stillness rule stays
    assert off.window_middle == RULED.action.window_middle == pytest.approx(-0.0016)


@pytest.mark.parametrize("bad", [dict(grip_yaw=0.0), dict(hold_pad=-0.001), dict(hold_yaw=0.0),
                                 dict(hold_low=0.0, hold_high=-0.001), dict(reopen_steps=-1)])
def test_senseless_limits_are_refused(bad):
    with pytest.raises(ValueError):
        UnloadActionConfig(**bad)


# --- the start -------------------------------------------------------------------------------
@pytest.mark.parametrize("what", ["height", "pad", "yaw", "speed"])
def test_each_start_limit_takes_a_grip_just_inside_and_refuses_one_just_outside(env, what):
    for inside in (True, False):
        limits(env)
        over_the_module(env)
        env.data.qvel[env.arm.arm_qvel[0]] = 0.01         # (a hand not exactly still)
        e, eps = env.grip_errors(), 1e-7 if inside else -1e-7
        limits(env, **{"height": dict(grip_low=e["height"] - eps, grip_high=0.02,
                                      reopen_steps=1),
                       "pad": dict(grip_pad=abs(e["pad"]) + eps, reopen_steps=1),
                       "yaw": dict(grip_yaw=abs(e["yaw"]) + eps),
                       "speed": dict(grip_speed=env.tcp_speed() + eps, reopen_steps=1)}[what])
        env.stats.update(dict.fromkeys(GRIP_RULE_STATS, 0))      # (as a reset under the rule)
        env.command(GRIP)
        st = env.stats
        assert env.grip_closed is inside and st["grip_closes"] == int(inside)
        assert st["grip_requests"] == 1 and st["first_request_accepted"] == int(inside)
        refused = {k: v for k, v in st.items() if k.startswith("refused_") and v}
        assert refused == ({} if inside or what == "speed" else {f"refused_{what}": 1})
        assert st["grip_blocked"] == int(not inside and what in ("height", "pad"))
        assert st["grip_moving"] == int(not inside and what == "speed")


def test_the_turn_is_measured_the_short_way(env):
    limits(env)
    over_the_module(env)
    e = env.yaw_error()
    assert abs(e) < np.radians(1.0)
    yaw = env.yaw_cmd
    env.yaw_cmd = yaw + 2 * np.pi
    assert env.yaw_error() == pytest.approx(e, abs=1e-9)
    env.yaw_cmd = yaw + np.radians(359.0)                 # one degree the other way
    assert np.degrees(env.yaw_error() - e) == pytest.approx(1.0, abs=1e-6)


def close_with_the_target_ahead(env, still: bool) -> tuple[float, list]:
    """A grip started with the hand target 20 mm over the hand, the action then pushing it on at
    full size: (how far the TCP moved while the fingers closed, mm; the targets)."""
    limits(env, grip_still=still)
    over_the_module(env)
    env.target = env.target + [0.0, 0.0, 0.02]
    tcp = env.data.site_xpos[env.arm.tcp_site]
    start, targets = tcp.copy(), []
    for _ in range(env.ctl.config.grip_steps):
        env.step(np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
        targets.append((env.target.copy(), env.target_yaw))
    return float(np.linalg.norm(tcp - start) * 1000.0), targets


def test_the_hand_is_held_while_the_fingers_close(env):
    moved, targets = close_with_the_target_ahead(env, still=True)
    # (the fingers closing on the module raise the hand by up to about 1 mm even so)
    assert env.held and moved < 1.5
    for t, yaw in targets:                                # (the compliant layer may give a little)
        assert np.linalg.norm(t - targets[0][0]) < 0.002 and abs(yaw - targets[0][1]) < 0.01
    # once held, the hand follows the action again
    before = env.target.copy()
    env.step(np.array([0.0, 0.0, 0.5, 0.0, 1.0]))
    assert env.target[2] - before[2] > 0.003
    moved, _ = close_with_the_target_ahead(env, still=False)
    assert moved > 5.0                                    # without it the hand runs on


# --- before the hold -------------------------------------------------------------------------
@pytest.mark.parametrize("what", ["height", "pad", "yaw"])
def test_a_grip_outside_the_holds_limits_is_let_go_and_the_fingers_reopen(env, what):
    n = env.ctl.config.grip_steps
    bad = {"height": dict(hold_low=0.004), "pad": dict(hold_pad=1e-9),
           "yaw": dict(hold_yaw=1e-9)}[what]
    limits(env, grip_still=True, reopen_steps=5, **bad)
    over_the_module(env)
    paid = 0.0
    for _ in range(n):
        assert not env.line.attached(env.part)
        paid += env.step(GRIP)[4]["reward_terms"]["grasp"]
    st = env.stats
    assert not env.held and not env.line.attached(env.part) and not env.grip_closed
    assert paid == 0.0 and st["grasps"] == 0 and st["missed"] == 0 and env.grip_belief is None
    assert st[f"hold_rejected_{what}"] == 1 and st["grip_closes"] == 1
    assert env.grips[0]["result"] == f"rejected_{what}" and env.grips[0]["hold"] is not None
    # refused for exactly reopen_steps steps, the fingers opening; then taken
    for k in range(5):
        env.step(GRIP)
        assert not env.grip_closed and st["refused_reopening"] == k + 1
    assert env.ctl.finger_gap() > 0.05
    env.step(GRIP)
    assert env.grip_closed and st["grip_closes"] == 2
    out = env.outcome()
    assert json.loads(json.dumps(out))["grips"][0] == env.grips[0]
    assert out["grip_requests"] == 1 + 5 + 1              # (none counted while closing)


def test_a_grip_inside_them_holds_and_records_the_cells_own_belief(env):
    limits(env, grip_still=True, hold_low=-0.005, hold_high=0.005, hold_pad=0.003, hold_yaw=0.05)
    over_the_module(env)
    for _ in range(env.ctl.config.grip_steps):
        env.step(GRIP)
    assert env.held and env.stats["grasps"] == 1
    g = env.grips[0]
    assert g["result"] == "held"
    assert g["hold"]["height_mm"] == pytest.approx(env.grip_belief[2] * 1000.0, abs=1e-4)
    assert g["hold"]["pad_mm"] == pytest.approx(env.grip_belief[0] * 1000.0, abs=1e-4)


# --- the whole rule --------------------------------------------------------------------------
def test_held_training_starts_grip_inside_the_window():
    e = CellUnloadEnv(RULED)
    try:
        for k, tester in enumerate(["TA", "TB", "TC"] * 3):
            e.reset(seed=70 + k, options={"tester": tester, "start_height": -0.006})
            assert e.held and e.stats["held_start_missed"] == 0
            z, x = e.grip_belief[2], e.grip_belief[0]
            assert -0.0022 <= z <= 0.0 and abs(x) <= 0.001
        # limits no start can meet: let go, and counted
        e.config = replace(RULED, action=replace(RULED.action, hold_low=0.004, hold_high=0.005))
        e.reset(seed=70, options={"tester": "TA", "start_height": -0.006})
        assert not e.held and not e.line.attached(e.part) and e.stats["held_start_missed"] == 1
        assert e.ctl.finger_gap() > 0.05
    finally:
        e.close()


@pytest.mark.parametrize("tester", ["TA", "TB", "TC"])
def test_the_speed_matched_script_unloads_under_the_rule(tester):
    e = CellUnloadWindowEnv(RULED.for_evaluation())
    try:
        obs, _ = e.reset(seed=80, options={"tester": tester})
        act, done = e.standin_policy, False
        while not done:
            obs, _, term, trunc, info = e.step(act(obs))
            done = term or trunc
        out = info["outcome"]
        assert out["success"], out
        assert out["first_request_accepted"] == 1 and out["grip_closes"] == 1
        assert [g["result"] for g in out["grips"]] == ["held"]
    finally:
        e.close()


# --- the three inputs ------------------------------------------------------------------------
def test_the_window_env_appends_the_three_errors_and_nothing_else():
    cfg = RULED.for_evaluation()
    plain, window = CellUnloadEnv(cfg), CellUnloadWindowEnv(cfg)
    try:
        assert window.observation_space.shape == (OBS_DIM_WINDOW,) == (OBS_DIM + 3,)
        for height in (0.001, 0.03):
            o1, _ = plain.reset(seed=9, options={"tester": "TB", "start_height": height})
            o2, _ = window.reset(seed=9, options={"tester": "TB", "start_height": height})
            for a in (STAY, np.array([0.3, -0.2, 0.1, 0.2, 0.0])):
                assert o2.dtype == np.float32 and np.array_equal(o1, o2[:OBS_DIM])
                e = window.grip_errors()
                want = [(e["height"] + 0.0016) * 1000.0, e["pad"] * 1000.0, np.degrees(e["yaw"])]
                assert np.allclose(o2[OBS_DIM:], np.clip(want, -5.0, 5.0), atol=1e-5)
                o1, o2 = plain.step(a)[0], window.step(a)[0]
            assert (o2[OBS_DIM] == 5.0) is np.bool_(height == 0.03)
        # with the rule off, the same inputs
        off = replace(cfg, action=cfg.action.without_grip_rule())
        window.config = off
        o3, _ = window.reset(seed=9, options={"tester": "TB", "start_height": 0.001})
        window.config = cfg
        o4, _ = window.reset(seed=9, options={"tester": "TB", "start_height": 0.001})
        assert np.array_equal(o3, o4)
    finally:
        plain.close()
        window.close()


def test_the_window_task_is_registered_and_the_unload_slot_takes_its_runs(tmp_path):
    spec = TASKS["cell_unload_window"]
    assert spec.env_cls is CellUnloadWindowEnv and spec.obs_schema == OBS_SCHEMA_WINDOW
    assert OBS_SCHEMA_WINDOW == "cell-unload-window-v1-63d"
    (tmp_path / "env_config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(
        asdict(RULED)))))
    for task, cls in (("cell_unload_window", CellUnloadWindowEnv), ("cell_unload", CellUnloadEnv)):
        (tmp_path / "config.yaml").write_text(f"task: {task}\n")
        actor = PolicyUnload(f"run:{tmp_path}")
        assert actor.env_cls() is CellUnloadEnv           # (no run read yet: the slot's own)
        assert actor.env_config() == RULED.for_evaluation()
        assert actor.env_cls() is cls
    (tmp_path / "config.yaml").write_text("task: cell_pick\n")
    with pytest.raises(ValueError, match="not the unload skill's"):
        PolicyUnload(f"run:{tmp_path}").env_config()


# --- live, in the test cell ------------------------------------------------------------------
def test_the_rule_and_the_inputs_run_live_in_the_cells_unload_slot():
    """As tests/test_cell_unload.py's live test, the env the window's, the rule on: the scripted
    unload takes the module out of the cell's own nest, its grip inside the limits."""
    cfg = RULED.for_evaluation()
    actor = PolicyUnload("run:scripted_unload", act=ScriptedUnloadPolicy(cfg), config=cfg,
                         env_factory=lambda c, ctl: CellUnloadWindowEnv(c, scene=ctl.cell))
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False,
                                      testers=planned_testers(12.0)))
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=0,
                                 nest_belief="true", sensing="realistic",
                                 speed_limit=SpeedLimitConfig.proposed(), fast_scripts=True,
                                 check_contracts=True, slots={"unload": actor})
        try:
            ctl.run_shift([ModuleTruth("one", True)], seed=0)
        except Exception as exc:  # noqa: BLE001
            if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
                pytest.skip(f"no offscreen renderer: {exc}")
            raise
        u = ctl.records[0].unloads[-1]
        assert u["held"] and u["skill"]["success"] and u["contract"] == {"before": [], "after": []}
        env = actor._env
        assert env.live and env.line is cell and env.observation().shape == (OBS_DIM_WINDOW,)
        assert [g["result"] for g in env.grips] == ["held"]
        assert env.stats["first_request_accepted"] == 1
    finally:
        cell.close()
