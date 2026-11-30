"""v4.2's speed-matched scripts (control/fast_scripts.py, docs/v4_2_fair_baselines.md) and v4.3's
shortest-visit-first scheduler in the cell (TestCellController(scheduler="svf")).

**Defaults unchanged:** both are options, off by default. GOLDEN holds the fingerprints of the
phase-1 fair cell's runs as main ran them before this work (9566a40, scratch fs_golden.py): a
2-module shift with every phase-1 option on (the speed limits, realistic sensing, the compliant
unload, the fair place with the tray camera's check, real 1 mm pockets, the stiffer grasp), the
pick env's scripted pick and the cell's pick_for, and the place env's fair script on a PASS
pocket, a REWORK pocket and the bin: records, logs and the final simulation state, exactly."""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from polypanda.control.fast_scripts import FastScripts, fast_scripts_of, profile
from polypanda.control.scripted_cell import ScriptedCell
from polypanda.control.speed_limit import SpeedLimitConfig, fastest_fractions
from polypanda.control.test_cell import ModuleRecord, TestCellController
from polypanda.control.tray_place import TrayPlaceConfig, fast_place_config
from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv, ScriptedPickPolicy
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv
from polypanda.evaluation.cell_pick import baseline_episode, run_actor, run_cell_script
from polypanda.evaluation.cell_place import FAIR, run_script
from polypanda.scheduling.timing import Timing
from polypanda.simulation.machine import DONE, EMPTY, RUNNING
from polypanda.simulation.test_cell import (
    ModuleTruth,
    TestCell,
    cell_config,
    draw_truths,
    planned_testers,
)
from polypanda.simulation.workcell import _yaw_quat

ROOT = Path(__file__).resolve().parents[1]
LIMIT = SpeedLimitConfig.proposed()
EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
                           reason="exact floating point of the project's WSL machine")
GOLDEN = {"fair_shift": "ee91b647b9bbdbc9", "pick_env": "45701577cd80ca5f",
          "place_env": "816861c6f65d3357"}
TIMING = ROOT / "results/v4/v43_headroom/timing_scripted.json"


# --- the defaults, bit for bit ----------------------------------------------------------------
def _h(*parts, d=None) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    if d is not None:
        h.update(np.ascontiguousarray(d.qpos).tobytes())
        h.update(np.ascontiguousarray(d.qvel).tobytes())
        h.update(repr(float(d.time)).encode())
    return h.hexdigest()[:16]


def test_the_options_are_off_by_default():
    assert ScriptedCell.fast is None
    assert TestCellController.scheduler == "lw"
    assert CellPickConfig().fast_scripts is False
    assert CellPlaceConfig().fast_scripts is False
    assert fast_scripts_of(None) is None and fast_scripts_of(False) is None
    assert fast_scripts_of(True) == FastScripts()
    assert fast_place_config(object(), FAIR) is FAIR      # (no `fast`: the config as it is)


@EXACT
def test_the_pick_envs_default_runs_are_mains_bit_for_bit():
    cfg = CellPickConfig()
    env = CellPickEnv(cfg)
    ep = baseline_episode(env, 3)
    a = run_actor(env, ep, ScriptedPickPolicy(cfg), seed=3)
    qa = env.data.qpos.copy()
    c = run_cell_script(env, ep)
    assert _h(a, qa.tolist(), c, d=env.data) == GOLDEN["pick_env"]


@EXACT
def test_the_place_envs_fair_script_is_mains_bit_for_bit():
    """(With the seat check as main had it, without the height reading of 2026-11-30, and the
    outcome read without the camera's call it added: the rest is main's exactly.)"""
    env = CellPlaceEnv(CellPlaceConfig().for_evaluation())
    outs = []
    try:
        for seed, where, pocket in ((7, "pass_tray", 5), (8, "rework_tray", 2),
                                    (9, "fail_bin", None)):
            ep = env.draw_episode(np.random.default_rng(seed), where, pocket)
            env.reset(seed=seed, options={"episode": ep})
            out = run_script(env, replace(FAIR, seat_height=False))
            assert out.pop("camera")["seated"] == out["seated"]
            outs.append(out)
            outs.append(env.data.qpos.tolist())
        assert _h(outs, d=env.data) == GOLDEN["place_env"]
    finally:
        env.line.close()


@EXACT
def test_the_phase_1_fair_cells_shift_is_mains_bit_for_bit():
    """Every phase-1 option on (with the speed limits), the speed-matched scripts and svf off:
    the shift is main's exactly (records, logs, final state)."""
    cell = TestCell.build(cell_config(cycle_s=12.0, dressing=False, testers=planned_testers(12.0),
                                      tray_walls=True, grasp_torquescale=5.0))
    try:
        ctl = TestCellController(cell, door="feel_v2", insertion="search", seed=1,
                                 unload="compliant", sensing="realistic",
                                 place=TrayPlaceConfig(guarded=True, retries=2,
                                                       seat_check="camera",
                                                       seat_height=False),
                                 speed_limit=LIMIT)
        ctl.run_shift(draw_truths(2, 1, 0.05, 0.03, 0.04), seed=1)
    except Exception as exc:  # noqa: BLE001
        if "renderer" in repr(exc).lower() or "gl" in repr(exc).lower():
            pytest.skip(f"no offscreen renderer: {exc}")
        raise
    finally:
        cell.close()
    recs = [r.as_dict() for r in ctl.records]
    assert _h(recs, ctl.events, ctl.door_log, ctl.activities, ctl.timeline,
              d=ctl.d) == GOLDEN["fair_shift"]


# --- the option -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cell():
    c = TestCell.build(cell_config(dressing=False, testers=planned_testers(), tray_walls=True,
                                   grasp_torquescale=5.0))
    yield c
    c.close()


def test_the_speed_matched_scripts_need_the_speed_limits(cell):
    with pytest.raises(ValueError, match="speed limits"):
        TestCellController(cell, fast_scripts=True)
    with pytest.raises(ValueError, match="speed limits"):
        TestCellController(cell, fast_scripts=True, speed_limit=SpeedLimitConfig())
    ctl = TestCellController(cell, fast_scripts=True, speed_limit=LIMIT)
    assert ctl.fast == FastScripts()
    ctl = TestCellController(cell, fast_scripts={"pick": 0.5}, speed_limit=LIMIT)
    assert ctl.fast.pick == 0.5 and ctl.fast.place == FastScripts().place
    with pytest.raises(ValueError):
        FastScripts(pick=1.5)
    with pytest.raises(ValueError, match="speed limits"):
        CellPickEnv(CellPickConfig(fast_scripts=True, speed_limit=None))


def _speeds(fr, length, dt=0.05):
    s = np.concatenate([[0.0], fr])
    v = np.diff(s) * length / dt
    return v, np.diff(np.concatenate([[0.0], v, [0.0]])) / dt


def test_the_fastest_profile_keeps_the_limits_and_beats_the_cosine():
    """A vertical move from the carry height down to a nest: every step that ends in the reach
    zone (as the governor reads it) at most the share of 0.20 m/s, any at most 0.65 m/s, the
    acceleration at most the share of 3 m/s^2; it ends at the goal, and it is far quicker than the
    scripts' own cosine at 0.1 m/s (and than a cosine at the limit)."""
    fast = FastScripts()
    f = fast.pick
    z0, z1 = 0.32, 0.03
    fr = profile(LIMIT, fast, "pick", 0.05, hand=z0 - z1, z0=z0, z1=z1)
    assert fr[-1] == 1.0 and all(b >= a for a, b in zip(fr, fr[1:], strict=False))
    v, acc = _speeds(fr, z0 - z1)
    z = z0 - np.asarray(fr) * (z0 - z1)
    low = z < LIMIT.reach_height              # (a step ending in the reach zone, as the governor)
    assert v[low].max() <= f * 0.2 + 1e-9
    assert v.max() <= f * 0.65 + 1e-9
    assert np.abs(acc).max() <= f * 3.0 + 1e-6
    today = max(5, int((z0 - z1) / 0.1 / 0.05))          # the cell's vertical, 0.1 m/s average
    assert len(fr) < 0.65 * today
    from polypanda.control.speed_limit import cosine_steps
    assert len(fr) < cosine_steps(z0 - z1, 0.2, 3.0, 0.05)
    # a joint move: the joints' speed and acceleration at the share of 1.6 rad/s, 7.5 rad/s^2
    fr = profile(LIMIT, fast, "pick", 0.05, hand=0.0, joints=np.pi)
    w, dw = _speeds(fr, np.pi)
    assert w.max() <= f * 1.6 + 1e-9 and np.abs(dw).max() <= f * 7.5 + 1e-6
    # a cap of the profile's own (an env's action layer)
    fr = fastest_fractions(lambda s: 2.0, 50.0, 0.05)
    assert np.diff(np.concatenate([[0.0], fr])).max() <= 2.0 * 0.05 + 1e-9


def test_moves_are_speed_matched_only_inside_one_of_the_four_jobs(cell):
    ctl = TestCellController(cell, fast_scripts=True, speed_limit=LIMIT)
    assert ctl._fast_profile(hand=0.1, z0=0.3, z1=0.2) is None        # (outside: as before)
    with ctl.moving("unload"):
        assert ctl._fast_job == "unload"
        with ctl.moving("pick"):                                     # (the outer job is kept)
            assert ctl._fast_job == "unload"
        assert ctl._fast_profile(hand=0.1, z0=0.3, z1=0.2) is not None
    assert ctl._fast_job is None
    plain = TestCellController(cell, speed_limit=LIMIT)
    with plain.moving("pick"):
        assert plain._fast_job is None and plain._fast_profile(hand=0.1) is None


def _seated(cell, name: str, **kw):
    """tests/test_extraction.py's seated module at tester `name` (open), the controller at its
    stop in the carry posture; `kw`: the controller's options."""
    m, d = cell.model, cell.data
    ctl = TestCellController(cell, nest_belief="true", unload="compliant", **kw)
    cell.reset_shift([])
    cell.body_module[0] = 0
    ctl.records = [ModuleRecord.of(0, ModuleTruth("m0", True))]
    mach = cell.machines[name]
    if ctl.governor is not None:
        ctl.governor.reset(ctl.home)
    ctl.q_cmd = ctl.home.copy()
    ctl.to_carry()
    ctl.go_to(name)
    if mach.cfg.kind == "pneumatic":
        assert mach.request_open() and ctl.step_until(lambda: ctl.opened(name), 6.0)
    else:
        d.qpos[mach.door_qpos] = mach.cfg.travel
        mujoco.mj_forward(m, d)
        if mach.cfg.kind == "drawer":
            assert mach.index_open()
    ctl.measure(name)
    part = cell.cubes[0]
    p = mach.pocket_xyz()
    R = d.xmat[mach.nest_body].reshape(3, 3)
    yaw = np.arctan2(R[1, 0], R[0, 0]) + mach.cfg.key_yaw
    off = R[:2, :2] @ np.asarray((0.8, -0.8)) * mach.cfg.clearance
    d.qpos[part.qpos:part.qpos + 7] = [p[0] + off[0], p[1] + off[1],
                                       p[2] + part.half_size[2] + 0.0005, *_yaw_quat(yaw)]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    ctl.step(10)
    assert mach.in_pocket(part)[1]
    return ctl, part


@pytest.mark.parametrize("name", ["TA", "TB"])
def test_the_fast_unload_clears_the_nest_sooner_and_gently(cell, name):
    """The speed-matched unload (the compliant pull rising at its pull speed, the moves around it
    at the limits) takes the module out, held, under the 50 N limit, in well under the phase-1
    unload's time; its compliant phase is shorter in proportion to its rise."""
    times, pulls = {}, {}
    for fast in (False, True):
        ctl, part = _seated(cell, name, speed_limit=LIMIT, fast_scripts=fast)
        t0 = ctl.now
        ctl.unload(part, name)
        times[fast] = ctl.now - t0
        u = ctl.records[0].unloads[-1]
        assert u["held"] and u["peak_force"] < 50.0
        pulls[fast] = u["compliant"]["steps"]
    assert times[True] < times[False] - 1.0
    ratio = FastScripts().pull_speed / 0.03
    assert pulls[True] <= pulls[False] / ratio + 2


def test_the_fast_place_in_the_env_seats_sooner_with_its_guarded_descent():
    """The place env's fair script, speed-matched (CellPlaceConfig(fast_scripts=True)): its
    set-down keeps phase 1's pace and guarded descent (the chosen settings), the rest is faster;
    on the same episode it seats the module, sooner."""
    ep_args = (np.random.default_rng(7), "pass_tray", 5)
    out = {}
    for fast in (False, True):
        env = CellPlaceEnv(replace(CellPlaceConfig().for_evaluation(), fast_scripts=fast))
        try:
            ep = env.draw_episode(*ep_args)
            env.reset(seed=7, options={"episode": ep})
            if fast:
                cfg = fast_place_config(env.ctl, FAIR)        # (the guarded descent's)
                assert (cfg.speed, cfg.approach) == (0.02, 0.006)
                assert not env.ctl.fast.place_set_down          # (the set-down: paced)
                with env.ctl.moving("place"):
                    assert env.ctl._fast_profile(hand=0.1, low=0.3) is not None
                    with env.ctl.paced():
                        assert env.ctl._fast_profile(hand=0.1, low=0.3) is None
            out[fast] = run_script(env, FAIR)
        finally:
            env.line.close()
        ep_args = (np.random.default_rng(7), "pass_tray", 5)
    assert out[False]["success"] and out[True]["success"]
    assert out[True]["time_s"] < out[False]["time_s"] - 0.5


def test_the_envs_fast_scripted_pick_reproduces_the_cells_fast_pick():
    """CellPickEnv(fast_scripts=True): its scripted policy and the cell's own (fast) pick_for from
    the same start leave the module where each other does, within hundredths of a millimetre to
    a tenth, and take about the same time; both are faster than the phase-1 pick."""
    env = CellPickEnv(replace(CellPickConfig(), fast_scripts=True))
    ep = baseline_episode(env, 3)
    a = run_actor(env, ep, ScriptedPickPolicy(env.config), seed=3)
    c = run_cell_script(env, ep)
    slow = CellPickEnv(CellPickConfig())
    s = run_cell_script(slow, ep)
    for o in (a, c, s):
        assert o["success"] and o["held"] and o["right_way"]
    d = np.linalg.norm(np.asarray(a["grasp"]["rel_pos"]) - np.asarray(c["grasp"]["rel_pos"]))
    assert d < 1e-4
    assert abs(a["time_s"] - c["time_s"]) <= 0.5
    assert c["time_s"] < s["time_s"] - 2.0


def test_the_fast_presentation_stops_within_the_capture_limit():
    """The speed-matched presentation: its swing at the limits, no fixed stop; the image waits
    (capture_wait) until the hand is slower than the capture limit, and the whole is quicker
    than the phase-1 presentation's."""
    from polypanda.control.cell_actors import hand_speed
    cell = TestCell.build(cell_config(dressing=False))
    cube, d, vision = cell.cubes[0], cell.data, cell.cell_config.vision

    def stand():
        if cell.attached(cube):
            cell.detach(cube)
        d.qpos[cube.qpos:cube.qpos + 7] = [*cell.vision_xy, 0.03,
                                           *_yaw_quat(np.radians(vision.angle))]
        d.qvel[cube.qvel:cube.qvel + 6] = 0.0
        mujoco.mj_forward(cell.model, d)

    took = {}
    try:
        for fast in (False, True):
            stand()
            ctl = TestCellController(cell, nest_belief="true", speed_limit=LIMIT,
                                     fast_scripts=fast)
            ctl.q_cmd = ctl.home.copy()
            ctl.governor.reset(ctl.q_cmd)
            ctl.to_carry()
            ctl.go_station(vision)
            stand()
            ctl.pick(cube)
            assert cell.attached(cube)
            ctl.go_station(cell.cell_config.infeed)          # (away, as after an unload)
            t0 = ctl.now
            ctl.present(cube)
            waited = ctl.capture_wait()
            took[fast] = ctl.now - t0
            assert waited is not None and hand_speed(ctl) <= LIMIT.capture_speed
            assert cell.attached(cube)
    finally:
        cell.close()
    assert took[True] < took[False] - 0.5


# --- v4.3's shortest visit first ---------------------------------------------------------------
def _svf(cell, **kw):
    ctl = TestCellController(cell, scheduler="svf", visit_times=TIMING, **kw)
    cell.reset_shift(draw_truths(6, 0, 0.05, 0.03, 0.04), np.random.default_rng([0, 2]))
    ctl._reset_logs()
    ctl.records = [ModuleRecord.of(k, t) for k, t in enumerate(cell.truths)]
    for k, name in enumerate(cell.machines):
        ctl.ready_since[name] = ctl.now + k * 1e-3
    return ctl


def test_svf_is_checked_and_needs_the_cells_mean_times(cell):
    with pytest.raises(ValueError, match="scheduler"):
        TestCellController(cell, scheduler="fifo")
    with pytest.raises(ValueError, match="visit_times"):
        TestCellController(cell, scheduler="svf")
    ctl = TestCellController(cell, scheduler="svf", visit_times=TIMING)
    assert isinstance(ctl.visit_times, Timing)


def test_svf_chooses_the_visit_that_frees_the_robot_soonest(cell):
    """At the start of a shift (every tester empty): longest waiting serves A first; shortest
    visit first the pneumatic C (it opens and shuts itself). With C running and 30 s to go, svf
    still waits for it only if that visit still ends sooner than A's; each choice is the argmin
    of the visit times, and a running tester chosen is waited at."""
    ctl = _svf(cell)
    lw = TestCellController(cell)
    lw._reset_logs()
    lw.ready_since = dict(ctl.ready_since)
    assert all(m.state == EMPTY for m in cell.machines.values())
    assert lw.choose() == "TA"
    times = {n: ctl.visit_time(n) for n in cell.machines}
    assert ctl.choose() == min(times, key=times.get) == "TC"
    assert times["TC"] < times["TA"] - 10.0
    # C running with a module, 30 s to go; A and B empty
    mc = cell.machines["TC"]
    mc.state, mc.part, mc.started = RUNNING, cell.cubes[0], ctl.now - (mc.cfg.cycle_s - 30.0)
    times = {n: ctl.visit_time(n) for n in cell.machines}
    best = min(times, key=times.get)
    assert ctl.choose() == best
    assert times["TC"] >= 30.0
    if best == "TC":
        assert not ctl.needs_robot("TC")      # (run_shift then waits at it: wait_at)
    # a finished test: the tester needs the robot now, its visit includes the unload
    mc.state = DONE
    assert ctl.needs_robot("TC")
    mc.state, mc.part, mc.started = EMPTY, None, None
