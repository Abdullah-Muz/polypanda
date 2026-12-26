"""The next version's early stop (TrainConfig.stall_stop_*) and its unload round 2's narrowing grip
window (CellUnloadConfig.train_window). With both off, a training run is the one before them, bit
for bit. The runs here are a few hundred steps on throwaway folders."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadWindowEnv
from polypanda.environments.reach import ReachConfig
from polypanda.training.callbacks import GripWindowCallback, StallStopCallback
from polypanda.training.config import PPOParams, TrainConfig
from polypanda.training.runner import _vec_env, train

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "ad2918a"                      # the commit both were written on
R1, R2 = (CellUnloadConfig.from_yaml(ROOT / "configs" / f"nv_unload_r{k}.yaml") for k in (1, 2))
FINAL = (-0.0015, -0.0008, -0.0022, 0.0)
WIDE = (-0.0032, 0.0, -0.0032, 0.001)


def limits(a) -> tuple:
    return a.grip_low, a.grip_high, a.hold_low, a.hold_high


# --- the early stop ----------------------------------------------------------------------------
def decide(path, passed: dict, at=(1_900_000, 2_000_000), sizes=None, now=2_000_000):
    """(does the run go on, its decision) after validations that `passed` {step: episodes}."""
    ev = SimpleNamespace(
        evaluations_timesteps=list(passed),
        evaluations_successes=[[True] * n + [False] * ((sizes or {}).get(s, 60) - n)
                               for s, n in passed.items() if n is not None])
    cb = StallStopCallback(ev, at, 45, 60, path)
    for early in (100_000, 1_900_000, now - 4):
        cb.num_timesteps = early
        assert cb._on_step() and not path.exists()        # nothing is decided before the last
    cb.num_timesteps = now
    going = cb._on_step()
    cb.num_timesteps = now + 4
    assert cb._on_step() is going                         # decided once
    return going, json.loads(path.read_text())


@pytest.mark.parametrize("a,b,stops", [(44, 44, True), (0, 0, True), (45, 44, False),
                                       (44, 45, False), (60, 0, False), (0, 60, False)])
def test_it_stops_only_if_both_validations_are_under_the_bar(tmp_path, a, b, stops):
    going, d = decide(tmp_path / "s.json", {1_800_000: 0, 1_900_000: a, 2_000_000: b})
    assert going is not stops and d["stopped"] is stops
    assert d["passed"] == {"1900000": a, "2000000": b} and d["timesteps"] == 2_000_000
    if stops:
        assert d["reason"] == (f"stalled: {a} of 60 at 1,900,000 steps, {b} of 60 at 2,000,000 "
                               "steps; it stops if each is under 45")
    else:
        assert d["reason"] is None


def test_a_missing_or_partial_validation_never_stops_it(tmp_path):
    for k, (passed, sizes) in enumerate((
            ({2_000_000: 0}, None), ({1_900_000: 0}, None), ({}, None),
            ({1_900_000: 0, 2_000_000: 0}, {1_900_000: 59}),
            ({1_800_000: None, 1_900_000: 0, 2_000_000: 0}, None))):    # (lists out of step)
        going, d = decide(tmp_path / f"{k}.json", passed, sizes=sizes)
        assert going and not d["stopped"] and None in d["passed"].values()


def test_senseless_stops_are_refused(tmp_path):
    for at, below in (((), 45), ((0, 5), 45), ((5, 5), 45), ((5,), 0), ((5,), 61)):
        with pytest.raises(ValueError):
            StallStopCallback(None, at, below, 60, tmp_path / "s")


def tiny(**kw) -> TrainConfig:
    return replace(TrainConfig(n_envs=2, vec_env="dummy", total_timesteps=600, eval_freq=100,
                               eval_episodes=2, checkpoint_freq=100, torch_threads=1,
                               ppo=PPOParams(n_steps=32, batch_size=32, n_epochs=1,
                                             net_arch=(8, 8))), **kw)


def test_a_stalled_run_ends_there_without_a_final_checkpoint(tmp_path):
    env = replace(ReachConfig.from_yaml(ROOT / "configs" / "reach.yaml"))
    run = train(tiny(stall_stop_at=(200, 300), stall_stop_below=2), env, tmp_path / "a")
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    d = json.loads((run / "stall_stop.json").read_text())
    assert d["stopped"] and d["reason"] == meta["stopped"] and d["timesteps"] == 300
    assert meta["total_timesteps"] == 300 and "final" not in meta["checkpoints"]
    assert (run / "stopped_model.zip").exists() and not (run / "final_model.zip").exists()
    assert not (run / "final_vecnormalize.pkl").exists()
    assert (run / "checkpoints" / "model_300_steps.zip").exists()
    # a validation that did not happen (at 250) lets the same run finish
    run = train(tiny(stall_stop_at=(250, 300), stall_stop_below=2), env, tmp_path / "b")
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    d = json.loads((run / "stall_stop.json").read_text())
    assert not d["stopped"] and d["passed"]["250"] is None and "stopped" not in meta
    assert meta["total_timesteps"] >= 600 and (run / "final_model.zip").exists()
    # off: nothing is written
    run = train(tiny(total_timesteps=100), env, tmp_path / "c")
    assert not (run / "stall_stop.json").exists() and (run / "final_model.zip").exists()


# --- off: a run as before ----------------------------------------------------------------------
RUN = """
import hashlib, pickle, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from polypanda.environments.cell_unload import CellUnloadConfig
from polypanda.training.config import PPOParams, TrainConfig
from polypanda.training.runner import train
root, out = Path(sys.argv[1]), Path(sys.argv[2])
import polypanda
assert Path(polypanda.__file__).is_relative_to(root), polypanda.__file__
cfg = TrainConfig.from_yaml(root / "configs/cell_unload_v2_ppo.yaml")
cfg = replace(cfg, n_envs=2, vec_env="dummy", total_timesteps=128, eval_freq=64, eval_episodes=1,
              checkpoint_freq=64, ppo=replace(cfg.ppo, n_steps=64, batch_size=32, n_epochs=2))
run = train(cfg, CellUnloadConfig.from_yaml(root / "configs/cell_unload_v2.yaml"), out)
from stable_baselines3 import PPO
h = hashlib.sha256()
for k, v in sorted(PPO.load(run / "final_model.zip").policy.state_dict().items()):
    h.update(k.encode() + v.numpy().tobytes())
with open(run / "final_vecnormalize.pkl", "rb") as f:
    v = pickle.load(f)
for r in (v.obs_rms, v.ret_rms):
    h.update(np.asarray(r.mean).tobytes() + np.asarray(r.var).tobytes())
h.update((run / "eval/evaluations.npz").exists().to_bytes())
for k, x in sorted(np.load(run / "eval/evaluations.npz").items()):
    h.update(k.encode() + x.tobytes())
print("DIGEST", h.hexdigest())
"""


def test_with_both_off_a_training_run_is_as_before_bit_for_bit(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    tar = subprocess.run(["git", "archive", BEFORE, "src", "configs"], cwd=ROOT,
                         capture_output=True)
    if tar.returncode:
        pytest.skip(f"{BEFORE} is not in this clone")
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar.stdout, check=True)
    (old / "external").symlink_to((ROOT / "external").resolve())
    assert not (old / "configs" / "nv_unload_r1.yaml").exists()
    out = []
    for k, root in enumerate((old, ROOT)):
        r = subprocess.run([sys.executable, "-c", RUN, str(root), str(tmp_path / f"run{k}")],
                           capture_output=True, text=True, cwd=root,
                           env={**os.environ, "PYTHONPATH": str(root / "src")})
        assert r.returncode == 0, r.stderr[-2000:]
        out.append([x for x in r.stdout.splitlines() if x.startswith("DIGEST")])
    assert out[0] == out[1] and len(out[0]) == 1


# --- the narrowing window ----------------------------------------------------------------------
def test_the_window_narrows_in_a_straight_line_to_the_final_rule():
    w, a = R2.train_window, R2.action
    assert limits(w.action_at(a, 0.0)) == WIDE and w.action_at(a, 1.0) == a
    assert limits(a) == FINAL
    half = w.action_at(a, 0.5)
    assert limits(half) == pytest.approx([(x + y) / 2 for x, y in zip(WIDE, FINAL, strict=True)])
    cb = GripWindowCallback(w.steps)
    assert [cb.share(t) for t in (0, 750_000, 1_500_000, 4_000_000)] == [0.0, 0.5, 1.0, 1.0]
    # only the four height limits move; the inputs count from the final middle throughout
    for s in (0.0, 0.3, 0.999):
        b = w.action_at(a, s)
        assert b.window_middle == a.window_middle == pytest.approx(-0.00115)
        assert replace(b, window_centre=None, **dict(zip(
            ("grip_low", "grip_high", "hold_low", "hold_high"), FINAL, strict=True))) == a
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            w.action_at(a, bad)
    with pytest.raises(ValueError):
        replace(w, steps=0)
    with pytest.raises(ValueError):
        replace(R2, action=replace(a, hold_low=None))


GRIP = np.array([0.0, 0.0, 0.0, 0.0, 1.0])


def test_training_takes_a_grip_in_the_wide_window_and_evaluation_never_does():
    def request(env, height_mm: float) -> bool:
        """A grip asked for with the hand believed `height_mm` over the module."""
        env.reset(seed=990004, options={"tester": "TA", "start_height": 0.0})
        env.origin = env.origin.copy()
        env.origin[2] = env.data.site_xpos[env.arm.tcp_site][2] - height_mm / 1000.0
        env.command(GRIP)
        return env.grip_closed

    e = CellUnloadWindowEnv(R2)
    try:
        assert limits(e.config.action) == WIDE            # wide from the first episode on
        assert [request(e, h) for h in (-3.4, -3.0, -1.1, -0.2, 0.2)] == [
            False, True, True, True, False]
        e.set_window_share(1.0)
        assert e.config.action == R2.action
        assert [request(e, h) for h in (-3.0, -1.6, -1.1, -0.7)] == [False, False, True, False]
        e.reset(seed=990005)
        assert e.config.action == R2.action               # a reset does not widen it again
    finally:
        e.close()
    v = CellUnloadWindowEnv(R2.for_evaluation())
    try:
        assert v.config.action == R1.action and v.config.train_window is None
        assert not request(v, -3.0)
        with pytest.raises(ValueError):
            v.set_window_share(0.0)
    finally:
        v.close()


def test_the_window_inputs_mean_the_same_height_while_it_narrows():
    e = CellUnloadWindowEnv(R2)
    try:
        seen = []
        for s in (0.0, 0.5, 1.0):
            e.set_window_share(s)
            seen.append(e.reset(seed=990006, options={"tester": "TB", "start_height": 0.001})[0])
        assert np.array_equal(seen[0], seen[1]) and np.array_equal(seen[0], seen[2])
    finally:
        e.close()


class Spy(BaseCallback):
    """What every training env's limits are, after each step."""

    def __init__(self):
        super().__init__()
        self.seen = {}

    def _on_step(self) -> bool:
        cs = self.training_env.get_attr("config")
        assert len({limits(c.action) for c in cs}) == 1 and len(cs) == 2
        self.seen[self.num_timesteps] = limits(cs[0].action)
        return True


@pytest.mark.parametrize("kind", ["subproc", "dummy"])
def test_the_callback_reaches_every_vectorised_env(kind):
    cfg = replace(R2, train_window=replace(R2.train_window, steps=50))
    env = VecNormalize(_vec_env(CellUnloadWindowEnv, cfg, 2, 0, kind))
    try:
        spy = Spy()
        PPO("MlpPolicy", env, n_steps=32, batch_size=32, n_epochs=1, device="cpu").learn(
            64, callback=[GripWindowCallback(50, every=10), spy])
    finally:
        env.close()
    assert spy.seen[2] == WIDE and spy.seen[8] == WIDE        # changed every 10 steps ...
    assert spy.seen[10] == pytest.approx([w + 0.2 * (f - w) for w, f in zip(WIDE, FINAL,
                                                                            strict=True)])
    assert spy.seen[48] == pytest.approx([w + 0.8 * (f - w) for w, f in zip(WIDE, FINAL,
                                                                            strict=True)])
    assert spy.seen[50] == spy.seen[64] == FINAL              # ... and final at the 50th
