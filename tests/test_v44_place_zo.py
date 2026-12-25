"""v4.4 plumbing (docs/v4_4_code_notes.md; not pre-registered): the "Zo" input clamp, the user's
design (ii) of 2026-12-12. The belief's z handed to the place policy's OBSERVATION is clipped to a
pool's z range; the release interlock still reads the unclipped belief. It is in the cell's
PolicyPlace (`PlaceClamp.zo`), in the place env, training included (`obs_z_clamp_pool`), and in the
(iii) baseline arm (`ZoBaselinePlace`: the locked v4.2 place with the clamp, never labelled
learned). Every default is v4.2's. Two small simulations (the place env's own scene), no policy."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from polypanda.control import cell_actors as ca
from polypanda.control.sensing import InHand
from polypanda.environments.cell_place import (
    OBS_SLICES,
    CellPlaceConfig,
    CellPlaceEnv,
    PlaceSensingConfig,
)
from polypanda.evaluation import test_cell as etc

ROOT = Path(__file__).resolve().parents[1]
XS = [-0.0011, 0.0002, 0.0013]
ZS = [-0.0012, -0.0010, -0.0008]          # a narrow pool: most beliefs fall outside it
LOCKED0 = "runs/cell_place_r2_seed0@final"


def _pool(path: Path) -> str:
    path.write_text(json.dumps({"handoffs": [{"belief_offset": [x, 0.0, z]}
                                             for x, z in zip(XS, ZS, strict=True)]}))
    return str(path)


@pytest.fixture
def pool(tmp_path) -> str:
    return _pool(tmp_path / "pool_v44_zo.json")


class _Env:
    """A stand-in live env with the input clamp's attribute (`obs_z_range`)."""

    def __init__(self, got: dict, has_clamp: bool = True, zr=None) -> None:
        self.got = got
        if has_clamp:
            self.obs_z_range = zr

    def begin_live(self, **kw):
        self.got.update(kw)
        return np.zeros(1)


def _begin(actor, belief, env):
    ctl = SimpleNamespace(belief_in_hand=lambda part: belief, q_cmd=np.zeros(7), grip=0.0)
    actor.begin(env, ctl, seed=0, part="p", target={"where": "pass_tray"})
    return env.got["belief"]


# --- the clamp object -----------------------------------------------------------------------------
def test_the_defaults_are_v42s():
    assert ca.PlaceClamp() == ca.PlaceClamp(x=True, z=False, pool=None, zo=False)
    assert ca.PlaceClamp.parse("x").zo is False and ca.PlaceClamp().axes == "x"
    assert ca.PolicyPlace("run:standin", act=lambda o: o, config=object()).clamp.zo is False
    assert CellPlaceConfig().obs_z_clamp_pool is None
    for name in ("cell_place_v1.yaml", "cell_place_r1.yaml", "cell_place_r2.yaml"):
        p = ROOT / "configs" / name
        if p.exists():
            assert CellPlaceConfig.from_yaml(p).obs_z_clamp_pool is None, name
    assert ca.is_learned(ca.make_slot("place", "run:runs/whatever@final"))


def test_parse_takes_zo_and_refuses_it_with_z():
    assert ca.PlaceClamp.parse("x+zo") == ca.PlaceClamp(x=True, z=False, zo=True)
    assert ca.PlaceClamp.parse("zo") == ca.PlaceClamp(x=False, z=False, zo=True)
    for axes in ("x", "z", "xz", "none", "x+zo", "zo"):
        assert ca.PlaceClamp.parse(axes).axes == axes
    for bad in ("z+zo", "xz+zo", "+zo", "xzo", "x+z", "x+zo+zo", "zo+x", "x+", "o"):
        with pytest.raises(ValueError):
            ca.PlaceClamp.parse(bad)
    with pytest.raises(ValueError, match="exclusive"):
        ca.PlaceClamp(z=True, zo=True)


# --- the cell's hand-over -------------------------------------------------------------------------
def test_zo_sets_the_envs_input_clamp_and_hands_over_z_unclipped(pool):
    b = InHand(np.array([0.004, 0.0003, -0.006]), np.pi)
    got: dict = {}
    env = _Env(got)
    actor = ca.PolicyPlace("run:standin", act=lambda o: o, config=object(),
                           clamp=ca.PlaceClamp.parse("x+zo", pool))
    handed = _begin(actor, b, env)
    # the interlock's belief (handed to the env): x clipped as v4.2's, z as the cell believes it
    np.testing.assert_array_equal(handed.offset, [max(XS), 0.0003, -0.006])
    assert env.obs_z_range == (min(ZS), max(ZS))          # the observation's range
    np.testing.assert_array_equal(b.offset, [0.004, 0.0003, -0.006])      # the cell's untouched
    # the default: the env is not touched
    env2 = _Env({})
    _begin(ca.PolicyPlace("run:standin", act=lambda o: o, config=object()), b, env2)
    assert env2.obs_z_range is None
    # refused: an env without the input clamp, or one clipping to another range
    with pytest.raises(ValueError, match="obs_z_range"):
        _begin(actor, b, _Env({}, has_clamp=False))
    with pytest.raises(ValueError, match="already clips"):
        _begin(actor, b, _Env({}, zr=(-0.002, 0.0)))
    same = _Env({}, zr=(min(ZS), max(ZS)))               # a run trained with it on this pool
    _begin(actor, b, same)
    assert same.obs_z_range == (min(ZS), max(ZS))


def test_zo_defaults_to_the_training_pool(pool):
    cfg = SimpleNamespace(variation=SimpleNamespace(handoff_pool=pool))
    env = _Env({})
    actor = ca.PolicyPlace("run:standin", act=lambda o: o, config=cfg,
                           clamp=ca.PlaceClamp.parse("zo"))
    _begin(actor, InHand(np.array([0.0, 0.0, 0.002]), 0.0), env)
    assert env.obs_z_range == ca.place_clamp_range(pool, 2) == (min(ZS), max(ZS))


# --- the env: the observation only ----------------------------------------------------------------
@pytest.fixture(scope="module")
def env():
    """The evaluated place env without sensor noise (the observation is then deterministic)."""
    cfg = CellPlaceConfig().for_evaluation()
    cfg = replace(cfg, sensing=PlaceSensingConfig(0.0, 0.0, 0.0))
    e = CellPlaceEnv(cfg)
    yield e
    e.line.close()


def _start(env, seed: int, z: float):
    ep = env.draw_episode(np.random.default_rng(seed), "pass_tray", 2)
    h = dict(ep["handoff"])
    h["belief_offset"] = [*h["belief_offset"][:2], z]     # the belief only (the module as put)
    env.obs_z_range = None
    obs, _ = env.reset(seed=seed, options={"episode": {**ep, "handoff": h}})
    return obs


def test_the_env_default_observes_its_own_belief(env):
    _start(env, 613590, -0.004)
    assert env.obs_z_range is None and env.observed_belief() is env.belief_hand


def test_zo_clips_the_observation_only(env):
    zr = (min(ZS), max(ZS))
    _start(env, 613591, -0.004)
    raw = env.belief_hand
    off = env.observation()
    env.obs_z_range = zr
    on = env.observation()
    assert env.belief_hand is raw and raw.offset[2] == -0.004           # the env's own: kept
    s, m = OBS_SLICES["in_hand"], OBS_SLICES["module"]
    np.testing.assert_array_equal(on[s], np.float32([raw.offset[0], raw.offset[1], zr[0]]))
    assert off[s][2] == np.float32(-0.004)
    # the believed module moves with the clipped belief (along the fingers: world down), so
    # only the believed module and the belief itself differ
    assert not np.array_equal(on[m], off[m])
    other = np.ones(len(on), bool)
    other[s], other[m] = False, False
    np.testing.assert_array_equal(on[other], off[other])
    # exactly the probe's Zo (probes/place_zclamp_reading.ObsClamp, 9f79be6): the observation
    # computed with the env's belief swapped for its z-clipped copy
    o = np.array(raw.offset, dtype=float)
    o[2] = float(np.clip(o[2], *zr))
    env.obs_z_range, env.belief_hand = None, InHand(o, raw.rib)
    probe = env.observation()
    env.belief_hand = raw
    np.testing.assert_array_equal(probe, on)


def test_the_release_interlock_reads_the_unclipped_belief(env):
    """A belief z 30 cm out of the range (the sign that puts the believed bottom under the
    pocket's floor at the start) lets the interlock allow the release on the raw belief; on the
    clipped one (the probe's Zc) it would not. With Zo on it still allows it."""
    _start(env, 613592, -0.004)
    start = env.belief_hand
    for z in (0.30, -0.30):
        env.belief_hand = InHand(np.array([*start.offset[:2], z]), start.rib)
        if env.release_allowed():
            break
    raw = env.belief_hand
    assert env.release_allowed() is True
    raw_part = env.believed_part()
    env.obs_z_range = (min(ZS), max(ZS))
    assert env.release_allowed() is True                  # Zo: the interlock as before
    np.testing.assert_array_equal(env.believed_part(), raw_part)
    assert not np.array_equal(env.believed_part(env.observed_belief()), raw_part)
    env.belief_hand = env.observed_belief()               # Zc: the belief itself clipped
    assert env.release_allowed() is False
    env.belief_hand = raw
    env.obs_z_range = None


# --- the training env -----------------------------------------------------------------------------
def test_the_training_env_applies_it_when_on(tmp_path_factory):
    narrow = _pool(tmp_path_factory.mktemp("zo") / "narrow.json")
    cfg = replace(CellPlaceConfig(obs_z_clamp_pool=narrow),
                  sensing=PlaceSensingConfig(0.0, 0.0, 0.0))
    assert cfg.curriculum.enabled                          # the training config
    e = CellPlaceEnv(cfg)
    try:
        assert e.obs_z_range == ca.place_clamp_range(narrow, 2) == (min(ZS), max(ZS))
        s = OBS_SLICES["in_hand"]
        clipped = 0
        for seed in range(613600, 613604):
            obs, _ = e.reset(seed=seed)
            z = float(e.belief_hand.offset[2])
            want = np.float32(np.clip(z, min(ZS), max(ZS)))
            assert obs[s][2] == want and float(e.belief_hand.offset[2]) == z
            clipped += want != np.float32(z)
            obs, *_ = e.step(np.zeros(5))
            assert obs[s][2] == want
        assert clipped                                     # the narrow range did clip
        # on its own training pool the clamp changes no training observation (every training
        # belief is inside that pool's own min/max): it acts only on beliefs outside it
        e.obs_z_range = ca.place_clamp_range(e.config.variation.handoff_pool, 2)
        for seed in range(613604, 613607):
            obs, _ = e.reset(seed=seed)
            np.testing.assert_array_equal(obs[s], np.float32(e.belief_hand.offset))
    finally:
        e.line.close()


# --- the (iii) baseline arm -----------------------------------------------------------------------
def test_the_baseline_arm_is_labelled_a_baseline_never_learned():
    spec = "baseline-zo:" + "run:" + LOCKED0
    actor = ca.make_slot("place", spec)
    assert type(actor) is ca.ZoBaselinePlace and isinstance(actor, ca.PolicyPlace)
    assert actor.name == spec and actor.spec == LOCKED0 and actor.run_dir == LOCKED0[:-6]
    assert actor.clamp == ca.PlaceClamp(x=True, z=False, pool=None, zo=True)
    assert actor.learned is False and not ca.is_learned(actor) and not ca.is_learned(spec)
    for label in (ca.actor_label(actor), ca.actor_label(spec), actor.label):
        assert "baseline" in label and "learned" not in label.lower(), label
    assert ca.actor_label(ca.make_slot("place", "run:" + LOCKED0)).startswith("learned: ")
    assert ca.ZoBaselinePlace("baseline-zo:run:runs/cell_place_r2_seed1").spec.endswith("@final")
    with pytest.raises(ValueError, match="place slot"):
        ca.make_slot("pick", "baseline-zo:run:runs/cell_pick_r3_seed0@final")


def test_the_baseline_arm_runs_only_a_locked_v42_place(monkeypatch):
    assert ca.locked_place_seed("run:runs/cell_place_r2_seed1@final") == 1
    assert ca.locked_place_seed("runs/cell_place_r2_seed2") == 2
    for bad in ("run:runs/cell_place_r2_pilot_seed2@final", "run:runs/cell_place_r2_seed0@best",
                "run:runs/cell_place_v2_r1_seed0@final"):
        with pytest.raises(ValueError, match="not a locked"):
            ca.locked_place_seed(bad)
    with pytest.raises(ValueError, match="not a locked"):
        ca.ZoBaselinePlace("baseline-zo:run:runs/cell_place_v2_r1_seed0@final").env_config()
    # a run trained with an input clamp is not the locked v4.2 place
    monkeypatch.setattr(ca, "locked_place_seed", lambda spec: 0)
    monkeypatch.setattr(ca.LiveActor, "env_config",
                        lambda self: CellPlaceConfig(obs_z_clamp_pool="data/x.json"))
    with pytest.raises(ValueError, match="input clamp"):
        ca.ZoBaselinePlace("baseline-zo:run:" + LOCKED0).env_config()


def test_the_baseline_arms_range_is_the_probes():
    """The locked place's training pool's z range: the probe's (docs/future_place_tolerance.md
    5.2: -2.199 to -0.283 mm), used when the arm names no pool."""
    lo, hi = ca.place_clamp_range(ca.PLACE_CLAMP_POOL, 2)
    assert (round(lo * 1000, 3), round(hi * 1000, 3)) == (-2.199, -0.283)
    run = ROOT / LOCKED0.partition("@")[0]
    if (run / "env_config.yaml").exists():                  # the real lock, read only
        actor = ca.ZoBaselinePlace("baseline-zo:run:" + LOCKED0)
        assert actor.env_config().obs_z_clamp_pool is None
        assert actor.training_pool() == ca.PLACE_CLAMP_POOL


def test_the_baseline_arm_hands_over_as_zo(pool):
    cfg = SimpleNamespace(variation=SimpleNamespace(handoff_pool=pool))
    env = _Env({})
    actor = ca.ZoBaselinePlace("baseline-zo:run:" + LOCKED0, act=lambda o: o, config=cfg)
    handed = _begin(actor, InHand(np.array([0.004, 0.0, -0.006]), 0.0), env)
    np.testing.assert_array_equal(handed.offset, [max(XS), 0.0, -0.006])
    assert env.obs_z_range == (min(ZS), max(ZS))


def test_the_baseline_arms_record_has_no_run(tmp_path):
    run = tmp_path / "cell_place_fake"
    run.mkdir()
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    rec = etc.skill_record(f"baseline-zo:run:{run}@final", "place")
    assert "run" not in rec and rec["learned"] is False and rec["baseline"] == "zo"
    assert "baseline" in rec["label"] and "learned" not in rec["label"].lower()
    assert rec["policy_run"] == str(run) and rec["policy_locked_seed"] is None
    assert any("does not run a locked checkpoint" in p for p in etc.lock_problems({"place": rec}))
    assert etc.skill_record("script", "place") == {"actor": "script"}       # unchanged
    real = ROOT / LOCKED0.partition("@")[0]
    if (real / "final_model.zip").exists():                 # the real lock, read only
        rec = etc.skill_record("baseline-zo:run:" + LOCKED0, "place")
        assert rec["policy_locked_seed"] == 0 and etc.lock_problems({"place": rec}) == []
