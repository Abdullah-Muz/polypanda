"""v4.4 unload v2 plumbing (NOT pre-registered; the pre-registration's revision-2 proposal, option
(a), PENDING the user's decision): the hand-off z bound and the twist term, off by default and
training only; the round-1 template refuses to load; the presentation probe's reading. The
bit-for-bit identity against the code before the terms is probes/uv2_terms_inert.py's (two
commits' rollouts, compared). Nothing is trained here."""

import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from polypanda.config import from_dict, placeholders
from polypanda.environments.cell_unload import (
    FAILURES,
    HANDOFF_Z_MODES,
    TRAINING_FAILURES,
    V2_TERMS_OFF,
    CellUnloadConfig,
    CellUnloadEnv,
    ScriptedUnloadPolicy,
    UnloadRewardConfig,
)
from polypanda.evaluation import unload_present as up
from polypanda.evaluation.v44_seeds import reserved_by

ROOT = Path(__file__).resolve().parents[1]
B2 = CellUnloadConfig.from_yaml(ROOT / "configs" / "cell_unload_r3b2.yaml")
TEMPLATE = ROOT / "configs" / "cell_unload_v2_r1_TEMPLATE.yaml"
# the proposal's option (a) values, as one reading of them (window form: no z term)
OPTION_A = dict(handoff_z_mode="off", handoff_z_max_mm=0.0, handoff_z_penalty=0.0, handoff_z=0.0,
                handoff_z_cap=None, twist=1.5, twist_free_deg=1.0, twist_cap=3.0)


# --- the config -------------------------------------------------------------------------------
def test_the_new_terms_are_off_by_default_and_in_b2():
    for r in (UnloadRewardConfig(), B2.reward, B2.for_evaluation().reward):
        assert {k: getattr(r, k) for k in V2_TERMS_OFF} == V2_TERMS_OFF
    assert replace(B2, reward=replace(B2.reward, **V2_TERMS_OFF)) == B2


def test_the_new_terms_are_training_only():
    on = replace(B2, reward=replace(B2.reward, handoff_z_mode="terminate", handoff_z_max_mm=0.0,
                                    handoff_z_penalty=2.0, twist=1.5, twist_free_deg=1.0,
                                    twist_cap=3.0))
    assert on.for_evaluation() == B2.for_evaluation()


def test_an_unknown_mode_is_refused():
    assert HANDOFF_Z_MODES == ("off", "terminate", "step", "linear")
    with pytest.raises(ValueError, match="handoff_z_mode"):
        UnloadRewardConfig(handoff_z_mode="hard")
    assert not set(TRAINING_FAILURES) & set(FAILURES)     # (no evaluated failure kind added)


@pytest.mark.parametrize("mode, z, want", [
    ("off", 5.0, None), ("step", 0.3, -2.0), ("step", -0.3, 0.0), ("terminate", 0.3, -2.0),
    ("terminate", 0.0, 0.0), ("linear", 2.0, -3.0), ("linear", 10.0, -9.0), ("linear", -1.0, 0.0)])
def test_the_z_terms_shape(mode, z, want):
    r = replace(UnloadRewardConfig(), handoff_z_mode=mode, handoff_z_max_mm=0.0,
                handoff_z_penalty=2.0, handoff_z=1.5, handoff_z_cap=9.0)
    env = SimpleNamespace(config=SimpleNamespace(reward=r))
    terms = CellUnloadEnv.handoff_terms(env, {"z_mm": z, "twist_deg": 0.0, "z_high": z > 0.0})
    assert terms.get("handoff_z") == want and "twist" not in terms


@pytest.mark.parametrize("twist, want", [(0.5, 0.0), (-1.0, 0.0), (-2.0, -1.5), (2.5, -2.25),
                                         (-4.2, -3.0), (None, 0.0)])
def test_the_twist_terms_shape(twist, want):
    r = replace(UnloadRewardConfig(), twist=1.5, twist_free_deg=1.0, twist_cap=3.0)
    env = SimpleNamespace(config=SimpleNamespace(reward=r))
    terms = CellUnloadEnv.handoff_terms(env, {"z_mm": 5.0, "twist_deg": twist, "z_high": True})
    assert terms == {"twist": pytest.approx(want)}


# --- the template -----------------------------------------------------------------------------
def test_the_template_refuses_to_load():
    with pytest.raises(ValueError, match="unfilled placeholders"):
        CellUnloadConfig.from_yaml(TEMPLATE)
    left = {p.split(":")[0] for p in placeholders(yaml.safe_load(TEMPLATE.read_text()))}
    assert left == {"action.grip_high", *(f"reward.{k}" for k in V2_TERMS_OFF)}
    # a bare marker word is refused too (no "[[" needed)
    assert placeholders({"x": "PENDING_USER_DECISION 0.0"}) == ["x: PENDING_USER_DECISION 0.0"]


def test_the_template_filled_is_b2_with_option_as_change_only():
    d = yaml.safe_load(TEMPLATE.read_text())
    d["action"]["grip_high"] = 0.004                        # (an example G, not a value)
    d["reward"].update(OPTION_A)
    cfg = from_dict(CellUnloadConfig, d)
    assert cfg == replace(B2, action=replace(B2.action, grip_high=0.004),
                          reward=replace(B2.reward, **OPTION_A))
    # as evaluated: B2's but the window (an action-layer bound that holds in evaluation)
    assert cfg.for_evaluation() == replace(B2.for_evaluation(),
                                           action=replace(B2.action, grip_high=0.004))


# --- the env ----------------------------------------------------------------------------------
def test_a_hard_bound_ends_the_hand_off_as_z_high_and_twist_is_the_chains():
    from polypanda.control.sensing import in_hand_truth
    ev = B2.for_evaluation()
    cfg = replace(ev, reward=replace(ev.reward, handoff_z_mode="terminate", handoff_z_max_mm=-50.0,
                                     handoff_z_penalty=2.0, twist=1.5, twist_free_deg=1.0,
                                     twist_cap=3.0))
    env = CellUnloadEnv(cfg)
    try:
        obs, _ = env.reset(seed=556021, options={"tester": "TB"})
        act = ScriptedUnloadPolicy(cfg)
        while True:
            obs, r, term, trunc, info = env.step(act(obs))
            if term or trunc:
                break
        assert info["failure"] == "z_high" and not info["is_success"]
        assert info["outcome"]["held"] and info["outcome"]["out"] and not env.finished
        terms = info["reward_terms"]
        assert terms["failure"] == -5.0 and terms["handoff_z"] == -2.0 and "success" not in terms
        h = info["handoff"]
        assert h["z_mm"] == pytest.approx(env.in_hand()[2] * 1000.0) and h["z_high"]
        rib = env.grip_belief_rib
        assert rib is not None
        tw = up.wrap_deg(in_hand_truth(env.ctl, env.part).rib - rib)
        assert h["twist_deg"] == pytest.approx(tw)
        assert terms["twist"] == pytest.approx(-min(3.0, 1.5 * max(0.0, abs(tw) - 1.0)))
    finally:
        env.close()


# --- the presentation probe -------------------------------------------------------------------
def _row(i, tester, z, twist, ok, failure=None):
    return {"i": i, "tester": tester, "unload": {"success": True, "failure": None},
            "true_mm": [0.0, 0.0, z], "twist_deg": twist,
            "present": {"success": ok, "failure": None if ok else failure}}


def test_the_probe_summary_and_the_proposals_item_5():
    rows = [_row(0, "TA", -1.5, 0.2, True), _row(1, "TB", 3.2, -2.5, False, "off_front"),
            _row(2, "TB", 0.5, -1.2, True),
            {"i": 3, "tester": "TC", "unload": {"success": False, "failure": "not_out"}}]
    s = up.summarize(rows, max_failed=0)
    assert (s["n"], s["unload_success"], s["presented"], s["present_failed"]) == (4, 3, 3, 1)
    assert s["by_tester_ok_n"] == {"TA": [1, 1], "TB": [1, 2]}
    assert s["by_z_band_ok_n"] == {"0..1": [1, 1], "<-1": [1, 1], ">=3": [0, 1]}
    assert s["by_abs_twist_band_ok_n"] == {"1-2": [1, 1], "2-3": [0, 1], "<1": [1, 1]}
    assert s["z_over_0mm"] == 2 and s["present_failures"] == {"off_front": 1}
    assert s["proposed_item_5"]["would_pass"] is False
    assert "PENDING_USER_DECISION" in s["proposed_item_5"]["what"]


def test_the_probes_seeds():
    """The proposal's pilot seeds lie in reserved ranges (spent only by --pilot-probe on unload
    v2's pilot); a stream is checked against every reserved range."""
    a, b = up.PILOT_PROBES["A"], up.PILOT_PROBES["B"]
    assert (a["present0"], a["present0"] + a["n"] - 1, b["present0"] + b["n"] - 1) == (
        780300, 780399, 780429)
    assert all(reserved_by(s) for s in (a["seed0"], b["seed0"], a["present0"], b["present0"]))
    spec = importlib.util.spec_from_file_location("pup", ROOT / "scripts" /
                                                  "probe_unload_present.py")
    pup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pup)
    ns = dict(unload="run:runs/x@final", stream=None, present0=None, tester=None, set=None,
              pilot_probe=None, n=0)
    with pytest.raises(ValueError, match="pilot"):
        pup.plan(argparse.Namespace(**{**ns, "pilot_probe": "A"}))
    with pytest.raises(ValueError, match="reserved"):
        pup.plan(argparse.Namespace(**{**ns, "stream": 730000, "n": 2, "present0": 556100}))
    eps, _, m = pup.plan(argparse.Namespace(**{**ns, "stream": 556000, "n": 2,
                                               "present0": 556100}))
    assert [(e["seed"], e["present_seed"]) for e in eps] == [(556000, 556100), (556001, 556101)]
    assert m is None
    eps, what, m = pup.plan(argparse.Namespace(**{
        **ns, "unload": "run:runs/cell_unload_v2_r1_pilot_seed0@final", "pilot_probe": "B"}))
    assert len(eps) == 30 and m == 0 and {e["tester"] for e in eps} == {"TB"}
