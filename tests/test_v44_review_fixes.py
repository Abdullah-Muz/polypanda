"""v4.4: the final review of 2026-12-19's code fixes.

- B1: probes/ur2_pilot_reading.py --script-env runs the script arm in B2's env for evaluation
  (U1's comparator, the window's upper edge +20 mm) and the policy arm in its run's env (window
  G), on the same draws (the gate reader's side: tests/test_v44_unload_pilot.py).
- S1: G's rounding is toward -inf, as the text's example (-1.65 -> -2.0, +0.7 -> +0.5).
- S9: a reading records the commit that last changed the pre-registration at HEAD and its text's
  sha256 (v44_gates.prereg_stamp), never a constant; no code names a candidate commit as its rule.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from polypanda.evaluation import unload_g as ug
from polypanda.evaluation import v44_gates as g
from polypanda.training import unload_v2_round as uv

ROOT = Path(__file__).resolve().parents[1]


# --- S1 -------------------------------------------------------------------------------------------
def test_g_rounds_toward_minus_infinity_as_the_text_says():
    assert ug.floor_half(-1.65) == -2.0 and ug.floor_half(0.7) == 0.5
    assert ug.floor_half(-1.5) == -1.5 and ug.floor_half(-0.01) == -0.5


# --- S9 -------------------------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "rehearsal@example.invalid")
    _git(repo, "config", "user.name", "rehearsal")
    return repo


def test_the_stamp_is_the_last_commit_that_changed_the_text(tmp_path):
    repo = _repo(tmp_path)
    (repo / g.PREREG).write_text("Approved by the user on 2026-12-19.\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "the text")
    text_commit = _git(repo, "rev-parse", "HEAD")
    (repo / "other.txt").write_text("code\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "code only")
    st = g.prereg_stamp(repo)
    assert st["commit"] == text_commit != _git(repo, "rev-parse", "HEAD")
    assert st["sha256"] == hashlib.sha256(b"Approved by the user on 2026-12-19.\n").hexdigest()[:16]
    # an uncommitted edit is not the text at HEAD
    (repo / g.PREREG).write_text("edited\n")
    assert g.prereg_stamp(repo) == st


def test_no_git_no_stamp(tmp_path):
    assert g.prereg_stamp(tmp_path) == {"commit": None, "sha256": None}
    repo = _repo(tmp_path)
    (repo / "x").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "no text")
    assert g.prereg_stamp(repo) == {"commit": None, "sha256": None}


def test_a_reading_records_the_stamp_not_a_constant(tmp_path, monkeypatch):
    assert not hasattr(g, "PREREG_AT")
    monkeypatch.setattr(g, "prereg_stamp", lambda root=g.REPO: {"commit": "a" * 40,
                                                                 "sha256": "b" * 16})
    (tmp_path / "spec.json").write_text(json.dumps({"seeds": {}}))
    out = tmp_path / "r.json"
    assert g.main(["unload-oneshot", "--in", str(tmp_path / "spec.json"), "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["prereg"] == f"{g.PREREG} at aaaaaaa"
    assert (r["prereg_commit"], r["prereg_sha256"]) == ("a" * 40, "b" * 16)


CANDIDATES = ("7c9c485", "7a55ac1", "229fd43", "c0a39e8")


def test_no_code_names_a_candidate_as_its_rule():
    """A candidate commit appears in code only as what it was written against (section 11: every
    pointer to the DRAFT or a CANDIDATE re-pointed; the rules are the text at HEAD)."""
    bad = []
    for d in ("src", "scripts", "probes", "configs"):
        for p in sorted((ROOT / d).rglob("*")):
            if p.suffix not in (".py", ".yaml", ".sh") or not p.is_file():
                continue
            text = re.sub(r"\s+#?\s*", " ", p.read_text())
            for m in re.finditer("|".join(CANDIDATES), text):
                if "written against" not in text[max(0, m.start() - 120):m.start()]:
                    bad.append(f"{p.relative_to(ROOT)}: {text[max(0, m.start() - 60):m.end()]}")
    assert not bad, bad


def test_the_unload_template_marker_states_section_15s_g():
    t = (ROOT / "configs/cell_unload_v2_r1_TEMPLATE.yaml").read_text()
    marker = yaml.safe_load(t)["action"]["grip_high"]
    assert "min(g*" in marker and "toward -inf" in marker and "section 15" in marker


# --- B1: the probe's two envs ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def ur2():
    sys.path.insert(0, str(ROOT / "probes"))
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("ur2_pilot_reading")
    finally:
        sys.path.remove(str(ROOT / "probes"))
        sys.path.remove(str(ROOT / "scripts"))


def _pilot_run(tmp_path: Path, g_mm: float) -> Path:
    """A stand-in pilot run whose env is unload v2's (round 1's template filled with G)."""
    run = tmp_path / g.UNLOAD_PILOT_RUN
    run.mkdir()
    env = uv.env_expected(yaml.safe_load((ROOT / uv.ENV_TEMPLATE).read_text()), g_mm)
    (run / "env_config.yaml").write_text(yaml.safe_dump(env))
    return run


def test_the_configs_policy_in_its_run_script_in_b2s(ur2, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    run = _pilot_run(tmp_path, -1.5)
    pol, scr, rec = ur2.configs(run, g.UNLOAD_SCRIPT_ENV)
    assert abs(pol.action.grip_high - (-0.0015)) < 1e-12
    assert scr.action.grip_high == 0.02
    assert rec == {"config": g.UNLOAD_SCRIPT_ENV, "sha256": uv.B2_SHA256[uv.B2_ENV][:16],
                   "grip_high_m": 0.02}
    assert g._script_env_problems("A", {"script_env": rec}) == []
    # without --script-env: the run's own env, which the v4.4 gate refuses
    pol2, scr2, rec2 = ur2.configs(run, None)
    assert scr2 is pol2 and rec2["grip_high_m"] == pol.action.grip_high
    assert g._script_env_problems("A", {"script_env": rec2})


def test_the_two_envs_draw_the_same_episodes(ur2, tmp_path, monkeypatch):
    """The pairing: on each reset seed the script's env (B2's) draws the episode the policy's env
    (unload v2, window G) draws, at every tester and at TB alone (physics: env resets only)."""
    from polypanda.environments.cell_unload import CellUnloadEnv
    monkeypatch.chdir(ROOT)
    pol, scr, _ = ur2.configs(_pilot_run(tmp_path, -1.5), g.UNLOAD_SCRIPT_ENV)
    e1, e2 = CellUnloadEnv(pol), CellUnloadEnv(scr)
    try:
        for seed, opts in ((551900, {}), (551901, {}), (551902, {"tester": "TB"})):
            a = ur2.canon(e1.reset(seed=seed, options=dict(opts))[1]["episode"])
            b = ur2.canon(e2.reset(seed=seed, options=dict(opts))[1]["episode"])
            assert a == b
        c = ur2.canon(e2.reset(seed=551903)[1]["episode"])
        assert c != a
    finally:
        e1.close()
        e2.close()
