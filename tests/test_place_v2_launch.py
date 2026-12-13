"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): place v2 round 1's templates, its
round sheet (polypanda.training.place_v2_round) and its guarded launcher (scripts/
launch_place_v2.sh). Refusals and --dry-run only: nothing is trained, launched or written outside
tmp_path. The launcher is rehearsed on a throwaway git repo that passes every check; each test
then breaks one thing. The values filled in here are the rehearsal's, not the round's."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from polypanda.config import from_dict, load_yaml, placeholders
from polypanda.environments.cell_place import CellPlaceConfig
from polypanda.training import place_v2_round as pv
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch_place_v2.sh"
TEMPLATE = ROOT / "configs" / "cell_place_v2_r1_TEMPLATE.yaml"
APPROVED = ("# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
            "*Approved by the user on 2026-12-20, as drafted.*\n\n## 0. Rules\n\nBinding.\n")
REHEARSAL_Z_MM = (-4.0, -0.5)      # the rehearsal pool's belief z (mm)
DRAFT_TEXT = ("# v4.4 pre-registration DRAFT: place v2\n\n> **DRAFT: not yet pre-registered; "
              "nothing may run against it.**\n\n- level `[[AFTER READINGS: R2]]`\n")


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _filled_sheet(digest: str) -> dict:
    d = _yaml(TEMPLATE)
    d["pilot"]["low_z"]["z_mm"] = -4.0
    d["pilot"]["corner"]["gates"] = False
    d["pool"].update(digest=digest, n=2, seed=790001, offcentre_share=0.5, topups=0,
                     z_range_mm=[-7.0, 22.0])
    d["c2"]["zo_z_range_mm"] = list(REHEARSAL_Z_MM)
    return d


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo: Path, msg: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def rig(tmp_path):
    """A throwaway repo on the branch with every file the launcher wants, the GO marker, empty
    runs and logs dirs."""
    repo, logs, runs = tmp_path / "repo", tmp_path / "logs", tmp_path / "runs"
    for d in (repo / "configs", repo / "docs", repo / "data" / "handoff", logs, runs):
        d.mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src")
    for f in ("cell_place_r2.yaml", "cell_place_ppo_r2.yaml", "cell_place_ppo_r2_pilot.yaml"):
        shutil.copy(ROOT / "configs" / f, repo / "configs" / f)
    shutil.copy(ROOT / "configs" / "cell_place_v2_TEMPLATE.yaml", repo / pv.ENV)
    shutil.copy(ROOT / "configs" / "cell_place_v2_ppo_TEMPLATE.yaml", repo / pv.PPO)
    pilot = _yaml(ROOT / "configs" / "cell_place_v2_ppo_pilot_TEMPLATE.yaml")
    pilot["total_timesteps"] = 1_000_000
    (repo / pv.PILOT).write_text(yaml.safe_dump(pilot))
    handoffs = [{"i": i, "rehearsal": True, "belief_offset": [0.0, 0.0, z / 1000]}
                for i, z in enumerate(REHEARSAL_Z_MM)]
    digest = pv.digest_of(handoffs)
    (repo / pv.POOL).write_text(json.dumps({"digest": digest, "handoffs": handoffs}))
    (repo / pv.ROUND_SHEET).write_text(yaml.safe_dump(_filled_sheet(digest)))
    (repo / pv.PREREG).write_text(APPROVED)
    _git(tmp_path, "init", "-q", "-b", "v44-place-v2-code", str(repo))
    _git(repo, "config", "user.email", "rehearsal@example.invalid")
    _git(repo, "config", "user.name", "rehearsal")
    head = _commit(repo, "rehearsal")
    (logs / "GO_PLACE_V2_R1").write_text(f"prereg {head}\npilot {head}\nseeds {head}\n")
    return {"repo": repo, "logs": logs, "runs": runs, "head": head}


def dry(rig, mode="pilot", *extra, mem="100", trainings="0"):
    cmd = ["bash", str(LAUNCHER), mode, "--dry-run", "--repo", str(rig["repo"]),
           "--logs", str(rig["logs"]), "--runs", str(rig["runs"]), "--python", sys.executable,
           "--mem-gb", mem, "--trainings", trainings, *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl")))
    return p.returncode, p.stdout + p.stderr


def refused(rig, why, mode="pilot", **kw):
    rc, out = dry(rig, mode, **kw)
    assert rc == 3, out
    assert "REFUSED: nothing launched" in out, out
    assert why in out, out
    return out


# --- the templates --------------------------------------------------------------------------------
def test_the_templates_refuse_to_load_until_filled():
    with pytest.raises(ValueError, match="AFTER READINGS"):
        pv.load_round(TEMPLATE)
    left = placeholders(_yaml(TEMPLATE))
    for key in ("pilot.low_z.z_mm", "pilot.corner.gates", "pool.digest", "pool.offcentre_share",
                "pool.z_range_mm[0]", "c2.zo_z_range_mm[0]", "c2.zo_z_range_mm[1]"):
        assert any(p.startswith(key + ":") for p in left), (key, left)
    assert _yaml(TEMPLATE)["c2"]["clamp_axes"] == pv.C2_AXES == "x+zo"   # the user's (ii)
    with pytest.raises(ValueError, match="TO DECIDE"):
        TrainConfig.from_yaml(ROOT / "configs" / "cell_place_v2_ppo_pilot_TEMPLATE.yaml")


def test_an_unquoted_placeholder_is_a_placeholder_too(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: [[AFTER READINGS: R2]]\nn_envs: 4\n")
    assert placeholders(_yaml(p))
    with pytest.raises(ValueError, match="placeholder"):
        load_yaml(TrainConfig, p)


def test_no_config_but_a_template_has_a_placeholder():
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        if p.stem.endswith("_TEMPLATE"):
            continue
        assert not placeholders(_yaml(p) or {}), p


def test_the_templates_are_round_2s_with_one_change():
    """The one coupled change: the pool, and the Zo input clamp on it (the user's design (ii))."""
    r2 = CellPlaceConfig.from_yaml(ROOT / pv.ROUND2_ENV)
    v2 = CellPlaceConfig.from_yaml(ROOT / "configs" / "cell_place_v2_TEMPLATE.yaml")
    assert v2.variation.handoff_pool == pv.POOL != r2.variation.handoff_pool
    assert v2.obs_z_clamp_pool == pv.POOL and r2.obs_z_clamp_pool is None
    assert v2.for_evaluation().obs_z_clamp_pool == pv.POOL      # kept for evaluation
    assert replace(v2, obs_z_clamp_pool=None, variation=replace(
        v2.variation, handoff_pool=r2.variation.handoff_pool)) == r2
    t2 = TrainConfig.from_yaml(ROOT / pv.ROUND2_PPO)
    t = TrainConfig.from_yaml(ROOT / "configs" / "cell_place_v2_ppo_TEMPLATE.yaml")
    assert t.env_config == pv.ENV and replace(t, env_config=t2.env_config) == t2
    assert t.total_timesteps == 1_000_000
    p2 = TrainConfig.from_yaml(ROOT / pv.ROUND2_PILOT)
    p = _yaml(ROOT / "configs" / "cell_place_v2_ppo_pilot_TEMPLATE.yaml")
    p["total_timesteps"] = p2.total_timesteps
    assert from_dict(TrainConfig, p) == replace(p2, env_config=pv.ENV)


def test_a_filled_sheet_loads_and_a_wrong_one_does_not(tmp_path):
    p = tmp_path / "r1.yaml"
    d = _filled_sheet("0123456789ab")
    p.write_text(yaml.safe_dump(d))
    r = pv.load_round(p)
    assert r.seeds.runs == ("cell_place_v2_r1_seed0", "cell_place_v2_r1_seed1",
                            "cell_place_v2_r1_seed2") and r.pilot.run == pv.pilot_run()
    for change, why in ((("pool", "digest", pv.V42_POOL_DIGEST), "v4.2's pool"),
                        (("seeds", "steps", 2_000_000), "pilot's length"),
                        (("pool", "path", "data/handoff/cell_place_handoffs_train_v2.json"),
                         "pool"),
                        (("c2", "clamp_axes", "z"), "C2 clamp"),
                        (("c2", "clamp_axes", "xz"), "C2 clamp"),
                        (("c2", "clamp_axes", "x"), "C2 clamp"),
                        (("c2", "zo_z_range_mm", [-0.5, -4.0]), "Zo z range"),
                        (("resources", "max_trainings", 3), "at most 2"),
                        (("resources", "per_run_gb", 2), "3.5 GB a run")):
        bad = _filled_sheet("0123456789ab")
        bad[change[0]][change[1]] = change[2]
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError, match=why):
            pv.load_round(p)


def test_the_preregistration_text():
    assert pv.prereg_problems(APPROVED) == []
    bad = pv.prereg_problems(DRAFT_TEXT)
    assert any("first line" in b for b in bad) and any("DRAFT" in b for b in bad)
    assert any("AFTER READINGS" in b for b in bad)
    assert any("marker" in b for b in pv.prereg_problems(APPROVED + "x `[[TO DECIDE: y]]`\n"))
    real = subprocess.run(["git", "-C", str(ROOT), "show",
                           "v44-candidates:docs/v4_4_preregistration_DRAFT.md"],
                          capture_output=True, text=True)
    if real.returncode == 0:      # the real draft is refused as it stands
        assert len(pv.prereg_problems(real.stdout)) > 3


# --- the launcher, rehearsed ----------------------------------------------------------------------
def test_the_rehearsal_passes_and_prints_the_commands(rig):
    rc, out = dry(rig)
    assert rc == 0, out
    assert "DRY RUN: every check passed; nothing launched" in out
    assert "100.0 GB available, 6.5 needed (3.5 a run x 1 + 3.0 free)" in out
    assert (f"/usr/bin/time -v .venv/bin/python scripts/train.py --config "
            f"configs/cell_place_v2_ppo_pilot.yaml --seed 0 --name cell_place_v2_r1_pilot_seed0 "
            f"--runs-dir {rig['runs']}") in out
    assert sorted(p.name for p in rig["logs"].iterdir()) == ["GO_PLACE_V2_R1"]   # nothing written


def test_refuses_without_the_go(rig):
    (rig["logs"] / "GO_PLACE_V2_R1").unlink()
    refused(rig, "no GO marker")


def test_refuses_a_go_for_another_commit(rig):
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {'0' * 40}\n")
    refused(rig, "is not the approved")


def test_refuses_the_draft_preregistration(rig):
    repo = rig["repo"]
    _git(repo, "mv", pv.PREREG, pv.PREREG_DRAFT)
    (repo / pv.PREREG_DRAFT).write_text(DRAFT_TEXT)
    head = _commit(repo, "back to the draft")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {head}\npilot {head}\n")
    out = refused(rig, "no docs/v4_4_preregistration.md at HEAD")
    assert "docs/v4_4_preregistration_DRAFT.md is still in the tree" in out


def test_refuses_a_preregistration_with_its_draft_banner(rig):
    (rig["repo"] / pv.PREREG).write_text(DRAFT_TEXT)
    head = _commit(rig["repo"], "banner")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {head}\npilot {head}\n")
    out = refused(rig, "a DRAFT heading or banner")
    assert "'nothing may run against it'" in out


def test_refuses_a_preregistration_changed_after_its_approval(rig):
    (rig["repo"] / pv.PREREG).write_text(APPROVED + "\nedited later\n")
    head = _commit(rig["repo"], "edit")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    refused(rig, "not the marker's prereg")


def test_refuses_a_placeholder_left_in_the_round_sheet(rig):
    sheet = rig["repo"] / pv.ROUND_SHEET
    d = _yaml(sheet)
    d["c2"]["clamp_axes"] = "[[AFTER READINGS: R2 decides]]"
    sheet.write_text(yaml.safe_dump(d))
    head = _commit(rig["repo"], "placeholder")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    refused(rig, "unfilled placeholders")


def test_refuses_a_placeholder_left_in_the_pilot_config(rig):
    shutil.copy(ROOT / "configs" / "cell_place_v2_ppo_pilot_TEMPLATE.yaml", rig["repo"] / pv.PILOT)
    head = _commit(rig["repo"], "template as is")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    refused(rig, "pilot config configs/cell_place_v2_ppo_pilot.yaml does not load")


def test_refuses_a_pool_whose_z_range_is_not_the_sheets(rig):
    sheet = rig["repo"] / pv.ROUND_SHEET
    d = _yaml(sheet)
    d["c2"]["zo_z_range_mm"] = [-4.5, -0.5]
    sheet.write_text(yaml.safe_dump(d))
    head = _commit(rig["repo"], "another range")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    refused(rig, "c2.zo_z_range_mm")


def test_refuses_an_env_without_the_zo_clamp(rig):
    env = rig["repo"] / pv.ENV
    env.write_text(env.read_text().replace("obs_z_clamp_pool: data", "# obs_z_clamp_pool: data"))
    head = _commit(rig["repo"], "no Zo")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    refused(rig, "obs_z_clamp_pool None")


def test_refuses_a_dirty_tree(rig):
    with open(rig["repo"] / pv.ENV, "a") as f:
        f.write("# edited\n")
    refused(rig, "the tree is dirty")


def test_refuses_an_existing_run_dir_or_log(rig):
    (rig["runs"] / "cell_place_v2_r1_pilot_seed0").mkdir()
    refused(rig, "run dir")
    shutil.rmtree(rig["runs"] / "cell_place_v2_r1_pilot_seed0")
    (rig["logs"] / "cell_place_v2_r1_pilot_seed0.log").write_text("")
    refused(rig, "log")


def test_refuses_a_second_launch(rig):
    (rig["logs"] / "pilot.started").write_text("earlier\n")
    refused(rig, "already launched once")


def test_refuses_over_two_trainings_or_short_memory(rig):
    refused(rig, "would be over 2 at once", trainings="2")
    refused(rig, "6.0 GB available, 6.5 needed", mem="6")       # 3.5 a run + 3 free
    out = refused(rig, "9.5 GB available, 10.0 needed", mode="seeds", mem="9.5")
    assert "the pilot was never launched" in out


def test_seeds_refused_before_the_pilot(rig):
    out = refused(rig, "the pilot was never launched", mode="seeds")
    assert "the pilot's chain is not done" in out


def test_overrides_are_for_dry_runs_only(rig):
    p = subprocess.run(["bash", str(LAUNCHER), "pilot", "--repo", str(rig["repo"])],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 3 and "are for --dry-run only" in p.stdout


def test_a_real_launch_without_the_go_refuses_and_writes_nothing():
    logs = Path.home() / "scratch" / "logs" / "v44_place_v2_r1"
    if (logs / "GO_PLACE_V2_R1").exists():
        pytest.skip("the real GO marker exists: never exercise a real launch then")
    before = sorted(logs.iterdir()) if logs.exists() else None
    p = subprocess.run(["bash", str(LAUNCHER), "pilot"], capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 3, p.stdout
    assert "no GO marker" in p.stdout and "no further checks without the go" in p.stdout
    assert (sorted(logs.iterdir()) if logs.exists() else None) == before
