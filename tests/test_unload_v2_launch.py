"""v4.4 plumbing (NOT pre-registered): unload v2 round 1's configs, B2's as brought from
v42-unload-r2, the round sheet (polypanda.training.unload_v2_round) and the guarded launcher
(scripts/launch_unload_v2.sh). Refusals and --dry-run only: nothing is trained, launched or
written outside tmp_path. The launcher is rehearsed on a throwaway git repo that passes every
check (its G, its sweep reading and its ledger are the rehearsal's, not the round's); each test
then breaks one thing."""

from __future__ import annotations

import ctypes.util
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from polypanda.config import from_dict, placeholders
from polypanda.environments.cell_unload import CellUnloadConfig
from polypanda.training import unload_v2_round as uv
from polypanda.training.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch_unload_v2.sh"
# section 11 (0002): the literal first line, above the title, without emphasis
APPROVED = ("Approved by the user on 2026-12-20, as drafted.\n\n"
            "# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
            "## 0. Rules\n\nBinding.\n")
# v4.2's form, an italic line under the title: refused by every guard (tools11)
ITALIC = ("# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
          "*Approved by the user on 2026-12-20, as drafted.*\n\n## 0. Rules\n\nBinding.\n")
CANDIDATE_TEXT = ("# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
                  "> **CANDIDATE for the user's approval as the v4.4 pre-registration; nothing "
                  "may run against it until the user approves it.**\n\n## 0. Rules\n")
REHEARSAL_G_MM = -1.5
G_READING = "results/v4/v44_unload_g/rehearsal_g_sweep.json"


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _filled_sheet(g_mm=REHEARSAL_G_MM, reading=G_READING) -> dict:
    d = _yaml(ROOT / uv.SHEET_TEMPLATE)
    d["g"] = {"mm": g_mm, "reading": reading}
    return d


def _filled_env(g_mm=REHEARSAL_G_MM) -> dict:
    return uv.env_expected(_yaml(ROOT / uv.ENV_TEMPLATE), g_mm)


def _g_reading(g_mm=REHEARSAL_G_MM, verdict="G") -> dict:
    return {"what": "a rehearsal's stand-in of scripts/measure_unload_g.py's output",
            "reading": {"verdict": verdict, "G_mm": g_mm if verdict == "G" else None,
                        "G_m": g_mm / 1000.0, "sweep": []}}


# --- B2's configs ---------------------------------------------------------------------------------
def test_b2s_configs_are_v42_unload_r2s_byte_for_byte():
    """Section 4: configs/cell_unload_v2.yaml = cell_unload_r3b2.yaml from v42-unload-r2, sha256
    recorded. The files here, the recorded sha256 and the branch's own bytes agree."""
    assert uv.b2_problems(ROOT) == []
    for rel, want in uv.B2_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want
        p = subprocess.run(["git", "-C", str(ROOT), "show", f"{uv.B2_BRANCH}:{rel}"],
                           capture_output=True)
        if p.returncode != 0:
            pytest.skip(f"no {uv.B2_BRANCH}:{rel} here (the branch is local to the dev machine)")
        assert p.stdout == (ROOT / rel).read_bytes(), rel
        assert hashlib.sha256(p.stdout).hexdigest() == want
    b = _yaml(ROOT / uv.SHEET_TEMPLATE)["b2"]
    assert (b["env_sha256"], b["ppo_sha256"]) == (uv.B2_SHA256[uv.B2_ENV], uv.B2_SHA256[uv.B2_PPO])


def test_b2_problems_catch_one_changed_byte(tmp_path):
    for rel in uv.B2_SHA256:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    assert uv.b2_problems(tmp_path) == []
    p = tmp_path / uv.B2_ENV
    p.write_text(p.read_text() + "\n")
    assert any("sha256" in b for b in uv.b2_problems(tmp_path))
    p.unlink()
    assert any("no configs/cell_unload_r3b2.yaml" in b for b in uv.b2_problems(tmp_path))


# --- the templates and the configs ----------------------------------------------------------------
def test_the_templates():
    with pytest.raises(ValueError, match="AFTER G"):
        uv.load_round(ROOT / uv.SHEET_TEMPLATE)
    left = placeholders(_yaml(ROOT / uv.SHEET_TEMPLATE))
    assert sorted(p.split(":")[0] for p in left) == ["g.mm", "g.reading"]
    with pytest.raises(ValueError, match="AFTER G"):
        CellUnloadConfig.from_yaml(ROOT / uv.ENV_TEMPLATE)
    assert [p.split(":")[0] for p in placeholders(_yaml(ROOT / uv.ENV_TEMPLATE))] == [
        "action.grip_high"]
    b2t = TrainConfig.from_yaml(ROOT / uv.B2_PPO)
    t = TrainConfig.from_yaml(ROOT / uv.PPO_TEMPLATE)
    assert uv.ppo_problems(t, b2t) == []
    assert t.total_timesteps == uv.STEPS == 4_000_000 and t.env_config == uv.ENV


def test_the_filled_env_is_b2_with_section_4s_change():
    b2 = CellUnloadConfig.from_yaml(ROOT / uv.B2_ENV)
    env = from_dict(CellUnloadConfig, _filled_env())
    assert uv.env_problems(env, b2, REHEARSAL_G_MM) == []
    assert env.action.grip_high == pytest.approx(-0.0015)
    for change, why in (
            (dict(reward=replace(env.reward, success=10.0)), "reward.success"),
            (dict(reward=replace(env.reward, twist=0.0)), "reward.twist"),
            (dict(reward=replace(env.reward, twist_cap=None)), "reward.twist_cap"),
            (dict(reward=replace(env.reward, handoff_z_mode="linear")), "handoff_z_mode"),
            (dict(reward=replace(env.reward, centre=1.0)), "more than G"),
            (dict(horizon=301), "more than G"),
            (dict(action=replace(env.action, grip_high=0.002)), "not G")):
        assert any(why in b for b in uv.env_problems(replace(env, **change), b2,
                                                     REHEARSAL_G_MM)), why


@pytest.mark.parametrize("g, ok", [(20.0, True), (0.0, True), (-5.0, True), (-1.5, True),
                                   (20.5, False), (-5.5, False), (0.3, False), ("x", False)])
def test_g_on_the_grid_within_the_window(g, ok):
    assert (uv.g_problems(g) == []) is ok


def test_the_g_reading():
    assert uv.g_reading_problems(_g_reading(), REHEARSAL_G_MM) == []
    assert any("not the round sheet's" in b for b in uv.g_reading_problems(_g_reading(-1.0),
                                                                          REHEARSAL_G_MM))
    for v in ("BELOW_WINDOW", "NONE_QUALIFIES", "INCOMPLETE", None):
        assert any("verdict" in b for b in uv.g_reading_problems(_g_reading(verdict=v), -1.5))
    reh = {**_g_reading(), "rehearsal": True}
    assert any("rehearsal" in b for b in uv.g_reading_problems(reh, REHEARSAL_G_MM))


def test_a_filled_sheet_loads_and_a_wrong_one_does_not(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(_filled_sheet()))
    r = uv.load_round(p)
    assert r.pilot.run == "cell_unload_v2_r1_pilot_seed0" and r.seeds.runs == tuple(
        f"cell_unload_v2_r1_seed{s}" for s in (0, 1, 2))
    for keys, value, why in ((("g", "mm"), 0.3, "0.5 mm grid"),
                             (("g", "mm"), 21.0, "window"),
                             (("pilot", "steps"), 2_000_000, "pilot"),
                             (("seeds", "seeds"), [0, 1], "seeds"),
                             (("b2", "env_sha256"), "0" * 64, "sha256"),
                             (("resources", "max_processes"), 3, "at most 2"),
                             (("resources", "per_process_gb"), 2.0, "3.5 GB")):
        d = _filled_sheet()
        d[keys[0]][keys[1]] = value
        p.write_text(yaml.safe_dump(d))
        with pytest.raises(ValueError, match=why):
            uv.load_round(p)


# --- the launcher, rehearsed ----------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo: Path, msg: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "rehearsal"}


@pytest.fixture
def rig(tmp_path):
    """A throwaway repo with every file the launcher wants, the GO marker, a ledger at the point
    where unload v2's round-1 pilot may start, empty runs and logs dirs."""
    repo, logs, runs = tmp_path / "repo", tmp_path / "logs", tmp_path / "runs"
    for d in (repo / "configs", repo / "docs", repo / "scripts", repo / Path(G_READING).parent,
              logs, runs):
        d.mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src")
    for rel in (uv.B2_ENV, uv.B2_PPO, uv.ENV_TEMPLATE):
        shutil.copy(ROOT / rel, repo / rel)
    shutil.copy(ROOT / uv.PPO_TEMPLATE, repo / uv.PPO)
    shutil.copy(ROOT / "scripts" / "run_unload_v2_pilot_probes.py", repo / "scripts")
    (repo / uv.ENV).write_text(yaml.safe_dump(_filled_env()))
    (repo / uv.ROUND_SHEET).write_text(yaml.safe_dump(_filled_sheet()))
    (repo / G_READING).write_text(json.dumps(_g_reading()))
    (repo / uv.PREREG).write_text(APPROVED)
    _git(tmp_path, "init", "-q", "-b", "v44-code", str(repo))
    _git(repo, "config", "user.email", "rehearsal@example.invalid")
    _git(repo, "config", "user.name", "rehearsal")
    head = _commit(repo, "rehearsal")
    go = tmp_path / "GO_UNLOAD_V2_R1"
    go.write_text(f"prereg {head}\npilot {head}\nseeds {head}\n")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN)))
    return {"repo": repo, "logs": logs, "runs": runs, "head": head, "go": go, "ledger": ledger}

# the dry runs import MuJoCo but render nothing: EGL, as the launches use, only where installed
# (GitHub's runner has none, and the import fails there with it)
GL = {"MUJOCO_GL": "egl"} if ctypes.util.find_library("EGL") else {}


def dry(rig, mode="pilot", *extra, mem="100", jobs="0"):
    cmd = ["bash", str(LAUNCHER), mode, "--dry-run", "--repo", str(rig["repo"]),
           "--logs", str(rig["logs"]), "--runs", str(rig["runs"]), "--python", sys.executable,
           "--mem-gb", mem, "--go", str(rig["go"]), "--ledger", str(rig["ledger"]),
           *(["--jobs", jobs] if jobs is not None else []), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       env={**GL, **os.environ})
    return p.returncode, p.stdout + p.stderr


def refused(rig, why, mode="pilot", **kw):
    rc, out = dry(rig, mode, **kw)
    assert rc == 3, out
    assert "REFUSED: nothing launched" in out, out
    assert why in out, out
    return out


def _go(rig, **lines):
    d = {"prereg": rig["head"], "pilot": rig["head"], "seeds": rig["head"], **lines}
    rig["go"].write_text("".join(f"{k} {v}\n" for k, v in d.items() if v))


def test_the_rehearsal_passes_and_prints_the_commands(rig):
    rc, out = dry(rig)
    assert rc == 0, out
    assert "DRY RUN: every check passed; nothing launched" in out
    assert "ok: unload v2 round 1's sheet, configs, B2's and G" in out
    assert "ok: the ledger lets unload_v2 round 1's pilot start" in out
    assert f"polypanda from {ROOT / 'src' / 'polypanda'}" in out
    assert "100.0 GB available, 6.5 needed (3.5 a run x 1 + 3.0 free)" in out
    assert (f"/usr/bin/time -v .venv/bin/python scripts/train.py --config "
            f"configs/cell_unload_v2_ppo.yaml --seed 0 --name cell_unload_v2_r1_pilot_seed0 "
            f"--runs-dir {rig['runs']}") in out
    probes = ("scripts/run_unload_v2_pilot_probes.py --run "
              f"{rig['runs']}/cell_unload_v2_r1_pilot_seed0")
    assert probes in out
    assert sorted(p.name for p in rig["logs"].iterdir()) == []                 # nothing written


def test_refuses_without_the_go_or_for_another_commit(rig):
    rig["go"].unlink()
    refused(rig, "no GO marker")
    _go(rig, pilot="0" * 40)
    refused(rig, "is not the approved")
    _go(rig, prereg=None)
    refused(rig, "has no line 'prereg <full 40-hex commit>'")


@pytest.mark.parametrize("text, why", [(CANDIDATE_TEXT, "a CANDIDATE heading or banner"),
                                       (APPROVED + "x `[[FOR THE USER: y]]`\n", "a marker left"),
                                       (ITALIC, "no 'Approved by the user on YYYY-MM-DD' as its "
                                                "first line")])
def test_refuses_a_preregistration_not_approved(rig, text, why):
    (rig["repo"] / uv.PREREG).write_text(text)
    head = _commit(rig["repo"], "not approved")
    _go(rig, prereg=head, pilot=head)
    refused(rig, why)


def test_refuses_a_preregistration_changed_after_its_approval(rig):
    (rig["repo"] / uv.PREREG).write_text(APPROVED + "\nedited later\n")
    head = _commit(rig["repo"], "edit")
    _go(rig, pilot=head)
    refused(rig, "not the marker's prereg")


def test_refuses_the_g_marker_left(rig):
    shutil.copy(ROOT / uv.ENV_TEMPLATE, rig["repo"] / uv.ENV)
    head = _commit(rig["repo"], "the env template as is")
    _go(rig, pilot=head)
    refused(rig, "env config configs/cell_unload_v2.yaml does not load")


def test_refuses_an_env_not_section_4s(rig):
    d = _filled_env()
    d["reward"]["success"] = 10.0
    (rig["repo"] / uv.ENV).write_text(yaml.safe_dump(d))
    head = _commit(rig["repo"], "bonus 10")
    _go(rig, pilot=head)
    refused(rig, "reward.success 10.0, not 13.0")


def test_refuses_a_g_the_reading_does_not_give(rig):
    (rig["repo"] / G_READING).write_text(json.dumps(_g_reading(-1.0)))
    head = _commit(rig["repo"], "another G")
    _go(rig, pilot=head)
    refused(rig, "is not the round sheet's -1.5 mm")


def test_refuses_b2_changed(rig):
    p = rig["repo"] / uv.B2_PPO
    p.write_text(p.read_text().replace("n_envs: 4", "n_envs: 8"))
    head = _commit(rig["repo"], "B2 edited")
    _go(rig, pilot=head)
    refused(rig, "not v42-unload-r2's")


def test_refuses_what_the_ledger_forbids(rig):
    rig["ledger"].write_text(json.dumps(BIAS) + "\n")                           # not drawn
    refused(rig, "are not drawn and committed")
    rig["ledger"].write_text("".join(json.dumps(e) + "\n" for e in (
        BIAS, DRAWN, {"kind": "pilot", "skill": "unload_v2", "round": 1, "verdict": "NO-GO"})))
    out = refused(rig, "round 1, but unload_v2's current round is 2")
    assert "REFUSE: unload_v2 round 1 pilot" in out


def test_seeds_refused_before_a_go_pilot(rig):
    out = refused(rig, "the pilot was never launched", mode="seeds")
    assert "the pilot's chain is not done" in out
    assert "pilot has no reading in the ledger" in out
    (rig["logs"] / "pilot.started").write_text("x at y\n")
    (rig["logs"] / "chain.log").write_text("2026-12-20 00:00:00 PILOT DONE\n")
    (rig["runs"] / "cell_unload_v2_r1_pilot_seed0").mkdir()
    (rig["runs"] / "cell_unload_v2_r1_pilot_seed0" / "final_model.zip").write_text("")
    with open(rig["ledger"], "a") as f:
        f.write(json.dumps({"kind": "pilot", "skill": "unload_v2", "round": 1,
                            "verdict": "NO-GO"}) + "\n")
    refused(rig, "unload_v2's current round is 2", mode="seeds")
    rig["ledger"].write_text("".join(json.dumps(e) + "\n" for e in (
        BIAS, DRAWN, {"kind": "pilot", "skill": "unload_v2", "round": 1, "verdict": "GO"})))
    rc, out = dry(rig, "seeds", mem="100")
    assert rc == 0, out
    assert "ok: the ledger lets unload_v2 round 1's seeds start" in out
    assert "--name cell_unload_v2_r1_seed2" in out


def test_refuses_a_dirty_tree_a_second_launch_and_existing_runs(rig):
    (rig["logs"] / "pilot.started").write_text("earlier\n")
    refused(rig, "already launched once")
    (rig["logs"] / "pilot.started").unlink()
    (rig["runs"] / "cell_unload_v2_r1_pilot_seed0").mkdir()
    refused(rig, "run dir")
    shutil.rmtree(rig["runs"] / "cell_unload_v2_r1_pilot_seed0")
    with open(rig["repo"] / uv.ENV, "a") as f:
        f.write("# edited\n")
    refused(rig, "the tree is dirty")


def test_the_cap_counts_jobs_and_memory(rig):
    refused(rig, "2 jobs running and 1 more would be over 2 at once", jobs="2")
    refused(rig, "6.0 GB available, 6.5 needed", mem="6")
    # no override: the machine's jobs are counted (polypanda.training.v44_jobs), here with a
    # pattern no process matches
    rc, out = dry(rig, "pilot", "--job-pattern", r"no_such_script_v44\.py", jobs=None)
    assert rc == 0 and "ok: 0 jobs running, 1 more at once: at most 2" in out, out


def test_overrides_are_for_dry_runs_only(rig):
    p = subprocess.run(["bash", str(LAUNCHER), "pilot", "--ledger", str(rig["ledger"])],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 3 and "are for --dry-run only" in p.stdout


def test_a_real_launch_without_the_go_refuses_and_writes_nothing(tmp_path):
    """A real launch (no --dry-run, no override) with every default under a throwaway HOME: the
    GO marker, logs, ledger, runs and worktree all resolve there, so no state of the machine (a
    real GO marker included, even one written while the tests run) can make this launch
    anything (2026-12-20 test-safety audit; before, only the real marker's absence did)."""
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "V44_JOBSLOT_LOCK": str(tmp_path / "jobslot.lock")}
    p = subprocess.run(["bash", str(LAUNCHER), "pilot"], capture_output=True, text=True,
                       timeout=60, env=env)
    assert p.returncode == 3, p.stdout
    assert "no GO marker" in p.stdout and "no further checks without the go" in p.stdout
    # every default under tmp, and nothing written there
    assert f"GO {home}/scratch/logs/v44/GO_UNLOAD_V2_R1," in p.stdout
    assert f"logs {home}/scratch/logs/v44_unload_v2_r1," in p.stdout
    assert sorted(home.rglob("*")) == []
