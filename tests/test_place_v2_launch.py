"""v4.4 plumbing (docs/v4_4_code_notes.md; NOT pre-registered): place v2 round 1's templates, its
round sheet (polypanda.training.place_v2_round) and its guarded launcher (scripts/
launch_place_v2.sh). Refusals and --dry-run only: nothing is trained, launched or written outside
tmp_path. The launcher is rehearsed on a throwaway git repo that passes every check; each test
then breaks one thing. The values filled in here are the rehearsal's, not the round's."""

from __future__ import annotations

import ctypes.util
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
# section 11 (0002): the literal first line, above the title, without emphasis
APPROVED = ("Approved by the user on 2026-12-20, as drafted.\n\n"
            "# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
            "## 0. Rules\n\nBinding.\n")
# v4.2's form, an italic line under the title: refused by every guard (tools11)
ITALIC = ("# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
          "*Approved by the user on 2026-12-20, as drafted.*\n\n## 0. Rules\n\nBinding.\n")
REHEARSAL_Z_MM = (-4.0, -0.5)      # the rehearsal pool's belief z (mm)
DRAFT_TEXT = ("# v4.4 pre-registration DRAFT: place v2\n\n> **DRAFT: not yet pre-registered; "
              "nothing may run against it.**\n\n- level `[[AFTER READINGS: R2]]`\n")
CANDIDATE_BANNER = ("> **CANDIDATE for the user's approval as the v4.4 pre-registration; nothing "
                    "may run against it until the user approves it and a GO marker names this "
                    "commit.**")
CANDIDATE_TEXT = ("# v4.4 pre-registration: place v2, unload v2 and the chain\n\n"
                  f"{CANDIDATE_BANNER}\n\n## 0. Rules\n\nBinding once approved.\n")
# docs/v4_4_preregistration_DRAFT.md on v44-candidates since 20918fa: a one-line pointer
SUPERSEDED_DRAFT = ("# Superseded: the candidate pre-registration is "
                    "[v4_4_preregistration.md](v4_4_preregistration.md); this working file is kept "
                    "for its history only.\n")


def _from_candidates(path: str) -> str:
    """`path` on the v44-candidates branch (read only, `git show`), or skip: the branch is local
    to the development machine (not on CI)."""
    p = subprocess.run(["git", "-C", str(ROOT), "show", f"v44-candidates:{path}"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        pytest.skip(f"no v44-candidates:{path} here")
    return p.stdout


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _filled_sheet(digest: str) -> dict:
    d = _yaml(TEMPLATE)
    d["pilot"]["low_z"]["z_mm"] = -4.0
    d["pilot"]["corner"]["gates"] = False
    d["pool"].update(digest=digest, n=1200, seed=790000, offcentre_share=0.5, topups=150,
                     z_range_mm=[-7.0, 22.0])      # section 3's exact values (v44-code5)
    d["c2"]["zo_z_range_mm"] = list(REHEARSAL_Z_MM)
    return d


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo: Path, msg: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


# the ledger the launcher asks (v44_ledger may; tools5): the bias check passed, the sets drawn
LEDGER_OPEN = ({"kind": "bias", "verdict": "PASS"},
               {"kind": "drawn", "verdict": None, "ref": "rehearsal"})
# the pilot's probes the launcher runs after the pilot's training (tools5), committed
PROBE_FILES = ("scripts/run_place_v2_pilot_probes.py", "probes/place_v2_low_z.py",
               "probes/pr1_probe_ckpt.py")


def write_ledger(path: Path, *events) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in (*LEDGER_OPEN, *events)))
    return path


@pytest.fixture
def rig(tmp_path):
    return make_rig(tmp_path)


def make_rig(tmp_path):
    """A throwaway repo on the branch with every file the launcher wants, the GO marker, the
    ledger, empty runs and logs dirs."""
    repo, logs, runs = tmp_path / "repo", tmp_path / "logs", tmp_path / "runs"
    for d in (repo / "configs", repo / "docs", repo / "data" / "handoff", repo / "scripts",
              repo / "probes", logs, runs):
        d.mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src")
    for rel in PROBE_FILES:
        shutil.copy(ROOT / rel, repo / rel)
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
    _git(tmp_path, "init", "-q", "-b", "v44-code", str(repo))
    _git(repo, "config", "user.email", "rehearsal@example.invalid")
    _git(repo, "config", "user.name", "rehearsal")
    head = _commit(repo, "rehearsal")
    (logs / "GO_PLACE_V2_R1").write_text(f"prereg {head}\npilot {head}\nseeds {head}\n")
    ledger = write_ledger(tmp_path / "ledger.jsonl")
    return {"repo": repo, "logs": logs, "runs": runs, "head": head, "ledger": ledger}

# the dry runs import MuJoCo but render nothing: EGL, as the launches use, only where installed
# (GitHub's runner has none, and the import fails there with it)
GL = {"MUJOCO_GL": "egl"} if ctypes.util.find_library("EGL") else {}


def dry(rig, mode="pilot", *extra, mem="100", trainings="0"):
    cmd = ["bash", str(LAUNCHER), mode, "--dry-run", "--repo", str(rig["repo"]),
           "--logs", str(rig["logs"]), "--runs", str(rig["runs"]), "--python", sys.executable,
           "--mem-gb", mem, *(["--trainings", trainings] if trainings is not None else []),
           "--ledger", str(rig["ledger"]), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       env={**GL, **os.environ})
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


@pytest.mark.parametrize("path, value", [
    (("pool", "n"), 1199), (("pool", "n"), 600), (("pool", "offcentre_share"), 0.45),
    (("pool", "topups"), 149), (("pool", "topups"), 0), (("pool", "seed"), 790001),
    (("pool", "z_range_mm"), [-6.5, 22.0]), (("pool", "x_range_mm"), [-4.0, 4.0]),
    (("pool", "topup_below_z_mm"), -2.5),
    (("pilot", "steps"), 999_999), (("pilot", "round2_gate"), "docs/v4_2_place_r2.md"),
    (("pilot", "low_z", "z_mm"), -3.5), (("pilot", "low_z", "x_mm"), 0.5),
    (("pilot", "low_z", "min_placed"), 90), (("pilot", "low_z", "episodes"), 99),
    (("pilot", "low_z", "reset_seeds"), [782001, 782100]),
    (("pilot", "low_z", "deterministic"), False),
    (("pilot", "corner", "x_mm"), 4.0), (("pilot", "corner", "z_mm"), -2.0),
    (("pilot", "corner", "episodes"), 49), (("pilot", "corner", "reset_seeds"), [782100, 782148]),
    (("pilot", "corner", "gates"), True),
    (("resources", "per_run_gb"), 4.0), (("resources", "reserve_gb"), 4),
    (("resources", "max_trainings"), 1)])
def test_the_sheet_holds_section_3s_exact_values(tmp_path, path, value):
    """S5 (the final check): a value in range but not section 3's own is refused (v44-code5)."""
    d = _filled_sheet("0123456789ab")
    assert pv.pinned_problems(pv.from_dict(pv.PlaceV2Round, d)) == []
    node = d
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    if path == ("pilot", "steps"):
        d["seeds"]["steps"] = value                  # the seeds' length follows: still refused
    p = tmp_path / "r1.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match="not section [39]'s"):
        pv.load_round(p)


def test_the_sheets_exact_values_take_int_or_float():
    d = _filled_sheet("0123456789ab")
    d["pool"].update(n=1200.0, offcentre_share=0.50, z_range_mm=[-7, 22])
    d["resources"]["reserve_gb"] = 3.0
    assert pv.pinned_problems(pv.from_dict(pv.PlaceV2Round, d)) == []
    d["pilot"]["corner"]["gates"] = 0                 # false, but not a bool: refused
    assert pv.pinned_problems(pv.from_dict(pv.PlaceV2Round, d))


def test_the_preregistration_text():
    assert pv.prereg_problems(APPROVED) == []
    bad = pv.prereg_problems(DRAFT_TEXT)
    assert any("first line" in b for b in bad) and any("DRAFT" in b for b in bad)
    assert any("AFTER READINGS" in b for b in bad)
    assert any("marker" in b for b in pv.prereg_problems(APPROVED + "x `[[TO DECIDE: y]]`\n"))
    bad = pv.prereg_problems(CANDIDATE_TEXT)
    assert any("first line" in b for b in bad) and any("CANDIDATE" in b for b in bad)
    # approved, but the candidate's banner left in: still refused
    approved_with_banner = APPROVED.replace("\n\n## 0.", f"\n\n{CANDIDATE_BANNER}\n\n## 0.")
    bad = pv.prereg_problems(approved_with_banner)
    assert not any("first line" in b for b in bad) and any("CANDIDATE" in b for b in bad)
    # the approval checklist naming the banner is not a banner
    assert pv.prereg_problems(APPROVED + "- [x] the CANDIDATE banner is removed.\n") == []


def test_the_candidate_preregistration_and_the_code_agree(tmp_path):
    """docs/v4_4_preregistration.md on v44-candidates (07e43fe: the CANDIDATE; the DRAFT file is
    a one-line pointer to it): refused as it stands while a candidate, and its decisions of
    2026-12-12 are what the code, the templates and the launcher hold."""
    from polypanda.control import cell_actors as ca
    from polypanda.evaluation import v44_seeds

    text = _from_candidates(pv.PREREG)
    flat = " ".join(text.replace("−", "-").split())      # its minus signs as "-"
    if "**CANDIDATE" in text:          # until the user approves it: refused, banner and all
        bad = pv.prereg_problems(text)
        assert any("first line" in b for b in bad), bad
        assert any("CANDIDATE heading or banner" in b for b in bad), bad
        assert any("nothing may run against it" in b for b in bad), bad
    else:                              # approved: the launcher's content check passes it
        assert pv.prereg_problems(text) == []
    pointer = _from_candidates(pv.PREREG_DRAFT)
    assert [ln for ln in pointer.splitlines() if ln.strip()] == [pointer.strip()]
    assert pointer.startswith("# Superseded:") and "v4_4_preregistration.md" in pointer

    t = _yaml(TEMPLATE)
    # C2: x keeps v4.2's clip (to the pool's range), z clipped in the policy's input only ("zo")
    assert "x keeps v4.2's clip unchanged, only z is input-only" in flat
    assert "with an input-only (Zo-style) z clamp built into place v2" in flat
    assert "the release interlock reads the unclipped z" in flat
    assert pv.C2_AXES == t["c2"]["clamp_axes"] == "x+zo" and t["c2"]["range_from"] == "pool"
    c2 = ca.PlaceClamp.parse(pv.C2_AXES)
    assert (c2.x, c2.z, c2.zo) == (True, False, True)
    # the (iii) baseline arm: the locked v4.2 place, x as v4.2 and z in its input only, its own
    # pool's ranges; reported, never the learned result
    assert "The locked v4.2 place + a z input-only clamp, x as v4.2" in flat
    assert ("(its clip, -0.114 to +0.135 mm, unchanged; z clipped for the input only to its "
            "pool's -2.199 to -0.283 mm") in flat
    assert "**Baseline arm:**" in flat and "never the learned result" in flat
    arm = ca.ZoBaselinePlace(ca.BASELINE_ZO + "run:runs/rehearsal@final")
    assert (arm.clamp.x, arm.clamp.z, arm.clamp.zo) == (True, False, True) and not arm.learned
    for axis, want in ((0, (-0.114, 0.135)), (2, (-2.199, -0.283))):
        lo, hi = ca.place_clamp_range(ca.PLACE_CLAMP_POOL, axis)
        assert (round(lo * 1000, 3), round(hi * 1000, 3)) == want
    # the pool: 1,200 hand-offs about 50/50, the builder seeded at 790000, about 150 top-ups
    # below -2 mm, realized -7 to +22 mm along the fingers and +-5 mm along the pads
    assert f"**The pool** `{pv.POOL}`" in flat
    for fact in ("**1,200 hand-offs**, about 50/50", "the builder seeded at **790000**",
                 "**About 150 top-ups** below -2 mm", "**-7 to +22 mm** along the fingers",
                 "**±5 mm** along the pads", "pool 790000+"):
        assert fact in flat, fact
    q = t["pool"]
    assert pv.POOL_STREAMS[0] == v44_seeds.POOL_STREAMS[0] == q["offcentre_streams_from"] == 790000
    assert q["path"] == pv.POOL and q["x_range_mm"] == [-5.0, 5.0] and q["z_range_mm"][1] == 22.0
    assert q["topup_below_z_mm"] == -2.0 and q["pad_correction_mm"] == "weld"
    # the pilot: seed 0, 1M steps, 95/100 at z -4 mm (782000-782099), the corner reported
    # (782100-782149); the seeds train its length
    for fact in (f"**Pilot** (seed 0, `{pv.pilot_run()}`, **1M steps**",
                 "the seeds train the pilot's length (1M)",
                 "**Seeds:** `cell_place_v2_r1_seed{0,1,2}`, 1M steps each",
                 "at least **95/100 placed**, each moved to a target of **z -4 mm**",
                 "reset seeds 782000-782099",
                 "the corner x -4 / z -3 mm, 50 episodes (782100-782149)",
                 "Reported, not gating", "place v2 pilot 782000-782149",
                 "bias check 780000-780199"):
        assert fact in flat, fact
    p = t["pilot"]
    assert p["steps"] == t["seeds"]["steps"] == 1_000_000 and p["run"] == pv.pilot_run()
    assert (p["low_z"]["min_placed"], p["low_z"]["episodes"], p["low_z"]["x_mm"]) == (95, 100, 0.0)
    assert p["low_z"]["reset_seeds"] == [782000, 782099]
    assert (p["corner"]["x_mm"], p["corner"]["z_mm"], p["corner"]["episodes"]) == (-4.0, -3.0, 50)
    assert p["corner"]["reset_seeds"] == [782100, 782149]
    assert pv.PILOT_RESETS == (782000, 782149) and v44_seeds.BIAS_CHECK == (780000, 780199)
    # resources: two at once at most, 3.5 GB each plus 3 GB free
    # (effdc3c, the final review: "processes" became "jobs ... as v44_jobs counts them")
    assert ("At most two processes at once, budgeted at **3.5 GB each plus 3 GB free**" in flat
            or ("At most two jobs at once on the machine" in flat
                and "budgeted at **3.5 GB each plus 3 GB free**" in flat))
    assert t["resources"] == {"per_run_gb": 3.5, "reserve_gb": 3, "max_trainings": 2}
    assert "PER_RUN_MB=3584; RESERVE_MB=3072; MAX_TRAININGS=2" in LAUNCHER.read_text()
    # the decisions the template still leaves as placeholders load as the candidate gives them
    d = _filled_sheet("0123456789ab")
    d["pilot"]["low_z"]["z_mm"] = -4.0
    d["pilot"]["corner"]["gates"] = False
    d["pool"].update(n=1200, seed=790000, offcentre_share=0.5, topups=150,
                     z_range_mm=[-7.0, 22.0])
    sheet = tmp_path / "r1.yaml"
    sheet.write_text(yaml.safe_dump(d))
    r = pv.load_round(sheet)
    got = (r.pool.n, r.pool.seed, r.pool.topups, r.pilot.corner.gates)
    assert got == (1200, 790000, 150, False)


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


def test_the_rehearsal_runs_the_pilots_probes_after_its_training(rig):
    """tools5: the pilot's chain trains, then runs the probes' runner with the round; the ledger
    is asked (v44_ledger may) and polypanda imports from the checkout's src."""
    rc, out = dry(rig)
    assert rc == 0, out
    assert (f"then: PYTHONPATH={rig['repo']}/src .venv/bin/python "
            "scripts/run_place_v2_pilot_probes.py --run "
            f"{rig['runs']}/cell_place_v2_r1_pilot_seed0 --round 1 --out-dir "
            f"{rig['logs']}/pilot_probes") in out
    assert "ok: the ledger lets place_v2 round 1's pilot start" in out
    assert "ok: polypanda from" in out
    assert "committed: scripts/run_place_v2_pilot_probes.py" in out


def test_refuses_what_the_ledger_does_not_allow(rig):
    rig["ledger"].write_text("")
    refused(rig, "the bias check has not passed")
    write_ledger(rig["ledger"], {"kind": "pilot", "skill": "place_v2", "round": 1,
                                 "verdict": "NO-GO"})
    refused(rig, "round 1, but place_v2's current round is 2")
    out = refused(rig, "REFUSE: place_v2 round 1 seeds: round 1, but place_v2's current round "
                       "is 2", mode="seeds")
    assert "the pilot was never launched" in out


def test_refuses_a_pilot_probes_dir_before_the_pilot(rig):
    (rig["logs"] / "pilot_probes").mkdir()
    refused(rig, "pilot_probes exists before the pilot")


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


@pytest.mark.parametrize("approved", [False, True])
def test_refuses_a_candidate_preregistration(rig, approved):
    """The candidate (v44-candidates 20918fa) is refused; so is an approved text that kept its
    CANDIDATE banner: only the user-approved final, with neither banner, passes."""
    text = (APPROVED.replace("\n\n## 0.", f"\n\n{CANDIDATE_BANNER}\n\n## 0.") if approved
            else CANDIDATE_TEXT)
    (rig["repo"] / pv.PREREG).write_text(text)
    head = _commit(rig["repo"], "candidate")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {head}\npilot {head}\n")
    out = refused(rig, "a CANDIDATE heading or banner")
    assert "has a DRAFT or CANDIDATE heading or banner: only the user-approved final runs" in out
    assert ("no 'Approved by the user" in out) != approved


def test_refuses_the_italic_approval_line_under_the_title(rig):
    """Section 11 (0002): one form, the literal first line above the title, without emphasis;
    v4.2's italic line under the title, which this launcher used to take, is refused (as the set
    drawing refuses it: tests/test_v44_approval_line.py)."""
    (rig["repo"] / pv.PREREG).write_text(ITALIC)
    head = _commit(rig["repo"], "italic approval")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {head}\npilot {head}\n")
    refused(rig, "no 'Approved by the user on YYYY-MM-DD' as its first line")


def test_the_superseded_draft_pointer_beside_the_final_passes(rig):
    """The old DRAFT file kept as v44-candidates keeps it, a one-line 'Superseded' pointer, does
    not refuse the approved final; a DRAFT file with more in it still does."""
    repo = rig["repo"]
    try:
        pointer = _from_candidates(pv.PREREG_DRAFT)
    except pytest.skip.Exception:
        pointer = SUPERSEDED_DRAFT
    (repo / pv.PREREG_DRAFT).write_text(pointer)
    head = _commit(repo, "the superseded pointer")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    rc, out = dry(rig)
    assert rc == 0, out
    assert "is only the one-line 'Superseded' pointer to docs/v4_4_preregistration.md" in out
    (repo / pv.PREREG_DRAFT).write_text(pointer + "\n## 3. Place v2\n\nthe old text\n")
    head = _commit(repo, "more than the pointer")
    (rig["logs"] / "GO_PLACE_V2_R1").write_text(f"prereg {rig['head']}\npilot {head}\n")
    refused(rig, "docs/v4_4_preregistration_DRAFT.md is still in the tree (more than the one-line")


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


def test_the_cap_counts_every_job_not_only_trainings(rig):
    """Section 9's cap (two processes, shared with v4.3) counts trainings, evaluations, probes and
    cell shifts (polypanda.training.v44_jobs), each once; here the machine's jobs are counted with
    a pattern no process matches, and `--jobs` is `--trainings`' name for the same override."""
    rc, out = dry(rig, "pilot", "--job-pattern", r"no_such_script_v44\.py", trainings=None)
    assert rc == 0 and "ok: 0 jobs running, 1 more at once: at most 2" in out, out
    refused(rig, "2 jobs running and 1 more would be over 2 at once", trainings="2")
    text = LAUNCHER.read_text()
    assert "polypanda.training.v44_jobs count" in text
    assert 'pgrep -fc "scripts/train.py"' not in text


def test_seeds_refused_before_the_pilot(rig):
    out = refused(rig, "the pilot was never launched", mode="seeds")
    assert "the pilot's chain is not done" in out


def test_overrides_are_for_dry_runs_only(rig):
    p = subprocess.run(["bash", str(LAUNCHER), "pilot", "--repo", str(rig["repo"])],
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
    assert f"GO {home}/scratch/logs/v44_place_v2_r1/GO_PLACE_V2_R1," in p.stdout
    assert f"logs {home}/scratch/logs/v44_place_v2_r1," in p.stdout
    assert sorted(home.rglob("*")) == []
