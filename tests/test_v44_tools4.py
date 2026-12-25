"""v4.4 plumbing (NOT pre-registered), the tools4 pieces: round 2's pad window in the unload env
(inert by default), a later round's pilot gate (v44_gates.pilot_gate_problems and the pilot
reader on it), unload v2's rounds 2 and 3 (polypanda.training.unload_v2_later; the launcher's
--round, rehearsed on a throwaway repo with --dry-run), the pilot probes' runner for round 2,
and the lock reads (scripts/v44_lock_reads.py: plan, refusals, a run with a stand-in runner).
Nothing is trained or evaluated on a real set; the physics here is a few unload episodes on
throwaway reset seeds."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.config import placeholders
from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_ledger as vl
from polypanda.training import unload_v2_later as ul
from polypanda.training import unload_v2_round as uv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import test_unload_v2_launch as r1  # noqa: E402

BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "rehearsal"}
NOGO1 = {"kind": "pilot", "skill": "unload_v2", "round": 1, "verdict": "NO-GO"}


def _yaml(p):
    return yaml.safe_load(Path(p).read_text())


# --- round 2's pad window ------------------------------------------------------------------------
def _scripted(cfg, seed=553300):
    from polypanda.evaluation.cell_unload import run_actor
    e = CellUnloadEnv(cfg)
    try:
        e.reset(seed=seed, options={"episode": e.draw_episode(np.random.default_rng(seed), "TA")})
        return run_actor(e, e.standin_policy)
    finally:
        e.close()


def test_the_pad_window_is_inert_by_default_and_blocks_a_grip_off_the_pads():
    base = CellUnloadConfig().for_evaluation()
    assert base.action.grip_pad is None
    out = _scripted(base)
    assert out["success"], out
    wide = _scripted(replace(base, action=replace(base.action, grip_pad=0.5)))
    assert wide["success"] and wide["time_s"] == out["time_s"]          # wide: never binds
    shut = _scripted(replace(base, action=replace(base.action, grip_pad=1e-9)))
    assert not shut["success"] and shut["grip_blocked"] > 0 and shut["grip_closes"] == 0


# --- a later round's pilot gate ------------------------------------------------------------------
def _gate(rnd=2):
    d = _yaml(ROOT / ul.files(rnd)["gate_template"])
    d["approved"] = "approved by the user on 2026-12-21 (rehearsal)"
    return d


def test_the_gate_templates_and_a_filled_round_2_gate():
    t2, t3 = (_yaml(ROOT / ul.files(r)["gate_template"]) for r in (2, 3))
    assert placeholders(t2) and placeholders(t3)
    assert "not filled and approved" in g.pilot_gate_problems(t2)[0]
    assert g.pilot_gate_problems(_gate()) == []
    d = _gate()
    for k in ("A", "B"):                  # round 1's bars, on round 2's own seeds
        for key in ("n", "tester", "min_success", "max_present_failed"):
            assert d["probes"][k][key] == g.UNLOAD_PROBES[k][key]
    bad = copy.deepcopy(d)
    bad["probes"]["A"]["seed0"] = 780600
    assert any("outside round 2's 783000-789999" in b for b in g.pilot_gate_problems(bad))
    bad = copy.deepcopy(d)
    bad["probes"]["B"]["present0"] = 783250
    assert any("overlap" in b for b in g.pilot_gate_problems(bad))
    bad = copy.deepcopy(d)
    bad["run"] = "cell_unload_v2_r1_pilot_seed0"
    assert any("not cell_unload_v2_r2_pilot_seed0" in b for b in g.pilot_gate_problems(bad))
    # §17 B8 (decided by the user on 2026-12-19): round 3's seeds are 780730-780999, so a round 3
    # gate on round 2's seeds is refused, and round 3's template, filled, is read
    r3 = {**copy.deepcopy(d), "round": 3, "run": "cell_unload_v2_r3_pilot_seed0"}
    assert any("outside round 3's 780730-780999" in b for b in g.pilot_gate_problems(r3))
    assert g.pilot_gate_problems(_gate(3)) == []
    assert "round 1's is section 4's" in g.pilot_gate_problems({**d, "round": 1})[0]


def _probe2(k, gate, fail=()):
    w = gate["probes"][k]
    run = "run:runs/cell_unload_v2_r2_pilot_seed0@final"
    P = [{"i": i, "success": i not in fail, "failure": "not_held" if i in fail else None,
          "time_s": 8.0, "grip_belief_mm": None if i in fail else [0.1, 0.0, 1.0],
          "peak_force": 20.0, "tester": w["tester"] or ("TA", "TB", "TC")[i % 3]}
         for i in range(w["n"])]
    S = [{"i": i, "success": True, "time_s": 9.5, "peak_force": 20.0} for i in range(w["n"])]
    probe = {"summary": {"spec": run.removeprefix("run:"), "n": w["n"], "seed0": w["seed0"],
                         "tester": w["tester"],
                         "script_env": {"config": g.UNLOAD_SCRIPT_ENV,
                                        "sha256": uv.B2_SHA256[uv.B2_ENV][:16],
                                        "grip_high_m": 0.02},
                         "paired": {"U2_time": {"all": {"median_s": -1.5, "ci95_s": [-1.6, -1.4],
                                                        "n": w["n"]}}}},
             "policy_rows": P, "script_rows": S}
    rows = []
    for r in P:
        row = {"i": r["i"], "reset_seed": w["seed0"] + r["i"], "present_seed": w["present0"]
               + r["i"], "tester": r["tester"],
               "unload": {k2: r[k2] for k2 in ("success", "failure", "time_s", "grip_belief_mm")}}
        if r["success"]:
            row.update(true_mm=[0.1, 0.0, -0.5], twist_deg=-0.5,
                       present={"success": True, "failure": None})
        rows.append(row)
    present = {"judge": "render",
               "episodes": {"probe": k, "round": 2, "n": w["n"], "tester": w["tester"],
                            "seed0": w["seed0"], "present0": w["present0"],
                            "max_failed": w["max_present_failed"]},
               "arms": {"policy": {"unload": run, "rows": rows}}}
    return probe, present


def _cells():
    out = [{"timesteps": t, "n": 60, "success": 60, "damage_episodes": 0}
           for t in range(100_000, 4_000_000, 100_000)]
    return out + [{"timesteps": 4_000_000, "n": 60, "success": 60, "damage_episodes": 0}]


def test_the_pilot_reader_on_round_2s_gate():
    gate = _gate()
    (pa, xa), (pb, xb) = _probe2("A", gate), _probe2("B", gate)
    r = g.read_unload_pilot(_cells(), pa, pb, xa, xb, gate=gate)
    assert r["verdict"] == "GO", r["problems"]
    assert r["round"] == 2 and r["run"] == "cell_unload_v2_r2_pilot_seed0"
    # round 1's reader refuses round 2's probes (other run, other seeds)
    assert g.read_unload_pilot(_cells(), pa, pb, xa, xb)["verdict"] == "INCOMPLETE"
    # the gate's own bars: probe B at 28/30 misses
    pb2, xb2 = _probe2("B", gate, fail={3, 7})
    assert g.read_unload_pilot(_cells(), pa, pb2, xa, xb2, gate=gate)["verdict"] == "NO-GO"
    # an unapproved gate is never read
    t = _yaml(ROOT / ul.files(2)["gate_template"])
    assert g.read_unload_pilot(_cells(), pa, pb, xa, xb, gate=t)["verdict"] == "INCOMPLETE"
    # the ledger takes round 2's reading as round 2's only
    rd = {**r, "gate": "unload-pilot"}
    assert vl.event_from_reading("pilot", rd, "unload_v2", 2)["verdict"] == "GO"
    with pytest.raises(ValueError):
        vl.event_from_reading("pilot", rd, "unload_v2", 1)


# --- the pilot probes' runner and the presentation probe, round 2 --------------------------------
@pytest.fixture(scope="module")
def pp():
    return importlib.import_module("run_unload_v2_pilot_probes")


def test_the_probe_runner_plans_round_2_from_its_gate(pp, tmp_path):
    gp = tmp_path / "gate.yaml"
    gp.write_text(yaml.safe_dump(_gate()))
    run = tmp_path / "cell_unload_v2_r2_pilot_seed0"
    steps = pp.plan(run, str(gp))
    a = {s["name"]: s["args"] for s in steps}
    env = ["--script-env", g.UNLOAD_SCRIPT_ENV]          # U1's comparator in every round
    assert a["probe_A"][-4:] == ["--seed0", "783000", *env] and "--tester" not in a["probe_A"]
    assert a["probe_B"][-6:] == ["--tester", "TB", "--seed0", "783100", *env]
    assert a["present_A"][-2:] == ["--gate", str(gp)]
    assert pp.plan(run)[0]["args"][-3] == str(g.UNLOAD_PROBES["A"]["seed0"])   # round 1's
    assert pp.round_names(2)[0] == "cell_unload_v2_r2_pilot_seed0"
    assert pp.round_names(2)[1].name == "GO_UNLOAD_V2_R2"
    assert pp.gate_seed_problems(_gate()) == []

    def ns(**kw):
        d = dict(run=str(run), round=2, gate=str(gp), out_dir=str(tmp_path / "o"),
                 g_sweep=None, go=str(tmp_path / "GO"), ledger=str(tmp_path / "l.jsonl"),
                 resume=False, nice=19)
        return argparse.Namespace(**{**d, **kw})
    bad = pp.preflight(ns(gate=None), text="x", jobs=0)
    assert any("no committed pilot gate" in b for b in bad), bad
    bad = pp.preflight(ns(run=str(tmp_path / "cell_unload_v2_r1_pilot_seed0")), text="x",
                       jobs=0)
    assert any("for cell_unload_v2_r2_pilot_seed0 only" in b for b in bad), bad
    bad = pp.preflight(ns(round=1), text="x", jobs=0)
    assert any("--gate is a later round's" in b for b in bad), bad


def test_the_presentation_probe_takes_round_2s_seeds_from_its_gate(tmp_path):
    pup = importlib.import_module("probe_unload_present")
    gp = tmp_path / "gate.yaml"
    gp.write_text(yaml.safe_dump(_gate()))
    a = argparse.Namespace(pilot_probe="B", gate=str(gp), n=0, stream=None, set=None,
                           unload="run:runs/cell_unload_v2_r2_pilot_seed0@final")
    eps, what, mx = pup.plan(a)
    assert len(eps) == 30 and eps[0]["seed"] == 783100 and eps[0]["present_seed"] == 783300
    assert what["round"] == 2 and mx == 0 and all(e["tester"] == "TB" for e in eps)
    with pytest.raises(ValueError, match="cell_unload_v2_r2_pilot_seed0 only"):
        pup.plan(argparse.Namespace(**{**vars(a), "unload": "run:runs/x_seed0@final"}))
    t = tmp_path / "t.yaml"
    shutil.copy(ROOT / ul.files(2)["gate_template"], t)
    with pytest.raises(ValueError, match="not filled"):
        pup.plan(argparse.Namespace(**{**vars(a), "gate": str(t)}))


# --- the round sheets ----------------------------------------------------------------------------
def test_the_sheet_templates_are_refused():
    for rnd in (2, 3):
        d = _yaml(ROOT / ul.files(rnd)["sheet_template"])
        assert placeholders(d)
        assert "a template" in ul.sheet_problems(d, rnd)[0]


ROWS = "results/v4/v44_unload_v2_r1/pilot_probes/probe_A.json"


def _r2_sheet(repo, **change):
    d = _yaml(ROOT / ul.files(2)["sheet_template"])
    d["base"]["env_sha256"] = ul.sha256_of(repo / uv.ENV)
    d["base"]["ppo_sha256"] = ul.sha256_of(repo / uv.PPO)
    d["change"] = {"grip_low_mm": -4.0, "grip_pad_mm": 3.0,
                   "source": {"kind": "pilot_probes",
                              "files": [{"path": ROWS, "sha256": ul.sha256_of(repo / ROWS)}],
                              "rule": "rehearsal: the 1st and 99th percentiles of the rows"}}
    d["change"].update(change)
    return d


def _r2_env(low=-0.004, pad=0.003):
    d = r1._filled_env()
    d["action"]["grip_low"], d["action"]["grip_pad"] = low, pad
    return d


def _r2_files(repo, sheet=None, env=None):
    (repo / ROWS).parent.mkdir(parents=True, exist_ok=True)
    if not (repo / ROWS).exists():
        (repo / ROWS).write_text(json.dumps({"policy_rows": [
            {"i": i, "success": True, "grip_belief_mm": [0.2 * (i % 5), 0.0, -1.0 + 0.1 * i]}
            for i in range(10)]}))
    f = ul.files(2)
    (repo / f["env"]).write_text(yaml.safe_dump(env or _r2_env()))
    ppo = _yaml(repo / uv.PPO)
    ppo["env_config"] = f["env"]
    (repo / f["ppo"]).write_text(yaml.safe_dump(ppo))
    (repo / f["gate"]).write_text(yaml.safe_dump(_gate()))
    (repo / f["sheet"]).write_text(yaml.safe_dump(sheet or _r2_sheet(repo)))


@pytest.fixture
def rig(tmp_path):
    """Round 1's rehearsal repo (test_unload_v2_launch's), round 1 ended at a NO-GO pilot, and
    round 2's files filled and committed; the GO marker names HEAD."""
    repo, logs, runs = tmp_path / "repo", tmp_path / "logs", tmp_path / "runs"
    for d in (repo / "configs", repo / "docs", repo / "scripts", repo / Path(r1.G_READING).parent,
              logs, runs):
        d.mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src")
    for rel in (uv.B2_ENV, uv.B2_PPO, uv.ENV_TEMPLATE):
        shutil.copy(ROOT / rel, repo / rel)
    shutil.copy(ROOT / uv.PPO_TEMPLATE, repo / uv.PPO)
    shutil.copy(ROOT / "scripts" / "run_unload_v2_pilot_probes.py", repo / "scripts")
    (repo / uv.ENV).write_text(yaml.safe_dump(r1._filled_env()))
    (repo / uv.ROUND_SHEET).write_text(yaml.safe_dump(r1._filled_sheet()))
    (repo / r1.G_READING).write_text(json.dumps(r1._g_reading()))
    (repo / uv.PREREG).write_text(r1.APPROVED)
    _r2_files(repo)
    r1._git(tmp_path, "init", "-q", "-b", "v44-code", str(repo))
    r1._git(repo, "config", "user.email", "rehearsal@example.invalid")
    r1._git(repo, "config", "user.name", "rehearsal")
    head = r1._commit(repo, "rehearsal")
    go = tmp_path / "GO_UNLOAD_V2_R2"
    go.write_text(f"prereg {head}\npilot {head}\nseeds {head}\n")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN, NOGO1)))
    return {"repo": repo, "logs": logs, "runs": runs, "head": head, "go": go, "ledger": ledger}


def _state(*events):
    return vl.replay([BIAS, DRAWN, *events])


def test_round_2s_files_pass_and_each_break_is_refused(rig):
    repo = rig["repo"]
    assert ul.repo_problems(repo, 2, _state(NOGO1)) == []
    # the source must be what round 1 ended with
    dev = {"change": {"source": {**_r2_sheet(repo)["change"]["source"], "kind": "dev"}}}
    assert any("round 1 ended at its pilot" in b
               for b in ul.source_problems(dev, repo, _state(NOGO1)))
    cp = {str(s): {"run": vl.seed_run("place_v2", 1, s),
                   "sha256": {f: "ab" * 32 for f in vl.CHECKPOINT_FILES}} for s in vl.SEEDS}
    nolock = _state({"kind": "pilot", "skill": "place_v2", "round": 1, "verdict": "GO"},
                    {"kind": "lock", "skill": "place_v2", "round": 1, "verdict": "LOCK",
                     "checkpoints": cp}, {**NOGO1, "verdict": "GO"},
                    {"kind": "lock", "skill": "unload_v2", "round": 1, "verdict": "NO_LOCK"})
    assert ul.source_problems(dev, repo, nolock) == []
    assert any("has not failed" in b for b in ul.repo_problems(repo, 2, _state()))
    # one change: the env differs from round 1's only by the sheet's window
    _r2_files(repo, env={**_r2_env(), "horizon": _r2_env()["horizon"] + 1})
    assert any("differs in ['horizon']" in b for b in ul.repo_problems(repo, 2, None))
    _r2_files(repo, env=_r2_env(pad=0.004))
    assert any("action.grip_pad" in b for b in ul.repo_problems(repo, 2, None))
    _r2_files(repo, env=_r2_env())
    # the window's values: at or above -5 mm, below G (-1.5 mm in the rehearsal), pad over 0
    for change, why in ((dict(grip_low_mm=-6.0), "below today's -5 mm"),
                        (dict(grip_low_mm=-1.0), "not below round 1's G"),
                        (dict(grip_pad_mm=0.0), "over 0 mm")):
        _r2_files(repo, sheet=_r2_sheet(repo, **change))
        assert any(why in b for b in ul.repo_problems(repo, 2, None)), why
    _r2_files(repo, sheet=_r2_sheet(repo))
    # round 1's configs changed after round 2's sheet was written
    p = repo / uv.PPO
    p.write_text(p.read_text() + "\n# edited\n")
    assert any("round 1's configs changed" in b for b in ul.repo_problems(repo, 2, None))


def test_round_3_is_a_placeholder_until_its_change_is_committed(rig):
    repo = rig["repo"]
    assert ul.repo_problems(repo, 3, None)[0].startswith("no configs/cell_unload_v2_r3_sheet")
    shutil.copy(ROOT / ul.files(3)["sheet_template"], repo / ul.files(3)["sheet"])
    assert "a template" in ul.repo_problems(repo, 3, None)[0]
    f2, f3 = ul.files(2), ul.files(3)
    d = _yaml(ROOT / f3["sheet_template"])
    d["base"].update(round=2, env=f2["env"], ppo=f2["ppo"])         # §17 B7: round 2's pilot GO
    d["base"]["env_sha256"] = ul.sha256_of(repo / f2["env"])
    d["base"]["ppo_sha256"] = ul.sha256_of(repo / f2["ppo"])
    d["change"] = {"what": "rehearsal", "fields": ["reward.no_such_term"],
                   "code_commit": rig["head"]}
    d["approval"] = "rehearsal"
    (repo / f3["sheet"]).write_text(yaml.safe_dump(d))
    shutil.copy(repo / f2["env"], repo / f3["env"])
    ppo = _yaml(repo / f2["ppo"])
    ppo["env_config"] = f3["env"]
    (repo / f3["ppo"]).write_text(yaml.safe_dump(ppo))
    (repo / f3["gate"]).write_text(yaml.safe_dump(
        {**_gate(), "round": 3, "run": "cell_unload_v2_r3_pilot_seed0"}))
    bad = ul.repo_problems(repo, 3, _state(NOGO1))
    assert any("not fields of the env's config" in b for b in bad), bad
    assert any("outside round 3's 780730-780999" in b for b in bad), bad      # §17 B8
    assert any("only after place v2 locks" in b for b in bad), bad
    d["change"]["fields"] = ["reward.success"]
    (repo / f3["sheet"]).write_text(yaml.safe_dump(d))
    assert any("round 3 has no change" in b for b in ul.repo_problems(repo, 3, None))
    d["change"]["code_commit"] = "0" * 40
    (repo / f3["sheet"]).write_text(yaml.safe_dump(d))
    assert any("not HEAD or an ancestor" in b for b in ul.repo_problems(repo, 3, None))


def test_the_rows_report_and_the_implied_env(rig, capsys):
    rep = ul.rows_report([str(rig["repo"] / ROWS)])
    r = next(iter(rep.values()))
    assert r["successes"] == 10 and r["grip_belief_x_mm"]["max"] == 0.8
    assert r["sha256"] == ul.sha256_of(rig["repo"] / ROWS)
    assert ul.main(["env", "--repo", str(rig["repo"])]) == 0
    env = yaml.safe_load(capsys.readouterr().out)
    assert env["action"]["grip_low"] == -0.004 and env["action"]["grip_pad"] == 0.003


# --- the launcher, round 2 -----------------------------------------------------------------------
def dry(rig, mode="pilot", *extra, rnd="2"):
    return r1.dry(rig, mode, "--round", rnd, *extra)


def test_the_launcher_rehearses_round_2(rig):
    rc, out = dry(rig)
    assert rc == 0, out
    assert "unload v2 round 2, pilot" in out
    assert "ok: unload v2 round 2's sheet, configs, pilot gate and source rows" in out
    assert "ok: the ledger lets unload_v2 round 2's pilot start" in out
    assert f"committed: round 2's source rows {ROWS}" in out
    assert ("--config configs/cell_unload_v2_r2_ppo.yaml --seed 0 --name "
            "cell_unload_v2_r2_pilot_seed0") in out
    assert "--round 2 --gate configs/cell_unload_v2_r2_pilot_gate.yaml" in out
    assert str(rig["logs"]) in out and not list(rig["logs"].iterdir())


def test_the_launcher_refuses_round_2_out_of_turn_or_changed(rig):
    rig["ledger"].write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN)))
    rc, out = dry(rig)
    assert rc == 3 and "has not failed" in out and "current round is 1" in out, out
    rig["ledger"].write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN, NOGO1)))
    (rig["repo"] / ul.files(2)["gate"]).unlink()
    rc, out = dry(rig)
    assert rc == 3 and "not committed" in out or "the tree is dirty" in out, out
    rc, out = dry(rig, "seeds")
    assert rc == 3 and "pilot has no reading" in out, out
    rc, out = dry(rig, rnd="3")
    assert rc == 3 and "no configs/cell_unload_v2_r3_sheet.yaml" in out, out
    rc, out = dry(rig, rnd="4")
    assert rc == 2 and "--round is 1, 2 or 3" in out


# --- the lock reads ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lr():
    return importlib.import_module("v44_lock_reads")


def test_the_lock_reads_plan(lr, tmp_path):
    out = tmp_path / "o"
    place = lr.plan("place_v2", 1, out)
    names = [s["name"] for s in place]
    assert names[:2] == ["dev_script", "off_script"] and len(names) == 2 + 3 * 3
    v42 = next(s for s in place if s["name"] == "dev_v42_seed2")["args"]
    assert "run:runs/cell_place_r2_seed2@final" in v42 and v42[-4:-2] == ["--v42-clamp", "x"]
    assert "run:runs/cell_place_v2_r1_seed1@final" in next(
        s for s in place if s["name"] == "off_seed1")["args"]
    spec = lr.gate_spec("place_v2", out)
    assert sorted(spec["seeds"]["0"]) == ["dev", "dev_script", "dev_v42", "off", "off_script"]
    st = {"place_v2": {"checkpoints": {str(s): {"run": f"cell_place_v2_r2_seed{s}"}
                                       for s in vl.SEEDS}}}
    pr = tmp_path / "place_reads"
    unload = {s["name"]: s["args"] for s in lr.plan("unload_v2", 2, out, st, pr)}
    assert list(unload)[:4] == ["dev_script", "dev_seed0", "dev_seed1", "dev_seed2"]
    chk = unload["check_seed1"]
    assert chk[:2] == ["probes/place_v2_replay.py", "check"]
    assert "run:runs/cell_place_v2_r2_seed1@final" in chk and str(pr / "dev_seed1.json") in chk
    assert chk[chk.index("--n") + 1] == "40"
    rp = unload["replay_script_seed0"]
    assert rp[rp.index("--unload") + 1] == str(out / "dev_seed0.json")
    assert "run:runs/cell_unload_v2_r2_seed2@final" in unload["dev_seed2"]
    spec = lr.gate_spec("unload_v2", out, pr)
    assert spec["place_locked"] is True and sorted(spec["seeds"]["2"]) == sorted(
        ["dev", "dev_script", "check", "replay_policy", "replay_script", "place_dev",
         "place_dev_script"])


def _lr_ns(tmp_path, **kw):
    d = dict(skill="place_v2", round=1, out_dir=str(tmp_path / "o"), place_reads=None,
             runs_dir=str(tmp_path / "runs"), ledger=str(tmp_path / "ledger.jsonl"), nice=19,
             resume=False, dry_run=True)
    return argparse.Namespace(**{**d, **kw})


def _lr_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "eval_sets").mkdir(parents=True)
    for f in ("place_dev_v2", "place_offcentre_dev_v1", "unload_dev_v2"):
        (repo / "eval_sets" / f"{f}.json").write_text("{}")
    r1._git(tmp_path, "init", "-q", str(repo))
    r1._git(repo, "config", "user.email", "rehearsal@example.invalid")
    r1._git(repo, "config", "user.name", "rehearsal")
    r1._commit(repo, "sets")
    return repo


def _seed_runs(tmp_path, skill, rnd):
    for s in vl.SEEDS:
        d = tmp_path / "runs" / vl.seed_run(skill, rnd, s)
        d.mkdir(parents=True, exist_ok=True)
        for f in vl.CHECKPOINT_FILES:
            (d / f).write_bytes(f"{d.name}/{f}".encode())


def _v42_stand_ins(tmp_path, monkeypatch):
    """Stand-in v4.2 place runs in tmp runs/, and a lock table (tmp) holding their prefixes
    (tools6: the lock reads check the comparator's bytes, A8)."""
    import hashlib

    from polypanda.evaluation import v44_gates as vg
    seeds = {}
    for s in vl.SEEDS:
        d = tmp_path / "runs" / f"cell_place_r2_seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        hs = []
        for f in ("final_model.zip", "final_vecnormalize.pkl"):
            (d / f).write_bytes(f"v42 {s} {f}".encode())
            hs.append(hashlib.sha256((d / f).read_bytes()).hexdigest()[:16])
        seeds[s] = hs
    locks = tmp_path / "cell_locks.yaml"
    locks.write_text(json.dumps({"place": {"run": "runs/cell_place_r2_seed{seed}@final",
                                           "seeds": seeds}}))
    monkeypatch.setattr(vg, "V42_LOCKS", locks)


def test_the_lock_reads_refuse_out_of_turn(lr, tmp_path, monkeypatch):
    repo = _lr_repo(tmp_path)
    led = tmp_path / "ledger.jsonl"
    led.write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN)))
    st, bad = lr.preflight(_lr_ns(tmp_path), root=repo)
    assert any("pilot has no reading" in b for b in bad), bad
    assert any("the seed has not finished" in b for b in bad), bad
    assert any("the v4.2 comparator seed 0" in b for b in bad), bad
    with open(led, "a") as f:
        f.write(json.dumps({"kind": "pilot", "skill": "place_v2", "round": 1,
                            "verdict": "GO"}) + "\n")
    _seed_runs(tmp_path, "place_v2", 1)
    _v42_stand_ins(tmp_path, monkeypatch)
    st, bad = lr.preflight(_lr_ns(tmp_path), root=repo)
    assert bad == []
    v42 = tmp_path / "runs" / "cell_place_r2_seed1" / "final_vecnormalize.pkl"
    keep = v42.read_bytes()
    v42.write_bytes(b"not the lock's")
    _, bad = lr.preflight(_lr_ns(tmp_path), root=repo)
    assert len(bad) == 1 and "the v4.2 comparator seed 1" in bad[0], bad
    v42.write_bytes(keep)
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "dev_script.json").write_text("{}")
    st, bad = lr.preflight(_lr_ns(tmp_path), root=repo)
    assert any("written once" in b for b in bad)
    assert lr.preflight(_lr_ns(tmp_path, resume=True), root=repo)[1] == []
    # unload v2: after place v2's lock, through its locked checkpoints, its rows committed
    _, bad = lr.preflight(_lr_ns(tmp_path, skill="unload_v2", out_dir=str(tmp_path / "u")),
                          root=repo)
    assert any("place v2 is not locked" in b for b in bad), bad
    assert any("--place-reads" in b for b in bad), bad
    with open(led, "a") as f:
        f.write(json.dumps({"kind": "lock", "skill": "place_v2", "round": 1, "verdict": "LOCK",
                            "checkpoints": vl.lock_checkpoints(tmp_path / "runs", "place_v2",
                                                               1)}) + "\n")
        f.write(json.dumps({"kind": "pilot", "skill": "unload_v2", "round": 1,
                            "verdict": "GO"}) + "\n")
    _seed_runs(tmp_path, "unload_v2", 1)
    pr = repo / "results" / "place_reads"
    pr.mkdir(parents=True)
    for f in ("dev_script.json", "dev_seed0.json", "dev_seed1.json", "dev_seed2.json"):
        (pr / f).write_text("{}")
    ns = _lr_ns(tmp_path, skill="unload_v2", out_dir=str(tmp_path / "u"), place_reads=str(pr))
    _, bad = lr.preflight(ns, root=repo)
    assert any("is not committed" in b for b in bad), bad
    r1._commit(repo, "the place lock reads")
    assert lr.preflight(ns, root=repo)[1] == []
    (tmp_path / "runs" / "cell_place_v2_r1_seed2" / "final_model.zip").write_bytes(b"x")
    _, bad = lr.preflight(ns, root=repo)
    assert any("place v2's locked seed 2" in b for b in bad), bad


def test_the_lock_reads_run_niced_one_at_a_time_and_never_record(lr, tmp_path, capsys):
    led = tmp_path / "ledger.jsonl"
    led.write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN)))
    before = led.read_text()
    calls = []

    def runner(cmd, log, env):
        calls.append(cmd)
        assert env["OMP_NUM_THREADS"] == "1" and cmd[:3] == ["nice", "-n", "19"]
        Path(cmd[cmd.index("--out") + 1]).write_text("{}")
        return 0
    counts = iter([2, 1] + [0] * 50)                     # waits once for a slot
    a = _lr_ns(tmp_path, dry_run=False)
    slept = []
    res = lr.run_all(a, {}, runner=runner, count=lambda: next(counts), sleep=slept.append)
    assert slept == [120]
    assert len(calls) == 11 and res["reading"] is None   # stand-in rows: the reader refuses
    assert json.loads((tmp_path / "o" / "spec.json").read_text())["seeds"]["1"]["off"].endswith(
        "off_seed1.json")
    assert led.read_text() == before                     # never recorded
    res = lr.run_all(a, {}, runner=runner, count=lambda: 0)
    assert len(calls) == 11 and set(res["steps"].values()) == {"kept (finished before)"}
    assert "--kind lock --skill place_v2 --round 1" in lr.record_command(a)


# --- §17 B7 (decided by the user on 2026-12-19): later rounds are not cumulative across a failed
# round; a later round builds on the last round whose pilot was GO (else round 1) ----------------
def _u_state(pilot2, lock2=None):
    """Unload v2 at round 3 after round 2's pilot `pilot2` (and lock `lock2`), place v2 locked (a
    stand-in state: section 4 lets round 3 run only then)."""
    st = _state(NOGO1)
    st["place_v2"]["status"] = "locked"
    st["unload_v2"]["pilot"][2] = pilot2
    if lock2:
        st["unload_v2"]["lock"][2] = lock2
    st["unload_v2"]["round"] = 3
    return st


def _u_r3_on(repo, head, base_rnd):
    """Round 3's files on round `base_rnd`'s configs, its change a reward term's weight."""
    fb, f3 = ul.files(base_rnd), ul.files(3)
    d = _yaml(ROOT / f3["sheet_template"])
    d["base"].update(round=base_rnd, env=fb["env"], ppo=fb["ppo"],
                     env_sha256=ul.sha256_of(repo / fb["env"]),
                     ppo_sha256=ul.sha256_of(repo / fb["ppo"]))
    d["change"] = {"what": "rehearsal", "fields": ["reward.success"], "code_commit": head}
    d["approval"] = "approved by the user on 2026-12-21 (rehearsal)"
    (repo / f3["sheet"]).write_text(yaml.safe_dump(d))
    env = _yaml(repo / fb["env"])
    env["reward"]["success"] = float(env["reward"]["success"]) + 1.0
    (repo / f3["env"]).write_text(yaml.safe_dump(env))
    ppo = _yaml(repo / fb["ppo"])
    ppo["env_config"] = f3["env"]
    (repo / f3["ppo"]).write_text(yaml.safe_dump(ppo))
    (repo / f3["gate"]).write_text(yaml.safe_dump(_gate(3)))
    return d


def test_b7_the_unload_templates_name_the_base_round():
    assert _yaml(ROOT / ul.files(2)["sheet_template"])["base"]["round"] == 1
    base3 = _yaml(ROOT / ul.files(3)["sheet_template"])["base"]
    for k in ("round", "env", "ppo"):                       # filled after round 2 (the ledger's)
        assert str(base3[k]).startswith("[[AFTER ROUND 2"), k


def test_b7_the_unload_sheet_names_a_base_round_and_its_files(rig):
    repo = rig["repo"]
    d = _r2_sheet(repo)
    assert ul.sheet_problems(d, 2) == []
    for br in (0, 2, 3, "1", True, None):                  # round 2 builds on round 1 only
        d["base"]["round"] = br
        assert any(b.startswith("base.round") for b in ul.sheet_problems(d, 2)), br
    d3 = _u_r3_on(repo, rig["head"], 1)
    assert ul.sheet_problems(d3, 3) == []
    d3["base"]["round"] = 2                                 # round 2 named, round 1's files given
    assert any("not round 2's" in b for b in ul.sheet_problems(d3, 3))


def test_b7_unload_round_3_builds_on_the_last_round_whose_pilot_was_go(rig):
    repo, head = rig["repo"], rig["head"]
    nogo2, go2 = _u_state("NO-GO"), _u_state("GO", "NO_LOCK")
    assert vl.later_base_round(nogo2, "unload_v2", 3) == 1
    assert vl.later_base_round(go2, "unload_v2", 3) == 2
    # round 2's pilot NO-GO: its change (the narrower window) is dropped
    _u_r3_on(repo, head, 1)
    assert ul.repo_problems(repo, 3, nogo2) == []
    a = CellUnloadConfig.from_yaml(repo / ul.files(3)["env"]).action
    assert a.grip_pad is None and a.grip_low == -0.005
    bad = ul.repo_problems(repo, 3, go2)
    assert any("builds on round 2's configs, not round 1's" in b for b in bad), bad
    # round 2's pilot GO (its seeds did not lock): round 3 keeps the window
    _u_r3_on(repo, head, 2)
    assert ul.repo_problems(repo, 3, go2) == []
    a = CellUnloadConfig.from_yaml(repo / ul.files(3)["env"]).action
    assert (a.grip_low, a.grip_pad) == (-0.004, 0.003)
    bad = ul.repo_problems(repo, 3, nogo2)
    assert any("builds on round 1's configs, not round 2's" in b for b in bad), bad
    # the window carried onto round 1's base after a NO-GO round 2 is a second change: refused
    _u_r3_on(repo, head, 1)
    env = _yaml(repo / ul.files(2)["env"])
    env["reward"]["success"] = float(env["reward"]["success"]) + 1.0
    (repo / ul.files(3)["env"]).write_text(yaml.safe_dump(env))
    bad = ul.repo_problems(repo, 3, nogo2)
    assert any("beyond change.fields" in b and "action.grip" in b for b in bad), bad
    # the base's bytes are checked whichever round it is
    _u_r3_on(repo, head, 1)
    p = repo / uv.PPO
    p.write_text(p.read_text() + "\n# edited\n")
    assert any("round 1's configs changed" in b for b in ul.repo_problems(repo, 3, nogo2))
