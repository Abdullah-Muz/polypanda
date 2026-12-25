"""v4.4 plumbing (NOT pre-registered), the tools5 pieces: place v2 round 2's pre-named change (e2,
the release interlock over the pocket; off by default and then round 1's interlock exactly), the
later place pilots' seeds (v44_seeds), place v2's rounds 2 and 3 (polypanda.training
.place_v2_later; the launcher's --round, rehearsed on a throwaway repo with --dry-run), the pilot
gate on a later round's seeds, and the pilot probes' runner (scripts/run_place_v2_pilot_probes.py:
refusals, a run with a stand-in runner). Nothing is trained or evaluated on a real set; the
physics here is a few place episodes of a stand-in policy on throwaway reset seeds (553500+)."""

from __future__ import annotations

import argparse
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
from polypanda.environments.cell_place import CellPlaceConfig, CellPlaceEnv, standin_policy
from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_ledger as vl
from polypanda.evaluation import v44_seeds as vss
from polypanda.training import place_v2_later as pl
from polypanda.training import place_v2_round as pv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "probes"))

import test_place_v2_launch as p1  # noqa: E402

BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "rehearsal"}
NOGO = {"kind": "pilot", "skill": "place_v2", "verdict": "NO-GO"}
APPROVED_TEXT = "Approved by the user on 2026-12-21 (rehearsal).\n\n# v4.4\n\nBinding.\n"


def _yaml(p):
    return yaml.safe_load(Path(p).read_text())


def _nogo(rnd):
    return {**NOGO, "round": rnd}


def _go(rnd):
    return {**NOGO, "round": rnd, "verdict": "GO"}


def _nolock(rnd):
    return {"kind": "lock", "skill": "place_v2", "round": rnd, "verdict": "NO_LOCK"}


def _state(*events):
    return vl.replay([BIAS, DRAWN, *events])


# --- e2: the release interlock over the pocket --------------------------------------------------
@pytest.fixture(scope="module")
def penv():
    e = CellPlaceEnv(CellPlaceConfig().for_evaluation())
    yield e
    e.line.close()


def test_e2_is_off_by_default_and_in_every_round_1_config():
    assert CellPlaceConfig().release_over_pocket is None
    for rel in ("configs/cell_place_r2.yaml", "configs/cell_place_v2_TEMPLATE.yaml"):
        cfg = CellPlaceConfig.from_yaml(ROOT / rel)
        assert cfg.release_over_pocket is None, rel
    on = replace(CellPlaceConfig(), release_over_pocket=0.003)
    assert on.for_evaluation().release_over_pocket == 0.003       # an action-layer rule: kept


def _believed(env, dx, dy, dz=0.001):
    """A believed module centre dx, dy (m) from the believed pocket's centre along the believed
    tray's axes, its bottom dz over the tray's floor."""
    p = env.nest_origin + env.nest_R @ np.array([dx, dy, 0.0])
    p[2] = env.cell_cfg.tray_floor_top + float(env.part.half_size[2]) + dz
    return p


def test_e2_refuses_a_release_off_the_pockets_centre_and_nothing_else(penv, monkeypatch):
    ep = penv.draw_episode(np.random.default_rng(553500), "pass_tray", 3)
    penv.reset(seed=553500, options={"episode": ep})
    base = penv.config
    try:
        for over, (dx, dy, dz), want in (
                (None, (0.006, 0.0, 0.001), True),     # off: the height alone, as round 1
                (None, (0.0, 0.0, 0.008), False),      # off: too high, as round 1
                (0.003, (0.002, -0.002, 0.001), True),
                (0.003, (0.004, 0.0, 0.001), False),   # along the tray's first axis
                (0.003, (0.0, -0.004, 0.001), False),  # along its second
                (0.003, (0.0, 0.0, 0.008), False),     # centred but high: still the height
                (1.0, (0.006, 0.0, 0.001), True)):
            penv.config = replace(base, release_over_pocket=over)
            p = _believed(penv, dx, dy, dz)
            monkeypatch.setattr(penv, "believed_part", lambda belief=None, p=p: p)
            assert penv.release_allowed() is want, (over, dx, dy, dz)
        # the bin's rule is unchanged: over its mouth, low enough
        ep = penv.draw_episode(np.random.default_rng(553501), "fail_bin")
        monkeypatch.undo()
        penv.config = base
        penv.reset(seed=553501, options={"episode": ep})
        p = penv.nest_origin.copy()
        p[2] = penv.rim_height() + 0.02
        monkeypatch.setattr(penv, "believed_part", lambda belief=None, p=p: p)
        allowed = penv.release_allowed()
        penv.config = replace(base, release_over_pocket=1e-9)
        assert penv.release_allowed() is allowed is True
    finally:
        penv.config = base


def _episodes(env, over):
    env.config = replace(env.config, release_over_pocket=over)
    from polypanda.evaluation.cell_place import run_policy
    out = []
    for k, (where, pocket) in enumerate((("pass_tray", 2), ("rework_tray", 1))):
        seed = 553510 + k
        ep = env.draw_episode(np.random.default_rng(seed), where, pocket)
        env.reset(seed=seed, options={"episode": ep})
        o = run_policy(env, standin_policy)
        out.append({k2: o.get(k2) for k2 in ("success", "failure", "released", "time_s",
                                              "steps", "release_blocked", "peak_force")}
                   | {"qpos": np.round(env.data.qpos.copy(), 9).tolist()})
    return out


def test_e2_off_is_round_1s_interlock_episode_by_episode(penv):
    """Off (None) and a window too wide to bind run the same episodes step for step; a window
    of a micrometre refuses releases the height alone allowed (the stand-in, which centres the
    believed module on the believed pocket, then holds the module longer or to the end)."""
    base = penv.config
    try:
        off = _episodes(penv, None)
        assert all(o["released"] for o in off)
        assert _episodes(penv, 1.0) == off
        shut = _episodes(penv, 1e-6)
        for o, s in zip(off, shut, strict=True):
            assert s["release_blocked"] > o["release_blocked"]
            assert s["steps"] > o["steps"]
        assert not shut[1]["released"] and shut[1]["failure"] == "not_released"
    finally:
        penv.config = base


def test_e2_refuses_a_bad_value():
    with pytest.raises(ValueError, match="half-width over 0"):
        CellPlaceEnv(replace(CellPlaceConfig(), release_over_pocket=0.0))


# --- the later place pilots' seeds --------------------------------------------------------------
def test_the_later_place_pilots_seeds_are_named_and_apart():
    r1 = vss.place_pilot_seeds(1)
    assert r1["low_z"] == (782000, 782099) and r1["corner"] == (782100, 782149)
    assert r1["flipped"] == (782150, 782173) and r1["fresh"] == (782200, 782299)
    assert (g.LOW_Z["seed0"], g.FLIPPED["seed0"]) == (782000, 782150)
    assert vss.PLACE_R2_PILOT == (782400, 782699) and vss.PLACE_R3_PILOT == (782700, 782999)
    seen = set()
    for rnd, rng in ((2, vss.PLACE_R2_PILOT), (3, vss.PLACE_R3_PILOT)):
        for lo, hi in vss.place_pilot_seeds(rnd).values():
            assert rng[0] <= lo <= hi <= rng[1]
            s = set(range(lo, hi + 1))
            assert not s & seen
            seen |= s
        vss.check_seeds(range(rng[0], rng[1] + 1), own=rng)
    assert min(seen) == 782400 and max(seen) == 782999
    with pytest.raises(ValueError, match="round-2 pilot"):
        vss.check_seeds([782400])
    with pytest.raises(ValueError, match="round-2 pilot"):
        vss.check_seeds([782450], own=vss.PLACE_R3_PILOT)
    assert vss.reserved_by(782999).startswith("v4.4 place v2 round-3 pilot")


# --- the sheets and the checker -----------------------------------------------------------------
def test_the_sheet_templates_are_refused_and_hold_the_named_seeds():
    for rnd in (2, 3):
        d = _yaml(ROOT / pl.files(rnd)["sheet_template"])
        assert placeholders(d)
        assert "a template" in pl.sheet_problems(d, rnd)[0]
        want = {k: list(v) for k, v in vss.place_pilot_seeds(rnd).items()}
        assert d["pilot"]["seeds"] == want and d["pilot"]["gate"] == pl.PILOT_GATE
        assert d["pilot"]["run"] == f"cell_place_v2_r{rnd}_pilot_seed0"
    d2 = _yaml(ROOT / pl.files(2)["sheet_template"])
    assert "release_over_pocket_mm" in d2["change"] and d2["pilot"]["steps"] == 1_000_000


def _r2_sheet(repo, **change):
    d = _yaml(ROOT / pl.files(2)["sheet_template"])
    for k in ("env", "ppo", "pilot"):
        d["base"][f"{k}_sha256"] = pl.sha256_of(repo / pl.files(1)[k])
    d["change"].update({"release_over_pocket_mm": 3.0, "why": "rehearsal: wall-top releases"},
                       **change)
    return d


def _write_r2(repo, sheet=None):
    f = pl.files(2)
    (repo / f["sheet"]).write_text(yaml.safe_dump(sheet or _r2_sheet(repo)))
    for k in ("env", "ppo", "pilot"):
        (repo / f[k]).write_text(pl.implied(repo, k))


def _r3(repo, head, fields=("ppo.total_timesteps",), steps=1_200_000, env_extra=None):
    f2, f3 = pl.files(2), pl.files(3)
    d = _yaml(ROOT / f3["sheet_template"])
    d["base"]["round"] = 2                     # §17 B7: on round 2's configs (its pilot GO)
    for k in ("env", "ppo", "pilot"):
        d["base"][k] = f2[k]
        d["base"][f"{k}_sha256"] = pl.sha256_of(repo / f2[k])
    d["change"] = {"what": "rehearsal: a longer run", "fields": list(fields), "code_commit": head}
    d["approval"] = "approved by the user on 2026-12-21 (rehearsal)"
    d["pilot"]["steps"] = d["seeds"]["steps"] = steps
    (repo / f3["sheet"]).write_text(yaml.safe_dump(d))
    env = _yaml(repo / f2["env"])
    env.update(env_extra or {})
    (repo / f3["env"]).write_text(yaml.safe_dump(env))
    for k in ("ppo", "pilot"):
        t = _yaml(repo / f2[k])
        t["env_config"], t["total_timesteps"] = f3["env"], steps
        (repo / f3[k]).write_text(yaml.safe_dump(t))
    return d


@pytest.fixture
def rig(tmp_path):
    """Round 1's rehearsal repo (test_place_v2_launch's) with round 2's files filled and
    committed; round 1 ended at a NO-GO pilot (the ledger); round 2's GO marker names HEAD."""
    r = p1.make_rig(tmp_path)
    repo = r["repo"]
    _write_r2(repo)
    head = p1._commit(repo, "round 2")
    go = tmp_path / "GO_PLACE_V2_R2"
    go.write_text(f"prereg {r['head']}\npilot {head}\nseeds {head}\n")
    p1.write_ledger(r["ledger"], _nogo(1))
    return {**r, "head": head, "prereg": r["head"], "go": go}


def test_round_2s_files_pass_and_each_break_is_refused(rig):
    repo = rig["repo"]
    assert pl.repo_problems(repo, 2, _state(_nogo(1))) == []
    env = CellPlaceConfig.from_yaml(repo / pl.files(2)["env"])
    assert env.release_over_pocket == 0.003
    assert replace(env, release_over_pocket=None) == CellPlaceConfig.from_yaml(repo / pv.ENV)
    # the ledger's round counter: round 2 only once round 1 ended
    assert any("current round is 1" in b for b in pl.repo_problems(repo, 2, _state()))
    # one change: the env differs from round 1's only by e2
    p = repo / pl.files(2)["env"]
    d = _yaml(p)
    d["horizon"] += 1
    p.write_text(yaml.safe_dump(d))
    assert any("differs in ['horizon']" in b for b in pl.repo_problems(repo, 2, None))
    _write_r2(repo)
    p.write_text(pl.implied(repo, "env").replace("release_over_pocket: 0.003",
                                                 "release_over_pocket: 0.004"))
    assert any("release_over_pocket" in b for b in pl.repo_problems(repo, 2, None))
    for change, why in ((dict(release_over_pocket_mm=0.0), "over 0"),
                        (dict(release_over_pocket_mm=4.0), "not e2's pinned 3.0 mm"),
                        (dict(why=""), "change.why")):
        (repo / pl.files(2)["sheet"]).write_text(yaml.safe_dump(_r2_sheet(repo, **change)))
        assert any(why in b for b in pl.repo_problems(repo, 2, None)), why
    _write_r2(repo)
    assert pl.repo_problems(repo, 2, None) == []
    # the PPO and the pilot's: round 1's but the env path
    p = repo / pl.files(2)["pilot"]
    d = _yaml(p)
    d["ppo"]["learning_rate"] = 3e-4
    p.write_text(yaml.safe_dump(d))
    assert any("in more than the env path" in b and "ppo.learning_rate" in b
               for b in pl.repo_problems(repo, 2, None))
    _write_r2(repo)
    # the pilot's seeds must be round 2's named ones, its length the configs'
    s = _r2_sheet(repo)
    s["pilot"]["seeds"]["low_z"] = [782000, 782099]
    (repo / pl.files(2)["sheet"]).write_text(yaml.safe_dump(s))
    assert any("low_z seeds" in b for b in pl.repo_problems(repo, 2, None))
    s = _r2_sheet(repo)
    s["pilot"]["steps"] = s["seeds"]["steps"] = 1_100_000
    (repo / pl.files(2)["sheet"]).write_text(yaml.safe_dump(s))
    assert any("1000000 steps, the round sheet's 1100000" in b
               for b in pl.repo_problems(repo, 2, None))
    _write_r2(repo)
    # round 1's configs changed after round 2's sheet was written; the pool changed
    p = repo / pv.PPO
    p.write_text(p.read_text() + "\n# edited\n")
    assert any("round 1's configs changed" in b for b in pl.repo_problems(repo, 2, None))
    pool = repo / pv.POOL
    data = json.loads(pool.read_text())
    data["handoffs"][0]["belief_offset"][0] = 0.001
    pool.write_text(json.dumps(data))
    assert any("round 1's sheet's" in b or "does not load" in b
               for b in pl.repo_problems(repo, 2, None))


def test_round_3_is_a_placeholder_until_its_change_is_committed(rig):
    repo = rig["repo"]
    assert pl.repo_problems(repo, 3, None)[0].startswith("no configs/cell_place_v2_r3_sheet")
    shutil.copy(ROOT / pl.files(3)["sheet_template"], repo / pl.files(3)["sheet"])
    assert "a template" in pl.repo_problems(repo, 3, None)[0]
    d = _r3(repo, rig["head"])
    assert pl.repo_problems(repo, 3, None) == []
    # §17 B7 (decided by the user on 2026-12-19): on round 2's configs only if round 2's pilot
    # was GO; after a NO-GO round 2 the base is round 1 (tests/test_v44_code4.py)
    st3 = _state(_nogo(1), _go(2), _nolock(2))
    assert pl.repo_problems(repo, 3, st3) == []
    assert any("builds on round 1's configs, not round 2's" in b
               for b in pl.repo_problems(repo, 3, _state(_nogo(1), _nogo(2))))
    assert any("current round is 2" in b for b in pl.repo_problems(repo, 3, _state(_nogo(1))))
    # a field the configs do not have: its code is not committed
    _r3(repo, rig["head"], fields=("env.reward.no_such_term",))
    assert any("not fields of the env's config" in b for b in pl.repo_problems(repo, 3, None))
    # a change beyond its fields
    _r3(repo, rig["head"], env_extra={"horizon": 301})
    assert any("beyond change.fields" in b for b in pl.repo_problems(repo, 3, None))
    # no change at all
    _r3(repo, rig["head"], fields=("env.horizon",), steps=1_000_000)
    assert any("round 3 has no change" in b for b in pl.repo_problems(repo, 3, None))
    # the code commit must be committed; the user's approval written
    d["change"]["code_commit"] = "0" * 40
    (repo / pl.files(3)["sheet"]).write_text(yaml.safe_dump(d))
    _r3(repo, "0" * 40)
    assert any("not HEAD or an ancestor" in b for b in pl.repo_problems(repo, 3, None))
    d["approval"] = ""
    assert any("approval" in b for b in pl.sheet_problems(d, 3))


def test_the_print_command_writes_round_2s_configs(rig, capsys):
    assert pl.main(["print", "--repo", str(rig["repo"]), "--what", "env"]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["release_over_pocket"] == 0.003
    assert pl.main(["print", "--repo", str(rig["repo"]), "--what", "pilot"]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["env_config"] == pl.files(2)["env"]
    assert pl.main(["check", "--repo", str(rig["repo"]), "--round", "2", "--ledger",
                    str(rig["ledger"])]) == 0
    assert "ok: place v2 round 2's sheet, configs, pool and ledger" in capsys.readouterr().out


# --- the launcher, round 2 ----------------------------------------------------------------------
def dry(rig, mode="pilot", *extra, rnd="2"):
    return p1.dry(rig, mode, "--round", rnd, "--go", str(rig["go"]), *extra)


def test_the_launcher_rehearses_round_2(rig):
    rc, out = dry(rig)
    assert rc == 0, out
    assert "place v2 round 2, pilot" in out
    assert "ok: place v2 round 2's sheet, configs, pool and ledger" in out
    assert "ok: the ledger lets place_v2 round 2's pilot start" in out
    assert ("--config configs/cell_place_v2_r2_ppo_pilot.yaml --seed 0 --name "
            "cell_place_v2_r2_pilot_seed0") in out
    assert "--round 2 --out-dir" in out
    assert sorted(p.name for p in rig["logs"].iterdir()) == ["GO_PLACE_V2_R1"]


def test_the_launcher_refuses_round_2_out_of_turn_and_round_3_as_a_template(rig):
    p1.write_ledger(rig["ledger"])                       # round 1 still open
    rc, out = dry(rig)
    assert rc == 3 and "round 2, but place_v2's current round is 1" in out, out
    p1.write_ledger(rig["ledger"], _nogo(1))
    rc, out = dry(rig, "seeds")
    assert rc == 3 and "round 2's pilot has no reading in the ledger" in out, out
    rc, out = dry(rig, rnd="3")
    assert rc == 3 and "no configs/cell_place_v2_r3_sheet.yaml" in out, out
    assert "not committed: configs/cell_place_v2_r3.yaml" in out


def test_the_launcher_refuses_an_uncommitted_round_2_file(rig):
    (rig["repo"] / pl.files(2)["pilot"]).unlink()
    p1._git(rig["repo"], "rm", "-q", "--cached", pl.files(2)["pilot"])
    head = p1._commit(rig["repo"], "no pilot config")
    rig["go"].write_text(f"prereg {rig['prereg']}\npilot {head}\n")
    rc, out = dry(rig)
    assert rc == 3 and "not committed: configs/cell_place_v2_r2_ppo_pilot.yaml" in out, out


# --- the pilot gate on a later round's seeds ----------------------------------------------------
def _cells(steps=1_000_000):
    return [{"timesteps": t, "cells": {"fail_bin": "19/19", "pass_tray": "30/30",
                                       "rework_tray": "11/11"}}
            for t in range(50_000, steps + 1, 50_000)]


def _low_z(seed0, run, fail=0):
    return {"meta": {"seed0": seed0, "n": 100, "which": "final", "deterministic": True,
                     "z_mm": -4.0, "x_mm": 0.0, "pad_correction_mm": g.PAD_CORRECTION_MM,
                     "belief_model": "I",
                     "clamp": "x+zo", "run": f"{run}@final"},
            "rows": [{"i": i, "success": i >= fail, "realized_mm": [0.0, 0.0, -4.0]}
                     for i in range(100)]}


def _flipped_rows(fail=0):
    return [{"i": i, "where": "fail_bin", "success": i >= fail} for i in range(24)]


def _flipped(seed0, run, fail=0):
    return {"meta": {"seed0": seed0, "n": 24, "which": "final", "deterministic": True,
                     "where": "fail_bin", "flipped": True, "run": f"{run}@final"},
            "rows": _flipped_rows(fail)}


def _gate(rnd=2):
    return pl.pilot_gate(_yaml(ROOT / pl.files(rnd)["sheet_template"]) | {"round": rnd}) \
        | {"steps": 1_000_000}


def test_the_pilot_reader_on_a_later_rounds_seeds():
    run = "runs/cell_place_v2_r2_pilot_seed0"
    gate = _gate(2)
    assert g.place_pilot_gate_problems(gate) == []
    r = g.read_pilot(_cells(), _flipped(782550, run), _low_z(782400, run), gate=gate)
    assert r["verdict"] == "GO", r["problems"]
    assert (r["round"], r["run"]) == (2, "cell_place_v2_r2_pilot_seed0")
    # round 1's reader refuses round 2's probes, and round 2's refuses round 1's seeds
    assert g.read_pilot(_cells(), _flipped(782550, run), _low_z(782400, run))["verdict"] \
        == "INCOMPLETE"
    r1run = "runs/cell_place_v2_r1_pilot_seed0"
    assert g.read_pilot(_cells(), _flipped(782150, r1run), _low_z(782000, r1run),
                        gate=gate)["verdict"] == "INCOMPLETE"
    # another run's probes on the right seeds
    other = "runs/cell_place_v2_r3_pilot_seed0"
    bad = g.read_pilot(_cells(), _flipped(782550, other), _low_z(782400, run), gate=gate)
    assert bad["verdict"] == "INCOMPLETE" and any("not round 2's pilot" in p
                                                  for p in bad["problems"])
    # the bars are section 3's: 94/100 at low z misses
    assert g.read_pilot(_cells(), _flipped(782550, run), _low_z(782400, run, fail=6),
                        gate=gate)["verdict"] == "NO-GO"
    # gate problems: wrong seeds, round 1, a template's steps
    for change, why in ((dict(seeds={**gate["seeds"], "flipped": [782150, 782173]}),
                         "flipped seeds"), (dict(round=1), "a later round's"),
                        (dict(steps="[[TO DECIDE]]"), "steps")):
        assert any(why in p for p in g.place_pilot_gate_problems({**gate, **change})), why
    assert g.place_pilot_gate_problems(_gate(3)) == []
    # the ledger takes round 2's reading as round 2's only, and round 1's as round 1's
    rd = {**r, "gate": "pilot"}
    assert vl.event_from_reading("pilot", rd, "place_v2", 2)["verdict"] == "GO"
    with pytest.raises(ValueError, match="round 2's pilot reading, not round 1's"):
        vl.event_from_reading("pilot", rd, "place_v2", 1)
    r1r = g.read_pilot(_cells(), _flipped(782150, r1run), _low_z(782000, r1run))
    assert r1r["verdict"] == "GO" and r1r["round"] == 1
    assert vl.event_from_reading("pilot", {**r1r, "gate": "pilot"}, "place_v2", 1)


# --- the pilot probes' runner -------------------------------------------------------------------
@pytest.fixture(scope="module")
def pp():
    return importlib.import_module("run_place_v2_pilot_probes")


def _run_dir(base: Path, name: str, env_text: str) -> Path:
    run = base / name
    (run / "eval").mkdir(parents=True)
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    (run / "env_config.yaml").write_text(env_text)
    (run / "eval" / "cells.jsonl").write_text("".join(json.dumps(c) + "\n" for c in _cells()))
    return run


def _ns(run, out, go, ledger, rnd=1, **kw):
    return argparse.Namespace(**{"run": str(run), "round": rnd, "out_dir": str(out),
                                 "go": str(go), "ledger": str(ledger), "resume": False,
                                 "nice": 19, "dry_run": False, **kw})


def _standin(seeds, run, low_fail=0, touch=None):
    """A stand-in runner: writes each probe's output as the real one would."""
    calls = []

    def runner(cmd, log, env):
        out = Path(cmd[cmd.index("--out") + 1])
        calls.append(cmd)
        if "probes/place_v2_low_z.py" in cmd:
            out.write_text(json.dumps(_low_z(seeds["low_z"][0], run, low_fail)))
        elif "probes/pr1_probe_ckpt.py" in cmd:
            assert cmd[cmd.index("--seed0") + 1] == str(seeds["flipped"][0])
            out.write_text(json.dumps(_flipped_rows()))
        if touch is not None:
            touch.write_bytes(b"changed")
        log.write_text("stand-in\n")
        return 0
    return runner, calls


@pytest.fixture
def root1(tmp_path):
    """A throwaway checkout with round 1's env committed (HEAD for the GO line)."""
    repo = tmp_path / "root"
    (repo / "configs").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "cell_place_v2_TEMPLATE.yaml", repo / pv.ENV)
    p1._git(tmp_path, "init", "-q", "-b", "rehearsal", str(repo))
    p1._git(repo, "config", "user.email", "rehearsal@example.invalid")
    p1._git(repo, "config", "user.name", "rehearsal")
    head = p1._commit(repo, "rehearsal")
    go = tmp_path / "GO_PLACE_V2_R1"
    go.write_text(f"prereg {head}\npilot {head}\n")
    ledger = p1.write_ledger(tmp_path / "ledger.jsonl")
    run = _run_dir(tmp_path / "runs", "cell_place_v2_r1_pilot_seed0", (repo / pv.ENV).read_text())
    return {"repo": repo, "go": go, "ledger": ledger, "run": run, "out": tmp_path / "out"}


def test_the_runner_plans_round_1s_and_a_later_rounds_probes(pp, tmp_path):
    run = tmp_path / "cell_place_v2_r1_pilot_seed0"
    a = {s["name"]: s["args"] for s in pp.plan(run, 1)}
    assert a["low_z"] == ["probes/place_v2_low_z.py", str(run)]
    assert a["flipped_rows"][-8:] == ["--n", "24", "--seed0", "782150", "--where", "fail_bin",
                                      "--flipped", "yes"]
    a2 = {s["name"]: s["args"] for s in pp.plan(run, 2)}
    assert a2["low_z"][-2:] == ["--round", "2"] and "782550" in a2["flipped_rows"]
    assert "782850" in {s["name"]: s["args"] for s in pp.plan(run, 3)}["flipped_rows"]
    assert pp.seed_problems(1) == pp.seed_problems(2) == pp.seed_problems(3) == []
    assert pp.round_names(2)["go"].name == "GO_PLACE_V2_R2"
    assert pp.round_names(1)["go"].parent.name == "v44_place_v2_r1"
    assert pp.round_names(2)["go"].parent.name == "v44"


def test_the_runner_refuses_before_any_physics(pp, root1):
    r = root1
    a = _ns(r["run"], r["out"], r["go"], r["ledger"])
    assert pp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=0) == []
    bad = pp.preflight(a, text="# a CANDIDATE\n", root=r["repo"], jobs=0)
    assert any("Approved by the user" in b for b in bad), bad
    assert any("at most 2" in b for b in pp.preflight(a, text=APPROVED_TEXT, root=r["repo"],
                                                       jobs=2))
    other = _run_dir(r["run"].parent, "cell_place_r2_seed0", "x: 1\n")
    bad = pp.preflight(_ns(other, r["out"], r["go"], r["ledger"]), text=APPROVED_TEXT,
                       root=r["repo"], jobs=0)
    assert any("for cell_place_v2_r1_pilot_seed0 only" in b for b in bad), bad
    r["ledger"].write_text("")
    bad = pp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=0)
    assert any("the ledger: the bias check has not passed" in b for b in bad), bad
    p1.write_ledger(r["ledger"])
    r["go"].write_text("prereg x\n")
    assert any("no line 'pilot" in b for b in pp.preflight(a, text=APPROVED_TEXT,
                                                           root=r["repo"], jobs=0))
    r["go"].write_text(f"pilot {p1._git(r['repo'], 'rev-parse', 'HEAD')}\n")
    (r["run"] / "env_config.yaml").write_text("horizon: 299\n")
    assert any("is not configs/cell_place_v2.yaml" in b
               for b in pp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=0))
    r["out"].mkdir()
    (r["out"] / "low_z.json").write_text("{}")
    assert any("outputs are written once" in b
               for b in pp.preflight(a, text=APPROVED_TEXT, root=r["repo"], jobs=0))
    assert not any("outputs are written once" in b for b in pp.preflight(
        _ns(r["run"], r["out"], r["go"], r["ledger"], resume=True), text=APPROVED_TEXT,
        root=r["repo"], jobs=0))


def test_the_runner_reads_the_gate_with_a_stand_in(pp, root1):
    r = root1
    a = _ns(r["run"], r["out"], r["go"], r["ledger"])
    seeds = vss.place_pilot_seeds(1)
    runner, calls = _standin(seeds, str(r["run"]))
    res = pp.run_all(a, runner=runner, root=r["repo"])
    assert res["reading"]["verdict"] == "GO", res
    assert res["consistency"]["ok"] and len(calls) == 2
    assert all(c[:3] == ["nice", "-n", "19"] for c in calls)
    w = json.loads((r["out"] / "flipped.json").read_text())
    assert w["meta"]["seed0"] == 782150 and w["meta"]["flipped"] is True
    spec = json.loads((r["out"] / "spec.json").read_text())
    assert "gate" not in spec and spec["cells"].endswith("eval/cells.jsonl")
    # the reading is written once
    assert any("written once" in b for b in pp.preflight(a, text=APPROVED_TEXT, root=r["repo"],
                                                         jobs=0))


def test_the_runner_resumes_a_crashed_step_and_marks_a_changed_checkpoint(pp, root1):
    r = root1
    seeds = vss.place_pilot_seeds(1)
    r["out"].mkdir()
    (r["out"] / "low_z.json").write_text(json.dumps(_low_z(782000, str(r["run"]), fail=10)))
    a = _ns(r["run"], r["out"], r["go"], r["ledger"], resume=True)
    runner, calls = _standin(seeds, str(r["run"]), touch=r["run"] / "final_model.zip")
    res = pp.run_all(a, runner=runner, root=r["repo"])
    assert [c for c in calls if "probes/place_v2_low_z.py" in c] == []      # kept
    assert res["steps"]["low_z"] == "kept (finished before)"
    assert not res["consistency"]["checkpoint_unchanged"]
    assert res["reading"]["verdict"] == "INCOMPLETE"
    assert res["reading"]["verdict_as_read"] == "NO-GO"


def test_the_runner_reads_round_2_with_its_sheets_gate(pp, rig):
    repo = rig["repo"]
    env_text = (repo / pl.files(2)["env"]).read_text()
    run = _run_dir(rig["runs"], "cell_place_v2_r2_pilot_seed0", env_text)
    out = rig["runs"].parent / "out2"
    a = _ns(run, out, rig["go"], rig["ledger"], rnd=2)
    assert pp.preflight(a, text=APPROVED_TEXT, root=repo, jobs=0) == []
    runner, calls = _standin(vss.place_pilot_seeds(2), str(run))
    res = pp.run_all(a, runner=runner, root=repo)
    assert res["reading"]["verdict"] == "GO", res
    assert res["reading"]["round"] == 2
    spec = json.loads((out / "spec.json").read_text())
    assert spec["gate"]["seeds"]["low_z"] == [782400, 782499]
    assert "--round" in calls[0] and calls[0][calls[0].index("--round") + 1] == "2"
    # round 2's run on round 1's env is refused
    (run / "env_config.yaml").write_text((repo / pv.ENV).read_text())
    shutil.rmtree(out)
    assert any("is not configs/cell_place_v2_r2.yaml" in b
               for b in pp.preflight(a, text=APPROVED_TEXT, root=repo, jobs=0))


def test_the_low_z_probe_takes_a_later_rounds_seeds():
    lz = importlib.import_module("place_v2_low_z")
    assert lz.round_seed0(1) == lz.SEED0 == 782000
    assert lz.round_seed0(2) == 782400 and lz.round_seed0(3) == 782700
    assert lz.seed_problems(782400, 100, False, 2) == []
    assert "round 2's real probe runs reset seeds 782400-782499" in \
        lz.seed_problems(782000, 100, False, 2)[0]
    assert lz.seed_problems(782000, 100, False) == []


def test_the_runner_main_refuses_here_and_prints_its_plan(pp, tmp_path, capsys):
    rc = pp.main(["--run", str(tmp_path / "cell_place_v2_r1_pilot_seed0"), "--out-dir",
                  str(tmp_path / "o"), "--go", str(tmp_path / "GO"), "--ledger",
                  str(tmp_path / "l.jsonl"), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSE:" in out
    assert "step: low_z" in out and "step: flipped_rows" in out
    assert "then: v44_gates wrap seed0=782150 n=24" in out


# --- §17 B7 (decided by the user on 2026-12-19): later rounds are not cumulative across a failed
# round; a later round builds on the last round whose pilot was GO (else round 1) ----------------
def _r3_on(repo, head, base_rnd, steps=1_200_000):
    """Round 3's files on round `base_rnd`'s configs, its change a longer run."""
    fb, f3 = pl.files(base_rnd), pl.files(3)
    d = _yaml(ROOT / f3["sheet_template"])
    d["base"]["round"] = base_rnd
    for k in ("env", "ppo", "pilot"):
        d["base"][k] = fb[k]
        d["base"][f"{k}_sha256"] = pl.sha256_of(repo / fb[k])
    d["change"] = {"what": "rehearsal: a longer run", "fields": ["ppo.total_timesteps"],
                   "code_commit": head}
    d["approval"] = "approved by the user on 2026-12-21 (rehearsal)"
    d["pilot"]["steps"] = d["seeds"]["steps"] = steps
    (repo / f3["sheet"]).write_text(yaml.safe_dump(d))
    (repo / f3["env"]).write_text((repo / fb["env"]).read_text())
    for k in ("ppo", "pilot"):
        t = _yaml(repo / fb[k])
        t["env_config"], t["total_timesteps"] = f3["env"], steps
        (repo / f3[k]).write_text(yaml.safe_dump(t))
    return d


def test_b7_the_templates_name_the_base_round():
    assert _yaml(ROOT / pl.files(2)["sheet_template"])["base"]["round"] == 1
    base3 = _yaml(ROOT / pl.files(3)["sheet_template"])["base"]
    for k in ("round", "env", "ppo", "pilot"):              # filled after round 2 (the ledger's)
        assert str(base3[k]).startswith("[[AFTER ROUND 2"), k


def test_b7_the_sheet_names_a_base_round_and_its_files(rig):
    repo = rig["repo"]
    d = _r2_sheet(repo)
    assert pl.sheet_problems(d, 2) == []
    for br in (0, 2, 3, "1", True, None):                  # round 2 builds on round 1 only
        d["base"]["round"] = br
        assert any(b.startswith("base.round") for b in pl.sheet_problems(d, 2)), br
    d3 = _r3_on(repo, rig["head"], 1)
    assert pl.sheet_problems(d3, 3) == []
    d3["base"]["round"] = 2                                 # round 2 named, round 1's files given
    assert any("not round 2's" in b for b in pl.sheet_problems(d3, 3))


def test_b7_round_3_builds_on_the_last_round_whose_pilot_was_go(rig):
    repo, head = rig["repo"], rig["head"]
    after_nogo2 = _state(_nogo(1), _nogo(2))                # round 2 ended at a NO-GO pilot
    after_go2 = _state(_nogo(1), _go(2), _nolock(2))        # round 2's pilot GO, its seeds NO_LOCK
    assert vl.later_base_round(after_nogo2, "place_v2", 3) == 1
    assert vl.later_base_round(after_go2, "place_v2", 3) == 2
    # round 2's pilot NO-GO: its change (e2) is dropped; round 3 is round 1's configs + its own
    _r3_on(repo, head, 1)
    assert pl.repo_problems(repo, 3, after_nogo2) == []
    env3 = CellPlaceConfig.from_yaml(repo / pl.files(3)["env"])
    assert env3.release_over_pocket is None
    assert env3 == CellPlaceConfig.from_yaml(repo / pl.files(1)["env"])
    bad = pl.repo_problems(repo, 3, after_go2)
    assert any("builds on round 2's configs, not round 1's" in b for b in bad), bad
    # round 2's pilot GO (its seeds did not lock): round 3 keeps e2
    _r3_on(repo, head, 2)
    assert pl.repo_problems(repo, 3, after_go2) == []
    assert CellPlaceConfig.from_yaml(repo / pl.files(3)["env"]).release_over_pocket == 0.003
    bad = pl.repo_problems(repo, 3, after_nogo2)
    assert any("builds on round 1's configs, not round 2's" in b for b in bad), bad
    # e2 carried onto round 1's base after a NO-GO round 2 is a second change: refused
    _r3_on(repo, head, 1)
    (repo / pl.files(3)["env"]).write_text((repo / pl.files(2)["env"]).read_text())
    bad = pl.repo_problems(repo, 3, after_nogo2)
    assert any("beyond change.fields" in b and "release_over_pocket" in b for b in bad), bad
    # the base's bytes are checked whichever round it is
    _r3_on(repo, head, 1)
    p = repo / pl.files(1)["ppo"]
    p.write_text(p.read_text() + "\n# edited\n")
    assert any("round 1's configs changed" in b for b in pl.repo_problems(repo, 3, after_nogo2))
