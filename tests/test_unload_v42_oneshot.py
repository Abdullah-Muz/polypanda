"""v4.2 unload: the one-shot evaluator (scripts/evaluate_unload_v42.py) and its report
(scripts/unload_v42_report.py), before the lock. Nothing here runs a one-shot set: the refusals
come before any episode, and the plumbing check runs the script on two development episodes.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EV = _script("evaluate_unload_v42")
REP = _script("unload_v42_report")
DEV = _script("evaluate_unload_policy_dev")
SCRIPT_RUN = json.loads((ROOT / "results" / "v4" / "v42_sets" / "unload_dev.json").read_text())


def _cli(*args, tmp_path):
    out = tmp_path / "out.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_unload_v42.py"), *args,
                        "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    return r, out


def test_it_refuses_the_development_set(tmp_path):
    for extra in ([], ["--one-shot"]):
        r, out = _cli("unload_dev_v1", *extra, "--script", tmp_path=tmp_path)
        assert r.returncode != 0 and "development set" in r.stderr and not out.exists()
    with pytest.raises(SystemExit):
        EV.load_set("unload_dev_v1", True)
    with pytest.raises(SystemExit):
        EV.load_set("cell_pick_final_v1", True)


@pytest.mark.parametrize("name", ["unload_final_v1", "unload_stretch_v1"])
def test_a_one_shot_set_needs_one_shot_and_runs_whole(tmp_path, name):
    r, out = _cli(name, "--script", tmp_path=tmp_path)
    assert r.returncode != 0 and "--one-shot" in r.stderr and not out.exists()
    r, out = _cli(name, "--one-shot", "--script", "--n", "3", tmp_path=tmp_path)
    assert r.returncode != 0 and "whole and once" in r.stderr and not out.exists()


def test_the_sets_are_as_recorded():
    for name in EV.ONE_SHOT:
        data = EV.load_set(name, True)
        assert data["digest"] == EV.DIGESTS[name] and len(data["episodes"]) == 300


def test_it_stops_on_a_digest_mismatch(tmp_path):
    data = json.loads((ROOT / "eval_sets" / "unload_final_v1.json").read_text())
    bad = json.loads(json.dumps(data))
    bad["episodes"][7]["noise_seed"] += 1                  # an episode changed, the digest kept
    p = tmp_path / "unload_final_v1.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="digest"):
        EV.load_set("unload_final_v1", True, p)
    bad["digest"] = EV.digest_of(bad["episodes"])         # self-consistent, not the recorded one
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="digest"):
        EV.load_set("unload_final_v1", True, p)
    short = dict(data, episodes=data["episodes"][:299])
    short["digest"] = EV.digest_of(short["episodes"])
    p.write_text(json.dumps(short))
    with pytest.raises(SystemExit):
        EV.load_set("unload_final_v1", True, p)


def test_it_refuses_without_an_unload_lock(tmp_path):
    p = tmp_path / "cell_locks.yaml"
    p.write_text((ROOT / "configs" / "cell_locks.yaml").read_text().split("\nunload:")[0])
    with pytest.raises(SystemExit, match="no unload lock"):
        EV.unload_lock(p)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def test_a_policy_runs_only_as_its_lock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs" / "cell_unload_r2_seed0"
    run.mkdir(parents=True)
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    good = [_sha(run / "final_model.zip"), _sha(run / "final_vecnormalize.pkl")]
    lock = {"run": "runs/cell_unload_r2_seed{seed}@final", "seeds": {0: good}}
    assert EV.lock_problems(Path("runs/cell_unload_r2_seed0"), 0, lock) == []
    assert EV.lock_problems(Path("runs/cell_unload_r2_seed0"), None, lock)
    assert EV.lock_problems(Path("runs/cell_unload_r2_seed0"), 1, lock)
    other = tmp_path / "runs" / "elsewhere"
    other.mkdir()
    for f in ("final_model.zip", "final_vecnormalize.pkl"):
        (other / f).write_bytes((run / f).read_bytes())
    assert any("not the lock's run" in p for p in EV.lock_problems(other, 0, lock))
    (run / "final_model.zip").write_bytes(b"another model")
    assert any("not the lock's" in p for p in EV.lock_problems(run, 0, lock))
    assert any("checkpoint" in p for p in EV.lock_problems(
        run, 0, dict(lock, run="runs/cell_unload_r2_seed{seed}@best")))


def test_the_script_is_the_development_baselines():
    """The one-shot's script env is the one the development baseline ran in
    (evaluate_v42_dev_scripts.unload), and through the shared episode loop it gives the committed
    development rows (two episodes of unload_dev_v1: the script's baseline run, no policy)."""
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    dev_env = replace(CellUnloadConfig(), fast_scripts=True).for_evaluation()
    assert replace(EV.config("unload_final_v1"), fast_scripts=True) == dev_env
    stretch = replace(EV.config("unload_stretch_v1"), fast_scripts=True)
    assert stretch.variation != dev_env.variation
    assert replace(stretch, variation=dev_env.variation) == dev_env
    data = DEV.the_set("unload_dev_v1")
    env = CellUnloadEnv(dev_env)
    try:
        rows = EV.run_rows(env, env.standin_policy, data["episodes"][:2], "check")
    finally:
        env.close()
    for r, s in zip(rows, SCRIPT_RUN["rows"][:2], strict=True):
        assert {k: r[k] for k in DEV.CHECK_KEYS} == {k: s[k] for k in DEV.CHECK_KEYS}
        assert r["in_hand_mm"] is not None


def _run(rows, set_="unload_final_v1", digest="105d3ec223ab"):
    return {"git": "x", "actor": {}, "rows": rows,
            "summary": {"set": set_, "set_digest": digest, "actor": {}}}


def test_the_report_reads_u1_to_u3_and_the_verdict():
    rows = SCRIPT_RUN["rows"][:200] + SCRIPT_RUN["rows"][:100]
    rows = [dict(r, i=k) for k, r in enumerate(rows)]
    same = REP.seed_report(_run(rows), _run(rows))
    assert same["U1"]["met"] and same["U1"]["allowed_on_this_set"] == 3
    assert same["U1"]["success"] == "300/300" and same["U1"]["success_wilson_95"][1] == 1.0
    assert same["verdict"] == "tie" and not same["U2_time"]["met"]
    faster = [dict(r, time_s=r["time_s"] - 1.0) for r in rows]
    assert REP.seed_report(_run(faster), _run(rows))["verdict"] == "win"
    four = [dict(r, success=False, failure="jammed") if r["i"] < 4 else r for r in faster]
    rep = REP.seed_report(_run(four), _run(rows))
    assert rep["U1"]["success"] == "296/300" and not rep["U1"]["met"] and rep["verdict"] == "miss"
    assert rep["U1"]["jammed_policy_script"] == [4, 0]
    assert rep["in_hand_at_handoff"]["policy"] == {"n": 0}     # (the dev rows hold no split)
    with pytest.raises(SystemExit):
        REP.seed_report(_run(rows, digest="other"), _run(rows))
    with pytest.raises(SystemExit):
        REP.seed_report(_run(rows, set_="unload_stretch_v1"), _run(rows))
