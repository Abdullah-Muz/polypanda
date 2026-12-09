"""The pick's one-shot evaluator and its report (scripts/evaluate_pick_v42.py,
scripts/pick_v42_report.py; docs/v4_2_targets.md section 4.2 and the pick lock)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_pick_v42 as ev  # noqa: E402
import pick_v42_report as rep  # noqa: E402


def test_the_one_shot_sets_need_the_flag_and_match_their_digests():
    for name in ev.ONE_SHOT:
        with pytest.raises(SystemExit, match="one-shot"):
            ev.load_set(name, one_shot=False)
    data = ev.load_set("cell_pick_final_v1", one_shot=True)        # (reads, runs nothing)
    assert data["digest"] == "21f9f3bbf1d0" and len(data["episodes"]) == 300
    assert ev.load_set("cell_pick_dev_v1", one_shot=False)["digest"] == "cb409e1945da"


def test_a_policy_runs_a_one_shot_set_only_as_its_lock(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "cell_pick_r3_seed0"
    run.mkdir(parents=True)
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    monkeypatch.chdir(tmp_path)
    sha = [ev.sha16(run / "final_model.zip"), ev.sha16(run / "final_vecnormalize.pkl")]
    lock = {"run": "runs/cell_pick_r3_seed{seed}@final", "seeds": {0: sha, 1: sha}}
    assert ev.lock_problems(run, 0, lock) == []
    assert ev.lock_problems(run, None, lock)                         # (no seed)
    assert ev.lock_problems(run, 2, lock)                            # (no lock for it)
    assert ev.lock_problems(run, 1, lock)                            # (another seed's run)
    (run / "final_model.zip").write_bytes(b"another model")
    assert any("not the lock's" in p for p in ev.lock_problems(run, 0, lock))


def _row(i, success=True, ins=True, search=True, t=5.0, f=20.0, off=0.6, failure=None):
    held = success or failure not in (None, "dropped")
    r = {"i": i, "tester": "TB",
         "actor": {"success": success, "failure": failure, "held": held, "time_s": t,
                   "peak_force": f, "offset_mm": off, "pushed_mm": 1.0}}
    if held:
        r["insert_policy"], r["insert_search"] = {"success": ins}, {"success": search}
    return r


def _run(rows):
    return {"summary": {"set_digest": "x", "pick": {}}, "rows": rows}


def test_the_report_judges_each_k_and_gives_the_verdict():
    scr = _run([_row(i, t=7.0, f=10.0, off=0.55) for i in range(300)])
    fast = _run([_row(i, t=5.0, f=20.0, off=0.6) for i in range(300)])
    out = rep.compare(fast, scr)
    assert out["K1"]["met"] and out["K2"]["met"] and out["K3"]["met"]
    assert not out["K4"]["met"] and not out["K5"]["met"] and out["verdict"] == "win"
    assert out["K3"]["median_policy_minus_script_s"] == -2.0
    slow = _run([_row(i, t=7.0, f=20.0, off=0.6) for i in range(300)])
    assert rep.compare(slow, scr)["verdict"] == "tie"
    # 4 failed picks: K1 misses (296 < 297) and the verdict is a miss, whatever wins
    bad = _run([_row(i, success=i >= 4, failure=None if i >= 4 else "dropped", t=5.0)
                for i in range(300)])
    out = rep.compare(bad, scr)
    assert out["K1"]["success"] == "296/300" and not out["K1"]["met"]
    assert out["verdict"] == "miss"
    # 12 insertions lost from the policy's grasps: K2 misses (McNemar 12 / 0)
    lost = _run([_row(i, ins=i >= 12, t=5.0) for i in range(300)])
    out = rep.compare(lost, scr)
    assert not out["K2"]["met"] and out["K2"]["mcnemar_exact_p"] < 0.05
    assert out["verdict"] == "miss"
    # a knock more than the script misses K1 even at 299/300
    knock = _run([_row(i, success=i > 0, failure=None if i else "knocked", t=5.0)
                  for i in range(300)])
    assert not rep.compare(knock, scr)["K1"]["met"]
