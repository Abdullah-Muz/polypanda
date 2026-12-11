"""v4.2 unload round 1: the learned unload's development-set evaluator
(scripts/evaluate_unload_policy_dev.py; docs/v4_2_unload_r1.md).

It runs unload_dev_v1 only, refusing the one-shot sets before anything is loaded; its pairing
with the script reads U1-U3 as the targets do; and, as a plumbing check, the env's scripted unload
run through it in round 1's env for evaluation gives the script's own committed rows. No episode
of unload_final_v1 or unload_stretch_v1 is run."""

import importlib.util
import json
import math
import subprocess
import sys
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


EV = _script("evaluate_unload_policy_dev")
SCRIPT_RUN = json.loads((ROOT / "results" / "v4" / "v42_sets" / "unload_dev.json").read_text())


@pytest.mark.parametrize("name", ["unload_final_v1", "unload_stretch_v1", "place_dev_v1",
                                  "cell_pick_final_v1"])
def test_it_refuses_every_set_but_unload_dev(name):
    with pytest.raises(ValueError):
        EV.the_set(name)


def test_it_reads_unload_dev():
    data = EV.the_set("unload_dev_v1")
    assert data["digest"] == "6680b25a8ce7" and len(data["episodes"]) == 200


@pytest.mark.parametrize("name", ["unload_final_v1", "unload_stretch_v1"])
def test_the_command_line_refuses_a_one_shot_set_before_loading_anything(tmp_path, name):
    out = tmp_path / "x.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_unload_policy_dev.py"),
                        str(tmp_path / "no_such_run"), "--set", name, "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "ValueError" in r.stderr and name in r.stderr
    assert not out.exists()


def test_the_script_against_itself_is_a_tie():
    rows = SCRIPT_RUN["rows"]
    c = EV.compare(rows, rows)
    assert c["policy_success"] == c["script_success"] == "200/200"
    assert c["U1"]["met"] and c["U1"]["allowed_on_this_set"] == 2
    assert c["U1"]["only_policy_failed"] == c["U1"]["only_script_failed"] == 0
    assert c["U2_time"]["all"]["median_s"] == 0.0 and not c["U2_time"]["met"]
    assert c["U3_nest_force_p90"]["policy_over_script"] == 1.0
    assert not c["U3_nest_force_p90"]["met"]
    assert c["dev_read"] == "tie"


def test_the_pairing_reads_a_win_and_a_miss():
    rows = SCRIPT_RUN["rows"]
    faster = [dict(r, time_s=r["time_s"] - 1.0, peak_force=r["peak_force"] * 0.5) for r in rows]
    c = EV.compare(faster, rows)
    assert c["U2_time"]["met"] and c["U3_nest_force_p90"]["met"] and c["dev_read"] == "win"
    broken = [dict(r, success=False, failure="jammed") if r["i"] < 3 else r for r in rows]
    c = EV.compare(broken, rows)
    assert c["U1"]["failures"] == 3 and not c["U1"]["met"] and c["dev_read"] == "miss"
    assert c["U1"]["jammed_policy_script"] == [3, 0]
    with pytest.raises(ValueError):
        EV.compare(rows[1:], rows[:-1])


def test_the_scripted_unload_through_it_gives_the_scripts_rows(tmp_path):
    """The evaluator's episode setup is the script's run's: the env's scripted unload, in round
    1's env for evaluation (configs/cell_unload_r1.yaml), reproduces the committed rows."""
    out = tmp_path / "check.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_unload_policy_dev.py"),
                    "--check-script", "--n", "3", "--out", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    got = json.loads(out.read_text())
    assert got["summary"]["check_script_rows_differ"] == []
    for r, s in zip(got["rows"], SCRIPT_RUN["rows"][:3], strict=True):
        assert {k: r[k] for k in EV.CHECK_KEYS} == {k: s[k] for k in EV.CHECK_KEYS}
    # the module's place in the hand at the hand-off: the outcome's own offset and height, split
    # into the pads' and the fingers' axes
    for r in got["rows"]:
        x, y, z = r["in_hand_mm"]
        assert abs(math.hypot(x, y) - r["offset_mm"]) < 1e-3
        assert abs(z - r["height_mm"]) < 1e-3
    hand = got["summary"]["in_hand_at_handoff"]["policy"]
    assert hand["n"] == 3 and hand["off_axis_mm"]["over_3mm"] == 0


def test_the_grip_belief_is_additive_to_round_2s_rows(tmp_path):
    """Round 3's `grip_belief_mm` (docs/v4_2_unload_r3.md section 7) only adds to a row: the
    env's scripted unload in round 2's env for evaluation gives, on the first two episodes,
    every field of round 2's committed rows exactly (seed 0's dev run's script rerun, the same
    env and episodes), plus the belief, near 0 along the pads (the script aims at the estimate)."""
    r2 = json.loads((ROOT / "results" / "v4" / "v42_unload_r2" / "dev_seed0.json").read_text())
    out = tmp_path / "check.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_unload_policy_dev.py"),
                    "--check-script", "--env", str(ROOT / "configs" / "cell_unload_r2p2.yaml"),
                    "--n", "2", "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    got = json.loads(out.read_text())
    for r, old in zip(got["rows"], r2["script_rerun_rows"][:2], strict=True):
        assert set(r) == set(old) | {"grip_belief_mm"}
        assert {k: r[k] for k in old} == old
        assert old["held"] and abs(r["grip_belief_mm"][0]) < 0.2 and r["grip_belief_mm"][1] == 0.0
    b = got["summary"]["cell_belief_at_grip"]["policy"]
    assert b["n"] == 2 and b["x_abs_p50_p90_max"][2] < 0.2
    # the summary's earlier parts are unchanged in kind
    assert {"policy", "paired_with_script", "check_script_rows_differ",
            "in_hand_at_handoff"} <= set(got["summary"])


def _row(i, xyz, success=True, tilt=0.5):
    return {"i": i, "tester": "TA", "success": success, "in_hand_mm": xyz, "tilt_deg": tilt}


def test_the_place_in_the_hand_is_read_over_the_successes_against_a_centred_belief():
    rows = [_row(0, [0.5, 0.0, -1.0]), _row(1, [-3.5, 0.1, -1.2]),
            _row(2, [1.0, 0.0, 4.0], tilt=1.5),
            _row(3, [9.0, 0.0, 9.0], success=False), _row(4, None, success=False),
            {"i": 5, "tester": "TB", "success": True, "tilt_deg": 0.2}]  # (no measure: skipped)
    h = EV.in_hand_summary(rows)
    assert h["n"] == 3
    assert h["along_pads_x_mm"]["over_3mm"] == 1 and h["along_pads_x_mm"]["median_signed"] == 0.5
    assert h["along_pads_x_mm"]["abs_p50_p90_max"][2] == 3.5
    assert h["along_fingers_z_mm"]["over_3mm"] == 1
    assert h["along_fingers_z_mm"]["median_signed"] == -1.0
    assert h["off_axis_mm"]["over_3mm"] == 1 and h["pads_or_fingers_over_3mm"] == 2
    assert h["tilt_in_hand_deg"]["over_1deg"] == 1
    assert [e["i"] for e in h["episodes_over_3mm"]] == [1, 2]
    assert [EV._over(r) for r in rows] == [False, True, True, False, False, False]
    assert EV.in_hand_summary([_row(0, None, success=False)]) == {"n": 0}
