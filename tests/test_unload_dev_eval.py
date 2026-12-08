"""v4.2 unload round 1: the learned unload's development-set evaluator
(scripts/evaluate_unload_policy_dev.py; docs/v4_2_unload_r1.md).

It runs unload_dev_v1 only, refusing the one-shot sets before anything is loaded; its pairing
with the script reads U1-U3 as the targets do; and, as a plumbing check, the env's scripted unload
run through it in round 1's env for evaluation gives the script's own committed rows. No episode
of unload_final_v1 or unload_stretch_v1 is run."""

import importlib.util
import json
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
