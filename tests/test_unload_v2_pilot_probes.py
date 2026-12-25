"""v4.4 tooling: unload v2 round 1's pilot probes in one command (scripts/
run_unload_v2_pilot_probes.py): its plan (section 4's probes A and B on 780600-780699 and
780700-780729 at TB, the presentation on 780300-780429), its refusals, the consistency checks and
the gate reading, on stand-ins. Nothing is simulated: a stand-in runner writes each step's output
as the real tool would, and the real seeds are never spent."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from polypanda.evaluation import unload_present as up
from polypanda.evaluation import v44_gates as vg
from polypanda.training import unload_v2_round as uv

ROOT = Path(__file__).resolve().parents[1]
APPROVED = "Approved by the user on 2026-12-20.\n\n# v4.4 pre-registration\n"
CANDIDATE = "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n"
TESTERS = ("TA", "TB", "TC")
BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "rehearsal"}


@pytest.fixture(scope="module")
def pp():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("run_unload_v2_pilot_probes")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _env_yaml() -> str:
    return yaml.safe_dump(uv.env_expected(yaml.safe_load((ROOT / uv.ENV_TEMPLATE).read_text()),
                                          -1.5))


@pytest.fixture
def rig(tmp_path):
    """A repo with round 1's env committed, the GO line, a ledger where round 1's pilot may be
    read, and a stand-in pilot run (its checkpoint files, its env, its validations)."""
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / uv.ENV).write_text(_env_yaml())
    (repo / uv.B2_ENV).write_bytes((ROOT / uv.B2_ENV).read_bytes())   # the script arm's env
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "rehearsal@example.invalid")
    _git(repo, "config", "user.name", "rehearsal")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "rehearsal")
    head = _git(repo, "rev-parse", "HEAD")
    go = tmp_path / "GO_UNLOAD_V2_R1"
    go.write_text(f"prereg {head}\npilot {head}\n")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN)))
    run = tmp_path / "runs" / vg.UNLOAD_PILOT_RUN
    (run / "eval").mkdir(parents=True)
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    (run / "env_config.yaml").write_text(_env_yaml())
    cells = [{"timesteps": t, "n": 60, "success": 60, "damage_episodes": 0}
             for t in range(100_000, 4_100_000, 100_000)]
    (run / "eval" / "cells.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cells))
    a = argparse.Namespace(run=str(run), out_dir=str(tmp_path / "out"), g_sweep=None, nice=19,
                           go=str(go), ledger=str(ledger), resume=False, dry_run=False)
    return {"repo": repo, "run": run, "a": a, "tmp": tmp_path}


# --- stand-ins of the tools' outputs (as tests/test_v44_unload_pilot.py builds them) ------------
def probe_out(k, run, fail=()):
    w = vg.UNLOAD_PROBES[k]
    P = [{"i": i, "success": i not in fail, "failure": "not_held" if i in fail else None,
          "time_s": 8.0, "grip_belief_mm": None if i in fail else [0.1, 0.0, 1.0],
          "peak_force": 20.0, "tester": w["tester"] or TESTERS[i % 3]} for i in range(w["n"])]
    S = [{"i": i, "success": True, "time_s": 9.5, "peak_force": 20.0} for i in range(w["n"])]
    return {"summary": {"spec": f"{run}@final", "n": w["n"], "seed0": w["seed0"],
                        "tester": w["tester"],
                        "script_env": {"config": vg.UNLOAD_SCRIPT_ENV,
                                       "sha256": uv.B2_SHA256[uv.B2_ENV][:16],
                                       "grip_high_m": 0.02},
                        "paired": {"U2_time": {"all": {"median_s": -1.5, "ci95_s": [-1.6, -1.4],
                                                       "n": w["n"]}}}},
            "policy_rows": P, "script_rows": S}


def present_out(k, run, unload_fail=(), present_fail=(), time_s=8.0):
    w = vg.UNLOAD_PROBES[k]
    rows = []
    for i in range(w["n"]):
        r = {"i": i, "reset_seed": w["seed0"] + i, "present_seed": w["present0"] + i,
             "tester": w["tester"] or TESTERS[i % 3],
             "unload": {"success": i not in unload_fail,
                        "failure": "not_held" if i in unload_fail else None, "time_s": time_s,
                        "grip_belief_mm": None if i in unload_fail else [0.1, 0.0, 1.0]}}
        if i not in unload_fail:
            r.update(true_mm=[0.1, 0.0, -0.5], twist_deg=-0.5,
                     present={"success": i not in present_fail,
                              "failure": "off_front" if i in present_fail else None})
        rows.append(r)
    return {"judge": "render", "episodes": {"probe": k, **up.PILOT_PROBES[k]},
            "arms": {"policy": {"unload": f"run:{run}@final", "rows": rows}}}


def stand_in(run, calls, **over):
    """A runner that writes each step's stand-in output where the real tool would (--out)."""
    def runner(cmd, log, env):
        calls.append((cmd, env))
        out = Path(cmd[cmd.index("--out") + 1])
        name = out.stem
        if name in over.get("crash", ()):
            log.write_text("crashed\n")
            return 1
        k = name[-1]
        if name.startswith("probe_"):
            data = probe_out(k, run, **over.get(name, {}))
        else:
            data = present_out(k, run, **over.get(name, {}))
        if name in over.get("touch_model", ()):
            (run / "final_model.zip").write_bytes(b"another model")
        out.write_text(json.dumps(data))
        log.write_text("ok\n")
        return 0
    return runner


# --- the plan and the checks ----------------------------------------------------------------------
def test_the_plan_is_section_4s(pp, tmp_path):
    run = tmp_path / vg.UNLOAD_PILOT_RUN
    p = {s["name"]: s["args"] for s in pp.plan(run)}
    assert list(p) == ["probe_A", "probe_B", "present_A", "present_B"]
    # the script arm in B2's env (U1's comparator, +20 mm): the final review of 2026-12-19, B1
    assert p["probe_A"] == ["probes/ur2_pilot_reading.py", f"{run}@final", "--n", "100",
                            "--seed0", "780600", "--script-env", "configs/cell_unload_r3b2.yaml"]
    assert p["probe_B"] == ["probes/ur2_pilot_reading.py", f"{run}@final", "--n", "30",
                            "--tester", "TB", "--seed0", "780700", "--script-env",
                            "configs/cell_unload_r3b2.yaml"]
    assert pp.SCRIPT_ENV == uv.B2_ENV and pp.script_env_problems(ROOT) == []
    assert p["present_A"] == ["scripts/probe_unload_present.py", "--unload", f"run:{run}@final",
                              "--pilot-probe", "A"]
    assert pp.seed_problems() == []
    for rel in ("probes/ur2_pilot_reading.py", "scripts/probe_unload_present.py"):
        assert (ROOT / rel).exists()


def test_the_rehearsal_passes_its_preflight(pp, rig):
    assert pp.preflight(rig["a"], text=APPROVED, root=rig["repo"], jobs=0) == []
    assert pp.preflight(rig["a"], text=APPROVED, root=rig["repo"], jobs=1) == []


def test_the_cap_refuses_at_two_jobs_or_none_counted(pp, rig):
    """Section 9's cap (polypanda.training.v44_jobs), as run_place_v2_pilot_probes.py: it refuses
    when two jobs already run, or when the machine's jobs cannot be counted."""
    bad = pp.preflight(rig["a"], text=APPROVED, root=rig["repo"], jobs=2)
    assert bad == ["2 jobs running: at most 2 at once with this one (section 9)"], bad
    bad = pp.preflight(rig["a"], text=APPROVED, root=rig["repo"], jobs=None)
    assert bad == ["the jobs on the machine cannot be counted (polypanda.training.v44_jobs)"]


@pytest.mark.parametrize("breaks, why", [
    ("candidate", "Approved by the user"),
    ("no_go", "no GO file"),
    ("go_other", "is not HEAD or an ancestor"),
    ("not_drawn", "the ledger: the sets and the pool are not drawn"),
    ("pilot_read", "already had its pilot"),
    ("run_name", "spend their named seeds"),
    ("no_cells", "eval/cells.jsonl"),
    ("outputs", "written once"),
    ("env", "is not configs/cell_unload_v2.yaml"),
    ("script_env", "is not B2's"),
    ("no_script_env", "the script arm's env"),
])
def test_refusals(pp, rig, breaks, why):
    a, text = rig["a"], APPROVED
    if breaks == "candidate":
        text = CANDIDATE
    elif breaks == "no_go":
        Path(a.go).unlink()
    elif breaks == "go_other":
        Path(a.go).write_text(f"pilot {'0' * 40}\n")
    elif breaks == "not_drawn":
        Path(a.ledger).write_text(json.dumps(BIAS) + "\n")
    elif breaks == "pilot_read":
        with open(a.ledger, "a") as f:
            f.write(json.dumps({"kind": "pilot", "skill": "unload_v2", "round": 1,
                                "verdict": "GO"}) + "\n")
    elif breaks == "run_name":
        other = rig["tmp"] / "runs" / "cell_unload_r3b2_pilot_seed0"
        rig["run"].rename(other)
        a.run = str(other)
    elif breaks == "no_cells":
        (rig["run"] / "eval" / "cells.jsonl").unlink()
    elif breaks == "outputs":
        Path(a.out_dir).mkdir()
        (Path(a.out_dir) / "probe_A.json").write_text("{}")
    elif breaks == "env":
        (rig["run"] / "env_config.yaml").write_text(_env_yaml().replace("success: 13.0",
                                                                        "success: 10.0"))
    elif breaks == "script_env":
        p = rig["repo"] / uv.B2_ENV
        p.write_text(p.read_text() + "\n# changed\n")
    elif breaks == "no_script_env":
        (rig["repo"] / uv.B2_ENV).unlink()
    bad = pp.preflight(a, text=text, root=rig["repo"], jobs=0)
    assert any(why in b for b in bad), bad


# --- the run, with stand-ins ----------------------------------------------------------------------
def test_a_go_reading_and_its_record_command(pp, rig):
    calls = []
    res = pp.run_all(rig["a"], runner=stand_in(rig["run"], calls), python="PY", root=ROOT)
    assert [c[0][3:5] for c in calls] == [["PY", "probes/ur2_pilot_reading.py"]] * 2 + [
        ["PY", "scripts/probe_unload_present.py"]] * 2
    assert all(c[0][:3] == ["nice", "-n", "19"] for c in calls)
    env = calls[0][1]
    assert env["PYTHONPATH"].split(":")[0] == str(ROOT / "src") and env["OMP_NUM_THREADS"] == "1"
    assert res["consistency"]["ok"], res["consistency"]
    r = res["reading"]
    assert r["verdict"] == "GO", r["problems"]
    out = Path(rig["a"].out_dir)
    assert json.loads((out / "reading.json").read_text())["gate"] == "unload-pilot"
    spec = json.loads((out / "spec.json").read_text())
    assert spec["cells"] == str(rig["run"] / "eval" / "cells.jsonl")


def test_a_presentation_rerun_that_differs_is_incomplete_and_located(pp, rig):
    calls = []
    res = pp.run_all(rig["a"], runner=stand_in(rig["run"], calls,
                                               present_B={"time_s": 8.01}), root=ROOT)
    assert res["consistency"]["agreement"]["B"]["fields"] == ["time_s"]
    assert res["consistency"]["agreement"]["A"] == "the same unloads, episode by episode"
    assert not res["consistency"]["ok"]
    assert res["reading"]["verdict"] == "INCOMPLETE"
    assert any("differ from probe B's" in p for p in res["reading"]["problems"])


def test_a_checkpoint_changed_midway_is_incomplete(pp, rig):
    calls = []
    res = pp.run_all(rig["a"], runner=stand_in(rig["run"], calls, touch_model=("probe_B",)),
                     root=ROOT)
    assert not res["consistency"]["checkpoint_unchanged"]
    assert res["reading"]["verdict"] == "INCOMPLETE"
    assert res["reading"]["verdict_as_read"] == "GO"


def test_a_no_go_is_read_as_such(pp, rig):
    calls = []
    res = pp.run_all(rig["a"], runner=stand_in(rig["run"], calls,
                                               present_A={"present_fail": (1, 2)}), root=ROOT)
    assert res["reading"]["verdict"] == "NO-GO" and res["reading"]["failed"] == ["5_presentation"]


def test_a_crashed_step_is_rerun_alone_with_resume(pp, rig):
    calls = []
    res = pp.run_all(rig["a"], runner=stand_in(rig["run"], calls, crash=("present_A",)),
                     root=ROOT)
    assert res["steps"]["present_A"] == "exit 1 (no output)"
    assert res["reading"]["verdict"] == "INCOMPLETE"
    assert any("present_A missing" in p for p in res["reading"]["problems"])
    # the crash rule (section 0): the crashed job only is rerun; the reading is written anew
    out = Path(rig["a"].out_dir)
    (out / "reading.json").unlink()
    rig["a"].resume = True
    assert pp.preflight(rig["a"], text=APPROVED, root=rig["repo"], jobs=0) == []
    calls.clear()
    res = pp.run_all(rig["a"], runner=stand_in(rig["run"], calls), root=ROOT)
    assert [Path(c[0][c[0].index("--out") + 1]).stem for c in calls] == ["present_A"]
    assert res["steps"]["probe_A"] == "kept (finished before)"
    assert res["reading"]["verdict"] == "GO"


def test_dry_run_refuses_the_real_seeds_without_the_go(pp, tmp_path, capsys):
    run = tmp_path / vg.UNLOAD_PILOT_RUN
    rc = pp.main(["--run", str(run), "--out-dir", str(tmp_path / "o"), "--dry-run",
                  "--go", str(tmp_path / "no_go"), "--ledger", str(tmp_path / "no_ledger")])
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSE" in out and "no GO file" in out
    assert "--seed0 780600" in out and "--pilot-probe B" in out
    assert not (tmp_path / "o").exists()
