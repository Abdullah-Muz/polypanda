"""scripts/v41_cell_report.py on small synthetic results in run_test_cell.py's format (no
simulation)."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v41_cell_report",
                                              ROOT / "scripts/v41_cell_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

COMMIT = "07aec4f" + "0" * 33


def module(seed, i, sorted_to, good=True, reject_reason=None, rework_reason=None):
    judged = sorted_to in ("pass_tray", "fail_bin")
    return {"index": i, "serial": f"M{seed:04d}-{i:04d}", "good": good, "electrical_pass": good,
            "defect": None if good else "solder", "electrical_defect": None, "severity": 1.0,
            "residue": 0.0, "scan": {"read": True, "tries": 1}, "tester": "TA",
            "inserts": [{"attempt": 0, "seated": sorted_to != "rework_tray", "s": 7.0,
                         "peak_force": 10.0}],
            "test_result": "pass" if judged else None, "vision": None,
            "verdict": None, "reject_reason": reject_reason, "rework_reason": rework_reason,
            "sorted_to": sorted_to, "failures": [], "t_taken": 1.0,
            "t_test_start": 2.0, "t_sorted": 3.0 if sorted_to else None, "judged": judged,
            "correct": (sorted_to == "pass_tray" and good)
            or (sorted_to == "fail_bin" and not good)}


def door(kind, command, force=None, ok=True, slams=0, inside=True):
    d = {"t": 0.0, "s": 4.0, "tester": {"lid": "TA", "drawer": "TB"}.get(kind, "TC"),
         "kind": kind, "command": command, "ok": ok, "success": ok}
    if kind == "pneumatic":
        return d | {"signal": command}
    return d | {"steps": 50, "failure": None, "peak_force": force, "slams": slams,
                "handover": {"height": 0.1, "radial": 0.0, "side": 0.0, "yaw_deg": 0.0,
                             "inside": inside}}


def shift(seed, judged, shift_s, not_tested=0, doors=None, false_reject=False):
    """A 30-module shift: `judged` sorted (PASS, or one good module in FAIL), `not_tested` in
    the REWORK tray, the rest not sorted."""
    mods = []
    for i in range(30):
        if i < judged:
            fr = false_reject and i == 0
            mods.append(module(seed, i, "fail_bin" if fr else "pass_tray",
                               reject_reason="vision" if fr else None))
        elif i < judged + not_tested:
            mods.append(module(seed, i, "rework_tray", rework_reason="not_seated"))
        else:
            mods.append(module(seed, i, None))
    doors = doors if doors is not None else [door("lid", "open", 10.0),
                                             door("drawer", "close", 3.0),
                                             door("pneumatic", "open")]
    kpis = {"modules": 30, "sorted": judged, "not_tested": not_tested, "shift_s": shift_s,
            "timed_out": False, "modules_per_hour": round(judged / shift_s * 3600, 1),
            "utilization": {"TA": 0.2, "TB": 0.2, "TC": 0.2}, "operator": {"tray swap": 3},
            "operator_interventions": 0, "failures_by_stage": {},
            "activity_total_s": {"insert": shift_s / 4, "fetch": shift_s / 4}}
    testers = {"TA": {"kind": "lid"}, "TB": {"kind": "drawer"}, "TC": {"kind": "pneumatic"}}
    return {"config": {"n": 30, "seed": seed, "testers": testers}, "kpis": kpis, "modules": mods,
            "events": [], "doors": doors, "activities": [], "timeline": []}


def result(cell, shifts, commit=COMMIT, dirty=False, final=True, hashes=None):
    d, ins = report.actors(cell)
    for s in shifts:
        s["config"] |= {"door": d, "insertion": ins}
    judged = sum(s["kpis"]["sorted"] for s in shifts)
    span = sum(s["kpis"]["shift_s"] for s in shifts)
    args = {"n": 30, "seeds": [s["config"]["seed"] for s in shifts], "door": d,
            "insertion": ins, "learned": None, "testers": "planned", "handover": "door_start",
            "nest_belief": "camera", "cycle_s": 45.0, "no_dressing": False,
            "final_shift": final}
    if cell in report.LEARNED:
        seed = int(cell[-1])
        args["learned"] = seed
        skills = {}
        for slot, actor in (("door", d), ("insertion", ins)):
            m, v = (hashes or report.LOCKS)[slot][seed]
            skills[slot] = {"actor": actor, "checkpoint": "final", "model_sha256": m,
                            "vecnormalize_sha256": v, "locked_seed": seed}
    else:
        skills = {"door": {"actor": d}, "insertion": {"actor": ins}}
    return {"args": args, "git": {"commit": commit, "dirty": dirty}, "skills": skills,
            "summary": {"modules_per_hour": round(judged / span * 3600, 1),
                        "not_tested": sum(s["kpis"]["not_tested"] for s in shifts)},
            "shifts": shifts}


def write(tmp_path, cells: dict) -> Path:
    for name, data in cells.items():
        (tmp_path / report.file_name(name)).write_text(json.dumps(data))
    return tmp_path


def six(judged, shift_s, not_tested=0, **kw):
    """Six final shifts, each with these numbers (or per-shift lists)."""
    pick = lambda x, i: x[i] if isinstance(x, list) else x  # noqa: E731
    return [shift(1001 + i, pick(judged, i), pick(shift_s, i), pick(not_tested, i), **kw)
            for i in range(6)]


def test_pooled_is_total_over_total_and_decides_c1(tmp_path):
    # scripted: shifts of 1800 s and 3600 s alternate (60 and 30 /h): pooled 40 /h, while the
    # mean of the per-shift rates would be 45 /h. learned: 2500 s each, 43.2 /h. Pooled: MET
    # (43.2 > 40), although the learned cell is lower on half the shifts.
    scripted = six(30, [1800.0, 3600.0] * 3)
    cells = {"scripted": result("scripted", scripted),
             "learned_seed0": result("learned_seed0", six(30, 2500.0)),
             "learned_seed1": result("learned_seed1", six(29, [1800.0, 3600.0] * 3)),
             "learned_seed2": result("learned_seed2", six(30, [1800.0, 3600.0] * 3))}
    r = report.build(write(tmp_path, cells))
    assert r["integrity"]["problems"] == []
    assert r["missing"] == ["straight_down"]
    t = r["throughput"]["scripted"]
    assert t["judged"] == 180 and t["shift_s"] == 16200.0
    assert abs(t["per_hour"] - 40.0) < 1e-9
    c1 = r["C1"]["learned_seed0"]
    assert abs(c1["learned_per_hour"] - 43.2) < 1e-9 and c1["met"] is True
    assert c1["paired_descriptive"] == {"higher": 3, "lower": 3, "equal": 0, "shifts": 6}
    assert r["C1"]["learned_seed1"]["met"] is False          # fewer judged in the same time
    assert r["C1"]["learned_seed2"]["met"] is False          # a tie is MISSED
    assert r["C1"]["learned_seed2"]["paired_descriptive"]["equal"] == 6
    text = report.markdown(r)
    assert "C1, learned seed 0: MET" in text and "C1, learned seed 2: MISSED" in text
    assert "straight_down" in text.split("Cells MISSING:")[1].split("\n")[0]


def test_c2_no_more_than_scripted(tmp_path):
    cells = {"scripted": result("scripted", six(28, 2000.0, not_tested=[1, 0, 0, 0, 0, 1])),
             "learned_seed0": result("learned_seed0", six(28, 2000.0, not_tested=[0, 0, 2, 0, 0,
                                                                                    0])),
             "learned_seed1": result("learned_seed1", six(28, 2000.0, not_tested=[0, 0, 0, 0,
                                                                                    0, 0])),
             "learned_seed2": result("learned_seed2", six(28, 2000.0, not_tested=[1, 1, 1, 0,
                                                                                    0, 0]))}
    r = report.build(write(tmp_path, cells))
    assert r["integrity"]["problems"] == []
    assert r["C2"]["learned_seed0"] == {"shifts": list(report.FINAL_SEEDS), "learned": 2,
                                        "scripted": 2, "met": True}     # equal: MET
    assert r["C2"]["learned_seed1"]["met"] is True
    assert r["C2"]["learned_seed2"]["met"] is False and r["C2"]["learned_seed2"]["learned"] == 3
    assert r["C3"]["learned_seed2"]["not_tested_by_reason"] == {"not_seated": 3}


def test_missing_cells_are_pending(tmp_path):
    r = report.build(write(tmp_path, {"learned_seed0": result("learned_seed0",
                                                              six(30, 1800.0))}))
    assert r["missing"] == ["scripted", "learned_seed1", "learned_seed2", "straight_down"]
    assert all(r["C1"][c]["met"] is None and r["C2"][c]["met"] is None
               for c in report.LEARNED)
    text = report.markdown(r)
    assert "C1, learned seed 0: PENDING" in text
    empty = report.build(tmp_path / "nothing_here")
    assert empty["present"] == [] and "no cell results found" in empty["integrity"]["problems"]
    report.markdown(empty)                                   # prints without failing


def test_integrity_flags_and_dev_relaxes_only_seeds_and_flag(tmp_path):
    wrong = {"door": dict(report.LOCKS["door"]), "insertion": dict(report.LOCKS["insertion"])}
    wrong["door"][1] = ("0" * 16, report.LOCKS["door"][1][1])
    learned2 = six(30, 1800.0)
    learned2[3]["modules"][5]["good"] = False                # a different hidden truth
    cells = {"scripted": result("scripted", six(30, 2000.0)),
             "learned_seed0": result("learned_seed0", six(30, 1800.0), dirty=True),
             "learned_seed1": result("learned_seed1", six(30, 1800.0), hashes=wrong),
             "learned_seed2": result("learned_seed2", learned2, commit="f" * 40),
             "straight_down": result("straight_down", [shift(1, 25, 2000.0)], final=False)}
    probs = report.build(write(tmp_path, cells))["integrity"]["problems"]
    text = "\n".join(probs)
    assert "different commits" in text
    assert "learned_seed0: not run from a clean tree" in text
    assert "learned_seed1: the door policy's sha256 prefixes" in text and "NOT the lock's" in text
    assert "learned_seed2 shift 1004: hidden truths differ" in text
    assert "straight_down: not run with --final-shift" in text
    assert "straight_down: shift seeds [1]" in text
    assert "straight_down: shifts [1], scripted has" in text
    dev = "\n".join(report.build(tmp_path, dev=True)["integrity"]["problems"])
    assert "--final-shift" not in dev and "the lock says [1001" not in dev
    assert "different commits" in dev and "NOT the lock's" in dev     # still checked in dev
    assert "straight_down: shifts [1], scripted has" in dev


def test_integrity_checks_the_results_own_summary(tmp_path):
    bad = result("scripted", six(30, 2000.0))
    bad["summary"]["modules_per_hour"] = 99.9
    bad["shifts"][0]["modules"][0]["sorted_to"] = "rework_tray"   # records disagree with kpis
    bad["shifts"][0]["modules"][0]["judged"] = False
    probs = "\n".join(report.build(write(tmp_path, {"scripted": bad}))["integrity"]["problems"])
    assert "summary says 99.9" in probs
    assert "scripted shift 1001: module records give 29 judged, 1 not tested" in probs


def test_door_forces_slams_and_handovers(tmp_path):
    def doors(scale):
        return [door("lid", "open", 10.0 * scale), door("lid", "open", 30.0 * scale, slams=2),
                door("lid", "close", 5.0 * scale), door("drawer", "open", 7.0 * scale),
                door("drawer", "close", 1.0 * scale, ok=False, inside=False),
                door("pneumatic", "open"), door("pneumatic", "close", ok=False)]
    cells = {"scripted": result("scripted", six(30, 2000.0, doors=doors(1.0))),
             "learned_seed0": result("learned_seed0", six(30, 1800.0, doors=doors(5.0)))}
    r = report.build(write(tmp_path, cells))
    s, learned = r["C3"]["scripted"], r["C3"]["learned_seed0"]
    assert s["door_peak_force"]["lid/open"] == {"n": 12, "median": 20.0, "max": 30.0}
    assert learned["door_peak_force"]["lid/open"] == {"n": 12, "median": 100.0, "max": 150.0}
    assert learned["door_peak_force"]["drawer/close"] == {"n": 6, "median": 5.0, "max": 5.0}
    assert s["door_moves"] == 42 and s["door_moves_failed"] == 12     # pneumatic counted here
    assert s["slams"] == 12 and s["moves_with_slam"] == 6
    assert s["handovers"] == 30 and len(s["handovers_outside"]) == 6
    assert "| lid/open | 20.0 / 30.0 N (n=12) | 100.0 / 150.0 N (n=12) |" in report.markdown(r)


def test_c3_counts(tmp_path):
    sh = six(28, 2000.0, not_tested=1, false_reject=True)
    sh[0]["modules"][1] |= {"good": False, "defect": "bent_pin", "correct": False}  # an escape
    sh[0]["kpis"]["operator_interventions"] = 2
    sh[0]["kpis"]["failures_by_stage"] = {"insert": 2}
    r = report.build(write(tmp_path, {"scripted": result("scripted", sh)}))
    q = r["C3"]["scripted"]
    assert q["escapes"] == 1 and q["escaped"][0]["defects"] == ["bent_pin"]
    assert q["false_rejects"] == 6 and q["false_rejects_by_reason"] == {"vision": 6}
    assert q["judged"] == 168 and q["sort_correct"] == 168 - 6 - 1
    assert q["not_sorted"] == 6 and q["not_tested"] == 6
    assert q["operator_interventions"] == 2 and q["failures_by_stage"] == {"insert": 2}
    assert q["first_try_seated"] == 174 and q["first_tries"] == 180
    assert q["nest_force"] == {"n": 180, "median": 10.0, "max": 10.0}
    assert abs(q["activity_share"]["insert"] - 0.25) < 1e-9
    assert abs(q["utilization_mean"] - 0.2) < 1e-9


def test_main_prints_markdown_and_writes_json(tmp_path, capsys, monkeypatch):
    d = write(tmp_path, {"scripted": result("scripted", six(30, 2000.0))})
    out = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["v41_cell_report.py", str(d), "--json", str(out)])
    report.main()
    assert "# v4.1 Part III" in capsys.readouterr().out
    assert json.loads(out.read_text())["present"] == ["scripted"]


def test_locks_are_the_docs():
    """The policy hashes the report checks are the ones the two locks recorded."""
    doc = (ROOT / "docs/v4_1_targets.md").read_text()
    for slot, heading in (("insertion", "### The insertion lock"),
                          ("door", "### The door lock")):
        section = doc.split(heading)[1].split("\n### ")[0]
        for seed, (model, norm) in report.LOCKS[slot].items():
            assert f"seed {seed} `{model}` / `{norm}`" in section
