"""v4.2's cell (docs/v4_2_targets.md section 6; docs/v4_2_cell.md): the named cells and their
conditions, the skills pluggable by their locks, the svf visit times' fit, the final shifts'
guard (never run here: dry runs and a mocked lock table) and the report's verdicts."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import test_cell as tc
from polypanda.evaluation import v42_cell as vc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fit_cell_visit_times as fitter  # noqa: E402
import run_v42_cell as runner  # noqa: E402
import v42_cell_report as report  # noqa: E402

sys.path.pop(0)

FAIR = {"door": "feel_v2", "insertion": "search", "pick": "script", "unload": "compliant",
        "present": "script", "place": "script"}
FAIR_SHIFTS = ROOT / "results/v4/v42_fair_baselines/shifts"


# --- the cells --------------------------------------------------------------------------------
def test_the_cells_are_section_6s():
    assert vc.cell_names() == [
        "fair", *[f"{k}_seed{s}" for k in ("v42", "v41style", "loo_pick", "loo_place")
                  for s in (0, 1, 2)]]
    assert len(vc.cell_names()) == 13
    # (2026-12-09: the presentation stopped, scripted in every cell, never locked; and the
    # unload, its round 3 failed (D6, docs/v4_2_cell.md section 16): no leave-one-out cell of
    # their own, and no lock needed for either)
    assert vc.learned_skills() == ["pick", "insertion", "door", "place"]
    assert vc.loo_skills() == ["pick", "place"]
    assert all(vc.resolve(n).actors["present"] == "script" for n in vc.cell_names())
    assert all(vc.resolve(n).actors["unload"] == "compliant" for n in vc.cell_names())
    assert vc.FINAL_SEEDS == (2001, 2002, 2003, 2004, 2005, 2006) and vc.FINAL_MODULES == 30
    for bad in ("fair_seed0", "v42", "v42_seed3", "nope_seed0"):
        with pytest.raises(ValueError):
            vc.parse_name(bad)


def test_every_cell_runs_every_v42_condition_and_svf():
    for name in vc.cell_names():
        cell = vc.resolve(name, candidates=True)
        kw = vc.run_kwargs(cell, 30, 4, visit_times="t.json")
        assert kw["sensing"] == "realistic" and kw["speed_limit"] == "proposed"
        assert kw["fast_scripts"] is True and kw["grasp_torquescale"] == 5.0
        assert kw["tray_walls"] is True and kw["testers"] == "planned" and kw["cycle_s"] == 45
        assert kw["place"] == {"guarded": True, "retries": 2, "seat_check": "camera"}
        assert kw["scheduler"] == "svf" and kw["visit_times"] == "t.json"
        assert kw["force_watch"] == "2ms"            # (decisions 5 and 6: the cell's 2 ms watches)
        with pytest.raises(ValueError):
            vc.run_kwargs(cell, 30, 4)                     # (svf needs the cell's times)
        lw = vc.run_kwargs(cell, 30, 4, scheduler="lw")
        assert lw["scheduler"] == "lw" and lw["visit_times"] is None
    built = vc.build_kwargs(vc.run_kwargs(vc.resolve("fair"), 30, 4, scheduler="lw"))
    from polypanda.control.tray_place import TrayPlaceConfig
    assert built["place"] == TrayPlaceConfig(guarded=True, retries=2, seat_check="camera")
    assert built["place"].seat_height                        # (the height-aware camera check)
    assert {t.kind for t in built["testers"]} == {"lid", "drawer", "pneumatic"}


def test_the_fair_cell_is_the_svf_checks_fully_fair_scripted_cell():
    """The fair cell is the cell of docs/v4_2_fair_baselines.md section 4 (probes/fs_shift.py),
    whose recorded configs pass the cell's own check, but for the cell's 2 ms force watches
    (decisions 5 and 6, later: they only measure)."""
    fair = vc.resolve("fair")
    assert fair.actors == FAIR and fair.binding and fair.learned == ()
    for f in ("fair_lw_seed2.json", "fair_svf_seed2.json"):
        config = json.loads((FAIR_SHIFTS / f).read_text())["shifts"][0]["config"]
        assert vc.config_problems(config, fair, check_watches=False) == []
        assert vc.config_problems(config, fair) == ["force_watch: 'v4.1', the cell's '2ms'"]
        assert vc.config_problems(config | {"force_watch": "2ms"}, fair) == []
        assert vc.config_problems(config, vc.resolve("v41style_seed0"))   # (another cell)


def _all_locked(seeds=(0, 1, 2)) -> dict:
    return {s: {"run": f"runs/{s}_seed{{seed}}", "doc": None,
                "seeds": {k: (f"m{s}{k}", f"n{s}{k}") for k in seeds}} for s in vc.SKILLS}


def test_the_cells_differ_only_where_section_6_says():
    locks = _all_locked()
    for seed in (0, 1, 2):
        v42 = vc.resolve(f"v42_seed{seed}", locks=locks)
        assert v42.binding
        assert v42.actors == {s: f"run:runs/{s}_seed{seed}@final" for s in vc.SKILLS
                              if s not in ("present", "unload")} | {
            "present": FAIR["present"], "unload": FAIR["unload"]}
        v41 = vc.resolve(f"v41style_seed{seed}", locks=locks)
        assert {s: a for s, a in v41.actors.items() if s in vc.NEW_SKILLS} == {
            s: FAIR[s] for s in vc.NEW_SKILLS}
        assert v41.actors["door"] == v42.actors["door"]
        assert v41.actors["insertion"] == v42.actors["insertion"]
        for skill in vc.loo_skills():
            loo = vc.resolve(f"loo_{skill}_seed{seed}", locks=locks)
            diff = {s for s in vc.SKILLS if loo.actors[s] != v42.actors[s]}
            assert diff == {skill} and loo.actors[skill] == FAIR[skill]


def test_a_skill_not_locked_is_refused_or_stands_in_non_binding():
    # (v42-integration with D6: every skill a cell learns (pick, insertion, door, place) is
    # locked, and the presentation and the unload are scripted in every cell, so the v4.2 cell
    # resolves binding. A table without the pick shows the refusal and the stand-in.)
    cell = vc.resolve("v42_seed0")
    assert cell.binding and cell.non_binding == {}
    assert cell.actors["place"] == "run:runs/cell_place_r2_seed0@final"      # (the place lock)
    assert cell.actors["pick"] == "run:runs/cell_pick_r3_seed0@final"        # (the pick lock)
    assert cell.actors["door"] == "run:runs/door_v3_ppo_r3_seed0@final"
    assert cell.actors["present"] == "script"         # (scripted: not a stand-in, 2026-12-09)
    assert cell.actors["unload"] == "compliant"       # (scripted: not a stand-in, D6)
    locks = {k: v for k, v in tc.LOCK_TABLE.items() if k != "pick"}
    with pytest.raises(ValueError, match=r"seed 0 of pick \("):
        vc.resolve("v42_seed0", locks=locks)
    cell = vc.resolve("v42_seed0", candidates=True, locks=locks)
    assert not cell.binding and cell.non_binding == {"pick": "script"}
    assert vc.resolve("v41style_seed1", locks=locks).binding     # (door and insertion locked)
    with pytest.raises(ValueError):
        vc.resolve("loo_place_seed0", locks=locks)               # (the pick: not locked there)


def test_a_lock_joining_the_table_needs_no_change_and_a_candidate_takes_its_seed(monkeypatch):
    # (v42-integration with D6: every learned skill is locked, so the pick is taken out and
    # joins again; the unload, scripted in every cell, never joins)
    base = {k: v for k, v in tc.LOCK_TABLE.items() if k != "pick"}
    locks = base | {"pick": {"run": "runs/pick_lock_seed{seed}", "doc": None,
                             "seeds": {0: ("a", "b"), 1: ("c", "d"), 2: ("e", "f")}}}
    cell = vc.resolve("v42_seed2", candidates=True, locks=locks)
    assert cell.actors["pick"] == "run:runs/pick_lock_seed2@final"
    assert cell.actors["present"] == "script" and cell.actors["unload"] == "compliant"
    assert cell.binding and cell.non_binding == {}     # (every learned slot locked)
    defs = vc.load_definitions() | {"candidates": {
        "pick": "run:runs/pick_candidate_seed{seed}", "unload": "script", "present": "script"}}
    cell = vc.resolve("v42_seed1", candidates=True, defs=defs, locks=base)
    assert cell.non_binding == {"pick": "run:runs/pick_candidate_seed1@final"}
    assert cell.actors["unload"] == "compliant"        # (scripted: no candidate, D6)


def test_development_seeds_are_4_to_99():
    assert vc.dev_seed_problems([4, 50, 99]) == []
    for s in (1, 2, 3, 0, 100, 1001, 1006, 2001, 2006):
        assert vc.dev_seed_problems([s]), s


# --- the final shifts' guard (dry runs; nothing runs) ------------------------------------------
SEEDS = list(vc.FINAL_SEEDS)


def _fake_run(path: Path, tag: bytes) -> tuple[str, str]:
    path.mkdir(parents=True)
    (path / "final_model.zip").write_bytes(b"model" + tag)
    (path / "final_vecnormalize.pkl").write_bytes(b"norm" + tag)
    return (vc.sha16(path / "final_model.zip"), vc.sha16(path / "final_vecnormalize.pkl"))


@pytest.fixture
def locked_cell(tmp_path, monkeypatch):
    """Every skill a cell learns locked for seeds 0-2 (fake runs; the presentation, scripted in
    every cell, has none), and every cell's visit times in the cell lock (a fake Timing file):
    the state the final shifts need."""
    table = {}
    for skill in vc.learned_skills():
        seeds = {s: _fake_run(tmp_path / f"{skill}_seed{s}", f"{skill}{s}".encode())
                 for s in (0, 1, 2)}
        table[skill] = {"run": str(tmp_path / f"{skill}_seed{{seed}}"), "doc": None,
                        "seeds": seeds}
    monkeypatch.setattr(tc, "LOCK_TABLE", table)
    monkeypatch.setattr(tc, "LOCKED", {k: v["seeds"] for k, v in table.items()})
    lock = {}
    for name in vc.cell_names():
        f = tmp_path / "visit_times" / f"{name}.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"observed": {"source": {"cell": name, "binding": True}}}))
        lock[name] = {"file": str(f), "sha256": vc.sha16(f)}
    defs = vc.load_definitions() | {"cell_lock": {"visit_times": lock}}
    monkeypatch.setattr(vc, "DEFINITIONS", defs)
    return tmp_path


def _skills(cell):
    return {s: tc.skill_record(a, s) for s, a in cell.actors.items()}


def _lock_checkpoints_here() -> bool:
    """Every lock's checkpoints, which the guard hashes (runs/ is in neither git nor CI)."""
    for lock in tc.LOCK_TABLE.values():
        path, _, which = lock["run"].partition("@")
        for seed in lock["seeds"]:
            run = ROOT / path.format(seed=seed)
            names = (f"{which}_model.zip", f"{which}_vecnormalize.pkl")
            if not all((run / n).exists() for n in names):
                return False
    return True


@pytest.mark.skipif(not _lock_checkpoints_here(), reason="the locked runs are not here")
def test_the_final_shifts_are_refused_today(monkeypatch):
    """Until the cell lock, no cell has its visit times in it: every cell's final shifts are
    refused, the fair cell's too. (v42-integration with D6: every skill a cell learns is locked;
    the presentation and the unload, scripted in every cell, need no lock.) From the cell lock
    commit on, its visit times pass, and the state before it is checked with the lock emptied."""
    fair = vc.resolve("fair")
    if vc.visit_times_lock("fair") is not None:          # (the cell lock commit and after)
        assert [p for n in vc.cell_names() for p in vc.visit_times_problems(n)] == []
        assert vc.final_problems(fair, _skills(fair), SEEDS, 30, "svf") == []
    monkeypatch.setattr(vc, "DEFINITIONS", vc.DEFINITIONS | {"cell_lock": {"visit_times": {}}})
    problems = vc.final_problems(fair, _skills(fair), SEEDS, 30, "svf")
    assert vc.missing_locks() == []
    assert not any("not locked" in p for p in problems)
    assert not any("present" in p or "unload" in p for p in problems)
    assert any("no visit times in the cell lock" in p for p in problems)
    with pytest.raises(ValueError):
        vc.parse_name("loo_unload_seed1")                 # (no such cell: D6)
    for name in ("fair", "v42_seed0", "v41style_seed2", "loo_pick_seed1"):
        with pytest.raises(SystemExit):
            runner.main(["--cell", name, "--seeds", *map(str, SEEDS), "--final-shift",
                         "--dry-run", "--out", "/nonexistent/x.json"])


def test_the_final_shifts_pass_with_every_lock_and_refuse_any_gap(locked_cell, monkeypatch):
    v42 = vc.resolve("v42_seed1")
    # (the presentation scripted, with no lock in the table: it passes, 2026-12-09; the
    # unload too, after its round 3 failed, D6)
    assert "present" not in tc.LOCK_TABLE and v42.actors["present"] == "script"
    assert "unload" not in tc.LOCK_TABLE and v42.actors["unload"] == "compliant"
    assert v42.binding and vc.final_problems(v42, _skills(v42), SEEDS, 30, "svf") == []
    for name in vc.cell_names():
        cell = vc.resolve(name)
        assert vc.final_problems(cell, _skills(cell), SEEDS, 30, "svf") == [], name
    fair = vc.resolve("fair")
    assert vc.final_problems(fair, _skills(fair), SEEDS, 30, "svf") == []
    ok = _skills(v42)
    # another seed's lock in this seed's cell
    wrong = dict(ok) | {"place": tc.skill_record(
        "run:" + tc.LOCK_TABLE["place"]["run"].format(seed=0) + "@final", "place")}
    assert any("seed 0's lock" in p for p in vc.final_problems(v42, wrong, SEEDS, 30, "svf"))
    # a checkpoint that is no lock's
    other = locked_cell / "other"
    _fake_run(other, b"x")
    bad = dict(ok) | {"pick": tc.skill_record(f"run:{other}@final", "pick")}
    assert any("not its lock's" in p for p in vc.final_problems(v42, bad, SEEDS, 30, "svf"))
    # a learned slot running a script
    scripted = dict(ok) | {"pick": tc.skill_record("script", "pick")}
    assert any("learned in the cell" in p
               for p in vc.final_problems(v42, scripted, SEEDS, 30, "svf"))
    # the seeds, the size, the scheduler
    assert vc.final_problems(v42, ok, SEEDS[:5], 30, "svf")
    assert vc.final_problems(v42, ok, [*SEEDS[:5], 1001], 30, "svf")
    assert vc.final_problems(v42, ok, SEEDS, 29, "svf")
    assert vc.final_problems(v42, ok, SEEDS, 30, "lw")
    # a non-binding cell
    nb = vc.resolve("v42_seed1", candidates=True)
    nb.non_binding = {"pick": "script"}
    assert any("non-binding" in p for p in vc.final_problems(nb, ok, SEEDS, 30, "svf"))
    # one lock entry missing (one seed of one skill)
    table = {k: dict(v) for k, v in tc.LOCK_TABLE.items()}
    table["pick"]["seeds"] = {0: table["pick"]["seeds"][0]}
    assert any("pick's lock has no training seed [1, 2]" in p
               for p in vc.final_problems(v42, ok, SEEDS, 30, "svf", locks=table))
    # a learned skill with no lock at all (the pick here) is still refused, in every cell, the
    # fair cell's too
    table = {k: v for k, v in tc.LOCK_TABLE.items() if k != "pick"}
    for cell in (v42, fair):
        assert any("the pick is not locked" in p for p in vc.final_problems(
            cell, _skills(cell), SEEDS, 30, "svf", locks=table))
    # the presentation is scripted in the cell: a trained presentation there is refused
    present = dict(ok) | {"present": tc.skill_record(f"run:{other}@final", "present")}
    assert any("the present slot is scripted in the cell" in p
               for p in vc.final_problems(v42, present, SEEDS, 30, "svf"))
    # so is the unload (D6): a trained unload there is refused, in every cell
    for cell in (v42, fair):
        unload = _skills(cell) | {"unload": tc.skill_record(f"run:{other}@final", "unload")}
        assert any("the unload slot is scripted in the cell" in p
                   for p in vc.final_problems(cell, unload, SEEDS, 30, "svf"))
    # visit times changed after the cell lock
    entry = vc.visit_times_lock("v42_seed1")
    Path(entry["file"]).write_text(json.dumps({"observed": {"source": {"cell": "v42_seed1",
                                                                       "binding": True}}}) + " ")
    assert any("not the cell lock's" in p for p in vc.final_problems(v42, ok, SEEDS, 30, "svf"))


def test_the_runner_dry_run_passes_the_guard_and_runs_nothing(locked_cell, monkeypatch, capsys):
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "c", "dirty": False})
    monkeypatch.setattr(runner, "tracked", lambda path: True)
    monkeypatch.setattr(runner, "Pool", lambda *a, **k: pytest.fail("a dry run ran a shift"))
    out = locked_cell / "final" / "v42_seed2.json"
    runner.main(["--cell", "v42_seed2", "--seeds", *map(str, SEEDS), "--final-shift",
                 "--dry-run", "--out", str(out)])
    text = capsys.readouterr().out
    assert "v42_seed2 (BINDING)" in text and "dry run: every check passed" in text
    assert not out.exists()
    for extra in (["--candidates"], ["--force"], ["--visit-times", "x.json"],
                  ["--max-time", "100"]):
        with pytest.raises(SystemExit):
            runner.main(["--cell", "v42_seed2", "--seeds", *map(str, SEEDS), "--final-shift",
                         "--dry-run", "--out", str(out), *extra])
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "c", "dirty": True})
    with pytest.raises(SystemExit):
        runner.main(["--cell", "v42_seed2", "--seeds", *map(str, SEEDS), "--final-shift",
                     "--dry-run", "--out", str(out)])


def test_the_final_shifts_seeds_need_the_v42_runner(tmp_path, monkeypatch):
    import run_test_cell
    monkeypatch.setattr(sys, "argv", ["run_test_cell.py", "--seeds", "2003", "--out",
                                      str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        run_test_cell.main()
    with pytest.raises(SystemExit):
        runner.main(["--cell", "fair", "--seeds", "2001", "--scheduler", "lw", "--dry-run"])
    with pytest.raises(SystemExit):
        runner.main(["--cell", "fair", "--seeds", "3", "--scheduler", "lw", "--dry-run"])


# --- the visit times' fit ------------------------------------------------------------------------
def test_the_fit_is_the_svf_checks_and_refuses_other_cells_and_seeds():
    """From the svf check's three lw shifts of the fair cell (seeds 1-3, allowed here only), the
    fit reproduces the times the svf check used (timing_fair_lw.json); seeds 1-3 are refused
    by default, and another cell's shifts are refused."""
    files = [FAIR_SHIFTS / f"fair_lw_seed{s}.json" for s in (1, 2, 3)]
    tm = fitter.fit_cell(files, "fair", dev_seeds=range(1, 4))
    ref = json.loads((FAIR_SHIFTS / "timing_fair_lw.json").read_text())
    for k in ("open", "close", "load", "unload", "vision", "sort", "fetch", "drive", "p_bad",
              "p_vision_reject"):
        assert getattr(tm, k) == ref[k], k
    src = tm.observed["source"]
    assert src["cell"] == "fair" and src["seeds"] == [1, 2, 3] and src["schedulers"] == ["lw"]
    assert src["binding"] is False                    # (not a run_v42_cell.py result)
    with pytest.raises(ValueError, match="not a development shift"):
        fitter.fit_cell(files, "fair")
    with pytest.raises(ValueError, match="door"):
        fitter.fit_cell(files, "v41style_seed0", dev_seeds=range(1, 4))
    # a fit filled from other shifts is never binding (smoke only)
    filled = fitter.fit_cell(files[:1], "fair", dev_seeds=range(1, 4), fill_from=files[1:])
    assert filled.observed["source"]["binding"] is False
    assert len(filled.observed["source"]["filled_from"]) == 2


def test_the_runner_refuses_svf_without_readable_visit_times(tmp_path):
    with pytest.raises(SystemExit):
        runner.main(["--cell", "fair", "--seeds", "4", "--n", "2", "--dry-run",
                     "--visit-times", str(tmp_path / "missing.json")])


def test_a_fit_with_a_visit_unmeasured_is_refused():
    ref = json.loads((FAIR_SHIFTS / "timing_fair_lw.json").read_text())
    from polypanda.scheduling.timing import Timing
    tm = Timing(**ref)
    assert fitter.gaps(tm) == []
    tm.load["TB"] = []
    tm.vision["TC"] = None
    assert fitter.gaps(tm) == ["TB: no load phase measured", "TC: no trip to the camera measured"]


def test_a_drive_from_the_tray_to_A_never_logged_is_estimated_or_refused():
    """The robot drives from the PASS tray only in the end-of-shift drain (to the testers still
    loaded), so a cell may never drive tray->TA in its fitting shifts (v42_seed0's at e839518:
    KeyError('TA')). Estimated as vision->TB, the converse of _fill's vision->TB estimate; with
    neither logged, a clear ValueError (the fitter's refusal), never a KeyError."""
    from polypanda.scheduling.timing import _fill
    fetch = {"TA": 10.8, "TB": 9.85, "TC": 8.8, "tray": 8.17, "bin": 11.8}
    drive = {"home": {"TA": 4.05}, "tray": {"TB": 7.05, "TC": 7.45}, "vision": {"TB": 5.4}}
    est: list[str] = []
    _fill(drive, dict(fetch), {"pass": 7.6, "fail": 10.9}, est)
    assert drive["tray"]["TA"] == 5.4 and drive["bin"]["TA"] == 5.4
    assert drive["vision"]["TA"] == 5.4 and drive["vision"]["TC"] == 7.45
    assert "drive tray->TA = drive vision->TB" in est
    # a logged tray->TA is kept, and vision->TB still estimated from it (the svf check's fit)
    drive = {"home": {"TA": 4.05}, "tray": {"TA": 5.55, "TB": 6.15, "TC": 7.4}}
    _fill(drive, dict(fetch), {}, est := [])
    assert drive["tray"]["TA"] == 5.55 and drive["vision"]["TB"] == 5.55
    assert not any(e.startswith("drive tray->") for e in est)
    with pytest.raises(ValueError, match="no drive tray->"):
        _fill({"home": {"TA": 4.05}}, dict(fetch), {}, [])
    # tray->TB or tray->TC alone (no infeed drive for the rail time): refused with the reason
    with pytest.raises(ValueError, match="no drive infeed->TB or infeed->TC logged"):
        _fill({"home": {"TA": 4.05}, "tray": {"TB": 7.05, "TC": 7.45}}, dict(fetch), {}, [])


INFEED = {"TA": 6.0, "TB": 5.15, "TC": 4.15}          # rail: 0.45 m 1.0 s, 0.9 m 1.85 s


def test_a_drive_from_the_tray_to_any_tester_never_logged_is_estimated():
    """v42_seed2's dev shifts at e839518 (2026-12-13) never drove tray->TB (each drain began at
    TB, from the tester last loaded; KeyError('TB')). A drive from the tray never logged is the
    logged tray or vision drive over the nearest rail distance (the same 120 deg swing), plus the
    rail time of the difference from the infeed's drives; at the same distance, that drive."""
    from polypanda.scheduling.timing import _fill
    fetch = {"TA": 11.1, "TB": 9.8, "TC": 9.25, "tray": 9.0, "bin": 12.45}
    # v42_seed2's medians: tray->TB as vision->TA and vision->TC (0.45 m each), their mean
    drive = {"home": {"TA": 4.05}, "infeed": dict(INFEED), "tray": {"TA": 5.6, "TC": 7.1},
             "vision": {"TA": 6.65, "TB": 5.55, "TC": 6.35}}
    _fill(drive, dict(fetch), {}, est := [])
    assert drive["tray"] == {"TA": 5.6, "TC": 7.1, "TB": 6.5} and drive["bin"]["TB"] == 6.5
    assert "drive tray->TB = mean of drive vision->TA, drive vision->TC" in est
    # no drive at the same distance: the nearest, the rail time added or taken off
    drive = {"home": {"TA": 4.05}, "infeed": dict(INFEED), "tray": {"TB": 6.75}}
    _fill(drive, dict(fetch), {}, est := [])
    assert drive["tray"] == {"TB": 6.75, "TA": 5.75, "TC": 7.6}
    assert "drive tray->TA = drive tray->TB - 0.45 m of rail" in est
    assert "drive tray->TC = drive tray->TB + 0.45 m of rail" in est
    # logged drives are kept as they are, and nothing from the tray is estimated
    drive = {"home": {"TA": 4.05}, "infeed": dict(INFEED),
             "tray": {"TA": 5.55, "TB": 6.15, "TC": 7.4}, "vision": {"TA": 6.35, "TC": 6.35}}
    _fill(drive, dict(fetch), {}, est := [])
    assert drive["tray"] == {"TA": 5.55, "TB": 6.15, "TC": 7.4}
    assert not any(e.startswith("drive tray->") for e in est)


def test_the_rail_stops_are_the_cells():
    from polypanda.scheduling.timing import STOP
    from polypanda.simulation.test_cell import TestCellConfig
    cfg = TestCellConfig()
    assert {t.name: t.stop for t in cfg.testers} == {k: STOP[k] for k in ("TA", "TB", "TC")}
    assert (cfg.infeed.stop, cfg.vision.stop, cfg.tray.stop) == (
        STOP["infeed"], STOP["vision"], STOP["tray"])
    assert cfg.vision.angle == cfg.tray.angle      # the same swing to every tester


def test_shifts_that_never_drive_from_the_tray_to_A_fit_or_are_refused(monkeypatch):
    """The svf check's lw seed 2 of the fair cell never drove tray->TA (its drain went to TB and
    TC), nor vision->TB: tray->TA is tray->TB less the rail time of 0.45 m (the infeed's drives:
    5.15 - 4.15 s). The same shift with a drive vision->TB logged (added to its samples) takes
    tray->TA from it (the same rail distance: no rail time)."""
    import polypanda.scheduling.timing as timing
    files = [FAIR_SHIFTS / "fair_lw_seed2.json"]
    tm = fitter.fit_cell(files, "fair", dev_seeds=range(1, 4))
    assert tm.drive["tray"]["TA"] == round(tm.drive["tray"]["TB"] - 1.0, 3) == 5.35
    assert "drive tray->TA = drive tray->TB - 0.45 m of rail" in tm.estimated
    collect = timing.collect

    def with_vision_to_B(paths):
        s = collect(paths)
        assert ("tray", "TA") not in s["drive"] and ("vision", "TB") not in s["drive"]
        s["drive"][("vision", "TB")] = [5.3, 5.4, 5.5]
        return s

    monkeypatch.setattr(timing, "collect", with_vision_to_B)
    tm = timing.fit([str(f) for f in files], "fair")
    assert tm.drive["tray"]["TA"] == tm.drive["vision"]["TB"] == 5.4
    assert tm.drive["bin"]["TA"] == 5.4
    assert "drive tray->TA = drive vision->TB" in tm.estimated


V42_SEED0_DEV = ROOT / "results/v4/v42_cell/dev/v42_seed0_lw_n30_seeds4-5-6.json"


@pytest.mark.skipif(not V42_SEED0_DEV.exists(), reason="v42_seed0's development shifts not here")
def test_v42_seed0s_development_shifts_fit():
    """The dev stage at e839518 (2026-12-13): v42_seed0's three lw shifts never drove tray->TA
    and the fit refused them (KeyError('TA')). Now fitted, binding, with tray->TA estimated
    (where its shifts again leave it unlogged)."""
    tm = fitter.fit_cell([V42_SEED0_DEV], "v42_seed0")
    assert fitter.gaps(tm) == []
    assert tm.observed["source"]["binding"] is True
    if "drive tray->TA = drive vision->TB" in tm.estimated:
        assert tm.drive["tray"]["TA"] == tm.drive["vision"]["TB"]


# --- the report ----------------------------------------------------------------------------------
def _result(name: str, rates: dict[int, tuple[int, float, int]]) -> dict:
    """A cell's result with per shift (judged, shift_s, not tested)."""
    return {"cell": {"name": name}, "shifts": [
        {"config": {"seed": s}, "kpis": {"sorted": j, "shift_s": t, "not_tested": n,
                                         "modules_per_hour": round(j / t * 3600, 1)}}
        for s, (j, t, n) in rates.items()]}


def test_the_report_judges_each_seed_against_the_fair_cell(monkeypatch):
    monkeypatch.setattr(report, "quality", lambda res: {})
    monkeypatch.setattr(report, "job_times", lambda res: {s: {"median_s": 1.0}
                                                            for s in report.JOBS})
    monkeypatch.setattr(report, "integrity", lambda *a, **k: {"problems": [], "notes": []})
    fair = _result("fair", {2001: (30, 2000.0, 1), 2002: (30, 2000.0, 0)})
    cells = {"fair": fair,
             "v42_seed0": _result("v42_seed0", {2001: (30, 1800.0, 1), 2002: (30, 2100.0, 0)}),
             "v42_seed1": _result("v42_seed1", {2001: (30, 2000.0, 2), 2002: (30, 2000.0, 0)}),
             "v41style_seed0": _result("v41style_seed0", {2001: (30, 1900.0, 0),
                                                          2002: (30, 2000.0, 0)}),
             "loo_place_seed0": _result("loo_place_seed0", {2001: (30, 1950.0, 0),
                                                            2002: (30, 2000.0, 0)})}
    r = report.report(cells)
    c1 = r["C1"]["seed0"]
    assert c1["met"] and c1["v42"] == round(60 / 3900 * 3600, 2) and c1["shifts_above"] == "1 of 2"
    assert r["C2"]["seed0"] == {"shifts": [2001, 2002], "v42": 1, "fair": 1, "met": True,
                                "beside": {k: {"v42": None, "fair": None}  # (no such kpis)
                                           for k in ("not_tested_verdict", "never_tested")}}
    assert r["C1"]["seed1"]["met"] is False                    # (a tie is missed)
    assert r["C2"]["seed1"]["met"] is False                    # (2 against 1)
    assert r["C1"]["seed2"] == "PENDING" and r["C4"]["seed1"] == "PENDING"
    assert r["C4"]["seed0"]["v42_minus_v41style_per_hour"] == round(
        60 / 3900 * 3600 - 60 / 3900 * 3600, 2)
    assert r["C5"]["seed0"]["place"]["skill_adds_per_hour"] == round(
        60 / 3900 * 3600 - 60 / 3950 * 3600, 2)
    assert r["C5"]["seed0"]["pick"] == "PENDING"
    assert set(r["C5"]["seed0"]) == {"pick", "place"}           # (no unload row: D6)
    assert "loo_pick_seed2" in r["pending"]
    assert not any("unload" in name for name in r["pending"])


def test_the_report_checks_the_same_truths_and_the_final_shifts():
    def shift(seed, good):
        return {"config": {"seed": seed, "n": 30}, "modules": [{"serial": "m", "good": good}],
                "kpis": {"sorted": 1, "shift_s": 100.0}}

    def res(name, shifts):
        return {"git": {"commit": "c", "dirty": False}, "env": {"MUJOCO_GL": "egl"},
                "args": {"final_shift": True}, "binding": True, "skills": {},
                "cell": {"name": name, "conditions": {"a": 1}, "non_binding": {}},
                "visit_times": None, "shifts": shifts}

    cells = {"fair": res("fair", [shift(2001, True)]),
             "v42_seed0": res("v42_seed0", [shift(2001, False)])}
    ig = report.integrity(cells)
    assert any("other hidden truths" in p for p in ig["problems"])
    assert any("not [2001, 2002" in p for p in ig["problems"])
    assert any("visit times" in p for p in ig["problems"])


def test_tray_forces_read_the_cells_one_watch_first():
    """The cell's own watch over the job (`tray_force`, every actor) before either actor's own
    (a shift without it: the scripted place's, a learned place's env's)."""
    res = {"shifts": [{"modules": [{"places": [
        {"where": "pass_tray", "peak_force": 12.0},
        {"where": "rework_tray", "skill": {"peak_force": 31.0}},
        {"where": "pass_tray", "tray_force": 20.0, "skill": {"peak_force": 25.0}},
        {"where": "pass_tray", "tray_force": 13.0, "peak_force": 12.5},
        {"where": "fail_bin", "skill": {"peak_force": 99.0}}]}]}]}
    assert report.tray_forces(res) == [12.0, 31.0, 20.0, 13.0]
    assert report._stats([12.0, 31.0])["over_30n"] == 1
    assert np.isclose(report._stats([1.0, 2.0, 3.0])["median"], 2.0)


def _six(name: str, judged: list[int], nt: int = 0) -> dict:
    """Six shifts 2001-2006 of 1800 s: a shift's rate is 2 x its judged modules per hour."""
    return _result(name, {2001 + i: (j, 1800.0, nt) for i, j in enumerate(judged)})


def _mock_cells(monkeypatch):
    monkeypatch.setattr(report, "quality", lambda res: {})
    monkeypatch.setattr(report, "job_times", lambda res: {
        s: {"median_s": 1.0, "per_judged_s": 5.0} for s in report.JOBS})
    monkeypatch.setattr(report, "integrity", lambda *a, **k: {"problems": [], "notes": []})


def test_c4b_gives_the_paired_per_shift_interval_and_calls_the_noise(monkeypatch):
    """C4 (b), approved 2026-12-12: the paired per-shift differences, their mean and the 95 %
    t-interval (2.571 · sd / √6); "within the shifts' noise" when it contains 0."""
    _mock_cells(monkeypatch)
    cells = {"fair": _six("fair", [28] * 6),
             "v42_seed0": _six("v42_seed0", [30, 31, 29, 30, 32, 30]),
             "v41style_seed0": _six("v41style_seed0", [30] * 6)}
    row = report.report(cells)["C4"]["seed0"]
    p = row["paired_v42_minus_v41style"]
    d = np.array([0, 2, -2, 0, 4, 0], float)
    half = 2.5706 * d.std(ddof=1) / np.sqrt(6)
    assert p["n"] == 6 and np.isclose(p["mean"], round(d.mean(), 2))
    assert np.allclose(p["ci95"], [d.mean() - half, d.mean() + half], atol=0.006)
    assert p["within_noise"] is True and p["excludes_0_above"] is False
    q = row["paired_v41style_minus_fair"]                  # +4 /h on every shift: sd 0
    assert q["ci95"] == [4.0, 4.0] and q["within_noise"] is False and q["excludes_0_above"]
    assert row["robot_time_saved_per_judged_s"] == {"pick": 0.0, "place": 0.0, "total": 0.0}
    one = report.paired(_six("a", [30]), _six("b", [29]), [2001])
    assert one["ci95"] is None and one["within_noise"] is None      # (one shift: no interval)
    nan = report.paired(_six("a", [30] * 6), _six("b", [30] * 6), list(range(2001, 2007)))
    assert nan["within_noise"] is True and nan["ci95"] == [0.0, 0.0]   # (sd 0, mean 0)
    a = _six("a", [30] * 6)
    a["shifts"][2]["kpis"]["modules_per_hour"] = float("nan")
    nan = report.paired(a, _six("b", [30] * 6), list(range(2001, 2007)))
    assert nan["ci95"] is None and nan["within_noise"] is None       # (not "outside the noise")


def test_c5_names_a_skill_only_if_it_adds_on_every_seed_beyond_the_noise(monkeypatch):
    """C5, approved 2026-12-12: positive on all three seeds with each paired interval excluding
    0, else "not shown"; both qualifying, the larger mean named. The verdict sits outside C5,
    whose keys stay each seed's skills (the filler and the figure read them)."""
    _mock_cells(monkeypatch)
    base = [30, 31, 30, 32, 30, 31]

    def cells(pick_loo, place_loo, drop=()):
        c = {"fair": _six("fair", [28] * 6)}
        for s in range(3):
            c[f"v42_seed{s}"] = _six(f"v42_seed{s}", base)
            c[f"loo_pick_seed{s}"] = _six(f"loo_pick_seed{s}", pick_loo[s])
            c[f"loo_place_seed{s}"] = _six(f"loo_place_seed{s}", place_loo[s])
        return {k: v for k, v in c.items() if k not in drop}

    lower = [29, 29, 29, 30, 28, 30]          # v42 2-4 /h above on every shift
    noisy = [31, 30, 30, 31, 31, 30]          # +0.33 /h pooled, the interval contains 0
    much_lower = [27, 27, 27, 28, 26, 28]     # 6-8 /h above on every shift
    r = report.report(cells([lower] * 3, [lower, lower, noisy]))
    v = r["C5_verdict"]
    assert v["skills"]["pick"]["moves_the_cell"] is True
    assert v["skills"]["place"]["adds_per_hour"]["seed2"] > 0
    assert v["skills"]["place"]["moves_the_cell"] is False       # (one seed within the noise)
    assert v["named"] == "pick" and v["wording"] == "the learned pick moves the cell"
    assert set(r["C5"]["seed0"]) == {"pick", "place"}
    assert np.isclose(r["C1"]["seed0"]["v42_exact"], 184 / 10800 * 3600)
    assert report.report(cells([lower] * 3, [much_lower] * 3))["C5_verdict"]["named"] == "place"
    v = report.report(cells([noisy] * 3, [noisy] * 3))["C5_verdict"]
    assert v["named"] is None and v["wording"] == "not shown on 6 shifts"
    v = report.report(cells([lower] * 3, [lower] * 3))["C5_verdict"]   # (equal means: both)
    assert v["named"] == "pick and place"
    assert v["wording"] == "the learned pick and place move the cell"
    v = report.report(cells([lower] * 3, [lower] * 3, drop=("loo_place_seed1",)))["C5_verdict"]
    assert v["named"] == "PENDING" and v["skills"]["place"] == "PENDING"


def test_the_report_checks_every_shift_ended_each_module():
    """The end-of-shift invariant: every module judged, not tested or operator-cleared, and no
    shift timed out; a problem for final shifts, a note under --dev."""
    k = {"modules": 30, "taken": 30, "sorted": 26, "not_tested": 2, "not_sorted": 2,
         "timed_out": False}
    assert report.end_problem(k) is None
    assert "= 28" in report.end_problem(k | {"not_sorted": 0})
    assert "timed out" in report.end_problem(k | {"timed_out": True})
    assert "lack" in report.end_problem({"sorted": 1})
    shift = {"config": {"seed": 2001, "n": 30}, "modules": [],
             "kpis": {"modules": 30, "taken": 30, "sorted": 1, "not_tested": 0,
                      "not_sorted": 0, "shift_s": 100.0}}
    c = {"git": {"commit": "c", "dirty": False}, "env": {"MUJOCO_GL": "egl"},
         "args": {"final_shift": True}, "binding": True, "skills": {},
         "cell": {"name": "fair", "conditions": {}, "non_binding": {}},
         "visit_times": None, "shifts": [shift]}
    assert any("did not end every module" in p for p in report.integrity({"fair": c})["problems"])
    ig = report.integrity({"fair": c}, dev=True)
    assert any("did not end every module" in n for n in ig["notes"])
    assert not any("did not end every module" in p for p in ig["problems"])


def test_the_report_counts_the_place_handoff_errors_and_the_outcome_by_bin():
    """Each place hand-off's in-hand belief error (the user's decision (a) of 2026-12-08):
    distribution, over 3 mm, outcome by bin, every place and the trays alone; a shift without
    the reading counts none."""
    res = {"shifts": [{"modules": [
        {"places": [{"where": "pass_tray", "ok": True, "handoff_error_xy_mm": 0.4}]},
        {"places": [{"where": "pass_tray", "ok": False, "handoff_error_xy_mm": 3.4},
                    {"where": "fail_bin", "ok": True, "handoff_error_xy_mm": 1.5}]},
        {"places": [{"where": "rework_tray", "ok": True, "handoff_error_xy_mm": 2.2},
                    {"where": "pass_tray", "ok": True}]}]}]}
    h = report.handoff_errors(res)
    assert h["n"] == 4 and h["over_3mm"] == 1 and h["max_mm"] == 3.4
    assert np.isclose(h["median_mm"], 1.85)
    assert h["by_bin_all"] == {"0-1 mm": {"places": 1, "ok": 1}, "1-2 mm": {"places": 1, "ok": 1},
                               "2-3 mm": {"places": 1, "ok": 1}, ">3 mm": {"places": 1, "ok": 0}}
    assert h["by_bin_trays"]["1-2 mm"] == {"places": 0, "ok": 0}
    assert report.handoff_errors({"shifts": [{"modules": [{"places": [{"ok": True}]}]}]}) == {
        "n": 0}


def _picked(index: int, tester: str | None, *held: bool) -> dict:
    """A module picked (for `tester`; None: unreadable) with one try per `held`, as
    control/test_cell.fetch records it: the second try is for the first try's tester (the retry
    fix of 2026-12-18; it was None before), and the module's `tester` is set only once a pick
    held."""
    picks = [{"try": k, "for": tester, "held": h} for k, h in enumerate(held)]
    return {"index": index, "scan": {"read": tester is not None},
            "tester": tester if held[-1] and tester else None, "picks": picks}


def _pick_shift(seed: int, modules: list[dict]) -> dict:
    """A shift whose events are those control/test_cell.fetch writes for `modules`: a "pick"
    failure for each first try missed, an operator's "pick failed" for each module lost."""
    events = [{"t": 0.0, "stage": "operator", "why": "tray swap", "module": None}]
    for m in modules:
        if m["picks"] and not m["picks"][0]["held"]:
            events.append({"t": 1.0, "stage": "pick", "module": m["index"]})
            if not m["picks"][-1]["held"]:
                events.append({"t": 2.0, "stage": "operator", "why": "pick failed",
                               "module": m["index"]})
        events.append({"t": 3.0, "stage": "insert", "module": m["index"], "attempt": 0})
    return {"config": {"seed": seed}, "events": events, "modules": modules,
            "kpis": {"utilization": {"TA": 0.5, "TB": 0.5, "TC": 0.5}}}


def test_the_report_gives_the_picks_failures_by_tester_and_the_unreadable_modules_picks():
    """Descriptive (2026-12-18): first tries missed (failures_by_stage.pick), modules lost after
    the second try (operator "pick failed") and recovered, by the tester the module was picked
    for (the first pick's `for`: a lost module has no `tester`), pooled and per shift; and the
    unreadable modules' picks, held or failed. No verdict, nothing else changes."""
    res = {"shifts": [
        _pick_shift(2001, [_picked(0, "TA", True), _picked(1, "TA", False, True),
                           _picked(2, "TB", False, False), _picked(3, None, True),
                           _picked(4, None, False, False), _picked(5, "TC", True),
                           {"index": 6, "scan": None, "tester": None, "picks": []}]),
        _pick_shift(2002, [_picked(0, "TA", False, False), _picked(1, None, False, True),
                           _picked(2, "TC", False, True)])]}
    pf = report.pick_failures(res)
    row = lambda m, lo: {"first_try_missed": m, "lost": lo, "recovered": m - lo}  # noqa: E731
    assert pf["per_shift"][2001] == {"TA": row(1, 0), "TB": row(1, 1), "TC": row(0, 0),
                                     "unreadable": row(1, 1)}
    assert pf["per_shift"][2002] == {"TA": row(1, 1), "TB": row(0, 0), "TC": row(1, 0),
                                     "unreadable": row(1, 0)}
    assert pf["pooled"] == {"TA": row(2, 1), "TB": row(1, 1), "TC": row(1, 0),
                            "unreadable": row(2, 1)}
    assert pf["total"] == row(6, 3) and pf["records_agree"] is True
    # (the totals are the stage's and the operator's counts over the events)
    events = [e for sh in res["shifts"] for e in sh["events"]]
    assert pf["total"]["first_try_missed"] == sum(e["stage"] == "pick" for e in events)
    assert pf["total"]["lost"] == sum(e.get("why") == "pick failed" for e in events)
    u = report.unreadable_picks(res)
    assert u["pooled"] == {"picked": 3, "held": 2, "failed": 1, "first_try_missed": 2}
    assert u["per_shift"][2002] == {"picked": 1, "held": 1, "failed": 0, "first_try_missed": 1}
    # an event the pick records do not bear out is flagged, not hidden
    res["shifts"][1]["events"].append({"t": 9.0, "stage": "pick", "module": 2})
    pf = report.pick_failures(res)
    assert pf["records_agree"] is False and pf["pooled"]["TC"]["first_try_missed"] == 2
    # the text: a row per cell, pooled missed/lost/recovered by tester, then per shift
    text = "\n".join(report.pick_lines({"v42_seed0": {"pick_failures_by_tester": pf,
                                                      "unreadable_picks": u},
                                        "fair": {}}))
    assert "| TA | TB | TC | unreadable | total | per shift |" in text
    assert "| v42_seed0 | 2/1/1 | 1/1/0 | 2/0/2 | 2/1/1 | 7/3/4 |" in text
    assert "(the pick records disagree)" in text
    assert "| v42_seed0 | 3 | 2 | 1 | 2 | 2001: 2/1/1, 2002: 1/1/0 |" in text
    assert "| fair |" not in text


def _bin_place(t: float, ok: bool = True, skill: bool | None = None, s: float = 4.0,
               before: int | None = None) -> dict:
    """A place into the FAIL bin as control/test_cell.place_job records it: a learned place
    (`skill` its own success; a failure is `not_released`, then the slot's set-down), else a
    scripted one; `before`: the controller's `bin_before` (None: not recorded)."""
    p = {"where": "fail_bin", "pocket": None, "t": t, "s": s, "ok": ok}
    if skill is not None:
        p["skill"] = {"success": skill, "failure": None if skill else "not_released"}
        if not skill:
            p |= {"released_by_slot": True, "hand_back": ["set_down", "carry"]}
    if before is not None:
        p["bin_before"] = before
    return p


def _bin_shift(seed: int, places: list[dict], emptied: int | None) -> dict:
    """A shift with one module per place, listed in reverse (the report orders them by time),
    and a PASS-tray place among them."""
    mods = [{"index": i, "places": [p]} for i, p in enumerate(reversed(places))]
    mods.append({"index": len(mods), "places": [{"where": "pass_tray", "t": 35.0, "s": 9.0,
                                                 "ok": True}]})
    kpis = {} if emptied is None else {"bin_emptied": emptied}
    return {"config": {"seed": seed}, "kpis": kpis, "modules": mods}


def test_the_report_gives_the_fail_bin_places_by_the_modules_already_in_it():
    """Descriptive (2026-12-19, the bug hunt's F4): each place into the FAIL bin by the modules
    already in it (0-3, the bin emptied at 4), every cell, learned or scripted place: places,
    successes (the place's own: a learned place set down by the slot is not one), landed, set
    down by the slot, mean time. The controller's `bin_before` where recorded; else replayed
    from the places in time order, checked against kpis.bin_emptied."""
    learned = {"shifts": [
        _bin_shift(2001, [_bin_place(10.0, skill=True), _bin_place(20.0, skill=True),
                          _bin_place(30.0, skill=True),
                          _bin_place(40.0, skill=False, s=21.0),     # (3 in: set down, landed)
                          _bin_place(50.0, ok=False, skill=False),   # (did not land: still 0)
                          _bin_place(60.0, skill=True, s=6.0)], emptied=1),
        _bin_shift(2002, [_bin_place(5.0, skill=True), _bin_place(15.0, skill=True)],
                   emptied=0)]}
    b = report.fail_bin_fill(learned)
    row = lambda n, ok, landed, slot, mean: {  # noqa: E731
        "places": n, "success": ok, "landed": landed, "set_down_by_slot": slot, "mean_s": mean}
    assert b["fill_from"] == "replayed" and b["empties_agree"] is True and b["capacity"] == 4
    assert b["pooled"] == {0: row(4, 3, 3, 1, 4.5), 1: row(2, 2, 2, 0, 4.0),
                           2: row(1, 1, 1, 0, 4.0), 3: row(1, 0, 1, 1, 21.0)}
    assert b["per_shift"][2002] == {0: row(1, 1, 1, 0, 4.0), 1: row(1, 1, 1, 0, 4.0),
                                    2: row(0, 0, 0, 0, None), 3: row(0, 0, 0, 0, None)}
    # (the pooled places are every FAIL-bin place, and the PASS place is not one)
    assert sum(r["places"] for r in b["pooled"].values()) == 8
    # a scripted place: no skill record, a success is a module landed
    scripted = {"shifts": [_bin_shift(2001, [_bin_place(t, ok=t != 20.0) for t in
                                             (10.0, 20.0, 30.0, 40.0, 50.0)], emptied=1)]}
    s = report.fail_bin_fill(scripted)
    assert s["pooled"] == {0: row(1, 1, 1, 0, 4.0), 1: row(2, 1, 1, 0, 4.0),
                           2: row(1, 1, 1, 0, 4.0), 3: row(1, 1, 1, 0, 4.0)}
    # the replay's emptyings checked against the controller's: a miss is flagged, not hidden
    scripted["shifts"][0]["kpis"]["bin_emptied"] = 0
    assert report.fail_bin_fill(scripted)["empties_agree"] is False
    del scripted["shifts"][0]["kpis"]["bin_emptied"]
    assert report.fail_bin_fill(scripted)["empties_agree"] is None
    # the controller's own count, where recorded, is the fill (here a module the replay
    # would count as in the bin had left it: the replay would put the 5th place at 0)
    rec = {"shifts": [_bin_shift(2001, [_bin_place(10.0, before=0), _bin_place(20.0, before=1),
                                        _bin_place(30.0, before=2), _bin_place(40.0, before=2),
                                        _bin_place(50.0, before=3)], emptied=1)]}
    r = report.fail_bin_fill(rec)
    assert r["fill_from"] == "recorded" and r["empties_agree"] is True
    assert [r["pooled"][k]["places"] for k in range(4)] == [1, 1, 2, 1]
    assert [report.fail_bin_fill({"shifts": [_bin_shift(2001, [
        {k: v for k, v in p.items() if k != "bin_before"} for m in rec["shifts"][0]["modules"]
        for p in m["places"] if p["where"] == "fail_bin"], 1)]})["pooled"][k]["places"]
        for k in range(4)] == [2, 1, 1, 1]
    assert report.fail_bin_fill({"shifts": rec["shifts"] + learned["shifts"]})["fill_from"] \
        == "mixed"
    assert report.fail_bin_fill({"shifts": [_bin_shift(2001, [], 0)]})["fill_from"] is None
    # the text: a row per cell, its place learned or scripted, successes/places by fill
    text = "\n".join(report.bin_fill_lines({
        "v42_seed0": {"learned": ["pick", "place"], "fail_bin_by_fill": b},
        "fair": {"learned": [], "fail_bin_by_fill": report.fail_bin_fill(scripted)},
        "loo_place_seed0": {"learned": ["pick"], "fail_bin_by_fill": r}, "other": {}}))
    assert "| cell | place | fill | 0 in the bin | 1 in the bin | 2 in the bin | 3 in the bin |" \
        in text
    assert ("| v42_seed0 | learned | replayed | 3/4, 3 landed, 4.5 s | 2/2, 2 landed, 4.0 s | "
            "1/1, 1 landed, 4.0 s | 0/1, 1 landed, 21.0 s |") in text
    assert "| fair | scripted | replayed | 1/1, 1 landed, 4.0 s | 1/2, 1 landed, 4.0 s |" in text
    assert "| loo_place_seed0 | scripted | recorded | 1/1, 1 landed, 4.0 s |" in text
    assert "| other |" not in text
    scripted["shifts"][0]["kpis"]["bin_emptied"] = 0
    text = "\n".join(report.bin_fill_lines(
        {"fair": {"learned": [], "fail_bin_by_fill": report.fail_bin_fill(scripted)}}))
    assert "| fair | scripted | replayed, its emptyings disagree with kpis.bin_emptied |" in text


def test_the_report_bin_capacity_is_the_controllers():
    """The bin is emptied at 4 in every cell (unchanged, 2026-12-19): the report's replay uses
    the controller's capacity."""
    from polypanda.control.test_cell import TestCellController
    assert report.BIN_CAPACITY == TestCellController.bin_capacity == 4


def _full(name: str, judged: list[int], fail_places: list[list[dict]]) -> dict:
    """A cell's result complete enough for `quality`: shifts 2001- of 1800 s with `judged`
    modules and these FAIL-bin places."""
    shifts = []
    for i, (j, places) in enumerate(zip(judged, fail_places, strict=True)):
        mods = [{"index": k, "scan": {"read": True}, "tester": "TA", "inserts": [
            {"peak_force": 10.0 + k}], "unloads": [{"peak_force": 5.0}],
            "picks": [{"try": 0, "for": "TA", "held": True}], "places": [p]}
            for k, p in enumerate(places)]
        shifts.append({"config": {"seed": 2001 + i}, "events": [], "modules": mods,
                       "kpis": {"sorted": j, "shift_s": 1800.0, "not_tested": 1,
                                "modules_per_hour": 2.0 * j, "utilization": {"TA": 0.5},
                                "lead_time_median_s": 100.0, "bin_emptied": len(places) // 4}})
    skills = {jb: {"n": 30, "median_s": 3.0 + k, "total_s": 100.0 + 7 * k}
              for k, jb in enumerate(report.JOBS)}
    summary = {"sorted": sum(judged), "modules": 30 * len(judged), "escapes": 0,
               "false_rejects": 1, "false_rejects_by_reason": {"vision": 1},
               "sort_correct_rate": 0.99, "not_sorted": 0, "not_tested": len(judged),
               "not_tested_by_reason": {}, "operator_interventions": 0,
               "failures_by_stage": {}, "activity_total_s": {}, "utilization_mean": 0.5,
               "doors": {"moves": 0, "failed": 0, "slams": 0, "by_kind_command": {}},
               "skills": skills, "insertion_first_try_rate": 1.0}
    learned = ["pick", "place"] if name.startswith("v42") else (
        ["pick"] if name.startswith("loo_place") else ["place"] if name.startswith("loo_pick")
        else [])
    return {"cell": {"name": name, "learned": learned}, "summary": summary, "shifts": shifts}


def test_the_bin_fill_breakdown_leaves_c1_to_c5_byte_identical(monkeypatch):
    """The FAIL bin's breakdown (2026-12-19) adds a C3 key and its lines, nothing else: every
    cell's C1, C2, C4, C5 and the C5 verdict, C3's other keys, the JSON and the text are byte
    for byte those of the report without it."""
    monkeypatch.setattr(report, "integrity", lambda *a, **k: {"problems": [], "notes": []})
    bins = [[_bin_place(10.0 * k, skill=k % 3 != 2, s=4.0 + k) for k in range(1, n)]
            for n in (6, 3, 9, 5, 1, 4)]
    cells = {"fair": _full("fair", [28] * 6, bins)}
    for s in range(3):
        cells[f"v42_seed{s}"] = _full(f"v42_seed{s}", [30, 31, 29 + s, 30, 32, 30], bins)
        cells[f"v41style_seed{s}"] = _full(f"v41style_seed{s}", [30] * 6, bins)
        cells[f"loo_pick_seed{s}"] = _full(f"loo_pick_seed{s}", [29, 29, 29, 30, 28, 30], bins)
        cells[f"loo_place_seed{s}"] = _full(f"loo_place_seed{s}", [31, 30, 30, 31, 31, 30],
                                            bins)
    dump = lambda x: json.dumps(x, indent=1, default=str)  # noqa: E731
    rep = report.report(cells)
    text = report.markdown(rep, dev=True)
    assert all("fail_bin_by_fill" in q for q in rep["C3"].values())
    block = "\n".join(report.bin_fill_lines(rep["C3"]))
    assert block.count("| learned |") == 6 and block.count("| scripted |") == 7
    quality = report.quality
    monkeypatch.setattr(report, "quality", lambda res: {
        k: v for k, v in quality(res).items() if k != "fail_bin_by_fill"})
    monkeypatch.setattr(report, "bin_fill_lines", lambda c3: [])
    without = report.report(cells)
    for k in ("integrity", "C1", "C2", "C4", "C5", "C5_verdict", "pending"):
        assert dump(rep[k]) == dump(without[k]), k
    assert dump({n: {k: v for k, v in q.items() if k != "fail_bin_by_fill"}
                 for n, q in rep["C3"].items()}) == dump(without["C3"])
    assert text.replace(block + "\n", "", 1) == report.markdown(without, dev=True)
    assert text != report.markdown(without, dev=True)


def test_a_module_knocked_out_of_the_fail_bin_is_reported_not_judged_its_place_landed():
    """The knocked-out FAIL module (control/test_cell.clear_knocked_out, 63eaaf9, 2026-12-19),
    through the cell's own KPIs (evaluation/test_cell.kpis, run_test_cell.pooled) into the
    report: it is not judged (C1's judged and the end-of-shift invariant count it
    operator-cleared, `not_sorted`), its failure and the operator's visit are C3's, the pick's
    breakdown is untouched, and its place stays in the FAIL bin's breakdown as it was at the
    time: landed, at the bin's fill then; the next place's fill is the controller's count
    without it (a replay, blind to the knock-out, is flagged). Descriptive only: no C1-C5
    rule changes."""
    from types import SimpleNamespace

    from polypanda.control.test_cell import ModuleRecord

    recs = []
    for k in range(6):                     # 0-3 bad (FAIL bin), 4-5 good (PASS tray)
        r = ModuleRecord(k, f"M{k}", k >= 4, k >= 4, None if k >= 4 else "short")
        bad = k < 4
        r.scan, r.tester, r.t_taken = {"read": True, "tries": 1}, "TA", 10.0 * k
        r.picks = [{"try": 0, "for": "TA", "held": True, "t": 10.0 * k, "s": 3.0}]
        r.inserts = [{"attempt": 0, "seated": True, "s": 5.0, "peak_force": 10.0}]
        r.test_result, r.verdict = ("fail", "fail") if bad else ("pass", "pass")
        r.reject_reason = "test_fail" if bad else None
        # the controller's FAIL-bin count at each place: module 0 is knocked out by module 2's
        # drop (after its settle), so module 3 finds 2 in the bin, not 3
        r.places = [{"where": "fail_bin" if bad else "pass_tray", "pocket": None if bad else k,
                     "t": 100.0 * (k + 1), "s": 4.0, "ok": True}
                    | ({"bin_before": (0, 1, 2, 2)[k]} if bad else {})]
        r.sorted_to, r.t_sorted = ("fail_bin" if bad else "pass_tray"), 100.0 * (k + 1) + 4.0
        recs.append(r)
    recs[0].sorted_to = None                 # (clear_knocked_out, after module 2's settle)
    recs[0].failures.append("sort_fail_bin")
    events = [{"t": 304.0, "stage": "sort_fail_bin", "module": 0, "knocked_out": True},
              {"t": 304.0, "stage": "operator", "why": "knocked out of the fail_bin",
               "module": 0}]
    ctl = SimpleNamespace(records=recs, t_start=0.0, t_end=1800.0, timeline=[],
                          cell=SimpleNamespace(machines={"TA": None, "TB": None}),
                          activities=[], events=events, timed_out=False, door_log=[],
                          blocked=set(), tray_swaps=0, bin_emptied=0, rework_collected=0,
                          ik_failures=0)
    k = tc.kpis(ctl)
    shift = {"config": {"seed": 2001}, "kpis": k, "modules": [r.as_dict() for r in recs],
             "events": events, "doors": []}
    res = {"cell": {"name": "fair", "learned": []}, "summary": runner.pooled([shift]),
           "shifts": [shift]}
    # C1/C2 and the end of the shift: not judged, operator-cleared, never "never tested"
    assert (k["sorted"], k["not_sorted"], k["not_tested"]) == (5, 1, 0)
    assert report.end_problem(k) is None
    t = report.throughput(res, [2001])
    assert t["judged"] == 5 and t["not_tested"] == 0
    assert (t["not_tested_verdict"], t["never_tested"]) == (0, 0)
    # C3: not judged, its failure and the operator's visit counted; the pick's breakdown as is
    q = report.quality(res)
    assert (q["judged"], q["not_sorted"], q["escapes"], q["false_rejects"]) == (5, 1, 0, 0)
    assert q["sort_correct_rate"] == 1.0
    assert q["failures_by_stage"] == {"sort_fail_bin": 1}
    assert q["operator_by_reason"] == {"knocked out of the fail_bin": 1}
    assert q["operator_interventions"] == 1
    pf = q["pick_failures_by_tester"]
    assert pf["records_agree"] is True and pf["total"] == {"first_try_missed": 0, "lost": 0,
                                                          "recovered": 0}
    assert q["unreadable_picks"]["pooled"]["picked"] == 0
    # the FAIL bin's breakdown: the controller's fill, the knocked-out module's place landed
    b = q["fail_bin_by_fill"]
    row = lambda n, ok, landed, slot, mean: {  # noqa: E731
        "places": n, "success": ok, "landed": landed, "set_down_by_slot": slot, "mean_s": mean}
    assert b["fill_from"] == "recorded"
    assert b["pooled"] == {0: row(1, 1, 1, 0, 4.0), 1: row(1, 1, 1, 0, 4.0),
                           2: row(2, 2, 2, 0, 4.0), 3: row(0, 0, 0, 0, None)}
    # (`empties_agree` is the replay's own check, as documented: the replay, blind to the
    # knock-out, would empty the bin once, the controller never did; with the fill recorded
    # the text does not flag it)
    assert b["empties_agree"] is False
    text = "\n".join(report.bin_fill_lines({"fair": q}))
    assert ("| fair | scripted | recorded | 1/1, 1 landed, 4.0 s | 1/1, 1 landed, 4.0 s | "
            "2/2, 2 landed, 4.0 s | - |") in text
    # replayed without the controller's count: module 3 at 3, and the disagreement flagged
    for m in shift["modules"]:
        for p in m["places"]:
            p.pop("bin_before", None)
    b = report.fail_bin_fill(res)
    assert b["fill_from"] == "replayed" and b["empties_agree"] is False
    assert [b["pooled"][n]["places"] for n in range(4)] == [1, 1, 1, 1]
    text = "\n".join(report.bin_fill_lines({"fair": {"learned": [], "fail_bin_by_fill": b}}))
    assert "| fair | scripted | replayed, its emptyings disagree with kpis.bin_emptied |" in text


def test_the_report_exits_1_on_an_integrity_problem(tmp_path, monkeypatch, capsys):
    """An integrity problem exits 1 (the report, --json and --md still written, to be read);
    none exits 0, notes included (the release rehearsal of 2026-12-19 on 242ca0d, D2: step 30's
    "an integrity problem means stop" relied on reading the text). The report's sections are
    stubbed: only main's exit code is under test."""
    ig = {"problems": [], "notes": []}
    monkeypatch.setattr(report, "report", lambda cells, dev=False: {
        "integrity": {k: list(v) for k, v in ig.items()}, "cells": sorted(cells)})
    monkeypatch.setattr(report, "markdown", lambda rep, dev: "\n".join(
        [f"- PROBLEM: {p}" for p in rep["integrity"]["problems"]]
        + [f"- note: {n}" for n in rep["integrity"]["notes"]]))
    results = tmp_path / "final"
    results.mkdir()
    for name in ("fair", "v42_seed0"):
        (results / f"{name}.json").write_text(json.dumps(_six(name, [30] * 6)))
    out = [str(results), "--json", str(tmp_path / "r.json"), "--md", str(tmp_path / "r.md")]
    assert report.main(out) == 0
    ig["notes"] = ["a dev note"]
    assert report.main(out) == 0
    capsys.readouterr()
    ig["problems"] = ["v42_seed0: not run from a clean tree"]
    assert report.main(out) == 1
    o = capsys.readouterr()
    assert "- PROBLEM: v42_seed0: not run from a clean tree" in o.out
    assert "1 integrity problem(s)" in o.err
    assert json.loads((tmp_path / "r.json").read_text())["integrity"]["problems"] == [
        "v42_seed0: not run from a clean tree"]
    assert "- PROBLEM: v42_seed0: not run from a clean tree" in (tmp_path / "r.md").read_text()
    # two results of one cell (load_cells' own problem, added by main) exit 1 too
    ig["problems"] = []
    (results / "fair_again.json").write_text(json.dumps(_six("fair", [30] * 6)))
    assert report.main(out) == 1
    assert "two results of fair" in capsys.readouterr().out


def test_the_report_script_exits_1_on_an_integrity_problem(tmp_path):
    """The script itself (not only main): a directory with no cell results is a problem."""
    import subprocess

    (tmp_path / "final").mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/v42_cell_report.py"),
                        str(tmp_path / "final")], capture_output=True, text=True)
    assert r.returncode == 1, r.stderr
    assert "- PROBLEM: no cell results found" in r.stdout and "Traceback" not in r.stderr
