"""v4.3 phase 5: the full-process video's pipeline (scripts/render_cell_video.py;
visualization/cell_video.FilmRecorder, visualization/cell_film.py, evaluation/v43_video.py).

- **A filmed shift is the shift, bit for bit:** the v4.2 fair cell's 3-module reference shift
  (tests/data/v43_reference_shifts.json, recorded before v4.3 changed the controller), filmed,
  has the reference's fingerprint; so has the same shift through the policy path (the stand-in
  scheduler), filmed, with its decision log the same as unfilmed; and the script's own check
  (`--verify`: the shift run again unfilmed) passes end to end.
- **The guard:** the inputs come from the lock files and every lock or digest mismatch is
  refused (a binding film needs every guard of the final shifts; a non-binding one names each
  stand-in); only v4.3 development seeds.
- **The film:** captions say learned or scripted (with the lock), the presentation is labelled
  scripted, the scheduler's decisions and the timeline are drawn, NON-BINDING is shown.

No scheduler is trained here: the scheduler lock's checks run on a test's own run directory
(its files are only hashed, never loaded). The physics tests need the project's machine's exact
floating point and EGL (MUJOCO_GL=egl)."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from polypanda.evaluation import test_cell as tc
from polypanda.evaluation import v42_cell as vc
from polypanda.evaluation import v43_video as vv
from polypanda.scheduling.observation import obs_schema
from polypanda.scheduling.v43_eval import DIGESTS, EVAL_CELLS, sha16
from polypanda.visualization import cell_film as cf
from polypanda.visualization.cell_video import FilmRecorder, featured_now, view_of

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "tests/data/v43_reference_shifts.json").read_text())
TIMING = "results/v4/v43_headroom/timing_scripted.json"
PH = "tests/data/placeholder_timing_a.json"
EGL = os.environ.get("MUJOCO_GL") == "egl"
EXACT = pytest.mark.skipif(os.environ.get("CI") == "true" or not EGL,
                           reason="exact floating point of the project's WSL machine, MUJOCO_GL "
                                  "egl (off-screen rendering)")


# --- what the camera shows, and when the featured module is filmed --------------------------------
def test_each_step_has_its_camera():
    assert view_of("fetch", "TA") == "conveyor"
    for w in ("open", "close", "insert", "unload", "wait"):
        assert view_of(w, "TB") == "tester:TB"
    assert view_of("vision", None) == "inspect"
    assert view_of("sort", None) == view_of("rework", None) == "output"
    assert view_of("drive", "TA") == view_of(None, None) == "overview"


def _ctl(taken=0, rec=None, needs=False, part_rec=True):
    rec = rec or SimpleNamespace(t_sorted=None, t_taken=None, t_test_start=None, tester=None)
    part = object()
    m = SimpleNamespace(part=part)
    return SimpleNamespace(records=[rec], taken=taken, cell=SimpleNamespace(machines={"TA": m}),
                           record_of=lambda p: rec if part_rec else None,
                           needs_robot=lambda n: needs)


def test_the_featured_module_is_filmed_while_the_robot_works_on_it():
    assert featured_now(_ctl(0), 0, [])                                 # the shift's first door
    assert not featured_now(_ctl(0), 1, [])                             # (no such module)
    r = SimpleNamespace(t_sorted=None, t_taken=1.0, t_test_start=None, tester="TA")
    assert featured_now(_ctl(1, r), 0, [("insert", "TA", 0)])          # being loaded
    assert not featured_now(_ctl(2, r), 0, [("fetch", "TB", None)])    # lost, moved on
    r = SimpleNamespace(t_sorted=None, t_taken=1.0, t_test_start=5.0, tester="TA")
    assert not featured_now(_ctl(3, r), 0, [("drive", "TB", None)])    # its test runs
    assert not featured_now(_ctl(3, r, needs=False), 0, [("wait", "TA", None)])
    assert featured_now(_ctl(3, r, needs=True), 0, [("open", "TA", None)])   # test done, there
    assert not featured_now(_ctl(3, r, needs=True), 0, [("open", "TB", None)])
    assert featured_now(_ctl(3, r), 0, [("vision", None, 0)])
    r.t_sorted = 90.0
    assert not featured_now(_ctl(3, r), 0, [("sort", None, 0)])


@pytest.mark.skipif(not EGL, reason="EGL")
def test_the_films_renderer_leaves_the_models_settings_as_they_were():
    import mujoco

    from polypanda.visualization.cell_video import renderer
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody>"
                                       "</mujoco>")
    before = (m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.quality.shadowsize)
    r = renderer(m, 2 * before[0], 2 * before[1], shadowsize=256)
    assert (m.vis.global_.offwidth, m.vis.global_.offheight,
            m.vis.quality.shadowsize) == before
    d = mujoco.MjData(m)
    r.update_scene(d)
    assert r.render().shape == (2 * before[1], 2 * before[0], 3)
    r.close()


# --- the guard: inputs from the lock files --------------------------------------------------------
def test_todays_locks_refuse_a_binding_film_and_name_every_stand_in():
    take, bad = vv.plan_take("allrl_seed0", 100, 30)
    assert take is None and any("unload" in b for b in bad)
    take, bad = vv.plan_take("fair", 100, 30)
    text = "\n".join(bad)
    assert "the v4.2 cell lock has none yet" in text and "unload is not locked" in text
    take, bad = vv.plan_take("allrl_seed0", 110, 3, non_binding=True, candidates=True,
                             visit_times=TIMING)
    assert any("no scheduler lock" in b for b in bad)
    take, bad = vv.plan_take("allrl_seed0", 110, 3, non_binding=True, candidates=True,
                             visit_times=TIMING, stand_in="svf")
    assert bad == [] and not take.binding
    nb = "\n".join(take.non_binding)
    assert "unload slot" in nb and "visit times" in nb and "NOT learned" in nb
    assert take.kwargs["scheduler"] == "policy" and take.kwargs["policy"] == "stand-in:svf"
    assert take.scheduler["learned"] is False and "NOT learned" in take.scheduler["label"]
    assert take.skills["pick"]["locked_seed"] == 0 and take.skills["present"] == {
        "actor": "script"}
    # the same stand-ins without --non-binding: refused, each named
    take, bad = vv.plan_take("allrl_seed0", 110, 3, candidates=True, visit_times=TIMING,
                             stand_in="svf")
    assert len([b for b in bad if b.startswith("non-binding:")]) == 3
    # another rule for an svf cell, non-binding only; never a policy for an svf cell
    take, bad = vv.plan_take("fair", 110, 3, non_binding=True, scheduler="lw")
    assert bad == [] and take.kwargs["scheduler"] == "lw" and take.kwargs["visit_times"] is None
    assert vv.plan_take("fair", 110, 3, non_binding=True, visit_times=TIMING,
                        stand_in="svf")[1] == ["fair runs svf: no scheduler policy"]


@pytest.mark.parametrize("seed,msg", [(2001, "never in v4.3"), (3001, "final shift"),
                                      (1003, "1001-1006"), (50, "development 1-99"),
                                      (120, "100-119")])
def test_only_v43_development_seeds_even_non_binding(seed, msg):
    _, bad = vv.plan_take("fair", seed, 3, non_binding=True, visit_times=TIMING)
    assert any(msg in b for b in bad), bad


def _world(tmp_path):
    """A test's own v4.2 cell lock (every evaluation cell's visit times, on a PLACEHOLDER
    fixture's numbers) and lock table (today's locks, and the unload's r2 run as if locked)."""
    defs = copy.deepcopy(vc.DEFINITIONS)
    entries = {}
    for name in EVAL_CELLS:
        d = json.loads((ROOT / PH).read_text())
        d["name"], d["observed"] = f"fit of {name} (test)", {"source": {"cell": name,
                                                                         "binding": True}}
        f = tmp_path / "results" / f"{name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d))
        entries[name] = {"file": f"results/{name}.json", "sha256": sha16(f)}
    defs["cell_lock"] = {"visit_times": entries}
    locks = copy.deepcopy(tc.LOCK_TABLE)
    unload = ROOT / "runs/cell_unload_r2_seed{seed}"
    if not Path(str(unload).format(seed=0), "final_model.zip").exists():
        pytest.skip("the unload's r2 runs are not on this machine")
    locks["unload"] = {"run": "runs/cell_unload_r2_seed{seed}@final", "doc": "test",
                       "seeds": {s: (sha16(Path(str(unload).format(seed=s), "final_model.zip")),
                                     sha16(Path(str(unload).format(seed=s),
                                                "final_vecnormalize.pkl")))
                                 for s in (0, 1, 2)}}
    return defs, locks


def _patch(monkeypatch, locks):
    monkeypatch.setattr(tc, "LOCK_TABLE", locks)
    monkeypatch.setattr(tc, "LOCKED", {k: v["seeds"] for k, v in locks.items()})


def _scheduler(tmp_path, defs) -> tuple[dict, Path]:
    """A test's own scheduler lock and its run directory (files hashed, never loaded)."""
    run = tmp_path / "sched_seed0"
    run.mkdir()
    (run / "final_model.zip").write_bytes(b"model")
    (run / "final_vecnormalize.pkl").write_bytes(b"norm")
    (run / "metadata.yaml").write_text(yaml.safe_dump({
        "skill": "cell_scheduler", "observation_schema": obs_schema(True),
        "checkpoints": {"final": "final_model.zip"},
        "normalization": {"final": "final_vecnormalize.pkl"}}))
    sha = [sha16(run / "final_model.zip"), sha16(run / "final_vecnormalize.pkl")]
    vt = defs["cell_lock"]["visit_times"]
    return {"run": str(tmp_path / "sched_seed{seed}@final"), "doc": "test",
            "task": "cell_scheduler", "observation_schema": obs_schema(True),
            "seeds": {0: sha, 1: sha, 2: sha},
            "timings": {c: vt[c]["sha256"] for c in EVAL_CELLS}, "training_timings": {},
            "baselines": {"file": "x.json", "sha256": "c" * 16},
            "sets": {"final": DIGESTS["final"], "stretch": DIGESTS["stretch"]},
            "judged_unit": "pooled"}, run


def test_a_binding_film_with_every_lock_and_every_mismatch_refused(tmp_path, monkeypatch):
    defs, locks = _world(tmp_path)
    _patch(monkeypatch, locks)
    entry, run = _scheduler(tmp_path, defs)
    kw = {"entry": entry, "defs": defs, "locks": locks, "root": tmp_path}
    take, bad = vv.plan_take("allrl_seed0", 100, 30, **kw)
    assert bad == [], bad
    assert take.binding and take.scheduler["locked"] and take.scheduler["learned"]
    assert take.kwargs["policy"] == f"run:{run}@final"
    assert take.visit_times["locked"] and take.kwargs["visit_times"].endswith("v42_seed0.json")
    assert all(take.skills[s]["locked_seed"] == 0 for s in ("pick", "insertion", "door",
                                                            "unload", "place"))
    take, bad = vv.plan_take("fair", 100, 30, **kw)
    assert bad == [] and take.binding and take.scheduler["label"].startswith("SCRIPTED rule")
    # the visit times' digest changed: refused, binding or not
    f = tmp_path / defs["cell_lock"]["visit_times"]["v42_seed0"]["file"]
    f.write_text(f.read_text() + " ")
    for nb in (False, True):
        _, bad = vv.plan_take("allrl_seed0", 100, 30, non_binding=nb, **kw)
        assert any("is not the cell lock's" in b for b in bad), bad
    # the scheduler's checkpoint changed: refused, binding or not
    defs, locks = _world(tmp_path / "b")
    entry, run = _scheduler(tmp_path / "b", defs)
    kw = {"entry": entry, "defs": defs, "locks": locks, "root": tmp_path / "b"}
    assert vv.plan_take("allrl_seed0", 100, 30, **kw)[1] == []
    (run / "final_model.zip").write_bytes(b"another model")
    for nb in (False, True):
        _, bad = vv.plan_take("allrl_seed0", 100, 30, non_binding=nb, **kw)
        assert any("final checkpoint" in b for b in bad), bad
    # a malformed scheduler lock
    e = dict(entry, judged_unit="best")
    assert any("judged_unit" in b for b in vv.plan_take("allrl_seed0", 100, 30,
                                                        **(kw | {"entry": e}))[1])


def test_a_learned_slot_that_is_not_its_lock_is_refused_even_non_binding(tmp_path, monkeypatch):
    defs, locks = _world(tmp_path)
    locks["pick"] = copy.deepcopy(locks["pick"])
    locks["pick"]["seeds"][0] = ("0" * 16, "1" * 16)          # the lock is another checkpoint
    _patch(monkeypatch, locks)
    for nb in (False, True):
        _, bad = vv.plan_take("v42_seed0", 100, 30, non_binding=nb, defs=defs, locks=locks,
                              root=tmp_path)
        assert any("pick slot's run:runs/cell_pick_r3_seed0@final is not its lock's" in b
                   for b in bad), bad


def _script(*args, env=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/render_cell_video.py", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "MUJOCO_GL": "egl", **(env or {})})


def test_the_script_refuses_today_and_dry_runs_a_development_film():
    out = _script("--dry-run")
    assert out.returncode == 2 and "REFUSED" in out.stderr and "unload" in out.stderr
    args = ("--non-binding", "--candidates", "--visit-times", TIMING, "--stand-in-scheduler",
            "svf", "--seed", "110", "--n", "3", "--dry-run")
    out = _script(*args)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "NON-BINDING film" in out.stdout and "dry run: every check passed" in out.stdout
    assert "(lock of seed 0)" in out.stdout
    out = _script(*args, env={"MUJOCO_GL": "osmesa"})
    assert out.returncode == 2 and "MUJOCO_GL=egl" in out.stderr
    out = _script(*args[:-5], "--seed", "3001", "--dry-run")
    assert out.returncode == 2 and "final shift" in out.stderr


# --- the film's captions and its assembly (synthetic footage, no physics) ------------------------
def _take(name="allrl_seed0", binding=True):
    skills = {"pick": {"actor": "run:runs/cell_pick_r3_seed0@final",
                       "run": "runs/cell_pick_r3_seed0", "locked_seed": 0},
              "insertion": {"actor": "search"}, "door": {"actor": "feel_v2"},
              "unload": {"actor": "compliant"}, "present": {"actor": "script"},
              "place": {"actor": "script"}}
    sched = ({"kind": "policy", "learned": True, "label": "LEARNED (PPO), lock sched_r1_seed0"}
             if name.startswith("allrl") else
             {"kind": "svf", "learned": False, "label": "SCRIPTED rule (svf)"})
    return {"name": name, "seed": 110, "n": 2, "cell": {"policy_seed": 0}, "skills": skills,
            "scheduler": sched, "binding": binding,
            "non_binding": [] if binding else ["the unload slot: stand-in compliant"]}


def _result(decisions=True):
    raw = {"now": 0.5, "testers": {k: {"state": "empty", "opened": False} for k in
                                   ("TA", "TB", "TC")}}
    out = {"t_start": 0.0, "config": {"testers": {"TA": {"kind": "lid"}, "TB": {"kind": "drawer"},
                                                  "TC": {"kind": "pneumatic"}}},
           "kpis": {"shift_s": 4.0, "sorted": 1, "modules": 2, "modules_per_hour": 900.0,
                    "not_tested": 0, "escapes": 0, "false_rejects": 0,
                    "operator_interventions": 0},
           "modules": [{"serial": "M1", "t_sorted": 3.0, "sorted_to": "pass_tray",
                        "t_test_start": 1.5, "tester": "TA"},
                       {"serial": "M2", "t_sorted": None, "sorted_to": None,
                        "t_test_start": None, "tester": None}],
           "events": [{"t": 2.0, "stage": "operator", "why": "tray swap"}],
           "timeline": [[0.0, "TA", "empty", False], [1.5, "TA", "running", False],
                        [2.5, "TA", "done", False]],
           "activities": [{"t0": 0.0, "t1": 0.5, "what": "drive", "tester": "TA", "module": None},
                          {"t0": 0.5, "t1": 1.0, "what": "fetch", "tester": "TA",
                           "module": None},
                          {"t0": 2.0, "t1": 3.0, "what": "sort", "tester": None, "module": 0}]}
    if decisions:
        out["decisions"] = [{"i": 0, "t": 0.0, "tester": "TA", "svf": "TA", "valid": True,
                             "wait": False, "raw": raw},
                            {"i": 1, "t": 2.0, "tester": "TB", "svf": "TC", "valid": True,
                             "wait": False, "raw": raw}]
    return out


def _footage(tmp_path, tag, n_grid, feats=()):
    import imageio.v2 as imageio
    recs = []
    w = imageio.get_writer(str(tmp_path / f"{tag}_ov.mp4"), fps=10, macro_block_size=8)
    for k in range(n_grid):
        w.append_data(np.full((48, 64, 3), 20 * k, np.uint8))
        recs.append({"stream": "overview", "i": k, "k": k, "t": 1.0 * k, "what": "fetch",
                     "tester": "TA", "module": None, "slot": "pick", "learned": True,
                     "caption": "LEARNED (PPO): pick off the conveyor (TA)", "view": "overview"})
    w.close()
    if not feats:
        return recs
    w = imageio.get_writer(str(tmp_path / f"{tag}_fe.mp4"), fps=10, macro_block_size=8)
    for i, t in enumerate(feats):
        w.append_data(np.full((48, 64, 3), 200, np.uint8))
        recs.append({"stream": "featured", "i": i, "k": None, "t": t, "what": "vision",
                     "tester": None, "module": 0, "slot": "present", "learned": False,
                     "caption": "SCRIPTED: presentation to the vision camera (the learned one "
                                "was stopped, v4.2)", "view": "inspect"})
    w.close()
    return sorted(recs, key=lambda r: (r["t"], r["stream"] != "overview"))


def test_captions_say_learned_with_the_lock_or_scripted():
    rec = {"caption": "LEARNED (PPO): pick off the conveyor (TA)", "slot": "pick",
           "learned": True}
    assert cf.tag_of(rec) == ("LEARNED (PPO)", "pick off the conveyor (TA)", cf.LEARNED_C)
    assert cf.lock_of(rec, _take()) == "lock cell_pick_r3, seed 0"
    rec = {"caption": "SCRIPTED: presentation to the vision camera (the learned one was stopped,"
                      " v4.2)", "slot": "present", "learned": False}
    assert cf.tag_of(rec)[0] == "SCRIPTED" and cf.tag_of(rec)[2] == cf.SCRIPTED_C
    assert cf.lock_of(rec, _take()) is None
    assert cf.tag_of({"caption": "SCRIPTED: rail drive to TB", "slot": None})[2] == cf.NEUTRAL_C
    lines = [t for t, _, _ in cf.title_lines([cf.Reel(_take(binding=False), _result(), [],
                                                      Path("x"))], {"seed": 110, "n": 2})]
    text = "\n".join(lines)
    assert "pick: LEARNED (PPO), lock cell_pick_r3, seed 0" in text
    assert "present: SCRIPTED (script): the learned presentation was stopped in v4.2" in text
    assert "NON-BINDING: the unload slot" in text and "LEARNED (PPO), lock sched_r1" in text
    assert vv.lock_label({"actor": "run:runs/x_seed1@final", "run": "runs/x_seed1",
                          "locked_seed": None}) == "x_seed1 (NOT a lock)"


def test_the_decisions_and_the_running_counts():
    r = _result()
    d = cf.decisions_of(r, _take())
    assert [x["tester"] for x in d] == ["TA", "TB"] and d[1]["svf"] == "TC"
    assert "svf would: TC  (differs)" in cf.scheduler_line(_take(), d[1])
    assert cf.last_before(d, 1.9)["i"] == 0 and cf.last_before(d, -1.0) is None
    rule = cf.decisions_of(_result(decisions=False), _take("fair"))
    assert rule == [{"t": 0.0, "tester": "TA", "svf": None, "i": 0}]
    assert cf.scheduler_line(_take("fair"), rule[0]) == "scheduler SCRIPTED rule (svf): serve TA"
    assert cf.counts_at(r, 2.9)["judged"] == 0 and cf.counts_at(r, 3.0)["judged"] == 1


def test_the_film_is_put_together_side_by_side(tmp_path):
    import imageio.v2 as imageio
    main = cf.Reel(_take(binding=False), _result(), _footage(tmp_path, "m", 5, (2.0, 2.05, 2.1)),
                   tmp_path / "m_ov.mp4", tmp_path / "m_fe.mp4",
                   [[0.7, 0.1, 0.1, 0.0, 0.05, 0.05], [0.1, 0.0, 0.8, 0.0, 0.1, 0.0]])
    base = cf.Reel(_take("fair"), _result(decisions=False), _footage(tmp_path, "b", 3),
                   tmp_path / "b_ov.mp4", tmp_path / "b_fe.mp4")
    out = tmp_path / "film.mp4"
    counts = cf.compose(main, base, out, {"seed": 110, "n": 2}, width=320, height=180, fps=10,
                        speed=10.0, title_s=0.5, end_s=0.5)
    # part 1: grid frames 0, 1, then the three real-time frames in [2, 3), then 3 (t_end 3.1)
    assert counts["title"] == 5 and counts["end"] == 5 and counts["module"] == 6
    assert counts["shift"] == 5                       # the longer shift's grid
    r = imageio.get_reader(str(out))
    frames = [np.asarray(f) for f in r]
    r.close()
    assert len(frames) == 21 and frames[0].shape == (180 + cf.band_height(180), 640, 3)
    # (the baseline's view after its shift ended differs from its last live one)
    assert not np.array_equal(frames[-6][:180, 320:], frames[-8][:180, 320:])
    alone = cf.compose(main, None, tmp_path / "alone.mp4", {"seed": 110, "n": 2}, width=320,
                       height=180, fps=10, speed=10.0, title_s=0.1, end_s=0.1, featured=None)
    assert alone["module"] == 0 and alone["shift"] == 5


# --- the bit-for-bit tests (physics) --------------------------------------------------------------
def _reference_kwargs(**extra):
    import importlib.util
    spec = importlib.util.spec_from_file_location("v43_reference_shifts",
                                                  ROOT / "scripts/v43_reference_shifts.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref.build(REFERENCE["shifts"]["fair_svf"]["kwargs"]) | extra


def _filmed(kw):
    from polypanda.evaluation.test_cell import run_shift
    held, streams = {}, {"overview": 0, "featured": 0}

    def sink(stream, frame):
        streams[stream] += 1

    def recorder(ctl):
        held["r"] = FilmRecorder(ctl, width=160, height=90, fps=4, speed=20.0, sink=sink)
        return held["r"].attached()

    out = json.loads(json.dumps(run_shift(**kw, recorder=recorder), default=str))
    return out, held["r"], streams


@EXACT
def test_a_filmed_shift_is_the_reference_shift_bit_for_bit():
    """The fair cell's svf reference shift (3 modules, development seed 4), filmed: the
    fingerprint recorded before v4.3 touched the controller."""
    out, rec, streams = _filmed(_reference_kwargs())
    assert vv.fingerprint(out) == REFERENCE["shifts"]["fair_svf"]["fingerprint"]
    assert streams["overview"] >= out["kpis"]["shift_s"] / 5.0 - 1
    assert streams["featured"] > 20 and len(rec.records) == sum(streams.values())
    views = {r["view"] for r in rec.records if r["stream"] == "featured"}
    assert {"conveyor", "inspect", "output"} <= views and any(v.startswith("tester:")
                                                              for v in views)
    assert any(r["inset"] == "vision" for r in rec.records)
    assert "doing" not in rec.ctl.__dict__ and "_tick" not in rec.ctl.__dict__


@EXACT
def test_a_filmed_policy_shift_is_the_same_as_unfilmed():
    """The same shift through the policy path (the stand-in scheduler), filmed and not: the
    same fingerprint, the decision log included, and svf's shift's."""
    from polypanda.evaluation.test_cell import run_shift
    kw = _reference_kwargs(scheduler="policy", policy=vv.stand_in_svf)
    plain = json.loads(json.dumps(run_shift(**kw), default=str))
    out, _, _ = _filmed(kw)
    assert vv.fingerprint(out) == vv.fingerprint(plain) and out["decisions"] == plain["decisions"]
    del out["decisions"]
    assert vv.fingerprint(out) == REFERENCE["shifts"]["fair_svf"]["fingerprint"]


@EXACT
def test_the_script_films_verifies_and_composes(tmp_path):
    """End to end on a short development shift (1 module, stand-ins): --verify runs it again
    unfilmed and the fingerprints agree; the video and its record are written; --compose-only
    puts it together again."""
    out = tmp_path / "film.mp4"
    res = _script("--non-binding", "--candidates", "--visit-times", TIMING,
                  "--stand-in-scheduler", "svf", "--seed", "119", "--n", "1", "--width", "160",
                  "--height", "90", "--fps", "5", "--max-time", "20", "--verify", "--jobs", "2",
                  "--out", str(out))
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    meta = json.loads(out.with_suffix(".json").read_text())
    assert len(meta["checks"]) == 2 and all(c["same"] for c in meta["checks"])
    assert not meta["binding"] and meta["video"]["bytes"] > 0 and out.exists()
    assert {t["role"] for t in meta["takes"]} == {"main", "baseline"}
    res = _script("--compose-only", str(out.with_suffix(".json")))
    assert res.returncode == 0, res.stderr[-2000:]
