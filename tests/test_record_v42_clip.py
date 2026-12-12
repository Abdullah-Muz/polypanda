"""scripts/record_v42_clip.py's episode rule on the committed development results (fast, nothing
simulated): seed 0 picks the 2026-12-11 clip's episodes, seeds 1 and 2 pick episodes that meet
the rule, held-out sets and --out inside results/ or runs/ are refused. One render check per look
(a frame drawn and composed), skipped without EGL."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "record_v42_clip.py"


@pytest.fixture(scope="module")
def rc():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("record_v42_clip_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # (its dataclass looks itself up there)
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop(spec.name, None)


def rows(rc, skill, seed):
    lp, sp = rc.result_files(skill, seed)
    L, S = (json.loads(p.read_text())["rows"] for p in (lp, sp))
    return L, S


def test_seed0_is_the_clip(rc):
    assert rc.choose("pick", 0, "cell_pick_dev_v1")[0] == 3
    assert rc.choose("place", 0, "place_dev_v1")[0] == 10


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_choice_meets_the_rule(rc, seed, capsys):
    for skill, name in (("pick", "cell_pick_dev_v1"), ("place", "place_dev_v1")):
        index, info = rc.choose(skill, seed, name)
        L, S = rows(rc, skill, seed)
        out = (lambda r: r["actor"]) if skill == "pick" else (lambda r: r)  # noqa: E731
        lo, so = out(L[index]), out(S[index])
        assert lo["success"] and so["success"]
        if skill == "place":
            assert S[index]["where"] != "fail_bin"
        assert info["committed"]["learned"]["time_s"] == lo["time_s"]
        assert info["committed"]["scripted"]["time_s"] == so["time_s"]
        # typical: each time within the middle half of its actor's times on the candidates
        cands = [i for i in range(len(L)) if out(L[i])["success"] and out(S[i])["success"]
                 and (skill == "pick" or S[i]["where"] != "fail_bin")]
        assert info["rule_candidates"] == len(cands)
        for o, rs in ((lo, L), (so, S)):
            ts = [out(rs[i])["time_s"] for i in cands]
            assert np.percentile(ts, 25) <= o["time_s"] <= np.percentile(ts, 75)
        # no candidate scores lower; ties go to the lower index
        assert all(s > info["score"] or (s == info["score"] and i > index)
                   for i, s in info["next"])
    with capsys.disabled():
        print(f"\n{capsys.readouterr().out}", end="")


@pytest.mark.parametrize("name", ["cell_pick_final_v1", "cell_pick_stretch_v1", "place_final_v1",
                                  "place_stretch_v1"])
def test_refuses_held_out_sets(rc, name):
    skill = "pick" if "pick" in name else "place"
    with pytest.raises(ValueError, match="held-out"):
        rc.choose(skill, 0, name)
    with pytest.raises(ValueError, match="held-out"):
        rc.dev_set(skill, name)


def test_refuses_other_sets_and_seeds(rc):
    with pytest.raises(ValueError, match="development set"):
        rc.choose("pick", 0, "place_dev_v1")
    with pytest.raises(ValueError, match="no locked seed"):
        rc.choose("place", 7, "place_dev_v1")


def test_out_not_in_results_or_runs(rc, tmp_path):
    for bad in ("results/v4/clip", "runs/clip", "results", str(rc.ROOT / "runs" / "x" / "clip")):
        with pytest.raises(ValueError, match="inside"):
            rc.check_out(rc.ROOT / bad if not bad.startswith("/") else Path(bad))
    assert rc.check_out(tmp_path / "clip") == tmp_path / "clip"


def egl() -> bool:
    if os.environ.get("MUJOCO_GL") != "egl":
        return False
    try:
        import mujoco
        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not egl(), reason="needs MUJOCO_GL=egl and a working EGL")
@pytest.mark.parametrize("look", ["plain", "electronics"])
def test_render_one_frame(rc, look):
    import mujoco

    from polypanda.environments.cell_pick import CellPickConfig, CellPickEnv
    env = CellPickEnv(CellPickConfig())
    env.reset(seed=0)
    take = rc.Take(env, env.ctl.dt, {})
    s = np.empty(mujoco.mj_stateSize(env.model, rc.SPEC))
    mujoco.mj_getState(env.model, env.data, s, rc.SPEC)
    take.states.append(s)
    at = rc.part_track(take)[0]
    fr, info = rc.frames_of(look, "pick", take, rc.camera(at, *rc.CAMERAS[look]["pick"]))
    assert fr[0].shape == (rc.PH, rc.PW, 3) and fr[0].std() > 1.0
    if look == "electronics":
        assert info["unmapped"] == 0 and info["twin_ngeom"] > info["sim_ngeom"]
    out = {"success": True, "failure": None, "time_s": 0.05}
    canvas = rc.compose("t", "s", (fr, fr), 0, ("a", "b"), (out, out), env.ctl.dt)
    assert canvas.shape == (rc.H, rc.W, 3)
