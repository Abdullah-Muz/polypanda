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


# --- the overlays: clock, tally, end card ------------------------------------------------------
M = "\u2212"


def test_clock_freezes_at_the_take_end(rc):
    assert rc.clock_s(0, 93, 0.05) == 0.05
    assert rc.clock_s(92, 93, 0.05) == rc.clock_s(500, 93, 0.05) == 4.65
    outs = ({"success": True, "time_s": 4.85}, {"success": True, "time_s": 6.95})
    assert rc.finish_times((97, 139), outs, 0.05) == (4.85, 6.95)
    assert rc.callout((97, 139), outs, 0.05) == f"learned: 4.85 s  /  script: 6.95 s  /  {M}2.10 s"
    with pytest.raises(ValueError, match="clock ends"):
        rc.finish_times((96, 139), outs, 0.05)
    bad = ({"success": False, "time_s": 4.85}, outs[1])
    line = rc.callout((97, 139), bad, 0.05)
    assert "FAILED" in line and M not in line
    assert rc.signed(-2.125) == f"{M}2.13" and rc.signed(0.0) == "0.00"


@pytest.mark.parametrize("skill", ["pick", "place"])
def test_clock_agrees_with_the_committed_episode(rc, skill):
    """Seed 1's chosen episode: frames x dt (the clock's end) is the committed time, so the
    callout's difference is the committed rows' difference."""
    info = rc.choose(skill, 1, rc.DEV[skill])[1]["committed"]
    outs = (info["learned"], info["scripted"])
    ns = [round(o["time_s"] / 0.05) for o in outs]
    tl, ts = rc.finish_times(ns, outs, 0.05)
    assert (tl, ts) == (outs[0]["time_s"], outs[1]["time_s"])
    assert rc.callout(ns, outs, 0.05).endswith(f"{rc.signed(tl - ts)} s")


def write(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))


def pick_fixture(root: Path, seed: int = 1) -> Path:
    r = root / "results"
    rows_l = [(4.8, True), (4.9, True), (5.0, False)]
    write(r / "v42_pick_r3" / f"dev_seed{seed}.json", {
        "run": f"runs/cell_pick_r3_seed{seed}", "which": "final",
        "summary": {"set": "cell_pick_dev_v1", "set_digest": "fx", "paired_with_script": {
            "K3_time": {"median_policy_minus_script_s": -2.1},
            "K4_force": {"median_policy": 20.0, "median_script": 10.0,
                         "policy_over_script": 2.0}}},
        "rows": [{"i": i, "actor": {"success": ok, "failure": None if ok else "dropped",
                                    "time_s": t}} for i, (t, ok) in enumerate(rows_l)]})
    write(r / "v42_sets" / "pick_dev.json", {
        "summary": {"set": "cell_pick_dev_v1", "set_digest": "fx"},
        "rows": [{"i": i, "actor": {"success": True, "failure": None, "time_s": t}}
                 for i, t in enumerate((6.9, 7.0, 7.1))]})
    return r


def test_tally_from_the_files(rc, tmp_path):
    t = rc.tally("pick", 1, pick_fixture(tmp_path))
    assert t["n"] == 3 and t["ok_l"] == [True, True, False]
    a = rc.tally_at(t, 3)
    assert (a["learned_ok"], a["script_ok"], a["both"], a["faster"]) == (2, 3, 2, 2)
    assert (a["learned_s"], a["script_s"], a["saved_s"]) == (9.7, 13.9, 4.2)
    text = rc.tally_text(t, 3)
    rows = dict(text["rows"])
    assert rows["episodes swept"] == "3 / 3"
    assert rows["successes"] == "learned 2   script 3   (of 3)"
    assert rows["learned faster"] == "on 2 of the 2 both succeed on"
    assert rows["simulated time, summed"] == "learned 9.7 s   script 13.9 s"
    assert rows["time saved"] == "4.2 s  (30 % less)"
    assert f"{M}2.10 s" in text["notes"][0] and "2.00\u00d7 the script's" in text["notes"][1]
    assert "harsher" in text["notes"][1]
    assert "dev_seed1.json" in text["source"] and "pick_dev.json" in text["source"]
    assert "development set" in text["sub"] and "3 episodes, locked seed 1" in text["sub"]
    part = rc.tally_text(t, 1)
    assert dict(part["rows"])["episodes swept"] == "1 / 3" and part["notes"] == []


def test_tally_place_counts_within_the_budget(rc, tmp_path):
    r = tmp_path / "results"
    common = {"set": "place_dev_v1", "set_digest": "fx"}
    write(r / "v42_place_r2" / "seed1_final_place_dev.json", {
        "run": "runs/cell_place_r2_seed1", "which": "final",
        "summary": {**common, "paired_with_script": {
            "P2_time": {"all": {"median_policy_minus_script_s": -1.5}},
            "P3_tray_force_p90": {"policy": 27.0, "script": 15.0, "policy_over_script": 1.8}}},
        "rows": [{"i": i, "where": "pass_tray", "pocket": 0, "success": True, "failure": None,
                  "time_s": t} for i, t in enumerate((4.5, 4.6))]})
    write(r / "v42_sets" / "place_dev.json", {
        "summary": common,
        "rows": [{"i": i, "where": "pass_tray", "pocket": 0, "success": True, "failure": None,
                  "time_s": t} for i, t in enumerate((6.0, 15.8))]})
    t = rc.tally("place", 1, r)
    a = rc.tally_at(t, 2)
    assert (a["script_ok"], a["both"], a["saved_s"]) == (1, 1, 1.5)
    assert t["over_budget"] == [["script", 1, 15.8]]
    assert "script #1 (15.80 s)" in rc.tally_text(t, 2)["notes"][-1]


def test_tally_refuses_a_missing_source(rc, tmp_path):
    with pytest.raises(ValueError, match="source missing"):
        rc.tally("pick", 1, tmp_path)
    r = pick_fixture(tmp_path)
    d = json.loads((r / "v42_pick_r3" / "dev_seed1.json").read_text())
    del d["summary"]["paired_with_script"]["K4_force"]
    write(r / "v42_pick_r3" / "dev_seed1.json", d)
    with pytest.raises(ValueError, match="lacks"):
        rc.tally("pick", 1, r)


@pytest.mark.parametrize("skill", ["pick", "place"])
def test_tally_on_the_committed_files(rc, skill):
    t = rc.tally(skill, 1)
    lp, _ = rc.result_files(skill, 1)
    s = json.loads(lp.read_text())["summary"]
    a = rc.tally_at(t, t["n"])
    ok = (s["policy"]["success"] if skill == "pick" else s["success"]).split(" ")[0]
    assert f"{a['learned_ok']}/{t['n']}" == ok
    both = [i for i in range(t["n"]) if t["ok_l"][i] and t["ok_s"][i]]
    med = float(np.median([t["t_l"][i] - t["t_s"][i] for i in both]))
    assert abs(med - t["median_diff_s"]) <= 0.05 + 1e-9     # the rows agree with the summary
    assert a["saved_s"] > 0 and t["force"]["ratio"] > 1.5


def card_fixture(rc, root: Path) -> tuple[Path, Path]:
    r = root / "results"
    seeds = {}
    for s, (ok, med, ratio, verdict) in enumerate(((620, -1.45, 1.905, "win"),
                                                   (619, -1.5, 1.692, "win"),
                                                   (623, -1.55, 1.848, "win"))):
        seeds[f"seed{s}"] = {"success": f"{ok}/624", "P1": True, "P2": True, "verdict": verdict,
                             "paired_time": {"all": {"median_s": med,
                                                     "ci95_s": [med - 0.05, med]}},
                             "tray_force_p90": {"ratio": ratio}}
    write(r / rc.ONESHOT["place"][0], {"set": "place_final_v1", "bars_apply": True,
                                       "script": {"success": "624/624 = 100.0 %"},
                                       "seeds": seeds})
    seeds = {}
    for s, (ins, k2, med, ratio, verdict) in enumerate(((290, False, -2.35, 1.904, "miss"),
                                                        (298, True, -2.15, 1.938, "win"),
                                                        (297, True, -2.0, 1.928, "win"))):
        _, _, sha = rc.lock_of("pick", s)
        seeds[f"seed{s}"] = {
            "actor": {"locked": True, "model_sha256": sha[0], "vecnormalize_sha256": sha[1]},
            "K1": {"success": "300/300", "script_success": "300/300", "met": True},
            "K2": {"from_policy": f"{ins}/300", "from_script": "298/300", "met": k2},
            "K3": {"median_policy_minus_script_s": med, "ci95_s": [med, med + 0.05]},
            "K4": {"ratio": ratio}, "verdict": verdict}
    write(r / rc.ONESHOT["pick"][0], {"set": "cell_pick_final_v1", "bars_apply": True,
                                      "seeds": seeds})
    doc = root / "targets.md"
    doc.write_text("\n".join(rc.TARGET_HEADINGS))
    return r, doc


def test_end_card_from_the_files(rc, tmp_path):
    r, doc = card_fixture(rc, tmp_path)
    card = rc.end_card(r, doc)
    text = rc.end_card_text(card)
    (_, place), (_, pick) = text["tables"]
    place, pick = dict(place), dict(pick)
    assert place["placed (script 624/624)"] == ["620/624", "619/624", "623/624"]
    assert place["time vs script, median (95 % CI)"][0] == f"{M}1.45 s|({M}1.50, {M}1.45)"
    assert place["p90 tray force vs script"] == ["1.91\u00d7", "1.69\u00d7", "1.85\u00d7"]
    assert pick["then inserted (script 298/300)"] == ["290/300", "298/300", "297/300"]
    assert pick["verdict"] == ["MISS (K2)", "win", "win"]
    assert pick["median peak force vs script"][1] == "1.94\u00d7"
    assert "1.69\u20131.94\u00d7" in text["force"] and "gentler" in text["force"]
    assert text["url"] == "github.com/Abdullah-Muz/polypanda"
    assert all(n["file"] and n["key"] for n in card["numbers"])
    assert {n["text"] for n in card["numbers"]} >= {"620/624", "MISS (K2)", "1.90\u00d7"}


def test_end_card_refuses_a_missing_source(rc, tmp_path):
    r, doc = card_fixture(rc, tmp_path)
    with pytest.raises(ValueError, match="source missing"):
        rc.end_card(r, tmp_path / "nowhere.md")
    doc.write_text(rc.TARGET_HEADINGS[0])
    with pytest.raises(ValueError, match="has no"):
        rc.end_card(r, doc)
    r, doc = card_fixture(rc, tmp_path)
    p = r / rc.ONESHOT["pick"][0]
    d = json.loads(p.read_text())
    del d["seeds"]["seed2"]["K4"]
    write(p, d)
    with pytest.raises(ValueError, match="lacks seeds.seed2.K4"):
        rc.end_card(r, doc)
    p.unlink()
    with pytest.raises(ValueError, match="source missing"):
        rc.end_card(r, doc)


def test_end_card_on_the_committed_files(rc):
    card = rc.end_card()
    c = card["skills"]
    assert c["place"]["cells"]["success"] == ["620/624", "619/624", "623/624"]
    assert c["pick"]["cells"]["verdict"] == ["MISS (K2)", "win", "win"]
    assert c["pick"]["cells"]["time"][1].startswith(f"{M}2.15 s")
    assert card["force_range"] == [1.692, 1.938]


def test_overlay_frames_draw(rc, tmp_path):
    t = rc.tally("pick", 1, pick_fixture(tmp_path))
    a = {**rc.tally_at(t, 2), "script_final": 13.9}
    assert rc.draw_tally(rc.tally_text(t, 2), 2 / 3, a).shape == (rc.H, rc.W, 3)
    r, doc = card_fixture(rc, tmp_path / "c")
    img = rc.draw_end_card(rc.end_card_text(rc.end_card(r, doc)), 1)
    assert img.shape == (rc.H, rc.W, 3) and img.std() > 1.0
