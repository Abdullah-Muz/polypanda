"""v4.2: the place's and the pick's committed evaluation sets and hand-off pools
(scripts/make_cell_place_sets.py, scripts/make_cell_pick_sets.py,
scripts/make_cell_place_handoffs.py --fast; docs/v4_2_targets.md sections 4.1 and 4.2).

Read only, plus re-drawing the sets (no episode is run: nothing runs on the final or stretch sets
before a lock)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
# (2026-12-11: on the GitHub runner the hand-off and the unload stretch set redraw
# differently in the last digits, digest 453f4d2510a8 against 95834bbdad81: bit for bit
# on this machine only. Evaluation reads the committed set files, never a redraw.)
EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
                           reason="exact floating point of the project's WSL machine")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod             # (its dataclasses look their module up)
    spec.loader.exec_module(mod)
    return mod


PLACE = _script("make_cell_place_sets")
PICK = _script("make_cell_pick_sets")
# docs/v4_2_targets.md: (episodes, seed, hand-offs, their seed, stretch)
PLACE_SETS = {"place_dev_v1": (312, 20261230, 300, 20261221, False),
              "place_final_v1": (624, 20261231, 600, 20261222, False),
              "place_stretch_v1": (312, 20261232, 300, 20261223, True)}
PICK_SETS = {"cell_pick_dev_v1": (200, 20261250, False),
             "cell_pick_final_v1": (300, 20261251, False),
             "cell_pick_stretch_v1": (300, 20261252, True)}
TRAIN_POOL = ROOT / "data" / "handoff" / "cell_place_handoffs_train_v2.json"


def _load(name: str) -> dict:
    return json.loads((ROOT / "eval_sets" / f"{name}.json").read_text())


def test_the_scripts_hold_the_targets_numbers():
    for name, (n, seed, hn, hseed, stretch) in PLACE_SETS.items():
        s = PLACE.SETS[name]
        assert (s.n, s.seed, s.handoff_n, s.handoff_seed, s.stretch) == (n, seed, hn, hseed,
                                                                         stretch)
    assert len(PLACE.TARGETS) == 13 and PLACE.SETS["place_dev_v1"].per == 24
    assert PLACE.SETS["place_final_v1"].per == 48
    for name, (n, seed, stretch) in PICK_SETS.items():
        assert (PICK.SETS[name].n, PICK.SETS[name].seed, PICK.SETS[name].stretch) == (n, seed,
                                                                                     stretch)
    assert PLACE.TRAIN_HANDOFF_SEED == 20261220
    assert PLACE.SET_SPAWN_KEY != PICK.SET_SPAWN_KEY


def _pool(path: Path) -> dict:
    pool = json.loads(path.read_text())
    assert PLACE.digest_of(pool["handoffs"]) == pool["digest"]
    return pool


def test_the_training_pool_is_the_speed_matched_one():
    pool = _pool(TRAIN_POOL)
    assert pool["seed"] == 20261220 and pool["start"] == 0 and pool["n"] == 600
    assert pool["fast"] is True and len(pool["handoffs"]) + len(pool["skipped"]) == 600
    assert all("capture_wait_s" in h for h in pool["handoffs"])
    # (v1, phase 1's unload, stays as it was)
    v1 = _pool(ROOT / "data" / "handoff" / "cell_place_handoffs_train_v1.json")
    assert v1["digest"] == "93ae90e6c886" and "fast" not in v1


@pytest.mark.parametrize("name", sorted(PLACE_SETS))
def test_the_place_sets_are_the_targets_sets(name):
    n, seed, hn, hseed, stretch = PLACE_SETS[name]
    data = _load(name)
    eps = data["episodes"]
    assert data["name"] == name and data["n"] == n == len(eps) and data["seed"] == seed
    assert data["spawn_key"] == PLACE.SET_SPAWN_KEY and data["stretch"] == stretch
    assert PLACE.digest_of(eps) == data["digest"]
    per = n // 13
    for where, pocket in PLACE.TARGETS:
        assert sum(e["target"]["where"] == where and e["target"]["pocket"] == pocket
                   for e in eps) == per
    # every episode its own noise seed
    seeds = [e["noise_seed"] for e in eps]
    assert len(set(seeds)) == n and min(seeds) >= 1_000_000_000
    # its own hand-off pool: the seed, the size, the speed-matched upstream, intact
    pool = _pool(ROOT / data["handoffs"]["file"])
    assert pool["seed"] == hseed == data["handoffs"]["seed"] and pool["n"] == hn
    assert pool["fast"] is True and pool["digest"] == data["handoffs"]["digest"]
    by_i = {h["i"]: h for h in pool["handoffs"]}
    assert all(e["handoff"] == by_i[e["handoff"]["i"]] for e in eps)
    # no evaluation episode starts from a training hand-off
    train = {tuple(h["arm_q"]) for h in _pool(TRAIN_POOL)["handoffs"]}
    assert not train & {tuple(h["arm_q"]) for h in pool["handoffs"]}
    v = data["variation"]
    trays = [e for e in eps if e["target"]["where"] != "fail_bin"]
    if stretch:
        assert (v["camera_xy"], v["camera_xy_clip"], v["camera_yaw"], v["camera_yaw_clip"]) == (
            0.0015, 0.004, 1.0, 3.0)
        assert (v["tray_offset"], v["tray_turn"]) == (0.004, 2.0)
        # every pocket of the target tray but the target filled
        size = {"pass_tray": 8, "rework_tray": 4}
        assert all(len(e["neighbours"]) == size[e["target"]["where"]] - 1 for e in trays)
    else:
        assert (v["camera_xy"], v["tray_offset"], v["tray_turn"]) == (0.0008, 0.002, 1.0)
        assert (v["fill_cell"], v["fill_each"]) == (0.5, 0.5)
    lim = v["tray_offset"]
    assert max(abs(x) for e in trays for x in e["tray"]["offset"]) <= lim
    assert max(abs(np.degrees(e["tray"]["turn"])) for e in trays) <= v["tray_turn"]


@pytest.mark.parametrize("name", sorted(PICK_SETS))
def test_the_pick_sets_are_the_targets_sets(name):
    n, seed, stretch = PICK_SETS[name]
    data = _load(name)
    eps = data["episodes"]
    assert data["name"] == name and data["n"] == n == len(eps) and data["seed"] == seed
    assert data["spawn_key"] == PICK.SET_SPAWN_KEY and data["stretch"] == stretch
    assert PICK.digest_of(eps) == data["digest"]
    seeds = [e["noise_seed"] for e in eps]
    assert len(set(seeds)) == n and min(seeds) >= 1_000_000_000
    cam = max(np.hypot(*e["seen_err"]["xy"]) for e in eps)
    yaw = max(abs(np.degrees(e["seen_err"]["yaw"])) for e in eps)
    lateral = max(abs(e["pick"]["lateral"]) for e in eps)
    belt_yaw = max(abs(np.degrees(e["pick"]["yaw"])) for e in eps)
    if stretch:
        assert cam <= 0.004 + 1e-12 and yaw <= 3.0 + 1e-9
        assert lateral <= 0.005 and belt_yaw <= 10.0 and lateral > 0.003 and belt_yaw > 5.0
        assert {e["rib_turn"] for e in eps} == {0, 1, 2, 3}
        assert 15 <= sum(e["unreadable"] for e in eps) <= 45            # 10 % of 300
        assert data["variation"]["unreadable"] == 0.1
    else:
        assert cam <= 0.003 + 1e-12 and yaw <= 2.0 + 1e-9
        assert lateral <= 0.003 and belt_yaw <= 5.0
        assert all(e["rib_turn"] == 0 and not e["unreadable"] for e in eps)


def _as_written(data: dict) -> dict:
    return json.loads(json.dumps(data, sort_keys=True))


@pytest.mark.parametrize("name", sorted(PLACE_SETS))
def test_a_place_set_redraws_to_its_digest(name):
    again = _as_written(PLACE.make_set(name))
    assert again["digest"] == _load(name)["digest"] and again == _load(name)


@pytest.mark.parametrize("name", sorted(PICK_SETS))
def test_a_pick_set_redraws_to_its_digest(name):
    again = _as_written(PICK.make_set(name))
    assert again["digest"] == _load(name)["digest"] and again == _load(name)


def test_the_streams_are_the_sets_own():
    """Another seed or spawn key draws other episodes (the sets are not training's draws)."""
    a = PICK.make_set("cell_pick_dev_v1")["episodes"][0]
    old = PICK.SETS["cell_pick_dev_v1"]
    try:
        PICK.SETS["cell_pick_dev_v1"] = type(old)(old.seed + 1, old.n)
        b = PICK.make_set("cell_pick_dev_v1")["episodes"][0]
    finally:
        PICK.SETS["cell_pick_dev_v1"] = old
    assert a != b


def test_the_dev_evaluation_refuses_the_one_shot_sets():
    ev = _script("evaluate_v42_dev_scripts")
    for name in ("place_final_v1", "place_stretch_v1", "cell_pick_final_v1",
                 "cell_pick_stretch_v1"):
        with pytest.raises(ValueError):
            ev.load_dev(name)


@EXACT
def test_a_hand_off_is_regenerated_bit_for_bit(tmp_path):
    """The dev pool's first hand-off from its own stream (the speed-matched unload and
    presentation), as committed."""
    out = tmp_path / "h.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_cell_place_handoffs.py"),
                    "--fast", "--seed", "20261221", "--start", "0", "--n", "1",
                    "--out", str(out)], check=True, cwd=ROOT, capture_output=True)
    mine = json.loads(out.read_text())["handoffs"][0]
    pool = _pool(ROOT / "data" / "handoff" / "cell_place_handoffs_dev_v1.json")
    assert mine == pool["handoffs"][0]


# --- the unload's sets (docs/v4_2_targets.md 4.3; drawn 2026-12-01 at 437eed6) -------------------
UNLOAD = _script("make_cell_unload_sets")
# (episodes, seed, digest as committed, stretch)
UNLOAD_SETS = {"unload_dev_v1": (200, 20261260, "6680b25a8ce7", False),
               "unload_final_v1": (300, 20261261, "105d3ec223ab", False),
               "unload_stretch_v1": (300, 20261262, "95834bbdad81", True)}


def _unload_key(ep: dict) -> str:
    """An unload episode without its noise seed (what a training draw would also hold)."""
    return json.dumps({k: v for k, v in ep.items() if k != "noise_seed"}, sort_keys=True)


def test_the_unload_script_holds_the_targets_numbers():
    for name, (n, seed, _, stretch) in UNLOAD_SETS.items():
        s = UNLOAD.SETS[name]
        assert (s.n, s.seed, s.stretch) == (n, seed, stretch)
    assert len({PLACE.SET_SPAWN_KEY, PICK.SET_SPAWN_KEY, UNLOAD.SET_SPAWN_KEY}) == 3


@pytest.mark.parametrize("name", sorted(UNLOAD_SETS))
def test_the_unload_sets_are_the_targets_sets(name):
    n, seed, digest, stretch = UNLOAD_SETS[name]
    data = _load(name)
    eps = data["episodes"]
    assert data["name"] == name and data["n"] == n == len(eps) and data["seed"] == seed
    assert data["spawn_key"] == UNLOAD.SET_SPAWN_KEY and data["stretch"] == stretch
    assert UNLOAD.digest_of(eps) == data["digest"] == digest
    # the testers in turn: a third each (dev 67/67/66)
    assert [e["tester"] for e in eps] == [("TA", "TB", "TC")[k % 3] for k in range(n)]
    seeds = [e["noise_seed"] for e in eps]
    assert len(set(seeds)) == n and min(seeds) >= 1_000_000_000
    v = data["variation"]
    cams = [(c["camera_xy"], c["camera_xy_clip"], c["camera_yaw"], c["camera_yaw_clip"])
            for c in (v, v["insertion"])]
    want = (0.0015, 0.004, 1.0, 3.0) if stretch else (0.0008, 0.003, 0.5, 2.0)
    assert cams == [want, want]
    clip, yaw_clip = want[1], want[3]
    assert max(np.hypot(*e["seen_err"]["xy"]) for e in eps) <= clip + 1e-12
    assert max(abs(np.degrees(e["seen_err"]["yaw"])) for e in eps) <= yaw_clip + 1e-9


@EXACT
@pytest.mark.parametrize("name", sorted(UNLOAD_SETS))
def test_an_unload_set_redraws_to_its_digest(name):
    """make_set in memory (the script refuses to overwrite a set) gives the committed file."""
    again = _as_written(UNLOAD.make_set(name))
    assert again["digest"] == _load(name)["digest"] and again == _load(name)


def test_the_unload_sets_are_not_training_draws():
    """No set episode is one the training env draws: the first episodes of env.reset(seed=s)
    for the training envs' seeds (0-7) and of the validation's fixed stream (eval_seed 100000),
    nor one of another set."""
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    env = CellUnloadEnv(CellUnloadConfig())
    try:
        train = set()
        for s in range(8):
            _, info = env.reset(seed=s)
            train.add(_unload_key(info["episode"]))
        rng = np.random.default_rng(100000)
        train |= {_unload_key(env.draw_episode(rng)) for _ in range(20)}
    finally:
        env.close()
    seen = set()
    for name in UNLOAD_SETS:
        keys = {_unload_key(e) for e in _load(name)["episodes"]}
        assert not keys & train and not keys & seen
        seen |= keys


def test_the_dev_evaluation_refuses_the_unloads_one_shot_sets():
    ev = _script("evaluate_v42_dev_scripts")
    assert ev.DEV["unload"] == "unload_dev_v1"
    assert ev.load_dev("unload_dev_v1")["digest"] == UNLOAD_SETS["unload_dev_v1"][2]
    for name in ("unload_final_v1", "unload_stretch_v1"):
        with pytest.raises(ValueError):
            ev.load_dev(name)
