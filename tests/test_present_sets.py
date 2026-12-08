"""v4.2: the presentation's evaluation sets (scripts/make_cell_present_sets.py; proposed in
docs/v4_2_present_env.md section 9, approved by the user on 2026-12-08, docs/v4_2_targets.md
section 4.4). Read only, plus re-drawing in memory and set-like streams (`preview`, small) from
the training pool: no episode of a set is run here."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod             # (its dataclasses look their module up)
    spec.loader.exec_module(mod)
    return mod


PRESENT = _script("make_cell_present_sets")
# docs/v4_2_targets.md 4.4: (episodes, seed, stretch); the pools' seeds as proposed
PRESENT_SETS = {"present_dev_v1": (100, 20261270, False, 20261273),
                "present_final_v1": (300, 20261271, False, 20261274),
                "present_stretch_v1": (300, 20261272, True, 20261275)}


def test_the_script_holds_the_targets_numbers_and_its_own_streams():
    for name, (n, seed, stretch, pool_seed) in PRESENT_SETS.items():
        s = PRESENT.SETS[name]
        assert (s.n, s.seed, s.stretch, s.pool_seed) == (n, seed, stretch, pool_seed)
    keys = {_script(m).SET_SPAWN_KEY for m in ("make_cell_place_sets", "make_cell_pick_sets",
                                               "make_cell_unload_sets")}
    assert PRESENT.SET_SPAWN_KEY == 0x91A3 and PRESENT.SET_SPAWN_KEY not in keys
    # every set its own pool, none the training pool's stream nor the place's pools' (20261221-3)
    pools = [s.pool_seed for s in PRESENT.SETS.values()]
    assert len(set(pools)) == 3 and PRESENT.TRAINING_POOL_SEED not in pools
    assert not set(pools) & {20261220, 20261221, 20261222, 20261223}
    assert len({s.pool for s in PRESENT.SETS.values()}) == 3


def test_a_set_is_drawn_once_and_a_preview_never_takes_a_sets_seed(monkeypatch):
    """Approved by the user on 2026-12-08 (APPROVED set in that commit): a drawn set is never
    overwritten, and a preview refuses every set's and pool's seed."""
    assert PRESENT.APPROVED is True
    if (ROOT / "eval_sets" / "present_dev_v1.json").exists():
        monkeypatch.setattr(sys, "argv", ["make_cell_present_sets.py", "--name",
                                          "present_dev_v1"])
        with pytest.raises(SystemExit, match="drawn once"):
            PRESENT.main()
    for seed in PRESENT.SET_SEEDS:
        with pytest.raises(SystemExit):
            PRESENT.preview(seed, 2, False, PRESENT.DEFAULT_POOL, 0)


def test_a_set_refuses_the_training_pool():
    for pool_seed in (PRESENT.TRAINING_POOL_SEED, 20261273):
        spec = PRESENT.SetSpec(1, 2, PRESENT.DEFAULT_POOL, pool_seed)
        with pytest.raises(SystemExit):
            PRESENT.load_pool(spec)


def test_a_set_like_stream_draws_as_proposed():
    """The k-th episode on the k-th hand-off; its own noise seed; replayable; no widening
    outside the stretch, within 4 mm and 2 deg in it; the same stream redraws the same."""
    a = PRESENT.preview(20261278, 4, False, PRESENT.DEFAULT_POOL, 300)
    b = PRESENT.preview(20261278, 4, False, PRESENT.DEFAULT_POOL, 300)
    assert a["digest"] == b["digest"] and a["episodes"] == b["episodes"]
    pool = json.loads((ROOT / PRESENT.DEFAULT_POOL).read_text())["handoffs"]
    eps = a["episodes"]
    assert [e["handoff"] for e in eps] == pool[300:304]
    assert all(e["shift"] == [0.0, 0.0] and e["tilt"] == 0.0 for e in eps)
    seeds = [e["noise_seed"] for e in eps]
    assert len(set(seeds)) == 4 and min(seeds) >= 1_000_000_000
    s = PRESENT.preview(20261278, 4, True, PRESENT.DEFAULT_POOL, 300)
    assert [e["noise_seed"] for e in s["episodes"]] == seeds     # (the same noise stream)
    assert s["variation"]["hand_shift"] == 0.004 and s["variation"]["hand_tilt"] == 2.0
    assert s["variation"]["belief_follows"] is True
    for e in s["episodes"]:
        assert max(abs(x) for x in e["shift"]) <= 0.004 and abs(e["tilt"]) <= 2.0
        assert any(e["shift"]) and e["tilt"] != 0.0
    # a set's record replays in the env as evaluated
    from polypanda.environments.cell_present import CellPresentEnv
    env = CellPresentEnv(PRESENT.config(True))
    try:
        o1, info = env.reset(seed=eps[0]["noise_seed"], options={"episode": s["episodes"][0]})
        o2, _ = env.reset(seed=eps[0]["noise_seed"], options={"episode": s["episodes"][0]})
        assert np.array_equal(o1, o2) and info["start"] == "explicit"
        assert env.config.judge == "render"
    finally:
        env.line.close()


# --- the sets as drawn (2026-12-08, at 961460c) -------------------------------------------------
# docs/v4_2_targets.md 4.4: the set's digest, its pool's digest
PRESENT_DIGESTS = {"present_dev_v1": ("4924207ba0f9", "93e58e938e13"),
                   "present_final_v1": ("f9726923d297", "40e19ccfbf70"),
                   "present_stretch_v1": ("b8eb3d7cce67", "4f5bfcf507b3")}


def _load(name: str) -> dict:
    return json.loads((ROOT / "eval_sets" / f"{name}.json").read_text())


def _as_written(obj: dict) -> dict:
    return json.loads(json.dumps(obj, sort_keys=True))


@pytest.mark.parametrize("name", sorted(PRESENT_SETS))
def test_the_present_sets_are_the_targets_sets(name):
    n, seed, stretch, pool_seed = PRESENT_SETS[name]
    digest, pool_digest = PRESENT_DIGESTS[name]
    data = _load(name)
    eps = data["episodes"]
    assert data["name"] == name and data["n"] == n == len(eps) and data["seed"] == seed
    assert data["spawn_key"] == PRESENT.SET_SPAWN_KEY and data["stretch"] == stretch
    assert PRESENT.digest_of(eps) == data["digest"] == digest
    pool = PRESENT.load_pool(PRESENT.SETS[name])
    assert data["pool"] == {"path": PRESENT.SETS[name].pool, "seed": pool_seed,
                            "digest": pool_digest, "used": n}
    assert PRESENT.digest_of(pool) == pool_digest
    # the k-th episode on the k-th hand-off; each its own noise seed
    assert [e["handoff"] for e in eps] == pool[:n]
    seeds = [e["noise_seed"] for e in eps]
    assert len(set(seeds)) == n and min(seeds) >= 1_000_000_000
    v = data["variation"]
    if stretch:
        assert (v["hand_shift"], v["hand_tilt"], v["belief_follows"]) == (0.004, 2.0, True)
        assert max(max(abs(x) for x in e["shift"]) for e in eps) <= 0.004
        assert max(abs(e["tilt"]) for e in eps) <= 2.0
    else:
        assert (v["hand_shift"], v["hand_tilt"]) == (0.0, 0.0)
        assert all(e["shift"] == [0.0, 0.0] and e["tilt"] == 0.0 for e in eps)


@pytest.mark.parametrize("name", sorted(PRESENT_SETS))
def test_a_present_set_redraws_to_its_digest(name):
    """make_set in memory (the script refuses to overwrite a set) gives the committed file."""
    again = _as_written(PRESENT.make_set(name))
    assert again["digest"] == _load(name)["digest"] and again == _load(name)


def test_no_two_present_sets_share_a_hand_off():
    key = lambda h: json.dumps(h, sort_keys=True)  # noqa: E731
    seen: set = set()
    for name in PRESENT_SETS:
        keys = {key(e["handoff"]) for e in _load(name)["episodes"]}
        assert len(keys) == PRESENT_SETS[name][0] and not keys & seen
        seen |= keys


def test_the_dev_evaluation_refuses_the_presentations_one_shot_sets():
    ev = _script("evaluate_v42_dev_scripts")
    assert ev.DEV["present"] == "present_dev_v1"
    assert ev.load_dev("present_dev_v1")["digest"] == PRESENT_DIGESTS["present_dev_v1"][0]
    for name in ("present_final_v1", "present_stretch_v1"):
        with pytest.raises(ValueError):
            ev.load_dev(name)


@pytest.mark.parametrize("name", sorted(PRESENT_SETS))
def test_a_sets_pool_once_made_shares_no_hand_off_with_training(name):
    spec = PRESENT.SETS[name]
    path = ROOT / spec.pool
    if not path.exists():
        pytest.skip("the set's hand-off pool is made only after the user's approval")
    pool = PRESENT.load_pool(spec)
    train = json.loads((ROOT / PRESENT.DEFAULT_POOL).read_text())["handoffs"]
    key = lambda h: json.dumps({k: v for k, v in h.items() if k != "i"}, sort_keys=True)  # noqa: E731
    assert len(pool) >= spec.n and not {key(h) for h in pool} & {key(h) for h in train}
