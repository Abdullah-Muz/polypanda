"""The next version's seeds, set definitions and set drawer (nv_seeds, nv_sets,
scripts/draw_nv_sets.py). Only small sets on throwaway seeds are drawn; no real one is."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from polypanda.evaluation import nv_seeds, nv_sets, v44_seeds, v44_sets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import draw_nv_sets as dn  # noqa: E402

# section 8's table and the approved form (docs/nv_preregistration.md does not exist yet)
TEXT = """Approved by the user on 2027-01-02

# Pre-registration: a learned unload and a learned place

| Set | Episodes | Copies | Set seeds |
|---|---|---|---|
| Unload gate | 565 | 2, one per round | 20261300-301 |
| Place, normal | 565 | 2, one per round | 20261303-304 |
| Place, corners and bin | 435 | 2, one per round | 20261306-307 |
| Chain | 600 | 1 | 20261308 |
"""


# --- seeds -------------------------------------------------------------------------------------
def blocks():
    own = [*nv_seeds.CONTINUE.values(), *nv_seeds.STEP5.values(), nv_seeds.PLACE_POOL,
           nv_seeds.REHEARSAL]
    return own + [tuple(nv_seeds.present_seed(x) for x in b) for b in own]


def test_the_blocks_are_the_texts_and_none_overlap():
    c = nv_seeds.CONTINUE
    assert [c[k] for k in (("unload", 1), ("unload", 2), ("place", 1), ("place", 2))] == [
        (812000, 812199), (812200, 812399), (812400, 812599), (812600, 812799)]
    assert nv_seeds.STEP5 == {0: (813000, 813299), 1: (813300, 813599), 2: (813600, 813899)}
    used = [(810000, 811323), (815000, 816899)]                    # week 1's
    old = [(lo, hi) for lo, hi, _ in v44_seeds.RESERVED]
    every = sorted([*blocks(), *used])
    assert all(a[1] < b[0] for a, b in zip(every, every[1:], strict=False))
    assert not [(b, o) for b in blocks() for o in old if b[0] <= o[1] and o[0] <= b[1]]
    parts = [*nv_seeds.POOL_ROLLOUTS.values(), (nv_seeds.POOL_SCRIPTED,) * 2]
    assert all(nv_seeds.PLACE_POOL[0] <= lo <= hi <= nv_seeds.PLACE_POOL[1] for lo, hi in parts)
    assert all(a[1] < b[0] for a, b in zip(parts, parts[1:], strict=False))


def test_check_refuses_seeds_outside_its_own_and_v44s():
    own = nv_seeds.CONTINUE["unload", 1]
    nv_seeds.check(range(own[0], own[1] + 1), own=own)
    for bad in (own[0] - 1, own[1] + 1):
        with pytest.raises(ValueError, match="outside"):
            nv_seeds.check([own[0], bad], own=own)
    with pytest.raises(ValueError, match="reserved"):
        nv_seeds.check([780600], own=(780000, 790000))


def test_no_two_sets_share_a_seed_nor_do_they_with_v44s(monkeypatch):
    seeds = list(nv_seeds.SET_SEEDS.values())
    assert sorted(seeds) == list(range(20261300, 20261309))
    # (v4.2's place did not stand: its two seeds stay reserved, and no set is drawn with them)
    assert {nv_sets.set_seed(*a) for a in nv_sets.all_sets()} == set(seeds) - {20261302, 20261305}
    for kind in ("place_normal", "place_corners"):
        with pytest.raises(ValueError, match="no set"):
            nv_sets.set_seed(kind, "v42")
    assert not set(seeds) & {s.seed for s in v44_sets.SETS.values()}
    assert nv_sets.collisions() == []
    monkeypatch.setitem(nv_seeds.SET_SEEDS, ("unload", 2), 20261300)   # (one seed twice: the
    monkeypatch.setattr(nv_sets, "set_name", lambda k, c: "same")      # names keep them apart)
    assert nv_sets.collisions()


# --- a set -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def handoffs():
    """Real hand-offs standing in for a set's own: v4.2's training ones, some half-turned."""
    from polypanda.environments.cell_place import load_handoffs
    return load_handoffs(ROOT / nv_sets.ERRORS_POOL)


def small(kind, copy, handoffs, seed=990001, n=16):
    eps = nv_sets.draw_episodes(kind, copy, seed, n, handoffs)
    return nv_sets.make_set(kind, copy, eps, seed, True, "0" * 40, "0" * 64)


@pytest.mark.parametrize("kind,copy", [("unload", "r1"), ("place_normal", "r1"),
                                       ("place_corners", "r2"), ("chain", "r1")])
def test_a_draw_repeats_exactly_and_loads_only_as_what_it_is(kind, copy, handoffs, tmp_path):
    a, b = small(kind, copy, handoffs), small(kind, copy, handoffs)
    assert v44_sets.digest_of(a["episodes"]) == v44_sets.digest_of(b["episodes"])
    assert a == b != small(kind, copy, handoffs, seed=990002)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(a))
    assert nv_sets.load_set(p, kind, copy, rehearsal=True) == a
    with pytest.raises(ValueError, match="rehearsal"):
        nv_sets.load_set(p, kind, copy)
    other = "unload" if kind != "unload" else "chain"
    with pytest.raises(ValueError):
        nv_sets.load_set(p, other, "r1", rehearsal=True)
    noise = [x for e in a["episodes"] for _, x in v44_sets._walk_noise(e)]
    assert len(set(noise)) == len(noise) == 16 * len(nv_sets.NOISE[kind])
    # out of order, one missing, one changed key, another seed
    for k, bad in enumerate((
            a | {"episodes": a["episodes"][::-1]}, a | {"episodes": a["episodes"][:-1]},
            a | {"episodes": [{**e, "x": 1} for e in a["episodes"]]}, a | {"set_seed": 812000},
            {k: v for k, v in a.items() if k != "git"})):
        q = tmp_path / f"bad{k}.json"
        q.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            nv_sets.load_set(q, kind, copy, rehearsal=True)


def test_a_real_set_needs_its_size_seed_and_copy():
    kind, copy, n = "chain", "r1", 600
    eps = [{"i": i, "unload": {}, "present_seed": i, "place": {}} for i in range(n)]
    good = {"name": "nv_chain_r1", "kind": kind, "copy": copy, "set_seed": 20261308, "n": n,
            "rehearsal": False, "git": "0", "script_sha256": "0", "episodes": eps}
    assert nv_sets.set_problems(good, kind, copy) == []
    assert nv_sets.set_problems(good, kind, copy, rehearsal=True)      # (never in a rehearsal)
    for bad in (good | {"set_seed": 20261300}, good | {"rehearsal": True},
                good | {"n": 599, "episodes": eps[:-1]}, good | {"name": "nv_chain_r2"}):
        assert nv_sets.set_problems(bad, kind, copy)
    with pytest.raises(ValueError):
        nv_sets.set_name("chain", "r2")


def test_the_corner_sets_design():
    n = nv_sets.SIZES["place_corners"]
    groups = [nv_sets.group_of("place_corners", i, n) for i in range(n)]
    assert groups == ["corner"] * 411 + ["flipped_bin"] * 24
    assert set(nv_sets.CORNERS_MM) == {(x, z) for x in (-1.0, 1.0) for z in (-2.2, 0.0)}


def test_corner_episodes_are_told_their_corner_and_held_off_it_by_the_cameras_error(handoffs):
    from polypanda.control.sensing import in_hand_truth
    from polypanda.environments.cell_place import CellPlaceEnv, flipped_handoff
    data = small("place_corners", "r1", handoffs, n=30)
    eps, errors = data["episodes"], nv_sets.camera_errors_mm()
    assert len(errors) == 600
    assert [e["group"] for e in eps] == ["corner"] * 28 + ["flipped_bin"] * 2
    assert [tuple(e["told_mm"]) for e in eps[:28]] == [*nv_sets.CORNERS_MM] * 7
    assert [e["place"]["target"]["where"] for e in eps[28:]] == ["fail_bin"] * 2
    assert all(flipped_handoff(e["place"]["handoff"]) for e in eps[28:])
    assert all(e["error_mm"] in errors for e in eps)
    env = CellPlaceEnv(v44_sets.place_config(False))
    try:
        for e in (eps[0], eps[3], eps[29]):
            told, h = np.asarray(e["told_mm"]), e["place"]["handoff"]
            assert 1000 * np.asarray(h["belief_offset"]) == pytest.approx([told[0], 0, told[1]])
            env.reset(seed=e["place"]["noise_seed"], options={"episode": e["place"]})
            true = 1000 * in_hand_truth(env.ctl, env.part).offset[[0, 2]]
            # (v4.4's bias check's tolerance for one hand-off)
            assert np.abs(true - told - e["error_mm"]).max() < 0.75
    finally:
        env.close()


def test_the_unload_and_chain_episodes_are_the_cells(handoffs):
    u, c = small("unload", "r2", None)["episodes"], small("chain", "r1", None)["episodes"]
    for eps in (u, c):
        assert [e["unload"]["tester"] for e in eps[:4]] == ["TA", "TB", "TC", "TA"]
        assert u[0].keys() <= eps[0].keys() and "noise_seed" in eps[0]["unload"]
    targets = [(e["place"]["target"]["where"], e["place"]["target"]["pocket"]) for e in c]
    assert targets == [*v44_sets.PLACE_TARGETS, *v44_sets.PLACE_TARGETS][:16]
    assert all("handoff" not in e["place"] for e in c)


def test_too_few_handoffs_are_refused(handoffs):
    assert not nv_sets.enough_handoffs("place_normal", 16, handoffs[:15])
    with pytest.raises(ValueError, match="too few"):
        nv_sets.draw_episodes("place_normal", "r1", 990001, 16, handoffs[:15])
    from polypanda.environments.cell_place import flipped_handoff
    straight = [h for h in handoffs if not flipped_handoff(h)]
    assert not nv_sets.enough_handoffs("place_corners", 16, straight)


# --- the drawer --------------------------------------------------------------------------------
def test_only_the_approved_text_with_the_same_table_passes():
    assert nv_sets.text_problems(TEXT) == []
    draft = "# DRAFT v2 pre-registration\n\n**This is a draft, not a rule set.**\n"
    for bad in (TEXT.replace("Approved by", "To be approved by"),
                TEXT.replace("# Pre-reg", "# DRAFT v2 pre-reg"),
                TEXT + "\nThis is a draft, not a rule set.\n", draft + TEXT,
                TEXT.replace("| Chain | 600", "| Chain | 1,200"),
                TEXT.replace("20261303-304", "20261302-304"),
                "\n".join(x for x in TEXT.splitlines() if "Unload gate" not in x), ""):
        assert nv_sets.text_problems(bad), bad


def repo_with(tmp_path, text: str | None) -> Path:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)

    def g(*c):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *c],
                       check=True, capture_output=True)
    g("init", "-q")
    (root / "a").write_text("a")
    if text is not None:
        (root / nv_sets.PREREG).write_text(text)
    g("add", "-A")
    g("commit", "-qm", "c")
    return root


def test_a_real_draw_is_refused_unless_all_is_in_order(tmp_path):
    clean, root = {"commit": "0" * 40, "changed_code": []}, repo_with(tmp_path, TEXT)

    def why(state=clean, r=root):
        return dn.real_problems("unload", "r1", r, state)
    assert why() == []
    # a change of the file that is not committed counts for nothing: the text is HEAD's
    (root / nv_sets.PREREG).write_text("# DRAFT")
    assert why() == []
    assert any("no docs/nv" in x for x in why(r=repo_with(tmp_path / "b", None)))
    assert any("DRAFT" in x for x in why(r=repo_with(tmp_path / "c", "# DRAFT\n" + TEXT)))
    assert why({"commit": None, "changed_code": None})
    assert why(clean | {"changed_code": ["src/x.py"]})
    assert why(clean | {"changed_code": [nv_sets.LOCK]}) == []
    (root / "runs" / "nv_unload_r1_seed0").mkdir(parents=True)
    assert any("before any training" in x for x in why())
    (root / "runs" / "nv_unload_r1_seed0").rmdir()
    (root / "configs").mkdir()
    dn.add_to_lock(root / nv_sets.LOCK, "nv_unload_r1", "ab")
    assert any("drawn already" in x for x in why())
    with pytest.raises(ValueError):
        dn.add_to_lock(root / nv_sets.LOCK, "nv_unload_r1", "ab")
    dn.add_to_lock(root / nv_sets.LOCK, "nv_chain_r1", "cd")
    assert yaml.safe_load((root / nv_sets.LOCK).read_text()) == {"nv_unload_r1": "ab",
                                                                 "nv_chain_r1": "cd"}


def test_the_command_refuses_a_real_draw_and_a_rehearsal_with_real_seeds(tmp_path, capsys,
                                                                         monkeypatch):
    monkeypatch.setattr(nv_sets, "text_at_head", lambda root=ROOT: "# DRAFT\n" + TEXT)
    monkeypatch.setattr(nv_sets, "draw_episodes", lambda *a, **k: pytest.fail("it drew"))
    assert dn.main(["draw", "unload", "r1"]) == 2
    assert "DRAFT" in capsys.readouterr().out
    r = ["draw", "unload", "r1", "--rehearsal", "--n", "4"]
    for bad in (["--seed", "20261300", "--out-dir", str(tmp_path)],
                ["--seed", "812000", "--out-dir", str(tmp_path)],
                ["--seed", "990001", "--out-dir", str(ROOT / "eval_sets")],
                ["--seed", "990001", "--out-dir", str(ROOT)], ["--seed", "990001"]):
        assert dn.main(r + bad) == 2
    assert dn.main(["draw", "unload", "r1", "--n", "4"]) == 2
    with pytest.raises(SystemExit):
        dn.main(["draw", "chain", "r2"])
    with pytest.raises(SystemExit):
        dn.main(["draw", "place_normal", "v42"])


def test_a_rehearsal_draw_writes_a_set_that_loads_once(tmp_path, capsys):
    args = ["draw", "unload", "r1", "--rehearsal", "--seed", "990003", "--n", "4", "--out-dir",
            str(tmp_path)]
    assert dn.main(args) == 0
    path = tmp_path / "nv_unload_r1.json"
    data = nv_sets.load_set(path, "unload", "r1", rehearsal=True)
    assert data["n"] == 4 and data["set_seed"] == 990003
    assert nv_sets.sha256_file(path) in capsys.readouterr().out
    assert dn.main(args) == 2
    lock = tmp_path / "lock.yaml"
    assert nv_sets.lock_problems(path, "nv_unload_r1", lock)
    dn.add_to_lock(lock, "nv_unload_r1", nv_sets.sha256_file(path))
    assert nv_sets.lock_problems(path, "nv_unload_r1", lock) == []
    path.write_text(path.read_text() + " ")
    assert nv_sets.lock_problems(path, "nv_unload_r1", lock)


def test_the_seed_search_finds_a_use_on_any_branch(tmp_path):
    root = repo_with(tmp_path, None)
    (root / "x.py").write_text("SEED = 812345\nN = 0.812345\nP = 1312345\n")
    (root / "nv_own.py").write_text("SEED = 812345\n")
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "commit",
                    "-qm", "x"], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "-qb", "other", "HEAD~1"], check=True)
    assert sorted(dn.search(root)) == ["x.py:P = 1312345", "x.py:SEED = 812345"]
