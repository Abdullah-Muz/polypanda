"""probes/window_place_check.py's logic, with no physics: the design, the exact interval, the moved
hand-off, resuming, the refusals and the verdict."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ERRORS = [[0.01 * k, -0.002 * k] for k in range(100)]


@pytest.fixture(scope="module")
def w():
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        yield importlib.import_module("window_place_check")
    finally:
        sys.path.remove(str(ROOT / "probes"))


def _rows(w, failures=0):
    """A whole seed's rows, the first `failures` main episodes failed, placed exactly."""
    out = []
    for d in w.design(811000, w.N, w.N_BIN, ERRORS):
        bad = d["i"] < failures
        out.append({**d, "where": "fail_bin" if d["group"] == "flipped_bin" else "pass_tray",
                    "episode_sha": str(d["i"]), "success": not bad,
                    "failure": "not_released" if bad else None,
                    "realized_mm": [d["told_mm"][0] + d["error_mm"][0], 0.0,
                                    d["told_mm"][1] + d["error_mm"][1]]})
    return out


def test_design_covers_the_window_and_repeats(w):
    d = w.design(811000, 300, 24, ERRORS)
    assert d == w.design(811000, 300, 24, ERRORS) != w.design(812000, 300, 24, ERRORS)
    assert [r["reset_seed"] for r in d] == list(range(811000, 811324))
    main = [r for r in d if r["group"] == "main"]
    assert len(main) == 300 and len(d) == 324
    assert Counter(r["told_mm"][0] for r in main) == dict.fromkeys(w.PADS_MM, 75)
    z = [r["told_mm"][1] for r in d]
    assert -2.2 < min(z) and max(z) < 0.0
    assert [Counter(w._band(r["told_mm"][1]) for r in main)[k] for k in range(4)] == [75] * 4
    assert all(r["error_mm"] in ERRORS for r in d)


@pytest.mark.parametrize("k, n, lo, hi", [(0, 10, 0.0, 0.30850), (10, 10, 0.69150, 1.0),
                                          (5, 300, 0.0054, 0.0385), (1, 41, 0.0006, 0.1286)])
def test_exact_interval(w, k, n, lo, hi):
    assert w.exact_interval(k, n) == pytest.approx((lo, hi), abs=6e-5)


def test_told_handoff_puts_the_module_off_the_belief(w):
    from polypanda.simulation.panda import TCP_OFFSET
    h = {"i": 0, "rel_pos": [0.0002, 0.0, TCP_OFFSET - 0.001],
         "belief_offset": [0.0001, 0.0, -0.0012],
         "belief_rib": 0.1, "weld": [0.0, 0.0, 0.0, 0.0010, 0.0, TCP_OFFSET - 0.001, 1, 0, 0, 0, 1]}
    before = json.dumps(h)
    out = w.told_handoff(h, (1.0, -2.0), (0.4, -0.3))
    assert json.dumps(h) == before
    assert out["belief_offset"] == pytest.approx([0.001, 0.0, -0.002])
    # the settle brings the module to its weld along x: told + error there; z is put directly
    assert out["weld"][3] == pytest.approx(0.0014)
    assert out["rel_pos"][2] - TCP_OFFSET == pytest.approx(-0.0023)


def test_seeds_and_sizes_are_refused(w):
    assert w.seed_problems(811000, 324) == []
    for seed0 in (782000, 809999, 829999):
        assert w.seed_problems(seed0, 324)
    # a rehearsal must not spend the reserved block, nor the check the throwaway one
    assert w.seed_problems(995000, 6, True) == []
    assert w.seed_problems(811000, 6, True) and w.seed_problems(995000, 324)
    assert w.size_problems(300, 24, [0, 1, 2], False) == []
    assert w.size_problems(5, 1, [0], False) and w.size_problems(5, 1, [0], True) == []
    assert w.size_problems(300, 24, [0, 3], True) and w.size_problems(300, 24, [0, 0], True)


def test_errors(w):
    assert w.errors_problems(ERRORS) == []
    assert w.errors_problems(ERRORS[:5]) and w.errors_problems(None)
    assert w.errors_problems([*ERRORS, [float("nan"), 0.0]])
    def module(x, unloads, seated):
        return {"places": [{"handoff_error_mm": [x, 0.0, -0.2]}, {}], "unloads": unloads,
                "inserts": [{"seated": v} for v in seated]}
    # straight from the pick; after a failed insertion; after a second try that seated; never placed
    rec = {"shifts": [{"modules": [module(-11.0, [], []), module(6.0, [{}], [False]),
                                   module(1.0, [{}], [False, True]), {"places": []}]}]}
    assert w.errors_from_cells([rec]) == [[1.0, -0.2]]
    assert [e[0] for e in w.errors_from_cells([rec], every=True)] == [-11.0, 6.0, 1.0]


def test_errors_from_the_training_pool(w):
    from polypanda.simulation.panda import TCP_OFFSET
    h = {"weld": [0, 0, 0, 0.0012, 0, TCP_OFFSET, 1, 0, 0, 0, 1],
         "rel_pos": [0.0005, 0.0, TCP_OFFSET - 0.0013], "belief_offset": [0.0001, 0.0, -0.0012]}
    assert w.errors_from_pool([h]) == [pytest.approx([1.1, -0.1], abs=1e-3)]


def test_a_real_run_needs_the_named_commit_and_clean_code(w):
    c, clean = "a" * 40, {"commit": "a" * 40, "changed_code": []}
    assert w.code_problems(c, clean, False) == []
    assert "names the full hash" in w.code_problems(None, clean, False)[0]
    assert w.code_problems("b" * 40, clean, False) and w.code_problems("a" * 7, clean, False)
    dirty = {**clean, "changed_code": ["src/x.py"]}
    assert "src/x.py" in w.code_problems(c, dirty, False)[0]
    assert w.code_problems(c, {**clean, "changed_code": None}, False)
    assert w.code_problems(None, dirty, True) == []            # a rehearsal, labelled in its header


def test_git_head_lists_changed_and_untracked_code_only(w, tmp_path, monkeypatch):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    for d in ("src", "docs"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "a.py").write_text("1\n")
    git("add", ".")
    git("commit", "-q", "--no-gpg-sign", "-m", "x")
    monkeypatch.setattr(w, "ROOT", tmp_path)
    head = w.git_head()
    assert len(head["commit"]) == 40 and head["changed_code"] == []
    (tmp_path / "docs" / "a.py").write_text("2\n")               # not code
    assert w.git_head()["changed_code"] == []
    (tmp_path / "src" / "a.py").write_text("2\n")
    git("add", "src/a.py")                                       # staged counts too
    (tmp_path / "src" / "b.py").write_text("1\n")
    assert w.git_head()["changed_code"] == ["src/a.py", "src/b.py"]


def test_an_episode_that_raises_twice_is_a_failure(w, tmp_path, monkeypatch):
    def boom(*a):
        raise ValueError("no")
    monkeypatch.setattr(w, "one_episode", boom)
    d, notes = w.design(811000, w.N, w.N_BIN, ERRORS)[7], tmp_path / "seed0.crashes.jsonl"
    with pytest.raises(w.EpisodeCrash, match="episode 7: ValueError: no"):
        w.try_episode(None, None, None, d, notes)
    r = w.try_episode(None, None, None, d, notes)
    assert (r["success"], r["failure"], r["i"]) == (False, "crashed", 7)
    assert w.crash_count(notes, 7) == 2 and w.crash_count(notes, 8) == 0
    ok = _rows(w)
    with_crash = [r if x["i"] == 7 else x for x in ok]
    assert w.verdict({0: with_crash, 1: ok, 2: ok}, False)["verdict"] == "STANDS"
    assert w.seed_table(with_crash)["failure_kinds"] == {"crashed": 1}
    other = [{**x, "episode_sha": "z"} if x["i"] == 9 else x for x in ok]
    assert w.verdict({0: other, 1: ok, 2: ok}, False)["verdict"] == "INCOMPLETE"


def test_resume_drops_a_cut_line_and_refuses_other_settings(w, tmp_path):
    p, head = tmp_path / "seed0.part.jsonl", {"seed0": 811000}
    good = json.dumps(head) + "\n" + '{"i": 0}\n{"i": 1}\n'
    p.write_text(good + '{"i": 2, "succ')
    assert w.read_part(p, head) == [{"i": 0}, {"i": 1}]
    assert p.read_text() == good
    with pytest.raises(ValueError, match="other settings"):
        w.read_part(p, {"seed0": 812000})
    p.write_text(json.dumps(head) + '\n{"i": 1}\n')
    with pytest.raises(ValueError, match="not episodes"):
        w.read_part(p, head)


def test_outputs_are_written_once(w, tmp_path):
    w.write_once(tmp_path / "a", "1")
    with pytest.raises(FileExistsError):
        w.write_once(tmp_path / "a", "2")


def test_seeds_run_in_separate_calls_are_joined(w, tmp_path):
    head = {"seed0": 811000}
    for s in (0, 2):
        (tmp_path / f"seed{s}.json").write_text(
            json.dumps({"header": {**head, "place_seed": s}, "rows": [{"i": s}]}))
    assert w.finished_seeds(tmp_path, head) == {0: [{"i": 0}], 2: [{"i": 2}]}
    with pytest.raises(ValueError, match="other settings"):
        w.finished_seeds(tmp_path, {"seed0": 812000})


def test_verdict_and_table(w):
    ok, over = _rows(w, 5), _rows(w, 6)
    assert w.verdict({0: ok, 1: ok, 2: ok}, False)["verdict"] == "STANDS"
    v = w.verdict({0: over, 1: ok, 2: ok}, False)
    assert v["verdict"] == "DOES NOT STAND" and "seed 0" in v["why"][0]
    assert w.verdict({0: ok, 1: ok}, False)["verdict"] == "INCOMPLETE"
    assert w.verdict({0: ok, 1: ok, 2: ok[:-1]}, False)["verdict"] == "INCOMPLETE"
    moved = [{**r, "realized_mm": [r["realized_mm"][0] + 0.5, 0.0, r["realized_mm"][2]]}
             for r in ok]
    assert w.verdict({0: ok, 1: ok, 2: moved}, False)["verdict"] == "INCOMPLETE"
    assert w.verdict({0: ok}, True)["verdict"] is None
    t = w.seed_table(over)
    assert t["main"]["failures"] == 6 and t["failure_kinds"] == {"not_released": 6}
    for split in ("by_told_height", "by_told_pad", "by_target", "by_pad_error"):
        assert sum(c["n"] for c in t[split].values()) == 300
        assert sum(c["failures"] for c in t[split].values()) == 6
    text = w.markdown({0: t, 1: t, 2: t}, v)
    assert "6 of 300" in text and "DOES NOT STAND" in text
