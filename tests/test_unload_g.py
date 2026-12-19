"""v4.4 unload v2: G's sweep (polypanda.evaluation.unload_g, scripts/measure_unload_g.py) on
synthetic numbers: the candidates the rule runs, the G it selects, its refusals. No physics but
the observation shift (a stand-in policy)."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from polypanda.evaluation import unload_g as ug
from polypanda.evaluation.v44_seeds import G_SWEEP

ROOT = Path(__file__).resolve().parents[1]


def zs(ok: int, n: int = 100, failed: int = 0) -> list:
    """n episodes: `ok` at z <= 0 (alternating -1 and exactly 0), `failed` failed unloads, the rest
    over 0 (+0.2 mm)."""
    out = [(-1.0 if k % 2 else 0.0) for k in range(ok)] + [None] * failed
    return out + [0.2] * (n - len(out))


def sweep(truth: dict, default=None) -> dict:
    """Run the rule against `truth` {g: episodes} (else `default(g)`), as the script does."""
    res: dict = {}
    while (g := ug.next_candidate(res)) is not None:
        res[g] = truth[g] if g in truth else default(g)
    return res


def test_the_grid():
    g = ug.grid()
    assert g[0] == 20.0 and g[-1] == -5.0 and len(g) == 26
    assert all(abs(a - b - 1.0) < 1e-9 for a, b in zip(g, g[1:], strict=False))


def test_count_ok_a_failed_unload_counts_against():
    assert ug.count_ok([0.0, -0.001, 0.0001, None]) == 2
    assert ug.qualifies(zs(99))
    assert not ug.qualifies(zs(98, failed=1))         # 98 + a failed one: 98 of 100
    assert ug.qualifies(zs(99, failed=1))              # 99 at z <= 0, 1 failed
    with pytest.raises(ValueError, match="not 100"):
        ug.qualifies(zs(99, n=99))


def test_down_the_grid_then_the_half_above():
    # qualifies from +3 mm down; +3.5 also qualifies -> G 3.5
    def f(g):
        return zs(100) if g <= 3.5 else zs(40)
    res = sweep({}, f)
    assert sorted(res, reverse=True) == [*[float(x) for x in range(20, 3, -1)], 3.5, 3.0]
    r = ug.select_g(res)
    assert r["verdict"] == "G" and r["G_mm"] == 3.5 and r["first_qualifying_mm"] == 3.0
    assert r["G_m"] == 0.0035 and r["half_above_mm"] == 3.5
    assert len(r["sweep"]) == 19                       # the sweep reported whole


def test_the_half_above_fails_g_is_the_first_qualifying():
    def f(g):
        return zs(99) if g <= 2.0 else zs(98)          # 98/100 at +2.5: not
    r = ug.select_g(sweep({}, f))
    assert r["verdict"] == "G" and r["G_mm"] == 2.0 and r["half_above_mm"] == 2.5


def test_failed_unloads_count_against_g():
    # +1 mm: 98 at z <= 0 and 2 failed unloads (98/100, not); 0 mm: 99 and 1 failed (qualifies)
    truth = {1.0: zs(98, failed=2), 0.0: zs(99, failed=1), 0.5: zs(97, failed=3)}
    r = ug.select_g(sweep(truth, lambda g: zs(10)))
    assert r["verdict"] == "G" and r["G_mm"] == 0.0
    assert {s["g_mm"]: s["failed_unloads"] for s in r["sweep"]}[1.0] == 2


def test_the_top_qualifies_no_half_above_the_window():
    res = sweep({}, lambda g: zs(100))
    assert list(res) == [20.0]
    r = ug.select_g(res)
    assert r["verdict"] == "G" and r["G_mm"] == 20.0 and r["half_above_mm"] is None


def test_the_lowest_edge_and_none_qualifies():
    r = ug.select_g(sweep({-5.0: zs(99), -4.5: zs(50)}, lambda g: zs(0)))
    assert r["verdict"] == "G" and r["G_mm"] == -5.0
    res = sweep({}, lambda g: zs(98))
    assert len(res) == 26 and min(res) == -5.0
    r = ug.select_g(res)
    assert r["verdict"] == "NONE_QUALIFIES" and r["G_mm"] is None and "user" in r["on_none"]


def test_incomplete_and_refused():
    r = ug.select_g({20.0: zs(0), 19.0: zs(0)})
    assert r["verdict"] == "INCOMPLETE" and r["next_candidate_mm"] == 18.0 and r["G_mm"] is None
    r = ug.select_g({20.0: zs(0), 19.0: zs(100)})        # the half above 19 not yet run
    assert r["verdict"] == "INCOMPLETE" and r["next_candidate_mm"] == 19.5
    # a candidate below the first qualifying, an off-grid one, another half: refused
    for extra in ({18.0: zs(100)}, {19.25: zs(100)}, {18.5: zs(100)}, {-6.0: zs(100)}):
        r = ug.select_g({20.0: zs(0), 19.0: zs(100), 19.5: zs(0), **extra})
        assert r["verdict"] == "REFUSED" and r["G_mm"] is None, extra
    r = ug.select_g({20.0: zs(99, n=99)})
    assert r["verdict"] == "REFUSED"
    assert ug.select_g({})["verdict"] == "INCOMPLETE"


def test_the_shift_tells_the_script_g_lower():
    from polypanda.environments.cell_unload import OBS_LAYOUT, OBS_SLICES
    n = sum(k for _, k in OBS_LAYOUT)
    obs = np.arange(n, dtype=np.float32) / 7.0
    seen = []

    class Stand:
        def __call__(self, o):
            seen.append(np.array(o))
            return np.zeros(5)

        def reset(self):
            seen.clear()

    a = ug.GripAt(Stand(), 4.0)
    a(obs)
    d = seen[0] - obs.astype(np.float64)
    want = np.zeros(n)
    for k in ("tcp", "target", "rest"):
        want[OBS_SLICES[k].start + 2] = -0.004
    assert np.allclose(d, want, atol=1e-12)
    ug.GripAt(Stand(), 0.0)(obs)
    assert np.array_equal(seen[-1], obs.astype(np.float64))      # g 0: the script itself


def _script():
    spec = importlib.util.spec_from_file_location("mug", ROOT / "scripts" / "measure_unload_g.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_refuses():
    m = _script()
    ns = dict(seed0=G_SWEEP[0], n=100, rehearsal=False, candidates=None, out="x")
    cand = "# v4.4\n\n> **CANDIDATE for the user's approval**\n"
    approved = "Approved by the user on 2026-12-20\n# v4.4 pre-registration\n"
    assert any("Approved" in p for p in m.problems(argparse.Namespace(**ns), text=cand))
    assert m.problems(argparse.Namespace(**ns), text=approved) == []
    assert m.problems(argparse.Namespace(**{**ns, "n": 50}), text=approved)
    assert m.problems(argparse.Namespace(**{**ns, "candidates": "3"}), text=approved)
    reh = {**ns, "rehearsal": True, "seed0": 551000, "n": 1, "candidates": "20,0"}
    assert m.problems(argparse.Namespace(**reh)) == []
    assert any("reserved" in p for p in m.problems(argparse.Namespace(
        **{**reh, "seed0": G_SWEEP[0]})))
    assert m.problems(argparse.Namespace(**{**reh, "candidates": None}))


def test_the_real_height_at_the_close_is_reported_beside_the_commanded_g():
    """Revision 3, option (i): G stays the commanded g; the TCP's real height over the believed
    centre at the close of the grip that held is reported per candidate, the rule unchanged."""
    def f(g):
        return zs(100) if g <= 3.0 else zs(40)
    res = sweep({}, f)
    plain = ug.select_g(res)
    close = {g: [g - 1.0 + 0.02 * k for k in range(99)] + [None] for g in res}
    r = ug.select_g(res, close=close)
    assert (r["verdict"], r["G_mm"]) == (plain["verdict"], plain["G_mm"]) == ("G", 3.0)
    assert [{k: v for k, v in s.items() if k != "tcp_at_close"} for s in r["sweep"]] \
        == plain["sweep"]
    c = {s["g_mm"]: s["tcp_at_close"] for s in r["sweep"]}[3.0]
    assert (c["n"], c["of"]) == (99, 100)
    assert c["median_mm"] == pytest.approx(2.98) and c["median_minus_g_mm"] == pytest.approx(-0.02)
    assert c["p10_mm"] < c["median_mm"] < c["p90_mm"] and c["min_mm"] == pytest.approx(2.0)
    assert "tcp_at_close" not in plain["sweep"][0] and "tcp_at_close_what" in r
    assert ug.close_stats(1.0, [None, None]) == {"n": 0, "of": 2}


def test_close_height_reads_the_windows_dz_at_each_close_and_the_held_one():
    """CloseHeight on a stand-in env: the TCP's world z less env.origin's, read before the
    command that closes the fingers; `held_mm` the close whose grip held; installed once."""
    import types

    class Env:
        def __init__(self):
            self.stats = {"grip_closes": 0}
            self.origin = np.array([0.0, 0.0, 0.5])
            self.arm = types.SimpleNamespace(tcp_site=0)
            self.data = types.SimpleNamespace(site_xpos=np.array([[0.0, 0.0, 0.503]]))
            self.noted = 0

        def command(self, action):
            if action[4] > 0:
                self.stats["grip_closes"] += 1
            self.data.site_xpos[0, 2] -= 0.001      # (moves after the read)

        def _note_grip(self):
            self.noted += 1

    env = Env()
    rec = ug.CloseHeight.on(env)
    assert ug.CloseHeight.on(env) is rec                       # installed once
    env.command(np.array([0, 0, 0, 0, -1.0]))                  # no close: 503 -> 502 mm
    env.command(np.array([0, 0, 0, 0, 1.0]))                   # a close at +2 mm (a miss)
    env.command(np.array([0, 0, 0, 0, 1.0]))                   # a close at +1 mm
    env._note_grip()                                           # that grip held
    env._note_grip()
    assert rec.closes == [pytest.approx(2.0), pytest.approx(1.0)]
    assert rec.held_mm == pytest.approx(1.0) and env.noted == 2
    rec.clear()
    assert rec.closes == [] and rec.held_mm is None
