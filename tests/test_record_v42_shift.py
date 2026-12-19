"""scripts/record_v42_shift.py: the seeds it refuses, the overlays from a shift's record, the
record check, and the grabber's controller hook (no simulation, no rendering)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import record_v42_shift as rs  # noqa: E402


@pytest.mark.parametrize("seed", [2001, 2006, 1001, 1, 100, 550999, 557000])
def test_refused_seeds(seed):
    assert rs.seed_problems(seed)


@pytest.mark.parametrize("seed", [4, 99, 551000, 556999])
def test_allowed_seeds(seed):
    assert rs.seed_problems(seed) == []


def _record():
    mod = lambda i, to, t, why=None: {"index": i, "judged": to in ("pass_tray", "fail_bin"),  # noqa: E731
                                      "sorted_to": to, "t_sorted": t, "rework_reason": why}
    return {"modules": [mod(0, "pass_tray", 110.0), mod(1, "rework_tray", 150.0, "not_seated"),
                        mod(2, "fail_bin", 130.0), mod(3, None, None)],
            "events": [{"t": 120.0, "stage": "insert", "module": 1, "attempt": 0},
                       {"t": 125.0, "stage": "operator", "why": "pick failed", "module": 3},
                       {"t": 140.0, "stage": "operator", "why": "tray swap", "module": None}],
            "kpis": {"shift_s": 100.0, "sorted": 2}}


def test_timeline_of():
    tl = rs.timeline_of(_record(), t0=100.0)
    assert tl["sorted"] == [10.0, 30.0] and tl["n"] == 4 and tl["end"] == 100.0
    assert [rs.count(tl["sorted"], t) for t in (0.0, 10.0, 29.9, 30.0, 99.0)] == [0, 1, 1, 2, 2]
    assert [(t, k) for t, k, _ in tl["ticker"]] == [(20.0, "failure"), (25.0, "operator"),
                                                   (40.0, "routine"), (50.0, "not_tested")]
    assert "module 4" in tl["ticker"][1][2] and "module 2" in tl["ticker"][3][2]


def test_differences():
    a = {k: {} for k in rs.RECORD_KEYS} | {"kpis": {"sorted": 5, "shift_s": 300.0}}
    assert rs.differences(a, a) == []
    b = a | {"kpis": {"sorted": 5, "shift_s": 300.1}, "events": {"x": 1}}
    assert rs.differences(a, b) == ["kpis.shift_s", "events"]


def test_recording_controller_hooks():
    calls = []

    class Base:
        def _tick(self, exclude=None):
            calls.append(("tick", exclude))

        def run_shift(self, truths, seed=0, max_time=None):
            calls.append(("shift", seed))
            self._tick()

    cls = rs.recording_controller(Base, lambda ctl, final=False: calls.append(("grab", final)))
    cls().run_shift([], seed=7)
    assert calls == [("shift", 7), ("tick", None), ("grab", False), ("grab", True)]
