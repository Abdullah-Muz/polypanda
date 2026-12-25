"""v4.4 unload v2: the presentation-tolerance reading (scripts/measure_present_tolerance.py,
polypanda.evaluation.unload_present.ToleranceReading): section 8's shifts, section 6's seeds, the
refusals, and (physics, 1 episode on THROWAWAY seeds, the proxy judge) the reading's rows."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from polypanda.evaluation import unload_present as up
from polypanda.evaluation.v44_seeds import TOLERANCE_PRESENT, TOLERANCE_RESETS

ROOT = Path(__file__).resolve().parents[1]
CAND = "# v4.4\n\n> **CANDIDATE for the user's approval**\n"
APPROVED = "Approved by the user on 2027-01-02\n# v4.4 pre-registration\n"


def _script():
    spec = importlib.util.spec_from_file_location(
        "mpt", ROOT / "scripts" / "measure_present_tolerance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_section_8s_shifts_and_section_6s_seeds():
    s = up.tolerance_shifts()
    assert s[0] == {"name": "none", "x_mm": 0.0, "z_mm": 0.0, "twist_deg": 0.0}
    assert [x["z_mm"] for x in s if x["name"].startswith("z")] == [-4, -2, 1, 2, 3, 4, 6]
    assert [x["x_mm"] for x in s if x["name"].startswith("x")] == [-4, -2, 2, 4]
    assert [x["twist_deg"] for x in s if x["name"].startswith("twist")] == [-4, -2, 2, 4]
    assert len({x["name"] for x in s}) == len(s) == 16
    eps = up.tolerance_episodes(TOLERANCE_RESETS[0], TOLERANCE_PRESENT[0], up.TOLERANCE_N)
    assert (eps[0]["reset_seed"], eps[-1]["reset_seed"]) == TOLERANCE_RESETS == (780200, 780259)
    assert (eps[0]["present_seed"], eps[-1]["present_seed"]) == TOLERANCE_PRESENT
    assert [sum(e["tester"] == t for e in eps) for t in ("TA", "TB", "TC")] == [20, 20, 20]


def test_the_reading_refuses_until_approved_and_on_other_seeds(tmp_path, monkeypatch):
    m = _script()
    ns = dict(seed0=780200, present0=780430, n=60, judge="render", rehearsal=False, out="x")
    assert any("Approved" in p for p in m.problems(argparse.Namespace(**ns), text=CAND))
    assert m.problems(argparse.Namespace(**ns), text=APPROVED) == []
    for change in ({"n": 30}, {"seed0": 780201}, {"present0": 780300}, {"judge": "proxy"}):
        assert m.problems(argparse.Namespace(**{**ns, **change}), text=APPROVED), change
    reh = {**ns, "rehearsal": True, "seed0": 551300, "present0": 551400, "n": 2,
           "judge": "proxy"}
    assert m.problems(argparse.Namespace(**reh)) == []
    for change in ({"seed0": 780200}, {"present0": 780430}, {"present0": 551301}):
        assert m.problems(argparse.Namespace(**{**reh, **change})), change
    # the CLI: the real reading with a CANDIDATE text at HEAD is refused, nothing written. Both the
    # text and the slot are stand-ins: HEAD carries the approved text since 739420d, so without
    # them main() would replace pytest with the real reading (exec_in_slot)
    from polypanda.evaluation import v44_place as vp
    started = []
    monkeypatch.setattr(m.ss, "exec_in_slot", started.append)
    monkeypatch.setattr(vp, "prereg_at_head", lambda root=ROOT: CAND)
    assert m.main(["--out", str(tmp_path / "missing" / "t.json")]) == 2
    assert started == [] and not (tmp_path / "missing").exists()


def test_the_summary():
    rows = [{"i": 0, "tester": "TA", "unload": {"success": False, "failure": "jammed"}}]
    for i, t in ((1, "TB"), (2, "TB")):
        rows.append({"i": i, "tester": t, "unload": {"success": True, "failure": None},
                     "shifts": {s["name"]: {"success": s["z_mm"] < 2 or i == 1,
                                            "failure": None if (s["z_mm"] < 2 or i == 1)
                                            else "off_front"}
                                for s in up.tolerance_shifts()}})
    s = up.summarize_tolerance(rows)
    assert s["unload_success"] == 2 and s["unload_failures"] == {"jammed": 1}
    assert s["shifts"]["z+6"] == {"ok_n": "1/2", "by_tester_ok_n": {"TB": "1/2"},
                                  "failures": {"off_front": 1}}
    assert s["shifts"]["none"]["ok_n"] == "2/2"


def test_a_rehearsal_reads_one_episode(tmp_path, monkeypatch):
    """Physics: one throwaway episode, every shift presented on the same presentation seed;
    the twist's sign is section 4's (true minus belief). Run as the slot's job (`--in-slot`, the
    parent a stand-in slot holder), in this process."""
    m = _script()
    monkeypatch.setattr(m.ss, "parent_args", lambda pid=None: (
        f"python -I {m.ss.JOBS_PY} slot --label t -- python x.py"))
    out = tmp_path / "t.json"
    assert m.main(["--rehearsal", "--seed0", "551300", "--present0", "551400", "--n", "1",
                   "--judge", "proxy", "--out", str(out), "--in-slot"]) == 0
    d = json.loads(out.read_text())
    r = d["rows"][0]
    assert d["rehearsal"] and r["present_seed"] == 551400 and r["reset_seed"] == 551300
    if not r["unload"]["success"]:
        pytest.skip("the scripted unload failed on the throwaway episode")
    assert list(r["shifts"]) == [s["name"] for s in up.tolerance_shifts()]
    base = r["shifts"]["none"]
    assert r["shifts"]["twist+4"]["twist_deg"] == pytest.approx(base["twist_deg"] + 4, abs=1e-2)
    dz = r["shifts"]["z+2"]["realized_mm"][2] - base["realized_mm"][2]
    assert dz == pytest.approx(2.0, abs=0.75)                     # the module moved along z
    assert d["summary"]["shifts"]["none"]["ok_n"].endswith("/1")
