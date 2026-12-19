"""v4.4 unload dev evaluator with the presentation stage (scripts/evaluate_unload_v44.py): the set
it takes, its refusals, its rows as v44_gates.read_unload_lock and probes/place_v2_replay.py read
them, and (physics, a THROWAWAY rehearsal set of 2 episodes, the proxy judge) its stitching equal
to v44_chain.ChainRunner's first two stages on the same episodes."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v44_chain as vc
from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_place as vp
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
THROWAWAY = 551200            # outside every v44_seeds range and every set seed
CAND = "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n"
APPROVED = "Approved by the user on 2027-01-02.\n\n# v4.4 pre-registration\n"


@pytest.fixture(scope="module")
def ev():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("evaluate_unload_v44")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _set(n=3, rehearsal=True, present=True):
    eps = [{"tester": vs.TESTERS[i % 3], "noise_seed": 10**9 + i,
            **({"present_seed": 2 * 10**9 + i} if present else {})} for i in range(n)]
    name = ("REHEARSAL_" if rehearsal else "") + "unload_dev_v2"
    return {"name": name, "set": "unload_dev_v2", "kind": "unload", "n": n,
            **({"rehearsal": True} if rehearsal else {}), "digest": vs.digest_of(eps),
            "episodes": eps}


def _args(tmp_path, **kw):
    d = {"actor": "script", "judge": "proxy", "n": 0, "out": str(tmp_path / "o.json")}
    return argparse.Namespace(**{**d, **kw})


def test_the_row_keys_are_v42s(ev):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from evaluate_v42_dev_scripts import UNLOAD_KEYS
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    assert ev.ROW_KEYS == UNLOAD_KEYS


def test_the_set_and_its_presentation_seeds(ev):
    assert ev.set_problems(_set()) == []
    assert any("presentation seed" in p for p in ev.set_problems(_set(present=False)))
    assert ev.set_problems({**_set(), "set": "unload_final_v2"})          # dev only
    assert ev.set_problems({**_set(), "digest": "0" * 12})
    assert any("200" in p for p in ev.set_problems(_set(rehearsal=False)))  # the real set whole
    assert ev.set_problems({**_set(), "name": "unload_dev_v2"})            # not named a rehearsal


def test_the_real_set_needs_the_approved_text_the_render_judge_and_no_n(ev, tmp_path):
    real = _set(200, rehearsal=False)
    assert ev.run_problems(real, _args(tmp_path, judge="render"), text=APPROVED) == []
    assert any("Approved" in p for p in ev.run_problems(real, _args(tmp_path, judge="render"),
                                                        text=CAND))
    assert any("rendered" in p for p in ev.run_problems(real, _args(tmp_path), text=APPROVED))
    assert any("whole" in p for p in ev.run_problems(real, _args(tmp_path, judge="render", n=5),
                                                     text=APPROVED))
    assert ev.run_problems(_set(), _args(tmp_path, n=2)) == []              # a rehearsal: any
    (tmp_path / "o.json").write_text("{}")
    assert any("exists" in p for p in ev.run_problems(_set(), _args(tmp_path)))


def _row(i, ok=True, present_ok=True):
    r = {"i": i, "tester": vs.TESTERS[i % 3], "success": ok, "failure": None if ok else "jammed",
         "grip_belief_mm": [0.1, 0.0, 1.0] if ok else None, "present_seed": 7}
    if ok:
        r.update(true_mm=[0.5, 0.0, -0.5 + i % 4], twist_deg=0.3 * (i % 5),
                 present={"success": present_ok, "failure": None if present_ok else "off_front",
                          "realized_mm": [0.4, 0.0, -0.4 + i % 4]})
    return r


def test_the_rows_are_what_the_lock_reader_and_the_replay_read(ev):
    rows = [_row(i, ok=i != 3, present_ok=i % 7 != 5) for i in range(200)]
    data = _set(200, rehearsal=False)
    s = ev.summarize(rows, data)
    assert (s["set"], s["n"], s["success"], s["failures"]) == ("unload_dev_v2", 200, 199, 1)
    assert s["presentation"]["presented"] == 199
    assert s["presentation"]["present_failed"] == sum(i % 7 == 5 for i in range(200) if i != 3)
    run = {"summary": s, "rows": rows}
    ok, bad = vg._presented(vg.rows_of(run, vg.UNLOAD_DEV), "dev")
    assert bad == [] and len(ok) == 199
    offs = vp.unload_handoffs(run, rehearsal=False)
    assert len(offs) == 199 and offs[0]["realized_mm"] == [0.4, 0.0, -0.4]
    assert sum(not o["present_ok"] for o in offs) == s["presentation"]["present_failed"]
    reh = {"summary": ev.summarize(rows, _set(200)), "rows": rows}
    with pytest.raises(ValueError, match="not unload_dev_v2"):              # never the set's
        vg.rows_of(reh, vg.UNLOAD_DEV)


def test_its_stitching_equals_the_chain_runners_on_a_throwaway_set(ev):
    """The evaluator's rows (one runner over both episodes) against ChainRunner.episode's first
    two stages (a fresh runner, the place stubbed out) on the same unload episodes and
    presentation seeds: the unload's outcome and the presentation's, field for field."""
    data = vs.draw("unload_dev_v2", rehearsal=True, seed=THROWAWAY, n=2)
    assert ev.set_problems(data) == []
    eps = data["episodes"]
    ra = vc.ChainRunner(vc.ChainActors("script", "script"), present_judge="proxy")
    try:
        rows = ev.evaluate(ra, eps)
    finally:
        ra.close()
    rb = vc.ChainRunner(vc.ChainActors("script", "script"), present_judge="proxy")
    rb.place = lambda ep, h: ({"success": True, "failure": None, "time_s": 0.0}, [0.0] * 3)
    try:
        chain = [rb.episode({"i": i, "unload": ep, "present_seed": ep["present_seed"],
                             "place": {"target": {"where": "fail_bin", "pocket": None}}})
                 for i, ep in enumerate(eps)]
    finally:
        rb.close()
    assert any("present" in r for r in rows)
    for r, c in zip(rows, chain, strict=True):
        assert {k: r[k] for k in vc.UNLOAD_KEYS} == c["unload"]
        assert r.get("present") == c.get("present")
        if "present" in r:
            assert r["belief_mm"] == c["belief_mm"]
            assert len(r["present"]["realized_mm"]) == 3
            # revision 3: the chain records the module at the unload's end, as the evaluator
            assert (r["true_mm"], r["twist_deg"]) == (c["true_mm"], c["twist_deg"])
    json.dumps(rows)                                                        # JSON-able
