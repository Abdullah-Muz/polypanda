"""v4.4 chain evaluator (polypanda.evaluation.v44_chain, scripts/evaluate_chain_v44.py): the
arms, the stage attribution and the time, and its output read by v44_gates' chain and baseline
readers (synthetic rows: no physics, no set of the pre-registration)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v44_chain as vc
from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

V42 = "run:runs/cell_place_r2_seed0@final"


def ok(t, **kw):
    return {"success": True, "failure": None, "time_s": t, **kw}


def bad(t, kind):
    return {"success": False, "failure": kind, "time_s": t}


def test_the_arms():
    assert vc.arm_of("script", "script") == "scripted"
    assert vc.arm_of("run:runs/u", "run:runs/p") == "learned"
    assert vc.arm_of("run:runs/u", "baseline-zo:" + V42) == "baseline"
    assert vc.arm_of("run:runs/u", V42) == "other"           # the locked v4.2 place, x clamp
    assert vc.arm_of("script", "run:runs/p") == "other"      # section 7's descriptive chain
    with pytest.raises(ValueError):
        vc.arm_of("compliant", "script")
    rec = vc.ChainActors("run:runs/u", "baseline-zo:" + V42, 0).record()
    assert rec["learned"] is False and rec["arm"] == "baseline" and "baseline" in rec["label"]
    assert vc.ChainActors("run:runs/u", "run:runs/p", 1).record()["learned"] is True
    assert vc.ChainActors("run:runs/u", V42).record()["place_clamp"].startswith("x ")


def test_a_failure_ends_the_episode_at_its_stage():
    r = vc.chain_row(3, {"unload": bad(15.0, "jammed")})
    assert (r["success"], r["stage"], r["failure"], r["time_s"]) == (False, "unload",
                                                                     "unload:jammed", 15.0)
    assert "present" not in r
    r = vc.chain_row(4, {"unload": ok(7.0), "present": {**bad(4.0, "blurred"), "drive_s": 2.0}})
    assert (r["stage"], r["failure"], r["time_s"]) == ("present", "present:blurred", 13.0)
    r = vc.chain_row(5, {"unload": ok(7.0), "present": {**ok(4.0), "drive_s": 2.0},
                         "place": bad(6.0, "not_seated")}, {"tester": "TA"})
    assert (r["stage"], r["failure"], r["time_s"], r["tester"]) == ("place", "place:not_seated",
                                                                    19.0, "TA")
    r = vc.chain_row(6, {"unload": ok(7.0), "present": {**ok(4.0), "drive_s": 2.0},
                         "place": ok(6.5)})
    assert (r["success"], r["stage"], r["failure"], r["time_s"]) == (True, None, None, 19.5)
    with pytest.raises(ValueError):                    # a stage missing after a success
        vc.chain_row(7, {"unload": ok(7.0)})


def _rows(n, fail_at=(), t=20.0, stage="place"):
    out = []
    for i in range(n):
        if i in fail_at:
            o = {"unload": ok(7.0), "present": {**ok(4.0), "drive_s": 2.0},
                 "place": bad(6.0, "not_seated")} if stage == "place" else \
                {"unload": bad(15.0, "jammed")}
        else:
            o = {"unload": ok(7.0), "present": {**ok(4.0), "drive_s": 2.0},
                 "place": ok(t - 13.0)}
        out.append(vc.chain_row(i, o))
    return out


def _data(name="chain_final_v1", n=1200):
    return {"name": name, "digest": "d" * 12, "n": n, "set": "chain_final_v1"}


def test_the_place_start_is_not_called_realized(monkeypatch):
    """The final review's M8: a chain row stores the module's place at the place's start as
    `place_start_mm`; `realized_mm` (section 2's realized place) is the presentation's own, at its
    end (stand-in stages: no physics)."""
    r = vc.ChainRunner.__new__(vc.ChainRunner)
    r.uenv = argparse.Namespace(grip_belief=[0.0, 0.0, -0.001], grip_rib=0.0)
    r.unload = lambda ep: ok(7.0)
    r.present = lambda tester, gb, rib, seed: ({**ok(4.0), "realized_mm": [0.1, 0.0, -1.0]},
                                               {"tester": tester})
    r.place_handoff = lambda h: {"belief_offset": [0.0, 0.0, -0.001], "belief_rib": 0.0}
    r.handed = lambda h: h
    r.place = lambda ep, h: (ok(6.0), [0.2, 0.0, -1.1])
    monkeypatch.setattr(vc, "unload_end_place", lambda uenv, rib: {"true_mm": [0.0, 0.0, -1.0],
                                                                   "twist_deg": 0.0})
    ep = {"i": 3, "unload": {"tester": "TA"}, "present_seed": 1,
          "place": {"target": {"where": "bin", "pocket": None}}}
    row = r.episode(ep)
    assert row["success"] and row["place_start_mm"] == [0.2, 0.0, -1.1]
    assert "realized_mm" not in row and row["present"]["realized_mm"] == [0.1, 0.0, -1.0]


def test_the_output_is_what_the_chain_reader_reads():
    data = _data()
    per_seed = {}
    for s in vg.SEEDS:
        learned = vc.chain_output(_rows(1200, fail_at=range(0, 15 + s * 3), t=19.0), data,
                                  vc.ChainActors("run:runs/u", "run:runs/p", s))
        scripted = vc.chain_output(_rows(1200, t=20.0), data, vc.ChainActors("script", "script"),
                                   {"envs": vg.scripted_chain_record()["envs"]})
        per_seed[str(s)] = {"chain": json.loads(json.dumps(learned)),
                            "scripted": json.loads(json.dumps(scripted)),
                            "U1": True, "PV1": True, "PV2": True, "time_bar": True}
    res = vg.read_chain(per_seed)
    assert res["verdict"] == "READ" and res["problems"] == []
    assert [res["seeds"][k]["verdict"] for k in "012"] == ["win", "miss", "miss"]
    assert res["seeds"]["0"]["failures_by_stage"] == {"place": 15}
    assert res["headline"] is None and res["counts_of_3"] == {"win": 1, "tie": 0, "miss": 2}


def test_the_baseline_arm_is_read_as_not_learned_and_a_learned_arm_is_refused_there():
    data = _data()
    m, n = vg.v42_place_lock(0)["sha256"]          # the evaluator records the place's bytes
    envs = {"envs": {"place": {"which": "final", "model_sha256": m, "vecnormalize_sha256": n}}}
    arm = vc.chain_output(_rows(1200, fail_at=(5,), stage="unload"), data,
                          vc.ChainActors("run:runs/u", "baseline-zo:" + V42, 0), envs)
    sc = vc.chain_output(_rows(1200), data, vc.ChainActors("script", "script"),
                         {"envs": vg.scripted_chain_record()["envs"]})
    res = vg.read_baseline({"0": {"arm": arm, "scripted": sc}})
    assert res["verdict"] is None and res["seeds"]["0"]["failures_by_stage"] == {"unload": 1}
    # tools6: the arm's place bytes are read (configs/cell_locks.yaml's for seed 0)
    bare = vc.chain_output(_rows(1200), data, vc.ChainActors("run:runs/u", "baseline-zo:" + V42, 0))
    with pytest.raises(ValueError, match="v4.2 lock's"):
        vg.read_baseline({"0": {"arm": bare, "scripted": sc}})
    learned = vc.chain_output(_rows(1200), data, vc.ChainActors("run:runs/u", "run:runs/p", 0))
    with pytest.raises(ValueError, match="learned"):
        vg.read_baseline({"0": {"arm": learned, "scripted": sc}})


def test_a_rehearsal_or_a_short_run_is_never_the_chains_reading():
    reh = vc.chain_output(_rows(1200), _data("REHEARSAL_chain_final_v1"),
                          vc.ChainActors("script", "script"))
    assert reh["summary"]["set"] == "REHEARSAL_chain_final_v1"
    with pytest.raises(ValueError, match="not chain_final_v1"):
        vg.rows_of(reh, vg.CHAIN)
    short = vc.chain_output(_rows(5), _data(n=5), vc.ChainActors("script", "script"))
    with pytest.raises(ValueError, match="episodes 0-1199"):
        vg.rows_of(short, vg.CHAIN)


def test_a_chain_set_is_checked_on_load(tmp_path):
    eps = [{"i": i, "unload": {"noise_seed": 10**9 + i}, "present_seed": 2 * 10**9 + i,
            "place": {"noise_seed": 10**9 + 100 + i}} for i in range(3)]
    good = {"name": "REHEARSAL_chain_final_v1", "set": "chain_final_v1", "kind": "chain",
            "rehearsal": True, "seed": 551000, "n": 3, "digest": vs.digest_of(eps),
            "episodes": eps}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(good))
    assert vc.load_chain_set(p)["n"] == 3
    for change in ({"digest": "0" * 12}, {"kind": "unload"},
                   {"name": "chain_final_v1x", "rehearsal": False},
                   {"name": "chain_final_v1"}):                 # a rehearsal not named as one
        p.write_text(json.dumps({**good, **change}))
        with pytest.raises(ValueError):
            vc.load_chain_set(p)


def test_the_real_set_is_refused_before_any_physics(tmp_path):
    import evaluate_chain_v44 as cli
    a = argparse.Namespace(out=str(tmp_path / "o.json"), one_shot=False, n=5,
                           go=tmp_path / "GO_V44", ledger=str(tmp_path / "ledger.jsonl"),
                           unload="script", place="script", seed=None,
                           markers=str(tmp_path / "m"))
    real = {"name": "chain_final_v1", "seed": 20261298, "n": 1200}
    why = " ".join(cli.preflight(a, real))
    assert "--one-shot" in why and "no --n" in why and "GO" in why
    assert "the ledger: the bias check has not passed" in why
    reh = {"name": "REHEARSAL_chain_final_v1", "rehearsal": True, "seed": 551000, "n": 3}
    assert cli.preflight(a, reh) == []
    assert cli.preflight(a, {**reh, "seed": 782000})        # a reserved seed, even rehearsed
    a.one_shot = True
    assert cli.preflight(a, reh)                            # one-shot is the real set's


def test_the_grip_rib_is_recorded_beside_the_offset(monkeypatch):
    import types

    import numpy as np

    from polypanda.control import sensing
    calls = []
    env = types.SimpleNamespace(ctl="ctl", seen=(np.zeros(3), 0.3),
                                _note_grip=lambda: calls.append("orig"))
    monkeypatch.setattr(sensing, "in_hand_from_grasp",
                        lambda ctl, c, rib: sensing.InHand(np.zeros(3), 1.5708))
    vc.note_grip_rib(env)
    env._note_grip()
    assert calls == ["orig"] and env.grip_rib == pytest.approx(1.5708)


def test_the_unload_end_place_is_recorded_as_the_dev_evaluator_measures_it(monkeypatch):
    """Revision 3 (section 5's z and twist bands): ChainRunner.episode keeps the module's true
    place and twist at the unload's end (`true_mm`, `twist_deg`), read before the presentation,
    with unload_present's wrap; a failed unload keeps none."""
    import types

    import numpy as np

    from polypanda.control import sensing
    monkeypatch.setattr(sensing, "in_hand_truth",
                        lambda ctl, part: sensing.InHand(np.array([0.0004, 0.0, 0.0012]),
                                                         np.radians(179.0)))
    env = types.SimpleNamespace(ctl=None, part=None)
    got = vc.unload_end_place(env, np.radians(-179.0))
    assert got == {"true_mm": [0.4, 0.0, 1.2], "twist_deg": pytest.approx(-2.0, abs=1e-3)}

    order = []
    runner = object.__new__(vc.ChainRunner)
    runner.uenv = types.SimpleNamespace(grip_belief=np.array([0.0001, 0.0, 0.001]),
                                        grip_rib=np.radians(-179.0), ctl=None, part=None)
    runner.unload = lambda ep: {"success": ep["ok"], "failure": None if ep["ok"] else "jammed",
                                "time_s": 5.0}
    runner.present = lambda *a: (order.append("present") or
                                 ({"success": False, "failure": "off_front", "time_s": 2.0},
                                  {}))
    real = vc.unload_end_place
    monkeypatch.setattr(vc, "unload_end_place",
                        lambda u, rib: (order.append("end"), real(u, rib))[1])
    ep = {"i": 0, "unload": {"tester": "TB", "ok": True}, "present_seed": 1,
          "place": {"target": {"where": "fail_bin", "pocket": None}}}
    row = runner.episode(ep)
    assert order == ["end", "present"]                       # read before the presentation
    assert row["true_mm"] == [0.4, 0.0, 1.2] and row["twist_deg"] == pytest.approx(-2.0)
    row = runner.episode({**ep, "unload": {"tester": "TB", "ok": False}})
    assert "true_mm" not in row and "twist_deg" not in row


def test_the_presentation_is_reported_by_z_and_twist_band_for_every_arm():
    """Section 5: the presentation's outcome by tester, z band and |twist| band, the module at
    the unload's end; rows from before revision 3 (no true_mm) give no bands, never an error."""
    def row(i, z, tw, ok=True, shown=True):
        u = {"success": shown, "failure": None if shown else "jammed", "time_s": 5.0}
        outs = {"unload": u}
        extra = {"tester": ("TA", "TB", "TC")[i % 3]}
        if shown:
            outs["present"] = {"success": ok, "failure": None if ok else "off_front",
                               "time_s": 2.0}
            outs["place"] = {"success": True, "failure": None, "time_s": 4.0}
            extra.update(true_mm=[0.0, 0.0, z], twist_deg=tw)
        return vc.chain_row(i, outs, extra)
    rows = [row(0, -0.5, 0.2), row(1, 1.5, -2.5, ok=False), row(2, 2.2, 0.5),
            row(3, 0.0, 0.0, shown=False)]
    s = vc.summarize(rows, "REHEARSAL_chain_final_v1", "d")["presentation"]
    assert s["presented"] == 3 and s["present_failed"] == 1
    assert s["by_z_band_ok_n"] == {"-1..0": [1, 1], "1..2": [0, 1], "2..3": [1, 1]}
    assert s["by_abs_twist_band_ok_n"] == {"2-3": [0, 1], "<1": [2, 2]}
    assert s["by_tester_ok_n"] == {"TA": [1, 1], "TB": [0, 1], "TC": [1, 1]}
    old = [{k: v for k, v in r.items() if k not in ("true_mm", "twist_deg")} for r in rows]
    assert "no bands" in vc.summarize(old, "x", "d")["presentation"]["note"]


def test_the_real_set_runs_in_the_ledgers_order_with_the_locked_checkpoints(tmp_path):
    import evaluate_chain_v44 as cli

    from polypanda.evaluation import v44_ledger as vl
    runs, cps = tmp_path / "runs", {}
    for skill in ("place_v2", "unload_v2"):
        for s in vl.SEEDS:
            d = runs / vl.seed_run(skill, 1, s)
            d.mkdir(parents=True)
            for f in vl.CHECKPOINT_FILES:
                (d / f).write_bytes(f"{d.name}/{f}".encode())
        cps[skill] = vl.lock_checkpoints(runs, skill, 1)
    ev = [{"kind": "bias", "verdict": "PASS"}, {"kind": "drawn", "verdict": None, "ref": "x"}]
    for skill in ("place_v2", "unload_v2"):
        ev += [{"kind": "pilot", "skill": skill, "round": 1, "verdict": "GO"},
               {"kind": "lock", "skill": skill, "round": 1, "verdict": "LOCK",
                "checkpoints": cps[skill]}]
    led = tmp_path / "ledger.jsonl"
    led.write_text("".join(json.dumps(e) + "\n" for e in ev))
    a = argparse.Namespace(ledger=str(led), seed=2,
                           unload=f"run:{runs}/cell_unload_v2_r1_seed2@final",
                           place=f"run:{runs}/cell_place_v2_r1_seed2@final")
    assert any("the skills' one-shots" in b for b in cli.ledger_problems(a))
    with open(led, "a") as f:
        for k in ("unload_oneshot", "place_oneshot"):
            f.write(json.dumps({"kind": k, "verdict": "READ"}) + "\n")
    assert cli.ledger_problems(a) == []
    assert cli.ledger_problems(argparse.Namespace(**{**vars(a), "unload": "script",
                                                     "place": "script", "seed": None})) == []
    bad = cli.ledger_problems(argparse.Namespace(**{**vars(a), "seed": 1}))
    assert any("unload_v2's locked checkpoint" in b and "not the locked run" in b for b in bad)
    (runs / "cell_place_v2_r1_seed2" / "final_vecnormalize.pkl").write_bytes(b"x")
    assert any("place_v2's locked checkpoint" in b for b in cli.ledger_problems(a))
