"""v4.4 unload v2 round 1's pilot gate (v44_gates.read_unload_pilot, section 4, revision 2) on
stand-in data: round 3's items 1-4 on the fresh v4.4 probe seeds, item 5 the presentation.
Nothing is simulated; every input is made up to sit on a rule's edge. Missing or malformed data
reads INCOMPLETE, never NO-GO."""

from __future__ import annotations

import copy
import json

import pytest

from polypanda.evaluation import unload_present as up
from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_seeds as vss
from polypanda.training import unload_v2_round as uv

RUN = "run:runs/cell_unload_v2_r1_pilot_seed0@final"
# the script arm as probes/ur2_pilot_reading.py --script-env records it: U1's comparator, B2's env
SCRIPT_ENV = {"config": "configs/cell_unload_r3b2.yaml", "sha256": uv.B2_SHA256[uv.B2_ENV][:16],
              "grip_high_m": 0.02}
TESTERS = ("TA", "TB", "TC")


def cells(ok39=60, ok40=60, dmg=0):
    out = [{"timesteps": t, "n": 60, "success": 60, "damage_episodes": 0}
           for t in range(100_000, 3_900_000, 100_000)]
    return out + [{"timesteps": 3_900_000, "n": 60, "success": ok39, "damage_episodes": dmg},
                  {"timesteps": 4_000_000, "n": 60, "success": ok40, "damage_episodes": 0}]


def probe(k, fail=(), script_fail=(), force=20.0, spike=(), med=-1.5, ci=(-1.6, -1.4)):
    w = g.UNLOAD_PROBES[k]
    P = [{"i": i, "success": i not in fail, "failure": "not_held" if i in fail else None,
          "time_s": 8.0, "grip_belief_mm": None if i in fail else [0.1, 0.0, 1.0],
          "peak_force": 55.0 if i in spike else force,
          "tester": w["tester"] or TESTERS[i % 3]} for i in range(w["n"])]
    S = [{"i": i, "success": i not in script_fail, "time_s": 9.5, "peak_force": 20.0}
         for i in range(w["n"])]
    return {"summary": {"spec": RUN.removeprefix("run:"), "n": w["n"], "seed0": w["seed0"],
                        "tester": w["tester"], "script_env": dict(SCRIPT_ENV),
                        "paired": {"U2_time": {"all": {"median_s": med, "ci95_s": list(ci),
                                                       "n": w["n"]}}}},
            "policy_rows": P, "script_rows": S}


def present(k, unload_fail=(), present_fail=(), kind="off_front", judge="render"):
    w = g.UNLOAD_PROBES[k]
    rows = []
    for i in range(w["n"]):
        r = {"i": i, "reset_seed": w["seed0"] + i, "present_seed": w["present0"] + i,
             "tester": w["tester"] or TESTERS[i % 3],
             "unload": {"success": i not in unload_fail,
                        "failure": "not_held" if i in unload_fail else None, "time_s": 8.0,
                        "grip_belief_mm": None if i in unload_fail else [0.1, 0.0, 1.0]}}
        if i not in unload_fail:
            r.update(true_mm=[0.1, 0.0, -0.5 + 0.01 * i], twist_deg=-0.5,
                     present={"success": i not in present_fail,
                              "failure": kind if i in present_fail else None})
        rows.append(r)
    eps = {"probe": k, **up.PILOT_PROBES[k]}
    return {"judge": judge, "episodes": eps,
            "arms": {"policy": {"unload": RUN, "rows": rows}}}


def read(**over):
    """The reader on stand-ins; a presentation not given is drawn from its probe's own unloads
    (the same hand-offs: a failed unload not presented)."""
    d = {"cells": cells(), "probe_a": probe("A"), "probe_b": probe("B")}
    d.update({k: v for k, v in over.items() if k in d})
    for k in ("A", "B"):
        key = f"present_{k.lower()}"
        if key in over:
            d[key] = over[key]
        elif d[f"probe_{k.lower()}"] is not None:
            fails = {r["i"] for r in d[f"probe_{k.lower()}"]["policy_rows"] if not r["success"]}
            d[key] = present(k, unload_fail=fails)
        else:
            d[key] = present(k)
    return g.read_unload_pilot(d["cells"], d["probe_a"], d["probe_b"], d["present_a"],
                               d["present_b"], over.get("g_sweep"))


def test_the_constants_are_section_4s_and_the_tools():
    for k, rng in (("A", vss.PROBE_A), ("B", vss.PROBE_B)):
        w, p = g.UNLOAD_PROBES[k], up.PILOT_PROBES[k]
        assert (w["seed0"], w["seed0"] + w["n"] - 1) == rng
        assert (w["n"], w["seed0"], w["tester"], w["present0"]) == (
            p["n"], p["seed0"], p["tester"], p["present0"])
        assert w["max_present_failed"] == p["max_failed"]
    assert (g.UNLOAD_PROBES["A"]["present0"],
            g.UNLOAD_PROBES["B"]["present0"] + 29) == vss.PILOT_PRESENT
    assert g.UNLOAD_PROBES["A"]["max_present_failed"] == 1
    assert g.UNLOAD_PROBES["B"]["max_present_failed"] == 0


def test_go_on_the_edges():
    r = read(cells=cells(58, 58), probe_a=probe("A", fail={3}, med=-0.5, ci=(-0.6, -0.01)),
             probe_b=probe("B", fail={4}),
             present_a=present("A", unload_fail={3}, present_fail={7}))
    assert r["verdict"] == "GO", r["problems"]
    assert r["items"]["5_presentation"]["value"]["A"] == {
        "presented": 99, "failed": 1, "max": 1, "failed_by_kind": {"off_front": 1},
        "failed_episodes": [7], "holds": True}
    assert set(r["items"]) == {"1_validation", "2_probe_B", "3_no_spike", "4_probe_A",
                               "5_presentation"}


@pytest.mark.parametrize("over, item", [
    (dict(cells=cells(57, 60)), "1_validation"),
    (dict(cells=cells(60, 60, dmg=1)), "1_validation"),
    (dict(probe_b=probe("B", fail={1, 2})), "2_probe_B"),
    (dict(probe_a=probe("A", spike={9})), "3_no_spike"),
    (dict(probe_a=probe("A", fail={1, 2})), "4_probe_A"),
    (dict(probe_a=probe("A", med=-0.4)), "4_probe_A"),
    (dict(probe_a=probe("A", ci=(-0.9, 0.0))), "4_probe_A"),
])
def test_each_of_items_1_to_4_misses(over, item):
    r = read(**over)
    assert r["verdict"] == "NO-GO" and r["failed"] == [item], (r["failed"], r["problems"])


def test_item_5_any_failure_kind_counts_off_front_included():
    for kind in ("off_front", "label_unseen", "dropped"):
        r = read(present_a=present("A", present_fail={1, 2}, kind=kind))
        assert r["verdict"] == "NO-GO" and r["failed"] == ["5_presentation"], kind
    r = read(present_b=present("B", present_fail={0}))
    assert r["verdict"] == "NO-GO" and r["failed"] == ["5_presentation"]
    assert r["items"]["5_presentation"]["value"]["B"]["failed_by_kind"] == {"off_front": 1}


def test_a_failed_unload_counts_only_in_items_1_to_4():
    # probe B's one failed unload: item 2 at 29/30 holds; it is not presented, so item 5 holds
    r = read(probe_b=probe("B", fail={4}), present_b=present("B", unload_fail={4}))
    assert r["verdict"] == "GO", r["problems"]
    assert r["items"]["5_presentation"]["value"]["B"]["presented"] == 29
    # a failed unload with a presentation record is still not counted: only successes are
    pb = present("B", unload_fail={4})
    pb["arms"]["policy"]["rows"][4]["present"] = {"success": False, "failure": "off_front"}
    r = read(probe_b=probe("B", fail={4}), present_b=pb)
    assert r["verdict"] == "GO" and r["items"]["5_presentation"]["value"]["B"]["failed"] == 0


@pytest.mark.parametrize("key", ["cells", "probe_a", "probe_b", "present_a", "present_b"])
def test_missing_data_is_incomplete_never_a_miss(key):
    r = read(**{key: None})
    assert r["verdict"] == "INCOMPLETE" and any("missing" in p for p in r["problems"])
    # even when what is there misses
    r = read(**{key: None}, **({"probe_b": probe("B", fail={1, 2})} if key != "probe_b" else
                              {"probe_a": probe("A", fail={1, 2})}))
    assert r["verdict"] == "INCOMPLETE"


def _mut(obj, fn):
    o = copy.deepcopy(obj)
    fn(o)
    return o


@pytest.mark.parametrize("over, why", [
    (dict(cells=cells()[:-1]), "4000000"),
    (dict(cells=[*cells()[:-1], {"timesteps": 4_000_000, "n": 50, "success": 50,
                                 "damage_episodes": 0}]), "4000000"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["summary"].update(seed0=730000))), "seed0"),
    (dict(probe_b=_mut(probe("B"), lambda p: p["summary"].update(seed0=740000))), "seed0"),
    (dict(probe_b=_mut(probe("B"), lambda p: p["summary"].update(tester=None))), "tester"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["summary"].update(
        spec="runs/cell_unload_r3b2_pilot_seed0@final"))), "spec"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["script_rows"].pop())), "pair"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["policy_rows"][0].update(peak_force=None))),
     "peak"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["summary"].pop("paired"))), "paired time"),
    (dict(present_a=present("A", judge="proxy")), "judge"),
    (dict(present_a=_mut(present("A"), lambda p: p["episodes"].update(present0=780400))),
     "episodes"),
    (dict(present_b=_mut(present("B"), lambda p: p["arms"]["policy"]["rows"][3].update(
        present_seed=780300))), "seed is not its own"),
    (dict(present_a=_mut(present("A"), lambda p: p["arms"]["policy"]["rows"][3].pop(
        "present"))), "not presented"),
    (dict(present_a=_mut(present("A"), lambda p: p["arms"]["policy"].update(
        unload="run:runs/cell_unload_r3b2_pilot_seed0@final"))), "unload"),
    (dict(present_a=present("A", unload_fail={5})), "differ"),   # not the probe's hand-offs
    # revision 3: the re-run must reproduce the probe's failure kind, time and grip belief too
    (dict(probe_a=probe("A", fail={4}), present_a=_mut(
        present("A", unload_fail={4}), lambda p: p["arms"]["policy"]["rows"][4]["unload"].update(
            failure="jammed"))), "on failure"),
    (dict(present_a=_mut(present("A"), lambda p: p["arms"]["policy"]["rows"][6]["unload"].update(
        time_s=8.002))), "on time_s"),
    (dict(present_b=_mut(present("B"), lambda p: p["arms"]["policy"]["rows"][2]["unload"].update(
        grip_belief_mm=[0.1, 0.0, 1.3]))), "on grip_belief_mm"),
    (dict(present_b=_mut(present("B"), lambda p: p["arms"]["policy"]["rows"][2]["unload"].pop(
        "grip_belief_mm"))), "on grip_belief_mm"),
    (dict(present_b=_mut(present("B"), lambda p: p["arms"]["policy"]["rows"].pop())), "rows"),
    # the final review of 2026-12-19 (B1): the script arm is U1's comparator, B2's env (+20 mm)
    (dict(probe_a=_mut(probe("A"), lambda p: p["summary"].pop("script_env"))),
     "no summary.script_env"),
    (dict(probe_b=_mut(probe("B"), lambda p: p["summary"].pop("script_env"))),
     "no summary.script_env"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["summary"]["script_env"].update(
        grip_high_m=-0.0015))), "grip_high"),
    (dict(probe_a=_mut(probe("A"), lambda p: p["summary"].update(script_env={
        "config": "runs/cell_unload_v2_r1_pilot_seed0/env_config.yaml (the run's own)",
        "sha256": None, "grip_high_m": 0.02}))), "not configs/cell_unload_r3b2.yaml"),
    (dict(probe_b=_mut(probe("B"), lambda p: p["summary"]["script_env"].update(
        sha256="0" * 16))), "not B2's"),
])
def test_malformed_data_is_incomplete(over, why):
    r = read(**over)
    assert r["verdict"] == "INCOMPLETE" and any(why in p for p in r["problems"]), r["problems"]


def test_reported_not_gating():
    sweep = {"reading": {"verdict": "G", "G_mm": 0.5, "sweep": []}}
    r = read(g_sweep=sweep)
    assert r["verdict"] == "GO"
    assert r["reported"]["g_sweep"]["G_mm"] == 0.5
    t = r["reported"]["realized_z_and_twist_by_tester"]
    assert set(t["A"]) == {"TA", "TB", "TC"} and set(t["B"]) == {"TB"}
    assert t["B"]["TB"]["n"] == 30 and t["B"]["TB"]["twist_median_deg"] == -0.5


def test_the_cli_reads_missing_files_as_incomplete(tmp_path):
    for k, v in (("probe_A.json", probe("A")), ("probe_B.json", probe("B")),
                 ("present_A.json", present("A"))):
        (tmp_path / k).write_text(json.dumps(v))
    (tmp_path / "cells.jsonl").write_text("\n".join(json.dumps(c) for c in cells()))
    spec = {"cells": "cells.jsonl", "probe_A": "probe_A.json", "probe_B": "probe_B.json",
            "present_A": "present_A.json", "present_B": "present_B.json"}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "reading.json"
    assert g.main(["unload-pilot", "--in", str(tmp_path / "spec.json"), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["verdict"] == "INCOMPLETE" and res["problems"] == ["present_B missing"]
    assert "MISSING" in res["inputs_sha256"].values()
    (tmp_path / "present_B.json").write_text(json.dumps(present("B")))
    out2 = tmp_path / "reading2.json"
    assert g.main(["unload-pilot", "--in", str(tmp_path / "spec.json"), "--out", str(out2)]) == 0
    assert json.loads(out2.read_text())["verdict"] == "GO"
