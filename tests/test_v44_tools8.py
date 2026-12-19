"""v4.4 tools8 (NOT pre-registered): the reporting tools brought in line with the drafted section
17's mechanical readings A1-A9 (draft, pending approval): the offset bands (A1), the net loss
(A2), U3 (A3), P3 (A4), time and force p90 and max (A5), PV2's four parts (A6), the seed regrep's
limits and the user's readings (A7), NOT PROVIDED for a missing cited source (A8), and the locked
place under Zo's three seeds (A9). No simulation; stand-in records in tmp dirs."""

from __future__ import annotations

import importlib
import json
import subprocess

import numpy as np
import pytest

from polypanda.evaluation import v44_report as vr
from polypanda.evaluation import v44_writeup as vw

t7 = importlib.import_module("test_v44_tools7")
place_rows, ev, replay, dump, unload_rows = (t7.place_rows, t7.ev, t7.replay, t7.dump,
                                             t7.unload_rows)
records = t7.records
regrep_repo = t7.regrep_repo


# --- A1: the offset bands ------------------------------------------------------------------------
def test_a1_bands_hold_their_lower_edge_and_not_their_upper():
    xs = [0.0, 0.999, 1.0, 2.0, 2.999, 3.0, 4.999, 5.0, -5.0, -1.0]
    rows = [{"i": i, "success": True, "unload_realized_mm": [x, 0.0, 0.0]}
            for i, x in enumerate(xs)]
    b = vr.by_offset_band(rows)
    assert b["x"]["abs"] == {"0-1": "2/2", "1-2": "2/2", "2-3": "2/2", "3-5": "2/2",
                             ">= 5": "2/2"}
    assert b["x"]["sign"] == {"< 0": "2/2", "0": "1/1", "> 0": "7/7"}
    assert b["z"]["abs"]["0-1"] == "10/10"           # z separately: all 0
    assert "lo <= |offset| < hi" in b["edges"]
    assert b["present_failed_n"] == 0


def test_a1_a_failed_presentation_is_counted_apart_never_in_a_band():
    rows = [{"i": 0, "success": True, "unload_realized_mm": [0.5, 0, 0.5]},
            # a presentation failure that still carried a realized place is not binned
            {"i": 1, "success": False, "stage": "present", "unload_realized_mm": [0.5, 0, 0.5]},
            {"i": 2, "success": False, "stage": "present", "unload_realized_mm": None}]
    b = vr.by_offset_band(rows)
    assert b["x"]["abs"]["0-1"] == "1/1" and b["z"]["abs"]["0-1"] == "1/1"
    assert b[vr.PRESENT_FAILED] == "0/2" and b["present_failed_n"] == 2
    assert sum(int(v.split("/")[1]) for v in b["x"]["sign"].values()) == 1


def test_a1_a2_the_replay_table_states_the_count_apart_and_the_net_loss_of_n():
    ref_p, ref_s = ev(place_rows(fail={1})), ev(place_rows())
    pol = replay(place_rows(fail={2}, present_fail={9, 10}), "Cb", 1, "policy")
    scr = replay(place_rows(present_fail={9, 10}), "Cb", 1, "script")
    t = vr.replay_table(pol, scr, ref_p, ref_s)
    assert t["present_failed"] == 2
    assert t["policy"]["by_offset_band"]["present_failed_n"] == 2
    # A2: the script's own net loss: it fails 9 and 10 (presentation) where it placed
    assert (t["script"]["lost"], t["script"]["won"], t["script"]["net_loss"]) == (2, 0, 2)
    assert t["script"]["of"] == t7.N and t["policy"]["net_loss"] == 3 - 1


def test_a1_the_writeup_lists_the_presentation_failures_beside_the_bands(records):
    pr, d = records / "pr", records / "rm"
    dump(pr / "dev_script.json", ev(place_rows()))
    dump(pr / "dev_seed0.json", ev(place_rows()))
    for who in ("policy", "script"):
        dump(d / f"replay_{who}_seed0_E.json", replay(place_rows(present_fail={4}), "E", 0, who))
    s = vr.replay_summary(d, pr, None, seeds=(0,), models=("E",))
    dump(records / "replays_e.json", {**s, "round": 1})
    m = json.loads((records / "manifest.json").read_text())
    m["replays"] = ["replays_e.json"]
    res = vw.collect(m, records)
    bands = res["sections"]["replays"]["tables"]["success_by_offset_band"]
    apart = [b for b in bands if b["band"].startswith(vr.PRESENT_FAILED)]
    assert [(b["actor"], b["ok_n"]) for b in apart] == [("policy", "0/1"), ("script", "0/1")]
    assert any("§17 A1 (draft, pending approval)" in n
               for n in res["sections"]["replays"]["notes"])


# --- A3: U3 --------------------------------------------------------------------------------------
def test_a3_u3_is_v42s_nest_force_p90_over_every_row_against_the_script():
    P = unload_rows(10, fail={3})
    S = [{**r, "peak_force": 2 * r["peak_force"]} for r in unload_rows(10)]
    u = vr.u3(P, S)
    pf = np.percentile([r["peak_force"] for r in P], 90)       # the failure included
    sf = np.percentile([r["peak_force"] for r in S], 90)
    assert u["nest_force_p90_n"] == round(float(pf), 2)
    assert u["script_nest_force_p90_n"] == round(float(sf), 2)
    assert u["below_script_pct"] == round(100 * (1 - pf / sf), 1)
    assert u["bar"] is None and "met" not in u and "speed-matched" in u["comparator"]
    with pytest.raises(ValueError, match="not the same episodes"):
        vr.u3(P, S[:-1])
    with pytest.raises(ValueError, match="without peak_force"):
        vr.u3([{**P[0], "peak_force": None}, *P[1:]], S)


def test_a3_u3_on_every_unload_dev_read_and_on_the_final(records):
    d = records
    dump(d / "uf" / "final_seed0.json", ev(unload_rows(8), "unload_final_v2",
                                           actor={"spec": "run:runs/u0@final"}))
    dump(d / "uf" / "final_script.json",
         ev([{**r, "peak_force": r["peak_force"] + 10} for r in unload_rows(8)],
            "unload_final_v2", actor={"script": "speed-matched"}))
    dump(d / "uf" / "spec.json", {"seeds": {"0": {"final": "final_seed0.json",
                                                  "final_script": "final_script.json"}}})
    dump(d / "uf" / "reading.json", {"gate": "unload-oneshot", "verdict": "READ",
                                     "seeds": {"0": {"U2_paired_time_reported": {"n": 8}}}})
    m = json.loads((d / "manifest.json").read_text())
    m["unload_oneshot"] = {"reading": "uf/reading.json", "spec": "uf/spec.json"}
    res = vw.collect(m, d)
    dev_u3 = res["sections"]["dev_reads"]["tables"]["U3"]
    assert [(r["read"], r["seed"], r["set"]) for r in dev_u3] == [("unload_v2_r1", 0,
                                                                   "unload_dev_v2")]
    assert dev_u3[0]["below_script_pct"] == 0.0 and dev_u3[0]["bar"] is None
    fin = res["sections"]["oneshots"]["tables"]["U3"]
    assert fin[0]["set"] == "unload_final_v2" and fin[0]["comparator_actor"] == "speed-matched"
    assert fin[0]["below_script_pct"] > 0
    assert any("§17 A3" in n for n in res["sections"]["oneshots"]["notes"])
    assert t7.no_verdict_outside_quotes(res) == []


# --- A4: P3 --------------------------------------------------------------------------------------
def tray_place_rows(n=10, force=lambda i: 10.0 + i, bin_force=99.0):
    rows = []
    for i in range(n):
        where = "fail_bin" if i % 5 == 4 else ("pass_tray" if i % 2 else "rework_tray")
        rows.append({"i": i, "success": i != 2, "failure": None if i != 2 else "not_seated",
                     "where": where, "time_s": 4.0 + i, "tester": "TA",
                     "peak_force": bin_force if where == "fail_bin" else force(i)})
    return rows


def test_a4_p3_is_the_tray_force_p90_over_the_tray_rows_against_both_comparators():
    P = tray_place_rows()
    S = tray_place_rows(force=lambda i: 20.0 + i)
    V = tray_place_rows(force=lambda i: 10.0 + i)
    p = vr.p3(P, S, V)
    trays = [r["peak_force"] for r in P if r["where"] != "fail_bin"]
    assert p["n_tray"] == 8 and 99.0 not in trays
    assert p["tray_force_p90_n"] == round(float(np.percentile(trays, 90)), 2)
    assert p["script_tray_force_p90_n"] > p["tray_force_p90_n"] > 0
    assert p["below_v42_pct"] == 0.0 and p["below_script_pct"] > 0
    assert p["bar"] is None and p["v42_comparator"].startswith("the v4.2 place's same seed")
    q = vr.p3(P, S)
    assert q["v42_comparator"].endswith("NOT PROVIDED") and q["v42_tray_force_p90_n"] is None
    with pytest.raises(ValueError, match="without `where`"):
        vr.p3([{k: v for k, v in r.items() if k != "where"} for r in P])
    with pytest.raises(ValueError, match="not the same episodes"):
        vr.p3(P, S[1:])


def test_a4_the_writeup_reads_p3_from_the_rows_of_place_final_v2(records):
    d = records
    for k, rows in (("final_seed0", tray_place_rows()),
                    ("final_script", tray_place_rows(force=lambda i: 20.0 + i)),
                    ("final_v42_seed0", tray_place_rows(force=lambda i: 30.0 + i))):
        dump(d / "pf" / f"{k}.json", ev(rows, "place_final_v2", actor={"spec": k}))
    dump(d / "pf" / "spec.json", {"seeds": {"0": {
        "final": "final_seed0.json", "final_script": "final_script.json",
        "final_v42": "final_v42_seed0.json"}}})
    dump(d / "pf" / "reading.json", {"gate": "place-oneshot", "verdict": "READ",
                                     "seeds": {"0": {"PV3_vs_script_reported": {"p": 1.0}}}})
    m = json.loads((d / "manifest.json").read_text())
    m["place_oneshot"] = {"reading": "pf/reading.json", "spec": "pf/spec.json"}
    res = vw.collect(m, d)
    p3 = res["sections"]["oneshots"]["tables"]["P3"]
    assert len(p3) == 1 and p3[0]["n_tray"] == 8
    assert p3[0]["final_v42_actor"] == "final_v42_seed0"
    assert p3[0]["below_script_pct"] > 0 and p3[0]["below_v42_pct"] > 0
    assert not [p for p in res["problems"] if p.startswith("P3")]


# --- A5: time and force p90 and max --------------------------------------------------------------
def test_a5_time_and_force_over_every_row_with_the_successes_beside():
    rows = tray_place_rows()
    m = vw.time_force(rows)
    assert m["time_s_all"]["n"] == 10 and m["time_s_successes"]["n"] == 9
    assert m["time_s_all"]["max"] == 13.0
    assert m["time_s_successes"]["p90"] == round(float(np.percentile(
        [r["time_s"] for r in rows if r["success"]], 90)), 3)
    assert m["force_n_all"]["max"] == 99.0                    # the bin's force, every row
    assert m["tray_force_n_tray_rows"]["n"] == 8 and m["tray_force_n_tray_rows"]["max"] < 99
    assert m["force_n_successes"]["n"] == 9
    u = vw.time_force(unload_rows(6, fail={1}))
    assert "tray_force_n_tray_rows" not in u and u["time_s_successes"]["n"] == 5


def test_a5_the_writeup_table_has_both_columns(records):
    res = vw.collect(json.loads((records / "manifest.json").read_text()), records)
    tf = res["sections"]["time_force"]
    row = next(r for r in tf["tables"]["p90_max"] if r["evaluation"].endswith("seed 0 dev")
               and r["set"] == "place_dev_v2")
    assert row["time_s_all"]["n"] == t7.N and row["time_s_successes"]["n"] == t7.N - 1
    assert row["force_n_successes"]["n"] == t7.N - 1
    assert "§17 A5 (draft, pending approval)" in tf["notes"][0]


# --- A6: PV2's four parts ------------------------------------------------------------------------
def test_a6_pv2_lists_all_four_parts_and_states_the_unverdicted_count():
    data = t7.offcentre_set()
    for ep in data["episodes"]:                     # every roll-out with a verdict this time
        oc = ep["offcentre"]
        if oc["part"] == "rollout" and oc["capture"] is None:
            oc["capture"] = {"success": True}
    off = ev(place_rows(8), data["name"], "dd")
    r = vr.pv2_by_capture(data, {"0": {"off": off}})      # no script: no McNemar, no crash
    assert list(r["parts"]) == list(vr.CAPTURE_PARTS)
    assert r["parts"]["rollout_no_verdict"] == 0 and "the number stated: 0" in r["parts_rule"]
    assert set(r["seeds"]["0"]) == set(vr.CAPTURE_PARTS)
    assert r["seeds"]["0"]["rollout_no_verdict"] == {"n": 0, "off": {
        "success": "0/0", "failures": 0, "failure_kinds": {}}}
    assert "v2_vs_script_same_belief" not in r["seeds"]["0"]["grid"]
    assert "whole set" in r["note"] and r["verdict"] is None


# --- A7: the seed regrep -------------------------------------------------------------------------
@pytest.fixture
def rg():
    return t7._script("v44_seed_regrep")


def test_a7_the_listing_states_its_limits_and_reads_nothing(rg, regrep_repo):
    repo, head = regrep_repo
    res = rg.regrep(repo, head, own=(*rg.OWN, r"^notes\.md$"), log=lambda *a: None)
    lim = " ".join(res["limits"])
    assert "literal base" in lim and "path patterns" in lim and "^notes\\.md$" in lim
    assert "200-219" in lim and "local branch" in lim
    assert res["own_patterns_added"] == [r"^notes\.md$"]
    assert res["include_shifts"] is False                    # B1 is the user's: default kept
    hits = [h for r in res["by_range"].values() for h in r["elsewhere"]]
    assert hits and all(h["reading"] is None and len(h["id"]) == 12 for h in hits)
    ids = {h["id"] for h in hits if h["path"] == "other.py"}
    assert len(ids) == 1                                     # one text, three branches: one id
    assert res["readings"] is None and res["verdict"] is None


def _listing(rg, regrep_repo, tmp_path):
    repo, head = regrep_repo
    out = tmp_path / "listing.json"
    assert rg.main(["--drawing", head, "--repo", str(repo), "--out", str(out)]) == 0
    return head, out, json.loads(out.read_text())


def test_a7_readings_are_recorded_with_no_default(rg, regrep_repo, tmp_path, capsys):
    head, lst, res = _listing(rg, regrep_repo, tmp_path)
    assert "limits (§17 A7" in capsys.readouterr().out
    hid = res["by_range"]["782150-782299"]["elsewhere"][0]["id"]
    rd = dump(tmp_path / "readings.json", {
        "drawing_commit": head[:12], "read_by": "the user",
        "hits": {hid: {"reading": "not a use", "note": "a probe's comment"}},
        "paths": {"notes.md": {"reading": "not a use"}}})
    out = tmp_path / "read.json"
    assert rg.main(["--record", str(lst), "--readings", rd, "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    r = got["readings"]
    assert r["counts"]["use"] == 0 and r["counts"]["not a use"] == 3 + 1
    assert r["counts"]["unread"] == 1 and r["complete"] is False      # 790123: no reading given
    pool = got["by_range"]["790000-799999"]["elsewhere"]
    assert [h["reading"] for h in pool] == [None]
    notes = got["by_range"]["20261290-20261299"]["elsewhere"][0]
    assert (notes["reading"], notes["reading_by"]) == ("not a use", "path")
    assert r["stops"] == [] and r["stop"] is None and got["verdict"] is None
    assert r["file"]["sha256"] == t7.vr.sha16(rd)
    assert json.loads(lst.read_text())["readings"] is None           # the listing is unchanged
    assert rg.main(["--record", str(lst), "--readings", rd, "--out", str(out)]) == 2   # once


def test_a7_a_hit_read_as_a_use_stops_the_drawing(rg, regrep_repo, tmp_path, capsys):
    head, lst, res = _listing(rg, regrep_repo, tmp_path)
    hid = res["by_range"]["790000-799999"]["elsewhere"][0]["id"]
    rd = dump(tmp_path / "readings.json", {"drawing_commit": head,
                                           "hits": {hid: {"reading": "use"}}})
    out = tmp_path / "read.json"
    capsys.readouterr()
    assert rg.main(["--record", str(lst), "--readings", rd, "--out", str(out)]) == rg.STOP_EXIT
    text = capsys.readouterr().out
    assert "STOP:" in text and "790123" in text and "until the user decides" in text
    r = json.loads(out.read_text())["readings"]                     # still recorded
    assert [(s["range"], s["number"]) for s in r["stops"]] == [("790000-799999", 790123)]


@pytest.mark.parametrize("bad", [
    {"hits": {"0" * 12: {"reading": "not a use"}}},                 # an id not in the listing
    {"paths": {"nope.py": {"reading": "not a use"}}},               # a path not in the listing
    {"paths": {"notes.md": {"reading": "probably fine"}}},          # not a reading
    {"paths": {"notes.md": "not a use"}},                           # not {"reading": ...}
    {"drawing_commit": "0000000", "paths": {}},                     # another drawing commit
])
def test_a7_bad_readings_are_refused_and_nothing_written(rg, regrep_repo, tmp_path, bad):
    head, lst, _ = _listing(rg, regrep_repo, tmp_path)
    rd = dump(tmp_path / "readings.json", {"drawing_commit": head, **bad})
    out = tmp_path / "read.json"
    assert rg.main(["--record", str(lst), "--readings", rd, "--out", str(out)]) == 2
    assert not out.exists()


def test_a7_the_cli_needs_a_drawing_or_a_record(rg, tmp_path):
    assert rg.main(["--out", str(tmp_path / "x.json")]) == 2
    assert rg.main(["--record", str(tmp_path / "l.json"), "--out", str(tmp_path / "y.json")]) == 2


# --- A8: the cited items -------------------------------------------------------------------------
def test_a8_a_missing_source_is_not_provided_and_none_is_only_stated(records):
    m = json.loads((records / "manifest.json").read_text())
    m["presentation_finding"] = [{"path": str(records / "no_such_dir")}]
    m["no_go_diagnoses"] = [{"none": "no pilot was NO-GO (every pilot reading GO)"}]
    m["pilot2"] = [{"doc": "docs/no_such_doc.md", "commit": "HEAD"}]
    m["r1_r2"] = [{"doc": "docs/v4_4_RUN_ORDER.md", "commit": "HEAD"},
                  {"path": "missing.md"}]
    res = vw.collect(m, records)
    S = res["sections"]
    assert S["presentation_finding"]["status"] == vw.NOT_PROVIDED
    assert S["presentation_finding"]["tables"]["not_provided"][0]["status"] == vw.NOT_PROVIDED
    assert S["pilot2"]["status"] == vw.NOT_PROVIDED
    assert {"presentation_finding", "pilot2"} <= set(res["not_provided"])
    assert S["no_go_diagnoses"]["status"] == vw.NONE_STATED
    assert S["no_go_diagnoses"]["tables"]["none_stated"][0]["none"].startswith("no pilot")
    assert "no_go_diagnoses" not in res["not_provided"] and res["none_stated"] == [
        "no_go_diagnoses"]
    # partly found: reported, the missing one NOT PROVIDED beside it and in the problems
    assert S["r1_r2"]["status"] == "reported"
    assert S["r1_r2"]["tables"]["not_provided"][0]["path"].endswith("missing.md")
    assert any(p.startswith("r1_r2: 1 cited source(s) not found") for p in res["problems"])
    assert any("§17 A8" in n for n in S["r1_r2"]["notes"])


def test_a8_a_placeholder_none_is_not_a_statement(records):
    m = json.loads((records / "manifest.json").read_text())
    m["no_go_diagnoses"] = [{"none": "<why there is none>"}]
    res = vw.collect(m, records)
    assert res["sections"]["no_go_diagnoses"]["status"] == vw.NOT_PROVIDED
    assert any("without its reason" in p for p in res["problems"])
    md = vw.markdown({**res, "manifest": {}})
    assert "Not provided" in md


# --- A9: the locked place under Zo ---------------------------------------------------------------
def test_a9_the_locked_place_under_zo_runs_all_three_seeds_by_default():
    rp = t7._script("run_place_v2_reported_probes")
    a = rp.parser().parse_args(["--run", "r", "--out-dir", "o"])
    assert a.locked_seeds == [0, 1, 2]
    names = [s["name"] for s in rp.plan("r", 1, a.locked_seeds)]
    assert [n for n in names if n.startswith("locked_zo")] == [
        "locked_zo_seed0", "locked_zo_seed1", "locked_zo_seed2"]
    lz = [s["args"] for s in rp.plan("r", 1, a.locked_seeds) if s["name"].startswith("locked")]
    assert not any("--stochastic" in x for x in lz)                 # deterministic
    note = rp.locked_zo_note(a.locked_seeds)
    assert note["as_defined"] is True and "§17 A9" in note["rule"]
    sub = rp.locked_zo_note([1])
    assert sub["as_defined"] is False and "not §17 A9" in sub["note"]


def test_the_section_17_items_are_cited_as_drafts():
    root = t7.ROOT
    for f, items in (("src/polypanda/evaluation/v44_report.py", ("A1", "A2", "A3", "A4", "A6")),
                     ("src/polypanda/evaluation/v44_writeup.py", ("A3", "A4", "A5", "A8")),
                     ("scripts/v44_seed_regrep.py", ("A7",)),
                     ("scripts/run_place_v2_reported_probes.py", ("A9",))):
        text = (root / f).read_text()
        for it in items:
            assert (f"§17 {it} (draft, pending approval)" in text
                    or f"S17.format('{it}')" in text), (f, it)
    assert subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True).returncode == 0
