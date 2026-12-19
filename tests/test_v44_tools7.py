"""v4.4 tools7 (NOT pre-registered): the reporting tools of section 8 and section 11's regrep,
none of which makes a verdict: the replay table by model and offset band (v44_report, and its
runner scripts/run_place_v2_replay_models.py), PV2 split by the capture verdict, the seed regrep
at the drawing commit (scripts/v44_seed_regrep.py) and the write-up aggregator (v44_writeup).
No simulation; stand-in records in tmp dirs."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v44_gates as g
from polypanda.evaluation import v44_report as vr
from polypanda.evaluation import v44_writeup as vw

ROOT = Path(__file__).resolve().parents[1]
N = 312


def _script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def no_verdict_outside_quotes(obj, path=()) -> list:
    """Every `verdict` key that is not None, outside a reading quoted by the aggregator."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "quoted_from_gate_readings":
                continue
            if k == "verdict" and v is not None:
                out.append((*path, k))
            out += no_verdict_outside_quotes(v, (*path, k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += no_verdict_outside_quotes(v, (*path, i))
    return out


# --- stand-in records ----------------------------------------------------------------------------
def place_rows(n=N, fail=(), present_fail=(), off=lambda i: [(-1) ** i * (i % 7), 0.0, i % 9 - 2],
               t=3.0):
    rows = []
    for i in range(n):
        r = {"i": i, "success": i not in fail and i not in present_fail, "time_s": t + i % 3,
             "peak_force": 10.0 + i % 40, "realized_mm": off(i),
             "failure": None if i not in fail else "not_released", "stage": None}
        if i in present_fail:
            r.update(failure="present:off_front", stage="present", time_s=None,
                     peak_force=None, unload_realized_mm=None)
        else:
            r["unload_realized_mm"] = off(i)
        rows.append(r)
    return rows


def ev(rows, set_name="place_dev_v2", digest="d", **extra):
    return {"summary": {"set": set_name, "set_digest": digest}, "rows": rows, **extra}


def replay(rows, model, seed, actor, digest="u1"):
    return {**ev(rows), "model": model, "seed": seed, "actor_kind": actor,
            "unload_digest": digest}


def dump(p: Path, obj) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))
    return str(p)


# --- the offset band and the replay table --------------------------------------------------------
def test_offset_bands_are_v42s_section_13_4_bins_and_signs():
    rows = [{"i": 0, "success": True, "unload_realized_mm": [0.5, 0, -0.2]},
            {"i": 1, "success": False, "unload_realized_mm": [-1.0, 0, 2.0]},
            {"i": 2, "success": True, "unload_realized_mm": [3.0, 0, 7.5]},
            {"i": 3, "success": False, "unload_realized_mm": None}]
    b = vr.by_offset_band(rows)
    assert b["bands_mm"] == ["0-1", "1-2", "2-3", "3-5", ">= 5"]
    assert b["x"]["abs"] == {"0-1": "1/1", "1-2": "0/1", "2-3": "0/0", "3-5": "1/1",
                             ">= 5": "0/0"}
    assert b["z"]["abs"]["2-3"] == "0/1" and b["z"]["abs"][">= 5"] == "1/1"
    assert b["x"]["sign"] == {"< 0": "0/1", "0": "0/0", "> 0": "2/2"}
    assert b[vr.PRESENT_FAILED] == "0/1"


def test_replay_table_net_losses_and_no_decision():
    ref_p, ref_s = ev(place_rows(fail={1})), ev(place_rows())
    pol = replay(place_rows(fail={2, 3, 4}, present_fail={9}), "E", 0, "policy")
    scr = replay(place_rows(fail={5}, present_fail={9}), "E", 0, "script")
    t = vr.replay_table(pol, scr, ref_p, ref_s)
    # place v2: fails 2, 3, 4 and 9 (the presentation) where it placed; placed 1 where it failed
    assert (t["policy"]["lost"], t["policy"]["won"], t["policy"]["net_loss"]) == (4, 1, 3)
    assert (t["script"]["lost"], t["script"]["won"], t["script"]["net_loss"]) == (2, 0, 2)
    assert t["policy_vs_script"] == {"only_policy": 3, "only_script": 1,
                                     "mcnemar_p": round(g.mcnemar_exact(3, 1), 4)}
    assert t["present_failed"] == 1
    assert "T1" not in json.dumps(t) and "fires" not in json.dumps(t)
    assert t["policy"]["by_offset_band"][vr.PRESENT_FAILED] == "0/1"


def test_replay_summary_reads_every_model_and_lists_what_is_missing(tmp_path):
    pr, c2, d = tmp_path / "place_reads", tmp_path / "c2", tmp_path / "models"
    dump(pr / "dev_script.json", ev(place_rows()))
    dump(pr / "dev_seed0.json", ev(place_rows()))
    dump(c2 / "replay_policy_seed0.json", replay(place_rows(fail={1}), "C2", 0, "policy"))
    dump(c2 / "replay_script_seed0.json", replay(place_rows(), "C2", 0, "script"))
    for m in ("E", "I"):
        dump(d / f"replay_policy_seed0_{m}.json", replay(place_rows(), m, 0, "policy"))
        dump(d / f"replay_script_seed0_{m}.json", replay(place_rows(), m, 0, "script"))
    # a mismatched pair (another unload digest) is a problem, never read
    dump(d / "replay_policy_seed0_C.json", replay(place_rows(), "C", 0, "policy", "u2"))
    dump(d / "replay_script_seed0_C.json", replay(place_rows(), "C", 0, "script"))
    s = vr.replay_summary(d, pr, c2, seeds=(0,))
    assert s["verdict"] is None and s["reported"] == vr.REPORTED
    assert sorted(s["seeds"]["0"]) == ["C2", "E", "I"]
    assert s["seeds"]["0"]["C2"]["decides"] is True and s["seeds"]["0"]["E"]["decides"] is False
    assert "v44_gates unload-lock" in s["seeds"]["0"]["C2"]["decided_by"]
    assert s["seeds"]["0"]["C2"]["policy"]["net_loss"] == 1
    assert any("Cb" in m for m in s["missing"])
    assert any("other unload rows" in p for p in s["problems"])
    assert len(s["sources_sha256"]) == 2 + 2 + 6


def test_replay_summary_cli_writes_once(tmp_path):
    pr = tmp_path / "pr"
    dump(pr / "dev_script.json", ev(place_rows()))
    out = tmp_path / "s.json"
    assert vr.main(["replays", "--dir", str(tmp_path), "--place-reads", str(pr), "--out",
                    str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] is None
    assert vr.main(["replays", "--dir", str(tmp_path), "--place-reads", str(pr), "--out",
                    str(out)]) == 2


# --- the replay runner ---------------------------------------------------------------------------
@pytest.fixture
def rm():
    return _script("run_place_v2_replay_models")


def ns(tmp_path, **kw):
    d = dict(round=1, lock_reads=str(tmp_path / "ul"), place_reads=str(tmp_path / "pl"),
             models=["E", "I", "C", "Cb"], seeds=[0, 1, 2], out_dir=str(tmp_path / "out"),
             runs_dir=str(tmp_path / "runs"), ledger=str(tmp_path / "ledger.jsonl"), nice=19,
             resume=False, dry_run=False)
    d.update(kw)
    return argparse.Namespace(**d)


ST = {"place_v2": {"status": "locked", "checkpoints": {
    str(s): {"run": f"cell_place_v2_r2_seed{s}"} for s in (0, 1, 2)}}}


def test_the_runner_plans_the_four_reported_models_through_the_locked_place(rm, tmp_path):
    steps = rm.plan(tmp_path / "o", tmp_path / "ul", ST)
    assert len(steps) == 3 * 4 * 2
    first = steps[0]
    assert first["name"] == "replay_policy_seed0_E"
    a = first["args"]
    assert a[:2] == ["probes/place_v2_replay.py", "run"]
    assert a[a.index("--model") + 1] == "E" and a[a.index("--actor") + 1] == "policy"
    assert a[a.index("--place-run") + 1] == "run:runs/cell_place_v2_r2_seed0@final"
    assert a[a.index("--unload") + 1] == str(tmp_path / "ul" / "dev_seed0.json")
    assert a[a.index("--set") + 1] == "eval_sets/place_dev_v2.json"
    assert {s["args"][s["args"].index("--model") + 1] for s in steps} == {"E", "I", "C", "Cb"}
    assert not any("C2" in s["args"] for s in steps)


def test_the_runner_refuses_c2_and_an_unlocked_place(rm, tmp_path):
    st, bad = rm.preflight(ns(tmp_path, models=["C2", "E"]))
    assert any("reported models" in b for b in bad)
    assert any("place v2 is not locked" in b for b in bad)
    assert any("dev_seed0.json" in b for b in bad)


def test_the_runner_runs_each_once_then_writes_the_table(rm, tmp_path):
    a = ns(tmp_path, seeds=[0], models=["E", "Cb"])
    pr, ul = Path(a.place_reads), Path(a.lock_reads)
    dump(pr / "dev_script.json", ev(place_rows()))
    dump(pr / "dev_seed0.json", ev(place_rows()))
    dump(ul / "replay_policy_seed0.json", replay(place_rows(), "C2", 0, "policy"))
    dump(ul / "replay_script_seed0.json", replay(place_rows(), "C2", 0, "script"))
    ran = []

    def runner(cmd, log, env):
        ran.append(cmd)
        assert cmd[:3] == ["nice", "-n", "19"] and env["OMP_NUM_THREADS"] == "1"
        out = cmd[cmd.index("--out") + 1]
        m, who = cmd[cmd.index("--model") + 1], cmd[cmd.index("--actor") + 1]
        dump(Path(out), replay(place_rows(fail={3} if who == "policy" else ()), m, 0, who))
        return 0
    res = rm.run_all(a, ST, runner=runner, count=lambda: 0, sleep=lambda s: None)
    assert len(ran) == 4
    assert res["verdict"] is None and not res["missing"] and not res["problems"]
    assert sorted(res["seeds"]["0"]) == ["C2", "Cb", "E"]
    assert res["seeds"]["0"]["Cb"]["policy"]["net_loss"] == 1
    assert (Path(a.out_dir) / "summary.json").exists()
    st, bad = rm.preflight(a)
    assert any("written once" in b for b in bad)


# --- PV2 split by the capture verdict ------------------------------------------------------------
def offcentre_set(n=8):
    eps = []
    for i in range(n):
        if i < 6:
            cap = (None if i == 5 else {"success": i % 2 == 0,
                                        "failure": None if i % 2 == 0 else "off_front"})
            oc = {"part": "rollout", "rollout_i": i, "capture": cap}
        else:
            oc = {"part": "grid", "grid_k": i - 6, "cell_mm": [-6.0, -4.0]}
        eps.append({"i": i, "handoff": {"tester": "TA"}, "offcentre": oc})
    return {"name": "REHEARSAL_place_offcentre_final_v1", "set": "place_offcentre_final_v1",
            "digest": "dd", "episodes": eps}


def test_pv2_is_split_by_each_episodes_capture_verdict():
    data = offcentre_set()
    off = ev(place_rows(8, fail={1, 6}), data["name"], "dd")
    scr = ev(place_rows(8, fail={3}), data["name"], "dd")
    r = vr.pv2_by_capture(data, {"0": {"off": off, "off_script": scr}})
    assert r["verdict"] is None and r["reported"] == vr.REPORTED
    assert r["parts"] == {"rollout_captured": 3, "rollout_not_captured": 2,
                          "rollout_no_verdict": 1, "grid": 2}
    s = r["seeds"]["0"]
    assert s["rollout_not_captured"]["off"]["success"] == "1/2"
    assert s["rollout_not_captured"]["off_script"]["success"] == "1/2"
    assert s["rollout_not_captured"]["v2_vs_script_same_belief"]["only_v2"] == 1
    assert s["grid"]["off"]["failures"] == 1 and s["rollout_captured"]["off"]["failures"] == 0
    assert r["capture_verdicts"]["captured"] == 3 and r["capture_verdicts"]["no_verdict"] == 1
    assert r["capture_verdicts"]["not_captured_by_kind"] == {"off_front": 2}
    with pytest.raises(ValueError):
        vr.pv2_by_capture(data, {"0": {"off": ev(place_rows(8), data["name"], "other"),
                                       "off_script": scr}})


def test_pv2_capture_cli_checks_the_oneshot_readings_inputs(tmp_path):
    data = offcentre_set()
    sp = dump(tmp_path / "set.json", data)
    off = dump(tmp_path / "off0.json", ev(place_rows(8), data["name"], "dd"))
    scr = dump(tmp_path / "offs.json", ev(place_rows(8), data["name"], "dd"))
    spec = dump(tmp_path / "spec.json", {"seeds": {"0": {"off": "off0.json",
                                                         "off_script": "offs.json"}}})
    rd = dump(tmp_path / "reading.json", {"gate": "place-oneshot", "verdict": "READ",
                                          "inputs_sha256": {off: vr.sha16(off),
                                                            scr: "0" * 16}})
    out = tmp_path / "pv2.json"
    assert vr.main(["pv2-capture", "--set", sp, "--spec", spec, "--reading", rd, "--out",
                    str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["verdict"] is None
    assert any("not the place-oneshot reading's" in p for p in res["problems"])
    assert res["sources_sha256"][off] == vr.sha16(off)


def test_capture_verdicts_of_a_pool():
    hs = [{"pool_part": "rollout", "tester": "TB", "capture": {"success": True}},
          {"pool_part": "rollout", "tester": "TB", "capture": {"success": False,
                                                              "failure": "off_front"}},
          {"pool_part": "topup", "tester": "TA"}, {"pool_source": "scripted"}]
    c = vr.capture_verdicts(hs, "pool")
    assert (c["rolled_out"], c["captured"], c["not_captured"], c["no_verdict"]) == (2, 1, 1, 0)
    assert c["captured_by_tester"] == {"TB": "1/2"}


# --- the seed regrep -----------------------------------------------------------------------------
def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


@pytest.fixture
def regrep_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    (repo / "src").mkdir()
    (repo / "src" / "v44_seeds.py").write_text("BIAS = (780000, 780199)\nPOOL = 790_000\n")
    (repo / "other.py").write_text("x = 0.780001\ny = 1780000\nsha = 'a780000b'\n"
                                   "ok = 123\nseed = 782150  # a use?\n")
    (repo / "blob.bin").write_bytes(b"\0" + b"780000")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    _git(repo, "checkout", "-q", "-b", "v42-old")
    (repo / "notes.md").write_text("set seed 20261293, and 20261300 is not v4.4's.\n"
                                   "shift 4003 then.\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "two")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "checkout", "-q", "--detach")
    (repo / "draw.txt").write_text("drawn: 790123\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "drawing")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    return repo, head


def test_regrep_lists_hits_by_range_and_decides_nothing(regrep_repo):
    rg = _script("v44_seed_regrep")
    repo, head = regrep_repo
    res = rg.regrep(repo, head, log=lambda *a: None)
    assert res["verdict"] is None and res["reported"] == rg.REPORTED
    assert res["drawing_commit"] == head and res["n_refs"] == 3   # main, v42-old, the drawing
    assert res["n_binary_skipped"] == 1
    br = res["by_range"]
    bias = br["780000-780199"]
    assert set(bias["own_files"]) == {"src/v44_seeds.py"} and bias["n_elsewhere"] == 0
    probes = br["782150-782299"]
    assert {(h["path"], h["number"], h["line"]) for h in probes["elsewhere"]} == {
        ("other.py", 782150, 5)}
    assert {h["branch"] for h in probes["elsewhere"]} >= {"main", "v42-old"}
    assert probes["elsewhere"][0]["written_under"] == "seed"
    assert probes["elsewhere_by_path"]["other.py"] == {"hits": 3, "branches": 3,
                                                      "written_under": {"seed": 3}}
    sets = br["20261290-20261299"]
    assert [(h["path"], h["number"]) for h in sets["elsewhere"]] == [("notes.md", 20261293)]
    pool = br["790000-799999"]
    assert set(pool["own_files"]) == {"src/v44_seeds.py"}
    assert [h["number"] for h in pool["elsewhere"]] == [790123]
    assert "4001-4006" not in br
    with_shifts = rg.regrep(repo, head, include_shifts=True, log=lambda *a: None)
    assert [h["number"] for h in with_shifts["by_range"]["4001-4006"]["elsewhere"]] == [4003]
    assert "200-219" in res["not_grepped"]


def test_regrep_tokens():
    rg = _script("v44_seed_regrep")
    rs = rg.ranges()
    got = rg.hits_in(b"a 780_000 b\n0.782001 x782002 782003.5\n(782004).\n"
                     b'{"timesteps": 781020}\nsize = 782150\n', rs)
    assert [(ln, n) for ln, n, _, _ in got] == [(1, 780000), (3, 782004), (4, 781020),
                                                (5, 782150)]
    assert [k for *_, k in got] == ["a", None, "timesteps", "size"]
    assert any(r[2].startswith("v4.4 unassigned") for r in rs)
    assert all(r[0] >= 10_000 for r in rs)


def test_regrep_cli_writes_once_and_refuses_a_bad_commit(regrep_repo, tmp_path):
    rg = _script("v44_seed_regrep")
    repo, head = regrep_repo
    out = tmp_path / "r.json"
    assert rg.main(["--drawing", "nope", "--repo", str(repo), "--out", str(out)]) == 2
    assert rg.main(["--drawing", head, "--repo", str(repo), "--out", str(out),
                    "--own-pattern", r"^notes\.md$"]) == 0
    res = json.loads(out.read_text())
    assert res["by_range"]["20261290-20261299"]["own_files"] == {"notes.md": 1}
    assert rg.main(["--drawing", head, "--repo", str(repo), "--out", str(out)]) == 2


# --- the write-up aggregator ---------------------------------------------------------------------
def unload_rows(n=6, fail=(), pfail=()):
    rows = []
    for i in range(n):
        r = {"i": i, "success": i not in fail, "failure": "dropped" if i in fail else None,
             "time_s": 5.0 + i, "peak_force": 10.0 + i, "tester": "TA"}
        if r["success"]:
            r["present"] = {"success": i not in pfail,
                            "failure": "off_front" if i in pfail else None,
                            "realized_mm": [0.1 * i, 0.0, -0.5]}
        rows.append(r)
    return rows


@pytest.fixture
def records(tmp_path):
    d = tmp_path / "w"
    pl = d / "place_v2_r1"
    for k, rows, actor in (("dev_seed0", place_rows(fail={3}), {"spec": "run:runs/p0@final"}),
                           ("dev_script", place_rows(), {"script": "FAIR"}),
                           ("dev_v42_seed0", place_rows(fail={4, 5}),
                            {"kind": "v42", "model_sha256": "m" * 16,
                             "vecnormalize_sha256": "n" * 16, "v42_clamp": "x"}),
                           ("off_seed0", place_rows(fail={7}), {"spec": "run:runs/p0@final"}),
                           ("off_script", place_rows(), {"script": "FAIR"})):
        dump(pl / f"{k}.json", ev(rows, "place_offcentre_dev_v1" if k.startswith("off")
                                  else "place_dev_v2", actor=actor))
    dump(pl / "spec.json", {"seeds": {"0": {
        "dev": str(pl / "dev_seed0.json"), "dev_script": str(pl / "dev_script.json"),
        "dev_v42": str(pl / "dev_v42_seed0.json"), "off": str(pl / "off_seed0.json"),
        "off_script": str(pl / "off_script.json")}}})
    dump(pl / "reading.json", {"gate": "place-lock", "verdict": "NO_LOCK",
                               "prereg_commit": "a" * 40})
    ul = d / "unload_v2_r1"
    dump(ul / "dev_seed0.json", ev(unload_rows(fail={1}, pfail={2}), "unload_dev_v2"))
    dump(ul / "dev_script.json", ev(unload_rows(), "unload_dev_v2"))
    dump(ul / "spec.json", {"place_locked": True, "seeds": {"0": {
        "dev": "dev_seed0.json", "dev_script": "dev_script.json"}}})
    dump(ul / "reading.json", {"gate": "unload-lock", "verdict": "INCOMPLETE",
                               "prereg_commit": "b" * 40})
    dump(d / "bias.json", {"gate": "bias", "verdict": "PASS", "prereg_commit": "a" * 40,
                           "checks": [{"check": 0, "seed": 780000, "pass": True,
                                       "failing": [], "refused": []}]})
    dump(d / "pilot.json", {"gate": "pilot", "verdict": "GO", "round": 1,
                            "run": "cell_place_v2_r1_pilot_seed0",
                            "item1": {"holds": True, "flipped_bin": {"success": "24/24"}},
                            "item2_low_z": {"holds": True, "success": "97/100"}})
    chain = {"gate": "chain", "verdict": "READ", "counts_of_3": {"win": 0, "tie": 1, "miss": 0},
             "headline": None, "report": "0/3 win, 1/3 tie, 0/3 miss",
             "seeds": {"0": {"floor": {"failures": 4, "n": 1200},
                             "failures_by_stage": {"place": 3, "present": 1},
                             "scripted_chain": {"failures": 1,
                                                "failures_by_stage": {"present": 1}},
                             "mcnemar_vs_scripted_reported": {"only_learned": 4,
                                                              "only_scripted": 1, "p": 0.375},
                             "verdict": "tie"}}}
    dump(d / "chain.json", chain)
    dump(d / "chain_seed0.json", ev(unload_rows(4), "chain_final_v1"))
    dump(d / "chain_spec.json", {"seeds": {"0": {"chain": "chain_seed0.json"}}})
    dump(d / "probes.json", {"round": 1, "run": "x@final", "probes": {
        "corner": {"success": "48/50", "failures": {"not_released": 2},
                   "realized_by_sign": {"x": {"median_mm": -3.9}, "z": {"median_mm": -2.9}}},
        "locked_zo_seed0": {"success": "99/100", "failures": {}}}})
    dump(d / "tol.json", {"summary": {"shifts": {"none": {"ok_n": "60/60"},
                                                 "z+2": {"ok_n": "3/60"}}}})
    dump(d / "g.json", {"reading": {"verdict": "G", "G_mm": -2.0, "g_star_mm": 0.0,
                                    "sweep": [{"g_mm": 0.0, "ok": 100, "n": 100}]}})
    dump(d / "pool.json", {"handoffs": [{"pool_part": "rollout", "tester": "TA",
                                         "capture": {"success": True}}]})
    s = vr.replay_summary(d / "none", pl, None, seeds=(0,))
    dump(d / "replays.json", {**s, "round": 1})
    manifest = {"r1_r2": [{"doc": "docs/v4_4_RUN_ORDER.md", "commit": "HEAD"}],
                "presentation_finding": [{"path": str(d / "tol.json")}],
                "bias": "bias.json", "pilots": ["pilot.json"],
                "dev_reads": ["place_v2_r1", "unload_v2_r1"],
                "replays": ["replays.json"],
                "chain": {"reading": "chain.json", "spec": "chain_spec.json"},
                "reported_probes": ["probes.json"], "tolerance": "tol.json",
                "g_sweep": "g.json", "capture_verdicts": ["pool.json"]}
    dump(d / "manifest.json", manifest)
    return d


def test_the_writeup_collects_section_8_and_decides_nothing(records):
    res = vw.collect(json.loads((records / "manifest.json").read_text()), records)
    assert res["verdict"] is None and res["reported"] == vw.REPORTED
    assert no_verdict_outside_quotes(res) == []
    S = res["sections"]
    assert list(S) == [k for k, _, w in vw.ITEMS if k not in ("place_oneshot", "unload_oneshot")]
    for k in ("baseline", "stretch", "pv2_by_capture", "oneshots", "pilot2", "no_go_diagnoses"):
        assert S[k]["status"] == "NOT PROVIDED" and k in res["not_provided"]
    assert not res["problems"]
    dev = S["dev_reads"]["tables"]["dev_reads"]
    row = next(r for r in dev if r["input"] == "dev" and r["gate"] == "place-lock")
    assert row["success"] == "311/312" and row["failure_kinds"] == {"not_released": 1}
    assert S["v42_comparator"]["tables"]["rows"][0]["model_sha256"] == "m" * 16
    pres = S["unload_dev_presentations"]["tables"]
    assert len(pres["rows"]) == 6
    assert pres["counts"] == [{"read": "unload_v2_r1", "seed": 0, "unload_v2_presented": 5,
                               "unload_v2_presentation_failed": 1, "script_presented": 6,
                               "script_presentation_failed": 0}]
    assert S["misses_and_ties"]["tables"]["per_seed"] == [{"seed": 0, "chain_reading_says": "tie"}]
    q = S["misses_and_ties"]["quoted_from_gate_readings"]
    assert list(q.values())[0]["report"] == "0/3 win, 1/3 tie, 0/3 miss"
    assert S["chain"]["tables"]["failures_by_stage"][1]["arm"] == "scripted chain"
    real = S["realized"]["tables"]["by_sign"]
    assert {r["key"] for r in real} >= {"realized_mm", "present.realized_mm"}
    assert S["time_force"]["tables"]["p90_max"]
    assert S["r1_r2"]["tables"]["refs"][0]["found"] is True
    assert S["capture_verdicts"]["tables"]["capture_verdicts"][0]["captured"] == 1
    assert S["g_sweep"]["tables"]["sweep"][0]["ok"] == 100
    assert res["warning"] and res["readings_prereg_commits"] == ["a" * 40, "b" * 40]
    for v in res["sources"].values():
        assert len(v["sha256"]) == 16 and v["tracked"] is False


def test_the_writeup_cli_template_markdown_and_once(records, capsys):
    assert vw.main(["template"]) == 0
    t = json.loads(capsys.readouterr().out)
    assert set(vw.INPUT_KEYS) <= set(t) and t["_section8"]["replays"].startswith("every replay")
    out, md = records / "o.json", records / "o.md"
    args = ["collect", "--manifest", str(records / "manifest.json"), "--out", str(out),
            "--md", str(md)]
    assert vw.main(args) == 0
    res = json.loads(out.read_text())
    assert res["manifest"]["sha256"] == vr.sha16(records / "manifest.json")
    text = md.read_text()
    assert vw.REPORTED in text and "## the bias check" in text and "Not provided" in text
    assert vw.main(args) == 2


def test_the_writeup_reports_a_broken_input_without_inventing_it(records):
    m = json.loads((records / "manifest.json").read_text())
    m["bias"] = "no_such.json"
    m["extra"] = 1
    res = vw.collect(m, records)
    assert res["sections"]["bias"]["status"] == "NOT PROVIDED"
    assert any(p.startswith("bias: FileNotFoundError") for p in res["problems"])
    assert any("not in section 8's list" in p for p in res["problems"])
