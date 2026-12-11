"""Round 3's post-processing (docs/v4_2_r3_post.md): the variant-B pilot gate reader
(scripts/r3_pilot_gate.py) on fixture JSONs, and the combined lock-rule draft
(scripts/r3_lock_verdict.py) on round 2's real dev reads and judgements (it must read NO LOCK)
and on synthetic cases. No simulation; nothing is evaluated."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "r3_post"
PLACE_GAP = ROOT / "results" / "v4" / "v42_cell" / "place_gap"
R2_LOGS = Path.home() / "scratch" / "logs" / "v42_unload_r2"


@pytest.fixture(scope="module")
def pg():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        m = importlib.import_module("r3_pilot_gate")
        m.use("b")                   # these tests are written on pilot 1's names
        yield m
    finally:
        sys.path.remove(str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def lv():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("r3_lock_verdict")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


# --- the pilot gate -------------------------------------------------------------------------
NAME = "cell_unload_r3b_pilot_seed0"
CHAIN_DONE = f"""r3b pilot start 2026-12-10 15:31:59 git f611456
{NAME} train start 2026-12-10 15:31:59
{NAME} train ended 2026-12-10 21:10:00 exit 0
r3b pilot probe B exit 0 2026-12-10 21:11:00
r3b pilot probe A exit 0 2026-12-10 21:14:00
R3B PILOT DONE 2026-12-10 21:14:00
"""


def _probe(n, seed0, tester, fails=0, z=2.0, xb=0.2, spike=False, ci_hi=-1.4, med=-1.5):
    P = [{"i": k, "success": k >= fails, "tester": tester or "TA", "time_s": 4.4,
          "peak_force": 55.0 if (spike and k == n - 1) else 20.0} for k in range(n)]
    S = [{"i": k, "success": True, "tester": tester or "TA", "time_s": 5.9, "peak_force": 15.0}
         for k in range(n)]
    summ = {"spec": f"/home/fwdev/projects/polypanda/runs/{NAME}@final", "n": n,
            "tester": tester, "seed0": seed0,
            "policy": {"tilt_in_hand_deg_p50_p90_max": [0.5, 0.7, 1.0],
                       "grip_refused_moving_episodes": n},
            "script": {"tilt_in_hand_deg_p50_p90_max": [0.2, 0.7, 0.8],
                       "grip_refused_moving_episodes": 0},
            "paired": {"U1": {"mcnemar_exact_p": 1.0},
                       "U2_time": {"all": {"n": n - fails, "median_s": med,
                                           "ci95_s": [med - 0.05, ci_hi]}},
                       "U3_nest_force_p90": {"policy": 25.0, "script": 21.0, "met": False}},
            "in_hand_at_handoff": {
                "policy": {"along_fingers_z_mm": {"median_signed": z, "over_3mm": 0,
                                                  "abs_p50_p90_max": [abs(z), 4.0, 5.0]},
                           "along_pads_x_mm": {"median_signed": -0.3, "over_3mm": 0,
                                               "abs_p50_p90_max": [0.7, 1.6, 2.3]}},
                "script": {"along_fingers_z_mm": {"median_signed": -1.3, "over_3mm": 0,
                                                  "abs_p50_p90_max": [1.3, 1.7, 2.3]}}},
            "cell_belief_at_grip": {"policy": {"n": n - fails, "x_median_signed": xb,
                                               "x_abs_p50_p90_max": [abs(xb), 0.6, 0.9]},
                                    "script": {"n": n, "x_abs_p50_p90_max": [0.02, 0.06, 0.1]}}}
    return {"what": "fixture", "git": "f611456", "summary": summ, "policy_rows": P,
            "script_rows": S}


def _write_pilot(tmp: Path, chain=CHAIN_DONE, A=None, B=None, vals=None) -> tuple[Path, Path]:
    logs, run = tmp / "logs", tmp / "run"
    (run / "eval").mkdir(parents=True)
    logs.mkdir()
    (logs / "chain.log").write_text(chain)
    for k, p in (("A", A if A is not None else _probe(100, 730000, None)),
                 ("B", B if B is not None else _probe(30, 740000, "TB"))):
        if p != "absent":
            (logs / f"r3b_pilot_probe_{k}.json").write_text(json.dumps(p))
    vals = vals if vals is not None else [(3_800_000, 55, 1), (3_900_000, 58, 0),
                                          (4_000_000, 60, 0)]
    (run / "eval" / "cells.jsonl").write_text("".join(
        json.dumps({"timesteps": t, "n": 60, "success": s, "damage_episodes": d}) + "\n"
        for t, s, d in vals))
    (run / "curriculum.jsonl").write_text(
        json.dumps({"timesteps": 100_000, "high_m": 0.005}) + "\n"
        + json.dumps({"timesteps": 790_000, "high_m": 0.3}) + "\n")
    return logs, run


def test_gate_go_at_every_bar(pg, tmp_path):
    """Every item exactly at its bar: 58/60, 29/30, 99/100, -0.5 s, |z| 3.0 mm, |x_b| 0.5 mm."""
    A = _probe(100, 730000, None, fails=1, z=3.0, xb=0.5, med=-0.5, ci_hi=-0.001)
    B = _probe(30, 740000, "TB", fails=1, z=-3.0, xb=-0.5)
    logs, run = _write_pilot(tmp_path, A=A, B=B)
    res = pg.read_all(logs, run)
    assert res["verdict"] == "GO", res["failed"]
    assert res["read_not_gated"]["curriculum_carry_start_at_steps"] == 790_000


@pytest.mark.parametrize("change, failed", [
    (dict(B=dict(xb=0.51)), "6_belief_x_pads"),
    (dict(A=dict(xb=-0.6)), "6_belief_x_pads"),
    (dict(A=dict(z=3.01)), "5_z_fingers"),
    (dict(B=dict(z=-4.7)), "5_z_fingers"),
    (dict(B=dict(fails=2)), "2_probe_B"),
    (dict(A=dict(fails=2)), "4a_probe_A_reliable"),
    (dict(B=dict(spike=True)), "3_no_spike"),
    (dict(A=dict(med=-0.4)), "4b_probe_A_faster"),
    (dict(A=dict(ci_hi=0.01)), "4b_probe_A_faster"),
    (dict(vals=[(3_900_000, 57, 0), (4_000_000, 60, 0)]), "1_validation"),
    (dict(vals=[(3_900_000, 60, 0), (4_000_000, 59, 1)]), "1_validation"),
    (dict(vals=[(3_800_000, 60, 0), (4_000_000, 60, 0)]), "1_validation"),
])
def test_gate_no_go_names_the_item(pg, tmp_path, change, failed):
    A = _probe(100, 730000, None, **change.get("A", {}))
    B = _probe(30, 740000, "TB", **change.get("B", {}))
    logs, run = _write_pilot(tmp_path, A=A, B=B, vals=change.get("vals"))
    res = pg.read_all(logs, run)
    assert res["verdict"] == "NO-GO"
    assert res["failed"] == [failed]


def test_gate_missing_belief_field_is_not_met(pg, tmp_path):
    A = _probe(100, 730000, None)
    del A["summary"]["cell_belief_at_grip"]
    logs, run = _write_pilot(tmp_path, A=A)
    res = pg.read_all(logs, run)
    assert res["verdict"] == "NO-GO" and res["failed"] == ["6_belief_x_pads"]


def test_gate_wrong_probe_file_is_not_met(pg, tmp_path):
    B = _probe(30, 730000, None)                 # probe A's stream, not the drawer's
    logs, run = _write_pilot(tmp_path, B=B)
    res = pg.read_all(logs, run)
    assert res["verdict"] == "NO-GO" and "0_probe_files" in res["failed"]


@pytest.mark.parametrize("chain, absent", [
    (CHAIN_DONE.replace("R3B PILOT DONE", "(not yet)"), None),
    (CHAIN_DONE.replace("probe A exit 0", "probe A exit 1"), None),
    (CHAIN_DONE.replace("exit 0\nr3b pilot probe B", "exit 137\nr3b pilot probe B"), None),
    (CHAIN_DONE, "A"),
])
def test_gate_pending(pg, tmp_path, chain, absent):
    kw = {absent: "absent"} if absent else {}
    logs, run = _write_pilot(tmp_path, chain=chain, **kw)
    res = pg.read_all(logs, run)
    assert res["verdict"] == "PENDING" and res["pending"]


def test_gate_main_alters_nothing(pg, tmp_path, monkeypatch, capsys):
    logs, run = _write_pilot(tmp_path)
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*")
              if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["r3_pilot_gate.py", "--pilot", "b", "--logs", str(logs),
                                      "--run", str(run)])
    assert pg.main() == 0
    assert "GO" in capsys.readouterr().out
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*")
             if p.is_file()}
    assert after == before


def test_gate_reads_round_2s_real_pilot2_probes(pg, tmp_path):
    """Round 2's pilot 2 probes (if on this machine) parse by the same field paths: items 2-4 as
    committed in docs/v4_2_unload_r2.md 5.4 (30/30; 0 spikes; 99/100, p 1.0; -1.50 s), item 5
    missed (+4.7 mm), item 6 not met (round 2's probe had no belief field)."""
    A, B = R2_LOGS / "pilot2_probe_A.json", R2_LOGS / "pilot2_probe_B.json"
    if not (A.exists() and B.exists()):
        pytest.skip("round 2's pilot 2 probes are not on this machine")
    probes = {"A": json.loads(A.read_text()), "B": json.loads(B.read_text())}
    state = pg.chain_state(CHAIN_DONE)
    res = pg.gate(state, probes, {3_900_000: {"n": 60, "success": 58, "damage_episodes": 0},
                                  4_000_000: {"n": 60, "success": 60, "damage_episodes": 0}})
    it = res["items"]
    assert it["2_probe_B"]["met"] and it["2_probe_B"]["value"] == "30/30"
    assert it["3_no_spike"]["met"]
    assert it["4a_probe_A_reliable"]["met"] and it["4a_probe_A_reliable"]["value"]["mcnemar_p"] == 1
    assert it["4b_probe_A_faster"]["met"] and it["4b_probe_A_faster"]["value"]["median_s"] == -1.5
    assert not it["5_z_fingers"]["met"] and it["5_z_fingers"]["value"]["A"] == 4.71
    assert not it["6_belief_x_pads"]["met"]
    assert res["verdict"] == "NO-GO"


R3_LOGS = Path.home() / "scratch" / "logs" / "v42_unload_r3"
P1_RUN = Path.home() / "projects" / "polypanda" / "runs" / "cell_unload_r3b_pilot_seed0"


def test_gate_pilot_1s_reading_is_reproducible(pg):
    """Pilot 1 (2026-12-11), if on this machine: NO-GO on items 5 and 6 only, with the values
    the coordinator read (|z| 3.58 / 3.14 mm, |x_b| 0.69 / 3.25 mm); the committed record
    results/v4/v42_r3_post/pilot1_gate.json is this reading."""
    if not (R3_LOGS / "r3b_pilot_probe_A.json").exists() or not P1_RUN.exists():
        pytest.skip("pilot 1's outputs are not on this machine")
    res = pg.read_all(R3_LOGS, P1_RUN)
    assert res["verdict"] == "NO-GO"
    assert res["failed"] == ["5_z_fingers", "6_belief_x_pads"]
    z, xb = res["items"]["5_z_fingers"]["value"], res["items"]["6_belief_x_pads"]["value"]
    assert (round(z["A"], 2), round(z["B"], 2)) == (3.58, 3.14)
    assert (round(xb["A"], 2), round(xb["B"], 2)) == (0.69, 3.25)
    rec = ROOT / "results" / "v4" / "v42_r3_post" / "pilot1_gate.json"
    if rec.exists():
        kept = json.loads(rec.read_text())
        assert kept["verdict"] == res["verdict"] and kept["items"] == json.loads(
            json.dumps(res["items"]))


def test_gate_pilot_2_reads_its_own_names(pg, tmp_path):
    """--pilot b2: the r3b2 run, chain lines and probe files; pilot 1's are not read for it."""
    try:
        pg.use("b2")
        n2 = "cell_unload_r3b2_pilot_seed0"
        assert pg.NAME == n2 and pg.PROBES["A"]["file"] == "r3b2_pilot_probe_A.json"
        chain2 = CHAIN_DONE.replace(NAME, n2).replace("r3b pilot", "r3b2 pilot").replace(
            "R3B PILOT DONE", "R3B2 PILOT DONE")
        A = _probe(100, 730000, None)
        B = _probe(30, 740000, "TB")
        for p in (A, B):
            p["summary"]["spec"] = p["summary"]["spec"].replace(NAME, n2)
        logs, run = _write_pilot(tmp_path, chain=chain2 + CHAIN_DONE, A="absent", B="absent")
        for k, p in (("A", A), ("B", B)):
            (logs / f"r3b2_pilot_probe_{k}.json").write_text(json.dumps(p))
        assert pg.read_all(logs, run)["verdict"] == "GO"
        (logs / "chain.log").write_text(CHAIN_DONE)          # pilot 1's lines only
        res = pg.read_all(logs, run)
        assert res["verdict"] == "PENDING" and not res["chain"]["started"]
        for p in (A, B):                                      # pilot 1's probe files are refused
            p["summary"]["spec"] = p["summary"]["spec"].replace(n2, NAME)
        (logs / "chain.log").write_text(chain2)
        (logs / "r3b2_pilot_probe_A.json").write_text(json.dumps(A))
        assert "0_probe_files" in pg.read_all(logs, run)["failed"]
    finally:
        pg.use("b")


# --- the combined verdict draft -----------------------------------------------------------
R2_JUDGES = [PLACE_GAP / f for f in ("judge_seeds01.json", "judge_C_seeds01.json",
                                     "judge_seed2.json", "judge_C_seed2.json")]


def _r2(lv):
    devs = {s: lv.read_dev(FIX / f"r2_dev_seed{s}.json", s, "cell_unload_r2_seed{s}")
            for s in (0, 1, 2)}
    judged, prob = lv.merge_judges(R2_JUDGES)
    return devs, judged, prob


def test_round_2_reads_no_lock(lv):
    """Round 2's real outputs: seed 1 misses U1 (192/200, McNemar 8/0, p 0.0078). Judged as on
    2026-12-10 (`decides` C) the replay fires under C for every seed (net losses 29, 97, 63);
    under the rule of 2026-12-11 (Cb) round 2 has no Cb judgement, and still reads NO LOCK."""
    devs, judged, prob = _r2(lv)
    assert not prob
    res = lv.verdict(devs, judged, None, prob, "C")
    assert res["reading"] == "NO LOCK" and res["decides"] == "C"
    assert res["part_a"] == {0: True, 1: False, 2: True}
    assert res["part_b_fires"] == {0: True, 1: True, 2: True}
    assert any("seed 1 misses U1" in f and "192/200" in f for f in res["fails"])
    assert [res["seeds"][s]["replay"]["C"]["net_loss"] for s in (0, 1, 2)] == [29, 97, 63]
    assert all(res["seeds"][s]["replay"][m] is not None for s in (0, 1, 2) for m in "EIC")
    res = lv.verdict(devs, judged, None, prob)
    assert res["decides"] == "Cb" and res["reading"] == "NO LOCK"
    assert res["fails"] == [f for f in res["fails"] if "misses U1" in f]
    assert "seed 0: no model-Cb judgement (seed0_Cb)" in res["gaps"]


def test_round_2_digest_check_on_the_real_files(lv):
    """With the full dev files (if on this machine), the committed replay runs are built from
    them: no digest problem for any seed under E, I or C (round 2 has no Cb runs)."""
    if not all((R2_LOGS / f"dev_seed{s}.json").exists() for s in (0, 1, 2)):
        pytest.skip("round 2's dev files are not on this machine")
    for s in (0, 1, 2):
        d = lv.read_dev(R2_LOGS / f"dev_seed{s}.json", s, "cell_unload_r2_seed{s}")
        fix = json.loads((FIX / f"r2_dev_seed{s}.json").read_text())
        assert d["sha256_16"] == fix["fixture_source_sha256_16"]
        got = lv.digest_problems(PLACE_GAP, s, d["sha256_16"])
        assert {m: got[m] for m in "EIC"} == {"E": [], "I": [], "C": []}
        assert got["Cb"] and all("missing" in x for x in got["Cb"])


R3 = "cell_unload_r3b2_seed{s}"


def _passing(lv, tmp: Path, cb_fires=(False,) * 3, c_fires=(False,) * 3, e_fires=False,
             u1=(True,) * 3):
    """Round 2's fixtures made into a synthetic round 3 (r3b2): renamed, U1 set, Cb, C and E
    set (Cb's entries are C's, relabelled)."""
    devs, judges = {}, {}
    for s in (0, 1, 2):
        d = json.loads((FIX / f"r2_dev_seed{s}.json").read_text())
        d["what"] = d["what"].replace(f"cell_unload_r2_seed{s}", R3.format(s=s))
        d["run"] = None
        d["summary"]["paired_with_script"]["U1"]["met"] = u1[s]
        p = tmp / f"dev_r3b2_seed{s}.json"
        p.write_text(json.dumps(d))
        devs[s] = p
    _, judged, _ = _r2(lv)
    for s in (0, 1, 2):
        for m, src, fires in (("E", "E", e_fires), ("I", "I", True), ("C", "C", c_fires[s]),
                              ("Cb", "C", cb_fires[s])):
            j = copy.deepcopy(judged[f"seed{s}_{src}"])
            j.pop("judge_file")
            j.update(fires=fires, T1=fires, T2=False)
            judges.setdefault(m, {})[f"seed{s}_{m}"] = j
    out = []
    for s in (0, 1, 2):
        for tag, ms in (("", ("E", "I")), ("_C", ("C",)), ("_Cb", ("Cb",))):
            f = tmp / f"judge{tag}_seed{s}.json"
            f.write_text(json.dumps({"rule": "docs/v4_2_cell.md section 10.3",
                                     "seeds": {f"seed{s}_{m}": judges[m][f"seed{s}_{m}"]
                                               for m in ms}}))
            out.append(f)
    return devs, out


def _runs_for(tmp: Path, devs: dict, bad=None):
    runs = tmp / "runs"
    runs.mkdir(exist_ok=True)
    for s, p in devs.items():
        dg = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for m in ("E", "I", "C", "Cb"):
            for actor in ("policy", "script"):
                (runs / f"{actor}_seed{s}_{m}.json").write_text(json.dumps(
                    {"actor": actor, "seed": s, "model": m,
                     "unload_digest": "0" * 16 if bad == (s, m, actor) else dg, "rows": []}))
    return runs


def _main(lv, monkeypatch, tmp, devs, judges, runs=None, extra=()):
    argv = ["r3_lock_verdict.py", "--dev", *[f"{s}={p}" for s, p in devs.items()],
            "--judge", *map(str, judges), "--out-md", str(tmp / "draft.md"),
            "--out-json", str(tmp / "draft.json"), *extra]
    argv += ["--runs", str(runs)] if runs else ["--no-digest-check"]
    monkeypatch.setattr(sys, "argv", argv)
    rc = lv.main()
    return rc, json.loads((tmp / "draft.json").read_text()), (tmp / "draft.md").read_text()


def test_synthetic_pass_reads_lock_as_a_draft(lv, tmp_path, monkeypatch):
    devs, judges = _passing(lv, tmp_path)
    runs = _runs_for(tmp_path, devs)
    rc, res, md = _main(lv, monkeypatch, tmp_path, devs, judges, runs)
    assert rc == 0 and res["reading"] == "LOCK", res["gaps"] + res["fails"]
    assert res["decides"] == "Cb" and "model Cb decides; E, I, C reported" in md
    assert "DRAFT (not a lock" in md and "The rule reads LOCK" in md
    assert res["draft"] == "for the user's approval; not a lock"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [*(p.name for p in devs.values()), *(p.name for p in judges), "runs", "draft.md",
         "draft.json"])


def test_e_i_and_c_firing_do_not_decide(lv, tmp_path, monkeypatch):
    devs, judges = _passing(lv, tmp_path, e_fires=True, c_fires=(True, True, True))
    rc, res, md = _main(lv, monkeypatch, tmp_path, devs, judges)
    assert rc == 0 and res["reading"] == "LOCK"
    assert "| 0 | E |" in md and "| 0 | C |" in md
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs, judges, extra=("--decides", "C"))
    assert rc == 1 and res["reading"] == "NO LOCK" and res["decides"] == "C"


def test_one_seed_firing_under_cb_or_missing_u1_is_no_lock(lv, tmp_path, monkeypatch):
    devs, judges = _passing(lv, tmp_path, cb_fires=(False, False, True))
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs, judges)
    assert rc == 1 and res["reading"] == "NO LOCK"
    assert res["fails"] and "seed 2: the replay fires under model Cb" in res["fails"][0]
    devs, judges = _passing(lv, tmp_path, u1=(True, False, True))
    rc, res, md = _main(lv, monkeypatch, tmp_path, devs, judges)
    assert rc == 1 and res["reading"] == "NO LOCK" and "stays scripted for v4.2" in md


def test_missing_evidence_is_incomplete_unless_something_failed(lv, tmp_path, monkeypatch):
    devs, judges = _passing(lv, tmp_path)
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs,
                       [j for j in judges if j.name != "judge_Cb_seed2.json"])
    assert rc == 2 and res["reading"] == "INCOMPLETE"
    devs[1].unlink()
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs, judges)
    assert rc == 2 and res["reading"] == "INCOMPLETE" and "seed 1 dev: missing" in res["gaps"]
    devs, judges = _passing(lv, tmp_path, cb_fires=(True, False, False))
    devs[1].unlink()
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs, judges)
    assert rc == 1 and res["reading"] == "NO LOCK"


def test_a_cb_run_from_another_dev_file_blocks_the_lock(lv, tmp_path, monkeypatch):
    devs, judges = _passing(lv, tmp_path)
    runs = _runs_for(tmp_path, devs, bad=(1, "Cb", "script"))
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs, judges, runs)
    assert rc == 2 and res["reading"] == "INCOMPLETE"
    assert any("seed 1 model Cb runs" in g for g in res["gaps"])
    runs = _runs_for(tmp_path, devs, bad=(1, "C", "script"))   # a C run does not decide
    rc, res, _ = _main(lv, monkeypatch, tmp_path, devs, judges, runs)
    assert rc == 0 and res["reading"] == "LOCK"


def test_a_dev_read_of_another_run_or_set_is_refused(lv, tmp_path):
    d = json.loads((FIX / "r2_dev_seed0.json").read_text())
    p = tmp_path / "x.json"
    for what in ("cell_unload_r3b_seed1@final (deterministic) on unload_dev_v1, x",
                 "cell_unload_r3b_seed0@best (deterministic) on unload_dev_v1, x",
                 "cell_unload_r3b_seed0@final (deterministic) on unload_final_v1, x"):
        p.write_text(json.dumps({**d, "what": what}))
        assert lv.read_dev(p, 0, "cell_unload_r3b_seed{s}")["problems"]


def test_conflicting_judgements_are_a_gap(lv, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for f, fires in ((a, True), (b, False)):
        f.write_text(json.dumps({"rule": "docs/v4_2_cell.md section 10.3",
                                 "seeds": {"seed0_C": {"fires": fires}}}))
    _, prob = lv.merge_judges([a, b])
    assert prob and "seed0_C differs" in prob[0]


def test_the_replay_accepts_a_round_3_dev_header():
    """probes/place_gap_replay.unload_offsets' guard takes round 3's dev file's `what` (the run
    name has no unload_<set>_v<k>), and refuses a final set."""
    sys.path.insert(0, str(ROOT / "probes"))
    try:
        gap = importlib.import_module("place_gap_replay")
    finally:
        sys.path.remove(str(ROOT / "probes"))
    row = {"success": True, "in_hand_mm": [0.1, 0.0, 1.0]}
    what = ("cell_unload_r3b_seed0@final (deterministic) on unload_dev_v1, paired with the "
            "speed-matched script (/x/results/v4/v42_sets/unload_dev.json)")
    assert gap.unload_offsets({"what": what, "rows": [row]}).shape == (1, 3)
    with pytest.raises(ValueError):
        gap.unload_offsets({"what": what.replace("unload_dev_v1", "unload_final_v1"),
                            "rows": [row]})
