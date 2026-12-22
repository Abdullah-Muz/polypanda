"""scripts/plot_v42_writeup.py's three pending figures (round 3's learning curves and dev read,
the cell's C1), on small fixtures written here: each refuses, naming its missing inputs, until
they are listed; each renders from them; --stage copies and lists them. No result is read."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "plot_v42_writeup.py"
PENDING = ("v4_2_unload_r3_learning", "v4_2_unload_r3_dev", "v4_2_cell_c1")


@pytest.fixture
def pw(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("plot_v42_writeup_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / mod.MANIFEST).parent.mkdir(parents=True)
    (tmp_path / mod.MANIFEST).write_text(json.dumps({"what": "test", "inputs": {}}, indent=2))
    return mod


def put(pw, rel: str, data: bytes | str | list | dict) -> None:
    if isinstance(data, list):
        data = "".join(json.dumps(r) + "\n" for r in data)
    if isinstance(data, dict):
        data = json.dumps(data)
    if isinstance(data, str):
        data = data.encode()
    path = pw.ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    m = json.loads((pw.ROOT / pw.MANIFEST).read_text())
    m["inputs"][rel] = {"sha256": hashlib.sha256(data).hexdigest(), "source": "test fixture"}
    (pw.ROOT / pw.MANIFEST).write_text(json.dumps(m, indent=2))


def validation(steps: int, final: int = 60, last: int | None = None) -> list[dict]:
    rows = []
    for t in range(100_000, (last or steps) + 1, 100_000):
        k = min(final, max(0, int(60 * (t - 500_000) / 1_000_000)))
        rows.append({"timesteps": t, "n": 60, "success": k, "damage_episodes": 0})
    return rows


def curriculum(steps: int, carry_at: int) -> list[dict]:
    rows = []
    for t in range(50_000, steps + 1, 50_000):
        rows.append({"timesteps": t, "high_m": 0.3 if t >= carry_at else 0.005 + 0.001 * t / 5e4})
    return rows


def put_round2(pw) -> None:
    for s in pw.SEEDS:
        put(pw, pw.UNLOAD_R2["validation"].format(s=s), validation(2_000_000))
        put(pw, pw.UNLOAD_R2["curriculum"].format(s=s), curriculum(2_000_000, 800_000))


def put_round3(pw, seeds: bool = True, pilot_last: int | None = None,
               pilot1_last: int | None = None) -> None:
    put(pw, pw.UNLOAD_R3["pilot1"]["validation"],
        validation(4_000_000, final=57, last=pilot1_last))
    put(pw, pw.UNLOAD_R3["pilot1"]["curriculum"], curriculum(4_000_000, 650_000))
    put(pw, pw.UNLOAD_R3["pilot"]["validation"], validation(4_000_000, last=pilot_last))
    put(pw, pw.UNLOAD_R3["pilot"]["curriculum"], curriculum(4_000_000, 700_000))
    if seeds:
        for s in pw.SEEDS:
            put(pw, pw.UNLOAD_R3["validation"].format(s=s), validation(4_000_000, final=58 + s))
            put(pw, pw.UNLOAD_R3["curriculum"].format(s=s),
                curriculum(4_000_000, 750_000 + 100_000 * s))


def dev(k: int, u1_met: bool = True, xb=(0.3, 0.9, 1.5), z=(2.0, 4.0, 6.0),
        belief: bool = True, script_k: int = 200) -> dict:
    summ = {
        "set": "unload_dev_v1", "n": 200,
        "paired_with_script": {
            "policy_success": f"{k}/200", "script_success": f"{script_k}/200",
            "U1": {"failures": 200 - k, "allowed_on_this_set": 2, "only_policy_failed": 200 - k,
                   "only_script_failed": 0, "mcnemar_exact_p": 0.5, "met": u1_met},
            "U2_time": {"all": {"n": k, "median_s": -1.5, "ci95_s": [-1.6, -1.4]},
                        "win_at": -0.5, "met": True},
            "U3_nest_force_p90": {"policy": 25.0, "script": 17.56, "policy_over_script": 1.424,
                                  "win_at": 0.8, "met": False},
            "dev_read": "win"},
        "in_hand_at_handoff": {
            "policy": {"n": k, "along_fingers_z_mm": {"median_signed": z[0],
                                                      "abs_p50_p90_max": list(z),
                                                      "over_3mm": 50}},
            "script": {"n": script_k, "along_fingers_z_mm": {
                "median_signed": -1.374, "abs_p50_p90_max": [1.374, 1.832, 2.706],
                "over_3mm": 0}}},
    }
    if belief:
        summ["cell_belief_at_grip"] = {
            "policy": {"n": k, "x_median_signed": 0.1, "x_abs_p50_p90_max": list(xb),
                       "x_over_0.5mm": 20},
            "script": {"n": script_k, "x_median_signed": -0.002,
                       "x_abs_p50_p90_max": [0.019, 0.063, 0.079], "x_over_0.5mm": 0}}
    return {"what": "cell_unload_r3b2_seedS@final (deterministic) on unload_dev_v1, paired",
            "git": "0000000", "summary": summ}


def cell_report(loo: list[str], learned: list[str], shifts=None, problems=(),
                pending=()) -> dict:
    shifts = shifts or list(range(2001, 2007))
    rep = {"integrity": {"problems": list(problems), "notes": []}, "C1": {}, "C2": {},
           "C3": {}, "C4": {}, "C5": {}, "pending": list(pending)}
    for s, v42 in enumerate((63.0, 59.5, 64.0)):
        k = f"seed{s}"
        rep["C1"][k] = {"shifts": shifts, "v42": v42, "fair": 60.0,
                        "change_pct": round(100 * (v42 / 60 - 1), 1), "met": v42 > 60,
                        "shifts_above": "4 of 6"}
        rep["C2"][k] = {"shifts": shifts, "v42": s, "fair": 1, "met": s <= 1}
        rep["C4"][k] = {"v41style": {"per_hour": 61.5}}
        rep["C5"][k] = {x: {"loo": {"per_hour": 60.5 + j}} for j, x in enumerate(loo)}
        rep["C3"][f"v42_{k}"] = {"learned_skills": {j: f"cell_{j}_seed{s}" for j in learned}}
    return rep


def numbers(pw, name: str) -> dict:
    assert (pw.ROOT / pw.FIGURES / f"{name}.png").stat().st_size > 10_000
    return json.loads((pw.ROOT / pw.DATA / f"{name}.json").read_text())


# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PENDING)
def test_each_pending_figure_refuses_naming_its_missing_inputs(pw, name):
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", name])
    msg = exc.value.code
    assert isinstance(msg, str) and "refused" in msg  # a message is a non-zero exit
    first = {"v4_2_unload_r3_learning": pw.UNLOAD_R3["pilot"]["validation"],
             "v4_2_unload_r3_dev": pw.UNLOAD_R3["dev"].format(s=0),
             "v4_2_cell_c1": pw.CELL_REPORT}[name]
    assert f"missing: {first}" in msg
    assert f"--stage {name}" in msg
    assert not (pw.ROOT / pw.FIGURES / f"{name}.png").exists()


def test_a_refusal_does_not_stop_the_other_figures(pw):
    put(pw, pw.CELL_REPORT, cell_report(["pick", "unload", "place"],
                                        ["pick", "insertion", "door", "unload", "place"]))
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_dev", "v4_2_cell_c1"])
    assert "1 figure(s) refused" in exc.value.code and "v4_2_unload_r3_dev" in exc.value.code
    assert numbers(pw, "v4_2_cell_c1")["cells"] == 16


def test_round3_learning_plots_the_pilot_and_seeds_with_round2_beside(pw):
    put_round2(pw)
    put_round3(pw)
    pw.main(["--only", "v4_2_unload_r3_learning"])
    d = numbers(pw, "v4_2_unload_r3_learning")
    assert list(d["round3"]) == ["pilot1", "pilot", "seed0", "seed1", "seed2"]
    assert list(d["round2"]) == ["seed0", "seed1", "seed2"]
    assert "pilots 1 and 2 and seeds 0-2" in d["what"]
    assert d["round3"]["pilot1"]["run"] == "cell_unload_r3b_pilot_seed0"
    assert d["round3"]["pilot1"]["success"][-1] == 57
    assert d["round3"]["pilot1"]["carry_start_at"] == 650_000
    assert d["round3"]["pilot"]["run"] == "cell_unload_r3b2_pilot_seed0"
    assert d["round3"]["seed1"]["run"] == "cell_unload_r3b2_seed1"
    assert d["round3"]["pilot"]["timesteps"][-1] == 4_000_000
    assert len(d["round3"]["seed2"]["success"]) == 40 and d["round3"]["seed2"]["success"][-1] == 60
    assert d["round3"]["pilot"]["carry_start_at"] == 700_000
    assert d["round3"]["seed1"]["carry_start_at"] == 850_000
    assert d["round2"]["seed0"]["carry_start_at"] == 800_000
    assert len(d["inputs"]) == 16 and all(v["sha256"] for v in d["inputs"].values())


@pytest.mark.parametrize("key, last", [("pilot", "pilot_last"), ("pilot1", "pilot1_last")])
def test_round3_learning_refuses_an_unfinished_run(pw, key, last):
    put_round2(pw)
    put_round3(pw, **{last: 1_500_000})
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_learning"])
    msg = exc.value.code
    assert f"round 3 {key} ({pw.UNLOAD_R3[key]['validation']}): 15 validations, the last at " \
        "1500000" in msg
    assert msg.count("validations, the last at") == 1  # only the unfinished run is named
    assert not (pw.ROOT / pw.FIGURES / "v4_2_unload_r3_learning.png").exists()


def test_round3_learning_needs_the_seeds_unless_pilot_only(pw):
    put_round2(pw)
    put_round3(pw, seeds=False)
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_learning"])
    assert f"missing: {pw.UNLOAD_R3['validation'].format(s=0)}" in exc.value.code
    assert "--r3-pilot-only" in exc.value.code
    pw.main(["--only", "v4_2_unload_r3_learning", "--r3-pilot-only"])
    d = numbers(pw, "v4_2_unload_r3_learning")
    assert list(d["round3"]) == ["pilot1", "pilot"] and "pilots 1 and 2 only" in d["what"]
    assert len(d["inputs"]) == 10


def test_round3_dev_reads_u1_with_wilson_the_time_and_the_handoff_offsets(pw):
    for s, (k, met) in enumerate(((199, True), (195, False), (200, True))):
        put(pw, pw.UNLOAD_R3["dev"].format(s=s), dev(k, met, xb=(0.3 + s, 0.9 + s, 2.0 + s)))
    pw.main(["--only", "v4_2_unload_r3_dev"])
    d = numbers(pw, "v4_2_unload_r3_dev")
    assert [d["seeds"][str(s)]["successes"] for s in pw.SEEDS] == [199, 195, 200]
    lo, hi = pw.wilson(195, 200)
    assert d["seeds"]["1"]["wilson95"] == [round(lo, 4), round(hi, 4)]
    assert d["seeds"]["2"]["xb_abs_p50_p90_max_mm"] == [2.3, 2.9, 4.0]
    assert d["seeds"]["0"]["z_abs_p50_p90_max_mm"] == [2.0, 4.0, 6.0]
    assert d["script"]["successes"] == 200 and d["script"]["xb_abs_p50_p90_max_mm"][0] == 0.019
    assert d["seeds"]["0"]["U2_median_s"] == -1.5 and d["seeds"]["0"]["U3_met"] is False
    assert d["lock_part_a_U1_every_seed"] is False
    assert d["centring_cost_free_band_mm"] == {"xb": 0.5, "z": 1.0}


def test_round3_dev_refuses_rows_without_the_belief_or_with_other_script_rows(pw):
    for s in pw.SEEDS:
        put(pw, pw.UNLOAD_R3["dev"].format(s=s), dev(199, belief=s != 1))
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_dev"])
    assert "dev_r3b2_seed1.json has no cell_belief_at_grip" in exc.value.code
    for s in pw.SEEDS:
        put(pw, pw.UNLOAD_R3["dev"].format(s=s), dev(199, script_k=200 - s))
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_dev"])
    assert "not paired with the same script rows" in exc.value.code


@pytest.mark.parametrize("loo, learned, cells", [
    (["pick", "unload", "place"], ["pick", "insertion", "door", "unload", "place"], 16),
    (["pick", "place"], ["pick", "insertion", "door", "place"], 13)])
def test_cell_c1_renders_whichever_way_the_unload_went(pw, loo, learned, cells):
    put(pw, pw.CELL_REPORT, cell_report(loo, learned))
    pw.main(["--only", "v4_2_cell_c1"])
    d = numbers(pw, "v4_2_cell_c1")
    assert d["cells"] == cells and d["leave_one_out"] == loo
    assert d["learned_in_v42"] == learned
    assert d["scripted_in_v42"] == [j for j in pw.JOBS if j not in learned]
    s0 = d["seeds"]["seed0"]
    assert list(s0["rates_per_hour"]) == ["fair", "v42", "v41style"] + [f"loo_{x}" for x in loo]
    assert s0["vs_fair_pct"]["v42"] == 5.0 and s0["C1"]["met"] is True
    assert d["seeds"]["seed1"]["C1"]["met"] is False and d["seeds"]["seed2"]["C2"]["met"] is False


def test_cell_c1_reads_the_learned_jobs_from_the_cells_definition(pw):
    """The learned door's jobs carry no skill record, so the report's `learned_skills` omits
    the door (seen on the e839518 development shifts); the figure reads C3's `learned` (the
    cell's definition) and the unrounded rates where the report gives them."""
    rep = cell_report(["pick", "place"], ["pick", "insertion", "place"])   # (no door record)
    for k in ("seed0", "seed1", "seed2"):
        rep["C3"][f"v42_{k}"]["learned"] = ["pick", "insertion", "door", "place"]
    rep["C1"]["seed0"] |= {"v42": 63.05, "v42_exact": 63.0468}
    put(pw, pw.CELL_REPORT, rep)
    pw.main(["--only", "v4_2_cell_c1"])
    d = numbers(pw, "v4_2_cell_c1")
    assert d["learned_in_v42"] == ["pick", "insertion", "door", "place"]
    assert d["scripted_in_v42"] == ["unload", "present"]
    assert d["seeds"]["seed0"]["rates_per_hour"]["v42"] == 63.0468


@pytest.mark.parametrize("kw, why", [
    ({"problems": ["fair: not run from a clean tree"]}, "integrity: fair: not run"),
    ({"pending": ["loo_place_seed2"]}, "cells pending: loo_place_seed2"),
    ({"shifts": [4]}, "not the final shifts 2001-2006")])
def test_cell_c1_refuses_a_report_that_is_not_the_complete_final_one(pw, kw, why):
    put(pw, pw.CELL_REPORT, cell_report(["pick", "place"], ["pick", "door"], **kw))
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_cell_c1"])
    assert why in exc.value.code
    assert not (pw.ROOT / pw.FIGURES / "v4_2_cell_c1.png").exists()


def test_cell_c1_refuses_a_pending_result(pw):
    rep = cell_report(["pick", "place"], ["pick", "door"])
    rep["C5"]["seed1"]["place"] = "PENDING"
    put(pw, pw.CELL_REPORT, rep)
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_cell_c1"])
    assert "seed1: a result is PENDING" in exc.value.code


def write_run(runs: Path, run: str, last: int) -> None:
    (runs / run / "eval").mkdir(parents=True)
    (runs / run / "eval" / "cells.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in validation(4_000_000, last=last)))
    (runs / run / "curriculum.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in curriculum(last, 700_000)))


def test_stage_lists_a_finished_runs_files_and_refuses_an_unfinished_one(pw, tmp_path):
    put_round2(pw)
    runs = tmp_path / "runs"
    write_run(runs, "cell_unload_r3b_pilot_seed0", last=4_000_000)  # pilot 1 finished
    write_run(runs, "cell_unload_r3b2_pilot_seed0", last=1_500_000)  # pilot 2 did not
    with pytest.raises(SystemExit) as exc:
        pw.main(["--stage", "v4_2_unload_r3_learning", "--runs", str(runs), "--r3-pilot-only"])
    assert "2 input(s) not staged" in exc.value.code
    assert f"{pw.UNLOAD_R3['pilot']['validation']}: not a finished run (15 validations" in \
        exc.value.code
    assert f"{pw.UNLOAD_R3['pilot']['curriculum']}: not a finished run (the curriculum's last " \
        "record at 1500000)" in exc.value.code
    listed = json.loads((pw.ROOT / pw.MANIFEST).read_text())["inputs"]
    assert pw.UNLOAD_R3["pilot"]["validation"] not in listed
    assert pw.UNLOAD_R3["pilot"]["curriculum"] not in listed
    assert pw.UNLOAD_R3["pilot1"]["validation"] in listed  # the finished pilot is staged
    assert pw.UNLOAD_R3["pilot1"]["curriculum"] in listed

    runs2 = tmp_path / "runs2"
    write_run(runs2, "cell_unload_r3b2_pilot_seed0", last=4_000_000)
    pw.main(["--stage", "v4_2_unload_r3_learning", "--runs", str(runs2), "--r3-pilot-only"])
    listed = json.loads((pw.ROOT / pw.MANIFEST).read_text())["inputs"]
    entry = listed[pw.UNLOAD_R3["pilot"]["validation"]]
    raw = runs2 / "cell_unload_r3b2_pilot_seed0" / "eval" / "cells.jsonl"
    assert entry["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert entry["source"].startswith(f"scratch only: {raw}")
    assert (pw.ROOT / pw.UNLOAD_R3["pilot"]["validation"]).read_bytes() == raw.read_bytes()
    pw.main(["--only", "v4_2_unload_r3_learning", "--r3-pilot-only"])
    d = numbers(pw, "v4_2_unload_r3_learning")
    assert list(d["round3"]) == ["pilot1", "pilot"] and d["round3"]["pilot"]["success"][-1] == 60


def test_stage_names_what_it_cannot_find(pw, tmp_path):
    with pytest.raises(SystemExit) as exc:
        pw.main(["--stage", "v4_2_cell_c1", "--runs", str(tmp_path / "none")])
    assert f"{pw.CELL_REPORT}: no file" in exc.value.code
    assert json.loads((pw.ROOT / pw.MANIFEST).read_text())["inputs"] == {}


def test_a_listed_input_that_changed_is_refused(pw):
    put(pw, pw.CELL_REPORT, cell_report(["pick", "place"], ["pick", "door"]))
    (pw.ROOT / pw.CELL_REPORT).write_text("{}")
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_cell_c1"])
    assert f"sha256 differs: {pw.CELL_REPORT}" in exc.value.code


def probe(z: list[float], xb: list[float], script_z: list[float], tester=None) -> dict:
    def rows(zs, xs):
        return [{"i": i, "success": True, "in_hand_mm": [0.1, 0.0, a],
                 "grip_belief_mm": [b, 0.0, a]}
                for i, (a, b) in enumerate(zip(zs, xs, strict=True))]

    def med(v):
        return round(sorted(abs(x) for x in v)[len(v) // 2], 3)  # odd n: the median
    sx = [0.01] * len(script_z)
    summ = {"spec": "/runs/cell_unload_r3b2_pilot_seed0@final", "n": len(z), "tester": tester,
            "seed0": 730000,
            "in_hand_at_handoff": {w: {"along_fingers_z_mm": {"abs_p50_p90_max": [med(v), 0, 0]}}
                                   for w, v in (("policy", z), ("script", script_z))},
            "cell_belief_at_grip": {w: {"x_abs_p50_p90_max": [med(v), 0, 0]}
                                    for w, v in (("policy", xb), ("script", sx))}}
    return {"git": "0000000", "summary": summ, "policy_rows": rows(z, xb),
            "script_rows": rows(script_z, sx)}


def put_handoffs(pw, gate_z_a: float = 3.5) -> None:
    sz = [-1.0, -1.2, -1.4]
    for key, (za, xa) in (("pilot1", ([3.0, -4.0, 4.0], [0.1, -0.7, 2.0])),
                          ("pilot", ([2.0, 3.5, -5.0], [-1.0, -2.0, 0.2]))):
        put(pw, pw.R3_PROBES[key]["A"], probe(za, xa, sz))
        put(pw, pw.R3_PROBES[key]["B"], probe([1.0, -2.0, 0.5], [-3.0, -2.5, -2.9], sz, "TB"))
    put(pw, pw.R3_PILOT_GATE, {"verdict": "NO-GO", "items": {
        "5_z_fingers": {"met": False, "value": {"A": gate_z_a, "B": 1.0}},
        "6_belief_x_pads": {"met": False, "value": {"A": 1.0, "B": 2.9}}}})
    cell = {"all": {"k": 70, "n": 78}, "truth_mm_median": [0.0, 0.0, -1.17]}
    put(pw, pw.PLACE_TOLERANCE, {"results": {
        **{f"policy_seed{s}": {"C_x+0.0": cell, "C_z-2.0": cell} for s in pw.SEEDS},
        "script": {"I_x+0.0": cell, "I_z-2.0": cell}}})


def test_round3_handoffs_draws_the_gate_medians_from_the_probe_rows(pw):
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_handoffs"])
    assert f"missing: {pw.R3_PROBES['pilot1']['A']}" in exc.value.code
    put_handoffs(pw)
    pw.main(["--only", "v4_2_unload_r3_handoffs"])
    d = numbers(pw, "v4_2_unload_r3_handoffs")
    assert d["pilot2"]["A"]["z_abs_median_mm"] == 3.5 and d["pilot2"]["A"]["z_met"] is False
    assert d["pilot2"]["B"]["z_met"] is True and d["pilot1"]["A"]["xb_abs_median_mm"] == 0.7
    assert d["script"]["A"]["z_mm"] == [-1.0, -1.2, -1.4] and d["probes"]["B"]["tester"] == "TB"
    assert len(d["inputs"]) == 6


def test_round3_handoffs_refuses_a_gate_that_differs_from_the_rows(pw):
    put_handoffs(pw, gate_z_a=3.0)
    with pytest.raises(SystemExit) as exc:
        pw.main(["--only", "v4_2_unload_r3_handoffs"])
    assert "item 5_z_fingers" in exc.value.code
    assert not (pw.ROOT / pw.FIGURES / "v4_2_unload_r3_handoffs.png").exists()
