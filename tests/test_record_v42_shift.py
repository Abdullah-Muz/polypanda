"""scripts/record_v42_shift.py: the seeds it refuses, release mode's refusals (fixture final
results and report in a throwaway git repository), the median shift's selection, the end card's
pooled numbers and texts, ffmpeg's early check, the overlays from a shift's record, the record
check, and the grabber's controller hook (no simulation, no rendering)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import record_v42_shift as rs  # noqa: E402

FINAL = [2001, 2002, 2003, 2004, 2005, 2006]
L, S = "v42_seed0", "fair"


@pytest.mark.parametrize("seed", [2001, 2006, 1001, 1, 100, 550999, 557000])
def test_refused_seeds(seed):
    assert rs.seed_problems(seed)


@pytest.mark.parametrize("seed", [4, 99, 551000, 556999])
def test_allowed_seeds(seed):
    assert rs.seed_problems(seed) == []


def test_final_seed_refused_outside_release_mode():
    assert "only in release mode" in rs.seed_problems(2003)[0]


@pytest.mark.parametrize("seed", FINAL)
def test_release_allows_final_seeds(seed):
    assert rs.seed_problems(seed, release=True) == []


@pytest.mark.parametrize("seed", [1001, 1006, 4, 99, 551000])
def test_release_refuses_other_seeds(seed):
    assert rs.seed_problems(seed, release=True)


# --- fixtures: two final results and their report -------------------------------------------------
# learned shift times chosen so the learned-minus-scripted order is 2004, 2006, 2003, 2002, 2001,
# 2005: the middle two are 2003 (3rd) and 2002 (4th)
L_SHIFT_S = {2001: 1500.0, 2002: 1550.0, 2003: 1600.0, 2004: 1700.0, 2005: 1450.0, 2006: 1650.0}
S_SHIFT_S = dict.fromkeys(FINAL, 2000.0)


def result_doc(cell, shift_s, commit="c0", n=30, judged=30, **top):
    shifts = [{"config": {"seed": s, "n": n},
               "kpis": {"sorted": judged, "shift_s": t, "modules": n, "not_tested": 0,
                        "modules_per_hour": round(judged / t * 3600.0, 1)}}
              for s, t in shift_s.items()]
    d = {"args": {"cell": cell, "seeds": list(shift_s), "n": n, "final_shift": True},
         "git": {"commit": commit, "dirty": False}, "env": {"MUJOCO_GL": "egl"},
         "cell": {"name": cell, "binding": True}, "binding": True,
         "visit_times": {"file": f"vt_{cell}.json", "sha256": f"sha_{cell}"},
         "summary": {"sorted": judged * len(shifts), "modules": n * len(shifts),
                     "not_tested": 0},
         "shifts": shifts}
    for k, v in top.items():
        d[k] = v
    return d


def pooled(shift_s, judged=30):           # v42_cell_report.throughput's per_hour, by hand
    return round(judged * len(shift_s) / sum(shift_s.values()) * 3600.0, 2)


def report_doc(**over):
    rep = {"integrity": {"problems": [], "notes": []}, "pending": [],
           "C1": {"seed0": {"shifts": FINAL, "v42": pooled(L_SHIFT_S), "fair": pooled(S_SHIFT_S),
                            "change_pct": 26.9, "met": True, "shifts_above": "6 of 6"}},
           "C2": {"seed0": {"shifts": FINAL, "v42": 1, "fair": 3, "met": True}},
           "C3": {L: {"judged": 180, "modules": 180, "not_tested": 0},
                  S: {"judged": 180, "modules": 180, "not_tested": 0}}}
    rep.update(over)
    return rep


LOCK = {L: {"file": "vt_l.json", "sha256": f"sha_{L}"}, S: {"file": "vt_s.json",
                                                            "sha256": f"sha_{S}"}}


def git(root, *a):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                           *a], capture_output=True, text=True, check=True).stdout.strip()


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.final = root / rs.FINAL_DIR
        self.final.mkdir(parents=True)
        git(root, "init", "-q")
        (root / "README").write_text("x\n")
        git(root, "add", "README")
        git(root, "commit", "-q", "-m", "base")
        self.base = git(root, "rev-parse", "HEAD")
        self.l = self.final / f"{L}_n30_seeds2001-2002-2003-2004-2005-2006.json"
        self.s = self.final / f"{S}_n30_seeds2001-2002-2003-2004-2005-2006.json"
        self.report = self.final / "report.json"
        self.write(self.l, result_doc(L, L_SHIFT_S, self.base))
        self.write(self.s, result_doc(S, S_SHIFT_S, self.base))
        self.write(self.report, report_doc())
        self.commit()

    def write(self, path: Path, doc: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1))

    def commit(self) -> None:
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "results")

    def check(self, refs=None, report=None, lock=None):
        refs = {L: self.l, S: self.s} if refs is None else refs
        return rs.release_check(self.root, refs, L, S, report or self.report,
                                LOCK if lock is None else lock)


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "repo")


def one(problems, text):
    hits = [p for p in problems if text in p]
    assert hits, f"no problem with {text!r} in {problems}"


def test_release_check_passes(repo):
    problems, ctx = repo.check()
    assert problems == []
    assert set(ctx["docs"]) == {L, S} and ctx["policy_seed"] == 0
    f = ctx["files"]
    assert f["learned_result"]["path"] == f"{rs.FINAL_DIR}/{repo.l.name}"
    assert f["learned_result"]["git_blob"] == git(repo.root, "rev-parse", f"HEAD:{rs.FINAL_DIR}/"
                                                  f"{repo.l.name}")
    assert f["final_report"]["path"] == rs.FINAL_REPORT and len(f["final_report"]["sha256"]) == 64
    assert f["scripted_result"]["result_commit"] == repo.base


def test_release_refuses_a_pane_without_reference(repo):
    problems, _ = repo.check(refs={L: repo.l})
    one(problems, "the scripted pane (fair) has no --reference")


def test_release_refuses_a_file_outside_the_final_results(repo):
    dev = repo.root / "results/v4/v42_cell/dev" / repo.s.name
    repo.write(dev, result_doc(S, S_SHIFT_S, repo.base))
    repo.commit()
    problems, _ = repo.check(refs={L: repo.l, S: dev})
    one(problems, f"is not under {rs.FINAL_DIR}/")


def test_release_refuses_a_file_outside_the_repository(repo, tmp_path):
    out = tmp_path / "elsewhere.json"
    out.write_text(repo.s.read_text())
    problems, _ = repo.check(refs={L: repo.l, S: out})
    one(problems, "is not inside the repository")


def test_release_refuses_an_untracked_file(repo):
    new = repo.final / "fair_copy.json"
    new.write_text(repo.s.read_text())
    problems, _ = repo.check(refs={L: repo.l, S: new})
    one(problems, "is not tracked by git at HEAD")


def test_release_refuses_a_changed_file(repo):
    d = json.loads(repo.s.read_text())
    d["wall_s"] = 1.0
    repo.write(repo.s, d)
    problems, _ = repo.check()
    one(problems, "differs from its committed copy")


def test_release_refuses_a_missing_file(repo):
    problems, _ = repo.check(refs={L: repo.l, S: repo.final / "nope.json"})
    one(problems, "does not exist")


@pytest.mark.parametrize("change, text", [
    (lambda d: d["args"].update(final_shift=False), "--final-shift"),
    (lambda d: d["git"].update(dirty=True), "clean tree"),
    (lambda d: d["git"].pop("commit"), "records no commit"),
    (lambda d: d.update(binding=False), "is not binding"),
    (lambda d: d["cell"].update(name="v42_seed1"), "is cell 'v42_seed1', not 'v42_seed0'"),
    (lambda d: d["shifts"].pop(), "not the final shifts"),
    (lambda d: [s["config"].update(seed=s["config"]["seed"] - 1990) for s in d["shifts"]],
     "not the final shifts"),
    (lambda d: d["shifts"][0]["config"].update(n=5), "modules per shift, not 30"),
])
def test_final_result_problems(change, text):
    d = result_doc(L, L_SHIFT_S)
    assert rs.final_result_problems(d, L) == []
    change(d)
    one(rs.final_result_problems(d, L), text)


def test_release_refuses_a_non_final_result_committed(repo):
    d = json.loads(repo.l.read_text())
    d["args"]["final_shift"] = False
    repo.write(repo.l, d)
    repo.commit()
    problems, _ = repo.check()
    one(problems, "--reference v42_seed0")
    one(problems, "--final-shift")


def test_release_refuses_the_wrong_cells_file(repo):
    problems, _ = repo.check(refs={L: repo.s, S: repo.s})
    one(problems, "is cell 'fair', not 'v42_seed0'")


def test_release_refuses_a_commit_not_in_history(repo):
    repo.write(repo.l, result_doc(L, L_SHIFT_S, "0" * 40))
    repo.write(repo.s, result_doc(S, S_SHIFT_S, "0" * 40))
    repo.commit()
    one(repo.check()[0], "is not an ancestor of HEAD")


def test_release_refuses_two_commits(repo):
    second = git(repo.root, "rev-parse", "HEAD")
    repo.write(repo.s, result_doc(S, S_SHIFT_S, second))
    repo.commit()
    one(repo.check()[0], "different commits")


def test_release_refuses_other_visit_times(repo):
    one(repo.check(lock={L: LOCK[L], S: {"sha256": "other"}})[0],
        "fair: the cell lock's visit times (sha256 other)")
    one(repo.check(lock={L: LOCK[L], S: None})[0], "fair: no visit times in the cell lock")


def test_release_refuses_an_untracked_report(repo):
    rep = repo.final / "report_new.json"
    rep.write_text(repo.report.read_text())
    one(repo.check(report=rep)[0], "--final-report: results/v4/v42_cell/final/report_new.json is"
                                   " not tracked")


def test_release_refuses_a_missing_report(repo):
    one(repo.check(report=repo.final / "none.json")[0], "--final-report")


@pytest.mark.parametrize("over, text", [
    ({"integrity": {"problems": ["fair: not run from a clean tree"]}}, "integrity problems"),
    ({"integrity": {}}, "no integrity section"),
    ({"pending": [L]}, "has v42_seed0 pending"),
    ({"C1": {"seed0": "PENDING"}, "C2": {"seed0": "PENDING"}}, "no C1/C2 result for seed0"),
])
def test_report_problems(over, text):
    docs = {L: result_doc(L, L_SHIFT_S), S: result_doc(S, S_SHIFT_S)}
    assert rs.report_problems(report_doc(), docs, L, S, 0) == []
    one(rs.report_problems(report_doc(**over), docs, L, S, 0), text)


def test_report_not_made_from_the_files():
    docs = {L: result_doc(L, L_SHIFT_S), S: result_doc(S, S_SHIFT_S)}
    rep = report_doc()
    rep["C1"]["seed0"]["v42"] += 0.01
    one(rs.report_problems(rep, docs, L, S, 0), "the report was not made from that file")
    rep = report_doc()
    rep["C3"][S]["judged"] = 179
    one(rs.report_problems(rep, docs, L, S, 0), "C3.fair judged/modules/not tested")
    rep = report_doc()
    rep["C1"]["seed0"]["shifts"] = FINAL[:5]
    one(rs.report_problems(rep, docs, L, S, 0), "C1.seed0 is over the shifts")


def test_release_refuses_a_report_of_other_results(repo):
    rep = report_doc()
    rep["C1"]["seed0"]["fair"] = 50.0
    repo.write(repo.report, rep)
    repo.commit()
    one(repo.check()[0], "the report was not made from that file")


# --- the selection --------------------------------------------------------------------------------
def test_median_shift_ties():
    ld, sd = result_doc(L, L_SHIFT_S), result_doc(S, S_SHIFT_S)
    picks = {t: rs.median_shift(ld, sd, t) for t in rs.MEDIAN_TIES}
    assert [r["seed"] for r in picks["lower"]["rows"]] == [2004, 2006, 2003, 2002, 2001, 2005]
    assert picks["lower"]["middle"] == [2003, 2002]
    assert picks["lower"]["seed"] == 2003            # the 3rd of six
    assert picks["upper"]["seed"] == 2002            # the 4th
    assert picks["lower-seed"]["seed"] == 2002       # the lower seed of the 3rd and 4th
    r = picks["lower"]["rows"][2]
    assert r["learned"] == 67.5 and r["scripted"] == 54.0 and r["rank"] == 3
    assert r["difference"] == pytest.approx(30 / 1600 * 3600 - 54.0)


def test_median_shift_needs_a_tie_rule_for_six():
    ld, sd = result_doc(L, L_SHIFT_S), result_doc(S, S_SHIFT_S)
    with pytest.raises(ValueError, match="no default"):
        rs.median_shift(ld, sd, None)


def test_median_shift_odd_and_equal_differences():
    five = {s: L_SHIFT_S[s] for s in FINAL[:5]}
    ld, sd = result_doc(L, five), result_doc(S, {s: 2000.0 for s in five})
    assert rs.median_shift(ld, sd, None)["seed"] == 2002     # 2004 2003 2002 2001 2005
    same = dict.fromkeys(FINAL, 1500.0)                       # every difference equal: by seed
    sel = rs.median_shift(result_doc(L, same), result_doc(S, S_SHIFT_S), "upper")
    assert [r["seed"] for r in sel["rows"]] == FINAL and sel["seed"] == 2004


def test_median_shift_orders_by_unrounded_rates():
    # equal KPIs once rounded to 0.1 /h, different unrounded: the unrounded difference orders
    ld = result_doc(L, {2001: 1600.0, 2002: 1600.4})
    sd = result_doc(S, {2001: 2000.0, 2002: 2000.0})
    rows = rs.median_shift(ld, sd, "lower")["rows"]
    assert rows[0]["learned"] == rows[1]["learned"] and [r["seed"] for r in rows] == [2002, 2001]


def test_median_shift_refuses_other_shifts():
    with pytest.raises(ValueError, match="other shifts"):
        rs.median_shift(result_doc(L, L_SHIFT_S), result_doc(S, {2001: 2000.0}), "lower")


# --- the end card, the texts ----------------------------------------------------------------------
def test_pooled_rows_are_the_reports_values():
    rep = report_doc()
    rows = rs.pooled_rows(rep, 0, L, S, rs.FINAL_REPORT)
    c1 = rep["C1"]["seed0"]
    assert rows[0]["cells"][0]["text"] == f"{c1['v42']}" and rows[0]["big"]
    assert rows[0]["cells"][1]["text"] == f"{c1['fair']}"
    assert rows[0]["cells"][0]["from"] == [f"{rs.FINAL_REPORT}#/C1/seed0/v42"]
    assert rows[1]["cells"][0]["text"] == "+26.9 %  (C1 MET)"
    assert rows[2]["cells"][0]["text"] == "6 of 6"
    assert rows[3]["cells"][0]["text"] == "1  (C2 MET)" and rows[3]["cells"][1]["text"] == "3"
    assert rows[4]["cells"][1]["text"] == "180 / 180"
    for r in rows:                      # every number has a source in the report
        for c in r["cells"]:
            assert bool(c["text"]) == bool(c["from"])
            assert all(p.startswith(f"{rs.FINAL_REPORT}#/C") for p in c["from"])


def test_sources_record(repo):
    _, ctx = repo.check()
    rows = rs.pooled_rows(ctx["report"], 0, L, S, ctx["files"]["final_report"]["path"])
    src = rs.sources_record(2003, {"seed": 2003}, ctx, rows, L, S, repo.root)
    assert src["head"] == git(repo.root, "rev-parse", "HEAD") and src["seed"] == 2003
    assert src["end_card"]["this_shift"]["learned"]["from"] == \
        f"{rs.FINAL_DIR}/{repo.l.name}#/shifts/2/kpis"
    assert src["files"]["final_report"]["git_blob"]
    assert src["end_card"]["pooled"][0]["learned"]["from"] == [f"{rs.FINAL_REPORT}#/C1/seed0/v42"]
    json.dumps(src)


def _tls():
    k = {"modules_per_hour": 67.5, "sorted": 30, "modules": 30, "shift_s": 1600.0,
         "sort_correct": 30, "not_tested": 0, "operator_interventions": 0,
         "failures_by_stage": {"insert": 2}}
    return [{"kpis": k}, {"kpis": k | {"modules_per_hour": 54.0, "shift_s": 2000.0}}]


def test_end_cards_draw():
    labels = ("learned cell (v42_seed0)", "scripted cell (fair, all scripted)")
    head = rs.heading(2003, 30, ("pick", "place"), True, True)
    card = rs.end_card(_tls(), labels, head, rs.pooled_rows(report_doc(), 0, L, S, "r.json"))
    assert card.shape == (rs.H, rs.W, 3) and card.dtype == np.uint8
    dev = rs.end_card(_tls(), labels, rs.heading(50, 8, ("pick",), False, False))
    assert dev.shape == (rs.H, rs.W, 3)


def test_headings():
    rel = rs.heading(2003, 30, ("pick",), release=True, all_referenced=True)
    assert rel["banner"].startswith("final shift 2003, one of six")
    assert "pooled" in rel["banner"] and "final result" in rel["banner"]
    assert not any("development" in str(v).lower() or "prototype" in str(v).lower()
                   for v in rel.values())
    assert "committed final result" in rel["card_sub"]
    assert "development shift 50" in rs.heading(50, 8, ("pick",), False, False)["banner"]
    assert rs.heading(551000, 8, ("pick",), False, False)["banner"].startswith("PROTOTYPE")
    assert "committed result" in rs.heading(50, 8, ("pick",), False, True)["card_sub"]


def _width(text, size, bold=False):
    from PIL import Image, ImageDraw
    b = ImageDraw.Draw(Image.new("RGB", (8, 8))).textbbox((0, 0), text, font=rs.font(size, bold))
    return b[2] - b[0]


def test_texts_fit():
    assert _width(rs.counter_line(99, 99, 99), rs.COUNTER_SIZE) <= rs.PW - 44
    for why in rs.ROUTINE:
        assert _width(rs.routine_label(why), 26, True) <= rs.PW - 48
    rep = report_doc()
    rep["C1"]["seed0"].update(change_pct=-12.3, met=False)
    rep["C2"]["seed0"].update(v42=12, met=False)
    for r in rs.pooled_rows(rep, 0, L, S, "r.json"):
        assert _width(r["label"], 32 if r["big"] else 28) <= 900 - 120 - 20
        for c in r["cells"]:
            assert _width(c["text"], 52 if r["big"] else 32, True) <= 1420 - 900 - 20


# --- ffmpeg ---------------------------------------------------------------------------------------
def _fake_ffmpeg(tmp_path, encoders="libx264", code=0):
    f = tmp_path / "ffmpeg"
    f.write_text(f"#!/bin/sh\necho ' V..... {encoders}  H.264'\nexit {code}\n")
    f.chmod(0o755)
    return str(f)


def test_ffmpeg_problems(tmp_path):
    assert rs.ffmpeg_problems(_fake_ffmpeg(tmp_path)) == []
    one(rs.ffmpeg_problems(None), "no ffmpeg found")
    one(rs.ffmpeg_problems(str(tmp_path / "missing")), "no such file")
    one(rs.ffmpeg_problems(_fake_ffmpeg(tmp_path, encoders="libvpx")), "no libx264")
    one(rs.ffmpeg_problems(_fake_ffmpeg(tmp_path, code=1)), "exited 1")
    plain = tmp_path / "plain"
    plain.write_text("x")
    plain.chmod(0o644)
    one(rs.ffmpeg_problems(str(plain)), "not executable")


# --- main's refusals (before anything is resolved or run) -----------------------------------------
def _main_error(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        rs.main(list(argv))
    assert e.value.code == 2
    return capsys.readouterr().err


def test_main_refuses_a_final_seed_outside_release(capsys, tmp_path):
    err = _main_error(capsys, "--seed", "2003", "--n", "30", "--ffmpeg", _fake_ffmpeg(tmp_path),
                      "--out", str(tmp_path / "x"))
    assert "only in release mode" in err


def test_main_refuses_a_missing_ffmpeg_first(capsys, tmp_path):
    err = _main_error(capsys, "--seed", "551000", "--ffmpeg", str(tmp_path / "none"),
                      "--out", str(tmp_path / "x"))
    assert "no such file" in err


@pytest.mark.parametrize("argv, text", [
    ([], "give --seed, or --select median"),
    (["--seed", "2003", "--select", "median"], "give --seed, or --select median"),
    (["--select", "median", "--median-tie", "lower"], "release mode only"),
    (["--release", "--select", "median"], "no default"),
    (["--seed", "2003", "--median-tie", "lower"], "--median-tie is --select median's"),
    (["--seed", "4", "--final-report", "r.json"], "--final-report is release mode's"),
])
def test_main_selection_arguments(capsys, tmp_path, argv, text):
    assert text in _main_error(capsys, *argv, "--out", str(tmp_path / "x"))


@pytest.mark.parametrize("argv, text", [
    (["--learned-cell", "v42_seed1"], "the approved rule's are v42_seed0 beside fair"),
    (["--n", "5"], "--n 5: a final shift has 30 modules"),
    (["--candidates"], "--candidates"),
    (["--max-time", "100"], "--max-time"),
    (["--visit-times-learned", "v.json"], "--visit-times-learned"),
])
def test_main_release_arguments(capsys, tmp_path, argv, text):
    learned = argv[1] if argv[0] == "--learned-cell" else L
    refs = ["--reference", f"{learned}=a.json", "--reference", f"{S}=b.json"]
    err = _main_error(capsys, "--release", "--seed", "2003", *refs, *argv,
                      "--out", str(tmp_path / "x"))
    assert "REFUSED, release mode" in err and text in err


def test_main_release_needs_both_references(capsys, tmp_path):
    err = _main_error(capsys, "--release", "--seed", "2003", "--reference", f"{L}=a.json",
                      "--out", str(tmp_path / "x"))
    assert "the scripted pane (fair) has no --reference fair=PATH" in err


# --- the overlays, the check, the hook ------------------------------------------------------------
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
    assert tl["ticker"][1][2].startswith("OPERATOR INTERVENTION: pick failed")
    assert tl["ticker"][2][2] == "routine: tray swap (not an intervention)"


def test_timeline_of_an_event_after_the_shifts_end():
    """242ca0d (c11875b): the FAIL bin settles after t_end, then a module knocked out of it is
    cleared, its events after the shift's end. Shown at the end, the counters end at the KPIs."""
    rec = _record()
    rec["events"] += [{"t": 200.65, "stage": "sort_fail_bin", "module": 2, "knocked_out": True},
                      {"t": 200.65, "stage": "operator", "why": "knocked out of the fail_bin",
                       "module": 2}]
    tl = rs.timeline_of(rec, t0=100.0)
    assert [(t, k) for t, k, _ in tl["ticker"]][-2:] == [(100.0, "failure"), (100.0, "operator")]
    seen = [e for e in tl["ticker"] if e[0] <= tl["end"]]
    assert sum(e[1] == "operator" for e in seen) == 2 and sum(e[1] == "failure" for e in seen) == 2


def _shift_ending_in_a_knock_out():
    """A synthetic shift whose last events (the FAIL bin's settle, then module 3 knocked out of it
    and cleared by an operator) come 0.65 s after t_end, with the KPIs evaluation/test_cell.kpis
    gives it (every event counted, the routine tray swap not an intervention)."""
    rec = _record()
    rec["events"] += [{"t": 200.65, "stage": "sort_fail_bin", "module": 2, "knocked_out": True},
                      {"t": 200.65, "stage": "operator", "why": "knocked out of the fail_bin",
                       "module": 2}]
    rec["kpis"] |= {"modules": 4, "not_tested": 1, "operator_interventions": 2,
                    "failures_by_stage": {"insert": 1, "sort_fail_bin": 1}}
    return rec


def test_counters_end_at_every_kpi():
    tl = rs.timeline_of(_shift_ending_in_a_knock_out(), t0=100.0)
    assert rs.counts_at(tl, tl["end"]) == {"sorted": 2, "modules": 4, "failure": 2,
                                           "operator": 2, "not_tested": 1}
    assert rs.counter_problems(tl) == []


def test_counters_refused_when_they_do_not_end_at_the_kpis():
    tl = rs.timeline_of(_shift_ending_in_a_knock_out(), t0=100.0)
    # as before the fix: the knock-out's two events after the shift's end, never on screen
    before = tl | {"ticker": [(t + 0.65 if t == tl["end"] else t, k, x)
                              for t, k, x in tl["ticker"]]}
    assert rs.counter_problems(before) == [
        "failures: the counter ends at 1, the KPI is 2",
        "operator interventions: the counter ends at 1, the KPI is 2"]
    for key, name in [("sorted", "modules sorted"), ("modules", "modules"),
                      ("not_tested", "not tested")]:
        off = tl | {"kpis": tl["kpis"] | {key: tl["kpis"][key] + 1}}
        assert rs.counter_problems(off) == [f"{name}: the counter ends at "
                                            f"{tl['kpis'][key]}, the KPI is {tl['kpis'][key] + 1}"]


def test_modules_sorted_after_the_rounded_end():
    """kpis.shift_s is t_end - t_start rounded to 0.1 s: a module sorted 0.04 s after the rounded
    end (one judged, one to rework) is shown at the end, and the counters end at the KPIs."""
    rec = _shift_ending_in_a_knock_out()
    rec["modules"] += [{"index": 4, "judged": True, "sorted_to": "pass_tray", "t_sorted": 200.04,
                        "rework_reason": None},
                       {"index": 5, "judged": False, "sorted_to": "rework_tray",
                        "t_sorted": 200.04, "rework_reason": "not_seated"}]
    rec["kpis"] |= {"sorted": 3, "modules": 6, "not_tested": 2}
    tl = rs.timeline_of(rec, t0=100.0)
    assert tl["sorted"] == [10.0, 30.0, 100.0]
    assert [t for t, k, _ in tl["ticker"] if k == "not_tested"] == [50.0, 100.0]
    assert rs.counts_at(tl, tl["end"]) == {"sorted": 3, "modules": 6, "failure": 2,
                                           "operator": 2, "not_tested": 2}
    assert rs.counter_problems(tl) == []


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
