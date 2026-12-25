"""v4.4 U1's one-shot evaluator (scripts/evaluate_unload_final_v44.py): the set it takes, its
presentation seeds, its refusals (the approved text at HEAD, the GO line naming it, the ledger's
order, the locked round's runs, run once, the rendered judge, no --n), its rows as v44_gates
`unload-oneshot` reads them, and (physics, a THROWAWAY rehearsal set of 2 episodes, the proxy
judge) its run end to end."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from polypanda.evaluation import v44_gates as vg
from polypanda.evaluation import v44_ledger as vl
from polypanda.evaluation import v44_sets as vs

ROOT = Path(__file__).resolve().parents[1]
THROWAWAY = 553100            # outside every v44_seeds range and every set seed
APPROVED = "Approved by the user on 2026-12-20.\n\n# v4.4 pre-registration\n"
CANDIDATE = "# v4.4 pre-registration\n\n> **CANDIDATE for the user's approval**\n"
BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "x"}


def _content(run: str, f: str) -> bytes:
    """A stand-in checkpoint file's bytes (the rig writes them; the lock line records them)."""
    return f"{run}/{f}".encode()


def _checkpoints(skill, rnd):
    out = {}
    for s in vl.SEEDS:
        run = vl.seed_run(skill, rnd, s)
        out[str(s)] = {"run": run, "training_commit": None, "git_dirty": None,
                       "sha256": {f: hashlib.sha256(_content(run, f)).hexdigest()
                                  for f in vl.CHECKPOINT_FILES}}
    return out


def ev_line(kind, skill=None, rnd=None, verdict=None):
    e = {"kind": kind, "verdict": verdict}
    if skill:
        e.update(skill=skill, round=rnd)
    if kind == "lock" and verdict == "LOCK":
        e["checkpoints"] = _checkpoints(skill, rnd)
    return e


LOCKED = [BIAS, DRAWN, ev_line("pilot", "place_v2", 1, "GO"),
          ev_line("lock", "place_v2", 1, "LOCK"), ev_line("pilot", "unload_v2", 1, "NO-GO"),
          ev_line("pilot", "unload_v2", 2, "GO"), ev_line("lock", "unload_v2", 2, "LOCK")]


@pytest.fixture(scope="module")
def ev():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        yield importlib.import_module("evaluate_unload_final_v44")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _set(n=3, rehearsal=True, seed=THROWAWAY):
    eps = [{"tester": vs.TESTERS[i % 3], "noise_seed": 10**9 + i} for i in range(n)]
    name = ("REHEARSAL_" if rehearsal else "") + "unload_final_v2"
    return {"name": name, "set": "unload_final_v2", "kind": "unload", "n": n, "seed": seed,
            **({"rehearsal": True} if rehearsal else {}), "digest": vs.digest_of(eps),
            "episodes": eps}


def _real():
    return _set(300, rehearsal=False, seed=vs.SETS["unload_final_v2"].seed)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def rig(tmp_path):
    """A repo whose HEAD holds the (stand-in) approved text, the GO line naming HEAD, a ledger
    with both skills locked (unload v2 in round 2), an empty markers dir."""
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / vs.PREREG).write_text(APPROVED)
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "config", "user.email", "rehearsal@example.invalid")
    _git(repo, "config", "user.name", "rehearsal")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "approved")
    head = _git(repo, "rev-parse", "HEAD")
    go = tmp_path / "GO_V44"
    go.write_text(f"oneshots {head}\n")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(e) + "\n" for e in LOCKED))
    runs = tmp_path / "runs"
    for skill, rnd in (("unload_v2", 1), ("unload_v2", 2)):
        for s in vl.SEEDS:
            d = runs / vl.seed_run(skill, rnd, s)
            d.mkdir(parents=True)
            for f in vl.CHECKPOINT_FILES:
                (d / f).write_bytes(_content(d.name, f))
    a = argparse.Namespace(actor=f"run:{runs}/cell_unload_v2_r2_seed1@final", seed=1,
                           judge="render", n=0, go=str(go), ledger=str(ledger),
                           markers=str(tmp_path / "markers"), out=str(tmp_path / "o.json"))
    return {"repo": repo, "a": a, "go": go, "ledger": ledger, "head": head, "runs": runs}


# --- the set and its presentation seeds -----------------------------------------------------------
def test_the_set(ev):
    assert ev.set_problems(_set()) == []
    assert ev.set_problems(_real()) == []
    assert ev.set_problems({**_set(), "set": "unload_dev_v2"})               # final only
    assert ev.set_problems({**_set(), "digest": "0" * 12})
    assert any("section 6's" in p for p in ev.set_problems({**_real(), "seed": THROWAWAY}))
    assert any("section 6's" in p for p in ev.set_problems(_set(200, rehearsal=False,
                                                                seed=20261291)))
    assert ev.set_problems({**_set(), "name": "unload_final_v2"})            # not named a rehearsal
    assert any("reserved" in p or "set seed" in p
               for p in ev.set_problems(_set(seed=20261291)))               # a rehearsal's seed
    eps = [{**e, "present_seed": 7} for e in _set()["episodes"]]
    assert any("presentation seeds" in p for p in ev.set_problems(
        {**_set(), "episodes": eps, "digest": vs.digest_of(eps)}))


def test_the_presentation_seeds_are_the_sets_named_stream(ev):
    d = _real()
    s = ev.present_seeds(d)
    assert len(s) == 300 == len(set(s)) and s == ev.present_seeds(d)          # fixed, distinct
    assert s == vs.noise_seeds(20261291, "unload_final_v2/noise_present", 300)
    assert all(vs.NOISE_LOW <= x < vs.NOISE_HIGH for x in s)
    # its key collides with no stream of any set, the pool's or the dev set's own (v44-tools10:
    # section 6's table lists it, v44_sets.DERIVED_STREAMS)
    table = vs.stream_table()
    assert ("unload_final_v2/noise_present", 20261291,
            vs.spawn_key("unload_final_v2/noise_present")) in table
    assert vs.key_collisions(table) == []
    eps = ev.episodes_with_presentation(d, 2)
    assert [e["present_seed"] for e in eps] == s[:2] and "present_seed" not in d["episodes"][0]


# --- the refusals ---------------------------------------------------------------------------------
def test_a_real_run_passes_when_everything_is_in_place(ev, rig):
    assert ev.run_problems(_real(), rig["a"], text=APPROVED, root=rig["repo"]) == []
    a = argparse.Namespace(**{**vars(rig["a"]), "actor": "script", "seed": None})
    assert ev.run_problems(_real(), a, text=APPROVED, root=rig["repo"]) == []


@pytest.mark.parametrize("change, why", [
    (dict(text=CANDIDATE), "Approved by the user"),
    (dict(judge="proxy"), "rendered rule"),
    (dict(n=5), "runs whole"),
    (dict(actor="run:runs/cell_unload_v2_r1_seed1@final"), "unload v2 locked in round 2"),
    (dict(actor="run:runs/cell_unload_v2_r2_seed1@best"), "@final"),
    (dict(actor="run:runs/cell_unload_r3b2_seed1@final"), "not an unload v2 seed run"),
    (dict(seed=0), "is not the run's seed 1"),
    (dict(actor="script", seed=0), "the script has none"),
    (dict(actor="ScriptedUnload"), "script or run:"),
])
def test_refusals(ev, rig, change, why):
    text = change.pop("text", APPROVED)
    a = argparse.Namespace(**{**vars(rig["a"]), **change})
    bad = ev.run_problems(_real(), a, text=text, root=rig["repo"])
    assert any(why in b for b in bad), bad


def test_the_go_must_name_the_approved_text(ev, rig):
    rig["go"].unlink()
    assert any("no GO file" in b for b in ev.go_names_prereg(rig["go"], rig["repo"]))
    rig["go"].write_text(f"oneshots {'0' * 40}\n")
    assert any("not HEAD or an ancestor" in b for b in ev.go_names_prereg(rig["go"], rig["repo"]))
    rig["go"].write_text(f"chain {rig['head']}\n")
    assert any("no line 'oneshots" in b for b in ev.go_names_prereg(rig["go"], rig["repo"]))
    # the text changed after the GO's commit: the GO no longer names it
    rig["go"].write_text(f"oneshots {rig['head']}\n")
    (rig["repo"] / vs.PREREG).write_text(APPROVED + "\nedited\n")
    _git(rig["repo"], "commit", "-qam", "edited")
    assert any("changed after the GO's commit" in b
               for b in ev.go_names_prereg(rig["go"], rig["repo"]))
    # a later commit that leaves the text alone keeps the GO valid
    (rig["repo"] / "other.txt").write_text("x")
    _git(rig["repo"], "add", ".")
    _git(rig["repo"], "commit", "-qm", "other")
    rig["go"].write_text(f"oneshots {_git(rig['repo'], 'rev-parse', 'HEAD~1')}\n")
    assert ev.go_names_prereg(rig["go"], rig["repo"]) == []


@pytest.mark.parametrize("events, why", [
    (LOCKED[:-1], "after both locks"),
    (LOCKED + [{"kind": "unload_oneshot", "verdict": "READ"}], "runs first"),
    ([DRAWN], "breaks the rules"),
])
def test_the_ledger_order(ev, rig, events, why):
    rig["ledger"].write_text("".join(json.dumps(e) + "\n" for e in events))
    bad = ev.run_problems(_real(), rig["a"], text=APPROVED, root=rig["repo"])
    assert any(why in b for b in bad), bad


def test_run_once(ev, rig):
    ev.take_marker(rig["a"], "abc")
    bad = ev.run_problems(_real(), rig["a"], text=APPROVED, root=rig["repo"])
    assert any("already run once" in b for b in bad)
    with pytest.raises(FileExistsError):
        ev.take_marker(rig["a"], "abc")
    a = argparse.Namespace(**{**vars(rig["a"]), "actor": "script", "seed": None})
    assert ev.run_problems(_real(), a, text=APPROVED, root=rig["repo"]) == []   # its own marker
    Path(rig["a"].out).write_text("{}")
    assert any("exists" in b for b in ev.run_problems(_real(), a, text=APPROVED,
                                                      root=rig["repo"]))


def test_a_rehearsal_runs_at_any_banner_judge_and_n(ev, tmp_path):
    a = argparse.Namespace(actor="script", seed=None, judge="proxy", n=2,
                           go=str(tmp_path / "none"), ledger=str(tmp_path / "none"),
                           markers=str(tmp_path / "m"), out=str(tmp_path / "o.json"))
    assert ev.run_problems(_set(), a, text=CANDIDATE) == []


# --- the rows the reader reads --------------------------------------------------------------------
def _rows(n, fail=()):
    return [{"i": i, "tester": vs.TESTERS[i % 3], "success": i not in fail,
             "failure": "jammed" if i in fail else None, "time_s": 6.0 + 0.01 * i,
             "grip_belief_mm": None if i in fail else [0.1, 0.0, -0.5], "present_seed": 7,
             **({} if i in fail else {"true_mm": [0.1, 0.0, -0.5], "twist_deg": 0.2,
                                      "present": {"success": True, "failure": None,
                                                  "realized_mm": [0.1, 0.0, -0.4]}})}
            for i in range(n)]


def test_the_output_is_what_the_oneshot_reader_reads(ev):
    d = _real()
    pol = {"summary": ev.summarize(_rows(300, fail={4, 9}), d), "rows": _rows(300, fail={4, 9})}
    scr = {"summary": ev.summarize(_rows(300), d), "rows": _rows(300),
           "actor": {"unload": vg.script_arm_record()}}         # B2's env (v44-code5)
    s = pol["summary"]
    assert (s["set"], s["n"], s["success"], s["failures"]) == ("unload_final_v2", 300, 298, 2)
    assert s["presentation_reported"]["presented"] == 298
    r = vg.read_unload_oneshot({k: {"final": pol, "final_script": scr} for k in (0, 1, 2)})
    assert r["verdict"] == "READ" and r["seeds"]["0"]["U1"]["holds"]
    reh = {"summary": ev.summarize(_rows(300), _set(300)), "rows": _rows(300)}
    with pytest.raises(ValueError, match="not unload_final_v2"):              # never the set's
        vg.rows_of(reh, vg.UNLOAD_FINAL)


def test_end_to_end_on_a_throwaway_rehearsal_set(ev, tmp_path):
    """Physics: the script on a 2-episode rehearsal of unload_final_v2 (throwaway seed), the
    proxy judge; the rows carry the stream's presentation seeds and the presented hand-offs."""
    data = vs.draw("unload_final_v2", rehearsal=True, seed=THROWAWAY, n=2)
    assert ev.set_problems(data) == []
    p = tmp_path / "set.json"
    p.write_text(json.dumps(data))
    out = tmp_path / "out.json"
    assert ev.main([str(p), "--actor", "script", "--judge", "proxy", "--out", str(out),
                    "--markers", str(tmp_path / "m")]) == 0
    res = json.loads(out.read_text())
    assert [r["present_seed"] for r in res["rows"]] == ev.present_seeds(data)
    assert res["rehearsal"] and not res["one_shot"] and res["summary"]["n"] == 2
    assert all("present" in r for r in res["rows"] if r["success"])
    assert not (tmp_path / "m").exists()                                      # no marker
    assert ev.main([str(p), "--actor", "script", "--judge", "proxy", "--out", str(out)]) == 2


# --- the lock's checkpoint and the stretch set ---------------------------------------------------
def test_the_policy_must_be_the_checkpoint_the_lock_recorded(ev, rig):
    run = rig["runs"] / "cell_unload_v2_r2_seed1"
    (run / "final_model.zip").write_bytes(b"retrained after the lock")
    bad = ev.run_problems(_real(), rig["a"], text=APPROVED, root=rig["repo"])
    assert any("the locked checkpoint" in b and "final_model.zip: sha256" in b for b in bad), bad
    (run / "final_model.zip").unlink()
    bad = ev.run_problems(_real(), rig["a"], text=APPROVED, root=rig["repo"])
    assert any("no " in b and "final_model.zip" in b for b in bad), bad
    # a run elsewhere under the locked name, other bytes
    other = rig["runs"].parent / "elsewhere" / "cell_unload_v2_r2_seed1"
    other.mkdir(parents=True)
    for f in vl.CHECKPOINT_FILES:
        (other / f).write_bytes(b"x")
    a = argparse.Namespace(**{**vars(rig["a"]), "actor": f"run:{other}@final"})
    assert any("sha256 is not the lock's" in b
               for b in ev.run_problems(_real(), a, text=APPROVED, root=rig["repo"]))


def _stretch(n=3, rehearsal=True, seed=THROWAWAY):
    d = _set(n, rehearsal, seed)
    name = ("REHEARSAL_" if rehearsal else "") + "unload_stretch_v2"
    return {**d, "name": name, "set": "unload_stretch_v2", "stretch": True}


def test_the_stretch_set(ev):
    assert ev.set_problems(_stretch()) == []
    real = _stretch(300, rehearsal=False, seed=vs.SETS["unload_stretch_v2"].seed)
    assert ev.set_problems(real) == []
    assert any("stretch False" in p for p in ev.set_problems({**real, "stretch": False}))
    assert any("stretch True" in p for p in ev.set_problems({**_real(), "stretch": True}))
    s = ev.present_seeds(real)
    assert s == vs.noise_seeds(20261292, "unload_stretch_v2/noise_present", 300)
    assert not set(s) & set(ev.present_seeds(_real()))
    rows = _rows(300, fail={1})
    summ = ev.summarize(rows, real)
    assert summ["set"] == "unload_stretch_v2" and "no bar" in summ["U1_reported"]["note"]


def test_the_stretch_runs_after_the_same_actors_final_and_before_the_place(ev, rig):
    real = _stretch(300, rehearsal=False, seed=vs.SETS["unload_stretch_v2"].seed)
    bad = ev.run_problems(real, rig["a"], text=APPROVED, root=rig["repo"])
    assert any("unload_final_v2 first" in b for b in bad), bad
    ev.take_marker(rig["a"], "abc")                                         # its final ran
    assert ev.run_problems(real, rig["a"], text=APPROVED, root=rig["repo"]) == []
    with open(rig["ledger"], "a") as f:
        f.write(json.dumps({"kind": "unload_oneshot", "verdict": "READ"}) + "\n")
    assert ev.run_problems(real, rig["a"], text=APPROVED, root=rig["repo"]) == []
    ev.take_marker(rig["a"], "abc", "unload_stretch_v2")
    bad = ev.run_problems(real, rig["a"], text=APPROVED, root=rig["repo"])
    assert any("already run once" in b for b in bad), bad
    rig["ledger"].write_text("".join(json.dumps(e) + "\n" for e in LOCKED[:-1]))
    bad = ev.run_problems(real, rig["a"], text=APPROVED, root=rig["repo"])
    assert any("after both locks" in b for b in bad), bad


def test_end_to_end_on_a_throwaway_stretch_rehearsal(ev, tmp_path):
    """Physics: the script on a 2-episode rehearsal of unload_stretch_v2 (throwaway seed), the
    proxy judge, the unload under the stretch's distribution."""
    data = vs.draw("unload_stretch_v2", rehearsal=True, seed=THROWAWAY + 1, n=2)
    assert ev.set_problems(data) == []
    p = tmp_path / "set.json"
    p.write_text(json.dumps(data))
    out = tmp_path / "out.json"
    assert ev.main([str(p), "--actor", "script", "--judge", "proxy", "--out", str(out),
                    "--markers", str(tmp_path / "m")]) == 0
    res = json.loads(out.read_text())
    assert res["actor"]["unload"]["distribution"] == "stretch"
    assert [r["present_seed"] for r in res["rows"]] == ev.present_seeds(data)
    assert res["summary"]["set"] == "REHEARSAL_unload_stretch_v2"
