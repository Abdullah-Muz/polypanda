"""v4.4 orchestration: the round counter and stop rules (polypanda.evaluation.v44_ledger) on stub
ledgers. Nothing is run; every GO file here is written by the test (as the user would), in
tmp_path, and the module is checked never to write one."""

from __future__ import annotations

import json

import pytest

from polypanda.evaluation import v44_ledger as L

BIAS = {"kind": "bias", "verdict": "PASS"}
DRAWN = {"kind": "drawn", "verdict": None, "ref": "abc"}


def pilot(skill, rnd, v):
    return {"kind": "pilot", "skill": skill, "round": rnd, "verdict": v}


def checkpoints(skill, rnd, sha="ab" * 32):
    return {str(s): {"run": L.seed_run(skill, rnd, s), "training_commit": None,
                     "git_dirty": None, "sha256": {f: sha for f in L.CHECKPOINT_FILES}}
            for s in L.SEEDS}


def lock(skill, rnd, v):
    e = {"kind": "lock", "skill": skill, "round": rnd, "verdict": v}
    if v == "LOCK":
        e["checkpoints"] = checkpoints(skill, rnd)
    return e


def steps(events):
    return [s["step"] for s in L.next_steps(L.replay(events))]


def test_start_waits_for_the_bias_check():
    st = L.replay([])
    nxt = L.next_steps(st)
    assert len(nxt) == 1 and nxt[0]["step"] == "bias check" and nxt[0]["go"] == "v44/GO_V44:bias"
    with pytest.raises(ValueError, match="bias check has not passed"):
        L.replay([DRAWN])
    with pytest.raises(ValueError, match="bias check has not passed"):
        L.replay([{"kind": "bias", "verdict": "FAIL_FIX_AND_RECHECK"}, DRAWN])
    st = L.replay([{"kind": "bias", "verdict": "TO_THE_USER"}])
    assert "to the user" in L.next_steps(st)[0]["step"]
    with pytest.raises(ValueError, match="went to the user"):
        L.replay([{"kind": "bias", "verdict": "TO_THE_USER"}, BIAS])


def test_draw_before_any_pilot():
    with pytest.raises(ValueError, match="not drawn"):
        L.replay([BIAS, pilot("place_v2", 1, "GO")])
    s = steps([BIAS, DRAWN])
    assert any("place_v2 round 1: its pilot" in x for x in s)
    # revision 2: unload v2 round 1 has its own pilot (pilot 2 is not one)
    assert any("unload_v2 round 1: its pilot" in x for x in s)
    assert not any("unload_v2 round 1: train the seeds" in x for x in s)


def test_place_round_counter_and_no_go():
    base = [BIAS, DRAWN]
    st = L.replay(base + [pilot("place_v2", 1, "NO-GO")])
    assert st["place_v2"]["round"] == 2 and st["place_v2"]["rounds_used"] == 1
    with pytest.raises(ValueError, match="current round is 2"):          # no seed of it trains
        L.replay(base + [pilot("place_v2", 1, "NO-GO"), lock("place_v2", 1, "LOCK")])
    with pytest.raises(ValueError, match="one pilot per round"):
        L.replay(base + [pilot("place_v2", 1, "GO"), pilot("place_v2", 1, "GO")])
    with pytest.raises(ValueError, match="not GO"):
        L.replay(base + [lock("place_v2", 1, "LOCK")])
    s = steps(base + [pilot("place_v2", 1, "NO-GO")])
    assert any("interlock (e2)" in x for x in s)
    st = L.replay(base + [pilot("place_v2", 1, "GO"), lock("place_v2", 1, "NO_LOCK"),
                          pilot("place_v2", 2, "GO"), lock("place_v2", 2, "LOCK")])
    assert st["place_v2"]["status"] == "locked" and st["place_v2"]["rounds_used"] == 2


def test_place_fails_three_rounds_stops_everything():
    ev = [BIAS, DRAWN, pilot("place_v2", 1, "NO-GO"), pilot("place_v2", 2, "GO"),
          lock("place_v2", 2, "NO_LOCK"), pilot("place_v2", 3, "NO-GO")]
    st = L.replay(ev)
    assert st["place_v2"]["status"] == "failed" and "unload stays scripted" in st["stopped"]
    assert L.next_steps(st) == []
    with pytest.raises(ValueError, match="stopped"):
        L.replay(ev + [pilot("place_v2", 4, "GO")])
    with pytest.raises(ValueError, match="stopped"):
        L.replay(ev + [lock("unload_v2", 1, "LOCK")])


def test_unload_waits_for_place_and_round_3_approval():
    base = [BIAS, DRAWN]
    with pytest.raises(ValueError, match="not GO"):                     # its own pilot first
        L.replay(base + [lock("unload_v2", 1, "LOCK")])
    with pytest.raises(ValueError, match="cannot lock before place v2"):
        L.replay(base + [pilot("unload_v2", 1, "GO"), lock("unload_v2", 1, "LOCK")])
    ok = base + [pilot("unload_v2", 1, "GO"), pilot("place_v2", 1, "GO"),
                 lock("place_v2", 1, "LOCK"), lock("unload_v2", 1, "LOCK")]
    assert L.replay(ok)["unload_v2"]["status"] == "locked"
    with pytest.raises(ValueError, match="already had its pilot"):
        L.replay(base + [pilot("unload_v2", 1, "GO"), pilot("unload_v2", 1, "GO")])
    st = L.replay(base + [pilot("unload_v2", 1, "NO-GO")])                  # ends round 1
    assert st["unload_v2"]["round"] == 2 and st["unload_v2"]["rounds_used"] == 1
    two = base + [pilot("unload_v2", 1, "GO"), pilot("place_v2", 1, "GO"),
                  lock("place_v2", 1, "LOCK"), lock("unload_v2", 1, "NO_LOCK"),
                  pilot("unload_v2", 2, "NO-GO")]
    st = L.replay(two)
    assert st["unload_v2"]["round"] == 3
    nxt = [n for n in L.next_steps(st) if "unload_v2 round 3" in n["step"]]
    assert nxt and nxt[0]["go"] == "v44/GO_UNLOAD_V2_R3:pilot"
    # round 3 waits for place v2's lock (unreachable otherwise: every unload round-1 reading
    # waits for it; the refusal is checked on the state directly)
    st = L.replay(two)
    st["place_v2"]["status"] = "open"
    assert "after place v2 locks" in L.refusal(st, pilot("unload_v2", 3, "GO"))


def test_oneshot_order_and_chain():
    both = [BIAS, DRAWN, pilot("place_v2", 1, "GO"), lock("place_v2", 1, "LOCK"),
            pilot("unload_v2", 1, "GO"), lock("unload_v2", 1, "LOCK")]
    one = {"kind": "unload_oneshot", "verdict": "READ"}
    pl = {"kind": "place_oneshot", "verdict": "READ"}
    ch = {"kind": "chain", "verdict": "READ"}
    bl = {"kind": "baseline", "verdict": None}
    with pytest.raises(ValueError, match="order"):
        L.replay(both + [pl])
    with pytest.raises(ValueError, match="order"):
        L.replay(both + [one, ch])
    with pytest.raises(ValueError, match="with the chain"):
        L.replay(both + [one, pl, bl])
    assert "chain_final_v1" in steps(both + [one, pl])[0]
    assert steps(both + [one, pl, ch, bl]) == ["done: write up (section 8)"]
    with pytest.raises(ValueError, match="after both locks"):
        L.replay(both[:-1] + [one])


def test_unload_fails_three_rounds_place_one_shots_still_run():
    ev = [BIAS, DRAWN, pilot("place_v2", 1, "GO"), lock("place_v2", 1, "LOCK"),
          pilot("unload_v2", 1, "GO"), lock("unload_v2", 1, "NO_LOCK"),
          pilot("unload_v2", 2, "NO-GO"),
          pilot("unload_v2", 3, "GO"), lock("unload_v2", 3, "NO_LOCK")]
    st = L.replay(ev)
    assert st["unload_v2"]["status"] == "failed" and st["stopped"] is None
    assert "no learned chain" in steps(ev)[0]
    pl = {"kind": "place_oneshot", "verdict": "READ"}
    assert "primary endpoint is reported as a miss" in steps(ev + [pl])[0]
    with pytest.raises(ValueError, match="no learned chain"):
        L.replay(ev + [pl, {"kind": "chain", "verdict": "READ"}])


def test_go_present(tmp_path):
    d = tmp_path / "v44_place_v2_r1"
    d.mkdir()
    (d / "GO_PLACE_V2_R1").write_text("prereg " + "a" * 40 + "\npilot abc123\n")
    assert L.go_present("v44_place_v2_r1/GO_PLACE_V2_R1:prereg", tmp_path)
    assert not L.go_present("v44_place_v2_r1/GO_PLACE_V2_R1:pilot", tmp_path)   # short sha
    assert not L.go_present("v44_place_v2_r1/GO_PLACE_V2_R1:seeds", tmp_path)
    assert L.go_point("pilot", "place_v2", 1) == "v44_place_v2_r1/GO_PLACE_V2_R1:pilot"
    assert L.go_point("seeds", "place_v2", 2) == "v44/GO_PLACE_V2_R2:seeds"


def test_event_from_reading():
    with pytest.raises(ValueError, match="INCOMPLETE"):
        L.event_from_reading("pilot", {"gate": "pilot", "verdict": "INCOMPLETE"}, "place_v2", 1)
    with pytest.raises(ValueError, match="not 'place-lock'"):
        L.event_from_reading("lock", {"gate": "unload-lock", "verdict": "LOCK"}, "place_v2", 1)
    # a later round's pilot: the same reader on that round's committed gate, naming its round
    with pytest.raises(ValueError, match="not 'unload-pilot'"):
        L.event_from_reading("pilot", {"verdict": "NO-GO"}, "unload_v2", 2)
    with pytest.raises(ValueError):
        L.event_from_reading("pilot", {"gate": "unload-pilot", "verdict": "NO-GO"}, "unload_v2", 2)
    e = L.event_from_reading("pilot", {"gate": "unload-pilot", "verdict": "NO-GO", "round": 2},
                             "unload_v2", 2)
    assert e == {"kind": "pilot", "verdict": "NO-GO", "skill": "unload_v2", "round": 2}
    # round 1's gate is section 4's (revision 2): v44_gates unload-pilot
    with pytest.raises(ValueError, match="not 'unload-pilot'"):
        L.event_from_reading("pilot", {"gate": "pilot", "verdict": "GO"}, "unload_v2", 1)
    e = L.event_from_reading("pilot", {"gate": "unload-pilot", "verdict": "GO"}, "unload_v2", 1)
    assert e["verdict"] == "GO" and e["round"] == 1
    with pytest.raises(ValueError, match="INCOMPLETE"):
        L.event_from_reading("pilot", {"gate": "unload-pilot", "verdict": "INCOMPLETE"},
                             "unload_v2", 1)


def test_may_start_a_pilot_or_the_seeds():
    """The launchers' check (scripts/launch_unload_v2.sh): a pilot only where its reading could
    be recorded; the seeds only after the round's pilot is recorded GO."""
    assert "bias check" in L.may_start(L.replay([]), "unload_v2", 1, "pilot")
    assert "not drawn" in L.may_start(L.replay([BIAS]), "unload_v2", 1, "pilot")
    base = [BIAS, DRAWN]
    assert L.may_start(L.replay(base), "unload_v2", 1, "pilot") is None
    assert "no reading" in L.may_start(L.replay(base), "unload_v2", 1, "seeds")
    go = base + [pilot("unload_v2", 1, "GO")]
    assert "already had its pilot" in L.may_start(L.replay(go), "unload_v2", 1, "pilot")
    assert L.may_start(L.replay(go), "unload_v2", 1, "seeds") is None      # beside place v2
    nogo = base + [pilot("unload_v2", 1, "NO-GO")]
    assert "current round is 2" in L.may_start(L.replay(nogo), "unload_v2", 1, "seeds")
    assert L.may_start(L.replay(nogo), "unload_v2", 2, "pilot") is None
    assert "no reading" in L.may_start(L.replay(nogo), "unload_v2", 2, "seeds")
    locked = go + [pilot("place_v2", 1, "GO"), lock("place_v2", 1, "LOCK"),
                   lock("unload_v2", 1, "LOCK")]
    assert "locked" in L.may_start(L.replay(locked), "unload_v2", 1, "seeds")
    assert "step" in L.may_start(L.replay(go), "unload_v2", 1, "lock")


def test_cli_may(tmp_path, capsys):
    led = tmp_path / "ledger.jsonl"
    led.write_text("\n".join(json.dumps(e) for e in (BIAS, DRAWN)) + "\n")
    args = ["may", "--ledger", str(led), "--skill", "unload_v2", "--round", "1"]
    assert L.main([*args, "--step", "pilot"]) == 0
    assert L.main([*args, "--step", "seeds"]) == 1
    assert "pilot has no reading" in capsys.readouterr().out
    with open(led, "a") as f:
        f.write(json.dumps(pilot("unload_v2", 1, "GO")) + "\n")
    assert L.main([*args, "--step", "seeds"]) == 0
    assert L.main([*args, "--step", "pilot"]) == 1
    led.write_text(json.dumps(DRAWN) + "\n")                               # a broken ledger
    assert L.main([*args, "--step", "pilot"]) == 2


def test_cli_records_and_never_writes_a_go(tmp_path, capsys):
    led = tmp_path / "v44" / "ledger.jsonl"
    rd = tmp_path / "bias_reading.json"
    rd.write_text(json.dumps({"gate": "bias", "verdict": "PASS"}))
    assert L.main(["record", "--ledger", str(led), "--kind", "bias", "--reading", str(rd)]) == 0
    assert L.main(["record", "--ledger", str(led), "--kind", "drawn"]) == 2
    assert L.main(["record", "--ledger", str(led), "--kind", "drawn", "--ref", "f00"]) == 2
    repo, first, second = _two_commits(tmp_path)
    rg = _regrep(tmp_path, first)
    assert L.main(["record", "--ledger", str(led), "--kind", "drawn", "--ref", second,
                   "--regrep", str(rg), "--repo", str(repo)]) == 0
    p = tmp_path / "pilot_reading.json"
    p.write_text(json.dumps({"gate": "pilot", "verdict": "GO"}))
    assert L.main(["record", "--ledger", str(led), "--kind", "lock", "--skill", "place_v2",
                   "--round", "1", "--reading", str(p)]) == 2           # a pilot reading
    assert L.main(["record", "--ledger", str(led), "--kind", "pilot", "--skill", "place_v2",
                   "--round", "1", "--reading", str(p)]) == 0
    assert L.main(["record", "--ledger", str(led), "--kind", "pilot", "--skill", "place_v2",
                   "--round", "1", "--reading", str(p)]) == 2           # one pilot per round
    assert len(L.read_ledger(led)) == 3
    capsys.readouterr()
    assert L.main(["status", "--ledger", str(led), "--go-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "WAITING for the user's GO v44_place_v2_r1/GO_PLACE_V2_R1:seeds" in out
    assert not [f for f in tmp_path.rglob("GO*")]


# --- the drawing needs the regrep read (v44-code5, the final check's S5; §11, §17 A7) -------------
def _two_commits(tmp_path):
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True,
                              text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.email", "rehearsal@example.invalid")
    git("config", "user.name", "rehearsal")
    shas = []
    for k in (1, 2):
        (repo / f"f{k}").write_text(str(k))
        git("add", f"f{k}")
        git("commit", "-q", "-m", f"c{k}")
        shas.append(git("rev-parse", "HEAD"))
    return repo, shas[0], shas[1]


def _regrep(tmp_path, drawing, unread=0, stops=(), readings=True, name=None):
    d = {"what": "v4.4: the seed regrep at the drawing commit (scripts/v44_seed_regrep.py)",
         "verdict": None, "drawing_commit": drawing,
         "readings": ({"drawing_commit": drawing, "complete": unread == 0,
                       "counts": {"use": len(stops), "not a use": 3, "unread": unread},
                       "stops": list(stops), "stop": "stop" if stops else None}
                      if readings else None)}
    p = tmp_path / (name or f"regrep_{len(list(tmp_path.glob('regrep_*.json')))}.json")
    p.write_text(json.dumps(d))
    return p


def test_drawn_needs_the_regrep_read_at_or_before_the_drawing(tmp_path, capsys):
    repo, first, second = _two_commits(tmp_path)
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps(BIAS) + "\n")

    def rec(rg, ref=second):
        return L.main(["record", "--ledger", str(led), "--kind", "drawn", "--ref", ref,
                       "--regrep", str(rg), "--repo", str(repo)])
    for bad, why in ((_regrep(tmp_path, first, readings=False), "no readings"),
                     (_regrep(tmp_path, first, unread=2), "unread"),
                     (_regrep(tmp_path, first, stops=[{"number": 780001, "path": "x.py"}]),
                      "read as a use"),
                     (_regrep(tmp_path, second), "not --ref")):
        capsys.readouterr()
        assert rec(bad, ref=first) == 2, why
        assert why in capsys.readouterr().out
    other = tmp_path / "listing.json"
    other.write_text(json.dumps({"what": "something else", "readings": {}}))
    assert rec(other) == 2
    assert L.read_ledger(led) == [BIAS]                           # nothing recorded
    good = _regrep(tmp_path, first)
    assert rec(good, ref=first) == 0                               # at the drawing commit itself
    e = L.read_ledger(led)[-1]
    assert e["kind"] == "drawn" and e["ref"] == first and e["regrep"] == str(good)
    assert len(e["regrep_sha256"]) == 16
    assert L.regrep_problems(json.loads(good.read_text()), second, repo) == []   # a descendant


# --- the lock's checkpoints ----------------------------------------------------------------------
def _runs(tmp_path, skill="place_v2", rnd=1, commit="c" * 40):
    runs = tmp_path / "runs"
    for s in L.SEEDS:
        d = runs / L.seed_run(skill, rnd, s)
        d.mkdir(parents=True)
        for f in L.CHECKPOINT_FILES:
            (d / f).write_bytes(f"{d.name}/{f}".encode())
        (d / "metadata.yaml").write_text(f"git:\n  commit: {commit}\n  dirty: false\n")
    return runs


def test_a_lock_records_each_seeds_checkpoint(tmp_path):
    base = [BIAS, DRAWN, pilot("place_v2", 1, "GO")]
    bare = {"kind": "lock", "skill": "place_v2", "round": 1, "verdict": "LOCK"}
    with pytest.raises(ValueError, match="checkpoints"):
        L.replay(base + [bare])
    with pytest.raises(ValueError, match="not cell_place_v2_r1_seed1"):
        cp = checkpoints("place_v2", 1)
        cp["1"]["run"] = "cell_place_v2_r2_seed1"
        L.replay(base + [{**bare, "checkpoints": cp}])
    assert L.replay(base + [lock("place_v2", 1, "NO_LOCK")])["place_v2"]["round"] == 2
    runs = _runs(tmp_path)
    cp = L.lock_checkpoints(runs, "place_v2", 1)
    assert cp["0"]["training_commit"] == "c" * 40 and cp["0"]["git_dirty"] is False
    assert L.checkpoints_problems(cp, "place_v2", 1) == []
    st = L.replay(base + [{**bare, "checkpoints": cp}])
    run0 = runs / "cell_place_v2_r1_seed0"
    assert L.verify_locked(st, "place_v2", 0, run0) == []
    assert any("not the locked run" in b for b in L.verify_locked(st, "place_v2", 1, run0))
    assert "not locked" in L.verify_locked(st, "unload_v2", 0, run0)[0]
    (run0 / "final_vecnormalize.pkl").write_bytes(b"retrained")
    assert any("final_vecnormalize.pkl: sha256" in b
               for b in L.verify_locked(st, "place_v2", 0, run0))
    (run0 / "final_model.zip").unlink()
    with pytest.raises(FileNotFoundError):
        L.lock_checkpoints(runs, "place_v2", 1)


def test_cli_records_a_lock_with_its_checkpoints(tmp_path, capsys):
    led = tmp_path / "ledger.jsonl"
    led.write_text("".join(json.dumps(e) + "\n" for e in (BIAS, DRAWN,
                                                          pilot("place_v2", 1, "GO"))))
    rd = tmp_path / "lock.json"
    rd.write_text(json.dumps({"gate": "place-lock", "verdict": "LOCK"}))
    args = ["record", "--ledger", str(led), "--kind", "lock", "--skill", "place_v2", "--round",
            "1", "--reading", str(rd)]
    assert L.main(args) == 2 and "--runs" in capsys.readouterr().out
    assert L.main([*args, "--runs", str(tmp_path / "none")]) == 2
    runs = _runs(tmp_path)
    assert L.main([*args, "--runs", str(runs)]) == 0
    e = L.read_ledger(led)[-1]
    assert e["checkpoints"] == L.lock_checkpoints(runs, "place_v2", 1)
    st = L.replay(L.read_ledger(led))
    assert st["place_v2"]["checkpoints"]["2"]["run"] == "cell_place_v2_r1_seed2"
