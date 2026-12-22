"""v4.4 tooling (NOT pre-registered; docs/v4_4_preregistration.md sections 4 and 5 are the rules):
the unload's ONE-SHOT sets, unload v2 seed s (deterministic, its locked round's final checkpoint)
or the speed-matched script, through the chain evaluator's first two stages as
scripts/evaluate_unload_v44.py runs `unload_dev_v2` (ChainRunner's own unload, then section 5's
scripted presentation of every successful hand-off, `v44_chain.ChainPresenter`; no place):
- `unload_final_v2`: U1 (v44_gates `unload-oneshot`: at least 297/300 out and held, every
  failure kind and the 15 s budget counted, not significantly worse than the script by exact
  McNemar), judged on the unload alone; the presentations reported;
- `unload_stretch_v2` (section 5: "unload_final_v2 (then unload_stretch_v2)"; section 6: the
  stretch camera on module and nest; section 8: "the stretch sets", reported, no bar): the same
  two stages in the stretch's distribution (ChainRunner(unload_stretch=True): the script in the
  set's env, a learned unload in its own run's env for evaluation with the stretch's distribution
  put in, as v4.2's scripts/evaluate_unload_v42.py ran `unload_stretch_v1`).

**The presentation seeds.** Section 6 gives `unload_dev_v2`'s episodes their own presentation
noise seeds in the set file; the one-shot unload sets carry none (v44_sets draws them for the dev
set only). Each episode's presentation here takes its seed from the set's own named spawn key
`<set>/noise_present` under the set's seed (v44_sets.noise_seeds, as the dev set's were drawn:
section 6, "each set's streams ... come from named spawn keys under its set seed"), episode i the
stream's i-th; checked distinct from the set's own noise seeds and recorded in each row and in the
output. (A question for the user, listed in docs/v4_4_code_notes_tools3.md.)

A real set runs only:
- whole (no --n), once (the output never overwritten; a run-once marker per set and actor in
  ~/scratch/logs/v44/oneshots/, created before any physics), the rendered judge, where an
  offscreen renderer can be made (v44_oneshot.renderer_problems, checked before the marker);
- at the APPROVED pre-registration at HEAD (its first line "Approved by the user on ...", no
  DRAFT/CANDIDATE banner, no marker), with the user's GO line "oneshots <40-hex commit>" in
  ~/scratch/logs/v44/GO_V44 naming HEAD or an ancestor, the pre-registration unchanged since that
  commit (the GO names the approved text);
- when the ledger (~/scratch/logs/v44/ledger.jsonl) lets it run: `unload_final_v2` when both
  skills are locked and no one-shot is read yet (section 5's order: it runs first);
  `unload_stretch_v2` after it (the same actor's `unload_final_v2` marker exists) and before the
  place's one-shots are recorded;
- for a policy, a run of the locked round, `cell_unload_v2_r<the ledger's locked round>_seed<s>`
  with s in 0, 1, 2 and `--seed s`, its final checkpoint, **verified file by file against the
  sha256 the ledger's lock recorded** (v44_ledger.verify_locked: final_model.zip,
  final_vecnormalize.pkl, env_config.yaml) before anything is loaded.
A REHEARSAL set (scripts/draw_v44_sets.py <set> --rehearsal) runs at any banner, any judge, any
--n, on its throwaway seed; its rows carry its REHEARSAL_ name, which the reader refuses.

  python scripts/evaluate_unload_final_v44.py eval_sets/unload_final_v2.json \\
      --actor run:runs/cell_unload_v2_r1_seed0@final --seed 0 --out <final_seed0.json>
  python scripts/evaluate_unload_final_v44.py eval_sets/unload_final_v2.json --actor script \\
      --out <final_script.json>
  python scripts/evaluate_unload_final_v44.py eval_sets/unload_stretch_v2.json \\
      --actor run:runs/cell_unload_v2_r1_seed0@final --seed 0 --out <stretch_seed0.json>
Run from a checkout holding runs/; MUJOCO_GL=egl for the rendered judge.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from polypanda.evaluation import v44_chain as vc  # noqa: E402
from polypanda.evaluation import v44_gates as vg  # noqa: E402
from polypanda.evaluation import v44_ledger as vl  # noqa: E402
from polypanda.evaluation import v44_oneshot as vo  # noqa: E402
from polypanda.evaluation import v44_sets as vs  # noqa: E402
from polypanda.training import v44_v42rule as vr  # noqa: E402

UNLOAD_SET = "unload_final_v2"
STRETCH_SET = "unload_stretch_v2"
SETS = (UNLOAD_SET, STRETCH_SET)
PRESENT_STREAM = "noise_present"
GO_FILE = vl.LOGS / "v44" / "GO_V44"
GO_KEY = "oneshots"                         # v44_ledger.go_point("oneshots")
MARKERS = vl.LOGS / "v44" / "oneshots"
JUDGES = ("render", "proxy")
RUN_RE = re.compile(r"^cell_unload_v2_r(?P<r>[123])_seed(?P<s>[012])$")


# --- no simulation ---------------------------------------------------------------------------
def present_seeds(data: dict) -> list[int]:
    """Episode i's presentation seed: the i-th of the set's named stream
    `<set>/noise_present` under the set's seed (v44_sets.noise_seeds)."""
    return vs.noise_seeds(int(data["seed"]), f"{data['set']}/{PRESENT_STREAM}",
                          len(data["episodes"]))


def set_problems(data: dict) -> list[str]:
    """Why `data` is not `unload_final_v2` or `unload_stretch_v2` as drawn (or a rehearsal of
    one): its set and kind, its name, its digest, its stretch mark, its size and seed (the real
    set's section 6's), its presentation seeds distinct from its own noise seeds."""
    name = data.get("set")
    if name not in SETS or data.get("kind") != "unload":
        return [f"set {name!r} ({data.get('kind')}): this evaluator runs {' and '.join(SETS)} "
                "only (the dev set is scripts/evaluate_unload_v44.py's)"]
    out = []
    reh = bool(data.get("rehearsal"))
    spec = vs.SETS[name]
    if reh:
        if data.get("name") != vs.REHEARSAL + name:
            out.append(f"a rehearsal named {data.get('name')!r}")
        out += vs.rehearsal_problems(int(data.get("seed", -1)))
    else:
        if data.get("name") != name:
            out.append(f"named {data.get('name')!r}, neither {name} nor a rehearsal")
        if (data.get("seed"), len(data.get("episodes") or [])) != (spec.seed, spec.n):
            out.append(f"seed {data.get('seed')} and {len(data.get('episodes') or [])} episodes, "
                       f"not section 6's {spec.seed} and {spec.n}")
    if bool(data.get("stretch")) != spec.stretch:
        out.append(f"stretch {bool(data.get('stretch'))}: {name} is drawn "
                   f"{'with' if spec.stretch else 'without'} the stretch's distribution")
    eps = data.get("episodes") or []
    if vs.digest_of(eps) != data.get("digest"):
        out.append("the digest does not match its episodes")
    if any("present_seed" in e for e in eps):
        out.append(f"episodes carry presentation seeds: not {name} as v44_sets draws it")
    if not out and eps:
        own = {int(e["noise_seed"]) for e in eps}
        if own & set(present_seeds(data)):
            out.append("a presentation seed equals one of the set's own noise seeds")
    return out


def ledger_state(ledger: Path, set_name: str = UNLOAD_SET) -> tuple[dict | None, list[str]]:
    """The ledger's state, and why `set_name` may not run now (section 5's order)."""
    try:
        st = vl.replay(vl.read_ledger(ledger))
    except ValueError as e:
        return None, [f"the ledger breaks the rules: {e}"]
    if set_name == UNLOAD_SET:
        why = vl.refusal(st, {"kind": "unload_oneshot", "verdict": "READ"})
        return st, ([f"the ledger: {why}"] if why else [])
    bad = []
    if not (st["place_v2"]["status"] == "locked" and st["unload_v2"]["status"] == "locked"):
        bad.append("the ledger: the one-shots run after both locks (section 5)")
    if "place_oneshot" in st["oneshots"] or "chain" in st["oneshots"]:
        bad.append("the ledger: section 5's order: unload_stretch_v2 runs after unload_final_v2 "
                   "and before the place's one-shots, which are recorded")
    return st, bad


def locked_round(ledger: Path, set_name: str = UNLOAD_SET) -> tuple[int | None, list[str]]:
    """The round unload v2 locked in (the ledger), and why the one-shot may not run now."""
    st, bad = ledger_state(ledger, set_name)
    if st is None:
        return None, bad
    u = st["unload_v2"]
    return (u["rounds_used"] if u["status"] == "locked" else None), bad


def run_dir_of(actor: str) -> Path:
    return Path(actor.removeprefix("run:").partition("@")[0].rstrip("/"))


def actor_problems(actor: str, seed: int | None, rnd: int | None) -> list[str]:
    """A policy on the real set: the locked round's seed-s run, its final checkpoint."""
    if actor == vc.SCRIPT:
        return [] if seed is None else ["--seed is a policy's (the script has none)"]
    path, _, which = actor.removeprefix("run:").partition("@")
    m = RUN_RE.match(Path(path.rstrip("/")).name)
    bad = []
    if which != "final":
        bad.append(f"{actor}: the final checkpoint (@final) is binding (section 0)")
    if m is None:
        bad.append(f"{actor}: not an unload v2 seed run (cell_unload_v2_r<r>_seed<s>)")
    else:
        if rnd is not None and int(m["r"]) != rnd:
            bad.append(f"{actor}: round {m['r']}, but unload v2 locked in round {rnd}")
        if seed is None or int(m["s"]) != seed:
            bad.append(f"{actor}: --seed {seed} is not the run's seed {m['s']}")
    return bad


def go_names_prereg(go_file: Path, root: Path = ROOT) -> list[str]:
    """The GO line "oneshots <commit>" names HEAD or an ancestor (v44_sets.go_problems), and the
    pre-registration has not changed since that commit (the GO names the approved text)."""
    bad = vs.go_problems(go_file, GO_KEY, root)
    if bad:
        return bad
    want = [ln.split()[1] for ln in go_file.read_text().splitlines()
            if len(ln.split()) == 2 and ln.split()[0] == GO_KEY][-1]

    def last(rev: str) -> str:
        return subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H", rev, "--",
                               vs.PREREG], capture_output=True, text=True).stdout.strip()
    at_go, at_head = last(want), last("HEAD")
    if not at_go or at_go != at_head:
        return [f"{vs.PREREG} changed after the GO's commit {want[:12]} (last changed at "
                f"{at_head[:12] or 'never'}): the GO does not name the text at HEAD"]
    return []


def run_problems(data: dict, a, text: str | None = None, root: Path = ROOT) -> list[str]:
    """Every refusal before any physics (empty: run)."""
    bad = set_problems(data)
    if Path(a.out).exists():
        bad.append(f"{a.out} exists (written once)")
    if a.actor != vc.SCRIPT and not a.actor.startswith("run:"):
        bad.append(f"actor {a.actor!r}: script or run:<path>@final")
    if data.get("rehearsal"):
        return bad
    name = data.get("set")
    if a.n:
        bad.append("the real set runs whole (no --n)")
    if a.judge != "render":
        bad.append(f"the real set is judged by the rendered rule (section 5), not {a.judge!r}")
    if text is None:
        from polypanda.evaluation.v44_place import prereg_at_head
        text = prereg_at_head(root)
    bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    bad += go_names_prereg(Path(a.go), root)
    st, why = ledger_state(Path(a.ledger), name)
    bad += why
    u = (st or {}).get("unload_v2") or {}
    rnd = u.get("rounds_used") if u.get("status") == "locked" else None
    a_bad = actor_problems(a.actor, a.seed, rnd)
    bad += a_bad
    if a.actor != vc.SCRIPT and not a_bad and st is not None and not why:
        bad += [f"the locked checkpoint: {b}"
                for b in vl.verify_locked(st, "unload_v2", a.seed, run_dir_of(a.actor))]
    if name == STRETCH_SET and not marker(a, UNLOAD_SET).exists():
        bad.append(f"section 5's order: {UNLOAD_SET} first ({marker(a, UNLOAD_SET)} is absent)")
    if marker(a, name).exists():
        bad.append(f"already run once: {marker(a, name)} ({marker(a, name).read_text().strip()})")
    return bad


def marker(a, set_name: str = UNLOAD_SET) -> Path:
    who = "script" if a.actor == vc.SCRIPT else f"seed{a.seed}"
    return Path(a.markers) / f"{set_name}_{who}.started"


def take_marker(a, head: str, set_name: str = UNLOAD_SET) -> None:
    """The run-once marker, created exclusively before any physics (FileExistsError if another
    run took it meanwhile)."""
    m = marker(a, set_name)
    m.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(m, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(f"{time.strftime('%F %T')} {a.actor} at {head} -> {a.out}\n")


def summarize(rows: list[dict], data: dict) -> dict:
    """The set's name and digest (the reader pairs on them), U1's counts on the unload alone (the
    bar against the script is the reader's; on the stretch set reported, no bar), the
    presentations reported."""
    import evaluate_unload_v44 as ev
    pres = ev.summarize(rows, data)["presentation"]
    fails: dict = {}
    for r in rows:
        if not r["success"]:
            fails[str(r["failure"])] = fails.get(str(r["failure"]), 0) + 1
    ok = sum(bool(r["success"]) for r in rows)
    if data.get("set") == STRETCH_SET:
        u1 = {"success": f"{ok}/{len(rows)}",
              "note": "the stretch set: reported, no bar (sections 5 and 8)"}
    else:
        u1 = {"success": f"{ok}/{len(rows)}", "min": vg.UNLOAD_FINAL_MIN_SUCCESS,
              "note": "judged by v44_gates unload-oneshot with the script's rows (McNemar)"}
    return {"set": data["name"], "set_digest": data["digest"], "n": len(rows), "success": ok,
            "failures": len(rows) - ok, "failure_kinds": dict(sorted(fails.items())),
            "U1_reported": u1, "presentation_reported": pres}


# --- the simulation --------------------------------------------------------------------------
def episodes_with_presentation(data: dict, n: int = 0) -> list[dict]:
    seeds = present_seeds(data)
    eps = [{**e, "present_seed": int(s)} for e, s in zip(data["episodes"], seeds, strict=True)]
    return eps[:n] if n else eps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set", help="unload_final_v2's or unload_stretch_v2's file (or a rehearsal's)")
    ap.add_argument("--actor", required=True, help="script, or run:<path>@final (unload v2)")
    ap.add_argument("--seed", type=int, help="the policy's training seed s")
    ap.add_argument("--judge", choices=JUDGES, default="render",
                    help="the presentation's judge (the real set: render)")
    ap.add_argument("--n", type=int, default=0, help="a rehearsal's first n episodes")
    ap.add_argument("--go", default=str(GO_FILE))
    ap.add_argument("--ledger", default=str(vl.LEDGER))
    ap.add_argument("--markers", default=str(MARKERS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    data = json.loads(Path(a.set).read_text())
    bad = run_problems(data, a)
    if not data.get("rehearsal"):            # one job, under the machine's slot (S5 v44-code5)
        bad += vr.under_slot_problems(what=f"the one-shot {data.get('set')}")
        bad = bad or vo.renderer_problems()
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    import evaluate_unload_v44 as ev
    import torch
    from evaluate_v42_dev_scripts import git_head
    torch.set_num_threads(1)
    head = git_head()
    name = data["set"]
    # the output's folder before the run-once marker: if it cannot be made, no marker is taken
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if not data.get("rehearsal"):
        try:
            take_marker(a, head, name)
        except FileExistsError:
            print(f"REFUSE: {marker(a, name)} appeared meanwhile (run once)")
            return 2
    t0 = time.time()
    runner = vc.ChainRunner(vc.ChainActors(a.actor, vc.SCRIPT), present_judge=a.judge,
                            unload_stretch=vs.SETS[name].stretch)
    eps = episodes_with_presentation(data, a.n)
    try:
        rows = ev.evaluate(runner, eps, log=lambda s: print(s, flush=True), part=a.out + ".part")
    finally:
        runner.close()
    rec = {k: v for k, v in runner.record.items() if k != "place"}
    what = ("U1's one-shot" if name == UNLOAD_SET else "the stretch set (reported, no bar)")
    res = {"what": f"{what}: unload {a.actor} on {data['name']} ({data['digest']}) through the "
                   "chain evaluator's first two stages: the unload, then section 5's scripted "
                   "presentation (scripts/evaluate_unload_final_v44.py)",
           "git": head, "actor": {"spec": a.actor, "kind": vc.unload_kind(a.actor),
                                  "seed": a.seed, "deterministic": True, **rec},
           "judge": a.judge, "one_shot": not data.get("rehearsal"),
           "present_seeds": {"stream": f"{data['set']}/{PRESENT_STREAM}",
                             "spawn_key": list(vs.spawn_key(f"{data['set']}/{PRESENT_STREAM}")),
                             "seed": int(data["seed"]),
                             "how": "episode i: the i-th of v44_sets.noise_seeds(seed, stream, n)"},
           "wall_s": round(time.time() - t0),
           **({"rehearsal": True, "not_the_set": data.get("not_the_set")}
              if data.get("rehearsal") else {}),
           "summary": summarize(rows, data), "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    Path(a.out + ".part").unlink(missing_ok=True)
    s = res["summary"]
    print(f"{s['success']}/{s['n']} unloaded; presented {s['presentation_reported']['presented']}, "
          f"failed {s['presentation_reported']['present_failed']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
