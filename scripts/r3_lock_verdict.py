"""v4.2 unload round 3: a DRAFT of the lock decision's reading, for the user to approve. It is never
a lock: it writes a markdown and a JSON draft and touches nothing else (no config, no lock file, no
one-shot).

The rule (docs/v4_2_targets.md section 4.3 on v42-unload-r2: round 3's rule, 0713235, as amended on
2026-12-10 for model C; docs/v4_2_unload_r3.md section 8):
- **All or none:** the three seeds' `@final` checkpoints lock together, or none does.
- **(a)** every seed meets U1 on `unload_dev_v1`: `summary.paired_with_script.U1.met` in its
  scripts/evaluate_unload_policy_dev.py output (`dev_r3b_seed{s}.json`).
- **(b)** the place-gap replay on round 3's rows does not fire under **model C**
  (probes/place_gap_replay.py's `judge`, docs/v4_2_cell.md section 10.3's T1/T2, per seed; key
  `seed{s}_C`). Models E and I are reported beside it and do not decide.
- U2 and U3 are recorded and do not block.
- If (a) fails for any seed, or the replay fires under C for any seed: no lock; the unload stays
  scripted for v4.2 (no round 4, no one-shot).

The reading:
- **NO LOCK** as soon as any seed's evidence fails (a) or (b): all or none, so the other seeds
  cannot change it (as round 2's seed 1 decided round 2).
- **INCOMPLETE** while any seed's evidence is missing or inconsistent and nothing has failed.
- **LOCK (for approval)** only with all three seeds' dev reads meeting U1 and all three model-C
  judgements not firing, each judgement built from that seed's own dev file (the replay runs'
  `unload_digest` equals the dev file's sha256 prefix, when --runs is given).

2026-12-11 (the user): part (b) is judged under **model Cb**, model C with the place's input taken
from the cell's belief at the grip (`grip_belief_mm`; probes/place_gap_replay.py, key
`seed{s}_Cb`). Model C on `in_hand_mm`, E and I are reported beside it and do not decide
(`--decides C` gives the earlier reading). Round 3's seeds are `cell_unload_r3b2_seed{s}` (the
second B pilot's variant), the default run name.

  python scripts/r3_lock_verdict.py [--dev 0=<json> ...] [--judge <json> ...] [--runs <dir>]
      [--run-name cell_unload_r3b2_seed{s}] [--decides Cb|C] [--out-md <md>] [--out-json <json>]
Exit code: 0 LOCK (draft), 1 NO LOCK, 2 INCOMPLETE. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
SEEDS = (0, 1, 2)
MODELS = ("E", "I", "C", "Cb")
DECIDES = "Cb"                       # the user, 2026-12-11 (C on 2026-12-10; E before that)
DEV_SET, DEV_N = "unload_dev_v1", 200
LOGS = HOME / "scratch" / "logs" / "v42_unload_r3"
POST = HOME / "scratch" / "logs" / "v42_r3_post"
RUNS = ROOT / "results" / "v4" / "v42_r3_post" / "place_gap"
RUN_NAME = "cell_unload_r3b2_seed{s}"


def rule(decides: str) -> str:
    what = {"C": "model C (the clamped place, its input from in_hand_mm; 2026-12-10)",
            "Cb": "model Cb (the clamped place, its input from the cell's grip belief "
                  "grip_belief_mm; the user, 2026-12-11)"}[decides]
    return ("docs/v4_2_targets.md 4.3 (0713235), as amended: (a) every seed meets U1 on "
            "unload_dev_v1; (b) the place-gap replay on round 3's rows does not fire under "
            f"{what}; all three seeds or none; U2/U3 recorded, not blocking")


def sha(path: Path, k: int = 16) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:k]


def read_dev(path: Path | None, s: int, run_name: str) -> dict:
    """One seed's dev read: U1 (the rule's), U2 and U3 (recorded), and what is wrong with it."""
    out: dict = {"file": str(path) if path else None, "problems": []}
    if path is None or not path.exists():
        out["problems"].append("missing")
        return out
    if Path(str(path) + ".part").exists():
        out["problems"].append("a .part file exists (the eval did not finish)")
    raw = path.read_bytes()
    d = json.loads(raw)
    out["sha256_16"] = hashlib.sha256(raw).hexdigest()[:16]
    s_ = d.get("summary", {})
    name = run_name.format(s=s)
    what = str(d.get("what", ""))
    if not what.startswith(f"{name}@final "):
        out["problems"].append(f"not {name}@final: {what[:60]!r}")
    if set(re.findall(r"\bunload_[a-z]+_v\d+\b", what)) != {DEV_SET} or s_.get("set") != DEV_SET:
        out["problems"].append(f"not on {DEV_SET}")
    if s_.get("n") != DEV_N:
        out["problems"].append(f"n {s_.get('n')}, not {DEV_N}")
    if d.get("which") != "final":
        out["problems"].append(f"which {d.get('which')!r}, not final")
    if "dirty" in str(d.get("git", "")):
        out["problems"].append(f"evaluated from a dirty tree ({d.get('git')})")
    p = s_.get("paired_with_script", {})
    u1 = p.get("U1", {})
    if "met" not in u1:
        out["problems"].append("no paired_with_script.U1.met")
    out.update({
        "what": what, "git": d.get("git"), "run": d.get("run"),
        "U1_met": u1.get("met"), "policy_success": p.get("policy_success"),
        "script_success": p.get("script_success"), "failures": u1.get("failures"),
        "allowed": u1.get("allowed_on_this_set"), "only_policy": u1.get("only_policy_failed"),
        "only_script": u1.get("only_script_failed"), "mcnemar_p": u1.get("mcnemar_exact_p"),
        "failure_kinds": s_.get("policy", {}).get("failures"),
        "U2_met": p.get("U2_time", {}).get("met"),
        "U2_median_s": p.get("U2_time", {}).get("all", {}).get("median_s"),
        "U2_ci95_s": p.get("U2_time", {}).get("all", {}).get("ci95_s"),
        "U3_met": p.get("U3_nest_force_p90", {}).get("met"),
        "U3_ratio": p.get("U3_nest_force_p90", {}).get("policy_over_script"),
        "dev_read": p.get("dev_read"),
        "script_rerun_rows_differ": s_.get("script_rerun_rows_differ"),
        "fingers_z_median_abs": (s_.get("in_hand_at_handoff", {}).get("policy", {})
                                 .get("along_fingers_z_mm", {}).get("abs_p50_p90_max")),
        "pads_x_median_abs": (s_.get("in_hand_at_handoff", {}).get("policy", {})
                              .get("along_pads_x_mm", {}).get("abs_p50_p90_max")),
        "belief_x_at_grip": s_.get("cell_belief_at_grip", {}).get("policy")})
    return out


def merge_judges(paths: list[Path]) -> tuple[dict, list[str]]:
    """The judgements (`seeds` entries, keyed seed{s}_{m}) of every judge file that exists; the
    same key twice with different values is a problem."""
    got: dict = {}
    problems: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        if j.get("rule") != "docs/v4_2_cell.md section 10.3":
            problems.append(f"{p}: not the section 10.3 judge")
        for k, v in j.get("seeds", {}).items():
            if k in got and got[k][0] != v:
                problems.append(f"{k} differs between {got[k][1]} and {p}")
            got[k] = (v, str(p))
    return {k: {**v, "judge_file": f} for k, (v, f) in got.items()}, problems


def digest_problems(runs: Path, s: int, dev_sha16: str | None) -> dict[str, list[str]]:
    """Per model: the replay runs of seed s must be built from this dev file (unload_digest)."""
    out: dict[str, list[str]] = {}
    for m in MODELS:
        bad = []
        for actor in ("policy", "script"):
            f = runs / f"{actor}_seed{s}_{m}.json"
            if not f.exists():
                bad.append(f"{f.name} missing")
                continue
            r = json.loads(f.read_text())
            if r.get("seed") != s or r.get("model") != m or r.get("actor") != actor:
                bad.append(f"{f.name}: seed/model/actor {r.get('seed')}/{r.get('model')}/"
                           f"{r.get('actor')}")
            if dev_sha16 is None or r.get("unload_digest") != dev_sha16:
                bad.append(f"{f.name}: unload_digest {r.get('unload_digest')} is not the dev "
                           f"file's {dev_sha16}")
        out[m] = bad
    return out


def checkpoint(run: str | None) -> dict | None:
    """What a lock commit would name (read only): sha256 prefixes and the training commit."""
    if not run or not Path(run).exists():
        return None
    r = Path(run)
    out = {}
    for f in ("final_model.zip", "final_vecnormalize.pkl", "env_config.yaml"):
        out[f] = sha(r / f) if (r / f).exists() else None
    meta = r / "metadata.yaml"
    if meta.exists():
        m = re.search(r"^git:\s*\n\s+commit:\s*(\S+)\s*\n\s+dirty:\s*(\S+)", meta.read_text(),
                      flags=re.M)
        out["training_commit"] = m.group(1)[:12] if m else None
        out["training_dirty"] = m.group(2) if m else None
    return out


def verdict(devs: dict[int, dict], judged: dict, digests: dict[int, dict] | None,
            judge_problems: list[str], decides: str = DECIDES) -> dict:
    seeds: dict = {}
    fails, gaps = [], list(judge_problems)
    for s in SEEDS:
        d = devs[s]
        rep = {m: judged.get(f"seed{s}_{m}") for m in MODELS}
        a = d.get("U1_met")
        c = rep[decides]
        seeds[s] = {"dev": d, "replay": rep,
                    "digest_problems": digests[s] if digests is not None else "not checked"}
        if d["problems"]:
            gaps.append(f"seed {s} dev: {'; '.join(d['problems'])}")
        elif a is False:
            fails.append(f"seed {s} misses U1 on {DEV_SET} ({d.get('policy_success')}, "
                         f"{d.get('failures')} failures of {d.get('allowed')} allowed; McNemar "
                         f"{d.get('only_policy')}/{d.get('only_script')}, p {d.get('mcnemar_p')})")
        if c is None:
            gaps.append(f"seed {s}: no model-{decides} judgement (seed{s}_{decides})")
        else:
            dig_bad = digests[s][decides] if digests is not None else []
            if dig_bad:
                gaps.append(f"seed {s} model {decides} runs: {'; '.join(dig_bad)}")
            elif c.get("fires"):
                fails.append(f"seed {s}: the replay fires under model {decides} (net loss "
                             f"{c.get('net_loss')}, T1 {c.get('T1')}, T2 {c.get('T2')}; policy "
                             f"{c.get('policy_success')}/{c.get('n')}, script "
                             f"{c.get('script_success')})")
        if d.get("script_rerun_rows_differ"):
            gaps.append(f"seed {s}: the script's rerun differs from its committed rows "
                        f"({d['script_rerun_rows_differ'][:10]}); the rule is silent, for the user")
    if fails:
        reading = "NO LOCK"
    elif gaps:
        reading = "INCOMPLETE"
    else:
        reading = "LOCK"
    return {"reading": reading, "rule": rule(decides), "decides": decides, "fails": fails,
            "gaps": gaps, "seeds": seeds,
            "part_a": {s: devs[s].get("U1_met") for s in SEEDS},
            "part_b_fires": {s: (seeds[s]["replay"][decides] or {}).get("fires")
                             for s in SEEDS}}


def _yn(v) -> str:
    return "yes" if v is True else "no" if v is False else "-"


def markdown(res: dict, title: str) -> str:
    r = res["reading"]
    head = {
        "LOCK": "**The rule reads LOCK** for all three seeds' `@final` checkpoints. This is a "
                "draft for the user's approval, not a lock: the lock commit, "
                "`configs/cell_locks.yaml` (`unload`) and `unload_final_v1`'s one-shot are "
                "separate steps, after approval.",
        "NO LOCK": "**The rule reads NO LOCK.** If the user confirms: nothing is locked, no "
                   "one-shot runs, there is no round 4, and the unload stays scripted for v4.2 "
                   "(every v4.2 cell takes the speed-matched scripted unload).",
        "INCOMPLETE": "**INCOMPLETE: no reading yet.** Some evidence is missing or inconsistent, "
                      "and nothing has failed so far.",
    }[r]
    L = [f"# {title}: DRAFT (not a lock; for the user's approval)", "",
         f"Written by `scripts/r3_lock_verdict.py`. The rule: {res['rule']}.", "", head, ""]
    if res["fails"]:
        L += ["**Failing:**", *[f"- {x}" for x in res["fails"]], ""]
    if res["gaps"]:
        L += ["**Missing or inconsistent:**", *[f"- {x}" for x in res["gaps"]], ""]
    L += ["## Part (a): U1 on `unload_dev_v1` (decides; U2 and U3 recorded)", "",
          "| Seed | Success | Failures (allowed) | McNemar policy-only / script-only, p | **U1** | "
          "U2 (median, CI) | U3 (p90 ratio) | Dev read | sha256 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, v in res["seeds"].items():
        d = v["dev"]
        if d["problems"] and "missing" in d["problems"]:
            L.append(f"| {s} | missing | | | - | | | | |")
            continue
        L.append(f"| {s} | {d.get('policy_success')} | {d.get('failures')} ({d.get('allowed')}) "
                 f"| {d.get('only_policy')} / {d.get('only_script')}, {d.get('mcnemar_p')} | "
                 f"**{_yn(d.get('U1_met'))}** | {_yn(d.get('U2_met'))} ({d.get('U2_median_s')} s, "
                 f"{d.get('U2_ci95_s')}) | {_yn(d.get('U3_met'))} ({d.get('U3_ratio')}) | "
                 f"{d.get('dev_read')} | `{d.get('sha256_16')}` |")
    dec = res["decides"]
    others = ", ".join(m for m in MODELS if m != dec)
    L += ["", f"## Part (b): the place-gap replay (model {dec} decides; {others} reported)", "",
          "| Seed | Model | Policy places | Net loss (lost / won) | T1 | Script places | "
          "Policy-only / script-only, p | T2 (already significant) | Fires | Decides |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in res["seeds"].items():
        for m in MODELS:
            j = v["replay"][m]
            if j is None:
                L.append(f"| {s} | {m} | missing | | | | | | | {'yes' if m == dec else 'no'} |")
                continue
            vs = j.get("vs_script", {})
            L.append(f"| {s} | {m} | {j.get('policy_success')} / {j.get('n')} | "
                     f"{j.get('net_loss')} ({j.get('lost')} / {j.get('won')}) | {_yn(j.get('T1'))} "
                     f"| {j.get('script_success')} | {vs.get('only_policy')} / "
                     f"{vs.get('only_script')}, {vs.get('p')} | {_yn(j.get('T2'))} "
                     f"({_yn(j.get('T2_already_significant'))}) | **{_yn(j.get('fires'))}** | "
                     f"{'**yes**' if m == dec else 'no'} |")
    L += ["", "## Beside it (no bar)", ""]
    for s, v in res["seeds"].items():
        d = v["dev"]
        if "missing" in d["problems"]:
            continue
        L.append(f"- Seed {s}: failure kinds {d.get('failure_kinds')}; |z| along the fingers "
                 f"p50/p90/max {d.get('fingers_z_median_abs')} mm; true |x| along the pads "
                 f"{d.get('pads_x_median_abs')} mm; the cell's belief x at the grip "
                 f"{d.get('belief_x_at_grip')}; checkpoint {v.get('checkpoint')}; replay digest "
                 f"check {v['digest_problems'] if v['digest_problems'] else 'not checked'}.")
    L += ["", "Nothing here is a lock. The user approves or rejects the reading above."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", nargs="+", default=None, help="s=<dev json>, per seed")
    ap.add_argument("--judge", nargs="+", type=Path, default=None, help="judge JSONs")
    ap.add_argument("--runs", type=Path, default=RUNS, help="the replay runs (digest check)")
    ap.add_argument("--no-digest-check", action="store_true")
    ap.add_argument("--run-name", default=RUN_NAME)
    ap.add_argument("--decides", choices=("Cb", "C"), default=DECIDES,
                    help="the model part (b) is judged under (Cb, the user's of 2026-12-11)")
    ap.add_argument("--title", default="v4.2 unload round 3: the lock rule's reading")
    ap.add_argument("--out-md", type=Path, default=POST / "r3_verdict_draft.md")
    ap.add_argument("--out-json", type=Path, default=POST / "r3_verdict_draft.json")
    a = ap.parse_args()
    v = re.sub(r"_seed$", "", a.run_name.split("{s}")[0].removeprefix("cell_unload_"))
    dev_paths = {s: LOGS / f"dev_{v}_seed{s}.json" for s in SEEDS}
    for x in a.dev or []:
        s, _, p = x.partition("=")
        dev_paths[int(s)] = Path(p)
    judges = a.judge if a.judge is not None else [
        RUNS / f"judge{c}_seed{s}.json" for s in SEEDS for c in ("", "_C", "_Cb")]
    devs = {s: read_dev(dev_paths[s], s, a.run_name) for s in SEEDS}
    judged, jprob = merge_judges(judges)
    digests = None if a.no_digest_check else {
        s: digest_problems(a.runs, s, devs[s].get("sha256_16")) for s in SEEDS}
    res = verdict(devs, judged, digests, jprob, a.decides)
    for s in SEEDS:
        res["seeds"][s]["checkpoint"] = checkpoint(devs[s].get("run"))
    res["inputs"] = {"dev": {s: str(p) for s, p in dev_paths.items()},
                     "judges": [str(p) for p in judges], "runs": None if digests is None
                     else str(a.runs)}
    res["draft"] = "for the user's approval; not a lock"
    for p, text in ((a.out_md, markdown(res, a.title)),
                    (a.out_json, json.dumps(res, indent=1, default=str))):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text)
        tmp.replace(p)
    print(f"{res['reading']}: {a.out_md}")
    for x in res["fails"] + res["gaps"]:
        print(f"  - {x}")
    return {"LOCK": 0, "NO LOCK": 1}.get(res["reading"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
