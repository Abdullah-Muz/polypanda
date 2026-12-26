"""The next version's week-1 check W2 (a DRAFT, not approved for training): does the unload's grip
rule let good grips through? The speed-matched scripted unload runs under the rule, aimed at the
middle of the start window and near both of its edges, and every hand-off is presented by the
cell's script (v44_chain.ChainRunner's presentation). Training-stream episodes, never a test set.

  python probes/grip_rule_check.py --commit <full hash> --out-dir <dir> [--resume] [--dry-run]
  python probes/grip_rule_check.py --lower 1 --commit <full hash> --out-dir <new dir>
  python probes/grip_rule_check.py --rehearsal --n 3 --seed0 990000 --out-dir <dir>

**Second version.** The first (commit b498e8b, 2026-12-25; start window -2.2 to -1.0 mm) missed: 9
of 200 normal and 5 of 100 low-edge grips were let go. The camera's error across the fingers makes
one finger touch first, and the hand then moves by up to 0.75 mm in height, either way, while they
close. The user chose the start window -1.5 to -0.8 mm after seeing that, the hold limits as they
were; this version runs it on fresh seeds, with the aims moved to match.

The groups: normal 200 (aim +0.5), low edge 100 (aim +0.35 mm), high edge 100 (aim +0.65 mm). The
aims are the script's (unload_g.GripAt); it closes 1.5 to 1.8 mm under them. **Refused**: an episode
in which any grip request was refused (height, pads, turn, speed) or any closed grip was let go by
the hold check. **Failed**: any other episode whose unload or presentation failed. Pass: normal at
most 3 refused and 3 failed; each edge at most 3 refused and 2 failed.

If only the high edge misses, and only on refusals, the top start limit and that group's aim come
down by 0.1 mm and the group runs again on fresh seeds (`--lower` 1, 2 or 3). Anything else is the
user's to decide. Reported, not judged: how far the hand rises while the fingers close, by tester,
and 100 of the curriculum's held training starts (more than 1 let go would mean a wrong aim)."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "probes"))

import window_place_check as wp  # noqa: E402

ENV = "configs/cell_unload_v2.yaml"        # v4.4's unload env; the rule is put on top of it
STEP_DOWN_MM, MAX_LOWER = 0.1, 3
HELD_START_M = -0.005                      # the held training starts: pulled 5 mm out of the seat
# name: (episodes, the script's aim mm, at most refused, at most failed)
GROUPS = {"normal": (200, 0.5, 3, 3), "low_edge": (100, 0.35, 3, 2), "high_edge": (100, 0.65, 3, 2)}
N_HELD = 100
SEED0, PRESENT0, HELD0 = 816000, 816400, 816800      # (the first version's: 810000-810899)
RERUN0 = 815000                            # --lower k: 200 seeds from RERUN0 + 200 (k - 1)
REFUSALS = ("refused_height", "refused_pad", "refused_yaw", "refused_reopening", "grip_moving",
            "hold_rejected_height", "hold_rejected_pad", "hold_rejected_yaw")
LOCK = Path.home() / ".cache" / "polypanda" / "grip_rule_check.lock"


# --- no simulation (tests/test_grip_rule_check.py) -----------------------------------------------
def rule(lower: int = 0) -> dict:
    """The grip rule's action fields (next_version_prereg_v2.md section 2), the top start limit
    lowered `lower` times."""
    if not 0 <= lower <= MAX_LOWER:
        raise ValueError(f"--lower {lower}: 0 to {MAX_LOWER}, then the user decides")
    return dict(grip_low=-0.0015, grip_high=round(-0.0008 - lower * STEP_DOWN_MM / 1000.0, 6),
                grip_pad=0.001, grip_speed=0.015, grip_yaw=float(np.radians(1.5)), grip_still=True,
                hold_low=-0.0022, hold_high=0.0, hold_pad=0.001, hold_yaw=float(np.radians(2.0)),
                reopen_steps=12, held_start_height=-0.00115)


def design(lower: int = 0, seed0: int | None = None, n: int | None = None) -> list[dict]:
    """The episodes. `seed0` and `n` (episodes a group) are a rehearsal's."""
    if lower:
        first = RERUN0 + 200 * (lower - 1)
        sizes, present0, held0 = {"high_edge": GROUPS["high_edge"][0]}, first + 100, None
    else:
        first, present0, held0 = SEED0, PRESENT0, HELD0
        sizes = {g: v[0] for g, v in GROUPS.items()}
    n_held = N_HELD
    if seed0 is not None:
        sizes, n_held = dict.fromkeys(sizes, n), n
        first, present0, held0 = seed0, seed0 + 400, None if lower else seed0 + 800
    rows = []
    for g, m in sizes.items():
        aim = GROUPS[g][1] - (lower * STEP_DOWN_MM if g == "high_edge" else 0.0)
        for _ in range(m):
            k = len(rows)
            rows.append({"i": k, "group": g, "aim_mm": round(aim, 3), "reset_seed": first + k,
                         "present_seed": present0 + k})
    if held0 is not None:
        rows += [{"i": len(rows) + k, "group": "held_start", "reset_seed": held0 + k}
                 for k in range(n_held)]
    return rows


def refused(row: dict) -> bool:
    return any(row["stats"].get(k, 0) for k in REFUSALS)


def failed(row: dict) -> bool:
    return not (row["success"] and (row.get("present") or {}).get("success"))


def spread(xs: list[float]) -> dict | None:
    if not xs:
        return None
    q = np.percentile(np.asarray(xs, float), [0, 10, 50, 90, 100])
    return {"n": len(xs), **{k: round(float(v), 3)
                             for k, v in zip(("min", "p10", "median", "p90", "max"), q, strict=True)}}


def group_table(rows: list[dict]) -> dict:
    ref = [r for r in rows if refused(r)]
    rest = [r for r in rows if not refused(r)]
    bad = [r for r in rest if failed(r)]

    def count(keys):
        return {k: v for k in keys if (v := sum(bool(r["stats"].get(k, 0)) for r in rows))}
    kinds: dict = {}
    for r in bad:
        k = r["failure"] if not r["success"] else f"present: {(r.get('present') or {}).get('failure')}"
        kinds[str(k)] = kinds.get(str(k), 0) + 1
    grips = [(r.get("tester"), g) for r in rows for g in r.get("grips", []) if g.get("hold")]
    rise = {t: spread([g["hold"]["height_mm"] - g["start"]["height_mm"] for u, g in grips
                       if t in (u, "all")]) for t in ("TA", "TB", "TC", "all")}
    return {"n": len(rows), "refused": len(ref), "failed": len(bad),
            "refused_and_failed": sum(failed(r) for r in ref),
            "episodes_by_refusal": count(REFUSALS), "failure_kinds": kinds,
            "start_height_mm": spread([g["start"]["height_mm"] for _, g in grips]),
            "hold_height_mm": spread([g["hold"]["height_mm"] for _, g in grips]),
            "rise_mm": rise}


def verdict(rows: list[dict], lower: int = 0, rehearsal: bool = False) -> dict:
    """PASS, LOWER TOP LIMIT, USER DECIDES, INCOMPLETE, or none for a rehearsal."""
    if rehearsal:
        return {"verdict": None, "why": ["a rehearsal"]}
    if [(r["i"], r["group"], r["reset_seed"]) for r in rows] != [
            (d["i"], d["group"], d["reset_seed"]) for d in design(lower)]:
        return {"verdict": "INCOMPLETE", "why": ["not the check's episodes, all of them, in order"]}
    why, only_top = [], True
    for g in (("high_edge",) if lower else GROUPS):
        t, (_, _, max_ref, max_bad) = group_table([r for r in rows if r["group"] == g]), GROUPS[g]
        if t["refused"] > max_ref:
            why.append(f"{g}: {t['refused']} refused, at most {max_ref}")
            only_top &= g == "high_edge"
        if t["failed"] > max_bad:
            why.append(f"{g}: {t['failed']} failed, at most {max_bad}")
            only_top = False
    if not why:
        return {"verdict": "PASS", "why": []}
    if only_top and lower < MAX_LOWER:
        return {"verdict": "LOWER TOP LIMIT", "why": why, "next": f"--lower {lower + 1}"}
    return {"verdict": "USER DECIDES", "why": why}


def held_table(rows: list[dict]) -> dict:
    return {"n": len(rows), "let_go": sum(bool(r["missed"]) for r in rows)}


def markdown(rows: list[dict], v: dict) -> str:
    out = ["| Group | Refused | Failed | Start height, mm | Rise while closing, mm |",
           "|---|---|---|---|---|"]

    def s(x):
        return "none" if x is None else f"{x['median']} ({x['min']} to {x['max']})"
    for g, (_, _, a, b) in GROUPS.items():
        rs = [r for r in rows if r["group"] == g]
        if rs:
            t = group_table(rs)
            out.append(f"| {g} | {t['refused']} of {t['n']} (at most {a}) | {t['failed']} "
                       f"(at most {b}) | {s(t['start_height_mm'])} | {s(t['rise_mm']['all'])} |")
    held = [r for r in rows if r["group"] == "held_start"]
    if held:
        t = held_table(held)
        out += ["", f"Held training starts let go (not judged): {t['let_go']} of {t['n']}."]
    out += ["", f"**Verdict:** {v['verdict'] or 'none'}"
            + (f" ({'; '.join(v['why'])})" if v["why"] else "")]
    return "\n".join(out) + "\n"


# --- the run -------------------------------------------------------------------------------------
class Rig:
    """The chain evaluator's scripted unload and presentation, the unload's env with the rule on."""

    def __init__(self, lower: int, judge: str) -> None:
        from polypanda.environments.cell_unload import (
            CellUnloadConfig,
            CellUnloadEnv,
            ScriptedUnloadPolicy,
        )
        from polypanda.evaluation import v44_chain as vc
        base = CellUnloadConfig.from_yaml(ROOT / ENV)
        self.train_cfg = replace(base, action=replace(base.action, **rule(lower)))
        cfg = self.train_cfg.for_evaluation()
        vc.ChainRunner._check_unload_config(cfg)
        self.runner = vc.ChainRunner(vc.ChainActors(vc.SCRIPT, vc.SCRIPT), present_judge=judge)
        self.runner.uenv.close()
        self.env = self.runner.uenv = CellUnloadEnv(cfg)
        vc.note_grip_rib(self.env)
        self.end_place = vc.unload_end_place
        self.script = ScriptedUnloadPolicy(cfg)
        self.held_env = None
        self.make_env = CellUnloadEnv

    def close(self) -> None:
        self.runner.close()
        if self.held_env is not None:
            self.held_env.close()

    def episode(self, d: dict) -> dict:
        if d["group"] == "held_start":
            return self.held(d)
        from polypanda.evaluation.cell_unload import run_actor
        from polypanda.evaluation.unload_g import GripAt
        env = self.env
        env.grip_rib = None
        env.reset(seed=d["reset_seed"])
        act = GripAt(self.script, d["aim_mm"])
        act.reset()
        o = run_actor(env, act)
        row = {**d, "tester": env.tester, "success": bool(o["success"]), "failure": o["failure"],
               "time_s": o["time_s"], "peak_force": o["peak_force"], "grips": o["grips"],
               "stats": {k: int(env.stats[k]) for k in (
                   *REFUSALS, "grip_requests", "first_request_accepted", "missed", "grasps")}}
        if row["success"]:
            row.update(self.end_place(env, env.grip_rib))
            row["belief_mm"] = [round(1000.0 * float(x), 3) for x in env.grip_belief]
            row["present"], _ = self.runner.present(env.tester, env.grip_belief, env.grip_rib,
                                                    d["present_seed"])
        return row

    def held(self, d: dict) -> dict:
        """One of training's held starts, in the training env; only its start is run."""
        if self.held_env is None:
            self.held_env = self.make_env(self.train_cfg)
        env = self.held_env
        env.reset(seed=d["reset_seed"], options={"start_height": HELD_START_M})
        gb = env.grip_belief if env.held else None
        return {**d, "tester": env.tester, "missed": int(env.stats["held_start_missed"]),
                "held": bool(env.held),
                "belief_mm": None if gb is None else [round(1000.0 * float(x), 3) for x in gb]}


def crashed(d: dict) -> dict:
    if d["group"] == "held_start":
        return {**d, "tester": None, "missed": 1, "held": False, "belief_mm": None, "crashed": True}
    return {**d, "tester": None, "success": False, "failure": "crashed", "grips": [], "stats": {},
            "crashed": True}


def run(plan: list[dict], header: dict, a) -> list[dict]:
    """The episodes, continuing the part file if there is one. An episode that raises is tried again
    by --resume; the second time it is recorded as failed."""
    part, notes = a.out_dir / "part.jsonl", a.out_dir / "crashes.jsonl"
    if part.exists():
        rows = wp.read_part(part, header)
    else:
        rows = []
        wp.write_once(part, json.dumps(header) + "\n")
    if len(rows) == len(plan):
        return rows
    rig, t0 = Rig(a.lower, a.judge), time.time()
    try:
        with open(part, "a", encoding="utf-8") as f:
            for d in plan[len(rows):]:
                try:
                    r = rig.episode(d)
                except Exception as e:
                    with open(notes, "a", encoding="utf-8") as g:
                        g.write(json.dumps({"i": d["i"], "error": f"{type(e).__name__}: {e}"}) + "\n")
                    if wp.crash_count(notes, d["i"]) < wp.CRASHES:
                        raise wp.EpisodeCrash(f"episode {d['i']}: {type(e).__name__}: {e}") from e
                    r = crashed(d)
                    rig.close()
                    rig = Rig(a.lower, a.judge)
                f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())
                rows.append(json.loads(json.dumps(r)))
                if d["group"] == "held_start":
                    what = "let go" if r["missed"] else "held"
                else:
                    what = ("REFUSED " if refused(r) else "") + (
                        "ok" if not failed(r) else str(r["failure"] or r["present"]["failure"]))
                print(r["i"], r["group"], r["tester"], what, f"{time.time() - t0:.0f}s", flush=True)
    finally:
        rig.close()
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", help="the full hash HEAD must be at (a real run)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lower", type=int, default=0, choices=range(MAX_LOWER + 1))
    ap.add_argument("--judge", choices=("render", "proxy"), default="render")
    ap.add_argument("--n", type=int, help="a rehearsal's episodes a group")
    ap.add_argument("--seed0", type=int, help="a rehearsal's first seed (it takes 900)")
    for f in ("--rehearsal", "--dry-run", "--resume"):
        ap.add_argument(f, action="store_true")
    a = ap.parse_args(argv)
    a.out_dir = a.out_dir.expanduser().resolve()
    state, bad = wp.git_head(), []
    if a.rehearsal:
        if a.n is None or a.seed0 is None or not 1 <= a.n <= 100:
            bad.append("a rehearsal names --seed0 and --n (1 to 100)")
        else:
            bad += wp.seed_problems(a.seed0, 900, True)
    elif a.n is not None or a.seed0 is not None or a.judge != "render":
        bad.append("--n, --seed0 and --judge proxy are a rehearsal's")
    plan = [] if bad else design(a.lower, a.seed0, a.n)
    if not a.rehearsal:
        for k in ("reset_seed", "present_seed"):
            for s in sorted({r[k] for r in plan if k in r}):
                bad += wp.seed_problems(s, 1)
    bad += wp.code_problems(a.commit, state, a.rehearsal)
    if (a.out_dir / "part.jsonl").exists() and not a.resume:
        bad.append(f"{a.out_dir} holds a part: --resume continues it")
    bad += [f"{a.out_dir / f} exists: written once" for f in ("summary.json", "table.md")
            if (a.out_dir / f).exists()]
    now = wp.machine_problems()
    header = {"what": ("REHEARSAL, not a reading: " if a.rehearsal else "")
              + "the next version's week-1 check W2 (grip_rule_check)",
              "env": ENV, "rule": rule(a.lower), "lower": a.lower, "judge": a.judge,
              "rehearsal": a.rehearsal, "plan_sha256": wp.sha16(json.dumps(plan).encode()),
              "script_sha256": wp.sha16(Path(__file__).read_bytes()), "git": state["commit"],
              "changed_code": state["changed_code"]}
    header = json.loads(json.dumps(header))
    print(json.dumps(header, indent=1), f"\n{len(plan)} episodes -> {a.out_dir}")
    if a.dry_run:
        print(*(f"now: {x}" for x in now), sep="\n")
    if bad or (now and not a.dry_run):
        print("REFUSE:\n  " + "\n  ".join(bad + now))
        return 2
    if a.dry_run:
        print("DRY RUN: the inputs are fine; nothing run")
        return 0
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("REFUSE: another grip_rule_check is running")
            return 2
        import torch
        torch.set_num_threads(1)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        try:
            rows = run(plan, header, a)
        except ValueError as e:                            # (the part file's: see wp.read_part)
            print(f"REFUSE: {e}")
            return 2
        except wp.EpisodeCrash as e:
            print(f"CRASHED: {e}\nNothing is lost; --resume tries that episode again")
            return 3
        v = verdict(rows, a.lower, a.rehearsal)
        tables = {g: group_table([r for r in rows if r["group"] == g])
                  for g in GROUPS if any(r["group"] == g for r in rows)}
        held = [r for r in rows if r["group"] == "held_start"]
        wp.write_once(a.out_dir / "summary.json", json.dumps(
            {**header, **v, "tables": tables, "held_start": held_table(held)}, indent=1))
        text = ("**REHEARSAL, not a reading.**\n\n" if a.rehearsal else "") + markdown(rows, v)
        wp.write_once(a.out_dir / "table.md", text)
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
