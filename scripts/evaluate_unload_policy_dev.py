"""v4.2: a learned unload policy on the unload's DEVELOPMENT set, paired with the speed-matched
script (docs/v4_2_unload_r1.md).

**The development set only** (`unload_dev_v1`). `the_set` refuses every other name, the one-shot
sets `unload_final_v1` and `unload_stretch_v1` first among them, before a policy is loaded; the
set is then read through evaluate_v42_dev_scripts.load_dev, which checks its digest and refuses
the final and stretch sets again. Each episode is run from its own noise seed
(`env.reset(seed=ep["noise_seed"], options={"episode": ep})`), as the script's run
(results/v4/v42_sets/unload_dev.json: ScriptedUnloadPolicy through the env's action layer,
fast_scripts, the 15 s budget). The policy is deterministic, in its own run's env (the run's
env_config.yaml, for_evaluation: no curriculum, no training-only stretch camera), and judged by
the env's U1 rule, as the script: out and held in the carry posture, no jam, not cocked over 2 deg
in the hand, nest force never over 50 N at any 2 ms step, within 15 s.

Paired with the script on the same episodes, as the targets (docs/v4_2_targets.md sections 3 and
4.3), read on the dev set:
- U1 reliable: the failures (the final set's "at least 297/300" scaled: at most 1 % of the
  episodes, 2 of 200) and not significantly more than the script's (exact McNemar on the
  discordant episodes); jams, cocked and over-50 N episodes counted apart.
- U2 faster: the paired median of (policy - script) time over the episodes both succeed on, at
  most -0.5 s, its 95 % bootstrap interval wholly below 0.
- U3 gentler: the nest force's p90 (2 ms, the whole unload) at least 20 % under the script's,
  the paired bootstrap interval of the difference excluding 0.
- The dev read per run: win (U1 and U2 or U3), tie (U1, no win), miss (U1 fails).
Bootstrap: 10,000 resamples of the paired episodes, numpy default_rng(20261204), as
scripts/place_v42_report.py.

**The module's place in the hand at the hand-off** (a measurement, no gate; asked 2026-12-08 after
the cell check found the locked learned place failing when the module sits more than about 3 mm
off-centre in the hand while the cell believes it centred). After every episode the module's
centre in the TCP frame (CellUnloadEnv.in_hand, at the episode's end: the carry posture, where the
unload hands the module to the cell) is kept in the row as `in_hand_mm` [x, y, z]: x along the
pads, y across them (the fingers' closing axis), z along the fingers (the hand's axis). The cell's
belief after an unload is the module centred: at the TCP (sensing.in_hand_from_grasp of a grasp
aimed at the believed centre; y is taken as centred by construction), so each value is the true
place against the belief. `in_hand_summary` reads the successful unloads: per axis the signed
median and the |value|'s p50/p90/max, the distance off the hand's axis (hypot(x, y), the cell
check's and the outcome's `offset_mm`), the tilt in the hand, and the counts over 3 mm. The
committed script rows hold only offset_mm and height_mm, so with a run the evaluator also runs the
script again on the same episodes in the same env (`--no-script-rerun` skips it); its rerun rows
must be its committed ones (`script_rerun_rows_differ`), and the pairing still uses the committed
rows.

**The cell's in-hand belief at the grip** (added 2026-12-10 for the unload's round 3,
docs/v4_2_unload_r3.md section 7; additive: every earlier field and value is unchanged). Each row
also keeps `grip_belief_mm` [x, y, z]: the belief the last grip that held leaves in the cell
(sensing.in_hand_from_grasp with the camera estimate the grip aimed by; CellUnloadEnv's outcome),
the input the place takes; None if no grip held. `summary.cell_belief_at_grip` reads its x along
the pads over the successful unloads, for the policy and the script's rerun.

  uv run python scripts/evaluate_unload_policy_dev.py <run_dir> --out <json>
      [--which final|best|<steps>] [--n 10] [--no-script-rerun]
  # the plumbing check: the env's scripted unload as the actor, in configs/cell_unload_r1.yaml's
  # env for evaluation (or another round's, --env), must give the script's own rows; round 2's
  # env (its grip stillness rule) is checked so on the whole set before any round-2 policy is
  # paired with those rows
  uv run python scripts/evaluate_unload_policy_dev.py --check-script [--env <yaml>] --n 3 \\
      --out <json>

Paths may be relative to the current directory; nothing else depends on it.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from evaluate_place_policy_dev import mcnemar_exact
from evaluate_v42_dev_scripts import DEV, ROOT, UNLOAD_KEYS, dump, git_head, load_dev, q3

SCRIPT = ROOT / "results" / "v4" / "v42_sets" / "unload_dev.json"
R1_ENV = ROOT / "configs" / "cell_unload_r1.yaml"
BOOT_SEED = 20261204
# what a row compares exactly in the --check-script check (every measure of the outcome)
CHECK_KEYS = tuple(k for k in UNLOAD_KEYS if k != "return")
IN_HAND_OVER_MM = 3.0     # the cell check's: the locked place fails beyond about 3 mm off-centre
IN_HAND_BELIEF = ("the module centred in the hand: its centre at the TCP (x along the pads, y "
                  "across them, z along the fingers, all 0)")


def the_set(name: str) -> dict:
    """The unload's development set, and nothing else: the one-shot sets (unload_final_v1,
    unload_stretch_v1) run once, after a lock, by their own evaluator."""
    if name != DEV["unload"]:
        raise ValueError(f"{name}: this evaluator runs {DEV['unload']} only (the final and "
                         "stretch sets are one-shot, after the lock)")
    return load_dev(name)


def load_policy(run: Path, which: str):
    """The run's policy (deterministic): its final or best model, or a checkpoint by steps."""
    from stable_baselines3 import PPO
    if which in ("final", "best"):
        mz, vn = run / f"{which}_model.zip", run / f"{which}_vecnormalize.pkl"
    else:
        mz = run / "checkpoints" / f"model_{which}_steps.zip"
        vn = run / "checkpoints" / f"model_vecnormalize_{which}_steps.pkl"
    model = PPO.load(mz, device="cpu")
    norm = pickle.load(open(vn, "rb"))
    mean, var, eps_, clip = norm.obs_rms.mean, norm.obs_rms.var, norm.epsilon, norm.clip_obs

    def act(obs):
        x = np.clip((obs - mean) / np.sqrt(var + eps_), -clip, clip).astype(np.float32)
        return model.predict(x, deterministic=True)[0]

    return act


def actor_summary(rows: list[dict], horizon: int) -> dict:
    """One actor's measures on the set, as evaluate_v42_dev_scripts.unload gives the script's."""
    from polypanda.evaluation.cell_pick import rate
    n = len(rows)
    fails: dict = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    testers = sorted({r["tester"] for r in rows})
    ok = [r for r in rows if r["success"]]
    return {
        "n": n,
        "success": rate(len(ok), n),
        "failures": fails,
        "failed_episodes": [{k: r[k] for k in ("i", "tester", "failure", "time_s", "peak_force",
                                               "tilt_deg", "stretch_mm", "held", "out",
                                               "finished", "steps")}
                            for r in rows if not r["success"]],
        "by_tester": {t: f"{sum(bool(r['success']) for r in rows if r['tester'] == t)}/"
                         f"{sum(r['tester'] == t for r in rows)}" for t in testers},
        "time_s_p50_p90_max": {"all": q3([r["time_s"] for r in rows]),
                               "successes": q3([r["time_s"] for r in ok]),
                               **{t: q3([r["time_s"] for r in rows if r["tester"] == t])
                                  for t in testers}},
        "nest_force_n_p50_p90_max": q3([r["peak_force"] for r in rows]),
        "nest_force_held_n_p50_p90_max": q3([r["peak_force_held"] for r in rows]),
        "nest_force_50ms_n_p50_p90_max": q3([r["peak_force_ctl"] for r in rows]),
        "nest_force_over_30_50": [sum(r["peak_force"] > 30 for r in rows),
                                  sum(r["peak_force"] > 50 for r in rows)],
        "tilt_in_hand_deg_p50_p90_max": q3([r["tilt_deg"] for r in rows]),
        "tilt_in_nest_deg_p50_p90_max": q3([r["tilt_in_nest_deg"] for r in rows]),
        "weld_stretch_mm_p50_p90_max": q3([r["stretch_mm"] for r in rows]),
        "jammed_cocked_over50": [sum(r["stretch_mm"] > 2.0 for r in rows),
                                 sum((r["tilt_deg"] or 0.0) > 2.0 for r in rows),
                                 sum(r["peak_force"] > 50.0 for r in rows)],
        "grip_closes_p50_max": [float(np.median([r["grip_closes"] for r in rows])),
                                int(max(r["grip_closes"] for r in rows))] if rows else None,
        "peak_arm_force_n_p50_p90_max": q3([r["peak_arm_force"] for r in rows]),
        "over_budget_steps": sum(r["steps"] > horizon for r in rows),
        "grip_refused_moving_episodes": sum(bool(r.get("grip_moving")) for r in rows),
    }


def in_hand_mm(env, out: dict) -> list[float] | None:
    """The held module's centre in the TCP frame now (mm: x along the pads, y across, z along
    the fingers), or None if it is not held."""
    if not out.get("held"):
        return None
    return [round(float(v) * 1000, 4) for v in env.in_hand()]


def in_hand_summary(rows: list[dict]) -> dict:
    """The module's place in the hand at the hand-off over the successful unloads (rows with
    `in_hand_mm`), against the cell's belief (IN_HAND_BELIEF): per axis the signed median and
    the |value|'s p50/p90/max with the count over IN_HAND_OVER_MM, the distance off the hand's
    axis (hypot(x, y)), the tilt in the hand; the successful episodes over 3 mm listed."""
    ok = [r for r in rows if r["success"] and r.get("in_hand_mm") is not None]
    lim = IN_HAND_OVER_MM
    if not ok:
        return {"n": 0}
    xyz = np.array([r["in_hand_mm"] for r in ok], dtype=float)
    axis = np.hypot(xyz[:, 0], xyz[:, 1])

    def one(v):
        return {"median_signed": round(float(np.median(v)), 3), "abs_p50_p90_max": q3(np.abs(v)),
                f"over_{lim:g}mm": int(np.sum(np.abs(v) > lim))}

    pads, fingers = np.abs(xyz[:, 0]) > lim, np.abs(xyz[:, 2]) > lim
    return {
        "n": len(ok),
        "along_pads_x_mm": one(xyz[:, 0]),
        "across_y_mm": one(xyz[:, 1]),
        "along_fingers_z_mm": one(xyz[:, 2]),
        "off_axis_mm": {"p50_p90_max": q3(axis), f"over_{lim:g}mm": int(np.sum(axis > lim))},
        f"pads_or_fingers_over_{lim:g}mm": int(np.sum(pads | fingers)),
        "tilt_in_hand_deg": {"p50_p90_max": q3([r["tilt_deg"] for r in ok]),
                             "over_1deg": sum((r["tilt_deg"] or 0.0) > 1.0 for r in ok)},
        f"episodes_over_{lim:g}mm": [
            {"i": r["i"], "tester": r["tester"], "in_hand_mm": r["in_hand_mm"],
             "tilt_deg": r["tilt_deg"]}
            for r, p, f, a in zip(ok, pads, fingers, axis, strict=True) if p or f or a > lim],
    }


def belief_summary(rows: list[dict]) -> dict:
    """The cell's in-hand belief at the grip along the pads (`grip_belief_mm` x, mm) over the
    successful unloads: the signed median, |x|'s p50/p90/max, the count over 0.5 mm."""
    xs = np.array([r["grip_belief_mm"][0] for r in rows
                   if r["success"] and r.get("grip_belief_mm") is not None], dtype=float)
    if not len(xs):
        return {"n": 0}
    return {"n": int(len(xs)), "x_median_signed": round(float(np.median(xs)), 3),
            "x_abs_p50_p90_max": q3(np.abs(xs)), "x_over_0.5mm": int(np.sum(np.abs(xs) > 0.5))}


def _over(r: dict) -> bool:
    """A successful unload that left the module over IN_HAND_OVER_MM off along the pads or the
    fingers."""
    h = r.get("in_hand_mm")
    return bool(r["success"] and h is not None
                and (abs(h[0]) > IN_HAND_OVER_MM or abs(h[2]) > IN_HAND_OVER_MM))


def run_rows(env, act, eps: list[dict], label: str, out_part: str | None = None) -> list[dict]:
    """`act` on each episode from its own noise seed: its outcome's measures and its place in
    the hand at the end (the hand-off), one row per episode."""
    from polypanda.evaluation.cell_unload import run_actor
    rows, t0 = [], time.time()
    for i, ep in enumerate(eps):
        env.reset(seed=ep["noise_seed"], options={"episode": ep})
        out = run_actor(env, act)
        rows.append({"i": i, **{k: out.get(k) for k in UNLOAD_KEYS},
                     "grip_moving": out.get("grip_moving"),       # (round 2's stillness rule)
                     "in_hand_mm": in_hand_mm(env, out),
                     "grip_belief_mm": out.get("grip_belief_mm")})    # (round 3; additive)
        r = rows[-1]
        print(label, i, r["tester"], r["success"], r["failure"], r["time_s"], r["peak_force"],
              r["tilt_deg"], r["grip_closes"], r["in_hand_mm"], f"{time.time() - t0:.0f}s",
              flush=True)
        if out_part and (i + 1) % 25 == 0:
            dump(out_part, {label: rows})
    return rows


def compare(P: list[dict], S: list[dict]) -> dict:
    """The policy's rows P against the script's S on the same episodes (U1-U3 read on dev)."""
    if [p["i"] for p in P] != [s["i"] for s in S] or \
            [p["tester"] for p in P] != [s["tester"] for s in S]:
        raise ValueError("the policy's and the script's rows are not the same episodes")
    n = len(P)
    fails = sum(not p["success"] for p in P)
    b = sum(not p["success"] and s["success"] for p, s in zip(P, S, strict=True))
    c = sum(p["success"] and not s["success"] for p, s in zip(P, S, strict=True))
    pval = mcnemar_exact(b, c)
    allowed = (3 * n) // 300            # U1: at least 297/300, i.e. at most 1 % of the set
    u1 = fails <= allowed and not (b > c and pval < 0.05)

    rng = np.random.default_rng(BOOT_SEED)

    def paired_time(sel, boot=False):
        d = np.array([p["time_s"] - s["time_s"] for p, s in zip(P, S, strict=True)
                      if p["success"] and s["success"] and sel(p)])
        out = {"n": len(d), "median_s": round(float(np.median(d)), 3) if len(d) else None}
        if boot and len(d):
            meds = np.median(d[rng.integers(len(d), size=(10000, len(d)))], axis=1)
            out["ci95_s"] = [round(float(x), 3) for x in np.percentile(meds, [2.5, 97.5])]
        return out

    t_all = paired_time(lambda r: True, boot=True)
    u2 = (t_all["median_s"] is not None and t_all["median_s"] <= -0.5
          and t_all["ci95_s"][1] < 0)
    fp = np.array([p["peak_force"] for p in P])
    fs = np.array([s["peak_force"] for s in S])
    pf, sf = float(np.percentile(fp, 90)), float(np.percentile(fs, 90))
    idx = rng.integers(n, size=(10000, n))
    dif = np.percentile(fp[idx], 90, axis=1) - np.percentile(fs[idx], 90, axis=1)
    f_ci = [round(float(x), 2) for x in np.percentile(dif, [2.5, 97.5])]
    u3 = pf <= 0.8 * sf and f_ci[1] < 0
    testers = sorted({p["tester"] for p in P})
    return {
        "policy_success": f"{n - fails}/{n}",
        "script_success": f"{sum(bool(s['success']) for s in S)}/{n}",
        "U1": {"failures": fails, "allowed_on_this_set": allowed,
               "only_policy_failed": b, "only_script_failed": c,
               "mcnemar_exact_p": round(pval, 4),
               "jammed_policy_script": [sum(p["failure"] == "jammed" for p in P),
                                        sum(s["failure"] == "jammed" for s in S)],
               "cocked_policy_script": [sum(p["failure"] == "cocked" for p in P),
                                        sum(s["failure"] == "cocked" for s in S)],
               "over_50N_policy_script": [sum(p["peak_force"] > 50 for p in P),
                                          sum(s["peak_force"] > 50 for s in S)],
               "met": u1},
        "U2_time": {"all": t_all,
                    **{t: paired_time(lambda r, t=t: r["tester"] == t) for t in testers},
                    "win_at": -0.5, "met": u2},
        "U3_nest_force_p90": {"policy": round(pf, 2), "script": round(sf, 2),
                              "policy_over_script": round(pf / sf, 3) if sf else None,
                              "difference_ci95_n": f_ci, "win_at": 0.8, "met": u3},
        "dev_read": "win" if u1 and (u2 or u3) else "tie" if u1 else "miss",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="the run directory (not with --check-script)")
    ap.add_argument("--which", default="final")
    ap.add_argument("--set", default=DEV["unload"], help="refused unless unload_dev_v1")
    ap.add_argument("--n", type=int, default=0, help="only the first n episodes (a check)")
    ap.add_argument("--script", default=str(SCRIPT), help="the script's dev run (unload_dev.json)")
    ap.add_argument("--check-script", action="store_true",
                    help="the env's scripted unload as the actor, in --env's env for evaluation; "
                         "its rows must be the script's")
    ap.add_argument("--env", default=str(R1_ENV), help="(--check-script) the env config")
    ap.add_argument("--no-script-rerun", action="store_true",
                    help="(with a run) skip the script's rerun for its place in the hand")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = the_set(a.set)               # (refuses the one-shot sets before anything is loaded)
    if (a.run is None) != a.check_script:
        raise SystemExit("give a run directory, or --check-script, not both")
    import torch

    from polypanda.config import from_dict
    from polypanda.environments.cell_unload import CellUnloadConfig, CellUnloadEnv
    torch.set_num_threads(1)

    script = json.loads(Path(a.script).read_text())
    if script["summary"]["set_digest"] != data["digest"]:
        raise ValueError("the script's run is not on this set")
    env_yaml = Path(a.env) if a.check_script else Path(a.run) / "env_config.yaml"
    cfg = from_dict(CellUnloadConfig, yaml.safe_load(env_yaml.read_text())).for_evaluation()
    if data["variation"] != json.loads(json.dumps(asdict(cfg.variation))):
        raise ValueError("the run's evaluated env distribution is not the set's (the cell's)")
    sc = script["config"]
    if (not cfg.fast_scripts or cfg.grasp_torquescale != sc["torquescale"]
            or cfg.horizon != sc["horizon"] or cfg.speed_limit is None):
        raise ValueError("the run's env does not match the script's (fast_scripts, torque scale, "
                         "the 15 s budget, the speed limits)")
    env = CellUnloadEnv(cfg)
    if a.check_script:
        act, who = env.standin_policy, "the env's scripted unload (--check-script)"
    else:
        act, who = load_policy(Path(a.run), a.which), f"{Path(a.run).name}@{a.which}"
    t0 = time.time()
    eps = data["episodes"][: a.n] if a.n else data["episodes"]
    rows = run_rows(env, act, eps, "rows", a.out + ".part")
    rerun = None
    if not a.check_script and not a.no_script_rerun:
        rerun = run_rows(env, env.standin_policy, eps, "script_rerun", a.out + ".script.part")
    env.close()

    def differ(R, S):
        return [r["i"] for r, s in zip(R, S, strict=True) if any(r[k] != s[k] for k in CHECK_KEYS)]

    n = len(rows)
    srows = script["rows"][:n]
    summary = {"set": DEV["unload"], "set_digest": data["digest"], "n": n,
               "policy": actor_summary(rows, cfg.horizon),
               "paired_with_script": compare(rows, srows)}
    if a.check_script:
        summary["check_script_rows_differ"] = differ(rows, srows)
    hand = {"belief": IN_HAND_BELIEF, "at": "the episode's end (the carry posture, the hand-off)",
            "policy": in_hand_summary(rows)}
    if rerun is not None:
        summary["script_rerun_rows_differ"] = differ(rerun, srows)
        hand["script"] = in_hand_summary(rerun)
        over = f"pads_or_fingers_over_{IN_HAND_OVER_MM:g}mm"
        hand[over + "_only_policy_only_script"] = [
            sum(_over(p) and not _over(s) for p, s in zip(rows, rerun, strict=True)),
            sum(_over(s) and not _over(p) for p, s in zip(rows, rerun, strict=True))]
    summary["in_hand_at_handoff"] = hand
    summary["cell_belief_at_grip"] = {                      # (round 3; additive)
        "what": "sensing.in_hand_from_grasp at the grip, with the estimate the grip aimed by",
        "policy": belief_summary(rows),
        **({"script": belief_summary(rerun)} if rerun is not None else {})}
    print(json.dumps(summary, indent=1))
    dump(a.out, {"what": f"{who} (deterministic) on {DEV['unload']}, paired with the "
                         f"speed-matched script ({a.script})",
                 "git": git_head(), "run": a.run, "which": None if a.check_script else a.which,
                 "env_config": str(env_yaml), "wall_s": round(time.time() - t0),
                 "summary": summary, "rows": rows,
                 **({"script_rerun_rows": rerun} if rerun is not None else {})})
    Path(a.out + ".script.part").unlink(missing_ok=True)
    Path(a.out + ".part").unlink(missing_ok=True)
    if a.check_script and summary["check_script_rows_differ"]:
        raise SystemExit(f"rows differ from the script's: {summary['check_script_rows_differ']}")


if __name__ == "__main__":
    main()
