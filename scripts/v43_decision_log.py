"""v4.3 phase 4: the gap check's inputs and choices from the all-RL cells' decision logs
(docs/v4_3_plan.md section 5.2; docs/v4_3_targets.md section 5.4, C6; the write-up's table 9.4).

Every decision the learned scheduler made in a physics shift is logged by the controller
(control/cell_scheduler.PolicyScheduler: the time, the abstract state, the observation, the
mask, the action, valid or not, the tester, waited at or not, and svf's choice in the same
state). Per training seed, pooled over its shifts, this summarises:
1. **the decisions**: how many, per shift, invalid choices (decision 6's fallback), waits;
2. **the choices**: the share of decisions whose tester is the one svf would choose (Wilson 95 %),
   beside the model's share for the same cell (the one-shot's `choices` on v42_seedS under S-45,
   `--model-policy`; the model compares whole visits, the physics cell testers only: it has no
   retest buffer, G1);
3. **the inputs, feature by feature**: each observation feature's physics range against the
   model's training range (the training env's own shifts, `--env-config`, played by the seed's
   scheduler run or by svf, `--range-player`): the decisions outside it, and which features;
4. **the visit durations**: per tester, the observed time from one decision to the next against
   the believed Timing's expected visit time for the same state (scheduling/observation.
   expected_visit, the numbers svf ranks by), from the result's visit-times file (sha256
   checked).

**Refuses** what scripts/v43_physics_report.py refuses for these cells (the same integrity
checks; final shifts need the locks, `--dev` reads development shifts only), and: a result that
is not an all-RL cell's; a visit-times file not the one the result ran (sha256); a training range
whose features are not the logged observations'.

The final shifts are read whole (`--files` is for `--dev`), but the seeds ran different scheduler
runs and the default training range is one run's: `--seed S` checks every all-RL cell of
RESULTS_DIR and summarises seed S's. Run it once per training seed.

  uv run python scripts/v43_decision_log.py [RESULTS_DIR] [--seed S] [--model-policy seedS=<json>]
      [--env-config configs/cell_scheduler_v1.yaml] [--range-shifts 300]
      [--range-player policy|svf] [--json PATH] [--md PATH] [--dev --files ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from v43_physics_report import RESULTS, integrity, load_cells  # noqa: E402

from polypanda.evaluation import v43_cell as v43  # noqa: E402
from polypanda.scheduling.observation import (  # noqa: E402
    SchedState,
    TesterView,
    expected_visit,
    feature_names,
    source_of,
)
from polypanda.scheduling.timing import TESTERS, Timing  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENV_CONFIG = Path("configs/cell_scheduler_v1.yaml")
EPS = 1e-6


def is_allrl(name: str) -> bool:
    try:
        return v43.scheduler_of(name) == "policy"
    except ValueError:
        return False


def sha16(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def state_from_log(d: dict) -> SchedState:
    """A logged decision's abstract state (dataclasses.asdict of a SchedState) rebuilt."""
    return SchedState(**{**d, "testers": tuple(TesterView(**t) for t in d["testers"]),
                         "buffer": tuple(d["buffer"]),
                         "eligible": tuple(tuple(e) for e in d["eligible"]),
                         "family_table": tuple(tuple(r) for r in d["family_table"])})


# --------------------------------------------------------------------------- the training range
def training_range(env_config: Path, shifts: int, player: str, run: str | None = None,
                   seed: int = 0, timings=None) -> dict:
    """Each observation feature's range over `shifts` training shifts of the env (its own
    training draws: cells, lengths, scenarios, perturbation, blocks), played by the scheduler
    run (`player` "policy") or by svf."""
    from polypanda.environments.cell_scheduler import (
        CellSchedulerConfig,
        CellSchedulerEnv,
        CellSchedulerRawEnv,
    )
    from polypanda.scheduling.cell import CONV
    from polypanda.scheduling.rules import Rule
    cfg = CellSchedulerConfig.from_yaml(env_config)
    env = (CellSchedulerEnv if cfg.visit_features else CellSchedulerRawEnv)(cfg, timings=timings)
    if player == "policy":
        from polypanda.control.cell_scheduler import load_policy
        from polypanda.scheduling.v43_lock import judged_checkpoint_of
        predict, _, _ = load_policy(f"run:{run}@{judged_checkpoint_of(run)}")
    obs_all = []
    obs, _ = env.reset(seed=seed)
    for _ in range(shifts):
        done = False
        while not done:
            obs_all.append(obs)
            if player == "policy":
                a = predict(obs, env.action_masks())
            else:
                k, src = Rule("svf", "imm")(env.cell)
                a = 2 * k + (1 if src == CONV else 0)
            obs, _, done, _, _ = env.step(a)
        obs, _ = env.reset()
    x = np.asarray(obs_all, dtype=float)
    r = lambda v: [round(float(y), 6) for y in v]  # noqa: E731
    return {"env_config": str(env_config), "env_config_sha256": sha16(env_config),
            "player": player, "run": run, "shifts": shifts, "decisions": int(len(x)),
            "names": feature_names(cfg.visit_features), "min": r(x.min(0)), "max": r(x.max(0)),
            "p01": r(np.percentile(x, 1, axis=0)), "p99": r(np.percentile(x, 99, axis=0))}


# --------------------------------------------------------------------------- the summary
def wilson(k: int, n: int) -> list[float] | None:
    from polypanda.scheduling.v43_eval import wilson as w
    return [round(x, 4) for x in w(k, n)] if n else None


def range_check(dec: list[dict], rng: dict) -> dict:
    x = np.asarray([d["obs"] for d in dec], dtype=float)
    lo, hi = np.asarray(rng["min"]), np.asarray(rng["max"])
    out = (x < lo - EPS) | (x > hi + EPS)
    feats = {}
    for j, name in enumerate(rng["names"]):
        if out[:, j].any():
            feats[name] = {"outside": int(out[:, j].sum()),
                           "physics": [round(float(x[:, j].min()), 4),
                                       round(float(x[:, j].max()), 4)],
                           "training": [rng["min"][j], rng["max"][j]]}
    return {"decisions_outside": int(out.any(axis=1).sum()), "decisions": int(len(x)),
            "features_outside": feats,
            "physics_range": {n: [round(float(x[:, j].min()), 4), round(float(x[:, j].max()), 4)]
                              for j, n in enumerate(rng["names"])}}


def visit_durations(res: dict, tm: Timing) -> dict:
    rows: dict[str, list[tuple[float, float, bool]]] = {t: [] for t in TESTERS}
    for s in res["shifts"]:
        dec = s.get("decisions") or []
        for d, nxt in zip(dec, dec[1:], strict=False):
            st = state_from_log(d["state"])
            k = TESTERS.index(d["tester"])
            exp = expected_visit(st, tm, k, source_of(st, k, 1))
            rows[d["tester"]].append((nxt["t"] - d["t"], exp, bool(d["wait"])))
    out = {}
    for t, r in rows.items():
        if not r:
            out[t] = {"visits": 0}
            continue
        obs, exp = np.array([x[0] for x in r]), np.array([x[1] for x in r])
        out[t] = {"visits": len(r), "waited": sum(x[2] for x in r),
                  "observed_mean_s": round(float(obs.mean()), 2),
                  "expected_mean_s": round(float(exp.mean()), 2),
                  "observed_over_expected": round(float(obs.mean() / exp.mean()), 4)
                  if exp.mean() else None,
                  "median_difference_s": round(float(np.median(obs - exp)), 2)}
    return out


def summarise(res: dict, rng: dict | None, model: dict | None, root: Path = ROOT) -> dict:
    dec = [d for s in res["shifts"] for d in s.get("decisions") or []]
    with_svf = [d for d in dec if d.get("svf") is not None]
    k = sum(d["tester"] == d["svf"] for d in with_svf)
    out = {"shifts": [s["config"]["seed"] for s in res["shifts"]],
           "decisions": len(dec), "per_shift": round(len(dec) / len(res["shifts"]), 2),
           "invalid": sum(not d["valid"] for d in dec), "waited": sum(bool(d["wait"]) for d in dec),
           "choices": {"same_as_svf": k, "decisions": len(with_svf),
                       "share": round(k / len(with_svf), 4) if with_svf else None,
                       "wilson_95": wilson(k, len(with_svf)),
                       "model": model or "PENDING (the one-shot)"},
           "scheduler": (res.get("scheduler") or {}).get("run")}
    vt = res["visit_times"]
    out["visit_times"] = vt
    out["visits"] = visit_durations(res, Timing.read(root / vt["file"]
                                                     if not Path(vt["file"]).is_absolute()
                                                     else vt["file"]))
    out["inputs"] = range_check(dec, rng) if rng else "no training range"
    return out


def model_choices(pol: dict, seed: int) -> dict | None:
    from polypanda.scheduling import v43_eval as ev
    try:
        ch = pol["results"]["s45"][f"v42_seed{seed}"]["choices"]
    except KeyError:
        return None
    return {"cell": f"v42_seed{seed}", "scenario": "s45", "share": ch["share"],
            "wilson_95": ch["wilson_95"], "decisions": ch["decisions"],
            "set": pol.get("set"), "set_digest_ok": pol.get("set_digest")
            == ev.DIGESTS.get(pol.get("set"), "?")}


def check_problems(cells: dict[str, dict], rng: dict | None, root: Path = ROOT) -> list[str]:
    out = []
    for name, c in cells.items():
        if not is_allrl(name):
            out.append(f"{name}: not an all-RL cell (the decision log is the learned scheduler's)")
            continue
        vt = c.get("visit_times") or {}
        f = Path(vt.get("file", ""))
        f = f if f.is_absolute() else root / f
        if not f.exists() or sha16(f) != vt.get("sha256"):
            out.append(f"{name}: the visit times {vt.get('file')} are not the ones it ran "
                       "(sha256)")
        n = {len(d["obs"]) for s in c["shifts"] for d in s.get("decisions") or []}
        if rng and n != {len(rng["names"])}:
            out.append(f"{name}: observations of {sorted(n)} features, the training range's "
                       f"{len(rng['names'])}")
    return out


def markdown(rep: dict, dev: bool) -> str:
    L = [f"# v4.3 decision log: the gap check's inputs and choices"
         f"{' (DEVELOPMENT shifts)' if dev else ''}", ""]
    rng = rep.get("training_range") or {}
    if rng:
        L.append(f"Training range: {rng['shifts']} training shifts of {rng['env_config']} "
                 f"({rng['decisions']} decisions), played by {rng['player']}.")
    L += ["", "| seed | decisions (per shift) | invalid | waited | as svf (Wilson) | model as svf "
          "| decisions outside the training range | features outside |",
          "|---|---|---|---|---|---|---|---|"]
    for key, s in rep["seeds"].items():
        ch = s["choices"]
        m = ch["model"]
        ms = f"{m['share']} {m['wilson_95']}" if isinstance(m, dict) else m
        inp = s["inputs"]
        outside = (f"{inp['decisions_outside']} of {inp['decisions']}"
                   if isinstance(inp, dict) else inp)
        feats = ", ".join(inp["features_outside"]) if isinstance(inp, dict) else "-"
        L.append(f"| {key} | {s['decisions']} ({s['per_shift']}) | {s['invalid']} | "
                 f"{s['waited']} | {ch['share']} {ch['wilson_95']} | {ms} | {outside} | "
                 f"{feats or 'none'} |")
    L += ["", "Visit durations (observed from one decision to the next, against the believed "
          "Timing's expected visit):", "",
          "| seed | tester | visits (waited) | observed mean s | expected mean s | ratio | "
          "median difference s |", "|---|---|---|---|---|---|---|"]
    for key, s in rep["seeds"].items():
        for t, v in s["visits"].items():
            if not v["visits"]:
                L.append(f"| {key} | {t} | 0 | | | | |")
                continue
            L.append(f"| {key} | {t} | {v['visits']} ({v['waited']}) | {v['observed_mean_s']} "
                     f"| {v['expected_mean_s']} | {v['observed_over_expected']} | "
                     f"{v['median_difference_s']} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    from polypanda.scheduling import v43_lock as lk
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", nargs="?", type=Path, default=RESULTS)
    p.add_argument("--files", nargs="+", type=Path, help="these files (with --dev)")
    p.add_argument("--seed", type=int, help="summarise this training seed's all-RL cell; every "
                                            "all-RL cell of the results is still checked")
    p.add_argument("--model-policy", nargs="+", default=[], help="seedS=<one-shot json>")
    p.add_argument("--env-config", type=Path, default=ENV_CONFIG)
    p.add_argument("--range-shifts", type=int, default=300)
    p.add_argument("--range-player", choices=("policy", "svf"), default="policy")
    p.add_argument("--range-json", type=Path, help="a training range made before (reused)")
    p.add_argument("--json", type=Path)
    p.add_argument("--md", type=Path)
    p.add_argument("--dev", action="store_true", help="development shifts (100-119)")
    a = p.parse_args(argv)
    if a.files and not a.dev:
        p.error("--files is for development shifts (--dev); the final shifts are read whole")
    cells, dup = load_cells(a.results, a.files)
    if not a.files:        # a results directory: its all-RL cells (named files: each checked)
        cells = {n: c for n, c in cells.items() if is_allrl(n)}
    problems = dup + integrity(cells, a.dev, None, lk.load_entry())["problems"]
    if a.seed is not None:
        if f"allrl_seed{a.seed}" not in cells:
            problems.append(f"--seed {a.seed}: no allrl_seed{a.seed} among {sorted(cells)}")
        cells = {n: c for n, c in cells.items() if n == f"allrl_seed{a.seed}"}
    rng = None
    if not problems:
        if a.range_json:
            rng = json.loads(a.range_json.read_text())
        else:
            runs = {(c.get("scheduler") or {}).get("run") for c in cells.values()}
            if a.range_player == "policy" and len(runs) != 1:
                problems.append(f"--range-player policy: one scheduler run per invocation (the "
                                f"results ran {sorted(map(str, runs))}): name one with --seed")
            else:
                try:
                    rng = training_range(a.env_config, a.range_shifts, a.range_player,
                                         next(iter(runs)) if a.range_player == "policy" else None)
                except (OSError, ValueError, RuntimeError) as exc:
                    problems.append(f"the training range: {exc}")
    problems += check_problems(cells, rng)
    models = {k: json.loads(Path(v).read_text())
              for k, v in (x.split("=", 1) for x in a.model_policy)}
    if problems:
        print("REFUSED, the decision log:\n  - " + "\n  - ".join(problems))
        return 1
    rep = {"training_range": {k: v for k, v in rng.items() if k not in ("min", "max", "p01",
                                                                       "p99")} | {"range": rng}
           if rng else None, "seeds": {}}
    for name, c in sorted(cells.items()):
        seed = v43.parse(name)[2]
        key = f"seed{seed}"
        model = model_choices(models[key], seed) if key in models else None
        rep["seeds"][key] = summarise(c, rng, model)
    md = markdown(rep, a.dev)
    print(md)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rep, indent=1, default=str))
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
