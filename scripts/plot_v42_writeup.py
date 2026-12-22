"""The v4.2 write-up's figures, from committed results only.

No simulation, training or evaluation: every number plotted is read from a result file listed,
with its sha256, in results/v4/v42_figures/inputs.json. The script checks every listed input
first and refuses to plot if one is missing or differs.

Usage: uv run python scripts/plot_v42_writeup.py [--only NAME ...] [--r3-pilot-only]
       uv run python scripts/plot_v42_writeup.py --stage NAME [--from REF | --runs DIR]

Each figure NAME is written as docs/figures/NAME.png, with the numbers it plots in
results/v4/v42_figures/NAME.json. A figure whose inputs are not all listed in inputs.json is
refused: it writes nothing, names each missing input, and the script exits non-zero (after the
other figures asked for).

- v4_2_unload_r2_learning: the unload's round 2, seeds 0-2. The training evaluation every 100k
  steps (60 fixed training-stream episodes, the same at every point): its mean reward and spread
  from the training logs, and its successes of 60 from seed{s}_validation_cells.jsonl (checked
  against the logs' success rates).
- v4_2_unload_r2_dev: round 2's final checkpoints on unload_dev_v1 (200 episodes, a development
  read), each paired with the speed-matched script, against U1-U3 as the dev evaluator applies
  them (dev_seed{s}.json, paired_with_script).
- v4_2_place_gap: the place-gap replay (docs/v4_2_cell.md sections 10, 12, 13 and 15): places of
  312 per unload seed and belief model E, I and C, the locked learned place against the
  speed-matched script place on the same offsets (judge_*.json, as the rule's judge wrote them).
- v4_2_place_gap_clamp_pads: under model C, the clamp the cell adopted, success by the
  module's |offset| along the finger pads, policy against script (describe_EIC_*.json).
- v4_2_unload_r3_learning: the unload's round 3 (docs/v4_2_unload_r3.md: the rate decayed to 0
  over 4M steps, a training-only centring cost): per run, the validation's successes of 60
  every 100k steps (each run's eval/cells.jsonl) and the curriculum's start height (its
  curriculum.jsonl), for pilot 1 (variant B, cell_unload_r3b_pilot_seed0, section 9), pilot 2
  (variant B2, the corrected cost, cell_unload_r3b2_pilot_seed0, section 11) and the seeds
  (cell_unload_r3b2_seed{0,1,2}), with round 2's seeds dotted beside them. Each run must have
  finished: a validation every 100k steps to 4M. With --r3-pilot-only (pilot 2 NO-GO, so no
  seeds were trained) the two pilots alone.
- v4_2_unload_r3_dev: round 3's final checkpoints on unload_dev_v1, each paired with the
  speed-matched script (dev_r3b2_seed{s}.json): U1 successes of 200 with 95 % Wilson intervals,
  U2 the paired median time, U3 the nest-force p90, and the hand-off offsets the centring cost
  targets (the cell's belief along the pads at the grip, |x_b|; the true offset along the
  fingers at the hand-off, |z|), policy against script. Only if pilot 2 was GO.
- v4_2_unload_r3_handoffs: what the two pilots' gates failed on (items 5 and 6): per probe (A
  across the testers, B at the drawer; training-stream draws, not the development set), each
  successful hand-off's z along the fingers and x_b, the cell's belief along the pads, for the
  script and pilots 1 and 2 (r3b_pilot_probe_{A,B}.json, r3b2_pilot_probe_{A,B}.json), with the
  medians of |z| and |x_b| checked against each probe's summary and pilot 2's gate file, the
  gate's bars, and, hatched, the place's weak band along the fingers from a later, separate
  reading (results/future/place_tolerance/summary.json). Staged in two steps: --from
  v42-unload-r2, then --from 5de1669.
- v4_2_cell_c1: the cell's final shifts (scripts/v42_cell_report.py --json, the final shifts
  2001-2006): judged modules per hour per training seed, the v4.2 cell, its v4.1-style cell and
  each leave-one-out cell against the fully scripted fair cell, with C1 and C2. Either outcome
  of the unload: 16 cells (loo_unload present) or 13 (the unload scripted), read from the report.

--stage NAME copies NAME's missing inputs into results/ and lists each in inputs.json with its
sha256 and source: from a committed ref with --from REF (git show REF:<path>, e.g. --from
v42-unload-r2, or --from HEAD for the cell report committed in this tree), or else from where
the runs wrote them (--runs DIR, default ./runs: the run directories' eval/cells.jsonl and
curriculum.jsonl; ~/scratch/logs/v42_unload_r3/ for the dev JSONs). It never overwrites a listed
input, and refuses a round-3 run that has not finished.

Comparisons have one baseline only: the speed-matched fair script of each skill.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path("results/v4/v42_figures/inputs.json")
FIGURES = Path("docs/figures")
DATA = Path("results/v4/v42_figures")
SEEDS = (0, 1, 2)

LEARNED = [plt.cm.Blues(s) for s in (0.85, 0.65, 0.45)]  # one shade per training seed
PILOT = plt.cm.Purples(0.8)  # round 3's pilot 2 (seed 0 of the same config as the seeds)
PILOT1 = plt.cm.Oranges(0.6)  # round 3's pilot 1 (variant B, the cost pilot 2 corrected)
SCRIPT = "0.6"  # the speed-matched script, the one baseline (as scripts/plot_cell_heights.py)
BAR = "tab:red"  # a pre-registered bar

UNLOAD_R2 = {
    "round": "round 2",
    "log": "results/v4/v42_figures/scratch_copies/v42_unload_r2_seed{s}.log",
    "validation": "results/v4/v42_unload_r2/seed{s}_validation_cells.jsonl",
    "curriculum": "results/v4/v42_unload_r2/seed{s}_curriculum.jsonl",
    "dev": "results/v4/v42_unload_r2/dev_seed{s}.json",
    "steps": 2_000_000,
}
# Round 3 (docs/v4_2_unload_r3.md sections 9 and 11-15 on v42-unload-r2): variant B's pilot 1,
# committed at 79ad07b (NO-GO, section 9), and variant B2's pilot 2, then,
# only if it is GO, its three seeds and their dev reads. The names follow pilot 1's committed
# copies (results/v4/v42_unload_r3/r3b_pilot_*) and the launchers' dev_r3b2_seed{s}.json; if
# round 3's results are committed under other names, change them here.
UNLOAD_R3 = {
    "round": "round 3",
    "pilot1": {"validation": "results/v4/v42_unload_r3/r3b_pilot_validation_cells.jsonl",
               "curriculum": "results/v4/v42_unload_r3/r3b_pilot_curriculum.jsonl",
               "run": "cell_unload_r3b_pilot_seed0"},
    "pilot": {"validation": "results/v4/v42_unload_r3/r3b2_pilot_validation_cells.jsonl",
              "curriculum": "results/v4/v42_unload_r3/r3b2_pilot_curriculum.jsonl",
              "run": "cell_unload_r3b2_pilot_seed0"},
    "validation": "results/v4/v42_unload_r3/r3b2_seed{s}_validation_cells.jsonl",
    "curriculum": "results/v4/v42_unload_r3/r3b2_seed{s}_curriculum.jsonl",
    "run": "cell_unload_r3b2_seed{s}",
    "dev": "results/v4/v42_unload_r3/dev_r3b2_seed{s}.json",
    "dev_scratch": "dev_r3b2_seed{s}.json",
    "steps": 4_000_000,
}
R3_LOGS = Path.home() / "scratch/logs/v42_unload_r3"  # the launchers' dev output (read by --stage)
CARRY_M = 0.3  # the curriculum's last start height, the carry start (the evaluated start)
# B2's centring cost, training only (docs/v4_2_unload_r3.md 7.2 and 11.1): free within 0.5 mm of
# the cell's belief along the pads and 1 mm along the fingers; pilot 2's gate items 5 and 6
# (sections 4, 7.3): median |z| <= 3.0 mm and median |x_b| <= 0.5 mm (a pilot gate, not a dev bar)
CENTRE_FREE_XB_MM, CENTRE_FREE_Z_MM = 0.5, 1.0
PILOT_GATE_XB_MM, PILOT_GATE_Z_MM = 0.5, 3.0
PILOT_GATE_VALIDATION = 58  # both pilots' gate item 1 (sections 4, 11.2): >= 58/60 at 3.9M, 4M
# The pilots' probes (sections 9 and 14): the final checkpoint on training-stream draws, not the
# development set. A: 100 episodes across the testers; B: 30 at the drawer. Each file has the
# policy's and the script's rows on the same draws; pilot 2's gate reader wrote r3b2_pilot_gate.json
# (pilot 1's gate was read by the same reader, its output not committed: section 9's table).
R3_PROBES = {
    "pilot1": {p: f"results/v4/v42_unload_r3/r3b_pilot_probe_{p}.json" for p in "AB"},
    "pilot": {p: f"results/v4/v42_unload_r3/r3b2_pilot_probe_{p}.json" for p in "AB"},
}
R3_PILOT_GATE = "results/v4/v42_unload_r3/r3b2_pilot_gate.json"
# A later, separate reading (future-place-tolerance 5de1669, docs/future_place_tolerance.md 4.4,
# an unapproved proposal's): the locked place against a controlled offset along the fingers. Its
# weak band, z below about -2 mm, is the edge section 14 counts against; summary.json gives the
# cells quoted beside it.
PLACE_TOLERANCE = "results/future/place_tolerance/summary.json"
PLACE_WEAK_Z_MM = -2.0

PLACE_GAP = {
    "judge": ["results/v4/v42_cell/place_gap/judge_seeds01.json",
              "results/v4/v42_cell/place_gap/judge_C_seeds01.json",
              "results/v4/v42_cell/place_gap/judge_seed2.json",
              "results/v4/v42_cell/place_gap/judge_C_seed2.json"],
    "describe": ["results/v4/v42_cell/place_gap/describe_EIC_seeds01.json",
                 "results/v4/v42_cell/place_gap/describe_EIC_seeds2.json"],
}
# The cell report of the final shifts, written on v42-integration at the cell lock's commit
# (docs/v4_2_release_checklist.md section 4): scripts/v42_cell_report.py results/v4/v42_cell/final
# --json <this path>. List it with --stage v4_2_cell_c1 --from HEAD once it is committed.
CELL_REPORT = "results/v4/v42_cell/final/report.json"
FINAL_SHIFTS = list(range(2001, 2007))  # the final shifts' seeds (evaluation/v42_cell.FINAL_SEEDS)
JOBS = ("pick", "insertion", "door", "unload", "present", "place")  # scripts/v42_cell_report.py
MODELS = {  # docs/v4_2_cell.md 10.2 (E, I) and 13.2 (C)
    "E": "E: belief centred,\nmodule off by the offset",
    "I": "I: the offset in\nthe place's input",
    "C": "C: I with the pads axis\nclamped (the cell's)",
}


# ---------------------------------------------------------------------------------------------
# inputs


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs() -> dict[str, dict]:
    """Every input listed in the manifest exists with its recorded sha256."""
    listed = json.loads((ROOT / MANIFEST).read_text())["inputs"]
    bad = []
    for rel, entry in listed.items():
        path = ROOT / rel
        if not path.exists():
            bad.append(f"missing: {rel}")
        elif sha256(path) != entry["sha256"]:
            bad.append(f"sha256 differs: {rel}")
    if bad:
        raise SystemExit("inputs.json does not match the files:\n  " + "\n  ".join(bad))
    return listed


def listed_all(listed: dict, paths: list[str]) -> bool:
    return all(p in listed for p in paths)


def require(listed: dict, name: str, inputs: list[str], why: str = "") -> None:
    """Refuse NAME (SystemExit, nothing written) unless every input is listed in the manifest."""
    missing = [p for p in inputs if p not in listed]
    if missing:
        raise SystemExit(
            f"{name}: refused, {len(missing)} of its {len(inputs)} inputs not in {MANIFEST}:\n"
            + "".join(f"    missing: {p}\n" for p in missing)
            + (f"  {why}\n" if why else "")
            + f"  To copy them in and list them: scripts/plot_v42_writeup.py --stage {name} "
            "[--from REF | --runs DIR]")


def provenance(listed: dict, paths: list[str]) -> dict:
    return {p: {"sha256": listed[p]["sha256"], "source": listed[p]["source"]} for p in paths}


def write(fig, name: str, numbers: dict, listed: dict, inputs: list[str]) -> None:
    out_png, out_json = ROOT / FIGURES / f"{name}.png", ROOT / DATA / f"{name}.json"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    record = {"figure": str(FIGURES / f"{name}.png"), "script": "scripts/plot_v42_writeup.py",
              "inputs": provenance(listed, inputs), **numbers}
    out_json.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {FIGURES / name}.png and {DATA / name}.json")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson interval of k successes in n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------------------------------------
# the unload: learning curves and the development read

EVAL = re.compile(r"Eval num_timesteps=(\d+), episode_reward=(-?[\d.]+) \+/- ([\d.]+)")
RATE = re.compile(r"Success rate: ([\d.]+)%")


def read_log(path: Path) -> list[dict]:
    """The eval callback's lines: steps, mean reward, its std, and the success rate."""
    points, lines = [], path.read_text().splitlines()
    for i, line in enumerate(lines):
        m = EVAL.match(line)
        if not m:
            continue
        rate = next(RATE.match(x) for x in lines[i + 1:i + 4] if RATE.match(x))
        points.append({"timesteps": int(m[1]), "reward_mean": float(m[2]),
                       "reward_std": float(m[3]), "success_rate_pct": float(rate[1])})
    return points


def unload_learning(listed: dict, spec: dict, name: str) -> None:
    inputs = [spec[k].format(s=s) for s in SEEDS for k in ("log", "validation")]
    require(listed, name, inputs)
    seeds = {}
    for s in SEEDS:
        log = read_log(ROOT / spec["log"].format(s=s))
        val = read_jsonl(ROOT / spec["validation"].format(s=s))
        if [p["timesteps"] for p in log] != [v["timesteps"] for v in val]:
            raise SystemExit(f"seed {s}: the log's eval steps differ from the validation file's")
        for p, v in zip(log, val, strict=True):  # the same evaluation, two records of it
            if round(p["success_rate_pct"] * v["n"] / 100) != v["success"]:
                raise SystemExit(f"seed {s} at {v['timesteps']}: the log's success rate "
                                 f"differs from the validation file's count")
        seeds[str(s)] = {
            "timesteps": [v["timesteps"] for v in val],
            "reward_mean": [p["reward_mean"] for p in log],
            "reward_std": [p["reward_std"] for p in log],
            "n": val[0]["n"],
            "success": [v["success"] for v in val],
            "damage_episodes": [v["damage_episodes"] for v in val],
        }

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for s in SEEDS:
        d, colour = seeds[str(s)], LEARNED[s]
        steps = [t / 1e6 for t in d["timesteps"]]
        lo = [m - e for m, e in zip(d["reward_mean"], d["reward_std"], strict=True)]
        hi = [m + e for m, e in zip(d["reward_mean"], d["reward_std"], strict=True)]
        top.plot(steps, d["reward_mean"], marker="o", ms=3, color=colour, label=f"seed {s}")
        top.fill_between(steps, lo, hi, color=colour, alpha=0.12, lw=0)
        bottom.plot(steps, d["success"], marker="o", ms=3, color=colour,
                    label=f"seed {s} (final {d['success'][-1]}/{d['n']})")
        bottom.plot(steps[-1], d["success"][-1], marker="o", ms=9, mfc="none", color=colour)
    top.set_ylabel("mean episode reward (± std)")
    top.grid(alpha=0.3)
    top.legend(fontsize=8, loc="lower right")
    n = seeds["0"]["n"]
    bottom.set_ylabel(f"successes of {n}")
    bottom.set_ylim(-2, n + 2)
    bottom.set_xlabel("environment steps (millions); circled: the final checkpoint, the one "
                      "read on development")
    bottom.grid(alpha=0.3)
    bottom.legend(fontsize=8, loc="lower right")
    top.set_title(f"Learned unload, {spec['round']} (PPO, 3 seeds): evaluation during training"
                  f"\n({n} fixed training-stream episodes every 100k steps; not the development"
                  " set)", fontsize=10)
    fig.tight_layout()
    write(fig, name, {"what": f"the unload's {spec['round']}: the training evaluation "
                      "(EvalCallback) per seed", "seeds": seeds}, listed, inputs)


def run_problems(label: str, val: list[dict], cur: list[dict], steps: int) -> list[str]:
    """A finished run: a validation every 100k steps to `steps` on the same n, and a curriculum
    record within the last 100k."""
    problems = []
    want = list(range(100_000, steps + 1, 100_000))
    got = [v["timesteps"] for v in val]
    if got != want:
        last = got[-1] if got else None
        problems.append(f"{label}: {len(got)} validations, the last at {last}; a finished run "
                        f"has {len(want)}, every 100k to {steps}")
    if len({v["n"] for v in val}) > 1:
        problems.append(f"{label}: the validations differ in size")
    if not cur or cur[-1]["timesteps"] < steps - 100_000:
        problems.append(f"{label}: the curriculum's last record is at "
                        f"{cur[-1]['timesteps'] if cur else None}, not within 100k of {steps}")
    return problems


def carry_at(cur: list[dict]) -> int | None:
    """The first curriculum record with the carry start (the start height CARRY_M)."""
    return next((c["timesteps"] for c in cur if c["high_m"] >= CARRY_M - 1e-9), None)


def r3_runs(pilot_only: bool) -> dict[str, dict]:
    runs = {"pilot1": UNLOAD_R3["pilot1"], "pilot": UNLOAD_R3["pilot"]}
    if not pilot_only:
        runs |= {f"seed{s}": {k: UNLOAD_R3[k].format(s=s) for k in ("validation", "curriculum",
                                                                    "run")} for s in SEEDS}
    return runs


def r3_learning_inputs(pilot_only: bool) -> list[str]:
    r3 = [r[k] for r in r3_runs(pilot_only).values() for k in ("validation", "curriculum")]
    r2 = [UNLOAD_R2[k].format(s=s) for s in SEEDS for k in ("validation", "curriculum")]
    return r3 + r2


def unload_r3_learning(listed: dict, args) -> None:
    name, pilot_only = "v4_2_unload_r3_learning", args.r3_pilot_only
    inputs = r3_learning_inputs(pilot_only)
    require(listed, name, inputs,
            "Round 3's runs are copied in once finished (runs/<run>/eval/cells.jsonl and "
            "curriculum.jsonl). If pilot 2 was NO-GO and no seeds were trained, add "
            "--r3-pilot-only (with --stage too).")
    runs, problems = {}, []
    for key, spec in r3_runs(pilot_only).items():
        val, cur = read_jsonl(ROOT / spec["validation"]), read_jsonl(ROOT / spec["curriculum"])
        problems += run_problems(f"round 3 {key} ({spec['validation']})", val, cur,
                                 UNLOAD_R3["steps"])
        runs[key] = {"run": spec["run"], "val": val, "cur": cur}
    r2 = {}
    for s in SEEDS:
        val = read_jsonl(ROOT / UNLOAD_R2["validation"].format(s=s))
        cur = read_jsonl(ROOT / UNLOAD_R2["curriculum"].format(s=s))
        problems += run_problems(f"round 2 seed {s}", val, cur, UNLOAD_R2["steps"])
        r2[f"seed{s}"] = {"run": f"cell_unload_r2_seed{s}", "val": val, "cur": cur}
    if problems:
        raise SystemExit(f"{name}: refused:\n  " + "\n  ".join(problems))
    n = runs["pilot"]["val"][0]["n"]
    if {r["val"][0]["n"] for r in (runs | r2).values()} != {n}:
        raise SystemExit(f"{name}: refused, the runs' validations differ in size")

    def numbers(r: dict) -> dict:
        return {"run": r["run"], "n": r["val"][0]["n"],
                "timesteps": [v["timesteps"] for v in r["val"]],
                "success": [v["success"] for v in r["val"]],
                "damage_episodes": [v["damage_episodes"] for v in r["val"]],
                "curriculum_timesteps": [c["timesteps"] for c in r["cur"]],
                "curriculum_high_m": [c["high_m"] for c in r["cur"]],
                "carry_start_at": carry_at(r["cur"])}

    out3 = {k: numbers(r) for k, r in runs.items()}
    out2 = {k: numbers(r) for k, r in r2.items()}

    def style(key: str) -> dict:
        if key == "pilot1":
            return {"color": PILOT1, "marker": "^"}
        return {"color": PILOT, "marker": "s"} if key == "pilot" else \
            {"color": LEARNED[int(key[-1])], "marker": "o"}

    def label(key: str) -> str:
        if key == "pilot1":
            return "pilot 1, variant B, NO-GO"
        if key == "pilot":
            return "pilot 2, B2 (the corrected cost), NO-GO" if pilot_only else \
                "pilot 2, B2 (the gate's run)"
        return f"seed {key[-1]}"

    def mega(t: int | None) -> str:
        return "never" if t is None else f"{t / 1e6:.2f}M"

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True)
    for key, d in out2.items():  # round 2 beside it: dotted, the same shade per seed
        colour = LEARNED[int(key[-1])]
        top.plot([t / 1e6 for t in d["timesteps"]], d["success"], ls=":", lw=1.1, color=colour,
                 label=f"round 2 {label(key)} (final {d['success'][-1]}/{n})")
        bottom.step([t / 1e6 for t in d["curriculum_timesteps"]],
                    [h * 1000 for h in d["curriculum_high_m"]], where="post", ls=":", lw=1.1,
                    color=colour, label=f"round 2 {label(key)} (carry start at "
                    f"{mega(d['carry_start_at'])})")
    for key, d in out3.items():
        st = style(key)
        steps = [t / 1e6 for t in d["timesteps"]]
        top.plot(steps, d["success"], ms=3, lw=1.6, **st,
                 label=f"round 3 {label(key)} (final {d['success'][-1]}/{n})")
        top.plot(steps[-1], d["success"][-1], marker="o", ms=14 if key == "pilot1" else 10,
                 mfc="none", color=st["color"])  # pilot 1's ring outside pilot 2's
        bottom.step([t / 1e6 for t in d["curriculum_timesteps"]],
                    [h * 1000 for h in d["curriculum_high_m"]], where="post", lw=1.6,
                    color=st["color"], label=f"round 3 {label(key)} (carry start at "
                    f"{mega(d['carry_start_at'])})")
    end = UNLOAD_R3["steps"] / 1e6
    top.hlines(PILOT_GATE_VALIDATION, end - 0.15, end + 0.05, color=BAR, ls="--", lw=1.4,
               label=f"the pilots' gate, item 1: at least {PILOT_GATE_VALIDATION}/{n} at 3.9M "
               "and 4M")
    top.set_ylabel(f"validation successes of {n}")
    top.set_ylim(-2, n + 2)
    top.grid(alpha=0.3)
    top.legend(fontsize=7, loc="lower right", ncol=2)
    bottom.set_yscale("log")
    bottom.set_yticks([5, 10, 20, 50, 100, 300], ["5", "10", "20", "50", "100", "300"])
    bottom.axhline(CARRY_M * 1000, color="0.4", ls="--", lw=0.8)
    bottom.text(end + 0.05, CARRY_M * 1000 * 1.06, "the carry start (the evaluated start)",
                color="0.4", fontsize=7.5, ha="right", va="bottom")
    bottom.set_ylim(4, 420)
    bottom.set_ylabel("curriculum start height (mm, log)")
    bottom.set_xlabel("environment steps (millions); circled: the final checkpoint, the one "
                      + ("the pilots' probes read (development set not read)" if pilot_only
                         else "read on development"))
    bottom.grid(alpha=0.3)
    bottom.legend(fontsize=7, loc="lower right", ncol=2)
    who = "pilots 1 and 2 only (both NO-GO, so no seeds trained)" if pilot_only else \
        "pilots 1 and 2 and seeds 0-2"
    top.set_title("Learned unload, round 3 (PPO, the rate decayed to 0 over 4M steps, a "
                  "training-only centring cost; B2 corrected B's)\n"
                  f"{who}\nevaluation every 100k steps ({n} fixed training-stream episodes, "
                  "not the development set)\nand the reverse curriculum's start height; "
                  "dotted: round 2 (2M steps at a constant rate)", fontsize=9)
    fig.tight_layout()
    write(fig, name, {"what": f"the unload's round 3, {who}: validation successes and the "
                      "curriculum's start height per run, with round 2's seeds for comparison",
                      "steps": UNLOAD_R3["steps"], "carry_start_m": CARRY_M,
                      "pilot_gate_validation": f"at least {PILOT_GATE_VALIDATION}/{n} at 3.9M "
                      "and 4M (docs/v4_2_unload_r3.md section 4, item 1)",
                      "round3": out3, "round2": out2}, listed, inputs)


def dev_numbers(d: dict) -> dict:
    """One seed's dev read against U1-U3, as the dev evaluator wrote it (paired_with_script)."""
    p = d["summary"]["paired_with_script"]
    u1, u2, u3 = p["U1"], p["U2_time"], p["U3_nest_force_p90"]
    return {
        "what": d["what"].split(" (")[0], "git": d["git"],
        "success": p["policy_success"], "failures": u1["failures"],
        "failures_allowed": u1["allowed_on_this_set"],
        "only_policy_failed": u1["only_policy_failed"],
        "only_script_failed": u1["only_script_failed"],
        "mcnemar_exact_p": u1["mcnemar_exact_p"], "U1_met": u1["met"],
        "U2_median_s": u2["all"]["median_s"], "U2_ci95_s": u2["all"]["ci95_s"],
        "U2_n": u2["all"]["n"], "U2_win_at_s": u2["win_at"], "U2_met": u2["met"],
        "U3_policy_p90_n": u3["policy"], "U3_script_p90_n": u3["script"],
        "U3_ratio": u3["policy_over_script"], "U3_win_at_ratio": u3["win_at"],
        "U3_met": u3["met"], "dev_read": p["dev_read"],
    }


def verdicts(seeds: dict, us: tuple[str, ...] = ("U1", "U2", "U3")) -> str:
    def one(u: str) -> str:
        met = [str(s) for s in SEEDS if seeds[str(s)][f"{u}_met"]]
        miss = [str(s) for s in SEEDS if not seeds[str(s)][f"{u}_met"]]
        if not miss:
            return f"{u} met by every seed"
        if not met:
            return f"{u} missed by every seed"
        return (f"{u} met by seed{'s' if len(met) > 1 else ''} {', '.join(met)}, missed by "
                f"seed{'s' if len(miss) > 1 else ''} {', '.join(miss)}")
    return "; ".join(one(u) for u in us)


def unload_dev(listed: dict, spec: dict, name: str) -> None:
    inputs = [spec["dev"].format(s=s) for s in SEEDS]
    require(listed, name, inputs)
    seeds, script = {}, None
    for s in SEEDS:
        d = json.loads((ROOT / spec["dev"].format(s=s)).read_text())
        p, summ = d["summary"]["paired_with_script"], d["summary"]
        seeds[str(s)] = dev_numbers(d)
        this = {"success": p["script_success"],
                "nest_force_p90_n": p["U3_nest_force_p90"]["script"], "set": summ["set"],
                "n": summ["n"]}
        if script not in (None, this):
            raise SystemExit("the seeds are not paired with the same script rows")
        script = this

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    x = list(SEEDS)
    names = [f"seed {s}" for s in SEEDS]
    v = [seeds[str(s)] for s in SEEDS]
    n = script["n"]
    script_failures = n - int(script["success"].split("/")[0])

    ax = axes[0]  # U1
    ax.bar(x, [d["failures"] for d in v], 0.6, color=LEARNED)
    ax.bar(3, script_failures, 0.6, color=SCRIPT)
    allowed = v[0]["failures_allowed"]
    ax.axhline(allowed, color=BAR, ls="--", lw=1)
    ax.text(3.45, allowed + 0.15, f"at most {allowed} allowed", color=BAR, fontsize=8,
            ha="right")
    for i, d in enumerate(v):
        ax.text(i, d["failures"] + 0.15, f"{d['success']}\n{'met' if d['U1_met'] else 'MISSED'}"
                f"\np={d['mcnemar_exact_p']:.2g}", ha="center", fontsize=7.5)
    ax.text(3, script_failures + 0.15, script["success"], ha="center", fontsize=7.5)
    ax.set_ylim(0, max(d["failures"] for d in v) + 3)
    ax.set_title("U1 reliable: failures of 200\n(and not significantly more than the script; "
                 "exact McNemar)", fontsize=9)

    ax = axes[1]  # U2
    u2_panel(ax, v)

    ax = axes[2]  # U3
    u3_panel(ax, v, script["nest_force_p90_n"])

    for i, ax in enumerate(axes):
        ticks = x + ([] if i == 1 else [3])
        ax.set_xticks(ticks, names + ([] if i == 1 else ["script"]), fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Learned unload, {spec['round']}: final checkpoints on {script['set']} "
                 f"({n} episodes, a development read), each paired with the speed-matched "
                 f"script\n{verdicts(seeds)}", fontsize=10)
    fig.tight_layout()
    write(fig, name, {"what": f"the unload's {spec['round']} on {script['set']}, paired with "
                      "the speed-matched script (U1-U3 as the dev evaluator applies them)",
                      "seeds": seeds, "script": script}, listed, inputs)


def u2_panel(ax, v: list[dict]) -> None:
    """U2: the paired median time, policy - script, with its 95 % bootstrap interval."""
    x = list(SEEDS)
    med = [d["U2_median_s"] for d in v]
    err = [[m - d["U2_ci95_s"][0] for m, d in zip(med, v, strict=True)],
           [d["U2_ci95_s"][1] - m for m, d in zip(med, v, strict=True)]]
    ax.bar(x, med, 0.6, color=LEARNED, yerr=err, capsize=3, ecolor="0.25")
    ax.axhline(0, color=SCRIPT, lw=2)
    ax.text(2.45, 0.04, "the script", color="0.4", fontsize=8, ha="right")
    win = v[0]["U2_win_at_s"]
    ax.axhline(win, color=BAR, ls="--", lw=1)
    ax.text(2.45, win + 0.04, f"win at {win} s or less", color=BAR, fontsize=8, ha="right")
    for i, d in enumerate(v):
        ax.text(i, d["U2_median_s"] - 0.12, f"{d['U2_median_s']:+.2f} s\n"
                f"{'met' if d['U2_met'] else 'MISSED'}", ha="center", va="top", fontsize=7.5)
    ax.set_ylim(min(med) - 0.45, 0.3)
    ax.set_title("U2 faster: paired median time, policy − script\n(95 % bootstrap interval)",
                 fontsize=9)


def u3_panel(ax, v: list[dict], script_p90: float) -> None:
    """U3: the nest-force p90 (2 ms), each seed and the script, with the win line."""
    x = list(SEEDS)
    ax.bar(x, [d["U3_policy_p90_n"] for d in v], 0.6, color=LEARNED)
    ax.bar(3, script_p90, 0.6, color=SCRIPT)
    bar = v[0]["U3_win_at_ratio"] * script_p90
    ax.axhline(bar, color=BAR, ls="--", lw=1)
    ax.text(3.45, bar - 1.9, f"win at {v[0]['U3_win_at_ratio']:g} × the script's or less",
            color=BAR, fontsize=8, ha="right")
    for i, d in enumerate(v):
        ax.text(i, d["U3_policy_p90_n"] + 0.4, f"{d['U3_ratio']:.2f}×\n"
                f"{'met' if d['U3_met'] else 'MISSED'}", ha="center", fontsize=7.5)
    ax.text(3, script_p90 + 0.4, f"{script_p90:.1f} N", ha="center", fontsize=7.5)
    ax.set_ylim(0, max(d["U3_policy_p90_n"] for d in v) + 6)
    ax.set_ylabel("N")
    ax.set_title("U3 gentler: nest-force p90 (2 ms)", fontsize=9)


def handoff_offsets(summ: dict, who: str) -> dict:
    """The two offsets B2's centring cost prices (successful unloads): the cell's belief along
    the pads at the grip (x_b, cell_belief_at_grip) and the true offset along the fingers at
    the hand-off (z, in_hand_at_handoff), each median |.|, p90 |.|, signed median and count."""
    b, z = summ["cell_belief_at_grip"][who], summ["in_hand_at_handoff"][who]["along_fingers_z_mm"]
    return {"xb_n": b["n"], "xb_abs_p50_p90_max_mm": b["x_abs_p50_p90_max"],
            "xb_median_signed_mm": b["x_median_signed"], "xb_over_0.5mm": b["x_over_0.5mm"],
            "z_n": summ["in_hand_at_handoff"][who]["n"],
            "z_abs_p50_p90_max_mm": z["abs_p50_p90_max"],
            "z_median_signed_mm": z["median_signed"], "z_over_3mm": z["over_3mm"]}


def unload_r3_dev(listed: dict, args) -> None:
    name = "v4_2_unload_r3_dev"
    inputs = [UNLOAD_R3["dev"].format(s=s) for s in SEEDS]
    require(listed, name, inputs,
            "Round 3's seeds are read on unload_dev_v1 only if pilot 2 was GO (the launcher "
            "writes dev_r3b2_seed{s}.json); after a NO-GO this figure has no inputs.")
    seeds, script = {}, None
    for s in SEEDS:
        path = UNLOAD_R3["dev"].format(s=s)
        d = json.loads((ROOT / path).read_text())
        summ, p = d["summary"], d["summary"]["paired_with_script"]
        absent = [k for k in ("cell_belief_at_grip", "in_hand_at_handoff") if k not in summ
                  or "script" not in summ[k]]
        if absent:
            raise SystemExit(f"{name}: refused, {path} has no {' or '.join(absent)} for the "
                             "policy and the script (the round-3 dev evaluator writes both)")
        k, n = int(p["policy_success"].split("/")[0]), summ["n"]
        lo, hi = wilson(k, n)
        seeds[str(s)] = dev_numbers(d) | {"successes": k, "n": n,
                                          "wilson95": [round(lo, 4), round(hi, 4)]} \
            | handoff_offsets(summ, "policy")
        ks = int(p["script_success"].split("/")[0])
        lo, hi = wilson(ks, n)
        this = {"success": p["script_success"], "successes": ks, "n": n,
                "wilson95": [round(lo, 4), round(hi, 4)], "set": summ["set"],
                "nest_force_p90_n": p["U3_nest_force_p90"]["script"]} \
            | handoff_offsets(summ, "script")
        if script not in (None, this):
            raise SystemExit(f"{name}: refused, the seeds are not paired with the same script "
                             "rows")
        script = this

    v = [seeds[str(s)] for s in SEEDS]
    n, x = script["n"], list(SEEDS)
    names = [f"seed {s}" for s in SEEDS] + ["script"]
    fig = plt.figure(figsize=(13, 8.4))
    grid = fig.add_gridspec(2, 6)
    a1, a2, a3 = (fig.add_subplot(grid[0, i:i + 2]) for i in (0, 2, 4))
    a4, a5 = fig.add_subplot(grid[1, 0:3]), fig.add_subplot(grid[1, 3:6])

    # U1: successes of n, with 95 % Wilson intervals
    rows = v + [script]
    colours = LEARNED + [SCRIPT]
    for i, (d, c) in enumerate(zip(rows, colours, strict=True)):
        lo, hi = d["wilson95"]
        k = d["successes"]  # (the rounded bounds can sit a hair past k)
        a1.errorbar(i, k, yerr=[[max(0.0, k - lo * n)], [max(0.0, hi * n - k)]], fmt="o", ms=7,
                    color=c, ecolor=c, capsize=4, lw=1.5)
    need = n - v[0]["failures_allowed"]
    a1.axhline(need, color=BAR, ls="--", lw=1, label=f"U1: at least {need}/{n}")
    a1.legend(fontsize=7.5, loc="lower right")
    for i, d in enumerate(v):
        a1.text(i + 0.12, d["successes"], f"{d['successes']}/{n}\n"
                f"{'met' if d['U1_met'] else 'MISSED'}\np={d['mcnemar_exact_p']:.2g}",
                fontsize=7.5, va="center")
    a1.text(3.12, script["successes"], f"{script['successes']}/{n}", fontsize=7.5, va="center")
    bottom = min(min(d["wilson95"][0] for d in rows) * n, need) - 3
    a1.set_ylim(bottom, n + 1.5)
    a1.set_xlim(-0.5, 3.8)
    a1.set_ylabel(f"successes of {n}")
    a1.set_title(f"U1 reliable: successes of {n} (95 % Wilson)\nand not significantly more "
                 "failures than the script (exact McNemar)", fontsize=9)
    a1.set_xticks(x + [3], names, fontsize=8)

    u2_panel(a2, v)
    a2.set_xticks(x, names[:3], fontsize=8)
    u3_panel(a3, v, script["nest_force_p90_n"])
    a3.set_xticks(x + [3], names, fontsize=8)

    for ax, key, free, gate, what in (
            (a4, "xb", CENTRE_FREE_XB_MM, PILOT_GATE_XB_MM,
             "|x_b|: the cell's belief along the pads at the grip (the place's input)"),
            (a5, "z", CENTRE_FREE_Z_MM, PILOT_GATE_Z_MM,
             "|z|: the true offset along the fingers at the hand-off")):
        over = "xb_over_0.5mm" if key == "xb" else "z_over_3mm"
        lim = "0.5" if key == "xb" else "3"
        for i, (d, c) in enumerate(zip(rows, colours, strict=True)):
            p50, p90, _ = d[f"{key}_abs_p50_p90_max_mm"]
            ax.bar(i, p50, 0.6, color=c)
            ax.errorbar(i, p50, yerr=[[0], [p90 - p50]], fmt="none", ecolor="0.25", capsize=4)
            ax.text(i, p90 * 1.02 + 0.05, f"{p50:.2f}\n({d[over]}/{d[f'{key}_n']} > {lim} mm)",
                    ha="center", va="bottom", fontsize=7.5)
        top = max(d[f"{key}_abs_p50_p90_max_mm"][1] for d in rows)
        if gate == free:
            ax.axhline(free, color=BAR, ls="--", lw=1, label=f"{free:g} mm: the cost's free "
                       "band, and pilot 2's gate on the median (not a dev bar)")
        else:
            ax.axhline(free, color="0.35", ls=":", lw=1.2, label=f"{free:g} mm: the cost's "
                       "free band")
            ax.axhline(gate, color=BAR, ls="--", lw=1, label=f"{gate:g} mm: pilot 2's gate on "
                       "the median (not a dev bar)")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.set_ylim(0, max(top, gate) * 1.45 + 0.3)
        ax.set_xticks(x + [3], names, fontsize=8)
        ax.set_ylabel("mm (bar: median; whisker: p90)")
        ax.set_title(f"{what}\n(successful unloads; B2's centring cost prices it in training "
                     "only)", fontsize=9)
    for ax in (a1, a2, a3, a4, a5):
        ax.grid(axis="y", alpha=0.3)

    part_a = all(d["U1_met"] for d in v)
    fig.suptitle(f"Learned unload, round 3 (variant B2): final checkpoints on {script['set']} "
                 f"({n} episodes, a development read), each paired with the speed-matched script"
                 f"\n{verdicts(seeds)}\nthe lock's part (a), U1 for every seed: "
                 f"{'met' if part_a else 'MISSED'} (part (b), the place-gap replay under model "
                 "C, is not in this figure)", fontsize=10)
    fig.tight_layout()
    write(fig, name, {"what": f"the unload's round 3 on {script['set']}, paired with the "
                      "speed-matched script: U1-U3 as the dev evaluator applies them, and the "
                      "hand-off offsets B2's centring cost prices",
                      "centring_cost_free_band_mm": {"xb": CENTRE_FREE_XB_MM,
                                                     "z": CENTRE_FREE_Z_MM},
                      "pilot_gate_median_mm": {"xb": PILOT_GATE_XB_MM, "z": PILOT_GATE_Z_MM},
                      "lock_part_a_U1_every_seed": part_a,
                      "seeds": seeds, "script": script}, listed, inputs)


def r3_handoff_inputs() -> list[str]:
    return [R3_PROBES[k][p] for k in ("pilot1", "pilot") for p in "AB"] \
        + [R3_PILOT_GATE, PLACE_TOLERANCE]


def abs_median(values: list[float]) -> float:
    return round(statistics.median([abs(v) for v in values]), 3)


def probe_offsets(d: dict, who: str) -> dict:
    """One probe's hand-offs, successful unloads (as the probe's summary): z, the true offset
    along the fingers at the hand-off (in_hand_mm[2]), and x_b, the cell's belief along the pads
    at the grip (grip_belief_mm[0]), signed, per episode."""
    rows = d[f"{who}_rows"]
    ok = [r for r in rows if r["success"]]
    z, xb = [r["in_hand_mm"][2] for r in ok], [r["grip_belief_mm"][0] for r in ok]
    return {"n": len(ok), "of": len(rows), "episodes": [r["i"] for r in ok],
            "z_abs_median_mm": abs_median(z), "xb_abs_median_mm": abs_median(xb),
            "z_median_signed_mm": round(statistics.median(z), 3),
            "xb_median_signed_mm": round(statistics.median(xb), 3), "z_mm": z, "xb_mm": xb}


def unload_r3_handoffs(listed: dict, args) -> None:
    name, inputs = "v4_2_unload_r3_handoffs", r3_handoff_inputs()
    require(listed, name, inputs,
            "The probes and the gate are on v42-unload-r2 (--stage ... --from v42-unload-r2), "
            "the place-tolerance reading on future-place-tolerance (--from 5de1669).")
    probes, script, meta, problems = {}, {}, {}, []
    for key in ("pilot1", "pilot"):
        probes[key] = {}
        for p in "AB":
            path = R3_PROBES[key][p]
            d = json.loads((ROOT / path).read_text())
            summ = d["summary"]
            for who in ("policy", "script"):
                o = probe_offsets(d, who)
                hand = summ["in_hand_at_handoff"][who]["along_fingers_z_mm"]["abs_p50_p90_max"]
                grip = summ["cell_belief_at_grip"][who]["x_abs_p50_p90_max"]
                if (o["z_abs_median_mm"], o["xb_abs_median_mm"]) != (hand[0], grip[0]):
                    problems.append(f"{path} {who}: the rows' medians |z| {o['z_abs_median_mm']}"
                                    f", |x_b| {o['xb_abs_median_mm']} differ from its summary's "
                                    f"{hand[0]}, {grip[0]}")
                if who == "policy":
                    o |= {"z_met": o["z_abs_median_mm"] <= PILOT_GATE_Z_MM,
                          "xb_met": o["xb_abs_median_mm"] <= PILOT_GATE_XB_MM}
                    probes[key][p] = o | {"run": summ["spec"].split("/")[-1], "git": d["git"]}
                elif script.setdefault(p, o) != o:
                    problems.append(f"probe {p}: the two pilots' files differ in the script's rows")
            meta[p] = {"n": summ["n"], "tester": summ["tester"], "seed0": summ["seed0"]}
    gate = json.loads((ROOT / R3_PILOT_GATE).read_text())
    for item, key in (("5_z_fingers", "z"), ("6_belief_x_pads", "xb")):
        g, mine = gate["items"][item], {p: probes["pilot"][p][f"{key}_abs_median_mm"] for p in "AB"}
        if g["value"] != mine or g["met"] != all(probes["pilot"][p][f"{key}_met"] for p in "AB"):
            problems.append(f"{R3_PILOT_GATE} item {item}: {g['value']} (met {g['met']}) differs "
                            f"from the probe rows' {mine}")
    if gate["verdict"] != "NO-GO":
        problems.append(f"{R3_PILOT_GATE}: verdict {gate['verdict']}, this figure says NO-GO")
    if problems:
        raise SystemExit(f"{name}: refused:\n  " + "\n  ".join(problems))

    tol = json.loads((ROOT / PLACE_TOLERANCE).read_text())["results"]

    def cell(who: str, c: str) -> dict:
        v = tol[who][c]
        return {"places": v["all"]["k"], "n": v["all"]["n"], "z_true_median_mm":
                v["truth_mm_median"][2]}
    weak = {f"seed{s}": {"at_belief": cell(f"policy_seed{s}", "C_x+0.0"),
                         "2mm_below": cell(f"policy_seed{s}", "C_z-2.0")} for s in SEEDS}
    weak["script"] = {"at_belief": cell("script", "I_x+0.0"),
                      "2mm_below": cell("script", "I_z-2.0")}

    groups = (("script", "script", SCRIPT, "o"), ("pilot1", "pilot 1\n(variant B)", PILOT1, "^"),
              ("pilot", "pilot 2\n(B2, corrected)", PILOT, "s"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharey="row")
    for row, (key, gate_mm, what) in enumerate((
            ("z", PILOT_GATE_Z_MM, "z: the true offset along the fingers\nat the hand-off "
             "(mm, signed)"),
            ("xb", PILOT_GATE_XB_MM, "x_b: the cell's belief along the pads\nat the grip, the "
             "place's input (mm, signed)"))):
        for col, p in enumerate("AB"):
            ax = axes[row, col]
            for x, (who, _, colour, marker) in enumerate(groups):
                d = script[p] if who == "script" else probes[who][p]
                vals = d[f"{key}_mm"]
                jitter = [x + 0.5 * ((i * 0.6180339887) % 1 - 0.5) for i in range(len(vals))]
                ax.scatter(jitter, vals, s=11, marker=marker, color=colour, alpha=0.7, lw=0,
                           zorder=3)
                m = d[f"{key}_abs_median_mm"]
                ax.add_patch(plt.Rectangle((x - 0.32, -m), 0.64, 2 * m, fill=False, ec="k",
                                           lw=1.3, zorder=4))
                verdict = "" if who == "script" else \
                    ("\nmet" if d[f"{key}_met"] else "\nmissed")
                ax.text(x, 0.985, f"{m:.3f}{verdict}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=8,
                        fontweight="normal" if who == "script" or d[f"{key}_met"] else "bold")
            for y in (-gate_mm, gate_mm):
                ax.axhline(y, color=BAR, ls="--", lw=1.2, zorder=2)
            ax.axhline(0, color="0.5", lw=0.6, zorder=1)
            ax.set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=8)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.grid(axis="y", alpha=0.3)
            if col == 0:
                ax.set_ylabel(what, fontsize=9)
            if row == 0:
                mt = meta[p]
                where = "across the testers" if mt["tester"] is None else \
                    f"at the drawer (tester {mt['tester']}, the carry start)"
                ax.set_title(f"probe {p}: {mt['n']} training-stream episodes {where}",
                             fontsize=9)
    for ax in axes[0]:
        lo = min(min(script[p]["z_mm"] + probes[k][p]["z_mm"]) for p in "AB"
                 for k in ("pilot1", "pilot"))
        ax.axhspan(lo - 10, PLACE_WEAK_Z_MM, facecolor="none", hatch="///", edgecolor="0.75",
                   lw=0, zorder=0)
    for row, key in enumerate(("z", "xb")):
        drawn = [d for p in "AB" for d in (script[p], probes["pilot1"][p], probes["pilot"][p])]
        vals = [v for d in drawn for v in d[f"{key}_mm"]] \
            + [d[f"{key}_abs_median_mm"] for d in drawn]
        lo, hi = min(vals), max(vals)
        axes[row, 0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.22 * (hi - lo))  # the labels' room
    handles = [
        plt.Rectangle((0, 0), 1, 1, fill=False, ec="k", lw=1.3,
                      label="± the median |z| or |x_b| (the number above it): half the "
                      "hand-offs lie inside the box"),
        Line2D([], [], color=BAR, ls="--", lw=1.2,
               label=f"the pilots' gate, items 5 and 6: median |z| ≤ {PILOT_GATE_Z_MM:.1f} mm "
               f"and median |x_b| ≤ {PILOT_GATE_XB_MM:.1f} mm, in each probe"),
        plt.Rectangle((0, 0), 1, 1, facecolor="none", hatch="///", edgecolor="0.75", lw=0,
                      label=f"z below about {PLACE_WEAK_Z_MM:g} mm: the locked place's weak band "
                      "(a later, separate reading; below)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=1,
               fontsize=8, frameon=False)
    w = {k: weak[k]["2mm_below"] for k in weak}
    b = {k: weak[k]["at_belief"] for k in weak}
    fig.text(0.5, 0.008,
             "Hatched, not part of round 3's gate: a later, separate reading of the locked place "
             "against a controlled offset along the fingers\n(future-place-tolerance 5de1669, "
             "place_dev_v1, 78 episodes a cell). With the module 2 mm below its belief (median z "
             f"{w['seed0']['z_true_median_mm']:+.2f} mm),\nplace seeds 0 / 1 / 2 placed "
             f"{' / '.join(str(w[f'seed{s}']['places']) for s in SEEDS)} of "
             f"{w['seed0']['n']} (the script place {w['script']['places']}), against "
             f"{' / '.join(str(b[f'seed{s}']['places']) for s in SEEDS)} at its belief "
             f"(z {b['seed0']['z_true_median_mm']:+.2f} mm).",
             ha="center", va="bottom", fontsize=7.5, color="0.3")
    fig.suptitle("Learned unload, round 3: the hand-off's centring at the two pilots' final "
                 "checkpoints, gate items 5 and 6 (both pilots NO-GO)\ntraining-stream probes, "
                 "not the development set; each policy paired with the speed-matched script on "
                 "the same draws; one point per successful unload", fontsize=10)
    fig.tight_layout(rect=(0, 0.055, 1, 0.92))
    write(fig, name, {"what": "round 3's pilots' hand-off offsets on their training-stream "
                      "probes (A across the testers, B at the drawer), policy against the "
                      "speed-matched script on the same draws, against gate items 5 and 6",
                      "pilot_gate_median_mm": {"z": PILOT_GATE_Z_MM, "xb": PILOT_GATE_XB_MM},
                      "gate_values_r3b2": {"z": gate["items"]["5_z_fingers"]["value"],
                                           "xb": gate["items"]["6_belief_x_pads"]["value"]},
                      "probes": meta, "pilot1": probes["pilot1"], "pilot2": probes["pilot"],
                      "script": script,
                      "place_weak_band": {"z_below_mm": PLACE_WEAK_Z_MM, "cells": weak,
                                          "note": "a later, separate reading "
                                          "(future-place-tolerance 5de1669), not part of "
                                          "round 3's gate"}}, listed, inputs)


# ---------------------------------------------------------------------------------------------
# the place-gap replay


def place_gap(listed: dict) -> None:
    name, inputs = "v4_2_place_gap", PLACE_GAP["judge"] + PLACE_GAP["describe"]
    require(listed, name, inputs)
    rows, rules = {}, []
    for path in PLACE_GAP["judge"]:
        j = json.loads((ROOT / path).read_text())
        rules.append({"file": path, "rule": j["rule"], "fires": j["fires"],
                      "fires_under": j["fires_under"]})
        for key, r in j["seeds"].items():  # "seed0_E"
            rows[key] = {k: r[k] for k in ("n", "policy_success", "script_success",
                                           "reference_success", "lost", "won", "net_loss",
                                           "T1", "T2", "fires")}
            rows[key]["mcnemar_vs_script"] = r["vs_script"]
    described = {}
    for path in PLACE_GAP["describe"]:
        described.update(json.loads((ROOT / path).read_text())["runs"])
    for key, r in rows.items():  # the descriptive tables count the same runs
        if (described[f"policy_{key}"]["success"], described[f"script_{key}"]["success"]) != \
                (r["policy_success"], r["script_success"]):
            raise SystemExit(f"{key}: judge and describe disagree")
    keys = [f"seed{s}_{m}" for s in SEEDS for m in MODELS]
    if sorted(rows) != sorted(keys):
        raise SystemExit(f"expected {keys}, found {sorted(rows)}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for s, ax in zip(SEEDS, axes, strict=True):
        for i, m in enumerate(MODELS):
            r = rows[f"seed{s}_{m}"]
            ax.bar(i - 0.18, r["policy_success"], 0.34, color=LEARNED[s],
                   label="learned place" if i == 0 else None)
            ax.bar(i + 0.18, r["script_success"], 0.34, color=SCRIPT,
                   label="speed-matched script place" if i == 0 else None)
            ax.hlines(r["reference_success"], i - 0.4, i + 0.4, color="k", lw=1.2, ls=":",
                      label="learned place on the set's own hand-offs" if i == 0 else None)
            ax.text(i - 0.18, r["policy_success"] + 3, f"{r['policy_success']}\n"
                    f"−{r['net_loss']}", ha="center", fontsize=7.5)
            ax.text(i + 0.18, r["script_success"] + 3, f"{r['script_success']}", ha="center",
                    fontsize=7.5)
        ax.set_xticks(range(len(MODELS)), list(MODELS.values()), fontsize=7.5)
        fired = [m for m in MODELS if rows[f"seed{s}_{m}"]["fires"]]
        ax.set_title(f"unload seed {s} (rule fires under {', '.join(fired) or 'none'})",
                     fontsize=9)
        ax.set_ylim(0, 345)
        ax.grid(axis="y", alpha=0.3)
    n = rows["seed0_E"]["n"]
    axes[0].set_ylabel(f"places of {n} (place_dev_v1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Place-gap replay: the learned unload's round-2 hand-offs onto the place's "
                 f"development set ({n} episodes per run; under each policy bar, the net loss "
                 f"against the dotted reference)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    write(fig, name, {"what": "the place-gap replay, docs/v4_2_cell.md sections 10.3, 13.5 "
                      "and 15: places of n per unload seed and belief model",
                      "models": {m: t.replace("\n", " ") for m, t in MODELS.items()},
                      "rules": rules, "runs": rows}, listed, inputs)


def place_gap_clamp_pads(listed: dict) -> None:
    name, inputs = "v4_2_place_gap_clamp_pads", PLACE_GAP["describe"]
    require(listed, name, inputs)
    described = {}
    for path in inputs:
        described.update(json.loads((ROOT / path).read_text())["runs"])
    seeds = {}
    for s in SEEDS:
        pol, scr = described[f"policy_seed{s}_C"]["by_abs_x"], \
            described[f"script_seed{s}_C"]["by_abs_x"]
        if [b["range_mm"] for b in pol] != [b["range_mm"] for b in scr] or \
                [b["n"] for b in pol] != [b["n"] for b in scr]:
            raise SystemExit(f"seed {s}: policy and script bins differ")
        seeds[str(s)] = [{"abs_x_mm": b["range_mm"], "n": b["n"], "policy": b["success"],
                          "script": c["success"]} for b, c in zip(pol, scr, strict=True)]

    def band(r: list) -> str:
        lo, hi = r
        return f"≤ {hi:g}" if lo == 0 else (f"> {lo:g}" if hi >= 99 else f"{lo:g}–{hi:g}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for s, ax in zip(SEEDS, axes, strict=True):
        bins = seeds[str(s)]
        for i, b in enumerate(bins):
            for dx, who, colour in ((-0.18, "policy", LEARNED[s]), (0.18, "script", SCRIPT)):
                k, n = b[who], b["n"]
                lo, hi = wilson(k, n)
                b[f"{who}_wilson95"] = [round(lo, 4), round(hi, 4)]
                ax.bar(i + dx, k / n, 0.34, color=colour,
                       yerr=[[max(0.0, k / n - lo)], [max(0.0, hi - k / n)]], capsize=2,
                       ecolor="0.25",  # (rounding can put a bound a hair past k/n)
                       label=(None if i else "learned place, input clamped (C)"
                              if who == "policy" else "speed-matched script place"))
                ax.text(i + dx, 1.04, f"{k}/{n}", ha="center", fontsize=6.5, rotation=90,
                        va="bottom")
        ax.set_xticks(range(len(bins)), [band(b["abs_x_mm"]) for b in bins], fontsize=8)
        ax.set_xlabel("|offset| along the finger pads (mm)")
        ax.set_title(f"unload seed {s}", fontsize=9)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("placed (95 % Wilson intervals)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Place-gap replay under model C, the cell's clamp (the learned place's in-hand "
                 "input along the pads clipped to its training range, −0.11 to +0.14 mm;\n"
                 "docs/v4_2_cell.md 13.2): success by the module's offset along the pads at the "
                 "unload's hand-off", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    write(fig, name, {"what": "the place-gap replay under model C: places / episodes by "
                      "|offset| along the finger pads (describe_EIC_*.json, by_abs_x), the "
                      "learned place against the speed-matched script place on the same "
                      "offsets", "seeds": seeds}, listed, inputs)


# ---------------------------------------------------------------------------------------------
# the cell's final shifts


def cell_problems(rep: dict) -> list[str]:
    """A final report, complete: no integrity problem, no pending cell, the final shifts."""
    problems = [f"integrity: {p}" for p in rep["integrity"]["problems"]]
    if rep.get("pending"):
        problems.append(f"cells pending: {', '.join(rep['pending'])}")
    loo = None
    for key in sorted(rep["C1"]):
        c1, c4, c5 = rep["C1"][key], rep["C4"].get(key), rep["C5"].get(key, {})
        if "PENDING" in (c1, rep["C2"].get(key), c4) or "PENDING" in c5.values():
            problems.append(f"{key}: a result is PENDING")
            continue
        if c1["shifts"] != FINAL_SHIFTS:
            problems.append(f"{key}: C1 on shifts {c1['shifts']}, not the final shifts "
                            f"{FINAL_SHIFTS[0]}-{FINAL_SHIFTS[-1]}")
        if loo not in (None, list(c5)):
            problems.append(f"{key}: other leave-one-out cells ({list(c5)}) than {loo}")
        loo = list(c5)
    if sorted(rep["C1"]) != [f"seed{s}" for s in SEEDS]:
        problems.append(f"training seeds {sorted(rep['C1'])}, not seeds 0-2")
    return problems


def cell_c1(listed: dict, args=None) -> None:
    name = "v4_2_cell_c1"
    require(listed, name, [CELL_REPORT],
            "The final shifts' report: scripts/v42_cell_report.py results/v4/v42_cell/final "
            f"--json {CELL_REPORT}, committed with the final shifts on v42-integration.")
    rep = json.loads((ROOT / CELL_REPORT).read_text())
    problems = cell_problems(rep)
    if problems:
        raise SystemExit(f"{name}: refused, {CELL_REPORT} is not a complete final report:\n  "
                         + "\n  ".join(problems))
    keys = [f"seed{s}" for s in SEEDS]
    loo = list(rep["C5"]["seed0"])
    n_cells = 1 + len(keys) * (2 + len(loo))
    # the cell's definition (`learned`, scripts/v42_cell_report.py's C3); `learned_skills` lists
    # only the jobs with a skill record, which the learned door's jobs do not carry
    learned = {k: [j for j in JOBS if j in (rep["C3"][f"v42_{k}"].get("learned")
                                            or rep["C3"][f"v42_{k}"]["learned_skills"])]
               for k in keys}
    if len({tuple(v) for v in learned.values()}) != 1:
        raise SystemExit(f"{name}: refused, the seeds' v4.2 cells learn different jobs: "
                         f"{learned}")
    learned = learned["seed0"]
    scripted = [j for j in JOBS if j not in learned]

    seeds = {}
    for k in keys:
        c1, c2, c4 = rep["C1"][k], rep["C2"][k], rep["C4"][k]
        # (unrounded where the report gives it, so a label agrees with the filled text on a
        # tie such as 31.65)
        fair = c1.get("fair_exact", c1["fair"])
        rates = {"fair": fair, "v42": c1.get("v42_exact", c1["v42"]),
                 "v41style": c4["v41style"].get("per_hour_exact", c4["v41style"]["per_hour"])}
        rates |= {f"loo_{s}": rep["C5"][k][s]["loo"].get("per_hour_exact",
                                                          rep["C5"][k][s]["loo"]["per_hour"])
                  for s in loo}
        seeds[k] = {"rates_per_hour": rates,
                    "vs_fair_pct": {c: round(100 * (r / fair - 1), 1) for c, r in rates.items()
                                    if c != "fair"},
                    "C1": c1, "C2": c2}

    kinds = ["v42", "v41style"] + [f"loo_{s}" for s in loo]
    tick = {"v42": "v4.2", "v41style": "v4.1-\nstyle"} | {f"loo_{s}": f"{s}\nscripted"
                                                          for s in loo}
    marker = {"v42": "o", "v41style": "s"} | {f"loo_{s}": "D" for s in loo}
    every = [x for d in seeds.values() for x in d["rates_per_hour"].values()]
    span = (max(every) - min(every)) or 1.0
    gap = 1.4
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ticks, labels = [], []
    for g, k in enumerate(keys):
        s, base = SEEDS[g], g * (len(kinds) + gap)
        r = seeds[k]["rates_per_hour"]
        fair = r["fair"]
        ax.hlines(fair, base - 0.5, base + len(kinds) - 0.5, color=SCRIPT, lw=2.5, zorder=1)
        ax.text(base - 0.55, fair, f"fair\n{fair:.1f}", color="0.35", fontsize=7.5,
                ha="right", va="center")
        for i, kind in enumerate(kinds):
            xpos, val, big = base + i, r[kind], kind == "v42"
            ax.vlines(xpos, fair, val, color=LEARNED[s], lw=3 if big else 1.6, zorder=2)
            ax.plot(xpos, val, marker=marker[kind], ms=10 if big else 7, color=LEARNED[s],
                    mec="k" if big else LEARNED[s], zorder=3, ls="none")
            up = val >= fair
            ax.text(xpos, val + (0.06 if up else -0.06) * span,
                    f"{val:.1f}\n{seeds[k]['vs_fair_pct'][kind]:+.1f} %", ha="center",
                    va="bottom" if up else "top", fontsize=7)
            ticks.append(xpos)
            labels.append(tick[kind])
        c1, c2 = seeds[k]["C1"], seeds[k]["C2"]
        ax.text(base + (len(kinds) - 1) / 2, -0.13, f"training seed {s}\nC1 "
                f"{'MET' if c1['met'] else 'MISSED'}: {c1['change_pct']:+.1f} % "
                f"({c1['shifts_above']} shifts above)\nC2 {'MET' if c2['met'] else 'MISSED'}: "
                f"{c2['v42']} not tested, fair {c2['fair']}", ha="center", va="top",
                fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks, labels, fontsize=7.5)
    ax.set_xlim(-1.6, len(keys) * (len(kinds) + gap) - gap - 0.4)
    ax.set_ylim(min(every) - 0.3 * span, max(every) + 0.55 * span)
    ax.set_ylabel("judged modules per hour\n(pooled over the 6 final shifts)")
    ax.grid(axis="y", alpha=0.3)
    handles = [Line2D([], [], color=SCRIPT, lw=2.5, label="the fully scripted fair cell (the "
                      "one baseline)"),
               Line2D([], [], color=LEARNED[0], marker="o", ms=9, mec="k", lw=3,
                      label="the v4.2 cell (C1, C2)"),
               Line2D([], [], color=LEARNED[0], marker="s", ms=7, lw=1.6,
                      label="the v4.1-style cell: learned door and insertion only (C4)"),
               Line2D([], [], color=LEARNED[0], marker="D", ms=7, lw=1.6,
                      label="the v4.2 cell with one skill scripted (leave one out, C5)")]
    ax.legend(handles=handles, fontsize=7.5, loc="upper center", ncol=2, frameon=False)

    def who(seed_keys: list[str]) -> str:
        nums = [k.removeprefix("seed") for k in seed_keys]
        return f"seed{'s' if len(nums) > 1 else ''} {', '.join(nums)}"

    met = [k for k in keys if seeds[k]["C1"]["met"]]
    miss = [k for k in keys if not seeds[k]["C1"]["met"]]
    c1_line = ("C1 met by every seed" if not miss else "C1 missed by every seed" if not met
               else f"C1 met by {who(met)}, missed by {who(miss)}")
    ax.set_title(f"The v4.2 cell's final shifts ({n_cells} cells × {len(FINAL_SHIFTS)} shifts, "
                 f"seeds {FINAL_SHIFTS[0]}-{FINAL_SHIFTS[-1]}), each learned cell against the "
                 f"fair cell: {c1_line}\nlearned in each v4.2 cell: {', '.join(learned)}; "
                 f"scripted: {', '.join(scripted) or 'nothing'}; shade: the training seed",
                 fontsize=9)
    fig.tight_layout()
    write(fig, name, {"what": "the cell's final shifts: judged modules per hour per training "
                      "seed, every learned cell against the fair cell (scripts/"
                      "v42_cell_report.py: C1, C2, C4's v4.1-style cell, C5's leave-one-out "
                      "cells)", "cells": n_cells, "shifts": FINAL_SHIFTS,
                      "learned_in_v42": learned, "scripted_in_v42": scripted,
                      "leave_one_out": loo, "seeds": seeds}, listed, [CELL_REPORT])


FIGURES_ALL = {
    "v4_2_unload_r2_learning":
        lambda m, a: unload_learning(m, UNLOAD_R2, "v4_2_unload_r2_learning"),
    "v4_2_unload_r2_dev": lambda m, a: unload_dev(m, UNLOAD_R2, "v4_2_unload_r2_dev"),
    "v4_2_place_gap": lambda m, a: place_gap(m),
    "v4_2_place_gap_clamp_pads": lambda m, a: place_gap_clamp_pads(m),
    "v4_2_unload_r3_learning": unload_r3_learning,
    "v4_2_unload_r3_dev": unload_r3_dev,
    "v4_2_unload_r3_handoffs": unload_r3_handoffs,
    "v4_2_cell_c1": cell_c1,
}


# ---------------------------------------------------------------------------------------------
# --stage: copy a figure's inputs into results/ and list them


def stage_inputs(name: str, pilot_only: bool) -> list[str]:
    if name == "v4_2_unload_r3_learning":
        return r3_learning_inputs(pilot_only)
    if name == "v4_2_unload_r3_dev":
        return [UNLOAD_R3["dev"].format(s=s) for s in SEEDS]
    if name == "v4_2_unload_r3_handoffs":
        return r3_handoff_inputs()
    return [CELL_REPORT]


def raw_sources(runs: Path) -> dict[str, Path]:
    """Where the runs and the launchers wrote round 3's files (scratch, not committed)."""
    src = {}
    for spec in r3_runs(pilot_only=False).values():
        src[spec["validation"]] = runs / spec["run"] / "eval" / "cells.jsonl"
        src[spec["curriculum"]] = runs / spec["run"] / "curriculum.jsonl"
    for s in SEEDS:
        src[UNLOAD_R3["dev"].format(s=s)] = R3_LOGS / UNLOAD_R3["dev_scratch"].format(s=s)
    return src


def stage(name: str, ref: str | None, runs: Path, pilot_only: bool) -> None:
    manifest = json.loads((ROOT / MANIFEST).read_text())
    listed, sources = manifest["inputs"], raw_sources(runs)
    r3_validation = {r["validation"] for r in r3_runs(pilot_only=False).values()}
    r3_curriculum = {r["curriculum"] for r in r3_runs(pilot_only=False).values()}
    steps = UNLOAD_R3["steps"]
    commit = None
    if ref:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", ref],
                             capture_output=True, text=True)
        if out.returncode:
            raise SystemExit(f"--from {ref}: not a git ref here")
        commit = out.stdout.strip()
    added, failed = [], []
    for rel in stage_inputs(name, pilot_only):
        if rel in listed:
            continue
        if ref:
            out = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{rel}"],
                                 capture_output=True)
            if out.returncode:
                failed.append(f"{rel}: not committed at {ref}")
                continue
            data, source = out.stdout, f"{ref} {commit}:{rel}"
        else:
            raw = sources.get(rel)
            if raw is None or not raw.exists():
                failed.append(f"{rel}: no file at {raw or 'a known scratch path'} (use --from "
                              "REF for a committed copy)")
                continue
            data = raw.read_bytes()
            source = f"scratch only: {raw}, copied {datetime.date.today().isoformat()}"
        if rel in r3_validation or rel in r3_curriculum:  # a finished run only
            got = [json.loads(x)["timesteps"] for x in data.decode().splitlines() if x.strip()]
            if rel in r3_validation and got != list(range(100_000, steps + 1, 100_000)):
                failed.append(f"{rel}: not a finished run ({len(got)} validations, the last at "
                              f"{got[-1] if got else None})")
                continue
            if rel in r3_curriculum and (not got or got[-1] < steps - 100_000):
                failed.append(f"{rel}: not a finished run (the curriculum's last record at "
                              f"{got[-1] if got else None})")
                continue
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        listed[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "source": source}
        added.append(rel)
    if added:
        (ROOT / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    for rel in added:
        print(f"listed {rel} ({listed[rel]['source']})")
    if failed:
        raise SystemExit(f"--stage {name}: {len(failed)} input(s) not staged:\n  "
                         + "\n  ".join(failed))
    print(f"--stage {name}: every input listed in {MANIFEST}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(FIGURES_ALL))
    parser.add_argument("--r3-pilot-only", action="store_true",
                        help="round 3's learning curves for its two pilots alone (pilot 2 was "
                        "NO-GO, so no seeds were trained)")
    parser.add_argument("--stage", choices=["v4_2_unload_r3_learning", "v4_2_unload_r3_dev",
                                            "v4_2_unload_r3_handoffs", "v4_2_cell_c1"],
                        help="copy this figure's missing inputs into results/ and list them")
    parser.add_argument("--from", dest="ref", help="--stage: copy from this git ref")
    parser.add_argument("--runs", type=Path, help="--stage: the run directories (default ./runs)")
    args = parser.parse_args(argv)
    if args.stage:
        stage(args.stage, args.ref, args.runs or ROOT / "runs", args.r3_pilot_only)
        return
    listed = check_inputs()
    print(f"{len(listed)} inputs match {MANIFEST}")
    refused = []
    for name in args.only or FIGURES_ALL:
        try:
            FIGURES_ALL[name](listed, args)
        except SystemExit as exc:
            if exc.code in (None, 0):
                raise
            refused.append(str(exc.code))
            plt.close("all")
    if refused:
        raise SystemExit(f"{len(refused)} figure(s) refused, nothing written for them:\n"
                         + "\n".join(refused))


if __name__ == "__main__":
    main()
