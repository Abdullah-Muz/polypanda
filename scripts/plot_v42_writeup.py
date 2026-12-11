"""The v4.2 write-up's figures, from committed results only.

No simulation, training or evaluation: every number plotted is read from a result file listed,
with its sha256, in results/v4/v42_figures/inputs.json. The script checks every listed input
first and refuses to plot if one is missing or differs.

Usage: uv run python scripts/plot_v42_writeup.py [--only NAME ...]

Each figure NAME is written as docs/figures/NAME.png, with the numbers it plots in
results/v4/v42_figures/NAME.json.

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

Pending figures (hooks): each prints its TODO and writes nothing until its inputs are copied
into results/ and listed in inputs.json.
- v4_2_unload_r3_learning and v4_2_unload_r3_dev: TODO(unload r3), round 3 by the same
  functions as round 2 (docs/v4_2_unload_r3.md; variant B, 4M steps).
- v4_2_cell_c1: TODO(v4.2 cell), the cell's final shifts, C1 and C2 per training seed, from
  scripts/v42_cell_report.py's --json output.

Comparisons have one baseline only: the speed-matched fair script of each skill.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path("results/v4/v42_figures/inputs.json")
FIGURES = Path("docs/figures")
DATA = Path("results/v4/v42_figures")
SEEDS = (0, 1, 2)

LEARNED = [plt.cm.Blues(s) for s in (0.85, 0.65, 0.45)]  # one shade per training seed
SCRIPT = "0.6"  # the speed-matched script, the one baseline (as scripts/plot_cell_heights.py)
BAR = "tab:red"  # a pre-registered bar

UNLOAD_R2 = {
    "round": "round 2",
    "log": "results/v4/v42_figures/scratch_copies/v42_unload_r2_seed{s}.log",
    "validation": "results/v4/v42_unload_r2/seed{s}_validation_cells.jsonl",
    "dev": "results/v4/v42_unload_r2/dev_seed{s}.json",
}
# TODO(unload r3): set these to round 3's committed names when its results exist (variant B,
# docs/v4_2_unload_r3.md section 5: dev_r3b_seed{s}.json; the validation and log names follow
# round 2's), copy them in, and list each with its sha256 in inputs.json.
UNLOAD_R3 = {
    "round": "round 3",
    "log": "results/v4/v42_figures/scratch_copies/v42_unload_r3b_seed{s}.log",
    "validation": "results/v4/v42_unload_r3/r3b_seed{s}_validation_cells.jsonl",
    "dev": "results/v4/v42_unload_r3/dev_r3b_seed{s}.json",
}
PLACE_GAP = {
    "judge": ["results/v4/v42_cell/place_gap/judge_seeds01.json",
              "results/v4/v42_cell/place_gap/judge_C_seeds01.json",
              "results/v4/v42_cell/place_gap/judge_seed2.json",
              "results/v4/v42_cell/place_gap/judge_C_seed2.json"],
    "describe": ["results/v4/v42_cell/place_gap/describe_EIC_seeds01.json",
                 "results/v4/v42_cell/place_gap/describe_EIC_seeds2.json"],
}
# TODO(v4.2 cell): the cell report of the final shifts, once run (scripts/v42_cell_report.py
# results/v4/v42_cell/final --json <this path>); copy it in and list it in inputs.json.
CELL_REPORT = "results/v4/v42_cell/final/report.json"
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


# ---------------------------------------------------------------------------------------------
# the unload: learning curves and the development read (round 2 now, round 3 by the same code)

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
    if not listed_all(listed, inputs):
        print(f"{name}: TODO({'unload r3' if 'r3' in name else 'inputs'}): pending, "
              f"its inputs are not in {MANIFEST}")
        return
    seeds = {}
    for s in SEEDS:
        log = read_log(ROOT / spec["log"].format(s=s))
        val = [json.loads(x) for x in
               (ROOT / spec["validation"].format(s=s)).read_text().splitlines() if x.strip()]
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


def unload_dev(listed: dict, spec: dict, name: str) -> None:
    inputs = [spec["dev"].format(s=s) for s in SEEDS]
    if not listed_all(listed, inputs):
        print(f"{name}: TODO({'unload r3' if 'r3' in name else 'inputs'}): pending, "
              f"its inputs are not in {MANIFEST}")
        return
    seeds, script = {}, None
    for s in SEEDS:
        d = json.loads((ROOT / spec["dev"].format(s=s)).read_text())
        p, summ = d["summary"]["paired_with_script"], d["summary"]
        u1, u2, u3 = p["U1"], p["U2_time"], p["U3_nest_force_p90"]
        seeds[str(s)] = {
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
        this = {"success": p["script_success"], "nest_force_p90_n": u3["script"],
                "set": summ["set"], "n": summ["n"]}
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

    ax = axes[2]  # U3
    ax.bar(x, [d["U3_policy_p90_n"] for d in v], 0.6, color=LEARNED)
    ax.bar(3, script["nest_force_p90_n"], 0.6, color=SCRIPT)
    bar = v[0]["U3_win_at_ratio"] * script["nest_force_p90_n"]
    ax.axhline(bar, color=BAR, ls="--", lw=1)
    ax.text(3.45, bar - 1.9, f"win at {v[0]['U3_win_at_ratio']:g} × the script's or less",
            color=BAR, fontsize=8, ha="right")
    for i, d in enumerate(v):
        ax.text(i, d["U3_policy_p90_n"] + 0.4, f"{d['U3_ratio']:.2f}×\n"
                f"{'met' if d['U3_met'] else 'MISSED'}", ha="center", fontsize=7.5)
    ax.text(3, script["nest_force_p90_n"] + 0.4, f"{script['nest_force_p90_n']:.1f} N",
            ha="center", fontsize=7.5)
    ax.set_ylim(0, max(d["U3_policy_p90_n"] for d in v) + 6)
    ax.set_ylabel("N")
    ax.set_title("U3 gentler: nest-force p90 (2 ms)", fontsize=9)

    for i, ax in enumerate(axes):
        ticks = x + ([] if i == 1 else [3])
        ax.set_xticks(ticks, names + ([] if i == 1 else ["script"]), fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    def verdict(u: str) -> str:
        met = [str(s) for s in SEEDS if seeds[str(s)][f"{u}_met"]]
        miss = [str(s) for s in SEEDS if not seeds[str(s)][f"{u}_met"]]
        if not miss:
            return f"{u} met by every seed"
        if not met:
            return f"{u} missed by every seed"
        return (f"{u} met by seed{'s' if len(met) > 1 else ''} {', '.join(met)}, missed by "
                f"seed{'s' if len(miss) > 1 else ''} {', '.join(miss)}")

    fig.suptitle(f"Learned unload, {spec['round']}: final checkpoints on {script['set']} "
                 f"({n} episodes, a development read), each paired with the speed-matched "
                 f"script\n{'; '.join(verdict(u) for u in ('U1', 'U2', 'U3'))}", fontsize=10)
    fig.tight_layout()
    write(fig, name, {"what": f"the unload's {spec['round']} on {script['set']}, paired with "
                      "the speed-matched script (U1-U3 as the dev evaluator applies them)",
                      "seeds": seeds, "script": script}, listed, inputs)


# ---------------------------------------------------------------------------------------------
# the place-gap replay


def place_gap(listed: dict) -> None:
    name, inputs = "v4_2_place_gap", PLACE_GAP["judge"] + PLACE_GAP["describe"]
    if not listed_all(listed, inputs):
        raise SystemExit(f"{name}: inputs not in {MANIFEST}")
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
    if not listed_all(listed, inputs):
        raise SystemExit(f"{name}: inputs not in {MANIFEST}")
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
# the cell's final shifts (pending)


def cell_c1(listed: dict) -> None:
    name = "v4_2_cell_c1"
    if CELL_REPORT not in listed:
        print(f"{name}: TODO(v4.2 cell): pending, {CELL_REPORT} is not in {MANIFEST}")
        return
    report = json.loads((ROOT / CELL_REPORT).read_text())
    if report["integrity"]["problems"]:
        raise SystemExit(f"{CELL_REPORT}: integrity problems {report['integrity']['problems']}")
    seeds = {k: {"C1": report["C1"][k], "C2": report["C2"][k]}
             for k in sorted(report["C1"]) if report["C1"][k] != "PENDING"}
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for i, r in enumerate(seeds.values()):
        c1, c2 = r["C1"], r["C2"]
        ax.bar(i - 0.18, c1["v42"], 0.34, color=LEARNED[i],
               label="the v4.2 cell (learned)" if i == 0 else None)
        ax.bar(i + 0.18, c1["fair"], 0.34, color=SCRIPT,
               label="the fully scripted fair cell" if i == 0 else None)
        ax.text(i - 0.18, c1["v42"] + 0.5, f"{c1['v42']:.1f}\n{c2['v42']} not tested",
                ha="center", fontsize=7.5)
        ax.text(i + 0.18, c1["fair"] + 0.5, f"{c1['fair']:.1f}\n{c2['fair']} not tested",
                ha="center", fontsize=7.5)
    ax.set_xticks(range(len(seeds)), [k.replace("seed", "seed ") for k in seeds])
    ax.set_xlim(-0.6, len(seeds) - 0.4)
    ax.set_ylim(0, 1.15 * max(max(r["C1"]["v42"], r["C1"]["fair"]) for r in seeds.values()))
    ax.set_ylabel("judged modules per hour (pooled over the shifts)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("v4.2 cell against the fully scripted cell: C1 throughput and C2 not tested",
                 fontsize=10)
    fig.tight_layout()
    write(fig, name, {"what": "the cell's final shifts, C1 and C2 per training seed",
                      "seeds": seeds}, listed, [CELL_REPORT])


FIGURES_ALL = {
    "v4_2_unload_r2_learning": lambda m: unload_learning(m, UNLOAD_R2, "v4_2_unload_r2_learning"),
    "v4_2_unload_r2_dev": lambda m: unload_dev(m, UNLOAD_R2, "v4_2_unload_r2_dev"),
    "v4_2_place_gap": place_gap,
    "v4_2_place_gap_clamp_pads": place_gap_clamp_pads,
    "v4_2_unload_r3_learning": lambda m: unload_learning(m, UNLOAD_R3, "v4_2_unload_r3_learning"),
    "v4_2_unload_r3_dev": lambda m: unload_dev(m, UNLOAD_R3, "v4_2_unload_r3_dev"),
    "v4_2_cell_c1": cell_c1,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(FIGURES_ALL))
    args = parser.parse_args()
    listed = check_inputs()
    print(f"{len(listed)} inputs match {MANIFEST}")
    for name in args.only or FIGURES_ALL:
        FIGURES_ALL[name](listed)


if __name__ == "__main__":
    main()
