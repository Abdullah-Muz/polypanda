"""v4.3 write-up figures from the cell model's outputs (docs/v4_3_writeup_outline.md sections 5-7,
on v42-figures): 5.1 from the baselines, 6.1 from the training runs, 7.1-7.3 from the model
one-shot. The learned scheduler is the headline; the rules are the baselines beside it.

- **Figure 5.1** (`--baselines`, the outline's optional figure for Table 5.1), per judged scenario
  (S-45; S-v43 at 5 %) and evaluation cell: each rule and search against svf-imm on the
  development set, the mean per-shift paired difference 100 (rule / svf - 1) % with its 95 %
  t-interval (as scripts/v43_baselines.py's summary), the searches on their subsets, the
  cell's bar (decision 4) marked. From `results/v4/v43_baselines/dev.json`.
- **Figure 6.1** (`--runs`), per judged scenario: per training seed and round, the policy against
  svf on the validation stream at every validation, pooled over the evaluation cells (mean, 95 %
  t-interval) and its weakest cell's mean (the binding unit lets no cell be worse), from each run's
  `eval/paired_svf.json[l]` (training/scheduler_eval.py, on by `eval_paired_svf`). Development
  readings, never a result.
- **Figure 7.1** (`--rules --policy`), the binding unit, **hybrid**: no cell worse, the win
  pooled (decided by the user on 2026-12-19, superseding every cell of 2026-12-11;
  docs/v4_3_targets.md section 5.3; Table 7.1): per judged scenario, per evaluation cell and
  training seed, the mean per-shift paired difference against that cell's bar, 100 (policy / bar
  - 1) % in judged modules per hour, with its 95 % t-interval and the cell's verdict (S1-S3, as
  scheduler_v43_report pairs them: scheduling/v43_eval.judge_seed); the S1 (-0.5 %) and S2
  (+0.5 %) margins marked; each seed's weakest cell (a cell failing S1 or S3 makes the seed's
  verdict a miss) marked, and the seed's pooled mean and interval (the pooled S2 decides a win).
- **Figure 7.2**, where the policy differs from svf: (a) per seed and judged scenario, the share
  of its decisions svf would make (Wilson 95 %), pooled over the cells; (b) modules loaded per
  tester per shift (A lid, B drawer, C pneumatic), svf-imm and each seed, per judged scenario,
  pooled over the cells.
- **Figure 7.3**, the pooled reading (Table 7.2's unit, reported, not binding): per seed, the
  distribution of the per-shift paired difference against each shift's cell's bar, pooled over
  the cells and both lengths, the margins and the mean with its 95 % t-interval.
Each figure's numbers are also written as JSON beside it.

**Refuses** (every reason at once, nothing written):
- 5.1: no baselines file yet (the baselines run once the v4.2 cell lock exists); not the
  development set's (digest); incomplete (no bar), or without svf or lw; cells not the seven
  evaluation cells; a judged scenario or svf missing for a cell.
- 6.1: a run without `eval/paired_svf.json(l)` (trained without `eval_paired_svf`, or before
  it existed: say so, nothing to plot), or with no validation line; a run that is not a
  scheduler's.
- 7.1-7.3: runs that are not the one-shot's, or not paired (set, digest, cells, lock, variants:
  scheduler_v43_report.pairing_problems); a set digest not the committed one; the stretch set
  (no bar); a policy run whose seed is not its name's; outputs without the per-tester loads
  (scheduling/v43_eval.Loads); a lock whose judged unit is not the binding one (hybrid).
- All: PLACEHOLDER timing or a smoke baseline unless `--smoke`, and `--smoke` writing under the
  repository's docs/ (stand-in figures are never committed as results).

  uv run python scripts/plot_v43_model.py --baselines results/v4/v43_baselines/dev.json \
      --out-dir docs/figures
  uv run python scripts/plot_v43_model.py --runs runs/cell_scheduler_r1_seed{0,1,2} \
      --out-dir docs/figures
  uv run python scripts/plot_v43_model.py --rules results/v4/v43_final/rules_final.json \
      --policy seed0=<json> seed1=<json> seed2=<json> --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from evaluate_scheduler_dev import baselines_problems  # noqa: E402
from scheduler_v43_report import pairing_problems  # noqa: E402

from polypanda.scheduling import v43_eval as ev  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "results" / "v4" / "v43_baselines" / "dev.json"
TESTERS = ("A", "B", "C")
LABEL = {"s45": "S-45", "v43": "S-v43 (5 % false fails)"}
VERDICT_COLOR = {"win": "tab:green", "tie": "tab:blue", "miss": "tab:red"}
QUANTILES = (1, 5, 25, 50, 75, 95, 99)
SMOKE = "SMOKE / stand-in data: NOT a result"


def _placeholders(cells: dict) -> list[str]:
    return sorted(c for c, x in (cells or {}).items() if x.get("placeholder"))


def smoke_problems(placeholder: list[str], smoke: bool, out_dir: Path) -> list[str]:
    out = []
    if placeholder and not smoke:
        out.append(f"PLACEHOLDER timing in cells {placeholder}: stand-in data, only with --smoke")
    if smoke and out_dir.resolve().is_relative_to((ROOT / "docs").resolve()):
        out.append(f"--smoke writes {out_dir} under docs/: stand-in figures are never "
                   "committed as results (write them elsewhere)")
    return out


# --- figures 7.1-7.3: the model one-shot ----------------------------------------------------------
def problems(rules: dict, policies: dict[str, dict]) -> list[str]:
    out = []
    if rules.get("stretch") or rules.get("set") == "stretch":
        out.append("the stretch set has no bar: figures 7.1-7.3 are the final set's")
    if rules.get("set_digest") != ev.DIGESTS.get(rules.get("set"), "?"):
        out.append(f"the {rules.get('set')!r} set's digest {rules.get('set_digest')!r} is not "
                   "the committed one")
    unit = (rules.get("lock") or {}).get("judged_unit")
    if unit != ev.JUDGED_UNIT:
        out.append(f"the lock's judged unit is {unit!r}, not {ev.JUDGED_UNIT!r} (decided "
                   "2026-12-19): Figure 7.1 draws the binding unit")
    for name, pol in policies.items():
        out += [f"{name}: {x}" for x in pairing_problems(rules, pol)]
        if name != f"seed{pol.get('policy_seed')}":
            out.append(f"{name}= holds the run of seed {pol.get('policy_seed')}")
    for who, res in [("rules", rules), *policies.items()]:
        for v in ev.JUDGED:
            for c, x in (res.get("results") or {}).get(v, {}).items():
                s = x.get(ev.SVF) if who == "rules" else x
                if s is not None and "loads_A" not in s.get("mean", {}):
                    out.append(f"{who}, {v}, {c}: no per-tester loads (loads_A-C): an output "
                               "made before scheduling/v43_eval.Loads")
                    break
    return sorted(set(out), key=out.index)


def _diffs(rules: dict, pol: dict, v: str, c: str) -> np.ndarray:
    base = rules["results"][v][c][rules["bar"][v][c]]
    p, b = ev._aligned(pol["results"][v][c], base, "jph")
    return 100.0 * (np.asarray(p, float) / np.asarray(b, float) - 1.0)


def _quantiles(d: np.ndarray) -> dict:
    return {q: round(float(np.percentile(d, q)), 4) for q in QUANTILES}


def weakest(cells: dict) -> str:
    """The cell nearest to deciding a seed's miss under the binding unit (no cell worse): a cell
    that misses (S1 or S3 fails) first, then the lowest lower end of the 95 % interval (S1's
    check). (A per-cell tie or win no longer matters: the win is judged pooled.)"""
    return min(cells, key=lambda c: (cells[c]["verdict"] != "miss", cells[c]["ci95_%"][0]))


def fig71_data(rules: dict, policies: dict[str, dict]) -> dict:
    """Per judged scenario, seed and cell: the report's per-cell judgement (judge_seed)."""
    out = {}
    for v in ev.JUDGED:
        out[v] = {}
        for name, pol in policies.items():
            j = ev.judge_seed(pol["results"], rules["results"], rules["bar"], [v])[v]
            cells = {}
            for c, pc in j["per_cell"].items():
                s1 = pc["S1"]
                cells[c] = {"bar": pc["bar"], "n": s1["n"], "mean_%": s1["mean_%"],
                            "ci95_%": s1["ci95_%"], "better": s1["better"],
                            "worse": s1["worse"], "sign_test_p": s1["sign_test_p"],
                            "worse_share_p": s1["worse_share_p"],
                            "worse_share_limit": s1["worse_share_limit"],
                            "S1": s1["met"], "S2": pc["S2"]["met"], "S3": pc["S3"]["met"],
                            "skipped_per_shift": pc["S3"]["skipped_per_shift"],
                            "bar_skipped_per_shift": pc["S3"]["bar_skipped_per_shift"],
                            "verdict": pc["verdict"],
                            "quantiles_%": _quantiles(_diffs(rules, pol, v, c))}
            w = weakest(cells)
            u = j[ev.JUDGED_UNIT]
            out[v][name] = {"verdict": u["verdict"], "weakest_cell": w, "cells": cells,
                            "every_cell_verdict": j["every_cell"]["verdict"],
                            "pooled_mean_%": u["pooled_mean_%"],
                            "pooled_ci95_%": u["pooled_ci95_%"], "pooled_S2": u["pooled_S2"],
                            "pooled_S3": u["pooled_S3"]}
    return {"unit": ev.JUDGED_UNIT, "margins_%": {"S1": ev.S1_MARGIN, "S2": ev.S2_MARGIN},
            "scenarios": out}


def fig73_data(rules: dict, policies: dict[str, dict]) -> dict:
    """The pooled reading (Table 7.2's unit): per seed, every (cell, shift) against its cell's
    bar, in judge_seed's order."""
    out = {}
    for v in ev.JUDGED:
        out[v] = {}
        for name, pol in policies.items():
            d = np.concatenate([_diffs(rules, pol, v, c) for c in pol["results"][v]])
            m, lo, hi = ev.t_interval(d)
            out[v][name] = {"n": int(len(d)), "mean_%": round(m, 4),
                            "ci95_%": [round(lo, 4), round(hi, 4)],
                            "quantiles_%": _quantiles(d),
                            "diffs_%": [round(float(x), 4) for x in d]}
    return {"unit": "pooled", "binding": False,
            "margins_%": {"S1": ev.S1_MARGIN, "S2": ev.S2_MARGIN}, "scenarios": out}


def _pooled_loads(summaries: list[dict]) -> dict:
    n = sum(s["n"] for s in summaries)
    return {t: round(sum(s["mean"][f"loads_{t}"] * s["n"] for s in summaries) / n, 4)
            for t in TESTERS}


def fig72_data(rules: dict, policies: dict[str, dict]) -> dict:
    share, loads = {}, {}
    for v in ev.JUDGED:
        share[v], loads[v] = {}, {}
        cells = list(rules["results"][v])
        loads[v]["svf-imm"] = _pooled_loads([rules["results"][v][c][ev.SVF] for c in cells])
        for name, pol in policies.items():
            ch = [pol["results"][v][c]["choices"] for c in pol["results"][v]]
            k, n = sum(x["same_as_svf"] for x in ch), sum(x["decisions"] for x in ch)
            share[v][name] = {"same_as_svf": k, "decisions": n,
                              "share": round(k / n, 4) if n else None,
                              "wilson_95": [round(x, 4) for x in ev.wilson(k, n)] if n else None,
                              "invalid": sum(x["invalid"] for x in ch)}
            loads[v][name] = _pooled_loads([pol["results"][v][c] for c in pol["results"][v]])
    return {"share_as_svf": share, "loads_per_shift": loads}


def _margins(ax, data: dict) -> None:
    ax.axvline(0.0, color="0.3", lw=0.8)
    ax.axvline(data["margins_%"]["S1"], color="tab:red", ls="--", lw=1, label="S1 margin -0.5 %")
    ax.axvline(data["margins_%"]["S2"], color="tab:green", ls="--", lw=1,
               label="S2 margin +0.5 %")


def _failed(c: dict) -> str:
    bad = [k for k in ("S1", "S3") if not c[k]]
    return f" ({', '.join(bad)} not met)" if bad else ""


def plot71(data: dict, out: Path, tag: str = "") -> None:
    sc = data["scenarios"]
    seeds = list(next(iter(sc.values())))
    cells = list(next(iter(next(iter(sc.values())).values()))["cells"])
    rows = [(c, s) for c in cells for s in seeds]
    ypos, y = {}, 0.0
    for c in cells:
        for s in seeds:
            ypos[(c, s)] = y
            y += 1.0
        y += 0.6                                         # a gap between cells
    fig, axes = plt.subplots(len(sc), 1, figsize=(10.0, len(sc) * (1.4 + 0.27 * y) + 0.6),
                             squeeze=False)
    for ax, (v, by_seed) in zip(axes[:, 0], sc.items(), strict=True):
        for c, s in rows:
            x = by_seed[s]["cells"][c]
            m, (lo, hi) = x["mean_%"], x["ci95_%"]
            yy = ypos[(c, s)]
            col = VERDICT_COLOR[x["verdict"]]
            ax.errorbar(m, yy, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=4, capsize=3)
            if by_seed[s]["weakest_cell"] == c:
                ax.plot(m, yy, "s", ms=11, mfc="none", mec="k", mew=1.4)
        _margins(ax, data)
        labels, colors, bold = [], [], []
        for c, s in rows:
            x = by_seed[s]["cells"][c]
            head = f"{c}, bar {x['bar']}:  " if s == seeds[0] else ""
            w = by_seed[s]["weakest_cell"] == c
            labels.append(f"{head}{s}: {x['verdict']}{_failed(x)}"
                          + (" <- weakest" if w else ""))
            colors.append(VERDICT_COLOR[x["verdict"]])
            bold.append(w)
        ax.set_yticks([ypos[r] for r in rows], labels, fontsize=6.5)
        for lab, col, b in zip(ax.get_yticklabels(), colors, bold, strict=True):
            lab.set_color(col)
            if b:
                lab.set_fontweight("bold")
        ax.invert_yaxis()
        n = by_seed[seeds[0]]["cells"][cells[0]]["n"]
        ax.set_xlabel("difference against the cell's bar (% judged/h): mean per shift, 95 % t")
        ax.set_title(f"{LABEL.get(v, v)}: each cell its own check, {n} paired shifts per cell\n"
                     + "; ".join(f"{s}: {by_seed[s]['verdict']} (weakest "
                                 f"{by_seed[s]['weakest_cell']}; pooled "
                                 f"{by_seed[s]['pooled_mean_%']:+.2f} %)" for s in seeds),
                     fontsize=8)
        ax.legend(loc="lower left", fontsize=6.5)
    fig.suptitle("Figure 7.1: the learned scheduler against the bar, every cell\n(the binding "
                 "unit: a miss if any cell misses, the weakest boxed; the win judged pooled)"
                 + tag, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot73(data: dict, out: Path, tag: str = "") -> None:
    sc = data["scenarios"]
    fig, axes = plt.subplots(1, len(sc), figsize=(5.5 * len(sc), 3.6), squeeze=False)
    for ax, (v, seeds) in zip(axes[0], sc.items(), strict=True):
        names = list(seeds)
        ax.violinplot([seeds[n]["diffs_%"] for n in names], orientation="horizontal",
                      showextrema=False)
        for i, n in enumerate(names, 1):
            m, (lo, hi) = seeds[n]["mean_%"], seeds[n]["ci95_%"]
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color="k", ms=4, capsize=3)
        _margins(ax, data)
        ax.set_yticks(range(1, len(names) + 1), names)
        ax.set_xlabel("per-shift difference against the cell's bar (% judged/h)")
        ax.set_title(f"{LABEL.get(v, v)}: {seeds[names[0]]['n']} paired shifts per seed",
                     fontsize=9)
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("Figure 7.3: the learned scheduler against the bar, pooled over the cells and "
                 "both lengths (Table 7.2's unit: reported, not binding)" + tag, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot72(data: dict, out: Path, tag: str = "") -> None:
    share, loads = data["share_as_svf"], data["loads_per_shift"]
    fig, axes = plt.subplots(1, 1 + len(loads), figsize=(4.2 * (1 + len(loads)), 3.6))
    ax = axes[0]
    names = list(next(iter(share.values())))
    w = 0.8 / len(share)
    for j, (v, seeds) in enumerate(share.items()):
        x = np.arange(len(names)) + j * w
        y = [seeds[n]["share"] for n in names]
        err = [[seeds[n]["share"] - seeds[n]["wilson_95"][0] for n in names],
               [seeds[n]["wilson_95"][1] - seeds[n]["share"] for n in names]]
        ax.bar(x, y, w, yerr=err, capsize=3, label=LABEL.get(v, v))
    ax.set_xticks(np.arange(len(names)) + w * (len(share) - 1) / 2, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of decisions svf would make")
    ax.set_title("(a) choices as svf (Wilson 95 %)")
    ax.legend(fontsize=7)
    for ax, (v, players) in zip(axes[1:], loads.items(), strict=True):
        who = list(players)
        w = 0.8 / len(who)
        for j, p in enumerate(who):
            ax.bar(np.arange(3) + j * w, [players[p][t] for t in TESTERS], w, label=p)
        ax.set_xticks(np.arange(3) + w * (len(who) - 1) / 2, ["A lid", "B drawer", "C pneum."])
        ax.set_ylabel("modules loaded per shift")
        ax.set_title(f"(b) loads per tester, {LABEL.get(v, v)}")
        ax.legend(fontsize=7)
    fig.suptitle("Figure 7.2: where the learned scheduler differs from svf" + tag, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- figure 5.1: the baselines on the development set ---------------------------------------------
def fig51_problems(b: dict, smoke: bool) -> list[str]:
    out = baselines_problems(b, smoke)
    cells = list(b.get("cells") or {})
    if not smoke and sorted(cells) != sorted(ev.EVAL_CELLS):
        out.append(f"the baselines ran cells {sorted(cells)}, not the seven evaluation cells "
                   f"{sorted(ev.EVAL_CELLS)}")
    res = b.get("results") or {}
    for v in ev.JUDGED:
        for c in cells:
            if ev.SVF not in res.get(v, {}).get(c, {}):
                out.append(f"no {ev.SVF} under {v} in cell {c}: nothing to pair against")
    return out


def _players(b: dict) -> list[str]:
    """The players against svf, in reading order: the bar's candidates, the other rules, the
    searches."""
    ran = set(b["players"])
    order = [*ev.BAR_CANDIDATES, *ev.RULE_NAMES, *ev.SEARCHES]
    return [p for p in dict.fromkeys(order) if p in ran and p != ev.SVF]


def fig51_data(b: dict) -> dict:
    """Per judged scenario, cell and player: the paired % against svf on the player's shifts,
    computed as scripts/v43_baselines.summary does."""
    out = {}
    players = _players(b)
    for v in ev.JUDGED:
        out[v] = {}
        for c in b["cells"]:
            ps = b["results"][v][c]
            svf = ps[ev.SVF]
            row = {}
            for p in players:
                if p not in ps:
                    continue
                pv, bv = ev._aligned({"per_shift": svf["per_shift"]}, ps[p], "jph")
                pr = ev.paired(bv, pv)
                row[p] = {"n": pr["n"], "mean_%": pr["mean_%"], "ci95_%": pr["ci95_%"],
                          "better": pr["better"], "worse": pr["worse"]}
            out[v][c] = {"bar": (b.get("bar") or {}).get(v, {}).get(c), "players": row,
                         "svf_judged_per_hour": svf["mean"]["judged_per_hour"]}
    return {"against": ev.SVF, "players": players, "scenarios": out}


def plot51(data: dict, out: Path, tag: str = "") -> None:
    sc = data["scenarios"]
    players = data["players"]
    cells = list(next(iter(sc.values())))
    fig, axes = plt.subplots(len(sc), len(cells),
                             figsize=(2.2 * len(cells) + 1.6, 0.2 * len(players) * len(sc) + 2),
                             squeeze=False, sharey=True)
    y = {p: i for i, p in enumerate(players)}
    for r, (v, by_cell) in enumerate(sc.items()):
        for k, c in enumerate(cells):
            ax = axes[r][k]
            x = by_cell[c]
            for p, s in x["players"].items():
                m, (lo, hi) = s["mean_%"], s["ci95_%"]
                bar = p == x["bar"]
                col = ("k" if bar else "tab:purple" if p in ev.SEARCHES
                       else "tab:orange" if p in ev.BAR_CANDIDATES else "0.45")
                ax.errorbar(m, y[p], xerr=[[m - lo], [hi - m]], fmt="*" if bar else "o",
                            color=col, ms=7 if bar else 3, capsize=2, lw=0.9)
            ax.axvline(0.0, color="0.3", lw=0.8)
            ax.set_title(f"{c}\n{LABEL.get(v, v)}; bar {x['bar']}", fontsize=7)
            ax.tick_params(labelsize=6)
            if r == len(sc) - 1:
                ax.set_xlabel("% vs svf-imm", fontsize=7)
    n = {p: next((by_cell[c]["players"][p]["n"] for by_cell in sc.values()
                  for c in by_cell if p in by_cell[c]["players"]), 0) for p in players}
    labels = [f"{p} ({n[p]} shifts{', upper bound' if p == 'offline' else ''})"
              if p in ev.SEARCHES else p for p in players]
    for r in range(len(sc)):
        axes[r][0].set_yticks(range(len(players)), labels, fontsize=6)
    axes[0][0].invert_yaxis()
    fig.suptitle("Figure 5.1: each rule and search against svf on the development set, per "
                 "cell\n(mean paired difference, 95 % t; the bar, decision 4, starred; orange: "
                 "the bar's other candidates; purple: the searches)" + tag, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- figure 6.1: training, the policy against svf on the validation stream ------------------------
RUN_NAME = re.compile(r"cell_scheduler(?:_raw)?_(r\d+[a-z]?)_seed(\d+)")


def read_run(run: Path) -> tuple[dict | None, list[str]]:
    """A run's paired-with-svf validation log, or why there is none."""
    head, lines = run / "eval" / "paired_svf.json", run / "eval" / "paired_svf.jsonl"
    meta_f = run / "metadata.yaml"
    meta = yaml.safe_load(meta_f.read_text()) if meta_f.exists() else {}
    task = (meta or {}).get("skill")
    if task not in ("cell_scheduler", "cell_scheduler_raw"):
        return None, [f"{run}: a {task!r} run (metadata.yaml), not a scheduler's"]
    if not head.exists() or not lines.exists():
        return None, [f"{run}: no eval/paired_svf.json(l): trained without eval_paired_svf "
                      "(TrainConfig; training/scheduler_eval.py), so its validation was never "
                      "paired with svf (eval/evaluations.npz holds only returns): no input for "
                      "Figure 6.1"]
    h = json.loads(head.read_text())
    rows = [json.loads(x) for x in lines.read_text().splitlines() if x.strip()]
    if not rows:
        return None, [f"{run}: eval/paired_svf.jsonl holds no validation"]
    m = RUN_NAME.search(run.name)
    label = (f"{m.group(1)} seed{m.group(2)}" if m else run.name) + (
        " (raw)" if task == "cell_scheduler_raw" else "")
    return {"run": str(run), "label": label, "seed": meta.get("seed"), "task": task,
            "cells": h["cells"], "n_shifts_per_cell": len(h["shifts"]), "rows": rows}, []


def fig61_data(runs: list[dict]) -> dict:
    out = {}
    for v in ev.JUDGED:
        out[v] = {}
        for r in runs:
            pts = []
            for row in r["rows"]:
                x = row["variants"][v]
                cells = x["cells"]
                w = min(cells, key=lambda c: cells[c]["mean_%"])
                pts.append({"timesteps": row["timesteps"], "mean_%": x["pooled"]["mean_%"],
                            "ci95_%": x["pooled"]["ci95_%"], "n": x["pooled"]["n"],
                            "worst_cell": w, "worst_cell_mean_%": cells[w]["mean_%"],
                            "share_as_svf": round(x["same_as_svf"] / x["decisions"], 4)
                            if x["decisions"] else None})
            out[v][r["label"]] = {"run": r["run"], "points": pts}
    return {"against": ev.SVF, "stream": "validation",
            "margins_%": {"S1": ev.S1_MARGIN, "S2": ev.S2_MARGIN}, "scenarios": out}


def plot61(data: dict, out: Path, tag: str = "") -> None:
    sc = data["scenarios"]
    fig, axes = plt.subplots(1, len(sc), figsize=(6.0 * len(sc), 3.8), squeeze=False)
    colors = plt.cm.tab10.colors
    for ax, (v, runs) in zip(axes[0], sc.items(), strict=True):
        for i, (label, r) in enumerate(runs.items()):
            t = np.array([p["timesteps"] for p in r["points"]], float)
            m = np.array([p["mean_%"] for p in r["points"]])
            lo = np.array([p["ci95_%"][0] for p in r["points"]])
            hi = np.array([p["ci95_%"][1] for p in r["points"]])
            wc = np.array([p["worst_cell_mean_%"] for p in r["points"]])
            col = colors[i % len(colors)]
            ax.plot(t, m, "-o", ms=3, color=col, label=f"{label}: pooled")
            ax.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(t, wc, ":", color=col, lw=1, label=f"{label}: weakest cell")
        ax.axhline(0.0, color="0.3", lw=0.8)
        ax.axhline(data["margins_%"]["S1"], color="tab:red", ls="--", lw=0.8)
        ax.axhline(data["margins_%"]["S2"], color="tab:green", ls="--", lw=0.8)
        ax.set_xlabel("decisions (environment steps)")
        ax.set_ylabel("paired difference against svf (% judged/h)")
        ax.set_title(f"{LABEL.get(v, v)}: validation stream, paired with svf", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.suptitle("Figure 6.1: learning curves against svf (development readings, not results; "
                 "band: 95 % t, pooled over the evaluation cells)" + tag, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- the command line -----------------------------------------------------------------------------
def refuse(what: str, bad: list[str]) -> int:
    print(f"REFUSED, {what}:\n  - " + "\n  - ".join(bad))
    return 1


def write(out_dir: Path, name: str, src: dict, data: dict) -> None:
    (out_dir / f"{name}.json").write_text(json.dumps({"source": src, **data}, indent=1) + "\n")


def main_51(a) -> int:
    if not a.baselines.exists():
        return refuse("figure 5.1", [
            f"not yet: {a.baselines} does not exist. It is scripts/v43_baselines.py's output on "
            "the development set, which runs once the v4.2 cell lock lists the cells' visit "
            "times (docs/v4_3_tooling.md section 2)"])
    b = json.loads(a.baselines.read_text())
    bad = fig51_problems(b, a.smoke) + smoke_problems(_placeholders(b.get("cells")), a.smoke,
                                                      a.out_dir)
    if bad:
        return refuse("figure 5.1", bad)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d = fig51_data(b)
    tag = f"\n{SMOKE}" if a.smoke else ""
    write(a.out_dir, "v43_fig5_1", {"baselines": str(a.baselines), "set": b["set"],
                                    "set_digest": b["set_digest"], "smoke": bool(b["smoke"])}, d)
    plot51(d, a.out_dir / "v43_fig5_1.png", tag)
    print(f"wrote {a.out_dir}/v43_fig5_1.png (+ .json)")
    return 0


def main_61(a) -> int:
    runs, bad = [], []
    for r in a.runs:
        got, why = read_run(r)
        bad += why
        if got:
            runs.append(got)
            bad += smoke_problems(_placeholders(got["cells"]), a.smoke, a.out_dir)
    if not runs and not bad:
        bad.append("no run")
    if bad:
        return refuse("figure 6.1", sorted(set(bad), key=bad.index))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d = fig61_data(runs)
    write(a.out_dir, "v43_fig6_1", {"runs": [str(r) for r in a.runs]}, d)
    plot61(d, a.out_dir / "v43_fig6_1.png", f"\n{SMOKE}" if a.smoke else "")
    print(f"wrote {a.out_dir}/v43_fig6_1.png (+ .json)")
    return 0


def main_7(a) -> int:
    rules = json.loads(a.rules.read_text())
    pols = {k: json.loads(Path(v).read_text()) for k, v in (x.split("=", 1) for x in a.policy)}
    bad = problems(rules, pols) + smoke_problems(_placeholders(rules.get("cells")), a.smoke,
                                                 a.out_dir)
    if bad:
        return refuse("figures 7.1-7.3", bad)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d71, d72, d73 = fig71_data(rules, pols), fig72_data(rules, pols), fig73_data(rules, pols)
    src = {"rules": str(a.rules), "policy": {k: str(v) for k, v in
                                             (x.split("=", 1) for x in a.policy)},
           "set": rules["set"], "set_digest": rules["set_digest"]}
    for name, data in (("v43_fig7_1", d71), ("v43_fig7_2", d72), ("v43_fig7_3", d73)):
        write(a.out_dir, name, src, data)
    tag = f"\n{SMOKE}" if a.smoke else ""
    plot71(d71, a.out_dir / "v43_fig7_1.png", tag)
    plot72(d72, a.out_dir / "v43_fig7_2.png", tag)
    plot73(d73, a.out_dir / "v43_fig7_3.png", tag)
    for v, seeds in d71["scenarios"].items():
        for n, s in seeds.items():
            w = s["cells"][s["weakest_cell"]]
            p = d73["scenarios"][v][n]
            print(f"7.1 {v} {n}: {s['verdict']} ({ev.JUDGED_UNIT}; weakest {s['weakest_cell']} "
                  f"{w['mean_%']:+.3f} % {w['ci95_%']}); 7.3 pooled {p['mean_%']:+.3f} % "
                  f"{p['ci95_%']}")
    print(f"wrote {a.out_dir}/v43_fig7_1.png, v43_fig7_2.png, v43_fig7_3.png (+ .json)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baselines", type=Path, help="figure 5.1: scripts/v43_baselines.py's output")
    ap.add_argument("--runs", type=Path, nargs="+", help="figure 6.1: scheduler run directories")
    ap.add_argument("--rules", type=Path, help="figures 7.1-7.3: the one-shot's rules output")
    ap.add_argument("--policy", nargs="+", help="figures 7.1-7.3: seedS=<one-shot json>")
    ap.add_argument("--smoke", action="store_true",
                    help="stand-in data (PLACEHOLDER timing, a smoke baseline): labelled, never "
                         "under docs/")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    a = ap.parse_args(argv)
    modes = [m for m, on in (("--baselines", a.baselines), ("--runs", a.runs),
                             ("--rules/--policy", a.rules or a.policy)) if on]
    if len(modes) != 1:
        ap.error("one figure at a time: --baselines (5.1), --runs (6.1) or --rules with "
                 "--policy (7.1-7.3)")
    if modes[0] == "--baselines":
        return main_51(a)
    if modes[0] == "--runs":
        return main_61(a)
    if not (a.rules and a.policy):
        ap.error("figures 7.1-7.3 need both --rules and --policy")
    return main_7(a)


if __name__ == "__main__":
    sys.exit(main())
