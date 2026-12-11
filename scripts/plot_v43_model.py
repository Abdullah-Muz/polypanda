"""v4.3 write-up figures 7.1 and 7.2 (docs/v4_3_writeup_outline.md section 7 on v42-release-prep),
from the model one-shot's outputs (scripts/evaluate_scheduler_v43.py --set final --one-shot:
the rules' run once, each locked seed's run once), paired exactly as scripts/scheduler_v43_report.py
pairs them.

- **Figure 7.1**, per judged scenario (S-45; S-v43 at 5 %): per training seed, the distribution
  of the per-shift paired difference against the bar, 100 (policy / bar - 1) % in judged modules
  per hour, each shift against its own cell's bar (decision 4), pooled over the cells and both
  lengths; the S1 margin (-0.5 %) and the S2 margin (+0.5 %) marked, and the mean with its 95 %
  t-interval.
- **Figure 7.2**, where the policy differs from svf: (a) per seed and judged scenario, the share
  of its decisions svf would make (Wilson 95 %), pooled over the cells; (b) modules loaded per
  tester per shift (A lid, B drawer, C pneumatic), svf-imm and each seed, per judged scenario,
  pooled over the cells.
Each figure's numbers are also written as JSON beside it.

**Refuses** (every reason at once): runs that are not the one-shot's, or not paired (set, digest,
cells, lock, variants: scheduler_v43_report.pairing_problems); a set digest not the committed
one; the stretch set (no bar); a policy run whose seed is not its name's; outputs without the
per-tester loads (scheduling/v43_eval.Loads).

  uv run python scripts/plot_v43_model.py --rules results/v4/v43_final/rules_final.json \
      --policy seed0=<json> seed1=<json> seed2=<json> --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from scheduler_v43_report import pairing_problems  # noqa: E402

from polypanda.scheduling import v43_eval as ev  # noqa: E402

TESTERS = ("A", "B", "C")
LABEL = {"s45": "S-45", "v43": "S-v43 (5 % false fails)"}


def problems(rules: dict, policies: dict[str, dict]) -> list[str]:
    out = []
    if rules.get("stretch") or rules.get("set") == "stretch":
        out.append("the stretch set has no bar: figures 7.1 and 7.2 are the final set's")
    if rules.get("set_digest") != ev.DIGESTS.get(rules.get("set"), "?"):
        out.append(f"the {rules.get('set')!r} set's digest {rules.get('set_digest')!r} is not "
                   "the committed one")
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


def paired_diffs(rules: dict, pol: dict, v: str) -> np.ndarray:
    """The per-shift % differences against each cell's bar, pooled over the cells, in
    judge_seed's order."""
    d = []
    for c in pol["results"][v]:
        base = rules["results"][v][c][rules["bar"][v][c]]
        p, b = ev._aligned(pol["results"][v][c], base, "jph")
        d += list(100.0 * (np.asarray(p, float) / np.asarray(b, float) - 1.0))
    return np.asarray(d)


def fig71_data(rules: dict, policies: dict[str, dict]) -> dict:
    out = {}
    for v in ev.JUDGED:
        out[v] = {}
        for name, pol in policies.items():
            d = paired_diffs(rules, pol, v)
            m, lo, hi = ev.t_interval(d)
            out[v][name] = {"n": int(len(d)), "mean_%": round(m, 4),
                            "ci95_%": [round(lo, 4), round(hi, 4)],
                            "quantiles_%": {q: round(float(np.percentile(d, q)), 4)
                                            for q in (1, 5, 25, 50, 75, 95, 99)},
                            "diffs_%": [round(float(x), 4) for x in d]}
    return {"margins_%": {"S1": ev.S1_MARGIN, "S2": ev.S2_MARGIN}, "scenarios": out}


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


def plot71(data: dict, out: Path, unit: str) -> None:
    sc = data["scenarios"]
    fig, axes = plt.subplots(1, len(sc), figsize=(5.5 * len(sc), 3.6), squeeze=False)
    for ax, (v, seeds) in zip(axes[0], sc.items(), strict=True):
        names = list(seeds)
        ax.violinplot([seeds[n]["diffs_%"] for n in names], orientation="horizontal",
                      showextrema=False)
        for i, n in enumerate(names, 1):
            m, (lo, hi) = seeds[n]["mean_%"], seeds[n]["ci95_%"]
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color="k", ms=4, capsize=3)
        ax.axvline(0.0, color="0.3", lw=0.8)
        ax.axvline(data["margins_%"]["S1"], color="tab:red", ls="--", lw=1, label="S1 -0.5 %")
        ax.axvline(data["margins_%"]["S2"], color="tab:green", ls="--", lw=1, label="S2 +0.5 %")
        ax.set_yticks(range(1, len(names) + 1), names)
        ax.set_xlabel("per-shift difference against the bar (% judged/h)")
        ax.set_title(f"{LABEL.get(v, v)}: {seeds[names[0]]['n']} paired shifts per seed")
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Figure 7.1: the learned scheduler against the bar (binding unit: {unit})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot72(data: dict, out: Path) -> None:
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
    fig.suptitle("Figure 7.2: where the learned scheduler differs from svf", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rules", type=Path, required=True)
    ap.add_argument("--policy", nargs="+", required=True, help="seedS=<one-shot json>")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    a = ap.parse_args(argv)
    rules = json.loads(a.rules.read_text())
    pols = {k: json.loads(Path(v).read_text()) for k, v in (x.split("=", 1) for x in a.policy)}
    bad = problems(rules, pols)
    if bad:
        print("REFUSED, figures 7.1-7.2:\n  - " + "\n  - ".join(bad))
        return 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d71, d72 = fig71_data(rules, pols), fig72_data(rules, pols)
    src = {"rules": str(a.rules), "policy": {k: str(v) for k, v in
                                             (x.split("=", 1) for x in a.policy)},
           "set": rules["set"], "set_digest": rules["set_digest"]}
    for name, data in (("v43_fig7_1", d71), ("v43_fig7_2", d72)):
        (a.out_dir / f"{name}.json").write_text(json.dumps({"source": src, **data}, indent=1)
                                                + "\n")
    plot71(d71, a.out_dir / "v43_fig7_1.png", rules["lock"].get("judged_unit", "?"))
    plot72(d72, a.out_dir / "v43_fig7_2.png")
    for v, seeds in d71["scenarios"].items():
        for n, s in seeds.items():
            print(f"7.1 {v} {n}: mean {s['mean_%']:+.3f} % {s['ci95_%']} (n {s['n']})")
    print(f"wrote {a.out_dir}/v43_fig7_1.png, v43_fig7_2.png (+ .json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
