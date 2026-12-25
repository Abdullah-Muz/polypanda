"""v4.4 unload v2: G's sweep (docs/v4_4_preregistration.md section 4 item 1; the rule and the grip
at g: polypanda.evaluation.unload_g). Measures nothing binding by itself: its reading is what G is
committed from, with round 1's configs, before the pilot.

  # the sweep (reset seeds 780500-780599, v44_seeds.G_SWEEP): only with the approved
  # pre-registration at HEAD; the candidates follow the rule (unload_g.next_candidate)
  python scripts/measure_unload_g.py --out <json>
  # a rehearsal: throwaway reset seeds (free of every v44_seeds range), the candidates given
  python scripts/measure_unload_g.py --rehearsal --seed0 551000 --n 1 --candidates 20,0 --out <json>

The env: B2's for evaluation (configs/cell_unload_r3b2.yaml; unload_g.sweep_config), the
speed-matched scripted unload. Each episode also records the TCP's real height over the believed
centre at the grip's close (unload_g.CloseHeight; revision 3, option (i)), reported per candidate
beside the commanded g (n, median, p10/p90, min/max, median less g); since the change of
2026-12-18 (section 15) G = min(g*, the close median at g* rounded down to 0.5 mm), g* the
highest qualifying candidate (unload_g.select_g). An existing output is never overwritten; after
each candidate the sweep so far is written to <out>.part.

The physics runs as ONE job under the machine's slot (section 9's cap; v44-tools10,
polypanda.training.v44_selfslot): after its checks the script replaces itself with v44_jobs' slot
holder, which waits for a slot under the shared lock and starts the script again (`--in-slot`) as
the job. `--no-wait`: no slot free, start nothing (exit 75). `--slot-ps FILE` (a rehearsal's
only): a stand-in `ps -eo pid=,ppid=,args=` listing for the count.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polypanda.evaluation import unload_g as ug  # noqa: E402
from polypanda.evaluation.v44_seeds import G_SWEEP, check_seeds  # noqa: E402
from polypanda.training import v44_selfslot as ss  # noqa: E402


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    return r.stdout.strip()


def problems(a, text: str | None = None) -> list[str]:
    """Why this run may not go (empty: it may). The sweep: G_SWEEP's 100 seeds whole, the
    candidates the rule's, the approved text at HEAD. A rehearsal: throwaway seeds only."""
    from polypanda.evaluation import v44_sets as vs
    bad = []
    seeds = range(a.seed0, a.seed0 + a.n)
    if a.rehearsal:
        try:
            check_seeds(seeds)
        except ValueError as e:
            bad.append(f"{e} (a rehearsal's seeds must all be free)")
        if not a.candidates:
            bad.append("a rehearsal names its --candidates")
        return bad
    if (a.seed0, a.seed0 + a.n - 1) != G_SWEEP:
        bad.append(f"the sweep runs reset seeds {G_SWEEP[0]}-{G_SWEEP[1]} (section 4), not "
                   f"{a.seed0}-{a.seed0 + a.n - 1}")
    if a.candidates:
        bad.append("the sweep's candidates are the rule's (no --candidates)")
    if getattr(a, "slot_ps", None) is not None:
        bad.append("--slot-ps is a rehearsal's: the sweep counts the machine's jobs")
    if text is None:
        from polypanda.evaluation.v44_place import prereg_at_head
        text = prereg_at_head(ROOT)
    bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    return bad


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed0", type=int, default=G_SWEEP[0])
    ap.add_argument("--n", type=int, default=ug.N)
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--candidates", default=None,
                    help="a rehearsal's g values, mm, comma-separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-wait", action="store_true",
                    help="no job slot free: start nothing (exit 75)")
    ap.add_argument("--slot-ps", type=Path,
                    help="a rehearsal's stand-in `ps -eo pid=,ppid=,args=` listing for the count")
    ap.add_argument(ss.IN_SLOT, dest="in_slot", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        print(f"REFUSE: {a.out} exists")
        return 2
    bad = (ss.in_slot_problems(ss.parent_args()) if a.in_slot else []) + problems(a)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    if not a.in_slot:                   # the physics: one job, started by the slot
        ss.exec_in_slot(ss.slot_argv(Path(__file__), argv, label=Path(__file__).stem,
                                     no_wait=a.no_wait, ps=a.slot_ps))
        return 0                        # (reached only if exec_in_slot is a stand-in)
    import torch
    torch.set_num_threads(1)
    from polypanda.environments.cell_unload import CellUnloadEnv, ScriptedUnloadPolicy
    # the output's folder before any physics: the partial saves go beside it
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cfg, sha = ug.sweep_config(ROOT)
    env = CellUnloadEnv(cfg)
    policy = ScriptedUnloadPolicy(cfg)
    seeds = list(range(a.seed0, a.seed0 + a.n))
    given = [float(x) for x in a.candidates.split(",")] if a.candidates else None
    res: dict = {"what": "G's sweep (docs/v4_4_preregistration.md section 4 item 1; "
                         "scripts/measure_unload_g.py)" + (": a REHEARSAL on throwaway seeds, "
                                                           "never G" if a.rehearsal else ""),
                 "git": git_head(), "config": "configs/cell_unload_r3b2.yaml for_evaluation",
                 "config_sha256": sha, "grip_high_m": cfg.action.grip_high,
                 "script": "ScriptedUnloadPolicy (fast_scripts) gripping at g over the believed "
                           "centre (unload_g.GripAt)",
                 "seeds": [seeds[0], seeds[-1]], "n": a.n,
                 **({"rehearsal": True} if a.rehearsal else {}), "candidates": {}}
    results: dict = {}
    closes: dict = {}
    t0 = time.time()
    try:
        while True:
            if given is not None:
                left = [g for g in given if ug._key(g) not in results]
                g = left[0] if left else None
            else:
                g = ug.next_candidate(results, a.n)
            if g is None:
                break
            rows = ug.run_candidate(env, policy, g, seeds)
            results[ug._key(g)] = [r["z_mm"] for r in rows]
            closes[ug._key(g)] = [r["grip_close_mm"] for r in rows]
            res["candidates"][f"{g:g}"] = rows
            c = ug.close_stats(g, closes[ug._key(g)])
            print(f"g {g:+.1f} mm: {ug.count_ok(results[ug._key(g)])}/{a.n} at z <= 0 "
                  f"({sum(not r['success'] for r in rows)} failed); the TCP at the close "
                  f"median {c.get('median_mm')} mm (p10 {c.get('p10_mm')}, p90 "
                  f"{c.get('p90_mm')}), {time.time() - t0:.0f}s", flush=True)
            Path(a.out + ".part").write_text(json.dumps(res, indent=1))
    finally:
        env.close()
    if a.rehearsal:
        res["reading"] = {"verdict": None, "note": "a rehearsal: counts only, no G",
                          "sweep": [{"g_mm": g, "ok": ug.count_ok(v), "n": len(v),
                                     "tcp_at_close": ug.close_stats(g, closes[g])}
                                    for g, v in sorted(results.items(), reverse=True)]}
    else:
        res["reading"] = ug.select_g(results, a.n, close=closes)
    res["wall_s"] = round(time.time() - t0)
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out + ".part").unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in res["reading"].items() if k != "sweep"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
