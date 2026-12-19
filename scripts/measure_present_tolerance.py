"""v4.4 unload v2: the presentation-tolerance reading (docs/v4_4_preregistration.md sections 6 and
8; a diagnostic, reported, never gating; run before round 1's configs are committed, as the data
the bound G cites). The sweep idea of the development smoke (~/scratch/claude/chainpres/
chainpres.py --sweep), on the pre-registration's own seeds: the scripted unload, then section 5's
scripted presentation of its hand-off unshifted (the reference) and shifted along z by -4, -2, +1,
+2, +3, +4 and +6 mm, along x by +-2 and +-4 mm, and with the belief turned so that the twist
(the true rib minus the belief's, section 4's sign) is +-2 and +-4 deg; 60 training-stream
episodes, 20 per tester (the testers in turn), reset seeds 780200-780259
(v44_seeds.TOLERANCE_RESETS), presentation noise seeds 780430-780489 (TOLERANCE_PRESENT), one an
episode, the same across its shifts. The physics: polypanda.evaluation.unload_present
.ToleranceReading (ChainRunner's scripted unload and the chain's ChainPresenter).

  # the reading: only with the approved pre-registration at HEAD, the rendered judge, whole
  python scripts/measure_present_tolerance.py --out <json>
  # a rehearsal: throwaway seeds (free of every v44_seeds range), any n and judge
  python scripts/measure_present_tolerance.py --rehearsal --seed0 551300 --present0 551400 \\
      --n 3 --judge proxy --out <json>

An existing output is never overwritten; after each episode the rows so far go to <out>.part.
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

from polypanda.evaluation import unload_present as up  # noqa: E402
from polypanda.evaluation.v44_seeds import (  # noqa: E402
    TOLERANCE_PRESENT,
    TOLERANCE_RESETS,
    check_seeds,
)

JUDGES = ("render", "proxy")


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    return r.stdout.strip()


def problems(a, text: str | None = None) -> list[str]:
    """Why this run may not go (empty: it may). The reading: section 6's two sub-ranges whole,
    the rendered judge, the approved text at HEAD. A rehearsal: throwaway seeds only."""
    from polypanda.evaluation import v44_sets as vs
    bad = []
    resets = range(a.seed0, a.seed0 + a.n)
    pres = range(a.present0, a.present0 + a.n)
    if a.rehearsal:
        for what, seeds in (("reset", resets), ("presentation", pres)):
            try:
                check_seeds(seeds)
            except ValueError as e:
                bad.append(f"{e} (a rehearsal's {what} seeds must all be free)")
        if set(resets) & set(pres):
            bad.append("a rehearsal's reset and presentation seeds overlap")
        return bad
    if (a.seed0, a.seed0 + a.n - 1) != TOLERANCE_RESETS:
        bad.append(f"the reading resets on {TOLERANCE_RESETS[0]}-{TOLERANCE_RESETS[1]} (section "
                   f"6), not {a.seed0}-{a.seed0 + a.n - 1}")
    if (a.present0, a.present0 + a.n - 1) != TOLERANCE_PRESENT:
        bad.append(f"its presentation seeds are {TOLERANCE_PRESENT[0]}-{TOLERANCE_PRESENT[1]} "
                   f"(section 6), not {a.present0}-{a.present0 + a.n - 1}")
    if a.judge != "render":
        bad.append("the reading is judged by the rendered rule (section 5's presentation)")
    if text is None:
        from polypanda.evaluation.v44_place import prereg_at_head
        text = prereg_at_head(ROOT)
    bad += vs.prereg_problems(text) if text else [f"no {vs.PREREG} at HEAD"]
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed0", type=int, default=TOLERANCE_RESETS[0])
    ap.add_argument("--present0", type=int, default=TOLERANCE_PRESENT[0])
    ap.add_argument("--n", type=int, default=up.TOLERANCE_N)
    ap.add_argument("--judge", choices=JUDGES, default="render")
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        print(f"REFUSE: {a.out} exists")
        return 2
    bad = problems(a)
    if bad:
        print("REFUSE:\n  " + "\n  ".join(bad))
        return 2
    import torch
    torch.set_num_threads(1)
    eps = up.tolerance_episodes(a.seed0, a.present0, a.n)
    reading = up.ToleranceReading(a.judge)
    res: dict = {"what": "the presentation-tolerance reading (docs/v4_4_preregistration.md "
                         "section 8; scripts/measure_present_tolerance.py): a diagnostic, never "
                         "gating" + (": a REHEARSAL on throwaway seeds" if a.rehearsal else ""),
                 "git": git_head(), **reading.record, "judge": a.judge,
                 "seeds": {"reset": [a.seed0, a.seed0 + a.n - 1],
                           "present": [a.present0, a.present0 + a.n - 1]},
                 "shifts": up.tolerance_shifts(),
                 "twist": "the module's true rib minus the belief's (section 4's sign): the "
                          "belief turned by minus the shift",
                 **({"rehearsal": True} if a.rehearsal else {}), "rows": []}
    t0 = time.time()
    try:
        for e in eps:
            res["rows"].append(reading.episode(e))
            r = res["rows"][-1]
            ok = sum(v["success"] for v in (r.get("shifts") or {}).values())
            print(f"{e['i']} {e['tester']} unload {r['unload']['success']} "
                  f"presented ok {ok}/{len(r.get('shifts') or {})} {time.time() - t0:.0f}s",
                  flush=True)
            Path(a.out + ".part").write_text(json.dumps(res, default=float))
    finally:
        reading.close()
    res["summary"] = up.summarize_tolerance(res["rows"])
    res["wall_s"] = round(time.time() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    Path(a.out + ".part").unlink(missing_ok=True)
    print(json.dumps({k: v["ok_n"] for k, v in res["summary"]["shifts"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
