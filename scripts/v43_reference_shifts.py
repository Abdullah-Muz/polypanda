"""v4.3 phase 2: the reference shifts the physics scheduler's bit-for-bit tests compare with.

Run once **before** `scheduler="policy"` was added to control/test_cell.py (on v43-dev at
3b4d2db, the v4.2 cell code of v42-integration 93b8104 with v43-plan merged), it writes
tests/data/v43_reference_shifts.json: per reference shift, run_shift's arguments (plain data)
and the fingerprint of everything the shift logged (the module records, the events, the door
log, the robot's activities, the testers' timeline and the KPIs; not its `config`, which names
the scheduler). tests/test_cell_scheduler.py runs the same arguments with today's code and
expects the same fingerprints: the existing schedulers' shifts are unchanged, bit for bit.

(2026-12-19) The fingerprint leaves out the KPIs in DESCRIPTIVE_KPIS: KPIs added to
evaluation/test_cell.kpis after the reference was run, which only count what the shift's own
records already hold (no course of a shift depends on them). Without this, adding them changed
every fingerprint with nothing in a shift changed: the v4.2 cell bug hunt's F3 (03b(i),
`not_tested_verdict` and `never_tested`, beside C2; docs/v4_2_cell.md section 21). With them left
out, the 3b4d2db fingerprints stand (checked on the landing's trial merge: both shifts' raw
fingerprints changed, e28a72d7902eae96 -> 8151bc0ac1aaea59 and 439b0b23930090e2 -> 9aa238ca654717c2,
and without the two KPIs both are the 3b4d2db ones again; both new KPIs are 0 in both shifts).

The shortest shifts that make the point (3 modules: every tester is served, and svf waits at a
running tester), at development seed 4 (docs/v4_2_cell.md: development seeds 4-99; never a
final shift's):
- `v41_lw`: v4.1's scripted cell as run_shift builds it by default, longest waiting (v4.1's
  scheduler);
- `fair_svf`: the v4.2 fully scripted fair cell (configs/v42_cells.yaml, every v4.2 condition)
  with svf, its visit times the headroom check's fit of v4.1's scripted cell
  (results/v4/v43_headroom/timing_scripted.json, the file the svf tests use; the v4.2 cells'
  own fits come with the cell lock).

Usage: uv run python scripts/v43_reference_shifts.py [--out tests/data/v43_reference_shifts.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMING = "results/v4/v43_headroom/timing_scripted.json"
LOGGED = ("modules", "events", "doors", "activities", "timeline", "kpis")
DESCRIPTIVE_KPIS = ("not_tested_verdict", "never_tested")     # F3 (2026-12-19): see above


def fingerprint(result: dict) -> str:
    """sha256 prefix (16 hex digits) of everything a shift logged but its config."""
    h = hashlib.sha256()
    for k in LOGGED:
        v = result[k]
        if k == "kpis":
            v = {x: y for x, y in v.items() if x not in DESCRIPTIVE_KPIS}
        h.update(json.dumps(v, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def reference_kwargs() -> dict[str, dict]:
    from polypanda.evaluation import v42_cell
    fair = v42_cell.run_kwargs(v42_cell.resolve("fair"), n=3, seed=4,
                               visit_times=str(ROOT / TIMING))
    fair["visit_times"] = TIMING                     # (relative to the repository)
    return {"v41_lw": {"n": 3, "seed": 4}, "fair_svf": fair}


def build(kw: dict) -> dict:
    """run_shift's arguments from the stored plain data."""
    from polypanda.evaluation import v42_cell
    kw = v42_cell.build_kwargs(kw)
    if kw.get("visit_times"):
        kw["visit_times"] = str(ROOT / kw["visit_times"])
    return kw


def main() -> None:
    from polypanda.evaluation.test_cell import run_shift
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "tests/data/v43_reference_shifts.json")
    args = p.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    out = {"about": "v4.3 reference shifts (scripts/v43_reference_shifts.py), run before "
                    "scheduler='policy' existed", "commit": commit, "shifts": {}}
    for name, kw in reference_kwargs().items():
        t0 = time.perf_counter()
        r = run_shift(**build(kw))
        k = r["kpis"]
        out["shifts"][name] = {
            "kwargs": kw, "fingerprint": fingerprint(r),
            "summary": {"shift_s": k["shift_s"], "sorted": k["sorted"],
                        "not_tested": k["not_tested"],
                        "served": [a["tester"] for a in r["activities"]
                                   if a["what"] == "drive" and a["module"] is None]},
            "wall_s": round(time.perf_counter() - t0, 1)}
        print(name, out["shifts"][name], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
