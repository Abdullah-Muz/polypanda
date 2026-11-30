"""Tables for probes/pe_seat_check.py (docs/v4_2_place_env.md, section 1): the strengthened scripted
place with the tray camera's check against the simulator's, paired.

Usage: uv run python probes/pe_seat_analyze.py <part1.json> <part2.json> ...
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bl_common import rate, wilson  # noqa: E402


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def q(xs, p) -> float:
    return float(np.percentile(xs, p)) if len(xs) else float("nan")


def main() -> None:
    rows = [r for p in sys.argv[1:] for r in json.loads(Path(p).read_text())["rows"]]
    rows = [r for r in rows if "place" in r]
    n = len(rows)
    print(f"{n} places (paired)")
    summary = {}
    for v in ("sim", "cam"):
        pl = [r["place"][v] for r in rows]
        seated = sum(p["outcome"] == "seated" for p in pl)
        checks = [c for p in pl for c in p["checks"]]
        false_seated = sum(c["called"] and not c["truth"] for c in checks)
        false_unseated = sum((not c["called"]) and c["truth"] for c in checks)
        missed = sum(p["outcome"] != "seated" and p["checked"] for p in pl)
        needless = sum(1 for p in pl for c in p["checks"][:-1] if c["truth"])
        retries = [p["retries"] for p in pl]
        t = [p["time_place_s"] for p in pl]
        f = [p["peak_force"] for p in pl]
        lo, hi = wilson(seated, n)
        summary[v] = {"seated": seated, "n": n, "ci": [lo, hi], "checks": len(checks),
                      "false_seated_calls": false_seated,
                      "false_not_seated_calls": false_unseated,
                      "left_unseated_but_called_seated": missed,
                      "needless_retries": needless,
                      "retries": {k: retries.count(k) for k in sorted(set(retries))},
                      "time": [float(np.median(t)), q(t, 90), max(t), float(np.mean(t))],
                      "force": [float(np.median(f)), q(f, 90), max(f)],
                      "over50": sum(x > 50 for x in f)}
        print(f"\n== {v}: seated {rate(seated, n)}")
        print(f"   checks {len(checks)}: called seated but not (false 'seated') "
              f"{rate(false_seated, len(checks))}; called not seated but seated "
              f"{rate(false_unseated, len(checks))}")
        print(f"   places left unseated after a 'seated' call: {rate(missed, n)}")
        print(f"   needless retries (a retry of a module that was seated): "
              f"{rate(needless, n)}")
        print(f"   retries used: {summary[v]['retries']}")
        print(f"   time median/p90/max/mean: {np.median(t):.2f} / {q(t, 90):.2f} / "
              f"{max(t):.2f} / {np.mean(t):.3f} s")
        print(f"   tray force median/p90/max: {np.median(f):.1f} / {q(f, 90):.1f} / "
              f"{max(f):.1f} N; over 50 N: {rate(summary[v]['over50'], n)}")
        print("   checks that saw a module not seated (truth, seen):")
        for r, p in zip(rows, pl, strict=True):
            for c in p["checks"]:
                if not c["truth"] or not c["called"]:
                    print(f"     i={r['i']} truth={c['truth']} called={c['called']} "
                          f"tilt={c['tilt_deg']} top_off={c['top_off_mm']} "
                          f"seen_tilt={c.get('seen_tilt_deg')} seen_off={c.get('seen_off_mm')}"
                          f" -> {p['outcome']}, retries {p['retries']}")
    a = [r["place"]["sim"]["outcome"] == "seated" for r in rows]
    b = [r["place"]["cam"]["outcome"] == "seated" for r in rows]
    lost = sum(x and not y for x, y in zip(a, b, strict=True))
    gained = sum(y and not x for x, y in zip(a, b, strict=True))
    dt = [r["place"]["cam"]["time_place_s"] - r["place"]["sim"]["time_place_s"] for r in rows]
    differ = sum(abs(x) > 1e-9 for x in dt)
    print(f"\npaired, camera against sim: {gained} gained, {lost} lost (p = "
          f"{mcnemar(gained, lost):.3g}); time differs in {differ} places "
          f"(mean {np.mean(dt):+.3f} s)")
    # a position-only camera (no tilt): what it would have called at the same checks
    print("\nthe same checks judged by the top face's position alone (no tilt), offline:")
    for tol in (2.0, 3.0, 4.0, 5.0):
        cs = [c for r in rows for c in r["place"]["cam"]["checks"]]
        fs = sum(c["seen_off_mm"] <= tol and not c["truth"] for c in cs)
        fn = sum(c["seen_off_mm"] > tol and c["truth"] for c in cs)
        print(f"   tolerance {tol} mm: false 'seated' {fs}, false 'not seated' {fn} "
              f"of {len(cs)} checks")
    out = Path(sys.argv[1]).with_name("seat_check_summary.json")
    out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
