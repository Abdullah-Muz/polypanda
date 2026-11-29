"""v4.2 probes: summaries of the probe results (pr_extract, pr_pick, pr_present) as markdown-ready
text. Usage: pr_analyze.py <dir with the JSON results>."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pr_common import rate  # noqa: E402

H = 20.0     # mm, the module's half width


def q(vals, ps=(50, 90, 100)) -> str:
    v = np.asarray([x for x in vals if x is not None], float)
    if not len(v):
        return "-"
    return " / ".join(f"{np.percentile(v, p):.1f}" for p in ps)


def extraction(path: Path) -> None:
    d = json.loads(path.read_text())
    rows = d["rows"]
    n = len(rows)
    U = [r["unload"] for r in rows]
    print(f"\n### aim={d['aim']} pull={d['pull']}  ({path.name}, n={n})")
    print(f"- seated at the start: {sum(r['start']['seated'] for r in rows)}/{n}")
    held = sum(u["held"] for u in U)
    cleared = sum(u["cleared"] for u in U)
    pk = [max(u["peak"].get("grip", 0), u["peak"].get("pull", 0), u["peak"].get("carry", 0))
          for u in U]
    pkc = [max(u["peak_ctl"].get("grip", 0), u["peak_ctl"].get("pull", 0)) for u in U]
    over = sum(p > 50 for p in pk)
    over_c = sum(p > 50 for p in pkc)
    over30 = sum(p > 30 for p in pk)
    tilt_in = [u["tilt_in_nest_deg"] for u in U]
    jam = [u["stretch_in_nest_mm"] > 2.0 for u in U]
    cocked = sum(t > 2.0 for t in tilt_in)
    final_cocked = sum(u["final_tilt_deg"] > 2.0 for u in U)
    ok = sum(u["held"] and u["cleared"] and p <= 50 and t <= 2.0 and u["final_tilt_deg"] <= 2.0
             for u, p, t in zip(U, pk, tilt_in, strict=True))
    print(f"- grasped (weld engaged): {rate(held, n)}")
    print(f"- out and held at the carry height: {rate(cleared, n)}")
    print(f"- nest force over 50 N (2 ms steps, any phase): {rate(over, n)}; "
          f"at the cell's 50 ms samples: {rate(over_c, n)}; over 30 N: {rate(over30, n)}")
    print(f"- jammed (weld stretched > 2 mm while in the nest): {rate(sum(jam), n)}")
    print(f"- cocked in the nest (tilt > 2 deg on the way out): {rate(cocked, n)}")
    print(f"- cocked in the hand at the end (tilt > 2 deg): {rate(final_cocked, n)}")
    print(f"- **clean extraction** (held, out, <= 50 N, never > 2 deg): {rate(ok, n)}")
    print(f"- peak nest force, grip phase (median / p90 / max N): "
          f"{q([u['peak'].get('grip', 0) for u in U])}")
    print(f"- peak nest force, pull (median / p90 / max N): "
          f"{q([u['peak'].get('pull', 0) for u in U])}")
    print(f"- tilt in the nest (median / p90 / max deg): {q(tilt_in)}; final tilt in hand: "
          f"{q([u['final_tilt_deg'] for u in U])}")
    print(f"- weld stretch in the nest (median / p90 / max mm): "
          f"{q([u['stretch_in_nest_mm'] for u in U])}")
    print(f"- unload time (median s): {np.median([u['time_unload_s'] for u in U]):.2f}, "
          f"pull {np.median([u['time_pull_s'] for u in U]):.2f}")
    for t in ("TA", "TB", "TC"):
        idx = [k for k, r in enumerate(rows) if r["tester"] == t]
        print(f"  - {t}: clean {rate(sum(1 for k in idx if (U[k]['held'] and U[k]['cleared'] and pk[k] <= 50 and tilt_in[k] <= 2 and U[k]['final_tilt_deg'] <= 2)), len(idx))}; "
              f"over 50 N {sum(pk[k] > 50 for k in idx)}; pull peak median "
              f"{np.median([U[k]['peak'].get('pull', 0) for k in idx]):.1f} N; tilt in nest "
              f"median {np.median([tilt_in[k] for k in idx]):.1f}")
    # in-hand offset the cell does not know (true - believed), hand frame (mm)
    dif = np.array([np.asarray(u["o_true_mm"][:2]) - np.asarray(u["o_bel_mm"][:2]) for u in U
                    if u["held"]])
    if len(dif):
        print(f"- in-hand offset unknown to the cell (|true - believed|, median / p90 / max mm):"
              f" {q(np.linalg.norm(dif, axis=1))}")
    places = [r["place"] for r in rows if "place" in r]
    if places:
        for how in places[0]:
            place_summary(how, [p[how] for p in places])


def misses(dr, dt, yaw_deg, c) -> int:
    th = np.radians(np.abs(yaw_deg))
    grow = H * (np.cos(th) + np.sin(th) - 1)
    return int(np.sum((np.abs(dr) + grow > c) | (np.abs(dt) + grow > c)))


def place_summary(how: str, P: list[dict]) -> None:
    n = len(P)
    dr = np.array([p["radial_mm"] for p in P])
    dt = np.array([p["tangential_mm"] for p in P])
    yaw = np.array([p["yaw_deg"] for p in P])
    res = (yaw - np.array([p["bearing_deg"] for p in P]) + 45) % 90 - 45
    r = np.hypot(dr, dt)
    up = sum(p["upright"] and p["on_bench"] for p in P)
    print(f"  - place **{how}** (n={n}): upright on the bench {up}/{n}; landing offset |d| "
          f"median / p90 / max {q(r)} mm; radial mean {dr.mean():+.2f} sd {dr.std():.2f}, "
          f"tangential mean {dt.mean():+.2f} sd {dt.std():.2f} mm; yaw vs the tray "
          f"(as placed) |median| {np.median(np.abs(yaw)):.1f} max {np.abs(yaw).max():.1f} deg, "
          f"residual after the bearing (a scripted fix) |median| {np.median(np.abs(res)):.2f} "
          f"max {np.abs(res).max():.2f} deg")
    for c in (1.0, 2.0, 3.0):
        print(f"    - walls {c:.0f} mm per side: miss as placed {rate(misses(dr, dt, yaw, c), n)}"
              f"; with the yaw fixed {rate(misses(dr, dt, res, c), n)}; position only "
              f"{rate(misses(dr, dt, np.zeros(n), c), n)}")


def picks(path: Path) -> None:
    d = json.loads(path.read_text())
    rows = d["rows"]
    n = len(rows)
    print(f"\n### picks ({path.name}, n={n})")
    for w in ("truth", "camera"):
        P = [r[w] for r in rows]
        held = sum(p["held"] and p["attached_end"] for p in P)
        knocked = sum(p["tilt_end_deg"] > 10 or p["tilt_at_grip_deg"] > 10 for p in P)
        print(f"- {w}: held {rate(held, n)}; knocked over (tilt > 10 deg) {knocked}; tilt at the"
              f" grip (median / max deg) {q([p['tilt_at_grip_deg'] for p in P], (50, 100))};"
              f" pushed on the belt by the"
              f" fingers (median / p90 / max mm) "
              f"{q([np.hypot(*p['pushed_mm']) for p in P])}")
    D = [r["diff"] for r in rows if r["diff"]]
    rib = [r["rib_diff_deg"] for r in rows if r["rib_diff_deg"] is not None]
    wrong = sum(abs(x) > 45 for x in rib)
    dp = np.array([x["dpos_mm"] for x in D])
    print(f"- grasp offset camera vs truth (|d|, median / p90 / max mm): "
          f"{q([x['dpos_norm_mm'] for x in D])}; per hand axis sd "
          f"{', '.join(f'{v:.3f}' for v in dp.std(axis=0))} mm; rotation (median / p90 / max deg)"
          f" {q([x['drot_deg'] for x in D], (50, 90, 100))}")
    print(f"- wrong key face (rib off by > 45 deg in the hand): {rate(wrong, len(rib))}; "
          f"rib difference median / max {np.median(np.abs(rib)):.3f} / "
          f"{np.max(np.abs(rib)):.3f} deg")
    print(f"- the truth pick's own spread (|rel_pos - mean| per tester, p90 mm): " + ", ".join(
        f"{t} {np.percentile(np.linalg.norm(np.array([r['truth']['grasp']['rel_pos'] for r in rows if r['episode']['tester'] == t and r['truth']['grasp']]) - np.mean([r['truth']['grasp']['rel_pos'] for r in rows if r['episode']['tester'] == t and r['truth']['grasp']], axis=0), axis=1) * 1000, 90):.3f}"
        for t in ("TA", "TB", "TC")))


def inserts(path: Path) -> None:
    d = json.loads(path.read_text())
    rows = d["rows"]
    n = len(rows)
    print(f"\n### insertion from the grasps: {d['who']} ({path.name}, n={n} paired)")
    for w in ("truth", "camera"):
        s = sum(r[w]["success"] for r in rows)
        fails = {}
        for r in rows:
            if not r[w]["success"]:
                fails[r[w]["failure"]] = fails.get(r[w]["failure"], 0) + 1
        print(f"- {w} grasp: success {rate(s, n)}; failures {fails}; time median "
              f"{np.median([r[w]['time_s'] for r in rows]):.2f} s; peak force median "
              f"{np.median([r[w]['peak_force'] for r in rows]):.1f} N")
    both = sum(r["truth"]["success"] and not r["camera"]["success"] for r in rows)
    rev = sum(r["camera"]["success"] and not r["truth"]["success"] for r in rows)
    print(f"- discordant pairs: truth-only success {both}, camera-only success {rev}")


def present(path: Path) -> None:
    d = json.loads(path.read_text())
    rows = [r for r in d["rows"] if "truth" in r]
    n = len(rows)
    print(f"\n### presentation ({path.name}, n={n}; skipped {len(d['rows']) - n})")
    for w in ("truth", "belief"):
        P = [r[w] for r in rows]
        print(f"- {w}: label seen (noisy) {rate(sum(p['label_seen'] for p in P), n)}; clean "
              f"{rate(sum(p['label_seen_clean'] for p in P), n)}; front held "
              f"{sum(p['front_held'] for p in P)}; defect read {sum(p['defect'] for p in P)};"
              f" white share median / min {np.median([p['white'] for p in P]):.3f} / "
              f"{min(p['white'] for p in P):.3f}; label px offset |median| / max "
              f"{np.median([np.hypot(*p['label_px']) for p in P]):.1f} / "
              f"{max(np.hypot(*p['label_px']) for p in P):.1f}; front angle median / max "
              f"{np.median([p['front_angle_deg'] for p in P]):.1f} / "
              f"{max(p['front_angle_deg'] for p in P):.1f} deg")
    P = [r["truth"] for r in rows] + [r["belief"] for r in rows]
    print(f"- label speed at the capture (median / p90 / max mm/s): "
          f"{q([p['v_label_capture_mm_s'] for p in P])}; TCP "
          f"{q([p['v_tcp_capture_mm_s'] for p in P])}; peak label speed in the swing "
          f"{q([p['v_label_peak_swing_mm_s'] for p in P])}")
    print(f"- belief error (deg, median / p90 / max): {q([r['belief_err_deg'] for r in rows])};"
          f" module tilt in hand {q([r['tilt_in_hand'] for r in rows])}")
    for s in d["sweep"]:
        print(f"- sweep i={s['i']}: yaw " + ", ".join(
            f"{k}:{'Y' if v[0] else 'n'}{v[1]:.2f}" for k, v in s["yaw"].items())
            + " | depth " + ", ".join(f"{k}:{'Y' if v[0] else 'n'}{v[1]:.2f}"
                                       for k, v in s["depth"].items())
            + " | down " + ", ".join(f"{k}:{'Y' if v[0] else 'n'}{v[1]:.2f}"
                                     for k, v in s["down"].items()))


def main() -> None:
    root = Path(sys.argv[1])
    for p in sorted(root.glob("ex_*.json")):
        extraction(p)
    for p in sorted(root.glob("pk_*.json")):
        picks(p)
    for p in sorted(root.glob("in_*.json")):
        inserts(p)
    for p in sorted(root.glob("pres*.json")):
        present(p)


if __name__ == "__main__":
    main()
