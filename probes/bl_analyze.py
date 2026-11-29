"""v4.2 fair baselines: the summaries of docs/v4_2_baselines.md from the bl_*.py results.

Usage: uv run python probes/bl_analyze.py results/v4/v42_baselines
(reads chain_*.json, chain_ts1.json, picks.json, picks_ts1.json, insert_{search,policy}.json,
present.json there; writes summary.json and prints the tables)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from bl_common import rate, wilson

TESTERS = ("TA", "TB", "TC")


def load(paths) -> list[dict]:
    rows = []
    for p in paths:
        rows += json.loads(Path(p).read_text())["rows"]
    return sorted(rows, key=lambda r: r["i"])


def stats(xs, nd=2) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    return (f"{np.median(xs):.{nd}f} / {np.percentile(xs, 90):.{nd}f} / {max(xs):.{nd}f}")


def ci(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci": [round(lo, 4), round(hi, 4)]}


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p on b, c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def unloads(rows: list[dict], out: dict, label: str) -> None:
    us = [(r["tester"], r["unload"]) for r in rows]
    n = len(us)
    print(f"\n## Unload ({label}): {n} compliant pulls, camera-aimed")
    held = sum(u["held"] for _, u in us)
    clr = sum(u["cleared"] for _, u in us)
    jam = sum(u["stretch_in_nest_mm"] > 2.0 for _, u in us)
    cock = sum(u["tilt_in_nest_deg"] > 2.0 for _, u in us)
    f = [u["peak_force"] for _, u in us]
    print(f"- out and held: {rate(clr, n)} (held {held})")
    print(f"- jammed (weld stretched > 2 mm in the nest): {rate(jam, n)}")
    print(f"- cocked > 2 deg in the nest: {rate(cock, n)}")
    print(f"- peak nest force (2 ms) median/p90/max: {stats(f, 1)} N; "
          f"> 30 N {rate(sum(x > 30 for x in f), n)}; > 50 N {rate(sum(x > 50 for x in f), n)}")
    print(f"- at 50 ms: max {max(u['peak_force_50ms'] for _, u in us):.1f} N")
    s = {"n": n, "held": ci(clr, n), "jams": ci(jam, n), "cocked_in_nest": ci(cock, n),
         "peak_force": {"median": float(np.median(f)), "p90": float(np.percentile(f, 90)),
                        "max": max(f)},
         "over_30": ci(sum(x > 30 for x in f), n), "over_50": ci(sum(x > 50 for x in f), n),
         "by_tester": {}}
    print("\n| tester | n | in hand (vs hand axis) after 1 s, median / max | module to vertical, "
          "median / max | hand's own tilt, median | cocked > 2 deg in the hand | time median |")
    print("|---|---|---|---|---|---|---|")
    for t in TESTERS:
        ut = [u for tt, u in us if tt == t and u["held"]]
        if not ut:
            continue
        ih = [u["tilt_in_hand_1s_deg"] for u in ut]
        ab = [u["tilt_abs_1s_deg"] for u in ut]
        # (the first runs measured the hand's axis the wrong way round: 180 - x)
        hd = [min(u["hand_tilt_1s_deg"], 180.0 - u["hand_tilt_1s_deg"]) for u in ut]
        ck = sum(x > 2.0 for x in ih)
        tm = [u["time_unload_s"] for u in ut]
        print(f"| {t} | {len(ut)} | {np.median(ih):.2f} / {max(ih):.2f} deg | "
              f"{np.median(ab):.2f} / {max(ab):.2f} deg | {np.median(hd):.2f} deg | "
              f"{rate(ck, len(ut))} | {np.median(tm):.2f} s |")
        s["by_tester"][t] = {"n": len(ut), "in_hand_median": float(np.median(ih)),
                             "in_hand_max": max(ih), "abs_median": float(np.median(ab)),
                             "abs_max": max(ab), "hand_median": float(np.median(hd)),
                             "cocked": ci(ck, len(ut)), "time_median": float(np.median(tm))}
    tm = [u["time_unload_s"] for _, u in us]
    print(f"- unload time median/p90/max: {stats(tm)} s")
    s["time"] = {"median": float(np.median(tm)), "p90": float(np.percentile(tm, 90))}
    out[f"unload_{label}"] = s


def places(rows: list[dict], out: dict) -> None:
    pr = [r for r in rows if "place" in r]
    variants = list(pr[0]["place"]) if pr else []
    print(f"\n## Place at 1 mm per side ({len(pr)} places, paired)")
    print("\n| | " + " | ".join(variants) + " |")
    print("|---|" + "---|" * len(variants))
    res = {v: [r["place"][v] for r in pr] for v in variants}
    n = len(pr)
    s = {"n": n}

    def line(name, fn):
        print(f"| {name} | " + " | ".join(fn(v) for v in variants) + " |")

    for outcome in ("seated", "jammed", "tipped", "neighbour", "off"):
        line(outcome, lambda v, o=outcome: rate(sum(p["outcome"] == o for p in res[v]), n))
    line("retries used (0/1/2)", lambda v: "/".join(
        str(sum(p["retries"] == k for p in res[v])) for k in (0, 1, 2)))
    line("descents stopped on a wall", lambda v: rate(sum(p["stops"] > 0 for p in res[v]), n))
    line("tray force (2 ms) median/p90/max N", lambda v: stats([p["peak_force"] for p in res[v]],
                                                                1))
    line("tray force > 50 N", lambda v: rate(sum(p["peak_force"] > 50 for p in res[v]), n))
    line("time median/p90/max s", lambda v: stats([p["time_place_s"] for p in res[v]]))
    if "fixed" in res:
        def paired(v):
            if v == "fixed":
                return "-"
            b = sum(p["outcome"] == "seated" and q["outcome"] != "seated"
                    for p, q in zip(res["fixed"], res[v], strict=True))
            c = sum(p["outcome"] != "seated" and q["outcome"] == "seated"
                    for p, q in zip(res["fixed"], res[v], strict=True))
            return f"{c} gained, {b} lost (McNemar p = {mcnemar(b, c):.2g})"
        line("against fixed (paired)", paired)
    for v in variants:
        ps = res[v]
        k = sum(p["outcome"] == "seated" for p in ps)
        ft = [p["peak_force"] for p in ps]
        tm = [p["time_place_s"] for p in ps]
        s[v] = {"seated": ci(k, n),
                "jammed": ci(sum(p["outcome"] == "jammed" for p in ps), n),
                "tipped": ci(sum(p["outcome"] == "tipped" for p in ps), n),
                "other": ci(sum(p["outcome"] in ("neighbour", "off") for p in ps), n),
                "retries": {str(j): sum(p["retries"] == j for p in ps) for j in (0, 1, 2)},
                "stopped": ci(sum(p["stops"] > 0 for p in ps), n),
                "force": {"median": float(np.median(ft)), "p90": float(np.percentile(ft, 90)),
                          "max": max(ft)},
                "time": {"median": float(np.median(tm)), "p90": float(np.percentile(tm, 90)),
                         "max": max(tm)},
                "by_pocket_outer": ci(sum(p["outcome"] == "seated" for p in ps
                                          if p["pocket"] in (0, 3, 4, 7)),
                                      sum(p["pocket"] in (0, 3, 4, 7) for p in ps))}
        if v in ("retry", "both"):
            # the time of the places that needed a retry
            rt = [p["time_place_s"] for p in ps if p["retries"]]
            s[v]["time_retried_median"] = float(np.median(rt)) if rt else None
    out["place"] = s


def picks(path: Path, out: dict) -> None:
    rows = json.loads(path.read_text())["rows"]
    n = len(rows)
    held = sum(r["camera"]["held"] for r in rows)
    held_t = sum(r["truth"]["held"] for r in rows)
    both = [r for r in rows if "dpos_mm" in r]
    right = sum(abs(r["rib_diff_deg"]) < 45 for r in both)
    d = [float(np.linalg.norm(r["dpos_mm"])) for r in both]
    be = [float(np.linalg.norm(np.asarray(r["camera"]["belief_offset_mm"])
                               - np.asarray(r["camera"]["true_offset_mm"])))
          for r in both if "belief_offset_mm" in r["camera"]]
    across = [abs(r["camera"]["true_offset_mm"][1]) for r in both
              if "true_offset_mm" in r["camera"]]
    tm = [r["camera"]["time_s"] for r in rows]
    print(f"\n## Pick ({n} keyed picks off the belt, camera-aimed)")
    print(f"- held: {rate(held, n)} (truth-aimed: {rate(held_t, n)})")
    print(f"- right way round (rib within 45 deg of the truth pick's): {rate(right, len(both))}; "
          f"largest rib difference {max(abs(r['rib_diff_deg']) for r in both):.2f} deg")
    print(f"- the module in the hand against the truth pick's, median/p90/max: {stats(d)} mm "
          f"(along the pads; across them |offset| max {max(across):.3f} mm)")
    print(f"- the cell's belief of it against the truth, median/p90/max: {stats(be)} mm")
    print(f"- pick time median: {np.median(tm):.2f} s")
    out["pick"] = {"n": n, "held": ci(held, n), "held_truth_aim": ci(held_t, n),
                   "right_way_round": ci(right, len(both)),
                   "offset_vs_truth_mm": {"median": float(np.median(d)),
                                          "p90": float(np.percentile(d, 90)), "max": max(d)},
                   "belief_error_mm": {"median": float(np.median(be)),
                                       "p90": float(np.percentile(be, 90)), "max": max(be)},
                   "time_median": float(np.median(tm))}


def inserts(base: Path, out: dict) -> None:
    res = {}
    for who in ("search", "policy"):
        p = base / f"insert_{who}.json"
        if p.exists():
            res[who] = json.loads(p.read_text())["rows"]
    if not res:
        return
    print("\n## The insertion from the pick's grasps (paired)")
    s = {}
    for who, rows in res.items():
        n = len(rows)
        kt = sum(r["truth"]["success"] for r in rows)
        kc = sum(r["camera"]["success"] for r in rows)
        lost = sum(r["truth"]["success"] and not r["camera"]["success"] for r in rows)
        gained = sum(r["camera"]["success"] and not r["truth"]["success"] for r in rows)
        tt = [r["camera"]["time_s"] for r in rows if r["camera"]["success"]]
        ff = [r["camera"]["peak_force"] for r in rows]
        fails = defaultdict(int)
        for r in rows:
            if not r["camera"]["success"]:
                fails[r["camera"]["failure"]] += 1
        print(f"- {who}: from the camera pick's grasp {rate(kc, n)}; from the truth pick's "
              f"{rate(kt, n)}; {lost} lost, {gained} gained (McNemar p = "
              f"{mcnemar(lost, gained):.2g}); time median {np.median(tt):.2f} s; peak force "
              f"median/max {np.median(ff):.1f}/{max(ff):.1f} N; failures {dict(fails)}")
        s[who] = {"n": n, "camera": ci(kc, n), "truth": ci(kt, n), "lost": lost,
                  "gained": gained, "p": mcnemar(lost, gained),
                  "time_median": float(np.median(tt)), "failures": dict(fails)}
    if "search" in res and "policy" in res:
        a = {r["i"]: r["camera"]["success"] for r in res["search"]}
        b = {r["i"]: r["camera"]["success"] for r in res["policy"]}
        common = sorted(set(a) & set(b))
        pw = sum(b[i] and not a[i] for i in common)
        sw = sum(a[i] and not b[i] for i in common)
        print(f"- learned vs search on the same {len(common)} camera grasps: learned wins {pw}, "
              f"search wins {sw} (McNemar p = {mcnemar(pw, sw):.2g})")
        s["paired"] = {"n": len(common), "policy_only": pw, "search_only": sw,
                       "p": mcnemar(pw, sw)}
    out["insertion"] = s


def present(path: Path, out: dict) -> None:
    rows = json.loads(path.read_text())["rows"]
    n = len(rows)
    print(f"\n## Presentation ({n}, after the compliant camera-aimed unload)")
    s = {"n": n}
    for how in ("realistic", "truth"):
        k = sum(r[how]["label_seen"] for r in rows)
        kc = sum(r[how]["label_seen_clean"] for r in rows)
        fh = sum(r[how]["front_held"] for r in rows)
        tm = [r[how]["time_s"] for r in rows]
        v = [r[how]["v_label_capture_mm_s"] for r in rows]
        print(f"- {how}: label seen {rate(k, n)} (clean image {kc}/{n}); front under a finger "
              f"{fh}; time median/p90/max {stats(tm)} s; label speed at the capture median/max "
              f"{np.median(v):.1f}/{max(v):.1f} mm/s")
        s[how] = {"seen": ci(k, n), "seen_clean": ci(kc, n), "front_held": fh,
                  "time": {"median": float(np.median(tm)), "p90": float(np.percentile(tm, 90))},
                  "v_capture_median": float(np.median(v))}
    out["present"] = s


def stiffness_check(base: Path, rows5: list[dict], out: dict) -> None:
    p = base / "chain_ts1.json"
    if p.exists():
        r1 = {r["i"]: r for r in json.loads(p.read_text())["rows"]}
        print("\n## The stiffer grasp: torquescale 1 against 5 (the same unload episodes)")
        s = {}
        for t in TESTERS:
            pairs = [(r1[r["i"]]["unload"], r["unload"]) for r in rows5
                     if r["i"] in r1 and r["tester"] == t and r["unload"]["held"]
                     and r1[r["i"]]["unload"]["held"]]
            if not pairs:
                continue
            a = [x["tilt_in_hand_1s_deg"] for x, _ in pairs]
            b = [y["tilt_in_hand_1s_deg"] for _, y in pairs]
            fa = [x["peak_force"] for x, _ in pairs]
            fb = [y["peak_force"] for _, y in pairs]
            ta = [x["time_unload_s"] for x, _ in pairs]
            tb = [y["time_unload_s"] for _, y in pairs]
            ja = sum(x["stretch_in_nest_mm"] > 2 for x, _ in pairs)
            jb = sum(y["stretch_in_nest_mm"] > 2 for _, y in pairs)
            print(f"- {t} ({len(pairs)}): in hand median/max {np.median(a):.2f}/{max(a):.2f} -> "
                  f"{np.median(b):.2f}/{max(b):.2f} deg; cocked > 2 deg {sum(x > 2 for x in a)} -> "
                  f"{sum(x > 2 for x in b)}; peak force median/max {np.median(fa):.1f}/"
                  f"{max(fa):.1f} -> {np.median(fb):.1f}/{max(fb):.1f} N; jams {ja} -> {jb}; "
                  f"time median {np.median(ta):.2f} -> {np.median(tb):.2f} s")
            s[t] = {"n": len(pairs), "in_hand_ts1": [float(np.median(a)), max(a)],
                    "in_hand_ts5": [float(np.median(b)), max(b)],
                    "cocked_ts1": sum(x > 2 for x in a), "cocked_ts5": sum(x > 2 for x in b),
                    "force_ts1": [float(np.median(fa)), max(fa)],
                    "force_ts5": [float(np.median(fb)), max(fb)],
                    "time_ts1": float(np.median(ta)), "time_ts5": float(np.median(tb))}
        out["stiffness_unload"] = s
    p1, p5 = base / "picks_ts1.json", base / "picks.json"
    if p1.exists() and p5.exists():
        a = {r["i"]: r for r in json.loads(p1.read_text())["rows"]}
        b = [r for r in json.loads(p5.read_text())["rows"] if r["i"] in a]
        # the weld's grasp is taken at the grip (the same either way); what can differ is where
        # the module sits in the hand once carried: its offset from the TCP and its tilt
        dp, t1, t5 = [], [], []
        for r in b:
            o1 = a[r["i"]]["camera"].get("true_offset_mm")
            o5 = r["camera"].get("true_offset_mm")
            if o1 and o5:
                dp.append(float(np.linalg.norm(np.subtract(o1, o5))))
                t1.append(a[r["i"]]["camera"]["tilt_end_deg"])
                t5.append(r["camera"]["tilt_end_deg"])
        print(f"\n- the camera pick, torquescale 1 against 5, {len(dp)} picks: the module's place "
              f"in the hand at the carry posture differs by median/max {np.median(dp):.4f}/"
              f"{max(dp):.4f} mm; its tilt median/max {np.median(t1):.3f}/{max(t1):.3f} -> "
              f"{np.median(t5):.3f}/{max(t5):.3f} deg")
        out["stiffness_pick"] = {"n": len(dp), "doffset_mm": [float(np.median(dp)), max(dp)],
                                 "tilt_ts1": [float(np.median(t1)), max(t1)],
                                 "tilt_ts5": [float(np.median(t5)), max(t5)]}
    for who in ("search", "policy"):
        p1, p5 = base / f"insert_{who}_ts1.json", base / f"insert_{who}.json"
        if p1.exists() and p5.exists():
            a = {r["i"]: r for r in json.loads(p1.read_text())["rows"]}
            b = [r for r in json.loads(p5.read_text())["rows"] if r["i"] in a]
            for which in ("camera", "truth"):
                k1 = sum(a[r["i"]][which]["success"] for r in b)
                k5 = sum(r[which]["success"] for r in b)
                lost = sum(a[r["i"]][which]["success"] and not r[which]["success"] for r in b)
                gain = sum(r[which]["success"] and not a[r["i"]][which]["success"] for r in b)
                print(f"- the insertion ({who}, from the {which} pick's grasp), torquescale 1 "
                      f"against 5: {rate(k1, len(b))} -> {rate(k5, len(b))}; {lost} lost, "
                      f"{gain} gained (McNemar p = {mcnemar(lost, gain):.2g})")
                out.setdefault("stiffness_insertion", {})[f"{who}_{which}"] = {
                    "ts1": ci(k1, len(b)), "ts5": ci(k5, len(b)), "lost": lost,
                    "gained": gain, "p": mcnemar(lost, gain)}


def decomposition(base: Path, rows: list[dict], out: dict) -> None:
    """The yaw-fixed place on the same episodes with the v4.1 weld (torquescale 1) and/or the
    probes' in-hand belief (the camera's error across the pads kept): what moved it from
    v4_2_trays.md's 87 %."""
    runs = {"stiff weld, centred belief (the baseline)": None,
            "v4.1 weld, centred belief": "chain_ts1.json",
            "stiff weld, probes' belief": "chain_probebelief.json",
            "v4.1 weld, probes' belief (as v4_2_trays.md)": "chain_ts1_probebelief.json"}
    ref = {r["i"]: r["place"]["fixed"] for r in rows if "place" in r}
    print("\n## The yaw-fixed place at 1 mm: what moved it from v4_2_trays.md's 87 %")
    print("\n| weld, in-hand belief | seated | jammed | against the baseline (paired) | "
          "by tester A / B / C |")
    print("|---|---|---|---|---|")
    s = {}
    for name, fn in runs.items():
        if fn is None:
            got = {r["i"]: (r["tester"], r["place"]["fixed"]) for r in rows
                   if "place" in r and r["i"] in ref}
        else:
            p = base / fn
            if not p.exists():
                continue
            got = {r["i"]: (r["tester"], r["place"]["fixed"])
                   for r in json.loads(p.read_text())["rows"] if "place" in r}
        common = sorted(set(got) & set(ref))
        n = len(common)
        k = sum(got[i][1]["outcome"] == "seated" for i in common)
        j = sum(got[i][1]["outcome"] == "jammed" for i in common)
        lost = sum(ref[i]["outcome"] == "seated" and got[i][1]["outcome"] != "seated"
                   for i in common)
        gained = sum(ref[i]["outcome"] != "seated" and got[i][1]["outcome"] == "seated"
                     for i in common)
        by = " / ".join(f"{sum(got[i][1]['outcome'] == 'seated' for i in common if got[i][0] == t)}"
                        f"/{sum(got[i][0] == t for i in common)}" for t in TESTERS)
        print(f"| {name} | {rate(k, n)} | {rate(j, n)} | baseline seats {lost} more, "
              f"{gained} fewer (McNemar p = {mcnemar(lost, gained):.2g}) | {by} |")
        s[name] = {"seated": ci(k, n), "jammed": ci(j, n), "baseline_more": lost,
                   "baseline_fewer": gained, "p": mcnemar(lost, gained)}
    out["place_decomposition"] = s


def main() -> None:
    base = Path(sys.argv[1])
    out: dict = {}
    chain = sorted(base.glob("chain_part*.json"))
    rows = load(chain) if chain else []
    if rows:
        unloads(rows, out, "ts5")
        places(rows, out)
        stiffness_check(base, rows, out)
        decomposition(base, rows, out)
    if (base / "picks.json").exists():
        picks(base / "picks.json", out)
    inserts(base, out)
    if (base / "present.json").exists():
        present(base / "present.json", out)
    (base / "summary.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
