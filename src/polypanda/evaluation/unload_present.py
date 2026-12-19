"""v4.4 unload v2 tooling (docs/v4_4_preregistration.md section 4, revision 2, the CANDIDATE at
v44-candidates 229fd43: option (a), the presentable hand-off, decided by the user 2026-12-18; the
text is not yet approved): a policy's unload hand-offs scored through the chain's scripted
presentation.

Each episode is the chain evaluator's first two stages (polypanda.evaluation.v44_chain
.ChainRunner, reused as it is, not copied): the unload (ChainRunner's unload env and actor,
deterministic), then, from every successful hand-off, ChainRunner.present (the cell's own
scripted presentation, evaluation/cell_present.CellScript with fast_scripts, judged by the
capture rule; "render" the evaluation's rendered rule, "proxy" a smoke without a renderer),
stitched by the same state transfer. No place is run. Measured at the hand-off (the unload's
end): the module's true place in the TCP frame (`true_mm`, x along the pads, z along the
fingers), the cell's grip belief (`belief_mm`) and the **twist**, the true rib in the hand minus
the belief's (deg, wrapped to +-180; the sign as the revision-2 diagnosis's: pilot 2 at TB turned
-1 to -4 deg).

Episodes come from
- a training stream (`stream`): the unload env's own draw, env.reset(seed=s, options={"tester"}),
  the evaluated carry start (the run's env for evaluation), as probes/ur2_pilot_reading.py; each
  hand-off presented with its own presentation noise seed; or
- a chain set (`chain_set`, a rehearsal only): its unload episodes and present seeds.

The pilot's item 5 (section 4): on round 3's probes A (100, all testers) and B (30 at the drawer
TB), drawn as round 3 drew them but on fresh v4.4 reset seeds (A 780600-780699, B 780700-780729,
v44_seeds.PROBE_A / PROBE_B), the final checkpoint, presentation noise seeds 780300-780429 (A's
100, then B's 30; v44_seeds.PILOT_PRESENT): at most 1 failed presentation among A's successful
hand-offs, none among B's; every failure kind counts, `off_front` included; a failed unload is not
presented (it counts in items 1-4 only). `PILOT_PROBES` names those streams; `summarize` reports
the count; the gate itself is v44_gates.read_unload_pilot's.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from polypanda.evaluation import v44_chain as vc

# Section 4's pilot probes (revision 2): fresh v4.4 reset seeds (v44_seeds.PROBE_A, PROBE_B) and
# the presentation noise seeds (v44_seeds.PILOT_PRESENT: A's 100, then B's 30).
PILOT_PROBES = {
    "A": {"n": 100, "tester": None, "seed0": 780600, "present0": 780300, "max_failed": 1},
    "B": {"n": 30, "tester": "TB", "seed0": 780700, "present0": 780400, "max_failed": 0},
}
Z_BANDS = ((-np.inf, -1.0, "<-1"), (-1.0, 0.0, "-1..0"), (0.0, 1.0, "0..1"), (1.0, 2.0, "1..2"),
           (2.0, 3.0, "2..3"), (3.0, np.inf, ">=3"))
TWIST_BANDS = ((0.0, 1.0, "<1"), (1.0, 2.0, "1-2"), (2.0, 3.0, "2-3"), (3.0, np.inf, ">=3"))


def wrap_deg(a: float) -> float:
    return float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))


def band(v: float, bands) -> str:
    for lo, hi, name in bands:
        if lo <= v < hi:
            return name
    raise ValueError(v)


class UnloadPresentProbe:
    """ChainRunner's unload and presentation stages for one unload actor ("script" or
    "run:<path>[@final]"). The runner is the chain evaluator's own (its place, the fair script,
    is built and never run)."""

    def __init__(self, unload: str, present_judge: str = "render") -> None:
        self.runner = vc.ChainRunner(vc.ChainActors(unload, vc.SCRIPT), present_judge=present_judge)
        self.unload_spec = unload
        self.record = {k: v for k, v in self.runner.record.items() if k != "place"}

    def close(self) -> None:
        self.runner.close()

    def _unload_stream(self, seed: int, tester: str | None) -> dict:
        """ChainRunner.unload on a training-stream draw (env.reset(seed, tester)) instead of a
        set's episode."""
        from polypanda.evaluation.cell_unload import run_actor
        r = self.runner
        env = r.uenv
        env.grip_rib = None
        env.reset(seed=int(seed), options={"tester": tester} if tester else None)
        if hasattr(r.uact, "reset"):
            r.uact.reset()
        out = run_actor(env, r.uact)
        return {k: out.get(k) for k in vc.UNLOAD_KEYS}

    def _handoff(self) -> dict:
        """The hand-off's measures, read from the unload env at its end (a read only)."""
        from polypanda.control.sensing import in_hand_truth
        env = self.runner.uenv
        t = in_hand_truth(env.ctl, env.part)
        gb, rib = env.grip_belief, env.grip_rib
        if gb is None or rib is None:
            raise RuntimeError("a held unload left no grip belief")
        return {"true_mm": [round(1000 * float(x), 3) for x in t.offset],
                "belief_mm": [round(1000 * float(x), 3) for x in gb],
                "twist_deg": round(wrap_deg(t.rib - rib), 3)}

    def episode(self, i: int, tester: str | None, present_seed: int, *, seed: int | None = None,
                ep: dict | None = None) -> dict:
        """One episode: the unload (a stream draw `seed`, optionally of one `tester`, or a chain
        set's unload episode `ep`, its ep["unload"]), then the presentation of a successful
        hand-off with `present_seed`."""
        r = self.runner
        u = self._unload_stream(seed, tester) if ep is None else r.unload(ep)
        row = {"i": int(i), "reset_seed": seed, "present_seed": int(present_seed),
               "tester": r.uenv.tester, "unload": u}       # (the drawn tester)
        if u["success"]:
            row.update(self._handoff())
            gb, rib = r.uenv.grip_belief, r.uenv.grip_rib
            row["present"], _ = r.present(row["tester"], gb, rib, int(present_seed))
        return row


# --- section 8: the presentation-tolerance reading (a diagnostic, never gating) ----------------
# "the scripted unload, then the script's presentation shifted along z by -4, -2, +1, +2, +3, +4
# and +6 mm, along x by +-2 and +-4 mm, and with the belief turned by +-2 and +-4 deg, twist
# signed as section 4; 60 training-stream episodes, 20 per tester" (reset seeds 780200-780259,
# presentation noise seeds 780430-780489, one an episode, the same across its shifts; section 6).
TOLERANCE_N = 60
TOLERANCE_Z_MM = (-4.0, -2.0, 1.0, 2.0, 3.0, 4.0, 6.0)
TOLERANCE_X_MM = (-4.0, -2.0, 2.0, 4.0)
TOLERANCE_TWIST_DEG = (-4.0, -2.0, 2.0, 4.0)


def tolerance_shifts() -> list[dict]:
    """The reading's presentations of each hand-off, in order: the unshifted one (the
    reference, reported beside), then z, x and twist. A twist of t deg is section 4's sign, the
    module's true rib minus the belief's: the belief is turned by -t."""
    out = [{"name": "none", "x_mm": 0.0, "z_mm": 0.0, "twist_deg": 0.0}]
    out += [{"name": f"z{z:+g}", "x_mm": 0.0, "z_mm": z, "twist_deg": 0.0}
            for z in TOLERANCE_Z_MM]
    out += [{"name": f"x{x:+g}", "x_mm": x, "z_mm": 0.0, "twist_deg": 0.0}
            for x in TOLERANCE_X_MM]
    out += [{"name": f"twist{t:+g}", "x_mm": 0.0, "z_mm": 0.0, "twist_deg": t}
            for t in TOLERANCE_TWIST_DEG]
    return out


def tolerance_episodes(seed0: int, present0: int, n: int) -> list[dict]:
    """Episode i: reset seed seed0 + i, the testers in turn (TA, TB, TC: 20 each of 60), its
    presentation seed present0 + i (the same for every shift)."""
    from polypanda.evaluation.v44_sets import TESTERS
    return [{"i": i, "reset_seed": seed0 + i, "tester": TESTERS[i % len(TESTERS)],
             "present_seed": present0 + i} for i in range(n)]


class ToleranceReading:
    """The scripted unload (ChainRunner's script arm: the speed-matched compliant pull in the
    cell's env), then section 5's scripted presentation (v44_chain.ChainPresenter) of its
    hand-off under each shift of `tolerance_shifts`."""

    def __init__(self, judge: str = "render") -> None:
        self.probe = UnloadPresentProbe(vc.SCRIPT, present_judge=judge)
        self.record = self.probe.record

    def close(self) -> None:
        self.probe.close()

    def episode(self, e: dict, shifts: list[dict] | None = None) -> dict:
        from polypanda.control.sensing import in_hand_truth
        r = self.probe.runner
        u = self.probe._unload_stream(e["reset_seed"], e["tester"])
        row = {**e, "unload": u}
        if not u["success"]:
            return row
        row.update(self.probe._handoff())
        env = r.uenv
        gb, rib = env.grip_belief, env.grip_rib
        true_rib = in_hand_truth(env.ctl, env.part).rib
        row["shifts"] = {}
        for s in shifts or tolerance_shifts():
            b_rib = float(rib) - float(np.radians(s["twist_deg"]))
            out, _ = r.chain_presenter.run(env, e["tester"], gb, b_rib, e["present_seed"],
                                           shift_m=(s["x_mm"] / 1000.0, s["z_mm"] / 1000.0))
            row["shifts"][s["name"]] = {"success": bool(out["success"]),
                                        "failure": out.get("failure"),
                                        "realized_mm": out.get("realized_mm"),
                                        "twist_deg": round(wrap_deg(true_rib - b_rib), 3)}
        return row


def summarize_tolerance(rows: list[dict]) -> dict:
    """Per shift: presented ok / n, by tester, the failures by kind (the unloads that failed
    are not presented, counted apart)."""
    names = [s["name"] for s in tolerance_shifts()]
    shown = [r for r in rows if "shifts" in r]
    out = {"n": len(rows), "unload_success": len(shown),
           "unload_failures": dict(Counter(r["unload"]["failure"] for r in rows
                                           if not r["unload"]["success"])), "shifts": {}}
    for k in names:
        rs = [r for r in shown if k in r["shifts"]]

        def ok_n(sub: list[dict], k: str = k) -> str:
            return f"{sum(r['shifts'][k]['success'] for r in sub)}/{len(sub)}"

        out["shifts"][k] = {
            "ok_n": ok_n(rs),
            "by_tester_ok_n": {t: ok_n([r for r in rs if r["tester"] == t])
                               for t in sorted({r["tester"] for r in rs})},
            "failures": dict(Counter(r["shifts"][k]["failure"] for r in rs
                                     if not r["shifts"][k]["success"]))}
    return out


def _q(xs) -> list[float]:
    xs = np.asarray([x for x in xs if x is not None], float)
    return [round(float(np.percentile(xs, p)), 3) for p in (10, 50, 90)] if len(xs) else []


def summarize(rows: list[dict], max_failed: int | None = None) -> dict:
    """The unload's and the presentation's counts, the presentation's failures by kind, by
    tester, by z band and by |twist| band (ok / n), the hand-offs' z, x and twist (p10/50/90);
    with `max_failed`, section 4's pilot item 5 on these rows (a summary; the gate is
    v44_gates.read_unload_pilot's, which also checks the seeds and the pairing)."""
    pres = [r for r in rows if "present" in r]
    ok = [r for r in pres if r["present"]["success"]]
    failed = len(pres) - len(ok)

    def counts(key, bands=None):
        c: dict = {}
        for r in pres:
            k = r[key] if bands is None else band(abs(r["twist_deg"]) if key == "twist_deg"
                                                  else r["true_mm"][2], bands)
            c.setdefault(k, [0, 0])
            c[k][0] += bool(r["present"]["success"])
            c[k][1] += 1
        return dict(sorted(c.items()))

    s = {"n": len(rows), "unload_success": sum(bool(r["unload"]["success"]) for r in rows),
         "unload_failures": dict(Counter(r["unload"]["failure"] for r in rows
                                         if not r["unload"]["success"])),
         "presented": len(pres), "present_success": len(ok), "present_failed": failed,
         "present_failures": dict(Counter(r["present"]["failure"] for r in pres
                                          if not r["present"]["success"])),
         "by_tester_ok_n": counts("tester"),
         "by_z_band_ok_n": counts("true_mm", Z_BANDS),
         "by_abs_twist_band_ok_n": counts("twist_deg", TWIST_BANDS),
         "z_mm_p10_50_90": _q(r["true_mm"][2] for r in pres),
         "x_mm_p10_50_90": _q(r["true_mm"][0] for r in pres),
         "twist_deg_p10_50_90": _q(r["twist_deg"] for r in pres),
         "z_over_0mm": sum(r["true_mm"][2] > 0.0 for r in pres)}
    if max_failed is not None:
        s["item_5"] = {
            "what": "section 4's pilot item 5 (revision 2): at most "
                    f"{max_failed} failed presentation(s), of any kind, among the successful "
                    "hand-offs (a summary; v44_gates.read_unload_pilot is the gate)",
            "failed": failed, "max_failed": max_failed, "would_pass": failed <= max_failed}
    return s
