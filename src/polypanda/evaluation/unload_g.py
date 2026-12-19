"""v4.4 unload v2 tooling (docs/v4_4_preregistration.md section 4 item 1, sections 13 and 14,
revisions 2 and 3, the CANDIDATE on v44-candidates; not yet approved): G, the grip window's new
upper edge along the fingers (`action.grip_high`), measured before any binding run.

The rule, as written: the speed-matched scripted unload (`ScriptedUnloadPolicy`, `fast_scripts`,
the env for evaluation) with its grip placed at a candidate g over the believed module centre, on
100 training-stream episodes (reset seeds 780500-780599, v44_seeds.G_SWEEP, the env's own tester
draw), the realized z (section 2: the module's true centre in the TCP frame, along the fingers,
at the unload's end) read on each; candidates on a 1 mm grid from +20 mm down to the first that
qualifies, then the half-millimetre above it; **g* is the highest candidate at which at least
99 of 100 leave a realized z of 0 mm or below** (a failed scripted unload counts against it), and
**G = min(g*, the median of the TCP's real height at the close over g*'s 100 episodes, rounded
down to the 0.5 mm grid)** (the change of 2026-12-18 after revision 3, section 15: G is where the
script actually closed, not where it was told to). The sweep is reported whole. If no candidate
at or above the window's lower edge (-5 mm) qualifies, or G so defined is below it, nothing
trains and the user decides.

This module holds the rule with no simulation (`next_candidate`, `select_g`: tests/test_unload_g.py
on synthetic numbers) and the physics (`GripAt`, `run_candidate`); scripts/measure_unload_g.py
runs it.

**The grip at g** (`GripAt`): the scripted unload is told the TCP, its target and its rest target
g lower along z than they are (the observation's tcp, target and rest, the grasp frame whose
origin is the believed module centre). Its actions are steps from its target, so they do not
change with the shift; it descends to its believed centre, which is g over the real one, settles
there, grips, pulls and rises to the carry height as it always does (every height it uses is
shifted alike, so the speed profiles' heights cancel). g = 0 is the script itself.

**In the text since revision 3 (section 4 item 1; was a reading):** the sweep's env is B2's for
evaluation (configs/cell_unload_r3b2.yaml: round 1's env as evaluated, whose only other change, the
training-only twist cost, `for_evaluation` clears) with B2's window, grip_high +20 mm, so that the
action layer allows every candidate; the half-millimetre above is not run when +20 mm itself
qualifies (G lowers the edge and cannot raise it past B2's).

**The real height at the close (revision 3, option (i); read by the rule since the change of
2026-12-18, section 15):** the script settles toward g within its own settle tolerance (|z error|
< 2 mm and still), so the TCP's real height over the believed centre when the grip closes is
about g +- 2 mm (a 2-episode smoke on throwaway seeds: about 1.6 mm below g). `CloseHeight`
records it on each episode (along world z, the quantity the grip window bounds:
CellUnloadEnv.command's dz, the TCP over `env.origin`, the camera's estimate of the module
centre), `select_g(..., close=...)` reports it per candidate (`close_stats`: n, median, p10, p90,
min, max, the median less g) beside the commanded g, and bounds G by its median at g* (the close
whose grip held; an episode with none has no height and is left out): a script that closes low
lowers G by about its offset, one that closes at or above g leaves G = g*. Without the close
heights at g* there is no G.
"""

from __future__ import annotations

import math

import numpy as np

GRID_TOP_MM = 20.0                     # B2's window's upper edge (action.grip_high 0.02 m)
WINDOW_LOW_MM = -5.0                   # the window's lower edge (action.grip_low -0.005 m)
STEP_MM = 1.0
HALF_MM = 0.5
N = 100
MIN_OK = 99
Z_MAX_MM = 0.0                         # the realized z at or below this


def grid() -> list[float]:
    """The 1 mm grid from +20 mm down to the window's lower edge, -5 mm (26 candidates)."""
    k = int(round((GRID_TOP_MM - WINDOW_LOW_MM) / STEP_MM))
    return [round(GRID_TOP_MM - i * STEP_MM, 3) for i in range(k + 1)]


def count_ok(zs: list[float | None]) -> int:
    """Episodes whose realized z is at or below 0 mm; a failed unload (None) counts against."""
    return sum(z is not None and float(z) <= Z_MAX_MM for z in zs)


def qualifies(zs: list[float | None], n: int = N, min_ok: int = MIN_OK) -> bool:
    if len(zs) != n:
        raise ValueError(f"{len(zs)} episodes at a candidate, not {n}")
    return count_ok(zs) >= min_ok


def _key(g: float) -> float:
    return round(float(g), 3)


def next_candidate(results: dict, n: int = N, min_ok: int = MIN_OK) -> float | None:
    """The next candidate g (mm) the sweep runs, or None when it is done: the grid from +20 mm
    down to the first that qualifies, then the half-millimetre above it (not above +20 mm)."""
    res = {_key(g): v for g, v in results.items()}
    for g in grid():
        if g not in res:
            return g
        if qualifies(res[g], n, min_ok):
            half = _key(g + HALF_MM)
            if g < GRID_TOP_MM and half not in res:
                return half
            return None
    return None


def close_stats(g_mm: float, heights: list[float | None]) -> dict:
    """The TCP's real height over the believed centre at the close of the grip that held (mm),
    over a candidate's episodes that have one (None: no grip held): n, median, p10, p90, min, max,
    and the median less the commanded g. The rule reads the median at g* (`select_g`)."""
    xs = np.asarray([h for h in heights if h is not None], float)
    out: dict = {"n": int(len(xs)), "of": len(heights)}
    if not len(xs):
        return out

    def q(p: float) -> float:
        return round(float(np.percentile(xs, p)), 3)

    return {**out, "median_mm": q(50), "p10_mm": q(10), "p90_mm": q(90),
            "min_mm": round(float(xs.min()), 3), "max_mm": round(float(xs.max()), 3),
            "median_minus_g_mm": round(q(50) - float(g_mm), 3)}


def close_median(heights: list[float | None]) -> float | None:
    """The median of the real heights at the close (mm) of the episodes that have one, unrounded
    (None if none has)."""
    xs = [float(h) for h in heights if h is not None]
    return float(np.median(xs)) if xs else None


def floor_half(x_mm: float) -> float:
    """`x_mm` rounded down to the 0.5 mm grid (heights are recorded to 1 um; the tolerance only
    keeps a value on the grid there)."""
    return _key(math.floor(float(x_mm) / HALF_MM + 1e-6) * HALF_MM)


def select_g(results: dict, n: int = N, min_ok: int = MIN_OK, close: dict | None = None
             ) -> dict:
    """The reading of a sweep: `results` {g mm: [realized z mm, or None for a failed unload, one
    per episode in seed order]}; `close` {g mm: [the TCP's real height over the believed centre
    at the close of the grip that held, mm, or None when no grip held], one per episode in the
    same order}. The rule (section 4 item 1, as changed on 2026-12-18, section 15):
    1. g* is the highest qualifying candidate (the grid down to the first that qualifies, then
       the half-millimetre above it);
    2. G = min(g*, the median close height over g*'s episodes rounded down to the 0.5 mm grid);
    3. G below the window's lower edge (-5 mm): nothing trains, the user decides.
    The close heights are reported per candidate (`tcp_at_close`, close_stats). Verdicts:
    - "G": the sweep is whole and G is as above (`G_mm`, with `g_star_mm`,
      `close_median_at_g_star_mm` and `close_median_floor_mm`, and `G_bound_by`);
    - "NONE_QUALIFIES": every grid candidate from +20 to -5 mm run, none qualifies (nothing
      trains; the user decides);
    - "BELOW_WINDOW": g* exists but G so defined is below -5 mm (nothing trains; the user
      decides; `G_would_be_mm`);
    - "INCOMPLETE": a candidate the rule still needs is missing, or the close heights at g*
      (never a G);
    - "REFUSED": candidates the rule would not run (off the grid, below the first qualifying, a
      half-millimetre not the one above it), a candidate with other than n episodes or close
      heights, or no held grip's close at g*."""
    res = {_key(g): list(v) for g, v in results.items()}
    cl = {_key(g): list(v) for g, v in (close or {}).items()}
    problems = [f"{g} mm: {len(v)} episodes, not {n}" for g, v in sorted(res.items())
                if len(v) != n]
    problems += [f"{g} mm: {len(v)} close heights, not {n}" for g, v in sorted(cl.items())
                 if len(v) != n]
    sweep = [{"g_mm": g, "ok": count_ok(v), "n": len(v),
              "failed_unloads": sum(z is None for z in v),
              "over_0mm": sum(z is not None and float(z) > Z_MAX_MM for z in v),
              "qualifies": len(v) == n and count_ok(v) >= min_ok,
              **({"tcp_at_close": close_stats(g, cl[g]) if g in cl else None}
                 if close is not None else {})}
             for g, v in sorted(res.items(), reverse=True)]
    out = {"rule": "docs/v4_4_preregistration.md section 4 item 1 (G's sweep)",
           "n": n, "min_ok": min_ok, "z_max_mm": Z_MAX_MM, "sweep": sweep,
           **({"tcp_at_close_what": "the TCP's real height over the believed centre (world z "
                                    "less env.origin's) at the close of the grip that held, "
                                    "mm, per candidate, beside the commanded g; its median at "
                                    "g*, rounded down to 0.5 mm, bounds G (section 15)"}
              if close is not None else {})}
    if problems:
        return {**out, "verdict": "REFUSED", "G_mm": None, "problems": problems}
    first = None
    for g in grid():
        if g not in res:
            break
        if qualifies(res[g], n, min_ok):
            first = g
            break
    needed = next_candidate(res, n, min_ok)
    want = set()
    for g in grid():
        want.add(g)
        if g == first:
            break
    if first is not None and first < GRID_TOP_MM:
        want.add(_key(first + HALF_MM))
    extra = sorted(set(res) - want, reverse=True)
    if extra:
        return {**out, "verdict": "REFUSED", "G_mm": None,
                "problems": [f"candidates the rule does not run: {extra}"]}
    if needed is not None:
        return {**out, "verdict": "INCOMPLETE", "G_mm": None, "next_candidate_mm": needed,
                "problems": []}
    if first is None:
        return {**out, "verdict": "NONE_QUALIFIES", "G_mm": None, "problems": [],
                "on_none": "section 4: no candidate at or above the window's lower edge "
                           "(-5 mm) qualifies: nothing trains and the user decides"}
    half = _key(first + HALF_MM)
    g_star = half if half in res and qualifies(res[half], n, min_ok) else first
    base = {**out, "g_star_mm": g_star, "first_qualifying_mm": first,
            "half_above_mm": half if half in res else None}
    if g_star not in cl:
        return {**base, "verdict": "INCOMPLETE", "G_mm": None,
                "problems": [f"no close heights at g* ({g_star} mm): G is bounded by their "
                             "median (section 15)"]}
    med = close_median(cl[g_star])
    if med is None:
        return {**base, "verdict": "REFUSED", "G_mm": None,
                "problems": [f"no held grip's close at g* ({g_star} mm)"]}
    floor = floor_half(med)
    g = _key(min(g_star, floor))
    base = {**base, "close_median_at_g_star_mm": round(med, 4), "close_median_floor_mm": floor,
            "G_bound_by": "g*" if g_star <= floor else "the close median at g*"}
    if g < WINDOW_LOW_MM:
        return {**base, "verdict": "BELOW_WINDOW", "G_mm": None, "G_would_be_mm": g,
                "problems": [],
                "on_below": "section 4: G (the close median at g*, rounded down) is below the "
                            "window's lower edge (-5 mm): nothing trains and the user decides"}
    return {**base, "verdict": "G", "G_mm": g, "G_m": round(g / 1000.0, 6), "problems": []}


# --- the physics -----------------------------------------------------------------------------
class GripAt:
    """The scripted unload `policy` (ScriptedUnloadPolicy) gripping `g_mm` over the believed
    module centre: it is told the TCP, its target and its rest target g lower along z (module
    docstring). g = 0 hands it the observation unchanged (a copy)."""

    def __init__(self, policy, g_mm: float) -> None:
        from polypanda.environments.cell_unload import OBS_SLICES
        self.policy = policy
        self.g = float(g_mm) / 1000.0
        self.z_index = [OBS_SLICES[k].start + 2 for k in ("tcp", "target", "rest")]

    def reset(self) -> None:
        self.policy.reset()

    def shifted(self, obs) -> np.ndarray:
        o = np.array(obs, dtype=np.float64)
        if self.g:
            o[self.z_index] -= self.g
        return o

    def __call__(self, obs) -> np.ndarray:
        return self.policy(self.shifted(obs))


def sweep_config(root):
    """B2's env for evaluation (configs/cell_unload_r3b2.yaml), with its fast scripts and its
    window (module docstring), and the file's sha256 (16 hex)."""
    import hashlib
    from pathlib import Path

    from polypanda.environments.cell_unload import CellUnloadConfig
    p = Path(root) / "configs" / "cell_unload_r3b2.yaml"
    cfg = CellUnloadConfig.from_yaml(p).for_evaluation()
    if not cfg.fast_scripts or cfg.speed_limit is None:
        raise ValueError(f"{p}: not the speed-matched scripts' env")
    if abs(cfg.action.grip_high * 1000.0 - GRID_TOP_MM) > 1e-9:
        raise ValueError(f"{p}: grip_high {cfg.action.grip_high}, not B2's +20 mm")
    return cfg, hashlib.sha256(p.read_bytes()).hexdigest()[:16]


class CloseHeight:
    """Records, changing nothing, the TCP's real height over the believed module centre at each
    grip close (mm): CellUnloadEnv.command's own dz (the TCP's world z less `env.origin`'s, the
    quantity the grip window bounds), read just before the command that closes the fingers
    (`closes`, in order), and `held_mm`, that of the close whose grip held (the first hold; None
    if none held). `on(env)` installs it once per env; `clear()` before each episode."""

    def __init__(self, env) -> None:
        self.closes: list[float] = []
        self.held_mm: float | None = None
        command, note = env.command, env._note_grip

        def watched_command(action) -> None:
            n0 = env.stats["grip_closes"]
            dz = float(env.data.site_xpos[env.arm.tcp_site][2] - env.origin[2])
            command(action)
            if env.stats["grip_closes"] > n0:
                self.closes.append(round(1000.0 * dz, 3))

        def watched_note() -> None:
            note()
            if self.held_mm is None and self.closes:
                self.held_mm = self.closes[-1]

        env.command = watched_command
        env._note_grip = watched_note

    @classmethod
    def on(cls, env) -> CloseHeight:
        rec = getattr(env, "_close_height", None)
        if rec is None:
            rec = cls(env)
            env._close_height = rec
        return rec

    def clear(self) -> None:
        self.closes = []
        self.held_mm = None


def run_candidate(env, policy, g_mm: float, seeds) -> list[dict]:
    """One candidate: the scripted unload gripping at g on each reset seed (the env's own tester
    draw), its outcome, the realized place at the unload's end (mm, the TCP frame; None when the
    unload failed) and the TCP's real height over the believed centre at the grip's close
    (`grip_close_mm`, the grip that held; `closes_mm`, every close: CloseHeight)."""
    from polypanda.control.sensing import in_hand_truth
    from polypanda.evaluation.cell_unload import run_actor
    act = GripAt(policy, g_mm)
    rec = CloseHeight.on(env)
    rows = []
    for s in seeds:
        env.reset(seed=int(s))
        act.reset()
        rec.clear()
        out = run_actor(env, act)
        ok = bool(out.get("success"))
        real = ([round(1000.0 * float(x), 3) for x in in_hand_truth(env.ctl, env.part).offset]
                if ok else None)
        rows.append({"seed": int(s), "tester": env.tester, "success": ok,
                     "failure": out.get("failure"), "time_s": out.get("time_s"),
                     "realized_mm": real, "z_mm": None if real is None else real[2],
                     "g_mm": float(g_mm), "grip_close_mm": rec.held_mm,
                     "closes_mm": list(rec.closes),
                     "grip_blocked": int(env.stats.get("grip_blocked", 0)),
                     "grip_closes": int(env.stats.get("grip_closes", 0))})
    return rows
