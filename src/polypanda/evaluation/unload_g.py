"""v4.4 unload v2 tooling (docs/v4_4_preregistration.md section 4 item 1 and section 13, revision
2, the CANDIDATE at v44-candidates 229fd43; not yet approved): G, the grip window's new upper edge
along the fingers (`action.grip_high`), measured before any binding run.

The rule, as written: the speed-matched scripted unload (`ScriptedUnloadPolicy`, `fast_scripts`,
the env for evaluation) with its grip placed at a candidate g over the believed module centre, on
100 training-stream episodes (reset seeds 780500-780599, v44_seeds.G_SWEEP, the env's own tester
draw), the realized z (section 2: the module's true centre in the TCP frame, along the fingers,
at the unload's end) read on each; candidates on a 1 mm grid from +20 mm down to the first that
qualifies, then the half-millimetre above it; **G is the highest candidate at which at least 99
of 100 leave a realized z of 0 mm or below** (a failed scripted unload counts against it). The
sweep is reported whole. If no candidate at or above the window's lower edge (-5 mm) qualifies,
nothing trains and the user decides.

This module holds the rule with no simulation (`next_candidate`, `select_g`: tests/test_unload_g.py
on synthetic numbers) and the physics (`GripAt`, `run_candidate`); scripts/measure_unload_g.py
runs it.

**The grip at g** (`GripAt`): the scripted unload is told the TCP, its target and its rest target
g lower along z than they are (the observation's tcp, target and rest, the grasp frame whose
origin is the believed module centre). Its actions are steps from its target, so they do not
change with the shift; it descends to its believed centre, which is g over the real one, settles
there, grips, pulls and rises to the carry height as it always does (every height it uses is
shifted alike, so the speed profiles' heights cancel). g = 0 is the script itself.

**Read in applying it (not in the text):** the sweep's env is B2's for evaluation
(configs/cell_unload_r3b2.yaml: round 1's env as evaluated, whose only other change, the
training-only twist cost, `for_evaluation` clears) with B2's window, grip_high +20 mm, so that the
action layer allows every candidate; the half-millimetre above is not run when +20 mm itself
qualifies (G lowers the edge and cannot raise it past B2's).
"""

from __future__ import annotations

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


def select_g(results: dict, n: int = N, min_ok: int = MIN_OK) -> dict:
    """The reading of a sweep: `results` {g mm: [realized z mm, or None for a failed unload, one
    per episode in seed order]}. Verdicts:
    - "G": the sweep is whole and G is the highest qualifying candidate;
    - "NONE_QUALIFIES": every grid candidate from +20 to -5 mm run, none qualifies (nothing
      trains; the user decides);
    - "INCOMPLETE": a candidate the rule still needs is missing (never a G);
    - "REFUSED": candidates the rule would not run (off the grid, below the first qualifying, a
      half-millimetre not the one above it) or a candidate with other than n episodes."""
    res = {_key(g): list(v) for g, v in results.items()}
    problems = [f"{g} mm: {len(v)} episodes, not {n}" for g, v in sorted(res.items())
                if len(v) != n]
    sweep = [{"g_mm": g, "ok": count_ok(v), "n": len(v),
              "failed_unloads": sum(z is None for z in v),
              "over_0mm": sum(z is not None and float(z) > Z_MAX_MM for z in v),
              "qualifies": len(v) == n and count_ok(v) >= min_ok}
             for g, v in sorted(res.items(), reverse=True)]
    out = {"rule": "docs/v4_4_preregistration.md section 4 item 1 (G's sweep)",
           "n": n, "min_ok": min_ok, "z_max_mm": Z_MAX_MM, "sweep": sweep}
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
    g = half if half in res and qualifies(res[half], n, min_ok) else first
    return {**out, "verdict": "G", "G_mm": g, "G_m": round(g / 1000.0, 6),
            "first_qualifying_mm": first, "half_above_mm": half if half in res else None,
            "problems": []}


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


def run_candidate(env, policy, g_mm: float, seeds) -> list[dict]:
    """One candidate: the scripted unload gripping at g on each reset seed (the env's own tester
    draw), its outcome and the realized place at the unload's end (mm, the TCP frame; None when
    the unload failed)."""
    from polypanda.control.sensing import in_hand_truth
    from polypanda.evaluation.cell_unload import run_actor
    act = GripAt(policy, g_mm)
    rows = []
    for s in seeds:
        env.reset(seed=int(s))
        act.reset()
        out = run_actor(env, act)
        ok = bool(out.get("success"))
        real = ([round(1000.0 * float(x), 3) for x in in_hand_truth(env.ctl, env.part).offset]
                if ok else None)
        rows.append({"seed": int(s), "tester": env.tester, "success": ok,
                     "failure": out.get("failure"), "time_s": out.get("time_s"),
                     "realized_mm": real, "z_mm": None if real is None else real[2],
                     "grip_blocked": int(env.stats.get("grip_blocked", 0)),
                     "grip_closes": int(env.stats.get("grip_closes", 0))})
    return rows
