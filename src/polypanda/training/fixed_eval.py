"""Validation on a fixed list of episodes (v4.0 door, from dev round 2; v4.1 insertion).

SB3's EvalCallback validates on whatever episodes the eval env draws next, so every
validation meets different machines and checkpoints are not compared on the same cases (the
door's PPO reference swung 52 % -> 33 %, partly that). Here the eval env replays the same
episodes, drawn once with the env's own draw_episode from the validation seed (a stream apart from
the evaluation sets'), each with its own sensor-noise seed, and every validation is also written
per cell to eval/cells.jsonl.

What a row holds and what the cells are is the task's (`CELLS`, chosen by the env's class):
- **door** (DoorEnv, DoorV2Env): cells command x slide x spring, as v4.0 logged them (unchanged,
  line for line, for v4.0's lid-only tasks); with tester kinds drawn (v4.1: episodes with "kind")
  the rows also carry the kind, and the summary adds the targets' kind x command cells (D1).
- **insertion** (InsertionEnv): cells per tester (A lid, B drawer, C pneumatic), the episodes
  over the 50 N damage limit, and success by clearance and by camera error (as
  evaluation/insertion.summarize bins them).
- **place** (CellPlaceEnv, v4.2): cells per target (PASS tray, REWORK tray, FAIL bin), each
  failure kind, how far the policy gets (touched, seated, released, hovering), and the time and
  tray force of the successes.
- **presentation** (CellPresentEnv, v4.2): cells per tester (where the hand-off came from), each
  failure kind, the images taken and the premise held, the time and capture speed of the
  successes.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import EvalCallback


# --- the door -------------------------------------------------------------------------------------
def door_row(ep: dict, info: dict) -> tuple[dict, dict]:
    st = info.get("stats", {})
    row = {"command": ep["command"], "slide": ep["slide"], "spring": ep["spring"] > 0}
    out = {"success": bool(info.get("is_success", False)), "failure": info.get("failure"),
           "peak_force": float(st.get("peak_force", 0.0)), "slams": int(st.get("slams", 0))}
    if "kind" in ep:                  # (v4.1: lids and drawers; v4.0's rows stay as they were)
        row["kind"] = ep["kind"]
    return row, out


def _rate_cells(rows: list[dict], key: Callable[[dict], str]) -> dict:
    cells = defaultdict(lambda: [0, 0])
    for r in rows:
        k = key(r)
        cells[k][0] += r["success"]
        cells[k][1] += 1
    return cells


def summarize_cells(rows: list[dict]) -> dict:
    """The door's validation summary (v4.0's, unchanged for lid-only rows)."""
    cells = _rate_cells(rows, lambda r: f"{r['command']}/{r['slide']}/"
                                        f"{'spring' if r['spring'] else 'plain'}")
    ok = [r["steps"] for r in rows if r["success"]]
    out = {
        "n": len(rows), "success": sum(r["success"] for r in rows),
        "cells": {c: f"{v[0]}/{v[1]}" for c, v in sorted(cells.items())},
        "worst_cell_rate": min((v[0] / v[1] for v in cells.values()), default=0.0),
        "steps_to_success_median": float(np.median(ok)) if ok else None,
        "peak_force_median": float(np.median([r["peak_force"] for r in rows])) if rows else None,
        "slam_episodes": sum(r["slams"] > 0 for r in rows),
    }
    if any("kind" in r for r in rows):
        # v4.1 (docs/v4_1_targets.md, D1): kind x command, the targets' cells
        kc = _rate_cells(rows, lambda r: f"{r.get('kind', 'lid')}/{r['command']}")
        out["kind_command"] = {c: f"{v[0]}/{v[1]}" for c, v in sorted(kc.items())}
        out["worst_kind_command_rate"] = min(v[0] / v[1] for v in kc.values())
    return out


# --- the insertion --------------------------------------------------------------------------------
CLEARANCE_BINS_MM = (0.25, 0.3125, 0.375, 0.4375, 0.5001)
CAMERA_BINS_MM = (0.0, 0.5, 1.0, 1.5, 2.0, 3.01)


def _bin(x: float, edges: tuple[float, ...]) -> str:
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}"
    return f">={edges[-1]:g}"


def insertion_row(ep: dict, info: dict) -> tuple[dict, dict]:
    st = info.get("stats", {})
    out = info.get("outcome") or {}
    row = {"tester": ep["tester"], "kind": ep["kind"],
           "clearance_mm": round(ep["clearance"] * 1000, 4),
           "camera_error_mm": round(float(np.hypot(*ep["camera_xy"])) * 1000, 4)}
    res = {"success": bool(info.get("is_success", False)), "failure": info.get("failure"),
           "time_s": out.get("time_s"), "peak_force": float(st.get("peak_force", 0.0)),
           "seated": bool(out.get("seated", False))}
    return row, res


def summarize_insertion(rows: list[dict], damage_limit: float = 50.0) -> dict:
    cells = _rate_cells(rows, lambda r: f"{r['tester']} ({r['kind']})")
    ok = [r["steps"] for r in rows if r["success"]]
    failures = defaultdict(int)
    for r in rows:
        if not r["success"]:
            failures[str(r["failure"])] += 1

    def rates(key):
        return {c: f"{v[0]}/{v[1]}" for c, v in sorted(_rate_cells(rows, key).items())}
    return {
        "n": len(rows), "success": sum(r["success"] for r in rows),
        "cells": {c: f"{v[0]}/{v[1]}" for c, v in sorted(cells.items())},
        "worst_cell_rate": min((v[0] / v[1] for v in cells.values()), default=0.0),
        "steps_to_success_median": float(np.median(ok)) if ok else None,
        "peak_force_median": float(np.median([r["peak_force"] for r in rows])) if rows else None,
        "damage_episodes": sum(r["peak_force"] > damage_limit for r in rows),
        # (v4.1 round 2: how far the policy gets: it touched the nest; the module was seated at
        # the episode's end, released or not)
        "contact_episodes": sum(r["peak_force"] > 0.5 for r in rows),
        "seated_episodes": sum(bool(r.get("seated", False)) for r in rows),
        "failures": dict(sorted(failures.items())),
        "by_clearance_mm": rates(lambda r: _bin(r["clearance_mm"], CLEARANCE_BINS_MM)),
        "by_camera_error_mm": rates(lambda r: _bin(r["camera_error_mm"], CAMERA_BINS_MM)),
    }


# --- the place (v4.2) -----------------------------------------------------------------------------
def place_row(ep: dict, info: dict) -> tuple[dict, dict]:
    """A place episode (environments/cell_place.py): its target and how full the tray was; the
    outcome (success needs the physical rule and the tray camera's call), the time from the aim,
    the tray force (`peak_force`: 2 ms, the module on the target's fixture or a neighbour), the
    module's final gap over the floor (how far down a policy got), the releases the interlock
    blocked."""
    st = info.get("stats", {})
    out = info.get("outcome") or {}
    tgt = ep["target"]
    row = {"where": tgt["where"], "pocket": tgt["pocket"], "filled": len(ep["neighbours"])}
    seat = out.get("seat") or {}
    res = {"success": bool(info.get("is_success", False)), "failure": info.get("failure"),
           "time_s": out.get("time_s"), "peak_force": float(st.get("peak_force", 0.0)),
           "seated": bool(out.get("seated", False)),
           "camera": bool((out.get("camera") or {}).get("seated", False)),
           "released": bool(out.get("released", False)),
           "gap_mm": seat.get("gap_mm"),
           "release_blocked": int(st.get("release_blocked", 0)),
           "peak_arm_force": float(st.get("peak_arm_force", 0.0))}
    return row, res


def _spread(xs: list[float]) -> list[float] | None:
    """median, p90, max (rounded), or None for no values."""
    if not xs:
        return None
    return [round(float(np.median(xs)), 3), round(float(np.percentile(xs, 90)), 3),
            round(float(np.max(xs)), 3)]


def summarize_place(rows: list[dict], damage_limit: float = 50.0) -> dict:
    """The place's validation summary: success per target, each failure kind, how far the
    policy gets (touched the target, seated, released; `hover_episodes`: never released and never
    touched, v4.1 insertion round 1's failure), and the time and tray force of the successes
    (median, p90, max)."""
    cells = _rate_cells(rows, lambda r: r["where"])
    ok = [r for r in rows if r["success"]]
    failures = defaultdict(int)
    for r in rows:
        if not r["success"]:
            failures[str(r["failure"])] += 1
    trays = [r for r in rows if r["where"] != "fail_bin"]
    stuck = [r["gap_mm"] for r in rows if r["failure"] == "not_released"
             and r.get("gap_mm") is not None]
    return {
        "n": len(rows), "success": len(ok),
        "cells": {c: f"{v[0]}/{v[1]}" for c, v in sorted(cells.items())},
        "worst_cell_rate": min((v[0] / v[1] for v in cells.values()), default=0.0),
        "failures": dict(sorted(failures.items())),
        "damage_episodes": sum(r["peak_force"] > damage_limit for r in trays),
        "contact_episodes": sum(r["peak_force"] > 0.5 for r in rows),
        "seated_episodes": sum(bool(r["seated"]) for r in rows),
        "released_episodes": sum(bool(r["released"]) for r in rows),
        "hover_episodes": sum(not r["released"] and r["peak_force"] <= 0.5 for r in rows),
        "not_released_gap_mm_median": (round(float(np.median(stuck)), 2) if stuck else None),
        "release_blocked_median": (float(np.median([r["release_blocked"] for r in rows]))
                                   if rows else None),
        "steps_to_success_median": float(np.median([r["steps"] for r in ok])) if ok else None,
        "time_s_success": _spread([r["time_s"] for r in ok if r["time_s"] is not None]),
        "tray_force_success": _spread([r["peak_force"] for r in ok if r["where"] != "fail_bin"]),
        "peak_force_median": float(np.median([r["peak_force"] for r in rows])) if rows else None,
    }


# --- the presentation (v4.2) ----------------------------------------------------------------------
def present_row(ep: dict, info: dict) -> tuple[dict, dict]:
    """A presentation episode (environments/cell_present.py): its tester (where the hand-off came
    from) and whether the module was widened in the hand; the outcome (judged as evaluated: the
    rendered rule and the premise), the time from the vision stop to the image, the hand's speed
    at the image, the capture requests the interlock ignored."""
    out = info.get("outcome") or {}
    st = info.get("stats", {})
    row = {"tester": ep["handoff"]["tester"],
           "widened": bool(any(ep.get("shift", [0.0, 0.0])) or ep.get("tilt", 0.0))}
    res = {"success": bool(info.get("is_success", False)), "failure": out.get("failure"),
           "time_s": out.get("time_s"), "captured": bool(out.get("captured", False)),
           "premise": bool(out.get("premise", False)),
           "label_seen": bool(out.get("label_seen", False)),
           "capture_speed": out.get("capture_speed"),
           "capture_blocked": int(st.get("capture_blocked", 0))}
    return row, res


def summarize_present(rows: list[dict]) -> dict:
    """The presentation's validation summary: success per tester, each failure kind, the images
    taken, the premise held, the time of the successes (median, p90, max) and the hand's speed
    at their image."""
    cells = _rate_cells(rows, lambda r: r["tester"])
    ok = [r for r in rows if r["success"]]
    failures = defaultdict(int)
    for r in rows:
        if not r["success"]:
            failures[str(r["failure"])] += 1
    return {
        "n": len(rows), "success": len(ok),
        "cells": {c: f"{v[0]}/{v[1]}" for c, v in sorted(cells.items())},
        "worst_cell_rate": min((v[0] / v[1] for v in cells.values()), default=0.0),
        "failures": dict(sorted(failures.items())),
        "captured_episodes": sum(r["captured"] for r in rows),
        "premise_episodes": sum(r["premise"] for r in rows),
        "steps_to_success_median": float(np.median([r["steps"] for r in ok])) if ok else None,
        "time_s_success": _spread([r["time_s"] for r in ok if r["time_s"] is not None]),
        "capture_speed_success": _spread([r["capture_speed"] for r in ok
                                          if r["capture_speed"] is not None]),
        "capture_blocked_median": (float(np.median([r["capture_blocked"] for r in rows]))
                                   if rows else None),
    }


# --- per task -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskCells:
    """A task's validation rows and cells: row(episode, last info) -> (the episode's keys, the
    outcome's); summarize(rows) -> the summary written to cells.jsonl; scalars: the summary's
    numbers also logged to TensorBoard (eval/<name>)."""
    row: Callable[[dict, dict], tuple[dict, dict]]
    summarize: Callable[[list[dict]], dict]
    scalars: tuple[str, ...]


DOOR = TaskCells(door_row, summarize_cells, ("worst_cell_rate", "slam_episodes"))
INSERTION = TaskCells(insertion_row, summarize_insertion,
                      ("worst_cell_rate", "damage_episodes", "contact_episodes",
                       "seated_episodes"))
PLACE = TaskCells(place_row, summarize_place,
                  ("worst_cell_rate", "damage_episodes", "contact_episodes", "seated_episodes",
                   "released_episodes", "hover_episodes"))
PRESENT = TaskCells(present_row, summarize_present,
                    ("worst_cell_rate", "captured_episodes", "premise_episodes"))


def cells_for(env: gym.Env) -> TaskCells:
    """The validation cells of the env's task (by its class)."""
    from polypanda.environments.cell_place import CellPlaceEnv
    from polypanda.environments.cell_present import CellPresentEnv
    from polypanda.environments.door import DoorEnv
    from polypanda.environments.insertion import InsertionEnv
    if isinstance(env, DoorEnv):
        return DOOR
    if isinstance(env, CellPresentEnv):
        return PRESENT
    if isinstance(env, CellPlaceEnv):          # (before InsertionEnv: the place subclasses it)
        return PLACE
    if isinstance(env, InsertionEnv):
        return INSERTION
    raise TypeError(f"no fixed-episode validation cells for {type(env).__name__}")


class FixedEpisodes(gym.Wrapper):
    """Plays episodes[0], [1], ... in turn at each reset (cycling); rewind() starts over."""

    def __init__(self, env: gym.Env, n: int, seed: int) -> None:
        super().__init__(env)
        rng = np.random.default_rng(seed)
        self.episodes = [env.unwrapped.draw_episode(rng) for _ in range(n)]
        self.noise_seed = seed * 1000
        self.task_cells = cells_for(env.unwrapped)
        self.rewind()

    def rewind(self) -> None:
        self.next, self.rows, self.k, self.steps = 0, [], None, 0

    def get_rows(self) -> list[dict]:
        return list(self.rows)

    def summary(self, n: int | None = None) -> dict:
        """The task's summary of the first n rows (all by default)."""
        return self.task_cells.summarize(self.rows[:n] if n is not None else list(self.rows))

    def reset(self, *, seed=None, options=None):
        self.k = self.next % len(self.episodes)
        self.next += 1
        self.steps = 0
        return self.env.reset(seed=self.noise_seed + self.k,
                              options={"episode": self.episodes[self.k]})

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.steps += 1
        if term or trunc:
            keys, out = self.task_cells.row(self.episodes[self.k], info)
            # (v4.0's door rows: index, command, slide, spring, success, failure, steps,
            # peak_force, slams, in that order)
            self.rows.append({"index": self.k, **keys, "success": out.pop("success"),
                              "failure": out.pop("failure"), "steps": self.steps, **out})
        return obs, r, term, trunc, info


class FixedEpisodesEvalCallback(EvalCallback):
    """EvalCallback on an eval env wrapped in FixedEpisodes (one env): each validation replays
    the same episodes, and its per-cell summary goes to <log_path>/cells.jsonl."""

    def _on_step(self) -> bool:
        due = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        if due:
            self.eval_env.env_method("rewind")
        keep_going = super()._on_step()
        if due:
            s = self.eval_env.env_method("summary", self.n_eval_episodes)[0]
            scalars = self.eval_env.get_attr("task_cells")[0].scalars
            for name in scalars:
                self.logger.record(f"eval/{name}", s[name])
            if self.log_path is not None:
                path = Path(self.log_path).parent / "cells.jsonl"
                with open(path, "a") as f:
                    f.write(json.dumps({"timesteps": int(self.num_timesteps), **s}) + "\n")
        return keep_going
