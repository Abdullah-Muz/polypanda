"""The averaged policy of a scheduler round (v4.3 round 2b, docs/v4_3_plan.md section 13,
"2026-12-22: round 2 replaced"): the equal-weight mean of a finished run's late checkpoints.

**What is averaged** is fixed by the round's rules (`scheduling/v43_lock.AVERAGED_STEPS`), never
chosen: the checkpoints at 2.5, 3, 3.5, 4, 4.5 and 5 M steps of the training run itself, 1/6
each, every network weight (float64 mean, stored in the weights' own type). The run must hold
exactly the checkpoints its config saves (`SAVED_STEPS`): a missing or an extra one is refused.

**What is written** beside the run's own files, in the form a checkpoint has, so that
`control/cell_scheduler.load_policy("run:<dir>@averaged")` and `PPO.load` read it as any other:
`averaged_model.zip` and `averaged_vecnormalize.pkl` (the last source's: these runs normalize no
observations, and a source that did is refused, for weights read through different statistics
cannot be averaged). `metadata.yaml` names both under `checkpoints` / `normalization`, key
"averaged", and records under `averaged` the sources with their sha256, their weights and the
sha256 of what was written. The run's best and final checkpoints are not touched.

`problems` re-checks it all: the record's form always, and, with `sources` (the development
reading), the source files' sha256 and the average recomputed and compared weight by weight. A
released archive ships no intermediate checkpoints, so a later reader checks the form and the
scheduler lock's sha256 of the averaged file itself.
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path

import yaml

from polypanda.scheduling.v43_eval import sha16
from polypanda.scheduling.v43_lock import AVERAGED, AVERAGED_STEPS, SAVED_STEPS

MODEL, NORM = "averaged_model.zip", "averaged_vecnormalize.pkl"
METHOD = "equal-weight mean of the network weights"


def _model(steps: int) -> str:
    return f"model_{steps}_steps.zip"


def _norm(steps: int) -> str:
    return f"model_vecnormalize_{steps}_steps.pkl"


def source_problems(run_dir: str | Path) -> list[str]:
    """Why `run_dir` cannot be averaged: an unfinished run, or a checkpoint missing or extra."""
    run = Path(run_dir)
    out = []
    if not (run / "metadata.yaml").exists():
        out.append(f"{run}: no metadata.yaml: its training did not finish")
    want = {f(s) for s in SAVED_STEPS for f in (_model, _norm)}
    folder = run / "checkpoints"
    have = {p.name for p in folder.iterdir()} if folder.is_dir() else set()

    def steps(n: str) -> int:
        return int((re.search(r"\d+", n) or [0])[0])

    out += [f"{folder}: missing {n}" for n in sorted(want - have, key=steps)]
    out += [f"{folder}: extra {n}" for n in sorted(have - want, key=steps)]
    return out


def _state(path: Path) -> dict:
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu").policy.state_dict()


def mean_state(paths: list[Path]) -> dict:
    """The equal-weight mean of the models' weights, in the weights' own type."""
    import torch
    states = [_state(p) for p in paths]
    first = states[0]
    for p, s in zip(paths, states, strict=True):
        if {k: v.shape for k, v in s.items()} != {k: v.shape for k, v in first.items()}:
            raise ValueError(f"{p}: other weights than {paths[0]}'s")
        if not all(v.is_floating_point() for v in s.values()):
            raise ValueError(f"{p}: weights that are not real numbers cannot be averaged")
    return {k: torch.stack([s[k].double() for s in states]).mean(0).to(v.dtype)
            for k, v in first.items()}


def write(run_dir: str | Path) -> dict:
    """Write the run's averaged policy (the module doc) and return its record. Refuses
    (ValueError, every reason) a run that already has one."""
    from stable_baselines3 import PPO
    run = Path(run_dir)
    bad = source_problems(run)
    meta_f = run / "metadata.yaml"
    meta = yaml.safe_load(meta_f.read_text()) if meta_f.exists() else {}
    if AVERAGED in meta or AVERAGED in (meta.get("checkpoints") or {}):
        bad.append(f"{run}: already has an averaged policy: it is written once")
    if bad:
        raise ValueError("; ".join(bad))
    folder = run / "checkpoints"
    models = [folder / _model(s) for s in AVERAGED_STEPS]
    norms = [folder / _norm(s) for s in AVERAGED_STEPS]
    for p in norms:
        with open(p, "rb") as f:
            if pickle.load(f).norm_obs:
                raise ValueError(f"{p}: this run normalized its observations: weights read "
                                 "through different statistics cannot be averaged")
    model = PPO.load(models[-1], device="cpu")
    model.policy.load_state_dict(mean_state(models))
    tmp = run / f"tmp_{MODEL}"                    # (whole files only: written aside, then moved)
    model.save(tmp)
    os.replace(tmp, run / MODEL)
    tmp = run / f"tmp_{NORM}"
    tmp.write_bytes(norms[-1].read_bytes())
    os.replace(tmp, run / NORM)
    record = {
        "method": METHOD,
        "sources": [{"steps": s, "weight": f"1/{len(models)}",
                     "model": f"checkpoints/{m.name}", "model_sha256": sha16(m),
                     "vecnormalize": f"checkpoints/{n.name}", "vecnormalize_sha256": sha16(n)}
                    for s, m, n in zip(AVERAGED_STEPS, models, norms, strict=True)],
        "model_sha256": sha16(run / MODEL), "vecnormalize_sha256": sha16(run / NORM)}
    meta["checkpoints"][AVERAGED] = MODEL
    meta["normalization"][AVERAGED] = NORM
    meta[AVERAGED] = record
    tmp = run / "tmp_metadata.yaml"
    tmp.write_text(yaml.safe_dump(meta, sort_keys=False))
    os.replace(tmp, meta_f)                       # (last: without it there is no averaged policy)
    return record


def problems(run_dir: str | Path, sources: bool = False) -> list[str]:
    """Why the run's averaged policy is not the one its round's rules give (empty: it is)."""
    run = Path(run_dir)
    try:
        meta = yaml.safe_load((run / "metadata.yaml").read_text())
        rec = meta[AVERAGED]
        got = [(s["steps"], s["weight"], s["model"], s["vecnormalize"]) for s in rec["sources"]]
        files = [(run / meta["checkpoints"][AVERAGED], rec["model_sha256"]),
                 (run / meta["normalization"][AVERAGED], rec["vecnormalize_sha256"])]
    except (OSError, KeyError, TypeError) as exc:
        return [f"{run}: no averaged policy recorded ({type(exc).__name__}: {exc})"]
    out = []
    n = len(AVERAGED_STEPS)
    want = [(s, f"1/{n}", f"checkpoints/{_model(s)}", f"checkpoints/{_norm(s)}")
            for s in AVERAGED_STEPS]
    if got != want or rec.get("method") != METHOD:
        out.append(f"{run}: averaged from {[g[:2] for g in got]} by {rec.get('method')!r}, not "
                   f"1/{n} each of {list(AVERAGED_STEPS)}")
    for p, sha in files:
        if not p.exists():
            out.append(f"{p} is missing")
        elif sha16(p) != sha:
            out.append(f"{p}: sha256 {sha16(p)}, recorded {sha}")
    if not sources or out:
        return out
    out += source_problems(run)
    if out:
        return out
    for s in rec["sources"]:
        for f, k in ((s["model"], "model_sha256"), (s["vecnormalize"], "vecnormalize_sha256")):
            if sha16(run / f) != s[k]:
                out.append(f"{run / f}: sha256 {sha16(run / f)}, averaged from {s[k]}")
    if not out:
        mean = mean_state([run / s["model"] for s in rec["sources"]])
        state = _state(files[0][0])
        if set(mean) != set(state) or not all(bool((mean[k] == state[k]).all()) for k in mean):
            out.append(f"{files[0][0]} does not hold the mean of its sources")
    return out
