"""v4.3 phase 5: what the full-process video films, and its guard (docs/v4_3_plan.md section 9;
docs/v4_3_video.md; scripts/render_cell_video.py).

A **take** is one physics shift to film: a v4.3 cell (evaluation/v43_cell.py: `fair`,
`v42_seedS`, `allrl_seedS`) on a v4.3 development seed (100-119; never a final shift, never
v4.2's or v4.1's), resolved exactly as scripts/run_v43_cell.py resolves it: the slots from the
v4.2 cell definitions and the skill locks (configs/cell_locks.yaml), svf's and the policy's
visit times from the v4.2 cell lock (configs/v42_cells.yaml `cell_lock.visit_times`), and for
the all-RL cell the scheduler lock's run of the cell's training seed
(configs/scheduler_locks.yaml).

**Binding** (the default; the video of section 9): every guard of the v4.3 cell's final shifts
but the seeds and size (`video_problems`: evaluation/v43_cell.final_problems' checks, i.e.
v42_cell.final_problems' and the scheduler lock's), so the film shows exactly the locked cells.

**Non-binding** (`non_binding=True`; development and smoke films, labelled NON-BINDING on every
frame): stand-ins are allowed and each is named (`Take.non_binding`): an unlocked v4.2 skill's
candidate (`candidates`), other visit times (`visit_times`), a candidate scheduler run
(`scheduler_run`), the stand-in scheduler (`stand_in="svf"`: svf read off the observation,
through the policy path; never labelled learned), or another scheduler for an svf cell
(`scheduler="lw"`).

**Refused in both modes:** a seed that is not a v4.3 development seed; a learned slot whose
checkpoint is not its lock's (a digest mismatch); the cell lock's visit times, when used, not
the file and sha256 the lock records; the scheduler lock, when used, malformed or not matching
its run (sha256 of the final checkpoint, task, observation schema) or the cell lock's Timing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from polypanda.evaluation import v42_cell as vc
from polypanda.evaluation import v43_cell as v43

ROOT = Path(__file__).resolve().parents[3]
STAND_INS = ("svf",)
LOGGED = ("modules", "events", "doors", "activities", "timeline", "kpis")


def stand_in_svf(obs: np.ndarray, mask: np.ndarray) -> int:
    """The stand-in scheduler: the valid action with the shortest expected visit (the
    observation's last six): svf, read off the observation (tests/test_cell_scheduler.py's).
    NOT learned; for smoke films before the scheduler lock exists."""
    return int(np.argmin(np.where(mask, obs[-6:], np.inf)))


def fingerprint(result: dict) -> str:
    """sha256 prefix (16 hex digits) of everything a shift logged but its config (as
    scripts/v43_reference_shifts.py), and the scheduler's decision log when it has one."""
    h = hashlib.sha256()
    for k in LOGGED + (("decisions",) if "decisions" in result else ()):
        h.update(json.dumps(result[k], sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


@dataclass
class Take:
    """One shift to film (module doc). `kwargs`: run_shift's arguments as plain data
    (v42_cell.run_kwargs, the policy as "run:<dir>@final" or "stand-in:svf")."""
    name: str
    seed: int
    n: int
    cell: dict
    kwargs: dict
    skills: dict
    scheduler: dict
    visit_times: dict
    non_binding: list[str] = field(default_factory=list)

    @property
    def binding(self) -> bool:
        return not self.non_binding

    def as_dict(self) -> dict:
        return asdict(self) | {"binding": self.binding}


def lock_label(rec: dict) -> str | None:
    """A learned slot's lock as a caption names it ("lock cell_pick_r3, seed 0"), or None."""
    if "run" not in rec:
        return None
    run = Path(rec["run"]).name
    stem = run.rsplit("_seed", 1)[0]
    if rec.get("locked_seed") is None:
        return f"{run} (NOT a lock)"
    return f"lock {stem}, seed {rec['locked_seed']}"


def plan_take(name: str, seed: int, n: int, *, non_binding: bool = False,
              candidates: bool = False, visit_times: str | None = None,
              scheduler_run: str | None = None, stand_in: str | None = None,
              scheduler: str | None = None, entry: dict | None = None,
              defs: dict | None = None, locks: dict | None = None,
              root: Path = ROOT) -> tuple[Take | None, list[str]]:
    """The take of v4.3 cell `name` on development seed `seed` (`n` modules), and every reason
    it may not be filmed (empty: it may). `entry`: the scheduler lock's entry (None: none)."""
    from polypanda.evaluation.test_cell import skill_record
    from polypanda.scheduling import v43_lock as lk
    problems: list[str] = []
    stand: list[str] = []
    try:
        kind, base, pseed = v43.parse(name)
    except ValueError as exc:
        return None, [str(exc)]
    problems += v43.dev_seed_problems([seed])
    want = v43.scheduler_of(name)
    sched = scheduler or want
    if sched not in ("lw", "svf", "policy"):
        problems.append(f"unknown scheduler {sched!r}")
    if sched != want:
        if want == "policy" or sched == "policy":
            problems.append(f"{name} runs {want}: not {sched}")
        else:
            stand.append(f"scheduler {sched} (the cell's is {want})")
    try:
        cell = vc.resolve(base, candidates=candidates, defs=defs, locks=locks)
    except ValueError as exc:
        return None, problems + [str(exc)]
    for slot, actor in cell.non_binding.items():
        stand.append(f"the {slot} slot: stand-in {actor} (no lock)")
    skills = {slot: skill_record(actor, slot) for slot, actor in cell.actors.items()}
    for slot, rec in skills.items():          # a learned slot runs its lock, always
        if "run" in rec and slot not in cell.non_binding and rec.get("locked_seed") is None:
            problems.append(f"the {slot} slot's {rec['actor']} is not its lock's checkpoint "
                            f"(sha256 {rec['model_sha256']} {rec['vecnormalize_sha256']})")
        elif ("run" in rec and slot not in cell.non_binding and cell.policy_seed is not None
              and rec["locked_seed"] != cell.policy_seed):
            problems.append(f"the {slot} slot runs seed {rec['locked_seed']}'s lock in a cell of "
                            f"training seed {cell.policy_seed}")
    # the visit times (svf's and the policy's belief)
    entry_vt = vc.visit_times_lock(base, defs)
    vt: dict = {"file": None, "sha256": None, "locked": False}
    if visit_times is not None:
        vt = {"file": str(visit_times), "sha256": None, "locked": False}
        stand.append(f"visit times {visit_times} (not the cell lock's)")
    elif entry_vt is not None:
        bad = vc.visit_times_problems(base, defs, root)
        problems += bad
        vt = {"file": entry_vt["file"], "sha256": entry_vt["sha256"], "locked": not bad}
    elif sched in ("svf", "policy"):
        problems.append(f"{sched} needs {base}'s visit times: the v4.2 cell lock has none yet "
                        "(configs/v42_cells.yaml cell_lock.visit_times); a non-binding film "
                        "may name a file (--visit-times)")
    if vt["file"] is not None:
        path = Path(vt["file"]) if Path(vt["file"]).is_absolute() else root / vt["file"]
        if not path.exists():
            problems.append(f"the visit times {vt['file']} are missing")
        else:
            vt["sha256"] = vc.sha16(path)
            vt["path"] = str(path)
    # the scheduler
    srec: dict = {"kind": sched, "learned": False}
    policy = None
    if sched == "policy":
        if stand_in is not None:
            if stand_in not in STAND_INS:
                problems.append(f"unknown stand-in scheduler {stand_in!r} ({STAND_INS})")
            if scheduler_run is not None:
                problems.append("a stand-in scheduler or a scheduler run, not both")
            policy = f"stand-in:{stand_in}"
            srec |= {"label": "STAND-IN (svf read off the observation; NOT learned)",
                     "policy": policy}
            stand.append("the scheduler: a stand-in (svf through the policy path), NOT learned")
        else:
            run_dir = None
            if scheduler_run is not None:
                run_dir = str(scheduler_run)
                stand.append(f"the scheduler: candidate run {run_dir} (not the lock)")
            elif entry is not None and not lk.entry_problems(entry):
                run_dir = str(root / lk.run_of(entry, pseed)[0])
            if run_dir is None:
                problems += v43.scheduler_problems(entry, pseed, "", root, defs) if entry else [
                    "no scheduler lock (configs/scheduler_locks.yaml): the all-RL cell is filmed "
                    "after it; a non-binding film may name a candidate run (--scheduler-run) or "
                    "the stand-in (--stand-in-scheduler svf)"]
            elif not Path(run_dir, "metadata.yaml").exists():
                problems.append(f"{run_dir}: not a run directory")
            else:
                from polypanda.scheduling.v43_eval import policy_record
                policy = f"run:{run_dir}@final"
                srec |= policy_record(policy) | {"policy": policy, "learned": True}
                if srec.get("task") not in ("cell_scheduler", "cell_scheduler_raw"):
                    problems.append(f"{run_dir} is a {srec.get('task')!r} run, not a scheduler")
                if scheduler_run is None:       # the lock's own run: it must match the lock
                    bad = v43.scheduler_problems(entry, pseed, run_dir, root, defs)
                    problems += bad
                    srec["locked"] = not bad
                else:
                    srec["locked"] = bool(entry is not None and not lk.entry_problems(entry)
                                          and not lk.policy_problems(entry, pseed, run_dir, root))
                srec["label"] = (f"LEARNED (PPO), {'lock ' if srec['locked'] else 'NOT the lock: '}"
                                 f"{Path(run_dir).name}")
    elif scheduler_run is not None or stand_in is not None:
        problems.append(f"{name} runs {sched}: no scheduler policy")
    else:
        srec["label"] = {"svf": "SCRIPTED rule (svf: shortest visit first)",
                         "lw": "SCRIPTED rule (lw: longest waiting)"}[sched] if sched in (
                             "svf", "lw") else sched
    # binding: every guard of the final shifts but their seeds and size
    if not non_binding:
        problems += [f"non-binding: {s} (a development film: --non-binding)" for s in stand]
        if not stand:
            problems += v43.final_problems(name, cell, skills, list(v43.FINAL_SEEDS),
                                           v43.FINAL_MODULES, sched,
                                           v43.scheduler_problems(entry, pseed,
                                                                  srec.get("run", ""), root,
                                                                  defs)
                                           if sched == "policy" else [], defs, locks, root)
    kwargs = vc.run_kwargs(cell, n, seed, "lw")          # (the scheduler set just below)
    kwargs["scheduler"] = sched
    kwargs["visit_times"] = vt.get("path") if sched in ("svf", "policy") else None
    if sched == "policy":
        kwargs["policy"] = policy
    take = Take(name, seed, n, cell.as_dict(), kwargs, skills, srec, vt, stand)
    return take, list(dict.fromkeys(problems))


def action_probs(spec: str, observations: list) -> list[list[float]]:
    """A trained scheduler's ("run:<dir>@final") action probabilities at each logged
    observation, as it saw them (its observation normalization; control/cell_scheduler
    .load_policy's model). Computed after the shift, from the decision log: the film shows
    them, the shift never asked for them."""
    import pickle

    import torch
    import yaml
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    path, _, which = spec[len("run:"):].partition("@")
    which = which or "final"
    run = Path(path)
    meta = yaml.safe_load((run / "metadata.yaml").read_text())
    model = PPO.load(run / meta["checkpoints"][which], device="cpu")
    norm = None
    stats = run / meta["normalization"][which]
    if stats.exists():
        with open(stats, "rb") as f:
            norm = pickle.load(f)
        if not isinstance(norm, VecNormalize) or not norm.norm_obs:
            norm = None
    out = []
    for obs in observations:
        x = np.asarray(obs, dtype=np.float32)
        if norm is not None:
            x = norm.normalize_obs(x)
        t, _ = model.policy.obs_to_tensor(x)
        with torch.no_grad():
            p = model.policy.get_distribution(t).distribution.probs[0].cpu().numpy()
        out.append([round(float(v), 4) for v in p])
    return out


def build_run_kwargs(kw: dict) -> dict:
    """A take's plain run_shift arguments as run_shift takes them (the stand-in's function)."""
    kw = vc.build_kwargs(kw)
    if str(kw.get("policy", "")).startswith("stand-in:"):
        kw["policy"] = {"svf": stand_in_svf}[kw["policy"].split(":", 1)[1]]
    return kw
