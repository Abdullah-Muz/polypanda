"""Package trained runs for a GitHub Release: policies, normalization statistics and provenance.

Usage: uv run python scripts/package_models.py --tag v4.3 [--runs-dir DIR] [--out-dir DIR]
(--runs-dir may be a directory of symlinks gathering runs kept in several checkouts.)
Writes dist/polypanda-models-<tag>.tar.gz containing runs/<name>/ for every run listed in RUNS
(only what loading and auditing need: metadata, configs, best and final checkpoints with their
observation normalization, validation history and learning curves; no TensorBoard logs or
intermediate checkpoints), plus runs/MANIFEST.json with a SHA-256 per file. Runs in STOPPED were
stopped early, so they have no metadata or final checkpoint: only their configs and validation
history are packaged, as evidence for what the docs report about them. The v3 stand-up runs also
carry their turn chooser (and the outcomes it was fitted on); the recovery planners (PLANNERS) are
a model and its meta.json; runs/choosers/ holds the pooled choosers that later stand-up rounds
trained with. v4.1's insertion runs also carry their start-height curriculum (curriculum.jsonl),
as v4.2's place runs carry theirs.
Prints the archive's SHA-256 for scripts/fetch_models.sh. The archive is built as
<name>.partial and renamed only when complete: a refused build (a run missing or unfinished)
exits non-zero and leaves no archive under the release name.
"""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

# Every run behind a reported result (docs/results.md); pilots are included because their
# failures are reported too.
RUNS = [
    "reach_ppo_pilot_seed0", "reach_ppo_v2_seed0", "reach_ppo_v2_seed1", "reach_ppo_v2_seed2",
    "reach_sac_pilot_seed0", "reach_sac_v2_seed0", "reach_sac_v2_seed1", "reach_sac_v2_seed2",
    "grasp_ppo_pilot_seed0", "grasp_ppo_curr_seed0", "grasp_ppo_curr_seed1",
    "grasp_ppo_curr_seed2", "grasp_v2_seed0", "grasp_v2_seed1", "grasp_v2_seed2",
    "grasp_v2yaw_seed0", "grasp_v2yaw_seed1", "grasp_v2yaw_seed2",
    "transport_ppo_pilot_seed0", "transport_ppo_v2_seed0", "transport_residual_seed0",
    # v2.0: Milestones 7-9
    *(f"{name}_seed{s}" for name in (
        "grasp_wide", "grasp_v3", "grasp_cart", "transport_cart", "transport_slow",
        "place_cart", "place_stack", "place_stack_v2", "place_stack_v3") for s in range(3)),
    "transport_cart3d_nopenalty_seed0",
    # v3.0: Milestone 10 (docs/recovery.md): the lying-cube grasp and the stand-up, every round
    "grasp_anypose_seed0", "grasp_anypose_seed1",
    *(f"grasp_anypose{r}_seed{s}" for r in (3, 4, 5) for s in range(3)),
    *(f"standup_round{r}_seed{s}" for r in (2, 4, 5, 6, 7, 8, 9, 10, 11) for s in range(3)),
    # v3.1: Milestone 11 (docs/recovery.md): the grasp's round 1 and the stand-up's round 12
    *(f"{name}_seed{s}" for name in ("grasp_anypose6", "standup_round12") for s in range(3)),
    # v3.2 (docs/v3_2_targets.md): the grasp's three rounds, every one reported; round 3
    # (grasp_anypose9) is the cell's grasp from v3.2 on, round 2 ships both checkpoint rules
    *(f"grasp_anypose{r}_seed{s}" for r in (7, 8, 9) for s in range(3)),
    # v4.0 (docs/v4_targets.md): the door skill's PPO reference, its five development rounds on
    # every seed (round 5 is the locked policy) and round 5's pilot
    "door_v1_ppo_ref_seed0", "door_v2_r5_pilot_seed0",
    *(f"door_{name}_seed{s}" for name in ("v1_bc_ppo", "v1_bc_ppo_r2", "v1_bc_ppo_r3",
                                          "v2_bc_ppo_r4", "v2_bc_ppo_r5") for s in range(3)),
    # v4.1 (docs/v4_1_targets.md): the insertion's round 2 on every seed (the locked policy) and
    # its second pilot (docs/v4_1_insertion_r1_rca.md); the door's three rounds on every seed
    # (round 3 is the locked policy)
    *(f"insertion_ppo_r2_seed{s}" for s in range(3)), "insertion_ppo_r2_pilot2_seed0",
    *(f"door_v3_{name}_seed{s}" for name in ("bc_ppo_r1", "ppo_r2", "ppo_r3") for s in range(3)),
    # v4.2 (docs/v4_2_targets.md, the place, pick, unload and present round docs,
    # docs/model_cards.md): every run behind a reported result. The locks
    # (configs/cell_locks.yaml): the place's round 2 (dbf9f6d) and the pick's round 3 (c780907)
    *(f"cell_{name}_seed{s}" for name in ("place_r2", "pick_r3") for s in range(3)),
    # the place: round 1 (seed 2 stopped at about 937k with no final checkpoint: in STOPPED; its
    # reported policy, the 900k checkpoint, is not packaged), round 1's four pilots and round 2's
    # pilot
    "cell_place_r1_seed0", "cell_place_r1_seed1",
    *(f"cell_place_r1_pilot{p}_seed0" for p in (1, 2, 3, 4)), "cell_place_r2_pilot_seed2",
    # the pick: round 1 (the warm start of rounds 2 and 3) and round 2 on every seed, the pilots
    *(f"cell_pick_{name}_seed{s}" for name in ("r1", "r2") for s in range(3)),
    "cell_pick_r1_pilot_seed0", "cell_pick_r2_pilot_seed0", "cell_pick_r2_pilot2_seed0",
    "cell_pick_r3_pilot_seed1", "cell_pick_r3_pilot2_seed1",
    # the unload (scripted in v4.2): round 1 (its one-seed run), round 2's two pilots and three
    # seeds, round 3's two pilots (both NO-GO, so no round-3 seeds; docs/v4_2_unload_r3.md
    # sections 14-15). Round 3's pilot 2 is the rerun from scratch; its launch stopped at noon on
    # 2026-12-11 is in runs/_killed and not packaged
    "cell_unload_r1_pilot_seed0", "cell_unload_r2_pilot_seed0", "cell_unload_r2p2_pilot_seed0",
    *(f"cell_unload_r2_seed{s}" for s in range(3)), "cell_unload_r3b_pilot_seed0",
    "cell_unload_r3b2_pilot_seed0",
    # the presentation (stopped 2026-12-09, scripted in every cell): its three pilots
    *(f"cell_present_r1_pilot{p}_seed0" for p in ("", "2", "3")),
    # v4.3 (docs/v4_3_targets.md): the scheduler's round 1 (round 2b's warm start), round 2b (the
    # locked policies, configs/scheduler_locks.yaml: each run's averaged checkpoint) and the
    # raw-observation ablation of round 2b (one seed). The voided round 2 has no finished run
    *(f"cell_scheduler_{r}_seed{s}" for r in ("r1", "r2b") for s in range(3)),
    "cell_scheduler_raw_r2b_seed0",
]
# v4.0: the behaviour clones of the feel script that round 1 started from (trained offline, so no
# validation history; the demonstrations are regenerated by scripts/train_door_bc.py). v4.1: the
# clones of the feel script alone (not used; their results are reported) and of the mixed teacher
# that door round 1 started from
CLONES = [f"door_{name}_seed{s}" for name in ("bc_v1", "v3_bc_r1", "v3_bc_r1_mix")
          for s in range(3)]
# Stopped early (docs/workcell.md: the three stacking v3 attempts that did not learn; v3: the
# lying-cube grasp's round 2, the first stand-up and its round 3; v4.1: the insertion's round 1,
# stopped by the user, and round 2's first and third pilots; v4.2: the place's round-1 seed 2,
# stopped at about 937k, docs/v4_2_place_r1.md section 10)
STOPPED = [f"place_stack_v3{attempt}_seed{s}" for attempt in ("gate1cm", "check1cm", "centring")
           for s in range(3)] + [
    "grasp_anypose2_seed0", "grasp_anypose2_seed1",
    *(f"{name}_seed{s}" for name in ("standup_v1", "standup_round3") for s in range(3)),
    *(f"insertion_ppo_r1_seed{s}" for s in range(3)),
    "insertion_ppo_r2_pilot1_stopped_seed0", "insertion_ppo_r2_pilot3_seed0",
    "cell_place_r1_seed2"]
# v3.0: the learned recovery planners and their ablations (scripts/train_recovery_planner.py)
PLANNERS = [f"recovery_planner{tag}_seed{s}" for tag in ("", "_blind-situation", "_blind-clock",
                                                         "_perfect") for s in range(3)]
FILES = ["metadata.yaml", "config.yaml", "env_config.yaml", "best_model.zip",
         "best_vecnormalize.pkl", "final_model.zip", "final_vecnormalize.pkl",
         "averaged_model.zip", "averaged_vecnormalize.pkl",   # (v4.3 scheduler, from round 2b)
         "learning_curves.png", "eval/evaluations.npz",
         "turn_chooser_best.pt", "turn_outcomes_best.npz",   # (v3 stand-up rounds 6-12)
         "eval/cells.jsonl",                                  # (v4 door: validation per cell)
         "curriculum.jsonl"]                                  # (v4.1 insertion: start heights)
CLONE_FILES = ["metadata.yaml", "bc_log.json", "best_model.zip", "best_vecnormalize.pkl",
               "final_model.zip", "final_vecnormalize.pkl"]
CLONE_EXTRA = ["config.yaml", "env_config.yaml"]              # (v4.1 clones; packaged if present)
STOPPED_FILES = ["config.yaml", "env_config.yaml", "eval/evaluations.npz",
                 "eval/cells.jsonl", "curriculum.jsonl"]      # (the last two: v4.1, if present)
PLANNER_FILES = ["model.zip", "meta.json"]
SHARED = ["choosers"]   # directories under runs/ packaged whole


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v4.3")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"polypanda-models-{args.tag}.tar.gz"
    # written under a temporary name and renamed only once complete: a refused or failed build
    # leaves no file (and no earlier archive replaced) under the release name
    part = out.with_name(out.name + ".partial")
    try:
        manifest = build(args, part)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(out)
    digest = sha256(out.read_bytes())
    print(f"wrote {out}: {len(RUNS)} runs, {len(CLONES)} clones, {len(STOPPED)} stopped, "
          f"{len(PLANNERS)} planners, "
          f"{len(manifest['files'])} files, "
          f"{out.stat().st_size / 1e6:.1f} MB")
    print(f"sha256 {digest}")


def build(args, out: Path) -> dict:
    """The archive at `out`; its manifest. SystemExit if a run is missing or unfinished."""
    manifest = {"tag": args.tag, "files": {}}
    with tarfile.open(out, "w:gz") as tar:
        shared = [(d, [p.name for p in sorted((args.runs_dir / d).iterdir()) if p.is_file()])
                  for d in SHARED]
        for run, files in ([(r, FILES) for r in RUNS] + [(r, STOPPED_FILES) for r in STOPPED]
                           + [(r, PLANNER_FILES) for r in PLANNERS]
                           + [(r, CLONE_FILES) for r in CLONES] + shared):
            run_dir = args.runs_dir / run
            if files in (FILES, CLONE_FILES) and not (run_dir / "metadata.yaml").exists():
                raise SystemExit(f"{run_dir}: missing or unfinished run")
            if files is CLONE_FILES and not all((run_dir / f).exists() for f in files):
                raise SystemExit(f"{run_dir}: missing clone files")
            if files in (FILES, STOPPED_FILES) and not (run_dir / "eval" / "evaluations.npz"
                                                         ).exists():
                raise SystemExit(f"{run_dir}: no validation history")
            if files is PLANNER_FILES and not all((run_dir / f).exists() for f in files):
                raise SystemExit(f"{run_dir}: missing planner model or meta.json")
            for name in (files + CLONE_EXTRA) if files is CLONE_FILES else files:
                path = run_dir / name
                if not path.exists():
                    continue
                data = path.read_bytes()
                arcname = f"runs/{run}/{name}"
                manifest["files"][arcname] = sha256(data)
                tar.add(path, arcname=arcname)
        blob = (json.dumps(manifest, indent=1) + "\n").encode()
        info = tarfile.TarInfo("runs/MANIFEST.json")
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    return manifest


if __name__ == "__main__":
    main()
