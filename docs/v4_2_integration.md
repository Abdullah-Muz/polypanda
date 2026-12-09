# v4.2 integration branch (merge prep)

*Branch `v42-integration` (worktree `~/projects/polypanda_integ`), from main `6f61c9e`, 2026-12-09. Merge preparation only: main untouched, nothing pushed, nothing merged into main. No evaluation on any dev, final or stretch set, no training and no dev read ran for this branch.*

## 1. What was merged

Each branch was merged with `--no-ff` at its tip at the time, in this order. Every merge is its own commit, and its message records the tip.

| # | Branch | Tip merged | Merge commit | Conflicts |
|---|---|---|---|---|
| 1 | `v42-cell` | `40ce75a3c81bc3b5cfe5ec87ffb19aaeedbcd93d` | `b6b615b` | none |
| 2 | `v42-pick-r2` | `5c5a7de8928267e69612daac7515f61ebd8fc556` | `e371d16` | `configs/cell_locks.yaml`, `tests/test_cell_actors.py` |
| 3 | `v42-present-env` | `69f9a90a17a8f6a32f3b08f337bdf68f54ca7770` | `29e24cb` | none (`docs/v4_2_targets.md` and `control/cell_actors.py` merged automatically) |
| 4 | `v43-plan` | `ed806cfe3d770db898ffc1ca4c95bc5356292c0f` | `0d4e1bc` | none |

Two commits follow the merges: `e24cf95`, the fix for three tests broken by the merge (section 3), and the commit adding this document.

**Not merged:** `v42-unload-r1` and `v42-unload-r2`. The unload's rounds are still in progress there; section 5 predicts their merge.

No file mode changed in any merge (`git diff --cached --summary` checked before each commit).

## 2. Conflicts and how they were resolved

Only merge 2 conflicted: the place lock (`v42-cell`, `3c51692`) and the pick lock (`v42-pick-r2`, `c780907`) were each added at the end of the same file, and each branch rewrote the same learned-cell test.

### `configs/cell_locks.yaml`

- **Both locks are kept as each branch wrote them,** in date order: `place` (2026-12-04), then `pick` (2026-12-08). Each entry keeps its comment, run template, `doc` and per-seed sha256 prefixes exactly; `git diff` against each parent shows only the other branch's entry added. No hash was computed into the file, changed or "fixed".
- **The header comment came from `v42-cell`.** Git took it automatically, and it said "the pick ... not locked yet". Its "Locked so far" sentence now reads "the place (2026-12-04) and the pick (2026-12-08). The unload and the presentation are not locked yet". The rest of the header is `v42-cell`'s.
- **The lock code is the same on both branches.** `evaluation/test_cell.py`'s `load_locks`, `skill_record` and `lock_problems` read any number of skills from the table. `scripts/evaluate_pick_v42.py` reads only the `pick` entry. Neither needed a change to accept both entries.

### `tests/test_cell_actors.py`

- `test_the_place_lock_is_the_one_docs_v4_2_targets_recorded` (`v42-cell`) and `test_the_pick_lock_is_the_one_docs_v4_2_targets_recorded` (`v42-pick-r2`) are both kept, exactly as written. Each checks its entry's run and every seed's prefixes against its lock section in `docs/v4_2_targets.md`.
- `test_the_learned_cell_takes_a_seed_a_seed_per_skill_and_leave_one_out` was combined:
  - A training seed's learned cell is now door, insertion, place and pick.
  - The place and the pick can each be swapped back to the script.
  - `parse_learned("2")` gives all four, and `parse_learned("place=0,pick=1")` is accepted.
- **Its "no lock" cases changed skill.** Each branch had used the other branch's skill as the unlocked one (`v42-cell` used the pick, `v42-pick-r2` the place). Both are locked here, so the cases now use the presentation, whose learned version was stopped. This includes the line `parse_learned("door=0,place=0")`, which git merged automatically from `v42-pick-r2` and which would no longer raise.
- `test_any_learned_slot_is_checked_against_its_locks_hashes` merged automatically from `v42-pick-r2`. It uses the unload as the skill with no lock.

### `docs/v4_2_targets.md`

There was no textual conflict. The pick's dated entries (4.2: 2026-12-06 to 2026-12-09) and the presentation's (4.4: 2026-12-08 to 2026-12-09) sit in their own sections, each in date order and unchanged.

## 3. Tests

Both runs were the full suite, serially, under `nice -n 19` (no xdist in the venv), in the worktree's own venv (`uv sync`; `external` and `runs` linked to the main checkout's, as in the other worktrees).

| At | Result | Time |
|---|---|---|
| `0d4e1bc` (the four merges) | **3 failed, 936 passed**, 7 warnings | 32 min |
| `e24cf95` (with the fix below) | **939 passed, 0 failed, 0 skipped**, 7 warnings | 30 min |

**The 3 failures, merge breakage, fixed in their own commit `e24cf95`** (`tests/test_v42_cell.py` only):

| Test (from `v42-cell`) | What it asserted | Why it broke |
|---|---|---|
| `test_a_skill_not_locked_is_refused_or_stands_in_non_binding` | the refusal names "pick, unload, present", and the pick stands in as a non-binding candidate | the merged table has the pick's lock, so the message is "unload, present" and the cell runs the pick's lock |
| `test_a_lock_joining_the_table_needs_no_change_and_a_candidate_takes_its_seed` | adds a fake pick entry to the table, and a pick candidate takes the seed | the pick is locked, so the cell runs its lock and never its candidate (`KeyError: 'pick'`) |
| `test_the_final_shifts_are_refused_today` | "the pick is not locked" is among the final-shift refusals | it no longer is |

- **Each was true on `v42-cell`.** The three original tests pass at `40ce75a` (run from a `git archive` copy of that tip: 3 passed). They are a semantic conflict with `v42-pick-r2`'s lock, not a fault on either branch.
- **The guard code (`evaluation/v42_cell.py`) is unchanged** and behaves as its docstring says: "A locked skill always runs its lock".
- **What the fix changes:**
  - The unlocked skills are now the unload and the presentation.
  - The cell is expected to run the pick's lock.
  - The "joining" lock is a fake unload entry, as the pick's was a fake entry before.
  - An added assertion checks that a locked skill ignores its candidate.
  - No lock value or hash is involved.

**The 7 warnings:** gymnasium's env checker on infinite Box bounds (6, in `test_cartesian`, `test_cell_place`, `test_cell_schedule`) and a torch scalar-conversion warning in `test_door_bc`. None comes from the merge.

**Earlier skip now runs.** After merge 2, `tests/test_cell_actors.py` had 1 skipped test. `docs/v4_2_cell.md` names `v42-cell`'s one skip as the presentation's equivalence case ("its env is not on main"). With `v42-present-env` merged, the full run has no skips.

## 4. Lock verification

A read-only check of the merged `configs/cell_locks.yaml` against the locked runs under `~/projects/polypanda/runs` (the worktree's `runs` is a link to it, as in the other worktrees). It hashes files only: it loads no model and runs nothing. It uses:
- the repo's own checks, `evaluation/test_cell.skill_record` and `lock_problems` (the final-shift guard's check), for every skill and seed;
- the pick one-shot evaluator's `scripts/evaluate_pick_v42.lock_problems` for each pick seed;
- each v4.2 lock's `env_config.yaml` prefix, against the value its targets section records.

The script is not committed; its output:

```
skills in lock table: ['door', 'insertion', 'place', 'pick']
door      seed 0: runs ab14febf6d0ef6e7 / 5f23ca90f6cbbb8c  lock ab14febf6d0ef6e7 / 5f23ca90f6cbbb8c  locked_seed=0  MATCH
door      seed 1: runs 7d1dd5b472c3d5e6 / 95bff4d11c141957  lock 7d1dd5b472c3d5e6 / 95bff4d11c141957  locked_seed=1  MATCH
door      seed 2: runs f181629723fd7e86 / 05c7ce0580120be6  lock f181629723fd7e86 / 05c7ce0580120be6  locked_seed=2  MATCH
insertion seed 0: runs d9fec7fab3dbe8dc / 8d3c7d4f41e80a47  lock d9fec7fab3dbe8dc / 8d3c7d4f41e80a47  locked_seed=0  MATCH
insertion seed 1: runs e60a447db03a532f / f0011da9541876cd  lock e60a447db03a532f / f0011da9541876cd  locked_seed=1  MATCH
insertion seed 2: runs ec6f929cfd0ff9e5 / 88ffc2b963f55c03  lock ec6f929cfd0ff9e5 / 88ffc2b963f55c03  locked_seed=2  MATCH
place     seed 0: runs 354ef438210851d2 / d4e02a7b0a2c29dd  lock 354ef438210851d2 / d4e02a7b0a2c29dd  locked_seed=0  MATCH
place     seed 1: runs 25e17f30cf2a7748 / 8c35d139c3018c58  lock 25e17f30cf2a7748 / 8c35d139c3018c58  locked_seed=1  MATCH
place     seed 2: runs f5b68d7087eb927d / ed618138e9cc8c6b  lock f5b68d7087eb927d / ed618138e9cc8c6b  locked_seed=2  MATCH
pick      seed 0: runs f320f225b8c41825 / 014e8c83e668b9ae  lock f320f225b8c41825 / 014e8c83e668b9ae  locked_seed=0  MATCH
pick      seed 1: runs 445e4232073746f9 / ffbfb26c0033e697  lock 445e4232073746f9 / ffbfb26c0033e697  locked_seed=1  MATCH
pick      seed 2: runs 298da29ee430cb0d / 8637c79d71e2a5c6  lock 298da29ee430cb0d / 8637c79d71e2a5c6  locked_seed=2  MATCH
evaluate_pick_v42.lock_problems(pick seed 0): none
evaluate_pick_v42.lock_problems(pick seed 1): none
evaluate_pick_v42.lock_problems(pick seed 2): none
place     seed 0: env_config.yaml 3cd34fcb369098ad  recorded 3cd34fcb369098ad  MATCH
place     seed 1: env_config.yaml 3cd34fcb369098ad  recorded 3cd34fcb369098ad  MATCH
place     seed 2: env_config.yaml 3cd34fcb369098ad  recorded 3cd34fcb369098ad  MATCH
pick      seed 0: env_config.yaml 432aacce1a714675  recorded 432aacce1a714675  MATCH
pick      seed 1: env_config.yaml 432aacce1a714675  recorded 432aacce1a714675  MATCH
pick      seed 2: env_config.yaml 432aacce1a714675  recorded 432aacce1a714675  MATCH
RESULT: all match
```

`evaluation/v42_cell.missing_locks()` on the merged tree: `['the unload is not locked ...', 'the present is not locked ...']`. The pick and the place are no longer missing.

**Imports.** Each of these imports cleanly:
- `scripts/run_v42_cell.py` (and its `--help`), `scripts/v42_cell_report.py`, `scripts/run_test_cell.py`, `scripts/fit_cell_visit_times.py`, `scripts/evaluate_pick_v42.py`, `scripts/pick_v42_report.py`, `scripts/evaluate_cell_present.py`, `scripts/v43_feasibility.py`;
- `evaluation/v42_cell`, `evaluation/test_cell`, `control/cell_actors`, `control/test_cell`;
- `environments/cell_pick`, `cell_present`, `cell_schedule`, `cell_unload` and `tasks` (18 tasks, `cell_present` registered once);
- `evaluation/cell_present`, `perception/presentation`, `training/fixed_eval`.

**Lint.** `ruff check .` reports 7 errors, all in `probes/pk2_lift_counterfactual.py` (import order and placement). The same 7 are on `v42-pick-r2`'s tip; main, `v42-cell`, `v42-present-env` and `v43-plan` are clean. This is a source-branch issue, reported here and not fixed on this branch.

## 5. The unload branches, predicted

`git merge-tree --write-tree HEAD v42-unload-r2` (read-only; nothing merged) at integration HEAD `0d4e1bc`:
- **The tip moved while this branch was built.** It was `beec8e8` when the work started and `376f5c6` (2026-12-09 13:18, "pilot 2 ... before launch") when checked, so the unload agent is still committing. Re-check at the tip you intend to merge.
- **No conflicts at `376f5c6`** (exit 0). The only file both sides touch is `docs/v4_2_targets.md`, which merges automatically: the unload's dated entries go under 4.3, between the pick's and the presentation's.
- **`v42-unload-r1`** (`8018ec7`, an ancestor of `-r2`) also merges cleanly.
- **When the unload locks:** its `cell_locks.yaml` entry will be a third v4.2 entry appended at the end, the same kind of conflict as the place and pick here. The learned-cell test's expected cells will then gain the unload, and the lock-problem test's "no lock" skill (the unload) will need another unlocked skill.
- **Not checked:** semantic breakage, which `merge-tree` cannot see. The unload's tests did not run against this tree.

## 6. For the user to decide before merging to main

1. **The presentation in the v4.2 cell.**
   - The learned presentation was stopped (`v42-present-env`, 2026-12-09), so the presentation will never get a lock.
   - `configs/v42_cells.yaml` (from `v42-cell`) still lists `present` as learned in `v42_seedS` and in every `loo_*` cell but `loo_present`. `evaluation/v42_cell.missing_locks()` requires every skill to be locked before any final shift.
   - As merged, the v4.2 cell's final shifts can never be allowed. Before the cell lock, decide how the cells treat the presentation: scripted in every cell, `loo_present` dropped or kept, and the guard's skill list. This branch changes none of it.
2. **CI lint.** CI runs `uv run ruff check .`, which fails on `probes/pk2_lift_counterfactual.py`, 7 errors that come from `v42-pick-r2`. Decide whether the pick branch fixes it, or a lint-only commit fixes it before main. As merged, main's CI would fail at its Lint step.
3. **Branches are still moving.**
   - `v42-unload-r2` moved during this work (`beec8e8` to `376f5c6`).
   - A pick one-shot on `cell_pick_stretch_v1` was running in the `v42-pick-r2` worktree while this branch was built. Its results will be a commit after `5c5a7de`, which this branch does not have.
   - Merging this branch as is would leave those commits for a later merge. Re-merge any branch whose tip moved, or merge each branch into main at its final tip.
4. **`v43-plan` is a proposal** (`docs/v4_3_plan.md`, awaiting your approval) with non-binding feasibility runs and a new env (`cell_schedule`). Decide whether it belongs on main before you approve it.
5. **The one edit outside the conflicts' entries:** the "Locked so far" sentence in `configs/cell_locks.yaml`'s header (section 2). Confirm or revert it.
6. **Dated docs left as written:**
   - `docs/v4_2_cell.md` (2026-12-08) says the pick is not locked and its environment code is only on `v42-pick-r2`. Both were true when written.
   - `docs/v4_2_targets.md`'s pick lock says "the pick joins the cell when that branch is merged".
   - Neither was reworded. Decide whether a dated note records the merge.
7. **Not run here:**
   - CI's `scripts/verify_install.py --steps 10000`. It takes training steps, which this branch's rules exclude.
   - Any cell shift or dry run of the final-shift launchers.
   - Any evaluation on a dev, final or stretch set.
