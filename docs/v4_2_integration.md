# v4.2 integration branch (merge prep)

*Branch `v42-integration` (worktree `~/projects/polypanda_integ`), from main `6f61c9e`, 2026-12-09. Merge preparation only: main untouched, nothing pushed, nothing merged into main. No evaluation on any dev, final or stretch set, no training and no dev read ran for this branch.*

## 1. What was merged

Each branch was merged with `--no-ff` at its tip at the time, in this order. Every merge is its own commit, and its message records the tip. Two branches moved after their first merge and were merged again at their new tips (rows 5 and 7).

| # | Commit | What | Branch tip | Conflicts |
|---|---|---|---|---|
| 1 | `b6b615b` | merge `v42-cell` | `40ce75a3c81bc3b5cfe5ec87ffb19aaeedbcd93d` | none |
| 2 | `e371d16` | merge `v42-pick-r2` | `5c5a7de8928267e69612daac7515f61ebd8fc556` | `configs/cell_locks.yaml`, `tests/test_cell_actors.py` |
| 3 | `29e24cb` | merge `v42-present-env` | `69f9a90a17a8f6a32f3b08f337bdf68f54ca7770` | none (`docs/v4_2_targets.md` and `control/cell_actors.py` merged automatically) |
| 4 | `0d4e1bc` | merge `v43-plan` | `ed806cfe3d770db898ffc1ca4c95bc5356292c0f` | none |
| | `e24cf95` | test fix: three `v42-cell` tests broken by the pick lock (section 3) | | |
| | `7db6c9a` | this document, first version | | |
| 5 | `b28ba5b` | re-merge `v42-pick-r2` (the stretch set's results, run once with the user's go; no code since the lock) | `838da4af9a9dc8840b1e2c85105e57bb7a722b46` | none |
| 6 | `75393b4` | lint only: `probes/pk2_lift_counterfactual.py` (section 4) | | |
| 7 | `35f0380` | re-merge `v42-cell` (the presentation scripted in every cell; the guard locks only skills some cell learns) | `658feeaa4af7ca22a4e81126a1fee333d33c54fb` | `tests/test_v42_cell.py` |
| | (this commit) | this document, updated | | |

**Not merged:** `v42-unload-r1` and `v42-unload-r2`. The unload is still to come: its rounds are still in progress there, and section 5 predicts the merge.

**`v43-plan` is merged but still a proposal** (`docs/v4_3_plan.md`), awaiting the user's approval (section 6).

No file mode changed in any commit (`git diff --cached --summary` checked before each).

## 2. Conflicts and how they were resolved

### Merge 2 (`v42-pick-r2` onto `v42-cell`): the two locks

The place lock (`v42-cell`, `3c51692`) and the pick lock (`v42-pick-r2`, `c780907`) were each added at the end of the same file, and each branch rewrote the same learned-cell test.

#### `configs/cell_locks.yaml`

- **Both locks are kept as each branch wrote them,** in date order: `place` (2026-12-04), then `pick` (2026-12-08). Each entry keeps its comment, run template, `doc` and per-seed sha256 prefixes exactly; `git diff` against each parent shows only the other branch's entry added. No hash was computed into the file, changed or "fixed".
- **The header comment came from `v42-cell`.** Git took it automatically, and it said "the pick ... not locked yet". Its "Locked so far" sentence now reads "the place (2026-12-04) and the pick (2026-12-08). The unload and the presentation are not locked yet". The rest of the header is `v42-cell`'s.
- **The lock code is the same on both branches.** `evaluation/test_cell.py`'s `load_locks`, `skill_record` and `lock_problems` read any number of skills from the table. `scripts/evaluate_pick_v42.py` reads only the `pick` entry. Neither needed a change to accept both entries.

#### `tests/test_cell_actors.py`

- `test_the_place_lock_is_the_one_docs_v4_2_targets_recorded` (`v42-cell`) and `test_the_pick_lock_is_the_one_docs_v4_2_targets_recorded` (`v42-pick-r2`) are both kept, exactly as written. Each checks its entry's run and every seed's prefixes against its lock section in `docs/v4_2_targets.md`.
- `test_the_learned_cell_takes_a_seed_a_seed_per_skill_and_leave_one_out` was combined:
  - A training seed's learned cell is now door, insertion, place and pick.
  - The place and the pick can each be swapped back to the script.
  - `parse_learned("2")` gives all four, and `parse_learned("place=0,pick=1")` is accepted.
- **Its "no lock" cases changed skill.** Each branch had used the other branch's skill as the unlocked one (`v42-cell` used the pick, `v42-pick-r2` the place). Both are locked here, so the cases now use the presentation, whose learned version was stopped. This includes the line `parse_learned("door=0,place=0")`, which git merged automatically from `v42-pick-r2` and which would no longer raise.
- `test_any_learned_slot_is_checked_against_its_locks_hashes` merged automatically from `v42-pick-r2`. It uses the unload as the skill with no lock.

#### `docs/v4_2_targets.md`

There was no textual conflict, here or in merges 3 and 5. The pick's dated entries (4.2: 2026-12-06 to 2026-12-09, now with the stretch set) and the presentation's (4.4: 2026-12-08 to 2026-12-09) sit in their own sections, each in date order and unchanged.

### Merge 7 (`v42-cell` at `658feea`): the guard's tests

`658feea` (on `v42-cell`, where the pick has no lock) rewrote the same three tests in `tests/test_v42_cell.py` that `e24cf95` had fixed for this tree (where the pick is locked). The combined tests describe this tree:

| Test | On the merged tree |
|---|---|
| `test_a_skill_not_locked_is_refused_or_stands_in_non_binding` | `v42_seed0` is refused for the unload alone (`seed 0 of unload (`); with `--candidates` only the unload stands in; the pick and place run their locks; the presentation is `script`, not a stand-in |
| `test_a_lock_joining_the_table_needs_no_change_and_a_candidate_takes_its_seed` | a fake unload entry joins the table, after which the v4.2 cell runs it and is binding (no stand-ins; the presentation scripted); an unload candidate takes its seed; the locked pick ignores its candidate |
| `test_the_final_shifts_are_refused_today` | the refusals include the unload, and neither the pick nor the presentation; `missing_locks()` is exactly the unload's entry |

`658feea`'s other changes merged without conflict: `configs/v42_cells.yaml`, `evaluation/v42_cell.py` (`learned_skills`, `loo_skills`), `scripts/run_v42_cell.py`, `scripts/v42_cell_report.py`, and `docs/v4_2_cell.md` section 9.

## 3. Tests

Every run was the full suite, serially, under `nice -n 19` (no xdist in the venv), in the worktree's own venv (`uv sync`; `external` and `runs` linked to the main checkout's, as in the other worktrees).

| At | Result | Time |
|---|---|---|
| `0d4e1bc` (merges 1-4) | **3 failed, 936 passed**, 7 warnings | 32 min |
| `e24cf95` (with the test fix) | **939 passed, 0 failed, 0 skipped**, 7 warnings | 30 min |
| `35f0380` (merges 5-7 and the lint commit) | **not completed:** stopped after 74 tests (74 passed, none failed) when the machine ran critically low on memory | 6 min |
| `778aeb9` (`35f0380` plus this document; the tree the stopped run was owed for) | **939 passed, 0 failed**, 7 warnings; exit 0 at 2026-12-09 15:00:30 | 30 min (1796 s) |

**The run at `778aeb9`** stands in for the stopped one. The coordinator ran it detached in the worktree, under the same conditions (`nice -n 19`, serial, no cacheprovider). Its log is `~/scratch/logs/v42_integration/pytest_778aeb9.log`. `778aeb9` differs from `35f0380` only by this document.

**Also at `35f0380`:**
- `tests/test_v42_cell.py`, the file merge 7 changed, passed alone: 18 passed.
- `ruff check .` is clean.
- The lock check and the guard check (section 4) ran.

**The 3 failures at `0d4e1bc`** were merge breakage, fixed in their own commit `e24cf95` (`tests/test_v42_cell.py` only):

| Test (from `v42-cell`) | What it asserted | Why it broke |
|---|---|---|
| `test_a_skill_not_locked_is_refused_or_stands_in_non_binding` | the refusal names "pick, unload, present", and the pick stands in as a non-binding candidate | the merged table has the pick's lock, so the message is "unload, present" and the cell runs the pick's lock |
| `test_a_lock_joining_the_table_needs_no_change_and_a_candidate_takes_its_seed` | adds a fake pick entry to the table, and a pick candidate takes the seed | the pick is locked, so the cell runs its lock and never its candidate (`KeyError: 'pick'`) |
| `test_the_final_shifts_are_refused_today` | "the pick is not locked" is among the final-shift refusals | it no longer is |

- **Each was true on `v42-cell`.** The three original tests pass at `40ce75a` (run from a `git archive` copy of that tip: 3 passed). They are a semantic conflict with `v42-pick-r2`'s lock, not a fault on either branch.
- **The guard code was not changed on this branch,** neither then nor in merge 7, which takes `658feea`'s guard as written.

**The 7 warnings:** gymnasium's env checker on infinite Box bounds (6, in `test_cartesian`, `test_cell_place`, `test_cell_schedule`) and a torch scalar-conversion warning in `test_door_bc`. None comes from the merge.

**Earlier skip now runs.** After merge 2, `tests/test_cell_actors.py` had 1 skipped test. `docs/v4_2_cell.md` names `v42-cell`'s one skip as the presentation's equivalence case ("its env is not on main"). With `v42-present-env` merged, the full runs have no skips.

## 4. Lock verification, the guard, imports and lint

### The locks

A read-only check of the merged `configs/cell_locks.yaml` against the locked runs under `~/projects/polypanda/runs` (the worktree's `runs` is a link to it, as in the other worktrees). It hashes files only: it loads no model and runs nothing. It uses:
- the repo's own checks, `evaluation/test_cell.skill_record` and `lock_problems` (the final-shift guard's check), for every skill and seed;
- the pick one-shot evaluator's `scripts/evaluate_pick_v42.lock_problems` for each pick seed;
- each v4.2 lock's `env_config.yaml` prefix, against the value its targets section records.

The script is not committed. It was run at `0d4e1bc` and again at `35f0380`, with the same output:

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

### What the guard refuses on the merged tree

This checks definitions only (`resolve`, `missing_locks`); no shift and no dry run ran.

- **The skills it still refuses: the unload alone.** `missing_locks()` is `['the unload is not locked (no entry in configs/cell_locks.yaml)']`.
- **The cells:** 16 (`fair`, then `v42`, `v41style`, `loo_pick`, `loo_unload` and `loo_place` for each of seeds 0-2). `learned_skills()` is pick, insertion, door, unload and place; `loo_skills()` is pick, unload and place.
- **Which cells resolve:** `fair`, `v41style_seedS` and `loo_unload_seedS` resolve binding. `v42_seedS`, `loo_pick_seedS` and `loo_place_seedS` are refused for the unload only ("no lock for training seed S of unload").
- **What the final shifts still need:** the unload's lock and the cell lock's visit times. The latter is the cell's own next step (`docs/v4_2_cell.md`).

### Imports

Each of these imports cleanly (checked at `0d4e1bc`):
- `scripts/run_v42_cell.py` (and its `--help`), `scripts/v42_cell_report.py`, `scripts/run_test_cell.py`, `scripts/fit_cell_visit_times.py`, `scripts/evaluate_pick_v42.py`, `scripts/pick_v42_report.py`, `scripts/evaluate_cell_present.py`, `scripts/v43_feasibility.py`;
- `evaluation/v42_cell`, `evaluation/test_cell`, `control/cell_actors`, `control/test_cell`;
- `environments/cell_pick`, `cell_present`, `cell_schedule`, `cell_unload` and `tasks` (18 tasks, `cell_present` registered once);
- `evaluation/cell_present`, `perception/presentation`, `training/fixed_eval`.

At `35f0380` the full suite (which imports the cell modules and `scripts/run_v42_cell.py` through `tests/test_v42_cell.py`) and the guard check above exercise them again.

### Lint

`ruff check .` is clean at `35f0380`. Before `75393b4` it reported 7 errors, all in `probes/pk2_lift_counterfactual.py` and all from `v42-pick-r2`. The fix was made on this branch, so `v42-pick-r2` keeps its code as at the lock. It is a lint-only commit:
- `import numpy as np, yaml, torch` is split into three sorted imports;
- the four imports that need the probe's `sys.path` entries stay after them, in the same order, marked `# noqa: E402`.

Nothing else changed: the two files' ASTs differ only in import order.

## 5. The unload branches, predicted

`git merge-tree --write-tree HEAD v42-unload-r2` (read-only; nothing merged) at integration HEAD `35f0380`:
- **The tip is `376f5c6`** (2026-12-09 13:18, "pilot 2 ... before launch"). It moved during this work (`beec8e8` at the start), so re-check at the tip you intend to merge.
- **No conflicts** (exit 0). The only file both sides touch is `docs/v4_2_targets.md`, which merges automatically: the unload's dated entries go under 4.3, between the pick's and the presentation's.
- **`v42-unload-r1`** (`8018ec7`, an ancestor of `-r2`) also merges cleanly.
- **When the unload locks:**
  - Its `cell_locks.yaml` entry will be a third v4.2 entry appended at the end, the same kind of conflict as the place and pick here.
  - The learned-cell test's expected cells will gain the unload, and the lock-problem test's "no lock" skill (the unload) will need another unlocked skill.
  - In `tests/test_v42_cell.py`, the three guard tests above name the unload as the one unlocked skill, so they will change again: with the unload locked, the guard refuses no skill.
- **Not checked:** semantic breakage, which `merge-tree` cannot see. The unload's tests did not run against this tree.

## 6. For the user to decide before merging to main

Settled since the first version:
- The v4.2 cell's presentation is scripted in every cell (`v42-cell` `658feea`, merged).
- The CI lint is clean (`75393b4`).
- The pick's stretch-set commit is merged (`b28ba5b`).
- The `cell_locks.yaml` header's "Locked so far" sentence is kept.

Still open:

1. **`v43-plan` is a proposal** (`docs/v4_3_plan.md`, awaiting your approval) with non-binding feasibility runs and a new env (`cell_schedule`). Decide whether it belongs on main before you approve it.
2. **Dated docs left as written:**
   - `docs/v4_2_cell.md` (2026-12-08) says the pick is not locked and its environment code is only on `v42-pick-r2`. Both were true when written.
   - `docs/v4_2_targets.md`'s pick lock says "the pick joins the cell when that branch is merged".
   - Neither was reworded. Decide whether a dated note records the merge.
   - Related: the kept `cell_locks.yaml` header still says the presentation is "not locked yet" and that the final shifts refuse "until each has its entry". Since `658feea` the presentation needs no entry. Its wording is left as is.
3. **The unload is still to come.** Merge it when its rounds are done, with the follow-ups in section 5. `v42-unload-r2` and any other branch that moves again should be merged at its final tip.
4. **Not run here:**
   - CI's `scripts/verify_install.py --steps 10000`. It takes training steps, which this branch's rules exclude.
   - Any cell shift or dry run of the final-shift launchers.
   - Any evaluation on a dev, final or stretch set.
