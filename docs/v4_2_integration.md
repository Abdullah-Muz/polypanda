# v4.2 integration branch (merge prep)

*Working notes from the v4.2 release, not a results page. They are kept as they were written. v4.2 was released on 2026-12-22; unticked boxes below are not open work. Paths under `~/` are on the author's machine and are not in this repository. For results, see [results.md](results.md#v42-the-test-cells-remaining-motion-jobs).*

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

## 7. Merge day (2026-12-22): stale wording (D4)

*Written 2026-12-22 on `v42-integration`, after the final results (`227433d`) and merge A (`a80e02e`), before the merge into main. A note only, as D4 decided (the user, 2026-12-10; `docs/v4_2_release_checklist.md` section 6): no old text is reworded, and no target, lock, cell, code or result changed. It is the dated note section 6, item 2 above asks about. Each item quotes the wording as it stands and says what holds now; where they differ, this section holds.*

1. **`configs/cell_locks.yaml`, its header** (kept at merge 2, section 2 above): "The unload and the presentation are not locked yet: the v4.2 cell's final shifts refuse to run until each has its entry (docs/v4_2_cell.md)".
   - **Now:** neither has an entry, and neither needs one. Since `658feea` (merge 7) the final-shift guard needs a lock only for the skills some cell learns, and the presentation is scripted in every cell. Under D6 (`87f65ef`, merged as `c7ab833`) the unload is scripted in every cell too.
   - The table's locks are the door, the insertion, the place and the pick. The final shifts ran with them, once, at the cell lock `27b1b08` (`docs/v4_2_cell.md` section 22).
2. **`docs/v4_2_targets.md` section 4.2, the pick lock's prerequisite** (2026-12-08): "the pick joins the cell when that branch is merged".
   - **Now:** it is merged. `v42-pick-r2` came into this branch at merge 2 (`e371d16`) and again at its stretch-set tip (merge 5, `b28ba5b`), with round 3's environment code and the pick's evaluators.
   - In the final shifts the pick ran its lock in every cell that learns it: `v42_seedS` and `loo_place_seedS`, for seeds 0-2.
3. **`docs/v4_2_cell.md` section 2, the locks table** (2026-12-08): "pick, unload, presentation | not yet | each joins in the same form when locked".
   - **Now:** the pick is locked (2026-12-08; its `pick` entry, item 2).
   - The presentation was never locked. It stays the fair cell's script in every cell (that document's section 9).
   - The unload was never locked. Its round 3 failed, and it stays the fair cell's script, the compliant pull, in every cell (section 16 there, D6).
   - The same section's "the presentation's env (`cell_present`) is only on `v42-present-env` today" is past too: it came in at merge 3 (`29e24cb`). The document's opening note ("until the pick, the unload and the presentation are locked") and section 0 ("when the pick, the unload and the presentation are locked") read the same way.
4. **`docs/v4_2_cell.md` section 6, step 1:** the skills' environment code and lock entries "on main" before the cell runs (and section 2's "Two prerequisites on main first").
   - **Now:** D3 holds. The cell ran on `v42-integration`, not on main: the development stage at `242ca0d`, the cell lock at `27b1b08`, and the final shifts at that commit.
   - Main has none of it yet. It gets this branch's tree when `v42-integration` is merged into main with `--no-ff`, after this note, so main's tree is the evaluated tree plus the docs, results and release scripts committed since the lock.
5. **`docs/v4_2_cell.md`, the cell counts.** Sections 0-8 say 19 cells and 190 shifts (section 0; section 6's run plan, 76 development and 114 final; section 8's tests). Section 9 (2026-12-09) says 16 cells and 160 shifts, and holds over sections 0-8.
   - **Now:** 13 cells (D6; section 16 there): `fair`, plus `v42`, `v41style`, `loo_pick` and `loo_place` for each of training seeds 0-2, with 13 fits.
   - Section 16's plan is 130 shifts: 52 development and 78 final. The final shifts as run were those 78: the 13 cells on seeds 2001-2006, 30 modules, svf (section 22 there).
   - Section 7's decision 3 still holds as decided, C4 and C5 on all three training seeds; under D6 that is 9 cells, not "15 cells".
6. **`docs/v4_2_release_checklist.md`** (2026-12-10 to 2026-12-20, merged with `v42-figures` at merge A):
   - **Section 0's boxes** from step 3 on are left unticked as written. The record is this branch's commits: the final shifts and the cell report in `227433d`; the packaging and `scripts/fetch_models.sh` (`TAG="v4.2"` and the archive's sha256) in `ed9c5c7`; the filled write-up and the C1 figure in their own commit. The tag and the release follow the merge into main.
   - **Section 5's note of 2026-12-12:** "14 of the 20 `TODO(v4.2 cell)` markers to remain after `--apply` (11 of 17 before)". **Now:** 18 of 24, as the same section's notes of 2026-12-19 and 2026-12-20 say, and as `tests/test_fill_v42_writeup.py` asserts.
   - **Section 0, step 10** names the release notes' drafts file `v4_2_release_drafts.md`. That file was revised outside the repository, and the release notes are drafted from a later file. No release-notes draft is in the repository.

**This document's own sections 1-6** date from 2026-12-09 (`778aeb9`, `93b8104`) and are left as written too:
- section 1's "Not merged" unload;
- section 4's 16 cells and its guard refusing the unload;
- section 5's prediction;
- section 6's open items.

Since then the unload's branch was merged with round 3 failed and no lock (`4e186f4`), D6 came in as `c7ab833`, and `v43-plan` stays on this branch (D1). Merges after `778aeb9` are not in section 1's table; each merge commit's message records its tip.
