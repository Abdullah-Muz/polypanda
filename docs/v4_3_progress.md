# v4.3 progress: the parts of phases 1 and 2 that do not wait for the v4.2 cell lock

*Branch `v43-dev` (from v42-integration 93b8104, with v43-plan a1e7a59 merged at 3b4d2db). Started 2026-12-10, under the user's authorisation to begin the lock-independent parts of phases 1-2 now ([v4_3_plan.md](v4_3_plan.md) section 13, the correction of 2026-12-10). Nothing here is a result: no baseline, target, training round or physics evaluation has run.*

## 1. Done

### Phase 1: the environment made proper (code, tests)

| What | Where | Plan |
|---|---|---|
| The scheduler's observation, **one builder for the model and the physics cell**: an abstract state (`SchedState`) from either cell, then one vector; the expected visit times from the cell's *believed* Timing (its fit), never the shift's drawn or perturbed times; the raw-observation ablation is the same vector without the last six | `scheduling/observation.py` | 4.3, decision 5 |
| The env: one episode a shift, one step a decision, 6 actions; **plain PPO with the env's fallback** (an invalid choice becomes the first valid tester, at a penalty, counted; the mask is offered but unused); reward minus the visit's time and the skip penalty | `environments/cell_scheduler.py` (`CellSchedulerEnv`, `CellSchedulerRawEnv`, `CellSchedulerConfig`), tasks `cell_scheduler` and `cell_scheduler_raw` | 4.1-4.4, decisions 5, 6 |
| **Training shifts** drawn from their seed: a cell (one Timing per cell, uniformly), a scenario (S-45 or S-v43), **20-60 modules**, S-v43's false-fail rate 2-10 %; **every robot time ×U(0.9, 1.1)** per group per shift (each tester's door, load, close, unload and camera trip; the drives; the fetches; the sorts); **a tester blocked part way in 0.2 of the shifts** (from the first decision after 20-80 % of the modules were taken; a module in it is lost, as behind a failed door) | `environments/cell_scheduler.py`, `scheduling/disturb.py` | decisions 7, 8; 2026-12-10 (2, 3) |
| **Evaluation shifts** (a set's): the cell's real timing unchanged, no block unless the set gives one (the stretch set's); final and stretch seeds refused unless asked (`held_out=True`); validation during training on its own stream, real timing, no blocks | `environments/cell_scheduler.py`, `scheduling/sets.py` | 2026-12-10 (2) |
| **The cells' Timing files read by path**: by cell name through the v4.2 cell lock (`configs/v42_cells.yaml` `cell_lock.visit_times`, checked by sha256 and source as the v4.2 final shifts check them), or by file; PLACEHOLDER fixtures refused outside tests | `scheduling/cell_timings.py`; fixtures `tests/data/placeholder_timing_{a,b}.json` (labelled PLACEHOLDER: copies of the headroom check's v4.1 fits) | 4.5, 5.1 |
| **The training config through `scripts/train.py`**: the env config (every cell of decision 8 by its cell-lock name; it refuses to build until the cell lock lists them) and the PPO config (the prototype's settings, 5 M steps; **not a round's config yet**: round 1's is this one reviewed and copied, committed before it trains); the same for the raw ablation | `configs/cell_scheduler_v1.yaml`, `configs/cell_scheduler_ppo.yaml`, `configs/cell_scheduler_raw_v1.yaml`, `configs/cell_scheduler_raw_ppo.yaml` | 4.5 |
| A model policy as a dispatch rule (`ModelPolicyScheduler`), for paired comparisons with the rules on the same shifts | `environments/cell_scheduler.py` | 6 |

The feasibility prototype (`environments/cell_schedule.py`, `scripts/v43_feasibility.py`, `tests/test_cell_schedule.py`) is kept unchanged, as the record of section 10.

### Phase 1: the sets (drawn, digests committed)

**A model set is seeds and lengths only, independent of the Timing files** (verified): every draw of a model shift (`scheduling/cell.Shift`: families, test-time deviations, badness, camera rejects, false-fail draws, the robot's time quantiles) comes from `default_rng([seed, 4300])` in an order that does not depend on the cell; a cell's Timing only maps the draws onto times and outcomes (common random numbers). `tests/test_v43_sets.py` checks it: the same set shift under two different Timings has the same families, deviations and false-fail draws. The stretch set's blocks are drawn from each shift's seed (as training's), also without a Timing. So the cell lock's files change no digest, and the sets were drawn now. **Nothing has been run on the final or stretch sets.**

| Set | File | Shifts | Seeds | Blocked | Digest |
|---|---|---|---|---|---|
| dev | `eval_sets/scheduler_dev_v1.json` | 500 × 30 modules, 500 × 40 | 2,100,000-2,100,499; 2,110,000-2,110,499 | none | **2d2b43967615** |
| final (held out) | `eval_sets/scheduler_final_v1.json` | 2,000 × 30, 2,000 × 40 | 2,200,000-2,201,999; 2,210,000-2,211,999 | none | **f994d06b39d1** |
| stretch (held out) | `eval_sets/scheduler_stretch_v1.json` | 200 × 120 | 2,300,000-2,300,199 | 39 of 200 | **ca9e64dde066** |

Streams: training 1,000,000-1,999,999; validation during training 2,000,000-2,099,999. None overlaps a set, the headroom check's seeds or the prototype's. The judged scenarios, the cell and the false-fail rate (S-v43 at 5 %, with 2 % and 10 % reported) are applied when a set is run, the same for every policy; the stretch set's sensitivity settings (tests with CV 15 %, testers ±25 %) likewise.

### Phase 2: the scheduler in the physics cell (code, tests)

| What | Where |
|---|---|
| `TestCellController(scheduler="policy", policy=..., visit_times=...)`: a **pluggable scheduler** (`CellScheduler`: anything with `choose(ctl)`; a `predict(obs, mask)` callable; or a trained run "run:<dir>[@final]", loaded with its normalization, the raw ablation's run fed the raw observation). lw and svf are the controller's own code, unchanged; the only changes to their path are the `SCHEDULERS` tuple, svf's visit-times check shared with "policy", and run_shift's "wait at a running tester" for any non-lw scheduler | `control/cell_scheduler.py`; `control/test_cell.py` (additive); `evaluation/test_cell.run_shift` (`policy`, passed through) |
| **The decision log** (`ctl.decisions`, and run_shift's "decisions" only with "policy"): per decision the time, the robot's place, the abstract state, the observation, the mask, the action, whether it was valid, the tester and whether it was waited at, **svf's choice in the same state**, and the controller's raw readings | `control/cell_scheduler.py` |
| The video recorder's scaffolding: frames every N control steps from the cell's own model off-screen, captioned with what runs and **whether it is learned or scripted** (the presentation is labelled scripted, amendment 1), with the scheduler's last decision; measures only; MP4 writing (imageio, the `media` group) | `visualization/cell_video.py` |

**The reference shifts** (`tests/data/v43_reference_shifts.json`, by `scripts/v43_reference_shifts.py`, run at 3b4d2db before any controller change): two 3-module shifts at development seed 4, v4.1's scripted cell with lw (fingerprint `e28a72d7902eae96`, 274.4 s) and the v4.2 fair cell with svf (`439b0b23930090e2`, 194.0 s; visit times the headroom check's fit of v4.1's scripted cell, the file the svf tests use). The previous session's reference shift was not found on disk (WSL's restart cleared its temporary files), so it was regenerated.

### Tests

39 new tests, all passing; the **full suite at 2efb269: 978 passed** (939 at v42-integration 93b8104, plus these 39), 36 min, serial, `nice -n 19`, MUJOCO_GL=egl.

| File | Tests | What they show |
|---|---|---|
| `tests/test_cell_scheduler_env.py` | 26 | the Gymnasium API and the registry; a given (set) shift is exactly the model's shift under svf, srt, cyc and svf-bat, return minus the makespan, both scenarios and both fixture cells; the six expected visit times are svf's numbers at every decision; no hidden draw and no perturbed time reaches the observation; the fallback and its penalty; the training draws (20-60 modules, both scenarios, false fails 2-10 %, factors in [0.9, 1.1], blocks in 0.17-0.23 of 2,000 shifts, a function of the seed); random play finishes every kind of training shift; the perturbation per group; the block window; a blocked tester never served after its block and flagged, under svf, lw, rnd and ect-bat; the model policy rule plays like the env; the raw ablation is the observation without its last six; held-out seeds refused; PLACEHOLDER fixtures refused outside tests; the committed config needs the cell lock (and a test's own cell lock is checked by sha256); **a 2,048-step PPO smoke run through `scripts/train.py`**, its run loaded as the physics cell's policy |
| `tests/test_v43_sets.py` | 7 | the committed sets are the draw (digests above); the approved sizes; seeds apart from every other stream; seeds-only, independent of the Timing; an edited set refused |
| `tests/test_cell_scheduler.py` | 4 | the option (checks, a custom CellScheduler plugs in); **the reference shifts reproduce bit for bit** (v4.1 lw, v4.2 fair svf); **a policy through `scheduler="policy"` plays svf's fair shift bit for bit**, every decision logged with svf's choice beside it; **observation equivalence** at every decision of that physics shift (observation, mask and abstract state from the model rebuilt from the raw readings) |
| `tests/test_cell_video.py` | 2 | the captions (learned, scripted, the presentation scripted, the pneumatic lid's cell signal); a smoke clip (12 s of a 1-module shift, 160 × 90) recorded with the shift's logs and final state exactly as without the recorder |

The physics tests ran 3 shifts of 3 modules and 2 short partial shifts (about 6 minutes in all), nothing more.

## 2. Waiting for the v4.2 cell lock

| What | Exactly which inputs it needs |
|---|---|
| **Training** (3 seeds × at most 3 rounds; the raw ablation, 1 seed) | the cell lock's **visit-times files**: `configs/v42_cells.yaml` `cell_lock.visit_times`, an entry (file, sha256) for each cell of decision 8 that `configs/cell_scheduler_v1.yaml` names: `fair`, `v42_seed0-2`, `v41style_seed0-2` (if the cell lock fits the leave-one-out cells too, whether to add them is a small decision then); plus the approved `v4_3_targets.md` and round 1's config committed |
| **The baselines** on the dev set (section 6: svf with each cell's times, lw, srt, ect, cyc, rnd, the `bat` variants, svf without one tester, the 8- and 32-future look-aheads on a 200-shift subset, the offline best) and **the bar** per cell (decision 4) | the same Timing files (the model of each cell); the code for "svf without one given tester" (decision 4's candidate) is written (corrected 2026-12-11; this row was written before it): `scheduling/rules.SvfWithout` (b3a5436, v43-eval), run by `scripts/v43_baselines.py` as `svf-{imm,bat}-no{A,B,C}` (default players), the three `imm` ones bar candidates (`v43_eval.BAR_CANDIDATES`) and in the launcher's smoke; tested on the PLACEHOLDER fixtures only (`tests/test_v43_eval.py`, `tests/test_v43_tools.py`), never on a real Timing |
| **`v4_3_targets.md`** (the bars, the sets' digests above, the baselines, for the user's approval) | the baselines |
| **The physics development shifts** (2 per seed, seeds 100-101) and the **gap check** | the locked scheduler, the v4.2 skills' locks, the cells' Timing files (the policy's believed times); a runner for v4.3's physics shifts (`scripts/run_v42_cell.py` runs svf only: its final guard requires it) |
| **The video** (phase 5) | the locked scheduler and the v4.2 cell's locks; training seed 0; a development seed |

Nothing in phases 1-2 that is done above uses a real Timing file of the v4.2 cells.

## 3. Choices made while building, for the user's review

None changes a decision; each fills a detail the plan left open, and each is one config value or a few lines to change before training.

**Approved by the user on 2026-12-10, as recommended** (recorded in [v4_3_plan.md](v4_3_plan.md) section 13, "five build choices"), with one change to the training cells (marked below).

- **The stretch set's blocked share: 0.2**, as training's (the user said "some"); 39 of its 200 shifts drew a block. *Approved.*
- **S-v43's false-fail rate in training: uniform in 2-10 %** per shift, so the one policy covers the judged 5 % and the reported 2 % and 10 %. *Approved.*
- **The timing perturbation's groups:** one factor per tester (its door, load, close, unload and camera trip), one for the drives, one for the fetches, one for the sorts; the modules' shares (bad, camera rejects, not seated) unchanged. *Approved.*
- **A block's moment:** after 20-80 % of the shift's modules have been taken off the conveyor; a module in the blocked tester then is lost (not judged), as behind a physics door that failed.
- **The training cells:** the fair cell and the v4.2 and v4.1-style cells per training seed (decision 8's list); the leave-one-out cells are left out unless the user wants them. *Approved with a change: the leave-one-out cells' fits join the training cells, for training only* (`configs/cell_scheduler_v1.yaml` and `_raw_v1.yaml` list `loo_{pick,unload,place}_seed0-2`; building the env then needs their cell-lock entries too). Evaluation stays on the planned cells (fair, v42 and v41style per seed). If the unload stays scripted, `loo_unload` does not exist: its three names are removed from the training configs in an explicit, committed edit (the env refuses any listed cell the cell lock lacks; nothing is dropped silently).
- **The PPO settings** are the feasibility prototype's (one env, MLP 64 × 64, γ 0.999, entropy 0.01, no normalisation), unchanged; round 1's config is fixed when it is committed. *Approved.*

## 4. Files to re-merge with v42-cell

*As of 2026-12-10; the trial re-merge of 2026-12-11 (section 5) supersedes it.*

v42-cell is changing (a belief-recording fix for learned grips: `cell_actors.py`, `test_cell.py`, `tray_place.py`, `workcell.py`). Of the files v43-dev changes, **one is also being changed on v42-cell**:

- `src/polypanda/control/test_cell.py`: v43-dev's edits are small and apart from v42-cell's (its uncommitted hunks are in `__init__` at the in-hand beliefs and near `belief_in_hand`): the `SCHEDULERS` tuple; the class attribute `policy`; the `policy` argument and its docstring; the visit-times check for "svf" and "policy"; `decisions` in `_reset_logs`; one branch in `choose`; `!= "lw"` in `run_shift`.

Also changed here, not touched on v42-cell today, but shared cell code that later v4.2 work may touch: `src/polypanda/evaluation/test_cell.py` (`run_shift`: the `policy` argument, its config entry and the decision log, only with "policy"), `src/polypanda/environments/tasks.py` (two tasks added), `docs/v4_3_plan.md` (section 13 additions). Everything else is new files. After a re-merge, `tests/test_cell_scheduler.py` (its reference shifts) shows whether lw and svf still reproduce bit for bit; if v42-cell changes the fair cell's own behaviour, the reference shifts are re-run on the merged base first, as `scripts/v43_reference_shifts.py` says.

## 5. The trial re-merge with v42-cell (2026-12-11)

*A trial, so that the real re-merge after the v4.2 cell lock is mechanical. Done in throwaway worktrees on throwaway local branches (`v43-trialmerge-20261211`, `v43-trialmerge-20261211-b`, from v43-train-ready cfcdddc); nothing was merged into a real v4.3 branch, nothing pushed. Section 4 above is the list as of 2026-12-10; this section supersedes it.*

**The bases.** v43-dev was cut from v42-integration 93b8104. The merge base of v43-train-ready and v42-cell is **658feea** (v42-cell's tip when v42-integration last merged it, 35f0380); 93b8104 is not in v42-cell. v42-cell 50d5bc4 is 10 commits past 658feea (`git log 658feea..50d5bc4`): the in-hand belief at learned grips (48106ed), the learned place's input clamp (ed27f24), the place-gap decision rule, replay probe and results. The outcome-B contingency 87f65ef (branch v42-cell-unload-scripted, "only if the unload's round 3 fails") is one commit on top of 50d5bc4.

### 5.1 v42-cell 50d5bc4: no conflict

`git merge --no-ff 50d5bc4` (trial commit 1c4a590) auto-merged the two files both sides changed, `src/polypanda/control/test_cell.py` and `src/polypanda/control/cell_actors.py`; `git merge-tree --write-tree v43-train-ready 50d5bc4` agrees (exit 0). The hunks are apart: v4.3's are the `SCHEDULERS` tuple, `policy`, the decision log, one branch in `choose` and `run_shift`'s wait (section 4); v42-cell's are `grip_aims`, `cell.on_attach = self._on_attach` in `__init__`, `_on_attach` and `grip_aim` in `test_cell.py`, and `gripping` around PolicyPick's and PolicyUnload's runs in `cell_actors.py`. It also brings `tray_place.py` and `workcell.py` (the `on_attach` hook), three new test files (`test_grip_beliefs.py`, `test_place_clamp.py`, `test_place_gap_replay.py`), two probes and `results/v4/v42_cell/place_gap/`.

Tests on the merged tree (`nice -n 19`, one thread, `MUJOCO_GL=egl`, 11 min 11 s, the seven `tests/test_v43_*.py` files, `test_cell_scheduler_env.py`, `test_cell_scheduler.py`, `test_cell_video.py`, `test_test_cell.py` and `test_grip_beliefs.py`): **152 passed, 1 failed**, `tests/test_v43_cell_guard.py::test_the_development_shifts_dry_run` (`FileNotFoundError: [Errno 2] No such file or directory: 'runs/cell_pick_r3_seed0/final_model.zip'`). That failure is the trial's environment, not the merge: the trial worktrees have no `runs` link (not made, to stay off the running training's directory), and the same test fails the same way on unmerged v43-train-ready cfcdddc in a worktree without the link (1 failed, 6 passed). **`tests/test_cell_scheduler.py` passes: the reference shifts (v4.1 lw, v4.2 fair svf) still reproduce bit for bit**, and a policy through `scheduler="policy"` still plays svf's fair shift bit for bit, with v42-cell's `on_attach` in.

### 5.2 87f65ef (outcome B: the unload scripted): one v4.2 conflict, then the planned v4.3 edit

`git merge-tree --write-tree v43-train-ready 87f65ef`: **CONFLICT (content) in `tests/test_v42_cell.py`**, four hunks; `cell_actors.py` and `test_cell.py` auto-merge. The conflict is between two v4.2 lines: v42-integration's e24cf95 ("the pick is locked in the merged tree", already in v43) and 87f65ef's edits, written on v42-cell where the pick is not locked. In the merged tree the pick is locked **and** the unload scripted, so every slot the v4.2 cell learns (pick, insertion, door, place) is locked. Trial resolution (commit 9b804c5 on `v43-trialmerge-20261211-b`): in `test_a_skill_not_locked_is_refused_or_stands_in_non_binding` the gap is made by taking the pick's lock out of the table (`locks=no_pick`; refused, then the pick's `script` candidate non-binding; with the table as committed, v42_seed0 is binding); in `test_a_lock_joining_the_table_needs_no_change_and_a_candidate_takes_its_seed` the pick's lock is taken out and put back, the candidate shown with `locks=no_pick`; in `test_the_final_shifts_are_refused_today` nothing is unlocked (`missing_locks() == []`), only the cell lock's visit times are missing. With it, `tests/test_v42_cell.py`: **17 passed, 1 failed**, `test_the_final_shifts_are_refused_today`, `FileNotFoundError: ... 'runs/cell_pick_r3_seed0/final_model.zip'`. That failure is the trial's environment, as in 5.1: with no `runs` link the runner's dry run cannot hash a locked run before refusing; the same test fails the same way on the 50d5bc4 trial (`'runs/insertion_ppo_r2_seed2/final_model.zip'`) and needs the link, as every worktree of this repository has. If v42-integration has resolved this conflict by the time v4.3 re-merges, its resolution is taken instead.

The v4.3 side with 87f65ef, as designed (amendment 2; [v4_3_training_readiness.md](v4_3_training_readiness.md) section 4): before the explicit edit, `tests/test_v43_training_cells.py` and `tests/test_v43_training_ready.py` give **9 failed, 14 passed**, the preflight's NOT READY naming the edit ("remove them from configs/cell_scheduler_v1.yaml and configs/cell_scheduler_raw_v1.yaml in an explicit, committed edit"). The edit (trial commit f3ba7c5: the line `loo_unload_seed0, loo_unload_seed1, loo_unload_seed2,` deleted from both configs) makes `tests/test_v43_training_cells.py` pass (3), but **`tests/test_v43_training_ready.py` still fails 7 of 20**: its fixture cell locks are built from the repository's `configs/v42_cells.yaml` and assert the outcome-A state (`'visit times: 16 of 16 cells good'`, `'the unload is not locked'`, `'loo_unload_seed0: no visit times'`). Under outcome B those tests needed rewriting (or making independent of the outcome); not done in the trial. Done since, independent of the outcome: section 5.4.

### 5.3 The real re-merge, step by step

1. Merge the branch that carries the v4.2 cell lock (the user's call: v42-integration after the lock) into v43-train-ready. Expect `test_cell.py` and `cell_actors.py` to auto-merge as in 5.1.
2. Outcome B only: `tests/test_v42_cell.py` conflicts as in 5.2 unless v42-integration already resolved it; take v42-integration's resolution, else the trial's (9b804c5). Then the explicit commit removing `loo_unload_seed0-2` from both training configs (f3ba7c5's one line each). No test needs rewriting (section 5.4): until that commit `tests/test_v43_training_cells.py` and `tests/test_v43_training_ready.py::test_the_tree_is_one_outcome_in_every_file[B]` fail, after it they pass. f3ba7c5 deletes only the cell line; the configs' comments ("remove its three names here") then describe an edit already made, so the real commit may reword them (the user's call). Then `loo_weight`'s shares are the "7 + 6" column of the readiness doc's section 3 (a).
3. Make sure the worktree has the `external` and `runs` links, then run (`nice -n 19`, one thread, `MUJOCO_GL=egl`) the v4.3 test files, `tests/test_cell_scheduler.py`, `tests/test_test_cell.py`, `tests/test_grip_beliefs.py` and `tests/test_v42_cell.py`.
4. If `tests/test_cell_scheduler.py`'s reference shifts no longer reproduce (v42-cell's `on_attach` now runs at every verified grip, scripted ones included), re-run `scripts/v43_reference_shifts.py` on the merged base first, as section 4 says; in the trial they reproduced (5.1).
5. `uv run python scripts/v43_train_preflight.py` until READY (readiness doc section 5).

### 5.4 The v4.3 tests made independent of the outcome (2026-12-11)

*Commits 93288ec (the tests) and 9f2db30 (the raw ablation's launcher, [v4_3_training_readiness.md](v4_3_training_readiness.md) section 5) on v43-train-ready. Checked on both shapes; the B shape is a throwaway branch, merged into nothing.*

**`tests/test_v43_training_ready.py`.** The fixture cell locks no longer copy the repository's definitions as they are. `case_definitions` builds each case of the unload from them, whichever outcome the tree is in: `learned` (the v4.2 cell, loo_pick and loo_place learn the unload; loo_unload defined; the unload's entry in the lock table), `scripted` (no cell learns it; no loo_unload; no unload entry), `scripted_kept` (scripted, loo_unload still defined). The copied training configs name `loo_unload_seed0-2` or not by adding or deleting their one line as text (comments and markers kept; checked through yaml). So the preflight's tests check the same numbers on both trees: 16 cells and 50.9 % / 49.1 % in the learned case, 13 cells and 60.9 % / 39.1 % after the explicit edit. The repository's own state is read from the tree (`tree_outcome`: A if the v42 cell in `configs/v42_cells.yaml` learns the unload, else B):
- `test_the_tree_is_one_outcome_in_every_file[A]` and `[B]` (the case of the other outcome skipped, by name) check that outcome in every file: the definitions, the lock table (B: no unload entry), both training configs' cells (the 16 or the 13, also equal to the preflight's `expected_training_cells`) and their mix at `loo_weight` 0.75. A tree half way (definitions B, configs still naming loo_unload) fails here.
- The preflight on the repository takes its cells from the configs and the definitions (equal to that outcome's list). It checks that every cell the cell lock lacks is named, the unload's note (learned or SCRIPTED), the "the unload is not locked" line (only under A without the lock entry) and the mix line.
- `test_the_fixture_cases_are_the_same_from_either_tree` (3 cases) checks each case's skill sets as written, and that the case is the same when built from the other outcome's definitions.

25 tests (20 before). Mutations checked on the B tree (each reverted after): the explicit edit undone in one config (3 tests fail), `loo_pick_seed1` dropped from the raw config (5), `loo_weight` 0.5 in the main config (2), loo_unload defined again while the v42 cell learns no unload (2).

**One more outcome-dependent test**, found by running the other v4.3 files on the B tree: `tests/test_v43_cell_guard.py::test_the_final_guard_is_v42s_plus_v43s` deleted the unload's lock and expected "the unload is not locked". Outcome B never says that, because no cell learns the unload (`assert False`, line 110). It now takes out each skill some cell learns, as the tree's definitions have them, one at a time.

**Pass counts.** `nice -n 19`, one thread, `MUJOCO_GL=egl`. Files: `test_v43_training_ready.py`, `test_v43_training_cells.py`, `test_v43_cell_guard.py`, and `test_v43_tools.py` without the four tests that use its smoke fixture (that fixture trains 2,048 PPO steps):

| Tree | Result |
|---|---|
| A: v43-train-ready (the working tree of 9f2db30) | **42 passed, 1 skipped** (`[B]`), 34.6 s |
| B: throwaway `v43-trialmerge-20261211-c`: f3ba7c5, then v43-train-ready 18f8774 merged (5f3cec8), then 93288ec and 9f2db30 cherry-picked (e1e9539, 568804a) | **40 passed, 1 skipped** (`[A]`), **2 failed**, 31.2 s: `test_v43_cell_guard.py::test_the_final_shifts_are_refused_today` and `::test_the_development_shifts_dry_run`, both `FileNotFoundError: [Errno 2] No such file or directory: 'runs/cell_pick_r3_seed0/final_model.zip'` (the trial worktree has no `runs` link, as in 5.1 and 5.2) |

The B tree has no `.venv`, so it ran with the v43-train-ready worktree's interpreter, `PYTHONPATH` set to its own `src`, and `V43_PY` set for the launchers. Before the change, on the same B tree: `test_v43_training_ready.py` 7 failed and 16 passed with `test_v43_training_cells.py` (as in 5.2), and `test_the_final_guard_is_v42s_plus_v43s` failed.
