# v4.2 cell runs: readiness for either outcome of the unload's round 3

*Working notes from the v4.2 release, not a results page. They are kept as they were written. v4.2 was released on 2026-12-22; unticked boxes below are not open work. Paths under `~/` are on the author's machine and are not in this repository. For results, see [results.md](results.md#v42-the-test-cells-remaining-motion-jobs).*

*Branch `v42-integration-dryrun2` (worktree `~/projects/polypanda_intdry2`), 2026-12-10. This is a throwaway rehearsal of [the release checklist](v4_2_release_checklist.md) (on `v42-release-prep` `0904013`), sections 1-3. It was prepared while unload round 3's pilot (`cell_unload_r3b_pilot_seed0`) was still training.*

*Nothing ran: no development shift, no final shift and no one-shot, and no GO marker was made. The real `v42-integration` (`93b8104`, `~/projects/polypanda_integ`) was not touched. Nothing was pushed, tagged or merged into main. No target changed.*

*2026-12-11, about 20:30 (REHEARSAL): re-checked at the evening tips (`v42-unload-r2` `976a72e`). Sections 2.2 and 3.2 hold unchanged; see section 8.*

*2026-12-11, about 23:05: `v42-integration` is now `1df3e49` (two CI test fixes), and the prepared resolutions carry its skip guard. Sections 2.2 and 3.2 still hold; see section 9.*

*2026-12-12 (outcome B, the release checklist's outcome S): round 3 failed, so section 2 (outcome A) does not apply. Section 3.2's steps 1-4 are committed on `v42-integration`: `4e186f4` merges `v42-unload-r2` `049f66c`, `c7ab833` merges `v42-cell` `87f65ef`, and then come the lint commit `22d1e02` and the dated targets note `d8505b0`. What is left starts at step 5. The release's remaining order is in [the release checklist](v4_2_release_checklist.md), section 0.*

*2026-12-12, afternoon: step 6's development launch (08:39:44, at `d8505b0`) is void, and the stage reruns in full at the fixed commit; see section 10.*

## 1. The dry-run merge (checklist steps 3 and 4)

**Base: `v42-integration` `93b8104`, not main.**
- The checklist merges into `v42-integration`, and main `6f61c9e` is its ancestor.
- Steps 1 and 2 are no-ops: `v42-pick-r2` `838da4a` and `v42-present-env` `69f9a90` are already merged at those tips.
- `v43-plan` has moved from the merged `ed806cf` to `a1e7a59`, a docs-only change (`docs/v4_3_plan.md`, +14). Re-merging it changes no cell code.

| Step | Merge (`--no-ff`, full tip SHA in the message) | Commit | Conflicts |
|---|---|---|---|
| 3 | `v42-unload-r2` `f611456651d9ffbdf1ab50adb5ad22cb1d7060ea` | `4cc6a76` | none. `docs/v4_2_targets.md` auto-merged (the unload's dated entries at the end of 4.3) |
| 4 | `v42-cell` `50d5bc48f80a90647394848f9fecc4f52b0fa94e` | `c9607fc` | none. `src/polypanda/control/cell_actors.py` auto-merged: integration's `PolicyPresent.begin` and its `judged` keys kept, the cell's `PolicyPlace` clamp added beside them, and `belief_in_hand` unchanged in name (checklist 2.4's predicted conflict did not occur) |
| lint | `probes/ur3_centre_inert.py` (from `v42-unload-r2`): ruff E741 and I001 | `0bf3f6f` | a lint-only commit, as integration's `75393b4` |

- **File modes:** no mode change in either merge (`git diff --cached --summary`: only `create mode 100644`).
- **Literally from main** (`git merge-tree`, refs untouched): main + unload + cell also merge with no conflict. That tree lacks the pick's lock and integration's own commits, so the cell could not run on it.

**Tests at `c9607fc`** (`nice -n 19`, 4 pytest processes, the test files split into 4 shards; log `~/scratch/logs/v42_intdry2/c9607fc/`):
- `uv run ruff check .`: the 2 errors above, then clean at `0bf3f6f`.
- The full suite (93 files): **1018 passed, 0 failed, 0 skipped** (shards of 312, 274, 224 and 208), 12 min of wall time at 16:48-17:00 beside the pilot.
- `0bf3f6f` changes one probe only and is lint-only, so the suite was not rerun there.

## 2. Outcome A: round 3 locks a learned unload (16 cells)

### 2.1 What the unload's lock must bring (the unload agent's lock commit, on `v42-unload-r2`)

`docs/v4_2_targets.md` 4.3's lock entry, and this entry appended at the end of `configs/cell_locks.yaml`. The run is variant B's (the targets: "So is the variant: B"), **with its second pilot's cost: the `r3b2` names** (updated 2026-12-11: pilot 1 was NO-GO, and the seeds are `cell_unload_r3b2_seed{s}`; `docs/v4_2_unload_r3.md` sections 9-11 on `v42-unload-r2`).
- The entry is printed by `~/scratch/logs/v42_unload_r3/prep/fill_unload_lock.py` from the verdict JSON. Only the prefixes, the training commit and the date are unknown today.
- As in the pick's entry, there is no lock commit SHA, because a commit cannot name itself.
- This was rehearsed end to end on the throwaway branch `v42-rehearsal`, 2026-12-11, with round 2's checkpoints as stand-ins.

```yaml
# v4.2's unload lock (<date>): round 3's final checkpoint per seed (variant B with its second
# pilot's cost), trained at <training commit>
# from configs/cell_unload_ppo_r3b2.yaml on configs/cell_unload_r3b2.yaml; the prefixes computed
# from runs/ for the lock (docs/v4_2_targets.md records the same).
unload:
  run: "runs/cell_unload_r3b2_seed{seed}@final"
  doc: "docs/v4_2_targets.md, #### The unload lock (<date>, approved by the user)"
  seeds:
    0: ["<model sha256[:16]>", "<vecnormalize sha256[:16]>"]
    1: ["...", "..."]
    2: ["...", "..."]
```

**No other configuration changes.**
- `configs/v42_cells.yaml` already learns the unload in `v42`, `loo_pick` and `loo_place`, and has `loo_unload`.
- Its `candidates: unload: script` is never used once the lock is in the table.
- The cell runs the unload through `PolicyUnload` with the run's own `env_config.yaml`. Checked on this tree: round 3 pilot's `env_config.yaml` (`CellUnloadConfig`, `reward.centre` 0 after `for_evaluation()`) and round 2's both load, and their env builds.

### 2.2 Merging it into `v42-integration`

1. `git merge --no-ff v42-unload-r2` (its lock tip). **`configs/cell_locks.yaml` conflicts** (add/add at the end of the file, checklist 2.2).
   - Keep `place`, `pick`, `unload` in date order, each entry byte for byte. Leave the header unchanged (D4's one dated note covers it).
   - `docs/v4_2_targets.md` auto-merged at `f611456`. If it conflicts at the lock tip, keep both sides' dated entries by date, verbatim.
2. `git merge --no-ff v42-cell` (its tip; `50d5bc4` today). This was clean in the rehearsal.
3. The lint commit for `probes/ur3_centre_inert.py`, unless the unload branch fixed it.
4. **The tests' commit** (as `e24cf95`). The tests name the unload as the one unlocked skill. The rewritten files are ready in `~/scratch/logs/v42_cell_final/resolutions/A/tests/`:
   - `test_v42_cell.py`: every learned skill is locked, so the v4.2 cell resolves binding. The refusal examples take the unload out of the table. `missing_locks() == []`, and the guard refuses only for the cell lock's visit times.
   - `test_cell_actors.py`:
     - a seed's learned cell (and `parse_learned`) now includes the unload;
     - the "no lock" example becomes the presentation;
     - new: `test_the_unload_lock_is_the_one_docs_v4_2_targets_recorded`. It looks for the heading `#### The unload lock` and the prefixes. **Adjust the test to the lock's committed text, never the reverse.**

   Copy them over the merged files, then `git diff` them: the only changes are the ones above, and the base is `93b8104`'s files, so check the diff before you commit.
5. Run the checklist's section 3 tests, the full suite and the lock check. `launch_cell_A.sh dev --dry-run` runs the lock check: every learned skill's lock for seeds 0-2 against `runs/`, by sha256.

**Rehearsed on this tree, uncommitted and then restored.** Round 2's checkpoints stood in for the lock (`runs/cell_unload_r2_seed{s}@final`, their real prefixes; a stand-in, never a lock). The files run were `tests/test_v42_cell.py`, `test_cell_actors.py`, `test_cell_learned.py` and `test_unload_v42_oneshot.py`, the only ones that read the lock table. Logs: `~/scratch/logs/v42_intdry2/rehearsal_A/`.
- **With the merged tests: 5 failed, 56 passed.** These are the failures the entry causes:
  - `test_v42_cell.py`: `test_a_skill_not_locked_is_refused_or_stands_in_non_binding`, `test_a_lock_joining_the_table_needs_no_change_and_a_candidate_takes_its_seed` and `test_the_final_shifts_are_refused_today`;
  - `test_cell_actors.py`: `test_the_learned_cell_takes_a_seed_a_seed_per_skill_and_leave_one_out` and `test_any_learned_slot_is_checked_against_its_locks_hashes`.
- **With the prepared files: 61 passed, 1 failed.** The one failure is the new `test_the_unload_lock_is_the_one_docs_v4_2_targets_recorded`, as it must fail here: the stand-in is round 2's run, and there is no lock text in the targets. Ruff is clean.
- **`launch_cell_A.sh dev --dry-run`** on that tree:
  - **passed** the lock state (16 cells; every learned skill's checkpoint for seeds 0-2 matching its entry by sha256), EGL, no stale results, and `dev_cell_v42.sh --dry-run` for all 16 cells;
  - **refused**, as it must, for the missing marker and the dirty tree.

### 2.3 Launch sequence (A)

1. On `v42-unload-r2` (the unload agent): round 3's lock commit, then `unload_final_v1` once at it, then the report.
2. In `~/projects/polypanda_integ`: section 2.2, steps 1-5. Commit with explicit `git add <paths>` (never `-A`: `external` and `runs` are links), and check `git diff --cached --summary | grep mode` first.
3. **The user** writes the go for the development stage at that commit:
   `echo "dev $(git -C ~/projects/polypanda_integ rev-parse HEAD)" > ~/scratch/logs/v42_cell_final/GO_CELL_A`
4. `bash ~/scratch/logs/v42_cell_final/launch_cell_A.sh dev --dry-run`, then `bash ~/scratch/logs/v42_cell_final/launch_cell_A.sh dev`.
   - Optional: `--split 2` runs two `dev_cell_v42.sh` on disjoint halves, up to 6 shifts at once, on a free machine only.
   - Outputs: `results/v4/v42_cell/dev/` and `visit_times/`; logs in `~/scratch/logs/v42_cell_dev/`.
5. When every cell has its fit and its svf check: the cell lock commit, for the user's approval (`docs/v4_2_cell.md` section 6, step 4). It holds:
   - every cell's Timing file and the development results;
   - their sha256 in `cell_lock.visit_times`;
   - the lock's note in targets section 6;
   - the one D4 note.
6. **The user** adds the final go: `echo "final <cell lock commit>" >> ~/scratch/logs/v42_cell_final/GO_CELL_A`.
7. `bash ~/scratch/logs/v42_cell_final/launch_cell_A.sh final --dry-run`, then `... final`. This runs `scripts/final_cell_v42.sh`: every cell once, seeds 2001-2006, 30 modules, svf.
8. `uv run python scripts/v42_cell_report.py --md ... --json ...`, then checklist section 4 onward.

## 3. Outcome B: round 3 fails (13 cells; D6)

### 3.1 The change, made and not merged

Branch **`v42-cell-unload-scripted`**, commit `87f65ef`, from `v42-cell` `50d5bc4`, in worktree `~/projects/polypanda_cellscripted`. It is in `docs/v4_2_cell.md` section 16 there:
- `unload` is removed from every cell's `learned`, and `loo_unload` is dropped, leaving 13 cells: `fair`, plus `v42`, `v41style`, `loo_pick` and `loo_place` for seeds 0-2.
- The unload runs `compliant` (the fair speed-matched script) everywhere.
- No logic changed: `learned_skills()` follows the definitions, so the guard needs no unload lock and refuses a trained unload in any cell. C5 has pick and place rows only.
- `tests/test_v42_cell.py` was rewritten to match. Only docstrings changed in `evaluation/` and `scripts/`.

**Tests on the branch** (`nice -n 19`, 4 processes; log `~/scratch/logs/v42_intdry2/cellscripted_87f65ef/`):
- ruff clean; `tests/test_v42_cell.py`: 18 passed.
- The full suite: **900 passed, 1 skipped, 0 failed**, as on `v42-cell` itself (section 14: 900 passed, 1 skipped). The skip is the presentation's equivalence case, whose environment is not on that branch.

### 3.2 Merging it

1. On `v42-unload-r2` (the unload agent): the commit recording that round 3 failed and the unload stays scripted. There is no lock entry and no one-shot.
2. In `~/projects/polypanda_integ`: `git merge --no-ff v42-unload-r2`. The rehearsal predicts no conflict.
3. Move `v42-cell` to `87f65ef` (fast-forward if `v42-cell` is still at `50d5bc4`; else merge it in). Then `git merge --no-ff v42-cell`.
   - **`tests/test_v42_cell.py` conflicts** (`git merge-tree` of `87f65ef` into this branch: that file only). Integration's copy has the pick locked (`e24cf95`); the branch's copy has the unload scripted.
   - The resolved file is ready: `~/scratch/logs/v42_cell_final/resolutions/B/tests/test_v42_cell.py`. In it:
     - every learned skill (pick, insertion, door, place) is locked;
     - the presentation and the unload are scripted everywhere, and `missing_locks() == []`;
     - the refusal examples take the pick out of the table;
     - a trained unload is refused.
   - **Rehearsed on this tree, uncommitted and then restored.** The tree had `87f65ef`'s non-test files (the merge-tree shows only the test file conflicting) and the resolved test file.
     - Results: **61 passed, 0 failed** over the four lock-table files; ruff clean.
     - `launch_cell_B.sh dev --dry-run` passed the lock state (13 cells, unload `compliant` everywhere, no unload entry, the 4 learned skills' checkpoints matching), EGL, and `dev_cell_v42.sh --dry-run` for all 13. It refused only for the marker and the dirty tree.
     - `launch_cell_B.sh final --dry-run` refused, as it must. The scripts' own final guard (`final_cell_v42.sh --dry-run`) gave exactly two reasons for each of the 13 cells: the dirty tree, and no visit times in the cell lock. There was no lock gap.
     - Logs: `~/scratch/logs/v42_intdry2/rehearsal_B/`.
4. The lint commit, and the dated note in targets section 6 for the unload, like D2's (the cell agent's, with D6).
5. Run the checklist's section 3 tests and the full suite.
6. Launch as in 2.3, steps 3-8, with `GO_CELL_B` and `launch_cell_B.sh`. `launch_cell_B.sh` refuses a tree where any cell still learns the unload, or where `cell_locks.yaml` has an unload entry.

## 4. The launchers (`~/scratch/logs/v42_cell_final/`)

`launch_cell_A.sh` and `launch_cell_B.sh` call `launch_cell.sh` with their outcome. They wrap the cell's own `scripts/dev_cell_v42.sh` and `scripts/final_cell_v42.sh`, which are unchanged and keep their own guards.

**They refuse, and launch nothing, unless all of these hold:**
- **The go and run-once:**
  - `GO_CELL_<X>` exists, and the other outcome's marker does not;
  - it has a `dev <sha>` or `final <sha>` line for the stage;
  - `<X>_<stage>.started` does not exist (it is created at launch and never removed), and the other outcome never launched;
  - the final stage needs `<X>_dev.started`;
  - no cell runner is already running.
- **The tree:**
  - the worktree is `~/projects/polypanda_integ` on `v42-integration`, at exactly the approved commit;
  - the tracked tree is clean;
  - `external`, `runs` and `.venv` are present.
- **The outcome's state:**
  - **A:** 16 cells, the unload learned and its entry in the table.
  - **B:** 13 cells, no cell learning the unload, `compliant` in every cell, and no unload entry.
  - **Both:** `missing_locks() == []`, and every learned skill's checkpoint for seeds 0-2 is its lock's (sha256).
  - **Final stage:** every cell's visit times are the cell lock's.
- **The stage:**
  - MuJoCo renders with EGL;
  - dev: no development results or fits exist yet, and `dev_cell_v42.sh --dry-run` refuses no cell;
  - final: `final_cell_v42.sh --dry-run` passes.

**How they launch:** `setsid -f nice -n 10` (`--nice N` to change), `MUJOCO_GL=egl`, with logs beside the markers. `--repo` and `--branch` are accepted with `--dry-run` only.

**Tested by refusal and dry run only.** No marker was made, so no test reached a launch.
- **On the real worktree, without `--dry-run`** (`A dev`, `B final`): refused at the marker, before any other check. `B final` also refused for the missing `B_dev.started`.
- `--repo` without `--dry-run`: refused. An unknown stage: refused.
- **`--dry-run --repo ~/projects/polypanda_intdry2 --branch v42-integration-dryrun2`:**
  - `A dev` on the clean tree: refused, because the unload has no entry ("outcome A needs the unload's entry"; `missing_locks()`), and `dev_cell_v42.sh` refused the cells that learn it;
  - `A dev` and `B dev` on the two rehearsal trees (2.2 and 3.2): every check passed but the marker and the dirty tree;
  - `B final`: refused (no cell lock).
- The check logs are `~/scratch/logs/v42_cell_final/{A,B}_{dev,final}_check_*.log`.

## 5. Time and space

From the recorded shifts: the fair cell's 30-module shifts took 12.1-17.9 min (`results/v4/v42_fair_baselines/shifts/`, 728-1074 s). The 6-module smoke shifts of the v4.2 cell ran at about 0.45 s of wall time per simulated second, about the same as the fair cell, with learned jobs that are shorter. So the plan uses **15 min per 30-module shift** (12-18), one CPU each, and **1.1-1.7 GB** of memory per shift. No new smoke shift was run. The launchers run at most 3 shifts at once: `MAX_JOBS=3` is fixed in both cell scripts, and they wait for 2 GB per shift plus 3 GB kept free.

| | A (16 cells) | B (13 cells) |
|---|---|---|
| Development shifts (3 lw + 1 svf per cell) | 64 | 52 |
| Final shifts (6 per cell) | 96 | 78 |
| CPU-hours (0.25 per shift) | about 40 | about 33 |
| Development wall time: 1 launcher, about 30-35 min per cell (a wave of 3 lw shifts, then the svf check) | **8-9.5 h** | **6.5-7.5 h** |
| Development with `--split 2` (6 at once, about 11 GB: free machine only) | 4-5 h | 3.5-4 h |
| Final wall time: about 30-36 min per cell (two waves of 3) | **8-9.5 h** | **6.5-8 h** |
| **In all**, plus the user's cell-lock approval between the stages | **about 16-19 h** | **about 13-15.5 h** |

**Disk.**
- A 30-module shift's result is about 130 KB, and logs are small. Both stages write under 30 MB in either outcome, and no checkpoint is written.
- Free: 936 GB on the WSL disk, and 707 GB on `C:`, which holds the WSL disk image.

**Memory.**
- WSL has 14 GB. With the pilot and these tests running, 5-8 GB were available.
- The launchers wait rather than oversubscribe. `--split 2` is two independent waiters, so keep it for a free machine.

## 6. What could stop a multi-day run

- **Modern Standby froze everything today.**
  - Windows entered Modern Standby (S0 low-power idle; the event log's Kernel-Power 506/507) twice during this preparation: **17:19-18:34 and 18:34-19:21**.
  - WSL's uptime advanced only about 31 min over 2 h 36 min of wall time. The running test and the unload pilot were frozen, not killed, and they resumed.
  - The PC is a laptop. It was **on battery** (97 %, discharging) when checked at 19:21.
  - The sleep and display timeouts are "never", so standby came from something else: the lid, the power button, or the session locking.
  - For the run:
    - keep it **on AC power, lid open**, or set the lid-close action to "Do nothing" on AC;
    - do not press the power button;
    - consider a keep-awake tool.
  - A freeze only delays the shifts: their time is simulated. It does inflate each shift's recorded `wall_s`.
- **Windows Update restarts.** Active hours are 08:00-02:00, so an automatic restart can come between 02:00 and 08:00 and kill WSL with every run in it. **Pause updates** for the run's days.
- **WSL shutting down.**
  - Windows booted at 10:50 today, but WSL's uptime was 2.5 h at 16:45. That is a WSL restart, or standby time, which stops WSL's clock. An earlier SIGSTOP pause did not survive a WSL restart.
  - There is no `.wslconfig`, so the idle defaults apply. Keep a WSL terminal open for the whole run.
  - Do not run `wsl --shutdown` or `wsl --update`, or install WSL or Windows updates.
  - Optionally, set `[wsl2] vmIdleTimeout=-1` in `%UserProfile%\.wslconfig` before starting. It takes effect at WSL's next start, and it is the user's choice. Not set here.
- **Sleep, hibernate and display-off timeouts:** all "never", on AC and on battery (checked with `powercfg`). This does not prevent Modern Standby (above).
- **Battery:** hibernate is available. On battery, a low-battery hibernate or shutdown would stop WSL.
- **Memory:** another heavy job (a training, a full test suite) can starve the shifts. The integration's own test run was stopped by low memory on 2026-12-09. The launchers only wait at a cell's start.
- **After a crash:**
  - The development stage resumes: rerun `scripts/dev_cell_v42.sh` by hand with the remaining `--cells`, or clear `<X>_dev.started` with the user's say-so. It keeps what exists.
  - The final stage: `launch_cell_<X>.sh final --resume-after-crash` reruns only the cells with no result. That is a crashed job's rerun, which the protocol allows. Check `uptime` and the PIDs first.

## 7. Decisions for the user

1. **Base of the rehearsal:** `v42-integration`, not main, because the checklist merges there (section 1). If you wanted it literally from main, the `merge-tree` result is above.
2. **The lint fix** for `probes/ur3_centre_inert.py`: a lint-only commit on `v42-integration` (as `75393b4`), or a fix on `v42-unload-r2` before its final tip.
3. **Throughput:** keep 3 shifts at once (the scripts' fixed `MAX_JOBS`), or allow `--split 2` for the development stage on a free machine.
   - Raising `MAX_JOBS` in `scripts/*.sh` is a tree change. It must be committed before the development go.
   - `scripts/final_cell_v42.sh` is in checklist section 1's "nothing changes after the cell lock" diff.
4. **The machine for 1-2 days:**
   - AC power, lid open (or lid action "Do nothing"), and no standby (it froze WSL twice today);
   - pause Windows Update;
   - keep WSL up (optionally `vmIdleTimeout=-1`);
   - run no other heavy jobs.
5. **(A only)** The unload lock's text in targets 4.3: the prepared test expects `#### The unload lock` and the prefixes. Adjust the test to the lock's text.

## 8. Re-check at the evening tips (2026-12-11, about 20:30)

*Dated note, REHEARSAL. Sections 2.2 and 3.2 still hold as written. Nothing real was merged, pushed or tagged, and no marker was made. Unload round 3's pilot 2 was rerun from scratch at 20:23 and was still training during this check.*

**The tips.** These are unchanged since the rehearsals: `v42-integration` `93b8104`, `v42-cell` `50d5bc4` and `v42-cell-unload-scripted` `87f65ef`. **`v42-unload-r2` moved** from `c4bc3c1` (the rehearsals' tip) to `976a72e`, by `3f4541f` and `976a72e`. Those two commits change docs and results only: `docs/v4_2_unload_r3.md` sections 12-13 (pilot 2 stopped at noon, then rerun) and 3 new files in `results/v4/v42_unload_r3/r3b2_pilot_stopped/`. No test reads either of them.

**Outcome B (3.2), by `git merge-tree --write-tree` from `93b8104`:**
- step 2 (`v42-unload-r2` `976a72e`) is clean, and `docs/v4_2_targets.md` auto-merges;
- step 3 (`87f65ef`) conflicts in **`tests/test_v42_cell.py` only**, as predicted;
- with `resolutions/B/tests/test_v42_cell.py` and the lint fix, the tree is identical to the refreshed `v42-rehearsal-b` (`f1624b2`, `fb83a45` plus a merge of `976a72e`). The only difference is this doc.

**Outcome A (2.2), stand-in lock.** The stand-in is `5f9f594`'s two files (round 2's checkpoints) on top of `976a72e`, written as a dangling commit with no ref:
- step 1 conflicts in **`configs/cell_locks.yaml` only**, and `docs/v4_2_targets.md` auto-merges to the rehearsal's text;
- step 2 (`v42-cell` `50d5bc4`) is clean (`cell_actors.py` auto-merges);
- with the lint fix and `resolutions/A/tests/`, the tree is identical to the refreshed `v42-rehearsal` (`fa977d8`, `85a5da0` plus a merge of `976a72e`), again apart from this doc.
- The A test files were not rerun: no file that differs from the rehearsal tree is read by a test.

**The full suite on the refreshed B rehearsal (`f1624b2`), serial.** It ran under `nice -n 19` with one thread and EGL. Log: `~/scratch/logs/v42_intdry2/rehearsal_B_full_f1624b2/`.
- **1033 passed, 0 failed, 0 skipped** (7 warnings) in 30 min 09 s, 20:30-21:01, beside pilot 2's training. `ruff check .` is clean. The B branch alone had 1 skip, the presentation's equivalence case; its environment is present on the integration tree, so here it ran and passed.

**A tip for the mode check.** `git diff --cached --summary | grep mode` also matches the `create mode 100644` lines of new files, so it raises a false alarm on any merge that adds files (both refresh merges did). Check for real mode changes with `git diff --cached --summary | grep -v '^ create mode 100644' | grep mode`, which must print nothing.

## 9. `v42-integration` moved to `1df3e49` (2026-12-11, about 23:05)

*Dated note. Nothing real was merged, pushed or tagged, and no marker was made. The merge checks below used `git merge-tree` and dangling commits only, with no ref moved. No test was rerun for this note.*

**The new tip.** `v42-integration` moved from `93b8104` (the base of sections 1-3 and 8) to `1df3e49`, by two test-only commits for CI, both dated 2026-12-11 22:39. `git diff --stat 93b8104 1df3e49` lists these two files only (21 insertions):
- `396322c`, `tests/test_v42_sets.py` (+8): the hand-off regeneration and the unload set digest tests are marked EXACT and skipped when `CI=true`. On the GitHub runner the floats differ in the last digits, and `unload_stretch_v1` redraws to `453f4d2510a8`, not the committed `95834bbdad81` (`docs/v4_2_ci_check.md` on `v42-ci-check`).
- `1df3e49`, `tests/test_v42_cell.py` (+13): `test_the_final_shifts_are_refused_today` skips unless every lock's checkpoint in `configs/cell_locks.yaml` is present (`_lock_checkpoints_here()`; CI has no `runs/`).

**Where sections 1-3 name `93b8104` as the base, read `1df3e49`.** In 2.2 step 4, the diff check is now against `1df3e49`'s files.

**The prepared resolutions carry the skip guard.** `~/scratch/logs/v42_cell_final/resolutions/{A,B}/tests/test_v42_cell.py` were patched at 22:59:57 (file times) to carry `1df3e49`'s guard. The files before the patch are kept as `test_v42_cell.py.before_1df3e49_20261211` beside them. Checked by `diff`:
- in each, the only change from its backup is `1df3e49`'s 13 lines (the helper `_lock_checkpoints_here()` and the `skipif` mark) just before `test_the_final_shifts_are_refused_today`;
- each patched file equals its rehearsal branch's copy plus those 13 lines (B: `v42-rehearsal-b` `f1624b2`; A: `v42-rehearsal` `fa977d8`);
- `resolutions/A/tests/test_cell_actors.py` is unchanged and equals `fa977d8`'s copy. `1df3e49` does not touch it.

**`git merge-tree --write-tree` from `1df3e49`:**
- **Outcome B (3.2):** step 2 (`v42-unload-r2` `976a72e`) is clean. Step 3 (`87f65ef`, merged into that result) conflicts in **`tests/test_v42_cell.py` only**, as from `93b8104`.
- **Outcome A (2.2), stand-in lock:** `5f9f594`'s two files on top of `976a72e`, written as a dangling commit. Step 1 conflicts in **`configs/cell_locks.yaml` only**, and `docs/v4_2_targets.md` auto-merges. Step 2 (`v42-cell` `50d5bc4`) is clean.
- So the conflicts are the ones sections 2.2 and 3.2 resolve, and the resolution files to copy are the patched ones.
- The rehearsal branches `v42-rehearsal` (`fa977d8`) and `v42-rehearsal-b` (`f1624b2`) do not contain `1df3e49`. So section 8's "identical to the refreshed rehearsal" no longer holds at the new tip: the resolved trees now also have the two CI commits.

*Noted 2026-12-11, about 23:50: `v42-integration` moved again, from `1df3e49` to `2666fdd`, by one docs-only commit (`docs/v4_2_targets.md`: two dated correction notes from the write-up audit; no code, test, config or result changed). Where this section names `1df3e49`, read `2666fdd`. The outcome-B targets note patch (`~/scratch/claude/docfix/02_...`) was re-checked against `2666fdd` and still applies (2-line offset); the refreshed morning runbook expects `2666fdd`.*

## 10. The first development launch (void) and its rerun (2026-12-12)

*Dated note. Nothing above is reworded. No target, lock or cell changed. The cause, the conveyor fix and the four recovery fixes are in `docs/v4_2_cell.md` section 17 on `v42-cell`.*

**The launch.** The user wrote `GO_CELL_B` (`dev d8505b03b036a4375066414aef72a7f8b8f84c11`) at 08:38. `launch_cell_B.sh dev` passed its checks and launched at 08:39:44 (`B_dev.started`).
- The stage ran cell by cell (`scripts/dev_cell_v42.sh`):
  - `fair`'s lw shifts, its fit and its svf check, 08:39-09:22;
  - `v42_seed0`'s lw shifts, 09:22-10:06, then its fit, refused;
  - `v42_seed1`'s lw shifts, 10:06-10:47, then its fit, refused;
  - `v42_seed2`'s lw shifts, from 10:47.
- **The cells with the learned pick jammed.** After a single failed pick, every later fetch failed at the conveyor until the 9000 s cap. That is a v4.1 bug in the cell code, not a launcher fault: the launchers and the cell's scripts did what they were written to do.

**Section 6's standby risk happened.** From about 11:08 to 15:50 the laptop was suspended (lid closed, on battery). It froze WSL and `v42_seed2`'s shifts, which were void in any case. This was not a code problem. For the rerun, section 7 item 4 applies: AC power, lid open (or the lid action "Do nothing"), and no standby.

**The stop.** The user approved stopping the stage at 16:05:58, after the jam was root-caused (`CHANGES.txt`). At 16:06:03 the stage's files were moved to `~/scratch/logs/v42_cell_void_d8505b0/` (`VOID_README.txt`, `SHA256SUMS`):
- `repo/`: the untracked development results and fits from `~/projects/polypanda_integ`;
- `launcher/`: `B_dev.started`, the launch's output and its check log;
- `devlogs/`: the stage's logs.

They are void: diagnostic evidence only, never copied back into `results/` and never used for the cell lock. Section 4 says `B_dev.started` "is never removed". It was moved with the void files, by the user's decision to rerun.

**The rerun** (the user, 2026-12-12; the whole stage, all 13 cells including `fair`):
1. The conveyor fix and the four recovery fixes approved the same day (`docs/v4_2_cell.md` section 17), with their tests, committed on `v42-cell`, then merged into `v42-integration`, with the release checklist's section 3 tests. `tests/test_cell_recovery.py` takes about 12 min.
2. A new `GO_CELL_B` from the user, naming the fixed `v42-integration` commit. The one in `~/scratch/logs/v42_cell_final/` still names `d8505b0`, and the launcher refuses a worktree that is not at exactly the approved commit.
3. `launch_cell_B.sh dev --dry-run`, then the launch. No development result or fit is left in the worktree, so the dev stage's "no results yet" check holds.
4. About 6.5-7.5 h of wall time (section 5), if the machine does not suspend.
