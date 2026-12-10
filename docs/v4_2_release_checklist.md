# v4.2 release checklist (prepared ahead of the last results)

*Branch `v42-release-prep` (worktree `~/projects/polypanda_release`), from `v42-integration` `93b8104`, 2026-12-10. Preparation only. Nothing was merged into a real branch, nothing was pushed, tagged or released, and no training, evaluation or cell shift ran. The merge predictions below come from `git merge-tree --write-tree` on committed tips only. `v42-unload-r2` and `v42-cell` have uncommitted work in their worktrees, which was not read into any merge. Re-run section 2's check at the tips you actually merge.*

The release is ready when every box in sections 4 and 5 is ticked and `grep -n "TODO(" README.md` prints nothing.

## 1. Merge order

`docs/v4_2_integration.md` merged in this order: `v42-cell`, then `v42-pick-r2`, then `v42-present-env`, then `v43-plan`. It re-merged each branch at its new tip, and it predicts the unload's merge last, "when its rounds are done" (section 5 there). main `6f61c9e` is an ancestor of `v42-integration`, so main itself brings nothing new to the merge.

**Every merge goes into `v42-integration` first,** with `--no-ff` and the branch's full tip SHA in the message, as there. main gets a single merge of `v42-integration` at the end.

| Step | Merge into `v42-integration` | At which tip | Expected today |
|---|---|---|---|
| 1 | `v42-pick-r2` | `838da4a` (locked; one-shot and stretch done) | already merged at `838da4a` (merge 5, `b28ba5b`): a no-op unless it moves |
| 2 | `v42-present-env` | `69f9a90` (stopped; stays scripted) | already merged (merge 3, `29e24cb`): a no-op unless it moves |
| 3 | `v42-unload-r2` | **its final tip**: round 3's lock and one-shot, or the commit recording that the unload stays scripted | clean at `e32cb69`. The tip moved to `a2f4a2e` during this prep ("the user chose 4M steps for round 3": `docs/v4_2_targets.md` +2, `docs/v4_2_unload_r3.md`), and it was re-checked there: still clean. Re-check at the final tip |
| 4 | `v42-cell` | **its final tip**: the sensing fix, the unload's change (section 2.5), the cell lock, the final shifts, the report | clean at `80b2d00`. Its worktree has uncommitted cell-code changes. Re-check |
| 5 | (on `v42-integration`) | README, `docs/results.md`, model cards, `fetch_models.sh` (section 5) | |
| 6 | `v42-integration` into **main** (`--no-ff`) | | fast-forward would also be possible. Use `--no-ff`, as for every earlier release merge |

**Why the unload goes before the cell:** the cell's final shifts need every learned skill's lock entry and environment code in the tree they run at (`docs/v4_2_cell.md` section 6, step 1). So the unload must be in the tree before the cell's development stage, the cell lock and the final shifts. The cell's results are committed on `v42-cell`, so `v42-cell` merges last.

**Decision needed: where the cell runs.** `docs/v4_2_cell.md` section 6, step 1 asks for the skills' code and lock entries "on main" before the cell runs. The final-shift guard checks a clean tree and the locks, not the branch. There are two orders:
- **(a) Two-stage.** Steps 1-3 are merged into main first (the skills). The cell then runs on `v42-cell` after it has merged main, and steps 4-6 follow.
- **(b) One stage.** The cell runs on `v42-integration` after step 3, and its results commit there or on `v42-cell`.

(a) follows the cell doc as written. Either works, but the cell lock's commit must be the commit the final shifts run at.

**`v43-plan` is already in `v42-integration`** (merge 4, `0d4e1bc`), although v4.3 is not part of this release. It brings `docs/v4_3_plan.md` (a proposal awaiting approval), the `cell_schedule` env and `scripts/v43_feasibility.py`. **Decision needed** (also `docs/v4_2_integration.md` section 6, item 1). One option is to keep it and note in the README that v4.3 is a proposal. The other is to rebuild the integration branch without it before main. That is a re-merge of steps 1-4 on a fresh branch from main, plus `e24cf95`, `75393b4` and the integration doc, and then the full suite again.

## 2. Conflicts and their resolutions

### 2.1 What `merge-tree` shows today (committed tips, 2026-12-10 11:09)

The chain was `v42-integration` `93b8104`, then `v42-pick-r2` `838da4a`, then `v42-unload-r2` `e32cb69`, then `v42-cell` `80b2d00`, then `v42-present-env` `69f9a90`.
- **No textual conflict.** Every step exited 0. The chain was re-run at 11:15 with `v42-unload-r2` at `a2f4a2e`: still exit 0 at every step.
- `v42-pick-r2` and `v42-present-env` add nothing: they are already merged at these tips.
- `v42-unload-r2` touches one file both sides changed, `docs/v4_2_targets.md`, which auto-merges: the unload's dated entries go to the end of 4.3, before `### 4.4`.
- `v42-cell` `80b2d00` adds `docs/v4_2_cell.md` section 10, `probes/place_gap_replay.py` and `tests/test_place_gap_replay.py`, all without conflict.

The conflicts below are **predicted** from what is still to be committed on those branches. Each was checked against the committed history.

### 2.2 `configs/cell_locks.yaml`: the unload's entry (if it locks)

- **The cause.** `v42-unload-r2` branched from main `6f61c9e`, whose table ends at `insertion`. Its lock commit appends `unload:` after `insertion`. `v42-integration` already appended `place:` and `pick:` at that position. Both sides add at the end of the same file: an add/add conflict, like the place and pick locks in integration merge 2.
- **The resolution:**
  - Keep all three v4.2 entries as each branch wrote them, in date order: `place` (2026-12-04), `pick` (2026-12-08), then `unload` (its lock date). Keep each comment, run template, `doc` and sha256 prefixes byte for byte. Compute, change or "fix" no hash.
  - After resolving, `git diff` against each parent must show only the other side's entries added.
  - **Header.** The "Locked so far" sentence becomes "the place (2026-12-04), the pick (2026-12-08) and the unload (...)". Its "The unload and the presentation are not locked yet: the v4.2 cell's final shifts refuse to run until each has its entry" is stale: since `658feea` the presentation needs no entry. **Decision needed:** whether to reword that sentence now (a dated wording fix) or leave it as written (integration section 6, item 2).
  - **Then verify.** Run the integration branch's read-only lock check (`docs/v4_2_integration.md` section 4). It was not committed, so rewrite it from that section: `evaluation/test_cell.skill_record` and `lock_problems` for every skill and seed, each lock's `env_config.yaml` prefix against its targets section, and the unload's own `scripts/evaluate_unload_v42.py` lock check if it has one. The expected result is `RESULT: all match` with the unload's three seeds added.
- **If the unload stays scripted:** there is no entry and no conflict. Only the header needs its "not locked yet" wording settled.

### 2.3 `docs/v4_2_targets.md`: sections from several branches

- **Today: no conflict.** Each branch writes dated entries into its own section:
  - the pick in 4.2;
  - the unload at the end of 4.3 (`v42-unload-r2`, plus its new commit `a2f4a2e`);
  - the presentation in 4.4;
  - the cell lock's note in 6 (`docs/v4_2_cell.md` section 6, step 4).
- **Where a conflict can come from:**
  - **(i)** The unload's last entry (its lock and one-shot, or "stays scripted") and a `v42-cell` note about the unload's cell change both land at the end of 4.3. **The resolution:** keep both in date order, verbatim.
  - **(ii)** The cell lock's note in section 6 and any "as it came" C1-C5 entry from `v42-cell`. Only `v42-cell` edits section 6, so no conflict is expected.
- **Rule for any conflict in this file:** never reword a dated entry while resolving. Keep each side's text and order by date. Section 6's cell description stays as approved (see section 6 of this checklist, item 2).

### 2.4 `src/polypanda/control/cell_actors.py` (and its tests)

- **The cause.**
  - `v42-integration`'s copy differs from `v42-cell`'s tip in `PolicyPresent`. Its docstring changed, and a `begin()` now passes the cell's in-hand belief (`ctl.belief_in_hand`) to `CellPresentEnv.begin_live`. `self.judged(...)` now names `label_seen`, `premise` and `capture_speed`. These come from `v42-present-env` and the pick lock merge.
  - `v42-cell`'s in-progress sensing fix (uncommitted in `~/projects/polypanda_v42cell`) modifies `cell_actors.py`, `control/test_cell.py`, `control/tray_place.py`, `simulation/workcell.py` and `docs/v4_2_actors.md`, and adds `tests/test_grip_beliefs.py`.
  - If the fix touches the in-hand belief hook, `LiveActor.begin` or `PolicyPresent`, git will conflict on those hunks.
- **The resolution:**
  - Keep `v42-integration`'s `PolicyPresent.begin` and its `judged` keys. Layer the sensing fix's belief changes on top. If the fix renames or changes `belief_in_hand`, update `PolicyPresent.begin` to the new hook, not the reverse.
  - The presentation is scripted in every cell, so `PolicyPresent` never runs in a shift. The equivalence test still runs it.
  - Then run `tests/test_cell_actors.py` (incl. `test_a_skills_actor_through_its_live_env_is_its_envs_episode`), `tests/test_grip_beliefs.py`, `tests/test_cell_present.py` and `tests/test_v42_cell.py`.
- **A semantic note.** `merge-tree` cannot see this: if the unload locks, `PolicyUnload` will run round 3's env (`environments/cell_unload.py` changed on `v42-unload-r2`, +99/-26) through `LiveActor` with the run's `env_config.yaml`. The equivalence test must pass for the unload at the merged tree.
- **Also on the cell code:** any change to `control/`, `simulation/`, `scheduling/`, `environments/` or `evaluation/` invalidates the cell's visit-time fits (`docs/v4_2_cell.md` section 6, step 3). The sensing fix and the unload's merge must both land **before** the cell's development stage.

### 2.5 `tests/test_v42_cell.py`, `tests/test_cell_actors.py`, and the cell definitions (whichever way the unload goes)

The three guard tests and the "no lock" cases name the unload as the one unlocked skill (`docs/v4_2_integration.md` sections 2 and 5).

- **If the unload locks:**
  - `missing_locks()` becomes `[]`.
  - The guard tests change again: the refusal list is empty, and a fake entry needs another skill or a removed one.
  - The learned-cell test gains the unload, and `test_any_learned_slot_is_checked_against_its_locks_hashes` needs another unlocked skill, the presentation.
  - Resolve as in integration merges 2 and 7: keep both sides' assertions, rewritten for the merged tree.
- **If the unload stays scripted:**
  - **Required before the cell can run.** `learned_skills()` still lists the unload, so the guard refuses every `v42_seedS` and `loo_*` cell forever. This is the same trap the presentation had before `658feea`.
  - `v42-cell` needs a change like `658feea`:
    - `unload: script` in every cell in `configs/v42_cells.yaml`;
    - `loo_unload` removed from `evaluation/v42_cell.py`, which leaves 13 cells: `fair`, plus `v42`, `v41style`, `loo_pick` and `loo_place` for each of seeds 0-2;
    - `scripts/v42_cell_report.py`'s C5 without an unload row;
    - the guard tests;
    - a dated `docs/v4_2_cell.md` section.
  - The targets' round-3 rule already says "every v4.2 cell takes the speed-matched scripted unload". It needs the user's approval like 9.

### 2.6 Not conflicts, but check at the merge

- **File modes.** Edits through `\\wsl.localhost` reset exec bits. Run `git diff --cached --summary | grep mode` before every merge commit and every release commit. `docs/figures/*.gif` must be 644: v4.1's `8618474` fixed exactly this. `scripts/*.sh` keep their modes from main.
- **`external`** is a symlink in every worktree. It must never be staged. Use explicit `git add <paths>`, never `git add -A`.

## 3. Tests after merging

Run in `v42-integration`'s worktree (or a fresh one with `uv sync`, and `external` and `runs` linked to main's), serially, under `nice -n 19`, as the integration branch did. That takes about 30 min, and check memory first.

1. `uv run ruff check .`: clean.
2. The files the merges touch first, so they fail fast:
   - `tests/test_v42_cell.py`, `tests/test_cell_actors.py`, `tests/test_cell_watches.py`;
   - `tests/test_cell_unload.py`, `tests/test_unload_r1.py`, `tests/test_unload_r2.py`, `tests/test_unload_r2p2.py`, `tests/test_unload_r3.py`, `tests/test_unload_dev_eval.py`, `tests/test_unload_v42_oneshot.py`;
   - `tests/test_place_gap_replay.py`, `tests/test_grip_beliefs.py` (from the sensing fix);
   - `tests/test_v42_sets.py`, `tests/test_present_sets.py`, `tests/test_cell_present.py`, `tests/test_pick_v42_eval.py`.
3. **The full suite** (`uv run pytest`): 939 passed at `778aeb9`. Expect more with the unload's and the cell's tests, and 0 failed, 0 skipped.
4. **The lock check** (section 2.2), and the guard's definitions. Expect:
   - `missing_locks() == []`;
   - `learned_skills()` and `loo_skills()` as the final cell definitions say;
   - every cell resolving binding.

   This checks definitions only: no shift and no dry run.
5. `bash -l scripts/final_cell_v42.sh --dry-run` refuses nothing at the cell lock's commit (before the final shifts; the cell agent's step).
6. Imports, as integration section 4: `scripts/run_v42_cell.py --help`, `scripts/v42_cell_report.py`, the unload's evaluator and report, `scripts/evaluate_pick_v42.py`, `scripts/evaluate_place_v42.py`.
7. **CI's `scripts/verify_install.py --steps 10000`.** It trains for 10,000 steps, so it needs the user's go and a quiet machine. CI runs it on push in any case (`.github/workflows/ci.yml`).
8. `git diff main --summary | grep mode` is empty, or contains only intended modes.

## 4. What must exist before release

- [ ] **The unload outcome**, committed on `v42-unload-r2` and merged. Either:
  - round 3's lock (all three seeds or none) and `unload_final_v1` run once at the lock commit, with the report (`scripts/unload_v42_report.py`), its results directory and its "as it came" entry in targets 4.3, then the stretch set if the user says; or
  - the record that the unload stays scripted for v4.2. That is round 3 failing (a), or its replay firing under model E, with no round 4 and no one-shot.
- [ ] **If the unload stays scripted:** `v42-cell`'s change from section 2.5, approved and merged.
- [ ] **The sensing fix** on `v42-cell`, committed, merged, its tests passing. It must come before any development shift that feeds a fit.
- [ ] **The place-gap replay's decision** (`docs/v4_2_cell.md` section 10) on the locked unload's dev rows, and check 7's (b), before the cell lock. This applies only if the unload locks.
- [ ] **The development stage:** every cell's 3 lw fitting shifts (seeds 4-6), its fit and its svf check shift (seed 7), all at the final cell code.
- [ ] **The cell lock** (the user's approval). One commit with every cell's Timing file, the development results, their sha256 in `cell_lock.visit_times` (`configs/v42_cells.yaml`) and the lock's note in targets section 6.
- [ ] **The C1-C5 final shifts.** Seeds 2001-2006, 30 modules, svf, once, at the cell lock's commit, via `scripts/final_cell_v42.sh` (after its `--dry-run`). Integrity checks pass in the report.
- [ ] **The cell report:** `scripts/v42_cell_report.py --md ... --json ...`, committed with an "as it came" entry in targets section 6 and `docs/v4_2_cell.md`.
- [ ] **The model cards** (`docs/model_cards.md`) for each locked v4.2 policy: the place (`cell_place_r2_seed{0,1,2}`), the pick (`cell_pick_r3_seed{0,1,2}`) and the unload if it locks. Each with scope and limitations, as v4.1's (`5607a3d`).
- [ ] **`docs/results.md`:** a "v4.2" section after "v4.1" (sections 362-488 are its model), covering the place, the pick, the unload, the presentation (stopped) and the cell.
- [ ] **A figure or video** (optional, as v4.0 and v4.1 had one). The episodes are chosen by a rule written into the recording script, not by eye. The file mode is 644.

## 5. README and results items to fill in

The README on this branch has the v4.2 parts drafted (`README.md`). Final numbers are filled in from committed results files. Every pending one is a `TODO(...)` marker.

| Where in `README.md` | Filled now (source) | Still TODO |
|---|---|---|
| Status block | — | `TODO(v4.2 cell)`, `TODO(unload r3)`: the headline sentence, once C1/C2 and the unload are known |
| Results, v4.2 table, place row | `results/v4/v42_place_oneshot/report_place_final_v1.json` (run at `dbf9f6d`) | — |
| Results, v4.2 table, pick row | `results/v4/v42_pick_oneshot/report_cell_pick_final_v1.json` (run at `c780907`) | — |
| Results, v4.2 table, unload row | — | `TODO(unload r3)`: from its one-shot report, or "stays scripted" with round 3's dev read |
| Results, v4.2 table, presentation row | `docs/v4_2_targets.md` 4.4 (stopped, 2026-12-09); script dev `results/v4/v42_sets/present_dev.json` | — |
| Results, v4.2 table, cell row and C4/C5 lines | — | `TODO(v4.2 cell)`: from the cell report |
| Results, stretch sentences | place stretch and pick stretch, from targets 4.1 and 4.2 ("as it came") | unload stretch if run |
| What I learned (v4.2) | candidates, each with its source | `TODO(v4.2 cell)`: choose 3-5 and add the cell's lesson |
| Limitations (v4.2) | the known misses (force, the pick's seed 0, the quarter turns, the presentation) | `TODO(v4.2 cell)`, `TODO(unload r3)` |
| Roadmap row | place and pick, the presentation stopped | `TODO(unload r3)`, `TODO(v4.2 cell)` |
| Limitations, "The cells are mostly scripted" (whole project) | — | rewrite for the v4.2 cell: which motions are learned (TODO) |
| Hero figure at the top | — | optional v4.2 figure (section 4) |

**Before tagging:** `grep -n "TODO(" README.md docs/results.md docs/model_cards.md` is empty, and every README number matches its source file. An independent fact-check, as v4.1 had (`4f75cd4`), is recommended.

## 6. Inconsistencies found in the docs (for the user to decide)

1. **`docs/v4_2_targets.md` describes the v4.2 cell as learning the presentation, in sections 0, 5 and 6.** Its header says "With v4.1's learned door and insertion, every motion the robot makes in the cell is then learned". Section 6 says "The v4.2 cell, per seed: that seed's learned pick, insertion, door, unload, presentation and place". The presentation was stopped (4.4), and `docs/v4_2_cell.md` section 9 changed the cells. The targets' section 6 was not amended.
   - The README must not claim an all-learned cell.
   - **Decide:** a dated note in targets section 6 (like 4.4's), or leave it to the cell doc.
   - If the unload stays scripted, the same applies to it.
2. **`docs/v4_2_cell.md` sections 0-8 say 19 cells and 190 shifts. Section 9 says 16 and 160,** and the doc says section 9 holds. If the unload stays scripted it becomes 13. Quote only the final count in the README.
3. **Dated "not yet" text that the merge makes stale.** None of it was reworded, as the integration branch also left it (its section 6, item 2):
   - `cell_locks.yaml`'s header (the presentation "not locked yet");
   - targets 4.2's "the pick joins the cell when that branch is merged";
   - `docs/v4_2_cell.md` section 2 (the pick "not yet").

   **Decide:** one dated note at the merge, or leave them.
4. **`v43-plan` is merged into the release's integration branch** (section 1). Decide keep or rebuild.
5. **`docs/v4_2_integration.md` section 5 predicts `v42-unload-r2` at tip `376f5c6`.** Since then it moved to `1de468c`, `37e56d6`, `0713235`, `ab4e7a4`, `e32cb69` and, during this prep, `a2f4a2e`. The prediction (clean, targets auto-merged) still held at `e32cb69`.
6. **Where the cell runs** (section 1: main first, or on the integration branch). The cell doc says "on main".
7. **The pick's verdicts.** Seed 0's "miss" (K2) stands beside two wins. The README states it per seed, with no pooled verdict. The C1/C2 cell results will run seed 0's locked pick all the same, as the lock says.
8. **The fair-script columns.** v4.1's README table had "Best script" and "Naive script" columns. v4.2 compares only with the speed-matched fair script, so the draft uses one script column. Confirm.

## 7. Tag and release

The v4.1 precedent: package the models, put the archive's sha256 in `scripts/fetch_models.sh`, write the README and results, tag `v4.1` "PolyPanda v4.1", then the GitHub release with the archive and the video.

1. **The model archive.**
   - Add v4.2's runs to `scripts/package_models.py`: the place's round 2 and the pick's round 3 per seed (and their round-1 warm starts if packaged as v4.1 did its rounds), plus the unload's locked round if it locks.
   - Run `uv run python scripts/package_models.py --tag v4.2`.
   - Put its sha256 and `TAG="v4.2"` in `scripts/fetch_models.sh`.
   - Commit both. Never commit the archive itself.
2. **The final docs.** README, `docs/results.md` and the model cards (sections 4 and 5), committed on `v42-integration`. Check that `grep TODO(` comes back empty.
3. **Modes:** `git diff main --summary | grep mode` is empty, with no exec bit on docs, figures or configs. Fix with `chmod` and commit.
4. **The final tests** (section 3) at the exact commit to be merged.
5. **Merge to main:** `git checkout main && git merge --no-ff v42-integration`. Note in the message the tips merged and the cell lock commit.
6. **Push main, then tag it:**
   - `git push origin main`;
   - `git tag -a v4.2 -m "PolyPanda v4.2"` on the merge commit, then `git push origin v4.2`.
   - Then wait for CI (ruff, `verify_install --steps 10000`, pytest).
7. **Only after the push:** `gh release create v4.2 polypanda-models-v4.2.tar.gz [video] --title "PolyPanda v4.2" --notes-file ...` (the user's rule: push before `gh release create`).
8. **Check:**
   - `scripts/fetch_models.sh` downloads and verifies the archive from the release;
   - the README's release links (`releases/tag/v4.2`) resolve.
9. **Commit trailers:** no `Co-Authored-By` trailer on any commit (the user's standing rule).
