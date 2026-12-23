# v4.2 release checklist (prepared ahead of the last results)

*Working notes from the v4.2 release, not a results page. They are kept as they were written. v4.2 was released on 2026-12-22; unticked boxes below are not open work. Paths under `~/` are on the author's machine and are not in this repository. For results, see [results.md](results.md#v42-the-test-cells-remaining-motion-jobs).*

*Branch `v42-release-prep` (worktree `~/projects/polypanda_release`), from `v42-integration` `93b8104`, 2026-12-10. Preparation only. Nothing was merged into a real branch, nothing was pushed, tagged or released, and no training, evaluation or cell shift ran. The merge predictions below come from `git merge-tree --write-tree` on committed tips only. `v42-unload-r2` and `v42-cell` have uncommitted work in their worktrees, which was not read into any merge. Re-run section 2's check at the tips you actually merge.*

The release is ready when every box in sections 4 and 5 is ticked and `grep -n "TODO(" README.md` prints nothing.

## 0. Outcome S (2026-12-12): what is done and what is left, in order

*Updated 2026-12-12 on `v42-figures`. Unload round 3 failed (its second and final pilot was NO-GO), so the unload stays scripted in v4.2 and the cell has 13 cells (D6). The user decided that a learned unload goes to a later release. Every outcome-L branch below is marked "not taken (outcome S)". No target, result or other branch changed.*

**Done:**
- [x] **Round 3's record:** `v42-unload-r2` `049f66c` (`docs/v4_2_unload_r3.md` sections 14-15: pilot 2 NO-GO, round 3 fails, no lock and no one-shot), merged into `v42-integration` as `4e186f4`.
- [x] **D6's cell change:** `v42-cell` `87f65ef` (the unload scripted in every cell, 13 cells), merged into `v42-integration` as `c7ab833`. The lint-only commit `22d1e02` and the dated note in targets section 6 (`d8505b0`) followed.
- [x] **The write-up resolved to S:** README, `docs/results.md` and `docs/model_cards.md`. No `TODO(unload r3)` and no VARIANT draft is left.
- [x] **Round 3's figures:** `docs/figures/v4_2_unload_r3_learning.png` (both pilots, staged from `v42-unload-r2` `049f66c` with `--r3-pilot-only`) and `docs/figures/v4_2_unload_r3_handoffs.png` (the pilots' hand-off centring), each with its JSON and inputs under `results/v4/`. Both are linked in the README and in `docs/results.md`.
- [x] **The clip:** `scripts/record_v42_clip.py` (`1c15865`), shown first in the README (`fc97d13`). Attaching the 1080p mp4 to the GitHub release is left (the README's `TODO(release)` comment, step 11 below).
- [x] **The lessons:** the README uses the four the user chose on 2026-12-11 (section 8's note), and round 3 is added to lesson 1. The cell's own lesson is still to come (step 6).
- [x] **The filler:** `scripts/fill_v42_writeup.py` reads the outcome from README.md (resolved to S), so `--outcome` is not needed and `--unload-report` is refused. It accepts only a cell report with S's 13 cells.
- [x] **Packaging dry run:** `~/scratch/pkg_v42/package_models_v42.patch` (for `v42-integration`, not `v42-figures`; not committed) wrote `polypanda-models-v4.2.tar.gz`, 365.7 MB, sha256 `9a42c6152af7330605b2386d5ca1344575f6a981b11f4a2fea932484945f74ef`. Its logs are in `~/scratch/pkg_v42/`.

**Left, in this order:**
1. [x] **Cell development stage** on `v42-integration` (section 4; the readiness doc, `docs/v4_2_cell_run_readiness.md` section 3.2, step 6, with `GO_CELL_B`).
   - *Noted 2026-12-12 (the user's decisions; the step above is left as written):* the first launch (08:39:44, at `v42-integration` `d8505b0`) is **void**. The learned-pick cells jammed after a failed pick, from a v4.1 bug in `TestCellController.fetch` (`docs/v4_2_cell.md` section 17 on `v42-cell`; the readiness doc's section 10). Before the rerun: on `v42-cell`, the conveyor fix and the four recovery fixes the user approved the same day, with their tests (`tests/test_cell_recovery.py`, the end-of-shift invariant). Then merge them into `v42-integration` and run section 3's tests. Then the whole stage reruns at that commit, all 13 cells including `fair`, from a new `GO_CELL_B`. The void files stay in `~/scratch/logs/v42_cell_void_d8505b0/`, outside `results/`, and are never used for the cell lock.
2. [x] **Cell lock:** needs the user's approval (section 4). **Done:** the development stage ran at `242ca0d`, and its 26 results and the 13 fits are in the cell lock, `27b1b08` (2026-12-20).
3. [ ] **Cell final shifts** (C1-C5, seeds 2001-2006) at the cell lock's commit (section 4).
4. [ ] **Cell report** committed, then the `v4_2_cell_c1` figure from it (section 4).
5. [ ] **The filler:** `--apply` with `--cell-report` and `--archive` (section 5's note of 2026-12-11).
6. [ ] **Hand-written prose:** every placeholder the filler lists as prose. These are the C3-C5 paragraph, the cell's lesson and the candidates comment, the "complete" status line, the cell's limitations, the cell parts of `docs/results.md` and the model cards' limitation lines. Then the release-draft banner.
7. [ ] **Merge-day sequence,** as written in sections 1 (step 6 and the check before step 7), 2.6 and 3, with D4's dated note (section 6). It is not repeated here.
8. [ ] **Packaging patch** committed on `v42-integration` (section 7, step 1).
9. [ ] **`scripts/fetch_models.sh`:** set `TAG="v4.2"` and the released archive's sha256 (section 7, step 1).
10. [ ] **Release notes:** the drafts in `v4_2_release_drafts.md`, in the user's OneDrive folder, not in the repo. Fill their `[[...]]` cell placeholders from the committed report.
11. [ ] **The user's tag and release:** section 7, steps 3-9. That covers modes, the final tests, the merge to main, push, tag, then `gh release create` with the archive and the mp4.

## 1. Merge order

`docs/v4_2_integration.md` merged in this order: `v42-cell`, then `v42-pick-r2`, then `v42-present-env`, then `v43-plan`. It re-merged each branch at its new tip, and it predicts the unload's merge last, "when its rounds are done" (section 5 there). main `6f61c9e` is an ancestor of `v42-integration`, so main itself brings nothing new to the merge.

**Every merge goes into `v42-integration` first,** with `--no-ff` and the branch's full tip SHA in the message, as there. main gets a single merge of `v42-integration` at the end.

| Step | Merge into `v42-integration` | At which tip | Expected today |
|---|---|---|---|
| 1 | `v42-pick-r2` | `838da4a` (locked; one-shot and stretch done) | already merged at `838da4a` (merge 5, `b28ba5b`): a no-op unless it moves |
| 2 | `v42-present-env` | `69f9a90` (stopped; stays scripted) | already merged (merge 3, `29e24cb`): a no-op unless it moves |
| 3 | `v42-unload-r2` | **its final tip**: round 3's lock and one-shot, or the commit recording that the unload stays scripted | clean at `e32cb69`. The tip moved to `a2f4a2e` during this prep ("the user chose 4M steps for round 3": `docs/v4_2_targets.md` +2, `docs/v4_2_unload_r3.md`), and it was re-checked there: still clean. Re-check at the final tip. **Done (outcome S):** final tip `049f66c` (round 3 failed, the unload stays scripted), merged as `4e186f4` |
| 4 | `v42-cell` | **its tip with every cell-code change**: the sensing fix and, only if round 3 fails, the pre-approved `unload: script` change (section 2.5) | clean at `80b2d00`. Its worktree has uncommitted cell-code changes. Re-check. **Done (outcome S):** tip `87f65ef` (the sensing fix `48106ed` and D6's change, 13 cells), merged as `c7ab833` |
| 5 | **The cell runs on `v42-integration`** (decided 2026-12-10, section 6, D3) | the development stage, the fits, **the cell lock commit** on `v42-integration`, the final shifts at that commit, then their results and the report committed | see section 4 |
| 6 | (on `v42-integration`) | README, `docs/results.md`, model cards, `package_models.py`, `fetch_models.sh`, the one dated stale-wording note (D4) (section 5) | **docs, results and the release scripts only** (check below) |
| 7 | `v42-integration` into **main** (`--no-ff`) | the exact `v42-integration` commit from step 6 | fast-forward would also be possible. Use `--no-ff`, as decided, so main's tree is the evaluated tree plus the documentation of it |

**Why the unload and the cell's code go before the cell runs:** the cell's final shifts need every learned skill's lock entry and environment code in the tree they run at (`docs/v4_2_cell.md` section 6, step 1). Any change to the cell's code invalidates the fits (section 6, step 3 there). So steps 3 and 4 both land before the development stage. The cell agent then commits the cell lock, runs the final shifts and commits their results on `v42-integration`. Step 4 is not merged again afterwards.

**Where the cell runs (decided 2026-12-10, D3):** on `v42-integration`, after the unload and cell merges. Then that exact commit is merged into main with `--no-ff`, so main's tree equals the evaluated tree. The cell doc's "on main" in section 6, step 1 is stale wording, covered by D4's note.
- **Check before step 7:** `git diff <cell lock commit> v42-integration --stat -- src/ configs/ environments/ scripts/run_v42_cell.py scripts/final_cell_v42.sh` must be empty. Run `git diff <cell lock commit> v42-integration --stat` as well: it should list only `results/`, `docs/`, `README.md`, `scripts/package_models.py` and `scripts/fetch_models.sh`. Anything else means the evaluated tree changed: stop and ask.
- **Widened 2026-12-12 (the user, option (a)):** the second list may also include `scripts/plot_v42_writeup.py`, `scripts/fill_v42_writeup.py`, `scripts/record_v42_clip.py` and their tests (`tests/test_plot_v42_writeup.py`, `tests/test_fill_v42_writeup.py`, `tests/test_record_v42_clip.py`). They draw the write-up's figures, fill its placeholders or record the clip, and nothing the cell runs imports them. The first check (`src/`, `configs/`, `environments/`, `scripts/run_v42_cell.py`, `scripts/final_cell_v42.sh`) is unchanged and must still be empty.
- If a fix to cell code is needed after the cell lock, the cell is no longer evaluated at the tree being merged. That needs the user's decision, not a quiet re-merge.

**`v43-plan` stays in `v42-integration`** (merge 4, `0d4e1bc`; decided 2026-12-10, D1). It brings `docs/v4_3_plan.md` (a proposal), the `cell_schedule` env and `scripts/v43_feasibility.py`. The README's roadmap row says v4.3 is a plan, not a result.

## 2. Conflicts and their resolutions

### 2.1 What `merge-tree` shows today (committed tips, 2026-12-10 11:09)

The chain was `v42-integration` `93b8104`, then `v42-pick-r2` `838da4a`, then `v42-unload-r2` `e32cb69`, then `v42-cell` `80b2d00`, then `v42-present-env` `69f9a90`.
- **No textual conflict.** Every step exited 0. The chain was re-run at 11:15 with `v42-unload-r2` at `a2f4a2e`: still exit 0 at every step.
- `v42-pick-r2` and `v42-present-env` add nothing: they are already merged at these tips.
- `v42-unload-r2` touches one file both sides changed, `docs/v4_2_targets.md`, which auto-merges: the unload's dated entries go to the end of 4.3, before `### 4.4`.
- `v42-cell` `80b2d00` adds `docs/v4_2_cell.md` section 10, `probes/place_gap_replay.py` and `tests/test_place_gap_replay.py`, all without conflict.

The conflicts below are **predicted** from what is still to be committed on those branches. Each was checked against the committed history.

### 2.2 `configs/cell_locks.yaml`: the unload's entry (if it locks)

**Not taken (outcome S, 2026-12-12).** The unload has no entry, so only this section's last bullet applies.

- **The cause.** `v42-unload-r2` branched from main `6f61c9e`, whose table ends at `insertion`. Its lock commit appends `unload:` after `insertion`. `v42-integration` already appended `place:` and `pick:` at that position. Both sides add at the end of the same file: an add/add conflict, like the place and pick locks in integration merge 2.
- **The resolution:**
  - Keep all three v4.2 entries as each branch wrote them, in date order: `place` (2026-12-04), `pick` (2026-12-08), then `unload` (its lock date). Keep each comment, run template, `doc` and sha256 prefixes byte for byte. Compute, change or "fix" no hash.
  - After resolving, `git diff` against each parent must show only the other side's entries added.
  - **Header.** The "Locked so far" sentence becomes "the place (2026-12-04), the pick (2026-12-08) and the unload (...)". Its "The unload and the presentation are not locked yet: the v4.2 cell's final shifts refuse to run until each has its entry" is stale: since `658feea` the presentation needs no entry. **Decided 2026-12-10 (D4):** leave the old sentence as written and add the stale-wording record to the one dated note made at merge time (section 6).
  - **Then verify.** Run the integration branch's read-only lock check (`docs/v4_2_integration.md` section 4). It was not committed, so rewrite it from that section: `evaluation/test_cell.skill_record` and `lock_problems` for every skill and seed, each lock's `env_config.yaml` prefix against its targets section, and the unload's own `scripts/evaluate_unload_v42.py` lock check if it has one. The expected result is `RESULT: all match` with the unload's three seeds added.
- **If the unload stays scripted:** there is no entry and no conflict. The header's "not locked yet" wording is covered by D4's one dated note.

### 2.3 `docs/v4_2_targets.md`: sections from several branches

- **Today: no conflict.** Each branch writes dated entries into its own section:
  - the pick in 4.2;
  - the unload at the end of 4.3 (`v42-unload-r2`, plus its new commit `a2f4a2e`);
  - the presentation in 4.4;
  - the cell lock's note in 6 (`docs/v4_2_cell.md` section 6, step 4).
- **Where a conflict can come from:**
  - **(i)** The unload's last entry (its lock and one-shot, or "stays scripted") and a `v42-cell` note about the unload's cell change both land at the end of 4.3. **The resolution:** keep both in date order, verbatim.
  - **(ii)** The cell lock's note in section 6 and any "as it came" C1-C5 entry from `v42-cell`. Only `v42-cell` edits section 6, so no conflict is expected.
- **Rule for any conflict in this file:** never reword a dated entry while resolving. Keep each side's text and order by date. Section 6's cell description stays as approved. Its dated note of 2026-12-10 (D2, committed on this branch after the "Why C4" paragraph) records the scripted presentation. If `v42-cell`'s cell lock note also lands at the end of section 6, keep both, by date.

### 2.4 `src/polypanda/control/cell_actors.py` (and its tests)

- **The cause.**
  - `v42-integration`'s copy differs from `v42-cell`'s tip in `PolicyPresent`. Its docstring changed, and a `begin()` now passes the cell's in-hand belief (`ctl.belief_in_hand`) to `CellPresentEnv.begin_live`. `self.judged(...)` now names `label_seen`, `premise` and `capture_speed`. These come from `v42-present-env` and the pick lock merge.
  - `v42-cell`'s in-progress sensing fix (uncommitted in `~/projects/polypanda_v42cell`) modifies `cell_actors.py`, `control/test_cell.py`, `control/tray_place.py`, `simulation/workcell.py` and `docs/v4_2_actors.md`, and adds `tests/test_grip_beliefs.py`.
  - If the fix touches the in-hand belief hook, `LiveActor.begin` or `PolicyPresent`, git will conflict on those hunks.
- **The resolution:**
  - Keep `v42-integration`'s `PolicyPresent.begin` and its `judged` keys. Layer the sensing fix's belief changes on top. If the fix renames or changes `belief_in_hand`, update `PolicyPresent.begin` to the new hook, not the reverse.
  - The presentation is scripted in every cell, so `PolicyPresent` never runs in a shift. The equivalence test still runs it.
  - Then run `tests/test_cell_actors.py` (incl. `test_a_skills_actor_through_its_live_env_is_its_envs_episode`), `tests/test_grip_beliefs.py`, `tests/test_cell_present.py` and `tests/test_v42_cell.py`.
- **Done:** the sensing fix was committed as `48106ed` on `v42-cell` and merged with `c7ab833`.
- **A semantic note** (not taken, outcome S: no learned unload runs in the cell). `merge-tree` cannot see this: if the unload locks, `PolicyUnload` will run round 3's env (`environments/cell_unload.py` changed on `v42-unload-r2`, +99/-26) through `LiveActor` with the run's `env_config.yaml`. The equivalence test must pass for the unload at the merged tree.
- **Also on the cell code:** any change to `control/`, `simulation/`, `scheduling/`, `environments/` or `evaluation/` invalidates the cell's visit-time fits (`docs/v4_2_cell.md` section 6, step 3). The sensing fix and the unload's merge must both land **before** the cell's development stage.

### 2.5 `tests/test_v42_cell.py`, `tests/test_cell_actors.py`, and the cell definitions (whichever way the unload goes)

The three guard tests and the "no lock" cases name the unload as the one unlocked skill (`docs/v4_2_integration.md` sections 2 and 5).

- **If the unload locks** (not taken, outcome S):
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
  - The targets' round-3 rule already says "every v4.2 cell takes the speed-matched scripted unload". **Pre-approved by the user on 2026-12-10 (D6), as a contingency only.** The cell agent makes the change on `v42-cell`, and only if round 3 fails. It is not made here or in advance.
  - **Done (2026-12-12):** round 3 failed. The change is `v42-cell` `87f65ef`, merged into `v42-integration` as `c7ab833`.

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

- [x] **The unload outcome**, committed on `v42-unload-r2` and merged. Either:
  - *(not taken, outcome S)* round 3's lock (all three seeds or none) and `unload_final_v1` run once at the lock commit, with the report (`scripts/unload_v42_report.py`), its results directory and its "as it came" entry in targets 4.3, then the stretch set if the user says; or
  - the record that the unload stays scripted for v4.2. That is round 3 failing (a), or its replay firing under model E, with no round 4 and no one-shot. **Done:** `049f66c` (round 3 failed), merged as `4e186f4`.
- [x] **If the unload stays scripted:** `v42-cell`'s change from section 2.5 (pre-approved, D6), made by the cell agent and merged. **Done:** `87f65ef`, merged as `c7ab833`, with the dated targets note `d8505b0`.
- [x] **The sensing fix** on `v42-cell`, committed, merged, its tests passing. It must come before any development shift that feeds a fit. **Done:** `48106ed`, merged with `c7ab833`. Its tests passed on `v42-cell`'s tip `87f65ef` (the readiness doc, section 3.1: 900 passed, 1 skipped). Rerun them at the merged tree with section 3.
- [x] **The place-gap replay's decision** (`docs/v4_2_cell.md` section 10) on the locked unload's dev rows, and check 7's (b), before the cell lock. This applies only if the unload locks. **Not needed (outcome S):** no unload locked.
- [x] **The development stage, on `v42-integration`** (D3): every cell's 3 lw fitting shifts (seeds 4-6), its fit and its svf check shift (seed 7), all at the final cell code, which means after steps 3 and 4 of section 1.
- [x] **The cell lock, on `v42-integration`** (the user's approval). **Done:** `27b1b08` (2026-12-20). One commit with every cell's Timing file, the development results, their sha256 in `cell_lock.visit_times` (`configs/v42_cells.yaml`) and the lock's note in targets section 6.
- [ ] **The C1-C5 final shifts.** Seeds 2001-2006, 30 modules, svf, once, at the cell lock's commit on `v42-integration`, via `scripts/final_cell_v42.sh` (after its `--dry-run`). Integrity checks pass in the report.
- [ ] **The cell report:** `scripts/v42_cell_report.py --md ... --json ...`, committed on `v42-integration` with an "as it came" entry in targets section 6 and `docs/v4_2_cell.md`.
- [ ] **The one dated stale-wording note** (D4), committed at merge time (section 6, D4).
- [ ] **The model cards** (`docs/model_cards.md`) for each locked v4.2 policy: the place (`cell_place_r2_seed{0,1,2}`), the pick (`cell_pick_r3_seed{0,1,2}`) and the unload if it locks (not taken, outcome S). Each with scope and limitations, as v4.1's (`5607a3d`). *2026-12-12:* the place's and the pick's cards are drafted, and the unload has a short "v4.2, not learned" card. Still left: their `TODO(release)` run directories (the archive) and `TODO(v4.2 cell)` limitation lines.
- [ ] **`docs/results.md`:** a "v4.2" section after "v4.1" (sections 362-488 are its model), covering the place, the pick, the unload, the presentation (stopped) and the cell. *2026-12-12:* drafted, with the unload's round 3 in. Still left: the cell's `TODO(v4.2 cell)` parts.
- [x] **A figure or video** (optional, as v4.0 and v4.1 had one). The episodes are chosen by a rule written into the recording script, not by eye. The file mode is 644. **Done:** the clip, `scripts/record_v42_clip.py` (`1c15865`), first in the README (`fc97d13`). Still left: attach the 1080p mp4 to the release (section 0, step 11).
- [ ] **The write-up's three pending figures** (`scripts/plot_v42_writeup.py`; item added 2026-12-11 on `v42-figures`). Each takes two commands: `--stage NAME` copies the figure's inputs into `results/` and lists each with its sha256 and source in `results/v4/v42_figures/inputs.json`; then `--only NAME` writes `docs/figures/NAME.png` and its numbers, `results/v4/v42_figures/NAME.json`. Until every input is listed, `--only NAME` refuses: exit 1, nothing written, each missing input named. Commit the PNG, the JSON, the copies and `inputs.json` together, modes 644.
  - [x] **`v4_2_unload_r3_learning`** (either outcome). **Done (2026-12-12):** staged `--from v42-unload-r2` (`049f66c`) with `--r3-pilot-only`, both pilots plotted, linked in the README and `docs/results.md`. A companion, **`v4_2_unload_r3_handoffs`** (the pilots' hand-off centring), is also done and linked. The original instructions follow: once round 3's runs have finished: `uv run python scripts/plot_v42_writeup.py --stage v4_2_unload_r3_learning --runs ~/projects/polypanda/runs`, or `--from v42-unload-r2` if the files are committed there under the names in the script's `UNLOAD_R3` (change those if they differ). Then `uv run python scripts/plot_v42_writeup.py --only v4_2_unload_r3_learning`. If pilot 2 was NO-GO and no seed trained, add `--r3-pilot-only` to both commands. Both refuse a run without a validation every 100k steps to 4M. Round 2's inputs, beside it, are listed already.
  - [x] **`v4_2_unload_r3_dev`** (only if pilot 2 was GO). **Not made (outcome S):** pilot 2 was NO-GO. `--stage v4_2_unload_r3_dev` copies `~/scratch/logs/v42_unload_r3/dev_r3b2_seed{0,1,2}.json` (or `--from v42-unload-r2`). Then `--only v4_2_unload_r3_dev`. It refuses dev JSONs without the belief (`cell_belief_at_grip`) for the policy and the script. After a NO-GO there is no such figure.
  - [ ] **`v4_2_cell_c1`** (13 cells under outcome S, read from the report): on `v42-integration`, once the cell report is committed, `--stage v4_2_cell_c1 --from HEAD`, then `--only v4_2_cell_c1`. It refuses a report with integrity problems, a pending cell or result, or shifts other than 2001-2006.

## 5. README and results items to fill in

The README on this branch has the v4.2 parts drafted (`README.md`). Final numbers are filled in from committed results files. Every pending one is a `TODO(...)` marker.

| Where in `README.md` | Filled now (source) | Still TODO |
|---|---|---|
| Status block | the unload's clause (outcome S, 2026-12-12) | `TODO(v4.2 cell)`: the headline's C1/C2 and C4 |
| Results, v4.2 table, place row | `results/v4/v42_place_oneshot/report_place_final_v1.json` (run at `dbf9f6d`) | — |
| Results, v4.2 table, pick row | `results/v4/v42_pick_oneshot/report_cell_pick_final_v1.json` (run at `c780907`) | — |
| Results, v4.2 table, unload row | "not learned" (outcome S), from round 3's record (`v42-unload-r2` `049f66c`, `docs/v4_2_unload_r3.md` sections 14-15) | — |
| Results, v4.2 table, presentation row | `docs/v4_2_targets.md` 4.4 (stopped, 2026-12-09); script dev `results/v4/v42_sets/present_dev.json` | — |
| Results, v4.2 table, cell row and C4/C5 lines | — | `TODO(v4.2 cell)`: from the cell report |
| Results, stretch sentences | place stretch and pick stretch, from targets 4.1 and 4.2 ("as it came") | — (no unload stretch: outcome S, no one-shot) |
| What I learned (v4.2) | the four the user chose (2026-12-11), round 3 added to lesson 1 | `TODO(v4.2 cell)`: the cell's lesson; delete the candidates comment |
| Limitations (v4.2) | the known misses (force, the pick's seed 0, the quarter turns, the presentation), the unload's bullet (outcome S) | `TODO(v4.2 cell)` |
| Roadmap row | place and pick, the presentation stopped, the unload's clause (outcome S) | `TODO(v4.2 cell)` |
| Roadmap, v4.3 row (D1) | "a plan, not a result", linking `docs/v4_3_plan.md` | update only if the user approves the plan before release |
| Results, the comparison (D5) | one column, the speed-matched fair script | — |
| Limitations, "The cells are mostly scripted" (whole project) | resolved to outcome S with the drafts (2026-12-12) | — |
| Hero figure at the top | the v4.2 clip (`scripts/record_v42_clip.py`, `fc97d13`) | the mp4 on the release (`TODO(release)` comment) |

**Before tagging:** `grep -n "TODO(" README.md docs/results.md docs/model_cards.md` is empty, and every README number matches its source file. An independent fact-check, as v4.1 had (`4f75cd4`), is recommended.

*Noted 2026-12-10 (a README pass on this branch; no target, result or other branch changed; the table above is left as written):* the README was filled from committed results where they exist. The sources are named in HTML comments beside each addition: `v42-unload-r2` `f611456` (`docs/v4_2_unload_r2.md`, `docs/v4_2_unload_r3.md`, `docs/v4_2_targets.md` 4.3) and `v42-cell` `50d5bc4` (`docs/v4_2_cell.md` sections 7b, 10-15).
- **Filled, independent of round 3:**
  - the status block: the unload's round 2, no lock;
  - a Results paragraph on the learned place and learned hand-offs: the place-gap replay; the clamp, its missed pre-registered bar and its adoption after the data;
  - candidate 2's unload sentence, and "What I learned" candidates 7-10;
  - two v4.2 limitation bullets: the place's off-centre hand-offs and the clamp; the true-height belief;
  - a clause in the v4.2 roadmap row: the clamp.
- **Drafted twice, in HTML comments labelled VARIANT L (the unload locks) and VARIANT S (it stays scripted):**
  - the status headline;
  - the table's unload row;
  - the unload's sentence;
  - the whole-project "cells are mostly scripted" sentence;
  - the unload's limitation bullet;
  - the roadmap's unload clause.

  *(2026-12-12: all six resolved to VARIANT S. No VARIANT text is left.)* Each keeps its `TODO(unload r3)` / `TODO(v4.2 cell)` markers for the numbers still to come, so this section's grep still catches them.
- **Still TODO:**
  - every C1-C5 number, and the results.md anchor (the cell report);
  - every round-3 number and verdict (the unload's round 3 or its stop) *(done 2026-12-12: its stop, outcome S)*;
  - the choice of 3-5 lessons *(done 2026-12-11: four chosen)*.
- **Noted 2026-12-11, the v4.3 row:** the user's wording for it is "plan approved, data sets drawn, no training yet". The approval is on `v43-plan` `a1e7a59` and the sets on `v43-dev` (`9460e17`), neither in this tree. Before release, merge `v43-plan` `a1e7a59` into `v42-integration`, or reword the row so it claims only what the released tree holds.
- **For the user** (README comment under the roadmap): the v4.3 row's wording. The v4.3 plan was approved on `v43-plan` `a1e7a59`, after this tree's merge 4. The row is unchanged.
- **New:** `docs/v4_3_writeup_outline.md`, the v4.3 write-up's sections, tables and figures and the tool or result that fills each. A plan, not a result (D1).
- **Links:** `docs/v4_2_unload_r2.md` and `docs/v4_2_unload_r3.md`, named in the drafts, exist only after step 3's merge. The README's visible text links only files in this tree. Its new place-gap paragraph links `docs/v4_2_cell.md`, whose sections 10-15 arrive with step 4's merge.

*Noted 2026-12-11 (branch `v42-figures`; no target, result or other branch changed; the tables above are left as written):* `docs/results.md` now has a v4.2 section and `docs/model_cards.md` the place's and the pick's cards, filled from the committed lock and one-shot sections (targets 4.1, 4.2 and 4.4), the round docs and `configs/cell_locks.yaml`. The README's results.md anchor is filled. Every marker left in the three files is `TODO(unload r3)`, `TODO(v4.2 cell)` or `TODO(release)` (the v4.2 model archive, section 7). `docs/v4_2_cell_run_readiness.md` was copied here unchanged from `v42-integration-dryrun2` `be04b9a`, so it outlives the throwaway branches. Section 8 below is a "What I learned" shortlist for the user. As in the README, the new text names `docs/v4_2_unload_r2.md` and `docs/v4_2_cell.md` sections 10-15, which arrive with steps 3 and 4.

*Noted 2026-12-11, updated 2026-12-12 for outcome S (branch `v42-figures`; no target or result changed):* on release day, after the cell report is committed, run `uv run python scripts/fill_v42_writeup.py` to list every remaining marker with file:line. Then run it with `--apply`, `--cell-report` and `--archive` (or `--archive-sha256`, `--archive-bytes` and `--archive-list`) to fill the structured cells with the exact committed numbers. The outcome is read from README.md, which is resolved to S. `--outcome` is not needed, and a different one is refused. An `--unload-report` is refused (no one-shot ran), and the cell report must hold S's 13 cells. The filler refuses reports with integrity problems or pending cells and never fills prose. A rerun changes nothing. What stays manual is listed in its output (section 0, step 6).

*Noted 2026-12-12 (the user's decision of 2026-12-12 on the learned pick's retry, option (a), no amendment; branch `v42-figures`; no target or result changed, the tables above are left as written):* the pick slot's retry stays as `docs/v4_2_actors.md` section 2 defines it, and it is **reported whatever the final shifts show** (`docs/v4_2_cell.md` section 17 on `v42-cell`). Three new `TODO(v4.2 cell)` markers carry it, all prose for section 0's step 6, which the filler lists and never fills:
- the README's v4.2 limitation bullet, "The learned pick gets one more try, then an operator" (it quotes no void number);
- the dated note under `docs/results.md`'s "The cell (Part III)";
- an HTML comment under the README's v4.2 lessons: whether lesson 1 cites the pick's 300 of 300 on its one-shot set against its misses in the cell. This one is for the user to decide; nothing was added to the lesson.

The pick's model card has a dated note too, with no marker: its "In the cell" placeholder takes the final count. In C3's prose (step 6), give the learned pick's failed picks per seed (first tries missed, second tries recovered, by kind and tester) beside the fair cell's, from the cell report. The void first development stage's 5 of 86 stays out of the README; in `docs/results.md` and the cell doc it is labelled void and diagnostic, never a result. `tests/test_fill_v42_writeup.py` now expects 14 of the 20 `TODO(v4.2 cell)` markers to remain after `--apply` (11 of 17 before).

*Noted 2026-12-18 (branch `v42-figures`; no target, result or marker changed; the notes above are left as written):* `docs/v4_2_cell.md` section 20 on `v42-cell` (`20aefbc`; the fix is `2faa0e4`) withdraws section 17's explanation of the void stage's second tries ("a knocked module is outside the policy's training"): the second try had been given no tester, an unreadable module's input. `docs/results.md`'s note of 2026-12-12 now has that explanation struck, with a dated correction beside it; the pick's model card has a dated correction under its note; the README's lesson-1 comment and the pick bullet's source comment have a dated line each. The 5 of 86 stays a void count and is no evidence about knocked modules, so no prose, lesson 1's included, may cite it as such. No placeholder marker was added or removed, so the filler's test keeps its expected counts.

*Noted 2026-12-19 (branch `v42-figures`; no target or result changed; the notes above are left as written):* the README's "What the full cell found before its lock" cites `docs/v4_2_cell.md` sections 17-20, as its place-gap paragraph cites sections 10-15. On this branch that file stops at section 9. Before the tag, check that sections 10-20 are present in the release tree (they arrive with `v42-cell`'s merge). Three new `TODO(v4.2 cell)` markers in that README section, all prose that the filler lists and never fills, carry what is not yet true: the bug hunt's findings F1-F6 (each once it is a committed dated note), the development stage rerun after the last fix (`2faa0e4`), and the cell lock's check of the README's two sentences on voided stages. `tests/test_fill_v42_writeup.py` now expects 18 `TODO(v4.2 cell)` markers to remain after `--apply` (15 before).

*Noted 2026-12-19, later the same day (branch `v42-figures`; no target, result or marker changed; the notes above are left as written):* `docs/v4_2_cell.md` section 21 on `v42-cell` has three more dated notes of 2026-12-19 (`aaa645e`), each a controller fix on a failure path, decided by the user before the development rerun: no unload is sent for a module knocked off TB's drawer tray, which an operator clears (`f85f4ef`); the FAIL bin comes to rest before the shift's last knock-out check (`c11875b`); and a module that no wrist turn brings to its slot is a failed insertion, not an exception that ends the shift (`906e2ac`; the exception dates from v4.1, and a changed timing exposed it in one learned cell's development shift). All three are merged into `v42-integration` at `242ca0d`, and the development stage at `a819b22` is void (`~/scratch/logs/v42_cell_void_a819b22/`), the fifth stage voided. The README's F1-F6 comment now asks for them beside the FAIL-bin accounting fix, with no number, and its lock-check comment names `906e2ac` as the last fix. Both stay comments under their markers, so `tests/test_fill_v42_writeup.py` keeps its count of 18. `docs/results.md`'s v4.2 cell section has its note for section 21 (F1-F6, `63eaaf9` and these three) since `0240c35`, the note of 2026-12-19 at the section's end; the README's bullets are still to come under its F1-F6 marker. Section 21 also finds `v42_seed0`'s lower development rate at `a819b22` to be chaotic divergence, not a bug: nothing to write. Before the tag, check that `docs/v4_2_cell.md` in the release tree has these notes (they arrive with `v42-cell`'s merge).

*Noted 2026-12-20 (branch `v42-figures`; after the cell lock `27b1b08`, while its final shifts ran; no target, lock, cell, fit, code, result or marker changed; the notes above are left as written):* a disclosure found after the lock. In 4 of the lock's 13 visit-time fits (`v41style_seed0`, `v41style_seed1`, `loo_pick_seed0`, `loo_pick_seed1`) a drive between two testers is missing, so svf plans it with its fallback (7.05–7.575 s instead of 1.5–2.45 s). That may bias C4 and the learned pick's C5 upward for training seeds 0 and 1, by an amount not known; no size is given. It is a bullet in the README's v4.2 limitations and a dated note at the end of `docs/results.md`'s v4.2 cell section, both worded to stand whatever the final shifts show. Neither holds a placeholder, so the filler's counts (24 `TODO(v4.2 cell)` before `--apply`, 18 after) and its pinned copy (`tests/data/fill_v42`, the docs at `d09aefa`) are unchanged. When the C4 and C5 prose is written (section 0, step 6), point to this note beside the seed-0 and seed-1 numbers.

## 6. Decisions (the user, 2026-12-10) and the remaining notes

**Decided by the user on 2026-12-10**, all six as recommended (relayed by the coordinator). No target changed.

| # | Decision | What it means here |
|---|---|---|
| D1 | **Keep `v43-plan` in `v42-integration`** (merge 4, `0d4e1bc`) | It goes to main with v4.2. The README's roadmap has a v4.3 row: "a plan, not a result" (done on this branch) |
| D2 | **A dated (2026-12-10) note in `docs/v4_2_targets.md` section 6:** the presentation was stopped after three pilots (the user's decision; `docs/v4_2_cell.md` section 9) and stays scripted, so the v4.2 cell is the learned chain with a scripted presentation. A note only: nothing reworded, no target changed | Done on this branch, after section 6's "Why C4" paragraph. The README claims no all-learned cell. If the unload stays scripted, a like note for it goes in at that time (the cell agent's, with D6). **Done:** `d8505b0` on `v42-integration` |
| D3 | **The cell runs on `v42-integration`,** after the unload and cell merges. Then that exact commit is merged into main with `--no-ff`, so main's tree equals the evaluated tree | Section 1, steps 3-7, and its check that nothing but docs, results and the release scripts changes after the cell lock commit. Section 4 |
| D4 | **Stale wording gets one dated note at merge time;** no rewording of old text | One note, dated the merge day, in `docs/v4_2_integration.md` (or the release commit), listing: the `cell_locks.yaml` header (the presentation "not locked yet"; the final shifts refusing "until each has its entry"), targets 4.2's "the pick joins the cell when that branch is merged", `docs/v4_2_cell.md` section 2 (the pick "not yet") and section 6, step 1 ("on main"; D3 holds), and `docs/v4_2_cell.md` sections 0-8's cell counts (section 9 holds). Not made on this branch |
| D5 | **One comparison column only:** the speed-matched fair script | The README draft's v4.2 table has the one column, and its text says the script is each skill's one comparison |
| D6 | **Pre-approved contingency:** if unload round 3 fails, `v42-cell` switches every cell to `unload: script` and drops `loo_unload` (13 cells), with matching tests and report, like `658feea` | Recorded only (section 2.5). The cell agent makes it, and only if round 3 fails. Not made here. **Done 2026-12-12:** round 3 failed. `87f65ef` was merged into `v42-integration` as `c7ab833`, and the like note to D2's is `d8505b0` |

**Notes that need no decision:**
- **Cell counts.** `docs/v4_2_cell.md` sections 0-8 say 19 cells and 190 shifts. Section 9 says 16 and 160, and the doc says section 9 holds. Under D6 the count becomes 13. Quote only the final count in the README. D4's note covers it.
- **`docs/v4_2_integration.md` section 5 predicts `v42-unload-r2` at tip `376f5c6`.** Since then it moved to `1de468c`, `37e56d6`, `0713235`, `ab4e7a4`, `e32cb69` and, during this prep, `a2f4a2e`. The prediction (clean, targets auto-merged) still holds at `a2f4a2e`.
- **The pick's verdicts.** Seed 0's "miss" (K2) stands beside two wins. The README states it per seed, with no pooled verdict. The cell runs seed 0's locked pick all the same, as the lock says.

## 7. Tag and release

The v4.1 precedent: package the models, put the archive's sha256 in `scripts/fetch_models.sh`, write the README and results, tag `v4.1` "PolyPanda v4.1", then the GitHub release with the archive and the video.

1. **The model archive.**
   - Add v4.2's runs to `scripts/package_models.py`: the place's round 2 and the pick's round 3 per seed (and their round-1 warm starts if packaged as v4.1 did its rounds). The unload's "locked round if it locks" is not taken (outcome S).
   - Run `uv run python scripts/package_models.py --tag v4.2`.
   - Put its sha256 and `TAG="v4.2"` in `scripts/fetch_models.sh`.
   - Commit both. Never commit the archive itself.
   - **Dry run done (2026-12-12):** `~/scratch/pkg_v42/package_models_v42.patch` widens `RUNS`. It applies to `v42-integration`, not to `v42-figures`, and is not committed. It wrote `~/scratch/pkg_v42/polypanda-models-v4.2.tar.gz`, 365.7 MB, sha256 `9a42c6152af7330605b2386d5ca1344575f6a981b11f4a2fea932484945f74ef`. Its logs are beside it. Still left: commit the patch on `v42-integration`, then set `fetch_models.sh`'s sha256 and `TAG` for the archive that is released (section 0, steps 8-9).
   - *Decided by the user on 2026-12-11:* v4.2's archive ships **every run behind a reported result**, as v4.1's did (its door rounds, the insertion's pilot and stopped round 1), not only the locked runs. The candidate list (earlier rounds, `cell_unload_r2_seed*`, the pilots and the stopped presentation pilots) and the size estimate are in `docs/v4_2_packaging_rehearsal.md` section 4 on branch `v42-pkg-rehearsal` (`aa1c4b8`). That rehearsal packaged only the locked runs, so its `RUNS` patch must be widened.
2. **The final docs.** README, `docs/results.md` and the model cards (sections 4 and 5), committed on `v42-integration`. Check that `grep TODO(` comes back empty.
3. **Modes:** `git diff main --summary | grep mode` is empty, with no exec bit on docs, figures or configs. Fix with `chmod` and commit.
4. **The final tests** (section 3) at the exact commit to be merged, and section 1's check that only docs, results and the release scripts changed since the cell lock commit (D3).
5. **Merge to main:** `git checkout main && git merge --no-ff <that exact v42-integration commit>` (D3). Note in the message the tips merged, the cell lock commit and the evaluated commit.
6. **Push main, then tag it:**
   - `git push origin main`;
   - `git tag -a v4.2 -m "PolyPanda v4.2"` on the merge commit, then `git push origin v4.2`.
   - Then wait for CI (ruff, `verify_install --steps 10000`, pytest).
7. **Only after the push:** `gh release create v4.2 polypanda-models-v4.2.tar.gz [video] --title "PolyPanda v4.2" --notes-file ...` (the user's rule: push before `gh release create`).
8. **Check:**
   - `scripts/fetch_models.sh` downloads and verifies the archive from the release;
   - the README's release links (`releases/tag/v4.2`) resolve.
9. **Commit trailers:** no `Co-Authored-By` trailer on any commit (the user's standing rule).

## 8. "What I learned" (v4.2): a shortlist for the user to choose from

*Drafted 2026-12-11 on `v42-figures`, from committed docs only. Not README text: the README's section keeps its ten candidates and its `TODO(v4.2 cell)` comment until the user chooses 3-5 of these (or of the README's ten), and the cell's and the unload's lessons are added. Each line names its source.*

1. **The learned skills bought their time with force.** The place and the pick are 1.45–2.35 s faster than speed-matched scripts and neither meets its lower-force target (place p90 tray force 1.7–1.9 times, pick median peak force 1.9 times): the rewards priced time and the 50 N limit, not the force in between. (Targets 4.1 and 4.2, the one-shots.)
2. **Measure a skill by the skill that comes next.** Pick seed 0 held 300 of 300 but cost the insertion 10 against 2 (K2; its verdict a miss), and round 2's height cost moved seed 1's grasps to where the insertion fails; the unload's round-2 hand-offs, reliable by its own bar for two seeds, cost the locked place 80 to 202 of 312 places. (`v4_2_pick_r2.md` section 8, targets 4.2, `v4_2_cell.md` sections 12 and 15 on `v42-cell`.)
3. **A policy finds the gaps in its judge.** The cell's inspection rule read any white as a label (192 of 300 perturbed presentations without the label wholly in view), and a presentation pilot captured blurred images with its command ahead of a moving arm and gained by failing early. (Targets 4.4; `v4_2_present_env.md` section 3; `v4_2_present_r1.md` sections 7-8.)
4. **Measure the ceiling before training.** Under the shared limits the presentation could gain at best about 0.40 s against a 0.5 s bar, so a tie was the best verdict open to it; it was trained anyway and stopped after three pilots. (`v4_2_present_env.md` section 9.8; targets 4.4.)
5. **A held-out set covers what the training feeder covers.** The pick never saw a module a quarter turn round, because the cell's feeder never presents one; on the stretch set seed 1 held none of those 157. (Targets 4.2, the stretch set.)
6. **A fix that misses its bar is still a miss.** The cell-side clamp cut the place-gap loss from 101 / 191 / 128 to 29 / 97 / 63 of 312 but missed the bar fixed before it ran; it was adopted after the data were seen and is reported as both. (`v4_2_cell.md` sections 13-15 on `v42-cell`.)
7. **At a constant learning rate, the final checkpoint lands wherever the last update left it.** The pick's round-3 pilot 1 failed its gate at its final checkpoint, while the checkpoint one update earlier inserted 116 of 120 against 109; decayed to zero, the late checkpoints stopped swinging. The unload's round-2 seed 1 ended at 49 of 60 after 55 at 1.9M. (`v4_2_pick_r3.md` sections 5-7; `v4_2_unload_r2.md` section 6.4 on `v42-unload-r2`.)

Left out of the shortlist, still in the README's ten: a pilot read on the development set counts as a round (the unload's round 1); give the learned and the scripted actor the same in-hand information (the grip-belief fix); a curriculum's rule for moving on can stall it (the unload's round-2 pilot 1). Still to come: the cell's lesson (C4) and the unload's, if any. *(2026-12-12: the unload's round 3 is now a sentence in lesson 1. The README's unload-lesson TODO was removed, so only the cell's lesson is left.)*

**Note (2026-12-11), packaging after the merges:** package the model archive only after `v42-unload-r2` is merged into `v42-integration` (both outcomes merge it; done 2026-12-12 as `4e186f4`, and the dry run in section 7 followed it). In the packaging rehearsal (`v42-pkg-rehearsal` 67bbe9f, docs/v4_2_packaging_rehearsal.md), 6 of the 7 shipped unload runs (round 2's and round 3's first pilot) could not build their env on v42-integration 93b8104 (`unknown CellUnloadConfig keys: train_hover_turn(_min)`): those fields exist only on `v42-unload-r2`. With that branch's code all 7 load.

**Decided by the user (2026-12-11):**
- **"What I learned":** the README uses four of section 8's candidates, in this order: (2) measure a skill by the next skill; (1) time was bought with force; (3) a policy finds the gaps in its judge; (5) a held-out set covers only what the training feeder covers. Candidates 4, 6 and 7 are left out.
- **Model archive, runs without a final model** (e.g. `cell_place_r1_seed2`): shipped as config and validation history only, as v4.1 shipped its stopped runs.
- **CI:** no draft pull request before merge day; one is opened from the merge-day tree, if at all.

*Decided by the user 2026-12-18, before any final cell result exists (branch `v42-figures`; no target, result or marker changed):* **the whole-cell shift clip, if it is made.** It is made only after the final report exists, and only if the user decides then that the learned cell's gain is clear enough to show. Which shift it shows is fixed now: training seed 0's cells (`v42_seed0` beside `fair`), and of the six final shifts the one with the median learned-minus-scripted judged modules per hour (ties to the lower shift seed). It is a checked replay of that committed final shift (`scripts/record_v42_shift.py --reference`, branch `v42-shiftclip-work`), not a new measurement, and its end card shows the final report's pooled numbers beside the shift's own, so one shift is never presented as the result.

*Decided by the user 2026-12-19, before any final cell result exists (no target, result or marker changed):* **the shift clip's median, made exact.** Six final shifts have no single median, so the clip shows the 3rd of the six ordered by learned-minus-scripted judged modules per hour, from the smallest gap (the lower middle: the smaller of the two middle gains), ties to the lower shift seed (`scripts/record_v42_shift.py --median-tie lower`, on `v42-shiftclip-release2` at `4003558`; `v42-shiftclip-work` has no such option). The note of 2026-12-18 is read as `lower`: its "ties to the lower shift seed" breaks ties between equal gaps in the order, not the choice between the 3rd and the 4th shift (a choice by shift seed between those two would be `--median-tie lower-seed`).

*Decided by the user 2026-12-19, before the development rerun at `242ca0d`:* **F6, the unload's one more try after a jam, stays as it is and is disclosed.** In the voided development stage at `a819b22` it fired 9 times and held the module once; the other 8 ended with an operator 7-9 s later. Its rule (not held: one more try, then an operator) is the unload slot's contract, fixed before any data (`docs/v4_2_actors.md` section 2); F6's fix, decided on 2026-12-19 after seeing development data, only gave the not-seated path that try. It is not changed again after seeing how often the try holds; the write-up states how often it held in the final shifts.

*Noted 2026-12-20 (no target, result or marker changed; the note above is left as written):* the 9 tries with 1 held above are the **voided** stage at `a819b22`. In the development stage the cell lock rests on (run at `242ca0d`, `results/v4/v42_cell/dev/` in `27b1b08`), F6 fired 13 times and held once (`v41style_seed2`, a module then sent to REWORK as not seated): development data, counted by running `scripts/v42_fix_paths.py` (on the branch `v42-fixcounts`, `081cb16`) on that stage's results in `27b1b08`. The script's output is not committed. Wherever a development count for F6 is published, it is the lock's stage (1 of 13), or it names its stage.

*Noted 2026-12-20 (no target, result or marker changed):* the README's v4.3 and v4.4 roadmap rows and its v4.4 "Next" sentence, and `docs/results.md`'s v4.4 "Next", were brought up to date: v4.3's plan approved (`a1e7a59`), the v4.2 cell lock merged into `v43-train-ready` (`3511a88`), the drive decision of 2026-12-20 (`e4db5ee`), its targets waiting on the development baselines; v4.4's pre-registration approved on 2026-12-20 (`v44-candidates4` `1106ef6`), nothing drawn or trained. Both branches are pushed.
