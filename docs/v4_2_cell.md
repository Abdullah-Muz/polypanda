# v4.2: the cell (targets section 6), from design to lock

*Status, 2026-12-22: finished. The final shifts ran once at the cell lock `27b1b08`; the results are in [results.md](results.md#the-cell-part-iii-1). This is the working record, kept as it was written at the time, so its early sections describe plans that later sections change. The controller bugs are in sections 17-21.*

*Branch `v42-cell` (from main `6f61c9e`), 2026-12-08. Everything the cell runs of [v4_2_targets.md](v4_2_targets.md) section 6 need (C1-C5), built and tested, so the cell can run as soon as the last skill locks. **No final shift ran, nor can one run yet:** the guard refuses every cell until the pick, the unload and the presentation are locked and the cell lock fixes each cell's visit times. No target changed. The smoke shifts below are development shifts (seed 4, 6 modules) and **non-binding**.*

## 0. The short version

- **The place's lock is in the lock table** (`configs/cell_locks.yaml`), exactly as the targets recorded it (2026-12-04, lock commit `dbf9f6d`), each hash checked against `runs/`.
- **The cells are named definitions** (`configs/v42_cells.yaml`, `evaluation/v42_cell.py`): `fair`, and per training seed S `v42_seedS`, `v41style_seedS` (C4), `loo_pick_seedS`, `loo_unload_seedS`, `loo_present_seedS`, `loo_place_seedS` (C5): 19 cells. Every one has every v4.2 condition and svf.
- **Skills plug in by their lock.** A learned slot takes its locked run from `configs/cell_locks.yaml`; when the pick, the unload and the presentation are locked, their entries go into that table and every cell runs them, with no other change. Until then a cell with one of them learned is refused, or, with `--candidates` (development and smoke only), the skill's candidate stands in (today the fair script) and the result is marked **non-binding**.
- **svf's visit times are fitted per cell** from the cell's own development shifts (`scripts/fit_cell_visit_times.py`, the svf check's own fit), then fixed in the cell lock (file and sha256 in `configs/v42_cells.yaml`).
- **The final shifts** (2001-2006, 30 modules, svf, once) run only through `scripts/run_v42_cell.py --final-shift` (`scripts/final_cell_v42.sh` launches all 19 cells), which refuses unless every skill is locked for every training seed, each learned slot runs its lock of the cell's own seed (sha256), the cell's visit times are the cell lock's, the tree is clean and the result new. `scripts/v42_cell_report.py` scores C1-C5.
- **The smoke shifts ran end to end:** the fair cell and the v4.2 cell of seed 0 (learned door, insertion and place from their locks; pick, unload and presentation by the scripts, non-binding), first under lw (the fitting shifts), then under svf with their fitted times. Numbers in section 5.
- **The run plan** (section 6): 190 shifts of 30 modules (76 development, 114 final), about **48 CPU-hours**; about 16 h of wall time at 3 shifts at once beside the trainings, about 6-7 h at 8 at once on the free machine.
- **The user's decisions** (2026-12-08, all seven recommendations approved): section 7. The cell's own 2 ms force watches are on every insertion and every tray place (7a); check 7 on the learned place's carried-away module (7b).

## 1. The cells

| Name | Learned (each its lock for training seed S) | Scripted (the fair cell's script) | For |
|---|---|---|---|
| `fair` | none | pick, unload (the compliant pull), presentation, place: speed-matched; search insertion; `feel_v2` door | C1, C2 (the baseline), C3 |
| `v42_seedS` | pick, insertion, door, unload, presentation, place | none | C1, C2, C3 |
| `v41style_seedS` | door, insertion | pick, unload, presentation, place | C4 |
| `loo_<skill>_seedS` (pick, unload, present, place) | the v4.2 cell's, but `<skill>` | `<skill>` | C5 |

**Every cell's conditions** (`conditions` in `configs/v42_cells.yaml`): the planned testers (A lid, B drawer, C pneumatic), 45 s tests, realistic sensing, the proposed speed limits with the speed-matched scripts, torque scale 5, real 1 mm pockets with a 1.5 mm lead-in, the strengthened place (guarded descent, two retries) with the tray camera's height-aware seat check, the cell's own 2 ms force watches on every unload, every insertion and every tray place, whatever actor (`force_watch: 2ms`, decisions 5 and 6, section 7a), the bare cell (decision 4), and svf. These are exactly the fully fair scripted cell of [v4_2_fair_baselines.md](v4_2_fair_baselines.md) section 4 (`probes/fs_shift.py`) plus the cell's 2 ms watches, which only measure; the svf check's recorded shifts pass the cell's own config check but for the watches (tested).

**How to run one** (development; never seeds 1-3, which the svf check used, nor a final seed):

```bash
# the fitting shifts (lw) of a cell, its fit, and an svf check shift:
MUJOCO_GL=egl uv run python scripts/run_v42_cell.py --cell fair --seeds 4 5 6 --n 30 --scheduler lw --jobs 3
uv run python scripts/fit_cell_visit_times.py --cell fair \
    --results results/v4/v42_cell/dev/fair_lw_n30_seeds4-5-6.json --out results/v4/v42_cell/visit_times/fair.json
MUJOCO_GL=egl uv run python scripts/run_v42_cell.py --cell fair --seeds 7 --n 30 \
    --visit-times results/v4/v42_cell/visit_times/fair.json
# the same for many cells, memory-aware and resumable:
bash -l scripts/dev_cell_v42.sh --cells "fair v41style_seed0 v41style_seed1 v41style_seed2"
# a cell with a skill not locked yet: --candidates (NON-BINDING)
MUJOCO_GL=egl uv run python scripts/run_v42_cell.py --cell v42_seed0 --candidates --seeds 4 --n 6 --scheduler lw
```

Results: `results/v4/v42_cell/dev/<cell>[_lw]_n<n>_seeds<...>.json`, run_test_cell.py's format plus `cell` (the resolved definition: actors, conditions, non-binding stand-ins), `binding`, `skills` (each slot's run and sha256, and whether it is a lock's), `visit_times` (file and sha256), and per shift `wall_s` and `max_rss_mb` (each shift in its own process, one torch thread).

## 2. The locks

**The skills' locks** (`configs/cell_locks.yaml`, read by `evaluation/test_cell.LOCK_TABLE`):

| Skill | Locked | Entry |
|---|---|---|
| door, insertion | v4.1 (2026-11-27) | as before |
| **place** | **2026-12-04, lock commit `dbf9f6d`** | `runs/cell_place_r2_seed{seed}@final`; seed 0 `354ef438210851d2` / `d4e02a7b0a2c29dd`, seed 1 `25e17f30cf2a7748` / `8c35d139c3018c58`, seed 2 `f5b68d7087eb927d` / `ed618138e9cc8c6b` (model / normalization, sha256 prefixes **as the targets' place lock recorded them**; each checked against the files in `runs/`, all six match; `env_config.yaml` `3cd34fcb369098ad` for all three, as recorded) |
| pick, unload, presentation | not yet | each joins in the same form when locked |

A side effect, by design ([v4_2_actors.md](v4_2_actors.md) section 4): `--learned S` of `scripts/run_test_cell.py` now includes the place; v4.1's learned cell is `--learned door=S,insertion=S`.

**How a skill joins the cell when it locks:** its lock entry goes into `configs/cell_locks.yaml` (run template, the doc, three seeds' hashes), as the place's did; nothing else. Two prerequisites on main first:
- **its environment's code**: a learned skill runs its env live on the cell with the run's own `env_config.yaml` read by main's config class (`LiveActor`), so the skill's env changes must be on main: the pick's round 2 and 3 changed `environments/cell_pick.py` (branch `v42-pick-r2`), and the presentation's env (`cell_present`) is only on `v42-present-env` today;
- **its equivalence test** (`tests/test_cell_actors.py::test_a_skills_actor_through_its_live_env_is_its_envs_episode`) passing for it.

**The cell lock** (`cell_lock.visit_times` in `configs/v42_cells.yaml`, empty today): per cell name, its fitted visit-times file and sha256 prefix. Written once, after every skill is locked and every cell's visit times are fitted; committed; the final shifts run at that commit.

## 3. svf's visit times, per cell

Section 6: "its visit times fitted from each cell's own development shifts and fixed at the cell lock". The tool (`scripts/fit_cell_visit_times.py`) is the svf check's own fit ([v4_2_fair_baselines.md](v4_2_fair_baselines.md) section 4: `scheduling/timing.fit`, refitted from the fair cell's lw shifts); from the svf check's three lw shifts it reproduces that check's `timing_fair_lw.json` exactly (tested). It adds the refusals: a shift of another cell (its recorded actors and conditions against the definition), a seed outside 4-99, a final seed, and a fit with any tester's door, load, unload or trip to the camera unmeasured. The Timing records its source (`observed.source`: the cell, files and sha256, seeds, commits, schedulers, binding). The final-shift guard takes only a fit for that cell from binding shifts with no fill.

**Proposed procedure** (question 1): per cell, three **lw** shifts of 30 modules (seeds 4, 5, 6: the same shifts for every cell), the fit, then one **svf** shift with the fitted times (seed 7), reported beside the fit as its check (not tuned on). Why lw: under svf this cell serves almost only the lid and the pneumatic tester (the drawer got 1 module of 30 in each svf-check shift), so a cell's own svf shifts leave the drawer's visit unmeasured; the svf check fitted from lw shifts for the same reason.

**What a fit needs:** a short shift may never make some rail drive (the 6-module smoke shift never drove from the PASS tray to A or C), and the fit refuses it. 30-module lw shifts make every drive (the svf check's did). For smoke fits only, `--fill-from` fills those medians from other shifts (the drives are the rail's, the same in every cell) and marks the fit non-binding.

## 4. The final shifts and the report

- `scripts/run_v42_cell.py --cell C --seeds 2001 2002 2003 2004 2005 2006 --n 30 --final-shift` refuses, listing every reason: a skill without a lock for any training seed (all six skills, seeds 0-2: the targets run the final shifts "after every skill and the cell are locked"), a non-binding cell, a learned slot that is not its lock's checkpoint (sha256, `evaluation/test_cell.lock_problems`) or is another seed's lock, a scripted slot running a policy, no visit times in the cell lock or a file that is not the locked one (sha256), not fitted for this cell, or fitted from non-binding shifts, uncommitted visit times, other seeds, another size, lw, a dirty tree, `--candidates`, `--visit-times`, `--max-time`, `--force`, or an existing result. `scripts/run_test_cell.py` and `probes/fs_shift.py` refuse seeds 2001-2006 altogether.
- `bash -l scripts/final_cell_v42.sh --dry-run` checks the tree, existing results, EGL, and every cell's guard (all 19, or `--cells "..."`) before anything runs; one refusal refuses the launch. **Run today (2026-12-08): every cell refused** (the pick, the unload and the presentation not locked; no visit times in the cell lock). Without `--dry-run` it runs each cell once, memory-aware, at most 3 shifts at once; `--resume-after-crash` reruns only a cell whose result is missing.
- `scripts/v42_cell_report.py [results/v4/v42_cell/final]` scores the results as fixed now, before any final result: **C1** per training seed (the v4.2 cell's pooled judged modules per hour against the fair cell's on the same shifts; higher is MET, a tie is MISSED; shifts above, descriptive), **C2** per seed (modules not tested, pooled, no more than the fair cell's), **C3** per cell (escapes, false rejects by reason, sort correctness, not sorted, operator interventions, nest force of every insertion and every unload, tray force of every PASS and REWORK place, failures by stage, robot time per job, tester utilisation, door moves failed, slams and peak forces per move kind, each learned skill's own judgement), **C4** per seed (the v4.1-style cell's throughput, not tested and robot time per job; the v4.2 cell minus the v4.1-style cell), **C5** per seed and skill (each leave-one-out cell's throughput and not tested; what the learned skill adds: the v4.2 cell minus the leave-one-out cell; the job's robot time scripted and learned). Integrity first: one commit, clean trees, `--final-shift`, EGL, seeds and size, binding, the same hidden truths per shift in every cell, each cell's actors and conditions as its definition, each learned slot its seed's lock, each cell's visit times the cell lock's. Missing cells are PENDING. `--dev` scores development shifts (never final).

## 5. The smoke shifts (seed 4, 6 modules, development, non-binding)

To prove the wiring end to end: the fair cell and the v4.2 cell of training seed 0 (the learned door, insertion and place from their locks; the pick, the unload and the presentation by the fair scripts, **non-binding**: `--candidates`). Each first under lw (the fitting shifts), its visit times fitted from that shift, then under svf with them. One shift at a time, one torch thread, `MUJOCO_GL=egl`, at `nice 10` on the shared machine (load about 8 on 16 cores from the trainings and the other agents' jobs). Results: `results/v4/v42_cell/smoke/` (and `report_dev.md`, the report in `--dev` mode on the two svf shifts). They ran on a dirty tree while the tooling was being committed (recorded `dirty`): the lw shifts at `3c51692` with the cell tooling not yet committed (committed as `3010155` after one refactor of `resolve`'s run names, the same actors), the fits and the svf shifts at `3010155` with the fit's `--fill-from` and the runner's visit-times check not yet committed (the next commit). No cell code (control/, simulation/, environments/) changed on this branch.

| Shift (seed 4, 6 modules) | Judged | Failures | Simulated | Wall (the shift; the whole process) | Peak memory (the shift's process) |
|---|---|---|---|---|---|
| `fair`, lw | 6/6 | none | 396 s | 165 s; 2 min 41 s | 1.06 GB |
| `fair`, svf (its smoke fit) | 6/6 | none | 359 s | 168 s; 2 min 43 s | 1.06 GB |
| `v42_seed0`, lw (non-binding) | 5/6 | 1 place (below) | 316 s | 153 s; 2 min 29 s | 1.31 GB |
| `v42_seed0`, svf (its smoke fit; non-binding) | 5/6 | 1 place (below) | 301 s | 137 s; 2 min 15 s | 1.31 GB |

What they show (6 modules: none of these numbers is a result):
- **Every slot ran its actor** and every job was recorded per slot. The learned door, insertion and place ran live on the cell under the shared speed limits (the governor slowed 758-832 control steps in the v4.2 cell against 248-256 in the fair cell: the policies' commands trimmed to the limits). No escape, no false reject, nothing untested.
- **The learned place** (seed 0's lock): 5 of 6 places succeeded, 5.8-6.25 s from the tray's stop (the script: 7.97 s median), its own tray force 15.5-29.5 N (the script's 4.3-25.2 N), in line with its one-shot. **In both shifts the fifth module, from the drawer (B) into PASS pocket 4, was carried unreleased for the env's 15 s budget** (`not_released`, the failure kind seed 0 showed once in its one-shot); the hand-back let it go, it fell out of its pocket, an operator cleared it (not judged; `sort_pass_tray`). The same module and tester in both shifts (their orders and hand-offs differ: lw and svf), so one case seen twice, not two independent ones. Not a wiring fault (pockets 0-3 seated in both). Checked since (section 7b): the unload's grasp had left that module 4.4 mm off-centre in the hand, beyond the place's training range.
- **The learned door** pushed 184-224 N opening the drawer (v4.1's known door-force habit, docs/v4_1_targets.md; C3 reports it per move kind).
- **The fit:** a 6-module lw shift never drives from the PASS tray to A or C, so the fit refused it ("a visit unmeasured"); the smoke fits filled those drives from the svf check's three fair lw shifts (`--fill-from`; the rail drives are the same in every cell) and are marked non-binding. Fitted (mean) load phases: fair A 13.4, B 16.7, C 18.2 s; v4.2 seed 0 A 7.8, B 8.2, C 7.7 s (the learned insertion); door moves 7.7-9.7 s against 4.4-5.0 s. Under svf both cells served C first, as the svf check found.
- **Per shift:** about 0.42-0.48 s of wall time per simulated second under today's load, so a 30-module shift (1,800-2,000 s simulated) takes about 13-16 min: **0.25 CPU-hours** is the planning figure below (the svf check's 30-module fair shifts took 12-18 min). Memory: 1.06 GB (fair), 1.31 GB (three policies); with all six policies expect up to about 1.7 GB.

## 6. The run plan

**Before the cell runs** (in order):
1. The pick, the unload and the presentation locked (each its lock in the targets), their environments' code and their lock entries on main, this branch merged, every skill's equivalence test passing. Then `bash -l scripts/dev_cell_v42.sh --dry-run` refuses nothing (without `--candidates`).
2. Done 2026-12-08: the seven questions decided (section 7), the 2 ms watches in (7a), check 7 run (7b), its decisions (a) the hand-off error recorded and (c) the slot's set-down in (7b'). **Open: (b)**, whether to act on the hand-off error rate, decided on the development stage's rate under the locked unload, before the cell lock.
3. **The development stage** (`scripts/dev_cell_v42.sh`, every cell): per cell three lw fitting shifts (seeds 4, 5, 6), the fit, one svf check shift (seed 7). At the code the final shifts will run at: a fit is invalid after any change to the cell's code (control/, simulation/, scheduling/, environments/, evaluation/).
4. **The cell lock** (for the user's approval): one commit with the 19 Timing files, the development results, their sha256 in `cell_lock.visit_times`, and the lock's note in the targets.
5. `bash -l scripts/final_cell_v42.sh --dry-run`, then `bash -l scripts/final_cell_v42.sh` at that commit (once), then `uv run python scripts/v42_cell_report.py --md ... --json ...`.

*Noted 2026-12-12 (the user's decisions; no target, lock or cell changed, the steps above are left as they were written):* step 3's first launch (outcome B, 13 cells, at `v42-integration` `d8505b0`) is **void**. The cells with the learned pick jammed after their first failed pick, from a v4.1 bug in `TestCellController.fetch`. The code is fixed, along with four more recovery gaps an audit found (each left a module unaccounted for, or the belt stalled for good), and step 3 reruns in full, every cell including `fair`, at the fixed commit. Section 17.

**Every run** (19 cells: `fair`; `v42`, `v41style` and four leave-one-out cells for each of seeds 0-2; 30 modules per shift):

| Stage | Cells | Shifts per cell | Shifts | CPU-hours (0.25 per shift) |
|---|---|---|---|---|
| Development: fitting shifts, lw (seeds 4-6) | 19 | 3 | 57 | 14.3 |
| Development: svf check shift (seed 7) | 19 | 1 | 19 | 4.8 |
| **Final shifts** (2001-2006): fair 6, v4.2 18, v4.1-style 18, leave-one-out 72 | 19 | 6 | 114 | 28.5 |
| **Total** | | | **190** | **about 48** (40-60) |

If the user decides otherwise (section 7): C4 and C5 on one pre-declared training seed (9 cells): 90 shifts, about 22 CPU-hours. C4 and C5 cells scheduled by the v4.2 cell's visit times instead of their own: 130 shifts, about 33 CPU-hours.

**Batching on this machine** (16 cores, 14 GB for WSL):
- **Beside the trainings** (about 6 GB free today): the launchers' defaults, at most 3 shifts at once (2 GB budgeted per shift, 3 GB kept free; they wait for memory). A cell's shifts run in one pool: a final cell's 6 shifts in two waves, about 30 min per cell. Development about 6.5 h, final about 9.5 h: **about 16 h of wall time**. Two development launchers on disjoint `--cells` lists halve the development stage when memory allows.
- **On the free machine:** raise `MAX_JOBS` to 6 in both launchers (6 x 1.7 GB, about 10 GB): a final cell's 6 shifts at once, about 15 min per cell. **About 8 h in all.**
- The fair and v4.1-style cells are binding today (their skills are locked), so their development stage could run before the last lock, but only if nothing in the cell's code changes afterwards (step 3); the safe order is all of it at the final code.

## 7. The user's decisions (2026-12-08)

The user approved all seven recommendations below (2026-12-08). What each means here:

1. **Visit times:** per cell three lw shifts of 30 modules (seeds 4, 5, 6), the fit, then one svf check shift (seed 7). The default of `scripts/dev_cell_v42.sh`; not run yet (it waits until every skill is locked and the cell's code is final).
2. **C4 and C5 cells get their own fit**, as every cell (19 fits).
3. **C4 and C5 on all three training seeds** (15 cells): the plan's 190 shifts stand.
4. **The bare cell** (`dressing: false`, as defined).
5. **One tray-force instrument for every place:** done (section 7a): the cell's own `TrayForceWatch` on every PASS and REWORK place job, whatever actor does it.
6. **The insertion's nest force every 2 ms:** done (section 7a), for every actor. The reason: the unload pilot showed 2 ms spikes of 50-93 N reading as 3-7 N at 50 ms.
7. **The learned place's carried-away module:** checked (section 7b); its decisions (a) and (c) done, (b) open (section 7b').

### 7a. The cell's 2 ms watches (decisions 5 and 6)

`TestCellController(force_watch="2ms")` (`run_shift(force_watch=...)`; `force_watch: 2ms` in every cell's conditions, checked by the cell's config check, recorded in the shift's config):
- **every insertion** (any insertion actor): the nest force (`control/extraction.NestForceWatch`, the same contacts as every unload's watch and as the insertion env's own) after every 2 ms physics step: the record's `peak_force` is now the 2 ms peak, with `peak_force_50ms` beside it (the same contacts sampled at the cell's control steps);
- **every PASS or REWORK place job** (the scripted place or a learned one): the cell's `TrayForceWatch` (the module against the tray) over the whole job, `tray_force` in the place's record. The scripted place keeps its own `peak_force` (the same watch over its tray place only) and a learned place its env's (`skill.peak_force`: the module against the tray or a neighbour) beside it; the report's C3 reads `tray_force`.

A learned actor's live env calls the cell's watch after each of its own physics steps (`LiveActor.run` installs the cell's physics hook as the env controller's `on_physics`). Watches nest (`TestCellController.watching`: each hook runs after the one already on, and the one before is restored). They only measure: the physics are stepped the same with or without them.

**Tested:** v4.1's default (`force_watch="v4.1"`) is unchanged bit for bit (the golden shifts of `tests/test_cell_actors.py` and `tests/test_fast_scripts.py`); a 2-module fair-conditions shift with the 2 ms watches is the shift without them exactly (records but the force readings, events, door moves, activities, timeline, the final simulation state), every insertion's 2 ms peak at least its 50 ms one and every tray place watched (`tests/test_cell_watches.py`); a learned actor's live env calls the cell's watch on every physics step (a mocked env).

**The smoke shifts again** (svf, seed 4, 6 modules, the same smoke visit times; `results/v4/v42_cell/smoke/watch2ms/`, the comparison `compare.md` by `probes/c7_watch_compare.py`): for both the fair cell and the v4.2 cell of seed 0 the modules' records but the force readings, the events, the door moves, the activities, the timeline and the KPIs are **the same as before the watches**; only the readings change. Wall time 146 s (fair) and 135 s (seed 0); peak memory 1.09 GB and 1.28 GB (as before).

| Shift | Job | Before | After: the cell's 2 ms watch | After: 50 ms |
|---|---|---|---|---|
| fair | 5 insertions (search) | 3.3-10.8 N (50 ms) | **11.7-17.9 N** | 3.3-10.8 N (the same) |
| fair | 5 places (script) | 5.4-25.2 N (its own watch) | 5.4-25.2 N (the same) | - |
| v4.2 seed 0 | 5 insertions (learned) | 8.7-14.3 N (50 ms) | **16.4-28.8 N** | 8.7-14.3 N (the same) |
| v4.2 seed 0 | 4 places seated (learned) | 17.3-22.2 N (its env's watch) | 17.3-22.2 N | - |
| v4.2 seed 0 | the carried-away place (module 4) | 29.45 N (its env's watch) | **65.6 N** | - |

The 50 ms readings equal v4.1's exactly (the same contacts). The 2 ms insertion peaks are 1.15-3.5 times the 50 ms ones (none over 30 N here). The carried-away place's 65.6 N is outside the policy's episode (whose own watch covers the tray and more, 2 ms, and saw 29.45 N): it is the slot's hand-back, which lets a module still held go where the policy left it, here about 30 cm over the tray (section 7b). Only the cell's watch over the whole job sees it.

### 7b. Check 7: the learned place's carried-away module

The smoke shifts' one learned-place failure (section 5: module 4, from the drawer B, into PASS pocket 4, carried unreleased for the 15 s budget in both the lw and the svf shift), checked on the place's env with the cell's own hand-off and the place's **training** pool; no evaluation set's hand-off was used (`place_dev_v1`, `place_final_v1`, `place_stretch_v1` untouched; the lock's recorded one-shot results were only read). `probes/c7_place_pocket4.py` (capture, chain, replay, sweep), `probes/c7_sweep_errors.py`; results in `results/v4/v42_cell/check7/`. About 40 CPU-minutes in all, one job at a time.

**1. The hand-off was unusual: the module sat 4.4 mm off-centre in the hand, and the cell believed it centred.** The shift was rerun exactly (`capture`: every place's outcome and force identical to the smoke shift) and every place's hand-off stored as the place env stores one. Module 4's in-hand belief error (truth minus belief, along the finger pads, the TCP's x) is **-4.31 mm**; the other four placed modules' are -1.23 to +0.49 mm. In the place's training pool (`cell_place_handoffs_train_v2.json`, 600 hand-offs from the fair chain; the evaluation sets come from the same generator) the module's offset in the hand along the pads is -3.44 to +1.59 mm (1st percentile -2.74 mm) and no belief error is over 2.6 mm (99th percentile 2.1 mm). The cell's belief itself was ordinary (0.07 mm; the pool's are all within 0.14 mm along that axis): the truth was not.

**2. The error is made at the unload's grasp, not by the place** (`chain`: the same shift, the module in its nest and every grasp). Before the unload, module 4 sat within 0.3 mm of its nest's centre, upright, and the camera's estimate the unload aimed at was 0.7 mm off. After the compliant pull's grasp (a half-turned grasp, yaw -3.134 rad) the module was 4.4 mm off along the pads, with the grasp's belief near centred. The other unload grasps in the shift: within 1.2 mm. The same module in the fair cell (its insertion and grasp differ: the search script, a grasp not turned) left 1.0 mm. So 1 of the 10 unload hand-offs in the two smoke shifts was beyond the training pool's range. Here the unload is the scripted compliant pull standing in for the learned unload, which is not locked yet. The final cell's hand-offs come from the locked unload.

**3. What the policy does with it** (seed 0's live episode, step by step). It aims where the module is believed to be. The module lands about 7 mm off its pocket, on the wall's top (8 mm up). The release interlock (the believed bottom within 5 mm of the floor) holds. After about three seconds sliding along the wall tops (up to 11 mm away), it rises steadily to about 30 cm and holds the module until the budget ends. The slot's hand-back then lets go where the hand is, 30 cm over the tray: the module hit the tray at **65.6 N** (the cell's new 2 ms watch, section 7a) and fell out of the pocket, so an operator cleared it.

**4. It reproduces in the place's own env** (`replay`: each captured hand-off as an explicit episode, 8 draws of the pocket's camera estimate each):

| Hand-off (belief error) | Seed 0 | Seed 1 | Seed 2 | The fair script |
|---|---|---|---|---|
| module 4 -> PASS 4 (-4.31 mm) | **0/8** (not released) | 6/8 | 7/8 | 8/8 |
| the other four (-1.23 to +0.49 mm) | 32/32 | 31/32 | 32/32 | 32/32 |

**5. The tolerance is the training range** (`sweep`: 8 training-pool hand-offs from the drawer B into PASS pocket 4, the pockets before it filled; the module moved along the pads in the hand by -4 to +2 mm with the belief kept. The policy is told nothing out of its training range. Success by the resulting belief error):

| Belief error (mm) | Seed 0 | Seed 1 | Seed 2 | The fair script |
|---|---|---|---|---|
| -6 to -3 | **2/14** | 9/14 | 10/14 | 14/14 |
| -3 to -2 | 6/8 | 8/8 | 7/8 | 8/8 |
| -2 to +2 | 31/31 | 31/31 | 31/31 | 31/31 |
| +2 to +3 | 3/3 | 2/3 | 3/3 | 2/3 |

Moving the belief instead (an earlier sweep, discarded) is not a test of this case: the policies fail at once with a belief they never saw in training (over 0.14 mm), which the cell's grasp model never produces.

**Diagnosis.** This is **a systematic gap at the edge of the training distribution, not a rare draw**:
- Inside the in-hand errors the place was trained on (about ±2.6 mm), every locked seed places as its one-shot says. In the one-shot, pocket 4 was 48/48 for seed 0, and no drawer-specific weakness shows.
- Beyond about -3 mm along the pads, seed 0 fails almost always and seeds 1 and 2 about a third of the time. The fair script, whose guarded descent stops on the wall and re-centres from the tray camera, does not fail.
- The one-shot could not have shown this. Its hand-offs come from the same generator as the training pool, which never makes such an error.

**The place lock is not changed by this.** Its recorded performance holds for the hand-off distribution it was locked on, and nothing here touches its runs, its targets or its sets. What the lock does not cover is a cell whose upstream sometimes hands over a module more than about 3 mm off-centre in the hand. How often the final cell does that depends on the locked unload, unknown until it locks. The cell's C1-C3 count whatever happens, as decided.

**Put to the user** (the decisions: section 7b'):
- (a) **Measure the rate in the development shifts** (recommended): record, at each place hand-off, the in-hand belief's error (truth minus belief: an evaluation-only reading, like the force watches). Then the development stage shows how often the locked unload hands over beyond about 2.6 mm, before the cell lock. Small, tested like the watches.
- (b) If that rate is material: a place round 3 trained on hand-offs with larger in-hand errors (a re-lock), or an upstream fix (the unload's grasp, or an in-hand belief refined from the vision station's image). Either is a skill or cell change for the user to approve.
- (c) **The slot's hand-back after an unreleased place** lets go wherever the actor left the hand, here 30 cm over the tray (65.6 N, the module out of its pocket). A hand-back that lowers to just over the tray before letting go would make such a failure gentler for every actor alike. It is a change to the slot's contract.

### 7b'. The user's decisions on check 7 (2026-12-08)

**(a) Approved, done: each place hand-off's in-hand belief error, a measurement only.** With the cell's `force_watch: 2ms` (every v4.2 cell's conditions, already checked by the config check; no new option), `place_job` reads, before the place actor starts, the module's true centre in the TCP frame minus the cell's belief of it (`TestCellController.handoff_error`; with sensing "truth" the belief is the truth, so 0) and records it in the place's entry: `handoff_error_mm` (x along the finger pads, y the closing direction, z) and `handoff_error_xy_mm` (horizontal). It only reads the simulation: the 2-module test shift is the shift without it exactly. The report (`scripts/v42_cell_report.py`, development and final alike) gives per cell, in C3's JSON (`handoff_error`) and a table under C3: the places, median/p90/max, the count over 3 mm, and places in their place out of places per error bin (0-1, 1-2, 2-3, over 3 mm; every place, and the trays' alone). v4.1's default records nothing new.

**(b) Deferred, OPEN:** whether to act on the rate (a place round 3 on hand-offs with larger in-hand errors, a re-lock; or an upstream fix: the unload's grasp, or an in-hand belief refined from the vision station's image) waits until (a) gives a rate under the **locked** unload, i.e. from the development stage at the final code. Nothing is implemented for it. It is to be put to the user with the development results, before the cell lock.

**(c) Approved, done: a change to the place slot's contract.** Before, a module still held when the place actor returned was let go wherever the hand was. Now the slot (`TestCellController.run_slot`, `cell_actors.set_down_held`), the same for every actor, scripted or learned, before the contract's *after* is checked: the hand straight up to the carry height if lower, over the target as the cell believes it (the pocket's or the bin's centre, through the cell's in-hand belief, never the module's true pose), down until the module's bottom is 5 mm (`SET_DOWN_CLEARANCE`) over the tray's walls (the FAIL bin: the cell's own drop, 5 cm over its walls), let go, back to the carry height; recorded as `released_by_slot` and `"set_down"` in the place's `hand_back`. (`PolicyPlace` no longer lets go itself; it rises if low and returns.) The contract is written in `cell_actors.PlaceActor` and `docs/v4_2_actors.md` section 2. **v4.1's default is unchanged bit for bit, without a switch:** the scripted places (and v4.1's) always let go themselves, so the step never acts for them (the golden shifts of `tests/test_cell_actors.py` and `tests/test_fast_scripts.py` pass unchanged). It changes only a learned (or other) place that returns holding the module, in every configuration, which is the intended contract change.

**Tested** (`tests/test_cell_watches.py`, `tests/test_v42_cell.py`): the 2-module fair shift with the 2 ms watches equals the one without them but the force and hand-off readings, and every place carries a hand-off error (some non-zero, with realistic sensing); a place actor that returns holding the module has it set down by the slot, the contract after the job kept (`check_contracts`), recorded, the tray force under 30 N; the report's hand-off counts, bins and an old shift without the reading.

**The smoke shifts again** (svf, seed 4, 6 modules, the same smoke visit times, against `smoke/watch2ms/`; `results/v4/v42_cell/smoke/setdown/`, `compare.md` by `probes/c7_setdown_compare.py`, `report_dev.md`):
- **fair:** every module's record (but the new hand-off readings), the events, door moves, activities, timeline and KPIs the same as before. Wall 133 s, 1.10 GB.
- **v4.2 seed 0 (non-binding, `--candidates`):** modules 0-3 and 5 the same exactly. Module 4's case reproduces (drawer B to PASS pocket 4, the policy's episode unreleased for its 15 s, `skill` identical): the slot now set it down instead of dropping it. Its outcome is unchanged (out of its pocket, "fallen at the pass_tray", one operator intervention, `sort_pass_tray`), so the KPIs are the same; only its place job is 4.15 s longer (17.4 to 21.55 s; the shift ends 4.15 s later, as module 4 was its last job, the events and that activity shifted by it). Wall 122 s, 1.33 GB.

| Module 4 (v4.2 seed 0) | Before (c) | After (c) |
|---|---|---|
| hand-back | let go about 30 cm over the tray | set down: let go 5 mm over the walls, over the believed pocket |
| tray force, the cell's 2 ms watch over the job | **65.6 N** | **29.5 N** (the episode's own peak, its env watch 29.45 N: the set-down added nothing higher) |
| outcome | out of its pocket, operator | out of its pocket, operator (the same) |
| place job | 17.4 s | 21.55 s |

Why it still fails: the set-down aims by the cell's belief, which is what was wrong (the module 4.46 mm off along the pads, pockets 1 mm per side with a 1.5 mm lead-in), so the module lands on the wall's top and tips. (c) makes the failure gentler, not a success.

**Hand-off errors in the smoke shifts** (horizontal, truth minus belief):

| Shift | Places | Median / p90 / max mm | Over 3 mm | In place by bin: 0-1 / 1-2 / 2-3 / >3 mm |
|---|---|---|---|---|
| fair | 6 | 0.97 / 1.33 / 1.41 | 0 | 3/3, 3/3, 0/0, 0/0 |
| v4.2 seed 0 | 6 | 0.84 / 3.23 / 4.46 | 1 (module 4: -4.46 along the pads) | 3/3, 2/2, 0/0, 0/1 |

Module 4's -4.46 mm (read at the place job's start, before the actor) is check 7's -4.31 mm, read at a slightly different moment (there: the hand-off as the place env stores it). The unload here is still the scripted compliant pull standing in for the learned one, so these are not the locked unload's rate (b).

### 7c. The questions as they were put (for the record)

1. **How a cell's visit times are fitted.** Section 6 says only "from each cell's own development shifts". *Recommendation:* three **lw** shifts of 30 modules per cell (seeds 4, 5, 6, the same for every cell), as the svf check's fit was made (three lw shifts); under svf a cell leaves the drawer almost idle (1 module of 30) and its visit unmeasured. Then one svf shift per cell (seed 7) with the fitted times, reported as the fit's check and never tuned on. (Implemented as the default of `scripts/dev_cell_v42.sh`.)
2. **Do the C4 and C5 cells get their own visit times?** "each cell's own" read literally: yes. *Recommendation:* yes. svf's choices follow the cell's own times (a v4.1-style cell's scripted jobs are slower than the v4.2 cell's); scheduling it by the v4.2 cell's times would put a scheduling difference into C4 and C5. Cost: 60 more development shifts (15 CPU-hours) than reusing the v4.2 cell's.
3. **Which training seeds run C4 and C5.** Section 6 says "each seed judged separately" for C1; C4 and C5 name no seed. *Recommendation:* all three (15 cells), as v4.1's cell lock ran every seed, so that no seed is picked after the results. Alternative: one seed declared now (5 cells; about 25 CPU-hours less).
4. **The dressed or the bare cell.** v4.1's final cells ran dressed (signs, floor tape, the bench extension: visual geoms, no contacts); the svf check (decision 8's evidence) and the fair baselines' shifts ran bare. *Recommendation:* bare, the conditions svf was checked under (and faster to render); `dressing: false` in `configs/v42_cells.yaml`, one line to change. Whether the dressing enters the scanner's or the vision camera's images was not checked.
5. **The tray force of a learned place (C3).** The scripted place's is the cell's `TrayForceWatch` (module against the tray, every 2 ms); a learned place's is its env's own 2 ms watch (module against the target's fixture or a neighbour), recorded as the job's `skill.peak_force`. Nearly the same quantity, not one instrument. *Recommendation:* before the cell lock, install the cell's `TrayForceWatch` around every place-slot job (`control/test_cell.place_job`; it only reads the simulation), tested against the defaults bit for bit, so C3 compares every actor on one watch. Not done here: it touches the controller every skill branch shares.
6. **The insertion's force in C3.** The cell watches the insertion's nest force every 50 ms control step (v4.1's watch; plan section 3 item 4: "the insertion as now"); the unload's and the tray's watches are 2 ms; a learned insertion's own env watch is 2 ms (in its `skill` record). *Recommendation:* report as is, stated beside C3; or, with question 5, move the cell's insertion watch to the 2 ms physics hook for every actor.
7. **The learned place's carried-away module (section 5).** *Recommendation:* before the cell lock, one env-side check of the locked place (seed 0, and seeds 1-2 alike) on drawer hand-offs into PASS pocket 4 (about 10 CPU-minutes, outside every evaluation set), and record what it shows with the cell lock. Nothing in the locked place changes either way; the cell judges it as it comes.

## 8. Files and tests

- `configs/cell_locks.yaml`: the place lock. `configs/v42_cells.yaml`: the cells, their conditions, the fair scripts, the candidates, the cell lock.
- `src/polypanda/evaluation/v42_cell.py`: the definitions resolved (`resolve`, `run_kwargs`), the shift's config check, the guards (`missing_locks`, `final_problems`, `visit_times_problems`, `dev_seed_problems`).
- `scripts/run_v42_cell.py` (a cell's shifts), `scripts/fit_cell_visit_times.py` (the fit), `scripts/dev_cell_v42.sh` (the development stage, batched), `scripts/final_cell_v42.sh` (the final launcher), `scripts/v42_cell_report.py` (C1-C5). `scripts/run_test_cell.py`, `probes/fs_shift.py`: refuse 2001-2006.
- `tests/test_v42_cell.py`: the 19 cells and their conditions; the fair cell is the svf check's; the cells differ only where section 6 says (a mocked full lock table); an unlocked skill refused or non-binding; a new lock needs no change, a candidate takes its seed; development seeds; the final guard refusing today, passing with every lock mocked (a dry run that runs nothing) and refusing each gap; the fit reproducing the svf check's times and its refusals; the report's C1/C2 (a tie missed), C4, C5, PENDING, integrity, the tray force from either watch. `tests/test_cell_actors.py`, `tests/test_cell_learned.py`: the place lock against the targets doc; a seed's learned cell now includes the place.
- Smoke results: `results/v4/v42_cell/smoke/` (the four shifts, the two smoke fits, `report_dev.md`); with the 2 ms watches `smoke/watch2ms/` (two shifts and `compare.md`).
- The 2 ms watches (section 7a): `control/test_cell.py` (`force_watch`, `FORCE_WATCHES`, `watching`), `evaluation/test_cell.run_shift(force_watch=...)`, `tests/test_cell_watches.py`; `probes/c7_watch_compare.py`.
- Check 7 (section 7b): `probes/c7_place_pocket4.py`, `probes/c7_sweep_errors.py`, `results/v4/v42_cell/check7/`.
- Check 7's decisions (section 7b'): `control/test_cell.py` (`handoff_error`, `place_job`, `run_slot`), `control/cell_actors.py` (`set_down_held`, `SET_DOWN_CLEARANCE`, `PlaceActor`, `PolicyPlace`), `scripts/v42_cell_report.py` (`handoff_errors`), `docs/v4_2_actors.md` section 2; `probes/c7_setdown_compare.py`; `results/v4/v42_cell/smoke/setdown/`.
- Tests at check 7's decisions, serially: `uv run ruff check .` passes; `tests/test_v42_cell.py` and `tests/test_cell_watches.py`: 21 passed; `tests/test_cell_actors.py`, `tests/test_fast_scripts.py`, `tests/test_cell_learned.py`, `tests/test_test_cell.py`: 75 passed, 1 skipped (the goldens unchanged).
- Tests at the commits, serially: `uv run ruff check .` passes. `tests/test_v42_cell.py` and `tests/test_cell_watches.py`: 19 passed. `tests/test_cell_actors.py` (v4.1's golden shifts bit for bit), `tests/test_fast_scripts.py` (the phase-1 golden shift), `tests/test_cell_learned.py`, `tests/test_test_cell.py`: 75 passed, 1 skipped (the presentation's equivalence case: its env is not on main). Before the watches: with `tests/test_v41_cell_report.py` and `tests/test_scheduling.py`, 66 passed, 1 skipped.

## 9. Change of 2026-12-09: the presentation stays scripted in every cell

**Why.** The learned presentation was stopped under its pre-agreed rule (branch `v42-present-env`, 69f9a90; `docs/v4_2_targets.md` section 4.4): it stays scripted and is never locked. The cells above still listed it as learned, and the final shifts' guard required every skill locked, so the v4.2 cell's final shifts could never have run. The user approved the change (2026-12-09). Sections 0-8 are left as they were written; where they say otherwise, this section holds.

**What changed** (`configs/v42_cells.yaml`, `evaluation/v42_cell.py`, `scripts/v42_cell_report.py`):
- **The v4.2 cell** learns the pick, the insertion, the door, the unload and the place; **the presentation runs the fair cell's speed-matched script** (`present: script`) in it, as in every other cell.
- **`loo_present` is removed** (not kept as a non-running duplicate). With the presentation scripted it would be the v4.2 cell itself, shift for shift. The other leave-one-out cells drop the presentation from their learned slots too, so each is still the v4.2 cell with exactly one skill scripted (`loo_pick`, `loo_unload`, `loo_place`). No other cell changes: `fair` and `v41style` are as before.
- **The final shifts' guard** (`missing_locks`, through `final_problems`) now requires a lock only for the skills some cell learns (`learned_skills`: pick, insertion, door, unload, place), not for every skill. Every other check is unchanged: each learned slot must run its lock of the cell's own seed, and a scripted slot that runs a trained policy is refused. The report's C5 lists the leave-one-out cells that exist (`loo_skills`).
- **Tested** (`tests/test_v42_cell.py`): the cells are the 16 below, and the presentation is the script in every one. With every learned skill locked and no presentation lock, every cell passes the guard. A learned skill with no lock (the unload, today) is refused, in the fair cell too, and so is a lock missing seeds 1 and 2. A trained presentation in a cell where it is scripted is refused.

**The counts, now:** 16 cells: `fair`; and `v42`, `v41style`, `loo_pick`, `loo_unload` and `loo_place` for each of seeds 0-2. The run plan of section 6 becomes 160 shifts of 30 modules instead of 190: 64 development (48 lw fitting, 16 svf check) and 96 final (fair 6, v4.2 18, v4.1-style 18, leave-one-out 54), about 40 CPU-hours instead of 48. The fits are 16 (decision 2: each cell its own).

**The analysis plan is unchanged.** Nothing pre-registered depends on the number of cells:
- C1 and C2 compare each seed's v4.2 cell with the fair cell, each training seed separately, with no correction across cells.
- C3, C4 and C5 are reported, with no bar and no test across cells.

What changes is only what C5 can show: it has no presentation row, since there is no learned presentation to leave out. And the v4.2 cell (C1-C3) now measures every v4.2 motion learned except the presentation, which runs the fair script in both cells compared.

## 10. The place-gap decision rule (check 7's open (b)), 2026-12-09

**Written and committed before any development number of the learned unload's round 2 existed.** When this was written, its seeds were still training and no `dev_seed*.json` had been written or read. The user approved writing the rule now.

What was known:
- The unload's pilot 2 (probe A, `docs/v4_2_unload_r2.md` section 5.4 on `v42-unload-r2` 468545b). The learned unload left the module **+4.7 mm off-centre along the fingers** at the median. Of its 99 successes, 88 were over 3 mm off on either axis (the script: 0), 17 along the pads.
- Check 7 (section 7b), which moved the module **along the pads only**.

Nothing here changes a lock, a target or a set. The only numbers produced for this section are the tests' and the training pool's ranges below.

### 10.1 First: the cell's in-hand belief after a learned unload (a finding, for the user)

**The finding.** The cell's in-hand belief is "the belief its last grasp left" (`TestCellController.in_hand`, written by `grasped` through `sensing.in_hand_from_grasp`).
- Only the scripted grasps write it: `scripted_cell.pick`, and `scripted_tending`'s pick and unload.
- `PolicyUnload` writes none, on this branch and on `v42-unload-r2` 468545b. Nor does `PolicyPick`.
- The dict is never cleared.

**What follows.** After a learned unload, `belief_in_hand` returns one of two things:
- an entry that an earlier scripted grasp of the same module body left, if any; or
- None. Then `PolicyPlace` hands over no belief, and the place env takes the module's **true** place in the hand (`CellPlaceEnv.begin_live`).

So in the v4.2 cell the learned place would be told the truth, while the fair cell's place works from its grasp's belief. Section 6 does not allow that difference: every v4.2 condition, realistic sensing included, applies to both cells. Decision (a)'s hand-off error would also read 0 for those places.

This has not shown so far because every v4.2 shift ran the scripted compliant pull as the unload's stand-in, and that pull records its grasp.

**Recommendation** (a cell change, the user's decision; not done here). Record the belief at a learned unload's grip, and a learned pick's, as the scripted grasps do: `in_hand_from_grasp` with the camera estimate the actor aimed by, at the TCP when the fingers close. Test it like (a), before the cell's development stage.

**Why it matters for this rule.** With a grasp belief, an offset the unload makes **at the grip** goes into the belief, and so into the place's in-hand input (obs `in_hand`: the belief itself, 3 values). Only what moves **after** the grip, plus the camera's error, goes into the belief's error. The measurement therefore runs both extremes (10.2).

**The place's training range** (`cell_place_handoffs_train_v2.json`, 600 hand-offs, TCP frame, mm; computed for this section):

| Axis | The belief (the `in_hand` input) | Truth minus belief |
|---|---|---|
| x, along the pads | -0.11 to +0.14 | -3.43 to +1.50 (p1 -2.73, p99 +1.20) |
| y, across (the closing axis) | 0 | -0.07 to +0.03 |
| z, along the fingers | -2.20 to -0.28 | -0.44 to +0.07 |

Probe A's +4.7 mm along the fingers is about ten times the largest z error the place was trained on, on an axis check 7 never moved. Its effect on the place is not known.
- With the hand pointing down, +z means the module's bottom is lower than believed. It meets the pocket's floor, or a wall's top, about that much sooner than the place expects.
- The release interlock judges the **believed** bottom (within 5 mm of the floor).

The measurement is what finds out.

### 10.2 The measurement (`probes/place_gap_replay.py`)

- **The data:** the locked unload's development evaluation per seed. This is the JSON of `scripts/evaluate_unload_policy_dev.py` on `unload_dev_v1`; the replay uses `in_hand_mm` from its successful rows.
  - **Binding:** the evaluation of the checkpoints the unload lock names. If round 2 locks, that is round 2's `dev_seed{s}.json`.
  - **When:** run it before the unload lock, on the lock candidate's rows, so that option (iv) stays open (10.4).
- **The episodes:** `place_dev_v1`, all 312 (digest `34225fd88c65`). Each episode is as the set gives it: target, neighbours, tray, hand-off and noise seed. Only the module's place in the hand changes:
  - its true centre becomes the cell's belief plus the unload's offset `u`, along x and z;
  - y stays as the hand-off has it (the fingers centre it, and the grasp model takes it as centred);
  - tilt is not replayed (U1 keeps it under 2 degrees);
  - the grasp weld moves with the module, as in check 7's sweep.
- **The offsets:** unload seed s's successful episodes. Episode i takes a fixed permutation of them, repeated (`numpy default_rng([20261209, s])`). With about 198 successes, each offset is used once or twice.
- **The pairing:**
  - Unload seed s with place seed s (the v4.2 cell of seed s chains them).
  - The speed-matched fair script place (`FAIR`, `fast_scripts`, in its own development env, as `results/v4/v42_sets/place_dev.json`) runs the same episodes with the same offsets.
  - The reference is each actor's committed rows on `place_dev_v1` as it is: the locked seeds 305, 311 and 312 of 312, the script 312 of 312.
- **Two belief models** (the cell's real case lies between them, 10.1):
  - **E (the error):** the belief stays the set's, so the module is off by `u` from where the place is told it is. This is check 7's case.
  - **I (the input):** the belief is the module's true place (y 0, as the grasp model gives it), so the whole offset is in the place's `in_hand` input.
  - Without 10.1's fix, the cell runs model I exactly.
- **Jobs:**
  - First, `check --n 40` per seed: the first 40 episodes, with no offset, must give the committed rows exactly, as the lock's check did. If any differ, nothing is run.
  - Then 12 replays: 3 seeds × 2 models × (policy, script), 3,744 episodes. One job at a time under `nice`, with torch threads 1.
  - Then `judge`.
  - Time: about 7.5 min per policy run and 15 min per script run (the committed development runs' wall times). About 2.5 CPU-hours, more if failures run to the 15 s budget.
- **Limits:**
  - No final or stretch set of any skill: `load_dev` refuses every set but the development sets, and the replay refuses any unload evaluation not on `unload_dev_v1`.
  - A replay never overwrites. Only a crashed job is rerun.
  - The replay runs once on the binding data. There is no second look with other assignments or noise draws.

### 10.3 The trigger

For each paired seed s, under each belief model:
- **T1, the place's loss.** Count the episodes the same locked policy fails with the unload's offsets but places on the set as it is, minus the reverse (same episodes, same noise seeds). T1 holds if this **net loss is at least 4 of 312 (over 1 %)**. In absolute terms, success under the unload's hand-offs below **302 / 308 / 309 of 312** for seeds 0 / 1 / 2.
- **T2, against the script** (section 3's non-inferiority test, P1's second half). Under the same offsets, the policy has more policy-only failures than the script has script-only failures, with exact two-sided McNemar **p < 0.05**.
  - T2 counts only where the same test on the set as it is is not already significant.
  - Seed 0's already is (7 / 0, p 0.016: its development read missed P1, its one-shot met it). So for seed 0 only T1 applies.
- **The rule fires if T1 or T2 holds for any seed under either model.**

Why either model counts:
- Each model puts the whole offset in one channel. The cell, after 10.1's fix, splits it.
- Without the fix, the cell runs model I exactly.

**Why 1 % (X).**
- **It is P1's scale.** P1 allows at most 5 failures in 624 (0.8 %; Wilson upper bound under 2 %), and seed 1 met it at the limit. A loss of over 1 % from the hand-offs alone is more than P1's whole allowance: a place that met P1 on its own hand-offs would miss it on the cell's. Past that point, the lock's reliability no longer describes the place in the cell. A loss of 3 or fewer of 312 is within one P1 allowance and within the few marginal episodes any perturbation flips either way.
- **It is relative, not absolute.** Seed 0 is 305 of 312 (97.8 %) on `place_dev_v1` as it is. A fixed bar such as 99 % would fire on the place's own spread, not on the unload. Comparing the same policy on the same episodes isolates the offsets.
- **Throughput is not what binds.** In the cell, a failed place costs about 17 s of robot time (check 7: the 15 s budget plus the set-down, against about 4.5 s) and an operator call. At 1 %, that is about 0.2 s per module against about 70 s. What binds is reliability: sort correctness and operator calls (C3), and the place's own target.

**Reported either way** for each seed and model: the net loss, the script's own net loss, the failure kinds, and success by the offset's size along each axis.

**Below the trigger: nothing changes.**
- The locked unload and the locked place run as they are.
- The replay's table is recorded with the cell lock, as description only.
- C1-C3 count whatever happens in the shifts, as decided (7b'), and decision (a)'s table gives the rate in the cell.

**If the rule fires,** it is put to the user with the numbers and 10.4's recommendation. Nothing is implemented before approval.

### 10.4 Fix options, ranked

| | The fix | How it is tested | Cell time | Rounds and locks |
|---|---|---|---|---|
| **(iv)** | **The unload's grasp** (on check 7's list in (b)). Only while the unload is not locked and its round 3 is unused. A round-3 config, committed before it trains, that also rewards a centred grasp (the in-hand offset at the hand-off). U1-U3 unchanged. | The unload's own development read, then this replay on its rows. The rule must not fire. | none | An unload round (its last), at round 2's training time per seed. No place re-lock. |
| **(i)** | **A scripted re-centre between the unload and the place.** The module is set down at a fixed spot (e.g. at the vision station's stop) and re-gripped with the speed-matched scripted pick's grasp, aimed by the camera. The place then gets a scripted grasp's hand-off and belief. | This replay on hand-offs made by the new step (from a training stream, not an evaluation set): the rule must not fire. Then the 2-module test shift and a smoke shift. The added time is measured on development shifts. | **About a set-down plus a scripted grip per module** (not measured; likely several seconds, more than the learned place's 1.5 s gain) | None: both locks untouched. A cell change (the cells with the learned unload). |
| **(iii)** | **The measured offset into the place's belief.** Not viable as it is: the obs carries the belief itself (`in_hand`), trained on the ranges in 10.1, and check 7's discarded sweep failed at once beyond 0.14 mm along x. Without retraining there is only a variant: **clamp the `in_hand` input to its training range** while the module's believed position (obs `module`) carries the offset. Untested. It addresses model I only: it needs the offset in the belief, which 10.1's grasp belief has for the grip but not for later slip. | The replay under model I with the clamp: the rule must not fire under I. Inside the training range the clamp is the identity, so `check` must still reproduce the committed rows. | none | No round. It changes the locked actor's input, so it is a **lock amendment** for the user. |
| **(ii)** | **A place round 3 on the off-centre distribution.** The place lock says round 2 is the last (round 3 not used, the user's decision). Section 5 says a learned unload's changed hand-offs are "measured in the cell, not retrained for". So this is possible only if the user reopens both. | Round 3's development read. Then the replay, a re-lock, and a one-shot on **new** final and stretch sets: `place_final_v1` and `place_stretch_v1` were used once (2026-12-04), and reusing them would break the one-shot discipline. | none | 11-14 h of training per seed (targets section 8). A new training pool with the unload's offsets (from its training stream). A re-lock. |

**The ranking:** (iv), then (i), then (iii), then (ii).
- (iv) removes the cause in both channels, costs no cell time and keeps the chain learned.
- (i) is the sure fix but costs cell time.
- (iii) addresses only the input channel and touches the lock.
- (ii) reopens a closed decision and needs new one-shot sets.

**The recommendation, by what fires:**
- **Under model I only:** first try **(iii)'s clamp**, because it costs no cell time and no round. If it does not clear the trigger, go on as for E.
- **Under model E (or both):** **(iv)** if the unload is not locked and its round 3 is unused. Otherwise **(i)**, with its added time counted and reported.
- **(ii)** only if the user reopens the place's rounds.

### 10.5 Rules

- **One-shot discipline.** The measurement and the test of any fix use only development data: `place_dev_v1`, the unload's development rows, and training streams. No final or stretch set of any skill is touched. A fix that needs a re-lock gets new one-shot sets.
- **The locks.**
  - The place lock (dbf9f6d) and the unload's lock stay untouched unless a new round is run; then a re-lock follows section 5's rules.
  - (i) and (iii) change the cell or the actor's input, never the policies. (iii) is a lock amendment for the user.
- **Fixed now.** The trigger, X, the belief models, the pairing and the offsets' assignment are not changed after any number is seen. The replay runs once on the binding data.
- **The learned chain is the headline.** A scripted helper such as (i) is reported as one, beside the learned chain, and its time is counted against the learned cell. The fully scripted cell stays the side-by-side baseline, and C5's leave-one-out cells show what each piece adds.

### 10.6 Files and tests

- **`probes/place_gap_replay.py`:**
  - `check`: the plumbing.
  - `run`: one replay.
  - `judge`: 10.3 over the 12 replays and the committed references.
- **`tests/test_place_gap_replay.py`** (8 passed), on synthetic offsets only; no unload evaluation is read:
  - only the successful development rows are used, and other sets are refused;
  - the assignment is fixed;
  - the moved hand-off under E and I: the set's own hand-off untouched, the weld moved with the module;
  - T1 does not fire at a net loss of 3 and fires at 4;
  - T2, and its exception for a seed already significantly worse than the script (seed 0's case);
  - `judge` refuses a policy and a script run on different offsets;
  - in the place env (seed 0's run env, a training-pool hand-off, offsets up to 4.7 mm), the module is held where it was moved after the reset's settle, within 0.5 mm.
- **The plumbing check as a test:** `check --seed 0 --n 2` gave 0 mismatches in 4 episodes against the policy's and the script's committed development rows. `uv run ruff check` passes on both files.

## 11. Change of 2026-12-10: the in-hand belief at learned grips (section 10.1's finding, approved)

**Why.** Section 10.1: a learned unload's or pick's grip recorded no in-hand belief, so the place was handed an earlier grasp's belief or none (then the module's true place). The user approved the fix (2026-12-10). Locks, targets and sets are untouched; no development shift was run for it.

**What changed:**
- **Every verified grip in the cell drops the old belief.** `Workcell.attach` calls the cell's `on_attach` hook (a class attribute, None by default: v4.1 and the skills' own scenes call nothing). `TestCellController` installs `_on_attach`, which drops the module's belief at every grip, scripted or learned. The scripted pick and unload then record theirs right after, as before (`grasped`).
- **A learned grip records its own, as a scripted grasp does.** `PolicyPick.pick` and `PolicyUnload.unload` run inside `LiveActor.gripping` (`TestCellController.grip_aim`). The part's old belief is dropped as the actor starts, and each verified grip of the part in its live env records `grasped(part, centre, faces)`, which is `sensing.in_hand_from_grasp` at the TCP as the fingers have closed.
  - The information is the scripted grasp's: the cell's camera estimate (`seen`) of the same job, as handed to the actor (TestCellController.unload's `seen(cube)`; PolicyPick's `ctl.seen(part)`).
  - With the cell's sensing "truth" the env's own estimate is used, and no belief is read then.
  - A regrip inside an episode records again: the last grip's belief is the one kept.
- **The tray place's regrip** (`tray_place._regrip`, scripted) now also leaves its belief in the cell (`grasped`; the same `in_hand_from_grasp` it already used locally), so the attach's drop does not leave it with none. The place itself goes on with its local belief as before.

**The scripted side's information** (checked, not changed):
- The scripted pick's and unload's beliefs use the camera estimate (`CameraModel.see`) and the TCP's pose from the simulator's site, which is the arm's forward kinematics, as a real controller has. The learned grip's belief now uses exactly these.
- **Flagged, the belief itself: the camera estimate's height is the simulator's.** `CameraModel.see` adds error to x, y and the yaw only and keeps the module's **true** centre height (`d.xpos`); its docstring takes that as "the cell's programmed heights" (the belt, a nest's floor). A real controller would have the programmed height. The two differ only when the module is not where it is programmed to be, for instance a module riding high in a nest. Then the scripted grasp's belief along the fingers (z) is still right, where a real cell's would be off by that much. The learned grip gets the same estimate, so the two cells stay equal. Not changed: it is the sensing model of every v4.2 cell (realistic sensing), outside this fix.
- **Flagged, scripted grips and moves near them that read the simulator** (none of them is the belief; all v4.1 code, unchanged):
  - `ScriptedCell.grasp_lying`, the recovery grip of a knocked-over module, aims at the module's true pose. Then `carry_over`, which stands the module up, reads its true pose in the hand. `grasp_lying` records no belief, so after it the module has none (before this fix, an earlier grasp's stale belief survived it). The module is stood up or cleared into the bin right after, and re-picked by a camera-aimed grasp, so no place reads it.
  - The scripted set-downs and drops (`ScriptedCell.place` and `reject`, `TestCellController.reject` into the FAIL bin, `ScriptedTending.regrasp` and its bench set-down) take the release height from the module's true height in the hand (`tcp z - d.xpos z`), not from the belief. The tray place (`tray_place`) uses the belief.
  - With the cell's sensing "truth" (v4.1's cells) every scripted grasp aims at the simulator's pose. No belief is read then.

**What it changes:**
- **v4.1's default** (sensing "truth"): nothing, since no belief is read.
- **The v4.2 cells with a learned unload or pick:** the place, and any slot reading the belief (the presentation's squaring, the set-down), now get the learned grip's belief instead of a stale one or the truth. Decision (a)'s hand-off error now reads the learned unload's real error.
- **The fair cell:** only where a tray regrip or a recovery grip happens, and then only the belief the cell keeps after it.

**Tested** (`tests/test_grip_beliefs.py`):
- A grip with no learned aim drops a stale belief. A learned grip drops the old one as its actor starts and records `in_hand_from_grasp` of its aim, exactly.
- A one-module realistic shift with `PolicyUnload`: the learned grip records a belief from exactly the camera estimate the unload slot was handed, equal to the scripted grasp's rule at that moment. The place slot then holds that belief, not the scripted pick's (the stale candidate), and not the module's true place.
- The same for `PolicyPick`.
- `PolicyPlace` hands the cell's recorded belief to its env.

**Test runs at the fix's commit `48106ed`** (2026-12-10, `nice 19`, at most 4 pytest processes): `uv run ruff check .` passes. `tests/test_grip_beliefs.py`: 4 passed. The cell's and actors' tests (`test_cell_actors`, `test_cell_learned`, `test_test_cell`, `test_fast_scripts`, `test_cell_watches`, `test_v42_cell`, `test_place_gap_replay`): 104 passed, 1 skipped (the presentation's equivalence case), v4.1's golden shifts unchanged. The full suite (84 files): 893 passed, 1 skipped.

## 12. The place-gap replay, unload seeds 0 and 1 (2026-12-10)

**Tooling change before the run** (the rule unchanged): `judge --seeds` judges only the seeds given, because seed 2's unload evaluation does not exist yet. Each seed's T1 and T2 are computed exactly as before. Tested in `tests/test_place_gap_replay.py`.

**The first launch crashed on input validation, before any episode** (2026-12-10, 11:19, at `2ac54e1`).
- The plumbing checks passed: for seeds 0 and 1, the first 40 episodes of the policy and of the script equalled the committed development rows, with 0 mismatches.
- Then all 8 runs exited within 3 s. `unload_offsets` refused both real development files ("not an unload development evaluation"), because its guard refused any `what` containing "final", and the checkpoint's own name is `cell_unload_r2_seed{s}@final`. No episode ran and no replay number existed, and the judge failed on the missing runs.
- **Fix:** the guard now requires the set names in `what` (`unload_<name>_v<k>`) to be exactly `{unload_dev_v1}`. Final, stretch, mixed or unnamed sets are still refused. A test feeds it the real `dev_seed0.json` header and the file itself.
- The crashed batch's logs and markers are kept in `~/scratch/logs/v42_cell/place_gap/crashed_20261210_1122/`.
- **Relaunched once** (marker `s01b.started`) from the clean fix commit, with the same rule, the same inputs, `nice 10` and at most 2 jobs. Per 10.2 only a crashed job is rerun. Nothing in 10.3 was changed.

### 12.1 The run (s01b)

- **When and where:** 11:23:55 to 12:16:46 on 2026-12-10, at `4a7c338` with a clean `src` (every run records `git 4a7c338`). `nice 10`, at most 2 jobs at once, one torch thread, beside unload seed 2's training.
- **The plumbing checks:** 0 mismatches in 80 episodes per seed (40 of the policy, 40 of the script), against the committed development rows.
- **The runs:** all 8 ran, each once, with exit code 0, and then the judge. Each took 9-21 min.
- **The inputs:** unload round 2's development evaluations, `~/scratch/logs/v42_unload_r2/dev_seed{0,1}.json`.

  | Unload seed | sha256 prefix | Successful rows with `in_hand_mm` (the offsets) | Offset median (x, y, z), mm | p90 of \|offset\| (x, y, z), mm |
  |---|---|---|---|---|
  | 0 | `baef7c577e899214` | 198 | -1.31, -0.12, **+4.28** | 4.09, 0.27, 7.81 |
  | 1 | `25ccd938426ca3f4` | 192 | -0.57, -0.06, **+7.82** | 5.49, 0.41, 15.88 |

  The median and p90 are over the 312 assigned episodes.

  Round 2 locks nothing (unload seed 1 missed U1 on development). So this replay is not the binding measurement of 10.2. It is run exactly as 10.2-10.3 fix it, as the evidence the user named for whether the unload's round 3 adds a centring reward.
- **Files:**
  - in `results/v4/v42_cell/place_gap/`: `check_seed{0,1}.json`, the 8 runs `{policy,script}_seed{0,1}_{E,I}.json`, `judge_seeds01.json` (the rule's own output), and `describe_seeds01.json` (the descriptive tables below, by `probes/place_gap_describe.py`, which only reads the runs);
  - the logs, in `~/scratch/logs/v42_cell/place_gap/`.

### 12.2 The rule (section 10.3, as `judge` computes it; nothing reinterpreted)

The reference is each actor on `place_dev_v1` as the set gives it: the locked place's committed rows (seed 0: 305 of 312; seed 1: 311 of 312) and the script's (312 of 312).

| Seed, model | Policy places (unload hand-offs) | Its reference | Lost / won (net loss) | **T1** (net loss of at least 4) | Script places (same offsets) | Policy-only / script-only failures; exact McNemar p | On the set as it is: policy-only / script-only; p | **T2** | Fires |
|---|---|---|---|---|---|---|---|---|---|
| 0, E | 225 / 312 | 305 | 85 / 5 (**80**) | **yes** | 307 | 82 / 0; 4.1e-25 | 7 / 0; 0.0156 (already significant) | no (excepted: seed 0) | **yes** |
| 0, I | 204 / 312 | 305 | 105 / 4 (**101**) | **yes** | 311 | 107 / 0; 1.2e-32 | 7 / 0; 0.0156 (already significant) | no (excepted: seed 0) | **yes** |
| 1, E | 109 / 312 | 311 | 202 / 0 (**202**) | **yes** | 271 | 166 / 4; 4.6e-44 | 1 / 0; 1.0 | **yes** | **yes** |
| 1, I | 120 / 312 | 311 | 192 / 1 (**191**) | **yes** | 312 | 192 / 0; 3.2e-58 | 1 / 0; 1.0 | **yes** | **yes** |

**The rule fires under both models, E and I, for both seeds judged:** `judge_seeds01.json` gives `fires: true` and `fires_under: ["E", "I"]`.
- T1 holds in all four cases, by 20 to 50 times its bar.
- T2 holds for seed 1 under both models. For seed 0, T2 is excepted, as 10.3 fixed.

Seed 2 is not judged yet. It gets its own launcher when its development evaluation exists. It cannot undo the result for seeds 0 and 1, because the rule fires if any seed fires.

### 12.3 Reported either way (10.3): failure kinds, the script's own loss, success by offset

**Failure kinds** (of 312):

| Seed, model | Policy | Script (net loss against its reference) |
|---|---|---|
| 0, E | 86 not released, 1 damage | 5 damage (5) |
| 0, I | 92 not seated, 14 not released, 2 damage | 1 damage (1) |
| 1, E | 187 not released, 11 not seated, 5 damage | 25 damage, 16 knocked (41) |
| 1, I | 128 not released, 50 not seated, 14 damage | none (0) |

**Success by the offset along the fingers** (z, mm; places / episodes):

| z (mm) | 0-2.6 | 2.6-5 | 5-8 | 8-12 | over 12 |
|---|---|---|---|---|---|
| Seed 0, E: policy / script | 44/46, 46/46 | 133/141, 141/141 | **47/101**, 97/101 | **0/23**, 22/23 | - |
| Seed 0, I: policy / script | 34/46, 46/46 | 97/141, 141/141 | 66/101, 100/101 | 6/23, 23/23 | - |
| Seed 1, E: policy / script | 15/18, 18/18 | 36/40, 40/40 | **23/69**, 68/69 | **7/70**, 58/70 | **6/81**, 62/81 |
| Seed 1, I: policy / script | 10/18, 18/18 | 18/40, 40/40 | 25/69, 69/69 | 32/70, 70/70 | 31/81, 81/81 |

(Below 0 mm: seed 0 has 1 episode, and the policy placed it under both models. Seed 1 has 34: the policy placed 22 of them under E and 4 under I, the script 25 and 34.)

**Along the pads** (x; the per-bin counts are in `describe_seeds01.json`): seed 0's policy placed 177 of 218 within ±2 mm under E, and the script all 218. Beyond -3 mm the policy placed 19/56 (E) and 20/56 (I), the script 52/56 and 55/56. Seed 1's policy placed under half in every x bin under E. Under I it placed 68/92 within ±2 mm and under half in every other x bin.

What the tables show (description, not part of the rule):
- **Model E** is the module's place in the hand off from the belief by the unload's offset.
  - Up to about 5 mm along the fingers, the locked place nearly holds (seed 0: 177/187 for z from 0 to 5 mm).
  - Beyond 5 mm it fails mostly as **not released**. The module meets the floor or a wall's top before the believed bottom comes within the release interlock's 5 mm, which is 10.1's prediction.
  - The script places nearly all of them: its guarded descent stops on contact. Its own loss under seed 1's offsets is 41: tipping (damage) and knocks at the largest offsets.
- **Model I** is the offset given in the place's `in_hand` input, beyond its training range of -2.2 to -0.3 mm along z.
  - The policy already loses places at small offsets, where E nearly holds: seed 0 placed 34/46 for z from 0 to 2.6 mm under I, against 44/46 under E.
  - Seed 0's failures are mostly **not seated**, seed 1's mostly **not released**, with 50 not seated.
  - The script is untouched: it aims by the belief, which is now the truth.

### 12.4 What follows (10.3-10.4, fixed before; nothing implemented)

The rule fired, so per 10.3 it goes to the user with these numbers and 10.4's recommendation. Nothing is implemented before approval.
- **10.4, as fixed:** "Under model E (or both): **(iv)** if the unload is not locked and its round 3 is unused. Otherwise **(i)**, with its added time counted and reported."
- Here it fires under both. The unload is not locked (round 2 locks nothing), and its round 3 is unused. So the pre-registered recommendation is **(iv)**:
  - an unload round 3 config, committed before it trains, that also rewards a centred grasp (the in-hand offset at the hand-off), with U1-U3 unchanged;
  - then the unload's own development read, and this replay on its rows, where the rule must not fire.
- (iii)'s clamp is not the first step here, because the rule does not fire under model I alone.
- The place lock (dbf9f6d) is unchanged, and so are the unload's targets and every set.

## 13. Model C, a cell-side clamp of the place's in-hand input: pre-registration (2026-12-10)

**Written and committed before any model C number exists.** The user approved measuring it on 2026-12-10, after seeing section 12 and the model-I analysis.
- This is **descriptive evidence** for a possible fix. Section 12's verdict (the rule fires under E and I) is final and unchanged.
- Nothing in the cell's controller changes here. Model C exists only in the replay probe.
- **Whether to adopt the clamp into the cell's design is the user's decision afterwards.** If adopted, it would apply identically in every cell with the learned place, in the place slot's hand-over (`PolicyPlace.begin`). The scripted place would not be touched.

### 13.1 Why

After section 11's fix the cell is model I: a learned grip's belief carries the grip's offset. ~~Along the fingers (z) that is exact;~~ *(corrected 2026-12-22, after the final results; the rest of this section is left as written: not for a learned pick. The cell records a learned grip's belief when the grasp assist locks, 0.6 s after the close command, not "as the fingers have closed" as section 11 says, and a learned pick still moving the hand then leaves the belief off by that travel: 4.9–13.1 mm along the fingers in a replay of one seed-0 final shift outside the repository, and mostly along the pads for seeds 1 and 2 (below). A scripted grasp, which holds the hand still while the fingers close, is unaffected. In v4.2 such a belief reached a place only for unreadable modules dropped in the FAIL bin, and it changes no outcome or verdict: [results.md](results.md#the-cell-part-iii-1), the disclosure of 2026-12-22.)* ~~along the pads (x) it is the offset less the camera's error.~~ *(also corrected 2026-12-22: for a learned pick the pads' belief carries the hand's travel too: 6.0–9.7 mm in a replay of part of one seed-1 final shift outside the repository, and 10–13 mm in seed 2's four unreadable FAIL-bin places.)* The model-I rows show the locked place's losses follow the belief's x, which was trained only within ±0.14 mm:
- with the belief's x in range and z out of range, the policy placed 17/20 (seed 0) and 10/10 (seed 1);
- with x beyond 2 mm, it placed 47/98 and 53/221.

10.4 (iii) proposed exactly such a clamp, with its test fixed then: "the replay under model I with the clamp: the rule must not fire". This section makes that test concrete.

### 13.2 Model C, exactly

- **The cell's belief** is model I's: the module's true place in the hand after the unload's offset, with y 0, built by `moved_handoff` as under I.
- **The learned place is handed that belief with its x (along the pads) clamped** to [**-0.1142, +0.1350**] mm. Exactly: -0.00011415107608961382 to 0.00013503417952182177 m.
  - Its z (along the fingers) and its rib are not changed, and neither is anything else in the episode.
  - The clamped belief is all the place env gets: its `in_hand` input, its believed module position and its release interlock all read it. So the module is off from the belief along x by the clamped-off part.
- **The range's source** is the locked place's own training pool, `data/handoff/cell_place_handoffs_train_v2.json`: 600 hand-offs, sha256 prefix `8db7647748ae341e`, named by every locked seed's `env_config.yaml` (`handoff_pool`). The range is the **minimum and maximum** of its `belief_offset` x.
- **Why min/max, not a percentile:**
  - every belief value the policy saw in training lies inside it, and no value outside it, so it is the widest range that is entirely in-distribution;
  - it is a fixed property of the locked lock's pool, with no free parameter to tune;
  - the percentiles barely differ: p1-p99 is -0.087 to +0.097 mm, p0.5-p99.5 is -0.092 to +0.105 mm, all within a quarter of a millimetre.
  - The pool's z range (-2.20 to -0.28 mm) is not clamped. The model-I rows show z out of range is tolerated when x is in range, and clamping z would push the module's believed bottom away from its true one, which the release interlock reads.
- **The script place is not clamped** (the clamp is on the learned place's input only). Under C it is handed model I's belief, so its run under C must equal its run under I row for row. It is rerun anyway as a check of that.
- **Inside the training range the clamp is the identity.** So `check --model C` (the first 40 episodes as the set gives them, with the clamp applied) must reproduce the committed rows exactly, with 0 mismatches. That is the precondition: if any row differs, nothing is run.

### 13.3 The runs (once)

- **Policy:** unload seeds 0 and 1 (`dev_seed0.json` sha256 `baef7c577e899214`, `dev_seed1.json` `25ccd938426ca3f4`), each paired with the locked place of the same seed.
- **Script:** the speed-matched script place under the same offsets.
- **The same as in section 12:** the same 312 `place_dev_v1` episodes with their noise seeds, and the same offset assignment (`default_rng([20261209, s])`).
- **Jobs:** `check --model C` for seeds 0 and 1, then 4 runs (`{policy,script}_seed{0,1}_C.json`), then the judge on model C.
- **Launcher:** run-once (marker `c01.started`), `setsid -f`, `nice 10`, at most 2 jobs at once. A crashed job only is rerun.
- Seed 2 is not run here. It is proposed for seed 2's own launcher, under the same definition.

### 13.4 What is reported

Per seed, under C, beside section 12's I and E:
- the policy's and the script's places out of 312;
- the policy's net loss (lost / won) against its reference on the set as it is;
- the exact McNemar test of the policy against the script under the same offsets, policy-only / script-only and p;
- section 10.3's T1 and T2, as `judge` computes them;
- failure kinds;
- success, policy against script, by |offset| along the fingers (z) and along the pads (x), in the bins at most 1, 1-2, 2-3, 3-5 and over 5 mm.

### 13.5 The bar (fixed now)

**The clamp is worth putting to the user for adoption if section 10.3's rule does not fire under C for seed 0 or seed 1.** That is:
- T1 fails for both seeds: a net loss of at most 3 of 312 against the set as it is (the rule's own threshold is 4);
- T2 fails for seed 1. For seed 0, T2 is excepted, as in 10.3.

Why this bar:
- 10.4 (iii) fixed it as the clamp's test before any number existed.
- A fix must clear the same rule that fired. A clamp that still loses over 1 % of places to the hand-offs leaves the lock's reliability not describing the place in the cell (10.3's reason for X).
- For the user to decide whether to adopt the clamp, seed 2 should meet the same bar in its own replay.

If the bar is missed, the numbers are reported as they are, with the net loss under C against I's. The clamp may then still matter in combination with the unload's round 3 (which centres the grip), and that is for the user. Nothing here changes after a number is seen.

### 13.6 The results (run c01, 2026-12-10)

**The bar is missed: section 10.3's rule fires under C for both seeds** (`judge_C_seeds01.json`: `fires: true`, `fires_under: ["C"]`). The clamp cuts the locked place's loss a lot, but not to within 1 %.

**The run:**
- **When and where:** 12:36:40 to 13:00:10, at `f0004ac` (the probe; the pre-registration is `3735d6f`), run-once marker `c01.started`, `nice 10`, at most 2 jobs at once.
- **`check --model C`:** 0 mismatches for seed 0 and for seed 1 (80 episodes each). As expected, the clamp is the identity on the set's own hand-offs: none of the 312 has its belief's x outside the range.
- **The runs:** all 4 and the judge ran with exit code 0. Every run records `git f0004ac`. The policy runs record `handoff_model C` and the clamp. The script runs record `handoff_model I`.
- **The script's runs under C equal its runs under I row for row**, for both seeds: 0 rows differ in outcome, time, steps, force, belief or error.

| Seed, model | Policy places | Net loss against 305 / 311 (lost / won) | T1 | Script places | Policy-only / script-only; exact McNemar p | T2 | Fires |
|---|---|---|---|---|---|---|---|
| 0, E (section 12) | 225 | 80 (85 / 5) | yes | 307 | 82 / 0; 4.1e-25 | excepted | yes |
| 0, I (section 12) | 204 | 101 (105 / 4) | yes | 311 | 107 / 0; 1.2e-32 | excepted | yes |
| **0, C** | **276** | **29 (36 / 7)** | **yes** | 311 | 36 / 1; **5.5e-10** | excepted (already significant: 7 / 0, p 0.0156) | **yes** |
| 1, E (section 12) | 109 | 202 (202 / 0) | yes | 271 | 166 / 4; 4.6e-44 | yes | yes |
| 1, I (section 12) | 120 | 191 (192 / 1) | yes | 312 | 192 / 0; 3.2e-58 | yes | yes |
| **1, C** | **214** | **97 (98 / 1)** | **yes** | 312 | 98 / 0; **6.3e-30** | **yes** | **yes** |

**Failure kinds of the policy under C:**
- seed 0: 31 not seated, 5 damage (under I: 92 not seated, 14 not released, 2 damage);
- seed 1: 76 not released, 12 not seated, 10 damage (under I: 128, 50 and 14).

The script under C: seed 0, 1 damage; seed 1, none.

**Success by |offset| (mm), policy vs script** (places / episodes; the script's columns under C are its I runs):

| Seed, axis, model | ≤1 | 1–2 | 2–3 | 3–5 | >5 |
|---|---|---|---|---|---|
| 0, pads (x), E | 100/119 v 119/119 | 77/99 v 99/99 | 29/38 v 37/38 | 19/42 v 39/42 | 0/14 v 13/14 |
| 0, pads (x), I | 101/119 v 119/119 | 58/99 v 99/99 | 25/38 v 38/38 | 19/42 v 41/42 | 1/14 v 14/14 |
| **0, pads (x), C** | **109/119** v 119/119 | **93/99** v 99/99 | **35/38** v 38/38 | **33/42** v 41/42 | **6/14** v 14/14 |
| 0, fingers (z), E | 8/9 v 9/9 | 9/10 v 10/10 | 47/47 v 47/47 | 114/122 v 122/122 | 47/124 v 119/124 |
| 0, fingers (z), I | 5/9 v 9/9 | 7/10 v 10/10 | 36/47 v 47/47 | 84/122 v 122/122 | 72/124 v 123/124 |
| **0, fingers (z), C** | **9/9** v 9/9 | **10/10** v 10/10 | **43/47** v 47/47 | **114/122** v 122/122 | **100/124** v 123/124 |
| 1, pads (x), E | 24/52 v 51/52 | 13/40 v 35/40 | 31/61 v 57/61 | 37/100 v 84/100 | 4/59 v 44/59 |
| 1, pads (x), I | 47/52 v 52/52 | 21/40 v 40/40 | 20/61 v 61/61 | 21/100 v 100/100 | 11/59 v 59/59 |
| **1, pads (x), C** | **47/52** v 52/52 | **40/40** v 40/40 | **53/61** v 61/61 | **59/100** v 100/100 | **15/59** v 59/59 |
| 1, fingers (z), E | 14/17 v 17/17 | 13/17 v 15/17 | 13/18 v 15/18 | 33/40 v 36/40 | 36/220 v 188/220 |
| 1, fingers (z), I | 8/17 v 17/17 | 4/17 v 17/17 | 3/18 v 18/18 | 17/40 v 40/40 | 88/220 v 220/220 |
| **1, fingers (z), C** | **14/17** v 17/17 | **7/17** v 17/17 | **8/18** v 18/18 | **29/40** v 40/40 | **156/220** v 220/220 |

(`describe_EIC_seeds01.json`, by `probes/place_gap_describe.py --models E I C`.)

**What it shows** (description; the bar above is the verdict):
- **The clamp removes most of model I's loss:** the net loss falls from 101 to 29 for seed 0 and from 191 to 97 for seed 1. It also beats E for both seeds (80 and 202).
  - With the pads offset within 3 mm, the policy under C places 237/256 (seed 0) and 140/153 (seed 1).
  - Along the fingers, C holds about as well as E at small offsets and much better beyond 5 mm (seed 0: 100/124, against E's 47/124 and I's 72/124).
- **What is left:**
  - the module along the pads beyond the clamp: beyond 3 mm, 39/56 for seed 0 and 74/159 for seed 1. The policy is told the module is centred while it is off, which is check 7's case;
  - seed 1's large offsets along the fingers, mostly "not released", which were not clamped. The script places all of these.
- **What this means for the clamp and round 3** (the user's decision, nothing implemented):
  - The clamp alone does not meet the pre-registered bar. Under these hand-offs the rule still fires.
  - Combined with a round-3 unload whose grip lands closer to centred, the clamp covers the band where model I alone fails, which is pads offsets of about 0.15-3 mm. Beyond 3 mm, model C still fails 17 of 56 (seed 0) and 85 of 159 (seed 1) along the pads.
  - Whether to adopt the clamp, alone or with round 3, is for the user. If adopted, it would sit in `PolicyPlace.begin`, identical in every cell with the learned place.
- Seed 2's model C run is proposed for its own launcher, under the same definition and bar.

## 14. Change of 2026-12-10: the learned place's input clamp, in the cell

**The user approved the clamp (model C, section 13) for the cell's design on 2026-12-10, after the section 13 replay.**
- **This is a design change made after seeing the data.** The clamp alone missed its pre-registered bar (13.5): the locked place placed **276 and 214 of 312** for unload seeds 0 and 1 under C, against the script's **311 and 312**, and section 10.3's rule still fires under C.
- The user also approved judging round 3's place replay under model C.
- Sections 10, 12 and 13 stand as written: their verdicts are unchanged.

**What changed** (`control/cell_actors.py`):
- `PolicyPlace.begin`, the learned place's hand-over, now hands the place env the cell's in-hand belief with its x (along the finger pads) clipped to the place's training range (`PolicyPlace.clamp_belief`).
- **The range is read from the pool file itself, not retyped.** `place_clamp_range` takes the min and max of the `belief_offset` x over the place run's training pool, which is its `env_config`'s `variation.handoff_pool`.
  - Every locked seed's run names `data/handoff/cell_place_handoffs_train_v2.json` (`PLACE_CLAMP_POOL`), the source section 13 pre-registered.
  - So the range is -0.1142 to +0.1350 mm, exactly section 13's `CLAMP_X` (tested).
- The belief's y, z and rib are not changed.
  - Inside the range the belief is handed as it is, the same object.
  - With no belief (sensing "truth", v4.1's cells), None is handed as before, and the env takes the truth unclamped.
- **It is identical in every cell that uses the learned place**, since all of them hand over through `PolicyPlace.begin`. The cells' definitions are unchanged.
- **Not touched:**
  - the cell's own belief (`TestCellController.in_hand`);
  - the scripted place in every cell, and v4.1's;
  - the slot's set-down (7b' (c)), which aims by the cell's unclamped belief;
  - decision (a)'s hand-off error reading, which is truth minus the cell's own belief.

**Tested** (`tests/test_place_clamp.py`):
- the range equals section 13's, read from the pool, and every locked seed's `env_config` names that pool;
- inside the range the clamp is an exact no-op: the same belief object, at both bounds too, and None stays None;
- outside it, x is clipped to the bound and nothing else changes, the cell's belief included;
- a realistic one-module scripted-place shift runs with the clamp made to fail if called.

The scripted shifts' bit-for-bit equality is checked by the existing golden shifts (`tests/test_cell_actors.py`, `tests/test_fast_scripts.py`) and the fair shift of `tests/test_cell_watches.py`, all unchanged. `tests/test_grip_beliefs.py`'s hand-over test now uses a belief inside the range.

**Test runs** (2026-12-10, `nice 19`, at most 4 pytest processes): `uv run ruff check .` passes. `tests/test_place_clamp.py` and `tests/test_grip_beliefs.py`: 8 passed. The full suite (85 files): 900 passed, 1 skipped, the golden shifts included.

## 15. The place-gap replay, unload seed 2, models E, I and C (2026-12-10)

Seed 2's replay under section 10's E and I and section 13's C: the same definitions, rule and bar as seeds 0 and 1 (sections 12-13). Nothing was changed after any number was seen.

**The run (`s2`):**
- **When and where:** 15:58:29 to 16:34:21 on 2026-12-10, at `ed27f24` with a clean `src`. Every run records `git ed27f24`.
  - The cell's clamp (section 14) is in that commit, but the replay does not go through `PolicyPlace.begin`: model C is the probe's clamp, the same range (tested).
- **Launcher:** run-once (marker `s2.started`), `setsid -f`, `nice 10`, at most 2 jobs at once.
- **The input:** `~/scratch/logs/v42_unload_r2/dev_seed2.json` (written 13:37), sha256 prefix `e7da2775026a209c`.
  - 198 offsets, the successful rows of 200.
  - Offset median (x, y, z): -0.26, 0.01, **+4.49** mm. p90 of |offset|: 6.78, 0.54, 9.01 mm.
- **Checks:** `check` and `check --model C` had 0 mismatches (40 episodes each, policy and script).
- **The runs:** all 6 and both judges ran with exit code 0. The script's C run equals its I run row for row.
- **Files** (`results/v4/v42_cell/place_gap/`): `check_seed2.json`, `check_C_seed2.json`, `{policy,script}_seed2_{E,I,C}.json`, `judge_seed2.json`, `judge_C_seed2.json`, `describe_EIC_seeds2.json`.

**All three seeds, places out of 312** (the reference is the locked place on the set as it is: seeds 0 / 1 / 2 place 305 / 311 / 312; the script places 312):

| Seed | Model | Policy | Net loss (lost / won) | Script | Policy-only / script-only; exact McNemar p | T1 | T2 | Fires |
|---|---|---|---|---|---|---|---|---|
| 0 | E | 225 | 80 (85 / 5) | 307 | 82 / 0; 4.1e-25 | yes | excepted | yes |
| 0 | I | 204 | 101 (105 / 4) | 311 | 107 / 0; 1.2e-32 | yes | excepted | yes |
| 0 | C | 276 | 29 (36 / 7) | 311 | 36 / 1; 5.5e-10 | yes | excepted | yes |
| 1 | E | 109 | 202 (202 / 0) | 271 | 166 / 4; 4.6e-44 | yes | yes | yes |
| 1 | I | 120 | 191 (192 / 1) | 312 | 192 / 0; 3.2e-58 | yes | yes | yes |
| 1 | C | 214 | 97 (98 / 1) | 312 | 98 / 0; 6.3e-30 | yes | yes | yes |
| **2** | **E** | **176** | **136 (136 / 0)** | **280** | 110 / 6; 7.5e-26 | **yes** | **yes** | **yes** |
| **2** | **I** | **184** | **128 (128 / 0)** | **312** | 128 / 0; 5.9e-39 | **yes** | **yes** | **yes** |
| **2** | **C** | **249** | **63 (63 / 0)** | **312** | 63 / 0; 2.2e-19 | **yes** | **yes** | **yes** |

Seed 2 on the set as it is: policy-only 0, script-only 0, p 1.0, so T2 is not excepted for seed 2.

**Verdicts:**
- **Section 10.3:** for seed 2 the rule fires under both E and I (`judge_seed2.json`). That agrees with seeds 0 and 1 (section 12), so it fires for every seed under both models.
- **Section 13.5's bar for the clamp:** missed for seed 2 too. The rule fires under C (`judge_C_seed2.json`), with a net loss of 63, against 128 under I and 136 under E.

**Failure kinds of the policy for seed 2:**
- E: 65 not released, 58 damage, 13 not seated;
- I: 113 not released, 10 not seated, 5 damage;
- C: 34 not released, 28 damage, 1 not seated.

The script under E: 21 damage, 11 knocked. The script under I and C: none.

**Success by |offset| (mm), policy vs script** (seed 2; places / episodes; `describe_EIC_seeds2.json`):

| Axis, model | ≤1 | 1–2 | 2–3 | 3–5 | >5 |
|---|---|---|---|---|---|
| pads (x), E | 43/62 v 57/62 | 46/67 v 66/67 | 30/42 v 35/42 | 43/63 v 53/63 | 14/78 v 69/78 |
| pads (x), I | 60/62 v 62/62 | 25/67 v 67/67 | 22/42 v 42/42 | 35/63 v 63/63 | 42/78 v 78/78 |
| pads (x), C | 60/62 v 62/62 | 66/67 v 67/67 | 38/42 v 42/42 | 58/63 v 63/63 | 27/78 v 78/78 |
| fingers (z), E | 25/31 v 31/31 | 26/31 v 27/31 | 23/34 v 31/34 | 50/72 v 68/72 | 52/144 v 123/144 |
| fingers (z), I | 19/31 v 31/31 | 12/31 v 31/31 | 19/34 v 34/34 | 38/72 v 72/72 | 96/144 v 144/144 |
| fingers (z), C | 27/31 v 31/31 | 28/31 v 31/31 | 26/34 v 34/34 | 50/72 v 72/72 | 118/144 v 144/144 |

What it shows (description), as for seeds 0 and 1:
- **The clamp is the best of the three models for every seed** (net loss 29 / 97 / 63, against I's 101 / 191 / 128 and E's 80 / 202 / 136). Within 3 mm along the pads, seed 2 places 164/171 under C.
- **What is left:**
  - modules more than 5 mm off along the pads: 27/78 for seed 2, told centred while off;
  - large offsets along the fingers, mostly "not released".
- The script places everything under I and C. Under E it loses 32 (tipping and knocks at the largest offsets).

## 16. Contingency, prepared 2026-12-10: the unload stays scripted in every cell (D6; only if round 3 fails)

*Branch `v42-cell-unload-scripted`, from `v42-cell` `50d5bc4`. Prepared before the unload's round 3 resolved, at the coordinator's request, so it is ready to merge the moment it is needed. **It applies only if round 3 fails.** If round 3 locks the unload, this branch is not merged and this section does not apply. Nothing was merged, and no target changed.*

**Why.** The round-3 rule in `docs/v4_2_targets.md` section 4.3 says: "If round 3 fails (a), or its replay fires [under model C, as amended]: the unload stays scripted for v4.2 ... Every v4.2 cell takes the speed-matched scripted unload (the compliant pull)." Without this change, `learned_skills()` would still list the unload. The final shifts' guard would then refuse every `v42_seedS` and `loo_*` cell forever, the same trap the presentation was in before `658feea` (section 9). The user pre-approved this change on 2026-12-10 as a contingency (D6 in `docs/v4_2_release_checklist.md` section 6, on `v42-release-prep`).

**What changed** (`configs/v42_cells.yaml`, `tests/test_v42_cell.py`, and docstrings in `evaluation/v42_cell.py`, `scripts/run_v42_cell.py` and `scripts/v42_cell_report.py`):
- **The v4.2 cell** learns the pick, the insertion, the door and the place. **The unload runs the fair cell's speed-matched script** (`compliant`) in it, as in every other cell, and so does the presentation (section 9).
- **`loo_unload` is removed**: with the unload scripted, it would be the v4.2 cell itself, shift for shift. `loo_pick` and `loo_place` drop the unload from their learned slots, so each is still the v4.2 cell with exactly one skill scripted. `fair` and `v41style` are unchanged.
- **No logic changed.** `learned_skills()` follows the definitions, so it is now pick, insertion, door and place, and the final guard needs no unload lock. A trained unload in any cell is refused as "scripted in the cell but runs" a policy. The report's C5 has pick and place rows only (`loo_skills()`). In `evaluation/` only a docstring changed. Nothing in `control/`, `simulation/`, `scheduling/` or `environments/` changed.
- `candidates: unload: script` is kept. No cell learns the unload, so it is never used, just as with the presentation's entry.

**Tested** (`tests/test_v42_cell.py`):
- The cells are the 13 below, and every one runs the presentation and the unload by script.
- With the pick, door, insertion and place locked (mocked) and no unload lock, every cell passes the guard.
- On this branch, where the pick is not locked, every cell is still refused, and no refusal names the unload.
- A trained unload is refused in the v4.2 cell and in the fair cell.
- A learned skill with no lock, or with a lock missing seeds 1 and 2, is still refused. The example skill is now the pick.
- The report's C5 has no unload row, and no `loo_unload` cell is pending.

**The counts.** There are 13 cells: `fair`, plus `v42`, `v41style`, `loo_pick` and `loo_place` for each of seeds 0-2. Section 6's run plan becomes 130 shifts of 30 modules:
- 52 development shifts: 39 lw fitting shifts and 13 svf checks;
- 78 final shifts: fair 6, v4.2 18, v4.1-style 18, leave-one-out 36;
- about 33 CPU-hours at section 6's 0.25 per shift.

There are 13 fits.

**The analysis plan is unchanged.** C1 and C2 compare each seed's v4.2 cell with the fair cell, and C3-C5 are reported with no bar. Two things change:
- C5 has no unload row;
- the v4.2 cell now measures every v4.2 motion learned except the presentation and the unload. Those two run the fair script in both cells compared.

**When it is enacted** (the cell agent, only after round 3's failure is committed on `v42-unload-r2`):
1. Fast-forward `v42-cell` to this branch's commit, or merge it if `v42-cell` has moved.
2. Merge it into `v42-integration` (`docs/v4_2_release_checklist.md` section 1, step 4). `tests/test_v42_cell.py` will conflict with integration's own version (`e24cf95`, where the pick is locked). Resolve it as in integration merge 7: the pick runs its lock on the merged tree, and no skill is left unlocked. `missing_locks()` is then `[]`, and the guard refuses only for want of the cell lock's visit times. `docs/v4_2_cell_run_readiness.md` on `v42-integration-dryrun2` gives the resolution.
3. Add a dated note in `docs/v4_2_targets.md` section 6, like D2's for the presentation: the unload stays scripted (round 3 failed) and runs the fair script in every cell. A note only. It is not made here, because round 3 has not failed.

## 17. Change of 2026-12-12: the cell's failure recovery (the belt after a failed pick, and four more fixes), and the first development stage (void)

*Branch `v42-cell`. No target, lock, set or cell definition changed. Sections 0-16 are left as they were written; where they say otherwise, this section holds.*

**What happened.** The first development stage (section 6, step 3; outcome B, section 16's 13 cells) was launched at 08:39:44 on 2026-12-12, at `v42-integration` `d8505b03b036a4375066414aef72a7f8b8f84c11`, from the user's `GO_CELL_B` (`docs/v4_2_cell_run_readiness.md` section 3.2, step 6).
- **`fair` was healthy.** Its three lw shifts (seeds 4-6) judged 29, 29 and 30 modules, 54.7 judged modules per hour over the three. Its scripted pick failed none of 120 picks (90 in the lw shifts, 30 in the svf check shift, seed 7), and its fit was written.
- **The cells with the learned pick jammed.** In 5 of the 6 lw shifts of `v42_seed0` and `v42_seed1`, one module's pick failed on both tries and an operator cleared it. From then on every fetch failed at `conveyor` (204 to 222 per shift) until the shift's 9000 s cap.
  - Judged, seeds 4 / 5 / 6: `v42_seed0` 11 / 28 / 9 (seed 5 had no failed pick and ran all 30); `v42_seed1` 4 / 9 / 13.
  - Both cells' fits refused: the jammed shifts left a visit unmeasured (section 3).
- **Stopped and set aside.** The user stopped the stage while `v42_seed2`'s lw shifts were running. Its results, fits and logs were moved to `~/scratch/logs/v42_cell_void_d8505b0/` (`VOID_README.txt`, `SHA256SUMS`). They are **void: diagnostic evidence only.** They are never copied back into `results/` and never used for the cell lock.

**The cause: a v4.1 bug** (`26be629`, 2026-11-24; `TestCellController.fetch` in `src/polypanda/control/test_cell.py`).
- After the pick slot (both tries), `fetch` indexes the conveyor so that the next module comes up meanwhile.
- When the pick failed, the missed module still stood at the pick point, so that index left the belt where it was.
- `operator_clears` then took the module away, and nothing indexed the belt again. No module reached the pick point after that, and every later fetch waited out `belt_wait` and failed at `conveyor`.

**The fixes** (the user approved all five, 2026-12-12, before the rerun). On `v42-cell` (fast-forwarded from the rehearsal branch, so the same commits): `3bac74a` (the pick jam), `3c0ffce` (the recovery matrix), `8d2506c`, `f320c13`, `f55e23e`, `4111e38` (audit fixes 1-4) and `c53ca55` (the end-of-shift invariant). All five are in `TestCellController` (`control/test_cell.py`) and act only in failure branches. A shift with no failure runs as before: a four-module shift's KPIs were the same before and after.
**The belt after a failed pick** (the jam above). After `operator_clears(part, rec, "pick failed")`, the conveyor is indexed once more.
- Regression test: `tests/test_test_cell.py::test_the_belt_brings_the_next_module_after_an_operator_clears_a_failed_pick`. A three-module shift's pick slot misses module 1 on both tries. With the fix the shift takes all three, sorts two and has no conveyor failure. Without it the test fails: 1 pick failure, then 20 conveyor failures.

The other four come from a failure-recovery audit of the controller at `d8505b0` (`tests/test_cell_recovery.py`). That file holds failure-injecting stand-ins for every recovery branch, in shifts of 5 modules. The audit found that each of the following left a module unaccounted for, never sorted and never cleared:

1. **A door that will not re-open on a tester holding a module.** This is `serve`'s and `take_back`'s `door_open` branch. An operator now clears the module ("door would not open") before the tester is blocked. It counts as an operator intervention, not as sorted and not as not tested.
2. **A door that will not close on a seated module.** This is `serve`'s `door_close` branch. The module is taken back, as `take_back` does: unloaded and sorted to REWORK as not tested ("not_running"), or cleared by an operator ("stuck in the tester"). Then the tester is blocked.
3. **A tested module knocked out of its nest by the opening.** The tester (`Machine`) drops it (DONE → EMPTY, `part` None), so `serve` skipped `take_out`. The controller now keeps its own map from each tester to the module it seated there (`in_tester`, set at the insertion) and takes the module out from that map.
   - Out of a lid or pneumatic tester, the module is unloaded and sorted as not tested ("no_result").
   - Off a drawer's tray, an operator clears it ("knocked out of the nest").
4. **A belt that stops short of the pick point.** The `conveyor` branch of `fetch` had no recovery of its own. On a conveyor failure, which is still counted, the conveyor is now indexed once more and waited for again if no module stands at the pick point (`at_pick_point`). This happens at most once per module fetched. A module standing there but not ready is left as it is.

**Tested.** The recovery matrix's former strict xfails, the pick jam's and audit fixes 1-3, now pass, along with a new case for audit fix 4. The end-of-shift invariant is new: every module taken ends sorted, not tested or operator-cleared, with none left in a tester, on the belt or in the hand. It is checked in every recovery shift and in two shifts with several failures at once. On `rehearsal-fix-cell2`, the matrix gave 34 passed, and the cell's own test files gave 67 passed and 1 skipped (the presentation's environment). At `c53ca55`: ruff clean; the full suite with `CI=true` gave 906 passed, 30 skipped, 0 failed. The suite after the merge into `v42-integration` is recorded with the cell lock. One case is left on purpose: a module knocked out of a tester while the robot is elsewhere is not picked up by the scheduler (handling it would change the scheduler); none occurred in any committed shift.

**What the fixes change in the report** (section 4; no target or definition changed):
- The modules that audit fixes 2 and 3 sort to REWORK are **not tested (C2)**, as `take_back`'s "not_running" already was.
- Their operator clears (audit fixes 1-3) are neither judged nor not tested. They show in C3, in the operator interventions.
- Each fix accounts for a module that was lost before, or keeps the belt from stalling for good (audit fix 4). So every such failure now appears in the report as a counted event, never as a module that silently vanished.

**Why the tests missed it, and what it touched.** The shift tests ran 1-3 modules with a stand-in pick that always succeeds, and no test failed a door with a module inside or stalled the belt. The smoke shifts of 2026-12-08 ran the scripted pick (`--candidates`), so 2026-12-12 was the first time a learned pick ran a full cell shift. Every committed shift result under `results/` was checked: v4.1's development and final shifts, the fair baselines, the svf check and section 5's smoke shifts.
- **No committed shift has a `pick`, `conveyor` or `door_close` failure,** and none has a module knocked out by an opening. So the belt fix and audit fixes 2-4 touch no committed result.
- **Audit fix 1's path was taken in v4.1's final shifts.** In 4 of the 6 final shifts of v4.1's learned cell for seed 0 (seeds 1001-1004), a door that would not re-open left one module in a blocked tester:
  - three tested modules in TA;
  - one module in TB whose test had faulted (`take_back`'s branch).
- v4.1's report (`results/v4/test_cell/v41_cell_final_report.md`, C3) counts those 4 among seed 0's 6 modules "not sorted (operator cleared)". They were neither judged nor not tested, the same as audit fix 1 now records them. So v4.1's C1 and C2 counts for those modules are unchanged. Only the shifts' timing would differ, by the operator's clear and what follows it. No v4.1 result is rerun or changed.

*Corrected 2026-12-18 (from `results/v4/test_cell/v41_cell_final/learned_seed0_planned_n30_seeds1001-1002-1003-1004-1005-1006.json` and `control/test_cell.py` at `v4.1`; the bullets above are left as written):* the report's row is labelled "not sorted (operator cleared)", but no operator cleared these 4 modules (M1001-0015, M1002-0003 and M1003-0021 in TA, each test started and its result never read; M1004-0008 in TB). v4.1 had no branch for it: they have no operator event, cost no shift any operator time (v4.1 gives an operator no simulated time, and each shift ended when its testers not blocked were done), and are not among seed 0's 2 operator interventions (M1004-0018, fallen at the FAIL bin; M1005-0018, jammed in the nest). So audit fix 1 does not record them as v4.1 did: under it each would be one more operator intervention (C3), and the shift's timing would differ; their counts in C1 and C2 are the same. Shift 1004's 4 failed moves also blocked TA at the shift's start, empty, so seed 0 had 5 blocked testers for these 4 modules. No v4.1 result is rerun or changed.

**What follows** (the user, 2026-12-12):
- **Step 3 reruns in full** at the fixed commit, all 13 cells including `fair`, from a new `GO_CELL_B`. `fair`'s void shifts are not reused: the fixes are in `control/`, and step 3 makes a fit invalid after any change to the cell's code.
- The cell lock, the final shifts and C1-C5 (section 4) are unchanged.

**The learned pick's second try** (the user's decision, 2026-12-12: option (a), no amendment). The pick slot's retry stays as `docs/v4_2_actors.md` section 2 defines it: "not held: lets go and tries once more through the slot, then an operator". It is disclosed here, before any binding shift, so that it is reported whatever the final shifts show:
- **In the void shifts** (development, superseded code, diagnostic only), the learned pick missed its first try on 5 of 86 picks: `v42_seed0` 2 of 57, `v42_seed1` 3 of 29.
  - 4 were knocked, all on picks for the drawer tester TB. 1 was not held, on an unreadable module.
  - The second try recovered none of the 5. A knocked module is outside the policy's training.
  - `fair`'s scripted pick failed 0 of 120.
  - Each jammed shift stopped picking at its failed pick, so 5 of 86 is a count, not a rate.
- **On its one-shot set**, the locked pick held 300 of 300 for every seed, with no knocks ([v4_2_targets.md](v4_2_targets.md) section 4.2).
- **How a failed pick counts in the report** (section 4): the module goes to `operator_clears` ("pick failed"). It is neither judged nor counted as not tested (C2). It costs throughput (C1, judged modules per hour), and it shows in C3, in the operator interventions and in the failures by stage (`pick`).

## 18. Change of 2026-12-13: the visit-time fit estimates a drive from the PASS tray to TA never logged

*Branch `v42-cell`. No target, lock, set, cell definition or shift changed: only the fit (`scheduling/timing._fill`). Sections 0-17 are left as they were written; where they say otherwise, this section holds.*

**What happened.** In the development stage rerun at `v42-integration` `e839518`, `v42_seed0`'s fit was refused: "the shifts leave a visit unmeasured: KeyError('TA')". Its three lw shifts (seeds 4-6) never drove from the PASS tray to TA. `_fill` estimates the drives from the vision station and from the FAIL bin to a tester as the PASS tray's drive to it, so a missing tray->TA had nothing to copy.

**The cause: the wind-down's order, not a short or faulty shift.** The robot drives from the PASS tray only in the end-of-shift drain, after the last fetch, to the testers still loaded. In a clean 30-module lw shift the wind-down unloads TA first, from TC, so the robot is never at the PASS tray with TA still to serve. `v42_seed0`'s drains went to TC, TC, TC and TB only; the svf check's lw seed 2 of the fair cell never drove tray->TA either. Section 3's "30-module lw shifts make every drive (the svf check's did)" is therefore wrong for clean cells: it held by chance (the fair cell drove tray->TA in all three of its development shifts). Section 3's text is left as written.

**The estimate** (the user's decision, 2026-12-13, option B). When tray->TA was never logged, the fit takes the cell's measured drive from the vision station to TB for it. This is the converse of an estimate `_fill` already made (vision->TB as tray->TA): each is a swing at the robot's own rail stop. It is listed in the Timing's `estimated` ("drive tray->TA = drive vision->TB"). A drive the fit still cannot estimate (no tray->TB or tray->TC, or neither tray->TA nor vision->TB) is refused with the reason ("no drive tray->X logged, nor one to estimate it from"), never a bare KeyError. A logged tray->TA is used as before.

**The effect.**
- **`v42_seed0`:** tray->TA estimated at 5.40 s (its measured vision->TB), against the fair cell's measured 5.55 s. Its fit is then complete and binding.
- **The scripted `fair` cell's fit is unchanged,** identical in every field: it logged tray->TA, so the estimate never fires. The svf check's `timing_fair_lw.json` is still reproduced exactly (tested).
- The estimate fires only where the fit refused before.

**When it was decided.** The user decided it on 2026-12-13, **after seeing development data** (the refusal above) and **before any lock**: no cell lock, visit times or final shift exists yet.

**Commit and tests.** `d343b0d` on `v42-cell`. `tests/test_v42_cell.py`: `test_a_drive_from_the_tray_to_A_never_logged_is_estimated_or_refused` (the rule, on drives as `_fill` takes them) and `test_shifts_that_never_drive_from_the_tray_to_A_fit_or_are_refused` (the svf check's committed fair lw seed 2: refused with the reason; with a vision->TB drive added to its samples, fitted). Both fail before the change. `test_v42_seed0s_development_shifts_fit` fits `v42_seed0`'s development shifts where they are present (skipped otherwise).

**What follows** (the user, 2026-12-13): the development stage (section 6, step 3) is **rerun in full** at the new commit, all cells including `fair`, as section 17 requires after any change to the cell's code. The `e839518` stage's fits are not used for the cell lock.

**Generalised, 2026-12-13 (the user's decision, after the whole `e839518` development stage).** The rule above covered tray->TA only; the stage then showed the same gap for every tester: 7 of 13 cells' fits were refused for a tray->tester drive never logged (`v42_seed0` TA, `v42_seed2` TB, `v41style_seed0` TA, `v41style_seed1` TC, `v41style_seed2` TB, `loo_pick_seed0` TA, `loo_pick_seed1` TC). The rule now reads: a drive from the PASS tray to a tester never logged is the mean of the cell's logged PASS-tray and vision-stop drives at the nearest rail distance, each corrected by the rail-time difference (the PASS tray and the vision stop swing the same 120° to every tester, so a drive is a rail move then the same swing; the rail times come from the cell's own infeed drives). At the same rail distance there is no correction, so the TA rule above is a special case. Checked on the `e839518` shifts: every cell fits, binding, from its own shifts with no fill, and the 6 cells that fitted before (`fair`, `v42_seed1`, `loo_pick_seed2`, `loo_place_seed0-2`) refit identically, value for value. Leave-one-out over the 28 measured PASS-tray drives that could be re-estimated: error median 0.28 s, 90th percentile 0.55 s, worst 0.80 s (a drive logged once); one such drive varies by up to 1.2 s within a cell. Two cells (`v41style_seed0`, `loo_pick_seed0`) logged only tray->TC and no vision drive, so their TA and TB estimates rest on that one drive and cannot be cross-checked. The older estimate of a vision->TA/TC drive as tray->TA/TC (up to 1.05 s off) is left as it was, since changing it would change fits that were complete.

## 19. Change of 2026-12-13: the arm returns to the carry posture after the learned place

*Branch `v42-cell`. No target, lock, set, policy or cell definition changed; the controller's hand-off from the place to the next job only. Sections 0-18 are left as they were written; where they say otherwise, this section holds.*

**What happened.** In the `e839518` development stage `v42_seed2` judged 31.6 modules per hour, half of every other cell: 36 pick and 33 insertion failures over its three shifts, against 5 and 4 for `loo_place_seed2`, which runs the same learned pick with the scripted place. Of the picks right after a PASS- or REWORK-tray place, 41 of 46 first tries went bad in `v42_seed2` and 0 of 65 in `loo_place_seed2`; picks after other jobs were fine. 18 of its 23 unseated modules had been grasped more than 8 mm off-centre.

**The cause: an integration bug.** `PolicyPlace.place` only raised the hand after the learned place, whose episode ends at carry height over the pocket with the arm's joints 0.07-0.21 rad and the wrist up to 0.28 rad off the carry posture. Every scripted place ends in the carry posture, but the place's hand-back never required it, and the next fetch only swings the base. The learned pick, trained from the carry posture alone, so started with the hand 3.5-6.7 cm off the pick point and the wrist turned; its own before-check logged the wrong posture.

**The fix.** After a learned place with the hand empty the controller brings the arm to the carry posture (`PolicyPlace.place` calls `carry()`; `set_down_held` ends with `to_carry`), as the scripted places do. The hand-back now records `set_down` then `carry`. On a 12-module repeat of `v42_seed2`'s seed 4 (development seed, throwaway worktree) every pick started in the carry posture and the keyed picks were held 9 of 9 within 2.3 mm. Cells with the learned place change (`v42_seed0-2`; `loo_pick_seed0-2` in timing only); `fair`, `v41style` and `loo_place` do not. Test: `tests/test_cell_place.py::test_after_a_learned_place_the_next_pick_starts_in_the_carry_posture` (fails before the change).

**Real behaviour, reported, not changed:** modules the scanner cannot read are still picked (for the FAIL bin), and the learned pick was trained with no unreadable modules. In the `e839518` stage seeds 1 and 2 failed all 5 such picks, with either place; seed 0 held 5 of 5. It stays as it is and is reported with the cell's results.

**When it was decided.** The user decided both changes (the generalised estimate and this fix) on 2026-12-13, after seeing the `e839518` development data and before any lock. The development stage is rerun in full at the new commit; the `e839518` fits are not used for the cell lock.

## 20. Change of 2026-12-18: the pick slot's second try is for the tester the first try was for

*Branch `v42-cell`. No target, lock, set, policy or cell definition changed; the controller's retry after a failed pick only. Sections 0-19 are left as they were written; where they say otherwise, this section holds.*

**What happened.** After a pick that did not hold, the controller tried once more through the pick slot, as `docs/v4_2_actors.md` section 2 defines, but it passed no tester (`None`), which is the input of an unreadable module's pick. The scripted pick then used the unreadable module's grasp rule; the learned pick was given no tester and no belief of the nest, so its second try was not the policy's trained task.

**This corrects section 17's note of 2026-12-12.** That note said the second try "recovered none of the 5" because "a knocked module is outside the policy's training". The second try had in fact been given the wrong input. The counts it reports stand; that explanation does not.

**The fix.** The second try is for the tester the first try was for (`rec.picks[-1]["for"]`; `None` stays only for an unreadable module). Test: `tests/test_test_cell.py::test_the_pick_slots_second_try_is_for_the_tester_the_first_try_was_for` (fails before the change: the second try was told `None`).

**Checks (throwaway worktree, development seeds, not results):**
- A healthy repeat (`v42_seed0`, seed 4, 8 modules, no pick misses) is identical with and without the fix.
- `v42_seed1`, seed 4, 4 modules, every first try withheld: without the fix the second try got `None` and held 0 of 4 (4 operator clears, 0 sorted); with it, the same tester and its belief, held 4 of 4 (0 clears, 4 sorted).

**Which cells change:** any cell whose first pick misses, most of all those with the learned pick (`v42_seed0-2`, `loo_place_seed0-2`). A healthy shift is unchanged.

**When it was decided.** The user decided the fix on 2026-12-18, after seeing the `4a1e48c` development data (read lock-ready) and before any lock. The development stage is rerun in full at the new commit; the `4a1e48c` fits are not used for the cell lock (kept as void evidence in `~/scratch/logs/v42_cell_void_4a1e48c/`).

## 21. Change of 2026-12-19: four controller fixes found by a bug hunt before the lock

*Branch `v42-cell`. No target, lock, set, policy or cell definition changed; the controller's failure branches only (`control/test_cell.py`), and two descriptive KPIs beside C2 (`evaluation/test_cell.py`; the report shows them from the cell lock's commit). Sections 0-20 are left as they were written; where they say otherwise, this section holds.*

**What happened.** Before the final shifts, a bug hunt read `v42-integration` at `d832398` for hand-offs and recovery paths that the tests and the development stages had not exercised. It used the void `4a1e48c` development stage (`~/scratch/logs/v42_cell_void_4a1e48c/`, section 20) and its own probes in a throwaway worktree, on throwaway development seeds (551000-556999). It found four controller bugs, all on failure paths, and two matters the report must state (the FAIL bin's fill and C2's reach, below). An independent review (`~/scratch/claude/bughunt_review/`) then checked each fix in its own throwaway worktree at `d832398`, on throwaway seeds 551300-551302. It confirmed all four bugs. F2 and F5 land as the bug hunt proposed them; F1 and F6 land with changes (F1 releases the latch before every door attempt, not only the first; F6 gets a guard for a module knocked off a drawer's tray); C2's columns land as descriptive only. It also found F1's effect much larger than the bug hunt had reported (below). Every number in this section is **development**: void development data (the `4a1e48c` stage) or probes, never a result.

**The causes and the fixes.** All four are in `TestCellController` (`control/test_cell.py`) and act only in failure branches.

1. **A latched tester with no test running cannot be opened by any door actor (F1).** A lid or drawer tester latches whenever it is pushed shut fast enough, in any state. `Machine.update` unlatches it only when a test reaches DONE; otherwise only the pneumatic tester's open signal (`request_open`, refused while a test runs) or `reset()` releases it, and no door actor can. So a tester latched with no test running could never be re-opened: a test faulted after the close (`not_running`: the module knocked out of its seat by the close; or a test aborted while running), an empty nest shut and latched, or a lid or drawer that a failed open attempt left pushed shut and latched again. `open_tester` then looped the door actor against the latch (`not_opened`, then `never_touched` at 0 N), an operator cleared the module ("door would not open", section 17's audit fix 1), and the tester was blocked for the rest of the shift. **The fix:** before every door attempt, `open_tester` releases the latch of a tester that is latched and not running a test, as the pneumatic tester's open signal does. That is also the door slot's contract and its training start (shut and unlatched, `environments/door.py`). A running test is never released. An opening at a DONE tester normally finds it unlatched already, so the normal path is unchanged. A door that truly will not open still goes to an operator, as section 17 records. The bug hunt's version released the latch only before the first attempt; the review showed that the latch can catch again *during* a failed first attempt, so the release comes before each attempt (the first attempt is the same either way).
2. **`take_back` re-opens a drawer with a stale belief of its nest (F2).** `serve` measures a tester before every opening; `take_back` did not. Its belief was the insertion's, measured with the drawer open, and the drawer has since slid shut, so the door's hand-over (`lower_to_door_start`, over the believed nest) started about 120 mm off. **The fix:** `take_back` measures the tester before it re-opens it. This path is reached only after F1's fault, so F2 was masked by F1 until now.
3. **The pick slot's second try does not start facing the infeed (F5).** After a first try that did not hold, `regrip` opens the grip and calls `to_carry`, which points the base at the hand's current bearing, then calls the pick slot again without going back to the infeed. The pick's contract (`docs/v4_2_actors.md` section 2) and the learned pick's training start with the base facing the infeed. **The fix:** one `go_station(infeed)` before the second try. Section 20's check withheld first tries with the hand on line, so it could not show this.
4. **In `serve`'s not-seated path, the final unload gets no second try (F6).** After the insertion and its unjam, the controller ran one unload and then called an operator ("jammed in the nest"). The unload slot's contract says "not held: one more try, then an operator", and `take_out` and `take_back` give that try. **The fix:** the not-seated path calls `regrip(part, rec, "unload", name)` unless the unload before it had already failed, so there is never a third try, and not for a module the failed unload knocked off a drawer's tray (`fell_out`: out of the hand's reach; `serve`'s own comment records that a pick there drove the arm round over the conveyor). `take_out`'s and `take_back`'s regrips have the same exposure to a fallen module; that is older than the bug hunt, is left as it is, and is noted for v4.3.

**Checks (development, not results; throwaway worktrees, development seeds):**
- **F1, in the void `4a1e48c` stage (the review's recount):** 28 testers were blocked by a door that would not open. Only 2 were the `take_back` fault case the bug hunt found, both on TB after a learned door's close (peak 183-230 N): `loo_pick_seed1`, seed 7, TB blocked from 443.8 s of a 1635.7 s shift (73 % of the shift lost on TB); `v42_seed1`, seed 6, from 948.4 s of 1641.1 s (42 %). **The other 26 came from `serve`'s opening, and 15 of them show the re-latch signature:** the first attempt moves the lid or drawer more than 1 cm and ends shut again, and the second attempt is `never_touched` at 0 N. The planned cell's TA and TB have no closing spring (let go anywhere from 1 to 10.5 cm open, they stay put and never latch), so the re-latch comes from the door actor pushing the door shut. The fair cell's `feel_v2` never failed an open (0 of 79); the learned-door cells failed 2-16 opens each, and every failed pair blocked a tester for the rest of the shift (up to 99 % of a shift on TA or TB). The other 11 door failures, with no latch involved, are genuine misses of the learned door (often a second attempt from a part-open drawer): real behaviour, reported (C3, door moves), not changed.
- **F1, measured directly** (`v42_seed0`, seed 551300, 5 modules): the learned door's first open of TA (empty, unlatched) failed at 91 N and left TA latched; at `d832398` the second attempt was `never_touched` and TA was blocked from 38 s. The bug hunt's version of the fix gave the identical shift (the latch caught during the first attempt, after its single release). With the fix the second attempt started unlatched; it still failed (107 N: this door genuinely misses TA here), so TA stayed blocked, but TB was not lost: a later second attempt opened it. 5 modules sorted in 342.0 s instead of 515.8 s (52.6 against 34.9 judged per hour), one tester blocked instead of two.
- **F1, forced** (TB's first close forced to a fault; seed 551001, 3 modules): without the fix, `v41style_seed1` (learned door) `never_touched` twice and `fair` (`feel_v2`) `not_opened` twice; in both an operator cleared module 1 and TB was blocked. With the fix the door opened on its first attempt (learned 118 N, `feel_v2` 13.6 N), module 1 was sorted to REWORK as not tested (`not_running`), with no operator clear; `fair` ended sorted 2, not tested 1, no operator intervention, which is section 17's intended outcome for a knocked module.
- **F2:** the drawer's belief in `take_back` was 119.9 mm off, and the void data's hand-over height 0.0005 m, outside the door's trained range of 0.03-0.35 m. With the measure: 1.9 mm off, and the hand-over is a normal opening's (radial 0.069 m, height 0.155 m). With the latch released but the belief still stale, the learned door still opened on its first attempt (102 N): F1 is what lost the testers; F2 is a hand-over outside the trained range. The review's test records the belief's error at every drawer opening: 0.0 and 0.12 m without the fix, 0.0 and 0.0 with it.
- **F5** (a stand-in pick misses module 1's first try with the hand 4 cm to the side; seed 551002): without the fix the second try started with the base 0.080 rad (4.6°) off the infeed, and the pick's before-contract failed ("facing the infeed"); with it, 0.000 rad and the contract clean. The stand-in held either way (it is not sensitive to the angle); the bias is the learned pick's. The void stage had no readable first-try miss, so the expected effect on the final shifts is small.
- **F6, in the void `4a1e48c` stage:** modules whose unjam held and whose final unload did not, then cleared as "jammed in the nest": `v42_seed0` 3, `v42_seed2` 4, `loo_place_seed0` 3, `loo_pick_seed0` 1, `v41style_seed2` 1 (12; the review's recount agrees). Elsewhere in that stage, unload second tries recovered about 3 of 16.
- **A shift with no failure:** the review compared the whole `run_shift` result (every record, event, door move, activity, the timeline and the KPIs; wall-clock fields and the two new KPIs ignored) with and without the five changes. `fair`, seed 551301, 5 modules, no fault: identical. `v42_seed2`, seed 551302, 4 modules (learned pick, door, insertion and place; one failed insertion whose unjam did not hold, then a REWORK place that fell): identical, no changed branch taken. `v42_seed0`, seed 551300: different, as intended (F1, above).

**What the fixes change in the report** (section 4; no target or definition changed):
- **F1:** a module whose test faulted under a latched lid or drawer is taken back and sorted to REWORK as not tested (`not_running` or `test_aborted`, **C2**), as section 17 intended, instead of being cleared by an operator, and the tester then serves on for the rest of the shift (**C1**). A tester whose failed open left it latched gets its second attempt from an unlatched start instead of being blocked. This bias fell entirely on the cells with the learned door (`v42_seed*`, `v41style_seed*` and the leave-one-out cells with the learned door): **C1** most, and **C4** only in part, since the v4.1-style cell has the learned door too.
- **F6:** a module the second unload recovers is sorted to REWORK as not tested (`not_seated`, **C2**), not cleared by an operator (**C3**). Expect about 1 module per cell per seed.
- **F2, F5:** no count changes in kind; the door's and the learned pick's hand-overs start inside their training range.
- **Section 17's account of v4.1's final shifts:** its TB module "whose test had faulted" and would not re-open is very likely this latch (F1). It was not rerun to confirm. v4.1's results are not rerun or changed, and their C1 and C2 counts stand as section 17 states them.

**Which cells change:** F1: every cell whenever a lid or drawer test faults, and every cell whose door's failed open leaves a tester latched; in effect the cells with the learned door change most. F2: every cell whenever a drawer test faults. F5: any cell whose first pick misses, in effect the cells with the learned pick (`v42_seed0-2`, `loo_place_seed0-2`). F6: any cell with a module that will not seat and an unjam that held (in the void stage `v42_seed0`, `v42_seed2`, `loo_place_seed0`, `loo_pick_seed0`, `v41style_seed2`). A shift with no failure is unchanged (the check above).

**Real behaviour, reported, not changed (F4)** (the user's decision, 2026-12-18)**:** the learned place was trained on an empty FAIL bin (`environments/cell_place.py` draws its bin episodes with no neighbours), and the cell empties the bin only at 4 modules. In the void `4a1e48c` stage, every cell with the learned place, its success in the FAIL bin by modules already in it: 0: 35/35, 1: 32/32, 2: 24/25, 3: 11/19 (the review's recount agrees). Each failure was `not_released` for the full 15 s, then the slot's set-down (about 16 s more); 1 of the 9 (`loo_pick_seed1`) did not land and went to an operator. A probe on 12 of the place's own FAIL-bin training episodes per seed, the bin empty and then with 3 modules in it, nothing else changed: seed 0 12/12 then 5/12, seed 1 12/12 then 12/12, seed 2 12/12 then 3/12. The scripted place pays no such cost. The cost is small (about 0.8 places into a 3-module bin per 30-module shift, about 16 s each: roughly 0.3 % of throughput) next to F1's lost testers. The bin's capacity stays as it is in every cell: changing it after seeing development data, because it hides a learned skill's weakness, is the tuning a pre-registration exists to prevent. The gap is reported with the cell's results as a training gap of the learned place (C1, C5), seed by seed; retraining with filled bins is for v4.3. From `e32bfa5` the controller records, for each place into the FAIL bin, the modules already in it when the place starts (`bin_before` in the place's record, counted as `sort` counts them to have the bin emptied; it only reads positions, so no shift's course changes), and the report's breakdown by fill reads that count instead of replaying it from the places.

*Added 2026-12-19 (a follow-up probe of F4's mechanism; the paragraph above is left as it was written, and nothing in it changes):* **with 3 modules in it, the bin holds a column, and the column's top is the release interlock's limit.**
- **Why a column:** every drop into the bin aims at its exact centre, the module square to the hand: the scripted reject and the slot's set-down release it with its bottom 5 cm over the walls (130 mm), and the learned place's drop point is the same. The simulated modules land square on one another, so 3 drops stand as a column at the centre: centres at 30, 90 and 150 mm, offsets under 2.3 mm, its top at 180 mm, 100 mm over the 80 mm walls. This is an idealisation, since real drops scatter, and it is the same in every cell and in v4.1, which had the same bin (180 mm, walls 80 mm), the same drop and the same capacity of 4.
- **The interlock:** over the bin, the learned place may let go only with its module believed within 49 mm of the bin's centre and its bottom under the walls + 10 cm, which is 180 mm (`environments/cell_place.py`, `release_allowed`), exactly the column's top. Within 49 mm the held module cannot pass beside a 60 mm column, so over a full column it can let go only while it rests on top. It is allowed then only by contact penetration and the in-hand belief's error, within about 1 mm of the limit.
- **The probe** (throwaway, the locked places, 6 FAIL-bin episodes per seed, 3 modules dropped first, each column standing with its top at 179.9-180.0 mm; the same episode with the interlock switched off as a control): seed 2 succeeded 6, 1 and 1 times out of 6 (empty bin, column, column without the interlock). It rests on the column and never asks to let go (no request in its failures, interlock on or off): it waits for the depth at which it lets go in an empty bin (bottom 115-133 mm). Seed 0 succeeded 5, 2 and 5 times out of 6. It asks to let go from high up and is blocked until it is under 180 mm; without the interlock it lets go 260-277 mm up and succeeds. With the interlock it presses down, and twice it pushed the column over, knocking a module out of the bin. Seed 1 succeeded 6, 6 and 6 times out of 6: it asks as it touches the column and is allowed by 0.3-0.9 mm.
- **So the 3-module bin is partly a geometry artefact of the cell, not only a training gap:** the column exists because of the idealised drops at a single point, and it stands exactly at the interlock's limit. Given the column, seed 2's failures are its own (a training gap: it never saw anything in the bin), seed 0's go through the interlock, and seed 1's successes rest on a knife-edge. The fourth drop of the scripted place (and the slot's set-down) also drives the held module down to 130 mm into the 180 mm column and topples it; that is where modules are knocked out of the bin (the next note). The bin, its drop and its capacity stay as they are (the user's decision above); this is stated with the cell's results beside the breakdown by fill.

**C2 stays as pre-registered** (the user's decision, 2026-12-18): modules sorted to REWORK as not tested (section 4). Beside it the report shows two descriptive columns, with no bar: `not_tested_verdict` (every module judged "not tested", wherever it ended) and `never_tested` (readable modules taken that were neither tested nor judged, mostly operator clears), since an operator clear drops a module out of C2 (in the void stage, `v42_seed0`'s C2 was 0 under both schedulers against `fair`'s 2 and 1, with 6 and 1 readable modules never tested). The two KPIs (`kpis()` in `evaluation/test_cell.py`) land with the fixes; the report's columns (`scripts/v42_cell_report.py`: a `beside` entry in each seed's C2 and a descriptive line under the C1/C2 table; results from before the KPIs show `None`) go in with the cell lock's commit. One caveat, which the report states: a module that was tested but sits in a tester that will not open has no test result recorded, so it counts as never tested; after F1's fix this should be rare. F1's fix also removes much of what drove the gap, since "door would not open" clears were a large share of the learned cells' operator clears.

**When it was decided.** The user decided the four fixes and the two KPIs on 2026-12-19, after seeing development data (the bug hunt's reading of the void `4a1e48c` stage, its probes and the review's, all on throwaway development seeds) and before any lock: no cell lock, visit times or final shift exists yet. The FAIL bin's fill and C2 were decided on 2026-12-18, as above. All of it is in `control/` or `evaluation/`, so the development stage is rerun in full at the new commit, all cells including `fair`, as section 17 requires after any change to the cell's code; no fit from an earlier commit is used for the cell lock, and the `4a1e48c` stage stays void development data.

**Commit and tests.** `654d073` on `v42-cell` (F1, F2, F5, F6 in `control/test_cell.py`; the two KPIs in `evaluation/test_cell.py`); the report's columns in the cell lock's commit. Tests, in `tests/test_cell_recovery.py` (13, each failing before its fix, but for 3 guards that pass before and after: a running test stays latched, never a third unload, no unload for a module knocked off a drawer): F1 a tester knocked empty by the close re-opens with the real `feel_v2` door (TA and TB, the module knocked out after or before the latch caught), a test faulted under a latched lid re-opens, a running test is never released, and a second door attempt after a failed one that re-latched (at an empty and at a DONE tester); F2 every drawer opening starts from a belief of the drawer as it stands; F5 the second try starts facing the infeed; F6 a second unload after an unjam that held, never a third after one that did not, none for a module knocked off the drawer. The suite's door stand-in (`TeleDoor`) no longer releases a latch itself, as no real door actor can: it had hidden F1.

*Added 2026-12-19 (decided by the user on 2026-12-19, before the development rerun; fix commit `63eaaf9`; nothing above reworded):* **a module knocked out of the FAIL bin is cleared by an operator, not counted as sorted.**
- **What happened.** `sort` checks only the module it has just placed (`in_bin`). When a later drop topples the column in the bin (the note on F4 above), a module placed earlier can end on the bench beside the bin. It kept `sorted_to: fail_bin`, so it was counted judged (C1) and sorted as its verdict (C3). Its body stayed there for the rest of the shift and was never emptied with the bin. The end-of-shift invariant (section 17) did not see it, because it checks the testers, the belt and the hand.
- **How often** (development data, never a result): a lower bound, from the shifts whose FAIL places, replayed in time order (the bin emptied at 4), empty it more often than the controller did (`kpis.bin_emptied`). The void `4a1e48c` stage had 8 of 52 shifts, each with one module out of the bin; 7 of them were cells with the scripted place (`fair` seed 4, `loo_pick_seed2` seed 4, `loo_place_seed0` seed 6, `loo_place_seed2` seed 4, `v41style_seed0` seeds 4 and 6, `v41style_seed2` seed 6) and 1 the learned place (`v42_seed0` seed 4). The void `e839518` stage had 7 of 45. v4.1's committed shifts had 1 of 50 (`v41_cell_final`, learned seed 0, shift 1004; v4.1's results are not rerun or changed). A throwaway fair shift (seed 556120, 30 modules, at `d832398`) had one: the fourth FAIL drop knocked a bad module out at 1305 s, and it stayed counted `bad->fail_bin` to the end.
- **The fix** (`control/test_cell.py`, `TestCellController.clear_knocked_out`). After every place into the FAIL bin has settled, and once at the end of the shift, a module recorded in the FAIL bin whose body is outside it by the bin's own rule (`in_bin`) is handled as `sort` already handles a module fallen at its place: an operator takes it away ("knocked out of the fail_bin", an operator intervention, C3), its failure is counted (`sort_fail_bin`, `knocked_out`), it is no longer sorted (not judged, C1), and its body goes back to the hopper. When nothing was knocked out, it only reads positions.
- **What it changes in the report:** in a shift with a knock-out, one module fewer judged (C1) and one more not sorted, one more operator intervention, and, if the module was bad, one `missed` in `caught` instead of its reject reason. In the throwaway fair shift above, the fix gave 28 judged instead of 29 (50.0 judged per hour instead of 51.8); the shift was the same up to the knock and the same length. It falls mostly on the cells with the scripted place, `fair` included. **A shift without a knock-out is unchanged:** the whole `run_shift` result (every record, event and activity, and the KPIs) was identical with and without the fix, on 10-module shifts on throwaway seeds, for `fair` (seed 556130, at `94f2e74`; seed 556121, at `d832398`) and `loo_pick_seed1` (seed 556132, at `94f2e74`, with seed 1's learned door, insertion and place). `v42_seed1` cannot run at `94f2e74`, because the learned pick's run config does not load there (`CellPickConfig` has no `training` key on this branch).
- **Tests** (`tests/test_cell_recovery.py`): a stand-in place that knocks a module out of the bin on its third FAIL place, and `test_a_module_knocked_out_of_the_fail_bin_is_cleared_not_sorted`, which fails before the fix ("sorted to the FAIL bin, not in it") and passes after. The end-of-shift invariant (`unaccounted`) also checks that a module sorted to the FAIL bin lies in it.
- **When.** It lands before the development rerun: it is in `control/`, so the development stage reruns in full, as section 17 requires.

*Added 2026-12-19 (a fresh review of the fixes at `a819b22`, and an independent review of these two fixes; decided by the user on 2026-12-19, before the development rerun; fix commits `f85f4ef` and `c11875b`; nothing above reworded):* **two follow-ups, both on failure paths: no unload is sent for a module knocked off a drawer's tray, and the FAIL bin comes to rest before the shift's last check.**
- **A module knocked off TB's drawer tray (the review's finding 1).** F1 made two unloads reachable that could not run before it: at `d832398` a tester latched with no test running could never be re-opened, so `take_back` after a latching close and `take_out` at FAULT ended at "door would not open". `take_back` never checked `fell_out`, and `take_out` checked it only when the tester had no module, but a FAULT tester keeps the module it lost (`Machine.update`), so the guard was skipped exactly at FAULT. A module knocked off the drawer's tray by a close (or mid-test, under the latched drawer) then got the unload slot, and its regrip, aimed at it under the box: the move `serve`'s comment records as driving the arm round over the conveyor. F1's note above ("`take_out`'s and `take_back`'s regrips have the same exposure … older than the bug hunt") understated it: the first unload was unguarded too, and F1 is what made both reachable. **The fix:** in both, after the opening, a module that `fell_out` is cleared by an operator ("knocked out of the nest", as `take_out`'s existing guard, C3) and no unload is sent; `take_out` then acknowledges a FAULT tester. A DONE tester drops its module as soon as it leaves the nest, so the guard reads the same there; lid testers are unchanged (a module knocked out of a lid's nest stays in the box and is picked out, as before). **What it changes in the report:** such a module moves from REWORK as not tested (`not_running` or `test_aborted`, C2) to an operator clear (C3; it was counted in `never_tested` either way). Whether F1's forced check above (TB's module 1, sorted to REWORK) is such a case depends on where its forcing left the module (unseated on the tray, or off it); it was not rerun. The bias falls on TB with the learned door (the 183-230 N closes above).
- **The shift's last FAIL drop (finding 4).** `sort` checks the FAIL bin 0.2 s after a drop; a module still moving then is caught at the next FAIL place or at the shift's end. But the end-of-shift check stepped no simulation, so after a shift whose last action was a FAIL drop it saw the 0.2 s state again. **The fix:** after the shift's end (`t_end` and `timed_out` recorded first), `settle_bin` steps until no module recorded in the FAIL bin moves (under 0.01 m/s and 0.1 rad/s, at most 2 s), then the knock-out check runs. The shift's time and its KPIs are not changed by the settle; it steps nothing when the bin is still; it can add up to 2 s of steps after the shift (a video's last frames, the speed governor's counters) only when the bin is still moving at the end.
- **Checks (throwaway worktree, development seeds, never a result).** Tests in `tests/test_cell_recovery.py`, each failing at `a819b22` and passing with its fix: `take_back` sends no unload for a module knocked off the drawer by the close (it is cleared); `take_out` at FAULT sends none for a module knocked off mid-test (cleared, the tester acknowledged); a module thrown out over the bin's wall by the shift's last FAIL drop, over the footprint still at `sort`'s check, is cleared ("knocked out of the fail_bin") and the cell left alone after the shift agrees with the records. The F1 and F2 tests' TB cases now expect the knocked module cleared, not reworked (its `not_running` failure still counted). **A shift with no failure is unchanged:** the whole `run_shift` result (records, events, door moves, activities, timeline, KPIs, and the FAIL bin after each FAIL sort) was identical at `a819b22` and with both fixes, 10 modules each: `fair`, seed 556140 (650.0 s, 1 FAIL place), and `loo_pick_seed1`, seed 556141 (595.7 s, 2 FAIL places; seed 1's learned door, insertion and place). Neither shift ended on a FAIL drop, so neither exercised the settle with a moving bin. `v42_seed*` was not run (`v42_seed2` may crash at `a819b22`, another agent's open case).
- **When.** For the user's decision before the development rerun: it is in `control/`, so the development stage reruns in full, as section 17 requires.

*Added 2026-12-19 (after the development rerun at `a819b22` had started; decided by the user on 2026-12-19: the fix lands before the development rerun, and that stage at `a819b22` is void; fix commit `906e2ac`; nothing above reworded):* **the insertion's aim raised an exception that ended a shift, and `v42_seed0`'s lower rate at `a819b22`.**
- **What happened.** `v42_seed2`'s fitting shifts stopped at 14:40 with `RuntimeError: no wrist turn brings the rib to the slot` (`ScriptedTending.keyed_turn`, reached through `aim` at the start of the learned insertion). The stage logged the cell FAILED and went on. Replayed in a throwaway worktree at `a819b22`, it is seed 6; seeds 4 and 5 run to their end. Seed 6 is identical to the void `d832398` shift up to 946 s. There F5 acted for the first time: an unreadable module's second pick, now from the infeed, held it, and it went to the FAIL bin instead of to an operator. That moved the timing, nothing else. At 1025.6 s module 18's first learned insertion at TA failed (`not_released`). The unjam (the compliant unload, unchanged) held the module, but on its side (86.7 deg in the hand, 131 N). The second insertion's aim then found no wrist turn, regrasped (set it down and picked it again), still found none, and raised. Module 18's own pick was clean (one try, `right_way`, 1.8 mm).
- **The cause is older than today's fixes.** The raise has been in `keyed_turn` since v4.1. In 108 earlier second insertions after an unjam (`a819b22` 24, the void `d832398` 37 and `4a1e48c` 47), the unjam had never left the module held over 45 deg, so it never fired. F5 only changed the timing that exposed it; it is working as section 21 describes.
- **The fix** (`control/scripted_tending.py`, `control/test_cell.py`). `keyed_turn` raises `NoKeyTurn`, a `RuntimeError` (any other caller stops as before). `TestCellController.insert` catches it from the insertion slot, records the attempt (`no_key_turn` in its `inserts` entry) and an `insert` failure (`no_key_turn: True`), and makes no further attempt, which would aim the same way. A module still held then goes, as any module that would not seat, to the REWORK tray as not tested (`not_seated`, C2); one the regrasp let go of is cleared by an operator ("could not be turned to the slot", C3). Whether a module the unjam leaves far off upright should get a second insertion at all is left as it is (a design question, not a bug).
- **A shift that never meets it is unchanged:** the whole `run_shift` result was identical with and without the fix, on 10-module shifts on throwaway seeds at `a819b22`: `fair` (seed 556150) and `loo_pick_seed1` (seed 556151). (`fair`: 9 of 10 judged in 745.1 s, with two failed insertions, so the insertion's failure path ran; `loo_pick_seed1`: 10 of 10 in 556.2 s.) With the fix, the crashing shift (`v42_seed2`, seed 6, at `a819b22`) runs to its end: module 18's second attempt is recorded as an `insert` failure with `no_key_turn`, it goes to REWORK, falls at the tray (it is on its side) and is cleared by an operator; 28 of 30 judged in 1686.7 s (development data).
- **Tests** (`tests/test_cell_recovery.py`): a stand-in insertion that runs the cell's own `aim`, and a module whose rib, held, no wrist turn brings to a slot (a regrasp does not mend it). `test_a_module_no_wrist_turn_brings_to_its_slot_goes_to_rework` fails before the fix (the `RuntimeError` ends the shift) and passes after (REWORK, `not_seated`, one `insert` failure).
- **`v42_seed0`'s lower rate at `a819b22`** (development data: 50.2 judged per hour pooled over seeds 4-6, against 57.8 at the void `d832398` and `4a1e48c`) **is not a bug.** In all three shifts the first difference from `d832398` is F6, working as designed. After two failed insertions and a failed unload, F6 gives the unload its one more try. In this cell it held 0 of 5 times, costing 7-9 s each. Until that point each shift is identical. After it, the learned door's and the learned insertion's own misses fall at other moments (chaotic divergence):
  - In seed 6 the learned door missed twice at TA (588 s) and at TB (879 s), and the shift ran on TC alone (43.4 against 58.2 per hour). F1 acted once there, correctly: it released TA's re-latch before the second attempt, which then missed on its own (111 N).
  - In seed 4 the `d832398` shift had been flattered by the latch bug: it blocked TA, where this cell's learned insertion fails most, at 584 s.
  - Seed 5 went the other way (59.5 against 56.7).
  - No shift of the cell at `a819b22` has a FAULT state or a `take_back`.
  - Seed 6's 50 IK failures come from the unload of a module already on its side after a failed unjam, on the not-seated path that predates the fixes.
  - `fair` (54.1 against 54.7) and `v42_seed1` (60.0 against 59.4) barely moved.
- **When.** It lands before the development stage is rerun: it is in `control/`, so the stage reruns in full, as section 17 requires.

*Added 2026-12-19 (after this section's notes were written; replays outside the repository, diagnostics only, never results; nothing above reworded):* **v4.1's lost testers, replayed with the latch recorded.** The note on what the fixes change calls v4.1's final-shift TB module "very likely this latch (F1)" and says it was not rerun. Shifts 1001-1004 of v4.1's learned seed-0 cell (`results/v4/test_cell/v41_cell_final/learned_seed0_planned_n30_seeds1001-1002-1003-1004-1005-1006.json`) were then replayed at `07aec4f`, the v4.1 cell lock, in a throwaway worktree, recording each tester's state and latch before and after every door move; each replay ran from the shift's start to just past its last block, and reproduced every committed door move it reached (time, tester, outcome, peak force).
- **Tester A, shifts 1001-1004:** each first lid open by the learned door (`not_opened`, 96-308 N) started unlatched and ended with the lid shut and latched; each second attempt started latched and was `never_touched` at 0 N.
- **Tester B, shift 1004:** the drawer close at 509.95 s (226.6 N) left it latched and the test faulted (`not_running`); both drawer opens started latched and were `never_touched` at 0 N.
- **With a release before every attempt** (shifts 1002 and 1004 only): the second lid open on A opened in 1004 and failed again in 1002 (`not_opened`, 288.6 N), so some of these testers may have been lost anyway.

So 6 of seed 0's 10 failed door moves very likely started against a latch the controller never released, and 4 were the learned door's own misses. The replays, their script and their outputs are **not in the repository**: this is very likely, from those replays, not confirmed from committed data. v4.1's results are not rerun or changed (`docs/results.md`, the v4.1 section's notes of 2026-12-19, on `v42-figures`).

## 22. The final shifts, as they came (2026-12-20)

*Written 2026-12-22. Branch `v42-integration`, at the cell lock `27b1b08`. No target, lock, set, policy, cell definition or code changed, and nothing was rerun. The verdicts are [v4_2_targets.md](v4_2_targets.md) section 6's (the final shifts, as they came). Sections 0-21 are left as they were written.*

**The run.** Section 4's final shifts ran once at clean `27b1b08`, 2026-12-20 11:27:18-16:27:37, through `scripts/final_cell_v42.sh` (`launch_cell_B.sh final`, from the user's `GO_CELL_B` final line): section 16's 13 cells (outcome S), one after another, 3 shifts at once, seeds 2001-2006, 30 modules, svf. Every cell ended exit 0; none was rerun. `scripts/v42_cell_report.py results/v4/v42_cell/final` ended exit 0: every integrity check passed, no problem. Results: `results/v4/v42_cell/final/` (the 13 results, `report.md`, `report.json`).

**The verdicts** (targets section 6): C1 MET for seeds 0, 1 and 2 (+16.3 %, +20.9 %, +21.0 %; 5, 6 and 6 of 6 shifts above); C2 MET, MISSED and MET (0, 14 and 0 not tested against the fair cell's 4); C3 no escapes in any cell; C4 within the shifts' noise for every seed; C5 not shown on 6 shifts. C4 and the learned pick's C5 for seeds 0 and 1 carry the disclosure of 2026-12-20 (`713a492`).

**Section 17's disclosure: the learned pick's second try** (the report's pick failures by tester; the records agree in every cell). In the six cells with the learned pick (`v42_seed0-2`, `loo_place_seed0-2`), a first try missed only on modules the scanner could not read (picked for the FAIL bin), never on one picked for TA, TB or TC: none in seed 0's cells; 2 in each of seed 1's, both lost after the second try and cleared by an operator ("pick failed"); 2 in each of seed 2's, both recovered by the second try. The scripted pick missed none.

**Section 21's fixes, as they fired** (counted from every shift's records by `scripts/v42_fix_paths.py` at `081cb16`, branch `v42-fixcounts`; descriptive, never a verdict or a target):
- **F1, F2:** no opening at FAULT. 11 `take_back` openings after `not_running`, every one at the drawer, the latch released and the drawer measured first, and all 11 opened (`v42_seed1` 4, `v41style_seed1` 3, `loo_pick_seed1` 2, `loo_place_seed1` 2). Those modules went to REWORK as not tested (`not_running`, C2): seed 1's 4 are among its C2's 14. 36 other second open attempts after a failed first, 20 opened (whether the latch was released is not recorded). 11 modules were still cleared because a door would not open (`v41style_seed0` 4, `v42_seed0` 3, `loo_pick_seed0` 2, `loo_place_seed0` 1, `v41style_seed1` 1).
- **F5:** 8 second tries of the pick, 4 held (above).
- **F6:** 21 second final unloads on the not-seated path, **0 held** (`v42_seed0` 3, `v42_seed2` 3, `v41style_seed2` 4, `loo_pick_seed2` 3, `loo_place_seed0` 2, `loo_place_seed2` 6). Section 21 expected about 1 module per cell per seed; the development rerun at `242ca0d` (development data, 4 shifts a cell) had 13 with 1 held. So every module on that path still ended "jammed in the nest" (an operator clear, C3), after one more try.
- **`63eaaf9`, `c11875b`, `f85f4ef`, `906e2ac`:** none fired: no module knocked out of the FAIL bin or out of a nest, and no insertion with no wrist turn to its slot.

**F4, the FAIL bin by fill** (the report's C3 `fail_bin_by_fill`, the controller's own count): the learned place of the v4.2 cells, its own successes over its places with 0, 1, 2 and 3 modules already in the bin: seed 0 4/6, 5/5, 4/4, 1/1; seed 1 6/6, 5/5, 3/3, 1/1; seed 2 6/6, 4/4, 2/2, 2/2. Every module landed (the slot set seed 0's two down). Seed 0's two failures were into an empty bin; with 3 in the bin, every place succeeded.

**Operator clears** (C3; a tray swap is routine): the fair cell none; the v4.2 cells 15, 2 and 11 (seed 0: jammed in the nest 7, fallen at the pass_tray 4, door would not open 3, fell out of the nest 1; seed 1: pick failed 2; seed 2: jammed in the nest 11). Over the 13 cells 84: jammed in the nest 54, fallen at the pass_tray 12, door would not open 11, pick failed 4, fell out of the nest 2, fallen at the rework_tray 1; tray swaps 228.
