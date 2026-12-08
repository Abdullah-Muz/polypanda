# v4.2: the cell (targets section 6), ready to run

*Branch `v42-cell` (from main `6f61c9e`), 2026-12-08. Everything the cell runs of [v4_2_targets.md](v4_2_targets.md) section 6 need (C1-C5), built and tested, so the cell can run as soon as the last skill locks. **No final shift ran, nor can one run yet:** the guard refuses every cell until the pick, the unload and the presentation are locked and the cell lock fixes each cell's visit times. No target changed. The smoke shifts below are development shifts (seed 4, 6 modules) and **non-binding**.*

## 0. The short version

- **The place's lock is in the lock table** (`configs/cell_locks.yaml`), exactly as the targets recorded it (2026-12-04, lock commit `dbf9f6d`), each hash checked against `runs/`.
- **The cells are named definitions** (`configs/v42_cells.yaml`, `evaluation/v42_cell.py`): `fair`, and per training seed S `v42_seedS`, `v41style_seedS` (C4), `loo_pick_seedS`, `loo_unload_seedS`, `loo_present_seedS`, `loo_place_seedS` (C5): 19 cells. Every one has every v4.2 condition and svf.
- **Skills plug in by their lock.** A learned slot takes its locked run from `configs/cell_locks.yaml`; when the pick, the unload and the presentation are locked, their entries go into that table and every cell runs them, with no other change. Until then a cell with one of them learned is refused, or, with `--candidates` (development and smoke only), the skill's candidate stands in (today the fair script) and the result is marked **non-binding**.
- **svf's visit times are fitted per cell** from the cell's own development shifts (`scripts/fit_cell_visit_times.py`, the svf check's own fit), then fixed in the cell lock (file and sha256 in `configs/v42_cells.yaml`).
- **The final shifts** (2001-2006, 30 modules, svf, once) run only through `scripts/run_v42_cell.py --final-shift` (`scripts/final_cell_v42.sh` launches all 19 cells), which refuses unless every skill is locked for every training seed, each learned slot runs its lock of the cell's own seed (sha256), the cell's visit times are the cell lock's, the tree is clean and the result new. `scripts/v42_cell_report.py` scores C1-C5.
- **The smoke shifts ran end to end:** the fair cell and the v4.2 cell of seed 0 (learned door, insertion and place from their locks; pick, unload and presentation by the scripts, non-binding), first under lw (the fitting shifts), then under svf with their fitted times. Numbers in section 5.
- **The run plan** (section 6): 190 shifts of 30 modules (76 development, 114 final), about **48 CPU-hours**; about 16 h of wall time at 3 shifts at once beside the trainings, about 6-7 h at 8 at once on the free machine.
- **Open questions** for the user, each with a recommendation: section 7.

## 1. The cells

| Name | Learned (each its lock for training seed S) | Scripted (the fair cell's script) | For |
|---|---|---|---|
| `fair` | none | pick, unload (the compliant pull), presentation, place: speed-matched; search insertion; `feel_v2` door | C1, C2 (the baseline), C3 |
| `v42_seedS` | pick, insertion, door, unload, presentation, place | none | C1, C2, C3 |
| `v41style_seedS` | door, insertion | pick, unload, presentation, place | C4 |
| `loo_<skill>_seedS` (pick, unload, present, place) | the v4.2 cell's, but `<skill>` | `<skill>` | C5 |

**Every cell's conditions** (`conditions` in `configs/v42_cells.yaml`): the planned testers (A lid, B drawer, C pneumatic), 45 s tests, realistic sensing, the proposed speed limits with the speed-matched scripts, torque scale 5, real 1 mm pockets with a 1.5 mm lead-in, the strengthened place (guarded descent, two retries) with the tray camera's height-aware seat check, the 2 ms force watches (every unload; the tray for every place: the scripted place's `TrayForceWatch`, a learned place's own env watch), the bare cell (question 4), and svf. These are exactly the fully fair scripted cell of [v4_2_fair_baselines.md](v4_2_fair_baselines.md) section 4 (`probes/fs_shift.py`); the svf check's recorded shifts pass the cell's own config check (tested).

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
- **The learned place** (seed 0's lock): 5 of 6 places succeeded, 5.8-6.25 s from the tray's stop (the script: 7.97 s median), its own tray force 15.5-29.5 N (the script's 4.3-25.2 N), in line with its one-shot. **In both shifts the fifth module, from the drawer (B) into PASS pocket 4, was carried unreleased for the env's 15 s budget** (`not_released`, the failure kind seed 0 showed once in its one-shot); the hand-back let it go, it fell out of its pocket, an operator cleared it (not judged; `sort_pass_tray`). The same module and tester in both shifts (their orders and hand-offs differ: lw and svf), so one case seen twice, not two independent ones. Not a wiring fault (pockets 0-3 seated in both), but worth one check before the cell lock (question 7).
- **The learned door** pushed 184-224 N opening the drawer (v4.1's known door-force habit, docs/v4_1_targets.md; C3 reports it per move kind).
- **The fit:** a 6-module lw shift never drives from the PASS tray to A or C, so the fit refused it ("a visit unmeasured"); the smoke fits filled those drives from the svf check's three fair lw shifts (`--fill-from`; the rail drives are the same in every cell) and are marked non-binding. Fitted (mean) load phases: fair A 13.4, B 16.7, C 18.2 s; v4.2 seed 0 A 7.8, B 8.2, C 7.7 s (the learned insertion); door moves 7.7-9.7 s against 4.4-5.0 s. Under svf both cells served C first, as the svf check found.
- **Per shift:** about 0.42-0.48 s of wall time per simulated second under today's load, so a 30-module shift (1,800-2,000 s simulated) takes about 13-16 min: **0.25 CPU-hours** is the planning figure below (the svf check's 30-module fair shifts took 12-18 min). Memory: 1.06 GB (fair), 1.31 GB (three policies); with all six policies expect up to about 1.7 GB.

## 6. The run plan

**Before the cell runs** (in order):
1. The pick, the unload and the presentation locked (each its lock in the targets), their environments' code and their lock entries on main, this branch merged, every skill's equivalence test passing. Then `bash -l scripts/dev_cell_v42.sh --dry-run` refuses nothing (without `--candidates`).
2. Question 7's check of the learned place (an env-side evaluation, about 10 CPU-minutes), and questions 1-6 decided.
3. **The development stage** (`scripts/dev_cell_v42.sh`, every cell): per cell three lw fitting shifts (seeds 4, 5, 6), the fit, one svf check shift (seed 7). At the code the final shifts will run at: a fit is invalid after any change to the cell's code (control/, simulation/, scheduling/, environments/, evaluation/).
4. **The cell lock** (for the user's approval): one commit with the 19 Timing files, the development results, their sha256 in `cell_lock.visit_times`, and the lock's note in the targets.
5. `bash -l scripts/final_cell_v42.sh --dry-run`, then `bash -l scripts/final_cell_v42.sh` at that commit (once), then `uv run python scripts/v42_cell_report.py --md ... --json ...`.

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

## 7. Open questions for the user (section 6 does not say), each with a recommendation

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
- Smoke results: `results/v4/v42_cell/smoke/` (the four shifts, the two smoke fits, `report_dev.md`).
- `uv run ruff check .` passes; `tests/test_v42_cell.py`, `tests/test_cell_actors.py` (v4.1's golden shifts bit for bit), `tests/test_cell_learned.py`, `tests/test_v41_cell_report.py`, `tests/test_scheduling.py`: 66 passed, 1 skipped (the presentation's equivalence case: its env is not on main).
