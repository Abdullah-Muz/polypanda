# v4.3 tooling: baselines, training, evaluation and the physics shifts

*Branch `v43-eval` (from v43-dev 2efb269, v43-dev 72dd575 merged), 2026-12-10. Code and tests only: **nothing here has run on real data.** No baseline, training round, model evaluation or physics shift has run; every test runs on the PLACEHOLDER timing fixtures (`tests/data/placeholder_timing_{a,b}.json`), on development shifts, or as a dry run. The goal: once the v4.2 cell lock exists, phases 1 (baselines and targets), 3 (training) and 4 (evaluation) of [v4_3_plan.md](v4_3_plan.md) section 11 run with no new code.*

*Noted 2026-12-19 (review; the text below is left as written): since it was written, the searches run on `configs/v43_baselines.yaml`'s subsets, look8 and offline 100 and look32 25 shifts per length (decided 2026-12-11; sections 1 and 7 say 100 and "the 200-shift subset"); the judged unit is decided, every cell (section 3's open question; section 6's `pooled` is refused by `scheduling/v43_lock`); a round's seeds start through the machine's strict two-job cap, two at most at once (section 4's "side by side"; [v4_3_plan.md](v4_3_plan.md) section 13, 2026-12-19 records, 3); and v4.2 is outcome S, so there is no `loo_unload` cell (section 9, item 1; 13 training cells).*

## 0. The tools, in the order they run

| Phase | Tool | What it does | Output |
|---|---|---|---|
| 0 | `scripts/v43_train_preflight.py` | once the v4.2 cell lock exists: every input training reads, present and consistent (the cells' visit times including the loo cells, the unload's case, the skills' locks, the sets' digests, the pending decisions); [v4_3_training_readiness.md](v4_3_training_readiness.md) | READY / NOT READY |
| 1 | `scripts/v43_baselines.py` | the fair baselines of plan section 6 on the model's development set, and the bar (decision 4) | `results/v4/v43_baselines/dev.json` |
| 1 | `docs/v4_3_targets.md` | the targets skeleton: plan section 7's structure, every Timing-dependent number TBD | (filled by hand from the baselines, then approved) |
| 3 | `scripts/train_scheduler_v43.sh` (+ `scripts/scheduler_round_check.py`) | one training round, 3 seeds, through `scripts/train.py`; each seed's dev reading after it; with `eval_paired_svf` (the configs' templates: 10) each validation also pairs the policy with svf on fixed validation shifts (`training/scheduler_eval.py`, logging only; added 2026-12-11) | `runs/cell_scheduler_<R>_seed<S>/` (+ `eval/paired_svf.json(l)`), `~/scratch/logs/v43_sched_train/` |
| 3 | `scripts/train_scheduler_raw_v43.sh` (+ `scheduler_round_check.py --raw`) | the raw-observation ablation of round R (decision 5: one seed, no bar), guarded as a round with its own `GO_raw_<R>`; added 2026-12-11, [v4_3_training_readiness.md](v4_3_training_readiness.md) section 5, step 10 | `runs/cell_scheduler_raw_<R>_seed0/` |
| 3 | `scripts/evaluate_scheduler_dev.py` | a trained scheduler on the development set, paired with the bar: S1-S4 per seed (a reading, not a result) | a JSON per run |
| 4 | `configs/scheduler_locks.yaml` | the scheduler lock's form (no entry yet) | |
| 4 | `scripts/evaluate_scheduler_v43.py` | the one-shot on the final (and stretch) set: the rules once, each locked seed once | a JSON per run |
| 4 | `scripts/scheduler_v43_report.py` | S1-S4 and the verdict per seed, from the one-shot outputs | a JSON |
| 1, 3, 4 | `scripts/plot_v43_model.py` | the write-up's figures 5.1 (each rule against svf per cell, from the baselines), 6.1 (learning curves against svf, from the runs' paired log), 7.1 (every cell, the binding unit: per cell and seed against its bar, the weakest cell marked), 7.2 (choices as svf; loads per tester) and 7.3 (the pooled reading, Table 7.2's unit), from the model's outputs (section 11; 2026-12-11: 5.1, 6.1, 7.3 and 7.1's unit) | `v43_fig{5_1,6_1,7_1,7_2,7_3}.png` and `.json` |
| 4 | `scripts/run_v43_cell.py`, `scripts/final_cell_v43.sh` | the physics shifts: the gap check's development shifts, then the 7 cells × 6 final shifts | `results/v4/v43_cell/{dev,final}/` |

Shared code: `scheduling/v43_eval.py` (the variants, the players, one play, the runs, the statistics and the judgement), `scheduling/v43_lock.py` (the scheduler lock's checks), `evaluation/v43_cell.py` (the physics cells and their final guard), `scheduling/rules.SvfWithout` (decision 4's "svf without one tester").

## 1. What every model run has in common

- **The scenario variants** (`v43_eval.VARIANTS`): `s45` (judged), `v43` at 5 % false fails (judged), `v43_ff02` and `v43_ff10` (reported); on the stretch set `s45`, `v43`, `v43_cv15` (tests CV 15 %), `v43_spread25` (testers ±25 %), all reported.
- **One play:** a set shift (its seed and length) on the cell's own Timing **unchanged** (no perturbation, no block; the stretch set's blocks only there), every player on the same shifts. Each player is built fresh per shift and seeded by it (rnd's draws, the look-ahead's futures), so results do not depend on order or parallel jobs.
- **The players:** 18 rules (`lw ect srt svf cyc rnd` × `imm bat`, `svf-{imm,bat}-no{A,B,C}`), `look8`, `look32`, `offline` (the searches: on the first 100 shifts of each length, judged scenarios only), and a trained policy (`policy:run:<dir>@final`, deterministic, through `control/cell_scheduler.load_policy` with its observation normalization; its choices compared with svf's at every decision).
- **Per-shift results kept** (judged/h, skipped retests, makespan, not tested) with a digest per block, for pairing.
- **Held-out seeds refused** before anything is played unless `held_out=True`, which only the one-shot passes, after its lock checks.
- **The judgement** (`v43_eval.judge`, plan 7.2): per-shift difference 100 (policy / bar − 1) %; S1: the t-interval's lower end above −0.5 % and the share of differing shifts worse not significantly above 55 % (one-sided exact binomial test at 2.5 %; 2026-12-19, replacing "not (more shifts worse and exact two-sided sign test p < 0.05)", which is still reported); S2: mean ≥ +0.5 % and the interval above 0; S3: skipped retests per shift ≤ the bar's + 0.05; win / tie / miss. Wilson 95 % on every share (shifts won among those that differ, shifts with a skip, choices svf would make). Computed **pooled** (every cell and length) and **per cell** (`every_cell`), and per length; the binding verdict, `hybrid` (2026-12-19): a miss if any cell fails S1 or S3, a win if none does and the pooled S2 and S3 hold (`v43_eval.units_of`).

## 2. The baseline runner: `scripts/v43_baselines.py`

```
uv run python scripts/v43_baselines.py --dry-run          # every check, the cost estimate
uv run python scripts/v43_baselines.py --jobs 4           # -> results/v4/v43_baselines/dev.json
```
Runs every player on the seven evaluation cells (default; `--cells` names others through the cell lock) under the four variants; the searches each on its subset of `configs/v43_baselines.yaml` (`search_subset`, shifts per length; look8 and offline 100, look32 25, decided by the user on 2026-12-11) under `s45` and `v43` (`--search-variants`; `--search-subset N` overrides all three). Writes the per-shift results, the set's digest, each Timing file's sha256 and **the bar** per variant and cell (the best of svf, lw, srt, ect, svf without A, B or C, `imm`, by mean judged/h; ties to svf). The dry run prints a CPU estimate; with every player and the 32-future look-ahead it is several CPU-hours (most of it the searches), so `--jobs` and, if wanted, a narrower `--players` per invocation (each to its own `--out`).

**Refuses:** `--set final` or `stretch`; PLACEHOLDER timing, `--timing-files` and `--limit` unless `--smoke`; a dirty tree (binding run); overwriting `dev.json` without `--force` (never after training has started); a smoke run to `dev.json`; cell names with `--smoke`; any cell the v4.2 cell lock does not list (with its reasons).

`--smoke --timing-files tests/data/placeholder_timing_a.json ... --limit 2 --out <elsewhere>`: the same code on the fixtures, labelled "SMOKE ... NOT a baseline".

## 3. The targets: `docs/v4_3_targets.md`

The skeleton, with the user's decisions (all of section 12, the three amendments, the four further decisions and the five build choices of 2026-12-10), the sets and digests, and every Timing-dependent number **TBD (after baselines on dev)**: the cells' Timing sha256, the baselines' table, the bar per cell and scenario, the model's prediction for C6. **One open question for the user** is marked there: the judged unit (section 5.3: pooled or every cell). Approval is recorded as a line `*Approved by the user on <YYYY-MM-DD>` (v4.2's form); `scripts/scheduler_round_check.py` refuses a round while any TBD or no such line is in the file.

## 4. Training: `scripts/train_scheduler_v43.sh`

```
bash scripts/train_scheduler_v43.sh --round r1 --dry-run   # every check; runs nothing
bash scripts/train_scheduler_v43.sh --round r1             # launches, detaches itself (setsid -f)
bash scripts/train_scheduler_v43.sh --smoke                # the whole chain on PLACEHOLDER timing
```
A round: seeds 0, 1, 2 side by side (n_envs 1, one core each, 60 s apart), each `scripts/train.py --config configs/cell_scheduler_ppo_<R>.yaml --seed S --name cell_scheduler_<R>_seed<S>`, then `scripts/evaluate_scheduler_dev.py` on its final checkpoint. Progress in `~/scratch/logs/v43_sched_train/chain.log`.

*Added 2026-12-22 (plan section 13, "round 2 replaced"):* the rounds are r1, r2b and r3 (r2 was voided and is refused; r3 is refused until its own dated entry). In r2b, each seed's training is followed by `scripts/average_scheduler_checkpoints.py` and two readings: the averaged policy's, which decides, then the final checkpoint's (`..._final.json`), descriptive. A crashed seed restarts from scratch with `--round <R> --resume-seed <S>`.

**Not armed:** refuses without `~/scratch/logs/v43_sched_train/GO_<R>` (written on the user's go). **Run once:** refuses if `<R>.started` or any of the round's run dirs exists. **Also refuses:** a dirty tree (src, configs, scripts, tests, docs, eval_sets); another scheduler training running; no `/usr/bin/time`; and every reason of `scripts/scheduler_round_check.py --round R --steps 5000000`: R not r1-r3; the round's PPO config missing, uncommitted or changed; not PPO or not task `cell_scheduler`; its steps not the launcher's `STEPS`; no `eval_paired_svf` >= 1 (Figure 6.1's input, decided by the user 2026-12-11: 10; also for the raw ablation's config); a warm start from anything but an earlier scheduler round; its env config uncommitted, with Timing files by path or `allow_placeholder`, or a cell list other than the seven evaluation cells followed by every leave-one-out cell `configs/v42_cells.yaml` defines (B3); the env not building (the cell lock); `docs/v4_3_targets.md` with a TBD or without its approval line; the baselines uncommitted, a smoke, incomplete, or on Timing files other than the cell lock's now.

The training mix of the evaluation and leave-one-out cells is `loo_weight` in the env configs (0.75, decided by the user on 2026-12-11; 1.0, the plan's, drew every cell equally). Throughput, the time estimate and the launch sequence: [v4_3_training_readiness.md](v4_3_training_readiness.md). Round 1's config is not written yet: it is `configs/cell_scheduler_ppo.yaml` reviewed and copied to `configs/cell_scheduler_ppo_r1.yaml` (B5: the prototype's settings), committed before it trains. **`--smoke`** trains 2,048 steps on `configs/cell_scheduler_ppo_launch_smoke.yaml` (env `configs/cell_scheduler_launch_smoke.yaml`, PLACEHOLDER fixtures) into `<logdir>/smoke_<time>/`, then the smoke baselines and the smoke dev reading; no marker, no tree check.

## 5. The dev evaluator: `scripts/evaluate_scheduler_dev.py`

```
uv run python scripts/evaluate_scheduler_dev.py runs/cell_scheduler_r1_seed0 \
    --baselines results/v4/v43_baselines/dev.json --out <json> --jobs 2
```
The policy (`--which final|best`) on every shift the baselines played, every cell and variant; paired with each cell's bar and with svf, lw, the best rule on these shifts and the searches; S1-S4 and the verdict pooled, per cell and per length. **Checks:** the baselines are the dev set's (digest), complete, binding unless `--smoke`; the cells' Timing files re-resolved (cell lock) with the baselines' sha256; svf and the bar re-played on the first `--spot` shifts of every cell and variant give the recorded judged/h exactly. **Refuses:** any other set (there is no set argument; the shifts come from the dev set by the baselines' index, checked against the held-out seeds); smoke and binding mixed; an existing output without `--force`; a run that is not a scheduler.

## 6. The scheduler lock: `configs/scheduler_locks.yaml`

No entry yet (`{}`). Its own file because every key of `configs/cell_locks.yaml` is a motion slot (`--learned S` runs every skill locked for seed S). The entry's form (in the file): `run` (with `{seed}`, `@final`), `doc`, `task` (`cell_scheduler`), `observation_schema`, `seeds` 0-2 (sha256[:16] of the final model and normalization, as `cell_locks.yaml`), `timings` (the seven evaluation cells' cell-lock sha256), `training_timings` (the loo cells', training only; `{}` if none), `baselines` (file and sha256: the bar), `sets` (the final and stretch digests), `judged_unit` (`hybrid`, the binding unit since 2026-12-19; `pooled` and `every_cell` refused). `scheduling/v43_lock.entry_problems` checks the form.

## 7. The one-shot: `scripts/evaluate_scheduler_v43.py` and `scripts/scheduler_v43_report.py`

```
uv run python scripts/evaluate_scheduler_v43.py --set final --one-shot --rules --out results/v4/v43_final/rules_final.json --jobs 4
uv run python scripts/evaluate_scheduler_v43.py --set final --one-shot --policy-seed 0 --out results/v4/v43_final/seed0_final.json --jobs 4
   (seeds 1, 2 the same)
uv run python scripts/scheduler_v43_report.py --rules results/v4/v43_final/rules_final.json \
    --policy seed0=results/v4/v43_final/seed0_final.json seed1=... seed2=... --out results/v4/v43_final/report.json
```
The file names are fixed (`docs/v4_3_targets.md` section 10, item 3): the run-once check looks only at the file named in the command.

The rules run once per set (all 18; on the final set also the searches on the 200-shift subset); each locked seed runs once. The report pairs them: per seed and judged scenario S1, S2, S3 and the verdict, pooled and per cell, the binding one the lock's `judged_unit`; S4 (svf, lw, the best rule picked on the final set, the look-aheads, the offline best, per cell and length, choices svf would make, invalid choices, decisions per shift, utilisation, robot waiting; S-v43 at 2 % and 10 %). On the stretch set (`--set stretch`; the rules only, no searches) every number is reported with no bar, each variant read against its base scenario's development bar.

**Refuses** (every reason at once, before any held-out seed is asked for): `--set dev`; no `--one-shot`; no scheduler lock, or a malformed one; the set's file digest not the committed one or the lock's; the cells not the lock's seven, a Timing sha256 not the lock's, or PLACEHOLDER; the lock's baselines missing, changed (sha256), a smoke, incomplete or on other Timing files; a policy not the lock's run for its seed, or whose final model or normalization sha256, task or observation schema is not the lock's; a dirty tree; an existing output (never overwritten). The report refuses runs on different sets, digests, cells, locks or variants, or not the one-shot's.

## 8. The physics shifts: `scripts/run_v43_cell.py` and `scripts/final_cell_v43.sh`

```
bash -l scripts/final_cell_v43.sh --phase dev --dry-run     # then without --dry-run
bash -l scripts/final_cell_v43.sh --phase final --dry-run   # then without --dry-run
```
**The cells** (`evaluation/v43_cell.py`): `fair` (svf), `v42_seed0-2` (svf, C6's baseline), `allrl_seed0-2` (the v4.2 cell of seed S with `scheduler="policy"`: the scheduler lock's run of seed S, its believed visit times the v4.2 cell's own cell-lock Timing). **The dev phase:** `allrl_seed0-2` on seeds 100-101 (6 shifts: the wiring and gap check, decision 13). **The final phase:** the 7 cells × seeds 3001-3006, 30 modules (42 shifts), once. At most 3 shifts at once, memory-aware, as v4.2's launcher; logs in `~/scratch/logs/v43_cell_{dev,final}/`.

**The final guard** (`run_v43_cell.py --final-shift`, every cell checked before anything runs): every v4.2 guard, unchanged (`v42_cell.final_problems`: every skill some cell learns locked for every seed, the cell binding, every learned slot its lock of the cell's seed by sha256, the cell's visit times the cell lock's); seeds 3001-3006 together, 30 modules; the cell's scheduler (svf, or policy for all-RL); for all-RL, the scheduler lock well formed, the run its seed's (path and sha256 of the final checkpoint, task, observation schema), the lock's `timings` and `training_timings` the cell lock's sha256 now; a clean tree; the visit times committed; no `--candidates`, `--scheduler-run`, `--visit-times`, `--force`, `--max-time`; a new result. The launcher adds: a dirty tree; existing results of the phase (unless `--resume-after-crash`); MuJoCo unable to render with EGL; for the final phase, every `allrl` development result present; for the dev phase, any non-binding cell. **Development shifts** (without `--final-shift`): seeds 100-119 only (never 1-99, 1001-1006, 2001-2006 or 3001-3006); `--scheduler-run` and `--candidates` allowed for wiring checks, marked NON-BINDING. `scripts/run_v42_cell.py` and its guard are untouched (it runs svf only).

Scored by `scripts/v43_physics_report.py` (C1, C2, C3, C6) and summarised by `scripts/v43_decision_log.py` (the gap check's inputs and choices): section 11.

## 9. Exactly what is needed from the v4.2 cell lock

1. **`configs/v42_cells.yaml` `cell_lock.visit_times`**, an entry `{file, sha256}` (sha256[:16]) per cell, each file a committed `scheduling.timing.Timing` JSON fitted for that cell from binding development shifts (`observed.source.cell` the cell's name, `observed.source.binding: true`; not PLACEHOLDER), as `evaluation/v42_cell.visit_times_problems` checks:
   - **evaluation and training:** `fair`, `v42_seed0`, `v42_seed1`, `v42_seed2`, `v41style_seed0`, `v41style_seed1`, `v41style_seed2`;
   - **training only (B3):** `loo_pick_seed0-2`, `loo_unload_seed0-2`, `loo_place_seed0-2`. If the unload stays scripted (amendment 2) and the v4.2 cell drops `loo_unload`, its three names are removed from `configs/cell_scheduler_v1.yaml` and `cell_scheduler_raw_v1.yaml` in an explicit commit (`tests/test_v43_training_cells.py` and the round check both fail until the configs match `configs/v42_cells.yaml`).
2. **`configs/cell_locks.yaml`** entries for every skill a v4.2 cell learns (pick, insertion, door, place, and the unload if locked), seeds 0-2, with their run directories present under `runs/` (the physics shifts only).
3. **`configs/v42_cells.yaml` `cells`** as the v4.2 cell lock leaves them (the `v42` cell's learned list; the loo cells it defines).

Nothing else from v4.2 is read. The baselines and the targets' numbers need (1); training needs (1) and the approved targets; the one-shot needs (1) and the scheduler lock; the physics shifts need (1), (2), (3) and the scheduler lock.

## 10. Tests

`nice -n 19`, serial, `MUJOCO_GL=egl`:

| File | Tests | What they show |
|---|---|---|
| `tests/test_v43_eval.py` | 36 | the verdict rule of 2026-12-19: S1's 55 % sign margin at its boundary (2,262 of 4,000 worse passes, 2,263 misses) and the binding unit, hybrid (a level scheduler ties; one cell at −1 % misses whatever the pool; one cell over the skip allowance misses; uneven gains win pooled; no win below the pooled +0.5 %); svf without a tester never serves it (both loads), makes svf's visit at every decision where svf picks another tester (checked per decision: on the fixtures svf serves all three testers, so a whole-shift comparison compared nothing; 2026-12-11), serves its tester only when no other has work (a blocked tester, the stretch set's case), and each of its six names builds its rule; every rule and both searches play a dev shift under every variant; the variants (5 % judged, 2 % and 10 %, the stretch settings); held-out seeds refused before anything is played; runs deterministic and the same with 1 or 2 jobs; cells from the cell lock only, PLACEHOLDER only with smoke; Wilson and the exact sign test; the verdicts (win, tie, miss by the margin, by the sign test, by skipped retests); the bar (ties to svf, every candidate needed); pooled and per-cell judgement, per length, S4 on a search's subset; the lock's form and its timing and baselines checks |
| `tests/test_v43_tools.py` | 13 | **the launcher's smoke chain** (2,048 PPO steps, smoke baselines, smoke dev reading, on PLACEHOLDER timing); a round not armed, run once, at most three; the round checks (every reason at once, in a test repository); the baselines' refusals (final, stretch, placeholders, limits, the binding path, no cell lock, a dirty tree) and their smoke dry run with the six svf-without players (nothing played); the dev evaluator's refusals (smoke mixing, a non-dev baseline, baselines that do not reproduce, an existing output); the one-shot's refusals (dev, no --one-shot, no lock; against a test lock: no cell lock, overwriting, the policy's sha256, run, seed, the set digest); the report's pairing and verdicts (on dev shifts dressed as one-shot outputs) and its refusals; the raw ablation's launcher (dry runs only) and its checks (2026-12-11); a round's and the ablation's config refused without `eval_paired_svf` >= 1 (2026-12-11) |
| `tests/test_v43_cell_guard.py` | 7 | the seven cells and the seeds; the final guard is v4.2's plus v4.3's (a test's own cell lock and lock table: passes, then each failure named); the scheduler lock check (run, sha256, the cell lock's timings, training timings); the runner's dry runs (the final shifts refused today; the development shifts' refusals; an all-RL development dry run passes, NON-BINDING); the launcher refuses both phases today |
| `tests/test_v43_report_tools.py` | 16 | the physics scorer's bars read from `v4_3_targets.md` (not hard-coded), no verdict on a skeleton or on development shifts, the verdicts and C6's margin as the file says, C6 compared on the unrounded change (2026-12-19); its refusals (every final check by name on development shifts; hidden truths, a missing decision log, a summary that does not reproduce, a wrong scheduler, commits, MUJOCO_GL, v4.2's final seeds, final seeds with `--dev`, the v4.2 cell, conditions, duplicates); the model's prediction (30-module shifts, pairing, digest); figure 7.1 equal to the report's per-cell judgement (the binding unit, hybrid; the weakest cell) and 7.3 to its pooled pairing, 7.2's choices and loads, and their refusals (a lock not hybrid, PLACEHOLDER without --smoke, --smoke under docs/); figure 5.1 equal to the smoke baselines' own summary, and its refusals; the decision log (each logged state rebuilds the observation's six expected visit times exactly; counts, choices, ranges, durations; a reused range) and its refusals; the per-tester loads; the feature names. Physics fixtures: `tests/data/v43_physics/` (below) |
| `tests/test_v43_training_ready.py` | 25 | the two config settings (`loo_weight` 0.75, the search subsets look32 25) at the user's decided values (2026-12-11), no pending marker left; the weighted draw; the preflight against fixture cell locks (the unload scripted, with and without the explicit edit), an unreadable training config a problem and the default configs from this repository for a v4.2 tree (aca23e4); the throughput probe's refusals ([v4_3_training_readiness.md](v4_3_training_readiness.md)); under either outcome of the unload, the tree's own outcome checked in every file (2026-12-11) |
| `tests/test_v43_paired_svf.py` | 4 | the paired-with-svf validation log (`TrainConfig.eval_paired_svf`): two 512-step runs on the PLACEHOLDER fixtures, with and without it, equal bit for bit (checkpoints, best and final models, `evaluations.npz`); what it logs reproduced from the checkpoint of the same step; the scheduler tasks only; figure 6.1 from it, and its refusals (a run without the log, PLACEHOLDER without --smoke) |
| `tests/test_v43_training_cells.py` | 3 | the training configs list the evaluation cells and every loo cell `v42_cells.yaml` defines; building needs every loo cell's cell-lock entry |

## 11. The report tools (phase 4; written before any result)

```
uv run python scripts/v43_physics_report.py results/v4/v43_cell/final --json <j> --md <m> \
    --model-rules results/v4/v43_final/rules_final.json --model-policy seed0=<json> seed1=... seed2=...
uv run python scripts/plot_v43_model.py --rules results/v4/v43_final/rules_final.json \
    --policy seed0=<json> seed1=<json> seed2=<json> --out-dir docs/figures      # 7.1-7.3
uv run python scripts/plot_v43_model.py --baselines results/v4/v43_baselines/dev.json --out-dir docs/figures   # 5.1
uv run python scripts/plot_v43_model.py --runs runs/cell_scheduler_r1_seed{0,1,2} --out-dir docs/figures     # 6.1
uv run python scripts/v43_decision_log.py results/v4/v43_cell/final --files ... (one seed's all-RL
    result per invocation with --range-player policy; or --range-json) --model-policy seedS=<json>
```

**`scripts/v43_physics_report.py`** (the write-up's tables 9.1-9.3): C1 (the all-RL cell's pooled judged/h against the fair cell's, each seed; shifts above), C2 (modules not tested), C3 (v4.2's quality block per cell, scripts/v42_cell_report.quality, plus the all-RL cells' decisions), C6 (the all-RL cell against the v4.2 cell under svf, beside the model's prediction: the one-shot's paired S-45 difference against svf on cell v42_seedS, 30-module shifts). **The bars are read from `docs/v4_3_targets.md` section 5.4** (C1 "higher", C2 "no more than", C6's "more than **X %** below"); **a verdict only for final shifts and only once that file is approved and holds no TBD**; until then the numbers are reported with no verdict; an approved file whose bars cannot be read is refused. **Refuses** (exit 1, nothing written) on any mismatch: commits, a dirty tree, MUJOCO_GL, a cell's v4.2 cell or scheduler, repeated seeds, hidden truths, conditions, a pooled rate that does not reproduce, an all-RL shift without its decision log, v4.2's final seeds; for final shifts also --final-shift, seeds 3001-3006, 30 modules, binding, each learned slot its seed's lock, the cell lock's visit times, and the scheduler lock (the result's lock is today's, the run's sha256 the lock's). `--dev` reads development shifts only (it refuses 3001-3006) and never gives a verdict.

**`scripts/plot_v43_model.py`** (figures 5.1, 6.1, 7.1-7.3; one figure group per invocation). 5.1 from `dev.json` (refused until it exists, or if not the dev set's, incomplete, or not the seven cells). 6.1 from each run's `eval/paired_svf.json(l)` (refused for a run trained without `eval_paired_svf`). 7.1 is the binding unit (`hybrid`, 2026-12-19: no cell worse, the win pooled): per cell and seed against its own bar, the report's per-cell verdicts, the weakest cell boxed, each seed's pooled mean; a lock not `hybrid` is refused. 7.3 is the pooled reading (Table 7.2). PLACEHOLDER timing or a smoke baseline only with `--smoke`, never under `docs/`. Figures 7.1-7.3 are paired as `scripts/scheduler_v43_report.py` pairs (its `pairing_problems`), the set digest the committed one, never the stretch set; 7.2's loads come from `scheduling/v43_eval.Loads` (every play now records `loads_A-C`, the visits that load a module per tester: measures only, the per-shift digests unchanged). Each figure's numbers are written beside it as JSON.

**`scripts/v43_decision_log.py`** (table 9.4): per seed, the decisions (per shift, invalid, waited), the share whose tester svf would choose (Wilson) beside the model's (`--model-policy`), each observation feature's physics range against the training range (the training env's own shifts, `--env-config`, played by the seed's scheduler run or svf; `observation.feature_names`), and per tester the observed time from one decision to the next against the believed Timing's expected visit for the same logged state. The same integrity checks as the physics report; also refuses a non-all-RL result, a visit-times file not the one run (sha256), a range of other features.

**Fixtures** (`tests/data/v43_physics/`, by `probes/v43_physics_fixture.sh`): `scripts/run_v43_cell.py`'s own output for `fair`, `v42_seed0` and `allrl_seed0` on development seeds 100-101, 2 modules a shift, NON-BINDING (`--candidates`, the PLACEHOLDER visit times, the throughput probe's PLACEHOLDER-trained scheduler). Their numbers mean nothing: e.g. the fixture's all-RL cell is −28 % against svf and its visits run at 0.57 of the PLACEHOLDER Timing's expectation (a v4.1 fit in the faster v4.2 cell).

