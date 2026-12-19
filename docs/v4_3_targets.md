# v4.3 targets, set before any v4.3 training

*SKELETON, drafted 2026-12-10 on branch `v43-eval`, NOT YET FOR APPROVAL. Its structure is [v4_3_plan.md](v4_3_plan.md) section 7 with the user's decisions (sections 12-13). Every number that depends on the cells' Timing files is left as a placeholder marked **(after baselines on dev)**: the baselines run only once the v4.2 cell lock exists (`scripts/v43_baselines.py`, [v4_3_tooling.md](v4_3_tooling.md)). When they are in, the placeholders are filled (the judged unit is already settled: every cell, section 5.3, decided by the user on 2026-12-11), and this file goes to the user; the approval is recorded as a first line in v4.2's form ("Approved by the user on <date>"), and only then can a training round launch (`scripts/scheduler_round_check.py` refuses the file while any placeholder is left or without the approval line, and `scripts/v43_physics_report.py` gives no verdict then; both look for the placeholders' marker word anywhere in the file, so this header names none).*

v4.3 makes the last rule in the test cell learned: **which tester the robot serves next, and what it loads there** ([v4_3_plan.md](v4_3_plan.md) section 4). With the v4.2 skills, every decision and every motion of the robot in the cell is then learned **except the presentation and the unload** (both scripted: amendment 1; amendment 2 with v4.2's outcome S, the unload not locked; noted 2026-12-19).

The project's usual rules hold:
- These targets are committed before the work they measure.
- The model's sets are drawn and committed with digests before any training (section 2), and training never sees them.
- 3 training seeds, each judged separately; **at most 3 development rounds per seed**, fixed here, not raised later.
- Pure PPO: no demonstrations, no cloning, no initialisation from a rule.
- 95 % Wilson intervals on every share; exact paired tests (the sign test on the shifts that differ); 95 % t-intervals of the mean paired difference.
- The fair baselines run on the same shifts, paired shift by shift (common random numbers in the model).
- Every result is reported as it comes, misses and ties included.

## 0. The short version

- **What the learned scheduler must do (decision 2):** be **as good as the best rule** an integrator would write (the bar, decision 4: chosen per cell on the development set before training), within **0.5 %** of judged modules per hour (S1); a win (S2) is a bonus. A tie is reported as a tie.
- **Where it is judged precisely:** the cell model, on 2,000 paired shifts per length per judged scenario (S-45; S-v43 at 5 % false fails).
- **Where it is checked:** the physics cell (the v4.2 cell, 45 s tests) on fresh shifts 3001-3006, as the gap check (C6, 3 %) beside the all-RL cell's comparison with the scripted cell (C1, C2), which the learned skills carry.
- **Honest expectation (plan section 8):** a tie in S-45, a tie or a small win (or a real risk of a miss) in S-v43, no measurable difference from svf in physics.

## 1. Decisions already made (user, 2026-12-10 and 2026-12-11)

| # | Decision | Where |
|---|---|---|
| 1 | Shape A (the honest tie); B gated by decision 3; C out of scope | plan §12, §13 |
| 2 | The scheduler's target is a pre-registered tie (S1), a win only if S2 | plan §12 |
| 3 | The v4.3 tester change (families, 60-240 s tests, false fails, a 2-place retest buffer) judged in the model only (S-v43); built into physics only if the scheduler beats svf there by at least +1 %, interval above 0, every seed | plan §12 |
| 4 | The bar: the best of svf (the cell's locked visit times), lw, srt, ect and svf without one given tester, on the model's development set, per cell, before training | plan §12 |
| 5 | The expected visit times in the observation; a raw-observation ablation, one seed, no bar | plan §12 |
| 6 | Plain PPO with the env's fallback for invalid actions | plan §12 |
| 7 | Training shifts of 20-60 modules; judged at 30 and 40; 120 in the stretch set | plan §12 |
| 8 | One scheduler per training seed for every cell, trained across the cell lock's Timing files, perturbed ±10 % per shift, a tester blocked part way in some shifts | plan §12 |
| 9 | The margins: S1 non-inferiority −0.5 %, S2 win +0.5 % (interval above 0), on 2,000 paired shifts | plan §12 |
| 10 | The physics gap check: the all-RL cell against the v4.2 cell (svf); a gap is found if a seed's pooled throughput is more than 3 % below svf's | plan §12 |
| 11 | Physics shifts: fresh seeds 3001-3006 (30 modules, once), 7 cells, 42 shifts; development shifts from 100-119 | plan §12 |
| 12 | The video from a v4.3 development seed, training seed 0 | plan §12 |
| 13 | At most 3 rounds per seed on the model's development set; the 2 physics development shifts per seed are a wiring and gap check, a change after them counts as a round | plan §12 |
| A1 | The claim and the video say the presentation is scripted | plan §13, amendment 1 |
| A2 | v4.3 does not wait on the unload: if not locked, it runs scripted and the claim names both scripted motions | plan §13, amendment 2 |
| A3 | Picking out-of-pose modules is future work, outside v4.3 | plan §13, amendment 3 |
| F1 | **Set sizes:** development 500 shifts per length (30, 40); final 2,000 per length; stretch 200 shifts of 120 modules | plan §13, further decision 1 |
| F2 | **Timing randomisation and blocked testers are for training only:** the development and final sets run each cell's real timing unchanged with no blocked tester; the stretch set adds some blocked-tester shifts, reported with no bar | plan §13, further decision 2 |
| F3 | The share of training shifts with a blocked tester: 0.2 | plan §13, further decision 3 |
| F4 | **S-v43's false-fail rate is judged at 5 %;** 2 % and 10 % reported beside it, with no bar | plan §13, further decision 4 |
| B1 | The stretch set's blocked share: 0.2, as training's | plan §13, five build choices, 1 |
| B2 | S-v43's false-fail rate in training: uniform in 2-10 % per shift (judged at 5 %; 2 % and 10 % reported) | plan §13, five build choices, 2 |
| B3 | **The leave-one-out cells' fits join the training cells, for training only;** evaluation stays on the planned cells (fair, v42 per seed, v41style per seed); a loo cell the v4.2 cell does not define is removed from the training config explicitly | plan §13, five build choices, 3 |
| B4 | The timing perturbation's groups: one per tester, the drives, the fetches, the sorts | plan §13, five build choices, 4 |
| B5 | Round 1 keeps the feasibility prototype's PPO settings | plan §13, five build choices, 5 |
| U1 | The training mix: each leave-one-out cell drawn with weight 0.75 against an evaluation cell's (`loo_weight`) | plan §13, 2026-12-11, 1 |
| U2 | The costly baselines' subsets: the 32-future look-ahead on 25 shifts per length (50), the offline best and the 8-future look-ahead on 100 (200) | plan §13, 2026-12-11, 2 |
| U3 | The decision log's training range: the committed defaults (each seed's own scheduler, 300 training shifts, the training env config) | plan §13, 2026-12-11, 3 |
| U4 | **The binding judged unit: every cell;** pooled reported | plan §13, 2026-12-11, 4; section 5.3 |
| U5 | The validation paired with svf (Figure 6.1's input): `eval_paired_svf` 10 shifts per judged length in both PPO templates, logging only | plan §13, 2026-12-11, 5 |
| U6 | The raw-observation ablation runs against the locked round (`scripts/train_scheduler_raw_v43.sh --round <the lock's round>`), not round 1 by default | [v4_3_training_readiness.md](v4_3_training_readiness.md) section 6; plan §13, 2026-12-19 records, 2 |
| U7 | The strict two-job cap: at most two heavy PolyPanda jobs at once on the machine, of any release, every v4.3 launcher starting its jobs through the one shared slot | plan §13, 2026-12-19 records, 3 |
| U8 | The tilt after a failed insertion: two descriptive readings of the physics shifts, bins fixed, no bar, never in C1-C6 | plan §13, 2026-12-19 (the tilt note) |

## 2. The sets (drawn and committed before any training)

A model set is shift seeds and lengths only, independent of the Timing files ([v4_3_progress.md](v4_3_progress.md) section 1); the cell, the scenario and the false-fail rate are applied when it is run, the same for every policy.

| Set | File | Shifts | Seeds | Blocked | Digest | Use |
|---|---|---|---|---|---|---|
| development | `eval_sets/scheduler_dev_v1.json` | 500 × 30 modules, 500 × 40 | 2,100,000-2,100,499; 2,110,000-2,110,499 | none | `2d2b43967615` | the baselines, the bar, the rounds |
| final (held out) | `eval_sets/scheduler_final_v1.json` | 2,000 × 30, 2,000 × 40 | 2,200,000-2,201,999; 2,210,000-2,211,999 | none | `f994d06b39d1` | once, after the scheduler lock (S1-S4) |
| stretch (held out) | `eval_sets/scheduler_stretch_v1.json` | 200 × 120 | 2,300,000-2,300,199 | 39 of 200 | `ca9e64dde066` | once, after the lock; reported, no bar |

Training draws from 1,000,000-1,999,999 and validates on 2,000,000-2,099,999. **Physics:** final shifts 3001-3006 (30 modules, once); development shifts 100-119, the gap check's 100-101 per seed. Never v4.1's 1001-1006, v4.2's 2001-2006 or v4.2's development seeds 1-99.

**Scenarios run on the development and final sets:** S-45 (`s45`: 45 s tests, no retests; judged), S-v43 at 5 % false fails (`v43`; judged), S-v43 at 2 % and 10 % (`v43_ff02`, `v43_ff10`; reported). **On the stretch set:** S-45, S-v43, and the headroom check's sensitivity settings, tests with CV 15 % (`v43_cv15`) and testers ±25 % (`v43_spread25`), every one reported with no bar.

**The evaluation cells:** `fair`, `v42_seed0-2`, `v41style_seed0-2` (decision 8; B3: the leave-one-out cells are trained on, never evaluated), each with its Timing from the v4.2 cell lock.

| Cell | Timing file (cell lock) | sha256 |
|---|---|---|
| fair | TBD (the v4.2 cell lock) | TBD |
| v42_seed0, v42_seed1, v42_seed2 | TBD (the v4.2 cell lock) | TBD |
| v41style_seed0, v41style_seed1, v41style_seed2 | TBD (the v4.2 cell lock) | TBD |

## 3. The fair baselines (plan section 6), on the development set

Measured by `scripts/v43_baselines.py` on the development set, every cell, every scenario, before any training; the per-shift results committed in `results/v4/v43_baselines/dev.json` (its sha256: TBD).

| Baseline | Role | fair | v42 (seeds 0-2) | v41style (seeds 0-2) |
|---|---|---|---|---|
| svf-imm (each cell's visit times), judged modules/h, S-45 / S-v43 | always reported; the v4.2 cells' scheduler | TBD (after baselines on dev) | TBD (after baselines on dev) | TBD (after baselines on dev) |
| lw-imm (v4.1's rule) vs svf | reported: the naive rule | TBD (after baselines on dev) | TBD (after baselines on dev) | TBD (after baselines on dev) |
| srt, ect, cyc, rnd (imm, bat) vs svf | reported: the rule family; rnd the floor | TBD (after baselines on dev) | TBD (after baselines on dev) | TBD (after baselines on dev) |
| svf without A, B or C (imm, bat) vs svf | decision 4's candidates (imm) | TBD (after baselines on dev) | TBD (after baselines on dev) | TBD (after baselines on dev) |
| online look-ahead, 8 futures (200-shift subset) and 32 futures (50-shift subset, U2), vs svf | reported: the strongest online baseline | TBD (after baselines on dev) | TBD (after baselines on dev) | TBD (after baselines on dev) |
| offline best vs svf (200-shift subset) | the upper bound, not a baseline to beat | TBD (after baselines on dev) | TBD (after baselines on dev) | TBD (after baselines on dev) |

S-v43 at 2 % and 10 %: TBD (after baselines on dev), reported the same way.

## 4. The bar (decision 4)

Per cell and judged scenario: the candidate (svf-imm, lw-imm, srt-imm, ect-imm, svf-imm without A, B or C) with the highest mean judged modules per hour on the development set (ties to svf), fixed here before training; S-v43's at 5 %.

| Cell | S-45 bar | S-v43 bar (5 %) |
|---|---|---|
| fair | TBD (after baselines on dev) | TBD (after baselines on dev) |
| v42_seed0 | TBD (after baselines on dev) | TBD (after baselines on dev) |
| v42_seed1 | TBD (after baselines on dev) | TBD (after baselines on dev) |
| v42_seed2 | TBD (after baselines on dev) | TBD (after baselines on dev) |
| v41style_seed0 | TBD (after baselines on dev) | TBD (after baselines on dev) |
| v41style_seed1 | TBD (after baselines on dev) | TBD (after baselines on dev) |
| v41style_seed2 | TBD (after baselines on dev) | TBD (after baselines on dev) |

## 5. How each training seed is judged

### 5.1 In the model (plan 7.2), on the final set, paired shift by shift with the bar

Per seed and judged scenario (S-45; S-v43 at 5 %). The per-shift difference is 100 (policy / bar − 1) % in judged modules per hour, each shift against its own cell's bar.

| # | Check | Bar |
|---|---|---|
| S1 | **Throughput, non-inferiority** | the mean paired difference's 95 % t-interval's lower end above **−0.5 %** (decision 9), **and** not significantly more shifts worse than better (exact two-sided sign test on the shifts that differ: more worse and p < 0.05 misses); the share of differing shifts won reported with its Wilson interval |
| S2 | **Throughput, win** (the bonus) | the mean at least **+0.5 %**, its 95 % interval wholly above 0 (decision 9) |
| S3 | **Quality** | skipped retests per shift no more than the bar's **+ 0.05**; the share of shifts with a skip (Wilson); escapes and false rejects reported |
| S4 | reported, no bar | against svf exactly as v4.2 runs it, lw, the best rule picked on the final set, the 8-future look-ahead and the offline best (200-shift subset) and the 32-future look-ahead (50-shift subset, U2); per cell and per length; tester utilisation, robot waiting, decisions per shift, the share of choices svf would make (Wilson), invalid choices; S-v43 at 2 % and 10 %; the stretch set |

**Verdict per seed and judged scenario:** **win** (S1, S2 and S3), **tie** (S1 and S3, no S2), **miss** (S1 or S3 fails).

### 5.2 What the development set's readings are

The same checks on the development set (`scripts/evaluate_scheduler_dev.py`) after each round: development readings that steer the rounds, never a result.

### 5.3 The judged unit: every cell (decided by the user, 2026-12-11)

The plan judges "per seed and judged scenario", with the bar per cell, but does not say whether the cells (and the two lengths) are pooled. Both readings are always computed and reported:
- **pooled:** each judged scenario over every evaluation cell and both lengths together, each (cell, shift) a paired unit against its own cell's bar (7 × 4,000 = 28,000 paired shifts per scenario);
- **every_cell:** the verdict's checks in each cell separately (4,000 paired shifts each); the seed's verdict the weakest cell's.

**Binding: every_cell** (decided by the user on 2026-12-11, U4): each seed's verdict per judged scenario is its weakest cell's; pooled is computed and reported beside it (the write-up's Table 7.2). Recorded in the scheduler lock's `judged_unit` (`every_cell`; `scheduling/v43_lock` refuses another value). The options weighed and their costs: [v4_3_training_readiness.md](v4_3_training_readiness.md) section 3 (d).

### 5.4 In physics (the all-RL cell), per training seed, pooled over the final shifts

| # | Check | Bar |
|---|---|---|
| C1 | Throughput, the all-RL cell against the fair scripted cell (svf) | higher, pooled, each seed separately |
| C2 | Modules not tested | no more than the scripted cell's, pooled |
| C3 | Quality (reported) | escapes, false rejects, sort correctness, force watches, failures by stage, robot time per job, tester utilisation, lead time |
| C6 | **The scheduler in physics (the gap check):** the all-RL cell against the v4.2 cell (svf) | reported beside the model's prediction (the final set's S-45 paired difference against svf on the seed's own v4.2 cell `v42_seedS`, 30-module shifts, read after the scheduler lock by `scripts/v43_physics_report.py --model-rules --model-policy`); **a gap is found** if a seed's pooled throughput is more than **3 %** below svf's (decision 10); the decision log's range check (each observation feature, and the observed visit durations against the Timing's means) and the share of choices svf would make, against the model's |

## 6. Training rules

- Pure PPO (stable-baselines3) through `scripts/train.py`; the environment `environments/cell_scheduler.py` (task `cell_scheduler`; the raw ablation `cell_scheduler_raw`, one seed, no bar).
- **The training cells (decision 8, B3):** the seven evaluation cells and every leave-one-out cell the v4.2 cell defines (`loo_pick`, `loo_unload`, `loo_place` per seed), each by its cell-lock Timing; the env refuses to build until the cell lock lists every one (sha256 and source checked).
  *Noted 2026-12-12: v4.2 is outcome S (the unload stays scripted, D6), so the v4.2 cell defines no `loo_unload`, and `loo_unload_seed0-2` have left both training configs (cf10002). The training cells are the seven evaluation cells plus `loo_pick` and `loo_place` per seed: 13 cells, the judged seven drawn at 60.9 % of shifts at `loo_weight` 0.75 ([v4_3_progress.md](v4_3_progress.md) section 8).*
- **Training only (F2, F3, B2, B4):** robot times ×U(0.9, 1.1) per group per shift; a tester blocked part way in 0.2 of shifts; S-v43's false-fail rate uniform in 2-10 %; shifts of 20-60 modules; both scenarios.
- Round 1's config (`configs/cell_scheduler_ppo_r1.yaml`): the prototype's PPO settings (B5), 5 M decisions per seed, committed before it trains. Its steps: 5,000,000 (the launchers' `STEPS`; `scripts/scheduler_round_check.py` refuses another `total_timesteps`). The policy used for a seed: the final checkpoint of its last round; binding evaluation deterministic.
- At most 3 rounds per seed (r1-r3); a change after the physics development shifts counts as a round (decision 13).
  *Noted 2026-12-19 (review; nothing changed): as the launcher and the lock's form stand, a round trains all three seeds (`scripts/train_scheduler_v43.sh`, `SEEDS="0 1 2"`) and the scheduler lock names one round for all three (`run: runs/cell_scheduler_r<R>_seed{seed}@final`), so the rounds are r1-r3 of every seed together; one seed cannot lock an earlier round than the others.*

## 7. The scheduler lock

Written once, after the rounds, in `configs/scheduler_locks.yaml` (the form is there): the locked run per seed with the sha256 of its final checkpoint's model and normalization; the seven evaluation cells' Timing sha256 and the training-only cells'; the baselines file (the bar) and its sha256; the held-out sets' digests; the judged unit (section 5.3). The model's final and stretch sets, the physics development shifts and the physics final shifts each refuse to run without it, or on any mismatch.

## 8. Not targets

- The stretch set (reported, no bar), S-v43 at 2 % and 10 %, the raw-observation ablation, the scheduler in the fair scripted cell (not run, decision 11).
- The offline best: an upper bound, not a baseline to beat.
- The tilt readings (U8; plan §13, the note of 2026-12-19): descriptive only, beside C3.
- The video (phase 5).

## 9. Order

1. The v4.2 cell lock (its Timing files, its skills' locks).
2. The baselines on the development set; this file's placeholders filled (the judged unit was chosen on 2026-12-11: every cell); **the user's approval**.
3. Round 1's config committed; the round launched (`scripts/train_scheduler_v43.sh`, armed by the user's go); rounds 2-3 if needed.
4. The scheduler lock; the model's final set (and stretch) once; the physics development shifts (100-101 per seed); the physics final shifts once; the report.
