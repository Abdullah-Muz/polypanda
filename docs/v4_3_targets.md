# v4.3 targets, set before any v4.3 training

*Approved by the user on 2026-12-22 (the user's standing approval of Claude's recommendation to approve as filled; every number recomputed independently first), as filled from the development baselines (`results/v4/v43_baselines/dev.json`, sha256 `7e47e432521ad87f`: the Timing files of section 2, the baselines of section 3 and the bar of section 4), before any v4.3 training and before the final and stretch sets are opened. Binding from this commit: every change after it is written in openly, with its reason and what it costs, as in [v4_2_targets.md](v4_2_targets.md).*

*Drafted 2026-12-10 on branch `v43-eval` as a skeleton; its placeholders filled on 2026-12-22 from the development baselines (`results/v4/v43_baselines/dev.json`, run on 2026-12-20 at `c2ba8ed`), with no rule, margin or decision changed; FOR APPROVAL. Its structure is [v4_3_plan.md](v4_3_plan.md) section 7 with the user's decisions (sections 12-13). Every number that depends on the cells' Timing files is left as a placeholder marked **(after baselines on dev)**: the baselines run only once the v4.2 cell lock exists (`scripts/v43_baselines.py`, [v4_3_tooling.md](v4_3_tooling.md)). When they are in, the placeholders are filled (the judged unit is already settled: no cell worse, the win pooled, section 5.3, decided by the user on 2026-12-19, superseding every cell of 2026-12-11), and this file goes to the user; the approval is recorded as a first line in v4.2's form ("Approved by the user on <date>"), and only then can a training round launch (`scripts/scheduler_round_check.py` refuses the file while any placeholder is left or without the approval line, and `scripts/v43_physics_report.py` gives no verdict then; both look for the placeholders' marker word anywhere in the file, so this header names none).*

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

- **What the learned scheduler must do (decision 2):** be **as good as the best rule** an integrator would write (the bar, decision 4: chosen per cell on the development set before training), within **0.5 %** of judged modules per hour (S1) **in every cell**; a win (S2) is a bonus, **judged pooled** over the cells (section 5.3, the rule of 2026-12-19). A tie is reported as a tie.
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
| U4 | **The binding judged unit: every cell;** pooled reported. *Superseded on 2026-12-19 by U9 (decided by the user)* | plan §13, 2026-12-11, 4; section 5.3 |
| U5 | The validation paired with svf (Figure 6.1's input): `eval_paired_svf` 10 shifts per judged length in both PPO templates, logging only | plan §13, 2026-12-11, 5 |
| U6 | The raw-observation ablation runs against the locked round (`scripts/train_scheduler_raw_v43.sh --round <the lock's round>`), not round 1 by default | [v4_3_training_readiness.md](v4_3_training_readiness.md) section 6; plan §13, 2026-12-19 records, 2 |
| U7 | The strict two-job cap: at most two heavy PolyPanda jobs at once on the machine, of any release, every v4.3 launcher starting its jobs through the one shared slot | plan §13, 2026-12-19 records, 3 |
| U8 | The tilt after a failed insertion: two descriptive readings of the physics shifts, bins fixed, no bar, never in C1-C6 | plan §13, 2026-12-19 (the tilt note) |
| U9 | **The verdict rule (option (e), 2026-12-19, before any v4.3 data and before approval; supersedes U4, adds to decision 9):** S1's sign clause against a **55 %** margin (one-sided exact binomial test at 2.5 %); the binding unit **no cell worse, the win pooled** (`hybrid`): a miss if any cell fails S1 or S3, a win if none does and the pooled S2 and S3 hold; every cell and the pooled reading reported | plan §13, 2026-12-19 (the verdict rule); sections 5.1, 5.3 |
| U10 | C6 compared on the unrounded change; its false-flag rate stated in its row (2026-12-19) | plan §13, 2026-12-19 (the verdict rule); section 5.4 |
| U11 | **Decision 3's gate (decided by the user on 2026-12-19, before any v4.3 data):** the same hybrid rule, **against svf-imm** in every cell (not the bar), in S-v43 at 5 %, **on the final set**, with decision 3's **+1 %** as S2's margin: a miss if any cell fails S1 or S3 against svf; met if none does and the pooled mean against svf is at least +1 % with its interval above 0 (and the pooled S3 holds); the gate met only if every training seed meets it | plan §13, 2026-12-19 (the gate, the rounds, the raw ablation and the video's shift), 1; section 5.1 |
| U12 | **Rounds (decided by the user on 2026-12-19):** a round 2 or 3 only if the previous round misses on the model's development set (read as: at least one seed's binding verdict a miss in S-45 or S-v43, from its three binding readings; ties and wins end the rounds); the lock takes the **last round run**, not the best | plan §13, 2026-12-19 (the gate, …), 2; section 6 |
| U13 | **The raw ablation (decided by the user on 2026-12-19; adds to U6):** R must be the scheduler lock's round (the round check refuses another, or no lock); the same 5 M steps **from scratch** even if the locked round was warm-started; the budget difference disclosed beside its reading | plan §13, 2026-12-19 (the gate, …), 3 |
| U14 | **The video's development shift: seed 100** (decided by the user on 2026-12-19), with training seed 0 (decision 12) | plan §13, 2026-12-19 (the gate, …), 4 |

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
| fair | `results/v4/v42_cell/visit_times/fair.json` | `23c3feefc5c8f76e` |
| v42_seed0 | `results/v4/v42_cell/visit_times/v42_seed0.json` | `e919369801fbbbd7` |
| v42_seed1 | `results/v4/v42_cell/visit_times/v42_seed1.json` | `40703f612fc16197` |
| v42_seed2 | `results/v4/v42_cell/visit_times/v42_seed2.json` | `d5dcb990bc89efd6` |
| v41style_seed0 | `results/v4/v42_cell/visit_times/v41style_seed0.json` | `9975f7e252c8741b` |
| v41style_seed1 | `results/v4/v42_cell/visit_times/v41style_seed1.json` | `a92b96f79f27a5b4` |
| v41style_seed2 | `results/v4/v42_cell/visit_times/v41style_seed2.json` | `9f89e62a5b5cc0e4` |

The v4.2 cell lock is `27b1b08` (`configs/v42_cells.yaml` `cell_lock.visit_times`); each sha256 is the lock's, its first 16 hex digits, and `dev.json` ran on exactly these files.

**The drives each fit lacks, estimated at load** (recorded in the loaded Timing's `estimated`; the tray drives by the rail distance as in docs/v4_2_cell.md section 18; the drives between two testers by the rule of 2026-12-20, plan §13, every one by (a), the fitted reverse drive):
- `fair`: none
- `v42_seed0`: drive tray->TA = drive tray->TC - 0.9 m of rail; drive tray->TB = drive tray->TC - 0.45 m of rail
- `v42_seed1`: none
- `v42_seed2`: none
- `v41style_seed0`: drive tray->TA = drive tray->TC - 0.9 m of rail; drive tray->TB = drive tray->TC - 0.45 m of rail; v4.3 drive TB->TA = 1.6 s: drive TA->TB (the rail drive is symmetric) [reverse]
- `v41style_seed1`: drive tray->TC = drive tray->TB + 0.45 m of rail; v4.3 drive TA->TC = 2.35 s: drive TC->TA (the rail drive is symmetric) [reverse]; v4.3 drive TB->TA = 1.6 s: drive TA->TB (the rail drive is symmetric) [reverse]
- `v41style_seed2`: none
- the training-only cells: `loo_pick_seed0`: drive tray->TA = drive tray->TB - 0.45 m of rail, drive tray->TC = drive tray->TB + 0.45 m of rail, v4.3 drive TB->TA = 1.6 s: drive TA->TB (the rail drive is symmetric) [reverse]; `loo_pick_seed1`: drive tray->TC = drive tray->TB + 0.45 m of rail, v4.3 drive TA->TC = 2.35 s: drive TC->TA (the rail drive is symmetric) [reverse], v4.3 drive TB->TA = 1.6 s: drive TA->TB (the rail drive is symmetric) [reverse]; `loo_pick_seed2`: none; `loo_place_seed0`: none; `loo_place_seed1`: none; `loo_place_seed2`: none

## 3. The fair baselines (plan section 6), on the development set

Measured by `scripts/v43_baselines.py` on the development set, every cell, every scenario, before any training; the per-shift results committed in `results/v4/v43_baselines/dev.json` (its sha256: `7e47e432521ad87f5744e37ab8598028eb10855c8cda9d5b6181a2f4eec9fc2f`). It ran on 2026-12-20 at `c2ba8ed` (`v43-train-ready`, clean) on `scheduler_dev_v1` (digest `2d2b43967615`): 1,000 shifts per cell (500 of 30 modules, 500 of 40), every rule on every shift; the look-aheads and the offline best on the first 100 (look8, offline) or 25 (look32) shifts per length, in S-45 and S-v43 at 5 % only (U2).

Each entry: S-45 / S-v43 at 5 %. svf-imm in judged modules per hour; every other player as its mean paired difference against svf-imm in % (100 (player / svf − 1) per shift, on the player's shifts). For v42 and v41style the three seeds in order (0, 1, 2), or the range over the seeds (and over imm and bat where both are named). Every value with its 95 % interval, and every scenario, in Appendix A.

| Baseline | Role | fair | v42 (seeds 0-2) | v41style (seeds 0-2) |
|---|---|---|---|---|
| svf-imm (each cell's visit times), judged modules/h, S-45 / S-v43 | always reported; the v4.2 cells' scheduler | 55.03 / 38.10 | 71.22, 67.57, 71.17 / 42.10, 40.78, 42.02 | 66.63, 70.10, 66.89 / 41.10, 41.93, 40.56 |
| lw-imm (v4.1's rule) vs svf | reported: the naive rule | −3.60 / −1.11 | −5.79, −5.65, −6.29 / −0.47, −0.80, −0.58 | −5.58, −6.62, −7.04 / −0.59, −0.57, −0.77 |
| srt, ect, cyc, rnd (imm, bat) vs svf | reported: the rule family; rnd the floor | S-45: srt −3.60; ect −5.14; cyc −3.60; rnd −19.52 / S-v43: srt −0.58 (imm), +0.14 (bat); ect −1.35 (imm), −0.69 (bat); cyc −9.09 (imm), −8.43 (bat); rnd −37.44 (imm), −37.11 (bat) | S-45: srt −6.29 to −5.65; ect −7.89 to −5.51; cyc −6.29 to −5.65; rnd −25.54 to −24.17 / S-v43: srt −0.24 to −0.21 (imm), +0.56 to +0.66 (bat); ect −0.78 to −0.62 (imm), +0.01 to +0.17 (bat); cyc −11.03 to −10.47 (imm), −10.16 to −9.67 (bat); rnd −38.77 to −38.36 (imm), −38.30 to −37.92 (bat) | S-45: srt −7.04 to −5.58; ect −10.14 to −0.81; cyc −7.04 to −5.58; rnd −25.22 to −23.85 / S-v43: srt −0.39 to −0.16 (imm), +0.40 to +0.61 (bat); ect −1.05 to −0.54 (imm), −0.23 to +0.32 (bat); cyc −10.34 to −10.03 (imm), −9.53 to −9.19 (bat); rnd −38.74 to −38.45 (imm), −38.34 to −37.96 (bat) |
| svf without A, B or C (imm, bat) vs svf | decision 4's candidates (imm) | S-45: noA +2.64; noB +0.66; noC −11.39 / S-v43: noA −24.92 (imm), −25.06 (bat); noB −25.11 (imm), −25.23 (bat); noC −28.83 (imm), −28.85 (bat) | S-45: noA −5.42 to +0.36; noB −6.29 to +0.99; noC −13.69 to −10.75 / S-v43: noA −28.01 to −26.15 (imm), −27.99 to −26.19 (bat); noB −27.62 to −26.36 (imm), −27.62 to −26.38 (bat); noC −29.99 to −28.61 (imm), −30.00 to −28.58 (bat) | S-45: noA −6.72 to +0.14; noB −6.19 to +1.38; noC −14.12 to −12.54 / S-v43: noA −27.78 to −26.70 (imm), −27.73 to −26.53 (bat); noB −27.87 to −25.56 (imm), −27.83 to −25.47 (bat); noC −29.67 to −29.61 (imm), −29.69 to −29.54 (bat) |
| online look-ahead, 8 futures (200-shift subset) and 32 futures (50-shift subset, U2), vs svf | reported: the strongest online baseline | look8 +1.69 / −0.01; look32 +2.03 / +0.53 | look8 −0.48, −2.58, −0.85 / −0.28, −0.46, −0.20; look32 +0.04, −1.64, −0.02 / +0.58, +0.26, +0.31 | look8 −1.22, +0.01, +0.42 / −0.64, −0.20, −0.30; look32 −0.15, −0.00, +0.44 / +0.10, +0.33, +0.29 |
| offline best vs svf (200-shift subset) | the upper bound, not a baseline to beat | +2.68 / +4.01 | +2.41, +2.71, +1.46 / +4.65, +5.25, +4.36 | +1.86, +0.11, +1.01 / +4.65, +4.33, +4.27 |

S-v43 at 2 % and 10 % (reported, no bar): at 2 %, svf-imm 39.05-43.13 judged/h over the seven cells, svf-bat +0.16 to +0.43 % and srt-bat −0.34 to +0.25 % against it, and the best of decision 4's candidates svf-imm in every cell; at 10 %, svf-imm 36.53-40.35 judged/h over the seven cells, svf-bat +1.40 to +1.57 % and srt-bat +0.81 to +1.39 % against it, and the best of decision 4's candidates svf-imm in every cell. Every value in Appendix A.

## 4. The bar (decision 4)

Per cell and judged scenario: the candidate (svf-imm, lw-imm, srt-imm, ect-imm, svf-imm without A, B or C) with the highest mean judged modules per hour on the development set (ties to svf), fixed here before training; S-v43's at 5 %.

| Cell | S-45 bar | S-v43 bar (5 %) |
|---|---|---|
| fair | svf-imm-noA (56.477/h; svf-imm 55.031/h, +2.64 %) | svf-imm (38.095/h) |
| v42_seed0 | svf-imm-noB (71.895/h; svf-imm 71.215/h, +0.99 %) | svf-imm (42.097/h) |
| v42_seed1 | svf-imm-noA (67.750/h; svf-imm 67.567/h, +0.36 %) | svf-imm (40.781/h) |
| v42_seed2 | svf-imm-noB (71.499/h; svf-imm 71.173/h, +0.49 %) | svf-imm (42.024/h) |
| v41style_seed0 | svf-imm-noA (66.688/h; svf-imm 66.625/h, +0.14 %) | svf-imm (41.097/h) |
| v41style_seed1 | svf-imm (70.099/h) | svf-imm (41.931/h) |
| v41style_seed2 | svf-imm-noB (67.810/h; svf-imm 66.889/h, +1.38 %) | svf-imm (40.563/h) |

Read from `dev.json`'s `bar` (`scheduling/v43_eval.choose_bar`), every pick checked by hand against the candidates' means. On the development set the bars skip no retest in S-45 and 0.002-0.008 retests per shift in S-v43, so S3's allowance (the bar's skips on the final set + 0.05) is about 0.05 per shift in S-45 and 0.05-0.06 in S-v43. S1's sign clause on 1,000 differing development shifts of one cell misses at 582 or more worse.

## 5. How each training seed is judged

### 5.1 In the model (plan 7.2), on the final set, paired shift by shift with the bar

Per seed and judged scenario (S-45; S-v43 at 5 %). The per-shift difference is 100 (policy / bar − 1) % in judged modules per hour, each shift against its own cell's bar.

| # | Check | Bar |
|---|---|---|
| S1 | **Throughput, non-inferiority** | the mean paired difference's 95 % t-interval's lower end above **−0.5 %** (decision 9), **and** the share of the differing shifts that are worse not significantly above **55 %** (one-sided exact binomial test at 2.5 % on the shifts that differ; with 4,000 differing shifts, 2,263 or more worse misses; U9, 2026-12-19); the exact two-sided sign test and the share of differing shifts won reported, the share with its Wilson interval |
| S2 | **Throughput, win** (the bonus) | the mean at least **+0.5 %**, its 95 % interval wholly above 0 (decision 9) |
| S3 | **Quality** | skipped retests per shift no more than the bar's **+ 0.05**; the share of shifts with a skip (Wilson); escapes and false rejects reported |
| S4 | reported, no bar | against svf exactly as v4.2 runs it, lw, the best rule picked on the final set, the 8-future look-ahead and the offline best (200-shift subset) and the 32-future look-ahead (50-shift subset, U2); per cell and per length; tester utilisation, robot waiting, decisions per shift, the share of choices svf would make (Wilson), invalid choices; S-v43 at 2 % and 10 %; the stretch set |

*Decided 2026-12-19 (U11, by the user before any v4.3 data): decision 3's gate* is read from the same final-set outputs: per seed, the hybrid rule with **svf-imm** in place of the bar in every cell, in S-v43 at 5 %, S2's margin **+1 %** (S1's and S3's as above); met only if all three seeds meet it; reported by `scripts/scheduler_v43_report.py` beside the verdicts; not judged on the development or stretch set.

**Verdict per seed and judged scenario** (the binding unit, section 5.3): **win** (S1 and S3 in every cell, and S2 and S3 pooled over the cells), **tie** (S1 and S3 in every cell, no pooled S2), **miss** (S1 or S3 fails in any cell). Each cell's own S1-S3 and verdict, and the pooled S1-S3 and verdict, are reported beside it.

*Noted 2026-12-19 (U9, decided by the user before any v4.3 data and before this file's approval):* as first written, S1's sign clause was "not significantly more shifts worse than better (exact two-sided sign test on the shifts that differ: more worse and p < 0.05 misses)" and the verdict was the same checks in each cell, the seed's verdict its weakest cell's (a win only if every cell won). That sign clause had no margin: with 4,000 differing shifts a cell missed once 51.6 % of them were worse, so a scheduler exactly level with every bar showed at least one false miss among the 6 verdicts about 56 % of the time (48-64 %), and a win in every cell came about 5 % of the time (0.8-12 %) even at a true +0.5 % in every cell, never with uneven gains. With the 55 % margin and the win pooled, a level scheduler is falsely missed under 0.2 % of the time over the 6 verdicts, a cell beyond −0.5 % is still caught over 99.9 % of the time, even when gains elsewhere hide it, and the win holds about half the time at exactly +0.5 % on average, over 99.9 % at +0.6 % (plan §13, 2026-12-19, the verdict rule).

### 5.2 What the development set's readings are

The same checks on the development set (`scripts/evaluate_scheduler_dev.py`) after each round: development readings that steer the rounds, never a result.

### 5.3 The judged unit: no cell worse, the win pooled (decided by the user, 2026-12-19; every cell decided 2026-12-11, superseded)

The plan judges "per seed and judged scenario", with the bar per cell, but does not say whether the cells (and the two lengths) are pooled. Every reading is always computed and reported:
- **pooled:** each judged scenario over every evaluation cell and both lengths together, each (cell, shift) a paired unit against its own cell's bar (7 × 4,000 = 28,000 paired shifts per scenario);
- **every_cell:** the verdict's checks in each cell separately (4,000 paired shifts each); the seed's verdict the weakest cell's (a win only if every cell wins);
- **hybrid** (added 2026-12-19): S1 and S3 in each cell separately, S2 and S3 pooled; a miss if any cell fails S1 or S3, a win if none does and the pooled S2 and S3 hold, otherwise a tie. The pooled S1 (with the 55 % margin) is reported and is not part of this verdict: in a test on 28,000 units it would bring back the point test the margin removes.

**Binding: every_cell** (decided by the user on 2026-12-11, U4): each seed's verdict per judged scenario is its weakest cell's; pooled is computed and reported beside it (the write-up's Table 7.2). Recorded in the scheduler lock's `judged_unit` (`every_cell`; `scheduling/v43_lock` refuses another value). The options weighed and their costs: [v4_3_training_readiness.md](v4_3_training_readiness.md) section 3 (d).

*2026-12-19, decided by the user before any v4.3 data and before this file's approval (U9; plan §13, the verdict rule), superseding the paragraph above, which is kept as the record:* **Binding: hybrid, no cell worse and the win pooled** (option (e) of the verdict-rule analysis, `v4_3_verdict_rule_options.md`): in every cell and every seed the learned scheduler may be no worse than the cell's bar by more than 0.5 % and may not lose clearly more shifts than it wins (S1 with the 55 % margin, section 5.1), and its skipped retests stay within the allowance (S3); a win is S2 and S3 pooled over the seven cells. Every cell's own S1-S3 and verdict, the every-cell verdict and the pooled verdict are reported beside it (Table 7.2). Recorded in the scheduler lock's `judged_unit` (`hybrid`; `scheduling/v43_lock` refuses another value; `v43_eval.JUDGED_UNIT`). The analysis's rates (base setting; the range over its correlation and spread settings in brackets): a scheduler exactly level with every bar is falsely missed in at least one of the 6 verdicts under 0.2 % of the time (every cell as first written: 56 %, 48-64 %); one cell at −1 % behind six at +0.5 % is caught over 99.9 % of the time (pooled alone passes it every time); the win holds about 50 % of the time at exactly +0.5 % on average, over 99.9 % at +0.6 % and with uneven gains (the fair cell +1.5 %, six at +0.4 %), where every cell as first written gave 0 %.

### 5.4 In physics (the all-RL cell), per training seed, pooled over the final shifts

| # | Check | Bar |
|---|---|---|
| C1 | Throughput, the all-RL cell against the fair scripted cell (svf) | higher, pooled, each seed separately |
| C2 | Modules not tested | no more than the scripted cell's, pooled |
| C3 | Quality (reported) | escapes, false rejects, sort correctness, force watches, failures by stage, robot time per job, tester utilisation, lead time |
| C6 | **The scheduler in physics (the gap check):** the all-RL cell against the v4.2 cell (svf) | reported beside the model's prediction (the final set's S-45 paired difference against svf on the seed's own v4.2 cell `v42_seedS`, 30-module shifts, read after the scheduler lock by `scripts/v43_physics_report.py --model-rules --model-policy`); **a gap is found** if a seed's pooled throughput is more than **3 %** below svf's (decision 10), compared on the unrounded change; *its false-flag rate (noted 2026-12-19, U10):* with 6 shifts per arm, a seed exactly level with svf shows a gap about 4-19 % of the time (per-shift spread 3 % to 5.9 %; 12-47 % for any of the 3 seeds), and a true gap of 3 % is found half the time (80 % only at about 4.5-5.9 %), so C6 is a flag, reported and diagnosed; the decision log's range check (each observation feature, and the observed visit durations against the Timing's means) and the share of choices svf would make, against the model's |

## 6. Training rules

- Pure PPO (stable-baselines3) through `scripts/train.py`; the environment `environments/cell_scheduler.py` (task `cell_scheduler`; the raw ablation `cell_scheduler_raw`, one seed, no bar).
- **The training cells (decision 8, B3):** the seven evaluation cells and every leave-one-out cell the v4.2 cell defines (`loo_pick`, `loo_unload`, `loo_place` per seed), each by its cell-lock Timing; the env refuses to build until the cell lock lists every one (sha256 and source checked).
  *Noted 2026-12-12: v4.2 is outcome S (the unload stays scripted, D6), so the v4.2 cell defines no `loo_unload`, and `loo_unload_seed0-2` have left both training configs (cf10002). The training cells are the seven evaluation cells plus `loo_pick` and `loo_place` per seed: 13 cells, the judged seven drawn at 60.9 % of shifts at `loo_weight` 0.75 ([v4_3_progress.md](v4_3_progress.md) section 8).*
- **Training only (F2, F3, B2, B4):** robot times ×U(0.9, 1.1) per group per shift; a tester blocked part way in 0.2 of shifts; S-v43's false-fail rate uniform in 2-10 %; shifts of 20-60 modules; both scenarios.
- Round 1's config (`configs/cell_scheduler_ppo_r1.yaml`): the prototype's PPO settings (B5), 5 M decisions per seed, committed before it trains. Its steps: 5,000,000 (the launchers' `STEPS`; `scripts/scheduler_round_check.py` refuses another `total_timesteps`). The policy used for a seed: the final checkpoint of its last round; binding evaluation deterministic.
- At most 3 rounds per seed (r1-r3); a change after the physics development shifts counts as a round (decision 13).
  *Noted 2026-12-19 (review; nothing changed): as the launcher and the lock's form stand, a round trains all three seeds (`scripts/train_scheduler_v43.sh`, `SEEDS="0 1 2"`) and the scheduler lock names one round for all three (`run: runs/cell_scheduler_r<R>_seed{seed}@final`), so the rounds are r1-r3 of every seed together; one seed cannot lock an earlier round than the others.*
  *Decided 2026-12-19 (U12, by the user before any v4.3 data):* a round 2 or 3 is run only if the round before it missed on the development set (`scripts/scheduler_round_check.py` reads that round's three development readings and refuses otherwise), and the lock takes the last round run, not the best (`scheduling/v43_lock.last_round_problems`, checked by the one-shot and the physics guard).
  *Decided 2026-12-22 (by the user, **after** round 1's development readings; no target, bar, margin or set changes):* the pre-registered round 2 was voided without a reading and replaced by round 2b. It starts from each seed's round-1 final checkpoint, and its learning rate falls from 3e-4 to 1e-6. For round 2b, the policy used for a seed is the **averaged** one (the equal-weight mean of its run's checkpoints at 2.5-5 M steps), not the final checkpoint, here and in section 7. [v4_3_plan.md](v4_3_plan.md) section 13, "2026-12-22: round 2 replaced".

## 7. The scheduler lock

Written once, after the rounds, in `configs/scheduler_locks.yaml` (the form is there): the locked run per seed with the sha256 of its final checkpoint's model and normalization; the seven evaluation cells' Timing sha256 and the training-only cells'; the baselines file (the bar) and its sha256; the held-out sets' digests; the judged unit (section 5.3). The model's final and stretch sets, the physics development shifts and the physics final shifts each refuse to run without it, or on any mismatch.

#### The scheduler lock (2026-12-23, approved by the user)

- **Locked:** `runs/cell_scheduler_r2b_seed{0,1,2}@averaged`, the last round run (U12), in `configs/scheduler_locks.yaml`. Judged unit: hybrid.
- **What was known:** the development readings of rounds 1 and 2b. Round 2b ties the bar in S-v43 for all three seeds and misses in S-45 for all three ([v4_3_round2b_readings.md](v4_3_round2b_readings.md)). A third round was allowed and is not used ([v4_3_plan.md](v4_3_plan.md) section 13).
- **What was not known:** anything from the final set, the stretch set or v4.3's physics final shifts. None has been run.

## 8. Not targets

- The stretch set (reported, no bar), S-v43 at 2 % and 10 %, the raw-observation ablation, the scheduler in the fair scripted cell (not run, decision 11).
- The offline best: an upper bound, not a baseline to beat.
- The tilt readings (U8; plan §13, the note of 2026-12-19): descriptive only, beside C3.
- The video (phase 5).

## 9. Order

1. The v4.2 cell lock (its Timing files, its skills' locks).
2. The baselines on the development set; this file's placeholders filled (the judged unit was chosen on 2026-12-11, every cell, and revised by the user on 2026-12-19 before any v4.3 data: no cell worse, the win pooled, U9); **the user's approval**.
3. Round 1's config committed; the round launched (`scripts/train_scheduler_v43.sh`, armed by the user's go); rounds 2-3 if needed.
4. The scheduler lock; the model's final set (and stretch) once; the physics development shifts (100-101 per seed); the physics final shifts once; the report.

*Noted 2026-12-23: item 4's order is replaced by section 10, item 4.*

## 10. Rules for the final tests (2026-12-23)

*Decided by the user on 2026-12-23, after this file's approval and before the scheduler lock. No target, bar, margin, set or seed changes.*

**What was known.** Round 1 had missed for all three seeds in both judged scenarios. A diagnosis on development data had read averages of its checkpoints. Its pre-registered successor, round 2, had been voided without a reading after the machine ran out of memory, and then replaced by round 2b (plan section 13). Round 2b was training, and it had no development reading yet. The final and stretch sets had not been opened, and no full v4.3 physics shift had run: only non-binding test fixtures, two modules a shift, on development seeds 100-101 ([v4_3_tooling.md](v4_3_tooling.md)). The crash rule follows the one decided for v4.4 on 2026-12-22.

1. **Crashes.** A crash is a job that ended without its whole output file. A job is one model run (the rules, or one seed) or one physics cell.
   - A crashed job may be rerun once, alone, with the same command at the same commit, if nobody has seen that job's partial results. Results of jobs that had already finished do not prevent this.
   - Before the rerun, its log and any cut-off output are kept, renamed with the ending `.crashed1`.
   - The job, time, commit and cause are written down before the rerun. They are committed here once that phase's runs end, because a commit during a phase stops the tools.
   - After a second crash, or if the code must change first, nothing is rerun until the user decides.
   - A launcher that stops between jobs has not crashed. It may be resumed at the same commit.
2. **Hangs.** A job that a person stops counts as crashed only if one of its workers had died, or none had used CPU for 30 minutes. The evidence is written down. After any other manual stop, the user decides.
3. **What counts.** Only these outputs are the final tests, each the first complete one:
   - `results/v4/v43_final/`: `rules_final.json` and `seed0_final.json` to `seed2_final.json`;
   - `results/v4/v43_stretch/`: the same four names ending in `_stretch.json` (reported, no bar);
   - `results/v4/v43_cell/final/`: one file for each of the seven cells, seeds 3001-3006.

   These sets are run nowhere else. If one ever is, that is reported with the results.
4. **Order.** The scheduler lock; the physics development shifts (seeds 100-101); the model's final set; the stretch set, once all four final outputs are complete; the physics final shifts; the report. This is the order decided on 2026-12-19 ([v4_3_plan.md](v4_3_plan.md) section 13), with the stretch set placed. It replaces section 9 item 4, which still had the older order when this file was approved on 2026-12-22. No tool enforces all of it, so it is checked by hand.
5. **README.** v4.3's results table goes in `docs/v4_3_summary.md`. The README keeps one row, which states the verdict, including a miss, and links there. This replaces the 2026-12-19 decision to give each seed's verdict in the README.

## Appendix A. The development baselines in full

As `scripts/v43_after_lock.py table` printed them from `dev.json` (2026-12-20); a reading, not a decision. In S-45 every test lasts 45 s, so several rules make the same choices (lw, srt and cyc; imm and bat, with no retests). Each `bar` row is section 4's.

### A.1 S-45 (judged): svf judged/h, every other player paired against svf (mean % [95 % CI], n shifts for the searches' subsets)

| Player | fair | v42_seed0 | v42_seed1 | v42_seed2 | v41style_seed0 | v41style_seed1 | v41style_seed2 |
|---|---|---|---|---|---|---|---|
| svf-imm | 55.031/h, skipped 0.000 | 71.215/h, skipped 0.000 | 67.567/h, skipped 0.000 | 71.173/h, skipped 0.000 | 66.625/h, skipped 0.000 | 70.099/h, skipped 0.000 | 66.889/h, skipped 0.000 |
| lw-imm | -3.60 % [-3.64, -3.56] | -5.79 % [-5.93, -5.64] | -5.65 % [-5.85, -5.46] | -6.29 % [-6.40, -6.19] | -5.58 % [-5.72, -5.43] | -6.62 % [-6.71, -6.53] | -7.04 % [-7.13, -6.95] |
| srt-imm | -3.60 % [-3.64, -3.56] | -5.79 % [-5.93, -5.64] | -5.65 % [-5.85, -5.46] | -6.29 % [-6.40, -6.19] | -5.58 % [-5.72, -5.43] | -6.62 % [-6.71, -6.53] | -7.04 % [-7.13, -6.95] |
| ect-imm | -5.14 % [-5.18, -5.11] | -7.89 % [-8.03, -7.74] | -5.51 % [-5.70, -5.33] | -7.57 % [-7.68, -7.47] | -0.81 % [-0.89, -0.74] | -0.87 % [-0.91, -0.82] | -10.14 % [-10.24, -10.05] |
| svf-imm-noA | +2.64 % [+2.58, +2.69] | -4.86 % [-5.04, -4.68] | +0.36 % [+0.10, +0.62] | -5.42 % [-5.54, -5.29] | +0.14 % [-0.04, +0.32] | -0.14 % [-0.18, -0.11] | -6.72 % [-6.83, -6.61] |
| svf-imm-noB | +0.66 % [+0.62, +0.71] | +0.99 % [+0.83, +1.14] | -6.29 % [-6.53, -6.05] | +0.49 % [+0.35, +0.63] | -3.05 % [-3.25, -2.85] | -6.19 % [-6.30, -6.08] | +1.38 % [+1.33, +1.43] |
| svf-imm-noC | -11.39 % [-11.44, -11.34] | -13.33 % [-13.46, -13.19] | -10.75 % [-10.93, -10.58] | -13.69 % [-13.76, -13.61] | -12.54 % [-12.68, -12.40] | -12.86 % [-12.96, -12.77] | -14.12 % [-14.22, -14.03] |
| lw-bat | -3.60 % [-3.64, -3.56] | -5.79 % [-5.93, -5.64] | -5.65 % [-5.85, -5.46] | -6.29 % [-6.40, -6.19] | -5.58 % [-5.72, -5.43] | -6.62 % [-6.71, -6.53] | -7.04 % [-7.13, -6.95] |
| ect-bat | -5.14 % [-5.18, -5.11] | -7.89 % [-8.03, -7.74] | -5.51 % [-5.70, -5.33] | -7.57 % [-7.68, -7.47] | -0.81 % [-0.89, -0.74] | -0.87 % [-0.91, -0.82] | -10.14 % [-10.24, -10.05] |
| srt-bat | -3.60 % [-3.64, -3.56] | -5.79 % [-5.93, -5.64] | -5.65 % [-5.85, -5.46] | -6.29 % [-6.40, -6.19] | -5.58 % [-5.72, -5.43] | -6.62 % [-6.71, -6.53] | -7.04 % [-7.13, -6.95] |
| svf-bat | +0.00 % [+0.00, +0.00] | +0.00 % [+0.00, +0.00] | +0.00 % [+0.00, +0.00] | +0.00 % [+0.00, +0.00] | +0.00 % [+0.00, +0.00] | +0.00 % [+0.00, +0.00] | +0.00 % [+0.00, +0.00] |
| cyc-imm | -3.60 % [-3.64, -3.56] | -5.79 % [-5.93, -5.64] | -5.65 % [-5.85, -5.46] | -6.29 % [-6.40, -6.19] | -5.58 % [-5.72, -5.43] | -6.62 % [-6.71, -6.53] | -7.04 % [-7.13, -6.95] |
| cyc-bat | -3.60 % [-3.64, -3.56] | -5.79 % [-5.93, -5.64] | -5.65 % [-5.85, -5.46] | -6.29 % [-6.40, -6.19] | -5.58 % [-5.72, -5.43] | -6.62 % [-6.71, -6.53] | -7.04 % [-7.13, -6.95] |
| rnd-imm | -19.52 % [-19.74, -19.30] | -25.15 % [-25.41, -24.90] | -24.17 % [-24.44, -23.91] | -25.54 % [-25.79, -25.29] | -23.85 % [-24.10, -23.59] | -25.22 % [-25.46, -24.98] | -25.06 % [-25.30, -24.83] |
| rnd-bat | -19.52 % [-19.74, -19.30] | -25.15 % [-25.41, -24.90] | -24.17 % [-24.44, -23.91] | -25.54 % [-25.79, -25.29] | -23.85 % [-24.10, -23.59] | -25.22 % [-25.46, -24.98] | -25.06 % [-25.30, -24.83] |
| svf-bat-noA | +2.64 % [+2.58, +2.69] | -4.86 % [-5.04, -4.68] | +0.36 % [+0.10, +0.62] | -5.42 % [-5.54, -5.29] | +0.14 % [-0.04, +0.32] | -0.14 % [-0.18, -0.11] | -6.72 % [-6.83, -6.61] |
| svf-bat-noB | +0.66 % [+0.62, +0.71] | +0.99 % [+0.83, +1.14] | -6.29 % [-6.53, -6.05] | +0.49 % [+0.35, +0.63] | -3.05 % [-3.25, -2.85] | -6.19 % [-6.30, -6.08] | +1.38 % [+1.33, +1.43] |
| svf-bat-noC | -11.39 % [-11.44, -11.34] | -13.33 % [-13.46, -13.19] | -10.75 % [-10.93, -10.58] | -13.69 % [-13.76, -13.61] | -12.54 % [-12.68, -12.40] | -12.86 % [-12.96, -12.77] | -14.12 % [-14.22, -14.03] |
| look8 | +1.69 % [+1.59, +1.79], n 200 | -0.48 % [-0.78, -0.19], n 200 | -2.58 % [-3.00, -2.16], n 200 | -0.85 % [-1.06, -0.65], n 200 | -1.22 % [-1.45, -0.98], n 200 | +0.01 % [-0.03, +0.06], n 200 | +0.42 % [+0.32, +0.51], n 200 |
| look32 | +2.03 % [+1.84, +2.22], n 50 | +0.04 % [-0.65, +0.72], n 50 | -1.64 % [-2.56, -0.72], n 50 | -0.02 % [-0.22, +0.17], n 50 | -0.15 % [-0.35, +0.05], n 50 | -0.00 % [-0.01, +0.01], n 50 | +0.44 % [+0.29, +0.59], n 50 |
| offline | +2.68 % [+2.60, +2.77], n 200 | +2.41 % [+2.20, +2.62], n 200 | +2.71 % [+2.35, +3.07], n 200 | +1.46 % [+1.29, +1.63], n 200 | +1.86 % [+1.62, +2.10], n 200 | +0.11 % [+0.07, +0.16], n 200 | +1.01 % [+0.92, +1.10], n 200 |
| **bar** | svf-imm-noA | svf-imm-noB | svf-imm-noA | svf-imm-noB | svf-imm-noA | svf-imm | svf-imm-noB |

### A.2 S-v43 at 5 % (judged): svf judged/h, every other player paired against svf (mean % [95 % CI], n shifts for the searches' subsets)

| Player | fair | v42_seed0 | v42_seed1 | v42_seed2 | v41style_seed0 | v41style_seed1 | v41style_seed2 |
|---|---|---|---|---|---|---|---|
| svf-imm | 38.095/h, skipped 0.002 | 42.097/h, skipped 0.005 | 40.781/h, skipped 0.004 | 42.024/h, skipped 0.008 | 41.097/h, skipped 0.004 | 41.931/h, skipped 0.003 | 40.563/h, skipped 0.004 |
| lw-imm | -1.11 % [-1.21, -1.00] | -0.47 % [-0.60, -0.34] | -0.80 % [-0.94, -0.65] | -0.58 % [-0.71, -0.46] | -0.59 % [-0.72, -0.46] | -0.57 % [-0.67, -0.46] | -0.77 % [-0.90, -0.65] |
| srt-imm | -0.58 % [-0.69, -0.48] | -0.21 % [-0.33, -0.09] | -0.24 % [-0.38, -0.11] | -0.24 % [-0.36, -0.13] | -0.26 % [-0.39, -0.14] | -0.16 % [-0.27, -0.05] | -0.39 % [-0.50, -0.27] |
| ect-imm | -1.35 % [-1.46, -1.24] | -0.62 % [-0.76, -0.49] | -0.66 % [-0.80, -0.52] | -0.78 % [-0.91, -0.66] | -0.57 % [-0.70, -0.45] | -0.54 % [-0.65, -0.43] | -1.05 % [-1.17, -0.92] |
| svf-imm-noA | -24.92 % [-25.06, -24.79] | -28.01 % [-28.13, -27.88] | -26.15 % [-26.30, -26.00] | -27.81 % [-27.94, -27.69] | -26.70 % [-26.83, -26.57] | -26.89 % [-27.01, -26.76] | -27.78 % [-27.92, -27.65] |
| svf-imm-noB | -25.11 % [-25.24, -24.97] | -26.43 % [-26.56, -26.30] | -27.62 % [-27.76, -27.47] | -26.36 % [-26.49, -26.23] | -27.08 % [-27.21, -26.95] | -27.87 % [-27.99, -27.75] | -25.56 % [-25.69, -25.43] |
| svf-imm-noC | -28.83 % [-28.96, -28.70] | -29.99 % [-30.11, -29.86] | -28.61 % [-28.75, -28.46] | -29.91 % [-30.03, -29.78] | -29.67 % [-29.80, -29.55] | -29.61 % [-29.73, -29.49] | -29.65 % [-29.77, -29.52] |
| lw-bat | -0.32 % [-0.50, -0.13] | +0.21 % [+0.02, +0.41] | +0.15 % [-0.06, +0.36] | +0.16 % [-0.04, +0.35] | +0.12 % [-0.08, +0.32] | +0.24 % [+0.05, +0.42] | +0.10 % [-0.10, +0.30] |
| ect-bat | -0.69 % [-0.88, -0.51] | +0.09 % [-0.11, +0.29] | +0.17 % [-0.05, +0.39] | +0.01 % [-0.20, +0.21] | +0.19 % [-0.01, +0.39] | +0.32 % [+0.13, +0.50] | -0.23 % [-0.44, -0.03] |
| srt-bat | +0.14 % [-0.05, +0.33] | +0.66 % [+0.46, +0.86] | +0.61 % [+0.40, +0.82] | +0.56 % [+0.36, +0.75] | +0.61 % [+0.41, +0.80] | +0.61 % [+0.42, +0.80] | +0.40 % [+0.21, +0.60] |
| svf-bat | +0.60 % [+0.42, +0.78] | +0.68 % [+0.49, +0.87] | +0.68 % [+0.48, +0.89] | +0.60 % [+0.41, +0.79] | +0.71 % [+0.53, +0.90] | +0.67 % [+0.49, +0.85] | +0.77 % [+0.58, +0.96] |
| cyc-imm | -9.09 % [-9.28, -8.91] | -10.47 % [-10.68, -10.26] | -11.03 % [-11.24, -10.81] | -10.79 % [-11.00, -10.58] | -10.03 % [-10.24, -9.82] | -10.29 % [-10.49, -10.08] | -10.34 % [-10.54, -10.13] |
| cyc-bat | -8.43 % [-8.64, -8.21] | -9.67 % [-9.92, -9.43] | -10.16 % [-10.41, -9.91] | -10.06 % [-10.30, -9.82] | -9.19 % [-9.42, -8.95] | -9.53 % [-9.76, -9.29] | -9.42 % [-9.65, -9.18] |
| rnd-imm | -37.44 % [-37.72, -37.15] | -38.77 % [-39.06, -38.48] | -38.36 % [-38.65, -38.07] | -38.72 % [-39.01, -38.43] | -38.55 % [-38.83, -38.26] | -38.74 % [-39.03, -38.45] | -38.45 % [-38.74, -38.17] |
| rnd-bat | -37.11 % [-37.41, -36.81] | -38.30 % [-38.60, -37.99] | -37.92 % [-38.22, -37.62] | -38.28 % [-38.59, -37.98] | -38.12 % [-38.42, -37.82] | -38.34 % [-38.64, -38.04] | -37.96 % [-38.25, -37.66] |
| svf-bat-noA | -25.06 % [-25.24, -24.88] | -27.99 % [-28.16, -27.82] | -26.19 % [-26.38, -26.00] | -27.85 % [-28.02, -27.68] | -26.53 % [-26.70, -26.36] | -26.84 % [-27.01, -26.67] | -27.73 % [-27.90, -27.55] |
| svf-bat-noB | -25.23 % [-25.40, -25.05] | -26.43 % [-26.60, -26.26] | -27.62 % [-27.81, -27.44] | -26.38 % [-26.56, -26.20] | -27.02 % [-27.20, -26.85] | -27.83 % [-28.00, -27.67] | -25.47 % [-25.65, -25.29] |
| svf-bat-noC | -28.85 % [-29.02, -28.68] | -29.98 % [-30.13, -29.82] | -28.58 % [-28.76, -28.39] | -30.00 % [-30.16, -29.83] | -29.69 % [-29.86, -29.53] | -29.54 % [-29.70, -29.38] | -29.59 % [-29.76, -29.42] |
| look8 | -0.01 % [-0.30, +0.29], n 200 | -0.28 % [-0.60, +0.04], n 200 | -0.46 % [-0.83, -0.10], n 200 | -0.20 % [-0.54, +0.15], n 200 | -0.64 % [-0.98, -0.29], n 200 | -0.20 % [-0.54, +0.14], n 200 | -0.30 % [-0.65, +0.06], n 200 |
| look32 | +0.53 % [+0.10, +0.95], n 50 | +0.58 % [+0.07, +1.09], n 50 | +0.26 % [-0.39, +0.91], n 50 | +0.31 % [-0.19, +0.81], n 50 | +0.10 % [-0.53, +0.73], n 50 | +0.33 % [-0.18, +0.84], n 50 | +0.29 % [-0.32, +0.90], n 50 |
| offline | +4.01 % [+3.76, +4.27], n 200 | +4.65 % [+4.36, +4.94], n 200 | +5.25 % [+4.92, +5.57], n 200 | +4.36 % [+4.07, +4.65], n 200 | +4.65 % [+4.37, +4.94], n 200 | +4.33 % [+4.09, +4.57], n 200 | +4.27 % [+4.00, +4.54], n 200 |
| **bar** | svf-imm | svf-imm | svf-imm | svf-imm | svf-imm | svf-imm | svf-imm |

### A.3 S-v43 at 2 % (reported): svf judged/h, every other player paired against svf (mean % [95 % CI], n shifts for the searches' subsets)

| Player | fair | v42_seed0 | v42_seed1 | v42_seed2 | v41style_seed0 | v41style_seed1 | v41style_seed2 |
|---|---|---|---|---|---|---|---|
| svf-imm | 39.047/h, skipped 0.001 | 43.126/h, skipped 0.001 | 41.780/h, skipped 0.001 | 43.081/h, skipped 0.001 | 42.053/h, skipped 0.001 | 42.938/h, skipped 0.001 | 41.553/h, skipped 0.001 |
| lw-imm | -1.16 % [-1.26, -1.05] | -0.45 % [-0.58, -0.32] | -0.78 % [-0.92, -0.64] | -0.60 % [-0.72, -0.48] | -0.57 % [-0.69, -0.44] | -0.61 % [-0.72, -0.50] | -0.80 % [-0.92, -0.67] |
| srt-imm | -0.61 % [-0.71, -0.51] | -0.18 % [-0.30, -0.06] | -0.20 % [-0.33, -0.06] | -0.19 % [-0.30, -0.08] | -0.19 % [-0.32, -0.07] | -0.17 % [-0.28, -0.07] | -0.39 % [-0.51, -0.27] |
| ect-imm | -1.40 % [-1.50, -1.29] | -0.65 % [-0.78, -0.51] | -0.65 % [-0.78, -0.51] | -0.78 % [-0.90, -0.66] | -0.55 % [-0.68, -0.43] | -0.59 % [-0.70, -0.48] | -1.08 % [-1.20, -0.95] |
| svf-imm-noA | -25.00 % [-25.14, -24.87] | -28.00 % [-28.13, -27.88] | -26.17 % [-26.31, -26.02] | -27.84 % [-27.97, -27.72] | -26.66 % [-26.79, -26.53] | -26.92 % [-27.04, -26.80] | -27.78 % [-27.91, -27.65] |
| svf-imm-noB | -25.17 % [-25.30, -25.04] | -26.43 % [-26.56, -26.31] | -27.60 % [-27.74, -27.45] | -26.37 % [-26.50, -26.24] | -27.09 % [-27.22, -26.96] | -27.90 % [-28.02, -27.78] | -25.56 % [-25.69, -25.42] |
| svf-imm-noC | -28.86 % [-28.99, -28.73] | -30.00 % [-30.12, -29.88] | -28.67 % [-28.81, -28.52] | -29.95 % [-30.07, -29.82] | -29.70 % [-29.82, -29.57] | -29.69 % [-29.80, -29.57] | -29.66 % [-29.79, -29.54] |
| lw-bat | -0.73 % [-0.91, -0.55] | -0.16 % [-0.35, +0.04] | -0.30 % [-0.50, -0.10] | -0.32 % [-0.51, -0.13] | -0.27 % [-0.47, -0.08] | -0.19 % [-0.37, -0.01] | -0.37 % [-0.55, -0.18] |
| ect-bat | -1.07 % [-1.25, -0.90] | -0.22 % [-0.42, -0.02] | -0.24 % [-0.45, -0.04] | -0.51 % [-0.70, -0.32] | -0.27 % [-0.47, -0.08] | -0.19 % [-0.37, -0.01] | -0.63 % [-0.82, -0.44] |
| srt-bat | -0.34 % [-0.52, -0.17] | +0.25 % [+0.06, +0.44] | +0.23 % [+0.03, +0.44] | +0.15 % [-0.04, +0.33] | +0.20 % [+0.01, +0.39] | +0.13 % [-0.05, +0.32] | -0.02 % [-0.21, +0.16] |
| svf-bat | +0.16 % [-0.01, +0.33] | +0.41 % [+0.23, +0.59] | +0.30 % [+0.10, +0.49] | +0.23 % [+0.05, +0.40] | +0.38 % [+0.20, +0.55] | +0.30 % [+0.12, +0.47] | +0.43 % [+0.25, +0.62] |
| cyc-imm | -9.13 % [-9.32, -8.95] | -10.39 % [-10.60, -10.18] | -11.04 % [-11.26, -10.83] | -10.76 % [-10.97, -10.56] | -10.01 % [-10.22, -9.80] | -10.30 % [-10.51, -10.09] | -10.30 % [-10.50, -10.09] |
| cyc-bat | -8.74 % [-8.95, -8.52] | -9.99 % [-10.23, -9.75] | -10.49 % [-10.74, -10.24] | -10.39 % [-10.62, -10.16] | -9.46 % [-9.70, -9.23] | -9.87 % [-10.11, -9.63] | -9.69 % [-9.92, -9.46] |
| rnd-imm | -37.50 % [-37.78, -37.21] | -38.78 % [-39.07, -38.49] | -38.37 % [-38.66, -38.08] | -38.76 % [-39.04, -38.47] | -38.54 % [-38.83, -38.26] | -38.77 % [-39.06, -38.49] | -38.48 % [-38.77, -38.20] |
| rnd-bat | -37.25 % [-37.56, -36.95] | -38.50 % [-38.80, -38.19] | -38.12 % [-38.43, -37.81] | -38.48 % [-38.78, -38.18] | -38.28 % [-38.58, -37.98] | -38.54 % [-38.84, -38.24] | -38.21 % [-38.51, -37.91] |
| svf-bat-noA | -25.37 % [-25.54, -25.20] | -28.26 % [-28.42, -28.10] | -26.50 % [-26.68, -26.32] | -28.10 % [-28.27, -27.94] | -26.86 % [-27.02, -26.69] | -27.16 % [-27.32, -27.00] | -28.03 % [-28.20, -27.86] |
| svf-bat-noB | -25.54 % [-25.71, -25.36] | -26.67 % [-26.84, -26.51] | -27.93 % [-28.10, -27.75] | -26.68 % [-26.85, -26.51] | -27.32 % [-27.48, -27.16] | -28.09 % [-28.25, -27.93] | -25.80 % [-25.97, -25.62] |
| svf-bat-noC | -29.12 % [-29.29, -28.96] | -30.17 % [-30.32, -30.01] | -28.90 % [-29.07, -28.72] | -30.15 % [-30.31, -29.99] | -29.93 % [-30.09, -29.78] | -29.86 % [-30.02, -29.70] | -29.81 % [-29.97, -29.65] |

### A.4 S-v43 at 10 % (reported): svf judged/h, every other player paired against svf (mean % [95 % CI], n shifts for the searches' subsets)

| Player | fair | v42_seed0 | v42_seed1 | v42_seed2 | v41style_seed0 | v41style_seed1 | v41style_seed2 |
|---|---|---|---|---|---|---|---|
| svf-imm | 36.529/h, skipped 0.004 | 40.349/h, skipped 0.008 | 39.123/h, skipped 0.008 | 40.294/h, skipped 0.008 | 39.488/h, skipped 0.007 | 40.274/h, skipped 0.010 | 38.922/h, skipped 0.005 |
| lw-imm | -1.06 % [-1.17, -0.95] | -0.48 % [-0.61, -0.35] | -0.77 % [-0.91, -0.63] | -0.68 % [-0.81, -0.55] | -0.60 % [-0.73, -0.47] | -0.47 % [-0.59, -0.36] | -0.81 % [-0.94, -0.69] |
| srt-imm | -0.58 % [-0.69, -0.48] | -0.22 % [-0.34, -0.10] | -0.20 % [-0.34, -0.06] | -0.27 % [-0.38, -0.15] | -0.24 % [-0.37, -0.12] | -0.20 % [-0.32, -0.09] | -0.38 % [-0.50, -0.26] |
| ect-imm | -1.33 % [-1.44, -1.21] | -0.70 % [-0.84, -0.56] | -0.64 % [-0.78, -0.50] | -0.82 % [-0.95, -0.70] | -0.59 % [-0.71, -0.46] | -0.53 % [-0.65, -0.42] | -1.08 % [-1.21, -0.95] |
| svf-imm-noA | -24.85 % [-24.98, -24.71] | -28.00 % [-28.12, -27.87] | -26.06 % [-26.21, -25.92] | -27.79 % [-27.91, -27.66] | -26.69 % [-26.82, -26.55] | -26.84 % [-26.96, -26.72] | -27.74 % [-27.87, -27.61] |
| svf-imm-noB | -25.01 % [-25.14, -24.87] | -26.40 % [-26.53, -26.27] | -27.58 % [-27.72, -27.44] | -26.33 % [-26.46, -26.20] | -27.08 % [-27.21, -26.96] | -27.83 % [-27.95, -27.70] | -25.53 % [-25.66, -25.40] |
| svf-imm-noC | -28.70 % [-28.82, -28.57] | -29.89 % [-30.02, -29.77] | -28.52 % [-28.66, -28.38] | -29.84 % [-29.97, -29.72] | -29.62 % [-29.74, -29.50] | -29.55 % [-29.67, -29.43] | -29.57 % [-29.69, -29.44] |
| lw-bat | +0.38 % [+0.17, +0.58] | +1.09 % [+0.88, +1.30] | +0.94 % [+0.71, +1.17] | +0.88 % [+0.67, +1.08] | +0.81 % [+0.60, +1.02] | +1.00 % [+0.80, +1.20] | +0.81 % [+0.59, +1.02] |
| ect-bat | -0.09 % [-0.29, +0.11] | +0.86 % [+0.64, +1.07] | +0.99 % [+0.76, +1.21] | +0.70 % [+0.49, +0.92] | +0.97 % [+0.77, +1.18] | +1.04 % [+0.84, +1.24] | +0.56 % [+0.35, +0.78] |
| srt-bat | +0.81 % [+0.61, +1.01] | +1.39 % [+1.18, +1.60] | +1.25 % [+1.02, +1.48] | +1.20 % [+1.00, +1.40] | +1.28 % [+1.07, +1.49] | +1.35 % [+1.15, +1.56] | +1.06 % [+0.86, +1.26] |
| svf-bat | +1.40 % [+1.20, +1.59] | +1.52 % [+1.33, +1.72] | +1.48 % [+1.26, +1.71] | +1.45 % [+1.25, +1.65] | +1.47 % [+1.27, +1.67] | +1.42 % [+1.23, +1.61] | +1.57 % [+1.37, +1.77] |
| cyc-imm | -8.99 % [-9.17, -8.80] | -10.34 % [-10.56, -10.13] | -10.85 % [-11.07, -10.63] | -10.72 % [-10.93, -10.51] | -9.97 % [-10.18, -9.76] | -10.21 % [-10.41, -10.00] | -10.29 % [-10.50, -10.08] |
| cyc-bat | -7.75 % [-7.97, -7.52] | -8.82 % [-9.07, -8.56] | -9.50 % [-9.77, -9.24] | -9.38 % [-9.63, -9.13] | -8.52 % [-8.77, -8.27] | -8.79 % [-9.03, -8.54] | -8.72 % [-8.96, -8.48] |
| rnd-imm | -37.25 % [-37.52, -36.98] | -38.57 % [-38.86, -38.29] | -38.19 % [-38.47, -37.91] | -38.52 % [-38.79, -38.24] | -38.38 % [-38.66, -38.10] | -38.57 % [-38.85, -38.30] | -38.28 % [-38.56, -38.00] |
| rnd-bat | -36.57 % [-36.87, -36.27] | -37.78 % [-38.09, -37.48] | -37.43 % [-37.74, -37.13] | -37.79 % [-38.09, -37.49] | -37.63 % [-37.94, -37.33] | -37.83 % [-38.13, -37.52] | -37.44 % [-37.74, -37.14] |
| svf-bat-noA | -24.47 % [-24.66, -24.29] | -27.39 % [-27.57, -27.21] | -25.58 % [-25.77, -25.39] | -27.35 % [-27.53, -27.17] | -25.99 % [-26.17, -25.81] | -26.25 % [-26.43, -26.07] | -27.15 % [-27.33, -26.97] |
| svf-bat-noB | -24.57 % [-24.75, -24.39] | -25.78 % [-25.96, -25.60] | -27.00 % [-27.19, -26.80] | -25.80 % [-25.98, -25.62] | -26.46 % [-26.65, -26.28] | -27.21 % [-27.39, -27.04] | -24.85 % [-25.03, -24.66] |
| svf-bat-noC | -28.24 % [-28.41, -28.07] | -29.33 % [-29.50, -29.15] | -28.01 % [-28.20, -27.82] | -29.42 % [-29.59, -29.24] | -29.05 % [-29.22, -28.87] | -29.03 % [-29.20, -28.86] | -29.00 % [-29.17, -28.82] |
