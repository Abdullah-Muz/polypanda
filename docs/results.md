# Results

This page has the full result tables for every release, oldest first, with the misses and the dated corrections. The [README](../README.md) is the short version.

**The latest final test, a third attempt at the learned unload:** **missed.** The learned unload passed its gate (0 / 0 / 2 failures of 565, at most 10 each), but only with a scripted grip rule. The new place failed its gates in both allowed rounds, in two of three seeds each time. Neither is adopted, and the chain was never tested. [Every number](nv_results.md)

**The last release's final test, v4.3:** the learned scheduler **missed its target**, to be as good as the best of seven hand-written rules in every cell. With 45 s tests all three seeds miss; with longer tests and retests, seeds 0 and 2 tie and seed 1 misses. Averaged over the cells, every seed is within 0.5 % of those rules, and behind them. This is judged in a model of the cell.

**The whole cell, v4.2:** on six held-out shifts, the cell with the learned pick, insertion, door and place judged **63.7 / 66.2 / 66.2 modules per hour** (training seeds 0 / 1 / 2) against **54.7** for the fully scripted cell. The main misses are seed 0's pick (the insertion failed from 10 of its grasps, against 2 of the script's), seed 1's 14 untested modules against 4, the force targets (the learned pick and place press 1.7–1.9 times as hard as their scripts), and no gain shown over the cell with only v4.1's learned skills.

| Release | What was tested |
|---|---|
| After v4.4 | [A learned unload and a learned place, third attempt](nv_results.md): missed. The unload passed its gate with a scripted grip rule, the place failed its gates in both rounds, and neither is adopted |
| v4.4 | [A more tolerant place, for a learned unload](v4_4_summary.md): missed at its pilot check, no final test, no model |
| v4.3 | [A learned scheduler for the test cell](#v43-a-learned-scheduler-for-the-test-cell), in a model of the cell and in physics |
| v4.2 | [The test cell's remaining motion jobs](#v42-the-test-cells-remaining-motion-jobs): [place](#place-into-a-tray-pocket-pure-ppo), [pick](#pick-from-the-belt-for-insertion-pure-ppo), [unload](#unload-from-the-nest-not-locked-scripted), [presentation](#presentation-to-the-vision-camera-stopped-scripted), [the whole cell](#the-cell-part-iii-1) |
| v4.1 | [An electronics test cell](#v41-an-electronics-test-cell-a-learned-insertion-and-the-door-on-testers): [insertion](#precision-insertion-pure-ppo), [door](#the-door-on-testers), [the whole cell](#the-cell-part-iii) |
| v4.0 | [A learned door for machines it has not seen](#v40-a-learned-door-for-machines-it-has-not-seen) |
| v3.2 | [A grasp round for the cell's picks](#v32-a-grasp-round-for-the-cells-picks) |
| v3.1 | [New skills and a clutter-clearing rule](#v31-new-skills-and-a-clutter-clearing-rule-milestone-11) |
| v3.0 | [Recovering from knocks](#recovering-from-knocks-milestone-10) |
| v2.0 | [Generalizing the grasp](#generalizing-the-grasp-milestone-7), [the learned pick-and-place chain](#hand-motion-actions-and-the-fully-learned-chain-milestone-8); the work-order cell is in [workcell.md](workcell.md) |
| v1.0 | [Reach](#reach-baselines-milestone-2), [grasp](#grasp-learned-ppo-vs-scripted), [transport](#transport-milestone-4), [place](#place-milestone-5), [pick-and-place, end to end](#pick-and-place-end-to-end-milestone-5) |

**The Reach sections:** all numbers come from [`scripts/evaluate.py`](../scripts/evaluate.py) on the held-out set `reach_nominal_v1` (200 targets, digest `5b4bf7e75eec`) under the [evaluation protocol](evaluation_protocol.md). Raw outputs are in [`results/reach/`](../results/reach/).

## Reach: baselines (Milestone 2)

Evaluated at commit `774d38d` (clean tree). MuJoCo 3.16.0, Menagerie `cda5236f`.

| Policy | Success (95 % CI) | Time to success, median / p90 | Held after success | Final distance, median | Path ratio | Action jerk | Contact episodes | Latency, median / p99 |
|---|---|---|---|---|---:|---:|---:|---|
| Random | 0.0 % (0.0–1.9 %) | — | — | 375 mm | 2.50 | 4.67 | 0 % | 10 / 47 µs |
| Jacobian IK (k = 0.2, λ = 0.05) | 100.0 % (98.1–100 %) | 1.65 / 2.35 s | 100 % | < 0.001 mm | 1.00 | 0.015 | 0 % | 70 / 296 µs |

By region (success rate, n): IK reaches 100 % in all four regions (far-high 71, near-high 68, near-low 35, far-low 26). Random reaches 0 % in all four.

### Reading these numbers

- The **random policy** sets the floor. It never succeeds, ends a median 375 mm from the target (about where it started), and wanders along a path 2.5× longer than the straight-line distance.
- The **IK baseline** sets the ceiling for free-space reaching. It succeeds every time, follows a near-straight Cartesian path (ratio 1.00), holds every target, and its integral action removes the servos' gravity sag completely. Its advantage is an exact kinematic model; see the information-asymmetry note in [reach_task.md](reach_task.md#baselines-polypandacontrolclassical_baseline).
- Time to success is mostly set by the 0.3 rad/s joint speed limit of the action interface, not by the controller.
- Latencies are for single-observation `predict()` calls on the development laptop. Both are far below the 50 ms control period.

## Reach: PPO (Milestone 3)

Training: `configs/reach_ppo.yaml` on reach task **v2** (`configs/reach.yaml`). 200,704 environment steps per run, 8 `SubprocVecEnv` workers, observation and reward normalization, MLP 128×128 for both policy and value. The best checkpoint is chosen on a separate **validation** target stream, never the test set. Three seeds; each run took 4.6–5.0 min on the development laptop (CPU only).

Evaluated at commit `da4f5e0` (clean). Runs were trained at `dc3604b`, `748ef60` and `da4f5e0`, which differ only in docs and scripts.

| Policy | Success, pooled 600 episodes (95 % CI) | Held after success | Time to success, median / p90 | Final distance, median / worst | Path ratio | Action jerk | Contact episodes | Latency, median / p99 |
|---|---|---|---|---|---:|---:|---:|---|
| PPO v2, mean ± std over 3 seeds | 100 % (99.4–100 %) | 100 % | 1.70 ± 0.09 / 2.34 ± 0.06 s | 1.47 ± 0.25 / 5.8 ± 1.0 mm | 1.076 ± 0.007 | 0.044 ± 0.000 | 0 % | ~430 µs / 1.2–1.8 ms |
| Jacobian IK (for reference) | 100 % (98.1–100 %, 200 episodes) | 100 % | 1.65 / 2.35 s | < 0.001 / < 0.001 mm | 1.00 | 0.015 | 0 % | 70 / 296 µs |

Every seed reaches 100 % in all four regions, including the sparse far-low corner.

![PPO validation learning curves](figures/ppo_reach_learning.png)

*Validation success during training for the three seeds (`scripts/plot_learning.py`). Success means the target was reached and was still held at the end of the 10 s episode. Seeds first reach 100 % at 80k–100k steps, roughly 1.1–1.4 hours of simulated experience.*

### Reading these numbers

- **PPO matches IK on what the task asks for** (success and holding) using only its 27-D observation and about 2.8 hours of simulated practice (200k steps × 0.05 s). IK, by contrast, has an exact kinematic model.
- **IK remains better on quality.** PPO is about 0.05 s slower in median time to success, settles about 1.5 mm off-centre instead of exactly on target, and its actions are about 3× jerkier. The hold reward's gradient inside the 2 cm ball is shallow, so there is little pressure to remove the last millimetre.
- **Inference** is about 6× slower than IK (a 128×128 MLP plus normalization, through SB3's `predict`), but still about 100× faster than the 50 ms control period.

### Pilot on task v1 (diagnostic, superseded)

The first PPO run (seed 0, 200k steps, `configs/reach_v1.yaml`) reached all 200 held-out targets (median 1.73 s) but **held only 14.5 %** and ended a median 38 mm away. The final checkpoint drifted into contact in 11 % of episodes. v1 ended episodes on success, so the policy never experienced post-success states. This is why the task was revised to v2 (see [reach_task.md](reach_task.md#task-versions)). These pilot numbers are reported for transparency; their result files were not archived because the evaluation ran on an uncommitted working tree.

## Reach: SAC vs PPO (Milestone 3)

SAC training: `configs/reach_sac.yaml` on the same task v2, with the same 128×128 networks, the same 200k-step budget, the same validation stream and the same held-out evaluation as PPO. SAC uses 4 envs, one gradient step per collected transition, automatic entropy tuning (SB3 default target entropy −7), observation normalization only, and 1 PyTorch thread. Hyperparameters were fixed **before** seeing results; SAC was not tuned after it under-performed. Trained and evaluated at commit `62e55bb` (clean).

| Policy (3 seeds × 200 targets) | Success, pooled 600 episodes (95 % CI) | Held after success | Time to success, median / p90 | Final distance, median | Path ratio | Action jerk | Training wall clock per seed |
|---|---|---|---|---|---:|---:|---|
| **PPO** | **100 %** (99.4–100 %) | **100 %** | 1.70 ± 0.09 / 2.34 ± 0.06 s | **1.5 ± 0.3 mm** | 1.08 | 0.044 | **~5 min** |
| SAC | 63.2 % (59.2–66.9 %) | 43 ± 19 % | 1.98 ± 0.28 / 4.24 ± 0.16 s | 27 ± 6 mm | 1.16 | **0.032** | ~47 min* |
| Jacobian IK (reference) | 100 % | 100 % | 1.65 / 2.35 s | < 0.001 mm | 1.00 | 0.015 | — |

\* The three SAC seeds ran in parallel. A single SAC run alone measured about 94 steps/s, roughly 35 min for 200k steps.

Per-seed SAC held-out success: 69.0 %, 62.0 %, 58.5 %. Validation success at 200k steps was still changing (56 %, 50 %, 20 %), so SAC had not converged within this budget.

![PPO vs SAC validation learning curves](figures/ppo_vs_sac_reach_learning.png)

### Why SAC lagged here

- **The entropy temperature collapsed early.** In all three seeds, SAC's automatically tuned `ent_coef` fell from 0.89 to about 0.0015 within the first ~36k steps and stayed there. The policy became nearly deterministic and stopped exploring.
- **The hold reward was discovered late.** The hold term only pays inside the 2 cm tolerance ball. In the training rollouts it first appears at 114k–171k steps. Until then SAC's critics had no evidence that the ball was worth entering, and the policy settled 3–5 cm away, collecting only the telescoping progress reward. PPO kept substantial Gaussian exploration noise (std ≈ 0.7 at 200k steps), entered the ball early, and learned to hold by 80k–100k steps.
- **Gradient updates were the bottleneck.** An SAC update (actor, twin critics, entropy temperature) took about 9 ms on this CPU, nearly independent of thread count (1 thread was fastest). With one update per transition, SAC trains at about 94 steps/s, against PPO's ~700 steps/s with batched updates.
- **SAC's actions were smoother** (jerk 0.032 vs 0.044). Its lower final-step entropy shows up as steadier commands, but that does not compensate for the lower success rate.

**Scope of the claim:** with default hyperparameters and an equal 200k-step budget, PPO clearly beat SAC on this task in sample efficiency, final quality and wall clock. This is a statement about this reward structure and configuration, not about SAC in general. A follow-up that keeps exploration alive, such as a higher target entropy or a lower bound on `ent_coef`, would test the explanation above. It would be reported as a separate, labelled experiment, not as a replacement for this comparison.

## Grasp: scripted baseline (Milestone 4)

Held-out placement set `grasp_nominal_v1` (200 cube placements, digest `ad1eeb22b054`). **Success** means the verified grasp predicate (both fingers in contact, lifted ≥ 2 cm, under 2 mm / 0.05 rad of in-hand motion over 0.25 s) holds at the end of the episode. Details are in [grasp_task.md](grasp_task.md). Evaluated at commit `2249cd3` (clean).

| Controller | Success (95 % CI) | Time to first grasp, median / p90 | Cube pushed before closing | Tilt in grip, median / max | Floor contact |
|---|---|---|---|---|---|
| Scripted top-down grasp (PoseIK, privileged cube pose) | **100 %** (98.1–100 %) | 6.95 / 8.50 s | 0.00 mm | 4.7° / 14.8° | 0 % |

## Grasp: learned (PPO) vs scripted

Comparison protocol: every policy acts through `GraspEnv` for the full 15 s from home, with the env's gate closing the fingers. Success means a verified grasp with the cube ≥ 5 cm up at the final step. Same 200 placements. Curriculum PPO runs were trained and evaluated at `1d00632`; the pilot and the scripted row at `12f57b8` (all clean). Full analysis: [grasp_task.md](grasp_task.md#learning-to-grasp-ppo).

| Policy | Success (95 % CI) | Time to first success, median | Share of episode in success state | Floor-contact episodes | Return |
|---|---|---|---|---|---|
| Scripted baseline | **100 %** (98.1–100 %) | 6.98 s | 52.8 % | **0 %** | 89.2 |
| PPO, no curriculum (pilot, 1 seed) | 0 % (0–1.9 %) | — | 0 % | 0 % | 8.7 |
| **PPO + pre-grasped training starts** (3 seeds, pooled 600) | 80.5 % (77.1–83.5 %); 80.5 ± 5.4 per seed | **4.31 ± 0.12 s** | **69.7 %** | 8.2 ± 4.8 % | 89.7 ± 3.5 |

![PPO grasp validation curves](figures/grasp_ppo_learning.png)

- **Exploration is the bottleneck.** Plain PPO learned to centre and align so the gate closed (84 % of episodes) but never learned to lift. Its action noise collapsed before it experienced a single hold. Starting 30 % of training episodes with the cube already in the hand let it learn lifting, and it then chained the two halves from home. Evaluation never uses these starts.
- **The learned policy is faster but less reliable.** It is about 2.7 s quicker to a verified grasp than the deliberately slow scripted baseline, but succeeds 80.5 % vs 100 %, and touches the floor in about 8 % of episodes.
- **Main weakness:** cubes about 45° off the wrist's start angle (two equally good grasp yaws) succeed only 54 %. No placement is failed by all three seeds.

## Transport (Milestone 4)

Held-out set `transport_nominal_v1`: 200 grasp-to-transport handoff states, 50 each from the scripted grasp and PPO grasp seeds 0–2, each with a 3-D goal at least 15 cm away. **Success** means the cube centre is within 2 cm of the goal with a verified grasp, held to the end of the 10 s episode, and not dropped. Task v2 labels; all evaluations at clean commits. Full analysis: [transport_task.md](transport_task.md).

| Policy | Success (95 % CI) | Lost grip | Lowered onto table | Time to first success, median | Action jerk |
|---|---|---|---|---|---|
| **Scripted closed-loop carry** | **92.0 %** (87.4–95.0 %) | 7.5 % | 0 % | 2.05 s | **0.0015** |
| PPO v1 pilot | 0 % (0–1.9 %) | 14.5 % | 85.5 % | — | — |
| PPO v2 pilot (height-keeping signal) | 0 % (0–1.9 %) | 49.0 % | 51.0 % | — | 0.135 |
| PPO residual on the scripted carry | 92.5 % (88.0–95.4 %) | 6.5 % | 0 % | **1.90 s** | 0.0175 |

- **Plain PPO could not learn to carry.** Swinging the cube sideways with uncoordinated joint increments sank it onto the table. With a height-keeping signal it lost the grip instead. The hold reward was never discovered in 1M steps.
- **Residual RL matched but did not improve the scripted carry.** Paired on the same cases, both fail the same 14 (discordant 2 vs 1, exact McNemar p = 1.0).
- **Transport reliability is limited by grasp quality.** Failures are cubes creeping out of off-centre grips while held at the goal: 100 % success from scripted-grasp handoffs vs 84 % from PPO grasp seed 0's.
- **The scripted closed-loop carry is the transport skill** used for pick-and-place.

## Place (Milestone 5)

Held-out set `place_nominal_v1`: 198 transport-to-place handoffs (the cube held 12 cm above a target spot), covering all four grasp sources. **Success** means a verified placement: resting within 3 mm of the table, under 10° of tilt, within 2 cm of the target, still, and clear of the gripper for 0.5 s. Evaluated at commit `e2c59bc` (clean). Full analysis: [place_task.md](place_task.md).

| Controller | Success (95 % CI) | Time to verified placement, median / p90 | Final xy error, median / p95 | Failures |
|---|---|---|---|---|
| **Scripted place with upright correction** | **97.5 %** (94.2–98.9 %) | 2.05 / 3.90 s | 1.7 / 16.7 mm | toppled 2, off target 1, never released 1, not settled 1 |

- **Tilt at release decides toppling.** Cubes released with 0–25° of tilt in the fingers never toppled, those at 25–35° toppled 11 % of the time, and those beyond 35° always toppled (the 4 × 4 × 6 cm cube tips over beyond atan(2/3) ≈ 34°). Rotating the hand so the cube stands upright before lowering raised success from 90.4 % to 97.5 % and cut the median xy error from 6.3 to 1.7 mm.
- **RL for placing was not attempted:** the baseline leaves too little to improve.

## Pick-and-place, end to end (Milestone 5)

Held-out set `pickplace_nominal_v1`: 200 scenes (cube start pose and a target at least 10 cm away), every episode from the home pose, through the [supervisor](pick_and_place.md) with up to two re-grasps and a 90 s budget. Transport and place are scripted in every configuration. Evaluated at commit `a8fced5` (clean).

| Grasp skill | Success (95 % CI) | First attempt | Retried → recovered | Time to placed, median / p90 | Final xy error, median |
|---|---|---|---|---|---|
| **Scripted** | **100 %** (98.1–100 %) | 97.5 % | 5 → 5 | 12.4 / 15.8 s | 1.7 mm |
| PPO seed 0 | 86.0 % (80.5–90.1 %) | 75.0 % | 33 → 22 | 10.3 / 28.9 s | 1.8 mm |
| PPO seed 1 | 89.0 % (83.9–92.6 %) | 84.0 % | 20 → 10 | 9.7 / 13.9 s | 1.5 mm |
| PPO seed 2 | 83.0 % (77.2–87.6 %) | 76.0 % | 32 → 14 | 9.3 / 13.2 s | 1.7 mm |
| PPO, pooled 600 | 86.0 % (83.0–88.5 %); 86.0 ± 3.0 per seed | 78.3 % | 85 → 46 | | |

- Final failures with the PPO grasp occur at the grasp stage 77 times, transport 2 and place 5. The grasp failures are cubes pushed out of the workspace (30), knocked over (25), or missed on all three attempts (22).
- Paired against all-scripted on the same scenes, every PPO seed is significantly worse (exact McNemar p ≤ 4.8 × 10⁻⁷).
- Retries lift the learned chain from 78.3 % (first attempt, close to the standalone grasp rate of 80.5 %) to 86.0 %.

## Grasp v2 (Milestone 6.2)

A second grasp task targeted v1's two weaknesses: the 45° tie and pushing the cube out of reach. Full analysis: [grasp_task.md](grasp_task.md#task-v2-milestone-62). Same held-out set and protocol as v1, 3 seeds each:

| Policy | Held-out grasp (pooled 600) | Pick-and-place (pooled 600) |
|---|---|---|
| PPO grasp v1 | 80.5 % (77.1–83.5 %) | 86.0 % (83.0–88.5 %) |
| v2, all changes (committed yaw + pushing penalty + cube randomization) | 4.5 / 26.0 / 23.0 % per seed | 14.0 / 26.5 / 42.0 % per seed |
| **v2, committed yaw only** (adopted) | **87.0 %** (84.1–89.5 %) | **89.2 %** (86.4–91.4 %) |

- The full v2 policies learned to hover about 1 cm short of the cube; the pushing penalty discouraged the contact a grasp needs. The committed yaw alone improved the grasp significantly (paired exact McNemar p = 0.002) and the 40–45° case from 54 % to 65 %.
- End to end the gain is +3.2 points, consistent across seeds but not significant (p = 0.09).

## Robustness (Milestone 6.1)

The full pick-and-place system on the same 200 scenes under perturbations it was never trained on. Each PPO column pools 3 seeds. Details and plot: [robustness.md](robustness.md).

| Condition | Scripted grasp | PPO grasp v1 | PPO grasp v2 |
|---|---|---|---|
| nominal | 100 % | 86.0 % | 89.2 % |
| cube mass × 0.5–2 | 84.5 % | 70.5 % | 74.3 % |
| friction × 0.5–1.5 | 88.5 % | 72.7 % | 79.7 % |
| cube size × 0.85–1.15 | 99.5 % | 83.5 % | 89.2 % |
| start pose ± 0.1 rad per joint | 100 % | 82.3 % | 86.5 % |
| push 0–2 N during transport | 66.0 % | 62.0 % | 64.8 % |
| all combined | 55.5 % | 45.3 % | 48.7 % |
| cube outside the training region | 99.0 % | 63.7 % | 58.0 % |

- The gripper's roughly 2 N of grip is the physical limit. Heavy cubes, slippery cubes and pushes above about 1 N slip out during transport, whichever grasp picked them up.
- The learned grasp does not extrapolate beyond the region it was trained on; the scripted grasp, planning from the measured pose, does.

## Supervisor ablations (Milestone 6.3)

Removing one supervisor design choice at a time; same 200 scenes, paired with the full system. Details: [pick_and_place.md](pick_and_place.md#ablations-milestone-63-what-each-supervisor-design-choice-is-worth).

| System | Scripted grasp | PPO grasp v2 (pooled 600) |
|---|---|---|
| Full system | 100 % | 89.2 % |
| No retries | 97.5 % | 83.3 % |
| Timed switching instead of verified handoffs | 84.5 % | 71.2 % |
| No upright correction before release | 97.0 % | 81.5 % |

## Generalizing the grasp (Milestone 7)

Can training make the learned grasp work across the whole table and among other cubes? Target: at least 85 % on a wide held-out set covering the whole feasible table, and at least 87 % on the original set. Full analysis: [generalization.md](generalization.md). All grasp numbers pool 3 seeds (600 episodes); checkpoints are chosen on 100-episode validation sets, never on test sets.

| Grasp | Original grasp | Wide grasp | Clutter grasp (2 other cubes) | Pick-and-place original | Pick-and-place wide |
|---|---|---|---|---|---|
| **Scripted** | **100 %** | **100 %** | **100 %** | **100 %** | **98.5 %** |
| PPO v2 (adopted), selected checkpoints | 89.8 % | 81.8 % | 78.8 % | 89.0 % | 81.2 % |
| PPO trained on the wide region | 85.7 % | 81.3 % | 80.5 % | 86.8 % | 80.8 % |
| PPO v3, trained among other cubes | 65.0 % | 56.2 % | 41.5 % | | |

- **Target not met.** The best learned result on the wide set is 81.8 %.
- **Better checkpoint selection mattered more than wider training.** Re-scoring saved checkpoints on 100 episodes instead of 30 raised the v2 grasp on the wide set from 76.2 % to 81.8 %, as much as training on the wide region did.
- **Training among other cubes backfired:** the penalty for disturbing them taught hesitation (258 of 351 clutter failures never closed the fingers).
- **Seeds disagree:** the same configuration gives 66–94 % (wide) and 21.5–67 % (v3) per seed.

## Hand-motion actions and the fully learned chain (Milestone 8)

Policies can command the hand (x, y, z, plus wrist yaw or full rotation) instead of seven joint increments; inverse kinematics turns the hand motion into joint targets. With this, PPO learned all three skills. Full analysis: [cartesian_actions.md](cartesian_actions.md). Learned numbers pool 3 seeds; the scripted controllers are the reference baselines.

| Skill, held-out set | Learned (hand motion) | Scripted baseline |
|---|---|---|
| Grasp, original / wide / clutter | 91.3 / 85.0 / 84.7 % | 100 / 100 / 100 % |
| Transport (200 cases), top speed 0.12 m/s | 90.2 % (per seed 89.0 / 89.5 / 92.0; p = 0.16 vs scripted) | 92.0 % |
| Transport, first version at 0.2 m/s | 76.2 % (per seed 83.5 / 60.0 / 85.0) | |
| Place (198 cases) | 95.1 % | 97.5 % |

| Pick-and-place, 200 scenes | Original | Wide |
|---|---|---|
| **Fully learned chain** (grasp, transport and place all PPO) | **88.5 %** (per seed 78.5 / 96.0 / 91.0) | **80.8 %** |
| Learned grasp only | 91.8 % | 86.7 % |
| Learned transport only | 99.5 % (p = 0.25 vs scripted) | |
| Learned place only | 99.5 % (p = 0.5 / 1 / 1 vs scripted) | |
| All scripted (baseline) | 100 % | 98.5 % |
| v1.0 system (learned grasp only, joint actions) | 89.0 % | 81.2 % |

- **The hand-motion grasp meets the Milestone 7 target** (at least 85 % wide, at least 87 % original). Its gain over the joint-action grasp is significant in clutter (p = 0.004) and end to end on the wide scenes (p = 0.004).
- **Transport was learned for the first time.** Two pilots failed first: one spun the wrist and flung the cube; in the other the policy's mean action drifted past its bounds, where clipping hid it from learning. The fixes were a 3-D action without wrist rotation and an out-of-bounds penalty. Failure analysis then showed the first learned transport carried too fast: test-time checks ruled out acceleration and confirmed speed. Retrained at 0.12 m/s, it matches the scripted carry.
- **Learned transport and learned place match their scripted versions inside the full task.**
- **The fully learned chain equals the v1.0 system** (paired p = 0.84 original, 0.93 wide), which had only one learned skill. It is about 40 % faster than scripted (about 7.5 s vs 12.4 s per cube) and less precise (4–7 mm vs 1.7 mm). Its weakest link is now the grasp.

## Recovering from knocks (Milestone 10)

The work-order cell with one knock per order: it reads its towers, notices the knock and rebuilds. Targets were committed before the work ([v3_targets.md](v3_targets.md)); full analysis: [recovery.md](recovery.md). Learned numbers pool 3 seeds.

| New skill, one-shot held-out set (600 cases) | Learned (PPO) | Scripted | Target |
|---|---|---|---|
| Grasp a cube lying on its side | 84.8 % (79.0 / 84.0 / 91.5) | 84.0 % (p = 0.74) | 85 % |
| Stand a held cube upright beside towers (+ turn chooser, shield, re-planning) | 87.7 % (89.5 / 90.5 / 83.0) | 93.0 % (p = 0.001) | 90 % |

| Held-out disturbance suite (200 orders), recoverable knocks completed | Learned skills | Scripted skills | Target |
|---|---|---|---|
| One cube falls (D1) | **93.2 %** (218/234) | 96.2 % (76/79) | 90 % |
| Part of a tower falls (D2) | **87.5 %** (28/32) | 8/8 | 85 % |
| The whole tower falls (D3) | **91.5 %** (75/82) | 86.7 % (26/30) | 80 % |
| All orders, every knock | 77.5 % | 78.5 % (p = 0.58) | |
| Without recovery (v2 behaviour, scripted) | | 44/200 | |

| Recovery planner, 2 spares, deadline 1.5 × undisturbed time | Symbolic cell (10,000 games per policy) | Physics cell (470 knocked orders) |
|---|---|---|
| Rescue every cube, replace the rest | 89.0 % | 84.3 % |
| Best of 32 hand-written rules | 92.5 % | **88.3 %** |
| **Learned planner** (PPO, 3 seeds) | **94.3 %** (p < 1e-29 vs best rule) | 86.2 % (p = 0.08 vs best rule) |

- **Every recovery target is met with learned skills only**, level with the scripted cell on the same orders. About a third of knocks cannot be recovered by any robot; they are run and reported, not counted in the targets.
- **Both new skills just miss their own targets** on one-shot sets, and neither was trained with randomized cube size.
- **The learned planner beats every hand-written rule in the symbolic cell, not in physics.** Headroom checks before training had shown rules to be near-optimal; in physics, the cubes it leaves for spares get in the way of later placements, which the symbolic cell does not model.

## v3.1: new skills and a clutter-clearing rule (Milestone 11)

Targets were committed before the work ([v3_1_targets.md](v3_1_targets.md)); full analysis: [recovery.md](recovery.md#v31-milestone-11-new-skills-and-clearing-clutter). Learned numbers pool 3 seeds (600 cases), with Wilson 95 % intervals and exact McNemar tests paired on the same cases. v3.0's numbers sit beside every v3.1 number.

| Skill, fresh one-shot set (600 cases) | **v3.1 learned** | v3.0 learned, same cases | Scripted | Size ×0.85–1.15 (v3.1) | Target |
|---|---|---|---|---|---|
| Grasp a cube lying on its side, `grasp_lying_final_v2` | **97.8 %** (96.3–98.7) | 95.5 % (`anypose5`, p = 0.034); 87.7 % (`anypose4`, p = 3e-13) | 84.5 % (p = 5e-16) | 96.7 % (gap −1.2; bar 5) | 85 %: **met** |
| Stand a held cube upright beside towers, `standup_final_v2` | **90.0 %** (87.3–92.2) | 88.2 % (round 11, p = 0.2) | 90.5 % (p = 0.81) | 88.3 % (gap −1.7); v3.0 76.8 % (p = 1e-10) | 90 %: **met** |

v3.0's own one-shot results were 84.8 % (grasp) and 87.7 % (stand-up), both just short. Both v3.1 skills were trained with a randomized cube size.

| Held-out disturbance suite v2 (200 new orders, 3 seeds) | **v3.1 cell**: clear rule, 2 spares, deadline | Best rule, same skills and spares | v3.0 learned planner, same skills and spares | v3.1 skills, no spares | v3.0 cell | Scripted, recovery | Scripted, no recovery |
|---|---|---|---|---|---|---|---|
| All orders | **87.0 %** | 87.2 % | 85.7 % | 78.0 % | 81.5 % | 82.0 % | 21.5 % |
| Knocked orders (D1–D3) | **86.0 %** | 86.5 % | 84.3 % | 75.4 % | 77.5 % | 77.2 % | 0.6 % |
| No knock (D0, planned controls) | 96.3 % | 95.4 % | 96.3 % | 95.4 % | 96.3 % | 36/36 | 36/36 |

| Target or regression bar | Result | Bar | |
|---|---|---|---|
| Knocked orders: clear rule better than the best rule | 86.0 % vs 86.5 %; 11 vs 13 orders only one completed; p = 0.84 | p < 0.05 | **missed** |
| Recoverable D1 (v3.1 skills, no spares) | 90.6 % (242/267) | 90 % | met |
| Recoverable D2 | 89.2 % (33/37) | 85 % | met |
| Recoverable D3 | 89.8 % (53/59) | 80 % | met |
| No knock (D0) | 96.3 % (v3.1 cell), 95.4 % (no spares) | 99 % | **missed** (all misses on seed 0; the v3.0 cell: 96.3 %) |

- **Both new skills meet their targets,** and the stand-up is now level with the scripted planner.
- **The clear rule removed the clutter but not the losses.** Tower places with a loose cube within 6 cm fell from 243 to 19, and failed places from 119 to 71. But failed places are mostly retried, and clearing costs time: 37 knocked orders finished late against 26.
- **Seed 0's grasp is the weak point.** It knocks over 2.0 % of upright belt cubes and 16 % of upright floor cubes in the cell; seeds 1–2 almost never do. Both trace to the cube's rotation relative to the hand. On seeds 1 and 2, the v3.1 cell completes 93.5 % of all orders and every order with no knock. Proposed fixes: [v3_2_candidates.md](v3_2_candidates.md).

## v3.2: a grasp round for the cell's picks

Targets were committed before any v3.2 training ([v3_2_targets.md](v3_2_targets.md)). New cell-like pick checks run the grasp through the cell's own pick, one upright cube per case: on the belt (turned up to ±15°) or on the floor near the base (turned −45..+45°), with the same cases at cube size ×0.85–1.15. Every grasp is reported per seed (0 / 1 / 2, 200 cases each) and by 10° rotation bin, so one weak seed cannot hide behind two good ones. Exact McNemar tests pool the 3 seeds, paired on the same cases; v3.1's and v3.0's grasps and the scripted pick run on the same cases.

| Grasp round, development sets (at most 3 rounds) | Belt bar | Floor bar | Lying `grasp_lying_final_v1`, against v3.1's 97.8 % | Outcome |
|---|---|---|---|---|
| 1, `grasp_anypose7` (rotation coverage near the base, belt-height cubes, no finger on the top, large cubes) | met | missed (seed 0, +25..+45°) | 94.2 % (p = 0.001) | not a lock candidate |
| 2, `grasp_anypose8` (lying share restored, a cost for the open hand low beside the cube), best checkpoints | missed (seed 0: 77.0 %) | missed (seed 0) | 97.7 % | checkpoint rule changed to final (post hoc, recorded before any final result) |
| 2, final checkpoints | met | met | 93.5 % (p = 0.0002) | not a lock candidate |
| 3, `grasp_anypose9` (round 2's task, mixed validation, learning rate halved), best checkpoints | met | missed (seed 0: 94.5 %, −45..−35° bin 9/18) | 97.7 % (p = 1) | not a lock candidate: **v3.2 grasp target not met** |

**Decision after the development results (mine, post hoc):** the cell uses `grasp_anypose9` from v3.2 on. It is an adoption, not a lock; the v3.2 grasp target stays not met. The one-shot sets were then run once on it, with the baselines on the same cases:

| One-shot set, run once (per seed 0 / 1 / 2) | **v3.2 `grasp_anypose9`** | v3.1 `grasp_anypose6`, same cases | v3.0 `grasp_anypose5` | Scripted | Bar (per seed unless stated) |
|---|---|---|---|---|---|
| Belt, `grasp_belt_final_v1` | **100 / 100 / 100 %**, none knocked over | 97.5 / 100 / 100 %, 5 knocked over (p = 0.063) | 100 %, none | 100 % | ≥ 99 % and ≤ 1 knocked over: **met** |
| Floor, `grasp_floor_final_v1` | **94.5** / 100 / 100 %; seed 0's −45..−35° bin 14/23 | 89.5 / 100 / 100 %; 12/23 (p = 0.021) | 88.0 / 100 / 100 %; +35..+45° 2/20 | 100 % (p = 0.001) | ≥ 95 %, no 10° bin under 85 %: **missed** (seed 0) |
| Floor, size ×0.85–1.15 | 94.0 / 100 / 100 %, gap −0.2 points | 81.5 / 99.5 / 99.0 %, gap −3.2 (p = 4e-6) | gap −2.8 | 100 %, gap 0 | within 5 points, pooled: met |
| Lying, `grasp_lying_final_v2` (v3.1's one-shot set) | **98.3 %** (97.0–99.1; 98.0 / 98.5 / 98.5) | 97.8 % (p = 0.65) | 95.5 % | 84.5 % | no significant drop against v3.1: met |

| Held-out disturbance suite v3 (200 orders, 3 seeds) | v3.2 cell (`grasp_anypose9`, v3.1's stand-up, place and recovery) | v3.1 cell, same orders | Scripted cell | Target |
|---|---|---|---|---|
| All orders | **91.5 %** (549/600; 89.0–93.5) | 85.7 % (514/600; p = 5e-6: 47 / 12) | 82.0 % (164/200) | v3.2 significantly more than v3.1 (p < 0.05): **met** |
| Recoverable D1 / D2 / D3, no spares | **96.2 / 95.8 / 92.3 %** | not run | 97.3 / 80.0 / 75.9 % | 90 / 85 / 80 %: met |
| No knock (D0, the suite's planned controls) | **99.3 %** (149/150); no spares 98.7 % (148/150) | 92.0 % (138/150) | 100 % | 99 %: met by the v3.2 cell, **missed** by the no-spares configuration (one order short) |

*Run once from `50afb4c`, locked before any run on the suite ([v3_2_targets.md](v3_2_targets.md#the-final-cell-run-as-it-came-2026-11-22)). The gain is all on seed 0, 89.5 against 71.0 % (v3.1's grasp knocked over 50 cubes there, the new one 3); seeds 1 and 2 are level (p = 1). The three missed no-knock orders are all on seed 0 and none is a knock-over: two towers finished wrong and one pick timed out. On v3.1's suite (development) the same two cells scored 93.2 and 87.0 %.*

- **The v3.2 cell target is met:** the new grasp removes seed 0's knock-overs from the cell, and the recovery skills keep their v3 targets.

- **The belt is fixed on every seed.** No cube is knocked over on either belt set, where v3.1's seed 0 knocked over 4 and 5.
- **The adopted grasp is significantly better than v3.1 on the floor** (p = 0.021) **and on the size-varied floor** (p = 4e-6), with no lying regression (98.3 against 97.8 %, p = 0.65).
- **Seed 0's floor weakness remains,** on the same kind of case in both sets: standing cubes near the base turned close to −45°. It is still behind the scripted pick there (0 / 11, p = 0.001).
- **The stand-up was not retrained.** v3.1's stand-up learned from `grasp_anypose6`'s hand-offs, so the v3.2 cell pairs it with a grasp it was not trained after.

## v4.0: a learned door for machines it has not seen

The skill opens or closes the sliding lid of a benchtop machine it has never seen ([door_env.md](door_env.md)). Every episode draws a new machine: which way the lid slides (right, left or out) and how far, its friction and damping, a closing spring with a hold-open notch on half of them, where the handle sits and how high, how fast the latch needs the lid to arrive, and where the machine stands and how it is turned. None of these is observed. The robot sees its own arm, a camera estimate of the handle (1 mm error), contact and force estimates, and the machine's door signals. Targets were committed before any training ([v4_targets.md](v4_targets.md)). The baselines are three scripts on the same machines: `nominal` (written for one nominal machine), `camera` (handle located by camera) and `feel` (camera, and it feels: it tries the other way when blocked, pushes to the stop and retries a latch). All runs have 400 episodes; the learned skill runs 3 seeds.

| Development, `door_dev_v1` (per seed 0 / 1 / 2) | Success | Worst cell | Median steps | Median peak force | Slams (T4: ≤ 4) |
|---|---|---|---|---|---|
| Clone of the feel script's demonstrations (seed 0) | 43 / 400 | 0 % | 207 | 42 N | 0 |
| PPO from scratch, 3M steps (seed 0, reference) | 169 / 400 | 0 % | 95 | 65 N | 25 |
| Round 1: PPO from the clone, best checkpoints | 394 / 397 / 396 | 87 / 93 / 92 % | 54 / 55 / 80 | 38–41 N | 29 / 31 / 0 |
| Round 2: a penalty per slam, best | 398 / 400 / 399 | 96 / 100 / 98 % | 53–61 | 41–47 N | 12 / 12 / 3 |
| Round 3: slam penalty from 0.12 m/s, **final** checkpoints (rule changed before seeds 1–2) | 400 / 397 / 392 | 100 / 94 / **76 %** | 52–55 | 36–40 N | 2 / 2 / 1 |
| Round 4: the machine's **door-open switch** observed, final | 398 / 400 / 399 | 97 / 100 / 98 % | 51–53 | 37–40 N | 1 / **11** / **5** |
| Round 5 (one more than the 4 planned): slam penalty from 0.10 m/s, force penalty from 20 N, final | 399 / 394 / 400 | 98 / 91 / 100 % | 50–52 | 30–32 N | 2 / 1 / **5** |
| feel / feel_v2 (the feel script, and with the door-open switch) | 393 / 393 | 88 / 88 % | 180 / 178 | 45 / 25 N | 0 / 0 |
| camera / nominal | 196 / 61 | 0 / 0 % | 188 / 152 | 22 / 11 N | 0 / 0 |

- **Demonstrations first, then RL.** Cloning the feel script alone solves 11 % of the machines; PPO from the clone reaches 99 % in one round, where PPO from scratch reaches 42 % in 3M steps.
- **Round 4's switch.** Round 3's seed 2 let go of springy lids a few millimetres short of their hold-open notch; the spring pulled them shut, and with nothing observed at the open end, the hand never went back. Real machines expose a door-open switch beside the door-closed one; with it, a hand that let go early went back 37 times out of 38, and seed 2's weak cell went from 16/21 to 21/21. The feel script got the same switch (`feel_v2`): it ends an open when the switch comes, so its median peak force fell from 45 to 25 N.
- **Round 5,** one more than the 4 rounds the targets allowed, added openly before training ([v4_targets.md](v4_targets.md)): slams were at the 1 % bar in every round (a checkpoint's count is a draw: 5 to 17 per 1200 between checkpoints of rounds 3 and 4), and the force peaks were free impacts at the bar and at the stop under a 40 N penalty threshold. It halved slams and cut force by 7 N.

| One-shot `door_final_v1`, run once from the lock (`0cf6f2b`) | **Learned (round 5, final checkpoints)** | feel_v2 | camera | nominal | Target |
|---|---|---|---|---|---|
| Success, per seed 0 / 1 / 2 | **400 / 398 / 397** (pooled 99.6 %) | 393 (98.2 %) | 183 (45.8 %) | 69 (17.2 %) | T1: ≥ 95 % per seed: **met** |
| Worst command × slide × spring cell | **100 / 96 / 91 %** | 86 % | 0 % | 0 % | T1: ≥ 90 % in every cell, every seed: **met** |
| Against the camera script, pooled | 647 episodes only the learned skill completes, 1 only the script (p = 1e-192) | | | | T2: significantly better: **met** |
| Against the feel script, pooled | +1.3 points; median **49 against 177 steps** on the 1174 episodes both complete (72 % shorter) | | | | T3: ≥ −2 points and ≥ 20 % shorter: **met** |
| Median peak force, pooled | 30.9 N (opens 29.7, closes 31.9) | 25.6 N (opens 20.6, closes 38.7) | 19.7 N | 8.8 N | T4: no higher than feel_v2: **missed** |
| Slam episodes, per seed | 1 / 2 / 3 | 0 | 0 | 0 | T4: ≤ 1 % per seed: **met** |

*Run once at `0cf6f2b`, the lock committed and pushed before any run on the set, with the scoring script `scripts/door_final_report.py`; results in `2505955`. Development numbers are flattering after five rounds on that set; the one-shot came out level with them.*

- **The learned door works on machines it has not seen:** 99.6 % on 400 new machines, against 46 % for the camera-located script and 17 % for the script written for one machine.
- **It matches the well-written feel script and is 3.6× faster.** The feel script still fails 7 of 400 (5 closes not shut on right-sliding lids, 2 opens).
- **It is not as gentle (T4 missed).** Pushing a lid takes about 6 N; the peaks are impacts when the fingers meet the bar and the lid meets its stop, and the robot arrives at 0.2 m/s where the script creeps at 0.05. On closes it is gentler than the script (32 against 39 N), on opens harder (30 against 21 N), and it has more hard knocks: 20 % of episodes above 50 N against 8 %, the hardest 224 N against 108 N.
- **Seed 2's old weak spot shows:** all 3 of its failures are springy right-sliding lids not opened (that cell 91 %, just above the bar). Seed 1 failed one open and one close that did not latch; seed 0 none.
**In the line (T5, reported with no bar).** The door inside the full tending cycle on the line's M1: drive along the rail, open, pick the raw part, load it, close; success = the machine running at the end. Driving, picking and loading are the line's scripted moves with the same camera estimate for every door actor; only the door changes. Each run was fixed in [v4_targets.md](v4_targets.md) before it ran, and run once.

| Machines running (of 100) | Learned, seeds 0 / 1 / 2 | feel_v2 | camera | line_camera | Median cycle, learned / feel_v2 |
|---|---|---|---|---|---|
| T5, machines 0–99, door handed over from the line's carry posture | 74 / 64 / 63 (67 %) | **89** | 35 | 9 | 30.6 / 43.0 s |
| T5b, machines 100–199, door handed over at its trained start | **96 / 96 / 94 (95.3 %)** | 94 | 40 | 19 | **31.3 / 44.6 s** |

- **T5 found a weakness the bare door test could not:** the line handed the door over with the hand about 31 cm above the handle, where every training episode started about 8 cm above. The policy reached the handle but let go of lids short of open enough (mostly left-sliding and springy ones), behind the feel script (p = 4e-12).
- **T5b, the hand-over fixed (motivated by T5, so post hoc, on machines no line run had used):** the line lowers the hand to the door's trained start first, for every door actor. The learned door is then **level with the feel script (95.3 against 94.0 %, p = 0.29) and about 13 s faster per machine cycle**, and far ahead of the camera scripts. Its doors opened and closed on 298 of 300 tries; four machines failed for every actor because the scripted load did not seat the part.
- **Candidates for v4.1:** train the door from a wide range of start poses so it does not depend on the hand-over; slow down just before contact and before the stop (the force gap); seed 2's springy right-sliding lids; the scripted load on left-sliding lids. Measured on a fresh one-shot set.

## v4.1: an electronics test cell, a learned insertion and the door on testers

A rail-mounted Panda tends three electronics testers ([v4_1_plan.md](v4_1_plan.md)): A has a sliding lid, B a drawer that slides toward the robot, C is pneumatic. Keyed 40 × 40 × 60 mm sensor modules arrive on a conveyor; the cell scans each barcode, puts the module in a tester's nest and runs a 45 s test; it then takes the module out, inspects it on the fly at a vision camera and sorts it to PASS or FAIL, or to REWORK (not tested) when it would not seat or its test was aborted. Two skills are learned, everything else is scripted:

- **Precision insertion** of the keyed module into a tight test nest (new in v4.1), by **reinforcement learning alone** (PPO, no demonstrations; my choice).
- **The door**, extended from v4.0's sliding lids to tester lids and drawers, from any hand-over (a clone of a mixed teacher, then PPO).

Targets, sets and every rule change were committed before the work they measure ([v4_1_targets.md](v4_1_targets.md), approved at `cecda1c`); at most 3 development rounds per skill, fixed in advance; 3 training seeds; each one-shot set run once after a lock commit.

### Precision insertion (pure PPO)

Every episode draws a nest the policy has not seen (clearance, chamfer, the camera's position and turn error, the module's place in the hand, the tester), with the module already carried above it by the cell. The robot feels its wrist force and torque and sees a camera estimate of the nest (with its error). Success: the module seated on the floor of the nest and released, the nest never pushed past 50 N (the damage limit), within 30 s. The baselines are two frozen scripts on the same episodes: **straight-down** (aim and push) and the **search** (a force-guided spiral search with a compliant press and a small yaw wiggle, the way industrial cells do it).

**Development.** Round 1 (PPO from scratch) was stopped at about 200–250k steps: every seed had learned to hover above the nest and never touch it. The root-cause analysis and the industry research behind round 2 are in [v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md). Round 2, still pure PPO, changed what the policy can do and how it is rewarded, not the task:

- a **reverse start-height curriculum** (training only): episodes start low, just above the nest, and move up to the carry height as the policy succeeds;
- a **release interlock**: opening the hand counts as a release only within 3 mm of the nest floor;
- the **release-and-retract** built in, at the cell's own speed, the same as the search's retreat;
- an **axis-split compliant action layer**, the learned skill's controller: the policy commands motions, and the layer stops the hand advancing down once the robot's summed vertical force reaches 15 N (checked at 20 Hz), backs off above 30 N, and a 500 Hz reflex holds the arm above 35 N along the axis (20 N across it);
- a **potential-based progress reward** toward keypoints on the nest, a small cost per step seated without releasing, and calmer PPO settings; 2M steps per seed.

| Development, `insertion_dev_v1` (400 episodes) | Seated and released | Median time to success | Median peak nest force |
|---|---|---|---|
| Round 1: PPO from scratch | stopped before any dev evaluation (hovering) | | |
| **Round 2, final checkpoints, seeds 0 / 1 / 2** | **399 / 399 / 398** (99.67 % pooled) | 6.30 s | 15.3 N |
| Search script | 330 (82.5 %) | 8.7 s | 12.9 N |
| Straight-down script | 197 (49.2 %; 184 failures over 50 N) | | |

The search seated less than 85 % on development, so the pre-committed rule changed I3's success bar from "no more than 2 points lower" to "not lower". Round 2 was locked as the last round; round 3 was not used.

| One-shot `insertion_final_v1` (600 episodes), run once at `50da97c` | **Learned, seeds 0 / 1 / 2** | Search | Straight-down | Target |
|---|---|---|---|---|
| Success (deterministic, binding) | **596 / 600 / 598** (pooled 99.67 %) | 483 (80.5 %) | 292 (48.7 %) | I1: ≥ 95 % per seed: **met** |
| Against straight-down | 304–308 episodes only the learned skill completes, 0 the other way (p ≤ 1.6×10⁻⁹² per seed) | | | I2: significantly better: **met** |
| Against the search: success | 99.67 against 80.5 % (p ≤ 7×10⁻³⁰ per seed) | | | I3: not lower: **met** |
| Against the search: time | median **6.30 against 8.70 s** on the 1,444 pairs both complete (27.6 % shorter) | | | I3: ≥ 40 % shorter: **missed** |
| Median / max peak nest force | 15.3 N pooled / 35.7 N | 12.7 / 30.0 N | 43.4 / 199.8 N | I4: median no higher than the search's: **missed** |
| Over the 50 N limit | 0 | 0 | 277 | (part of I1) |
| Stochastic policy (reported) | 600 / 598 / 596 | | | |
| Release on seated detection (side comparison) | 597 / 600 / 598 | | | |

*The search's 483 is the evaluator's count, as recorded in [v4_1_targets.md](v4_1_targets.md); 6 of those seatings finished after the 30 s budget (the longest at 33.5 s), so within 30 s it seats 477 (79.5 %). Every learned success is well inside the budget. No target verdict changes.*

- **Pure RL learned a tight insertion that a force-guided search script does not match:** 99.7 % of 1,800 insertions into unseen nests, against 80.5 % for the search and 48.7 % for straight-down. Every learned failure is a timeout: in all 6, with the camera 1.5–2.7 mm off (the set's median is 1 mm), the policy did not find the hole and lifted the module back up, holding it until the 30 s budget ran out. None was seated, and none damaged a nest.
- **It takes 27.6 % less time than the search, short of the 40 % bar.** About 3.4 s of every success is the shared release-and-retract at the cell's speed, which both actors pay; the miss was forecast when that was agreed (2026-11-26), and the targets were not changed. The time until release, without the retract, is reported below as the agreed secondary measure.
- **It presses a little harder at the median** (15.3 against 12.7 N, I4 missed) but never spikes: its largest peak in 1,800 episodes is 35.7 N, under the 50 N limit.
- The learned skill runs on its own compliant controller (above); the search on its 20 Hz force regulation of the module's force. The fingers have no give (a rigid grasp assist, kept from v4.0). Clearances below 0.25 mm are not claimed.

**Time until release** (the secondary measure agreed on 2026-11-26, no bar; `scripts/time_to_release.py` on `insertion_dev_v1`, the development set, because the final set runs once): the simulated time from the episode's start to the moment the module leaves the hand, so without the shared release-and-retract.

| `insertion_dev_v1` | Learned seed 0 | Seed 1 | Seed 2 | Search |
|---|---|---|---|---|
| Median time until release (successes) | 2.85 s | 2.9 s | 2.75 s | 5.375 s |
| Median full time, retract included | 6.3 s | 6.35 s | 6.25 s | 8.725 s |
| Paired, on episodes both complete | 2.85 against 5.35 s (329 pairs), 46.7 % less | 2.9 against 5.375 s (330), 46.0 % less | 2.75 against 5.35 s (328), 48.6 % less | |

Pooled over the 987 pairs, the learned skill lets go after a median **2.8 s against the search's 5.35 s: 47.7 % less time.** The release-and-retract that both share takes about 3.4 s of every success, so the policy's own part of the insertion is under half the search's. I3's bar was set on the full time, so its miss stands; this is reported beside it, as agreed.

**The stretch set** (`insertion_stretch_v1`, 400 nests, run once at `b199538`, no bar): the same nests and clearances as the final set, but the camera's error on the nest is drawn twice as wide (σ 1.5 mm per axis, clipped at 4 mm, against 0.8 and 3 mm in training and the final set; yaw 1°, clipped at 3°).

| `insertion_stretch_v1` | Learned seed 0 | Seed 1 | Seed 2 | Search | Straight-down |
|---|---|---|---|---|---|
| Seated and released | 383 (95.8 %) | 391 (97.8 %) | 355 (88.8 %) | 274 (68.5 %; 250 within 30 s) | 110 (27.5 %) |
| Median time to success | 6.4 s | 6.5 s | 6.35 s | 13.7 s | 6.3 s |
| Median / max peak nest force | 16.7 / 43.6 N | 16.0 / 32.5 N | 15.4 / 40.8 N | 13.2 / 28.8 N | 78.0 / 232.1 N |
| Over the 50 N limit | 0 | 0 | 0 | 0 | 273 |

Failures by the camera's error on the nest:

| Camera error | Learned seed 0 | Seed 1 | Seed 2 | Search |
|---|---|---|---|---|
| under 1 mm (91 nests) | 0 | 0 | 0 | 25 |
| 1–2 mm (151) | 0 | 0 | 3 | 40 |
| 2–3 mm (111) | 6 | 4 | 15 | 36 |
| 3–5 mm (47; beyond anything in training) | 11 | 5 | 27 | 25 |

- **The learned skill degrades only where the camera is further off than anything it trained on.** Under 2 mm it failed 3 of 726 seed-nests; from 3 mm up, 43 of 141. Every learned failure is the same: the policy does not find the hole and lifts the module back up, holding it until the budget runs out (none seated, none damaged). The three seeds mostly fail on different nests (1 nest fails for all three), so where each seed gives up differs.
- **The search fails across the whole range**, worst on the drawer tester (67 of its 126 failures), and slows down (median 13.7 s); it damages nothing.
- **Straight-down** damages 273 of 400 nests.
- The learned skill's largest peak force rose to 43.6 N (still under 50 N); its median stayed near the final set's.

### The door on testers

The door skill now meets tester lids and **drawers** (which slide toward the robot), handed over from anywhere between a few centimetres and about 35 cm above the handle, with the wrist turned up to ±90° (v4.0's line showed the hand-over mattered: 67 % from the line's hand-over, 95 % from the trained start). Which kind of door it faces is not observed. Baselines: `feel_v2` (camera plus feel plus the door-open switch, the fair one), `camera`, `nominal`, and a privileged expert for reference.

| Development, `door_dev_v2` (400 episodes; seeds 0 / 1 / 2) | Success | Worst kind × command | Median steps | Median peak force | Slams |
|---|---|---|---|---|---|
| v4.0's round-5 policies, unchanged | 140 / 174 / 122 | 0 % (drawers) | 66–69 | 88–113 N | |
| Clone of `feel_v2` alone | 63 / 22 / 99 | 0 / 0 / 5 % | 214–232 | 9–11 N | |
| Clone of the mixed teacher | 144 / 176 / 139 | 1–2 % | 78–87 | 26–28 N | |
| Round 1: PPO from the mixed clone | 377 / 379 / 392 | 71 / 72 / 83 % | 65–68 | 18–29 N | 3 / 14 / 1 |
| Round 2: 30 % of training on left-lid opens, slam margin 0.07 | 381 / 396 / 393 | 82 / 93 / 82 % | 59–63 | 19–26 N | 1 / 2 / 3 |
| **Round 3: 35 % of training on every open** | **390 / 397 / 393** | 76 / 89 / 88 % | 58–61 | 19–23 N | 4 / 7 / 2 |
| `feel_v2` / `camera` / `nominal` / expert | 398 / 242 / 149 / 400 | 87 / 0 / 0 / 100 % | 146 / 144 / 148 / 119 | 21 / 7 / 17 / 9 N | |

*Worst cell here is the finest split (command × slide × spring); the target's D1 counts kind × command, where every round-3 seed is at 94 % or more.*

- **Why a mixed teacher.** Cloning the `feel_v2` script alone gave a policy that copies its moves but never lets go of the handle (the script times its release by internal counters the policy cannot see), and it overwrote what v4.0's PPO had learned. The mixed teacher keeps each seed's own v4.0 policy as the teacher wherever it succeeds and uses `feel_v2` only where it fails (most drawers, awkward hand-overs). The clone itself is weak (35–44 %); PPO from it reaches 94–98 % in one round.
- **Round 3 against its fallback rule:** fixed before round 3 trained: if any seed did worse on D1 than in round 2, every seed would use round 2. None did, so each seed's policy is its round-3 final checkpoint.

| One-shot `door_final_v2` (400 episodes), run once at `00fec20` | **Learned, seeds 0 / 1 / 2** | `feel_v2` | `camera` | `nominal` | Target |
|---|---|---|---|---|---|
| Success | **389 / 397 / 394** (pooled 98.33 %) | 394 (98.5 %) | 247 (61.8 %) | 133 (33.2 %) | D1: ≥ 95 % per seed: **met** |
| Worst kind × command | 95 / 98 / 97 % | 95 % | 39 % | | D1: ≥ 90 % every cell: **met** |
| Against `camera` | p ≤ 2.2×10⁻³⁴ per seed | | | | D2: significantly better: **met** |
| Against `feel_v2` | −0.17 points (p = 0.33, 0.51, 1.0 per seed); median **59 against 146 steps** on the 1,162 pairs both complete (59.6 % fewer) | | | | D3: ≥ −2 points and ≥ 20 % fewer: **met** |
| Median peak force, pooled | **17.5 N** | 21.6 N | 6.2 N | 14 N | D4: no higher than `feel_v2`: **met** |
| Slams | 1 / 4 / 0 | 0 | 0 | 3 | D4: ≤ 1 % per seed: **met** |

- **All four door targets are met**, including the force bar v4.0 missed (v4.0: 30.9 against 25.6 N; v4.1: 17.5 against 21.6 N).
- **As reliable as the feel script on lids and drawers from any hand-over, and 2.5× faster.**
- Seed 1's 4 slams sit exactly at the 1 % bar.

**No forgetting (D5, reported, no bar).** The locked v4.1 door policies on `door_dev_v1`, v4.0's own lid set with v4.0's starts, beside v4.0's round-5 policies (run once at `8618474`):

| `door_dev_v1` (400 lids) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| v4.0, round 5 | 399 | 394 | 400 |
| **v4.1, round 3** | **373** | **387** | **391** |
| Paired: lids only v4.0 / only v4.1 opened or closed | 26 / 0 (p = 3×10⁻⁸) | 11 / 4 (p = 0.12) | 9 / 0 (p = 0.004) |
| Median peak force, v4.0 → v4.1 | 31.9 → 28.9 N | 30.7 → 40.9 N | 29.8 → 25.1 N |
| Slams, v4.1 | 1 | 13 | 0 |

- **The v4.1 door forgot some of v4.0's lids.** Seeds 0 and 2 are significantly worse on v4.0's set; seed 1's drop is not significant, but it slams 13 times (v4.0's round 5: 1). The losses concentrate on **right-sliding lids opened** (seed 0: 22 of 32 plain ones against v4.0's 32; springy ones 16, 17 and 18 of 21 across the seeds, against 21).
- Read with care: v4.0's numbers on this set are flattering, since its five development rounds were judged on it; v4.1's policies never trained on it. Still, the drop is real for two seeds, and right-sliding lid opens are the place to look in a next round.

### The cell (Part III)

The learned cell (learned door on testers A and B, learned insertion on A, B and C) against the scripted cell (`feel_v2` door, search insertion), on the same six final shifts (seeds 1001–1006, 30 modules each, the same hidden truths and testers), run once at `07aec4f` after the cell lock was pushed. Each training seed's learned cell is judged on its own against the same scripted shifts; the all-straight-down cell is the naive reference. Scored by `scripts/v41_cell_report.py`, committed before any final result existed and pushed after the scripted cell had finished but before any learned cell had; nobody looked at a final result before the push, and the script was not changed. Its integrity checks all passed (one commit, a clean tree, the same shifts and truths in every cell, the locked policies' hashes); the cameras rendered offscreen with EGL, as the launcher's log records.

**How the learned skills run in the cell.** The cell runs the insertion environment itself, live on the cell's scene, with the run's own settings; from the same start it gives bit-identical observations, actions and outcomes to the environment's own episode. The door is handed over exactly as `feel_v2` is; every hand-over fell inside the door policy's trained range. **Development shifts** (seeds 1–3) had given scripted 49.1 and learned seed 0 60.4 judged modules per hour, and shown the learned door's high forces at the cell's hand-overs; I kept the hand-over unchanged and asked for the forces to be reported per seed.

| Final shifts 1001–1006 (180 modules per cell) | Scripted | Learned seed 0 | Seed 1 | Seed 2 | Straight-down |
|---|---|---|---|---|---|
| **Judged modules per hour, pooled (C1)** | 47.7 | **55.4** (+16 %) | **60.4** (+27 %) | **60.0** (+26 %) | 42.0 |
| Shifts above the scripted cell (descriptive) | | 5 of 6 | 6 of 6 | 6 of 6 | |
| **Modules not tested, REWORK (C2)** | 4 | **0** | **0** | **1** | 31 |
| Escapes / false rejects (all from the scripted vision check) | 0 / 8 | 0 / 6 | 0 / 8 | 0 / 7 | 0 / 4 |
| Sorted correctly against the hidden truth (of judged) | 95.4 % | 96.6 % | 95.6 % | 96.0 % | 97.1 % |
| Insertion seated first try (median time) | 93.8 % (11.75 s) | 99.4 % (7.0 s) | 100 % (6.75 s) | 98.3 % (6.7 s) | 65.7 % (7.1 s) |
| Nest force median / max (the cell's reading) | 7.3 / 154.4 N | 10.6 / 25.9 N | 9.0 / 16.8 N | 10.4 / 22.1 N | 27.2 / 314.3 N |
| Operator interventions (besides tray swaps) | 1 | 2 | 0 | 3 | 13 |
| Tester utilization | 19.7 % | 23.4 % | 24.9 % | 24.9 % | 17.3 % |
| Door moves failed / slams | 0 / 0 | **10** / 0 | 0 / **13** | 0 / 1 | 0 / 0 |

**Door peak force per move kind in the cell:**

| Door peak force, median / max | `feel_v2` (scripted cell) | Learned seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| Lid open | 13.1 / 19.2 N | **65.2 / 308.1 N** | 45.8 / 73.5 N | 15.8 / 40.5 N |
| Lid close | 14.9 / 20.3 N | 26.1 / 145.2 N | **75.7 / 102.5 N** | 21.8 / 112.3 N |
| Drawer open | 15.3 / 94.6 N | 16.9 / 113.6 N | **120.0 / 155.4 N** | 45.8 / 109.0 N |
| Drawer close | 2.8 / 3.8 N | **86.1 / 226.6 N** | 9.9 / 12.1 N | 10.6 / 13.5 N |

- **C1 and C2 are met by every seed.** With the two learned skills in place of the scripts, the cell judged 16–27 % more modules per hour on six held-out shifts and left fewer modules untested (0, 0 and 1 against 4). Most of the gain is the insertion: 7 s against the search's 11.75 s, and almost always first time; the door's moves are quicker too.
- **No escapes in any cell.** Every false reject (6–8 per cell, the same few good modules in every cell) comes from the scripted vision check, not from a learned skill.
- **The learned door is far rougher than the script in the cell.** The cell hands it over from the same few poses every time, and each seed repeats its own habit there: seed 0 opens lids at a median 65 N (max 308 N) and closes drawers at 86 N (max 227 N), seed 1 opens drawers at 120 N and slams 13 times, seed 2 is the gentlest. `feel_v2` stays at 3–15 N. Found in development and, by my decision, reported rather than fixed by changing the hand-over.
- **Seed 0 had one bad shift.** On shift 1004 its door failed 10 moves (8 lid opens, 2 drawer opens); tester A was taken out of the shift after two failures in a row, and that shift judged 39.9 modules per hour. Seed 0 still beat the scripted cell overall (55.4 against 47.7).

*Found after the release (2026-11-28, the v4.2 feasibility probes, [v4_2_probes.md](v4_2_probes.md)): the cell's scripted unload, used by every cell here, scripted and learned alike, pulls the module out of the nest jammed: in a probe of 150 unloads from the insertion environment's nests it cocked every module about 8°, pushed the nest past 30 N in 40 % of pulls and past the 50 N damage limit in 3–4 %, with the exact pose as with the camera estimate. The cell did not see it: it samples force every 50 ms and watches none during the unload. No result or verdict here changes (the unload is the same code in every cell, and every module still came out), but the cell's nest forces above cover the insertion only. A scripted compliant pull removes the jam (0 of 150, at most 9 N); it is v4.2's baseline for a learned extraction.*

*Corrected 2026-12-18 (from `results/v4/test_cell/v41_cell_final/learned_seed0_planned_n30_seeds1001-1002-1003-1004-1005-1006.json`; [v4_1_targets.md](v4_1_targets.md) has the details in its dated corrections of 2026-12-12 and 2026-12-18; the paragraphs above are left as written): seed 0's 10 failed door moves were not all on shift 1004. Shifts 1001-1003 each had 2 failed lid opens on tester A; shift 1004 had 4, 2 lid opens on A at the shift's start and 2 drawer opens on B. So A was blocked in four shifts and B in one. Shift 1004's 39.9 modules per hour stands. Four modules were left inside a blocked tester (M1001-0015, M1002-0003 and M1003-0021 in A, M1004-0008 in B). No operator cleared them: v4.1's cell had no branch for it, so they have no operator event, cost no shift any operator time, and are not among seed 0's 2 operator interventions. They count only as not sorted, neither judged nor not tested; the report's row "not sorted (operator cleared)" mislabels them. No number or verdict changes.*

*Noted 2026-12-19 (a controller bug, F1 of the v4.2 cell's bug hunt at `d832398`, `docs/v4_2_cell.md` section 21 on `v42-cell`, ~~confirmed here in v4.1's final shifts~~; the paragraphs and corrections above are left as written): v4.1's cell never released a tester's latch before a door move. A lid or drawer latches whenever it is pushed shut fast after being opened, whatever its state; only a finished test, a reset or the pneumatic tester's open signal releases it, and a faulted test keeps it (`Machine.update` and `Machine.request_open`, `src/polypanda/simulation/machine.py` at `v4.1`). `TestCellController.open_tester` (`src/polypanda/control/test_cell.py` at `v4.1`) tried the door twice and released nothing. The door skill is trained on lids and drawers that start shut and unlatched, and it observes the latch; no door actor can open a latched tester. So when a failed open left a lid pushed shut and latched again, or a test faulted under a latched drawer, the next attempt started against the latch, and the tester was then blocked for the rest of the shift. All five of seed 0's blocked testers (1001:TA, 1002:TA, 1003:TA, 1004:TA, 1004:TB) show this. Replays of shifts 1001-1004 at `07aec4f` that record the latch before and after every door move (diagnostics in a throwaway worktree, not results; each ran from the shift's start to just past its last block) reproduced every committed door move they reached: time, tester, outcome and peak force. On tester A, each first lid open started unlatched, moved the lid more than 1 cm (the shift's timeline) and ended with it pushed shut and latched; each second attempt started latched and was `never_touched` at 0 N. On tester B in shift 1004, the drawer close at 509.95 s latched it and B's test faulted (`not_running`); both drawer opens started latched and were `never_touched` at 0 N. So 6 of seed 0's 10 failed door moves were attempts the controller started against a latch (the four second lid opens and both drawer opens), and 4 were the learned door's own misses (the four first lid opens, 96-308 N; whether a latch that caught during one of them added to its peak force is not known). "Two failures in a row" above therefore overstates the door: in each pair on A the first failure was the door's and the second the controller's. Whether the door would have opened these testers with the latch released is not known. In two replays with a release added before every attempt (not results), the second attempt on A opened the lid in shift 1004 and failed again in shift 1002 (`not_opened`, 288.6 N), so some of these testers may have been lost anyway. The other cells are unaffected: the scripted, straight-down and learned seed 1 and 2 cells failed no door move and blocked no tester. No number or verdict changes: seed 0's 55.4 judged modules per hour and 0 modules not tested are what the cell did. Estimated, not rerun, with the rest of each shift taken as it ran: had none of the five testers been lost, seed 0 would have judged about 61 modules per hour at most (seeds 1 and 2: 60.4 and 60.0), and at most one more module would have gone untested (M1004-0008, whose test faulted, to REWORK), against the scripted cell's 4. C1 and C2 are met either way. v4.2's cell releases the latch of a tester that is latched and not running a test before every door attempt (F1's fix). v4.1's published results are not rerun.*

*Corrected 2026-12-19, later the same day (an audit of the write-up; the text above is left as written):* "confirmed" overstates what is committed. The latch states come from replays outside the repository (a throwaway worktree; their script and outputs are not committed), run after `docs/v4_2_cell.md` section 21 was written, which calls the TB case very likely F1. So that 6 of seed 0's 10 failed door moves started against the latch is very likely, from those replays, not confirmed from committed data. The committed file shows that each of the 6 was `never_touched` at 0 N, right after a failed open or a faulted test. No number or verdict changes.*

## v4.2: the test cell's remaining motion jobs

*Written 2026-12-11 from committed results; the unload's round 3 added 2026-12-12. The place and the pick are locked and their one-shot sets were run once; the learned presentation was stopped, and the learned unload was not locked (its round 3 failed), so both stay scripted. The cell's final shifts were added on 2026-12-22: run once at the cell lock `27b1b08` (2026-12-20) and scored by `scripts/v42_cell_report.py` (`results/v4/v42_cell/final/report.json`).*

v4.2 sets out to learn the four motion jobs of the v4.1 test cell that were still scripted ([v4_2_plan.md](v4_2_plan.md), [v4_2_targets.md](v4_2_targets.md)): **placing** a tested module into a tray pocket or the FAIL bin, **picking** a module from the belt for insertion, **unloading** it from the nest, and **presenting** it to the vision camera. The rules were committed before any v4.2 training (approved 2026-11-30):

- **Pure PPO** for every skill: no demonstrations, no cloning. Curricula and the compliant action layer are allowed, as for v4.1's insertion, and each is stated beside its result.
- At most **3 development rounds** per skill, read on its development set. One-seed pilots on training-stream episodes may come first; they are not rounds.
- **3 training seeds, each judged separately.** A seed's policy is the final checkpoint of its last round, run deterministic.
- A lock commit names each seed's policy. The final set then runs **once**, then the stretch set (reported, no bar).
- **One comparison per skill: its speed-matched fair script,** paired episode by episode under the same conditions: realistic sensing, the same speed limits, the same 50 N damage limit and the same time budget. Every script's moves take the fastest profile the shared limits allow, and each job's slow phases were tuned by measurement ([v4_2_fair_baselines.md](v4_2_fair_baselines.md) sections 0-2). Two phases keep their phase-1 pace on purpose, because speeding them up cost reliability or force: the unload's compliant pull, and the place's set-down into the tray (a fast set-down lost places and raised the force tail). The targets named that set-down as where the room is for a learned place (targets section 4.1).
- **The verdict per seed:** a **win** if the seed passes the reliability test (at least the skill's floor, about 99 %, and not significantly more failures than the script by an exact McNemar test; the targets call this non-inferiority, but the test sets no margin) and is at least 0.5 s faster (paired median, its 95 % bootstrap interval below 0) or its force statistic at least 20 % lower than the script's; a **tie** if it only passes the reliability test; a **miss** otherwise.

| Skill | Status on 2026-12-22 | Verdicts, seeds 0 / 1 / 2 |
|---|---|---|
| Place into a tray pocket or the FAIL bin | locked 2026-12-04 (`dbf9f6d`); one-shot run once | **win / win / win** |
| Pick from the belt for insertion | lock approved 2026-12-08, committed 2026-12-09 (`c780907`); one-shot run once | **miss / win / win** |
| Unload from the nest | three rounds, none locked: round 3's last pilot NO-GO (2026-12-12); scripted | not evaluated |
| Present to the vision camera | stopped after three pilots (2026-12-09); scripted | not evaluated |
| The cell (C1-C5) | final shifts run once at the cell lock `27b1b08` | C1 **met / met / met**; C2 **met / missed / met** |

### What changed in the cell from v4.1

v4.1's cell numbers are not comparable with v4.2's, because the cell changed (targets section 7). Every v4.2 actor, learned or scripted, runs under:
- **realistic sensing:** camera estimates with their errors, and the cell's belief of the module's place in the hand;
- **the shared speed limits** (0.65 m/s, 0.20 m/s below 0.27 m, 3 m/s², the `SpeedGovernor`), with every script speed-matched to them (decision 9);
- **a stiffer grasp:** the grasp assist stiffened in rotation (torque scale 5; decision 5);
- **real tray pockets,** 1 mm per side with a 1.5 mm lead-in, and a tray camera that reads the module's height, so a module resting on a wall's top is not "seated" (decisions 4 and 10);
- **an indexed belt** that stops each module at the pick point (decision 3);
- **the compliant scripted unload,** in place of v4.1's pull that jammed ([v4_2_probes.md](v4_2_probes.md); the note under v4.1's cell above);
- **2 ms force watches** on the nest and the trays, and the **shortest-visit-first (svf) scheduler** in both cells, checked on physics shifts first (+4.8 % median; decision 8).

### Place into a tray pocket (pure PPO)

**The environment** (`cell_place`, [v4_2_place_env.md](v4_2_place_env.md)): the module in the hand as the scripted unload and presentation leave it, carried from the aim to a free PASS or REWORK pocket or to the FAIL bin, with partly filled trays and the tray's pose and the camera's error drawn per episode. The policy sees the arm, its hand target, where the cell believes the module is, the wrist force and the robot's external force, all in the believed pocket's frame. It moves the hand and decides when to let go, through the insertion's compliant action layer and a release interlock (the module believed within 5 mm of the pocket's floor). **Success:** seated by the physical rule **and** the tray camera's call, released, hand up, no neighbour knocked, tray force at most 50 N, within 15 s. The script is the fair place, whose guarded descent stops on contact.

**Development** ([v4_2_place_r1.md](v4_2_place_r1.md), [v4_2_place_r2.md](v4_2_place_r2.md)):
- **Round 1:** from scratch with v4.1's insertion recipe (reverse start curriculum, release interlock, compliant layer, keypoint progress reward), 1M steps per seed. Four one-seed pilots came first; they fixed the FAIL bin's release (its training share 0.1 → 0.25, then a noise ceiling on the release that falls late in training). Seeds 0 and 1 passed every training-stream check. Seed 2 stopped at about 937k steps, most likely when the WSL VM went down, and by my decision its 900k checkpoint was its policy: 95 of 100, every failure a bin episode with the module held half a turn round in the hand.
- **Round 2,** with one change: half the bin's training episodes draw that flipped hand-off (training only). A seed-2 pilot passed its gate (24 of 24 flipped bin episodes), then three seeds trained 1M steps each at `67074fb`.

| Round 2 on `place_dev_v1` (312), deterministic | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| Placed | 305 | 311 | 312 | 312 |
| Failures; only this failed / only the script (exact McNemar p) | not seated 4, not released 3; 7 / 0 (0.016) | not released 1; 1 / 0 (1.0) | none | none |
| Paired median time, policy − script | −1.45 s | −1.50 s | −1.55 s | 6.10 s median |
| p90 tray force (ratio to the script's) | 30.1 N (1.91×) | 27.2 N (1.72×) | 31.2 N (1.98×) | 15.8 N |

Seed 0 missed P1 on development. It let go of modules held up on a pocket's wall: pressed down, the module rides up in the fingers, so the interlock's believed height reads under its window while the module is still 7 mm up. Its bin release also sat near the action's threshold. Over 1560 episodes with other noise draws it failed 1.54 %, about 9.6 expected in 624 against a bar of 5. I locked round 2 as it was (2026-12-04) rather than retrain all three seeds to repair one. Round 3 was not used; section 9 of `v4_2_place_r2.md` lists what it could have tried.

| One-shot `place_final_v1` (624), run once at `dbf9f6d` | **Learned, seed 0** | **Seed 1** | **Seed 2** | Script | Target |
|---|---|---|---|---|---|
| Placed (Wilson 95 %) | **620** (98.4–99.8 %) | **619** (98.1–99.7 %) | **623** (99.1–100 %) | 624 | P1: at most 5 failures |
| Failures | not seated 2, not released 1, damage 1 (55.8 N) | not released 3, not seated 1, damage 1 (50.1 N) | damage 1 (54.2 N) | none | |
| Only this failed / only the script (exact McNemar p) | 4 / 0 (0.125) | 5 / 0 (0.0625) | 1 / 0 (1.0) | | P1: not significantly more: **met** by every seed (seed 1 at the limit) |
| Paired median time, policy − script (95 % bootstrap) | **−1.45 s** (−1.50, −1.45) | **−1.50 s** (−1.55, −1.50) | **−1.55 s** (−1.55, −1.55) | | P2: at least 0.5 s faster: **met** by every seed |
| Time median / p90 / max | 4.55 / 4.85 / 15.0 s | 4.55 / 4.75 / 15.0 s | 4.50 / 4.70 / 5.40 s | 6.10 / 6.35 / 10.85 s | |
| p90 tray force, policy / script | 31.2 / 16.4 N (1.91×) | 27.7 / 16.4 N (1.69×) | 30.2 / 16.4 N (1.85×) | | P3: p90 tray force at least 20 % lower: **missed** by every seed |
| Tray places over 30 N / over 50 N | 76 / 1 | 27 / 1 | 63 / 1 | 1 / 0 | |
| **Verdict** | **win** | **win** | **win** | | |

- **Every seed wins:** within P1's 5-failure bar and with no significant difference in failures from the speed-matched script (exact McNemar; every discordant pair went the script's way, 4 / 0, 5 / 0 and 1 / 0), and about 1.5 s faster. **None meets P3 (20 % lower force):** the p90 tray force is 1.7–1.9 times the script's, and each seed put one module over the 50 N limit (counted as a failure).
- **The failures are development's kinds:** tilted on a pocket's edge (about 9° each), carried away unreleased, and the force tail.
- **Against the development read:** seed 0 did better than its estimate (4 failures against about 9.6 expected), within the spread one 624-episode draw allows (Fisher's exact test against its 24 failures in 1560 development episodes: p 0.14). Seed 1 did worse (5, at the limit, against about 0.8), more than one draw at its development rate allows: at 2 failures in 1560, 5 or more in 624 has a probability of 0.0014 (Fisher's exact p 0.023). P1 judges the final set alone, so seed 1's P1 stays met under its rule (5 failures, McNemar p 0.0625).

**The stretch set** (`place_stretch_v1`, 312, run once after the final set, no bar): the camera on the pocket at σ 1.5 mm, the tray's pose doubled, every other pocket of the target tray filled.

| `place_stretch_v1` | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| Placed | 297 (95.2 %) | 293 (93.9 %) | **308 (98.7 %)** | 299 (95.8 %) |
| Failures | not released 7, not seated 7, damage 1 | not released 16, damage 2, not seated 1 | not released 2, damage 2 | damage 6, not seated 4, knocked 3 |
| Only this failed / only the script (exact McNemar p) | 13 / 11 (0.84) | 18 / 12 (0.36) | 3 / 12 (**0.035**, fewer; uncorrected) | |
| Paired median time, policy − script | −1.55 s | −1.65 s | −1.60 s | |
| p90 tray force, policy / script | 31.2 / 29.1 N | 30.8 / 29.1 N | 34.6 / 29.1 N | |

Under the stretch the script fails too (13 of 312: forces up to 227 N, knocked neighbours, tilted seats). Seed 2 fails significantly less often than the script (p 0.035, uncorrected for the three seeds' tests; not significant after a Bonferroni correction for three); seeds 0 and 1 are not significantly different from it. All three stay about 1.6 s faster.

### Pick from the belt for insertion (pure PPO)

**The environment** (`cell_pick`, [v4_2_pick_env.md](v4_2_pick_env.md)): the module stopped at the pick point by the indexed belt, seen by the camera, and the tester it is for known. The policy must grasp it the right way round for its keyed nest (it is told the commanded key direction; it cannot see the rib), lift it and hand it over in the carry posture, centred in the fingers. It moves the hand and gives a grip command under the cell's interlocks. **Success:** held the right way round, upright within 5°, in the carry posture, within 20 s, nothing knocked. **Downstream (K2):** v4.1's locked learned insertion (seed 0) runs from each grasp, as does the frozen search (reported). The script is the env's speed-matched scripted pick, the cell's own camera-aimed pick.

**Development** ([v4_2_pick_r1.md](v4_2_pick_r1.md), [v4_2_pick_r2.md](v4_2_pick_r2.md), [v4_2_pick_r3.md](v4_2_pick_r3.md)):
- **Round 1** (`999b675`): from scratch with a hover-start curriculum (30 % of training episodes start with the open hand over the module) and the camera error widened to the stretch level for training, 1.5M steps. On `cell_pick_dev_v1` every seed held 200 of 200, 2.10–2.40 s faster than the script. The learned insertion failed from 17 of seed 0's 200 grasps (17 / 1 discordant against the script's grasps, p = 0.0001), all on the drawer tester TB, where every seed left the module about 1.3 mm off-centre along the pads.
- **Round 2,** warm-started from each round-1 final: the centring weight 1.5 → 4.0 per mm, then a cost on the height in the hand toward −1.0 mm. **Not used:** its fallback, fixed before it trained, applied. Seed 1's round-2 final missed K3 (+0.85 s against the script) and its grasps inserted 171 of 200 against round 1's 196. The height cost had pulled seed 1's lid and pneumatic grasps from +2.1 mm, where they inserted, to −3.6 mm, where the insertion fails.
- **Round 3, the last,** warm-started again from each round-1 final, 1M steps at `18a858b`: the height costs only outside [−2.5, 3.5] mm, the time cost rises from 0.01 to 0.03 per step, and the learning rate falls linearly from 1e-4 to 0. The decay came after pilot 1 failed its gate at its final checkpoint only: the checkpoint one update earlier inserted 116 of 120 against the final's 109. Pilot 2 passed, and the fallback was clear for every seed.

| `cell_pick_dev_v1` (200), round 1 → round 3 | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| K1 held the right way round | 200 → 200 | 200 → 200 | 200 → 200 |
| K2 the learned insertion from the grasps (the script's grasps: 199) | 183 → **197** | 196 → 197 | 195 → 198 |
| K3 paired median time, policy − script | −2.40 → −2.30 s | −2.15 → −2.10 s | −2.10 → −2.00 s |
| K4 median peak force, policy / script | 1.95 → 1.91 | 1.92 → 1.93 | 1.90 → 1.94 |
| K5 median offset in the hand | 0.73 → 0.66 mm | 0.87 → 0.57 mm | 1.19 → 1.12 mm |

| One-shot `cell_pick_final_v1` (300), run once at `c780907` | **Learned, seed 0** | **Seed 1** | **Seed 2** | Script | Target |
|---|---|---|---|---|---|
| Held the right way round | **300** | **300** | **300** | 300 | K1: at least 297, not significantly worse, no more knocks or wrong-way grasps: **met** by every seed |
| The learned insertion from the grasps | **290** | 298 | 297 | 298 | |
| Only from the policy's grasps failed / only from the script's (exact McNemar p) | **9 / 1 (0.022)** | 2 / 2 (1.0) | 2 / 1 (1.0) | | K2: not significantly lower: **missed by seed 0** |
| The search from the grasps (reported) | 253 (14 / 12, p 0.85) | 252 (13 / 10, p 0.68) | 254 (12 / 11, p 1.0) | 255 | |
| Paired median time, policy − script (95 % bootstrap) | **−2.35 s** (−2.35, −2.30) | **−2.15 s** (−2.15, −2.13) | **−2.00 s** (−2.00, −1.95) | | K3: at least 0.5 s faster: **met** by every seed |
| Time median / p90 / max | 4.65 / 4.80 / 4.85 s | 4.85 / 4.95 / 5.10 s | 5.05 / 5.10 / 5.15 s | 6.95 / 7.05 / 7.15 s | |
| Median peak force, policy / script | 19.98 / 10.49 N (1.90×) | 20.33 / 10.49 N (1.94×) | 20.23 / 10.49 N (1.93×) | | K4: median peak force at least 20 % lower: **missed** by every seed |
| Median offset in the hand (95 % bootstrap) | 0.72 mm (0.62–0.80) | 0.61 mm (0.53–0.69) | 0.90 mm (0.79–1.03) | 0.52 mm | K5: at most 0.3 mm: **missed** by every seed |
| **Verdict** | **miss** (K2) | **win** (K3) | **win** (K3) | | |

- **Seeds 1 and 2 win, on K3 alone:** as reliable as the speed-matched pick, their grasps inserting as well as the script's, and 2.0–2.15 s faster. Neither meets K4, 20 % lower force (median peak force about 1.9 times the script's, at the env's 20 N soft force limit), nor K5, better centred.
- **Seed 0 misses, on K2.** It held every module the right way round and was 2.35 s faster, but the learned insertion failed from 10 of its grasps against 2 of the script's. The losses are mostly on the drawer, TB: 85 of 91 against 90 from the script's grasps, from grasps held 1.9–2.5 mm low in the hand (TB median −2.02 mm, the script's −1.21 mm) and tilted 1.0–1.3°. Every lost insertion ended "not released". The search from the same grasps is not different (253 against 255).
- **Against the development read:** seed 0's K2 held on development (197 against 199) and misses here. Round 1's drawer weakness, much reduced by round 3, is not gone. The cell runs seed 0's locked pick all the same, as the lock says.

**The stretch set** (`cell_pick_stretch_v1`, 300, run once at `5c5a7de` with my go, no bar): the camera on the module at σ 1.5 mm, the belt ±5 mm and ±10°, any quarter turn of the module (71 / 82 / 72 / 75 at turns 0 / 1 / 2 / 3), and 32 of 300 unreadable.

| `cell_pick_stretch_v1` | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| Held the right way round (Wilson 95 %) | 261 (82.7–90.3 %) | 129 (37.5–48.7 %) | 187 (56.7–67.6 %) | 300 |
| Failures | wrong way 39 | not held 171 | not held 104, knocked 9 | none |
| By quarter turn 0 / 1 / 2 / 3; unreadable | 71/71, 64/82, 72/72, 54/75; 32/32 | 62/71, 0/82, 67/72, 0/75; 0/32 | 65/71, 39/82, 70/72, 13/75; 14/32 | all; 32/32 |
| The learned insertion from the grasps | 198 | 107 | 107 | 230 |
| Paired median time, both held | −1.10 s (n 261) | −2.10 s (n 129) | −1.90 s (n 187) | 6.85 s median |

- **The quarter-turned modules are where the policies fail.** Training kept the cell's feeder, which never presents one. Seed 1 holds none of them, and none of the unreadable modules; seed 2 about a third; seed 0 holds them all but grips 39 the wrong way round. On the cell's own module poses (turns 0 and 2) every seed holds 129–143 of 143.
- The script holds every module, but its own grasps lose insertions too under the wider camera error (230 of 300, against 298 on the final set).

### Unload from the nest (not locked; scripted)

The learned unload is paired with the env's speed-matched compliant pull, which unloads 200 of 200 on `unload_dev_v1` in a median 5.95 s with a nest-force p90 of 17.6 N (targets 4.3).
- **Round 1** (one seed, 1M steps): 125 of 200 on `unload_dev_v1` (the drawer 0 of 67, 7 over 50 N). It was read on the development set, so it counts as round 1 of 3.
- **Round 2** (three seeds, 2M steps; `docs/v4_2_unload_r2.md` section 6 on `v42-unload-r2`, `f611456`): 198 / 192 / 198 of 200, 1.55 / 1.50 / 1.35 s faster (paired median), nest-force p90 28.7 / 28.9 / 25.7 N (1.64 / 1.65 / 1.47 times the script's). Seed 1 missed U1 (8 failures against at most 2; McNemar 8 / 0, p = 0.0078), so by the lock rule committed before the read, round 2 locked nothing. Every seed gripped the module high along the fingers: medians +4.27 / +7.78 / +4.45 mm against the script's −1.37 mm.
- **Round 3, the last** (`docs/v4_2_unload_r3.md` sections 14 and 15 on `v42-unload-r2`, `049f66c`): the learning rate decayed linearly to 0 over 4M steps, and a training-only centring cost at the hand-off, with a one-seed pilot first, read on training-stream probes. Pilot 1 was NO-GO: its cost was mis-specified (one cap, shared by both axes, sat on the drawer's median offset, so the drawer had no gradient to centre on). The corrected second and final pilot (`cell_unload_r3b2_pilot_seed0`, rerun from scratch at `976a72e`) met items 1-4 of its gate: probe A 100 of 100 (McNemar p 1.0), 1.5 s faster (paired median, CI −1.575 to −1.45 s); probe B, the drawer, 30 of 30; no 2 ms spike over 50 N. It missed items 5 and 6, the hand-off's centring: median |z| along the fingers 3.020 mm (A) and 1.691 mm (B) against at most 3.0 mm, and median |x_b|, the cell's belief along the pads at the grip, 1.687 mm (A) and 2.865 mm (B) against at most 0.5 mm, one-signed in both probes. **So round 3 failed, and by the rule written before it the unload stays scripted for v4.2:** no round-3 seed was trained, every cell runs the compliant pull, `configs/cell_locks.yaml` has no `unload` entry, and `unload_final_v1` and `unload_stretch_v1` were never run.
- **Next** (my decision, 2026-12-12): a learned unload is to be pursued in v4.4 (developed beside v4.3), not in v4.2, with a place that tolerates its hand-offs and a fresh round pre-registered before it runs. This is a plan, not a result: nothing has been run for it. *(Updated 2026-12-20: I approved v4.4's pre-registration on 2026-12-20, `docs/v4_4_preregistration.md` on the branch `v44-candidates4`, `1106ef6`; nothing has been drawn or trained for it.)* *(Updated 2026-12-25: v4.4 stopped after its new place failed two pilots. The unload was not trained and stays scripted: [v4_4_summary.md](v4_4_summary.md).)*

Round 3's two pilots during training, round 2's seeds dotted beside them: [v4_2_unload_r3_learning.png](figures/v4_2_unload_r3_learning.png) (the validation's successes of 60 every 100k steps on the training stream, not the development set, and the reverse curriculum's start height). Both pilots were 60 of 60 at 3.9M and 4M, gate item 1; their gates failed on the hand-off's centring, which the figure does not show. What they failed on, per probe: [v4_2_unload_r3_handoffs.png](figures/v4_2_unload_r3_handoffs.png) (each successful hand-off's z along the fingers and x_b, the cell's belief along the pads, for the script and both pilots on the same training-stream draws, with the gate's bars on the medians of |z| and |x_b|; hatched, the place's weak band below about −2 mm along the fingers, from a later, separate reading on `future-place-tolerance` `5de1669`).

### Presentation to the vision camera (stopped; scripted)

The learned presentation was stopped after three one-seed pilots, none a go ([v4_2_present_r1.md](v4_2_present_r1.md); targets 4.4, 2026-12-09). All three were judged on training-stream episodes only, so no round was spent, and its development, final and stretch sets were never read. **In every v4.2 cell the presentation is the speed-matched script:** 100 of 100 on `present_dev_v1`, 3.85 s from the vision stop. V1 and V2 are not evaluated.

| Pilot (seed 0, 500k steps each) | Best training-stream validation (of 60) | Probe at 450k and final (of 200; the script 200) | Main failure |
|---|---|---|---|
| 1: the env as built | 0 | 0, 0 | swung the base the short way, into its joint limit: the reward's wrapped swing term paid for it |
| 2: shaping along the joints' legal path | 4 (250k, 300k) | 0, 0 | captured blurred images with the command far ahead of a still-moving arm, and gained by failing early |
| 3: commands may lead the joints by at most 0.25 rad; a failure pays the unused budget's time | 0 | 0, 0 | ran the wrist and base past the pose to their limits, then captured with the module's front not facing the camera |

- **The best verdict open to it was a tie.** Measured before the sets: under the shared limits every presentation is the same 240° base swing. The time-optimal move along it and an image with no capture wait together gain at best about 0.40 s over the script, under V2's 0.5 s bar. I chose to train it anyway, so that every motion would be learned.
- **What remains, if it is reopened:** stopping the joints at the presentation pose. The capture is no longer the problem after the two amendments, which leave the script's rows unchanged.

### The learned place and learned hand-offs (the place-gap replay)

The locked place was trained only on the scripted unload's hand-offs, where the cell believes the module within −0.11 to +0.14 mm of centre along the finger pads. Before any cell shift, a replay measured what the learned unload's round-2 hand-offs (the medians above) do to it: each unload seed's offsets replayed onto the place's development set, under a rule fixed before any of them existed (`docs/v4_2_cell.md` sections 10-15 on `v42-cell`, `50d5bc4`; the figures: [v4_2_place_gap.png](figures/v4_2_place_gap.png), [v4_2_place_gap_clamp_pads.png](figures/v4_2_place_gap_clamp_pads.png)). Three belief models: **E**, the cell's belief centred and the module off by the offset; **I**, the offset in the place's in-hand input; **C**, I with that input's offset along the pads clamped to the place's training range.

| Places of 312 (`place_dev_v1`) | Unload seed 0: policy / script | Seed 1 | Seed 2 |
|---|---|---|---|
| The set's own hand-offs (the reference) | 305 / 312 | 311 / 312 | 312 / 312 |
| E | 225 / 307 (net loss 80) | 109 / 271 (202) | 176 / 280 (136) |
| I | 204 / 311 (101) | 120 / 312 (191) | 184 / 312 (128) |
| C, the clamp | 276 / 311 (**29**) | 214 / 312 (**97**) | 249 / 312 (**63**) |

- **The rule fired for every seed** under E and I: the locked place lost 80 to 202 of its 312 places. The speed-matched script place, whose descent stops on contact, lost at most 41.
- **The clamp missed its pre-registered bar** (a net loss of at most 3) for every seed, though it cut the loss most. **I adopted it for every cell with the learned place on 2026-12-10,** after seeing seeds 0 and 1. That is a design change made after seeing the data. The clamp is reported as a scripted helper beside the learned chain; inside the training range it changes nothing.
- **Even clamped,** the place put only 39 of 56, 74 of 159 and 85 of 141 of the modules more than 3 mm off along the pads (unload seeds 0, 1, 2), where the script place put 55, 159 and 141.
- **Found by the same work** (section 10.1 there): a learned grip recorded no in-hand belief, so after a learned unload the locked place would have been handed the module's true place in the hand, while the scripted cell's place works from its grasp's belief. Learned grips now record the belief as scripted grasps do (approved 2026-12-10, before the cell's development stage).
- The unload's round 3 was to be judged by the same replay under C, with each place handed the cell's belief at the grip (`grip_belief_mm`; targets 4.3 on `v42-unload-r2`, 2026-12-11). Round 3 trained no seeds (its last pilot was NO-GO), so this replay was never run.

### The cell (Part III)

The v4.2 cell (learned pick, insertion, door and place; the unload, the presentation and the svf scheduler scripted, as in every cell) against the fully scripted fair cell, on the same six final shifts (seeds 2001–2006, 30 modules each, the same hidden truths and testers), run once at the cell lock's commit (`27b1b08`, 2026-12-20). The unload is scripted because its round 3 failed (outcome S), so the cell set is section 16's 13 cells: `fair`, and for each training seed `v42`, `v41style` (only v4.1's door and insertion learned; C4) and `loo_pick` and `loo_place` (the v4.2 cell with one skill scripted; C5) ([v4_2_cell.md](v4_2_cell.md) sections 9 and 16). Each training seed's cells are judged on their own against the same fair shifts. Scored by `scripts/v42_cell_report.py`, committed with the lock before any final result existed. Its integrity checks all passed: one commit, clean trees, the final flag, EGL, the shifts and their truths the same in every cell, each learned slot its seed's lock, each cell's visit times the cell lock's, and every shift's end (each module taken ended judged, not tested or cleared by an operator; no shift timed out).

**Development and the lock.** Running the whole cell found 8 controller bugs that no single-skill test could see; reading the controller around them found 6 more: 14 bugs, with 15 fixes before the lock (the notes below, of 2026-12-12, 2026-12-18, 2026-12-19 and 2026-12-20; [v4_2_cell.md](v4_2_cell.md) sections 17–21). Every fix is in the controller around the skills; no policy changed. I decided each after seeing development data and before any lock; each fix landed with a test. Several development stages were stopped or voided as the bugs were found, five voided in all (`d8505b0`, `e839518`, `4a1e48c`, `d832398`, `a819b22`), and no fit from a void stage is used. The stage after the last fix ran in full at `242ca0d`: for each of the 13 cells, lw shifts on development seeds 4–6 and one svf check shift on seed 7 (reported, not tuned on). The cell lock (`27b1b08`) names the 13 visit-time fits from those shifts; no cell code changed between them. Two matters were reported, not changed (C2's reach and F4, the note of 2026-12-19), and one was disclosed after the lock: four comparison cells' fits lack a drive between testers (the note of 2026-12-20 at the end of this section).

In the tables, rates are rounded to 1 decimal and the differences, paired means and intervals are the report's, to 2 decimals; the bullets below round the differences to 1 decimal, each from the unrounded rates. Cells marked † are the v4.1-style and pick-scripted cells of seeds 0 and 1, which carry the disclosure of 2026-12-20.

| Final shifts 2001–2006 (180 modules per cell) | Fair (all scripted) | v4.2 seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| **Judged modules per hour, pooled (C1)** | 54.7 | **63.7** (+16.3 %) | **66.2** (+20.9 %) | **66.2** (+21.0 %) |
| Shifts above the fair cell (descriptive) | | 5 of 6 | 6 of 6 | 6 of 6 |
| **Modules not tested, REWORK (C2)** | 4 | **0** | **14** | **0** |
| Beside C2: every "not tested" verdict / readable modules never tested | 4 / 4 | 0 / 11 | 14 / 14 | 0 / 11 |
| Judged / not sorted (cleared by an operator) | 176 / 0 | 165 / 15 | 164 / 2 | 169 / 11 |
| Escapes / false rejects | 0 / 6 | 0 / 6 | 0 / 7 | 0 / 6 |
| Sorted correctly against the hidden truth (of judged) | 96.6 % | 96.4 % | 95.7 % | 96.4 % |
| Pick: first tries missed / recovered by the second try / lost to an operator | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 2 | 2 / 2 / 0 |
| Unreadable modules picked: held / failed | 2 / 0 | 2 / 0 | 0 / 2 | 2 / 0 |
| Insertion seated first try | 94.4 % | 94.9 % | 91.0 % | 92.1 % |
| Tray force median / p90 / max (over 50 N), every tray place | 9.1 / 17.4 / 37.5 N (0) | 23.3 / 30.1 / 56.1 N (1) | 21.5 / 26.7 / 53.7 N (1) | 24.2 / 29.8 / 50.5 N (1) |
| Nest force, insertion median / max (over 50 N) | 16.8 / 164.2 N (1) | 20.4 / 1287.5 N (12) | 20.0 / 57.3 N (26) | 19.0 / 1815.0 N (12) |
| Nest force, unload (2 ms) median / max (over 50 N) | 10.4 / 35.6 N (0) | 13.1 / 77.3 N (1) | 8.9 / 34.6 N (0) | 9.8 / 69.4 N (1) |
| Operator interventions (besides tray swaps) | 0 | 15 | 2 | 11 |
| Door moves failed / slams | 0 / 0 | 12 / 39 | 0 / 1 | 0 / 12 |
| Tester utilization | 22.6 % | 27.4 % | 27.8 % | 27.4 % |

| What the learned skills add, per seed (reported, no bar) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| v4.1-style cell (C4): judged per hour; not tested | 56.4; 0 † | 67.7; 3 † | 62.9; 0 |
| v4.1-style minus fair, pooled; paired mean [95 % interval] | +1.65; +3.32 [−7.71, +14.35] † | +13.00; +12.95 [+7.45, +18.45] † | +8.14; +8.15 [+3.39, +12.91] |
| **v4.2 minus v4.1-style (C4)**, pooled; paired mean [95 % interval] | **+7.26**; +5.58 [−9.79, +20.95] † | **−1.55**; −1.53 [−8.46, +5.40] † | **+3.34**; +3.42 [−3.85, +10.68] |
| Robot time saved per judged module, pick + place | 1.96 + 0.74 = 2.70 s | 1.11 + 0.84 = 1.95 s | 1.42 + 1.28 = 2.70 s |
| Pick scripted (C5): judged per hour; not tested; **the learned pick adds**, paired [interval] | 59.1; 0; **+4.54**, +3.85 [−3.98, +11.68] † | 71.1; 2; **−4.88**, −4.82 [−8.95, −0.68] † | 63.8; 2; **+2.43**, +2.42 [−6.26, +11.09] |
| Place scripted (C5): judged per hour; not tested; **the learned place adds**, paired [interval] | 67.4; 1; **−3.77**, −3.70 [−11.82, +4.42] | 69.4; 3; **−3.16**, −3.12 [−7.33, +1.09] | 62.8; 1; **+3.39**, +3.28 [−3.37, +9.93] |
| Median job time, learned / scripted: pick; place | 4.65 / 6.8 s; 6.45 / 7.95 s | 4.85 / 6.8 s; 6.4 / 7.95 s | 5.1 / 6.9 s; 6.4 / 7.95 s |

The paired columns are C4 (b): the six per-shift differences in judged modules per hour, their mean and the 95 % t-interval (mean ± 2.571 · sd / √6), approved on 2026-12-12 as descriptive, not a bar. † These cells plan one or two drives between testers with svf's fallback (the disclosure of 2026-12-20 at the end of this section), which could lower their rates. If it did, the true C4 and the learned pick's C5 for seeds 0 and 1 would be lower than shown, and the v4.1-style cell's lead over the fair cell (the "v4.1-style minus fair" row) higher, by an amount not known.

- **C1 is met by every seed; C2 is met by seeds 0 and 2 and missed by seed 1.** With the learned pick, insertion, door and place, the cell judged +16.3 / +20.9 / +21.0 % more modules per hour than the fully scripted cell on six held-out shifts, higher on 5 / 6 / 6 of the six. C1 is a point comparison, as clarified before any final result: the pooled rate is higher, which is not a test of the difference. Seeds 0 and 2 left no module untested, against the fair cell's 4; seed 1 left 14, 10 not seated and 4 whose test was not running. In seed 1's v4.2 cell the learned insertion failed 26 times, each over the 50 N damage limit; in the same cell with the pick scripted it failed none that way. A test was not running in every seed-1 cell (2–4 each), and in no other cell. *Found after the results (descriptive; from the final result files and one replay of shift 2001 outside the repository; not a result, and no number or verdict changes):* all 26 of those failures were damage aborts at the pneumatic tester (TC), 1.4 s into the insertion at 50–57 N: 16 first attempts, each a single impact spike, which came with seed 1's learned pick holding some TC modules at about +3.4 mm in the hand, at the top of its training band, so the insertion met the nest during its fast approach; and 10 second attempts at the same modules, after the unjam's re-grip. As far as the insertions go, the v4.2 cell differs from `loo_place_seed1` (the same pick, insertion and door, which failed fewer insertions the same way) only through different sensing noise after each shift's first place, so the gap between those two cells is not shown to be an effect of the learned place. Why second attempts at the same modules failed again so often is unexplained.
- **What the learned pick and place add (C4, reported, no bar).** The v4.1-style cell runs the same shifts with only v4.1's learned door and insertion; the pick and the place are its speed-matched scripts. It judges 56.4 / 67.7 / 62.9 per hour, +1.7 / +13.0 / +8.1 above the fair cell (beyond the six shifts' noise for seeds 1 and 2, within it for seed 0). The v4.2 cell differs from it by +7.3 / −1.5 / +3.3 per hour, so for seeds 1 and 2 the v4.1-style cell's lead over the fair cell is larger than this difference, and for seed 0 it is smaller. Shift by shift the difference averages +5.58 / −1.53 / +3.42, and its 95 % interval over the six shifts contains 0 for every seed (the table above), so on six shifts the difference is within the shifts' noise. For seeds 0 and 1, the v4.1-style cell plans one or two drives between testers with svf's fallback (the note of 2026-12-20 at the end of this section): if that lowered its rate, those two seeds' C4 would read high, and the v4.1-style cell's lead over the fair cell low, by an amount not known. Alone, each skill is 1.45–2.35 s faster than its script; in the cell they save 2.70 / 1.95 / 2.70 s of robot time per judged module.
- **Which skill moves the cell (C5, leave one out, reported, no bar).** Swapped back to its script one at a time, the v4.2 cell differs from the cell with the pick scripted by +4.5 / −4.9 / +2.4 per hour, and from the cell with the place scripted by −3.8 / −3.2 / +3.4. By the rule fixed before the final shifts, a skill moves the cell only if what it adds is positive for every seed with each paired interval above 0. Neither does: not shown on 6 shifts (`C5_verdict`). For seed 1 the learned pick costs the cell: the cell with the pick scripted judges 4.9 per hour more (paired 95 % interval of the difference −8.95 to −0.68, below 0). The pick's C5 for seeds 0 and 1 carries the same disclosure (the note of 2026-12-20 at the end of this section): if the handicap lowered the pick-scripted cell's rate, the learned pick would look better than it is, so seed 1's true cost would be larger, not smaller. The two rows need not add up to C4's difference: the skills share the robot's time, and the scheduler plans around both.
- **The force watches (lessons 1 and 2 of the README).** The learned place's p90 tray force was 30.1 / 26.7 / 29.8 N in the v4.2 cells against the fair cell's 17.4 N, with 1 / 1 / 1 places over 50 N against none. The learned insertion is v4.1's in every cell but the fair one. It went over 50 N on 12 / 26 / 12 insertions in the v4.2 cells, against 1 / 0 / 10 in the v4.1-style cells and 2 / 0 / 15 in the pick-scripted cells, where it follows the scripted pick, and 1 for the fair cell's search. So for seeds 0 and 1 the learned pick's grasps go with harder insertions; for seed 2 they do not. The maxima, up to 1815 N in these cells (1863.5 N in seed 2's place-scripted cell), are single contact spikes in the simulator during jams. The unload's 2 ms watch, the same scripted compliant pull in every cell, went over 50 N once each in the seed-0 and seed-2 v4.2 cells (77.3 and 69.4 N), never in the fair cell, and up to 420.0 N in the seed-2 v4.1-style cell.
- **The learned pick in the cell.** It missed 0 / 2 / 2 first tries in the v4.2 cells, every one on an unreadable module and none on a readable one; the details are in the note of 2026-12-12 below.
- **Unreadable modules.** Each cell picked 2; the learned pick held 2 / 0 / 2 of them, the fair cell's scripted pick 2 of 2 (the note of 2026-12-18 below).
- **Operators** stepped in 15 / 2 / 11 times in the v4.2 cells against none in the fair cell (besides tray swaps). Seed 0: 7 modules jammed in the nest, 4 fallen at the PASS tray, 3 doors that would not open, 1 module that fell out of the nest. Seed 1: 2 failed picks, both unreadable modules. Seed 2: 11 jammed in the nest. Pooled over all 13 cells the clears were: jammed in the nest 54, fallen at the PASS tray 12, a door that would not open 11, a failed pick 4, fallen out of the nest 2, fallen at the REWORK tray 1; tray swaps, which are routine, 228. Every jam was in a cell with v4.1's learned insertion; the fair cell's search had none. Every fall at the PASS tray was in one of the two seed-0 cells with the learned place (4 and 8). No module was knocked out of the FAIL bin or of a nest, and no insertion ended for want of a wrist turn (`no_key_turn`), in any cell.
- **F6 in the final shifts** (descriptive): its second unload, kept as fixed, ran 21 times over the 13 cells and held none (counted from the final result files by `scripts/v42_fix_paths.py` at `v42-fixcounts` `081cb16`).
- **The learned place in the cell.** In the v4.2 cells 160 / 177 / 168 learned places succeeded. Seed 0's left 4 modules fallen at the PASS tray, and put 5 of its 9 tray places from hand-offs more than 3 mm off; seeds 1 and 2 had no tray place from such a hand-off. Into the FAIL bin, every learned place succeeded at every fill except seed 0's 4 of 6 into an empty bin (`fail_bin_by_fill`). *Found after the results (descriptive; from replays of two of the three failures and a probe of the locked place in its own environment on development hand-offs, all outside the repository; not a result, and no number or verdict changes):* in both replayed failures (`v42_seed0` shift 2001 and `loo_pick_seed0` shift 2003) the place never asked to let go while the interlock allowed it. In one it asked three times in its first steps, with the module believed 12–17 cm above the rim, where the interlock refuses a release; in the other it never asked. It then held the module over the bin until the slot set it down. Both had been handed an in-hand belief of z −1.62 mm, the module believed about 1.6 mm further up in the fingers than the hand-off's reference, deeper than about 97 % of the final pool's hand-offs. In the probe (the locked seed-0 place, 32 episodes into an empty bin), it failed the same way on all 3 hand-offs with belief z at or below −1.58 mm and succeeded on all 29 at −1.45 mm or above. That points to a weakness of the learned place on part of its own training range, not to a bug in the cell. The threshold was found by looking at 5 failures in all, so it describes these cases and is not a tested rule. That all three failures were tester-C modules is likely chance: about 10 % of the final pool's TA and TC hand-offs have a belief z at or below −1.5 mm, and none of TB's.

*Noted 2026-12-12 (my decisions; no target changed, the paragraph above is left as written):* two things to report, whatever the final shifts show (`docs/v4_2_cell.md` section 17 on `v42-cell`):
- **The first development stage is void.** It was launched at `v42-integration` `d8505b0` on 2026-12-12, and in it the cells with the learned pick jammed: after a single failed pick, every later fetch failed at the conveyor until the shift's time cap. The cause was a v4.1 bug (`26be629`). After a failed pick the controller indexed the belt while the missed module still stood at the pick point, and it never indexed again once an operator had cleared it. No committed shift, v4.1's included, had a failed pick, so no reported result went through it. The fix indexes the belt again after the operator, with a regression test. I also approved four more recovery fixes from an audit of the controller, each for a case that left a module unaccounted for or stalled the belt for good:
  - a door that will not re-open on a module: an operator now clears it;
  - a door that will not close: the module goes to REWORK as not tested, or is cleared;
  - a module knocked out by an opening: the controller takes it out from its own record of the tester;
  - a belt that stops short of the pick point: it is indexed once more.

  With all five, every module taken ends sorted, not tested or cleared by an operator. Only the first recovery path appears in a committed result: in 4 of v4.1's learned seed-0 final shifts, a door that would not re-open left a module in a blocked tester. v4.1's report already counts those modules as not sorted (operator cleared), neither judged nor not tested. The development stage reruns in full at the fixed commit, the fair cell included. The void files are kept outside `results/` as diagnostic evidence only.
- **The learned pick's second try is reported.** The pick slot's retry is as defined before the cell ran: let go, try once more, then an operator. I kept it without amendment on 2026-12-12. On its one-shot set the locked pick held 300 of 300 per seed with no knocks. In the void development shifts, though, it missed 5 of 86 first tries (`v42_seed0` 2 of 57, `v42_seed1` 3 of 29): 4 were knocked, all on drawer (TB) picks, and 1 was not held, on an unreadable module. The second try recovered none of them, ~~because a knocked module is outside the policy's training~~. *Corrected 2026-12-18 (`docs/v4_2_cell.md` section 20 on `v42-cell`; the rest of this note is left as written): that explanation is withdrawn. The second try had been given the wrong input: the controller passed it no tester, the input of an unreadable module's pick (right only for the unreadable module's miss), so the learned pick's second try had no tester and no belief of the nest, which is not the task it was trained on. The count stands, but it says nothing about whether the pick recovers a knocked module. Since `2faa0e4` (with a regression test) the second try is for the tester the first try was for; in a development check (`v42_seed1`, development seed 4, every first try withheld; not a result) the second tries held 0 of 4 without the fix and 4 of 4 with it.* The fair cell's scripted pick missed 0 of 120. These are void numbers, a count and not a rate, since each jammed shift stopped picking at its failed pick. A failed pick goes to an operator: it is neither judged nor counted as not tested (C2), but it costs throughput (C1) and shows in C3 (operator interventions, failures by stage). The final shifts' numbers (C3): the learned pick missed 0 / 2 / 2 first tries in the v4.2 cells (`failures_by_stage.pick`), and its second try recovered 0 / 0 / 2; 0 / 2 / 0 modules went to an operator ("pick failed"). By the tester the module was picked for, every first try missed was on an unreadable module picked for the FAIL bin; on the lid (TA), drawer (TB) and pneumatic (TC) testers it missed none (`pick_failures_by_tester`). Of every failed try, first and second, none knocked the module, and 0 / 4 / 2 did not hold it (`learned_skills.pick.failures`). The same learned pick in the place's leave-one-out cells missed the same 0 / 2 / 2, on the same unreadable modules. The fair cell's scripted pick missed none, and the scripted pick in the pick's leave-one-out cells none. The void stage's first-try misses, mostly knocked drawer modules, did not recur on these shifts; they remain a diagnostic, not a rate.

*Corrected 2026-12-18 (the note above is left as written):* v4.1's report does count those four modules as not sorted, neither judged nor not tested, but no operator cleared them, whatever the report's row label "not sorted (operator cleared)" says. v4.1's cell had no branch to clear them, so they have no operator event, cost no shift any operator time and are not among seed 0's operator interventions (see the correction of 2026-12-18 in the v4.1 section above). With the fix each would be cleared by an operator and counted as an operator intervention (C3); their counts in C1 and C2 are the same either way.

*Noted 2026-12-18 (my decisions of 2026-12-13, after seeing the development stage rerun at `v42-integration` `e839518` and before any lock; no target, lock, set or cell definition changed, the paragraphs above are left as written):* two more cell changes and one finding to report, whatever the final shifts show (`docs/v4_2_cell.md` sections 18 and 19 on `v42-cell`). The development numbers behind them are in that document; they are development data, not results.
- **The visit-time fit estimates a PASS-tray drive never logged.** Each cell's fit of its visit times needs a drive from the PASS tray to every tester, but the robot drives from the tray only in the end-of-shift drain, so a clean shift can leave such a drive never logged, and the fit then refused. Such a drive is now estimated from the cell's own logged PASS-tray and vision-stop drives at the nearest rail distance, corrected by the rail-time difference, and listed among the fit's estimates; a drive it cannot estimate is refused with the reason. A fit whose drives were all logged is unchanged, the fair cell's included (`d343b0d`, generalised in `f526073`).
- **After a learned place, the arm returns to the carry posture.** The learned place's episode ends over the pocket with the arm off the carry posture, and the controller only raised the hand after it, so the next learned pick, trained from the carry posture alone, started from a pose it had not been trained from. It was an integration bug: every scripted place already ends in the carry posture. The controller now brings the arm there after a learned place with the hand empty, with a regression test (`a79c764`). It changes the cells with the learned place; the fair cell, the v4.1-style cell and the cells with the scripted place are unchanged.
- **Unreadable modules are still picked, and the learned pick was never trained on one.** A module the scanner cannot read is picked for the FAIL bin like any other. In development the learned pick failed on such modules for some seeds. This is real behaviour of the cell, reported and not changed. The final shifts' numbers: each cell picked 2 unreadable modules (shifts 2002 and 2003; `unreadable_picks`). The learned pick held 2 / 0 / 2 of them in the v4.2 cells, seed 2 both at its second try; the fair cell's scripted pick held 2 of 2. An unreadable module the pick fails goes to an operator ("pick failed"): it is neither judged nor counted as not tested, and it costs the shift the operator's clear. The pick's training feeder never presented an unreadable module, so its one-shot set never tested one; seed 1 fails them in the cell, and seeds 0 and 2 do not, though seed 2 only at its second try.

  The development stage is rerun in full at the new commit; the `e839518` fits are not used for the cell lock.

*Noted 2026-12-19 (my decisions of 2026-12-18 and 2026-12-19, after seeing development data and before any lock; no target, bar, lock, set or cell definition changed, the paragraphs above are left as written):* eight controller fixes and two matters to report, whatever the final shifts show ([v4_2_cell.md](v4_2_cell.md#21-change-of-2026-12-19-four-controller-fixes-found-by-a-bug-hunt-before-the-lock) section 21 on `v42-cell`). They are integration bugs, found once the learned skills ran inside the cell, most of them reached through a learned skill's misses, which send the controller down recovery paths that the tests and the earlier development stages had not exercised. Every fix is in the controller around the skills (`control/`); no policy changed. The development numbers behind them are in that section; they are development data, not results.
- **A tester's latch was never released (F1).** A lid or drawer latches when it is pushed shut fast, and only a finished test, a reset or the pneumatic tester's open signal released it; no door actor can open a latched tester. So a tester whose test faulted under a latched lid or drawer, or whose failed open left it pushed shut and latched again, was blocked for the rest of the shift. The controller now releases the latch of a tester that is latched and not running a test before every door attempt, as the pneumatic tester's open signal does; a running test is never released. The bias fell on the cells with the learned door. v4.1's cell very likely had the same bug, from replays outside the repository, not confirmed from committed data (the v4.1 section's notes of 2026-12-19); v4.1's results are not rerun.
- **Recovery paths that started a skill outside its training, skipped the retry its contract gives, or that F1 had hidden (F2, F5, F6 and `f85f4ef`).** To take a module back from a faulted drawer test, the controller re-opened the drawer from a stale belief of its nest, so the door's hand-over started outside its training range (F2: it now measures the tester first). The pick's second try did not start facing the infeed, as the learned pick was trained to (F5: the base turns back to the infeed first). In the path for a module that will not seat, the final unload got no second try, against the unload slot's contract (F6). And once F1 made them reachable, two unloads could be sent for a module knocked off a drawer's tray, out of the hand's reach (`f85f4ef`: an operator clears it and no unload is sent).
- **FAIL-bin accounting (`63eaaf9`, `c11875b`).** A module placed in the FAIL bin and later knocked out of it by another drop stayed counted as sorted. It is now cleared by an operator (C3) and is no longer counted as judged (C1), and the bin comes to rest before the shift's last check, so a module knocked out by the shift's last drop is caught too. This falls mostly on the cells with the scripted place, the fair cell included.
- **An exception from v4.1 that a change of timing exposed (`906e2ac`).** When an unjam left a module held on its side, the insertion's aim (unchanged since v4.1) raised an exception that ended the shift. It had never fired before; F5's fix changed one development shift's timing, which exposed it. It is not F5's bug. Such a module is now a failed insertion: it goes to REWORK as not tested (C2), or is cleared by an operator if the regrasp let go of it.

~~Each fix has a regression test that failed before the fix and passes after it~~ *(corrected 2026-12-22: each fix landed with a test, but not every test failed before its fix: three of `654d073`'s tests are guards that pass before and after it, that a running test stays latched, that there is never a third unload, and that no unload is sent for a module knocked off a drawer; [v4_2_cell.md](v4_2_cell.md) section 21)* (`tests/test_cell_recovery.py`). Shifts that take none of the changed branches were checked to be unchanged: for each set of fixes, on one or two short shifts (4 to 10 modules) on throwaway development seeds, the whole shift result (every record, event and KPI; wall-clock fields and the two new KPIs aside) was identical with and without them, for the fair cell and for a cell with learned skills. That is a check of those shifts, not a proof for every shift.

Two matters are reported, not changed (my decisions of 2026-12-18). The learned place was trained on an empty FAIL bin, and the cell empties the bin only when it is full; with three modules already in it, the place does worse for seeds 0 and 2 (seed 1 did not, in a probe of 12 episodes per seed), partly because the cell's idealised drops at the bin's centre stand as a column at the place's release limit. The bin, its drop and its capacity stay as they are, and the place's success in the FAIL bin is reported by the bin's fill, seed by seed. C2 stays as pre-registered; beside it the report shows two descriptive columns with no bar (every module judged not tested, and readable modules never tested), since an operator clear drops a module out of C2.

Every fix to the cell's code, these and those of the notes above, voids the development stage run before it; that stage is rerun in full at the fixed commit, every cell including the fair cell, as section 17 of that document requires, and no fit from a void stage is used for the cell lock. Five development stages have been voided this way, at `v42-integration` `d8505b0` (section 17's fixes), `e839518` (sections 18 and 19), `4a1e48c` (section 20), `d832398` (the bug hunt's fixes and `63eaaf9`) and `a819b22` (`f85f4ef`, `c11875b` and `906e2ac`). The next runs at `242ca0d`, which has every fix. *(Updated 2026-12-22: it ran in full at `242ca0d`, and the cell lock `27b1b08` names its fits.)*

*Noted 2026-12-20 (no number or verdict changed; the notes above are left as written):* counted once for the whole development, running the cell found **eight controller bugs**: the conveyor's index after a failed pick (`3bac74a`, section 17), the arm left off the carry posture (`a79c764`, section 19), the second try told no tester (`2faa0e4`, section 20), and in section 21 F1, F2 and F6 (`654d073`), a module knocked out of the FAIL bin left counted as sorted (`63eaaf9`), and the insertion's aim ending a shift (`906e2ac`). Reading the controller found **six more**: section 17's four audit fixes (`8d2506c`, `f320c13`, `f55e23e`, `4111e38`), and in section 21 F5 (`654d073`) and `f85f4ef`. With `c11875b`, which completes `63eaaf9`'s end-of-shift check, that is fourteen bugs and fifteen fixes from the first development stage to the cell lock.

**Disclosed 2026-12-20, after the cell lock: four comparison cells plan a drive between testers with svf's fallback.** The svf scheduler plans each visit from the cell's fitted visit times. In 4 of the cell lock's 13 fits (`27b1b08`), a drive between two testers never occurred in the development shifts the fit was built from: TB→TA in `v41style_seed0` and `loo_pick_seed0`, and both TA→TC and TB→TA in `v41style_seed1` and `loo_pick_seed1`. For a drive missing from the fit, v4.2's svf (`TestCellController.visit_time`) uses a fallback: the cell's longest drive from the PASS tray, 7.05–7.575 s in these four cells. The drives between testers that the lock does fit take 1.5–2.45 s, and when these four cells' own svf check shifts (seed 7) made the missing drives, once each, TB→TA took 1.5 s and TA→TC 2.45 s. The rail move itself always takes its real time. Only svf's planning is affected: it sees these moves as about 5 s longer than they are, so it may choose a different visit, roughly once per shift. These four cells are the ones subtracted in C4 (the v4.2 cell minus the v4.1-style cell) and in the learned pick's C5 (the v4.2 cell minus `loo_pick`) for training seeds 0 and 1. If the handicap lowers their throughput, C4 and the pick's C5 for those seeds are biased upward, toward a larger gain for the v4.2 skills. Its size in these physics shifts is not known. The fair cell, the v4.2 cells, the `loo_place` cells and every seed-2 cell have every drive between testers in their fits, so C1, C2, the place's C5 and all of seed 2's results are not affected. This was found on 2026-12-20, after the lock and while the final shifts were running. Because the lock is pre-registered, v4.2's cells, visit times and code are left as they were, and every v4.2 number is reported as it came. v4.3 has corrected its own model in a dated decision of 2026-12-20, made before any v4.3 data. v4.3's physics check keeps v4.2's svf unchanged, as the baseline v4.2 ran. The effect could be measured later, for example by running v4.3's cell model on these four cells' final-shift seeds with and without the fallback, or by a separately labelled physics run of the four cells with the drives filled in. Neither is planned.

**Disclosed 2026-12-22, after the final results: after a learned pick, the cell recorded the in-hand belief late.** The design takes a grip's in-hand belief at the TCP when the fingers close ([v4_2_cell.md](v4_2_cell.md) sections 10.1 and 11). For a learned pick the cell took it when the grasp assist locked the module to the hand, the cell's `grip_steps` (12 control steps, 0.6 s) after the policy's close command (`CellPickEnv._grip`, then `TestCellController._on_attach`, at `27b1b08`). The learned pick goes on moving the hand through those 0.6 s with the module already held, and the belief is computed from the camera's point on the belt and the hand's later pose, so it is off by the hand's travel. In a replay of one seed-0 shift outside the repository (shift 2001, all 24 learned picks) that was 4.9–13.1 mm along the fingers, while the scripted grasps, which hold the hand still while the fingers close, were within 0.42 mm. For seeds 1 and 2 it is mostly along the pads: 6.0–9.7 mm on the 12 learned picks in a replay of part of one seed-1 shift (2.4–6.7 mm along the fingers), and 9.9–12.7 mm in seed 2's four places below (0.2–0.3 mm along the fingers). Scripted picks and grasps are not affected, and no v4.2 cell runs a learned unload. Every tested module is gripped again by the scripted unload, which records a fresh belief, so a learned pick's belief reaches a place only for an unreadable module, which goes from the pick straight to the FAIL bin: 8 places in the final shifts, 2 in each of `v42_seed0`, `v42_seed2`, `loo_place_seed0` and `loo_place_seed2` (seed 1's learned pick held none of its unreadable modules). All 8 landed, so this does not change any outcome, any C1–C5 number or verdict, or any headline number. It does inflate the report's descriptive table of the place hand-off's in-hand belief error (horizontal, truth minus belief; `results/v4/v42_cell/final/report.md`). Those 8 places read 4.64–12.67 mm there, against 0.26–1.98 mm for the same modules after the scripted pick in the fair, pick-scripted and v4.1-style cells. They are the maxima of the rows `v42_seed2` (12.67 mm), `loo_place_seed2` (11.58) and `loo_place_seed0` (5.62), and 2 of the "over 3 mm" count in each of the four rows (13, 2, 4 and 2 for `v42_seed0`, `v42_seed2`, `loo_place_seed0` and `loo_place_seed2`). Recomputed from the final result files with those 8 places left out (not a corrected measurement), the three maxima would be 2.35, 2.15 and 3.73 mm in the same order and the four counts 11, 0, 2 and 0. `v42_seed0`'s maximum (7.29 mm, a tray place), every row's tray columns and the counts this write-up quotes (tray places from hand-offs more than 3 mm off) are unchanged, and no row's median or p90 moves by more than 0.05 mm. Section 13.1 of [v4_2_cell.md](v4_2_cell.md), which says the belief is exact along the fingers, is corrected there. It is not fixed in v4.2: the code is locked at `27b1b08` and the results are final, so v4.2's cells, code and numbers stay as they came. A fix is prepared outside the repository for a later release.

*Noted 2026-12-29 (a development reading made after the release; no number or verdict changed, and the paragraph above is left as written):* seed 2's error can be larger than the 9.9–12.7 mm above. In a replay of the first 200 s of one development shift (seed 61, code `27b1b08`), its five learned picks were off by 15.6–18.1 mm along the pads and 2.8–21.6 mm along the fingers.

## v4.3: a learned scheduler for the test cell


**v4.3 missed its target.** It learns the cell's last rule: which tester the robot serves next, and what it loads there. The target was a tie with each cell's bar. On the final set, S-45 is a miss for all three seeds; S-v43 is a tie for seeds 0 and 2 and a miss for seed 1. Averaged over the seven cells, every seed is within 0.5 % of the bars, and behind them, in both scenarios. No choice was invalid.

The presentation and the unload stay scripted. In physics, the learned skills carry C1, and C6 is the scheduler's own number ([v4_3_plan.md](v4_3_plan.md) section 8).

**How it is judged** ([v4_3_targets.md](v4_3_targets.md) section 5, committed before training; the verdict rule decided by the user on 2026-12-19, before any v4.3 data and before the targets' approval, U9). In the cell model, on the final set (2,000 shifts of 30 modules and 2,000 of 40, the same shifts for every policy), each training seed against each evaluation cell's bar: the best of svf, lw, srt, ect and svf without one tester on the development set, fixed before training (decision 4). The per-shift difference is 100 (policy / bar − 1) % in judged modules per hour. S1: the mean paired difference's 95 % t-interval's lower end above −0.5 %, and the share of the differing shifts that are worse not significantly above 55 % (one-sided exact binomial test at 2.5 % on the shifts that differ; with 4,000 differing shifts, 2,263 or more worse misses); the exact two-sided sign test is reported. S2 (the win): the mean at least +0.5 %, its 95 % interval wholly above 0. S3: skipped retests per shift no more than the bar's + 0.05. **The binding unit is no cell worse, the win pooled** (`hybrid`, decided by the user on 2026-12-19, superseding every cell of 2026-12-11). Per seed and judged scenario: **win** (S1 and S3 in every cell, and S2 and S3 pooled over the cells), **tie** (S1 and S3 in every cell, no pooled S2), **miss** (S1 or S3 fails in any cell). Each cell's own S1-S3 and verdict (Table 7.1), the every-cell verdict (a win only if every cell wins) and the pooled verdict (every cell and both lengths together; its S1 reported, not part of the verdict) are reported beside it (Table 7.2), never as the verdict.

### The bar and the training (development readings, not results)

**Table 5.2, the bar per cell,** the best of seven candidate rules on 1,000 development shifts per cell, in judged modules per hour. "noA" and "noB" are svf without tester A or B. Every rule's figures (Table 5.1) are in [v4_3_targets.md](v4_3_targets.md), section 3 and Appendix A.

| Cell | S-45 bar | S-v43 bar (5 % false fails) |
|---|---|---|
| fair | svf-imm-noA, 56.477 (+2.64 % on svf-imm) | svf-imm, 38.095 |
| v42_seed0 | svf-imm-noB, 71.895 (+0.99 %) | svf-imm, 42.097 |
| v42_seed1 | svf-imm-noA, 67.750 (+0.36 %) | svf-imm, 40.781 |
| v42_seed2 | svf-imm-noB, 71.499 (+0.49 %) | svf-imm, 42.024 |
| v41style_seed0 | svf-imm-noA, 66.688 (+0.14 %) | svf-imm, 41.097 |
| v41style_seed1 | svf-imm, 70.099 | svf-imm, 41.931 |
| v41style_seed2 | svf-imm-noB, 67.810 (+1.38 %) | svf-imm, 40.563 |

`svf-bat` was measured but was not a candidate. It holds retests back until the buffer is full or the belt is empty. In S-v43 it was 0.60–0.77 % ahead of svf-imm on these shifts, and skipped 0.29–0.35 retests per shift against svf-imm's 0.002–0.008, more than S3 allows. The candidates were fixed on 2026-12-10 ([v4_3_plan.md](v4_3_plan.md) section 12, decision 4), before these baselines ran on 2026-12-20. The [headroom check](v4_3_headroom.md) of November had already found that the `bat` rules gain by skipping retests, and left them out when naming the best rule.

**Table 6.1, the development readings.** They steered the rounds and are not results. Each is the mean against the bars over the seven cells, with its 95 % interval.

| Round | Seed | S-45 | S-v43 (5 %) |
|---|---|---|---|
| 1 | 0 | miss, −1.11 % (−1.16 to −1.05) | miss, −0.80 % (−0.84 to −0.75) |
| 1 | 1 | miss, −0.48 % (−0.54 to −0.43) | miss, −0.74 % (−0.79 to −0.70) |
| 1 | 2 | miss, −0.54 % (−0.59 to −0.48) | miss, −0.97 % (−1.02 to −0.92) |
| 2b | 0 | miss, −0.47 % (−0.52 to −0.41) | tie, −0.16 % (−0.20 to −0.13) |
| 2b | 1 | miss, −0.33 % (−0.38 to −0.28) | tie, −0.16 % (−0.20 to −0.13) |
| 2b | 2 | miss, −0.33 % (−0.38 to −0.27) | tie, −0.12 % (−0.16 to −0.09) |
| Raw-observation ablation of 2b | 0 | would miss, −2.67 % (−2.73 to −2.61) | would miss, −0.27 % (−0.31 to −0.23) |

- **Round 2b was chosen after round 1's readings,** not registered blind. The registered round 2 was voided when the machine ran out of memory; no run finished and no reading was taken ([v4_3_plan.md](v4_3_plan.md) section 13, 2026-12-22).
- **What round 2b changed:** each seed continued from its own round-1 policy for 5 M more steps, with a learning rate falling from 3e-4 to 1e-6. The judged policy is the equal-weight average of six checkpoints, from 2.5 to 5 M steps. Averaging was chosen because it had helped round 1's policies on validation shifts. Read for description only, round 2b's final checkpoints miss S-45 for every seed and S-v43 for seeds 0 and 1 ([v4_3_round2b_readings.md](v4_3_round2b_readings.md)).
- **A third round was allowed and not used,** knowing these readings.
- **The ablation** (one seed, no bar) does not see the expected visit times. It trained for 5 M steps from scratch and the locked policies for 10 M, so the difference is not the observation's alone.

![Each rule against svf per cell on the development set](figures/v43_fig5_1.png)

*Figure 5.1. Development readings: each rule and search against svf-imm, per cell. The star is the bar.*

![Round 2b's learning curves against svf](figures/v43_fig6_1.png)

*Figure 6.1. Development readings: round 2b on the validation stream, against svf-imm, not the bar.*

### The model one-shot: the result

**Table 7.1, the binding unit: no cell worse, the win pooled.** Per seed and judged scenario, the verdict, the cells that fail S1 or S3 (any one makes a miss), the weakest cell's S1 (a failing cell first, then the lowest lower end of the interval) and the pooled S2 and S3 (both make a win when no cell fails).

| Seed | Scenario | Verdict (binding) | Cells failing S1 or S3 | Weakest cell (its bar) | Its S1: mean against the bar (95 % interval); the differing shifts worse (p against 55 %; two-sided p) | Pooled: mean against the bars (95 % interval) | Pooled skipped retests per shift, policy / bars | Pooled S2 / S3 |
|---|---|---|---|---|---|---|---|---|
| 0 | S-45 | **miss** | fair, v42_seed2, v41style_seed0, v41style_seed2 | fair (svf-imm-noA) | −1.72 % (−1.74 to −1.70); 98.6 % worse, p < 0.001 against 55 %; two-sided p < 0.001 | −0.47 % (−0.49 to −0.44) | 0.0000 / 0.0000 | missed / met |
| 0 | S-v43 (5 %) | **tie** | none | v41style_seed1 (svf-imm) | −0.23 % (−0.28 to −0.18); 55.9 % worse, p 0.132 against 55 %; two-sided p < 0.001 | −0.14 % (−0.16 to −0.13) | 0.0022 / 0.0020 | missed / met |
| 1 | S-45 | **miss** | v42_seed0, fair, v42_seed2, v41style_seed0, v41style_seed2 | v41style_seed2 (svf-imm-noB) | −0.79 % (−0.82 to −0.77); 83.4 % worse, p < 0.001 against 55 %; two-sided p < 0.001 | −0.32 % (−0.34 to −0.29) | 0.0000 / 0.0000 | missed / met |
| 1 | S-v43 (5 %) | **miss** | v42_seed1 | v42_seed1 (svf-imm) | −0.24 % (−0.30 to −0.19); 57.2 % worse, p 0.004 against 55 %; two-sided p < 0.001 | −0.15 % (−0.17 to −0.13) | 0.0053 / 0.0020 | missed / met |
| 2 | S-45 | **miss** | fair, v42_seed1, v42_seed2, v41style_seed0, v41style_seed2 | v41style_seed2 (svf-imm-noB) | −0.78 % (−0.81 to −0.76); 83.3 % worse, p < 0.001 against 55 %; two-sided p < 0.001 | −0.335 % (−0.36 to −0.31) | 0.0000 / 0.0000 | missed / met |
| 2 | S-v43 (5 %) | **tie** | none | v42_seed1 (svf-imm) | −0.19 % (−0.24 to −0.14); 55.6 % worse, p 0.253 against 55 %; two-sided p < 0.001 | −0.13 % (−0.15 to −0.12) | 0.0018 / 0.0020 | missed / met |

**Table 7.1, each cell** (4,000 paired shifts each; skipped retests per shift, policy against the bar's). A cell's S1 and S3 decide a miss; its own verdict is reported.

| Seed | Scenario | Cell | Bar | Mean against the bar (95 % interval) | Shifts better / worse (the differing shifts worse, p against 55 %; two-sided p) | Skipped retests per shift, policy / bar | S1 / S2 / S3 | Cell's verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | S-45 | fair | svf-imm-noA | −1.72 % (−1.74 to −1.70) | 54 / 3,945 (98.6 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 0 | S-45 | v42_seed0 | svf-imm-noB | −0.28 % (−0.36 to −0.21) | 1,805 / 2,195 (54.9 % worse, p 0.570 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 0 | S-45 | v42_seed1 | svf-imm-noA | −0.10 % (−0.22 to +0.02) | 1,837 / 2,161 (54.1 % worse, p 0.889 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 0 | S-45 | v42_seed2 | svf-imm-noB | −0.29 % (−0.36 to −0.23) | 1,570 / 2,428 (60.7 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 0 | S-45 | v41style_seed0 | svf-imm-noA | −0.09 % (−0.17 to −0.01) | 1,673 / 2,326 (58.2 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 0 | S-45 | v41style_seed1 | svf-imm | 0.00 % (0.00 to 0.00) | 0 / 0 (no shift differs) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 0 | S-45 | v41style_seed2 | svf-imm-noB | −0.79 % (−0.82 to −0.76) | 672 / 3,328 (83.2 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 0 | S-v43 (5 %) | fair | svf-imm | −0.06 % (−0.10 to −0.02) | 1,731 / 2,001 (53.6 % worse, p 0.957 against 55 %; two-sided p < 0.001) | 0.0013 / 0.0015 | met / missed / met | **tie** |
| 0 | S-v43 (5 %) | v42_seed0 | svf-imm | −0.12 % (−0.16 to −0.07) | 1,617 / 1,899 (54.0 % worse, p 0.884 against 55 %; two-sided p < 0.001) | 0.0022 / 0.0015 | met / missed / met | **tie** |
| 0 | S-v43 (5 %) | v42_seed1 | svf-imm | −0.21 % (−0.27 to −0.16) | 1,699 / 2,109 (55.4 % worse, p 0.323 against 55 %; two-sided p < 0.001) | 0.0022 / 0.0022 | met / missed / met | **tie** |
| 0 | S-v43 (5 %) | v42_seed2 | svf-imm | −0.09 % (−0.14 to −0.05) | 1,704 / 1,888 (52.6 % worse, p 0.998 against 55 %; two-sided p 0.002) | 0.0015 / 0.0020 | met / missed / met | **tie** |
| 0 | S-v43 (5 %) | v41style_seed0 | svf-imm | −0.16 % (−0.21 to −0.11) | 1,762 / 2,117 (54.6 % worse, p 0.708 against 55 %; two-sided p < 0.001) | 0.0027 / 0.0027 | met / missed / met | **tie** |
| 0 | S-v43 (5 %) | v41style_seed1 | svf-imm | −0.23 % (−0.28 to −0.18) | 1,689 / 2,142 (55.9 % worse, p 0.132 against 55 %; two-sided p < 0.001) | 0.0025 / 0.0020 | met / missed / met | **tie** |
| 0 | S-v43 (5 %) | v41style_seed2 | svf-imm | −0.14 % (−0.18 to −0.10) | 1,549 / 1,848 (54.4 % worse, p 0.764 against 55 %; two-sided p < 0.001) | 0.0027 / 0.0018 | met / missed / met | **tie** |
| 1 | S-45 | fair | svf-imm-noA | −0.49 % (−0.51 to −0.47) | 458 / 3,538 (88.5 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 1 | S-45 | v42_seed0 | svf-imm-noB | −0.42 % (−0.48 to −0.36) | 1,261 / 2,739 (68.5 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 1 | S-45 | v42_seed1 | svf-imm-noA | −0.12 % (−0.24 to +0.0029) | 1,851 / 2,147 (53.7 % worse, p 0.952 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 1 | S-45 | v42_seed2 | svf-imm-noB | −0.32 % (−0.38 to −0.25) | 1,595 / 2,405 (60.1 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 1 | S-45 | v41style_seed0 | svf-imm-noA | −0.09 % (−0.17 to −0.01) | 1,673 / 2,326 (58.2 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 1 | S-45 | v41style_seed1 | svf-imm | 0.00 % (0.00 to 0.00) | 0 / 0 (no shift differs) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 1 | S-45 | v41style_seed2 | svf-imm-noB | −0.79 % (−0.82 to −0.77) | 663 / 3,337 (83.4 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 1 | S-v43 (5 %) | fair | svf-imm | +0.01 % (−0.03 to +0.05) | 1,861 / 1,928 (50.9 % worse, p 1 against 55 %; two-sided p 0.284) | 0.0030 / 0.0015 | met / missed / met | **tie** |
| 1 | S-v43 (5 %) | v42_seed0 | svf-imm | −0.18 % (−0.24 to −0.12) | 1,819 / 2,167 (54.4 % worse, p 0.794 against 55 %; two-sided p < 0.001) | 0.0055 / 0.0015 | met / missed / met | **tie** |
| 1 | S-v43 (5 %) | v42_seed1 | svf-imm | −0.24 % (−0.30 to −0.19) | 1,553 / 2,078 (57.2 % worse, p 0.004 against 55 %; two-sided p < 0.001) | 0.0040 / 0.0022 | missed / missed / met | **miss** |
| 1 | S-v43 (5 %) | v42_seed2 | svf-imm | −0.18 % (−0.24 to −0.13) | 1,842 / 2,148 (53.8 % worse, p 0.933 against 55 %; two-sided p < 0.001) | 0.0060 / 0.0020 | met / missed / met | **tie** |
| 1 | S-v43 (5 %) | v41style_seed0 | svf-imm | −0.05 % (−0.10 to −0.01) | 1,681 / 1,807 (51.8 % worse, p 1.000 against 55 %; two-sided p 0.034) | 0.0067 / 0.0027 | met / missed / met | **tie** |
| 1 | S-v43 (5 %) | v41style_seed1 | svf-imm | −0.09 % (−0.14 to −0.05) | 1,627 / 1,896 (53.8 % worse, p 0.923 against 55 %; two-sided p < 0.001) | 0.0065 / 0.0020 | met / missed / met | **tie** |
| 1 | S-v43 (5 %) | v41style_seed2 | svf-imm | −0.29 % (−0.35 to −0.24) | 1,733 / 2,239 (56.4 % worse, p 0.043 against 55 %; two-sided p < 0.001) | 0.0055 / 0.0018 | met / missed / met | **tie** |
| 2 | S-45 | fair | svf-imm-noA | −0.51 % (−0.53 to −0.49) | 531 / 3,466 (86.7 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 2 | S-45 | v42_seed0 | svf-imm-noB | −0.29 % (−0.36 to −0.21) | 1,795 / 2,205 (55.1 % worse, p 0.443 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 2 | S-45 | v42_seed1 | svf-imm-noA | −0.40 % (−0.52 to −0.27) | 1,745 / 2,255 (56.4 % worse, p 0.042 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 2 | S-45 | v42_seed2 | svf-imm-noB | −0.28 % (−0.34 to −0.215) | 1,597 / 2,402 (60.1 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 2 | S-45 | v41style_seed0 | svf-imm-noA | −0.09 % (−0.17 to −0.01) | 1,673 / 2,326 (58.2 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 2 | S-45 | v41style_seed1 | svf-imm | 0.00 % (0.00 to 0.00) | 0 / 0 (no shift differs) | 0.0000 / 0.0000 | met / missed / met | **tie** |
| 2 | S-45 | v41style_seed2 | svf-imm-noB | −0.78 % (−0.81 to −0.76) | 668 / 3,332 (83.3 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | **miss** |
| 2 | S-v43 (5 %) | fair | svf-imm | −0.02 % (−0.06 to +0.02) | 1,807 / 1,941 (51.8 % worse, p 1.000 against 55 %; two-sided p 0.030) | 0.0008 / 0.0015 | met / missed / met | **tie** |
| 2 | S-v43 (5 %) | v42_seed0 | svf-imm | −0.14 % (−0.19 to −0.09) | 1,743 / 2,007 (53.5 % worse, p 0.967 against 55 %; two-sided p < 0.001) | 0.0013 / 0.0015 | met / missed / met | **tie** |
| 2 | S-v43 (5 %) | v42_seed1 | svf-imm | −0.19 % (−0.24 to −0.14) | 1,508 / 1,887 (55.6 % worse, p 0.253 against 55 %; two-sided p < 0.001) | 0.0025 / 0.0022 | met / missed / met | **tie** |
| 2 | S-v43 (5 %) | v42_seed2 | svf-imm | −0.15 % (−0.20 to −0.10) | 1,753 / 2,093 (54.4 % worse, p 0.770 against 55 %; two-sided p < 0.001) | 0.0018 / 0.0020 | met / missed / met | **tie** |
| 2 | S-v43 (5 %) | v41style_seed0 | svf-imm | −0.12 % (−0.16 to −0.07) | 1,603 / 1,902 (54.3 % worse, p 0.814 against 55 %; two-sided p < 0.001) | 0.0020 / 0.0027 | met / missed / met | **tie** |
| 2 | S-v43 (5 %) | v41style_seed1 | svf-imm | −0.12 % (−0.16 to −0.08) | 1,569 / 1,873 (54.4 % worse, p 0.760 against 55 %; two-sided p < 0.001) | 0.0015 / 0.0020 | met / missed / met | **tie** |
| 2 | S-v43 (5 %) | v41style_seed2 | svf-imm | −0.20 % (−0.24 to −0.15) | 1,631 / 2,049 (55.7 % worse, p 0.209 against 55 %; two-sided p < 0.001) | 0.0030 / 0.0018 | met / missed / met | **tie** |

**Table 7.2, the every-cell and pooled verdicts**, reported beside the binding one, **not binding**: the every-cell verdict (a win only if every cell wins; the cells' verdicts counted), and the pooled S1-S3 and verdict over the seven cells and both lengths (28,000 paired shifts per scenario, each against its own cell's bar; the pooled S1, with the 55 % margin, is not part of the binding verdict).

| Seed | Scenario | Every-cell verdict | Cells win / tie / miss | Pooled: mean against the bars (95 % interval) | Shifts better / worse (the differing shifts worse, p against 55 %; two-sided p) | Skipped retests per shift, policy / bars | Pooled S1 / S2 / S3 | Pooled verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | S-45 | miss | 0 / 3 / 4 | −0.47 % (−0.49 to −0.44) | 7,611 / 16,383 (68.3 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | miss |
| 0 | S-v43 (5 %) | tie | 0 / 7 / 0 | −0.14 % (−0.16 to −0.13) | 11,751 / 14,004 (54.4 % worse, p 0.979 against 55 %; two-sided p < 0.001) | 0.0022 / 0.0020 | met / missed / met | tie |
| 1 | S-45 | miss | 0 / 2 / 5 | −0.32 % (−0.34 to −0.29) | 7,501 / 16,492 (68.7 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | miss |
| 1 | S-v43 (5 %) | miss | 0 / 6 / 1 | −0.15 % (−0.17 to −0.13) | 12,116 / 14,263 (54.1 % worse, p 0.999 against 55 %; two-sided p < 0.001) | 0.0053 / 0.0020 | met / missed / met | tie |
| 2 | S-45 | miss | 0 / 2 / 5 | −0.335 % (−0.36 to −0.31) | 8,009 / 15,986 (66.6 % worse, p < 0.001 against 55 %; two-sided p < 0.001) | 0.0000 / 0.0000 | missed / missed / met | miss |
| 2 | S-v43 (5 %) | tie | 0 / 7 / 0 | −0.13 % (−0.15 to −0.12) | 11,614 / 13,752 (54.2 % worse, p 0.994 against 55 %; two-sided p < 0.001) | 0.0018 / 0.0020 | met / missed / met | tie |

**Table 7.3, S4 (reported, no bar):** the policy against svf exactly as v4.2 runs it, lw, the best rule picked after the fact on the final set, the 8- and 32-future look-aheads and the offline best (the searches on their subsets: 200, 50 and 200 shifts), per cell, mean paired difference in % (95 % interval); and the share of its choices svf would make (Wilson 95 %). The offline best is an upper bound, not a baseline to beat.

| Seed | Scenario | Cell | vs svf | vs lw | vs the best rule after the fact (which) | vs look-ahead 8 | vs look-ahead 32 | vs offline best | Choices svf would make |
|---|---|---|---|---|---|---|---|---|---|
| 0 | S-45 | fair | +0.88 (+0.86 to +0.90) | +4.65 (+4.62 to +4.67) | −1.72 (−1.74 to −1.70) (svf-imm-noA) | −0.62 (−0.72 to −0.53) | −0.99 (−1.15 to −0.82) | −1.71 (−1.80 to −1.62) | 87.0 % (86.9–87.2 %; 151,897 decisions) |
| 0 | S-45 | v42_seed0 | +0.72 (+0.71 to +0.73) | +6.95 (+6.87 to +7.03) | −0.28 (−0.36 to −0.21) (svf-imm-noB) | +1.15 (+0.82 to +1.48) | +1.24 (+0.55 to +1.93) | −1.82 (−2.03 to −1.60) | 96.5 % (96.4–96.6 %; 152,000 decisions) |
| 0 | S-45 | v42_seed1 | +0.04 (+0.01 to +0.07) | +6.17 (+6.07 to +6.27) | −0.10 (−0.22 to +0.02) (svf-imm-noA) | +3.35 (+2.91 to +3.78) | +1.53 (+0.76 to +2.30) | −2.08 (−2.37 to −1.78) | 99.5 % (99.5 %; 151,862 decisions) |
| 0 | S-45 | v42_seed2 | +0.10 (+0.08 to +0.13) | +6.97 (+6.91 to +7.03) | −0.29 (−0.36 to −0.23) (svf-imm-noB) | +0.76 (+0.55 to +0.96) | +0.03 (−0.28 to +0.33) | −1.39 (−1.57 to −1.20) | 97.2 % (97.1–97.3 %; 151,952 decisions) |
| 0 | S-45 | v41style_seed0 | +0.06 (+0.02 to +0.09) | +6.01 (+5.94 to +6.09) | −0.09 (−0.17 to −0.01) (svf-imm-noA) | +1.31 (+1.05 to +1.56) | +0.21 (−0.10 to +0.52) | −1.90 (−2.13 to −1.67) | 99.0 % (98.9–99.0 %; 152,000 decisions) |
| 0 | S-45 | v41style_seed1 | 0.00 (0.00 to 0.00) | +7.04 (+6.99 to +7.10) | 0.00 (0.00 to 0.00) (svf-imm) | +0.07 (+0.01 to +0.14) | +0.01 (−0.01 to +0.02) | −0.15 (−0.20 to −0.09) | 100 % (100 %; 152,000 decisions) |
| 0 | S-45 | v41style_seed2 | +0.54 (+0.53 to +0.55) | +8.23 (+8.18 to +8.28) | −0.79 (−0.82 to −0.76) (svf-imm-noB) | +0.11 (+0.01 to +0.20) | +0.17 (+0.03 to +0.32) | −0.43 (−0.52 to −0.34) | 96.7 % (96.6–96.8 %; 151,953 decisions) |
| 0 | S-v43 (5 %) | fair | −0.06 (−0.10 to −0.02) | +1.06 (+1.00 to +1.11) | −0.44 (−0.53 to −0.36) (svf-bat) | −0.11 (−0.39 to +0.17) | −0.52 (−0.94 to −0.09) | −3.83 (−4.06 to −3.59) | 94.0 % (93.9–94.1 %; 168,169 decisions) |
| 0 | S-v43 (5 %) | v42_seed0 | −0.12 (−0.16 to −0.07) | +0.5023 (+0.44 to +0.57) | −0.71 (−0.80 to −0.61) (svf-bat) | +0.35 (−0.01 to +0.71) | +0.08 (−0.61 to +0.76) | −4.58 (−4.83 to −4.33) | 94.8 % (94.7–94.9 %; 170,342 decisions) |
| 0 | S-v43 (5 %) | v42_seed1 | −0.21 (−0.27 to −0.16) | +0.68 (+0.61 to +0.75) | −0.76 (−0.87 to −0.66) (svf-bat) | +0.63 (+0.26 to +1.01) | −0.04 (−0.51 to +0.425) | −4.72 (−5.02 to −4.42) | 92.7 % (92.6–92.8 %; 169,705 decisions) |
| 0 | S-v43 (5 %) | v42_seed2 | −0.09 (−0.14 to −0.05) | +0.61 (+0.55 to +0.67) | −0.54 (−0.63 to −0.44) (svf-bat) | +0.32 (−0.01 to +0.65) | −0.55 (−1.06 to −0.03) | −4.19 (−4.445 to −3.94) | 94.5 % (94.4–94.6 %; 169,131 decisions) |
| 0 | S-v43 (5 %) | v41style_seed0 | −0.16 (−0.21 to −0.11) | +0.47 (+0.41 to +0.54) | −0.75 (−0.84 to −0.65) (svf-bat) | +0.34 (−0.03 to +0.71) | −0.37 (−0.93 to +0.19) | −4.57 (−4.84 to −4.29) | 92.3 % (92.2–92.5 %; 170,505 decisions) |
| 0 | S-v43 (5 %) | v41style_seed1 | −0.23 (−0.28 to −0.18) | +0.36 (+0.30 to +0.42) | −0.79 (−0.89 to −0.70) (svf-bat) | +0.41 (+0.12 to +0.70) | −0.34 (−0.84 to +0.16) | −4.16 (−4.41 to −3.90) | 92.4 % (92.3–92.6 %; 170,144 decisions) |
| 0 | S-v43 (5 %) | v41style_seed2 | −0.14 (−0.18 to −0.10) | +0.79 (+0.72 to +0.85) | −0.73 (−0.825 to −0.64) (svf-bat) | +0.47 (+0.16 to +0.77) | −0.53 (−1.07 to +0.02) | −4.09 (−4.32 to −3.86) | 95.3 % (95.2–95.4 %; 170,538 decisions) |
| 1 | S-45 | fair | +2.14 (+2.12 to +2.16) | +5.96 (+5.93 to +5.98) | −0.49 (−0.51 to −0.47) (svf-imm-noA) | +0.59 (+0.4959 to +0.69) | +0.28 (+0.12 to +0.44) | −0.51 (−0.59 to −0.42) | 57.3 % (57.1–57.5 %; 151,905 decisions) |
| 1 | S-45 | v42_seed0 | +0.60 (+0.55 to +0.66) | +6.81 (+6.73 to +6.88) | −0.42 (−0.48 to −0.36) (svf-imm-noB) | +1.01 (+0.69 to +1.33) | +0.79 (+0.18 to +1.40) | −1.95 (−2.16 to −1.73) | 93.5 % (93.3–93.6 %; 152,000 decisions) |
| 1 | S-45 | v42_seed1 | +0.02 (−0.01 to +0.05) | +6.15 (+6.05 to +6.25) | −0.12 (−0.24 to +0.0029) (svf-imm-noA) | +3.31 (+2.86 to +3.75) | +1.48 (+0.72 to +2.25) | −2.12 (−2.42 to −1.81) | 99.4 % (99.3–99.4 %; 151,862 decisions) |
| 1 | S-45 | v42_seed2 | +0.08 (+0.05 to +0.12) | +6.94 (+6.89 to +7.00) | −0.32 (−0.38 to −0.25) (svf-imm-noB) | +0.79 (+0.58 to +1.00) | +0.21 (−0.18 to +0.59) | −1.36 (−1.52 to −1.19) | 93.6 % (93.5–93.8 %; 151,905 decisions) |
| 1 | S-45 | v41style_seed0 | +0.06 (+0.02 to +0.09) | +6.01 (+5.94 to +6.09) | −0.09 (−0.17 to −0.01) (svf-imm-noA) | +1.31 (+1.05 to +1.56) | +0.21 (−0.10 to +0.52) | −1.90 (−2.13 to −1.67) | 98.8 % (98.7–98.9 %; 152,000 decisions) |
| 1 | S-45 | v41style_seed1 | 0.00 (0.00 to 0.00) | +7.04 (+6.99 to +7.10) | 0.00 (0.00 to 0.00) (svf-imm) | +0.07 (+0.01 to +0.14) | +0.01 (−0.01 to +0.02) | −0.15 (−0.20 to −0.09) | 100 % (100 %; 152,000 decisions) |
| 1 | S-45 | v41style_seed2 | +0.54 (+0.53 to +0.55) | +8.23 (+8.18 to +8.28) | −0.79 (−0.82 to −0.77) (svf-imm-noB) | +0.10 (+0.0039 to +0.20) | +0.16 (+0.01 to +0.31) | −0.44 (−0.53 to −0.35) | 95.9 % (95.8–96.0 %; 151,906 decisions) |
| 1 | S-v43 (5 %) | fair | +0.01 (−0.03 to +0.05) | +1.13 (+1.07 to +1.18) | −0.38 (−0.47 to −0.29) (svf-bat) | −0.19 (−0.48 to +0.10) | −0.64 (−1.16 to −0.12) | −3.90 (−4.15 to −3.66) | 92.9 % (92.7–93.0 %; 168,192 decisions) |
| 1 | S-v43 (5 %) | v42_seed0 | −0.18 (−0.24 to −0.12) | +0.43 (+0.37 to +0.49) | −0.77 (−0.87 to −0.68) (svf-bat) | +0.40 (+0.03 to +0.77) | +0.11 (−0.55 to +0.76) | −4.54 (−4.79 to −4.28) | 91.6 % (91.5–91.7 %; 170,389 decisions) |
| 1 | S-v43 (5 %) | v42_seed1 | −0.24 (−0.30 to −0.19) | +0.65 (+0.58 to +0.72) | −0.80 (−0.90 to −0.70) (svf-bat) | +0.53 (+0.17 to +0.89) | −0.14 (−0.74 to +0.46) | −4.82 (−5.115 to −4.52) | 94.1 % (94.0–94.2 %; 169,694 decisions) |
| 1 | S-v43 (5 %) | v42_seed2 | −0.18 (−0.24 to −0.13) | +0.52 (+0.46 to +0.57) | −0.63 (−0.73 to −0.54) (svf-bat) | +0.35 (+0.03 to +0.68) | −0.36 (−0.86 to +0.14) | −4.16 (−4.42 to −3.89) | 91.3 % (91.1–91.4 %; 169,123 decisions) |
| 1 | S-v43 (5 %) | v41style_seed0 | −0.05 (−0.10 to −0.01) | +0.58 (+0.52 to +0.645) | −0.65 (−0.74 to −0.55) (svf-bat) | +0.60 (+0.25 to +0.96) | −0.55 (−0.96 to −0.13) | −4.32 (−4.56 to −4.08) | 94.9 % (94.8–95.0 %; 170,486 decisions) |
| 1 | S-v43 (5 %) | v41style_seed1 | −0.09 (−0.14 to −0.05) | +0.4955 (+0.44 to +0.55) | −0.66 (−0.75 to −0.57) (svf-bat) | +0.64 (+0.35 to +0.94) | −0.10 (−0.64 to +0.43) | −3.94 (−4.18 to −3.69) | 94.7 % (94.6–94.8 %; 170,133 decisions) |
| 1 | S-v43 (5 %) | v41style_seed2 | −0.29 (−0.35 to −0.24) | +0.62 (+0.56 to +0.68) | −0.89 (−0.98 to −0.80) (svf-bat) | +0.35 (+0.03 to +0.66) | −0.07 (−0.60 to +0.45) | −4.20 (−4.46 to −3.95) | 91.7 % (91.6–91.8 %; 170,557 decisions) |
| 2 | S-45 | fair | +2.12 (+2.10 to +2.14) | +5.94 (+5.91 to +5.96) | −0.51 (−0.53 to −0.49) (svf-imm-noA) | +0.56 (+0.47 to +0.65) | +0.23 (+0.09 to +0.37) | −0.54 (−0.62 to −0.45) | 58.5 % (58.2–58.7 %; 151,860 decisions) |
| 2 | S-45 | v42_seed0 | +0.72 (+0.71 to +0.73) | +6.94 (+6.865 to +7.02) | −0.29 (−0.36 to −0.21) (svf-imm-noB) | +1.15 (+0.82 to +1.48) | +1.24 (+0.55 to +1.93) | −1.82 (−2.03 to −1.60) | 96.5 % (96.5–96.6 %; 152,000 decisions) |
| 2 | S-45 | v42_seed1 | −0.26 (−0.29 to −0.23) | +5.85 (+5.75 to +5.95) | −0.40 (−0.52 to −0.27) (svf-imm-noA) | +3.04 (+2.59 to +3.48) | +1.35 (+0.55 to +2.16) | −2.37 (−2.67 to −2.07) | 97.4 % (97.3–97.5 %; 151,862 decisions) |
| 2 | S-45 | v42_seed2 | +0.12 (+0.10 to +0.14) | +6.98 (+6.92 to +7.04) | −0.28 (−0.34 to −0.215) (svf-imm-noB) | +0.82 (+0.62 to +1.01) | +0.14 (−0.13 to +0.41) | −1.33 (−1.51 to −1.15) | 97.5 % (97.4–97.6 %; 151,952 decisions) |
| 2 | S-45 | v41style_seed0 | +0.06 (+0.02 to +0.09) | +6.01 (+5.94 to +6.09) | −0.09 (−0.17 to −0.01) (svf-imm-noA) | +1.31 (+1.05 to +1.56) | +0.21 (−0.10 to +0.52) | −1.90 (−2.13 to −1.67) | 99.0 % (98.9–99.0 %; 152,000 decisions) |
| 2 | S-45 | v41style_seed1 | 0.00 (0.00 to 0.00) | +7.04 (+6.99 to +7.10) | 0.00 (0.00 to 0.00) (svf-imm) | +0.07 (+0.01 to +0.14) | +0.01 (−0.01 to +0.02) | −0.15 (−0.20 to −0.09) | 100 % (100 %; 152,000 decisions) |
| 2 | S-45 | v41style_seed2 | +0.55 (+0.54 to +0.56) | +8.24 (+8.19 to +8.29) | −0.78 (−0.81 to −0.76) (svf-imm-noB) | +0.12 (+0.02 to +0.21) | +0.19 (+0.05 to +0.34) | −0.42 (−0.51 to −0.33) | 96.8 % (96.7–96.9 %; 151,953 decisions) |
| 2 | S-v43 (5 %) | fair | −0.02 (−0.06 to +0.02) | +1.10 (+1.04 to +1.15) | −0.40 (−0.49 to −0.31) (svf-bat) | −0.06 (−0.35 to +0.23) | −0.34 (−0.80 to +0.12) | −3.78 (−4.01 to −3.54) | 93.4 % (93.2–93.5 %; 168,220 decisions) |
| 2 | S-v43 (5 %) | v42_seed0 | −0.14 (−0.19 to −0.09) | +0.48 (+0.41 to +0.54) | −0.73 (−0.83 to −0.64) (svf-bat) | +0.37 (−0.02 to +0.75) | +0.38 (−0.25 to +1.00) | −4.57 (−4.82 to −4.32) | 93.7 % (93.6–93.8 %; 170,436 decisions) |
| 2 | S-v43 (5 %) | v42_seed1 | −0.19 (−0.24 to −0.14) | +0.70 (+0.63 to +0.77) | −0.74 (−0.85 to −0.64) (svf-bat) | +0.60 (+0.22 to +0.99) | +0.07 (−0.44 to +0.58) | −4.75 (−5.05 to −4.45) | 95.3 % (95.2–95.4 %; 169,751 decisions) |
| 2 | S-v43 (5 %) | v42_seed2 | −0.15 (−0.20 to −0.10) | +0.55 (+0.4957 to +0.61) | −0.60 (−0.69 to −0.5041) (svf-bat) | +0.415 (+0.10 to +0.73) | −0.15 (−0.62 to +0.31) | −4.10 (−4.36 to −3.84) | 93.2 % (93.0–93.3 %; 169,178 decisions) |
| 2 | S-v43 (5 %) | v41style_seed0 | −0.12 (−0.16 to −0.07) | +0.52 (+0.46 to +0.58) | −0.71 (−0.80 to −0.61) (svf-bat) | +0.46 (+0.11 to +0.80) | −0.39 (−0.93 to +0.16) | −4.46 (−4.71 to −4.20) | 95.0 % (94.9–95.1 %; 170,535 decisions) |
| 2 | S-v43 (5 %) | v41style_seed1 | −0.12 (−0.16 to −0.08) | +0.47 (+0.41 to +0.53) | −0.69 (−0.78 to −0.60) (svf-bat) | +0.34 (+0.04 to +0.63) | −0.13 (−0.64 to +0.39) | −4.23 (−4.48 to −3.97) | 95.3 % (95.2–95.4 %; 170,190 decisions) |
| 2 | S-v43 (5 %) | v41style_seed2 | −0.20 (−0.24 to −0.15) | +0.72 (+0.66 to +0.78) | −0.79 (−0.88 to −0.70) (svf-bat) | +0.35 (+0.04 to +0.66) | −0.05 (−0.63 to +0.52) | −4.20 (−4.44 to −3.97) | 94.2 % (94.0–94.3 %; 170,572 decisions) |

**Table 7.4, S-v43 at 2 % and 10 % false fails** (reported, no bar), pooled over the cells.

| Seed | Scenario | Mean against the bars (95 % interval) | Shifts better / worse (the differing shifts worse, p against 55 %; two-sided p) | Skipped retests per shift, policy / bars |
|---|---|---|---|---|
| 0 | S-v43 at 2 % | −0.13 % (−0.15 to −0.12) | 11,633 / 13,842 (54.3 % worse, p 0.984 against 55 %; two-sided p < 0.001) | 0.0014 / 0.0010 |
| 0 | S-v43 at 10 % | −0.15 % (−0.17 to −0.13) | 12,057 / 14,207 (54.1 % worse, p 0.998 against 55 %; two-sided p < 0.001) | 0.0060 / 0.0066 |
| 1 | S-v43 at 2 % | −0.15 % (−0.17 to −0.13) | 12,023 / 14,084 (53.9 % worse, p 1.000 against 55 %; two-sided p < 0.001) | 0.0029 / 0.0010 |
| 1 | S-v43 at 10 % | −0.11 % (−0.13 to −0.09) | 12,552 / 14,268 (53.2 % worse, p 1 against 55 %; two-sided p < 0.001) | 0.0154 / 0.0066 |
| 2 | S-v43 at 2 % | −0.14 % (−0.16 to −0.12) | 11,540 / 13,924 (54.7 % worse, p 0.848 against 55 %; two-sided p < 0.001) | 0.0009 / 0.0010 |
| 2 | S-v43 at 10 % | −0.12 % (−0.14 to −0.11) | 11,847 / 13,835 (53.9 % worse, p 1.000 against 55 %; two-sided p < 0.001) | 0.0058 / 0.0066 |

**Table 7.5, decision 3's gate** ([v4_3_targets.md](v4_3_targets.md) U11, decided by the user on 2026-12-19, before any v4.3 data): whether the v4.3 tester change is built into physics. The same hybrid rule, **against svf-imm** in every cell (not the bar), in S-v43 at 5 %, on the final set, with decision 3's **+1 %** as S2's margin: a miss if any cell fails S1 or S3 against svf; met if none does and the pooled mean against svf is at least +1 % with its interval above 0 (and the pooled S3 holds); the gate met only if every training seed meets it.

| Seed | Gate verdict | Cells failing S1 or S3 against svf | Weakest cell | Its S1: mean against svf (95 % interval); the differing shifts worse (p against 55 %; two-sided p) | Pooled: mean against svf (95 % interval) | Pooled skipped retests per shift, policy / svf | Pooled S2 (+1 %) / S3 |
|---|---|---|---|---|---|---|---|
| 0 | **tie** | none | v41style_seed1 | −0.23 % (−0.28 to −0.18); 55.9 % worse, p 0.132 against 55 %; two-sided p < 0.001 | −0.14 % (−0.16 to −0.13) | 0.0022 / 0.0020 | missed / met |
| 1 | **miss** | v42_seed1 | v42_seed1 | −0.24 % (−0.30 to −0.19); 57.2 % worse, p 0.004 against 55 %; two-sided p < 0.001 | −0.15 % (−0.17 to −0.13) | 0.0053 / 0.0020 | missed / met |
| 2 | **tie** | none | v42_seed1 | −0.19 % (−0.24 to −0.14); 55.6 % worse, p 0.253 against 55 %; two-sided p < 0.001 | −0.13 % (−0.15 to −0.12) | 0.0018 / 0.0020 | missed / met |
| all | **not met** (met only if every seed meets it) | | | | | | |

<!-- Source of Tables 7.1-7.5: results/v4/v43_final/report.json (scripts/scheduler_v43_report.py over the one-shot runs at 35dd224). -->

**What the tables say:**

- **S-45 misses for every seed.** `fair`, `v42_seed2`, `v41style_seed0` and `v41style_seed2` fail each time, `v42_seed0` also fails for seed 1 and `v42_seed1` for seed 2. These are the cells that failed on the development set.
- **S-v43 ties for seeds 0 and 2 and misses for seed 1,** in one cell. In `v42_seed1`, 2,078 of the 3,631 shifts that differ are worse (57.2 %, p = 0.004 against 55 %). The mean, −0.24 % (−0.30 to −0.19), is inside the margin. All three seeds had tied on the development set.
- **No seed wins.** All six pooled means are below zero. Skipped retests stay within the allowance in every cell.
- **The S-v43 ties are narrow losses, not equality.** In 20 of the 21 cell-and-seed pairs the scheduler loses significantly more shifts than it wins (two-sided p < 0.05). Under the verdict rule as first written, before the 55 % margin of 2026-12-19, every seed would miss.
- **At 2 % false fails (no bar),** the same checks would miss for seed 1 (`v41style_seed2`) and seed 2 (`v42_seed1`). At 10 % all three would tie.
- **The reported verdicts** (Table 7.2) differ from the binding one once: pooled over the cells, seed 1's S-v43 would be a tie.
- **One habit behind S-45.** In six of the seven cells the bar never uses one of the three testers. The scheduler loads that tester about once a shift (1.0 to 1.9 times on average), and 12.6 times in `fair` for seed 0. What this costs was not measured on the final set.
- **Against svf-imm, the v4.2 cell's rule** (no target): about +0.3 / +0.5 / +0.5 % on average in S-45, and −0.14 / −0.15 / −0.13 % in S-v43, where svf-imm is the bar.
- **Against the fastest rule after the fact** ("the best rule" in Table 7.3, picked on throughput alone): in S-v43 that is `svf-bat` in every cell. The scheduler is 0.38 to 0.89 % behind it per cell, 0.67 % on average. `svf-bat` skips 0.25 to 0.33 retests per shift, against 0.002 to 0.005 for the scheduler and the bar, and would fail S3 in every cell. Among the 18 rules, none that meets S3 beats the bar in any cell, in either scenario (checked after the results).
- **Decision 3's gate is not met,** so the v4.3 tester change stays in the model.

![The learned scheduler against each cell's bar on the final set](figures/v43_fig7_1.png)

*Figure 7.1. The binding judgement: each cell against its own bar, per seed. Each seed's weakest cell is boxed.*

![How often the scheduler chooses as svf would, and how it spreads modules over the testers](figures/v43_fig7_2.png)

*Figure 7.2. The share of choices svf would also make, and modules loaded per tester per shift.*

![The distribution of the per-shift difference against the bars](figures/v43_fig7_3.png)

*Figure 7.3. The per-shift difference against the bars, pooled over the cells (Table 7.2, not binding).*

### The stretch set (reported, no bar)

**Table 8.1, the stretch set:** 200 shifts of 120 modules in each of the seven cells, 39 of them with a tester blocked part way. Run once, no target. Mean against the bars of the matching development scenario, pooled over the cells (95 % interval).

| Scenario | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| S-45 | +3.54 % (+2.95 to +4.14) | +3.44 % (+2.85 to +4.04) | +3.57 % (+2.98 to +4.16) |
| S-v43 (5 %) | −0.18 % (−0.23 to −0.13) | −0.18 % (−0.23 to −0.13) | −0.095 % (−0.14 to −0.05) |
| Test times varying by 15 % | −0.03 % (−0.09 to +0.03) | −0.03 % (−0.09 to +0.04) | 0.00 % (−0.05 to +0.06) |
| Testers differing by ±25 % | −0.09 % (−0.16 to −0.03) | −0.26 % (−0.32 to −0.20) | −0.10 % (−0.16 to −0.04) |

**S-45's gain is not a win over scheduling rules in general.** It comes from the shifts with a blocked tester: about +19 % there, and −0.22 / −0.34 / −0.18 % in the others. In six cells the bar never uses one tester, so it is left short when another is blocked. Every seed loses more S-45 shifts than it wins. The plain rule svf-imm gains as much against the same bars, +3.4 %. Against svf-imm, which uses every tester, S-45 is within ±0.24 % per cell, except `fair` for seeds 0 and 2 (+0.94 % and +1.71 %). The split by blocked tester was made after seeing the pooled result. No choice was invalid.

<!-- Source of Table 8.1: results/v4/v43_stretch/report.json; the blocked split: docs/v4_3_plan.md section 13, 2026-12-24, the stretch set. -->

### Physics: the all-RL cell and the gap check

The seven physics cells (the fair scripted cell, the v4.2 cell of each training seed under svf, and each seed's all-RL cell: its locked skills and its locked scheduler) on the same fresh shifts 3001–3006 (30 modules, once). The bars are read from [v4_3_targets.md](v4_3_targets.md) section 5.4.

**Table 9.1, C1 and C2:** the all-RL cell against the fair scripted cell (svf), pooled over the six shifts.

| Seed | All-RL, judged modules per hour | Fair cell (svf) | Change | Shifts above the fair cell (descriptive) | C1 higher | Modules not tested, all-RL / fair | C2 no more |
|---|---|---|---|---|---|---|---|
| 0 | **59.9** | 57.8 | +3.5 % | 5 of 6 | **met** | 0 / 0 | **met** |
| 1 | **68.9** | 57.8 | +19.2 % | 6 of 6 | **met** | 4 / 0 | **missed** |
| 2 | **60.5** | 57.8 | +4.7 % | 4 of 6 | **met** | 2 / 0 | **missed** |

**Table 9.2, C6, the gap check:** the all-RL cell against the v4.2 cell under svf on the same shifts, beside the model's prediction for the same cell (the one-shot's S-45 paired difference against svf on that seed's v4.2 cell, 30-module shifts). A gap is found if a seed's pooled throughput is more than the targets' margin below svf's (decision 10), compared on the unrounded change. Its false-flag rate (the targets' U10, noted 2026-12-19): with 6 shifts per arm, a seed exactly level with svf shows a gap about 4-19 % of the time (12-47 % for any of the 3 seeds), and a true gap of 3 % is found half the time, so C6 is a flag, reported and diagnosed; the precise comparison is the model's.

| Seed | All-RL, judged modules per hour | v4.2 cell (svf) | Change | Shifts above (descriptive) | Not tested, all-RL / v4.2 | Gap | The model's prediction (95 % interval) |
|---|---|---|---|---|---|---|---|
| 0 | 59.9 | 66.1 | −9.4 % | 2 of 6 | 0 / 0 | **GAP** (margin 3 %) | +0.81 % (+0.79 to +0.83) (2,000 shifts) |
| 1 | 68.9 | 67.6 | +1.9 % | 3 of 6 | 4 / 7 | **no gap** (margin 3 %) | +0.05 % (−0.0012 to +0.10) (2,000 shifts) |
| 2 | 60.5 | 63.4 | −4.6 % | 2 of 6 | 2 / 1 | **GAP** (margin 3 %) | +0.15 % (+0.12 to +0.18) (2,000 shifts) |

**Table 9.3, C3 (reported, no bar):** per cell, pooled over the six shifts; the all-RL cells' decisions (per shift; invalid; the choices svf would make).

| Cell | Judged / modules | Escapes | False rejects | Sorted correctly | Not tested | Operator interventions | Tester utilisation | Decisions (per shift; invalid; as svf) |
|---|---|---|---|---|---|---|---|---|
| fair | 180 / 180 | 0 | 3 | 98.3 % | 0 | 0 | 23.7 % | svf (a rule) |
| v42_seed0 | 170 / 180 | 0 | 3 | 98.2 % | 0 | 10 | 28.2 % | svf (a rule) |
| v42_seed1 | 169 / 180 | 0 | 3 | 98.2 % | 7 | 4 | 28.5 % | svf (a rule) |
| v42_seed2 | 165 / 180 | 0 | 3 | 98.2 % | 1 | 14 | 26.0 % | svf (a rule) |
| allrl_seed0 | 165 / 180 | 0 | 3 | 98.2 % | 0 | 15 | 26.5 % | 248 (41.33; 0; 233 of 248) |
| allrl_seed1 | 172 / 180 | 0 | 3 | 98.3 % | 4 | 4 | 29.1 % | 250 (41.67; 0; 247 of 250) |
| allrl_seed2 | 163 / 180 | 0 | 3 | 98.2 % | 2 | 15 | 24.8 % | 225 (37.5; 0; 189 of 225) |

<!-- Source of Tables 9.1-9.3: results/v4/v43_cell/final/report.json (scripts/v43_physics_report.py --json, the final shifts 3001-3006). -->

**C2 is missed for seeds 1 and 2, and C6 finds a gap for seeds 0 and 2.** C1 is met by every seed.

- **C1 comes from the learned skills.** Under svf the same skills are 14.3, 16.9 and 9.7 % faster than the scripted cell, more than the all-RL cell for seeds 0 and 2. The door saves 2.9–4.4 s of robot time per judged module. The insertion saves 3.4 and 4.3 s for seeds 0 and 1, but only 0.7 s for seed 2.
- **The learned cells lose modules.** The all-RL cells never judged 15, 8 and 17 of 180 (seeds 0 / 1 / 2), and the scripted cell none. Insertion is the most common failure (9, 17 and 26 against 3), then sorting to the pass tray for seed 0 (8).
- **C2's misses are not new with the scheduler.** Under svf the same skills left 0, 7 and 1 modules untested.
- **C2 undercounts.** It counts modules sorted to REWORK, not those an operator clears. In all, 7, 8 and 17 modules never got a test result in the all-RL cells, and none in the scripted cell. Seed 0 meets C2 only by C2's definition.
- **C6, seed 0:** in shift 3002 the door skill failed at tester A and then at tester B, and the shift ran at 45.8 modules per hour against 73.1 under svf. Without that shift on both sides the change is −1.6 %. This was worked out after seeing the gap; the gap stands.
- **C6, seed 2:** more than half of it is shift 3005, where two modules jammed in the nest (59.5 modules per hour against 71.5). Without that shift the change is −1.8 %; the gap stands. No single cause was found. The scheduler follows svf less often than the model predicted (Table 9.4) and gives tester B more modules. Its modules also spend longer in the cell: the median lead time per shift is 99–126 s, against 89–97 s under svf.
- **C6, seed 1:** three of its six shifts are identical to svf's.

**Table 9.4, the gap check's inputs and choices** (`results/v4/v43_cell/final/decision_log_seed{0,1,2}.md`). The training range is taken from 300 training shifts per seed.

| Seed | Decisions | Invalid | As svf, physics (95 % interval) | As svf, model | Outside the training range | Observed / expected mean visit, testers A / B / C |
|---|---|---|---|---|---|---|
| 0 | 248 | 0 | 94.0 % (90.3–96.3) | 96.5 % | 1 | 0.75 / 0.79 / 0.89 |
| 1 | 250 | 0 | 98.8 % (96.5–99.6) | 99.4 % | 5 | 0.91 / 0.67 / 0.91 |
| 2 | 225 | 0 | 84.0 % (78.7–88.2) | 97.5 % | 0 | 0.77 / 1.14 / 1.07 |

Seed 2 departs from svf far more often in physics than in the model. The six decisions outside the range are all in the expected visit times (tester C for seed 0, tester B for seed 1). Mean visits are mostly shorter than the scheduler expects, while the median differences are between −7.7 and +0.9 s. What causes the short means was not examined.

**The tilt readings (descriptive, no target).** Reported here only, not in the README (decided by the user on 2026-12-19): beside C3, no bar and no verdict, never a result and never in C1-C6 ([v4_3_plan.md](v4_3_plan.md) section 13, the tilt note of 2026-12-19).

Descriptive, no target. "Pooled" counts an event that recurs in two cells once.

(i) The insertion after an unjam that held, seated of tried, by the module's held tilt:

| Cell | Under 5° | 5–45° | 45° or more | Unjams not held |
|---|---|---|---|---|
| fair | 1 of 1 | 2 of 2 | none | 0 |
| v42_seed0 / 1 / 2 | 3 of 3 / 11 of 14 / 4 of 7 | 0 of 1 / 0 of 1 / none | none / none / 0 of 1 | 2 / 0 / 11 |
| allrl_seed0 / 1 / 2 | 4 of 5 / 15 of 16 / 3 of 8 | none / none / 0 of 1 | none | 2 / 0 / 11 |
| **pooled** | **31 of 43** | **2 of 5** | **0 of 1** | **24** |

(ii) The extra unloads, held of tried, by the module's tilt in the nest. Cells not listed had none.

| Cell | After an unjam that did not hold, under 45° | The same, 45° or more | After an unjam that held and a failed insertion, under 45° | The same, 45° or more |
|---|---|---|---|---|
| v42_seed0 / 2 | 0 of 1 / 1 of 6 | 0 of 1 / 0 of 5 | 0 of 1 / none | none / 0 of 3 |
| allrl_seed0 / 2 | none / 2 of 7 | 0 of 2 / 0 of 4 | none | 0 of 1 / 0 of 3 |
| **pooled** | **3 of 13** | **0 of 11** | **0 of 1** | **0 of 7** |

**The physics development shifts** (seeds 100-101, two per training seed; readings that checked the wiring, never a verdict). 240 decisions, none invalid, one outside the training range. Seeds 0 / 1 / 2 judged 56 / 59 / 52 of 60 modules. Seed 2 lost 7 modules in one shift, all to the v4.2 insertion skill jamming in the nest; nothing was changed for it. The gap check has no development reading, because the svf cells were not run on these seeds.

### Limitations (v4.3)

- **Judged mainly in a model of the cell.** The physics check is six shifts per cell and finds a true 3 % gap only half the time, so the two gaps (−9.4 % and −4.6 %) may be partly chance. The model had predicted level or slightly better.
- **S-v43 exists only in the model.** The physics testers have fixed test times, no false fails and no retest buffer.
- **The model simplifies.** Its visit times are averages fitted from development shifts, and a module that will not seat fails at any tester. In physics that depends on the tester.
- **The bar is the best of seven simple rules, not the best schedule.** `svf-bat` is faster in S-v43, by 0.61 % on average, but skips too many retests to meet S3. A search with the scheduler's own information (32 imagined futures, 50 shifts per cell) is ahead of the scheduler in S-v43 by 0.09 to 0.32 % on average (seed 2's interval includes zero), and behind it in S-45. A search that knows each shift in advance beats the scheduler by 3.8 to 4.8 % per cell in S-v43 and 0.1 to 2.4 % in S-45 (200 shifts per cell).
- **A gain over the scripted cell in physics does not show that the scheduler helps.** The learned skills carry it.
- **Not every step is learned.** The presentation, the unload, the clamp on the place's input and the slot's set-down are scripted.

