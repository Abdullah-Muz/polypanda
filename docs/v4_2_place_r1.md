# v4.2 the place skill: development round 1, its design and its pilot

*Branch `v42-place-r1` (from main `ad989f5`), 2026-11-30. This is round 1 of at most 3 for the place ([v4_2_targets.md](v4_2_targets.md) sections 4.1 and 5). It records the round's design, a reward gate run before any training, and the one-seed pilot as it came.*

*Scope:*
- ***No evaluation set was touched.*** *The pilot validates only on training-stream episodes (the env's own `draw_episode` from `eval_seed` 100000, hand-offs from the training pool), as v4.1's insertion pilots did. Every diagnostic below uses reset seeds of the training stream (700000+, 710000+, 720000+, 730000+, 900000+, 910000+).*
- ***Not a comparison with the script.*** *Times and forces are the policy's alone. The binding comparison applies the same 15 s budget to both actors (targets, 2026-11-30); nothing here compares the two.*
- ***The 3-seed round has not been launched.***

*Raw results are in `results/v4/v42_place_r1/`, the diagnostic probes in `probes/pr1_*.py`. Rates of a fixed sample have Wilson 95 % intervals.*

## 0. The short version

- **Update, 2026-12-03 (section 10): round 1's three seeds.** Seeds 0 and 1 (1M steps) passed every check: **100/100 each** on fresh training-stream episodes, the bin 24/24 deterministic, 4.35-4.55 s median, tray force about 21 N median and at most 40.4 N. **Seed 2 stopped at 937k** (the WSL VM went down); by the user's decision its **900k checkpoint is its policy**, no rerun. Its trays are perfect (76/76), but in **about a fifth of the bin episodes it never carries the module to the bin** (95/100; bin 19/24). Across the three: 295/300.
- **Update, 2026-12-02 (section 9): pilot 4 is a GO.** The late noise ceiling (pilot 2's noise to 300k, then falling to std 0.05 by 600k) fixed the bin without losing the trays: **60/60 at the final 700k validation** (19/19 bin at every validation from 400k), the 24-episode bin probe **24/24 deterministic**, and **100/100 on 100 fresh training-stream episodes** (4.55 s median; tray force 21.8 N median, 47.0 N max). Next: the 3-seed round 1, the user's go.
- **Update, 2026-12-01 late (section 8):** pilot 3 (the release's falling noise) **failed the other way**: the bin 16/19 at every validation (2.55 s median at 350k), but **no tray placed at any checkpoint (0/41)**, deterministic or stochastic. Training stalled at 54-65 % success. Round 1's three pilots are spent. **The user's decision:** a fourth pilot with a late ceiling (pilot 2's noise until 300k, then falling to std 0.05 by 600k), 700k steps.
- **Update, 2026-12-01 (section 7):** pilot 2 (the bin share 0.25) learned the trays again (40/41 at 350k, 5.0 s median) but **failed the gate on the bin** (3/19 at 300k and 350k; the 24-episode probe 5/24 deterministic, 24/24 stochastic). The release's noise never shrank (std 0.37), so it let go over the bin whatever the mean. **The user's change:** the release's noise from std 0.20, under a ceiling falling to 0.05 over 300k steps. **Pilot 3** (the last allowed) tests it.
- **The design:** pure PPO from scratch, v4.1's insertion round-2 recipe (reverse curriculum, release interlock with release-and-retract, compliant axis-split layer, keypoint progress reward), on the place env with every v4.2 condition. It uses the speed-matched training hand-offs (v2, seed 20261220) and the speed-matched aim. There are 4 envs × 1024 steps per update. Validation is deterministic, and the final checkpoint is the policy used.
- **Pilot 1 learned the place, with no hovering.** It used the v2 pool, ran 500k steps in 4 h 16 min, and was the only pilot.
  - **Validation (60 training-stream episodes):** 0/60 at 50k, 14/60 at 150k, 51/60 at 250k, 59/60 at 300k, **60/60 at 500k**.
  - **Every tray episode seated from 350k:** 56/56 at each validation from 350k to 500k.
  - **The final checkpoint on 100 fresh training-stream episodes:** **100/100** (96.3-100 %), PASS 61/61, REWORK 31/31, bin 8/8. No damage, no knocks; the camera's call agreed with every seat.
  - **Time from the aim:** trays 5.75 s median (max 7.15 s).
  - **Tray force:** 20.6 / 29.1 / 37.4 N (median / p90 / max); 9 of 92 places over 30 N, none over 40 N.
- **One weakness: the FAIL bin's deterministic release.** On 24 bin episodes per checkpoint it went 18/24 at 300k, 5/24 at 350k, 400k and 450k, and **24/24 at 500k**. The stochastic policy seats 24/24 throughout.
  - **Root cause (measured):** over the bin the release is allowed in a wide region (anywhere up to 10 cm over the walls). The stochastic release (std 0.36, threshold 0) lets go on the first allowed step whatever its mean. So the mean hovered at −0.3 to +0.4 and never had to cross the threshold.
  - **The data is thin:** bin episodes were about 5 % of the training transitions, the decision a step or two of each.
  - **Effect on the deterministic policy:** at those checkpoints it carried the module down into the bin and back up, holding it, until time ran out. At 500k it seats every bin episode, but late: it releases low in the bin, 7.8 s against 3.0 s for its own stochastic release.
- **Changed after the pilot, for the round (one thing):** the FAIL bin's share of training episodes, **0.1 → 0.25** (PASS 0.5, REWORK 0.25; every pocket and the bin at 1/16 of episodes per pocket). **It has not been piloted.**
- **Recommendation for the 3-seed round 1:**
  - **Before the 3 seeds (my recommendation):** first a second one-seed pilot to 350k with the bin change, about 3 h. The bin failed at 350-450k in pilot 1, and the final checkpoint is binding, so a seed that ends on a flip-down misses P1 (48 bin episodes in `place_final_v1`).
  - **The round:** **1M steps per seed**, about **8-9 h per seed**, **2.8-3.5 GB per run**. Two seeds at a time at most (the targets' rule).
- **Needs the user's decision (time, P2):** the release-and-retract is the cell's built-in move at phase 1's pace, outside the speed-matched place scope. It takes 3.45 s of every learned place: about 60 % of the policy's 5.75 s.
  - **Measured on the stand-in policy:** with the retract speed-matched as the fair script's own rise, the same policy takes **1.0 s less** (12/12 both ways; 5.33 → 4.33 s median).
  - **Why it matters:** the script's rise is speed-matched. As built, the learned place carries a 1 s handicap that is not its own, which twice exceeds the 0.5 s P2 margin.
  - **Training is barely affected** (the retract follows the policy's last decision), so this can be settled before the evaluation without retraining.

## 1. The round's design (committed before the pilot, `2577ed7`)

**Pure PPO from scratch** (targets section 5: no demonstrations, no cloning), with the scaffolding v4.1's insertion needed to learn a tight placement ([v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md)). The place env already carries it ([v4_2_place_env.md](v4_2_place_env.md) section 2):
- the reverse start curriculum (training only);
- the release interlock (5 mm over the pocket's floor) with release-and-retract;
- the compliant axis-split action layer with its 2 ms contact reflex;
- the keypoint progress reward and the seated-and-still-held cost.

| File | What |
|---|---|
| `configs/cell_place_r1.yaml` | **The env.** `configs/cell_place_v1.yaml` (the env as built) with two changes, both the v4.2 cell's own conditions: **(1) the speed-matched training hand-offs** (`data/handoff/cell_place_handoffs_train_v2.json`, seed 20261220, 600/600, digest `2199608dfae5`, from `v42-sets` `8d03794`, now on main); **(2) `fast_scripts: true`**, so the env's start (the scripted aim) is speed-matched, as the fair script that the skill is paired with runs it. **Unchanged:** real 1 mm pockets with a 1.5 mm lead-in, torque scale 5, the proposed speed limits, the cell's camera error on the pocket and its in-hand belief. Success = the physical in-pocket rule **and** the tray camera's call (`camera_call`), released, hand up, no neighbour knocked, tray force ≤ 50 N, 15 s. **After pilot 1** (section 4): the FAIL bin's training share 0.1 → 0.25. |
| `configs/cell_place_ppo_r1.yaml` | **PPO**: the insertion's round 2 (`configs/insertion_ppo_r2.yaml`) except **4 envs × 1024 steps** (the insertion: 8 × 512). That is the same 4,096 transitions and minibatches per update with half the worker processes, for the machine's memory. lr 1e-4 constant, 5 epochs, target KL 0.02, entropy 0.001, gamma 0.995, gae 0.95, clip 0.2, 256×256, log std −1.6 (hand) / −1.0 (release, threshold 0). Validation every 100k on 60 fixed training-stream episodes at the carry start, **deterministic**; checkpoints every 100k. **The seed's policy is the final checkpoint.** **1M steps per seed** (section 5). |
| `configs/cell_place_ppo_r1_pilot.yaml` | **The pilot**: the round's run exactly, the same env file and pool, but 500k steps, with validation and checkpoints every 50k. Validation does not touch training, and the lr is constant, so a pilot is the first steps of seed 0's run. Pilot 1 ran it at `2577ed7` (bin share 0.1). |
| `training/fixed_eval.py` | **Fixed-episode validation for the place** (`PLACE`, `place_row`, `summarize_place`). Before this, the place env (a subclass of the insertion's) would have been given the insertion's rows and failed on its first episode. Per target: success; every failure kind; episodes that touched the target, seated, released, or **hovered** (never released and never touched); the module's gap over the floor where unreleased episodes ended; the time and tray force of the successes (median / p90 / max). |
| `tests/test_place_r1.py` | The place's rows and summary through `FixedEpisodes`, the summary's counts, and the configs (the v4.2 conditions kept, the pool, the pilot = the round but for length and validation pace). |

**Which pool the pilot used:** **v2**, the speed-matched pool. It landed on `v42-sets` (`8d03794`) before the pilot started, so the pilot and the round use the same pool.

## 2. The gate before training (`probes/pr1_place_gate.py`)

**Setup:**
- The gate ran on the round's env with the **v1** hand-off pool, before v2 landed. The two pools differ in where the module sits in the hand, about 0.7 mm.
- As in v4.1's insertion gate, it measures what simple behaviours score: 6 training-stream episodes each, reset seeds 900000-900005.
- Starts: the env's own draw from the carry start; for the curriculum's starts, PASS and REWORK pockets.
- Each cell gives the mean return and successes; where noted, damage episodes (> 50 N), the median peak tray force and the median time of the successes.

| Behaviour | Carry start | +50 mm | +20 mm | +5 mm | −4 mm (engaged) |
|---|---|---|---|---|---|
| Hover, never release | −2.50, 0/6 | −1.49 | −1.49 | −1.48 | −1.47 |
| Straight down, never release | +0.31, 0/6 (all seated), 23.7 N | −5.11 | −7.02 | −8.58 | −8.10 |
| **Stand-in** (centre, straight down at the step limit, release asked every step) | **+18.27, 6/6**, 16.5 N, **5.28 s** | +16.92, 6/6 | +15.46, 6/6 | +14.30, 6/6 | +13.65, 6/6 |
| Centre, down at a third of the step, release asked | +17.94, 6/6, 9.1 N, 8.25 s | +16.87, 6/6 | +15.46, 6/6 | +14.30, 6/6 | +13.65, 6/6 |
| Untrained noise (the round's initial std, mean 0) | −2.46, 0/6 | −3.09, 1 knocked | −5.19, 3 not seated, 1 knocked | −6.28, 5 not seated | **+13.67, 6/6** |
| Noise around a downward push | +9.82, 4/6, **2 damage** | +16.62, 6/6 | +15.29, 6/6 | +9.97, 5/6, 1 damage | +13.98, 6/6 |

- **The env and the reward are sound.** A plain straight-down push with the release asked every step succeeds from every start. Success scores far above hovering everywhere (+18.3 against −2.5 at the carry start). The 1 mm pocket's 1.5 mm lead-in captures a module aimed by the camera.
- **Hovering is not the best naive behaviour.** From the carry start, straight down and hold scores +0.3 against −2.5. From the curriculum's starts, holding a seated module costs more than hovering (−5 to −8.6, from the seated-and-held cost and the force above 20 N), which pushes toward the release, as in the insertion's final gate.
- **The untrained policy succeeds from the engaged start** (6/6 from −4 mm), so the reverse curriculum gives it successes from its first episodes. From just over the walls (+5 mm) its noise releases inside the window before the module is aligned (5/6 not seated, −6.3). That is the first thing to learn there.
- **A quirk, recorded, not changed.** Over the FAIL bin, the env's "seated" is the bin's in-the-bin rule on the module's horizontal position only. So a module held over the bin counts as "seated" from the first step: the seat bonus (+3) is paid once, and the seated-and-held cost per step until it is let go. This is a constant for bin episodes; it does not touch any tray episode. It does not cause the bin's release problem (section 4): the cost it adds pushes toward the release.

## 3. Pilot 1 (`runs/cell_place_r1_pilot1_seed0`, `2577ed7`, v2 pool, 500k steps)

**Run conditions:**
- Launched 12:46, finished 17:07, git clean. The lead paused it briefly at about 496k (SIGSTOP / SIGCONT) at the user's request.
- **4 h 16 min for 500k**, validation every 50k included. Validations took about 7 min each while the policy hovered (60 × 300 steps), about 2 min once it succeeded.
- 50k-step blocks took 20-34 min.
- Throughput: 58 steps/s early, about 40 later. Late episodes are short (about 35 steps), so the 0.45 s reset (settle plus scripted aim) dominates.
- The machine was shared throughout (load 9-13 on 16 cores, from another project and the set drawing).
- **Memory: 2.8-3.5 GB for the run** (learner with its validation env 0.65 GB, 4 env processes of about 0.55 GB each). WSL's free memory stayed at 4-10 GB, except one 2-minute dip to 2.8 GB at the start, while another project's probe peaked. No worker was cut.

### 3.1 Validation (60 fixed training-stream episodes, deterministic, the carry start)

| Steps | Success | PASS | REWORK | Bin | Failures | Touched / seated / released / hovered | Time of successes (median / p90 / max) | Tray force of successes (median / p90 / max) |
|---|---|---|---|---|---|---|---|---|
| 50k | 0/60 | 0/33 | 0/23 | 0/4 | 60 not released | 0 / 4* / 0 / 60 | | |
| 100k | 4/60 | 0/33 | 0/23 | 4/4 | 44 not released, 7 damage, 4 not seated, 1 knocked | 49 / 4* / 9 / 8 | 5.0 / 5.2 / 5.3 s (bin) | |
| 150k | 14/60 | 5/33 | 5/23 | 4/4 | 30 not released, 12 not seated, 4 damage | 55 / 14 / 26 / 1 | 14.1 / 15.4 / 16.2 s | 26.0 / 33.5 / 33.7 N |
| 200k | 21/60 | 7/33 | 14/23 | 0/4 | 25 not seated, 8 not released, 6 damage | 56 / 27 / 47 / 4 | 10.9 / 12.4 / 13.4 s | 24.9 / 35.7 / 48.6 N |
| 250k | 51/60 | 28/33 | 23/23 | 0/4 | 7 not released, 2 not seated | 56 / 55 / 53 / 4 | 9.0 / 9.8 / 12.4 s | 25.8 / 33.7 / 38.9 N |
| 300k | 59/60 | 33/33 | 23/23 | 3/4 | 1 not released | 56 / 60 / 59 / 1 | 7.6 / 8.6 / 11.0 s | 25.0 / 37.4 / 44.9 N |
| 350k | 56/60 | 33/33 | 23/23 | 0/4 | 4 not released (bin) | 56 / 60 / 56 / 4 | 6.6 / 6.9 / 7.8 s | 20.6 / 26.9 / 34.9 N |
| 400k | 56/60 | 33/33 | 23/23 | 0/4 | 4 not released (bin) | 56 / 60 / 56 / 4 | 6.1 / 6.4 / 7.2 s | 20.8 / 24.3 / 36.4 N |
| 450k | 56/60 | 33/33 | 23/23 | 0/4 | 4 not released (bin) | 56 / 60 / 56 / 4 | 6.0 / 6.2 / 7.4 s | 21.3 / 26.3 / 31.0 N |
| **500k (final)** | **60/60** | **33/33** | **23/23** | **4/4** | none | 56 / 60 / 60 / 0 | **5.75 / 6.06 / 8.25 s** | **19.8 / 25.4 / 34.4 N** |

\* The bin's "seated" (the quirk in section 2). "Time" counts from the aim to the hand back at the carry height (the env's clock); the 15 s budget ends the episode, so times over 15 s include the retract after a release in the last steps.

**What happened:**
- **No hovering after 50k.** At 50k the deterministic policy held the module about 71 mm over the floor with no contact (v4.1 round 1's failure). By 100k 49 of 60 episodes touched the target. Hovering never came back on a tray; the 4 "hovering" episodes from 200k on are the bin's.
- **Wall tops, then early releases, then seated.**
  - At 100-150k the deterministic policy stood the module on a wall's top (stopped 7.1-7.5 mm over the floor). It was 7-30 mm off the pocket's centre, its wrist turned away by a steady mean dyaw of −0.11 to −0.15 per step: 10 of 10 not released in the 150k probe (`probes/pr1_probe_ckpt.py`, seeds 700000+).
  - At 200k it released in the window before the module was seated (25 not seated).
  - By 250k-300k it seated and released: trays 56/56 from 300k (33/33 PASS and 23/23 REWORK at every validation from 300k on).
- **The curriculum** (training success of the curriculum's episodes, its upper start, the carry share's success):
  - **18k:** 0.54, 5 mm, carry 0.00
  - **111k:** 0.72, 11 mm, carry 0.61
  - **171k:** 0.81, 38 mm, carry 0.57
  - **235k:** 0.85, 288 mm, carry 0.66 (the carry start)
  - **268k:** 0.92, 300 mm (the cap)
  - **495k:** 0.98, 300 mm, carry 1.00
- **Training damage episodes** (over 50 N) fell to 1-2 per 4k-step rollout and were rare after 300k. The training success rate was 0.97-1.0 from 400k.
- **Optimisation was healthy throughout:** approx KL 0.012-0.018, clip fraction 0.12-0.20, explained variance 0.3-0.85. The hand's std fell slowly (0.20 → 0.19), the release's stayed at 0.36.

### 3.2 The final checkpoint on fresh training-stream episodes (deterministic)

`probes/pr1_probe_ckpt.py`, reset seeds 700000-700099 (the env's own draw: 61 PASS, 31 REWORK, 8 bin), `pilot1_final_det100.json`:

| 100 episodes | |
|---|---|
| **Success** | **100/100 = 100 % (96.3-100)**: PASS 61/61, REWORK 31/31, bin 8/8 |
| Failures | none (no damage, no knock, none left unseated or unreleased); the tray camera called every seated module seated |
| Time from the aim, trays (median / max) | **5.75 / 7.15 s** |
| Time of all successes (median / p90 / max) | 5.75 / 6.20 / 8.20 s |
| Tray force, trays (median / p90 / max) | **20.6 / 29.1 / 37.4 N**; 9 of 92 over 30 N, none over 40 N |

**Where the time and the force go** (`probes/pr1_force_trace.py`, 24 tray episodes, seeds 710000+, 24/24 succeed, `pilot1_final_force24.jsonl`):
- **The aim to first contact:** 40.5 steps (2.0 s) median, at a mean dz of −0.79 of the step limit.
- **Contact to seated:** 4 steps.
- **Seated to released:** **0 steps** (it lets go the step it seats, the interlock's window).
- **Then the env's built-in retract:** **69 steps = 3.45 s** in every success.
- **The force peak:** median 22.5 N, max 33.2 N. It comes in 17 of 24 while descending onto the 1.5 mm lead-in, the module's bottom about 6 mm over the floor, the hand at 12-22 mm/s; in 4 while seated and held, and in 3 after the release.

So of the 5.75 s, the policy's own part (aim to release) is about 2.2 s; the rest is the retract (section 6.1). The force tail is the touch-down on the chamfer: the policy comes down fast and lets the lead-in centre the module, where the fair script approaches slowly and guards (the script's tray force: about 10 N median, 12-15 N p90). **As it stands the learned place is not gentler** (P3 would need a p90 at least 20 % under the script's, about 10-12 N); time is its opening (section 6.1).

## 4. The FAIL bin: what went wrong, and the one change made

**Measured** (24 bin episodes per checkpoint, seeds 730000-730023, deterministic, `probes/pr1_probe_ckpt.py --where fail_bin`, `pilot1_bin24_by_checkpoint.txt`):

| Checkpoint | 300k | 350k | 400k | 450k | **500k (final)** | 500k, stochastic |
|---|---|---|---|---|---|---|
| Bin successes | 18/24 | 5/24 | 5/24 | 5/24 | **24/24** | 24/24 |
| Failures | 6 not released | 19 not released | 19 | 19 | none | none |
| Time of successes (median) | 10.4 s | 2.95 s | 3.0 s | 2.9 s | **7.8 s** | **3.0 s** |

**Root cause** (`probes/pr1_bin_trace.py`, the 400k checkpoint, the policy's mean action step by step):
- Over the bin the interlock allows a release anywhere inside its walls up to 10 cm over them: a region the module enters about 20 steps after the aim and stays in.
- The deterministic policy's mean release action there was −0.31 to −0.02 (an episode that succeeded had +0.4). The policy then carried the module down to 25-50 mm under the walls' top, held it, and rose again until time ran out.
- The stochastic policy (release std 0.36, threshold 0) lets go on one of the first allowed steps whatever the mean (8/8 at 400k, 24/24 at 500k, 2.8-3.9 s). So training succeeded in the bin, and nothing pushed the mean over the threshold.
- In the trays the same release works deterministically: there the release is allowed only in the last 5 mm, the seated state is distinct, and tray episodes are 90 % of training.
- The bin's release decisions were scarce: 10 % of episodes, short ones (about 5 % of training transitions), the decision itself a step or two of each.
- At 500k the mean happens to be just over the threshold low in the bin (it releases 15-27 mm over the bench, hence 7.8 s): a success, but on the same knife edge.
- This is v4.1's insertion pilot 3 pattern (a release mean just under the threshold, deterministic evaluation binding), here confined to the bin.

**The change** (`configs/cell_place_r1.yaml`, one thing): **the FAIL bin's training share 0.1 → 0.25** (PASS 0.5, REWORK 0.25, so each of the 12 pockets and the bin at 1/16 of the episodes per pocket; the bin is 4 pockets' worth).
- It gives the bin's release decision 2.5 times the samples without touching the trays' recipe, which converged (trays are still 75 % of training).
- The evaluation sets are drawn on their own (24 of 312 and 48 of 624 are bin episodes), so this changes no measure.
- It also puts about 15 bin episodes into the round's validation (pilot 1 had 4), which makes the bin visible at every validation.

**Not tried** (one change at a time):
- a smaller release noise (it would make the stochastic release depend on the mean, but changes the trays' recipe too);
- a narrower bin interlock window (it does not move the mean).

**Not piloted yet:** see section 5.

## 5. Recommendation for the 3-seed round 1

1. **First, a second one-seed pilot to 350k** with the bin change (`configs/cell_place_ppo_r1_pilot.yaml` with `--timesteps 350000`, about 3 h).
   - **Go:** trays still learned by about 300k, and the bin at least 14 of its ~15 validation episodes at each of 250k, 300k and 350k (no flip-down).
   - **No-go:** report before the round.
   - This would be pilot 2 of the 3 allowed.
2. **Then the round: 3 seeds of `configs/cell_place_ppo_r1.yaml`, 1M steps each, the final checkpoint each.**
   - **Why 1M:** pilot 1 seated every tray of its validation from 350k and 100/100 at 500k, and was still getting faster at 500k (6.1 → 5.75 s from 400k to 500k). Its tray force had levelled off at a p90 of 24-29 N. 1M gives the time room to settle and the bin twice as long at its new share. The insertion needed 2M because it learned slower (74 % training success at 450k); this env is easier (the stand-in policy seats every module).
   - **Wall time:** about **8-9 h per seed** at 4 envs on this machine as loaded today (about 40 steps/s late in training, validation every 100k about 2 min each), so about 18 h for 3 seeds two at a time.
   - **Memory:** **2.8-3.5 GB per run**; two at once about 7 GB, so with today's other loads (WSL had 4-10 GB free) the 3 GB rule holds for two seeds but not three.
3. **Watch at each validation:** the bin cell; not seated (early releases); the tray force's p90; any damage.

## 6. Caveats and what needs a decision

### 6.1 The retract is at phase 1's pace (needs the user's decision)

The env's release-and-retract (`InsertionEnv.retract`, inherited) opens the fingers for the cell's grip steps and rises with `ScriptedCell.vertical`. That runs **outside any job scope**, so the speed-matched scripts (`fast_scripts: true`) do not apply to it: it rises at phase 1's 0.1 m/s. The fair script's rise to the carry height is speed-matched (inside `ctl.moving("place")`).

**Measured** (`probes/pr1_retract_diag.py`, the stand-in policy, 12 training-stream episodes, seeds 910000+, `retract_diag.json`):

| 12 episodes | Retract as built | Retract speed-matched (`ctl.moving("place")` + `arrive`, patched in the probe only) |
|---|---|---|
| Success | 12/12 | 12/12 |
| Time from the aim, median | 5.33 s | **4.33 s** |
| The retract itself, median | 3.45 s | 2.45 s |

- **The cost:** 1.0 s of every learned place, twice the 0.5 s P2 margin, from a move that is the cell's, not the policy's choice.
- **Pilot 1's final policy against the fair script:** 5.75 s as built against the speed-matched fair script's 6.05 s median in this env (v4_2_fair_baselines.md 3.5; not paired, different episodes), about 0.3 s, under the bar. With a speed-matched retract it would be about 4.75 s, about 1.3 s.
- **Training is barely affected** (the retract runs after the policy's last decision; only the time cost of its steps changes), so this can be decided before the dev evaluation without retraining.
- **Options:**
  - **(a)** Speed-match the retract when `fast_scripts` is on (a one-line scope in `cell_place.py`), for every learned place in the env and the cell, stated beside the result.
  - **(b)** Keep it, and report the time comparison with the retract's handicap named.

  This was not changed here: it changes what P2 measures, so it is the user's call.

### 6.2 Other caveats

- **One pilot, one seed.** The bin's flipping shows that a seed's final checkpoint can land on either side of the release threshold. The other seeds may differ.
- **The bin is slow at the final checkpoint** (7.8 s, releasing low in the bin) though it succeeds. The bin is 48 of the 624 final episodes, so it barely moves a paired median, but it is not the 3 s the stochastic policy shows.
- **Validation's bin had 4 episodes in pilot 1**, too few to see the bin's state. The 24-episode probes in section 4 are what show it.
- **Small numbers:** the gate (6 episodes per cell) and the retract probe (12 episodes) are small. They decide nothing binding.
- **The hand-off pool v2** comes from the scripted unload and presentation. A learned unload changes the hand-offs (targets section 5: measured in the cell, not retrained for).

## 7. Pilot 2 (the bin share), and the release's noise (user, 2026-12-01)

*Pilot 2: `runs/cell_place_r1_pilot2_seed0`, `4102537` (the bin share 0.25 and the speed-matched retract), 350k steps, `configs/cell_place_ppo_r1_pilot.yaml --timesteps 350000`. A first attempt died at about 99k when Windows crashed (kept as `runs/cell_place_r1_pilot2_seed0_crashed_20261201`); this one ran from scratch, the same commit and config. Validation as section 3, now with 19 bin episodes of the 60.*

**Validation (60 training-stream episodes, deterministic, the carry start; `pilot2_validation_cells.jsonl`):**

| Steps | 50k | 100k | 150k | 200k | 250k | 300k | **350k (final)** |
|---|---|---|---|---|---|---|---|
| All | 4/60 | 12/60 | 20/60 | 39/60 | 50/60 | 43/60 | **43/60** |
| PASS tray | 0/30 | 0/30 | 1/30 | 13/30 | 27/30 | 29/30 | **29/30** |
| REWORK tray | 0/11 | 0/11 | 0/11 | 7/11 | 11/11 | 11/11 | **11/11** |
| FAIL bin | 4/19 | 12/19 | 19/19 | 19/19 | 12/19 | 3/19 | **3/19** |
| Damage episodes | 0 | 0 | 0 | 1 | 1 | 1 | 0 |
| Time of successes (median) | | | 8.3 s | 7.9 s | 6.05 s | 5.2 s | **5.0 s** |
| Tray force of successes (median / p90) | | | 25.9 / 25.9 N | 25.6 / 29.9 N | 23.8 / 27.6 N | 22.7 / 27.5 N | **20.3 / 25.7 N** |

- **Against section 5's gate: NO-GO.** The trays were learned by 300k (40/41), but the bin fell to 12/19, 3/19 and 3/19 at 250k, 300k and 350k (the gate: at least 14 of about 15 at each).
- **Training's own success was 98-99 % from about 340k** (the curriculum's last windows, `pilot2_curriculum.jsonl`), carry starts included: the gap is the deterministic policy's.

**The bin, 24 episodes per checkpoint** (seeds 730000-730023 as section 4, `pilot2_bin24_by_checkpoint.txt`):

| Checkpoint | Deterministic | Stochastic |
|---|---|---|
| 250k | 19/24 (5 not released) | 24/24, 2.98 s median |
| 350k (final) | **5/24** (19 not released) | 24/24, 3.17 s median |

- **The failures:** the module carried to about 14 mm over the bin's floor, **no release requested** in the whole episode (the mean release action −0.15 to −0.29, the threshold 0).
- **The release's noise never shrank** (`pilot2_noise.txt`): its std was 0.367 at 50k and 0.364 at 350k, against 0.19-0.20 for the hand's moves. So the stochastic release kept letting go on the first allowed steps over the bin whatever the mean, as in pilot 1 (section 4), and the bin's 2.5 times larger share did not change it.

**The change (the user, 2026-12-01; the option section 4 listed as not tried):** a smaller release noise that keeps falling.
- `log_std_init` for the release −1.0 → **−1.6** (std 0.37 → 0.20, the hand's moves' value), under a **ceiling falling linearly to −3.0 (std 0.05) over the first 300k steps, then held** (`PPOParams.log_std_final` and `log_std_anneal_steps`, `training/callbacks.LogStdCeilingCallback`). PPO still learns the noise below the ceiling; the hand's four moves are not capped.
- **Why it should work:** with the noise small, the stochastic release lets go only where the mean is near or over the threshold, so the bin's training success depends on the mean, as the trays' already does.
- **The ceiling counts steps, not a share of the run,** so a pilot is still exactly the first steps of a seed's run (section 5's rule).
- **It touches the trays too** (their release noise falls the same way): their deterministic release already works (40/41 at 300-350k), so this should not hurt them; pilot 3 shows it.
- **If it is not enough:** a release that must be held for a few steps (about 0.1 s per place) is the next option, the user's decision.

**Pilot 3 (the last of the 3 allowed):** 350k steps, section 5's gate unchanged (trays by about 300k; the bin at least 14 of about 15 of its validation at each of 250k, 300k and 350k, here 19 episodes), then the 24-episode bin probe, deterministic and stochastic.

## 8. Pilot 3 (the release's falling noise): NO-GO, the trays were never learned

*`runs/cell_place_r1_pilot3_seed0`, `ef24263`, 350k steps, `configs/cell_place_ppo_r1_pilot.yaml --timesteps 350000`; 2 h 12 min (20:08-22:20, beside other work on the machine). Validation as section 7.*

**Validation (60 training-stream episodes, deterministic, the carry start; `pilot3_validation_cells.jsonl`):**

| Steps | 50k | 100k | 150k | 200k | 250k | 300k | **350k (final)** |
|---|---|---|---|---|---|---|---|
| All | 16/60 | 16/60 | 16/60 | 16/60 | 16/60 | 16/60 | **16/60** |
| PASS tray | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | **0/30** |
| REWORK tray | 0/11 | 0/11 | 0/11 | 0/11 | 0/11 | 0/11 | **0/11** |
| FAIL bin | 16/19 | 16/19 | 16/19 | 16/19 | 16/19 | 16/19 | **16/19** |
| Time of successes (median / max, all bin) | 5.85 / 6.1 s | 3.65 / 3.75 s | 3.05 / 3.2 s | 2.8 / 2.9 s | 2.65 / 2.75 s | 2.55 / 2.6 s | **2.55 / 2.6 s** |

- **Against section 5's gate: NO-GO,** the other way from pilot 2. The bin passed from the first validation (16/19 at each, getting faster: 5.85 → 2.55 s median); **no tray module was placed at any checkpoint** (pilot 2: 40/41 by 300k). Every tray failure is `not_released`, the module never seated.
- **Training's own success stalled at 54-65 %** (pilot 2: 98-99 % by about 340k). The reverse curriculum only reached 38 mm (`pilot3_curriculum.jsonl`): from inside the pocket or within 5 mm the place still worked (77-100 %), from 20-50 mm about 40 %.
- **The final checkpoint on 12 PASS-tray episodes** (seeds 730000-730011, `pilot3_probe_tray12_final_{det,sto}.json`): **0/12 deterministic, and 0/12 stochastic too.** The module never came within 270 mm of the pocket floor; the hand ended about 0.5 m up and about 1 m off the pocket, its release requests (52-107 per episode) all blocked by the interlock. The policy does not carry a tray module to its tray at all, with or without noise; this is not the release's threshold problem of pilots 1 and 2.
- **The release's noise sat on the ceiling all run** (`pilot3_noise.txt`: 0.161 at 50k down to 0.049 at 350k, equal to the ceiling throughout): PPO kept pushing it up, so the ceiling was binding at every update.
- **The bin probe was not run:** the bin passed validation; the trays are what failed.

**What it says (a reading, not tested):** the release's noise is what let pilots 1 and 2 discover the tray place from the carry start. The interlock allows a tray release only within 5 mm of the pocket floor, so the first tray successes came from noisy releases there; with the noise held small from the start, those successes were too rare for the policy to learn the long carry to the trays, while the bin (allowed anywhere over its mouth) was easy. Pilot 2 shows the opposite end: enough noise to learn the trays, too much for the bin's deterministic release.

**Round 1's pilots are spent** (3 of 3). What comes next is the user's decision; the options as I see them:
1. **Late ceiling:** pilot 2's noise (std 0.37, free) until the trays are learned (about 300k), then a ceiling falling to 0.05 (for example over 300k-600k), inside the 1M-step round. Pilot 2's 300k checkpoint already places the trays, so the change only acts after that.
2. **A held release:** pilot 2's recipe, with a release that must be asked for on a few consecutive steps (about 0.1 s per place), so a single noisy step cannot let go.
3. **The round on pilot 2's recipe as it stands,** accepting the bin risk (3/19 at 350k).

**The user's decision (2026-12-01): option 1, as a fourth pilot** (beyond the 3 allowed, the user's call).
- The release back to pilot 2's log std −1.0 (std 0.37), learned freely, **no ceiling until 300k**; then the ceiling from −1.0 falling linearly to −3.0 (std 0.05) **by 600k**, then held (`PPOParams.log_std_anneal_start`, `LogStdCeilingCallback(begin=...)`). The code otherwise is pilot 2's (`4102537`; only the ceiling's training code changed since), so its first 300k steps are pilot 2's recipe.
- **Pilot 4:** 700k steps, validation every 50k as before. **Its gate:** the trays by about 300k as pilot 2 (a check that the first 300k reproduce it); then, with the noise falling, the bin at least 14 of about 15 (here of 19) at each validation from 600k, the trays kept; then the 24-episode bin probe on the final checkpoint, deterministic and stochastic.

## 9. Pilot 4 (the late noise ceiling): GO

*`runs/cell_place_r1_pilot4_seed0`, `c6cd37e`, 700k steps, `configs/cell_place_ppo_r1_pilot.yaml --timesteps 700000`; 4 h 35 min (22:45-03:21, beside other work on the machine).*

**Validation (60 training-stream episodes, deterministic, the carry start; `pilot4_validation_cells.jsonl`; time and tray force of the successes as median / p90 / max):**

| Steps | All | PASS tray | REWORK tray | FAIL bin | Damage | Time (s) | Tray force (N) | Release std |
|---|---|---|---|---|---|---|---|---|
| 50k | 4/60 | 0/30 | 0/11 | 4/19 | 0 | | | 0.367 |
| 100k | 12/60 | 0/30 | 0/11 | 12/19 | 0 | | | 0.371 |
| 150k | 20/60 | 1/30 | 0/11 | 19/19 | 0 | 8.28 / 14.06 / 15.35 | 25.9 (one) | 0.372 |
| 200k | 39/60 | 13/30 | 7/11 | 19/19 | 1 | 7.9 / 10.51 / 11.45 | 25.6 / 29.9 / 36.3 | 0.368 |
| 250k | 50/60 | 27/30 | 11/11 | 12/19 | 1 | 6.05 / 9.06 / 9.45 | 23.8 / 27.6 / 34.4 | 0.365 |
| 300k | 43/60 | 29/30 | 11/11 | 3/19 | 1 | 5.2 / 5.71 / 7.5 | 22.7 / 27.5 / 36.1 | 0.365 (the fall starts) |
| 350k | 44/60 | 30/30 | 11/11 | 3/19 | 0 | 4.9 / 5.29 / 7.2 | 21.9 / 28.0 / 31.2 | 0.267 |
| 400k | **60/60** | 30/30 | 11/11 | **19/19** | 0 | 4.95 / 7.23 / 9.25 | 22.4 / 28.2 / 40.5 | 0.192 |
| 450k | 60/60 | 30/30 | 11/11 | 19/19 | 0 | 4.58 / 5.06 / 5.35 | 22.3 / 30.0 / 47.8 | 0.139 |
| 500k | 60/60 | 30/30 | 11/11 | 19/19 | 0 | 4.5 / 4.9 / 5.3 | 21.5 / 29.4 / 44.9 | 0.097 |
| 550k | 60/60 | 30/30 | 11/11 | 19/19 | 0 | 4.55 / 4.81 / 5.1 | 20.6 / 27.9 / 40.2 | 0.070 |
| 600k | 60/60 | 30/30 | 11/11 | 19/19 | 0 | 4.5 / 4.81 / 5.3 | 22.0 / 27.6 / 30.0 | 0.050 |
| 650k | 59/60 | 29/30 | 11/11 | 19/19 | 1 | 4.45 / 4.8 / 4.9 | 20.4 / 27.5 / 31.8 | 0.050 |
| **700k (final)** | **60/60** | **30/30** | **11/11** | **19/19** | 0 | **4.55 / 4.91 / 5.35** | **20.8 / 26.8 / 46.1** | 0.050 |

- **The first 300k reproduced pilot 2 exactly** (the same success and per-target counts at every validation to 300k), as the code and config said they should.
- **The bin recovered within 100k of the fall starting:** 3/19 at 300k and 350k, **19/19 at every validation from 400k to 700k.** The trays held through the fall (41/41 at each but 650k: 40/41, one damage episode).
- **Against the gate: GO.** The trays by 300k (40/41); the bin 19/19 at 600k, 650k and 700k (the gate: at least 14 of about 15).
- **The release's noise** (`pilot4_noise.txt`) stayed at 0.365-0.372 with no ceiling (as pilot 2), then sat on the ceiling all the way down to 0.050.

**The final checkpoint on fresh training-stream episodes** (`probes/pr1_probe_ckpt.py`):

| Probe | Result | Time of successes (median / p90 / max) | Tray force (median / p90 / max) |
|---|---|---|---|
| 24 bin episodes (730000+), deterministic | **24/24** | 2.95 / 3.05 / 3.05 s | |
| 24 bin episodes (730000+), stochastic | 24/24 | 2.88 / 3.05 / 3.1 s | |
| 100 episodes (700000+), deterministic | **100/100** (96.3-100 %): PASS 48/48, REWORK 28/28, bin 24/24 | 4.55 / 4.86 / 5.9 s | 21.8 / 27.2 / 47.0 N |

- **Pilots 1 and 2's bin problem is gone at the final checkpoint:** the deterministic release lets go over the bin as fast as the stochastic one (2.95 against 2.88 s median).
- **Tray force (a watch, not a failure):** the median is about pilot 1's (21.8 against 20.6 N), but the largest tray forces reach 44.9-47.8 N at some validations and 47.0 N in the 100-episode probe, near the 50 N success limit. Pilot 1's maximum was 37.4 N.
- **Not a comparison with the script** (the scope note at the top): the times are the policy's alone.

**For the 3-seed round 1** (`configs/cell_place_ppo_r1.yaml`, already the pilot's recipe at 1M steps, the late ceiling included): pilot 4 ran at about 42 steps/s beside other work, so about 6.5 h per seed alone, longer with two seeds at once (the targets' limit).

## 10. Round 1: three seeds (seed 2 stopped at 937k; its 900k checkpoint is its policy, the user's decision)

*`configs/cell_place_ppo_r1.yaml` at `de50ac7`, 1M steps per seed, `runs/cell_place_r1_seed{0,1,2}`. Seeds 0 and 1 together from 2026-12-02 09:46 (7 h 54 min and 8 h 14 min, part of it beside other work on the machine); seed 2 from 17:40.*

**Seed 2 did not finish.** It stopped at about 937k steps at 23:21 on 2026-12-02, with no error and no exit in its log, after its 900k validation and checkpoint. The most likely cause is the WSL VM shutting down: the session that held it open was stopped when Windows ran low on memory. **The user's decision (2026-12-03): no rerun from scratch; seed 2's policy is its 900k checkpoint,** the last one it saved. This departs from the round's rule (the final checkpoint of a 1M run). A rerun would most likely retrace the same run: seed 0 repeated pilot 4's validations exactly.

**Validation (60 training-stream episodes, deterministic, the carry start; `seed{0,1,2}_validation_cells.jsonl`):**

| Steps | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 100k | 12/60 | 23/60 | 15/60 |
| 200k | 39/60 | 56/60 | 16/60 (bin 3/19) |
| 300k | 43/60 (bin 3/19) | 43/60 (bin 3/19) | 53/60 (bin 14/19) |
| 400k | 60/60 | 45/60 (bin 4/19) | 57/60 (bin 16/19) |
| 500k | 60/60 | 60/60 | 57/60 (bin 16/19) |
| 600k | 60/60 | 60/60 | 57/60 (bin 16/19) |
| 700k | 60/60 | 60/60 | 56/60 (bin 16/19, PASS 29/30) |
| 800k | 60/60 | 60/60 | 57/60 (bin 16/19) |
| 900k | 60/60 | 60/60 | **56/60** (bin 16/19, PASS 29/30): its policy |
| 1M (final) | **60/60** | **59/60** (PASS 29/30, not seated) | (stopped at 937k) |

**Each seed's policy on fresh training-stream episodes** (`probes/pr1_probe_ckpt.py`; seed 0 and 1 the final checkpoint, seed 2 its 900k one):

| Probe | Seed 0 (1M) | Seed 1 (1M) | Seed 2 (900k) |
|---|---|---|---|
| 24 bin episodes (730000+), deterministic | **24/24**, 2.95 s median | **24/24**, 2.9 s | **19/24**, 2.8 s |
| 24 bin episodes, stochastic | 24/24, 2.88 s | 24/24, 2.8 s | 19/24 (the same 5 episodes) |
| 100 episodes (700000+), deterministic | **100/100** | **100/100** | **95/100**: trays 76/76, bin 19/24 |
| Time of successes (median / p90 / max) | 4.55 / 4.8 / 5.1 s | 4.35 / 4.65 / 5.45 s | 4.45 / 4.85 / 5.3 s |
| Tray force (median / p90 / max) | 21.4 / 28.3 / 39.2 N | 20.8 / 29.2 / 40.4 N | 22.3 / 27.6 / 32.2 N |
| Tray places over 30 N / 40 N (of 76) | 5 / 0 | 7 / 1 | 4 / 0 |

- **Seeds 0 and 1: every check passed.** 200/200 on fresh episodes between them (Wilson 95 %: 98.1-100 %), every tray seated, every bin release made by the deterministic policy.
- **Seed 2: the trays are perfect (76/76), the bin is not (19/24 in each probe; 16/19 at every validation from 400k to 900k).** It is **not** the release-threshold problem of pilots 1 and 2. In the failed bin episodes (the same ones deterministic and stochastic) the module never goes down to the bin. The lowest gap is about 286 mm, the carry start's height. The hand ends about 610 mm up, with the moves' mean actions about zero and a few release requests, all blocked. In about a fifth of the bin hand-offs the policy rises and stays instead of carrying to the bin. Which hand-offs and why has not been looked at.
- **Across the round's three policies:** 295/300 on fresh training-stream episodes (98.3 %), all 5 failures seed 2's bin. The trays: 228/228.
- **Not a comparison with the script** (the scope note at the top), and **no evaluation set touched**.

### 10.1 Seed 2's bin failures: the flipped hand-off (`probes/pr1_bin_handoffs.py`, `seed2_bin_handoffs_diag.json`)

A bin episode varies only in its hand-off (one of the training pool's 600) and the bin's camera error. Comparing seed 2's 48 bin episodes in the two probes:

- **All 10 failures are hand-offs with the module's rib at π** (`belief_rib` 3.142, the module turned half a turn in the hand: `present_turn_deg` −90 against +90). The bin's aim then keeps the wrist (as the cell's reject does), so the hand faces the bin half a turn round from the usual (`aim_yaw` 2.095 against −1.047). **All 38 successes are rib 0.** The camera error, the belief offset and the unload's force do not separate them.
- **103 of the pool's 600 hand-offs (17 %) are flipped,** so flipped bin starts are about 4 % of the training episodes (the bin's share 0.25).

| Fresh 100 episodes (700000+) | Seed 0 (1M) | Seed 1 (1M) | Seed 2 (900k) |
|---|---|---|---|
| Bin, rib 0 | 19/19 | 19/19 | 19/19 |
| **Bin, flipped (rib π)** | 5/5 | 5/5 | **0/5** |
| Trays, rib 0 | 66/66 | 66/66 | 66/66 |
| Trays, flipped | 10/10 | 10/10 | 10/10 |

- **What the policy sees:** the observation carries the arm's joint angles and the hand's orientation in the target's frame. The tray's aim turns the hand to the pocket, but the bin's keeps the wrist, so a flipped bin start looks unlike any other start: the wrist half a turn round, the hand's axes reversed in the bin's frame. Seeds 0 and 1 learned it from its 4 % share; seed 2 did not (16/19 from 400k to 900k, the same 3 validation episodes).
- **So the round's weakness is one narrow, rare case,** learned or not by the luck of the seed. It is not the release's noise.

## Files

- **Configs:** `configs/cell_place_r1.yaml` (the round's env), `configs/cell_place_ppo_r1.yaml` (the round), `configs/cell_place_ppo_r1_pilot.yaml` (its pilots).
- **Data:** `data/handoff/cell_place_handoffs_train_v2.json` (from `v42-sets` `8d03794`, unchanged).
- **Code:** `src/polypanda/training/fixed_eval.py` (the place's validation rows); `src/polypanda/training/callbacks.py` `LogStdCeilingCallback` with `PPOParams.log_std_final` / `log_std_anneal_steps` (the release's falling noise ceiling, section 7). **Tests:** `tests/test_place_r1.py`.
- **Probes** (diagnostics on training-stream episodes, never an evaluation set):
  - `probes/pr1_place_gate.py` (the gate)
  - `probes/pr1_retract_diag.py` (the retract's time)
  - `probes/pr1_probe_ckpt.py` (a checkpoint on N episodes, deterministic or stochastic, `--where`)
  - `probes/pr1_force_trace.py` (where the force peaks and the time goes)
  - `probes/pr1_bin_trace.py` (the bin's release decision step by step)
  - `probes/pr1_bin_handoffs.py` (seed 2's bin episodes: the hand-off, belief and camera error of each, failed or not)
- **Results** (`results/v4/v42_place_r1/`):
  - `gate.json`, `gate.txt`, `retract_diag.json`
  - `pilot1_validation_cells.jsonl`, `pilot1_curriculum.jsonl`
  - `pilot1_final_det100.json`, `pilot1_final_bin24.json`, `pilot1_final_bin24_stochastic.json`, `pilot1_bin24_by_checkpoint.txt`
  - `pilot1_final_force24.jsonl`, `pilot1_final_force24_summary.txt`
  - `pilot2_validation_cells.jsonl`, `pilot2_curriculum.jsonl`, `pilot2_noise.txt`
  - `pilot2_final_bin24.json`, `pilot2_final_bin24_stochastic.json`, `pilot2_250k_bin24.json`, `pilot2_250k_bin24_stochastic.json`, `pilot2_bin24_by_checkpoint.txt`
  - `pilot3_validation_cells.jsonl`, `pilot3_curriculum.jsonl`, `pilot3_noise.txt`, `pilot3_probe_tray12_final_det.json`, `pilot3_probe_tray12_final_sto.json`
  - `pilot4_validation_cells.jsonl`, `pilot4_curriculum.jsonl`, `pilot4_noise.txt`, `pilot4_final_bin24_det.json`, `pilot4_final_bin24_sto.json`, `pilot4_final_det100.json`
  - Round 1: `seed{0,1,2}_validation_cells.jsonl`, `seed{0,1,2}_curriculum.jsonl`; `seed{0,1}_final_bin24_{det,sto}.json`, `seed{0,1}_final_det100.json`; `seed2_900k_bin24_{det,sto}.json`, `seed2_900k_det100.json`
- **The run** (untracked): `runs/cell_place_r1_pilot1_seed0` (checkpoints every 50k, `final_model.zip`).
- **Re-run:**
  - `uv run python scripts/train.py --config configs/cell_place_ppo_r1_pilot.yaml --name <name>`
  - `uv run python probes/pr1_probe_ckpt.py runs/<run> final --n 100 --seed0 700000`
