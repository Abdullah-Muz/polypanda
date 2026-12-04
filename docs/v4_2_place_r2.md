# v4.2 the place skill: development round 2

*Branch `v42-place-r2` (from `v42-place-r1` `3aae047`), 2026-12-03. Round 2 of at most 3 for the place ([v4_2_targets.md](v4_2_targets.md) sections 4.1 and 5). Round 1, its pilots and its results: [v4_2_place_r1.md](v4_2_place_r1.md).*

*Scope: **no evaluation set touched.** Validation and probes use training-stream episodes only, as in round 1.*

## 1. Why a round 2

Round 1 (`v4_2_place_r1.md` section 10) gave three policies. Seeds 0 and 1 passed every check (100/100 each on fresh training-stream episodes). Seed 2 stopped at 937k, and by the user's decision its 900k checkpoint is its policy: 95/100, with every failure a bin episode.

The diagnosis (section 10.1 there): **every one of seed 2's bin failures (0/10) is a flipped hand-off**, the module held half a turn round in the hand (its rib at π). The bin's aim keeps the wrist, so this start looks unlike any other to the policy. It is 17 % of the pool (103 of 600), so about 4 % of the training episodes. Seeds 0 and 1 learned it (10/10 each); seed 2 did not, which was down to the luck of the seed.

## 2. The one change (the user, 2026-12-03)

**Half the FAIL-bin training episodes draw a flipped hand-off** (`PlaceVariationConfig.bin_flip_share` 0.5, `configs/cell_place_r2.yaml`). Flipped bin starts go from about 4 % of the training episodes to about 12.5 %.

- **Training only.** `CellPlaceConfig.for_evaluation()` drops it, so the validation and every probe draw from the pool as it is: the task as evaluated is round 1's exactly (`tests/test_place_r2.py`). The evaluation sets are drawn on their own.
- **Everything else as round 1:** the env (the bin's share 0.25, the speed-matched aim and retract, every v4.2 condition), the PPO settings, the late release-noise ceiling (pilot 2's noise to 300k, falling to std 0.05 by 600k), 1M steps per seed. `configs/cell_place_ppo_r2.yaml` is `cell_place_ppo_r1.yaml` with the new env.
- **Without the share, the draw is unchanged:** round 1's recorded draws reproduce (`tests/test_place_r2.py`).
- **Probes** can now ask for flipped or other hand-offs (`probes/pr1_probe_ckpt.py --flipped yes|no`, reset option `flipped`).

## 3. The pilot

One seed, **seed 2** (the seed round 1 lost the flipped bin with; the new draw changes its whole run anyway), 700k steps, validation and checkpoints every 50k (`configs/cell_place_ppo_r2_pilot.yaml --seed 2`).

**Its gate:**
- As round 1's pilot 4: the trays by about 300k; the bin at least 14 of about 15 (here of 19) at each validation from 600k, the trays kept.
- **The flipped bin on the final checkpoint:** 24 flipped bin episodes (`--where fail_bin --flipped yes`, seeds 730000+), deterministic, at least 23/24. Also the 24 others, and 100 fresh episodes as round 1.

### 3.1 Its result: GO (2026-12-03)

Run `cell_place_r2_pilot_seed2`, 11:03 to 14:44 (700k steps), clean exit.

**Validation** (60 training-stream episodes, deterministic; `results/v4/v42_place_r2/pilot_validation_cells.jsonl`):

| steps | bin (19) | pass tray (30) | rework tray (11) | all (60) | main failures |
|---|---|---|---|---|---|
| 50k-250k | 19 | 0 | 0 | 19 | the trays not released (hover) or not seated |
| 300k | 16 | 1 | 0 | 17 | not released 16, not seated 19 |
| 350k | 3 | 9 | 0 | 12 | not released 21, not seated 17, damage 3 |
| 400k | 0 | 17 | 7 | 24 | not released 20, not seated 16 |
| 450k | 2 | 26 | 11 | 39 | not released 17 (the bin), not seated 4 |
| 500k | 16 | 30 | 11 | 57 | not released 3 |
| 550k | 19 | 30 | 11 | **60** | none |
| 600k | 19 | 30 | 11 | **60** | none |
| 650k | 19 | 30 | 11 | **60** | none |
| 700k | 19 | 30 | 11 | **60** | none |

As round 1's pilot 4: the bin by the noise first, the trays from 350k once the ceiling falls, the bin lost while the release learns to wait for the floor (400k-450k), then back as the ceiling closes. At 700k: time median 4.7 s, tray force median 25.2 N (max 39.7), no damage, nothing knocked.

**The final checkpoint** (`probes/pr1_probe_ckpt.py`, training-stream episodes, the pool as it is):

| probe | result | time (median, p90, max) s |
|---|---|---|
| flipped bin, 24, deterministic (seeds 730000+), **the gate: >= 23/24** | **24/24** | 3.25, 3.30, 3.70 |
| flipped bin, 24, stochastic | 24/24 | 2.82, 3.19, 3.55 |
| other bin, 24, deterministic (seeds 730000+) | 24/24 | 4.28, 4.94, 5.25 |
| 100 fresh episodes, deterministic (seeds 700000+) | **99/100**: bin 24/24, pass tray 47/48, rework tray 28/28 | 4.60, 4.96, 5.40 |

Round 1's seed 2 (900k) was 0/10 on the flipped bin; this pilot, the same seed with the oversampled draw, 24/24 deterministic.

The one failure of the 100 (episode 10, a pass tray): not released. The module came to 7 mm over the floor (the interlock: 5 mm), its 233 release requests were all blocked, and it ended 308 mm up, moving away. Not a bin episode and not the flipped start; round 1's seeds 0 and 1 passed the same episode.

**Every part of the gate met: GO** for the 3-seed round 2 (`configs/cell_place_ppo_r2.yaml`, seeds 0, 1, 2, 1M steps), on the user's go.

## 4. Round 2: seeds 0 and 1 (2026-12-03 to 04)

`configs/cell_place_ppo_r2.yaml` at `67074fb`, 1M steps each, launched together 22:28. Seed 0 6:01 h, seed 1 6:18 h, both exit 0. Seed 2 started after them, 04:46 (the user: seeds 0 and 1, then seed 2 and every seed's final probes, automatically).

**Validation** (60 training-stream episodes, deterministic; bin of 19 / pass tray of 30 / rework tray of 11 / all of 60; `results/v4/v42_place_r2/seed{0,1}_validation_cells.jsonl`):

| steps | seed 0 | seed 1 |
|---|---|---|
| 100k | 19 / 0 / 0 / 19 | 19 / 0 / 0 / 19 |
| 200k | 19 / 1 / 0 / 20 | 19 / 0 / 0 / 19 |
| 300k | 19 / 1 / 0 / 20 | 19 / 23 / 10 / 52 |
| 400k | 19 / 20 / 7 / 46 | 19 / 29 / 11 / 59 |
| 500k | 19 / 30 / 11 / **60** | 19 / 30 / 11 / **60** |
| 600k | 17 / 30 / 10 / 57 | 19 / 30 / 11 / **60** |
| 700k | 17 / 30 / 11 / 58 | 19 / 30 / 11 / **60** |
| 800k | 18 / 30 / 11 / 59 | 19 / 30 / 11 / **60** |
| 900k | 19 / 30 / 11 / **60** | 19 / 30 / 11 / **60** |
| 1M | 18 / 30 / 10 / 58 | 19 / 29 / 11 / 59 |

Unlike the pilot, neither seed lost the bin while the trays were learned. Seed 0 loses one or two bin episodes from 600k (not released).

**The final checkpoints** (`probes/pr1_probe_ckpt.py`, training-stream episodes, the pool as it is; times median, p90, max):

| probe | seed 0 | seed 1 |
|---|---|---|
| flipped bin, 24, deterministic (730000+) | **20/24** (2.85, 3.10, 3.20 s) | **24/24** (3.10, 3.15, 3.20 s) |
| flipped bin, 24, stochastic | 24/24 | 24/24 |
| other bin, 24, deterministic (730000+) | **22/24** | 24/24 |
| 100 fresh, deterministic (700000+) | **98/100**: bin 23/24, pass 47/48, rework 28/28 | **99/100**: bin 24/24, pass 48/48, rework 27/28 |
| 100 fresh: time; tray force (median, p90, max) | 4.53, 4.85, 6.00 s; 22.7, 28.2, 36.3 N | 4.45, 4.61, 5.15 s; 21.2, 26.9, 30.3 N |

Round 1 for comparison (section 10 there, the same 100 episodes): seeds 0 and 1 100/100 each, seed 2 (900k) 95/100.

**Seed 0's bin failures (7 of its 148 deterministic bin episodes above) are all one kind: the module carried over the bin and never let go.**
- The 4 flipped: at the release point (offset 0), no release request at all; the policy's mean release action stayed about -0.35, then it carried the module up and away (ending about 300 mm up).
- The 3 others (2 of the other 24, 1 of the 100): 6-7 release requests, every one refused by the interlock, then carried away likewise.
- Its successful bin releases show why: the deterministic release action sits close to the threshold (0). Flipped successes release on the first request with a mean of about -0.12 over the last steps; the others need 10-11 requests with the mean at -0.01 to +0.01. A small change in the start decides it. Stochastically (the same flipped 24) it is 24/24.
- Seed 1's bin releases are well clear (first request, the mean -0.27 to -0.30 after it).

**The two seeds' other failures:** seed 0, 1 pass tray not seated (7 mm over the floor, 60 of 61 release requests blocked, then seated at 4.3 mm too late, 1.2 mm off); seed 1, 1 rework tray not released (down to 0.4 mm, its one request blocked, then carried 188 mm up).

## 5. Round 2: seed 2 (2026-12-04)

Launched 04:46 when seeds 0 and 1 ended, at `67074fb`; 5:54 h, exit 0 (10:41).

**Validation** (bin of 19 / pass tray of 30 / rework tray of 11 / all of 60; `results/v4/v42_place_r2/seed2_validation_cells.jsonl`). Its first 700k repeat the pilot's exactly (section 3.1: the same seed and config, runs deterministic per seed):

| steps | seed 2 | time of the successes (median, p90, max) s |
|---|---|---|
| 100k / 200k | 19 / 0 / 0 / 19 | |
| 300k | 16 / 1 / 0 / 17 | |
| 400k | 0 / 17 / 7 / 24 | |
| 500k | 16 / 30 / 11 / 57 | |
| 600k | 19 / 30 / 11 / **60** | 4.90, 5.25, 5.65 |
| 700k | 19 / 30 / 11 / **60** | 4.70, 5.10, 5.70 |
| 800k | 19 / 30 / 11 / **60** | 4.55, 4.71, 5.20 |
| 900k | 19 / 30 / 11 / **60** | 4.50, 4.76, 5.10 |
| 1M | 19 / 30 / 11 / **60** | 4.45, 4.66, 4.85 |

**The final checkpoint:**

| probe | seed 2 |
|---|---|
| flipped bin, 24, deterministic (730000+) | **24/24** (2.95 s each) |
| flipped bin, 24, stochastic | 24/24 |
| other bin, 24, deterministic (730000+) | **24/24** |
| 100 fresh, deterministic (700000+) | **100/100**: bin 24/24, pass 48/48, rework 28/28; time 4.43, 4.66, 5.05 s; tray force 23.8, 29.5, 44.8 N |

Round 1's seed 2 (900k): 0/10 on the flipped bin, 95/100. Its bin releases here are clear of the threshold, as seed 1's: every one on the first request, the mean release action -0.10 to -0.16 after it.

## 6. Round 2 in all

| 100 fresh episodes (700000+), deterministic | seed 0 | seed 1 | seed 2 | all |
|---|---|---|---|---|
| round 1 (seed 2 at 900k) | 100 | 100 | 95 | 295/300 |
| **round 2** | 98 | 99 | **100** | **297/300** |

| bin, deterministic (flipped 24 + other 24 + the 100's 24) | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| round 2 | **65/72** | 72/72 | 72/72 |

- **The one change worked for what it was for:** seed 2 learned the flipped start (24/24 deterministic, against 0/10), and with it every check.
- **Seed 0's bin release is marginal** (section 4): its 7 bin failures are all "carried over the bin, never let go", its deterministic release action near the threshold; stochastically 24/24.
- **Against the targets (section 4.1 there: per seed, at most 5 failures in `place_final_v1`'s 624):** 100 episodes cannot resolve a rate under 1 %. Seed 0's 2/100 and seed 1's 1/100 do not rule the bar in or out; the training stream's mix (bin 25 %) is not the set's (bin 48 of 624, about 8 %).

## 7. Round 2 on the development set (the user, 2026-12-04)

The first named set this skill's policies have run on: `place_dev_v1` (312 episodes, 24 per target: 8 PASS pockets, 4 REWORK pockets and the bin, so the bin about 8 % as in `place_final_v1`), the one the targets' development comparisons are made on. The final and stretch sets untouched. `scripts/evaluate_place_policy_dev.py` (at `6c165b9`): each round 2 seed's final checkpoint, deterministic, in its own run's env, each episode from its own start and noise seed, judged by the env; paired episode by episode with the fair script's run on the same set (`results/v4/v42_sets/place_dev.json`, 312/312 at `ce33a69`). Results: `results/v4/v42_place_r2/seed{0,1,2}_final_place_dev.json`.

| on `place_dev_v1` | seed 0 | seed 1 | seed 2 | the script |
|---|---|---|---|---|
| success | **305/312** (95.4-98.9 %) | **311/312** (98.2-99.9 %) | **312/312** (98.8-100 %) | 312/312 |
| failures | not seated 4, not released 3 | not released 1 | none | none |
| only this failed / only the script (McNemar exact p) | 7 / 0 (**p 0.016**) | 1 / 0 (p 1.0) | 0 / 0 | |
| time, median, p90, max s | 4.60, 4.95, 15.0 | 4.50, 4.75, 15.0 | 4.50, 4.70, 5.40 | 6.10, 6.35, 15.80 |
| **P2:** paired median time, policy - script | **-1.45 s** | **-1.50 s** | **-1.55 s** | |
| tray force, median, p90, max N | 22.9, 30.1, 43.0 | 21.4, 27.2, 39.9 | 23.5, 31.2, **49.8** | 9.8, 15.8, 30.4 |
| **P3:** p90 tray force, policy / script | 1.91 | 1.72 | 1.98 | |
| tray modules over 30 N / over 50 N | 30 / 0 | 11 / 0 | 40 / 0 | 1 / 0 |

**Against the targets** (section 4.1 there; per seed on `place_final_v1`'s 624, and P2 **or** P3):
- **P1, at most 5 failures in 624:** seed 2 (0 in 312) and seed 1 (1 in 312, about 2 in 624) are on course; **seed 0 is not**: 7 in 312 is about 14 in 624, and significantly more than the script (p 0.016).
- **P2, at least 0.5 s faster:** all three, by about 1.5 s (the trays about 1.5-1.6 s, the bin 0.15-0.75 s).
- **P3, 20 % gentler:** none; every seed's p90 tray force is 1.7-2.0 times the script's. P2 is enough (the targets: faster **or** gentler).
- **The force's tail:** no module over 50 N, but seed 2's highest is 49.8 N, at the damage limit.

**Seed 0's 7 failures:**
- **4 tray modules not seated, tilted about 10°** (gap 3.2-4.8 mm, 1.3-2.6 mm off): rework pocket 0 twice (episodes 34, 86), pass pocket 6 twice (123, 253). Released, then tilted on the pocket's edge; the camera's call and the physical rule both say not seated. Not seen in the training-stream probes (2 of its 100 failed there: 1 not seated, 1 bin). Why: section 8.
- **2 bin modules not released** (section 4's kind: carried over the bin, never let go).
- **1 rework module** (pocket 0, episode 203) carried away unreleased, 242 mm up.

*(Corrected 2026-12-04, section 8's diagnosis: this list first said 5 tilted, 3 of them at rework pocket 0; the rows say 4, as above.)*

Seed 1's one failure: a pass tray module carried away unreleased (263 mm up, peak 39.9 N on the way).

## 8. Diagnosis: seed 0's failures and how much is chance (the user, 2026-12-04)

No training; the policies and the env unchanged. Probes: `probes/pr2_dev_trace.py` (step-by-step traces of chosen `place_dev_v1` episodes), `probes/pr2_dev_noise.py` (the set's episodes with other noise draws).

**1. The outcomes depend on the noise draw, not on the run's order or machine.** Replayed alone, seed 0's episodes 34 and 86 succeeded. The cause: every observation draws the force sensor's noise from the env's rng, and `evaluation/cell_place.run_policy` (which the evaluator uses) starts from a second observation after the reset's, so its noise stream is one draw on from a plain reset-and-step loop's. With that one extra draw the trace reproduces the evaluator exactly (all four tilted failures). Ruled out on the way: the episode order (the env's state after a reset is the same, the physics bit for bit; the few scratch values that survive a reset are cleared or recomputed before use), and torch's thread count. The evaluator itself is deterministic (its first 90 episodes rerun identically). So one pass of the set is one sample of each episode's sensor noise, and for seed 0 some episodes flip with it.

**2. How seed 0 tilts a module** (episodes 34 and 253, against seed 2 on the same and seed 0's own success on episode 8):
- It brings the module down about 6 mm off the pocket's centre (x -5 to -7 mm), onto the pocket's wall: the module rests 7.4 mm over the floor.
- It hovers there, up to 15 steps, without moving to the centre, then lets go; the module drops onto the edge and ends about 10° tilted, 4-5 mm up.
- Seed 2 on the same episode arrives 1-3 mm off, slides the module across the wall's top into the pocket and releases it flat (gap 0). Seed 0's own success (episode 8) arrived 5 mm off on the other side and slid in.

**3. Why the interlock let it go:** the interlock judges the module's bottom from the TCP and the in-hand belief. Pressed down on the wall, the module rides up in the fingers: its true bottom is 7.0-7.4 mm over the floor while the interlock's view is 4.5-5.0 mm, under the 5 mm window. Seed 0 releases as soon as the interlock allows (in its success on episode 8 as well: believed 4.6 mm, true 6.3 mm, but centred), centred or not; seeds 1 and 2 centre first.

**4. How often, over more noise draws:** each round 2 seed on the set's 312 starts with 4 more noise draws (reset seed + 1000003·k, k = 1-4), 1248 more episodes per seed, with the original pass 1560:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| failures, original pass / 4 new passes | 7 / 5, 4, 3, 5 | 1 / 1, 0, 0, 0 | 0 / 0, 0, 1, 2 |
| failures in 1560 | **24 (1.54 %)** | **2 (0.13 %)** | **3 (0.19 %)** |
| expected in `place_final_v1`'s 624 (the bar: at most 5) | **about 9.6** | about 0.8 | about 1.2 |
| what failed | bin not released 12 (of 120 bin episodes, 10 %); not seated 10 (rework 0: 4, pass 6: 4, pass 7, rework 1); not released on a tray 2 | not released on a tray 2 | **damage 3** (tray force over 50 N, highest 69.7 N; pass pockets 0, 1, 2) |

- **Seed 0 would very likely fail P1** (a Poisson mean of 9.6 gives at most 5 about 8 % of the time). Half its failures are the bin's marginal release (section 4), most of the rest the wall release above.
- **Seeds 1 and 2 are on course** (at most 5 in 624 with over 99 % chance each at these rates).
- **Seed 2's failures are all the force tail** flagged in section 7: three tray modules over 50 N in 1248 new episodes.

The probes' rows: `results/v4/v42_place_r2/noise_draws/seed{s}_{shifts}.json`.

## 9. Round 2 locked; what a round 3 could have tried (not run)

**The one-shot, as it came** (at the lock `dbf9f6d`; [v4_2_targets.md](v4_2_targets.md) section 4.1): on `place_final_v1` seeds 0, 1 and 2 seated 620, 619 and 623 of 624 against the script's 624, each about 1.5 s faster: **every seed a win** (P1 and P2; P3 met by none). Seed 0 did better than the development estimate below (4 failures against about 9.6 expected), seed 1 worse (5, at the limit). On the stretch set (no bar): 297, 293 and 308 of 312 against the script's 299.

**The user (2026-12-04):** round 3 is not needed; round 2 is locked as it is (the lock: [v4_2_targets.md](v4_2_targets.md) section 4.1). A round 3 was estimated at about 18-20 h (a change and its tests 1 h, a seed-0 pilot 4 h, seeds 0 and 1 together 6-6.5 h, seed 2 6 h, the checks 1 h); it would retrain all three seeds, and would have put seeds 1 and 2 (each over 99 % likely to hold P1 at the measured rates) at risk to repair one.

What could have fixed seed 0's failures, recorded for a later version:

1. **The interlock's height is fooled on a wall (10 of seed 0's 24 failures in 1560).** Pressing the module down on a pocket's wall pushes it about 2.5 mm up in the fingers, so the interlock's believed bottom (TCP plus the in-hand belief) reads under the 5 mm window while the true bottom is 7.0-7.4 mm up (section 8.3).
   - **Over the pocket, not just near the floor:** the tray's interlock could also require the module believed within a few mm of the believed pocket's centre in x and y, as the bin's already requires the module over its mouth. A release on the wall's top would then be refused and the policy would have to centre first, which seeds 1 and 2 learned on their own.
   - **Or read the height from the hand's force:** while the arm presses down (the measured vertical force above the module's weight), the believed height is not trusted, or a release is refused.
   - Either changes the env's rule for the policy only; the script's place has its own seat check (the camera's), so the comparison is unchanged in kind. Needs a pilot: a stricter interlock can also slow the release or leave modules held (pilot 3's lesson: a change to the release can stop the trays being learned).
2. **The bin's release decision near its threshold (12 of the 24).** Seed 0's deterministic release action over the bin sits about 0.01 from the threshold (section 4); stochastically it releases 24/24.
   - **The ceiling to the end of training, or lower:** the release's noise ceiling falls to std 0.05 by 600k and holds; a ceiling falling further (or the whole run's last 200k at std 0.02) would make the deterministic release what training rewards.
   - **A margin in the reward:** a small cost for a release action between 0 and a margin (say 0.2) while over the bin's mouth, so the mean is pushed clear of the threshold either way.
   - **The share again:** the flipped-bin share fixed seed 2's bin (24/24 from 0/10); a higher bin share overall (0.25 to 0.35) gives the release more updates late in training.
3. **The force's tail (seed 2: 3 damage failures in 1560, up to 69.7 N).** Every seed presses 1.7-2.0 times the script's p90 (P3 met by none). A force cost above 30 N in the reward, or the contact reflex's threshold lowered from 35 N, would trade some of the 1.5 s for force; P3 might then be met as well as P2.
4. **The seed's luck.** Two of three seeds in each round were strong (round 1: seeds 0 and 1; round 2: seeds 1 and 2), and the seed that failed differed. More seeds per round (with a pre-registered rule for which are reported) would not be allowed by the targets as fixed (every seed reported, none chosen after the results), so the fixes above are the honest route.
5. **Evaluation's noise stream (no fix needed, noted):** `evaluation/cell_place.run_policy` starts from a second observation after the reset's, so its sensor noise is one draw on from a plain reset-and-step loop's (section 8.1). Every comparison here used it the same way; a later version could start from the reset's observation, as training does.

## Files

- **Code:** `src/polypanda/environments/cell_place.py` (`PlaceVariationConfig.bin_flip_share`, `flipped_handoff`, `draw_episode(flipped=...)`).
- **Configs:** `configs/cell_place_r2.yaml` (the env), `configs/cell_place_ppo_r2.yaml` (the round), `configs/cell_place_ppo_r2_pilot.yaml` (its pilot).
- **Tests:** `tests/test_place_r2.py`.
- **The development-set check:** `scripts/evaluate_place_policy_dev.py`; `results/v4/v42_place_r2/seed{0,1,2}_final_place_dev.json`.
- **The pilot's results:** `results/v4/v42_place_r2/pilot_validation_cells.jsonl`, `pilot_curriculum.jsonl`, `pilot_final_flipbin24_{det,sto}.json`, `pilot_final_otherbin24_det.json`, `pilot_final_det100.json`.
- **The round's results:** `results/v4/v42_place_r2/seed{s}_validation_cells.jsonl`, `seed{s}_curriculum.jsonl`, `seed{s}_final_flipbin24_{det,sto}.json`, `seed{s}_final_otherbin24_det.json`, `seed{s}_final_det100.json`.
