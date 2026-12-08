# v4.2 the pick skill: development round 2

Round 2 of at most 3 ([v4_2_targets.md](v4_2_targets.md) section 5). Agreed with the user on 2026-12-06, after round 1's dev results and diagnosis ([v4_2_pick_r1.md](v4_2_pick_r1.md) sections 5 and 6).

## 1. Why a round 2

On `cell_pick_dev_v1`, round 1 met K1 and K3 with every seed and missed K4 with every seed. K2 held for seeds 1 and 2 but **seed 0 failed it** (the learned insertion succeeded 183 times from its grasps against 199 from the script's, p = 0.0001).

The diagnosis: every downstream failure from a learned pick was on tester TB, the drawer, whose module is grasped with the hand turned the other way round. There every seed left the module about 1.3 mm off-centre along the pads, always the same way (the script 0.18 mm). The insertion failed more the further off it was, from 3 % under 1 mm to 57 % over 3 mm. Seed 0 has the widest spread (p90 2.72 mm).

In the cell, TB is about a third of the modules, so the offset would also cost the cell's untested modules (C2), for every seed.

## 2. The one change

**The centring cost at success, 1.5 → 4.0 per mm** of the module's offset in the hand (`reward.centre` in `configs/cell_pick_r2.yaml`; the cap of 4 mm unchanged). Nothing else in the env changes; decision 7 of the targets is amended openly for this round.

Why this and not more:
- Round 1's reward already asks for a centred module, only weakly. The training camera's error (widened to the stretch level, σ 1.5 mm) adds an offset the policy cannot see or avoid, and under that noise a linear cost pulls little on a 1.3 mm bias.
- The script reaches 0.18 mm on TB, so a centred grasp on TB is physically there to be learned. The policy's speed comes from gripping while still moving (round 1, section 4), and a stronger cost lets it trade a little of that for centring. K3's margin is large (2.1-2.4 s faster against a bar of 0.5 s).
- One change, so any effect can be traced to it. Training on every quarter turn for the stretch set and a cost on contact force before the grasp (both noted in round 1) stay out.

After pilot 1, the change gained a second part, a cost on the module's height in the hand (section 5). It is still the one change: the centring cost at success.

**Training** (`configs/cell_pick_ppo_r2.yaml`): each seed warm-started from **its own round-1 final checkpoint** (weights, observation and return normalization, action noise), 1M steps, round 1's PPO settings. The grip's noise ceiling stays at round 1's final log std -3.0 from the first step; the hand keeps its learned noise (log std about -1.7). Validation every 100k on round 1's 60 fixed training-stream episodes.

## 3. The pilot and its go / no-go

**Pilot:** seed 0 (the worst on K2), warm-started from `runs/cell_pick_r1_seed0` final, 500k steps, validation and checkpoints every 50k (`configs/cell_pick_ppo_r2_pilot.yaml`; `runs/cell_pick_r2_pilot_seed0`). Seed 0's round-2 run starts again from round 1's final, not from the pilot.

**Reading** (`probes/pk2_pilot_reading.py`): a probe stream, **not** an evaluation set: 120 episodes from `SeedSequence(777201)`, 60 for TB, 30 for TA and 30 for TC. Round 1's seed 0 final and the pilot's final checkpoint are played on the same episodes, deterministic, each followed by the locked learned insertion.

**Go to the three seeds** if the pilot's final checkpoint, against round 1's seed 0 final on the same episodes, does all of the following:
- **TB's median offset along the pads at most 0.5 mm**;
- picks at least as many (and at least 118 of 120);
- median pick time (all testers) at most **6.45 s** (the script's 6.95 s less K3's 0.5 s);
- TB's downstream insertions at least as many as round 1's.

Otherwise no-go: diagnose from the pilot's checkpoints before anything else trains. The pilot is not a round, and is never scored on the dev set.

## 4. After a go

Seeds 0 and 1 together, then seed 2 (two trainings at once at most), each from its own round-1 final; each final checkpoint then on `cell_pick_dev_v1` by `scripts/evaluate_pick_policy_dev.py` (run from the main checkout).

**The fallback** (in [v4_2_targets.md](v4_2_targets.md) section 4.2, written before round 2 trains): if any seed's round-2 final, against its own round-1 final on `cell_pick_dev_v1`,
- holds fewer picks (K1), or
- misses K3 (paired median time not at least 0.5 s shorter than the script), or
- has **3 or more fewer** downstream insertion successes (K2's count),

then **every seed keeps its round-1 final checkpoint** and round 2 is not used.

## 5. Pilot 1: TB fixed, TA and TC broken; pilot 2

**Pilot 1** (2026-12-06 20:48-21:34, at 511cb06, `runs/cell_pick_r2_pilot_seed0`; reading `results/v4/v42_pick_r2/reading_pilot1.json`). Its training-time validation held 60/60 at every check (70-72 steps, about 20 N, no damage). On the probe, against round 1's seed 0 final:

| | Round 1 seed 0 | Pilot 1 |
|---|---|---|
| Picked | 120/120 | 120/120 |
| Median time (all) | 4.6 s | 4.7 s |
| TB along offset, median (p90) | 1.51 mm (2.56) | **0.05 mm** (1.17) |
| TB downstream insertions | 49/60 | **60/60** |
| TA downstream insertions | 30/30 | **22/30** |
| TC downstream insertions | 29/30 | **24/30** |
| All downstream insertions | 108 | **106** |

The written go rule (section 3) passed on all four counts. But it watched TB's insertions and not the others', and the pilot lost 14 insertions on TA and TC (all `not_released`: the module never seated and the insertion timed out at 30 s). Training the three seeds on it would very likely trip the fallback (3 or more fewer insertions). **Treated as a no-go**, with the user (2026-12-06).

**Why.** On TA and TC the pilot grips the module about **4 mm lower in the hand**: `height_mm` median -3.6 where the insertion still succeeds and -4.6 where it fails, against about 0 for round 1 (pushed on the belt 9.6 mm against 14.6). The centring cost measures the offset across the gripper face only (`offset_mm` = along and across the pads), so the height was free to move, and it moved. The along offset is not the cause there: several new failures are within 0.2 mm of centre.

The height the insertion needs: **every grasp in its training pool** (`data/handoff/insertion_picks_train_v1.json`, 1000 script picks, used to train `insertion_ppo_r2`) sits at `height_mm` **about -1.0** on every tester (-0.93 on TA and TC, -1.04 on TB, each within ±0.01). Round 1's grasps on dev ran from -2.7 to +3.9 mm on TA and TC with no downstream failure. The pilot's TA and TC grasps below -3.7 mm (more than 2.7 mm under the pool's height) failed 14 of 33 times, those above it 0 of 27. (Scripts read only the dev results already scored, the pool and the probe readings.)

**The change for pilot 2**, added to the centring cost at success (`reward.centre_height` in `configs/cell_pick_r2.yaml`; off by default, so v1 and round 1 are unchanged):
- **2.0 per mm of |height_mm - (-1.0)|, capped at 5 mm.** Its own term, not folded into the across-the-face offset: folded in under the 4 mm cap, seed 2's round-1 grasps (+3.15 mm, 4.15 mm off) would start beyond the cap, where the cost is flat and pulls nothing. The cap covers every grasp seen (round 1 at most 4.9 mm off, the pilot at most 3.7). Half the along weight: the height is not blurred by the camera's error (the camera's error is in the plane), and the insertion tolerated a few mm either way in round 1.

**Pilot 2:** as pilot 1, from round 1's seed 0 final again (not from pilot 1), 500k steps, `runs/cell_pick_r2_pilot2_seed0`. Same probe episodes; the reading now also records the median height in the hand.

**Go to the three seeds** if pilot 2's final, against round 1's seed 0 final on the same episodes, does all of:
- TB's median offset along the pads at most 0.5 mm;
- picks at least as many (120/120);
- median pick time (all testers) at most 6.45 s;
- downstream insertions **at least round 1's 108 in all**, and on each tester **at most one fewer** than round 1's (TA at least 29, TC at least 28, TB at least 48).

Otherwise no-go: diagnose before anything trains. Pilots are not rounds. Section 4 (the three seeds and the fallback) is unchanged.

## 6. Pilot 2, and the gate changed after it failed

**Pilot 2** (2026-12-06 22:56-23:40, at ffba7c3, `runs/cell_pick_r2_pilot2_seed0`; reading `results/v4/v42_pick_r2/reading_pilot2.json`). Validation 60/60 at every check; its median steps crept from 70 to 76 over the run. On the probe:

| | Round 1 seed 0 | Pilot 1 | Pilot 2 |
|---|---|---|---|
| Downstream insertions, all | 108 | 106 | **119** |
| TB / TA / TC insertions | 49 / 30 / 29 | 60 / 22 / 24 | **59 / 30 / 30** |
| Picked | 120/120 | 120/120 | 120/120 |
| Median time (all) | 4.6 s | 4.7 s | 4.9 s |
| TA / TC height in the hand, median | +0.0 / -0.9 mm | -3.9 / -3.8 mm | -2.1 / -2.5 mm |
| TB along offset, median (p90) | 1.51 mm (2.59) | 0.05 mm (1.18) | **0.74 mm** (2.24) |
| TB tilt in the hand, median | 1.17° | 0.78° | 0.81° |

Paired against round 1: pilot 2 lost one insertion round 1 made (TB, episode 26) and made 12 that round 1 lost.

**By section 5's rule this was a no-go**: TB's median offset along the pads was 0.74 mm, over 0.5. Every other condition passed, the downstream ones by a wide margin.

**Why the gate was changed.** The offset condition stood in for TB's insertion failures, because in round 1 they rose with the offset. In pilot 2 they do not: TB grasps 2 mm or more off along the pads failed 0 of 13 times (round 1: 5 of 16). In episode 6 round 1 and pilot 2 grasp almost alike (along +2.10 / +1.94 mm, height -1.39 / -1.40 mm), with the same insertion noise; round 1's fails and pilot 2's seats. What differs is the tilt in the hand, 1.10° against 0.83°. On the probe round 1's TB failures rose with tilt (4 of 38 from 1.0 to 1.2°, 7 of 21 from 1.2 to 1.5°), and both pilots grip TB at about 0.8°. So the tilt is likely what mattered and the offset went with it in round 1. This is a reading of small numbers, not checked in a rollout, and section 6 of [v4_2_pick_r1.md](v4_2_pick_r1.md) found no tilt difference within TB on dev.

**The change, made with the user on 2026-12-07 after pilot 2 had failed the rule as written:** the offset condition is dropped from the pilot's gate. The downstream insertions it stood for are the measure (119 against 108, every tester at or above round 1's). Pilot 2 is treated as a go. Nothing binding moves: the gate was a pilot's, not a target, and round 2 is still judged on `cell_pick_dev_v1` by the fallback written before it trained (section 4). The dev results also report the tilt, as a diagnostic.

**Watch in the three seeds:** seeds 1 and 2 were not piloted. They already met K2 in round 1, and their TA and TC grasps sit high (+2.1 and +3.15 mm), so the height cost will move them. If that costs either of them, the fallback returns every seed to round 1. The pick time rose with training (4.6 → 4.9 s at 500k, the round trains 1M); K3's margin is about 1.5 s.

**Launched** 2026-12-07: seeds 0 and 1 together, then seed 2, each from its own round-1 final, 1M steps (`configs/cell_pick_ppo_r2.yaml`, `runs/cell_pick_r2_seed{0,1,2}`), each final then on `cell_pick_dev_v1`.

## 7. The three seeds on dev: the fallback is triggered, every seed keeps its round-1 final

**Run** 2026-12-07 at 18906e4: seeds 0 and 1 trained 09:59-11:22, seed 2 11:28-12:36, all three to 1M steps with exit 0; dev scoring finished 12:41. Results: `results/v4/v42_pick_r2/dev_seed{0,1,2}.json`.

| `cell_pick_dev_v1`, 200 episodes | Seed 0 r1 → r2 | Seed 1 r1 → r2 | Seed 2 r1 → r2 |
|---|---|---|---|
| K1 picked, right way round | 200 → 200 | 200 → 200 | 200 → 200 |
| K2 downstream insertions (script's grasps: 199) | 183 → **196** (p 0.0001 → 0.25) | 196 → **171** (p 0.375 → <0.0001) | 195 → 195 (p 0.22) |
| K3 median time, policy − script | -2.4 → -1.85 s | -2.15 → **+0.85 s** | -2.1 → -1.75 s |
| K4 force, policy / script | 1.95 → 2.06 | 1.92 → 2.07 | 1.90 → 1.93 |
| K5 offset median | 0.73 → 0.68 mm | 0.87 → 0.86 mm | 1.19 → 0.95 mm |
| Tilt median (diagnostic) | 0.94 → 0.68° | 0.87 → 0.60° | 0.68 → 0.61° |
| Fallback | clear | **triggered** (K3 missed; 25 fewer insertions) | clear |

By tester (downstream insertions; median pick time; median height in the hand):

| | TA (59) | TB (78) | TC (63) |
|---|---|---|---|
| Seed 0 r1 → r2 | 59 → 57; 4.55 → 5.20 s; -0.5 → +0.6 mm | 61 → **77**; 4.65 → 5.00 s; +3.2 → +1.4 mm | 63 → 62; 4.55 → 5.20 s; -0.9 → +0.4 mm |
| Seed 1 r1 → r2 | 59 → **44**; 4.75 → **7.95 s**; +2.1 → **-3.6 mm** | 74 → 77; 4.95 → 5.40 s; -1.6 → +0.7 mm | 63 → **50**; 4.75 → **7.95 s**; +2.1 → **-3.4 mm** |
| Seed 2 r1 → r2 | 59 → 56; 4.95 → 5.15 s; +3.15 → -1.9 mm | 73 → **78**; 4.75 → 5.55 s; -1.5 → +0.4 mm | 63 → 61; 4.95 → 5.15 s; +3.1 → -2.0 mm |

**The rule (section 4) applies as written: seed 1's round-2 final misses K3 and makes 3 or more fewer downstream insertions than its round-1 final, so all three seeds keep their round-1 finals.** Round 2 is spent; one round remains of the three allowed.

**What happened.** Seeds 0 and 2 did what pilot 2 did: TB fixed (77 and 78 of 78), TA and TC about level, the pick about 0.4-0.6 s slower. Seed 1 went past the height it was pulled toward: its TA and TC grasps moved from +2.1 to -3.5 mm, 2.5 mm under the reference (-1.0 mm) and as low as pilot 1's, which failed the insertion the same way (pilot 1: below -3.7 mm, 14 of 33 failed). Its TA and TC picks also slowed by 3.2 s. The slowdown showed in training: the validation's median steps went 71, 71, 75, 93.5, 106.5, 94.5, 111.5, 177, 148, 137 over the ten checks (seeds 0 and 2 ended at 80 and 76), while validation success stayed 60/60. Why seed 1 overshot and slowed is not yet diagnosed.

**Where the targets stand, with the round-1 finals:** K1 met for every seed; K2 met for seeds 1 and 2, not seed 0 (183 against 199, p 0.0001); K3 met for every seed; K4 and K5 missed for every seed. The held-out sets have not been touched.

## 8. Diagnosis: why seed 1 failed

Done 2026-12-07 after the dev results, with the user's go; on the probe stream (`probes/pk2_pilot_reading.py`'s 120 episodes), never on dev or the held-out sets. Nothing trained.

**Seed 1, checkpoint by checkpoint** (round-1 final, then round 2's checkpoints; downstream insertions TB/TA/TC; TA and TC medians):

| Reading | Insertions | TA/TC height | TA/TC pick time | TB pick time |
|---|---|---|---|---|
| Round 1 final | 118 (58/30/30) | +2.0 mm | 4.75 s | 5.00 s |
| 100k-300k | 117-119 | +2.0 to +2.2 mm | 4.75-4.80 s | 4.95-5.10 s |
| 400k | 117 (60/29/28) | +2.5 mm | **6.12 s** | 5.20 s |
| 500k | 114 (56/30/28) | +2.3 mm | 6.65 s | 5.40 s |
| 600k | 116 (56/30/30) | **-2.9 mm** | 5.95 s | 5.43 s |
| 700k / 800k / 900k | 110 / 97 / 92 | -3.3 / -1.7 / -4.3 mm | 6.80 / 10.10 / 8.57 s | 5.35-5.55 s |
| Final | 109 (60/25/24) | -3.6 mm | 7.95 s | 5.40 s |

**1. The slowdown is in the lift, and the reward did not pay for it.** Traced step by step on probe episodes, seed 1's round-2 final approaches, closes the grip (step 29) and holds the module (step 40) exactly when its round-1 final does (28, 39); all the extra time is after the grasp, 94-100 steps from held to the carry posture on TA and TC against 31. It lifts with the vertical action at about 0.3 (round 1: 1.0, the limit; round 2's seeds 0 and 2: 0.7-0.9), and drifts sideways into the box's edge on the way (its 52-65 box clips). Forcing the vertical action to 1.0 while held, the same policy on the same 26 episodes moves the module in the hand by at most 0.14 mm (offset), 0.03 mm (height) and 0.02° (tilt), is 3.1 s faster on TA and TC, and earns 0.75 more return per episode: the module is held rigidly once grasped, so the slow lift buys nothing. It is drift the reward did not correct: the only pull toward a fast lift is the time cost, 0.01 per step, and 65 steps cost 0.65, what 0.16 mm of offset costs. Every round-2 seed's validation episodes lengthened (seed 0: 70 to 80 steps, seed 2: 72 to 76, seed 1: 71 to 137-177), and seed 1's own training return fell (5.4 to 1.2): it got worse by its own objective. The slowdown began at 400k, before the height moved.

**2. The height cost pulled a good seed into the failure zone.** Seed 1's TA and TC grasps sat at +2.0 mm in round 1 and inserted 30/30 on each. The cost (2.0 per mm off -1.0 mm) held them there for 500k steps, then they jumped past -1.0 to -2.9 mm and swung between -1.7 and -4.3 mm; the TA and TC insertions failed from 700k. The jump comes from closing deeper: the grip closes 4.5-6.5 mm above the module's centre against round 1's 9.5-9.8. The insertion's tolerance is one-sided: on TA and TC it failed only below about -3.5 mm (pilot 1, seed 1 here), and round 1's grasps from -2.7 to +3.9 mm all inserted. A cost pulling every grasp to -1.0 mm moved grasps that were fine.

**What round 3 changes** (agreed with the user 2026-12-07): [v4_2_pick_r3.md](v4_2_pick_r3.md). The counterfactual: `probes/pk2_lift_counterfactual.py`. The checkpoint readings (`probes/pk2_pilot_reading.py`) are in `~/scratch/logs/v42_pick_r2/diag/`, not committed; `probes/pk3_pilot_gate.py` reproduces the table from them (and flags the drift from 400k).
