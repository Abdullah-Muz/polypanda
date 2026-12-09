# v4.2 the pick skill: development round 3, the last

Targets, sets and the fallback: [v4_2_targets.md](v4_2_targets.md) section 4.2 (round 3's amendment, 2026-12-07). Round 2 and its diagnosis: [v4_2_pick_r2.md](v4_2_pick_r2.md) sections 7 and 8.

## 1. Why a round 3

Round 2 is not used. Its fallback applied as written: seed 1's round-2 final missed K3 (+0.85 s against the script) and made 171 downstream insertions on `cell_pick_dev_v1` against its round-1 final's 196, so every seed keeps its round-1 final. With the round-1 finals, seed 0 misses K2 (183 insertions from its picks against 199 from the script's, p 0.0001).

Round 2 also showed that what it aimed at can be fixed: seeds 0 and 2 inserted 77 and 78 of 78 on TB (round 1: 61 and 73), and seed 0 met K2 (196, p 0.25). Seed 1 failed for two reasons found in the diagnosis, both in the reward:
- **the lift slowed after the grasp** (seed 1 to a third of full speed, every seed somewhat), which the reward did not pay for (a full-speed lift changes nothing in the hand and earns more) and the time cost, 0.01 per step, was too weak to pull back;
- **the height cost pulled every grasp to -1.0 mm**, and moved seed 1's TA and TC grasps from +2.1 mm, where they inserted 30/30, to -3.6 mm, where the insertion fails. The insertion's tolerance is one-sided: on TA and TC it failed only below about -3.5 mm, and round 1's grasps from -2.7 to +3.9 mm all inserted.

Round 3 is the last of the three rounds allowed. If it is not used, the round-1 finals are locked.

## 2. The two changes

From round 2's env (`configs/cell_pick_r3.yaml`; test: `test_the_round_3_config_is_round_1_with_the_centring_and_time_costs_changed`):

- **The height in the hand costs only outside a band:** 2.0 per mm beyond [-2.5, 3.5] mm, capped at 5 mm (`reward.centre_height_band`; off by default, so v1, rounds 1 and 2 are unchanged; test: `test_the_height_band_prices_only_the_height_outside_it`). The lower edge sits about 1 mm above where the insertion starts failing and just above round 1's lowest grasp that inserted (-2.7 mm); it still stops pilot 1's drift down (-3.9 mm). The upper edge is just under round 1's highest TA/TC grasps (+3.9 mm): nothing above failed, but nothing much higher was seen, so the cost keeps grasps from wandering up into the unknown. Inside the band a grasp costs nothing, so a seed whose grasps already insert is not moved.
- **The time cost 0.01 → 0.03 per step.** A 65-step slow lift now costs about 2.0, what 0.5 mm of offset costs, instead of 0.65. The centring weight stays 4.0 per mm: 1 mm of offset still costs as much as 133 steps. The finish move (scripted, a fixed number of steps) also costs three times more, a constant that teaches nothing.

The centring weight (4.0 per mm), the warm start, the PPO settings and the training options are round 2's, except that from pilot 2 on the learning rate falls linearly from 1e-4 to 0 over the run (section 6; test: `test_round_3_trains_as_round_2_with_the_learning_rate_decayed_to_zero`).

## 3. The pilot and its go / no-go

**The pilot:** seed 1, the seed that drifted, from its round-1 final, **the full 1M steps** (round 2's drift began at 400k; a shorter pilot would not see it), `configs/cell_pick_ppo_r3.yaml` under the run name `runs/cell_pick_r3_pilot_seed1`, checkpoints every 100k. It is not seed 1's round-3 run, which starts again from round 1. Pilots are not rounds.

**Its reading:** round 1's seed 1 final and every pilot checkpoint (100k to 900k, and the final) on round 2's probe stream (`probes/pk2_pilot_reading.py`, 120 episodes: 60 TB, 30 TA, 30 TC; not an evaluation set), each with the downstream learned insertion.

**Go to the three seeds** if, against round 1's seed 1 final on the same episodes (fixed in `probes/pk3_pilot_gate.py`, which prints the verdict):
- at **every** checkpoint (the drift check):
  - the median pick time on TA and TC at most round 1's + 0.5 s (5.25 s), on TB at most round 1's + 0.5 s (5.50 s);
  - the median height in the hand on TA and TC inside the band, [-2.5, 3.5] mm;
- at the **final** also:
  - every pick held the right way round (120/120);
  - downstream insertions on each tester at most one fewer than round 1's (TB at least 57, TA at least 29, TC at least 29).

On round 2's seed 1 checkpoints the rule says no-go from 400k (the pick time), which is the drift it is meant to catch.

**No-go:** nothing more trains. Diagnose, and bring it to the user; with no round left after this one, the likely end is the round-1 finals locked. (Pilot 1 was a no-go, section 5; pilot 2 followed, section 6.)

## 4. After a go

As round 2: seeds 0 and 1 together, then seed 2, each from its own round-1 final for 1M steps (`configs/cell_pick_ppo_r3.yaml`, `runs/cell_pick_r3_seed{0,1,2}`), each final then on `cell_pick_dev_v1` (`scripts/evaluate_pick_policy_dev.py`, run from the main checkout). The fallback in [v4_2_targets.md](v4_2_targets.md) decides: any seed's round-3 final, against its own round-1 final, with fewer K1 picks, a K3 miss, or 3 or more fewer downstream insertions, and every seed keeps its round-1 final. The dev results also report the tilt in the hand, as a diagnostic. Then the lock and the one-shot on the held-out sets, with the user.

## 5. Pilot 1: no-go, at the final only

Pilot 1 trained 2026-12-07 16:02 to 18:07 (commit 80a403d; constant learning rate 1e-4). The gate as written (`results/v4/v42_pick_r3/pilot1_gate.txt`):

| reading | picked | insertions TB / TA / TC | TA/TC time (s) | TB time (s) | TA/TC height (mm) | TB tilt (°) |
|---|---|---|---|---|---|---|
| round 1, seed 1 final (base) | 120/120 | 58 / 30 / 30 | 4.75 | 5.00 | +2.03 | 0.92 |
| 100k | 120/120 | 41 / 30 / 30 | 4.85 | 5.00 | +2.10 | 0.67 |
| 200k to 800k | 120/120 | 59-60 / 30 / 29-30 | 4.70-4.85 | 4.93-5.05 | +2.11 to +2.76 | 0.63-0.83 |
| 900k | 120/120 | 59 / 30 / 29 | 4.80 | 5.00 | +2.48 | 0.70 |
| 1M (one update before the final; read after the gate) | 120/120 | 58 / 30 / 28 | 4.80 | 4.95 | +2.18 | 1.00 |
| **final** | 120/120 | **56 / 26 / 27** | 4.75 | 5.00 | +2.12 | 1.01 |

**What round 3 aimed at worked.** Every checkpoint passed the drift check: the pick time stayed within 0.1 s of round 1's, and the TA/TC height inside the band, near round 1's +2 mm. Round 2's slowdown and height drift did not recur.

**The final failed on the insertions** (TB 56, TA 26, TC 27; needed 57, 29, 29), and the diagnosis says it was the last update, not a trend:
- `model_1000000_steps`, saved one PPO update (4,096 steps) before the final (1,003,520 steps), read on the same 120 episodes (`results/v4/v42_pick_r3/pilot1_reading.json`): 116 insertions (58 / 30 / 28) against the final's 109. **Not one of the 120 grasps is the same** between the two: a single update at the full rate moves every grasp. (Had it been the final it would still have missed the gate, by one TC insertion: the gate's margin, one per tester, is about the size of this jitter.)
- The final's medians are unchanged (height +2.12 mm, time 4.75 s). Its failures are in the tails: the 9 episodes 900k inserted and the final did not have grasps up to 4.3 mm along the pads, down to -4.9 mm in height, and about 1.0° of tilt.
- The swings run through the whole run: TB's median height moves by mm from checkpoint to checkpoint, and 100k inserted only 41 of 60 on TB.

So which checkpoint ends the run is luck at a constant learning rate: the final is whichever update came last. Nothing more trained; the user was asked (2026-12-08).

## 6. Pilot 2: the learning rate decayed to zero

Agreed with the user (2026-12-08) after section 5. Pilots are not rounds; round 3 is still unused.

**The one change:** the learning rate falls linearly from 1e-4 at the start to 0 at the end of the 1M steps (`ppo.learning_rate_final: 0.0` in `configs/cell_pick_ppo_r3.yaml`, a trainer option added in d2, when a constant rate let validation drift down after early peaks; the door's v3 round 3 also used a decay). The late updates get small, so the policy settles instead of ending on a swing. The reward, the warm start and every other setting are pilot 1's. The three seeds, after a go, use the same config.

**The pilot:** seed 1 again, from its round-1 final, 1M steps, run name `runs/cell_pick_r3_pilot2_seed1`, read as pilot 1 was (round 1's seed 1 final and every checkpoint, 100k to 900k and the final, on the probe stream).

**The gate is section 3's, unchanged** (`probes/pk3_pilot_gate.py`, the same file and limits): every checkpoint's TA/TC and TB time and TA/TC height; at the final, 120/120 picked and insertions TB ≥ 57, TA ≥ 29, TC ≥ 29.

**Go:** section 4. **No-go:** nothing more trains, and the round-1 finals are locked (with seed 0 missing K2); there is no pilot 3.

**The risk, known before it trains:** seeds 1 and 2's round-1 finals already make 196 and 195 downstream insertions on `cell_pick_dev_v1` against the script's 199, so the fallback (3 or more fewer on any seed) leaves little room even after a go.

## 7. Pilot 2: go

Pilot 2 trained 2026-12-08 at 18a858b, 11:35 to 13:06 (1M steps, exit 0). A first start at 10:32 was paused (SIGSTOP) to free the CPU and lost when WSL restarted with only its 100k checkpoint written; it was moved out of `runs/` (`~/scratch/logs/v42_pick_r3/pilot2_interrupted`), never read, and the pilot started again from round 1's seed 1 final, same commit and config. The gate as written (`probes/pk3_pilot_gate.py`; `results/v4/v42_pick_r3/pilot2_gate.txt`, the readings `pilot2_reading_{a,b,c}.json`):

| reading | picked | insertions TB / TA / TC | TA/TC time (s) | TB time (s) | TA/TC height (mm) | TB tilt (°) |
|---|---|---|---|---|---|---|
| round 1, seed 1 final (base) | 120/120 | 58 / 30 / 30 | 4.75 | 5.00 | +2.03 | 0.92 |
| 100k to 400k | 120/120 | 57-60 / 30 / 29-30 | 4.80 | 4.80-4.90 | +1.70 to +2.02 | 0.56-0.72 |
| 500k to 700k | 120/120 | 58-60 / 30 / 29-30 | 4.80-4.85 | 4.85-4.90 | +2.20 to +2.48 | 0.53-0.66 |
| 800k, 900k | 120/120 | 60 / 30 / 30 | 4.75-4.80 | 5.00-5.03 | +3.00, +3.06 | 0.72-0.77 |
| **final** | **120/120** | **60 / 30 / 30** | 4.80 | 4.95 | +2.94 | 0.65 |

**GO:** every checkpoint inside the limits (TA/TC time ≤ 5.25 s, TB ≤ 5.50 s, TA/TC height in [-2.5, 3.5] mm), and the final picked 120/120 with insertions TB 60, TA 30, TC 30 (needed 57, 29, 29). With the learning rate decayed, the late checkpoints no longer swing: 800k, 900k and the final all insert 120 of 120.

**One thing to watch, not a gate condition:** the TA/TC height in the hand drifted up through the run, from about +2.0 mm (100k to 400k) to +2.9 to +3.1 mm (800k to the final), close to the band's top (+3.5 mm), above which nothing much was ever seen inserting.

## 8. The three seeds on dev: the fallback is clear, the round-3 finals are the policies

**Run** 2026-12-08 at 18a858b (`results/v4/v42_pick_r3/launch_r3_seeds.sh`, `chain.log`): seeds 0 and 1 trained 13:36 to 15:19 and 15:22, seed 2 15:30 to 17:08, all three to 1M steps with exit 0 (1.6-1.8 h each); dev scoring by `scripts/evaluate_pick_policy_dev.py` from the main checkout finished 17:15. Results: `results/v4/v42_pick_r3/dev_seed{0,1,2}.json` (and `.log`), against round 1's `results/v4/v42_pick_r1/dev_seed{0,1,2}.json`, both paired with the speed-matched script (`results/v4/v42_sets/pick_dev.json`).

| `cell_pick_dev_v1`, 200 episodes | Seed 0 r1 → r3 | Seed 1 r1 → r3 | Seed 2 r1 → r3 |
|---|---|---|---|
| K1 picked, right way round | 200 → 200 | 200 → 200 | 200 → 200 |
| K2 downstream insertions (script's grasps: 199) | 183 → **197** (p 0.0001 → 0.63) | 196 → 197 (p 0.38 → 0.63) | 195 → 198 (p 0.22 → 1.0) |
| K3 median time, policy − script | -2.40 → -2.30 s | -2.15 → -2.10 s | -2.10 → -2.00 s |
| K4 force, policy / script | 1.95 → 1.91 | 1.92 → 1.93 | 1.90 → 1.94 |
| K5 offset median (p90) | 0.73 (2.16) → 0.66 (1.70) mm | 0.87 (1.97) → 0.57 (1.47) mm | 1.19 (2.24) → 1.12 (2.01) mm |
| Tilt median (diagnostic) | 0.94 → 0.61° | 0.87 → 0.74° | 0.68 → 0.92° |
| Fallback: fewer K1 picks / K3 missed / 3 or more fewer insertions | no / no / no (+14) | no / no / no (+1) | no / no / no (+3) |
| **Fallback** | **clear** | **clear** | **clear** |

By tester (downstream insertions; median pick time; median height in the hand):

| | TA (59) | TB (78) | TC (63) |
|---|---|---|---|
| Seed 0 r1 → r3 | 59 → 59; 4.55 → 4.60 s; -0.5 → -0.3 mm | 61 → **75**; 4.65 → 4.78 s; +3.2 → -2.0 mm | 63 → 63; 4.55 → 4.60 s; -0.9 → -1.0 mm |
| Seed 1 r1 → r3 | 59 → 59; 4.75 → 4.80 s; +2.1 → +3.0 mm | 74 → 76; 4.95 → 4.95 s; -1.6 → +2.2 mm | 63 → 62; 4.75 → 4.80 s; +2.1 → -1.1 mm |
| Seed 2 r1 → r3 | 59 → 59; 4.95 → 5.10 s; +3.15 → -1.3 mm | 73 → 76; 4.75 → 4.65 s; -1.5 → -0.4 mm | 63 → 63; 4.95 → 5.10 s; +3.1 → -1.35 mm |

**The rule (section 4, the targets' fallback) applies as written: no seed's round-3 final holds fewer picks, misses K3 or makes 3 or more fewer downstream insertions than its round-1 final, so the round-3 finals are the pick's policies** (`runs/cell_pick_r3_seed{0,1,2}`, final checkpoint), to be locked.

**What changed.** Round 3 kept what round 2 fixed and lost what broke it: seed 0's TB grasps insert 75 of 78 (round 1: 61), the downstream failures fall from 17, 4 and 5 to 3, 3 and 2 (episode 109 fails from every seed's grasps, and from round 1's), and no seed slowed: each is within 0.15 s of its round-1 time, about 2 s faster than the script. Seed 1's TA height went to +3.0 mm, near the band's top as in pilot 2, and still inserted 59 of 59.

**Where the targets stand on dev, with the round-3 finals (development only, no target changed):** K1 met by every seed; K2 met by every seed (seed 0 now too); K3 met by every seed (-2.0 to -2.3 s); **K4 missed by every seed** (the median peak force 1.9 times the script's, against a bar of 0.8: the 20 N `force_soft`); **K5 missed by every seed** (0.57-1.12 mm against 0.3 mm). The win on dev is K3 alone. The held-out sets have not been touched.

Next: the pick lock and the one-shot on `cell_pick_final_v1` ([v4_2_targets.md](v4_2_targets.md), the pick lock).
