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

The centring weight (4.0 per mm), the warm start, the PPO settings and the training options are round 2's.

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

**No-go:** nothing more trains. Diagnose, and bring it to the user; with no round left after this one, the likely end is the round-1 finals locked.

## 4. After a go

As round 2: seeds 0 and 1 together, then seed 2, each from its own round-1 final for 1M steps (`configs/cell_pick_ppo_r3.yaml`, `runs/cell_pick_r3_seed{0,1,2}`), each final then on `cell_pick_dev_v1` (`scripts/evaluate_pick_policy_dev.py`, run from the main checkout). The fallback in [v4_2_targets.md](v4_2_targets.md) decides: any seed's round-3 final, against its own round-1 final, with fewer K1 picks, a K3 miss, or 3 or more fewer downstream insertions, and every seed keeps its round-1 final. The dev results also report the tilt in the hand, as a diagnostic. Then the lock and the one-shot on the held-out sets, with the user.
