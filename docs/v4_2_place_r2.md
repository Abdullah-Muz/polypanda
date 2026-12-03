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

Then the 3-seed round 2, the user's go.

## Files

- **Code:** `src/polypanda/environments/cell_place.py` (`PlaceVariationConfig.bin_flip_share`, `flipped_handoff`, `draw_episode(flipped=...)`).
- **Configs:** `configs/cell_place_r2.yaml` (the env), `configs/cell_place_ppo_r2.yaml` (the round), `configs/cell_place_ppo_r2_pilot.yaml` (its pilot).
- **Tests:** `tests/test_place_r2.py`.
