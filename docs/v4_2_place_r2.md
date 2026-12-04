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

## Files

- **Code:** `src/polypanda/environments/cell_place.py` (`PlaceVariationConfig.bin_flip_share`, `flipped_handoff`, `draw_episode(flipped=...)`).
- **Configs:** `configs/cell_place_r2.yaml` (the env), `configs/cell_place_ppo_r2.yaml` (the round), `configs/cell_place_ppo_r2_pilot.yaml` (its pilot).
- **Tests:** `tests/test_place_r2.py`.
- **The pilot's results:** `results/v4/v42_place_r2/pilot_validation_cells.jsonl`, `pilot_curriculum.jsonl`, `pilot_final_flipbin24_{det,sto}.json`, `pilot_final_otherbin24_det.json`, `pilot_final_det100.json`.
