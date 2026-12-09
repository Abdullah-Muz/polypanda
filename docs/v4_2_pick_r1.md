# v4.2 the pick skill: development round 1

Round 1 trains the pick for insertion (`cell_pick`; [v4_2_pick_env.md](v4_2_pick_env.md)) by **pure PPO with a hover-start curriculum**. The camera error is widened to the stretch level for training, and the centring weight is 1.5 per mm. These are the user's decision 7 ([v4_2_targets.md](v4_2_targets.md) section 2). The targets are K1–K4 (section 4.2 there), paired with the speed-matched scripted pick: 200/200 on the dev set, 6.95 s median, 10.5 N, 0.56 mm offset.

## 1. What was built

`CellPickTrainingConfig` is the env's `training` block. Its options apply to training only and are off by default. `CellPickConfig.for_evaluation()` drops them, so validation, the dev probes and the evaluation sets all run the cell's own start and camera.

| Option | What it does |
|---|---|
| `hover_share` | The share of **drawn** episodes that start with the open hand hovering over the believed module (GraspV4Env's preclose start, which used 0.2). The TCP is 4–8 cm above the believed centre (`hover_height`; the module's top is 3 cm above it), within 1 cm along each grasp-frame axis (`hover_xy`), and the yaw within 25° of the commanded one, inside the wrist's range (`hover_yaw`). The arm is put there at rest by the cell's IK and settles for `settle_steps`. The pick's start is then taken again from there, so the clock, counters and potentials start at that point. The episode, the module, the belt and the camera are the same as the ordinary start's: the hover draws come after the episode's. If the IK misses, the episode starts as usual. Episodes given explicitly (`options["episode"]`) never hover. |
| `camera` | The camera's error on the module for the drawn training episodes: (σ xy m, its clip, σ yaw °, its clip). Round 1 uses the stretch set's (0.0015, 0.004, 1.0, 3.0). |

`info["hover"]` (on reset and on every step) says which start an episode had.

**Checked:**
- From the hover start, a crude servo-descend-grip-lift controller (not a policy) picks **30/30** under the widened camera, in a median 4.75 s, with 1.17 mm offset.
- The hand lands within about 4 mm of the drawn hover point, from the arm's give under gravity.
- The module moves less than 0.06 mm. The commanded grasp is the same as the ordinary start's (to 1e-15 rad).
- Tests are in `tests/test_cell_pick.py`:
  - the r1 config is v1's plus the training options;
  - `for_evaluation` drops them;
  - the hover start's placement, clock and untouched module;
  - explicit episodes never hover;
  - the widened camera's draws.
- The evaluation sets still redraw to their digests.

## 2. The round's configs

**`configs/cell_pick_r1.yaml`** is `cell_pick_v1.yaml` unchanged, plus three settings:
- `training.hover_share: 0.3`;
- `training.camera: [0.0015, 0.004, 1.0, 3.0]`;
- `fast_scripts: true`. This makes the env's finish move (to the carry posture, counted in the pick's time) the speed-matched one, the same as the paired fair script's.

**`configs/cell_pick_ppo_r1.yaml`** uses the PPO settings the place was locked on (`cell_place_ppo_r2.yaml`):
- 4 subprocess envs × 1024 steps;
- learning rate 1e-4, constant;
- 5 epochs, target KL 0.02, entropy 0.001, γ 0.995;
- a 256×256 network;
- log std −1.6 for the hand's moves and turn.

It also carries over **the place's lesson for a gripper's one-shot decision.** The grip's log std starts at −1.0 (std 0.37) and is learned freely until 300k steps. It then sits under a ceiling that falls to −3.0 (std 0.05) by 600k, and is held there. In the place's pilot 2, a free std of 0.37 let the noise make the release, a decision the deterministic policy never learned. The grip here is the same kind of output.

The run is 1.5M steps per seed (the place used 1M; a pick episode is about 140 steps by the script). Validation runs every 100k on 60 fixed training-stream episodes (`eval_seed` 100000), as evaluated.

**`configs/cell_pick_ppo_r1_pilot.yaml`** is the same run cut to 700k steps, past the ceiling, with validation and checkpoints every 50k. Seed 0. Its 700k steps are the first 700k of seed 0's full run.

## 3. The pilot's go / no-go

Go to the three seeds if the pilot's deterministic validation (as evaluated) does all of the following:
- picks at least 55 of 60;
- with its median time under the script's 6.95 s;
- with no rising knock or wrong-way count by 700k.

Otherwise I diagnose first, from the pilot's checkpoints on the dev set.

## 4. Pilot (seed 0, 700k steps): GO

Run `runs/cell_pick_r1_pilot_seed0` took 1 h 03 min (about 240 steps/s alongside other jobs) and peaked at 0.65 GB resident.

**Validation** (60 fixed episodes, deterministic, as evaluated):

| Steps | 50k | 100k | 150k | 200k | 300k | 400k | 500k | 600k | 700k |
|---|---|---|---|---|---|---|---|---|---|
| Picked | 22 | 40 | **60** | 60 | 60 | 60 | 60 | 60 | 60 |
| Median episode, steps | 400 | 232 | 194 | 143 | 101 | 87 | 79 | 78 | 76 |

There were no knocks or wrong-way grasps after 50k (one knock at 50k).

**Paired with the speed-matched script** (the final checkpoint, 60 probe-stream episodes from `SeedSequence(777001)`; not an evaluation set):

| | Pilot | Script |
|---|---|---|
| Picked | 60/60 | 60/60 |
| Time, p10 / median / p90 | 4.75 / **4.90** / 4.95 s | 6.90 / 7.00 / 7.05 s |
| Paired time difference, median | **−2.15 s** | |
| Offset in the hand, p10 / median / p90 | 0.36 / 1.21 / 2.90 mm | 0.08 / 0.60 / 1.33 mm |
| Peak external force, median | **20.9 N** (before the grasp) | 10.5 N (after it) |
| Module moved on the belt before the weld, median / p90 | 11.7 / 24.4 mm | 0.5 / 1.3 mm |
| Downstream: the locked learned insertion from its grasps | 59/60 | 58/60 (paired: 2 gained, 1 lost) |

**How it is faster:** the policy descends at full speed, about 0.2 m/s, and starts the grip about 10 mm above the believed centre while still moving down. The fingers meet the module at about 21 N vertical, which is the reward's `force_soft` of 20 N: no cost below it. The hand then keeps moving, up and sideways, through the 0.6 s grip cycle, carrying the module by friction before the grasp assist welds it. The grip and the lift overlap; the script does them one after the other.

**Against the targets** (a dev-free reading, for the go only):
- K1: plausible (60/60).
- K2: holds here.
- K3: a large win.
- K4: a miss, since the force is about 2× the script's.
- K5: a miss.

Under section 4.2 of the targets, K3 alone makes a win, as the place's time did with its force higher.

**Go** by the rule written before the pilot: 60/60, median time under 6.95 s, no knocks or wrong-way grasps. Seeds 0 and 1 started first, then seed 2.

**A stretch-like probe** (asked for by the user after the go, to check that the sliding does not knock modules under harder conditions). It used 60 episodes of the stretch set's distribution drawn from a probe stream (`SeedSequence(777101)`, **not** `cell_pick_stretch_v1`): 7 unreadable; rib turns 0/1/2/3: 16/14/14/16.

| | Pilot | Script |
|---|---|---|
| Picked | 54/60: 4 wrong way, 2 not held | 60/60 |
| Median time | 4.8 s | 6.75 s |
| Offset, median / p90 | 1.64 / 4.28 mm | 1.06 / 2.01 mm |
| Furthest from the pick point before the grasp, median / p90 / max | 12.3 / 24.3 / 29.4 mm | 2.8 / 4.9 / 6.7 mm |

- **No knocks:** the module was never pushed past 29.4 mm, against the 40 mm limit.
- **The six failures** were all on modules lying a quarter turn round (rib turn 1 or 3: 6 of 30). There were none at turn 0 or 2, and none on the unreadable modules. Training kept the cell's feeder (`rib_turns` (0,)), so the policy never met a quarter-turned module. The cell's feeder never presents one, so this is a stretch-only weakness. The stretch set is reported with no bar.
- **Decision:** carry on, by the rule set for the probe.

**Not changed, noted for a round 2 if wanted:**
- Training on every quarter turn (`variation.rib_turns` (0, 1, 2, 3)), for the stretch.
- A force cost on contact before the grasp from a lower threshold (for example `force_soft` 10 N before the grasp), and a cost on moving the module before the weld. Either would aim at K4 and the push. Both cost time, and neither is needed for a win.

## 5. The three seeds on `cell_pick_dev_v1`

Trained by the round's config (`configs/cell_pick_ppo_r1.yaml`, 1.5M steps) at `999b675`; each final checkpoint run deterministic on the 200 dev episodes by `scripts/evaluate_pick_policy_dev.py`, paired with the speed-matched script (`results/v4/v42_sets/pick_dev.json`). Results in `results/v4/v42_pick_r1/dev_seed{0,1,2}.json`.

**Seed 2 was trained twice.** Its first run stopped at about 600k steps when WSL restarted (2026-12-04, about 20:01), before any final checkpoint. It was started again from scratch on 2026-12-05 at 14:38, same commit, config and seed, and its validation matched the stopped run's exactly (reward −2.59 at 100k, 0.11 at 200k). The stopped run is kept outside `runs/` (`~/scratch/logs/v42_pick_r1/seed2_interrupted_run`) and was not evaluated.

| | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| K1 held the right way round | 200/200 | 200/200 | 200/200 | 200/200 |
| K2 the learned insertion from the grasps | **183/200** (17 only from the policy's grasps, 1 only from the script's; p = 0.0001) | 196/200 (4 / 1; p = 0.38) | 195/200 (5 / 1; p = 0.22) | 199/200 |
| K3 paired median time difference | −2.40 s | −2.15 s | −2.10 s | (7.0 s median) |
| K4 median peak force | 20.4 N (1.95×) | 20.1 N (1.92×) | 19.9 N (1.90×) | 10.5 N |
| K5 median offset in the hand (p90) | 0.73 (2.16) mm | 0.87 (1.97) mm | 1.19 (2.24) mm | 0.56 mm |
| Module moved on the belt before the weld, median / p90 | 15.2 / 20.6 mm | 21.2 / 25.0 mm | 16.9 / 19.3 mm | 0.5 / 1.3 mm |
| Time, median / p90 | 4.55 / 4.65 s | 4.80 / 5.00 s | 5.00 / 5.00 s | |

**Read (development only, no target changed):**
- K1 and K3 hold for every seed; K4 is missed by every seed (the 20 N `force_soft`, as in the pilot).
- K2: seeds 1 and 2 hold; **seed 0 fails** (17 against 1). Downstream failures shared between seeds: episodes 23, 41 and 109 fail from all three seeds' grasps; 13 and 24 from seeds 0 and 2. Seed 0's own: 35, 40, 67, 88, 92, 102, 142, 154, 162, 163, 180, 190.
- Seed 0's K2 is diagnosed next (section 6), before deciding between locking round 1 and a round 2.

## 6. Why seed 0 fails K2: the drawer, and the offset along the pads

From the dev results alone (`probes/pk1_downstream_by_tester.py`, which runs nothing):

- **Every downstream failure from a learned pick is on tester TB, the drawer** (26 over the three seeds: 17, 4 and 5). From TA (lid) and TC (pneumatic) the learned insertion succeeded on every learned grasp (59/59 and 63/63 for each seed); the script's one failure is on TC (episode 57).
- **TB's module is grasped the other way round.** Its keyed nest needs the hand turned half a turn about the vertical against TA and TC (the script's grasp quaternion `[-0.004, -0.707, 0.707, 0.004]` against `[-0.004, -0.707, -0.707, -0.004]`).
- **On TB every seed leaves the module off-centre along the pads, in one direction:** median +1.33 / +1.32 / +1.38 mm (p90 2.72 / 2.16 / 2.34) against the script's +0.18 (p90 1.02). On TA and TC seeds 0 and 1 stay near zero (medians −0.6 to −0.1 mm); seed 2 is about +1.1 mm on every tester.
- **On TB the insertion fails more the further off-centre the module is** (the three seeds pooled):

| Along the pads | below 0 | 0–1 | 1–1.5 | 1.5–2 | 2–2.5 | 2.5–3 | 3 mm and over |
|---|---|---|---|---|---|---|---|
| Insertions failed | 0/10 | 2/71 (3 %) | 4/54 (7 %) | 6/47 (13 %) | 7/34 (21 %) | 3/11 (27 %) | 4/7 (57 %) |

  On TA and TC no offset failed, though few learned grasps there are beyond 2 mm (16).
- **Seed 0 has the widest spread on TB** (p90 2.72 mm), hence its 17. Its failures also came on the tighter nests (median clearance 0.31 mm against 0.40 mm for its TB successes); its tilt does not differ (1.22° against 1.19° median).
- **The offset is not from how far the module was pushed** (for seed 0 the correlation between the push and the offset is 0.12 on TB). It comes with the grasp: the policy starts the grip while still moving and carries the module by friction before the weld (section 4). With the hand turned the other way for TB, the slip most likely lands on one side of the pads; this is a reading of the numbers, not checked in a rollout.
- **Why the drawer's insertion is less tolerant than the lid's and the pneumatic's** is not settled here. The locked insertion was trained with the module centred in the hand, so an offset is an aiming error it cannot see; why that error matters more in the drawer's nest is left open.

**For the decision** (lock round 1, or a round 2): the pick's own K1 and K3 hold, and K2's failures come from one tester and one measurable quantity, the offset along the pads on TB. A round 2 aimed at K2 would weigh the offset along the pads on the flipped grasp, for example a larger or one-sided centring cost, or a cost on the module's slip before the weld. Seeds 1 and 2 already pass K2 on dev with the same habit, only less of it.
