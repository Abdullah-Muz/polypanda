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

## 4. Pilot

*(to come)*
