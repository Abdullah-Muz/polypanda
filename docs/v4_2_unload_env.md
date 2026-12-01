# v4.2: the unload skill's environment (`cell_unload`)

*Built on branch `v42-unload-env` (from main `f17796f`), 2026-11-30, for [v4_2_plan.md](v4_2_plan.md) section 4.3 and [v4_2_targets.md](v4_2_targets.md) section 4.3 (U1-U3), after the place and pick envs ([v4_2_place_env.md](v4_2_place_env.md), [v4_2_pick_env.md](v4_2_pick_env.md)), whose structure it copies. **Build and test only: no training round, no evaluation set drawn** (section 6 proposes the distribution for the targets' amendment; nothing is drawn until the user approves it). The episodes used here are the fair baselines' development stream (`[20261210, i, k]`, [v4_2_fair_baselines.md](v4_2_fair_baselines.md) sections 3.2 and 9.3) and fresh streams of their own, never an evaluation set. Raw results: `results/v4/v42_unload_env/`. Rates have Wilson 95 % intervals; times and forces are median / p90 / max.*

## 0. The short version

- **The environment** `cell_unload` (`environments/cell_unload.py`, `CellUnloadEnv`): the insertion's environment in reverse. Its scene, three testers and nests, per-episode variation (tester pose, clearance, chamfer, nest camera), camera belief, 2 ms nest-force watch and rest-target / external-force measurements are InsertionEnv's, reused by subclassing (nothing in `insertion.py` changed). The start is the insertion's end state: the module seated and released, its key in the slot, the robot at the tester's stop in the carry posture with the hand open. The policy sees only what a real cell has (the camera's estimate of the module, the nest's estimate, its joints, its gripper, the wrist and joint-torque force readings), never the true pose. It acts with the insertion's 5-D hand motion plus a **"close the gripper"** action, through a **compliant layer set to the cell's compliant pull** and the shared speed limits.
- **Success = U1**, the same rule for the script and a policy: out and held in the carry posture, **no jam** (the grasp weld never stretched over 2 mm in the nest), **not cocked over 2° in the hand**, **nest force never over 50 N at any 2 ms step**, within **15 s** (300 steps; proposed).
- **The script match** (300 episodes of the fair baselines' own stream, section 3):
  - **The cell's own speed-matched compliant unload, run from the env's start and judged by the env: 300/300 (98.7-100 %)**, 5.80 / 7.60 / 7.60 s, nest force 8.9 / 19.1 / 30.8 N. Against the fair baselines' recorded unloads of the same 300 episodes (300/300, 5.80 / 7.60 / 7.60 s, 9.0 / 19.3 / 32.0 N): **the same time in 298 of 300 episodes** (the other two ±0.1 s), force within 0.08 N in half the episodes.
  - **The env's scripted unload through the env's step loop (`ScriptedUnloadPolicy`): 300/300 (98.7-100 %)**, 5.95 / 7.70 / 7.80 s, nest force 8.8 / 19.3 / 30.9 N, no jam, nothing cocked, none over 50 N. Paired with the cell's own: **+0.15 s median** (+0.10 to +0.25 s; the env's 10 mm-per-step action cap above the reach zone, as the pick's +0.15 s), the same successes (0 discordant), force difference 0.00 N median, the grasp within 0.002 mm (median; 0.39 mm max).
- **Live in the cell:** `PolicyUnload` runs the env live on the test cell's scene. **The equivalence test** `test_a_skills_actor_through_its_live_env_is_its_envs_episode[unload]` **runs and passes** (bit-identical observations, actions and outcome, the speed governor in the loop), and a whole test-cell shift with a learned-unload actor in the unload slot keeps the slot's contract, with the cell's own 2 ms watch reading the same force as the env's.
- **Smoke PPO** (4,096 steps, 1 process): trains end to end at **70 steps/s**, **0.77 GB** peak (the env alone 0.42 GB, 9-10 ms per step). Estimate **about 3-4.5 h per 1M steps** per seed with the insertion's 8-env recipe on this shared machine (section 5).
- **For the user** (section 6): the proposed distribution of `unload_dev_v1` / `unload_final_v1` / `unload_stretch_v1`, the hand-off source, and the round-1 choices.

## 1. What was built

| File | What |
|---|---|
| `src/polypanda/environments/cell_unload.py` (new) | `CellUnloadEnv`, its config `CellUnloadConfig`, `ScriptedUnloadPolicy` (the cell's speed-matched compliant unload as a policy of the env) |
| `src/polypanda/evaluation/cell_unload.py` (new) | `baseline_episode` (the fair chain's stream), `run_cell_script` (the cell's own unload from the env's start), `run_actor`, `summary`, `paired` |
| `scripts/evaluate_cell_unload.py` (new) | `reproduce` and `summary` (section 3) |
| `scripts/make_cell_unload_sets.py` (new, **not run**) | the proposed sets of section 6, for after the approval |
| `probes/ue_seats.py` (new) | where the fair cell's insertions leave a module in its nest (section 6.2) |
| `configs/cell_unload_v1.yaml`, `configs/cell_unload_ppo_smoke.yaml` (new) | the task's config (the defaults, written out; a test checks it), the smoke run |
| `tests/test_cell_unload.py` (new) | section 7 |
| **Hooks in shared files** | `environments/tasks.py`: the task `cell_unload` registered. `tests/test_cell_actors.py`: `_unload` hands over the episode's camera estimate of the module (`seen`, as `_pick` does for the belt), so the unload's equivalence case runs. Nothing else in shared code changed: `PolicyUnload` already passed `belief` and `seen` |

## 2. The environment

### 2.1 Scene, episode, start

- **Scene:** InsertionEnv's bare test cell (the robot on its rail, the planned testers A lid, B drawer, C pneumatic with tight keyed nests and stiff contacts, one keyed module), the grasp assist at torque scale 5 (decision 5), the proposed speed limits on the env's controller (a `SpeedGovernor`). Live (`CellUnloadEnv(cfg, scene=cell)`), the cell's own scene and governor.
- **An episode** (`draw_episode`): InsertionEnv's episode by its own code in its order (the tester; its place ±1.5 cm per axis and turn ±10°; its nest's clearance 0.25-0.5 mm per side and chamfer 0.5-1 mm; the nest camera's error σ 0.8 mm clipped at 3 mm, σ 0.5° clipped at 2°), then the unload's own: **where the module sits in its nest** (`seat`: uniform ±0.8 of the clearance along each nest axis, the fair baselines' seated start) and **the camera's error on the module** (`seen_err`: the cell's `CameraModel`, σ 0.8 mm clipped at 3 mm, σ 0.5° clipped at 2°).
- **The start** (`setup`, then `_begin_unload`, the same code as the live `begin_live`): the episode's tester open (a drawer on its index pin), the others shut; the module on the nest's floor where the episode puts it, its key in the slot, released; the robot at the tester's rail stop in the carry posture facing it, the hand open; settled 0.5 s. Measured at the start: seated by the insertion's rule, key error 0, tilt under 0.02°.
- **The commanded grasp** is the cell's (`ScriptedTending.unload`'s rule): the face pair nearest the carry yaw, or at the drawer the face pairs closing across it with the least wrist turn. The policy is told it (the frame's axes).

### 2.2 Observation (60 numbers, `cell-unload-v1-60d`), in the commanded grasp frame

Origin: the camera's estimate of the module's centre; x, y the commanded hand's axes (y the closing direction).

| Group | Size | What |
|---|---|---|
| Arm | 21 | joints, velocities, joint commands |
| Hand | 14 | TCP position and rotation (6-D); the hand target and its yaw; the turn still to make |
| Rest target | 4 | where a target holds the hand still in free air (the measured TCP plus the servos' give under the arm's and the held module's weight, from the joints and the robot's own model), and its yaw: what the compliant pull floats on |
| Believed nest | 6 | the camera's estimate of the nest's centre at its (programmed) rim; the tester's kind (lid, drawer, pneumatic) |
| Gripper | 4 | the fingers' gap (width sensor), commanded closed, grasp held (the assist engaged on a verified grip), finger motor force |
| Force | 10 | the wrist force-torque on the held module (0.1 N, 0.002 N m noise; zero until held); the external force on the robot (0.5 N noise) and its torque about the TCP's vertical (0.01 N m): the Panda's joint-torque estimate, summed from the contacts |
| Time | 1 | share of the 15 s budget |

Not observed: the module's or nest's true pose, the clearance, either camera's error.

### 2.3 Action (`cell-unload-v1-5d`)

- **The hand:** dx, dy, dz in the grasp frame (up to 10 mm per 50 ms step, the insertion's) and a wrist turn (up to 0.08 rad per step: the fast unload turns the wrist at up to 0.076 rad per step, up to 90° at the drawer), summed into a hand target kept within 3 cm of the measured hand, inside a box over the believed module (±5 cm; the TCP never below 5 mm under the believed centre, so the palm stays over the module's top), the yaw inside joint 7's range; the cell's IK.
- **"Close the gripper"** (plan 4.3), the pick's interlocked grasp command: above 0 starts a grasp cycle (the fingers close for the cell's 0.6 s, then the grasp assist engages as in the cell if both fingers press on the module; a miss reopens them), taken only with the TCP within -5 to +20 mm of the believed centre's height. After the cycle, below -0.5 opens the fingers (a regrip) only while the module still sits on its seat (lifted under 2 mm); ignored once it is lifted (no dropping a module out of the nest).
- **The compliant layer:** before the grasp holds, the target may not lead the rest target into a contact by more than 1 mm (the pick's). **While held: the insertion's axis-split admittance set to the cell's compliant pull** (`control/extraction.CompliantPullConfig`'s values): across the nest's axis the target backs off along the horizontal contact force by 0.05 mm per N (at most 1 mm per step) above 2 N; the yaw backs off the twist by 2e-4 rad per N m (at most 0.005 rad) above 0.2 N m; the rise holds while the contacts pull the module down with 15 N or more. A policy that commands the rest target and a steady rise *is* the compliant pull; a policy that commands anything else gets the same back-off. No slow zone and no reflex (the cell's script has neither; the 2 ms watch judges).
- **The speed limits:** the env's controller runs the shared governor (0.65 m/s, 0.20 m/s below 0.27 m, 3 m/s²); live, the cell's.
- **The finish:** once the held module is out and the hand at the carry height, the cell's own last move of the unload puts the arm back in the carry posture (wrist at the carry yaw), counted in the episode's time (speed-matched with `fast_scripts`).

### 2.4 Success and failures (U1; the same rule judges every actor)

Success: **out** (the module's bottom over the true rim by 2 mm, the baselines' "cleared") **and held, in the carry posture; no jam** (the weld's stretch, the module against where the grasp holds it, never over 2 mm while the module is in the nest: the fair baselines' measure, each control step); **not cocked** (the module's axis within 2° of the hand's at the end); **nest force never over 50 N** (InsertionEnv's nest force at every 2 ms physics step); **within 15 s** (300 steps, the finish move included). Failures: `damage`, `jammed`, `knocked` (an unheld module lifted 5 mm or tipped 10° out of its seat), `dropped` (let go once lifted), `not_held`, `not_out`, `not_lifted` (out but not back in the carry posture in time), `cocked`, `non_finite`. Damage, jam, knock and drop end the episode. Measured: time, nest force (2 ms; while held; at the cell's 50 ms), tilt in the hand and in the nest, the weld's stretch, the module's place in the hand, the arm's push on the tester, the layer's and the interlocks' counts.

**Time budget: 15 s, proposed.** The fair unload takes 5.80 s median and 7.60 s at most (the drawer); 15 s is twice that, as the place's 15 s is twice its script's, and leaves a learned policy room for one regrip.

### 2.5 Reward (proposed; `UnloadRewardConfig`)

| Term | Value | Why |
|---|---|---|
| approach, turn | potentials: 10 per m the hand nears the module's centre, 1 per rad the wrist nears the commanded yaw (until held) | shaping toward the grasp |
| grasp | +2 once | the first grasp held |
| extract | potential: 100 per m the held module rises out of its seat (to depth + margin: about +2) | the pull itself |
| out | +3 once | the module first out of the nest, held (the insertion's seat bonus, reversed) |
| lift | potential: 10 per m the held, out module rises to the carry height | the hand-over posture |
| success | +10 once | U1 |
| force | -0.05 per N of the step's peak nest force (2 ms) above **10 N** | gentleness (U3 is the nest force's p90; the fair pull itself is 6 N median, 14 N max) |
| tilt | -0.05 per deg of the held module's tilt in the hand above 1° | against cocking (the hand stands ~0.7° off vertical) |
| collision | -0.02 per N of the arm's push on the tester above 20 N | |
| damage; jam, knock, drop | -10; -5 each (end the episode) | |
| failure | -5 at the end: handed over cocked or not finished | |
| time, action | -0.01 per step, -0.001 × \|hand action\|² | faster; smooth |

The fair script earns about +14 on an episode (the env's own run: success, grasp, out and the potentials, less time). All potential terms are potential-based (they do not change the best policy).

### 2.6 The curriculum (from the start, as the plan expects)

The insertion's **reverse curriculum** (Florensa et al.; v4.1 round 2, after round 1's pure PPO hovered: [v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md)) run backwards, with the same callback (`ReverseCurriculumCallback`) and config class: each training episode starts at a height h drawn uniformly in [low, high]:
- **h < 0:** the module already gripped (the grasp cycle run at the believed module) and pulled -h out of its seat by the compliant layer at the fair pull's 1.5 mm per step; `low` = -15 mm (the module held, its bottom at the rim: the start nearest success);
- **h ≥ 0:** the open hand h over the grip point, aimed at the believed module at the commanded yaw (put where its rest target holds it);
- `high` starts at 5 mm and grows ×1.5 (to the carry start) when the curriculum episodes succeed over 70 %, shrinks under 20 %; **15 % of episodes start at the carry start** (logged apart). Evaluation and validation never use it (`for_evaluation`).

## 3. The speed-matched scripted unload in the env, and the match

**Two scripted actors, both judged by the env's rule:**
- `run_cell_script` (evaluation/cell_unload.py): **the cell's own** `ScriptedTending.unload(pull="compliant")`, aimed at the env's camera estimate, speed-matched (`FastScripts()`), run on the env's controller from the env's start with the env's watches on. It is the fair cell's code, unchanged.
- `ScriptedUnloadPolicy` (environments/cell_unload.py): the same unload **as a policy of the env**, from the observation alone, through the env's step loop and action layer: the move over the believed module with the wrist turned (the fast profile, within the action caps), the fast `vertical` down with its closed loop and arrival settle, the 0.6 s grip, the pull's 4 preload steps at the rest target, the rise at 30 mm/s with the target at the rest target and the rest yaw (the env's layer adds the pull's back-off and hold), until the hand has risen the nest's depth + 5 mm, the fast `vertical` up, the env's finish. It is also the env's `standin_policy` (the equivalence test's actor).

**300 episodes**, the fair baselines' chain stream (`baseline_episode(i)`, i = 0..299: InsertionEnv's draw from `[20261210, i, 0]`, the seat offset from `[.., 1]` as `pr_extract.seated_start` draws it, the module camera's error from `[.., 2]` as `CameraModel.see` draws it), the speed-matched config (`fast_scripts`), the proposed limits, torque scale 5. Testers A/B/C 101/107/92. `results/v4/v42_unload_env/reproduce.json`, `reproduce_summary.json`.

| 300 unloads | Fair baselines (recorded, [v4_2_fair_baselines.md](v4_2_fair_baselines.md) 9.3) | **The cell's own unload, in the env** | **The env's scripted unload (step loop)** |
|---|---|---|---|
| Success by U1 | 300/300 out, 0 jams, 0 cocked | **300/300 (98.7-100 %)** | **300/300 (98.7-100 %)** |
| Time, median / p90 / max | 5.80 / 7.60 / 7.60 s | **5.80 / 7.60 / 7.60 s** | 5.95 / 7.70 / 7.80 s |
| ... lid / drawer / pneumatic (median) | 5.70 / 7.50 / 5.65 s | 5.70 / 7.50 / 5.65 s | 5.85 / 7.65 / 5.80 s |
| Nest force (2 ms), whole unload | 9.0 / 19.3 / 32.0 N | 8.9 / 19.1 / 30.8 N | 8.8 / 19.3 / 30.9 N |
| ... while held (the pull) | 6.1 / 10.4 / 13.8 N | 6.2 / 10.4 / 14.1 N | 6.2 / 10.0 / 14.1 N |
| ... at the cell's 50 ms | | 2.7 / 4.0 / 6.3 N | 2.6 / 3.9 / 6.3 N |
| Over 30 N; over 50 N | 7; 0 | 2; 0 | 2; 0 |
| Tilt in the hand at the end | 0.28 / - / 0.92° (after 1 s) | 0.33 / 0.74 / 0.96° | 0.30 / 0.73 / 0.82° |
| Tilt in the nest (max while held in it) | | 0.47 / 0.76 / 1.31° | 0.46 / 0.75 / 1.21° |
| Weld stretch in the nest (jam > 2 mm) | | 0.17 / 0.22 / 0.79 mm | 0.16 / 0.21 / 0.77 mm |

**Pairing:**
- **The cell's own unload in the env vs the recorded baselines** (same episodes): the same time in **298/300** (the other two ±0.1 s); nest force difference 0.00 N median, |difference| 0.08 N median, 2.7 N p90, 14.9 N in the worst episode. The env's start (the module put on its seat directly) is not bit-identical to the baselines' (which lowered, released and rose), so the contact at the grip, a camera-misaimed finger pressing the module on the wall, differs slightly; the 30 N tail (7 over 30 N there, 2 here, all at the grip, before any pull) is the most sensitive to it.
- **The env's scripted unload vs the cell's own** (the same start): **0 discordant successes**; time **+0.15 s median** (p10 +0.10, max +0.25 s): the env's action layer caps the hand at 10 mm per step, where the cell's speed-matched moves go up to 31 mm per step above the reach zone (the move over the module and the last of the rise to the carry height), as the pick's env script was 0.15 s slower than the cell's pick; nest force difference 0.00 N median (one episode +10.3 N, at the grip); **the module's place in the hand within 0.002 mm** (median; 0.042 mm p90, 0.39 mm max).

**It reproduces.** Run in the env, the cell's own unload is the fair baseline (same times, same forces to a tenth of a newton in most episodes); the env's step-loop script is that unload through the policy's own action layer, 0.15 s slower for the action cap alone.

## 4. Live in the cell's unload slot, and the equivalence test

- **`PolicyUnload`** (control/cell_actors.py, unchanged) builds the live env from a run's `env_config.yaml` and checkpoint (`--unload run:<path>[@final]`, `slots={"unload": ...}`) and hands over the module, the tester, the cell's belief of it and the cell's camera estimate (`seen`, with realistic sensing; without, the env draws its own from the unload skill's stream `[seed, 7, 2]`). The cell's 2 ms `NestForceWatch` runs through the env's steps as its physics hook; the env's own watch beside it.
- **Equivalence** (`tests/test_cell_actors.py::test_a_skills_actor_through_its_live_env_is_its_envs_episode[unload]`, skipped until now): from the same start (`env.setup(ep)`, the env's controller standing in for the cell's), the actor in the unload slot through a live env on the same scene and the env's own episode give **bit-identical observations (sensor noise included), actions and outcome (success, failure, steps, time)**, with the speed governor in the loop. **It passes.** The test's `_unload` now hands over the episode's camera estimate of the module, as `_pick` does.
- **A whole shift** (`tests/test_cell_unload.py`): one module through the planned test cell (feel_v2 door, search insertion, realistic sensing, the proposed limits, the speed-matched scripts, contracts checked) with the unload slot filled by `PolicyUnload` running the env's scripted unload: out and held, the env's judgement a success, the slot's contract before and after with no hand-back, the cell's 2 ms watch and the env's read the same peak force (within 0.1 N), the module sorted.

## 5. The smoke run, speed and memory

`configs/cell_unload_ppo_smoke.yaml`: PPO for 4,096 steps in one process (1 env, `dummy`), the insertion round 2's PPO settings, the reverse curriculum on, one validation (2 episodes). Run detached in WSL under `/usr/bin/time -v`, the machine shared (load average about 10 on 16 cores: the place's training and other projects).

| | |
|---|---|
| Ran end to end | yes: VecNormalize, the curriculum's callback, validation, checkpoints, `final_model.zip`, `metadata.yaml` (`cell-unload-v1-60d`) |
| Throughput (PPO's own count, updates and validation included) | **70 steps/s** (4,096 in 59 s; 83 s with start-up) |
| Peak memory (the training process) | **0.77 GB** |
| The env alone (`bench`) | random actions under the training config: **9.7 ms per step** (103 steps/s) with the curriculum's resets (0.13 s each); the scripted unload: 8.8 ms per step; a plain reset 0.03 s; **0.42 GB** for one env's process |

The step costs about what the insertion's does (6-8 ms), a little more for the 2 ms nest-force watch and the rest target computed in every observation.

**Estimate per seed.** With the insertion's recipe (8 subprocess envs), v4.1's insertion ran at about 75-95 steps/s on this machine (2M steps in 5.7-7.5 h). At about 1.2-1.4× its step cost the unload should run at **about 60-90 steps/s: about 3-4.5 h per 1M steps**, 6-9 h for 2M, at about 4 GB (8 × 0.42 GB and the learner). A quieter machine would be faster. How many steps the unload needs is not known before a pilot.

## 6. Proposed distribution and evaluation sets (for the targets amendment)

*Proposed, **not drawn**. Sizes and seeds are the targets' (section 4.3, fixed); the distribution, the hand-off source and the sets' construction are for the user's approval. `scripts/make_cell_unload_sets.py` draws them exactly as below once approved.*

### 6.1 The sets

| Set | Episodes | Seed | Distribution |
|---|---|---|---|
| `unload_dev_v1` | **200** | 20261260 | the training distribution (6.3) |
| `unload_final_v1` | **300**, every seed on the same 300 | 20261261 | the same |
| `unload_stretch_v1` | **300** | 20261262 | the same, with **the camera at the insertion's stretch**: σ 1.5 mm clipped at 4 mm, σ 1° clipped at 3° (`insertion.STRETCH`), on the module's estimate **and** on the nest's |

- Each set from its own stream: `CellUnloadEnv.draw_episode` from `SeedSequence(seed, spawn_key=(0x91A2,))` (the place's sets use 0x91A0, the pick's 0x91A1); each episode carries its **own sensor-noise seed** (`noise_seed`, from `spawn_key=(0x91A2, 1)`), run as `env.reset(seed=ep["noise_seed"], options={"episode": ep})`, so the learned unload and the paired script meet the same episode, start, camera errors and noise.
- **The testers in turn** (A, B, C, A, ...): a third of every set each (dev 67/67/66, final and stretch 100 each), so the drawer, the slowest unload (7.5 s against 5.7 s), is a fixed share and per-tester results have 67-100 episodes.
- Training uses `env.reset(seed=n)` streams; no evaluation episode is drawn from them.

### 6.2 The hand-off source: the seated starts as the fair cell produces them

The unload's hand-off is the module seated in its nest by the insertion, the test run, the tester opened, and the robot back at the tester's stop with the hand open. **Proposed: the env's own seated start** (section 2.1): the module on the floor of the episode's nest, its key in the slot, uniform within ±0.8 of the clearance per nest axis, released; the robot in the carry posture facing the tester, the hand open. This is **the fair baselines' seated start** (`probes/pr_extract.seated_start`), from which the speed-matched unload measured 300/300 (the U-targets' script numbers) and from which the place's hand-off pools (training v2, dev, final, stretch) were made; the env reproduces those unloads (section 3).

**Checked against the fair cell's own insertions** (`probes/ue_seats.py`, 60 episodes each of a stream of its own, seed 20261263; `results/v4/v42_unload_env/seats_*.json`): where the module sits after the insertion (released, the hand up, 1 s at rest), as a share of the clearance along each nest axis:

| After the insertion (60 episodes each) | Seated | \|share\| median / p90 / max (per axis) | Seated modules beyond 0.8 | Tilt, gap |
|---|---|---|---|---|
| **The env's draw** (uniform ±0.8) | all | 0.40 / 0.72 / 0.80 | 0 | on the floor, key in the slot |
| The frozen search (the fully scripted fair cell's insertion) | 51/60 | 0.17 / 0.60 / 0.96 | 4 of 51 (0.81-0.96) | ≤ 0.02°, on the floor |
| The locked learned insertion (`insertion_ppo_r2_seed0@final`, the v4.2 cell's) | 60/60 | 0.12 / 0.36 / 0.79 | 0 | ≤ 0.02°, on the floor |

Reading: real insertions leave the module nearer the nest's centre than the draw does (median 0.12-0.17 of the clearance against 0.40), so in the bulk the draw is the harder spread; but the search leaves about 1 seated module in 13 between 0.8 and 0.96 of the clearance, which the draw never reaches (the learned insertion's seats all lie inside it). Every seat is on the floor and level, as the env puts it. (The search's 9 unseated modules are not unload hand-offs: the cell unjams or retries them.)

Alternative (not built): a pool of the cell's own insertion end states (the search's for the fair cell, the learned insertion's for the v4.2 cell), as the place's pool came from the cell's unloads. It adds an insertion per hand-off (about 3 s each) and, by the check above, would change little: real seats lie inside the draw except the search's tail between 0.8 and 0.96 of the clearance. If that tail should be covered, the cheaper change is to widen the draw to ±1.0 of the clearance (choice 1 below), at the cost of departing from the fair baselines' starts, on which the script's U-numbers were measured.

### 6.3 The per-episode distribution (dev and final)

| What | Distribution | Source |
|---|---|---|
| Tester | A (lid), B (drawer), C (pneumatic), in turn | the planned testers |
| Its place | ±1.5 cm along each station axis, ±10° (uniform) | InsertionEnv (v4.0's) |
| Its nest | clearance 0.25-0.5 mm per side, chamfer 0.5-1.0 mm (uniform) | InsertionEnv |
| The nest camera | σ 0.8 mm per axis clipped at 3 mm; σ 0.5° clipped at 2° | the cell's `CameraModel` |
| The module's seat | uniform ±0.8 × clearance per nest axis; key in the slot; on the floor | the fair baselines' seated start |
| The module camera (`seen`) | σ 0.8 mm per axis clipped at 3 mm; σ 0.5° clipped at 2° | the cell's realistic sensing |
| Conditions | torque scale 5, the proposed speed limits, 15 s, U1's rule | v4.2 cell |

### 6.4 Round-1 choices for the user (none is in the env's defaults beyond what is stated)

1. **The hand-off source** (6.2): the env's seated start at ±0.8 of the clearance (recommended: the fair baselines' starts, on which the script measured 300/300), the same widened to ±1.0 (covers the search's tail of 6.2), or a pool of real insertion end states.
2. **Which scripted actor U2/U3 are paired with:** the cell's own unload run in the env (`run_cell_script`: the fair cell's code exactly, 5.80 s; recommended, since it is the baseline the targets quote) or the env's step-loop script (`ScriptedUnloadPolicy`, the pick's convention: 0.15 s slower only because of the env's 10 mm-per-step action cap). Under the first, a learned unload also carries that cap's cost (about 0.15 s of the 0.5 s it must gain).
3. **The action cap:** keep the insertion's 10 mm per step (recommended: fine control in the nest, as the other skills), or raise it above the reach height to the speed limit's 0.65 m/s, which removes the 0.15 s but coarsens every action.
4. **The curriculum:** the reverse curriculum as built (on by default, 15 % carry starts), or a hover-only start curriculum as the pick's (decision 7).
5. **Training the camera at the stretch level** (as decision 7 did for the pick) while evaluating on the cell's.
6. **The reward's force term:** 0.05 per N above 10 N (aimed at U3, the nest force's p90), and the tilt term; and the 15 s budget (2.4.)
7. **`fast_scripts: true`** in the round's env config (the finish move speed-matched, as the fair cell runs it; cell_place_r1.yaml did the same).
8. **The stretch set's camera** on the module and the nest (proposed), or on the module only.

**Honest expectation (targets 4.3):** the fair unload is already 300/300 with no jam at about 9 N median; a near-tie on reliability. Its time is mostly moves at the limits, the 0.6 s grip and the 0.8 s pull at 30 mm/s; any win is a faster pull that stays gentle (the faster scripted pulls doubled the force), or a gentler grip (the whole unload's force tail, 19 N p90 and 31 N max, is the fingers closing on a camera-misaimed module before any pull).

## 7. Defaults unchanged; tests

- **Nothing in v4.1's or the fair cell's code paths changed**: the only shared-code change is the task's registration in `environments/tasks.py`; `PolicyUnload` is used only when a run is named; `ScriptedUnload` stays the default. **v4.1 and the fair cell reproduce bit for bit:** `tests/test_cell_actors.py` (v4.1's golden scripted and learned shifts, the stand-ins, the locks, the limits, the per-skill equivalence), `tests/test_fast_scripts.py` (the fair cell's fingerprints: the phase-1 fair shift, the pick env's and the place env's scripts), `tests/test_extraction.py` (the default unload is v4.1's), `tests/test_cell_learned.py`, `tests/test_cell_pick.py` and `tests/test_cell_place.py`: **86 passed, 1 skipped** (the presentation's equivalence case, until its env exists), 12 min, on this branch. The stored reproduction (section 3) was re-checked on the committed code: the first 6 episodes identical.
- `tests/test_cell_unload.py` (12 tests, 57 s): the task, its spaces, limits, stiffer grasp, the config file equals the defaults; an episode is InsertionEnv's draw and replays exactly from a seated, released, open start; the env's scripted unload takes each tester's module out (U1) where the cell's own unload from the same start leaves it (grasp within 0.05 mm, time within 0.5 s); phase 1's pace unloads too; the grip interlock and the time budget; a grasp and a regrip on the seat; the curriculum's starts (hover, held and pulled) and heights; the baseline episodes are the fair chain's; the summary's counts; a learned unload in the cell's unload slot through a whole shift keeps its contract.
- `uv run ruff check .` passes.

## 8. Caveats

- **The grasp assist is a weld** (plan risk 4): once the grip is verified the module cannot slip in the fingers; the jam measure is the weld's stretch, as the baselines measured it.
- **The external force is summed from contacts**, not a joint-torque model; its noise (0.5 N) is assumed.
- **The env's seated start puts the module on its seat directly**, rather than lowering, releasing and rising as the baselines' probe did; the unloads match (section 3) but are not bit-identical to the probe's, mostly at the grip's contact.
- **The env's scripted unload is 0.15 s slower than the cell's** for the action cap alone (section 3, 6.4 item 2).
- The scripted policy ends its pull on the hand's rise (the cell's on the module's bottom, read from the simulator); with the module welded the two agree within a step.
- The drawer's cocked grasp of phase 1 is gone with torque scale 5 (max 0.96° in the hand here); a policy cannot "win" on it.

## Files

- Code: `src/polypanda/environments/cell_unload.py`, `src/polypanda/evaluation/cell_unload.py`, `scripts/evaluate_cell_unload.py`, `scripts/make_cell_unload_sets.py` (not run), `probes/ue_seats.py`; the hook in `src/polypanda/environments/tasks.py`.
- Configs: `configs/cell_unload_v1.yaml`, `configs/cell_unload_ppo_smoke.yaml`.
- Tests: `tests/test_cell_unload.py`; `tests/test_cell_actors.py` (`_unload`).
- Results: `results/v4/v42_unload_env/` (`reproduce.json`, `reproduce_summary.json`, `seats_search.json`, `seats_learned.json`, `smoke.json`).
- Re-run: `uv run python scripts/evaluate_cell_unload.py reproduce --start 0 --n 300 --out <json>`, then `summary <json> --pair results/v4/v42_fair_baselines/seatcheck/chain_0.json results/v4/v42_fair_baselines/seatcheck/chain_150.json`; `uv run python probes/ue_seats.py --who search|learned --n 60 --out <json>`; `uv run python scripts/train.py --config configs/cell_unload_ppo_smoke.yaml --runs-dir <dir>`.
