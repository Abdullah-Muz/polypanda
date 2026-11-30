# v4.2: the pick-for-insertion environment

*Built on branch `v42-pick-env` (from main `3330e56`) for [v4_2_plan.md](v4_2_plan.md) section 4.2, under the user's decisions 2, 3, 5 and 6 (section 9). **Build and test only: no training round, no evaluation set drawn.** The episodes used here come from the fair baselines' development stream (`[20261211, i, k]`, [v4_2_baselines.md](v4_2_baselines.md) section 4.2), never an evaluation set. Raw results: `results/v4/v42_pick_env/`.*

## 0. The short version

- **The environment** `cell_pick` (`environments/cell_pick.py`, `CellPickEnv`). It starts from the cell's real hand-over: the robot in the carry posture at the infeed's stop, the module brought to the pick point by the indexed belt (decision 3), seen by the camera, and the tester it is for known. The policy must grasp the module the right way round for its keyed nest (it is told which face carries the key, as the cell's keyed-grasp rule decides; it cannot see the rib), lift it, and hand it over in the carry posture, centred in the fingers. The reward is judged downstream: the success bonus minus a cost per mm the module sits off-centre in the hand, which is what the insertion needs.
- **The cell's own pick, run through the env's step loop** (`ScriptedPickPolicy`), reproduces the fair baseline on the baselines' first 100 pick episodes. All 100 are held the right way round. The module's offset in the hand is 0.55 / 1.41 / 2.00 mm (median / p90 / max; the baseline had 0.58 / 1.40 / 2.05 mm on 200), and the median time is 9.4 s (baseline 9.5 s). Each grasp is within 0.006 mm (median) of the cell's own `pick_for` run from the same start.
- **The downstream check** (`evaluation/cell_pick.Downstream`) runs the insertion from the grasp a pick left. From the scripted env pick's grasps the frozen search seats 83/100 and the locked learned insertion (seed 0) 99/100. From the baselines' own camera-pick grasps on the same episodes they seated 84/100 and 99/100 (search: 1 gained, 2 lost, p = 1; learned: identical).
- **Live in the cell's pick slot:** `PolicyPick` now hands over the cell's camera estimate and its belief of the tester. The skipped equivalence test runs and passes: the actor in its slot is bit-identical to the env's own episode from the same start, with the speed governor included. A learned pick also runs through a whole test-cell shift and keeps the slot's contract.
- **The smoke run:** PPO for 4,096 steps in one process trains end to end at 104 steps/s, with 0.74 GB peak memory. With the insertion's 8-env recipe, the estimate is about 2�3 h per 2M-step seed on a quiet machine (section 7).
- **For the targets doc:** the proposed sets (dev 200, final 300 per seed, stretch 300; seeds not drawn) and target measures are in section 8, with the round-1 choices for the user.

## 1. What was built

| File | What |
|---|---|
| `src/polypanda/environments/cell_pick.py` (new) | `CellPickEnv` and its config (`CellPickConfig`); `ScriptedPickPolicy`, the cell's keyed, camera-aimed pick as a policy of the env |
| `src/polypanda/evaluation/cell_pick.py` (new) | `baseline_episode` (the baselines' pick stream), `run_actor`, `run_cell_script` (the cell's own `pick_for` from the env's start), `Downstream` (the insertion from a pick's grasp), the summaries |
| `scripts/evaluate_cell_pick.py` (new) | `reproduce` (the scripted pick against the baselines) and `downstream` (the insertion from the picks' grasps) |
| `configs/cell_pick_v1.yaml`, `configs/cell_pick_ppo_smoke.yaml` (new) | the task's config (the defaults, written out); the smoke run |
| `tests/test_cell_pick.py` (new) | section 9 |
| **Hooks in shared files** | `environments/tasks.py`: the task `cell_pick` registered. `control/cell_actors.PolicyPick.pick`: it passes `seen=ctl.seen(part)` (when the controller has `seen`) and `belief=ctl.beliefs.get(tester)` to the live env, and records the env's `offset_mm` and `right_way`. `tests/test_cell_actors.py`: `_pick` hands over the episode's camera estimate (as `_insert` hands over the nest's belief), and the slots test expects the pick's env to exist. Nothing else in shared code changed |

## 2. The environment

### Scene and start

- **The scene** is InsertionEnv's bare test cell: the robot on its rail, the infeed conveyor at rail stop 0, the three planned testers, one keyed module with the cell's stiff contacts, and the grasp assist at torque scale 5 (decision 5). A **live** env, `CellPickEnv(config, scene=cell)`, runs on the test cell's own scene instead.
- **The start** (`setup`, then the same start code as `begin_live`):
  - the robot at the infeed's stop, in the carry posture facing it, the hand open;
  - the module laid on the belt 8 cm upstream with the episode's placement, then brought in and stopped by the conveyor's own indexing. That covers the belt's whole slow-down; on the earlier travel the module rides rigidly, as measured;
  - the tester measured by the camera, and the module seen by the camera.
- **The commanded grasp** is the cell's. For a keyed module it is `ScriptedTending.keyed_grasp`: the closing yaw that puts the rib where the tester's slot can be reached, the way round included (within the wrist's range). For an unreadable module it is the plain pick's nearest face pair.
- **Live, from the cell:** `begin_live(part, tester, seen, belief, q_cmd, grip, seed)`. `seen` is the cell's camera estimate (`TestCellController.seen`, drawn from the cell's sensing stream as the scripted pick draws it). Without realistic sensing it is None, and the env draws its own estimate from the pick skill's stream.

### Observation (47 numbers, `cell-pick-v1-47d`), in the commanded grasp frame

The frame's origin is the camera's estimate of the module's centre. Its x and y axes are the commanded hand's (y is the fingers' closing direction).

| Group | What | Why |
|---|---|---|
| Arm (21) | joints, joint velocities, joint commands | as every v4 skill |
| Hand (14) | TCP position and rotation (6-D); the hand target and its yaw; the turn still to make (unwrapped: which way round matters for joint 7's range) | where to go, relative to the camera's belief |
| Key (3) | the believed rib's direction from the commanded closing direction (sin, cos); keyed or not | the commanded key direction: the grasp cannot see the rib |
| Gripper (4) | the fingers' gap (width sensor); closed or not; grasp held (the assist engaged on a verified grip); finger motor force | the grasp state, and finger force |
| Wrist (4) | external force on the robot (and on the module once held; the Panda's joint-torque estimate), and its torque about the TCP's vertical, with sensor noise | wrist force; touching, pressing, lift-off |
| Time (1) | share of the 20 s budget | elapsed time |

Not observed: the module's true pose and the camera's error.

### Action (5 numbers, `cell-pick-v1-5d`)

- **The hand:** dx, dy, dz in the grasp frame (up to 10 mm per 50 ms step, as the insertion) and a wrist turn (up to 0.08 rad per step, the cell pick's own peak wrist rate). The steps are summed into a hand target, kept within 3 cm of the measured hand and inside a box over the pick point (±5 cm, from 5 mm under the believed centre up to 3 cm over the carry height), with the yaw inside joint 7's range. The cell's IK turns the target into joint commands.
- **The grip** is a gripper's grasp command under the cell's interlocks, as the insertion has its release interlock:
  - above 0 it starts a grasp cycle: the fingers close for the cell's 0.6 s, then the grasp assist engages as in the cell if both fingers press on the module (otherwise the fingers reopen);
  - the cycle can start only with the hand around the module's height;
  - after the cycle, an action below -0.5 opens the fingers (a regrip) while the module still rests on the belt, and is ignored once the module is lifted.

  Without these interlocks, PPO's random grip noise would almost never keep the fingers closed for the 12 steps a grasp needs, and would let go at random.
- **Compliance:** the insertion's compliant layer (whole-force, on the robot's external force). The target may not lead into a contact by more than 1 mm, and backs off above 10 N.
- **The speed limits:** the env's controller runs the shared `SpeedGovernor` under the proposed v4.2 limits (0.65 m/s, 0.2 m/s below 0.27 m, 3 m/s²), so a policy trains under the limit it will run under; live, it runs under the cell's governor. A policy plunging at full action is held to the reach speed (tested).
- **The finish:** once the held module is at the carry height, the cell's own last move of the pick puts the arm back in the carry posture (wrist at the carry yaw), counted in the episode's time. This is what the pick slot's contract asks for.

### Success, failures, measures

- **Success:** held, the right way round (the rib within 45° of where the command puts it in the hand; any way for an unreadable module), upright in the hand (within 5°), in the carry posture at the infeed, within 400 steps (20 s).
- **Failures:**
  - `knocked`: tipped more than 20° or pushed more than 4 cm off the pick point before being held;
  - `wrong_way`: lifted held the wrong way round;
  - `dropped`;
  - `tilted`;
  - `not_held` or `not_lifted`: the time ran out;
  - `non_finite`.
- **Measured** (outcome):
  - the offset in the hand: the cell's `offset_in_hand`, and along and across the pads;
  - the module's height and tilt in the hand, and the rib's error;
  - the grasp: the weld, in InsertionEnv's episode format;
  - time;
  - the peak external force;
  - how far the module was pushed on the belt before the grasp.

### Reward (proposed; `CellPickRewardConfig`)

| Term | Value | Why |
|---|---|---|
| success | +10 once | held, right way round, carry posture |
| **centre** | **-1.5 per mm** of the final offset in the hand (capped at 4 mm), at success | the downstream judgement: the insertion aims the hand, not the module. The scripted pick's 0.55 mm median costs 0.8; a centred pick could gain about that, worth about 80 steps of time |
| approach, turn | potentials: 10 per m the hand nears the module's true centre, 1 per rad the wrist nears the commanded yaw (until held) | shaping toward the grasp (potential-based: it does not change the best policy) |
| grasp | +2 once, the first grasp held the right way round | credit for the grasp itself |
| lift | potential: 10 per m the module rises, held the right way round | credit for the lift |
| knocked, wrong way, dropped | -5 once (ends the episode) | |
| force | -0.05 per N of external force above 20 N, per step | gentleness (the scripted pick presses 18 N at its lift's start, section 4) |
| time, action | -0.01 per step, -0.001 × \|hand action\|² | faster; smooth |

**A terminal bonus from a fast insertion proxy: proposed, not built.** The baselines show no measurable link between insertion success and in-hand offsets of 0–2 mm (learned 99 vs 100 %, search 84 vs 81 %, 100 paired). A proxy fitted to those data would be nearly flat, and running a real insertion per training episode would roughly triple its cost. The offset term stands in for the proxy, and the downstream helper checks the real insertion at evaluation. If the round-1 downstream check finds that offset, tilt or rib error does move the insertion, a logistic proxy on those three can be fitted from the downstream rows.

### Variation

| What | Distribution | Source |
|---|---|---|
| The tester the module is for | A, B or C, uniform (its key and hand axis choose the commanded face) | InsertionEnv's draw, which also gives the downstream insertion its episode: tester position ±1.5 cm, turn ±10°, nest clearance 0.25–0.5 mm, chamfer 0.5–1 mm, the nest camera's error |
| The module on the belt | ±3 mm across, ±5° (the test cell's feeder), then the conveyor's real stop | the cell's `run_shift` |
| The camera on the module | σ 0.8 mm per axis (clipped at 3 mm), σ 0.5° (clipped at 2°) | `CameraModel` (the cell's realistic sensing) |
| Type and key direction | every module is keyed, rib leading (the cell's feeder). Options: `unreadable` (a share picked for no tester, any face) and `rib_turns` (the module any quarter turn on the belt), both off by default | the cell |

### Warm start from `grasp_anypose9`: not recommended

The learned grasp differs in each part of its interface:
- **Observation:** it reads the cube's **true** pose in the fixed robot's base frame (41 numbers: cube position, face alignment sin/cos(2×), tilt, finger contacts). It has no camera belief, key, wrist force or time. Its 41 inputs could be rebuilt from this env's state, with the new ones appended as zero-weight inputs (the runner's `init_pad_obs`), but they would then hold the camera's belief where the policy learned the truth.
- **Action:** its 4 hand numbers are the same kind of motion (10 mm, 0.05 rad per step, Cartesian), but its gripper is a scripted gate that closes for it. The grip decision would be a new, untrained output.
- **Task:** it learned the nearest face pair. A keyed module needs a commanded face, which that habit gets wrong 3 times in 4. It never learned to centre, nor to move under the speed limits or with the stiffer grasp. Its 100 % on belt picks is the easy part of this skill.

**Recommended instead,** for the user to choose before round 1:
- **(a)** behaviour cloning from this env's own scripted pick (`ScriptedPickPolicy`: 100/100 here, in this env's own observation and action spaces; `training/bc.py` as the door used it), then PPO for time and centring; or
- **(b)** pure PPO with a hover-start curriculum: a share of training episodes start with the open hand over the module, as `GraspV4Env`'s preclose start. This is not built; it is one option, off by default.

The user chose pure PPO for the v4.1 insertion. The pick's 12-step grasp cycle and keyed face make exploration harder than the insertion's.

## 3. The scripted pick inside the env

`ScriptedPickPolicy` is `ScriptedTending.pick_for` aimed at the camera's estimate (as `TestCellController` aims it under realistic sensing), run as a policy of this env from the observation alone, through the env's own action layer:
- the move over the module with the wrist turned (a cosine profile at the cell's 1 rad/s);
- the cell's `vertical` down (0.1 m/s average, closing the loop on the measured hand in its second half, then settling within 1 mm);
- the 0.6 s grip, the `vertical` up, and the env's finish move.

It stretches its profiles under the speed limit, as the cell's scripts do. It is also the env's `standin_policy` (the equivalence test's actor), and a source of demonstrations.

## 4. The scripted pick reproduced

The baselines' first 100 pick episodes (`baseline_episode(i)`: InsertionEnv's draw from `[20261211, i, 0]`, the camera's error from `[20261211, i, 2]`). In the env, with the proposed speed limits and torque scale 5, each module was picked from the same start by the env's scripted policy and by the cell's own `pick_for`. Both are paired with the baselines' `picks.json` (no speed limit, the full belt run).

| 100 picks | Env's scripted policy | Cell's `pick_for`, same start | Baselines (200, `v4_2_baselines.md` 4.2) |
|---|---|---|---|
| Held, right way round | **100/100** (96.3–100 %) | 100/100 | 200/200 |
| Offset in the hand, median / p90 / max | **0.55 / 1.41 / 2.00 mm** (all along the pads; across ≤ 0.011 mm) | 0.55 / 1.44 / 2.00 mm | 0.58 / 1.40 / 2.05 mm (against the truth pick) |
| Tilt in the hand | 0.73 / 0.75 / 0.76° | 0.73 / 0.75 / 0.77° | 1.06° (0.77° the hand's own) |
| Time, median / p90 / max | **9.4 / 9.5 / 9.6 s** | 9.5 / 9.6 / 9.7 s | 9.5 s |
| Peak external force, median / max | 18.1 / 20.5 N | 18.8 / 21.0 N | not measured |
| Grasp against the cell's `pick_for` (same start) | **0.006 / 0.014 / 0.061 mm** | | |
| Grasp against the baselines' own camera pick | 0.008 / 0.028 / 0.076 mm | 0.006 / 0.026 / 0.068 mm | |

- **It reproduces.** The env's pick leaves the module where the cell's pick leaves it, within hundredths of a millimetre. The small differences from the baselines' grasps come from the belt's shorter run-in and the speed limit.
- The env's pick is 0.1 s faster than the cell's, because its first move is timed by the wrist turn rather than by the largest joint.
- The 18 N is the cell script's own (its `pick_for` measures the same): its lift starts from the measured height, so the hand presses the just-welded module into the belt for one step. A learned pick that avoids this would be gentler.

## 5. The downstream insertion

`Downstream(torquescale=5).insert(ep, grasp, who, noise_seed)` runs the insertion from a pick's grasp. It uses the pick's own InsertionEnv episode (its tester, nest and camera error) and seeds the insertion's sensor noise as its evaluation does (`NOISE_SEED + i`). `who` is the frozen search script or the locked learned insertion, `insertion_ppo_r2_seed0@final`, deterministic. It is `probes/bl_pick.py`'s `inserts`, made a helper. Here it ran from the env's scripted picks' grasps on the same 100 episodes, paired with the baselines' runs from their own camera picks' grasps (`insert_search.json`, `insert_policy.json`):

| 100 paired insertions | From the env's scripted picks' grasps | From the baselines' camera picks' grasps | Discordant |
|---|---|---|---|
| Frozen search script | **83/100 = 83.0 %** (74.5–89.1) | 84/100 = 84.0 % (75.6–89.9) | 1 gained, 2 lost (p = 1.0) |
| Locked learned insertion (seed 0) | **99/100 = 99.0 %** (94.6–99.8) | 99/100 = 99.0 % (94.6–99.8) | none: the same 99 episodes (p = 1.0) |

- The insertion is as good from the env's picks as from the baselines'. The learned insertion's one failure is the same episode (i = 13: run to its time budget without releasing, the module 1.28 mm off in the hand).
- This is the downstream judgement every learned pick will get: `scripts/evaluate_cell_pick.py downstream --picks <a pick run's rows> --pick actor` (or a learned policy's rows written the same way).

## 6. Live in the cell: the equivalence

`tests/test_cell_actors.py::test_a_skills_actor_through_its_live_env_is_its_envs_episode[pick]` (skipped until now) **passes**. The test runs from the same start (`env.setup(ep)`, the env's controller standing in for the cell's): `PolicyPick` in its slot, through a live `CellPickEnv` on the same scene and handed the cell's camera estimate and tester belief, against the env's own `reset` and episode. They give identical observations and actions at every step, and the same outcome (success, failure, steps, time), with the speed governor in the loop.

`tests/test_cell_pick.py` also runs a whole one-module test-cell shift with the pick slot filled by `PolicyPick`, its policy the env's scripted pick, under realistic sensing and the proposed speed limits. The module is held the right way round, the slot's contract holds before and after (no hand-back), and the shift sorts the module.

## 7. The smoke run, speed and memory

`configs/cell_pick_ppo_smoke.yaml`: PPO for 4,096 steps in **one process** (1 env, `dummy`), with the insertion round 2's PPO settings and one log std per action. It **trains end to end**: four rollouts and updates, one validation (2 episodes), checkpoints, and a complete run directory (`best_model.zip`, `final_model.zip`, the normalizers, `metadata.yaml`, TensorBoard). The policy itself means nothing. Record: `results/v4/v42_pick_env/smoke_run.json`.

| | |
|---|---|
| Speed | **104 steps/s** overall (39.6 s for 4,096 steps, updates and the validation included); the env alone about 180 steps/s (5.5 ms per step, 4 ms of it MuJoCo's physics: profiled) |
| Memory | **0.74 GB** peak resident (the training process; the env alone about 0.33 GB) |
| Machine | shared: load average about 17 on 16 cores during the run |

**Training-time estimate per seed** (an estimate, not measured: the machine's load decides it). The insertion's recipe runs 8 subprocess envs. On a quiet machine they should collect about 5–6 times one env's rate, so about 500–700 steps/s with the updates: **about 1–1.5 h per 1M steps, 2–3 h for 2M**. Under today's load, perhaps twice that. For comparison, v4.1's insertion took 5.7–7.5 h for 2M; its env checks the nest force every 2 ms in Python, which this one does not. Memory for 8 envs: about 8 × 0.35 + 0.75 ≈ **3.5 GB**, as the plan's 3.5–4.3 GB per run.

## 8. Proposed evaluation sets and target measures (for `v4_2_targets.md`)

The targets follow decision 6, option A: **as reliable as the fair script, and faster or gentler, at the same speed limits; ties reported as ties.** Every set below is drawn from a fresh seed only after the user approves the targets (the seeds are not drawn), with `CellPickEnv.draw_episode`, so that each pick episode is also the downstream insertion's episode.

| Set | Size | Distribution | Use |
|---|---|---|---|
| `cell_pick_dev_v1` | 200 | the cell's (section 2) | development rounds, and the scripted baseline measured on it before training |
| `cell_pick_final_v1` | **300 per seed** (plan section 5: at least 300 per seed) | the cell's | the one-shot result, run once after the lock, the learned and scripted picks paired on every episode |
| `cell_pick_stretch_v1` | 300 | the camera at the insertion's stretch (σ 1.5 mm clipped at 4 mm, σ 1° clipped at 3°), the belt at ±5 mm / ±10°, any quarter turn of the module, 10 % unreadable | robustness; reported, not a target |
| Downstream | every final-set pick | the insertion from each pick's grasp, by the locked learned insertion (seed 0) and the frozen search (`NOISE_SEED + i`) | the judgement the plan asks for |

**Target measures** (per seed, each judged separately, paired with the scripted pick on the same episodes):

1. **As reliable (must hold):**
   - pick success (held, right way round, carry posture) at least 297/300, and not significantly worse than the script (exact McNemar, p ≥ 0.05 against it);
   - no knock or wrong-way failure more than the script has.
2. **Downstream (must hold):** the learned insertion's success from the learned pick's grasps is not significantly lower than from the scripted pick's (paired McNemar); the same for the search, reported.
3. **The win (at least one, the rest reported; ties stated as ties):**
   - **faster:** median pick time at least 1.0 s below the script's (9.4–9.5 s under the same limits);
   - **gentler:** median peak external force at most 10 N (the script: 18 N, from its lift's start);
   - **better centred:** median offset in the hand at most 0.3 mm (the script: 0.55 mm).
4. **Recorded, no target:** offset p90 and max, tilt in the hand, time p90, how far the module is pushed, and the speed governor's counts.

**Round-1 choices for the user** (none is in the env's defaults):
- the warm start, (a) or (b) in section 2;
- whether to widen training (`rib_turns` 0–3, `unreadable` 0.1) while evaluating on the cell's distribution;
- the reward's centring weight, 1.5 per mm (section 2).

## 9. Defaults unchanged; tests

- Nothing in v4.1's or the phase-1 cell's code paths changed:
  - the pick slot's default is still `ScriptedPick`;
  - `PolicyPick` is used only when a run is named;
  - the stand-in pick overrides `pick` and is untouched;
  - the new task is only an entry in `TASKS`.
- `tests/test_cell_actors.py` (the v4.1 golden shifts bit for bit, the stand-ins, the locks, the limits, and the per-skill equivalence, now running for the pick) and `tests/test_v42_baselines.py` pass: 27 passed and 3 skipped (the unload's, the presentation's and the place's equivalence cases, until their envs exist), 9.5 min. `tests/test_cell_pick.py`: 11 passed (68 s).
- `tests/test_cell_pick.py`:
  - the task, its spaces, limits and stiffer grasp, and that the config file equals the defaults;
  - an episode is InsertionEnv's draw and replays exactly, from the right start;
  - the scripted pick picks for each tester, the right way round, and its grasp is the cell's `pick_for`'s within 0.05 mm;
  - a grasp a quarter turn off fails once lifted (`wrong_way`);
  - an unreadable module is picked by any face;
  - the grip interlock and the time budget;
  - the speed limit and the box bind a plunging policy;
  - the downstream insertion runs from a pick's grasp;
  - a learned pick in the cell's pick slot keeps its contract.
- `uv run ruff check .` passes.

## 10. Caveats

- The grasp assist is a weld (the plan's risk 4): once the grip is verified, the module cannot slip in the fingers. Centring has to happen before or during the closing (the fingers centre the module across the pads; along the pads only the hand's aim or a regrip can).
- The external force is summed from contacts (as the insertion's compliant layer has it), not a joint-torque model. The peak force is sampled at the 50 ms control steps (the insertion's nest force is sampled every 2 ms).
- Reaching for the module, the hand can still meet it in the palm or on a finger's tip at the reach speed (0.2 m/s). The box keeps the palm 2 mm over the module's top, and the force term teaches care.
- The env's episodes start with the belt's last 8 cm. The module's pose at the pick point matches the full belt run within the conveyor's stop tolerance (section 4: the grasps agree within 0.08 mm).

## Files

- Code: `src/polypanda/environments/cell_pick.py`, `src/polypanda/evaluation/cell_pick.py`, `scripts/evaluate_cell_pick.py`; hooks in `src/polypanda/environments/tasks.py` and `src/polypanda/control/cell_actors.py` (`PolicyPick`).
- Configs: `configs/cell_pick_v1.yaml`, `configs/cell_pick_ppo_smoke.yaml`.
- Tests: `tests/test_cell_pick.py`; `tests/test_cell_actors.py` (`_pick`, the slots test).
- Results: `results/v4/v42_pick_env/` (`reproduce.json`, `downstream_search.json`, `downstream_policy.json`, `smoke_run.json`).
- Re-run: `uv run python scripts/evaluate_cell_pick.py reproduce --n 100 --out results/v4/v42_pick_env/reproduce.json`, then `downstream --picks results/v4/v42_pick_env/reproduce.json --who search|policy --k 100 --pair results/v4/v42_baselines/insert_{search,policy}.json --out ...`; `uv run python scripts/train.py --config configs/cell_pick_ppo_smoke.yaml --runs-dir <dir>`.
