# v4.2: the place (sort) skill's environment, and the fair seat check

*Built on branch `v42-place-env` (from main `3330e56`), 2026-11-29: the first skill of [v4_2_plan.md](v4_2_plan.md) section 4.1, after decision 6 (option A: targets "as reliable as the fair script, and faster or gentler, at equal speed limits"). **Build and test only: nothing was trained** (a few thousand PPO steps prove the env trains, section 5), **no evaluation set was drawn** (section 6 proposes them for the targets doc). Raw results: `results/v4/v42_place_env/`. Rates have Wilson 95 % intervals.*

## 0. The short version

- **The fair seat check (decision 6).** The strengthened scripted place's check-and-retry now takes `TrayPlaceConfig(seat_check="camera")`: the **tray camera** (the camera the place already takes its pocket estimate from) looks down on the released module and judges it by how far it leans (the side face that shows) and where its top face is, with the cell's camera errors. `seat_check="sim"` (the default) keeps phase 1's simulator rule, bit for bit. On the baselines' 300 places, paired: **300/300 seated with either check** (98.7-100 %), **0 false "seated" calls, 0 needless retries** in 304 checks, the same 4 retries, the same times (7.80 s median, 14.35 s max) and forces (10.2 N median, 44.9 N max). The camera check costs no time.
- **A measurement flaw found in phase 1's probe:** the paired variants of `probes/bl_chain.py` did not restore the grasp welds between variants (a retry's re-grip rewrites them, and they are model data, not state). Phase 1's "(a)+(b)" therefore ran 8 of its 300 places from the previous variant's re-grip. Its headline holds (300/300); with the welds restored it needs 4 retries, not 7 (section 1.3).
- **The env** (`environments/cell_place.py`, task `cell_place`, the place slot's `SKILL_TASKS["place"]`): the insertion's env pointed at a pocket. It starts from **the cell's real hand-offs** (a pool of 600: the compliant camera-aimed unload, the cell's presentation under realistic sensing, the stiffer grasp), sees the pocket only through the camera estimate and the module only through the cell's in-hand belief, acts through the insertion's compliant action layer under the shared speed limits, and is judged by the cell's own physical in-pocket rule, no neighbour knocked, the tray force under 50 N, within 15 s. All 8 PASS and 4 REWORK pockets, partly filled trays, the tray's pose error, and the FAIL bin.
- **The scripted place runs inside the env** (`evaluation/cell_place.run_script`): 104/104 successes over all 12 pockets and the bin, 7.3 s median from the aim, at most 24 N; **the env's judgement agrees with the cell's on all 104 end states** (section 3).
- **The place slot takes it:** `--place run:<path>` runs a trained place live in the cell; today a stand-in policy runs there. **The equivalence test for the place now runs and passes:** the actor in the cell's slot and the env's own episode give bit-identical observations, actions and outcome (section 4).
- **The smoke run** trains end to end: 35 steps/s in one process (2 envs), 0.88 GB; the env takes 12.5 ms per step, about twice the insertion's. Estimate: about 6-7 h per 1M steps per seed with 8 envs (section 5).

## 1. The fair seat check (decision 6)

### 1.1 What a real cell would check with

Phase 1's retry checked the released module with the simulator's exact pose (`pocket_holding`). A real cell has no such oracle. The options:

| Signal | What it sees of a leaning module | Cost | Verdict |
|---|---|---|---|
| The gripper's height at release, the wrist force | that the module was held up *before* the release; not whether it slid in after (in phase 1, 31 % of descents stopped on a wall and most slid in on release) | none | too many false alarms on its own |
| A touch with the closed fingertips on the top face, after the rise | the top raised 2.4-4 mm | about 1-1.5 s per place (close, descend slowly, rise) | works, but slows the fair script, which would hand a learned place a time win it did not earn |
| **The tray camera** (looking down, after the rise) | a 9-12 deg lean shows a 9-12 mm strip of a side face; the top face is 6-9 mm off the pocket's centre | **none** (the image is taken while the hand is already up for today's check) | **chosen** |

The cell already assumes a camera that sees the tray: the place's pocket estimate comes from it (σ 0.8 mm). The check is `control/tray_place.TrayCamera` (an assumption, not a measured camera, stated as such):
- **the top face's centre** (x, y): the truth plus the cell's camera error (CameraModel: σ 0.8 mm per axis, clipped at 3 mm), drawn independently of the pocket's estimate, so the two errors add;
- **the lean**: a module leaning t shows a side-face strip 60 mm·sin t wide; measured to the camera's 0.8 mm, the lean is the truth with an error of σ 0.76 deg, clipped at 3 deg;
- **which way it leans**: the side face that shows (the retry's grip and its shifted set-down use it, where phase 1 read the simulator).

**Seated** = seen upright within 3 deg (the in-pocket rule's own limit) and the top face within 10 mm of the believed pocket's centre (a neighbouring pocket is 75 mm away). With the clip, a lean over 6 deg is never called seated. Code: `TrayPlaceConfig.seat_check` ("sim" default, "camera"), `seat_tilt`, `seat_offset`; `Pocket.look`; `seat_seen`; in the cell `TestCellController(place=TrayPlaceConfig(..., seat_check="camera"))` draws the camera from `sense_rng`. The retry's other steps are unchanged.

### 1.2 Measured: the strengthened place with each check

The setup of [v4_2_baselines.md](v4_2_baselines.md) section 3 exactly (`probes/pe_seat_check.py`): the same stream [20261210, i, k], i = 0..299; the compliant camera-aimed unload, torque scale 5; the PASS tray's pocket i mod 8 with real 1 mm pockets and a 1.5 mm lead-in; the pocket and the module in the hand known as estimates; (a) the guarded descent + (b) the check-and-retry, 2 retries at most. Both checks from the same state (paired); the camera's view drawn from [20261210, i, 5]. Every check is logged with the truth beside it.

| 300 places, paired | (a)+(b), the simulator's check (phase 1) | **(a)+(b), the tray camera's check** |
|---|---|---|
| **Seated** (after 1 s, by the physical rule) | 300/300 = 100 % (98.7-100) | **300/300 = 100 % (98.7-100)** |
| Checks made | 304 | 304 |
| **False "seated" calls** (called seated, was not) | 0 (by construction) | **0/304 (0-1.2 %)** |
| **Needless retries** (a seated module re-gripped) | 0 | **0/300 (0-1.3 %)** |
| Retries used: none / one / two | 296 / 4 / 0 | 296 / 4 / 0 |
| **Time** from the tray's stop, median / p90 / max | 7.80 / 8.20 / 14.35 s | **7.80 / 8.20 / 14.35 s** (identical in every place) |
| Tray force (2 ms), median / p90 / max | 10.2 / 15.6 / 44.9 N | 10.2 / 15.6 / 44.9 N |
| Paired (seated) | | 0 gained, 0 lost (p = 1) |

The 4 leaning modules (true lean 8.8-12.2 deg, top face 6.1-8.4 mm off) were seen leaning 8.8-12.8 deg with the top 8.4-9.9 mm off; each was re-gripped and seated at its first retry, exactly as with the simulator's check. **The fair check changes nothing measurable: the strengthened place stays at 300/300, with no time cost.**

- Only 4 of the 304 checks met a leaning module, so the sample says little about the false "seated" rate on its own; the margin does: the smallest lean seen was 8.8 deg against a 3 deg limit with the error clipped at 3 deg.
- **A camera that judged by position alone** (no lean), on the same checks, offline: a tolerance of 2 mm would retry 94 seated modules needlessly, 3 mm 23, 4 mm 2, 5 mm none, with no false "seated" call at any of them. The lean is the robust cue; position alone works only in a narrow band (the leaning tops were 8.4-9.9 mm off as seen).

### 1.3 A flaw in phase 1's paired probe

`probes/bl_chain.py` ran its four variants from one saved state (`mj_setState`), but a retry's re-grip rewrites the grasp weld's relative pose, which is model data (`model.eq_data`), not state. So a variant run after one that re-gripped started with the module welded where the previous variant's re-grip had left it. In phase 1, "(a)+(b)" ran after "(b)", which re-gripped 8 modules. Found here because my first run of the two checks disagreed in exactly the 4 places the first variant had re-gripped; `pe_seat_check.py` now restores the welds, and those 4 were re-run (`seat_check_rerun_4.json`), after which the two checks agree in every place.

| (a)+(b), 300 places | Phase 1 (welds carried over) | Welds restored (this run) |
|---|---|---|
| Seated | 300/300 | 300/300 |
| Retries none / one / two | 293 / 7 / 0 | 296 / 4 / 0 |
| Time median / max | 7.80 / 14.35 s | 7.80 / 14.35 s |

The headline and the plan's decision stand. `bl_chain.py` itself is left as phase 1 ran it (its results are what that document reports); the corrected numbers above are the ones to quote for (a)+(b).

## 2. The environment (`environments/cell_place.py`, task `cell_place`)

`CellPlaceEnv(InsertionEnv)`: the class reuses the insertion's action layer, sensors, reward machinery and curriculum (no copy, no change to `insertion.py`) and replaces what is the nest's with the pocket's. Config `CellPlaceConfig`, written out in `configs/cell_place_v1.yaml` (its defaults).

### 2.1 Scene, episode, start

- **Scene:** the test cell itself (`TestCell`), with real pockets in the PASS (2 × 4) and REWORK (2 × 2) trays (1 mm per side, 1.5 mm lead-in, 8 mm walls, friction 0.4), the FAIL bin, the stiffer grasp, 8 module bodies (the held one and up to 7 neighbours), no testers or dressing. Live (`scene=cell`), the cell's own scene.
- **The hand-off** (the episode's start state): a pool of **the cell's real states** (`scripts/make_cell_place_handoffs.py`, `data/handoff/cell_place_handoffs_train_v1.json`: 600, seed 20261220, its own stream): per entry, a module seated in tester A, B or C (InsertionEnv's distribution: moved ±1.5 cm, turned ±10°, its nest), unloaded by **the compliant pull aimed at the camera's estimate** (the stiffer grasp), then shown to the vision camera by **the cell's presentation under realistic sensing** (the wrist turned from the belief) under the proposed speed limits. Stored: the arm's joints and command, the fingers, the module's pose in the hand and its weld, and **the cell's belief of its place in the hand** (the unload grasp's). The 600 (digest `93ae90e6c886`, none skipped): testers A/B/C 199/208/193; the belief is off the module's true place by 0.97 mm median, 1.54 mm p90, 2.71 mm at most (σ 0.82 mm along the pads, centred across them, 0.7 mm high on average); the presentation left the wrist turned ±90°. At reset the robot is put at the target's rail stop in that posture (for the FAIL bin, swung to face it as `go_station` does) and settled for 0.5 s.
- **Per episode** (`draw_episode`): the target (PASS 0.6, REWORK 0.3, FAIL bin 0.1; the pocket uniform within the tray, so every one of the 12 pockets is trained); the tray **partly filled**: half the episodes as the cell fills it (every earlier pocket), half each other pocket at random (p 0.5), each neighbour seated within its clearance, turned up to 1°, its rib any way round; the target tray's **pose error** (±2 mm along each axis, ±1°); the hand-off (copied into the episode, so it replays without the pool).
- **The pocket's estimate** (σ 0.8 mm per axis clipped at 3 mm; the tray's yaw σ 0.5° clipped at 2°, the cell's CameraModel) is the episode's **sensor noise**, drawn at the start from the env's stream (reset's seed; in the cell, the place skill's own stream `[seed, 7, 4]`), so the live env and the env's own episode draw it alike.
- **The start** (`_begin_target`): the scripted place's own first move (`control/tray_place.aim_at_pocket`, split out of `place_in_pocket` with no change in what it does): swing toward the believed pocket and move over it at the carry height, turned so the believed module is square to the believed tray (the bin: over its believed centre, wrist kept). Time and force count from there, for the policy and the script alike, as the insertion counts after its aim. In the cell, the slot's time includes the aim for every actor.

### 2.2 Observation (`cell-place-v1-54d`)

In the **believed target frame** (origin: the camera's estimate of the pocket's centre on its floor; axes along the believed tray).

| Field | Size | |
|---|---|---|
| joints q, velocities dq, commanded q_cmd | 21 | the arm |
| TCP position, rotation (6-D); the hand target and its yaw from the aim | 13 | the hand and its command |
| the module: where the cell believes its bottom's centre is | 3 | TCP plus the in-hand belief |
| the in-hand belief (module centre in the TCP frame) | 3 | from the unload's grasp |
| wrist force and torque on the module (0.1 N, 0.002 N m noise; zero once released) | 6 | the insertion's sensor |
| external force on the robot (0.5 N noise) | 3 | the Panda's joint-torque estimate: the tray force as the robot senses it |
| target (PASS, REWORK, bin), released, elapsed share of 15 s | 5 | |

Not observed: the true pocket and tray pose, the true place in the hand, the neighbours.

### 2.3 Action (`cell-place-v1-5d`)

The insertion's: dx, dy, dz (≤ 10 mm per step), dyaw (≤ 0.05 rad), release; through **the insertion's compliant axis-split action layer** (the admittance across the axis, force-limited pushing along it, the 2 ms contact reflex, the slow zone 15 mm over the walls' top), the cell's IK, and **the shared speed governor** (`SpeedGovernor` on the env's controller with `speed_limit` set, the proposed 0.65 m/s, 0.20 m/s below 0.27 m, 3 m/s²; live in the cell, the cell's own governor). **Release interlock:** a release lets go only with the module's bottom *believed* (TCP plus belief) within 5 mm of the pocket's floor, which a module held up on a wall's top (7.5 mm and more) never is; over the bin, only with the module believed inside its walls. **Release-and-retract:** the cell's own open-and-rise, then judged.

### 2.4 Success (`outcome`)

All of:
- **seated in its pocket by the cell's physical rule** (`pocket_holding`'s numbers: the bottom within 1 mm of the floor, upright within 3°, the centre within the clearance + 0.5 mm along both tray axes), in the true tray's frame; for the bin, `Workcell.in_bin`;
- released, the hand back at the carry height (within 1 cm) and clear of the module;
- **no neighbour knocked** (each moved under 1 mm and turned under 2°);
- **the tray force never above 50 N** (the module's largest contact normal force on the tray or a neighbour, every 2 ms). Proposed from the scripts: the fair (a)+(b) peaks at 10.2 N median, 15.6 N p90, **44.9 N max** in 300 places; the plain place goes over 50 N in 0.7 %. 50 N is also the insertion's nest limit;
- within **15 s** (300 steps). The fair script takes 7.8 s median from the tray's stop, at most 14.35 s with a retry.

Failures: damage, knocked, not_released, not_seated, not_clear.

### 2.5 Reward (the insertion's recipe, `PlaceRewardConfig`)

Potential-based **keypoint progress** on the module's 4 bottom corners against their seated places (the true pocket, square to the tray the nearest way round; the bin: the module's centre against the drop point over its mouth), the insertion's scales and weights; seat +3 once; release +1 if seated; success +10; force −0.02 per N above 20 N; damage −10 (over 50 N, ends); not seated after release −5 (ends); **a knocked neighbour −5 (ends)**; the arm's push above 20 N −0.02 per N; time −0.005 per step; seated-and-still-held −0.03 per step; action −0.0002·|a|². **Reverse curriculum** (training only): starts from 4 mm inside the walls, engaged on the true pocket, square to it, up to a height that grows when they succeed; 15 % from the aimed carry start.

### 2.6 What is the cell's

Everything above the action (the hand-off, the aim, the camera, the in-hand belief) is the cell's code; the env reads nothing the cell would not know except to judge and to pay the reward (the true pocket and module).

## 3. The scripted place inside the env

`evaluation/cell_place.run_script(env, FAIR)` runs the rest of the strengthened place (`control/tray_place.place_from_aim`: the guarded descent, the check-and-retry with the tray camera) on the env's own controller after the env's start, as `evaluation/insertion.run_script` runs the search: the env's hooks watch every 2 ms step and count every control step, and the env judges the end as it judges a policy. The bin: the cell's drop (`reject`) over the believed bin. `cell_agrees` compares the env's judgement with the cell's own (`TestCell.in_pocket` on its nominal trays; `in_bin`).

`probes/pe_env_script.py`: 104 of the env's own episodes from a fresh stream (seed 20261225, not an evaluation set), the target cycling through the 8 PASS pockets, the 4 REWORK pockets and the bin (8 each), the trays partly filled as drawn, hand-offs from the training pool; run once with the trays at their nominal pose (the cell's, so the cell's rule can judge the same end state) and once with the env's tray pose error.

| 104 episodes, the fair script in the env | Trays nominal | Tray pose error as drawn (±2 mm, ±1°) |
|---|---|---|
| **Success by the env's rule** | 104/104 (96.4-100 %) | 104/104 (96.4-100 %) |
| **The env's "in its place" = the cell's** (`in_pocket` / `in_bin`, after the cell's settle) | **104/104 agree** | 58/104 (the cell's rule reads the *nominal* tray, and a module seated in a moved tray is up to 2 mm off the nominal pocket: expected, and why the env judges in the true tray's frame) |
| Retries; descents stopped by a wall | 0; 10 | 0; 12 |
| Time from the aim, median / p90 / max: trays; the bin | 7.30 / 7.30 / 9.55 s; 3.92 s | 7.30 / 7.65 / 9.55 s; 3.92 s |
| Tray force (2 ms), median / p90 / max | 9.8 / 13.6 / 23.9 N | 9.6 / 13.9 / 24.0 N |
| Neighbours knocked | 0 | 0 |

(The bin's force reads 0: the module falls onto the bench inside the bin, which is not watched; the bin has no force limit.) Files: `results/v4/v42_place_env/env_script_nominal.json`, `env_script_drawn.json`. `tests/test_cell_place.py` runs the fair script on a PASS pocket, a REWORK pocket and the bin and checks that the cell agrees.

## 4. In the place slot, and the equivalence test

- **`PolicyPlace`** (control/cell_actors.py) runs the env live on the cell's scene. One hook added there (**`PolicyPlace.begin`**): the hand-over also passes the cell's in-hand belief (`ctl.belief_in_hand(part)`; None without realistic sensing, then the env reads the truth, as the cell's own place does). The env's controller keeps the same belief (`PlaceController.in_hand`), so the equivalence test's stand-in cell hands it over the same way.
- **Wiring:** `--place run:<path>[@final]` (and `slots={"place": ...}`) builds the learned place from a run's `env_config.yaml` and checkpoint. Until a run exists, a stand-in policy runs through the whole path: `tests/test_cell_place.py::test_a_learned_place_in_the_cells_slot_keeps_the_contract` sorts a module in the real cell (realistic sensing, real pockets, the stiffer grasp) through the learned slot with the slot's contract checked before and after.
- **Equivalence** (`tests/test_cell_actors.py::test_a_skills_actor_through_its_live_env_is_its_envs_episode[place]`, skipped until now): from the same start, the actor in the place slot (a live env on the same scene, the env's controller standing in for the cell's, the speed governor on) and the env's own episode give **bit-identical observations (sensor noise included), actions and outcome (success, failure, steps, time)**. **It passes**, and `tests/test_cell_place.py` repeats it on a full PASS tray, a REWORK tray and the bin (3/3 bit-identical, the governor on).

Other hooks in shared files, each named: `environments/tasks.py` registers `cell_place`; `control/test_cell.TestCellController.tray_place` passes the tray camera when `seat_check="camera"`; `control/tray_place.py` gains `seat_check`, `TrayCamera`, `seat_seen`, `Pocket.look`, and `aim_at_pocket`/`place_from_aim` (the same moves as `place_in_pocket`, split so the env can start after the first).

## 5. The smoke run (not training)

`configs/cell_place_ppo_smoke.yaml`: PPO with the insertion's round-2 settings, 2 envs in one process (`vec_env: dummy`), 4,096 steps, the reverse curriculum's callback on, no validation. Run detached in WSL under `/usr/bin/time -v`, while another of my probes and two other projects shared the machine (load about 9 on 16 cores). `results/v4/v42_place_env/smoke.txt`.

| | |
|---|---|
| Ran end to end | yes: VecNormalize, the curriculum callback, the reward terms logged, `final_model.zip` and `metadata.yaml` written |
| Throughput (PPO's own count, updates included) | **35 steps/s** (4,096 in 116 s; 2 min 25 s with start-up) |
| Peak memory (the whole process: 2 training envs, the validation env, PyTorch) | **0.88 GB** |
| The env alone, a stand-in policy | **12.5 ms per step** (80 steps/s in one thread); a reset 0.43-0.46 s (the 0.5 s settle and the aim) |

The env costs about twice the insertion's per step (12.5 against 6-8 ms): the cell's scene is larger (78 bodies, 817 geoms, the walls of 12 pockets, up to 7 resting neighbours, about 90 contacts), and the place's reset includes the scripted aim. Nothing in the smoke run says anything about learning (its first episodes "succeed" about half the time only because the curriculum starts some 4 mm off the floor, where the untrained release fires).

**Training-time estimate per seed.** The insertion trained 2M steps in 5.7-7.5 h per seed with 8 subprocess envs on this machine (about 75-95 steps/s) at 6-8 ms per env step. At about twice the step cost the place should run at about **40-50 steps/s with 8 envs: about 6-7 h per 1M steps, 11-14 h for 2M**, at 3.5-4.5 GB per run (8 env processes of 0.3-0.4 GB and the learner). A quieter machine would be faster. How many steps the place needs is not known before a pilot; the insertion needed 2M.

## 6. Proposed evaluation sets and target measures (for `v4_2_targets.md`; nothing drawn)

Proposed, **not drawn**. Each set from its own stream (`SeedSequence(seed, spawn_key=(0x91A0,))`), apart from the training stream and the training hand-offs (seed 20261220); each episode with its own sensor-noise seed (as the insertion's `NOISE_SEED + i`).

| Set | Episodes | Seed | Hand-offs (their own unload stream) | Distribution |
|---|---|---|---|---|
| `place_dev_v1` | **312**: 24 per pocket (8 PASS, 4 REWORK) + 24 bin | 20261230 | 300, seed 20261221 | the training distribution (fill, tray pose error, camera) |
| `place_final_v1` | **624**: 48 per pocket + 48 bin (≥ 300 per seed, plan section 5) | 20261231 | 600, seed 20261222 | the same |
| `place_stretch_v1` | **312**: as dev | 20261232 | 300, seed 20261223 | camera σ 1.5 mm clipped at 4 mm, 1° clipped at 3° (the insertion's stretch); tray pose ±4 mm, ±2°; every other pocket filled |

No evaluation episode starts from a hand-off the policy trained from. The cell's own condition (trays at the nominal pose) is measured in the v4.2 cell runs.

**Target measures** (option A: "as reliable as the fair script, and faster or gentler, at equal speed limits"), each **paired** with the fair script (`FAIR`: (a)+(b) with the tray camera's check) on the same episodes, hand-off and sensor noise:
1. **Reliability (non-inferiority):** success by the env's rule (seated by the physical rule, released, hand up, no neighbour knocked, tray force ≤ 50 N, within 15 s). The fair script: 300/300 in the baselines' chain, 104/104 here. A proposed bar: no significantly more failures than the script (exact McNemar on the discordant pairs) **and** a failure rate whose Wilson upper bound is under 2 % on `place_final_v1` (624 episodes: at most about 5 failures). The margin is the user's to choose.
2. **Faster:** the place's time from the aim to the hand back up (median and p90; the paired median difference with a bootstrap interval), and the cell's slot time (aim included) in the cell runs. The fair script: 7.30 s median, 9.55 s max here; 3.9 s for the bin.
3. **Gentler:** the tray force (2 ms) median, p90 and max, and the count over 30 N. The fair script: 9.8 / 13.6 / 23.9 N here; at most 44.9 N in the 300.
4. **Reported, not targets:** each failure kind (damage, knocked, not seated, not released, not clear) per pocket and per target, releases blocked by the interlock, the arm's contact force, the seated module's yaw, the script's retries.

Before any training the targets should settle the time question of section 7: the script moves slower than the limits allow.

## 7. Caveats

- **The tray camera is a model**, not a measured device: a top-face position with the cell's camera error and a lean with σ 0.76°. Its premise (a lean shows a side face) is sound; its numbers are assumptions.
- **The time room is mostly motion.** The scripted place descends with the cell's 0.1 m/s vertical moves and a 10 mm/s guarded approach; the speed limit allows 0.2 m/s low down. A hand-written stand-in policy that goes straight down at the limit and releases at the interlock seated 4 of 4 debugging episodes in about 5.4 s from the aim, against the fair script's 7.3 s median (section 3), with peaks up to 48 N. Under option A's "faster at equal speed limits", that gap is a speed setting, not a decision; the targets should either give the script its fastest compliant moves within the same limits, or say plainly what part of a time win is the script's slow moves.
- The env's scene has no testers; the live cell has them (they never touch a place).
- Training trays move ±2 mm and ±1°; the cell's trays are nominal. The env judges in the true tray's frame, the cell in the nominal one: the same rule whenever the tray is nominal.
- The hand-offs come from the scripted unload and presentation. A learned unload or presentation will change them (plan risk 2): the pool should be redrawn from the learned upstream before the v4.2 cell comparison.

## Files

- Code: `src/polypanda/environments/cell_place.py` (new), `src/polypanda/evaluation/cell_place.py` (new), `src/polypanda/control/tray_place.py` (seat check, aim split), `src/polypanda/control/test_cell.py` (camera check hook), `src/polypanda/control/cell_actors.py` (`PolicyPlace.begin`), `src/polypanda/environments/tasks.py` (`cell_place`).
- Configs: `configs/cell_place_v1.yaml` (the env), `configs/cell_place_ppo_smoke.yaml` (the smoke run only).
- Data: `data/handoff/cell_place_handoffs_train_v1.json` (the training hand-offs).
- Scripts and probes: `scripts/make_cell_place_handoffs.py`, `probes/pe_seat_check.py`, `probes/pe_seat_analyze.py`, `probes/pe_env_script.py`.
- Tests: `tests/test_cell_place.py`; `tests/test_cell_actors.py` (the place's equivalence case now runs).
- Results: `results/v4/v42_place_env/` (`seat_check_part{1,2}.json`, `seat_check_rerun_4.json`, `seat_check_analysis.txt`, `seat_check_summary.json`, `env_script_*.json`, `smoke.txt`).
- Re-run: `uv run python probes/pe_seat_check.py --start 0 --n 150 --out <json>` (and `--start 150`), `probes/pe_seat_analyze.py <jsons>`; `probes/pe_env_script.py --nominal --n 104 --policy-steps 20 --out <json>` (and without `--nominal`); `scripts/make_cell_place_handoffs.py` (usage in its docstring); `scripts/train.py --config configs/cell_place_ppo_smoke.yaml --runs-dir <scratch>`.
