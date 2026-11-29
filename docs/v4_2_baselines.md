# v4.2: the fair scripted baselines and realistic sensing

*Built and measured on branch `v42-baselines` (from main `b451562`): phase 1 of [v4_2_plan.md](v4_2_plan.md) (sections 2-4, and the user's decisions 4 and 5 of section 9). It follows [v4_2_trays.md](v4_2_trays.md), [v4_2_unload.md](v4_2_unload.md) and [v4_2_probes.md](v4_2_probes.md). Raw results: `results/v4/v42_baselines/`. No training. No evaluation set was used: the episodes come from fresh streams (seeds 20261210 and 20261211, below), never insertion_final_v1 or insertion_stretch_v1. Rates have Wilson 95 % intervals; paired comparisons give the discordant pairs and an exact McNemar p.*

## 0. The short version

- **Built** (every one a configuration option, off by default; v4.1 reproduces bit for bit, section 6):
  - **the stiffer grasp assist** (`grasp_torquescale`, 5 for v4.2): every grasp in the cell engages the weld with 5 times v4.1's rotational weight;
  - **realistic sensing** (`TestCellController(sensing="realistic")`): the pick, the unload, the place and the presentation work from a camera's estimate and from the belief the grasp left of the module's place in the hand, not from the simulator;
  - **the strengthened scripted place** (`TrayPlaceConfig`): (a) a guarded, re-centring descent and (b) a check-and-retry.
- **Measured** (realistic sensing, the stiffer grasp, the compliant unload, real 1 mm pockets):

| Skill | The strongest fair script | Room left for a learned skill |
|---|---|---|
| **Place** (300) | **the check-and-retry, with or without the guarded descent: 300/300 seated (98.7-100 %)**; the yaw-fixed place alone 97.0 % (94.4-98.4) | **none on reliability.** Time (6.9 s for the plain place, 7.8 s median for the guarded one) and force (the guarded descent: 10 N median, max 45 N) |
| **Unload** (300) | the compliant pull: 0 jams (0-1.3 %), never over 2 deg in the nest or the hand, nest force max 32 N | time (7.7 s; 9.9 s at the drawer) and force only |
| **Pick** (200) | the keyed pick, camera-aimed: 200/200 held the right way round (98.1-100 %); 0.6 mm median off along the pads | none in the pick; **none measurable downstream**: the insertion from these grasps is as good as from exact ones (search 84 vs 81 %, learned 99 vs 100 %) |
| **Presentation** (100) | the computed pose: 100/100 labels seen (96.3-100 %), 6.65 s | time only |

- **What changes the plan.** The stiffer grasp, not the place script, removes most of the place's headroom: with v4.1's weld the same yaw-fixed place seats 84 %, with the stiffer one 97 %, and the retry closes the rest. **No v4.2 motion skill has a reliability gap left against a fair script.** What remains is time and force, under the speed limits the plan gives scripts and policies alike. The plan's order (the sort first, for its 10-point gap) and its expected wins need the user's review before the targets (section 7).
- **The stiffer grasp also changes the insertion's scripted baseline:** the frozen search rises from 74 % to 84 % on the same camera grasps (p = 0.04); the learned insertion stays at 99 %. The camera-aimed pick does not lower either (decision 2's retraining is not triggered).

## 1. What was built

### 1.1 The stiffer grasp assist (decision 5)

`WorkcellConfig.grasp_torquescale` (default 1.0, v4.1's) is the grasp-assist weld's rotational weight (MuJoCo's weld `torquescale`), written when the weld engages (`Workcell.attach`). `TestCellConfig.grasp_torquescale` passes it to the cell, so **every grasp in the cell uses it** (the picks, the unloads, the regrasps, the retry's grip). InsertionEnv's own episodes read the same field when they put the module in the hand (`InsertionEnv.setup`), so the insertion's environment matches the cell. The weld's solref stays 0.02.

### 1.2 Realistic sensing (plan section 3, item 1)

`TestCellController(..., sensing="truth" | "realistic", camera=CameraModel())`, `control/sensing.py`:

| Job | `sensing="truth"` (the default, v4.1) | `sensing="realistic"` |
|---|---|---|
| Pick off the belt (`pick`, `pick_for`) | the module's pose from the simulator | **a camera's estimate** of it: position and the rib's direction |
| Unload (`unload`; also the unjam, the take-back, a re-pick) | the simulator's | **a camera's estimate** of the seated module (the unload's `seen=`) |
| The module in the hand (the keyed turn `rib_yaw`, the place's yaw `squared_yaw`, the presentation) | the simulator's | **the belief the grasp left** (below) |
| The place (`sort` into the PASS or REWORK tray) | the true pocket, tracking the module's true position | **a camera's estimate** of the pocket (centre and the tray's yaw), aimed by the in-hand belief (`tray_place`) |
| Presentation (`present`) | the module's true orientation | the in-hand belief |

- **The camera** (`CameraModel`) is the insertion's camera belief: the true position plus an error, normal sigma 0.8 mm per horizontal axis, clipped at 3 mm radially; the true yaw plus an error, normal sigma 0.5 deg, clipped at 2 deg. Heights are the cell's programmed ones.
- **The in-hand belief** (`InHand`, `in_hand_from_grasp`): where the grasp was aimed (the camera's estimate of the module's centre), seen from the hand when the fingers closed, along the finger pads; across the pads it is the hand's centre, because the coupled fingers centre the module there (measured: under 0.01 mm across the pads in 200 picks). The yaw is believed square to the fingers, with the rib on the face the grasp aimed for. Nothing is measured again later (the probes found that a second look adds error).
- **Its own stream.** The estimates are drawn from `TestCellController.sense_rng` (seeded `[seed, 11]`), so the controller's v4.1 streams (the nest camera `[seed, 3]`, the images `[seed, 5]`, a learned skill's sensors `[seed, 7]`) are untouched: a scripted cell and a learned cell see the same testers and images.
- The nest's own camera belief (`nest_belief="camera"`, v4.1's) and the insertion actors are unchanged: the insertion's slot is the other agent's, and a PoseInsertion keeps its frozen behaviour.

### 1.3 The strengthened scripted place (decision 4)

`control/tray_place.py`, `place_in_pocket(ctl, part, pocket, belief, TrayPlaceConfig(...))`; in the cell `TestCellController(..., place=TrayPlaceConfig(...))`. With realistic sensing or either option on, the cell's `sort` places through `tray_place` (else v4.1's place, unchanged). Each place is recorded in the module's record (`ModuleRecord.places`: time, the module-tray force every 2 ms, stops, retries, the check).

- **The yaw-fixed place** (phase 1's, always): the hand turned square to the believed tray, over the believed pocket, the cell's vertical move straight down in closed loop on the hand's own position to the release height (the module's bottom 4 mm over the pocket's floor), release, up.
- **(a) The guarded descent** (`guarded=True`): the vertical move stops 4 mm over the walls' top; the hand then goes down at 10 mm/s, watching the external force on the robot and the module (as the compliant pull does: the Panda's estimate from its joint torques; here summed from the contacts). An upward force over 3 N before the release height is a wall: the hand backs off 2 mm, moves 1 mm away from the contact and goes down again (at most 4 stops). The contact is located from the wrench (a vertical force's torque about the module's bottom gives its lever arm), and the move goes along the tray's nearest axis. A contact on the rib's side, well off its middle, is the rib caught on its relief's edge (the gap in the wall for it), so the module moves across the rib instead.
- **(b) The check-and-retry** (`retries=2`): after the release the open hand rises 5 cm and the cell checks the module with its physical in-pocket rule (`pocket_holding`: on the floor, upright within 3 deg, inside the walls). A module near its pocket but not in it is gripped again (aimed at a camera's estimate of it, the fingers closing along the way it leans, so the pads stand it up), lifted 1 cm over the walls and set down again (guarded too, with (a)) 1 mm further from the wall it leaned on; up to twice.

| `TrayPlaceConfig` field | Default | |
|---|---|---|
| `guarded` | False | (a) |
| `retries` | 0 | (b): re-grasps at most (2 in the baselines) |
| `approach`, `speed`, `stop_force` | 4 mm, 0.01 m/s, 3 N | (a): where the slow descent starts, its speed, the force that stops it |
| `backoff`, `recentre`, `max_stops` | 2 mm, 1 mm, 4 | (a): after a stop |
| `settle_steps`, `check_rise` | 4 (0.2 s), 5 cm | (b): before the check |
| `lift`, `retry_shift` | 1 cm, 1 mm | (b): the retry |

### 1.4 Elsewhere

- `ScriptedCell.pick(cube, seen=None)`, `ScriptedTending.pick_for(cube, name, seen=None)` and `keyed_grasp(..., seen=None)` take an estimate, as `unload` already did; `ScriptedCell.grasped(cube, centre, faces)` is called after every pick's and unload's grip (a no-op except in TestCellController, which records the in-hand belief).
- `evaluation/test_cell.run_shift(..., sensing=, place=, grasp_torquescale=...)` (the config names the v4.2 options only when they are set).
- I did not touch the controller's slot mechanism, the insertion actors or the speed limits (branch `v42-actors`). Merging the two is mechanical (that branch's docs/v4_2_actors.md, section 8): the `tray_place_on` branch of `sort` goes into its `put(...)`, before v4.1's place; one `ModuleRecord.places`; `seen = self.seen(cube)` before the unload slot's call; the controller's and `run_shift`'s new arguments do not collide. A learned pick should be handed `ctl.seen(part)`.

## 2. How it was measured

The runs use InsertionEnv's bare scene (the cell's robot, rail, conveyor and the planned lid, drawer and pneumatic testers), with the cell's own code (`ScriptedTending.unload` with the compliant pull, `pick_for`, `control/sensing.py`, `control/tray_place.py`), as the probes did; the place adds the PASS tray with real walls (1 mm per side, a 1.5 mm lead-in, as `TestCellConfig(tray_walls=True)`), the presentation runs in the dressed test cell (`TestCellController.present` and its camera). Every grasp uses torque scale 5. Scripts: `probes/bl_chain.py` (unload, then place), `probes/bl_pick.py` (pick, then the insertion), `probes/bl_present.py`, `probes/bl_analyze.py` (the tables).

- **Episodes** are InsertionEnv's distribution (tester A, B or C; moved ±1.5 cm and turned ±10 deg; nest clearance 0.25-0.5 mm, chamfer 0.5-1 mm), drawn fresh: the unload-and-place chain from `[20261210, i, k]` (i = 0..299: k = 0 the episode, 1 the seated start, 2 the unload's camera estimate, 3 the pocket's, 4 a retry's), the pick from `[20261211, i, k]` (i = 0..199: k = 0 the episode, 2 the camera's estimate). The insertion's sensor noise is seeded as its evaluation seeds it (`NOISE_SEED + i`).
- **The place's variants run from the same state** after the unload (paired): the yaw-fixed place, (a), (b) and (a)+(b). Pocket `i mod 8` (all eight evenly).
- **Forces** at every 2 ms physics step: the nest force during the unload (`NestForceWatch`), the module-tray force during the place (`TrayForceWatch`).

## 3. The place, at 1 mm per side

300 places per variant, the same 300 states (each module unloaded from its tester by the compliant camera-aimed pull, then carried to the PASS tray), pocket `i mod 8`, the pocket and the module in the hand known only as estimates.

| 300 places, paired | Yaw-fixed only | (a) guarded descent | (b) check-and-retry | **(a) + (b)** |
|---|---|---|---|---|
| **Seated** | 291 = **97.0 %** (94.4-98.4) | 296 = 98.7 % (96.6-99.5) | **300 = 100 %** (98.7-100) | **300 = 100 %** (98.7-100) |
| Leaning or held up on a wall (jammed) | 9 = 3.0 % (1.6-5.6) | 4 = 1.3 % (0.5-3.4) | 0 (0-1.3 %) | 0 (0-1.3 %) |
| Tipped over, in a neighbour, elsewhere | 0 (0-1.3 %) | 0 | 0 | 0 |
| Against the yaw-fixed place (paired) | | 8 gained, 3 lost (p = 0.23) | 9 gained, 0 lost (p = 0.004) | 9 gained, 0 lost (p = 0.004) |
| Retries used: none / one / two | | | 292 / 8 / 0 | 293 / 7 / 0 |
| Descents stopped on a wall | | 42 = 14.0 % (10.5-18.4) | | 41 = 13.7 % (10.2-18.0) |
| **Tray force** (2 ms), median / p90 / max | 28.5 / 38.3 / 52.0 N | **10.2 / 15.5 / 28.3 N** | 29.5 / 39.0 / 58.9 N | **10.2 / 15.9 / 44.9 N** |
| Tray force over 50 N | 2 = 0.7 % (0.2-2.4) | 0 (0-1.3 %) | 3 = 1.0 % (0.3-2.9) | 0 (0-1.3 %) |
| **Time**, median / p90 / max | **6.90** / 6.95 / 6.95 s | 7.50 / 7.95 / 9.90 s | 7.15 / 7.20 / 11.70 s | 7.80 / 8.20 / 14.35 s |
| ... a place that needed a retry | | | 10.2-11.7 s | 11.7-14.35 s |

- **Every miss is the same kind as in v4_2_trays.md:** the module leans about 9-12 deg on one wall. They are spread over the testers (3 A, 3 B, 3 C) and mostly in the outer columns (6 of 9 in pockets 0, 3, 4 and 7).
- **The retry catches every one.** Each leaning module was gripped again and seated at its first retry (15 retries over the two variants, all seated); none needed a second. A retried place takes about 4-5 s more.
- **The guarded descent halves the misses but does not remove them** (4 left, not significantly fewer than 9: p = 0.23); its value is the force: it stops at 3 N and backs off, so the place pushes the tray with 10 N instead of 28 N (median), and never over 50 N. It costs 0.6 s per place (0.9 s with the retry's check).
- **The strongest script is (a) + (b):** every module seated, the lowest forces (max 44.9 N, during a retry's set-down), 7.8 s median. (b) alone is as reliable and faster (7.15 s), but pushes the tray as hard as the plain place (3 places over 50 N).
- Seated modules sit square to the tray: yaw median 0.3 deg, max 2.4 deg.

**Why the yaw-fixed place seats 97 % here and 87 % in v4_2_trays.md.** Two things differ from phase 1: the stiffer grasp, and the in-hand belief (phase 1's probe kept the camera's error across the pads, where the fingers in fact centre the module). The same 150 episodes (the first half), the yaw-fixed place only:

| 150 places, the yaw-fixed place | In-hand belief centred across the pads (the cell's) | The probe's belief (the camera's error across the pads too) |
|---|---|---|
| **The stiffer grasp** (torque scale 5) | **148/150 = 98.7 %** (95.3-99.6) | 148/150 = 98.7 % (95.3-99.6); 2 more and 2 fewer than the cell's belief (p = 1) |
| **v4.1's weld** (torque scale 1) | **126/150 = 84.0 %** (77.3-89.0); the stiffer grasp seats 23 more, 1 fewer (p = 3e-6) | 125/150 = 83.3 % (76.6-88.4) |

**The stiffer grasp explains it.** With v4.1's weld (torque scale 1) the module turns in the pads on its way to the tray (the drawer's 2.8 deg cock is the largest case), and lands crooked; with torque scale 5 it arrives as it was gripped. The in-hand belief makes no difference (the across-pad error was small next to the clearance). With v4.1's weld and the probe's belief, the place seats 83 %, which reproduces phase 1's 87.3 % (81.1-91.7) within its interval.

## 4. The unload, the pick and the insertion

### 4.1 The unload (the compliant pull, camera-aimed, the stiffer grasp)

The 300 unloads of the place's chain (101 lid A, 107 drawer B, 92 pneumatic C).

| 300 unloads | |
|---|---|
| Out and held at the carry height | 300/300 = 100 % (98.7-100) |
| **Jammed** (the weld stretched > 2 mm while in the nest) | **0/300 = 0 %** (0-1.3) |
| Cocked > 2 deg in the nest | 0/300 = 0 % (0-1.3) |
| **Peak nest force** (2 ms), whole unload, median / p90 / max | **9.2 / 18.0 / 32.1 N** (the higher ones are the fingers closing on a camera-misaimed module, before the pull, as in v4_2_unload.md) |
| ... over 30 N; over 50 N | 7 = 2.3 % (1.1-4.7); **0 = 0 %** (0-1.3) |
| ... at the cell's 50 ms sample, max | 6.2 N |

| Per tester | A lid (101) | **B drawer (107)** | C pneumatic (92) |
|---|---|---|---|
| The module's tilt in the hand (against the hand's axis) after 1 s held, median / max | 0.14 / 1.04 deg | **0.75 / 0.92 deg** | 0.14 / 0.78 deg |
| **Cocked > 2 deg in the hand** | 0/101 (0-3.7 %) | **0/107 (0-3.5 %)** | 0/92 (0-4.0 %) |
| Unload time, median | 7.70 s | 9.90 s | 7.70 s |

**The drawer's cock is gone.** On the first 150 episodes, the same unloads with v4.1's weld and with the stiffer one (paired):

| Paired, v4.1's weld → the stiffer grasp | A lid (48) | **B drawer (54)** | C pneumatic (48) |
|---|---|---|---|
| In the hand after 1 s, median / max | 0.29 / 0.75 → 0.13 / 0.93 deg | **2.75 / 3.10 → 0.73 / 0.89 deg** | 0.24 / 0.75 → 0.17 / 0.78 deg |
| Cocked > 2 deg in the hand | 0 → 0 | **54/54 → 0/54** | 0 → 0 |
| Peak nest force, median / max | 8.0 / 28.8 → 9.3 / 29.0 N | 7.2 / 31.0 → 7.3 / 31.0 N | 8.3 / 28.2 → 9.8 / 32.1 N |
| Jams; time median | 0 → 0; 7.70 → 7.70 s | 0 → 0; 9.90 → 9.90 s | 0 → 0; 7.70 → 7.70 s |

This reproduces the unload agent's measurement (0/53 cocked, 0.7 deg). The drawer's remaining 0.7 deg is not a turn in the pads: it is the hand's own tilt at the moment of the grip (0.77 deg, the arm's sag at the drawer's posture), which the weld locks in as the module's pose in the hand. The lid and pneumatic unloads are not otherwise disturbed: the same forces, the same times, no jams.

### 4.2 The pick (keyed, camera-aimed, the stiffer grasp)

200 picks off the belt (the cell's ±3 mm, ±5 deg placement), each aimed at the camera's estimate and, from the same start, at the truth.

| 200 picks | |
|---|---|
| **Held** (the weld engaged, holding in the carry posture) | **200/200 = 100 %** (98.1-100) |
| **Right way round** (the rib within 45 deg of where the truth pick puts it) | **200/200 = 100 %** (98.1-100); the largest difference 0.3 deg |
| The module in the hand against the truth pick's, median / p90 / max | 0.58 / 1.40 / 2.05 mm, all along the pads (across them under 0.01 mm) |
| The cell's belief of it against the truth, median / p90 / max | 1.07 / 1.66 / 2.22 mm (along the pads: sd 0.8 mm, the camera's; and a constant 0.9 mm in height, section 8) |
| Pick time, median | 9.5 s |

**The stiffer grasp matters for the pick too.** The first 40 picks again with v4.1's weld: the module's centre sits in the same place in the hand (within 0.011 mm), but it arrives in the carry posture **tilted 3.6 deg** (median; 3.7 max) against 1.06 deg with the stiffer grasp (of which 0.77 deg is the hand's own tilt). It is the drawer's effect again: the keyed pick often closes the fingers tangentially, and the 0.1 m/s lift turns the module about the closing axis. So in v4.1's cell a picked module reached the nest cocked about 3 deg in the hand, which InsertionEnv's episodes never showed the insertion (they put the module at the weld's own pose: the grasp as it was gripped). With the stiffer grasp the cell and the env agree.

### 4.3 The insertion from the pick's grasps

The first 100 picks' episodes (InsertionEnv's development distribution, fresh: tester, nest, its camera error), each insertion run twice, from the camera pick's grasp and from the truth pick's (paired: the same episode, nest, camera error and sensor-noise seed), by the frozen search script and by the locked learned insertion (`insertion_ppo_r2_seed0@final`, deterministic), the weld at torque scale 5.

| 100 paired | From the truth pick's grasp | **From the camera pick's grasp** | Discordant |
|---|---|---|---|
| Frozen search script | 81/100 = 81.0 % (72.2-87.5) | **84/100 = 84.0 %** (75.6-89.9) | 3 lost, 6 gained (p = 0.51) |
| Learned insertion (seed 0) | 100/100 = 100 % (96.3-100) | **99/100 = 99.0 %** (94.6-99.8) | 1 lost, 0 gained (p = 1) |

- **The camera-aimed pick costs the insertion nothing measurable.** The probes' indicative drop (search 90 → 82 %, learned 98 → 95 % on 60) does not show here, with grasp offsets of the same size (0.6 mm median, 2.05 mm max); the probes' 60 pairs were indicative only (5 and 2 discordant pairs).
- The learned insertion beats the search on the same 100 camera grasps: 16 episodes only it seats, 1 only the search seats (p = 0.0003). Its one failure ran to the time budget without releasing; the search's 16 failures are all "not seated". Times: learned 6.5 s, search 11.3 s (medians of the successes); peak forces 18.7 / 13.7 N median, at most 32.3 / 24.8 N.
- **Plan decision 2** (retrain the insertion once on realistic grasps if it drops) **is not triggered** by this measurement.

**The insertion with v4.1's weld** (the same 100 episodes and grasps, torque scale 1 in the insertion's episodes; paired against torque scale 5):

| 100 paired | v4.1's weld → the stiffer grasp, from the camera pick's grasp | ... from the truth pick's grasp |
|---|---|---|
| Frozen search script | 74/100 = 74.0 % (64.6-81.6) → **84/100** (75.6-89.9); 5 lost, 15 gained (p = 0.041) | 75/100 (65.7-82.5) → 81/100 (72.2-87.5); 7 lost, 13 gained (p = 0.26) |
| Learned insertion (seed 0) | 99/100 → 99/100; 1 lost, 1 gained (p = 1) | 100/100 → 100/100 |

**The stiffer grasp helps the frozen search** (about +6 to +10 points: the module no longer swings in the pads while the spiral presses it against the chamfer) and leaves the learned insertion where it was. So the scripted insertion baseline must be re-measured with the stiffer grasp, as the plan already says for every baseline; the learned insertion needs no retraining for it.

## 5. The presentation

The first 100 unloads of the chain (the compliant camera-aimed pull, the stiffer grasp), each module put in the dressed test cell's hand exactly as the unload left it (its pose and the weld), at its tester's stop, then `TestCellController.present` with realistic sensing (the wrist turned from the in-hand belief) and, beside it, v4.1's (from the simulator), and the cell's `look("vision")` with its imaging noise.

| 100 presentations | Realistic sensing | The simulator's pose (v4.1) |
|---|---|---|
| **Label seen** (noisy image, the cell's inspection rule) | **100/100 = 100 %** (96.3-100) | 100/100 = 100 % (96.3-100) |
| Label seen in a clean image | 100/100 | 100/100 |
| Front under a finger | 0 | 0 |
| **Time** (from the tester's stop: the drive, the swing and wrist turn, the 0.2 s settle) | **6.65 s** (every one) | 6.65 s |
| The label's speed at the capture, median / max | 3.7 / 3.8 mm/s | 3.7 / 3.8 mm/s |

The belief and the truth give nearly the same wrist turn (0.06 deg apart in the median, 0.64 deg at most: the stiffer grasp keeps the module square, and the fingers square its yaw); the label's white share is 0.21 median, 0.18 at least, against the rule's 0.08. The presentation has no reliability gap; a learned presentation could win only time, under the capture speed limit.

## 6. The defaults reproduce v4.1

Every option is off by default, and with the defaults the code paths are v4.1's. Checked three ways:

- **Unit tests** (`tests/test_v42_baselines.py`): the cell controller's pick and keyed pick with the defaults against verbatim copies of v4.1's (main at `b451562`), from the same state: positions, velocities, the solver's warm start, time, the arm's command and the weld all equal bit for bit (the unload's own such test, `tests/test_extraction.py`, still passes with the new grip hook); the options default to off (`grasp_torquescale` 1, `sensing` "truth", no guarded descent, no retries), and with them the controller draws nothing from its new stream.
- **Main against this branch, whole runs** (a script kept out of the repo, run once with main's source on the path and once with this branch's): an 8-module shift of the default cell (the line's door, the straight-down insertion, 2 s tests), a 5-module shift of the planned testers with phase 1's options on (the compliant unload, the walled trays, the feel_v2 door, the search insertion), and three InsertionEnv episodes run by the search script. **Identical**: every KPI, every module record (the new, empty `places` aside), the events, the activities, the testers' timeline, the door log, and the insertion episodes' outcomes, final `qpos` and time.
- `uv run ruff check .` passes; `tests/test_v42_baselines.py`, `tests/test_tray_pockets.py`, `tests/test_extraction.py` and `tests/test_test_cell.py` pass (55 tests).

**Each option does what it says** (also in `tests/test_v42_baselines.py`): the weld engages with the configured torque scale, in the cell and in InsertionEnv's episodes; the camera model's errors have sigma 0.8 mm per axis and 0.5 deg, never past 3 mm or 2 deg; a realistic pick aims at an estimate, draws only from its own stream and leaves a belief centred across the pads, with the rib on the right face; with a pocket believed 3 mm off across the radius, the plain place leaves the module leaning on a wall, the guarded descent stops, re-centres and seats it, and the check-and-retry seats it on a retry; a seated module is not retried; the cell's `sort` with the options records the place (its check, its force under 50 N).

**The fully fair scripted cell runs end to end.** One 12-module shift (seed 1; `fair_cell_shift_seed1.json`) with every v4.2 option on: the planned lid, drawer and pneumatic testers, the feel_v2 door, the frozen search insertion, the compliant unload, realistic sensing, the walled 1 mm trays with (a) + (b), the stiffer grasp, 45 s tests. 12/12 sorted, all correctly (11 PASS, 1 FAIL), no operator; 47.4 judged modules per hour; one insertion failed its first try and seated on its second (11/12 first try); unload nest force at most 28.7 N (2 ms); 11 places, all seated at the first set-down (one guarded stop), 8.95-9.6 s each, at most 15.1 N on the tray. One shift is a smoke test, not a measurement; the cell comparison is phase 4's.

## 7. What this means for the plan

**Room for a learned skill, against the strongest fair script:**

| Skill | Strongest fair script | Reliability room | Time room | Force room |
|---|---|---|---|---|
| **Sort / place** (1 mm pockets) | (a) + (b): 300/300 seated | **none** (the script's misses are below 1.3 % at 95 %) | 7.8 s median (the plain place 6.9 s; a retry 11.7-14.4 s) | the guarded descent already pushes 10 N median, 45 N max |
| **Pick** | keyed, camera-aimed: 200/200 | none | 9.5 s | - |
| **Pick, judged downstream** (the insertion) | the camera pick's grasps | none measured (search 84 vs 81 %, learned 99 vs 100 %, 100 paired) | - | - |
| **Unload** | the compliant pull: 0 jams in 300, never cocked | none | 7.7 s (9.9 s at the drawer), about 0.75 s more than v4.1's jamming pull | the grip's 9 N median, 32 N max (the pull itself about 9 N, v4_2_unload.md) |
| **Presentation** | the computed pose: 100/100 | none | 6.65 s, under a capture speed limit | - |
| (Insertion, for reference: learned already) | the frozen search: 84 % | **15 points** (the learned one: 99 %) | 11.3 → 6.5 s | - |

What this means for the plan and its targets:

1. **No motion skill of v4.2 has a reliability gap against its fair script any more.** The place was planned first because its fair script was expected to miss about 10 % at 1 mm (v4_2_trays.md). Two things close that gap: the stiffer grasp (decision 5) lifts the plain yaw-fixed place from 84 % to 97 %, and the retry (decision 4) takes it to 100 %. **The stiffer grasp alone removes most of the place's room.** That is the right call physically (the soft weld was a simulator artifact, and a learned place would have "won" on it), but it changes the plan's case for the place.
2. **What is left to learn is time and force**, as for the unload and the presentation already. The scripts' times are mostly their own slow moves (0.1 m/s vertical, 0.01 m/s guarded descent, a 0.2 s settle), so any time win depends on **the shared speed limits** (plan section 3, item 2; the other agent's work). With limits that let a policy move faster than the scripts' moves, a "win" would be a speed setting, not a better decision; the targets should compare at equal limits, and state ties as ties.
3. **The targets need the user's review before any training.** Options to put to the user: (i) keep the four skills, with targets of "as reliable (non-inferior), and faster or gentler" against the strongest script, accepting likely ties on success; (ii) make the place harder in a realistic way (a tighter, machined 0.5 mm tray; a denser, keyed tray one way round; a module fed with a larger in-hand error), and set the clearance from a spec before measuring, not to make room; (iii) move effort to v4.3's scheduler, where the plan already expects real decisions.
4. **The insertion re-check (decision 2) is not triggered:** the camera-aimed pick's grasps do not lower the insertion (100 paired, learned 99 vs 100 %, search 84 vs 81 %).
5. **The stiffer grasp is safe for the existing skills, and changes two baselines:** the lid and pneumatic unloads and the presentation are unchanged by it; the drawer's cock goes away (54/54 → 0/54), and so does a 3 deg cock that v4.1's picks left in the hand. It **raises the frozen search insertion** by about 6-10 points (74 → 84 % from the camera grasps, p = 0.04) and leaves the learned insertion at 99-100 %. The v4.1 cell's numbers, scripted and learned, are therefore not comparable with v4.2's (as plan section 5 already says), and the insertion's scripted baseline should be quoted with the stiffer grasp.
6. **The cell itself** now runs every job from estimates (`sensing="realistic"`), places through the strengthened place, and watches the place's force at 2 ms; the fair scripted cell for phase 4 is these options together (section 6 ends with a short shift of it).

## 8. Caveats

- The weld is a simulation stand-in for a firm grip. At torque scale 5 it holds the module square in the hand; whether a real Franka Hand's pads hold a 97 g module that well across a 0.1 m/s lift is not known here. It is the user's decision 5, applied to every actor.
- The place's force watch is the module-tray contact force; the place's force on the hand is not watched.
- The check-and-retry uses the cell's physical in-pocket rule as its check, as the task asked; a real cell would need a sensor for it (a height probe or a camera on the tray), and would see the leaning module's direction, which the retry uses to choose its grip.
- The in-hand belief has a small systematic height error (the module sits about 0.9 mm higher in the hand than the grasp aimed: the pads lift it as they close), which lowers the release by that much; it is the same for every variant.
- Sample sizes: 300 places per variant, 300 unloads, 200 picks, 100 paired insertions per actor, 100 presentations. With no misses, 300 trials bound a failure rate below 1.3 % (the upper end of the interval), not at 0.

## Files

- Code: `src/polypanda/simulation/workcell.py` (`grasp_torquescale`, `attach`), `src/polypanda/simulation/test_cell.py` (`TestCellConfig.grasp_torquescale`), `src/polypanda/environments/insertion.py` (`setup`'s weld), `src/polypanda/control/sensing.py` (new), `src/polypanda/control/tray_place.py` (new), `src/polypanda/control/test_cell.py` (`sensing`, `place`, `sense_rng`, `seen`, `grasped`, `belief_in_hand`, `rib_yaw`, `pick`, `pick_for`, `tray_place`, `squared_yaw`, `present`, `sort`, `ModuleRecord.places`), `src/polypanda/control/scripted_cell.py` and `scripted_tending.py` (`seen=` on the picks, `grasped`), `src/polypanda/evaluation/test_cell.py` (`run_shift`).
- Tests: `tests/test_v42_baselines.py`.
- Runs: `probes/bl_common.py`, `bl_chain.py`, `bl_pick.py`, `bl_present.py`, `bl_analyze.py`.
- Results: `results/v4/v42_baselines/` (`chain_part1.json`, `chain_part2.json`: the unloads and places; `chain_ts1.json`, `chain_probebelief.json`, `chain_ts1_probebelief.json`: the place's decomposition; `picks.json`, `picks_ts1.json`; `insert_{search,policy}.json`, `insert_{search,policy}_ts1.json`; `present.json`; `fair_cell_shift_seed1.json`; `summary.json`, `analysis.txt`).
- Re-run: `uv run python probes/bl_chain.py --start 0 --n 150 --state --out <json>` (and `--start 150`), `probes/bl_pick.py --n 200 --out <json>`, then `--insert search|policy --picks <json> --k 100`, `MUJOCO_GL=egl uv run python probes/bl_present.py --chain <chain json> --n 100 --out <json>`; `uv run python probes/bl_analyze.py results/v4/v42_baselines`.
