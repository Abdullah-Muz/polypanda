# v4.2: the fair baselines at equal speed limits (the speed-matched scripts), and svf in the cell

*Built and measured on branch `v42-fastscripts` (from main `9566a40`), 2026-11-29, for decision 6 of [v4_2_plan.md](v4_2_plan.md) (section 9: the targets are "as reliable as the fair script, and faster or gentler, at equal speed limits"). It follows [v4_2_baselines.md](v4_2_baselines.md), [v4_2_actors.md](v4_2_actors.md) (the speed limits), [v4_2_place_env.md](v4_2_place_env.md), [v4_2_pick_env.md](v4_2_pick_env.md), [v4_2_unload.md](v4_2_unload.md) and [v4_3_headroom.md](v4_3_headroom.md). **No training. No evaluation set was drawn:** the settings were tuned on fresh streams of their own (seeds 20261240 and 20261241), and the final numbers use the fair baselines' development streams (20261210, 20261211), so old and new pair episode by episode. Raw results: `results/v4/v42_fair_baselines/`. **Updated 2026-11-30** (section 9, branch `v42-seatcheck`): the tray camera's seat check reads the module's height, and the place and the chain were re-measured with it. Rates have Wilson 95 % intervals; times and forces are median / p90 / max.*

## 0. The short version

- **Why.** The phase-1 scripts move slower than the shared speed limits allow: their vertical moves average 0.1 m/s (peak 0.157 m/s) where 0.20 m/s is allowed low down, their joint moves 1 rad/s on average, the place's guarded approach 10 mm/s. A learned skill moving at the limits would "win" on time against that slowness alone. So every script now has a **speed-matched** version: its moves take the fastest profile the same limits allow, and each job's own slow phases were tuned by measurement.
- **One switch:** `TestCellController(fast_scripts=True)` (only with `speed_limit` set), `run_shift(fast_scripts=True)`, and `fast_scripts: true` in the pick and place envs' configs. Off by default: v4.1 and the phase-1 cell reproduce bit for bit (section 6).
- **The speed-matched baselines** (speed limits on, realistic sensing, the stiffer grasp, real 1 mm pockets with the tray camera's seat check), against the phase-1 scripts under the same limits on the same episodes:

| Skill (episodes) | Reliability (speed-matched) | Time, phase 1 → speed-matched (median) | Force, phase 1 → speed-matched (median / max) |
|---|---|---|---|
| **Pick** (200) | 200/200 held the right way round (98.1-100 %) | **9.50 → 6.80 s** (−2.7 s, −28 %) | 18.7 / 21.0 → **10.5 / 11.0 N** |
| ... downstream insertion (100) | learned 98/100, search 83/100 (paired with phase 1's picks: p = 1 both) | learned 6.5 → 6.65 s | - |
| **Unload** (300) | 300/300 out, 0 jams, 0 cocked (0-1.3 %) | **7.70 → 5.80 s** (−2.15 s; the drawer 9.90 → 7.50 s) | 9.2 / 32.1 → 9.0 / 32.0 N (unchanged) |
| **Place** (300) | **299/300 seated (98.1-99.9 %)** with the height-aware seat check of 2026-11-30 (section 9; 298/300 with phase 1's check); phase 1 under the limits 300/300: 1 lost, p = 1.0 | **7.85 → 6.85 s** | 10.2 / 54.7 → 10.0 / 53.6 N (unchanged) |
| **Presentation** (100) | 100/100 labels seen (96.3-100 %) | **6.65 → 5.10 s** (−1.55 s) | (capture speed 3.4 → 13.5 mm/s, under the 20 mm/s limit) |

- **What did not work, and was not kept:** a faster compliant pull (60-100 mm/s) saves only 0.3-0.5 s and doubles the pull's force; a fast set-down into the tray (at the limit, from any start height tried) lost reliability (298/300) and raised the force tail; smoothing the profiles' jerk cost time and changed nothing.
- **One trade-off, reported as a tie:** the chain of speed-matched unload then place seats 299/300 against phase 1's 300/300 (1 lost, p = 1.0), with the height-aware seat check (2026-11-29, before it: 298/300). The place itself is not the cause: from phase 1's unloads the speed-matched place seats 300/300. The speed-matched unload grips the module 0.7 mm lower in the hand, and at the drawer that makes the place meet a wall more often (section 3.1). Phase 1's slow final approach to the unload's grip was tried once (2026-11-30, section 9): it failed 2 grips of 300 and was not kept.
- **2026-11-30 (section 9):** the tray camera's seat check now also reads the top face's height, so a module standing upright on a wall's top is no longer called seated; the place env's success needs the physical rule and the camera's call both.
- **svf in physics** (three dev shifts each, the fully fair scripted cell): shortest visit first judged **55.8 modules/h against 50.5** for longest waiting (+4.8 % and +4.1 % on seeds 2 and 3; +25 % on seed 1, where the lw shift lost 3 modules to insertion failures that the svf shift did not meet), and cut the median lead time from 186 s to 119 s on every seed. The cell model, refitted from the three lw shifts, predicted +5.6 % (5.5-5.8) and its lw throughput (50.6 /h) matched the physics (50.5 /h); with v4.1's times it had predicted +7.3 %. svf in this cell serves almost only the lid and the pneumatic tester (the drawer got 1 module of 30): its visit is the costliest here.
- **What is left for a learned skill to win** (section 7): no reliability gap worth the name (the place's 1 of 300 at most); time and force only, now against scripts that already move at the limits.

## 1. What was built

### 1.1 The speed-matched moves (`control/fast_scripts.py`, `control/speed_limit.fastest_fractions`)

`FastScripts` holds the settings; `ScriptedCell.fast` (None by default) switches them on, and only **inside one of the four jobs**: each job's own script enters `ScriptedCell.moving(job)` (the pick: `ScriptedCell.pick`, `ScriptedTending.pick_for`; the unload: `ScriptedTending.unload`; the presentation: `TestCellController.present`; the place: `tray_place.aim_at_pocket`, `place_from_aim`, `TestCellController.put` and `reject`, the env's bin drop). Outside a job (the door, the insertion, the rail drives, the operator moves) nothing changes. Inside one, the primitives (`move_joints`, `vertical`, `line`) take the **time-optimal (trapezoidal) profile** of the same path under a share of the shared limits (`profile`):

- the hand's speed (0.65 m/s; 0.20 m/s below the reach height, applied 1 cm above it to spare the discretisation) and acceleration (3 m/s²), as the governor reads them;
- for joint moves also the joints' speed and acceleration: 1.6 rad/s (the cell's own peak wrist rate, and the learned pick's action limit of 0.08 rad per step) and 7.5 rad/s² (the Franka arm's lowest joint acceleration limit);
- the share (`pick`, `unload`, `present`, `place`): **0.95** for every job (below).

A profile is the fastest from rest to rest, by a forward and a backward pass over the path, then stretched to whole control steps (its speeds and accelerations only fall). The paths are the scripts' own: the same straight lines and joint interpolations, the same closed loop going down.

**The arrival.** At 0.19 m/s the servos lag the command by about 1 cm. Phase 1's closed-loop settle at the end of a downward move would read that lag as an error and overshoot (measured: the hand 6 mm under the target at the unload's grip, the grasp failing). The speed-matched move lets the hand arrive first (moved under 1 cm/s over a control step) and only then corrects it, with the same 1 mm / 2 mm tolerance (`ScriptedCell._vertical_fast`, at most 10 steps more). A job that ends on a fast rise lets the hand arrive before it hands over (`ScriptedCell.arrive`: the place, the bin drop).

### 1.2 Each job's own slow phases (tuned, section 2)

| Setting | Phase 1 | Speed-matched (chosen) |
|---|---|---|
| the moves' share of the limits (pick, unload, present, place) | (their own pace: 0.1 m/s, 1 rad/s, 0.8 rad/s) | **0.95** |
| `pull_speed`: the unload's compliant rise | 0.03 m/s | **0.03 m/s** (unchanged) |
| `present_settle`: the presentation's fixed stop before the image | 4 steps (0.2 s) | **0** (the capture limit's own wait: until the hand is under 0.02 m/s) |
| `place_set_down`: the place's descent towards the tray, and a retry's reach for a leaning module | its own pace | **its own pace** (phase 1's: `ScriptedCell.paced`) |
| `guard_speed`, `guard_approach`: the guarded descent | 10 mm/s from 4 mm over the walls' top | **20 mm/s from 6 mm** |

Grips (0.6 s), the settle before the seat check (0.2 s), the rail drives (already at the rail limit's cosine peak) and the governor are unchanged.

### 1.3 The env-side scripted actors

- **The pick** (`environments/cell_pick.py`): `CellPickConfig.fast_scripts` (default False). `ScriptedPickPolicy` then takes the same profiles for its approach, descent and lift, capped by the env's own action layer (10 mm per step per axis, 0.08 rad per step, which bind any policy of the env), with the same arrival rule; the env's finish move (the cell's last move of the pick) is speed-matched too, for every actor.
- **The place** (`environments/cell_place.py`): `CellPlaceConfig.fast_scripts` (default False). The env's start (the scripted aim) and `evaluation/cell_place.run_script` then run the speed-matched place on the env's controller, through the same code as the cell.
- `scripts/evaluate_cell_pick.py reproduce --fast chosen` and `probes/pe_env_script.py --fast` run them.

### 1.4 Shortest visit first in the cell (`TestCellController(scheduler="svf", visit_times=...)`)

`choose_svf`: of the testers with work (one that needs the robot now, or a running one to be served when its test ends), the one whose visit would free the robot soonest (`visit_time`: the drive there, any wait for its test's expected end, its door, the unload, the camera and a PASS sort if it holds a module, the fetch and the drive back, the load phase and the close), from the cell's mean times (`visit_times`: a `scheduling/timing.Timing`, as `scripts/sched_headroom.py` fits them from a cell's shifts). It is the cell model's rule (`scheduling/rules.visit_time`) on the cell's own state; ties go to the longest waiting. A running tester chosen is driven to and waited at (`wait_at`). The default stays `scheduler="lw"` (v4.1's longest waiting).

## 2. Choosing the settings (measured, not guessed)

Each job was run at several speed settings on a tuning stream of its own (the chain [20261240, i, k], i = 0..59 or 0..79, as the baselines' chain: the compliant camera-aimed unload, then the fair place into PASS pocket i mod 8; the pick on [20261241, i, k]), paired against the phase-1 scripts under the same limits. The rule: **the fastest setting with no loss of reliability and no large force increase.**

### 2.1 The pick (60 picks; the cell's `pick_for` in the pick env, the env judging)

| Share of the limits | Held, right way | Time (median) | Offset in the hand | Peak external force (median / max) |
|---|---|---|---|---|
| phase 1 | 60/60 | 9.50 s | 0.51 mm | 18.8 / 20.8 N |
| 0.6 | 60/60 | 9.65 s | 0.50 mm | 15.5 / 15.8 N |
| 0.8 | 60/60 | 7.65 s | 0.47 mm | 12.3 / 13.0 N |
| **0.95 (chosen)** | **60/60** | **6.90 s** | **0.49 mm** | **10.4 / 10.9 N** |

The faster the pick, the gentler: phase 1's 18 N is the hand pressing the just-welded module into the belt at the slow lift's start; the speed-matched lift leaves sooner. (At 0.6 the joint moves, capped at 0.6 × 1.6 rad/s, are slower than phase 1's own wrist turn, so the pick is no faster.)

### 2.2 The unload (60 unloads)

| Moves' share; pull | Out, 0 jams | Time (median; drawer) | Nest force, whole unload (median / p90 / max) | ... the pull itself (median / p90 / max) |
|---|---|---|---|---|
| phase 1 | 60/60 | 7.70; 10.0 s | 9.2 / 19.0 / 31.2 N | 6.0 / 10.3 / 14.3 N |
| 0.6; 30 mm/s | 60/60 | 7.38; 10.25 s | 9.0 / 20.0 / 31.0 N | 6.2 / 10.2 / 13.6 N |
| 0.8; 60 mm/s | 60/60 | 5.85; 7.95 s | 15.6 / 22.2 / 31.3 N | 12.2 / 18.6 / 23.5 N |
| 0.95; 100 mm/s | 60/60 | 5.28; 7.05 s | 14.1 / 22.3 / 31.0 N | 12.6 / 22.1 / 22.8 N |
| 0.95; 50 mm/s | 60/60 | 5.47; 7.30 s | 14.0 / 20.2 / 31.0 N | 9.8 / 15.4 / 20.0 N |
| **0.95; 30 mm/s (chosen)** | **60/60** | **5.78; 7.55 s** | **9.2 / 20.2 / 31.0 N** | **6.5 / 10.3 / 12.7 N** |

The moves give 1.9 s; a faster pull only 0.3-0.5 s more, at twice the pull's force. The pull stays at 30 mm/s. (The whole unload's max, 31 N, is the fingers closing on a camera-misaimed module, before any pull: the same in every setting.) The tilt in the hand never passed 1.07° in any setting.

### 2.3 The place (60-80 places; every one seated in every setting below)

| Set-down; guarded descent | Starting from | Descents stopped on a wall | Tray force (median / p90 / max) | Time (median / p90 / max) |
|---|---|---|---|---|
| phase 1: own pace; 10 mm/s from 4 mm | phase 1's unload | 11.7 % | 9.4 / 12.3 / 18.6 N | 7.85 / 8.25 / 8.75 s |
| fast 0.6; 10 mm/s from 4 mm | its own unload | 36.7 % | 12.7 / 24.6 / 38.7 N | 7.75 / 9.31 / 9.80 s |
| fast 0.8; 20 mm/s from 3 mm | its own | 25.0 % | 17.8 / 26.0 / 30.8 N | 6.15 / 6.56 / 7.60 s |
| fast 0.95; 40 mm/s from 2 mm | its own | 28.3 % | 19.4 / 31.8 / 39.9 N (20 % over 30 N) | 5.43 / 5.77 / 6.70 s |
| fast 0.95; 10 mm/s from 4 mm | phase 1's unload | 30.0 % | 11.1 / 18.4 / 38.9 N | 6.00 / 6.95 / 11.90 s |
| ... with the jerk smoothed (3 steps) | phase 1's | 31.7 % | 11.4 / 18.9 / 30.0 N | 7.03 / 8.42 / 9.25 s |
| fast 0.95; 10 mm/s from 6 mm | phase 1's | 28.3 % | 9.8 / 14.5 / 38.8 N | 6.20 / 7.45 / 11.70 s |
| fast 0.95; 20 mm/s from 6 mm | phase 1's | 26.7 % | 9.3 / 17.3 / 31.0 N | 5.75 / 6.05 / 7.25 s |
| fast 0.95; 30 mm/s from 8 mm | phase 1's | 3.3 % | 8.6 / 12.1 / 20.4 N | 5.60 / 5.65 / 5.95 s |
| ... the same, final 300 (from the speed-matched unload) | its own | 23.3 % | 9.9 / 24.2 / 48.3 N; **298/300 seated** | 5.65 / 6.15 / 15.65 s |
| own pace; 10 mm/s from 4 mm, final 300 | the speed-matched unload | 36.3 % | 11.0 / 21.6 / 40.1 N; **298/300 seated** | 7.10 / 8.15 / 13.65 s |
| own pace; 10 mm/s from 5 mm (80) | the speed-matched unload | 30.0 % | 9.6 / 18.1 / 31.7 N | 7.20 / 8.48 / 14.10 s |
| **own pace; 20 mm/s from 6 mm (80, chosen)** | **the speed-matched unload** | **8.8 %** | **9.6 / 14.3 / 20.0 N** | **6.85 / 6.86 / 7.95 s** |
| fast 0.95; 30 mm/s from 10 mm (80) | the speed-matched unload | 37.5 % | 10.7 / 23.3 / 42.0 N | 6.05 / 6.81 / 7.30 s |

What the measurements showed, in order:
1. **A fast set-down meets the walls.** At the end of a descent at 0.19 m/s the hand dips 4-5 mm under its target before the settle lifts it back (the servos' lag and sag), against about 3.5 mm at phase 1's pace. From 4 mm over the walls' top the module's bottom edge reaches the lead-in unguarded (traced: 13 N on the chamfer during the dip). Starting the guarded descent higher (8 mm) helped on the tuning stream, but on the final 300 the fast set-down **lost 2 places** (both from drawer unloads: one leaning after its two retries, one standing on a wall's top that the tray camera called seated) and pushed the force tail up (p90 24 N, against 16 N).
2. **The speed-matched unload changes the place's start.** It grips the module about 0.7 mm lower in the hand than phase 1's (the in-hand belief's height error: 0.05 mm mean against 0.73 mm; the slow phase-1 grip lets the pads lift the module, v4_2_baselines.md section 8). Phase 1's place was, without anyone choosing it, tuned on a module that sat 0.7 mm higher: from 4 mm over the walls, the paced set-down after the fast unload stopped on a wall in 36 % of places and also lost 2 of 300. Giving the margin back (6 mm) and going down at 20 mm/s restores phase 1's numbers (8.8 % stops, 9.6 / 14.3 / 20.0 N) at 6.85 s.
3. So the **set-down stays at phase 1's pace** (the descent to the guarded descent's start and a retry's reach, `place_set_down=False`), and everything else in the place is speed-matched: the swing to the pocket, the guarded descent (20 mm/s from 6 mm), the check's rise, the rise to the carry height and the move back.

### 2.4 The presentation (40 presentations from the same hand-overs)

| Share; stop | Label seen | Time (to the image) | Capture wait | Hand speed at the image |
|---|---|---|---|---|
| phase 1 (0.2 s stop) | 40/40 | 6.65 s | 0 | 3.4 mm/s |
| 0.6; 4 steps | 40/40 | 7.00 s | 0 | 15.0 mm/s |
| 0.8; 2 steps | 40/40 | 5.65 s | 0.10 s | 20.0 mm/s |
| **0.95; no stop (chosen)** | **40/40** | **5.10 s** | **0.25 s** | **13.5 mm/s** |

The capture limit (0.02 m/s) does the stopping: the cell waits until the hand is slower, which takes 0.25 s after the fast swing. At 13.5 mm/s the label moves 0.25 mm in a 1/60 s exposure. The time is the same in every presentation: the rail drive to the vision stop (unchanged, at the rail's limit) and the swing dominate.

## 3. The speed-matched baselines (final)

The fair baselines' own streams (v4_2_baselines.md section 2): the unload-and-place chain [20261210, i, k], i = 0..299; the pick [20261211, i, k], i = 0..199; the same conditions (realistic sensing, the stiffer grasp at torque scale 5, the compliant camera-aimed unload, real 1 mm pockets with a 1.5 mm lead-in, the fair place (a)+(b) with the tray camera's check), **with the proposed speed limits on** (the scripts' profiles and the governor). Each episode also ran with the phase-1 scripts under the same limits (paired).

### 3.1 The place (300)

*(Measured 2026-11-29 with phase 1's camera check. Re-measured 2026-11-30 with the height-aware check, section 9: **299/300**, the rest unchanged.)*

Each module unloaded (by each setting's own unload) from its tester and carried to the PASS tray, pocket i mod 8:

| 300 places | Phase-1 scripts, limits on | **Speed-matched (chosen)** |
|---|---|---|
| **Seated** (after 1 s, by the physical rule) | 300/300 = 100 % (98.7-100) | **298/300 = 99.3 % (97.6-99.8)** |
| Paired against phase 1 | | 0 gained, 2 lost (exact McNemar p = 0.5) |
| Left leaning or standing on a wall (jammed) | 0 | 2 (both modules unloaded from the drawer) |
| Retries used: none / one / two | 297 / 3 / 0 | 297 / 2 / 1 |
| False "seated" calls by the tray camera | 0 / 303 checks | 1 / 304 (0.3 %, 0.1-1.8): a module standing upright on a wall's top, 4.9 mm off |
| Descents stopped on a wall | 43 = 14.3 % (10.8-18.8) | 37 = 12.3 % (9.1-16.5) |
| **Tray force** (2 ms), median / p90 / max | 10.2 / 15.8 / 54.7 N | **10.0 / 15.5 / 53.6 N** |
| ... over 30 N; over 50 N | 3 (1.0 %); 1 (0.3 %) | 3 (1.0 %); 1 (0.3 %) (each max during a retry) |
| **Time** from the tray's rail stop, median / p90 / max | 7.85 / 8.25 / 13.95 s | **6.85 / 6.97 / 17.15 s** |
| Paired time difference, median (p10-p90) | | −1.15 s (−1.25 to −0.95) |

**Where the 2 lost places come from: the hand-over, not the place.** Both were drawer modules (one left leaning after two retries; one standing upright on a wall's top, which the tray camera, judging the lean and the top's position only, called seated). The same 300 places run by the speed-matched place **from phase 1's unloads** (`chain_final_unload_today.json`, paired): **300/300 seated (98.7-100 %)**, 0 lost, 9 descents stopped (3.0 %), tray force 9.9 / 12.7 / 38.5 N, 6.80 / 6.85 / 11.35 s, 6 single retries, 0 false calls. So the speed-matched place itself keeps phase 1's reliability; what changes is the module it receives. The speed-matched unload grips the module about 0.7 mm lower in the hand (section 2.3), and at the drawer, where the hand stands tilted 0.77° (the arm's sag in that posture), the place then meets a wall more often (stops 17 % of drawer places against 10 % elsewhere). The loss is 2 of 300 and not significant (p = 0.5); it is reported, not hidden. A fix would be the unload's, not the place's (e.g. phase 1's slow final approach to the grip, which lets the pads lift the module); it was not tried here.

### 3.2 The unload (300)

| 300 unloads | Phase-1 scripts, limits on | **Speed-matched** |
|---|---|---|
| Out and held | 300/300 (98.7-100 %) | **300/300 (98.7-100 %)** |
| Jammed; cocked > 2° in the nest; in the hand | 0; 0; 0 (each 0-1.3 %) | **0; 0; 0** (each 0-1.3 %) |
| Nest force (2 ms), whole unload, median / p90 / max | 9.2 / 18.0 / 32.1 N | **9.0 / 19.3 / 32.0 N** |
| ... the pull alone (once held) | 5.6 / 10.3 / 14.2 N | 6.1 / 10.4 / 13.8 N |
| ... over 30 N; over 50 N | 7 (2.3 %, 1.1-4.7); 0 | 7 (2.3 %, 1.1-4.7); 0 (0-1.3 %) |
| Tilt in the hand after 1 s, median / max | 0.29 / 1.04° | 0.28 / 0.92° |
| **Time**, median / p90 / max | 7.70 / 10.00 / 10.10 s | **5.80 / 7.60 / 7.60 s** |
| ... lid / drawer / pneumatic (median) | 7.70 / 9.90 / 7.70 s | 5.70 / 7.50 / 5.65 s |
| Paired time difference, median (p10-p90) | | −2.15 s (−2.45 to −1.90) |
| Control steps the governor slowed, per unload | 1 | 14-16 (below) |

The governor slows 14-16 control steps of each speed-matched unload: the rise after the pull starts from the measured hand, a few millimetres off the command (the servos' sag; phase 1's own behaviour), a jump the governor spreads out, then catches up with a profile already near the limit. Its time is in the numbers. Phase 1's own unload under the limits reproduces the fair baselines' unload exactly (9.2 / 18.0 / 32.1 N, 7.70 s; no jams in 300).

### 3.3 The pick (200) and the insertion from its grasps (100)

In the pick env (the cell's `pick_for` from the env's start, judged by the env; v4_2_pick_env.md section 4), the baselines' pick episodes [20261211, i, k], i = 0..199:

| 200 picks | Phase-1 pick, limits on | **Speed-matched** |
|---|---|---|
| Held, the right way round | 200/200 (98.1-100 %) | **200/200 (98.1-100 %)** |
| Offset in the hand, median / p90 / max | 0.59 / 1.42 / 2.00 mm | 0.59 / 1.41 / 2.06 mm |
| Tilt in the hand, median / max | 0.74 / 0.77° | 0.70 / 0.73° |
| Peak external force, median / p90 / max | 18.7 / 19.7 / 21.0 N | **10.5 / 10.8 / 11.0 N** |
| **Time**, median / p90 / max | 9.50 / 9.60 / 9.70 s | **6.80 / 6.90 / 7.00 s** |
| Paired time difference, median (p10-p90) | | −2.7 s (−2.7 to −2.6) |

The insertion from the speed-matched picks' grasps (the first 100; the pick's own InsertionEnv episode, `NOISE_SEED + i`; `evaluation/cell_pick.Downstream`), paired with the baselines' insertions from phase 1's camera picks (`results/v4/v42_baselines/insert_*.json`):

| 100 paired | From phase 1's camera picks | **From the speed-matched picks** | Discordant |
|---|---|---|---|
| Frozen search | 84/100 (75.6-89.9 %) | **83/100 (74.5-89.1 %)** | 2 gained, 3 lost (p = 1.0) |
| Learned insertion (seed 0) | 99/100 (94.6-99.8 %) | **98/100 (93.0-99.4 %)** | 0 gained, 1 lost (p = 1.0) |
| Time of the successes (median): search; learned | 11.3; 6.5 s | 11.25; 6.65 s | |
| Peak force (median / max): search; learned | | 14.3 / 25.4; 19.4 / 29.5 N | |

The speed-matched pick leaves the module where phase 1's did (offset 0.59 mm median either way), and the insertion is not measurably worse from its grasps.

### 3.4 The presentation (100)

The first 100 hand-overs of the final chain (each setting from its own unload), in the dressed test cell's hand at the tester's stop; `TestCellController.present` with realistic sensing, then the capture limit's wait, then the cell's image:

| 100 presentations | Phase 1, limits on | **Speed-matched** |
|---|---|---|
| Label seen (noisy image, the cell's rule) | 100/100 (96.3-100 %) | **100/100 (96.3-100 %)** |
| Label seen in a clean image; front under a finger | 100/100; 0 | 100/100; 0 |
| **Time** from the tester's stop to the image | 6.65 s (every one) | **5.10 s** (every one: 4.85 s to the stop, 0.25 s waiting for the capture limit) |
| Hand speed at the image; the label's | 3.4; 3.7-3.8 mm/s | 13.5; 14.6-14.8 mm/s (limit 20) |

### 3.5 The env-side scripted actors reproduce the cell

- **The pick** (the same 200 episodes as 3.3): the env's speed-matched `ScriptedPickPolicy`, through the env's step loop, against the cell's speed-matched `pick_for` from the same start: 200/200 both; the grasp within 0.009 / 0.011 / 0.075 mm (median / p90 / max) of the cell's; 6.95 s against 6.80 s (0.15 s slower in every pick: the env's action layer caps the hand at 10 mm per step above the reach zone, where the cell's pick may go faster). Phase 1's policy was 0.1 s *faster* than phase 1's `pick_for` (its wrist turn timed differently); offset, tilt and force agree as before (0.59 mm, 0.71°, 10.5 N).
- **The place** (`probes/pe_env_script.py --fast --nominal`: the place env's 104 episodes of v4_2_place_env.md section 3, every PASS and REWORK pocket and the bin, partly filled trays): **104/104 successes; the env's judgement equals the cell's in all 104**; 6.05 / 6.05 / 6.70 s from the aim (phase 1 there: 7.30 / 7.30 / 9.55 s), the bin 3.1 s (3.9 s); tray force 9.2 / 12.3 / 17.6 N (phase 1: 9.8 / 13.6 / 23.9 N); no retries, 3 guarded stops. The cell's place times above count from the tray's rail stop, the aim's swing included (0.8 s).
- The equivalence tests (`tests/test_cell_actors.py`, the pick's and the place's actor through its live env = the env's own episode) pass with the defaults; the speed-matched option is a config field of the same envs.

## 4. Shortest visit first, in physics

The fully fair scripted cell (`probes/fs_shift.py`): the planned lid (TA), drawer (TB) and pneumatic (TC) testers with 45 s tests, the feel_v2 door, the frozen search insertion, the compliant unload, realistic sensing, real 1 mm pockets with the fair place (the tray camera's check), the stiffer grasp, the proposed speed limits and the speed-matched scripts (all at their chosen settings); the bare cell; 30 modules; dev seeds 1-3 (never 1001-1006). Longest waiting (v4.1's rule) first; svf's mean times (`visit_times`) were then **refitted from those three lw shifts** (`scheduling/timing.fit`: `shifts/timing_fair_lw.json`), and the same three seeds run with svf.

| Shift (30 modules) | lw: judged/h | svf: judged/h | Change | lw: shift length | svf | Lead time (median), lw → svf | Not tested (lw; svf) | Modules per tester, svf (A/B/C) |
|---|---|---|---|---|---|---|---|---|
| seed 1 | 45.3 | 56.7 | +25.2 % | 2144 s | 1905 s | 186 → 120 s | 3; 0 | 14 / 1 / 15 |
| seed 2 | 54.6 | 57.2 | +4.8 % | 1979 s | 1888 s | 187 → 121 s | 0; 0 | 14 / 1 / 15 |
| seed 3 | 51.5 | 53.6 | +4.1 % | 2028 s | 1949 s | 184 → 117 s | 1; 1 | 15 / 1 / 14 |
| **mean** | **50.5** | **55.8** | **+10.6 %** (+4.1 to +25.2; median +4.8 %) | | | **−66 s** every seed | | |

Every module that was tested was sorted correctly in both (sort_correct 26/27, 29/30, 29/29 lw; 29/30, 29/30, 29/29 svf, the misses being the camera's own false rejects), no operator intervened, no door failed.

**Against the model** (`scheduling/cell.py`, `probes/fs_sched_model.py`, 300 model shifts of 30 modules at v4.1's settings: 45 s tests, no false fails or retests):

| Model timing | lw judged/h | svf judged/h | svf gain (95 % CI) |
|---|---|---|---|
| v4.1's scripted cell (docs/v4_3_headroom.md; its +7.6 % was for 40-module shifts) | 47.8 | 51.3 | +7.3 % (7.1-7.4) |
| **refitted from this cell's three lw shifts** | **50.6** (physics: 50.5) | **53.4** (physics: 55.8) | **+5.6 % (5.5-5.8)** |

Reading it:
- **Seeds 2 and 3 agree with the refitted model** (+4.8 %, +4.1 % against +5.6 %). Seed 1's +25 % is mostly not the scheduler: its lw shift lost 3 modules to insertion failures (each a not-judged module and a trip to the REWORK tray), its svf shift none. Which modules fail to seat depends on which tester and nest they meet, so the two schedules do not share those draws (the model draws them per module, the physics cannot). Three shifts per rule cannot separate that from the rule; the median, +4.8 %, is the fairer single number.
- **What svf does here:** in the fair cell the drawer's visit is the costliest (its load phase, search insertion with retries, 22 s on average, against 11 s at the lid), so svf alternates between the lid and the pneumatic tester and leaves the drawer almost idle (1 module per shift). The robot is the bottleneck (tester utilisation 19-24 %), so idling a tester costs nothing; with v4.3's long tests (60-240 s) the testers become the bottleneck and this would change (docs/v4_3_headroom.md section 5).
- **Lead time falls** by 66 s (186 → 119 s median, −36 %) on every seed: fewer modules wait in the slow drawer, and the two testers in use turn over quickly. The headroom model expected svf to cost lead time at the starved tester; here the starved tester simply receives no modules.
- The model validates on lw (50.6 against 50.5 /h) and under-predicts svf by about 2 /h on seeds 2-3 (53.4 against 55.4 on their mean): its visit times for the drawer and the lid are means over the lw shifts, where every tester got 10 modules.

## 5. How much each script sped up

| Script | Phase 1 under the limits | Speed-matched | Saved | Where it comes from |
|---|---|---|---|---|
| Pick | 9.50 s | 6.80 s | **2.7 s (28 %)** | the descent and lift at 0.19 m/s, the wrist turns at up to 1.52 rad/s with 7 rad/s² |
| Unload | 7.70 s (drawer 9.90) | 5.80 s (7.50) | **2.15 s (28 %)** | the approach, descent and the rise after the pull; the pull itself unchanged |
| Place | 7.85 s | 6.85 s | **1.0 s (13 %)** | the swing, the faster guarded descent, the check's rise, the rise to the carry height; the set-down at phase 1's pace |
| Presentation | 6.65 s | 5.10 s | **1.55 s (23 %)** | the swing and wrist turn; no fixed stop (the capture limit's wait instead) |

## 6. The defaults reproduce main bit for bit; tests

- `tests/test_fast_scripts.py`, the defaults: fingerprints of three runs as main ran them before this work (9566a40; scratch `fs_golden.py`, the same code): a 2-module shift of the phase-1 fair cell with every phase-1 option on and the speed limits on (records, events, door moves, activities, timeline, final state), the pick env's scripted pick and the cell's `pick_for`, the place env's fair script on a PASS pocket, a REWORK pocket and the bin. **All three identical** on this branch with the new options off. `tests/test_cell_actors.py` keeps v4.1's own golden shifts (the scripted and the learned cell).
- Each option does what it says (`tests/test_fast_scripts.py`): the switch needs the speed limits; the fastest profile keeps the limits (the reach zone as the governor reads it, the acceleration, the joints) and is faster than the cosine at the limit; moves are speed-matched only inside one of the four jobs and never in a paced set-down; the speed-matched unload clears the nest under 50 N sooner, its pull at its own speed; the place env's speed-matched script seats a module sooner; the pick env's speed-matched scripted policy reproduces the cell's speed-matched `pick_for` (within 0.1 mm and 0.5 s) and both beat phase 1's by more than 2 s; the speed-matched presentation's image is taken under the capture limit, sooner; svf is checked, needs the cell's times, and chooses the argmin of the visit times (C first at a shift's start, where longest waiting takes A).
- `uv run ruff check .` passes. `tests/test_fast_scripts.py` (14 tests), `tests/test_cell_actors.py`, `tests/test_v42_baselines.py`, `tests/test_cell_pick.py`, `tests/test_cell_place.py`, `tests/test_tray_pockets.py`, `tests/test_extraction.py` and `tests/test_scheduling.py`: all pass (one test of mine had a stale assertion on the first run and was fixed; 2 skipped: the unload's and the presentation's equivalence cases, until their envs exist).

## 7. What is left for each learned skill to win

Against the speed-matched scripts, at the same limits (decision 6's targets: as reliable, and faster or gentler; ties are ties):

| Skill | Reliability room | Time to beat (median) | Force to beat |
|---|---|---|---|
| **Pick** | none (200/200; insertion downstream 98 % learned, 83 % search, no change) | **6.8 s** in the cell (6.95 s for the env's own scripted policy, whose action layer caps the hand at 10 mm per step) | external force 10.5 N median, 11 N max (was 18.7 N: the speed-matched pick is already gentler) |
| **Unload** | none (0 jams in 300) | **5.8 s** (lid and pneumatic 5.7 s, drawer 7.5 s) | the pull about 6 N median, 14 N max; the grip 32 N max (a misaimed camera grip, before the pull) |
| **Place** | the script seats 299/300 (98.1-99.9 %) with the height-aware check: 1 lost against phase 1 under the limits (p = 1.0; a drawer module left leaning after two retries); a learned place must seat at least as reliably | **6.85 s** from the tray's stop | tray force 10.0 N median, 15.5 N p90, 53.6 N max (during a retry); a set-down that does not stop on a wall (the script stops in 12 % of places) |
| **Presentation** | none (100/100) | **5.1 s**, of which the rail drive is the cell's; the swing and the capture wait are the skill's | (the capture speed limit, 20 mm/s) |

Practically: the scripts' time is now mostly what any actor must do under the same limits (the rail, the grips, the reach-zone speed, the capture limit), so a learned skill's remaining time room is in **choices** (paths that start the next move before the last one ends, a set-down that does not need a slow approach because it does not dip, fewer guarded stops), not in moving faster. The place's set-down is where the script is still at its own pace, because going faster cost it reliability: a learned place that sets down fast and still seats every module would be a real win there.

## 8. Caveats

- **The trapezoidal profiles have no jerk limit** (the governor and the limits bound speed and acceleration only, as the plan's limits do). A real controller would round the corners; a 3-step smoothing cost time and changed nothing measurable here.
- **The arrival rule** (wait until the hand moves under 1 cm/s before the final correction) is part of the speed-matched scripts. Phase 1's slow moves did not need it.
- **The speed-matched unload holds the module 0.7 mm lower** than phase 1's (closer to where the grasp aimed). The place's guarded descent starts 2 mm higher to give phase 1's margin back. Anything else tuned on phase 1's 0.7 mm (none found) would see the same shift.
- **The tray camera's height blind spot (fixed 2026-11-30, section 9).** Phase 1's camera check judged the lean and the top's position, not the height, and called a module standing upright on a wall's top seated: once with the fast set-down and once (episode 152) with the chosen paced set-down in the 300 of section 3.1. With the height reading it is caught and retried.
- The tuning streams are small (60-80 per setting); the final 300 is what counts, and one place setting (the fast set-down from 8 mm) that looked best on 60 failed on 300. The choice in section 2.3 was then re-tuned on 80 and re-measured on the 300.
- The pick env's action layer caps the hand at 10 mm per step per axis; the cell's speed-matched pick goes a little faster above the reach zone (0.15 s per pick). A learned pick has the env's cap.
- The phase-1 scripts under the limits are compared here, not phase 1's numbers without limits (v4_2_baselines.md), though they agree: the limits slowed phase 1's scripts by under 0.1 s per job.

## 9. 2026-11-30: the seat check's height reading, and the unload's slow final approach (tried once)

*Branch `v42-seatcheck` (from main `11b209a`). Both approved by the user as follow-ups. No training, no evaluation set: the tuning stream [20261240, i, k] and the baselines' chain [20261210, i, k] as before.*

### 9.1 The tray camera reads the module's height

**The blind spot.** Phase 1's camera check (decision 6) judges a released module by its lean (the side face that shows) and where its top face is. A module standing **upright on a wall's top** shows no side face and its top lies within the 10 mm position limit, so it was called seated (1 of 304 checks in section 3.1, episode 152: 4.9 mm off the pocket's centre, its bottom 7.5 mm up). The physical rule caught it as a failure; the script, trusting its camera, never retried it.

**The fix** (`control/tray_place.py`): the tray camera also reads the top face's **height** (`TrayCamera.height`: a depth reading, as a laser height gauge or a structured-light 3-D camera over the tray gives it). The check calls a module seated only if its top is seen at most `seat_raise` over where a module standing on the pocket's floor has it (`TrayPlaceConfig.seat_height`, on by default; `seen_raise`, `tray_camera`).

| Parameter | Value | Why |
|---|---|---|
| Height noise | σ 0.5 mm, clipped at 1.5 mm | 3-D cameras at about 0.5 m resolve depth to 0.1-1 mm, and laser gauges to well under 0.1 mm; 0.5 mm is a middling 3-D camera. It is drawn after the position and lean, from the same stream (the cell's `sense_rng`; the env's stream). |
| Limit `seat_raise` | 2.5 mm over a seated module's top | A seated module stands on the floor: its top sits within about 0.1 mm of nominal, so with the 1.5 mm clip it is always read under 1.6 mm, at least 0.9 mm inside the limit. A module on a wall's top is 7.5 mm up, and one on the 1.5 mm lead-in 6-7.5 mm up; with the clip it is always read at least 4.5 mm up, 2 mm over the limit. A leaning module (top about 2.7-3.8 mm up in the 300) is caught by its lean anyway. The physical rule's own tolerance is 1 mm on the floor; a module held between 1 and 2.5 mm up is caught by the physical rule but not by the height (none seen). |

The retry needs nothing new: a module seen upright but raised is "near" its pocket, and the retry sets it down back towards the pocket's centre (`seat_seen`'s lean for an upright module that is off).

**Everywhere a place is judged, the physical rule is kept beside the camera's call:**
- **The place env** (`environments/cell_place.py`): `outcome()` now reports `camera` (`camera_call()`: the same check with the same limits, read without noise, so the judgement does not depend on one noisy draw) beside `seated` (the physical rule). **Success needs both.** A physically seated module always passes the noise-free camera call, so the check never binds there today; it means no future place, learned or scripted, can pass on what the camera does not see, nor on what the simulator's rule alone lets through. The reward's seat term stays on the physical rule.
- **The cell** (`TestCellController.tray_place`): each place's record keeps the camera's calls (`seen`, now with `raised_mm`) and `sort` adds the physical judgement (`ok`).
- **The probes** (`pe_seat_check.place`, used by `fs_chain.py`): every check is logged with the truth beside it, now including the true raise, so false "seated" calls and needless retries are counted.

**Off for phase 1 only by option:** `TrayPlaceConfig(seat_height=False)` gives phase 1's check exactly (no height draw). v4.1 never used the camera check. The tests (`tests/test_fast_scripts.py`) check main's fingerprints of the phase-1 fair cell and the place env's script with `seat_height=False`, and v4.1's own fingerprints (`tests/test_cell_actors.py`) unchanged.

### 9.2 The unload's slow final approach (tried once, not kept)

`FastScripts.unload_approach`: the unload's last stretch down to the grip at phase 1's own pace, the rest speed-matched. One tuning, 10 mm against 20 mm, on the tuning stream (60 chains, every setting from the same seated start, with the height-aware check):

| 60 chains | Unload: out; time (median; drawer) | Belief height error (median) | Nest force (median / p90 / max) | Place: seated; stops; force (median / p90 / max); time |
|---|---|---|---|---|
| phase 1 | 60/60; 7.70; 9.90 s | 0.72 mm | 9.2 / 19.0 / 31.2 N | 60/60; 11.7 %; 9.4 / 12.3 / 18.6 N; 7.85 s |
| speed-matched (approach 0) | 60/60; 5.78; 7.50 s | 0.05 mm | 9.2 / 20.2 / 31.0 N | 60/60; 8.3 %; 9.8 / 14.3 / 20.0 N; 6.85 s |
| **approach 10 mm** | 60/60; 6.18; 7.90 s | 0.47 mm | 8.6 / 15.1 / 31.9 N | 60/60; 1.7 %; 9.5 / 12.1 / 14.4 N; 6.75 s |
| approach 20 mm | 60/60; 6.18; 7.90 s | 0.49 mm | 8.9 / 15.3 / 31.7 N | 60/60; 1.7 %; 8.4 / 11.3 / 14.9 N; 6.78 s |

10 mm gave back most of phase 1's grip height (0.47 against 0.72 mm), at 0.4 s per unload, and the place stopped on a wall far less often. It was measured on the 300 (`seatcheck/chain_u10_{0,150}.json`):

| 300 chains, approach 10 mm | |
|---|---|
| **Unload out and held** | **298/300 = 99.3 % (97.6-99.8)**: 2 grips not engaged (a lid and a pneumatic module, both cleanly unloaded by phase 1's and by the speed-matched unload) |
| Unload time; nest force | 6.20 / 8.00 / 8.00 s; 8.6 / 15.7 / 31.6 N |
| Place (from the 298) | 298/298 seated, 6 single retries, 4.4 % stopped on a wall, 9.6 / 12.9 / 41.2 N, 6.80 / 6.85 / 11.60 s |

It moved the loss from the place to the unload's grip (2 failed grips instead of 1-2 lost places), so by the rule set for it (keep it only if it restores 300/300 at a small cost) **it was not kept**: `unload_approach` stays 0 (the option remains, off). In the cell a failed grip is retried once (`regrip`), so these would likely be recovered there, but at a cost the probe does not show; no further variant was tried.

### 9.3 The re-measured baselines (the speed-matched scripts as chosen, the height-aware check)

The same 300 chains as section 3.1 ([20261210, i, k]), phase 1 alongside, both with the height-aware check:

| 300 | Phase-1 scripts, limits on | **Speed-matched** |
|---|---|---|
| **Unload**: out, 0 jams, 0 cocked | 300/300 (98.7-100 %) | **300/300 (98.7-100 %)** |
| ... time (median / p90 / max); nest force (median / p90 / max) | 7.70 / 10.00 / 10.10 s; 9.2 / 18.0 / 32.1 N | **5.80 / 7.60 / 7.60 s; 9.0 / 19.3 / 32.0 N** |
| **Place: seated** | **300/300 (98.7-100 %)** | **299/300 = 99.7 % (98.1-99.9)**; paired: 0 gained, 1 lost (p = 1.0) |
| ... left out | 0 | 1 (episode 187, drawer: leaning after two retries) |
| ... retries none / one / two | 297 / 3 / 0 | 296 / 3 / 1 |
| ... **false "seated" calls; needless retries** | 0 / 303; 0 / 300 | **0 / 305 (0-1.2 %); 0 / 300 (0-1.3 %)** |
| ... the wall-top module (episode 152) | - | **seen 7.5 mm up, retried, seated** (it was the false call of section 3.1) |
| ... descents stopped on a wall | 43 = 14.3 % | 37 = 12.3 % |
| ... tray force (median / p90 / max); over 50 N | 10.2 / 15.8 / 54.7 N; 1 (0.3 %) | 10.0 / 15.5 / 53.6 N; 1 (0.3 %), both during a retry |
| ... time (median / p90 / max) | 7.85 / 8.25 / 13.95 s | **6.85 / 6.97 / 17.15 s** (paired −1.15 s) |

Phase 1's numbers are unchanged by the height reading (its 3 retried modules were leaning; the check called nothing differently). The presentation from the re-measured hand-overs: 100/100 labels seen, 5.10 s, as before (`seatcheck/present.json`). The place env's speed-matched script with the height-aware check and the new success rule (`seatcheck/env_place_fast.json`): 104/104, the env and the cell agree in all 104, 6.05 s, 9.2 / 12.3 / 17.6 N, the same as section 3.5. The pick, the insertion and the svf shifts do not involve the seat check and stand as measured.

**What needs the user's decision:** nothing blocks. The place's 1 of 300 is reported as a tie (not significant). Two choices remain open: (a) accept the speed-matched unload's lower grip and its 1-in-300 effect on the place; or (b) give the unload's grip phase 1's slow approach anyway and accept 2 failed first grips in 300 (which the cell's regrip would retry).

## Files

- Code: `src/polypanda/control/fast_scripts.py` (new: FastScripts, profile), `control/speed_limit.py` (`fastest_fractions`), `control/scripted_cell.py` (`fast`, `moving`, `paced`, `arrive`, the fast branches of `move_joints`, `vertical`, `line`), `control/scripted_tending.py` and `control/test_cell.py` (the jobs' scopes; `fast_scripts`, `scheduler`, `visit_times`, `choose_svf`, `visit_time`, `needs_robot`, `where`, `wait_at`), `control/tray_place.py` (`fast_place_config`, the paced set-down, the arrival), `environments/cell_pick.py`, `environments/cell_place.py` (`fast_scripts`), `evaluation/cell_place.py` (the bin drop's scope), `evaluation/test_cell.py` (`run_shift`'s options).
- Scripts and probes: `scripts/evaluate_cell_pick.py` (`--fast`, `--seed`), `probes/fs_common.py` (the settings tried), `fs_chain.py`, `fs_present.py`, `fs_shift.py`, `fs_sched_model.py`, `fs_shift_report.py`, `fs_analyze.py`, `probes/pe_env_script.py` (`--fast`).
- Tests: `tests/test_fast_scripts.py`.
- Results: `results/v4/v42_fair_baselines/`: `picks_today.json`, `picks_fast.json`, `insert_{search,policy}_fast.json`, `chain_{0,150}.json` (phase 1 and the fast set-down), `chain_paced4mm_{0,150}.json`, `chain_final_{0,150}.json` (the chosen settings), `chain_final_unload_today.json` (the chosen place from phase 1's unloads), `chain_summary.json`, `present.json`, `present_summary.json`, `env_place_fast.json`, `tuning/` (every tuning run; each file names its settings: `tune_chain.json` phase 1, A, B, C; `tune_chain2` D, E; `tune_chain3` F, H; `tune_chain4` phase 1, D, F from phase 1's unloads; `tune_chain5` J, K and `tune_chain6` L, M, both from phase 1's unloads; `tune_chain7` the fast set-down from 8 mm; `tune_chain8` the paced set-down from 4, 5 (P5) and 6 mm (P6, chosen) and the fast one from 10 mm; `tune_chain9` (2026-11-30) phase 1, the chosen settings and the unload's slow approach of 10 (U10) and 20 mm (U20), with the height-aware check; `pick/`; `tune_present.json`), `seatcheck/` (2026-11-30, section 9: `chain_{0,150}.json` the chosen settings, `chain_u10_{0,150}.json` phase 1 and the 10 mm approach, `chain_summary.json`, `present.json`, `env_place_fast.json`), `shifts/` (the physics shifts, the refitted times, the model's predictions, `summary.json`).
- Re-run: `uv run python scripts/evaluate_cell_pick.py reproduce --n 200 --fast chosen --out <json>` (and without `--fast`), then `downstream --picks <json> --pick cell --who search|policy --k 100 --pair results/v4/v42_baselines/insert_<who>.json --out <json>`; `MUJOCO_GL=egl uv run python probes/fs_chain.py --seed 20261210 --start 0 --n 150 --settings today chosen --state --out <json>` (and `--start 150`); `probes/fs_present.py --chain <chain json> --n 100 --settings today chosen --out <json>`; `probes/pe_env_script.py --fast --nominal --n 104 --out <json>`; `probes/fs_shift.py --seed S --scheduler lw|svf [--visit-times <timing json>] --out <json>`; `probes/fs_sched_model.py --fit <lw shift jsons> --save <timing json>`; `probes/fs_shift_report.py <dir>`; `probes/fs_analyze.py chain|present|pick <jsons>`.
