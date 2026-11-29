# v4.2 feasibility probes: extraction, pick, place and presentation under camera sensing

*Measured 2026-11-28 on branch `v42-probes` (from main `0ab5519`; the probe scripts are in `probes/`). Raw results: `results/v4/v42_probes/*.json`. Nothing on main was changed. No training and no evaluation sets were used. Episodes come from the probes' own streams (seeds 20261201 and 20261202). Rates are given with Wilson 95 % intervals.*

**Camera estimate** everywhere: the insertion's camera belief (position σ 0.8 mm per horizontal axis, clipped at 3 mm radially; yaw σ 0.5°, clipped at 2°), added to the true pose. **Episodes** come from InsertionEnv's distribution: tester A (lid), B (drawer) or C (pneumatic); the tester moved ±1.5 cm and turned ±10°; nest clearance 0.25–0.5 mm; chamfer 0.5–1 mm. **Nest force** is the InsertionEnv measure (the largest module–tester or module–nest-floor contact force), checked every 2 ms physics step. The cell's own 50 ms sample is given beside it.

## 0. The short version

| Job | What the script does under camera sensing | Headroom for RL? |
|---|---|---|
| **Extraction** | Today's straight pull **jams even with the exact pose**: the module cocks about 8° in the nest, the weld stretches 10 mm, the nest force passes 30 N in 40–48 % of pulls and 50 N in 3–4 %. The camera error adds almost nothing. **A simple scripted compliant pull removes all of it** (0 jams, no pull above 9.1 N, never over 1.1° in the nest). | **Little, against a fair baseline.** The problem is real but a hand-written compliant pull fixes it, so the compliant pull must be the baseline. What remains is time (and the drawer, below). |
| **Pick off the conveyor** | 200/200 picks held, with no knock-overs and no wrong key faces. But the module now sits **0.6 mm (median), 1.2 mm (p90), 2.3 mm (max)** off along the finger pads, against ±0.03 mm today. In the insertion that follows, the search script drops from 54/60 to 49/60 and the learned policy from 59/60 to 57/60 (paired). | **Not in the pick itself.** The knock-on effect on the insertion is real but small at this sample size. |
| **Place into the tray** | **Today's place lands every module turned by the pocket's bearing from the robot's base (median 8.2°, up to 14°).** With real walls, 75 % would miss even at 2 mm per side. That is a script bug that a one-line yaw fix removes. With the fix and camera sensing: misses of **59 % at 1 mm, 22 % at 2 mm and 2.7 % at 3 mm** per side. | **Yes, if the pockets are tight (1–2 mm) and get real walls.** It is the same physics as the v4.1 insertion (straight down into a tight pocket). |
| **Presentation** | 100/100 labels seen, under both the true and the believed in-hand pose. The label stays seen with the belief wrong by 40° of yaw, the module 12 mm off along the pads, or 15 mm lower in the hand. At the capture the module moves at **3.7 mm/s** (0.02 mm of blur in a 5 ms exposure); the peak during the swing is 0.56 m/s. | **None.** The script is robust by a wide margin. A learned version could only gain time, and only if the capture gets a speed limit. |

## 1. Extraction (probes/pr_extract.py)

**Set-up.** InsertionEnv's `_lower` seats the held module 0.5 mm over the floor, on the true axis with its key in the slot. Then the grasp assist lets go, the fingers open, and the hand rises to the carry height. The module is moved within the clearance (uniform ±0.8 c on each axis) and left to settle; the arm goes to the carry posture facing the tester. All 150/150 starts were seated, with 0.25 N of resting force. Then comes the unload: `ScriptedTending.unload`'s own moves (the plain pick at a lid or pneumatic tester, the fingers across the drawer at B), aimed at the true or the camera-estimated pose. Three pulls were tried:
- **script**: the cell's vertical move up, which corrects nothing on the way up;
- **script_cl**: the same, but closed loop on the hand's xy (as the downward move is) for the first 3 cm;
- **compliant**: first the grasp's preload is let go (the hand commanded at its rest target for 4 steps). Then the hand rises at 30 mm/s, floating across the axis at its rest target and backing off along the horizontal contact force (0.05 mm/N). The yaw backs off the twist, and the rise holds while the contacts pull down with 15 N or more. Once the bottom is 5 mm over the rim, the cell's vertical move takes over.

The same 150 episodes were run in every variant (51 A, 53 B, 46 C).

| 150 episodes each | truth / script (today) | camera / script | truth / script_cl | camera / script_cl | truth / compliant | camera / compliant |
|---|---|---|---|---|---|---|
| Grasped, out of the nest and held | 150 | 150 | 150 | 150 | 150 | 150 |
| **Jammed** (weld stretched > 2 mm while still in the nest) | **93.3 %** (88.2–96.3) | **94.7 %** (89.8–97.3) | 57.3 % (49.3–65.0) | 61.3 % (53.3–68.8) | **0 %** (0–2.5) | **0 %** (0–2.5) |
| **Cocked > 2° in the nest** on the way out | **100 %** (97.5–100) | **100 %** | 100 % | 100 % | **0 %** (0–2.5) | **0 %** |
| Nest force > 30 N | 40.0 % (32.5–48.0) | 48.0 % (40.2–55.9) | 0 % | 2.0 % (0.7–5.7) | 0 % | 0 % |
| **Nest force > 50 N** (2 ms) | **3.3 %** (1.4–7.6) | **4.0 %** (1.8–8.5) | 0 % | 0 % | 0 % | 0 % |
| … at the cell's 50 ms sample | 0 % | 0 % | 0 % | 0 % | 0 % | 0 % |
| Peak force at the grip, median / p90 / max (N) | 0.2 / 1.0 / 2.0 | 6.8 / 14.8 / 28.9 | 0.2 / 1.0 / 2.0 | 6.8 / 14.8 / 28.9 | 0.2 / 1.0 / 2.0 | 6.8 / 14.8 / 28.9 |
| Peak force in the pull, median / p90 / max (N) | 28.6 / 41.9 / 54.9 | 29.5 / 42.6 / 60.2 | 18.5 / 23.4 / 29.7 | 20.2 / 26.0 / 34.0 | 2.6 / 6.4 / 7.8 | 6.3 / 8.4 / 9.1 |
| Tilt in the nest, median / max (°) | 7.6 / 9.6 | 7.7 / 10.3 | 5.0 / 7.8 | 4.8 / 8.8 | 0.7 / 0.8 | 0.7 / 1.1 |
| Cocked > 2° in the hand at the end | 39.3 % | 41.3 % | 36.0 % | 36.0 % | 35.3 % (all B) | 35.3 % (all B) |
| **Clean** (out, ≤ 50 N, never > 2°) | **0 %** (0–2.5) | **0 %** | 0 % | 0 % | 64.7 %: **A, C 97/97, B 0/53** | 64.7 %: **A, C 97/97, B 0/53** |
| Unload time, median (s) | 6.95 | 6.95 | 7.00 | 7.00 | 7.70 | 7.70 |
| Module's place in the hand unknown to the cell, median / p90 / max (mm) | 0.1 / 0.2 / 0.2 | 0.7 / 1.6 / 2.6 | 0.1 / 0.2 / 0.2 | 0.7 / 1.6 / 2.6 | 0.1 / 0.2 / 0.2 | 0.7 / 1.6 / 2.6 |

**What happens in today's pull** (traced step by step: `probes/pr_trace_pull.py`):
- After the grip there is already a 14–22 N sideways force between the module and a nest wall. The cell's downward move stops once it is within 1 mm, so one finger lands first and presses the module against the wall within its 0.25–0.5 mm of clearance.
- On the way up the hand also drifts sideways by about 5 mm in the first 15 mm of the rise, because the servos' sag changes with the posture and the upward move does not correct it.
- The module drags along the wall and cocks to about 8°. The weld stretches 8–16 mm while the nest holds the module back, and then the module pops out in one 50 ms step: its bottom jumps from 7.6 mm below the rim to 8.9 mm above it.
- Correcting the hand's xy on the way up (script_cl) halves the force but still cocks every module. Only letting go of the preload and following the contact force (compliant) clears every module cleanly.

**The drawer (B) leaves the module cocked in the hand** by about 2.7° (compliant) or 5.7° (script), re-measured after 1 s with the hand level (`probes/pr_drawer_tilt.py`). It happens after the module has left the nest (its tilt inside the nest stays at 0.2° in the compliant pull), so it is a grasp or weld effect of the across-the-drawer grasp, not a jam. This is consistent with v4.1's two modules that fell at the FAIL bin "picked cocked". I did not find the cause. *(Found on 2026-11-29, [v4_2_unload.md](v4_2_unload.md) section 3: the across-the-drawer grasp puts the fingers' closing axis tangential to the robot. During the cell's 0.1 m/s rise the module turns about that axis in the pads' plane, where only pad friction and the grasp-assist weld, which is weak in rotation, hold it. It happens on the bare bench too. A weld with 5x its rotational weight removes it; that is proposed for v4.2, not made.)*

**Does the cell see any of this?** Not today. At its 50 ms sample (module on the nest's bodies only) it never reads above 50 N, and the unload has no force watch.

**Is there something for RL to learn?** There is a real, measurable task: today's pull jams on nearly every module, and 3–4 % of pulls exceed the damage limit. But a 30-line scripted compliant pull already gets 150/150 out at ≤ 9.1 N, never over 1.1° in the nest, about 0.75 s slower. **So the fair scripted baseline is the compliant pull, and against it the only headroom is time (~0.75 s per unload) and the drawer's cocked grasp.** The camera error itself matters little here: the fingers' preload at the grip rises from 0.2 N to a median of 6.8 N (max 29 N), but the pull decides the outcome. If extraction is learned anyway, the measures are peak force and tilt, not success: success is 100 % for every variant.

## 2. Pick off the conveyor with the camera estimate (probes/pr_pick.py)

200 episodes (69 A, 67 B, 64 C). The module is on the belt with the cell's ±3 mm / ±5° placement noise. `pick_for`'s moves and `keyed_grasp` were aimed at the true pose and, from the same start, at the camera estimate (the rib's direction with the yaw error).

| | Truth (today) | Camera |
|---|---|---|
| Held (weld engaged, held at the carry posture) | 200/200 = 100 % (98.1–100) | **200/200 = 100 % (98.1–100)** |
| Knocked over (tilt > 10°) | 0 | 0 |
| Wrong key face (rib > 45° off the truth pick's, in the hand) | – | **0/200 (0–1.9 %)**; largest rib difference 0.3° |
| Module pushed on the belt by the closing fingers, median / p90 / max (mm) | 0.2 / 0.2 / 0.2 | 0.6 / 1.1 / 2.0 |
| **Module's place in the hand vs the truth pick**, median / p90 / max (mm) | (spread p90 0.012–0.014 mm per tester) | **0.6 / 1.2 / 2.3** |
| Rotation in the hand vs the truth pick | – | under 0.02°: the pads square it |

The offset is all along the finger pads (sd 0.76 mm). Across them the closing fingers centre the module (sd 0.000 mm), and vertically the sd is 0.03 mm. **This is 20–75 times the ±0.03 mm the learned insertion was trained on.**

**The insertion from these grasps** (the first 60 episodes, paired: same episode, nest, camera error and sensor-noise seed; only the grasp differs):

| 60 paired | From the truth pick's grasp | From the camera pick's grasp | Discordant pairs |
|---|---|---|---|
| Frozen search script | 54/60 = 90.0 % (79.9–95.3) | **49/60 = 81.7 % (70.1–89.4)** | 5 lost, 0 gained (sign test p ≈ 0.06) |
| Learned insertion (`insertion_ppo_r2_seed0@final`) | 59/60 = 98.3 % (91.1–99.7) | **57/60 = 95.0 % (86.3–98.3)** | 2 lost, 0 gained |

The failures are "not seated" for the search and "not released" for the policy (it ran to 30 s without seating). Times and peak forces are unchanged: medians 11.0 vs 11.3 s and 6.3 vs 6.35 s; peaks 13.5 vs 12.8 N and 16.4 vs 16.4 N.

Note that the search script's descent tracks the module's **true** position (`vertical(track=part)`, frozen). It still lost 5 because its spiral is laid out around the hand, not the module.

**Headroom for RL in the pick: none.** The pick never fails. Its cost shows up downstream, as a few points of insertion success at this sample size, which the insertion (learned or scripted) would have to absorb. A learned pick cannot do better than the fingers' own centring; across the pads it is already exact. What would help is a second look at the module in the hand, or an insertion trained on these offsets.

## 3. Placing into the PASS tray with the camera estimate (probes/pr_extract.py, place stage)

Each module that came out in probe 1 was carried to the PASS tray (stop −0.9 m, 150°), to pocket `i mod 8`, and placed with ScriptedCell.place's moves (lowered, released 4 mm up, then the hand rose). The place was aimed three ways, from the same state:
- **truth**: today's place, which tracks the module's true position in closed loop onto the true pocket;
- **camera**: the hand tracked onto the camera's estimate of the pocket, assuming the module's centre sits where the cell believed it was at the grasp;
- **camera_remeasured**: as camera, but the module's place in the hand measured again by a camera (σ 0.8 mm).

Landing offsets are taken on the flat bench. "Miss" means the module's footprint, turned by its yaw, reaches past a wall at clearance c per side: |offset along an axis| + 20 mm × (cos θ + sin θ − 1) > c. No walls were built. The rib and any lead-in chamfer are ignored, so these are straight-down, no-chamfer numbers.

**Surprise: today's place turns every module by its pocket's bearing.** `place_at` aims the wrist at `carry_yaw(angle_of(pocket))`, the direction from the robot's base to the pocket, not the tray's axes. On the 2 × 4 tray that is ±4.8° for the middle columns and ±14.0° for the outer ones (median 8.2°). On a drawn tray it is invisible. With real walls it alone makes 75 % miss at 2 mm (51–54 % at 3 mm, 100 % at 1 mm) even with perfect sensing. A one-line fix (turn by the bearing difference) leaves a residual yaw of 0.0–0.3°. **The miss rates below assume that fix.**

| Miss rate with the yaw fixed (150 places each) | Walls 1 mm per side | 2 mm | 3 mm | Landing offset median / p90 / max (mm) |
|---|---|---|---|---|
| truth place (today), after today's pull | 18.0 % (12.7–24.9) | **0 %** (0–2.5) | 0 % | 0.8 / 1.3 / 1.8 |
| **camera place, after a camera-aimed unload (the realistic chain)** | **59.3 %** (51.3–66.9) | **22.0 %** (16.1–29.3) | **2.7 %** (1.0–6.7) | 1.3 / 2.5 / 4.8 |
| camera place, after a truth-aimed unload (place in the hand known) | 59.3 % (51.3–66.9) | 10.0 % (6.2–15.8) | 1.3 % (0.4–4.7) | 1.3 / 2.1 / 3.6 |
| camera_remeasured, after a camera-aimed unload | 73.3 % (65.7–79.8) | 24.0 % (17.9–31.4) | 7.3 % (4.1–12.7) | 1.5 / 2.9 / 5.2 |
| camera place, after the compliant camera-aimed unload | 59.3 % | 22.0 % | 3.3 % | 1.3 / 2.5 / 4.7 |

- Every one of the 900 (place, variant) landings in the camera-aimed chains was upright on the bench, and every one passes today's `pocket_of` rule (within 12 mm).
- Even the truth place has a bias of about 0.7 mm (tangential mean −0.66 mm, radial −0.33 mm). The downward move stops within 1 mm, and the release moves the module a little.
- Measuring the module in the hand again *adds* error: one more independent σ 0.8 mm estimate is worse than the grasp belief's 0.7 mm median.

**Headroom for RL: yes, if the pockets are tight and physical.** With 1–2 mm walls a straight-down scripted place misses 22–59 % of modules, and the miss would be a module landing on a divider. That is the jam-and-search problem v4.1's insertion solved, and a learned place with force feedback has room there. With 3 mm walls the script misses about 3 %, and a lead-in chamfer would cut that further. Two warnings:
- Building physical pockets and their stiff contacts is real work (survey: about 1 day).
- The headroom depends on the pocket clearance chosen. The clearance should be fixed from a real ESD tray's spec *before* the baseline is measured, not tuned to make room for RL.

*Follow-up (2026-11-29, [v4_2_trays.md](v4_2_trays.md)): the pockets now have walls, the yaw fix is in, and the place has been measured against them. With a realistic 1.5 mm lead-in, the fixed scripted place misses 12.7 % at 1 mm and 2.7 % at 2 mm, far fewer than the flat-bench estimate above.*

## 4. Presentation with the camera estimate (probes/pr_present.py)

100 samples. Each is a real camera-aimed, scripted-pull unload from probe 1's episodes, so the module's actual pose in the hand includes the pull's cocking (median 1.7°, max 7.5°). The module was then presented in the dressed test cell (planned testers; MUJOCO_GL=egl), from the tester's stop in the carry posture: `present`'s moves (drive to the vision stop, one joint move, 0.2 s settle), the image through the cell's imaging noise, and `inspect`.

The wrist turn was computed from the true orientation (today) or from the cell's **belief**: the weld's grasp in the nest, turned by the camera's yaw error. That belief is wrong by a median of 1.6° (p90 6.2°, max 6.7°), mostly because of the pull's cocking, which the cell does not know about.

| 100 samples | Truth (today) | Belief |
|---|---|---|
| Label seen (noisy image) | 100/100 = 100 % (96.3–100) | **100/100 = 100 % (96.3–100)** |
| Label seen (clean image) | 100/100 | 100/100 |
| Front held by a finger / defect read on a good module | 0 / 0 | 0 / 0 |
| White share in the window, median / min (threshold 0.08) | 0.207 / 0.181 | 0.208 / 0.179 |
| Front's angle from the camera, median / max | 21.6° / 25.1° (the camera looks 25° down at a vertical front) | same |

**Margins** (6 samples, clean images; `--sweep`):
- **Belief yaw error:** the label is still seen at 40° of error; the white share falls from 0.21 to 0.08–0.13, with the wrist turn capped by joint 7.
- **Module offset along the pads** (±12 mm) and **lower in the hand** (up to 15 mm): still seen, white share at least 0.14.

The label sits about 8 px above the image centre in every sample.

**Speed at the capture.** The label's centre moves at 3.7 mm/s (median and max; TCP 3.4 mm/s) when the image is taken, 0.2 s after the joint move ends. That is about 0.02 mm of blur in a 5 ms exposure, under a pixel (0.92 mm per pixel at the module). The peak in the swing is 0.56–0.58 m/s: a capture at peak speed would blur about 2.8 mm (3 px) in 5 ms. So today's capture is effectively still, and an "on the fly" learned capture needs the speed limit the survey asks for.

**Headroom for RL: none.** The script is robust by a wide margin under realistic in-hand uncertainty. A learned presentation could only win time: about 0.2 s of settle plus a faster swing, which is mostly a speed-limit question.

## 5. What this means for the v4.2 plan

1. **Extraction:** today's unload is physically poor (it jams on nearly every module), but a simple compliant script fixes it. **Make that compliant pull the scripted baseline** (and arguably the cell's new default). A learned extraction then competes on time and force only. Also fix or report the drawer's cocked grasp, since it feeds into presentation and sorting.
2. **Pick:** camera sensing does not break it. Its cost is in-hand offsets of up to 2.3 mm, which cost a few points downstream: the insertion loses 2–5 of 60 (paired), to be confirmed on a proper set. **Train or evaluate the insertion on camera-aimed picks' grasps** rather than on the ±0.03 mm pool. A learned pick has no reliability headroom.
3. **Sorting:** **fix the pocket-bearing yaw in the scripted place first** (a bug independent of RL). Then, with physical pockets of 1–2 mm clearance per side, a camera-aimed straight-down place misses 22–59 %. That is the job with the clearest RL headroom, provided the pockets get walls and the clearance is fixed from a real tray spec first.
4. **Presentation:** no headroom. Keep the script, or drop the job from the learned set (or make it harder in a realistic way, as the survey suggests).

## 6. Caveats

- The weld is rigid. A real gripper would let a jammed module slip or rotate in the fingers rather than stretch a constraint 10 mm, so the jam forces here are likely higher than a real cell's. The fix (compliance) would be the same.
- The hand's sideways drift on the way up comes from the simulated arm's position servos without gravity compensation. A real Panda drifts less, so today's pull might jam less on hardware.
- Sample sizes: 150 extractions per variant, 200 picks, 60 paired insertions per actor, 150 places per variant, 100 presentations. The insertion check is indicative only (5 and 2 discordant pairs).
- The place's miss rates are computed from landing offsets on a flat bench, without walls, chamfers or the rib. Real walls would also stop some modules early and change the landing itself.
- `pr_extract`'s seated start moves the module within the clearance by teleporting it (uniform ±0.8 c per axis); all 150/150 starts settled seated at 0.25 N.

## Files

- Scripts (committed on `v42-probes`): `probes/pr_common.py`, `pr_extract.py` (probes 1 and 3), `pr_pick.py` (probe 2 and its insertion check), `pr_present.py` (probe 4), `pr_analyze.py` (the summaries above), `pr_trace_pull.py`, `pr_drawer_tilt.py` (diagnostics).
- Results: `results/v4/v42_probes/ex_{truth,camera}_{script,script_cl,compliant}.json`, `pk_200.json`, `in_search.json`, `in_policy.json`, `pres_100.json`.
- Re-run: `uv run python probes/pr_extract.py --aim camera --pull compliant --n 150 --out <json>` (and similarly for the other scripts); summaries with `probes/pr_analyze.py <dir>`.
