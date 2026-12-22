# v4.2 targets, set before any v4.2 training

*Approved by the user on 2026-11-30, as drafted (the margins of section 3, the unload's and the presentation's distributions to come back for approval when their environments are built, and the 50 N damage limit counted against the scripts as against the policies), before any v4.2 training and before any evaluation set below exists. Binding from this commit: every change after it is written in openly, with its reason and what it costs, as in [v4_1_targets.md](v4_1_targets.md).*

v4.2 makes the robot's four remaining motion jobs in the test cell learned ([v4_2_plan.md](v4_2_plan.md)): **placing into a tray pocket** (the sort), **picking for insertion**, **unloading from the nest** and **presenting to the vision camera**. With v4.1's learned door and insertion, every motion the robot makes in the cell is then learned. The scheduler stays a rule until v4.3.

The project's usual rules hold:
- These targets are committed before the work they measure.
- Evaluation sets are generated and committed (with digests) before the skill they measure trains, and training never sees them.
- 3 training seeds per skill, each judged separately.
- 95 % Wilson intervals; exact McNemar tests on paired episodes; bootstrap intervals for paired medians.
- The fair script runs on the same episodes, paired episode by episode.
- Every result is reported as it comes, misses and ties included.
- **At most 3 development rounds per skill**, fixed here, not raised later.

## 0. The short version

- **What a learned skill must do (option A, decision 6):** be **as reliable as the fair script, and faster or gentler**, at the **same speed limits**. A skill that holds the reliability bar but wins nothing is reported as a **tie**; one that misses the reliability bar is a **miss**.
- **The scripts it is compared with are the strongest we could make:** realistic sensing, the stiffer grasp, real 1 mm tray pockets, the strengthened place with a height-aware camera check, the compliant unload, and every script tuned to move as fast as the shared limits allow ([v4_2_fair_baselines.md](v4_2_fair_baselines.md)). So a time win cannot come from the script being slow, and no skill has a reliability gap worth the name to close.
- *Corrected 2026-12-11 (found by an independent audit of the v4.2 write-up; the sentence above is left as it was written):* not every phase of every script moves as fast as the shared limits allow. Every script's moves take the fastest profile the limits allow, and each job's slow phases were tuned by measurement, but two phases keep their phase-1 pace on purpose, because speeding them up cost reliability or force: the unload's compliant pull and the place's set-down into the tray ([v4_2_fair_baselines.md](v4_2_fair_baselines.md) sections 0-2). Section 4.1 names that set-down as where the room is for a learned place. So "a time win cannot come from the script being slow" does not hold for those two phases. No result or verdict changes.
- **Honest expectation:** mostly near-ties on reliability; any wins on time and force, by margins of a second or less. The presentation is the likeliest pure tie.
- **The cell:** the v4.2 cell (every motion learned) against the fully scripted fair cell on fresh held-out shifts, each seed judged separately, both with the shortest-visit-first scheduler. Leave-one-out cells and a v4.1-style cell (only the door and insertion learned) show what each v4.2 skill adds.

## 1. Decisions already made (user, 2026-11-28 to 2026-11-30)

| # | Decision | Where |
|---|---|---|
| 1 | The plan, in the order sort, pick, unload, present | [v4_2_plan.md](v4_2_plan.md) §9 |
| 2 | The insertion retrained once on realistic grasps only if it drops; **not triggered** (99 % from realistic grasps) | plan §9 |
| 3 | The indexed belt (stops at the pick point) | plan §9 |
| 4 | Tray pockets 1 mm per side with a 1.5 mm lead-in; the scripted place strengthened first | plan §9, [v4_2_trays.md](v4_2_trays.md) |
| 5 | The grasp assist stiffened in rotation (torque scale 5) for every actor | plan §9 |
| 6 | Option A: all four learned; "as reliable, and faster or gentler, at equal speed limits"; ties reported; a realistic seat check for the scripted place | plan §9, [v4_2_place_env.md](v4_2_place_env.md) |
| 7 | The pick: pure PPO with a hover-start curriculum; trained with the camera error widened to the stretch level; the centring weight 1.5 per mm (**round 2: 4.0, plus 2.0 per mm of the height in the hand off -1.0 mm**, section 4.2, amended 2026-12-06; **round 3: 4.0, plus 2.0 per mm of the height outside [-2.5, 3.5] mm, and the time cost 0.03 per step**, amended 2026-12-07) | [v4_2_pick_env.md](v4_2_pick_env.md) §8 |
| 8 | Shortest visit first (svf) as the scheduler of both v4.2 cells, checked on physics shifts first (+4.8 % median, lead time −66 s) | [v4_3_headroom.md](v4_3_headroom.md), [v4_2_fair_baselines.md](v4_2_fair_baselines.md) |
| 9 | Every script speed-matched to the shared limits before the final baselines | [v4_2_fair_baselines.md](v4_2_fair_baselines.md) |
| 10 | The tray camera reads the module's height (a module on a wall's top is not "seated"); the place env's success needs the physical rule **and** the camera's call | [v4_2_fair_baselines.md](v4_2_fair_baselines.md) §9 |
| 11 | The unload's slow final approach tried once, not kept: the place's 299/300 against phase 1's 300/300 stands as a tie | [v4_2_fair_baselines.md](v4_2_fair_baselines.md) §9 |

## 2. The fair baselines (what each skill is measured against)

Speed limits on, realistic sensing, torque scale 5, 1 mm pockets, the height-aware seat check; development streams, not evaluation sets. Times and forces are median / p90 / max.

| Skill | Reliability | Time | Force |
|---|---|---|---|
| **Place** (300 chains; env script 104 episodes) | 299/300 seated (98.1–99.9 %); env script 104/104 | 6.85 / 6.97 / 17.15 s in the cell; 6.05 s median in the env (from the aim) | tray 10.0 / 15.5 / 53.6 N (one retry over 50 N in 300) |
| **Pick** (200; 100 downstream) | 200/200 held, right way round (98.1–100 %); downstream: learned insertion 98/100, search 83/100 | 6.80 / 6.90 / 7.00 s in the cell; 6.95 s in the env | 10.5 / 10.8 / 11.0 N |
| **Unload** (300) | 300/300 out, 0 jams, 0 cocked (98.7–100 %) | 5.80 / 7.60 / 7.60 s | nest 9.0 / 19.3 / 32.0 N |
| **Presentation** (100) | 100/100 labels seen (96.3–100 %) | 5.10 s | hand at 13.5 mm/s at the capture (limit 20) |

Each script is re-measured on its skill's **development set** once that set is drawn, before the skill trains, and on the **final set**, paired with the learned skill, at the one-shot run. The bars below are stated against the script's numbers **on the same set**, so they do not depend on the table above.

*Recorded 2026-11-30 (after approval; no target changed): the speed-matched fair scripts on the place's and the pick's development sets*, before either skill trains (`scripts/evaluate_v42_dev_scripts.py` at `ce33a69`, which refuses the final and stretch sets; `results/v4/v42_sets/place_dev.json`, `pick_dev.json`). Each episode from its own start, hand-off and noise seed.
- **Place, `place_dev_v1`** (the fair place inside `cell_place`, `fast_scripts` on): **312/312 = 100 % (98.8–100)**, every target 24/24, no failure of any kind; time from the aim 6.10 / 6.35 / 15.80 s on the trays, 3.15 / 3.25 / 3.25 s to the bin; tray force 9.8 / 15.8 / 30.4 N (1 over 30 N, none over 50 N); retries: none in 287, two in 1; 34 of 288 descents stopped on a wall; the camera's call never differed from the physical rule. The 15.80 s episode (i = 273, two retries) ran 316 control steps, past the 15 s (300-step) budget a policy has: the env's outcome does not judge time for the script, so it counts as a success here; judged "within 15 s" it would be 311/312.
- **Pick, `cell_pick_dev_v1`** (the env's speed-matched scripted pick, the actor a learned pick is paired with): **200/200 held the right way round (98.1–100)**, no failure; time 6.95 / 7.05 / 7.15 s; peak external force 10.5 / 10.8 / 10.9 N; **offset in the hand 0.56 / 1.28 / 2.00 mm** (all along the pads; across at most 0.015 mm); tilt 0.69 / 0.71 / 0.74°. The cell's own speed-matched `pick_for` from the same starts: 200/200, 6.80 / 6.90 / 7.00 s, offset 0.55 mm median, its grasps within 0.009 mm (median) of the actor's. **Downstream** from the actor's 200 grasps: the learned insertion (`insertion_ppo_r2_seed0@final`, deterministic) **199/200 (97.2–99.9)**, 1 not released (i = 57), 6.65 s median to success, force 19.4 / 23.7 / 34.3 N; the frozen search **174/200 (81.6–91.0)**, 26 not seated, 11.9 s median to success.

*Decided by the user on 2026-11-30, after the dev-set runs above:*
- **The same time limit judges the script and the policy.** A place counts as a success only within the env's 15 s (300-step) budget, whoever does it, as the 50 N damage limit already does (section 3). Under this rule the script's `place_dev_v1` result is **311/312 = 99.7 % (98.2–99.9)** (i = 273, two retries, 15.80 s); the same applies to every skill's time budget at the one-shot runs.
- **The place stretch's "every other pocket filled" stays as drawn:** every pocket of the target tray other than the target filled (the harder reading), so `place_stretch_v1` (`fa397daa5ef8`) stands.

## 3. How every skill is judged

For each skill and each training seed, on its final set, paired with the fair script on every episode (the same start, hand-off and sensor noise):

1. **Reliability (must hold): non-inferiority.**
   - Success at least the skill's floor in section 4 (about 99 %), **and**
   - not significantly more failures than the script: an exact McNemar test on the discordant pairs; a seed with more failures and p < 0.05 misses.
   - Failures above a damage limit (50 N on a nest or tray) count as failures, for the script as for the policy.
2. **The win (at least one of the skill's, section 4):**
   - **Faster:** the paired median difference in time at least **0.5 s** in the skill's favour, with its 95 % bootstrap interval wholly below 0.
   - **Gentler:** the skill's named force statistic at least **20 % lower** than the script's, with the paired bootstrap interval of the difference excluding 0.
   - The pick also has **better centred** (section 4.2).
3. **The verdict per seed:** **win** (1 holds and at least one win), **tie** (1 holds, no win), or **miss** (1 fails). Reported for every seed; no seed is chosen after the results.

**Why 0.5 s and 20 %:** the fair scripted cell judges about 50 modules an hour, about 70 s of robot time per module; four skills each 0.5 s faster save about 2 s of it, about 3 % of throughput: the smallest gain a cell would notice. 20 % on force is a clear reduction rather than a marginal one, and well past the difference between two script versions measured on the same 300 episodes (the place's p90: 15.8 against 15.5 N). Both margins are proposals: the user's to set.

**Recorded for every skill, no bar:** each failure kind, the time and force p90 and max, the speed governor's counts, the arm's contact force, and the stretch set's results.

## 4. The skills

### 4.1 Place into a tray pocket (the sort): first

**The environment:** `cell_place` ([v4_2_place_env.md](v4_2_place_env.md)): the module held after the unload and the presentation, carried from the aim to a free PASS or REWORK pocket or the FAIL bin, with partly filled trays, the tray's pose and the camera's error drawn per episode. Success: seated by the physical rule **and** the tray camera's call, released, hand up, no neighbour knocked, tray force ≤ 50 N, within 15 s.

| Set | Episodes | Seed | Hand-offs (their own unload stream) | Distribution |
|---|---|---|---|---|
| `place_dev_v1` | **312**: 24 per pocket (8 PASS, 4 REWORK) + 24 bin | 20261230 | 300, seed 20261221 | the training distribution |
| `place_final_v1` | **624**: 48 per pocket + 48 bin | 20261231 | 600, seed 20261222 | the same |
| `place_stretch_v1` | **312**, as dev | 20261232 | 300, seed 20261223 | camera σ 1.5 mm clipped at 4 mm, 1° clipped at 3°; tray pose ±4 mm, ±2°; every other pocket filled |

Training hand-offs: seed 20261220; no evaluation episode starts from a training hand-off.

*Recorded 2026-11-30 (after approval; no target changed):* generated by `scripts/make_cell_place_sets.py` at `ce33a69` (`CellPlaceEnv.draw_episode` from `SeedSequence(seed, spawn_key=(0x91A0,))`, the 13 targets in turn; each episode carries its own `noise_seed`): `place_dev_v1` digest `34225fd88c65`, `place_final_v1` `e7a9e50c509a`, `place_stretch_v1` `fa397daa5ef8`. Each set's hand-offs come from its own pool, made by `scripts/make_cell_place_handoffs.py --fast` from its own unload stream with the **speed-matched** scripted unload and presentation, the fair cell's upstream (`FastScripts()` under the proposed speed limits, the presentation's capture wait, realistic sensing, torque scale 5), none skipped: `data/handoff/cell_place_handoffs_dev_v1.json` (300, seed 20261221, digest `13bea49cbb15`), `..._final_v1.json` (600, 20261222, `538b62c71988`), `..._stretch_v1.json` (300, 20261223, `5aea75173be8`). The sets draw from their pools with replacement, as the env does (dev uses 192 of its 300 hand-offs, final 388 of 600, stretch 189 of 300). **Training hand-offs from the same upstream:** `data/handoff/cell_place_handoffs_train_v2.json` (600, seed 20261220, digest `2199608dfae5`, at `8d03794`); v1 (`93ae90e6c886`, phase 1's slower unload) is kept unchanged. The stretch's "every other pocket filled" is drawn as every pocket of the target tray other than the target filled (`fill_cell` 0, `fill_each` 1: 7 neighbours in a PASS tray, 3 in a REWORK tray).

| # | Check | Target (each seed, on `place_final_v1`, paired with the speed-matched fair script) |
|---|---|---|
| P1 | Reliability | at most **5 failures in 624** (Wilson upper bound under 2 %), and not significantly more than the script's (section 3) |
| P2 | Faster | the place's time from the aim to the hand back up: paired median at least 0.5 s shorter |
| P3 | Gentler | the tray force's **p90** at least 20 % lower |

**Where the room is:** the script's descent into the tray had to stay slow (every fast descent tried lost reliability or raised the force tail), so a fast set-down that still seats every module is the opening. The script's p90 tray force is 13.6–15.5 N.

#### The place lock (2026-12-04, approved by the user)

Round 2 is the last place round: round 3 is not used (the user, after the diagnosis in [v4_2_place_r2.md](v4_2_place_r2.md) section 8; what it would have tried: section 9 there). `place_final_v1` and `place_stretch_v1` are untouched until this commit.

- **The policy, per seed:** the final checkpoint of round 2, `runs/cell_place_r2_seed{0,1,2}/final_model.zip` with `final_vecnormalize.pkl`, trained at `67074fb` from `configs/cell_place_ppo_r2.yaml` on `configs/cell_place_r2.yaml` (sha256 prefixes: seed 0 `354ef438210851d2` / `d4e02a7b0a2c29dd`, seed 1 `25e17f30cf2a7748` / `8c35d139c3018c58`, seed 2 `f5b68d7087eb927d` / `ed618138e9cc8c6b`; `env_config.yaml` `3cd34fcb369098ad` for all three). Deterministic (binding). Evaluated in its own run's environment for evaluation (`for_evaluation`: no curriculum, no flipped-bin oversampling, the carry start); on the stretch set with the stretch's changes to the distribution (`make_cell_place_sets.STRETCH`), as the script's.
- **The baseline:** the speed-matched fair script (`evaluation/cell_place.run_script` with `FAIR`, `fast_scripts`), its code unchanged since `4ba466d`, on the same episodes.
- **Round 2 on `place_dev_v1`** ([v4_2_place_r2.md](v4_2_place_r2.md) sections 7-8, deterministic): 305, 311 and 312 of 312, each about 1.5 s faster (paired median), p90 tray force 1.7-2.0 times the script's. Dev read: seeds 1 and 2 win on P2 (P1 held); **seed 0 misses P1** (7 failures, McNemar p 0.016; over 1560 episodes with other noise draws, 1.54 %, about 9.6 expected in 624); P3 met by none.
- **The one-shot run, once:** `scripts/evaluate_place_v42.py --one-shot` on `place_final_v1` for each seed's locked policy and the script, then on `place_stretch_v1` (reported, no bar); `scripts/place_v42_report.py` pairs them by sections 3 and 4.1 (P1 with the Wilson bound and exact McNemar; P2 and P3 with 10,000-resample paired bootstraps from a fixed seed), the verdict per seed win / tie / miss. The evaluator refuses a one-shot set without `--one-shot`, a partial run, and overwriting a result. Checked before the lock on `place_dev_v1`: its rows are the development evaluators' exactly (40 of 40, the policy's and the script's), and the report gives the dev read above. A crashed job only is rerun alone.

#### The place one-shot, as it came (2026-12-04)

Run once at clean `dbf9f6d` (the lock), 14:04-14:29, every job complete (none rerun). Results: `results/v4/v42_place_oneshot/` (each actor's rows, `report_place_final_v1.json`, `report_place_stretch_v1.json`).

**`place_final_v1` (624; binding), deterministic, paired with the script:**

| | seed 0 | seed 1 | seed 2 | the script |
|---|---|---|---|---|
| success | **620/624** (99.4 %, 98.4-99.8) | **619/624** (99.2 %, 98.1-99.7) | **623/624** (99.8 %, 99.1-100) | 624/624 |
| failures | not seated 2, not released 1, damage 1 (55.8 N) | not released 3, not seated 1, damage 1 (50.1 N) | damage 1 (54.2 N) | none |
| failure rate's Wilson upper bound (under 2 %) | 1.64 % | 1.86 % | 0.90 % | |
| only this failed / only the script (exact McNemar p) | 4 / 0 (0.125) | 5 / 0 (0.0625) | 1 / 0 (1.0) | |
| **P1** (at most 5 in 624, not significantly worse) | **met** | **met** (at the limit: 5) | **met** | |
| paired median time, policy - script (95 % bootstrap) | **-1.45 s** (-1.50, -1.45) | **-1.50 s** (-1.55, -1.50) | **-1.55 s** (-1.55, -1.55) | |
| **P2** (at least 0.5 s faster) | **met** | **met** | **met** | |
| p90 tray force, policy / script | 31.2 / 16.4 N (1.91×) | 27.7 / 16.4 N (1.69×) | 30.2 / 16.4 N (1.85×) | |
| **P3** (20 % gentler) | not met | not met | not met | |
| time median, p90, max | 4.55, 4.85, 15.0 s | 4.55, 4.75, 15.0 s | 4.50, 4.70, 5.40 s | 6.10, 6.35, 10.85 s |
| tray force median, p90, max; over 30 / 50 N | 22.7, 31.2, 55.8; 76 / 1 | 21.5, 27.7, 50.1; 27 / 1 | 23.4, 30.2, 54.2; 63 / 1 | 9.6, 16.4, 38.1; 1 / 0 |
| **verdict** | **win** | **win** | **win** | |

- **Every seed wins (P1 and P2), as reliable and about 1.5 s faster than the speed-matched fair script; none is gentler** (p90 tray force 1.7-1.9 times the script's).
- **Against the dev read:** seed 0 did better than its development estimate (4 failures against about 9.6 expected from 1560 dev episodes; no bin failure in its 48), seed 1 worse (5, at the limit, against about 0.8). Both are within the spread one 624-episode draw allows; seed 1's P1 held by one failure and by McNemar's p 0.0625.
- *Corrected 2026-12-11 (found by an independent audit of the v4.2 write-up; the two sentences above are left as they were written):* (1) "As reliable" says more than the test shows. P1's test is not significantly more failures than the script by an exact McNemar test, with no margin (section 3's "non-inferiority"), and every discordant pair went the script's way: 4 / 0 (p 0.125), 5 / 0 (p 0.0625) and 1 / 0 (p 1.0). (2) "Both are within the spread" is true of seed 0 only, a misread result. Seed 0's 4 failures are within one draw's spread of its development rate (24 in 1560; Fisher's exact test of 24 / 1560 against 4 / 624, p 0.14). Seed 1's 5 are not: at its development rate (2 in 1560, [v4_2_place_r2.md](v4_2_place_r2.md) section 8), 5 or more failures in 624 has a probability of 0.0014, and Fisher's exact test of 2 / 1560 against 5 / 624 gives p 0.023. P1 is judged on `place_final_v1` alone, by section 3 and the table above, so every seed's P1 stays met and every verdict stands. No result or verdict changes.
- **The failures are section 8's kinds** ([v4_2_place_r2.md](v4_2_place_r2.md)): tilted on a pocket's edge (seed 0 twice, seed 1 once, about 9° each), carried away unreleased (seed 0 once, seed 1 three times), and one module over 50 N per seed (the force tail).

**`place_stretch_v1` (312; reported, no bar):** the camera on the pocket at 1.5 mm, the tray's pose doubled, every other pocket filled.

| | seed 0 | seed 1 | seed 2 | the script |
|---|---|---|---|---|
| success | 297/312 (95.2 %) | 293/312 (93.9 %) | **308/312 (98.7 %)** | 299/312 (95.8 %) |
| failures | not released 7, not seated 7, damage 1 | not released 16, damage 2, not seated 1 | not released 2, damage 2 | damage 6, not seated 4, knocked 3 |
| only this failed / only the script (exact McNemar p) | 13 / 11 (0.84) | 18 / 12 (0.36) | 3 / 12 (**0.035**, fewer) | |
| paired median time, policy - script | -1.55 s | -1.65 s | -1.60 s | |
| p90 tray force, policy / script | 31.2 / 29.1 N | 30.8 / 29.1 N | 34.6 / 29.1 N | |

- Under the stretch the script fails too (13 of 312: forces up to 227 N, knocked neighbours, tilted seats). Seed 2 fails significantly less than the script; seeds 0 and 1 are not significantly different from it; all three stay about 1.6 s faster.
- Seed 1's 16 not released are modules carried away unreleased (ending 140-260 mm up, 13-23 mm off), the kind it showed once on the final set; seed 0's 7 tilted seats are section 8's.

### 4.2 Pick for insertion: second

**The environment:** `cell_pick` ([v4_2_pick_env.md](v4_2_pick_env.md)): the module at the indexed belt's stop, seen by the camera; grasp it the right way round for its keyed nest, lift it, hand it over in the carry posture, centred in the fingers. Training: pure PPO with a hover-start curriculum, the camera error widened to the stretch level, the centring cost 1.5 per mm (decision 7). Evaluation is on the cell's own camera error.

| Set | Episodes | Seed | Distribution |
|---|---|---|---|
| `cell_pick_dev_v1` | 200 | 20261250 | the cell's |
| `cell_pick_final_v1` | **300**, every seed run on the same 300 | 20261251 | the cell's |
| `cell_pick_stretch_v1` | 300 | 20261252 | camera σ 1.5 mm clipped at 4 mm, 1° clipped at 3°; the belt ±5 mm / ±10°; any quarter turn of the module; 10 % unreadable |
| Downstream | every final-set pick | — | the insertion from each pick's grasp, by the locked learned insertion (`insertion_ppo_r2_seed0@final`) and the frozen search (`NOISE_SEED + i`) |

*Recorded 2026-11-30 (after approval; no target changed):* generated by `scripts/make_cell_pick_sets.py` at `ce33a69` (`CellPickEnv.draw_episode` from `SeedSequence(seed, spawn_key=(0x91A1,))`; each episode carries its own `noise_seed`, and the downstream insertion keeps `NOISE_SEED + i`): `cell_pick_dev_v1` digest `cb409e1945da`, `cell_pick_final_v1` `21f9f3bbf1d0`, `cell_pick_stretch_v1` `77fc652b401a`. In the stretch set, "the camera" is the camera on the module on the belt (the downstream insertion's nest camera stays the cell's), the belt is `pick_lateral` 5 mm and `pick_yaw` 10°, the quarter turns are drawn uniformly from 0–3 (71 / 82 / 72 / 75), and "10 % unreadable" is drawn per module with probability 0.1 (32 of 300).

| # | Check | Target (each seed, on `cell_pick_final_v1`, paired with the speed-matched fair pick) |
|---|---|---|
| K1 | Reliability | at least **297/300** held the right way round in the carry posture, not significantly worse than the script; no more knocks or wrong-way grasps than the script |
| K2 | Downstream | the learned insertion's success from the learned pick's grasps not significantly lower than from the script's (paired McNemar); the search's reported |
| K3 | Faster | paired median pick time at least 0.5 s shorter |
| K4 | Gentler | median peak external force at least 20 % lower |
| K5 | Better centred | median offset in the hand at most **0.3 mm** (the script: 0.55 mm) |

K3, K4 and K5 are the win (at least one).

#### Pick round 2 (amended 2026-12-06, agreed with the user, before round 2 trains)

*No target and no set changes.* After round 1's dev diagnosis ([v4_2_pick_r1.md](v4_2_pick_r1.md) section 6: on tester TB every seed left the module about 1.3 mm off-centre along the pads, and seed 0 failed K2), round 2 changes **one training choice of decision 7: the centring weight, 1.5 → 4.0 per mm** of the offset in the hand at success (cap 4 mm unchanged; `configs/cell_pick_r2.yaml`). Each seed is warm-started from its own round-1 final checkpoint (`configs/cell_pick_ppo_r2.yaml`, 1M steps). Plan, pilot and go rule: [v4_2_pick_r2.md](v4_2_pick_r2.md).

**The fallback, fixed now:** if any seed's round-2 final checkpoint, against its own round-1 final on `cell_pick_dev_v1`, holds fewer picks (K1), or misses K3 (paired median time not at least 0.5 s shorter than the script's), or has 3 or more fewer downstream insertion successes (K2's count), then **every seed keeps its round-1 final checkpoint** and round 2 is not used.

**Second amendment (2026-12-06, agreed with the user, after round 2's pilot 1 and before any round-2 seed trains):** pilot 1 centred TB but gripped TA and TC about 4 mm lower in the hand, which the centring cost did not price, and the locked insertion lost 14 of 60 there. Round 2's centring cost at success also prices **the height in the hand: 2.0 per mm of |height_mm - (-1.0)|, capped at 5 mm** (-1.0 mm is where every grasp of the insertion's training pool sits). Same round, same fallback; the pilot's go rule now also requires the downstream insertions on every tester (docs/v4_2_pick_r2.md section 5). The targets, the sets and K5's measure (the offset across the gripper face) are unchanged.

**Pilot gate changed (2026-12-07, agreed with the user, after pilot 2 failed it as written):** pilot 2 failed only the gate's TB offset condition (0.74 mm against 0.5) while its downstream insertions rose from 108 to 119 of 120 on the probe, every tester at or above round 1's; the offset had stopped predicting TB's failures (docs/v4_2_pick_r2.md section 6). The condition is dropped and pilot 2 treated as a go. The gate is a pilot's, not a target; the fallback above, written before round 2 trained, still decides on `cell_pick_dev_v1`.

#### Pick round 3, the last (amended 2026-12-07, agreed with the user, after round 2 and before round 3 trains)

*No target and no set changes.* **Round 2 is not used:** its fallback applied as written (seed 1's round-2 final missed K3, +0.85 s, and made 171 downstream insertions against its round-1 final's 196), so every seed keeps its round-1 final ([v4_2_pick_r2.md](v4_2_pick_r2.md) section 7). The diagnosis (section 8 there): every seed's lift slowed after the grasp, seed 1's to a third of full speed, which the reward did not pay for and the time cost was too weak to pull back; and the height cost's pull to -1.0 mm moved seed 1's TA and TC grasps from +2.1 mm, where they inserted, to -3.6 mm, where the insertion fails.

Round 3 changes, from round 2's env (`configs/cell_pick_r3.yaml`): **the height in the hand costs 2.0 per mm only outside [-2.5, 3.5] mm** (cap 5 mm), and **the time cost 0.01 → 0.03 per step**. The centring weight stays 4.0. Each seed is warm-started again from its own **round-1** final (`configs/cell_pick_ppo_r3.yaml`, 1M steps). A one-seed pilot on seed 1 comes first, with a go rule that also checks every checkpoint for drift (fixed in `probes/pk3_pilot_gate.py`). Plan: [v4_2_pick_r3.md](v4_2_pick_r3.md).

**The fallback, as round 2's:** if any seed's round-3 final checkpoint, against its own round-1 final on `cell_pick_dev_v1`, holds fewer picks (K1), or misses K3, or has 3 or more fewer downstream insertion successes (K2's count), then **every seed keeps its round-1 final checkpoint**. There is no round 4.

**Round 3's learning rate decayed (2026-12-08, agreed with the user, after pilot 1 and before any seed trains):** pilot 1 passed every checkpoint's drift check but failed the gate at its final only, on the insertions (TB 56, TA 26, TC 27 against 57, 29, 29); the checkpoint one update earlier made 116 insertions against the final's 109, with no grasp the same ([v4_2_pick_r3.md](v4_2_pick_r3.md) section 5). Round 3's PPO now lowers the learning rate linearly from 1e-4 to 0 over the run (`configs/cell_pick_ppo_r3.yaml`); nothing else changes. Pilot 2 (seed 1, the same gate unchanged) decides; on a no-go the round-1 finals are locked, with no pilot 3 (section 6 there). *No target, set or fallback changes.*

#### The pick lock (2026-12-08, approved by the user)

Round 3 is the last pick round. Pilot 2 was a go, and the fallback above is clear for every seed on `cell_pick_dev_v1` (K1 200/200 each; K2 197, 197, 198 against round 1's 183, 196, 195; K3 -2.3, -2.1, -2.0 s): [v4_2_pick_r3.md](v4_2_pick_r3.md) sections 7 and 8. `cell_pick_final_v1` and `cell_pick_stretch_v1` are untouched until this commit.

- **The policy, per seed:** the final checkpoint of round 3, `runs/cell_pick_r3_seed{0,1,2}/final_model.zip` with `final_vecnormalize.pkl`, trained at `18a858b` from `configs/cell_pick_ppo_r3.yaml` on `configs/cell_pick_r3.yaml`, each warm-started from its own round-1 final (trained at `999b675`) (sha256 prefixes: seed 0 `f320f225b8c41825` / `014e8c83e668b9ae`, seed 1 `445e4232073746f9` / `ffbfb26c0033e697`, seed 2 `298da29ee430cb0d` / `8637c79d71e2a5c6`; `env_config.yaml` `432aacce1a714675` for all three). Deterministic (binding). Evaluated in its own run's environment for evaluation (`for_evaluation`: no hover-start curriculum, the cell's camera error), which is the cell's distribution. Lock table: `configs/cell_locks.yaml`, `pick`.
- **Prerequisite:** round 3's environment code (`environments/cell_pick.py`: the height band in the reward, 80a403d) and the pick's evaluators live on the branch `v42-pick-r2`; the pick joins the cell when that branch is merged.
- **The baseline:** the speed-matched fair pick (`environments/cell_pick.ScriptedPickPolicy` with `fast_scripts`), the actor every development result was paired with, on the same episodes; its rows on `cell_pick_dev_v1` at this branch equal the development baseline's (`results/v4/v42_sets/pick_dev.json`, 20 of 20 checked).
- **Round 3 on `cell_pick_dev_v1`** (deterministic): K1 and K2 met by every seed; K3 met by every seed (-2.0 to -2.3 s); K4 missed by every seed (median peak force about 1.9 times the script's); K5 missed by every seed (0.57-1.12 mm). Dev read: each seed a win on K3.
- **The one-shot run, once:** `scripts/evaluate_pick_v42.py cell_pick_final_v1 --one-shot` for each seed's locked policy and the script (the insertion from each held pick by the locked learned insertion and the frozen search, `NOISE_SEED + i`); `scripts/pick_v42_report.py` pairs them by sections 3 and 4.2 (K1 with the Wilson interval and exact McNemar, knocks and wrong-way grasps against the script's; K2 by exact McNemar; K3 and K4 with 10,000-resample paired bootstraps from a fixed seed; K5 the median with its bootstrap interval), the verdict per seed win / tie / miss (K1 and K2 must hold; K3, K4 or K5 the win). The evaluator refuses a one-shot set without `--one-shot`, at a tree that is not clean, without this lock, a policy that is not its lock's (run and sha256 prefixes), a partial run, and overwriting a result. Checked before the lock on `cell_pick_dev_v1`'s first 20 episodes: its rows are the development evaluators' exactly (20 of 20, the policy's and the script's). A crashed job only is rerun alone. `cell_pick_stretch_v1` (reported, no bar) runs after the final set, when the user says.

#### The pick one-shot, as it came (2026-12-09)

Run once at clean `c780907` (the lock), 10:25-11:15 (the script and seeds 0 and 1 together, then seed 2; under `nice`, at most 3 at once), every job complete with exit 0 (none rerun); each policy checked against its lock before it ran. Results: `results/v4/v42_pick_oneshot/` (each actor's rows, `report_cell_pick_final_v1.json`; launcher and log `launch_pick_oneshot.sh`, `chain.log`). `cell_pick_stretch_v1` not run (the user has not decided).

**`cell_pick_final_v1` (300; binding), deterministic, paired with the speed-matched script:**

| | seed 0 | seed 1 | seed 2 | the script |
|---|---|---|---|---|
| held the right way round | **300/300** (98.7-100) | **300/300** (98.7-100) | **300/300** (98.7-100) | 300/300 |
| only this failed / only the script (exact McNemar p); knocks, wrong way | 0 / 0 (1.0); 0, 0 | 0 / 0 (1.0); 0, 0 | 0 / 0 (1.0); 0, 0 | 0, 0 |
| **K1** (at least 297/300, not significantly worse, no more knocks or wrong-way grasps) | **met** | **met** | **met** | |
| the learned insertion from the grasps (the script's grasps: 298/300) | **290/300** | 298/300 | 297/300 | |
| only from the policy's grasps failed / only from the script's (exact McNemar p) | **9 / 1 (0.022)** | 2 / 2 (1.0) | 2 / 1 (1.0) | |
| **K2** (not significantly lower) | **MISSED** | **met** | **met** | |
| the search from the grasps, reported (the script's: 255/300) | 253/300 (14 / 12, p 0.85) | 252/300 (13 / 10, p 0.68) | 254/300 (12 / 11, p 1.0) | |
| paired median time, policy - script (95 % bootstrap) | **-2.35 s** (-2.35, -2.30) | **-2.15 s** (-2.15, -2.13) | **-2.00 s** (-2.00, -1.95) | |
| **K3** (at least 0.5 s faster) | **met** | **met** | **met** | |
| median peak force, policy / script (difference, 95 % bootstrap) | 19.98 / 10.49 N, 1.90× (+9.42, +9.55) | 20.33 / 10.49 N, 1.94× (+9.76, +9.92) | 20.23 / 10.49 N, 1.93× (+9.60, +9.86) | |
| **K4** (20 % gentler) | not met | not met | not met | |
| median offset in the hand (95 % bootstrap) | 0.72 mm (0.62-0.80) | 0.61 mm (0.53-0.69) | 0.90 mm (0.79-1.03) | 0.52 mm |
| **K5** (at most 0.3 mm) | not met | not met | not met | |
| time median, p90, max | 4.65, 4.80, 4.85 s | 4.85, 4.95, 5.10 s | 5.05, 5.10, 5.15 s | 6.95, 7.05, 7.15 s |
| offset p90, max; tilt median | 1.58, 2.94 mm; 0.58° | 1.38, 3.16 mm; 0.73° | 2.08, 3.70 mm; 0.91° | 1.23, 2.29 mm; 0.69° |
| **verdict** | **miss** (K2) | **win** (K3) | **win** (K3) | |

- **Seeds 1 and 2 win, on K3 alone:** as reliable as the speed-matched fair pick (300/300), their grasps inserting as well as the script's, and 2.0-2.15 s faster. Neither is gentler (median peak force about 1.9 times the script's, the 20 N `force_soft`) nor better centred (0.61 and 0.90 mm against 0.3).
- **Seed 0 misses, on K2:** every pick held the right way round and 2.35 s faster, but the learned insertion failed from 10 of its 300 grasps against 2 of the script's (9 discordant against 1, p 0.022). Its losses are mostly on the drawer, TB: 85 of 91 against the script's 90, from grasps held 1.9-2.5 mm low in the hand (TB median -2.02 mm, the script's -1.21) and tilted 1.0-1.3°; 3 more on TA (107 of 110 against 110), 1 on TC. Every lost insertion ended "not released". The search from the same grasps is not different (253 against 255).
- **Against the dev read:** seed 0's K2 held on `cell_pick_dev_v1` (197 against 199, p 0.63) and misses here: round 1's TB weakness, much reduced by round 3 (dev TB 75/78, here 85/91), is not gone. Seeds 1 and 2 did as on dev. K4 and K5 were missed on dev too.

#### The pick stretch set, as it came (2026-12-09; descriptive, no bar)

Run once with the user's go, 13:10-14:00, at `5c5a7de` (its code that of the lock `c780907`; each seed's sha256 prefixes checked against `configs/cell_locks.yaml` before it ran), by the same evaluator and report as the one-shot, every job exit 0 and none rerun. `cell_pick_stretch_v1`: the camera on the module at σ 1.5 mm clipped at 4 mm and 1° clipped at 3°, the belt ±5 mm / ±10°, any quarter turn of the module (71 / 82 / 72 / 75 at turns 0 / 1 / 2 / 3), 32 of 300 unreadable. Results: `results/v4/v42_pick_stretch/` (each actor's rows, `report_cell_pick_stretch_v1.json`, launcher and logs). **No bar applies; the numbers are reported, not judged, and nothing is tuned on them.**

| | seed 0 | seed 1 | seed 2 | the script |
|---|---|---|---|---|
| held the right way round (Wilson 95 %) | 261/300 (82.7-90.3) | 129/300 (37.5-48.7) | 187/300 (56.7-67.6) | 300/300 |
| failures | wrong way 39 | not held 171 | not held 104, knocked 9 | none |
| by quarter turn 0 / 1 / 2 / 3; unreadable | 71/71, 64/82, 72/72, 54/75; 32/32 | 62/71, 0/82, 67/72, 0/75; 0/32 | 65/71, 39/82, 70/72, 13/75; 14/32 | all; 32/32 |
| only this failed / only the script (exact McNemar p) | 39 / 0 (<0.0001) | 171 / 0 (<0.0001) | 113 / 0 (<0.0001) | |
| the learned insertion from the grasps (the script's: 230/300) | 198/300 (45 / 13, p <0.0001) | 107/300 (130 / 7, p <0.0001) | 107/300 (133 / 10, p <0.0001) | |
| the search from the grasps (the script's: 261/300) | 260/300 (14 / 13, p 1.0) | 108/300 (157 / 4, p <0.0001) | 115/300 (155 / 9, p <0.0001) | |
| paired median time, both held (95 % bootstrap) | -1.10 s (-2.15, -1.00), n 261 | -2.10 s (-2.10, -2.05), n 129 | -1.90 s (-2.00, -1.85), n 187 | 6.85 s median |
| median peak force, policy / script | 20.8 / 8.3 N (2.50×) | 21.5 / 8.3 N (2.58×) | 20.9 / 8.3 N (2.51×; max 309 N) | |
| median offset in the hand (95 % bootstrap) | 2.09 mm (1.76-2.35) | 1.22 mm (1.00-1.42) | 2.49 mm (2.00-2.84) | 1.11 mm |

- **The quarter-turned modules are where the policies fail**, as round 1's probe found (section 4 of [v4_2_pick_r1.md](v4_2_pick_r1.md)): training kept the cell's feeder (`rib_turns` (0,)), which never presents one. Seed 1 holds none of them and none of the unreadable modules; seed 2 about a third; seed 0 holds them all but grips 39 the wrong way round. On the cell's own module poses (turns 0 and 2) every seed holds 129-143 of 143.
- **The script** holds every module under the stretch, but its own grasps lose insertions too (230/300 against 298/300 on the final set), from the wider camera error on the belt.
- **Seed 0's low, tilted TB grasps (the one-shot's K2 failure) do not recur as such:** its TB grasps sit at +0.61 mm median here (tilt 0.58°); the 7 TB grasps both under -1.8 mm and over 0.95° all inserted, and the insertions lost only from its grasps (45) are spread over the testers (TA 11, TB 10, TC 11 fewer than the script's) and heights, with the stretch's wider errors.

### 4.3 Unload from the nest: third

**The environment (to be built):** the insertion's environment in reverse, as the plan says (§4.3): the module seated and released in a tight nest on tester A, B or C, the nest's pose and the camera's estimate of the module drawn per episode; grip, pull it out without jamming, cocking or overloading the nest, and hand it over straight in the hand. The force watch runs every 2 ms. The skill also gets the insertion's curriculum from the start.

**Sets (sizes and seeds fixed now; the distribution is written into this file as a dated amendment, for the user's approval, when the env is built and before the skill trains):**

| Set | Episodes | Seed |
|---|---|---|
| `unload_dev_v1` | 200 | 20261260 |
| `unload_final_v1` | **300**, every seed on the same 300 | 20261261 |
| `unload_stretch_v1` | 300, the camera at the insertion's stretch | 20261262 |

| # | Check | Target (each seed, on `unload_final_v1`, paired with the speed-matched compliant pull) |
|---|---|---|
| U1 | Reliability | at least **297/300** out and held, no jam, not cocked over 2° in the hand, nest force never over **50 N**; not significantly worse than the script |
| U2 | Faster | paired median time at least 0.5 s shorter (the script: 5.80 s) |
| U3 | Gentler | the nest force's **p90** at least 20 % lower (the script: 19.3 N) |

**Honest expectation:** the compliant pull already clears 300/300 at the limits; a near-tie, with any win on the grip's force peak or the pull's time.

*Decided by the user on 2026-12-01, the unload's distribution and round-1 choices ([v4_2_unload_env.md](v4_2_unload_env.md) section 6; the sets not yet drawn when decided):*
- **The distribution** of `unload_dev_v1`, `unload_final_v1` and `unload_stretch_v1` as proposed there: testers A/B/C in turn; the tester placed ±1.5 cm and turned ±10°, clearance 0.25–0.5 mm, chamfer 0.5–1 mm; the nest camera σ 0.8 mm (clipped at 3 mm) and 0.5° (clipped at 2°); **the module seated uniformly within ±0.8 of the clearance** per nest axis, key in the slot (the fair baselines' seated start; the locked learned insertion seats within 0.79 in 60 of 60); the module camera as the nest camera; each episode its own noise seed from `SeedSequence(seed, spawn_key=(0x91A2,))`. The stretch: the insertion's stretch camera (σ 1.5 mm clipped at 4 mm, 1° clipped at 3°) **on both the module and the nest**.
- **The script paired with the learned unload (U1–U3):** the env's speed-matched scripted unload through the env's own action layer (`ScriptedUnloadPolicy`; 5.95 s median on the baselines' stream), as the pick is paired; the cell-level comparison (section 6) runs the cell's own unload. The 10 mm-per-step action cap stays, for both.
- **Round 1:** the reverse start curriculum as built; trained with the camera widened to the stretch level (evaluated on the cell's); the reward terms as proposed; **a 15 s budget** judging the script and the policy alike; `fast_scripts: true`.

*Recorded 2026-12-01 (after approval; no target changed):*
- **How the sets were generated:** by `scripts/make_cell_unload_sets.py` at `437eed6`, the approved distribution. `CellUnloadEnv.draw_episode` draws from `SeedSequence(seed, spawn_key=(0x91A2,))`, with the testers A, B, C in turn; each episode carries its own `noise_seed`, from `SeedSequence(seed, spawn_key=(0x91A2, 1))`.
- **The digests:** `unload_dev_v1` `6680b25a8ce7` (200; A/B/C 67/67/66), `unload_final_v1` `105d3ec223ab` (300; 100 each), `unload_stretch_v1` `95834bbdad81` (300; the stretch camera on the module and the nest).
- **The tests** (`tests/test_v42_sets.py`): each set redraws in memory to its committed file, and no set episode is one the training env draws.
- **The speed-matched scripted unload on `unload_dev_v1`**:
  - **How it ran:** `ScriptedUnloadPolicy` through the env's action layer, `fast_scripts`, the 15 s budget; each episode from its own noise seed. `scripts/evaluate_v42_dev_scripts.py unload` at `46ac25a`, which refuses the final and stretch sets; `results/v4/v42_sets/unload_dev.json`.
  - **Reliability:** **200/200 out and held (98.1–100 %)**: A 67/67, B 67/67, C 66/66. None jammed, cocked, knocked or over budget.
  - **Time:** **5.95 / 7.70 / 7.80 s** (median / p90 / max). By tester (median): A 5.85 s, the drawer B 7.65 s, C 5.85 s.
  - **Nest force (2 ms):** **8.1 / 17.6 / 29.4 N**, none over 30 N. Once held: 5.1 / 9.8 / 12.9 N.
  - **Tilt in the hand:** 0.23 / 0.72 / 0.81°.
- **Round 1's configs**, committed and not trained: `configs/cell_unload_r1.yaml` is `cell_unload_v1.yaml` with `fast_scripts` and the training-only stretch camera (`train_stretch_camera`; validation and evaluation keep the cell's camera). `configs/cell_unload_ppo_r1.yaml` is the insertion's round-2 PPO at 4 envs × 1024 steps; its 1M steps are provisional until a pilot.

*Decided by the user on 2026-12-08 (no target changed): **the unload's round 1 is spent.*** Round 1 is the one-seed run `runs/cell_unload_r1_pilot_seed0` (seed 0 of `configs/cell_unload_ppo_r1.yaml`, 1M steps, at `dc7d7ab`).
- **Why it counts as a round:** its final checkpoint was read on `unload_dev_v1`, paired with the script, because the round's brief asked for it. Section 5 keeps one-seed pilots to training-stream validation, never the dev set. This pilot's dev read was against that rule and informed the diagnosis, so it counts as a development round: the unload has **2 rounds left** (2 and 3).
- **What it showed** ([v4_2_unload_r1.md](v4_2_unload_r1.md) sections 4-5): 125/200 on `unload_dev_v1` (the drawer 0/67, 7 over 50 N; the script 200/200); 1.30 s faster where it succeeds; nest-force p90 1.79× the script's. A dev read of miss.
- **Round 2's pilot is judged on training-stream validation and probes only**, as section 5 says.

*Decided by the user on 2026-12-09 (no target changed): **round 2's first pilot was a pilot, not a round.*** The pilot is the one-seed run `runs/cell_unload_r2_pilot_seed0` (`configs/cell_unload_ppo_r2.yaml`, 2M steps, at `8de2563`).
- **Why it doesn't count as a round:** it was judged on training-stream validation and probes only, and `unload_dev_v1` was never read for it. This follows the pick's precedent for failed pilots.
- **What it showed** ([v4_2_unload_r2.md](v4_2_unload_r2.md) section 4): a NO-GO, 0/60 at every validation; its reverse curriculum stalled at 25-38 mm.
- **Round 2 is still open,** and the unload still has 2 rounds left (2 and 3). Its second pilot (`configs/cell_unload_ppo_r2p2.yaml`, the user's approval of 2026-12-09) is judged on the training stream only, by the same gate.

*Decided by the user on 2026-12-10 (no target changed): **the unload's round-2 lock rule.*** It is committed before any round-2 development number is read. Round 2 is the seeds `runs/cell_unload_r2_seed{0,1,2}` of `configs/cell_unload_ppo_r2p2.yaml`, after pilot 2's GO ([v4_2_unload_r2.md](v4_2_unload_r2.md) section 5.4). The unload has no earlier per-seed round to fall back to (round 1 was a single seed), so this rule takes the place of a fallback.
- **All or none.** Round 2 locks all three seeds' final checkpoints (`@final`: each run's `final_model.zip` with `final_vecnormalize.pkl`), or none.
  - The cell's learned cell takes, per training seed, every skill locked for that seed (`evaluation/test_cell.learned_cell`).
  - So a partly locked unload would give the unlocked seeds' learned cells the scripted unload, and the seeds' cells would differ.
- **It locks only if both hold:**
  - **(a) Every seed meets U1 on `unload_dev_v1`:** `paired_with_script.U1.met` in its `scripts/evaluate_unload_policy_dev.py` output (`dev_seed{s}.json`), the final checkpoint, deterministic.
    - That is at most **2 failures in 200** (U1's 297/300, scaled to 1 % of the set), and not significantly more than the script's on the same episodes. Exact McNemar on the discordant episodes: more failures with p < 0.05 fails.
    - A failure is any episode not out and held in the carry posture: jammed (the weld stretched over 2 mm), cocked over 2° in the hand, any 2 ms nest force over 50 N, knocked or dropped, or not done within **the 15 s budget**.
    - The budget is part of the env's success rule and applied equally to the policy and the script, though U1's line in the table above does not name it.
    - So "meets U1" is the same as a dev read of tie or win.
  - **(b) The place-gap replay does not fire.** The replay is `docs/v4_2_cell.md` section 10 on `v42-cell` (`80b2d00`), written before any round-2 development number. The cell agent runs it from each seed's `dev_seed{s}.json` in-hand offsets (`in_hand_mm` of its successful rows).
    - If it fires only under **model I** (the belief takes the true offset), the cell's fix (iii) is tried first and **the unload still locks**.
    - If it fires under **model E** (the belief stays the set's, the module off by the unload's offset), the unload does not lock.
- **U2 and U3 on dev** (time and nest-force p90 against the script) are recorded and do not block the lock, as with the pick.
- **If (a) fails, or the replay fires under model E:** nothing is locked and no one-shot runs.
  - Round 3, the unload's last, would add a centring reward and learning-rate decay to zero.
  - It needs the user's approval, and its own fallback rule is written before it trains.
- **If it locks:** the lock commit names each seed's checkpoint (run, the sha256 prefixes of model and normalization, `env_config.yaml`'s hash and the training commit) here and in `configs/cell_locks.yaml` (`unload`). Then `unload_final_v1` runs once at the lock commit (`scripts/evaluate_unload_v42.py --one-shot`, the script alongside; `scripts/unload_v42_report.py`, committed at `00161fd`).
- **The order after the seeds finish:**
  1. read dev and write it up (the validation dips and the in-hand offsets included);
  2. the replay;
  3. the lock and the one-shot, or the stop, by this rule.

*Decided by the user on 2026-12-10 (no target changed): **the unload's round 3, its last, and its lock rule.*** Committed before round 3 trains and before any round-3 development number exists. Round 2 locks nothing: seed 1 misses U1 on dev (192/200, McNemar 8/0, p 0.0078; [v4_2_unload_r2.md](v4_2_unload_r2.md) section 6), so part (a) of round 2's rule fails whatever seed 2 and the replay show.
- **Round 3** is planned in [v4_2_unload_r3.md](v4_2_unload_r3.md). Its seeds are `runs/cell_unload_r3a_seed{0,1,2}` or `runs/cell_unload_r3b_seed{0,1,2}`; the place-gap replay picks which, not the developer:
  - **Variant A** (`configs/cell_unload_ppo_r3a.yaml`): round 2's env unchanged, the learning rate decayed linearly to 0, and the longer run. It goes straight to three seeds.
  - **Variant B** (`configs/cell_unload_ppo_r3b.yaml`): A, plus a training-only centring reward at the hand-off (`configs/cell_unload_r3b.yaml`). Its weight and shape were committed before the replay's result was known. One pilot seed first, with its own gate; then three seeds.
  - **B runs only if** the replay on round 2's development rows (`docs/v4_2_cell.md` section 10 on `v42-cell` 80b2d00) fires under **model E**, for any seed it is run on. Otherwise (no firing, or firing under model I only), A runs.
- **The lock rule is round 2's, unchanged** (the entry above, 37e56d6), applied to round 3's seeds:
  - All three seeds' `@final` checkpoints or none.
  - It locks only if (a) every seed meets U1 on `unload_dev_v1` (`paired_with_script.U1.met` in its `dev_seed{s}.json`: at most 2 failures in 200, not significantly more than the script by exact McNemar, every failure kind and the 15 s budget counted), and (b) the place-gap replay on round 3's rows does not fire under model E.
  - If it fires under model I only, the cell's fix (iii) is tried first and the unload still locks.
  - U2 and U3 are recorded and do not block.
  - If it locks: the lock commit, the entry in `configs/cell_locks.yaml` (`unload`) and the one-shot at the lock commit, exactly as round 2's rule says.
- **If round 3 fails (a), or its replay fires under model E: the unload stays scripted for v4.2.**
  - There is no round 4, and no one-shot runs.
  - Every v4.2 cell takes the speed-matched scripted unload (the compliant pull), and the learned chain reports the unload as scripted.

*Decided by the user on 2026-12-10 (no target changed): **round 3's step count is 4M per seed**, in place of the 3M in the round-3 terms (the reasoning: [v4_2_unload_r3.md](v4_2_unload_r3.md) section 2).*

*Decided by the user on 2026-12-10 (no target changed): **round 3's place-gap replay is judged under model C**, the clamped cell.* This was decided after the model-C replay on round 2's rows (`docs/v4_2_cell.md` §13 on `v42-cell`), and before any round-3 training or result exists.
- **Model C** is model I with the in-hand belief's x along the pads clamped to the place's training range, −0.1142 to +0.1350 mm (`docs/v4_2_cell.md` §13.2).
- **Why:** the real cell behaves like model I, and the user approved the clamp for every cell with the learned place.
- **What changes:** part (b) of the round-3 rule above now reads "the place-gap replay on round 3's rows does not fire under model C". This replaces "under model E", and the model-I-only clause with fix (iii).
- **What does not change:**
  - Models E and I are still run and reported, but they do not decide.
  - The trigger is §10.3's, unchanged: T1, a net loss of at least 4 of 312; T2, exact McNemar p < 0.05 against the script.
  - Part (a), the all-or-none lock, and "if round 3 fails, the unload stays scripted for v4.2" are unchanged. So is the variant: B, picked by the replay on round 2's rows.

*Decided by the user on 2026-12-11 (no target changed): **under model C, the place's input is the cell's belief at the grip** (`grip_belief_mm` in round 3's dev rows), as the real cell works.* This was decided before any round-3 seed's rows exist. The only round-3 results so far are variant B's first pilot's training-stream probes, and the replay does not read them.
- **What decides part (b):** the place-gap replay on round 3's rows under model C, with each place handed the recorded `grip_belief_mm`, its x along the pads clamped as above.
- **Reported alongside, not deciding:**
  - model C with the input reconstructed from the true offset at the hand-off (`in_hand_mm`), as on round 2's rows;
  - models E and I.
- **Unchanged:** the trigger (T1, T2), part (a), the all-or-none lock, and "if round 3 fails, the unload stays scripted for v4.2".
- The same day, the user approved a second and final pilot of variant B with a corrected centring cost ([v4_2_unload_r3.md](v4_2_unload_r3.md) sections 9-11). If it is NO-GO, round 3 fails.

### 4.4 Present to the vision camera: fourth

**The environment (to be built):** a small env on the cell's scene: the module in the hand as the unload leaves it; bring it to the vision camera and show its label and defect face, then move on. The reward comes from geometry; the cell's own inspection rule on the rendered image judges it. The capture speed limit (0.02 m/s at the capture) holds for every actor.

**Sets (as for the unload: the distribution written in, for approval, when the env is built):**

| Set | Episodes | Seed |
|---|---|---|
| `present_dev_v1` | 100 | 20261270 |
| `present_final_v1` | **300**, every seed on the same 300 | 20261271 |
| `present_stretch_v1` | 300, the module's place in the hand widened (to be set with the env) | 20261272 |

| # | Check | Target (each seed, on `present_final_v1`, paired with the speed-matched computed pose) |
|---|---|---|
| V1 | Reliability | at least **297/300** labels seen by the cell's own inspection rule, the hand under the capture limit at every capture; not significantly worse than the script |
| V2 | Faster | paired median time at least 0.5 s shorter (the script: 5.10 s) |

**Honest expectation:** a tie. The script already shows every label and takes 5.1 s, of which the swing and the capture wait are all a policy can shorten.

*Decided by the user on 2026-12-01, before the presentation's distribution is set:* **a presentation succeeds only if the vision window lies on the module's front (at least 98 %) with the whole label and the largest mark inside it**, besides the cell's own inspection rule, for the script and the policy alike. The cell's rule reads any white in the window as a label: with the hand 3–5° or the wrist about 20° off it sees a white finger or the robot's white links (it called "label seen" in 482 of 492 perturbed poses without the label wholly in view), so without this condition a policy could pass, and a module with no label would pass ([v4_2_present_env.md](v4_2_present_env.md)). The speed-matched script meets it on every pose measured. The rest of the presentation's distribution comes back for approval with its env.

*Recorded 2026-12-08 (no target changed):* the build session's sweep behind "482 of 492" was not kept (its rows were never committed). The committed re-measure is [v4_2_present_env.md](v4_2_present_env.md) section 3 (`results/v4/v42_present_env/agreement.json`, 300 perturbed presentations): the cell's rule alone read a label in all 300, 192 of them without the label wholly in view; the geometric proxy and the rendered rule with the premise agree in 300 of 300.

*Decided by the user on 2026-12-08, the presentation's distribution and round-1 choices ([v4_2_present_env.md](v4_2_present_env.md) section 9.9, the seven decisions as recommended there; the sets not yet drawn when decided):*
- **The sets' hand-offs:** each set its own pool of the **speed-matched scripted unload** (the fair cell's upstream, as the training pool, seed 20261220, and the place's pools), from unload streams of their own: 20261273 (dev), 20261274 (final), 20261275 (stretch); the k-th episode on the k-th hand-off (no repeats), so no evaluation episode starts from a training hand-off.
- **The distribution** of `present_dev_v1` and `present_final_v1` as proposed there (9.3): the module's place in the hand and the cell's belief of it as the unload leaves them, the tester as the unload stream draws it, the cell's imaging noise (exposure gain and pixel noise) per episode from the episode's own noise seed; the streams from `SeedSequence(seed, spawn_key=(0x91A3,))` and `(0x91A3, 1)`.
- **The stretch** (`present_stretch_v1`, "widened"): the module's place in the hand shifted up to **±4 mm along the pads and ±4 mm along the fingers** and tilted up to **±2°** about the fingers' closing axis (uniform), **the cell's belief following** (it knows where its grasp put the module).
- **The script paired with the learned presentation (V1, V2):** the env's speed-matched scripted presentation through the env's action layer (`ScriptedPresentPolicy`), which is the cell's own `TestCellController.present` exactly (the same success and the same time in 200 of 200); the cell-level comparison (section 6) runs the cell's own.
- **The budget and the time:** the image within **8 s of the vision stop**, judging the script and the policy alike; V2's time runs from the vision stop to the image (the script's 3.85 s; the 5.10 s above is the same presentation's slot time, with the cell's rail drive, the same for both actors).
- **Round 1:** pure PPO, no curriculum; trained with the stretch's widening (training only; validation and the sets keep the cell's place in the hand); the reward as built; training judged by the geometric proxy, validation and evaluation by the rendered rule with the premise; the capture interlock kept; `fast_scripts: true`; 4 envs × 1024 steps; **500k steps, provisional**, a one-seed pilot on training-stream validation first (`configs/cell_present_r1.yaml`, `configs/cell_present_ppo_r1.yaml`).
- **Train anyway, with V2 out of reach.** Measured before the sets ([v4_2_present_env.md](v4_2_present_env.md) section 9.8): every presentation is the same 240° base swing (the short way would take the base joint past its limit) with the hand on a 2.09 m arc; under the shared limits the time-optimal move along it takes 3.45 s against the script's 3.60 s, and an image with no capture wait saves at most another 0.25 s: **at best about 0.40 s, under V2's 0.5 s bar.** No learned presentation can meet V2 under the shared limits, so the best verdict open to it is a **tie** (V1 held), and it will be reported as one. The user chose to train it anyway (option A: every motion in the v4.2 cell learned). V1, V2 and their margins are unchanged.

*Recorded 2026-12-08 (after approval; no target changed):*
- **The hand-off pools** (`scripts/make_cell_present_handoffs.py` at `961460c`, the speed-matched compliant camera-aimed unload, the state before the presentation; none skipped): `data/handoff/cell_present_handoffs_dev_v1.json` seed 20261273, 100, digest `93e58e938e13`; `..._final_v1.json` seed 20261274, 300, `40e19ccfbf70`; `..._stretch_v1.json` seed 20261275, 300, `4f5bfcf507b3`.
- **How the sets were generated:** by `scripts/make_cell_present_sets.py` at `961460c`, the approved distribution. `CellPresentEnv.draw_episode` draws from `SeedSequence(seed, spawn_key=(0x91A3,))` (the stretch's widening; none outside it); the k-th episode takes the k-th hand-off of the set's own pool; each episode carries its own `noise_seed`, from `SeedSequence(seed, spawn_key=(0x91A3, 1))`.
- **The digests:** `present_dev_v1` `4924207ba0f9` (100; A/B/C 35/27/38), `present_final_v1` `f9726923d297` (300; 105/105/90), `present_stretch_v1` `b8eb3d7cce67` (300; 98/92/110; drawn shifts up to 3.95 and 3.99 mm, tilts up to 1.998°).
- **The tests** (`tests/test_present_sets.py`): each set is the targets' (size, seed, stream, its pool's digest, the k-th hand-off); each redraws in memory to its committed file; no two sets share a hand-off, and no set's pool shares one with the training pool; a preview refuses every set's and pool's seed; the dev evaluation refuses the final and stretch sets.
- **The speed-matched scripted presentation on `present_dev_v1`**:
  - **How it ran:** `ScriptedPresentPolicy` through the env's action layer, `fast_scripts`, judged as evaluated (the rendered rule with the premise, the capture limit, the 8 s budget); each episode from its own hand-off and noise seed. Beside it, the cell's own `TestCellController.present` from the same start. `scripts/evaluate_v42_dev_scripts.py present` at `961460c` (plus one line, committed with the sets, closing its env at the end), which refuses the final and stretch sets; `results/v4/v42_sets/present_dev.json` (200 s).
  - **Reliability:** **100/100 labels seen with the premise (96.3–100 %)**: A 35/35, B 27/27, C 38/38. The window wholly on the front in all 100; the proxy and the rendered rule agree in 100 of 100.
  - **Time:** **3.85 s** from the vision stop in every episode (5.10 s slot time with the rail drive), of which the capture wait is 0.25 s.
  - **Capture speed:** 13.51 mm/s in every episode, none over the 20 mm/s limit.
  - **The cell's own:** the same success and the same time in 100 of 100; the final joint commands differ by at most 4.4e-08 rad.
- **Round 1's configs**, committed and not trained: `configs/cell_present_r1.yaml` and `configs/cell_present_ppo_r1.yaml` (as decided above). The one-seed pilot waits for free CPU.

*Env amendment, decided by the user on 2026-12-08 after round 1's first pilot (no target changed):* "the reward as built" above now has its swing and turn shaping measured along the joints' legal path. As built, the wrapped terms paid a policy for swinging the short way into the base's limit, and the pilot sat there at 0/60 ([v4_2_present_env.md](v4_2_present_env.md) section 11; [v4_2_present_r1.md](v4_2_present_r1.md) section 4). That pilot was judged on training-stream validation only, so it is a pilot, not a round: the presentation keeps its 3 rounds.

*Second env amendment, decided by the user on 2026-12-08 after pilot 2 (no target changed):* the action layer's base and wrist commands may lead the measured joints by at most 0.25 rad, and a failed image also pays the time cost of the budget it leaves unused. Pilot 2 had captured with its command far ahead of a still-moving arm (blurred) and gained by failing early ([v4_2_present_env.md](v4_2_present_env.md) section 12; [v4_2_present_r1.md](v4_2_present_r1.md) sections 7–8). The scripted presentation is unchanged, and pilot 2 is a pilot, not a round.

*Learned presentation stopped, 2026-12-09 (agreed by the user on 2026-12-08, before pilot 3, that a pilot 3 no-go stops it; no target changed):* pilot 3 was a no-go (0/60 at every training-stream validation, 0/200 on the probe; [v4_2_present_r1.md](v4_2_present_r1.md) sections 11–12).
- After three pilots, all judged on training-stream episodes only, the learned presentation is stopped.
- No round was spent, and the dev, final and stretch sets were never read.
- In the v4.2 cell the presentation stays the speed-matched script (dev 100/100, 3.85 s).
- V1 and V2 above are therefore not evaluated for the presentation, and that is reported openly.

## 5. Training rules (every skill)

- **Pure PPO**, no demonstrations and no cloning (the project's rule since v4.1). Curricula and the compliant action layer are allowed, as for the insertion; each is stated beside the result.
- **Rounds:** at most **3** development rounds per skill on its dev set; each round's config committed before it trains. One-seed pilots on training-stream validation (never the dev set) may come first, as in v4.1.
- **The policy used for a seed:** the **final checkpoint of its last round**.
- **Binding evaluation:** deterministic (the policy's mean); a stochastic evaluation may be reported beside it, never instead of it.
- **Lock, then one-shot:** a lock commit names each seed's policy and the script's version; the final set runs **once**, then the stretch set (reported, no bar).
- **Hand-offs:** each skill trains from the cell's real hand-overs. The place and the presentation train from the scripted unload's hand-offs; if a learned unload changes them, that is measured in the cell (section 6), not retrained for.

## 6. The cell

**Compared on the same shifts**, both cells with every v4.2 condition (realistic sensing, the speed limits, the stiffer grasp, 1 mm pockets with the height-aware camera check, the 2 ms force watches) and the **svf scheduler**, its visit times fitted from each cell's own development shifts and fixed at the cell lock:

- **The v4.2 cell, per seed:** that seed's learned pick, insertion, door, unload, presentation and place.
- **The fully scripted fair cell:** the speed-matched pick, unload, presentation and place, the frozen search insertion and the `feel_v2` door.
- **Final shifts:** seeds **2001–2006**, 30 modules each, run once, after every skill and the cell are locked. Development shifts use seeds 4–99 (1–3 were used for the svf check).

| # | Check | Target |
|---|---|---|
| C1 | Throughput | judged modules per hour (PASS + FAIL) higher than the scripted cell's, pooled over the six shifts, **each seed judged separately** |
| C2 | Modules not tested | no more than the scripted cell's, pooled |
| C3 | Quality (reported, no bar) | escapes, false rejects, sort correctness, the force watches (nest, tray), failures by stage, robot time per job, tester utilisation |
| C4 | What v4.2 adds (reported, no bar) | the **v4.1-style cell** (learned door and insertion; the four v4.2 jobs scripted, speed-matched) on the same shifts: throughput, modules not tested, robot time per job |
| C5 | Which skill moves the cell (reported, no bar) | **leave-one-out cells**: each v4.2 skill swapped back to its script in turn, on the same shifts |

**Why C4 is the honest number:** v4.1's learned door and insertion already lift the cell well past the scripted one (+16 to +27 % in v4.1). So C1 says the all-learned cell beats the scripted cell, but most of that lead is v4.1's. What the four v4.2 skills add is C4's difference, expected to be small: a few seconds per module if the skills win on time, nothing if they tie.

*Noted 2026-12-10 (the user's decision; no target changed, nothing above reworded):* the learned presentation was stopped after three pilots (section 4.4, 2026-12-09; the user's decision) and stays the speed-matched script. So the v4.2 cell above is the learned chain with a **scripted presentation**: its learned pick, insertion, door, unload and place, and the fair cell's presentation, in every cell. The cells as run are recorded in [v4_2_cell.md](v4_2_cell.md) section 9 (on `v42-cell`, merged): `loo_present` removed, and the final-shift guard needs locks only for the skills some cell learns.

*Noted 2026-12-12 (the user's pre-approved contingency of 2026-12-10, D6; no target changed, nothing above reworded):* the unload's round 3 failed, so by section 4.3's round-3 rule the unload stays scripted for v4.2 ([v4_2_unload_r3.md](v4_2_unload_r3.md) section 15).
- Variant B's second and final pilot (`cell_unload_r3b2_pilot_seed0`, rerun from scratch from 2026-12-11 20:23:46 at `976a72e`) was NO-GO on items 5 and 6 of its gate: median |z| at most 3.0 mm: probe A 3.020, probe B 1.691; median |x_b| at most 0.5 mm: probe A 1.687, probe B 2.865. No round-3 seed was trained.
- So the v4.2 cell above is the learned chain with a **scripted unload**, besides the scripted presentation (section 4.4, 2026-12-09): its learned pick, insertion, door and place, and the fair cell's unload (the speed-matched compliant pull) and presentation, in every cell.
- `configs/cell_locks.yaml` has no `unload` entry, and `unload_final_v1` and `unload_stretch_v1` were never run.
- The cells as run are recorded in [v4_2_cell.md](v4_2_cell.md) section 16 (from `v42-cell-unload-scripted` `87f65ef`, merged): `loo_unload` removed, leaving 13 cells (`fair`, plus `v42`, `v41style`, `loo_pick` and `loo_place` for seeds 0-2). C5 has pick and place rows only, and C4's difference is now the learned pick's and place's alone.

*Decided by the user on 2026-12-19, before the development rerun and before any lock (a descriptive item of C3, read beside C1 and C5; no target changed, nothing above reworded, the cell unchanged):* **every cell's place into the FAIL bin is reported by how full the bin already was.**
- **What is reported**, for every cell, so the scripted place too (`fair`, `v41style`, `loo_place`), pooled over the final shifts (per shift in the report's JSON): each place into the FAIL bin, by the modules already in the bin when it started (0, 1, 2 or 3). For each: the places, the successes, the modules that landed in the bin, those the slot had to set down because the place did not let go, and the mean place time (the slot's set-down included).
- **A success** is the place's own: the module in the bin, let go by the place itself. For a learned place that is its own success; for the scripted place, which always lets go, it is a module landed.
- **"Already in the bin"** is the controller's own count when the place starts, the count by which it has the bin emptied (`bin_before` in the place's record). A result without that record has the count replayed from its places in time order, and the report says so.
- `scripts/v42_cell_report.py` gives it as C3's `fail_bin_by_fill`.
- **It is descriptive:** no bar and no verdict. C1-C5's values and verdicts do not change. It is shown whatever the final shifts give.
- **Why:** the bug hunt of `d832398` (F4) found that the learned place was trained on an empty bin only (the bin episodes of `environments/cell_place.py` have no other module in the bin), while the cell empties its bin only once it holds 4 modules.
  - In the void development data (`4a1e48c`; development data, not a result), the learned places' success into the bin was 35/35, 32/32, 24/25 and 11/19 with 0, 1, 2 and 3 modules already in it. That fill was replayed from the places, so it is approximate in the 8 of 52 shifts where a module was knocked out of the bin and the controller emptied the bin later than the replay assumes. Hence the controller's own count from now on.
  - A probe of the locked places on 12 of their own bin episodes, run once with an empty bin and once with 3 modules dropped in first, gave seed 0 12/12 against 5/12, seed 2 12/12 against 3/12, and seed 1 12/12 against 12/12.
  - A failed place held the module for its full 15 s, and the slot then set it down (about 16 s more). The cost is about 0.3 % of a learned-place cell's throughput.
  - **Part of it is the cell's geometry** (the FAIL-bin check of 2026-12-19, throwaway probes, not results): every drop goes to the bin's exact centre, so 3 modules stand as a column whose top, at 180 mm, is the learned place's own release limit over the bin (rim + 10 cm). Over that column seed 2 never asks to let go (the limit plays no part), seed 0's early requests are refused and it pushes the column over, and seed 1 lets go within 1 mm of the limit. The column is a modelling limitation shared with v4.1 (the same bin, drop and capacity), left as it is and reported. A module a later drop knocks out of the bin is now cleared by an operator, not counted as sorted (`63eaaf9`, `docs/v4_2_cell.md` section 21).
- **The cell stays as it is.** The bin's capacity stays 4 in every cell, as the controller has had it since v4.1.
  - A filled bin is a true state of the cell, not a wrong hand-off.
  - Changing the capacity after seeing development data, because the change hides a learned skill's weakness, is the tuning this document exists to prevent (section 5: hand-offs that change are measured in the cell, not retrained for).
  - It is reported as a training gap of the learned place, partly a geometry artefact of the cell (above).
- **Training the place with filled bins** is left to v4.3/v4.4.

*Noted 2026-12-20, in the cell lock commit, before any final result: C1-C5 clarified (the user's decisions of 2026-12-12; no target changed, nothing above reworded).*
- **C1** is a point comparison, as `scripts/v42_cell_report.py` computes it. For each training seed separately, the v4.2 cell's pooled rate (to 0.01 /h) must be strictly higher than the fair cell's on the same shifts; equal is MISSED. There is no margin, no significance test and no correction across seeds, so MET says the pooled rate is higher, not that the difference is significant. The number of shifts on which it is higher is reported beside it, with no bar.
- **C2** is judged for each training seed separately, as C1 and [v4_2_cell.md](v4_2_cell.md) section 9 say: the v4.2 cell's modules not tested, summed over the six shifts (the same 180 modules in both cells), at most the fair cell's. A tie is MET.
- **C3** needs no note.
- **C4 (a):** under outcome S (D6) the unload and the presentation run the fair script in both the v4.2 and the v4.1-style cell. So "the four v4.2 skills" in C4 reads "the two learned v4.2 skills, the pick and the place", and C4's difference is theirs alone, including how the scheduler uses them. Seconds per module map to the report's rates as follows. Shift time per judged module is T = 3600 / R, so the time saved per module is ΔT = 3600/R_v41style − 3600/R_v42, and R_v42 = 3600 / (3600/R_v41style − ΔT) ≈ R_v41style + R_v41style² · ΔT / 3600. At 60 /h, 1 s per module is about +1 /h. The robot time saved, Σ over pick and place of `per_judged_s` (v4.1-style minus v4.2), is reported beside it.
- **C4 (b)** (the user's decision; descriptive, not a bar): beside each C4 and C5 difference, the paired per-shift differences (`shifts[].kpis.modules_per_hour`), their mean, and the 95 % t-interval across the six shifts (± 2.571 · sd / √6). A difference is "within the shifts' noise" when that interval contains 0.
- **C5** (the user's decision; reported, no bar): under outcome S it has pick and place rows only. A skill is said to move the cell only if what it adds is positive on all three seeds, with the paired interval of C4 (b) excluding 0 on each. Otherwise the report says "not shown on six shifts". If both skills qualify, the larger mean is named, with both numbers given (equal means: both are named). The two rows need not sum to C4's difference.
- `scripts/v42_cell_report.py` computes C4 (b) and C5 so from this commit on, and checks each final shift's end (every module taken ends judged, not tested or operator-cleared; none timed out).

*Noted 2026-12-20: the cell lock.* Each cell's svf visit times were fitted from its own development shifts (seeds 4-6, 30 modules, lw; `scripts/fit_cell_visit_times.py`) at `242ca0d`, with one svf check shift each (seed 7, reported, not tuned on): 13 fits, their files and sha256 prefixes in `configs/v42_cells.yaml` `cell_lock.visit_times`, committed here with the 26 development results. In 5 of them a drive from the PASS tray to a tester was never logged in the cell's shifts and is estimated by [v4_2_cell.md](v4_2_cell.md) section 18's rule, as the fit's `estimated` states it:
- `v42_seed0`: drive tray->TA = drive tray->TC - 0.9 m of rail; drive tray->TB = drive tray->TC - 0.45 m of rail
- `v41style_seed0`: drive tray->TA = drive tray->TC - 0.9 m of rail; drive tray->TB = drive tray->TC - 0.45 m of rail
- `v41style_seed1`: drive tray->TC = drive tray->TB + 0.45 m of rail
- `loo_pick_seed0`: drive tray->TA = drive tray->TB - 0.45 m of rail; drive tray->TC = drive tray->TB + 0.45 m of rail
- `loo_pick_seed1`: drive tray->TC = drive tray->TB + 0.45 m of rail

Every fit also carries `_fill`'s older estimates (drives from the vision stop, the FAIL bin and home; the fetch from the vision stop; the REWORK-tray place if never logged), as the fair cell's always did. Check 7 (b) (the place-gap rule) is not needed: outcome S, the unload is scripted. The final shifts (2001-2006, 30 modules, svf) run once at this commit through `scripts/final_cell_v42.sh`, launched by `launch_cell_B.sh final`. No target changed.

### The final shifts, as they came (2026-12-20)

*Written 2026-12-22.* Run once at clean `27b1b08` (the cell lock), 11:27:18-16:27:37, by `scripts/final_cell_v42.sh` (`launch_cell_B.sh final`): the 13 cells of outcome S on seeds 2001-2006, 30 modules each, svf, one cell after another, every cell exit 0 (none rerun). Scored by `scripts/v42_cell_report.py` at the lock (exit 0): every integrity check passed. Results: `results/v4/v42_cell/final/` (the 13 cells' results, `report.md`, `report.json`); the run and the counts beside it in [v4_2_cell.md](v4_2_cell.md) section 22.

**C1 and C2, each training seed separately:**

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| judged modules per hour, pooled: v4.2 / fair | 63.66 / 54.75 | 66.2 / 54.75 | 66.23 / 54.75 |
| change | +16.3 % | +20.9 % | +21.0 % |
| shifts above the fair cell (descriptive) | 5 of 6 | 6 of 6 | 6 of 6 |
| **C1** | **MET** | **MET** | **MET** |
| modules not tested: v4.2 / fair | 0 / 4 | 14 / 4 | 0 / 4 |
| **C2** | **MET** | **MISSED** | **MET** |
| beside C2 (descriptive, no bar), v4.2 / fair: not-tested verdicts; never tested | 0 / 4; 11 / 4 | 14 / 4; 14 / 4 | 0 / 4; 11 / 4 |

- **C1 is met by every seed:** pooled, the v4.2 cell judged 63.66, 66.2 and 66.23 modules per hour against the fair cell's 54.75, and was higher on 5, 6 and 6 of the 6 shifts. As the lock's note above says, MET says the pooled rate is higher, not that the difference is significant.
- **C2 is met by seeds 0 and 2 and missed by seed 1:** 14 modules not tested against the fair cell's 4 (seed 1: `not_seated` 10, `not_running` 4; fair: `not_seated` 4). Seeds 0 and 2 had none, but beside C2 each had 11 readable modules never tested against the fair cell's 4, mostly operator clears, which C2 does not count ([v4_2_cell.md](v4_2_cell.md) section 21).
- **C3 (reported, no bar):** no escapes in any of the 13 cells; false rejects 4-7 per cell; sorted correctly 0.9573-0.977 of the judged modules (fair 0.9659; the v4.2 cells 0.9636, 0.9573 and 0.9645). Not sorted (operator cleared): fair 0, the v4.2 cells 15, 2 and 11. Over the 13 cells, 84 operator clears besides 228 routine tray swaps: jammed in the nest 54, fallen at the pass_tray 12, door would not open 11, pick failed 4, fell out of the nest 2, fallen at the rework_tray 1. No module was knocked out of the FAIL bin.
- **C4 (reported, no bar):** the v4.2 cell minus the v4.1-style cell, seed 0 7.26 /h (paired mean 5.58 [-9.79, 20.95]), seed 1 -1.55 /h (-1.53 [-8.46, 5.4]), seed 2 3.34 /h (3.42 [-3.85, 10.68]): within the shifts' noise for every seed. The v4.1-style cells judged 56.4, 67.75 and 62.89 per hour (not tested 0, 3 and 0); the robot time saved per judged module by the learned pick and place was 2.7, 1.95 and 2.7 s. The v4.1-style cell minus the fair cell: 1.65 /h (3.32 [-7.71, 14.35], within the shifts' noise), 13.0 /h (12.95 [7.45, 18.45], outside the shifts' noise) and 8.14 /h (8.15 [3.39, 12.91], outside the shifts' noise). So for seeds 1 and 2 the v4.1-style cell's lead over the fair cell is larger than C4's difference, as "Why C4 is the honest number" expected; for seed 0 it is smaller (1.65 against 7.26 /h), both within the shifts' noise. **Seeds 0 and 1 carry the disclosure of 2026-12-20** (`713a492`; `docs/results.md`, the end of the v4.2 cell section): `v41style_seed0` and `v41style_seed1` are two of the four cells whose fits lack a drive between testers, so C4 for those seeds may be biased upward, by an amount not known. Seed 2 is not affected.
- **C5 (reported, no bar): not shown on 6 shifts.** The learned pick adds 4.54, -4.88 and 2.43 /h (intervals [-3.98, 11.68], [-8.95, -0.68], [-6.26, 11.09]); the learned place -3.77, -3.16 and 3.39 /h ([-11.82, 4.42], [-7.33, 1.09], [-3.37, 9.93]). Neither is positive on every seed. The one difference outside the shifts' noise is seed 1's learned pick, at -4.88 /h. The learned pick's C5 for seeds 0 and 1 carries the same disclosure (`loo_pick_seed0`, `loo_pick_seed1`); if the disclosed bias applies, it is upward, so it does not explain a negative difference. The place's C5 is not affected.
- **F6 (descriptive, never a target):** the not-seated path's second final unload ran 21 times over the 13 cells and held 0 ([v4_2_cell.md](v4_2_cell.md) section 22).

## 7. Not targets

- Barcode reading, judging the image (vision code), the rail drive, the electrical test and the operator's tray swap: not robot learning jobs (plan §1).
- The scheduler: a rule (svf) in both cells; learned in v4.3.
- The grasp assist (a weld at torque scale 5: no slip in the fingers) and the renderer's lack of motion blur (hence the capture limit) are stated beside every result.
- The tray camera is a model (position, lean and a height reading with assumed noise), not a measured device.
- v4.1's cell numbers are not comparable with v4.2's: the cell changed.

## 8. Order and time

| Step | Estimate |
|---|---|
| Draw the place and pick sets (digests committed); re-measure both scripts on their dev sets | half a day |
| Place: rounds, lock, one-shot | about 11–14 h of training per seed per round |
| Pick: rounds, lock, one-shot | about 2–3 h per seed per round |
| Build the unload and presentation envs; their distributions written in here for approval; their sets drawn | 2–4 days |
| Unload and presentation: rounds, locks, one-shots | about 1–2 days each |
| The cell: development shifts, the lock, the final shifts once, C4 and C5 | 2–3 days |

Two trainings at once at most (memory), so the place's seeds and the pick's can overlap.
