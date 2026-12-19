# v4.1 targets, set before any v4.1 training

*Approved by the user on 2026-11-25, before any v4.1 training and before any evaluation set below exists. Binding from this commit: every change after it is written in openly, with its reason and what it costs, as in [v4_targets.md](v4_targets.md).*

v4.1 is an electronics test cell ([v4_1_plan.md](v4_1_plan.md)) with two learned skills: **precision insertion** of a keyed module into a tight test nest (new), and **the door** extended from v4.0's sliding lids to tester lids and drawers, from any hand-over. Everything else in the cell (picking, driving, scanning, inspection on the fly, sorting, scheduling) is scripted.

The project's usual rules hold:
- These targets are committed before the work they measure.
- Evaluation sets are generated and committed (with digests) before training, and training never sees them.
- 3 training seeds, each judged separately unless stated.
- 95 % Wilson intervals; exact McNemar tests on paired episodes.
- Scripted baselines run on the same episodes.
- Every result is reported as it comes, misses included.
- **At most 3 development rounds per skill**, fixed here, not raised later (the lesson of v4.0's fifth round).

## What the scripts showed (Phase 2, development nests and drawers)

**Insertion** (`results/v4/insertion_baselines_dev.json`, `insertion_search_dev_rev1.json`; stiff contacts; clearance 0.25/0.5 mm, chamfer 0.5/1 mm, nest turned 0/1/2°, aim off 0–3 mm; 20 trials per condition):

| | Straight-down | Force-guided search (frozen, `8e884b2`) |
|---|---|---|
| Seated, all 960 | 40.4 % | 75.7 % |
| 0 / 1 / 2 / 3 mm aim error | 99 / 59 / 3 / 1 % | 94 / 64 / 79 / 66 % |
| Nest turned 2° | 40 % | 54 % |
| Median peak force on the nest | 16 N | 6 N |
| Median time (carry posture to hand clear) | 6.4 s | 17.5 s; 26 % of trials hit its 30 s budget |

The search is the fair baseline: the standard industrial method, tuned at the cell's 20 Hz control rate, revised once (wiggle ±2.5°) and frozen before any target. Straight-down is the cell's naive reference.

**Door on drawers** (`eval_sets/door_drawer_probe_v1.json`, 50 drawers): expert 50/50, `feel_v2` 50/50 (median peak 12.6 N), `camera` 41/50 (all 9 failures are closes), `nominal` 37/50.

**The cell** (scripted, the real tester kinds A lid, B drawer, C pneumatic; 3 dev shifts × 30 modules, `feel_v2` door, inspection on the fly, 45 s tests; `results/v4/test_cell/*_planned_n30_seeds1-2-3.json`, at `d67ecee`):

| | Straight-down | Search |
|---|---|---|
| Judged modules per hour | 42.3 | 49.1 |
| First-try seat | 71 % | 96 % |
| Not tested (to rework) | 14 of 90 | 0 |
| Operator interventions | 9 (6 modules tipped off a drawer's tray) | 1 |
| Nest force, median / max | 25 / 266 N | 7 / 12 N |
| Insert time, median | 8.0 s | 11.7 s |
| Escapes / false rejects | 0 / 1 | 0 / 2 (vision) |

In the cell the search seats far more often than on the development grid's hard corners (the cell's camera errors are mostly near 1 mm). The scripted cell with the search is therefore a strong reference: the learned cell has to win on time without losing modules.

## Part I: the learned insertion

### The task, as the policy and the scripts face it

- **Start:** the module held (the cell's grasp, its offset in the hand as a real pick leaves it), the hand in the carry posture over the nest's believed place: the same start for the policy and both scripts.
- **Observed:** the arm's joints, the hand pose, the **camera's estimate** of the nest's pose, and the force and torque on the held module (a wrist force-torque sensor; `part_wrench`). **Not observed:** the nest's true pose, the module's place in the hand, clearance, chamfer.
- **Acts** at the cell's 20 Hz, as the scripts do.
- **Success:** seated (on the nest's floor, flat within 2°, inside the clearance), released, hand back at the carry height, and **no contact force on the nest above 50 N at any step** (a damage limit for pogo pins and housings; straight-down jams reach 15–330 N).
- **Time:** from the start to the hand clear, as the scripts are timed. **Budget 30 s**, the search's own.

### The episode distribution (training, development and final sets alike)

| Factor | Drawn as | Why |
|---|---|---|
| Clearance per side | uniform 0.25–0.5 mm | Phase 0: stiff contacts are trustworthy from 0.25 mm |
| Chamfer | uniform 0.5–1.0 mm | tester nests' small lead-ins |
| Camera error, position | each axis normal, σ 0.8 mm (mean 1.0 mm radial), clipped at 3 mm | the plan's "about 1 mm" camera error |
| Camera error, yaw | normal, σ 0.5°, clipped at 2° | the plan's "about 0.5°" |
| Module in the hand | as the cell's pick leaves it (pick jitter of the infeed) | the real source of the hand offset |
| Nest place | the cell's tester stops and nest heights, drawn per tester as in v4.0 | unseen testers |

The development grid above used fixed levels up to 3 mm and 2°; this distribution puts most episodes near 1 mm and 0.5°, where the scripts differ most.

### Evaluation sets

| Set | Contents | Seed | Used for |
|---|---|---|---|
| `insertion_dev_v1` | 400 episodes, the distribution above | 20261127 | development rounds; the scripts' dev numbers |
| `insertion_final_v1` | **600** episodes, the same distribution | 20261128 | the one-shot result, run once |
| `insertion_stretch_v1` | 400 episodes: camera error σ 1.5 mm (clip 4 mm), yaw σ 1° (clip 3°) | 20261129 | reported, no bar |

*Recorded 2026-11-25 (after approval; no target changed):* generated by `scripts/make_insertion_sets.py` at `c109e72` (`docs/insertion_env.md`): `insertion_dev_v1` digest `693e45d96e37`, `insertion_final_v1` `0d1623e33b82`, `insertion_stretch_v1` `9bd043477747`. Training draws episodes from `env.reset(seed=n)` and grasps from a separate pick pool (`data/handoff/insertion_picks_train_v1.json`, seed 20261131), never from the sets' streams.

600 final episodes because industry states insertion reliability as "99.5 % at 95 % confidence", which needs about 600 trials with no failure. That check is **reported** for every seed; it is not a bar (see I1).

### Targets (on `insertion_final_v1`)

| # | Check | Target |
|---|---|---|
| I1 | Success | at least **95 %** for every seed |
| I2 | Against straight-down | significantly better (exact McNemar, p < 0.05), pooled |
| I3 | Against the search | success **no more than 2 points lower**, pooled; **and faster:** median time to success at least **40 % shorter**, pooled, on the episodes both complete |
| I4 | Gentleness | median peak force on the nest **no higher than the search's**, pooled; the 50 N damage limit is part of success (I1) |

- **Why I3 asks for 40 %, not v4.0's 20 %:** the search is slow by construction (median 17.5 s, a quarter of trials at its 30 s budget), and reading the first contact and correcting in one move is exactly where a learned insertion can win. A smaller bar would be met by a policy that only trims the search's approach.
- **What a miss means:** I1 or I2 missed: the skill does not work. I3 missed on success: the search is more reliable, reported as the finding. I3 missed on time, or I4 missed: the trade-off is reported as it is, not avoided.
- **Before any bar is final:** both scripts run on `insertion_dev_v1`, committed. If the search seats less than 85 % there, I1's 95 % is kept (a learned skill may beat a weak search), but I3's "2 points lower" becomes "not lower" (no credit for matching a script that fails often). This rule is fixed now, before the dev numbers.
  - **Outcome (recorded 2026-11-25, results at `45e8d24`, run at clean `c109e72`):** on `insertion_dev_v1` the search seats **330/400 = 82.5 %** (95 % CI 78.5–85.9), below 85 %, so **I3 reads: success not lower than the search's, pooled; and median time to success at least 40 % shorter**. Straight-down seats 197/400 (49.2 %; 184 of its failures break the 50 N limit). The search's median time to success in the env is **8.7 s**, not the probe's 17.5 s: the env's clock starts after the cell's aim, where the probe's included the approach from the carry height. The 40 % bar is relative and unchanged; against this search it means a median of about 5.2 s or less.

### Training rules

- ~~**Demonstrations from the search script** on freshly drawn training episodes (never the evaluation sets); **behaviour cloning**, then **PPO**. The clone's dev result is reported.~~
  - **Changed by the user on 2026-11-25, before any insertion policy trained: pure PPO, no demonstrations and no cloning.** The project is an RL project first, and the insertion is v4.1's new skill: it is to come from reinforcement learning alone (the env's shaped reward guides it toward the nest and down onto its floor; [insertion_env.md](insertion_env.md)). What it costs: tight insertion is where exploration rarely succeeds by chance, so the 3 rounds may not be enough; a miss is reported as it comes. The search's demonstrations recorded before the change are not used. Targets I1–I4 are unchanged.
- **Rounds:** at most **3** development rounds on `insertion_dev_v1`; each round's config committed before it trains.
  - **Round 1** (`configs/insertion_ppo_r1.yaml`, pure PPO from scratch, launched at `d657eb7`) was stopped by the user at about 200–250k steps per seed: every seed had settled on hovering above the nest, never touching it and never releasing. Root-cause analysis, the research behind the fix, and round 2's design and as-built record: [v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md). Nothing was evaluated on `insertion_dev_v1`.
  - **Round 2** (approved by the user on 2026-11-25 and 2026-11-26, still pure PPO; `configs/insertion_v2.yaml`, `configs/insertion_ppo_r2.yaml`): a reverse start-height curriculum (training only), a release interlock (a release counts only within 3 mm of the nest floor, at the action's midpoint, 0), a built-in release-and-retract (the cell's own retreat at its own speed, as the frozen search's), an axis-split compliant action layer (the learned skill's controller: whole-robot force sensing, a contact reflex at 500 Hz, a slow zone near the rim), a potential-based keypoint progress reward, a small cost per step seated without releasing, and calmer PPO settings, 2M steps per seed. It was preceded by three one-seed pilots on training-stream validation only (never the dev set), each diagnosed and fixed before the next; the third learned the task (with its noise: 19/20 from the carry start at 500k; without it, every module seated but none released, because of a release threshold placed at 0.5 instead of the midpoint). All of it is recorded in the as-built section of the root-cause note. Round 3 remains.
  - **Fixed with the user before round 2's seeds train:** (a) the binding evaluation stays deterministic (the policy's mean); a stochastic evaluation is reported beside it, never instead of it; (b) a run with the release triggered on seated detection (the industrial way) is reported as a side comparison only; (c) the built-in retract runs at the cell's speed, the same as the search's own retreat, although it takes about 3.4 s of every success and makes I3's time bar (about 5.2 s against the search's 8.7 s) likely out of reach: the targets are not changed, a miss is reported as it comes, and the time until release is reported as a secondary, non-target measure; (d) every insertion result states that the learned skill runs on its own compliant controller (above) while the frozen search uses its 20 Hz force regulation on the module's force.
- **The policy used for a seed:** the **final checkpoint of its last round** (v4.0's rule after round 2: best-validation checkpoints proved a lottery).
- **The one-shot run** on `insertion_final_v1` happens once, after a lock commit names the policy, the seeds and the scripts' versions.

### The insertion lock (2026-11-27, approved by the user)

Round 2 is the last insertion round: round 3 is not used. `insertion_final_v1` and `insertion_stretch_v1` are untouched.

- **The policy, per seed:** the final checkpoint of round 2, `runs/insertion_ppo_r2_seed{0,1,2}/final_model.zip` with `final_vecnormalize.pkl`, trained at `947bc4c` from `configs/insertion_ppo_r2.yaml` on `configs/insertion_v2.yaml` (sha256 prefixes: seed 0 `d9fec7fab3dbe8dc` / `8d3c7d4f41e80a47`, seed 1 `e60a447db03a532f` / `f0011da9541876cd`, seed 2 `ec6f929cfd0ff9e5` / `88ffc2b963f55c03`; `env_config.yaml` `0927ed7673849699` for all three). Evaluated in its own environment as evaluation defines it (`policy_env_config`: no curriculum, the targets' start, distribution, sensing, success and budget).
- **The baselines:** the frozen search (revision `8e884b2`) and straight-down, `control/scripted_insertion.py` unchanged since.
- **Round 2 on `insertion_dev_v1`** (`52553cd`, deterministic): 399, 399 and 398 of 400 (pooled 99.67 %), median 6.30 s, median peak nest force 15.3 N, none over 50 N. Dev read: I1, I2 and I3's success bar met; I3's 40 % time bar (27.6 % shorter) and I4's force bar (15.3 against 12.9 N) not met.
- **The one-shot run, once:** `scripts/evaluate_insertion.py --one-shot` on `insertion_final_v1` for each seed's locked policy, deterministic (binding), then stochastic and with the seated-detection release (both reported beside it, never instead of it), and the two frozen scripts on the same episodes; time until release reported as the secondary measure agreed on 2026-11-26. Every result states the learned skill's own compliant controller beside the search's 20 Hz force regulation. A crashed job only is rerun alone.

### The insertion one-shot, as it came (2026-11-27, run once at `50da97c`, clean)

On `insertion_final_v1` (600 episodes), every job run once, none crashed:

| | Seed 0 | Seed 1 | Seed 2 | Frozen search | Straight-down |
|---|---|---|---|---|---|
| **Success (deterministic, binding)** | **596/600** (99.3 %, CI 98.3–99.7) | **600/600** (100 %, CI 99.4–100) | **598/600** (99.7 %, CI 98.8–99.9) | 483/600 (80.5 %) | 292/600 (48.7 %) |
| Median time to success | 6.30 s | 6.35 s | 6.25 s | 8.70 s | 6.35 s |
| Median / max peak nest force | 16.1 / 31.3 N | 15.3 / 33.8 N | 14.2 / 35.7 N | 12.7 / 30.0 N | 43.4 / 199.8 N |
| Over the 50 N limit | 0 | 0 | 0 | 0 | 277 |
| Stochastic (reported) | 600/600 | 598/600 | 596/600 | | |
| Seated-detection release (side comparison) | 597/600, 6.2 s | 600/600, 6.15 s | 598/600, 6.15 s | | |

~~Every learned failure is a module seated but not released.~~ *Corrected 2026-11-27: the evaluator's `not_released` label means the hand never let go, seated or not, and it had been misread. None of the 6 learned failures was seated. In each, the policy did not find the hole and lifted the module back up (it ended 21–28 cm above the nest, 4–8 mm off to the side), holding it until the 30 s budget ran out. Their camera errors were 1.5–2.7 mm (the set's median is 0.97 mm). No result or verdict changes.*

- **I1 met:** every seed at least 95 % (99.3, 100, 99.7 %; pooled 1794/1800, 99.67 %). The industry-style check (99.5 % at 95 % confidence, about 600 trials without a failure, reported, no bar) is met by seed 1 alone.
- **I2 met:** exact McNemar against straight-down, p ≤ 1.6×10⁻⁹² for every seed (304–308 episodes only the learned policy completes, 0 the other way).
- **I3: success met, time not met.** Success not lower than the search's: 99.67 % against 80.5 % (p ≤ 7×10⁻³⁰ per seed). Time: on the 1,444 episode pairs both complete, median 6.30 against 8.70 s, **27.6 % shorter against the 40 % bar**: missed, as forecast once the shared retract (about 3.4 s of every success, at the search's own speed) was fixed on 2026-11-26.
- **I4 not met:** pooled median peak force 15.3 N against the search's 12.7 N. The learned skill never came near the damage limit (largest 35.7 N); it presses a little harder at the median and does not spike.
- The time until release (the secondary measure agreed on 2026-11-26) is not in the evaluator's rows; it will be computed from the runs and reported separately.
- As agreed, every insertion result states that the learned skill runs on its own compliant controller (Part I, round 2), the frozen search on its 20 Hz force regulation of the module's force.

### The stretch set and the time until release, as they came (2026-11-27, reported, no bar)

- **`insertion_stretch_v1`** (run once at `b199538`, clean; the camera's error drawn twice as wide as in training, σ 1.5 mm clipped at 4 mm): learned 383, 391 and 355 of 400 (95.8, 97.8, 88.8 %), none over 50 N; search 274 (68.5 %; 250 within 30 s); straight-down 110 (273 over 50 N). Every learned failure is a timeout after the module was lifted back up, none seated; they rise with the camera's error (seeds 0/1/2: 0/0/0 of 91 nests under 1 mm, 11/5/27 of 47 at 3–5 mm). Results: `results/v4/insertion/*_insertion_stretch_v1.json`.
- **Time until release** on `insertion_dev_v1` (`scripts/time_to_release.py`; results in `results/v4/insertion/time_to_release/`): learned medians 2.85, 2.9 and 2.75 s against the search's 5.375 s; on the 987 pairs both complete, pooled 2.8 against 5.35 s, 47.7 % less time. I3 was set on the full time, retract included, and its miss stands.

## Part II: the door on testers

### Changes from v4.0

- **Testers:** lids (v4.0's machine family, drawn as tester lids) and **drawers** sliding toward the robot (track B). The pneumatic tester has no door to work.
- **Any hand-over:** starts drawn with the hand from a few centimetres to about 35 cm above the handle (v4.0's T5: 67 % of machines running from the line's hand-over, 95 % from the trained start).
- **Retrained from v4.0's round 5** final checkpoints (same observation, `door-v2-50d`; the tester kind is not observed: drawers are told apart by feel and by the bar's look, as slide direction was in v4.0).
- **Baselines:** `feel_v2` (the fair one) and `camera`, both extended to drawers; `nominal` and the privileged expert reported for reference.

### Evaluation sets

| Set | Contents | Seed | Used for |
|---|---|---|---|
| `door_dev_v2` | 400 episodes: 200 lids, 200 drawers, half open and half close, hand-over starts drawn wide | 20261130 | development |
| `door_final_v2` | 400 episodes, the same mix | 20261201 | the one-shot result, run once |

*Recorded 2026-11-25 (after approval; no target changed):* generated at `be2362c` with `DoorStartConfig.wide` (the hand 3–35 cm above the bar, −8 to +20 cm radially, ±8 cm sideways, wrist ±90°; [door_env.md](door_env.md)): `door_dev_v2` digest `231dbe288150`, `door_final_v2` `1db12384e8da`, 100 episodes per kind × command. On `door_dev_v2` (`28b855b`): `feel_v2` 398/400 (passes the 90 % demonstration check), expert 400, `camera` 242, `nominal` 149; v4.0's round-5 final policies 140, 174 and 122 (no drawer training; weakest from turned wrists and high starts).

`door_drawer_probe_v1` (the 50 drawers of Phase 2) stays a probe, not an evaluation set.

### Targets (on `door_final_v2`)

| # | Check | Target |
|---|---|---|
| D1 | Success | at least **95 %** for every seed; at least **90 %** in every cell of kind (lid, drawer) × command, for every seed |
| D2 | Against `camera` | significantly better (exact McNemar, p < 0.05), pooled |
| D3 | Against `feel_v2` | success no more than 2 points lower, pooled; median time to success at least **20 % shorter**, pooled, on the episodes both complete |
| D4 | Gentleness | median peak force no higher than `feel_v2`'s, pooled; slams in at most 1 % of episodes for every seed |
| D5 | No forgetting (reported, no bar) | the v4.1 policies on `door_dev_v1` (v4.0's lid set: lids only, v4.0's starts) beside v4.0's round 5 |

D4 is v4.0's T4, which v4.0 missed (31 vs 26 N). It is kept as strict: if missed again, it is reported as the speed/force trade-off.

### Training rules

As v4.0's, with at most **3** development rounds on `door_dev_v2`, the policy = the final checkpoint of the last round, and one one-shot run after a lock commit.

- **Round 1's recipe (decided by the user on 2026-11-25, before any v4.1 door PPO trained): demonstrations from a mixed teacher, behaviour cloning, then PPO.** For each seed, the teacher is first that seed's v4.0 round-5 final policy (itself trained by PPO); on the training episodes it fails (most drawers, awkward hand-overs) `feel_v2` is recorded instead. Each seed is cloned from its own mixed demonstrations, warm-started from its round-5 policy, then trained with PPO.
- **Why, and what came first:** the recipe written at approval cloned `feel_v2` alone (configs at `5788def`). Those clones scored 63, 22 and 99 of 400 on `door_dev_v2`, below round 5's 140, 174 and 122 (`8af832a`). Diagnosis: no fault in the plumbing; the clone copies the script's actions closely but, as v4.0's first clone did, never lets go of the bar (the script times its release by internal counters the policy cannot see), and it overwrites what round 5 had learned. The user weighed pure PPO from round 5 and chose the mixed teacher. Both sets of clone results are reported.
- **Round 1 on `door_dev_v2`** (`a376891`): 377, 379, 392 of 400; drawers learned (96–100 %), lid opens the weak cell (90, 86, 94 %); seed 1 slammed 14 times, 13 of them opening left-sliding lids; seed 0 failed most from low, wrist-turned hand-overs.
- **Round 2** (approved by the user on 2026-11-27; `configs/door_v3_r2.yaml`, `door_v3_ppo_r2.yaml`, `50da97c`): continued each seed's round-1 final with 30 % of training episodes on left-lid opens (and round 5's open/out/spring) and the slam margin raised 0.05 → 0.07. On `door_dev_v2`: **381, 396, 393 of 400**; kind × command worst cells 91, 98, 94 %; slams 1, 2, 3; pooled 97.5 % against `feel_v2`'s 99.5 %; 58 % fewer steps; median peak force 21.9 against 21.2 N. Dev read: D1 met by every seed (seed 0 only just, 95.25 %), D2 and D3 met, D4's slam bar met and its force bar missed by 0.7 N.
- **Round 3, the last door round** (approved by the user on 2026-11-27; `configs/door_v3_r3.yaml`, `door_v3_ppo_r3.yaml`): each seed's round-2 final continued with 35 % of training episodes on every open (left and out lids, springy and plain, and drawer opens), nothing else changed. **Fallback rule, fixed before round 3 trains:** if any seed's round-3 final checkpoint does worse on D1 on `door_dev_v2` than its round-2 final did (below 95 % where round 2 was at or above, or a kind × command cell below 90 % where round 2's were all at or above), every seed's policy is its **round-2** final checkpoint; otherwise every seed's policy is its round-3 final checkpoint. `door_final_v2` is still untouched.
- **Round 3 on `door_dev_v2`** (trained and evaluated at clean `2aab903`): **390, 397, 393 of 400** (97.5, 99.25, 98.25 %); kind × command worst cells 94, 98, 95 % (round 2: 91, 98, 94 %); slams 4, 7, 2; median peak force 20.3, 22.5, 19.2 N. **No seed is worse on D1 than in round 2, so the fallback rule does not apply: each seed's policy is its round-3 final checkpoint.** Pooled 98.3 % against `feel_v2`'s 99.5 % (1.2 points), 59 % fewer steps on the 1,174 pairs both complete, pooled median force 20.4 against 21.2 N. Dev read: D1, D2 and D3 met by every seed; D4's force bar met; D4's slam bar met by seeds 0 (exactly 1 %) and 2 and missed by seed 1 (7 of 400, 1.75 %). The fallback rule looked at D1 only, as written, so seed 1's slams are reported, not acted on.

### The door lock (2026-11-27)

- **The policy, per seed:** the final checkpoint of round 3, `runs/door_v3_ppo_r3_seed{0,1,2}/final_model.zip` with `final_vecnormalize.pkl`, task `door_v2` with `configs/door_v3_r3.yaml` as evaluated (no focus), trained at `2aab903` (sha256 prefixes: seed 0 `ab14febf6d0ef6e7` / `5f23ca90f6cbbb8c`, seed 1 `7d1dd5b472c3d5e6` / `95bff4d11c141957`, seed 2 `f181629723fd7e86` / `05c7ce0580120be6`; `env_config.yaml` `c1abf1ac7e6c09f8` for all three).
- **The baselines on the same episodes:** `feel_v2` and `camera` (and `nominal` and the expert for reference), as they ran on `door_dev_v2`.
- **The one-shot run, once:** `scripts/evaluate_door.py` on `door_final_v2` for each seed's locked policy and each script; reported per kind × command, steps, peak force and slams. A crashed job only is rerun alone.

### The door one-shot, as it came (2026-11-27, run once at `00fec20`, clean)

| `door_final_v2` | Seed 0 | Seed 1 | Seed 2 | `feel_v2` | `camera` | `nominal` | Expert (reference) |
|---|---|---|---|---|---|---|---|
| Success | 389 (97.25 %) | 397 (99.25 %) | 394 (98.5 %) | 394 (98.5 %) | 247 (61.8 %) | 133 (33.2 %) | 400 |
| Worst kind × command | 95 % | 98 % | 97 % | 95 % | 39 % | | 100 % |
| Median steps to success | 60 | 60 | 57 | 145.5 | 144 | 148 | |
| Median peak force | 17 N | 20 N | 16 N | 21.6 N | 6.2 N | 14 N | 8.5 N |
| Slams | 1 | 4 | 0 | 0 | 0 | 3 | 0 |

- **D1 met:** every seed above 95 % and every kind × command cell at 95 % or more.
- **D2 met:** exact McNemar against `camera`, p ≤ 2×10⁻³⁴ for every seed.
- **D3 met:** pooled 98.33 % against `feel_v2`'s 98.50 % (0.17 points); on the 1,162 episode pairs both complete, median 59 against 146 steps, **59.6 % shorter**. Paired against `feel_v2` per seed: p = 0.33, 0.51, 1.0 (no significant difference in success).
- **D4 met:** pooled median peak force 17.5 against 21.6 N; slams 1, 4 and 0 of 400 (seed 1 at the 1 % bar).
- All four door targets are met; v4.0's door missed its force bar (T4).

### D5, no forgetting, as it came (2026-11-27, reported, no bar)

The locked v4.1 door policies on `door_dev_v1` (run once at `8618474`, clean): **373, 387 and 391 of 400**, against v4.0's round 5 at 399, 394 and 400. Paired, lids only v4.0 handled / only v4.1: 26 / 0 (p = 3×10⁻⁸), 11 / 4 (p = 0.12), 9 / 0 (p = 0.004). The losses are mostly right-sliding lid opens. Median peak force 28.9, 40.9, 25.1 N (v4.0: 31.9, 30.7, 29.8 N); slams 1, 13, 0. v4.0's numbers on this set are flattering (its development set); v4.1 never trained on it. Results: `results/v4/door/runs_door_v3_ppo_r3_seed{0,1,2}_final_door_dev_v1.json`.

## Part III: the cell

**Compared on the same shifts:** the **learned cell** (learned door on A and B, learned insertion on all three testers) against the **scripted cell** (`feel_v2` door, search insertion), both with the real tester kinds (lid, drawer, pneumatic), inspection on the fly, 45 s tests. **Final shifts:** seeds 1001–1006, 30 modules each (180 modules; truths drawn per seed), run once, after both skills are locked. Development shifts use seeds 1–99.

| # | Check | Target |
|---|---|---|
| C1 | Throughput | judged modules per hour (PASS + FAIL) higher than the scripted cell's, pooled over the six shifts |
| C2 | Modules not tested | no more than the scripted cell's, pooled |
| C3 | Quality (reported, no bar) | escapes, false rejects, sort correctness against the hidden truth, peak nest force, failures by stage, robot time breakdown, tester utilization |

C2 is the cell-level form of the insertion's job: every module that will not seat goes to rework untested. The all-straight-down cell is reported beside both, as the naive reference.

### The learned cell, as built, and its development shifts (2026-11-27)

- **The learned insertion in the cell** (`control/test_cell.PolicyInsertion`): the cell runs the insertion environment itself, live on the cell's own scene (`InsertionEnv(cfg, scene=cell)`), with the run's own environment config as evaluated; the policy acts deterministically. From the same start it gives bit-identical observations, actions, outcome and final state to the environment's own episode (`tests/test_cell_learned.py`). Where the cell's start differs from the environment's (a real conveyor pick, nominal testers at 0.3 mm clearance, the cell's camera error, the aim's time counted) is written in [insertion_env.md](insertion_env.md) and holds for both cells.
- **The learned door in the cell:** the same hand-over as `feel_v2`'s; every hand-over in the development shifts fell inside the door policy's trained wide-start range.
- **Development shifts** (seeds 1–3, 30 modules, `results/v4/test_cell/v41_cell_dev/`): scripted 48.1, 48.6 and 50.7 judged modules per hour (pooled 49.1); learned seed 0 61.2, 58.7 and 61.2 (pooled 60.4); learned seeds 1 and 2 on shift 1: 60.3 and 61.8. No module untested in either cell; no door move failed.
- **Door forces in the cell, found in development:** the learned door pushes much harder than `feel_v2` at the cell's hand-overs, and differently per seed (median peak per move kind up to 59 N lid opens and 93 N drawer closes for seed 0, 86 N lid closes and 127 N drawer opens for seed 1, 54 N drawer opens for seed 2; `feel_v2` 3–16 N; maxima up to 162 N). The cell hands over from the same few poses every time, so each seed's habit there repeats. **The user decided (2026-11-27) to leave the hand-over unchanged** (a change would help some seeds and not others, untried, and would tune the cell after its development result) **and to report the door forces per seed and per move kind under C3.**
- **Rendering:** two development shifts under the X server died at once on an X error; the cameras now render offscreen with EGL, checked bit-identical to X (4 of 4 images, and a whole scripted shift's records).

### The cell lock (2026-11-27, approved by the user)

- **The cells,** all on seeds 1001–1006, 30 modules each, the planned testers (A lid, B drawer, C pneumatic), 45 s tests, `MUJOCO_GL=egl`, through `scripts/final_cell_v41.sh --all-policy-seeds --with-straight-down` at this commit (it refuses a dirty tree and existing results; `run_test_cell.py --final-shift` re-checks every locked policy's sha256):
  - **scripted:** `--door feel_v2 --insertion search`;
  - **learned, seed 0, 1 and 2,** each on all six shifts: `--learned S`, the locked door (`runs/door_v3_ppo_r3_seedS`, final) and the locked insertion (`runs/insertion_ppo_r2_seedS`, final), hashes as in the two locks above;
  - **straight-down** (reported, the naive reference): `--door feel_v2 --insertion straight_down`.
- **How C1 and C2 are read:** **each training seed's learned cell is judged separately** against the same scripted shifts (the project's rule: every seed judged on its own), pooled over the six shifts. All three seeds were chosen to run, so that no single seed is picked after the development results.
- **C3** is reported per seed, with the door's peak forces per move kind (lid and drawer, open and close) beside `feel_v2`'s.
- Run once. A crashed cell only is rerun (`--resume-after-crash`), never one with a result.

### The final cell shifts, as they came (2026-11-28, run once at `07aec4f`, clean)

Run by `scripts/final_cell_v41.sh --all-policy-seeds --with-straight-down` (EGL), every cell once, none crashed; scored by `scripts/v41_cell_report.py` (committed before any final result, pushed after the scripted cell's and before any learned cell's; unchanged). All integrity checks passed. Results: `results/v4/test_cell/v41_cell_final/`, the report `results/v4/test_cell/v41_cell_final_report.md` (and `.json`).

| Final shifts 1001–1006 (180 modules per cell) | Scripted | Learned seed 0 | Seed 1 | Seed 2 | Straight-down |
|---|---|---|---|---|---|
| **Judged modules per hour, pooled (C1)** | 47.7 | **55.4** (+16 %) | **60.4** (+27 %) | **60.0** (+26 %) | 42.0 |
| Shifts above the scripted cell (descriptive) | | 5 of 6 | 6 of 6 | 6 of 6 | |
| **Modules not tested, REWORK (C2)** | 4 | **0** | **0** | **1** | 31 |
| Escapes / false rejects (all from the scripted vision check) | 0 / 8 | 0 / 6 | 0 / 8 | 0 / 7 | 0 / 4 |
| Sorted correctly against the hidden truth (of judged) | 95.4 % | 96.6 % | 95.6 % | 96.0 % | 97.1 % |
| Insertion seated first try (median time) | 93.8 % (11.75 s) | 99.4 % (7.0 s) | 100 % (6.75 s) | 98.3 % (6.7 s) | 65.7 % (7.1 s) |
| Nest force median / max (the cell's reading) | 7.3 / 154.4 N | 10.6 / 25.9 N | 9.0 / 16.8 N | 10.4 / 22.1 N | 27.2 / 314.3 N |
| Operator interventions (besides tray swaps) | 1 | 2 | 0 | 3 | 13 |
| Tester utilization | 19.7 % | 23.4 % | 24.9 % | 24.9 % | 17.3 % |
| Door moves failed / slams | 0 / 0 | **10** / 0 | 0 / **13** | 0 / 1 | 0 / 0 |

- **C1 met by every seed:** pooled 55.4, 60.4 and 60.0 against the scripted cell's 47.7 judged modules per hour.
- **C2 met by every seed:** 0, 0 and 1 modules not tested against 4.
- **C3, reported:** no escapes in any cell; false rejects 6–8 per cell, all from the scripted vision check. The learned door's peak forces in the cell (median / max): seed 0 lid opens 65.2 / 308.1 N and drawer closes 86.1 / 226.6 N; seed 1 drawer opens 120.0 / 155.4 N, lid closes 75.7 / 102.5 N, 13 slams; seed 2 drawer opens 45.8 / 109.0 N; `feel_v2` 2.8–15.3 N medians. Seed 0's door failed 10 moves, all on shift 1004 (tester A blocked for the rest of it; 39.9 judged per hour on that shift).

*Corrected 2026-12-12 (found by the v4.2 cell's failure-recovery audit): seed 0's 10 failed door moves were not all on shift 1004. The result file (`results/v4/test_cell/v41_cell_final/learned_seed0_planned_n30_seeds1001-1002-1003-1004-1005-1006.json`) shows 2, 2, 2 and 4 failed moves in shifts 1001-1004, each blocking a tester for the rest of that shift. In each of those four shifts one module was left inside the blocked tester and counted as taken but not sorted, with no operator event; the cell had no branch to clear it. No result or verdict here changes: C1 and C2 count those four modules the same way either way; only C3's operator count would have been one higher per shift. v4.2 fixes the branch (the operator clears the module before the tester is blocked; [v4_2_cell.md](v4_2_cell.md) §17). Published results are not rerun.*

*Corrected 2026-12-18 (the 2026-12-12 correction above, checked against the same result file and the v4.1 controller, `src/polypanda/control/test_cell.py` at `v4.1`; both left as written): shift 1004's 4 failed moves blocked two testers, not one. Tester A was blocked at the shift's start, empty (its first two lid opens failed before any module was loaded), and tester B on module M1004-0008, whose test had not started (`not_running`) and whose drawer would not re-open to take it back (`take_back`). So seed 0 had 5 blocked testers (`summary.doors.testers_blocked`: 1001:TA, 1002:TA, 1003:TA, 1004:TA, 1004:TB) and 4 modules left inside: M1001-0015, M1002-0003 and M1003-0021 in A (each test started, its result never read) and M1004-0008 in B. Each has `sorted_to` null, and none has an operator event: the cell had no branch for it, and v4.1 gives an operator no simulated time, so no shift's clock (`kpis.shift_s`) holds an operator's time for them; each shift ended when the testers not blocked were done (`TestCellController.finished`). They count in `not_sorted` only: not judged (C1), not in `not_tested` (C2), and not in `operator_interventions` (C3; seed 0's 2 are M1004-0018, fallen at the FAIL bin, and M1005-0018, jammed in the nest). The report's C3 row is labelled "not sorted (operator cleared)" (`scripts/v41_cell_report.py`); for seed 0 that label is wrong for these 4 of its 6. No number or verdict changes.*

*Noted 2026-12-19 (the corrections above are left as written): 6 of seed 0's 10 failed door moves were caused by a controller bug, not by the door. v4.1's `open_tester` never released a tester's latch, so after a failed first lid open had pushed A shut and latched it again, the second attempt started latched; on B in shift 1004 both drawer opens started latched after its test faulted. Each of these 6 was `never_touched` at 0 N; the door's own misses were the 4 first lid opens on A. ~~Confirmed by replaying shifts 1001-1004 at `07aec4f` (not results).~~ No number or verdict changes; [results.md](results.md#v41-an-electronics-test-cell-a-learned-insertion-and-the-door-on-testers) has the details in its note of 2026-12-19.*

*Corrected 2026-12-19, later the same day (an audit of the write-up; the text above is left as written):* "caused by a controller bug" and "confirmed" are stronger than the record. The replays of shifts 1001-1004 at `07aec4f` are outside the repository, and `docs/v4_2_cell.md` section 21 calls the bug's part very likely. Read: 6 of seed 0's 10 failed door moves very likely started against a latch the controller never released, from replays outside the repository; each was `never_touched` at 0 N. No number or verdict changes.*

*Found after the release (2026-11-28, the v4.2 feasibility probes, [v4_2_probes.md](v4_2_probes.md)): the cell's scripted unload, used by every cell here, scripted and learned alike, pulls the module out of the nest jammed: in a probe of 150 unloads from the insertion environment's nests it cocked every module about 8°, pushed the nest past 30 N in 40 % of pulls and past the 50 N damage limit in 3–4 %, with the exact pose as with the camera estimate. The cell did not see it: it samples force every 50 ms and watches none during the unload. No result or verdict here changes (the unload is the same code in every cell, and every module still came out), but the cell's nest forces above cover the insertion only. A scripted compliant pull removes the jam (0 of 150, at most 9 N); it is v4.2's baseline for a learned extraction. (2026-11-29: built into the cell as an option, `unload="compliant"`, with a 2 ms force watch on every unload; the default stays this pull, bit for bit: [v4_2_unload.md](v4_2_unload.md).)*

## Not targets

- Picking, scanning, inspection and scheduling stay scripted; their numbers are reported in C3.
- The rigid grasp assist (no give in the fingers) is kept for consistency with v4.0 and stated beside every insertion result.
- Clearances below 0.25 mm are not claimed (Phase 0).
