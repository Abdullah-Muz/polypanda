# v4.2 the unload skill: development round 2

*Branch `v42-unload-r2` (from `v42-unload-r1` `8018ec7`), 2026-12-08. Round 2 of at most 3 for the unload ([v4_2_targets.md](v4_2_targets.md) sections 4.3 and 5). Round 1 is spent: it is the one-seed run `cell_unload_r1_pilot_seed0` ([v4_2_unload_r1.md](v4_2_unload_r1.md); the user, 2026-12-08). Round 2 makes the three changes recommended there (section 6), as the user decided on 2026-12-08. **Its pilot is judged on training-stream validation and probes only, never on `unload_dev_v1`.***

## 1. Why a round 2

Round 1 unloaded 125/200 on the dev set ([v4_2_unload_r1.md](v4_2_unload_r1.md) sections 4-5):
- **The drawer was 0/67.** The curriculum's hover starts put the wrist at the commanded yaw, so the drawer's 90° turn was trained only from carry starts, about 5 % of episodes. The policy never learned it.
- **7 episodes went over 50 N.** Each was a 2 ms spike as the fingers closed on a hand still moving down, before the grip held.
- **1M steps was too few.** The curriculum reached the carry start only at about 900k.

## 2. The three changes (the user, 2026-12-08)

### 2.1 The hover starts are part-turned (`train_hover_turn`, training only)

A new `CellUnloadConfig.train_hover_turn`. The reverse curriculum's hover starts (the open hand h ≥ 0 over the grip point) put the wrist at a yaw drawn uniformly between the carry start's yaw and the commanded grasp's. Before, they put it at the commanded yaw. The drawer's turn is now trained from every height, not only from the carry start.
- **Held starts** (h < 0) still grip at the commanded yaw.
- **The draw** is one `np_random.uniform()` per curriculum start, taken only when the option is on, so round 1's env draws exactly as before.
- `for_evaluation` turns it off: validation, probes and evaluation start at the carry posture as before.

### 2.2 The grip's stillness rule (`action.grip_speed` 0.015 m/s)

**First, the check the user asked for: does the speed-matched script already obey such a rule?** `probes/ur2_grip_speed.py` measured the TCP's linear speed when the grip cycle starts. The episodes are 300 training-stream draws (reset seeds 800000+, the carry start; not an evaluation set). Results are in `results/v4/v42_unload_r2/grip_speed_*.json`.

| At the grip's start | TCP speed, median / p90 / max | p99 | TCP over the grip point | Over 50 N (2 ms) |
|---|---|---|---|---|
| The script, the cell's camera (300) | 4.97 / 5.62 / **5.89 mm/s** | 5.83 | −1.65 mm (median) | 0 |
| The script, the training-only stretch camera (300) | 4.97 / 5.61 / **5.91 mm/s** | 5.84 | −1.66 mm | 0 |
| Round 1's policy (final), the cell's camera (200 that gripped) | 68.9 / 87.2 / 98.2 mm/s; **lowest 26.4** | 96.8 | +17.7 mm | **13**, gripping at 43-89 mm/s, every peak inside the grip cycle |

- **The script starts every grip nearly still**, at 6 mm/s at most in 600 episodes. It moves at that speed because it settles at the centre first.
- During the 0.6 s cycle its hand moves up to 27-32 mm/s (p90 14-26 mm/s), while the fingers close on the module. So a rule over the whole cycle would bind the script, and I did not impose one.
- **The rule:** a grasp cycle starts only if the TCP moves at **at most 15 mm/s**. Otherwise the action is refused and counted (`grip_moving`); the policy may ask again. 15 mm/s is about 2.5× the script's highest speed, and under every grip round 1's policy made (lowest 26 mm/s; its spikes came from grips at 43-89 mm/s). At 15 mm/s the hand moves 0.75 mm per control step.
- **The speed:** MuJoCo's TCP site velocity (`CellUnloadEnv.tcp_speed`). On a Panda this is the joint encoders' velocities through the arm's Jacobian. The policy observes its joint velocities.
- **It is a fair action-layer condition for both actors:**
  - The script never meets it on the training stream (0 refusals in 600).
  - **On `unload_dev_v1` the script under round 2's env gives its committed rows exactly**: 200/200, every outcome field identical, 0 refusals (`evaluate_unload_policy_dev.py --check-script --env configs/cell_unload_r2.yaml`, `results/v4/v42_unload_r2/script_check_r2_env_unload_dev.json`). Running the script on the dev set is its baseline run, as before. So round 2's policies are paired with the same script rows as round 1's.
- So the fallback (a stronger, lower-threshold pre-grasp force cost) was not needed.
- **What the rule does not do:** it does not hold the hand still during the cycle, because the script's own hand moves then. A policy could stop, start the grip, and move on. The pilot's gate watches for spikes.

### 2.3 2M steps

`configs/cell_unload_ppo_r2.yaml` is round 1's PPO exactly (4 envs × 1024, learning rate 1e-4, 256×256, log std −1.6 for the hand, **−1.0 for the grip, still free**), with 2M steps and the round-2 env. Validation runs every 100k on 60 fixed training-stream episodes; checkpoints every 100k.

### 2.4 Everything else as round 1

`configs/cell_unload_r2.yaml` is `cell_unload_r1.yaml` plus `action.grip_speed: 0.015` and `train_hover_turn: true`. Everything else is unchanged: `fast_scripts`, the training-only stretch camera, the reverse curriculum (15 % carry starts, ×1.5 at over 70 %), the reward, the 15 s budget, the 10 mm-per-step cap, torque scale 5, the speed limits and the 50 N limit.

### 2.5 Tests and checks

- **`tests/test_unload_r2.py`** (8 tests):
  - round 2's env is round 1's plus the two changes, and the defaults (the env as built, round 1) have neither;
  - `for_evaluation` drops the turn and keeps the rule;
  - round 2's PPO is round 1's at 2M;
  - the hover starts are part-turned at the drawer in training only, while held starts and evaluation are not;
  - the turn lies between the carry yaw and the grasp's;
  - a moving grip is refused under round 2 (taken under round 1), and the same request is taken once the hand is still;
  - the script's grip is never refused;
  - the dev evaluator's script check passes in round 2's env.
- With `tests/test_unload_r1.py`, `tests/test_unload_dev_eval.py`, `tests/test_cell_unload.py`, the unload tests of `tests/test_v42_sets.py` and the unload equivalence test of `tests/test_cell_actors.py`: **all pass**. `ruff check .` passes.
- **The cell is untouched:** the defaults are unchanged (`grip_speed` None, `train_hover_turn` False), so round 1's env, the live `PolicyUnload` and the equivalence test are as before. The only new outcome field is the `grip_moving` count, which is 0 without the rule.

## 3. The round-2 pilot: plan and go / no-go (written before it runs)

**The run:** seed 0 of `configs/cell_unload_ppo_r2.yaml` at its full 2M steps, run `cell_unload_r2_pilot_seed0` in main's `runs/`, from this worktree (its own venv), detached. It launches only once the pick's round-3 seeds 0 and 1 have finished training. Logs: `~/scratch/logs/v42_unload_r2/`. **Judged only on training-stream validation and probes; `unload_dev_v1` is not touched by the pilot.**

**The probes** (`probes/ur2_pilot_reading.py`, the final checkpoint, deterministic, the evaluated carry start, the cell's camera). Each episode is a training-stream draw (`env.reset(seed=s)`), run by the policy and by the speed-matched script on the same draw:
- **A:** 100 episodes, all testers, reset seeds 730000-730099.
- **B:** 30 episodes at the drawer only (TB), reset seeds 740000-740029.

**GO to the three round-2 seeds if all of:**
1. **Validation:** at least **58/60** at each of the last two validations (1.9M and 2M), with no episode over 50 N at either.
2. **The drawer from the carry start:** probe B at least **29/30**.
3. **No 2 ms spike over 50 N:** none in probe A or probe B (130 episodes), beside item 1's validations.
4. **Reliable and faster than the script, on probe A:**
   - at least 99/100, and not significantly more failures than the script (exact McNemar);
   - the paired median time (policy − script, over the episodes both succeed on) at most −0.5 s, its 95 % bootstrap interval wholly below 0.

**Otherwise: NO-GO.** I stop, diagnose from the checkpoints on training-stream probes, and report. Round 3 is not spent.

**The step count (read, not gated):**
- **2M is right** if validation first reaches 58/60 by 1.4M, and the median steps to success at 2M is within 5 steps of 1.6M's.
- **Otherwise noted** for the user: still improving, or reached late.

**On GO (the user has approved it): the three round-2 seeds.** Runs `cell_unload_r2_seed{0,1,2}`, the same config. Seeds 0 and 1 run together, then seed 2, as the pick's seeds run. Each is followed by its final checkpoint on `unload_dev_v1` (`scripts/evaluate_unload_policy_dev.py`, paired with the script's committed rows), then a report.
- Runs are deterministic per seed, so seed 0 should repeat the pilot exactly. It is run anyway, as decided, which also checks that.

**Recorded beside it, no bar:** U3 (the nest-force p90 against the script's), the refused moving grips, the tilt in the hand, the curriculum's height over training, wall time and memory.

### 3.1 The module's place in the hand at the hand-off (measured, no gate; the user, 2026-12-08)

**Why.** The cell check found that the locked learned place fails when the module sits more than about 3 mm off-centre in the hand while the cell believes it is centred:
- seed 0 placed 2/14 when off by more than 3 mm;
- every place succeeded within ±2 mm;
- the compliant-pull unload left 4.4 mm in 1 of 10 hand-offs.

So the unload's evaluations now report where each successful unload leaves the module. This is reporting only: no gate and no target change.

**What is measured.** At the episode's end (the carry posture, where the unload hands the module to the cell), the module's centre in the TCP frame is kept in each row as `in_hand_mm` = [x, y, z]:
- x is along the pads;
- y is across them, the fingers' closing axis;
- z is along the fingers, the hand's axis.

The cell's belief is the module centred, with its centre at the TCP, so each value is the true place against the belief.

**What the summary gives.** `in_hand_summary` reads the successful unloads and gives:
- per axis: the signed median, the p50/p90/max of the absolute value, and the count over 3 mm;
- the distance off the hand's axis, hypot(x, y): the cell check's measure and the outcome's `offset_mm`;
- the count over 3 mm along the pads or the fingers;
- the tilt in the hand;
- the episodes over 3 mm.

**Where it is reported:**
- `scripts/evaluate_unload_policy_dev.py`, used in the seeds' dev evals. It reports for the policy and for the paired script. The committed script rows lack the per-axis split, so the evaluator reruns the script on the same episodes in the same env. The rerun rows must equal the committed ones (`script_rerun_rows_differ`), and the pairing still uses the committed rows.
- `probes/ur2_pilot_reading.py`, in the pilot's probes A and B, for both actors.

**A smoke run on round 1's pilot (3 dev episodes, not a reading).** The script left the module within 0.9 mm along the pads and about −1.6 mm along the fingers. Round 1's policy (2 successes, plus 1 probe episode) left it 0.5–5.7 mm along the pads and 6–13 mm along the fingers. Its grip window (−5..+20 mm about the believed centre) allows such grasps, and round 2 keeps that window. Tests: `tests/test_unload_dev_eval.py` (the summary on made-up rows; the check run's split agrees with the outcome's `offset_mm` and `height_mm`).

## 4. The pilot's reading (2026-12-09): NO-GO

**The run.**
- **Steps and git:** `cell_unload_r2_pilot_seed0`, 2M steps, git 8de2563.
- **Timeline:** started 2026-12-08 15:22:44 and ended 2026-12-09 10:50:44 (exit 0). It was frozen by the user's pause from 19:07:59 to 10:24:39, so its compute was about 4 h 11 min.
- **Memory:** 646 MB at most.
- **Probes:** probes A and B ran after training (git 23bea20, with the in-hand measure).
- **Not touched:** `unload_dev_v1`.

| Gate item (section 3) | Bar | Pilot | Met |
|---|---|---|---|
| 1. Validation at 1.9M and 2M | ≥ 58/60, none over 50 N | **0/60 and 0/60** (all 20 validations 0/60, every failure `not_held`) | no |
| 2. Probe B, the drawer from the carry start | ≥ 29/30 | **0/30** (script 30/30) | no |
| 3. No 2 ms spike over 50 N in probes A and B | 0 | 0, but only because the policy never gripped (peak nest force 0.25 N) | vacuous |
| 4. Probe A: ≥ 99/100, McNemar, paired median ≤ −0.5 s | | **0/100** (script 100/100, 5.9/7.7/7.8 s); no paired episodes | no |

- **The step-count read:** validation never reached 58/60, so the 2M question can't be read.
- **The in-hand measure:** the policy had no successes to measure. The script on the same draws left the module within 2.3 mm along the pads and −1.2 mm (median) along the fingers. None of the 130 was over 3 mm (`pilot_probe_A.json`, `pilot_probe_B.json`).

**So: NO-GO.** The three round-2 seeds are not run, and round 3 is not spent.

### 4.1 Diagnosis: the reverse curriculum stalled at 25-38 mm

**Where the curriculum got to.** From the carry start (280-290 mm over the grip point) the policy never descends into the grip window. Every validation and probe episode ends `not_held` at the 15 s budget. It never trained from there, because the curriculum stalled:

| | Raised to 25 mm | Then | Reached 0.3 m (the carry start) |
|---|---|---|---|
| Round 1 | 170k | raised every 30-210k steps | 978k |
| Round 2 | 421k | **stuck at 25 mm until 1.34M, then at 38 mm until 2M** | never |

**Why it stalled.** The raise needs a 100-episode success rate over 70 %. Round 2's windows sat at 0.49-0.67 for 1.6M steps.
- The rate counts the held starts and the hover starts. The carry starts (15 %) are logged apart and never count.
  - *Corrected 2026-12-09:* the first version of this section said the carry starts count. They don't (`ReverseCurriculumCallback`, `curriculum.jsonl`'s `episodes`). The conclusion stands; the arithmetic below is the corrected one.
- The starts are drawn uniformly from −15 mm (held) to `high`. So the held starts, about 90 % successful, are 75 % of the window at 5 mm, 37 % at 25 mm and 28 % at 38 mm.
- So the hover starts' own bar for a raise moves with `high`: about 0.1 at 5 mm, 0.58 at 25 mm, 0.62 at 38 mm, 0.68 at 192 mm.
- Round 1's hover starts rose at 0.50-0.70 of their own. At 25 mm round 1 also waited 145k steps (hover 0.35-0.56) before a window at 0.69 raised it.
- Round 2's hover starts ran at about 0.40 at 25 mm and 38 mm (0.15-0.63 per window) for 1.6M steps (`pilot_curriculum.jsonl`).

**The probes behind this.** `probes/ur2_diag.py` runs training-stream draws, reset seeds 760000+, from fixed start heights. It switches round 2's two changes apart, with the policy deterministic or sampled as in training (`pilot_diag_*.json`). The decisive ones are 60 sampled episodes per case at 10 and 25 mm:

| Policy, sampled | Hover start | Stillness rule | 10 mm | 25 mm | Over-50 N failures (10 / 25 mm) |
|---|---|---|---|---|---|
| Round 2, 2M | at the commanded yaw | on (as evaluated) | 40/60 | 40/60 | 1 / 5 |
| Round 2, 2M | at the commanded yaw | off | 38/60 | 34/60 | 0 / 2 |
| Round 2, 2M | **part-turned (as trained)** | on (as trained) | **33/60** | **28/60** | **13 / 15** |
| Round 2, 2M | part-turned | off | 37/60 | 33/60 | 13 / 13 |
| Round 1, 300k (at 25 mm, about to rise) | at the commanded yaw | off (as trained) | 31/60 | 31/60 | 0 / 5 |
| Round 1, 300k | at the commanded yaw | on | 29/60 | 22/60 | 3 / 13 |
| Round 1, 300k | part-turned | off | 27/60 | 20/60 | 13 / 19 |

1. **The part-turned hover starts are the main cost in training.**
   - From a turned start the policy often closes before the wrist has finished its turn: 3-5° off the commanded yaw at the first grip, against 0.2-1° from an unturned start.
   - The grip or the pull then goes over 50 N (`damage`): 13-15 of 60 against 1-5 of 60.
   - Round 2's training hover starts run at 28-33 of 60, about 50 %, which matches its curriculum bins.
2. **The stillness rule costs little under training's sampled actions:**
   - round 2's policy: 40 of 60 with the rule against 38 and 34 without;
   - round 1's policy, which never trained under the rule: −2 and −9 of 60.
   - It shows deterministically at the frontier: round 2's policy at 25 mm makes 10/20 with the rule against 17/20 without. 17 of the 20 episodes ask to close while moving (median 13 refusals, about 21 mm/s).
   - It did what it was for: the policy learned to grip still (its lowest speed in the window was 5-6 mm/s).
3. **The 70 % rule was marginal already in round 1.** Round 1's 300k policy made only 31/60 from these starts in this env, yet its curriculum rose. So the reverse curriculum's raise leaves a few points of margin, and the hover starts' bar rises as the held starts' share falls. Round 2's turned hover starts (and the rule's smaller cost) took them away, and the hand never reached the carry start, so the turn from carry was never learned either.

The data doesn't show that the stillness rule itself prevents a good unload. The failed piece is the training schedule: part-turned starts low over the module, under a raise rule whose bar for the hover starts climbs with `high`.

### 4.2 For the user (round 3 not spent; nothing changed)

Round 3 would need decisions that are the user's. Options seen in the data, none tried:
- **Turn only where there is room to turn:**
  - draw the hover's yaw share only above some height (the drawer's 90° turn is made while descending from the carry height); or
  - scale the turn with the start height; or
  - refuse a grip while the wrist is more than a few degrees off the commanded yaw (an interlock like the stillness rule, checked first against the script).
- **A raise rule that reads the starts it raises:** the hover starts' own rate, with the held and carry starts kept apart.
- **The stillness rule could stay:** under sampled actions the trained policy grips still, and its cost is small.

Whether the pilot counts as spending round 2 is the user's to record. (The user recorded it on 2026-12-09: a pilot, not a round; section 5.1.)

**Files:** `results/v4/v42_unload_r2/`:
- `pilot_validation_cells.jsonl`, `pilot_curriculum.jsonl`, `pilot_chain.log`, `pilot_time.txt`;
- `pilot_probe_A.json`, `pilot_probe_B.json`;
- `pilot_diag_*.json`: the deterministic probes, the sampled ones at n = 20 and n = 60, round 1's 300k policy, and the refusal speeds.

## 5. The user's decision (2026-12-09) and pilot 2

### 5.1 Pilot 1 was a pilot, not a round

**Decided by the user on 2026-12-09:** the failed run `cell_unload_r2_pilot_seed0` (section 4) **counts as a pilot, not a round**.
- **Why:** it was judged on training-stream validation and probes only, and `unload_dev_v1` was never read for it. This follows the pick's precedent for failed pilots.
- **So round 2 is still open.** The unload has two rounds left (2 and 3), and dev is untouched since round 1.
- **The targets note:** dated, in `docs/v4_2_targets.md` §4.3. No target changed.

The user approved **pilot 2** with two changes. On its GO, the user approved the three round-2 seeds, each followed by a dev eval with the in-hand offset report. On its NO-GO, the diagnosis is committed and nothing more is started without asking.

### 5.2 The two changes (configs, training only)

The new files:
- `configs/cell_unload_r2p2.yaml` is `configs/cell_unload_r2.yaml` with the two changes below.
- `configs/cell_unload_ppo_r2p2.yaml` is `configs/cell_unload_ppo_r2.yaml` with that env.

The stillness rule (`action.grip_speed` 0.015 m/s), the reward, the budget, the PPO settings and the 2M steps are unchanged. As evaluated (`for_evaluation`), pilot 2's env is pilot 1's: both changes act in training only (a test checks it).

**(a) The raise reads the hover starts' own success rate** (`curriculum.raise_on: hover`, `raise_above: 0.5`).
- **The rule:** the curriculum decides after 100 hover starts (h ≥ 0), raising `high` ×1.5 if over 50 % succeed and lowering it below 20 %. The held starts are logged (the bins, `all_success_rate`) but don't count, and the carry starts never did.
- **Why:** under the all-episode rule the held starts' share falls as `high` grows (section 4.1). The hover starts' bar therefore rose from about 0.1 at 5 mm to 0.58 at 25 mm, 0.62 at 38 mm and 0.68 at 192 mm. A rule on the hover starts alone holds one bar at every height.
- **Why 0.5:** it is the lowest hover rate at which round 1's curriculum rose: its 11 raises came at hover rates 0.50, 0.55, 0.50, 0.55, 0.69, 0.64, 0.69, 0.68, 0.69, 0.66, 0.70. So it is never stricter than the rule that brought round 1 to the carry start, and it is the middle of the "good starts" band of Florensa et al. (2017).
- **What it costs:**
  - early on, 100 hover starts take about 4 times the episodes of a 100-episode window (at 5 mm only a quarter of the starts hover);
  - at the upper heights it raises at about 0.5, where round 1 waited for about 0.68;
  - the carry starts (15 %) still train the carry start throughout.
- **The default** stays `all`, so every other env and pilot 1's config are unchanged (tests).

**(b) The turned hover starts only from 50 mm up** (`train_hover_turn_min: 0.05`).
- **The rule:** hover starts under 50 mm over the grip point start at the commanded yaw, as round 1's. From 50 mm up the wrist is part-turned as in pilot 1, its share drawn uniformly between the carry yaw and the grasp's.
- **Why a minimum height rather than a turn scaled with height:**
  - the damage was measured at the low heights: at 10 and 25 mm, turned starts led to grips 3-5° short of the turn and 13-15 of 60 over 50 N, against 1-5 of 60 unturned (section 4.1);
  - the policy grips short whatever share of the turn is left, so a scaled turn would still leave small turns at 10-38 mm, the stall band;
  - below the threshold, a minimum height gives exactly round 1's starts plus the stillness rule, the schedule that got round 1 from 25 to 57 mm in about 250k steps.
- **Why 50 mm:**
  - it is above the stall band (the curriculum's 25 and 38 mm stages) and 30 mm above the grip window's top (+20 mm), 3 steps of descent at the 10 mm cap;
  - on the curriculum's ×1.5 ladder (38 → 57 → 85 → 128 → 192 → 288 mm), turned starts first appear at the 57 mm stage, as a small share of the hover starts (50-57 mm, about 12 %). Their share then grows to about 41 % at 85 mm, 74 % at 192 mm and 83 % at 288 mm, so the drawer's turn is trained from every height where there's room, approaching the carry start.
  - **Thin evidence above 50 mm:** pilot 1's policy at 50 mm, sampled, made 11/20 from turned starts (2 over 50 N) against 5/20 unturned. That is n = 20, from a policy never trained there. The threshold rests on where the damage and the stall were measured, not on a measurement above it.
- **The draw:** the share is still drawn for every hover start and dropped under 50 mm, so pilot 2's random stream is pilot 1's.

**Tests** (`tests/test_unload_r2p2.py`, 7):
- the configs are pilot 1's plus the two changes, and the evaluated envs are equal;
- the turn is absent at 25 mm and present at 80 mm (the drawer);
- the hover-only raise: held and carry starts don't count, it decides after `window` hover starts, exactly 50 % stays, under 20 % lowers;
- the all-episode rule is unchanged;
- a bad `raise_on` is refused.

With `tests/test_unload_r2.py`, `test_insertion_r2.py`, `test_unload_dev_eval.py`, `test_unload_r1.py` and `test_cell_unload.py`, 70 tests pass, and `ruff check .` passes. An 8k-step training run of `configs/cell_unload_ppo_r2p2.yaml` runs, and its run's `env_config.yaml` carries both settings.

### 5.3 Pilot 2's plan and go / no-go (written before it runs)

**The run:** seed 0 of `configs/cell_unload_ppo_r2p2.yaml`, 2M steps, run `cell_unload_r2p2_pilot_seed0` in main's `runs/`, from this worktree (its own venv), at a clean commit.
- **Launch:** detached (`setsid -f`), run once, behind a marker file.
- **Logs:** `~/scratch/logs/v42_unload_r2/` (`pilot2*`).
- **Judged only on training-stream validation and probes; `unload_dev_v1` is not read for a pilot.**

**The probes:** as pilot 1's, on the same draws (`probes/ur2_pilot_reading.py`, the final checkpoint, deterministic, the evaluated carry start, the cell's camera; each draw run by the policy and by the speed-matched script):
- **A:** 100 episodes, all testers, reset seeds 730000-730099;
- **B:** 30 at the drawer, reset seeds 740000-740029.

**The gate is pilot 1's (section 3), unchanged. GO to the three round-2 seeds if all of:**
1. **Validation:** at least **58/60** at each of the last two validations (1.9M and 2M), with no episode over 50 N at either.
2. **The drawer from the carry start:** probe B at least **29/30**.
3. **No 2 ms spike over 50 N:** none in probe A or probe B (130 episodes), beside item 1's validations.
4. **Reliable and faster than the script, on probe A:**
   - at least 99/100, and not significantly more failures than the script (exact McNemar);
   - the paired median time (policy − script, over the episodes both succeed on) at most −0.5 s, its 95 % bootstrap interval wholly below 0.

**No part of the gate is made meaningless by the changes.**
- Both changes act in training only. Validation and the probes start from the carry start in the evaluated env, which is pilot 1's.
- Item 3 is vacuous only if the policy never grips (as in pilot 1). In that case items 1, 2 and 4 fail anyway.

**Otherwise NO-GO:** I commit the diagnosis (training-stream probes only) and stop. Pilot 3 is not started without asking.

**Read, not gated:**
- the step count, as pilot 1's (58/60 by 1.4M; the median steps at 2M within 5 of 1.6M's);
- the curriculum: when it reaches the carry start (0.3 m), and its hover rate at each stage;
- U3, the refused moving grips, the tilt, and the in-hand offsets at the hand-off for the policy and the script (probes A and B).

**On GO** (the user approved it on 2026-12-09):
- **Runs:** `cell_unload_r2_seed{0,1,2}` of `configs/cell_unload_ppo_r2p2.yaml`; 0 and 1 together, then 2.
- **After each:** its final checkpoint on `unload_dev_v1` with `scripts/evaluate_unload_policy_dev.py`, paired with the script's committed rows, with the in-hand offset report (the script rerun on the same episodes).
- **Report:** the round's dev results.

### 5.4 Pilot 2's reading (2026-12-09): GO

**The run.** `cell_unload_r2p2_pilot_seed0`, git 376f5c6, 2M steps. It started 13:18:19 and ended 15:45:05 (exit 0), 2 h 27 min, 649 MB at most. Probes B and A finished at 15:48:19. `unload_dev_v1` was not read.

**The gate (section 5.3), applied as committed:**

| Item | Bar | Pilot 2 | Met |
|---|---|---|---|
| 1. Validation at 1.9M and 2M, none over 50 N | ≥ 58/60 at each | **58/60** (TB 12/14; 2 cocked, 0 damage) and **60/60** (0 damage) | yes |
| 2. Probe B, the drawer from the carry start | ≥ 29/30 | **30/30** (script 30/30) | yes |
| 3. No 2 ms spike over 50 N in probes A and B | 0 of 130 | **0** (4 over 30 N in A, 6 in B; the script 0 over 50) | yes |
| 4a. Probe A reliable | ≥ 99/100, McNemar not worse | **99/100** (1 jammed at TB); McNemar p = 1.0 (1 vs 0) | yes |
| 4b. Probe A faster | paired median ≤ −0.5 s, 95 % CI below 0 | **−1.50 s**, CI [−1.55, −1.45] (n = 99; TA −1.45, TB −1.75, TC −1.50) | yes |

**GO.** As approved on 2026-12-09, the three round-2 seeds follow (section 5.3).

**The validation history (training stream, 60 episodes each):**

| Steps | 600k | 700k | 800k | 900k | 1.0M | 1.1M | 1.2M | **1.3M** | 1.4M | 1.5M | 1.6M | 1.7M | **1.8M** | 1.9M | 2.0M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Successes | 3 | 18 | 37 | 46 | 51 | 53 | 60 | **50** | 54 | 59 | 60 | 56 | **44** | 58 | 60 |
| Over 50 N (damage) | 3 | 11 | 10 | 6 | 4 | 6 | 0 | **7** | 2 | 1 | 0 | 2 | **5** | 0 | 0 |

- **Zero until 600k,** while the curriculum climbed to the carry start.
- **Two dips:**
  - 1.3M: 50/60 (7 damage, 3 jammed);
  - 1.8M: 44/60 (11 cocked, 5 damage; the drawer 6/14).
- **Every other checkpoint from 1.2M on is 54-60.**

The gate reads the last two checkpoints, and both pass. But the dips show the policy is not settled late in training, and a seed's final checkpoint could land on one. That's a risk for the seeds' dev reads, recorded here, not a gate item. (Pick round 3 decayed its learning rate to zero for this kind of late swing. Nothing is changed here.)

**The curriculum.** Raised by hover rates from 5 mm at 212k to the carry start (0.3 m) at 785k. Its 11 raises came at hover rates 0.52-0.60. Pilot 1 never got past 38 mm. In training the carry starts' success rose from 0.21 at 785k to 0.48 at 1.0M, 0.63 at 1.6M and 0.79-0.83 at 1.8M.

**The step count (read, not gated):**
- 58/60 was first reached at 1.2M (60/60), within 1.4M;
- the median steps to success at 2M were 80, against 84 at 1.6M, within 5;
- **so 2M is right** by the section 3 rule.

**Recorded beside it, no bar:**
- **U3 (nest-force p90) is not gentler:** 1.19× the script's in probe A (25.5 vs 21.5 N) and 1.82× in probe B (35.0 vs 19.2 N), both intervals above 0.
- **The stillness rule refused at least one moving grip in every probe episode** (100/100 and 30/30). The policy asks to close while moving, the rule refuses, and it grips once still. So the policy relies on the interlock (a measurement).
- **Tilt in the hand:** 0.48 / 0.72 / 2.10° in probe A (the 2.10 is the jammed episode).
- **The module's place in the hand at the hand-off, against the cell's belief** (centred at the TCP):

| Probe | Actor | Along the pads: median, \|p50/p90/max\|, over 3 mm | Along the fingers: median, \|p50/p90/max\|, over 3 mm | Over 3 mm on either axis |
|---|---|---|---|---|
| A (99 successes) | policy | −1.2 mm; 1.3/3.6/5.4; **17** | **+4.7 mm**; 4.7/7.3/9.4; **87** | **88/99** |
| A (100) | script | 0.0 mm; 0.7/1.6/2.3; 0 | −1.3 mm; 1.3/1.7/2.3; 0 | 0/100 |
| B (30) | policy | −2.3 mm; 2.3/3.9/5.2; **9** | **+4.7 mm**; 4.7/7.3/8.2; **28** | **28/30** |
| B (30) | script | −0.1 mm; 0.6/1.3/2.3; 0 | −1.2 mm; 1.2/1.3/1.3; 0 | 0/30 |

- The policy grips the module about 4.7 mm off along the fingers (the grip window allows −5 to +20 mm), and 17 % of its unloads are over 3 mm along the pads.
- The script stays within 2.3 mm on both axes.
- The cell check found the locked learned place failing beyond about 3 mm off-centre. If the cell keeps believing the module centred, this hand-off would hurt the place.
- This is measurement only, as decided, and it goes to the user with the seeds' dev results.

**Files:** `results/v4/v42_unload_r2/`: `pilot2_validation_cells.jsonl`, `pilot2_curriculum.jsonl`, `pilot2_probe_A.json`, `pilot2_probe_B.json`, `pilot2_chain.log`, `pilot2_time.txt`.

## 6. Round 2's seeds on `unload_dev_v1`

**Read on 2026-12-10, after the lock rule was committed** (`docs/v4_2_targets.md` §4.3, 37e56d6).
- Seeds 0 and 1 were read first, while seed 2 was still training. The section was provisional until then.
- Seed 2 was added once it was read (6.5).
- **Round 2's outcome: no lock** (6.1).

**The runs:**
- `runs/cell_unload_r2_seed{0,1}`, from `configs/cell_unload_ppo_r2p2.yaml`.
- Trained at `468545b`, together, from 15:53 on 2026-12-09 (2 h 45 min and 2 h 37 min, about 650 MB each).
- Final checkpoints:
  - seed 0: model `56115340d7ee54c6`, vecnormalize `636ee3126cf1dee9`;
  - seed 1: model `1e7ca29d71d1ae69`, vecnormalize `6e5883934837cbf9`.

**The dev eval:**
- `scripts/evaluate_unload_policy_dev.py`, `@final`, deterministic, at `00161fd`, run by `launch_seeds.sh` after each seed's training.
- Paired with the script's committed rows. The script's rerun on the same episodes gave rows identical to the committed ones, for both seeds (`script_rerun_rows_differ` empty).
- **Seed 0 repeats pilot 2 exactly:** the same config and seed, and every one of its 20 validations equals pilot 2's.

### 6.1 The lock rule's part (a): U1 on dev

| Seed | Success (Wilson 95 %) | Failures | Allowed | McNemar (policy only / script only, p) | **U1.met** | Dev read |
|---|---|---|---|---|---|---|
| 0 | **198/200** (96.4-99.7 %) | 1 over 50 N (TA, 52.4 N at 1.85 s, in the grip), 1 jammed (TB, stretch 2.23 mm) | 2 | 2 / 0, p = 0.50 | **yes** (at the limit) | win (U2) |
| 1 | **192/200** (92.3-98.0 %) | 5 not held at the 15 s budget (TB 3, TC 2; never gripped), 3 over 50 N (TB, 51.7, 71.2, 75.3 N at 2.3-2.5 s, in the grip) | 2 | 8 / 0, p = 0.0078 | **no** | miss |
| 2 | **198/200** (96.4-99.7 %) | 1 over 50 N (TB, 78.7 N, before the module was held; the episode ended at 6.3 s), 1 jammed (TB, stretch 2.21 mm, tilt 1.95°) | 2 | 2 / 0, p = 0.50 | **yes** (at the limit) | win (U2) |

By tester:
- seed 0: TA 66/67, TB 66/67, TC 66/66;
- seed 1: TA 67/67, TB 61/67, TC 64/66;
- seed 2: TA 67/67, TB 65/67, TC 66/66.

The script made 200/200.

**So part (a) of the lock rule already fails:** seed 1 misses U1.
- By the rule, round 2 locks nothing and no one-shot runs, whatever seed 2 and the replay show.
- Seed 2 and the replay are still read and recorded.

**Round 2's outcome (with seed 2 read, 2026-12-10): no lock.**
- Seeds 0 and 2 meet U1, both at the limit (2 failures each). Seed 1 misses it (8 failures; McNemar 8/0, p = 0.0078).
- Under rule 37e56d6, part (a) needs every seed, so round 2 locks nothing and no one-shot runs.
- Round 3, the last round, goes ahead under its own rule (0713235, amended 2026-12-10; `docs/v4_2_unload_r3.md`).

### 6.2 Recorded beside it (no bar): U2, U3, the rest

| | Seed 0 | Seed 1 | Script |
|---|---|---|---|
| U2: paired median time, policy − script (95 % CI) | **−1.55 s** (−1.60, −1.50), n = 198; TA −1.50, TB −1.75, TC −1.53 | **−1.50 s** (−1.55, −1.45), n = 192; TA −1.50, TB −1.55, TC −1.50 | |
| Time p50 / p90 / max | 4.40 / 6.10 / 6.40 s | 4.40 / 7.86 / 15.0 s | 5.95 / 7.70 / 7.80 s |
| U3: nest-force p90 (ratio to the script's; CI of the difference) | 28.7 N (1.64×; +8.3 to +15.2 N) | 28.9 N (1.65×; +6.9 to +20.0 N) | 17.6 N |
| Nest force over 30 N / over 50 N | 16 / 1 | 19 / 3 | 0 / 0 |
| Once held: nest force p50 / p90 / max | 16.9 / 23.0 / 31.2 N | 16.0 / 20.3 / 25.0 N | 5.1 / 9.8 / 12.9 N |
| Tilt in the hand p50 / p90 / max | 0.47 / 0.71 / 1.88° | 0.46 / 0.70 / 1.35° | 0.23 / 0.72 / 0.81° |
| Episodes with a moving grip refused (the stillness rule) | 200/200 | 181/200 | 0 |

Seed 2 (6.5), on the same rows:
- U2: **−1.35 s** (−1.375, −1.30), n = 198; TA −1.35, TB −1.35, TC −1.30.
- Time p50 / p90 / max: 4.55 / 6.46 / 8.90 s.
- U3: 25.7 N (1.47×; +5.7 to +11.5 N).
- Nest force over 30 N / over 50 N: 3 / 1.
- Once held, nest force p50 / p90 / max: 19.1 / 23.8 / 29.9 N.
- Tilt in the hand p50 / p90 / max: 0.47 / 0.75 / 1.95°.
- A moving grip was refused in 200/200 episodes.

- **Faster:** both seeds are about 1.5 s faster than the script. U2 is met.
- **Harsher on the nest:** both seeds' nest-force p90 is about 1.6 times the script's. U3 is not met.

### 6.3 The module's place in the hand at the hand-off (the successes; against the cell's belief, centred at the TCP)

| | Along the pads: median, \|p50 / p90 / max\|, over 3 mm | Along the fingers: median, \|p50 / p90 / max\|, over 3 mm | Over 3 mm on either axis | Tilt over 1° |
|---|---|---|---|---|
| Seed 0 (198) | −1.29 mm; 1.32 / 4.04 / 6.71; **33** | **+4.27 mm**; 4.27 / 7.65 / 11.40; **157** | **161/198** | 4 |
| Seed 1 (192) | −0.41 mm; 2.99 / 5.44 / 7.79; **96** | **+7.78 mm**; 7.78 / 15.85 / 18.10; **158** | **174/192** | 6 |
| Seed 2 (198) | −0.37 mm; 2.42 / 6.45 / 11.00; **87** | **+4.45 mm**; 4.69 / 9.21 / 14.08; **136** | **165/198** | 5 |
| Script (200) | −0.10 mm; 0.57 / 1.29 / 2.01; 0 | −1.37 mm; 1.37 / 1.83 / 2.71; 0 | 0/200 | 0 |

Across the pads (the closing axis), every value is under 1 mm. Episodes over 3 mm for only one actor: seed 0 161 against the script's 0, seed 1 174 against 0.

The learned unload grips the module high along the fingers: +4.3 mm (seed 0) and +7.8 mm (seed 1) at the median, up to 18 mm. The grip window (−5 to +20 mm about the believed centre) allows this. Seed 1 also scatters along the pads (half its successes over 3 mm). These are the offsets the place-gap replay (`docs/v4_2_cell.md` §10 on `v42-cell`) takes, from `in_hand_mm` of each `dev_seed{s}.json`.

### 6.4 The training validation history (60 training-stream episodes; final checkpoints flagged)

| Steps | 600k | 700k | 800k | 900k | 1.0M | 1.1M | 1.2M | 1.3M | 1.4M | 1.5M | 1.6M | 1.7M | 1.8M | 1.9M | **2.0M (final)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed 0 | 3 | 18 | 37 | 46 | 51 | 53 | 60 | 50 | 54 | 59 | 60 | 56 | 44 | 58 | **60** |
| Seed 1 | 0 | 16 | 28 | 32 | 44 | 41 | 43 | 48 | 43 | 54 | 49 | 51 | 54 | 55 | **49** |
| Seed 2 | 54 | 54 | 52 | 59 | 44 | 43 | 50 | 57 | 56 | 60 | 55 | 60 | 60 | 60 | **59** |

- **Seed 0's final checkpoint is not in a dip:** 60/60, 0 over 50 N. Its dips are at 1.3M (50/60) and 1.8M (44/60), as pilot 2's were.
- **Seed 1's final checkpoint is in a dip:** 49/60 (TB 7/14, TC 19/23; 10 not held, 1 cocked), down from 55/60 at 1.9M.
  - Seed 1 never reached the pilot gate's 58/60 at any checkpoint; its best was 55/60 at 1.9M.
  - Its drawer (TB) never passed 11/14.
  - Its curriculum reached the carry start at 807k (seed 0: 785k).

**For round 3 (the user's decision; nothing changed here).** Round 3 as the rule names it would add a centring reward and decay the learning rate to zero.
- **What the decay would address:** the late swings, here and in pilot 2/seed 0's 1.8M dip, and seed 1's final landing below its 1.9M.
- **What it would not:** seed 1's best checkpoint was still 55/60, its drawer 9/14. Its misses were a drawer skill not finished: grips never made at the 15 s budget, and grips over 50 N. Decaying the learning rate freezes the policy where it is; it doesn't finish a skill. So for seed 1 the decay alone would likely leave it short of U1.
- **What the centring reward is for:** the +4-8 mm offsets along the fingers.

**Files:** `results/v4/v42_unload_r2/`: `dev_seed0.json`, `dev_seed1.json`, `seed{0,1}_validation_cells.jsonl`, `seed{0,1}_curriculum.jsonl`, `seed{0,1}_time.txt`.

### 6.5 Seed 2 (read 2026-12-10)

**The run:**
- `runs/cell_unload_r2_seed2`, from `configs/cell_unload_ppo_r2p2.yaml`, seed 2.
- **Restarted from scratch.** The user paused the first run at 300k, and a WSL restart then killed it. It is kept in `runs/_killed/cell_unload_r2_seed2_wslrestart_20261210`, and nothing from it was used.
- Relaunched at 10:55 on 2026-12-10 from its own clean detached worktree at `0713235`. Its `src/` and configs are identical to `468545b`, where seeds 0 and 1 trained, and its dev evaluator is identical to `00161fd`'s.
- Training ended at 13:33 with exit 0: 2 h 38 min, 672 MB, running alone.
- The dev eval (`@final`, deterministic, paired with the script's committed rows) ended at 13:37 with exit 0. The script's rerun gave rows identical to the committed ones (`script_rerun_rows_differ` empty).
- Final checkpoint: model `7570c0c682d0d129`, vecnormalize `ddc9bd19c04d8d3d`.

**On dev:**
- **U1 met, at the limit:** 198/200 (96.4-99.7 %); 2 failures, both TB, both policy-only; McNemar 2/0, p = 0.50.
  - Episode 52: over 50 N (78.7 N) before the module was held.
  - Episode 58: jammed, with a weld stretch of 2.21 mm.
- **U2 met:** −1.35 s (−1.375, −1.30).
- **U3 not met:** 25.7 N against the script's 17.6 N (1.47×).

**In training:**
- Its curriculum reached the carry start at 497k, earlier than seeds 0 (785k) and 1 (807k).
- Its validation reached 60/60 at 1.5M, 1.7M, 1.8M and 1.9M, and ended at 59/60 (TB 13/14, 1 jammed), so its final checkpoint is not in a dip.
- It dipped at 1.0-1.1M (44 and 43/60; TB 1/14 and 2/14) and at 1.6M (55/60).

**In the hand at the hand-off:** like seeds 0 and 1, it grips high along the fingers (+4.4 mm median) and scatters along the pads (87 of 198 successes over 3 mm).

**For the lock:** seed 2 does not change round 2's outcome (6.1). Its rows are available to the place-gap replay like the others.

**Files:** `results/v4/v42_unload_r2/`: `dev_seed2.json`, `seed2_validation_cells.jsonl`, `seed2_curriculum.jsonl`, `seed2_time.txt`.
