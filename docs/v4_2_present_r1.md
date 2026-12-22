# v4.2 present to the vision camera: development round 1

*Branch `v42-present-env`, 2026-12-08. Round 1 of at most 3 for the presentation ([v4_2_targets.md](v4_2_targets.md) sections 4.4 and 5). The env is described in [v4_2_present_env.md](v4_2_present_env.md). The user decided the round's choices on 2026-12-08 (targets 4.4, the seven decisions of the env doc's 9.9).*

*The targets are V1 and V2, paired with the env's speed-matched scripted presentation (`ScriptedPresentPolicy`). On `present_dev_v1` that script scores **100/100, 3.85 s from the vision stop in every episode, 13.51 mm/s at the capture** (`results/v4/v42_sets/present_dev.json`).*

*Known before training: V2 (at least 0.5 s faster) cannot be met under the shared limits. At best about 0.40 s can be gained (env doc 9.8). The best verdict open to a learned presentation is therefore a tie, which requires V1 to hold. The user chose to train anyway.*

## 1. What was built for the pilot

- **`probes/pr1_reading.py`**: the pilot's reading. It runs checkpoints of one run on **training-stream probe episodes**, paired with the env's speed-matched script on the same episodes.
  - **The episodes:** `draw_episode` of the run's env, as evaluated, from the training pool (the cell's place in the hand). They are drawn from probe seed 300000, and episode k's imaging noise is seeded `300000 * 1000 + k`, as validation's `FixedEpisodes` seeds its own.
  - **Refused seeds:** every set's and pool's seed (20261270–75), the training pool's (20261220) and validation's (100000).
  - **Never an evaluation set.** The script reads no file under `eval_sets/`.
  - **The env:** the run's `env_config.yaml` with `for_evaluation`: the rendered rule with the 98 % front premise, the capture limit and the 8 s budget, with no training-only widening.
  - **The policy:** deterministic.
  - **What it measures:** success, failure kinds, testers, the capture speed at every capture, time from the vision stop, exact McNemar against the script, and the paired median time with a 10,000-resample bootstrap (`default_rng(20261204)`, as the dev evaluators use).
  - **Checked on the smoke run:** 3 episodes, the script 3/3. A set seed is refused.
- **Nothing in `src/` changed.** The round's configs are as committed and approved (`configs/cell_present_r1.yaml`, `configs/cell_present_ppo_r1.yaml`); only their header comments now say "approved".

## 2. The round's configs (approved, unchanged)

- **`configs/cell_present_r1.yaml`**: the env as built (`cell_present_v1.yaml`) with two changes:
  - `fast_scripts`;
  - the training-only widening of the module's place in the hand (`train_stretch`: ±4 mm, ±2°, the belief following). Validation and evaluation keep the cell's place.
  - Training is judged by the geometric proxy; validation and evaluation by the rendered rule with the premise.
  - Unchanged from the env as built: the capture interlock, the 8 s budget and the reward.
- **`configs/cell_present_ppo_r1.yaml`**:
  - Pure PPO, no curriculum.
  - The insertion round 2's settings at 4 subprocess envs × 1024 steps: learning rate 1e-4, 5 epochs, target KL 0.02, γ 0.995, 256×256.
  - Log std −1.0 for swing, wrist and capture, and −1.6 for height.
  - `torch_threads: 1`.
  - Validation every 50k on 60 fixed training-stream episodes (`eval_seed` 100000, deterministic, as evaluated); checkpoints every 50k.
  - **500k steps, provisional until this pilot.**

## 3. The pilot: plan and go / no-go (written before it ran)

**The run:**
- Seed 0 of `configs/cell_present_ppo_r1.yaml` exactly, at its full 500k steps.
- Command: `scripts/train.py --config configs/cell_present_ppo_r1.yaml --seed 0 --name cell_present_r1_pilot_seed0 --runs-dir ~/projects/polypanda/runs`.
- From this branch's worktree (`~/projects/polypanda_present`) with its own `.venv`; detached (`setsid nohup`); `MUJOCO_GL=egl` (validation renders).
- Logged under `~/scratch/logs/v42_present_r1/`.
- It runs beside the pick's round-3 seeds in the slot the unload pilot freed.

**Then:** `probes/pr1_reading.py` runs the script and the checkpoints at 450k and final on the same **200 training-stream probe episodes** (seed 300000).

**What the pilot is judged on.** Training-stream validation (`eval/cells.jsonl`) and this probe only. **Never `present_dev_v1`, `present_final_v1` or `present_stretch_v1`**: targets section 5 allows pilots on training-stream validation, never the dev set. The dev set is read once per round, by the round's seeds, after they train.

**Go to the round's seeds at this config if all of the following hold.** Success means the rendered rule with the 98 % front premise, within 8 s of the vision stop.
1. **Reliable at the end of validation:** at least **59/60** at each of the last two validations (450k, 500k). V1's 297/300 allows at most 1 % failures; 59/60 is the nearest bar on 60 episodes.
2. **Reliable on the probe:** the final checkpoint scores at least **198/200** (V1's 1 %, scaled), and is not significantly worse than the script on the same 200 episodes. Exact McNemar with p < 0.05 and more policy-only failures fails it.
3. **The capture limit at every capture:**
   - On the probe: no capture by the final or the 450k checkpoint above 0.02 m/s.
   - At the last two validations: the capture-speed maximum at or under 20 mm/s.
   - The interlock should make this hold by construction, so a capture over the limit is a bug: no-go until it is found.
4. **Stable over the last checkpoints:** at least **58/60** at each of the last three validations (400k, 450k, 500k), and at least **196/200** for the 450k checkpoint on the probe. The binding policy is the final checkpoint, so it must not be a lucky draw.

**Reported beside them, with no bar:**
- **The time against the script's 3.85 s:** the paired median of policy − script over the probe episodes both succeed on, its 95 % bootstrap interval, and the same by tester. V2's −0.5 s is out of reach, at best about −0.40 s.
  - A policy as fast as the script, or faster, ties at V1.
  - A policy **slower** than the script (interval wholly above 0) still ties under the targets if V1 holds, but I flag it: the user then decides whether a slower tie is worth the seeds.
- **Also recorded:** each failure kind, the capture wait, the capture speed's spread, the premise and captures per checkpoint, the run's wall time, steps per second and memory.

**Otherwise:**
- **Items 1–4 fail only because the policy was still improving at the end** (validation rising over its last checkpoints, the probe's failures fewer at final than at 450k): not a no-go of the config but of its length. I recommend a longer run (below) and no seeds at 500k.
- **Items 1–4 fail for any other reason: no-go.** I diagnose the failures from the probe's rows and the checkpoints; no seeds.
- **The run crashes for a code reason I can fix cheaply:** I fix it, record it here and relaunch once. Otherwise I stop and report.

**The step count.** Read from the validation curve, it sets the round's length and does not gate the go.
- **500k is right** if validation first reaches 59/60 by 300k, and the median steps to success at 500k is within 5 steps (0.25 s) of 400k's.
- **More steps (750k)** if validation first reaches 59/60 only after 300k, or the median steps to success still falls by more than 5 steps from 400k to 500k.
- **More than enough** if the curve is flat (59/60 or better, steps within 5) from 200k or earlier. I would still keep 500k, since the binding final checkpoint gains from a settled policy.

**If go:** the pilot is round 1's seed 0 at the round's config and full length, so the round would need seeds 1 and 2. Whether the pilot counts as seed 0 is the user's call; the coordinator launches nothing until then.

## 4. Pilot 1 (seed 0, 500k, the env as built): NO-GO

**How it ran:**
- Run `runs/cell_present_r1_pilot_seed0` in main's checkout, at clean `817486a`.
- 14:48:43 to 15:36:14: 47 min 31 s, 170 steps/s (503,808 steps), beside the pick's round-3 seeds; exit 0.
- Peak memory 0.73 GB (the learner); observation schema `cell-present-v1-44d`.
- sha256 prefixes: `final_model.zip` `0ac3e6ddf4b1188f`, `final_vecnormalize.pkl` `8f7ede5a07ef3348`, `env_config.yaml` `53cbd24f7ae462c4`.
- The first detach attempt (14:48) died before its first line, leaving no marker and no run dir. The second (`setsid -f`) is the run.
- The reading took 13 min (15:36 to 15:49).
- Files, all in `results/v4/v42_present_r1/`: `pilot1_validation_cells.jsonl`, `pilot1_reading.json`, `pilot1_trace_{50000,200000,final}.json`.

**Judged on training-stream validation and the probe only. Not on `present_dev_v1`, final or stretch, none of which was read.** Under targets section 5 it is therefore a pilot, not a round: the presentation keeps its 3 rounds.

### 4.1 Validation (60 fixed training-stream episodes, deterministic, the rendered rule with the premise)

| Steps | 50k | 100k | 150k | 200k | 250k | 300k | 350k | 400k | 450k | 500k |
|---|---|---|---|---|---|---|---|---|---|---|
| Success (of 60) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Capture requests the interlock ignored (median per episode) | 1 | 87 | 136 | 148 | 155 | 63 | 104 | 90 | 104 | 102.5 |

Every failure at every validation was `not_captured` (60 of 60): no image was ever taken, so no premise was held and no capture speed was recorded.

### 4.2 The probe (200 training-stream episodes, seed 300000; A/B/C 66/59/75)

| | The script | 450k | Final |
|---|---|---|---|
| Success | **200/200** | **0/200** | **0/200** |
| Failures | none | not_captured 200 | not_captured 200 |
| Time from the vision stop | 3.85 s, every episode | n/a | n/a |
| Capture speed | 13.51 mm/s, none over 20 | no capture | no capture |
| Only this failed / only the script (exact McNemar) | | 200 / 0 (p < 1e-4) | 200 / 0 (p < 1e-4) |

### 4.3 Verdict by section 3's rule: NO-GO

| Item | Result |
|---|---|
| 1 (59/60 at 450k and 500k) | fails: 0 and 0 |
| 2 (final at least 198/200 on the probe) | fails: 0/200 |
| 3 (the capture limit) | not testable: no captures were taken, so none was over the limit |
| 4 (58/60 at 400k–500k; 450k at least 196/200) | fails: 0, 0, 0; 0/200 |

- **Not a step-count problem:** the policy was stuck, not improving (section 5). No seeds.

## 5. Diagnosis of pilot 1: a reward trap in the env as built

`probes/pr1_trace.py` traced checkpoints and the script on 3 training-stream episodes (seed 310000; testers A, B, C).

**At 50k** the policy already swings the base the short way, to about −2.5 rad, and stops 1.17 rad of bearing short. **From 200k to the final checkpoint** it swings to the limit, −2.89, within ~25 steps and stays there, 0.775 rad short. In every traced episode it never captures.

The trace of the 200k checkpoint (`pilot1_trace_200000.json`):

- **The script** swings the base the long way, −1.571 → +2.618 rad (240°), since the short way (120°) would take the base past its ±2.89 limit.
  - Along that path the potential **falls** from −4.03 to −6.11 over the first ~30 steps, and only then rises to −0.07.
  - The cause: the swing and turn potentials use the **wrapped**, short-way angles (`true_view`: `_wrap(bearing - station_angle)`, and likewise the front's yaw). Both peak at π mid-swing.
- **The policy** swings the short way, −1.571 → −2.89 (the limit), within ~25 steps.
  - That gains about +1.1 of potential, then the base sits at the limit with 0.775 rad of bearing still to go.
  - With the layout never in the window, it requests the capture almost every step, and the interlock ignores every request until the 8 s budget runs out.
  - The 3 episodes behave identically: every presentation starts from the same carry pose and goes to the same station.
- **Consequence:** reaching the long way means crossing a valley of about −2.1 in shaped reward over ~30 coordinated steps (log std −1.0). That is a local optimum PPO is unlikely to leave.
- **I missed it before the pilot:** the env's write-up states the 240° swing (section 9.8) but never checked the potential along it.
- **The observation did not help:** the swing still to go was observed as the sin and cos of the wrapped angle, which cannot tell the legal long way from the short way.
- **The fix**, approved by the user on 2026-12-08, is the env amendment of [v4_2_present_env.md](v4_2_present_env.md) section 11:
  - the swing and turn shaping measure the joints' distance still to go along their legal path to the pose the script computes;
  - the observation's swing slots measure the same (schema `cell-present-v2-44d`).
  - Checked: the script's potential then rises at every step; the short way into the limit lowers it; the script's motion and the script match are unchanged.

## 6. Pilot 2 on the amended env: plan (written before it ran)

**Why:** the user approved the shaping fix and a re-pilot on 2026-12-08 ([v4_2_present_env.md](v4_2_present_env.md) section 11).
- The swing and turn potentials now measure the base swing and wrist turn still to go along the joints' legal path, and the observation's swing slots do the same (schema `cell-present-v2-44d`).
- Pilot 1 was judged on training-stream validation only, so it is a pilot, not a round. Round 1 is still round 1 of 3.

**The run:**
- Seed 0 of `configs/cell_present_ppo_r1.yaml` exactly (500k, 4 subprocess envs, `torch_threads: 1`), on `configs/cell_present_r1.yaml`. Only the env's code is amended: its weights and options are unchanged.
- Run `cell_present_r1_pilot2_seed0` in main's `runs/`, from this worktree with its own `.venv`.
- Launched only after pilot 1's reading has finished, to reuse its CPU slot.
- Run-once launcher `~/scratch/logs/v42_present_r1/launch_pilot2.sh`: it refuses if the run dir or the `pilot2.started` marker exists, or the worktree is not clean; detached with `setsid -f`.
- Logs: `pilot2.log`, `chain2.log`, `reading2.json` beside pilot 1's.

**Then:** `probes/pr1_reading.py` runs the script, the 450k checkpoint and the final checkpoint on the **same 200 training-stream probe episodes as pilot 1** (seed 300000).

**Judged only on training-stream validation and this probe.** Never on `present_dev_v1`, final or stretch.

**Go / no-go: section 3's rule, unchanged:**
1. At least 59/60 at the 450k and 500k validations.
2. The final checkpoint at least 198/200 on the probe, and not significantly worse than the script (exact McNemar).
3. No capture over 0.02 m/s.
4. At least 58/60 at the 400k, 450k and 500k validations, and the 450k checkpoint at least 196/200 on the probe.

Also as in section 3:
- the time against the script's 3.85 s is reported, flagged if slower;
- the step count is read from the curve;
- a failure only because the policy was still improving means a longer run, not a no-go of the config;
- any other failure is a no-go, diagnosed, with no seeds.

**If go:** pilot 2 is round 1's config at full length on the amended env, so the round would need its seeds. Whether pilot 2 counts as seed 0 is the user's call; nothing is launched until then.

## 7. Pilot 2 (seed 0, 500k, the amended env): NO-GO

**How it ran:**
- Run `runs/cell_present_r1_pilot2_seed0` at clean `6e07ae0`.
- 15:51:38 to 16:50:31: 58 min 53 s, 138 steps/s (503,808 steps), beside the pick's and the unload's jobs; exit 0.
- Peak memory 1.02 GB; observation schema `cell-present-v2-44d`.
- sha256 prefixes: `final_model.zip` `7501dd4e41c0d597`, `final_vecnormalize.pkl` `6dc8a338218a5af9`, `env_config.yaml` `53cbd24f7ae462c4` (the same config as pilot 1).
- The reading took 11 min (16:50 to 17:01).
- Files, all in `results/v4/v42_present_r1/`: `pilot2_validation_cells.jsonl`, `pilot2_reading.json`, and the diagnosis probes `pilot2_trace_*.json`, `pilot2_actions_*.json`, `pilot2_lead_final.json`.

**Judged on training-stream validation and the probe only; no set was read.** A pilot, not a round.

### 7.1 Validation (60 fixed training-stream episodes, the rendered rule with the premise)

| Steps | 50k | 100k | 150k | 200k | 250k | 300k | 350k | 400k | 450k | 500k |
|---|---|---|---|---|---|---|---|---|---|---|
| Success (of 60) | 0 | 0 | 0 | 0 | **4** | **4** | 0 | 0 | 0 | 0 |
| Images taken | 0 | 49 | 49 | 60 | 60 | 60 | 60 | 60 | 60 | 60 |
| Failures | not captured 60 | off front 48, not captured 11, over time 1 | off front 49, not captured 11 | off front 60 | off front 56 | off front 56 | off front 60 | off front 60 | **blurred 49**, off front 11 | **blurred 49**, off front 11 |

- The 8 successes (250k and 300k) took 6.15–6.95 s from the vision stop, slower than the script's 3.85 s, at 13–14 mm/s at the capture.

### 7.2 The probe (the same 200 training-stream episodes as pilot 1)

| | The script | 450k | Final |
|---|---|---|---|
| Success | **200/200** | **0/200** | **0/200** |
| Failures | none | blurred 161, off front 39 | blurred 161, off front 39 |
| Capture speed (p50 / p90 / max) | 13.5 mm/s, every episode | 139 / 232 / 358 mm/s | 288 / 399 / 541 mm/s |
| Captures over 20 mm/s | 0 | 161 | 161 |
| Window on the module's front (p10 / p50 / p90) | 1.0 | 0.00 / 0.24 / 0.61 | 0.00 / 0.00 / 0.18 |
| Only this failed / only the script (exact McNemar) | | 200 / 0 (p < 1e-4) | 200 / 0 (p < 1e-4) |

### 7.3 Verdict by section 3's rule: NO-GO

| Item | Result |
|---|---|
| 1 (59/60 at 450k and 500k) | fails: 0 and 0 |
| 2 (final at least 198/200) | fails: 0/200 |
| 3 (no capture over the limit) | fails: 161 of 200 captures were over it at 450k and at final |
| 4 (58/60 at 400k–500k; 450k at least 196/200) | fails |

- **Not a step-count problem:** validation peaked at 4/60 (250k, 300k) and then fell to 0.
- **Correction to section 3:** I wrote there that the interlock makes item 3 hold "by construction". It does not.
  - The capture waits at most 1 s (`capture_wait`, the cell's) for the hand to slow, then takes the image anyway, which the env judges `blurred`, as its failure list says.
  - So item 3's failures are judged failures, as specified; there is no code bug.
  - But the pilot found a way to reach them, which is section 8's finding 1. No seeds.

## 8. Diagnosis of pilot 2

**1. The command leads the arm, and the interlock checks the command** (`probes/pr1_lead.py`, `pilot2_lead_final.json`: 6 training-stream starts, seed 350000).
- The action layer lets the base command move 0.08 rad per step (1.6 rad/s). The shared speed governor holds the hand to its limits, so on the 2.09 m arc the arm cannot follow.
- The interlock (`capture_allowed`) judges the believed layout at the **commanded** pose. That is right for the script, whose command never leads.
- The final policy swings at full command rate. At step 69–70 its command reaches the station while the arm is **0.96–1.01 rad (55–58°) behind**, the hand at 0.25–0.26 m/s.
- It requests the capture there; the interlock passes it; the 1 s wait is not enough for the arm to arrive and stop.
- The image is taken at **0.18–0.41 m/s: `blurred`**, in all 6 episodes, at 4.40–4.45 s.
- At 450k and 500k this is 49 of 60 validation episodes, and 161 of 200 on the probe.

**2. The wrist ignores its goal** (`pilot2_trace_*.json`, `pilot2_actions_*.json`).
- From 150k on, the policy turns the wrist negative until it stops at its joint limit, −2.847 rad, in nearly every episode, whatever the goal.
  - For most hand-offs the goal is −2.356, so this is 0.49 rad (28°) past it.
  - For TB hand-offs whose believed rib is the other way round, the goal is **+0.785**.
- At 200k–400k the policy makes up for the wrist with the base. That met the premise in 4 of 60 episodes at 250k and 300k (e.g. front 0.986 at a 27.7° turn), so the successes were brittle.
- The TB hand-offs with the +0.785 goal fail `off_front` facing away, the front's face at about 155° to the camera.
- The wrist's mean action is mostly inside ±1: not a clipping saturation. Past 300k some steps go beyond it (8–26 % of steps at final), early in the swing.
- The turn potential (1 per rad, at most 0.49 lost at the limit) did not pull it back in 500k steps.

**3. Giving up early pays.**
- A failed image costs −5 whenever it happens, and each control step costs 0.01. A policy that cannot succeed therefore gains by ending early: an image at step 70 saves up to 0.9 of time cost against running out the 160-step budget.
- After 300k, the time to the image fell from 6–7 s to 4.4 s while successes fell to 0, consistent with this.
- Finding 1 is the cheapest way to end early, so this incentive is a plausible reason the pilot slid into it after 300k. That is an inference from the curve, not tested.

**What pilot 2 did show:** the shaping fix works for the swing. From 150k the policy swings the legal way and reaches the station in 69–74 steps, the script's 73. The trap of pilot 1 is gone.

## 9. Recommendation (for the user; nothing changed, no seeds)

- **No seeds at round 1's config.** Pilots 1 and 2 were judged on training-stream validation only: both are pilots, not rounds. The presentation keeps its 3 rounds.
- **A third pilot would need three env and reward changes, each the user's call** (the env and round 1's reward are approved as amended):
  1. **The command must not lead the arm.** Clamp the action layer's base and wrist commands to a small margin (e.g. 0.1 rad) ahead of the measured joints, so the commanded pose the interlock checks is where the arm nearly is. The cell's interlock semantics stay as they are.
     - Alternative: judge the interlock at the measured pose.
     - Either closes finding 1. The script is unaffected, since its command never leads.
  2. **No gain from failing early.** A failure would pay the time cost of the budget it leaves unused, so that ending early in failure saves nothing.
  3. **The wrist:**
     - Wait and see whether it is learned once 1 and 2 remove the shortcut (pilot 2 was moving towards the base compensation when the shortcut took over).
     - Or raise the turn weight (e.g. 1 → 3 per rad), so stopping at the goal pays more than running to the limit.
     - I would make 1 and 2, keep the turn weight, and judge pilot 3 by the same rule, reading the wrist's end against its goal in the probe.
- **The honest outlook** is unchanged: V2 is out of reach, so the best verdict is a tie. Two failed pilots in, the presentation is the hardest of the four skills to learn so far. Stopping it, as the env doc's decision 7 allowed, is also open to the user.

## 10. Pilot 3: plan and rule (written 2026-12-08, before launch)

*The user approved pilot 3 on 2026-12-08: fixes 1 and 2 of section 9, the turn weight kept, the wrist read in the probe. If pilot 3 is also a no-go, the plan is to stop the presentation: it stays scripted, and that is reported openly.*

**The env:** the second env amendment ([v4_2_present_env.md](v4_2_present_env.md) section 12).
- The base and wrist commands lead the measured joints by at most 0.25 rad.
- A failure also pays the time cost of the budget it leaves unused.
- The script's 100 reproduce rows are identical.
- Configs, budget, sets, judges and the section 11 shaping are unchanged.

**The run:** `cell_present_r1_pilot3_seed0`, launched like pilots 1 and 2.
- Seed 0 only, 500k steps, 4 envs, `torch_threads: 1`.
- The worktree's own `.venv`; a run-once marker; `setsid`.
- Judged on training-stream validation and the probe (`probes/pr1_reading.py`, 200 episodes, seed 300000, script vs 450k vs final). Never dev, final or stretch.
- A pilot, not a round (targets section 5): the presentation keeps its 3 rounds.
- No seeds are launched, whatever the verdict.

**The go/no-go rule is section 3's, unchanged:**
1. ≥59/60 at the 450k and the 500k validation.
2. The final checkpoint ≥198/200 on the probe, and not significantly worse than the script (exact McNemar).
3. No capture over 0.02 m/s.
4. ≥58/60 at 400k, 450k and 500k, and 450k ≥196/200 on the probe.

Reported without a bar:
- the time against the script's 3.85 s (flagged if slower);
- the step count from the curve;
- **new:** the wrist's measured end against its goal, and how many episodes end at the wrist's limit.

A failure only because the policy is still improving at 500k means a longer run, for the user to decide; any other failure is a no-go.

**The correction to the rule, written in before launch:** section 3 said, before pilot 1, that the interlock makes item 3 hold by construction. **It does not** (section 7.3).
- The capture waits at most 1 s for the hand to fall under 0.02 m/s, then takes the image anyway, and that image is judged `blurred`.
- Item 3 is therefore a real check. It is read from `captures_over_limit` in the probe, and from the `blurred` count in the validation.
- With the cap of section 12 the arm is at most 0.25 rad behind when the image is asked for, so a blurred image now needs a policy that asks while the arm is still moving fast near the station. That is possible, and it would count against item 3.

## 11. Pilot 3: results and verdict (read 2026-12-09)

**Verdict: NO-GO.** Items 1, 2 and 4 of the rule fail outright. Item 3 holds. The policy is not still improving: it was at 0/60 at every validation, and the probe is 0/200 at both checkpoints.

**The run:** `cell_present_r1_pilot3_seed0`, commit 65aea14, launched 2026-12-08 19:07:31.
- The user paused all jobs, so it was frozen (SIGSTOP) from 19:07:59 to 2026-12-09 10:24, then resumed (SIGCONT).
- Training ended at 11:23:07 (exit 0), after about 59 minutes of running time, the same as pilot 2. 503,808 steps.
- Peak memory 1.02 GB. `final_model.zip` sha256 starts 0382e3c0a38bb233; `env_config.yaml` sha256 starts c4902f96d0ce05ce; schema `cell-present-v2-44d`.
- The 2 tracebacks in the log are the EGL renderer's teardown at exit, the same as pilot 2's.
- The reading finished at 11:33:00.

**Training-stream validation** (60 episodes; `results/v4/v42_present_r1/pilot3_validation_cells.jsonl`):

| steps | success | failures | captured | premise |
|---|---|---|---|---|
| 50k | 0/60 | not_captured 60 | 0 | 0 |
| 100k | 0/60 | not_captured 29, over_time 26, off_front 5 | 31 | 0 |
| 150k–350k | 0/60 | off_front 49–60, not_captured 0–11 | 49–60 | 0 |
| 400k | 0/60 | off_front 60 | 60 | 0 |
| 450k | 0/60 | off_front 60 | 60 | 0 |
| 500k | 0/60 | off_front 60 | 60 | 0 |

**The probe** (200 training-stream episodes, seed 300000; `pilot3_reading.json`):

| | script | 450k | final |
|---|---|---|---|
| success | 200/200 | 0/200 | 0/200 |
| failures | none | off_front 200 | off_front 200 |
| premise held | 200 | 0 | 0 |
| capture speed, mm/s (p50 / p90 / max) | 13.5 / 13.5 / 13.5 | 19.1 / 19.8 / 20.0 | 18.8 / 19.4 / 20.0 |
| captures over 0.02 m/s | 0 | 0 | 0 |
| wrist end vs goal, \|deg\| (p50 / p90 / max) | 0.07 / 0.07 / 0.07 | 28.1 / 161.1 / 163.1 | 16.3 / 89.1 / 90.3 |
| wrist ended at its limit | 0 | 161 | 0 |
| McNemar vs the script, exact p | | 0.0 (200 vs 0) | 0.0 (200 vs 0) |

**Against the rule:**
1. ≥59/60 at the 450k and 500k validations: 0/60 and 0/60. **Fails.**
2. The final checkpoint ≥198/200 on the probe and not significantly worse than the script: 0/200, p ≈ 0. **Fails.**
3. No capture over 0.02 m/s: none, and no `blurred` image anywhere. **Holds.** The fixes of section 12 did what they were for: every image is sharp.
4. ≥58/60 at 400k, 450k and 500k, and 450k ≥196/200: 0/60 each, and 0/200. **Fails.**

Reported without a bar:
- **Time:** no successes, so none to compare with the script's 3.85 s. The failed images come at 5.3–6.3 s.
- **Steps from the curve:** none; the validation never left 0.
- **The wrist:**
  - At 450k, it ends at its joint limit (−2.847) in 161 of 200 episodes, 28° past the usual goal (−2.356). For the 39 TB episodes whose goal is +0.785, it is about 161° off.
  - At the final checkpoint it is caught on its way back from the limit: a median of 15° past the goal for TA and TC, and 88° off for TB.

**What the final policy does** (`pilot3_trace_final.json`, 3 episodes):
1. It swings the base the right way, but runs it past its goal (2.618) into the base's limit (2.89), and runs the wrist to its limit.
2. With the base there, it keeps asking for the image. The interlock refuses 37–41 requests per episode, because the layout is out of the window.
3. It backs both joints off slowly. As soon as the layout enters the window (uv about 0.8–0.9), the interlock lets the image through. By then the hand is just under 0.02 m/s, but the wrist is still 0.25–0.4 rad past its goal, so the front is not facing the camera (`off_front`).

**Diagnosis:**
- Pilot 2's two shortcuts are gone: no blurred images, and no gain from failing early. What is left is the problem pilot 2 already showed (section 8, finding 2): the policy never learns to stop the wrist, or the base, at the presentation pose.
- In about 1.5M steps across three pilots, the best validation was pilot 2's 4/60 at two checkpoints; pilot 3 never scored one. With PPO's exploration around a policy that drives the joints to their limits, success's +10 is too rare to steer it. The shaping is the main teacher, and the policy does not follow it to the goal.
- **Not still improving:** 0/60 at all ten validations and 0/200 at both checkpoints. Under section 10 this is a no-go, not a case for a longer run.

**Recommendation:** per the plan agreed before pilot 3, **stop the learned presentation**.
- It stays scripted (the speed-matched script: 100/100 on dev, 3.85 s), and that is reported openly in the v4.2 write-up, next to the other skills' learned results.
- The presentation's 3 rounds are untouched: all three pilots were pilots, not rounds. The dev, final and stretch sets were never read.
- No seeds were launched. The fixes of sections 11 and 12 of the env doc stay on the branch, since they cost the script nothing.
- If the presentation is ever reopened, the evidence points to the wrist and base stopping at the pose, not to the capture. One way in would be curriculum starts near the pose, so that success's +10 is seen at all.

## 12. Closing: the learned presentation is stopped (2026-12-09)

*Decided by the user on 2026-12-08, before pilot 3: a pilot 3 no-go stops the learned presentation. It is recorded in [v4_2_targets.md](v4_2_targets.md) section 4.4; no target changed.*

- **No round was spent:** all three runs were pilots under targets section 5, judged only on training-stream episodes (the 60-episode validation and the 200-episode probe).
- **No set was read:** the dev, final and stretch sets were never used to judge a policy.
- **In the v4.2 cell the presentation stays the speed-matched script:** dev 100/100 at 3.85 s.
- V1 and V2 are not evaluated for the presentation, and the write-up says so openly.

**The three pilots** (seed 0 each, 500k steps, `configs/cell_present_ppo_r1.yaml`, 4 envs):

| | pilot 1 | pilot 2 | pilot 3 |
|---|---|---|---|
| env | as built | amendment 1 (6e07ae0) | amendments 1 + 2 (65aea14) |
| validation, best of 10 (/60) | 0 | 4 (250k, 300k) | 0 |
| validation at 450k and 500k | 0, 0 | 0, 0 | 0, 0 |
| probe, 450k and final (/200; the script 200/200) | 0, 0 | 0, 0 | 0, 0 |
| main failure | swung the short way into the base's limit | `blurred`: captured with the command about 1 rad ahead of a moving arm | `off_front`: wrist and base overrun the pose to their limits, then capture as soon as the interlock opens with the front not facing the camera |
| captures over 0.02 m/s (final, probe) | — | most (p50 288 mm/s) | 0 |

**What each fix closed:**
- **Amendment 1** (the env doc's section 11; shaping along the joints' legal path): closed the short-way swing. Pilots 2 and 3 both swing the 240° long way.
- **Amendment 2** (section 12): both of pilot 2's shortcuts are gone in pilot 3.
  - The command may lead the arm by at most 0.25 rad, so there are no blurred images.
  - A failure pays the unused budget's time, so failing early gains nothing.
- **Both amendments stay on the branch.** They leave the script's rows identical (100/100 reproduce) and cost it nothing.

**What remains:** stopping the joints at the presentation pose.
- The policy never learns to stop the wrist (and, in pilot 3, the base) at the pose. It drives them to their limits.
- So success's +10 is almost never seen, and the shaping alone does not bring the policy to the goal.

**Where to restart, if it is ever reopened:**
- Start from this branch's env (amendments 1 and 2) and keep the rule and the probe.
- Work on reaching and holding the pose before the image. For example:
  - curriculum starts near the pose, so that success is seen early;
  - or a turn weight high enough that stopping at the wrist's goal pays more than running to its limit (section 9, option 3, kept off for pilot 3).
- The capture is no longer the problem.
- A restart is a new decision for the user. Its first runs would again be pilots, judged on training-stream episodes, with the 3 rounds still unspent.
