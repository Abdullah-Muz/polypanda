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

## 4. The pilot (seed 0, 500k): interim, still running

*Launched 14:48:43 at clean `817486a`; run `runs/cell_present_r1_pilot_seed0` in main's checkout. The first detach attempt (14:48) died before its first line, so it wrote no marker and no run dir; the second (`setsid -f`) is the run. It takes about 5 min per 50k steps.*

**Validation so far** (60 fixed training-stream episodes, rendered rule with the premise):

| Steps | 50k | 100k | 150k | 200k |
|---|---|---|---|---|
| Success | 0/60 | 0/60 | 0/60 | 0/60 |
| Failure | not_captured 60 | not_captured 60 | not_captured 60 | not_captured 60 |
| Capture requests the interlock ignored (median per episode) | 1 | 87 | 136 | 148 |

**Interim diagnosis: a reward trap in the env as built.** `probes/pr1_trace.py` traced the 200k checkpoint and the script on 3 training-stream episodes (seed 310000; `~/scratch/logs/v42_present_r1/trace_200000.json`).

- **The script** swings the base the long way, −1.571 → +2.618 rad (240°), since the short way (120°) would take the base past its ±2.89 limit.
  - Along that path the potential **falls** from −4.03 to −6.11 over the first ~30 steps, and only then rises to −0.07.
  - The cause: the swing and turn potentials use the **wrapped**, short-way angles (`true_view`: `_wrap(bearing - station_angle)`, and likewise the front's yaw). Both peak at π mid-swing.
- **The policy** swings the short way, −1.571 → −2.89 (the limit), within ~25 steps.
  - That gains about +1.1 of potential, then the base sits at the limit with 0.775 rad of bearing still to go.
  - With the layout never in the window, it requests the capture almost every step, and the interlock ignores every request until the 8 s budget runs out.
  - The 3 episodes behave identically: every presentation starts from the same carry pose and goes to the same station.
- **Consequence:** reaching the long way means crossing a valley of about −2.1 in shaped reward over ~30 coordinated steps (log std −1.0). That is a local optimum PPO is unlikely to leave.
- **I missed it before the pilot:** the env's write-up states the 240° swing (section 9.8) but never checked the potential along it.

*To be completed: the validations through 500k, the 200-episode probe reading (script, 450k, final), the verdict by section 3's rule.*
