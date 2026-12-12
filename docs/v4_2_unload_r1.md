# v4.2 the unload skill: development round 1

*Branch `v42-unload-r1` (from main `6f61c9e`), 2026-12-08. Round 1 of at most 3 for the unload ([v4_2_targets.md](v4_2_targets.md) sections 4.3 and 5). The env: [v4_2_unload_env.md](v4_2_unload_env.md); the round's choices were decided by the user on 2026-12-01 (targets 4.3). The targets are U1-U3, paired with the env's speed-matched scripted unload (`ScriptedUnloadPolicy`), which on `unload_dev_v1` is **200/200, 5.95 / 7.70 / 7.80 s, nest force 8.1 / 17.6 / 29.4 N** (median / p90 / max; `results/v4/v42_sets/unload_dev.json`).*

**The pilot's result (section 4): NO-GO by the rule of section 3.** On `unload_dev_v1` the final checkpoint unloads **125/200** (TA 64/67, TC 61/66, **TB, the drawer, 0/67**; 7 over 50 N). The script unloads 200/200. Where it succeeds it is fast: **−1.30 s** paired median (95 % interval −1.35 to −1.25). Its nest-force p90 is **1.79×** the script's. The curriculum reached the carry start only at about 900k, and validation was 0/60 until 600k and 44 and 42 of 60 at 900k and 1M, so 1M steps is too few. The drawer fails because the policy never learned the wrist's 90° turn from the carry start (section 5).

## 1. What was built

- **`scripts/evaluate_unload_policy_dev.py`**: a learned unload on the dev set, paired with the script, as `evaluate_pick_policy_dev.py` and `evaluate_place_policy_dev.py` do for the pick and the place.
  - **`unload_dev_v1` only.** `the_set` refuses every other name (`unload_final_v1` and `unload_stretch_v1` first) before a policy is loaded; the set is then read through `evaluate_v42_dev_scripts.load_dev`, which checks the digest and refuses the one-shot sets a second time.
  - Each episode from its own noise seed, as the script's run. The policy is deterministic, in its own run's env for evaluation (the run's `env_config.yaml`, `for_evaluation`: no curriculum, no training-only stretch camera). The evaluator refuses a run whose evaluated distribution is not the set's, or whose env differs from the script's in `fast_scripts`, torque scale, the 15 s budget or the speed limits.
  - **The pairing, read on dev** (targets sections 3 and 4.3):
    - **U1:** failures by the env's rule (out and held in the carry posture, no jam, not cocked over 2° in the hand, nest force never over 50 N, within 15 s). The final set's "at least 297/300" scaled to the set: at most 1 %, **2 of 200**. Not significantly more than the script's (exact McNemar on the discordant episodes). Jams, cocked and over-50 N episodes are counted apart, for both.
    - **U2:** the paired median of policy − script time over the episodes both succeed on, at most −0.5 s, its 95 % bootstrap interval wholly below 0 (also per tester).
    - **U3:** the nest force's p90 (2 ms, the whole unload) at most 0.8 × the script's, the paired bootstrap interval of the difference excluding 0.
    - Bootstraps: 10,000 resamples, `default_rng(20261204)`, as `scripts/place_v42_report.py`. The dev read per run: win, tie or miss.
  - `--check-script`: the env's scripted unload as the actor, in `configs/cell_unload_r1.yaml`'s env for evaluation. Its rows must equal the script's committed rows, which checks that the evaluator's episodes, seeds and env are the script's.
- **`tests/test_unload_dev_eval.py`** (10 tests): the refusals (the function and the command line, before anything loads), the dev set read by its digest, the pairing's U1-U3 and verdicts on the script's own rows (against itself a tie; 1 s faster at half the force a win; 3 jams a miss), and `--check-script` on the first 3 episodes giving the script's rows exactly. With `tests/test_unload_r1.py` and the unload tests of `tests/test_v42_sets.py`: **23 passed**. `ruff check` passes.
- **Nothing else changed:** no code in `src/`, no config. Round 1's configs are as committed on main (`configs/cell_unload_r1.yaml`, `configs/cell_unload_ppo_r1.yaml`, at `4f8a698`).

## 2. The round's configs (unchanged, committed before any training)

- **`configs/cell_unload_r1.yaml`**: the env as built (`cell_unload_v1.yaml`) with `fast_scripts` and the training-only stretch camera (`train_stretch_camera`; validation and evaluation keep the cell's camera). The reverse start curriculum as built (15 % carry starts), the reward as proposed, the 15 s budget, the 10 mm-per-step cap.
- **`configs/cell_unload_ppo_r1.yaml`**: pure PPO, the insertion round 2's settings at 4 subprocess envs × 1024 steps, learning rate 1e-4 constant, 5 epochs, target KL 0.02, γ 0.995, 256×256, log std −1.6 for the hand and −1.0 for the grip (free, no ceiling), `torch_threads: 1`. Validation every 100k on 60 fixed training-stream episodes (`eval_seed` 100000, deterministic, as evaluated), checkpoints every 100k. **1M steps per seed, provisional until this pilot.**

## 3. The pilot: plan and go / no-go (written before it ran)

**The run:** seed 0 of `configs/cell_unload_ppo_r1.yaml` exactly, at its full 1M steps: `scripts/train.py --config configs/cell_unload_ppo_r1.yaml --seed 0 --name cell_unload_r1_pilot_seed0 --runs-dir ~/projects/polypanda/runs`, from this branch's worktree with its own venv, detached (`setsid nohup`), logged under `~/scratch/logs/v42_unload_r1/`. One training at a time beside the pick's round-3 pilot 2 (4 envs, `torch_threads` 1). Since the config is the round's and the run is a whole seed, the pilot is exactly what round 1's seed 0 would be.

**Then:** its final checkpoint (deterministic) on `unload_dev_v1` by `scripts/evaluate_unload_policy_dev.py`, paired with the script. The user asked for the pilot to be read against the script on the dev set. The targets' section 5 describes pilots on training-stream validation; this pilot is round 1's own seed 0 at the round's config, so its dev read is part of round 1's, not an extra look.

**Go to the three full seeds at this config if all of:**
1. **Reliable (U1 on dev):** at least **198/200** by the env's rule (at most 2 failures of any kind: jam, cocked over 2°, over 50 N, dropped, knocked, not out, over 15 s), and not significantly more failures than the script (exact McNemar, p < 0.05 with more failures fails it).
2. **A win in reach on dev:** U2 (paired median at most −0.5 s, interval below 0) **or** U3 (nest-force p90 at most 0.8 × the script's, interval of the difference below 0).
3. **Stable at the end:** at least 58/60 at each of the last two validations (900k and 1M), with no damage episode at either. The binding policy is the final checkpoint, so it must not be a lucky draw.

**Otherwise:**
- **1 and 3 hold, 2 does not:** a **tie**, not a go as configured. The round would end in ties; I diagnose where the time and the force go and report, and the user decides whether to run the seeds as they are or change something first.
- **1 or 3 fails:** **no-go.** I diagnose the failures from the dev rows and the checkpoints; no seeds.
- **The run crashes for a code reason I can fix cheaply:** fix it, record it here, relaunch once. Otherwise stop and report.

**The step count (read from the validation curve; it sets the round's length and does not gate the go):**
- **1M is right** if validation first reaches 58/60 by 600k, and the median steps to success at 1M is within 5 steps (0.25 s) of 800k's.
- **More steps (1.5M)** if validation first reaches 58/60 only after 600k, or the median steps to success still falls by more than 5 steps from 800k to 1M.
- If the curve is flat (58/60 or better and the steps within 5) from 400k or earlier, 1M is more than enough. I would still keep 1M, since the binding final checkpoint gains from a settled policy.

**Recorded beside it, no bar:** each failure kind, time and nest force p90 and max, tilt in the hand and the nest, the weld's stretch, grip closures (regrips), the arm's push on the tester, the curriculum's height over training, the run's wall time and memory.

## 4. The pilot (seed 0, 1M steps): NO-GO

*Run `runs/cell_unload_r1_pilot_seed0` at clean `dc7d7ab`. It ran 12:53 to 14:32 (1 h 39 min, 162 steps/s, beside the pick's round-3 trainings) and exited cleanly. Peak memory was 0.66 GB for the learner process. sha256 prefixes: `final_model.zip` `339d8cea9320e583`, `final_vecnormalize.pkl` `5666d3251220bb0d`, `env_config.yaml` `46eed5603600b0f4`. The dev evaluation ran from the main checkout and took 4 min.*

### 4.1 Validation and the curriculum (the learning curve)

**Validation** (60 fixed training-stream episodes, deterministic, the carry start; `results/v4/v42_unload_r1/pilot_validation_cells.jsonl`):

| Steps | 100k | 200k-600k | 700k | 800k | 900k | 1M |
|---|---|---|---|---|---|---|
| Unloaded (of 60) | 0 | 0 | 5 | 4 | **44** | **42** |
| TA lid / TB drawer / TC pneumatic | 0/0/0 | 0/0/0 | 0/5/0 | 1/3/0 | 22/**0**/22 | 21/**0**/21 |
| Median steps to success | – | – | 116 | 115.5 | 96.5 | 83 |
| Over 50 N | 5 | 0 | 2 | 1 | 1 | 2 |
| Other failures | not held 55 | not held 60 | not held 53 | not held 51, jammed 4 | not held 14, cocked 1 | not held 16 |

**The reverse curriculum** (`pilot_curriculum.jsonl`): `high` (the highest hover start) went 5 → 25 mm by 180k, then stalled there until about 320k: the curriculum episodes succeeded 52-69 %, under the 70 % that grows it. It then climbed slowly: 38 mm at 330k, 85 mm at 425k, 128 mm at 560k, 192 mm at 695k, 288 mm at 896k, and the 300 mm cap (above the carry start, 280-290 mm over the grip point) at 988k. The carry starts (15 % of training episodes) succeeded 0 % until about 420k, under 20 % until 830k, and 53-60 % in the last 40k steps.

**The step-count read (section 3): 1M is too few.** Validation never reached 58/60, and the policy was still improving at 1M: the steps to success fell from 115.5 to 83 between 800k and 1M. The curriculum only reached the evaluated start in the last ~100k steps.

### 4.2 On `unload_dev_v1`, paired with the script (`pilot_final_unload_dev.json`)

| 200 episodes, deterministic | The pilot (final, 1M) | The script |
|---|---|---|
| **Unloaded by U1's rule** | **125/200 = 62.5 % (55.6-68.9)** | 200/200 |
| by tester: TA lid / TB drawer / TC pneumatic | 64/67 / **0/67** / 61/66 | 67 / 67 / 66 |
| failures | **not held 68** (TB 67, TA 1), **over 50 N 7** (TC 5, TA 2) | none |
| jammed / cocked | 0 / 0 | 0 / 0 |
| only this failed / only the script (exact McNemar p) | 75 / 0 (p < 1e-4) | |
| time, successes: median / p90 / max | **4.50 / 4.93 / 5.70 s** (TA 4.6, TC 4.4 median) | 5.95 / 7.70 / 7.80 s (TA 5.85, TC 5.85) |
| paired median time, policy − script (125 both succeed; 95 % bootstrap) | **−1.30 s (−1.35, −1.25)**: TA −1.2, TC −1.4 | |
| nest force (2 ms, whole unload), median / p90 / max | 17.1 / **31.4** / 92.7 N | 8.1 / **17.6** / 29.4 N |
| p90 nest force, policy / script (95 % bootstrap of the difference) | **1.79×** (+9.3 to +20.7 N) | |
| nest force while held | 14.1 / 19.3 / 28.5 N | 5.1 / 9.8 / 12.9 N |
| over 30 N / over 50 N | 22 / 7 | 0 / 0 |
| tilt in the hand at the end | 0.78 / 1.17 / 1.76° | 0.23 / 0.72 / 0.81° |
| tilt in the nest (max while held in it) | 1.75 / 2.42 / 3.21° | |
| weld stretch in the nest (a jam > 2 mm) | 0.47 / 0.96 / 1.43 mm | |
| the arm's push on the tester, p90 / max | 67.6 / 111.9 N | |
| grip closures | 1 at most (no regrip) | 1 |

**Against the targets (a dev read):**
- **U1: missed.** 75 failures, against at most 2 allowed.
- **U2: met where it succeeds.** About 1.3 s faster, on both the lid and the pneumatic tester.
- **U3: missed.** The force is 1.8× the script's, not 20 % under it.
- **The dev read is a miss.**

**By section 3's rule: NO-GO.** Item 1 fails (125/200, where at least 198 are needed). Item 3 fails (44 and 42 of 60 at 900k and 1M, where at least 58 are needed, with damage at both). Item 2 alone holds (U2). No seeds were launched.

## 5. Diagnosis

Probes: `probes/ur1_start_probe.py` runs a checkpoint from the curriculum's own start heights on training-stream episodes (reset seeds 700000+, the cell's camera, deterministic; not an evaluation set). It records each episode's outcome, how close the TCP came to the grip point and a trace every 10 steps.

**1. The drawer (TB, 67 of the 75 dev failures): the 90° wrist turn is never learned.**
- At the drawer the commanded grasp closes across the drawer, so the hand starts **90° off** the commanded yaw (lid and pneumatic: a small turn).
- From the carry start the final policy descends to about 100 mm over the grip point and turns the wrist to within only 25-30° of the commanded yaw. It then drifts 45-50 mm sideways, to the edge of the ±5 cm action box, and stays there for the rest of the 15 s without closing the fingers. The dev TB rows show the same: no grip closed, and the hand target clipped by the action box in a median 278 of 300 steps.
- **From the curriculum's hover starts it unloads the drawer:** 9-10/10 from 0-100 mm and 7/10 from 200 mm (`pilot_final_starts_TB.json`). The carry start: **0/10**.
- **Why:** the curriculum's hover starts put the open hand over the module **already at the commanded yaw** (section 2.6 of the env doc). So the drawer's turn appears only in carry-start episodes at the drawer, about 5 % of training (15 % carry share × a third), and their only reward for it is the turn potential (1 per rad, about 1.6 for the whole turn).
- The policy had partly learned it and then lost it. From the carry start at the drawer it unloaded **4/10 at 700k and 1/10 at 800k** (`pilot_700k_800k_starts_TB.json`). Validation had TB 5/14 and 3/14 there, then 0/14 at 900k and 1M. Over the same steps the lid and the pneumatic tester went from 0 to 22/23. A reading, not tested: the fast descent the policy settled on there leaves the wrist short of the turn at the drawer.

**2. Over 50 N (7 dev episodes; 1-2 per validation): a spike when the fingers close on a moving hand.**
- Every damage episode ends at 1.85-2.2 s with the fingers closed once and the module **not yet held**: the force came at the grip, before any pull.
- At the cell's 50 ms sample these episodes read only 2.6-6.6 N. The peak is a 2 ms spike of 50-93 N.
- The policy descends fast and starts the grip while still moving (the pick's pilot did the same). Its lowest TCP before the grip is 6-12 mm over the grip point (median; the window allows a grip from 5 mm below to 20 mm above). The script settles at the centre first.
- The reward's force cost (0.05 per N above 10 N) charges a single 90 N step about 4, under the −10 for damage, and only when it happens. The pull itself is also harder than the script's (14 against 5 N median while held) and tilts the module more (0.8° against 0.2° in the hand).

**3. The curriculum was slow, not stuck.** From 5 mm to the 300 mm cap took ×1.5 steps that each needed a window over 70 %. Training's own success sat at 52-71 % throughout, so `high` grew only on the windows that cleared 70 %. The carry start was reached at about 900k, which left about 100k steps to learn from it.

## 6. Recommendation (for the user; nothing changed)

- **Do not launch the three seeds at this config.** A seed would most likely end like this one: no drawer, about 3 % over 50 N, U1 missed.
- **How this pilot counts is the user's call.** It is round 1's seed 0, at the round's config and full length, so a changed config would be round 2 of 3. Alternatively, round 1 could be counted as unfinished with a re-piloted config, as the place's round 1 was given extra pilots.
- **What I would change, for a new one-seed pilot before any seeds:**
  1. **Train the turn at every height.** Draw the hover starts' wrist yaw between the carry yaw and the commanded one, instead of at the commanded yaw. Alternatively, raise the carry share, or oversample the drawer in the carry starts. This is the drawer's whole failure; more steps alone did not keep it (4/10 at 700k → 0/10 at 1M).
  2. **2M steps** (1M provisional, now measured too few). The carry start was reached at about 900k; at about 160 steps/s beside other work, 2M is about 3.5 h per seed.
  3. **Against the grip spike** (U1's 50 N), one of these, to be piloted:
     - a force cost on contact before the grasp from a lower threshold, or a steeper one;
     - the grip interlock also requiring the hand nearly still;
     - the grip window's top lowered from 20 mm.
     The first two follow the pick's notes. Any of them costs some time, and U2's margin is about 0.8 s.
- **Not a target or config error,** but two things to know:
  - The targets' section 5 describes one-seed pilots read on training-stream validation, never the dev set. This pilot's dev read was asked for, and it is recorded here as round 1's seed-0 dev read.
  - `configs/cell_unload_ppo_r1.yaml` keeps the grip's log std free (−1.0). The pick and the place needed a late ceiling for their one-shot grip/release decisions. Nothing here shows the grip noise to be a problem yet: the deterministic policy closes once when it gets there.

## 7. The user's decision (2026-12-08): this pilot is round 1

**Round 1 is spent; it is this one-seed run** (`cell_unload_r1_pilot_seed0`). It was read on `unload_dev_v1` because the brief asked for it, against the targets' section 5 rule that one-seed pilots are read on training-stream validation only. That dev read informed the diagnosis, so the run counts as a development round. The unload has **rounds 2 and 3** left. Recorded in [v4_2_targets.md](v4_2_targets.md) section 4.3; no target changed.

**Round 2** takes the three changes of section 6, and its one-seed pilot is judged on training-stream validation and probes only ([v4_2_unload_r2.md](v4_2_unload_r2.md), branch `v42-unload-r2`).

## Files

- **Code:** `scripts/evaluate_unload_policy_dev.py` (the dev evaluator), `probes/ur1_start_probe.py` (start-height probe).
- **Tests:** `tests/test_unload_dev_eval.py`.
- **Results** (`results/v4/v42_unload_r1/`):
  - `pilot_final_unload_dev.json`: the final checkpoint on `unload_dev_v1`, paired with the script.
  - `pilot_validation_cells.jsonl`, `pilot_curriculum.jsonl`, `pilot_time.txt`: the run.
  - `pilot_final_starts_all.json`, `pilot_final_starts_TB.json`, `pilot_700k_800k_starts_TB.json`: start-height probes with traces. `pilot_300k_starts_all.json` is from the probe's first version, with no traces.
- **The run** (untracked): `runs/cell_unload_r1_pilot_seed0` in the main checkout (checkpoints every 100k). Logs: `~/scratch/logs/v42_unload_r1/` (`launch_pilot.sh`, `pilot.log`, `dev_final.log`, `chain.log`).
- **Re-run:**
  - `uv run python scripts/train.py --config configs/cell_unload_ppo_r1.yaml --seed 0 --name <name> --runs-dir <runs>`
  - `.venv/bin/python scripts/evaluate_unload_policy_dev.py <run> --out <json>`
  - `.venv/bin/python probes/ur1_start_probe.py <run>@final [--tester TB] [--heights 0,25,carry] --n 10 --out <json>`
