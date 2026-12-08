# v4.2 the unload skill: development round 1

*Branch `v42-unload-r1` (from main `6f61c9e`), 2026-12-08. Round 1 of at most 3 for the unload ([v4_2_targets.md](v4_2_targets.md) sections 4.3 and 5). The env: [v4_2_unload_env.md](v4_2_unload_env.md); the round's choices were decided by the user on 2026-12-01 (targets 4.3). The targets are U1-U3, paired with the env's speed-matched scripted unload (`ScriptedUnloadPolicy`), which on `unload_dev_v1` is **200/200, 5.95 / 7.70 / 7.80 s, nest force 8.1 / 17.6 / 29.4 N** (median / p90 / max; `results/v4/v42_sets/unload_dev.json`).*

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
