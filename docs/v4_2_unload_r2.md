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
