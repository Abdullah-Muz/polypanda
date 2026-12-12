# v4.2 the unload skill: development round 3 (the last)

**Approved by the user on 2026-12-10. Written and committed before round 3 trains, and before the place-gap replay's result on round 2's rows is known.** Nothing here has been launched. The lock rule is in [v4_2_targets.md](v4_2_targets.md) section 4.3 (0713235): round 2's rule, unchanged; if round 3 fails, the unload stays scripted for v4.2.

## 1. Why a round 3, and what the user approved

Round 2 locks nothing. Seed 1 misses U1 on `unload_dev_v1` (192/200, McNemar 8/0, p 0.0078), so part (a) of round 2's rule fails whatever seed 2 and the replay show ([v4_2_unload_r2.md](v4_2_unload_r2.md) section 6). Two findings shaped round 3:
- **The finals land wherever the last updates left them.** At a constant 1e-4, seed 1's final was 49/60 after 55/60 at 1.9M, and seed 0 dipped to 50/60 at 1.3M and 44/60 at 1.8M.
- **The module is handed over off-centre along the fingers:** median +4.27 mm (seed 0) and +7.78 mm (seed 1), against −1.37 mm for the script. That is about ten times the place's training range on that axis (`docs/v4_2_cell.md` section 10.1 on `v42-cell`).

The approved terms:
1. **The learning rate decays linearly to 0**, as in the pick's round 3 (`learning_rate_final: 0.0`).
2. **A longer run:** 3M steps, "confirm or adjust from round 2's curves". Adjusted to **4M**, which the user chose on 2026-12-10 in place of the 3M; section 2 gives the reasons.
3. **A centring reward only if the place-gap replay fires under model E** (`docs/v4_2_cell.md` section 10 on `v42-cell` 80b2d00, fix (iv)). The replay decides, not the developer. Both variants are prepared now:
   - **A:** the decay and the length only.
   - **B:** A, plus a training-only centring cost at the hand-off. Its weight and shape are written below, before the replay's result is known.
4. **A pilot for B only:** one seed, with pilot 2's gate plus an offset check on the training stream. A goes straight to three seeds.
5. **The lock rule:** round 2's, plus "if round 3 fails, the unload stays scripted for v4.2".

| | Variant A | Variant B |
|---|---|---|
| PPO config | `configs/cell_unload_ppo_r3a.yaml` | `configs/cell_unload_ppo_r3b.yaml` |
| Env | `configs/cell_unload_r2p2.yaml` (round 2's, unchanged; the file round 2's seeds train on) | `configs/cell_unload_r3b.yaml` (round 2's plus `reward.centre`) |
| Learning rate | 1e-4 linearly to 0 | the same |
| Steps per seed | 4M, from scratch | the same |
| Runs | `cell_unload_r3a_seed{0,1,2}` | the pilot `cell_unload_r3b_pilot_seed0`, then `cell_unload_r3b_seed{0,1,2}` |
| Runs when | the replay on round 2's rows does not fire under model E (no firing, or model I only) | the replay fires under model E for any seed |

Everything else is round 2's: the PPO settings (4 envs × 1024 steps, `torch_threads: 1`, the same noise and network), the reverse curriculum with its hover-only raise, the turned hover starts from 50 mm up, the stillness rule, the training-only stretch camera, the 15 s budget, and validation every 100k on the same 60 training-stream episodes.

## 2. The step count: 4M, not 3M (the user, 2026-12-10)

**Decided by the user on 2026-12-10: 4M steps per seed, in place of the 3M in the round-3 terms.** The reason is the learning-rate total:
- A linear decay from 1e-4 to 0 over T steps gives T/2 steps' worth of the starting rate.
- Over 3M that is 1.5M: less than round 2's 2M at a constant 1e-4, at the end of which seed 1 was still learning.
- Over 4M it is 2M, round 2's whole budget.
- PPO's KL never neared `target_kl`'s stop in round 2, so the rate set the size of each update.

The evidence follows. The user had approved 3M, "confirmed or adjusted from round 2's curves"; this section adjusted it to 4M before any launch, and the user chose 4M. All numbers are from the training stream (`probes/ur3_step_count.py`, output in `results/v4/v42_unload_r3/r2_curves_for_length.txt`). No dev number is used, and seed 2 is not read.

**Round 2's validation** (60 training-stream episodes; the drawer, TB, of 14 in brackets):

| Steps | 0.7M | 0.8M | 1.0M | 1.2M | 1.3M | 1.5M | 1.6M | 1.7M | 1.8M | 1.9M | 2.0M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed 0 | 18 (0) | 37 (4) | 51 (5) | **60 (14)** | 50 (9) | 59 (14) | 60 (14) | 56 (12) | 44 (6) | 58 (12) | 60 (14) |
| Seed 1 | 16 (0) | 28 (2) | 44 (1) | 43 (2) | 48 (7) | 54 (9) | 49 (10) | 51 (6) | 54 (11) | **55 (9)** | 49 (7) |

Both curricula reached the carry start (0.3 m) at about 0.8M (785k and 807k). After that the two seeds differ:
- **Seed 0 had learned the task by about 1.5M.** Its hover starts' success rate (training, with the action noise) reached 0.85 at 1.5M and stayed at 0.79-0.85 to 2M. Its validation was 59-60/60 at 1.5M, 1.6M and 2.0M, between the dips.
- **Seed 1 was still learning at 2M.** Its hover rate was 0.58 at 1.2M, 0.76 at 1.5M, 0.77 at 1.8M and 0.83 at 1.9M-2.0M: it reached seed 0's plateau only in the last 0.1-0.2M. Its validation never passed 55/60, nor its drawer 11/14. Its failures were mostly grips that never held (`not_held`, 3-10 per validation), not the force spikes.

**The update size was set by the learning rate, not by `target_kl`.** PPO's mean KL per update (TensorBoard `train/approx_kl`) was 0.013-0.017 at the median in every quarter of both runs, p90 at most 0.021, against the 0.03 at which an update stops. The clip fraction was 0.15-0.20. So the KL limit almost never cut an update short, and a lower rate means proportionally smaller steps, less a little for the clip binding less often. This is why the rate × steps measure below is the one used.

**Why not 3M.**
- A linear decay to 0 over T steps gives the run a total of T/2 steps' worth of the starting rate.
- At 3M that is **1.5M steps at 1e-4**: less than round 2's 2M, which seed 1 did not finish on. At round 2's 1.5M, seed 1 was at 54/60 with the drawer at 9/14 and a hover rate of 0.76.
- Under a 3M decay, the run accumulates round 2's 1.2M (when seed 0 first reached 60/60) only by about 1.66M steps, and never accumulates round 2's 1.9M.
- 3M would suit a seed like seed 0, which had learned the task by round 2's 1.5M. It would stop a seed like seed 1 at about its round-2 1.5M state, annealed, and that state was well short of U1.
- Round 3 locks only if all three seeds meet U1, and this is the unload's last round. Round 2 had one such seed in two.

**What the decay does not settle.** The 3M run has 1.5× round 2's samples. With smaller steps, each sample may teach more than at a constant 1e-4, so 3M could still be enough. No decayed unload run exists to say. The pick's round 3 decayed to 0, but it was warm-started from round 1, so it does not measure a run length from scratch. The heuristic and the KL reading both point to 4M. The size of the effect is not measured.

**Why 4M.**
- The total is **2M steps at 1e-4, round 2's whole budget.**
- The rate stays at or above half its start until 2M, so the curriculum (about 0.8M in round 2, at 0.8× the rate here) and the drawer get round 2's pace.
- The last 1M runs below 0.25e-4, where the swings seen at a constant 1e-4 (the dips at 1.3M and 1.8M, and seed 1's final) should settle.
- The rate × steps measure is a heuristic. PPO's step is also bounded by `target_kl` 0.02 and the clip. But it is the only measure here that compares a decayed run with round 2's curves, and both readings point the same way.

**The cost.** Round 2's 2M took 2:37-2:45 per seed with two seeds at once (`seed{0,1}_time.txt`), so 4M takes about 5.5 h per seed:
- **A:** seeds 0 and 1 together, then seed 2: **about 11 h**, plus about 6 min of dev evaluation per seed.
- **B:** the pilot **about 5.5 h**, then the seeds about 11 h.
- At 3M these would be about 8.3 h and 4.1 + 8.3 h.

A longer run carries little risk of over-training: the last 1M runs at a quarter of the starting rate or less, and the seed's policy is the final checkpoint either way.

**Where 4M is carried:**
- `total_timesteps` in the two PPO configs (ab4e7a4);
- the two assertions in `tests/test_unload_r3.py` that tie the length to 4M (the step count, and the decayed budget equal to round 2's);
- the pilot gate's last two validations below (3.9M and 4M);
- `STEPS` in the launchers' `common.sh`.

## 3. Variant B's centring cost (weight and shape, fixed now)

**The term** (`UnloadRewardConfig.centre`, `centre_free_mm`, `centre_cap`; `CellUnloadEnv.centre_cost`):

    centre = − min(8, 1.0 × (max(0, |x| − 1 mm) + max(0, |z| − 1 mm)))      (x, z in mm)

- **The offset:**
  - x is along the pads and z along the fingers: the module's centre in the TCP frame (`CellUnloadEnv.in_hand`).
  - It is the same measure as the evaluator's `in_hand_mm`, against the cell's belief that the module is centred at the TCP.
  - y (across the pads, the closing axis) is not costed: the fingers centre it.
- **When:** once, at the hand-off, on the step the finish move runs, with the module held in the carry posture. It applies whatever the outcome (success or failure), so a failed hand-off never escapes it. No other step has the term.
- **Weight 1 per mm past a 1 mm band per axis, capped at 8.** On round 2's medians, the cost would be:

  | Hand-off | x, z (mm) | Cost |
  |---|---|---|
  | seed 0's median | −1.29, +4.27 | 3.56 |
  | seed 1's median | −0.41, +7.78 | 6.78 |
  | the script's median | −0.10, −1.37 | 0.37 |
  | seed 1's max along the fingers | z +18.1 | 8 (capped) |

  - **The scale** is about a third to two thirds of the success bonus (10): enough to move the grip height, which the policy sets itself (`grip_low`/`grip_high` −5 to +20 mm around the grip point).
  - **The cap of 8 stays under the success bonus**, so a successful but off-centre hand-off still pays more than any failure (−5) or than holding to the budget. The cost cannot buy a failure.
  - **It stays under the safety terms:** a 50 N spike costs damage (−10) plus the lost success (10).
  - **The 1 mm band** is about the script's own hand-off along the fingers (−1.37 mm), well inside the 3 mm the reports count. Along the pads, the camera's error (training: σ 1.5 mm clipped at 4 mm) is not the policy's to fix, so the band keeps most of it free.
- **Training only.** `CellUnloadConfig.for_evaluation` sets `centre` to 0. Validation during training, the probes, `unload_dev_v1`, the one-shot sets and the cell's `PolicyUnload` all run round 2's env exactly (`B.for_evaluation() == r2p2.for_evaluation()`, tested).
- **With `centre` 0 (the default and round 2's env), the reward is exactly as before:** no `centre` term in any step's terms.

## 4. Variant B's pilot: plan and go / no-go (written before it runs)

**The run:** seed 0 of `configs/cell_unload_ppo_r3b.yaml`, 4M steps, run `cell_unload_r3b_pilot_seed0` in main's `runs/`, from this worktree at a clean commit. It is launched detached, once, behind markers (section 5).
- **Judged on training-stream validation and probes only. `unload_dev_v1` is not read for a pilot.**
- **The probes:** as round 2's pilots (`probes/ur2_pilot_reading.py`, the final checkpoint, deterministic, the evaluated carry start, the cell's camera, each draw run by the policy and by the speed-matched script):
  - **A:** 100 episodes, all testers, reset seeds 730000-730099;
  - **B:** 30 at the drawer, reset seeds 740000-740029.

**GO to variant B's three seeds if all of the following hold.** This is pilot 2's gate (v4_2_unload_r2.md section 5.3), with its last two validations moved to the end of the longer run, plus item 5:
1. **Validation:** at least **58/60** at each of the last two validations (**3.9M and 4M**), with no episode over 50 N at either.
2. **The drawer from the carry start:** probe B at least **29/30**.
3. **No 2 ms spike over 50 N** in probe A or probe B (130 episodes).
4. **Reliable and faster than the script, on probe A:**
   - at least 99/100, and not significantly more failures than the script (exact McNemar);
   - the paired median time (policy − script, over the episodes both succeed on) at most −0.5 s, its 95 % bootstrap interval wholly below 0.
5. **Centred along the fingers (new):** in **each** of probe A and probe B, the median |z| at the hand-off over the policy's successful episodes is at most **3.0 mm**. That is `in_hand_at_handoff.policy.along_fingers_z_mm.abs_p50_p90_max[0]` in the probe's output (`probes/ur2_pilot_reading.py`, through `evaluate_unload_policy_dev.in_hand_summary`), against the cell's belief. The median of |z| is used, not the signed median: it cannot pass on offsets that cancel.

**Read, not gated:**
- the signed medians and the counts over 3 mm on each axis, for the policy and the script;
- the curriculum's arrival at the carry start;
- U3, the refused moving grips, the tilt.

**Otherwise NO-GO:** I commit the diagnosis (training-stream probes only) and stop. Since this is the last round, a NO-GO goes to the user with the numbers. There is no second B pilot without asking.

## 5. The launchers (prepared, not armed)

Three run-once scripts in `~/scratch/logs/v42_unload_r3/`, with the shared checks in `common.sh`:
- `launch_r3a_seeds.sh`
- `launch_r3b_pilot.sh`
- `launch_r3b_seeds.sh`

Each runs its checks in the foreground. It refuses, printing the reason and logging it to `chain.log`, unless all of the following hold:
- **Round 2 is over:** its `chain.log` says ALL DONE, and no round-2 seed is training.
- **The tree:** the branch is `v42-unload-r2`, and the tree is clean (`src configs scripts probes tests docs`).
- **The commits:** HEAD contains the rule commit 0713235 and round 3's code commit ab4e7a4. The env source and the three round-3 configs are unchanged since ab4e7a4, and round 2's env file since 468545b.
- **The configs:** `total_timesteps` 4M (`STEPS` in `common.sh`), a starting rate of 1e-4, `learning_rate_final: 0.0`, A's env round 2's, and B's env with the centre weight, band and cap above.
- **Its own GO marker exists:** `GO_A`, `GO_B_PILOT` or `GO_B_SEEDS`.
  - The markers are written only on the coordinator's go, and `GO_B_SEEDS` only after the pilot's GO is committed.
  - B's seeds also need the pilot's `.started` marker, both probe files and `R3B PILOT DONE` in `chain.log`.
- **Run once:** no `.started` marker of its own or of the other variant exists, no marker of the other variant exists, and no run dir it would create exists.

Once every check passes, it writes its `launch_*.started` marker, logs the start with the commit, and re-runs itself detached: `setsid -f env R3_CHILD=1 bash <itself> > <itself>.out 2>&1 < /dev/null`. The detached copy skips the checks. So the launch is just `bash ~/scratch/logs/v42_unload_r3/<launcher>.sh`.

**What they run:**
- Training uses the worktree's `.venv/bin/python` (not `uv run`, which may sync the environment), with `/usr/bin/time -v`. Exit codes are logged.
- Seeds 0 and 1 train together, then seed 2.
- After each seed: `scripts/evaluate_unload_policy_dev.py` on its final checkpoint, paired with the script, with the in-hand report, to `dev_r3{a,b}_seed{s}.json`.
- The pilot runs only the probes, never dev.

The launchers were exercised once on 2026-12-10, before this version, with no marker. Each refused at its first check (round 2 not ALL DONE), which is logged in `chain.log`. None has been armed.

## 6. Files and tests

- **`src/polypanda/environments/cell_unload.py`:**
  - `UnloadRewardConfig.centre` (default 0), `centre_free_mm` (1.0) and `centre_cap` (8.0);
  - `CellUnloadEnv.centre_cost`;
  - the term at the hand-off, only when `centre` is not 0;
  - `for_evaluation` zeroes `centre`.
- **The configs, new files only** (no existing config edited): `configs/cell_unload_ppo_r3a.yaml`, `configs/cell_unload_ppo_r3b.yaml`, `configs/cell_unload_r3b.yaml`.
- **`tests/test_unload_r3.py` (13 tests):**
  - A is round 2's seeds' config with only the decay and the length;
  - the rate falls linearly from 1e-4 to 0, and `learning_rate_final` 0.0 is not taken for "none";
  - B is A with its env, and B's env is round 2's plus the three reward values;
  - B is training-only: `for_evaluation` equals round 2's;
  - the cost's shape (the band, y not costed, round 2's medians, the cap, zero when not held, the weight);
  - two speed-matched scripted episodes (TA and TB) in round 2's evaluated env and with the cost on give the same observations, outcome and rewards at every step but the hand-off's, which differs by exactly the cost; round 2's env has no `centre` term.
- These tests, `tests/test_unload_r2p2.py`, `tests/test_cell_unload.py`, `tests/test_unload_v42_oneshot.py` and `tests/test_unload_dev_eval.py` pass: 51 tests.

**The cost is inert when off, against the code before it** (`probes/ur3_centre_inert.py`; output in `results/v4/v42_unload_r3/centre_inert.txt`, 22 of 22 checks pass). The same fixed-seed rollouts were run under 0713235's code (a `git archive` of the rule commit, whose `src` is round 2's 468545b) and under ab4e7a4's. They were compared bit for bit: observations, every reward and reward term, the end flags and the outcome.
- **Round 2's training env** (curriculum on, random actions, 3 episodes of 5, 300 and 300 steps), **its evaluated env** (the speed-matched script on TA, TB and TC; random actions, 2 × 300 steps), and **B's training env with the cost off**: identical to 0713235's.
- **B's evaluated env:** identical to round 2's evaluated env under 0713235, for the same 5 episodes.
- **B as trained, with the cost on:**
  - The random episodes reach no hand-off and are identical, with no `centre` term.
  - The three scripted episodes have identical observations and outcomes, and the same reward at every step but the finish step's. That one is lower by exactly the cost: 0, 0.53 and 0.97.

**Round 2's seed 2 is unaffected.** Its relaunch (2026-12-10 10:55) trains and evaluates from its own clean worktree, `~/projects/polypanda_unloadr2s2`, at 0713235, and imports no code from this branch.

## 7. Amendment of 2026-12-10: variant B along the pads, on the cell's belief (after the replay)

**Written after the place-gap replay's result was known, and approved by the user on 2026-12-10 after seeing it.** Sections 3 and 4 were written before the replay and stand as written. This section replaces B's term along the pads and adds an item to B's pilot gate. Nothing has been launched.

### 7.1 Why

**The replay fires.** On round 2's seeds 0 and 1 it fires under both model E and model I (`docs/v4_2_cell.md` section 12 on `v42-cell` 239a908). Under the round-3 terms, round 3 is therefore **variant B**: its pilot first, then three seeds. Seed 2 cannot change this.

**What the place needs along the pads.** A follow-up read of the committed rows (the cell agent's, descriptive) found:
- **The real cell behaves like model I** (at 48106ed). A learned grip leaves the cell's in-hand belief `sensing.in_hand_from_grasp` with the camera estimate the grip aimed by (`TestCellController._on_attach`). The place takes that belief as its input.
  - Along the pads, the belief is the true offset minus the camera's horizontal error, seen in the TCP frame at the grip.
- **The locked place was trained only on scripted grasps' beliefs:** x from −0.11 to +0.14 mm along the pads, z from −2.2 to −0.3 mm.
- **Under model I it places well only near that range:** about 59/67 and 31/32 with |belief x| ≤ 0.5 mm, but only about 50-60 % at 1-3 mm.
- **An offset along the fingers alone seems tolerated.**

So the first B (sections 3-4: a 1 mm band on the true offset, and a gate on |z| only) could pass its pilot and still leave the place failing in the cell.

**A first revision was withdrawn before implementation.** It costed and gated the **true** x with a 0.5 mm band. It was withdrawn because the place's input is the belief, not the true offset. I measured the speed-matched script on 40 training-stream draws (round 2's evaluated env, the cell's camera, reset seeds 730000-730039):

| The script, successful hand-offs | median \|x\| | p90 \|x\| | share ≤ 0.5 mm |
|---|---|---|---|
| **The cell's belief x at the grip** (the place's input) | **0.022 mm** | 0.065 mm | 100 % |
| The true x at the grip | 0.59 mm | 1.35 mm | 38 % |
| The true x at the hand-off | **0.72 mm** | 1.65 mm | 38 % |

The committed probes agree on the script's true x at the hand-off: a median |x| of 0.74 mm on pilot 2's probe A, 0.62 mm on its probe B, and 0.57 mm on dev. From these numbers:
- **A gate on the true x would fail the script itself.** The true x is mostly the camera's error: σ 0.8 mm per axis gives a median |e_x| of about 0.54 mm. The place was trained to absorb that error (truth minus belief, −3.4 to +1.5 mm along x).
- **A cost on the true x would reward beating the camera.** The policy also sees the nest's independent estimate, so it could learn to fuse the two. In the cell, that moves the belief off 0.
- **The script's belief is about 0 because it aims at the estimate.** That is the grip the place was trained on.

### 7.2 The amended cost (variant B, training only)

    centre = − min(8, 4.0 × max(0, |x_b| − 0.5 mm) + 1.0 × max(0, |z| − 1 mm))      (mm)

- **x_b, along the pads, is the cell's belief at the grip:** `in_hand_from_grasp(env.ctl, env.seen)`'s x, recorded as the module attaches (`CellUnloadEnv.grip_belief`).
  - It is taken at every grip that holds, including a held curriculum start's grip, and the last one counts, as the cell's `_on_attach` does.
  - Recording it is a read only. If no grip was noted, the true x is used; this cannot happen at a hand-off, which needs a held module.
- **z, along the fingers, is unchanged:** the true offset at the hand-off. The camera keeps the true height, so z has no camera error, and belief z and true z differ only by slip after the grip.
- **When:** unchanged. Once, on the step the finish move runs, whatever the outcome.
- **The cap is 8**, under the success bonus of 10, so a successful hand-off still pays more than any failure.
- **Training only:** `for_evaluation` clears every centring field. The term runs only when `centre` or `centre_x` is non-zero.

| \|x_b\| along the pads | 0.5 mm | 1 mm | 1.5 mm | 2 mm | ≥ 2.5 mm |
|---|---|---|---|---|---|
| Its part of the cost | 0 | 2 | 4 | 6 | 8 (the cap) |

**Why weight 4 past 0.5 mm:**
- The band is the place's good range: about 59/67 and 31/32 within 0.5 mm.
- A belief offset of 1-2 mm, where the place falls to 50-60 %, costs 2-6: a fifth to three fifths of the success bonus. That is clearly worse than centring, which costs 0.
- The script's own grips pay nothing along the pads (|x_b| p90 0.065 mm).
- On three scripted hand-offs the whole cost comes to 0, 0.33 and 0.56, all of it from z.

**The config:** `configs/cell_unload_r3b.yaml` adds `centre_x: 4.0`, `centre_free_x_mm: 0.5` and `centre_x_belief: true`. Its z values and cap are unchanged (`centre: 1.0`, `centre_free_mm: 1.0`, `centre_cap: 8.0`). Its header has an amendment note, and its earlier text is kept.

### 7.3 B's pilot gate, amended

Section 4's gate, items 1-5, is unchanged. That is pilot 2's gate with its validations at 3.9M and 4M, plus the median |z| ≤ 3.0 mm. One item is added:

6. **The belief along the pads:** in **each** of probe A and probe B, the median |x_b| over the policy's successful episodes is at most **0.5 mm**.
   - The field is `cell_belief_at_grip.policy.x_abs_p50_p90_max[0]` in `probes/ur2_pilot_reading.py`'s output.
   - Its p90 (`[1]`), the signed median and the count over 0.5 mm are reported, not gated.

**Reported, not gated:**
- the true |x| at the hand-off (`in_hand_at_handoff.policy.along_pads_x_mm`);
- the script's values of each, from the same probe.

### 7.4 Files, tests and inertness

- **`src/polypanda/environments/cell_unload.py`:**
  - `UnloadRewardConfig.centre_x`, `centre_free_x_mm` and `centre_x_belief`. Their defaults, None, None and False, give section 3's first shape.
  - `CellUnloadEnv._note_grip` and `grip_belief`;
  - the outcome's `grip_belief_mm`;
  - `centre_cost` as above;
  - `for_evaluation` clears every centring field.
- **`probes/ur2_pilot_reading.py`:** each row keeps `grip_belief_mm`, and the summary's `cell_belief_at_grip` covers the policy and the script.
- **Not changed:** `scripts/evaluate_unload_policy_dev.py`. Its rows keep their keys, so the dev JSON has no belief. If round 3's replay should use the belief, that is a change for the cell agent to ask for before round 3's seeds finish.
- **`tests/test_unload_r3.py`, 25 tests.** With `tests/test_unload_r2p2.py`, `test_cell_unload.py`, `test_unload_v42_oneshot.py`, `test_unload_dev_eval.py`, `test_unload_r1.py`, `test_unload_r2.py`, `test_cell_actors.py`, `test_v42_sets.py` and `test_fast_scripts.py`: 132 pass and 2 are skipped. They cover:
  - round 2's and A's envs carry no centring cost;
  - B's env is round 2's plus the six values;
  - B as evaluated is round 2's;
  - the first shape (round 2's medians) and the amended shape (the belief, not the true x, along the pads; the cap; the fallback);
  - the scripted hand-off test under both shapes;
  - the grip's belief equals `in_hand_from_grasp` at the attach, is near 0 along the pads for the script, and is in the outcome;
  - a held curriculum start notes its grip.
- **Inertness, against 0713235's code:** 22 of 22 checks pass (`results/v4/v42_unload_r3/centre_inert_amended.txt`), the same rollouts as section 6.
  - The outcome is compared with the new `grip_belief_mm` key set aside, which 0713235's code lacks. Every other key is bit-identical.
  - Round 2's (and A's) training and evaluated envs, B's env with the cost off, and B as evaluated are identical to 0713235's.
  - B as trained differs only by the `centre` term on the finish step: 0, 0.33 and 0.56 on the three scripted episodes.
- **The launchers' code-commit check** names this amendment's commit. Their config check reads the three new values.

### 7.5 The dev evaluator keeps the belief (2026-12-10, the coordinator's request; additive)

Round 3's place-gap replay should be able to use the belief the cell actually passes to the place, so `scripts/evaluate_unload_policy_dev.py` now records it. Until now it was not changed (7.4).
- **Each row**, the policy's and the script rerun's, keeps `grip_belief_mm` next to `in_hand_mm`.
- **The summary** gains `cell_belief_at_grip`: the policy, and the script if it was rerun.
- **Nothing else changes.** `tests/test_unload_dev_eval.py::test_the_grip_belief_is_additive_to_round_2s_rows` runs the env's scripted unload in round 2's env for evaluation on the first two `unload_dev_v1` episodes. It finds every field of round 2's committed rows exactly: seed 0's dev run's script rerun (`results/v4/v42_unload_r2/dev_seed0.json`), the same env and episodes. The belief is the only new key.
- **Round 2's seed 2** evaluates from its own worktree at 0713235 and is not affected.
- **The launchers** pin the evaluator too: their code-commit check names this commit, and the evaluator must be unchanged since it.

## 8. Amendment of 2026-12-10: round 3's replay is judged under model C (the user)

**Decided by the user on 2026-12-10, after the model-C replay on round 2's rows (`docs/v4_2_cell.md` §13 on `v42-cell`), and before any round-3 training or result exists.** The same amendment is in [v4_2_targets.md](v4_2_targets.md) §4.3. Earlier sections stand as written.
- **Model C** is model I with the in-hand belief's x along the pads clamped to the place's training range, −0.1142 to +0.1350 mm (`docs/v4_2_cell.md` §13.2).
- **Why:** the real cell behaves like model I, and the user approved the clamp for every cell with the learned place.
- **The lock rule's part (b) for round 3:** the place-gap replay on round 3's rows must not fire under **model C**.
  - Models E and I are still run and reported, but they do not decide.
  - The trigger (§10.3: T1 and T2) is unchanged.
- **Unchanged:** part (a) (every seed meets U1 on `unload_dev_v1`), all or none, and "if round 3 fails, the unload stays scripted for v4.2".
- **Variant B** (§7) is unchanged: its cost, its pilot gate and its configs.
- **Round 3's dev rows** carry both the true offset at the hand-off (`in_hand_mm`) and the cell's belief at the grip (`grip_belief_mm`, §7.5), so the replay can read either.

## 9. Variant B's first pilot: the reading (2026-12-11): NO-GO

**The run:**
- `cell_unload_r3b_pilot_seed0`, seed 0 of `configs/cell_unload_ppo_r3b.yaml` (§7's cost), at f611456, launched 2026-12-10 15:31:59 by `launch_r3b_pilot.sh`.
- Training ended 22:36 with exit 0: 7 h 04 min, 647 MB. Other jobs shared the host.
- Final checkpoint: model `e766248301e3232c`, vecnormalize `dacd22dc2dfd758b`.
- Probe B ended 22:37 and probe A at 09:58 on 2026-12-11, both with exit 0. Probe A's 100 episodes took 11 h. The log shows no error, so the host probably slept.
- The gate was read by the coordinator's `r3_pilot_gate.py` (on `~/projects/polypanda_r3post`), and I checked it against the probe files.
- Training stream only. `unload_dev_v1` was not read.

**The gate (§4 items 1-5, §7.3 item 6):**

| Item | Bar | Pilot 1 | |
|---|---|---|---|
| 1. Validation at 3.9M and 4M | ≥ 58/60 each, none over 50 N | 60/60 and 60/60, none over 50 N | met |
| 2. Probe B (drawer, carry start) | ≥ 29/30 | 30/30 | met |
| 3. 2 ms spikes over 50 N, probes A and B | none | none (the policy's highest nest force 31.8 N) | met |
| 4. Probe A | ≥ 99/100, McNemar; median time ≤ −0.5 s, CI below 0 | 100/100 (p 1.0); −1.55 s (−1.6, −1.5) | met |
| 5. Median \|z\| along the fingers, each probe | ≤ 3.0 mm | **A 3.577, B 3.140** | **not met** |
| 6. Median \|x_b\| (the cell's belief at the grip), each probe | ≤ 0.5 mm | **A 0.694, B 3.251** | **not met** |

**Read, not gated:**
- **Signed medians:**
  - x_b: A +0.065 mm, B **−3.251 mm**. At the drawer, the belief offset is systematic: 27 of 30 are over 0.5 mm, and the p10 is 0.88 mm.
  - z: A +3.25 mm, B −1.98 mm.
  - Over 0.5 mm on x_b: A 59/100, B 27/30.
- **True |x| at the hand-off (median):** A 1.21 mm, B 3.46 mm. The script: 0.74 and 0.62 mm.
- **The script on the same draws:**
  - |x_b| median: A 0.019 mm, B 0.047 mm.
  - |z| median: A 1.27 mm, B 1.17 mm.
- **U3 (nest-force p90):** A 24.5 N against the script's 21.5 N (1.14×); B 23.8 N against 19.2 N (1.24×).
- **Training:**
  - The curriculum reached the carry start at 721k.
  - Validation was first 60/60 at 1.5M. From 2.0M on it was 58-60/60.
  - A moving grip was refused in every probe episode.

**Diagnosis (the coordinator's, checked against the code and the probe rows):**
- `centre_cost` adds the two axes and applies **one** cap: `min(cap, 4.0·max(0, |x_b| − 0.5) + 1.0·max(0, |z| − 1))`.
- **Probe B (the drawer):** the median x part alone is 4.0 × 2.75 = 11.0, over the cap of 8. On probe B's rows, 19 of 30 hand-offs sit on the cap, where the cost is flat in x **and** z. So the drawer had no gradient to centre on either axis.
- **Probe A:** the cap binds on only 17 of 100.
  - The median x part is 0.78, and x nearly met the bar (0.694 against 0.5 mm).
  - The median z part is 2.58: 1.0 per mm of z was too weak against everything else the policy is paid for.
- **Caveat:** the probes are the deterministic final policy in the evaluated env. The training stream is stochastic and includes curriculum starts, so the share on the cap during training is not measured. The probe rows are the best record available.

**What follows (the user, 2026-12-11):**
- **A second and final pilot of variant B**, with the cost corrected so that each term keeps a gradient at the observed medians and their sum stays under the cap (§11).
- **If pilot 2 is NO-GO, round 3 fails, and the unload stays scripted for v4.2** (`docs/v4_2_targets.md` §4.3). There is no third pilot.

**Files:** `results/v4/v42_unload_r3/`: `r3b_pilot_probe_A.json`, `r3b_pilot_probe_B.json`, `r3b_pilot_validation_cells.jsonl`, `r3b_pilot_curriculum.jsonl`, `r3b_pilot_time.txt`, `r3b_pilot_chain.log`.

## 10. Amendment of 2026-12-11: under model C, the place's input is the cell's belief (the user)

**Decided by the user on 2026-12-11, before any round-3 seed's rows exist.** The only round-3 results so far are pilot 1's training-stream probes (§9), and the replay does not read them. The same amendment is in [v4_2_targets.md](v4_2_targets.md) §4.3. §8 stands, with this one change.
- **What decides part (b):** the place-gap replay on round 3's dev rows under model C, with each place handed the cell's belief at the grip as recorded (`grip_belief_mm`, §7.5). This is how the real cell works. Its x is clamped to the place's training range, as §8 says.
- **Reported alongside, not deciding:**
  - model C with the input reconstructed from the true offset at the hand-off (`in_hand_mm`), as on round 2's rows;
  - models E and I.
- **Unchanged:** the trigger (T1, T2), part (a), all or none, and "if round 3 fails, the unload stays scripted for v4.2".

## 11. Variant B's second and final pilot: the corrected cost (written before it runs)

**Approved by the user on 2026-12-11** after pilot 1's reading (§9). Pilot 1's configs stay as they ran. The correction is in new files only: `configs/cell_unload_r3b2.yaml` and `configs/cell_unload_ppo_r3b2.yaml`. **No code changes:** `centre_cost` already takes each weight, band and the cap from the config (§7.4).

### 11.1 The cost (training only, once at the hand-off, as before)

    centre = − min(9, 1.5 × max(0, |x_b| − 0.5 mm) + 1.5 × max(0, |z| − 1 mm))      (mm)

- **x_b** is the cell's belief along the pads at the grip, as in §7.2. **z** is the true offset along the fingers at the hand-off.
- **Changed from pilot 1:**
  - `centre_x` 4.0 → **1.5**;
  - `centre` (z's weight) 1.0 → **1.5**;
  - `centre_cap` 8 → **9**.
- **Unchanged:** the bands (0.5 mm and 1 mm), `centre_x_belief`, when the cost applies, and training only (`for_evaluation` clears every field).
- **The cap of 9 stays under the success bonus of 10**, so a successful hand-off still nets at least +1.

**The rule it is built to** (the coordinator's, from §9): each term must keep a gradient at the observed medians, and their sum must stay under the cap there.

| At pilot 1's medians | x part | z part | Sum | Under the cap? | Pilot 1's cost there |
|---|---|---|---|---|---|
| Probe B: \|x_b\| 3.25, \|z\| 3.14 mm | 4.13 | 3.21 | **7.34** | yes (9) | 8, on the cap (11.0 + 2.14) |
| Probe A: \|x_b\| 0.69, \|z\| 3.58 mm | 0.29 | 3.87 | **4.16** | yes | 3.35 |
| The coordinator's round figures, 3.3 and 3.6 mm | 4.20 | 3.90 | **8.10** | yes | 8, on the cap |
| The script (0.02, 1.27 mm) | 0 | 0.41 | 0.41 | yes | 0.27 |

**On pilot 1's own probe rows** (the successful hand-offs), the share on the cap:

| | Pilot 1's cost | This cost |
|---|---|---|
| Probe B (30) | 19 (63 %) | 3 (10 %) |
| Probe A (100) | 17 | 3 |

The rows' median cost falls from 8.00 to 6.49 on probe B and rises from 3.99 to 4.90 on probe A.

**Why these values (the coordinator's suggestion, checked; kept as suggested):**
- **The weights are equal, 1.5 per mm on each axis.** Pilot 1 missed both bars by a few mm, and both its terms must stay live together.
  - At probe B's medians, x and z each pay 1.5 per mm of improvement.
  - At probe A's, z's pull is 1.5 per mm against 1.0 before.
- **x's weight falls from 4 to 1.5.** At 4 per mm, the drawer's systematic offset of about 3.3 mm was worth 11 alone, so it would sit on any cap under the success bonus. Under 1.5, it is worth 4.1.
- **Alternatives I checked on the same rows:**
  - x 1.0 and z 1.5 (nothing on the cap) weakens x at probe A's near-miss further.
  - z 2.0 with x 1.5 puts 27 % of probe B on the cap.
  - A cap above 9 is not allowed (it must stay under 10), and it changes almost nothing: 0 % on the cap at 12 against 10 % at 9.
- **The cost of this choice:** at probe A's near-miss along the pads (0.69 mm), the pull is 1.5 per mm instead of 4. Pilot 1's x at probe A came close to the bar under the stronger weight. Whether 1.5 keeps it there is what pilot 2 measures.

### 11.2 The pilot: plan and go / no-go

**Everything is as pilot 1 (§4, §7.3) but the env:**
- seed 0 of `configs/cell_unload_ppo_r3b2.yaml`: 4M steps, the rate decayed from 1e-4 to 0, 4 envs;
- run `cell_unload_r3b2_pilot_seed0`;
- the same probes (A: 100, reset seeds 730000+; B: 30 at the drawer, 740000+);
- the same gate, items 1-6, word for word as §4 and §7.3: median |z| ≤ 3.0 mm and median |x_b| ≤ 0.5 mm in each probe;
- training stream only.

**On GO:** variant B's three seeds `cell_unload_r3b2_seed{0,1,2}` from the same config, each read on `unload_dev_v1`, then the lock rule (§8, §10).

**On NO-GO: round 3 fails, and the unload stays scripted for v4.2.** There is no third pilot.

### 11.3 Launchers, files, tests

- **`~/scratch/logs/v42_unload_r3/launch_r3b2_pilot.sh`** (marker `GO_B2_PILOT`) is new, and run-once like the others. It also needs pilot 1's chain done (`R3B PILOT DONE`), and it refuses if variant A was armed or launched.
- **`launch_r3b_seeds.sh`** now trains `configs/cell_unload_ppo_r3b2.yaml` as `cell_unload_r3b2_seed{0,1,2}`, with dev output `dev_r3b2_seed{s}.json`.
  - It needs `GO_B_SEEDS`, pilot 2's marker, both of pilot 2's probe files and `R3B2 PILOT DONE`.
- **`common.sh`:**
  - Its code-commit pin names this section's commit. Since c1ef360, the only changes under `src configs scripts tests` are the two new configs and the tests.
  - Its config checks also read r3b2's six values and its PPO config's length and rate.
  - r3b's files are pinned unchanged.
- **`tests/test_unload_r3.py`, new tests:**
  - B2's PPO config is B's with only its env;
  - B2's env is r3b's with only the three values changed, and r3b's values are as pilot 1 ran;
  - B2 as evaluated is round 2's, with one inert difference (below), and scripted TA and TB episodes in B2's evaluated env equal round 2's step for step, with no `centre` term;
  - the shape at pilot 1's medians, the script's and the cap's;
  - at pilot 1's medians, B2 pays 1.5 per mm on each axis while pilot 1's cost sat flat on its cap at probe B's;
  - the scripted hand-off test under B2.
- **Test results:**
  - `tests/test_unload_r3.py`: 40 pass.
  - With the other nine unload files (§7.4's list), 148 pass and 2 are skipped, under `nice -n 19`, single process.
- **One inert difference, found by the tests:** `for_evaluation` clears the centring weights and the belief switch, but not `centre_cap`. So B2's evaluated config keeps cap 9, where round 2's has the default 8.
  - The cap is read only inside `centre_cost`, which runs only when `centre` or `centre_x` is set. As evaluated, both are cleared, so the cap has no effect.
  - The behavioural test above confirms it.
  - The code was left as pilot 1 ran it, so pilot 2 runs exactly pilot 1's `src` (pinned in `common.sh`) and §7.4's inertness evidence still applies.

## 12. Pilot 2 stopped by the user's cut-off (2026-12-11)

Pilot 2 (`cell_unload_r3b2_pilot_seed0`, launched 10:11:31 at 4943545) was stopped at 12:00 on 2026-12-11 by the user's decision to end all work at noon before moving to a new computer. Training was killed with its whole process session. It did not reach 4M steps, and its probes never ran, so **its gate was not read and round 3 was not judged.** Last validation line: `Eval num_timesteps=1500000, episode_reward=19.65 +/- 3.91`. Last curriculum record: `"timesteps": 1494664`. Its logs are in `results/v4/v42_unload_r3/r3b2_pilot_stopped/`; its partial run directory is in the GitHub pre-release `archive-2026-12-11`.

What this means, pending the user's decision: by §9 and the targets doc §4.3, the unload stays scripted for v4.2 (outcome B, 13 cells) unless the user chooses to rerun pilot 2 from scratch. A rerun takes about 5–7 h, under the same corrected cost, gate and launcher, with the run directory moved aside first. The pilot-1 diagnostic in `v42-r3-post` docs/v4_2_r3_post.md §6 suggests that even a passing pilot would likely fail the replay rule under model Cb, because the learned place fails beyond about 2 mm along the pads. See `future-place-tolerance` docs/future_place_tolerance.md (a proposal).

## 13. The cut-off withdrawn: pilot 2 rerun from scratch (the user, 2026-12-11 evening)

The user withdrew the noon cut-off (§12) because the work stays on this machine, and asked to continue. Pilot 2 is therefore **rerun from scratch**: same configs (`configs/cell_unload_ppo_r3b2.yaml`, `configs/cell_unload_r3b2.yaml`), same code, same launcher (`launch_r3b2_pilot.sh`) and the same gate (§4, §7.3, §11.2), unchanged and still written before the run. The stopped run is not resumed, so no checkpoint of it feeds the rerun.

- The stopped run directory was moved to `runs/_killed/cell_unload_r3b2_pilot_seed0_noonstop_20261211`. Its log and curriculum stay in `results/v4/v42_unload_r3/r3b2_pilot_stopped/`.
- The launcher's run-once marker was renamed to `launch_r3b2_pilot.started.noonstop_20261211`. The rename is noted in the chain log.
- The rule is unchanged: a NO-GO ends round 3 and the unload stays scripted for v4.2. There is still no third pilot. The stopped run's numbers to 1.5M steps are not a reading and decide nothing.

## 14. Variant B's second pilot: the reading (2026-12-12): NO-GO

**The run:**
- `cell_unload_r3b2_pilot_seed0`, seed 0 of `configs/cell_unload_ppo_r3b2.yaml` (§11's cost), at 976a72e, launched 2026-12-11 20:23:46 by `launch_r3b2_pilot.sh` (the rerun from scratch, §13).
- Training ended 01:53 with exit 0: 5 h 30 min, 648 MB. An unrelated job shared the host for at least part of the run (seen at about 23:00).
- Final checkpoint: model `5be08d87db4ae7f4`, vecnormalize `e5bd640c010bfe7a`.
- Probe B ended 01:54 and probe A at 01:57, both with exit 0. Probe B's 30 episodes took 51 s, probe A's 100 2 min 13 s.
- The probe files record git `dde1e33`, not the launch's `976a72e`: the launcher runs the probe script from the `v42-unload-r2` worktree, whose HEAD had moved to `dde1e33` during training. `dde1e33` changes only `docs/v4_2_unload_r3_outcome_drafts.md` (`git diff --stat 976a72e dde1e33`), so the probes ran the launch's code. The trained model's `metadata.yaml` records `976a72e`, clean.
- The gate was read by the coordinator's `r3_pilot_gate.py` (on `~/projects/polypanda_r3post`), and checked against the probe files' rows (medians of |z| and |x_b| recomputed).
- Training stream only. `unload_dev_v1` was not read.

**The gate (§4 items 1-5, §7.3 item 6):**

| Item | Bar | Pilot 2 | |
|---|---|---|---|
| 1. Validation at 3.9M and 4M | ≥ 58/60 each, none over 50 N | 60/60 and 60/60, none over 50 N | met |
| 2. Probe B (drawer, carry start) | ≥ 29/30 | 30/30 | met |
| 3. 2 ms spikes over 50 N, probes A and B | none | none (the policy's highest nest force 31.9 N) | met |
| 4. Probe A | ≥ 99/100, McNemar; median time ≤ −0.5 s, CI below 0 | 100/100 (p 1.0); −1.5 s (−1.575, −1.45) | met |
| 5. Median \|z\| along the fingers, each probe | ≤ 3.0 mm | **A 3.020, B 1.691** | **not met** |
| 6. Median \|x_b\| (the cell's belief at the grip), each probe | ≤ 0.5 mm | **A 1.687, B 2.865** | **not met** |

**Read, not gated:**
- **Signed medians:**
  - x_b: A **−1.687 mm**, B **−2.865 mm**. Across the testers, the belief offset is systematic: 85 of 100 are over 0.5 mm, and the p10 is 0.31 mm. At the drawer, the belief offset is systematic: 28 of 30 are over 0.5 mm, and the p10 is 1.50 mm.
  - z: A +2.71 mm, B −0.77 mm.
  - Over 0.5 mm on x_b: A 85/100, B 28/30.
- **True \|x\| at the hand-off (median):** A 1.57 mm, B 2.97 mm. The script: 0.74 and 0.62 mm.
- **The script on the same draws:**
  - \|x_b\| median: A 0.019 mm, B 0.047 mm.
  - \|z\| median: A 1.27 mm, B 1.17 mm.
- **Over 3 mm (the true offset at the hand-off; §4 lists these), policy / script:** along the pads A 17/0, B 15/0; along the fingers A 50/0, B 9/0.
- **\|x_b\| over 2 mm** (where the clamped place mostly failed in pilot 1's diagnostic, `v42-r3-post` docs/v4_2_r3_post.md §6.3): A 41/100, B 22/30. Item 6 bounds the median, not this tail. Of these, with z in the hand below −2 mm (the place-tolerance table's cliff): A 9, B 6.
- **The cost on the probe rows** (this pilot's cost, min(9, 1.5·max(0, \|x_b\| − 0.5) + 1.5·max(0, \|z\| − 1)), the successful hand-offs): on the cap A 7/100, B 5/30; median cost A 4.88, B 4.11; median x part A 1.78, B 3.55; median z part A 3.03, B 1.04.
- **U3 (nest-force p90):** A 23.2 N against the script's 21.5 N (1.08×); B 24.2 N against 19.2 N (1.26×).
- **Tilt in the hand (median):** A 0.40°, B 0.58° (the script 0.28° and 0.70°).
- **An early place-gap prediction (a rough read, not a gate; it decides nothing):** from the single-axis place-tolerance table (`future-place-tolerance` `5de1669`) and these 130 probe rows (not dev rows; no seed was trained, so no replay was run), about 213, 227 and 285 of 312 expected places for place seeds 0, 1 and 2 under model Cb, a net loss of about 92, 84 and 27 against a trigger of 4. Its own check: on pilot 1 (place seed 0) it predicted 233 under Cb against 233 actual; on round 2's rows, far outside the table, it was off by 15-42 places, optimistic outside the table's grid. Its structural error is larger than its Monte Carlo interval. (`~/scratch/claude/predict/out/pilot2_20261212_0735/prediction.txt`, not committed.)
- **Training:**
  - The curriculum reached the carry start at 552k (its raise passed 0.05 m at 406k and 0.1 m at 466k).
  - Validation was first 60/60 at 1.6M. From 1.5M on it was 58-60/60.
  - Validation history (success of 60, every 0.5M): 0.5M 0, 1.0M 49, 1.5M 59, 2.0M 58, 2.5M 60, 3.0M 60, 3.5M 60, 4.0M 60. Episodes over 50 N from 1.5M on: at 1.5M, 3.1M.
  - A moving grip was refused in every probe episode.
  - train.py: 18900 s of training at 212 steps/s, git dirty: False (the /usr/bin/time wall time above includes start-up and any standby).

**Diagnosis (training-stream probes only, as §9's; drafted from the probe rows above):**
- **The cap no longer explains the miss.** §11's cost sits on its cap for 7 of 100 hand-offs in probe A and 5 of 30 in probe B, against 17/100 and 19/30 under pilot 1's cost (§9). At the medians both terms are live: the x part is 1.78 (A) and 3.55 (B), the z part 3.03 (A) and 1.04 (B).
- **Against pilot 1, z improved, and x_b moved as §11.1 warned:**
  - median \|z\|: A 3.577 → 3.020, B 3.140 → 1.691. Item 5 failed on probe A alone, by 0.020 mm.
  - median \|x_b\|: B 3.251 → 2.865, still systematic at the drawer (28 of 30 over 0.5 mm). A 0.694 → 1.687 (85 of 100 over 0.5 mm): the price §11.1 named for cutting x's weight from 4 to 1.5 per mm.
  - The belief offset is one-signed in both probes (signed medians −1.687 and −2.865 mm).
- So with a gradient on both axes, 1.5 per mm was not enough to bring either median under its bar against everything else the policy is paid for. The policy stayed reliable and faster (100/100, 30/30, −1.5 s).
- **Caveat** (as §9): the probes are the deterministic final policy in the evaluated env. The training stream is stochastic and includes curriculum starts, so the share on the cap during training is not measured.

**What follows (§11.2):** a NO-GO on the second and final pilot ends round 3. **Round 3 fails, and the unload stays scripted for v4.2** (`docs/v4_2_targets.md` §4.3). There is no third pilot. The outcome (S1) record follows in the next section.

**Files:** `results/v4/v42_unload_r3/`: `r3b2_pilot_probe_A.json`, `r3b2_pilot_probe_B.json`, `r3b2_pilot_probe_A.log`, `r3b2_pilot_probe_B.log`, `r3b2_pilot_gate.json` (the gate reader's output), `r3b2_pilot_validation_cells.jsonl`, `r3b2_pilot_curriculum.jsonl`, `r3b2_pilot_train_eval.txt` (the training log's validation lines), `r3b2_pilot_time.txt`, `r3b2_pilot_chain.log`.

## 15. Round 3's outcome: the unload stays scripted for v4.2 (2026-12-12)

This section is the (S) draft of `docs/v4_2_unload_r3_outcome_drafts.md` (written 2026-12-11, before the outcome), filled in, with (S1). That file is superseded by this section and removed in the same commit, as its header said ("the other draft is deleted"); its (L) draft does not apply. It stays in git history at `dde1e33`.

**How round 3 went before its seeds**

**The terms** (the user, 2026-12-10; rule `0713235`):
- the learning rate decayed linearly to 0, over 4M steps per seed;
- variant B, chosen by the place-gap replay on round 2's rows (it fired under models E and I): a training-only centring cost at the hand-off, with one pilot first;
- the lock rule: round 2's, all or none;
- "if round 3 fails, the unload stays scripted for v4.2";
- part (b) is judged under model C (2026-12-10), with the place's input taken from the cell's belief at the grip (model Cb, 2026-12-11). Both amendments were made before any round-3 seed's rows existed.

**Pilot 1 (`cell_unload_r3b_pilot_seed0`, 2026-12-10/11): NO-GO.**
- **Met, items 1-4:**
  - validation 60/60 at 3.9M and 4M, none over 50 N;
  - probe B 30/30;
  - no spike over 50 N;
  - probe A 100/100 (McNemar p 1.0), median −1.55 s (CI −1.6 to −1.5).
- **Missed, item 5** (median |z| along the fingers ≤ 3.0 mm): probe A 3.577, probe B 3.140.
- **Missed, item 6** (median |x_b|, the cell's belief along the pads at the grip, ≤ 0.5 mm): probe A 0.694, probe B 3.251.
- At the drawer, the belief offset was systematic: 27 of 30 over 0.5 mm, signed median −3.25 mm.

**Why pilot 1 failed: the cost's specification, not the training.**
- Pilot 1's cost was `−min(8, 4.0·max(0, |x_b| − 0.5) + 1.0·max(0, |z| − 1))` (mm). It was the 2026-12-10 amendment of variant B, specified by the coordinator; the unload agent implemented it and wrote its rationale (§7.2).
- The rationale set x's weight against the place's good range. It did not check where the **sum** would sit against the **one shared cap** at the offsets the policy would actually produce.
- At the drawer, x's term alone was about 11 at the median, over the cap of 8. On pilot 1's probe-B rows, 19 of 30 hand-offs sat on the cap, where the cost is flat in x and z alike. So the drawer had no gradient to centre on either axis.
- Elsewhere (probe A, 17 of 100 on the cap), x nearly met its bar, but z's 1 per mm was too weak.
- The training itself did what it was paid for: it was reliable, faster than the script, and 60/60 at the end.
- Diagnosis: the coordinator's, checked against the code and the probe rows (§9).

**The correction** (the user, 2026-12-11; one final B pilot; §11):
- the cost is now `−min(9, 1.5·max(0, |x_b| − 0.5) + 1.5·max(0, |z| − 1))`;
- the bands, the belief along the pads, training-only, the gate, the probes, 4M steps and seed 0 are unchanged;
- no code changed: two new configs, with pilot 1's configs kept as they ran;
- at pilot 1's medians the cost is 7.34 (probe B) and 4.16 (probe A), both under the cap;
- on pilot 1's probe rows, the share on the cap falls to 3/30 and 3/100;
- the price of the change: x's pull near the bar is 1.5 per mm instead of 4.

**Pilot 2 (`cell_unload_r3b2_pilot_seed0`, rerun from scratch, launched 2026-12-11 20:23:46 at `976a72e`; read 2026-12-12, §14):**
- The first launch (10:11:31 at `4943545`) was stopped at 12:00 by the user's noon cut-off, at about 1.5M steps, before its probes. The user withdrew the cut-off that evening, and pilot 2 was rerun from scratch under the same configs, launcher and gate (§12-13; `~/scratch/logs/v42_unload_r3/chain.log`).
- The stopped run was not resumed: no checkpoint of it feeds the rerun, and its numbers are not a reading and decide nothing.

| Item | Bar | Pilot 2 |
|---|---|---|
| 1. Validation at 3.9M and 4M | ≥ 58/60 each, none over 50 N | 60/60 / 60/60, none over 50 N |
| 2. Probe B | ≥ 29/30 | 30/30 |
| 3. 2 ms spikes over 50 N | none | none |
| 4. Probe A | ≥ 99/100, McNemar; median time ≤ −0.5 s, CI below 0 | 100/100 (McNemar p 1.0); −1.5 s (CI −1.575 to −1.45) |
| 5. Median \|z\|, each probe | ≤ 3.0 mm | **A 3.020**, B 1.691 (**not met**) |
| 6. Median \|x_b\|, each probe | ≤ 0.5 mm | **A 1.687, B 2.865** (**not met**) |

- Reported, not gated: the share of hand-offs on the cap (A 7/100, B 5/30), signed medians (x_b A −1.687, B −2.865 mm; z A +2.71, B −0.77 mm), U3 (the nest-force p90 1.08× the script's on probe A, 1.26× on probe B), and training time (5 h 30 min wall clock; train.py's 18,900 s at 212 steps/s).

**Which way it failed: (S1) Pilot 2 was NO-GO** (2026-12-12, read at 01:57 by `scripts/r3_pilot_gate.py` on `v42-r3-post`), on items 5 and 6 (table above). Under the user's terms of 2026-12-11, a NO-GO on the second and final B pilot ends round 3. No seeds were trained.

**The consequence** (`docs/v4_2_targets.md` §4.3, as written before round 3):
- The unload stays scripted for v4.2. Every v4.2 cell takes the speed-matched scripted unload (the compliant pull), and the learned chain reports the unload as scripted.
- There is no round 4 and no one-shot. `unload_final_v1` and `unload_stretch_v1` stay untouched.
- `configs/cell_locks.yaml` gets no `unload` entry. The cell runs take outcome B of the readiness doc (`docs/v4_2_cell_run_readiness.md` on `v42-figures`; it is not on the integration branch).

**What the three rounds showed (for the record, no bar):**
- **The learned unload can be reliable and faster.**
  - Round 2: seeds 0 and 2 met U1 on dev at the limit (198/200 each); seed 1 missed it (192/200, p 0.0078).
  - All three were 1.35-1.55 s faster than the script.
  - Round 3's pilot 1: 100/100 and 30/30 on its training-stream probes, 1.55 s faster. Pilot 2: the same counts, 1.5 s faster.
- **It was harsher on the nest:** U3 was missed by every round-2 seed, at 1.47-1.65× the script's nest-force p90. (Pilot 2's training-stream probes: 1.08× and 1.26×; not a U3 reading.)
- **Its grip is not where the cell expects it.**
  - Round 2's seeds handed over +4.3 to +7.8 mm high along the fingers (median), and scattered along the pads.
  - The locked place, trained on the script's hand-offs, lost 29-97 places net in 312 under model C on round 2's rows.
  - Round 3 tried to fix this with a training-only centring cost. Pilot 1's cost was mis-specified, and its drawer hand-offs stayed about 3.3 mm off along the pads in belief.
  - Pilot 2, with the cost corrected, still handed over off-centre along the pads: median |x_b| 1.687 mm (probe A) and 2.865 mm (probe B), one-signed (signed medians −1.687 and −2.865 mm), with |x_b| over 2 mm in 41 of 100 and 22 of 30 hand-offs. Along the fingers it improved on pilot 1 (median |z| 3.020 and 1.691 mm), but probe A's still missed its bar.
- **What it would take** (not proposed for v4.2): a hand-off the place tolerates, either a place trained on learned unloads' hand-offs or an unload whose grip is centred by construction. Plus a gentler pull for U3.
- **Next (the user, 2026-12-12):** a learned unload is to be pursued in the next release, not in v4.2, with a place that tolerates its hand-offs and a fresh round pre-registered before it runs. This is a plan, not a result: nothing has been run for it, and it changes nothing in v4.2.

**Said plainly:**
- Round 3's first pilot was lost to a cost specification error. Its cap was shared by both axes and sat on the drawer's median offset. The error was found by the pilot's gate, diagnosed from its probe rows, and corrected once with the user's approval.
- The corrected cost still did not centre the grip enough to pass items 5 and 6: probe A's median |z| was 3.020 mm against a bar of 3.0, and the median |x_b| was 1.687 mm (A) and 2.865 mm (B) against 0.5. The policy stayed reliable and faster on the training stream (100/100, 30/30, −1.5 s).
