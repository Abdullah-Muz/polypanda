# v4.2 unload round 3: from the pilot's end to the lock decision

**Tooling only, 2026-12-10. Nothing here has been launched or armed.** The branch `v42-r3-post` (worktree `~/projects/polypanda_r3post`) starts at `v42-cell` 50d5bc4. That commit has the place-gap replay (`probes/place_gap_replay.py`), its judge and model C (`docs/v4_2_cell.md` sections 10-15).

The rules applied here are the committed ones, unchanged:
- variant B's pilot gate: `docs/v4_2_unload_r3.md` section 4, plus item 6 of section 7.3;
- round 3's lock rule: `docs/v4_2_targets.md` section 4.3 (0713235), as amended on 2026-12-10 for model C (`v4_2_unload_r3.md` section 8). Both docs are on `v42-unload-r2`.

**Amended 2026-12-11 (section 6).** Pilot 1 was NO-GO, and the user approved a second and final B pilot. Its run is `cell_unload_r3b2_pilot_seed0`, and the seeds are `cell_unload_r3b2_seed{s}`. Part (b) is now judged under **model Cb**, which takes the place's input from the cell's grip belief. The names and the deciding model in sections 1-5 are superseded by section 6; everything else stands.

## 1. The pieces

| Piece | Where | What it does |
|---|---|---|
| The pilot gate reader | `scripts/r3_pilot_gate.py` | Reads the round-3 `chain.log`, `r3b_pilot_probe_{A,B}.json` and the pilot run's `eval/cells.jsonl`, and prints GO, NO-GO or PENDING (exit 0, 1 or 2). It writes nothing. |
| The per-seed post chain | `~/scratch/logs/v42_r3_post/launch_r3post_seed{0,1,2}.sh`, with `common_r3post.sh` | Waits for the seed's training and dev eval, then runs the place-gap replay under E, I and C, its judge, and the draft. |
| The lock rule's draft | `scripts/r3_lock_verdict.py` | Reads the three dev reads and their judgements, and writes `r3_verdict_draft.{md,json}`: LOCK, NO LOCK or INCOMPLETE. It is a draft for the user and never a lock. |

**The gate's items, as the reader applies them.** Missing or malformed input never counts as met.

1. In `eval/cells.jsonl`, the validations at 3.9M and 4M (steps rounded to 100k) each have `n` 60, `success` at least 58, and `damage_episodes` 0.
2. Probe B: the policy succeeds in at least 29 of 30.
3. No policy row in probe A or probe B has `peak_force` over 50 N.
4. Probe A:
   - (a) at least 99/100, and exact McNemar on the rows: more policy-only failures with p < 0.05 fails;
   - (b) `paired.U2_time.all` has a median of at most −0.5 s and a CI upper bound below 0.
5. In each of probe A and B, `in_hand_at_handoff.policy.along_fingers_z_mm.abs_p50_p90_max[0]` is at most 3.0 mm.
6. In each of probe A and B, `cell_belief_at_grip.policy.x_abs_p50_p90_max[0]` is at most 0.5 mm.

The reader also checks each probe file's identity: the pilot's `@final`, the n, the seed stream and the tester. It reports the section's "read, not gated" values beside the gate.

**The dev eval is not repeated.** `launch_r3b_seeds.sh` already runs `scripts/evaluate_unload_policy_dev.py` after each seed (`train_and_dev`, writing `dev_r3b_seed{s}.json`). The post chain waits for its `dev eval exit` line.

## 2. The sequence

1. **The pilot ends.** `~/scratch/logs/v42_unload_r3/chain.log` gets `R3B PILOT DONE`, after the training (4M, about 5.5 h from 15:31) and probes B and A (a few minutes).
2. **Read the gate:**

       ~/projects/polypanda_r3post/.venv/bin/python ~/projects/polypanda_r3post/scripts/r3_pilot_gate.py [--json]

   Each item is printed with its value and its bar. The verdict is PENDING until the chain is done, with exit 0 for training and both probes.
3. **NO-GO:** stop. Per section 4, the diagnosis (training-stream probes only) goes to the user. There is no second pilot without asking. Do not create `GO_R3POST`.
4. **GO:** on `v42-unload-r2`, the pilot's reading is committed to the docs. The r3 launchers need a clean tree, and src, configs, scripts, probes and tests unchanged since c1ef360. Then the coordinator writes `~/scratch/logs/v42_unload_r3/GO_B_SEEDS` and runs `bash ~/scratch/logs/v42_unload_r3/launch_r3b_seeds.sh`.
5. **Arm the post chains (the user's go).** This can happen before or after step 4, because each chain waits for its seed:

       touch ~/scratch/logs/v42_r3_post/GO_R3POST
       bash ~/scratch/logs/v42_r3_post/launch_r3post_seed0.sh
       bash ~/scratch/logs/v42_r3_post/launch_r3post_seed1.sh
       bash ~/scratch/logs/v42_r3_post/launch_r3post_seed2.sh

   Each one checks, writes `r3post_seed{s}.started`, and detaches (`setsid -f nice -n 10`).
6. **Seeds 0 and 1:** they train together (about 5.5 h), then each runs its dev eval (about 6 min). On the `cell_unload_r3b_seed{s} dev eval exit 0` line, post chain s:
   1. checks the dev file;
   2. runs `check` and `check --model C` (40 episodes each, which must match the committed rows);
   3. runs the 6 replays (`{script,policy}` × `{E,I,C}`, 312 episodes of `place_dev_v1`, unload seed s paired with place seed s), 8-21 min each;
   4. runs `judge` (E and I) and `judge --models C`;
   5. rewrites the draft.

   At most 2 jobs run at once across the three chains (two `flock` slots), so seeds 0 and 1 together take about 1-1.5 h. This runs beside seed 2's training.
7. **Seed 2:** it trains after seeds 0 and 1 (about 5.5 h), then its dev eval. Its post chain then takes about 35-45 min, and its draft is the complete one.
8. **The draft:** `~/scratch/logs/v42_r3_post/r3_verdict_draft.md` and `.json`. To re-run it by hand:

       cd ~/projects/polypanda_r3post && .venv/bin/python scripts/r3_lock_verdict.py

   Its defaults are round 3's paths. Its exit code is 0 for LOCK, 1 for NO LOCK and 2 for INCOMPLETE.
   - **NO LOCK** as soon as any seed misses U1 or fires under C (all or none).
   - **INCOMPLETE** while evidence is missing or inconsistent and nothing has failed.
   - **LOCK** only with all three U1 met, no firing under C, and each C judgement built from that seed's own dev file (the `unload_digest` check).
   - E and I, and U2 and U3, are reported and do not decide. For the lock commit, the draft also lists each seed's checkpoint hashes and training commit.
9. **Write-up, then the user's decision** (targets 4.3's order: dev, then the replay, then the lock or the stop):
   - the dev reads go on `v42-unload-r2`, and the replay's outputs and tables (`results/v4/v42_r3_post/place_gap/`) are committed here;
   - the user approves or rejects the draft.
   - **On LOCK:** the lock commit, `configs/cell_locks.yaml` (`unload`), and `unload_final_v1` once at the lock commit, as targets 4.3 says. None of this is done by these scripts.
   - **On NO LOCK:** the unload stays scripted for v4.2. There is no round 4 and no one-shot.

## 3. What the post chain checks

**Before arming (foreground; a refusal is printed and logged to `chain.log`):**
- `GO_R3POST` exists, and the seed's `.started` marker does not.
- Variant A was never launched, and round 3's `chain.log` exists.
- The worktree is on `v42-r3-post` and clean (`src probes scripts tests configs data docs` and the replay's reference results).
- HEAD contains 50d5bc4 and c63da7d.
- The replay, its env code, its reference rows, data and configs are unchanged since 50d5bc4, and the verdict script is unchanged since c63da7d.
- The venv imports this worktree's `src`.
- None of the seed's replay or judge outputs exists.

**After the wait (detached; a failure is logged as STOP in `status_seed{s}` and nothing more is run):**
- The dev eval's exit is 0, and `GO_R3POST` still exists (deleting it disarms the chain).
- The dev file is complete, and it is `cell_unload_r3b_seed{s}@final` on `unload_dev_v1` (n 200, U1 present).
- The dev file's commit is clean, contains c1ef360, and has c1ef360's evaluator. This is read with `git merge-base` and `git diff` on the unload worktree, which writes nothing.
- The worktree is still as checked before, and src, probes and scripts are unchanged since the marker.
- The dev file's sha256 is recorded in `inputs_seed{s}.sha256`.

**Outputs:**
- results: `~/projects/polypanda_r3post/results/v4/v42_r3_post/place_gap/`;
- logs, status and markers: `~/scratch/logs/v42_r3_post/`.

**After a crash or a WSL restart** (a paused or killed chain does not survive one): read `status_seed{s}`.
- If none of that seed's replay outputs exists, move its `.started` and `.done` markers into a `crashed_<date>/` folder and relaunch.
- Otherwise ask the user first. Per `v4_2_cell.md` 10.2, only a crashed job is rerun.

## 4. Tests

These are the relevant tests only, under `nice 19` (the pilot is training):
- **`tests/test_r3_post.py`: 31 passed**, and 42 together with `tests/test_place_gap_replay.py`. `ruff check` passes on the new files.
- **The gate reader on fixtures:**
  - GO with every item exactly at its bar;
  - each item's miss gives NO-GO naming only that item (12 cases);
  - a missing belief field and a wrong probe file are each not met;
  - PENDING cases;
  - `main` leaves every file unchanged;
  - round 2's real pilot-2 probes parse to the committed 5.4 reading (30/30, 0 spikes, 99/100 with p 1.0, −1.50 s; |z| 4.71 mm, item 6 absent).
- **The draft on round 2's real outputs: NO LOCK.** Seed 1 misses U1 (192/200, 8/0, p 0.0078), and C fires for all three seeds (net losses 29, 97 and 63). On the full dev files, every replay run's `unload_digest` matches its dev file.
- **The draft on synthetic cases:**
  - a synthetic pass gives LOCK, as a draft;
  - E firing alone still gives LOCK;
  - one seed firing under C, or one U1 miss, gives NO LOCK;
  - missing evidence gives INCOMPLETE, unless something failed;
  - a C run built from another dev file blocks the lock;
  - another run, checkpoint or set is refused;
  - conflicting judgements are flagged.
- The replay's input guard accepts round 3's dev header and refuses a final set.
- **The launchers, with a stand-in for the replay (no simulation), in `/tmp` directories:**
  - the normal path for three seeds, with at most 2 jobs at once;
  - each STOP: dev eval exit 1, disarmed, no final model, another seed's dev file;
  - the refusals: not armed, and run once.
- **The real launchers were exercised once, unarmed:** each refused (no `GO_R3POST`), as logged in `chain.log`.
- **The plumbing in this worktree:** `place_gap_replay.py check --seed 0 --n 2` gave 0 mismatches in 4 episodes.

## 5. Open points in the rule (for the user; nothing assumed beyond what is written)

- **Which offset the replay uses.** Section 8 says round 3's dev rows carry both `in_hand_mm` (the true offset at the hand-off) and `grip_belief_mm` (the cell's belief at the grip), "so the replay can read either". The replay as committed (section 10.2) reads only `in_hand_mm`, and its model I/C belief is the true offset.
  - The real cell's belief is `grip_belief_mm`. Along the pads, that is the true offset less the camera's error.
  - Nothing here changes the replay. If the belief should feed model I/C, that is a change to the probe, and it must be decided before round 3's rows exist.
- **Targets 4.3's text before the amendment** still reads "(b) does not fire under model E", with the model-I clause. The amendment replaces both with model C. The draft applies C only and reports E and I.
- **A seed whose dev eval crashes, or whose script rerun differs from the committed rows** (`script_rerun_rows_differ`): the rule is silent. The draft reads INCOMPLETE, or flags it, and does not decide.
- **The pilot's item 1:** "no episode over 50 N" is read as `damage_episodes` 0 in `eval/cells.jsonl`, as in round 2's pilot-2 table. Item 3 counts the policy's episodes only, as round 2 did.
- **What follows a NO-GO:** the pilot's NO-GO goes to the user (section 4). Whether round 3 then counts as failed, so that the unload stays scripted, is not written.

## 6. Amendment of 2026-12-11: model Cb, pilot 2's names, and a diagnostic on pilot 1

**Why.**
- Pilot 1 (`cell_unload_r3b_pilot_seed0`) was NO-GO on items 5 and 6. This reader gave the reading: |z| A 3.577, B 3.140 mm; |x_b| A 0.694, B 3.251 mm. The record is `results/v4/v42_r3_post/pilot1_gate.json`.
- The user approved a second and final B pilot (`docs/v4_2_unload_r3.md` sections 9-11 on `v42-unload-r2`). If it is NO-GO, round 3 fails.
- The user also decided (targets 4.3, and `v4_2_unload_r3.md` section 10 at 79ad07b) that part (b) is judged under model C with the place's input taken from the cell's recorded grip belief (`grip_belief_mm`). Model C on `in_hand_mm`, E and I are reported alongside. This settles open point 1 of section 5.

### 6.1 Model Cb in the replay (`probes/place_gap_replay.py`)

**The definition.**
- **The module** is moved exactly as under E, I and C: its true centre is the set's belief plus `in_hand_mm` along x and z, and the weld moves with it.
- **The learned place** is handed the set's belief plus the row's `grip_belief_mm` along x and z (y 0, the rib unchanged), with x clamped to C's range.
- **The script place** is handed the same belief unclamped (hand-off model `Ib`), as under C it gets I's.
- So Cb differs from C only in what the place is told. The module's true place minus that belief is the cell's real error, `in_hand_mm − grip_belief_mm`.

**The input.**
- Cb takes the same successful rows, in the same order, as the other models, so the offset assignment is identical.
- If any of those rows lacks `grip_belief_mm`, Cb refuses. Round 2's rows lack it.
- The post chain checks this on the dev file before it runs any job.

**E, I and C are unchanged** (`tests/test_place_gap_replay_cb.py`, 7 tests):
- every one of the 312 hand-offs, under each round-2 seed's real offsets and assignment, for E, I and C and both actors, is byte-identical to the probe at 50d5bc4;
- the judge on round 2's committed runs reproduces the four committed judge files. `judge_seeds01.json` predates the judge's `models` key; nothing else differs;
- every committed round-2 run's offsets and digests are what the code computes today.

**`recheck`** re-runs a committed run's first episodes in simulation and compares the rows exactly. Four committed round-2 runs, 3 episodes each, gave 0 rows differ: `policy_seed0_C`, `script_seed0_C`, `script_seed2_I` and `policy_seed1_E`. The oldest runs record no `handoff_model`; `recheck` now takes their model, which is fixed in this commit.

**Also added:** `run --unload-probe` takes the unload's training-stream probe files (the policy's rows), for a diagnostic only. It refuses any input that names a set.

### 6.2 Pilot 2 and round 3's seeds (r3b2)

**The gate reader.**
- `scripts/r3_pilot_gate.py` reads pilot 2 by default (`--pilot b2`):
  - the run is `cell_unload_r3b2_pilot_seed0`;
  - its lines are `r3b2 pilot start`, `r3b2 pilot probe {B,A} exit`, `R3B2 PILOT DONE`;
  - its probes are `r3b2_pilot_probe_{A,B}.json` in `~/scratch/logs/v42_unload_r3/`;
  - the gate is the same, at 3.9M and 4M (`cell_unload_ppo_r3b2.yaml`: 4M).
  - These names were checked against `launch_r3b2_pilot.sh`, which started 2026-12-11 10:11 at 4943545.
- `--pilot b` reads pilot 1 exactly as before. Its test checks the committed reading.

**The post chains** (`~/scratch/logs/v42_r3_post/launch_r3post_seed{0,1,2}.sh`, still unarmed):
- They wait for `cell_unload_r3b2_seed{s}`'s `train ended` and `dev eval exit` lines, and read `dev_r3b2_seed{s}.json`, as the rewritten `launch_r3b_seeds.sh` writes them.
- They run `check` and `check --model C`, then 8 replays: E, I, C and Cb, each by policy and script.
- They run three judges: E and I; C; Cb.
- Then the draft, which **decides on Cb** (`scripts/r3_lock_verdict.py`; `--decides C` gives the earlier reading). Its default run name is `cell_unload_r3b2_seed{s}`.
- The replay and the draft are now pinned to b5938a4 (0a55bbd plus the `recheck` fix). The env code and the references are still pinned to 50d5bc4.
- **Time per seed:** about 45-60 min, at most 2 jobs at once across the three chains.
- **Tested** with the stand-in replay: the normal path for three seeds (at most 2 jobs at once, 39 calls, all three judges and the draft), each STOP, and a dev file without `grip_belief_mm`, which stops before any job.

### 6.3 Diagnostic: pilot 1's hand-offs through the clamped place (a reading, not a gate)

**The run** (`~/scratch/logs/v42_r3_post/diag_pilot1.sh`, run once):
- **When and where:** 10:09-10:32 on 2026-12-11, at 0a55bbd, `nice 19`, 2 jobs at once.
- **Input:** pilot 1's training-stream probes. Probe A (sha256 `93d992ccafdbfc3d`) and probe B (`6c589a69ebb63420`) give 130 successful rows (100 and 30), each with `in_hand_mm` and `grip_belief_mm`.
- **Episodes:** pooled and assigned to `place_dev_v1`'s 312 episodes by section 10.2's rule (`default_rng([20261209, 0])`): 239 from A, 73 from B.
- **The place:** the locked place of seed 0 (the pilot's seed) and the script place.
- **Not read:** `unload_dev_v1` and any final set.
- **Files:** outputs in `results/v4/v42_r3_post/diag_pilot1/` (4 runs and `judge_C_Cb_seed0.json`); logs in `~/scratch/logs/v42_r3_post/diag_pilot1/`.

**Places out of 312.** The reference is the locked place on the set as it is (305 of 312).

| Model | Policy | Net loss (lost / won) | On probe A's offsets | On probe B's (the drawer) | Script | Policy-only / script-only | T1 | Fires |
|---|---|---|---|---|---|---|---|---|
| C (input from `in_hand_mm`) | **224** | 81 (87 / 6) | 197 / 239 | **27 / 73** | 312 | 88 / 0 | yes | yes |
| **Cb (input from `grip_belief_mm`)** | **233** | **72 (79 / 7)** | 198 / 239 | **35 / 73** | 312 (as Ib) | 79 / 0 | yes | yes |

For seed 0, T2 is excepted, as in section 10.3.

**Failure kinds of the policy:**
- C: 80 not released, 6 not seated, 2 damage;
- Cb: 63 not released, 14 not seated, 2 damage.

**Cb by |x| along the pads (mm; places / episodes):**

| | ≤ 0.5 | 0.5-1 | 1-2 | 2-3 | > 3 |
|---|---|---|---|---|---|
| \|grip belief x\| (the place's input before the clamp) | 104/107 | 62/69 | 48/51 | **0/12** | **19/73** |
| \|true x − grip belief x\| (the error the place is not told) | 78/105 | 68/92 | 78/103 | 8/10 | 1/2 |
| \|true x\|, C against Cb | 52/52, 51/52 | 48/49, 48/49 | 87/90, 84/90 | 32/48, 33/48 | 5/73, 17/73 |

**What it shows** (a reading; the rule is not applied to a pilot):
- **Pilot 1's hand-offs would hurt the clamped place a lot.** The net loss is 72 under Cb and 81 under C, against the trigger's 4. Round 2's seed 0 lost 29 under C.
- **Most of the loss is the pads offset beyond 2 mm.** With the grip's |x_b| within 2 mm, the place succeeds in 214 of 227. Beyond 2 mm it succeeds in 19 of 85.
  - Of those 85, 46 come from the drawer's probe B (11 placed), where the median |x_b| is 3.25 mm. The other 39 are probe A's tail (8 placed).
  - There, the clamp tells the place the module is centred while it is 2-4 mm off.
- **Along the fingers it holds better:** 113/172 at |z| 3-5 mm.
- **The script places all 312 under both.**
- **For pilot 2:** item 6 bounds the median |x_b|, not its tail. Here the tail beyond 2 mm is what fires the rule.

### 6.4 Open points

- **Cb's belief is applied relative to the set's hand-off.** The replay offsets the module relative to the set's belief (section 10.2's definition for `in_hand_mm`), so Cb adds `grip_belief_mm` to the set's belief too.
  - The real cell's error, `in_hand_mm − grip_belief_mm`, is kept exactly.
  - A literal reading, handing the place `grip_belief_mm` itself, would differ by the set's own belief: x ≤ 0.14 mm (inside the clamp) and z from −2.2 to −0.3 mm, for both the module and the belief.
- **Along the fingers, Cb's belief z is the grip's,** not the hand-off's. Any slip after the grip is error the place is not told. For example, pilot 1's probe A episode 0 had 2.20 mm believed against 0.87 mm true. That is the real cell's case.
