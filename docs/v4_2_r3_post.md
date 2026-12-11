# v4.2 unload round 3: from the pilot's end to the lock decision

**Tooling only, 2026-12-10. Nothing here has been launched or armed.** The branch `v42-r3-post` (worktree `~/projects/polypanda_r3post`) starts at `v42-cell` 50d5bc4. That commit has the place-gap replay (`probes/place_gap_replay.py`), its judge and model C (`docs/v4_2_cell.md` sections 10-15).

The rules applied here are the committed ones, unchanged:
- variant B's pilot gate: `docs/v4_2_unload_r3.md` section 4, plus item 6 of section 7.3;
- round 3's lock rule: `docs/v4_2_targets.md` section 4.3 (0713235), as amended on 2026-12-10 for model C (`v4_2_unload_r3.md` section 8). Both docs are on `v42-unload-r2`.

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
