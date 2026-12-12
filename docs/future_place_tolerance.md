# PROPOSAL (not approved): a learned place that tolerates off-centre hand-offs

**Status: PROPOSAL, 2026-12-11. Not approved, not implemented, nothing launched.** It is written on the branch `future-place-tolerance` (from `v42-cell` 50d5bc4, worktree `~/projects/polypanda_ptol`). No simulation, training or evaluation was run for sections 0-3. Section 4 (added later on 2026-12-11) is an evaluation-only reading run for this proposal, still not approved. Every number is copied from a committed file, named where it is used. The tables in section 1.4 were counted for this proposal by reading committed replay rows (the method is in the appendix).

It changes nothing in v4.2:
- the place lock (dbf9f6d) and `configs/cell_locks.yaml` stand;
- unload round 3's rules (`docs/v4_2_unload_r3.md`, `docs/v4_2_targets.md` section 4.3 on `v42-unload-r2`) stand;
- the running pilot `cell_unload_r3b2_pilot_seed0` decides round 3 as pre-registered, whatever this document says.

## 0. The short version

- **The lesson of unload rounds 2-3:** the locked learned place was trained only on the scripted unload's hand-offs. The learned unload hands over modules millimetres off-centre, so the all-learned chain loses places.
  - The place's training pool has the cell's belief along the pads within −0.11 to +0.14 mm.
  - The learned unload's hand-offs run to several mm along the pads and up to 18 mm along the fingers.
- **The clamp (model C) helps but cannot close the gap.**
  - It keeps the place's **input** in range, but turns the offset into an **error** the place is not told about.
  - The place absorbs that error only up to about 2 mm, and only on one side.
  - On pilot 1's hand-offs, the clamped place places 214 of 227 with the grip's belief within 2 mm along the pads, and 19 of 85 beyond that.
- **Recommendation:**
  - **(a)** a new place version trained on a hand-off pool that includes learned-unload offsets, with the offsets in its input;
  - **with (d)'s** centring on the unload side, if a later unload version is trained;
  - **(e)**, a conditional scripted re-centre, as the fallback that needs no training.
  - Timing: after the v4.2 release. Training can run beside v4.3's model training, but nothing enters a v4.3 cell, because v4.3 runs on the v4.2 cell lock.

## 1. The problem, from the files

### 1.1 What the place was trained on

- **The lock:** `configs/cell_locks.yaml` `place`: run `runs/cell_place_r2_seed{seed}@final`, lock commit dbf9f6d (2026-12-04), trained at 67074fb from `configs/cell_place_ppo_r2.yaml` on `configs/cell_place_r2.yaml`.
- **The pool:** `variation.handoff_pool: data/handoff/cell_place_handoffs_train_v2.json`.
  - 600 hand-offs from "the speed-matched scripts", seed 20261220.
  - Digest `2199608dfae5` (`docs/v4_2_targets.md` section 4.1's record); file sha256 prefix `8db7647748ae341e` (`docs/v4_2_cell.md` section 13.2).
- **The ranges** (`docs/v4_2_cell.md` section 10.1; TCP frame, mm):

| Axis | The belief (the place's `in_hand` input) | Truth minus belief (the error the place absorbs) |
|---|---|---|
| x, along the pads | **−0.11 to +0.14** | −3.43 to +1.50 (p1 −2.73, p99 +1.20) |
| y, across (closing axis) | 0 | −0.07 to +0.03 |
| z, along the fingers | **−2.20 to −0.28** | −0.44 to +0.07 |

- **The clamp's range is the belief's x min and max:** −0.1142 to +0.1350 mm (`docs/v4_2_cell.md` sections 13.2 and 14).
- Section 7b of the same doc gives the module's true place along the pads in this pool: −3.44 to +1.59 mm (1st percentile −2.74 mm).

### 1.2 What the learned unload hands over

**Round 2** (`docs/v4_2_unload_r2.md` section 6.3 on `v42-unload-r2`; `unload_dev_v1`, the successes; `in_hand_mm`, the true offset against the cell's belief centred at the TCP; mm):

| | Along the pads: median; \|p50 / p90 / max\|; over 3 mm | Along the fingers: median; \|p50 / p90 / max\|; over 3 mm | Over 3 mm on either axis |
|---|---|---|---|
| Seed 0 (198) | −1.29; 1.32 / 4.04 / 6.71; 33 | **+4.27**; 4.27 / 7.65 / 11.40; 157 | 161/198 |
| Seed 1 (192) | −0.41; 2.99 / 5.44 / 7.79; 96 | **+7.78**; 7.78 / 15.85 / **18.10**; 158 | 174/192 |
| Seed 2 (198) | −0.37; 2.42 / 6.45 / **11.00**; 87 | **+4.45**; 4.69 / 9.21 / 14.08; 136 | 165/198 |
| Script (200) | −0.10; 0.57 / 1.29 / 2.01; 0 | −1.37; 1.37 / 1.83 / 2.71; 0 | 0/200 |

The grip window allows this: −5 to +20 mm about the believed centre along the fingers (same section).

**Round 3, pilot 1** (`cell_unload_r3b_pilot_seed0`, the first centring cost; `docs/v4_2_unload_r3.md` section 9). Training-stream probes A (100 episodes, all testers) and B (30, the drawer):

| | Probe A | Probe B (drawer) | Script, A / B |
|---|---|---|---|
| \|x_b\| median: the cell's belief along the pads at the grip, which is the place's input | 0.694 | **3.251** (signed −3.251; 27 of 30 over 0.5 mm) | 0.019 / 0.047 |
| \|z\| median along the fingers at the hand-off | 3.577 (signed +3.25) | 3.140 (signed −1.98) | 1.27 / 1.17 |
| True \|x\| median at the hand-off | 1.21 | 3.46 | 0.74 / 0.62 |

- **Against the place's range:**
  - Pilot 1's median belief along the pads, at the drawer, is about 24 times the pool's largest |belief x| (3.251 against 0.135).
  - Round 2's p90 along the fingers is 7.65-15.85 mm, against a trained belief z of −2.20 to −0.28 mm.
  - The script's hand-offs, which the place was trained on, have |x_b| at 0.02-0.05 mm (median).
- **Pilot 2** (`cell_unload_r3b2_pilot_seed0`, the corrected cost of `docs/v4_2_unload_r3.md` section 11) is running. Its numbers do not exist yet and are not used here.

### 1.3 What it costs the place (the place-gap replay)

The rule is `docs/v4_2_cell.md` section 10.3. It fires at a net loss of at least 4 of 312 on `place_dev_v1` against the same place on the set as it is (T1), or on McNemar against the script (T2).

| Unload hand-offs | Model | Locked place, of 312 | Net loss | Script | Source |
|---|---|---|---|---|---|
| Round 2 seed 0 | E / I / **C** | 225 / 204 / **276** | 80 / 101 / **29** | 307 / 311 / 311 | `v4_2_cell.md` §15 |
| Round 2 seed 1 | E / I / **C** | 109 / 120 / **214** | 202 / 191 / **97** | 271 / 312 / 312 | §15 |
| Round 2 seed 2 | E / I / **C** | 176 / 184 / **249** | 136 / 128 / **63** | 280 / 312 / 312 | §15 |
| Pilot 1 (training stream, place seed 0) | C / **Cb** | 224 / **233** | 81 / **72** | 312 / 312 | `v4_2_r3_post.md` §6.3 |

**The rule fires for every case above.** The reference is 305 / 311 / 312 for place seeds 0 / 1 / 2 on the set as it is.

**The script, given the offset in its belief (I, C), places everything except one episode for seed 0** (311, 312, 312). So the task is physically feasible at these offsets, for a place that is told where the module is. Under E, where it is not told, the script also loses some at the largest offsets: 41 net for seed 1 and 32 for seed 2 (§12.3, §15).

### 1.4 Success by offset band

**Pilot 1, model Cb** (the cell's real case; `v4_2_r3_post.md` §6.3, places / episodes):

| \|grip belief x\| (the input before the clamp), mm | ≤ 0.5 | 0.5-1 | 1-2 | 2-3 | > 3 |
|---|---|---|---|---|---|
| Clamped learned place | 104/107 | 62/69 | 48/51 | **0/12** | **19/73** |

- Within 2 mm: **214/227**; beyond 2 mm: **19/85**.
- Of those 85, 46 come from probe B (the drawer), of which 11 were placed.

**Round 2 under C, by |true offset| along the pads** (`v4_2_cell.md` §13.6 and §15):

| Seed | ≤ 1 | 1-2 | 2-3 | 3-5 | > 5 |
|---|---|---|---|---|---|
| 0 | 109/119 | 93/99 | 35/38 | 33/42 | 6/14 |
| 1 | 47/52 | 40/40 | 53/61 | 59/100 | 15/59 |
| 2 | 60/62 | 66/67 | 38/42 | 58/63 | 27/78 |

**Round 2 under C, by |offset| along the fingers:**

| Seed | ≤ 1 | 1-2 | 2-3 | 3-5 | > 5 |
|---|---|---|---|---|---|
| 0 | 9/9 | 10/10 | 43/47 | 114/122 | 100/124 |
| 1 | 14/17 | 7/17 | 8/18 | 29/40 | 156/220 |
| 2 | 27/31 | 28/31 | 26/34 | 50/72 | 118/144 |

**Counted for this proposal** (appendix): by the error the clamped place is not told along the pads (row `error_mm` x, the module's true place minus the belief handed over), against the pool's trained error range of −3.43 to +1.50 mm:

| Run | error x < −3.43 (below the trained min) | −3.43 to −2.0 | −2.0 to +1.50 | > +1.50 (above the trained max) |
|---|---|---|---|---|
| Pilot 1, Cb | 8/33 | 9/43 | 130/142 | 86/94 |
| Pilot 1, C | 3/33 | 2/43 | 131/145 | 88/91 |
| Round 2 seed 0, C | 19/32 | 25/29 | 224/243 | 8/8 |
| Round 2 seed 1, C | 12/61 | 39/48 | 82/87 | 81/116 |
| Round 2 seed 2, C | 44/99 | 5/5 | 88/90 | 112/118 |

**And by the belief along the fingers that the place is handed** (row `belief_mm` z; not clamped), against the pool's −2.20 to −0.28 mm:

| Run | z below −2.20 | z within | z above −0.28 |
|---|---|---|---|
| Pilot 1, Cb | 7/64 | 24/32 | 202/216 |
| Pilot 1, C | 0/79 | 8/9 | 216/224 |
| Round 2 seed 0, C | 0/0 | 8/8 | 268/304 |
| Round 2 seed 1, C | 1/27 | 15/18 | 198/267 |
| Round 2 seed 2, C | 18/30 | 27/31 | 204/251 |

**The two together, pilot 1 under Cb:**
- error x below −2 mm with belief z below −2.20 mm: **5/55** (mostly the drawer's grips, where both are off);
- error x from −2 to +1.5 mm with z within or above the range: **128/133** (11/11 and 117/122);
- error x above +1.5 mm with z above the range: 84/92.

In round 2, where low z is rare, error x below −2 mm with z above the range still costs places: 43/60, 50/107 and 27/66 for seeds 0, 1 and 2.

### 1.5 Why the clamp only partly helps

1. **It moves the offset from the input into the error.** The clamp keeps the place's `in_hand` x inside −0.1142 to +0.1350 mm. So the place is told the module is centred while it is off by the clamped-off part, which is check 7's case (`v4_2_cell.md` §13.6, "What is left").
   - The place learned to absorb errors only in the pool's −3.43 to +1.50 mm, and only 1 % of the pool lies below −2.73 mm.
   - Beyond about 2 mm of the grip's belief it fails: 0/12 at 2-3 mm and 19/73 beyond 3 mm (pilot 1, Cb).
2. **The error is one-sided.** Errors above the trained maximum (+1.50 mm) are mostly placed (86/94, 88/91, 8/8, 81/116 and 112/118), but errors below −2 mm mostly are not (section 1.4).
   - Pilot 1's drawer is on the failing side (signed x_b −3.251 mm).
   - Why the sign matters was not investigated: no physical cause is claimed here.
   - A centring fix that bounds |x| treats both sides alike; a place fix need not.
3. **Along the fingers nothing is clamped, by design.** Clamping z would move the believed bottom away from the true one, and the release interlock reads the believed bottom (`v4_2_cell.md` §13.2).
   - A belief z above the trained range is mostly tolerated (202/216 under Cb). Below the range it is not (7/64), though there it comes together with the drawer's x error.
   - Round 2 seed 1's large offsets along the fingers still fail as "not released" under C: 76 of its 98 failures (§13.6).
4. **Under Cb the camera's error at the grip stays in the error channel**, and so does any slip after the grip.
   - That is the real cell, and no clamp can remove it.
   - For example, pilot 1's probe A episode 0 believed 2.20 mm along the fingers against 0.87 mm true (`v4_2_r3_post.md` §6.4).
5. **The clamp adds no information.** The place was never trained to act on an offset it is told about. The only input-side remedy without retraining is to hide the offset, and hiding it is what costs places beyond 2 mm.

**In net-loss terms:** on round 2's hand-offs the clamp cut the loss from 101 / 191 / 128 (I) to 29 / 97 / 63 (C). That is still 7-24 times the trigger's 4.

## 2. Options

The costs come from measured timing where the files have it; everything else is marked as not measured.

**Measured timings used below:**
- Place round 2, 1M steps: seeds 0 and 1 together **6:01 h and 6:18 h**, seed 2 alone **5:54 h** (`v4_2_place_r2.md`).
- A place round 3 was estimated at **about 18-20 h**: a change and its tests 1 h, a pilot 4 h, seeds 0 and 1 6-6.5 h, seed 2 6 h, the checks 1 h (`v4_2_place_r2.md`, the user's note of 2026-12-04).
- An unload round at 4M steps: **about 5.5 h per seed**, two at once (round 2's 2M took 2:37-2:45). A pilot plus three seeds is about 5.5 + 11 h (`v4_2_unload_r3.md` §2). Pilot 1 actually took **7 h 04 min** with other jobs on the host (§9).
- One seed's replay under E, I, C and Cb: **about 45-60 min** (`v4_2_r3_post.md` §6.2). One development run on 312 episodes: about 7.5 min for the policy and 15 min for the script (`v4_2_cell.md` §10.2).
- A physics shift: **0.25 CPU-h** (`v4_3_plan.md` §11 on `v43-dev`).
- In the cell, a failed place costs **about 17 s** plus an operator call, against about 70 s per module (`v4_2_cell.md` §10.3). The learned place gains **about 1.5 s** per place (`v4_2_targets.md` §4.1), the learned unload **1.35-1.55 s** (`v4_2_unload_r2.md` §6.2).

### (a) Train a new place version on a wider hand-off pool

**What.** The same recipe (`configs/cell_place_ppo_r2.yaml`, 1M steps; round 2's env), with **one change: the pool.** The pool mixes:
- the scripted hand-offs of `cell_place_handoffs_train_v2.json`, so the place keeps its scripted-chain performance;
- hand-offs moved by learned-unload offsets, **with the offset in both channels as the cell has it.**
  - **Input:** the grip's belief, which carries the grip's offset (`v4_2_cell.md` §11).
  - **Error:** the true offset minus the grip belief, which is the camera's error plus slip.
  - The offsets are applied with the replay's `moved_handoff`. It moves the module and its weld, and holds within 0.5 mm in the place env up to 4.7 mm (`v4_2_cell.md` §10.6).
- **The offsets come only from unload training streams** (probe and rollout rows of named runs), never from `unload_dev_v1` rows, which judge the replay (`v4_2_cell.md` §10.4 (ii), §10.5).

**Expected benefit.**
- It addresses the cause the files point to: the place's input and error ranges (§1.5).
- **Feasibility is shown by the script under I/C.** Handed the offset as belief, the speed-matched script places 311, 312 and 312 of 312 on round 2's offsets and 312 on pilot 1's (§1.3).
- If trained to the input channel, the clamp becomes unnecessary. Its range is read from the run's own pool (`place_clamp_range`), so it widens with the pool automatically.
- **How much (a) recovers is unknown until trained.** No number is claimed.

**Cost.**
- About **18-20 h** for a pilot and three seeds, by the round-3 estimate above, if 1M steps suffice.
  - A wider start distribution may need more steps. Not measured: the pilot decides.
- Plus drawing the new pool (its generation time is not recorded in the files read here).
- Plus **new sets and a one-shot**:
  - `place_final_v1` and `place_stretch_v1` were used once (2026-12-04) and cannot be reused (`v4_2_cell.md` §10.4 (ii)).
  - A one-shot set is 624 episodes per seed, as `place_final_v1` (`v4_2_targets.md` §4).
- Plus the replay per seed (45-60 min).

**Risks.**
- **Reliability on scripted hand-offs may drop.** P1 is tight: seed 1 met it at the limit (5 failures in 624), and seed 0 missed it on development (`v4_2_targets.md` §4.1). Mixing in harder starts may cost the easy ones, which is why the scripted pool stays in the mix and P1 is re-judged on scripted hand-offs.
- **The pool is only as good as the unload it was drawn from.** A later unload version with another distribution may need the pool redrawn.
- The one-sided failure (§1.5, 2) is not understood, so a wider pool may not fix it.

**Locks and evidence.**
- A **new skill version** (for example runs `cell_place_v2_seed{s}`, a new key in `cell_locks.yaml`), **not a round 3 of the v4.2 place**. The v4.2 place used its last round (`v4_2_targets.md` §4.1), and its lock, one-shot and every v4.2 cell result stay as they are.
- The new version gets its own lock, new sets with committed digests, and its own one-shot.
- Any cell using it is a new cell lock. v4.3 runs on the v4.2 cell lock (`v4_3_plan.md` §11), so place v2 cannot enter a v4.3 result without reopening v4.3's lock dependency.
- The `PLACE_CLAMP_POOL` constant and `tests/test_place_clamp.py` name `train_v2`, and would need a v2 counterpart.

### (b) A scripted re-grasp (re-centre) between unload and place, always

**What.** This is `v4_2_cell.md` §10.4 (i): set the module down at a fixed spot and re-grip it with the speed-matched scripted pick's camera-aimed grasp. The place then gets a scripted hand-off and belief.
- Pieces exist: `tray_place._regrip` (scripted, records its belief since §11) and `ScriptedTending.regrasp` with its bench set-down (§11's flagged list).

**Expected benefit.** The place's hand-offs return to its training distribution. Its references on the set as it is (305 / 311 / 312 of 312) are the plausible ceiling, not a measured result for the regripped chain.

**Cost.**
- No training.
- Cell time per module **not measured**. §10.4 estimated it as "likely several seconds, more than the learned place's 1.5 s gain". It also more than cancels the learned unload's 1.35-1.55 s.
- Development: the replay on hand-offs from the new step (from a training stream), the 2-module test shift and a smoke shift. Physics shifts at 0.25 CPU-h each.

**Risks.**
- The regrip has its own failures (set-down, re-grip), which are not measured.
- The learned chain becomes slower than the scripted chain at the hand-off, so "learned" stops buying time there.

**Locks and evidence.**
- Both locks are untouched: it is a cell change.
- Per §10.5 it is reported as a scripted helper beside the learned chain, and its time is counted against the learned cell.
- The "all-RL" claim must name it, as `v4_3_plan.md` §13 amendment 1 names the scripted presentation.

### (c) Joint fine-tuning of unload and place

**What.** Fine-tune both policies in a chained episode (unload, carry, place), so that the unload learns to hand over what the place can take and the place adapts to it.

**Expected benefit.** In principle the best match. **No evidence in the files:** no chained env exists and no run has tried it.

**Cost.** **Not estimable from existing timing.** It needs a new env, and a chained episode's step count and training length are unknown. The lower bound is one round of each skill: about 18-20 h (place) plus 16.5 h (unload).

**Risks.**
- Credit assignment across the hand-off.
- Both skills can regress on their own sets.
- Two moving distributions in one run.

**Locks and evidence.**
- **Breaks both locks.** Both skills need new versions, new sets for both, and one-shots for both.
- The v4.2 evidence chain (separately locked skills, then a cell lock) does not carry over: a jointly tuned pair is a new kind of artefact with no single-skill target to judge it by.

### (d) The unload side: a narrower grip window, or a stronger centring cost

The task's wording was "widening the unload's grip window". **The evidence points the other way.** The window of −5 to +20 mm along the fingers is what lets the learned unload grip +4.3 to +7.8 mm high at the median (`v4_2_unload_r2.md` §6.3). Widening it would allow larger offsets, so the evidence-supported variant is **narrowing** it.

**What, either or both:**
- **Narrow the grip window** along the fingers (for example toward the script's band; its |z| p90 is 1.83 mm). Along the pads, constrain the lateral aim to the camera estimate. That is how the script keeps its belief at about 0 (`v4_2_unload_r3.md` §7.1: the script's belief x median 0.022 mm, because it aims at the estimate). This would make the grip centred by construction, as the unload's outcome draft (S) puts it.
- **A centring cost:** what round 3's variant B is.
  - Pilot 1 missed both centring items: |z| 3.577 and 3.140 mm against a bar of 3.0; |x_b| 0.694 and 3.251 mm against a bar of 0.5.
  - The diagnosis was the shared cap: 19 of 30 probe B hand-offs sat on it (§9).
  - Pilot 2's corrected cost is running.

**Expected benefit.**
- The place sees in-distribution hand-offs, so its references apply.
- **A cost bounds the median, not the tail.** Pilot 1's losses came from the tail beyond 2 mm (`v4_2_r3_post.md` §6.3: "item 6 bounds the median |x_b|, not its tail"). A narrower window bounds the tail by construction, but costs the unload freedom.

**Cost.**
- One unload round: a pilot of about 5.5 h (7 h 04 min measured with other jobs on the host) and three seeds of about 11 h, plus dev evaluations (about 6 min per seed) and the replay (45-60 min per seed).
- **No v4.2 round is left:** round 3 is the last, and if it fails the unload stays scripted (`v4_2_targets.md` §4.3). So this is a new unload version after v4.2.

**Risks.**
- **A narrower window may cost the unload's reliability** (U1) and its speed (U2). Round 2's seed 1 failed its validations mostly on grips that never held (`v4_2_unload_r3.md` §2), and the window is part of how it grips.
- **A narrower window may raise nest force.** U3 was already missed at 1.47-1.65 times the script's (`v4_2_unload_r2.md` §6.2).
- **Costs can sit on a cap**, as pilot 1's did.

**Locks and evidence.** A new unload version, its own sets, lock and one-shot. The place lock is untouched.

### (e) Other options the evidence supports

**(e1) A conditional scripted re-centre, gated by the cell's own grip belief.**
- **The trigger:** do (b) only when the cell's recorded grip belief is outside a pre-registered band.
- **Why it can work:** the cell knows `grip_belief_mm` at run time, because it records the belief at every learned grip (`v4_2_cell.md` §11). Pilot 1's split, 214/227 within 2 mm against 19/85 beyond, shows the belief separates good hand-offs from bad ones.
- **The time cost is paid only on that share.** In pilot 1's assigned episodes, 85 of 312 were beyond 2 mm on |x_b|. The regrip's own time is not measured (as in (b)).
- **The 2 mm band was read after the data (pilot 1).** A real gate must be fixed on other data before it is judged: development data, or a training stream (section 3).
- Locks are untouched (a cell change). It is reported as a scripted helper, as (b).

**(e2) The place's release interlock "over the pocket".**
- Proposed after the place's round 2, as what a round 3 would have tried (`v4_2_place_r2.md` §9). The tray's interlock would also require the module believed within a few mm of the pocket's centre, so that a release on a wall's top is refused.
- **Why it matters here:** "not released" is the main failure under C and Cb (pilot 1 Cb: 63 of 79; round 2 seed 1 C: 76 of 98).
- **But:** "not released" here means the interlock refused, not that it released wrongly. So this change alone does not address it.
- It is an env change, so it needs retraining. It is noted as a candidate second change for a place v2 **only if** (a)'s first round shows wall-top releases. It should not be bundled into (a)'s first round, so the cause stays readable: one change per round, as the place's rounds did.

**(e3) Keep the clamp, and accept the loss.** No cost. The rule fires (§1.3), so this is not a fix. It is the state of the v4.2 cell if round 3 locks a learned unload whose Cb replay does not fire, in which case nothing needs fixing for v4.2.

### Summary

| | Benefit (evidence) | Training | Cell time | Locks | v4.2 evidence |
|---|---|---|---|---|---|
| (a) place v2, wider pool | addresses the input and error ranges; the script places 311-312/312 when told the offset | about 18-20 h, plus sets and a one-shot | none | new place version and lock; `place` untouched | untouched |
| (b) always re-grip | in-distribution hand-offs | none | not measured; likely over 1.5 s per module | none | untouched; a scripted helper, named |
| (c) joint fine-tuning | unknown | not estimable; at least about 35 h | none | both skills reopened | not carried over |
| (d) narrower window or centring cost | bounds the tail (window) or the median (cost) | about 16.5 h per unload round | none | new unload version | untouched |
| (e1) conditional re-grip | regrips only the beyond-band share (85/312 in pilot 1) | none | that share × the regrip time | none | untouched; a scripted helper, named |

## 3. Recommendation, and where it fits

**Recommended:**
1. **For v4.2: nothing.**
   - Pilot 2, the r3b2 seeds and the Cb replay decide round 3 as pre-registered.
   - If round 3 locks, the clamped learned chain is v4.2's.
   - If it fails, the unload stays scripted and the place gets scripted hand-offs, which is its own training distribution.
2. **After the v4.2 release: (a), a place v2 on a wider, mixed pool.**
   - It is the only option that makes the learned place accept the learned hand-offs without scripted help or more cell time.
   - The script under I/C shows the task is feasible when the place is told the offset.
   - Its training (about 18-20 h, two trainings at once at most) fits **alongside v4.3's phase 3**, whose model training is about 2 CPU-h per seed per round (`v4_3_plan.md` §11).
   - **But place v2 stays out of every v4.3 cell.** v4.3 runs on the v4.2 cell lock, and amendment 2 already covers a scripted unload. It enters a later cell lock (v4.3.x or v4.4) with its own one-shot.
3. **Pair it with (d) only when a new unload version is trained,** and prefer the narrower window to a stronger cost: the tail, not the median, is what fails.
4. **(e1) as the fallback** if (a) misses its bar. It costs no training, but its time must be counted and named.
5. **Not (c):** it reopens both skills and has no evidence behind it.

**Where it fits the roadmap** (`v4_3_plan.md` §11 on `v43-dev`):

| When | What |
|---|---|
| Now to the v4.2 release | nothing; round 3 decides; this proposal goes to the user |
| v4.3 phases 1-2 (running) | none of this |
| v4.3 phase 3 (model training) | place v2's pool drawn and its sets committed, then its pilot and seeds, at most two trainings at once |
| v4.3 phases 4-6 (physics shifts, video, release) | place v2 not used; reported as future work if unfinished |
| After v4.3 (v4.3.x or v4.4) | a new cell lock with place v2 and the learned unload (if one is locked), judged against the fair cell |

### Pre-registration items any new round needs (committed before it trains)

1. **The name.** A new skill version (`cell_place_v2_*`), not a v4.2 round. The `place` lock (dbf9f6d) and its `cell_locks.yaml` entry stay untouched, and v4.2's final shifts keep verifying it.
2. **The pool, exactly:**
   - the unload runs and seeds the offsets come from, training streams only, named with their sha256 values;
   - the mix share against `train_v2`;
   - the frame (TCP) and both channels (the input belief as the grip's belief; the error as the true offset minus the grip belief, slip included);
   - how offsets are applied (`moved_handoff`, the weld moved);
   - the pool's digest, committed before training.
3. **One change per round.** Round 1 changes the pool only. The interlock (e2) is a later round, if justified by the failure kinds.
4. **The recipe.** Round 2's PPO config unchanged except the pool and, if the pilot says so, the step count. The pilot's gate is written before it runs.
5. **New sets.** Development, final and stretch sets drawn with their digests before training:
   - scripted hand-offs as `place_*_v1` are, **plus** an off-centre share from an unload training stream that the pool does not use;
   - `place_final_v1` and `place_stretch_v1` are not reused.
6. **The targets:**
   - P1-P3 as v4.2's, on scripted hand-offs (no loss against the v4.2 place);
   - **plus the place-gap rule, unchanged** (`v4_2_cell.md` §10.3: T1 at a net loss of 4 of 312, T2 by exact McNemar), **under Cb**, on a named unload's rows. E, I and C are reported alongside.
7. **The clamp.** Whether it stays, and with which range (it follows the run's pool), is decided before the first replay.
8. **Rounds and verdict.** At most 3 rounds, all three seeds, all or none, the final checkpoint binding, as v4.2's skills.
9. **The one-sided error** (§1.5, 2) is reported by sign on every replay, so a fix that works on one side only is visible.
10. **For (e1), if used:** the gate's band and axes fixed on data other than the data that judges it, with the regrip's time measured on development shifts and reported against the learned cell.

## 4. A reading: the tolerance curve, measured directly (2026-12-11; a READING for this unapproved proposal)

**Status: a READING for a proposal the user has NOT approved.** It decides nothing about v4.2 and changes no lock, rule or target. Evaluation only of the locked place (3 seeds, sha256 prefixes checked against `docs/v4_2_targets.md` before the run) and the speed-matched script; no training. Only `place_dev_v1`'s episodes; no final or stretch set, no new seed range. **This snapshot was committed while the last cells were still running** (the script's z ±4/+8, seed 2's z ±4/+8, the combined x-z cells, and the remaining unclamped cells); cells marked "—" were not run when this was written.

### 4.1 Method

- **Probe:** `probes/place_tolerance_curve.py` (tests: `tests/test_place_tolerance_curve.py`, no simulation). It reuses the place-gap replay's `moved_handoff`, `handoff_model`, `actor_env` and `one` unchanged (`probes/place_gap_replay.py`). `place_gap_replay.py check --seed 0 --n 3 --model C` gave 0 mismatches in this worktree first.
- **The offset:** the module and its weld are moved so that its true centre is the set's belief plus `u` (x along the pads or z along the fingers). So u = 0 means the module exactly where it is believed (the set's own hand-off error is replaced by u). **Realized offset:** after reset the module sits **about +0.8 mm along x** from where it is put (median truth − intended x +0.77 mm, p10-p90 0.18-0.91 mm). This is the same in every committed place-gap replay (pilot 1 C, round 2 E and I, checked here), so it is the replay's property, not this probe's. The tables give the intended u; along x the realized offset is about u + 0.8 mm. Along z the realized offset is u (within 0.1 mm).
- **What the place is told:** **C** = the cell's case (`PolicyPlace.begin`, v42-cell ed27f24): told the true place, x clipped to the training range [−0.114, +0.135] mm, z not clamped. **I** = no clamp (told the full offset). The script is handed I's belief in both (the clamp is the learned place's only). For pure z offsets C and I are the same hand-off, so z was run once. With a controlled offset and no camera error, model Cb equals C.
- **Episodes:** 78 per cell, the same 78 in every cell (paired): 6 from each of `place_dev_v1`'s 13 targets (pass tray pockets 0-7, rework tray pockets 0-3, fail bin), chosen by `default_rng(20261211)` within each target, each with the set's own hand-off, neighbours, tray and noise seed. Interval: Wilson 95 %.
- **Compute:** at most 2 processes, `nice 19`, 1 thread each; 21:47-23:30 for this snapshot. The unclamped cells fail slowly (6-7 min a cell), so at 22:57 the plan was changed to run the cell's case for seed 2 and the script before the remaining unclamped cells (logs: `~/scratch/logs/ptol_reading/`).

### 4.2 Along the pads, with the clamp (the cell's case). Places / 78 (Wilson 95 %, %)

| u_x (mm) | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| −4 | 62 (69-87) | 65 (74-90) | 73 (86-97) | 78 (95-100) |
| −3 | 72 (84-96) | 75 (89-99) | 77 (93-100) | 78 (95-100) |
| −2 | 77 (93-100) | 76 (91-99) | 78 (95-100) | 78 (95-100) |
| −1 | 78 (95-100) | 77 (93-100) | 78 (95-100) | 78 (95-100) |
| 0 | 77 (93-100) | 78 (95-100) | 78 (95-100) | 78 (95-100) |
| +1 | 73 (86-97) | 78 (95-100) | 78 (95-100) | 78 (95-100) |
| +2 | 69 (80-94) | 75 (89-99) | 78 (95-100) | 78 (95-100) |
| +3 | 62 (69-87) | 71 (83-96) | 78 (95-100) | 78 (95-100) |
| +4 | 44 (45-67) | 51 (54-75) | 77 (93-100) | 78 (95-100) |

- Failures are mostly "not released" (seed 0 at +4: 33 of 34). The best cells are u = −1 and 0 (realized about −0.2 and +0.8 mm); seeds 0 and 1 fall off gradually beyond about 2-3 mm realized on each side, seed 2 barely at all within ±4.
- By target (pooled u ≥ +3, seed 0): pass tray 74/96, rework tray 26/48, fail bin 6/12; at u ≤ −3: 75/96, 47/48, 12/12. Tester TA is weakest at u ≥ +3 for seed 0 (22/42 against TB 50/56, TC 34/58). The script places every episode in every target and tester.

### 4.3 Along the pads, without the clamp (I)

| u_x (mm) | Seed 0 | Seed 1 | Script |
|---|---|---|---|
| −3 | 62 (69-87) | 5 (3-14) | 78 |
| −2 | 67 (76-92) | 5 (3-14) | 78 |
| −1 | 72 (84-96) | — | 78 |
| +2 | 0 (0-5) | 14 (11-28) | 78 |
| +3 | 0 (0-5) | 10 (7-22) | 78 |

Told the offset outside its training range, the place collapses already at 2 mm (seed 0 on the + side, seed 1 on both). **The clamp is worth keeping:** hiding the x offset costs far less than telling it.

### 4.4 Along the fingers (z, not clamped; C = I)

| u_z (mm) | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| −4 | **0 (0-5)** | **0 (0-5)** | — | — |
| −2 | **10 (7-22)** | **20 (17-36)** | 72 (84-96) | 78 (95-100) |
| +2 | 74 (88-98) | 78 (95-100) | 77 (93-100) | 78 (95-100) |
| +4 | 77 (93-100) | 77 (93-100) | — | — |
| +8 | 73 (86-97) | 77 (93-100) | — | — |

- **This is the cliff.** A module 2 mm lower than the set's belief along the fingers (belief z about −3.3 mm, below the trained −2.20 to −0.28 mm) fails for seeds 0 and 1, almost all "not released" (67 of 68, 55 of 58); at −4 mm all 156 fail. Upward offsets to +8 mm are tolerated by both.
- The script places all 78 at −2 mm, so the task is feasible there.

### 4.5 The ~2 mm finding

- **Along the pads alone, not confirmed as a cliff.** With the clamp, success at |u_x| = 2 mm is 69-78 of 78 for every seed, and the fall-off beyond is gradual and seed-dependent (seed 2 holds to ±4 mm). The one-sidedness of section 1.4 is not reproduced in isolation: seeds 0 and 1 are weaker on the + side here.
- **Along the fingers, a cliff at or before 2 mm, on the low side only,** for seeds 0 and 1 (seed 2 holds at −2 mm, 72/78).
- **Reconciling with pilot 1:** re-reading the committed pilot 1 rows (`policy_seed0_Cb.json`, read only) by sign: offsets x −3 to −1.5 mm placed 2 of 12 when z < 0 but 17 of 18 when z > 3 mm; x < −3 mm with z < 0 placed 16 of 71. The drawer's grips are low along the fingers (signed z −1.98 mm median, section 1.2). So pilot 1's "beyond 2 mm along the pads" losses are most plausibly the **low-z** cliff travelling with the drawer's x offset, not an x cliff. (The combined x-z cells, still running at this snapshot, test this directly.)

### 4.6 What it implies for the proposal (a reading, nothing decided)

- **For (a), the offset range to train on:** the binding axis is **z, downward**. A tolerant place needs hand-offs with the module at least 4-5 mm below the current belief range along the fingers (pilot 1's drawer: −2 mm median; round 2 had few low grips), plus upward offsets to the observed tail (round 2 p90 7.65-15.85 mm, max 18.1 mm; this reading shows +8 mm already tolerated by the current place, not beyond). Along the pads, about ±5 mm realized covers round 2's p90 (4.0-6.5 mm) and pilot 1's drawer (|x_b| 3.25 mm); seeds 0-1 already lose 15-45 % at +4 mm.
- **The input channel:** told x outside the training range, the current place fails at 2 mm (4.3). A place v2 trained with the offset in its input must have that range in its pool; until then the clamp stays the right input for the current place.
- **For (d)/(e1):** a centring cost or gate that bounds |x| misses the main cause; a bound on **downward z** (below the trained range) is what this reading points to. A re-grip gate (e1) keyed on the grip's belief z below about −2.2 mm would catch it.
- **(e2), the release interlock:** the low-z failures are "not released", which is the interlock refusing. Why a told, lower module is refused was not investigated here.
- Seed differences are large (seed 2 tolerates both axes far better), so any rule drawn from one seed (pilot 1 used seed 0) should be checked on all three.

### 4.7 Files

- `probes/place_tolerance_curve.py`, `tests/test_place_tolerance_curve.py` (5 passed).
- `results/future/place_tolerance/raw/{policy_seed0,policy_seed1,policy_seed2,script}.json` (every row), `results/future/place_tolerance/summary.json` (rates, Wilson intervals, by target and tester, failure kinds, realized offsets).
- Reproduce: `uv run python probes/place_tolerance_curve.py run --actor policy --seed 0 --per-group 6 --out <raw>.json`, then `summarize --raw <dir> --out <summary>.json`.

## 5. Readings for the take-two proposal, 2026-12-12 (READINGS only)

**Status: READINGS, not decisions.** On 2026-12-12 the user approved the direction: v4.2 ships with the scripted unload, and the unload is to be learned in the next release with a more tolerant place (`docs/v4_x_learned_unload_proposal.md` §0, on `v44-candidates` 867c0a5). The proposal's designs, gates and sets are **not** approved. Section 2 of that proposal names two readings to run before any training, and this section reports them. They decide nothing and change no lock, rule, target or set. Nothing was trained. The only data are `place_dev_v1` (through `load_dev`, which refuses the final and stretch sets) and committed probe rows. No `*_final_*` or `*_stretch_*` set was touched. `src` is unchanged: the z clamp is in the probe only.

### 5.1 (e1) A conditional scripted re-grip, priced offline

**Method.**
- **Probe:** `probes/regrip_trigger_e1.py`, writing `results/future/place_tolerance/e1_regrip.json`. No simulation. The rows are read with `git show` and never copied or changed:
  - pilot 2's probes: `results/v4/v42_unload_r3/r3b2_pilot_probe_{A,B}.json` on `v42-unload-r2` 049f66c; A is 100 training-stream episodes over all testers, B is 30 at the drawer;
  - pilot 1's place-gap replay under Cb: `results/v4/v42_r3_post/diag_pilot1/policy_seed0_Cb.json` on `v42-r3-post` 4da40bf.
- **The trigger:** re-grip when |x_b| > X or z_b < Z. Here x_b and z_b are the cell's grip belief (`grip_belief_mm`, TCP frame), which is what the place is told.
- **The band is read on pilot 1, and pilot 2 is priced with it**, as the proposal asks.
- **The re-grip's time is not measured.** No committed result times a scripted re-grip; `ScriptedTending.regrasp` exists, but its time is recorded nowhere. It is estimated from the speed-matched scripts' medians (`v4_2_fair_baselines.md` §5): a pick takes 6.80 s, a place 6.85 s.
  - Central, **about 10 s**: a bench set-down (about half a place, about 3.2 s) plus a pick.
  - High, 13.65 s: a full place plus a full pick.
  - Low, 3 s: an in-place datum re-grip, which the cell does not have.
- **Net per module:** the paired unload time (learned minus script, the median) plus the share re-gripped × T. The re-grip breaks even at T* = gain / share.

**Pilot 1 under Cb (the band's evidence; seed 0's clamped place, 312 episodes):**

| Rule | Placed when it triggers | Placed when it does not |
|---|---|---|
| \|x_b\| > 2 or z_b < −2.2 (the candidate) | 19/85 | 214/227 |
| z_b < −2.2 alone | **0/35** | 233/277 |
| \|x_b\| > 3 | 19/73 | 214/239 |

- Pilot 1 has no hand-off with z_b below −2.2 whose |x_b| is 2 mm or less, so on pilot 1 the candidate rule triggers exactly the hand-offs that |x_b| > 2 does.
- **Even untriggered, the clamped place loses 13 of 227.** Its reference on the set as it is loses 7 of 312. So the re-grip alone does not bring the chain back to the place's reference.

**Pilot 2 priced (the candidate, then nearby thresholds):**

| Probe | Triggered by \|x_b\| > 2 or z_b < −2.2 | Unload time (learned − script, paired median) | Break-even re-grip T* | Net per module at T = 3 / 10 / 13.65 s |
|---|---|---|---|---|
| **A** (testers) | **48/100** (TA 11/26, TB 30/33, TC 7/41) | −1.50 s | **3.1 s** | −0.06 / **+3.3** / +5.1 s |
| **B** (drawer) | **23/30** | −2.15 s | **2.8 s** | +0.15 / **+5.5** / +8.3 s |

| Rule | A triggered | B triggered | T* A / B |
|---|---|---|---|
| \|x_b\| > 1.5 or z_b < −2.2 | 60/100 | 27/30 | 2.5 / 2.4 s |
| \|x_b\| > 2.5 or z_b < −2.2 | 35/100 | 20/30 | 4.3 / 3.2 s |
| \|x_b\| > 3 or z_b < −2.2 | 24/100 | 17/30 | 6.3 / 3.8 s |
| z_b < −2.2 alone | 16/100 | 7/30 | 9.4 / 9.2 s |

- **Pooled, the candidate triggers 71/130.** The proposal's "61/130 past 2 mm along the pads" counts the true |x|; by the grip belief it is 63/130. Its "25/130 below −2 mm along the fingers" holds for the belief (17 + 8).
- **At an estimated 10 s, the conditional re-grip turns the learned unload's 1.5 s gain into a loss of about 3-5.5 s per module.** It breaks even only if a re-grip takes about 3 s, roughly an in-place datum re-grip and not the bench re-grasp the cell has.
- At the drawer, three in four hand-offs trigger.

### 5.2 A z-clamp reading of the locked place (evaluation only)

**Method.**
- **Probe:** `probes/place_zclamp_reading.py`, with tests in `tests/test_place_zclamp_reading.py` (4 passed, no simulation).
- **Episodes:** section 4's 78 paired `place_dev_v1` episodes (6 per target), with the replay's `moved_handoff` and `one` unchanged. All 3 locked seeds were run. The x clamp of the cell (model C) is on in every cell.
- **The offset:** the module is put u_z low along the fingers (u_z = −1, −2, −3, −4, −6 mm; 0 as the reference).
- **The +0.8 mm replay bias is corrected** as the proposal specifies. The module is put at x − 0.8 mm and the place is told the set's belief x. The realized true x has a median of −0.03 to −0.04 mm in every cell (`truth_mm_median`). Section 4's cells are the uncorrected replay.
- **The z clamp:** the range is the locked place pool's belief z, read from the file: **−2.199 to −0.283 mm**. Three variants:
  - **N**, no z clamp: model C.
  - **Zc**, the cell's way, as `PolicyPlace.begin` clamps x: the belief handed to the place env is clipped. The place's observation **and its release interlock** (which reads the believed bottom) both see it.
  - **Zo**, the observation only: the env keeps the true belief for the interlock, and the policy's observation sees z clipped.
- **Compute:** two processes at nice 19, one thread each, 08:05-09:40. About 3.1 CPU-h, with other jobs on the host (load about 12).
- **Skipped for time:** Zo at −1 and −3, and the script. Section 4 already has the script at 78/78 for z −2 and −4.

**Places of 78** (Wilson 95 % intervals are in `zclamp/summary.json`; at 78 episodes, 78/78 is 95.3-100 % and 68/78 is 78-93 %):

| u_z (mm) | Seed 0: N / Zc / Zo | Seed 1: N / Zc / Zo | Seed 2: N / Zc / Zo |
|---|---|---|---|
| 0 | 77 | 78 | 78 |
| −1 | 69 / 73 / — | 70 / 71 / — | 78 / 78 / — |
| −2 | **14** / 70 / 70 | **22** / 73 / 68 | 76 / 78 / 78 |
| −3 | **0** / 68 / — | **3** / 76 / — | 47 / 70 / — |
| −4 | **0** / 68 / 68 | **1** / 76 / 68 | 47 / **45** / **78** |
| −6 | **0** / 53 / 52 | **1** / 71 / 63 | 31 / **44** / **75** |

- **Failure kinds.**
  - N: almost all "not released". For seed 0 at −2 that is 62 of 64. The interlock reads the true bottom under N, so the place itself does not finish when told a z outside its range.
  - Zo: still mostly "not released", for seeds 0 and 1.
  - Zc, seed 2: **"not seated"** (33 of 33 at −4). Under Zc the interlock believes the module about |u_z| − 1 mm lower than it is, so it allows a release that high, and the module drops without seating.
- **With the bias uncorrected** (section 4.4), seeds 0, 1 and 2 placed 10, 20 and 72 of 78 at −2. Corrected, they place 14, 22 and 76. Correcting the bias moves the cliff by only a few episodes.

**What it implies** (a reading; nothing is decided):
1. **The low-z cliff is mostly the place's input, not physics and not the interlock.**
   - Hiding z (Zo) rescues seeds 0 and 1 from 0-22/78 to 68-70/78 at −2 to −4 mm.
   - It keeps seed 2 at 78/78 down to −4 mm.
2. **A clamp does not reach the reference.**
   - Seeds 0 and 1 lose about 8-10 of 78 at every clamped low z, against 0-1 at u = 0. At −6 mm they fall to 52-71.
   - On 312 episodes that is far beyond the place-gap rule's trigger of a net loss of 4. So a no-training z clamp is a partial mitigation, as the x clamp was (section 1.5), not a fix.
3. **Zc and Zo differ by seed, and the difference is the interlock.**
   - Zc's lower believed bottom helps seed 1 (76 against 68 at −4) and costs seed 2 (45 against 78 at −4, modules dropped).
   - A cell-side z clamp done the way the x clamp is done (Zc) changes the release rule as well as the input. An input-only clamp (Zo) would need the place env's observation to be separated from the interlock's belief, which is a `src` change not made here.
4. **For the proposal's choice:**
   - The reading makes **(b), a tighter unload against the locked place, somewhat cheaper only if paired with a z input clamp**: low z then costs about 10 % for seeds 0-1 instead of about 80-100 %. That is still not enough to pass the rule on its own.
   - It supports the proposal's (a): the place must be trained on low-z hand-offs, below −2.2 mm, with the offset in its input. The input range, not physical feasibility, is what fails, and the script places 78/78 there.
   - (e1) is the expensive fallback: about 3-5.5 s per module at the estimated re-grip time.
   - Seeds differ widely: seed 2 tolerates much more than seeds 0-1. Any v4.4 gate should be read on all three seeds.

### 5.3 Files

- `probes/regrip_trigger_e1.py`, writing `results/future/place_tolerance/e1_regrip.json`.
- `probes/place_zclamp_reading.py`, `tests/test_place_zclamp_reading.py`.
- `results/future/place_tolerance/zclamp/raw/policy_seed{0,1,2}_{N,Zc,Zo}.json` (every row), `zclamp/summary.json` (rates, Wilson intervals, failure kinds, realized offsets), and `zclamp/worker_{A,B}.log`.
- Reproduce:
  - `uv run python probes/regrip_trigger_e1.py --out <json>`;
  - `uv run python probes/place_zclamp_reading.py run --actor policy --seed S --variants N --z 0 -1 -2 -3 -4 -6 --out <raw>.json` (and `--variants Zc` / `Zo`), then `summarize --raw <dir> --out <json>`.

## Appendix: how section 1.4's own counts were made

Read only: no simulation. A Python script read these committed run files and counted `success` by row field:
- `results/v4/v42_r3_post/diag_pilot1/policy_seed0_{C,Cb}.json` on `v42-r3-post` 4da40bf;
- `results/v4/v42_cell/place_gap/policy_seed{0,1,2}_C.json` on `v42-cell` 50d5bc4.

The fields:
- `error_mm[0]`: the module's true x minus the belief handed to the place, TCP frame;
- `belief_mm[2]`: the belief z handed to the place.

The bands are the pool's ranges as `v4_2_cell.md` §10.1 gives them. The same script recomputed them from `data/handoff/cell_place_handoffs_train_v2.json` (`rel_pos` x minus `belief_offset` x: min −3.43, max +1.50; `belief_offset` z: −2.199 to −0.283 mm) and they agree. Intervals are closed below and open above.
