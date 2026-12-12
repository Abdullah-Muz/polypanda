# DRAFT: v4.2 the unload, round 3's outcome, written both ways (not a result)

**DRAFT, written 2026-12-11 while variant B's second pilot trains.** Nothing in it is a result.
- Every number not yet known is marked **TODO**.
- When round 3 ends, the draft that matches the outcome is filled in and becomes a new dated section of [v4_2_unload_r3.md](v4_2_unload_r3.md). The other draft is deleted.
- Which draft applies:
  - **(L)** pilot 2 is a GO, its three seeds run, and the lock rule reads LOCK, which the user approves;
  - **(S)** pilot 2 is NO-GO, or the rule reads NO LOCK (or the user does not approve the reading).
- The common part below goes into either one, unchanged except for its TODOs.

*Updated 2026-12-11, evening: pilot 2 below is its rerun from scratch (launched 20:23:46 at `976a72e`; [v4_2_unload_r3.md](v4_2_unload_r3.md) section 13), not the launch stopped at noon. Nothing else changed.*

## Common part: how round 3 went before its seeds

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
- Pilot 1's cost was `−min(8, 4.0·max(0, |x_b| − 0.5) + 1.0·max(0, |z| − 1))` (mm). It was the 2026-12-10 amendment of variant B, specified by the coordinator; the unload agent implemented it and wrote its rationale (`v4_2_unload_r3.md` §7.2).
- The rationale set x's weight against the place's good range. It did not check where the **sum** would sit against the **one shared cap** at the offsets the policy would actually produce.
- At the drawer, x's term alone was about 11 at the median, over the cap of 8. On pilot 1's probe-B rows, 19 of 30 hand-offs sat on the cap, where the cost is flat in x and z alike. So the drawer had no gradient to centre on either axis.
- Elsewhere (probe A, 17 of 100 on the cap), x nearly met its bar, but z's 1 per mm was too weak.
- The training itself did what it was paid for: it was reliable, faster than the script, and 60/60 at the end.
- Diagnosis: the coordinator's, checked against the code and the probe rows (`v4_2_unload_r3.md` §9).

**The correction** (the user, 2026-12-11; one final B pilot; `v4_2_unload_r3.md` §11):
- the cost is now `−min(9, 1.5·max(0, |x_b| − 0.5) + 1.5·max(0, |z| − 1))`;
- the bands, the belief along the pads, training-only, the gate, the probes, 4M steps and seed 0 are unchanged;
- no code changed: two new configs, with pilot 1's configs kept as they ran;
- at pilot 1's medians the cost is 7.34 (probe B) and 4.16 (probe A), both under the cap;
- on pilot 1's probe rows, the share on the cap falls to 3/30 and 3/100;
- the price of the change: x's pull near the bar is 1.5 per mm instead of 4.

**Pilot 2 (`cell_unload_r3b2_pilot_seed0`, rerun from scratch, launched 2026-12-11 20:23:46 at `976a72e`):**
- The first launch (10:11:31 at `4943545`) was stopped at 12:00 by the user's noon cut-off, at about 1.5M steps, before its probes. The user withdrew the cut-off that evening, and pilot 2 was rerun from scratch under the same configs, launcher and gate (`v4_2_unload_r3.md` sections 12-13; `~/scratch/logs/v42_unload_r3/chain.log`).
- The stopped run was not resumed: no checkpoint of it feeds the rerun, and its numbers are not a reading and decide nothing.

| Item | Bar | Pilot 2 |
|---|---|---|
| 1. Validation at 3.9M and 4M | ≥ 58/60 each, none over 50 N | TODO / TODO |
| 2. Probe B | ≥ 29/30 | TODO |
| 3. 2 ms spikes over 50 N | none | TODO |
| 4. Probe A | ≥ 99/100, McNemar; median time ≤ −0.5 s, CI below 0 | TODO; TODO s (TODO) |
| 5. Median \|z\|, each probe | ≤ 3.0 mm | A TODO, B TODO |
| 6. Median \|x_b\|, each probe | ≤ 0.5 mm | A TODO, B TODO |

- Reported, not gated: the share of hand-offs on the cap (TODO), signed medians (TODO), U3 (TODO), and training time (TODO).

---

## (L) DRAFT: round 3 locks a learned unload

**Pilot 2 was a GO** (TODO date). Variant B's three seeds `cell_unload_r3b2_seed{0,1,2}` were trained from `configs/cell_unload_ppo_r3b2.yaml` at TODO commit, seeds 0 and 1 together, then seed 2 (TODO times). Each was then read on `unload_dev_v1`, paired with the script.

**Part (a), U1 on `unload_dev_v1`:**

| Seed | Success (Wilson 95 %) | Failures (allowed 2) | McNemar policy-only / script-only, p | U1 | U2 (median, CI) | U3 (p90 ratio) |
|---|---|---|---|---|---|---|
| 0 | TODO/200 (TODO) | TODO | TODO / TODO, TODO | met | TODO s (TODO) | TODO× |
| 1 | TODO/200 (TODO) | TODO | TODO / TODO, TODO | met | TODO s (TODO) | TODO× |
| 2 | TODO/200 (TODO) | TODO | TODO / TODO, TODO | met | TODO s (TODO) | TODO× |

**In the hand at the hand-off (no bar):**
- median |z|: TODO / TODO / TODO mm;
- median |x_b|: TODO / TODO / TODO mm;
- the script: TODO / TODO mm;
- round 2's seeds: +4.3 / +7.8 / +4.4 mm along the fingers.

**Part (b), the place-gap replay on round 3's rows under model Cb** (the place handed the recorded `grip_belief_mm`, x clamped to the place's training range):

| Seed | Policy places / 312 | Script | Net loss | T1 | T2 | Fires |
|---|---|---|---|---|---|---|
| 0 | TODO | TODO | TODO | no | no | **no** |
| 1 | TODO | TODO | TODO | no | no | **no** |
| 2 | TODO | TODO | TODO | no | no | **no** |

- Reported, not deciding: model C on `in_hand_mm` (TODO), E (TODO) and I (TODO).
- On round 2's rows, model C cost the place 29, 97 and 63 net (seeds 0-2). TODO: round 3 against that.

**The reading:**
- LOCK (`scripts/r3_lock_verdict.py`, TODO date), approved by the user on TODO.
- Lock commit TODO: `docs/v4_2_targets.md` 4.3 "The unload lock", and `configs/cell_locks.yaml` `unload` with hashes TODO.

**The one-shot on `unload_final_v1`** (300, once, at the lock commit; `results/v4/v42_unload_oneshot/`):

| | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| Success (U1: ≥ 297/300, not significantly worse) | TODO | TODO | TODO | TODO |
| U2: paired median time | TODO | TODO | TODO | |
| U3: nest-force p90 ratio | TODO | TODO | TODO | |
| Verdict | TODO | TODO | TODO | |

**What it means for v4.2:**
- The learned unload joins the learned chain in every v4.2 cell, through `PolicyUnload` with its run's own evaluated env. The speed-matched scripted unload stays its side-by-side baseline.
- TODO: the one-shot's verdict in a sentence.
- **Said plainly:**
  - round 3 needed a second B pilot, because the first pilot's cost was mis-specified (above);
  - the learned unload is faster but TODO on U3 (round 2's seeds were 1.47-1.65× the script's nest-force p90);
  - the place's tolerance of its hand-offs was shown in replay under model Cb, not in a full cell run. That comes with the cell runs (`docs/v4_2_cell.md`).

---

## (S) DRAFT: round 3 fails; the unload stays scripted for v4.2

**Which way it failed** (keep one):
- **(S1) Pilot 2 was NO-GO** (TODO date), on items TODO (table above). Under the user's terms of 2026-12-11, a NO-GO on the second and final B pilot ends round 3. No seeds were trained.
- **(S2) Pilot 2 was a GO, but the lock rule reads NO LOCK** (TODO date):
  - part (a): seed TODO missed U1 on `unload_dev_v1` (TODO/200; McNemar TODO/TODO, p TODO);
  - and/or part (b): the place-gap replay fires under model Cb for seed TODO (net loss TODO; T1 TODO, T2 TODO).
  - All or none: the other seeds cannot change it.
  - The seeds' dev numbers are recorded as in (L)'s tables (TODO).

**The consequence** (`docs/v4_2_targets.md` §4.3, as written before round 3):
- The unload stays scripted for v4.2. Every v4.2 cell takes the speed-matched scripted unload (the compliant pull), and the learned chain reports the unload as scripted.
- There is no round 4 and no one-shot. `unload_final_v1` and `unload_stretch_v1` stay untouched.
- `configs/cell_locks.yaml` gets no `unload` entry. The cell runs take outcome B of the readiness doc (`docs/v4_2_cell_run_readiness.md` on the integration branch).

**What the three rounds showed (for the record, no bar):**
- **The learned unload can be reliable and faster.**
  - Round 2: seeds 0 and 2 met U1 on dev at the limit (198/200 each); seed 1 missed it (192/200, p 0.0078).
  - All three were 1.35-1.55 s faster than the script.
  - Round 3's pilot 1: 100/100 and 30/30 on its training-stream probes, 1.55 s faster.
- **It was harsher on the nest:** U3 was missed by every round-2 seed, at 1.47-1.65× the script's nest-force p90.
- **Its grip is not where the cell expects it.**
  - Round 2's seeds handed over +4.3 to +7.8 mm high along the fingers (median), and scattered along the pads.
  - The locked place, trained on the script's hand-offs, lost 29-97 places net in 312 under model C on round 2's rows.
  - Round 3 tried to fix this with a training-only centring cost. Pilot 1's cost was mis-specified, and its drawer hand-offs stayed about 3.3 mm off along the pads in belief.
  - TODO (S1: pilot 2's offsets; S2: the seeds' offsets and the replay).
- **What it would take** (not proposed for v4.2): a hand-off the place tolerates, either a place trained on learned unloads' hand-offs or an unload whose grip is centred by construction. Plus a gentler pull for U3.

**Said plainly:**
- Round 3's first pilot was lost to a cost specification error. Its cap was shared by both axes and sat on the drawer's median offset. The error was found by the pilot's gate, diagnosed from its probe rows, and corrected once with the user's approval.
- TODO (S1): the corrected cost still did not centre the grip enough to pass items TODO.
- TODO (S2): pilot 2 passed, but the seeds did not all pass the lock rule.
