# Learned unload, take two: a pre-registration PROPOSAL (revision 2)

**Status: PROPOSAL, 2026-12-12, for the user's approval. Nothing here is decided except section 0. No simulation, training or evaluation was run for it.** It details candidate 1 of [v4_4_candidates.md](v4_4_candidates.md) (sections 2 and 11). It changes no v4.2 or v4.3 doc, set, config or lock. *Revision 2 folds in an independent review ("sound with fixes") and a research survey (`research_skill_handoff_2026-12-12.md`, kept outside the repository). Revision 1 is b9735c0.*

## 0. Decided by the user (2026-12-12, about 07:45)

- v4.2's learned unload failed its final pilot. **v4.2 ships with the scripted unload**, as pre-registered (`docs/v4_2_targets.md` §4.3 on `v42-unload-r2`).
- The unload is to be learned in the **next release**, pre-registered, **with a more tolerant place**.

## 1. Goal, and why round 3 failed

**Goal:** a learned unload whose modules the learned place places. The chain must be as reliable as the scripted chain, and faster.

**Pilot 2** (`cell_unload_r3b2_pilot_seed0`: 4M steps, 5 h 30 min; gate in `docs/v4_2_unload_r3.md` §4, §7.3 and §11.2; probe files `~/scratch/logs/v42_unload_r3/r3b2_pilot_probe_{A,B}.json`, to be committed with its reading):
- **Met:** probe A 100/100 and probe B 30/30, the script's too; probe A −1.5 s, CI (−1.575, −1.45).
- **Missed:** the median |z| along the fingers, A **3.02** and B 1.69 mm, against a bar of ≤ 3.0. The median |x_b|, the grip's belief along the pads, A **1.687** and B **2.865** mm, against ≤ 0.5; the script's is 0.019 and 0.047 mm.
- **True x is one-signed:** its signed median is −1.57 mm (A) and −2.97 mm (B).

**The place's tolerance** (`docs/future_place_tolerance.md` §4 and `results/future/place_tolerance/summary.json`, on `future-place-tolerance` 5de1669; model C, 78 `place_dev_v1` episodes per cell):
- **Along the fingers, a cliff on the low side.** At −2 mm seeds 0, 1 and 2 place 10, 20 and 72 of 78. At −4 mm seeds 0 and 1 place 0. Up to +8 mm is tolerated. The script places 78/78.
- **Along the pads, a gradual fall-off.** At −4 / +4 mm the seeds place 62/44, 65/51 and 73/77.

**The replay bias.** `moved_handoff` (`probes/place_gap_replay.py` on `v42-cell`) leaves the module about **0.8 mm toward the centre along the pads** from where it is put. Pilot 2's offsets are one-signed, so the replay is **optimistic** for this unload.

**A passing gate would likely still have failed the lock rule.** A rough lookup on pilot 2's 130 hand-offs (`~/scratch/claude/predict/out/pilot2_20261212_0735/prediction.txt`; never a gate, and optimistic) predicts Cb net losses of about **92 / 84 / 27 of 312**, against a trigger of **4** (`docs/v4_2_cell.md` §10.3 on `v42-cell`). The bias makes it worse: x − 0.8 mm costs seed 0 a further 4-5 places.

## 2. Two readings before any run (no training)

1. **(e1) A conditional scripted re-grip, priced offline from pilot 2's 130 probe rows.**
   - Fix the gate's band on pilot 1's rows.
   - About half of pilot 2's hand-offs would trip it: 61/130 are past 2 mm along the pads, and 25/130 below −2 mm along the fingers.
   - Its time is that share × the re-grip time, which is measured on 20 training-stream hand-offs. It is set against the unload's 1.5 s gain: at a 50 % share, the re-grip breaks even at 3 s.
2. **A z-clamp reading of the v4.2 place** on `place_dev_v1`, evaluation only, about 2 CPU-h.
   - The place is told z clipped to its training range (−2.20 to −0.28 mm), across the tolerance reading's low-z cells.
   - If the clamp rescues low z as the x clamp partly did, design (b) or (d) gets cheaper. Either way the result is reported.

## 3. Designs

Units: an unload seed about 5.5 h; a place round (pilot and three seeds) 18-20 run-hours; at most two trainings at once.

**(a) A tolerant place v2, then a learned unload judged through it.**
- `cell_place_v2` is the place's round-2 recipe with one coupled change: the pool and the input range (section 4).
- `cell_unload_v2` uses round 3's B2 configs unchanged and trains from scratch.
- **Cost:**
  - tooling (sets, pool, the bias correction, a chained evaluator) about 2 days;
  - training 30-37 run-hours per round of both skills;
  - **round 1 in 4-6 working days, about 3 weeks in the worst case.**
- **Risks:**
  - P1 is tight: seed 1 had 5 failures in 624.
  - Seeds 0 and 1 now place 0/78 at −4 mm, so 1M steps may not suffice.
  - The one-sided "not released" failure is not understood.

**(b) A tighter unload against the locked place.**
- Narrow the grip window, today −5 to +20 mm along the fingers, and aim along the pads at the camera estimate, as the script does.
- **Cost:** about 16.5 run-hours per round.
- **Risks:**
  - Staying under 4 of 312 needs a tail as tight as the script's (|z| p90 1.83 mm) on every seed.
  - It may cost U1 and the speed win.

**(c) Both, (a) and (b), in round 1.**
- **Cost:** (a) plus an unload pilot.
- **Risk:** two changes in the chain at once.

**(d) A scripted datum step:** the learned unload, then a scripted precisor, then the learned place.
- The module is set down in a chamfered precisor nest and re-gripped at a known height by a contact-terminated move.
- Self-centring jaws are not enough: they centre only the closing axis, not the finger axis.
- **No training:** it is a cell change. Its time is counted against the learned cell, and it is reported as a scripted helper. It is never called all-learned.
- **Cost:** a nest model, a scripted move and tests, about 2-3 days. Several seconds per module (not measured), which probably cancels the unload's gain.

**Recommended: (a), after the two readings,** with (b)'s window as the unload's round 2. If place v2 fails, (d) and (e1) are the named fallbacks. Design (a) fixes the side whose cause and ceiling were measured: the script places 78/78 at every offset tried.

## 4. Pre-registration (committed before any run)

**Rules (v4.2's):**
- new versions, not v4.2 rounds; three seeds, each judged on its own;
- all-or-none locks; the final checkpoint binding; deterministic evaluation;
- at most 3 rounds per skill, one change per round; pilots on training streams only;
- exact McNemar, Wilson 95 %, paired bootstraps; no IQM.

**Amended:** v4.2 targets §5 says a learned unload's hand-offs are "measured in the cell ..., not retrained for". For v4.4 the place is retrained for them.

**The belief model for v4.4 ("C2"):**
- The place is told the cell's recorded grip belief (`grip_belief_mm`) on both axes, clipped to place v2's own pool range (`place_clamp_range`, read from its pool).
- v4.2's x clamp (−0.114 to +0.135 mm) is not used for place v2.
- The pool and this input range are **one coupled change** in round 1.
- Every replay and chained run uses C2. Cb, C, E and I are reported.

**The bias correction:**
- `moved_handoff` puts the module at u − 0.8 mm along x.
- A unit test of the shift, and a pre-registered check on 20 training-stream episodes: the realized x within ±0.3 mm of u.
- Every table states realized offsets.

**The place v2 pool:**
- About **50/50** off-centre and scripted hand-offs (`cell_place_handoffs_train_v2.json`).
- Realized ranges: **−7 to +22 mm along the fingers** and **±5 mm along the pads**.
- The off-centre hand-offs come from round 2's seeds and pilots 1 and 2, each rolled out on fresh training streams.
- Top-ups below −2 mm are drawn **jointly with x**, because pilot 1's low z came with the drawer's x offset.

**Primary endpoint: chain success, per seed.**
- **The set:** `chain_final_v1`, 300 fresh episodes. Each module is unloaded by unload v2 seed s and placed by place v2 seed s in the same episode.
- **The pairing:** the scripted chain on the same episodes (the compliant pull, then the speed-matched place).
- **The bar:** at least **297/300**, and not significantly worse by exact McNemar.
- **The win:** a paired median chain time at least 0.5 s shorter, with its CI below 0.
- The signed offsets are secondary, reported by sign.

**Guards (must hold):**
- **U1** on `unload_final_v2`.
- **PV1**, on `place_final_v2` (scripted hand-offs, 624):
  - at most 5 failures, not significantly more than the script's;
  - at most **the v4.2 place's same-seed failures + 2**;
  - a paired median time at most **+0.2 s** against that place.
- **PV2 (a bar):** on `place_offcentre_final_v1` (624), at most 5 failures, not significantly more than the script told the same belief.

**Pilot gates (training stream):**
- **Place v2:** the place round-2 gate, plus at least 95/100 placed at −4 mm.
- **Unload v2:** round 3's items 1-4.

**Locks:**
- **Place v2** locks first, if every seed meets PV1 and PV2 on the dev sets.
- **Unload v2** locks if:
  - (a) every seed meets U1 on `unload_dev_v2` (at most 2 of 200, McNemar);
  - (b) the bias-corrected replay through place v2's same seed, under C2 on `place_dev_v2`, does not fire (T1 at a net loss of 4, T2 by McNemar).
- Then the one-shots and `chain_final_v1`, once each.

**Later rounds:**
- **Round 2** narrows the window.
- **Round 3**, only after place v2 locks and only with approval, adds a training reward from place v2's critic at the hand-off, in the style of Sequential Dexterity. Physics replays and chained runs judge it, never the critic. No T-STAR discriminator.
- **If place v2 fails its three rounds:** stop; the unload stays scripted.

**Fresh sets and seeds** (digests committed; no v4.2 set reused):
- `unload_{dev,final,stretch}_v2` (200/300/300);
- `place_{dev,final,stretch}_v2` (312/624/312), from new scripted streams;
- `place_offcentre_{dev,final}_v1` (312/624): pilot 2's policy on a stream disjoint from the pool's, plus a grid;
- `chain_final_v1` (300).
- **Set seeds:** 20261290-20261299.
- **Probe and pool streams:** 780000+ and 790000+. 760000+ is used by `ur2_diag.py`.
- **v4.4 shifts:** final 4001-4006, development 200-219. Not v4.2's 2001-2006 or v4.3's 3001-3006.
- Grepped as unused on every local branch; rechecked when drawn.

## 5. Release vehicle and sequencing against v4.3

**The options:**

| Option | v4.3's cell | Cost to v4.3 |
|---|---|---|
| Before v4.3, or inside it | a new cell lock, 16 training cells | waits 1-3 weeks; breaks A2 ("does not wait on the unload") |
| **Beside v4.3, released as v4.4** | the v4.2 cell lock, scripted unload, **13 training cells** | none |

**Recommended: beside v4.3, released as v4.4.**
- **v4.3 re-merges as outcome S**, the scripted unload (outcome B in `docs/v4_3_progress.md` §5.3 on `v43-train-ready`):
  - the `test_v42_cell.py` conflict is resolved as 9b804c5;
  - then the explicit commit removing `loo_unload_seed0-2` (f3ba7c5's line);
  - the mix is 60.9 / 39.1 % at `loo_weight` 0.75.
- **v4.4 gets a new cell lock** with 16 cells:
  - Timing refitted from development shifts, and C1-C5 as v4.2's;
  - v4.3's scheduler rerun. It is retrained only if a seed's pooled throughput is **more than 3 % below svf's** in the v4.4 cell (v4.3's decision 10).

## 6. Related practice

- **T-STAR** (Lee et al., CoRL 2021) shapes an upstream skill's end states for the next skill.
- **Sequential Dexterity** (Chen et al., CoRL 2023) rewards them with the next skill's value, and reports gains over T-STAR.
- **IndustReal** (Tang et al., RSS 2023) trains insertion over randomized poses and evaluates the whole pipeline.
- **Fu et al. (2022)** estimate and correct in-hand offsets, including a part sitting low in the fingers.
- **IC test handlers** re-centre parts in a precisor before socket placement (US5290134, US5313156, US6279225; patent-level evidence), the model for (d).

## 7. Open questions for the user (each with the review's recommended answer)

1. **The vehicle:** v4.4, developed beside v4.3, with v4.3 on outcome S? *Recommended: yes.*
2. **The design:** (a), after the two no-training readings, with the window as the unload's round 2? *Recommended: yes.*
3. **Place v2's input:** the unclamped belief, with the wider pool ranges, as one coupled change? *Recommended: yes.*
4. **Pilot 2:** count it as unload v2's pilot? *Recommended: yes, disclosed as post-hoc.*
   - Its gate is written after its reading, so it decides only GO to the seeds, and no claim is made from it.
   - Its checkpoint is not reused: the seeds train from scratch.
5. **If place v2 fails its three rounds:** stop, with (d) and (e1) as the named fallbacks? *Recommended: yes.*

**Answered by the user, 2026-12-12: yes to all five, as recommended.** v4.4, developed beside v4.3 (v4.3 on outcome S); design (a) after the two no-training readings, with the narrower window as the unload's round 2; place v2 gets the unclamped belief with the wider pool ranges, as one coupled change; pilot 2 counts as unload v2's pilot, disclosed as post-hoc (it decides only GO to the seeds, no claim is made from it, its checkpoint is not reused); if place v2 fails its three rounds, stop, with (d) and (e1) as the named fallbacks. This approves the plan's direction only: the targets, sets and seeds of section 4 are committed as a separate pre-registration before anything runs, after the two readings are in.
