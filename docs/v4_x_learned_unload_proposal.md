# Learned unload, take two: a pre-registration PROPOSAL

**Status: PROPOSAL, 2026-12-12, for the user's approval. Nothing is decided but section 0. No simulation, training or evaluation was run for it.** It details candidate 1 of [v4_4_candidates.md](v4_4_candidates.md) (sections 2, 11) and changes no v4.2 or v4.3 doc, set, config or lock.

## 0. Decided by the user (2026-12-12, about 07:45)

v4.2's learned unload failed its final pilot; **v4.2 ships with the scripted unload**, as pre-registered (`docs/v4_2_targets.md` §4.3 on `v42-unload-r2`). The unload is to be learned in the **next release**, pre-registered, **with a more tolerant place**.

## 1. Goal, and why round 3 failed

**Goal:** a learned unload, as reliable as the compliant pull, faster, and handing over modules the learned place can place.

**Pilot 2** (`cell_unload_r3b2_pilot_seed0`, 4M steps, 5 h 30 min; gate `docs/v4_2_unload_r3.md` §4, §7.3, §11.2; `~/scratch/logs/v42_unload_r3/r3b2_pilot_probe_{A,B}.json`, to be committed with its reading):

| Item | Bar | Pilot 2 | Script |
|---|---|---|---|
| Probe A / B success | ≥ 99/100, ≥ 29/30 | 100/100, 30/30 | 100/100, 30/30 |
| Paired median time, A | ≤ −0.5 s | −1.5 s (−1.575, −1.45) | |
| Median \|z\| along the fingers, A / B | ≤ 3.0 mm | **3.02** / 1.69 | |
| Median \|x_b\| (grip belief), A / B | ≤ 0.5 mm | **1.687 / 2.865** | 0.019 / 0.047 |

Reliability and speed passed; centring did not. A centring cost moves a median; the place fails on the tail.

**The place's tolerance** (`docs/future_place_tolerance.md` §4, `results/future/place_tolerance/summary.json` on `future-place-tolerance` 5de1669; 78 `place_dev_v1` episodes per cell, model C):
- **Along the fingers, a cliff on the low side:** at u_z −2 mm seeds 0/1/2 place 10, 20, 72 of 78; at −4 mm seeds 0-1 place 0. Up to +8 mm is tolerated. The script places 78/78.
- **Along the pads, gradual:** at u_x −4/+4 mm, 62/44, 65/51, 73/77. The replay adds about +0.8 mm along x.

**So a passing gate would likely still have failed the lock rule.** A rough lookup on pilot 2's 130 hand-offs (`~/scratch/claude/predict/out/pilot2_20261212_0735/prediction.txt`; never a gate, optimistic outside its table) predicts Cb net losses of about **92 / 84 / 27 of 312** against a trigger of **4** (`docs/v4_2_cell.md` §10.3 on `v42-cell`); 23 of 130 hand-offs were below −2 mm along the fingers.

## 2. Designs

Units: an unload seed of 4M steps ≈ 5.5 h; a place round (pilot and three seeds) ≈ 18-20 run-hours ([v4_2_place_r2.md](v4_2_place_r2.md)); a replay 45-60 min per seed; at most two trainings at once.

**(a) A tolerant place v2, then a learned unload judged through it.**
- `cell_place_v2`: the place's round-2 recipe with one change, the hand-off pool: the scripted `cell_place_handoffs_train_v2.json` mixed with offsets from unload **training streams only**, carried as the cell has them (input: the grip's belief; error: truth minus belief). Ranges: along the fingers **down to −6/−7 mm** (4-5 mm below today's −2.20 to −0.28) and up to +18 mm; along the pads **±5 mm realized**.
- `cell_unload_v2`: round 3's B2 configs unchanged (4M steps, rate decayed to 0, the centring cost as training-only shaping). The median items leave the gate; the replay through place v2 judges the hand-offs.
- **Cost:** sets, pool, tests about 1 day; training about 30-37 run-hours per round of both; **round 1 about 3-4 working days; worst case (3 rounds each) about 2 weeks.**
- **Risks:** P1 is tight (seed 1 at 5/624); seeds 0-1 now place 0/78 at −4 mm, so 1M steps may not suffice; the one-sided "not released" is not understood.

**(b) A much tighter unload against the locked place.** One change: **narrow the grip window** (today −5 to +20 mm along the fingers) and aim along the pads at the camera estimate, as the script does; not a stronger cost (two cost pilots missed, and a cost does not bound the tail).
- **Cost:** about 16.5 run-hours per round (pilot included), 1.5-2 days; no place training.
- **Risks:** under 4 of 312 needs a tail about as tight as the script's (|z| p90 1.83 mm) on every seed; the window may cost U1 and the unload's speed win.

**(c) Both:** (a) with (b)'s window in the unload's round 1. **Cost:** (a) plus an unload pilot, about 4-5 days for round 1. More margin, but two chain changes at once, and the window's risk taken before it is known to be needed.

**Recommended: (a), with (b)'s window pre-registered as the unload's round 2.** It fixes the side with a measured cause and ceiling (the script places 78/78 at every offset tried) and reuses an unload recipe that already met reliability and speed.

## 3. Targets, committed before any run

**Rules (v4.2's):** new versions, not v4.2 rounds; three seeds judged each on its own; all-or-none locks, final checkpoint binding, deterministic; at most 3 rounds per skill, one change per round; pilots on training streams only, not rounds; exact McNemar, Wilson 95 %, paired bootstraps; every result reported.

**Place v2,** per seed, paired with the speed-matched script told the same belief (Ib):
- **PV1:** on `place_final_v2` (scripted hand-offs, 624) at most 5 failures, not significantly more than the script, nor than the v4.2 place's same seed.
- **PV2:** on `place_offcentre_final_v1` (624) at most 5 failures, not significantly more than the script.
- **PV3 (win):** P2, at least 0.5 s faster; P3 reported.
- **Pilot GO:** the place round-2 pilot gate, plus at least 95/100 at u_z −4 mm (training stream). **Lock** if every seed meets PV1-PV2 on the dev sets; one one-shot.

**Unload v2,** per seed, paired with the compliant pull:
- **UV1-UV3:** U1-U3 as v4.2's on `unload_final_v2`; U1 must hold, U2 or U3 the win.
- **Pilot** (if run): round 3's items 1-4; centring read, not gated.
- **Lock rule:** all or none, if (a) every seed meets U1 on `unload_dev_v2` (≤ 2 of 200, McNemar), and (b) **the place-gap replay does not fire**: each seed's dev hand-offs through place v2's locked same seed, under Cb, on `place_dev_v2`; T1 at a net loss of 4 of 312, T2 by McNemar against the script told the same belief. E, I, C and cross-seed pairs reported; every replay **by the sign of z and x**. Place v2 locks first.
- **On failure:** round 2 is the window; round 3 only with the user's approval. If place v2 fails its three rounds, the unload stays scripted.

**Fresh sets** (digests committed before training; no v4.2 set reused, including the never-run `unload_final_v1` and `unload_stretch_v1`):
- `unload_dev_v2` 200, `unload_final_v2` 300, `unload_stretch_v2` 300;
- `place_dev_v2` 312, `place_final_v2` 624, `place_stretch_v2` 312, from new scripted streams (`place_dev_v1` shaped the pool, so it does not judge);
- `place_offcentre_dev_v1` 312 and `_final_v1` 624: **pilot 2's policy on a fresh stream** (kept out of the pool) plus a grid over the pool's ranges. The pool: round 2's seeds and pilot 1 on other fresh streams, topped up uniformly below −2 mm;
- proposed seeds 20261290-20261298, probe reset seeds 760000+ and 770000+ (unused at writing; rechecked when drawn).

## 4. Release vehicle and sequencing against v4.3

| Option | v4.3's cell | Cost to v4.3 |
|---|---|---|
| Before or inside v4.3 | a new cell lock with both skills, 16 training cells | waits 1-3 weeks, new Timing and shifts; breaks its A2 ("does not wait on the unload") |
| **Parallel, released as v4.4** | the v4.2 cell lock, scripted unload, **13 training cells** | none |

**Recommended: parallel, released as v4.4.**
- v4.3 re-merges as outcome B (`docs/v4_3_progress.md` §5.3 on `v43-train-ready`): the `tests/test_v42_cell.py` conflict resolved as 9b804c5 (or v42-integration's), then the explicit commit removing `loo_unload_seed0-2` from both training configs (f3ba7c5's line); mix 60.9 / 39.1 % at `loo_weight` 0.75. Its claim names the presentation and unload as scripted.
- v4.3's phase 3 needs about 2 CPU-h per seed per round, so both trainings fit beside it.
- v4.4: a new cell lock (16 cells with the learned unload), Timing refitted from development shifts, C1-C5 as v4.2's, and v4.3's scheduler rerun through its gap check; retrained only if that check says so.

## 5. Questions for the user

1. Is "the next release" v4.4, developed beside v4.3 (recommended), rather than holding v4.3?
2. Design (a) with the window as the unload's round 2 (recommended), or (c)?
3. Place v2's input: the grip's belief unclamped, the clamp range following the pool (recommended), or the clamp kept? Pool ranges −7 to +18 mm (fingers), ±5 mm realized (pads)?
4. May pilot 2 serve as unload v2's pilot (same configs; items 1-4 met), saving about 5.5 h?
5. PV2 as a bar at 5 in 624 (recommended), or reported only?
6. If place v2 fails its three rounds: stop with the unload scripted (recommended), or judge unload v2 through the v4.2 place (expected to fire)?
