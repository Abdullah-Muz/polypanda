# v4.4 pre-registration DRAFT: place v2, unload v2 and the chain

> **DRAFT: not yet pre-registered; nothing may run against it.** No set is drawn, no seed used, nothing trained or evaluated for it. Two no-training readings (R1, R2 below) must land first and may change numbers. Markers: `[[AFTER READINGS: ...]]` a value R1 or R2 may change, with what decides it; `[[TO DECIDE: ...]]` a choice the proposal leaves open; `(approved by the user 2026-12-12: ...)` a value changed from the approved proposal (the proposal's value is kept beside it), to be approved explicitly. It becomes binding only when every marker is gone and the user's approval is the first line, in v4.2's form.

*Drafted 2026-12-12 on `v44-candidates` from [v4_x_learned_unload_proposal.md](v4_x_learned_unload_proposal.md) section 4 (revision 2, `9394b30`) and the user's five answers of 2026-12-12 (its section 7). Revision 2 of this draft folds in an independent review. Format: `docs/v4_2_targets.md` §3-5 and the unload's round-2/3 lock rules (`v42-integration`). It changes no v4.2 or v4.3 doc, set, config or lock.*

## 0. Rules (v4.2's, unchanged)

- New skill versions (`cell_place_v2`, `cell_unload_v2`), not v4.2 rounds; the v4.2 `place` lock (`dbf9f6d`) stays untouched.
- Pure PPO; seeds 0, 1, 2 per skill, each judged on its own; all-or-none locks; the last round's final checkpoint binding; deterministic evaluation binding.
- At most 3 rounds per skill, one change per round, each round's configs committed before it trains. Pilots read training streams only, never a dev set.
- Exact McNemar on discordant pairs (more failures with p < 0.05 fails); Wilson 95 %; paired bootstraps (10,000 resamples, fixed seed) for paired medians; no IQM.
- The same budget and the 50 N damage limit judge policy and script alike. Sets are drawn with digests before the skill they measure trains; final sets run once.
- **Crashed jobs:** a crashed training run is rerun from scratch with the same seed and config, the crash and the rerun logged in its round's doc. A crashed evaluation job only is rerun alone; nothing is rerun because of its result.

## 1. The two readings first (no training)

| | Reading | What it can change |
|---|---|---|
| **R1** | (e1) a conditional scripted re-grip, priced offline from pilot 2's 130 probe rows; its band fixed on pilot 1's rows; re-grip time from 20 training-stream hand-offs (reset seeds 781000-781019) | whether (e1) stays a fallback or becomes a design; the fallback order (§7); the band any (e1) gate would use |
| **R2** | the locked v4.2 place on `place_dev_v1`, told z clipped to its training range (−2.20 to −0.28 mm), across the tolerance reading's low-z cells. **In progress on `future-place-tolerance`; not yet committed.** | whether C2 clips z (§2); the pool's low-z range and the pilot's −4 mm item (§3); unload round 2's window (§4); whether (b), (d) or a clamp-only place is cheaper than (a) |

Both are reported whatever they show.

**Decision point for the user, after R2 and before any set is drawn** `[[TO DECIDE]]`:
- If the z input clamp alone rescues the locked place at −4 mm along the fingers to near its centred rate (for example, within 3 of 78 of its u = 0 count, every seed), an **input-clamp place v2** (the locked place with a both-axis clamp, no retraining) is the simpler design and is put to the user in place of (a)'s retrained place.
- If R1 prices (e1) at a net chain time still at least 0.5 s faster than the scripted chain, (e1) beside the locked place is put to the user as a design, not only a fallback.
- Otherwise (a) goes ahead as approved.

## 2. The belief model C2 and the replay correction

**C2 (every replay and chained run):** the learned place is told the cell's recorded grip belief (`grip_belief_mm`) on both axes, clipped to place v2's own pool range (`place_clamp_range`, read from its pool). v4.2's x clamp (−0.114 to +0.135 mm) is not used for place v2. `[[AFTER READINGS: R2 decides whether z is clipped to the pool range or passed unclipped.]]` Today's `place_clamp_range` clips x only; the both-axis change is code, tested before the first replay. The script is handed the same belief unclipped. Cb, C, E and I are run and reported; only C2 decides.

**The bias correction:** `moved_handoff` (`probes/place_gap_replay.py`) leaves the module about +0.8 mm along x from where it is put (median +0.77, p10-p90 +0.18 to +0.91 mm; `docs/future_place_tolerance.md` §4.1). From v4.4 it puts the module at u − 0.8 mm along x. A unit test of the shift (no simulation), then **the bias check**, validated where the pool and the sets go:
- cells: x −5, 0, +5 mm (z 0); z −4 mm (x 0); and jointly x −5 / z −4 and x +5 / z −4; 20 training-stream episodes per cell (reset seeds 780000-780199);
- **binding, on each axis of each cell:** the median realized offset within **±0.3 mm** of the target, **and** p10 and p90 within **±0.75 mm** of it;
- **if it fails:** no replay, top-up or grid hand-off is made; the correction is fixed and the check rerun on fresh seeds from the same sub-range; this is tooling, not a round. If it cannot be met, the realized spread goes to the user before anything is drawn.
- Every table states realized offsets, by sign.

## 3. Place v2 (first)

**Configs:**
- `configs/cell_place_v2.yaml` = `configs/cell_place_r2.yaml` with one coupled change: the training pool **and** the C2 input range read from it.
- `configs/cell_place_v2_ppo.yaml` = `configs/cell_place_ppo_r2.yaml` with only the env path changed; the pilot's config likewise. Tests: every other field equal to round 2's.
- **Prepared, not armed:** the templates (`configs/cell_place_v2{,_ppo,_ppo_pilot,_r1}_TEMPLATE.yaml`) and the launcher `scripts/launch_place_v2.sh` are on `v44-place-v2-code` (`8932249`). The launcher refuses to run until this pre-registration is final: an approved `docs/v4_4_preregistration.md` with no DRAFT banner or marker, the user's GO marker, and no placeholder left in a config.

**The pool** `data/handoff/cell_place_v2_handoffs_train_v1.json`. Renamed: the proposal's `cell_place_handoffs_train_v2.json` already exists as v4.2's 600 scripted hand-offs (digest `2199608dfae5`); a test refuses v4.2's file as place v2's pool.
- About 50/50 off-centre and scripted hand-offs. `[[AFTER READINGS: R2 may change the share.]]`
- Realized ranges −7 to +22 mm along the fingers, ±5 mm along the pads. `[[AFTER READINGS: R2 decides the low-z end.]]`
- Off-centre hand-offs: round 2's three unload seeds and pilots 1 and 2, rolled out on fresh training streams (790000+), each run named with its sha256.
- Top-ups below −2 mm along the fingers are drawn jointly with x, through the corrected `moved_handoff`. Digest committed before the pilot.
- `[[TO DECIDE: the pool's size, its builder seed and the top-up count are not specified. Recommended: 1,200 hand-offs, the scripted half being v4.2's 600 training hand-offs (`cell_place_handoffs_train_v2.json`, a training stream, which may be what the proposal's parenthetical names) and the off-centre half 600 new; the builder seeded at 790000, each source on its own named spawn key; top-ups about a quarter of the off-centre half (150), the count fixed with R2's low-z end. The pool test refuses v4.2's file as the whole pool, not as its scripted half.]]`

**Pilot** (seed 0, `cell_place_v2_r1_pilot_seed0`, 1M steps, training stream only). `[[TO DECIDE: the length conflicts: 1M here, but round 2's pilot config, which v2's pilot copies, is 700k. Recommended: 1M, the seeds' length, so the pilot's final checkpoint shows what a seed's will be, at about 1.5 h more; validations every 50k as round 2's.]]` GO if:
1. round 2's pilot gate (`v4_2_place_r2.md` §3): the trays by about 300k; the bin at least 14 of 15 (of 19) at each validation from 600k; flipped bin at least 23/24 on the final checkpoint;
2. at least **95/100 placed at z −4 mm** realized (downward), corrected x at 0, on reset seeds 782000-782099, deterministic. `[[AFTER READINGS: R2 may move the level.]]`
3. reported beside it: the corner x −4 / z −3 mm, 50 episodes (782100-782149). `[[TO DECIDE: whether the corner gates. Recommended: reported, not gating, in round 1: the approved gate names only the −4 mm item, and a bar here would be a new one; if the corner fails, it is the evidence for round 2's change.]]`

**Pilots and rounds** `[[TO DECIDE: recommended]]`: a NO-GO pilot is not a round, but there is at most one pilot per round; a second NO-GO idea needs a new round's change. **Step count:** the seeds train the pilot's length (1M); a longer run is a later round's one change, never a silent extension.

**Seeds:** `cell_place_v2_r1_seed{0,1,2}`, 1M steps each.

**Targets** (each seed, paired episode by episode):

| # | Set | Bar |
|---|---|---|
| PV1 | `place_final_v2` (624, scripted hand-offs) | at most **5 failures**, not significantly more than the script's (McNemar); **and** at most **the v4.2 place's same-seed failures on the same set + 3** `(approved by the user 2026-12-12: changed from the proposal's +2, because a +2 margin in 624 fails a seed exactly as good as the v4.2 place about 12-27 % of the time)` |
| PV2 | `place_offcentre_final_v1` (624) | at most **5 failures**, not significantly more than the script told the same belief |
| Time | `place_final_v2` | paired median time against **the v4.2 place's same seed** at most **+0.2 s**, judged on the point estimate; its 95 % bootstrap CI reported, not gated |
| PV3 | `place_final_v2` | paired median time against the script: **reported, no bar** (not in the approved proposal) |

The v4.2 locked place runs on `place_dev_v2` and `place_final_v2` as the comparator, its rows committed. P3 (tray-force p90) is reported, no bar.

**PV2 is in distribution.** Pilot 2's hand-offs seed both the pool and the off-centre sets (on disjoint streams), and the grid stays inside the pool's range. PV2 shows the place learned its pool; **the chain (§5) is the generalisation test.**

**Lock rule (place v2 locks first):** all three seeds' `@final` or none, if every seed meets, **on the dev sets**, PV1 (`place_dev_v2`, 312), PV2 (`place_offcentre_dev_v1`, 312) and the time bar, with dev bars: at most **3 failures in 312**, and at most the v4.2 place's same-seed dev failures **+ 2**. `(approved by the user 2026-12-12: the proposal gives no dev bars; ≤ 3 and +2 in 312, because ≤ 2 and +1 fail a seed as good as v4.2 too often; v4.2 seed 0 had 7 in 312 on place_dev_v1.)` The lock commit names each checkpoint (run, sha256 prefixes of model and normalization, `env_config.yaml` hash, training commit). Its one-shots wait for §5.

**Round 2's candidate:** the release interlock (e2): the low-z failures are "not released", the interlock refusing. **Round 3:** its change committed before it trains.

## 4. Unload v2 (second)

**Configs:** `configs/cell_unload_v2.yaml` = `cell_unload_r3b2.yaml` and `configs/cell_unload_v2_ppo.yaml` = `cell_unload_ppo_r3b2.yaml` (on `v42-unload-r2`, not on this branch), byte-identical but for the env path, sha256 recorded: 4M steps, the rate decayed from 1e-4 to 0, 4 envs, B2's training-only centring cost. Trained from scratch.

**Pilot (disclosed post hoc):** pilot 2 (`cell_unload_r3b2_pilot_seed0`) counts as round 1's pilot. Its gate, round 3's items 1-4 (validation ≥ 58/60 at 3.9M and 4M, none over 50 N; probe B ≥ 29/30; no spike over 50 N; probe A ≥ 99/100 and ≤ −0.5 s, CI below 0), was written after its reading. It met all four. It decides only GO to the seeds; no claim is made from it; its checkpoint is not reused.

**Seeds:** `cell_unload_v2_r1_seed{0,1,2}`. They may train while place v2 runs (two trainings at once at most), but cannot lock before place v2 does.

**U1** (every failure kind and the 15 s budget counted, as v4.2): at least 297/300 out and held on `unload_final_v2`, not significantly worse than the script (`ScriptedUnloadPolicy`, `fast_scripts`). U2, U3 recorded, no bar.

**Lock rule:** all three `@final` or none, only if both hold:
- **(a)** every seed meets U1 on `unload_dev_v2`: at most 2 failures in 200, McNemar;
- **(b)** the corrected replay of that seed's successful dev rows through **place v2's same seed**, under C2, on `place_dev_v2` (all 312) does not fire. **T1:** a net loss of at least **4 of 312** against place v2's own result on the set. **T2:** more policy-only than script-only failures, exact McNemar p < 0.05, counted only where the set as it is is not already significant (`docs/v4_2_cell.md` §10.3, unchanged). `check --n 40` must reproduce the committed rows first.

**Round 2:** the narrower grip window (today −5 to +20 mm along the fingers), aimed along the pads at the camera estimate. `[[AFTER READINGS: R1 and R2 set the window.]]` Its pilot gate is written before it runs; probes on 783000+.
**Round 3:** only after place v2 locks and with the user's approval: a training reward from place v2's critic at the hand-off (Sequential Dexterity style). Physics replays and chained runs judge it, never the critic. No T-STAR discriminator.

## 5. The chained evaluation (primary endpoint)

After both locks, once each, in this order: `unload_final_v2` (then `unload_stretch_v2`); `place_final_v2` and `place_offcentre_final_v1` with the script and the v4.2 place (then `place_stretch_v2`); then `chain_final_v1`.

**The chain:** each module unloaded by unload v2 seed s, presented by the **same scripted presentation in both arms**, and placed by place v2 seed s, in the same episode, under C2. Paired with the scripted chain on the same episodes (the compliant pull, the same presentation, the speed-matched place).
- **Time:** from the unload's start to the hand coming up after the place.
- **Success:** U1's failure kinds, then the presentation's capture rule, then the place's rule, each within its own budget. Failures are attributed by stage.

**Chain success, per seed, on `chain_final_v1`: 600 episodes, at most 6 failures.** `(approved by the user 2026-12-12: changed from the proposal's 300 episodes and ≥ 297/300, because the scripted chain fails about never, so McNemar cannot decide, and ≤ 3 of 300 passes a seed with a true 1 % failure rate 65 % of the time and 2 % 15 % of the time; ≤ 6 of 600 passes about 97 % at 0.5 % and about 5 % at 2 %, for about 2 CPU-h more.)`
- **What it is:** a **floor**, not a comparison. At 594/600 the Wilson 95 % lower bound is 97.8 %. Exact McNemar against the scripted chain is **reported**, not deciding. No "as reliable as the scripted chain" claim is made.
- **Win:** a paired median chain time at least **0.5 s** shorter, its 95 % bootstrap CI below 0.
- **Verdict:** **win** (the floor, U1, PV1, PV2 and the time bar hold, plus the win), **tie** (all hold, no win), **miss** (any fails). Every seed reported.
- **If place v2 is locked but misses a one-shot**, the chain still runs and is reported; the verdict is a miss.
- Signed offsets at the hand-off are secondary, reported by sign.

The v4.4 cell (16 cells, shifts below, C1-C5 as v4.2's) gets its own lock rule later (proposal §5).

## 6. Sets and seeds

| Set | Episodes | Set seed | Source |
|---|---|---|---|
| `unload_dev_v2` | 200 | 20261290 | `unload_*_v1`'s approved distribution (2026-12-01) |
| `unload_final_v2` | 300 | 20261291 | the same |
| `unload_stretch_v2` | 300 | 20261292 | the stretch camera on module and nest |
| `place_dev_v2` | 312 | 20261293 | new scripted hand-off stream |
| `place_final_v2` | 624 | 20261294 | new scripted hand-off stream |
| `place_stretch_v2` | 312 | 20261295 | as `place_stretch_v1`'s changes |
| `place_offcentre_dev_v1` | 312 | 20261296 | pilot 2's policy on a stream disjoint from the pool's, plus a grid inside the pool's range `[[AFTER READINGS: R2 sets the grid's z cells]]` |
| `place_offcentre_final_v1` | 624 | 20261297 | the same, disjoint from dev |
| `chain_final_v1` | **600** `(approved by the user 2026-12-12: proposal 300; see §5)` | 20261298 | unload and place episodes drawn together |
| (reserve) | | 20261299 | unused |

- The order above is this draft's (the proposal gives the range only) `[[TO DECIDE]]`. Each set's streams (episodes, hand-offs, noise) come from **named spawn keys** under its set seed, listed in the generator; a test checks that no two streams of any set, the pool or a probe collide.
- **Reset-seed sub-ranges:** bias check 780000-780199; R1 781000-781019; place v2 pilot 782000-782149; unload round-2 pilot 783000+; pool streams 790000+. (760000+ is `ur2_diag.py`'s; 700000+, 730000+ and 740000+ were v4.2's probe streams.)
- **v4.4 cell shifts:** final 4001-4006; development 200-219. Not v4.2's 2001-2006 or 4-99, nor v4.3's 3001-3006 or 100-119.
- **Checked 2026-12-12** with `git grep` on all 63 local branches, the proposal and candidates files excluded: 20261290, -91, -93, -95, -97, -99 and any `2026129x`, 780000, 780001, 790000, 790100 and 770000: no hit. 4001-4006: no hit in any doc, script, config or shell file (only as data values in result CSV/JSON); no "200-219" or "4001-4006" range anywhere. Rechecked when drawn; digests committed before any training.

## 7. Stopping rule and fallbacks

- **The bias check fails:** nothing that uses `moved_handoff` runs (§2).
- **Place v2 fails its three rounds:** stop. The unload stays scripted; v4.4 reports place v2 as a miss. The named fallbacks, each needing its own pre-registration and approval: **(d)** a scripted precisor nest between unload and place, its time counted against the learned cell, never called all-learned; **(e1)** a conditional scripted re-grip, its band fixed on data other than the data that judges it. `[[AFTER READINGS: R1 sets their order.]]`
- **Unload v2 fails its three rounds:** the unload stays scripted. Place v2's one-shots still run (PV1, PV2, the time bar); no learned chain runs and the primary endpoint is reported as a miss. Optionally, a descriptive chain of the scripted unload and place v2 on `chain_final_v1`, no bar.
- **No round 4** of either skill; a miss on a one-shot is a miss, not a reason to retrain.

## 8. Reported regardless of outcome

R1 and R2; the bias check; every pilot's reading (pilot 2 marked post hoc) and every NO-GO's diagnosis; every seed's dev read per round, with failure kinds; the v4.2 comparator's rows; realized offsets on both axes, by sign; every replay under C2, Cb, C, E and I, with the script's own net loss and success by offset band; the chain's failures by stage, and the scripted chain's failures; McNemar on the chain; PV3, U2, U3, P3; time and force p90 and max; the stretch sets; misses and ties.

## 9. Feasibility (process-hours, one training or evaluation process each)

| Step | Process-hours |
|---|---|
| Place v2 round (pilot and three seeds) | about 22-23 |
| Unload v2 round 1 (three seeds; pilot 2 already run) | 16.5-21 |
| Unload v2 rounds 2 and 3 (pilot and three seeds) | 22-28 each |
| Replays per unload round (C2, Cb, C, E, I; policy and script) | 11-15 |
| **Best case** (one round each, then the one-shots and the chain) | **about 60** |
| **Worst case** (three rounds each) | **about 205** |

At most two processes at once: that is the whole machine's memory cap, shared with v4.3. v4.2's place runs measured 2.8-3.5 GB each, so a run is budgeted at **3.5 GB**, with **3 GB** left free besides; v4.3's jobs count against the same cap. `[[TO DECIDE: recommended: the place v2 launcher's memory check (2 GB a run + 3 GB free on v44-place-v2-code 8932249) raised to 3.5 GB a run before it is armed.]]` So the worst case is about 4.5 days of compute alone, and about 3-4 weeks with the review gates between rounds. (The proposal's "18-20 run-hours" per place round was wall time with two at once.)

## 10. What changes from v4.2

- **Targets §5 amended:** v4.2 says a learned unload's hand-offs are "measured in the cell ..., not retrained for". For v4.4 the place is retrained for them.
- The place's input is C2 (the unclamped belief, clipped to its own pool's range), not model C's x clamp.
- The primary endpoint is the chain, judged as a floor; the skills' bars are guards.
- PV1 adds a no-loss margin against the v4.2 place (failures and time).
- The replay is bias-corrected and checked where the pool goes; tables give realized offsets.
- Fresh sets and seed ranges; no v4.2 set reused. Pilot 2 is a disclosed post-hoc pilot.

## 11. Before the user approves this as the pre-registration

- [ ] R1 and R2 committed with their results; every `[[AFTER READINGS]]` replaced by a number; the §1 decision point answered.
- [ ] Every `[[TO DECIDE]]` answered and every `[[FOR THE USER]]` approved or reverted.
- [ ] The seed allocation and spawn keys fixed; every value regrepped as unused on all branches.
- [ ] B2's configs brought onto the v4.4 branch, sha256 matching `v42-unload-r2`.
- [ ] C2's both-axis clip, the bias correction and its check, the chained evaluator, the pool test and the set generators specified (code may follow approval; tests before any run).
- [ ] v4.3 confirmed unaffected (outcome S), and the compute shared with it agreed.
- [ ] The banner removed, the file renamed `docs/v4_4_preregistration.md`, and "Approved by the user on <date>" as its first line.
