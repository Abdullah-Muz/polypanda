# v4.4 pre-registration DRAFT: place v2, unload v2 and the chain

> **DRAFT: not yet pre-registered; nothing may run against it.** No set is drawn, no seed used, nothing trained or evaluated for it. Two no-training readings (R1, R2 below) must land first and may change numbers. Every value they could change is marked `[[AFTER READINGS: ...]]` with what decides it; every choice the proposal leaves open is marked `[[TO DECIDE: ...]]`. It becomes binding only when the markers are gone and the user's approval is the first line, in v4.2's form.

*Drafted 2026-12-12 on `v44-candidates` from [v4_x_learned_unload_proposal.md](v4_x_learned_unload_proposal.md) section 4 (revision 2, `9394b30`) and the user's five answers of 2026-12-12 (its section 7). Format: `docs/v4_2_targets.md` §3-5 and the unload's round-2/3 lock rules (`v42-integration`). It changes no v4.2 or v4.3 doc, set, config or lock.*

## 0. Rules (v4.2's, unchanged)

- New skill versions (`cell_place_v2`, `cell_unload_v2`), not v4.2 rounds; the v4.2 `place` lock (`dbf9f6d`) stays untouched.
- Pure PPO; seeds 0, 1, 2 per skill, each judged on its own; all-or-none locks; the last round's final checkpoint binding; deterministic evaluation binding.
- At most 3 rounds per skill, one change per round, each round's configs committed before it trains. Pilots read training streams only, never a dev set.
- Exact McNemar on discordant pairs (more failures with p < 0.05 fails); Wilson 95 %; paired bootstraps (10,000 resamples, fixed seed) for paired medians; no IQM.
- The same budget and the 50 N damage limit judge policy and script alike. Sets are drawn with digests before the skill they measure trains; final sets run once.

## 1. The two readings first (no training)

| | Reading | What it can change |
|---|---|---|
| **R1** | (e1) a conditional scripted re-grip, priced offline from pilot 2's 130 probe rows; its band fixed on pilot 1's rows; re-grip time from 20 training-stream hand-offs (proposal §2.1) | whether (e1) stays a fallback or becomes the cheaper route; the fallback order (§7); the band any (e1) gate would use |
| **R2** | the locked v4.2 place on `place_dev_v1`, told z clipped to its training range (−2.20 to −0.28 mm), across the tolerance reading's low-z cells (proposal §2.2; running on `future-place-tolerance`) | whether C2 clips z (§2); the pool's low-z range and the pilot's −4 mm item (§3); unload round 2's window (§4); whether (b) or (d) is cheaper than (a) |

Both are reported whatever they show. If either makes (a) the wrong design, this draft goes back to the user before anything else.

## 2. The belief model C2 and the replay correction

**C2 (every replay and chained run):** the learned place is told the cell's recorded grip belief (`grip_belief_mm`) on both axes, clipped to place v2's own pool range (`place_clamp_range`, read from its pool). v4.2's x clamp (−0.114 to +0.135 mm) is not used for place v2. `[[AFTER READINGS: R2 decides whether z is clipped to the pool range or passed unclipped.]]` Today's `place_clamp_range` clips x only; the change to both axes is code, tested before the first replay. The script is handed the same belief unclipped (the clamp is the learned place's only). Cb, C, E and I are run and reported; only C2 decides.

**The bias correction:** `moved_handoff` (`probes/place_gap_replay.py`) leaves the module about +0.8 mm along x from where it is put (median +0.77, p10-p90 +0.18 to +0.91 mm; `docs/future_place_tolerance.md` §4.1). From v4.4 it puts the module at u − 0.8 mm along x.
- A unit test of the shift (no simulation).
- A check on 20 training-stream episodes (reset seeds 780000-780019), run before any replay: the **median** realized x within ±0.3 mm of u, p10-p90 reported. `[[TO DECIDE: median or per-episode; per-episode would likely fail on the spread alone.]]`
- Every table states realized offsets, by sign.

## 3. Place v2 (first)

**Configs:**
- `configs/cell_place_v2.yaml` = `configs/cell_place_r2.yaml` with one coupled change: the training pool **and** the C2 input range read from it.
- `configs/cell_place_v2_ppo.yaml` = `configs/cell_place_ppo_r2.yaml` with only the env path changed; the pilot's `configs/cell_place_v2_ppo_pilot.yaml` = `cell_place_ppo_r2_pilot.yaml` likewise (700k steps).
- Tests: every other field equal to round 2's.

**The pool** (`data/handoff/cell_place_v2_handoffs_train_v1.json`: the proposal's name `cell_place_handoffs_train_v2.json` already exists as v4.2's 600 scripted hand-offs, digest `2199608dfae5`):
- About 50/50 off-centre and scripted hand-offs. `[[AFTER READINGS: R2 may change the share.]]`
- Realized ranges −7 to +22 mm along the fingers, ±5 mm along the pads. `[[AFTER READINGS: R2 decides the low-z end.]]`
- Off-centre hand-offs: round 2's three unload seeds and pilots 1 and 2, rolled out on fresh training streams (790000+), each run named with its sha256.
- Top-ups below −2 mm along the fingers are drawn jointly with x (pilot 1's low z came with the drawer's x offset), through the corrected `moved_handoff`.
- Digest committed before the pilot.

**Pilot** (seed 0, run `cell_place_v2_r1_pilot_seed0`, training stream only). GO if:
1. round 2's pilot gate (`v4_2_place_r2.md` §3): the trays by about 300k; the bin at least 14 of 15 (of 19) at each validation from 600k; flipped bin at least 23/24 on the final checkpoint;
2. at least **95/100 placed at −4 mm** realized along the fingers, deterministic. `[[TO DECIDE: the proposal does not name the axis; drafted as z, the cliff.]]` `[[AFTER READINGS: R2 may move the level.]]`

**Seeds:** `cell_place_v2_r1_seed{0,1,2}`, 1M steps each (about 6 h). The step count is fixed from the pilot, before the seeds, and committed. Round 1 is 18-20 run-hours.

**Targets** (each seed, paired episode by episode):

| # | Set | Bar |
|---|---|---|
| PV1 | `place_final_v2` (624, scripted hand-offs) | at most **5 failures**, not significantly more than the script's (McNemar); **and** at most **the v4.2 place's same-seed failures on the same set + 2** |
| PV2 | `place_offcentre_final_v1` (624) | at most **5 failures**, not significantly more than the script told the same belief |
| PV3 | `place_final_v2` | paired median time against the script at most −0.5 s, its CI below 0 (v4.2's P2). `[[TO DECIDE: not in proposal §4, added here; nearly implied by the time bar below.]]` |
| Time | `place_final_v2` | paired median time against **the v4.2 place's same seed** at most **+0.2 s** |

The v4.2 locked place runs on `place_dev_v2` and `place_final_v2` as the comparator. P3 (tray-force p90) is reported, no bar.

**Lock rule (place v2 locks first):** all three seeds' `@final` or none, if every seed meets PV1, PV2 and the time bar **on the dev sets**: `place_dev_v2` (312) and `place_offcentre_dev_v1` (312). `[[TO DECIDE: dev-scaled bars; drafted as at most 2 failures in 312 and the v4.2 place's same-seed dev failures + 1. v4.2 seed 0 had 7 in 312 on place_dev_v1, so seed 0 is the risk.]]` The lock commit names each checkpoint (run, sha256 prefixes of model and normalization, `env_config.yaml` hash, training commit). Its one-shots wait for §5.

**Later rounds:** a round's one change and its gate are committed before it trains `[[TO DECIDE: not named by the proposal; the tolerance proposal's candidate is the release interlock (e2)]]`.

## 4. Unload v2 (second)

**Configs:** `configs/cell_unload_v2.yaml` = `cell_unload_r3b2.yaml` and `configs/cell_unload_v2_ppo.yaml` = `cell_unload_ppo_r3b2.yaml` (on `v42-unload-r2`, not on this branch), byte-identical but for the env path, sha256 recorded: 4M steps, the rate decayed from 1e-4 to 0, 4 envs, B2's training-only centring cost. Trained from scratch.

**Pilot (disclosed post hoc):** pilot 2 (`cell_unload_r3b2_pilot_seed0`) counts as round 1's pilot. Its gate, round 3's items 1-4 (validation ≥ 58/60 at 3.9M and 4M, none over 50 N; probe B ≥ 29/30; no spike over 50 N; probe A ≥ 99/100 and ≤ −0.5 s, CI below 0), was written after its reading. It met all four. It decides only GO to the seeds; no claim is made from it; its checkpoint is not reused.

**Seeds:** `cell_unload_v2_r1_seed{0,1,2}`, about 5.5 h each. They may train while place v2 runs (two trainings at once at most), but cannot lock before place v2 does.

**U1** (every failure kind and the 15 s budget counted, as v4.2): at least 297/300 out and held on `unload_final_v2`, not significantly worse than the script (`ScriptedUnloadPolicy`, `fast_scripts`). U2, U3 recorded, no bar.

**Lock rule:** all three `@final` or none, only if both hold:
- **(a)** every seed meets U1 on `unload_dev_v2`: at most 2 failures in 200, McNemar;
- **(b)** the corrected replay of that seed's successful dev rows through **place v2's same seed**, under C2, on `place_dev_v2` (all 312) does not fire. **T1:** a net loss of at least **4 of 312** against place v2's own result on the set. **T2:** more policy-only than script-only failures, exact McNemar p < 0.05, counted only where the set as it is is not already significant (`docs/v4_2_cell.md` §10.3, unchanged). `check --n 40` must reproduce the committed rows first.

**Round 2:** the narrower grip window (today −5 to +20 mm along the fingers), aimed along the pads at the camera estimate. `[[AFTER READINGS: R1 and R2 set the window.]]` Its pilot gate is written before it runs.
**Round 3:** only after place v2 locks and with the user's approval: a training reward from place v2's critic at the hand-off (Sequential Dexterity style). Physics replays and chained runs judge it, never the critic. No T-STAR discriminator.

## 5. The chained evaluation (primary endpoint)

After both locks, once each, in this order: `unload_final_v2` (then `unload_stretch_v2`); `place_final_v2` and `place_offcentre_final_v1` with the script and the v4.2 place (then `place_stretch_v2`); then `chain_final_v1`.

**Chain success, per seed, on `chain_final_v1` (300):** each module unloaded by unload v2 seed s and placed by place v2 seed s in the same episode, under C2. Paired with the scripted chain on the same episodes: the compliant pull, then the speed-matched place.
- **Bar:** at least **297/300**, and not significantly worse by exact McNemar (non-inferiority as v4.2's: no margin, more learned-only failures with p < 0.05 fails).
- **Win:** a paired median chain time at least **0.5 s** shorter, its 95 % bootstrap CI below 0.
- **Verdict:** **win** (bar, U1, PV1-PV3 and the time bar hold, plus the win), **tie** (all hold, no win), **miss** (any fails). Every seed reported.
- `[[TO DECIDE: what the chain includes (the scripted presentation between, the same in both arms?), where its time starts and stops, and its success rule (U1's kinds, then the place's, each within its own 15 s budget).]]`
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
| `place_offcentre_dev_v1` | 312 | 20261296 | pilot 2's policy on a stream disjoint from the pool's, plus a grid `[[AFTER READINGS: R2 sets the grid's z cells]]` |
| `place_offcentre_final_v1` | 624 | 20261297 | the same, disjoint from dev |
| `chain_final_v1` | 300 | 20261298 | unload and place episodes drawn together |
| (reserve) | | 20261299 | |

- `[[TO DECIDE: the seed-to-set assignment above is this draft's; the proposal gives the range only. The place sets' hand-off streams need their own seeds (v4.2 used separate ones): drafted as spawn keys under each set seed.]]`
- **Probe streams** 780000+; **pool streams** 790000+ (760000+ is `ur2_diag.py`'s; 700000+, 730000+ and 740000+ were v4.2's probe streams).
- **v4.4 cell shifts:** final 4001-4006; development 200-219. Not v4.2's 2001-2006 or 4-99, nor v4.3's 3001-3006 or 100-119.
- **Checked 2026-12-12** with `git grep` on all 63 local branches, the proposal and candidates files excluded: 20261290, -91, -93, -95, -97, -99 and any `2026129x`, 780000, 780001, 790000, 790100 and 770000: no hit. 4001-4006: no hit in any doc, script, config or shell file (only as data values in result CSV/JSON); no "200-219" or "4001-4006" range anywhere. 760000 is `ur2_diag.py`'s, as the proposal says. Rechecked when drawn; digests committed before any training.

## 7. Stopping rule and fallbacks

- **Place v2 fails its three rounds:** stop. The unload stays scripted; v4.4 reports place v2 as a miss. The named fallbacks, each needing its own pre-registration and approval: **(d)** a scripted precisor nest between unload and place, its time counted against the learned cell, never called all-learned; **(e1)** a conditional scripted re-grip, its band fixed on data other than the data that judges it. `[[AFTER READINGS: R1 sets their order.]]`
- **Unload v2 fails its three rounds:** the unload stays scripted. `[[TO DECIDE: not in the proposal; drafted as place v2, if locked, still running its one-shots (PV1-PV3 reported), and no chain run.]]`
- **No round 4** of either skill; a miss on a one-shot is a miss, not a reason to retrain.

## 8. Reported regardless of outcome

R1 and R2; every pilot's reading (pilot 2 marked post hoc); every seed's dev read per round, with failure kinds; realized offsets on both axes, by sign; every replay under C2, Cb, C, E and I, with the script's own net loss and success by offset band; U2, U3, P3; time and force p90 and max; the stretch sets; misses and ties.

## 9. What changes from v4.2

- **Targets §5 amended:** v4.2 says a learned unload's hand-offs are "measured in the cell ..., not retrained for". For v4.4 the place is retrained for them.
- The place's input is C2 (unclamped belief, clipped to its own pool's range), not model C's x clamp.
- The primary endpoint is the chain, not each skill alone; the skills' bars are guards.
- PV1 adds a no-loss margin against the v4.2 place (+2 failures, +0.2 s).
- The replay is bias-corrected and tested; tables give realized offsets.
- Fresh sets and seed ranges; no v4.2 set reused.
- Pilot 2 is a disclosed post-hoc pilot.

## 10. Before the user approves this as the pre-registration

- [ ] R1 and R2 committed with their results; every `[[AFTER READINGS]]` replaced by a number.
- [ ] Every `[[TO DECIDE]]` answered by the user.
- [ ] The pool's file name fixed (no clash with v4.2's `cell_place_handoffs_train_v2.json`).
- [ ] The seed allocation fixed and every value regrepped as unused on all branches.
- [ ] B2's configs brought onto the v4.4 branch, sha256 matching `v42-unload-r2`.
- [ ] C2's both-axis clip, the −0.8 mm correction, the chained evaluator and the set generators specified (code may follow approval, tests before any run).
- [ ] The chain's success and time definitions written.
- [ ] v4.3 confirmed unaffected (outcome S).
- [ ] The banner removed, the file renamed `docs/v4_4_preregistration.md`, and "Approved by the user on <date>" as its first line.
