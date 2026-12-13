# v4.4 pre-registration: place v2, unload v2 and the chain

> **CANDIDATE for the user's approval as the v4.4 pre-registration; nothing may run against it until the user approves it and a GO marker names this commit.** No set is drawn, no seed used, nothing trained or evaluated for it.

*From [v4_x_learned_unload_proposal.md](v4_x_learned_unload_proposal.md) §4 (`9394b30`), the user's decisions of 2026-12-12, a review, and readings R1 and R2 (`docs/future_place_tolerance.md` §5, `future-place-tolerance` `9f79be6`). It changes no v4.2 or v4.3 doc, set, config or lock. Rationale: the appendix.*

## 0. Rules (v4.2's)

- New skill versions (`cell_place_v2`, `cell_unload_v2`), not v4.2 rounds; the v4.2 `place` lock (`dbf9f6d`) stays untouched.
- Pure PPO; seeds 0, 1, 2 per skill, each judged on its own; all-or-none locks; the last round's final checkpoint (`final_model.zip`, `final_vecnormalize.pkl`) binding; deterministic evaluation binding.
- At most 3 rounds per skill, one change per round, each round's configs committed before it trains. Pilots read training streams only, never a dev set. **A NO-GO pilot is not a round; at most one pilot per round** (decided by the user 2026-12-12).
- Exact McNemar on discordant pairs (more failures with p < 0.05 fails); Wilson 95 %; paired bootstraps (10,000 resamples, fixed seed); no IQM.
- The same budget and the 50 N damage limit judge policy and script alike. Sets drawn with digests before the skill they measure trains; final sets run once.
- **Crashed jobs:** a crashed training run is rerun from scratch with the same seed and config, logged in its round's doc; a crashed evaluation job only is rerun alone. Nothing is rerun because of its result.

## 1. The design, after the readings

- **R1** ((e1) priced offline): the band |x_b| > 2 or z_b < −2.2 mm triggers 48/100 (probe A) and 23/30 (B); at an estimated 10 s re-grip, +3.3 and +5.5 s per module slower. A weak fallback.
- **R2** (the locked place with a z clamp; places of 78 paired `place_dev_v1` episodes, bias corrected; centred 77 / 78 / 78):

| u_z (mm) | Seed 0: N / Zc / Zo | Seed 1: N / Zc / Zo | Seed 2: N / Zc / Zo |
|---|---|---|---|
| −2 | 14 / 70 / 70 | 22 / 73 / 68 | 76 / 78 / 78 |
| −4 | 0 / 68 / 68 | 1 / 76 / 68 | 47 / 45 / 78 |
| −6 | 0 / 53 / 52 | 1 / 71 / 63 | 31 / 44 / 75 |

N: no z clamp; Zc: z clipped for the input and the release interlock; Zo: for the input only.

**The design** (decided by the user 2026-12-12: design (ii)): **design (a), with an input-only (Zo-style) z clamp built into place v2**, part of round 1's single coupled change, its range from the pool. **The locked v4.2 place + a z input-only clamp, x as v4.2** (its clip, −0.114 to +0.135 mm, unchanged; z clipped for the input only to its pool's −2.199 to −0.283 mm; decided by the user 2026-12-12) runs as a no-training **baseline arm** in the chain (§5), never reported as the learned result.

## 2. The input model C2 and the replay correction

**C2** (every replay and chained run): the place is told the cell's recorded grip belief (`grip_belief_mm`), clipped to place v2's own pool range (`place_clamp_range`, read from the pool), axis by axis (decided by the user 2026-12-12: x keeps v4.2's clip unchanged, only z is input-only):
- **x, along the pads:** clipped exactly as v4.2 clips it (`PolicyPlace.begin` clips the belief handed to the place env, so the observation and the interlock both see it), with place v2's pool range in place of v4.2's −0.114 to +0.135 mm.
- **z, along the fingers:** clipped inside place v2's observation only, in training and evaluation alike; **the release interlock reads the unclipped z.** The script gets the same belief unclipped. Cb, C, E and I are run and reported; only C2 decides. The z observation/interlock split is a `src` change, tested before the pilot.

**The bias correction:** `moved_handoff` leaves the module about +0.8 mm along x from where it is put; from v4.4 it puts it at u − 0.8 mm, R2's method (realized x median −0.03 to −0.04 mm at x 0). A unit test, then **the bias check**, binding before any replay, top-up or grid hand-off:
- cells x −5, 0, +5 mm (z 0); z −4 mm (x 0); x −5 / z −4 and x +5 / z −4; 20 training-stream episodes each (reset seeds 780000-780199);
- on each axis of each cell: the median realized offset within **±0.3 mm** of the target, and p10 and p90 within **±0.75 mm**;
- if it fails: nothing that uses `moved_handoff` runs; the correction is fixed and rechecked on fresh seeds from the same sub-range (tooling, not a round); if it cannot be met, the spread goes to the user before anything is drawn.
- Every table states realized offsets, by sign.

## 3. Place v2 (first)

**Configs** (templates and the guarded launcher on `v44-place-v2-code` `50d0f8d`):
- `configs/cell_place_v2.yaml` = `cell_place_r2.yaml` with one coupled change: the pool, the C2 input range read from it, and the input-only clamp.
- `configs/cell_place_v2_ppo.yaml` = `cell_place_ppo_r2.yaml`, and the pilot's config = `cell_place_ppo_r2_pilot.yaml`, each with only the env path changed and the pilot at 1M steps. Tests: every other field equal to round 2's.

**The pool** `data/handoff/cell_place_v2_handoffs_train_v1.json` (decided by the user 2026-12-12):
- **1,200 hand-offs**, about 50/50: the scripted half v4.2's 600 training hand-offs (`cell_place_handoffs_train_v2.json`), the off-centre half 600 new; a test refuses v4.2's file as the whole pool.
- Realized ranges **−7 to +22 mm** along the fingers, **±5 mm** along the pads.
- Off-centre hand-offs from round 2's three unload seeds and pilots 1 and 2, rolled out on fresh training streams, the builder seeded at **790000**, each source on its own named spawn key, each run named with its sha256.
- **About 150 top-ups** below −2 mm along the fingers, spread over −2 to −7 mm, drawn jointly with x through the corrected `moved_handoff`.
- Digest committed before the pilot.

**Pilot** (seed 0, `cell_place_v2_r1_pilot_seed0`, **1M steps**, validations every 50k, training stream only). GO if:
1. round 2's pilot gate (`v4_2_place_r2.md` §3): the trays by about 300k; the bin at least 14 of 15 (of 19) at each validation from 600k; flipped bin at least 23/24 on the final checkpoint;
2. at least **95/100 placed at z −4 mm** realized (downward), corrected x at 0, reset seeds 782000-782099, deterministic.

Reported, not gating (decided by the user 2026-12-12): the corner x −4 / z −3 mm, 50 episodes (782100-782149); the locked place under Zo on item 2's 100 episodes.

**Step count:** the seeds train the pilot's length (1M); a longer run is a later round's one change.

**Seeds:** `cell_place_v2_r1_seed{0,1,2}`, 1M steps each.

**Targets** (each seed, paired episode by episode):

| # | Set | Bar |
|---|---|---|
| PV1 | `place_final_v2` (624, scripted hand-offs) | at most **5 failures**, not significantly more than the script's (McNemar); **and** at most **the v4.2 place's same-seed failures on the same set + 3** (approved by the user 2026-12-12; the proposal's +2) |
| PV2 | `place_offcentre_final_v1` (624) | at most **5 failures**, not significantly more than the script told the same belief |
| Time | `place_final_v2` | paired median time against **the v4.2 place's same seed** at most **+0.2 s** on the point estimate; its 95 % CI reported, not gated |
| PV3 | `place_final_v2` | paired median time against the script: reported, no bar |

The v4.2 locked place runs on `place_dev_v2` and `place_final_v2` as the comparator, its rows committed. P3 (tray-force p90) reported, no bar. **PV2 is in distribution** (pilot 2's hand-offs feed both the pool and the off-centre sets, on disjoint streams; the grid stays inside the pool's range): **the chain is the generalisation test.**

**Lock rule (place v2 locks first):** all three `@final` or none, if every seed meets, on `place_dev_v2` (312) and `place_offcentre_dev_v1` (312), PV1, PV2 and the time bar with dev bars **at most 3 failures in 312** and at most **the v4.2 place's same-seed dev failures + 2** (approved by the user 2026-12-12; the proposal gave no dev bars). The lock commit names each checkpoint (run, sha256 prefixes of model and normalization, `env_config.yaml` hash, training commit). Its one-shots wait for §5.

**Later rounds:** round 2's candidate change is **the release interlock (e2)** (decided by the user 2026-12-12); round 3's change is committed before it trains.

## 4. Unload v2 (second)

**Configs:** `configs/cell_unload_v2.yaml` = `cell_unload_r3b2.yaml`, `configs/cell_unload_v2_ppo.yaml` = `cell_unload_ppo_r3b2.yaml` (from `v42-unload-r2`), byte-identical but for the env path, sha256 recorded: 4M steps, the rate decayed from 1e-4 to 0, 4 envs, B2's training-only centring cost. Trained from scratch.

**Pilot (disclosed post hoc):** pilot 2 (`cell_unload_r3b2_pilot_seed0`) is round 1's pilot; its gate, round 3's items 1-4 (validation ≥ 58/60 at 3.9M and 4M, none over 50 N; probe B ≥ 29/30; no spike over 50 N; probe A ≥ 99/100 and ≤ −0.5 s, CI below 0), written after its reading, was met. It decides only GO to the seeds; no claim is made from it; its checkpoint is not reused.

**Seeds:** `cell_unload_v2_r1_seed{0,1,2}`; they may train beside place v2 (two at once at most) but cannot lock before it.

**U1** (every failure kind and the 15 s budget counted): at least 297/300 out and held on `unload_final_v2`, not significantly worse than the script (`ScriptedUnloadPolicy`, `fast_scripts`). U2, U3 recorded, no bar.

**Lock rule:** all three `@final` or none, only if:
- **(a)** every seed meets U1 on `unload_dev_v2`: at most 2 failures in 200, McNemar; and
- **(b)** the corrected replay of the seed's successful dev rows through **place v2's same seed**, under C2, on all 312 of `place_dev_v2`, does not fire. **T1:** a net loss of at least **4 of 312** against place v2 on the set as it is. **T2:** exact McNemar p < 0.05 against the script, counted only where the set as it is is not already significant (`docs/v4_2_cell.md` §10.3). `check --n 40` must reproduce the committed rows first.

**Round 2:** the narrower grip window (today −5 to +20 mm along the fingers), aimed along the pads at the camera estimate, its values set only if round 1 fails, from round 1's dev rows (decided by the user 2026-12-12); its pilot gate written before it runs; probes on 783000+.
**Round 3:** only after place v2 locks and with the user's approval: a training reward from place v2's critic at the hand-off. Physics replays and chained runs judge it, never the critic. No T-STAR discriminator.

## 5. The chained evaluation (primary endpoint)

After both locks, once each, in order: `unload_final_v2` (then `unload_stretch_v2`); `place_final_v2` and `place_offcentre_final_v1` with the script and the v4.2 place (then `place_stretch_v2`); then `chain_final_v1`.

**The chain:** unload v2 seed s, then the **same scripted presentation in both arms**, then place v2 seed s, in one episode, under C2; paired with the scripted chain (the compliant pull, the presentation, the speed-matched place) on the same episodes.
- **Time:** from the unload's start to the hand coming up after the place.
- **Success:** U1's failure kinds, then the presentation's capture rule, then the place's rule, each within its own budget; failures attributed by stage.

**The bar, per seed: at most 6 failures in 600** (approved by the user 2026-12-12; the proposal's 297/300). It is a **floor** (at 594/600 the Wilson lower bound is 97.8 %), not a comparison: McNemar against the scripted chain is reported, not deciding, and no "as reliable as the scripted chain" claim is made.
- **Win:** paired median chain time at least **0.5 s** shorter, its 95 % bootstrap CI below 0.
- **Verdict:** **win** (the floor, U1, PV1, PV2 and the time bar hold, plus the win), **tie** (all hold, no win), **miss** (any fails). Every seed reported.
- If place v2 is locked but misses a one-shot, the chain still runs and is reported; the verdict is a miss.
- **Baseline arm:** unload v2 seed s, the same presentation, and the locked v4.2 place seed s with the z input-only clamp and x as v4.2 (§1), on the same 600 episodes; reported, no bar, never the learned result.
- Signed offsets at the hand-off: secondary, by sign.

The v4.4 cell (16 cells, C1-C5 as v4.2's) gets its own lock rule later (proposal §5).

## 6. Sets and seeds

| Set | Episodes | Set seed | Source |
|---|---|---|---|
| `unload_dev_v2` | 200 | 20261290 | `unload_*_v1`'s approved distribution (2026-12-01) |
| `unload_final_v2` | 300 | 20261291 | the same |
| `unload_stretch_v2` | 300 | 20261292 | the stretch camera on module and nest |
| `place_dev_v2` | 312 | 20261293 | new scripted hand-off stream |
| `place_final_v2` | 624 | 20261294 | new scripted hand-off stream |
| `place_stretch_v2` | 312 | 20261295 | `place_stretch_v1`'s changes |
| `place_offcentre_dev_v1` | 312 | 20261296 | three quarters pilot 2's policy on a stream disjoint from the pool's; one quarter a grid of realized z −6, −4, −2, 0, +8 × x −4, 0, +4 mm (bias corrected), inside the pool's range |
| `place_offcentre_final_v1` | 624 | 20261297 | the same, disjoint from dev |
| `chain_final_v1` | 600 | 20261298 | unload and place episodes drawn together |
| (reserve) | | 20261299 | unused |

- Order as drafted (decided by the user 2026-12-12). Each set's streams (episodes, hand-offs, noise) come from **named spawn keys** under its set seed; a test checks that no two streams of any set, the pool or a probe collide.
- **Reset-seed sub-ranges:** bias check 780000-780199; 781000-781999 reserved (R1 used none); place v2 pilot 782000-782149; unload round-2 pilot 783000+; pool 790000+. (760000+ is `ur2_diag.py`'s; 700000+, 730000+, 740000+ were v4.2's.)
- **v4.4 cell shifts:** final 4001-4006; development 200-219 (not v4.2's 2001-2006 or 4-99, nor v4.3's 3001-3006 or 100-119).
- Grepped unused on all 63 local branches (2026-12-12); rechecked when drawn.

## 7. Stopping rules and fallbacks

- **The bias check fails:** nothing that uses `moved_handoff` runs (§2).
- **Place v2 fails its three rounds:** stop; the unload stays scripted; place v2 is reported as a miss. Named fallbacks, each needing its own pre-registration: **(d) first**, a scripted precisor nest between unload and place, its time counted against the learned cell, never called all-learned; **(e1) second**, a conditional scripted re-grip, its band fixed on other data than judges it.
- **Unload v2 fails its three rounds:** the unload stays scripted; place v2's one-shots still run; no learned chain runs and the primary endpoint is reported as a miss; optionally a descriptive chain of the scripted unload and place v2 on `chain_final_v1`, no bar.
- **No round 4**; a miss on a one-shot is a miss, not a reason to retrain.

## 8. Reported regardless of outcome

R1 and R2; the bias check; every pilot's reading (pilot 2 marked post hoc) and every NO-GO's diagnosis; every seed's dev read per round with failure kinds; the v4.2 comparator's rows; realized offsets on both axes, by sign; every replay under C2, Cb, C, E and I with the script's own net loss and success by offset band; the chain's failures by stage and the scripted chain's; McNemar on the chain; the baseline arm; the pilot's corner and the locked place under Zo; PV3, U2, U3, P3; time and force p90 and max; the stretch sets; misses and ties.

## 9. Feasibility (process-hours)

| Step | Process-hours |
|---|---|
| Place v2 round (pilot and three seeds) | about 22-23 |
| Unload v2 round 1 (three seeds) | 16.5-21 |
| Unload v2 rounds 2 and 3 | 22-28 each |
| Replays per unload round | 11-15 |
| Baseline arm | about 2-3 |
| **Best / worst case** | **about 60 / about 205** |

At most two processes at once, budgeted at **3.5 GB each plus 3 GB free** (decided by the user 2026-12-12; v4.2's place runs measured 2.8-3.5 GB), the machine's cap, shared with v4.3: the worst case is about 4.5 days of compute, about 3-4 weeks with review gates.

## 10. What changes from v4.2

- **Targets §5 amended:** a learned unload's hand-offs were "measured in the cell ..., not retrained for"; in v4.4 the place is retrained for them.
- C2 clips x as v4.2 did but to place v2's pool range, and adds an input-only z clamp; the chain, judged as a floor, is the primary endpoint and the skills' bars are guards; PV1 adds a no-loss margin against the v4.2 place; the replay is bias-corrected; fresh sets and seeds; pilot 2 is a disclosed post-hoc pilot.

## 11. Before approval

- [ ] The user approves this text; "Approved by the user on <date>" becomes its first line and the CANDIDATE banner is removed.
- [ ] B2's configs brought onto the v4.4 branch, sha256 matching `v42-unload-r2`.
- [ ] Every seed regrepped as unused at the drawing commit.
- [ ] v4.3 confirmed unaffected (outcome S).

## Appendix: rationale and history

- **(ii):** the low-z cliff is mostly input (Zo lifts seeds 0-1 from 0-22 to 68-70 of 78), but the clamp alone leaves them about 10 % below centred; training on low z with the clamp should close it. The interlock stays unclipped: Zc cost seed 2 33 of 78 at −4 mm ("not seated").
- **600 / ≤ 6:** the scripted chain fails about never, so McNemar cannot decide; ≤ 3 of 300 passes a true 1 % failure rate 65 % of the time, ≤ 6 of 600 about 5 % at 2 % and 97 % at 0.5 %.
- **+3 in 624, ≤ 3 / +2 in 312:** tighter margins fail a seed as good as v4.2 12-27 % of the time.
- **95/100 at −4 mm:** the clamp alone gives 68, 68, 78 of 78.
- **(d) before (e1):** (e1) breaks even only near a 3 s re-grip, which needs a datum anyway.
- **History:** `ad1b969`, review `efb84cc`, approvals `7c9c485`, launcher gaps `ba5301a`, readings `2b5566e`.
