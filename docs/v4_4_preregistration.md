# v4.4 pre-registration: place v2, unload v2 and the chain

> **CANDIDATE for the user's approval as the v4.4 pre-registration; nothing may run against it until the user approves it and a GO marker names the approval commit.** No set is drawn, no seed used, nothing trained or evaluated for it. Its four markers for the user (FOR THE USER, in double square brackets) were answered by the user on 2026-12-18 and removed (§12); the launcher refuses the text while any marker is left.

*From [v4_x_learned_unload_proposal.md](v4_x_learned_unload_proposal.md) §4 (`9394b30`), the user's decisions of 2026-12-12, a review, readings R1 and R2 (`docs/future_place_tolerance.md` §5, `future-place-tolerance` `9f79be6`), an independent review of `07e43fe` (2026-12-18; what it changed: §12), and the user's decisions on its markers (2026-12-18, §12). It changes no v4.2 or v4.3 doc, set, config or lock. Rationale: the appendix.*

## 0. Rules (v4.2's)

- New skill versions (`cell_place_v2`, `cell_unload_v2`), not v4.2 rounds; the v4.2 `place` lock (`dbf9f6d`) stays untouched.
- Pure PPO; seeds 0, 1, 2 per skill, each judged on its own; all-or-none locks; the last round's final checkpoint (`final_model.zip`, `final_vecnormalize.pkl`) binding; deterministic evaluation binding.
- At most 3 rounds per skill, one change per round, each round's configs committed before it trains. Pilots read training streams only, never a dev set. **One pilot per round. A NO-GO pilot ends its round: no seed of that round trains, the round counts as one of the three, and the next round's one change gets its own single pilot**: at most 3 pilots and 3 seeded rounds per skill, as §9 prices; place v2's round 2 change stays the pre-named interlock (e2) (decided by the user 2026-12-18, option (a): a NO-GO pilot uses up one of the three rounds; this settles the user's rule of 2026-12-12, "a NO-GO pilot is not a round; at most one pilot per round", in favour of the draft's own clause "a second NO-GO idea needs a new round's change"; §12).
- Exact McNemar on discordant pairs (more failures with p < 0.05 fails); Wilson 95 %; no IQM.
- **Paired times:** every paired median time (the time bar, PV3, the chain's win) is taken over the episodes both actors succeed on, as `scripts/place_v42_report.py`; its 95 % CI is a paired bootstrap of 10,000 resamples with `numpy.random.default_rng(20261204)`, that script's (a resampling seed, not an episode stream).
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

*Noted 2026-12-18:* the proposal's answer of 2026-12-12 (§7 there) gives place v2 "the unclamped belief with the wider pool ranges". Design (ii), decided the same day after R2, supersedes it: place v2 is told C2's belief (§2).

## 2. The input model C2 and the replay correction

**C2** (every replay and chained run): the place is told the cell's recorded grip belief (`grip_belief_mm`), clipped to place v2's own pool range (`place_clamp_range`, read from the pool), axis by axis (decided by the user 2026-12-12: x keeps v4.2's clip unchanged, only z is input-only):
- **x, along the pads:** clipped exactly as v4.2 clips it (`PolicyPlace.begin` clips the belief handed to the place env, so the observation and the interlock both see it), with place v2's pool range in place of v4.2's −0.114 to +0.135 mm.
- **z, along the fingers:** clipped inside place v2's observation only, in training and evaluation alike; **the release interlock reads the unclipped z.** The script gets the same belief unclipped. Cb, C, E and I are run and reported; only C2 decides. The z observation/interlock split is a `src` change, tested before the pilot.
- **Which belief, by hand-off:** a rolled-out hand-off (the off-centre sets' three policy quarters, every replay of an unload's rows) carries the cell's `grip_belief_mm` recorded with it (`cell_unload`'s outcome), and C2 clips that. A moved hand-off (`moved_handoff`: the pilot's item 2 and corner, the off-centre sets' grid quarter) has none: the place is told the intended place (model I's belief, the set's belief plus u), then C2's clamp, as R2 did; the script is told it unclipped.

**The bias correction:** `moved_handoff` leaves the module about +0.8 mm along x from where it is put; from v4.4 it puts it at u − 0.8 mm, R2's method (realized x median −0.03 to −0.04 mm at x 0). A unit test, then **the bias check** (`probes/replay_bias_check.py`), binding before any replay, top-up or grid hand-off:
- cells x −5, 0, +5 mm (z 0); z −4 mm (x 0); x −5 / z −4 and x +5 / z −4; the same 20 training-stream episodes in every cell and in both envs (the place's env and the script's replay env); the first check on reset seeds 780000-780019, each recheck on the next unused 20 (at most 9 rechecks, all within 780000-780199);
- on each axis of each cell, **in both envs**: the median realized offset within **±0.3 mm** of the target, and p10 and p90 within **±0.75 mm**;
- if it fails: nothing that uses `moved_handoff` runs; the correction is fixed and rechecked on the next unused 20 (tooling, not a round); if it cannot be met within 780000-780199, the spread goes to the user before anything is drawn.
- Every table states realized offsets, by sign.

## 3. Place v2 (first)

**Configs** (templates and the guarded launcher on `v44-place-v2-code` `199393b`: the Zo input clamp and its env switch `obs_z_clamp_pool` in the env template (`148af46`, `a96ae89`), and the launcher's refusal of a CANDIDATE text (`199393b`); `docs/v4_4_code_notes.md` there). **Place v2 trains from scratch** (no v4.2 weights).
- `configs/cell_place_v2.yaml` = `cell_place_r2.yaml` with one coupled change: the pool, the C2 input range read from it, and the input-only clamp.
- `configs/cell_place_v2_ppo.yaml` = `cell_place_ppo_r2.yaml`, and the pilot's config = `cell_place_ppo_r2_pilot.yaml`, each with only the env path changed and the pilot at 1M steps. Tests: every other field equal to round 2's.

**The pool** `data/handoff/cell_place_v2_handoffs_train_v1.json` (decided by the user 2026-12-12; counts made exact 2026-12-18):
- **1,200 hand-offs**, about 50/50 as decided, made exact: **600 scripted and 600 off-centre** (share 0.5). The scripted 600 are v4.2's 600 training hand-offs (`cell_place_handoffs_train_v2.json`); the off-centre 600 are **450 rolled out and 150 top-ups**. A test refuses v4.2's file as the whole pool.
- **Bounds, a filter:** realized **−7 to +22 mm** along the fingers and **±5 mm** along the pads. An off-centre hand-off realized outside them is dropped and the next on its stream taken, so the pool's ranges lie within them (the Zo range is then the pool's own belief-z min/max, §2).
- The 450 rolled out: 90 from each of round 2's three unload seeds and pilots 1 and 2, on fresh training streams; the builder seeded at **790000**, its streams within 790000-799999, each source on its own named spawn key, each run named with its sha256.
- **About 150 top-ups** below −2 mm along the fingers, as decided, made exact: 150, spread over −2 to −7 mm, drawn jointly with x through the corrected `moved_handoff`.
- Digest committed before the pilot.

**Pilot** (seed 0, `cell_place_v2_r1_pilot_seed0`, **1M steps**, training stream only; validations every 50k on the pilot config's 60 fixed training-stream episodes, `eval_seed` 100000 as round 2's). Its targets are drawn before its hand-offs, so the 60 should hold round 2's split (bin 19, pass tray 30, rework tray 11); the reading states the split from the first validation. GO if:
1. round 2's pilot gate (`v4_2_place_r2.md` §3), each count explicit:
   - **the trays:** at most 1 failure among the validation's tray episodes (pass and rework together, 41 in round 2's) at some validation **at or before 500k**, and at most 1 at every validation from 600k (the trays kept) (decided by the user 2026-12-18: the trays reached by 500k; round 2's "the trays by about 300k", from round 1's pilot 4, was not met literally by round 2's own GO pilot (trays 1/41 at 300k, 24/41 at 400k, 41/41 at 500k) nor by its seed 0 (1/41 at 300k, 41/41 at 500k), and 500k is the earliest bound round 2's pilot and all three seeds met);
   - **the bin:** at least **14 of the validation's 19 bin episodes** placed at every validation from 600k (600k to 1M, 9 validations); if the split holds another bin count, at most 5 bin failures. (Round 1's "14 of about 15, here of 19" was read as 14 of 19: pilot 3's 16/19 met it, `v4_2_place_r1.md` §8.)
   - **the flipped bin:** at least **23/24** on the final (1M) checkpoint, deterministic: 24 flipped bin episodes (`--where fail_bin --flipped yes`), **reset seeds 782150-782173**, one per episode;
2. at least **95/100 placed at z −4 mm** realized (downward), corrected x at 0, reset seeds 782000-782099, deterministic, told model I's belief under C2 (§2).

Reported, not gating (decided by the user 2026-12-12): the corner x −4 / z −3 mm, 50 episodes (782100-782149); the locked place under Zo on item 2's 100 episodes; as round 2's, the same 24 flipped seeds stochastic, the other bin on the same 24 seeds (`--flipped no`), and 100 fresh episodes deterministic (reset seeds 782200-782299).

**Step count:** the seeds train the pilot's length (1M); a longer run is a later round's one change.

**Seeds:** `cell_place_v2_r1_seed{0,1,2}`, 1M steps each.

**Targets** (each seed, paired episode by episode):

| # | Set | Bar |
|---|---|---|
| PV1 | `place_final_v2` (624, scripted hand-offs) | at most **5 failures**, not significantly more than the script's (McNemar); **and** at most **the v4.2 place's same-seed failures on the same set + 3** (approved by the user 2026-12-12; the proposal's +2) |
| PV2 | `place_offcentre_final_v1` (624) | at most **5 failures**, not significantly more than the script told the same belief (§2) |
| Time | `place_final_v2` | paired median time against **the v4.2 place's same seed** at most **+0.2 s** on the point estimate; its 95 % CI reported, not gated |
| PV3 | `place_final_v2` | paired median time against the script: reported, no bar |

The v4.2 locked place is the comparator: it runs on `place_dev_v2` for the lock, and on `place_final_v2` only inside §5's one-shot (where it also runs on `place_offcentre_final_v1`, reported, no bar); its rows committed. It is not run on `place_offcentre_dev_v1`. P3 (tray-force p90) reported, no bar. **PV2 is in distribution** (pilot 2's hand-offs feed both the pool and the off-centre sets, on disjoint streams; the grid stays inside the pool's range): **the chain is the generalisation test.**

**Lock rule (place v2 locks first):** all three `@final` or none, if every seed meets, on its dev sets (dev bars approved by the user 2026-12-12; the proposal gave none):
- `place_dev_v2` (312): at most **3 failures**, not significantly more than the script's (McNemar), at most **the v4.2 place's same-seed dev failures + 2**, and the time bar (against the v4.2 place's same seed, at most +0.2 s);
- `place_offcentre_dev_v1` (312): at most **3 failures**, not significantly more than the script told the same belief (McNemar).

The lock commit names each checkpoint (run, sha256 prefixes of model and normalization, `env_config.yaml` hash, training commit). Its one-shots wait for §5.

**Later rounds:** round 2's candidate change is **the release interlock (e2)** (decided by the user 2026-12-12); round 3's change is committed before it trains. A later round's pilot takes fresh reset seeds from 782400-782999, committed with its configs.

## 4. Unload v2 (second)

**Configs:** `configs/cell_unload_v2.yaml` = `cell_unload_r3b2.yaml`, `configs/cell_unload_v2_ppo.yaml` = `cell_unload_ppo_r3b2.yaml` (from `v42-unload-r2`), byte-identical but for the env path, sha256 recorded: 4M steps, the rate decayed from 1e-4 to 0, 4 envs, B2's training-only centring cost. Trained from scratch.

**Pilot (disclosed post hoc):** pilot 2 (`cell_unload_r3b2_pilot_seed0`) is round 1's pilot; its gate, round 3's items 1-4 (validation ≥ 58/60 at 3.9M and 4M, none over 50 N; probe B ≥ 29/30; no spike over 50 N; probe A ≥ 99/100 and ≤ −0.5 s, CI below 0), written after its reading, was met. It decides only GO to the seeds; no claim is made from it; its checkpoint is not used to initialise any unload v2 seed (it does roll out hand-offs for the pool and the off-centre sets, §3 and §6; the user's words of 2026-12-12 were "its checkpoint is not reused").

**Seeds:** `cell_unload_v2_r1_seed{0,1,2}`; they may train beside place v2 (two at once at most) but cannot lock before it.

**U1** (every failure kind and the 15 s budget counted): at least 297/300 out and held on `unload_final_v2`, not significantly worse than the script (`ScriptedUnloadPolicy`, `fast_scripts`). U2, U3 recorded, no bar.

**Lock rule:** all three `@final` or none, only if:
- **(a)** every seed meets U1 on `unload_dev_v2`: at most 2 failures in 200, McNemar; and
- **(b)** the corrected replay of the seed's successful dev rows through **place v2's same seed**, under C2, on all 312 of `place_dev_v2`, does not fire. **T1:** a net loss of at least **4 of 312** against place v2 on the set as it is. **T2:** exact McNemar p < 0.05 against the script, counted only where the set as it is is not already significant (`docs/v4_2_cell.md` §10.3). `check --n 40` must reproduce the committed rows first.

**Round 2:** the narrower grip window (today −5 to +20 mm along the fingers), aimed along the pads at the camera estimate, its values set only if round 1 fails, from round 1's dev rows (decided by the user 2026-12-12); its pilot gate written before it runs; probes on 783000-789999. Disclosed: its window is tuned on `unload_dev_v2`, the set whose rows then judge it at the lock; `unload_final_v2` and the chain are untouched by the tuning.
**Round 3:** only after place v2 locks and with the user's approval: a training reward from place v2's critic at the hand-off. Physics replays and chained runs judge it, never the critic. No T-STAR discriminator.

## 5. The chained evaluation (primary endpoint)

After both locks, once each, in order: `unload_final_v2` (then `unload_stretch_v2`); `place_final_v2` and `place_offcentre_final_v1` with the script and the v4.2 place (then `place_stretch_v2`); then `chain_final_v1`.

**The chain:** unload v2 seed s, then the **same scripted presentation in both arms**, then place v2 seed s, in one episode, under C2; paired with the scripted chain (the compliant pull, the presentation, the speed-matched place) on the same episodes.
- **Time:** from the unload's start to the hand coming up after the place.
- **Success:** U1's failure kinds, then the presentation's capture rule, then the place's rule, each within its own budget; failures attributed by stage.

**The bar, per seed: at most 15 failures in 1,200** (decided by the user 2026-12-18, replacing the at most 6 in 600 approved 2026-12-12; the proposal's 297/300). It is a **floor** (at 1,185/1,200 the Wilson lower bound is 97.95 %, against 97.84 % at 594/600), not a comparison: McNemar against the scripted chain is reported, not deciding, and no "as reliable as the scripted chain" claim is made. Its power, disclosed (exact binomial; the appendix): at a true chain failure rate of 1 % a seed passes 84.6 % of the time and all three seeds 60.4 %; at 0.75 %, 97.8 % and 93.7 %; at 0.5 %, 99.95 % and 99.85 %. It also passes a true 1.25 % rate 56.8 % of the time (all three 18.3 %; ≤ 6/600 would have passed it 37.7 %).
- **Win:** paired median chain time at least **0.5 s** shorter, its 95 % bootstrap CI below 0 (§0's paired times).
- **Verdict:** **win** (the floor, U1, PV1, PV2 and the time bar hold, plus the win), **tie** (all hold, no win), **miss** (any fails). Every seed reported. **There is no pooled verdict:** each seed's verdict stands alone, and the three are reported as k/3 win, tie and miss. **The headline:** "the learned chain works" is written only if all three seeds at least tie (win or tie); otherwise the k/3 counts are reported without that sentence (decided by the user 2026-12-18; as v4.2's all-or-none locks). Under ≤ 15/1,200 a chain with a true 1 % failure rate earns the headline 60.4 % of the time.
- If both skills are locked, the chain runs and is reported even when a one-shot (U1, PV1, PV2 or the time bar) misses; that seed's verdict is a miss.
- **Baseline arm:** unload v2 seed s, the same presentation, and the locked v4.2 place seed s with the z input-only clamp and x as v4.2 (§1), on the same 1,200 episodes; reported, no bar, never the learned result.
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
| `place_offcentre_dev_v1` | 312 | 20261296 | three quarters (234) pilot 2's policy on a stream disjoint from the pool's, each with its recorded belief; one quarter (78) a grid of realized z −6, −4, −2, 0, +8 × x −4, 0, +4 mm (bias corrected), inside the pool's range, told model I's belief (§2); grid episode i goes to cell i mod 15 in that order (z first, then x), so 3 cells hold 6 episodes and 12 hold 5 |
| `place_offcentre_final_v1` | 624 | 20261297 | the same, disjoint from dev: 468 and 156; 6 grid cells hold 11 episodes and 9 hold 10 |
| `chain_final_v1` | 1,200 | 20261298 | unload and place episodes drawn together: episodes i = 0-1199 on its named spawn keys, the same 1,200 for every seed, the scripted chain and the baseline arm (1,200 decided by the user 2026-12-18; was 600; set seed unchanged; no reset-seed sub-range) |
| (reserve) | | 20261299 | unused |

- Order as drafted (decided by the user 2026-12-12). Each set's streams (episodes, hand-offs, noise) come from **named spawn keys** under its set seed; a test checks that no two streams of any set, the pool or a probe collide.
- **Reset-seed sub-ranges:** bias check 780000-780199 (20 a check, §2); 780200-780999 unassigned; 781000-781019 held for R1's re-grip timing (as `v44_seeds` names it; not used: R1 was priced offline), 781020-781999 unassigned; place v2 pilot 782000-782149 (item 2 782000-782099, the corner 782100-782149) and its round-2 probes 782150-782299 (the flipped and other bin 782150-782173, the 100 fresh 782200-782299; assigned 2026-12-18); later place v2 pilots 782400-782999 (§3); unload round-2 pilot and probes 783000-789999; pool 790000+ (790000-799999). (760000-769999 is `ur2_diag.py`'s; 700000-709999, 730000-739999 and 740000-749999 were v4.2's.) `polypanda.evaluation.v44_seeds` on `v44-place-v2-code` reserves all of 780000-799999 for v4.4 and refuses the earlier ranges.
- **v4.4 cell shifts:** final 4001-4006; development 200-219 (not v4.2's 2001-2006 or development seeds 1-99 (its fit takes 4-99), nor v4.3's 3001-3006 or 100-119).
- Grepped unused outside v4.4's own files on all 74 local branches (2026-12-18; 782150-782999 appears only as `v44_seeds`' bounds); rechecked when drawn.

## 7. Stopping rules and fallbacks

- **The bias check fails:** nothing that uses `moved_handoff` runs (§2).
- **Place v2 fails its three rounds** (a round fails at a NO-GO pilot, §0, or when its seeds miss the lock rule): stop; the unload stays scripted; place v2 is reported as a miss. Named fallbacks, each needing its own pre-registration: **(d) first**, a scripted precisor nest between unload and place, its time counted against the learned cell, never called all-learned; **(e1) second**, a conditional scripted re-grip, its band fixed on other data than judges it.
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
| Baseline arm (3 seeds × 1,200 chain episodes) | about 4-6 |
| The chain at 1,200 per seed: the extra 600 episodes for each of the 3 learned seeds and the scripted chain (2,400, at the baseline arm's rate) | about 3-4 |
| **Best / worst case** | **about 65-67 / about 210-212** |

At most two processes at once, budgeted at **3.5 GB each plus 3 GB free** (decided by the user 2026-12-12; v4.2's place runs measured 2.8-3.5 GB), the machine's cap, shared with v4.3: the worst case is about 4.5 days of compute, about 3-4 weeks with review gates. The chain at 1,200 per seed (2026-12-18) adds about 5-7 process-hours to both cases (4,200 chain episodes more: 600 for each of the 3 learned seeds, the scripted chain and the 3 baseline-arm seeds, at 2-3 h per 1,800).

## 10. What changes from v4.2

- **Targets §5 amended:** a learned unload's hand-offs were "measured in the cell ..., not retrained for"; in v4.4 the place is retrained for them.
- C2 clips x as v4.2 did but to place v2's pool range, and adds an input-only z clamp; the chain, judged as a floor, is the primary endpoint and the skills' bars are guards; PV1 adds a no-loss margin against the v4.2 place; the replay is bias-corrected; fresh sets and seeds; pilot 2 is a disclosed post-hoc pilot.

## 11. Before approval

- [x] Every marker for the user (FOR THE USER, in double square brackets) answered and removed (dated notes where the text changes): the user's decisions of 2026-12-18 (§12).
- [ ] The user approves this text; "Approved by the user on <date>" becomes its first line and the CANDIDATE banner is removed; the GO marker names that approval commit.
- [ ] The code (`v44-place-v2-code` `199393b`, or a later tip the user names) merged with this doc at the approval commit; its round sheet filled from §3 (pool 1,200, share 0.5, 150 top-ups, builder seed 790000, the corner not gating); the templates', `place_v2_round.py`'s, `v44_seeds.py`'s and the code notes' pointers to the DRAFT (`7c9c485`) re-pointed to this doc.
- [ ] B2's configs brought onto the v4.4 branch, sha256 matching `v42-unload-r2`.
- [ ] Every seed regrepped as unused at the drawing commit.
- [ ] v4.3 confirmed unaffected (v4.3's outcome S: the v4.2 unload stays scripted, so v4.3 trains 13 cells; `docs/v4_3_targets.md` decision 8 on `v43-train-ready`).

## 12. Revision of 2026-12-18 (an independent review of `07e43fe`)

No bar was made stricter or looser; every reading or choice that would change one is left to the user in a marker (§0, §3, §5).
- §3: the code is cited at `199393b` (it was `50d0f8d`, before the Zo clamp and the CANDIDATE refusal).
- §3, the pilot's item 1: the flipped-bin probe given reset seeds 782150-782173 (round 2's 730000+ are v4.2's, refused by `v44_seeds`); the bin count stated as 14 of 19, as v4.2 read it; the trays' timing a marker.
- §0: the user's rule of 2026-12-12 on NO-GO pilots contradicted itself; written as the reading recommended, with a marker.
- Made explicit, unchanged in strictness: paired times and the bootstrap seed (§0); the belief each hand-off is told (§2); the bias check's seeds and both envs (§2); the pool's counts and its range as a filter (§3); the dev bars by set (§3); where the v4.2 comparator runs (§3); pilot 2's checkpoint (§4); no pooled verdict, and the chain after a one-shot miss (§5); the grid's allocation, the seed ranges written in full, R1's 781000-781019 held but unused, the v4.2 development seeds 1-99 (§6); place v2 from scratch; unload round 2's tuning on its judging dev set disclosed (§4); outcome S cited (§11); design (ii) superseding the proposal's "unclamped belief" (§1); the chain's power (appendix).

**Decided by the user, 2026-12-18** (the four markers above, each replaced by the decided text and removed):
- §0: a NO-GO pilot ends its round and uses up one of the three (option (a)); place v2's round 2 change stays the interlock (e2).
- §3, the pilot's tray gate: the trays reached at or before 500k (option (ii)), and kept from 600k.
- §5, the chain's bar: at most 15 failures in 1,200 per seed (option (ii)), replacing ≤ 6 of 600; consistently, `chain_final_v1` is 1,200 episodes (i = 0-1199, set seed 20261298 unchanged, §6), the baseline arm runs on the same 1,200 (§5), the Wilson bound (97.95 %) and the power (exact binomial: 84.6 % a seed and 60.4 % all three at a 1 % failure rate) are restated (§5, appendix), and §9 adds about 5-7 process-hours. No dev bar was scaled from the chain's (there is no chain dev set; the skills' dev bars are their own), so none changes. The code (`v44-place-v2-code` `199393b`) pins neither the chain's size nor a range for it: no change there.
- §5, the headline: "the learned chain works" only if all three seeds at least tie; otherwise k of 3 without the headline (option (i)).

## Appendix: rationale and history

- **(ii):** the low-z cliff is mostly input (Zo lifts seeds 0-1 from 0-22 to 68-70 of 78), but the clamp alone leaves them about 10 % below centred; training on low z with the clamp should close it. The interlock stays unclipped: Zc cost seed 2 33 of 78 at −4 mm ("not seated").
- **1,200 / ≤ 15** (decided by the user 2026-12-18; was 600 / ≤ 6, approved 2026-12-12): the scripted chain fails about never, so McNemar cannot decide; ≤ 3 of 300 passes a true 1 % failure rate 65 % of the time. **The chain compounds two learned skills:** at 0.5 % each it fails about 1 %, where a seed passed ≤ 6/600 61 % of the time and all three seeds 22 % (0.75 %: 83 % and 58 %). ≤ 15/1,200, the same floor (Wilson lower bound 97.95 % against 97.84 %), passes a seed at 1 % 84.6 % of the time and all three 60.4 %; at 0.75 %, 97.8 % and 93.7 %; at 1.25 %, 56.8 % and 18.3 %; at 2 %, 3.3 %. The components' own bars together allow about 1.8 %, where a seed passes about 9 % of the time (≤ 6/600: about 8 %). ≤ 12/1,200 (a tighter floor, 98.26 %) was not chosen: no gain at 1 % (58 % / 19 %).
- **+3 in 624, ≤ 3 / +2 in 312:** tighter margins fail a seed as good as v4.2 12-27 % of the time.
- **95/100 at −4 mm:** the clamp alone gives 68, 68, 78 of 78.
- **(d) before (e1):** (e1) breaks even only near a 3 s re-grip, which needs a datum anyway.
- **History:** `ad1b969`, review `efb84cc`, approvals `7c9c485`, launcher gaps `ba5301a`, readings `2b5566e`, candidate `20918fa`, `07e43fe`; review revision (§12).
