# v4.2 write-up audit: every number, recomputed

*Independent check, 2026-12-11, of the v4.2 numbers on branch `v42-figures` at `8b33d6e`: `README.md`, `docs/results.md` (section "v4.2: the test cell's remaining motion jobs", lines 523-684) and `docs/model_cards.md` (the v4.2 cards, lines 255-301). The write-up's own source comments were not trusted. Each number was traced to its primary source on the branch where it was committed, and recomputed from the raw per-episode rows where they exist. No training and no evaluation was run: only small scripts reading committed JSON, and `sha256sum` on the locked run files.*

## 1. Summary

| Class | Count | Of which |
|---|---|---|
| **MATCH** | **193** | results.md 95, README visible text 47, README draft comments 11, model_cards.md 40 |
| **ROUNDING** | **11** | results.md 6, README 3, model_cards.md 2 (rules in section 3) |
| **MISMATCH** | **0** | |
| **UNTRACEABLE** | **0** | (8 numbers trace only to a committed report doc, not to raw rows; they are listed in section 5) |
| **Overstatements and wording** | **7 flagged, 3 notes** | section 2 |

How items are counted: one item is one reported quantity on one line, with a per-seed triple ("620 / 619 / 623") counted once. Specification numbers (limits, config values, set sizes) are included when they appear in the v4.2 text.

**How it was checked.**
- **Report scripts reproduce exactly.** `scripts/place_v42_report.py` (v42-place-r2) and `scripts/pick_v42_report.py` (v42-pick-r2) were rerun on the committed rows. They reproduce `report_place_final_v1.json`, `report_place_stretch_v1.json`, `report_cell_pick_final_v1.json` and `report_cell_pick_stretch_v1.json` identically, including every bootstrap interval (fixed numpy seeds).
- **Independent recompute.** Separately, my own code recomputed from the rows (`rows`, `script_rerun_rows`): success counts, Wilson intervals, the discordant pairs and exact McNemar p, paired medians, p90 and median forces and their ratios, over-30/50 N counts, failure kinds, per-tester counts, the stretch set's per-quarter-turn counts (joined with `eval_sets/cell_pick_stretch_v1.json`), the place-gap counts per belief model, and the counts more than 3 mm off along the pads. All agree with the reports.
- **The place-gap replay's inputs are the committed unload rows.** The `unload_digest` recorded in each `policy_seed*_*.json` (v42-cell) equals the sha256 prefix of `results/v4/v42_unload_r2/dev_seed{0,1,2}.json` on v42-unload-r2 (`baef7c577e899214`, `25ccd938426ca3f4`, `e7da2775026a209c`).
- **sha256 prefixes.** All 18 (model, vecnormalize and env_config for the place and pick, 3 seeds each) equal the lock sections of `docs/v4_2_targets.md`, `configs/cell_locks.yaml` and the files in `runs/` today.

## 2. Mismatches, untraceables and overstatements

No MISMATCH and no UNTRACEABLE number was found. The flags are about wording.

| # | File:line (v42-figures 8b33d6e) | What the text says | What the sources show | Severity |
|---|---|---|---|---|
| O1 | docs/results.md:533 | "Every script was tuned to move as fast as the shared limits allow, so a time win cannot come from a slow script" | `docs/v4_2_fair_baselines.md` section 0 and 2: "each job's own slow phases were tuned by measurement"; the place's **set-down stays at phase 1's pace** (a fast set-down lost reliability, 298/300, and raised the force tail); the unload's pull is unchanged. `docs/v4_2_targets.md` 4.1 calls that slow descent "where the room is" for a learned place. Part of the place's ~1.5 s can come from a script phase kept slow on purpose. Suggested: "every script's moves take the fastest profile the shared limits allow; the phases that lost reliability when sped up (the place's set-down) keep their measured pace" | medium |
| O2 | docs/results.md:585 | "seed 1 worse (5, at the limit, against about 0.8). Both are within the spread one 624-episode draw allows." | Seed 1's development rate was 2 failures in 1560 episodes. With that rate, P(at least 5 failures in 624) = 0.0014, and Fisher's exact test of 2/1560 against 5/624 gives p = 0.023. So seed 1's final-set result is *not* within one draw's spread. Seed 0's is: P(at most 4 \| 24/1560) = 0.037, Fisher p = 0.14. The sentence is copied from the place one-shot record (`docs/v4_2_targets.md` 4.1, on v42-place-r2 and later). Suggested: "seed 0's is within it; seed 1's 5 is more than its development rate predicts (Fisher p 0.02)" | medium |
| O3 | README.md:37; docs/results.md:534, 583 | "as reliable as the script (non-inferior, exact McNemar)"; "Every seed wins: as reliable as the speed-matched script" | The test is "not significantly more failures" (exact McNemar, p ≥ 0.05). It does not show non-inferiority within a margin. Every discordant pair favours the script: place seed 0 4/0 (p 0.125), seed 1 5/0 (p 0.0625). The rule is the targets' own (section 3 calls it "non-inferiority"), so the verdicts stand, but "as reliable" reads stronger than the test. Suggested: "not significantly less reliable (exact McNemar) and within P1's 5-failure bar" | low |
| O4 | README.md:60 | "The place and the pick each trade about twice the script's force" | The place's p90 tray-force ratios are 1.69 / 1.85 / 1.91 (`report_place_final_v1.json`); the pick's median peak force 1.90-1.94. README.md:190 states it correctly ("1.7-1.9 times") | low |
| O5 | docs/model_cards.md:284 | "it grips the drawer tester's modules low and tilted in the hand (TB median -2.02 mm against the script's -1.21 mm, tilt 1.0-1.3°)" | 1.0-1.3° is the range over the 6 TB grasps whose insertion failed (0.98-1.26°). Over all 91 TB grasps of seed 0 the tilt median is 1.00° (p10-p90 0.83-1.21°). results.md:629 words it correctly (the lost grasps) | low |
| O6 | docs/results.md:604 | "Seed 0's grasps cost the learned insertion 17 of 200 (17 / 1, p = 0.0001)" | 17 insertions failed from seed 0's grasps (183/200), but against the script's grasps (199/200) the net cost is 16. "Failed from 17 of its grasps (17 / 1 discordant)" would be exact (`v42_pick_r1/dev_seed0.json`) | low |
| O7 | docs/results.md:593, 597; README.md:68; docs/model_cards.md:266 | "Seed 2 fails significantly less often than the script" (stretch, p = 0.035) | The p-value is correct (3/12, exact McNemar 0.0352). It is one of three uncorrected tests on a set with no bar, and it is not significant after a Bonferroni correction for 3 seeds (0.035 > 0.017). Worth a "(uncorrected)" | low |
| N1 | docs/results.md:539 | "locked 2026-12-08 (`c780907`)" | 2026-12-08 is the approval date in the lock's heading. The commit `c780907` is dated 2026-12-09 10:25 (the one-shot started at the same minute). Not wrong, but ambiguous | note |
| N2 | README.md:35 | "learned policies pooled over 3 seeds" | This older, project-wide sentence contradicts v4.2's per-seed judging, stated two lines below (README.md:37) | note |
| N3 | README.md:528 | "The scripted compliant pull itself handed over 1 of 10 modules in two smoke shifts 4.4 mm off" | It matches `docs/v4_2_cell.md` 7b ("1 of the 10 unload hand-offs in the two smoke shifts"). The failing module (module 4) was the same module in both shifts, and only one shift's chain was reconstructed, so "1 of 10" is the doc's count, not recomputed | note |

## 3. ROUNDING (value agrees with the source to the displayed precision under the rule given)

Rule used: a number counts as MATCH if it is round-to-nearest of the primary value at the precision shown. It counts as ROUNDING when that needs round-half-up on an exact tie, or when a range's endpoints are coarsened beyond the shown precision.

| File:line | Text | Source value | Rule |
|---|---|---|---|
| docs/results.md:574 | seed 2 Wilson "99.1-100 %" | 99.10-99.97 % (failure-rate bound 0.0003-0.0090) | to 1 decimal, 99.97 → 100.0, written "100" |
| docs/results.md:620 | "9 / 1 (0.022)" | p = 0.0215 | round half up, 2 significant figures |
| README.md:43 | "p = 0.022" | 0.0215 | same |
| docs/model_cards.md:282 | "9 / 1, p 0.022" | 0.0215 | same |
| docs/results.md:621 | seed 0 search "p 0.85" | 0.845 | round half up |
| docs/results.md:622 | seed 1 CI "(-2.15, -2.13)" | (-2.15, -2.125) | half away from zero |
| docs/results.md:625 | seed 0 offset CI "(0.62-0.80)" | 0.615-0.796 | round half up |
| docs/results.md:629 | "1.9-2.5 mm low", "tilted 1.0-1.3°" | the 6 lost TB grasps: -1.87 to -2.53 mm, 0.98-1.26° | endpoints to 1 decimal |
| README.md:60 | "about twice the script's force" | 1.69-1.94× | coarse ("about"); also flagged O4 |
| README.md:191 | "(4-8 mm off-centre along the fingers)" | medians +4.27 / +7.78 / +4.45 mm | endpoints to integers |
| docs/model_cards.md:284 | "tilt 1.0-1.3°" | 0.98-1.26° (lost grasps only) | endpoints to 1 decimal; also flagged O5 |

## 4. What MATCHes (compact)

Primary sources: **P** = v42-place-r2 `results/v4/v42_place_oneshot/` and `v42_place_r2/`, `v42_place_r1/`, `v42_sets/place_dev.json`; **K** = v42-pick-r2 `results/v4/v42_pick_{oneshot,stretch,r1,r2,r3}/`, `eval_sets/cell_pick_*`; **U** = v42-unload-r2 `results/v4/v42_unload_{r1,r2}/`, `v42_sets/unload_dev.json`; **V** = v42-present-env `results/v4/v42_present_{r1,env}/`, `v42_sets/present_dev.json`; **G** = v42-cell `results/v4/v42_cell/place_gap/`; **T** = the lock and as-it-came sections of `docs/v4_2_targets.md` on the branch named; **C** = `configs/*.yaml` on the branch named.

**The place (results.md 538, 557-597; README 27, 42, 60-63, 68, 190, 524, 552; model_cards 261-269, 297)**
- Lock dbf9f6d (2026-12-04), trained at 67074fb, verdicts win/win/win (P report, T 4.1).
- Final `place_final_v1`: 620/619/623 of 624 (99.36/99.20/99.84 %), Wilson 98.36-99.75 and 98.14-99.66 %; script 624/624. Failures: seed 0 not seated 2, not released 1, damage 1 (55.805 N); seed 1 not released 3, not seated 1, damage 1 (50.087 N); seed 2 damage 1 (54.233 N); the not-seated tilts 9.06, 9.56 and 9.13° ("about 9°"). McNemar 4/0 p 0.125, 5/0 p 0.0625, 1/0 p 1.0. Paired median -1.45/-1.50/-1.55 s, CIs (-1.50,-1.45), (-1.55,-1.50), (-1.55,-1.55). Times 4.55/4.85/15.0, 4.55/4.75/15.0, 4.50/4.70/5.40; script 6.10/6.35/10.85. p90 tray force 31.15/27.67/30.21 against 16.35 N, ratios 1.905/1.692/1.848. Over 30/50 N: 76/1, 27/1, 63/1; script 1/0.
- Stretch: 297/293/308 (95.2/93.9/98.7 %) against 299 (95.8 %); failure kinds as written (the script's: damage 6, not seated 4, knocked 3; max 227.192 N; 13 of 312). McNemar 13/11 p 0.839, 18/12 p 0.362, 3/12 p 0.0352. Paired -1.55/-1.65/-1.60 s, CIs all below 0 ("about 1.6 s"). p90 31.16/30.83/34.64 against 29.12 N.
- Development `place_dev_v1`: 305/311/312 against 312; seed 0 not seated 4, not released 3, 7/0 p 0.0156; seed 1 not released 1, 1/0 p 1.0. Paired -1.45/-1.50/-1.55 s; script median 6.10 s. p90 30.07/27.16/31.25 against 15.76 N (1.908/1.723/1.982×). Noise draws: 24 failures in 1560 episodes (1.54 %, 9.6 expected in 624); seed 1 2/1560 (0.8). The "7 mm up" wall release is in v4_2_place_r2.md section 8.
- Round 1: 100/100/95 of 100 (seed 2's 5 failures all FAIL-bin, not released); seed 2's curriculum log ends at 937,452 steps, its last checkpoint 900k; trained at de50ac7. The bin share 0.1 → 0.25. Round 2's pilot: 24/24 flipped bin episodes.
- Model card: config values (1M, 4 × 1024, 256 × 256, lr 1e-4 constant, 5 epochs, KL 0.02, entropy 0.001, γ 0.995, release std 0.05 by 600k, `bin_flip_share` 0.5, camera σ 0.8 mm, release window 5 mm, 10 mm and 0.05 rad per step, 50 N, 15 s); 600 training hand-offs; training 6:01 / 6:18 / 5:54 h ("5.9-6.3 h"); obs/action schemas `cell-place-v1-54d` / `-5d`; sha256 prefixes `354ef438210851d2`, `d4e02a7b0a2c29dd`, `25e17f30cf2a7748`, `8c35d139c3018c58`, `f5b68d7087eb927d`, `ed618138e9cc8c6b`, env_config `3cd34fcb369098ad` (T 4.1 and runs/).

**The pick (results.md 539, 601-643; README 27, 43, 65, 69, 190-194, 525-526, 552; model_cards 277-285, 298-300)**
- Lock c780907, trained at 18a858b from round-1 finals at 999b675; verdicts miss/win/win (K report).
- Final `cell_pick_final_v1`: 300/300/300 held the right way round, script 300, no knocks or wrong way. Learned insertion 290/298/297 against 298 (9/1, 2/2, 2/1). Search 253/252/254 against 255 (14/12 p 0.845, 13/10 p 0.678, 12/11 p 1.0). K3 -2.35/-2.15/-2.00 s, CIs (-2.35,-2.30), (-2.15,-2.125), (-2.00,-1.95). Times 4.65/4.80/4.85, 4.85/4.95/5.10, 5.05/5.10/5.15; script 6.95/7.05/7.15. K4 19.98/20.334/20.228 against 10.493 N (1.904/1.938/1.928×). K5 0.719 (0.615-0.796), 0.609 (0.532-0.691), 0.901 (0.794-1.029) against the script's 0.524 mm.
- Seed 0's K2 loss: 10 failed from its grasps against the script's 2; TB 85/91 against 90/91; TB median height -2.019 against -1.215 mm; all 10 lost insertions `not_released`; 6 of 10 on TB.
- Stretch: 261 (82.72-90.34 %), 129 (37.52-48.66 %), 187 (56.73-67.63 %) against 300. Wrong way 39; not held 171; not held 104 and knocked 9. Recomputed by quarter turn (sets 71/82/72/75, 32 unreadable): seed 0 71/71, 64/82, 72/72, 54/75, unreadable 32/32; seed 1 62/71, 0/82, 67/72, 0/75, 0/32; seed 2 65/71, 39/82, 70/72, 13/75, 14/32. That gives 129-143 of 143 on turns 0 and 2, and seed 2 52/157 quarter-turned ("about a third"). Insertion 198/107/107 against 230 (298 on the final set). Paired -1.10 (n 261), -2.10 (129), -1.90 (187) s; script median 6.85 s.
- Development (r1 → r3): K1 200/200 every seed; K2 183 → 197, 196 → 197, 195 → 198 (script 199); K3 -2.40 → -2.30, -2.15 → -2.10, -2.10 → -2.00 s; K4 1.946 → 1.912, 1.916 → 1.931, 1.896 → 1.938; K5 0.725 → 0.661, 0.873 → 0.573, 1.192 → 1.12 mm. Round 1: 17/1 p 0.0001; TB median along the pads +1.33/+1.32/+1.38 mm ("about 1.3 mm"). Round 2 (18906e4): seed 1 K3 +0.85 s, 171 against 196; seed 1's TA/TC height +2.11/+2.13 → -3.61/-3.38 mm (pooled -3.57). Round 3: seed 1 TA +2.97 mm ("+3.0"); seed 0 r3 dev 197 against 199, p 0.625. Pilot 1: the 1M checkpoint 116/120 against the final's 109 (`pilot1_reading.json`).
- Model card: configs (r1 1.5M, grip ceiling -3.0 by 600k, hover 30 %, centring 1.5; r3 1M, lr 1e-4 → 0, centring 4.0, height 2.0/mm outside [-2.5, 3.5] cap 5, time 0.03; 0.08 rad, 20 s, 5°, 20°, 4 cm, 0.6 s grasp cycle, 20 N `force_soft`); training 1:43 / 1:46 / 1:38 h ("1.6-1.8 h"); sha256 `f320f225b8c41825`, `014e8c83e668b9ae`, `445e4232073746f9`, `ffbfb26c0033e697`, `298da29ee430cb0d`, `8637c79d71e2a5c6`, env_config `432aacce1a714675` (T 4.2 and runs/); stretch run at 5c5a7de.

**The unload, rounds 1-2 (results.md 647-649; README 18, 27, 56-58, 80-82, 191, 195, 198-199, 534-536 and the draft comments)**
- The script on `unload_dev_v1`: 200/200, median 5.95 s, nest-force p90 17.56 N (U `v42_sets/unload_dev.json`, and the script rerun rows in each dev file).
- Round 1: 125/200; TB 0/67; 7 over 50 N (all `damage`).
- Round 2 (recomputed from the rows): 198/192/198; seed 1 8/0 p 0.0078 (U1 allows 2 on 200); paired -1.55/-1.50/-1.35 s, CIs (-1.60,-1.50), (-1.55,-1.45), (-1.375,-1.30), all below 0; p90 28.74/28.92/25.74 N (1.637/1.647/1.466×); hand-off medians along the fingers +4.266/+7.784/+4.448 mm against the script's -1.374; a moving grip refused in 200/181/200 episodes.
- Validation: seed 1 55/60 at 1.9M, 49/60 at 2.0M; seed 0 44/60 at 1.8M between 56 (1.7M) and 58 (1.9M). Pilot 1 0/60 at every validation, `high` between 25 and 38 mm from 421k to 1.99M steps (1.57M). Pilot 2 reached the carry start (0.3 m) at 784,960 steps, raising on the hover rate at 0.5 from 50 mm up (r2 doc 5.2, `pilot2_curriculum.jsonl`). The hover bar from about 0.1 to about 0.6 (r2 doc 4.1). Round 3 runs 4M steps against round 2's 2M, with the decayed rate-times-steps total equal to round 2's (r3 doc section 2).

**The presentation (results.md 654-663; README 45, 192-193, 527; model_cards 293)**
- The script: 100/100 on `present_dev_v1`, 3.85 s (V). Pilots of 500k steps: best validation 0, 4 (at 250k and 300k) and 0 of 60. Probes at 450k and final: 0/200 each pilot (the script 200/200); failure kinds as described. Bound: 240° swing, a script move of 3.60 s against the bound's 3.45 s, plus the 0.25 s capture wait = 0.40 s (`bound.json`). 192 of 300 (present env doc section 3).

**The place-gap replay (results.md 667-680; README 71-72, 191, 197, 528; model_cards 268)**
- Recomputed from `policy_seed*_{E,I,C}.json` and `script_seed*_*.json` (G). E: 225/307, 109/271, 176/280. I: 204/311, 120/312, 184/312. C: 276/311, 214/312, 249/312. Net losses against 305/311/312: 80/202/136, 101/191/128, 29/97/63. The script lost at most 41 (seed 1 E). The rule fired under E, I and C for every seed (`judge_*.json`, `loss_min` 4, so the bar is at most 3). The clamp range is -0.114 to +0.135 mm. More than 3 mm off along the pads under C: 39/56, 74/159, 85/141 against the script's 55, 159, 141. Seed 2's replay ran at ed27f24, after seeds 0 and 1 (f0004ac, 4a7c338).

**The cell's changes (results.md 546-553)**: 0.65 m/s, 0.20 m/s below 0.27 m, 3 m/s² (C `cell_pick_r3.yaml` `speed_limit`); torque scale 5; 1 mm pockets with a 1.5 mm lead-in; svf +4.8 % median (T section 1, decision 8, and fair baselines section 0: +4.8 / +4.1 / +25 % per seed).

## 5. Traced to a committed report doc only (not recomputed from rows)

These match their docs, but no raw rows were recomputed for them: svf "+4.8 %" (v4_2_fair_baselines.md section 0); "192 of 300" (v4_2_present_env.md section 3); check 7's "1 of 10" and "4.4 mm" (v4_2_cell.md 7b); the hover bar "0.1 to 0.6" (v4_2_unload_r2.md 4.1); round 1's bin share "0.1 → 0.25" (v4_2_place_r1.md); the "33/42 + 6/14" split in README.md:532's comment (v4_2_cell.md 13.6; the totals 39/56 and 74/159 were recomputed); "de50ac7" (v4_2_place_r1.md section 10); "7 mm up" (v4_2_place_r2.md section 8).
