# PolyPanda: the full project page, as of v4.2

*This was the README until 2026-12-22. It is kept whole, with its dated corrections and disclosures; only this note, the Roadmap's closing note, the title and the relative links changed, and two working notes to myself were removed from its hidden comments. Its v4.3 and v4.4 rows describe the day of the release. The short version is the [README](../README.md). The project was closed in December 2026.*

**Reinforcement learning for a robot arm in a simulated electronics test cell.** A Franka Panda in MuJoCo, on a rail, tends three testers: it picks keyed sensor modules from a belt, seats them in tight test nests, opens and closes the testers, and sets each tested module in a 1 mm tray pocket or the FAIL bin. The pick, the insertion, the door and the place are learned by reinforcement learning (PPO; the door starts from a cloned teacher), and each is measured on held-out sets against a scripted controller written for the same job, on the same episodes.

![v4.2: the locked learned pick and place (seed 1) beside the speed-matched script, on the same development episodes, in real time, with a simulated-time clock per pane, a tally over each development set and an end card with the held-out results](figures/v4_2_learned_vs_scripted.gif)

*v4.2: the locked learned pick and place, each trained by PPO alone, beside the speed-matched script on the same development episode, in real time. Pick: the learned pick 4.85 s, the script 6.95 s. Place: the learned place 4.50 s, the script 6.10 s. The learned skills are faster but press harder: 1.7–1.9× the script's contact force. Seed 1 is shown; it won both the place and the pick, as did seed 2. The end card gives every seed's held-out result, seed 0's pick miss included. [Full video](https://github.com/Abdullah-Muz/polypanda/releases/tag/v4.2).*

<details>
<summary>How the clip is made</summary>

[`scripts/record_v42_clip.py`](../scripts/record_v42_clip.py) picks each episode by a rule written into it before anything is drawn: of the episodes both succeed on, the one closest to both medians (`cell_pick_dev_v1` episode 0, `place_dev_v1` episode 19). Each pane's clock is the env's simulated time. The tally after each skill sweeps its whole development set (not the one-shot set); a place counts only within the 15 s budget that judges both actors, so the script places 311 of 312, as [v4_2_targets.md](v4_2_targets.md) records. The end card is from the one-shot reports in `results/v4/`. The script writes every number it draws, with its file and key, beside the clip.

</details>

<!-- Sources of the clip and its caption: the episodes, times and tallies, results/v4/v42_pick_r3/dev_seed1.json, results/v4/v42_sets/pick_dev.json, results/v4/v42_place_r2/seed1_final_place_dev.json and results/v4/v42_sets/place_dev.json; the script's place_dev_v1 result within the 15 s budget (311/312), docs/v4_2_targets.md section 2 (decided 2026-11-30); the end card, results/v4/v42_place_oneshot/report_place_final_v1.json and results/v4/v42_pick_oneshot/report_cell_pick_final_v1.json, bars and locks docs/v4_2_targets.md. The render's numbers file lists the first 16 hex digits of the sha256 of each of these seven files; each matched this tree when the GIF was committed. Seed 1's verdicts: win (place) and win (pick), the README's v4.2 table. -->

<!-- Source of the unload's round-2 seed-1 numbers: v42-unload-r2 f611456, docs/v4_2_unload_r2.md section 6.1 (seed 1: 192/200, McNemar 8/0, p 0.0078; U1 allows at most 2 failures in 200). -->
> **Status:** v4.2: in the v4.1 test cell, two more of the robot's motion jobs, after v4.1's insertion and door, are learned by **reinforcement learning alone**, each against a speed-matched script, the strongest made for it, on held-out sets. The learned **place** into tray pockets **wins for every training seed** (619–623 of 624 placed against the script's 624, about 1.5 s faster). The learned **pick** for insertion holds **300 of 300** for every seed, 2.0–2.35 s faster, and wins for two seeds of three; seed 0's verdict is a miss: the learned insertion fails from 10 of its 300 grasps against 2 of the script's (K2). Neither meets its lower-force target. Together in the full cell (learned pick, insertion, door and place; scripted unload, presentation and scheduler) against the fully scripted cell on six held-out shifts: 63.7 / 66.2 / 66.2 against 54.7 judged modules per hour and 0 / 14 / 0 against 4 modules not tested, C1 met by every seed; C2 met by seeds 0 and 2, missed by seed 1. The same cell with only v4.1's learned door and insertion (the v4.1-style cell: the pick and the place scripted) judges 56.4 / 67.7 / 62.9 per hour (+1.7 / +13.0 / +8.1 above the fair cell), and the v4.2 cell differs from it by +7.3 / −1.5 / +3.3 per hour, within the six shifts' noise for every seed: for seeds 1 and 2 the v4.1-style cell's lead over the fair cell is larger than this difference, and for seed 0 it is smaller. Left out one at a time, neither the learned pick nor the learned place is shown to move the cell, and for seed 1 the cell with the learned pick judges 4.9 per hour less than with the pick scripted (paired 95 % interval −8.95 to −0.68). For seeds 0 and 1 both comparisons carry the disclosure of 2026-12-20 ([Limitations](#limitations), v4.2): if it lowered the comparison cells' rates, the true difference would be lower, the v4.1-style cell's lead higher, and seed 1's pick cost larger. Two jobs stay scripted: the learned unload missed after three development rounds, and the learned presentation was stopped after three pilots.
>
> v4.1: the insertion, learned by **reinforcement learning alone**, seats **99.7 %** of 1,800 modules in nests it has not seen, against **80.5 %** for a force-guided search script, in 27.6 % less time (short of its 40 % bar; its force bar was missed too) and without damaging a nest; the door, retrained for tester lids and drawers from any hand-over, meets every target. Together in the full test cell they **raised throughput by 16–27 % on six held-out shifts for every training seed**, with fewer modules left untested.
>
> Earlier: v4.0's learned door opens and closes **99.6 %** of 400 machines it has never seen, as reliably as a well-written feel script and **3.6× faster**, though less gently. v1–v3 learned cube pick-and-place, towers built to work orders and the rebuilding of knocked-over towers (v3.1 and v3.2 retrained its skills); in cube pick-and-place and the work-order cell the scripted baselines stay ahead (100 %), and in recovery the two are about level.

**Scope:** simulation only; nothing here has been run on a real robot. No policy reads images, a verified grip is welded to the hand while carrying, and each baseline is a script written for this project ([limitations](#limitations)).

**Rigour:** every target is committed before the work it measures, each one-shot test set is run once (from v4.0, after a lock commit that names the policies), misses are reported beside wins, and every result is reproducible from a clean commit ([how it was tested](#how-it-was-tested)).

[Results](#results) · [What I learned](#what-i-learned) · [How it works](#how-it-works) · [Quickstart](#quickstart) · [How it is built](#how-it-is-built) · [Limitations](#limitations) · [Roadmap](#roadmap)

## Results

<a id="how-it-was-tested"></a>

**How it was tested.** Targets are pre-registered: each bar is committed before the training it judges, and the [held-out sets](#terms-used-in-the-results) are drawn and hashed before training, which never sees them. Each one-shot set is run once and reported as it came; from v4.0 on, only after a lock commit (v3.2's grasp ran its one-shot sets on a post-hoc adoption, not a lock). A change of plan is a dated note beside the text it amends, which is left as written. In v4.2's cell, a bug found in development voids the stage it touched, and that stage is rerun in full after the fix, never patched. 95 % [Wilson intervals](#terms-used-in-the-results); 3 training seeds, pooled or judged seed by seed as each section states (v4.2 judges each seed separately); paired with the scripted baseline case by case (exact [McNemar tests](#terms-used-in-the-results)). Full tables: [docs/results.md](results.md), [docs/v4_targets.md](v4_targets.md), [docs/recovery.md](recovery.md), [docs/workcell.md](workcell.md), [docs/cartesian_actions.md](cartesian_actions.md).

<a id="terms-used-in-the-results"></a>
<details>
<summary><b>Terms used in the results:</b> the sets, rounds and pilots, the target codes, the statistics and the place-gap replay</summary>

| Term | What it means |
|---|---|
| **Held-out set** | Test episodes drawn and committed, with a hash, before the skill they measure trains; training never sees them. |
| **Development set** (dev; names ending `_dev_v1`) | The held-out set read during development: each round is evaluated on it to diagnose and decide what to change. |
| **One-shot set** (the final set; names ending `_final_v1`) | A separate held-out set, run exactly once, after the lock commit. The targets are judged on it. |
| **Lock commit** | The commit that names each seed's policy (its checkpoint) and the script's version before the one-shot set is run. |
| **Stretch set** (`_stretch_v1`) | A harder held-out set, for example a wider camera error, or module poses the training never showed. Run once after the one-shot set and reported with no bar. |
| **Round** | One development attempt: the training recipe is committed before it trains, then the trained policies are read on the development set. At most three per skill (v4.1 and v4.2), fixed in advance. |
| **Pilot, go / no-go** | A one-seed trial before or within a round, judged only on episodes from the training stream, never the development set, against a go / no-go rule written before it runs. Go: train every seed. No-go: stop and diagnose. A pilot that reads the development set counts as a round. |
| **Speed-matched fair script** | The scripted baseline each v4.2 skill is paired with, episode by episode: the strongest script made for the job, with the same realistic sensing, speed limits, 50 N damage limit and time budget, tuned to move as fast as those limits allow. So a time win cannot come from a slow script. |
| **Target codes** (P1, K2, U1, C1, ...) | Each code is one target committed before training. The letter is the job: **P** place, **K** pick, **U** unload, **V** presentation to the vision camera, **C** the whole cell (in v4.1 also **I** insertion and **D** door; in v4.0 **T**, the door). The number is the check: 1 is reliability, then faster and at least 20 % lower force (P2 and P3, U2 and U3, K3 and K4); the pick adds K2, the insertion from its grasps, and K5, centred in the hand; the cell has C1 throughput, C2 modules not tested, and C3–C5 reported without a bar. For example, **K2**: the learned insertion succeeds not significantly less often from the learned pick's grasps than from the script's. In the v3 knock tables, D1–D3 are the kinds of knock instead: one cube, part of a tower, the whole tower. |
| **Judged module** | A module the cell tested and sorted as PASS or FAIL. Cell throughput (C1) is judged modules per hour. |
| **svf** | Shortest visit first: the scheduling rule in both v4.2 cells. The robot goes next to the tester whose visit would free it soonest. |
| **p90** | The 90th percentile: 9 in 10 episodes are at or below it. The force targets use the p90 of each episode's peak force (for example the place's tray force), so they look at the rougher episodes, not the typical one. |
| **Wilson interval** | A 95 % confidence interval for a success rate. It stays sensible near 0 % and 100 %, where most of these rates are. |
| **McNemar test** (exact) | A paired test on the same episodes. It compares the episodes only the learned skill failed with the episodes only the script failed (the discordant pairs, written e.g. 9 / 1) and gives a p-value. |
| **Place-gap replay** | A check of the learned place against the learned unload's hand-offs: where the unload left each module in the hand is replayed onto the place's 312 development episodes, and the extra places lost against the set's own hand-offs are counted (the net loss). Under a rule fixed beforehand it fires at a net loss of 4 or more of 312, or at significantly more failures than the script place. |
| **Belief models E, I and C** (model C) | How the replay passes the hand-off's offset to the place. **E**: the place is not told, so the offset is pure error. **I**: the place is told the whole offset. **C**: as I, with what the place is told along the finger pads clamped to the range it trained on; this is the clamp the cell adopted. Round 3's replay is judged under C with the place told the cell's belief at the grip (called model Cb in the working notes). |
| **Belief at the grip** | Where the cell believes the module sits in the hand, recorded when the fingers close, from the camera estimate the robot aimed by, as scripted grasps record it. It is what the cell tells the place, and it can differ from where the module really is. |

</details>

**v4.2: the test cell's remaining motion jobs** ([plan](v4_2_plan.md), [targets](v4_2_targets.md)). v4.2 set out to learn four: placing into a tray pocket, picking for insertion, unloading from the nest and presenting to the vision camera. The place and the pick are learned; the unload and the presentation stayed scripted (their rows below).
- **Training:** pure PPO, no demonstrations; three seeds, each judged separately; at most three [development rounds](#terms-used-in-the-results).
- **Baseline:** one comparison per skill, a **[speed-matched fair script](#terms-used-in-the-results)** paired episode by episode under the same conditions: realistic sensing, the same speed limits, the same 50 N damage limit and the same time budget.
- **Test:** each [one-shot set](#terms-used-in-the-results) run once after a [lock commit](#terms-used-in-the-results) (the place at `dbf9f6d`, the pick at `c780907`).
- **Verdict per seed:** a **win** if it passes the reliability test (within the skill's failure bar, and not significantly more failures than the script by an exact McNemar test, which sets no non-inferiority margin) and is at least 0.5 s faster or has its force statistic at least 20 % lower; a **tie** if it only passes the reliability test; a **miss** otherwise.

<!-- Sources. Place row: results/v4/v42_place_oneshot/report_place_final_v1.json (run once at dbf9f6d, the place lock). Pick row: results/v4/v42_pick_oneshot/report_cell_pick_final_v1.json (run once at c780907, the pick lock). Presentation row: docs/v4_2_targets.md 4.4 (stopped 2026-12-09) and results/v4/v42_sets/present_dev.json. Stretch sentences: docs/v4_2_targets.md 4.1 and 4.2, "as it came". -->
| v4.2, held-out one-shot sets | Learned (3 seeds) | Speed-matched fair script | Targets, each seed |
|---|---|---|---|
| **Place** into a 1 mm tray pocket or the FAIL bin, 624 per seed (`place_final_v1`) | **620 / 619 / 623** of 624 (99.4 / 99.2 / 99.8 %); **1.45 / 1.50 / 1.55 s faster** (paired median; 4.50–4.55 s against 6.10 s) | 624 / 624 | P1 reliable (at most 5 failures, not significantly more than the script) and P2 faster: **met by every seed, a win each**. P3, 20 % lower tray force: **missed** (p90 tray force 31.2 / 27.7 / 30.2 against 16.4 N; p90 is the 90th percentile) |
| **Pick** from the indexed belt for insertion, 300 per seed (`cell_pick_final_v1`) | **300 / 300 / 300** held the right way round; **2.35 / 2.15 / 2.00 s faster** (4.65–5.05 s against 6.95 s); the learned insertion from its grasps 290 / 298 / 297 | 300 / 300; the learned insertion from its grasps 298 | K1 reliable and K3 faster: **met by every seed**. K2, the insertion from its grasps not worse: **missed by seed 0** (9 / 1 discordant, p = 0.022). K4, 20 % lower peak force, and K5 centred: **missed by every seed** (median peak force 20.0–20.3 against 10.5 N; offset in the hand 0.72 / 0.61 / 0.90 mm against a 0.3 mm bar). **Verdicts: miss / win / win** |
| **Unload** from the tight nest | **Not learned:** three development rounds, none locked. Round 1 (one seed): 125 of 200 on `unload_dev_v1`. Round 2: 198 / 192 / 198 of 200, 1.55 / 1.50 / 1.35 s faster (paired median), nest-force p90 1.64 / 1.65 / 1.47 times the script's; seed 1 missed U1. Round 3 (one-seed pilots): the last unloaded 100 of 100 (1.5 s faster) and 30 of 30 on its training-stream probes, but missed both hand-off centring bars, so no round-3 seed was trained. Its final and stretch sets were never run | the speed-matched compliant pull: 200 / 200 on `unload_dev_v1`, 5.95 s | No verdict: U1–U3 are judged on the final set only; the script unloads in every cell. Round 3 failed at its last pilot's gate: the median hand-off offset along the fingers 3.020 / 1.691 mm (probes A / B; bar 3.0 mm) and in the cell's belief along the pads 1.687 / 2.865 mm (bar 0.5 mm) |
| **Presentation** to the vision camera | **Not learned:** stopped after three pilots, none a go (pilot 3: 0 of 60 at every training-stream validation). Its development, final and stretch sets were never read | the speed-matched script: 100 / 100 on `present_dev_v1`, 3.85 s | V1, V2 not evaluated; the script presents in every cell. V2 was out of reach before training: under the shared limits, at best about 0.40 s faster against its 0.5 s bar |
| **The cell**: learned against the fully scripted fair cell, 6 held-out shifts of 30 modules (seeds 2001–2006), svf (shortest-visit-first) scheduler | **63.7 / 66.2 / 66.2** judged modules per hour; 0 / 14 / 0 not tested | Fair cell 54.7 per hour; 4 not tested | C1 higher throughput, C2 no more modules untested, each seed: C1 **met / met / met**; C2 **met / missed / met** |

![v4.2: the cell's six final shifts, judged modules per hour per training seed: the v4.2 cell, its v4.1-style cell and each leave-one-out cell against the fully scripted fair cell](figures/v4_2_cell_c1.png)

*v4.2 (`scripts/plot_v42_writeup.py`, from the final shifts' report, `results/v4/v42_cell/final/report.json`): judged modules per hour, pooled over the six held-out final shifts (seeds 2001–2006, 30 modules each), one group and one shade per training seed. The grey line across each group is the fully scripted fair cell, the one baseline (54.7). The circle is the v4.2 cell, with the learned pick, insertion, door and place (C1, C2); the square is the v4.1-style cell, with only the door and the insertion learned (C4); the diamonds are the v4.2 cell with the pick or the place swapped back to its script (C5). Each label gives the rate and its change against the fair cell. Under each group, C1 and C2 as judged: C1 met by every seed; C2 met by seeds 0 and 2, missed by seed 1. C4 and C5 are reported with no bar; their paired per-shift intervals are in [results.md](results.md#the-cell-part-iii-1). The v4.1-style and pick-scripted points of training seeds 0 and 1 come from cells that plan one or two drives between testers with svf's fallback (disclosed 2026-12-20, [Limitations](#limitations), v4.2): if that lowered their rates, those four points sit low by an amount not known. The plotted numbers are in `results/v4/v42_figures/`.*

<!-- Sources of the unload row: round 1, docs/v4_2_targets.md 4.3 (entry of 2026-12-08); round 2, docs/v4_2_unload_r2.md sections 6.1, 6.2 and 6.5 (v42-unload-r2 f611456: U1 198/192/198; U2 -1.55/-1.50/-1.35 s; U3 28.7/28.9/25.7 N against 17.6 N, 1.64x/1.65x/1.47x); the script on unload_dev_v1, docs/v4_2_targets.md 4.3 (entry of 2026-12-01: 200/200, median 5.95 s; results/v4/v42_sets/unload_dev.json); round 3, docs/v4_2_unload_r3.md sections 14 and 15 (v42-unload-r2 049f66c: pilot 2's gate, items 1-4 met and 5-6 missed; probe A 100/100, median -1.5 s; probe B 30/30). -->

Both locked skills are faster than their scripts, and neither meets its lower-force target. The place and the pick trade 1.7–1.9 times the script's force (the place's [p90](#terms-used-in-the-results) tray force, the pick's median peak force) for 1.45–2.35 s. The place's failures:
- tilted seats on a pocket's edge;
- modules carried away unreleased;
- one module over 50 N per seed.

Seed 0's pick verdict is a miss (K2). It holds every module, but it grips the drawer's modules low and tilted in the hand. The learned insertion then fails from 10 of its grasps, mostly on the drawer (85 of 91 against 90 from the script's grasps).

On the [stretch sets](#terms-used-in-the-results) (reported, no bar):
- The place stays 1.55–1.65 s faster, and seed 2 fails less often than the script (308 against 299 of 312, p = 0.035, uncorrected for the three seeds' tests).
- The pick fails on modules a quarter turn round on the belt, a pose its training feeder never presented (261 / 129 / 187 of 300 held, against the script's 300).

<!-- Sources of the next paragraph: v42-cell 50d5bc4, docs/v4_2_cell.md sections 10.1 (the place's training range of the belief along the pads, -0.11 to +0.14 mm), 12.2 and 15 (net loss under E 80 / 202 / 136 and under I 101 / 191 / 128 of 312; the script's own net loss at most 41, seed 1 under E), 13.5-13.6 and 15 (model C: net loss 29 / 97 / 63, the bar a net loss of at most 3, missed by every seed) and 14 (the clamp approved for the cell on 2026-12-10 after section 13's seeds 0 and 1; seed 2's replay ran afterwards, at ed27f24). Round 2's offsets: v42-unload-r2 f611456, docs/v4_2_unload_r2.md section 6.3 (medians along the fingers +4.27 / +7.78 / +4.45 mm; the script -1.37 mm). Round 3 judged under model C: docs/v4_2_targets.md 4.3 (entry of 2026-12-10) and docs/v4_2_unload_r3.md section 8, on v42-unload-r2; with the place's input the cell's belief at the grip (grip_belief_mm): targets 4.3 (entry of 2026-12-11). -->
**The learned place and learned hand-offs.** The locked place was trained only on the scripted unload's hand-offs, where the cell believes the module within 0.14 mm of centre along the finger pads. The learned unload's round 2 hands modules over off-centre: the median per seed is +4.3 to +7.8 mm along the fingers, against the script's −1.4 mm. A replay of those hand-offs onto the place's development set, under a rule fixed before any of them existed, cost the locked place 80 to 202 of its 312 places. The loss depends on the seed and on whether the offset reaches the place's input or only its error. The speed-matched script place, whose descent stops on contact, lost at most 41. The rule fired for every seed. A cell-side clamp of the learned place's in-hand input to its training range cut the loss to 29 / 97 / 63 of 312, but **missed its pre-registered bar** (a loss of at most 3) for every seed. I adopted the clamp for every cell with the learned place after seeing the first two seeds' results. That is a design change made after seeing the data, and the clamp is reported as a scripted helper beside the learned chain. Inside the training range it changes nothing. The unload's round 3 had to clear the same replay through the clamp to lock, with each place handed the cell's [belief at the grip](#terms-used-in-the-results) ([v4_2_cell.md](v4_2_cell.md)).

![v4.2: the place-gap replay, places of 312 per unload seed and belief model, the learned place against the speed-matched script place](figures/v4_2_place_gap.png)

*v4.2 (`scripts/plot_v42_writeup.py`, from the replay's committed judge files): the [place-gap replay](#terms-used-in-the-results), the learned unload's round-2 hand-offs replayed onto the place's development set. Each pair of bars is the locked learned place (blue) and the speed-matched script place (grey) on the same offsets, under one [belief model](#terms-used-in-the-results) of [v4_2_cell.md](v4_2_cell.md) sections 10.2 and 13.2; C is the clamp the cell adopted. The dotted line is the learned place on the set's own hand-offs, the reference its net loss is counted from. Under C, by the module's offset along the pads: [v4_2_place_gap_clamp_pads.png](figures/v4_2_place_gap_clamp_pads.png). The plotted numbers are in `results/v4/v42_figures/`.*

Unload figures: round 2 on development, each seed against U1–U3 beside the speed-matched script ([v4_2_unload_r2_dev.png](figures/v4_2_unload_r2_dev.png)) and during training ([v4_2_unload_r2_learning.png](figures/v4_2_unload_r2_learning.png)); round 3's two one-seed pilots during training ([v4_2_unload_r3_learning.png](figures/v4_2_unload_r3_learning.png)) and their hand-off centring, what both gates failed on ([v4_2_unload_r3_handoffs.png](figures/v4_2_unload_r3_handoffs.png)). Round 3 trained no seeds, so it has no development figure.

<!-- Source of round 3 in the next paragraph: v42-unload-r2 049f66c, docs/v4_2_unload_r3.md sections 14 (pilot 2's gate: items 5 and 6 missed, median |z| 3.020 / 1.691 mm, median |x_b| 1.687 / 2.865 mm, signed -1.687 / -2.865 mm; probe A 100/100, median -1.5 s; probe B 30/30) and 15 (the outcome, and my plan of 2026-12-12 for the next release). -->
The learned unload is not in v4.2. On development its round-2 seeds were 1.35 to 1.55 s faster than the compliant pull, but seed 1 missed the reliability bar (192 of 200; the other two met it at the limit, 198), and every seed gripped the module high along the fingers, as the place-gap paragraph above says. Round 3, the last, decayed the learning rate to zero over 4M steps and added a training-only centring cost at the hand-off. Its first pilot was NO-GO because that cost was mis-specified (one cap, shared by both axes, sat on the drawer's median offset, so the drawer had no gradient to centre on). With my approval a corrected second and final pilot ran, and it was NO-GO too (2026-12-12): it unloaded 100 of 100 on its training-stream probes (1.5 s faster than the script, paired median) and 30 of 30 at the drawer, but still handed modules over off-centre, to the same side on both probes, and missed both centring bars of its gate (the table's unload row). So round 3 trained no seeds, and by the rule written before it the unload stays scripted for v4.2. Every v4.2 cell runs the speed-matched compliant pull ([v4_2_unload_r2.md](v4_2_unload_r2.md), [v4_2_unload_r3.md](v4_2_unload_r3.md)). Next, a plan with nothing run for it yet: a learned unload in v4.4, developed beside v4.3, with a place that tolerates its hand-offs and a fresh round pre-registered before it runs. *(Updated 2026-12-20: v4.4's pre-registration was approved by me on 2026-12-20, `docs/v4_4_preregistration.md` on the branch `v44-candidates4`, `1106ef6`; nothing has been drawn or trained for it.)*

<!-- Sources of the next three paragraphs: results/v4/v42_cell/final/report.json (C3, C4, C5 and C5_verdict; run once at 27b1b08, the cell lock); the disclosure, docs/results.md, the note of 2026-12-20 at the end of the v4.2 cell section. Rates and their differences in the running text are rounded half up to 1 decimal from the report's unrounded rates (per_hour_exact, v42_exact, fair_exact); paired means and intervals are the report's, to 2 decimals. -->
**What the learned pick and place add (C4, reported, no bar).** The v4.1-style cell runs the same shifts with only v4.1's learned door and insertion; the pick and the place are its speed-matched scripts. It judges 56.4 / 67.7 / 62.9 per hour, +1.7 / +13.0 / +8.1 above the fair cell (beyond the six shifts' noise for seeds 1 and 2, within it for seed 0). The v4.2 cell differs from it by +7.3 / −1.5 / +3.3 per hour, so for seeds 1 and 2 the v4.1-style cell's lead over the fair cell is larger than this difference, and for seed 0 it is smaller. Shift by shift the difference averages +5.58 / −1.53 / +3.42, and its 95 % interval over the six shifts contains 0 for every seed (−9.79 to +20.95; −8.46 to +5.40; −3.85 to +10.68), so on six shifts the difference is within the shifts' noise. For seeds 0 and 1, the v4.1-style cell plans one or two drives between testers with svf's fallback (disclosed 2026-12-20, [Limitations](#limitations), v4.2): if that lowered its rate, those two seeds' C4 would read high, and the v4.1-style cell's lead over the fair cell low, by an amount not known. In the running text, rates and their differences are rounded to 1 decimal, each difference computed from the unrounded rates (so it can differ by 0.1 from the difference of the rounded rates); paired means and intervals are given to 2 decimals, as the report gives them. Alone, each skill is 1.45–2.35 s faster than its script; in the cell they save 2.70 / 1.95 / 2.70 s of robot time per judged module.

**Which skill moves the cell (C5, leave one out, reported, no bar).** Swapped back to its script one at a time, the v4.2 cell differs from the cell with the pick scripted by +4.5 / −4.9 / +2.4 per hour, and from the cell with the place scripted by −3.8 / −3.2 / +3.4. By the rule fixed before the final shifts, a skill moves the cell only if what it adds is positive for every seed with each paired interval above 0. Neither does: not shown on 6 shifts. For seed 1 the learned pick costs the cell: the cell with the pick scripted judges 4.9 per hour more (paired 95 % interval of the difference −8.95 to −0.68, below 0). The pick's C5 for seeds 0 and 1 carries the same disclosure: if the handicap lowered the pick-scripted cell's rate, the learned pick would look better than it is, so seed 1's true cost would be larger, not smaller. The two rows need not add up to C4's difference: the skills share the robot's time, and the scheduler plans around both.

**Quality (C3, reported, no bar).** No module escaped in any cell; false rejects were 6 in the fair cell and 6 / 7 / 6 in the v4.2 cells, all from the scripted vision check. The learned place still presses harder in the cell: p90 tray force 30.1 / 26.7 / 29.8 N against the fair cell's 17.4 N, with 1 / 1 / 1 places over 50 N against none. The learned insertion seated 94.9 / 91.0 / 92.1 % first time after the learned pick, against 98.9 / 99.4 / 91.6 % after the scripted pick in the same cell (the pick's leave-one-out cell). The largest gap is seed 1's, not that of seed 0, whose grasps missed K2 on the one-shot set. In the cell with seed 1's learned pick the insertion failed 26 times, each over the 50 N limit, against none over 50 N (1 failure in all) in the same cell with the pick scripted, and 10 of seed 1's 14 untested modules were not seated; with 4 tests that were not running, that is its C2 miss. The learned pick held 2 / 0 / 2 of the 2 unreadable modules each cell picked (the fair cell's script 2 of 2). Operators stepped in 15 / 2 / 11 times in the v4.2 cells against none in the fair cell (besides tray swaps): most often for modules jammed in the nest (7 / 0 / 11; every jam in the final shifts was in a cell with v4.1's learned insertion), for seed 0 also for modules fallen at the PASS tray after its learned place (4), doors that would not open (3) and a module fallen out of the nest (1), and for seed 1 only for its 2 failed picks. [v4_2_targets.md](v4_2_targets.md), [results.md](results.md#v42-the-test-cells-remaining-motion-jobs).

<!-- Sources, all development data: docs/v4_2_cell.md sections 17, 19, 20 and 21 on v42-cell (fixes 3bac74a, a79c764, 2faa0e4, 654d073, e32bfa5, 63eaaf9, f85f4ef, c11875b and 906e2ac; the stage at d8505b0 voided and rerun at e839518, section 17; the stage at e839518 voided and rerun at 4a1e48c, sections 18-19; the stage at 4a1e48c voided and rerun at d832398, section 20; the stage at d832398 voided and rerun at a819b22, section 21; the stage at a819b22 voided and rerun at 242ca0d, section 21's notes of 2026-12-19, whose fits the cell lock 27b1b08 names; the FAIL bin's column and the knocked-out module, section 21's notes of 2026-12-19, and docs/v4_2_targets.md section 6's note of 2026-12-19); the unreadable-module picks, section 19 (v42-cell b9f6a6b) and docs/results.md (note of 2026-12-18). -->
**What the full cell found before its lock** (development shifts, not results). The learned pick held 300 of 300 on its own held-out set, for every seed. That was not the system test. The first development shifts with the learned skills together in the full cell found bugs almost all at hand-offs between a learned skill and the controller, or on recovery paths ~~no committed shift had taken~~ *(corrected 2026-12-19: that no test had exercised; v4.1's committed final shifts took one of them, a door that would not re-open on a module, [v4_2_cell.md](v4_2_cell.md) section 17)*:
- **One missed pick jammed the conveyor** for the rest of the shift. The bug dated from v4.1, but no committed shift had ever had a failed pick.
- **The arm was left off the carry posture after the learned place**, so the next learned pick started off its training distribution. One development cell ran at about half the others' throughput.
- **The pick's second try was told no tester.** With first tries withheld it held 0 of 4; with the fix, 4 of 4.
- **Reported, not changed: unreadable modules are still picked** (for the FAIL bin), and the learned pick was never trained on one. In one development stage seeds 1 and 2 failed all 5 such picks; seed 0 held 5 of 5. *(Clarified 2026-12-19: each of seeds 1 and 2 failed all 5, second tries included, in both cells that ran its learned pick.)*
- **A tester latched with no test running could never be re-opened (F1).** A lid or drawer latches when it is pushed shut fast, and no door actor can release the latch, so after a test faulted under it, or a failed open pushed the door shut again, every later attempt started against the latch and the tester was lost for the rest of the shift. In the void `4a1e48c` development stage 28 testers were blocked by a door that would not open, 15 of them with that re-latch signature, and on two void development shifts a faulted drawer tester was lost for 42 % and 73 % of the shift. Fixed in `654d073`: before every door attempt the controller releases the latch of a tester with no test running, as the pneumatic tester's open signal does. The same bug very likely blocked the testers seed 0 lost in v4.1's final shifts (from replays outside the repository, not confirmed from committed data; v4.1's numbers and verdicts stand, see its limitations below).
- **A drawer was re-opened from a stale belief of its nest (F2)**, measured while the drawer was open, so the door's hand-over started about 120 mm off, outside its training range. Fixed in `654d073`: the tester is measured before it is re-opened, as before every other opening.
- **The pick's second try did not start facing the infeed (F5)**, where the learned pick's training starts; in a probe it started 4.6° off. Fixed in `654d073`.
- **A module that would not seat got no second unload (F6)** after an unjam that held, and went to an operator: 12 modules over five cells in the void `4a1e48c` stage. Fixed in `654d073`: one more try, as every other unload gets, never a third, and none for a module knocked off a drawer's tray.
- **No unload for a module knocked off a drawer's tray.** F1's fix let a latched drawer re-open, and that made two unloads reachable that could not run before: after a close or a faulted test had knocked the module off the drawer tester's tray, the controller re-opened the drawer and sent the unload, and its second try, at a module lying under the box. Fixed in `f85f4ef`: an operator clears the module and no unload is sent.
- **An exception from v4.1 ended a shift.** When no turn of the wrist brings a held module to its slot, the insertion's aim raised an exception, as it had since v4.1, but it had never fired before. After F5's fix changed the timing of one development shift, an unjam left a module held on its side, and the exception ended that learned cell's shift. Fixed in `906e2ac`: such a module is a failed insertion. It goes to REWORK as not tested, or an operator clears it if it was let go. The development stage it was found in is void.
- **Reported, not changed: C2 cannot see a module an operator clears.** C2 stays as pre-registered; beside it the report gives two descriptive columns, every "not tested" verdict and every readable module never tested.
- **A FAIL module knocked out of the FAIL bin stayed counted as sorted.** The controller checked only the module it had just placed, so a module that a later drop knocked out of the bin kept its FAIL sort and was counted judged, though it lay on the bench beside the bin. In the void `4a1e48c` development stage it happened in at least 8 of 52 shifts, 7 of them in cells with the scripted place. Fixed in `63eaaf9`: such a module is cleared by an operator and not counted as sorted, as a module that falls at its own place already was.
- **The shift's last FAIL drop was checked before the bin settled.** The knock-out check at the end of the shift stepped no simulation, so a module knocked out by the shift's very last drop could still count as sorted. Fixed in `c11875b`: the bin comes to rest first. The settle comes after the shift's end, so the shift's time and its numbers are not changed by it.
- **Reported, not changed: the learned place was trained on an empty FAIL bin (F4)**, while the cell empties the bin only at 4 modules. In the void `4a1e48c` stage its success into the bin fell from 35 of 35 with the bin empty to 11 of 19 with 3 modules in it. Part of that is the cell's geometry, the centre-drop column in the limitations below. The bin's capacity stays as pre-registered; the controller records the fill of every place into the bin (`e32bfa5`), and the final shifts' numbers are in the limitations below.

Each fix above is a dated note in [v4_2_cell.md](v4_2_cell.md), written before any lock. The stages the first two touched (at `d8505b0` and `e839518`) were voided and rerun in full, never patched. The stage the third voided (at `4a1e48c`; the fix `2faa0e4`) was rerun at `d832398`, and the bug hunt's fixes above voided that rerun; the next rerun, at `a819b22`, was voided after it had started by the three follow-ups above. The stage was then rerun in full at `242ca0d`, whose fits the cell lock (`27b1b08`) names.

**v4.1** (an electronics test cell: the Panda on its rail tends three testers, a lid, a drawer and a pneumatic one; keyed 40 × 40 × 60 mm sensor modules go into tight test nests). Two learned skills, three seeds each, at most three development rounds, each one-shot set run once after a lock commit:

| v4.1, held-out one-shot sets | Learned (3 seeds) | Best script | Naive script | Targets |
|---|---|---|---|---|
| **Insertion** into unseen nests, 600 per seed (`insertion_final_v1`); pure PPO, no demonstrations | **99.7 %** (596 / 600 / 598); 0 nests over the 50 N limit | Force-guided search **80.5 %** | Straight-down 48.7 % (277 nests damaged) | I1 ≥ 95 % per seed, I2 beat straight-down, I3 success not below the search: **met**; I3 ≥ 40 % less time: **missed** (6.3 against 8.7 s, 27.6 % less); I4 median force no higher: **missed** (15.3 against 12.7 N) |
| **Door** on tester lids and drawers from any hand-over, 400 (`door_final_v2`); clone of a mixed teacher, then PPO | **98.3 %** (389 / 397 / 394); 59 steps; 17.5 N | `feel_v2` 98.5 %; 146 steps; 21.6 N | Camera 61.8 % | D1–D4 (per seed and per cell, beat camera, within 2 points of `feel_v2` and ≥ 20 % faster, no more force, slams ≤ 1 %): **all met** |
| **The cell**, learned against scripted, 6 held-out shifts of 30 modules (`v41_cell_final`) | **55.4 / 60.4 / 60.0** [judged modules](#terms-used-in-the-results) per hour; 0 / 0 / 1 not tested | Scripted cell 47.7 per hour; 4 not tested | Straight-down cell 42.0; 31 not tested | C1 higher throughput, C2 no more untested: **met by every seed**. The learned door is far rougher than the script in the cell (median peaks up to 120 N, single moves up to 308 N, against 3–15 N), reported, not fixed |

Every learned insertion failure is a timeout, on nests where the camera was furthest off; none damaged a nest. Both actors share the cell's release-and-retract (about 3.4 s of every insertion), which is most of why the 40 % time bar was out of reach: without it, the learned insertion lets go in 47.7 % less time than the search (a secondary measure on the development set). The retrained door forgot some of v4.0's lids (D5, reported). Details in [Limitations](#limitations), [results.md](results.md#v41-an-electronics-test-cell-a-learned-insertion-and-the-door-on-testers), [v4_1_targets.md](v4_1_targets.md).

![v4.1: one tight insertion three ways, straight-down, a force-guided search and the learned policy](figures/v41_short.gif)

*v4.1 (`scripts/record_v41_short.py`): the same keyed sensor module and the same tester nest (0.38 mm clearance, the camera's estimate of the nest 0.37 mm off), three ways. Straight-down pushes until it damages the nest (89 N against a 50 N limit); the force-guided search script seats it in 8.4 s; the policy learned by PPO alone seats it in 6.3 s. Then the learned door opens a tester drawer. The episodes come from the development sets, chosen by a rule written into the script (a typical damage force and typical times for each actor), not picked by eye. The learned insertion runs on its own compliant controller; the search on 20 Hz force regulation. [Full video](https://github.com/Abdullah-Muz/polypanda/releases/tag/v4.1).*

**v4.0** (a learned door for unseen benchtop machines on a rail line; every machine draws its slide direction, travel, friction, damping, closing spring, handle placement, latch speed and pose, none observed). Behaviour cloning of a feel script, then PPO, five development rounds, three seeds; the one-shot set run once after a lock commit:

| v4.0, 400 unseen machines (`door_final_v1`) | Learned door (3 seeds) | Feel script | Camera script | Script for one machine | Target |
|---|---|---|---|---|---|
| Success | **99.6 %** (400 / 398 / 397) | 98.2 % | 45.8 % | 17.2 % | T1 ≥ 95 % per seed, ≥ 90 % per cell: **met**; T2 beat the camera script: **met** (p ≈ 1e-192) |
| Median steps to success | **49** | 177 | 187 | 152 | T3 within 2 points of the feel script and ≥ 20 % faster: **met** |
| Median peak force; slams | 30.9 N; 1 / 2 / 3 of 400 | 25.6 N; 0 | 19.7 N | 8.8 N | T4 force no higher than the feel script: **missed**; slams ≤ 1 %: met |
| In the line's full cycle, machines running of 100 (door handed over at its trained start, T5b) | **96 / 96 / 94** | 94 | 40 | | reported, no bar: level with the feel script (p = 0.29), cycle 31 against 45 s |

The line first handed the door over from too high (T5: 63–74 % running), a weakness the door test alone could not show; both line runs are reported. [results.md](results.md#v40-a-learned-door-for-machines-it-has-not-seen), [v4_targets.md](v4_targets.md).

![v4.0: the learned door and a feel-based script tend the same unseen machine](figures/line_door_v40.gif)

*v4.0 (`scripts/record_line_door.py`): the robot drives along its rail to a machine it has never seen (here its lid slides left, against a closing spring), opens the lid, loads the raw part and closes it; the machine starts. Left: the learned door (PPO, seed 0). Right: a well-written feel-based script. Only the door differs; driving, picking and loading are the same scripted code. [Full video](https://github.com/Abdullah-Muz/polypanda/releases/tag/v4.0).*

<details>
<summary><b>Earlier releases, v1–v3.2:</b> cube pick-and-place, the work-order cell and recovery from knocks</summary>

**v3.2** (new held-out sets that run the grasp through the cell's own pick, one upright cube per case, every seed judged separately). One grasp round aimed at seed 0's knock-overs. Its last allowed round, `grasp_anypose9`, missed seed 0's floor bar on the development sets, so **the v3.2 grasp target is not met**. The cell uses it from v3.2 on all the same: a post-hoc decision, made after the development results. The one-shot sets were then run once on it:

| v3.2, `grasp_anypose9`, per seed 0 / 1 / 2 | Result | Bar |
|---|---|---|
| Upright cube on the belt, turned up to ±15° | **100 / 100 / 100 %**, none knocked over (v3.1 97.5 / 100 / 100 %, 5 knocked over; p = 0.063) | ≥ 99 %, ≤ 1 knocked over: met |
| Upright cube on the floor near the base, turned −45..+45° | **94.5** / 100 / 100 %; seed 0's −45..−35° bin 14/23 (v3.1 89.5 / 100 / 100 %, p = 0.021; scripted 100 %) | ≥ 95 %, no 10° bin under 85 %: **missed** (seed 0) |
| The same floor cases, size ×0.85–1.15 | 94.0 / 100 / 100 %, gap −0.2 points (v3.1 81.5 / 99.5 / 99.0 %, p = 4e-6) | within 5 points: met |
| Lying cubes, v3.1's one-shot set | **98.3 %** (v3.1 97.8 %, p = 0.65) | no significant drop: met |
| The final cell run, all orders: the v3.2 cell against the v3.1 cell (held-out suite of 200 orders) | **91.5 %** against 85.7 % (47 / 12, p = 5e-6); seed 0 89.5 against 71.0 %, seeds 1–2 level | significantly more (p < 0.05): **met** |
| Recoverable knocks without spares, D1 / D2 / D3 | 96.2 / 95.8 / 92.3 % | 90 / 85 / 80 %: met |
| Orders with no knock | v3.2 cell **99.3 %** (v3.1 cell 92.0 %); without spares 98.7 % | 99 %: **missed** without spares (one order short) |

The belt is fixed on every seed. Seed 0 still fails on standing cubes near the base turned close to −45°, where the scripted pick does not. The stand-up was not retrained, so the v3.2 cell pairs v3.1's stand-up with a grasp it was not trained after. [results.md](results.md#v32-a-grasp-round-for-the-cells-picks), [v3_2_targets.md](v3_2_targets.md).

![v3.2: the same belt cube, picked by v3.1's grasp and by v3.2's](figures/pick_compare_v32.gif)

*v3.2 (`scripts/record_pick_compare.py`): the same staged belt cube, picked by the cell's own pick with v3.1's grasp (left) and v3.2's (right), seed 0. Cases 58 and 190 of the one-shot belt set `grasp_belt_final_v1`, chosen to show the difference: they are 2 of the 5 cubes (of 200) v3.1's seed 0 knocked over there; v3.2 knocked over none. Both grasps are PPO policies. [Full video](https://github.com/Abdullah-Muz/polypanda/releases/tag/v3.2).*

**v3.1** (Milestone 11; fresh one-shot sets and a new held-out suite of 200 orders, 3 seeds). Both recovery skills were retrained with a randomized cube size, and a hand-written rule that clears clutter was tested against the best rule:

| v3.1 | Result | Target |
|---|---|---|
| Grasp a cube lying on its side (PPO) | **97.8 %** on a fresh one-shot set (v3.0 95.5 % on the same cases, p = 0.034; scripted 84.5 %); size varied 96.7 % | 85 %: **met** |
| Stand a held cube upright beside towers (PPO + turn chooser, shield, re-planning) | **90.0 %** (v3.0 88.2 %, p = 0.2; scripted 90.5 %, p = 0.81); size varied 88.3 % (v3.0 76.8 %) | 90 %: **met** |
| The cell with 2 spares and a deadline: clear rule against the best rule, knocked orders | **86.0 %** vs 86.5 % (p = 0.84): the clutter went, but more orders ran late | significantly better: **missed** |
| Recoverable knocks without spares, D1 / D2 / D3 | **90.6 / 89.2 / 89.8 %** (v3.0 cell on the same orders: 94.8 / 79.5 / 88.2 %) | 90 / 85 / 80 %: met |
| Orders with no knock | 95.4–96.3 % (v3.0 cell: 96.3 %), every miss on seed 0 | 99 %: **missed** |
| All orders, the v3.1 cell | **87.0 %** (v3.0 cell 81.5 %, scripted 82.0 %, no recovery 21.5 %) | |

Seed 0's new grasp knocks over upright cubes in the cell (2.0 % on the belt, 16 % on the floor), traced to the cube's rotation relative to the hand. Seeds 1 and 2 almost never do, and on them the v3.1 cell completes 93.5 % of all orders. [recovery.md](recovery.md#v31-milestone-11-new-skills-and-clearing-clutter), [v3_2_candidates.md](v3_2_candidates.md).

**Recovering from knocks** (Milestone 10, v3.0; 200 held-out orders, each with one knock or none, 3 seeds). The cell reads its towers as they stand, notices a knock and rebuilds with learned skills only: PPO grasp (now also of cubes lying on their side), PPO stand-up and PPO place. Knocks that no robot could recover (a cube out of reach or leaning on something; about a third of them) are run and reported, but the targets count the recoverable ones:

| Knock, recoverable orders completed | Target | **Learned skills** | Scripted skills |
|---|---|---|---|
| One cube falls (D1) | ≥ 90 % | **93.2 %** (218/234) | 96.2 % |
| Part of a tower falls (D2) | ≥ 85 % | **87.5 %** (28/32) | 8/8 |
| The whole tower falls (D3) | ≥ 80 % | **91.5 %** (75/82) | 86.7 % |
| All 200 orders, every knock | | 77.5 % | 78.5 % (paired p = 0.58) |

| New in v3 | Result |
|---|---|
| Grasp a cube lying on its side (PPO) | **84.8 %** on a one-shot set (target 85 %; scripted 84.0 %) |
| Stand a held cube upright beside towers (PPO + a learned turn chooser, a sliding safety shield, re-planning) | **87.7 %** on a one-shot set (target 90 %; scripted 93.0 %) |
| Learned recovery planner: rescue a fallen cube or call a spare, against a deadline | symbolic cell **94.3 %** vs the best of 32 hand-written rules 92.5 % (p < 1e-29); physics cell **86.2 %** vs 88.3 % (p = 0.08): a sim-to-physics gap, [explained](recovery.md#the-planner-in-the-physics-cell-g-a-sim-to-physics-gap) |

![The v3 work-order cell: a tower knocked over and rebuilt with learned skills](figures/recovery.gif)

*v3 (`scripts/record_recovery.py`): tower B is knocked flat the moment it is complete. The cell notices, moves the fallen cubes clear of the other towers, stands the lying ones upright and rebuilds the tower. Grasping, standing up and stacking are PPO policies; the recovery decisions shown in the robot's log, the swings between stations and the drop into the reject bin are scripted. The knock was chosen for the demo; everything after it is the cell's own. One cube landed leaning, which the grasp is not trusted with, so it is left alone and a blue cube from the belt takes its place. [Full video](https://github.com/Abdullah-Muz/polypanda/releases/tag/v3.0) · the v2 cell: [workcell.gif](figures/workcell.gif).*

**The work-order cell** (Milestone 9; 200 held-out orders per configuration, 3 towers of 1–4 cubes each). Grasp and place are PPO policies. The planner, the moves between stations, the descent to the stack, the finger gates, the IK and the grasp assist are scripted:

| Grasp and place | Layer 1: cubes arrive in a buildable order | Layer 2: random order, surplus cubes, 3-slot buffer |
|---|---|---|
| **Learned (PPO), stacking place v3 aimed at the fixture** | **599/600 orders = 99.8 %** (99.1–100 %) | **595/600 = 99.2 %** (98.1–99.6 %) |
| Learned (PPO), stacking place v1 | 599/600 | 587/600 = 97.8 % |
| Scripted (baseline) | 200/200 | 200/200 |

The learned grasp was trained once, on a plain table in front of the robot. It runs at the conveyor and the buffer through station frames, unchanged: 2010 of 2010 picks per seed in Layer 2. Every failed order is a 4-high tower that, in the cases replayed, crept out of tolerance in the simulator after a placement a few millimetres off.

**Pick-and-place** (Milestone 8; 200 held-out scenes: random cube pose, random target, from the home pose):

| System | Success | Time to placed |
|---|---|---|
| **Fully learned chain**: PPO grasp, transport and place; scripted supervisor | **88.5 %** (85.7–90.8 %); best seed 96.0 % | 7.5 s |
| v1.0 system: PPO grasp (joint actions), scripted transport and place | 89.0 % (paired p = 0.84) | |
| All scripted (baseline) | 100 % | 12.4 s |

**Each learned skill against its scripted baseline:**

| Skill | Learned (PPO, 3 seeds) | Scripted baseline |
|---|---|---|
| Reach and hold a 3-D target | **100 %**, 1.5 mm | IK 100 % |
| Grasp any cube pose, lift 5 cm (hand motion) | **91.3 %**; whole table 85.0 %; among other cubes 84.7 % | 100 % |
| Transport a held cube to a 3-D goal | **90.2 %** | 92.0 % (p = 0.16) |
| Stand a cube upright on a table target | 95.1 %; **99.5 %** inside pick-and-place | 97.5 %; 100 % |
| Set a cube on a tower or a buffer slot (in the cell, stacking v3) | **4543/4545** placements in Layer 1, **5369/5373** in Layer 2 | scripted cell: every order |

</details>

## What I learned

**In v4.2** ([v4_2_targets.md](v4_2_targets.md)):

1. **Measure a skill by the skill that comes next.** The pick's round 2 priced the height of the module in the hand toward -1.0 mm, where the insertion's training grasps sit, and that moved seed 1's grasps on two testers from +2.1 mm, where they inserted, to -3.6 mm, where the insertion fails. Round 3 priced only a band, and on the final set seed 0 still held all 300 the right way round, but it missed on the insertion from its grasps (K2, so its verdict is a miss), a failure the pick's own reliability measure does not show. The unload's round 2 repeated the lesson: two seeds met its own reliability bar on development, but replayed into the locked place, their hand-offs (4–8 mm off-centre along the fingers) cost it at least 80 of 312 places. Round 3 then priced the hand-off's centring in training and gated its pilot on it: the last pilot stayed reliable and 1.5 s faster on its training-stream probes, but in the cell's belief it still handed modules over 1.7 and 2.9 mm off-centre along the pads (medians, against a 0.5 mm bar), so no round-3 seed was trained and the unload stays scripted. The cell showed it again for seeds 0 and 1: after the learned pick, the learned insertion seated 94.9 / 91.0 / 92.1 % first time, against 98.9 / 99.4 / 91.6 % after the scripted pick in the same cell, and in the cell with seed 1's pick, which met K2 on its one-shot set, the insertion failed 26 times over the 50 N limit in the six final shifts, against none over 50 N (1 failure in all) with the scripted pick.
2. **The learned place and pick bought their time with force.** On their one-shot sets the place and the pick are each 1.45–2.35 s faster than speed-matched scripts at the same speed limits, and neither meets its lower-force target: the place's p90 tray force is 1.7–1.9 times the script's, and the pick's median peak force 1.9 times. The rewards priced time and the 50 N damage limit, not the force in between, so PPO spent that force on speed.
3. **A policy finds the gaps in its judge.** The cell's inspection rule read any white in the window as a label, which a white finger or the robot's links could supply (192 of 300 perturbed presentations without the label wholly in view), so a geometric condition was added before training. A later presentation pilot captured with its command far ahead of a still-moving arm, and gained by failing early, until the env was amended.
4. **A held-out set covers what the training feeder covers.** The pick never saw a module a quarter turn round on the belt, because the cell's feeder never presents one. On the stretch set, seed 1 held none of those modules.
5. **Judge what a skill adds, not the cell it joins.** The v4.2 cell judged more modules per hour than the fully scripted cell for every seed (63.7 / 66.2 / 66.2 against 54.7), but the same cell with only v4.1's learned door and insertion judges 56.4 / 67.7 / 62.9. With the learned pick and place, each 1.45–2.35 s faster than its script alone, the v4.2 cell differs from it by +7.3 / −1.5 / +3.3 per hour, within the six shifts' noise for every seed; left out one at a time, neither is shown to move the cell, and for seed 1 the learned pick costs it (4.9 per hour, its paired interval −8.95 to −0.68 below 0). For seeds 0 and 1 these comparison cells carry the disclosure of 2026-12-20 ([Limitations](#limitations)): if it lowered their rates, the true C4 and the learned pick's C5 there would be lower, and seed 1's pick cost larger. Measured only against the fully scripted cell, the new skills would have taken credit for v4.1's work for seeds 1 and 2, where the v4.1-style cell's lead over the fair cell is larger than the v4.2 cell's difference from it; the v4.1-style and leave-one-out cells, fixed before the shifts ran, kept the comparison honest.

<details>
<summary>More v4.2 lessons</summary>

1. **Measure the ceiling before training.** Under the shared speed limits the presentation's best possible gain was about 0.40 s, under its 0.5 s bar, so a tie was the best verdict open to it. It was trained anyway, to make every motion learned. Its first pilot's reward measured the base's swing the short way, into a joint limit, and the policy sat there (0 of 60). After three pilots it stays scripted.
2. **A pilot that reads the development set is a round.** The unload's first one-seed run was read on its development set, against the rule that [pilots](#terms-used-in-the-results) use the training stream only, so it was counted as round 1 of 3. The unload's later lock rules were each committed before any number they judge existed.
3. **Give the learned and the scripted actor the same information.** A code read before any cell shift found that a learned grip recorded no in-hand belief. After a learned unload, the locked place would then have been handed the module's true place in the hand, while the scripted cell's place worked from its grasp's belief. Learned grips now record the belief as scripted grasps do. I approved the fix before the cell's development stage.
4. **A fix that misses its bar is still a miss.** The cell-side clamp of the learned place's input cut the place-gap replay's loss from 101 / 191 / 128 to 29 / 97 / 63 of 312 places, against the same input unclamped. It still missed the bar fixed before it ran, for every seed. It was adopted after the data were seen, and is reported as both: adopted, and a miss.
5. **A curriculum's rule for moving on can stall it.** The unload's first round-2 pilot raised its start height only when 70 % of its held and hover starts together succeeded, the easy held starts included. As the height grew, the held starts' share fell, so the bar the hover starts had to clear rose from about 0.1 to about 0.6. With the wrist part-turned at low starts, the curriculum stalled at 25–38 mm for about 1.6M steps and scored 0 of 60 at every validation. The second pilot raised on the hover starts' own rate (0.5) and turned the wrist only from 50 mm up. It reached the carry start by 785k steps.
6. **At a constant learning rate, the final checkpoint lands wherever the last updates left it.** The policy that counts is each seed's final checkpoint. In the unload's round 2, seed 1 scored 55 of 60 on validation at 1.9M steps and 49 at its final 2.0M, and seed 0 dipped to 44 of 60 at 1.8M, between 56 and 58. Round 3 decayed the rate to zero over twice the steps, so by a rate-times-steps measure its total budget equals round 2's.

</details>

<details>
<summary>Earlier lessons (v1–v4.1)</summary>

**In v4.0 and v4.1** ([v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md), [v4_1_targets.md](v4_1_targets.md)):

1. **If every clumsy try scores worse than doing nothing, PPO learns to do nothing.** In the first insertion round every seed learned to hold the module above the nest and never touch it. Hovering was not the best outcome, but each unskilled way of touching the nest scored far below it, and random motion never reached the nest. Round 2 changed the setup, not the task, and still used no demonstrations: starts near the nest that move up as the policy succeeds, a compliant layer so a clumsy touch is not damage, a release that counts only near the nest floor, and a reward for progress toward the seated pose. Then PPO learned it.
2. **A clone copies the moves, not the timing.** Cloned from the feel script, the door copied its actions closely but never let go of the handle: the script times its release by internal counters the policy cannot see. A mixed teacher (each seed's own v4.0 policy where it succeeds, the script only where it fails), then PPO, fixed it.
3. **Read what a label means, not what it says.** The evaluator's `not_released` meant "the hand never let go", seated or not. I read it as "seated but not released" and wrote that into the results; A closer look at the stretch-set failures showed none had been seated; the correction stands in the targets doc beside the struck-out sentence. Separately, an independent fact-check of the drafts caught several other errors.
4. **The full system shows habits the test sets hide.** The door met all its targets on 400 drawn hand-overs, its force bar included. The cell hands it over from the same few poses every time, and there each seed repeated its own habit, pushing far harder than the feel script.
5. **A miss stays a miss, even when the cause is outside the policy.** The shared release-and-retract takes about 3.4 s of every insertion, which put the 40 % time bar nearly out of reach. The bar was kept and the miss reported (27.6 %), with the fairer measure beside it: the learned insertion lets go in 47.7 % less time than the search.

**In v3.1** ([recovery.md](recovery.md#what-i-learned-v31)):

1. **Removing a mechanism is not the same as winning orders.** The clear rule took the clutter away from the towers, and failed places fell by 40 %. But failed places were mostly retried anyway, and clearing cost time, so completed orders did not move.
2. **Test a skill where it will run, seed by seed.** The new grasp met its one-shot target easily, yet one seed of three knocks over rotated upright cubes in the cell, a situation the one-shot set does not cover.
3. **Train on what the task varies.** Randomizing the cube size cut the stand-up's size loss from 14 points to 4, and cost the grasp nothing on lying cubes.

**In v3.0** ([recovery.md](recovery.md#what-i-learned)):

1. **Measure the physical ceiling before setting a target.** About a third of knocks cannot be recovered by any robot: cubes land out of reach or leaning on each other. Targets over all knocks would have measured the dice, not the robot.
2. **Check for headroom before training a planner.** Twice, a search for the best possible decisions showed that hand-written rules were already near-optimal, first for routing and then for recovery. It changed what the planner was for, before any training was spent on it.
3. **Root causes were in the setup, not the algorithm.** The lying-cube grasp failed for three rounds because of observation statistics inherited from a warm start and a gripper too weak to hold a cube across its width. Neither was a reward or hyperparameter problem.
4. **Decompose a hard skill.** A stand-up policy that picked its own turn direction collapsed onto one direction and hit towers. A policy commanded which way to turn, a learned chooser for the command, a safety shield that slides the arm along obstacles and re-planning after stalls made it work.
5. **A simulator that matches the averages can still miss a mechanism.** The planner's symbolic cell reproduced every rate it was calibrated on, but not the clutter the planner's own choices left behind, and its edge vanished in physics.

**In v1 and v2:**

1. **The action interface mattered more than the reward.** PPO with joint increments never learned to carry a cube (0 %). With actions that move the hand, plus two fixes below, it carries at nearly the scripted level (90.2 % against 92.0 %), and the grasp improved most where the task was hardest. [cartesian_actions.md](cartesian_actions.md)
2. **Look at what the policy does before changing the reward.** Learned transport went from 0 % to the scripted level through three diagnoses: the wrist spinning, a policy mean stuck outside the action bounds (fixed by an action bound penalty), and carrying too fast.
3. **Exploration, not reward, was the grasping bottleneck.** Plain PPO learned to close on the cube but never to lift it. Starting 30 % of training episodes with the cube already in hand fixed it. [grasp_task.md](grasp_task.md)
4. **Episode design can teach the wrong skill.** Reach v1 ended episodes on success, so PPO learned to pass through targets (14.5 % held). Running every episode to the horizon with a hold reward fixed it. [reach_task.md](reach_task.md)
5. **A shaping cost must stay smaller than the failure it guards against.** Three stacking-place attempts never learned: an unbounded cost after release made losing the cube the cheapest outcome. [workcell.md](workcell.md#v3-reward-precision-as-well)
6. **A validation score covers the situation it was measured in.** In the cell, a deterministic place policy fed near-identical starts repeats the same 2–3 mm error. Aimed at the cube below, those errors added up into leaning towers (12 % of Layer 1 and 31 % of Layer 2 orders failed). Aimed at the fixture, the same policy became the best one: a fix in the supervisor, not in training. [workcell.md](workcell.md#v3-in-the-cell-a-root-cause-analysis)
7. **Seeds and validation noise decide conclusions.** One configuration produced grasp policies from 66 % to 94 %, and 30-episode validation picked "luckiest", not "best". Everything here reports 3 seeds and validates on 100 episodes. [generalization.md](generalization.md)
8. **Keep the scripted baseline honest and in view.** Learned policies interpolate; the IK grasp extrapolates (99 % just outside the training region against 58 %). For transport in Milestone 4, residual RL on the scripted carry changed nothing. [robustness.md](robustness.md), [transport_task.md](transport_task.md)

</details>

## How it works

Blue boxes are learned (reinforcement learning); grey boxes are scripted.

**The v4.2 test cell.** One visit to a tester. The robot opens doors with an empty hand, so each visit unloads the tested module first, then brings the next; while each test runs, it serves next the tester whose visit would free it soonest ([svf](#terms-used-in-the-results)). The v4.1 cell is the same visit with only the door and the insertion learned (and v4.1's own unload pull), serving the tester that has waited longest first.

```mermaid
flowchart TD
    N[choose the next tester<br/>shortest visit first] --> D[drive along the rail to it]
    D --> O[open the lid or drawer, hand empty<br/>learned door · tester C opens itself]
    O --> Q{a tested module inside?}
    Q -- yes --> U[unload it<br/>speed-matched compliant pull]
    U --> V[inspect on the fly<br/>its front turned to the vision camera]
    V --> SO{sort}
    SO -- "passed, no visible defect" --> P[set it in a 1 mm PASS-tray pocket<br/>learned place]
    SO -- "failed, or a visible defect" --> F[set it in the FAIL bin<br/>learned place]
    P --> FE
    F --> FE
    Q -- "no, it is empty" --> FE[fetch the next module from the conveyor<br/>scan its barcode]
    FE --> PK[pick it for insertion<br/>learned pick · one more try, then an operator]
    PK --> DB[drive back to the tester]
    DB --> I[seat it in the tight nest<br/>learned insertion · pure PPO]
    I -- "would not seat after its retries" --> RW([REWORK tray, not tested])
    I --> C[close the tester<br/>learned door]
    C --> T[45 s electrical test runs<br/>while the robot serves the next tester]
    T --> N
    classDef learned fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef scripted fill:#e5e7eb,stroke:#6b7280,color:#111827
    class O,P,F,PK,I,C learned
    class N,D,U,V,SO,FE,DB,T scripted
```

**How each learned skill is made.** The discipline every release follows: the bar is set before training, and the held-out result is run once. The round limit is fixed per release (3 in v4.1 and v4.2).

```mermaid
flowchart TD
    G[targets and rules committed before any training] --> E[environment and held-out sets generated and hashed<br/>training never sees the sets]
    E --> B[scripted baselines measured on the same episodes]
    B --> TR[train 3 seeds<br/>insertion: PPO alone · door: clone a mixed teacher, then PPO<br/>v4.2 skills: PPO alone]
    TR --> DV[evaluate on the development set]
    DV -- "a target missed, rounds left" --> RC[diagnose; change the recipe;<br/>commit the new config before it trains]
    RC --> TR
    DV -- "targets met, rounds used up,<br/>or I end the rounds" --> L[lock: policy files hashed and committed]
    L --> OS[one-shot run on the held-out set, once<br/>reported as it came, misses included]
    classDef learned fill:#2563eb,stroke:#1e40af,color:#ffffff
    class TR learned
```

**Inside the learned insertion.** The policy decides how to move and when to let go; a compliant layer under it keeps contact forces in check, as a real cell's force control would.

```mermaid
flowchart TD
    OBS[what the policy senses: its arm, wrist force and torque,<br/>a camera estimate of the nest about 1 mm off] --> POL[PPO policy, 20 Hz<br/>hand motion, wrist turn, when to let go]
    POL --> CL[compliant action layer<br/>stops advancing down at 15 N, backs off above 30 N,<br/>a 500 Hz reflex holds the arm above 35 N,<br/>slow zone near the rim]
    POL -- "opens the hand" --> RI{within 3 mm of the nest floor?}
    RI -- "no: keeps holding" --> CL
    RI -- yes --> RR[release and retract at the cell's speed]
    CL --> SIM[MuJoCo simulation of the Franka Panda]
    SIM --> OBS
    classDef learned fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef scripted fill:#e5e7eb,stroke:#6b7280,color:#111827
    class POL learned
    class CL,RI,RR scripted
```

<details>
<summary><b>Earlier systems:</b> the v4.0 machine-tending line and the v3 work-order cell</summary>

**v4.0: machine tending on a rail line.** The learned door opens and closes benchtop machines it has never seen; everything else in the cycle is the line's scripted code.

```mermaid
flowchart TD
    R[drive along the rail to the machine] --> H[lower the hand to the door's start<br/>from the T5b run on]
    H --> O[open the lid<br/>learned door]
    O --> PK[pick the raw part]
    PK --> LD[load it into the machine]
    LD --> C[close the lid<br/>learned door]
    C --> M([machine running])
    classDef learned fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef scripted fill:#e5e7eb,stroke:#6b7280,color:#111827
    class O,C learned
    class R,H,PK,LD scripted
```

**v3: the work-order cell, with recovery from knocked-over towers** ([recovery.md](recovery.md)).

```mermaid
flowchart TD
    I([conveyor]) --> G[GRASP<br/>learned]
    G --> P{planner}
    P -- "a tower needs it next" --> T[PLACE on its tower<br/>learned]
    P -- "needed later, slot free" --> B[PLACE in the buffer<br/>learned]
    P -- "surplus or buffer full" --> R[reject bin]
    B -. "when its tower is ready" .-> G
    T --> C{tower check after a knock<br/>and at the end of the order}
    C -- "every tower stands" --> D([order done])
    C -- "a tower collapsed" --> Q{rescue, spare or clear?<br/>recovery rule}
    Q -- "rescue: lying, or near a tower" --> S[clear the towers, stand lying cubes up<br/>GRASP + STAND-UP, learned]
    Q -- "rescue: upright, clear of towers" --> RB
    S --> RB[REBUILD: each missing cube is<br/>grasped and stacked again]
    RB --> G
    Q -- "clear: within 6 cm of a tower" --> X[to the reject bin<br/>GRASP learned, drop scripted]
    X --> R
    Q -. "spare: called up the belt" .-> I
    classDef learned fill:#2563eb,stroke:#1e40af,color:#ffffff
    classDef scripted fill:#e5e7eb,stroke:#6b7280,color:#111827
    class G,T,B,S learned
    class P,C,Q,R,X scripted
```

*When a tower is knocked over, the cell rebuilds it. The knocked tower's missing cubes count as needed again, and each rescued cube (or its spare) goes back through the grasp and the planner like a new arrival, so the tower is stacked again in recipe order. The recovery rule is asked only when the order has spares left. Without spares, the cell rescues every cube it can, and an order with a cube it cannot rescue fails. v3.1's rule is v3.0's best rule with one change: a cube it would leave for a spare is first taken to the reject bin when it lies within 6 cm of a tower that still needs cubes, because cubes left there made later placements on that tower fail about 1 time in 5. It removed that clutter, but did not complete more orders (see Results).*

</details>

- **One environment per skill**, each with its own observations, success checks and gates. Skills trained in front of the robot run at any station through **station frames**: the scene is rotated into the frame the skill was trained in, and its hand motions are rotated back. [workcell.md](workcell.md)
- **Transitions are verified predicates, never timers.** A grasp counts only with both fingers in contact and the cube lifted and not slipping. In pick-and-place, switching on timers instead costs 18 points. [pick_and_place.md](pick_and_place.md)
- **Pick-and-place** runs under a finite-state-machine supervisor with verified handoffs, exact physics-state transfer between skill environments, and recovery (release, lift clear, return home, retry up to twice).
- **Disclosed simplification:** in the simulator a firmly held cube slides out of the fingers during long carries, whatever the grip settings. In the cell, a verified grip is therefore welded to the hand while carrying, for learned and scripted skills alike. [workcell.md](workcell.md#grasp-assist-a-disclosed-simplification)

## Quickstart

Requires Linux (developed on Ubuntu 24.04 under WSL2), git and [uv](https://docs.astral.sh/uv/). No GPU needed.

```bash
git clone https://github.com/Abdullah-Muz/polypanda.git
cd polypanda
scripts/fetch_assets.sh                  # pinned MuJoCo Menagerie Panda model
uv sync                                  # Python 3.12 from uv.lock (CPU PyTorch)
uv run python scripts/verify_install.py  # versions, model contract, headless stepping
uv run pytest                            # test suite (about 9 min on CI)
scripts/fetch_models.sh                  # trained policies from the GitHub Release (checksummed)
```

`scripts/fetch_models.sh` downloads the v4.2 release's model archive, `polypanda-models-v4.2.tar.gz` (365.7 MB), checks its sha256 and unpacks its runs into `runs/`. As v4.1's did, it holds every run behind a reported result; runs stopped before a final model are there as config and validation history only. It also holds every earlier run: every file of v4.1's archive, which held every run from v1.0 to v4.1, is in it unchanged (the commands below that name a `run:` need them).

Watch it (opens the MuJoCo viewer, so it needs a display; under WSL2 that is WSLg):

```bash
uv run python scripts/view_test_cell.py                  # v4.1: the test cell runs a shift, scripted
uv run python scripts/view_test_cell.py --door run:runs/door_v3_ppo_r3_seed0@final --speed 2
    # the same cell with the learned door on testers A and B (the viewer's insertion is a script:
    # --insertion search or straight_down); --static only shows the cell
uv run python scripts/view_insertion.py --actor search   # v4.1: one insertion in slow motion, the
    # search on the viewer's default development episode; --actor straight_down damages this nest
    # (--index picks another episode). The viewer runs
    # the insertion env's default setup, not the learned policy's own controller, so to see the
    # learned insertion as it was evaluated, record the video below
uv run python scripts/view_workcell.py --recover --jitter --pick run:runs/grasp_anypose6_seed1 \
    --place run:runs/place_stack_v3_seed1 --standup run:runs/standup_round12_seed1
    # v3: press K to knock the next tower, and watch the cell rebuild it (--auto-knock: one per order)
uv run python scripts/view_workcell.py --replay 15 --orders-seed 20261203 --recover \
    --disturbances eval_sets/disturbance_suite_v2.json --spares 2 --slack 1.5 \
    --recovery-planner clear-rule --pick run:runs/grasp_anypose6_seed1 \
    --place run:runs/place_stack_v3_seed1 --standup run:runs/standup_round12_seed1
    # replay any evaluated order exactly: here the v3.1 cell on a held-out order whose whole
    # tower falls; it clears one cube from beside a tower and finishes in time
uv run python scripts/view_workcell.py --mixed --jitter \
    --pick run:runs/grasp_cart_seed2 --place run:runs/place_stack_v3_seed2   # the cell, learned
uv run python scripts/view_workcell.py --mixed                              # the cell, scripted
uv run python scripts/demo_pickplace.py --grasp run:runs/grasp_v2yaw_seed1   # pick-and-place
```

Reproduce a headline number. By default the evaluators write into `results/`, over the committed result files, and every result recorded after that says the tree was dirty. Pass a path git does not track instead: `--out /tmp/polypanda/<name>.json` for `evaluate_insertion.py`, `evaluate_door.py`, `evaluate_recovery_planner.py` and `run_test_cell.py`, `--out-dir /tmp/polypanda` for `evaluate_cell.py` and `evaluate_pickplace.py`. `time_to_release.py` has no such option (it writes `results/v4/insertion/time_to_release/`); `git restore results/` puts the committed files back. Each command's time, measured once on a 16-thread CPU that was busy with other jobs: the insertion evaluation about 3.5 min, the door about 35 s, the recovery planner about 80 s, the test cell about 13 min.

```bash
uv run python scripts/evaluate_insertion.py --policy run:runs/insertion_ppo_r2_seed0 \
    --set eval_sets/insertion_dev_v1.json    # v4.1 insertion, one seed, its final checkpoint,
    # deterministic; --policy search or straight_down for the scripts on the same episodes
uv run python scripts/evaluate_door.py --policy run:runs/door_v3_ppo_r3_seed0@final \
    --set eval_sets/door_dev_v2.json         # v4.1 door, one seed; --policy feel_v2 or camera
    # (the one-shot sets, insertion_final_v1, insertion_stretch_v1 and door_final_v2, were run once
    # after a lock; evaluate_insertion.py refuses them without --one-shot)
uv run python scripts/time_to_release.py run:runs/insertion_ppo_r2_seed0 3   # v4.1: time until
    # the module is let go, without the shared retract, on insertion_dev_v1 (3 parallel jobs;
    # the search: time_to_release.py search 3)
MUJOCO_GL=egl uv run python scripts/run_test_cell.py --n 30 --seeds 1 2 3 --testers planned \
    --learned 0 --jobs 3                     # v4.1: the learned cell (seed 0's locked door and
    # insertion) on development shifts 1-3; the scripted cell: --door feel_v2 --insertion search
    # in place of --learned 0 (an existing result file is kept: --out another file, or --force)
uv run python scripts/evaluate_cell.py --mixed --recover \
    --disturbances eval_sets/disturbance_suite_v2.json --seed 20261203 --n 200 \
    --pick run:runs/grasp_anypose6_seed1 --place run:runs/place_stack_v3_seed1 \
    --standup run:runs/standup_round12_seed1 \
    --spares 2 --slack 1.5 --recovery-planner clear-rule        # the v3.1 cell, one seed
uv run python scripts/evaluate_cell.py --mixed --recover \
    --disturbances eval_sets/disturbance_suite_v1.json --pick run:runs/grasp_anypose5_seed1 \
    --place run:runs/place_stack_v3_seed1 --standup run:runs/standup_round11_seed1  # v3.0 recovery, one seed
uv run python scripts/evaluate_recovery_planner.py runs/recovery_planner_seed{0,1,2}   # v3 planner, symbolic
uv run python scripts/evaluate_cell.py --mixed \
    --pick run:runs/grasp_cart_seed1 --place run:runs/place_stack_v3_seed1  # Layer 2, one seed
uv run python scripts/evaluate_pickplace.py --grasp run:runs/grasp_cart_seed1 \
    --transport run:runs/transport_slow_seed1 --place run:runs/place_cart_seed1  # learned chain
uv run python scripts/diagnose_cell_order.py --pick run:runs/grasp_cart_seed1 \
    --place run:runs/place_stack_v3_seed1 --mixed --index 59 --watch A  # replay one order
uv run python scripts/train.py --config configs/place_stack_v3_cartesian_ppo.yaml --seed 0
```

Every result file in [`results/`](../results/) records the git commit (and whether the tree was clean), package versions and the evaluation set's digest.

v4.1's final cell, its scoring and its video:

```bash
bash -l scripts/final_cell_v41.sh --all-policy-seeds --with-straight-down
    # the record of how the final shifts (1001-1006) were run, once, from the clean cell-lock
    # commit with MUJOCO_GL=egl: the scripted cell, the learned cell of each seed and
    # straight-down. Not for rerunning: it refuses once results exist, and it is written for the
    # author's machine (its repository path and memory checks); --dry-run checks its guards and
    # prints the plan, running nothing
uv run python scripts/v41_cell_report.py   # scores the final shifts (C1, C2, C3) as fixed before
    # their results existed
PYTHONPATH=scripts uv run --group media python scripts/record_v41_short.py \
    --out media/v41_short --gif              # the v4.1 short video: one insertion three ways
    # (the learned one in its own environment, as evaluated) and the learned door on a drawer
```

v4.2's clip:

```bash
MUJOCO_GL=egl PYTHONPATH=scripts uv run --group media python scripts/record_v42_clip.py \
    --out media/v42_learned_vs_scripted --seed 1 --look electronics --gif
    # the v4.2 clip at the top: needs the locked runs in runs/; --dry-run prints the episodes
    # the rule picks and the overlays' text, simulating and writing nothing
```

## How it is built

| Layer | Contents |
|---|---|
| Simulation | MuJoCo 3.16; Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at a pinned commit, never modified (scenes are composed in memory with `MjSpec`) |
| Control | position servos at 20 Hz; actions are joint increments or hand motions turned into joint targets by damped least-squares IK; v4.1's learned insertion adds its own compliant action layer with a 500 Hz contact reflex |
| Environments | Gymnasium envs per skill with versioned observation and action schemas, verified success predicates and gated finger actuation |
| Learning | Stable-Baselines3 PPO (and SAC for comparison) on CPU PyTorch; YAML configs; best checkpoint selected on a separate validation stream; warm starts with function-preserving input renormalization; a 5-network turn chooser trained on the stand-up policy's outcomes; behaviour cloning before PPO for the door (v4.0 and v4.1) |
| Supervision | finite-state machine for pick-and-place; greedy planner, station frames and scripted moves for the cell; a cell observer, closed-loop recovery, spares, and a symbolic cell calibrated on 18,000 logged skill attempts for the learned recovery planner |
| Evaluation | versioned held-out sets from dedicated random streams; Wilson intervals; exact McNemar tests; per-stage failure labels; a replay tool that logs and films any evaluation order |
| Engineering | `uv.lock`; Ruff; pytest; GitHub Actions CI; run metadata with git commit and schema checks on load |

| v4.1 module (in `src/polypanda/`) | What it is |
|---|---|
| [environments/insertion.py](../src/polypanda/environments/insertion.py) | `InsertionEnv`, the learned insertion's environment: seat a held keyed module in a tight test nest, with its episodes, observation, compliant action layer and reward ([insertion_env.md](insertion_env.md)) |
| [control/scripted_insertion.py](../src/polypanda/control/scripted_insertion.py) | the two frozen insertion baselines: straight-down and the force-guided search |
| [control/test_cell.py](../src/polypanda/control/test_cell.py) | the test cell's controller: pick, scan, drive, open, load, close, unload, inspect on the fly and sort, which tester to serve next, and the slots where a scripted or learned door and insertion plug in |
| [simulation/test_cell.py](../src/polypanda/simulation/test_cell.py) | the test cell's scene: the rail, the three testers, the conveyor, the barcode scanner, the vision station, the PASS tray, the FAIL bin and the REWORK tray |
| [evaluation/insertion.py](../src/polypanda/evaluation/insertion.py) | runs the scripts and the policies on the insertion sets' episodes |
| [evaluation/test_cell.py](../src/polypanda/evaluation/test_cell.py) | one shift of the cell and its KPIs (judged modules per hour, modules not tested, sort correctness, tester utilization), and the learned cell's locked policies |
| [perception/inspection.py](../src/polypanda/perception/inspection.py) | the barcode scan and the visual inspection: fixed colour thresholds on small, noisy rendered images |

| Docs | |
|---|---|
| [recovery.md](recovery.md) | v3: knocks and the physical ceiling, the lying-cube grasp and the stand-up, learned recovery, the symbolic cell, headroom gates, the learned recovery planner and its sim-to-physics gap; v3.1: the retrained skills, the clear rule and seed 0's grasp in the cell |
| [v3_targets.md](v3_targets.md), [v3_1_targets.md](v3_1_targets.md), [v3_2_targets.md](v3_2_targets.md) | v3, v3.1 and v3.2 targets as committed before the work, with dated amendments and every result as it came |
| [v3_2_candidates.md](v3_2_candidates.md) | the proposal behind v3.2, from the v3.1 diagnoses: grasp fixes and a cell-like pick check |
| [v4_plan.md](v4_plan.md), [machine_tending_candidates.md](machine_tending_candidates.md) | the v4.0 plan (a learned machine-tending skill for machines it has not seen, trained from demonstrations, then RL) and the candidates doc it builds on |
| [v4_targets.md](v4_targets.md), [door_env.md](door_env.md) | v4.0 targets as committed before training, every rule change and result as it came, and the lock; the door skill's environment |
| [v4_1_plan.md](v4_1_plan.md), [v4_1_targets.md](v4_1_targets.md) | v4.1, the electronics test cell: the plan, and the targets as committed before training, with every rule change, lock and one-shot result as it came |
| [insertion_env.md](insertion_env.md), [v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md) | the insertion skill's environment; why pure PPO's first round hovered above the nest, the industry research and the round-2 redesign that learned it |
| [pose_error.md](pose_error.md) | v4 sensing: how far off a simple simulated depth-camera estimate of a cube's pose is (1–3 mm), and why that does not make the scripted place fail |
| [workcell.md](workcell.md) | the work-order cell: grasp assist, station frames, buffer and planner, stacking place v1–v3, a root-cause analysis |
| [cartesian_actions.md](cartesian_actions.md) | hand-motion actions and the fully learned pick-and-place chain |
| [generalization.md](generalization.md) | wide-region and cluttered grasping, checkpoint selection |
| [reach_task.md](reach_task.md), [grasp_task.md](grasp_task.md), [transport_task.md](transport_task.md), [place_task.md](place_task.md) | each skill: task design, baselines, training, failure analysis |
| [pick_and_place.md](pick_and_place.md), [robustness.md](robustness.md) | supervisor, end-to-end evaluation, ablations, perturbation suite |
| [evaluation_protocol.md](evaluation_protocol.md), [results.md](results.md) | protocol and result tables |
| [model_cards.md](model_cards.md) | every published policy, its scope and limitations; from v3.2 the cell's grasp is `grasp_anypose9` (v3.1: `grasp_anypose6`) |
| [environment.md](environment.md), [control_design.md](control_design.md) | simulator setup, action interfaces |

## Limitations

**The whole project**

- **Simulation only.** Nothing here has run on a real robot, and no sim-to-real claim is made.
- **No policy reads images.** The cube skills observe the cube's position relative to the hand. The door and the insertion observe a simulated camera *estimate* (the true pose plus a drawn error, about 1 mm) and the forces on the hand.
- **A rigid grasp.** A verified grip is welded to the hand while carrying, for learned and scripted skills alike ([why](workcell.md#grasp-assist-a-disclosed-simplification)). Cell results therefore do not measure grip retention. In v4.1 the module cannot give in the fingers as it would on hardware, so jams in the nest are harsher than real.
- **A narrow world.** 4 × 4 × 6 cm cubes in v1–v3; in v4.1 one keyed 40 × 40 × 60 mm module and three tester kinds (a lid, a drawer, a pneumatic one); the Panda's standard parallel gripper and fixed stations throughout.
- **The cells are mostly scripted.** In the v3 cell, grasping, placing and standing cubes up are learned; the rescue, replace or clear decision is a hand-written rule (v3.0's learned planner did not beat it in physics), and routing, the recovery order, moves between stations and rejection are scripted. In the v4.1 test cell only the door and the insertion are learned: picking, driving, scanning, inspection, sorting and scheduling are scripts. In the v4.2 cell the pick, the insertion, the door and the place are learned. The unload (three development rounds, none locked), the presentation (stopped after three pilots), the choice of the next tester (svf), driving, scanning, inspection and the choice of tray are scripts. A scripted clamp sits on the learned place's in-hand input, and the slot's script sets down a module a learned place returns still holding.
- **Simulator effects set ceilings.** The gripper holds weakly in the simulator, and slightly offset stacks creep over minutes of simulated time: every learned failure traced in the v3 cell ends in that creep. Insertion clearances below 0.25 mm per side are not claimed: v4.1's Phase 0 found the simulator's contacts trustworthy only from 0.25 mm ([v4_1_plan.md](v4_1_plan.md#3-phase-0-result-tight-nests-in-this-simulator-2026-11-24)).
- **Each baseline is one script.** In v1–v3 the scripted baselines stay ahead (100 % in pick-and-place and in the cell). From v4.0 the learned door is level with a feel-based script and faster, and the v4.1 insertion seats more modules than the force-guided search. Each comparison is against scripts written for this project, not against an industrial controller.
<!-- Sources of the bullet's v4.2 sentence: docs/v4_2_cell.md sections 1, 7b' (c), 9 and 14 (v42-cell 50d5bc4); docs/v4_2_targets.md section 7. -->

**v3 and v4.0**

- **v3's own misses.** v3.0's two new skills fell just short of their targets (v3.1's retraining met them). Recovery decisions are still not learned: the v3.0 planner beat the hand-written rules only in the symbolic cell, and v3.1's clear rule did not beat the best rule in physics. Orders with no knock miss the 99 % bar. Seed 0's grasp is weaker in the cell: v3.2's round fixed its belt picks, not its floor picks near −45°.
- **v4.0's door** missed its force bar (30.9 against 25.6 N), and in the line it depended on where it was handed over (63–74 % of machines running from the line's first hand-over).

**v4.1**

- **The learned insertion missed its time and force bars.** It takes 27.6 % less time than the search, against a 40 % bar (I3; most of the gap is the release-and-retract both share, about 3.4 s of every insertion, but the miss stands). Its median peak force on the nest is 15.3 N against the search's 12.7 N (I4). It also runs on its own compliant controller while the search uses 20 Hz force regulation, so the two differ in more than the policy's choices.
- **Where the insertion fails.** Every learned failure is a timeout: when the camera's estimate of the nest is far off, the policy does not find the hole and lifts the module back up. These failures grow once the camera's error goes beyond the training range: on the stretch set, with the error drawn twice as wide, no seed failed on the 91 nests under 1 mm, but 11, 5 and 27 of the 47 nests at 3–5 mm failed (seeds 0, 1, 2; seed 2 seats 88.8 % of the whole stretch set).
- **The retrained door forgot some of v4.0's lids** (D5, reported): 373 / 387 / 391 of v4.0's 400 lids against v4.0's 399 / 394 / 400, mostly right-sliding lid opens.
- **In the cell, the learned door pushes far harder than the feel script.** The cell hands over from the same few poses every time, so each seed repeats its own habit there: on the final shifts, median peaks per kind of move up to 120 N and single moves up to 308 N, against 3–15 N medians for `feel_v2`, varying by seed; seed 1 slammed 13 times, and seed 0's door failed 10 moves ~~on one shift~~. Found in development and reported, not fixed: the hand-over was left unchanged. *Corrected 2026-12-19 (from `results/v4/test_cell/v41_cell_final/learned_seed0_planned_n30_seeds1001-1002-1003-1004-1005-1006.json`; the rest of this bullet is left as written): seed 0's 10 failed door moves were spread over four shifts, not one: 2 lid opens on tester A in each of shifts 1001-1003, and 4 on shift 1004 (2 lid opens on A at the shift's start, 2 drawer opens on B after a test there faulted). Each shift's failures blocked a tester for the rest of that shift (A in four shifts, B in one); seeds 1 and 2 failed none. 6 of the 10 were not the door's misses but a controller bug: the cell never released a tester's latch, so each of those attempts started against it (`never_touched`, 0 N; F1 of the v4.2 cell's bug hunt, ~~confirmed by replay~~). No number or verdict changes; [results.md](results.md#v41-an-electronics-test-cell-a-learned-insertion-and-the-door-on-testers) and [v4_1_targets.md](v4_1_targets.md) give the details in their dated corrections and notes.* *Corrected 2026-12-19, later the same day (an audit of the write-up; the text above is left as written):* that the 6 started against the latch is very likely, from replays outside the repository, as [v4_2_cell.md](v4_2_cell.md) section 21 says; it is not confirmed from committed data. The committed file shows only that each of the 6 was `never_touched` at 0 N, right after a failed open or a faulted test.
- **The cell's sensing is simple.** Its camera estimate of each tester's nest and handle is the true pose plus a drawn error, not a measurement from an image. The barcode scan and the inspection are scripted colour thresholds on small, noisy rendered images: a seen label stands for a good read (the bars are not decoded), small defect marks can be missed (escapes) and large flux residue can read as a defect (false rejects), by design ([inspection.py](../src/polypanda/perception/inspection.py)). In the final shifts: no escapes in any cell, and 6–8 false rejects per cell, the same few good modules every time.
- **The cell result is six shifts per cell** (180 modules each): enough to show the throughput gap on every shift but one, not a production trial.
- **The cell's scripted unload jams** (found after the release, in the v4.2 probes): it cocks the module about 8° on the way out of the nest and pushes the nest past the 50 N damage limit in 3–4 % of pulls, unseen by the cell's 50 ms force sample. It is the same code in every cell, so no v4.1 verdict changes; a scripted compliant pull removes it ([v4_2_probes.md](v4_2_probes.md)).

**v4.2**

- **Neither the learned place nor the learned pick meets its lower-force target; both press harder than their scripts.** The place's p90 tray force is 27.7–31.2 N against the script's 16.4 N, with one module per seed over the 50 N limit (counted as a failure). The pick's median peak force is 20.0–20.3 N against 10.5 N.
- **The pick's seed 0 misses a target: its verdict is a miss (K2).** It holds all 300 modules, but grips the drawer's modules low and tilted in the hand, and the learned insertion fails from 10 of its grasps against 2 of the script's (K2). The cell runs its locked pick all the same. No pick is better centred than the script (K5).
- **The learned pick has only seen the cell's module poses.** The cell's feeder never turns a module a quarter turn on the belt. Faced with such modules on the stretch set, seed 1 holds none of them and seed 2 about a third; seed 0 holds them but grips 39 the wrong way round (261 / 129 / 187 of 300 held overall, the script 300).
- **The presentation is not learned.** Three pilots never learned it, and it was stopped before any round. Its time bar was out of reach under the shared limits even for a perfect policy. The v4.2 cell runs the speed-matched script for it in every cell, so the v4.2 cell is not all-learned.
- **The learned place needs help with off-centre hand-offs, and its help missed its bar.** The place was trained only on the scripted unload's hand-offs. Check 7 found it failing often when the module sat more than about 3 mm from where the cell believed it along the finger pads. In the development smoke shifts the scripted compliant pull itself handed one module over 4.4 mm off (1 of the 10 unload hand-offs, as check 7 counts them; traced in one shift, the same module failed the place in both). The cell's clamp of its in-hand input was adopted after it missed its pre-registered bar for every seed. Even clamped, in the replay of the learned unload's round-2 hand-offs, the place put only 39 of 56, 74 of 159 and 85 of 141 modules that sat more than 3 mm off along the pads (seeds 0, 1, 2), where the script place put 55, 159 and 141.
- **The cell's in-hand belief keeps the module's true height.** The camera model adds error to a module's position across the table and to its yaw, not to its height, so a grasp's belief along the fingers is exact where a real controller would use the programmed height. Both cells share this sensing model.
- **The unload is not learned.** Three development rounds locked nothing: one seed missed reliability in round 2, and round 3's last pilot missed both hand-off centring bars (in the cell's belief along the pads, median 1.687 and 2.865 mm against 0.5 mm), so no round-3 seed was trained. Every v4.2 cell runs the speed-matched compliant pull, so neither the unload nor the presentation is learned in any v4.2 cell.
- **The learned pick gets one more try, then an operator, and a failed pick costs the cell.** The retry rule (a pick not held is let go and tried once more) was fixed before the cell ran, and I kept it unchanged on 2026-12-12. On its one-shot set the locked pick held 300 of 300 per seed and knocked nothing. In the cell, though, a miss can leave a knocked module, which no training episode showed. A failed pick is neither judged nor counted as untested (C2); it costs throughput (C1) and shows in C3. In the final shifts: the learned pick missed 0 / 2 / 2 first tries, every one on a module the scanner could not read; its second try recovered 0 / 0 / 2, and 0 / 2 / 0 modules went to an operator. None of its failed tries knocked a module, and it missed no first try on a readable module. The fair cell's scripted pick missed none.
- **Modules in the FAIL bin stand in a column.** Every drop into the bin, learned or scripted, aims at its exact centre, and the simulated modules land square on one another, so three of them stand as a 180 mm column at the centre; real drops would scatter. The column's top is exactly the learned place's release limit over the bin (the walls + 10 cm). In a throwaway probe (development, not a result), over the column seed 2 ~~never asked to let go~~ *(corrected 2026-12-19: mostly rested on it and, in its failures, never asked to let go)*, seed 0's early requests were refused and it pushed the column over, and seed 1 let go within 1 mm of the limit. *(Corrected 2026-12-19, from the probe in `docs/v4_2_cell.md` section 21: seed 0 pushed the column over only some of the time, not every time.)* A later drop can also knock a module out of the bin; it is cleared by an operator, not counted as sorted (fixed before the lock). v4.1 had the same bin, drop and capacity of 4. The bin is left as it is, and every cell's places into it are reported by how full it already was (C3, descriptive). No module was knocked out of the FAIL bin in any of the final shifts' 13 cells.
<!-- Source of the v4.2 bullet on the FAIL bin's column (added 2026-12-19): docs/v4_2_cell.md section 21 on v42-cell b756635 (its two notes of 2026-12-19: the column, and the probe of the locked places on 6 FAIL-bin episodes per seed, throwaway development seeds, with the interlock off as a control; the knocked-out module's fix 63eaaf9) and docs/v4_2_targets.md section 6 on v42-integration a819b22 (fail_bin_by_fill, C3, descriptive, the bin's capacity unchanged). Both reach this branch only with the merges. The probe's counts are deliberately not quoted. -->
- **Disclosed 2026-12-20, after the cell lock:** in 4 of the lock's 13 visit-time fits (the v4.1-style and pick-scripted cells of training seeds 0 and 1), a drive between two testers never occurred in the development shifts, so v4.2's svf scheduler plans that drive with its fallback of about 7.05–7.575 s instead of the 1.5–2.45 s it actually takes, a planning handicap in the comparison cells that could make C4 and the learned pick's C5 look larger for those two seeds by an amount not known; C1, C2, the place's C5 and every seed-2 result are not affected, and the lock and results stand as run ([details](results.md#v42-the-test-cells-remaining-motion-jobs)).
<!-- Source of the v4.2 bullet on the drives missing from four fits (added 2026-12-20, after the cell lock): docs/results.md, the note of 2026-12-20 at the end of the v4.2 cell section. The fits are results/v4/v42_cell/visit_times, locked at 27b1b08 (configs/v42_cells.yaml, cell_lock.visit_times); svf's fallback for a drive a fit lacks is TestCellController.visit_time in src/polypanda/control/test_cell.py at 27b1b08. Which drives each fit lacks was read from those fits outside the repository; no cell, fit, code or result was changed. -->
- **Disclosed 2026-12-22, after the final results:** after a learned pick, the cell records the in-hand belief when the grasp assist locks, 0.6 s after the close command, not when the fingers close, and the learned pick is still moving the hand then. So for a learned pick the bullet above on the belief's true height does not hold: its belief is off by the hand's travel (about 5–13 mm along the fingers in a replayed seed-0 shift). Only the 8 unreadable modules carried such a belief to a place, the FAIL bin, and all 8 landed, so it does not change any outcome or verdict; it inflates the report's descriptive hand-off error table (three cells' maxima, and 2 of the over-3 mm count in each of four cells). I left the locked code and the results as they came; a fix is prepared for a later release ([details](results.md#v42-the-test-cells-remaining-motion-jobs)).
<!-- Source of the v4.2 bullet on the late in-hand belief (added 2026-12-22, after the final results): docs/results.md, the disclosure of 2026-12-22 at the end of the v4.2 cell section (the 8 places from results/v4/v42_cell/final, the table from its report.md; the replay is outside the repository); docs/v4_2_cell.md section 13.1, corrected the same day. -->
- **The cell result is six shifts per cell** (180 modules each), as in v4.1. C1 is a point comparison: met means the pooled rate is strictly higher (a tie is a miss), not a test of the difference, and there is no correction across the three seeds. How the v4.2 cell differs from the v4.1-style cell (C4) is within the six shifts' noise for every seed, so the size of what the learned pick and place add is not established. C5's leave-one-out cells show no single skill moving the cell on the same six shifts; for seed 1 the learned pick costs it (4.9 per hour; paired 95 % interval −8.95 to −0.68). For seeds 0 and 1, C4 and the pick's C5 carry the disclosure above: if it lowered the comparison cells' rates, the true C4 would be lower and seed 1's pick cost larger.
- **The cell's force watches see the learned place press harder.** The 2 ms tray watch read a p90 of 30.1 / 26.7 / 29.8 N in the v4.2 cells against the fair cell's 17.4 N, and 1 / 1 / 1 places over 50 N against none. v4.1's learned insertion went over 50 N on 12 / 26 / 12 insertions in the v4.2 cells, against 1 for the fair cell's scripted search and 1 / 0 / 10 in the v4.1-style cells, where the same insertion follows the scripted pick. The nest watch on every unload, the same scripted compliant pull in every cell, read at most 35.6 N in the fair cell and 77.3 / 34.6 / 69.4 N in the v4.2 cells: one unload in each of the seed-0 and seed-2 v4.2 cells went over the 50 N damage limit.
- **Found in development, fixed before the cell lock.** Running the whole cell found 8 controller bugs that no single-skill test could see; reading the controller around them found 6 more: 14 bugs, with 15 fixes before the lock, each landed with a test and with a dated note ([v4_2_cell.md](v4_2_cell.md) sections 17–21; [results.md](results.md#the-cell-part-iii-1), note of 2026-12-20). Every fix is in the controller around the skills; no policy changed. Separately, the visit-time fit now estimates a drive from the PASS tray never logged (section 18), a change of method, not a bug. I approved each change after seeing development data and before any lock. Several development stages were stopped or voided as the bugs were found, five voided in all, and the stage whose fits the cell lock uses ran in full at `242ca0d`, after the last fix.
- **The learned pick was never trained on an unreadable module, and the cell still picks them** (for the FAIL bin). In the final shifts each cell picked 2 such modules: the learned pick held 2 / 0 / 2 (seed 2 both at its second try; seed 1's two went to an operator), and the fair cell's scripted pick held 2 of 2.
- **C2 counts modules sorted to REWORK as not tested; a module an operator clears is in neither C1's judged count nor C2.** C2 stays as pre-registered. A module lost to a failed pick, a jam, a door or a fall shows only in C1's lost time and in C3 (15 / 2 / 11 not sorted in the v4.2 cells against 0). Beside C2 the report gives two descriptive columns with no bar: every "not tested" verdict, wherever the module ended (0 / 14 / 0 against 4), and every readable module taken that was neither tested nor judged (11 / 14 / 11 against 4). A tested module left in a tester that would not open counts as never tested, since its test result was never recorded.
- In the cell, 9 / 0 / 0 tray places came from hand-offs more than 3 mm off; the clamped learned place put 5 of seed 0's 9. The fair cell had none; in seed 0's v4.1-style cell the script place put 18 of 18.
- **The learned place was trained on an empty FAIL bin, and the cell empties the bin only at 4 modules** (found by the bug hunt before the lock, reported and not changed: [v4_2_cell.md](v4_2_cell.md) section 21); part of it is the cell's geometry (the column bullet above). The bin's capacity stays as pre-registered in every cell. In the final shifts, the learned place's places into the bin by the modules already in it (0 / 1 / 2 / 3, the controller's own count) succeeded 4 of 6, 5 of 5, 4 of 4, 1 of 1 for seed 0; 6 of 6, 5 of 5, 3 of 3, 1 of 1 for seed 1; and 6 of 6, 4 of 4, 2 of 2, 2 of 2 for seed 2, against the fair cell's scripted place 6 of 6, 5 of 5, 3 of 3, 2 of 2. On these shifts the fill did not lower the learned place's success: seed 0's two misses were into an empty bin (the slot set both down). With 1–2 places per cell at a fill of 3, that row says little.
<!-- Sources of the cell bullets: results/v4/v42_cell/final/report.json (C2 beside, C3, C4, C5; run once at 27b1b08, the cell lock); docs/v4_2_cell.md sections 17-21 on v42-integration; docs/v4_2_targets.md section 6 (note of 2026-12-19, the FAIL bin by fill and its column). -->
<!-- Sources of the v4.2 bullets above on the learned place's off-centre hand-offs and on the in-hand belief's true height: v42-cell 50d5bc4, docs/v4_2_cell.md sections 5 and 7b (check 7: the 4.4 mm hand-off of module 4, traced in a rerun of one smoke shift; the same module failed the place in both smoke shifts; "1 of the 10 unload hand-offs in the two smoke shifts" is 7b's own count, not recomputed; the sweep beyond -3 mm), 11 (flagged: CameraModel.see keeps the true height), 13.6 (seeds 0 and 1 beyond 3 mm along the pads under C: 33/42 + 6/14 = 39/56 and 59/100 + 15/59 = 74/159; the script 41/42 + 14/14 = 55/56 and 100/100 + 59/59 = 159/159) and 15 (seed 2: 58/63 + 27/78 = 85/141; the script 63/63 + 78/78 = 141/141). -->
<!-- Source of the v4.2 bullet on the learned pick's second try (added 2026-12-12): docs/v4_2_cell.md section 17 on v42-cell (the decision; the void first development stage's pick misses are there and in docs/results.md, labelled void, and are deliberately not quoted here), docs/v4_2_actors.md section 2 (the retry, and its dated note of 2026-12-12) and docs/v4_2_targets.md 4.2 (the one-shot: 300/300, no knocks). Noted 2026-12-18: docs/v4_2_cell.md section 20 on v42-cell withdraws section 17's explanation of the void second tries (they had been given no tester, an unreadable module's input; fixed in 2faa0e4). The bullet's knocked-module sentence is a caveat about the pick's training, not an explanation of any miss. -->

## Roadmap

*Closed, December 2026: no further work is planned. The table below is kept as it stood at v4.2's release, so its last rows are out of date. Since then, v4.3 [missed its target](v4_3_summary.md), v4.4 [stopped early](v4_4_summary.md), and in a third attempt [the learned unload passed but the place did not](nv_results.md). Milestone 9's Layer 3 and the "Later" row were not built.*

| Milestone | Scope | Status |
|---|---|---|
| 1–3 | Reproducible environment; reaching task, IK baseline, PPO and SAC | Done ([environment](environment.md), [reach](reach_task.md)) |
| 4–6 | Grasp, transport and place skills, FSM supervisor, robustness, ablations; v1.0 release | Done ([pick-and-place](pick_and_place.md), [results](results.md)) |
| 7 | Generalizing the learned grasp to the whole table | Done, target not met with joint actions ([generalization](generalization.md)) |
| 8 | Hand-motion actions; learned transport and place; fully learned chain | Done ([cartesian actions](cartesian_actions.md)) |
| 9 | Work-order cell: conveyor, recipe towers, buffer and planner, learned grasp and place at every station | Layers 1–2 done (v2.0); Layer 3, towers of 5–6, later ([workcell](workcell.md)) |
| 10 | Recovery from knocks: closed loop, lying-cube grasp, stand-up, learned recovery, symbolic cell, learned recovery planner | Done (v3.0); recovery targets met, two skill targets and the planner target missed ([recovery](recovery.md)) |
| 11 | v3.1: another round for the two new skills (fresh one-shot sets, randomized cube size, real hand-off starts); a clutter-aware symbolic cell and a clearing rule | Done (v3.1); both skill targets met, the recovery target and the D0 bar missed ([recovery](recovery.md#v31-milestone-11-new-skills-and-clearing-clutter)) |
| v3.2 | A grasp round aimed at the cell's knock-overs, with cell-like pick checks per seed; a final cell run on a new suite of 200 orders | Done (v3.2). Grasp target not met; `grasp_anypose9` adopted for the cell post hoc. Cell target met (91.5 against 85.7 %); the no-knock bar missed without spares by one order ([v3.2 targets](v3_2_targets.md)) |
| v4.0 (Milestone 13) | Machine tending on a rail line: a learned door-and-load skill for machines it has not seen (v4.0), a second operation with a flip and a quality station were planned next, then set aside for the v4.1 test cell | v4.0 done: the rail line, the machine and the learned door. One-shot: 99.6 % on 400 unseen machines, 3.6× faster than the feel script; T1–T3 met, T4 missed on force. In the line's cycle (T5b) level with the feel script, 13 s faster per machine ([results](results.md#v40-a-learned-door-for-machines-it-has-not-seen), [v4 targets](v4_targets.md)). v4.1 then trained the door from wide hand-overs and met its force bar on its own test set ([v4.1 targets](v4_1_targets.md)) |
| v4.1 | An electronics test cell: three testers (lid, drawer, pneumatic), barcode scan, inspection on the fly, sorting; a learned precision insertion (pure RL) and the door on lids and drawers from any hand-over | Done. Insertion one-shot 99.7 % against the search's 80.5 % (I1, I2, I3 success met; I3 time and I4 force missed); door one-shot 98.3 % against `feel_v2`'s 98.5 %, 2.5× faster, gentler (D1–D4 met; D5, reported: some of v4.0's lids forgotten). In the cell, learned against scripted on 6 held-out shifts: 55.4 / 60.4 / 60.0 against 47.7 judged modules per hour, C1 and C2 met by every seed; the learned door rough in the cell ([v4.1 targets](v4_1_targets.md)) |
| v4.2 | The test cell's remaining motion jobs learned by pure PPO: place into tray pockets, pick for insertion, unload from the nest, present to the camera. Each is measured against a speed-matched fair script. The cell runs with a shortest-visit-first scheduler, learned against scripted, with a v4.1-style cell and leave-one-out cells to show what each skill adds | Place: a win for every seed (620 / 619 / 623 of 624, about 1.5 s faster; P3 force missed). Pick: wins for seeds 1 and 2, a miss for seed 0 on K2 (300 / 300 / 300 held, 2.0–2.35 s faster; K4 force and K5 centring missed). Presentation: the learned version stopped after three pilots; scripted. The learned place's in-hand input is clamped in the cell, a fix adopted after it missed its pre-registered bar. Unload: three development rounds, none locked (round 2: seed 1 missed U1 on development; round 3: its last pilot missed both hand-off centring bars, so no seed was trained); scripted. Cell: 63.7 / 66.2 / 66.2 against 54.7 judged modules per hour on 6 held-out shifts, C1 met by every seed; C2 met by seeds 0 and 2, missed by seed 1 ([v4.2 targets](v4_2_targets.md)) |
| v4.3 | A learned scheduler: which tester the robot serves next and what it loads there, over a model of the cell | **A plan, not a result:** the plan was approved on 2026-12-10; on the branch `v43-train-ready` it has merged the v4.2 cell lock (`3511a88`), records a decision of 2026-12-20 on a drive a cell lock's fit lacks (`e4db5ee`), and holds its targets, approved and committed on 2026-12-22 before any v4.3 training (`9e1797c`); round 1 is starting, and nothing is trained yet ([v4.3 plan](v4_3_plan.md), the proposal as merged into this release) |
| v4.4 | A learned unload, take two: a place retrained to tolerate off-centre hand-offs, then the unload judged through it, chain success (unload then place) as the primary endpoint | **Pre-registered, not a result:** my direction (2026-12-12) after v4.2's round 3 missed the hand-off centring bars; its pre-registration was approved on 2026-12-20 (`docs/v4_4_preregistration.md` on the pushed branch `v44-candidates4`, `1106ef6`), and its code, with the approved pre-registration merged in, is on the pushed branch `v44-code` (`739420d`); nothing drawn or trained yet |
| Later | A symbolic cell where a failed skill costs time; cube positions from a camera | Proposed ([v3.2 candidates](v3_2_candidates.md)) |

<!-- Source of the v4.2 row's unload clause: docs/v4_2_unload_r2.md section 6.1 (v42-unload-r2 f611456); round 3, docs/v4_2_unload_r3.md sections 14 and 15 (v42-unload-r2 049f66c). -->

## Acknowledgements and references

- E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
- K. Zakka, Y. Tassa, MuJoCo Menagerie contributors. *MuJoCo Menagerie: A collection of high-quality simulation models for MuJoCo.* 2022. The Franka Emika Panda model (Apache-2.0) is downloaded at a pinned commit and not redistributed here.
- A. Raffin et al. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268), 2021.
- M. Towers et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* 2024.
- J. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
- T. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* arXiv:1812.05905, 2018.

The v4.1 insertion's training design follows NVIDIA's simulated-assembly work, adapted (start-height curriculum, compliant control, keypoint reward, the release as a policy decision; [v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md)):

- Y. Narang, K. Storey, I. Akinola et al. *Factory: Fast Contact for Robotic Assembly.* RSS 2022. arXiv:2205.03532.
- B. Tang, M. A. Lin, I. Akinola, A. Handa, G. S. Sukhatme, F. Ramos, D. Fox, Y. Narang. *IndustReal: Transferring Contact-Rich Assembly Tasks from Simulation to Reality.* RSS 2023. arXiv:2305.17110.
- B. Tang, I. Akinola, J. Xu et al. *AutoMate: Specialist and Generalist Assembly Policies over Diverse Geometries.* RSS 2024. arXiv:2407.08028.
- M. Noseworthy et al. *FORGE: Force-Guided Exploration for Robust Contact-Rich Manipulation under Uncertainty.* IEEE RA-L, 2025. arXiv:2408.04587.
- C. Florensa, D. Held, M. Wulfmeier, M. Zhang, P. Abbeel. *Reverse Curriculum Generation for Reinforcement Learning.* CoRL 2017 (PMLR 78). arXiv:1707.05300.
- A. Y. Ng, D. Harada, S. Russell. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping.* ICML 1999.
- J. Luo, C. Xu, J. Wu, S. Levine. *Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning* (HIL-SERL). arXiv:2410.21845, 2024. Cited for contrast: industrial-grade results with demonstrations and human corrections, where v4.1's insertion uses neither.

The statistics used in every comparison:

- E. B. Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* Journal of the American Statistical Association 22(158), 1927 (the confidence intervals).
- Q. McNemar. *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.* Psychometrika 12(2), 1947 (the paired tests, computed exactly).

## License

MIT, see [LICENSE](../LICENSE).
