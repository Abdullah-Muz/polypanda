# v4.3 at a glance: the learned scheduler

**v4.3 missed its target.** I trained a scheduler with PPO to decide which tester the robot serves next and what it loads there. The target was a tie with "the bar" in each of seven versions of the cell: one fully scripted (`fair`), three with v4.2's learned skills and three with v4.1's. The bar is the best of seven hand-written rules, picked for each cell on development shifts before training. I aimed for a tie because an early check found only about 0–2 % to gain for any scheduler that cannot see the future. On the held-out final set, played once in a model of the cell:

- **45 s tests, no retests (S-45): a miss for all three training seeds.** 4, 5 and 5 of the seven cells fail. The worst is `fair` for seed 0, 1.72 % behind its bar.
- **Longer, mixed tests with retests and 5 % false fails (S-v43): seeds 0 and 2 tie, seed 1 misses.** Seed 1 fails in one cell, `v42_seed1`: 57.2 % of the shifts that differ are worse, significantly more than the 55 % allowed. Its average there, −0.24 %, is inside the 0.5 % margin.

On the development set all three seeds had tied in S-v43. One of those ties did not hold.

**What holds:**

- **On average, every seed is within 0.5 % of the bars in both scenarios:** S-45 −0.47 / −0.32 / −0.335 %, S-v43 −0.14 / −0.15 / −0.13 % (seeds 0 / 1 / 2, averaged over the seven cells). It is behind in all six, and each 95 % interval is wholly below zero. The average hides the failing cells; the verdict is per cell. In S-45 even the pooled reading misses: 67–69 % of the shifts that differ are worse.
- **No invalid choice** in 13.9 million decisions, over all four test settings played (two were judged).

The presentation and the unload are still scripted. In the physics cell, the lead over the scripted cell (C1) comes mostly from the learned skills; C6 is the scheduler's own number there.

| v4.3, held-out | Learned scheduler, seeds 0 / 1 / 2 | Target |
|---|---|---|
| **The scheduler in the cell model, S-45** (the final set: 2,000 shifts of 30 and 2,000 of 40 modules, in each of the 7 evaluation cells; no cell worse, the win pooled) | Seed 0 **miss**: 4 cells fail (worst `fair`, −1.72 %); average −0.47 %. Seed 1 **miss**: 5 fail (worst `v41style_seed2`, −0.79 %); average −0.32 %. Seed 2 **miss**: 5 fail (worst `v41style_seed2`, −0.78 %); average −0.335 % | as good as each cell's bar (the best of the seven candidate rules on the development set, fixed before training) in every cell: within 0.5 %, and the share of the differing shifts that are worse not significantly above 55 % (S1); no more skipped retests (S3). A win also needs S2 (+0.5 %, the interval above 0) and S3 pooled over the cells. A miss if S1 or S3 fails in any cell |
| **The scheduler in the cell model, S-v43 at 5 % false fails** (the same shifts and cells) | Seed 0 **tie**: every cell inside the margins, all seven slightly behind; average −0.14 %. Seed 1 **miss**: one cell fails (`v42_seed1`, −0.24 %); average −0.15 %. Seed 2 **tie**: every cell inside the margins; average −0.13 % | the same |
| **Decision 3's gate** (whether the v4.3 tester change is built into physics: S-v43 at 5 %, the same shifts and cells, against svf-imm in every cell, not the bar) | **not met**; seeds 0 / 1 / 2: tie / miss / tie; pooled against svf −0.14 / −0.15 / −0.13 % | the same hybrid rule with decision 3's +1 % as S2's margin: no cell fails S1 or S3 against svf, and the pooled mean against svf at least +1 % with its interval above 0; met only if every training seed meets it |
| **The all-RL cell against the fully scripted fair cell** (physics, 6 held-out shifts of 30 modules, seeds 3001–3006) | **59.9 / 68.9 / 60.5** against 57.8 judged modules per hour; 0 / 4 / 2 against 0 not tested; C1 **met / met / met**; C2 **met / missed / missed** | C1 higher throughput, C2 no more modules untested, each seed |
| **The scheduler in physics (C6):** the all-RL cell against the v4.2 cell under svf, the same shifts | **−9.4 / +1.9 / −4.6 %** against the v4.2 cell (the model predicted +0.81 / +0.05 / +0.15 %); **GAP / no gap / GAP** (margin 3 %) | the gap check: a gap is found if a seed is more than the targets' margin below svf, compared on the unrounded change; a flag, reported and diagnosed (a seed exactly level with svf shows a gap about 4–19 % of the time) |

A tie means no cell was worse than its bar by more than the margin, lost clearly more shifts than it won, or skipped more retests than allowed. It does not mean the two are equal: in S-v43 the scheduler loses significantly more shifts than it wins in 20 of the 21 cell-and-seed pairs. Every cell is in [results.md](results.md#v43-a-learned-scheduler-for-the-test-cell), Tables 7.1 and 7.2.

**In the physics cell, two seeds miss C2 and two show a gap.** Seeds 1 and 2 left 4 and 2 modules untested, against none in the scripted cell. With the same learned skills, my scheduler ran 9.4 % (seed 0) and 4.6 % (seed 2) slower than svf. Most of seed 0's gap is one shift in which two tester doors did not open; more than half of seed 2's is also one shift, with two jammed modules.

C1 is met by every seed, but the learned skills earn it: under svf the same skills beat the scripted cell by 14.3, 16.9 and 9.7 %. The learned cell is also less reliable. It never judged 8 to 17 of its 180 modules, and 7, 8 and 17 of them never got a test result (C2 counts only those sorted to REWORK). The scripted cell judged all of them.

### What to know about how this was reached

- **Round 2b was chosen after seeing round 1's results.** Round 1 missed for every seed in both scenarios on the development set. I chose round 2b on a diagnosis of round 1. The round 2 registered beforehand was voided when the machine ran out of memory; no reading was taken from it.
- **The judged policies are averages:** for each seed, the equal-weight mean of the network weights at six checkpoints of round 2b, from 2.5 to 5 million steps. That rule was fixed before round 2b trained, but after averaging had helped round 1's policies on validation shifts. The original rule was the final checkpoint. On the development set, round 2b's final checkpoints would have missed S-v43 for seeds 0 and 1.
- **The verdict rule was loosened before any v4.3 baseline or training,** on 19 December. The first version had no 55 % allowance: a cell missed if it lost significantly more shifts than it won. An analysis showed that it would give an equally good scheduler at least one false miss about half the time. Under that first version, every seed would also miss S-v43.
- **A third round was allowed and not used.** I locked round 2b knowing that S-45 had missed on the development set.
- **The scheduler sees each tester's expected visit time,** the number the "shortest visit first" rule (svf) ranks by. One seed trained on raw observations instead read −2.67 % in S-45 and −0.27 % in S-v43 on the development set, against −0.47 % and −0.16 % for the locked seed 0. It trained for 5 million steps and the locked policies for 10 million, so the gap is not due to the observation alone.
- **A rule outside the seven is faster, but it skips retests.** `svf-bat` holds retests back until its buffer is full or the belt is empty. On the final set in S-v43 the scheduler is behind it in every cell, by 0.67 % on average. `svf-bat` skips about 0.30 retests a shift, against 0.002–0.005 for the scheduler and the bar, and rejects about 0.1 more good modules a shift. That breaks the retest limit the scheduler is held to (the bar's + 0.05) in every cell. The seven candidates were fixed on 10 December, before any v4.3 baseline. An earlier check had already seen this kind of rule gain by skipping retests. The approved targets already show it 0.60–0.77 % ahead of the bar on the development set. Checked afterwards: of the 18 rules played on the final set, none that keeps within the limit beats the bar in any cell.

![The learned scheduler against each cell's bar on the final set, per seed](figures/v43_fig7_1.png)

*Figure 7.1. The scheduler against each cell's bar on the final set. Each seed's weakest cell is boxed.*

| Release | What it added | Status |
|---|---|---|
| v4.3 | A learned scheduler for the test cell (which tester next, and what to load there), trained by PPO in a model of the cell and judged there, each cell against its own bar; the all-RL cell in physics (C1, C2 and C6) | Done; the target was missed. [Results](results.md#v43-a-learned-scheduler-for-the-test-cell). Scheduler (no cell worse, the win pooled; seeds 0 / 1 / 2): S-45 **miss / miss / miss**, S-v43 **tie / miss / tie**. Cell: C1 met by every seed; C2 met by seed 0, missed by seeds 1 and 2; C6 a gap for seeds 0 and 2. |
