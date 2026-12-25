# v4.3 plan: the learned scheduler, the all-RL cell, and the full-process video

*A proposal, drafted 2026-12-08 on branch `v43-plan` (from main `6f61c9e`), for the user's approval. Nothing here is decided or a target yet. It builds on three pieces of evidence:*
- *the headroom check ([v4_3_headroom.md](v4_3_headroom.md)): how much any scheduler could gain over the best simple rule, in the fast model of the cell;*
- *svf in physics ([v4_2_fair_baselines.md](v4_2_fair_baselines.md) section 4) and the v4.2 cell as it is being built (`docs/v4_2_cell.md` on branch `v42-cell`, read only here);*
- *a small feasibility prototype built for this plan (section 10): a Gymnasium environment over the cell model, and a few minutes of PPO. **Feasibility, non-binding:** not a training round, not a result.*

*The project's rules hold, as in v4.1 and v4.2: the plan is approved first; then the fair baselines are measured; then the targets, the held-out sets and their digests go into `v4_3_targets.md`, before any training; 3 training seeds, each judged separately; at most 3 development rounds, fixed here and not raised later; pure PPO, no demonstrations or cloning; Wilson 95 % intervals, exact paired tests; a scripted baseline beside every learned result; every result reported as it comes, misses and ties included. v4.2 is not touched: no v4.2 doc, target, set, config, lock or final shift seed (2001-2006) is used or changed by v4.3 work before v4.2 is finished, and v4.3 reads the v4.2 locks only once they exist.*

## 0. The short version

- **What is learned:** which tester the robot serves next, and what it loads there (a module off the conveyor, or a parked one for its retest). A PPO policy chooses at every moment the robot is free; it sees only what a real cell controller knows. With it, every decision and every motion of the robot in the cell is learned.
- **The evidence says plainly: a learned scheduler has almost nothing to win.** In the cell that will actually run (the v4.2 cell: 45 s tests, robot-bound), shortest visit first (`svf`) is within **0.2 %** (learned cell) to **0.6 %** (scripted cell) of the best schedule found **with the whole future known** (headroom check; in the v4.2 fair cell's model, 1.6 %, almost all of it one svf habit, section 10.3). In the approved v4.3 cell (60-240 s tests, false fails, a retest buffer) the offline best is 3-5 % above svf, but an online look-ahead that knows what a scheduler knows gets **about 0-2 %**, and usually inside its noise.
- **So the proposal is to plan v4.3's scheduler as a pre-registered tie**: the learned scheduler must be **as good as the best rule** (svf, or an svf variant chosen before training; non-inferior, within a small margin), and any win is a bonus. Ties are results, as in v4.2. The all-RL cell's headline against the scripted cell is carried by the learned skills (v4.1's door and insertion above all), and the report says so.
- **Where it trains:** the fast discrete-event model (`scheduling/cell.py`): about 5,000-7,000 decisions per second, a 40-module shift in under 10 ms; PPO trains at about 700 steps per second on one core. Seconds of physics per decision would make PPO in the physics cell impossible.
- **The sim-to-sim gap is checked**: the locked scheduler runs in the physics cell with the locked v4.2 skills, against the same cell with svf and against the scripted cell, on fresh held-out shifts; and every physics decision's observation is checked against the model's training range.
- **Feasibility (section 10, non-binding):** the reward is learnable, fast: one seed of plain PPO went from random (−40 to −56 % against svf) to svf's level in 20-60 k steps. In the v4.2 fair cell's model it passed svf by +0.8 to +1.0 %, mostly by idling the costliest tester, which a one-line svf variant also does (+0.9 %); in the v4.3 cell it plateaued at −0.6 % after 150 k steps. The model and the physics cell differ in ways listed in section 10.4; the largest is that the approved v4.3 tester change exists only in the model.
- **Time:** about 8-12 working days, most of it not compute-bound (training is about 2 CPU-hours per seed per round in the model). Physics: about 12-14 CPU-hours of cell shifts. Starts when the v4.2 cell lock exists.
- **The user's decisions:** section 12, each with a recommendation.

## 1. The goal

v4.2 makes every motion of the robot in the test cell learned: pick, insertion, door, unload, presentation and place. One decision is still a rule: **which tester to serve next** ([v4_2_plan.md](v4_2_plan.md) section 1, "rule → RL (v4.3)"). v4.3 makes it learned, then compares the **all-RL cell** with the scripted cell, and films the whole process ([v4_2_plan.md](v4_2_plan.md) section 8).

| Part | v4.2 | v4.3 (proposed) |
|---|---|---|
| The six motion skills | learned, locked | unchanged, the v4.2 locks |
| Which tester next, and what to load | svf, each cell's fitted visit times | **learned (PPO)**; svf the baseline |
| The cell compared | the v4.2 cell against the fair scripted cell, both svf | the **all-RL cell** (v4.2 skills + learned scheduler) against the fair scripted cell (svf), and against the v4.2 cell (svf) |
| Video | none | one module through the whole cell, every step learned; then a sped-up shift beside the scripted cell |

The framing is RL-first: the learned cell is the headline, and the scripted controllers stand beside it as baselines. For the scheduler that means reporting a tie as a tie: a learned policy that, told nothing about visit costs or rules, schedules as well as the best rule a cell engineer would write.

## 2. What the evidence says

### 2.1 The headroom check ([v4_3_headroom.md](v4_3_headroom.md); 50 model shifts of 40 modules per scenario, the same shifts for every policy)

| Cell setting (model, 40 modules) | svf /h | lw (v4.1's rule) vs svf | best rule | online look-ahead (8 futures) vs svf | **offline best vs svf** (every draw known) |
|---|---|---|---|---|---|
| **v4.1/v4.2 tests (45 s), learned cell's times** | 63.5 | −3.9 % | svf | +0.0 % | **+0.2 %** |
| v4.1/v4.2 tests (45 s), scripted cell's times | 51.1 | −7.0 % | svf | −0.1 % | +0.6 % |
| v4.3 cell, 60-240 s, 5 % false fails, learned | 41.8 | −0.5 % | svf | +0.3 % | +3.9 % |
| v4.3 cell, 60-240 s, 5 % false fails, scripted | 37.0 | −1.1 % | svf | +0.0 % | +4.2 % |
| v4.3 cell, all 18 settings (3 ranges × 3 false-fail rates × 2 cells) | | −0.4 to −1.6 % | **svf in all 18** | −0.4 to +0.5 % | +1.8 to +4.7 % |
| sensitivity: tests with CV 15 % (learned / scripted) | 41.4 / 36.6 | **+1.3 % / +0.6 %** | **lw** | −0.2 % / +0.2 % | +5.3 % / +6.0 % |
| sensitivity: tester differences ±25 % (learned / scripted) | 41.9 / 37.0 | +0.4 % / −0.4 % | lw / svf | −0.1 % / +0.4 % | +5.3 % / +5.4 % |

Where the offline lead comes from (`diagnosis.json`, the scenarios with the largest gaps, against svf): a look-ahead with **32** imagined futures gets −0.1 to +1.9 %; the same one-step look-ahead **given the true future** gets +1.5 to +3.0 %; the rest is multi-step plans built on knowing the future. A scheduler in the cell does not know the future. So **the realistic online room is about 0-2 % in the v4.3 cell, and about 0 % in the v4.2 cell**.

### 2.2 svf in physics

In the fair scripted cell (45 s tests, 30 modules, dev seeds 1-3), svf beat longest-waiting by +4.1, +4.8 and +25.2 % (median +4.8 %; the last mostly insertion failures, not the rule) and cut the median lead time by 66 s on every seed; it left the drawer almost idle (1 module of 30), because its visit is the costliest and the robot is the bottleneck. The model predicted +5.6 % and under-predicted svf's throughput by about 2 /h (its visit means come from lw shifts). svf is the scheduler of both v4.2 cells (targets decision 8), its visit times fitted per cell and fixed at the v4.2 cell lock.

### 2.3 What this means

- **In the v4.2 cell there is almost nothing to win.** svf is already within 0.2-0.6 % of a schedule that knows every test time, outcome and robot time in advance (headroom check; about 1.6 % in the v4.2 fair cell's model, where svf still sends the costly drawer one module a shift: section 10.3). A learned scheduler can at best tie a well-chosen rule.
- **The approved v4.3 cell change does not open real room either.** Its offline lead (3-5 %) is mostly knowledge of the future; the online room is 0-2 %, and the 32-future look-ahead that gets it is a strong baseline in its own right.
- **No single rule is best everywhere**, but nearly: svf is the best rule in 26 of the 30 headroom scenarios; where it is not (noisy tests, larger tester differences, no retests), it trails the best rule by 0.03-1.3 % (lw with noisy tests in the learned cell: 1.3 %). One learned policy that matches the best rule in every setting would be a modest, honest claim; it is a stretch measure here, not a target.
- **The industry norm** for a cell this small is a dispatching rule that knows the robot's costs (the cluster-tool literature's lesson, research report). So, as in v4.2, the scripted version is the norm, and **a learned scheduler can only claim a win where svf actually loses**, which the evidence says is rare and small.

## 3. Is v4.3 still worth doing? Three shapes

| Shape | What | Cost | What it can claim |
|---|---|---|---|
| **A. The honest tie (recommended)** | Learn the scheduler in the model, judge it against svf there (precisely: thousands of paired shifts) and in the physics cell as it is (the v4.2 cell, 45 s tests), as a pre-registered non-inferiority test; the all-RL cell against the scripted cell; the video. | about 8-12 days; about 12-14 CPU-h of physics | "every decision and motion learned"; the scheduler matches the near-optimal rule without being told it; a DES-trained policy transfers to physics (or the gap is measured) |
| B. The approved v4.3 cell, in physics too | A, plus the v4.3 tester change built into the physics cell: test times by product family and tester, false fails, a 2-place retest buffer with its park and its pick | A + about 5-8 days; the buffer's pick is a **new motion** (picking a module out of a tray pocket), which no v4.2 skill was trained for: a fifth learned skill, or a scripted motion in the "all-RL" cell | the same tie, in a cell with more decisions; still about 0-2 % of online room |
| C. Change the cell until a scheduler can win | larger tester differences, much noisier tests, or a new visit structure (a second gripper; a staging spot so a door can be opened while a module waits) | a cell redesign; a second gripper changes every motion skill's hand-offs (v4.2 retrained) | possibly a real win, of a few %; each change is a design decision, and the gain is still unproven |

**Recommendation: shape A, with B gated.** The approved v4.3 tester change stays in the model (where it costs nothing) as a second family of judged scenarios. It is built into the physics cell only if the learned scheduler, in the model, beats svf there by a clear margin (decision 3: at least +1 %, the interval above 0, every seed). The evidence says that gate will probably not be met, and then building it is not worth 5-8 days and a new motion skill. C is out of scope for v4.3.

## 4. What is learned

### 4.1 Decision points

The robot works in **visits** (v4.1's `TestCellController.serve`, the model's `Cell.serve`): drive to a tester (and wait there if its test is still running), open it, unload a tested module, show it to the vision camera, sort it (or park it on the buffer for a retest), fetch the next module, load it, close. A visit is not interrupted. **A decision is made every time the robot is free**: at the start of the shift and after every visit. About 43 decisions in a 40-module shift at 45 s tests, about 47 in the v4.3 cell (retests and the end-of-shift unloads add visits).

### 4.2 Action

`2 × tester + load`: six actions.
- **tester**: A (lid), B (drawer), C (pneumatic). A tester whose test is still running is driven to and waited at (as svf does); one with nothing to do (empty, with nothing left to load) is invalid.
- **load**: a parked module first (a retest at once, the rules' `imm`), or the conveyor first (each falls back to the other, then to nothing). In the v4.2 cell (no retests) the two are the same.

Invalid actions are rare (only at the end of a shift, when a tester is empty and nothing is left to load into it). They are masked out (an action mask, as sb3-contrib's MaskablePPO reads it) or, with plain PPO, replaced by a valid one at a small penalty (decision 6).

What the scheduler does **not** decide: the motions (the locked skills), the rail drive, when to call the operator, and the shift's order of modules (the conveyor is first in, first out).

### 4.3 Observation: what a real cell controller knows

The same information the rules and the look-ahead get ([v4_3_headroom.md](v4_3_headroom.md) section 1), all of it available to a PLC or cell controller from its own signals and logs:
- **per tester:** its state (empty, running, done, door open); how long its test has run, and how long it is **expected** to run (the family table's nominal time for that family on that tester, never the drawn time); whether its module is on its retest; how long it has waited for the robot;
- **the robot:** where it is (a tester's stop, the vision station / REWORK tray / buffer, the PASS tray, the FAIL bin, the infeed, home);
- **the conveyor:** modules left, and the family of the module at the pick point (the fixed barcode camera reads it before the pick);
- **the buffer:** its modules, and the tester each failed on (a retest must go elsewhere);
- **the shift:** time into the shift; the family table and the false-fail rate (process knowledge);
- **optional, decision 5: the controller's own expected time for each of the six visits**, from its mean fitted visit times: exactly the numbers svf ranks by, computed from the above and the cell's logged means, no hidden draw.

**Never:** drawn test times or outcomes, a module's true badness, whether a load will seat, the robot's drawn times, the families still behind the pick point. The prototype tests this: changing every unrevealed draw of a shift leaves the observation unchanged, at the start and part way through (`tests/test_cell_schedule.py`).

### 4.4 Reward and episode

- **Episode = one shift** (decision 7: 20-60 modules in training, so the end of a shift is not memorised; judged at 30, the physics cells' length, and 40, the headroom check's).
- **Reward per decision: minus the shift time the visit took** (in units of 100 s), minus 1,000 s per skipped retest (a first fail binned unretested because the buffer was full: the headroom check's penalty, so no policy buys time by not retesting). Every module of a shift is judged except the insertion misses, drawn per module whatever the policy does, so the return is minus the makespan and maximizing it maximizes judged modules per hour. No shaping toward any rule.

### 4.5 Training rules

- **Pure PPO** (stable-baselines3), no demonstrations, no cloning, no initialisation from a rule. The rules are baselines only.
- **3 training seeds**, each judged separately; **at most 3 development rounds**; each round's config committed before it trains.
- **The policy used for a seed:** the final checkpoint of its last round. **Binding evaluation:** deterministic.
- **One scheduler per training seed for every cell** (decision 8): trained across the model fitted to each v4.2 cell (the cell lock's Timing files: the fair cell, the v4.1-style cells, the v4.2 cells), each perturbed a little per shift, with the expected visit times in the observation. So the same policy can run in the all-RL cell and, as a reported extra, in the scripted cell.

## 5. Where it trains, and how the sim-to-sim gap is checked

### 5.1 The model (training and the precise comparison)

The discrete-event model of the headroom check (`scheduling/cell.py`): one robot visit at a time, every duration and outcome of a shift drawn up front (common random numbers: every policy plays the same shift), times fitted from the physics shifts' logs (`scheduling/timing.fit`). Validated against v4.1's physics shifts within +0.2 % (scripted, fitted on), −2.8 % (scripted, held out), 0.0 % (learned, held out) judged/h.

**Refit for v4.3 from the v4.2 cell lock**: each v4.2 cell's Timing (fitted from its three lw development shifts, seeds 4-6, and fixed at the v4.2 cell lock, `docs/v4_2_cell.md` section 3) is exactly the model a v4.3 scheduler needs. No new physics shift is needed to fit it.

Speed (prototype, one core each, three runs side by side on the busy machine, load about 6): **about 5,400-7,200 decisions per second** with random actions (a 47-decision shift in 7-9 ms; building a shift's draws is about 1.4 ms of it); **about 670-700 steps per second** inside PPO (the network and its updates dominate). 5 M decisions (about 100,000 shifts) is about 2 CPU-hours per seed per round, about 420 MB of memory.

### 5.2 The physics cell (the gap check and the cell comparison)

The physics cell cannot train a scheduler: a 30-module shift is 13-16 minutes of wall time for 30-45 decisions. It **evaluates** the locked scheduler:
- a new scheduler option in `TestCellController` (`scheduler="policy"`, off by default; v4.1's and v4.2's shifts reproduce bit for bit), building the same observation from the controller's own state (testers, timers, the robot's place, `to_fetch`), the expected visit times from the cell lock's Timing;
- **an observation-equivalence test**: the physics controller's observation builder and the model's give the same vector for the same abstract state (a recorded physics decision replayed into a model cell);
- **the gap check**, three parts:
  1. **outcome:** per seed, the all-RL cell (learned scheduler) against the v4.2 cell (svf, the same locked skills) on the same shifts: the physics difference beside the model's prediction for those cells (decision 10);
  2. **inputs:** every physics decision's observation logged and checked against the model's training range (each feature, and the observed visit durations against the Timing's means: is the physics cell the cell the scheduler was trained for?);
  3. **choices:** how often the learned scheduler's physics choice is the one svf would make, against the same share in the model.
- what the physics has and the model does not (section 10.4): door failures and blocked testers, operator stops, scanner misreads, insertion failures that depend on which tester a module meets.

**What the physics comparison can and cannot show.** Physics shifts do not share their insertion failures between schedules (which modules fail to seat depends on the tester and nest they meet), and 6 shifts of 30 modules have a spread of about 1.5 /h (3 %). So the physics check can detect a **gap** (a scheduler that falls apart in physics, several % below svf), not a 0.5 % difference. **The precise scheduler comparison is the model's** (thousands of paired shifts), the physics one is the transfer check. That division is stated with every result.

## 6. The fair baselines

All on the same shifts (common random numbers in the model; the same seeds and hidden truths in physics):

| Baseline | Role |
|---|---|
| **svf, with each cell's fitted visit times** (`svf-imm`) | the v4.2 cells' scheduler, best rule in 26 of 30 headroom scenarios, at most 1.3 % behind in the other 4; always reported |
| **the bar: the best of svf, lw, srt, ect and svf-without-one-tester on the development set, per cell, fixed before training** (decision 4) | what the learned scheduler is judged against (S1, S2); svf where svf is best |
| lw (`lw-imm`, v4.1's rule) | reported: the naive rule (−0.4 to −7 % against svf) |
| srt, ect, cyc, rnd and the `bat` retest variants | reported: the rule family; rnd is the floor |
| best rule per scenario, picked after the fact | reported: flatters the rules (picked on the same shifts) |
| **online look-ahead, 8 and 32 imagined futures** (`search.Lookahead`) | reported: the strongest **online** baseline (what planning with the same information gets). Model only, and on a 200-shift subset of each set: about 1-2 s per 40-module shift with 8 futures and four times that with 32 (headroom check's logs, about 0.02-0.04 s per decision) |
| offline best (pilot beam, every draw known) | **upper bound**, not a baseline to beat: no online scheduler can reach it |

Each is measured on the model's development set before training, and its numbers go into `v4_3_targets.md` with the targets.

## 7. Candidate targets (for `v4_3_targets.md`, after the baselines)

### 7.1 Sets (drawn and committed with digests before any training)

- **Model sets** (shift seeds of the model's own stream, never physics seeds): training draws from a stream (≥ 1,000,000); a **development set** (e.g. 500 shifts per judged scenario) for the rounds; a **final set** (e.g. 2,000 shifts per judged scenario) run once after the lock; a **stretch set** (the CV 15 % and ±25 % sensitivity settings, 120-module shifts), reported, no bar. None reuses the headroom check's seeds (0-49, 5000-5019, 6000-6007) or the feasibility prototype's (910001-910020, 920001-920050).
- **Judged scenarios**: S-45 (45 s tests, no retests: the v4.2 cell, each cell's own Timing) and, if decision 3 keeps them, S-v43 (the approved v4.3 settings: 60-240 s, false fails 2-10 %, 2-place buffer).
- **Physics shifts**: fresh seeds for v4.3, e.g. **3001-3006** (30 modules), run once after the scheduler lock and the v4.2 cell lock; development shifts from a v4.3 range (e.g. 100-119), never v4.1's 1001-1006, v4.2's 2001-2006 or v4.2's development seeds 1-99.

### 7.2 How each training seed is judged

**In the model, per seed and judged scenario, on the final set, paired shift by shift with the bar** (decision 4: the best rule on the development set, svf or an svf variant):

| # | Check | Proposed bar |
|---|---|---|
| S1 | **Throughput, non-inferiority** | the mean paired difference in judged modules per hour at least **−0.5 %** (its 95 % interval's lower end above −0.5 %), **and** not significantly more shifts worse than better (exact sign test on the shifts that differ, p < 0.05 misses) |
| S2 | **Throughput, win** (the bonus) | the mean paired difference at least **+0.5 %**, its 95 % interval wholly above 0 |
| S3 | **Quality** | skipped retests per shift no more than the bar's + 0.05; escapes and false rejects reported (the model draws them per module, so they barely depend on the scheduler) |
| S4 | reported, no bar | against svf exactly as v4.2 runs it, lw, the best rule picked on the final set, the 8- and 32-future look-aheads, the offline best; tester utilisation, robot waiting, decisions per shift, the share of choices svf would make; the stretch set |

**Verdict per seed:** **win** (S1, S3 and S2), **tie** (S1 and S3, no S2), **miss** (S1 or S3 fails). The honest expectation is a tie in S-45 and a tie, perhaps a small win, in S-v43.

*Why these margins:* with 2,000 paired shifts the interval of the mean difference is about ±0.05 %, so the margins are not about noise; they are about what matters. 0.5 % is about a fifth of a module per 40-module shift; the offline best is only 0.2-0.6 % above svf in S-45, so "within 0.5 %" means "within the room that exists". Both margins are proposals: the user's to set (decision 9).

**In physics (the all-RL cell), per training seed, pooled over the final shifts, as v4.1 and v4.2 judge their cells:**

| # | Check | Proposed bar |
|---|---|---|
| C1 | Throughput, the all-RL cell against the fair scripted cell (svf) | higher, pooled, each seed separately |
| C2 | Modules not tested | no more than the scripted cell's, pooled |
| C3 | Quality (reported) | escapes, false rejects, sort correctness, force watches, failures by stage, robot time per job, tester utilisation, lead time |
| C6 | **The scheduler in physics (the gap check)**: the all-RL cell against the v4.2 cell (svf) | reported beside the model's prediction; a **gap is found** if a seed's pooled throughput is more than **3 %** below svf's (decision 10); the gap check's inputs and choices (section 5.2) reported |

C1 will be met or missed by the learned skills, almost whatever the scheduler does (v4.1's learned door and insertion alone gave +16 to +27 %). **C6 is the scheduler's honest physics number**, and it is expected to read "no gap, no difference".

## 8. The honest expectation

- **In the model, S-45: a tie against the bar of decision 4.** In the headroom check's cells there is 0.2-0.6 % between svf and a schedule that knows the future. In the v4.2 fair cell's model there is more (offline +1.6 %), because svf still sends the costly drawer one module a shift; the prototype's PPO found +0.8-1.0 %, and svf-without-the-drawer gets +0.9 %. So against svf as v4.2 runs it, a small win is plausible in cells with one very costly tester, and it is mostly that rule change; against the decision-4 bar, a tie. Reaching the bar at all is the test: the prototype says that is learnable.
- **In the model, S-v43: a tie, at best a small win (0-1 %), and a real risk of a miss.** The prototype plateaued at −0.6 % after 150 k steps (section 10.3). The 8-future look-ahead gets −0.4 to +0.5 % over svf, the 32-future one up to +1.9 % in the most favourable settings. A policy could in principle learn multi-step patterns a one-step look-ahead misses, but the information limit is the same.
- **In physics: no measurable difference from svf** (6 shifts cannot resolve under about 3 %), unless the sim-to-sim gap is real. The likeliest gaps (section 10.4): the drawer starvation svf shows in the scripted cell (the model under-predicts svf by about 2 /h), door failures, and insertion failures that depend on the tester.
- **The all-RL cell against the scripted cell:** well ahead on throughput, carried by the learned skills, mostly v4.1's (the C4 reading of the v4.2 cell shows how much). The report says so in the first paragraph.
- **Risk of a miss:** small in S-45 (the prototype reached and passed svf in minutes), real in S-v43 (below svf after 150 k steps), and larger in physics if the model's times are off for a policy that leans on them harder than svf does (G5).

## 9. The full-process video

1. **One module, every step learned** (about 2-3 minutes, real time, captions per step): the barcode read, the learned **pick** off the conveyor, the rail drive, the learned **door** opening, the learned **insertion**, the learned door closing, the test (sped up), the learned door opening, the learned **unload**, the learned **presentation** (with the vision camera's image in a corner, as `render_test_cell.py --views inspect` shows it), the learned **place** into the PASS tray. Each caption names the skill, "learned (PPO)", and its lock.
2. **The scheduler's decisions, made visible:** at each decision an overlay of the three testers' states, the policy's action probabilities, and svf's choice beside it.
3. **A sped-up shift beside the scripted cell** (split screen, about 20× speed, same seed, the same modules): the all-RL cell on the left, the fair scripted cell on the right, each with a running count of judged modules per hour and modules not tested.

- **Rendered from development shifts** (a v4.3 development seed, never a final shift), with **training seed 0** declared now (decision 12), so no seed is chosen for looking good. The shift is re-run with a recorder (the cell's offscreen EGL cameras, a frame every N control steps): about 15 minutes of physics per 30-module shift per cell, plus rendering.
- New code: a recorder hooked into `TestCellController` (off by default; measures only, bit for bit), captions and the overlay. The tray swap and any operator intervention are shown as they happen, not cut.

## 10. Feasibility prototype (feasibility, non-binding)

**Everything in this section is feasibility, non-binding:** not a training round, not a result, no target. One PPO seed, minutes of training, default hyperparameters, on model shifts only (training stream 1,000,000-1,999,999; checkpoints on model seeds 910001-910020; the end on 920001-920050). No physics shift ran, and no v4.2 set, final shift seed (2001-2006) or headroom seed was touched. About 19 CPU-minutes in all, at `nice 15`, one torch thread per run, at most three runs at once.

### 10.1 What was built

- `src/polypanda/environments/cell_schedule.py`: `CellScheduleEnv`, a Gymnasium env over `scheduling/cell.py` exactly as sections 4.1-4.4 describe (six actions, an action mask, the controller's observation with or without the expected visit times, reward minus the visit's time and the skip penalty); `PolicyScheduler`, a policy as a rule in `scheduling.cell.play`, for paired comparisons on the same shifts.
- `tests/test_cell_schedule.py` (21 tests with `tests/test_scheduling.py`, all pass): the Gymnasium API check; **driven by svf, srt, cyc or svf-bat, the env plays exactly the model's shift** (every KPI identical, v4.1 and v4.3 settings) and its return is minus the makespan; **no unrevealed draw changes the observation**; the mask and invalid choices; seeded resets.
- `scripts/v43_feasibility.py`: the smoke (`--run`), the rules' side (`--diagnose`) and the table (`--summary`); results in `results/v4/v43_feasibility/` (`summary.md`, one JSON per run, `diagnosis.json`).

### 10.2 Speed

| | Steps (decisions) per second, one core | Notes |
|---|---|---|
| the env, random valid actions | 5,400-7,500 | about 47 decisions per v4.3 shift, 43 per 45 s shift; building a shift's draws is about 1.4 ms |
| PPO (SB3, MLP 64×64, n_steps 2048, 10 epochs) | 667-704 | three runs side by side, load about 6-7 on 16 cores; about 420 MB each |
| the 8-future look-ahead; the offline beam (width 6) | about 1-2 s and 3.5-4.5 s per 40-module shift (headroom check's logs) | the rules' side here: 20 look-ahead and 10 offline shifts per cell, 30-48 s |

**Read:** speed is not a constraint. 5 M decisions is about 2 CPU-hours; a whole development round (3 seeds) fits beside the v4.2 trainings.

### 10.3 Is the reward learnable?

Three cells, one PPO seed each, 75-150 k steps (about 2-4 minutes), default hyperparameters. Judged modules per hour on 50 model shifts (920001-920050, 40 modules), paired shift by shift with svf; mean and 95 % t-interval of the per-shift difference.

| Run (model cell) | PPO steps | Untrained vs svf | **PPO vs svf** | Shifts above svf | lw vs svf | 8-future look-ahead vs svf (20 shifts) | Offline best vs svf (10 shifts) |
|---|---|---|---|---|---|---|---|
| `fair45`: the v4.2 fair scripted cell's times (svf check's refit), 45 s tests, expected visit times observed | 150 k | −44.3 % | **+1.00 % (+0.87, +1.13)** | 49 of 50 | −5.5 % | +0.56 % (+0.35, +0.77) | +1.62 % (+1.33, +1.92) |
| `fair45_raw`: the same, **without** the expected visit times | 150 k | −40.6 % | **+0.64 % (+0.52, +0.76)** | 47 of 50 | −5.5 % | (as above) | (as above) |
| `fair45_rerun`: as `fair45`, stopped at 75 k (to record its choices) | 75 k | −44.3 % | **+0.78 % (+0.66, +0.90)** | 48 of 50 | −5.5 % | (as above) | (as above) |
| `learned_v43`: the approved v4.3 cell (60-240 s, 5 % false fails, 2-place buffer), v4.1's learned cell's times | 150 k | −55.6 % | **−0.64 % (−1.02, −0.25)** | 16 of 50 | −0.5 % | +0.38 % (−0.69, +1.44) | +3.97 % (+2.69, +5.25) |

Learning curves (20 other model shifts, 910001-910020, PPO vs svf): `fair45` −43.8 % untrained, −3.6 % at 19 k steps, −0.7 % at 38 k, **+0.6 % from 56 k on**; `fair45_raw` reaches svf's level by 19 k steps; `learned_v43` −57.9 %, −21.5 % at 19 k, −1.8 % at 38 k, then −0.4 to −1.0 % to 150 k (a plateau just under svf).

What PPO found in the fair cell (the rules' side, `diagnosis.json`): under svf the drawer (B), whose visit is the costliest in that cell (search insertion, 22 s load phase), gets **1.0 module per shift**, as in the physics svf check; **svf that never serves B gains +0.86 % (+0.73, +0.98)**; the trained policy loads B **0.46 times per shift** (A 19.2, C 20.3; svf 19.3, 1.0, 19.7) and its visits are svf's own in only 23 % of its decisions (10 shifts), so it is not svf with B removed, but most of its lead is B's visits. svf without A or without C loses 1.2 % and 13.6 %.

**Read:**
- **The reward is learnable, fast.** From random (−40 to −56 % against svf), one seed of plain PPO reaches svf's level in 20-60 k steps (a minute or two), with or without the expected visit times in its observation.
- **In the fair cell's model, PPO passes svf by about +0.8-1.0 %**, between the 8-future look-ahead (+0.56 %) and the offline best (+1.62 %). It is real in the model (48-49 shifts of 50) but mostly **a one-line rule change** (stop serving the drawer, +0.86 %), and the model under-predicts svf in that cell's physics (G5). Hence decision 4: the bar includes svf-without-one-tester, chosen before training. Against that bar this is about a tie.
- **In the v4.3 cell, 150 k steps are not enough**: PPO plateaus at −0.6 % (−1.0, −0.25) against svf, below the proposed S1 margin (−0.5 %). Its rounds have room: 150 k is about 3 % of a 5 M-step round, with no tuning. But it is a warning that S-v43 is not a free tie: retests and long tests make the decision harder to learn than its room is worth.
- **Nothing here changes the headroom's read**: online room of about 1 % in a cell with one very costly tester, about 0 % otherwise, and a 4 % offline lead in the v4.3 cell that the look-ahead does not reach (+0.4 %, interval across 0).
- **Invalid actions:** none by the trained policies in the 10 shifts where their choices were recorded (every run), so decision 6's plain PPO looks enough.
- One recording fault, kept as it ran: the first three runs' "agreement with svf" compared action ids, which in a cell without parked modules counts the two equivalent load labels as different; the rerun records visits (23 %). The first three runs' figures are shown as such in `summary.md`, and not used.

### 10.4 Gaps between the model and the physics cell

Found while building the prototype, from the code of both (`scheduling/cell.py`, `control/test_cell.py`, `simulation/test_cell.py`):

| # | Gap | Effect on a learned scheduler | Proposed handling |
|---|---|---|---|
| G1 | **The approved v4.3 tester change exists only in the model.** The physics testers have one fixed test time each (`MachineConfig.cycle_s`, 45 s), a module's result is its hidden truth (no false fails), and there is no retest buffer, no park and no buffer pick. | S-v43 cannot be checked in physics at all. | Decision 3: model only, gated. |
| G2 | **The buffer's pick is a motion no v4.2 skill covers** (out of a REWORK-tray pocket, not off the conveyor). | Building G1 into physics needs a fifth skill or a scripted motion. | Decision 3. |
| G3 | **Insertion failures**: the model draws "will not seat" per module, whatever the tester (common random numbers); in physics it depends on the tester and nest the module meets. | A schedule can change modules not tested in physics but not in the model; physics shifts do not share these draws between schedules (svf's +25 % shift in physics was mostly this). | C2 in physics; the physics comparison read as a gap check (section 5.2). |
| G4 | **Door failures and blocked testers** (4 of v4.1's 18 learned final shifts lost a tester): none in the model; the physics controller drops a blocked tester. The model's observation has no "blocked" flag. | A two-tester cell is outside the training distribution. | Decision 8: a random tester blocked part way through some training shifts, a blocked flag in the observation, blocked testers masked. |
| G5 | **The model's visit times are means fitted from lw shifts.** In the fair cell the model under-predicted svf by about 2 /h (its drawer and lid times come from shifts where every tester got 10 modules). | A policy that leans harder on the model's times than svf does could lose more in physics. | Fit from the v4.2 cell lock's Timing files; ±10 % timing perturbation in training (decision 8); the gap check's input part (section 5.2). |
| G6 | Scanner misreads (2 in 180 modules in v4.1: sorted FAIL untested at the pick), operator stops and tray swaps are not in the model. | Small irregularities; none is a scheduling decision. | Reported in C3; the decision log shows any observation outside the training range. |
| G7 | Shift length: physics shifts are 30 modules; the headroom check's 40. The end of a shift is a large share of a short one (the offline lead is +3.2 % in 120-module shifts against +4.2 % in 40-module ones). | A policy trained on one length can learn its ending. | Decision 7: 20-60 modules in training, judged at 30 and 40. |
| G8 | Decisions: both decide only when the robot is free, a visit is never interrupted, and a running tester chosen is waited at (`wait_at` / `Cell.serve`); lw's "wait for any test" is a model action (`wait_any`) the env does not offer (svf never uses it). | None found: the decision structure is the same. | The observation-equivalence test (section 5.2). |
| G9 | The v4.2 cells' own Timing files do not exist yet (they are fitted in the v4.2 cell's development stage). The prototype used the v4.2 fair cell's refit from the svf check (`timing_fair_lw.json`) and v4.1's learned cell's times. | The prototype's numbers are for those cells, not the v4.2 cells. | v4.3 phase 3 waits for the v4.2 cell lock. |

## 11. Order and time

| Phase | What | Gate | Estimate |
|---|---|---|---|
| 0 (this branch) | plan, feasibility prototype | the user approves the plan and the decisions | done |
| 1 | the env made proper (masking per decision 6, observations per decision 5, timing randomisation per decision 8, a training config through the project's runner); the model's sets drawn, digests committed; the baselines (section 6) on the development set; **`v4_3_targets.md` for the user's approval** | targets approved | 2-3 days; about 2-4 CPU-hours (the look-aheads on their subsets are most of it) |
| 2 | `scheduler="policy"` in the physics controller, bit-for-bit tests, the observation-equivalence test, the decision log; the video recorder | v4.1 and v4.2 shifts reproduce bit for bit | 2 days |
| — | **waits for the v4.2 cell lock** (its Timing files, its skills' locks) | the v4.2 cell lock exists | (v4.2's schedule) |
| 3 | training: 3 seeds × at most 3 rounds in the model | per seed, as in v4.2 | 1-2 days; about 2 CPU-h per seed per round (2-3 at once) |
| 4 | the scheduler lock; the model's final set once; 2 physics development shifts per seed (wiring and gap check, seeds 100-101); then the physics final shifts once; the report | the results as they come | 2-3 days; physics about 12-14 CPU-h (below) |
| 4b (gated) | only if the S-v43 gate is met (decision 3): the v4.3 tester change in physics | the user approves the cell change | +5-8 days |
| 5 | the video | | 1-2 days |
| 6 | write-up, model cards, release | the user approves the release | 1 day |

**About 8-12 working days** without 4b. Physics shifts (0.25 CPU-h each, `docs/v4_2_cell.md` section 5): development 6 shifts; final 7 cells (fair-svf; v4.2-svf per seed; all-RL per seed) × 6 shifts = 42 shifts; with the video's two re-runs about **50 shifts, 12-14 CPU-hours**, at most 3 at once beside other work (about 6 h wall), as the v4.2 launchers do.

## 12. Decisions for the user (each with a recommendation)

1. **v4.3's shape.** A: the honest tie (a learned scheduler judged against svf as non-inferiority, in the model and in the v4.2 physics cell; the all-RL cell; the video). B: A plus the approved v4.3 tester change built into physics. C: change the cell until a scheduler can win. *Recommendation:* **A**, with B gated (decision 3), C out of scope.
2. **The scheduler's target is a tie, stated in advance:** "as good as svf (S1), a win only if it clears S2", ties reported as ties. *Recommendation:* **yes.** The headroom says nothing larger is honest to promise.
3. **The approved v4.3 tester change (families, 60-240 s tests, false fails, a 2-place retest buffer):** judged in the model only (scenario S-v43), and built into the physics cell only if the learned scheduler beats svf there by at least +1 % (interval above 0) for every seed. If built, the buffer's pick is a new motion (decision then: a fifth learned skill, or a scripted pick stated beside the "all-RL" claim). *Recommendation:* **model only, gated as written.**
4. **The bar: the best rule on the model's development set, chosen per cell before training** among svf (with the cell's locked visit times), lw, srt, ect and **svf that never serves one given tester** (a rule the prototype's PPO pointed to, section 10.3: in the v4.2 fair cell's model it beats svf by +0.9 %); in practice svf or an svf variant. lw, srt and the other rules, the best rule picked after the fact on the final set, and the 8- and 32-future look-aheads reported beside it; the offline best reported as an upper bound only. *Recommendation:* **yes.** It is the "best rule an integrator would write", fixed before the policy trains. The alternative, svf exactly as the v4.2 cells run it, is simpler and is reported in any case, but would let PPO "win" about 1 % in the scripted cell's model by finding a one-line rule change.
5. **The observation includes the controller's own expected visit times** (the numbers svf ranks by, from the cell's logged mean times: knowledge a real controller has, no hidden draw), stated beside every result; a raw-observation policy (without them) reported beside it as an ablation, one seed, no bar. *Recommendation:* **yes.** The prototype learned svf's level with and without them (section 10); with them the policy is less likely to lean on a quirk of one cell's times.
6. **Pure PPO with the env's fallback for invalid actions** (an invalid choice becomes a valid one and costs a small penalty; invalid choices happen only at the end of a shift), not sb3-contrib's MaskablePPO (a new dependency). *Recommendation:* **plain PPO**, as the prototype ran; switch to MaskablePPO in round 2 only if round 1 shows invalid choices matter. (MaskablePPO is still pure PPO; the question is only the dependency.)
7. **Training shifts of 20-60 modules; judged at 30** (the physics length) **and 40** (the headroom check's), 120-module shifts in the stretch set. *Recommendation:* **yes.**
8. **One scheduler per training seed for every cell** (trained across the v4.2 cell lock's Timing files, each perturbed ±10 % per shift, with a random tester blocked part way through some shifts, as the physics doors sometimes do), not one per cell. *Recommendation:* **yes.** It is the scheduler a real line would want (one controller for every cell configuration), and it lets the same policy be reported in the scripted cell too.
9. **The margins:** S1 non-inferiority −0.5 %, S2 win +0.5 % (interval above 0), on the model's final set of 2,000 paired shifts per judged scenario. *Recommendation:* **as proposed** (0.5 % is the room svf leaves in the v4.2 cell).
10. **The physics gap check:** the all-RL cell against the v4.2 cell (svf) per seed on the final shifts; **a gap is found** if a seed's pooled throughput is more than 3 % below svf's; reported with the model's prediction, the decision log's range check and the choice-agreement share; a gap is reported and diagnosed, not retrained away after the lock. *Recommendation:* **yes, 3 %** (about what 6 physics shifts can resolve).
11. **The physics shifts:** fresh v4.3 seeds **3001-3006** (30 modules, once, after the scheduler lock and the v4.2 cell lock), 7 cells (fair-svf, v4.2-svf × 3 seeds, all-RL × 3 seeds), 42 shifts; development shifts from seeds 100-119 (2 per seed before the lock: wiring and gap only). Not v4.2's 2001-2006 (they stay v4.2's one-shot). *Recommendation:* **yes.** (Optional, not recommended: the fair cell with the learned scheduler, 18 more shifts, about 4.5 CPU-h, for "the scheduler in a scripted cell".)
12. **The video:** one module through the cell with every step learned, the scheduler's decisions overlaid, then a sped-up shift beside the scripted cell, from a v4.3 development seed, with **training seed 0** declared now. *Recommendation:* **yes.**
13. **Rounds:** at most 3 per scheduler training seed, the model's development set only; the 2 physics development shifts per seed are a wiring and gap check, and a change made after them counts as a round. *Recommendation:* **yes.**

## 13. The user's decisions (2026-12-10)

The user approved all thirteen decisions of section 12 **as recommended**, with three amendments forced by what happened in v4.2 after this plan was written. Sections 0-12 are left as they were written; where they disagree with this section, this section holds.

**Approved as recommended:** 1 (shape A; B gated by decision 3; C out of scope), 2 (a pre-registered tie), 3 (the v4.3 tester change in the model only, gated as written), 4 (the bar: the best rule on the model's development set, fixed per cell before training), 5 (expected visit times in the observation; a raw-observation ablation, one seed, no bar), 6 (plain PPO with the env's fallback), 7 (train on 20-60 modules; judge at 30 and 40; 120 in the stretch set), 8 (one scheduler per training seed for every cell), 9 (S1 −0.5 %, S2 +0.5 %, 2,000 paired shifts), 10 (the physics gap check at 3 %), 11 (fresh seeds 3001-3006, 42 final shifts; the optional fair-cell-with-scheduler shifts not run), 12 (the video from training seed 0), 13 (at most 3 rounds per seed).

**Amendment 1: the claim and the video say what is scripted.** The learned presentation was stopped under its pre-agreed rule (v42-present-env 69f9a90, `v4_2_targets.md` section 4.4) and stays scripted; the v4.2 cells run it scripted (v42-cell 658feea, `v4_2_cell.md` section 9). So the all-RL cell is "every decision and every motion learned **except the presentation**", in that wording, wherever sections 0, 1, 3 and 9 say "every decision and every motion" or "every step learned". The video labels the scripted presentation on screen while it runs. (Decisions 1 and 12.)

**Amendment 2: v4.3 does not wait on the unload.** If the learned unload is not locked at the end of its rounds, v4.3 goes ahead with the unload scripted as well, and the claim names both scripted motions. This is stated now, before the unload's round-2 result is known.

**Amendment 3: picking out-of-pose modules is future work, outside v4.3.** The pick stretch set (v42-pick-r2 838da4a) showed the locked pick fails on modules lying a quarter turn round, which its training never showed (the cell's feeder presents turn 0 only). The cell never presents them, so it does not touch v4.3's results; it is recorded here as future work and is not in v4.3's scope. (The pick has also used its three rounds.)

**Unchanged:** phase 1 starts only when the v4.2 cell lock exists (section 11). Nothing here starts work.

### 2026-12-10: four further decisions (approved by the user)

Recorded as the user approved them; where they settle something sections 0-12 left open, they hold.

1. **The model sets' sizes.** Development: **500 shifts per length** (30 and 40 modules). Stretch: **200 shifts of 120 modules**. Final: as approved (decision 9), **2,000 shifts per length**.
2. **The timing randomisation and the blocked testers are for training only.** The development and final sets run each cell's real timing (its cell-lock Timing) unchanged, with no blocked tester. The stretch set also includes some shifts with a tester blocked part way through, as a robustness reading with no bar.
3. **The share of training shifts with a blocked tester: 0.2**, matching how often v4.1's final shifts lost a tester (4 of 18 learned final shifts, section 10.4 G4).
4. **The false-fail rate of the v4.3 scenario (S-v43):** judged at **5 %**; **2 % and 10 %** reported beside it, with no bar.

### 2026-12-10: a correction to "Unchanged" above

The sentence "phase 1 starts only when the v4.2 cell lock exists (section 11)" is wrong against section 11's own table, where the wait for the v4.2 cell lock comes **after phase 2**, not before phase 1. The user has authorised starting the parts of phases 1 and 2 that do not depend on the cell lock now: the environment made proper, the sets drawn with their digests, the training config, `scheduler="policy"` in the physics controller with its bit-for-bit and observation-equivalence tests and its decision log, and the video recorder's scaffolding (progress in [v4_3_progress.md](v4_3_progress.md)). **Still waiting for the v4.2 cell lock:** the baselines (section 6), `v4_3_targets.md` and its numbers, any training, and anything that uses the cells' real Timing files.

### 2026-12-10: five build choices (approved by the user)

The five choices of [v4_3_progress.md](v4_3_progress.md) section 3, approved by the user as recommended; where they settle something sections 0-12 left open, they hold.

1. **The stretch set's blocked testers:** a share **0.2** of its shifts, the same as training's.
2. **S-v43's false-fail rate in training:** drawn **uniformly in 2-10 %** per shift; still judged at 5 %, with 2 % and 10 % reported beside it.
3. **The leave-one-out cells join the training cells, for training only:** their visit-time fits from the v4.2 cell lock (`loo_<skill>_seed<S>`) are added to the cells the scheduler trains on (decision 8). Evaluation stays on the planned cells: the fair cell, the v4.2 cell per seed and the v4.1-style cell per seed. A leave-one-out cell the v4.2 cell does not have (the unload's, if the unload stays scripted: amendment 2) is removed from the training config by an explicit, committed edit, never dropped silently.
4. **The timing perturbation's groups:** one factor per tester, one for the drives, one for the fetches, one for the sorts.
5. **Round 1 keeps the feasibility prototype's PPO settings.**

### 2026-12-11: four training settings, and a fifth the same day (approved by the user)

The four settings of [v4_3_training_readiness.md](v4_3_training_readiness.md) section 3, approved by the user as recommended (in chat with the coordinator); where they settle something sections 0-12 left open, they hold.

1. **The training mix:** each leave-one-out cell is drawn with weight **0.75** against an evaluation cell's (`loo_weight` in `configs/cell_scheduler_v1.yaml` and `configs/cell_scheduler_raw_v1.yaml`): 50.9 % of training shifts from the evaluation cells with nine loo cells, 60.9 % with six.
2. **The costly baselines' subsets:** the 32-future look-ahead on **25 shifts per length** (50), the offline best on **100** (200), the 8-future look-ahead on 100 (`configs/v43_baselines.yaml`), on the development set and in the final set's S4 readings alike.
3. **The decision log's training range:** the committed defaults, each training seed's own scheduler playing **300** shifts of the training env (`configs/cell_scheduler_v1.yaml`).
4. **The binding judged unit: every cell** (each seed's verdict per judged scenario is its weakest cell's); pooled is computed and reported. The alternative of S1 and S3 per cell with S2 pooled was not chosen.
5. **The validation paired with svf** (added the same day, approved by the user; [v4_3_training_readiness.md](v4_3_training_readiness.md) section 3 (e)): `eval_paired_svf` **10** shifts per judged length in the scheduler's PPO templates (`configs/cell_scheduler_ppo.yaml`, `configs/cell_scheduler_raw_ppo.yaml`). Each validation also pairs the policy with svf on fixed validation-stream shifts (logging only, the training unchanged), which is the input to the write-up's Figure 6.1. A round's config, or the ablation's, without it is refused by `scripts/scheduler_round_check.py`.

### 2026-12-19: v4.1's lost testers were not the door's alone (notes; no decision or setting changed)

Recorded for the user; sections 0-13 above are left as written. A replay of v4.1's final shifts at `07aec4f` (diagnostics, not results; `docs/results.md`, v4.1's cell, note of 2026-12-19) confirmed that F1 of the v4.2 cell's bug hunt (`docs/v4_2_cell.md` section 21) completed every block in v4.1's final shifts: `TestCellController.open_tester` never released a tester's latch before a door attempt. In each of the 4 shifts that lost a tester (all learned seed 0's, 1001-1004; 5 testers) the tester was blocked by a second attempt that started against a latch: after a first lid open that the learned door missed, which left the lid pushed shut and latched, or, for one drawer, after its test faulted under the latch. 6 of seed 0's 10 failed door moves started against a latch; 4 were the door's own misses.

1. **The blocked share's stated reason** (further decision 3, build choice 1; targets F3 and B1; G4; `scheduling/disturb.py`'s docstring). "Matching how often v4.1's final shifts lost a tester (4 of 18 learned final shifts)" overstates the door: each of those 4 blocks needed F1. How many of the 4 shifts would still have lost a tester with the latch released is not known: in two replays with the release added (not results), shift 1002 still lost tester A, and shift 1004 lost none in the 620 s replayed. **The share stays 0.2** (`BLOCK_SHARE`; `block_share` in `configs/cell_scheduler_v1.yaml` and `configs/cell_scheduler_raw_v1.yaml`, whose comments state no reason). It is a robustness setting: training sees a cell that loses a tester part way through, and the stretch set reads it with no bar. The development and final sets have no blocks (F2), so no judged number depends on it. No value changes.
2. **The headroom check's +3.5 %** ([v4_3_headroom.md](v4_3_headroom.md) section 2) is put down to door failures; its dated note of 2026-12-19 says that each was completed by F1. The figures stand.
3. **C6 must run on cell code with F1's fix** (decision 10; targets section 5.4). The fix releases the latch of a tester that is latched and not running a test before every door attempt. It is in v4.2's cell code: `654d073` (with its tests in `tests/test_cell_recovery.py`) was landed on `v42-cell` and merged into `v42-integration` (`01cd373`) before the v4.2 cell lock. `v43-train-ready` gets it with v4.3's merge of the cell lock; before that merge, like the trial merge `v43-trial-d832398`, it does not have it (its `open_tester` releases no latch). The gap check compares the all-RL cell with the v4.2 cell (svf) over 6 physics shifts per seed, and blocks are not paired between the two. Without the fix, a learned door's single missed open can cost a tester for the rest of a shift, in one arm and not the other. In v4.1, seed 0 lost 5 testers this way over 4 shifts, which cost it up to about 10 % of its pooled throughput (55.4 judged modules per hour against at most about 61 without the blocks; an estimate, not rerun), against C6's 3 %. So the bug in one arm could make or hide a gap. **Every v4.3 physics shift (the development shifts, C1-C3 and C6) runs on cell code with the fix**; before the first one, check that `open_tester` releases the latch as section 21 describes.
4. **Unloads with no `fell_out` guard** (found by the review of the bug hunt's fixes; pre-existing in v4.1's and v4.2's cells; for v4.3 to consider, nothing changed). With the fixes, `serve`'s unload of a module that would not seat does not try again for a module knocked off a drawer's tray. Three paths still lack that check: `regrip`, after a failed unload out of a tester, runs `unload` again with no `fell_out` check, so a module that the first unload knocked off a drawer's tray onto the bench is grasped for where it lies, out of the hand's reach; `take_out` checks `fell_out` only before its first unload; `take_back` checks it nowhere. None of this fired in v4.1's final shifts (no cell failed an unload). Whether to guard these paths (an operator clear, as `take_out`'s first check does) before v4.3's physics shifts is for v4.3 to decide; a guard would change only shifts in which an unload over a drawer fails.
   *Noted 2026-12-19:* v4.2's `f85f4ef` (merged into v4.2 integration at `242ca0d`) now guards the first unload of a knocked-out module in `take_back` and in `take_out` at FAULT; only the second unload after a failed one remains unguarded.

### 2026-12-19: the tilt after a failed insertion, reported (descriptive only; no decision or setting changed)

*Added 2026-12-19, before any v4.3 data; descriptive only, decided by the user on 2026-12-19:*

Recorded for the user; sections 0-13 above are left as written. The v4.2 cell's void development stages (diagnostics, never results) suggested that after an unjam (the unload after a failed first insertion) the second insertion seats only when the unjam held the module close to upright (it seated after 37 of 75 distinct unjams that held the module within 5°, and after none of the 6 that held it at 7-44°), and that the extra unload after an unload that did not hold never held a module lying tipped 45° or more in the nest (`serve`'s: 0 of 26; F6's: 0 of 4). That split was picked after seeing those data, so it is a hypothesis. v4.3 changes no behaviour for it: the cell stays v4.2's as it is, and a rule (no second insertion above a held tilt; no extra unload for a tipped module) would need a sensed tilt and belongs to a later release, if at all. v4.3's physics shifts only **report** it, as fixed here before any of their data exist:

1. **What is read.** Every v4.3 physics shift's existing records, nothing new recorded: each module's `unloads[]` (`held`, `tilt_deg`: the angle between the module's vertical and the hand's at the end of the unload, the simulator's truth, which the controller never sees; for a module not held, how far it lies tipped in the nest), its `inserts[]`, its `unjam` activities (matched to their unload by start time) and its end (judged, REWORK, an operator).
2. **Reading (i): the insertion after an unjam, by the unjam's held tilt.** For every unjam that held the module, binned by its `tilt_deg`: **under 5°, 5° to under 45°, 45° and over**. Per bin: the number of unjams; the next insertion seated, not seated (with its failure: the skill's, or `no_key_turn`) or not made; the modules' ends. Unjams that did not hold are counted beside the bins.
3. **Reading (ii): the extra unloads, by the module's tilt in the nest.** An extra unload is the next unload of a module out of the same tester after one that did not hold it; it is binned by that failed unload's `tilt_deg`: **under 45°, 45° and over**. Per bin: the number of extra unloads, held and not held, and the modules' ends. Two kinds are the question's: **`serve`'s** (after an unjam that did not hold) and **F6's** (after an unjam that held, a next insertion that did not seat and an unload that did not hold; `docs/v4_2_cell.md` section 21); any other second unload (`take_out`'s and `take_back`'s regrip) is counted the same way and labelled so.
4. **Scope.** Per cell (the fair cell, `v42_seedS`, `allrl_seedS`) and pooled over the cells, the pooled counts also with an event that recurs in several cells (the same shift seed, module, unload start and tilt) counted once. **The development shifts (100-119) and the final shifts (3001-3006) are reported separately, never pooled together.**
5. **No bar, no target, no verdict.** The counts are reported beside C3 (by `scripts/v43_physics_report.py`, from `evaluation/v43_tilt.py`), never as a result, never in C1, C2, C3 or C6, and they decide nothing in v4.3. The bins are fixed here and are not changed after any v4.3 data are seen. Whether a later release acts on them (with a sensed tilt and its own pre-registered threshold) is for the user to decide when they are in.

### 2026-12-19: three records the notes above did not carry (no decision or setting changed)

*Added 2026-12-19, before any v4.3 data, from a review of the whole plan; each records what was already decided or is already so. Sections 0-13 above are left as written.*

1. **Amendment 2 applies: the unload stays scripted.** v4.2 is outcome S (the unload's round 3 failed on 2026-12-12; [v4_3_progress.md](v4_3_progress.md) section 8). So the all-RL cell is "every decision and every motion learned **except the presentation and the unload**", in that wording, wherever sections 0, 1, 3 and 9 say "every decision and every motion" or "every step learned"; in the video (section 9, step 1) the unload is labelled scripted on screen while it runs, as the presentation is. The training cells are 13: the seven evaluation cells, `loo_pick_seed0-2` and `loo_place_seed0-2` (`loo_unload_seed0-2` removed by the explicit edit cf10002), the evaluation cells drawn in 60.9 % of training shifts at `loo_weight` 0.75 (2026-12-11, 1).
2. **The raw-observation ablation runs against the locked round** (decided by the user on 2026-12-11; [v4_3_training_readiness.md](v4_3_training_readiness.md) section 6): `scripts/train_scheduler_raw_v43.sh --round <R>`, R the round named in the scheduler lock's `run`, not round 1 by default. The launcher does not check R against the lock: R is given by hand.
3. **The strict two-job cap** (decided by the user on 2026-12-19; merged in 97b2a1c): at most two heavy PolyPanda jobs at once on the machine, of any release or checkout (a training, an evaluation, the baselines, a reading, a set build, a cell shift; each counted once with its own workers), counted by `polypanda.training.v44_jobs` and started under one slot lock shared with v4.4 (`scripts/v43_jobcap.sh`, sourced by every v4.3 launcher). So a round's three seeds no longer train side by side: section 11's "2-3 at once" and [v4_3_training_readiness.md](v4_3_training_readiness.md) section 2's "about 2.3 h wall" a round read as at most two at once, about 4.6 h wall a round with both slots free and about 7.2 h with one (that section's note of 2026-12-19). The raw ablation waits for a slot beside a round; each physics cell, with its up to 3 parallel shifts, is one job.

### 2026-12-19: the order of the physics development shifts (decided by the user)

*Added 2026-12-19, before any v4.3 data; decided by the user on 2026-12-19 after a review of the whole plan. Sections 0-13 above are left as written.*

Decision 11's "2 per seed before the lock" disagreed with section 11's phase 4, targets section 9 item 4 and `scripts/final_cell_v43.sh`, which runs the development phase only on the locked scheduler. The order is: **the scheduler lock; then the 2 physics development shifts per seed (seeds 100-101; wiring and the gap check); then the model's final set once; then the physics final shifts once; then the report.** The development shifts read no final set, so the model's one-shot stays unopened while they run. Decision 13's "a change after them counts as a round" is read under this order: no change is made after the lock; a wiring fault the development shifts find is fixed in the physics runner, not the scheduler, with a dated note, and does not re-lock or count as a round. A fault that could only be fixed in the scheduler stops v4.3 and goes to the user before the model's final set is opened.

### 2026-12-19: the verdict rule (decided by the user)

*Added 2026-12-19, before any v4.3 data and before the targets' approval; decided by the user on 2026-12-19. It supersedes 2026-12-11, 4 (U4: every cell binding) and adds to decision 9. Sections 0-13 above, U4's record and [v4_3_training_readiness.md](v4_3_training_readiness.md) section 3 (d) are left as written.*

The decision support was a review of the verdict rule as written (`v4_3_verdict_rule_options.md`, 2026-12-19, outside the repository; read at `d6e91a5`), which modelled the rule's error rates by simulation and exact binomials. The only data it used are the non-binding headroom and feasibility runs, which were in this plan before U4 was decided: no v4.3 development baseline has run and no v4.3 set has been opened. Its findings, for the rule as written:
- **S1's sign clause had no margin.** With 4,000 differing shifts a cell missed once 2,063 (51.6 %) were worse, so the sign test, not the −0.5 % margin, decided the tie: a cell at a true −0.05 % failed S-v43 about half the time, and a scheduler exactly level with every bar showed at least one false miss among the 6 verdicts (3 seeds × 2 judged scenarios) **56 %** of the time (48-64 % over its correlation settings).
- **A win in every cell was out of reach.** At a true +0.5 % in every cell, all 7 cells showed it **5 %** of the time (0.8-12 %); uneven gains (the fair cell +1.5 %, six at +0.4 %) never won; in S-45 the v4.2-like cells have about 0.2 % of offline room.
- **Pooling alone hides a bad cell:** six cells at +0.5 % and one at −1.0 % pass pooled 100 % of the time.

**The rule (option (e) of the analysis: its option (b), the hybrid, with option (c)'s sign margin):**
1. **S1's sign clause has a 55 % margin** (decision 9 added to): a cell misses it if the share of its differing shifts that are worse is significantly above **55 %** (one-sided exact binomial test at **2.5 %**; with 4,000 differing shifts, **2,263** or more worse misses). It replaces "more worse and exact two-sided p < 0.05". The −0.5 % t-interval margin, S2's +0.5 % and S3's 0.05 are unchanged. The margin applies wherever S1 is computed (each cell, pooled, per length); the two-sided sign test is still reported. (`v43_eval.S1_WORSE_SHARE`, `S1_SIGN_ALPHA`, `judge`.)
2. **The binding unit: no cell worse, the win pooled** (`judged_unit: hybrid`, replacing `every_cell`). Per seed and judged scenario: a **miss** if any of the seven cells fails S1 or S3; a **win** if none does and the pooled S2 (mean at least +0.5 %, the interval wholly above 0) and the pooled S3 hold; otherwise a **tie**. The pooled S1 is reported and is not part of the verdict. Every cell's own S1-S3 and verdict, the every-cell verdict and the pooled verdict are reported beside it (the write-up's Table 7.2). (`v43_eval.UNITS`, `JUDGED_UNIT`, `units_of`; `v43_lock` accepts only `hybrid`; `scripts/scheduler_v43_report.py`, `scripts/plot_v43_model.py`'s Figure 7.1.)
3. **The claim it supports:** "In every cell and every seed, the learned scheduler was no worse than the best hand-written rule by more than 0.5 % and did not lose clearly more shifts than it won. On average over the seven cells it was better by X % (a win where X ≥ 0.5 with the interval above 0)."
4. **Its rates** (the analysis's base setting): a scheduler exactly level with every bar is falsely missed **under 0.2 %** of the time over all 6 verdicts (0 % in every correlation setting); a cell beyond −0.5 % is still caught **over 99.9 %** of the time, and a cell at −1 % hidden by gains elsewhere **over 99.9 %**; the win holds about **50 %** of the time at exactly +0.5 % on average (S2 is a threshold on the observed mean) and **over 99.9 %** at +0.6 %, and with the uneven gains above. The true mean at which one cell misses half the time moves from −0.020 % to −0.083 % at a per-shift spread of 0.5 %, and from −0.078 % to −0.33 % at 2.0 %; a cell at −0.5 % still misses in every option.
5. **C6** (decision 10; targets section 5.4), not changed by the rule: its 3 % bar is unchanged and is now compared with the **unrounded** change (`scripts/v43_physics_report.py` rounded to 2 decimals first, so −3.004 % read "no gap"); the rounded change is still reported. Its row states its false-flag rate: with 6 shifts per arm, a seed exactly level with svf shows a gap about **4-19 %** of the time per seed (per-shift spread 3 % to 5.9 %; **12-47 %** for any of the 3 seeds), and a true −3 % gap is found half the time.

Recorded in [v4_3_targets.md](v4_3_targets.md) sections 0, 1 (U9, U10; U4 marked superseded), 5.1, 5.3, 5.4 and 9, each with its date, and in the scheduler lock's form (`configs/scheduler_locks.yaml`).

### 2026-12-19: decision 3's gate, the rounds, the raw ablation and the video's shift (decided by the user)

*Added 2026-12-19, before any v4.3 data and before the targets' approval; decided by the user on 2026-12-19 after the review of the whole plan (its items S2, S3, S4 and S8). Sections 0-13 above are left as written; where they disagree with this entry, it holds.*

1. **Decision 3's gate** (the v4.3 tester change built into physics only if the scheduler beats svf in S-v43 by at least +1 %, interval above 0, every seed) is judged with **the same hybrid rule** as the verdict (the entry above), **against svf-imm** in every cell (not the bar), in S-v43 at 5 %, **on the final set** (the one-shot), with decision 3's **+1 %** in place of S2's +0.5 %. Per training seed: a miss if any cell fails S1 or S3 against svf; met if none does and the pooled mean against svf is at least +1 % with its 95 % t-interval above 0 and the pooled S3 holds; otherwise not met (a tie). The gate is met only if all three training seeds meet it. It is not judged on the development or the stretch set. (`v43_eval.GATE3_VARIANT`, `GATE3_AGAINST`, `GATE3_MARGIN`, `GATE3_SET`, `gate3_seed`, `gate3`; `scripts/scheduler_v43_report.py` reports it per seed and over the seeds, beside the seeds' own verdicts.) Before this entry no code computed it.
2. **Rounds.** A round 2 (or 3) is run **only if the previous round misses on the model's development set**, and the lock takes **the last round run, not the best** (as section 4.5 wrote it). How the code reads "misses": round n+1's check (`scripts/scheduler_round_check.py`, run by `scripts/train_scheduler_v43.sh` with its log directory) reads round n's three development readings (`dev_cell_scheduler_r<n>_seed<S>.json`, the round launcher's) and arms round n+1 only if all three are binding readings of round n's final checkpoints (not smoke, the development set's digest) and at least one seed's binding verdict (hybrid) is a miss in S-45 or S-v43; a round whose readings are all ties or wins ends the rounds. Every binding consumer of the scheduler lock (the model's one-shot, the physics final shifts' scheduler check) refuses a lock whose round has a later round's run beside it, or was never run (`v43_lock.last_round_problems`). Before this entry the launcher armed any of r1-r3 on the user's marker with no reading of the round before, and the lock's round was not compared with the rounds run; the lock's form already named the last round (`configs/scheduler_locks.yaml`), and no tool writes the lock (it is written by hand, then checked).
3. **The raw-observation ablation** is trained against the locked round (decided 2026-12-11; the 2026-12-19 records, 2, said R was given by hand), now guarded: `scripts/scheduler_round_check.py --raw` (run by `scripts/train_scheduler_raw_v43.sh`) refuses unless the scheduler lock exists and its `run` names round R. It trains **the same 5 M steps from scratch** (no `init_from`), even if the locked round was warm-started from an earlier one; **the budget difference is disclosed** beside the ablation's reading: the check prints the locked policy's cumulative steps against the ablation's (`DISCLOSE: ...`) and the launcher writes it to its log. Before this entry a warm start from an earlier ablation was allowed, and none would exist.
4. **The video's development shift is seed 100** (decision 12's "a v4.3 development seed"; the first gap-check shift, already in the development phase), with training seed 0 as declared. Declared in `evaluation/v43_cell.py` (`VIDEO_DEV_SEED = 100`, `VIDEO_TRAINING_SEED = 0`); the video's launcher on `v43-video` (`scripts/render_cell_video.py`, not merged into this branch) already defaults to seed 100 and is to take its binding seed from that constant when merged.

Recorded in [v4_3_targets.md](v4_3_targets.md) section 1 (U11-U14), sections 5.1 and 6, each with its date; pinned by `tests/test_v43_decisions.py`.

### 2026-12-20: a drive between two testers that a cell lock's fit lacks (decided by the user)

*Added 2026-12-20, before any v4.3 data; decided by the user on 2026-12-20. Sections 0-13 above are left as written.*

Four of the v4.2 cell lock's 13 fits (27b1b08) lack a drive between two testers that their development shifts never made: `v41style_seed0` TB->TA; `v41style_seed1` TA->TC and TB->TA; `loo_pick_seed0` TB->TA; `loo_pick_seed1` TA->TC and TB->TA. dcb1c45 took such a drive as the longest drive from the PASS tray (7.05-7.575 s), the physics controller's planning rule. That is about 5 s longer than the fitted drives between testers (1.5-2.45 s) and than the same drives in those cells' own physics svf shifts (1.5 s and 2.45 s).

From `ad43c1c` (the merge of v43-drive-estimate 9d4a0c6), the cell model, svf, ect and the observation take such a drive X->Y from the fit's own drives:
- (a) the fitted Y->X (the rail drive is symmetric);
- (b) else the fit's drives between two testers at the nearest rail distance, plus the rail time of the difference (docs/v4_2_cell.md section 18's style);
- (c) else the longest drive from the PASS tray, as before.

The loaded Timing records each such drive and its rule in `estimated`. On 27b1b08 all six take (a): TB->TA 1.60 s and TA->TC 2.35 s. In leave-one-out over the 66 fitted drives between testers, (a)'s error is at most 0.1 s. The model's svf throughput in those cells moves by +0.1 to +0.5 judged/h.

The physics controller's own svf (`TestCellController.visit_time`, v4.2's) is unchanged and still plans such a drive with the fallback. The physics svf baseline is v4.2's svf as v4.2 ran it, and in these 4 cells it may choose differently from the model's svf, about once per shift. The policy's observation is the same in the model and in physics.

### 2026-12-22: rounds 2 and 3, decided before any round-1 data (decided by the user)

*Added 2026-12-22, ~~before any round-1 data: round 1 (`configs/cell_scheduler_ppo_r1.yaml`, d1d2309) had not trained, and no round-1 run, log or development reading had been read~~ before any round-1 development reading existed. Decided by the user on 2026-12-22.*

*Corrected 2026-12-22, after round 1's readings and before round 2 started. The struck words were wrong, and so are "before any round-1 data" in this entry's heading and in its commit message (`5b4f771`). Round 1 had been training since 04:59 that day. This entry was committed at 11:50. By then seeds 0 and 1 had each trained a little over 100,000 of 5,000,000 steps, and their training-time evaluation reward at 100,000 steps (about −29.6) had been seen. That reward is not a comparison with the scripts. The first development readings were written at 14:45 and 14:47, the entry was pushed at about 14:51, and the readings were first opened after the third was written at 18:25. The decisions below are unchanged.*

*Sections 0-13 above are left as written; where they disagree with this entry, it holds.*

Until this entry, round 2's change was pre-registered nowhere: section 4.5, the targets (section 6) and the readiness doc say only "each round's config committed before it trains". The triggers stay U12's (2026-12-19, 2): round n+1 only if round n missed on the model's development set. This entry fixes what each further round changes.

1. **Round 2.**
   - **Trigger:** U12 as written. All three of round 1's development readings (`dev_cell_scheduler_r1_seed<S>.json`) are binding, and at least one seed's hybrid verdict is a miss in S-45 or S-v43. `scripts/scheduler_round_check.py --round r2` refuses round 2 otherwise.
   - **Change (one only):** each training seed **warm-starts from its own round-1 run's final checkpoint** (`init_from: runs/cell_scheduler_r1_seed{seed}`, `init_checkpoint: final`; the runner's default would be `best`) and trains **5 M more decisions**. Round 1's PPO settings, seeds 0-2, env config, cells, reward and observation are unchanged. All three seeds train, whichever seed missed (the launcher's `SEEDS`; targets section 6).
   - **Config:** `configs/cell_scheduler_ppo_r2.yaml`, committed with this entry. It is round 1's file plus those two keys.
   - **A fix it needed, made with this entry.** Round 1's runs normalize no observations (`normalize_obs: false`), so their `final_vecnormalize.pkl` has no `obs_rms`. The runner's warm start (`training/runner._warm_start`) read it anyway and raised a RecursionError: round 2 would have stopped before its first step. The warm start now takes only the return statistics from such a run. It refuses to normalize, pad or re-measure observations that the source read raw. Runs that normalize their observations, and round 1 itself, are not affected. A test trains a few hundred steps on PLACEHOLDER timing and warm-starts from them (`tests/test_v43_decisions.py`).
   - **What follows from it** (recorded, not changed):
     - A round-2 policy has trained 10 M decisions. If round 2 is locked, the raw ablation still trains 5 M from scratch, and the difference is disclosed (U13; `raw_budget_note`). The ablation's config keeps `init_checkpoint: final`, which is unused without `init_from`, because the round check lets only `task`, `env_config` and `init_from` differ.
     - With the same seed, a round-2 seed draws the same training shifts in the same order as its round-1 run did. Only the policy, and so every trajectory, differs.
2. **Round 3.**
   - **Trigger:** both of these hold.
     - (a) Round 2 missed, by the same U12 reading of round 2's three readings.
     - (b) Invalid choices matter in round 2's readings (item 3).
   - **Change (one only):** **MaskablePPO** (decision 6's alternative: still pure PPO; invalid actions are masked out of the policy's choice in training and in every reading, by sb3-contrib's MaskablePPO with the env's `action_masks()`). Each seed warm-starts from its own round-2 run's final checkpoint (`init_from: runs/cell_scheduler_r2_seed{seed}`, `init_checkpoint: final`) and trains 5 M more decisions. The PPO settings, seeds, env config, cells, reward and observation are unchanged.
   - **Config:** `configs/cell_scheduler_ppo_r3.yaml`. It is written and committed only if (a) and (b) hold: round 2's file with `algorithm: maskable_ppo` and `init_from` naming round 2.
   - **Needs code and a dependency first.** As committed, the runner and the round check accept only `algorithm: ppo`. The code that accepts `maskable_ppo` is prepared on the local branch `v43-maskable`. sb3-contrib is not in `uv.lock`, and adding it is a separate step for the user, made only if round 3 is armed.
3. **"Invalid choices matter" (fixed now, for item 2 (b)).**
   - **How an invalid choice is treated today** (decision 6; `environments/cell_scheduler.py`). An action that names a tester with nothing to do, or a blocked one, becomes a visit to the first valid tester in the order A, B, C, with the same load preference.
     - In training it also costs `invalid_penalty` 0.5, the reward of 50 s of shift time.
     - In the development and final readings (`ModelPolicyScheduler`) the same fallback applies, with no penalty, and is counted (`invalid`).
     - So an invalid choice is never a no-op: the robot makes a real visit the policy did not choose. In the three S-45 cells whose bar never serves tester A (fair, `v42_seed1`, `v41style_seed0`), the fallback sends it to A whenever A has work.
   - **The count.** Take round 2's readings (`dev_cell_scheduler_r2_seed<S>.json`). For each seed and judged scenario whose hybrid verdict is a miss, take each cell in `judgement[<scenario>].hybrid.cells_failing_S1_or_S3`. Its **share of invalid choices** is `judgement[<scenario>].per_cell[<cell>].choices.invalid / .decisions`, over that cell's 1,000 development shifts.
   - **The threshold.** Invalid choices matter if that share is **at least 0.1 %** (1 in 1,000 decisions) in at least one such cell.
   - **Why 0.1 %.** An invalid choice costs at most about the fallback visit it causes. When svf plays 20 validation-stream shifts of 30 and of 40 modules per evaluation cell (stream 2,000,000-2,000,019, never a set's), the cost bound is:

     | Scenario | Mean time per decision | Longest single decision | Ratio | Worst-case throughput lost per unit of invalid share | Below 0.1 %, at most |
     | --- | --- | --- | --- | --- | --- |
     | S-45 | 49.3 s | 152.8 s | 3.1 | about 3.1 times the share | 0.31 % |
     | S-v43 | 72.4 s | 292.7 s | 4.0 | about 4.0 times the share | 0.41 % |

     - Below 0.1 %, invalid choices cost less than S1's 0.5 % margin even in the worst case, so they cannot explain a cell's miss, and masking them could not repair it.
     - At 0.1 % or more, they could. With about 40,000 decisions per cell on the development set, 0.1 % is about 40 invalid choices, far from a count of zero or one.
   - Round 1's invalid counts are reported for the record and decide nothing.
4. **Otherwise there is no round 3.** The rounds end in either case:
   - round 2 does not miss;
   - round 2 misses, but invalid choices do not matter by item 3.

   The lock then takes the last round run (U12), and any miss is reported as it is, with its per-cell readings. No other change (the PPO settings, the steps, the env, the reward, the cells, the training mix) is made in round 2 or 3. Such a change would need its own dated entry, written before that round trains.
5. **Can one policy learn the S-45 bars? (read-only check, recorded; no setting changed).**
   - **The bars differ by cell.** The S-45 bars are svf variants that never serve one tester, and the tester differs by cell:
     - A in fair (+2.64 % over svf), `v42_seed1` and `v41style_seed0`;
     - B in `v42_seed0`, `v42_seed2` and `v41style_seed2`;
     - none in `v41style_seed1`.
   - **What the policy sees in S-45.** There is no cell identity in the observation. Apart from the six expected visit times, no input carries anything fixed per cell: the family table reads 45 s for every tester in every cell, and at a shift's first decision every other input is identical in all 13 cells. The expected visit times come from each cell's believed Timing, so they carry the cell's robot times:
     - at a shift's first decision, they differ by at least 0.68 s between any two of the 13 training cells;
     - under svf, their mean A-minus-B difference separates the three never-A cells (−5 s to −33 s) from the three never-B cells (+16 s to +37 s).
   - **So the rule is learnable in principle.** "Never serve A in this cell, B in that one" can be learned from what the judged scheduler sees, decision by decision. An S-45 miss would not be a design limit of the observation. Whether PPO finds a policy worth 0.14-2.64 % is what the rounds test.
   - **The raw ablation is the exception.** It has no expected visit times, so in S-45 it sees no cell-specific input. Decision 5 gives it no bar.

### 2026-12-22: round 2 replaced (decided by the user after round 1's readings)

*Added 2026-12-22, after round 1's development readings were read and diagnosed, and before round 2b trains. It is not a pre-registration made blind: it was chosen because of what round 1 showed. The user made the choice on 2026-12-22 on the diagnosis report, and confirmed it the same evening after seeing the per-cell validation result in item 2. Where it disagrees with the entry above ("rounds 2 and 3") or with sections 0-13, it holds. The targets, the bars, the margins, the sets, the cells, the training seeds, the reward and the observation do not change. The final and stretch sets have not been opened.*

1. **What happened to the pre-registered round 2.** It started on 2026-12-22 at 19:34 at `c8c5b42` (`configs/cell_scheduler_ppo_r2.yaml`: 5 M more steps at round 1's settings). Seeds 0 and 1 were killed when the machine ran out of memory (exit 137, 20:00 and 20:03), and seed 2 was then stopped. **It is voided without a reading:** no run finished, no development reading existed, and none was read. It is not a round and is never run again. Its config stays in the repository as the record, marked void here; its partial runs and logs are kept outside `runs/`.
2. **What was known when this was decided.**
   - Round 1 missed for all three seeds in both judged scenarios (pooled against the bar: S-45 −1.11 / −0.48 / −0.54 %, S-v43 −0.80 / −0.74 / −0.97 %).
   - The diagnosis (`v4_3_round1_diagnosis.md`, outside the repository) put most of S-v43's gap down to PPO noise under a constant learning rate. It averaged each seed's round-1 checkpoints at 2.5-5 M steps, the only window tried. On validation-stream shifts, pooled against the bar, S-v43 went from −0.76 / −0.79 / −1.03 % to −0.35 / −0.12 / −0.28 %, and S-45 from −1.03 / −0.42 / −0.48 % to −0.49 / −0.25 / −0.24 %. No averaged policy was played on the development set.
   - **The per-cell validation result**, seen before the user confirmed the choice (200 further validation shifts per cell): averaged round-1 policies pass S1 and S3 in 2, 7 and 6 of S-v43's 7 cells (seeds 0, 1, 2), but in S-45 every seed still clearly misses `fair` (−1.79 / −0.70 / −0.40 %) and `v41style_seed2` (−0.82 / −0.77 / −0.78 %). There every seed starts a shift by loading the tester the bar never uses, and nothing in this round is aimed at that habit. So **a miss in S-45 is the likeliest outcome**; the chance of a tie in all six verdicts was put at about 2-3 % (a guess).
3. **Round 2b** (`cell_scheduler_r2b_seed<S>`, `configs/cell_scheduler_ppo_r2b.yaml`). All three seeds train. It takes round 2's place among the at most three rounds. Round 1's config with three keys changed, and no other (`scripts/scheduler_round_check.py` refuses any other difference):
   - **Start:** each seed from its own round-1 run's **final** checkpoint (`init_from: runs/cell_scheduler_r1_seed{seed}`, `init_checkpoint: final`). The round check compares its sha256 with the one that seed's round-1 reading recorded. Only the network weights carry over: PPO's optimizer starts afresh.
   - **Steps:** 5,000,000 per seed, as every round.
   - **Learning rate:** linear from 3e-4 to **1e-6** (`ppo.learning_rate_final`), not to 0. PPO updates in blocks of 2,048 steps, so a 5 M run ends at **5,001,216** steps, 1,216 past the end of the schedule. A decay to 0 would make the last update's rate slightly negative (−7.3e-8); with 1e-6 it is +9.3e-7.
   - With the same seed, the training shifts are drawn in the same order as in round 1. Only the policy differs.
4. **What is judged: the averaged policy.** For each seed, the equal-weight mean (1/6 each) of every network weight of **round 2b's own** checkpoints at **2.5, 3, 3.5, 4, 4.5 and 5 M** steps.
   - `checkpoint_freq` 500,000 with one environment saves exactly ten checkpoints, `model_500000_steps.zip` to `model_5000000_steps.zip`, as round 1's runs show. "5 M" is `model_5000000_steps.zip`, saved during the last block of steps. `final_model.zip` is written after that block's update, one update later, and is **not** in the average.
   - `scripts/average_scheduler_checkpoints.py` writes `averaged_model.zip` and `averaged_vecnormalize.pkl` into the run, once, with the sources, their sha256 and their weights in `metadata.yaml`. It refuses a run with a missing or an extra checkpoint. The files load as any checkpoint does.
   - This replaces section 4.5's "the final checkpoint of its last round" for round 2b and any later round. Training stays pure PPO: nothing is taken from a rule or a demonstration.
5. **The development reading.** For each seed, **only the averaged policy decides** (`dev_cell_scheduler_r2b_seed<S>.json`, the binding hybrid verdict as before). The final checkpoint is read after it (`..._final.json`) and reported beside it, descriptive only: it can neither replace the averaged policy nor arm or end a round. No other checkpoint, window or weighting is read on the development set.
6. **What follows.**
   - **No miss:** the rounds end, and the averaged policies are locked.
   - **A miss** (any seed's verdict, in S-45 or S-v43): it is reported as a miss, with its per-cell readings. One round then remains (item 7). If it is not used, the lock takes round 2b's averaged policies as the last round run (U12), whether or not they beat round 1's.
   - The lock names `runs/cell_scheduler_r2b_seed{seed}@averaged` with the averaged files' sha256.
   - **The raw ablation**, if round 2b is locked: 5 M steps from scratch (U13), with the same learning-rate schedule and the same averaging. The budget difference (10 M against 5 M) is disclosed.
   - Every report of round 2b says that it was chosen after round 1's readings.
7. **Round 3: one round then remains, and nothing is decided about it.** The entry above fixed a trigger and a change for it (invalid choices; MaskablePPO). Neither carries over. **Any round 3 needs its own dated entry before it trains**, saying what it changes, what it is judged on and what was known. `scripts/scheduler_round_check.py` refuses round 3 until such an entry changes it. If round 2b does not miss, there is no round 3 (U12).
8. **A crashed seed.** A seed whose training stops before it finishes (killed, or the machine down) starts again **from scratch**, meaning from its round-1 final checkpoint at step 0, with the same seed, config and code. It is never continued part way. `scripts/train_scheduler_v43.sh --round r2b --resume-seed <S>` does this: it refuses changed code or configs and a seed that is still running or complete, keeps the partial run under `runs/_crashed/`, and logs the restart in `chain.log` and `r2b.restarts`. A seed whose training finished is never trained again; only its missing averaging or readings are done. A crash is a failure to finish, never a disappointing reading. The number of restarts is reported.

### 2026-12-23: round 2b's readings, and the end of the rounds (decided by the user after those readings)

*Added 2026-12-23, after round 2b's development readings and before the scheduler lock. No target, bar, margin, set or seed changes.*

1. **The readings: round 2b missed.** All three are binding, on the averaged policies, with no restart. Every cell is in [v4_3_round2b_readings.md](v4_3_round2b_readings.md).

   | Seed | S-45, pooled against the bar | S-v43 at 5 % |
   |---|---|---|
   | 0 | miss, -0.47 % [-0.52, -0.41] | tie, -0.16 % [-0.20, -0.13] |
   | 1 | miss, -0.33 % [-0.38, -0.28] | tie, -0.16 % [-0.20, -0.13] |
   | 2 | miss, -0.33 % [-0.38, -0.27] | tie, -0.12 % [-0.16, -0.09] |

   In S-v43 no cell fails for any seed. In S-45 the cells `fair`, `v42_seed2`, `v41style_seed0` and `v41style_seed2` fail for every seed; `v42_seed0` also fails for seed 1 and `v42_seed1` for seed 2.
2. **The rounds end here.** One round remained (the entry above, item 7). It is not used: a full pass was judged unlikely, and U12 would lock it even if it lost the S-v43 ties. This was decided with these readings known.
3. **What is locked:** round 2b's averaged policies, as the last round run (U12). The S-45 miss is reported as a miss.

### 2026-12-24: the ablation's config, and three small rules for the final tests

*Decided by the user on 2026-12-24, after the scheduler lock and before the physics development shifts. No target, bar, set or seed changes.*

- **The raw-observation ablation** of the locked round 2b trains on `configs/cell_scheduler_raw_ppo_r2b.yaml`: 5 M steps from scratch, where the locked policies trained 10 M. The difference is disclosed beside its reading. It has no bar.
- **If the ablation crashes,** it is restarted once from scratch, as a round's seed is.
- **Memory:** the physics shifts run under their launcher's own floor, 2 GB a shift plus 3 GB free.
- **`9211614`** (v4.3's table moved to `docs/v4_3_summary.md`) is merged after the physics final shifts, so the tested code does not change.

### 2026-12-24: the raw ablation's reading and the physics development shifts, as they came

*Written after both, before the final set is opened. No target, bar, set, seed, policy or setting changes.*

1. **The raw-observation ablation** (`cell_scheduler_raw_r2b_seed0`, averaged, 5 M steps from scratch; no bar). On the development set, against the same bar as the locked policies:

   | Policy | S-45, pooled | S-v43 at 5 %, pooled |
   |---|---|---|
   | Raw observation, seed 0 | -2.67 % [-2.73, -2.61] | -0.27 % [-0.31, -0.23] |
   | Locked round 2b, seed 0 | -0.47 % [-0.52, -0.41] | -0.16 % [-0.20, -0.13] |

   By the verdict rule it would miss in both scenarios: in every S-45 cell, and in `v42_seed2` and `v41style_seed2` in S-v43. The locked policy trained 10 M steps, so the difference is not the observation's alone.
2. **The physics development shifts** (`results/v4/v43_cell/dev/`, all-RL cells, seeds 100-101, 30 modules each). Development only, never a verdict.

   | Seed | Judged | Modules per hour, by shift | Insertions the skill failed |
   |---|---|---|---|
   | 0 | 56 of 60 | 66.4, 66.9 | 1 of 59 |
   | 1 | 59 of 60 | 69.0, 74.0 | 3 of 62 |
   | 2 | 52 of 60 | 52.0, 68.6 | 8 of 59 |

   - **The wiring works:** 240 decisions, none invalid, 1 outside the training range (seed 1, tester B's expected visit times). No escapes. One module was not tested.
   - **Seed 2's shift 100** lost 7 modules, all to the v4.2 insertion skill not releasing (6 at tester C, 1 at tester A) and jamming in the nest. The same weakness is in v4.2's development shifts (12 of 118 for seed 2). Seven in one shift is more than any seed 2 shift there (at most 5). Nothing was changed for it.
   - The gap check C6 has no development reading: the svf cells were not run on these seeds.

### 2026-12-24: the final set's reading, as it came

*The one-shot, run once at `35dd224` after the lock (`results/v4/v43_final/`, `scheduler_final_v1`, 4,000 shifts a cell). Written before the stretch set and the physics final shifts. Nothing is retrained or rerun.*

| Seed | S-45, pooled | S-45 verdict | S-v43 at 5 %, pooled | S-v43 verdict |
|---|---|---|---|---|
| 0 | -0.47 % [-0.49, -0.44] | **miss** | -0.14 % [-0.16, -0.13] | **tie** |
| 1 | -0.32 % [-0.34, -0.29] | **miss** | -0.15 % [-0.17, -0.13] | **miss** |
| 2 | -0.34 % [-0.36, -0.31] | **miss** | -0.13 % [-0.15, -0.12] | **tie** |

- **S-v43, seed 1** misses in one cell of seven, `v42_seed1`, on S1's sign clause: 2,078 of its 3,631 differing shifts are worse (57.2 %, p = 0.004 against the 55 % margin). Its mean, -0.24 % [-0.30, -0.19], is inside the -0.5 % margin. On the development set all three seeds tied, so this was not expected. It is reported as a miss.
- **S-45** fails in `fair`, `v42_seed2`, `v41style_seed0` and `v41style_seed2` for every seed, and also in `v42_seed0` (seed 1) and `v42_seed1` (seed 2), as on the development set.
- **S3** (skipped retests) holds in every cell. No seed meets S2 in either scenario, so there is no win.
- **Decision 3's gate is not met** (tie, miss, tie; +1 % needed for every seed): the v4.3 tester change stays in the model only.

### 2026-12-24: the stretch set's reading, as it came

*Run once at `ab425e0` (`results/v4/v43_stretch/`, `scheduler_stretch_v1`: 200 shifts of 120 modules a cell, a tester blocked part way in 39). Reported, no bar. Written before the physics final shifts.*

Pooled over the seven cells, against each cell's bar:

| Scenario | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| S-45 | +3.54 % [2.95, 4.14] | +3.44 % [2.85, 4.04] | +3.57 % [2.98, 4.16] |
| S-v43 at 5 % | -0.18 % [-0.23, -0.13] | -0.18 % [-0.23, -0.13] | -0.10 % [-0.14, -0.05] |
| Tests with CV 15 % | -0.03 % [-0.09, 0.03] | -0.03 % [-0.09, 0.04] | +0.00 % [-0.05, 0.06] |
| Testers ±25 % | -0.09 % [-0.16, -0.03] | -0.26 % [-0.32, -0.20] | -0.10 % [-0.16, -0.04] |

- **S-45's gain is not a win over scheduling rules in general.** It comes from the shifts with a blocked tester: +19.1, +19.1 and +19.0 % there, and -0.22, -0.34 and -0.18 % in the others. In six of the seven cells the S-45 bar is a rule that never uses one tester, so it is left short when another is blocked. Each seed is worse than the bar in more shifts than it is better.
- Against plain svf-imm, which uses every tester, S-45 per cell is between -0.24 % and +0.24 %, except `fair` for seeds 0 and 2 (+0.94 % and +1.71 %).
- No invalid choice in 2,249,165 decisions.
- The split by blocked tester was made after seeing the pooled result. It is descriptive.

### 2026-12-25: the physics final shifts, as they came

*Run once at `c4bd329` (`results/v4/v43_cell/final/`: seven cells, seeds 3001-3006, 30 modules a shift). Every cell ended with rc 0, and the report found no integrity problem. Scored by `scripts/v43_physics_report.py`. Nothing is retrained or rerun.*

**C1 and C2, the all-RL cell against the fair scripted cell (57.82 judged modules an hour, 180 of 180 judged, none untested):**

| Seed | Judged an hour | Change | Shifts above | C1 | Judged | Not tested | C2 |
|---|---|---|---|---|---|---|---|
| 0 | 59.86 | +3.5 % | 5 of 6 | **met** | 165 of 180 | 0 | **met** |
| 1 | 68.90 | +19.2 % | 6 of 6 | **met** | 172 of 180 | 4 | **missed** |
| 2 | 60.51 | +4.7 % | 4 of 6 | **met** | 163 of 180 | 2 | **missed** |

**C6, the same learned skills under the learned scheduler and under svf:**

| Seed | Learned scheduler | svf | Change | Shifts above | Gap (more than 3 % below) | The model's prediction |
|---|---|---|---|---|---|---|
| 0 | 59.86 | 66.07 | -9.4 % | 2 of 6 | **found** | +0.81 % |
| 1 | 68.90 | 67.61 | +1.9 % | 3 of 6 | none | +0.05 % |
| 2 | 60.51 | 63.40 | -4.6 % | 2 of 6 | **found** | +0.15 % |

- **The learned cell is faster than the scripted one for every seed, and loses more modules:** 8 to 17 of 180 are never judged, against none. In every all-RL cell the scheduler made no invalid choice (723 decisions), and no bad module passed as good.
- **C1's gain comes from the learned skills, not from the scheduler.** The v4.2 cell under svf is also faster than the scripted cell for every seed.
- **C2's misses are not new either:** under svf the same skills left 0, 7 and 1 modules untested. The scripted cell left none, so the bar was none.

**Diagnosing the two gaps** (descriptive, made after seeing them; with six shifts a level seed shows a gap 4-19 % of the time):

- **Seed 0** is mostly one shift. In 3002 the v4.2 door skill failed at tester A and then at tester B, and the shift ran at 45.8 modules an hour against 73.1 under svf. Without that shift on both sides the change is -1.6 %. The scheduler differed from svf in 15 of 248 decisions, first at decision 7 of each shift, so the two cells do not meet the same door moves. The shift counts, and the gap stands.
- **Seed 2** has no single cause. It chose as svf in 84 % of its physics decisions against 97.5 % in the model, sending more modules to tester B. No decision was outside its training range. Insertion failures were 26 against 23. Whether the choices or chance made it slower is not shown.
- **Seed 1** differed from svf in 3 of 250 decisions, and three of its six shifts are identical to svf's.

**v4.3's result is a miss:** the scheduler misses the final set's verdict in S-45 for every seed and in S-v43 for seed 1, C2 is missed for two seeds, and the gap check flags two.

*Added later on 2026-12-25, after an independent check of the numbers above:* leaving out one shift moves seed 2's gap too (shift 3005, with two jams: -1.8 % without it), so more than half of it is one shift. And C2 counts only modules sorted to REWORK: 7, 8 and 17 modules (seeds 0 / 1 / 2) never got a test result in the all-RL cells, and none in the scripted cell. No verdict changes.
