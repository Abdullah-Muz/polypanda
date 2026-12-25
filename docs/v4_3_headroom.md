# v4.3 headroom check: is a learned scheduler worth building?

*Built 2026-11-29 on branch `v43-headroom` (from main `b451562`), as the gate of the v4.3 outline ([v4_2_plan.md](v4_2_plan.md), section 8): before any scheduler is trained, a fast model of the cell must show that the best schedule found offline beats the best simple rule by at least 3-5 %. No training and no physics here. New code only: `src/polypanda/scheduling/`, `scripts/sched_headroom.py`, `tests/test_scheduling.py`; results in `results/v4/v43_headroom/`.*

## 0. The answer, first

**No: the gate is not met in the cell as planned, and a learned scheduler should not be trained for it.**

- **The plan's cell** (tests of 60-240 s by family and tester, false fails 2-10 %, a 2-place retest buffer): the best schedule found **offline**, with every test time and outcome known in advance, beats the best simple rule by **+3.7 to +4.7 %** judged modules per hour (40-module shifts). That is inside the 3-5 % "marginal" band and never 5 %. With short tests (60-120 s) the lead is +1.8 to +3.2 %; with long ones (120-240 s), +3.0 to +4.3 %.
- **Almost none of that lead is reachable online.** A look-ahead search that knows what the rules know, trying every next visit on 8 imagined futures, ends within −0.4 to +0.6 % of the best rule; with 32 futures, −0.1 to +1.9 %. Given the *true* future, the same one-step look-ahead gets +1.5 to +3.0 %. The rest of the offline lead is knowledge of the future, multi-step plans built on it, and the end of a short shift: in 120-module shifts it drops to +2.9 to +3.2 %. A learned scheduler sees only what the rules see, so it can expect about what the online look-ahead gets: **about 0-2 %**.
- **The real win is a simple rule, and it is available today.** A tester's visit costs the robot very different times: the pneumatic tester opens itself and shuts in 1.6 s, so its visit is 23 s shorter than the lid's in the scripted cell (11 s in the learned one). **Shortest visit first** (`svf`) uses that. At v4.1's settings it beats today's rule (longest waiting) by **+7.6 %** (scripted, 47.5 → 51.1 /h) and **+4.1 %** (learned, 61.0 → 63.5 /h), and the offline best is then only +0.6 % / +0.2 % above it. In the v4.3 cell it is the best rule almost everywhere (+0.4 to +1.6 % over today's).
- **Only settings beyond the plan reach 5 %:** tester-family differences of ±25 % (scripted +5.5 %, learned +4.9 %) and tests varying with CV 15 % (scripted +5.4 %, learned +4.0 %). Even there the online look-ahead with 8 futures gains −1.5 to +0.5 %.

## 1. The model

A discrete-event model of the test cell (`scheduling/cell.py`), one robot visit at a time; a 40-module shift plays in about 2 ms.

**The robot works in visits**, as v4.1's `TestCellController.serve` does. A visit to tester k: drive to k (and wait there if its test is still running); open the door (a pneumatic tester opens itself when its test ends); if a tested module is in the nest, unload it, show it to the vision camera and sort it (PASS tray or FAIL bin) or **park** it on the buffer for a retest; fetch the next module (off the conveyor, or a parked one off the buffer); drive back; insert it (the load phase, with its retries); close the door. The test starts when the latch catches, part way through the close. One gripper, doors worked with an empty hand: the tester stays open and idle for the whole visit.

**Times, fitted from the v4.1 final shifts** (`scheduling/timing.py`; every result JSON keeps each shift's robot activities and the testers' state timeline), for the scripted cell and the learned cell separately:
- drawn from every logged value: opening a door, closing it (with the moment the latch catches), and the load phase (insertion with its retries and unjams; or, for a module that would not seat, its trip to the REWORK tray);
- medians, for what the cell's scripts do the same way every time: unload per tester, the trip to the vision camera, the sort (PASS 9.7 s, FAIL 13.45 s), the place into the REWORK tray (12.2 s, also the buffer's place), the fetch from the conveyor from each place the robot can be, and the drives;
- a few legs the physics never drove were estimated from the nearest logged ones (listed in `timing_*.json`, `estimated`); the buffer's pick is the REWORK place's time plus the travel difference.

The robot's time per visit differs a lot by tester (mean times, s):

| | lid (TA) | drawer (TB) | pneumatic (TC) |
|---|---|---|---|
| open, scripted / learned | 9.4 / 5.7 | 7.6 / 4.0 | 0 (opens itself) |
| load phase, scripted / learned | 16.9 / 6.9 | 20.0 / 7.9 | 12.9 / 7.0 |
| close, scripted / learned | 9.5 / 5.1 | 7.6 / 3.9 | 1.6 |
| **a whole visit, scripted / learned** | **79.7 / 61.5** | **79.6 / 60.2** | **56.5 / 50.6** |

**The v4.3 cell change (approved 2026-11-28)**, as scenario settings:
- **Test times by product family and tester.** 4 families, their nominal times spread evenly over the scenario's range (60-120, 60-240 or 120-240 s); each tester runs a family up to ±10 % faster or slower (a factor drawn once per shift); each test varies around that (lognormal, CV 5 %; the research's suggested CV is 5-20 %, 15 % is a sensitivity run). Families arrive in random order; the conveyor is first in, first out.
- **False fails.** A bad module (5.7 %, as fitted) fails every test; a good one fails a test falsely with probability 2, 5 or 10 % (the research's first-pass yields of 90-99 %), independently per test. The camera also rejects about 5 % of passed modules, as in v4.1.
- **Retests.** A module that fails its first test (and is not rejected by the camera) is parked on the buffer and retested once, on a different tester: fail-fail is FAIL, fail-pass is PASS. The buffer holds 2 modules (the REWORK tray's 2 × 2 pockets leave room; 1 place is a sensitivity run). With the buffer full, a first fail is binned unretested: a **skipped retest**, a quality loss.

**What every policy knows** (the same for rules, the look-ahead and a future RL scheduler): the testers' states; when each test started and the family table, so the *expected* end of each test, not the drawn one; the family of the module at the pick point (the barcode camera over it is fixed); the buffer's modules; the results of finished tests. Only the offline search knows the draws.

**Common random numbers.** Every draw of a shift is made up front, so every policy plays the same shift. Robot times and test noise are drawn per module and test and read off each tester's pool at a shared quantile; outcomes are drawn per module and test. So no policy can pick a tester for a lucky draw that only exists there. (A first version drew per module and tester; the offline search then dodged the tester where a module would not seat, an unrealistic gain of up to a module per shift. Fixed before the sweep.)

## 2. Does the model match the physics shifts? Yes

v4.1's settings: 45 s tests, no false fails or retests, the longest-waiting rule, 30-module shifts; 300 model shifts against the physics shifts (`validation.json`).

| Cell | Physics, judged/h | Model, judged/h | Difference | Physics utilization | Model utilization |
|---|---|---|---|---|---|
| scripted, final shifts (fitted on), 6 shifts | 47.67 (sd 2.8) | 47.76 (sd 2.4) | +0.2 % | 0.197 | 0.199 (+1 %) |
| scripted, dev shifts (held out), 3 shifts | 49.14 (sd 1.4) | 47.76 | −2.8 % | 0.205 | 0.199 (−3 %) |
| learned, final shifts, all 18 | 58.57 (sd 5.0) | 60.59 | +3.5 % | 0.246 | 0.253 |
| learned, final shifts without a blocked tester, 14 | 60.18 (sd 1.5) | 60.59 (sd 0.9) | +0.7 % | 0.249 | 0.253 (+1.3 %) |
| learned, dev shifts (held out), 5 shifts | 60.61 (sd 1.2) | 60.59 | 0.0 % | 0.253 | 0.253 |

- The model's robot waits 0.01 % of the shift (physics: about 0 %, the cell is robot-bound).
- 4 of the 18 learned final shifts lost a tester to a door that would not open; the model has no door failures, so against those it reads high. The scripted dev shifts had fewer insertion retries than the final ones (5 against 16); the difference is inside the physics shifts' own spread.

*Noted 2026-12-19 (the table and the bullet above are left as written): those 4 shifts (all learned seed 0's, 1001-1004) lost their testers through a controller bug, not to the door alone. v4.1's controller never released a tester's latch before a door attempt (F1 of the v4.2 cell's bug hunt, `docs/v4_2_cell.md` section 21). In each of the 4 shifts the tester was blocked by a second attempt that started against a latch: after a first lid open that the learned door missed, which left the lid pushed shut and latched, or, for one drawer, after its test faulted under the latch (confirmed by replaying those shifts at `07aec4f`; `docs/results.md`, v4.1's cell, note of 2026-12-19). The figures stand: +3.5 % on all 18 shifts, +0.7 % on the 14 without a blocked tester. But the door failures that the +3.5 % is put down to were each completed by this bug; how much of it the door's own misses would have cost with the latch released is not known ([v4_3_plan.md](v4_3_plan.md) section 13, 2026-12-19).*

## 3. The policies

**Dispatch rules** (`scheduling/rules.py`), each a tester choice times a retest policy (`imm`: a parked module goes into the first tester it may be retested in; `bat`: parked modules wait until the buffer is full or the conveyor is empty):
- `lw`: **longest waiting first**, v4.1's `choose` (and its wait at the tester expected to finish first);
- `ect`: soonest available counting the drive (pre-positioning at a running tester);
- `srt`: shortest remaining test, ties broken by the shortest expected next test;
- `svf`: **shortest visit first**: the tester whose visit (with the drive and any wait for its test) would free the robot soonest, from the mean times. Added during this work, see section 5;
- `cyc`: a fixed A → B → C cycle;
- `rnd`: random (the floor).

The **best rule** of a scenario is the rule with the highest mean over its shifts, among the rules that keep their retests (at most 0.05 skipped per shift). It is picked after the fact on the same shifts, which flatters the rules (the gate is then conservative).

**Online look-ahead** (`search.Lookahead`): at each decision, every possible visit is tried, each followed by the `svf-imm` rule to the end of the shift, on 8 imagined futures (what has not been seen is drawn afresh; a parked module is bad with its posterior probability), the same futures for every candidate; the base rule's own choice is kept unless another visit is better by more than 2 s of mean makespan (without that margin, sampling noise made it worse than its base).

**Offline best** (`search.offline_best`): a pilot beam search on the true draws: every possible visit at each step, each child scored by completing the shift with four rules (svf-imm, svf-bat, srt-imm, lw-imm), the 16 best kept per step. Every completion is a feasible schedule; the best is kept. Every search minimizes makespan + 1000 s per skipped retest, so none buys time by binning first fails. Since judged modules per shift are fixed (all modules are judged except the rare insertion misses, drawn per module whatever the tester), maximizing judged per hour is minimizing the makespan.

**How good is the beam?** (`search_checks.json`, the 60-240 s cell with 5 % false fails)
- against an exhaustive search (every visit sequence, repeated states and hopeless branches cut) on 12-module shifts: the beam found the best schedule in 17 of 20 shifts for each cell. 19 of 20 exhaustive searches per cell completed within 3 M nodes; among those the beam is on average 0.02 % (scripted) and 0.23 % (learned) short, at most 0.1 % and, in one learned shift, 3.6 %;
- on 40-module shifts (8 per cell), widths 4 / 16 / 64 give 37.81 / 38.03 / 38.08 /h (scripted) and 42.39 / 42.47 / 42.68 /h (learned): a beam 4 times wider adds 0.1-0.5 %.

So the offline numbers below are within about 1 % of the true best schedule, and if anything understate the offline lead by that much.

**Bounds.** `makespan_bound`: the robot's mandatory work, and the testers' busy time (each test holds its tester from its module's fetch to the end of its sort) shared over the three, both at their cheapest. Valid but loose (it ignores the ramp, the drain and the robot's conflicts): it says at most "+15-30 %" and decides nothing. The **steady-state ceiling** (`search.ceiling`): the best mix of visits per hour under both the robot's and the testers' time, from mean times (no ramp or drain, so a 40-module shift stays below it).

## 4. The headroom check

Each scenario: 50 sampled shifts of 40 modules (sensitivity runs: 30 shifts; 120-module shifts: 12), every policy on the same shifts. Gaps are paired per shift, with 95 % t-intervals across shifts. "Today" is v4.1's rule (`lw-imm`).

**The main sweep** (50 shifts of 40 modules each):

| scenario | today (lw-imm) /h | best rule | best rule /h | best rule - today | look-ahead /h | offline best /h | offline - best rule (95 % CI) | look-ahead - best rule | bound - best rule | ceiling /h (robot, testers) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted_v41 | 47.5 | svf-imm | 51.1 | +7.6 % | 51.1 | 51.5 | +0.6 % (+0.5, +0.8) | -0.1 % (-0.3, +0.1) | +21.9 % | 55.6 (63.7, 96.1) | no headroom |
| scripted_60-120s_ff2 | 44.3 | svf-imm | 45.0 | +1.6 % | 45.2 | 46.2 | +2.7 % (+2.4, +3.0) | +0.4 % (+0.1, +0.8) | +30.1 % | 48.7 (59.1, 63.6) | no headroom |
| scripted_60-120s_ff5 | 43.3 | svf-imm | 44.0 | +1.6 % | 44.1 | 45.2 | +2.7 % (+2.4, +3.1) | +0.1 % (-0.2, +0.4) | +30.3 % | 47.7 (57.9, 62.3) | no headroom |
| scripted_60-120s_ff10 | 41.8 | svf-imm | 42.5 | +1.6 % | 42.5 | 43.9 | +3.2 % (+2.9, +3.5) | +0.0 % (-0.4, +0.4) | +30.1 % | 46.1 (56.0, 60.2) | marginal |
| scripted_60-240s_ff2 | 37.5 | svf-imm | 37.9 | +0.9 % | 38.0 | 39.3 | +3.9 % (+3.4, +4.5) | +0.4 % (-0.1, +0.9) | +31.5 % | 46.1 (59.1, 46.1) | marginal |
| scripted_60-240s_ff5 | 36.6 | svf-imm | 37.0 | +1.1 % | 37.0 | 38.6 | +4.2 % (+3.8, +4.7) | +0.1 % (-0.5, +0.6) | +31.6 % | 45.2 (57.9, 45.2) | marginal |
| scripted_60-240s_ff10 | 35.4 | svf-imm | 35.7 | +1.1 % | 35.7 | 37.4 | +4.7 % (+4.2, +5.2) | -0.0 % (-0.5, +0.5) | +31.7 % | 43.7 (56.0, 43.7) | marginal |
| scripted_120-240s_ff2 | 34.9 | svf-imm | 35.1 | +0.9 % | 35.2 | 36.4 | +3.5 % (+3.2, +3.9) | +0.1 % (-0.3, +0.6) | +23.2 % | 40.5 (59.1, 40.5) | marginal |
| scripted_120-240s_ff5 | 34.0 | svf-imm | 34.4 | +1.1 % | 34.4 | 35.7 | +3.8 % (+3.4, +4.2) | +0.2 % (-0.3, +0.8) | +23.4 % | 39.6 (57.9, 39.6) | marginal |
| scripted_120-240s_ff10 | 32.9 | svf-imm | 33.2 | +0.9 % | 33.4 | 34.6 | +4.3 % (+3.9, +4.8) | +0.6 % (+0.0, +1.2) | +23.6 % | 38.3 (56.0, 38.3) | marginal |
| learned_v41 | 61.0 | svf-imm | 63.5 | +4.1 % | 63.5 | 63.6 | +0.2 % (+0.1, +0.2) | +0.0 % (+0.0, +0.0) | +17.1 % | 65.9 (71.2, 108.9) | no headroom |
| learned_60-120s_ff2 | 54.8 | svf-imm | 55.2 | +0.8 % | 55.1 | 56.2 | +1.8 % (+1.5, +2.1) | -0.2 % (-0.6, +0.2) | +24.4 % | 59.2 (66.2, 69.6) | no headroom |
| learned_60-120s_ff5 | 53.5 | svf-imm | 53.9 | +0.9 % | 53.9 | 55.0 | +2.1 % (+1.8, +2.4) | -0.2 % (-0.5, +0.1) | +24.5 % | 57.9 (64.8, 68.1) | no headroom |
| learned_60-120s_ff10 | 51.6 | svf-imm | 52.1 | +1.0 % | 51.9 | 53.2 | +2.3 % (+2.0, +2.5) | -0.2 % (-0.6, +0.1) | +24.3 % | 56.0 (62.6, 65.9) | no headroom |
| learned_60-240s_ff2 | 42.6 | svf-imm | 42.8 | +0.4 % | 42.9 | 44.3 | +3.7 % (+3.3, +4.1) | +0.3 % (-0.2, +0.7) | +21.3 % | 49.2 (66.2, 49.2) | marginal |
| learned_60-240s_ff5 | 41.6 | svf-imm | 41.8 | +0.5 % | 42.0 | 43.5 | +4.0 % (+3.5, +4.4) | +0.3 % (-0.1, +0.8) | +21.4 % | 48.2 (64.8, 48.2) | marginal |
| learned_60-240s_ff10 | 40.2 | svf-imm | 40.4 | +0.4 % | 40.2 | 42.2 | +4.5 % (+4.0, +5.0) | -0.3 % (-0.9, +0.3) | +21.5 % | 46.6 (62.6, 46.6) | marginal |
| learned_120-240s_ff2 | 38.5 | svf-imm | 38.7 | +0.6 % | 38.8 | 39.9 | +3.0 % (+2.6, +3.4) | +0.3 % (-0.2, +0.8) | +16.3 % | 42.8 (66.2, 42.8) | no headroom |
| learned_120-240s_ff5 | 37.7 | svf-imm | 37.9 | +0.5 % | 37.8 | 39.1 | +3.3 % (+2.9, +3.8) | -0.0 % (-0.4, +0.3) | +16.5 % | 41.9 (64.8, 41.9) | marginal |
| learned_120-240s_ff10 | 36.4 | svf-imm | 36.6 | +0.6 % | 36.5 | 37.9 | +3.6 % (+3.1, +4.0) | -0.4 % (-0.9, +0.1) | +16.4 % | 40.5 (62.6, 40.5) | marginal |

**Sensitivity runs** at the 60-240 s cell with 5 % false fails (30 shifts; `long120`: 12 shifts of 120 modules): one buffer place, test CV 15 %, tester differences ±25 %, no retests, long shifts:

| scenario | today (lw-imm) /h | best rule | best rule /h | best rule - today | look-ahead /h | offline best /h | offline - best rule (95 % CI) | look-ahead - best rule | bound - best rule | ceiling /h (robot, testers) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted_sens_buffer1 | 37.1 | svf-imm | 37.5 | +1.1 % | 33.7 | 38.2 | +1.8 % (+0.6, +3.0) | -10.2 % (-11.6, -8.9) | +31.0 % | 45.5 (58.3, 45.5) | no headroom |
| scripted_sens_cv15 | 36.8 | lw-imm | 36.8 | +0.0 % | 36.6 | 38.8 | +5.4 % (+4.8, +6.0) | -0.4 % (-1.3, +0.5) | +33.9 % | 45.6 (58.3, 45.6) | headroom |
| scripted_sens_spread25 | 36.8 | svf-imm | 37.0 | +0.4 % | 37.1 | 39.0 | +5.5 % (+4.7, +6.2) | +0.5 % (-0.5, +1.4) | +38.5 % | 45.1 (58.3, 45.1) | headroom |
| scripted_sens_noretest | 40.3 | srt-imm | 40.7 | +0.9 % | 40.7 | 41.6 | +2.2 % (+1.8, +2.7) | +0.0 % (-0.6, +0.6) | +32.0 % | 49.7 (63.7, 49.7) | no headroom |
| scripted_sens_long120 | 37.7 | svf-imm | 38.0 | +0.9 % | 37.9 | 39.2 | +3.2 % (+2.5, +3.8) | -0.2 % (-1.1, +0.7) | +28.3 % | 45.3 (57.8, 45.3) | marginal |
| learned_sens_buffer1 | 42.2 | svf-imm | 42.5 | +0.7 % | 37.4 | 43.2 | +1.8 % (+0.9, +2.8) | -11.8 % (-13.3, -10.3) | +20.9 % | 48.5 (65.2, 48.5) | no headroom |
| learned_sens_cv15 | 41.9 | lw-imm | 41.9 | +0.0 % | 41.3 | 43.6 | +4.0 % (+3.4, +4.5) | -1.5 % (-2.1, -0.9) | +22.6 % | 48.7 (65.2, 48.7) | marginal |
| learned_sens_spread25 | 42.0 | lw-imm | 42.0 | +0.0 % | 41.8 | 44.1 | +4.9 % (+4.3, +5.5) | -0.5 % (-1.4, +0.5) | +28.4 % | 48.1 (65.2, 48.1) | marginal |
| learned_sens_noretest | 46.1 | svf-imm | 46.1 | +0.0 % | 46.0 | 46.9 | +1.8 % (+1.5, +2.2) | -0.1 % (-0.5, +0.3) | +21.4 % | 53.0 (71.2, 53.0) | no headroom |
| learned_sens_long120 | 43.1 | svf-imm | 43.2 | +0.1 % | 43.0 | 44.4 | +2.9 % (+2.4, +3.3) | -0.4 % (-0.9, +0.1) | +17.9 % | 48.4 (64.6, 48.4) | no headroom |

How to read it:
- **Today** is v4.1's rule, longest waiting first (`lw-imm`). **Best rule** is the best of the 12 rules on the same shifts, among those that keep their retests. The `bat` (batch) retest variants often scored a little higher, but only because they bin first fails unretested when the buffer fills (0.1-0.7 skipped retests per shift); retesting at once (`imm`) skips none with 2 buffer places.
- **Verdict:** offline − best rule below 3 %: no headroom; 3-5 %: marginal; 5 % or more: headroom (the plan's gate).
- The **bound** column is the makespan bound of section 3: valid but loose, it decides nothing. The **ceiling** is steady-state (no start or end of shift), from mean times; the cell is robot-bound where the robot figure is the lower one (v4.1 settings) and tester-bound where the testers' is (every v4.3 range but 60-120 s).
- **`sens_buffer1`** (one buffer place): every rule skips 0.2-0.4 retests per shift and the offline best none, so its +1.8 % comes with better quality. The look-ahead's −10 to −12 % there is an artifact: in its imagined futures a skipped retest costs 1000 s, so it holds back unloads it should make. It is not a meaningful result for that row.
- **Modules not tested** (insertion misses, sent to rework) are the same for every policy, as designed: 0.8 per 40-module shift in the scripted cell, 0.04 in the learned one (`summary.json`, `not_tested_per_shift`). The false rejects (good modules binned: the camera's rejects, and good modules that fail twice) are also the same for every policy, about 1.7-2.3 per shift (`false_rejects_per_shift`).

## 5. Findings

**1. Today's rule leaves throughput on the table, and a one-line rule takes it.** At v4.1's settings the cell is robot-bound, so throughput is set by the robot's time per module. Longest-waiting serves the three testers in turn, but a visit to the pneumatic tester costs the robot 56.5 s against 79.7 s for the lid or drawer (scripted; 50.6 s against 60-61 s learned). Serving the cheap tester whenever it is ready (`svf`) gives +7.6 % (scripted) and +4.1 % (learned). The offline best is then only +0.6 % / +0.2 % higher, with intervals of ±0.1-0.2 %. The cost: the lid tester is served less often, so its modules wait longer (a lead-time cost, not a throughput one). The early "+6.8 % offline headroom at v4.1 settings" seen with the first rule set was this effect, not room for a learned scheduler.

**2. The v4.3 tests turn the cell tester-bound.** With 60-240 s tests the testers run 56 % (scripted) to 64 % (learned) of the time and the robot waits 17-25 % of the shift; with 120-240 s, 63-69 % and 23-32 %. Throughput falls from 51 /h (scripted, v4.1 settings with svf) to 33-45 /h, and retesting costs about 9-10 %: without retests the 60-240 s, 5 % cell runs 40.7 /h (scripted) and 46.1 /h (learned) instead of 37.0 and 41.8 /h, but bins about 1.5 more good modules per 40-module shift (3.4 against 2.0 false rejects).

**3. The rules are close to each other; the order matters only at the margins.** In the v4.3 cell, all sensible rules except the fixed cycle are within about 1.5 % of each other. The fixed cycle (`cyc`) is the worst, 2-10 % below the best rule (it waits for the next tester in turn while another is done); random is 20-40 % below. Retesting at once is right: batching retests fills the 2-place buffer and then skips retests.

**4. Where the offline lead comes from.** On the first 20 shifts of the scenarios with the largest gaps, against `svf-imm` (`diagnosis.json`):

| scenario | look-ahead, 8 futures | look-ahead, 32 futures | look-ahead given the true future | offline best |
|---|---|---|---|---|
| scripted_60-240s_ff5 | +0.2 % (-0.8, +1.2) | +1.3 % (+0.4, +2.2) | +2.1 % (+1.5, +2.7) | +4.3 % (+3.4, +5.1) |
| scripted_120-240s_ff10 | +0.6 % (-0.4, +1.6) | +0.6 % (+0.1, +1.2) | +2.3 % (+1.6, +3.0) | +4.2 % (+3.5, +4.8) |
| learned_60-240s_ff5 | +0.8 % (+0.0, +1.5) | +0.7 % (-0.1, +1.4) | +1.9 % (+1.3, +2.6) | +3.9 % (+3.1, +4.7) |
| learned_120-240s_ff10 | -0.7 % (-1.3, -0.1) | -0.1 % (-0.8, +0.6) | +1.5 % (+0.8, +2.2) | +3.2 % (+2.5, +3.8) |
| scripted_sens_spread25 | -0.1 % (-1.4, +1.2) | +1.9 % (+0.8, +3.1) | +3.0 % (+2.1, +3.8) | +5.1 % (+4.2, +6.0) |
| learned_sens_spread25 | -0.2 % (-1.3, +0.8) | +1.5 % (+0.4, +2.5) | +2.8 % (+2.1, +3.5) | +5.1 % (+4.2, +6.1) |

Reading it: the plain look-ahead (8 imagined futures) gets −0.7 to +0.8 %, inside its intervals. With 32 futures it gets −0.1 to +1.9 %. Even with the *true* future, choosing the best next visit (then following the rule) gets only half the offline lead. The other half needs the whole future and a plan over many visits. Part of it is the end of a short shift: in 120-module shifts the offline lead is +3.2 % (scripted) and +2.9 % (learned), against +4.2 % and +4.0 % in 40-module shifts. What the offline search exploits is knowing which family comes next off the conveyor, how long each test will really take, and which modules will fail, and so leaving the right tester free at the right time. A scheduler running in the cell has none of that.

**5. What would make the headroom larger.** Bigger differences between testers for a family (±25 % instead of ±10 %: +5.5 % scripted, +4.9 % learned) and noisier tests (CV 15 %: +5.4 %, +4.0 %) push the offline lead to about 5 %. The false-fail rate adds about 0.4-0.8 points from 2 to 10 %. A single buffer place makes the rules skip retests, which the offline schedule avoids, so its throughput lead shrinks to +1.8 %. Even where the offline lead reaches 5 %, the online look-ahead gains between −1.5 and +0.5 % (8 futures) and up to +1.9 % (32 futures), so the gain a learned scheduler could realistically reach stays at 1-2 %.

## 6. What this means for v4.3

- **The gate fails as the plan wrote it.** The offline best beats the best rule by 3.0-4.7 % in the planned 60-240 s cell (marginal, never 5 %), and online, with the information any scheduler has, there is about 0-2 %. By the plan's rule ("or the cell changes further, or the finding is reported"), this is reported, and no scheduler is trained for this cell.
- **Adopt `svf` as the cell's scheduler**, in the scripted cell and in the all-RL cell alike, and make it the baseline any learned scheduler must beat (not longest-waiting, which is 0.4-7.6 % worse). It is the cluster-tool literature's lesson: dispatching rules that know the robot's costs are near-optimal in small cells. Wiring it into `TestCellController.choose` is a few lines (the cell knows each tester's kind; mean visit times come from `timing_*.json` or the cell's own log), and it should be checked in physics on a few shifts.
- **If a learned scheduler is still wanted** for the "every job learned" story, it should be planned as a tie: "RL matches the best rule, and here is why" (the research's honest expectation for a cell like this), not as a win. Or the cell would have to change further to make room: larger per-tester differences, much noisier tests, or a changed visit structure (a second gripper, or staging the next module at the buffer so a door can be opened while a module waits). Each of these is a design change to approve, not a setting to tune. Even then the realistic online gain looks like 1-2 %, and a masked-PPO scheduler would be measured against a 32-future look-ahead that already gets that.
- **Refit before any final call.** v4.2 changes every skill's time (realistic sensing, compliant unload, real pockets). `timing.fit` refits from the v4.2 cell's shifts in seconds, and the whole check reruns in about 1.5 h (two processes). The finding that matters, that visit costs differ by tester kind and a rule should use them, does not depend on the exact times.

## 7. Limits

- The model is fitted on 24 physics shifts (720 modules) of v4.1's cell. v4.2 changes the cell (realistic sensing, compliant unload, real pockets, slower or faster skills); its times must be refitted from the v4.2 shifts before any final call, which `timing.fit` does from any result JSON.
- No door failures, operator stops, scanner misreads (2 in 180 modules), conveyor gaps or tray-swap times: none is a scheduling decision, but each makes real shifts a little less regular than the model's.
- The v4.3 numbers (families, ranges, false-fail rates, buffer size) are assumptions to sweep, as the research says; the research found no measured retest-recovery figure.
- The visit structure is v4.1's, fixed. A cell that could hold a fetched module while opening a door (a second gripper, or a buffer used to stage the next module) would change what a scheduler can decide.
- The offline best is a heuristic within about 1 % of optimal (section 3), not a proven optimum; no CP-SAT model was built (the exhaustive search on small shifts was simpler), so no OR-Tools dependency was added.

## 8. Reproduce

```
uv run python scripts/sched_headroom.py          # fit, validate, search checks, sweep, summary (~1.5 h, one process ~170 MB)
uv run python scripts/sched_headroom.py --only learned --no-checks   # a second process, in parallel
uv run python scripts/sched_headroom.py --summary-only
uv run pytest tests/test_scheduling.py
```
Outputs: `timing_{scripted,learned}.json` (fitted times), `validation.json`, `search_checks.json`, `shifts/<scenario>.json` (every policy's KPIs per shift), `summary.json`, `summary.md`.
