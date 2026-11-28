# v4.2 candidates (a proposal, not decisions)

*Written on 2026-11-27, from v4.1's two one-shot results and the parts of v4.1 still running. Nothing here is decided. It collects what v4.1 left open, what each candidate would learn, the scripted baseline it would be judged against, what it would cost, what could go wrong and what a target could look like. It ends with three scopes, one recommended, and the questions only the user can answer. If a scope is adopted, its targets go into a `v4_2_targets.md` before any v4.2 training, under the project's usual rules: the learned skill is the headline and a fair scripted baseline runs beside it on the same episodes; targets and held-out sets are committed before training; 3 seeds, each judged on its own; 95 % Wilson intervals and exact McNemar tests on paired episodes; at most 3 development rounds per skill, fixed in advance; a lock commit, then one one-shot run; every result reported as it comes, misses included. Simulation only.*

*Sources: [v4_1_plan.md](v4_1_plan.md) (section 8, "Not in v4.1"), [v4_1_targets.md](v4_1_targets.md) (both one-shots as they came), [v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md), [v4_plan.md](v4_plan.md) and [v4_targets.md](v4_targets.md) (v4.0's leftovers), [results.md](results.md), and the scripted test cell's development run (`results/v4/test_cell/feel_v2_search_planned_n30_seeds1-2-3.json`, at `d67ecee`).*

## What v4.1 says so far

### Known (both one-shots run once, 2026-11-27)

- **The learned insertion works, and is far more reliable than the industrial script.** Pure PPO, with no demonstrations: 99.67 % pooled on `insertion_final_v1` (596, 600 and 598 of 600), against 80.5 % for the force-guided search and 48.7 % for straight-down. I1 and I2 were met, and so was I3's success bar.
- **It missed its time bar (I3).** On the episodes both complete it is 27.6 % faster than the search, against a 40 % bar (median 6.30 s against 8.70 s). Most of the remaining time is not the policy's. A built-in release-and-retract, the same motion and speed the search uses, takes about 3.4 s of every success for both of them. The miss was forecast once that retract was fixed (2026-11-26).
- **It missed its force bar (I4).** Median peak force on the nest is 15.3 N against the search's 12.7 N, with a maximum of 35.7 N; none came near the 50 N damage limit. A check of the committed rows (2026-11-27) found the peaks do not cluster at the layer's 15 N: they spread from about 11 to 20 N and differ by seed (14.2, 15.3, 16.1 N), and the layer's 15 N applies to the robot's summed vertical force at 20 Hz, not to the single-contact peak I4 measures. A better-fitting reading, not yet proven: the learned skill pushes harder overall (median total push 21 N against the search's 11 N), in the 15–30 N band where neither the layer nor the reward (from 20 N) acts, with short spikes on top. A per-step force trace from a replay would settle it.
- **Every learned failure is a timeout, not a release problem** (6 of 1,800). The evaluator's `not_released` label means the hand never let go, and none of the six was seated: with the camera 1.5–2.7 mm off, the policy did not find the hole and lifted the module back up (21–28 cm above the nest), holding it until the budget ran out. That is why the seated-detection release recovered only one. On the harder stretch set (camera σ 1.5 mm, clipped at 4 mm, against training's 0.8 and 3 mm) the same failure grows with camera error: seed 2 failed 27 of 47 nests with the camera 3–5 mm off and 0 of 91 under 1 mm.
- **Limits that stay:** the module is held rigidly by the grasp assist (a weld), so it cannot give in the fingers as it would on hardware, and jams are harsher than real. Clearances below 0.25 mm are not claimed (Phase 0: the simulator does not resolve them at the 2 ms timestep).
- **The learned door on testers met all four bars (D1–D4)** on `door_final_v2`: 98.33 % pooled against `feel_v2`'s 98.50 %, 59.6 % fewer steps (about 2.5× faster), median peak force 17.5 N against 21.6 N, and slams 1, 4 and 0 of 400. v4.0's door had missed its force bar (T4), and its line run (T5) showed it depended on its hand-over. v4.1 trained from wide hand-overs (3–35 cm above the bar) and met the force bar.

### Pending evidence: not a finding yet

- **The door's force inside the cell.** In a 3-module smoke run of the learned cell, learned lid opens peaked at **84–94 N** against `feel_v2`'s 9–12 N. That is three modules, and the cell's development shifts are checking it now. Until they report, it is a question, not a result. Candidate 3 depends on it.

### Unknown: still running or not yet computed

- **The cell comparison** (learned cell against scripted cell on the final shifts): C1 throughput, C2 modules not tested, and C3 quality.
- **The insertion stretch set** (`insertion_stretch_v1`: camera error σ 1.5 mm, yaw σ 1°).
- **Time until release** (the secondary insertion measure agreed on 2026-11-26).
- ~~**D5, door no-forgetting**~~ now in (2026-11-27): v4.1's door on v4.0's lid set 373 / 387 / 391 against v4.0's 399 / 394 / 400; seeds 0 and 2 significantly worse, mostly on right-sliding lid opens; seed 1 slams 13 times. A door round in v4.2 should include v4.0's lids in training and a no-forgetting bar.

Several candidates below lean on these numbers, so the user may want them in before choosing (open question 1).

### Where the robot's time goes in the scripted cell

This table matters for the scheduler. It comes from the scripted cell's development run: search insertion, `feel_v2` door, 3 shifts × 30 modules, 45 s tests, 6,520 simulated seconds in all.

| Robot activity | Share of the shift |
|---|---|
| insert | 20.8 % |
| fetch from the conveyor (pick) | 18.4 % |
| sort | 13.6 % |
| unload | 10.6 % |
| drive along the rail | 10.2 % |
| vision (inspection on the fly) | 8.6 % |
| open the door | 8.6 % |
| close the door | 8.4 % |
| unjam | 0.6 % |
| **wait** | **0.05 % (3 s of 6,520 s)** |

The testers were in use **20.5 %** of the time on average.

**What it means:** in v4.1's cell **the robot is the bottleneck, not the testers.** The robot almost never waits, and the testers stand idle four-fifths of the time. Which tester the robot serves next can barely change throughput when every tester is ready long before the robot gets to it. Throughput here is decided by how fast the robot's skills are. That is exactly what C1 (learned cell against scripted cell) measures.

## The candidates

A **round** is one 3-seed training run, its development evaluation, and the diagnosis before the next run. At v4.1's pace (the door's three rounds ran within about two days; the insertion took a stopped round, three one-seed pilots and one full round over about three days), a round is roughly a day. Day counts are project days, and they are rough: this project's skills have taken more rounds than planned, and the 3-round limit means a hard skill may simply miss.

### 1. A learned scheduler: which tester to serve next

- **What it is:** a policy that decides, each time the robot comes free, what it does next: serve tester A, B or C (open it, unload, reload, close), fetch the next module, or wait. Today a scripted rule decides: the tester that has waited longest (`control/test_cell.py`, "Which tester next").
- **Why (the evidence):**
  - [v4_1_plan.md](v4_1_plan.md) names a learned scheduler as the strongest v4.2 candidate. Machine tending is a scheduling problem at heart, and a learned decision-maker adds a different kind of RL to the project (choosing among discrete actions, not moving an arm).
  - **But the evidence above says that in v4.1's cell there is almost nothing to schedule:** the robot waits 0.05 % of the time, and the testers are idle 80 %. A scheduler only has something to gain when the testers, not the robot, are the bottleneck. That needs longer or more varied tests, more testers, retests after a fail, testers that fault, or a second station in series (candidate 5).
  - The project has been here twice before. For routing, and then for recovery, a search showed the hand-written rules were already near-optimal. v3's learned recovery planner beat every rule in its fast symbolic cell and **not** in physics, because the symbolic cell did not model what mattered (see [results.md](results.md), "Recovering from knocks").
- **The learned part:** PPO over a few discrete actions (serve A, serve B, serve C, fetch, wait). It reads each tester's state (empty, testing, done, faulted), the time since its test started, where the robot is on the rail, and what the robot holds. Its reward is judged modules per hour, as a small cost per second of shift. It is trained in a fast **discrete-event model** of the cell: a simulation that skips the physics and only advances a clock, with each activity's duration drawn from the times logged in physics runs, the way v3's `supervisor/symbolic.py` and its `Calibration` did. Training takes minutes there. The policy is then run in the physics cell, which is the only result that counts.
- **The fair scripted baseline:** the best of a small family of rules, chosen on development shifts: longest-waiting (today's), nearest-on-the-rail, earliest-to-finish, and a variant of each that fetches the next module while a test still runs. Beside it, as an upper reference that is not a baseline, a per-shift search that knows the future.
- **Rough effort:** headroom gate ½–1 day (the discrete-event model, the rule family, the search); if it passes, 1–3 short rounds plus a physics check, 2–4 days. Changing the cell so that scheduling matters adds 1–3 days, or much more if it means candidate 5.
- **Risks:**
  - **No headroom.** This is the likeliest outcome in the current cell, and possible even after it is changed.
  - **A gap between the model and physics,** as v3 had: retries, unjams and door failures change durations in ways the model may not capture.
  - **Changing the cell to make room for a scheduler** (for example longer tests) also changes what v4.1's numbers mean. Results must say which cell they are on.
- **What a target might look like:**
  - **S0, the headroom gate, before any training:** in the calibrated model, on 1,000 model shifts of the cell as v4.2 would run it, the per-shift search beats the best rule by at least 5 % in judged modules per hour. If it does not, that is reported as the finding and no scheduler is trained. (This is the gate drafted in [machine_tending_candidates.md](machine_tending_candidates.md), C5.)
  - **S1, in physics, on held-out final shifts:** judged modules per hour higher than the best rule's, pooled over the shifts, with a paired test on per-shift throughput (a Wilcoxon signed-rank test would be new to the project).
  - **S2:** modules not tested no more than the rule's, pooled.
  - **S3 (reported):** throughput in the model against physics, for both the rule and the policy, so any model-to-physics gap is visible.

### 2. The insertion's leftovers: time without the retract, force, and the release

- **What it is:** a v4.2 insertion round aimed at what v4.1 missed or left untidy. I3's time and I4's force stay **missed** in v4.1's record. Any new bar is a v4.2 target on a fresh final set, not a re-reading of v4.1's result.
- **Why (the evidence):**
  - **Time:** the shared 3.4 s retract is in both timings, and the policy cannot speed it up. A rough subtraction from the medians gives about 2.9 s for the learned skill against about 5.3 s for the search, which would be about 45 % shorter. Medians do not subtract exactly, so this is a guess until the measured time until release is in (pending).
  - **Force:** 15.3 against 12.7 N at the median. If the 15 N limit along the axis in the learned controller is the cause (a hypothesis, above), lowering it is a change to the controller, not just to the policy.
  - **Finding the hole under larger camera error:** none of the 6 learned failures was seated; the policy did not find the hole and lifted the module back up. On the stretch set this grows with camera error.
- **The learned part:** each seed's v4.1 insertion policy, warm-started and trained further with PPO (still no demonstrations, as the user decided for v4.1). Possible changes, each one to be checked on development episodes first:
  - **(a) Force:** the force penalty starts lower (20 N → about 10 N), and/or the controller's limit along the axis is lowered (15 N → about 10 N). Expect a trade against time.
  - **(b) Time:** make the time until release the measured time; or give both the policy and the search the same faster retract; or let the policy do its own retract (more to learn, and a risk of dragging the module back out).
  - **(c) Finding the hole:** train with a wider camera error (training clips it at 3 mm; the stretch set reaches 4 mm) and make lifting away from the nest cost what it earned; the release itself is not where the failures are.
- **The fair scripted baseline:** the frozen search (`8e884b2`), unchanged, on the same episodes, with straight-down as the naive reference. If the retract changes, it changes for both.
- **Rough effort:** 1–2 rounds, 2–3 days, plus a fresh final set (`insertion_final_v2`, 600 episodes) drawn before training.
- **Risks:**
  - Lowering force usually costs time, and the reverse.
  - Measuring time without the retract can look like moving the goalposts. It is honest only if v4.1's miss stays on the record, and the new bar is set before the new round trains and judged on a new final set.
  - v4.1's policies are already at 99.67 %, so the success bar is mainly about not losing reliability.
- **What a target might look like (on `insertion_final_v2`):**
  - **R1:** success at least 95 % for every seed, and no significant drop against v4.1's locked policies on the same episodes (exact McNemar).
  - **R2:** median time until release at least 40 % shorter than the search's, pooled, on the episodes both complete. The full time, retract included, is reported beside it.
  - **R3:** median peak nest force no higher than the search's, pooled; the 50 N limit stays part of success.
  - **R4 (reported, or a bar if the user wants one):** the industry-style check (about 600 trials without a failure, "99.5 % at 95 % confidence") per seed. Seed 1 met it in v4.1.

### 3. The door's force inside the cell (conditional on the pending evidence)

- **What it is:** if the cell's development shifts confirm that learned lid opens push much harder in the cell than in the door's own environment, find out why and fix it.
- **Why (the evidence):** only the 3-module smoke run so far: learned lid opens 84–94 N against `feel_v2`'s 9–12 N, while on `door_final_v2` the learned door was gentler than `feel_v2` (17.5 against 21.6 N). **If the dev shifts do not confirm it, this candidate drops out.** If they do, the first job is a diagnosis. Some possible causes, none of them checked:
  - the cell hands the door over from a start the door env did not train on (v4.0's T5 lesson);
  - the cell's testers differ from the door env's in some way, such as the stop or the latch;
  - force is measured differently in the cell than in the env.
- **The learned part:** a door round, warm-started from v4.1's locked door, with training starts and testers drawn the way the cell presents them. If the cause is a hand-over or a measurement and not the policy, there is no training at all.
- **The fair scripted baseline:** `feel_v2` in the same cell, on the same shifts, as in v4.1.
- **Rough effort:** diagnosis ½–1 day; 0–2 rounds, 0–2 days.
- **Risks:** the fix may cost the door's speed; the cell's shifts are slow to run; and a cause in the cell (not the policy) would make it a cell fix with nothing learned.
- **What a target might look like:**
  - **DC1:** on the cell's final shifts, the median peak door force of learned lid and drawer moves is no higher than `feel_v2`'s, with no move above a damage limit agreed beforehand (for example 50 N, as for the nest).
  - **DC2:** `door_final_v2` success and speed not significantly worse than v4.1's locked door (a check that nothing was forgotten).

### 4. Learned picking or learned inspection

- **What it is:** replace one of the cell's scripted steps with a learned one. Either the **pick** from the conveyor (18.4 % of robot time, the second-largest share), or the **inspection** (8.6 %).
- **Why (the evidence):**
  - [v4_1_plan.md](v4_1_plan.md) left both out to keep v4.1 to one new learned skill.
  - **Picking** is the larger share of robot time.
  - **Inspection** has little to win on quality: on the development shifts the classical vision had 0 escapes and 2 false rejects (residue read as a mark) in 89 modules.
- **The learned part:**
  - **Picking:** the project already has a learned grasp, `grasp_anypose9` (v3.2, PPO), run through `StationView`. In Milestone 9 an earlier learned grasp ran at the belt unchanged, 2,010 of 2,010 picks per seed. Try it zero-shot on modules on the conveyor first, and train a round only if it misses.
  - **Inspection:** a defect classifier on rendered images would be **supervised learning, not RL**, which does not fit the RL-first framing. An RL version would learn *how to look*: how to turn the module in front of the camera, and when it has seen enough. It would trade time against a wrong call. That is new and uncertain.
- **The fair scripted baseline:** the cell's scripted pick, and the classical inspection (`perception/inspection.py`), on the same modules.
- **Rough effort:** picking 0–2 rounds, 1–3 days (mostly a conveyor pick set and checks); RL inspection 3–5 days, with high uncertainty.
- **Risks:**
  - The module is 40 × 40 × 60 mm and keyed. A pick also fixes the module's place in the hand, which the insertion then has to live with, so a new pick could change the insertion's success.
  - For inspection: little headroom, and a supervised classifier would not be an RL result.
- **What a target might look like:**
  - **P1:** pick success at least 99.5 % for every seed on a held-out conveyor pick set (as v3.2's cell pick checks), paired with the scripted pick.
  - **P2:** median fetch time shorter than the scripted pick's.
  - **P3:** in the cell, the insertion's first-try seat rate not significantly lower with the learned pick than with the scripted one.

### 5. A second machine and a flip

- **What it is:** the old v4.1 of [v4_plan.md](v4_plan.md), set in the test cell. Every module goes through two stations in series, for example a programming (flash) station, then the functional tester, with a flip between them so that the second station sees the other face. The flip would reuse v3's learned turning skill (the stand-up), taught to land on a *specific* face.
- **Why (the evidence):**
  - It is the one change that gives a scheduler a real problem. Two stations in series with one robot is a flow shop: the decisions about what waits where, and when, matter far more than in v4.1's three parallel testers.
  - It also brings back a learned skill the project already has.
- **The learned part:** the flip (a learned turn of the keyed module onto a commanded face), plus the scheduler of candidate 1 if its headroom gate passes on this cell.
- **The fair scripted baseline:**
  - a scripted flip: place the module, re-grasp it turned, and place it again;
  - the best scheduling rule, as in candidate 1.
- **Rough effort:** the station and the rail layout 2–3 days; the flip 2–4 rounds (the stand-up took 12 rounds across v3, so this is the riskiest estimate here), 3–5 days; the cell and its evaluation 2 days. About 2 weeks.
- **Risks:**
  - The flip of a 60 mm keyed module is new, and the stand-up's history says turning skills are hard.
  - The cell grows, and v4.1's cell numbers no longer compare one to one.
  - A flip may not be how electronics modules are really handled. The second station is plausible; the flip may be the weaker part of the story.
- **What a target might look like:**
  - **F1:** flip to the commanded face at least 95 % for every seed on a held-out set, against the scripted re-grasp flip (success and time).
  - **F2:** the series cell's throughput, learned against scripted, as C1.

### 6. A harder insertion: a compliant grasp, then a tighter clearance

- **What it is:** make the insertion more like the real thing, in two steps.
  - **(a) A compliant grasp.** Replace the rigid weld during the insertion with a spring-damper joint between the hand and the module, so the module can tilt and shift a little in the hand. This is what real fingers do, and what a passive compliance device (an RCC, "remote centre compliance" wrist) is built for.
  - **(b) Tighter clearance,** below 0.25 mm. Only after a new contact probe shows the simulator resolves it, which probably needs a smaller timestep.
- **Why (the evidence):**
  - v4.1 states both as limits: "the grasp assist is rigid" and "clearances below 0.25 mm are not claimed".
  - With 99.67 % at 0.25–0.5 mm, the current task is nearly solved. A harder one is where the gap between the learned skill and the search could widen or close.
  - The stretch set (pending) will show how the current policies cope with larger camera errors.
- **The learned part:** the insertion policy, warm-started from v4.1's, trained with PPO on the compliant grasp, and later at tighter clearance.
- **The fair scripted baseline:** the frozen search with the **same** compliant grasp (it is a property of the hand, not of the controller), and straight-down.
- **Rough effort:**
  - (a): the joint and its checks 1–2 days, 1–2 rounds;
  - (b): a contact probe at 1 ms or less (½–1 day), then 1–2 rounds. A smaller timestep roughly doubles the compute per simulated second.
- **Risks:**
  - The compliance's stiffness is a free parameter that changes the result, so it needs a stated reason (for example a published RCC stiffness).
  - Tighter contacts may jitter.
  - Compute on the shared CPU machine.
  - Removing the assist entirely was tried in Milestone 9, and the fixes tried then did not stop the cube slipping in the fingers ([v4_plan.md](v4_plan.md), section 6). A joint with a set stiffness avoids that, and is not the same as "no assist".
- **What a target might look like:**
  - **H1:** success at least 95 % for every seed with the compliant grasp, on a fresh final set.
  - **H2:** not lower than the search's (with the same grasp), pooled.
  - **H3 (if the probe passes):** a tighter-clearance condition reported, with no bar the first time.

### Summary

| Candidate | Learned part | Fair baseline | Rounds | Days | Depends on |
|---|---|---|---|---|---|
| 1 Scheduler | PPO over discrete choices, in a discrete-event model | best rule of a small family | 0 (gate) + 1–3 | ½–1 gate, +2–4 | a cell where testers are the bottleneck; the headroom gate |
| 2 Insertion leftovers | PPO, warm start from v4.1 | frozen search | 1–2 | 2–3 | time until release (pending) |
| 3 Door force in the cell | door round, or no training | `feel_v2` in the cell | 0–2 | 1–3 | the cell's dev shifts (pending) |
| 4 Picking / inspection | `grasp_anypose9` zero-shot / RL viewing | scripted pick / classical vision | 0–2 / 2–3 | 1–3 / 3–5 | none |
| 5 Second station and flip | learned flip (+ scheduler) | scripted re-grasp flip, best rule | 2–4 | ~10 | candidate 1's gate for the scheduler part |
| 6 Harder insertion | PPO, warm start | search with the same grasp | 1–2 (+1–2) | 2–4 (+2) | a contact probe for (b) |

Evaluation runs, documents, the video and the release add 1–2 days to any scope.

## Scope options

| | **Small: finish v4.1's skills** | **Medium (recommended): a scheduler where it can matter** | **Large: a two-station line** |
|---|---|---|---|
| Insertion | candidate 2 (time until release, force, the release) | candidate 2 | candidates 2 and 6a |
| Door | candidate 3 if confirmed | candidate 3 if confirmed | candidate 3 if confirmed |
| Scheduler | none | candidate 1: headroom gate first, on a cell changed so the testers can be the bottleneck (longer, varied tests and a fourth tester, or retests) | candidate 1 on the series cell |
| New station | none | none | candidate 5 (second station, learned flip) |
| Picking | scripted | scripted (or candidate 4's zero-shot check, cheap) | candidate 4, learned pick |
| Headline | the insertion v2: v4.1's two missed bars, met or missed again on a fresh set | a learned scheduler, **if** the gate passes; otherwise the insertion v2, with the gate's "no headroom" reported as a finding | a two-station line with a learned flip and scheduler |
| Rough length | 4–6 days | 1½–2 weeks | 3–4 weeks |

**Recommendation: medium.**
- It takes the plan's strongest candidate seriously without assuming it pays. The headroom gate runs first, in half a day, before anything is trained. v4.1's own numbers say a scheduler has nothing to gain in today's cell, so the cell has to be changed for the question to be worth asking, and that change is the user's call (open question 3).
- It keeps a learned headline either way. If the gate fails, the insertion round still delivers an RL result against the same frozen search, on a fresh final set, with v4.1's misses kept on the record.
- It folds in the door fix only if the pending evidence calls for it.
- It does not touch the riskiest pieces: the flip (a turning skill, which took 12 rounds in v3) and tighter clearances (a simulator question first).

**Alternatives:**
- **Small,** if the user would rather close v4.1's misses cleanly and stop. It is the cheapest and the most certain, but it adds no new kind of learning.
- **Large,** if the user wants the scheduler to have a real problem from the start. A flow shop gives it one, at the price of a new station, a new learned flip and about three to four weeks.

## Open questions

1. **Wait for v4.1's pending results first?** The cell comparison (C1, C2), the stretch set, the time until release, D5, and the door's force in the cell's development shifts all bear on candidates 1–3. The recommendation is to choose the scope after they are in.
2. **Scope:** small, medium (recommended) or large?
3. **The scheduler needs a cell where it can matter.** Which change is acceptable: longer or varied test times (and what range is realistic for these testers?), a fourth tester, retests after a fail, testers that fault, or the series station of candidate 5? Each makes v4.2's cell differ from v4.1's, and results would say so.
4. **If the headroom gate fails,** is "no scheduler, the gate reported as the finding" acceptable, as in v3?
5. **Insertion time:** should v4.2's time bar measure the **time until release** (the shared retract excluded), on a fresh final set, with v4.1's I3 miss left as it is? Or should the retract change for both (faster), or become part of what the policy learns?
6. **Insertion force:** may the learned skill's controller change (its 15 N limit along the axis), or only the policy and its reward? Keep I4's bar (no higher than the search's median) as it was?
7. **The release:** keep the release a learned decision (RL-first), even though the cell's seated-detection release is the industrial way? Should R4, the industry-style 600-trial check, be a bar or stay reported?
8. **The door in the cell:** if the development shifts confirm the high lid forces, fix it in v4.2 with a cell force bar (DC1)? And what damage limit applies to a door?
9. **Learned picking:** run the existing learned grasp zero-shot on the conveyor as a cheap check, even in the medium scope?
10. **Learned inspection:** out, since a classifier would be supervised learning and the classical vision leaves little to win? Or try the RL "how to look" version?
11. **Second station and flip:** in v4.2 (large), later, or dropped? If kept, what is the second station: a programming station, burn-in, or something else?
12. **Harder insertion:** is a compliant grasp (a spring-damper joint standing in for real fingers or an RCC wrist) an acceptable model? Should a tighter-clearance probe at a smaller timestep be run, knowing it roughly doubles the compute?
13. **Rules:** keep 3 seeds and at most 3 development rounds per skill (the scheduler included), fixed before training?
14. **Compute:** the medium scope needs about 2–4 three-seed runs plus the cell's shifts on the shared machine. Is that pace fine alongside the other work?
15. **Release:** a video and a write-up for v4.2, as for v4.1?
