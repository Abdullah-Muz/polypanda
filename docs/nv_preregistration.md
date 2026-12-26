Approved by the user on 2026-12-26.

# Pre-registration: a learned unload and a learned place

Binding from its approval, and committed before any training. Week 1's results (section 3) were known when it was approved. The points marked [P] in section 12 were approved with it. Written 2026-12-26.

**Marks:** **[A]** you approved it on 2026-12-24. **[M]** measured. **[J]** judgement. **[W1]** set in week 1. **[Dn]** you decided it on 2026-12-25 (decision *n* in `next_version_decisions.md`). Anything unmarked is arithmetic or a proposal approved with this text.

**Terms**

- **Failure:** any failed step, the skill's 15 s limit, or a contact over 50 N, for policy and script alike. An unload includes the scripted presentation after it.
- **Contact:** the force the task measures at the tester's nest or at the tray or bin. The arm itself touching a tester is not judged; it is reported.
- **Script:** v4.2's speed-matched scripted unload and place, the unload under section 2's grip rule and aimed as in W2.
- **Reader:** one committed script that reads the result files and prints PASS, FAIL or INCOMPLETE. It decides every rule below, except where the text says "you decide".
- **Hour:** a process-hour. Two jobs side by side for an hour count as two.

## 1. Claim and scope

> In simulation, a learned unload hands modules to a learned place. The unload works inside a grip rule that refuses grips the cell believes are off centre. The camera presentation between them is scripted. **[A; wording D6]**

- **Skills:** pure PPO, seeds 0, 1 and 2. Seed *s* of the unload is always paired with seed *s* of the place. All three must pass, or neither skill is adopted.
- **The rule helps the policy:** it holds the hand still for the 0.6 s of closing, and it picks the moment if the policy asks for a grip all the time. Section 10's counts show how much.
- **The rule cannot see** an error in the cell's own belief. A module it accepts may truly be over 1 mm off.
- **Outside the claim:** the full test cell. In v4.3's finals the all-RL cells lost 40 of 540 modules, 22 of them after failed insertions and 8 at the place **[M]**. A pass here would fix at most the 8. **[D1]**

## 2. The grip rule [A]

All limits use what the cell believes.

| Check | When the fingers start to close | Before the module is held |
|---|---|---|
| Height along the fingers | −1.5 to −0.8 mm **[W1]** | −2.2 to 0 mm |
| Offset along the pads | ±1 mm | ±1 mm |
| Hand turn against the commanded turn | ±1.5° | ±2° |
| Hand speed | at most 15 mm/s | not checked |

- **While closing:** the hand's target is reset to where the hand is, and the policy's motion is ignored.
- **If the hold check fails:** the fingers reopen, and no new grip starts for 12 steps **[J]**.
- **Same rule in training, evaluation and the chain.** Training starts that already hold a module aim at −1.15 mm and pass the same check.
- **Three extra inputs:** height, pad and turn error from the window's centre, in units of 1 mm, 1 mm and 1°, clipped at ±5 **[J]**. The clip also keeps the running input scale from hiding them: 1 mm is always at least 0.2 of it, against about 0.01 before.
- **You chose the −1.5 to −0.8 mm window after the first one failed its check** (section 3). It then passed on fresh seeds. No limit changes from here on.

## 3. Week 1: measurements, before approval

| # | Measurement | Pass | If not |
|---|---|---|---|
| W1 | The grip rule's unit tests | all pass | Nothing below runs |
| W2 | The rule with the scripted unload: 200 normal, 100 at each edge | Normal: at most 3 refused, 3 failed. Each edge: at most 3 refused, 2 failed | See below |
| W3 | v4.2's place across the window, 300 moved scripted hand-offs a seed **[A]** | at most 5 failures, every seed | A new place will be trained |

**W2.** "Refused" counts episodes with any refusal or rejection; "failed" counts failures among the rest. If each happens 0.5 % of the time, W2 passes 93 % of the time.

- **Only the top edge misses, and only on refusals:** the top start limit and that group's aim both come down by 0.1 mm, and the group reruns on fresh seeds. At most three times (to −1.3 mm).
- **Anything else, or a fourth try:** you decide.
- **Result, 2026-12-25: it misses, and you decide.** Refused: normal 9 of 200, low edge 5 of 100 (limit 3 each), high edge 0 of 100. Failed: none. All 14 were let go by the hold's height check, below -2.2 mm. Held training starts let go (reported only): 13 of 100. Commit `b498e8b` (local), seeds 810000-810899.
- **Cause:** the module sits off centre between the fingers (camera error; over 1 mm in 22 % of episodes), so one finger touches first and pushes the hand. At testers A and C the hand then moves -0.75 to +0.72 mm in height while closing (correlation with the offset 0.95); at tester B, a sliding drawer, at most 0.1 mm. Switching the compliant layer off changed nothing. The design had expected only a rise.
- **You changed the start window on 2026-12-26,** after seeing that result: -1.5 to -0.8 mm, hold limits unchanged. **[A]**
- **Second run, 2026-12-26, fresh seeds: PASS.** Refused 0 of 200, 0 of 100, 0 of 100; failed none. The hand moved -0.81 to +0.72 mm while closing. Held training starts let go (reported only): 5 of 100. Commit `ad2918a` (local), seeds 816000-816899.

**W3.** `probes/window_place_check.py` decides.

- **Places are absolute,** not shifts from each hand-off as in v4.4's low test. The place is told −2.2 to 0 mm, and ±0.5 or ±1 mm along the pads.
- **Camera error [D2]:** each module truly sits where the place is told, plus an error drawn from v4.2's 600 scripted training hand-offs (the largest is 2.6 mm along the pads) **[M]**.
- **INCOMPLETE:** fix and resume. A second INCOMPLETE goes to you.
- **Not covered:** twist, because the tool cannot turn a module.
- **Seed 0 will very likely fail.** In v4.4's low-hold probe it placed none of 45 bin modules told −1.7 mm or lower **[M]**, though only one of the 45 was inside our window. W3's fixed draw has 7 such modules, and 5 failures are allowed. Chance that all three seeds pass: about 5 % **[J]**.
- **Result, 2026-12-25: it does not stand.** Failures of 300: seed 0 19, seed 1 6, seed 2 1 (limit 5 each). Half-turned bin modules, not judged here: 8, 1 and 0 of 24. In the lowest quarter of the heights (told -2.2 to -1.65 mm): 12, 4 and 0 of 75; above it: 7, 2 and 1 of 225. So seed 0 misses even without the lowest heights. 19 of the 26 failures never released, 5 (all seed 0) were not seated, 2 (both seed 1) were damage. Commit `e2b615f` (local branch `nextver-draft`), reset seeds 811000-811323. **A new place will be trained (section 4, step 6).**

## 4. Order, and what follows each result

| Step | Result | Next |
|---|---|---|
| 1. Unload seed 0: 4M steps from scratch, v4.4's unload setup plus section 2, without v4.4's height cost (section 12) | 2M stop (section 7) | The round fails: section 6 |
| | finishes | 2 |
| 2. Continue check: 200 fresh training-stream episodes **[A]** | at most 5 failures | 3 |
| | more | The round fails; seeds 1 and 2 do not train |
| 3. Unload seeds 1 and 2, together | either hits the 2M stop | The other stops too; the round fails |
| | both finish | 4 |
| 4. Unload gate, three seeds | all pass | The unload is locked: 5 |
| | any fails | The round fails |
| 5. Place decision **[A]** | W3 passed, and v4.2's place fails at most 5 of 200 of the locked unload's hand-offs, every seed pair | 7, with v4.2's place |
| | otherwise | 6 |
| 6. New place: seed 0, the same continue check, then seeds 1 and 2 | passes the check | 7 |
| | fails it | The round fails |
| 7. Place gates, three seeds | all pass | The place is locked: 8 |
| | v4.2's place fails | Report it, then 6, on fresh sets |
| | a new place fails | The round fails |
| 8. Chain test, once | any result | Section 10 |

- **Step 5's hand-offs:** unload seed *s* on training-stream episodes, in order, until 200 are presented. Only the place's failures count.
- **The new place:** 1M steps from scratch on v4.2's recipe, with v4.4's bin fix and new hand-offs **[A]**. The 600 hand-offs **[J]**: 300 scripted ones, moved to told heights of −2.7 to +0.5 mm and pads of ±1.5 mm with W3's errors, and 300 rolled out from the locked unload (100 a seed), which bring in twist.
- **The continue check only saves compute.** It judges one seed, not the recipe. The place's check uses hand-offs from its training pool in fresh episodes.
- **W3 did not stand, so step 5 always goes to step 6.** v4.2's place is not tried again (the rows about it in sections 4, 9 and 10 no longer apply), and no sets are drawn for it (20261302 and 20261305 stay unused).

## 5. Gates and final tests [A]

Final checkpoint, deterministic, once per seed, on sets drawn before any training.

| Test, per seed | Episodes | Most failures |
|---|---|---|
| Unload, including the presentation | 565 | 10 |
| Place, normal hand-offs (scripted) | 565 | 10 |
| Place, window corners (411) and half-turned bin (24) | 435 | 14, of which at most 2 half-turned **[D5]** |
| Full chain | 600 | 21 |

**Corners** are the four absolute told places, −2.2 or 0 mm with ±1 mm along the pads, plus W3's camera errors.

**Chance of passing** (exact binomial, without the extra bin bar). The seeds share episodes, so the three-seed figures, which assume independence, are approximate.

| Test | True failure rate | One seed | Three seeds |
|---|---|---|---|
| Unload, or place normal | 1 / 2 / 3 % | 97.1 / 42.3 / 4.8 % | 91.5 / 7.6 / under 0.1 % |
| Place corners | 2 / 3 / 5 % | 96.9 / 67.2 / 4.9 % | 91.0 / 30.3 / under 0.1 % |
| Chain | 2 / 2.5 / 3 / 5 % | 99.4 / 94.9 / 80.2 / 5.0 % | 98.3 / 85.5 / 51.6 / under 0.1 % |
| W3 | 1 / 2 / 3 % | 91.7 / 44.4 / 11.2 % | 77.1 / 8.8 / 0.1 % |
| Continue check | 1 / 2 / 3 % | 98.4 / 78.7 / 44.3 % | not used |

- **With every part at its target** (1, 1, 2 and 2.5 %), every gate and the chain pass about 65 % of the time, or 63 % with the bin bar. With the two continue checks as well it is about 63 and 61 %.
- **Passing the skill gates does not promise the chain.** With 1.5 % failures in each skill, all three seeds pass the chain 53 % of the time.
- **A win** also needs the learned chain's paired median time to be at least 0.5 s shorter than the scripted chain's, its 95 % interval below zero. The time is read on the episodes both chains complete. It covers the unload, the presentation and the place, without the rail drive from the camera to the tray.
- **No bar:** the scripted chain on the same episodes, and McNemar's test against it.

## 6. Rounds

- **At most two rounds per skill [A].** v4.2's place is not a round.
- **The chain test runs once.** A miss brings no retraining.
- **A near miss is a miss.** No bar is relaxed, and no used set is reused (except to finish a crashed test, section 8).
- **Round 2 keeps round 1's configs and adds the one change named here.** If it does better, we do not claim that the change was the reason.

| Skill | Round 1 failed because | Round 2's one change |
|---|---|---|
| Unload | It stalled: the 2M stop, or at least half the failures in the reading that failed it are `not_held` | Training starts with a wider window (start −3.2 to 0 mm, hold −3.2 to +1 mm) and narrows to section 2's **by 1.5M steps [J]**, before the 2M stop is read. Evaluation always uses section 2 |
| Unload | Anything else | None, unless you approve one named change **[D3]**. It gets its own config, committed and named in the ledger before training |
| Place | Any reason | The x/y position inputs get a fixed scale of 15 mm **[J]** |

After a skill's last round, work stops. The fallback is the scripted centring nest under its own plan, or a reported miss **[A]**.

## 7. Stopping

- **The 2M stop [A; changed, D4]** (these validations judge the unload alone, without the presentation)**:** an unload run stops if its validations at 1.9M **and** 2.0M both pass fewer than 45 of 60. The approved rule reads 2.0M only.
- **The 85-hour limit [A]:** a step starts only if the hours used plus its charge in section 9 are at most 85. A running step may finish. Crashed runs count. If the limit blocks a step, the result is "missed, out of time".
- **Slow training:** if unload seed 0 takes over 8 h, you decide before seeds 1 and 2 start.
- **You may stop at any time, for any reason.** Then:
  1. A running job is stopped. Its partial output is kept, but not read as a result.
  2. The decision, its date and what had been read go into the run notes and the ledger that day.
  3. The result is "missed, stopped early after N rounds".
  4. Before anything is published, section 10's owed readings are run or listed as not run. Unopened sets stay unopened.

## 8. Crashes, seeds and sets

- **Training crash** (a WSL restart included): rerun from scratch with the same seed and config. Never resumed. A second crash of the same run goes to you.
- **Test crash:** rerun the same command at the same commit. Recorded episodes stand and only the missing ones run. An episode whose own code raises twice counts as a failure.
- **A test needs a code fix:** you decide. This is only for a test that could not finish because it crashed, or whose finished files read INCOMPLETE twice. It is never for one that read PASS or FAIL. The tools log a job stopped by hand as a crash; your decision then says that it was stopped. If you approve it, every arm of that test reruns from the start on the same set. The earlier attempt's counts go into the ledger with your decision and are reported.
- **A test that has crashed twice** goes to you before it is started again.
- **INCOMPLETE** (missing or wrong inputs): no verdict, no round used. Fix the inputs and read again. A second INCOMPLETE goes to you.
- **Nothing is rerun because of its result,** and every crash is logged.

| Set | Episodes | Copies | Set seeds |
|---|---|---|---|
| Unload gate | 565 | 2, one per round | 20261300-301 |
| Place, normal | 565 | 2, one per round | 20261303-304 |
| Place, corners and bin | 435 | 2, one per round | 20261306-307 |
| Chain | 600 | 1 | 20261308 |

| Reset seeds | Use |
|---|---|
| 810000-810899 | W2's first run |
| 816000-816899 | W2's second run: 400 resets, 400 presentation seeds, 100 held training starts |
| 811000-811323 | W3 |
| 812000-812799 | Continue checks, 200 each: unload rounds 1 and 2, place rounds 1 and 2 |
| 813000-813899 | Step 5, up to 300 a seed. Fewer than 200 presented is INCOMPLETE |
| 820000-829999 | The new place's training hand-offs |

On 2026-12-26 the code, config, doc and test text (not JSON) of all local branches was searched. Outside these tools and week 1's two probes, the seeds above appear only as sample numbers in tests. **Search again just before the draw.** v4.4's unopened final sets stay closed.

## 9. Compute (process-hours)

| Step | Charge |
|---|---|
| Week 1 | 2 **[J]** |
| Unload round: three seeds at 5.5 **[M]**, continue check and gate 1 | 17.5 |
| Place gates 3, chain 4 **[J]** | 7 |
| **If v4.2's place stands** | **about 26.5** |
| New place, round 1: three seeds at 5.7 (measured 4.7-7.3) **[M]**, check 0.5 | +17.5 |
| **If not (very likely)** | **about 44** |
| Second rounds: unload 17.5, place 20.5 | +38 |
| **Everything** | **about 82** |

- **At most two jobs at once.**
- **The limit is tight.** At 7.3 h a place seed, everything costs about 92, so the second place round could be cut off.

**Chance that the whole learned chain passes:** about 15 % since the start window shrank **[J]**; before that 15-20 %: unload 35-45 %, a place by either route 55 %, the chain 85 %. The plan said 23 %.

## 10. What will be said

| Result | Headline |
|---|---|
| Every gate and the chain pass, with the time win | Section 1's claim, and "faster than the scripted chain under the same grip rule" |
| The same, no time win | Section 1's claim, and "not shown to be faster" |
| Both skills pass, the chain misses | "Missed: each skill passed alone, the chain did not", with counts per seed |
| Only the unload passes | "Missed: the learned unload passed, the place did not". Neither is adopted |
| The unload fails | "Missed", with the rounds used |
| Out of time, or stopped early | "Missed", with that reason and what had passed |

If the place is v4.2's, the headline says "v4.2's learned place, unchanged".

**Always said:** simulation only; the rule does part of the centring; the presentation is scripted; the chain bar (21 of 600) is looser than v4.4's (15 of 1,200); nothing here shows that the full cell got better.

**Always reported:**

- every gate and check per seed, with exact intervals, and every change, crash and INCOMPLETE;
- grip requests, refusals and rejections per episode, and how often the first request was accepted;
- the unload with the rule switched off, on the first 200 episodes of its gate set, after the gate is read;
- failures by stage beside the script's, true against believed offsets, and force p90 and maximum;
- the spread of the x/y position inputs at every checkpoint.

## 11. Before approval

- [x] Your decisions of 2026-12-25 written in
- [x] Week 1 done (section 3)
- [x] Configs, the reader and its tests committed (locally). The reader is run on made-up files for every row of section 4's table
- [x] The launcher refuses a text marked DRAFT
- [x] One independent review of this text and of the tools that decide it. Its findings were fixed; the last fixes are covered by tests, but the reviewer did not read them again

**After approval, before training:** search the seeds again, draw the sets, commit their digests.

**Not verified:** that a policy can learn a start window 0.7 mm high, or that v4.2's recipe works with the bin fix.

## 12. Points settled while building the tools

**[P]** marks a proposal that became a rule when this text was approved.

- **Height cost in training [P]:** v4.4's reward charges 1.5 per mm when the module sits over 1 mm off along the fingers. The new window aims at -1.15 mm, so that cost would pull against it. It is switched off. The cost along the pads and the twist cost stay.
- **Half-turned bin modules (24) [P]:** told at the four corners, 6 each. W3 spread them over the window, so this is harder.
- **"Normal" place hand-offs [P]:** v4.2's plain script, without the grip rule.
- **The place's 300 moved hand-offs [P]:** heights and pads spread evenly over their ranges.
- **The place's inputs [P]:** v4.2's recipe: the believed offset along the pads is clipped to its training range, and the height is not. Training covers more than the window.
- **The scripted chain [P]:** as "Script" is defined above, on the same episodes as the learned chain.
- **The time win [P]:** each of the three seeds must show it.
- **Time limit [P]:** more than 15.0 s is a failure even if the module ends in place.
- **"At least half are `not_held`" [P]:** counted over all three gate seeds together.
- **Step 7 [P]:** both place gates are read before the step is decided.
- **Hours [P]:** the hand-off builder has no charge, but its real hours count. The rule-off reading decides nothing, so it neither counts towards the 85 hours nor is blocked by them; its hours are reported. A crashed training's rerun must fit the 85 hours like any other step. A half-finished test may finish.
- **A training that ends without matching this text [P]** (wrong steps, seed, commit or config, or missing validations) goes to you: rerun or stop. It is never kept.
- **Configs [P]:** every training config is the one committed with this text. A round 2 change you name is the only exception.
- **Half-turned bin count [P]:** always reported beside the pass, because a place that fails 10 % of them still meets the bar 56 % of the time.
- **Order that outsiders can check [P]:** this text, the tools and week 1's commits are pushed to GitHub before any training starts.
