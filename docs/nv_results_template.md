<!-- The wording of docs/nv_results.md for every way the rules can end (docs/nv_preregistration.md,
sections 4 to 10), written before any gate, check or chain result was read. scripts/nv_fill_results.py
picks the blocks and fills the double-brace names from the ledger and the result files. It refuses
when a number is missing. Nothing in a filled page is edited by hand; a wording changed here after a
result was read is a change, and is reported as one. -->

<!-- block: page -->
# The next version: a learned unload and a learned place

{{headline}}

**What this does and does not show**

- **Simulation only.** No real robot was used.
- **The rule does part of the centring.** The grip rule refuses grips the cell believes are off centre and holds the hand still for the 0.6 s of closing. It cannot see an error in the cell's own belief.
- **The presentation is scripted.** The parts to be learned are the unload and the place: pure PPO, training seeds 0, 1 and 2, seed *s* of one always with seed *s* of the other.
- **The chain bar (21 of 600) is looser than v4.4's (15 of 1,200).**
- **Nothing here shows that the full cell got better.** In v4.3's finals the all-RL cells lost 40 of 540 modules, 8 of them at the place.

The rules were fixed before any training: [the pre-registration](nv_preregistration.md). A failure is any failed step, more than 15 s for a skill, or a contact over 50 N, for the policy and the script alike. An unload includes the scripted presentation after it. Every seed must pass. Intervals are 95 %: exact ones for failures, a paired bootstrap of 10,000 resamples for time differences.

## What was tried

{{before}}

{{rounds}}

### The chain test

{{chain}}

## Every gate and check, per seed

By the rules, the gates and the chain run once per seed, with the final checkpoint and no random actions, on test sets drawn before any training. The continue checks use 200 fresh training episodes. Any exception is listed under "Every change, crash and INCOMPLETE".

{{gates}}

{{gate_notes}}

## The unload with the grip rule switched off

{{ruleoff}}

## Grip requests, refusals and rejections

{{grips}}

## Failures by stage

{{kinds}}

## True against believed offsets

{{offsets}}

## Forces

{{forces}}

## Spread of the x/y position inputs

{{spreads}}

## Training runs

{{trainings}}

## Every change, crash and INCOMPLETE

{{events}}

## Hours

{{hours}}

## Where the numbers come from

{{sources}}
<!-- /block -->

<!-- block: headline.pass_faster -->
**{{claim}}**

**The learned chain is {{speed}}.** Its paired median time difference was {{medians}}, with every 95 % interval below zero. The bar was at least 0.5 s shorter for every seed.

The unload and the place that were kept passed all their gates and the chain, for all three seeds. Rounds used: {{rounds_used}}. {{failed}} Chain failures of 600, at most 21 allowed: {{failures}}. The scripted chain failed {{script}} on the same episodes (no bar).
<!-- /block -->

<!-- block: headline.pass_not_faster -->
**{{claim}}**

**The learned chain is {{speed}}.** It was compared with the scripted chain under the same grip rule. The bar was a paired median at least 0.5 s shorter, with its 95 % interval below zero, for every seed. The differences were {{medians}}. Not met by: {{no_win}}.

The unload and the place that were kept passed all their gates and the chain, for all three seeds. Rounds used: {{rounds_used}}. {{failed}} Chain failures of 600, at most 21 allowed: {{failures}}. The scripted chain failed {{script}} on the same episodes (no bar).
<!-- /block -->

<!-- block: headline.chain_miss -->
**Missed: each skill passed alone, the chain did not.** Neither skill is adopted. Chain failures of 600, at most 21 allowed for each seed: {{failures}}. The scripted chain failed {{script}} on the same episodes (no bar).

The goal was a learned unload that hands modules to a learned place, and this result does not support that claim. The chain test runs once: a miss brings no retraining and no second test. Rounds used: {{rounds_used}}. {{failed}}
<!-- /block -->

<!-- block: headline.place_miss -->
**Missed: the learned unload passed, the place did not.** Neither is adopted.

The goal was a learned unload that hands modules to a learned place. The place failed in {{place_rounds}}, the most the rules allow, so the chain was never tested and work on it stops here. Rounds used: {{rounds_used}}. {{failed}}
<!-- /block -->

<!-- block: headline.unload_miss -->
**{{headline_words}}.** The learned unload did not pass, and neither skill is adopted.

The goal was a learned unload that hands modules to a learned place. The unload has to pass first, so no new place was trained and the chain was never tested. {{last_round}}
<!-- /block -->

<!-- block: headline.out_of_time -->
**Missed, out of time.** Neither skill is adopted. {{hours_used}} process-hours were used, the limit is 85, and the next step's charge did not fit ({{why}}).

The goal was a learned unload that hands modules to a learned place, and this result does not support that claim. {{passed}} {{failed}} Running out of time is a miss, not a pass that was cut short. Rounds begun: {{rounds_used}}.
<!-- /block -->

<!-- block: headline.stopped -->
**{{headline_words}}.** Neither skill is adopted. I stopped the work on {{date}}. The reason in the ledger: "{{words}}"

The goal was a learned unload that hands modules to a learned place, and this result does not support that claim. Read before the stop: {{read_before}}. {{passed}} {{failed}} The rules allow a stop at any time and count it as a miss. Rounds begun: {{rounds_used}}. Jobs stopped part-way are not read as results, and test sets not opened by then stay unopened.
<!-- /block -->

<!-- block: headline.interim -->
**No result yet.** This page is not a result: nothing on it is a pass or a miss of the goal. Next by the rules: {{next}}.
<!-- /block -->

<!-- block: headline.interim_incomplete -->
**No result yet: {{what}} read INCOMPLETE** ({{times}}). Its inputs are missing or wrong, so it is neither a pass nor a fail, and it uses no round. The inputs are put right and it is read again; after a second INCOMPLETE I decide what follows. Nothing on this page is a pass or a miss of the goal.
<!-- /block -->

<!-- block: headline.interim_decision -->
**No result yet: a decision is open.** The rules leave this one to me: {{why}}. Nothing on this page is a pass or a miss of the goal.
<!-- /block -->

<!-- block: passed.none -->
No gate or check had passed.
<!-- /block -->

<!-- block: passed.some -->
What had passed: {{list}}.
<!-- /block -->

<!-- block: failed.none -->
No round had failed.
<!-- /block -->

<!-- block: failed.some -->
What failed on the way: {{list}}.
<!-- /block -->

<!-- block: before -->
### Before the rules were approved

| Check | Result |
|---|---|
| The grip rule with the scripted unload, first run | **Missed.** Refused: normal 9 of 200 (2.1–8.4 %), low edge 5 of 100 (1.6–11.3 %), high edge 0 of 100 (0.0–3.6 %), at most 3 each. Failed: none |
| The same with a new start window (−1.5 to −0.8 mm), fresh seeds | **Passed.** Refused: 0 of 200 (0.0–1.8 %), 0 of 100 and 0 of 100 (0.0–3.6 % each). Failed: none |
| v4.2's learned place across the grip window | **Missed.** Failures of 300, at most 5 each: seed 0: 19 (3.9–9.7 %), seed 1: 6 (0.7–4.3 %), seed 2: 1 (0.0–1.8 %). Half-turned bin modules, run beside them and not judged: 8, 1 and 0 of 24 failed |

- **I changed the start window after seeing the first run's miss.** No limit of the grip rule changed after the approval.
- **v4.2's place does not stand on this window,** as expected, so it was not tried again and the rules go straight to a new place. That is not one of the place's two rounds.
<!-- /block -->

<!-- block: unload.pass -->
### Unload, round {{round}}: passed

{{change}}Seed 0 failed {{check}} in its continue check (at most 5). All three seeds passed the gate. Failures of 565, at most 10 each: {{failures}}. The unload is locked.
<!-- /block -->

<!-- block: unload.stop_seed0 -->
### Unload, round {{round}}: failed at the 2M stop

{{change}}{{stopped}}. The rule stops an unload that passes fewer than 45 of 60 at both readings (the unload alone, without the presentation). Seeds 1 and 2 did not train, and the round has no continue check and no gate.
<!-- /block -->

<!-- block: unload.stop_seeds12 -->
### Unload, round {{round}}: failed at the 2M stop

{{change}}Seed 0 had failed {{check}} in its continue check (at most 5). Then {{stopped}}. The rule stops an unload that passes fewer than 45 of 60 at both readings (the unload alone, without the presentation), and one stop fails the round. {{others}} The round has no gate.
<!-- /block -->

<!-- block: unload.check_fail -->
### Unload, round {{round}}: failed its continue check

{{change}}Seed 0 finished its 4M steps and then failed {{check}} in its continue check, on fresh training episodes (at most 5 allowed). Seeds 1 and 2 did not train. The check judges one seed, not the recipe. {{stall}}
<!-- /block -->

<!-- block: unload.gate_fail -->
### Unload, round {{round}}: failed its gate

{{change}}Seed 0 had failed {{check}} in its continue check (at most 5). Failures of 565 at the gate, at most 10 for each seed: {{failures}}. Over the bar: {{over}}. All three seeds must pass, and a near miss is a miss. {{stall}}
<!-- /block -->

<!-- block: unload.unfinished -->
### Unload, round {{round}}: not finished

{{change}}This round has no verdict. {{reached}}
<!-- /block -->

<!-- block: stall.yes -->
{{held}} of the {{lost}} failures were `not_held` (the module was not in the hand at the end), at least half, so the round counts as a stall.
<!-- /block -->

<!-- block: stall.no -->
{{held}} of the {{lost}} failures were `not_held` (the module was not in the hand at the end), under half, so the round does not count as a stall.
<!-- /block -->

<!-- block: unload.change_stall -->
**The one change from round 1,** named in the rules before training: training starts with a wider grip window (start −3.2 to 0 mm, hold −3.2 to +1 mm) and narrows to the rule's by 1.5M steps. Evaluation always uses the rule. If this round did better, that does not show that the change was the reason.

<!-- /block -->

<!-- block: unload.change_named -->
**The one change from round 1.** Round 1 failed without a stall, so the rules left the change to me. I named it on {{date}}, before training: "{{words}}" Its configs are {{configs}}. If this round did better, that does not show that the change was the reason.

<!-- /block -->

<!-- block: unload.declined -->
**There was no second unload round.** Round 1 failed without a stall, so a second round needed one change named by me, and I named none ({{date}}: "{{words}}").
<!-- /block -->

<!-- block: unload.last_two -->
Both rounds the rules allow were used, so work on it stops here.
<!-- /block -->

<!-- block: unload.last_declined -->
One of two rounds was used: round 1 failed without a stall, and I named no change for a second.
<!-- /block -->

<!-- block: place.pass -->
### New place, round {{round}}: passed

{{change}}Seed 0 failed {{check}} in its continue check (at most 5). All three seeds passed both gates. Failures of 565 normal hand-offs, at most 10 each: {{normal}}. Failures of 435 at the window's corners, at most 14 each: {{corners}}. Half-turned bin modules among them, at most 2 of 24 each: {{turned}}. The place is locked.
<!-- /block -->

<!-- block: place.check_fail -->
### New place, round {{round}}: failed its continue check

{{change}}Seed 0 finished its 1M steps and then failed {{check}} in its continue check, on fresh episodes with hand-offs from its training pool (at most 5 allowed). Seeds 1 and 2 did not train. The check judges one seed, not the recipe.
<!-- /block -->

<!-- block: place.gate_fail -->
### New place, round {{round}}: failed its gates

{{change}}Seed 0 had failed {{check}} in its continue check (at most 5). Normal hand-offs, **{{normal_verdict}}**: failures of 565, at most 10 each: {{normal}}. Window corners, **{{corners_verdict}}**: failures of 435, at most 14 each: {{corners}}; half-turned bin modules among them, at most 2 of 24 each: {{turned}}. Over a bar: {{over}}. All three seeds must pass both, and a near miss is a miss.
<!-- /block -->

<!-- block: place.unfinished -->
### New place, round {{round}}: not finished

{{change}}This round has no verdict. {{reached}}
<!-- /block -->

<!-- block: place.change_r2 -->
**The one change from round 1,** named in the rules before training: the x/y position inputs get a fixed scale of 15 mm. If this round did better, that does not show that the change was the reason.

<!-- /block -->

<!-- block: place.not_begun -->
### New place: not trained

{{why}}
<!-- /block -->

<!-- block: place.not_begun_unload -->
A new place trains only after the unload has passed its gate, and it did not.
<!-- /block -->

<!-- block: place.not_begun_ended -->
The unload passed its gate, but the work ended before a new place began training.
<!-- /block -->

<!-- block: place.not_begun_interim -->
Not yet.
<!-- /block -->

<!-- block: chain.not_run -->
**Not run.** There is no number for the chain, for its time, or for the scripts beside the learned skills.
<!-- /block -->

<!-- block: chain.unfinished -->
**Started, but it has no verdict, so nothing of it is read as a result.** There is no number for the chain, for its time, or for the scripts beside the learned skills.
<!-- /block -->

<!-- block: chain.read -->
**{{verdict}}**, judged once, on 600 episodes. The scripted chain ran the same episodes under the same grip rule. It is a baseline and has no bar.

{{table}}

- **Time** is learned minus scripted, the median over the episodes both complete. It covers the unload, the presentation and the place, without the rail drive from the camera to the tray.
- **McNemar's test** against the scripted chain has no bar.{{time_note}}
<!-- /block -->

<!-- block: chain.time_note_miss -->

- **The chain missed, so no speed is claimed.** The times are reported only.
<!-- /block -->

<!-- block: gates.none -->
No gate or check was read.
<!-- /block -->

<!-- block: gates.turned_note -->
**Half-turned bin modules:** a place that fails 10 % of them still meets the bar of 2 in 24 56 % of the time, so the count says more than the pass.
<!-- /block -->

<!-- block: ruleoff.none -->
Not owed: it is run after an unload gate has been read, and none was.
<!-- /block -->

<!-- block: ruleoff.read -->
The first 200 episodes of the gate's set, the same policies, the rule switched off. It has no bar and decides nothing. The gate itself has 565 episodes, so compare rates, not counts.

- **Off:** the limits along the pads and on the hand's turn, the still hand while closing, and the check before the module is held.
- **Not off:** a grip may start only from −5 to +20 mm in height (v4.2's window) and with the hand at 15 mm/s or slower.
- **Not counted:** grip requests and refusals. The rule's counters do not run while it is off.

{{table}}
<!-- /block -->

<!-- block: ruleoff.not_run -->
**Not run: {{which}}.** The rules ask for this reading after every unload gate. The work was stopped before it, and it is missing here.
<!-- /block -->

<!-- block: ruleoff.interim -->
**Still owed: {{which}}.**
<!-- /block -->

<!-- block: grips.intro -->
Totals over the episodes, with the mean per episode in brackets. "First accepted" is the number of episodes whose first grip request was taken. "Refused" is at the start of closing; "let go" is at the hold check.
<!-- /block -->

<!-- block: grips.none -->
No reading with an unload was made.
<!-- /block -->

<!-- block: kinds.no_chain -->
The script runs beside the learned skills only in the chain test, which has no result, so there is no scripted column.
<!-- /block -->

<!-- block: offsets.intro -->
The module's place in the hand, in mm, as minimum / 10 % / median / 90 % / maximum. "Error" is the size of true minus believed, as median / 90 % / maximum. The grip rule sees only the believed offset. "Pads" is along the finger pads, "height" along the fingers.
<!-- /block -->

<!-- block: offsets.none -->
No reading with an unload was made.
<!-- /block -->

<!-- block: forces.intro -->
Largest contact per episode, in N, as 90 % / maximum over the episodes. The limit is 50 N at the tester's nest, the tray or the bin. "The arm itself" is contact of the arm, not the module: in the unload with a tester, in the place with the tray, the bin, the modules beside the target or the bench. It is not judged, only reported. The scripted place does not measure it.
<!-- /block -->

<!-- block: spreads.done -->
The running spread each policy divides its inputs by, in mm. A wide spread makes a small error look small. In a place of round 2 it is fixed at 15 mm by design. The table has the first and last checkpoint of each run's last attempt and the range over all of them; every checkpoint is in [{{file}}]({{file}}).

{{table}}
<!-- /block -->

<!-- block: spreads.none -->
No run left a checkpoint.
<!-- /block -->

<!-- block: spreads.interim -->
Given with the result.
<!-- /block -->

<!-- block: spreads.page -->
# The spread of the x/y position inputs at every checkpoint

{{marker}}

In mm, from the input scale saved beside each checkpoint. Results: [{{file}}]({{file}}).

{{tables}}
<!-- /block -->

<!-- block: events -->
**Decisions**

{{decisions}}

**Notes in the ledger**

{{notes}}

**Crashes and jobs that did not finish**

{{crashes}}

**Episodes whose code raised** (raised twice, it counts as a failure)

{{raised}}

**INCOMPLETE readings** (no verdict, no round used)

{{incomplete}}
<!-- /block -->

<!-- block: hours -->
{{used}} process-hours used; the limit is 85. This counts 2 for the measurements before the approval. The rule-off reading decides nothing and is not counted: {{apart}} h.
<!-- /block -->

<!-- block: sources -->
{{marker}}

- **Ledger:** `results/nv/ledger.jsonl`, {{lines}} lines, sha256 `{{ledger_sha}}`. Each line carries the hash of the line before it.
- **Rules:** `docs/nv_preregistration.md`, sha256 `{{text_sha}}`.
- **Wording:** `{{template}}`, sha256 `{{template_sha}}`, for every outcome.
- **Tests ran at commit** {{commits}}.
- Every verdict above was read again from its files when this page was filled, and gave the same.
<!-- /block -->
