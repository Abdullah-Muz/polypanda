# The next version: a learned unload and a learned place

**Missed: the learned unload passed, the place did not.** Neither is adopted.

The goal was a learned unload that hands modules to a learned place. The place failed in 2 rounds, the most the rules allow, so the chain was never tested and work on it stops here. Rounds used: 1 unload round and 2 place rounds. What failed on the way: place round 1's normal gate, place round 1's corner gate, place round 2's normal gate, place round 2's corner gate.

**What this does and does not show**

- **Simulation only.** No real robot was used.
- **The rule does part of the centring.** The grip rule refuses grips the cell believes are off centre and holds the hand still for the 0.6 s of closing. It cannot see an error in the cell's own belief.
- **The presentation is scripted.** The parts to be learned are the unload and the place: pure PPO, training seeds 0, 1 and 2, seed *s* of one always with seed *s* of the other.
- **The chain bar (21 of 600) is looser than v4.4's (15 of 1,200).**
- **Nothing here shows that the full cell got better.** In v4.3's finals the all-RL cells lost 40 of 540 modules, 8 of them at the place.

The rules were fixed before any training: [the pre-registration](nv_preregistration.md). A failure is any failed step, more than 15 s for a skill, or a contact over 50 N, for the policy and the script alike. An unload includes the scripted presentation after it. Every seed must pass. Intervals are 95 %: exact ones for failures, a paired bootstrap of 10,000 resamples for time differences.

## Added after the results

I wrote this section on 2026-12-29, after reading every result. The rest of the page uses wording fixed beforehand.

- **The learned unload works only with the scripted grip rule.** It passed its gate with the rule on. With the rule off, it failed 200 of 200 episodes on every seed, almost always by knocking the module. The pass belongs to the policy and the rule together.
- **Most of the place's round 2 failures were at the reject bin.** In 98 of 155, the arm did not let go of the module there. Seeds 1 and 2 failed on opposite cases: seed 1 failed all 24 half-turned modules and 14 of the other 74, and seed 2 failed none of the half-turned and 60 of the other 74. The other 57 failures were at the trays. In round 1, 14 of 71 failures were at the bin.
- **Seed 0's round 2 place failed 0 of 1,000 gate episodes.** So the recipe can work, but not reliably from seed to seed, and the rules need all three seeds.
- **Round 2 failed more often than round 1,** 155 of 3,000 against 71 of 3,000, on different test sets. This does not show that the change was the cause.
- **The hours include about 3 hours when the laptop was asleep.** Both round 2 runs in progress, seeds 1 and 2, count them, so about 6 of the 67.13 process-hours did no work.

## What was tried

### Before the rules were approved

| Check | Result |
|---|---|
| The grip rule with the scripted unload, first run | **Missed.** Refused: normal 9 of 200 (2.1–8.4 %), low edge 5 of 100 (1.6–11.3 %), high edge 0 of 100 (0.0–3.6 %), at most 3 each. Failed: none |
| The same with a new start window (−1.5 to −0.8 mm), fresh seeds | **Passed.** Refused: 0 of 200 (0.0–1.8 %), 0 of 100 and 0 of 100 (0.0–3.6 % each). Failed: none |
| v4.2's learned place across the grip window | **Missed.** Failures of 300, at most 5 each: seed 0: 19 (3.9–9.7 %), seed 1: 6 (0.7–4.3 %), seed 2: 1 (0.0–1.8 %). Half-turned bin modules, run beside them and not judged: 8, 1 and 0 of 24 failed |

- **I changed the start window after seeing the first run's miss.** No limit of the grip rule changed after the approval.
- **v4.2's place does not stand on this window,** as expected, so it was not tried again and the rules go straight to a new place. That is not one of the place's two rounds.

### Unload, round 1: passed

Seed 0 failed 0 of 200 (0.0–1.8 %) in its continue check (at most 5). All three seeds passed the gate. Failures of 565, at most 10 each: seed 0: 0, seed 1: 0, seed 2: 2. The unload is locked.

### New place, round 1: failed its gates

Seed 0 had failed 0 of 200 (0.0–1.8 %) in its continue check (at most 5). Normal hand-offs, **FAIL**: failures of 565, at most 10 each: seed 0: 6, seed 1: 28, seed 2: 6. Window corners, **FAIL**: failures of 435, at most 14 each: seed 0: 3, seed 1: 7, seed 2: 21; half-turned bin modules among them, at most 2 of 24 each: seed 0: 0, seed 1: 0, seed 2: 6. Over a bar: seed 1 (normal), seed 2 (corner), seed 2 (half-turned). All three seeds must pass both, and a near miss is a miss.

### New place, round 2: failed its gates

**The one change from round 1,** named in the rules before training: the x/y position inputs get a fixed scale of 15 mm. If this round did better, that does not show that the change was the reason.

Seed 0 had failed 1 of 200 (0.0–2.8 %) in its continue check (at most 5). Normal hand-offs, **FAIL**: failures of 565, at most 10 each: seed 0: 0, seed 1: 23, seed 2: 44. Window corners, **FAIL**: failures of 435, at most 14 each: seed 0: 0, seed 1: 41, seed 2: 47; half-turned bin modules among them, at most 2 of 24 each: seed 0: 0, seed 1: 24, seed 2: 0. Over a bar: seed 1 (normal), seed 2 (normal), seed 1 (corner), seed 2 (corner), seed 1 (half-turned). All three seeds must pass both, and a near miss is a miss.

### The chain test

**Not run.** There is no number for the chain, for its time, or for the scripts beside the learned skills.

## Every gate and check, per seed

By the rules, the gates and the chain run once per seed, with the final checkpoint and no random actions, on test sets drawn before any training. The continue checks use 200 fresh training episodes. Any exception is listed under "Every change, crash and INCOMPLETE".

| Test | Arm | Failures (95 % interval) | Half-turned that failed | Most allowed | Verdict of the test, all seeds together |
| --- | --- | --- | --- | --- | --- |
| Unload round 1's continue check | seed 0 | 0 of 200 (0.0–1.8 %) |  | 5 of 200 | PASS |
| Unload round 1's gate | seed 0 | 0 of 565 (0.0–0.7 %) |  | 10 of 565 | PASS |
| Unload round 1's gate | seed 1 | 0 of 565 (0.0–0.7 %) |  | 10 of 565 | PASS |
| Unload round 1's gate | seed 2 | 2 of 565 (0.0–1.3 %) |  | 10 of 565 | PASS |
| Place round 1's continue check | seed 0 | 0 of 200 (0.0–1.8 %) |  | 5 of 200 | PASS |
| Place round 1's normal gate | seed 0 | 6 of 565 (0.4–2.3 %) |  | 10 of 565 | FAIL |
| Place round 1's normal gate | seed 1 | 28 of 565 (3.3–7.1 %) |  | 10 of 565 | FAIL |
| Place round 1's normal gate | seed 2 | 6 of 565 (0.4–2.3 %) |  | 10 of 565 | FAIL |
| Place round 1's corner gate | seed 0 | 3 of 435 (0.1–2.0 %) | 0 of 24 (0.0–14.2 %) | 14 of 435, half-turned 2 of 24 | FAIL |
| Place round 1's corner gate | seed 1 | 7 of 435 (0.6–3.3 %) | 0 of 24 (0.0–14.2 %) | 14 of 435, half-turned 2 of 24 | FAIL |
| Place round 1's corner gate | seed 2 | 21 of 435 (3.0–7.3 %) | 6 of 24 (9.8–46.7 %) | 14 of 435, half-turned 2 of 24 | FAIL |
| Place round 2's continue check | seed 0 | 1 of 200 (0.0–2.8 %) |  | 5 of 200 | PASS |
| Place round 2's normal gate | seed 0 | 0 of 565 (0.0–0.7 %) |  | 10 of 565 | FAIL |
| Place round 2's normal gate | seed 1 | 23 of 565 (2.6–6.0 %) |  | 10 of 565 | FAIL |
| Place round 2's normal gate | seed 2 | 44 of 565 (5.7–10.3 %) |  | 10 of 565 | FAIL |
| Place round 2's corner gate | seed 0 | 0 of 435 (0.0–0.8 %) | 0 of 24 (0.0–14.2 %) | 14 of 435, half-turned 2 of 24 | FAIL |
| Place round 2's corner gate | seed 1 | 41 of 435 (6.8–12.6 %) | 24 of 24 (85.8–100.0 %) | 14 of 435, half-turned 2 of 24 | FAIL |
| Place round 2's corner gate | seed 2 | 47 of 435 (8.0–14.1 %) | 0 of 24 (0.0–14.2 %) | 14 of 435, half-turned 2 of 24 | FAIL |

**Half-turned bin modules:** a place that fails 10 % of them still meets the bar of 2 in 24 56 % of the time, so the count says more than the pass.

## The unload with the grip rule switched off

The first 200 episodes of the gate's set, the same policies, the rule switched off. It has no bar and decides nothing. The gate itself has 565 episodes, so compare rates, not counts.

- **Off:** the limits along the pads and on the hand's turn, the still hand while closing, and the check before the module is held.
- **Not off:** a grip may start only from −5 to +20 mm in height (v4.2's window) and with the hand at 15 mm/s or slower.
- **Not counted:** grip requests and refusals. The rule's counters do not run while it is off.

| Policy | Arm | Failures (95 % interval) | By stage |
| --- | --- | --- | --- |
| Unload round 1's gate set with the rule off | seed 0 | 200 of 200 (98.2–100.0 %) | present: off_front 4, unload: cocked 1, unload: knocked 195 |
| Unload round 1's gate set with the rule off | seed 1 | 200 of 200 (98.2–100.0 %) | unload: knocked 200 |
| Unload round 1's gate set with the rule off | seed 2 | 200 of 200 (98.2–100.0 %) | present: off_front 22, unload: cocked 7, unload: knocked 171 |

## Grip requests, refusals and rejections

Totals over the episodes, with the mean per episode in brackets. "First accepted" is the number of episodes whose first grip request was taken. "Refused" is at the start of closing; "let go" is at the hold check.

| Test | Arm | Episodes | Requests | First accepted | Refused: height | pads | turn | reopening | moving | Let go: height | pads | turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unload round 1's continue check | seed 0 | 200 | 5614 (28.07) | 0 (0.00) | 5278 (26.39) | 0 (0.00) | 5 (0.03) | 0 (0.00) | 131 (0.66) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| Unload round 1's gate | seed 0 | 565 | 15812 (27.99) | 0 (0.00) | 14871 (26.32) | 0 (0.00) | 11 (0.02) | 0 (0.00) | 365 (0.65) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| Unload round 1's gate | seed 1 | 565 | 18370 (32.51) | 0 (0.00) | 17577 (31.11) | 0 (0.00) | 0 (0.00) | 0 (0.00) | 228 (0.40) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| Unload round 1's gate | seed 2 | 565 | 5054 (8.95) | 0 (0.00) | 4038 (7.15) | 34 (0.06) | 0 (0.00) | 0 (0.00) | 419 (0.74) | 0 (0.00) | 0 (0.00) | 0 (0.00) |

## Failures by stage

The script runs beside the learned skills only in the chain test, which has no result, so there is no scripted column.

| Test | Arm | Failures by stage |
| --- | --- | --- |
| Unload round 1's continue check | seed 0 | none |
| Unload round 1's gate | seed 0 | none |
| Unload round 1's gate | seed 1 | none |
| Unload round 1's gate | seed 2 | unload: not_held 2 |
| Place round 1's continue check | seed 0 | none |
| Place round 1's normal gate | seed 0 | place: damage 1, place: not_released 5 |
| Place round 1's normal gate | seed 1 | place: damage 24, place: not_released 4 |
| Place round 1's normal gate | seed 2 | place: damage 2, place: not_released 4 |
| Place round 1's corner gate | seed 0 | place: not_released 3 |
| Place round 1's corner gate | seed 1 | place: damage 1, place: not_released 5, place: not_seated 1 |
| Place round 1's corner gate | seed 2 | place: damage 1, place: not_released 19, place: not_seated 1 |
| Place round 2's continue check | seed 0 | place: not_released 1 |
| Place round 2's normal gate | seed 0 | none |
| Place round 2's normal gate | seed 1 | place: damage 2, place: not_released 13, place: not_seated 8 |
| Place round 2's normal gate | seed 2 | place: damage 7, place: not_released 33, place: not_seated 4 |
| Place round 2's corner gate | seed 0 | none |
| Place round 2's corner gate | seed 1 | place: damage 4, place: not_released 29, place: not_seated 8 |
| Place round 2's corner gate | seed 2 | place: damage 17, place: not_released 27, place: not_seated 3 |

## True against believed offsets

The module's place in the hand, in mm, as minimum / 10 % / median / 90 % / maximum. "Error" is the size of true minus believed, as median / 90 % / maximum. The grip rule sees only the believed offset. "Pads" is along the finger pads, "height" along the fingers.

| Test | Arm | Pads: true | Pads: believed | Pads: error | Height: true | Height: believed | Height: error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unload round 1's continue check | seed 0 | −2.962 / −1.291 / −0.295 / 0.875 / 2.285 | −0.702 / −0.517 / −0.179 / 0.128 / 0.482 | 0.584 / 1.286 / 2.961 | −2.611 / −2.191 / −1.35 / −0.865 / −0.41 | −2.079 / −1.712 / −1.18 / −0.834 / −0.568 | 0.243 / 0.56 / 0.79 |
| Unload round 1's gate | seed 0 | −3 / −1.342 / −0.303 / 0.912 / 2.626 | −0.824 / −0.472 / −0.153 / 0.222 / 0.513 | 0.567 / 1.412 / 2.817 | −2.661 / −2.077 / −1.351 / −0.835 / −0.344 | −2.188 / −1.615 / −1.137 / −0.827 / −0.495 | 0.236 / 0.538 / 0.861 |
| Unload round 1's gate | seed 1 | −3.041 / −0.963 / 0.178 / 1.31 / 3.221 | −0.651 / −0.295 / −0.063 / 0.153 / 0.327 | 0.588 / 1.484 / 3.228 | −2.657 / −1.608 / −1.269 / −0.897 / −0.463 | −2.191 / −1.496 / −1.248 / −0.955 / −0.553 | 0.102 / 0.181 / 0.466 |
| Unload round 1's gate | seed 2 | −2.47 / −1.091 / −0.156 / 1.106 / 3.057 | −0.667 / −0.21 / 0.081 / 0.261 / 0.54 | 0.583 / 1.394 / 2.827 | −2.551 / −1.74 / −1.14 / −0.768 / −0.19 | −2.011 / −1.355 / −1.033 / −0.766 / −0.244 | 0.156 / 0.46 / 0.71 |
| Place round 1's continue check | seed 0 | −3.219 / −1.644 / −0.308 / 0.921 / 2.77 | −1.495 / −1.059 / −0.103 / 0.835 / 1.485 | 0.554 / 1.485 / 2.183 | −2.874 / −2.266 / −1.222 / −0.503 / 0.481 | −2.684 / −2.204 / −1.222 / −0.466 / 0.473 | 0.096 / 0.195 / 0.364 |
| Place round 1's normal gate | seed 0 | −2.508 / −1.126 / −0.112 / 0.966 / 2.266 | −0.107 / −0.065 / 0 / 0.057 / 0.119 | 0.563 / 1.39 / 2.511 | −2.65 / −1.551 / −1.197 / −0.84 / −0.354 | −2.172 / −1.394 / −1.168 / −0.78 / −0.089 | 0.081 / 0.183 / 0.478 |
| Place round 1's normal gate | seed 1 | −2.508 / −1.126 / −0.112 / 0.966 / 2.266 | −0.107 / −0.065 / 0 / 0.057 / 0.119 | 0.563 / 1.39 / 2.511 | −2.65 / −1.551 / −1.197 / −0.84 / −0.354 | −2.172 / −1.394 / −1.168 / −0.78 / −0.089 | 0.081 / 0.183 / 0.478 |
| Place round 1's normal gate | seed 2 | −2.508 / −1.126 / −0.112 / 0.966 / 2.266 | −0.107 / −0.065 / 0 / 0.057 / 0.119 | 0.563 / 1.39 / 2.511 | −2.65 / −1.551 / −1.197 / −0.84 / −0.354 | −2.172 / −1.394 / −1.168 / −0.78 / −0.089 | 0.081 / 0.183 / 0.478 |
| Place round 1's corner gate | seed 0 | −3.204 / −1.768 / 0.046 / 1.612 / 3.519 | −1 / −1 / −1 / 1 / 1 | 0.509 / 1.239 / 2.519 | −2.655 / −2.355 / −2.018 / 0.019 / 0.204 | −2.2 / −2.2 / −2.2 / 0 / 0 | 0.091 / 0.197 / 0.455 |
| Place round 1's corner gate | seed 1 | −3.204 / −1.768 / 0.046 / 1.612 / 3.519 | −1 / −1 / −1 / 1 / 1 | 0.509 / 1.239 / 2.519 | −2.655 / −2.355 / −2.018 / 0.019 / 0.204 | −2.2 / −2.2 / −2.2 / 0 / 0 | 0.091 / 0.197 / 0.455 |
| Place round 1's corner gate | seed 2 | −3.204 / −1.768 / 0.046 / 1.612 / 3.519 | −1 / −1 / −1 / 1 / 1 | 0.509 / 1.239 / 2.519 | −2.655 / −2.355 / −2.018 / 0.019 / 0.204 | −2.2 / −2.2 / −2.2 / 0 / 0 | 0.091 / 0.197 / 0.455 |
| Place round 2's continue check | seed 0 | −3.164 / −1.586 / −0.168 / 1.095 / 2.103 | −1.445 / −0.888 / 0.005 / 0.918 / 1.455 | 0.611 / 1.531 / 2.583 | −2.892 / −2.027 / −1.125 / −0.17 / 0.528 | −2.695 / −1.866 / −1.123 / −0.16 / 0.495 | 0.078 / 0.228 / 0.375 |
| Place round 2's normal gate | seed 0 | −2.221 / −1.031 / 0.01 / 0.968 / 2.179 | −0.126 / −0.057 / 0 / 0.068 / 0.116 | 0.503 / 1.337 / 2.266 | −2.76 / −1.608 / −1.203 / −0.85 / −0.331 | −2.372 / −1.446 / −1.209 / −0.811 / 0.031 | 0.082 / 0.199 / 0.454 |
| Place round 2's normal gate | seed 1 | −2.221 / −1.031 / 0.01 / 0.968 / 2.179 | −0.126 / −0.057 / 0 / 0.068 / 0.116 | 0.503 / 1.337 / 2.266 | −2.76 / −1.608 / −1.203 / −0.85 / −0.331 | −2.372 / −1.446 / −1.209 / −0.811 / 0.031 | 0.082 / 0.199 / 0.454 |
| Place round 2's normal gate | seed 2 | −2.221 / −1.031 / 0.01 / 0.968 / 2.179 | −0.126 / −0.057 / 0 / 0.068 / 0.116 | 0.503 / 1.337 / 2.266 | −2.76 / −1.608 / −1.203 / −0.85 / −0.331 | −2.372 / −1.446 / −1.209 / −0.811 / 0.031 | 0.082 / 0.199 / 0.454 |
| Place round 2's corner gate | seed 0 | −3.289 / −1.78 / 0.087 / 1.641 / 3.423 | −1 / −1 / −1 / 1 / 1 | 0.586 / 1.384 / 2.588 | −2.586 / −2.356 / −1.992 / 0.044 / 0.222 | −2.2 / −2.2 / −2.2 / 0 / 0 | 0.094 / 0.2 / 0.386 |
| Place round 2's corner gate | seed 1 | −3.289 / −1.78 / 0.087 / 1.641 / 3.423 | −1 / −1 / −1 / 1 / 1 | 0.586 / 1.384 / 2.588 | −2.586 / −2.356 / −1.992 / 0.044 / 0.222 | −2.2 / −2.2 / −2.2 / 0 / 0 | 0.094 / 0.2 / 0.386 |
| Place round 2's corner gate | seed 2 | −3.289 / −1.78 / 0.087 / 1.641 / 3.423 | −1 / −1 / −1 / 1 / 1 | 0.586 / 1.384 / 2.588 | −2.586 / −2.356 / −1.992 / 0.044 / 0.222 | −2.2 / −2.2 / −2.2 / 0 / 0 | 0.094 / 0.2 / 0.386 |

## Forces

Largest contact per episode, in N, as 90 % / maximum over the episodes. The limit is 50 N at the tester's nest, the tray or the bin. "The arm itself" is contact of the arm, not the module: in the unload with a tester, in the place with the tray, the bin, the modules beside the target or the bench. It is not judged, only reported. The scripted place does not measure it.

| Test | Arm | Skill | Contact | The arm itself |
| --- | --- | --- | --- | --- |
| Unload round 1's continue check | seed 0 | unload | 21.502 / 29.208 | 0 / 0 |
| Unload round 1's gate | seed 0 | unload | 21.89 / 33.666 | 0 / 0 |
| Unload round 1's gate | seed 1 | unload | 22.887 / 37.628 | 0 / 0 |
| Unload round 1's gate | seed 2 | unload | 21.873 / 36.741 | 0 / 0 |
| Unload round 1's gate set with the rule off | seed 0 | unload | 17.536 / 32.917 | 0 / 0 |
| Unload round 1's gate set with the rule off | seed 1 | unload | 20.304 / 38.572 | 0 / 0 |
| Unload round 1's gate set with the rule off | seed 2 | unload | 20.295 / 43.422 | 0 / 0 |
| Place round 1's continue check | seed 0 | place | 30.147 / 38.949 | 0 / 0 |
| Place round 1's normal gate | seed 0 | place | 31.212 / 51.394 | 0 / 0 |
| Place round 1's normal gate | seed 1 | place | 31.853 / 90.103 | 0 / 0 |
| Place round 1's normal gate | seed 2 | place | 30.504 / 74.696 | 0 / 0 |
| Place round 1's corner gate | seed 0 | place | 30.107 / 45.097 | 0 / 0 |
| Place round 1's corner gate | seed 1 | place | 27.721 / 69.266 | 0 / 0 |
| Place round 1's corner gate | seed 2 | place | 31.894 / 53.679 | 0 / 0 |
| Place round 2's continue check | seed 0 | place | 25.866 / 33.885 | 0 / 0 |
| Place round 2's normal gate | seed 0 | place | 28.029 / 41.853 | 0 / 0 |
| Place round 2's normal gate | seed 1 | place | 30.574 / 75.423 | 0 / 0 |
| Place round 2's normal gate | seed 2 | place | 31.018 / 64.751 | 0 / 0 |
| Place round 2's corner gate | seed 0 | place | 27.707 / 36.798 | 0 / 0 |
| Place round 2's corner gate | seed 1 | place | 30.978 / 82.464 | 0 / 0 |
| Place round 2's corner gate | seed 2 | place | 37.208 / 96.128 | 0 / 0 |

## Spread of the x/y position inputs

The running spread each policy divides its inputs by, in mm. A wide spread makes a small error look small. In a place of round 2 it is fixed at 15 mm by design. The table has the first and last checkpoint of each run's last attempt and the range over all of them; every checkpoint is in [nv_results_spreads.md](nv_results_spreads.md).

| Run | Input | First | Last | Range |
| --- | --- | --- | --- | --- |
| `nv_place_r1_seed0` | tcp_x | 28.6 | 11.2 | 11.2 to 28.6 |
| `nv_place_r1_seed0` | tcp_y | 24.8 | 9.4 | 9.4 to 24.8 |
| `nv_place_r1_seed0` | target_x | 28.9 | 11.3 | 11.3 to 28.9 |
| `nv_place_r1_seed0` | target_y | 25.2 | 9.7 | 9.7 to 25.2 |
| `nv_place_r1_seed0` | module_x | 28.6 | 11.2 | 11.2 to 28.6 |
| `nv_place_r1_seed0` | module_y | 24.7 | 9.4 | 9.4 to 24.7 |
| `nv_place_r1_seed1` | tcp_x | 48.6 | 29 | 29 to 53.1 |
| `nv_place_r1_seed1` | tcp_y | 17.5 | 8.8 | 8.8 to 17.5 |
| `nv_place_r1_seed1` | target_x | 49.1 | 29.3 | 29.3 to 53.6 |
| `nv_place_r1_seed1` | target_y | 17.8 | 9.2 | 9.2 to 17.8 |
| `nv_place_r1_seed1` | module_x | 48.7 | 29 | 29 to 53.1 |
| `nv_place_r1_seed1` | module_y | 17.5 | 8.8 | 8.8 to 17.5 |
| `nv_place_r1_seed2` | tcp_x | 37.1 | 42.8 | 37.1 to 66.6 |
| `nv_place_r1_seed2` | tcp_y | 23.7 | 11.6 | 11.6 to 23.7 |
| `nv_place_r1_seed2` | target_x | 37.6 | 43.7 | 37.6 to 67.9 |
| `nv_place_r1_seed2` | target_y | 24.1 | 11.9 | 11.9 to 24.1 |
| `nv_place_r1_seed2` | module_x | 37.1 | 42.8 | 37.1 to 66.6 |
| `nv_place_r1_seed2` | module_y | 23.7 | 11.6 | 11.6 to 23.7 |
| `nv_place_r2_seed0` | tcp_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed0` | tcp_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed0` | target_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed0` | target_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed0` | module_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed0` | module_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed1` | tcp_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed1` | tcp_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed1` | target_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed1` | target_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed1` | module_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed1` | module_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed2` | tcp_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed2` | tcp_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed2` | target_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed2` | target_y | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed2` | module_x | 15 | 15 | 15 to 15 |
| `nv_place_r2_seed2` | module_y | 15 | 15 | 15 to 15 |
| `nv_unload_r1_seed0` | tcp_x | 23.7 | 13.6 | 13.6 to 26.8 |
| `nv_unload_r1_seed0` | tcp_y | 18.6 | 10.3 | 10.3 to 18.8 |
| `nv_unload_r1_seed0` | target_x | 23.8 | 13.7 | 13.7 to 26.9 |
| `nv_unload_r1_seed0` | target_y | 18.5 | 11 | 11 to 19 |
| `nv_unload_r1_seed1` | tcp_x | 19.7 | 12.3 | 12.3 to 23.4 |
| `nv_unload_r1_seed1` | tcp_y | 20.2 | 11.3 | 11.3 to 20.4 |
| `nv_unload_r1_seed1` | target_x | 19.8 | 12.9 | 12.9 to 23.9 |
| `nv_unload_r1_seed1` | target_y | 21.2 | 12 | 12 to 21.3 |
| `nv_unload_r1_seed2` | tcp_x | 16.2 | 5.6 | 5.6 to 16.2 |
| `nv_unload_r1_seed2` | tcp_y | 12.8 | 7.2 | 7.2 to 13.4 |
| `nv_unload_r1_seed2` | target_x | 16.9 | 6.1 | 6.1 to 16.9 |
| `nv_unload_r1_seed2` | target_y | 13.5 | 8 | 8 to 13.8 |

## Training runs

| Run | Attempt | Ended | Hours | Validation at 1.9M | at 2.0M | Note |
| --- | --- | --- | --- | --- | --- | --- |
| `nv_unload_r1_seed0` | 1 | finished | 4.99 | 48 of 60 | 51 of 60 |  |
| `nv_unload_r1_seed1` | 1 | finished | 5.98 | 59 of 60 | 60 of 60 |  |
| `nv_unload_r1_seed2` | 1 | finished | 5.78 | 60 of 60 | 60 of 60 |  |
| `place_pool` | 1 | done | 0.16 |  |  |  |
| `nv_place_r1_seed0` | 1 | finished | 7.07 |  |  |  |
| `nv_place_r1_seed1` | 1 | finished | 5.93 |  |  |  |
| `nv_place_r1_seed2` | 1 | finished | 5.70 |  |  |  |
| `nv_place_r2_seed0` | 1 | finished | 6.71 |  |  |  |
| `nv_place_r2_seed1` | 1 | finished | 9.35 |  |  |  |
| `nv_place_r2_seed2` | 1 | finished | 9.61 |  |  |  |

## Every change, crash and INCOMPLETE

**Decisions**

- none

**Notes in the ledger**

- none

**Crashes and jobs that did not finish**

- none

**Episodes whose code raised** (raised twice, it counts as a failure)

- none

**INCOMPLETE readings** (no verdict, no round used)

- none

## Hours

67.13 process-hours used; the limit is 85. This counts 2 for the measurements before the approval. The rule-off reading decides nothing and is not counted: 0.08 h.

## Where the numbers come from

*Filled by `scripts/nv_fill_results.py`; not edited by hand.* The one exception is the section "Added after the results".

- **Ledger:** `results/nv/ledger.jsonl`, 86 lines, sha256 `f6e85a613ed71a5244625b5beb42f2b10594d04e5d110ae7b50cee35e3fb19c6`. Each line carries the hash of the line before it.
- **Rules:** `docs/nv_preregistration.md`, sha256 `87423ade6fd6e8eb688a32a4412f964a90da5ee07dba837aa85827ff0263722c`.
- **Wording:** `docs/nv_results_template.md`, sha256 `80205d6e4b2d982836adbea05a13d127d64e412655c1e7594c57eb8dcd2a5e12`, for every outcome.
- **Tests ran at commit** `9230e9fcc8c1677db7a4266ad042b0218fcd3135`, `b34d60d11babe888da5ba6f798bb43de93f3cb75`, `b4df6277e21480692ca62eb0fd0cd8593915a8cf`.
- Every verdict above was read again from its files when this page was filled, and gave the same.
