# v4.4 at a glance: a second try at the learned unload

**v4.4 missed its goal,** and stopped early. The goal was a learned unload and a learned place working as one chain. The new place ("place v2") failed its pilot check in both rounds I tried, so the unload was never trained and the chain was never tested. By the rules I registered beforehand, that is a miss.

- **No v4.4 model is released.** The cell is unchanged: it keeps the scripted unload and v4.2's learned place.
- **No final test was run.** The final sets were drawn and committed, and nothing has been run on them.
- **I stopped after two of three allowed rounds,** after seeing the second result. The plan has no procedure for stopping early, so I disclose it here.

## What I tried

v4.2's place learned from scripted hand-offs, which hold the module almost centred. A learned unload holds it off centre. Place v2 trained from scratch on 1,200 hand-offs: 600 scripted and 600 off centre. Each round made one change and had one pilot: one seed, 1 million steps.

| Pilot check | Needed | Round 1: the wider hand-offs | Round 2: plus a waiting cost at the FAIL bin |
|---|---|---|---|
| Trays, best result by 500k steps | at most 1 failure of 41 | 7 | 17 |
| Trays, each reading from 600k to 1M | at most 1 of 41 | 6, 3, 3, 5, 1, 1, 1, 1, 2 | 10, 2, 5, 5, 2, 1, 1, 1, 4 |
| FAIL bin, each reading from 600k | at most 5 failures of 19 | 7 every time | 0 to 2 |
| FAIL bin, module held half a turn round | at least 23 of 24 | 0 | **24** |
| Module held 4 mm low | at least 95 of 100 | 91 | 86 |
| **Verdict** | | **no-go** | **no-go** |

- **Round 1** learned the trays too late. When the module was held half a turn round, it carried the module away from the bin and never let go.
- **Round 2 fixed the bin.** The trays came later still, and modules held low did not improve. It was not a near miss under the definition I set while it trained, before its result.

## Why it missed

**The likeliest cause, not proven:** the policy corrected sideways errors too weakly. Its position inputs are divided by their running spread, which had reached 75 / 110 mm (x / y) by 400k steps in round 2 and 16 / 149 mm in round 1, against 12 / 13 mm for v4.2's fastest seed. A 5 mm error then looks small. Against this, multiplying the position error by 6 rescued only 1 of 13 failed episodes.

Luck may explain why round 2's trays were slower than round 1's. In the low-hold test, 8 of round 2's 14 failures were damage. In the late damage cases I replayed, the module was mostly being pressed on the tops of the pocket walls (9 of 11).

## What was weak in my own test

None of this changes the result: round 2 also missed the low-hold check, and round 1 missed every check.

- **The tray check was strict and noisy.** One failure in 41 fits a true failure rate from 0.1 to 12.9 %.
- **Each pilot was one seed,** so it cannot separate a change from luck.
- **Round 2's predictions were badly set.** Both missed, so its explanation of the slow trays was not tested as intended.
- **The training hand-offs were wider than the chain needed.** Of the 450 taken directly from learned unloads, 403 failed the camera check that comes before the place. Whether that slowed learning was not tested.

## What this does not show

It does not show that a learned place cannot handle off-centre modules. It shows that these two recipes did not pass this check, with one seed and 1 million steps each. A later try would first agree which hand-offs the unload may pass on, train the place for that range with several seeds, and use a check sized for the failure rate it must detect.

## Changes to the plan

- **Round 2's change was replaced** after round 1's result and before round 2 trained: the bin's waiting cost instead of a stricter release rule ([amendment 1](v4_4_amendment_1.md)).
- **The near-miss rule was added** while round 2 trained, before its result ([amendment 2](v4_4_amendment_2.md)).

## The other readings the plan promised

I ran these on 2026-12-25, after both verdicts. They change nothing above. Each round used its own episodes.

| Placed | Round 1 | Round 2 |
|---|---|---|
| Fresh hand-offs, of 100 | 97 | 90 |
| Module held 4 mm off along the pads and 3 mm low, of 50 | 42 | 44 |
| FAIL bin, module half a turn round, with sampled actions, of 24 | 0 | 24 |
| FAIL bin, same seeds, module not turned, of 24 | 24 | 23 |
| v4.2's place on the 4 mm low test, seeds 0 / 1 / 2, of 100 | 64 / 88 / 95 | 67 / 85 / 96 |

**On the low test, v4.2's seed 2 scored higher than the new place** (95 and 96 against 91 and 86), without training for it. It had one addition: its height input was limited to its training range. v4.2's other two seeds fell short of the 95 needed.

## Sources

[Pre-registration](v4_4_preregistration.md) · [run notes](v4_4_run_notes.md), sections 14 to 17 · readings: [round 1](../results/v4/v44/place_v2_r1_pilot/reading.json), [round 2](../results/v4/v44/place_v2_r2_pilot/reading.json) · other readings: [round 1](../results/v4/v44/place_v2_r1_pilot_reported/summary.json), [round 2](../results/v4/v44/place_v2_r2_pilot_reported/summary.json)
