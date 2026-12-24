# v4.4 pre-registration, amendment 1 (place v2, round 2)

**Approval:** approved by the user on 2026-12-24, bin_wait 'held', after round 1's pilot was read and before round 2 trains. The approved text (`docs/v4_4_preregistration.md` at `1106ef6`) is not edited; this file sits beside it.

## What changes

Place v2's round 2 change is **the FAIL bin's waiting cost**, in place of the release interlock (e2) that §0, §3, §12 and §17 B9 name for round 2.

- In a bin episode, the existing cost of 0.03 a step (`reward.seated_wait`) is paid at every step the module is held. Before, it was paid only while the module was over the bin's footprint.
- Config: `reward.bin_wait: held`. Its size does not change.
- Training only. Evaluation, the trays' reward, the observation, the action layer and the release interlock are unchanged.

This is round 2's one change. **No separate change is made for the trays.**

## Why

Written after round 1's pilot was read: **NO-GO**. Trays: 8 failures of 41 at 500k, 6 at 600k, 1 at each validation from 800k to 950k, 2 at 1M (at most 1 was allowed at one validation by 500k and at every one from 600k). Bin: 12 of 19 at every validation from 550k (14 needed). Flipped bin 0/24 (23 needed). Low z 91/100 (95 needed). The full reading is in `results/v4/v44/place_v2_r1_pilot/`.

This change rests on that pilot's and v4.2's training-stream logs, and on replays of the pilot's own validation episodes. No dev, final, stretch or chain set was opened or evaluated for it.

1. **The bin.** At every validation, the pilot failed the 7 bin episodes in which the module is held half a turn round. It carried the module away from the bin, which stopped the cost. The scripted place puts all 7 in the bin, so they can be done.
2. **The trays, as a hypothesis.** The same failure probably slowed the trays, in two ways:
   - Those episodes ran to the time limit and took an estimated 38% of the training steps to 950k. By 500k the pilot had seen about 3,600 tray episodes, against 5,350 to 5,570 in v4.2's round 2.
   - They widened the running scale of the observed module position along y to 150-180 mm from 500k, against 9-36 mm in v4.2's round 2. The same tray offset therefore reached the policy as a much smaller number.
   - Against it: v4.2 round 1's seed 2 had the bin failure and a y scale of about 103 mm, and still learned the trays by 400k.

## Stated before training, reported, not gating

If the hypothesis is right, round 2's pilot at 500k shows at least 5,000 tray episodes and a y scale below 60 mm. Both are read from `curriculum.jsonl` (curriculum episodes / 0.85) and the 500k checkpoint's normalization file. If both hold and the trays still miss, the hypothesis is reported as wrong.

## What stays

- Round 2 builds on round 1's configs, has one pilot (seed 0, 1M steps) under §3's gate, uses reset seeds 782400-782699, and counts as one of the three rounds.
- Every bar, set, seed range and lock rule.
- §17 B7: if round 2's pilot is NO-GO, this change is dropped and round 3 builds on round 1's configs.
- e2 is not used in round 2. It stays a candidate for round 3, at 3 mm.
- Round 3's change is still named and approved before it trains (§3).

## Disclosed

- e2 was pre-named before round 1; this change was chosen after seeing round 1's pilot.
- The pilot missed the gate on the trays as well as the bin. The trays failed 1 of 41 at each validation from 800k to 950k, too late for the gate's 500k and 600k bars, and 2 of 41 at 1M.
- Before round 2 trained, its chance of passing the pilot was judged at about 30%.
