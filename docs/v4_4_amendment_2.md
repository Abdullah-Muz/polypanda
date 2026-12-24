# v4.4 pre-registration, amendment 2 (a near miss in place v2's round 2)

**Approval:** approved by the user on 2026-12-24, while round 2's pilot was training and before anyone had read its validations after 100k steps. At 50k and 100k it failed all 41 tray and 7 of 19 bin episodes, as round 1's pilot had. The approved text (`docs/v4_4_preregistration.md` at `1106ef6`) and amendment 1 are not edited.

This file is on its own branch, `v44-near-miss`, because the pilot's checkout must not move while it runs. It is merged into `v44-code` afterwards, whatever the result.

## The change

If round 2's pilot is NO-GO **and a near miss as defined here**, round 3 builds on round 2's configs, so the bin's waiting cost (amendment 1) stays, plus one more change. This is an exception to §0 and §17 B7 ("a NO-GO round's change is dropped") and to amendment 1's "What stays". In every other case those rules stand.

## "Near miss", in numbers

All five must hold, read from the pilot's `reading.json`, which must have no `problems`:

| # | Condition | GO's own bar | Round 1's pilot |
|---|---|---|---|
| 1 | Bin: at most 5 failures of 19 at every validation from 600k | the same | 7: fails |
| 2 | Flipped bin: at least 23 of 24 | the same | 0: fails |
| 3 | Low z: at least 93 of 100 | 95 | 91: fails |
| 4 | Trays from 600k: at most 3 failures of 41 at each validation, and at most 14 in all nine together | at most 1 at each | up to 6, 23 in all: fails |
| 5 | Trays at 900k, 950k and 1M: at most 1 failure at each | the same | 1, 1, 2: fails |

Conditions 1 and 2 are not relaxed: the only reason to keep the bin's change is that it fully worked. Reaching the trays later than 500k does not rule out a near miss if all five hold.

## Round 3's one added change

Add up the failure kinds in `cells.jsonl` over the nine validations from 600k, all 60 episodes of each:

- **If `not_seated` and `damage` together are at least half of all failures,** round 3 adds the release interlock e2 at 3 mm (`env.release_over_pocket: 0.003`).
- **Otherwise there is no round 3.** Place v2 stops and is reported as a miss.

## What stays

- A near miss is still reported as a NO-GO.
- Round 3 is the last round: one pilot, seed 0, 1M steps, reset seeds 782700-782999, under **the same gate, with no bar relaxed**. If it fails, §7 applies.
- Round 3's configs are still committed, and approved by the user, before it trains (§3).

## Disclosed

- B7 was decided on 2026-12-19 to stop a failed round's change from being kept. This exception was written after round 1's result and during round 2.
- Under it, round 3 would carry two changes from round 1.
- A near miss was judged about 10-15% likely when this was approved.
