**setdown/fair_n6_seeds4.json** against watch2ms/fair_n6_seeds4.json (the new hand-off readings left out): the same modules yes, events yes, doors yes, activities yes, timeline yes; wall 146.1 -> 133.1 s

KPIs before -> after: sorted 6 -> 6; not_tested 0 -> 0; escapes 0 -> 0; false_rejects 0 -> 0; failures_by_stage {} -> {}; sort_correct 6 -> 6; shift_s 358.7 -> 358.7

| module | record same | outcome same | set down by the slot | place before | place after |
|---|---|---|---|---|---|
| 0 | yes | yes | - | pass_tray 0: ok True, tray force 5.4 N, released | pass_tray 0: ok True, tray force 5.4 N, released |
| 1 | yes | yes | - | pass_tray 1: ok True, tray force 8.6 N, released | pass_tray 1: ok True, tray force 8.6 N, released |
| 2 | yes | yes | - | pass_tray 3: ok True, tray force 7.0 N, released | pass_tray 3: ok True, tray force 7.0 N, released |
| 3 | yes | yes | - | pass_tray 2: ok True, tray force 25.2 N, released | pass_tray 2: ok True, tray force 25.2 N, released |
| 4 | yes | yes | - | pass_tray 4: ok True, tray force 8.2 N, released | pass_tray 4: ok True, tray force 8.2 N, released |
| 5 | yes | yes | - | fail_bin None: ok True, tray force - N, released | fail_bin None: ok True, tray force - N, released |

Hand-off in-hand belief error (truth minus belief, TCP frame; x along the finger pads):

| module | place | ok | error x/y/z mm | horizontal mm |
|---|---|---|---|---|
| 0 | pass_tray 0 | True | -1.26/-0.0/-0.09 | 1.26 |
| 1 | pass_tray 1 | True | 0.51/0.0/0.09 | 0.51 |
| 2 | pass_tray 3 | True | 0.01/-0.0/0.04 | 0.01 |
| 3 | pass_tray 2 | True | -1.41/0.0/-0.02 | 1.41 |
| 4 | pass_tray 4 | True | 0.93/0.0/0.15 | 0.93 |
| 5 | fail_bin None | True | 1.01/-0.0/-0.01 | 1.01 |

**setdown/v42_seed0_n6_seeds4.json** against watch2ms/v42_seed0_n6_seeds4.json (the new hand-off readings left out): the same modules NO, events NO, doors yes, activities NO, timeline yes; wall 135.3 -> 121.7 s

KPIs before -> after: sorted 5 -> 5; not_tested 0 -> 0; escapes 0 -> 0; false_rejects 0 -> 0; failures_by_stage {'sort_pass_tray': 1} -> {'sort_pass_tray': 1}; sort_correct 5 -> 5; shift_s 300.8 -> 304.9

| module | record same | outcome same | set down by the slot | place before | place after |
|---|---|---|---|---|---|
| 0 | yes | yes | - | pass_tray 0: ok True, tray force 22.2 N, released | pass_tray 0: ok True, tray force 22.2 N, released |
| 1 | yes | yes | - | pass_tray 1: ok True, tray force 17.3 N, released | pass_tray 1: ok True, tray force 17.3 N, released |
| 2 | yes | yes | - | pass_tray 3: ok True, tray force 19.7 N, released | pass_tray 3: ok True, tray force 19.7 N, released |
| 3 | yes | yes | - | pass_tray 2: ok True, tray force 17.4 N, released | pass_tray 2: ok True, tray force 17.4 N, released |
| 4 | no | yes | yes | pass_tray 4: ok False, tray force 65.6 N, not_released, released by the slot | pass_tray 4: ok False, tray force 29.5 N, not_released, hand-back set_down, released by the slot |
| 5 | yes | yes | - | fail_bin None: ok True, tray force - N, released | fail_bin None: ok True, tray force - N, released |

Hand-off in-hand belief error (truth minus belief, TCP frame; x along the finger pads):

| module | place | ok | error x/y/z mm | horizontal mm |
|---|---|---|---|---|
| 0 | pass_tray 0 | True | -1.26/-0.0/-0.08 | 1.26 |
| 1 | pass_tray 1 | True | 0.1/0.0/0.17 | 0.1 |
| 2 | pass_tray 3 | True | -0.31/-0.0/-0.01 | 0.31 |
| 3 | pass_tray 2 | True | 0.42/-0.0/-0.11 | 0.42 |
| 4 | pass_tray 4 | False | -4.46/-0.01/0.21 | 4.46 |
| 5 | fail_bin None | True | 1.99/-0.0/-0.01 | 1.99 |

