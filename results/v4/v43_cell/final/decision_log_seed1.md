# v4.3 decision log: the gap check's inputs and choices

Training range: 300 training shifts of configs/cell_scheduler_v1.yaml (13652 decisions), played by policy.

| seed | decisions (per shift) | invalid | waited | as svf (Wilson) | model as svf | decisions outside the training range | features outside |
|---|---|---|---|---|---|---|---|
| seed1 | 250 (41.67) | 0 | 55 | 0.988 [0.9653, 0.9959] | 0.9937 [0.9933, 0.9941] | 5 of 250 | visit_TB_parked_first, visit_TB_conveyor_first |

Visit durations (observed from one decision to the next, against the believed Timing's expected visit):

| seed | tester | visits (waited) | observed mean s | expected mean s | ratio | median difference s |
|---|---|---|---|---|---|---|
| seed1 | TA | 12 (0) | 33.78 | 37.2 | 0.9079 | -2.9 |
| seed1 | TB | 143 (55) | 32.59 | 48.53 | 0.6715 | -0.65 |
| seed1 | TC | 89 (0) | 42.25 | 46.23 | 0.914 | -6.89 |
