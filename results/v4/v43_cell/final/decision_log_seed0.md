# v4.3 decision log: the gap check's inputs and choices

Training range: 300 training shifts of configs/cell_scheduler_v1.yaml (13648 decisions), played by policy.

| seed | decisions (per shift) | invalid | waited | as svf (Wilson) | model as svf | decisions outside the training range | features outside |
|---|---|---|---|---|---|---|---|
| seed0 | 248 (41.33) | 0 | 53 | 0.9395 [0.9026, 0.963] | 0.9649 [0.9639, 0.9658] | 1 of 248 | visit_TC_parked_first, visit_TC_conveyor_first |

Visit durations (observed from one decision to the next, against the believed Timing's expected visit):

| seed | tester | visits (waited) | observed mean s | expected mean s | ratio | median difference s |
|---|---|---|---|---|---|---|
| seed0 | TA | 85 (26) | 37.7 | 50.56 | 0.7456 | -1.66 |
| seed0 | TB | 43 (9) | 41.75 | 53.02 | 0.7875 | -7.71 |
| seed0 | TC | 114 (18) | 41.8 | 46.91 | 0.8911 | -0.8 |
