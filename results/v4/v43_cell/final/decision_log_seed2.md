# v4.3 decision log: the gap check's inputs and choices

Training range: 300 training shifts of configs/cell_scheduler_v1.yaml (13654 decisions), played by policy.

| seed | decisions (per shift) | invalid | waited | as svf (Wilson) | model as svf | decisions outside the training range | features outside |
|---|---|---|---|---|---|---|---|
| seed2 | 225 (37.5) | 0 | 32 | 0.84 [0.7865, 0.8821] | 0.9752 [0.9744, 0.976] | 0 of 225 | none |

Visit durations (observed from one decision to the next, against the believed Timing's expected visit):

| seed | tester | visits (waited) | observed mean s | expected mean s | ratio | median difference s |
|---|---|---|---|---|---|---|
| seed2 | TA | 88 (27) | 38.87 | 50.8 | 0.7651 | -4.38 |
| seed2 | TB | 37 (0) | 56.2 | 49.46 | 1.1362 | 0.94 |
| seed2 | TC | 94 (5) | 42.92 | 40.09 | 1.0706 | -0.22 |
