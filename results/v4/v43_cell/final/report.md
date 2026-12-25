# v4.3 physics report

Bars from /home/fwdev/projects/polypanda_v43train/docs/v4_3_targets.md (sha256 f8de371338110d0d) section 5.4: C1 higher, C2 no more than, C6 gap if more than 3.0 % below svf. Verdicts given.

## C1 throughput and C2 modules not tested (all-RL against the fair cell, svf)

| seed | all-RL judged/h | fair judged/h | change | shifts above | C1 | not tested all-RL / fair | C2 |
|---|---|---|---|---|---|---|---|
| seed0 | 59.86 | 57.82 | +3.5 % | 5 of 6 | MET | 0 / 0 | MET |
| seed1 | 68.9 | 57.82 | +19.2 % | 6 of 6 | MET | 4 / 0 | MISSED |
| seed2 | 60.51 | 57.82 | +4.7 % | 4 of 6 | MET | 2 / 0 | MISSED |

## C6 the gap check (all-RL against the v4.2 cell under svf)

| seed | all-RL judged/h | v4.2 svf judged/h | change | shifts above | gap found | model's prediction (S-45, 30 modules) |
|---|---|---|---|---|---|---|
| seed0 | 59.86 | 66.07 | -9.4 % | 2 of 6 | GAP | +0.81 % [0.7936, 0.8278] |
| seed1 | 68.9 | 67.61 | +1.9 % | 3 of 6 | no gap | +0.05 % [-0.0012, 0.0967] |
| seed2 | 60.51 | 63.4 | -4.6 % | 2 of 6 | GAP | +0.15 % [0.1199, 0.1805] |

## C3 quality (reported, no bar)

| cell | judged | escapes | false rejects | sort correct | not tested | operator | utilisation | decisions (per shift, invalid, as svf) |
|---|---|---|---|---|---|---|---|---|
| allrl_seed0 | 165/180 | 0 | 3 | 0.9818 | 0 | 15 | 0.2647 | 248 (41.33, 0, 233 of 248) |
| allrl_seed1 | 172/180 | 0 | 3 | 0.9826 | 4 | 4 | 0.2906 | 250 (41.67, 0, 247 of 250) |
| allrl_seed2 | 163/180 | 0 | 3 | 0.9816 | 2 | 15 | 0.2482 | 225 (37.5, 0, 189 of 225) |
| fair | 180/180 | 0 | 3 | 0.9833 | 0 | 0 | 0.2371 | svf |
| v42_seed0 | 170/180 | 0 | 3 | 0.9824 | 0 | 10 | 0.2822 | svf |
| v42_seed1 | 169/180 | 0 | 3 | 0.9822 | 7 | 4 | 0.2853 | svf |
| v42_seed2 | 165/180 | 0 | 3 | 0.9818 | 1 | 14 | 0.26 | svf |

Failures by stage: allrl_seed0 {'insert': 9, 'sort_pass_tray': 8, 'door_open': 3, 'unload': 1}; allrl_seed1 {'insert': 17, 'door_open': 1, 'not_running': 3, 'pick': 3}; allrl_seed2 {'insert': 26, 'unload': 3, 'sort_rework_tray': 3, 'pick': 3}; fair {'insert': 3}; v42_seed0 {'insert': 7, 'sort_pass_tray': 5, 'door_open': 2, 'unload': 1}; v42_seed1 {'insert': 19, 'door_open': 1, 'not_running': 3, 'pick': 3}; v42_seed2 {'insert': 23, 'unload': 3, 'pick': 2, 'sort_rework_tray': 1}

## Tilt after a failed insertion (final shifts; descriptive only)

DESCRIPTIVE ONLY (docs/v4_3_plan.md section 13, note of 2026-12-19): no bar, no target, no verdict; the tilt is the simulator's truth, which the controller never sees; reported beside C3, never as a result.

(i) The insertion after an unjam that held, by the held tilt (deg): seated of n (none: no next insertion).

| scope | <5 | 5-45 | >=45 | unjams not held |
|---|---|---|---|---|
| allrl_seed0 | 4 of 5 | 0 of 0 | 0 of 0 | 2 |
| allrl_seed1 | 15 of 16 | 0 of 0 | 0 of 0 | 0 |
| allrl_seed2 | 3 of 8 | 0 of 1 | 0 of 0 | 11 |
| fair | 1 of 1 | 2 of 2 | 0 of 0 | 0 |
| v42_seed0 | 3 of 3 | 0 of 1 | 0 of 0 | 2 |
| v42_seed1 | 11 of 14 | 0 of 1 | 0 of 0 | 0 |
| v42_seed2 | 4 of 7 | 0 of 0 | 0 of 1 | 11 |
| pooled | 41 of 54 | 2 of 5 | 0 of 1 | 26 |
| pooled, distinct | 31 of 43 | 2 of 5 | 0 of 1 | 24 |

(ii) The extra unloads, by the module's tilt in the nest after the failed unload (deg): held of n.

| scope | kind | <45 | >=45 |
|---|---|---|---|
| allrl_seed0 | after_unjam | 0 of 0 | 0 of 2 |
| allrl_seed0 | f6 | 0 of 0 | 0 of 1 |
| allrl_seed0 | other | 0 of 0 | 0 of 0 |
| allrl_seed1 | after_unjam | 0 of 0 | 0 of 0 |
| allrl_seed1 | f6 | 0 of 0 | 0 of 0 |
| allrl_seed1 | other | 0 of 0 | 0 of 0 |
| allrl_seed2 | after_unjam | 2 of 7 | 0 of 4 |
| allrl_seed2 | f6 | 0 of 0 | 0 of 3 |
| allrl_seed2 | other | 0 of 0 | 0 of 0 |
| fair | after_unjam | 0 of 0 | 0 of 0 |
| fair | f6 | 0 of 0 | 0 of 0 |
| fair | other | 0 of 0 | 0 of 0 |
| v42_seed0 | after_unjam | 0 of 1 | 0 of 1 |
| v42_seed0 | f6 | 0 of 1 | 0 of 0 |
| v42_seed0 | other | 0 of 0 | 0 of 0 |
| v42_seed1 | after_unjam | 0 of 0 | 0 of 0 |
| v42_seed1 | f6 | 0 of 0 | 0 of 0 |
| v42_seed1 | other | 0 of 0 | 0 of 0 |
| v42_seed2 | after_unjam | 1 of 6 | 0 of 5 |
| v42_seed2 | f6 | 0 of 0 | 0 of 3 |
| v42_seed2 | other | 0 of 0 | 0 of 0 |
| pooled | after_unjam | 3 of 14 | 0 of 12 |
| pooled | f6 | 0 of 1 | 0 of 7 |
| pooled | other | 0 of 0 | 0 of 0 |
| pooled, distinct | after_unjam | 3 of 13 | 0 of 11 |
| pooled, distinct | f6 | 0 of 1 | 0 of 7 |
| pooled, distinct | other | 0 of 0 | 0 of 0 |
