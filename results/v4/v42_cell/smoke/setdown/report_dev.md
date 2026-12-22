# v4.2 cell report (DEVELOPMENT: not final)

## Integrity
- PROBLEM: fair: not run from a clean tree
- PROBLEM: v42_seed0: not run from a clean tree
- note: v42_seed0: NON-BINDING stand-ins {'pick': 'script', 'unload': 'compliant', 'present': 'script'}
- pending cells: v42_seed1, v42_seed2, v41style_seed0, v41style_seed1, v41style_seed2, loo_pick_seed0, loo_pick_seed1, loo_pick_seed2, loo_unload_seed0, loo_unload_seed1, loo_unload_seed2, loo_present_seed0, loo_present_seed1, loo_present_seed2, loo_place_seed0, loo_place_seed1, loo_place_seed2

## C1 throughput and C2 modules not tested (each training seed separately)

| seed | v4.2 judged/h | fair judged/h | change | shifts above | C1 | not tested v4.2 / fair | C2 |
|---|---|---|---|---|---|---|---|
| seed0 | 59.04 | 60.22 | -2.0 % | 0 of 1 | **MISSED** | 0 / 0 | **MET** |
| seed1 | PENDING | | | | | | |
| seed2 | PENDING | | | | | | |

## C3 quality (reported, no bar)

| cell | judged | escapes | false rejects | sort correct | not tested | not sorted | operator | insertion 2 ms med/p90/max (>50) | unload 2 ms med/p90/max (>50) | tray 2 ms med/p90/max (>50) | utilisation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fair | 6/6 | 0 | 0 | 1.0 | 0 | 0 | 0 | 15.9/17.7/17.9 (0) | 10.4/18.0/21.9 (0) | 8.2/18.6/25.2 (0) | 0.2091 |
| v42_seed0 | 5/6 | 0 | 0 | 1.0 | 0 | 1 | 1 | 19.7/25.3/28.8 (0) | 4.9/13.7/14.3 (0) | 19.7/26.6/29.5 (0) | 0.246 |

Place hand-off in-hand belief error (truth minus belief, horizontal; a measurement only): places, median/p90/max mm, over 3 mm, and places in their place / places by error bin (every place; the trays' in brackets):

| cell | places | median/p90/max mm | over 3 mm | 0-1 mm | 1-2 mm | 2-3 mm | >3 mm |
|---|---|---|---|---|---|---|---|
| fair | 6 | 0.97/1.33/1.41 | 0 | 3/3 (3/3) | 3/3 (2/2) | 0/0 (0/0) | 0/0 (0/0) |
| v42_seed0 | 6 | 0.84/3.23/4.46 | 1 | 3/3 (3/3) | 2/2 (1/1) | 0/0 (0/0) | 0/1 (0/1) |

Robot time per job (total s over the shifts; median s per job):

| cell | pick | insertion | door | unload | present | place |
|---|---|---|---|---|---|---|
| fair | 38.9 (6.88) | 63.5 (12.4) | 71.0 (7.7) | 32.0 (5.95) | 22.2 (4.85) | 44.9 (7.97) |
| v42_seed0 | 39.1 (6.85) | 37.7 (7.7) | 40.0 (3.95) | 32.0 (5.95) | 22.2 (4.85) | 48.4 (5.95) |

Failures by stage: fair {}; v42_seed0 {'sort_pass_tray': 1}

## C4 what v4.2 adds (reported, no bar)

- seed0: PENDING
- seed1: PENDING
- seed2: PENDING

## C5 which skill moves the cell (leave one out; reported, no bar)

- seed0, pick: PENDING
- seed0, unload: PENDING
- seed0, present: PENDING
- seed0, place: PENDING
- seed1, pick: PENDING
- seed1, unload: PENDING
- seed1, present: PENDING
- seed1, place: PENDING
- seed2, pick: PENDING
- seed2, unload: PENDING
- seed2, present: PENDING
- seed2, place: PENDING
