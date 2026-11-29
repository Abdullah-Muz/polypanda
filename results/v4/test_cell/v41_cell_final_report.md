# v4.1 Part III: the final cell shifts, scored

Results: `results/v4/test_cell/v41_cell_final`

Cells present: scripted, learned_seed0, learned_seed1, learned_seed2, straight_down

Cells MISSING: none

## Integrity checks

All checks passed: one commit, clean tree, final-shift flag, seeds 1001-1006, 30 modules per shift, the same shifts, truths and testers in every cell, the expected actors, and the locked policies' hashes.
- note: MUJOCO_GL is not recorded in the results (scripted, learned_seed0, learned_seed1, learned_seed2, straight_down): scripts/final_cell_v41.sh exports MUJOCO_GL=egl and its launcher log records it; check that log

Commits: scripted `07aec4ffac`, learned_seed0 `07aec4ffac`, learned_seed1 `07aec4ffac`, learned_seed2 `07aec4ffac`, straight_down `07aec4ffac`

## Definitions

- **Judged** module: sorted by the robot to the PASS tray or the FAIL bin. REWORK (not tested) and operator-cleared (not sorted) modules are not judged.
- **Pooled rate**: total judged modules over the shifts / total shift time over the same shifts x 3600 (judged per hour); not the mean of the per-shift rates. It is how run_test_cell.py computes its "all" modules_per_hour (checked above for each file).
- **C1** for each learned seed separately: MET if its pooled rate is higher than the scripted cell's on the same shifts (a tie is MISSED).
- **C2** for each learned seed separately: MET if its modules not tested (REWORK tray), summed over the shifts, are no more than the scripted cell's.

## C1: throughput (judged modules per hour)

| cell | judged | shift time (h) | pooled /h | shift 1001 | shift 1002 | shift 1003 | shift 1004 | shift 1005 | shift 1006 |
|---|---|---|---|---|---|---|---|---|---|
| scripted (feel_v2 + search) | 175 | 3.67 | **47.7** | 51.3 | 45.2 | 46.4 | 50.1 | 44.4 | 49.0 |
| learned seed 0 | 174 | 3.14 | **55.4** | 59.7 | 60.7 | 59.3 | 39.9 | 58.5 | 61.2 |
| learned seed 1 | 180 | 2.98 | **60.4** | 60.2 | 60.5 | 60.5 | 60.8 | 60.4 | 60.2 |
| learned seed 2 | 176 | 2.93 | **60.0** | 57.5 | 62.2 | 62.1 | 57.9 | 61.6 | 59.0 |
| straight-down (feel_v2 + straight-down) | 136 | 3.24 | **42.0** | 38.3 | 46.8 | 38.2 | 40.8 | 44.1 | 44.1 |

- **C1, learned seed 0: MET**: pooled 55.42 vs scripted 47.67 judged/h (174 in 11303.1 s vs 175 in 13215.7 s, shifts [1001, 1002, 1003, 1004, 1005, 1006])
- **C1, learned seed 1: MET**: pooled 60.43 vs scripted 47.67 judged/h (180 in 10723.8 s vs 175 in 13215.7 s, shifts [1001, 1002, 1003, 1004, 1005, 1006])
- **C1, learned seed 2: MET**: pooled 60.05 vs scripted 47.67 judged/h (176 in 10551.9 s vs 175 in 13215.7 s, shifts [1001, 1002, 1003, 1004, 1005, 1006])

Paired view, per shift (descriptive, NOT part of the bar):

- learned seed 0: higher than scripted on 5 of 6 shifts (lower 1, equal 0)
- learned seed 1: higher than scripted on 6 of 6 shifts (lower 0, equal 0)
- learned seed 2: higher than scripted on 6 of 6 shifts (lower 0, equal 0)

## C2: modules not tested (REWORK tray)

| cell | not tested | by reason |
|---|---|---|
| scripted (feel_v2 + search) | 4 | not_seated 4 |
| learned seed 0 | 0 | none |
| learned seed 1 | 0 | none |
| learned seed 2 | 1 | not_seated 1 |
| straight-down (feel_v2 + straight-down) | 31 | not_seated 31 |

- **C2, learned seed 0: MET**: 0 vs scripted 4 (shifts [1001, 1002, 1003, 1004, 1005, 1006])
- **C2, learned seed 1: MET**: 0 vs scripted 4 (shifts [1001, 1002, 1003, 1004, 1005, 1006])
- **C2, learned seed 2: MET**: 1 vs scripted 4 (shifts [1001, 1002, 1003, 1004, 1005, 1006])

## C3: quality (reported, no bar), pooled over each cell's shifts

| item | scripted | seed 0 | seed 1 | seed 2 | straight-down |
|---|---|---|---|---|---|
| judged / modules | 175 / 180 | 174 / 180 | 180 / 180 | 176 / 180 | 136 / 180 |
| escapes (bad in PASS) | 0 | 0 | 0 | 0 | 0 |
| false rejects (good in FAIL) | 8 (vision 8) | 6 (vision 6) | 8 (vision 8) | 7 (vision 7) | 4 (vision 4) |
| sort correct (of judged) | 167/175 (95.4 %) | 168/174 (96.6 %) | 172/180 (95.6 %) | 169/176 (96.0 %) | 132/136 (97.1 %) |
| not sorted (operator cleared) | 1 | 6 | 0 | 3 | 13 |
| operator interventions | 1 | 2 | 0 | 3 | 13 |
| first-try seat rate | 167/178 (93.8 %) | 177/178 (99.4 %) | 178/178 (100.0 %) | 175/178 (98.3 %) | 117/178 (65.7 %) |
| median first-try seat time | 11.75 s | 7.00 s | 6.75 s | 6.70 s | 7.10 s |
| nest force median / max (cell) | 7.3 / 154.4 N | 10.6 / 25.9 N | 9.0 / 16.8 N | 10.4 / 22.1 N | 27.2 / 314.3 N |
| nest force median / max (learned skill's own) | - | 18.3 / 35.9 N | 15.0 / 33.2 N | 15.1 / 44.0 N | - |
| failures by stage | insert 16 | door_open 5, insert 1, not_running 1, sort_fail_bin 1 | none | insert 4, sort_fail_bin 1 | insert 89 |
| tester utilization (mean) | 19.7 % | 23.4 % | 24.9 % | 24.9 % | 17.3 % |
| tester utilization per tester | TA 20.4 %, TB 19.1 %, TC 19.4 % | TA 14.3 %, TB 24.3 %, TC 31.5 % | TA 25.2 %, TB 25.2 %, TC 24.4 % | TA 25.6 %, TB 25.2 %, TC 23.9 % | TA 17.8 %, TB 17.8 %, TC 16.2 % |
| door moves failed | 0 / 307 | 10 / 320 | 0 / 316 | 0 / 312 | 0 / 245 |
| slams (hits) / moves with a slam | 0 / 0 | 0 / 0 | 13 / 13 | 1 / 1 | 0 / 0 |
| hand-overs outside trained range | 0 / 244 | 0 / 213 | 0 / 252 | 0 / 250 | 0 / 196 |

### Door peak force per move kind: median / max (n moves)

The scripted and straight-down cells both run the feel_v2 door.

| move | scripted (feel_v2) | seed 0 | seed 1 | seed 2 | straight-down (feel_v2) |
|---|---|---|---|---|---|
| lid/open | 13.1 / 19.2 N (n=66) | 65.2 / 308.1 N (n=46) | 45.8 / 73.5 N (n=66) | 15.8 / 40.5 N (n=66) | 13.5 / 19.3 N (n=52) |
| lid/close | 14.9 / 20.3 N (n=60) | 26.1 / 145.2 N (n=36) | 75.7 / 102.5 N (n=60) | 21.8 / 112.3 N (n=60) | 13.9 / 20.3 N (n=46) |
| drawer/open | 15.3 / 94.6 N (n=62) | 16.9 / 113.6 N (n=69) | 120.0 / 155.4 N (n=66) | 45.8 / 109.0 N (n=65) | 17.6 / 27.0 N (n=52) |
| drawer/close | 2.8 / 3.8 N (n=56) | 86.1 / 226.6 N (n=62) | 9.9 / 12.1 N (n=60) | 10.6 / 13.5 N (n=59) | 2.5 / 3.8 N (n=46) |

### Robot time: share of the shift by activity

| activity | scripted | seed 0 | seed 1 | seed 2 | straight-down |
|---|---|---|---|---|---|
| close | 8.1 % | 4.7 % | 6.2 % | 5.4 % | 7.2 % |
| drive | 10.1 % | 10.9 % | 12.4 % | 12.6 % | 12.2 % |
| fetch | 18.4 % | 21.4 % | 22.6 % | 23.1 % | 21.1 % |
| insert | 21.5 % | 11.5 % | 11.8 % | 13.1 % | 14.8 % |
| open | 8.3 % | 5.5 % | 6.5 % | 4.8 % | 7.7 % |
| rework | 0.4 % | 0.0 % | 0.0 % | 0.1 % | 3.5 % |
| sort | 13.4 % | 15.7 % | 17.0 % | 17.0 % | 11.7 % |
| unjam | 0.7 % | 0.1 % | 0.0 % | 0.2 % | 3.6 % |
| unload | 10.1 % | 11.9 % | 12.9 % | 12.9 % | 8.9 % |
| vision | 8.3 % | 9.6 % | 10.5 % | 10.5 % | 7.3 % |
| wait | 0.1 % | 8.2 % | 0.0 % | 0.0 % | 0.0 % |
| (all activities) | 99.5 % | 99.7 % | 99.8 % | 99.6 % | 97.9 % |

### Details

- **scripted (feel_v2 + search)**: escapes: none. False rejects: shift 1001 M1001-0014 (vision); shift 1001 M1001-0015 (vision); shift 1002 M1002-0006 (vision); shift 1002 M1002-0025 (vision); shift 1003 M1003-0005 (vision); shift 1003 M1003-0024 (vision); shift 1004 M1004-0018 (vision); shift 1005 M1005-0013 (vision). Operator visits: jammed in the nest 1, tray swap 17. Door moves failed by kind: drawer/close 0, drawer/open 0, lid/close 0, lid/open 0, pneumatic/close 0, pneumatic/open 0. Hand-overs outside: none.
- **learned seed 0**: escapes: none. False rejects: shift 1001 M1001-0014 (vision); shift 1002 M1002-0006 (vision); shift 1002 M1002-0025 (vision); shift 1003 M1003-0005 (vision); shift 1003 M1003-0024 (vision); shift 1005 M1005-0013 (vision). Operator visits: fallen at the fail_bin 1, jammed in the nest 1, tray swap 17. Door moves failed by kind: drawer/close 0, drawer/open 2, lid/close 0, lid/open 8, pneumatic/close 0, pneumatic/open 0. Hand-overs outside: none.
- **learned seed 1**: escapes: none. False rejects: shift 1001 M1001-0014 (vision); shift 1001 M1001-0015 (vision); shift 1002 M1002-0006 (vision); shift 1002 M1002-0025 (vision); shift 1003 M1003-0005 (vision); shift 1003 M1003-0024 (vision); shift 1004 M1004-0018 (vision); shift 1005 M1005-0013 (vision). Operator visits: tray swap 18. Door moves failed by kind: drawer/close 0, drawer/open 0, lid/close 0, lid/open 0, pneumatic/close 0, pneumatic/open 0. Hand-overs outside: none.
- **learned seed 2**: escapes: none. False rejects: shift 1001 M1001-0014 (vision); shift 1001 M1001-0015 (vision); shift 1002 M1002-0006 (vision); shift 1002 M1002-0025 (vision); shift 1003 M1003-0005 (vision); shift 1003 M1003-0024 (vision); shift 1005 M1005-0013 (vision). Operator visits: fallen at the fail_bin 1, jammed in the nest 2, tray swap 18. Door moves failed by kind: drawer/close 0, drawer/open 0, lid/close 0, lid/open 0, pneumatic/close 0, pneumatic/open 0. Hand-overs outside: none.
- **straight-down (feel_v2 + straight-down)**: escapes: none. False rejects: shift 1001 M1001-0015 (vision); shift 1002 M1002-0006 (vision); shift 1003 M1003-0005 (vision); shift 1004 M1004-0018 (vision). Operator visits: fell out of the nest 9, jammed in the nest 4, rework collected 5, tray swap 12. Door moves failed by kind: drawer/close 0, drawer/open 0, lid/close 0, lid/open 0, pneumatic/close 0, pneumatic/open 0. Hand-overs outside: none.
