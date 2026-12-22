# v4.2 cell report

## Integrity
- every check passed

## C1 throughput and C2 modules not tested (each training seed separately)

| seed | v4.2 judged/h | fair judged/h | change | shifts above | C1 | not tested v4.2 / fair | C2 |
|---|---|---|---|---|---|---|---|
| seed0 | 63.66 | 54.75 | +16.3 % | 5 of 6 | **MET** | 0 / 4 | **MET** |
| seed1 | 66.2 | 54.75 | +20.9 % | 6 of 6 | **MET** | 14 / 4 | **MISSED** |
| seed2 | 66.23 | 54.75 | +21.0 % | 6 of 6 | **MET** | 0 / 4 | **MET** |

Beside C2 (descriptive, no bar; v4.2 / fair): every "not tested" verdict, wherever the module ended; every readable module taken with no test result that was not judged (operator clears included).
- seed0: not-tested verdicts 0 / 4; never tested 11 / 4
- seed1: not-tested verdicts 14 / 4; never tested 14 / 4
- seed2: not-tested verdicts 0 / 4; never tested 11 / 4

## C3 quality (reported, no bar)

| cell | judged | escapes | false rejects | sort correct | not tested | not sorted | operator | insertion 2 ms med/p90/max (>50) | unload 2 ms med/p90/max (>50) | tray 2 ms med/p90/max (>50) | utilisation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fair | 176/180 | 0 | 6 | 0.9659 | 4 | 0 | 0 | 16.8/22.2/164.2 (1) | 10.4/28.5/35.6 (0) | 9.1/17.4/37.5 (0) | 0.2262 |
| loo_pick_seed0 | 168/180 | 0 | 7 | 0.9583 | 0 | 12 | 12 | 19.1/25.9/1134.1 (2) | 13.0/29.8/42.8 (0) | 22.9/32.2/42.3 (0) | 0.2624 |
| loo_pick_seed1 | 178/180 | 0 | 6 | 0.9663 | 2 | 0 | 0 | 17.3/21.8/30.7 (0) | 8.7/22.5/32.5 (0) | 21.6/26.2/39.5 (0) | 0.2939 |
| loo_pick_seed2 | 168/180 | 0 | 7 | 0.9583 | 2 | 10 | 10 | 18.0/28.1/1599.5 (15) | 9.6/27.2/349.6 (1) | 22.5/29.0/207.8 (1) | 0.2638 |
| loo_place_seed0 | 174/180 | 0 | 4 | 0.977 | 1 | 5 | 5 | 20.4/29.1/1125.6 (6) | 13.5/31.9/115.2 (1) | 9.7/16.3/35.6 (0) | 0.2797 |
| loo_place_seed1 | 175/180 | 0 | 7 | 0.96 | 3 | 2 | 2 | 20.8/35.4/54.8 (5) | 9.1/22.4/34.6 (0) | 9.6/16.5/24.6 (0) | 0.2898 |
| loo_place_seed2 | 166/180 | 0 | 7 | 0.9578 | 1 | 13 | 13 | 18.7/29.6/1863.5 (12) | 9.4/27.9/143.2 (4) | 9.4/16.7/76.1 (1) | 0.2601 |
| v41style_seed0 | 175/180 | 0 | 6 | 0.9657 | 0 | 5 | 5 | 19.2/25.9/1053.6 (1) | 13.1/30.1/37.0 (0) | 9.8/21.9/42.3 (0) | 0.2451 |
| v41style_seed1 | 176/180 | 0 | 7 | 0.9602 | 3 | 1 | 1 | 18.3/22.9/27.0 (0) | 9.4/23.2/33.6 (0) | 9.9/16.8/27.6 (0) | 0.282 |
| v41style_seed2 | 172/180 | 0 | 7 | 0.9593 | 0 | 8 | 8 | 17.8/25.0/1726.7 (10) | 10.1/29.5/420.0 (2) | 9.4/15.9/31.3 (0) | 0.2596 |
| v42_seed0 | 165/180 | 0 | 6 | 0.9636 | 0 | 15 | 15 | 20.4/37.4/1287.5 (12) | 13.1/31.3/77.3 (1) | 23.3/30.1/56.1 (1) | 0.2737 |
| v42_seed1 | 164/180 | 0 | 7 | 0.9573 | 14 | 2 | 2 | 20.0/51.4/57.3 (26) | 8.9/21.7/34.6 (0) | 21.5/26.7/53.7 (1) | 0.2783 |
| v42_seed2 | 169/180 | 0 | 6 | 0.9645 | 0 | 11 | 11 | 19.0/26.8/1815.0 (12) | 9.8/28.9/69.4 (1) | 24.2/29.8/50.5 (1) | 0.2738 |

Place hand-off in-hand belief error (truth minus belief, horizontal; a measurement only): places, median/p90/max mm, over 3 mm, and places in their place / places by error bin (every place; the trays' in brackets):

| cell | places | median/p90/max mm | over 3 mm | 0-1 mm | 1-2 mm | 2-3 mm | >3 mm |
|---|---|---|---|---|---|---|---|
| fair | 180 | 0.57/1.39/2.42 | 0 | 132/132 (121/121) | 46/46 (41/41) | 2/2 (2/2) | 0/0 (0/0) |
| loo_pick_seed0 | 176 | 0.62/1.94/6.82 | 14 | 125/125 (112/112) | 35/35 (32/32) | 2/2 (2/2) | 6/14 (5/13) |
| loo_pick_seed1 | 180 | 0.48/1.25/2.16 | 0 | 144/144 (132/132) | 35/35 (32/32) | 1/1 (1/1) | 0/0 (0/0) |
| loo_pick_seed2 | 170 | 0.56/1.27/5.62 | 1 | 137/137 (126/126) | 29/29 (27/27) | 3/3 (3/3) | 1/1 (0/0) |
| loo_place_seed0 | 175 | 0.51/1.24/5.62 | 4 | 143/143 (132/132) | 27/27 (27/27) | 1/1 (1/1) | 4/4 (2/2) |
| loo_place_seed1 | 178 | 0.53/1.26/3.89 | 1 | 140/140 (127/127) | 35/35 (33/33) | 2/2 (2/2) | 1/1 (1/1) |
| loo_place_seed2 | 168 | 0.53/1.27/11.58 | 2 | 135/136 (122/123) | 29/29 (28/28) | 1/1 (1/1) | 2/2 (0/0) |
| v41style_seed0 | 175 | 0.55/3.06/7.36 | 18 | 128/128 (116/116) | 26/26 (24/24) | 3/3 (2/2) | 18/18 (18/18) |
| v41style_seed1 | 179 | 0.56/1.39/2.64 | 0 | 134/134 (120/120) | 43/43 (40/40) | 2/2 (2/2) | 0/0 (0/0) |
| v41style_seed2 | 172 | 0.5/1.37/3.49 | 1 | 140/140 (127/127) | 27/27 (24/24) | 4/4 (4/4) | 1/1 (1/1) |
| v42_seed0 | 169 | 0.62/1.55/7.29 | 13 | 130/130 (120/120) | 23/23 (22/22) | 3/3 (2/2) | 9/13 (5/9) |
| v42_seed1 | 178 | 0.52/1.39/2.71 | 0 | 137/137 (126/126) | 37/37 (33/33) | 4/4 (4/4) | 0/0 (0/0) |
| v42_seed2 | 169 | 0.53/1.27/12.67 | 2 | 127/127 (119/119) | 38/38 (35/35) | 2/2 (1/1) | 2/2 (0/0) |

Robot time per job (total s over the shifts; median s per job):

| cell | pick | insertion | door | unload | present | place |
|---|---|---|---|---|---|---|
| fair | 1228.0 (6.8) | 2551.9 (11.55) | 1880.8 (9.15) | 1076.4 (5.5) | 837.9 (4.85) | 1427.3 (7.95) |
| loo_pick_seed0 | 1227.0 (6.8) | 1380.4 (7.0) | 1274.8 (3.95) | 1073.5 (5.5) | 799.9 (4.85) | 1260.8 (6.5) |
| loo_pick_seed1 | 1228.3 (6.8) | 1342.3 (7.25) | 1041.9 (3.95) | 1157.4 (5.8) | 770.6 (4.85) | 1133.0 (6.35) |
| loo_pick_seed2 | 1228.9 (6.9) | 1722.4 (6.45) | 998.6 (3.95) | 1112.0 (5.5) | 799.1 (4.85) | 1082.8 (6.35) |
| loo_place_seed0 | 834.6 (4.65) | 1496.2 (7.05) | 1173.6 (4.75) | 1062.4 (5.53) | 826.2 (4.85) | 1368.2 (7.95) |
| loo_place_seed1 | 963.3 (4.9) | 1383.4 (7.35) | 1055.5 (3.95) | 1181.9 (5.8) | 764.8 (4.85) | 1389.2 (7.95) |
| loo_place_seed2 | 966.8 (5.1) | 1759.6 (6.4) | 986.2 (4.0) | 1121.5 (5.5) | 789.4 (4.85) | 1300.8 (7.95) |
| v41style_seed0 | 1229.6 (6.9) | 1325.3 (7.0) | 1290.6 (1.5) | 1053.8 (5.45) | 796.1 (4.85) | 1411.7 (7.95) |
| v41style_seed1 | 1229.1 (6.9) | 1336.8 (7.1) | 1119.5 (3.95) | 1136.8 (5.75) | 769.9 (4.85) | 1389.7 (7.95) |
| v41style_seed2 | 1228.9 (6.9) | 1741.5 (6.45) | 1043.9 (4.0) | 1115.8 (5.5) | 818.5 (4.85) | 1338.0 (7.95) |
| v42_seed0 | 836.0 (4.65) | 1536.7 (7.0) | 1281.2 (4.5) | 1083.3 (5.5) | 787.0 (4.85) | 1209.6 (6.45) |
| v42_seed1 | 962.4 (4.85) | 1387.0 (7.07) | 1026.3 (4.0) | 1228.0 (5.4) | 718.4 (4.85) | 1157.4 (6.4) |
| v42_seed2 | 967.1 (5.1) | 1668.3 (6.43) | 973.8 (4.0) | 1109.5 (5.65) | 804.0 (4.85) | 1099.1 (6.4) |

Failures by stage: fair {'insert': 14}; loo_pick_seed0 {'door_open': 4, 'sort_pass_tray': 8, 'insert': 3}; loo_pick_seed1 {'not_running': 2, 'insert': 1}; loo_pick_seed2 {'insert': 19, 'unload': 3}; loo_place_seed0 {'insert': 9, 'unload': 2, 'door_open': 1}; loo_place_seed1 {'insert': 6, 'pick': 2, 'not_running': 2}; loo_place_seed2 {'insert': 21, 'unload': 6, 'sort_rework_tray': 1, 'pick': 2}; v41style_seed0 {'door_open': 7, 'insert': 1}; v41style_seed1 {'door_open': 1, 'not_running': 3, 'insert': 1}; v41style_seed2 {'insert': 19, 'unload': 4}; v42_seed0 {'insert': 12, 'door_open': 3, 'sort_pass_tray': 4, 'unload': 3}; v42_seed1 {'insert': 26, 'pick': 2, 'not_running': 4}; v42_seed2 {'insert': 17, 'unload': 3, 'pick': 2}

Not tested by reason: fair {'not_seated': 4}; loo_pick_seed0 {}; loo_pick_seed1 {'not_running': 2}; loo_pick_seed2 {'not_seated': 2}; loo_place_seed0 {'not_seated': 1}; loo_place_seed1 {'not_seated': 1, 'not_running': 2}; loo_place_seed2 {'not_seated': 1}; v41style_seed0 {}; v41style_seed1 {'not_running': 3}; v41style_seed2 {}; v42_seed0 {}; v42_seed1 {'not_seated': 10, 'not_running': 4}; v42_seed2 {}

Operator visits by reason (the clears; a tray swap is routine): fair {'tray swap': 18}; loo_pick_seed0 {'tray swap': 17, 'door would not open': 2, 'fallen at the pass_tray': 8, 'fell out of the nest': 1, 'jammed in the nest': 1}; loo_pick_seed1 {'tray swap': 18}; loo_pick_seed2 {'tray swap': 17, 'jammed in the nest': 10}; loo_place_seed0 {'tray swap': 18, 'jammed in the nest': 4, 'door would not open': 1}; loo_place_seed1 {'tray swap': 18, 'pick failed': 2}; loo_place_seed2 {'jammed in the nest': 12, 'tray swap': 17, 'fallen at the rework_tray': 1}; v41style_seed0 {'door would not open': 4, 'tray swap': 18, 'jammed in the nest': 1}; v41style_seed1 {'tray swap': 18, 'door would not open': 1}; v41style_seed2 {'tray swap': 18, 'jammed in the nest': 8}; v42_seed0 {'tray swap': 16, 'jammed in the nest': 7, 'door would not open': 3, 'fallen at the pass_tray': 4, 'fell out of the nest': 1}; v42_seed1 {'tray swap': 17, 'pick failed': 2}; v42_seed2 {'jammed in the nest': 11, 'tray swap': 18}

Pick failures by the tester the module was picked for (descriptive): first tries missed / lost after the second try / second tries recovered, pooled; per shift (seed: missed/lost) after it:

| cell | TA | TB | TC | unreadable | total | per shift |
|---|---|---|---|---|---|---|
| fair | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| loo_pick_seed0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| loo_pick_seed1 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| loo_pick_seed2 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| loo_place_seed0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| loo_place_seed1 | 0/0/0 | 0/0/0 | 0/0/0 | 2/2/0 | 2/2/0 | 2002: unreadable 1/1, 2003: unreadable 1/1 |
| loo_place_seed2 | 0/0/0 | 0/0/0 | 0/0/0 | 2/0/2 | 2/0/2 | 2002: unreadable 1/0, 2003: unreadable 1/0 |
| v41style_seed0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| v41style_seed1 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| v41style_seed2 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| v42_seed0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | none |
| v42_seed1 | 0/0/0 | 0/0/0 | 0/0/0 | 2/2/0 | 2/2/0 | 2002: unreadable 1/1, 2003: unreadable 1/1 |
| v42_seed2 | 0/0/0 | 0/0/0 | 0/0/0 | 2/0/2 | 2/0/2 | 2002: unreadable 1/0, 2003: unreadable 1/0 |

Picks of modules the scanner could not read (picked for the FAIL bin; descriptive): picked, held, failed (lost), first tries missed; per shift (seed: picked/held/failed):

| cell | picked | held | failed | first tries missed | per shift |
|---|---|---|---|---|---|
| fair | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| loo_pick_seed0 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| loo_pick_seed1 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| loo_pick_seed2 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| loo_place_seed0 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| loo_place_seed1 | 2 | 0 | 2 | 2 | 2001: 0/0/0, 2002: 1/0/1, 2003: 1/0/1, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| loo_place_seed2 | 2 | 2 | 0 | 2 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| v41style_seed0 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| v41style_seed1 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| v41style_seed2 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| v42_seed0 | 2 | 2 | 0 | 0 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| v42_seed1 | 2 | 0 | 2 | 2 | 2001: 0/0/0, 2002: 1/0/1, 2003: 1/0/1, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |
| v42_seed2 | 2 | 2 | 0 | 2 | 2001: 0/0/0, 2002: 1/1/0, 2003: 1/1/0, 2004: 0/0/0, 2005: 0/0/0, 2006: 0/0/0 |

Places into the FAIL bin by the modules already in it (descriptive; the bin is emptied at 4): successes/places, landed, mean s (the slot's set-down included), pooled; a success is the place's own (a learned place's skill, not set down by the slot after it); the fill is the controller's count at each place (recorded) or replayed from the places:

| cell | place | fill | 0 in the bin | 1 in the bin | 2 in the bin | 3 in the bin |
|---|---|---|---|---|---|---|
| fair | scripted | recorded | 6/6, 6 landed, 4.42 s | 5/5, 5 landed, 3.88 s | 3/3, 3 landed, 4.42 s | 2/2, 2 landed, 5.53 s |
| loo_pick_seed0 | learned | recorded | 5/6, 6 landed, 7.14 s | 5/5, 5 landed, 3.83 s | 4/4, 4 landed, 4.45 s | 2/2, 2 landed, 7.22 s |
| loo_pick_seed1 | learned | recorded | 6/6, 6 landed, 4.7 s | 5/5, 5 landed, 4.51 s | 2/2, 2 landed, 4.7 s | 2/2, 2 landed, 4.17 s |
| loo_pick_seed2 | learned | recorded | 6/6, 6 landed, 4.71 s | 4/4, 4 landed, 4.64 s | 3/3, 3 landed, 5.22 s | 1/1, 1 landed, 10.4 s |
| loo_place_seed0 | scripted | recorded | 5/5, 5 landed, 4.41 s | 5/5, 5 landed, 3.86 s | 2/2, 2 landed, 4.42 s | 1/1, 1 landed, 5.5 s |
| loo_place_seed1 | scripted | recorded | 6/6, 6 landed, 4.36 s | 5/5, 5 landed, 4.38 s | 3/3, 3 landed, 4.35 s | 1/1, 1 landed, 5.55 s |
| loo_place_seed2 | scripted | recorded | 6/6, 6 landed, 4.17 s | 5/5, 5 landed, 4.15 s | 3/3, 3 landed, 4.37 s | 2/2, 2 landed, 5.0 s |
| v41style_seed0 | scripted | recorded | 6/6, 6 landed, 4.4 s | 5/5, 5 landed, 3.91 s | 3/3, 3 landed, 4.37 s | 1/1, 1 landed, 5.55 s |
| v41style_seed1 | scripted | recorded | 6/6, 6 landed, 4.39 s | 5/5, 5 landed, 3.88 s | 4/4, 4 landed, 4.4 s | 2/2, 2 landed, 5.58 s |
| v41style_seed2 | scripted | recorded | 6/6, 6 landed, 4.17 s | 5/5, 5 landed, 4.18 s | 3/3, 3 landed, 4.45 s | 2/2, 2 landed, 5.53 s |
| v42_seed0 | learned | recorded | 4/6, 6 landed, 9.7 s | 5/5, 5 landed, 3.85 s | 4/4, 4 landed, 4.55 s | 1/1, 1 landed, 15.45 s |
| v42_seed1 | learned | recorded | 6/6, 6 landed, 4.72 s | 5/5, 5 landed, 4.71 s | 3/3, 3 landed, 4.7 s | 1/1, 1 landed, 4.05 s |
| v42_seed2 | learned | recorded | 6/6, 6 landed, 5.35 s | 4/4, 4 landed, 8.07 s | 2/2, 2 landed, 8.2 s | 2/2, 2 landed, 7.95 s |

## C4 what v4.2 adds (reported, no bar)

Paired per-shift differences (judged/h): mean [95 % t-interval]; within the shifts' noise when the interval contains 0 (C4 (b), descriptive).

- seed0: v4.1-style 56.4 judged/h, 0 not tested; v4.2 minus v4.1-style 7.26 /h (paired mean 5.58 [-9.79, 20.95], within the shifts' noise); robot time saved per judged module {'pick': 1.96, 'place': 0.74, 'total': 2.7} s; v4.1-style minus fair 1.65 /h (paired mean 3.32 [-7.71, 14.35], within the shifts' noise)
- seed1: v4.1-style 67.75 judged/h, 3 not tested; v4.2 minus v4.1-style -1.55 /h (paired mean -1.53 [-8.46, 5.4], within the shifts' noise); robot time saved per judged module {'pick': 1.11, 'place': 0.84, 'total': 1.95} s; v4.1-style minus fair 13.0 /h (paired mean 12.95 [7.45, 18.45], outside the shifts' noise)
- seed2: v4.1-style 62.89 judged/h, 0 not tested; v4.2 minus v4.1-style 3.34 /h (paired mean 3.42 [-3.85, 10.68], within the shifts' noise); robot time saved per judged module {'pick': 1.42, 'place': 1.28, 'total': 2.7} s; v4.1-style minus fair 8.14 /h (paired mean 8.15 [3.39, 12.91], outside the shifts' noise)

## C5 which skill moves the cell (leave one out; reported, no bar)

- seed0, pick scripted: 59.12 judged/h, 0 not tested; the learned pick adds 4.54 /h (paired mean 3.85 [-3.98, 11.68], within the shifts' noise); its job 6.8 s median scripted, 4.65 s learned
- seed0, place scripted: 67.43 judged/h, 1 not tested; the learned place adds -3.77 /h (paired mean -3.7 [-11.82, 4.42], within the shifts' noise); its job 7.95 s median scripted, 6.45 s learned
- seed1, pick scripted: 71.08 judged/h, 2 not tested; the learned pick adds -4.88 /h (paired mean -4.82 [-8.95, -0.68], outside the shifts' noise); its job 6.8 s median scripted, 4.85 s learned
- seed1, place scripted: 69.36 judged/h, 3 not tested; the learned place adds -3.16 /h (paired mean -3.12 [-7.33, 1.09], within the shifts' noise); its job 7.95 s median scripted, 6.4 s learned
- seed2, pick scripted: 63.8 judged/h, 2 not tested; the learned pick adds 2.43 /h (paired mean 2.42 [-6.26, 11.09], within the shifts' noise); its job 6.9 s median scripted, 5.1 s learned
- seed2, place scripted: 62.84 judged/h, 1 not tested; the learned place adds 3.39 /h (paired mean 3.28 [-3.37, 9.93], within the shifts' noise); its job 7.95 s median scripted, 6.4 s learned

- the learned pick: adds {'seed0': 4.54, 'seed1': -4.88, 'seed2': 2.43} /h (mean 0.7), intervals {'seed0': [-3.98, 11.68], 'seed1': [-8.95, -0.68], 'seed2': [-6.26, 11.09]}: not shown
- the learned place: adds {'seed0': -3.77, 'seed1': -3.16, 'seed2': 3.39} /h (mean -1.18), intervals {'seed0': [-11.82, 4.42], 'seed1': [-7.33, 1.09], 'seed2': [-3.37, 9.93]}: not shown
- **C5: not shown on 6 shifts** (a skill moves the cell only if what it adds is positive on every training seed with each interval excluding 0)
