**fair_n6_seeds4.json** against fair_n6_seeds4.json: the same modules yes, events yes, doors yes, activities yes, timeline yes, kpis yes; wall 167.5 -> 146.1 s, peak memory 1061.9 -> 1093.6 MB

| module | job | actor | before (N) | after, 2 ms (N) | after, 50 ms (N) |
|---|---|---|---|---|---|
| 0 | insert TC | search | 7.7 | 15.9 | 7.7 |
| 0 | place pass_tray 0 | script | 5.4 | 5.4 | - |
| 1 | insert TB | search | 9.7 | 17.9 | 9.7 |
| 1 | place pass_tray 1 | script | 8.6 | 8.6 | - |
| 2 | insert TA | search | 10.8 | 17.4 | 10.8 |
| 2 | place pass_tray 3 | script | 7.0 | 7.0 | - |
| 3 | insert TC | search | 3.3 | 11.7 | 3.3 |
| 3 | place pass_tray 2 | script | 25.2 | 25.2 | - |
| 4 | insert TB | search | 10.6 | 13.3 | 10.6 |
| 4 | place pass_tray 4 | script | 8.2 | 8.2 | - |

**v42_seed0_n6_seeds4.json** against v42_seed0_n6_seeds4.json: the same modules yes, events yes, doors yes, activities yes, timeline yes, kpis yes; wall 136.9 -> 135.3 s, peak memory 1313.0 -> 1283.0 MB

| module | job | actor | before (N) | after, 2 ms (N) | after, 50 ms (N) |
|---|---|---|---|---|---|
| 0 | insert TC | run:runs/insertion_ppo_r2_seed0@final | 8.7 | 16.4 | 8.7 |
| 0 | place pass_tray 0 | run:runs/cell_place_r2_seed0@final | 22.19 | 22.2 | - |
| 1 | insert TB | run:runs/insertion_ppo_r2_seed0@final | 14.3 | 16.5 | 14.3 |
| 1 | place pass_tray 1 | run:runs/cell_place_r2_seed0@final | 17.3 | 17.3 | - |
| 2 | insert TA | run:runs/insertion_ppo_r2_seed0@final | 13.8 | 28.8 | 13.8 |
| 2 | place pass_tray 3 | run:runs/cell_place_r2_seed0@final | 19.67 | 19.7 | - |
| 3 | insert TC | run:runs/insertion_ppo_r2_seed0@final | 11.1 | 20.1 | 11.1 |
| 3 | place pass_tray 2 | run:runs/cell_place_r2_seed0@final | 17.38 | 17.4 | - |
| 4 | insert TB | run:runs/insertion_ppo_r2_seed0@final | 13.5 | 19.7 | 13.5 |
| 4 | place pass_tray 4 | run:runs/cell_place_r2_seed0@final | 29.45 | 65.6 | - |

