# v4.3 round 2b: the development readings and the gate (a reading, not a result)

*Noted 2026-12-24: these are development readings. On the final set, S-45 missed again for all three seeds, and S-v43 tied only for seeds 0 and 2: seed 1 missed ([results.md](results.md#v43-a-learned-scheduler-for-the-test-cell)). Nothing below is changed.*

*Read on 2026-12-23, after all three seeds finished. Round 2b was chosen after round 1's readings ([v4_3_plan.md](v4_3_plan.md) section 13, "round 2 replaced"). No seed was restarted. The final and stretch sets have not been opened.*

Readings: `dev_cell_scheduler_r2b_seed<S>.json` (the training logs), judged on the averaged policy

| seed | scenario | verdict (hybrid, binding) | pooled mean vs bar [95 %] | pooled S2 | pooled S3 | cells failing S1 or S3 |
|---|---|---|---|---|---|---|
| 0 | S-45 | **miss** | -0.47 % [-0.52, -0.41] | no | yes | fair, v42_seed2, v41style_seed0, v41style_seed2 |
| 0 | S-v43 (5 %) | **tie** | -0.16 % [-0.20, -0.13] | no | yes | none |
| 1 | S-45 | **miss** | -0.33 % [-0.38, -0.28] | no | yes | fair, v42_seed0, v42_seed2, v41style_seed0, v41style_seed2 |
| 1 | S-v43 (5 %) | **tie** | -0.16 % [-0.20, -0.13] | no | yes | none |
| 2 | S-45 | **miss** | -0.33 % [-0.38, -0.27] | no | yes | fair, v42_seed1, v42_seed2, v41style_seed0, v41style_seed2 |
| 2 | S-v43 (5 %) | **tie** | -0.12 % [-0.16, -0.09] | no | yes | none |

## Every cell against its bar

| seed | scenario | cell | bar | mean vs bar [95 %] | worse / differing | S1 | S3 | vs svf-imm | why it fails |
|---|---|---|---|---|---|---|---|---|---|
| 0 | S-45 | fair | svf-imm-noA | -1.74 % [-1.79, -1.69] | 991/1000 (limit 582) | FAIL | ok | +0.85 % | interval below -0.5 %; worse on 991 of 1000 (limit 582) |
| 0 | S-45 | v42_seed0 | svf-imm-noB | -0.20 % [-0.35, -0.05] | 557/1000 (limit 582) | ok | ok | +0.72 % | - |
| 0 | S-45 | v42_seed1 | svf-imm-noA | -0.15 % [-0.41, +0.11] | 550/1000 (limit 582) | ok | ok | +0.04 % | - |
| 0 | S-45 | v42_seed2 | svf-imm-noB | -0.34 % [-0.47, -0.21] | 607/1000 (limit 582) | FAIL | ok | +0.11 % | worse on 607 of 1000 (limit 582) |
| 0 | S-45 | v41style_seed0 | svf-imm-noA | -0.03 % [-0.20, +0.13] | 581/999 (limit 581) | FAIL | ok | +0.04 % | worse on 581 of 999 (limit 581) |
| 0 | S-45 | v41style_seed1 | svf-imm | +0.00 % [+0.00, +0.00] | 0/0 (limit None) | ok | ok | +0.00 % | - |
| 0 | S-45 | v41style_seed2 | svf-imm-noB | -0.83 % [-0.88, -0.78] | 858/1000 (limit 582) | FAIL | ok | +0.54 % | interval below -0.5 %; worse on 858 of 1000 (limit 582) |
| 0 | S-v43 (5 %) | fair | svf-imm | -0.13 % [-0.20, -0.05] | 510/931 (limit 543) | ok | ok | -0.13 % | - |
| 0 | S-v43 (5 %) | v42_seed0 | svf-imm | -0.10 % [-0.20, -0.01] | 473/879 (limit 513) | ok | ok | -0.10 % | - |
| 0 | S-v43 (5 %) | v42_seed1 | svf-imm | -0.29 % [-0.40, -0.18] | 549/954 (limit 556) | ok | ok | -0.29 % | - |
| 0 | S-v43 (5 %) | v42_seed2 | svf-imm | -0.06 % [-0.15, +0.02] | 431/884 (limit 516) | ok | ok | -0.06 % | - |
| 0 | S-v43 (5 %) | v41style_seed0 | svf-imm | -0.16 % [-0.27, -0.06] | 521/965 (limit 562) | ok | ok | -0.16 % | - |
| 0 | S-v43 (5 %) | v41style_seed1 | svf-imm | -0.23 % [-0.33, -0.13] | 541/951 (limit 554) | ok | ok | -0.23 % | - |
| 0 | S-v43 (5 %) | v41style_seed2 | svf-imm | -0.15 % [-0.23, -0.07] | 468/840 (limit 491) | ok | ok | -0.15 % | - |
| 1 | S-45 | fair | svf-imm-noA | -0.49 % [-0.53, -0.45] | 858/999 (limit 581) | FAIL | ok | +2.13 % | interval below -0.5 %; worse on 858 of 999 (limit 581) |
| 1 | S-45 | v42_seed0 | svf-imm-noB | -0.41 % [-0.54, -0.29] | 684/1000 (limit 582) | FAIL | ok | +0.54 % | interval below -0.5 %; worse on 684 of 1000 (limit 582) |
| 1 | S-45 | v42_seed1 | svf-imm-noA | -0.19 % [-0.45, +0.07] | 547/1000 (limit 582) | ok | ok | -0.01 % | - |
| 1 | S-45 | v42_seed2 | svf-imm-noB | -0.36 % [-0.48, -0.23] | 600/1000 (limit 582) | FAIL | ok | +0.09 % | worse on 600 of 1000 (limit 582) |
| 1 | S-45 | v41style_seed0 | svf-imm-noA | -0.03 % [-0.20, +0.13] | 581/999 (limit 581) | FAIL | ok | +0.04 % | worse on 581 of 999 (limit 581) |
| 1 | S-45 | v41style_seed1 | svf-imm | +0.00 % [+0.00, +0.00] | 0/0 (limit None) | ok | ok | +0.00 % | - |
| 1 | S-45 | v41style_seed2 | svf-imm-noB | -0.84 % [-0.89, -0.79] | 863/1000 (limit 582) | FAIL | ok | +0.53 % | interval below -0.5 %; worse on 863 of 1000 (limit 582) |
| 1 | S-v43 (5 %) | fair | svf-imm | -0.08 % [-0.16, +0.01] | 502/949 (limit 553) | ok | ok | -0.08 % | - |
| 1 | S-v43 (5 %) | v42_seed0 | svf-imm | -0.22 % [-0.34, -0.11] | 549/999 (limit 581) | ok | ok | -0.22 % | - |
| 1 | S-v43 (5 %) | v42_seed1 | svf-imm | -0.22 % [-0.33, -0.11] | 511/912 (limit 532) | ok | ok | -0.22 % | - |
| 1 | S-v43 (5 %) | v42_seed2 | svf-imm | -0.18 % [-0.29, -0.07] | 532/995 (limit 579) | ok | ok | -0.18 % | - |
| 1 | S-v43 (5 %) | v41style_seed0 | svf-imm | -0.09 % [-0.19, +0.00] | 477/888 (limit 518) | ok | ok | -0.09 % | - |
| 1 | S-v43 (5 %) | v41style_seed1 | svf-imm | -0.12 % [-0.21, -0.04] | 490/881 (limit 514) | ok | ok | -0.12 % | - |
| 1 | S-v43 (5 %) | v41style_seed2 | svf-imm | -0.24 % [-0.34, -0.13] | 545/993 (limit 578) | ok | ok | -0.24 % | - |
| 2 | S-45 | fair | svf-imm-noA | -0.50 % [-0.55, -0.46] | 852/999 (limit 581) | FAIL | ok | +2.12 % | interval below -0.5 %; worse on 852 of 999 (limit 581) |
| 2 | S-45 | v42_seed0 | svf-imm-noB | -0.21 % [-0.35, -0.06] | 559/1000 (limit 582) | ok | ok | +0.72 % | - |
| 2 | S-45 | v42_seed1 | svf-imm-noA | -0.42 % [-0.68, -0.16] | 560/1000 (limit 582) | FAIL | ok | -0.24 % | interval below -0.5 % |
| 2 | S-45 | v42_seed2 | svf-imm-noB | -0.31 % [-0.44, -0.18] | 601/1000 (limit 582) | FAIL | ok | +0.13 % | worse on 601 of 1000 (limit 582) |
| 2 | S-45 | v41style_seed0 | svf-imm-noA | -0.03 % [-0.20, +0.13] | 581/999 (limit 581) | FAIL | ok | +0.04 % | worse on 581 of 999 (limit 581) |
| 2 | S-45 | v41style_seed1 | svf-imm | +0.00 % [+0.00, +0.00] | 0/0 (limit None) | ok | ok | +0.00 % | - |
| 2 | S-45 | v41style_seed2 | svf-imm-noB | -0.82 % [-0.87, -0.76] | 858/1000 (limit 582) | FAIL | ok | +0.55 % | interval below -0.5 %; worse on 858 of 1000 (limit 582) |
| 2 | S-v43 (5 %) | fair | svf-imm | -0.03 % [-0.11, +0.05] | 469/942 (limit 549) | ok | ok | -0.03 % | - |
| 2 | S-v43 (5 %) | v42_seed0 | svf-imm | -0.13 % [-0.23, -0.02] | 503/938 (limit 547) | ok | ok | -0.13 % | - |
| 2 | S-v43 (5 %) | v42_seed1 | svf-imm | -0.17 % [-0.27, -0.08] | 473/860 (limit 503) | ok | ok | -0.17 % | - |
| 2 | S-v43 (5 %) | v42_seed2 | svf-imm | -0.18 % [-0.28, -0.08] | 531/950 (limit 553) | ok | ok | -0.18 % | - |
| 2 | S-v43 (5 %) | v41style_seed0 | svf-imm | -0.10 % [-0.19, -0.01] | 468/893 (limit 521) | ok | ok | -0.10 % | - |
| 2 | S-v43 (5 %) | v41style_seed1 | svf-imm | -0.12 % [-0.20, -0.03] | 483/863 (limit 504) | ok | ok | -0.12 % | - |
| 2 | S-v43 (5 %) | v41style_seed2 | svf-imm | -0.14 % [-0.24, -0.05] | 492/912 (limit 532) | ok | ok | -0.14 % | - |

## The gate: round r2b MISSED (seeds and scenarios: {0: ['S-45'], 1: ['S-45'], 2: ['S-45']})

Round r3 MAY be armed: only with `configs/cell_scheduler_ppo_r3.yaml` committed (its change is the user's, written before it trains) and the user's `GO_r3`, and only after its own dated entry in docs/v4_3_plan.md section 13 and that entry's settings in scheduling/v43_lock and scheduler_round_check. If the user stops here instead, round r2b is the last round run and is the one locked (a miss is reported as a miss).

## The final checkpoints (DESCRIPTIVE: they decide nothing)

| seed | scenario | verdict | pooled mean vs bar [95 %] | pooled S2 | pooled S3 | cells failing S1 or S3 |
|---|---|---|---|---|---|---|
| 0 | S-45 | **miss** | -0.52 % [-0.57, -0.46] | no | yes | fair, v42_seed1, v42_seed2, v41style_seed0, v41style_seed2 |
| 0 | S-v43 (5 %) | **miss** | -0.17 % [-0.20, -0.14] | no | yes | v41style_seed0 |
| 1 | S-45 | **miss** | -0.36 % [-0.41, -0.31] | no | yes | fair, v42_seed0, v42_seed1, v42_seed2, v41style_seed0, v41style_seed2 |
| 1 | S-v43 (5 %) | **miss** | -0.29 % [-0.33, -0.25] | no | yes | v42_seed0, v42_seed1, v41style_seed2 |
| 2 | S-45 | **miss** | -0.27 % [-0.32, -0.21] | no | yes | fair, v42_seed2, v41style_seed0, v41style_seed2 |
| 2 | S-v43 (5 %) | **tie** | -0.11 % [-0.14, -0.07] | no | yes | none |
