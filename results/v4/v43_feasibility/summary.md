# v4.3 feasibility smoke (FEASIBILITY, NON-BINDING)

Judged modules per hour on model shifts 920001-920050 (40 modules), paired with svf-imm; mean and 95 % t-interval of the per-shift % difference.

| run | PPO steps | train steps/s | env steps/s (random) | untrained vs svf | PPO vs svf | lw vs svf | srt vs svf | rnd vs svf | agreement with svf | PPO shifts above / tied svf |
|---|---|---|---|---|---|---|---|---|---|---|
| fair45 | 150000 | 676 | 5831 | -44.27 % (-44.70, -43.82) | **+1.00 % (+0.87, +1.13)** | -5.48 % (-5.72, -5.23) | -5.48 % (-5.72, -5.23) | -20.87 % (-21.99, -19.75) | (0.12 by action id, see `agreement`) | 49 / 0 of 50 |
| fair45_raw | 150000 | 696 | 7165 | -40.56 % (-41.04, -40.07) | **+0.64 % (+0.52, +0.76)** | -5.48 % (-5.72, -5.23) | -5.48 % (-5.72, -5.23) | -20.87 % (-21.99, -19.75) | (0.79 by action id, see `agreement`) | 47 / 0 of 50 |
| fair45_rerun | 75000 | 704 | 7544 | -44.27 % (-44.70, -43.82) | **+0.78 % (+0.66, +0.90)** | -5.48 % (-5.72, -5.23) | -5.48 % (-5.72, -5.23) | -20.87 % (-21.99, -19.75) | 0.23 | 48 / 0 of 50 |
| learned_v43 | 150000 | 667 | 5432 | -55.61 % (-57.87, -53.36) | **-0.64 % (-1.02, -0.25)** | -0.46 % (-0.94, +0.02) | +0.11 % (-0.34, +0.56) | -38.88 % (-40.05, -37.71) | (0.89 by action id, see `agreement`) | 16 / 0 of 50 |

Learning curves (20 model shifts 910001-910020, PPO vs svf-imm, %):

- fair45: 0k: -43.8, 18k: -3.6, 37k: -0.7, 56k: +0.6, 75k: +0.6, 93k: +0.6, 112k: +0.6, 131k: +0.6, 150k: +1.0
- fair45_raw: 0k: -39.9, 18k: -0.0, 37k: +0.7, 56k: +0.6, 75k: +0.5, 93k: +0.6, 112k: +0.6, 131k: +0.6, 150k: +0.6
- fair45_rerun: 0k: -43.8, 9k: -32.2, 18k: -3.6, 28k: -1.8, 37k: -0.7, 46k: +0.0, 56k: +0.6, 65k: +0.6, 75k: +0.6
- learned_v43: 0k: -57.9, 18k: -21.5, 37k: -1.8, 56k: -1.0, 75k: -0.9, 93k: -0.8, 112k: -0.4, 131k: -0.8, 150k: -0.7
