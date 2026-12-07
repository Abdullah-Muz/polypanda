# v4.2 the pick skill: development round 2

Round 2 of at most 3 ([v4_2_targets.md](v4_2_targets.md) section 5). Agreed with the user on 2026-12-06, after round 1's dev results and diagnosis ([v4_2_pick_r1.md](v4_2_pick_r1.md) sections 5 and 6).

## 1. Why a round 2

On `cell_pick_dev_v1`, round 1 met K1 and K3 with every seed and missed K4 with every seed. K2 held for seeds 1 and 2 but **seed 0 failed it** (the learned insertion succeeded 183 times from its grasps against 199 from the script's, p = 0.0001).

The diagnosis: every downstream failure from a learned pick was on tester TB, the drawer, whose module is grasped with the hand turned the other way round. There every seed left the module about 1.3 mm off-centre along the pads, always the same way (the script 0.18 mm). The insertion failed more the further off it was, from 3 % under 1 mm to 57 % over 3 mm. Seed 0 has the widest spread (p90 2.72 mm).

In the cell, TB is about a third of the modules, so the offset would also cost the cell's untested modules (C2), for every seed.

## 2. The one change

**The centring cost at success, 1.5 → 4.0 per mm** of the module's offset in the hand (`reward.centre` in `configs/cell_pick_r2.yaml`; the cap of 4 mm unchanged). Nothing else in the env changes; decision 7 of the targets is amended openly for this round.

Why this and not more:
- Round 1's reward already asks for a centred module, only weakly. The training camera's error (widened to the stretch level, σ 1.5 mm) adds an offset the policy cannot see or avoid, and under that noise a linear cost pulls little on a 1.3 mm bias.
- The script reaches 0.18 mm on TB, so a centred grasp on TB is physically there to be learned. The policy's speed comes from gripping while still moving (round 1, section 4), and a stronger cost lets it trade a little of that for centring. K3's margin is large (2.1-2.4 s faster against a bar of 0.5 s).
- One change, so any effect can be traced to it. Training on every quarter turn for the stretch set and a cost on contact force before the grasp (both noted in round 1) stay out.

**Training** (`configs/cell_pick_ppo_r2.yaml`): each seed warm-started from **its own round-1 final checkpoint** (weights, observation and return normalization, action noise), 1M steps, round 1's PPO settings. The grip's noise ceiling stays at round 1's final log std -3.0 from the first step; the hand keeps its learned noise (log std about -1.7). Validation every 100k on round 1's 60 fixed training-stream episodes.

## 3. The pilot and its go / no-go

**Pilot:** seed 0 (the worst on K2), warm-started from `runs/cell_pick_r1_seed0` final, 500k steps, validation and checkpoints every 50k (`configs/cell_pick_ppo_r2_pilot.yaml`; `runs/cell_pick_r2_pilot_seed0`). Seed 0's round-2 run starts again from round 1's final, not from the pilot.

**Reading** (`probes/pk2_pilot_reading.py`): a probe stream, **not** an evaluation set: 120 episodes from `SeedSequence(777201)`, 60 for TB, 30 for TA and 30 for TC. Round 1's seed 0 final and the pilot's final checkpoint are played on the same episodes, deterministic, each followed by the locked learned insertion.

**Go to the three seeds** if the pilot's final checkpoint, against round 1's seed 0 final on the same episodes, does all of the following:
- **TB's median offset along the pads at most 0.5 mm**;
- picks at least as many (and at least 118 of 120);
- median pick time (all testers) at most **6.45 s** (the script's 6.95 s less K3's 0.5 s);
- TB's downstream insertions at least as many as round 1's.

Otherwise no-go: diagnose from the pilot's checkpoints before anything else trains. The pilot is not a round, and is never scored on the dev set.

## 4. After a go

Seeds 0 and 1 together, then seed 2 (two trainings at once at most), each from its own round-1 final; each final checkpoint then on `cell_pick_dev_v1` by `scripts/evaluate_pick_policy_dev.py` (run from the main checkout).

**The fallback** (in [v4_2_targets.md](v4_2_targets.md) section 4.2, written before round 2 trains): if any seed's round-2 final, against its own round-1 final on `cell_pick_dev_v1`,
- holds fewer picks (K1), or
- misses K3 (paired median time not at least 0.5 s shorter than the script), or
- has **3 or more fewer** downstream insertion successes (K2's count),

then **every seed keeps its round-1 final checkpoint** and round 2 is not used.
