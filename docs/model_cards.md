# Model cards

Trained policies are published as GitHub Release assets: `scripts/fetch_models.sh` downloads them into `runs/` and checks the archive's SHA-256. Every run directory holds:
- `metadata.yaml`: skill, observation and action schemas, robot model revision, git commit, seed, steps, wall clock, package-lock hash;
- the training and task configurations;
- the best (validation-selected) and final checkpoints, each with its observation-normalization statistics;
- the validation history.

`polypanda.policies.loader.load_run` refuses a policy whose schemas or robot model revision do not match the code.

**All policies:**
- act on a simulated Franka Panda in MuJoCo 3.16 (Menagerie model `cda5236f`), at 20 Hz;
- output either 7 joint-position increments (`joint-increment-v1-7d`, at most 0.015 rad per joint per step; Milestones 1–7), or a motion of the hand that inverse kinematics turns into joint targets (`cartesian-v1-4d` / `-3d` / `-6d`, Milestones 8–9; [cartesian_actions.md](cartesian_actions.md); with a gripper command, `cartesian-v1-4d+gripper`, the v4 doors), or, for the v4.1 insertion, a hand motion and a release through its own compliant action layer (`insertion-v1-5d`), and for the v4.2 place and pick a hand motion with a release or a grip through their own action layers (`cell-place-v1-5d`, `cell-pick-v1-5d`);
- are SB3 PPO or SAC MLPs (128 × 128, ReLU; 256 × 256 for the v4 doors, the v4.1 insertion and the v4.2 place and pick) trained on CPU; the v3 turn chooser is an ensemble of 5 small supervised networks, and the v3 recovery planner a 64 × 64 PPO policy over two discrete actions.

**None has been tested on hardware.** They are research artefacts for this simulation, not controllers for a real robot.

| Skill | Recommended policy | Use it with |
|---|---|---|
| Reach | `reach_ppo_v2_seed{0,1,2}` | ReachEnv |
| Grasp | `grasp_cart_seed{0,1,2}` (hand motion); `grasp_v2yaw_seed{0,1,2}` (joint increments) | pick-and-place, and the work-order cell's infeed and buffer |
| Transport | `transport_slow_seed{0,1,2}` | pick-and-place (the cell's moves are scripted) |
| Place on a table | `place_cart_seed{0,1,2}` | pick-and-place |
| Place on a tower | `place_stack_v3_seed{0,1,2}`, **aimed at the fixture** | the work-order cell |
| Grasp, upright or lying (v3) | `grasp_anypose9_seed{0,1,2}` (v3.2, adopted after the development results; the v3.2 grasp target is not met: seed 0 still misses standing cubes near the base turned close to −45°, see its card). `grasp_anypose6_seed{0,1,2}` (v3.1) is the grasp of every v3.1 cell result | the cell with recovery |
| Stand a cube upright (v3) | `standup_round12_seed{0,1,2}` (v3.1) with its own turn chooser, shield and re-planning | the cell with recovery |
| Rescue, replace or clear (v3) | a hand-written rule: the clear rule (v3.1, `symbolic.CLEAR_NEAR_RULE`) or the best rule (`symbolic.BEST_RULE`), level in physics (p = 0.84); `recovery_planner_seed{0,1,2}` is published for comparison | the cell with spares and a deadline |
| Insert a keyed module into a test nest (v4.1) | `insertion_ppo_r2_seed{0,1,2}`, **final checkpoint**, with its own compliant action layer (the run's `env_config.yaml`) | the v4.1 test cell (InsertionEnv) |
| Open or close a tester's lid or drawer from any hand-over (v4.1) | `door_v3_ppo_r3_seed{0,1,2}`, **final checkpoint** | the v4.1 test cell's testers A (lid) and B (drawer) (DoorV2Env) |
| Place a held module into a tray pocket or the FAIL bin (v4.2) | `cell_place_r2_seed{0,1,2}`, **final checkpoint**, in its own run's environment (`env_config.yaml`) | the v4.2 test cell's place slot (CellPlaceEnv); in the cell its in-hand input along the pads is clamped to its training range |
| Pick a module from the belt for insertion (v4.2) | `cell_pick_r3_seed{0,1,2}`, **final checkpoint**; seed 0 misses K2 (see its card) | the v4.2 test cell's pick slot (CellPickEnv) |
| Unload a module from the nest (v4.2) | none: three development rounds locked no learned unload (round 3's last pilot missed its hand-off centring bars); the speed-matched compliant pull unloads. v4.4's second try stopped before training one ([v4_4_summary.md](v4_4_summary.md)). A third try passed its gate with a scripted grip rule, but the place it needed failed, so it is not adopted or released ([nv_results.md](nv_results.md)) | |
| Present a module to the vision camera (v4.2) | none: the learned presentation was stopped after three pilots; the speed-matched script presents | |
| Choose the next tester and its load (v4.3) | `cell_scheduler_r2b_seed{0,1,2}`, **averaged checkpoint**, published for comparison: it misses its target, and hand-written rules do as well or better (see its card) | the v4.2 test cell (`scheduler="policy"`) |

## Reach: PPO v2 (`reach_ppo_v2_seed{0,1,2}`), recommended

| | |
|---|---|
| Task | move the gripper's tool point within 2 cm of a 3-D target and hold it (ReachEnv, task v2, observation `reach-v1-27d`) |
| Training | 200,704 steps, 8 envs, about 5 min each on a laptop CPU |
| Held-out result | 100 % success and hold on `reach_nominal_v1` (200 targets); final error 1.5 ± 0.3 mm; 1.70 s median to success |
| Compared with | Jacobian IK baseline: 100 %, under 0.001 mm error, smoother actions |
| Limitations | about 3× jerkier than IK; settles about 1.5 mm off target; trained without obstacles |

## Reach: SAC v2 (`reach_sac_v2_seed{0,1,2}`), comparison only

Same task and budget as PPO; default SAC settings with automatic entropy tuning. **63.2 %** held-out success: the entropy temperature collapsed before the hold reward was discovered ([results.md](results.md)). Kept for the PPO vs SAC comparison.

## Grasp: PPO v2 with committed grasp yaw (`grasp_v2yaw_seed{0,1,2}`), recommended

| | |
|---|---|
| Task | from the home pose, pick up a 4 × 4 × 6 cm cube placed anywhere in x 0.35–0.65 m, y ±0.25 m, any yaw, and hold it lifted ≥ 5 cm with a verified grasp (GraspV2Env, `grasp-v2-41d`). A gate closes the fingers when the hand is centred and aligned |
| Training | 1M steps, 8 envs, 30 % pre-grasped starts (training only), about 40 min each (3 in parallel) |
| Held-out result | **87.0 %** pooled over 3 seeds on `grasp_nominal_v1` (200 placements); 4.4 s median to first grasp |
| In pick-and-place | **89.2 %** end to end with the supervisor, scripted transport and scripted place (`pickplace_nominal_v1`) |
| Limitations | weakest when the wrist must turn 40–45° (65 %); much worse outside the training region (see [robustness.md](robustness.md)); touches the floor in about 10 % of episodes; the scripted grasp with the privileged cube pose reaches 100 % |

## Grasp: PPO v1 (`grasp_ppo_curr_seed{0,1,2}`), superseded

The first grasp policy (GraspEnv, `grasp-v1-41d`; same training recipe). **80.5 %** held-out grasp and 86.0 % pick-and-place, with 54 % at the 45° tie. Kept because all of Milestone 5's and the first robustness suite's results use it.

## Grasp: full v2 (`grasp_v2_seed{0,1,2}`), negative result

GraspV2Env with the committed yaw **plus** a pushing penalty and cube mass/friction randomization: 4.5–26 % held-out grasp. The policies learned to hover about 1 cm short of the cube ([grasp_task.md](grasp_task.md#task-v2-milestone-62)). Published for transparency; do not use.

## Transport: residual PPO (`transport_residual_seed0`), comparison only

Learned corrections (scaled by 0.3) on top of the scripted closed-loop carry (`transport-residual-v1-54d`). **92.5 %** vs the scripted carry's 92.0 % on `transport_nominal_v1`, with the same 14 failures (McNemar p = 1.0). The pick-and-place system uses the scripted carry.

## Grasp: wide region (`grasp_wide_seed{0,1,2}`), not adopted (Milestone 7)

The v2 grasp task on the whole feasible table, nothing else changed (1M steps, about 50 min each). With fair checkpoint selection it is no better on the wide set than the v2 grasp (81.3 vs 81.8 %) and worse on the original set ([generalization.md](generalization.md)).

## Grasp: among other cubes, v3 (`grasp_v3_seed{0,1,2}`), not adopted (Milestone 7)

Grasping one cube with two others nearby, observing all three (1.5M steps, about 90 min each). 65.0 / 56.2 / 41.5 % on the original, wide and clutter sets, with seeds from 21.5 to 67 % on clutter; the v2 grasp, blind to the other cubes, does better ([generalization.md](generalization.md#73-grasping-among-other-cubes-task-v3)).

## Grasp: hand motion (`grasp_cart_seed{0,1,2}`), recommended (Milestone 8)

| | |
|---|---|
| Task | the v2 grasp task (any cube pose in the original region, lift ≥ 5 cm with a verified grasp), with 4-D hand-motion actions (`cartesian-v1-4d`: x, y, z and wrist yaw; the gripper points down) |
| Training | 1M steps, 8 envs, 100-episode validation, about 60–75 min each |
| Held-out result | **91.3 %** original, **85.0 %** wide, **84.7 %** clutter (3 seeds pooled; per seed 81.5 / 97.5 / 95.0 % original). Meets the Milestone 7 target without training on the wide region or on clutter |
| In pick-and-place | 91.8 % with scripted transport and place; 88.5 % as part of the learned chain (grasp, transport and place all learned) |
| In the work-order cell | at the infeed and the buffer slots through station frames, without retraining: 1515/1515 picks per seed in Layer 1 and 2010/2010 per seed in Layer 2 ([workcell.md](workcell.md)) |
| Limitations | seed 0 is the weakest (81.5 %); failures are never lining up or knocking the cube over during the approach. The scripted grasp, planning from the true cube pose, reaches 100 % |

## Transport: hand motion, 0.12 m/s (`transport_slow_seed{0,1,2}`), recommended (Milestone 8)

| | |
|---|---|
| Task | carry a held cube to a 3-D goal and hold it there (TransportEnv v2) with 3-D hand-motion actions (`cartesian-v1-3d`; the wrist is held), a 0.12 m/s top speed and the action bound penalty |
| Training | 1M steps, 8 envs, about 73 min each |
| Held-out result | **90.2 %** (89.0 / 89.5 / 92.0) on `transport_nominal_v1`, against 92.0 % for the scripted carry (p = 0.16) |
| In pick-and-place | 99.5 % with the other skills scripted; part of the 88.5 % learned chain |
| Limitations | all failures are the weak grip's slow creep, as for the scripted carry. Not used in the work-order cell, whose moves between stations are scripted |

## Transport: hand motion, 0.2 m/s (`transport_cart_seed{0,1,2}`), superseded

The same task at 0.2 m/s top speed: 76.2 % (83.5 / 60.0 / 85.0), losing cubes while carrying 1.8× faster than the scripted carry. `transport_cart3d_nopenalty_seed0` is the 3-D pilot without the bound penalty: about 0 %, its mean action stuck beyond the bounds ([cartesian_actions.md](cartesian_actions.md#83-learned-transport-two-pilots-and-two-fixes)).

## Place on a table: hand motion (`place_cart_seed{0,1,2}`), recommended for pick-and-place (Milestone 8)

| | |
|---|---|
| Task | stand a held cube upright on a target on the table and release it (PlaceEnv, `place-v2-48d`) with 6-D hand-motion actions (`cartesian-v1-6d`) and a cube-tilt penalty |
| Training | 1M steps, 8 envs, about 25 min each |
| Held-out result | 95.1 % (96.5 / 98.0 / 90.9) on the place set; **99.5 %** inside pick-and-place, statistically indistinguishable from the scripted place |
| Limitations | trained on the table only: in the work-order cell it builds every 1-high tower but topples every cube set on another cube. Use the stacking place there |

## Place on a tower: stacking v1 (`place_stack_seed{0,1,2}`) (Milestone 9)

| | |
|---|---|
| Task | the table place task, with each episode setting the cube on a tower of 0–5 cubes at the target (`PlaceConfig.stack`); moving a tower cube by more than 1 cm fails the episode |
| Training | 2M steps, 8 envs, about 2.2 h each |
| In the work-order cell | Layer 1: **599/600** orders (3 seeds); Layer 2: **587/600** |
| Limitations | every failed order is a 4-high tower: a placement nudges the stack by a few millimetres and the stack then creeps in the simulator |

## Place on a tower: stacking v2 (`place_stack_v2_seed{0,1,2}`), negative result

v1 plus a charge for every millimetre a tower cube moves, failing at 5 mm. Not clearly gentler in the training scene; in the cell some seeds set the first cube 9–16 mm off and the overhang crept. 8 of 30 Layer 1 and 7 of 21 Layer 2 orders failed before the evaluations were stopped ([workcell.md](workcell.md#v2-penalise-every-nudge)). Do not use.

## Place on a tower: stacking v3 (`place_stack_v3_seed{0,1,2}`), recommended for the cell

| | |
|---|---|
| Task | v1 plus a bonus for placements within 1 cm and a softer nudge charge; trained to aim at the top tower cube's actual position |
| Training | 2M steps, 8 envs, about 80 min each; best validation 98 / 98 / 99 % |
| In the work-order cell, **aimed at the fixture** | Layer 1: **599/600** orders (3 seeds); Layer 2: **595/600** (p = 0.057 against v1) |
| Use | the cell aims it at the fixture by default (`LearnedCell(aim="fixture")`). Aimed at the cube below, as trained, its small repeatable error adds up into a leaning stack: 20 of 165 Layer 1 and 38 of 124 Layer 2 orders failed ([workcell.md](workcell.md#v3-in-the-cell-a-root-cause-analysis)) |
| Limitations | seed 0 nudges towers most and has 4 of the 5 Layer 2 failures; a first cube placed 6–8 mm off on the table can leave an overhang that creeps |

## Grasp a cube upright or lying on its side: round 4 (`grasp_anypose4_seed{0,1,2}`) and round 5 (`grasp_anypose5_seed{0,1,2}`) (Milestone 10, superseded by v3.1)

| | |
|---|---|
| Task | grasp a cube upright or lying on a side anywhere in the cell's reach (0.30–0.78 m) and lift it 5 cm (`GraspV4Env`, `grasp_v4`; hand motion `cartesian-v1-4d`); the cell's gripper (1000 N/m, torsional friction); randomized cube mass and friction |
| Training | round 4: 2M steps warm-started from `grasp_cart`, with function-preserving input renormalization; round 5: 1M more steps with more lying cubes (70 %) and practice near the base (x 0.30–0.40, 30 % of episodes), learning rate 3e-4 → 3e-5 |
| Held-out result | round 4: **84.8 %** on the one-shot lying set (79.0 / 84.0 / 91.5; target 85 %), scripted 84.0 % (p = 0.74); upright 92.2 %. Round 5, development sets: lying 92.7 % (vs 86.2 %, p = 8e-5), upright 95.2 % |
| In the work-order cell | round 5 does every pick in v3 recovery: 96.6–99.6 % of about 2400 picks per seed |
| Limitations | not trained with randomized cube size: on upright cubes it loses ground to a different size or friction (84 % vs scripted 92 %); seed 0 knocks over and times out on cubes far more often than seeds 1–2; misses are mostly fingers that never close on a lying cube |

## Stand a held cube upright beside towers: round 11 (`standup_round11_seed{0,1,2}`) (Milestone 10, superseded by v3.1)

| | |
|---|---|
| Task | from the carry posture, turn a lying cube held in the hand upright and set it on a spot, with a tower of 1–4 cubes 20–26 cm away; touching the tower fails (`StandUpV3Env`, `standup`; hand motion `cartesian-v1-6d`, tilt up to 100°) |
| Policy | commanded: it observes the direction its hand should turn to (one of 16), the nearest tower, the clearance from it and the direction away from it. In use, a turn chooser (`turn_chooser_best.pt`, 5 networks trained on the policy's own outcomes) sets the command; a safety shield slides the arm along obstacles; after 20 blocked steps it backs off and re-plans (up to 4 times) |
| Training | 11 rounds; round 11: 600k steps warm-started from round 10, learning rate 3e-4 → 3e-5, with the shield (and its cut penalty) and re-planning in training |
| Held-out result | **87.7 %** on the one-shot set (89.5 / 90.5 / 83.0; target 90 %), scripted 93.0 % (p = 0.001); development set 91.5 %. Robustness: mass 90.3 %, friction 90.0 %, size 77.3 % (scripted 92.5 %), combined 71.5 % |
| In the work-order cell | runs on the cell's scene through the spot's station frame: 81.8 / 95.7 / 91.5 % of stand-ups per seed on the calibration orders |
| Limitations | most failures are freezes in front of a tower; not trained with randomized cube size; seed 0's stand-ups time out more in the cell, where the cube comes from the learned grasp rather than the trained start |

## Grasp a cube upright or lying on its side: v3.1 round 1 (`grasp_anypose6_seed{0,1,2}`) (Milestone 11), replaced in the cell by `grasp_anypose9` from v3.2

| | |
|---|---|
| Task | as round 5 (`GraspV4Env`, `grasp_v4`, hand motion `cartesian-v1-4d`, the cell's gripper), now with cube size randomized ×0.85–1.15 at constant density (not observed) |
| Training | 1M steps warm-started from `grasp_anypose5` (best), learning rate 3e-4 → 3e-5; 40 % of cubes near the base (x 0.30–0.40 m, was 30 %); otherwise as round 5 (`configs/grasp_anypose6_cartesian{,_ppo}.yaml`) |
| Files (sha256 prefix) | seed 0 `best_model.zip` `897b90bf9e2a`, `best_vecnormalize.pkl` `c70cdec7c2e8`; seed 1 `d17f8a091596`, `754b19539a97`; seed 2 `4cae67a2bc88`, `10762481f437` (locked at 13f690c) |
| Held-out result | **97.8 %** (96.3–98.7) on the one-shot lying set `grasp_lying_final_v2` (95.5 / 99.5 / 98.5; target 85 %); size varied 96.7 % (bar met, −1.2). Paired on the same cases: `anypose5` 95.5 % (p = 0.034), `anypose4` 87.7 %, scripted 84.5 %. Development: lying 97.0–97.8 % (v3.0 92.7–94.8 %), upright 95.0 % (v3.0 95.2 %) |
| In the work-order cell | `disturbance_suite_v2`, rescue every cube, no spares: 91.1 / 99.5 / 99.5 % of 2384 / 2378 / 2403 picks per seed (v3.0's `anypose5` on the same orders: 97.4 / 99.2 / 99.8 %). Seed 0 knocks over 32 of 1590 belt picks and 35 of 224 upright floor picks; seeds 1 and 2 knock over 2 picks each |
| Limitations | **seed 0, in the cell:** upright cubes turned 5–15° clockwise on the belt, or 35–45° on the floor, get knocked over (a finger lands on the top edge while the gripper is open, or the hand turns too little and never closes); v3.0's seed 0 had the same floor weakness on the other side of 45°. Upright cubes smaller than about ×0.95: the hand rests more than 1 cm below the centre and the fixed closing window never fires (seed 2: 62 % on these cubes). Seed 0 also knocks over the largest upright cubes (79.5 %). See [recovery.md](recovery.md#seed-0s-grasp-in-the-cell-what-the-skill-tests-missed) and [v3_2_candidates.md](v3_2_candidates.md) |

## Stand a held cube upright beside towers: v3.1 round 12 (`standup_round12_seed{0,1,2}`) (Milestone 11), recommended

| | |
|---|---|
| Task | as round 11 (`StandUpV3Env`, `standup`, hand motion `cartesian-v1-6d`), now with cube size randomized ×0.85–1.15 at constant density, and 30 % of training episodes starting from the grips the v3.1 grasp really hands over (`data/handoff/standup_handoffs_grasp_anypose6_seed{0,1,2}.npz`: 193 / 195 / 200 recorded hand-offs) |
| Policy | commanded, as round 11; each run has its own turn chooser (`turn_chooser_best.pt`, 5 networks, 600 of the run's starts, `scripts/train_turn_chooser.py --ensemble 5`): on held-out starts 94.2 / 95.8 / 95.0 % (a random reachable command: 93.4 / 96.5 / 89.9 %); shield and re-planning as round 11 |
| Training | 600k steps warm-started from round 11 (best), learning rate 3e-4 → 3e-5 (`configs/standup_v3_r12{,_ppo}.yaml`) |
| Files (sha256 prefix: model, normalizer, chooser) | seed 0 `e5c25dc9f7ce`, `43ef8fdd1d99`, `1476c38bc477`; seed 1 `62eae05022ea`, `57545a722b2e`, `220d2079f565`; seed 2 `ce418cfd1874`, `bfb6f230dd22`, `2461153519d2` (locked at 13f690c) |
| Held-out result | **90.0 %** (87.3–92.2) on the one-shot set `standup_final_v2` (94.5 / 90.5 / 85.0; target 90 %); size varied 88.3 % (bar met, −1.7; round 11: 76.8 %). Paired: round 11 88.2 % (p = 0.2), scripted 90.5 % (p = 0.81). Development: `standup_final_v1` 92.8 % (round 11 87.7 %, p = 0.0001) |
| In the work-order cell | `disturbance_suite_v2`, rescue every cube, no spares: 89.0 / 94.9 / 90.6 % of 209 / 177 / 191 stand-ups per seed (round 11 on the same orders: 83.5 / 95.2 / 91.4 %) |
| Limitations | most failures are still freezes where the cube is never released (48 of 60 one-shot failures); seed 2 is the weakest on the one-shot set (85.0 %); the chooser beats a random reachable command only for seed 2 |

## Grasp a cube upright or lying on its side: v3.2 round 3 (`grasp_anypose9_seed{0,1,2}`), the cell's grasp from v3.2 (adopted post hoc; v3.2 grasp target not met)

| | |
|---|---|
| Task | as v3.1 (`GraspV4Env`, `grasp_v4`, observation `grasp-v4-41d`, hand motion `cartesian-v1-4d`, the cell's gripper, cube size ×0.85–1.15 at constant density, not observed), now with the cell's own pick situations in training: 12 % of episodes stand an upright cube near the base (x 0.30–0.40 m) at any rotation, half of them turned 35–45° either way; 8 % stand it at belt height where the infeed delivers it, turned up to ±15°; 15 % of cubes are large (×1.05–1.15); a penalty for each step a finger touches the cube's top while the gripper is open, and for each step the open hand is low beside the cube (`configs/grasp_anypose8_cartesian.yaml`, v3.2 round 2's task, unchanged) |
| Training | 1M steps warm-started from `grasp_anypose6` (best), learning rate 1.5e-4 → 1.5e-5 (half of v3.1's); validation keeps the cell-like starts (12 % near-base upright, 8 % belt, 80 % whole table), 400 episodes every 100k steps (`configs/grasp_anypose9_cartesian_ppo.yaml`) |
| Checkpoint | each seed's best by that mixed validation (`best_model.zip`), the rule fixed before training: seed 0 at 900k, seed 1 at 1M, seed 2 at 900k steps (validation 98.0 / 98.3 / 99.0 %) |
| Files (sha256 prefix) | seed 0 `best_model.zip` `36fac25ed6fd`, `best_vecnormalize.pkl` `4aae3f914938`; seed 1 `dc8a1e251e15`, `1b7d615d586c`; seed 2 `729c236585b6`, `762c4d0d5b9b` (trained at 4d960a6; adopted at b5e9368, not locked) |
| Held-out result | one-shot cell-like pick sets, run once (per seed 0 / 1 / 2, v3.1's `anypose6` on the same cases): belt `grasp_belt_final_v1` **100 / 100 / 100 %**, none knocked over (v3.1 97.5 / 100 / 100 %, 5 knocked over; p = 0.063; bar met); floor `grasp_floor_final_v1` **94.5** / 100 / 100 %, seed 0's −45..−35° bin 14/23 (v3.1 89.5 / 100 / 100 %, 12/23; p = 0.021; **bar missed** on seed 0); floor with size varied 94.0 / 100 / 100 %, gap −0.2 (v3.1 81.5 / 99.5 / 99.0 %; p = 4e-6; bar met). Lying `grasp_lying_final_v2`: **98.3 %** (97.0–99.1; 98.0 / 98.5 / 98.5), v3.1 97.8 % (p = 0.65; no regression, bar met). The scripted pick: 100 % on belt and floor |
| Development | belt `grasp_belt_v1` 100 / 100 / 100 %, none knocked over (v3.1 98.0 / 100 / 100 %, 4); floor `grasp_floor_v1` 94.5 / 100 / 100 %, seed 0's −45..−35° bin 9/18 (v3.1 94.0 %, 14/18; p = 1); floor with size varied 94.0 / 99.5 / 100 % (v3.1 84.5 / 100 / 99.0 %; p = 0.0005); lying `grasp_lying_final_v1` 97.7 % (v3.1 97.8 %, p = 1); upright `grasp_upright_v1` 94.8 % (v3.1 95.0 %, p = 1) |
| Status | **the cell's grasp from v3.2 on, by my decision, made after seeing the development results (post hoc). It is an adoption, not a locked v3.2 grasp: the v3.2 grasp target is not met** (seed 0 misses the floor bar on the development and one-shot sets; round 3 was the last allowed round). See [v3_2_targets.md](v3_2_targets.md#decision-2026-11-20-user-the-cell-uses-round-3s-grasp) |
| In the work-order cell | held-out `disturbance_suite_v3`, run once from `50afb4c` (v3.1's place, stand-up and clear-rule recovery): **91.5 %** of all orders against 85.7 % with `grasp_anypose6` (47 / 12, p = 5e-6; seed 0 89.5 against 71.0 %, seeds 1–2 level); pick knock-overs per seed 3 / 2 / 3 against 50 / 2 / 3; planned no-knock orders 99.3 %. Without spares: recoverable D1 / D2 / D3 96.2 / 95.8 / 92.3 %, no-knock 98.7 % (bar 99 %, missed by one order) ([v3_2_targets.md](v3_2_targets.md#the-final-cell-run-as-it-came-2026-11-22)) |
| Limitations | **seed 0, standing cubes near the base turned close to −45°**, where either finger pair could close: on the one-shot floor set all 11 of its failures are cubes 0.31–0.38 m from the base axis turned −35 to −43° (1 knocked over); on the development set 9 of its 11 are turned −38 to −45° (the other two +25° and +42°; 3 knocked over). Most are picks that never complete. v3.1's seed 0 had the same weakness, and the scripted pick does better on these cases (0 / 11 on the one-shot floor set, p = 0.001). The v3.1 stand-up (`standup_round12`) was trained on hand-offs from `grasp_anypose6`, so in the cell it now follows a grasp it was not trained after. The closing window for upright cubes is unchanged (candidate F1 was not applied) |

## Grasp: v3.2 rounds 1 and 2 (`grasp_anypose7_seed{0,1,2}`, `grasp_anypose8_seed{0,1,2}`), not adopted

Both warm-started from `grasp_anypose6`, 1M steps, on the development sets only ([v3_2_targets.md](v3_2_targets.md#grasp-round-1-as-it-came-2026-11-1718-development-sets)). Round 1 (`configs/grasp_anypose7_cartesian.yaml`) fixed the belt but moved seed 0's floor weakness to the other side of 45°, and lying cubes regressed (94.2 against 97.8 %, p = 0.001). Round 2 (`configs/grasp_anypose8_cartesian.yaml`, the task round 3 kept) broke seed 0 on the belt at its best checkpoint (77.0 %); its final checkpoints met every pick bar, but lying cubes regressed again (93.5 %, p = 0.0002). Published because their results are reported; do not use.

## Rescue or replace: recovery planner (`recovery_planner_seed{0,1,2}`) (Milestone 10)

| | |
|---|---|
| Task | after a knock, for each fallen cube that could be rescued while a spare is left: rescue it or call a spare up the belt; after a failed rescue: retry or replace. 2 spares per order; an order counts only if complete within 1.5 × its undisturbed time ([recovery.md](recovery.md#the-learned-recovery-planner-f)) |
| Policy | PPO, 64 × 64, 13 observations (`SymbolicCell.features`), no observation normalization; `model.zip` and `meta.json` (git commit, task, calibration odds and action times) |
| Training | 500k decisions in the symbolic cell (`supervisor/symbolic.py`), γ = 1, 8 envs, about 10 min each |
| Held-out result | symbolic cell: **94.3 %** (94.2 / 94.5 / 94.3) of 10,000 held-out games each, against the best hand-written rule 92.5 % (p < 1e-29 per seed); physics cell, `disturbance_suite_v1`: **86.2 %** of 470 knocked orders, against the best rule 88.3 % (p = 0.08) |
| Limitations | trained in a symbolic cell that does not model a cube left for a spare as clutter; in physics those cubes get in the way of later placements, and the planner leaves more of them than it should. Use `symbolic.BEST_RULE` in physics. On `disturbance_suite_v2` with the v3.1 skills (v3.1 final run): 84.3 % of 465 knocked orders, against the best rule 86.5 % and the v3.1 clear rule 86.0 %. Ablations (`recovery_planner_blind-situation_*`, `_blind-clock_*`, `_perfect_*`) are published for the comparison |

## Open or close a machine's sliding door: v4.0 round 5 (`door_v2_bc_ppo_r5_seed{0,1,2}`), recommended

| | |
|---|---|
| Task | open or close the sliding lid of a benchtop machine it has not seen (`DoorV2Env`, task `door_v2`, observation `door-v2-50d`, actions `cartesian-v1-4d+gripper`): slide direction (right, left, out) and travel, friction, damping, a closing spring with a hold-open notch on half the machines, handle position and height, latch speed, and the machine's place and turn, all drawn per episode and none observed. It observes its arm, a camera estimate of the handle (1 mm error, held while the hand hides it), finger contacts, its hand's travel since touching the bar, an estimated external force, and the machine's door-closed switch, latched signal and door-open switch ([door_env.md](door_env.md)) |
| Training | a behaviour clone of the feel script's demonstrations, then five PPO rounds, each warm-started from the previous round's best checkpoint ([v4_targets.md](v4_targets.md)): round 1 (3M steps), round 2 (a penalty per slam), round 3 (slam penalty from 0.12 m/s), round 4 (the door-open switch added; the network widened with zero weights), round 5 (slam penalty from 0.10 m/s, force penalty from 20 N; `configs/door_v2_bc_ppo_r5.yaml`, 2M steps, learning rate 5e-5 → 1e-5). Round 5 is one more than the 4 the targets allowed, added openly before it trained |
| Checkpoint | each seed's final checkpoint of round 5 (`final_model.zip`), the rule fixed before round 5 trained |
| Files (sha256 prefix) | seed 0 `final_model.zip` `08ce989d544a`, `final_vecnormalize.pkl` `36d430d77067`; seed 1 `cbad1f0c4e28`, `0f5538d1b08e`; seed 2 `dd06a82662ac`, `950bfce8a568` (trained at d3b085c; locked at 0cf6f2b) |
| Held-out result | one-shot `door_final_v1`, 400 machines, run once (per seed 0 / 1 / 2): **400 / 398 / 397** (pooled 99.6 %), worst cell 100 / 96 / 91 %; feel_v2 98.2 %, camera 45.8 %, nominal 17.2 %. T1–T3 met: significantly better than the camera script (p = 1e-192), +1.3 points against the feel script with a median of 49 against 177 steps. **T4 missed on force:** median peak force 30.9 N against the feel script's 25.6 N; slams 1 / 2 / 3 of 400 (bar 1 %, met) ([results.md](results.md#v40-a-learned-door-for-machines-it-has-not-seen)) |
| Development | `door_dev_v1`: 399 / 394 / 400, worst cell 98 / 91 / 100 %, median 50–52 steps, peak force 30–32 N, slams 2 / 1 / 5 |
| Limitations | **less gentle than the feel script:** it arrives at the bar and at the stop at up to 0.2 m/s where the script creeps at 0.05, so it knocks harder (opens 30 against 21 N; 20 % of episodes above 50 N against 8 %); on closes it is gentler (32 against 39 N). **Seed 2 is weakest on springy right-sliding lids** (all 3 of its one-shot failures; 91 %). Slam counts vary between checkpoints of one run by about as much as the 1 % bar. **It depends on where it starts:** trained only from about 8 cm above the handle (±2 cm), it got 63–74 % of the line's machines running when the line handed it over from about 31 cm above (T5); handed over at its trained start, 94–96 %, level with the feel script and 13 s faster per cycle (T5b, [results.md](results.md#v40-a-learned-door-for-machines-it-has-not-seen)). A line using it must hand it over there. Contact forces are a simulator's estimate; their size on hardware is not known |

## Insert a keyed module into a tight test nest: v4.1 round 2 (`insertion_ppo_r2_seed{0,1,2}`), recommended

| | |
|---|---|
| Task | from the cell's carry posture over the nest's believed place, with the module already held as the cell's pick leaves it, seat a keyed 40 × 40 × 60 mm module in a test nest it has not seen, release it and clear the hand (`InsertionEnv`, task `insertion`; [insertion_env.md](insertion_env.md)). Drawn per episode and not observed: clearance 0.25–0.5 mm per side, chamfer 0.5–1.0 mm, the camera's error on the nest (about 1 mm and 0.5°), the module's place in the hand, the tester and nest height. **Success:** seated on the nest's floor, flat within 2°, released, hand back at the carry height, within 30 s, and **never more than 50 N on the nest** (a damage limit for pogo pins and housings) |
| Observation and action | `insertion-v1-42d`, in the believed nest frame: joints, velocities and commanded targets, the hand's pose, its hand target, the **force and torque on the held module** (a wrist force-torque sensor, with noise), released, and the elapsed share of the budget. `insertion-v1-5d` at 20 Hz: a hand motion dx, dy, dz (up to 10 mm per step), a wrist turn (up to 0.05 rad) and **release** (above the action's midpoint; it cannot be undone). The actions drive the learned skill's **own compliant action layer** (the run's `env_config.yaml`, `configs/insertion_v2.yaml`): an admittance across the insertion axis; along it the target stops advancing into contact at 15 N and backs off above 30 N; a contact reflex at every physics step (500 Hz); a slow zone near the rim; a release that counts only within 3 mm of the nest's floor, then the cell's own release-and-retract at the cell's speed |
| Training | **pure PPO from scratch: no demonstrations, no cloning** (my decision, 2026-11-25). Round 2 (`configs/insertion_ppo_r2.yaml`): 2M steps per seed, 8 envs, network 256 × 256, learning rate 1e-4, 5 epochs, target KL 0.02, entropy 0.001, γ 0.995; a reverse start-height curriculum in training only (episodes start low over the nest and move up to the carry height as the policy succeeds), a potential-based keypoint progress reward and a small cost per step seated but not released. About 5.7–7.5 h per seed on a laptop CPU. Round 1 (from scratch, round 1's env) learned to hover and was stopped; three one-seed pilots came before round 2's seeds ([v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md)) |
| Checkpoint | each seed's final checkpoint of round 2 (`final_model.zip`), the rule fixed before training; round 2 is the last round (round 3 not used) |
| Files (sha256 prefix) | seed 0 `final_model.zip` `d9fec7fab3dbe8dc`, `final_vecnormalize.pkl` `8d3c7d4f41e80a47`; seed 1 `e60a447db03a532f`, `f0011da9541876cd`; seed 2 `ec6f929cfd0ff9e5`, `88ffc2b963f55c03`; `env_config.yaml` `0927ed7673849699` for all three (trained at 947bc4c; locked 2026-11-27) |
| Held-out result | one-shot `insertion_final_v1`, 600 unseen nests, run once at 50da97c (per seed 0 / 1 / 2, deterministic, binding): **596 / 600 / 598** (pooled 99.67 %); none over 50 N; every failure is a timeout: the policy did not find the hole (camera 1.5–2.7 mm off) and lifted the module back up; none was seated. The frozen force-guided search 483 (80.5 %), straight-down 292 (48.7 %; 277 over 50 N). **I1 met** (≥ 95 % per seed); **I2 met** (better than straight-down, p ≤ 1.6e-92 per seed); **I3 met on success** (not lower than the search's: 99.67 against 80.5 %, p ≤ 7e-30 per seed) **and missed on time:** median 6.30 against 8.70 s on the 1,444 pairs both complete, 27.6 % shorter against the 40 % bar; **I4 missed:** median peak nest force 15.3 N against the search's 12.7 N (largest 35.7 N). Stochastic (reported): 600 / 598 / 596; release on seated detection (side comparison): 597 / 600 / 598 ([v4_1_targets.md](v4_1_targets.md#the-insertion-one-shot-as-it-came-2026-11-27-run-once-at-50da97c-clean)) |
| Development | `insertion_dev_v1` (400 nests): 399 / 399 / 398, median 6.30 s, median peak nest force 15.3 N, none over 50 N; the search 330 (82.5 %), 8.7 s, 12.9 N |
| Limitations | **simulation only.** **Its own controller:** the learned skill runs on its compliant action layer (above) while the frozen search uses its 20 Hz force regulation on the module's force; the comparison is of the two whole skills, not of a policy on the search's controller. **Rigid grasp assist:** the fingers have no give (kept from v4.0 for consistency). **Clearances below 0.25 mm per side are not claimed** (the simulator's stiff contacts are trusted from 0.25 mm). About 3.4 s of every success is the shared release-and-retract at the cell's speed, which is why the time bar was out of reach. It presses a little harder than the search at the median. Contact forces are a simulator's estimate. In the cell: ~~*results pending (v4.1 Part III)*~~ *(corrected 2026-12-19: the results are in [results.md](results.md#the-cell-part-iii), v4.1's cell)* |
| Load | `from polypanda.evaluation.policies import load_run_policy; act = load_run_policy("runs/insertion_ppo_r2_seed1@final")` (then `action = act(observation)`). Evaluate it in **its own environment** (`evaluation/insertion.policy_env_config(run)`: the run's `env_config.yaml`, curriculum off): `uv run python scripts/evaluate_insertion.py --policy run:runs/insertion_ppo_r2_seed1 --set eval_sets/insertion_dev_v1.json` (final checkpoint by default); watch it: `uv run python scripts/view_insertion.py --actor run:runs/insertion_ppo_r2_seed1` |

## Open or close a tester's lid or drawer from any hand-over: v4.1 round 3 (`door_v3_ppo_r3_seed{0,1,2}`), recommended

| | |
|---|---|
| Task | v4.0's door task extended to the test cell's testers: open or close a **lid** (v4.0's sliding-lid family, drawn as tester lids) or a **drawer** that slides toward the robot, on a tester it has not seen, **handed over from anywhere** 3–35 cm above the handle, −8 to +20 cm radially, ±8 cm sideways, the wrist turned up to ±90° (`DoorV2Env`, task `door_v2`, `configs/door_v3_r3.yaml` as evaluated; [door_env.md](door_env.md#hand-over-starts-drawn-wide-v41)). Drawn per episode and not observed: the kind (lid or drawer; told apart by feel and the bar's look), slide direction and travel, friction, damping, springs and notches, handle place, latch speed, the tester's place and turn |
| Observation and action | as v4.0's round 5: `door-v2-50d` (its arm, a camera estimate of the handle with 1 mm error, finger contacts, its hand's travel since touching the bar, an estimated external force, the door-closed switch, latched signal and door-open switch) and `cartesian-v1-4d+gripper` at 20 Hz |
| Training | **a clone of a mixed teacher, then three PPO rounds** ([v4_1_targets.md](v4_1_targets.md#training-rules-1)). For each seed the teacher is its own v4.0 round-5 policy (itself trained by PPO) on the training episodes it succeeds on and the `feel_v2` script on those it fails (most drawers, awkward hand-overs); the seed is cloned from those demonstrations, warm-started from its round-5 policy (`door_v3_bc_r1_mix_seed*`). Then PPO, each round warm-started from the previous final checkpoint, 2M steps, 8 envs, learning rate 5e-5 → 1e-5, entropy 0.005, network 256 × 256: round 1 (`configs/door_v3_bc_ppo_r1.yaml`: lids and drawers, wide hand-overs), round 2 (`door_v3_ppo_r2.yaml`: 30 % of training on left-lid opens, slam margin 0.05 → 0.07), round 3 (`door_v3_ppo_r3.yaml`: 35 % of training on every open). About 1.2–2.8 h per seed per round |
| Checkpoint | each seed's final checkpoint of round 3 (`final_model.zip`); a fallback to round 2, fixed before round 3 trained, did not apply (no seed worse on D1 than in round 2). **`load_run_policy` and `evaluate_door.py` load the best checkpoint unless told `@final`** |
| Files (sha256 prefix) | seed 0 `final_model.zip` `ab14febf6d0ef6e7`, `final_vecnormalize.pkl` `5f23ca90f6cbbb8c`; seed 1 `7d1dd5b472c3d5e6`, `95bff4d11c141957`; seed 2 `f181629723fd7e86`, `05c7ce0580120be6`; `env_config.yaml` `c1abf1ac7e6c09f8` for all three (trained at 2aab903; locked at 00fec20) |
| Held-out result | one-shot `door_final_v2`, 400 unseen testers (200 lids, 200 drawers, half opens, half closes, wide hand-overs), run once at 00fec20 (per seed 0 / 1 / 2): **389 / 397 / 394** (pooled 98.33 %), worst kind × command cell 95 / 98 / 97 %, median 60 / 60 / 57 steps, median peak force 17 / 20 / 16 N, slams 1 / 4 / 0. `feel_v2` 394 (98.5 %, 145.5 steps, 21.6 N), `camera` 247 (61.8 %), `nominal` 133, the privileged expert 400. **D1–D4 all met:** ≥ 95 % per seed and ≥ 90 % in every kind × command cell; better than `camera` (p ≤ 2.2e-34 per seed); 0.17 points below `feel_v2` (p = 0.33 / 0.51 / 1.0) with 59.6 % fewer steps (59 against 146, 1,162 pairs); pooled median peak force 17.5 against 21.6 N (v4.0's door missed this bar); slams at most 1 % per seed ([v4_1_targets.md](v4_1_targets.md#the-door-one-shot-as-it-came-2026-11-27-run-once-at-00fec20-clean)) |
| Development | `door_dev_v2`: 390 / 397 / 393, kind × command worst 94 / 98 / 95 %, median 58–61 steps, median peak force 20.3 / 22.5 / 19.2 N, slams 4 / 7 / 2 (seed 1 above the 1 % bar on development) |
| Limitations | **simulation only.** Seed 1 slams most (4 of 400 one-shot, exactly at the 1 % bar; 7 of 400 on development). The fingers have no give (rigid grasp assist, as v4.0). Whether it still does v4.0's lids as well as v4.0's round 5 (D5, no forgetting) is ~~*pending*~~ *(corrected 2026-12-19: not fully; D5, reported: 373 / 387 / 391 of 400 on `door_dev_v1` against v4.0's 399 / 394 / 400, [v4_1_targets.md](v4_1_targets.md))*. In the cell: ~~*results pending (v4.1 Part III)*~~ *(corrected 2026-12-19: the results are in [results.md](results.md#the-cell-part-iii), v4.1's cell)*. Contact forces are a simulator's estimate; their size on hardware is not known |
| Load | `from polypanda.evaluation.policies import load_run_policy; act = load_run_policy("runs/door_v3_ppo_r3_seed1@final")`; evaluate: `uv run python scripts/evaluate_door.py --policy run:runs/door_v3_ppo_r3_seed1@final --set eval_sets/door_dev_v2.json` (the run's task picks `DoorV2Env`) |

## v4.1 development runs, not adopted

- **Insertion round 1** (`insertion_ppo_r1_seed{0,1,2}`): pure PPO from scratch on round 1's env, which I stopped at about 200–250k steps when every seed hovered above the nest, never touching it or releasing. Published without checkpoints: configs and validation history only.
- **Insertion round 2 pilots** (one seed each, training-stream validation only): `insertion_ppo_r2_pilot1_stopped_seed0` (stopped at ~300k, never released), `insertion_ppo_r2_pilot2_seed0` (1M steps, no-go: nothing seated in validation) and `insertion_ppo_r2_pilot3_seed0` (stopped by plan at ~520k: it learned the insertion, but its deterministic policy seated and did not release, which led to the release fixes). Pilots 1 and 3 have configs and validation history only ([v4_1_insertion_r1_rca.md](v4_1_insertion_r1_rca.md)).
- **Door clones:** `door_v3_bc_r1_seed{0,1,2}`, clones of `feel_v2` alone, 63 / 22 / 99 of 400 on `door_dev_v2` (they never let go of the bar); `door_v3_bc_r1_mix_seed{0,1,2}`, the mixed-teacher clones that round 1 started from.
- **Door rounds 1 and 2** (`door_v3_bc_ppo_r1_seed{0,1,2}`, `door_v3_ppo_r2_seed{0,1,2}`): 377 / 379 / 392 and 381 / 396 / 393 of 400 on `door_dev_v2`.

## Place a module into a tray pocket or the FAIL bin: v4.2 round 2 (`cell_place_r2_seed{0,1,2}`), recommended

*Written 2026-12-11 from the place lock and its one-shot ([v4_2_targets.md](v4_2_targets.md) section 4.1). Its run directories, `cell_place_r2_seed{0,1,2}`, are in the v4.2 model archive `polypanda-models-v4.2.tar.gz` (sha256 `9bee94a92aa53618efa866ba3cc2423c1ba43e0dc10e5e659e94075fd33c2c21`; `scripts/package_models.py --tag v4.2`).*

| | |
|---|---|
| Task | in the v4.2 test cell, carry a held keyed module from the aim to a free PASS or REWORK tray pocket (1 mm per side, 1.5 mm lead-in) or to the FAIL bin, set it down and let go (`CellPlaceEnv`, task `cell_place`; [v4_2_place_env.md](v4_2_place_env.md)). It starts from the cell's real hand-offs: the module as the speed-matched scripted unload and presentation leave it in the hand. Drawn per episode and not observed: the true pocket and tray pose (the camera's estimate is off by σ 0.8 mm), the module's true place in the hand, the neighbours in a partly filled tray. **Success:** seated by the cell's physical rule **and** the tray camera's call, released, hand back up, no neighbour knocked, tray force never over 50 N, within 15 s |
| Observation and action | `cell-place-v1-54d`, in the believed target frame: joints, velocities and commands, the hand's pose and its target, where the cell believes the module's bottom is, the in-hand belief, the wrist force and torque on the module, the robot's external force, the target kind, released, and the elapsed share of 15 s. `cell-place-v1-5d` at 20 Hz: dx, dy, dz (up to 10 mm per step), a wrist turn (up to 0.05 rad) and **release**, through the insertion's compliant axis-split action layer and the shared speed governor. A release counts only with the module's bottom believed within 5 mm of the pocket's floor (over the bin, believed inside its walls), then the cell's release-and-retract |
| Training | **pure PPO from scratch: no demonstrations, no cloning.** Round 2 (`configs/cell_place_ppo_r2.yaml` on `configs/cell_place_r2.yaml`, trained at `67074fb`): 1M steps per seed, 4 envs × 1024 steps, network 256 × 256, learning rate 1e-4 constant, 5 epochs, target KL 0.02, entropy 0.001, γ 0.995; a reverse start curriculum (training only); the release's noise under a ceiling that falls to std 0.05 by 600k; half the FAIL-bin training episodes draw a flipped hand-off (training only). Trained on 600 hand-offs of the speed-matched scripted unload (`data/handoff/cell_place_handoffs_train_v2.json`). 5.9–6.3 h per seed. Round 1 and its four pilots came before ([v4_2_place_r1.md](v4_2_place_r1.md), [v4_2_place_r2.md](v4_2_place_r2.md)) |
| Checkpoint | each seed's final checkpoint of round 2 (`final_model.zip`), deterministic. Round 2 is the last place round: round 3 was not used (my decision, 2026-12-04) |
| Files (sha256 prefix) | seed 0 `final_model.zip` `354ef438210851d2`, `final_vecnormalize.pkl` `d4e02a7b0a2c29dd`; seed 1 `25e17f30cf2a7748`, `8c35d139c3018c58`; seed 2 `f5b68d7087eb927d`, `ed618138e9cc8c6b`; `env_config.yaml` `3cd34fcb369098ad` for all three (trained at 67074fb; locked at dbf9f6d; `configs/cell_locks.yaml`, `place`) |
| Held-out result | one-shot `place_final_v1`, 624 episodes, run once at dbf9f6d (per seed 0 / 1 / 2, deterministic, binding), paired with the speed-matched fair script (624 / 624): **620 / 619 / 623**. Failures: seed 0 not seated 2, not released 1, damage 1 (55.8 N); seed 1 not released 3, not seated 1, damage 1 (50.1 N); seed 2 damage 1 (54.2 N). **P1 met** (at most 5 failures, and not significantly more than the script: 4 / 0, p 0.125; 5 / 0, p 0.0625, at the limit; 1 / 0, p 1.0); **P2 met** (paired median −1.45 / −1.50 / −1.55 s; medians 4.50–4.55 s against 6.10 s); **P3 missed** (p90 tray force 31.2 / 27.7 / 30.2 N against 16.4 N, 1.69–1.91 times). **Verdict: win / win / win.** Stretch `place_stretch_v1` (312, no bar): 297 / 293 / 308 against the script's 299 (seed 2 fails less often than the script, 3 / 12, p 0.035, uncorrected for three seeds), 1.55–1.65 s faster ([results.md](results.md#v42-the-test-cells-remaining-motion-jobs)) |
| Development | `place_dev_v1` (312): 305 / 311 / 312 against the script's 312; seed 0 7 / 0 (p 0.016), a development miss of P1; about 1.5 s faster; p90 tray force 1.72–1.98 times the script's |
| Limitations | **simulation only.** **Presses harder than the script (P3 missed):** 76 / 27 / 63 tray places over 30 N on the final set against the script's 1, and one module per seed over 50 N (counted as a failure). **Where it fails:** a release on a pocket wall's top, where the module rides up in the fingers so the interlock's believed height reads low and the module tilts on the edge; modules carried away unreleased; seed 0's deterministic release over the bin sits near the action's threshold. **Trained only on the scripted unload's hand-offs,** with the cell's belief within −0.11 to +0.14 mm of centre along the pads: the learned unload's round-2 hand-offs cost it 80 to 202 of 312 places in the place-gap replay. In the cell its in-hand input along the pads is clamped to that range (adopted on 2026-12-10 after the clamp missed its pre-registered bar), which still left a loss of 29 / 97 / 63 ([results.md](results.md#v42-the-test-cells-remaining-motion-jobs)). The fingers have no give (the rigid grasp assist, at torque scale 5). Contact forces are a simulator's estimate. In the cell (the v4.2 cell's six final shifts, seeds 0 / 1 / 2, its in-hand input clamped): 160 / 177 / 168 learned places succeeded; failures 8 not released and 1 over 50 N / 1 over 50 N / 1 over 50 N; p90 tray force 30.1 / 26.7 / 29.8 N against the fair cell's scripted place 17.4 N (1 / 1 / 1 over 50 N, the script none). Seed 0's left 4 modules fallen at the PASS tray, each cleared by an operator, and put 5 of its 9 tray places from hand-offs more than 3 mm off (seeds 1 and 2 had none). Into the FAIL bin, by the modules already in it, every place succeeded at every fill except seed 0's 4 of 6 into an empty bin. Swapped for its script (C5), the cell judges 67.4 / 69.4 / 62.8 per hour, so the v4.2 cell differs from it by −3.8 / −3.2 / +3.4: not shown on 6 shifts, every interval containing 0 (these cells are not affected by the disclosure of 2026-12-20). After a learned place the controller returns the arm to the carry posture (a fix of 2026-12-13, before the cell lock), which the policy itself does not do ([results.md](results.md#the-cell-part-iii-1)) |
| Load | on the development set, in its own run's environment (final checkpoint by default): `uv run python scripts/evaluate_place_policy_dev.py runs/cell_place_r2_seed1 --out <json>`. The one-shot sets run only through `scripts/evaluate_place_v42.py --one-shot`, which refuses to overwrite a result |

*Noted 2026-12-22, after the final results (descriptive; replays and a probe outside the repository; the card above is left as written):* seed 0's three misses into an empty FAIL bin in the final shifts (2 in its v4.2 cell, 1 in its pick-scripted cell) were modules held over the bin unreleased; in the two replayed, it never asked to let go once the interlock allowed it. In its own environment, on development hand-offs into an empty bin, the seed-0 place failed this way on all 3 hand-offs believed deepest in the fingers (belief z at or below −1.58 mm) and succeeded on all 29 at −1.45 mm or above; about 10 % of the final pool's lid and pneumatic hand-offs are at or below −1.5 mm. The threshold was found by looking at 5 failures in all ([results.md](results.md#the-cell-part-iii-1)).

## Pick a module from the belt for insertion: v4.2 round 3 (`cell_pick_r3_seed{0,1,2}`), recommended (seed 0 misses K2)

*Written 2026-12-11 from the pick lock, its one-shot and its stretch set ([v4_2_targets.md](v4_2_targets.md) section 4.2). Its run directories, `cell_pick_r3_seed{0,1,2}`, are in the v4.2 model archive `polypanda-models-v4.2.tar.gz` (sha256 `9bee94a92aa53618efa866ba3cc2423c1ba43e0dc10e5e659e94075fd33c2c21`; `scripts/package_models.py --tag v4.2`).*

| | |
|---|---|
| Task | at the v4.2 test cell's infeed, grasp the module the indexed belt has stopped at the pick point the right way round for its tester's keyed nest, lift it and hand it over in the carry posture, centred in the fingers (`CellPickEnv`, task `cell_pick`; [v4_2_pick_env.md](v4_2_pick_env.md)). It is told the commanded key direction and cannot see the rib. Not observed: the module's true pose and the camera's error. **Success:** held the right way round, upright within 5°, in the carry posture, within 20 s; a module tipped over 20° or pushed over 4 cm before it is held is knocked |
| Observation and action | `cell-pick-v1-47d`, in the commanded grasp frame: joints, velocities and commands, the hand's pose, its target and the turn still to make, the commanded key direction, the gripper's gap, state and force, the external force and torque on the robot, the elapsed share of 20 s. `cell-pick-v1-5d` at 20 Hz: dx, dy, dz (up to 10 mm per step), a wrist turn (up to 0.08 rad) and a **grip** command under the cell's interlocks (a 0.6 s grasp cycle, only with the hand around the module's height), through a compliant layer and the shared speed governor |
| Training | **pure PPO: no demonstrations, no cloning.** Round 1 (`configs/cell_pick_ppo_r1.yaml` on `configs/cell_pick_r1.yaml`, at `999b675`): from scratch, 1.5M steps, 4 envs × 1024 steps, network 256 × 256, learning rate 1e-4, 5 epochs, target KL 0.02, entropy 0.001, γ 0.995, the grip's log std under a ceiling falling to −3.0 by 600k; hover starts over the module in 30 % of training episodes; the camera error widened to the stretch level (training only); a centring cost of 1.5 per mm. Round 3 (`configs/cell_pick_ppo_r3.yaml` on `configs/cell_pick_r3.yaml`, at `18a858b`): **warm-started from each seed's round-1 final**, 1M steps, the learning rate falling linearly from 1e-4 to 0; centring 4.0 per mm, the height in the hand 2.0 per mm outside [−2.5, 3.5] mm (cap 5 mm), a time cost of 0.03 per step. 1.6–1.8 h per seed. Round 2 was not used: its fallback applied ([v4_2_pick_r1.md](v4_2_pick_r1.md), [v4_2_pick_r2.md](v4_2_pick_r2.md), [v4_2_pick_r3.md](v4_2_pick_r3.md)) |
| Checkpoint | each seed's final checkpoint of round 3 (`final_model.zip`), deterministic. Round 3 is the last pick round; its fallback to the round-1 finals, fixed before it trained, did not apply |
| Files (sha256 prefix) | seed 0 `final_model.zip` `f320f225b8c41825`, `final_vecnormalize.pkl` `014e8c83e668b9ae`; seed 1 `445e4232073746f9`, `ffbfb26c0033e697`; seed 2 `298da29ee430cb0d`, `8637c79d71e2a5c6`; `env_config.yaml` `432aacce1a714675` for all three (trained at 18a858b, each warm-started from its round-1 final trained at 999b675; locked at c780907; `configs/cell_locks.yaml`, `pick`) |
| Held-out result | one-shot `cell_pick_final_v1`, 300 episodes, run once at c780907 (per seed 0 / 1 / 2, deterministic, binding), paired with the speed-matched scripted pick: **300 / 300 / 300** held the right way round (the script 300), no knocks or wrong-way grasps (**K1 met**). The locked learned insertion from the grasps: **290** / 298 / 297 against 298 from the script's (**K2 missed by seed 0**: 9 / 1, p 0.022; met by seeds 1 and 2); the frozen search 253 / 252 / 254 against 255 (reported). **K3 met:** paired median −2.35 / −2.15 / −2.00 s (medians 4.65–5.05 s against 6.95 s). **K4 missed:** median peak force 19.98 / 20.33 / 20.23 N against 10.49 N (1.90–1.94 times). **K5 missed:** median offset in the hand 0.72 / 0.61 / 0.90 mm against the 0.3 mm bar (the script 0.52 mm). **Verdict: miss / win / win.** Stretch `cell_pick_stretch_v1` (300, no bar, run once at 5c5a7de): 261 / 129 / 187 held against the script's 300 ([results.md](results.md#v42-the-test-cells-remaining-motion-jobs)) |
| Development | `cell_pick_dev_v1` (200): 200 / 200 / 200 held; the learned insertion from the grasps 197 / 197 / 198 against 199 from the script's; −2.30 / −2.10 / −2.00 s; median peak force 1.91–1.94 times the script's; median offset 0.66 / 0.57 / 1.12 mm |
| Limitations | **simulation only.** **Seed 0's drawer grasps (its verdict a miss, K2):** it grips the drawer tester's modules low and tilted in the hand (TB median −2.02 mm against the script's −1.21 mm; the 6 drawer grasps it lost were tilted 1.0–1.3°), and the learned insertion fails from 10 of its 300 final-set grasps against 2 of the script's, 6 of them on the drawer. The cell runs it all the same, as the lock says. **Only the cell's module poses:** training kept the cell's feeder, which never turns a module a quarter turn on the belt. On the stretch set seed 1 holds none of the quarter-turned modules (0 of 82 and 0 of 75), seed 2 52 of 157, and seed 0 holds them but grips 39 the wrong way round. **About 1.9 times the script's median peak force** (at the env's 20 N soft limit) and **not better centred** than the script. Seed 1's lid grasps sit at +3.0 mm in the hand on development, near the height band's top (+3.5 mm). The fingers have no give (the rigid grasp assist, at torque scale 5). Contact forces are a simulator's estimate. In the cell (the v4.2 cell's six final shifts, seeds 0 / 1 / 2): first tries missed 0 / 2 / 2, every one on a module the scanner could not read; recovered by the second try 0 / 0 / 2; cleared by an operator 0 / 2 / 0 (failed tries by kind: not held 0 / 4 / 2, none knocked); unreadable modules, which training never showed, held 2/2, 0/2, 2/2. The learned insertion seated 94.9 / 91.0 / 92.1 % first time from its grasps, against 98.9 / 99.4 / 91.6 % from the scripted pick's on the same shifts: seed 0's gap (its verdict a miss on K2) shows in the cell, but seed 1's is the largest, with 26 insertions failed over 50 N in its v4.2 cell and none over 50 N in the cell with the script's pick (1 failure in all). Swapped for its script (C5), the cell judges 59.1 / 71.1 / 63.8 per hour, so the v4.2 cell differs from it by +4.5 / −4.9 / +2.4: not shown on 6 shifts, and for seed 1 it costs the cell (paired 95 % interval −8.95 to −0.68). For seeds 0 and 1 the pick-scripted cells plan one or two drives with svf's fallback (disclosed 2026-12-20): if that lowered their rates, those two seeds' differences would read high, and seed 1's true cost would be larger, not smaller ([results.md](results.md#the-cell-part-iii-1), the note of 2026-12-20) |
| Load | on the development set, in its own run's environment, with the downstream insertion: `uv run python scripts/evaluate_pick_policy_dev.py runs/cell_pick_r3_seed1 --out <json>`, from the main checkout (the downstream insertion loads `runs/insertion_ppo_r2_seed0` by its relative path). The one-shot sets run only through `scripts/evaluate_pick_v42.py --one-shot`, which refuses a policy that is not its lock's |

*Noted 2026-12-12 (my decision; the card above is left as written):* in the cell, a pick that is not held is let go and tried once more, then an operator clears the module. I kept this rule unchanged. The one-shot set's 300 of 300 does not show how the pick fares on a module it has just knocked, which its training never showed. In the void first development stage (diagnostic only, not a result) the second try recovered none of 5 first-try misses, 4 of them knocked drawer modules (`docs/v4_2_cell.md` section 17 on `v42-cell`). The final shifts' count belongs in "In the cell" above.

*Corrected 2026-12-18 (`docs/v4_2_cell.md` section 20 on `v42-cell`; the note above is left as written):* the void stage's second tries are no evidence about knocked modules. The controller gave every second try no tester, the input of an unreadable module's pick, so the learned pick's second try was not the task it was trained on; section 17's explanation (a knocked module is outside the policy's training) is withdrawn. Since `2faa0e4` the second try is for the tester the first try was for. Only the final shifts' count shows how the second try fares.

*Noted 2026-12-22, after the final results (a cell bug, not the policy's; the card above is left as written):* the cell recorded a learned pick's in-hand belief when the grasp assist locked, 0.6 s after the policy's close command, not when the fingers closed. The pick is still moving the hand then, so the belief is off by that travel (4.9–13.1 mm along the fingers in a replay of one seed-0 shift). It reached a place only for the 8 unreadable modules sent to the FAIL bin, which all landed, so it does not change any outcome or verdict; it inflates the report's descriptive hand-off error table ([results.md](results.md#the-cell-part-iii-1), the disclosure of 2026-12-22).

## Unload from the nest: v4.2, not learned

No learned unload was locked, so there is no card; the v4.2 cell unloads with the speed-matched compliant pull (200 of 200 on `unload_dev_v1`, 5.95 s). Round 2 locked nothing (seed 1 missed U1 on development, 192 of 200). Round 3, the last, trained no seeds: its second and final one-seed pilot was NO-GO on its gate's hand-off centring items (median |z| along the fingers 3.020 / 1.691 mm against 3.0 mm; median |x_b|, the cell's belief along the pads, 1.687 / 2.865 mm against 0.5 mm; probes A / B), though on those training-stream probes it unloaded 100 of 100 (probe A, 1.5 s faster than the script, paired median) and 30 of 30 (probe B, the drawer). Its runs are not for use ([v4_2_unload_r3.md](v4_2_unload_r3.md) sections 14 and 15).

## Present a module to the vision camera: v4.2, not learned

The learned presentation was stopped on 2026-12-09 after three one-seed pilots, none a go, all judged on training-stream episodes only (best validation 4 of 60, pilot 2; 0 of 200 on the probe for each pilot's final checkpoint). No round was spent and no set was read. The v4.2 cell presents with the speed-matched script (100 of 100 on `present_dev_v1`, 3.85 s). The pilots' runs (`cell_present_r1_pilot_seed0`, `cell_present_r1_pilot2_seed0`, `cell_present_r1_pilot3_seed0`) are not for use ([v4_2_present_r1.md](v4_2_present_r1.md)).

## Choose which tester to serve next, and what to load there: v4.3 (`cell_scheduler_r2b_seed{0,1,2}`)

- **What it does:** at each decision point of the test cell (the robot free, a tester's state changed), picks the tester the robot serves next and what it loads there ([v4_3_plan.md](v4_3_plan.md) section 4). One scheduler per training seed for every cell; the cell's motions are the locked skills.
- **Observation, action:** what a real cell controller knows, with each tester's expected visit time from the cell's Timing (`scheduling/observation.py`); a discrete choice, invalid choices masked to the env's fallback (`environments/cell_scheduler.py`). Pure PPO, no demonstrations, no initialisation from a rule.
- **Checkpoints:** for each seed, the **average of six late checkpoints** of its last round, round 2b: the equal-weight mean of the network weights at 2.5, 3, 3.5, 4, 4.5 and 5 M steps (`averaged_model.zip`, loaded with `@averaged`). It is not the final checkpoint. As `configs/scheduler_locks.yaml` locks it: seed 0 `8460777de9f25dc0` / `d24560f4e934af71`; seed 1 `7a2b8c469f279dc4` / `9bb3c01efaa14e88`; seed 2 `a21a1acae66a652a` / `0d6d0f482e407942` (model / normalization, as the one-shot recorded them).
- **Judged** in the cell model on the final set, each cell against its own bar (the best of seven candidate rules on the development set, fixed before training); binding: no cell worse, the win pooled ([v4_3_targets.md](v4_3_targets.md) section 5.3, decided by the user on 2026-12-19): S-45 **miss / miss / miss**, S-v43 **tie / miss / tie** (seeds 0 / 1 / 2; a miss if S1 or S3 fails in any cell, a win if S1 and S3 hold in every cell and S2 and S3 pooled over the cells, otherwise a tie).
- **In the physics cell** (the all-RL cell): C1 (faster than the fair scripted cell) met by every seed; **C2 (no more modules untested) missed by seeds 1 and 2** (4 and 2 against 0); C6 a gap for seeds 0 and 2 (−9.4 / +1.9 / −4.6 % against the v4.2 cell under svf; 6 shifts of 30 modules, seeds 3001–3006).
- **Training:** 10 M decisions per seed: 5 M in round 1, then 5 M in round 2b from that policy, with a learning rate falling from 3e-4 to 1e-6. Round 2b was chosen after round 1's development readings. A 64 × 64 network. Trained on 13 cells: the seven it is judged on and six leave-one-out cells.
- **It does not beat hand-written rules.** Averaged over the seven cells of the final set, it is behind the bars, by 0.32–0.47 % in S-45 and 0.13–0.15 % in S-v43. In S-v43 the rule `svf-bat`, which was not a candidate for the bar, is faster in every cell, by 0.67 % on average, but it skips about 0.30 retests a shift, more than the target allows.
- **Scope and limitations:** simulation only. Judged on the seven evaluation cells, with shifts of 30 and 40 modules (trained on 20 to 60; 120 tried on the stretch set, no target). S-v43, with its longer tests, false fails and retests, exists only in the model. Not tested on visit times outside these cells, or with other than three testers.

Use it with the v4.3 test cell's `scheduler="policy"` (`control/cell_scheduler.py`), on a cell whose Timing file is the cell lock's ([v4_3_targets.md](v4_3_targets.md) section 7). Its run directories, `cell_scheduler_r2b_seed{0,1,2}`, and the raw-observation ablation's, `cell_scheduler_raw_r2b_seed0`, each with its averaged policy and normalization, are in the v4.3 model archive `polypanda-models-v4.3.tar.gz` (370.0 MB, sha256 `515dc8b51f2daa19923ed557f20f609c12e8f2020eb06edd001c709be29d1c70`; `scripts/package_models.py --tag v4.3`).

## v4.2 development runs, not adopted

- **Place round 1** (`cell_place_r1_seed{0,1,2}`, 1M steps at `de50ac7`): 100 / 100 / 95 of 100 fresh training-stream episodes. Seed 2 stopped at about 937k steps, most likely when the WSL VM went down; its round-1 policy is its 900k checkpoint (my decision), and it lost every flipped bin hand-off. Before it, four one-seed pilots (`cell_place_r1_pilot{1,2,3,4}_seed0`), and before round 2 its pilot (`cell_place_r2_pilot_seed2`).
- **Pick round 1** (`cell_pick_r1_seed{0,1,2}`, 1.5M steps at `999b675`): the warm start of rounds 2 and 3. On `cell_pick_dev_v1` 200 / 200 / 200 held, the learned insertion from the grasps 183 / 196 / 195 against 199.
- **Pick round 2** (`cell_pick_r2_seed{0,1,2}`, 1M steps at `18906e4`): not used. Its fallback applied: seed 1's final missed K3 (+0.85 s against the script) and its grasps inserted 171 of 200 against round 1's 196. Its pilots: `cell_pick_r2_pilot_seed0`, `cell_pick_r2_pilot2_seed0`.
- **Pick round 3 pilots** (`cell_pick_r3_pilot_seed1`, a no-go at its final checkpoint only; `cell_pick_r3_pilot2_seed1`, a go after the learning rate was decayed).
- **The unload** (none locked): round 1, `cell_unload_r1_pilot_seed0` (one seed, 1M steps; 125 of 200 on `unload_dev_v1`); round 2, `cell_unload_r2_seed{0,1,2}` (2M steps; 198 / 192 / 198 of 200 on development, seed 1 missed U1), after its pilots `cell_unload_r2_pilot_seed0` and `cell_unload_r2p2_pilot_seed0`; round 3, the pilots `cell_unload_r3b_pilot_seed0` and `cell_unload_r3b2_pilot_seed0` (4M steps each, both NO-GO), no seeds trained. Pilot 2's first launch, stopped at about 1.5M steps by my noon cut-off of 2026-12-11, is not a reading; pilot 2 is its rerun from scratch, and the stopped run's partial directory is in the pre-release `archive-2026-12-11` ([v4_2_unload_r3.md](v4_2_unload_r3.md) sections 12-13).

## Pilots and failed attempts

| Run | Outcome |
|---|---|
| `reach_ppo_pilot_seed0` | task v1 (episodes ended on success): reached all targets, held only 14.5 % |
| `reach_sac_pilot_seed0` | first SAC pilot, 100k steps |
| `grasp_ppo_pilot_seed0` | no curriculum: learned to close the fingers, never to lift (0 %) |
| `transport_ppo_pilot_seed0`, `transport_ppo_v2_seed0` | plain PPO transport: 0 %, sank the cube onto the table, then lost grip |
| `place_stack_v3gate1cm_seed*`, `place_stack_v3check1cm_seed*`, `place_stack_v3centring_seed*` | three stacking v3 attempts stopped at 0.3–0.5M steps with about 0 % validation (an unbounded centring cost). Published without checkpoints or metadata: their configs and validation history only |

The failures are documented in the task pages and kept so every reported number can be reproduced.
