# v4.2: the presentation skill's environment (`cell_present`)

*Built on branch `v42-present-env` (from main `f17796f`), 2026-11-30 to 2026-12-01, for [v4_2_plan.md](v4_2_plan.md) section 4.4 and [v4_2_targets.md](v4_2_targets.md) section 4.4 (V1, V2), after the place, pick and unload envs ([v4_2_place_env.md](v4_2_place_env.md), [v4_2_pick_env.md](v4_2_pick_env.md), [v4_2_unload_env.md](v4_2_unload_env.md)), whose structure it copies; handed over and finished 2026-12-08 after merging main (`6f61c9e`: the place's rounds and lock, the unload's env and sets). **Build and test only: no training round, no evaluation set drawn** (section 9 proposes the distribution and round 1 for the targets' amendment; nothing is drawn until the user approves it). The episodes used here are the training hand-off pool, the fair baselines' development stream (`[20261210, i, k]`) and fresh streams of their own, never an evaluation set. Raw results: `results/v4/v42_present_env/`. Rates have Wilson 95 % intervals; times are median / p90 / max.*

## 0. The short version

- **The environment** `cell_present` (`environments/cell_present.py`, `CellPresentEnv`): the test cell's own scene; the module in the hand as the speed-matched unload leaves it (a pool of the cell's real hand-offs), the robot driven to the vision station's stop; the policy swings the base, turns the wrist, nudges the hand's height (±8 mm) and asks for the image. It sees the arm, the cell's belief of the module's place in the hand and where that belief puts the label in the camera's window, never the true pose or the image. The cell's capture limit (0.02 m/s) and the shared speed limits bind it as they bind the script.
- **Success = V1 with the user's condition** (2026-12-01), the same rule for the script and a policy: the image within 8 s with the hand under the capture limit, **the rule's window at least 98 % on the module's front with the whole label and the largest mark inside it**, no finger over the front, **the cell's own inspection rule reads the label on the rendered, noisy image**, the module held and the hand level at the carry height. Training judges by a geometric proxy (a ray per window pixel) that agrees with the rendered rule in **300 of 300** perturbed presentations; the rule alone read a label in all 300, 192 of them without the label in view (section 3).
- **The script match** (section 4): the env's scripted presentation through its step loop and the cell's own `TestCellController.present`, speed-matched, on 100 training hand-offs and the fair baselines' own 100: **200/200 success in both, the same time in all 200** (3.85 s from the vision stop; 5.10 s slot time, the targets' figure), the same hand speed at the image (13.51 mm/s). **Re-run after merging main: every row identical.**
- **Live in the cell:** `PolicyPresent` runs the env live in the present slot; the equivalence test (bit-identical observations, actions and outcome) passes, with the other three skills' (70 passed, none skipped).
- **The hand-off pools are current** (section 7): the training pool's 600 unloads are exactly the place's current (v2, speed-matched) training unloads. Nothing to remake.
- **Smoke PPO** (4,096 steps, round 1's fixed-episode validation): end to end at 72 steps/s, 0.86 GB. Round 1 (500k provisional) would take about 1.5-2.5 h per seed.
- **For the user** (section 9): the sets' distribution (each set its own speed-matched unload pool, one hand-off per episode, spawn key 0x91A3), the stretch (the module's place in the hand ±4 mm, ±2°, the belief following: the script 80/100 there, 100/100 on a dev-like stream), round 1 (committed, not trained), and **an honest expectation stronger than the targets' "a tie": V2 cannot be met under the shared limits** (every presentation is a 240° swing on a 2.09 m arc; the time-optimal move saves 0.15 s and the capture wait at most 0.25 s, about 0.40 s in all against the 0.5 s bar). Seven decisions, 9.9.

## 1. What was built

| File | What |
|---|---|
| `src/polypanda/environments/cell_present.py` (new) | `CellPresentEnv`, its config `CellPresentConfig`, `ScriptedPresentPolicy` (the cell's speed-matched presentation as a policy of the env), `STRETCH` (the proposed stretch's widening) |
| `src/polypanda/perception/presentation.py` (new) | `PresentationView`: what the vision camera sees of the held module, by ray casting (the premise, the geometric label call) |
| `src/polypanda/evaluation/cell_present.py` (new) | `run_actor`, `CellScript` (the cell's own `TestCellController.present` from the env's start), `summary`, `wilson` |
| `scripts/evaluate_cell_present.py` (new) | `reproduce` (section 4) and `agreement` (section 3) |
| `scripts/make_cell_present_handoffs.py` (new) | the hand-off pools (section 7): from the speed-matched unload, or converted from the fair baselines' chain states |
| `scripts/make_cell_present_sets.py` (new, **refuses to draw a set until approved**) | the proposed sets of section 9; `--preview` draws set-like streams from other seeds |
| `probes/pp_preview.py`, `probes/pp_bound.py`, `probes/pp_speed.py` (new) | the script on set-like streams and the stretch candidates (9.5); the fastest presentation the limits allow (9.8); speed and memory (section 6) |
| `configs/cell_present_v1.yaml`, `configs/cell_present_ppo_smoke.yaml` (new) | the task's config (the defaults, written out; a test checks it), the smoke run |
| `configs/cell_present_r1.yaml`, `configs/cell_present_ppo_r1.yaml` (new, **proposed, not trained**) | round 1 (9.7) |
| `data/handoff/cell_present_handoffs_train_v1.json`, `..._fairdev_v1.json` (new) | the training pool (600) and the script-match pool (300) |
| `tests/test_cell_present.py`, `tests/test_present_sets.py` (new) | section 8 |
| **Hooks in shared files** | `environments/tasks.py`: the task `cell_present` registered. `control/cell_actors.py`: `PolicyPresent.begin` hands the env the cell's in-hand belief, and its record keeps `label_seen`, `premise`, `capture_speed`. `training/fixed_eval.py`: the presentation's validation cells (per tester), for round 1's fixed-episode validation. Nothing else in shared code changed |

## 2. The environment

### 2.1 Scene, episode, start

- **Scene:** the test cell itself (`simulation/test_cell.TestCell`: the dressed hall, the planned testers, the vision station's camera and lights) with the v4.2 options (real tray pockets, the grasp assist at torque scale 5, decision 5) and the proposed speed limits with the capture limit (0.02 m/s at the image) on the env's controller. It is the scene the fair baseline's presentation was measured in (`probes/bl_present.py`, `probes/fs_present.py`). Live (`CellPresentEnv(cfg, scene=cell)`), the cell's own scene and governor.
- **An episode** (`draw_episode`, replayed exactly with the reset option `episode`): a **hand-off** from a pool of the cell's real states (section 7): a module seated in tester A, B or C, unloaded by the speed-matched compliant pull aimed at the camera's estimate (torque scale 5), as the fair cell's upstream. Per entry: the module's pose in the hand (the weld as the unload engaged it), the fingers, the tester, and **the cell's belief of the module's place in the hand** (the unload grasp's, `control/sensing.InHand`). Optionally (the stretch; off by default) its place in the hand **widened**: shifted along the pads and in height by up to `hand_shift`, tilted about the fingers' closing axis by up to `hand_tilt` (`belief_follows`: the cell's belief moves with it). Every module carries a label (a missing label could never be seen: the presentation shows the face, the inspection judges it).
- **The start** (`setup`, then the cell's rail drive, then `_begin`; the live start `begin_live` is the same `_begin` after `PolicyPresent`'s drive): the robot at the tester's rail stop in the carry posture facing it, the module in the hand as the unload left it, settled 10 control steps; then the cell drives the rail to the vision station's stop (the rail is the cell's motion command, plan section 1; `TestCellController.present` drives first too). **Time is counted from the vision stop.** The testers stand at -90°, the vision station at +150°: every presentation swings the base **240°** (the short way, 120°, would take the base joint past its ±165.6° limit at 180°) and turns the wrist about 90° (the module's front from the rib, either way round).

### 2.2 Observation (44 numbers, `cell-present-v1-44d`), in the station frame

x out from the base axis towards the vision station's point, z up; the origin the presentation point (the station's point at the carry height).

| Group | Size | What |
|---|---|---|
| Arm | 21 | joints, velocities, joint commands |
| Hand | 10 | TCP position and rotation (6-D); the commanded base swing still to go (sin, cos) — *since 2026-12-08 (section 11, schema `cell-present-v2-44d`): the commanded base swing and wrist turn still to go along the joints' legal path, rad / π* —; the commanded height offset |
| The believed front | 4 | from the cell's in-hand belief and its own kinematics: the front's yaw off the camera's bearing (sin, cos), the believed label-and-mark layout's centre in the rule's window (window half-sizes, clipped at ±3) |
| The in-hand belief | 5 | the module's centre in the TCP frame; the rib's direction from the closing direction (sin, cos) |
| Speed, time | 2 | the hand's speed (the capture limit's measure); the share of the budget used |

Not observed: the module's true pose in the hand, the image.

### 2.3 Action (`cell-present-v1-4d`)

- **swing** (the base joint) and **wrist** (joint 7): up to 0.08 rad per step each (1.6 rad/s: the speed-matched scripts' joint speed at the full limits);
- **height**: the hand's height off the carry height, up to 4 mm per step, within ±8 mm (the slot's contract: the hand at the carry height within 1 cm);
- **capture** (above 0: take the image).

The hand stays level and, with no height offset, in the carry posture (joints 2-6 kept): the presentation's own motion, as `TestCellController.present` makes it (one joint move of the base and the wrist). The shared speed governor runs on the env's controller (live, the cell's). **The capture interlock:** the image is taken only when the cell believes the label-and-mark layout is in the window (its belief, at the commanded pose); otherwise the request is ignored and counted. **A capture is the cell's:** it waits until the hand is slower than the capture limit (at most 1 s, `TestCellController.capture_wait`), then takes the image; the episode ends there.

### 2.4 Success and failures (V1; the same rule judges every actor)

Success, all of:
- the image taken within the budget (**8 s from the vision stop**, proposed: the script takes 3.85 s) with the hand under the capture limit;
- **the inspection's premise** (`perception/presentation.PresentationView`, the user's condition of 2026-12-01): the rule's window on the module's front (**at least 98 %** of its pixels), **the label and the largest red mark wholly inside it**; no finger over the front (`front_held`, the cell's check);
- **the label seen**: by the cell's own inspection rule on the rendered image with the cell's imaging noise (`judge="render"`: evaluation and validation), or by the geometric proxy (`judge="proxy"`: the label's white share in the window from the ray cast, with the lighting limit; training's, no renderer needed); the outcome reports both whenever the image is rendered;
- the module still held, the hand level (within 5°) at the carry height (within 1 cm): the slot's contract.

Failures: `not_captured` (no image by the budget), `over_time`, `blurred` (over the capture limit at the image), `front_held`, `off_front` (the premise fails), `label_not_seen`, `dropped`, `non_finite`, `hand`.

### 2.5 Reward (proposed; `PresentRewardConfig`), from geometry (the truth)

| Term | Value | Why |
|---|---|---|
| swing, turn, layout | potentials: 1 per rad of the module's bearing about the base off the station's; 1 per rad of the front's yaw off the camera's bearing; 0.5 per window half-size of the layout off the window's centre (capped at 2) | shaping towards the presentation pose |
| success | +10 | V1 |
| failure | -5 | a failed image, or none by the budget |
| time | -0.01 per control step, the capture's wait included | V2: faster |
| action | -0.001 × \|swing, wrist, height\|² | smooth |

The potential terms are potential-based (they do not change the best policy).

***Amended 2026-12-08 (section 11):** the swing and turn potentials now measure the base swing and the wrist turn still to go along the joints' legal path. As first built they used the wrapped bearing and yaw, which trapped round 1's pilot.*

## 3. Why the cell's rule alone cannot judge a presentation, and the proxy

The cell's inspection rule (`perception/inspection.py`) reads only colours inside a central window of the vision camera's image (36 % across, 42 % up) and calls a label when at least 8 % of the window is white. It assumes the robot shows the module's front at the pose the cell computes, so the window lies on the front, clear of the fingers, the palm and the background. Off that pose the window fills with a white finger or the robot's white links and the rule reads a "label" with no label in view: a module with no label would pass. Hence the user's condition (2026-12-01): the premise (the window at least 98 % on the front, the label and the largest mark wholly inside) for the script and the policy alike. The targets quote 482 of 492 perturbed poses read as "label seen" without the label wholly in view; that sweep was run during the build and its rows were not kept. **Re-measured on the committed code** (`scripts/evaluate_cell_present.py agreement`, 300 presentations: the scripted pose moved per episode, half a little, half widely, captured through the env with the interlock off; `results/v4/v42_present_env/agreement.json`):

| 300 perturbed presentations | small (150: swing σ 0.15°, wrist σ 3°, height σ 2 mm) | wide (150: swing ±1.5°, wrist ±25°, height ±8 mm) |
|---|---|---|
| The cell's rule alone reads "label" | **150** | **150** (white 8-19 % of the window) |
| The premise holds (window ≥ 98 % on the front, label and mark inside) | 93 | 15 |
| ... where it fails: label or mark not wholly inside / front under 98 % | 47 / 27 (of 57) | 121 / 124 (of 135) |
| Success (premise, rule, capture limit, contract) | 93 | 15 |

- **The rule alone read a label in all 300, 192 of them without the label wholly in view** (the targets' 482 of 492 from the build session's sweep says the same). Without the premise, any pose near the camera "passes".
- **The geometric proxy agrees with the rendered rule (with the premise) in 300 of 300 (98.7-100 %)**: 108 seen by both, 192 by neither, none by one only. Training can judge by the proxy (no renderer, about 30 ms a look instead of about 120 ms for a render, section 6) without teaching a policy anything the evaluation would not reward. The proxy's lighting limit (`max_face_deg` 45°, fitted to renders during the build) never decided a case here (the faces stayed within 27°).
- **The margin is small:** even the small perturbations (σ 0.15° of swing, 3° of wrist, 2 mm of height) lose the premise in 57 of 150 (38 %), mostly by taking part of the label out of the window. The script's own pose sits inside it (section 4: 200/200), but section 9.4 shows how little the module's place in the hand may move before the window's top rows leave the front.

`tests/test_cell_present.py` keeps one case: swung 3° past the camera, the rule reads a label in the robot's white links, the premise fails, the presentation fails (`off_front`).

## 4. The speed-matched scripted presentation in the env, and the match

**Two scripted actors, both judged by the env's rule:**
- `CellScript` (evaluation/cell_present.py): **the cell's own** `TestCellController.present`, speed-matched (`fast_scripts`), realistic sensing, run on the env's scene from the env's start, then `capture_wait`, judged by the env (`outcome(captured=True)`, its clock started at the vision stop).
- `ScriptedPresentPolicy` (environments/cell_present.py): the same presentation **as a policy of the env**, from the observation alone, through the env's step loop and action layer: one joint move of the base and the wrist to the pose the cell computes from its belief, at the fast profile (the presentation's 0.95 share of the limits), no fixed stop (the speed-matched `present_settle` 0), then the capture (the env waits for the capture limit, as the cell does). It is also the env's `standin_policy` (the equivalence test's actor).

**100 + 100 episodes** (`scripts/evaluate_cell_present.py reproduce --fast`): the training pool's first 100 hand-offs, and the fair baselines' own 100 (`cell_present_handoffs_fairdev_v1.json`, `i` 0-99), each with its own imaging-noise seed (`[20261279, k]`). `results/v4/v42_present_env/reproduce_train.json`, `reproduce_fairdev.json`.

| 100 presentations each | The env's script (step loop) | The cell's own | The fair baselines, recorded (`fs_present.py`) |
|---|---|---|---|
| Training pool: success | **100/100 (96.3-100 %)** | **100/100** | |
| Fair baselines' stream: success | **100/100 (96.3-100 %)** | **100/100** | 100/100 labels seen |
| Time from the vision stop | 3.85 / 3.85 / 3.85 s | 3.85 / 3.85 / 3.85 s | |
| Slot time (with the rail drive: 0.25 s from B, 1.25 s from A and C) | 5.10 s median | 5.10 s median | **5.10 s** (the targets' figure), the same in 100/100 |
| Capture wait; hand at the image | 0.25 s; 13.51 mm/s | 0.25 s; 13.51 mm/s | 0.25 s; 13.51 mm/s, the same in 100/100 |
| Premise, proxy, rendered rule | 100, 100, 100 | 100, 100, 100 | |

**Pairing:** the same success in 200/200, **the same time in 200/200**, the same hand speed at the image (difference 0.0), the final joint commands within 4.4e-08 rad. **The env's step-loop script is the cell's presentation exactly** (unlike the unload's and the pick's env scripts, 0.15 s slower for their action caps: the presentation's caps are the speed-matched joint speed itself).

**After the merge with main (2026-12-08):** both runs repeated on the merged code: **every row identical** (200 of 200, every field but the wall time). Main changed nothing the presentation uses (control layer, cell, perception, sensing); its later work (the place's rounds, the unload env and its sets) does not reach this env.

## 5. Live in the cell's present slot, and the equivalence test

- **`PolicyPresent`** (control/cell_actors.py) builds the live env from a run's `env_config.yaml` and checkpoint (`--present run:<path>[@final]`, `slots={"present": ...}`), drives the rail to the vision stop, and hands over the module, the arm's command, the grip and **the cell's belief of the module's place in the hand** (with realistic sensing; without, the env takes the truth, as the cell's own presentation then does). The env takes its image at the end of its episode (the cell's capture wait, then its judgement); the cell's own image follows as for any actor.
- **Equivalence** (`tests/test_cell_actors.py::test_a_skills_actor_through_its_live_env_is_its_envs_episode[present]`): from the same start, the actor in the present slot through a live env on the same scene and the env's own episode give **bit-identical observations, actions and outcome**, with the speed governor in the loop. **It passes** (all four skills' cases run since the merge: 70 passed, none skipped).
- **A slot run** (`tests/test_cell_present.py`): `PolicyPresent` running the env's script in a `TestCellController`'s present slot from a real hand-off: the slot's contract before and after, the env's judgement a success, the cell's capture wait already done (0 s), the cell's own image sees the label.

## 6. The smoke run, speed and memory

`configs/cell_present_ppo_smoke.yaml`: PPO for 4,096 steps in one process (1 env, `dummy`), the insertion round 2's PPO settings, one validation of 2 fixed training-stream episodes (`eval_fixed_episodes`, round 1's validation, judged by the rendered rule). Run 2026-12-08 on the merged branch, detached in WSL under `/usr/bin/time -v`, the machine shared (two other trainings and other projects, load about 9 on 16 cores). `results/v4/v42_present_env/smoke.json`, `speed.json`.

| | |
|---|---|
| Ran end to end | yes: VecNormalize, rollouts and updates, the fixed-episode validation with the presentation's cells (`eval/cells.jsonl`), checkpoints, `final_model.zip`, `metadata.yaml` (`cell-present-v1-44d`, `cell-present-v1-4d`) |
| Throughput (PPO's own count, updates and validation included) | **72 steps/s** (4,096 in 57 s; 64 s with start-up) |
| Peak memory (the training process) | **0.86 GB** |
| The env alone (`probes/pp_speed.py`, random actions, the training config) | **9.4 ms per step** (92 steps/s with resets); a reset 0.23 s (the settle and the rail drive); build 1.4 s; **0.71 GB** |
| A judgement | the ray cast 33 ms, a render 118 ms (on the loaded machine) |

The untrained policy never takes an image (the interlock ignored its capture requests: every episode `not_captured` at 160 steps), as expected: nothing here says anything about learning.

**Estimate per seed.** Round 1's 4 subprocess envs at about 9-10 ms per step, as the unload's (whose estimate was 60-90 steps/s on this shared machine): **about 1.5-2.5 h for the provisional 500k steps**, at about 2.5-3 GB (4 env processes of about 0.7 GB and the learner). Validation (60 episodes every 50k, one render each) adds a few minutes.

## 7. The hand-off pools, and whether they are current

- **Training pool** `data/handoff/cell_present_handoffs_train_v1.json`: 600 hand-offs (none skipped), seed 20261220, digest `761838c22052`, made by `scripts/make_cell_present_handoffs.py` with the **speed-matched** compliant camera-aimed unload under the proposed limits (`FastScripts()`, `probes/fs_common.limited`, `probes/fs_chain._unload`), realistic sensing, torque scale 5; the state **before** the presentation. Testers A/B/C 199/208/193.
- **Script-match pool** `..._fairdev_v1.json`: 300 (none skipped), the fair baselines' own chain states (`results/v4/v42_fair_baselines/seatcheck/chain_{0,150}.json`, setting `chosen`: the speed-matched scripts at 0.95 of the limits, no slow final approach), digest `db741af73461`. Not an evaluation set.

**Are they current? Yes.** The place's training hand-offs now come from the speed-matched unload (`cell_place_handoffs_train_v2.json`, seed 20261220, at `8d03794`; v1 was phase 1's slower unload), and so does this pool: checked entry by entry, **all 600 hand-offs have the place's v2 unload exactly** (the same tester, unload time, peak force, belief and belief error in 600 of 600; the module's pose in the hand differs by at most 1.1 mm because the place's pool stores it after the presentation's swing). Against the place's v1 pool (phase 1's unload) none match. The fair-dev pool is the fair baselines' final (seat-check) chain, the same speed-matched upstream. **Nothing to remake.** The unload's own env script (`ScriptedUnloadPolicy`, 0.15 s slower for its action cap) is not the upstream of any pool; the cell's speed-matched unload is, as for the place.

## 8. Defaults unchanged; tests

- **Nothing in v4.1's or the fair cell's code paths changed**: the shared-code changes are the task's registration, `PolicyPresent.begin` (used only when a run is named; `ScriptedPresent` stays the default) and the presentation's validation cells. **After the merge with main** (2026-12-08, `752d9e7`): `tests/test_cell_present.py`, `tests/test_cell_actors.py` (v4.1's golden scripted and learned shifts, the stand-ins, the locks, the limits, **all four skills' equivalence cases**), `tests/test_fast_scripts.py` (the fair cell's fingerprints, the fast presentation within the capture limit), `tests/test_v42_sets.py` (the place, pick and unload sets redraw to their files): **70 passed, none skipped**, 8 min 50 s. The stored script match re-ran identical (section 4).
- `tests/test_cell_present.py` (11 tests, 13 cases): the task, its spaces, limits, stiffer grasp, the config file equals the defaults; an episode replays exactly from the tester's stop to the vision stop; the env's script is the cell's present (the same time, hand speed, label position, joint command; 3 hand-offs); the rule alone is fooled off the front and the premise catches it; the capture waits for the capture limit and the interlock holds far off; no image by the budget fails; the hand stays level near the carry height; the stretch widens the place in the hand and the belief follows; round 1's training-only widening is the stretch's and is never evaluated; validation replays fixed episodes with the presentation's cells; a learned presentation in the cell's slot keeps the contract.
- `tests/test_present_sets.py` (5 tests, 7 cases, 3 skipped until the pools exist): the script holds the targets' sizes and seeds and its own spawn key and pool seeds; **nothing is drawn before the approval** (`APPROVED` False; a set's or a pool's seed is refused for a preview); a set refuses the training pool; a set-like stream draws as proposed (the k-th episode on the k-th hand-off, its own noise seed, no widening outside the stretch, within 4 mm and 2° in it, replayable); once a set's pool exists, it shares no hand-off with the training pool.
- With the new tests: 17 passed, 3 skipped (25 s). `uv run ruff check .` passes.

## 9. Proposed distribution, evaluation sets and round 1 (for the user's approval)

**Approved by the user on 2026-12-08: all seven decisions of 9.9 as recommended.** The decisions, the sets' digests and the script on `present_dev_v1` are written into [v4_2_targets.md](v4_2_targets.md) section 4.4. The rest of this section is the proposal as it was written before the approval.

*Proposed, **not drawn**. Sizes and seeds are the targets' (section 4.4, fixed); the distribution, the hand-off source, the stretch's widening and round 1 are for the user's approval. `scripts/make_cell_present_sets.py` draws the sets exactly as below once approved (until then `APPROVED = False` and it refuses; a test checks it). Nothing here ran on a set's seed; the numbers of 9.5 come from set-like streams of the training pool.*

### 9.1 The sets

| Set | Episodes | Seed | Hand-offs (its own pool, its own unload stream) | Distribution |
|---|---|---|---|---|
| `present_dev_v1` | **100** | 20261270 | 100, seed **20261273** | the cell's (9.3) |
| `present_final_v1` | **300**, every seed on the same 300 | 20261271 | 300, seed **20261274** | the same |
| `present_stretch_v1` | **300** | 20261272 | 300, seed **20261275** | the same, with **the module's place in the hand widened** (9.4) |

- **Each episode its own hand-off:** the k-th episode on the k-th hand-off of the set's own pool (no repeats; the place drew with replacement from a larger pool, but here the hand-off is nearly all that varies, so every episode should be a different module). No evaluation episode starts from a training hand-off (different unload streams; `tests/test_present_sets.py` checks each pool against the training pool once it exists).
- **The streams:** the widening (stretch only) from `SeedSequence(seed, spawn_key=(0x91A3,))`; each episode's **own imaging-noise seed** from `SeedSequence(seed, spawn_key=(0x91A3, 1))`, run as `env.reset(seed=ep["noise_seed"], options={"episode": ep})`, so the learned presentation and the paired script meet the same hand-off, widening and image noise.
- **The key and seeds are unused:** checked on every branch and worktree. Spawn keys in use: the place's sets 0x91A0, the pick's 0x91A1, the unload's 0x91A2, v3-v4.1's 0xE7A1, 0x6A5B, 0x7B1C, 0x1A5E-0x1A60, the robustness streams 0x8B0D-0x8B0F; **0x91A3 appears nowhere**. The pools' seeds 20261273-20261275 appear nowhere; 20261277 (the pool-timing run of 9.1) and 20261278 (the set-like streams of 9.5) are used only by this branch's probes; 20261279 is this env's script-match noise stream. The place's pools (20261221-20261223) are not reused: those streams' unloads are the place sets' modules.
- **The testers** as the unload stream draws them, not forced in turn (about a third each: 29/38/33 in the 100-episode preview). The presentation itself is the same 240° swing from every tester (section 10); only the rail drive before it differs, and that is the cell's.
- **Making the pools** (after approval, before the sets): `scripts/make_cell_present_handoffs.py --seed 2026127{3,4,5}`, 700 speed-matched unloads in all, about 1.4 s each on this machine (4 timed from a stream of their own, seed 20261277): **about 17 min of CPU**, in parts. A pool whose unload skips an entry is extended (`--start n`) and merged so that it holds the set's n.

### 9.2 The hand-off source: the speed-matched scripted unload, as for training

The presentation's hand-off is the module the unload leaves in the hand. **Proposed: the speed-matched scripted unload** (the fair cell's upstream: `FastScripts()` under the proposed limits, camera-aimed compliant pull, realistic sensing, torque scale 5), each set from its own unload stream, the state before the presentation. It is the training pool's source (section 7), the place's pools' source, and the targets' rule (section 5: the presentation trains from the scripted unload's hand-offs; a learned unload's are measured in the cell). The fair script's numbers (5.10 s, 100/100) were measured from the same upstream.

Alternatives: the place's evaluation unload streams (20261221-20261223: the presentation's sets would see the same modules as the place's, but those streams were drawn for the place); or the learned unload's hand-offs (not available: the unload has not trained, and the targets keep the scripted upstream).

### 9.3 The per-episode distribution (dev and final)

| What | Distribution | Source |
|---|---|---|
| Where the module came from | tester A, B or C as the unload stream draws it (about a third each) | InsertionEnv's draw in the unload stream |
| Its place in the hand | as the unload's grip leaves it. Training pool: along the pads -2.6 to +2.6 mm, along the fingers 100.3-102.5 mm from the hand (10-90 %: 101.3-102.0), tilted 0.24 / 0.75 / 1.02° | the speed-matched compliant, camera-aimed unload, torque scale 5 |
| Which way its front faces in the hand | either (the rib at 0 or 180° from the closing direction), as the grip took it | |
| The cell's belief of it | the grip's, with realistic sensing: error 0.002 / 0.39 / 2.6 mm | `control/sensing.in_hand_from_grasp` |
| The vision camera's image | the cell's camera, lights, label and marks, fixed; per image an exposure gain (log-normal, σ 0.06) and pixel noise (σ 4 levels) from the episode's noise seed | `perception/inspection.NOISE` |
| Conditions | torque scale 5; the proposed limits with the 0.02 m/s capture limit; 8 s from the vision stop; V1's rule (9.6) | the v4.2 cell |

No other sensing noise enters: the presentation's observation is the arm's own state and the cell's belief; the env adds no camera estimate of its own.

### 9.4 The stretch: the module's place in the hand widened

The targets leave "widened" to be set with the env. **Proposed (`STRETCH`):** on top of the unload's own place, the module **shifted up to ±4 mm along the pads and ±4 mm along the fingers** and **tilted up to ±2° about the fingers' closing axis** (uniform, each drawn per episode), **the cell's belief moving with it** (it knows where its grasp put the module, as it does in the pool, 0.002 mm median error). About 1.5 times the unload's own spread along the pads, twice its tilt.

**Why this widening:** what the presentation's success hinges on is the window's place on the front, and the window has about a millimetre to spare. The cell computes the presentation pose from the rib's direction only, not from where the module sits in the hand, so a module sitting lower in the fingers takes the front's top edge into the window's top rows (one row of the 36 × 42-pixel window is 2.4 %, more than the 2 % the 98 % rule allows). A policy sees the cell's belief and has a height action (±8 mm), so it could re-centre the window; the script cannot. The stretch measures exactly that.

Measured, the speed-matched script on the same 100 set-like hand-offs and noise seeds (`probes/pp_preview.py`, 9.5's stream; `results/v4/v42_present_env/preview_*.json`):

| Widening | Script success | Failures | Front share, min |
|---|---|---|---|
| none (dev-like) | **100/100 (96.3-100 %)** | none | 1.000 |
| **±4 mm, ±2°, the belief follows (proposed)** | **80/100 (71.1-86.7 %)** | 20 off the front | 0.905 |
| ±2 mm, ±1°, the belief follows | **98/100 (93.0-99.4 %)** | 2 off the front | 0.976 |
| ±4 mm, ±2°, the belief does **not** follow | **80/100 (71.1-86.7 %)** | 20 off the front (the same 20) | 0.905 |

Every failure has the module shifted along the fingers away from the hand (+0.7 to +4.0 mm; in the halved widening +1.6 and +1.8 mm), none towards it; the label and the mark stay inside the window and the rendered rule still reads a label in all 100 (the premise is what fails: the window's top 1-4 rows off the front). Time, capture wait and hand speed are the script's 3.85 s, 0.25 s and 13.51 mm/s in every variant. Whether the belief follows changes nothing for the script (its pose ignores the module's place; the interlock let every capture through), only what a policy can know and correct.

Alternatives: the halved widening (±2 mm, ±1°); the belief not following (a sensing stretch: the cell does not know, so neither actor can correct); or the stretch made physically, by unloading the stretch pool's modules with the insertion's stretch camera (σ 1.5 mm clipped at 4 mm), as `unload_stretch_v1` widens its camera (not built: the unload's belief error would then grow too).

### 9.5 The paired script for V1 and V2, and its numbers

**Proposed: `ScriptedPresentPolicy`**, the env's speed-matched script through the env's step loop. It is the cell's own presentation exactly (section 4: the same success, time and hand speed in 200 of 200), so the unload's and the pick's question (the env's script 0.15 s slower than the cell's for an action cap) does not arise. The cell-level comparison (targets section 6) runs the cell's own presentation.

**On a dev-like stream** (`make_cell_present_sets.py --preview 20261278`: drawn exactly as a set, the training pool's hand-offs 300-399 in order, each episode its own noise seed; judged as evaluated; `preview_dev.json`): **100/100 (96.3-100 %)**, testers A/B/C 29/38/33; **3.85 / 3.85 / 3.85 s** from the vision stop (slot 5.10 s); capture wait 0.25 s, the hand at **13.51 mm/s** at the image (limit 20); the premise, the proxy and the rendered rule all 100; the window wholly on the front in all 100 (front share 1.000), the label's centre within 0.44 window half-sizes of the window's centre, the front at most 24.7° off the camera. These are the numbers the script should repeat on `present_dev_v1` once drawn (to be re-measured there, before training, as for the other skills).

### 9.6 The success condition (V1), as decided

A presentation succeeds, for the script and the policy alike, only if: **the image is taken within 8 s of the vision stop** (proposed: the script takes 3.85 s; the same budget judges both, as the user decided for the place) **with the hand under 0.02 m/s**; **the rule's window lies on the module's front (at least 98 % of its pixels) with the whole label and the largest red mark inside it** (the user's condition of 2026-12-01, judged on the truth by the ray cast); no finger over the front; **the cell's own inspection rule reads the label on the rendered, noisy image**; the module still held, the hand level at the carry height (the slot's contract). V1's bar is the targets': at least 297/300 on `present_final_v1`, not significantly worse than the script (exact McNemar). **V2's time** is the env's time from the vision stop to the image (the slot time less the rail drive, which is the cell's and the same for both): the script's 3.85 s (its slot time 5.10 s, the targets' figure).

### 9.7 Round 1 (configs committed, **not trained**)

- **`configs/cell_present_r1.yaml`:** `cell_present_v1.yaml` (the env as built) with `fast_scripts: true` (the script it is paired with) and **`train_stretch: true`**: the stretch's widening (9.4) in **training only**, as the pick (decision 7) and the unload trained at the stretch camera; validation and the sets keep the cell's place in the hand (`for_evaluation`). Unchanged: the training pool (600, seed 20261220), the action layer with the capture interlock, the reward terms as built (2.5), the 8 s budget, training judged by the geometric proxy (section 3: it agrees with the rendered rule in 300 of 300 perturbed presentations), validation by the rendered rule with the premise.
- **`configs/cell_present_ppo_r1.yaml`:** pure PPO from scratch, no curriculum (an episode is short, every start the real one), v4.1's insertion round-2 settings as the place's and the unload's round 1, one log std per action `[-1.0, -1.0, -1.6, -1.0]`, 4 envs × 1024 steps, validation every 50k on 60 fixed training-stream episodes (`eval_fixed_episodes`: `training/fixed_eval.PRESENT`, per tester), torch 1 thread. **500k steps per seed, provisional**: a one-seed pilot on training-stream validation sets it, as for the place and the unload. About 1.5-2.5 h per seed on this shared machine (section 6).

### 9.8 Honest expectation: a tie, and V2 is out of reach by construction

The targets already expect a tie. Measured, it is stronger than that: **under the shared limits no presentation can be 0.5 s faster than the script.**
- Every presentation is the same move: the base swings **240°** (the short way, 120°, would pass the base joint's ±165.6° limit at 180°) and the wrist turns 90°, the hand on a **2.09 m** arc about the base axis (`probes/pp_bound.py`, `results/v4/v42_present_env/bound.json`). The env's action layer keeps joints 2-6 (only ±8 mm of height), so no actor can shorten the arc.
- The script's move takes **3.60 s** (at 0.95 of the limits), then 0.25 s of capture wait: **3.85 s**. At the full limits the same move takes **3.45 s**, which is also the time-optimal bound for any actor along that arc (the trapezoid at 0.65 m/s and 3 m/s²: 3.44 s; the action layer's 1.6 rad/s joint rate does not bind). Measured, the script at the full limits: **100/100, 3.70 s** (`preview_full_limits.json`; the capture wait stays 0.25 s).
- So the most any presentation can gain is about **0.15 s** (the 5 % share) plus **at most 0.25 s** (an image with no capture wait, if a policy can stop the hand under 0.02 m/s exactly at the end of a time-optimal move): **at most about 0.40 s, under V2's 0.5 s.** V2 cannot be met; a learned presentation can at best **tie** (V1 held) or **miss**.
- Where a policy could differ is the margin on the front (9.4): a policy that uses the belief and the height action could keep the window on the front where the script's pose loses it. That shows on the stretch set (reported, no bar), not in V1 or V2.

### 9.9 Decisions for the user

1. **The sets' hand-off source** (9.1, 9.2): each set its own pool of the speed-matched scripted unload (the training pool's and the place's upstream), seeds 20261273 / 20261274 / 20261275, the k-th episode on the k-th hand-off (no repeats). *Recommended.* Alternatives: draw with replacement from larger pools (the place's way), or reuse the place's evaluation unload streams.
2. **The per-episode distribution of dev and final** (9.3): the unload's own place in the hand and the cell's belief of it, the tester as drawn, the cell's imaging noise per episode from its own noise seed, spawn key 0x91A3. *Recommended as is.*
3. **What "widened" means for `present_stretch_v1`** (9.4): ±4 mm along the pads and the fingers, ±2° about the closing axis, the cell's belief following (the script: 80/100 on the preview, every failure the window's top rows off the front). *Recommended*, because it measures the one thing a policy could do better than the script (keep the window on the front, from the belief, with the height action). Alternatives: halved (±2 mm, ±1°; the script 98/100: barely a stretch), the belief not following (the script 80/100 too, but no actor can correct), or the stretch camera on the stretch pool's unloads.
4. **The script V1/V2 are paired with** (9.5): `ScriptedPresentPolicy` through the env, speed-matched, which is the cell's presentation exactly (200/200 the same). *Recommended* (there is no other candidate: the two are identical).
5. **The budget and the time measure** (9.6): 8 s from the vision stop to the image, the same for the script and the policy; V2 timed from the vision stop (the rail drive is the cell's). *Recommended.*
6. **Round 1** (9.7): pure PPO, no curriculum; **train at the stretch's widening** (training only; *recommended*, as decision 7 and the unload's round 1; or train on the cell's place in the hand only); the reward as built; training judged by the geometric proxy, validation and evaluation by the rendered rule with the premise; the capture interlock kept; `fast_scripts: true`; 4 envs × 1024, **500k steps provisional**, a one-seed pilot first.
7. **Whether to train the presentation at all, given 9.8:** V2 cannot be met under the shared limits (at most about 0.40 s to gain against 0.5 s), so the best verdict is a tie. *Recommended: train anyway* (the plan's option A has all four skills learned, and every motion in the v4.2 cell learned is the point; the result is reported as the tie it is), with round 1 aimed at V1 and the stretch's margin; or decide now to stop after round 1 if it ties on dev. Changing V2's bar or the limits is the user's, not proposed here.

## 10. Caveats

- **The grasp assist is a weld** (plan risk 4): the module cannot slip in the hand during the swing; its place in the hand is the unload's.
- **The renderer has no motion blur**, hence the capture limit (0.02 m/s at the image), which holds for every actor.
- **The premise is geometric** (a ray per pixel of the window on the drawn geoms), judged on the truth; the rendered rule judges the image with the cell's imaging noise. The two agree on the script's poses (section 3).
- **Every module carries a label**; the presentation is judged on showing it, not on the inspection's verdict about the module.
- **The presentation is the same move for every hand-off**: the testers all face -90°, so the swing to the vision station is always 240° (section 2.1), and the script's time is 3.85 s in every episode measured. The spread a policy meets is the module's place in the hand (and its belief), not the motion.
- **The hand-offs come from the scripted unload.** A learned unload would change them (targets section 5): measured in the cell (section 6 of the targets), not retrained for.

## 11. Env amendment, 2026-12-08: the shaping along the joints' legal path

*Approved by the user on 2026-12-08, after round 1's first pilot ([v4_2_present_r1.md](v4_2_present_r1.md) section 4). No target changed. The sets, the success rule, the action layer, the interlock, the budget and the script are unchanged.*

**The defect (in the env as built).**
- The swing and turn potentials of 2.5 measured the module's bearing about the base off the station's, and the front's yaw off the camera's bearing. Both were **wrapped** to ±π, i.e. measured the short way round.
- Every presentation must swing the base **240° the long way** (the short 120° would pass the base's ±2.89 rad limit; 9.8). Along that path both wrapped angles grow to π before they shrink. The script's potential **fell from −4.03 to −6.11** over its first ~30 steps and only then rose to −0.07.
- A policy swinging the short way into the base's limit **gained about +1.1** and stopped there, 0.775 rad short, the layout never in the window. The interlock then ignored every capture request until the budget ran out.
- The pilot's policy did exactly this: 0/60 at every validation it was read at.
- The observation's swing-to-go (sin, cos of the wrapped swing) could not tell the long way from the short either.
- I missed it while building the env: 9.8 states the 240° swing, but the potential along it was never checked.

**The change** (`environments/cell_present.py`):
- **`presentation_goal`**: the presentation pose `TestCellController.present` computes, moved out of `ScriptedPresentPolicy.goal` into a module function, which the script now calls unchanged.
  - The base goes to the station within its limit (the long way round when the short way passes it).
  - The wrist takes the smallest turn within its range that faces the believed front to the camera.
  - The env fixes it at each episode's start (`_begin`) from the arm's command and the cell's in-hand belief, exactly as the script plans.
- **The potentials:** `swing` is 1 per rad of the base joint's measured distance still to go to that pose; `turn` is 1 per rad of the wrist joint's. Both follow the legal path, so they shrink monotonically along any move towards the pose.
  - `layout` is unchanged (the true layout's distance from the window's centre, capped).
  - The weights are unchanged (1, 1, 0.5).
- **The observation:** the hand group's 2 swing slots now hold the commanded base swing and wrist turn still to go along the legal path (rad / π).
  - The schema becomes **`cell-present-v2-44d`** (the same 44 numbers, one slot pair's meaning changed), so a v1 run will not load into the amended env.
  - The action schema is unchanged.
- **Not changed:** the script's motion (it reads the arm's command and the believed rib, not the changed slots), the success rule, the judges, the sets and their digests, the training pool.

**Checks** (on the amended code):
- **The shaping rises along the script's path:** from 6 training-stream starts (testers TB and TC) the potential rises at every step from −6.76 to about −0.05, by the whole 240° swing and the wrist's turn. The smallest step is +0.0046.
- **The short way no longer pays:** swinging to the base's limit and holding there lowers the potential from −6.76 to −8.08. Over 60 steps the shaped return is −1.98.
- New tests in `tests/test_cell_present.py`:
  - `test_the_shaping_rises_along_the_scripts_path_from_training_stream_starts`: 5 training-stream starts of round 1's env, at least 2 testers; every step's change above −0.001; the rise at least 240°; ending within 0.2 of 0.
  - `test_the_short_way_into_the_base_limit_no_longer_pays`: progress below −1 at the limit; the observed way to go is the long way, and it grows.
- **The script match is unchanged:**
  - the 3 exact env-vs-cell tests pass;
  - `scripts/evaluate_cell_present.py reproduce --n 100 --fast` on the amended code: all 100 rows and the summary identical to `reproduce_train.json`, besides the wall time (`results/v4/v42_present_env/reproduce_after_fix.json`);
  - `tests/test_cell_actors.py`: 19 passed, including the presentation's equivalence;
  - `tests/test_cell_present.py` and `tests/test_present_sets.py`: 30 passed, the sets redrawing to their digests.

**What it means for round 1.** The first pilot ran on the env as built. It was judged on training-stream validation only, so under targets section 5 it is a pilot, not a round, and the presentation keeps its 3 rounds. Round 1's configs are otherwise unchanged; pilot 2 runs them on the amended env (`docs/v4_2_present_r1.md` section 6).

## 12. Env amendment, 2026-12-08 (second): the command's lead capped, and no gain from failing early

*Approved by the user on 2026-12-08, after round 1's pilot 2 ([v4_2_present_r1.md](v4_2_present_r1.md) sections 7–8). No target changed. The sets, the success rule, the interlock's rule, the budget, the judges, the shaping of section 11 and the script are unchanged.*

**What pilot 2 found:**
- The action layer let the base command run 1.6 rad/s, faster than the shared governor lets the arm follow on its 2.09 m arc.
- The interlock judges the believed layout at the **commanded** pose.
- So the policy captured with the command at the station and the arm about 1 rad behind. After the 1 s wait (`capture_wait`, the cell's) the image was taken at 0.18–0.54 m/s and judged `blurred`.
- A failure cost −5 whenever it came while each step cost time, so failing early saved up to 0.9.

**Fix A: the command may lead the measured joints by at most `max_lead`, 0.25 rad** (`PresentActionConfig.max_lead`; `None` turns it off).
- Each step, the new base and wrist commands are clipped to within 0.25 rad of the joints as measured before the step.
- **Why the cap, and not an interlock on the measured arm:** a measured-pose interlock would change the cell's own script.
  - The script asks for its image while its arm is still about 0.09 rad behind the command and moving at 0.20 m/s. The believed layout at the *measured* pose is then 1.17 window half-sizes off-centre, outside the interlock's ±1.
  - So a measured interlock would refuse the script's request, delay its image and change its rows.
  - The cap leaves the interlock as the cell has it, and makes the commanded pose it judges never more than 0.25 rad from the arm, which the 1 s wait then easily closes.
- **Why 0.25 and not 0.1:** measured before each step, the speed-matched script's command leads by up to **0.156 rad** (base) and 0.059 rad (wrist), in every presentation. 0.1 or 0.15 would clip the script itself: a first try at 0.15 made its first test episode fail (`not_captured`). 0.25 leaves a margin of 0.094 rad.

**Fix B: a failure also pays the time cost of the budget it leaves unused.**
- On a failed or missing image, the step's time term also charges 0.01 for each control step of the 8 s budget not used.
- Every failure therefore costs the whole budget's time (1.6) plus the −5, whenever it happens: failing early saves nothing.
- A success still saves the time it does not use (V2's direction).

**Checks:**
- **The script is unaffected:**
  - `scripts/evaluate_cell_present.py reproduce --n 100 --fast` on the amended code gives all 100 rows and the summary identical to `reproduce_train.json`, besides the wall time (`results/v4/v42_present_env/reproduce_after_fix2.json`);
  - the 3 exact env-vs-cell tests pass;
  - `tests/test_cell_actors.py` passes.
- New tests (`tests/test_cell_present.py`):
  - `test_the_command_never_leads_the_arm_by_more_than_the_cap`: at full command rate, both commands stay within 0.25 rad of the arm; the script's lead stays under 0.75 × the cap.
  - `test_a_command_ahead_capture_is_no_longer_blurred_and_failing_early_saves_nothing`: pilot 2's shortcut (full swing, capture as soon as the interlock passes) now takes its image under the capture limit, not `blurred`. A failure's time terms sum to the whole budget's time, as does an immediate failed image.
  - `tests/test_present_sets.py` passes.
- **Pilot 2's final checkpoint under the amended env**, 3 training-stream episodes: no longer `blurred` (13.5 mm/s at the image), but `off_front` with the wrist at its limit, 28° past its goal (finding 2 of pilot 2, untouched by these fixes).

**The wrist:** the turn weight is kept (the user's choice). The probe reading now reports the wrist's measured end against its goal and whether it ended at its joint limit, without a bar.

## Files

- Code: `src/polypanda/environments/cell_present.py`, `src/polypanda/perception/presentation.py`, `src/polypanda/evaluation/cell_present.py`; the hooks in `src/polypanda/environments/tasks.py`, `src/polypanda/control/cell_actors.py` (`PolicyPresent.begin`) and `src/polypanda/training/fixed_eval.py` (`PRESENT`).
- Scripts and probes: `scripts/evaluate_cell_present.py`, `scripts/make_cell_present_handoffs.py`, `scripts/make_cell_present_sets.py` (refuses to draw until approved), `probes/pp_preview.py`, `probes/pp_bound.py`, `probes/pp_speed.py`.
- Configs: `configs/cell_present_v1.yaml` (the env), `configs/cell_present_ppo_smoke.yaml` (the smoke run only), `configs/cell_present_r1.yaml` and `configs/cell_present_ppo_r1.yaml` (round 1, proposed, not trained).
- Data: `data/handoff/cell_present_handoffs_train_v1.json` (600, training), `data/handoff/cell_present_handoffs_fairdev_v1.json` (300, the script match).
- Tests: `tests/test_cell_present.py`, `tests/test_present_sets.py`; `tests/test_cell_actors.py` (the presentation's equivalence case).
- Results: `results/v4/v42_present_env/` (`reproduce_train.json`, `reproduce_fairdev.json`, `reproduce_after_merge.json`, `agreement.json`, `preview_{dev,stretch,stretch_half,stretch_unseen,full_limits}.json`, `bound.json`, `speed.json`, `smoke.json`).
- Re-run: `MUJOCO_GL=egl uv run python scripts/evaluate_cell_present.py reproduce --n 100 --fast --out <json>` (and `--pool data/handoff/cell_present_handoffs_fairdev_v1.json --pair results/v4/v42_fair_baselines/seatcheck/present.json`); `... agreement --n 300 --out <json>`; `uv run python probes/pp_preview.py --variant dev|stretch|stretch_half|stretch_unseen|full_limits --out <json>`; `uv run python probes/pp_bound.py --n 20 --out <json>`; `uv run python probes/pp_speed.py --episodes 20 --out <json>`; `uv run python scripts/train.py --config configs/cell_present_ppo_smoke.yaml --runs-dir <scratch>`.
