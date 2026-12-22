# v4.2: learned actors in the test cell, and the speed limits

*Phase 1 of [v4_2_plan.md](v4_2_plan.md) (sections 3–5): the shared plumbing that lets any of the cell's jobs be done by a learned skill, the locks and final-shift guards for them, the per-skill records a cell comparison needs, and the speed limits that bind every actor. Nothing here trains anything or changes a default: with the defaults, v4.1's shifts reproduce bit for bit (`tests/test_cell_actors.py`).*

Code: `control/cell_actors.py` (the slots, their contracts, the generic learned actor, the stand-ins), `control/speed_limit.py` (the limits), `control/test_cell.py` (the controller's slots and records), `evaluation/test_cell.py` (the lock table, `learned_cell`, the per-skill KPIs), `configs/cell_locks.yaml` (the lock table), `scripts/run_test_cell.py` (the flags).

## 1. The slots

Every job the robot does in the cell goes through a **slot**, filled with an **actor**. v4.1 had two; v4.2 adds four.

| Slot | The job | Default (today's script) | Called from |
|---|---|---|---|
| `door` | open or close a lid or drawer tester | `feel_v2` (DoorEnv's script) | `door_move` |
| `insertion` | seat the held module in the nest | `straight_down` (`search` in Part III) | `insert` |
| **`pick`** | pick the module off the conveyor, keyed | `script`: `pick_for` (readable) or `pick` (unreadable); the retry: the cell's pick where it lies | `fetch`, `regrip` |
| **`unload`** | pull the module out of a tester's nest | `script` (v4.1's pull) or `compliant` (control/extraction.py) | `unload`, which every nest unload goes through: `take_out`, `take_back`, an insertion's unjam, a module that would not seat, the regrip after an unload |
| **`present`** | show the module's front to the vision camera | `script`: `present` | `inspect_visual` |
| **`place`** | sort it: a PASS or REWORK tray pocket, or the FAIL bin | `script`: `put` (`place_at` into the pocket, or `reject` into the bin) | `sort` |

Each new slot takes `"script"` (for the unload also `"compliant"`), a trained run `"run:<path>[@final]"` (without `@`, the final checkpoint, as the locks name it), or an actor object. In code: `TestCellController(cell, unload=..., slots={"pick": ..., "present": ..., "place": ...})` (the unload keeps its v4.1 argument; `slots` may name it too), `run_shift(..., slots={...})`, `cell_actors.make_slot(slot, spec)`. (A dict rather than one argument per slot: `place=` is the tray place's configuration on the baselines branch.) A shift's `config` names the slots only when one is not the script, and the speed limit only when set, so a v4.1 shift's config is unchanged. On the command line: `scripts/run_test_cell.py --pick ... --unload ... --present ... --place ...`.

The controller keeps what is the cell's, for every actor: the rail drives between stations (the rail stays a motion command, plan section 1), the decisions (which tester, which pocket, PASS or FAIL), the judgement of each job (held, seated, in the bin or its pocket), the timing, and the force watches.

## 2. The contract per slot

What the arm, the hand, the module and the tester or station look like when the slot is called (**before**) and when it returns (**after**). The same is written as checks in `cell_actors.CONTRACTS`; `TestCellController(check_contracts=True)` runs them around every job and records any that fail (`"contract"` in the job's record). The tests run every slot's stand-in and the scripts through them.

| Slot | Before | After | Then the controller |
|---|---|---|---|
| **pick** `pick(ctl, part, tester, again)` | at the infeed's rail stop, facing it, carry posture, hand empty and open; the module at the pick point, still, scanned. `tester`: the tester it is for (the keyed grasp's rule), None for an unreadable module. `again`: the second try | held: carry posture at the infeed (wrist back at the carry yaw); or not held: hand at the carry height, level | indexes the conveyor; records the try, time, held, the module's offset in the hand (mm); not held: lets go and tries once more through the slot, then an operator |
| **unload** `unload(ctl, part, tester, pull, seen)` | at the tester's rail stop, hand empty and open at the carry height; the tester open (a drawer on its index pin) and measured (`ctl.beliefs[tester]`); the module in or jammed on the nest | held: carry posture (wrist at the carry yaw); or not held: at the carry height, level | watches the nest force every 2 ms through it; records time, held, peak force, tilt in the hand; not held: one more try, then an operator |
| **present** `present(ctl, part) -> {"turn", "front_held"}` | the module held, hand at the carry height, level, anywhere on the rail | at the vision station's rail stop, the module held in front of the camera, hand at the carry height and level, as still as it can be | takes the image (with a capture speed limit: once the hand is slower than it); records time, label seen, the hand's speed at the image |
| **place** `place(ctl, part, target)` | the module held, at the target station's rail stop (the FAIL bin: facing it), hand at the carry height. `target`: `where` (pass_tray, rework_tray, fail_bin), `pocket`, `xy` (the pocket's centre or the bin's mouth), `floor` (what it stands on), `record` (the module's record) | let go (gripper open), hand at the carry height, level, empty | a module the actor left held: sets it down just over the tray or bin, then lets go (below); lets it settle, judges it (in the bin; in its pocket); records where, time, ok |

(The door's and the insertion's contracts are v4.1's, in `DoorActor` and `InsertionActor`.)

**The place slot's contract changed on 2026-12-08** (the user's decision (c) of check 7, `docs/v4_2_cell.md` section 7b). Before: a module still held when the place actor returned was let go wherever the hand was (a learned place's unreleased episode left it 30 cm over the tray: 65.6 N, the module out of its pocket). Now the slot itself (`TestCellController.run_slot`, `cell_actors.set_down_held`), the same for every actor, scripted or learned: the hand straight up to the carry height if lower, over the target as the cell believes it (the pocket's or the bin's centre, through the cell's in-hand belief; never the module's true pose), down until the module's bottom is 5 mm (`SET_DOWN_CLEARANCE`) over the tray's walls (the FAIL bin: the cell's own drop height, 5 cm over its walls), let go, back up to the carry height. Recorded as `released_by_slot` and `"set_down"` in the place's `hand_back`. The scripted places always let go themselves, so it never acts for them: v4.1's cell and every scripted shift are unchanged bit for bit (the golden shifts).

**The pick's and the unload's grips record the cell's in-hand belief (2026-12-10,** `docs/v4_2_cell.md` section 11). Every verified grip in the cell drops the module's old belief (`Workcell.on_attach`). A learned pick or unload records its own at each of its grips (`LiveActor.gripping`), as the scripted grasps do: `sensing.in_hand_from_grasp` with the cell's camera estimate (`seen`) the actor was handed, at the TCP as the fingers have closed. The place, the presentation's squaring and the slot's set-down then read that belief.

*Noted 2026-12-12 (the user's decision, option (a); no amendment, the table above is left as written):* the pick slot's retry stays as the table defines it, for every actor: not held, the slot lets go and tries once more, then an operator clears the module ("pick failed"). In the first development stage, which is void, the learned pick's second try recovered none of its 5 first-try misses; ~~4 of them were knocked modules, which its training never showed.~~ *Corrected 2026-12-18 (`docs/v4_2_cell.md` section 20): that was not the reason. The slot's second try had been told no tester (`None`, an unreadable module's input), so the learned pick was not given its trained task; it is now for the tester the first try was for. The counts stand (5 misses, 4 of them knocked modules, none recovered); the explanation does not.* After an operator clears a failed pick, the controller now indexes the belt again: before that fix, the belt never moved again and the shift jammed. Four more recovery fixes on the controller's side change no slot's contract: a door that will not open or close on a module, a module knocked out by an opening, and a belt that stops short of the pick point. All of this is in `docs/v4_2_cell.md` section 17.

## 3. The generic learned actor

`cell_actors.LiveActor` is v4.1's `PolicyInsertion` made general; `PolicyInsertion` is now a subclass, and its bit-identical test (`tests/test_cell_learned.py`) passes unchanged. A learned skill runs **its own environment, live on the cell's scene**:

1. **The env:** the skill's environment class (its task in `environments/tasks.TASKS`) built once per cell with `scene=cell`, with **the run's own env config as evaluated** (`env_config.yaml` read with the task's config class, `for_evaluation()`; the insertion keeps `policy_env_config`, which also checks the targets' task).
2. **The policy:** the run's checkpoint, deterministic (the action's mean).
3. **The noise:** the env's sensors are seeded from **the skill's own stream** (`TestCellController.skill_stream(skill)`: the insertion's is v4.1's `skill_rng`, `[seed, 7]`; the pick, unload, present and place have `[seed, 7, 1..4]`). A learned pick therefore never moves the insertion's noise, so leave-one-out cells differ only by the swapped skill.
4. **The cell runs on:** the env's controller calls the cell's tick after every control step (`on_step`: the testers, the timeline, the cell's watches), the cell's physics hook after every 2 ms physics step (`on_physics`: e.g. the unload's nest-force watch), and passes its arm command through the cell's speed governor (`governor`). All three are restored afterwards.
5. **The episode:** `begin` (the hand-over: the env's `begin_live` from the cell as it is), the policy stepped to the episode's end, `end_live`; the arm's command and grip go back to the cell's controller.
6. **The hand-back:** whatever the episode left undone is finished the cell's way, so the slot's *after* holds: a place that still holds the module has it set down just over the tray or bin by the slot, then let go (`released_by_slot`; since 2026-12-08, section 2), a hand left low rises to the carry height, a held module goes into the carry posture. Each such fix is recorded (`hand_back`).
7. **The record:** the env's own judgement goes into the job's record as `"skill"` (success, failure, steps, time, its own peak force), beside the cell's.

### What each skill's environment must provide

The interface is `cell_actors.LiveEnv` (InsertionEnv already has it):
- `Env(config, scene=cell)`: a live env on the cell's scene: it draws no episodes, is never reset, and its `line` is the scene;
- its controller `ctl` (a `ScriptedTending`, like `InsertionController`), which steps the cell's physics and calls `on_step()`, `on_physics()` and `governor(q_cmd)` when set (InsertionController now does all three);
- `begin_live(..., q_cmd, grip, seed)`: the episode's start from the cell as it is, by **the same start code** as the env's own `reset` after its `setup`, its sensors seeded by `seed`; returns the first observation;
- `step(action)` (gymnasium), with `info["outcome"]` at the end (at least `success`, `failure`, `steps`, `time_s`) and `info["stats"]` (e.g. `peak_force`);
- `end_live()`: its watches off;
- for the equivalence test: `draw_episode(rng)`, `reset(options={"episode": ep})`, `setup(ep)` and `part`.

Per skill, what the hand-over gives it (`begin_live`'s arguments) and what it must judge:

| Skill (task) | Hand-over | Its env must also provide |
|---|---|---|
| **pick** (`cell_pick`) | `part`, `tester` (which face carries the key, by the keyed-grasp rule), `seen` (the cell's camera estimate of the module on the belt, when the cell's sensing gives one; else the env's own) | the conveyor's module at the pick point; the camera belief (σ 0.8 mm, clipped 3 mm, plus yaw); the grasp assist as the cell has it; outcome: held, right way round, offset in the hand; episodes started from a pool of the cell's real belt states |
| **unload** (`cell_unload`) | `part`, `tester`, `belief` (the cell's camera belief of the tester), `seen` | the insertion's env in reverse: the module seated and released (the insertion's end state), a "close the gripper" action, the compliant action layer, the 2 ms nest-force watch, the tilt in the nest and in the hand; outcome: clear, peak force, tilt |
| **present** (`cell_present`) | `part` (the robot already at the vision station's stop) | the module's place in the hand randomised (from the unload's real hand-overs); the geometric reward (face angle, label in the image, fingers clear); the capture speed limit; outcome: label seen (the cell's inspection rule), time, hand speed at the capture |
| **place** (`cell_place`) | `part`, `target` (where, pocket, its centre and floor) | the insertion's env pointed at a pocket: real pockets (1 mm per side, 1.5 mm lead-in), the pocket's estimated pose, partly filled trays, a force watch on the tray; the FAIL bin and the REWORK tray as targets; outcome: seated upright in its pocket, never a neighbour knocked, force, time |

Each env should also take the cell's `SpeedLimitConfig` in its config and install a `SpeedGovernor` on its controller in training, so a policy trains under the limit it is run under.

### Stand-ins and the equivalence pattern

Until a skill's environment exists, `cell_actors.standin(slot, wait=0)` is a learned actor of that slot that goes through the **whole** LiveActor path (the env built on the cell, the hand-over, the skill stream, the step loop with the cell ticking, the trace, the end and the hand-back), with an env-less stand-in env (`ScriptStandInEnv`) whose steps either wait one control step or do the slot's script. With `wait=0` it is today's script exactly, so a shift with all four stand-ins **is the scripted shift bit for bit** (tested): the plumbing adds no step, draws nothing from another stream and moves nothing in the hand-back. With `wait>0` the cell is seen ticking on while the actor holds (tested), and a stand-in whose job is replaced by one that never lets go shows the hand-back keeping the contract (tested).

`tests/test_cell_actors.py::test_a_skills_actor_through_its_live_env_is_its_envs_episode` is the equivalence test for every skill, written now: from the same start (`env.setup(ep)`, the env's controller standing in for the cell's), the actor in its slot through a live env and the env's own episode must give identical observations, actions and outcome. It runs for the insertion today and is skipped for each new skill until its task is in `TASKS`.

## 4. Locks and the final-shift guard

The locks are a **table**, `configs/cell_locks.yaml`: per skill, the locked run (`{seed}` for the training seed, its checkpoint), where the lock was recorded, and each seed's sha256 prefixes of the model and the observation normalization. v4.1's door and insertion locks are in it (checked against `docs/v4_1_targets.md` by a test); v4.2's skills join it, in the same form, as each is locked.

- `skill_record(actor, skill)` checks a run's hashes against **its skill's** entry: any slot, not just the door and the insertion.
- `lock_problems(skills)` is the final-shift guard's check: every slot running a trained policy must have a lock in the table, and its checkpoint must be that lock's. `scripts/run_test_cell.py --final-shift` refuses otherwise (with a dirty tree, other seeds, an existing result, as before).
- `learned_cell(seed)` gives every skill locked for that seed (today: the door and the insertion, as v4.1's `--learned S`); `learned_cell(seeds={skill: seed})` a seed per skill; `script=(...)` swaps skills back to the scripted cell's actor.

On the command line: `--learned 0` (as before), `--learned door=0,insertion=0,place=1`, and **leave-one-out cells by configuration alone**: `--learned 0 --script place` (every locked skill of seed 0 except the place, which runs its script). Result files keep v4.1's names for v4.1's cells.

## 5. Per-skill records

Every job is recorded on its module (`ModuleRecord`), so a v4.2 report can compare cells skill by skill:

| Record | Per job |
|---|---|
| `picks` | the try (0, 1), the tester it was for, start, time, held, the module's offset in the hand (mm) |
| `inserts` (v4.1) | attempt, seated, time, the cell's peak nest force, (learned) the env's judgement |
| `unloads` (v4.2 phase 1) | tester, the pull or actor, time, 2 ms and 50 ms peak nest force, held, tilt in the hand |
| `presents` | start, time, label seen, the hand's speed at the image (and the wait for it, with a capture limit) |
| `places` | where, pocket, start, time, landed there (`ok`); an actor that records its own place (the baselines' tray place) has its record joined into the same entry |
| `door_log` (v4.1) | tester, command, ok, time, peak force, slams |

Learned jobs add `"skill"` (the env's own judgement) and any `hand_back`; with `check_contracts`, `"contract"`. The KPIs' `skills` section (`evaluation/test_cell.skill_kpis`, also pooled by `run_test_cell.py`) gives per skill: jobs, ok and its rate, median and total time, the force where it is watched (door, insertion, unload), the pick's offset, the presentation's capture speed, and a learned skill's successes and failures. The place's force on the tray joins its record when the tray's force watch is added (the baselines' work, plan section 3 item 4).

## 6. The speed limits

**One set of limits for every actor, scripted and learned** (plan section 3 item 2), so that a learned skill's speed win comes from better decisions, not faster motion. A configuration option, **off by default** (`speed_limit=None`: v4.1's motion, bit for bit): `TestCellController(speed_limit=SpeedLimitConfig(...))`, `run_shift(speed_limit="proposed")`, `scripts/run_test_cell.py --speed-limit`.

**What is limited** (`control/speed_limit.SpeedLimitConfig`), always the **commanded** motion (the servos' targets), as an industrial controller limits its programmed TCP speed and acceleration:

| Limit | Proposed | What it binds |
|---|---|---|
| `hand_speed` | **0.65 m/s** | the TCP's speed relative to the robot's base, anywhere |
| `reach_speed` (below `reach_height` 0.27 m, 5 cm under the carry height) | **0.20 m/s** | the TCP reaching down into a tester, onto the belt, a tray or the bin: where contact happens |
| `hand_accel` | **3.0 m/s²** | the TCP's acceleration |
| `rail_speed`, `rail_accel` | **0.8 m/s, 3.0 m/s²** | the rail (only the cell's drives move it) |
| `capture_speed` | **0.02 m/s** | the hand when the vision camera takes its image (the cell waits, up to 1 s, until the hand is slower; the renderer has no motion blur) |

**How it is enforced** (two layers):
1. **The scripts' own moves** (`ScriptedCell.move_joints`, `vertical`, `line`, `drive_to`) are cosine profiles; with a limit set each is stretched, when needed, to the shortest duration whose peak speed (π·D/2T) and acceleration (π²·D/2T²) are within it (`cosine_steps`; the reach limit when the move goes below the reach height). The script makes the same motion, only slower where it was faster: no lag, no cut corners.
2. **The governor** (`SpeedGovernor`), one per cell, on every path that commands the arm: the scripts (`ScriptedCell.step`), a learned skill's live env (its controller's step: `InsertionController` has it), and the door's env (its action adapter, for the door move). Each 50 ms step it scales the step from the last applied joint command toward the actor's command so the commanded TCP keeps the speed and acceleration limits. It changes only what reaches the servos, never the actor's own command or target, and never overshoots (a command that stops dead is let stop). A policy cannot outrun it; a stretched script rarely meets it. Its counts are in the KPIs (`speed_governor`: steps it slowed, the largest speed and acceleration it let through).

**Why these values: the v4.1 motion, measured.** One v4.1 dev shift (3 modules, the planned testers, the scripted cell: feel_v2 door, search insertion; v4.1's code at b451562), every control step's commanded TCP (forward kinematics of the servo targets) and measured TCP, both in the base's frame, and the rail (`ac_fp.py measure`, scratch):

| Motion (by the cell's activity) | Commanded hand, peak speed | Peak acceleration (p99 / max) | Notes |
|---|---|---|---|
| swings between stations (drive, fetch, vision) | 0.63 m/s | 1.0–2.2 / 3.0 m/s² | the base swing at 0.8 rad/s average, cosine peak 1.26 rad/s at ~0.5 m |
| insertion (search), door close (feel_v2) | 0.17 m/s | 2.5–3.3 / 4.0 m/s² | vertical moves at 0.1 m/s average (cosine peak 0.157 m/s) |
| sort | 0.61 m/s | 3.1 / 5.7 m/s² | swing then place; 5-step minimum moves are the acceleration peaks |
| unload | 0.88 m/s | 3.6 / 8.8 m/s² | the short moves after the pull (`move_joints` at rate 1.0) |
| door open (the door env's hand-over) | 2.4 m/s (one step) | 4.2 / 48 m/s² | a one-step jump of the command at the door env's hand-over; the measured hand peaked at 0.76 m/s |
| the whole shift | p99 0.63, p99.9 0.65 m/s | p99 2.95, p99.9 8.8 m/s² | |
| rail | 0.78 m/s | 2.4 / 2.7 m/s² | `drive_to` at 0.5 m/s average |

And the learned skills' action layers (from their configs): the locked insertion and door move their hand target at most 10 mm per axis per 50 ms step (0.2 m/s per axis, 0.35 m/s together), with no acceleration bound (a full reversal in one step is 14 m/s²).

Measured the same way on a v4.1 learned-cell dev shift (seed 0's locked door and insertion, 2 modules):

| Motion | Commanded hand, peak speed | Peak acceleration (p99 / max) |
|---|---|---|
| the learned insertion | 0.25 m/s | 5.9 / 8.9 m/s² |
| the learned door, closing | 0.29 m/s | 6.3 / 7.8 m/s² |
| the learned door, opening (with the hand-over) | 2.4 m/s (the same one-step hand-over jump) | 36 / 48 m/s² |
| the rest (scripted) | as above | as above |

The policies move no faster than the scripts' swings, but **faster than the scripts low down** (0.25–0.29 m/s against 0.17 m/s) and **accelerate about twice as hard** (p99 6 against 3 m/s²): exactly the motion advantage the limits are there to remove.

So:
- **0.65 m/s** for the hand is the scripts' own swing speed (99.9 % of every commanded step is under it): the scripted cell's swings are untouched, the one-step command jumps (door hand-over, unload) are trimmed, and no learned skill can move faster than the scripts' fastest motion.
- **0.20 m/s low down** is just above the scripts' descents (0.157 m/s peak) and the insertion's per-axis step; without it a learned place or pick could plunge at 0.65 m/s where the scripts move at 0.16 m/s, and win on time by motion, not by decision.
- **3.0 m/s²** is the scripts' 99th percentile: their swings and descents keep it; their 5-step minimum moves (a few above it) are stretched a little; it bounds a policy's step-to-step jumps (unbounded today).
- **The rail at 0.8 m/s and 3.0 m/s²** is today's `drive_to` (0.78 m/s, 2.7 m/s²): unchanged, recorded so no future actor drives it faster.
- **0.02 m/s at the capture**: 0.3 mm of motion over a 1/60 s exposure, well under the label's features; the scripted presentation stops and settles before its image (its capture speeds are in each module's `presents`).

**What they cost the scripted cell** (the same 3-module dev shift, this branch, with and without the proposed limits): the shift takes **236.9 s instead of 236.1 s** (+0.3 %: open +0.2 s, sort +0.3 s, unload +0.2 s, vision +0.1 s), every module sorted as before; the governor slowed **35 control steps** (the one-step command jumps), and let no commanded speed over 0.65 m/s through (it lets abrupt stops through: its largest acceleration, 13 m/s², is a stop); the scripted presentation's hand moves at **3.4 mm/s** at the image, under the capture limit with no wait.

These are proposals, to be confirmed with the v4.2 targets (phase 2), with the fair baselines measured under them; `tests/test_cell_actors.py` runs a module through the cell under them (the governor lets no commanded speed over the limit through; the image is taken under the capture limit).

## 7. Tests

`tests/test_cell_actors.py`:
- **defaults bit for bit:** a whole short scripted shift (3 modules, the planned testers, feel_v2 and search) and the learned cell's shift (seed 0's locked door and insertion, 2 modules) have the fingerprints v4.1's code (b451562) gave them: the records' v4.1 fields, events, door moves, activities, timeline and the final simulation state;
- **each new slot takes a stand-in learned actor:** with all four the shift is the scripted one bit for bit, every job judged by its env, every contract kept; a stand-in that waits lets the cell tick on; a place that never lets go is finished by the hand-back;
- the slots by name, the per-skill streams, the per-skill KPIs;
- **the locks:** the table is the v4.1 locks of `docs/v4_1_targets.md`; `learned_cell` by seed, by skill and leave-one-out; any slot's run checked against its lock's hashes (a fake locked place run); the final-shift guard refusing a learned place with no lock;
- **the speed limits:** the cosine profile of `cosine_steps` keeps them; the governor holds speed and acceleration on a jump and a reversal; a module through the cell under the proposed limits;
- **the equivalence pattern per skill** (the actor through its live env = the env's own episode), run for the insertion, skipped for each new skill until its env exists.

`tests/test_cell_learned.py` (PolicyInsertion's equivalence, unchanged) and `tests/test_test_cell.py` pass as before.

## 8. Merging with the baselines branch (v42-baselines)

This branch keeps to the slot mechanism, the generic actor, the locks and guards, the records and the speed limits; the scripted motions, the sensing and the tray place are the baselines branch's. Where the two touch (`control/test_cell.py`, `evaluation/test_cell.py`, `control/scripted_cell.py`, `environments/insertion.py`), the merge is by hand but mechanical:
- **`sort`:** this branch moves the tray-place motion out of `sort` into `put(part, where, pocket, rec)` (the place slot's script); the baselines' `if self.tray_place_on: self.tray_place(part, rec, which, pocket)` goes into `put`, before the v4.1 branches. A place that records itself (`tray_place` appends to `rec.places`) is joined with the slot's record into one entry (`place_job`).
- **`ModuleRecord.places`:** both branches add it; keep one line.
- **`unload`:** the baselines' `seen = self.seen(cube)` goes before the slot call; `seen` is passed to the slot (`run_slot("unload", ..., seen=seen)`).
- **The controller's arguments:** the baselines add `sensing`, `place` (a TrayPlaceConfig) and `camera`; this branch adds `slots`, `speed_limit` and `check_contracts` (named so that nothing collides). The same in `run_shift`, whose config both name "only when set".
- **The pick:** the slot's script calls `ctl.pick_for(part, tester)` and `ctl.pick(part)`, so the baselines' camera-aimed overrides of both apply unchanged. A learned pick is handed `seen=None` today; once the cell's sensing exists, `PolicyPick` should pass `ctl.seen(part)`.
- **`scripted_cell.py`:** the speed limit touches the primitives' step counts (`move_joints`, `drive_to`, `vertical`, `line`) and `step`; the baselines touch `pick`. **`insertion.py`:** this branch changes `InsertionController.step`; the baselines change the weld's torque scale in `setup`.
