# v4.2: the scripted compliant unload, the unload's force watch, and the drawer's cocked grasp

*Built 2026-11-29 on branch `v42-unload` (from main `94df9e8`). It follows the v4.2 probes ([v4_2_probes.md](v4_2_probes.md), section 1): the cell's unload jams, and a scripted compliant pull removes the jam, so the compliant pull is the fair scripted baseline for a learned extraction. Nothing here changes a v4.1 result: the cell's default unload is v4.1's, bit for bit (tested).*

## 1. What was built

**The pull, an option of the cell's unload.** `ScriptedTending.unload(part, tester, pull=None, seen=None)` (`src/polypanda/control/scripted_tending.py`):
- `pull="script"`: v4.1's pull, the cell's vertical move straight up. **The default** (`ScriptedTending.pull = "script"`).
- `pull="compliant"`: the compliant pull (`control/extraction.compliant_pull`), out of a tester's nest. Without a tester (a re-pick at the conveyor), or if the grip did not hold, the vertical move is used.
- `seen=(centre, faces_yaw)`: aim the grasp at an estimate of the module (e.g. a camera's) instead of its simulated pose (the default, as v4.1).
- The cell: `TestCellController(..., unload="compliant", pull_config=CompliantPullConfig(...))`; `evaluation/test_cell.run_shift(..., unload=...)`; `scripts/run_test_cell.py --unload compliant`.

**The compliant pull, step by step** (the probe's, unchanged in substance):
1. The grasp's preload is let go: for `preload_steps` control steps the hand is commanded where it rests (the measured hand plus the servos' sag under the arm's and module's weight). The closing fingers leave the module pressed against a nest wall; this releases it.
2. The hand rises at `speed`. Across the nest's axis it floats at its rest target and backs off along the horizontal contact force (`gain`, at most `max_backoff` per step, above `contact_force`); its yaw backs off the contact twist (`yaw_gain`, at most `max_yaw_step`, above `twist`).
3. The rise holds while the contacts pull the module down with `hold_force` or more.
4. Once the module's bottom has risen the nest's depth plus `margin` above where it was at the grip, the cell's vertical move takes over (and after `max_steps` at most).

It uses what a Panda measures: joint positions and the external force and twist (the Panda's estimate from its joint torque sensors; here summed from the contacts, as the learned insertion's controller does).

**`CompliantPullConfig`** (`src/polypanda/control/extraction.py`), defaults = the probe's values:

| Field | Default | Meaning |
|---|---|---|
| `preload_steps` | 4 | control steps (0.2 s) at the rest target before rising |
| `speed` | 0.03 m/s | the rise |
| `contact_force` | 2 N | horizontal force below which the hand does not back off |
| `gain`, `max_backoff` | 0.05 mm/N, 1 mm | back-off along the horizontal contact force, per step |
| `twist` | 0.2 N m | twist below which the yaw does not back off |
| `yaw_gain`, `max_yaw_step` | 2e-4 rad/(N m), 0.005 rad | the yaw's back-off, per step |
| `hold_force` | 15 N | the rise holds while the contacts pull down this hard |
| `margin` | 5 mm | over the rim, then the vertical move takes over |
| `max_steps` | 200 (10 s) | the compliant phase's limit |

**The force watch during the unload** (`NestForceWatch`, `TestCellController.unload`). Every unload out of a tester's nest now records, in the module's record (`ModuleRecord.unloads`): the tester, the pull, start and duration, **the peak nest force at every 2 ms physics step** (the InsertionEnv definition: module against the tester, a drawer's tray, the bench under a nest on the bench; the 50 N damage limit applies) and, beside it, at the cell's 50 ms control steps; whether the module is held; its tilt in the hand at the end; and the compliant phase's record. The shift's KPIs gain `unload` (count, peak force median/max, over 30 N, over 50 N, tilt median/max, cocked over 2°, time). The watch only measures: `ScriptedCell.step` steps the physics 2 ms at a time while a physics hook is set, which is bit-identical to MuJoCo's 25-step call.

**Tests** (`tests/test_extraction.py`): the default unload reproduces a verbatim copy of v4.1's unload bit for bit (positions, velocities, warm start, time, commands) at a lid, a drawer and a pneumatic tester, with the watch running; the compliant pull clears a seated module (pushed within its clearance) at all three, held, under 15 N; the watch's force equals InsertionEnv.nest_force; the pull's name is checked.

## 2. The extraction comparison through the cell's code

`probes/pr_extract_cell.py`: probe 1's 150 episodes (51 lid A, 53 drawer B, 46 pneumatic C; the same seeds, so the same nests, seated starts and camera errors as `pr_extract.py --aim camera`), each unloaded by `ScriptedTending.unload` aimed at the **camera's estimate** of the module (`seen`), with the cell's force watch running. Results: `results/v4/v42_unload/extract_camera_{script,compliant}.json`; summaries by `probes/pr_analyze_cell.py`. Rates with Wilson 95 % intervals.

| 150 unloads, camera aim | `pull="script"` (v4.1, the default) | `pull="compliant"` |
|---|---|---|
| Out and held at the carry height | 150/150 | 150/150 |
| **Jammed** (weld stretched > 2 mm while in the nest) | **142/150 = 94.7 %** (89.8–97.3) | **0/150 = 0 %** (0–2.5) |
| **Cocked > 2° in the nest** | **150/150 = 100 %** (97.5–100) | **0/150 = 0 %** (0–2.5) |
| Nest force > 30 N (2 ms) | 72/150 = 48.0 % (40.2–55.9) | 0/150 = 0 % (0–2.5) |
| **Nest force > 50 N (2 ms)** | **6/150 = 4.0 %** (1.8–8.5) | **0/150 = 0 %** (0–2.5) |
| … at the cell's 50 ms sample | 0/150 | 0/150 |
| Peak nest force, whole unload, median / p90 / max | 29.5 / 42.6 / 60.2 N | 8.0 / 14.8 / 28.9 N (the pull itself: 6.3 / 8.4 / 9.1 N; the higher ones are the fingers closing on a camera-misaimed module, before any pull) |
| Tilt in the nest, median / max | 7.7° / 10.3° | 0.7° / 1.1° |
| Tilt in the hand after 1 s held, median / max: A lid | 0.9° / 2.2° | 0.3° / 0.8° |
| … B drawer | 5.8° / 6.5° | **2.8° / 3.0°** |
| … C pneumatic | 1.0° / 2.6° | 0.3° / 0.7° |
| Cocked > 2° in the hand after 1 s | 57/150 = 38.0 % (A 1, **B 53/53**, C 3) | 53/150 = 35.3 % (**all B: 53/53**; A 0/51, C 0/46) |
| Clean (out, ≤ 50 N, never > 2° in the nest or the hand) | 0/150 = 0 % (0–2.5) | 97/150 = 64.7 % (56.7–71.9): A and C 97/97, B 0/53 |
| Unload time, median (A / B / C) | 7.0 s (6.9 / 9.15 / 6.9) | 7.7 s (7.7 / 9.9 / 7.7): **+0.75 s** |
| Compliant phase | – | 16 steps (0.8 s) every time; the rise never held; never timed out |

**The new code reproduces the probe exactly.** The script pull's rows match the probe's camera/script column (94.7 %, 48.0 %, 4.0 %, max 60.2 N), and the compliant pull's whole-unload peak equals the probe's max(grip, pull) peak in every one of the 150 episodes (difference 0.0 N).

**The cell now sees it.** The 2 ms watch records 6 unloads over 50 N with today's pull; the cell's 50 ms sample of the same force records none, as the probe found.

## 3. The drawer's cocked grasp: the cause

**Not the drawer, not the nest, not the weld's anchor.** The module leaves the nest level (0.2° with the compliant pull) and turns in the hand during the cell's vertical move up to the carry height: in a traced drawer unload the module's rotation from where the grasp-assist weld holds it grows from 0.2° at the rim to 3.2° at the top, steadily with height, **about the fingers' closing axis** (the hand's y; under 0.05° about the other two axes). The hand itself does not turn (under 0.1°).

**It is the across-the-drawer grasp's orientation, with the rise's speed.** `probes/pr_drawer_tilt_cause.py` lifts a module off the **bare bench** at tester B's rail stop (no tester, no nest, no drawer) with the cell's own pick moves (`results/v4/v42_unload/drawer_tilt_cause.json`). Rotation from the weld's target, about the closing axis, at the top / after 1 s:

| Lift (cell's vertical, 0.1 m/s unless stated) | At the top | After 1 s |
|---|---|---|
| Fingers closing radially (as at a lid: the cell's pick) | 0.28° | 0.24° |
| **Fingers closing tangentially (as across the drawer)** | **3.95°** | **3.43°** (the other way round: 3.94° / 3.41°, mirrored) |
| … rising at 0.025 m/s | 0.03° | 0.02° |
| … at 0.05 m/s | 2.8° | 2.4° |
| … at 0.075 m/s | 3.6° | 3.1° |
| … elliptic friction cones | 4.4° | 4.2° |
| … no torsional friction at the module (condim 3) | 2.1° | 0.7° |
| … the weld 4x stiffer (solref 0.005) | 0.39° | 0.04° |
| … the weld's rotational weight (torquescale) 5 | 0.26° | 0.02° |
| … torquescale 20 | 0.03° | 0.00° |

Reading:
- At the drawer the fingers must close across it (the hand passes between the drawer's front plate and the box only that way), which at tester B's pose puts the closing axis **tangential** to the robot. At a lid it is radial.
- During the cell's 0.1 m/s rise the pads drag the module in their own plane (about 11 N along the radial direction, measured on the bench) and turn it about the closing axis. That is the one rotation the fingers resist only by friction at the pads. The grasp-assist weld (a disclosed simulation stand-in for a firm grip) is weak in rotation for a 97 g module at its default setting (solref 0.02, torquescale 1), so the module turns about 3–4°.
- Once turned, the pads' static and torsional friction hold it there against the weld: it relaxes only about 0.5° in 1 s, and keeps about 2.8° in the hand at the end of the unload (5.8° after today's jammed pull, which starts it cocked).
- Below about 0.03 m/s nothing turns, and a weld 4–5x stiffer in rotation holds it square.

**The fix: proposed, not made.** No contained change to the scripted unload removes it cheaply:
- rising slowly costs about 7–10 s per drawer unload (0.25 m at 0.025 m/s);
- turning the wrist back to a radial grasp early is blocked by the drawer: the hand has to rise above the box (about 0.18 m of the 0.25 m rise) before it can turn.

The cause is in the grasp-assist weld: in the simulation, not the script. **Proposal for v4.2:** engage the grasp-assist weld with a rotational weight (torquescale) of 5 instead of 1 (`Workcell.attach`; a new config field, default 1 so v4.1 stays reproducible). Measured on the 53 drawer unloads above (compliant pull, camera aim; `extract_camera_compliant_torquescale5_TB.json`): **cocked > 2° in the hand 0/53 (0–6.8 %)**, against 53/53 now; tilt in the hand 0.7° / 0.9° (median / max; that is the hand's own 0.7° tilt); the rest unchanged (0 jams, ≤ 0.6° in the nest, max 27.2 N at the grip, 9.9 s). But it changes every grasp in every cell (picks, carries, insertions, the learned insertion's training conditions), so it is a v4.2-wide change. All baselines and the learned skills' evaluations would have to be re-measured under it, and it should be decided before the v4.2 baselines are fixed.

## 4. Cell shifts with the compliant unload

These shifts use the scripted cell (`feel_v2` door, frozen search insertion, the planned lid, drawer and pneumatic testers, camera nest belief, 45 s tests), 30 modules each, on dev seeds 1 and 2. They were run at `e5409ce` (the code commit; the tree had only docs and results staged), one shift per process. Results: `results/v4/v42_unload/scripted_planned{,_compliant}_n30_seeds{1,2}.json`.

**The default reproduces v4.1, whole shift.** Seed 1 with the default pull, run on this branch with the new force watch running, matches v4.1's dev scripted shift 1 (`results/v4/test_cell/v41_cell_dev/`, run at `72c0941`) exactly: every KPI, every module record, the testers' timeline, the robot's activities and the door log. The only addition is the watch's record.

| Dev shift (30 modules) | v4.1 scripted (seed 1 / 2) | Default pull, this branch (seed 1) | **Compliant unload (seed 1 / 2)** |
|---|---|---|---|
| Judged modules per hour | 48.1 / 48.6 | 48.1 | **47.7 / 47.9** |
| Sorted; correct | 29, 28 / 30, 29 | 29, 28 | 29, 28 / 30, 29 |
| Not tested; escapes; false rejects | 0; 0; 1 / 0; 0; 1 | 0; 0; 1 | 0; 0; 1 / 0; 0; 1 |
| Insertion first try; max force | 93 %; 10.5 N / 93 %; 11.9 N | same | same |
| Operator interventions | 1 ("jammed in the nest") / 0 | 1 | 1 (the same module) / 0 |
| Door moves failed | 0 / 0 | 0 | 0 / 0 |
| Shift length | 2168 / 2223 s | 2168 s | 2191 / 2253 s (+23 / +31 s) |
| Unload, mean activity time | 7.7 / 7.75 s | 7.7 s | 8.4 / 8.5 s |
| **Unload watch** (32 unloads per shift): peak nest force median / max | (not watched) | 29.9 / 52.6 N | **7.4 / 83.7 N** · **7.4 / 14.0 N** |
| … unloads over 30 N; over 50 N | (not watched) | 16; 1 | **1; 1** · **0; 0** |
| … cocked > 2° in the hand at the end | – | 11 (the drawer's) | 11 · 11 (the drawer's) |

- **Nothing else breaks.** The compliant unload changes only the unload's time (about +0.75 s each, 0.4–0.7 judged modules per hour) and its force. The same modules are sorted, tested and failed.
- **The watch found what v4.1's own shift did unseen:** with today's pull, half of shift 1's unloads (16 of 32) passed 30 N, and one passed 50 N.
- **The one force over 50 N with the compliant unload** (83.7 N; 52.6 N with today's pull) is v4.1's own "jammed in the nest" module on shift 1. It would not seat in the drawer twice, and lies cocked about 21° on the nest. On the second unload the grip did not hold, so no pull of either kind ran (the compliant pull needs a held grasp). The force came from the fingers and hand on a stuck, cocked module before an operator cleared it. That is a failed-insertion recovery problem, not the pull's. It is the only unload of the two compliant shifts over 14 N.

## 5. What this means for v4.1 and the v4.2 plan

- **v4.1's results are untouched.** The default is v4.1's pull bit for bit: the unit test, and a whole dev shift reproduced exactly.
- **The fair scripted unload baseline exists:** `unload="compliant"`. Against it a learned extraction can win only time (about 0.75 s per unload) and force (its pull peaks at 9 N). As the plan expects, success is a tie.
- **The drawer's cocked grasp is a simulator effect, not RL headroom.** It comes from the grasp-assist weld being soft in rotation, together with the across grasp and the rise's speed. A policy could "win" there by rising slowly or by other ways of handling the weld artifact; that would be exploiting the simulator. The plan's line "wins can come ... on the drawer's cocked grasp" should be read in that light. **Decide the weld's torquescale before the v4.2 baselines are measured.** It touches every grasp, including the learned insertion's training conditions; the plan already plans fresh baselines in a changed cell.
- The plan's caveat "the rigid grasp weld (no slip in the fingers)" needs a correction: the weld is not rigid in rotation for these light modules. It is what lets the module turn 3–4° in the pads.
- **Force watches:** the unload's 2 ms watch is in. The cell's insertion watch is still the 50 ms one; the learned insertion's own env watches at 2 ms.
