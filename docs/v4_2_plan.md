# v4.2 plan: the robot's remaining jobs in the test cell, learned

*Approved by the user on 2026-11-29, with the four decisions of section 9 as recommended. Drafted the same day, after the v4.1 release. It builds on three pieces of evidence gathered first:*
- *a survey of the code (what each job does today, and what can be reused);*
- *research into industry practice and the literature for each job (`research_v4_2_rl_cell.md`, kept with the project brief, not in the repo);*
- *feasibility probes that measured today's scripts under realistic sensing ([v4_2_probes.md](v4_2_probes.md)).*

*Nothing here is a target yet. As in v4.1, targets, evaluation sets and their digests go into `v4_2_targets.md` after the fair scripted baselines are measured and before any v4.2 training. The project's rules hold: 3 seeds; held-out sets drawn before training; Wilson 95 % intervals; exact McNemar tests on paired cases; a scripted baseline beside every learned result; every result reported as it comes, misses and ties included; at most 3 development rounds per skill, fixed here and not raised later.*

## 1. The goal

v4.1 left the cell with three learned jobs (opening the tester, inserting the module, closing the tester) inside a scripted process. **The user's goal is a cell in which every job the robot does is learned.**

| Step in the cell | v4.1 | Decision (user, 2026-11-28) |
|---|---|---|
| Barcode read (a fixed camera over the pick point) | camera | stays: the robot does nothing here |
| **Pick the module off the conveyor, keyed** | script | **RL** (v4.2) |
| Drive along the rail | motion command | stays: one axis, as a real 7th-axis controller |
| Open / close the tester | **RL** | stays RL |
| Insert into the nest | **RL** | stays RL |
| Electrical test | the tester | not a robot job |
| **Unload: pull the module out of the nest** | script | **RL** (v4.2) |
| **Present it to the vision camera** | script | **RL** (v4.2) |
| **Sort it into a tray pocket, the bin or rework** | script | **RL** (v4.2) |
| **Which tester to serve next** | rule | **RL** (v4.3) |
| Tray swap by an operator | simulated | stays |

**Split (user, 2026-11-28):**
- **v4.2:** the four motion jobs (pick, unload, present, sort), the plumbing for learned actors in the cell, and a cell comparison.
- **v4.3:** the scheduler, the all-RL cell against the scripted cell, and the full-process video.

Judging the barcode and the defects in the image stays vision code: that is image recognition (supervised learning), not RL.

## 2. What the evidence says

**Industry uses no RL for any of these jobs.** Real cells use fixtures, cameras with scripted motion, mechanical compliance and taught positions (research report). The research has working RL for each job, but it is strongest for contact tasks like v4.1's insertion. So the scripted versions are the norm, and **a learned skill can only claim a win where a fair script actually fails.**

**Today's scripts cheat.** They read the module's exact pose from the simulator, so they never fail. With the realistic sensing the user approved (a camera estimate: σ 0.8 mm per axis, clipped at 3 mm, plus yaw, as the insertion has), the probes measured:

| Job | Today's script, realistic sensing | A fair script (fixed) | Room for RL |
|---|---|---|---|
| **Unload** | jams in 93–95 % of pulls even with the exact pose; cocks every module about 8°; nest over 50 N in 3–4 % (unseen by the cell) | a compliant pull: 0 jams in 150, at most 9.1 N, about 0.75 s slower | **small:** time and force against the compliant pull; plus the drawer, where the module leaves cocked 3–6° in the hand |
| **Pick** | 200/200 held, right way round, but 0.6 mm median (2.3 mm max) off-centre in the fingers, against the ±0.03 mm the insertion trained on; insertion then drops (search 90 → 82 %, learned 98 → 95 %, 60 paired, indicative) | the same pick, camera-aimed | **downstream:** a pick that centres the module for the insertion |
| **Sort into a tray pocket** | a script bug turns every module 8–14° (with real 2 mm pockets: 72 % seated); fixed, into **real pockets** (phase 1, [v4_2_trays.md](v4_2_trays.md)): 87 % seated at 1 mm per side, 95 % at 1.5 mm, 97 % at 2 mm, 100 % at 3 mm; every miss rests leaning on a wall's top | the yaw-fixed place, to be strengthened first (a guarded descent that re-centres, and a lift-and-retry) | **at 1 mm per side, about 10 points** against the yaw-fixed place, before strengthening |
| **Present to the camera** | 100/100 labels seen, even with 40° of yaw error; the hand is nearly still at the capture | one computed pose per face | **none on reliability;** only time, under a capture speed limit |

## 3. The cell, as v4.2 changes it (for every actor, scripted and learned)

Every change is a configuration option, off by default, so v4.1's results stay reproducible bit for bit.

1. **Realistic sensing.** Every job sees a camera estimate of what it needs, not the true pose:
   - the module on the belt;
   - the module in the nest;
   - the module in the hand, after a grasp;
   - the pocket.

   The insertion has had this since v4.1.
2. **The same speed limits** for scripts and policies, so a speed win comes from better decisions, not faster motion.
3. **Fair baselines:**
   - the **compliant scripted unload** (done in phase 1, [v4_2_unload.md](v4_2_unload.md): 0 jams in 150, at most 9 N, +0.75 s), with a **2 ms force watch** on every unload;
   - the **yaw-fixed place** into **real tray pockets** (done in phase 1, [v4_2_trays.md](v4_2_trays.md)), **strengthened** before it is measured as the baseline: a guarded descent that backs off and re-centres on meeting a wall, and a lift-and-retry for a module left leaning;
   - for the pick, the cell's keyed pick, camera-aimed;
   - for the presentation, the cell's computed presentation pose.
4. **Force watches** on every contact job at the 2 ms physics step: the unload, the place, and the insertion as now. This means no cell can damage a nest or tray unseen, as the v4.1 unload did.
5. **Real tray pockets** with walls: 1 mm per side with a 1.5 mm lead-in (decision 4).
6. **A stiffer grasp assist in rotation** (torque scale 5, decision 5), so no actor meets the v4.1 weld's rotational give.

## 4. The four skills

Each skill is trained with PPO in its own environment and run in the cell live on the cell's own scene, as v4.1's insertion is (`PolicyInsertion`): the same code and the same physics, bit-identical to the environment's episode. Each skill's episodes start from the real hand-overs of the step before it: a pool drawn from the cell's own states, not idealised starts.

### 4.1 Sort: placing into a tray pocket (first: the most room)

- **Task:** carry the module to a free pocket and seat it, upright, inside the walls. FAIL-bin drops and REWORK placements are part of the same skill: the bin is a wide target, and REWORK is a smaller tray.
- **Starting point:** the insertion's environment, controller and reward, pointed at a pocket instead of a nest. The policy is given the target pocket's estimated pose. Training covers all pockets, partly filled trays, and the tray's pose and estimate error.
- **Fair baseline:** the yaw-fixed compliant place with a force stop (and a spiral search on early contact, if the tray spec makes that the industrial norm).
- **Measures:** seated in the pocket; jams or tips; never knocks a neighbour; force on the tray; time.
- **Why first:** the probes show the fixed script misses about 1 in 5 pockets at 2 mm. A learned skill can win here on reliability, as the insertion did.

### 4.2 Pick for insertion (second)

- **Task:** pick the keyed module off the conveyor the right way round, from the camera estimate, **so that the next insertion succeeds**. It is judged downstream: by the insertion it leads to, and by the module's offset in the hand. A grasp that lifts the module but leaves it 2 mm off-centre is not a success.
- **Starting point:** the learned grasp (`grasp_anypose9`, 100 % on belt picks in v3.2), in the test cell's scene. It is told which face carries the key (the keyed-grasp rule today), because the grasp cannot see the rib.
- **The insertion must be re-checked on realistic grasps.** v4.1's insertion trained on grasps accurate to ±0.03 mm. If its success drops on the camera-aimed pick's grasps (probe: 98 → 95 %, indicative), it gets **one retraining round on a pool of realistic grasps**, counted inside this skill's 3 rounds. The locked v4.1 insertion stays the reference.
- **Fair baseline:** the cell's keyed pick, camera-aimed, followed by the same insertion.
- **Measures:** pick held and the right way round; offset in the hand; the next insertion's success and time.

### 4.3 Unload: extraction from the tight nest (third)

- **Task:** grasp the seated module from the camera estimate and pull it out of the nest, without jamming, cocking or overloading it, and leave it straight in the hand. (The drawer's 3–6° cock found by the probes is a simulator artifact, the grasp assist's weak hold in rotation, and is removed for every actor by the stiffer grasp of section 3; it is not room for RL.)
- **Starting point:** the insertion's environment in reverse: its scene, nests, per-episode variation, camera belief, compliant action layer, force watch and sets. The start is the module seated and released (the insertion's end state); it needs a "close the gripper" action. Expect to need the insertion's curriculum from the start: pure PPO hovered in v4.1's first insertion round.
- **Fair baseline:** the compliant scripted pull. It already clears 150/150 at ≤ 9.1 N.
- **Measures:** clear; peak nest force (2 ms); tilt in the nest and in the hand; time.
- **Honest expectation:** a near-tie on success. Wins can come only on time (the compliant pull takes 0.75 s more than today's) and force (it peaks at about 9 N).

### 4.4 Present to the vision camera (fourth)

- **Task:** bring the held module to the vision camera and show its label and defect face, fully and sharply, then move on.
- **Starting point:** a small environment on the cell's scene. The reward comes from geometry: the face's angle to the camera, the label's place in the image, fingers not covering it. The rendered inspection image is the evaluation check. The module's place in the hand is randomised (it comes from the learned unload). There is **a capture speed limit:** the renderer has no motion blur, so a picture taken mid-swing would look perfect, which is not realistic.
- **Fair baseline:** the computed presentation pose, stop and shoot.
- **Measures:** label seen (the cell's own inspection rule); time; hand speed at the capture.
- **Honest expectation:** a tie on reliability. Any win is time.

### 4.5 What stays fixed

The door and the insertion are v4.1's locked policies. The insertion is retrained only if section 4.2 shows it needs to be.

## 5. Evaluation

- **Per skill:** a development set, a final one-shot set and a stretch set, drawn before training. The hand-off pools come from the cell's real states. Each skill is compared with its fair script on the same episodes.
- **Sample sizes:** claiming at most 1 % failure needs about 300 clean trials per condition, so the final sets have at least 300 episodes per seed.
- **Ties are results.** Where the fair script is already near-perfect (extraction, presentation), the target is "as reliable, and faster or gentler", and a tie is reported as a tie.
- **The v4.2 cell:** every learned motion skill (pick, insertion, door, unload, present, sort) against the fully scripted cell with the fair baselines, on fresh held-out shifts, each seed judged separately, as in v4.1. The scheduler stays the rule in both cells until v4.3. The measures are throughput, modules not tested, quality, and the force watches. **Leave-one-out cells** (one learned skill swapped back to its script at a time) show which skill moves the cell's numbers.
- **The v4.1 cell numbers are not comparable:** the cell changes (sensing, pockets, the compliant unload). Fresh scripted baselines are measured in the new cell.

## 6. Phases and time

| Phase | What | Gate | Estimate |
|---|---|---|---|
| 0 (done) | probes, survey, research | the room for RL per job is known | done |
| 1 | the cell changes (section 3): realistic sensing, speed limits, the compliant unload and the real pockets (both in progress), force watches; the generic learned-actor interface and its slots; equivalence tests | all of v4.1 reproduces bit for bit with the defaults; the fair baselines are measured | 3–4 days |
| 2 | fair baselines measured on each skill's development set; **`v4_2_targets.md` for the user's approval** | the user approves the targets | 1 day |
| 3 | the four skills in the order of section 4, at most 3 rounds each; locks; one-shot runs | per skill, as in v4.1 | 12–16 days |
| 4 | the v4.2 cell: the lock, then the final shifts once; leave-one-out cells | the cell result as it comes | 2–3 days |
| 5 | write-up, model cards, release | the user approves the release | 1 day |

**About 20–25 working days.**
- Training is the long pole: about 50–75 h of machine time for 3 seeds × 2–3 rounds of four skills. For reference, v4.1's insertion took 5.7–7.5 h per seed for 2M steps, the door 1.3–2.75 h per round, and v3's grasp 3.4 h per 1M.
- The laptop is shared, with 14 GiB for WSL. Each training run takes about 3.5–4.3 GB, so 2–3 can run at once.
- About two agents at a time: one building the next skill while another trains.

## 7. Risks

1. **No room against a fair script** (extraction, presentation). Mitigation: the targets say so in advance, and ties are reported.
2. **Chained skills move each other's starts.** A learned pick changes the insertion's grasps, and a learned unload changes what the presentation and the sort start from. Mitigation: hand-off pools from the cell's real states, and the insertion re-check in section 4.2.
3. **Pure PPO stalling on contact tasks,** as in v4.1's insertion round 1. Mitigation: start from the insertion's proven recipe (curriculum, compliant layer, keypoint progress).
4. **Simulation artefacts that a policy can exploit:**
   - the grasp assist (a weld: no slip in the fingers, and, at its v4.1 setting, weak in rotation; v4.2 stiffens it, section 3);
   - no motion blur;
   - contacts at sub-millimetre clearances.

   Mitigation: the speed limit at capture, the force watches, the stretch sets, and stating each limit beside the result.
5. **Compute on a shared machine.** Mitigation: memory guards, at most 2–3 trainings at once, and the order in section 4 (the most room first).

## 8. v4.3, in outline (planned later)

- **The scheduler.** The cell change approved on 2026-11-28 gives it real decisions:
  - tests of about 60–240 s by module and tester;
  - testers that occasionally false-fail a good module, so a retest on another tester pays off;
  - a buffer spot for modules awaiting retest.
- **A fast model of the cell first,** built from the logged shifts, and a **headroom gate**: the best schedule found offline (a CP-SAT or MILP solver, or search) must beat the best simple rule by at least 3–5 %, or the cell changes further, or the finding is reported. Then a masked-PPO scheduler is trained, against several dispatch rules.
- **The all-RL cell** against the scripted cell on fresh held-out shifts.
- **The full-process video:** one module through the whole cell, every robot step learned, then a sped-up shift beside the scripted cell.

## 9. Decisions (user, 2026-11-29)

1. **The plan is approved,** with its order: sort, pick, unload, present.
2. **The insertion re-check:** if the insertion's success drops on realistic grasps, it is retrained once on a realistic grasp pool, counted inside the pick's 3 rounds; the locked v4.1 insertion stays the reference.
3. **The conveyor:** today's indexed belt (it stops at the pick point). A belt that keeps moving is a candidate for later.
4. **The tray clearance:** 2 mm per side, unless the realistic tray spec found in phase 1 says otherwise; confirmed before the targets.
   - **Updated by the user on 2026-11-29, after phase 1's tray work:** the realistic spec for a formed tray is about **1 mm per side with a 1.5 mm lead-in**, and it is the only clearance measured with a real gap for a learned place (the yaw-fixed script seats 87 % there, 97 % at 2 mm). **1 mm per side is used**, and the scripted place is **strengthened first** (a guarded, re-centring descent and a lift-and-retry), so the comparison is with the best script an integrator would write.
5. **The grasp assist is stiffened in rotation (torque scale 5) for every actor in v4.2** (user, 2026-11-29). At v4.1's setting the module swings 3–4° in the fingers when lifted across the drawer, even off a bare bench: a simulator artifact a policy could "beat" for a hollow win. Off by default, so v4.1 reproduces; it changes the insertion's grasp conditions, which the insertion re-check of decision 2 covers.
6. **After phase 1's baselines (user, 2026-11-29): option A.** With the stiffer grasp and the strengthened scripts under realistic sensing ([v4_2_baselines.md](v4_2_baselines.md)), no v4.2 job has a reliability gap left against a fair script: place 300/300 with the retry (97 % without), unload 300/300 with no jam, pick 200/200, presentation 100/100; the gap the place showed came mostly from the soft grasp. **All four jobs are still learned** (the user's goal: every robot job in the cell learned), with targets of **as reliable as the fair script, and faster or gentler, at the same speed limits**; ties are reported as ties. One fairness fix first: the scripted place's retry must check the seat with a sensor a real cell would have (force or height at the gripper, or the vision camera), not the simulator's exact in-pocket rule. The learned insertion's re-check (decision 2) is not triggered: 99 % from realistic grasps (search 84 %). v4.1's cell numbers are not comparable (the stiffer grasp alone lifts the search insertion from 74 to 84 %).
