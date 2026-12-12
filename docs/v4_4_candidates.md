# v4.4 candidates (a proposal, not decisions)

**Status: PROPOSAL, written 2026-12-11. Nothing here is decided, approved or started. No simulation, training or evaluation was run for it.** Every number is copied from a committed file, named where it is used. The branch is `v44-candidates` (from main `6f61c9e`); it changes no v4.2 or v4.3 doc, target, set, config or lock.

*v4.4 is the version after v4.3, the learned scheduler ([v4_3_plan.md](v4_3_plan.md) on `v43-plan`). This document collects what v4.2 left open, what each candidate would learn, the scripted baseline it would be judged against, what it would cost on this machine, what could go wrong and what a target could look like. It ends with a recommended order and the questions only the user can answer. If a candidate is adopted, its targets go into a `v4_4_targets.md` before any v4.4 training, under the project's usual rules: the learned skill is the headline and the fair scripted baseline runs beside it on the same episodes; targets and held-out sets (with digests) are committed before training; 3 seeds, each judged on its own; 95 % Wilson intervals, exact McNemar tests on paired episodes, paired bootstraps for medians; at most 3 development rounds per skill, fixed in advance; one-seed pilots judged on training-stream episodes only; a lock commit, then one one-shot run; every result reported as it comes, misses and ties included. Simulation only.*

**Two v4.2 outcomes are still open while this is written**, and several candidates depend on them:
- **The unload's round 3** (pilot 2 of variant B, rerun from scratch on 2026-12-11 evening; `docs/v4_2_unload_r3.md` section 13 on `v42-unload-r2`). If its gate or its lock rule fails, the unload stays scripted for v4.2 (`docs/v4_2_targets.md` section 4.3 on `v42-unload-r2`).
- **The v4.2 cell's final shifts** (C1-C5, `docs/v4_2_cell.md` on `v42-cell`): door forces per move kind, operator interventions, failures by stage and each place's hand-off error come from them.

**Sources** (branch named where the file is not on main):
- the earlier candidate docs: [v3_2_candidates.md](v3_2_candidates.md); `docs/v4_2_candidates.md` on `v42-candidates`;
- the README roadmap and its "Later" row, on `v42-figures`; `docs/v4_2_release_checklist.md` section 8 (the "What I learned" shortlist) on `v42-figures`;
- the v4.2 outcomes: `docs/v4_2_targets.md` on `v42-integration` (place and pick one-shots, sections 4.1-4.2; presentation, 4.4) and on `v42-unload-r2` (section 4.3); `docs/v4_2_unload_r2.md` and `docs/v4_2_unload_r3.md` on `v42-unload-r2`; `docs/v4_2_present_env.md` and `docs/v4_2_present_r1.md` on `v42-present-env`; `docs/v4_2_cell.md` on `v42-cell`; `docs/v4_2_pick_r1.md` on `v42-pick-r2`; [v4_2_place_r2.md](v4_2_place_r2.md);
- `docs/v4_2_r3_post.md` section 6 on `v42-r3-post`;
- `docs/future_place_tolerance.md` on `future-place-tolerance` (44ce9ea; a proposal; its tolerance reading, section 4 and `results/future/place_tolerance/`, at 5de1669: see section 11);
- `docs/v4_3_plan.md` on `v43-train-ready` (sections 10.4 and 13), `docs/v4_3_headroom.md` on `v43-headroom`;
- older: [v4_1_targets.md](v4_1_targets.md) (the v4.1 cell's door forces), [robustness.md](robustness.md) (Milestone 6.1).

## 0. The short version

| # | Candidate | Learned | Scripted baseline | Rounds | Training (run-hours) | Depends on |
|---|---|---|---|---|---|---|
| 1 | **Hand-off tolerance:** a place v2 that takes off-centre hand-offs, paired with a centred unload v2 if the learned unload is not locked | place v2 (and unload v2) | the speed-matched place, told the same belief; a conditional scripted re-grip | 1-3 (each skill) | 18-20 per place round; about 16.5 per unload round | unload round 3; the v4.2 cell's hand-off errors |
| 2 | **Pick for out-of-pose (quarter-turned) modules** | pick v2, trained on every quarter turn | the speed-matched pick (300/300 on the stretch set) | 1-3 | about 8-12 per round | none in v4.2; a feeder decision |
| 3 | **Gentler by design:** a force-aware learned skill, the pick first, the door in the cell after a diagnosis | pick v2 (then door v3) with a force constraint | the same speed-matched script (and `feel_v2` for the door) | 1-3 | as 2; door unknown | the v4.2 cell's door forces |
| 4 | **Robustness, sim-to-real style:** an evaluation-only suite (sensing noise, control latency, timing jitter, contact physics) over every locked skill and its script, then training only where a learned skill falls behind | none at first; domain randomization where the suite says | each skill's script, same perturbations | 0 + 1-2 per skill that needs it | about 20 CPU-h of evaluation, then as the skill | none |
| 5 | **A second learned presentation, only if the ceiling allows** (judged on off-centre hand-offs, not time) | presentation v2 with a near-pose curriculum | the speed-matched presentation | 0 (ceiling) + 1-3 | about 1 per pilot; 1.5-2.5 per seed | candidate 1 and a locked learned unload |
| 6 | **A learned recovery inside the test cell** (re-seat or re-pick after a failed place) | a recovery skill | a scripted re-grip; the operator call | 0 (count) + 2-3 | unknown (a new env) | the v4.2 cell's failure counts |

Considered and folded in, not a candidate of its own (section 8): the README's **"Later" row** (camera cube positions; a symbolic cell where a failure costs time), and **joint fine-tuning of unload and place** (folded into candidate 1 as a later step).

**Note of 2026-12-11 (late), section 11:** the place's tolerance reading puts candidate 1's binding axis along the fingers, on the low side (a cliff at 2 mm low for place seeds 0 and 1), not along the pads; candidate 1's ranges change, the order does not.

**Recommended order (section 9):** first the measurements that need no training (candidate 4's suite and the ceiling checks of 1, 3, 5 and 6); then **1**; then **3 on the pick**; then **2**; then 4's training where its suite finds a gap; 5 and 6 only if their ceilings and counts allow.

**Units used for cost.** A *round* is one 3-seed training, its development evaluation and the diagnosis, as in v4.2. *Run-hours* are the wall hours of one training process on this machine (16 cores, 14 GB for WSL; at most two trainings at once, for memory). Measured references: a 4M-step unload run takes about 5.5-7 h (`v4_2_unload_r3.md` sections 2 and 9: pilot 1 7 h 04 min with other jobs); the place's 1M-step round-2 seeds took 5:54-6:18 h ([v4_2_place_r2.md](v4_2_place_r2.md)); a pick round is about 2-3 h per seed (`v4_2_targets.md` section 8); a presentation pilot ran about 59 min (`v4_2_present_r1.md` section 11); a physics cell shift of 30 modules is 0.25 CPU-h (`v4_2_cell.md` section 5).

## 1. What v4.2 says, for v4.4

### 1.1 The results, briefly

| Skill | v4.2 verdict (per seed) | Time | Force | Source |
|---|---|---|---|---|
| Place | win, win, win (620 / 619 / 623 of 624) | 1.45-1.55 s faster | p90 tray force 1.69-1.91× the script's (P3 missed) | `v4_2_targets.md` 4.1 |
| Pick | miss (K2), win, win (300/300 held each) | 2.00-2.35 s faster | median peak force 1.90-1.94× (K4 missed) | 4.2 |
| Unload | round 2 locked nothing (seed 1 192/200 on dev); round 3 pending | 1.35-1.55 s faster on dev | nest-force p90 1.47-1.65× on dev (U3 missed) | `v4_2_unload_r2.md` 6.1-6.5 |
| Presentation | stopped after three pilots (0/60 at every validation of pilot 3); scripted | out of reach: at most about 0.40 s against the 0.5 s bar | n/a | `v4_2_present_r1.md` 11-12; `v4_2_present_env.md` 9.8 |

### 1.2 The lessons that shape every candidate (`v4_2_release_checklist.md` section 8)

- **L1, speed bought with force.** Every learned v4.2 skill is faster and harsher than its script (the table above). The pick's median peak force sits at 19.98-20.33 N, exactly the reward's 20 N `force_soft`, where its force cost begins (`v4_2_targets.md` 4.2). v4.1 showed the same: the insertion's median nest force 15.3 against the search's 12.7 N, and the learned door in the cell at 45.8-120 N median per move kind (max 308 N) against `feel_v2`'s 2.8-15.3 N ([v4_1_targets.md](v4_1_targets.md), the final cell shifts). In v4.2's smoke shifts the door opened the drawer at 184-224 N (`v4_2_cell.md` section 5).
- **L2, judge a skill by the next skill.** Pick seed 0 held 300/300 and cost the insertion 10 against 2 (K2 missed, p 0.022). The learned unload's round-2 hand-offs, reliable by its own bar for two seeds, cost the locked place 80 to 202 of 312 places under models E and I (`v4_2_cell.md` sections 12 and 15).
- **L3, a policy finds the loopholes in its judge.** The cell's inspection rule read any white as a label (192 of 300 perturbed presentations without the label wholly in view); a presentation pilot captured blurred images with its command 55-58° ahead of the arm and gained by failing early (`v4_2_present_env.md` section 3; `v4_2_present_r1.md` section 8). The pick's force at the knee of its cost is the same pattern, in force.
- **L4, measure the ceiling before training.** The presentation could gain at most about 0.40 s against a 0.5 s bar and was trained anyway (`v4_2_present_env.md` 9.8).
- **L5, a held-out set covers only what the training feeder covers.** The pick never saw a quarter-turned module; on the stretch set seed 1 held none of 157 (`v4_2_targets.md` 4.2). The place's one-shot could not show its hand-off tolerance, because its sets come from the same generator as its training pool (`v4_2_cell.md` 7b).
- Also: a fix that misses its bar is still a miss (the clamp, `v4_2_cell.md` 13-15); at a constant learning rate the final checkpoint lands where the last update left it (`v4_2_pick_r3.md` 5-7).

### 1.3 Where v4.3 leaves the cell

- v4.3 learns the scheduler in a discrete-event model and judges it as a pre-registered tie against the best rule; the online room is about 0 % in the v4.2 cell and 0-2 % in the approved v4.3 cell (`v4_3_plan.md` sections 0 and 2; `v4_3_headroom.md` section 0).
- **v4.3 runs on the v4.2 cell lock.** Nothing a v4.4 candidate trains can enter a v4.3 result. Any new skill version enters a new cell lock (v4.4), with its own one-shot (`future_place_tolerance.md` section 3).
- **What a v4.4 cell means for the scheduler:** a new skill changes the cell's visit times. v4.3 trains one scheduler per seed across the cell lock's Timing files, perturbed ±10 % per shift, with the expected visit times in its observation (`v4_3_plan.md` section 13, decisions 5 and 8). So a v4.4 cell needs its Timing refitted from development shifts and the gap check rerun; it should not need the scheduler retrained, and the gap check says whether it does.
- v4.3's amendment 3 already records out-of-pose picking as future work, outside v4.3.

## 2. Candidate 1: hand-off tolerance (place v2, with a centred unload v2 if needed)

*This merges "a place that tolerates off-centre hand-offs" and "a joint unload-place hand-off". It follows `future_place_tolerance.md` (options (a), (d) and (e1)) and does not repeat its tables.*

**The problem (evidence).**
- The locked place was trained on the scripted unload's hand-offs only: the belief along the pads within −0.11 to +0.14 mm, the error the place absorbs −3.43 to +1.50 mm (`v4_2_cell.md` 10.1).
- The learned unload hands over modules millimetres off: round 2's median along the fingers +4.27 / +7.78 / +4.45 mm, up to 18.10 mm; along the pads p90 4.04-6.45 mm; 161-174 of about 195 successes over 3 mm on either axis, against the script's 0 of 200 (`v4_2_unload_r2.md` 6.3).
- **The cost to the place (the place-gap replay, 312 episodes of `place_dev_v1`):** net losses 80 / 202 / 136 under model E, 101 / 191 / 128 under I, and 29 / 97 / 63 with the clamp (model C), against a trigger of 4 (`v4_2_cell.md` sections 13.6 and 15). On round 3's pilot 1 hand-offs, under model Cb (the cell's real case), the clamped place placed 233 of 312, a net loss of 72; with the grip's belief within 2 mm along the pads it placed 214/227, beyond 2 mm 19/85 (`v4_2_r3_post.md` 6.3).
- **It is not only the learned unload.** In a smoke shift the scripted compliant pull handed over one module in ten 4.4 mm off along the pads; the locked place seed 0 placed it 0/8 in replay, seeds 1 and 2 6/8 and 7/8, the script 8/8. In a sweep from −6 to −3 mm of belief error: seed 0 2/14, seed 1 9/14, seed 2 10/14, the script 14/14 (`v4_2_cell.md` 7b).
- **The task is feasible.** Told the offset as its belief, the speed-matched script places 311, 312 and 312 of 312 on round 2's offsets and 312 on pilot 1's (`future_place_tolerance.md` 1.3).

**What would be learned.**
- **Place v2:** the place's round-2 recipe with one change in round 1, the hand-off pool. The pool mixes the scripted hand-offs (`cell_place_handoffs_train_v2.json`) with hand-offs moved by learned-unload offsets from unload **training streams only**, carried in both channels as the cell has them: the grip's belief as input, the true offset minus the belief as error (`future_place_tolerance.md` section 2 (a) and its ten pre-registration items).
- **Unload v2, only if the learned unload is not locked in v4.2:** an unload trained to hand over what the place can take. Two ways, one per round:
  - **narrow the grip window** along the fingers (today −5 to +20 mm about the believed centre) and aim along the pads at the camera estimate, as the script does. This bounds the tail by construction, where round 3's centring cost bounds only the median (`future_place_tolerance.md` (d));
  - later, if needed: **reward the unload by the next skill**, with the place's own value estimate (or success) at the hand-off as a term. This is the published idea behind skill chaining with terminal-state regularization ([Lee et al., 2021](https://arxiv.org/abs/2111.07999), CoRL), which shapes one skill's end states toward the next skill's start states instead of widening every start distribution. Here it would be L2 written into the reward.
- Full joint fine-tuning of both policies in one chained episode is **not** proposed: it reopens both skills at once and has no evidence behind it (`future_place_tolerance.md` (c)).

**The scripted baseline.**
- For the place: the speed-matched fair place on the same episodes, **told the same belief** (hand-off model Ib), so both actors get the same information (the grip-belief lesson).
- For the chain: the conditional scripted re-grip (e1): re-grip with the scripted camera-aimed grasp only when the cell's grip belief is outside a band fixed on other data, its time counted against the learned cell (`future_place_tolerance.md` (e1)). Reported beside the learned chain as a scripted helper, never inside "learned".

**Measurable targets (a proposal).**
- **H1, no loss on scripted hand-offs:** P1-P3 as v4.2's on new sets of scripted hand-offs, and not significantly worse than the v4.2 place on the same episodes (exact McNemar).
- **H2, off-centre hand-offs:** on a new off-centre set (hand-offs moved by a named unload's training-stream offsets that the pool does not use, up to that unload's p99), at most 5 failures in 624 per seed and not significantly more than the script told the same belief.
- **H3, the place-gap rule unchanged** (`v4_2_cell.md` 10.3: T1 at a net loss of 4 of 312, T2 by McNemar), under Cb, on the named unload's development rows; E, I and C reported. Every replay reported **by the sign of the error** (the failure is one-sided: errors below −2 mm mostly fail, above +1.5 mm mostly not; `future_place_tolerance.md` 1.5).
- **H4 (for an unload v2):** U1-U3 as v4.2's, plus the hand-off's place in the hand: |z| p90 and |x_b| p90 under bars fixed before training, the tail, not the median.
- **H5, in a v4.4 cell (reported, or C1-C2 as v4.2's):** the learned chain with place v2 against the fair cell and against the same cell with the re-grip helper; hand-off errors and places by error bin (the cell's own table, `v4_2_cell.md` 7b').

**Feasibility and risks.**
- Feasibility is the strongest of any candidate: the script shows the task can be done when the place is told the offset.
- **Speed bought with force (L1):** a wider start distribution may raise the place's force tail further (p90 already 1.7-1.9×, seed 2's maximum at 49.8 N on dev). P3 stays a reported check; candidate 3 could follow on the same version.
- **Judge by the next skill (L2):** the pool is only as good as the unload it came from. If a later unload changes its hand-offs, the pool is redrawn. H3 is judged on a named unload, not in general.
- **Loopholes (L3):** an unload paid by the place's critic could learn hand-offs the critic over-values; the place-gap replay (physics), not the critic, judges it.
- **Ceiling (L4):** the script's 311-312/312 under I/C is the ceiling, already measured.
- **Held-out sets (L5):** H2's set must come from offsets the pool does not use, and from an unload stream other than the pool's, or it repeats the place's one-shot blind spot.
- P1 is tight: seed 1 met it at the limit (5 of 624). Mixing harder starts may cost easy ones; the scripted pool stays in the mix.
- The one-sided failure is not understood, so a wider pool may fix only one side.

**Cost.**
- Place v2: the pool and the sets about half a day; a round (pilot plus three seeds, two at once) about **18-20 run-hours** if 1M steps suffice ([v4_2_place_r2.md](v4_2_place_r2.md), the round-3 estimate); the replay 45-60 min per seed; the one-shot about 25 min (the place one-shot ran 14:04-14:29). One to three rounds: **about 1-3 project days of compute**.
- Unload v2 (if needed): a round about **16.5 run-hours** (pilot 5.5-7 h, three seeds about 11 h) plus dev evaluations and replays (`v4_2_unload_r3.md` section 2). One to three rounds.
- Can start beside v4.3's phase 3, whose model training is about 2 CPU-h per seed per round (`v4_3_plan.md` section 11), at most two trainings at once.

**Dependencies.**
- **If unload round 3 locks,** its lock rule means the Cb replay did not fire on its rows: the v4.2 chain is within the trigger for that unload, and candidate 1 shrinks to the place's tail (check 7's case) and a v4.4 chain that stays robust when either side changes.
- **If round 3 fails,** the v4.2 cell runs the scripted unload, and candidate 1 is what makes a learned unload usable at all: unload v2 and place v2 as a pair.
- Either way, the v4.2 cell's final shifts give the hand-off error rate in the cell (`v4_2_cell.md` 7b' (a)), which says how much the tail matters.

## 3. Candidate 2: pick for out-of-pose (quarter-turned) modules

**The problem (evidence).** On `cell_pick_stretch_v1` (descriptive, no bar; `v4_2_targets.md` 4.2, the stretch set):
- modules turned a quarter (turns 1 and 3, 157 of 300): seed 0 held 118 but gripped 39 the wrong way round; seed 1 held **0**; seed 2 held 52. The script held all 300.
- on the cell's own poses (turns 0 and 2, 143): 143, 129 and 135. Unreadable modules: 32/32, 0/32, 14/32.
- **The cause is the feeder (L5):** training kept the cell's `rib_turns` (0,), and the cell never presents a quarter-turned module (`v4_2_pick_r1.md` section 4, where a 60-episode probe already showed it).
- So in today's cell this never happens; it matters only if the feeder can present such modules (a mixed infeed, a module dropped back on the belt, or v4.3's gated retest buffer, whose pick out of a tray pocket is a motion no v4.2 skill covers: `v4_3_plan.md` 10.4, G2).

**What would be learned.** Pick v2: the pick's recipe with `variation.rib_turns` (0, 1, 2, 3) in training, the camera at the stretch level as before (decision 7), warm-started from each seed's locked round-3 pick or from scratch (the pilot decides). One change in round 1.

**The scripted baseline.** The speed-matched pick, which already turns the hand for any quarter turn (300/300 on the stretch), with the downstream insertion from its grasps.

**Measurable targets (a proposal).** On a new final set with turns drawn uniformly from 0-3 and the **cell's** camera error (so the turn is not confounded with the stretch's wider camera, which cost even the script's grasps 68 insertions: 230 against 298 of 300):
- **Q1:** K1 as v4.2's (at least 297/300 held the right way round, not significantly worse than the script; no more knocks or wrong-way grasps), **and no quarter-turn bin under 97 %**, per seed.
- **Q2:** K2 as v4.2's: the locked learned insertion from the grasps not significantly worse than from the script's.
- **Q3:** no loss on turns 0 and 2 against the v4.2 pick on the same episodes (exact McNemar).
- **Q4 (the win):** K3 (at least 0.5 s faster), or K4/K5.
- The v4.2 stretch distribution reported again, no bar.

**Feasibility and risks.**
- Feasible by the script's 300/300; the question is whether PPO keeps its speed with a four-times-wider start.
- **L2:** a turned grasp sets the module's place in the hand for the insertion; seed 0's v4.2 miss was exactly that (TB grasps 1.9-2.5 mm low, tilted 1.0-1.3°). K2 stays a must-hold.
- **L3:** wrong-way grasps are where a pick can look successful; Q1 counts them as failures, as K1 does.
- **L1:** the pick already sits at its force knee; turning more may push it.
- **L5:** the new final set must include every turn, and an infeed probe with other belt poses (lateral, yaw) beside it.
- The pick used its three v4.2 rounds; this is a new version (`cell_pick_v2`), the v4.2 lock untouched.

**Cost.** A pick round about 2-3 run-hours per seed: with a one-seed pilot and three seeds two at once, about **8-12 run-hours** per round; the one-shot about 50 min (10:25-11:15 on 2026-12-09). One to three rounds: **about 1-2 project days**.

**Dependencies.** None on v4.2's open outcomes. Whether the v4.4 cell's feeder presents quarter turns is a user decision (question 6); without it, this is a robustness result beside the cell, not a cell result.

## 4. Candidate 3: gentler by design (a force-aware learned skill)

**The problem (evidence).** L1 above: place p90 1.69-1.91×, pick median 1.90-1.94×, unload p90 1.47-1.65× on dev, v4.1's insertion 15.3 against 12.7 N, the door in the cell an order of magnitude above `feel_v2`. The rewards priced time and the 50 N damage limit, not the force in between (`v4_2_release_checklist.md` 8.1). Two readings support "the reward's shape, not the task":
- the pick's median peak lands on its 20 N `force_soft`, where its cost starts;
- the unload's round-3 pilot 1, with a centring cost added, read U3 at 1.14× and 1.24× on its probes against round 2's 1.47-1.65× (`v4_2_unload_r3.md` 9): a reward change moved force without a force term (a single pilot on training-stream probes, not a result).

**What would be learned.** A skill trained with force as a constraint, not a soft cost that starts at a threshold. One change per round, chosen before training from these:
- **(a) a constraint:** PPO with a Lagrange multiplier on a per-episode force budget (for example the script's median peak), the constrained-RL approach of [Achiam et al., 2017](https://arxiv.org/abs/1705.10528) and its Lagrangian variants;
- **(b) a force-limited action layer:** contact force capped in the controller for every actor (the script is already under it), in the spirit of learning in an impedance action space ([Martín-Martín et al., 2019](https://arxiv.org/abs/1906.08880)). This is a change to the controller, like v4.1's 15 N axial limit, and the same for the script.
- **Which skill first: the pick.** It is the cheapest to train (2-3 h per seed), its force knee is the clearest, and its downstream judge (K2) already exists. **The door in the cell second,** and only after a diagnosis: in its own env the v4.1 door was gentler than `feel_v2` (17.5 against 21.6 N), so the cell's 184-224 N may come from the hand-over or the cell, not the policy (v4.2's candidate 3 asked this and was not taken up).

**The scripted baseline.** The same speed-matched script, unchanged (it already meets any budget it sets); for the door, `feel_v2` in the cell.

**Measurable targets (a proposal).**
- **F1:** reliability as v4.2's for the skill (K1 and K2 for the pick).
- **F2, gentler:** the named force statistic at least 20 % lower than the script's, paired bootstrap interval excluding 0 (v4.2's "gentler" win), **read by the cell's 2 ms watch** and reported as median, p90, max and count over 30 N, so a policy cannot move force into spikes the statistic misses (the unload pilot's 2 ms spikes of 50-93 N read 3-7 N at 50 ms: `v4_2_cell.md` 7a).
- **F3, the stretch bar (new):** gentler **and** not slower than the script (paired median time difference at most 0), so the skill dominates its script rather than trading one bar for the other.
- Reported: time against the script and against the v4.2 version of the skill; the time-force curves of the ceiling probes below.

**Feasibility and risks.**
- **Measure the ceiling first (L4), with no training:** (i) the script's own time-force frontier, by running it faster and slower on the dev set (v4.2 found every fast scripted descent into a tray lost reliability or raised the force tail: `v4_2_targets.md` 4.1); (ii) the locked v4.2 policy run through a force-capped action layer, evaluation only. If (ii) already brings force down at little cost in time or success, the gain is the controller's and the claim must say so.
- Lower force usually costs time (v4.2's candidate 2 said so for the insertion). F3 may simply be out of reach; then F2 alone is the honest win.
- **L3:** a constraint on one statistic invites the policy to satisfy that statistic; hence F2's several statistics on the 2 ms watch.
- **L2:** a gentler pick may grip differently and cost the insertion; K2 must hold.

**Cost.** The ceiling probes about 2-4 CPU-h (a dev run is 7.5-15 min per actor). The pick: as candidate 2, **8-12 run-hours** per round. The door: a diagnosis of half a day to a day, then rounds whose cost is v4.1's (three door rounds in about two days, `v4_2_candidates.md` on `v42-candidates`).

**Dependencies.** The v4.2 cell's C3 (door peak forces per move kind) before any door work. Can share a pick v2 with candidate 2, sequentially (round 1 the turns, round 2 the force), if the user prefers one new pick version to two.

## 5. Candidate 4: robustness, sim-to-real style

**The problem (evidence).**
- **Sensing noise is the one perturbation measured so far, and the learned skills held up better than feared:** on the insertion's stretch (camera σ 1.5 mm) learned 383 / 391 / 355 of 400 against the search's 274 ([v4_1_targets.md](v4_1_targets.md)); on the place's stretch seed 2 failed significantly less than the script (308 against 299 of 312, p 0.035), seeds 0 and 1 not different (`v4_2_targets.md` 4.1). The pick's stretch is confounded by the quarter turns (candidate 2).
- **Nothing else is modelled in the test cell.** There is no control latency, no timing jitter, no randomized mass or friction for the module, nest or tray in any v4 environment (the only domain randomization in the repo is the cube grasp's mass and friction, `environments/grasp.py`; the door randomizes its machines). The grasp assist is a weld at torque scale 5: no slip in the fingers (`v4_2_targets.md` section 7).
- **The one robustness suite the project has** (Milestone 6.1, the cube world) found the learned grasp more sensitive than the script to mass and friction at the grasp, and unable to extrapolate outside its region (58-64 % against the script's 99 %) ([robustness.md](robustness.md)).

**What would be learned.** Nothing at first. **Step 1 is an evaluation-only suite** over every locked skill (door, insertion, place, pick, and the unload if locked) and its script, on each skill's development set, under conditions drawn from a dedicated stream, the same for every actor:
- sensing: camera σ doubled (as the stretch sets), and a bias (a camera calibration offset) the noise model does not have;
- **control latency:** the action applied 1-2 control steps late (50-100 ms at 20 Hz), and observation delay;
- **timing jitter:** the control period drawn per step around 50 ms;
- contact physics: module mass and friction, nest and pocket friction, scaled over stated ranges.
Each range needs a stated source before it is drawn (a datasheet or a published sim-to-real study), not a guess. **Step 2, only where a learned skill falls significantly behind its script under a condition:** a round of that skill with that condition randomized in training (domain and dynamics randomization, [Tobin et al., 2017](https://arxiv.org/abs/1703.06907); [Peng et al., 2018](https://arxiv.org/abs/1710.06537); latency and action noise were among the randomizations [OpenAI et al., 2018](https://arxiv.org/abs/1808.00177) found necessary on hardware).

**The scripted baseline.** Each skill's fair script under the same perturbation, episode by episode. Scripts are not immune: the place's script failed 13 of 312 on the stretch, with forces to 227 N.

**Measurable targets (a proposal).**
- **R1 (reported, no bar):** per skill, seed and condition, success and the paired McNemar against the script; force and time.
- **R2 (a bar, only for a retrained skill):** under the condition it was retrained for, not significantly worse than the script; on the nominal set, no loss against its v4.2 version (McNemar) and v4.2's targets still met.
- **R3 (reported):** a v4.4 cell shift set under the worst condition, learned against scripted, as a cell-level reading.

**Feasibility and risks.**
- The suite is cheap and informative whatever it finds; "the learned skills are as robust as the scripts" is a result.
- **L5:** the suite's conditions are themselves a feeder; it covers only what it draws. It says nothing about hardware, and the write-up must say so ([robustness.md](robustness.md)'s scope note applies).
- **The weld** hides the largest real effect (slip in the fingers). A compliant grasp (v4.2's candidate 6a, a spring-damper joint) is the bigger realism step; it changes every skill's hand-offs, so it is noted, not proposed here.
- Latency hooks touch the shared action layer: v4.1 and v4.2 must reproduce bit for bit with them off, as every v4.2 cell change was tested.

**Cost.** Hooks and tests 1-2 days. The suite: about 5 skills × 4 actors × 6 conditions of dev-set runs of about 7.5-15 min each, **about 20 CPU-h**, three at once. Step 2: one to two rounds per skill that needs it, at that skill's cost.

**Dependencies.** None; it can run on the v4.2 locks as they are, and is useful input to every other candidate.

## 6. Candidate 5: a second learned presentation, only if the ceiling allows

**The problem (evidence).**
- **Time has no room:** under the shared limits every presentation is the same 240° swing on a 2.09 m arc; the time-optimal move takes 3.45 s against the script's 3.60 s, plus at most 0.25 s of capture wait: **at most about 0.40 s, under V2's 0.5 s** (`v4_2_present_env.md` 9.8). A second attempt cannot win on time.
- **The only room is reliability on off-centre modules:** with the module shifted up to ±4 mm along the pads and fingers and tilted ±2°, the script showed the label in **80 of 100** on the preview, every failure the window's top rows off the front (`v4_2_present_env.md` 9.9, item 3). The learned unload's hand-offs are exactly that kind of offset (+4-8 mm along the fingers at the median, section 2).
- **Learning it failed for a reason that is now known:** three pilots, best 4/60; the policy never learned to stop the wrist and base at the pose; success's +10 was too rare to steer it (`v4_2_present_r1.md` 11-12).

**What would be learned.** Presentation v2 on the amended env (both amendments kept), with **curriculum starts near the pose** so success is seen early (the reverse-curriculum idea, [Florensa et al., 2017](https://arxiv.org/abs/1707.05300), which the unload already uses), trained on off-centre hand-offs.

**The scripted baseline.** The speed-matched presentation (the cell's own `present`), on the same hand-offs.

**Measurable targets (a proposal).** A new kind of win for this project, **more reliable than the script**: on a set of off-centre hand-offs from a named unload stream, labels seen with the premise significantly more often than the script (exact McNemar, p < 0.05), and V1 held on the cell's scripted hand-offs. Time reported, no bar.

**Feasibility and risks.**
- **The ceiling check comes first (L4), with no training:** run the script on the learned unload's hand-offs (or candidate 1's off-centre set) as the place-gap replay ran the place. If the script still shows the label in nearly all of them, there is no room and the candidate drops.
- **L3:** this env has been gamed twice (the white-finger label, the blurred capture); its judge is now the rendered rule with the geometric premise, and stays so.
- The learning risk is the highest of any candidate: 1.5M steps over three pilots produced almost nothing.

**Cost.** The ceiling check about 1 CPU-h. Pilots about 1 run-hour each; a seed 1.5-2.5 run-hours (`v4_2_present_env.md` 9.7).

**Dependencies.** Only worth it if the v4.4 cell has a learned unload whose hand-offs are off-centre (candidate 1 and unload round 3), and only after candidate 1 says what those hand-offs are. With a scripted unload, the script is 100/100 and there is nothing to win.

## 7. Candidate 6: a learned recovery inside the test cell

**The problem (evidence).**
- The cell's failures end in an operator call or a lost tester, not a recovery. In v4.1's final shifts: operator interventions 2 / 0 / 3 per 180 modules in the learned cells (1 scripted), and one seed's door failed 10 moves on one shift, blocking tester A for the rest of it (39.9 judged per hour on that shift against 55.4 pooled) ([v4_1_targets.md](v4_1_targets.md)).
- In v4.2, a failed place costs about 17 s plus an operator call against about 70 s per module (`v4_2_cell.md` 10.3); the smoke shift's carried-away module fell out of its pocket and an operator cleared it (7b').
- **The rate in the v4.2 cell is not known yet.** It comes from the final shifts' C3 (operator interventions, failures by stage).
- The project's own history warns: v3's learned recovery planner beat every rule in its symbolic cell and not in physics (`v4_2_candidates.md`, candidate 1, citing [results.md](results.md)).

**What would be learned.** A recovery skill started from captured failure states: a module tipped on a pocket's wall, or left beside its pocket, re-gripped and re-seated. A task policy and a separate recovery policy is the structure of [Recovery RL (Thananjeyan et al., 2021)](https://arxiv.org/abs/2010.15920), there for constraint violations, here for a failed place.

**The scripted baseline.** A scripted re-grip with the camera-aimed grasp (`tray_place._regrip` exists and records its belief, `v4_2_cell.md` 11), and the operator call as today.

**Measurable targets (a proposal).** On a set of captured failure states (from development shifts and training streams, never a final shift): recovered at least as often as the scripted re-grip (non-inferiority, McNemar), and faster or gentler; in the cell, operator calls per shift reported against the same cell without it.

**Feasibility and risks.**
- **Measure the ceiling first (L4):** count the recoverable failures per shift in the v4.2 cell's final shifts. If they are about one per shift or fewer, a recovery buys under 1 % of throughput and the candidate drops (or stays a scripted helper).
- Candidate 1 removes the main failure source the files show (the place beyond its hand-off range); doing 1 first may leave little to recover.
- **L5:** failure states are rare and depend on which skills run; a set of them covers only the failures already seen.
- A new env, built from captured states, is 2-4 days before any training.

**Cost.** The count: free (it is in the v4.2 cell's report). The env 2-4 days; rounds unknown (no comparable skill was trained in v4).

**Dependencies.** The v4.2 cell's final shifts; candidate 1.

## 8. Considered and folded in

**The README's "Later" row** ("a symbolic cell where a failed skill costs time; cube positions from a camera", from [v3_2_candidates.md](v3_2_candidates.md)) belongs to the cube world of Milestones 9-11:
- **Camera positions:** the test cell already works from camera estimates since v4.2's realistic sensing (σ 0.8 mm per axis, clipped at 3 mm; [v4_2_plan.md](v4_2_plan.md) section 3). What it does not have is perception from rendered pixels. A policy learning from images is a large step (rendering in every training step, a new observation) for a cell whose estimate is already realistic in size; it is noted under candidate 4 (a camera bias) and not proposed.
- **A failure-cost symbolic cell:** v4.3's discrete-event model charges time for every visit, fitted from physics shifts; its known gaps (insertion failures that depend on the tester, door failures and blocked testers) are handled there (`v4_3_plan.md` 10.4, G3-G4; a blocked tester in 20 % of training shifts). Nothing is left for v4.4 to build.
- **Proposal:** retire the row and point the README's roadmap at this document once a v4.4 scope is chosen (question 10).

**Joint fine-tuning of unload and place** is folded into candidate 1 as its later, next-skill-reward step, not proposed as a single run that reopens both skills.

## 9. Recommended order, and why

| Step | What | Why here | Cost |
|---|---|---|---|
| 0 | **Wait for** unload round 3 and the v4.2 cell's final shifts | candidates 1, 3 (door), 5 and 6 read their numbers | none |
| 1 | **The measurements that need no training:** candidate 4's suite; the ceilings of 3 (the script's frontier, the force-capped locked policy), 5 (the script on off-centre hand-offs) and 6 (failures per shift) | L4: each can drop a candidate before it costs a round; the suite informs every skill | about 25-30 CPU-h, beside v4.3 |
| 2 | **Candidate 1** (place v2; unload v2 if round 3 fails) | the largest measured loss in the learned chain (net 29-202 of 312), feasibility already shown, and it decides whether a learned unload can be in the cell at all | 1-3 rounds, 18-20 run-hours each (+16.5 for an unload round) |
| 3 | **Candidate 3 on the pick** | the one finding common to every learned skill (L1), the cheapest skill to train, a clear knee in its reward | 1-3 rounds, 8-12 run-hours each |
| 4 | **Candidate 2** (or as round 2 of the same pick v2) | a clear failure (0/157 for one seed), cheap, but outside today's cell unless the feeder changes | 1-3 rounds, 8-12 run-hours each |
| 5 | Candidate 4's training, per skill the suite flags | only where a learned skill is worse than its script | per skill |
| 6 | Candidate 5, then 6, **only if** their ceilings allow | the presentation can win only on reliability with off-centre hand-offs; recovery only if failures are frequent | small if dropped |
| — | A v4.4 cell lock with every new version, its Timing refitted, v4.3's scheduler rerun through its gap check; C1-C5 as v4.2's | new versions enter results only through a new cell lock | about 40 CPU-h for v4.2's 160 shifts as a reference |

**Why this order.**
- It keeps the RL headline: candidates 1-3 each add or repair a learned skill, judged against the fair script; the scripted helpers (the conditional re-grip) are reported beside them, never counted as learned.
- It spends no training before a ceiling says there is room, which v4.2's presentation did not do.
- It puts the chain before single skills: v4.2's biggest losses were between skills (L2), not inside them.
- It is honest about the likely shape: candidate 1 has measured feasibility; candidate 3 may only trade time for force (F3 may be missed); candidates 5 and 6 will probably drop at their ceiling checks.
- **A small scope** (steps 1-3) is about 2-4 weeks with the cell lock: three to six training rounds and the cell's shifts. A larger scope adds candidate 2 and the suite's retraining.

## 10. Questions for the user

1. **Timing:** choose a v4.4 scope only after unload round 3 and the v4.2 cell's final shifts are in? (Recommended.) And may the no-training measurements of step 1 run beside v4.3, at most two trainings at once?
2. **Scope:** steps 1-3 (recommended), or more?
3. **Candidate 1:** place v2 alone, or place v2 with an unload v2? For the unload, a narrower grip window first (recommended) or a stronger centring cost; and is "reward the unload by the place's success or value" acceptable as a later round?
4. **Versions, not rounds:** new skills named as versions (`cell_place_v2`, `cell_pick_v2`), the v4.2 locks and one-shots untouched, new sets for every one-shot? (Recommended.)
5. **Candidate 3:** which mechanism may be used: a constraint in the training (a), a force cap in the shared action layer for every actor (b), or both? Should F3 ("gentler and not slower") be a bar or reported? Pick first, door only after a diagnosis?
6. **Candidate 2:** should the v4.4 cell's feeder present quarter-turned modules (a cell change, stated beside every result), or stay a robustness result beside the cell? One pick v2 for candidates 2 and 3, or two versions?
7. **Candidate 4:** which conditions (sensing bias, latency, jitter, contact physics), and from which sources for their ranges? Evaluation only first, training only for a skill that falls behind? (Recommended.)
8. **Candidate 5:** keep it conditional on a learned unload and on the ceiling check; and accept "more reliable than the script" as a new kind of win?
9. **Candidate 6:** drop it unless the v4.2 cell shows more than about one recoverable failure per shift?
10. **The "Later" row:** retire it from the README's roadmap and point to this document?
11. **Rules:** keep 3 seeds, at most 3 development rounds per skill, one change per round, pilots judged on training streams only, all-or-none locks with a binding final checkpoint and learning-rate decay to zero as the default?
12. **Release:** a v4.4 cell lock with new C1-C5 shifts, the scheduler rerun through v4.3's gap check, a write-up and a video, as for v4.2 and v4.3?

## 11. Note of 2026-12-11 (late): the tolerance reading changes candidate 1's ranges, not its place in the order

**Status: a note to this proposal, nothing decided.** Source: `docs/future_place_tolerance.md` section 4 and `results/future/place_tolerance/` on `future-place-tolerance` (5de1669). That reading moved the module in the hand by a controlled offset and ran the three locked place seeds and the script on the same 78 `place_dev_v1` episodes per cell, under the cell's clamp (model C). It is a snapshot taken while the last cells were still running. Cells that finished after the commit are marked *provisional* below: seed 2 at ±4 mm along the fingers and the script's −4/+4/+8 mm, read from that worktree's raw files, not committed.

**What it found** (places of 78; u is the offset the replay applies):

| | Seed 0 | Seed 1 | Seed 2 | Script |
|---|---|---|---|---|
| Along the fingers (z), −2 mm | **10** | **20** | 72 | 78 |
| Along the fingers (z), −4 mm | **0** | **0** | 41 (provisional) | 78 (provisional) |
| Along the fingers (z), +4 / +8 mm | 77 / 73 | 77 / 77 | 77 (provisional) / — | 78 / 78 (provisional) |
| Along the pads (x), −4 / +4 mm, with the clamp | 62 / 44 | 65 / 51 | 73 / 77 | 78 / 78 |
| Along the pads (x), +2 mm, without the clamp (I) | 0 | 14 | — | 78 |

- **The cliff is along the fingers, on the low side.** A module 2 mm lower than the cell's belief already fails for seeds 0 and 1. Almost every failure is "not released". Upward offsets up to +8 mm are tolerated.
- **Along the pads it is gradual, not a cliff.** With the clamp, seeds 0 and 1 lose 15-45 % by +4 mm, and seed 2 holds within ±4 mm. Told the x offset (no clamp), the place collapses already at 2 mm. So the clamp stays the right input for the current place.
- **Pilot 1's losses fit the low-z cliff.** Its drawer grips were low along the fingers (signed z −1.98 mm median) as well as off along the pads. Section 2 read the same losses as "beyond 2 mm along the pads" (`v4_2_r3_post.md` 6.3), but the reading attributes them to z (section 4.5 there). The combined x-z cells, which test this directly, were still running.
- **The replay's +0.8 mm along x.** In every place-gap replay the moved module settles about +0.8 mm along the pads from where it is put. The realized x is therefore about u + 0.8 mm. Any range below is in the replay's u unless it says "realized".
- **The seed spread is large.** Seed 2 tolerates both axes far better than seeds 0 and 1. Pilot 1 was read through seed 0 only. A cross-check, a rough table lookup and not a replay, predicts the following on pilot 1's hand-offs under Cb (`~/scratch/claude/predict/`). For seed 0 it gives 233 of 312, the committed replay's own number, but its z lookup was chosen on that run.
  - seed 0: about 72 net;
  - seed 1: about 64 net;
  - seed 2: about 21 net.
  
  So even the most tolerant seed would be about 5 times over the trigger of 4. All-or-none locks mean the tolerant seed cannot be chosen alone.

**What it changes in candidate 1 (section 2):**
- **Place v2's hand-off pool, the ranges to train on:**
  - along the fingers, **at least 4-5 mm below the current belief range** (today −2.20 to −0.28 mm, so down to about −6 to −7 mm), plus the observed upward tail (round 2's p90 7.65-15.85 mm, max 18.10 mm; +8 mm is already tolerated);
  - along the pads, **about ±5 mm realized**, which covers round 2's p90 (4.04-6.45 mm) and pilot 1's drawer (|x_b| 3.25 mm).
  - The pool's z range is now the binding item. Before this reading, x looked like the binding axis.
- **H2's off-centre set** must reach the same low-z depth, from an unload stream the pool does not use.
- **H3:** report every replay by the sign of z as well as of x, since the failure is one-sided along the fingers.
- **Unload v2 (if needed):** the "narrow grip window" round should bound the **low side along the fingers**. Today's window, −5 to +20 mm about the believed centre, admits grips past the cliff. A cost that bounds |x| misses the main cause (the reading's 4.6). This makes the window round the better first unload round, and it is a config change, not reward tuning.
- **The scripted helper (e1)** has a concrete key: re-grip when the grip's belief z is below about −2.2 mm. It is cheap to test before any training.

**What it changes in the order and the cost (section 9):**
- **The order is unchanged.** Candidate 1 is still the first training. The evidence for it is now stronger: the largest loss has a named axis and a measured depth, and the script places 78/78 at every offset tried, so the ceiling is known.
- **Step 1 gains three no-training items:**
  - the reading's remaining cells (the combined x-z cells, seed 2's +8 mm);
  - the e1 z-gated re-grip as a ceiling check;
  - the table lookup against each new unload's probes, as a rough early read and never a gate.
  
  These cost minutes to a few CPU-hours.
- **The cost of a place v2 round is unchanged** (18-20 run-hours). The risk shifts: the pool must reach a region where seeds 0 and 1 now place 0 of 78. "1M steps suffice" is therefore less certain, and a pilot that shows low-z success early is worth its hours.
- **The unload v2 round, if it is the window round,** keeps its 16.5 run-hours but needs no new reward shape.
- **Candidate 5 (presentation)** is unaffected.
