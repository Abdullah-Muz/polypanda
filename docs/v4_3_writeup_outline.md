# v4.3 write-up outline (a plan, not a result)

*Branch `v42-release-prep`, 2026-12-10. **v4.3 is a plan, not a result** (decision D1 of [v4_2_release_checklist.md](v4_2_release_checklist.md) section 6). No v4.3 baseline, target, training round, model evaluation or physics shift has run, and nothing below is a number v4.3 has produced. This outline lists the sections, tables and figures the v4.3 write-up will need, and which tool or committed result fills each. Every tool named is committed but none has run on real data (v4_3_tooling.md's header).*

**Where the sources are.** Only `docs/v4_3_plan.md` (merge 4's version, `0d4e1bc`, without its section 13) and `docs/v4_3_headroom.md` are in this branch's tree. The rest is on development branches, read here at these tips:
- `v43-plan` `a1e7a59`, and `v43-dev` `72dd575`: `docs/v4_3_plan.md` section 13, the user's decisions of 2026-12-10, with three amendments, four further decisions and a correction. `v43-eval` `88c8197` adds the five build choices.
- `v43-dev` `72dd575`: `docs/v4_3_progress.md` (the environment, the sets and their digests, `scheduler="policy"` in the physics cell, the video scaffolding).
- `v43-eval` `88c8197`: `docs/v4_3_targets.md` (a skeleton, every Timing-dependent number TBD, not yet for approval) and `docs/v4_3_tooling.md` (the tools below).

Paths below are as they are on `v43-eval` `88c8197` unless said otherwise.

*Re-checked 2026-12-11 on `v42-figures`, against `v43-train-ready` `18f8774` (which contains `v43-eval`) and `v43-video` `51ab6d5`. Every item that said "to write" or "not checked" now says where it lives, or that it is still to write. The outline now follows the user's v4.3 decisions of 2026-12-11 (`docs/v4_3_training_readiness.md` section 3 on `v43-train-ready`): (a) `loo_weight` 0.75; (b) the 32-future look-ahead on 25 shifts per length; (c) the decision log's committed defaults; (d) `every_cell` the binding judged unit, so Table 7.1 is every cell and Table 7.2 pooled. Still a plan: none of these tools has run on real data.*

## 0. The rules the write-up follows

- **RL-first.** The learned scheduler and the all-RL cell are the headline. svf, the other rules and the fully scripted cell are side-by-side baselines (plan section 1).
- **One bar for the scheduler.** The learned scheduler is judged against the bar of decision 4: the best rule on the model's development set, per cell, fixed before training. svf exactly as v4.2 runs it, lw, the best rule picked after the fact, the look-aheads and the offline best are reported beside it (S4), never as the judged comparison. The offline best is an upper bound, not a baseline to beat.
- **A tie is the pre-registered target, and is reported as a tie** (decision 2). The honest expectation is plan section 8: a tie in S-45, a tie or a small win (or a real risk of a miss) in S-v43, and no measurable difference from svf in physics.
- **Say what is scripted** (amendment 1, and amendment 2 if the unload stays scripted). The all-RL cell is "every decision and every motion learned **except the presentation**". If the unload is not locked, the claim names it too.
- **Say who carries C1.** The all-RL cell's lead over the scripted cell comes from the learned skills, mostly v4.1's door and insertion. C6, the all-RL cell against the v4.2 cell under svf, is the scheduler's own physics number. The write-up says so in its first paragraph (plan section 8).
- **Report misses as they come**, and the feasibility prototype (plan section 10) only as feasibility. None of its numbers is quoted as a result.

## 1. README status line and roadmap row

| Item | Filled from | State |
|---|---|---|
| Status sentence: the scheduler's verdict per seed and judged scenario (win / tie / miss), C1 and C2 per seed, C6 per seed | `results/v4/v43_final/report.json` (`scripts/scheduler_v43_report.py`) and the physics report (`scripts/v43_physics_report.py`, section 9 below) | to write after the results |
| Roadmap row "v4.3" | today "a plan, not a result" (README on this branch); then the verdicts | the row's current wording is for the user to confirm (README comment under the roadmap) |

## 2. What v4.3 learns, and what stays scripted

**Table 2.1, learned and scripted in each cell** (fair, v4.2 per seed, all-RL per seed):
- the motions: pick, insertion, door, unload, presentation, place;
- the decision: which tester next, and what to load;
- the cell's scripts: driving, scanning, inspection, the choice of tray, the slot's set-down, the place's input clamp.

Sources:
- `configs/v42_cells.yaml` at the v4.2 cell lock;
- `evaluation/v43_cell.py` (the `allrl_seed0-2` cells);
- plan section 13, amendments 1 and 2.

**No figure.**

## 3. Why the target is a tie (the evidence before training)

- **Table 3.1, the headroom check** (plan 2.1; `docs/v4_3_headroom.md`, on this branch; `results/v4/v43_headroom/summary.md`). For each cell setting: svf, lw against svf, the online look-ahead and the offline best against svf. The point to carry: in the v4.2 cell, svf is within 0.2 % (learned cell) to 0.6 % (scripted cell) of the offline best, and the realistic online room is about 0–2 % in the v4.3 cell setting.
- **Text only:** svf in physics (plan 2.2; `docs/v4_2_fair_baselines.md` section 4).

## 4. The setup

- **Text: observation, action, reward and episode** (plan sections 4.1-4.4; `scheduling/observation.py`, `environments/cell_scheduler.py`).
- **Text: the training-only randomisation** (`scheduling/disturb.py`; plan section 13, further decisions 2-3 and the five build choices):
  - robot times ×U(0.9, 1.1) per group;
  - a tester blocked part way through in 0.2 of training shifts;
  - S-v43's false-fail rate uniform in 2-10 %;
  - shifts of 20-60 modules.
- **Text: the training mix** (decided 2026-12-11, (a); `configs/cell_scheduler_v1.yaml` and `cell_scheduler_raw_v1.yaml` on `v43-train-ready`): each leave-one-out cell is drawn at `loo_weight` **0.75** of an evaluation cell's weight. That gives the seven evaluation cells 50.9 % of the training shifts with all nine loo cells, or 60.9 % if `loo_unload` goes (`docs/v4_3_training_readiness.md` section 3 (a)). Evaluation is on the seven evaluation cells only.
- **Table 4.1, the model's sets** (`docs/v4_3_progress.md` section 1 on `v43-dev`; `eval_sets/scheduler_{dev,final,stretch}_v1.json`):

  | Set | Shifts | Digest |
  |---|---|---|
  | development | 500 × 30 and 500 × 40 modules | `2d2b43967615` |
  | final | 2,000 × 30 and 2,000 × 40 | `f994d06b39d1` |
  | stretch | 200 × 120 (39 with a blocked tester) | `ca9e64dde066` |

  Copy the table as committed, and re-check the digests against `tests/test_v43_sets.py` at release.
- **Table 4.2, the physics shifts:**
  - development seeds 100-101 per seed, the wiring and gap check;
  - final seeds 3001-3006, 30 modules, 7 cells, 42 shifts, once (decision 11).

## 5. The baselines and the bar (development set)

| Table | Filled from | Tool |
|---|---|---|
| 5.1: per cell and judged scenario, judged modules per hour under each rule against svf | `results/v4/v43_baselines/dev.json` | `scripts/v43_baselines.py` (needs the v4.2 cell lock's Timing files) |
| 5.2: the bar per cell and scenario (decision 4) | the same file, and `docs/v4_3_targets.md` section 4 once approved | the same |

- **The rules in table 5.1:** svf, lw, srt, ect, cyc and rnd (imm and bat), svf without A, B or C, the 8- and 32-future look-aheads, and the offline best.
- **The searches** run on subsets, decided 2026-12-11 ((b); `configs/v43_baselines.yaml` `search_subset` on `v43-train-ready`): the 8-future look-ahead and the offline best on the first 100 shifts of each length (200 shifts), the 32-future look-ahead on the first 25 of each length (50 shifts). The final set's S4 readings run the same subsets. The write-up states the subsets as run; the output records them.
- **Figure 5.1 (optional):** each rule against svf, per cell, with its 95 % interval. **To write.** Checked on `v43-train-ready`: `scripts/plot_baselines.py` plots the reach task's baselines (TCP distance over time), not `dev.json`, so this needs a small new plot script.

## 6. Training (development readings, not results)

- **Figure 6.1, learning curves:** per seed and round, development-stream validation against svf (judged modules per hour, paired). From each run's logs (`runs/cell_scheduler_<R>_seed<S>/`). Checked on `v43-train-ready`: `scripts/plot_learning.py` overlays each run's `eval/evaluations.npz` (the EvalCallback's curves). Whether the scheduler runs record their validation, paired with svf in judged modules per hour, in that file is not checked. If they do not, this figure is **to write**.
- **Table 6.1, the development reading per round and seed:** S1-S3 and the verdict, pooled and per cell, read on the development set. From `scripts/evaluate_scheduler_dev.py` (a JSON per run). Labelled as development readings that steered the rounds.
- **Text:** rounds used (at most 3 per seed), each round's config commit, and what changed between rounds. The raw-observation ablation (one seed, no bar) goes beside it.

## 7. The model one-shot: the result

| Table or figure | Filled from | Tool |
|---|---|---|
| **Table 7.1** (the headline table): per training seed × judged scenario (S-45; S-v43 at 5 %): mean paired difference against the bar (%), its 95 % t-interval, shifts better / worse and the exact sign test, skipped retests per shift against the bar's, **S1 / S2 / S3 and the verdict**, in the binding judged unit, **every cell** (decided 2026-12-11, (d): the checks in each cell, the seed's verdict its weakest cell's) | `results/v4/v43_final/report.json` | `scripts/evaluate_scheduler_v43.py --set final --one-shot` (rules once, each locked seed once), then `scripts/scheduler_v43_report.py` |
| Table 7.2: the same, **pooled** over the seven cells and both lengths (reported, not binding) | the same report | the same |
| Table 7.3 (S4, reported): against svf as v4.2 runs it, lw, the best rule picked on the final set, the look-aheads and the offline best (on section 5's subsets); S-v43 at 2 % and 10 %; per cell and per length | the same report | the same |
| Figure 7.1: per seed, the distribution of the per-shift paired difference against the bar, with the −0.5 % and +0.5 % margins marked | the one-shot's per-shift outputs | `scripts/plot_v43_model.py` on `v43-train-ready`: `--rules <the one-shot's rules JSON> --policy seed0=<json> seed1=<json> seed2=<json> --out-dir docs/figures` writes `v43_fig7_1.png` and its `.json`. **For the user:** as written it pools each seed's per-shift differences over the cells and both lengths (Table 7.2's unit), while its title names the binding unit; a panel per cell would match Table 7.1 |
| Figure 7.2: where the policy differs from svf: the share of its choices svf would make (Wilson), and modules loaded per tester per shift, policy against svf | the one-shot's outputs (choices against svf at every decision) | `scripts/plot_v43_model.py`, the same command: `v43_fig7_2.png` and its `.json`, (a) the share of choices svf would make and (b) modules loaded per tester per shift, svf-imm and each seed, both pooled over the cells |

**Decided 2026-12-11 ((d)):** the binding judged unit is **every cell**; pooled is computed and reported (Table 7.2). It is in `docs/v4_3_targets.md` section 5.3 and the scheduler lock's `judged_unit`, and `scheduling/v43_lock` refuses any other value (on `v43-train-ready`).

## 8. The stretch set (reported, no bar)

**Table 8.1:** S-45, S-v43, tests with CV 15 % and testers ±25 % (120-module shifts, some with a blocked tester), each against its base scenario's development bar. From `scripts/evaluate_scheduler_v43.py --set stretch` (rules and locked seeds, no searches) and the report.

## 9. Physics: the all-RL cell and the gap check

| Table or figure | Filled from | Tool |
|---|---|---|
| **Table 9.1:** C1 (judged modules per hour, all-RL against the fair scripted cell under svf) and C2 (modules not tested), per training seed, pooled over shifts 3001-3006 | `results/v4/v43_cell/final/` | `scripts/run_v43_cell.py`, `scripts/final_cell_v43.sh --phase final`; scored by `scripts/v43_physics_report.py` (on `v43-train-ready`) |
| **Table 9.2:** C6, all-RL against the v4.2 cell (svf) per seed, beside the model's prediction for the same cells. A gap is found if a seed is more than 3 % below svf (decision 10) | the same; the model's prediction from the one-shot's numbers for those cells | the same |
| Table 9.3 (C3, reported): escapes, false rejects, sort correctness, force watches, failures by stage, robot time per job, tester utilisation, lead time | the same | the same |
| Table 9.4, the gap check's inputs and choices: each observation feature against the model's training range, observed visit durations against the Timing's means, the share of choices svf would make in physics against the model's | the shifts' decision logs (`decisions`, `control/cell_scheduler.py`) | `scripts/v43_decision_log.py` on `v43-train-ready`, one invocation per training seed, with the defaults decided 2026-12-11 ((c)): `--range-player policy`, `--range-shifts 300`, `--env-config configs/cell_scheduler_v1.yaml` (or `--range-json` to reuse a seed's range), and `--model-policy seedS=<one-shot json>` for the model's share |
| Text: the development shifts (seeds 100-101), wiring and gap only | `results/v4/v43_cell/dev/` | `scripts/final_cell_v43.sh --phase dev` |

**The physics report** (the gap in the tooling noted here on 2026-12-10) is now `scripts/v43_physics_report.py` on `v43-train-ready` (`docs/v4_3_tooling.md` section 11 there). It scores C1, C2, C3 and C6 from `results/v4/v43_cell/final/`, with C6 beside the model's prediction (`--model-rules`, `--model-policy`). It reads its bars from `docs/v4_3_targets.md` section 5.4, and gives a verdict only for final shifts and only once that file is approved with no TBD.

**Text:** what 6 physics shifts can and cannot resolve (about 3 %; plan section 5.2). The precise comparison is the model's, and the physics one is the transfer check.

## 10. The video

**Figure 10.1, the full-process video** (plan section 9; decision 12: training seed 0, a v4.3 development seed):
- one module through the cell;
- the scheduler's decisions overlaid;
- a sped-up shift beside the scripted cell;
- the scripted presentation (and the unload, if scripted) labelled on screen (amendment 1).

**What exists on `v43-train-ready`:** the recorder's scaffolding (`visualization/cell_video.py`): frames, captions that say learned or scripted, the last decision.

**Built on `v43-video` `51ab6d5`** (not merged into `v43-train-ready`; `docs/v4_3_video.md` there): `scripts/render_cell_video.py`, with
- the overlay: at each decision the policy's probability per tester, beside svf's choice;
- the split screen: the all-RL cell beside the fair cell, same seed;
- its choice rule written into the script: development seed 100 and the shift's first module (`--featured 0`).

Only a smoke film with stand-ins exists. The video itself needs the v4.2 cell lock and the scheduler lock.

File mode 644.

## 11. What I learned (to write after the results)

**Candidates are not written in advance.** Any lesson from the feasibility prototype (for example, that the bar includes "svf without one tester" because PPO found that one-line rule change) is a planning lesson, and is stated as such.

## 12. Limitations (known now; to complete after the results)

- **The model and the physics cell differ** (plan section 10.4, G1-G9). The main ones:
  - the v4.3 tester change exists only in the model (S-v43 has no physics check);
  - insertion failures in physics depend on the tester;
  - the model's visit times are fitted means.
- **The scheduler's judged comparison is in the model.** Physics can find a gap of a few percent, not a 0.5 % difference.
- **Not all-RL:**
  - the presentation is scripted;
  - the unload too, if it is not locked;
  - the place's input clamp and the slot's set-down are scripts.
- **Out-of-pose picking is future work, outside v4.3** (amendment 3).

## 13. Model cards and release

- **Model cards** (`docs/model_cards.md`): the scheduler, per seed, from the scheduler lock (`configs/scheduler_locks.yaml`).
- **The release archive:**
  - add the scheduler runs to `scripts/package_models.py`;
  - put the archive's sha256 in `scripts/fetch_models.sh`;
  - follow v4.2's release steps (`docs/v4_2_release_checklist.md` section 7).
