# v4.3 training readiness: throughput, time, the preflight, the launch

*Branch `v43-train-ready` (from v43-eval 88c8197), 2026-12-10. Readiness only: **no training round ran.** The one PPO run here is a 45,056-step throughput probe (plus a 2,048-step check of the probe itself) on the PLACEHOLDER timing fixtures, labelled so; it is not a round, not a baseline and not a scheduler. No held-out set was opened. Builds on [v4_3_tooling.md](v4_3_tooling.md) and [v4_3_plan.md](v4_3_plan.md).*

## 1. Measured throughput (`probes/v43_throughput.py`)

One process, one core (torch, OMP and MKL one thread each), `nice -n 19`, beside the running unload pilot and other work (load 5.0 before, 6.3 after, 16 cores). The env config is `configs/cell_scheduler_v1.yaml` with **only its cells replaced** by the two PLACEHOLDER fixtures (everything else as committed: 20-60 modules, both scenarios, ±10 % timing, blocks in 0.2 of shifts); the PPO settings are round 1's (`configs/cell_scheduler_ppo.yaml`, the prototype's, build choice 5: one env, MLP 64×64, n_steps 2,048, batch 256, 10 epochs, γ 0.999, ent 0.01), through the project's runner. Record: `results/v4/v43_readiness/throughput_probe.json` (probe at 4b4c8c1).

| What | Measured | Notes |
|---|---|---|
| env, random valid actions (training shifts) | **4,809 decisions/s** | 20,000 steps, 453 shifts, 44.2 decisions a shift |
| **PPO, round-1 settings** | **702 steps/s** | 45,056 steps (22 rollouts) in 64.2 s; the prototype measured 667-704 with three runs side by side |
| one validation pass (100 deterministic shifts, the runner's `eval_episodes`) | 2.8 s | every 100 k steps: 50 passes a seed |
| the dev evaluator's play (policy on dev shifts) | 0.029 s a shift | 28,000 shifts a seed (1,000 dev shifts × 7 cells × 4 variants) |
| look8 / look32 / offline, per dev shift (s45 and v43, 30 and 40 modules) | 0.95 / **4.39** / 0.83 s | for decision (b); the headroom check's logs said 1-2 / about 6 / 3.5-4.5 s a 40-module shift |

The cells are fixtures, but a step's cost does not depend on how many cells are listed (one cell per shift); the real fits may change decisions per shift a little. As a learning sign only, the probe's policy after 45 k steps on the two fixture cells is −6.7 % (s45) and −5.9 % (v43) against svf on 80 dev shifts (the prototype, on one cell without disturbances, reached svf at 20-60 k steps).

## 2. Time estimate (this machine)

At 702 steps/s and the planned **5,000,000 steps per seed** (`STEPS` in the launcher, `total_timesteps` in the config):

| | Wall / CPU |
|---|---|
| training, one seed | 1.98 h |
| + validation (50 passes) | + 0.04 h |
| + its dev reading (`evaluate_scheduler_dev.py`, one job) | + 0.23 h |
| **one seed, end to end** | **2.25 CPU-h** |
| **a round: 3 seeds side by side** (one core each, 60 s apart) | **about 2.3 h wall, 6.7 CPU-h** |
| at most 3 rounds | about 7 h wall in all (plus the time between rounds to read them) |
| the raw-observation ablation (one seed, no bar) | another 2.25 CPU-h, can run beside a round |

If the machine is busier and PPO drops to about 500 steps/s, a round is about 3.1 h wall. Memory: about 420 MB a seed (prototype). Before training, the baselines (phase 1) at the plan's subsets cost about 1.4 CPU-h of rules (`COST_S`) plus, at the probe's rates, look8 0.7, look32 3.4 and offline 0.65 CPU-h (7 cells × 2 judged scenarios × 200 shifts); `v43_baselines.py --jobs 4` splits them.

*Noted 2026-12-19 (review; no setting changed): two estimates above are out of date. (1) Since 2026-12-19 the strict two-job cap ([v4_3_plan.md](v4_3_plan.md) section 13, 2026-12-19 records, 3) starts each seed's training and each dev reading through one shared slot, at most two jobs on the machine. With both slots free a round is two seeds together, then the third: **about 4.6 h wall**; with one slot taken by other work the seeds run one after another: **about 7.2 h**; three rounds about 14-22 h wall, plus the time to read them. The raw ablation waits for a slot instead of running beside a full round. Each seed also logs the validation paired with svf (section 3 (e), about 0.15 h at the probe's rates), so a seed end to end is about 2.4 CPU-h and a round about 7.2 CPU-h. (2) The searches' costs above are at 100 shifts per length; at the decided subsets (section 3 (b)) they are look8 0.74, look32 0.85 and offline 0.65 CPU-h, so the baselines on dev are about 3.6 CPU-h with the rules' 1.4.*

## 3. Four settings, decided by the user on 2026-12-11

*Written 2026-12-11 as four self-contained decision items; **the user approved all four as recommended the same day** (in chat with the coordinator), recorded under each item and in [v4_3_plan.md](v4_3_plan.md) section 13. The options and costs are kept as the record of what was weighed. (a) and (b) are config values, now set, each line commented as decided (no `# PENDING USER DECISION` marker is left, so the preflight lists none); (c) is three command-line defaults of a phase-4 script; (d) is in [v4_3_targets.md](v4_3_targets.md) section 5.3 and in the scheduler lock's form (`judged_unit`). The mix shares are from `environments/cell_scheduler.cell_shares` (7 evaluation cells; 9 loo cells, or 6 with `loo_unload` removed); the CPU costs are the throughput probe's (section 1, `results/v4/v43_readiness/throughput_probe.json`: PLACEHOLDER timing, 8 shifts per search, so rough).*

### (a) The training mix: `loo_weight`

- **What it is:** each leave-one-out cell's draw weight relative to an evaluation cell's, in `configs/cell_scheduler_v1.yaml` and `configs/cell_scheduler_raw_v1.yaml` (`CellSchedulerConfig.loo_weight`). Validation during training uses the same mix. Evaluation is on the seven evaluation cells only, whatever the value.
- **Options and their cost.** No CPU cost either way (the steps per seed are the same); the cost is where the training shifts go. Share of training shifts from the evaluation cells / the loo cells:

| `loo_weight` | 7 + 9 loo cells | 7 + 6 (`loo_unload` removed) | Note |
|---|---|---|---|
| 1.0 | 43.75 % / 56.25 % | 53.8 % / 46.2 % | the plan as written ("a cell, one of the Timings, uniformly"); the draw is the plan's bit for bit (tested) |
| 0.75 | 50.9 % / 49.1 % | 60.9 % / 39.1 % | one weighted draw over the cells (a different random stream from 1.0's) |
| 0.5 | 60.9 % / 39.1 % | 70.0 % / 30.0 % | the same |
| 0 | 100 % / 0 % | 100 % / 0 % | the loo cells never drawn: in effect the build choice as first proposed, before the user's change of 2026-12-10 |

  The higher the weight, the more training goes to cells that are never judged (the variety the loo cells were added for); the lower, the more to the judged cells. No measurement says which gives the better scheduler: the probe ran on two fixture cells.
- **Default as committed before the decision:** 1.0.
- **Coordinator's recommendation: 0.75.** The loo cells stay in training (the user added them on 2026-12-10), and the judged cells get about half the shifts with all nine loo cells (50.9 %) and about three fifths if `loo_unload` goes (60.9 %), instead of fewer than half at 1.0 (43.75 %).
- **Decided by the user, 2026-12-11:** `loo_weight` **0.75** in both `configs/cell_scheduler_v1.yaml` and `configs/cell_scheduler_raw_v1.yaml`. (`CellSchedulerConfig`'s own default stays 1.0, the plan's draw, still tested bit for bit with an explicit 1.0.)
  *Noted 2026-12-12: v4.2 is outcome S (the unload stays scripted, D6), so `loo_unload_seed0-2` have left both training configs (cf10002, branch v43-outcome-s-prep). The decision is unchanged; the committed mix is now the "7 + 6" column above: **60.9 % / 39.1 %** over 13 cells ([v4_3_progress.md](v4_3_progress.md) section 8).*

### (b) The costly baselines' subsets: `search_subset`

- **What it is:** `configs/v43_baselines.yaml` `search_subset`, per search, shifts **per length** (the first N of the 30- and of the 40-module shifts). Read by `scripts/v43_baselines.py` (dev; `--search-subset N` overrides all three and the output records what ran) and by `scripts/evaluate_scheduler_v43.py --rules` (the final set's S4 readings), so dev and final run the same N. The searches are reported only (S4 and the targets' baselines table), never a bar: the bar's candidates are rules, run on the whole dev set. `look32` and `offline` were the open ones; `look8` is at the plan's 100.
- **Options and their cost.** CPU-h per set (7 cells × 2 judged scenarios × 2 lengths × N shifts, at the probe's 0.95 / 4.39 / 0.83 s a shift; the final set's S4 readings cost the same again):

| N per length | look8 | look32 | offline |
|---|---|---|---|
| 25 | 0.18 | 0.85 | 0.16 |
| 50 | 0.37 | 1.71 | 0.32 |
| 100 (the plan's 200-shift subset) | 0.74 | 3.41 | 0.65 |

  What trades is a reported number's precision against CPU. A search's paired difference against svf, per cell and scenario, has an interval that narrows as 1/√(2N). As a rough guide only, assuming the per-shift spread behind the plan's margin argument (about ±0.05 % at 2,000 paired shifts, [v4_3_plan.md](v4_3_plan.md) section 7.2), that is about ±0.16 % at 100 per length and ±0.32 % at 25; the searches' own spread has not been measured.
- **Default as committed before the decision:** 100 per length for each search (the plan's): 4.80 CPU-h per set for the three searches.
- **Coordinator's recommendation: look32 at 25 per length, offline at 100.** look32 is the one costly search (4.39 s a shift, about five times look8's and offline's; 3.41 of the 4.80 CPU-h per set at the defaults) and it is reported only; at 25 the three searches cost 2.24 CPU-h per set. The offline best is cheap and is the upper bound, so it keeps the plan's 100. If chosen, the "200-shift subset" in [v4_3_targets.md](v4_3_targets.md) section 5.1 (S4) is reworded for look32 (50 shifts) when the targets are filled.
- **Decided by the user, 2026-12-11:** `search_subset` **look32 25** per length, **offline 100**, look8 100 (`configs/v43_baselines.yaml`): 2.24 CPU-h per set for the three searches at the probe's rates. The S4 wording in [v4_3_targets.md](v4_3_targets.md) sections 3 and 5.1 says so (look32 on a 50-shift subset).

### (c) The decision log's training range (`scripts/v43_decision_log.py`)

- **What it is:** the gap check's input part ([v4_3_plan.md](v4_3_plan.md) section 5.2; targets C6; the write-up's table 9.4) flags every physics decision with an observation feature outside the model's training range (per feature minimum and maximum, `range_check`). The range is made by playing training-env shifts, set by three command-line options: `--range-player policy|svf` (who plays them), `--range-shifts` (how many) and `--env-config` (which env). They are script defaults, not config values (no marker); the output records what was used (`training_range`: the env config and its sha256, the player, the run, the shifts, the decisions).
- **Options and what each changes:**
  - `--range-player policy` (default): the seed's own scheduler run plays the shifts, so the range is the states this scheduler reaches in its training env; one run per invocation (one invocation per seed, or `--range-json` to reuse a range). `svf`: one range for every seed, from the states svf reaches. A policy that serves differently puts the cell in states svf does not (the prototype's policy loaded the drawer 0.46 times a shift against svf's 1.0, plan section 10.3), so physics decisions can be flagged for what the policy does rather than for a physics gap, and the other way round.
  - `--range-shifts 300` (default): about 13,000 decisions at the probe's 44.2 decisions per training shift (random play; a policy's count differs). More shifts widen the minimum and maximum (rarer draws), so fewer flags; fewer shifts, more flags. Cheap either way: at the probe's 0.029 s per dev shift of a policy's play, 300 shifts take about 10 s (an estimate; training shifts are 20-60 modules).
  - `--env-config configs/cell_scheduler_v1.yaml` (default, the committed training config): every training draw (16 cells, ±10 % timing, a block in 0.2 of the shifts, 20-60 modules, both scenarios, false fails 2-10 %), so the range is what the network saw in training. An evaluation-like config (real timing, no block, the seven evaluation cells) gives a narrower range and more flags; it asks "is physics like the shifts it was judged on?" instead of the plan's question, "is the physics cell the cell the scheduler was trained for?" (section 5.2). *Noted 2026-12-12: "16 cells" was outcome A's list; with v4.2 at outcome S, `loo_unload_seed0-2` have left the config (cf10002) and the draw is over **13 cells**. The decision is unchanged.*
- **Default as committed before the decision:** `policy`, 300, `configs/cell_scheduler_v1.yaml`.
- **Coordinator's recommendation: keep the committed defaults**, the scheduler's own training-env shifts. That range answers the plan's question, and per seed it is the states that seed's final scheduler reaches under training conditions.
- **Decided by the user, 2026-12-11:** the committed defaults are the decision: `--range-player policy`, `--range-shifts 300`, `--env-config configs/cell_scheduler_v1.yaml` (one invocation per training seed, or `--range-json` to reuse that seed's range). No code change.

### (d) The binding judged unit: pooled or every cell

- **What it is:** the model one-shot's verdict per seed and judged scenario (S1-S3, [v4_3_targets.md](v4_3_targets.md) section 5.1) is computed both ways (`v43_eval.UNITS`); one is binding, recorded in the targets (section 5.3, TBD) and in the scheduler lock's `judged_unit`. The write-up's Table 7.1 shows the binding unit and Table 7.2 the other (`docs/v4_3_writeup_outline.md`, on branch v42-figures). It must be fixed before the targets are approved.
- **Options and their cost:**
  - **pooled:** each judged scenario over the seven evaluation cells and both lengths together, each (cell, shift) paired with its own cell's bar: 28,000 paired shifts per scenario, one sign test. Cost: a cell where the policy is worse than its bar can be hidden by cells where it gains (in the fair cell's model the prototype's PPO found +0.8-1.0 % over svf, mostly one habit, plan section 10.3).
  - **every_cell:** the checks in each cell separately (4,000 paired shifts each, twice decision 9's 2,000), the seed's verdict the weakest cell's. Cost: stricter. S2 (the win) must hold in all seven cells, where the headroom check found about 0 % online room in the v4.2 cell (plan section 2.1), so a win becomes unlikely; and seven sign tests per scenario raise the chance that a policy truly level with its bars misses in one cell (up to 1 − 0.975⁷ ≈ 16 % if the cells were independent, against about 2.5 % for one test).
  - **Not implemented: S1 and S3 in every cell, S2 pooled** (no cell worse by the margin; the win judged on the pool). A few lines in `v43_eval.judge_seed`, a third `judged_unit` in `v43_lock` and `scheduler_v43_report.py`, and its tests; not written.
- **Default as committed before the decision:** none (TBD); both units are computed and reported.
- **Coordinator's recommendation: every_cell.** Decision 8 is one scheduler per seed for every cell, and every_cell is the reading that supports that claim: no cell may be worse than its bar by the margin. Power is not the issue (4,000 paired shifts per cell). Its cost falls mostly on the win, which the plan already expects to be unlikely (section 8: a tie in S-45, at best a small win in S-v43). If the user wants the win to stay reachable, the third option keeps the every-cell guard and judges the win pooled.
- **Decided by the user, 2026-12-11:** **every_cell** is binding; pooled is computed and reported (the write-up's Table 7.2). The hybrid is not chosen and not implemented. Recorded in [v4_3_targets.md](v4_3_targets.md) section 5.3, as `v43_eval.JUDGED_UNIT`, and in the scheduler lock's form (`configs/scheduler_locks.yaml`): `v43_lock.entry_problems` refuses a lock whose `judged_unit` is not `every_cell`.
  *Noted 2026-12-19: superseded by the user's decision of 2026-12-19, before any v4.3 data and before the targets' approval ([v4_3_plan.md](v4_3_plan.md) section 13, the verdict rule; targets U9): the hybrid is now binding and implemented (`judged_unit: hybrid`: S1 and S3 in every cell, S2 and S3 pooled), with S1's sign clause against a 55 % margin. The record above is kept as written.*

### (e) Figure 6.1's input: the validation paired with svf (`eval_paired_svf`)

*Added 2026-12-11, after the four above ([v4_3_progress.md](v4_3_progress.md) section 6).* SB3's validation logs only returns on random validation shifts, never paired with a rule, so the write-up's Figure 6.1 had no input. `TrainConfig.eval_paired_svf` (shifts per judged length) turns on `training/scheduler_eval.PairedSvfCallback`. At each validation it plays the policy and svf on fixed validation-stream shifts, every evaluation cell, both judged scenarios, into `eval/paired_svf.json(l)`. It is logging only: a 512-step run is bit for bit the same with and without it (`tests/test_v43_paired_svf.py`). 10 per length is 280 policy shifts per validation, about 6-7 min over a 5 M-step run at the fixture's rate.
- **Decided by the user, 2026-12-11:** `eval_paired_svf` **10** in `configs/cell_scheduler_ppo.yaml` and `configs/cell_scheduler_raw_ppo.yaml`, the templates round 1 and the ablation are copied from. `scripts/scheduler_round_check.py` refuses a round's config, or the raw ablation's, without it (missing, 0 or not a whole number >= 1), so a round copied without it is refused before training (`tests/test_v43_tools.py`).

## 4. The preflight: `scripts/v43_train_preflight.py`

```
uv run python scripts/v43_train_preflight.py            # the repository's cell lock
uv run python scripts/v43_train_preflight.py --cells-file <v42_cells.yaml> \
    --locks-file <cell_locks.yaml> --root <dir> [--runs-dir <dir>] [--json <report>]
```
Exit 0 READY (warnings printed), 1 NOT READY (every problem printed at once). It checks, against the given v4.2 cell lock:
1. **The cells:** fair, v42 and v41style defined, training seeds 0-2, which loo cells exist.
2. **The unload (amendment 2):** if the v4.2 cell defines no `loo_unload` while a training config still names `loo_unload_seed0-2`, **NOT READY**, naming the explicit, committed edit due in both configs (never dropped silently); after that edit it passes and prints the new mix. If the unload is scripted but `loo_unload` is still defined (it is then the v4.2 cell again), a warning. With the unload scripted, no unload lock is required.
3. **The training configs:** the seven evaluation cells, then every defined loo cell per seed, in order; no Timing files by path, no `allow_placeholder`; `loo_weight` valid; the resulting mix printed.
4. **The visit-times files** of every cell the configs name (evaluation and loo): the entry, the file, its sha256 prefix (16 hex), fitted for that cell from binding shifts (`v42_cell.visit_times_problems`), a readable non-PLACEHOLDER Timing; then each config's env built on them and one svf shift per cell and scenario played to its end. Cell-lock entries no config names: a warning.
5. **The skills' locks:** every skill a v4.2 cell learns locked for seeds 0-2 (`v42_cell.missing_locks`), `{seed}` in the run, two 16-hex prefixes per seed. Missing run directories are a warning (the physics shifts read them, training does not).
6. **The sets:** the dev set's digest recomputed (2d2b43967615); the final and stretch sets **never opened**: tracked, unmodified, and the committed blobs (git's index).
7. **Pending decisions:** every `# PENDING USER DECISION` line left, with its value.

Today (no cell lock) it says NOT READY: the cell lock lists no visit times, and none of the 13 cells has its own (`visit times: 0 of 13 cells good`; 14 problems, nothing else). That is outcome B's tree after the explicit edit (since 2026-12-12: v4.2 is outcome S, the outcome-B definitions merged and `loo_unload_seed0-2` removed): the unload is SCRIPTED and there is no unload line. On outcome A's tree, before that, it named the 16 cells and the unload not locked. Tested against fixture cell locks (`tests/test_v43_training_ready.py`): complete (READY), each kind of wrong file, the unload scripted with and without the explicit edit, the loo cell equal to the v4.2 cell, the skills' locks, the configs, the sets. Since 2026-12-11 (93288ec) the fixture locks build each unload case from either outcome's tree, so these tests pass under both outcomes; the repository's own state is checked for the outcome the tree is in ([v4_3_progress.md](v4_3_progress.md) section 5.4).

## 5. The launch sequence

1. **The v4.2 cell lock lands** (`configs/v42_cells.yaml` `cell_lock.visit_times` and its Timing files; `configs/cell_locks.yaml`): merged into the v4.3 branch (the user's call).
2. `uv run python scripts/v43_train_preflight.py` until READY. If the unload stayed scripted: commit the removal of `loo_unload_seed0-2` from both training configs. Then `tests/test_v43_training_cells.py` and `tests/test_v43_training_ready.py::test_the_tree_is_one_outcome_in_every_file[B]` pass again; no test needs rewriting for either outcome (2026-12-11, [v4_3_progress.md](v4_3_progress.md) section 5.4).
   *Noted 2026-12-12 (v4.2 is outcome S), on branch v43-outcome-s-prep: the outcome-B definitions are merged ahead of the cell lock (v42-integration d8505b0, which carries v42-cell 87f65ef: merge a1ae779), and the removal of `loo_unload_seed0-2` is committed (cf10002). The preflight's only problems left are the cell lock's missing visit times, so step 1 (the lock, re-merged from v42-integration) is what remains here.*
3. **The user's four decisions** (section 3): **done, 2026-12-11.** (a) and (b) are committed in the configs; (c) is the decision log's committed defaults; (d) is in `docs/v4_3_targets.md` section 5.3 and the scheduler lock's form (`judged_unit: every_cell`). (e), `eval_paired_svf` 10, is in the PPO templates and checked by the round check: keep it when copying a template to a round's config.
4. **Baselines:** `uv run python scripts/v43_baselines.py --dry-run`, then `--jobs 4` from a clean tree; commit `results/v4/v43_baselines/dev.json`.
5. **Targets:** fill `docs/v4_3_targets.md` from the baselines (and the judged-unit question there); the user approves (`*Approved by the user on <date>`); commit.
6. **Round 1's config:** `configs/cell_scheduler_ppo.yaml` reviewed and copied to `configs/cell_scheduler_ppo_r1.yaml`; commit.
7. `bash scripts/train_scheduler_v43.sh --round r1 --dry-run` (every check: tree, targets, baselines, config, cells).
8. **On the user's go:** `touch ~/scratch/logs/v43_sched_train/GO_r1`; `bash scripts/train_scheduler_v43.sh --round r1` (detaches; about 2.3 h as first estimated, about 4.6-7.2 h under the two-job cap: section 2's note of 2026-12-19; progress in `~/scratch/logs/v43_sched_train/chain.log`, each seed's dev reading in `dev_cell_scheduler_r1_seed<S>.json`).
9. Rounds 2-3 only if needed (at most 3), each config committed first.
10. **The raw-observation ablation** (decision 5: one seed, no bar; launcher added 2026-12-11, 9f2db30). It is the ablation of a round R:
    - `configs/cell_scheduler_raw_ppo.yaml` copied to `configs/cell_scheduler_raw_ppo_<R>.yaml` with round R's PPO settings (every key but `task`, `env_config` and `init_from` equal to `configs/cell_scheduler_ppo_<R>.yaml`'s), and committed.
    - `bash scripts/train_scheduler_raw_v43.sh --round R --dry-run`.
    - **On the user's go:** `touch ~/scratch/logs/v43_sched_train/GO_raw_<R>`, then `bash scripts/train_scheduler_raw_v43.sh --round R`. It detaches and trains one seed (0) into `runs/cell_scheduler_raw_<R>_seed0` (about 2.25 CPU-h, section 2), then makes that run's dev reading (`dev_cell_scheduler_raw_<R>_seed0.json`). Progress goes to the same `chain.log`. It can run beside a round: the round launcher's check for a running scheduler training does not match it.
    - **It refuses** (every reason printed at once, before anything runs):
      - its own marker `GO_raw_<R>` is missing (the round's `GO_<R>` does not arm it);
      - `raw_<R>.started` or the run directory exists (run once per round);
      - the tree is dirty, another raw training is running, or `/usr/bin/time` is missing;
      - any reason of `scripts/scheduler_round_check.py --raw --round R --steps 5000000`. These are every check of round R itself: its config committed, pure PPO, 5,000,000 steps, the cells, the env building on the v4.2 cell lock, the targets approved, the baselines committed. Then the ablation's own: its config committed, task `cell_scheduler_raw`, every other setting round R's, and a warm start only from an earlier ablation; its env config committed, `visit_features: false`, every other setting the same as round R's env config, and building on the v4.2 cell lock.
    - Today its dry run refuses with no `GO_raw_r1`, `configs/cell_scheduler_ppo_r1.yaml does not exist` and `configs/cell_scheduler_raw_ppo_r1.yaml does not exist`. Without the cell lock, its env does not build.
    - Which round it ablates (r1, or the round whose seeds are locked) is the user's call. *Decided by the user on 2026-12-11: the locked round (section 6, last paragraph).*
11. After the rounds (phase 4), the results are scored by the report tools of [v4_3_tooling.md](v4_3_tooling.md) section 11 (`v43_physics_report.py`, `plot_v43_model.py`, `v43_decision_log.py`).

## 6. Tests

`tests/test_v43_training_ready.py`, 25 tests: 18 at e393110; two added at aca23e4 (an unreadable training config is a problem; the default configs from this repository for a v4.2 tree); five at 93288ec (the fixture cases built the same from either outcome's tree, 3; the tree's own outcome checked in every file, 2, one of them skipped on each tree). They cover the two config settings ((a) and (b) of section 3) at the user's decided values (2026-12-11), no pending marker left (the loo_weight 1.0 draw still tested bit for bit, with an explicit config); the mix's shares; the default draw the plan's bit for bit, weighted draws following their shares; the subsets checked and each search on its own subset; the baselines reading them; the preflight against fixture cell locks (above) and on the repository today; the held-out sets not opened; the probe's refusals (more than 50,000 steps, the repository's `runs/`, a round's name) and its env config equal to the production one except the cells. They pass under either outcome of the unload (v4_3_progress.md section 5.4). The raw ablation's launcher: `tests/test_v43_tools.py`, 2 tests. One test covers its dry runs only (not armed without `GO_raw_r1`, even with `GO_r1`; run once; its run directory; at most three rounds; refused today, nothing launched). The other covers `scheduler_round_check.raw_problems` in a test repository (each difference from round R's config or env named, round R's own checks with it, the committed configs passing the ablation's own checks, and without the cell lock the env not building).

**Decided by the user (2026-12-11):** the raw-observation ablation runs against the round that is locked (`scripts/train_scheduler_raw_v43.sh --round <locked round>`), not round 1 by default.
