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

## 3. Two settings left to the user (PENDING USER DECISION)

Both are plain config values, at the plan's current values, marked `# PENDING USER DECISION` on their lines; the preflight lists them as warnings until the markers are replaced by the user's decision.

**(a) The training mix:** `loo_weight` in `configs/cell_scheduler_v1.yaml` and `configs/cell_scheduler_raw_v1.yaml` (`CellSchedulerConfig.loo_weight`): each leave-one-out cell's draw weight relative to an evaluation cell's. **Default 1.0, the plan as written** ("a cell, one of the Timings, uniformly"): with 7 evaluation and 9 loo cells, 43.75 % of training shifts are an evaluation cell's and 56.25 % a loo cell's; with `loo_unload` removed (7 + 6), 53.8 % / 46.2 %. For example 0.5 gives 60.9 % / 39.1 % (7 + 9); 0 never draws a loo cell. At 1.0 the draw is the plan's bit for bit (tested); any other value is one uniform draw over the weights. Validation during training uses the same mix.

**(b) The costly baselines' subsets:** `configs/v43_baselines.yaml` `search_subset`, per search, shifts **per length** (the first N of the 30- and of the 40-module shifts). **Default 100 each, the plan's 200-shift subset**; `look32` and `offline` are the pending ones (`look8` is set at the plan's 100 too). Read by `scripts/v43_baselines.py` (dev; `--search-subset N` still overrides all three, and the output records what ran) and by `scripts/evaluate_scheduler_v43.py --rules` (the final set's S4 readings), so dev and final use the same values unless the user says otherwise. Cost is linear in N: on dev, look32 is about 1.7 CPU-h per 50 per length.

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

Today (no cell lock) it says NOT READY: no visit times for any of the 16 cells, and the unload not locked. Tested against fixture cell locks (`tests/test_v43_training_ready.py`): complete (READY), each kind of wrong file, the unload scripted with and without the explicit edit, the loo cell equal to the v4.2 cell, the skills' locks, the configs, the sets.

## 5. The launch sequence

1. **The v4.2 cell lock lands** (`configs/v42_cells.yaml` `cell_lock.visit_times` and its Timing files; `configs/cell_locks.yaml`): merged into the v4.3 branch (the user's call).
2. `uv run python scripts/v43_train_preflight.py` until READY. If the unload stayed scripted: commit the removal of `loo_unload_seed0-2` from both training configs (then `tests/test_v43_training_cells.py` passes again).
3. **The user's two decisions** (section 3): commit the values, replacing the PENDING markers.
4. **Baselines:** `uv run python scripts/v43_baselines.py --dry-run`, then `--jobs 4` from a clean tree; commit `results/v4/v43_baselines/dev.json`.
5. **Targets:** fill `docs/v4_3_targets.md` from the baselines (and the judged-unit question there); the user approves (`*Approved by the user on <date>`); commit.
6. **Round 1's config:** `configs/cell_scheduler_ppo.yaml` reviewed and copied to `configs/cell_scheduler_ppo_r1.yaml`; commit.
7. `bash scripts/train_scheduler_v43.sh --round r1 --dry-run` (every check: tree, targets, baselines, config, cells).
8. **On the user's go:** `touch ~/scratch/logs/v43_sched_train/GO_r1`; `bash scripts/train_scheduler_v43.sh --round r1` (detaches; about 2.3 h; progress in `~/scratch/logs/v43_sched_train/chain.log`, each seed's dev reading in `dev_cell_scheduler_r1_seed<S>.json`).
9. Rounds 2-3 only if needed (at most 3), each config committed first. The raw ablation (one seed, `configs/cell_scheduler_raw_ppo.yaml` through `scripts/train.py`) has no launcher yet.
10. After the rounds (phase 4), the results are scored by the report tools of [v4_3_tooling.md](v4_3_tooling.md) section 11 (`v43_physics_report.py`, `plot_v43_model.py`, `v43_decision_log.py`).

## 6. Tests

`tests/test_v43_training_ready.py`, 18 tests: the two settings at the plan's values and marked pending; the mix's shares; the default draw the plan's bit for bit, weighted draws following their shares; the subsets checked and each search on its own subset; the baselines reading them; the preflight against fixture cell locks (above) and on the repository today; the held-out sets not opened; the probe's refusals (more than 50,000 steps, the repository's `runs/`, a round's name) and its env config equal to the production one except the cells.
