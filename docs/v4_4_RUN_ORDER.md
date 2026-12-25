# v4.4 run order, from approval to the chain verdict (tooling notes, NOT pre-registered)

The rule is `docs/v4_4_preregistration.md`. Section numbers (§) below refer to it. This page lists
the steps and the commands that exist for them, run from the approved checkout (`PYTHONPATH=$PWD/src`).

- **The code.** The approved code is `v44-code5` (from `v44-code4` `f7d2772`: the final check's
  S4 and S5, below), merged into `v44-code` at the approval commit (§11). Both launchers default
  to the checkout `~/projects/polypanda_v44code` on `v44-code`.
- **Hand-run steps run under the slot** (v44-code5): the set and pool builds, the one-shots and
  the chain are started as `bash scripts/v44_slot.sh --label <name> -- python scripts/<step>.py ...`
  (the user's rule beside a v4.2 stage, then `v44_jobs.py slot`: one job, counted and started
  under the shared lock). Their real runs refuse otherwise (`v44_v42rule.under_slot_problems`).
  Exit 75: no slot now (with `--no-wait`); 76: a v4.2 stage runs and there is no room beside it
  (nothing started, nothing waits; start it again later).
- **GO.** Every GO file is written by the user and never by code. A `GO_V44:<key>` entry means a
  line `<key> <40-hex commit>` in `~/scratch/logs/v44/GO_V44`. The launchers' GO files also need
  a `prereg <commit>` line.
- **Recording.** After each reading, the user records it in the ledger with
  `python -m polypanda.evaluation.v44_ledger record ...`. To see what may run next and which GO it
  waits for, run `python -m polypanda.evaluation.v44_ledger status`. Every `v44_gates` reading
  records `prereg_commit` and `prereg_sha256`: the commit that last changed the text at the
  checkout's HEAD and the text's hash (§16 S9), so readers run from the approved checkout.
- **Process-hours.** Figures are from §9. "Not in §9" means §9 gives no figure for that step.
  Where a step is marked **est.**, the figure is a tooling ESTIMATE added on `v44-tools5`, NOT in
  the pre-registration. It is scaled from a measured smoke and is a planning aid only (see "The
  estimates" below the table).

| # | Step (§) | Command | GO | Gate / what is recorded | Process-h |
|---|---|---|---|---|---|
| 0 | Approve the text. Merge `v44-code` with the approved text at the approval commit, in `~/projects/polypanda_v44code` on `v44-code` (the launchers' defaults). Fill and commit the place v2 sheet from §3, B2's configs and the templates (§11). | (the user's) | - | the "Approved by the user" line | - |
| 1 | Bias check (§2) | `python scripts/run_v44_bias_check.py [--dry-run]` (tools9): it takes the ledger's next check k (seeds 780000 + 20k, k 0-9), runs `probes/replay_bias_check.py` on them as one job under the slot lock (§2's six cells, both envs, the same 20 episodes in each; the pad correction −0.8 mm for check 0, each hand-off's own (`weld`) from check 1: `v4_4_run_notes.md`, 2026-12-22), writes the spec of every check so far (`~/scratch/logs/v44/bias/spec<k>.json`) and `v44_gates bias` to `~/scratch/logs/v44/readings/bias_<k>.json`, and prints the `record --kind bias` command (the user's). On the bias seeds the probe itself refuses without the approved text at HEAD, the GO line, section 2's parameters and the ledger's turn | `GO_V44:bias` | PASS / recheck on the next 20 / to the user | not in §9; est. under 0.1 a check |
| 2 | Presentation-tolerance reading (§8). It must run before round 1's configs are committed. | `scripts/measure_present_tolerance.py --out T` (tools10: after its checks it runs as one job under the slot lock, waiting for a slot; `--no-wait` starts nothing without one, exit 75) | (the approved text at HEAD) | reported, never gating | about 0.25 |
| 3 | G's sweep (§4 item 1, §15). Then commit G, the env, the PPO config, the sheet and the reading. | `scripts/measure_unload_g.py --out G` (tools10: one job under the slot lock, as step 2); check with `unload_v2_round check --mode pilot` | (the approved text at HEAD) | G, or "the user decides" | 0.5-1 |
| 4 | The pool and the sets (§3, §6). This needs bias PASS. | first, §11's regrep (after approval; §17 A7: run and read before any set is drawn, at the commit the sets will be drawn from): `python scripts/v44_seed_regrep.py --drawing <commit> --include-shifts --out results/v4/v44/seed_regrep.json` (tools7: every local branch and the drawing commit, the v4.4 ranges and set seeds; lists the hits, own files apart; the reading and the box are the user's, and a hit read as a use stops that drawing until the user decides. `--include-shifts`, §17 B1, decided by the user on 2026-12-19, option (i): the final shifts 4001-4006 grepped too; the development shifts 200-219 are not grepped, the limit stated in the output, and are checked instead against the earlier releases' shift and development seeds as §6 lists them, `v44_seeds.RESERVED`); then the user's readings of its hits: `python scripts/v44_seed_regrep.py --record results/v4/v44/seed_regrep.json --readings <the user's readings.json> --out results/v4/v44/seed_regrep_read.json` (every hit read; a hit read as a use stops the drawing); then, each under the slot (v44-code5), `bash scripts/v44_slot.sh --label make_place_v2_offcentre -- python scripts/make_place_v2_offcentre.py rollouts`/`topups` (`merge` runs no physics), `bash scripts/v44_slot.sh --label make_place_v2_pool -- python scripts/make_place_v2_pool.py ...`, `bash scripts/v44_slot.sh --label make_place_v2_offcentre -- python scripts/make_place_v2_offcentre.py set-rollouts ...`, each place set's scripted hand-offs `bash scripts/v44_slot.sh --label make_cell_place_handoffs -- python scripts/make_cell_place_handoffs.py --fast --seed $(python scripts/draw_v44_sets.py <set> --handoff-seed) ...` (tools10: on a v4.4 set's derived seed it refuses without the approved text at HEAD and the `draw` GO line, and records `v44_set`, which the real draw requires), `bash scripts/v44_slot.sh --label draw_v44_sets -- python scripts/draw_v44_sets.py <set>`, commit; `record --kind drawn --ref <commit> --regrep results/v4/v44/seed_regrep_read.json` (v44-code5: refused unless every hit is read, at `--ref` or an ancestor of it; a hit read as a use needs the user's dated decision first, D2 of 2026-12-20: `python -m polypanda.evaluation.v44_ledger record --kind regrep-decision --hit <id> --decision "<text>" --date YYYY-MM-DD --regrep results/v4/v44/seed_regrep_read.json`, which the drawn line then cites) | `GO_V44:draw` | digests committed | not in §9; est. 2.5-4 (the top-ups' resets: §9's under 0.1) |
| 5 | Place v2 round 1 pilot (§3) | `bash scripts/launch_place_v2.sh pilot`, which trains, then runs `run_place_v2_pilot_probes.py` (the low-z probe, the flipped-bin probe, `v44_gates wrap`, the consistency checks, `v44_gates pilot`; `--resume` after a crashed probe); then `record --kind pilot --skill place_v2 --round 1` | `v44_place_v2_r1/GO_PLACE_V2_R1: pilot` | items 1-2; a NO-GO ends the round | part of 22-23 |
| 5r | The place pilot's reported probes (§3 "reported, not gating"; §8). Run after step 5's training, before or after its gate. | `python scripts/run_place_v2_reported_probes.py --run runs/cell_place_v2_r<R>_pilot_seed0 --out-dir ~/scratch/logs/v44_place_v2_r<R>/reported_probes [--round R] [--locked-seeds 0 1 2]` (tools6). It runs the corner (`place_v2_low_z.py --probe corner`), the locked v4.2 place under Zo on item 2's episodes (`--probe locked_zo`, each locked seed, its bytes `cell_locks.yaml`'s), the flipped bin stochastic, the other bin, and the 100 fresh, then wraps them and writes `summary.json`. No verdict, no ledger line | the round's `GO_PLACE_V2_R<R>: pilot` (the pilot's seeds) | reported only; v44_gates refuses these records as item 2's | not in §9; est. under 0.5 (498 place episodes at 1-3 s) |
| 6 | Unload v2 round 1 pilot (§4). This can overlap steps 5 and 7. | `bash scripts/launch_unload_v2.sh pilot`, which trains, then runs `run_unload_v2_pilot_probes.py` (probes A and B with `--script-env configs/cell_unload_r3b2.yaml`: the script arm is U1's comparator in B2's env, +20 mm, the policy in its run's env, window G, §16 B1; the runner refuses without B2's file at its sha256, and `unload-pilot` refuses a probe without `summary.script_env`); then `record --kind pilot --skill unload_v2 --round 1` | `v44/GO_UNLOAD_V2_R1: pilot` | `unload-pilot` items 1-5 | 6.5-8 |
| 7 | Place v2 seeds | `bash scripts/launch_place_v2.sh seeds` | `GO_PLACE_V2_R1: seeds` | - | rest of 22-23 |
| 8 | Unload v2 seeds. These may train beside place v2. | `bash scripts/launch_unload_v2.sh seeds` | `GO_UNLOAD_V2_R1: seeds` | - | 16.5-21 |
| 9 | Place v2 lock reads (§3). Commit the outputs. | `scripts/v44_lock_reads.py place_v2 --round R`, then the printed `record --kind lock ... --runs runs` | (the seeds' GO) | `place-lock`: LOCK / NO_LOCK; the ledger line keeps each seed's sha256. The v4.2 comparator must be, byte for byte, `configs/cell_locks.yaml`'s for its seed (tools6, A8). The lock reads, `evaluate_place_v44.py`, the chain's baseline arm and the readers `place-lock`, `place-oneshot` and `baseline` all refuse it otherwise | not in §9 (5 dev evaluations of 312 a seed, plus 2); est. 1.5-2.5 a round |
| 10 | Unload v2 lock reads (§4 (a), (b)). Needs place v2 locked. | `scripts/v44_lock_reads.py unload_v2 --round R --place-reads results/v4/v44/lock_reads/place_v2_r<R>`, then the printed `record` | (the seeds' GO) | `unload-lock`: U1 dev, `check --n 40`, T1/T2 | 11-15 (the replays); the U1 dev evaluations est. 0.5-1 more |
| 10r | Every replay under the reported models E, I, C and Cb (§2, §8: "every replay under C2, Cb, C, E and I with the script's own net loss and success by offset band"). Run after step 10's lock reads, for each unload round read. | `python scripts/run_place_v2_replay_models.py --round R --lock-reads results/v4/v44/lock_reads/unload_v2_r<R> --place-reads results/v4/v44/lock_reads/place_v2_r<P>` (tools7): 3 seeds × 4 models × (place v2's locked seed, the script) through `probes/place_v2_replay.py run --model M`, then `summary.json` (`v44_report.replay_summary`: C2 read from the lock reads, each actor's net loss against its committed `place_dev_v2` rows, failure kinds, success by \|offset\| band (v4.2 §13.4's bins) and by sign, McNemar against the script). No T1/T2, no verdict, no ledger line | (place v2 locked in the ledger) | reported only | in §9's "replays per unload round"; est. about 4.5 (24 × 312 episodes at v4.2's 7.5 / 15 min a run) |
| 11 | Only after a failed round (§0, §3, §4): the next round | unload: fill and commit `configs/cell_unload_v2_r2{,_ppo,_sheet,_pilot_gate}.yaml` (`unload_v2_later env`/`rows`/`check`), then `launch_unload_v2.sh pilot\|seeds --round 2`. Place v2 (tools5): fill and commit `configs/cell_place_v2_r2_sheet.yaml` from its template (e2's half-width pinned at 3.0 mm, §17 B9, decided by the user on 2026-12-19), `configs/cell_place_v2_r2{,_ppo,_ppo_pilot}.yaml` (`place_v2_later print --what env\|ppo\|pilot`, then `place_v2_later check --round 2 --ledger L`), then `launch_place_v2.sh pilot\|seeds --round 2` (the pilot's probes on 782400-782699 run after its training, as step 5); round 3 likewise, refused until its change and the user's approval are committed. Round 3's sheet names its base round (`base.round`, §17 B7, decided by the user on 2026-12-19: round 2's configs if round 2's pilot was GO, else round 1's; a NO-GO round's change is dropped; `check --ledger` refuses any other); unload round 3's pilot gate takes its seeds from 780730-780999 (§17 B8, `configs/cell_unload_v2_r3_pilot_gate_TEMPLATE.yaml`) | unload: `v44/GO_UNLOAD_V2_R2: pilot\|seeds`; place: `v44/GO_PLACE_V2_R2: pilot\|seeds` (round 3: `_R3`) | as steps 5-10 | 22-28 a round (unload); about 22-23 (place) |
| 12 | U1's one-shot (§5), then the stretch set | `bash scripts/v44_slot.sh --label evaluate_unload_final_v44 -- python scripts/evaluate_unload_final_v44.py eval_sets/unload_final_v2.json --actor run:runs/cell_unload_v2_r<R>_seed<s>@final --seed s --out ...` (×3, plus `--actor script`, which runs in B2's env for evaluation, +20 mm, and records it: `unload-oneshot` and `unload-lock` refuse a script arm without `actor.unload.script_env` B2's, v44-code5); `v44_gates unload-oneshot`; `record --kind unload_oneshot`; then the same on `unload_stretch_v2.json` | `GO_V44: oneshots` | U1 (stretch: reported) | not in §9; est. 1-2 a set |
| 13 | Place one-shots (§5) | `bash scripts/v44_slot.sh --label evaluate_place_v44 -- python scripts/evaluate_place_v44.py eval_sets/place_final_v2.json --one-shot --actor <v2 s \| script \| run:runs/cell_place_r2_seed<s>@final> --out ...`, and the same on `place_offcentre_final_v1`; `v44_gates place-oneshot`; `record --kind place_oneshot`; then `place_stretch_v2` | `GO_V44: oneshots` | PV1, PV2, time (PV3: reported; PV2 split by the capture verdict: `v44_report pv2-capture`, tools7, reported) | not in §9; est. 3-5 (all three sets) |
| 14 | The chain (§5) | `bash scripts/v44_slot.sh --label evaluate_chain_v44 -- python scripts/evaluate_chain_v44.py eval_sets/chain_final_v1.json --one-shot --unload <u s> --place <p s> --seed s --out ...` (×3); the scripted chain; the baseline arm (`--place baseline-zo:run:runs/cell_place_r2_seed<s>@final`, ×3); `v44_gates chain` (its spec: `seeds` {s: `chain`, `scripted`}, and `unload_oneshot` and `place_oneshot`, the committed readings of steps 12 and 13, from which U1, PV1, PV2 and the time bar are read, never typed: §16 M12) / `baseline`; `record`. The rows keep the place's start as `place_start_mm` (§16 M8; `present.realized_mm` is §2's realized place) | `GO_V44: chain` | win / tie / miss per seed; the headline only at 3/3 ≥ tie | about 9-14 (8,400 episodes at §9's rate) |
| 15 | Write-up (§8) | `python -m polypanda.evaluation.v44_writeup template > manifest.json`, fill it with the files, then `python -m polypanda.evaluation.v44_writeup collect --manifest manifest.json --out writeup.json --md writeup.md` (tools7). Beside it: `python -m polypanda.evaluation.v44_report pv2-capture --set eval_sets/place_offcentre_final_v1.json --spec <place-oneshot spec> --reading <its reading> --out pv2_capture.json` (PV2 split by the capture verdict, §8). No physics, no verdict: a gate's verdict appears only quoted from its reading | - | reported only (`"verdict": null`) | no physics |

**Overlap with v4.3 under the cap (§9).** No more than two processes may run at once on the
whole machine, and v4.3 counts toward that.

- **Which processes count.** Every v4.4 step above is a single process. Each of them counts as one
  job in `polypanda.training.v44_jobs`. A v4.3 cell shift also counts as one job, a cell stage
  run with `--jobs N` counts each of its N forks as a job (§17 B2, decided by the user on
  2026-12-19), and so do v4.3's trainings and evaluations (`train.py`, `evaluate_scheduler_*.py`,
  `v43_baselines.py`) and a v4.2 cell shift (`run_v42_cell.py`, started by `dev_cell_v42.sh` or
  `final_cell_v42.sh`), from whichever checkout. A `uv run` wrapper and its Python count once.
  Another project's Python (outside every `polypanda*` checkout) never counts. The list:
  `python -m polypanda.training.v44_jobs count --list --patterns`.
- **What waits for a slot.** The launchers and `v44_lock_reads.py` refuse to start, or wait, until
  a slot and 3.5 GB plus 3 GB of free memory are available; both pilot-probe runners refuse
  without a slot. The bias check's runner (step 1) and, since tools10, the tolerance reading and
  G's sweep (steps 2-3) run their physics as one job under the slot lock (they wait for a slot).
  Since v44-code5 the steps run by hand (the builds, the one-shots, the chain) run under
  `bash scripts/v44_slot.sh` too, and refuse their real sets otherwise.
- **Beside a v4.2 stage** (the user's rule, as v4.3's `scripts/v43_jobcap.sh` enforces it; v44-code5,
  `polypanda.training.v44_v42rule`): while `dev_cell_v42.sh` or `final_cell_v42.sh` runs, at most
  one v4.3/v4.4 job beside it, only with 7 GB available, and no launcher left waiting. Every v4.4
  launcher, runner and hand-run step plans each start under that rule: with no room beside the
  stage it refuses with the reason (the launchers' checks; the runners' preflight) or, if the room
  is gone when a step's turn comes, stops (exit 76) instead of waiting. A launcher's chain then
  logs `<run> NOT STARTED ... start it later with: rerun --run <run>`; a runner keeps its finished
  steps (`--resume` later). `--at-once 2` is refused beside a v4.2 stage. With no v4.2 stage
  waiting for a slot is as before.
- **A crashed training** (§0: "rerun from scratch with the same seed and config, logged in its
  round's doc"): `bash scripts/launch_place_v2.sh rerun --run <run> [--round R]` (or
  `launch_unload_v2.sh`), under the user's GO line `rerun <run> <40-hex commit>` in the round's GO
  file (one line per rerun: the k-th rerun of a run needs k lines; the commit is the one the mode
  was launched at). Only a run with no `final_model.zip` (crashed, or never started because of the
  rule above); nothing is rerun because of its result. The crashed run dir is moved to
  `<run>.crashed<k>`; its earlier log, whenever non-empty (also for a training that died before
  its run dir), to `<run>.crashed<k>.log` (`<run>.before_rerun<k>.log` if it never started), never
  over an existing file; both logged in the round's `reruns.log` and `chain.log`; the launcher prints the line for the round's doc (the user commits it). A rerun
  pilot runs its probes after, as the pilot. A crashed evaluation step reruns alone with the
  runner's `--resume`.
- **What can run beside one v4.3 job.** Any single step above: the tolerance reading, the G sweep,
  a pilot, the seed trainings at `--at-once 1`, the lock reads (one at a time), and the one-shots.
- **What needs v4.3 idle.** Two v4.4 trainings at once: place v2 seeds beside the unload pilot or
  its seeds, or `--at-once 2`.
- **What is free.** Gate readers, the ledger and the `--dry-run` checks run no physics and are not
  jobs.

**Dependency order.**

- Steps 2-3 need only the approval.
- Step 4 needs step 1.
- Steps 5-8 need step 4. The unload and place chains are independent until step 10.
- Step 10 needs step 9 to have locked.
- Steps 12-14 need both locks, or place locked and unload failed (§7). In that case step 12 is
  skipped, step 13 runs, and step 14 runs as an optional descriptive chain only.

**The estimates (est.: tooling, NOT in the pre-registration; `v44-tools5`, 2026-12-19).** They
are planning aids for the steps §9 does not price. They bind nothing and change no budget.

- **The smoke they scale from.** One process, `nice -n 19`, one thread, while a v4.3 cell stage
  ran (load about 5). Throwaway reset seeds 554000-554012. A stand-in policy, not a trained one.
  - place env (speed-matched, for evaluation): built in 0.5 s; a reset 0.15-0.3 s;
  - a place episode: 1.0-1.2 s wall for 5.4 s simulated (trays), 0.4-0.5 s for 2.8-3.1 s (the
    bin), the stand-in policy and the fair script alike. That is about 0.2 s wall per simulated
    second, so an episode run to the 15 s budget takes about 3 s;
  - a speed-matched scripted unload: 0.75-0.95 s wall for 5.7-7.8 s simulated.
- **What else they take from §9.** The presentation (200 a seed "under 0.1": under 1.8 s each)
  and the chain (2-3 h per 1,800, so 4-6 s for unload, presentation and place) are §9's.
- **What each estimate counts.**
  - The bias check: 6 cells × 20 episodes × 2 envs = 240 resets and settles. Under 0.1 a check,
    and under 1 for all ten checks.
  - The drawing (step 4):
    - about 1,250 scripted hand-offs for the scripted place sets;
    - about 940 roll-outs and grid bases for the off-centre sets, plus the skipped attempts;
    - 450 pool roll-outs;
    - each about 3-5 s (unload, then presentation).

    That gives 2.5-4. The unload and chain sets draw episode specifications only.
  - The place lock reads (step 9): 5 × 312 = 1,560 place episodes a seed, 4,680 a round, at
    1-2 s. That gives 1.5-2.5 a round.
  - U1 on the dev set (step 10): 200 × (policy, script) × 3 seeds = 1,200 unloads, and the
    policy's presentations (§9's). That gives 0.5-1, beside §9's replays.
  - U1's one-shot (step 12): 300 × 4 actors = 1,200 unloads, each presented, at 3-5 s. That
    gives 1-2 for `unload_final_v2`, and the same for `unload_stretch_v2`.
  - The place one-shots (step 13): 7 actors (place v2 ×3, the script, the v4.2 place ×3) on 624
    + 624 + 312 episodes. That is about 10,900 place episodes at 1-1.5 s, so 3-5.
- **Not counted.** Trained policies may hold modules to the 15 s budget more often than the
  stand-in, at about 3 s an episode. A busier machine stretches every figure. Read them as the
  order of magnitude, not as a budget.
