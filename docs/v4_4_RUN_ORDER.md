# v4.4 run order, from approval to the chain verdict (tooling notes, NOT pre-registered)

The rule is `docs/v4_4_preregistration.md`. Section numbers (§) below refer to it. This page lists
the steps and the commands that exist for them, run from the approved checkout (`PYTHONPATH=$PWD/src`).

- **GO.** Every GO file is written by the user and never by code. A `GO_V44:<key>` entry means a
  line `<key> <40-hex commit>` in `~/scratch/logs/v44/GO_V44`. The launchers' GO files also need
  a `prereg <commit>` line.
- **Recording.** After each reading, the user records it in the ledger with
  `python -m polypanda.evaluation.v44_ledger record ...`. To see what may run next and which GO it
  waits for, run `python -m polypanda.evaluation.v44_ledger status`.
- **Process-hours.** Figures are from §9. "Not in §9" means §9 gives no figure for that step.

| # | Step (§) | Command | GO | Gate / what is recorded | Process-h |
|---|---|---|---|---|---|
| 0 | Approve the text. Merge the code at the approval commit. Fill and commit the place v2 sheet from §3, B2's configs and the templates (§11). | (the user's) | - | the "Approved by the user" line | - |
| 1 | Bias check (§2) | `probes/replay_bias_check.py --seed 780000 --out B`, then `v44_gates bias`, then `record --kind bias` | `GO_V44:bias` | PASS / recheck on the next 20 / to the user | not in §9 |
| 2 | Presentation-tolerance reading (§8). It must run before round 1's configs are committed. | `scripts/measure_present_tolerance.py --out T` | (the approved text at HEAD) | reported, never gating | about 0.25 |
| 3 | G's sweep (§4 item 1, §15). Then commit G, the env, the PPO config, the sheet and the reading. | `scripts/measure_unload_g.py --out G`; check with `unload_v2_round check --mode pilot` | (the approved text at HEAD) | G, or "the user decides" | 0.5-1 |
| 4 | The pool and the sets (§3, §6). This needs bias PASS. | `make_place_v2_offcentre.py rollouts`/`topups`/`merge`, `make_place_v2_pool.py`, `make_place_v2_offcentre.py set-rollouts`, `draw_v44_sets.py <set>`, commit; `record --kind drawn --ref <commit>` | `GO_V44:draw` | digests committed | not in §9 |
| 5 | Place v2 round 1 pilot (§3) | `bash scripts/launch_place_v2.sh pilot`; then `probes/place_v2_low_z.py <run> --out L`, `probes/pr1_probe_ckpt.py <run> final --n 24 --seed0 782150 --where fail_bin --flipped yes --out F` and `v44_gates wrap`, `v44_gates pilot`, `record --kind pilot` | `v44_place_v2_r1/GO_PLACE_V2_R1: pilot` | items 1-2; a NO-GO ends the round | part of 22-23 |
| 6 | Unload v2 round 1 pilot (§4). This can overlap steps 5 and 7. | `bash scripts/launch_unload_v2.sh pilot`, which trains, then runs `run_unload_v2_pilot_probes.py`; then `record --kind pilot --skill unload_v2 --round 1` | `v44/GO_UNLOAD_V2_R1: pilot` | `unload-pilot` items 1-5 | 6.5-8 |
| 7 | Place v2 seeds | `bash scripts/launch_place_v2.sh seeds` | `GO_PLACE_V2_R1: seeds` | - | rest of 22-23 |
| 8 | Unload v2 seeds. These may train beside place v2. | `bash scripts/launch_unload_v2.sh seeds` | `GO_UNLOAD_V2_R1: seeds` | - | 16.5-21 |
| 9 | Place v2 lock reads (§3). Commit the outputs. | `scripts/v44_lock_reads.py place_v2 --round R`, then the printed `record --kind lock ... --runs runs` | (the seeds' GO) | `place-lock`: LOCK / NO_LOCK; the ledger line keeps each seed's sha256 | not in §9 (5 dev evaluations of 312 a seed, plus 2) |
| 10 | Unload v2 lock reads (§4 (a), (b)). Needs place v2 locked. | `scripts/v44_lock_reads.py unload_v2 --round R --place-reads results/v4/v44/lock_reads/place_v2_r<R>`, then the printed `record` | (the seeds' GO) | `unload-lock`: U1 dev, `check --n 40`, T1/T2 | 11-15 (the replays) |
| 11 | Only after a failed round (§0, §4): the next round | unload: fill and commit `configs/cell_unload_v2_r2{,_ppo,_sheet,_pilot_gate}.yaml` (`unload_v2_later env`/`rows`/`check`), then `launch_unload_v2.sh pilot\|seeds --round 2`; place v2: **no launcher yet** | `v44/GO_UNLOAD_V2_R2: pilot\|seeds` (round 3: `_R3`) | as steps 6, 8 and 10 | 22-28 a round |
| 12 | U1's one-shot (§5), then the stretch set | `scripts/evaluate_unload_final_v44.py eval_sets/unload_final_v2.json --actor run:runs/cell_unload_v2_r<R>_seed<s>@final --seed s --out ...` (×3, plus `--actor script`); `v44_gates unload-oneshot`; `record --kind unload_oneshot`; then the same on `unload_stretch_v2.json` | `GO_V44: oneshots` | U1 (stretch: reported) | not in §9 |
| 13 | Place one-shots (§5) | `scripts/evaluate_place_v44.py eval_sets/place_final_v2.json --one-shot --actor <v2 s \| script \| run:runs/cell_place_r2_seed<s>@final> --out ...`, and the same on `place_offcentre_final_v1`; `v44_gates place-oneshot`; `record --kind place_oneshot`; then `place_stretch_v2` | `GO_V44: oneshots` | PV1, PV2, time (PV3: reported) | not in §9 |
| 14 | The chain (§5) | `scripts/evaluate_chain_v44.py eval_sets/chain_final_v1.json --one-shot --unload <u s> --place <p s> --seed s --out ...` (×3); the scripted chain; the baseline arm (`--place baseline-zo:run:runs/cell_place_r2_seed<s>@final`, ×3); `v44_gates chain`/`baseline`; `record` | `GO_V44: chain` | win / tie / miss per seed; the headline only at 3/3 ≥ tie | about 9-14 (8,400 episodes at §9's rate) |
| 15 | Write-up (§8) | - | - | - | - |

**Overlap with v4.3 under the cap (§9).** No more than two processes may run at once on the
whole machine, and v4.3 counts toward that.

- **Which processes count.** Every v4.4 step above is a single process. Each of them counts as one
  job in `polypanda.training.v44_jobs`. A v4.3 cell shift also counts as one job, its workers
  included.
- **What waits for a slot.** The launchers and `v44_lock_reads.py` refuse to start, or wait, until
  a slot and 3.5 GB plus 3 GB of free memory are available.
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
