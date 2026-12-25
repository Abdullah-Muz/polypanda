# v4.4 code notes, tools 3 (NOT pre-registered)

The pre-registration (`docs/v4_4_preregistration.md` on `v44-candidates`, CANDIDATE at c0a39e8)
is the rule. These notes cover the last run tools on `v44-tools3`: unload v2's round, launcher and
pilot probes, U1's one-shot, and the machine-wide job cap. Nothing here was trained, evaluated on
reserved seeds or drawn: every test runs on stand-ins, throwaway repos or throwaway seeds.

## Files

- `src/polypanda/training/unload_v2_round.py`: the round sheet and its checks.
  - `configs/cell_unload_v2_r1_sheet_TEMPLATE.yaml` is the sheet's template.
  - It checks that B2's two configs keep their recorded sha256. The values match
    `v42-unload-r2`'s files byte for byte (last changed at 02a5ba0):
    - `configs/cell_unload_r3b2.yaml`: `9c5794f5...2473`
    - `configs/cell_unload_ppo_r3b2.yaml`: `3907bf2d...740d`
  - The env must be B2's with exactly section 4's coupled change:
    - `action.grip_high` = G;
    - twist cost 1.5 / 1 deg / cap 3 (reward units, not degrees: §16 M11);
    - success bonus 13;
    - `handoff_z_mode` off.
  - The PPO config must be B2's with the env path changed and nothing else: 4M steps, learning rate
    1e-4 to 0, 4 envs.
  - G must lie on the 0.5 mm grid within [-5, 20] mm, and G's committed sweep reading must give
    verdict `G` with the sheet's `G_mm`. A rehearsal reading is refused.
  - CLI: `prereg -`, `check --repo . --mode pilot|seeds`, `b2 --repo .`.
- `configs/cell_unload_v2_ppo_TEMPLATE.yaml`: B2's PPO config pointing at
  `configs/cell_unload_v2.yaml`. Copy it to `configs/cell_unload_v2_ppo.yaml` unchanged.
- `scripts/launch_unload_v2.sh`: round 1's guarded launcher, `pilot` then `seeds`. It refuses
  without:
  - the GO file `~/scratch/logs/v44/GO_UNLOAD_V2_R1` with a `prereg <commit>` line equal to HEAD,
    and a `pilot <commit>` or `seeds <commit>` line;
  - the approved text at HEAD, unchanged since that commit;
  - G committed in the env and the sheet (the env template's `[[AFTER G ...]]` marker gone);
  - its sweep reading committed;
  - B2's bytes;
  - the ledger's `may` for the step;
  - the cap.
  The seeds also need the pilot's chain done (` PILOT DONE`), its final model, and a GO pilot
  reading in the ledger.

  The pilot's chain trains, then runs `scripts/run_unload_v2_pilot_probes.py`. Every Python child
  gets `PYTHONPATH=<repo>/src`, which fixes the shared-venv gotcha, and the launcher checks that
  `polypanda` imports from the repo. Overrides (`--repo`, `--logs`, `--runs`, `--go`, `--ledger`,
  `--mem-gb`, `--jobs`, ...) work only with `--dry-run`.
- `src/polypanda/training/v44_jobs.py`: the machine's job count for section 9's cap ("at most two
  processes at once ... shared with v4.3").
  - It counts every top-level Python process whose command line matches a job pattern.
  - The defaults cover:
    - `scripts/train.py`;
    - `scripts/evaluate_*.py`;
    - the v4.3 cell shifts (`scripts/run_*cell*.py`);
    - `scripts/measure_*` and `probe_*`;
    - `probes/*.py`;
    - the place v2 and cell makers;
    - `draw_v44_sets.py`.
  - The list is configurable with `--pattern` (repeatable) or the environment variable
    `V44_JOB_PATTERNS`, separated by newlines or `;;`.
  - A process whose ancestor is also a job is not counted again. This covers a `/usr/bin/time`
    wrapper, forked workers and multiprocessing children.

  `scripts/launch_place_v2.sh` now uses it, through `--job-pattern RE` and `--jobs` (`--trainings`
  is kept as an alias). Before this change it counted `pgrep -fc scripts/train.py`, which missed
  evaluations and cell shifts and counted a run twice through its `time` wrapper. If the count
  fails, both launchers refuse.
- `src/polypanda/evaluation/v44_ledger.py` (revision 2):
  - Unload v2 round 1's pilot is no longer preset to "GO (pilot 2, post hoc)", because revision 2
    reads it on its own probes.
  - Its gate is `unload-pilot`.
  - `may_start(st, skill, round, step)` and the CLI `may` tell a launcher whether a pilot or the
    seeds may start.
- `scripts/run_unload_v2_pilot_probes.py`: section 4's pilot probes in one command.
  - Steps:
    1. probe A (100 episodes, 780600-780699);
    2. probe B (30 episodes at TB, 780700-780729);
    3. the two presentation probes (780300-780399 and 780400-780429, rendered judge);
    4. the consistency checks;
    5. `v44_gates unload-pilot` to `reading.json`.
  - The consistency checks:
    - the checkpoint's sha256 is the same before and after;
    - the run's env equals the committed `configs/cell_unload_v2.yaml`;
    - each presentation's re-run unloads equal the probe's rows, episode by episode (the reader's
      own comparison, located by episode and field).

    A changed checkpoint turns any verdict into INCOMPLETE.
  - It refuses without the approved text at HEAD, the GO line `pilot <commit>`, or the ledger's
    leave, and for any run other than `cell_unload_v2_r1_pilot_seed0`.
  - Outputs are written once. `--resume` reruns only the crashed steps, as section 0 allows.
  - It does not record the reading in the ledger. It prints the command, and recording is the
    user's step.
- `scripts/evaluate_unload_final_v44.py`: U1's one-shot on `unload_final_v2`. It runs the chain
  evaluator's unload and section 5's presentation, as `evaluate_unload_v44.py` does on the dev set.
  - On the real set it refuses:
    - a `--n` or a judge other than the rendered one;
    - an output that already exists;
    - a second run (an exclusive marker in `~/scratch/logs/v44/oneshots/` per actor, created
      before any physics);
    - a text that is not the approved one at HEAD;
    - a GO line `oneshots <commit>` that is not HEAD or an ancestor, or a pre-registration changed
      after that commit;
    - a ledger that does not allow `unload_oneshot` (both skills locked, and the first one-shot);
    - a policy that is not `cell_unload_v2_r<locked round>_seed<s>@final` with `--seed s`.
  - A rehearsal set runs freely on its throwaway seed.
  - Its output is what `v44_gates unload-oneshot` reads, as `{"final": ..., "final_script": ...}`
    for each seed.

## Questions for the user (the doc is ambiguous; the clear part is implemented)

1. **Presentation seeds on `unload_final_v2`.** Section 5 presents every successful hand-off.
   Section 6 gives presentation seeds only to `unload_dev_v2`'s episodes, and `v44_sets` draws none
   for the final set.

   The evaluator takes them from the set's own named spawn key `unload_final_v2/noise_present`
   under the set's seed. Every stream comes from such a key, and this one collides with none. The
   seeds are recorded in the output.

   Should the set file carry them instead? That would change `v44_sets` before the draw.
2. **`unload_stretch_v2`.** It is not supported: `ChainRunner` builds the cell's distribution
   (`unload_config(False)`), and the stretch set needs the stretch distribution. The doc runs
   stretch after U1, reported only. It needs a runner option or its own evaluator.
3. **What counts as a process under the cap.** A v4.3 cell shift with `--jobs 3` is counted as one
   job, because its workers are its children.

   If section 9 means OS processes, then 3 workers already exceed the cap of 2, and the launchers
   would refuse while a shift runs. `--jobs` is the dry-run override, and the patterns are
   configurable.
4. **The lock record.** The ledger records a lock, but no v4.4 file names the locked run and its
   checkpoint sha256.

   The one-shot therefore requires the run name of the ledger's locked round and records the
   checkpoint's sha256 in its output. A lock file written at lock time would let it compare the
   sha256 instead.
5. **The default code checkout.** The launcher defaults to `~/projects/polypanda_v44code` on
   `v44-place-v2-code`, the same as the place launcher. The merged v4.4 code branch should be
   decided, or the defaults passed explicitly at GO time. (Settled: `v44-code`, both launchers'
   default since the merge.)
6. **The GO naming the text.** The GO's commit must be HEAD or an ancestor, and for the launcher
   also equal to HEAD's prereg line. In addition, the pre-registration must be unchanged since that
   commit.
7. **Recording the pilot reading.** It is left to the user's `v44_ledger record ...`. An automatic
   record would also be possible.
