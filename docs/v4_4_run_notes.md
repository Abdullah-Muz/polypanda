# v4.4 run notes: how the code applies the approved text (2026-12-20)

These notes go with the approved pre-registration, `docs/v4_4_preregistration.md` at `v44-candidates4` `1106ef6` ("Approved by the user on 2026-12-20"). That text is frozen: these notes do not edit it and are not part of it. Where the two disagree, the approved text wins.

The notes describe how the code on `v44-code5` carries out the final check of 2026-12-20 (`v4_4_final_check_20261220.md`, outside the repository: items S4, S5 and M1-M3), at `f5cba82` and in the follow-up commits after it. Those follow-ups answer the independent review of `f5cba82` (`v4_4_code5_review_20261220.md`, outside the repository: SF1-SF3 and its minors M1-M4, called "the review's" below) and the user's decisions D1 and D2 of 2026-12-20. They change no decision, bar, set or seed. Section numbers (§) are the approved text's. The step-by-step commands are in `docs/v4_4_RUN_ORDER.md`.

## 1. The code

- The code to run is `v44-code5`'s tip: `f5cba82` on `v44-code4` `f7d2772`, the code §11 names, and the review's follow-up commits after it. §11 allows "a later tip the user names".
- `src/polypanda/training/v44_jobs.py`, the job counter §9 and §17 A10 cite, is not changed. It is byte-identical to `v43-train-ready`'s copy (blob `8dd44d2`), and a test checks this.

## 2. Running beside a v4.2 stage (final check S4)

The user's rule is the one v4.3 applies (`scripts/v43_jobcap.sh`, `jobcap_plan`). While `dev_cell_v42.sh`, `final_cell_v42.sh` or a `run_v42_cell.py` job runs:

- at most one v4.3 or v4.4 job runs beside it;
- a job starts only with at least 7 GB available;
- no launcher is left waiting.

§9's cap (two jobs, 3.5 GB each plus 3 GB free) still applies on top of this.

How the code applies the rule:

- `polypanda.training.v44_v42rule` ports `jobcap_plan`, with the same branches. Between two cells, the v4.2 stage keeps one slot.
- `scripts/v44_slot.sh` is the shell wrapper. It plans the start, then runs `v44_jobs.py slot --no-wait`.
  - Exit 75: no slot.
  - Exit 76: a v4.2 stage is running and there is no room beside it. Nothing is started.
  - Run it as `bash scripts/v44_slot.sh`.
  - Its `--ps` and `--avail-mb` options (a stand-in process listing and memory figure) are for tests only (the review's SF3). Outside pytest with `V44_SLOT_TEST=1` the wrapper refuses them and starts nothing. A hand-run step whose wrapper carries them refuses its real set.
  - It evals only the plan's standard output, and only if every line is a `PLAN_*=` assignment, so a Python warning is never run as shell (the review's M2; the launchers do the same).
  - Beside a v4.2 stage, a slot found taken under the lock stops the start at once (exit 76), without a pause before planning again (the review's M1; `v44_v42rule.run` does the same).
- **The launchers** (`launch_place_v2.sh`, `launch_unload_v2.sh`):
  - They refuse a launch when there is no room beside a v4.2 stage, and they refuse `--at-once 2` beside one.
  - The detached part plans each training again when its turn comes. If there is no room, it logs `<run> NOT STARTED` and stops instead of waiting. That training is started later with `rerun` (section 4 below).
- **The runners** (the bias check, both pilot-probe runners, the reported probes, the lock reads, the replay models):
  - Each preflight refuses when there is no room.
  - A step that finds no room stops the runner with exit 76. Finished steps are kept, and the runner is resumed with `--resume`.
- **The two readings** that start themselves under the slot (the tolerance reading and G's sweep) now go through the wrapper.
- With no v4.2 stage running, waiting for a slot works as before.

## 3. Hand-run steps run under the slot (final check S5 e)

These steps run as one job each, as `bash scripts/v44_slot.sh --label <name> -- python scripts/<step>.py ...`:

- the set and pool builds;
- the one-shots;
- the chain.

On a real set, each step refuses unless both the wrapper and the slot holder are among its ancestors. Rehearsals are not affected. The steps are:

- `make_place_v2_offcentre.py` (except `merge`);
- `make_place_v2_pool.py`;
- `make_cell_place_handoffs.py` on a v4.4 stream;
- `draw_v44_sets.py`;
- `evaluate_unload_final_v44.py`;
- `evaluate_place_v44.py --one-shot`;
- `evaluate_chain_v44.py`.

## 4. A crashed training (§0, final check S5 b)

§0 says: "a crashed training run is rerun from scratch with the same seed and config, logged in its round's doc ... Nothing is rerun because of its result." The launchers do this with:

    bash scripts/launch_place_v2.sh rerun --run <run> [--round R]
    bash scripts/launch_unload_v2.sh rerun --run <run> [--round R]

A rerun is refused unless all of these hold:

- the run is one of the round's runs;
- its mode (`pilot` or `seeds`) was launched before;
- HEAD is the commit that mode was launched at, so the config and seed are the same;
- the run has no `final_model.zip`;
- no training and no launch of that skill is running;
- the round's GO file holds the user's line `rerun <run> <commit>`, with the commit equal to the mode's. The k-th rerun of a run needs k such lines. This GO line is the code's own requirement: §0 does not ask for one. The user kept it on 2026-12-20 (D1).

What a rerun does:

- If the crashed run left a directory, it is moved aside to `<run>.crashed<k>`.
- The earlier log is moved aside whenever it is non-empty, even with no run directory, so the traceback of a training that died before `train.py` made its directory is kept (the review's SF1). It goes to `<run>.crashed<k>.log`, or to `<run>.before_rerun<k>.log` for a run that never started. Such a run is logged as "crashed before its run dir" when its last chain event is a `train ended exit` line.
- Nothing is overwritten: both moves use `mv -n`, and the rerun is refused if a target already exists (the review's M3).
- The rerun is logged in the round's `reruns.log` and `chain.log`.
- The launcher prints the line for the round's doc. Committing that line is the user's step.
- A pilot rerun runs its probes afterwards, as the pilot does. A pilot rerun is refused once any seed run or `pilot_probes` exists.

A training the rule in section 2 kept from starting is started the same way. It is not a rerun because of a result.

A crashed evaluation step is rerun alone with its runner's `--resume`.

## 5. Round 1's place sheet (§3, §11; final check S5 a)

`place_v2_round` refuses the sheet unless each value below is exactly §3's (or §9's, for resources).

| Item | Value |
|---|---|
| Pool size and seed | 1,200 hand-offs; builder seed 790000 |
| Pool mix | share 0.5; 150 top-ups, below −2 mm |
| Pool bounds | −7 to +22 mm along the fingers; ±5 mm along the pads |
| Steps | 1M for the pilot and for the seeds |
| Item 1 | `docs/v4_2_place_r2.md section 3` |
| Item 2 | z −4 mm, x 0; 95/100; 782000-782099; deterministic |
| The corner | x −4 / z −3 mm; 50 episodes; 782100-782149; not gating |
| Resources (§9) | 3.5 GB a run; 3 GB free; at most 2 at once |

Two values are checked only against a range:

- **The pad correction.** §2 lets it be fixed after a failed bias check.
- **The start of the off-centre streams.** §3 gives only the range 790000-799999.

## 6. U1's comparator's environment (§4, §16 B1; final check S5 c)

§16 B1 says U1's comparator is "the speed-matched `ScriptedUnloadPolicy` in B2's env for evaluation (`cell_unload_r3b2.yaml`, +20 mm), as on `unload_dev_v2`, `unload_final_v2`, in the scripted chain and in G's sweep".

- **The code at `f7d2772` did not do this.** On the dev, final and stretch sets, and in the scripted chain, it ran the script in `CellUnloadConfig()`'s defaults for evaluation.
- **The difference that acts in evaluation is `action.grip_speed`.** It is unset in the defaults and 0.015 m/s in B2's (v4.2's stillness rule). The other fields that differ are training-only (the curriculum, the hover-turn starts, the centring cap). `grip_high` is +20 mm in both.
- **`v44-code5` follows the text.** `v44_chain.script_unload_config` runs the script in B2's env for evaluation. The stretch set gets the stretch distribution put in.
- **The script's rows record the env** in `actor.unload.script_env`: the config, its sha256 and `grip_high`.
- **Two readers check the record.** `read_unload_lock` (on `dev_script`) and `read_unload_oneshot` (on `final_script`) give INCOMPLETE (§0) without B2's env.
- **The chain readers check it too** (the review's SF2). `read_chain` and `read_baseline` need the scripted chain's rows to be the scripted arm (`actor.arm` "scripted") with its unload in B2's env, +20 mm, in the cell's distribution (`envs.unload`, as the chain evaluator records it). Without that the reading is INCOMPLETE. At `f5cba82` they did not check it.
- **The user accepted this change of the comparator's environment on 2026-12-20.**
- **Disclosed: v4.2 ran its comparator in the defaults.** v4.2's own committed script rows were made in the defaults (`scripts/evaluate_v42_dev_scripts.py`, `scripts/evaluate_unload_v42.py --script`). v4.2 found the stillness rule inert for the script:
  - 0 refusals in 600 training-stream episodes;
  - on `unload_dev_v1`, the script under round 2's env reproduced its committed rows exactly (200/200);
  - the source is `docs/v4_2_unload_r2.md` §2.2, and `results/v4/v42_unload_r2/dev_seed*.json`, where `script_rerun_rows_differ` is 0.

  v4.4's sets have not been run both ways.

## 7. The regrep before the drawing (§11, §17 A7; final check S5 d)

- **Recording the readings.** The user's readings of the regrep's hits are recorded on its listing with `scripts/v44_seed_regrep.py --record <listing> --readings <file> --out <file>`.
- **The drawing's ledger line.** `v44_ledger record --kind drawn --ref <commit>` needs `--regrep <that file>`. It refuses when:
  - a hit is unread;
  - a hit was read as a use;
  - the listing's drawing commit is neither `--ref` nor an ancestor of it.
- **What the line records.** It keeps the file's path and sha256.
- **A hit read as a use.** §17 A7 says such a hit stops the drawing "until the user decides". The user's D2 (2026-12-20): the drawing is refused until the user records a dated decision. It is recorded in the ledger, before the drawing, with:

      python -m polypanda.evaluation.v44_ledger record --kind regrep-decision --hit <id> \
          --decision "<the user's text>" --date YYYY-MM-DD --regrep <the read listing>

  - The hit must be one of the listing's hits read as a use. The date must be a real date, not after today, and the decision one non-empty line. One decision per hit, and none after the drawing. Anything else is refused.
  - `record --kind drawn` then accepts a hit read as a use only if that hit has a recorded decision. Its line cites each decision (hit, date, text).
  - The code reads no meaning into the text: the decision is the user's.
- **The commits in between** (the review's M4). The drawing's line also records how many commits lie between the regrep's drawing commit and `--ref`, and `record` prints them.

## 8. Two readings of the text, as the code applies them (final check M1, M2)

- **§0, B7.** "else round 1's" makes round 1's configs the floor. After a NO-GO round 1, round 2 still builds on round 1's configs.
- **§6, unload round 3.** The layout of 780730-780999 listed in §6 is the one its pilot gate's template proposes. The committed gate fixes the layout, and `v44_gates` accepts any layout inside 780730-780999.

## 9. The v4.2 cell lock `27b1b08` (final check M3)

`v44-code5` does not contain the lock. The final check found this harmless for v4.4's binding runs:

- the lock leaves `TestCellController.present` and `configs/cell_locks.yaml` untouched;
- the chain runs its place in `CellPlaceEnv` directly;
- every `v4_2_cell.md` section v4.4 cites keeps its number.

No v4.4 seed, set, comparator byte or code path is affected.

## 10. The pad correction after bias check 0 (§2; 2026-12-22)

§2: "`moved_handoff` leaves the module about +0.8 mm along x from where it is put; from v4.4 it puts it at u − 0.8 mm, R2's method ... if it fails: ... the correction is fixed and rechecked on the next unused 20 (tooling, not a round)".

- **Check 0 failed** (780000-780019, recorded FAIL_FIX_AND_RECHECK). x's p10 was −0.76 mm in every cell and both envs. Medians were −0.03 to −0.05 mm and p90 +0.11 to +0.13 mm. z passed.
- **The cause is the tooling, not the spread of the settle.**
  - The reset's settle brings the module along x to where the grasp weld holds it.
  - The pool records the module's place at the end of its presentation (`rel_pos`) and the weld as the unload engaged it.
  - In the 497 usual hand-offs (presented +90°) the weld holds the module +0.87 mm from `rel_pos` (median; p10-p90 +0.72 to +0.94). In the 103 flipped ones (rib at π, presented −90°) it holds it +0.08 mm away (−0.01 to +0.14).
  - The −0.8 mm constant fits the first group. Check 0's three flipped episodes realized −0.76 to −0.86 mm from u, and its 17 others −0.17 to +0.20 mm.
- **The fix: the correction "weld".** The module is put at u less its own module-to-weld gap, so the weld, and the settled module, is at the base's belief plus u.
  - No value is fitted to check 0 or to anything else.
  - Every user of `moved_handoff` takes it: the bias check from check 1, the grid quarter, the top-ups, the replays and the pilot's low-z probe.
  - Check 0 stays as recorded, with −0.8 mm (`v44_gates.BIAS_PAD_CORRECTIONS`).
  - No bar, seed, set, cell or tolerance changes. Check 1 runs on 780020-780039 and must pass on its own.
- **Not chosen: a recentred constant.** The maximin constant on check 0's data, −0.63 mm, would likely pass. It would put the usual hand-offs about +0.17 mm and the flipped ones about −0.60 mm from u, which passes a bimodal error through the bounds instead of removing it.
- **Where this departs from the text's words.** "u − 0.8 mm, R2's method" was the correction section 2 lets be fixed. It is now per hand-off, with a typical value of −0.87 mm and −0.08 mm for the flipped ones.

## 10b. If a one-shot crashes (2026-12-22, before any one-shot)

Written before any final set was drawn or run. It covers `unload_final_v2`, `unload_stretch_v2`, `place_final_v2`, `place_offcentre_final_v1`, `place_stretch_v2` and `chain_final_v1`. **The user decided on 2026-12-22 that a crashed final test may be rerun once,** with the same command at the same commit, as long as nobody has seen its partial results. The remaining steps were adopted under the user's standing approval of Claude's recommendations.

It rests on these sentences of §0: "a crashed training run is rerun from scratch with the same seed and config, logged in its round's doc; a crashed evaluation job only is rerun alone. Nothing is rerun because of its result."

**The procedure.** A crash is a job that ended without its whole output file. `<k>` counts the crashes of that set, actor and seed.

1. **Nobody reads the partial results:** not the `.part`, a cut-off output file or the episode lines in the log. The last episode reached and the error come from these two commands, which show no result:

       grep -oE '^[0-9]+ ' <log> | tail -1
       sed -n '/^Traceback/,$p' <log>

2. **Everything is kept, renamed with `mv -n`:**
   - the run-once marker, to `<marker>.crashed<k>`;
   - the `.part`, to `<out>.part.crashed<k>`;
   - the log, to `<log>.crashed<k>`;
   - a cut-off output file, if there is one, to `<out>.crashed<k>`.
3. **The crash is logged in these notes before the rerun:** the set, actor and seed, the time, the commit, the cause and the last episode reached.
4. **The same command is rerun alone, once, at the same commit.** With the marker renamed, the tool takes a new one. If the rerun crashes too, nothing more is run until the user decides.
5. **If the code must be fixed first, nothing is rerun until the user decides.**
6. **A stretch set runs only after the same actor's final set has finished,** with its whole output written. The tools check only that the final set's marker exists, so this is checked by hand.

**What §0 does not settle.** These points are this procedure's, not the pre-registration's:

- **That a crash does not use up the one shot.** §0 also says "final sets run once". It names no exception for final sets in its rule on crashed evaluation jobs, and does not say outright that the rule covers them. The user settled this reading on 2026-12-22 (above): one rerun.
- **Not reading partial results, keeping the files, and logging the crash.** §0 asks for a log entry only for trainings. These steps add to it and loosen nothing.
- **The same commit.** §0 asks for "the same seed and config" for trainings and says nothing about evaluations.
- **Finishing the final set first.** §5 gives the order, "`unload_final_v2` (then `unload_stretch_v2`)", but does not mention crashes.

**Check 1 passed** (780020-780039, recorded PASS in the ledger). Nothing was drawn before it. *(Added 2026-12-25.)*

**Open, for the user if it happens:**

- **A rerun after a code fix.** §0 says nothing about it.
- **A run that a person stopped, or whose partial results someone saw.** The rerun could then depend on the result, which §0 forbids.

## 11. The presentation-tolerance reading and G's sweep (§4 item 1, §8, §15; 2026-12-22)

Both ran before round 1's configs were committed, whole, at `74f4a81`. They use no `moved_handoff`, so the pad correction (section 10) does not enter them.

- **The tolerance reading** (`results/v4/v44/present_tolerance.json`; diagnostic, never gating): 60 of 60 scripted unloads succeeded and were presented. Presented without failure:

  | Shift | OK |
  |---|---|
  | none | 60/60 |
  | z −4 / −2 mm | 60/60 / 60/60 |
  | z +1 / +2 / +3 / +4 / +6 mm | 60/60 / 53/60 / 10/60 / 0/60 / 0/60 |
  | x −4 / −2 / +2 / +4 mm | 60/60 / 60/60 / 60/60 / 60/60 |
  | twist −4 / −2 / +2 / +4° | 1/60 / 60/60 / 60/60 / 60/60 |

- **G's sweep** (`results/v4/v44/unload_g_sweep.json`): verdict `G`. 22 candidates from +20 mm down.
  - g\* is +0.5 mm (100/100 at realized z ≤ 0 mm, 0 failed unloads).
  - At g\* the grip closed at a median of −1.15 mm, −1.5 mm rounded down to the 0.5 mm grid.
  - **G = −1.5 mm**, set by the close median at g*.
- **A first start crashed.** Both tools were first started at 14:52 and stopped at their first partial save, because `results/v4/v44/` did not exist. Nothing was written or read. The folder was made and both were rerun unchanged, on the same seeds at the same commit. The tools are fixed on `v44-firstrun`.

## 12. Before the draw: unload round 1's configs, and the hand-off streams' sizes (§4, §6; 2026-12-22)

- **Unload v2 round 1's configs** are committed with G = −1.5 mm (section 11). `unload_v2_round check --mode pilot` passes.
- **The scripted place sets' hand-off streams.** §6 gives each set its own new stream but not its length. They hold 300 hand-offs for `place_dev_v2`, 600 for `place_final_v2` and 300 for `place_stretch_v2`, as v4.2's sets had (decided by the user on 2026-12-22). Each episode draws one from its set's stream, so hand-offs repeat. Fixed here, before anything is drawn.
- **The off-centre grids' streams** hold 78 (dev) and 156 (final), one a grid episode in order (§6). If the builder skips an attempt, the stream is continued from the next index until the grid is full, and the skipped attempts are stated.
- **`v44-testiso`** (`f58375a`, tests only) and **`v44-firstrun`** (`f793bf3`: output folders made before the first save, the chain's run-once marker, the renderer check before a marker) are merged before the draw. No computed value changes. The full suite on the trial merge of v44-testiso and v44-firstrun: 1955 passed, 9 skipped, 0 failed (2026-12-22; run file by file).

## 13. The seed regrep and the draw (§3, §6, §11, §17 A7; 2026-12-22)

- **The regrep** ran at the drawing commit `7246809` with `--include-shifts`: 139 refs, 3,987 files. 49 distinct hits lie outside v4.4's own files; Claude, on the user's behalf (approved by the user on 2026-12-22), read none as a use and the rest as step counts in v4.2 training logs and package sizes in `uv.lock`. The listing and the readings are `results/v4/v44/seed_regrep.json` and `seed_regrep_read.json`.
- **Place v2's pool:** 1,200 hand-offs, digest `1267992cf438`, belief z −6.97 to 16.93 mm. Roll-outs kept / attempts: round 2's seeds 0, 1, 2 90/94, 90/123, 90/124; pilots 1 and 2 90/93, 90/91. Top-ups: 150 kept, 0 skipped, all with the "weld" correction (section 10).
- **The grid** lies inside the pool's belief range: x −5.73 to 5.05 mm, z −6.97 to 16.93 mm.
- **The sets:**

  | Set | Episodes | Digest | Belief x outside the v4.2 clip |
  |---|---|---|---|
  | `unload_dev_v2` | 200 | `8381ddcf41ab` | |
  | `unload_final_v2` | 300 | `9a332fe71154` | |
  | `unload_stretch_v2` | 300 | `cb89e5451708` | |
  | `place_dev_v2` | 312 | `ac72a79daa15` | 0 |
  | `place_final_v2` | 624 | `3745ff025d1e` | 0 |
  | `place_stretch_v2` | 312 | `db9ebe824096` | 0 |
  | `place_offcentre_dev_v1` | 312 | `0d3435878d4c` | 280 |
  | `place_offcentre_final_v1` | 624 | `7b700e51f4da` | 553 |
  | `chain_final_v1` | 1,200 | `ff2bd4b70e38` | |

- **Off-centre roll-outs** kept / attempts: dev 234/237, final 468/473; captured under §5's rule 46/234 and 86/468 (reported, not a filter). Testers TA / TB / TC: dev 79/77/78, final 150/145/173.
- **Skipped** in the scripted streams: one attempt (index 108) of `place_final_v2`'s 600, so its stream holds 599 hand-offs, not the 600 of section 12; none in the others. Left as drawn.
- **Interrupted once.** At 19:53-20:20 the machine ran out of memory (a runaway helper process, unrelated to v4.4). Eighteen steps were finished and kept; the remaining six ran afterwards, unchanged. No step was run twice to its end.

## 14. Place v2 round 1's pilot: NO-GO (§0, §3, §8; read 2026-12-23)

`cell_place_v2_r1_pilot_seed0`, 1M steps at `c7a5df8`. The reading and its inputs are in `results/v4/v44/place_v2_r1_pilot/`. No seed of round 1 trains; the round counts as one of the three.

| Bar | Needed | Read |
|---|---|---|
| Trays at some validation by 500k | at most 1 failure of 41 | best 7 (450k) |
| Trays at every validation from 600k | at most 1 of 41 | 6, 3, 3, 5, 1, 1, 1, 1, 2 |
| Bin at every validation from 600k | at least 14 of 19 | 12 at each |
| Flipped bin, final checkpoint | 23/24 | 0/24 |
| Low z, final checkpoint | 95/100 | 91/100 |

- **The bin.** With the module held half a turn round, the policy carries it away from the bin and never lets go: the waiting cost is paid only over the bin, so leaving stops it. Seen in replays of the validation episodes at 750k and 1M. The scripted place puts all 7 of the validation's failed flipped modules in the bin.
- **Low z.** Of the 9 failures, 6 are at the bin (not released) and 3 on trays (one not released, one damage, one neighbour knocked).
- **The trays** were learned late. The flipped bin episodes probably slowed them: a hypothesis, stated with the evidence against it in `docs/v4_4_amendment_1.md`.
- **Round 2's change** is the bin's waiting cost, not the pre-named e2, under that amendment (approved by the user on 2026-12-24).

## 15. Place v2 round 2's pilot: NO-GO, and not a near miss (§0, §3, amendments 1 and 2; read 2026-12-24)

`cell_place_v2_r2_pilot_seed0`, 1M steps at `1a79425`. The reading and its inputs are in `results/v4/v44/place_v2_r2_pilot/`. No seed of round 2 trains; the round counts as the second of the three.

| Bar | Needed | Read |
|---|---|---|
| Trays at some validation by 500k | at most 1 failure of 41 | best 17 (500k) |
| Trays at every validation from 600k | at most 1 of 41 | 10, 2, 5, 5, 2, 1, 1, 1, 4 |
| Bin at every validation from 600k | at least 14 of 19 | 17 or more at each |
| Flipped bin, final checkpoint | 23/24 | 24/24 |
| Low z, final checkpoint | 95/100 | 86/100 |

- **The bin's change worked.** No bin failure at any validation from 300k to 500k, and at most 2 of 19 after that.
- **The trays were learned later than in round 1** up to 600k, and slipped from 1 failure to 4 at 1M (3 of that validation's 5 failures are damage).
- **Low z.** Of the 14 failures, 8 are damage, 5 not released and 1 a neighbour knocked. 12 are on trays and 2 at the bin.
- **Amendment 1's two predictions both missed.** At 500k: 4,707 tray episodes (at least 5,000 predicted) and a y scale of 100.8 mm (below 60 predicted). Its hypothesis about the trays was therefore not tested as set out. By 1M the pilot had seen 11,534 tray episodes, against round 1's 7,647.
- **Not a near miss** under amendment 2. Conditions 1 and 2 hold. Condition 3 fails (86, needs 93), condition 4 fails (10 at one validation and 31 in all; at most 3 and 14), and condition 5 fails (4 at 1M). The standing rules therefore apply to any round 3. Whether one runs is not decided here.

## 16. Place v2 stops after two rounds, and why round 2 missed (§0, §7; 2026-12-24)

**Decided by the user on 2026-12-24, after round 2's reading and the analysis below.** Place v2 is reported as a miss after two NO-GO pilots. Its third round is not used.

- §0 allows at most three rounds and has no procedure for stopping early, so the decision is recorded here. The ledger has no entry for it and still lists round 3 as open.
- **The unload** is not trained in v4.4 and stays scripted. It could not lock without a locked place v2 (§4).
- **The chain:** no learned chain runs, and the primary endpoint is reported as a miss (§5, §7).
- **Why not round 3.** The standing rules drop the bin's change, so round 1's bin failure would probably return. The pre-named e2 only blocks releases, and in the late damage failures that were replayed the module had not been released. Keeping the bin's change and adding another would need a third amendment, written after a second miss. Its chance of passing was judged at about 10%.

### Why the trays were missed

From the two pilots' and v4.2's logs and checkpoints, and replays of round 2's own validation and low-z episodes. Nothing was trained, and no dev, final, stretch or chain set was opened. Confidences are judgement.

| Finding | Standing |
|---|---|
| The policy corrected sideways errors weakly. Its x/y inputs are divided by their running spread, which reached 75/110 mm at 400k (round 1: 16/149; v4.2's fastest round 2 seed: 12/13) | Spread measured; that it slowed the trays is inferred (about 75%) |
| Seed luck covers the gap to round 1: 550k against 450k to stay at 10 or fewer tray failures. v4.2's three round 2 seeds took 300k, 500k and 500k | About 70% |
| Most late damage is the held module pressed on the wall tops: 9 of the 11 cases replayed | Measured; its link to the first finding is inferred (about 65%) |
| Trays going from 1 failure to 4 at 1M | Consistent with noise (4/41: 95% range 3-23%) |
| Low z: the same 100 episodes with other sensor noise gave 92, against the gate's 86 | Both miss 95. The gate's reading stands |

- **Against the first finding:** multiplying the 400k policy's position error by 6 rescued 1 of 13 failures, and a policy that wanders also widens its own scale.
- **Amendment 1's y prediction was badly set.** It watched y only, and even a 10 mm spread from 250k on would have read about 80 mm at 500k, against the 60 predicted.
- **A possible side effect of the bin's change:** in the low-z probe the median bin episode took 125 steps, against 49 in round 1 (other episodes). The cause is not shown.
- **The tray bar was a weak test.** 1 failure of 41 fits a true rate from 0.1% to 12.9%, and nine validations in a row at 1 or fewer needs a rate near 0.5%. This is a lesson for the next plan, not a reason to change this result.

### For a later version

Under its own pre-registration: the bin's change kept, a fixed scale on the x/y position inputs, longer training, several seeds, and a gate sized for the failure rate it has to detect.

## 17. The reported place probes, both rounds (§3, §8; run 2026-12-25)

**Reported, not gating. They change nothing in sections 14 to 16.** Run by `scripts/run_place_v2_reported_probes.py` at `d2991a5`, once a round, after both rounds had been read as NO-GO and the place stopped. The checkpoints were unchanged by the runs. Results: `results/v4/v44/place_v2_r1_pilot_reported/` and `place_v2_r2_pilot_reported/`. Each round has its own episodes.

| Probe | Round 1 | Round 2 |
|---|---|---|
| 100 fresh hand-offs | 97 of 100 | 90 of 100 |
| Corner, x -4 and z -3 mm | 42 of 50 | 44 of 50 |
| Flipped bin episodes, stochastic | 0 of 24 | 24 of 24 |
| The same bin seeds, not flipped | 24 of 24 | 23 of 24 |
| The locked v4.2 place with the z input clamp, on the low-z gate's episodes: seed 0 | 64 of 100 | 67 of 100 |
| seed 1 | 88 of 100 | 85 of 100 |
| seed 2 | 95 of 100 | 96 of 100 |

- **Round 2's change fixed the flipped bin** with sampled actions too. Round 1 never placed one.
- **Round 2 was no better overall.** Its fresh failures are mostly at the rework tray (7 of 23 there).
- **One v4.2 seed handles the low hold as well as the gate asks, untrained for it.** On the same episodes the pilots scored 91 and 86 of 100. The other two v4.2 seeds fall short, and seed 0 fails nearly all the bin episodes, so this is not a passing place.
