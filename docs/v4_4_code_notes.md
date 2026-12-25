# v4.4 code notes: place v2 plumbing

**This is plumbing, not a pre-registration.** Nothing here is pre-registered, approved, run or measured. It is code that every version of the v4.4 plan (`docs/v4_x_learned_unload_proposal.md`, approved direction 2026-12-12; the draft pre-registration `docs/v4_4_preregistration_DRAFT.md`, under revision, both on `v44-candidates`) needs. **Every switch defaults to v4.2's behaviour exactly.** The numbers come from the caller (a CLI flag or a config value), never from this code. v4.2's own tests for these modules pass unchanged (`tests/test_place_gap_replay.py`, `tests/test_place_clamp.py`, `tests/test_grip_beliefs.py`, `tests/test_cell_actors.py`, `tests/test_cell_place.py`).

Branch `v44-place-v2-code`, from `v42-integration` at d8505b0. All the v4.4 code is now merged in
`v44-code` (`v44-tools5`, which contains this branch and tools 2-4, with `v44-review-fixes`
merged, and the final review's M8 and M12); the run order is `docs/v4_4_RUN_ORDER.md` there.

## Switches and their defaults

| Switch | Where | Default (v4.2) | What it does |
|---|---|---|---|
| `pad_correction_mm` / `--pad-correction-mm` | `probes/place_gap_replay.py`: `moved_handoff`, `run` | `0.0` | The module and its weld are put at u + c along x (the pads), so that after the reset's settle the module sits at about u. Model I's belief stays the intended place (the set's belief plus u, y 0), not the put place. Model C is I's, clipped. Recorded in the run file only when not 0. |
| `clamp_ranges` / `--clamp-axes`, `--clamp-pool` | `probes/place_gap_replay.py`: `clamped`, `clamp_ranges`, `moved_handoff` (model C), `run` | `x` and `CLAMP_POOL`, i.e. `{0: CLAMP_X}` (section 13) | The replay's model C clips the belief on x, z, both, or neither (`none`), each axis to that pool's min/max. Recorded in the run file only when not the default. |
| `PolicyPlace(..., clamp=PlaceClamp(...))` | `src/polypanda/control/cell_actors.py` | `PlaceClamp(x=True, z=False, pool=None)`: x clipped, z off, the place's own training pool (v4.2's section 14 clamp) | The learned place's hand-over clips the cell's belief per axis: x and/or z, each to its own min/max over the pool, or off on both (unclamped). `PlaceClamp.parse("x" \| "z" \| "xz" \| "none", pool)` builds one from a config or CLI value. Inside the range the belief itself is handed over, as before. |
| `place_clamp_range(pool, axis=0)` | same | `axis=0` (x) | The range along z (`axis=2`) from the same pool. |
| `scripts/make_place_v2_pool.py --share --n --seed --scripted --offcentre --out` | new | no defaults: every number is the caller's | Mixes off-centre hand-offs with scripted ones at the share. The off-centre count is floor(share × n + 0.5): halves round up, not Python's round-half-to-even (0.5 × 601 gives 301). Refuses v4.2's pool file names (`cell_place_handoffs_{train_v1,train_v2,dev_v1,final_v1,stretch_v1}.json`), an existing output, an output that is an input, and the same input twice (by path or by bytes). Refuses a seed in any range the draft reserves, except its pool streams (790000-799999). Records each input's path, kind and sha256, the share, the seed, the hand-offs' digest, and each hand-off's source. |
| `probes/replay_bias_check.py --seed --n --cells --envs --pad-correction-mm --median-tol-mm --spread-tol-mm --env-config --out` | new, read only | correction `0.0`; the draft's (7c9c485) six cells, x −5, 0, +5 (z 0), z −4 (x 0) and x ±5 with z −4; 20 episodes per cell; tolerances 0.3 and 0.75 mm; both envs; `--seed` has no default | Resets only (no place is run), belief model E. Per env and cell it reports the realized offset (truth minus belief) and the residual (realized minus u), median and p10-p90. The verdict is given per cell and axis: the residual's median within ±0.3 mm and its p10 and p90 within ±0.75 mm. The envs are `place` (the round-2 training env, for evaluation) and `script` (the script's replay env: defaults with fast_scripts, but on the training pool). Episode i is drawn by default_rng([seed, i, 1]) and reset with seed + i, which are separate streams. It refuses every seed range the draft reserves except the bias check's own, 780000-780199. |
| `polypanda.evaluation.v44_seeds` | new | none | The reserved ranges (draft §6, at 7c9c485, plus earlier releases' ranges it names; "N+" is read as N to N+9999), and `check_seeds(seeds, own=...)`. |
| replay `run`: `--clamp-axes` / `--clamp-pool` | `probes/place_gap_replay.py` | — | A non-default clamp option is refused (not silently ignored) unless the run is the learned place under model C. |
| `PlaceClamp(..., zo=True)`, `PlaceClamp.parse("x+zo" \| "zo")` | `src/polypanda/control/cell_actors.py` | `zo=False` | **Zo**, the input-only z clamp (the user's design (ii), 2026-12-12). `PolicyPlace.begin` sets the live env's `obs_z_range` to the min/max of z over the clamp's pool (default: the place's training pool). The belief handed to the env keeps its z, and that belief is what the release interlock reads. x keeps v4.2's clip on the handed belief. `z` and `zo` together are refused, because `z` clips the handed belief and so reaches the interlock (the probe's Zc). Refused: an env without `obs_z_range`, or one already clipping to another range. |
| `CellPlaceConfig.obs_z_clamp_pool` | `src/polypanda/environments/cell_place.py` | `None` (off) | A pool path. The env's observation clips the belief's z to that pool's z range (`place_clamp_range(pool, 2)`, read when the env is built). It applies in training and in evaluation (`for_evaluation` keeps it), so a run trained with it is observed the same way in the cell. Only the observation uses the clipped belief (`observed_belief()`: `believed_part(seen)` and the in-hand slice). `release_allowed`, the aim and the judgement read `belief_hand` unclipped. Off, `observed_belief()` returns `belief_hand` itself. |
| `make_slot("place", "baseline-zo:run:<path>[@final]")`, `ZoBaselinePlace` | `src/polypanda/control/cell_actors.py`; `scripts/run_test_cell.py --place` | — | The **(iii) baseline arm**: the locked v4.2 place, not retrained, with Zo on its own training pool's z range (−2.199 to −0.283 mm, the probe's range). x is clipped as in v4.2. `learned = False`; `is_learned` and `actor_label` never call it learned. `evaluation/test_cell.skill_record` records it with `learned: false`, a baseline label and `policy_run` / `policy_locked_seed`, never with `run`, so no lock or learned-slot check counts it. `lock_problems` refuses it if its checkpoint is not a lock. `env_config` refuses a run that is not a locked place (`locked_place_seed`, configs/cell_locks.yaml) or that was trained with `obs_z_clamp_pool`. Other slots refuse the prefix. |

## What is not here

- The value of the correction (the draft says −0.8 mm), the pool's share, its size and its seeds are the pre-registration's to fix, not this code's. The clamp's design is the user's (2026-12-12, design (ii)): x as v4.2's, z input-only (Zo), trained in.
- No new belief model (C2, the recorded `grip_belief_mm`) is added to the replay. The clamp it would use is here (`clamp_ranges("xz", pool)`, `PlaceClamp.parse("xz", pool)`).
- `make_slot("place", "run:...")` still builds v4.2's actor. A per-axis clamp in the cell is set by handing `make_slot` a `PolicyPlace(spec, clamp=...)`. The only cell CLI form is the (iii) arm's `--place baseline-zo:run:...`. A place v2 run carries its Zo in its own env config, so it needs no flag.
- No v4.4 chain evaluator exists yet. The (iii) arm is the actor spec, its skill record and `actor_label`, ready for that evaluator. `configs/v42_cells.yaml` and `run_v42_cell.py` are unchanged; their candidates must start with `run:`, so the arm cannot enter a v4.2 learned slot.
- **Zo is a no-op on the training episodes.** Its range is the training pool's own belief-z min/max, and every training belief comes from that pool. Training with the switch on therefore changes no training observation (tested). It acts only on beliefs outside the pool, in evaluation and in the cell. Training with it on fixes the policy's input definition in the run's env config.
- The probe was run only as 2-episode smoke tests (seed 613579, outside every reserved range). Its numbers are not a reading.

## Place v2 round 1: templates and the guarded launcher

Templates, not configs: nothing here may run until the pre-registration is approved. From the draft's section 3 (7c9c485).

| File | What |
|---|---|
| `configs/cell_place_v2_TEMPLATE.yaml` | `cell_place_r2.yaml` with one coupled change (tested): the pool `data/handoff/cell_place_v2_handoffs_train_v1.json`, and the Zo input clamp on that same pool (`obs_z_clamp_pool`) |
| `configs/cell_place_v2_ppo_TEMPLATE.yaml` | `cell_place_ppo_r2.yaml` with the env path only (tested) |
| `configs/cell_place_v2_ppo_pilot_TEMPLATE.yaml` | `cell_place_ppo_r2_pilot.yaml` with the env path; its length a `[[TO DECIDE]]` (the draft says 1M, round 2's pilot config is 700k) |
| `configs/cell_place_v2_r1_TEMPLATE.yaml` | the round sheet: runs, seeds, steps, the pool (digest, size, seed, share, ranges, top-ups, the −0.8 mm correction), C2 (`clamp_axes: x+zo`, the user's decision; `zo_z_range_mm` an `AFTER POOL` placeholder until the pool exists), the pilot's gate; every value R1/R2 or the user decide is a placeholder |
| `polypanda.training.place_v2_round` (C2) | refuses `clamp_axes` other than `x+zo`; `repo_problems` refuses an env config whose `obs_z_clamp_pool` is not the pool, and a pool whose belief-z min/max (mm, 3 decimals) is not the sheet's `zo_z_range_mm` |
| `polypanda.training.place_v2_round` | loads the round sheet (refused while a placeholder is left or a value disagrees with section 3), checks the pre-registration's text and the round's configs and pool |
| `scripts/launch_place_v2.sh pilot\|seeds [--dry-run]` | the launcher (header: every check) |

- **Placeholders refuse to load.** `polypanda.config.load_yaml` now refuses any value (or key) that is `"[[...]]"` or starts with `AFTER READINGS`, `AFTER POOL`, `TO DECIDE` or `FOR THE USER`. No earlier config has one (tested), so every v4.2 config loads as before.
- **When approved:** each template is copied to its name without `_TEMPLATE` (`configs/cell_place_v2{,_ppo,_ppo_pilot,_r1}.yaml`), filled and committed with the pool, before the pilot.
- **The launcher refuses** without the user's `~/scratch/logs/v44_place_v2_r1/GO_PLACE_V2_R1` (`prereg <sha>`, `pilot <sha>`, `seeds <sha>`), unless `docs/v4_4_preregistration.md` is at HEAD, last changed at the marker's `prereg` commit, approved on its first line, with no DRAFT banner or marker and no DRAFT file beside it. It also refuses a HEAD other than the marker's, a dirty tree, a template still in place of a config, a pool not matching its digest, an existing run dir or log, more than two trainings on the machine, and less than 3.5 GB a run (the top of v4.2's measured 2.8-3.5 GB) plus 3 GB available. Seeds wait for the pilot's launch and done line. `--dry-run` prints every check and the exact `scripts/train.py` commands, and writes nothing.
- **Not wired:** the pilot's gate probes (z −4 mm at 782000-782099, the corner, the flipped bin) and the seeds' dev reads. The launcher trains only.


## The orchestration: gate readers and the round counter (reads only)

Branch `v44-orch-work` (from `199393b`). Read from the CANDIDATE at `v44-candidates` `7a55ac1` (the user's decisions of 2026-12-18). Nothing here trains, evaluates, draws, launches or writes a GO file.

| Module | What |
|---|---|
| `polypanda.evaluation.v44_gates` | One reader per gate, each applying the pre-registration's rule as written (docstrings cite the section): `bias` (section 2: the six cells, both envs, -0.8 mm, 0.3 / 0.75 mm, first check 780000-780019 then the next unused 20, at most 9 rechecks, then to the user), `pilot` (section 3: trays at most 1 failure at some validation at or before 500k and at every one from 600k; bin at most 5 failures from 600k; flipped bin at least 23/24 on 782150-782173; low z at least 95/100 on 782000-782099 under model I and C2), `place-lock` and `place-oneshot` (section 3: the dev bars by set; PV1, PV2, the time bar, PV3), `unload-lock` (section 4 (a) and (b): U1 on dev; the C2 replay's T1 / T2, `place_gap_replay.judge_seed`'s arithmetic, tested equal; `check --n 40`), `unload-oneshot` (U1), `chain` (section 5: at most 15 failures in 1,200, the win, win / tie / miss per seed, no pooled verdict, the headline only if all three at least tie), `baseline` (reported, no verdict). `wrap` records a probe's bare rows with the parameters it ran with. Paired times and their bootstrap are section 0's (a fresh `default_rng(20261204)`, equal to `place_v42_report.py`'s). An input with other episodes, another set, a missing seed or other probe parameters is refused (INCOMPLETE / REFUSED), never read as a miss. |
| `polypanda.evaluation.v44_ledger` | The round counter: `~/scratch/logs/v44/ledger.jsonl`, one line per reading or milestone, each refused if the rules forbid it at that point (bias check before anything that uses `moved_handoff`; sets and pool drawn before a pilot; one pilot per round; a NO-GO pilot ends its round; at most 3 rounds; unload v2 cannot lock before place v2; its round 3 only after place v2 locks; section 5's one-shot order; section 7's stops). `status` says what may run next and which GO it waits for (`v44_place_v2_r1/GO_PLACE_V2_R1` for place v2 round 1, the launcher's; otherwise `v44/GO_<SKILL>_R<r>:pilot\|seeds`, `v44/GO_V44:bias\|draw\|oneshots\|chain`). It never writes a GO. |

Not here (they run physics, so they are not reading code): the v4.4 set drawing, the pool's roll-outs and top-ups, the pilot's low-z probe, the place and unload evaluators on the v2 sets, the C2 replay, the chain evaluator, an unload v2 launcher, and rounds 2 and 3 of `launch_place_v2.sh` (round 1 only).


## The pool's off-centre hand-offs and the pilot's low-z probe (tooling; not pre-registered)

Branch `v44-orch-work`. From the CANDIDATE at `v44-candidates` `7a55ac1`, section 3. Rehearsed on throwaway seeds only; no section 3 or section 6 seed has been used.

| File | What |
|---|---|
| `scripts/make_place_v2_offcentre.py rollouts` | One source's roll-outs (physics): the five sources (`cell_unload_r2_seed{0,1,2}`, `cell_unload_r3b_pilot_seed0`, `cell_unload_r3b2_pilot_seed0`, each `@final`, sha256 of model, normalization and env config recorded), 90 kept each. Attempt j draws on the named stream `place_v2_pool/<source>` under seed 790000 and resets on `790000 + 2000 k + j`, so 790000-799999. The run's own env for evaluation, its deterministic policy, the grip belief and its rib; then v4.2's speed-matched presentation (`make_cell_place_handoffs.Presenter(fast=True)`). A failed unload, a dropped module or an out-of-bounds hand-off is skipped and logged. |
| `... topups` | The 150 top-ups (no physics): on `place_v2_pool/topups`, z uniform on -7 to -2 mm, x uniform on `--x-mm` (section 3 gives no x range), a base from v4.2's training pool, moved by `moved_handoff(..., "I", -0.8)` to that realized place. |
| `... merge` | The five parts become the 450 roll-outs (all five sources, 90 each, digests intact). |
| `scripts/make_place_v2_pool.py` | The real pool's guard: an output named `cell_place_v2_handoffs_train_v1.json` or under `data/handoff/` needs the approved text at HEAD, `GO_V44 : draw`, and section 3's numbers (v4.2's 600, one roll-outs file of 450 and one top-ups file of 150, share 0.5, n 1,200, seed 790000). `--rehearsal` writes `REHEARSAL_*` outside `data/handoff/`. |
| `probes/place_v2_low_z.py` | The pilot's item 2: reset seeds 782000-782099, the env's own draw, the hand-off moved to x 0 / z -4 mm (model I, -0.8 mm), C2 (x clipped in the handed belief, z in the observation only), the final checkpoint, deterministic. It writes the `{"meta", "rows"}` record that `v44_gates pilot` reads as `low_z`, with no `wrap` step. Real runs are refused unless the text is approved and the run was trained with `obs_z_clamp_pool`. |

- **The real builder** (no `--rehearsal`) is refused unless:
  - the pre-registration at HEAD is approved;
  - `GO_V44` has its `draw` line;
  - the ledger shows the bias check PASS;
  - seed 790000, the counts and the -0.8 mm correction are section 3's.
- **A rehearsal** uses a throwaway seed (every reset seed it could use is checked against `v44_seeds`). Its files are marked `rehearsal` and are refused as real inputs.
- **Readings this code makes** (each one is the code's, not the text's):
  - "realized" for the bounds filter means the module's centre in the TCP frame from the hand-off (`rel_pos` less the TCP offset);
  - a top-up's target is that absolute place, and its belief is model I's, so it equals the target;
  - "drawn jointly with x" means x uniform on a caller-given range;
  - the roll-outs use the deterministic policy and the training env's own tester draw.


## The remaining revision-2 tools (branch `v44-tools2`; tooling, not pre-registered)

From the CANDIDATE at `v44-candidates` `229fd43` (revision 2). Rehearsed on throwaway seeds only (551200, 551300-551400, 553000); no section 2-6 seed was used, no set drawn, nothing trained or evaluated.

| File | What |
|---|---|
| `scripts/evaluate_unload_v44.py` | Section 4: an unload on `unload_dev_v2` through the chain evaluator's first two stages (ChainRunner's unload, then `v44_chain.ChainPresenter`, the one presentation stage the chain also uses), each episode on its own `present_seed` (`v44_sets`: stream `unload_dev_v2/noise_present`, the dev set only). Rows: v4.2's unload measures, `grip_belief_mm`, `true_mm` / `twist_deg` at the unload's end, and on each success `present` with `realized_mm` (section 2's realized place, the end of the presentation). It is the `dev` / `dev_script` that `v44_gates.read_unload_lock` reads and the input of `probes/place_v2_replay.py`. Its stitching equals `ChainRunner`'s (tested on a rehearsal set). |
| `v44_place` comparator | Fixed at `--v42-clamp x` (section 3); `none` refused. `v44_sets.comparator_outside` counts each place set's beliefs outside the v4.2 pool's x range (−0.1142 to +0.1350 mm) into the set's header; `draw_v44_sets.py` prints it. |
| `v44_sets.draw_offcentre_set`, `make_place_v2_offcentre.py set-rollouts` | Section 6's off-centre sets: roll-out attempt j draws its episode, reset seed and presentation seed on `<set>/rollouts`; pilot 2 unloads; the skip rule; each kept roll-out's capture verdict (section 5's rule, `ChainPresenter`) recorded, not a filter. Assembly: targets in turn on `<set>/episodes`, roll-outs first in stream order, then grid episode k = base hand-off k of the set's own scripted stream (`<set>/grid`) moved to cell k mod 15 in the TCP frame (model I, −0.8 mm). The real draw also needs the bias check PASS (the grid uses `moved_handoff`). |
| `make_place_v2_offcentre.py topups` | x uniform on −5 to +5 mm (the real builder refuses another range); each top-up filtered on the realized place measured by a reset of the place env (`PlaceReset`: the bias check's place env, an episode and noise seed from the attempt's own generator). Pool roll-outs now record their capture verdict too. |
| `scripts/measure_present_tolerance.py` | Section 8's tolerance reading: 60 episodes (780200-780259, testers in turn), presentation seeds 780430-780489, the unshifted presentation plus z −4…+6, x ±2/±4 mm, twist ±2/±4° (true minus belief). Refused on those seeds until the approved text is at HEAD. |
| `v44_place.model_handoff`, `place_v2_replay.py --model` | Section 2's reported models E, I, C, Cb for place v2 (module relative to the set's belief, as v4.2; E and I not clipped, C and Cb clipped as C2); C2 (the TCP frame, literal) stays the default and the only one `v44_gates` reads. |

**Readings this code makes** (each the code's, not the text's; listed for the user):
- the off-centre sets' place episodes are drawn on `<set>/episodes` (section 6 names no stream for them);
- "grid episode k takes base hand-off k" of the `<set>/grid` pool in order; "none skipped" is read as no pool hand-off passed over (the pool's own skipped attempts recorded, not refused);
- the roll-outs' and the pool's capture verdicts use a presentation seed drawn on the attempt's own generator (the text gives none);
- a set roll-out's tester is the unload env's own draw (no balance by tester);
- a top-up's place-env reset runs in the locked place's training env for evaluation (`configs/cell_place_r2.yaml`, the bias check's "place" env), not place v2's (not yet trained);
- the tolerance reading's testers go in turn (i mod 3), its scripted unload is the cell's (ChainRunner's script arm), and it reports the unshifted presentation beside the shifts;
- the reported models E, I and C put the module relative to the set's belief (as v4.2) rather than in the TCP frame; E is not clipped (as v4.2's E).

## Revision 3 of the text (2026-12-18): the readings above written in; two gaps closed

The user approved (2026-12-18) the proposal `v4_4_prereg_revision3_clarifications.md` as recommended: the readings listed above, and the others the code made (G's sweep env, the probes' agreement, the paired time of the pilot's item 4, the probe seeds in the runbook, the replay's y, the z of section 5's bands), are now the text's (`v44-candidates`, section 14), with no bar changed; and for "the grip placed at g" in G's sweep, option (i): G stays the commanded g, and the real height at the close is recorded and reported per candidate before G is committed. The code changes this needed (tooling, not pre-registered; rehearsed on throwaway seeds 551000-551001 and the existing rehearsal set 551200 only):

| File | What |
|---|---|
| `v44_chain.ChainRunner.episode`, `v44_chain.unload_end_place` | Each successful unload's row keeps the module at the unload's end, where the presentation starts: `true_mm` (its true centre in the TCP frame) and `twist_deg` (true rib minus the grip belief's, wrapped), read before the presentation. `scripts/evaluate_unload_v44.py` and `unload_present.UnloadPresentProbe` call the same function (tested equal on the rehearsal set). The chain's summary adds `presentation`: section 5's outcome by tester, z band and twist band on these (`v44_chain.present_summary`), for every arm. |
| `v44_gates._present_problems` | The pilot's presentation re-run must reproduce probe A's and B's unloads episode by episode on success, failure kind, `time_s` and `grip_belief_mm` (`PROBE_AGREE_KEYS`; a field absent on either side differs), else INCOMPLETE. |
| `unload_g.CloseHeight`, `unload_g.close_stats`, `select_g(..., close=)`, `scripts/measure_unload_g.py` | Each sweep episode records the TCP's real height over the believed centre at the close of the grip that held (`grip_close_mm`; every close in `closes_mm`): the window's own dz, TCP world z less `env.origin`'s, read just before the closing command. The reading reports it per candidate (`tcp_at_close`: n, median, p10, p90, min, max, median less g) beside the commanded g. The rule does not read it. |

`probes/ur2_pilot_reading.py` keeps its default seed0 730000 (v4.2's): the text now names `--seed0 780600` (A) and `--seed0 780700 --tester TB` (B) in its runbook, and `v44_gates` refuses any other.

**A smoke, not a reading** (throwaway seeds 551000-551001, B2's env for evaluation, 2 episodes a candidate): the script closed about 1.6 mm below its commanded g (g 0: −1.77 and −1.53 mm; g +3: +1.28 and +1.47 mm), and the realized z followed the close (g 0: −1.27, −1.53 mm; g +3: +1.76, +1.47 mm). If the sweep shows the same, the script closes below its target, the case revision 3 names: a policy closing at G sits higher than the qualifying script grips did, by about that offset. The text has the user see this per candidate before G is committed.

## The change of 2026-12-18 after revision 3: G bounded by the measured close height

The user approved (2026-12-18), before any sweep data exists, one more rule for G's sweep (`v44-candidates`, section 4 item 1 and section 15), prompted by the smoke above: G is where the scripted gripper actually closed, not its commanded height. Option (i)'s "the rule does not read it" (the row above) no longer holds; the sweep's measurement is unchanged.

| File | What |
|---|---|
| `unload_g.select_g` | 1. g* as before (the highest candidate with at least 99/100 at realized z <= 0 mm, a failed unload against it). 2. **G = min(g*, the median close height over g*'s episodes (`grip_close_mm`, the close whose grip held; an episode with none left out), rounded down to the 0.5 mm grid)** (`close_median`, `floor_half`). 3. G below −5 mm: verdict `BELOW_WINDOW` (`G_would_be_mm`), nothing trains and the user decides. Without close heights at g*: `INCOMPLETE`; close lists of other than 100: `REFUSED`. The reading adds `g_star_mm`, `close_median_at_g_star_mm`, `close_median_floor_mm`, `G_bound_by`, beside `G_mm`; the per-candidate `tcp_at_close` (n, median, p10, p90, min, max, median less g) is as before. |
| `scripts/measure_unload_g.py` | Docstring only: it already passes the close heights to `select_g`. |
| `tests/test_unload_g.py` | Synthetic: the script closing low (g* 3.5, median 1.9 → G 1.5; a median on the grid stays, 2.499 → 2.0; held-grip-only median; only g*'s heights read), at or above g (G = g*), the close pushing G below −5 mm (−5.6 → −6.0 refused; exactly −5.0 allowed), malformed or missing close heights, and the report's fields. The earlier rule tests now pass close heights at g. |

No new physics run (the smoke above is the reason, not a reading).
