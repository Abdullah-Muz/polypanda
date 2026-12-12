# v4.4 code notes: place v2 plumbing

**This is plumbing, not a pre-registration.** Nothing here is pre-registered, approved, run or measured. It is code that every version of the v4.4 plan (`docs/v4_x_learned_unload_proposal.md`, approved direction 2026-12-12; the draft pre-registration `docs/v4_4_preregistration_DRAFT.md`, under revision, both on `v44-candidates`) needs. **Every switch defaults to v4.2's behaviour exactly.** The numbers come from the caller (a CLI flag or a config value), never from this code. v4.2's own tests for these modules pass unchanged (`tests/test_place_gap_replay.py`, `tests/test_place_clamp.py`, `tests/test_grip_beliefs.py`, `tests/test_cell_actors.py`, `tests/test_cell_place.py`).

Branch `v44-place-v2-code`, from `v42-integration` at d8505b0.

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

## What is not here

- The value of the correction (the draft says −0.8 mm), the clamp's axes for place v2, the pool's share, its size and its seeds are the pre-registration's to fix, not this code's.
- No new belief model (C2, the recorded `grip_belief_mm`) is added to the replay. The clamp it would use is here (`clamp_ranges("xz", pool)`, `PlaceClamp.parse("xz", pool)`).
- `make_slot("place", "run:...")` still builds v4.2's actor. A per-axis clamp in the cell is set by handing `make_slot` a `PolicyPlace(spec, clamp=...)`. There is no cell CLI flag for it yet.
- The probe was run only as 2-episode smoke tests (seed 613579, outside every reserved range). Its numbers are not a reading.

## Place v2 round 1: templates and the guarded launcher

Templates, not configs: nothing here may run until the pre-registration is approved. From the draft's section 3 (7c9c485).

| File | What |
|---|---|
| `configs/cell_place_v2_TEMPLATE.yaml` | `cell_place_r2.yaml` with the pool `data/handoff/cell_place_v2_handoffs_train_v1.json`; nothing else (tested) |
| `configs/cell_place_v2_ppo_TEMPLATE.yaml` | `cell_place_ppo_r2.yaml` with the env path only (tested) |
| `configs/cell_place_v2_ppo_pilot_TEMPLATE.yaml` | `cell_place_ppo_r2_pilot.yaml` with the env path; its length a `[[TO DECIDE]]` (the draft says 1M, round 2's pilot config is 700k) |
| `configs/cell_place_v2_r1_TEMPLATE.yaml` | the round sheet: runs, seeds, steps, the pool (digest, size, seed, share, ranges, top-ups, the −0.8 mm correction), C2's clamp axes, the pilot's gate; every value R1/R2 or the user decide is a placeholder |
| `polypanda.training.place_v2_round` | loads the round sheet (refused while a placeholder is left or a value disagrees with section 3), checks the pre-registration's text and the round's configs and pool |
| `scripts/launch_place_v2.sh pilot\|seeds [--dry-run]` | the launcher (header: every check) |

- **Placeholders refuse to load.** `polypanda.config.load_yaml` now refuses any value (or key) that is `"[[...]]"` or starts with `AFTER READINGS`, `AFTER POOL`, `TO DECIDE` or `FOR THE USER`. No earlier config has one (tested), so every v4.2 config loads as before.
- **When approved:** each template is copied to its name without `_TEMPLATE` (`configs/cell_place_v2{,_ppo,_ppo_pilot,_r1}.yaml`), filled and committed with the pool, before the pilot.
- **The launcher refuses** without the user's `~/scratch/logs/v44_place_v2_r1/GO_PLACE_V2_R1` (`prereg <sha>`, `pilot <sha>`, `seeds <sha>`), unless `docs/v4_4_preregistration.md` is at HEAD, last changed at the marker's `prereg` commit, approved on its first line, with no DRAFT banner or marker and no DRAFT file beside it. It also refuses a HEAD other than the marker's, a dirty tree, a template still in place of a config, a pool not matching its digest, an existing run dir or log, more than two trainings on the machine, and less than 3.5 GB a run (the top of v4.2's measured 2.8-3.5 GB) plus 3 GB available. Seeds wait for the pilot's launch and done line. `--dry-run` prints every check and the exact `scripts/train.py` commands, and writes nothing.
- **Not wired:** the pilot's gate probes (z −4 mm at 782000-782099, the corner, the flipped bin) and the seeds' dev reads. The launcher trains only.

