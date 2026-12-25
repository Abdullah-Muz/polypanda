# v4.3 release checklist (a skeleton, prepared before any v4.3 result)

*Branch `v43-writeup-tools2`, from `v43-train-ready` `219d32b` (the verdict rule of `3000a35`, decision 3's gate and the rounds of `219d32b`), 2026-12-19; first built on `v43-writeup-tools` from `d6e91a5`. Preparation only: nothing was trained, evaluated, merged, pushed, tagged or released, and no v4.3 number exists. The write-up's sections, tables and figures follow `docs/v4_3_writeup_outline.md` (on `v42-figures`, `d6fd848`; not in this tree). Its decisions are the user's of 2026-12-10, 2026-12-11 and 2026-12-19 (`docs/v4_3_plan.md` section 13, `docs/v4_3_targets.md` section 1). The binding judged unit is **no cell worse, the win pooled** (`hybrid`, U9, decided by the user on 2026-12-19, superseding every cell, U4): a miss if any cell fails S1 or S3, a win if none does and the pooled S2 and S3 hold, otherwise a tie. The every-cell and pooled verdicts are reported in `docs/results.md` (Table 7.2) and are never the verdict.*

*Noted 2026-12-22: the README is a short page now (main `b8f000b`) and stays short. v4.3's README block moved whole to [v4_3_summary.md](v4_3_summary.md), and the filler writes there. Below, "README" for v4.3's block, rows, prose, figure and roadmap row means that page; the `grep` for open markers takes `docs/v4_3_summary.md` in place of `README.md`. The short README gets its v4.3 status, one row and a link, by hand. In section 4, the README step falls away.*

The release is ready when every box in sections 1 and 2 is ticked and `grep -n "TODO(v4.3" README.md docs/results.md docs/model_cards.md` prints nothing.

## 0. Order

1. [ ] **The v4.2 cell lock** (v4.2's release; `docs/v4_2_release_checklist.md` on `v42-figures`): every cell's Timing file and sha256 in `configs/v42_cells.yaml`.
2. [ ] **The baselines on the development set** (`scripts/v43_baselines.py`, `results/v4/v43_baselines/dev.json` committed), then the placeholders of `docs/v4_3_targets.md` filled. **The user's approval** goes in as its first line ("*Approved by the user on <date>"). `scripts/v43_physics_report.py` gives no verdict without that line.
3. [ ] **Rounds** r1-r3 per seed at most (`scripts/train_scheduler_v43.sh`, armed by the user's go; `docs/v4_3_training_readiness.md` section 5); a round 2 or 3 only if the round before missed on the development set, and the lock takes the last round run (U12, 2026-12-19).
4. [ ] **The scheduler lock** in `configs/scheduler_locks.yaml` (`judged_unit: hybrid`; `scheduling/v43_lock` refuses another value).
5. [ ] **The physics development shifts** (seeds 100-101 per seed; `scripts/final_cell_v43.sh --phase dev`): the wiring and gap check only, before the model's final set is opened (the order decided by the user on 2026-12-19, `docs/v4_3_plan.md` section 13). No change is made after the lock: a wiring fault is fixed in the physics runner with a dated note and does not count as a round; a fault only the scheduler could fix stops v4.3 and goes to the user.
6. [ ] **The model one-shot** on the final set, once: `scripts/evaluate_scheduler_v43.py --set final --one-shot`, the rules, then each locked seed. Then `scripts/scheduler_v43_report.py --rules <json> --policy seed0=<json> seed1=<json> seed2=<json> --out results/v4/v43_final/report.json`. Commit the outputs and the report, with an "as it came" entry in the targets.
7. [ ] **The stretch set** (reported, no bar): `--set stretch` and its report. Never given to the filler, which refuses it.
8. [ ] **The physics final shifts**, seeds 3001-3006, once: `scripts/final_cell_v43.sh --phase final`. Then score them with `scripts/v43_physics_report.py results/v4/v43_cell/final --json results/v4/v43_cell/final/report.json --md results/v4/v43_cell/final/report.md --model-rules <the one-shot's rules JSON> --model-policy seed0=<json> seed1=<json> seed2=<json>`. The model's prediction is required: without it, the filler refuses the report. Commit the report with an "as it came" entry.
9. [ ] **The decision log** per seed (`scripts/v43_decision_log.py`, the defaults of 2026-12-11; Table 9.4).
10. [ ] **The figures** (`scripts/plot_v43_model.py`, never `--smoke` under `docs/`): 5.1 (`--baselines`), 6.1 (`--runs`) and 7.1-7.3 (`--rules --policy`). Each PNG is committed with its JSON, mode 644.
11. [ ] **The filler** (section 3): the listing first, then `--apply`.
12. [ ] **The prose**: every `TODO(v4.3 prose)` the filler lists, in the first person in the README.
13. [ ] **The video** (plan section 9, decision 12): `scripts/render_cell_video.py` is on `v43-video` (`51ab6d5`) and not merged into `v43-train-ready`. Merge it first, then render: training seed 0, development seed 100, the presentation labelled scripted.
14. [ ] **Merge, package, tag, release** (sections 4 and 5).

## 1. What must exist before release

- [ ] `results/v4/v43_baselines/dev.json`, with its sha256 in the targets and the lock.
- [ ] `docs/v4_3_targets.md` approved, no placeholder left.
- [ ] `configs/scheduler_locks.yaml`: the scheduler's entry.
- [ ] `results/v4/v43_final/`: the rules' and each seed's one-shot outputs and `report.json`. The report must be the final set's (digest `f994d06b39d1`), with its bars applied, its judged unit `hybrid` and S1 judged with the 55 % sign margin (a report from `3000a35` on).
- [ ] `results/v4/v43_cell/final/`: the seven cells' results and `report.json` / `report.md`. Integrity must be clean, with verdicts given and nothing pending.
- [ ] Figures 5.1, 6.1 and 7.1-7.3 with their JSON. Figures 5.1 and 6.1 are labelled as development readings.
- [ ] The scheduler's model card (`docs/model_cards.md`), filled (section 2).
- [ ] `docs/results.md`'s v4.3 section and the README's v4.3 block, filled (section 2).

## 2. README and results items to fill

| Where | Filled by | Source |
|---|---|---|
| README, v4.3 block: the S-45 and S-v43 rows | the filler (`--model-report`) | per seed, the binding verdict (hybrid) in the words "no cell worse than its best script, and better pooled by X %" (X the pooled mean; for a miss, the cells that failed S1 or S3), with the weakest cell's name and its change beside it (section 6, 1) |
| README, v4.3 block: decision 3's gate row | the filler (`--model-report`) | the report's `gate3` (U11): met or not, each seed's gate verdict and its pooled mean against svf |
| README, v4.3 block: the C1/C2 and C6 rows | the filler (`--physics-report`) | C1, C2 and C6 per seed, and the model's prediction |
| README, roadmap row v4.3: the scheduler and cell clauses | the filler | the same |
| README, the v4.3 paragraph, the table's reading, the status word | by hand (`TODO(v4.3 prose)`) | the reports, in the first person |
| README, Figure 7.1 | by hand (`TODO(v4.3 figures)`) | `scripts/plot_v43_model.py` |
| `docs/results.md`, Tables 7.1 (the binding unit: the verdict, the cells failing S1 or S3, the weakest cell's S1, the pooled S2 and S3; and each cell's own checks), 7.2 (the every-cell and pooled verdicts, reported), 7.3 (S4), 7.4 (S-v43 at 2 % and 10 %), 7.5 (decision 3's gate, U11) and their source comment | the filler (`--model-report`) | `results/v4/v43_final/report.json` |
| `docs/results.md`, Tables 9.1 (C1, C2), 9.2 (C6), 9.3 (C3) and their source comment | the filler (`--physics-report`) | `results/v4/v43_cell/final/report.json` |
| `docs/results.md`, Tables 5.1, 5.2, 6.1, 8.1 and 9.4, the tilt readings (labelled "descriptive, no target"; never in the README, section 6, 2), the development shifts, every reading paragraph, the limitations | by hand | the baselines, the dev evaluator's JSONs, the stretch report, the decision log; development readings labelled as such |
| `docs/results.md`, Figures 5.1, 6.1, 7.1-7.3 | by hand (`TODO(v4.3 figures)`) | `scripts/plot_v43_model.py` |
| Model card: heading (the locked runs), checkpoints, verdicts | the filler (`--model-report`) | the one-shot's policy records |
| Model card: physics line | the filler (`--physics-report`) | C1 and C6 |
| Model card: the archive line | the filler (`--archive`) | the archive's sha256, size and members: each locked run's and the raw ablation's `final_model.zip` and `final_vecnormalize.pkl`, and no `checkpoints/` (section 6, 3) |
| Model card: scope and limitations | by hand | |

**Before tagging:** the grep above is empty, every number matches its source file, and an independent fact-check is recommended, as v4.1 had.

## 3. The filler: `scripts/fill_v43_writeup.py`

```
uv run python scripts/fill_v43_writeup.py                       # the listing: every v4.3 marker, file:line, auto or manual
uv run python scripts/fill_v43_writeup.py --model-report results/v4/v43_final/report.json \
    --physics-report results/v4/v43_cell/final/report.json \
    --archive polypanda-models-v4.3.tar.gz --apply             # or --archive-sha256/-bytes/-list
```

- **Exact numbers only.** It copies from the reports. Numbers are rounded as the documents write them: rates and changes to 1 decimal, the model's differences to 2, shares to 1, p to 3, skipped retests at the report's 4. A dropped 5 in a physics rate or change is resolved from the physics report's unrounded `*_exact` keys, which `scripts/v43_physics_report.py` writes from this branch on. Without them the placeholder stays. A model difference or p-value with a dropped 5 is written at the report's own precision (4 or 6 decimals) instead: Tables 7.1-7.5 hold hundreds of them, so one is near certain. So is a value that would round onto a margin it is not on (−0.50, 0.00, +0.50 %).
- **Refuses** (exit 2, nothing written) the following:
  - a model report that is not the final set's (development or stretch), whose digest is not the committed one, whose bars are not applied, or whose judged unit is not `hybrid`;
  - a model report missing a seed, a cell, a scenario or the 4,000 shifts per cell; with an S1 judged without the 55 % sign margin (a report from before `3000a35`) or not following from its interval and sign clause; with a cell's or the pooled verdict not following from S1-S3; with a binding verdict not following from the cells' S1 and S3 and the pooled S2 and S3; or with an every-cell verdict (reported) not its weakest cell's; or without decision 3's gate judged (a report from before `219d32b`), with a seed's gate not the hybrid rule against svf-imm in S-v43 at +1 % or not following from its cells and pool, or the gate's "met" not every seed's;
  - a model report with a dirty tree, or more than one commit;
  - a physics report with an integrity problem or note, no verdicts (development shifts, or targets not approved), a pending cell, shifts other than 3001-3006, no model prediction, a C6 gap that does not follow from its unrounded change (or no unrounded change), or fair-cell numbers that differ between seeds.
- **Never fills** prose, figures, Tables 5.1/5.2/6.1/8.1/9.4, the tilt readings, or anything not in the inputs. Its listing says which and why.
- A second run with the same inputs changes nothing. Tests: `tests/test_fill_v43_writeup.py`, on synthetic reports made by the report scripts' own `report()` functions.

## 4. Merging the write-up

- **This branch's README, `docs/results.md` and `docs/model_cards.md` are v4.1's plus the v4.3 skeleton.** The v4.2 write-up is on `v42-figures`. At the v4.3 merge:
  - the README's v4.3 block (between its skeleton comment and the v4.1 block) goes above the v4.2 block;
  - the roadmap's v4.3 row replaces v4.2's "a plan, not a result" row (the user's wording, `docs/v4_2_release_checklist.md` section 5);
  - the results section goes after v4.2's;
  - the scheduler's card goes after v4.2's cards.
  Each is self-contained, so the conflicts are position only. The filler finds its markers wherever they sit.
- **The outline** (`docs/v4_3_writeup_outline.md`) is only on `v42-figures` and its descendants. Its Figure 7.1 "for the user" note is settled on `v43-train-ready`: 7.1 is the binding unit (hybrid since `3000a35`: each cell against its own bar, the weakest boxed, each seed's pooled mean) and 7.3 the pooled reading (`scripts/plot_v43_model.py`). Update the outline with a dated note when it is merged (it still says every cell).
- **The video** is on `v43-video` (section 0, step 13).

## 5. Tag and release (v4.2's steps, `docs/v4_2_release_checklist.md` section 7)

1. **The model archive:**
   - add the scheduler runs to `scripts/package_models.py` as the user decided on 2026-12-19 (section 6, 3): the three locked runs and the raw-observation ablation, each with its normalization file, and the other rounds' final checkpoints if they are small; no intermediate checkpoints;
   - run `uv run python scripts/package_models.py --tag v4.3`;
   - put its sha256 and `TAG="v4.3"` in `scripts/fetch_models.sh`;
   - commit both, but never the archive itself.
2. **The final docs** (section 2), and the filler's `--apply` with `--archive`.
3. **Modes:** `git diff main --summary | grep mode` is empty, with no exec bit on docs, figures, configs or results.
4. **The final tests** at the exact commit to be merged.
5. **Merge to main** with `--no-ff`, from the exact commit evaluated, then push main, tag `v4.3` ("PolyPanda v4.3") and push the tag. Wait for CI.
6. **Only after the push:** `gh release create v4.3 polypanda-models-v4.3.tar.gz [video] --title "PolyPanda v4.3" --notes-file ...`.
7. **Check** that `scripts/fetch_models.sh` downloads and verifies the archive, and that the README's release links resolve.
8. **No `Co-Authored-By` trailer** on any commit (the user's standing rule).

## 6. Decided by the user on 2026-12-19 (the three questions this section first left open)

1. **The README mentions the pooled reading.** Under the hybrid rule it is part of the binding verdict. The wording is "no cell worse than its best script, and better pooled by X %", with the weakest cell named beside it (its name and its change against its bar); the every-cell breakdown goes in `docs/results.md` (Tables 7.1 and 7.2). The filler writes the README's S-45 and S-v43 rows so, per seed; for a miss it names the cells that failed S1 or S3 instead, and a pooled mean below zero reads "worse pooled by".
2. **The descriptive tilt readings** go in `docs/results.md` only, labelled "descriptive, no target", and not in the README.
3. **The v4.3 model archive** ships the three locked scheduler runs and the raw-observation ablation with their normalization files, plus the other rounds' final checkpoints if they are small. No intermediate checkpoints. The filler's archive line checks the locked runs' and the ablation's `final_model.zip` and `final_vecnormalize.pkl` and that no `checkpoints/` is in the archive (otherwise the marker stays).
