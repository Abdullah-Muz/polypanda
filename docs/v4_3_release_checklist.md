# v4.3 release checklist (a skeleton, prepared before any v4.3 result)

*Branch `v43-writeup-tools`, from `v43-train-ready` `d6e91a5`, 2026-12-19. Preparation only: nothing was trained, evaluated, merged, pushed, tagged or released, and no v4.3 number exists. The write-up's sections, tables and figures follow `docs/v4_3_writeup_outline.md` (on `v42-figures`, `d6fd848`; not in this tree). Its decisions are the user's of 2026-12-10 and 2026-12-11 (`docs/v4_3_plan.md` section 13, `docs/v4_3_targets.md` section 1). The binding judged unit is **every cell** (U4). The pooled reading is reported in `docs/results.md` (Table 7.2) and is never the verdict.*

The release is ready when every box in sections 1 and 2 is ticked and `grep -n "TODO(v4.3" README.md docs/results.md docs/model_cards.md` prints nothing.

## 0. Order

1. [ ] **The v4.2 cell lock** (v4.2's release; `docs/v4_2_release_checklist.md` on `v42-figures`): every cell's Timing file and sha256 in `configs/v42_cells.yaml`.
2. [ ] **The baselines on the development set** (`scripts/v43_baselines.py`, `results/v4/v43_baselines/dev.json` committed), then the TBDs of `docs/v4_3_targets.md` filled. **The user's approval** goes in as its first line ("*Approved by the user on <date>"). `scripts/v43_physics_report.py` gives no verdict without that line.
3. [ ] **Rounds** r1-r3 per seed at most (`scripts/train_scheduler_v43.sh`, armed by the user's go; `docs/v4_3_training_readiness.md` section 5).
4. [ ] **The scheduler lock** in `configs/scheduler_locks.yaml` (`judged_unit: every_cell`).
5. [ ] **The model one-shot** on the final set, once: `scripts/evaluate_scheduler_v43.py --set final --one-shot`, the rules, then each locked seed. Then `scripts/scheduler_v43_report.py --rules <json> --policy seed0=<json> seed1=<json> seed2=<json> --out results/v4/v43_final/report.json`. Commit the outputs and the report, with an "as it came" entry in the targets.
6. [ ] **The stretch set** (reported, no bar): `--set stretch` and its report. Never given to the filler, which refuses it.
7. [ ] **The physics development shifts** (seeds 100-101 per seed; `scripts/final_cell_v43.sh --phase dev`): the wiring and gap check only. A change after them counts as a round (decision 13).
8. [ ] **The physics final shifts**, seeds 3001-3006, once: `scripts/final_cell_v43.sh --phase final`. Then score them with `scripts/v43_physics_report.py results/v4/v43_cell/final --json results/v4/v43_cell/final/report.json --md results/v4/v43_cell/final/report.md --model-rules <the one-shot's rules JSON> --model-policy seed0=<json> seed1=<json> seed2=<json>`. The model's prediction is required: without it, the filler refuses the report. Commit the report with an "as it came" entry.
9. [ ] **The decision log** per seed (`scripts/v43_decision_log.py`, the defaults of 2026-12-11; Table 9.4).
10. [ ] **The figures** (`scripts/plot_v43_model.py`, never `--smoke` under `docs/`): 5.1 (`--baselines`), 6.1 (`--runs`) and 7.1-7.3 (`--rules --policy`). Each PNG is committed with its JSON, mode 644.
11. [ ] **The filler** (section 3): the listing first, then `--apply`.
12. [ ] **The prose**: every `TODO(v4.3 prose)` the filler lists, in the first person in the README.
13. [ ] **The video** (plan section 9, decision 12): `scripts/render_cell_video.py` is on `v43-video` (`51ab6d5`) and not merged into `v43-train-ready`. Merge it first, then render: training seed 0, development seed 100, the presentation labelled scripted.
14. [ ] **Merge, package, tag, release** (sections 4 and 5).

## 1. What must exist before release

- [ ] `results/v4/v43_baselines/dev.json`, with its sha256 in the targets and the lock.
- [ ] `docs/v4_3_targets.md` approved, no TBD.
- [ ] `configs/scheduler_locks.yaml`: the scheduler's entry.
- [ ] `results/v4/v43_final/`: the rules' and each seed's one-shot outputs and `report.json`. The report must be the final set's (digest `f994d06b39d1`), with its bars applied and its judged unit `every_cell`.
- [ ] `results/v4/v43_cell/final/`: the seven cells' results and `report.json` / `report.md`. Integrity must be clean, with verdicts given and nothing pending.
- [ ] Figures 5.1, 6.1 and 7.1-7.3 with their JSON. Figures 5.1 and 6.1 are labelled as development readings.
- [ ] The scheduler's model card (`docs/model_cards.md`), filled (section 2).
- [ ] `docs/results.md`'s v4.3 section and the README's v4.3 block, filled (section 2).

## 2. README and results items to fill

| Where | Filled by | Source |
|---|---|---|
| README, v4.3 block: the S-45 and S-v43 rows | the filler (`--model-report`) | the verdicts per seed (every cell) and each seed's weakest cell |
| README, v4.3 block: the C1/C2 and C6 rows | the filler (`--physics-report`) | C1, C2 and C6 per seed, and the model's prediction |
| README, roadmap row v4.3: the scheduler and cell clauses | the filler | the same |
| README, the v4.3 paragraph, the table's reading, the status word | by hand (`TODO(v4.3 prose)`) | the reports, in the first person |
| README, Figure 7.1 | by hand (`TODO(v4.3 figures)`) | `scripts/plot_v43_model.py` |
| `docs/results.md`, Tables 7.1 (summary and every cell), 7.2 (pooled, reported), 7.3 (S4), 7.4 (S-v43 at 2 % and 10 %) and their source comment | the filler (`--model-report`) | `results/v4/v43_final/report.json` |
| `docs/results.md`, Tables 9.1 (C1, C2), 9.2 (C6), 9.3 (C3) and their source comment | the filler (`--physics-report`) | `results/v4/v43_cell/final/report.json` |
| `docs/results.md`, Tables 5.1, 5.2, 6.1, 8.1 and 9.4, the tilt readings, the development shifts, every reading paragraph, the limitations | by hand | the baselines, the dev evaluator's JSONs, the stretch report, the decision log; development readings labelled as such |
| `docs/results.md`, Figures 5.1, 6.1, 7.1-7.3 | by hand (`TODO(v4.3 figures)`) | `scripts/plot_v43_model.py` |
| Model card: heading (the locked runs), checkpoints, verdicts | the filler (`--model-report`) | the one-shot's policy records |
| Model card: physics line | the filler (`--physics-report`) | C1 and C6 |
| Model card: the archive line | the filler (`--archive`) | the archive's sha256, size and members |
| Model card: scope and limitations | by hand | |

**Before tagging:** the grep above is empty, every number matches its source file, and an independent fact-check is recommended, as v4.1 had.

## 3. The filler: `scripts/fill_v43_writeup.py`

```
uv run python scripts/fill_v43_writeup.py                       # the listing: every v4.3 marker, file:line, auto or manual
uv run python scripts/fill_v43_writeup.py --model-report results/v4/v43_final/report.json \
    --physics-report results/v4/v43_cell/final/report.json \
    --archive polypanda-models-v4.3.tar.gz --apply             # or --archive-sha256/-bytes/-list
```

- **Exact numbers only.** It copies from the reports. Numbers are rounded as the documents write them: rates and changes to 1 decimal, the model's differences to 2, shares to 1, p to 3, skipped retests at the report's 4. A dropped 5 in a physics rate or change is resolved from the physics report's unrounded `*_exact` keys, which `scripts/v43_physics_report.py` writes from this branch on. Without them the placeholder stays. A model difference or p-value with a dropped 5 is written at the report's own precision (4 or 6 decimals) instead: Tables 7.1-7.4 hold hundreds of them, so one is near certain. So is a value that would round onto a margin it is not on (−0.50, 0.00, +0.50 %).
- **Refuses** (exit 2, nothing written) the following:
  - a model report that is not the final set's (development or stretch), whose digest is not the committed one, whose bars are not applied, or whose judged unit is not `every_cell`;
  - a model report missing a seed, a cell, a scenario or the 4,000 shifts per cell, or with a verdict that does not follow from S1-S3 or from the weakest cell;
  - a model report with a dirty tree, or more than one commit;
  - a physics report with an integrity problem or note, no verdicts (development shifts, or targets not approved), a pending cell, shifts other than 3001-3006, no model prediction, or fair-cell numbers that differ between seeds.
- **Never fills** prose, figures, Tables 5.1/5.2/6.1/8.1/9.4, the tilt readings, or anything not in the inputs. Its listing says which and why.
- A second run with the same inputs changes nothing. Tests: `tests/test_fill_v43_writeup.py`, on synthetic reports made by the report scripts' own `report()` functions.

## 4. Merging the write-up

- **This branch's README, `docs/results.md` and `docs/model_cards.md` are v4.1's plus the v4.3 skeleton.** The v4.2 write-up is on `v42-figures`. At the v4.3 merge:
  - the README's v4.3 block (between its skeleton comment and the v4.1 block) goes above the v4.2 block;
  - the roadmap's v4.3 row replaces v4.2's "a plan, not a result" row (the user's wording, `docs/v4_2_release_checklist.md` section 5);
  - the results section goes after v4.2's;
  - the scheduler's card goes after v4.2's cards.
  Each is self-contained, so the conflicts are position only. The filler finds its markers wherever they sit.
- **The outline** (`docs/v4_3_writeup_outline.md`) is only on `v42-figures` and its descendants. Its Figure 7.1 "for the user" note is settled on `v43-train-ready`: 7.1 is every cell and 7.3 the pooled reading (`scripts/plot_v43_model.py`). Update the outline with a dated note when it is merged.
- **The video** is on `v43-video` (section 0, step 13).

## 5. Tag and release (v4.2's steps, `docs/v4_2_release_checklist.md` section 7)

1. **The model archive:**
   - add the scheduler runs to `scripts/package_models.py` (every run behind a reported result, as v4.1 and v4.2 decided: each round per seed, and the raw-observation ablation; for the user to confirm);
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

## 6. For the user (open, nothing decided here)

- Whether the README shows the pooled reading at all, or only `docs/results.md`'s Table 7.2. As drafted, the README names it once, as reported and not binding.
- Whether the tilt readings of 2026-12-19 (descriptive only) go into `docs/results.md` beside C3, or stay in the physics report.
- Which runs the v4.3 archive ships (section 5, step 1).
