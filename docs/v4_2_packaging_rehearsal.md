# v4.2 model archive: packaging rehearsal (REHEARSAL, 2026-12-11)

A dry run of release checklist section 7.1 (`docs/v4_2_release_checklist.md` on `v42-release-prep`) on the throwaway branch `v42-pkg-rehearsal`, cut from `v42-integration` at `93b8104`. Nothing was pushed, tagged or uploaded. The archive was built under `~/scratch/pkg_rehearsal/`. Its sha256 (below) belongs to the rehearsal only: release day builds its own archive, which gets a different sha256.

**The user's rule (2026-12-11):** v4.2's archive ships every run behind a reported result, as v4.1 did, not only the locked runs. The case rehearsed is **outcome B, the unload stays scripted**. Section 4 gives outcome A.

## 1. What `package_models.py` needed

The run list is hard-coded (`RUNS`, `CLONES`, `STOPPED`, `PLANNERS`). `--tag` only names the output file and the manifest. So `--tag v4.2` on `v42-integration` as it stands would package exactly v4.1's 176 runs under a v4.2 name. The patch on this branch makes these changes:

- `RUNS` gains the 34 v4.2 runs of section 2.
- `--tag` now defaults to `v4.2`, and the usage line and docstring are updated.
- `FILES` is unchanged. It already covers `curriculum.jsonl` (place and unload) and `eval/cells.jsonl`. Missing optional files, such as `learning_curves.png`, are skipped as before.

`fetch_models.sh` needs `TAG="v4.2"` and the new `SHA256`. Its usage comment now reads "v4.2 holds every run of v1.0 to v4.1 as well". On this branch the file carries the **rehearsal** sha, which release day replaces.

## 2. The v4.2 run list (34 runs, all local, all with a final checkpoint)

A run is in if a committed results doc reports its numbers. The docs checked were `docs/model_cards.md`, `docs/results.md` and the round docs on `v42-figures`, `docs/v4_2_targets.md`, and the unload's round docs `docs/v4_2_unload_r1.md`, `_r2.md` and `_r3.md` on `v42-unload-r2`. Each run packages to about 3.8-4.2 MB uncompressed (the model, the normalization, the best checkpoint, configs, validation history, curriculum). All 34 come to 134.9 MB uncompressed.

| Skill | Runs | Why |
|---|---|---|
| place (6) | `cell_place_r2_seed{0,1,2}` | **the lock** (dbf9f6d); targets 4.1, model card |
| | `cell_place_r1_seed0`, `cell_place_r1_seed1` | round 1, reported (place_r1 section 10, model card) |
| | `cell_place_r1_pilot{1,2,3,4}_seed0` | round 1's four pilots, each reported (place_r1 sections 3-9, model card) |
| | `cell_place_r2_pilot_seed2` | round 2's pilot (place_r2, model card) |
| pick (14) | `cell_pick_r3_seed{0,1,2}` | **the lock** (c780907); targets 4.2, model card |
| | `cell_pick_r1_seed{0,1,2}` | round 1, reported, and the warm start of rounds 2 and 3 (their `config.yaml` `init_from` points at it) |
| | `cell_pick_r2_seed{0,1,2}` | round 2, reported (not used: its fallback applied) |
| | `cell_pick_r1_pilot_seed0`, `cell_pick_r2_pilot_seed0`, `cell_pick_r2_pilot2_seed0`, `cell_pick_r3_pilot_seed1`, `cell_pick_r3_pilot2_seed1` | the pilots, each reported (round docs, model card) |
| unload (7) | `cell_unload_r1_pilot_seed0` | round 1 (spent as this one-seed run), unload_r1 |
| | `cell_unload_r2_pilot_seed0`, `cell_unload_r2p2_pilot_seed0` | round 2's two pilots (the first counted as a pilot by the user's decision), unload_r2 |
| | `cell_unload_r2_seed{0,1,2}` | round 2's seeds, unload_r2 (seed 2 is the rerun from scratch) |
| | `cell_unload_r3b_pilot_seed0` | round 3's first pilot, finished and reported (unload_r3, `v4_2_cell_run_readiness.md`) |
| present (3) | `cell_present_r1_pilot_seed0`, `cell_present_r1_pilot2_seed0`, `cell_present_r1_pilot3_seed0` | the three pilots before the presentation was stopped (present_r1, model card) |

**Left out:**

- `cell_place_r1_seed2`: it stopped at about 937k steps and has no `final_model.zip` or `metadata.yaml`. Its reported round-1 policy is its **900k checkpoint** (the user's decision, place_r1 section 10).
- `cell_place_r1_pilot2_seed0_crashed_20261201`: died at about 99k, no final model.
- `cell_unload_r3b2_pilot_seed0`: round 3's pilot 2, **training now**.
- `runs/_killed/*`: `cell_unload_r2_seed2_wslrestart_20261210` and `cell_unload_r3b2_pilot_seed0_noonstop_20261211`.

v4.1 did ship its stopped runs (`STOPPED`: configs and validation history only). If the user wants the same for the first two, they would go in `STOPPED`. No packaging category covers seed 2's 900k checkpoint (`checkpoints/model_900000_steps.zip` and its vecnormalize); that would need a special case. This is left for the user to decide.

## 3. Results (outcome B)

- **The archive:** `wrote polypanda-models-v4.2.tar.gz: 166 runs, 9 clones, 22 stopped, 12 planners, 1628 files, 362.0 MB` (361,972,051 bytes; v4.1's was 239,595,088). It built in about 30 s under `nice -n 19`. Rehearsal sha256: `0c56736a6f2e627bb72158b725bc5b41e9e87cc66ae4be285fc28397b4e71f84`. (The first rehearsal archive, with the locked runs only, was 261.1 MB and has been deleted.)
- **Against v4.1's archive** (`~/scratch/release_v4.1/polypanda-models-v4.1.tar.gz`, sha `778ce7a0...a239`): there are 210 run directories against 176. The 34 additions are exactly section 2's list, with nothing unexpected and nothing missing, and nothing was removed. **All 1305 of v4.1's files are present and byte-identical.** 323 files are new. The tar's members and `MANIFEST.json` agree.
- **Against the locks:** every seed's `final_model.zip` / `final_vecnormalize.pkl` sha256 prefix matches `configs/cell_locks.yaml`, for the place, the pick, the door and the insertion. For the place and the pick they also match the record in `docs/v4_2_targets.md`. `env_config.yaml` also matches the targets: place `3cd34fcb369098ad`, pick `432aacce1a714675`, all seeds. Where a doc records a final checkpoint's prefix, it is found there: the locks, the three presentation pilots, `cell_unload_r1_pilot`, `cell_unload_r2_seed{0,1,2}` and `cell_unload_r3b_pilot`. The other runs' docs record no prefix.
- **Offline fetch:** `scripts/fetch_models.sh` was copied into a fresh copy of the tracked tree (no `runs/`), with only its `URL` changed to `file://…`. It ran under `unshare -rn` (no network). It verified the sha256 (`OK`), extracted 211 entries (210 runs plus `MANIFEST.json`) and exited 0. All 1628 manifest sha256s match the unpacked files. With a wrong `SHA256` it stopped at `FAILED` with exit 1 and extracted nothing. Under `unshare -r`, tar needs `TAR_OPTIONS=--no-same-owner`, or its chown fails; that is an artifact of the test. A wrong sha must differ in a digit that is really changed: the second rehearsal's first attempt replaced a leading `0` with `0`.
- **Loading from the unpacked tree** (cwd = the copy, no network):
  - For each training seed 0-2, `test_cell.learned_cell(S)` gives the door, insertion, place and pick. Each `skill_record` has `locked_seed == S`, and `lock_problems` comes back empty.
  - `PolicyPlace` and `PolicyPick` load all six locked checkpoints, and each ran one successful deterministic episode.
  - Every one of the 34 v4.2 runs loads its final policy and steps in its own env, with one exception. With `v42-integration`'s code, **the unload's round-2 and round-3 runs (6 of 7) fail at their env config**: `unknown CellUnloadConfig keys: ['train_hover_turn', 'train_hover_turn_min']`. Their policies load, but their env needs `v42-unload-r2`'s code, which is not merged into `v42-integration`. With `v42-unload-r2`'s `src` (read from git, not from its worktree), all 7 unload runs load and step.
  - `v42_cell.missing_locks()` reports "the unload is not locked". That is expected in outcome B until `configs/v42_cells.yaml` stops listing the unload as learned.

## 4. Outcome A (the unload's round 3 locks)

- Add round 3's pilot 2 and seeds to `RUNS`: `"cell_unload_r3b2_pilot_seed0", *(f"cell_unload_r3b2_seed{s}" for s in range(3))`, once they are finished and reported. Add the unload's entry to `configs/cell_locks.yaml` first, then repeat the lock check for it. In outcome B, pilot 2 still joins if its reading is reported (it is a run behind a reported result), and no seeds exist.
- Size: an unload run's packaged files compress to about 3.7 MB, so outcome A would be about **377 MB** (outcome B plus pilot 2: about 366 MB).
- Either way, v4.2 `main` must hold the `CellUnloadConfig` fields that the unload's round-2 and round-3 runs were trained with. Otherwise those shipped runs do not load (section 3).

## 5. Release-day commands (inside WSL)

```bash
cd ~/projects/polypanda_integ            # a worktree whose runs -> ~/projects/polypanda/runs
# 1. the patch: this branch's package_models.py (not its fetch_models.sh sha); for outcome A or
#    a reported unload pilot 2, add those runs to RUNS first (section 4)
git checkout v42-pkg-rehearsal -- scripts/package_models.py
df -h ~                                                            # keep >= 20 GB free
mkdir -p ~/scratch/release_v4.2
nice -n 19 uv run python scripts/package_models.py --tag v4.2 --out-dir ~/scratch/release_v4.2
sha256sum ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz | tee ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz.sha256
# 2. fetch_models.sh, edited in WSL (never via \\wsl.localhost):
SHA=$(cut -d' ' -f1 ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz.sha256)
sed -i -e 's/^TAG="v4.1"$/TAG="v4.2"/' -e "s/^SHA256=\".*\"$/SHA256=\"$SHA\"/" \
  -e 's/(v4.1 holds every run of v1.0 to v4.0 as well)/(v4.2 holds every run of v1.0 to v4.1 as well)/' scripts/fetch_models.sh
stat -c '%a' scripts/fetch_models.sh                               # must print 755
# 3. re-run this rehearsal's checks on the real archive (lock prefixes, v4.1 content identical,
#    the offline fetch with a file:// URL in a scratch copy, every run loading), then commit:
git add scripts/package_models.py scripts/fetch_models.sh
git diff --cached --summary | grep -v '^ create mode 100644' | grep mode   # must print nothing
git commit -m "v4.2 release prep: package_models.py adds v4.2's runs; fetch_models.sh: v4.2 (sha256 ...)"
```

Then checklist steps 7.2-7.9: docs, modes, tests, merge, push `main`, tag, and only then `gh release create v4.2 ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz ...`.

## 6. Pitfalls

- **Upload the exact archive whose sha is in `fetch_models.sh`.** The sha256 is not reproducible: `tarfile` "w:gz" writes the current time into the gzip header. Build once, commit that sha, upload that file and keep it, as `~/scratch/release_v4.1/` was kept.
- **Package after the unload's round 3 is finished.** The archive reads `runs/` directly, and round 3's pilot 2 is training there now. Its directory is not in `RUNS`, but any run added must have finished (`metadata.yaml` present; the script refuses otherwise).
- **The exec bit on `scripts/fetch_models.sh`** (100755) has been lost twice by editing through `\\wsl.localhost` (`8ccfd3a`, `623cdeb`). Edit it only inside WSL, check `stat` and `git diff --cached --summary`, and run `git diff main --summary | grep mode` (checklist 7.3).
- **Never run `fetch_models.sh` in a worktree whose `runs` is a symlink to `~/projects/polypanda/runs`.** It runs `tar -xzf` in the repo root, so it would rewrite the live run directories and drop `runs/MANIFEST.json` there. Do checklist 7.8's download check in a fresh clone or a scratch copy.
- **GitHub's 2 GiB per-asset limit** is not a concern: about 362-377 MB.
- **Push before `gh release create`** (the user's rule). The asset name must be exactly `polypanda-models-v4.2.tar.gz`, because `fetch_models.sh`'s URL is `releases/download/v4.2/<that>`.
- **Doc follow-ups:** `docs/model_cards.md` on `v42-figures` has two release to-do markers (about lines 257 and 273; the checklist greps for them). They name the run directories `cell_place_r2_seed{0,1,2}` and `cell_pick_r3_seed{0,1,2}` in `polypanda-models-v4.2.tar.gz`. The README's fetch paragraph on `v42-figures` (about line 369) still describes `main` as fetching v4.0, and v4.1 as pending.
- Never commit the archive. `--out-dir` keeps it outside the tree.
