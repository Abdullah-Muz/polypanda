# v4.2 model archive: packaging rehearsal (REHEARSAL, 2026-12-11)

A dry run of release checklist section 7.1 (`docs/v4_2_release_checklist.md` on `v42-release-prep`) on the throwaway branch `v42-pkg-rehearsal`, cut from `v42-integration` at `93b8104`. Nothing was pushed, tagged or uploaded. The archive was built under `~/scratch/pkg_rehearsal/`. Its sha256 (below) is the rehearsal's only. Release day builds its own archive, which gets a different sha256.

Case rehearsed: **outcome B, the unload stays scripted.** v4.2 adds the place and the pick to v4.1's archive.

## 1. What `package_models.py` needed

The run list is hard-coded (`RUNS`, `CLONES`, `STOPPED`, `PLANNERS`). `--tag` only names the output file and the manifest, so `--tag v4.2` on `v42-integration` as it stands would have packaged exactly v4.1's 176 runs under a v4.2 name. The patch (commit on this branch):

- `RUNS` gains the two v4.2 locks on every seed:
  ```python
  # v4.2 (docs/v4_2_targets.md; configs/cell_locks.yaml): the locked place (round 2, lock
  # dbf9f6d) and the locked pick (round 3, lock c780907) on every seed; ...
  *(f"cell_{name}_seed{s}" for name in ("place_r2", "pick_r3") for s in range(3)),
  ```
- `--tag` now defaults to `v4.2`, and the usage line and docstring are updated (the place runs carry `curriculum.jsonl`, which `FILES` already packages).
- No change to `FILES`. The new runs have no `learning_curves.png`, and missing optional files are skipped, as before.

`fetch_models.sh` needs `TAG="v4.2"` and the new `SHA256`, and its usage comment now says "v4.2 holds every run of v1.0 to v4.1 as well". On this branch it carries the **rehearsal** sha. Replace that sha on release day.

## 2. Results

- `wrote polypanda-models-v4.2.tar.gz: 138 runs, 9 clones, 22 stopped, 12 planners, 1362 files, 261.1 MB` (261,118,590 bytes; v4.1's was 239,595,088). It took 23 s under `nice -n 19`. Rehearsal sha256: `8aac42037240abb20fbf811e4a1db89e4ea0c453ef1f20046b352947063d496d`.
- **Against v4.1's archive** (`~/scratch/release_v4.1/polypanda-models-v4.1.tar.gz`, sha `778ce7a0...a239`, the one `fetch_models.sh` names): 182 run directories against 176. The only additions are `cell_place_r2_seed{0,1,2}` and `cell_pick_r3_seed{0,1,2}`. Nothing was removed, and all 1305 of v4.1's files are present with the same sha256. 57 files are new. The tar's members and `MANIFEST.json` agree.
- **Against the locks:** for every seed of all four locked skills in `configs/cell_locks.yaml`, the `final_model.zip` / `final_vecnormalize.pkl` sha256 prefixes in the archive match the lock. For the place and the pick they also match the prefixes in `docs/v4_2_targets.md`: place `354ef438…/d4e02a7b…`, `25e17f30…/8c35d139…`, `f5b68d70…/ed618138…`; pick `f320f225…/014e8c83…`, `445e4232…/ffbfb26c…`, `298da29e…/8637c79d…`. The door and the insertion match too. `env_config.yaml` matches the targets' record: place `3cd34fcb369098ad`, pick `432aacce1a714675`, on all three seeds. The only `cell_*` runs in the archive are the six locked ones. No pilot, no earlier round and no unload or presentation run is included.
- **Offline fetch:** `scripts/fetch_models.sh` was copied into a fresh copy of the tracked tree (no `runs/`), with only its `URL` line changed to `file://…/polypanda-models-v4.2.tar.gz`. It ran under `unshare -rn`, which gives no network. It verified the sha256 (`OK`), extracted 183 entries (182 runs + `MANIFEST.json`) and exited 0. (Under `unshare -r`, tar has to be run with `TAR_OPTIONS=--no-same-owner`, or its chown attempts fail. This is an artifact of the test, not of the script.) With one hex digit of `SHA256` changed, it stopped at `FAILED` with exit 1 and extracted nothing. All 1362 manifest sha256s match the unpacked files.
- **Loading from the unpacked tree** (cwd = the copy, no network): for each training seed 0-2, `test_cell.learned_cell(S)` gives door, insertion, place and pick. Each `skill_record` resolves inside the copy's `runs/` and has `locked_seed == S`, and `test_cell.lock_problems` comes back empty. `PolicyPlace` / `PolicyPick` for `cell_place_r2_seed{0,1,2}@final` / `cell_pick_r3_seed{0,1,2}@final` each read their run's env config and load the checkpoint. Each also ran one deterministic episode in its own env (`CellPlaceEnv`, obs 54; `CellPickEnv`, obs 47), and all six succeeded. `v42_cell.missing_locks()` still reports "the unload is not locked". That is expected in outcome B until the cell definitions (`configs/v42_cells.yaml`) take the unload out of `learned`, which is a matter for the cell's branch, not the archive.

## 3. Outcome A (the unload's round 3 locks)

- Add the unload to the same `RUNS` line: `for name in ("place_r2", "pick_r3", "unload_r3b2")`. Also add the unload's entry to `configs/cell_locks.yaml` first, and repeat the lock check above for it.
- Size: an unload seed's packaged files compress to about 3.7 MB (measured on `cell_unload_r2_seed0`, the same network and files), so the archive would be about **272 MB**.
- Whether to ship the r3b2 pilot(s) as well, as v4.1 shipped `insertion_ppo_r2_pilot2_seed0`, is for the user.

## 4. Open question for the user (not decided here)

The script's own rule is "every run behind a reported result; pilots are included because their failures are reported too", and v4.1 followed it: all three door rounds on every seed, and the insertion's pilot and its stopped round 1. The minimal patch above ships only the locked runs. If v4.2 follows the precedent, candidates are `cell_place_r1_seed*`, `cell_pick_r1_seed*` / `cell_pick_r2_seed*`, `cell_unload_r2_seed*`, and the pilots (`*_pilot*`, the stopped presentation pilots). That adds roughly 4 MB per run, still a few hundred MB in all. Note that each `cell_pick_r3` run's `config.yaml` has `init_from: /home/fwdev/projects/polypanda/runs/cell_pick_r1_seed{seed}` (an absolute local path). Loading doesn't need it, but retraining round 3 from the archive alone would need round 1.

## 5. Release-day commands (outcome B; on `v42-integration` or the release branch, inside WSL)

```bash
cd ~/projects/polypanda_integ            # a worktree whose runs -> ~/projects/polypanda/runs
# 1. the patch: cherry-pick this branch's package_models.py change (not its fetch_models.sh sha)
git checkout v42-pkg-rehearsal -- scripts/package_models.py      # or re-apply section 1 by hand
df -h ~                                                            # keep >= 20 GB free
mkdir -p ~/scratch/release_v4.2
nice -n 19 uv run python scripts/package_models.py --tag v4.2 --out-dir ~/scratch/release_v4.2
sha256sum ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz | tee ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz.sha256
# 2. fetch_models.sh, edited in WSL (never via \\wsl.localhost):
SHA=$(cut -d' ' -f1 ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz.sha256)
sed -i -e 's/^TAG="v4.1"$/TAG="v4.2"/' -e "s/^SHA256=\".*\"$/SHA256=\"$SHA\"/" \
  -e 's/(v4.1 holds every run of v1.0 to v4.0 as well)/(v4.2 holds every run of v1.0 to v4.1 as well)/' scripts/fetch_models.sh
stat -c '%a' scripts/fetch_models.sh                               # must print 755
# 3. re-run this rehearsal's checks on the real archive: the lock prefixes (section 2) and the
#    offline fetch with a file:// URL in a scratch copy, then commit both scripts:
git add scripts/package_models.py scripts/fetch_models.sh
git diff --cached --summary | grep -v '^ create mode 100644' | grep mode   # must print nothing
git commit -m "v4.2 release prep: package_models.py adds v4.2's locked place and pick; fetch_models.sh: v4.2 (sha256 ...)"
```

Then checklist steps 7.2-7.9: docs, modes, tests, merge, push `main`, tag, and only then `gh release create v4.2 ~/scratch/release_v4.2/polypanda-models-v4.2.tar.gz ...`.

## 6. Pitfalls

- **Upload the exact archive whose sha is in `fetch_models.sh`.** The sha256 is not reproducible: `tarfile` "w:gz" writes the current time into the gzip header, and member mtimes come from `runs/`. Rebuilding gives a new sha, so build once, commit that sha, upload that file and keep it, as `~/scratch/release_v4.1/` was kept.
- **The exec bit on `scripts/fetch_models.sh`** (100755) has been lost twice by editing through `\\wsl.localhost` (`8ccfd3a`, `623cdeb`). Edit it only inside WSL, check `stat`/`git diff --cached --summary`, and also run `git diff main --summary | grep mode` (checklist 7.3).
- **Never run `fetch_models.sh` in a worktree whose `runs` is a symlink to `~/projects/polypanda/runs`.** It runs `tar -xzf` in the repo root, so it would rewrite the live run directories (same bytes, new mtimes) and drop `runs/MANIFEST.json` there, possibly while a run trains. Do checklist 7.8's download check in a fresh clone or a scratch copy.
- **GitHub's 2 GiB per-asset limit** is not a concern: 261 MB (outcome B), about 272 MB (outcome A), a few hundred MB even with every round and pilot.
- **Push before `gh release create`** (the user's rule): the release must point at the pushed tag, and `fetch_models.sh`'s URL is `releases/download/v4.2/polypanda-models-v4.2.tar.gz`. The asset name must match exactly.
- **Doc follow-ups:** `docs/model_cards.md` on `v42-figures` has two release to-do markers (the checklist greps for them) (about lines 257 and 273). Their run directories are `cell_place_r2_seed{0,1,2}` and `cell_pick_r3_seed{0,1,2}` in `polypanda-models-v4.2.tar.gz`. The README's "Fetching models" paragraph on `v42-figures` (about line 369) still describes `main` as fetching v4.0 and v4.1 as pending on `v41-release-prep`, so it needs rewriting for v4.2.
- Never commit the archive (`dist/` and `~/scratch/` are outside the tree; `--out-dir` keeps it out of `dist/`).
