# CI CHECK: will GitHub Actions pass on merge day? (2026-12-11)

A read-only check of the CI against the v4.2 release branches. Nothing was pushed, re-run or
changed on GitHub. The fixes below are proposals only: none of them is applied to any real
branch. This file is the only commit on the local branch `v42-ci-check`, which starts from
`v42-integration` 93b8104.

## 1. What CI is

`.github/workflows/ci.yml` is the same file on `main` and `v42-integration`.

- **Triggers:** `push` to `main` only, plus any `pull_request`. A push to a `v42-*` or `v43-*`
  branch does not run CI. There is no schedule and no `workflow_dispatch`, and `main` has no
  branch protection, so a red run never stops a push.
- **Job:** `ubuntu-24.04`, `actions/checkout@v7`, `astral-sh/setup-uv@v10.3.0`, then:
  1. `scripts/fetch_assets.sh`: a sparse clone of MuJoCo Menagerie pinned at `cda5236`.
  2. `uv sync --locked`: the default dev group (pytest, ruff), no `media` extras, CPU torch.
     Python comes from `.python-version` 3.12 (the runner's CPython 3.12.3).
  3. `uv run ruff check .`
  4. `uv run python scripts/verify_install.py --steps 10000`
  5. `uv run pytest` (all of `tests/`)
- **No** type checker, `MUJOCO_GL`, display, `runs/` or model download (`fetch_models.sh` is
  not called). GitHub sets `CI=true`.
- **How tests cope without those:**
  - The `EXACT` markers skip on `CI == "true"` ("exact floating point of the project's WSL
    machine"). Since v4.3, `test_cell_scheduler.py` and `test_cell_video.py` also skip unless
    `MUJOCO_GL == "egl"`.
  - Renderer tests catch `Exception` and skip with "no offscreen renderer". On the runner, GLFW
    fails with no `DISPLAY`.
  - Tests that need checkpoints skip with `skipif(not runs/.../final_model.zip exists)`.

## 2. CI status by branch

There are **no CI runs** on any v4.2 or v4.3 branch: `v42-integration`, `v42-cell`,
`v42-unload-r2`, `v42-pick-r2`, `v42-figures`, `v42-release-prep` and `v43-plan` all have 0
runs, and there are no pull requests. The trigger rules above explain why. No run at all has
happened since 2026-12-04.

**`main` is already red.** Its last run is 47449685831, on 6f61c9e (the `v42-place-r2` merge,
2026-12-04). Every step passes except Test: 2 failed, 812 passed, 46 skipped.

- `tests/test_v42_sets.py::test_a_hand_off_is_regenerated_bit_for_bit`: the regenerated
  hand-off differs from the committed one in the last digits of every float (`arm_q`, `weld`,
  `belief_offset` and others; e.g. `-0.12570116079099794` against `...786`).
- `tests/test_v42_sets.py::test_an_unload_set_redraws_to_its_digest[unload_stretch_v1]`:
  digest `453f4d2510a8` against the committed `95834bbdad81`. The dev and final unload sets
  redraw to their digests on the runner. Only the stretch set's camera noise trips.

Both tests compare a simulation with the WSL machine's floating point, but neither has the
`EXACT` marker. `tests/test_v42_sets.py` is identical on `main` and `v42-integration`, so
**both failures carry over to the merge**.

Earlier red runs on `main` (11-25 to 11-29) were fixed at the time. The `lid_identity` digests
and the shift test's `gladLoadGL` error now skip on CI.

Local branches that are ahead of `origin` (not pushed): `v42-figures` (d6fd848, origin
f1f0c7e), `v42-integration-dryrun2`, `v42-rehearsal`, `v42-rehearsal-b`, `v43-train-ready`
(f949295, origin aca23e4).

## 3. Local reproduction

All runs used throwaway detached worktrees with **no `runs` link**, `CI=true`, `nice -n 19`,
`OMP_NUM_THREADS=1` and `MUJOCO_GL=egl`. Menagerie came from `fetch_assets.sh`. uv 0.13.5,
CPython 3.12.3 (the same patch version as the runner), ruff 0.17.1 from the lock.

| tree | `uv sync --locked` | `ruff check .` | `verify_install --steps 10000` | `pytest --collect-only` |
|---|---|---|---|---|
| `v42-integration` 93b8104 | ok | All checks passed | ALL CHECKS PASSED | 939 collected |
| `v42-rehearsal-b` f1624b2 (outcome-B merge) | ok | All checks passed | (not run) | 1033 collected |
| `v43-train-ready` f949295 (local) | ok | All checks passed | (not run) | 1066 collected |

These test files touch locks or `runs/` and were run without `runs/`:

- **On f1624b2** (`test_v42_cell`, `test_place_clamp`, `test_place_gap_replay`,
  `test_unload_v42_oneshot`, `test_pick_v42_eval`, `test_cell_actors`, `test_cell_learned`,
  `test_grip_beliefs`, `test_unload_dev_eval`, `test_unload_r2`, `test_unload_r2p2`,
  `test_unload_r3`, `test_cell_eval`): 1 failed, 143 passed, 9 skipped (all skips correct).
- **On f949295** (`test_v43_*`, `test_cell_scheduler*`, `test_cell_video`, `test_v42_cell`):
  2 failed, 138 passed, 5 skipped.

These tests fail without `runs/` and have no guard:

1. `tests/test_v42_cell.py::test_the_final_shifts_are_refused_today` fails on 93b8104,
   f1624b2 and f949295. `_skills()` and `run_v42_cell.py --dry-run` hash the lock's real
   checkpoints through `tc.skill_record`, giving `FileNotFoundError:
   runs/insertion_ppo_r2_seed2/final_model.zip` (on 93b8104) or
   `runs/cell_pick_r3_seed0/final_model.zip` (on the B tree). **This test is on
   `v42-integration`, so it will fail CI at the merge.**
2. `tests/test_v43_cell_guard.py::test_the_development_shifts_dry_run` (v4.3 only):
   `run_v43_cell.py` hashes `runs/cell_pick_r3_seed0/final_model.zip`, so it returns 1 where
   the test expects 2. It matters only when v4.3 merges.

One thing could not be checked locally: whether any of the ~170 tests new since 2026-12-04 (1033 on the B tree, 860 on `main`'s
last run)
compare floats exactly without `EXACT`. Those tests come from `v42-cell`, `v42-unload-r2`,
`v42-pick-r2`, the place clamp, the grip beliefs, the place-gap replay and v4.3's physics
fixtures. None of them has ever run on a GitHub runner, and the 12-04 failures show that the
runner's floating point differs from this machine's. `test_place_gap_replay.py` reads
`/home/fwdev/scratch/logs/v42_unload_r2/dev_seed0.json` only `if REAL_DEV.exists()`, so it is
safe on CI.

## 4. What would break CI at merge day, ranked by certainty, with the minimal fixes

**1. Certain: `test_v42_sets.py`, 2 tests (red on `main` now).** Give them the project's
`EXACT` marker. With `CI=true` the result is 4 skipped. Without it, all 4 still pass locally.

```diff
 import json
+import os
 import subprocess
@@
 ROOT = Path(__file__).resolve().parents[1]
+EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
+                           reason="exact floating point of the project's WSL machine")
@@
+@EXACT
 def test_a_hand_off_is_regenerated_bit_for_bit(tmp_path):
@@
+@EXACT
 @pytest.mark.parametrize("name", sorted(UNLOAD_SETS))
 def test_an_unload_set_redraws_to_its_digest(name):
```

A narrower alternative marks only `unload_stretch_v1`, with
`pytest.param(..., marks=EXACT)`. The dev and final redraws pass on the runner.

**2. Certain: `test_v42_cell.py::test_the_final_shifts_are_refused_today` (needs `runs/`).**
Skip it like the other lock tests. With no `runs/` it skips. With the `runs` link it still
passes.

```diff
+@pytest.mark.skipif(not (ROOT / "runs").is_dir(), reason="the locked runs are not here")
 def test_the_final_shifts_are_refused_today():
```

**3. Likely, not verifiable locally: other exact-float tests that are new since 12-04.** The
cheapest way to get CI's real verdict before merge day: the user opens a **draft pull request**
from the merge-day tree into `main`. CI runs on `pull_request`, and the PR is closed afterwards
without merging. Then put `EXACT` on whatever fails the same way.

**4. Certain at v4.3's merge, not v4.2's:
`test_v43_cell_guard.py::test_the_development_shifts_dry_run`.** Apply the same guard to the
whole test. Its first call already hashes the checkpoints, so a guard placed later in the test
is too late.

```diff
+@pytest.mark.skipif(not (ROOT / "runs").is_dir(), reason="the locked runs are not here")
 def test_the_development_shifts_dry_run(run):
```

`test_v42_cell.py` on `v43-train-ready` needs the same change as item 2.

I applied the three diffs as uncommitted edits in throwaway worktrees and checked them:

- ruff passes on all three files.
- With `CI=true` and no `runs/`: 39 passed, 5 skipped (f1624b2), and 23 passed, 2 skipped
  (f949295).
- With the `runs` link, both guarded tests pass.

## 5. Fixes 1 and 2 on `v42-integration`: approved, not committed

The user approved (2026-12-11, through the coordinator) applying fixes 1 and 2 to
`v42-integration` as local commits. **Those commits were not made.** Claude Code's permission
system refused the commit on the existing branch, and the first brief also said "don't commit
to any existing branch". `~/projects/polypanda_integ` was put back exactly as it was: tip
93b8104, a clean tree, with only the `runs` and `external` links untracked. The change can be
applied in one step:

```
cd ~/projects/polypanda_integ && git show v42-ci-check:docs/v4_2_ci_fixes.patch | git apply   # 2 files, +21 lines
```

The patch is the diff below, and it is committed on this branch as `docs/v4_2_ci_fixes.patch`. Make two commits, one for each file, then run the mode check
(`git diff --cached --summary | grep -v '^ create mode 100644' | grep mode`).

`tests/test_v42_sets.py`: the `EXACT` marker as the other exact-float tests have it, plus this
comment:

```diff
 import json
+import os
 import subprocess
@@
 ROOT = Path(__file__).resolve().parents[1]
+# (2026-12-11: on the GitHub runner the hand-off and the unload stretch set redraw
+# differently in the last digits, digest 453f4d2510a8 against 95834bbdad81: bit for bit
+# on this machine only. Evaluation reads the committed set files, never a redraw.)
+EXACT = pytest.mark.skipif(os.environ.get("CI") == "true",
+                           reason="exact floating point of the project's WSL machine")
@@
+@EXACT
 def test_a_hand_off_is_regenerated_bit_for_bit(tmp_path):
@@
+@EXACT
 @pytest.mark.parametrize("name", sorted(UNLOAD_SETS))
 def test_an_unload_set_redraws_to_its_digest(name):
```

`tests/test_v42_cell.py`: the test now skips unless every lock's checkpoints are present. This
is narrower than item 2's `runs/` check. It is the same idea as the other checkpoint tests'
`final_model.zip` checks, but read from `configs/cell_locks.yaml`, so outcome A's unload lock
is covered too.

```diff
+def _lock_checkpoints_here() -> bool:
+    """Every lock's checkpoints, which the guard hashes (runs/ is in neither git nor CI)."""
+    for lock in tc.LOCK_TABLE.values():
+        path, _, which = lock["run"].partition("@")
+        for seed in lock["seeds"]:
+            run = ROOT / path.format(seed=seed)
+            names = (f"{which}_model.zip", f"{which}_vecnormalize.pkl")
+            if not all((run / n).exists() for n in names):
+                return False
+    return True
+
+
+@pytest.mark.skipif(not _lock_checkpoints_here(), reason="the locked runs are not here")
 def test_the_final_shifts_are_refused_today():
```

**On the stretch digest.** `unload_stretch_v1` redraws to `453f4d2510a8` on the GitHub runner
but to the committed `95834bbdad81` here. "A set redraws bit for bit" therefore holds on this
machine only. The committed set files (`eval_sets/`) are what evaluation reads, never a redraw,
so no result depends on it. The dev and final unload sets redraw to their digests on the runner
as well.

**Verification** (`nice -n 19`, `OMP_NUM_THREADS=1`, `MUJOCO_GL=egl`):

| where | env | result |
|---|---|---|
| `polypanda_integ`, `runs` present, patch applied (then reverted) | no `CI` | `test_v42_sets.py` + `test_v42_cell.py`: 44 passed. The 3 changed tests (5 items) all passed. |
| throwaway worktree at 93b8104 + patch, no `runs` | `CI=true` | 39 passed, 5 skipped: 4 `EXACT`, plus 1 "the locked runs are not here" |
| same | no `CI` | 43 passed, 1 skipped (the `EXACT` tests still run locally) |
| same | `ruff check .` | All checks passed |

**Merge check** (three-way, per file; ours = 93b8104 + patch, base = the merge base, theirs =
the branch tip):

- `v42-cell` (50d5bc4): clean. Neither file has changed there since the merge base 658feea.
- `v42-unload-r2` (976a72e): clean. `test_v42_sets.py` is unchanged since 6f61c9e, and
  `test_v42_cell.py` is not on the branch.
- `v42-pick-r2`, `v42-r3-post`, `v42-figures` and `v42-release-prep`: clean.
- `v42-cell-unload-scripted` (D6, outcome B): `test_v42_cell.py` has **4 conflicts with or
  without the patch**. They come from D6's own edits, the same ones rehearsal B resolved in
  fb83a45. The patch's lines merge cleanly just above the conflicted body of
  `test_the_final_shifts_are_refused_today`, so the resolved test keeps its skip.
- The patch on top of rehearsal B's files (f1624b2, base 93b8104): 0 conflicts in both files.

**So neither `v42-cell` nor `v42-unload-r2` needs the same changes to avoid a conflict.** The
fix lives on `v42-integration` alone, and the merges carry it.
