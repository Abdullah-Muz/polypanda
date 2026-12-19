# v4.4 code notes, tools 4 (NOT pre-registered)

The pre-registration is the rule: `docs/v4_4_preregistration.md` on `v44-candidates`, CANDIDATE at
`c0a39e8`. These notes cover branch `v44-tools4`, cut from `v44-tools3` `8b3a119`. The run order
is in `docs/v4_4_RUN_ORDER.md`.

Nothing was trained, evaluated on reserved seeds or drawn. The tests use stand-ins and throwaway
repos. The physics tests use throwaway seeds only:

- 553100-553101: the rehearsal sets;
- 553300: the pad-window episodes.

## Files

### The lock record (`v44_ledger`)

- **What a LOCK line holds.** Every LOCK line now carries `checkpoints`. For each of seeds 0-2 it
  records:
  - the run `cell_<skill>_r<R>_seed<s>`;
  - the full sha256 of `final_model.zip`, `final_vecnormalize.pkl` and `env_config.yaml`;
  - the training commit and dirty flag from the run's `metadata.yaml`.
- **Refusals.** `refusal` refuses a LOCK line that lacks these records, and one whose run names
  are not the round's.
- **Recording.** `record --kind lock` requires `--skill`, `--round` and `--runs <runs dir>`. It
  computes the records itself and prints them.
- **Checking.** `verify_locked(state, skill, seed, run_dir)` compares the files one by one.
- **Who checks.** These evaluators refuse a learned run whose bytes are not the locked ones:
  - `evaluate_unload_final_v44.py`;
  - `evaluate_place_v44.py` for place v2 on the one-shot sets;
  - `evaluate_chain_v44.py`, newly with `--ledger`. It now also checks section 5's ledger order:
    both locks, then both one-shots.
- **Why.** Section 3 says "the lock commit names each checkpoint". The ledger line is the record,
  and the lock commit holds the reads.

### The one-shot evaluators

- `scripts/evaluate_unload_final_v44.py` now also runs `unload_stretch_v2`:
  - the stretch distribution goes through `ChainRunner(unload_stretch=True)`, which records
    `distribution: stretch`;
  - its presentation seeds come from `unload_stretch_v2/noise_present`;
  - it runs only after the same actor's `unload_final_v2` marker, and before the place one-shot or
    the chain is recorded;
  - it runs once per set and actor;
  - U1 is reported with no bar.
- `scripts/evaluate_place_v44.py`:
  - one-shot sets now take `--ledger` and `--markers`;
  - the order is `place_final_v2` and `place_offcentre_final_v1` after `unload_oneshot` (or after
    unload v2 failed), and `place_stretch_v2` after the same actor's `place_final_v2` and before
    the chain;
  - each run takes a run-once marker before any physics;
  - place v2 must be `@final` and its locked bytes.

### Unload v2 rounds 2 and 3

- **`src/polypanda/environments/cell_unload.py`: `action.grip_pad`** (default `None`, inert).
  - It is round 2's window "along the pads at the camera estimate".
  - When set, a close is blocked (counted as `grip_blocked`) unless the TCP's offset from the
    believed centre (`origin`, the camera's estimate) along the TCP's x axis is within
    ±`grip_pad`.
  - Tests show it is inert at `None` and at a wide value, and that it blocks at 1e-9 m.
- **`src/polypanda/training/unload_v2_later.py`** holds the round 2 and round 3 sheets and checks
  (CLI `check --round R [--ledger]`, `env`, `rows`). Each round is the previous round's committed
  configs (sha256 in the sheet) plus that round's one change.
  - **Round 2:**
    - `action.grip_low` = `grip_low_mm` (at least −5 mm, below round 1's G);
    - `action.grip_pad` = `grip_pad_mm` (over 0);
    - nothing else changes;
    - the values' source rows are committed with their sha256;
    - the source kind must match how the ledger says round 1 ended: `pilot_probes` after a NO-GO
      pilot, `dev` after a NO_LOCK.
  - **Round 3** is a placeholder. It is refused until:
    - its change's fields exist in the env config, meaning the code is committed at `code_commit`,
      an ancestor of HEAD;
    - the env differs from round 2's only in those fields;
    - the user's approval is written;
    - place v2 is locked;
    - section 6 gives its pilot seeds.
  - Templates: `configs/cell_unload_v2_r{2,3}_sheet_TEMPLATE.yaml` and
    `configs/cell_unload_v2_r{2,3}_pilot_gate_TEMPLATE.yaml`.
- **The pilot gate** (`v44_gates.pilot_gate_problems`, and `read_unload_pilot(..., gate=)`).
  - It applies round 1's five items with the gate's run, probes and bars.
  - Its seeds must lie in 783000-789999, A and B must not overlap, and the `approved` line must
    be present.
  - The ledger takes a later round's pilot reading only from `unload-pilot` naming its round.
    Before this change, rounds 2 and 3 were taken from any reading.
- **The probe tools.**
  - `run_unload_v2_pilot_probes.py --round R --gate G`: round R's run, `GO_UNLOAD_V2_R<R>`,
    `configs/cell_unload_v2_r<R>.yaml`, and the gate in `spec.json`.
  - `probe_unload_present.py --gate`.
- **`scripts/launch_unload_v2.sh --round 2|3`** uses that round's files, GO, logs, runs and probes.
  - The checks run through `unload_v2_later check --ledger`.
  - The round's source rows and its base configs must be committed.
  - The ledger's `may` decides whether a step may start.

### Seeds done → lock (`scripts/v44_lock_reads.py`)

- **What it runs:**
  - **place v2:** `place_dev_v2` (v2, script, the v4.2 place at x) and `place_offcentre_dev_v1`
    (v2, script);
  - **unload v2:** `unload_dev_v2` (v2, script), then per seed `check --n 40` against place v2's
    committed rows and the C2 replay for the policy and the script, all through place v2's locked
    run.
- **How it runs them:** niced, `OMP_NUM_THREADS=1`, one at a time, each after a slot under the
  cap. Then `v44_gates place-lock` or `unload-lock`.
- **What it does not do:** it prints the `record --kind lock ... --runs` command and never records.
- **Refusals:**
  - the ledger does not allow the seeds (no GO pilot, already read);
  - for unload: place v2 is not locked, its reads are not committed, or its locked bytes changed;
  - a seed's `final_model.zip` is missing;
  - an output was already written (`--resume` keeps the finished steps).

## Questions for the user (the doc is ambiguous; the clear part is implemented)

1. **Round 2's values.** §4 says they come "from round 1's dev rows / the pilot's probe rows" but
   gives no rule. The sheet's `change.source.rule` is the user's. `unload_v2_later rows` prints
   the rows' distributions (grip belief x and z, the unload-end place) and sets nothing.
2. **"Aimed along the pads at the camera estimate."** This is read as a pad-axis window around the
   camera's estimate: |TCP x offset from `origin`| ≤ `grip_pad`.
   - It could instead mean a shifted aim, which would be a policy or observation change rather
     than a bound.
   - The camera's estimate along the pads is about 0 by construction, so the window is a symmetric
     half-width.
3. **Round 2's pilot gate.** §4 says it is "written before it runs" and gives no content. The
   template proposes round 1's five items and bars on 783000-783329, with `approved` left for the
   user.
4. **Round 3's pilot seeds.** §6 gives none (783000-789999 is "round-2"). Round 3 is refused until
   seeds are assigned.
5. **Round 3's base.** It is read as round 2's configs. If round 2 never ran (for example, round 1
   locked), round 3 does not arise for unload. Should round 3 build on round 1's configs if round
   2 is skipped?
6. **"(then unload_stretch_v2)" and "(then place_stretch_v2)".** These are read strictly, per
   actor:
   - the stretch set runs after the same actor's final set;
   - `unload_stretch_v2` runs before the place one-shot is recorded;
   - `place_stretch_v2` runs before the chain.

   The ledger has no line for the stretch sets, because they are reported only.
7. **The lock record.** It lives in the ledger's LOCK line (full sha256). §3 asks for "sha256
   prefixes" in the lock commit. The user commits the reads and the ledger line together.
8. **The v4.2 comparator's checkpoint** (`run:runs/cell_place_r2_seed<s>@final`, PV1, baseline
   arm). It is not compared against `configs/cell_locks.yaml`'s prefixes here.
9. **Place v2's later rounds.**
   - `launch_place_v2.sh` runs round 1 only.
   - Round 2's change (e2, the release interlock) has no code or sheet.
   - Its pilot seeds (782400-782999) have no tool.
   - The place pilot's probes have no one-command runner like unload's. Step 5 of the run order
     lists them by hand.
10. **The dev reads' processes under the cap.** Each evaluation is one process. The lock reads
    wait for fewer than two jobs and do not reserve a second slot.
