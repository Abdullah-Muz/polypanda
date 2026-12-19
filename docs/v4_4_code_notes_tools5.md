# v4.4 code notes, tools 5 (NOT pre-registered)

The pre-registration is the rule: `docs/v4_4_preregistration.md` on `v44-candidates`, CANDIDATE at
`c0a39e8`. These notes cover branch `v44-tools5`, cut from `v44-tools4` `7797a23`. The run order
is in `docs/v4_4_RUN_ORDER.md`.

While this branch was built, `v44-candidates` moved to `effdc3c` (§16, the final review; still a
CANDIDATE). Nothing in it changes place v2's rounds, e2 or 782400-782999. §6 now also lists
782174-782199 and 782300-782399 as unassigned. One doc-agreement assertion in
`tests/test_place_v2_launch.py` now accepts §9's new wording, "At most two jobs at once on the
machine", beside the old "At most two processes at once".

Nothing was trained, evaluated on reserved seeds or drawn. The tests use stand-ins and throwaway
repos. The physics tests and the timing smoke use throwaway seeds only:

- 553500-553501: e2's interlock against a believed module;
- 553510-553511: e2 off against e2 wide and narrow, a stand-in policy;
- 554000-554012: the timing smoke behind the run order's estimates.

## Files

### e2, the release interlock over the pocket (place v2 round 2's change)

- **Where.** `src/polypanda/environments/cell_place.py`: `CellPlaceConfig.release_over_pocket`
  (m, default `None`) and `CellPlaceEnv.release_allowed`.
- **What it does.** Over a tray, a release also needs the module believed within this half-width
  of the believed pocket's centre. The check runs along each of the believed tray's axes.
  - The believed module is the TCP plus the env's own in-hand belief, with z unclipped, as the
    height check reads it.
  - The believed pocket is the camera's estimate (`nest_origin`, `nest_R`).
  - The bin's rule is unchanged.
  - It holds in training and evaluation alike: `for_evaluation` keeps it, because it is an
    action-layer rule.
- **Its source.** `docs/v4_2_place_r2.md` section 9 item 1: "the tray's interlock could also
  require the module believed within a few mm of the believed pocket's centre in x and y, as the
  bin's already requires the module over its mouth".
- **Refusals.** A value of 0 or less, or one set while `action.release_window` is off.
- **Off is round 1 exactly** (`tests/test_v44_tools5.py`):
  - the default, `cell_place_r2.yaml` and the place v2 env template all load with `None`;
  - with `None` and with a window too wide to bind (1 m), two stand-in episodes run identically,
    down to the final `qpos`;
  - the interlock refuses off-centre releases on each axis and keeps the height rule;
  - a 1 µm window blocks more releases. On one episode it holds the module to the budget. On the
    other, the stand-in centred the believed module to within 1 µm and released late.

### The later place pilots' seeds (`v44_seeds`)

- **The split.** §3 gives later pilots 782400-782999. Here round 2 takes 782400-782699
  (`PLACE_R2_PILOT`) and round 3 takes 782700-782999 (`PLACE_R3_PILOT`). They replace the single
  "later pilots" entry in `RESERVED`.
- **The layout.** Each round uses round 1's layout from its own first seed
  (`PLACE_PILOT_LAYOUT`, `place_pilot_seeds(rnd)`):

  | Probe | Offset | Episodes |
  |---|---|---|
  | low z | +0 | 100 |
  | corner | +100 | 50 |
  | flipped and other bin | +150 | 24 |
  | 100 fresh | +200 | 100 |

  Round 1's values come out as §3 assigns them (782000, 782100, 782150, 782200).
- **Committed with the configs.** The round sheet carries these seeds, and the checker refuses
  any other.

### Place v2's rounds 2 and 3 (`src/polypanda/training/place_v2_later.py`)

This module mirrors `unload_v2_later.py`.

- **What the round sheet holds** (`configs/cell_place_v2_r{2,3}_sheet_TEMPLATE.yaml`):
  - the base: the previous round's env, PPO and pilot PPO configs, each with its full sha256;
  - the round's three configs: `configs/cell_place_v2_r<R>.yaml`, `_ppo.yaml` and
    `_ppo_pilot.yaml`;
  - the change;
  - the pilot: run, seed 0, steps, gate `section 3`, and the named seeds;
  - the seeds, which train at the pilot's length;
  - the resources.
- **What `check --round R [--ledger L]` refuses:**
  - a marker left;
  - a base file whose sha256 changed;
  - an env that differs from the previous round's beyond the change;
  - a PPO or pilot config that differs beyond the env path (round 3: and its ppo fields);
  - steps that are not the sheet's;
  - seeds that are not `place_pilot_seeds(R)`;
  - a training pool whose digest is no longer round 1's sheet's;
  - a ledger whose place v2 round is not R (section 0: a round only after the previous one
    ended).
- **Round 2:** `change.release_over_pocket_mm` (over 0, the user's) and `change.why`. The env is
  round 1's with `release_over_pocket` set to that value / 1000 and nothing else.
  `print --what env|ppo|pilot` prints each implied config. Copy round 1's comments above them by
  hand.
- **Round 3** is a placeholder. It is refused until:
  - `change.fields` names its fields. Each is `env.<CellPlaceConfig field>` or
    `ppo.<TrainConfig field>`, and ppo fields apply to the PPO and the pilot's config alike. A
    longer run (`ppo.total_timesteps`) is the one §3 names;
  - every field exists, meaning its code is committed at `change.code_commit`, an ancestor of
    HEAD;
  - the configs change only there, and change somewhere;
  - the user's `approval` is written;
  - the ledger is at round 3.

### The pilot gate on a later round (`v44_gates`, `v44_ledger`)

- **`read_pilot(..., gate=)`.** It applies §3's items 1 and 2 on the gate's seeds and the gate's
  length.
  - The gate is the round sheet's `pilot` block (`place_v2_later.pilot_gate`).
  - `place_pilot_gate_problems` checks the gate first.
  - Each probe's recorded `run` must be that round's pilot.
  - The reading now names its `round` and `run`, round 1's included.
- **The ledger.** `event_from_reading` now takes a place pilot reading only for the round it
  names, as it already did for unload.

### The launcher (`scripts/launch_place_v2.sh`)

- **`--round 2|3`.** It uses that round's files, runs `cell_place_v2_r<R>_*`, the GO
  `~/scratch/logs/v44/GO_PLACE_V2_R<R>` (`v44_ledger.go_point`), and the logs
  `~/scratch/logs/v44_place_v2_r<R>/`. Its content check is `place_v2_later check --ledger`.
- **Every round, round 1 included (new):**
  - **The ledger.** The launcher asks `v44_ledger may` for the step. Before, place v2's launcher
    never read the ledger; unload's did.
  - **PYTHONPATH.** Every Python child gets `PYTHONPATH=<repo>/src`, and the launcher checks that
    `polypanda` imports from the checkout. This is the shared-venv gotcha; unload's launcher had
    the fix.
  - **The pilot's probes.** The pilot's chain trains, then runs the probes' runner into
    `<logs>/pilot_probes/`, as unload's does. A `pilot_probes` dir before the pilot is refused.
    The runner and the two probes must be committed.
  - **Dry-run overrides.** `--go` and `--ledger` are new, for dry runs only.
- **Round 1's tests.** Its rig now carries a ledger (bias PASS, drawn) and the probe files. New
  tests cover the ledger refusals and the probes line.

### The pilot probes' runner (`scripts/run_place_v2_pilot_probes.py`)

This script mirrors `run_unload_v2_pilot_probes.py`.

- **The steps:**
  1. the low-z probe (`place_v2_low_z.py`, now with `--round`, which takes the round's seeds);
  2. the flipped-bin probe (`pr1_probe_ckpt.py ... --where fail_bin --flipped yes`);
  3. `v44_gates wrap` with the parameters the gate checks, the run included;
  4. the consistency checks;
  5. `v44_gates pilot` to `reading.json`. Later rounds use the sheet's gate.
- **The consistency checks:** the checkpoint's sha256 is the same before and after, and the run's
  env equals the committed env of its round. Either failing turns a GO or NO-GO into INCOMPLETE,
  with `verdict_as_read` kept.
- **Refusals** (before any physics):
  - a run that is not the round's pilot;
  - the text not approved at HEAD;
  - no GO line `pilot <commit>` at HEAD or an ancestor;
  - the ledger's `may` refusing;
  - two jobs already running (`v44_jobs`);
  - outputs already written. `--resume` keeps the finished probes and reruns a crashed one;
  - a later round's sheet that does not load.
- **What it does not do.** It prints the `record` command and never records. The reported
  probes are not run: the corner, the locked place under Zo, the stochastic and other-bin probes,
  and the 100 fresh.

### `docs/v4_4_RUN_ORDER.md`

- Step 5: the launcher now runs the probes.
- Step 11: place v2's rounds 2 and 3.
- The est. column, with the smoke behind it.

## Questions for the user (the doc is ambiguous; the clear part is implemented)

1. **e2's half-width.** "Within a few mm" is not a number. The round 2 sheet leaves
   `release_over_pocket_mm` as a marker for the user.
   - The check is per axis in the believed tray frame (a square), as the bin's is. A round
     (radial) window would be the other reading.
   - The pocket's clearance is 1 mm, and the camera's pocket error is σ 0.8 mm, clipped at 3 mm.
     A window under about 3 mm would refuse some releases into the true pocket when the camera
     is off.
2. **The condition on e2.** `docs/future_place_tolerance.md` (e2) proposes it "only if (a)'s
   first round shows wall-top releases". §3 and §0 name it as round 2's change without that
   condition. The sheet asks for `change.why` (the failure kinds it answers) but does not gate
   on it. Does round 2 run e2 whatever round 1's failure kinds are?
3. **How 782400-782999 splits between rounds 2 and 3.** §3 says only "fresh ... committed with
   its configs". Here it is 300 each, in round 1's layout. Round 1's 782300-782399 gap stays
   unassigned.
4. **A later round's place pilot gate.** It is read as §3's own gate (items 1 and 2, the same
   bars) on fresh seeds. For unload, §4 says "its pilot gate written before it runs"; for place,
   §3 says nothing.
   - If round 3 is a longer run, the gate's validations go to the new length. "Trays by 500k"
     and "kept from 600k" stay as written.
5. **Round 3's change.** The text names none. The sheet requires the user's approval, as unload's
   round 3 does, though §3 does not ask for it for place. Is approval wanted there?
6. **The ledger for place round 1.** The launcher now refuses a round-1 pilot that the ledger
   does not allow (no bias PASS, not drawn). This is stricter than before and is the rule the
   ledger already encodes.
7. **The reported pilot probes** (the corner, the locked place under Zo, the stochastic and
   other-bin probes, the 100 fresh) have no runner. They are §3's "reported, not gating" and
   §8's "reported regardless".
