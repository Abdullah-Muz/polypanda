# v4.3 video: the full-process video's pipeline

*Branch `v43-video` (from v43-eval 88c8197), 2026-12-10. Code, tests and a smoke film only: **the video of [v4_3_plan.md](v4_3_plan.md) section 9 has not been rendered** (it needs the v4.2 cell lock and the scheduler lock). The smoke film uses stand-ins and says so on every frame. Nothing here trained anything or ran a final or stretch set.*

## 1. How to render

```
# the video of section 9 (all-RL cell of training seed 0 beside the fair scripted cell,
# development seed 100, 30 modules), once the v4.2 cell lock and the scheduler lock exist:
MUJOCO_GL=egl nice -n 19 uv run --group media python scripts/render_cell_video.py --verify
#   optional: --check-against results/v4/v43_cell/dev/allrl_seed0_n30_seeds100-101.json
#   (the filmed shift must have the gap check's own shift's fingerprint)

# put a film together again from its takes (captions, timeline; no physics):
uv run --group media python scripts/render_cell_video.py --compose-only <out>.json
```

`uv sync --group media` once (imageio and imageio-ffmpeg; the ffmpeg binary comes with the wheel). Output: `<out>` (MP4, default `~/scratch/v43_video/<cell>_seed<S>_n<n>_vs_<baseline>.mp4`), `<out>.json` (the takes: every slot's actor and lock with sha256, the scheduler and its lock, the visit times and sha256, the git state, the fingerprints and the checks, the timings) and `<out>_takes/` (per shift: the raw frames, `overview.mp4` and `featured.mp4`, their records `frames.json`, and run_shift's result `shift.json`).

**What the film shows** (plan section 9; `visualization/cell_film.py`):

1. a title card: both cells, every slot LEARNED (PPO) with its lock or SCRIPTED (the presentation: "the learned presentation was stopped in v4.2", amendment 1), the scheduler and its lock, any NON-BINDING stand-in;
2. **one module through the cell** (`--featured 0`, the shift's first module, so no module is chosen for looking good): real time while the robot works on it, from each step's own camera (the conveyor and the barcode scanner's image for the fetch and pick; the tester for the door, the insertion and the unload; the vision station with the vision camera's image in the corner for the presentation; the trays and bin for the place); the shift sped up between (its test); beside it the whole cell, the module's journey (each step learned or scripted) and the scheduler's last decision;
3. **the whole shift, sped up** (`--speed 20`), the all-RL cell on the left and the baseline (`--baseline fair`, same seed, same modules) on the right;
4. an end card with each shift's KPIs.

On every frame, per shift: the step's caption (a blue LEARNED (PPO) tag with the lock's run and seed, or an orange SCRIPTED tag; drives, waits and the pneumatic lid's cell signal in grey), the scheduler's last decision (the learned policy's tester with svf's choice beside it, "(differs)" when they differ; a rule's choice for svf), a running count (judged, judged per hour, not tested), operator interventions as they happen, and the **timeline** (each tester's state, the robot's work coloured learned or scripted, the decisions, red where the policy chose other than svf). The learned scheduler's panel shows at each decision the three testers' states (a running test's time left) and the policy's probability per tester (computed afterwards from the logged observation: `evaluation/v43_video.action_probs`). A non-binding film carries a red NON-BINDING banner on every view.

## 2. The guard: what it needs from the locks

`evaluation/v43_video.plan_take` resolves each filmed cell exactly as `scripts/run_v43_cell.py` does and refuses (every reason at once) before any physics:

| Input | Read from | Binding film (default) | Non-binding film (`--non-binding`) |
|---|---|---|---|
| each learned slot (pick, insertion, door, unload, place) | `configs/cell_locks.yaml` (the lock of the cell's training seed) | every skill a v4.2 cell learns locked for every seed (`v42_cell.missing_locks`), each slot its lock (sha256) | an unlocked skill's candidate (`--candidates`), named; a learned slot whose checkpoint is not its lock's is **refused** |
| svf's and the policy's visit times | the **v4.2 cell lock**: `configs/v42_cells.yaml` `cell_lock.visit_times`, the cell's `{file, sha256}` | present, the file's sha256 the lock's, fitted for the cell from binding shifts (`v42_cell.visit_times_problems`) | another file (`--visit-times`), named; the lock's file with another sha256 is **refused** |
| the all-RL cell's scheduler | the **scheduler lock**: `configs/scheduler_locks.yaml` `scheduler` | the entry well formed (`v43_lock.entry_problems`), the run of the cell's training seed, its final checkpoint's sha256, task and observation schema the lock's, the lock's `timings` the cell lock's sha256 (`v43_cell.scheduler_problems`) | a candidate run (`--scheduler-run`), or the stand-in (`--stand-in-scheduler svf`: svf read off the observation through the policy path, captioned "STAND-IN ... NOT learned"); the lock's run with another sha256 is **refused** |
| the seed | | a v4.3 development seed, 100-119 (`v43_cell.dev_seed_problems`): never 3001-3006, 2001-2006, 1001-1006 or 1-99 | the same |
| the tree, the environment | git, `MUJOCO_GL` | clean; `MUJOCO_GL=egl` | `MUJOCO_GL=egl` |

So **from the v4.2 cell lock** the video needs exactly what the physics shifts need (`docs/v4_3_tooling.md` section 9): the `cell_lock.visit_times` entries of `v42_seed0` (the all-RL cell's believed times; the policy's observation) and `fair` (the baseline's svf), and `configs/cell_locks.yaml` entries for every skill a v4.2 cell learns (today the unload is missing), with their run directories under `runs/`. **From the scheduler lock** it needs the `scheduler` entry (run with `{seed}` and `@final`, task, observation schema, the seeds' sha256 prefixes, the evaluation cells' Timing sha256) and the run of training seed 0 under `runs/`. Nothing else; with those in place, `render_cell_video.py --verify` renders the section 9 video with no new code.

## 3. A filmed shift is the shift

The recorder (`visualization/cell_video.FilmRecorder`, hooked through `run_shift(recorder=...)`, off by default) only reads: it wraps the controller's activity log and its per-control-step tick (as the v4.3-dev scaffolding did), renders through its **own** renderers, and puts the model's visual settings (off-screen buffer size) back the moment its rendering context is made, so the cell's own cameras (the scanner, the vision camera, whose images decide the inspection) get the context they would have had. Tests (`tests/test_render_cell_video.py`):

- the v4.2 fair cell's 3-module reference shift (development seed 4, `tests/data/v43_reference_shifts.json`, recorded before v4.3 touched the controller), **filmed, has the reference fingerprint**, with every camera used (conveyor, tester, vision station with the vision camera's image, output);
- the same shift through the policy path (the stand-in scheduler), filmed and unfilmed: the same fingerprint and the same decision log, and the reference's;
- the script end to end with `--verify` (each shift run again unfilmed in its own process; the video is refused if a fingerprint differs) and `--compose-only`.

`--verify` doubles the physics; `--check-against` the gap check's development result of the same cell and seed costs nothing extra.

## 4. Offscreen rendering in WSL

**EGL works with no new package**: MuJoCo 3.16 with `MUJOCO_GL=egl` renders through Mesa's EGL (`libegl-mesa0`, `libgl1-mesa-dri` 25.2.8, installed) on **llvmpipe**, the CPU rasteriser (WSL has no GPU for EGL here). OSMesa (`MUJOCO_GL=osmesa`) fails: `libosmesa6` is not installed; it is not needed, and nothing was installed.

Software rendering is slow for this scene (1,190 geoms, 4 lights with 4096 shadow maps). Measured at 960 × 540 on one thread: about 1.7 s a frame with shadows, reflections and 4× antialiasing; **about 0.18 s with none of them** (and the same at 640 × 360: the cost is the scene, not the pixels). The film renders without shadows and reflections (the cell's own inspection cameras render the same way), which also reads more clearly. The script sets `LP_NUM_THREADS=1` (llvmpipe's threads) so each process uses one core; `--jobs` (at most 4) runs the takes side by side.

## 5. Render time

Measured on the smoke film (section 7): 960 x 540 per view (the video 1920 x 752), 20 fps, x20, one thread per process, `nice -n 19`, beside other work (load about 6 on 16 cores):

| | Simulated | Physics | Rendering | Frames | Wall |
|---|---|---|---|---|---|
| all-RL cell (learned pick, insertion, door, place; stand-ins), filmed | 244 s | 86 s | 383 s | 244 grid + 1,389 real-time | 469 s |
| the same shift unfilmed (`--verify`) | 244 s | 100 s | | | 100 s |
| fair scripted cell, filmed | 273 s | 94 s | 76 s | 274 grid | 170 s |
| the same shift unfilmed (`--verify`) | 273 s | 100 s | | | 100 s |
| putting the film together (1,844 frames of 1920 x 752) | | | | | 69 s |
| **the whole command** (`--verify --jobs 4`) | | | | | **9 min 54 s** (1,160 CPU-s) |

Rendering costs about **0.24 s a frame** (one llvmpipe thread; the scene, not the pixels), composing about 0.04 s a frame. A frame of the sped-up shift is one simulated second (x20 at 20 fps), and the real-time module is 20 frames a simulated second.

**For the section 9 video** (30 modules, about 1,300-1,500 simulated seconds, about 15 min of physics a shift, `docs/v4_2_cell.md` section 5): per shift about 1,400 grid frames (about 6 min of rendering), plus the featured module's real-time frames (its own work, typically 60-150 simulated seconds: 1,200-3,000 frames, 5-12 min; capped at 300 simulated seconds, `FilmRecorder.max_featured_s`). So the all-RL take about **30 min**, the fair take about 21 min, side by side; `--verify` adds two unfilmed shifts (15 min each) in parallel (`--jobs 4`); composing about 3 min. **About 35-40 min wall, about 1.3 CPU-hours**, for a video of about 3-4 minutes. Without `--verify` (using `--check-against` the gap check's own development result instead) about 1 CPU-hour.

## 6. Choices for the user to confirm

1. **The filmed shift: development seed 100, 30 modules, the all-RL cell of training seed 0 beside the fair cell** (the defaults). Seed 100 is the first v4.3 development seed and the gap check's first shift, so `--check-against` its development result checks the film for free. Decision 12 fixes training seed 0; the plan leaves the development seed open.
2. **The featured module is the shift's first (`--featured 0`)**, declared, not chosen; if its run goes wrong the film shows that (the smoke film's module 0 jammed in the learned insertion and was cleared by an operator; section 7). The alternative, the first module that gets through, would be a choice made after seeing the shift.
3. **No shadows, reflections or antialiasing** (0.24 s a frame instead of about 1.7 s; it also reads more clearly). The film's own renderers only; the cell's inspection cameras render as they always do.
4. **The policy's probability per tester** is the sum over its two actions (load preferences), which in the physics cell mean the same (no retest buffer, G1).
5. **The decisions overlay is a panel** with the last decision (testers' states, the policy's probabilities, svf's choice), not a pause at each decision.
6. **Outputs go to `~/scratch/v43_video/`**, not into git (MP4s of tens of MB); `<out>.json` records the takes, locks, sha256s and fingerprints.
7. **A binding film needs a clean tree** (as the binding physics runs) and `--verify` is opt-in (it doubles the physics).

## 7. The smoke film (non-binding)

```
MUJOCO_GL=egl nice -n 19 uv run python scripts/render_cell_video.py --non-binding --candidates \
    --visit-times results/v4/v43_headroom/timing_scripted.json --stand-in-scheduler svf \
    --seed 110 --n 4 --verify --jobs 4 --out ~/scratch/v43_video/sample_allrl_seed0_seed110_n4_vs_fair.mp4
```

`~/scratch/v43_video/sample_allrl_seed0_seed110_n4_vs_fair.mp4` (12.8 MB, 92 s, 1920 x 752): v4.3 development seed 110, 4 modules. Left, the v4.2 cell of training seed 0 with the locked v4.1 and v4.2 skills (pick `cell_pick_r3`, insertion `insertion_ppo_r2`, door `door_v3_ppo_r3`, place `cell_place_r2`, all seed 0, sha256 checked) and three stand-ins named on every frame: the unload scripted (`compliant`; not locked yet), the visit times of the headroom check's fit (no cell lock yet), and the **stand-in scheduler** (svf read off the observation through `scheduler="policy"`, captioned NOT learned; no scheduler lock yet). Right, the fair scripted cell with svf on the same visit times. **Both shifts filmed and unfilmed have the same fingerprint** (all-RL `c5bd68bbc75395d9`, fair `e6f104114eafce7a`). The all-RL shift: 3 of 4 judged in 244 s (module 0 jammed in the learned insertion into the pneumatic tester and was cleared by an operator; the film shows it); the fair shift: 4 of 4 in 273 s. A development film of stand-ins: not a result.

`~/scratch/v43_video/sample_allrl_seed0_seed110_n4_vs_fair_featured1.mp4`: the same shifts with `--featured 1`, to show the real-time unload, presentation (vision camera inset) and place cameras that module 0's jam cut short (a smoke check of the cameras; the section 9 film keeps `--featured 0`). Same fingerprints as above (the film does not move the shift); 13.4 MB, 74 s; 7 min 24 s wall with `--jobs 2`, no `--verify`. The presentation's camera (`cell_views` "inspect") would gain from a closer framing on the held module; the cameras are one dict, changed and re-rendered with no physics change.
