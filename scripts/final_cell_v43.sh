#!/bin/bash
# v4.3 phase 4, THE PHYSICS SHIFTS (docs/v4_3_plan.md sections 5.2 and 11, decisions 10, 11, 13;
# docs/v4_3_tooling.md). Two phases, each run once, after the scheduler lock and the v4.2 cell
# lock; built on scripts/final_cell_v42.sh's guards.
#
#   bash -l scripts/final_cell_v43.sh --phase dev --dry-run    # every guard; runs nothing
#   bash -l scripts/final_cell_v43.sh --phase dev              # the gap check's development shifts:
#                                                              # allrl_seed0-2 on seeds 100-101
#                                                              # (2 per seed, 6 shifts)
#   bash -l scripts/final_cell_v43.sh --phase final --dry-run
#   bash -l scripts/final_cell_v43.sh --phase final            # the 7 cells (fair; v42_seed0-2 svf;
#                                                              # allrl_seed0-2) x seeds 3001-3006
# options:
#   --cells "..."          a subset of the phase's cells
#   --resume-after-crash   only for a launch that crashed: runs the cells whose result is missing
#
# Guards: a dirty tree; any existing result of the phase (unless --resume-after-crash); MuJoCo
# unable to render with EGL; the final phase without every development result (the gap check's
# wiring comes first); and, per cell, scripts/run_v43_cell.py's (the final phase: --final-shift:
# every v4.2 guard of the cell, the seeds 3001-3006 and 30 modules, the scheduler the cell's, the
# all-RL cell's scheduler the scheduler lock's run of its seed by sha256 with the lock's Timing
# files the cell lock's; the dev phase: binding cells, the scheduler the lock's, seeds 100-101).
# The whole plan is checked before anything runs: one refused cell refuses the launch.
# Memory-aware, at most MAX_JOBS shifts at once. Logs in ~/scratch/logs/v43_cell_<phase>/.
# THE MACHINE'S JOB CAP (shared with v4.4, scripts/v43_jobcap.sh): each cell is one job (its
# parallel shifts are its workers) and starts only with a slot, fewer than two PolyPanda jobs on the
# machine (counted by polypanda.training.v44_jobs, whichever release started them), and the memory
# above; until then it waits. A count that cannot be made refuses the launch.
set -u
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")/.." && pwd)
PER_JOB_GB=2
RESERVE_GB=3
MAX_JOBS=3
PY=${V43_PY:-$REPO/.venv/bin/python}

PHASE=""; RESUME=0; DRY=0; CELLS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --cells) CELLS="$2"; shift 2 ;;
    --resume-after-crash) RESUME=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$PHASE" in
  dev) SEEDS="100 101"; TAG=n30_seeds100-101; FLAG=""
       [ -z "$CELLS" ] && CELLS="allrl_seed0 allrl_seed1 allrl_seed2" ;;
  final) SEEDS="3001 3002 3003 3004 3005 3006"; TAG=n30_seeds3001-3002-3003-3004-3005-3006
         FLAG="--final-shift"
         [ -z "$CELLS" ] && CELLS="fair v42_seed0 v42_seed1 v42_seed2 allrl_seed0 allrl_seed1 allrl_seed2" ;;
  *) echo "usage: $0 --phase dev|final [--dry-run] [--cells \"...\"] [--resume-after-crash]"; exit 2 ;;
esac
OUTDIR=results/v4/v43_cell/$PHASE
LOGDIR=${V43_CELL_LOGDIR:-$HOME/scratch/logs/v43_cell_$PHASE}

cd "$REPO" || exit 1
mkdir -p "$LOGDIR"
LOG="$LOGDIR/launcher_$(date +%Y%m%d_%H%M%S)$([ $DRY = 1 ] && echo _dry).log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
# the machine's job cap (jobcap_*: each cell below waits for a slot)
source "$REPO/scripts/v43_jobcap.sh"
JOBCAP_LOG="$LOG"

# --- guards ----------------------------------------------------------------------------------
REFUSED=0
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  say "REFUSED: the tree is dirty (tracked files changed):"; git status --short --untracked-files=no | tee -a "$LOG"; REFUSED=1
fi
existing=$(ls "$OUTDIR"/*.json 2>/dev/null)
if [ -n "$existing" ] && [ $RESUME = 0 ]; then
  say "REFUSED: $PHASE results exist (they are run once):"; echo "$existing" | tee -a "$LOG"; REFUSED=1
fi
if [ "$PHASE" = final ]; then
  for s in 0 1 2; do
    d=results/v4/v43_cell/dev/allrl_seed${s}_n30_seeds100-101.json
    [ -f "$d" ] || { say "REFUSED: no development result $d (the gap check's shifts come first: --phase dev)"; REFUSED=1; }
  done
fi
if ! $PY -c "import mujoco; r = mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8); r.close()" > /dev/null 2>&1; then
  say "REFUSED: MuJoCo cannot render with MUJOCO_GL=$MUJOCO_GL"; REFUSED=1
fi
n=$(jobcap_count)
if [ "$n" = "?" ]; then
  say "REFUSED: the jobs on the machine cannot be counted (polypanda.training.v44_jobs)"; REFUSED=1
else
  say "jobs on the machine now: $n (each cell waits for fewer than $JOBCAP_CAP)"
fi
say "v4.3 $PHASE shifts at $(git rev-parse HEAD) (branch $(git branch --show-current)); cells: $CELLS"
for c in $CELLS; do
  out="$OUTDIR/${c}_$TAG.json"
  if [ -f "$out" ]; then say "  $c: $out exists, kept (resume)"; continue; fi
  if $PY scripts/run_v43_cell.py --cell "$c" --seeds $SEEDS --n 30 $FLAG --dry-run --out "$out" >> "$LOG" 2>&1; then
    if [ "$PHASE" = dev ] && grep -q "NON-BINDING" <(tail -20 "$LOG"); then
      say "  $c: REFUSED (a development shift of this launcher runs the locks only)"; REFUSED=1
    else
      say "  $c: every check passed -> $out"
    fi
  else
    say "  $c: REFUSED (the reasons are in $LOG)"; REFUSED=1
  fi
done
if [ $REFUSED = 1 ]; then say "REFUSED: nothing run"; exit 3; fi
[ $DRY = 1 ] && { say "dry run: every check passed; nothing run"; exit 0; }

wait_for_memory() {   # and a job slot seen (no lock: jobcap_run below takes the slot under the
                      # machine's lock, with this memory floor); prints the parallel shifts
  local need=$((PER_JOB_GB + RESERVE_GB)) avail jobs n
  while true; do
    avail=$(free -g | awk '/^Mem:/ {print $7}')
    n=$(jobcap_count)
    if [ "$avail" -ge "$need" ] && jobcap_fits "$n"; then
      jobs=$(( (avail - RESERVE_GB) / PER_JOB_GB )); [ $jobs -gt $MAX_JOBS ] && jobs=$MAX_JOBS
      echo $jobs; return
    fi
    echo "$(date '+%F %T') waiting for memory and a job slot: ${avail} GB available, ${need} GB needed; $n jobs on the machine, at most $JOBCAP_CAP at once" >> "$LOG"
    sleep 120
  done
}

# --- the runs (each cell once; in the foreground) --------------------------------------------
for c in $CELLS; do
  out="$OUTDIR/${c}_$TAG.json"
  [ -f "$out" ] && continue
  jobs=$(wait_for_memory)
  say "START $c with $jobs parallel shifts (once it has the job slot)"
  t0=$(date +%s)
  JOBCAP_LABEL="$c" JOBCAP_MIN_AVAIL_MB=$(( (PER_JOB_GB + RESERVE_GB) * 1024 )) \
    jobcap_run $PY scripts/run_v43_cell.py --cell "$c" --seeds $SEEDS --n 30 $FLAG --jobs "$jobs" --out "$out" > "$LOGDIR/$c.log" 2>&1
  rc=$?
  say "END $c rc=$rc in $(( ($(date +%s) - t0) / 60 )) min (log $LOGDIR/$c.log)"
  tail -3 "$LOGDIR/$c.log" | cut -c1-400 | tee -a "$LOG"
  if [ $rc -ne 0 ] || [ ! -f "$out" ]; then
    say "STOPPED: $c failed; nothing else run. A crashed job only is rerun: --resume-after-crash"; exit 6
  fi
done
say "ALL DONE ($PHASE): $CELLS"
