#!/bin/bash
# v4.2 section 6, THE FINAL SHIFTS (docs/v4_2_targets.md, docs/v4_2_cell.md): the named cells of
# configs/v42_cells.yaml on seeds 2001-2006, 30 modules each, every v4.2 condition, svf with
# each cell's visit times from the cell lock. RUN ONCE, after every skill and the cell are locked.
#
#   bash -l scripts/final_cell_v42.sh --dry-run           # every guard of every cell; runs nothing
#   bash -l scripts/final_cell_v42.sh                     # every cell (fair; v42, v41style and the
#                                                         # four leave-one-out cells of seeds 0-2)
#   bash -l scripts/final_cell_v42.sh --cells "fair v42_seed0 ..."   # a subset the lock names
# options:
#   --resume-after-crash   only for a launch that crashed: runs the cells whose result is missing,
#                          never touches one that exists (a crashed job only is rerun)
#
# Guards: a dirty tree; any existing final result (unless --resume-after-crash); MuJoCo unable to
# render with EGL; and, per cell, scripts/run_v42_cell.py --final-shift's: every skill locked
# for every training seed (configs/cell_locks.yaml), the cell binding, every learned slot its
# lock of the cell's training seed (sha256), the cell's visit times the cell lock's (sha256,
# committed), the seeds 2001-2006 and 30 modules, a new result. The whole plan is checked before
# anything runs: one refused cell refuses the launch.
# Memory-aware: before each cell it waits until memory allows its jobs (the machine is shared)
# and runs at most MAX_JOBS shifts at once. Logs in ~/scratch/logs/v42_cell_final/.
set -u
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUTDIR=results/v4/v42_cell/final
LOGDIR=~/scratch/logs/v42_cell_final
SEEDS="2001 2002 2003 2004 2005 2006"
TAG=n30_seeds2001-2002-2003-2004-2005-2006
PER_JOB_GB=2          # a bare dev shift peaks under 1 GB (docs/v4_2_cell.md); margin for policies
RESERVE_GB=3          # left free for the other jobs on the machine
MAX_JOBS=3

RESUME=0; DRY=0; CELLS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cells) CELLS="$2"; shift 2 ;;
    --resume-after-crash) RESUME=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

cd "$REPO" || exit 1
mkdir -p "$LOGDIR"
LOG="$LOGDIR/launcher_$(date +%Y%m%d_%H%M%S)$([ $DRY = 1 ] && echo _dry).log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
[ -z "$CELLS" ] && CELLS=$(uv run python -c "from polypanda.evaluation.v42_cell import cell_names; print(' '.join(cell_names()))")

# --- guards ----------------------------------------------------------------------------------
REFUSED=0
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  say "REFUSED: the tree is dirty (tracked files changed):"; git status --short --untracked-files=no | tee -a "$LOG"; REFUSED=1
fi
existing=$(ls "$OUTDIR"/*.json 2>/dev/null)
if [ -n "$existing" ] && [ $RESUME = 0 ]; then
  say "REFUSED: final-shift results exist (they are run once):"; echo "$existing" | tee -a "$LOG"; REFUSED=1
fi
if ! uv run python -c "import mujoco; r = mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8); r.close()" > /dev/null 2>&1; then
  say "REFUSED: MuJoCo cannot render with MUJOCO_GL=$MUJOCO_GL"; REFUSED=1
fi
say "final shifts at $(git rev-parse HEAD) (branch $(git branch --show-current)); cells: $CELLS"
for c in $CELLS; do
  out="$OUTDIR/${c}_$TAG.json"
  if [ -f "$out" ]; then say "  $c: $out exists, kept (resume)"; continue; fi
  if uv run python scripts/run_v42_cell.py --cell "$c" --seeds $SEEDS --n 30 --final-shift \
       --dry-run --out "$out" >> "$LOG" 2>&1; then
    say "  $c: every check passed -> $out"
  else
    say "  $c: REFUSED (the reasons are in $LOG)"; REFUSED=1
  fi
done
if [ $REFUSED = 1 ]; then say "REFUSED: nothing run"; exit 3; fi
[ $DRY = 1 ] && { say "dry run: every check passed; nothing run"; exit 0; }

wait_for_memory() {   # until (available - reserve) / per job allows at least one job; prints the jobs
  local need=$((PER_JOB_GB + RESERVE_GB)) avail jobs
  while true; do
    avail=$(free -g | awk '/^Mem:/ {print $7}')
    if [ "$avail" -ge "$need" ]; then
      jobs=$(( (avail - RESERVE_GB) / PER_JOB_GB )); [ $jobs -gt $MAX_JOBS ] && jobs=$MAX_JOBS
      echo $jobs; return
    fi
    echo "$(date '+%F %T') waiting for memory: ${avail} GB available, ${need} GB needed" >> "$LOG"
    sleep 120
  done
}

# --- the runs (each cell once; in the foreground) --------------------------------------------
for c in $CELLS; do
  out="$OUTDIR/${c}_$TAG.json"
  [ -f "$out" ] && continue
  jobs=$(wait_for_memory)
  say "START $c with $jobs parallel shifts ($(free -g | awk '/^Mem:/ {print $7}') GB available)"
  t0=$(date +%s)
  uv run python scripts/run_v42_cell.py --cell "$c" --seeds $SEEDS --n 30 --final-shift \
      --jobs "$jobs" --out "$out" > "$LOGDIR/$c.log" 2>&1
  rc=$?
  say "END $c rc=$rc in $(( ($(date +%s) - t0) / 60 )) min (log $LOGDIR/$c.log)"
  tail -3 "$LOGDIR/$c.log" | cut -c1-400 | tee -a "$LOG"
  if [ $rc -ne 0 ] || [ ! -f "$out" ]; then
    say "STOPPED: $c failed; nothing else run. A crashed job only is rerun: --resume-after-crash"; exit 6
  fi
done
say "ALL DONE: $CELLS"
