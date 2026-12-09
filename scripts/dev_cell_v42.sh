#!/bin/bash
# v4.2 section 6, the DEVELOPMENT shifts that fix each cell's svf visit times (docs/v4_2_cell.md):
# per cell, its fitting shifts under lw (default seeds 4 5 6, 30 modules), the fit
# (scripts/fit_cell_visit_times.py -> results/v4/v42_cell/visit_times/<cell>.json), then one svf
# check shift with the fitted times (default seed 7; reported, not tuned on). Never a final shift.
#
#   bash -l scripts/dev_cell_v42.sh --cells "fair v41style_seed0 v41style_seed1 v41style_seed2"
#   bash -l scripts/dev_cell_v42.sh                       # every cell (needs every skill locked)
# options:
#   --fit-seeds "4 5 6"  --check-seed 7  --n 30
#   --candidates         non-binding stand-ins for skills not locked (a smoke; never for the lock)
#   --dry-run            print the plan and check each cell's runner, run nothing
# Resumable: a result or fit that exists is kept. Memory-aware as the final launcher (at most
# MAX_JOBS shifts at once). Logs in ~/scratch/logs/v42_cell_dev/.
set -u
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")/.." && pwd)
DEV=results/v4/v42_cell/dev
VT=results/v4/v42_cell/visit_times
LOGDIR=~/scratch/logs/v42_cell_dev
PER_JOB_GB=2; RESERVE_GB=3; MAX_JOBS=3
CELLS=""; FIT="4 5 6"; CHECK=7; N=30; CAND=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cells) CELLS="$2"; shift 2 ;;
    --fit-seeds) FIT="$2"; shift 2 ;;
    --check-seed) CHECK="$2"; shift 2 ;;
    --n) N="$2"; shift 2 ;;
    --candidates) CAND="--candidates"; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
cd "$REPO" || exit 1
mkdir -p "$LOGDIR" "$DEV" "$VT"
LOG="$LOGDIR/dev_$(date +%Y%m%d_%H%M%S).log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
[ -z "$CELLS" ] && CELLS=$(uv run python -c "from polypanda.evaluation.v42_cell import cell_names; print(' '.join(cell_names()))")
TAG=$(echo $FIT | tr ' ' '-')

wait_for_memory() {
  local need=$((PER_JOB_GB + RESERVE_GB)) avail jobs
  while true; do
    avail=$(free -g | awk '/^Mem:/ {print $7}')
    if [ "$avail" -ge "$need" ]; then
      jobs=$(( (avail - RESERVE_GB) / PER_JOB_GB )); [ $jobs -gt $MAX_JOBS ] && jobs=$MAX_JOBS
      echo $jobs; return
    fi
    echo "$(date '+%F %T') waiting for memory: ${avail} GB available" >> "$LOG"; sleep 120
  done
}

say "dev shifts at $(git rev-parse --short HEAD)$([ -n "$(git status --porcelain --untracked-files=no)" ] && echo ' (DIRTY)'); cells: $CELLS; fit seeds $FIT, check seed $CHECK, n $N $CAND"
for c in $CELLS; do
  fitres="$DEV/${c}_lw_n${N}_seeds${TAG}.json"; vt="$VT/${c}.json"; chk="$DEV/${c}_n${N}_seeds${CHECK}.json"
  if [ $DRY = 1 ]; then
    uv run python scripts/run_v42_cell.py --cell "$c" --seeds $FIT --n $N --scheduler lw $CAND \
        --dry-run --out "$fitres" >> "$LOG" 2>&1 && say "  $c: ok -> $fitres, $vt, $chk" \
        || say "  $c: REFUSED (see $LOG)"
    continue
  fi
  if [ ! -f "$fitres" ]; then
    jobs=$(wait_for_memory); say "START $c fitting shifts ($jobs at once)"
    uv run python scripts/run_v42_cell.py --cell "$c" --seeds $FIT --n $N --scheduler lw $CAND \
        --jobs "$jobs" --out "$fitres" > "$LOGDIR/${c}_lw.log" 2>&1 || { say "FAILED $c (log $LOGDIR/${c}_lw.log)"; continue; }
    tail -2 "$LOGDIR/${c}_lw.log" | tee -a "$LOG"
  fi
  if [ ! -f "$vt" ]; then
    uv run python scripts/fit_cell_visit_times.py --cell "$c" --results "$fitres" --out "$vt" 2>&1 | tee -a "$LOG"
    [ -f "$vt" ] || { say "FIT REFUSED $c"; continue; }
  fi
  if [ ! -f "$chk" ]; then
    jobs=$(wait_for_memory); say "START $c svf check shift"
    uv run python scripts/run_v42_cell.py --cell "$c" --seeds $CHECK --n $N $CAND \
        --visit-times "$vt" --out "$chk" > "$LOGDIR/${c}_svf.log" 2>&1 || { say "FAILED $c svf (log $LOGDIR/${c}_svf.log)"; continue; }
    tail -2 "$LOGDIR/${c}_svf.log" | tee -a "$LOG"
  fi
done
say "done: $CELLS"
