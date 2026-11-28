#!/bin/bash
# v4.1 Part III, THE FINAL SHIFTS (docs/v4_1_targets.md): the scripted cell (feel_v2 door, frozen
# search insertion) and the learned cell (the locked door and insertion policies) on the final
# shifts' seeds 1001-1006, 30 modules each, the planned testers, 45 s tests, RUN ONCE.
#
#   bash -l scripts/final_cell_v41.sh --policy-seed S      # one pre-declared training seed (0, 1 or 2)
#   bash -l scripts/final_cell_v41.sh --all-policy-seeds   # each of the three seeds on all six shifts (3x the learned cost)
# options:
#   --with-straight-down   also the all-straight-down cell (feel_v2 door), the targets' naive reference
#   --resume-after-crash   only for a launch that crashed: runs the cells whose result file is
#                          missing, never touches one that exists (a crashed job only is rerun)
#   --dry-run              check the guards and print the plan, run nothing
#
# Guards: refuses without a seed decision; refuses a dirty tree (tracked files; every result
# records its commit); refuses if any final-shift result exists (unless --resume-after-crash);
# refuses if a locked run's files are missing, and run_test_cell.py --final-shift refuses them if
# they are not the locks' (sha256 prefixes), a seed outside 1001-1006, or an existing result.
# Memory-aware: before each cell it waits until enough memory is available for its jobs (another
# project shares the machine) and runs at most 3 shifts at once. Everything runs in the
# foreground; logs in ~/scratch/logs/v41_cell_final/.
set -u
# Rendering (the scanner and vision cameras): offscreen EGL, not the X server. Two dev runs under
# X died at once on "XIO: fatal IO error 22 ... X server :0" and hung their pools; EGL renders
# were checked bit-identical to X's (images, inspections, and a whole 30-module shift's records).
# The committed dev shifts ran: scripted and learned seed 0 under X, learned seeds 1 and 2 under
# EGL. Every final shift uses EGL.
export MUJOCO_GL=egl
REPO=~/projects/polypanda
OUTDIR=results/v4/test_cell/v41_cell_final
LOGDIR=~/scratch/logs/v41_cell_final
SEEDS="1001 1002 1003 1004 1005 1006"
TAG=n30_seeds1001-1002-1003-1004-1005-1006
PER_JOB_GB=2          # measured peak RSS of one dressed shift process is about 1 GB; margin
RESERVE_GB=3          # left free for the other project
MAX_JOBS=3

POLICY_SEEDS=""; RESUME=0; DRY=0; STRAIGHT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --policy-seed) POLICY_SEEDS="$2"; shift 2 ;;
    --all-policy-seeds) POLICY_SEEDS="0 1 2"; shift ;;
    --resume-after-crash) RESUME=1; shift ;;
    --with-straight-down) STRAIGHT=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$POLICY_SEEDS" in
  0|1|2|"0 1 2") ;;
  *) echo "REFUSED: the seed decision is needed: --policy-seed 0|1|2 or --all-policy-seeds"; exit 2 ;;
esac

cd "$REPO" || exit 1
mkdir -p "$LOGDIR"
LOG="$LOGDIR/launcher_$(date +%Y%m%d_%H%M%S).log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

# --- guards ----------------------------------------------------------------------------------
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  say "REFUSED: the tree is dirty (tracked files changed):"; git status --short --untracked-files=no | tee -a "$LOG"; exit 3
fi
COMMIT=$(git rev-parse HEAD)
CELLS="scripted"
for s in $POLICY_SEEDS; do CELLS="$CELLS learned_seed$s"; done
[ $STRAIGHT = 1 ] && CELLS="$CELLS straight_down"
existing=$(ls "$OUTDIR"/*.json 2>/dev/null)
if [ -n "$existing" ] && [ $RESUME = 0 ]; then
  say "REFUSED: final-shift results exist (they are run once):"; echo "$existing" | tee -a "$LOG"; exit 4
fi
for s in $POLICY_SEEDS; do
  for f in runs/door_v3_ppo_r3_seed$s/final_model.zip runs/door_v3_ppo_r3_seed$s/final_vecnormalize.pkl \
           runs/insertion_ppo_r2_seed$s/final_model.zip runs/insertion_ppo_r2_seed$s/final_vecnormalize.pkl; do
    [ -f "$f" ] || { say "REFUSED: $f is missing"; exit 5; }
  done
done
say "final shifts at $COMMIT (branch $(git branch --show-current)); cells: $CELLS; policy seeds: $POLICY_SEEDS; MUJOCO_GL=$MUJOCO_GL"
if ! uv run python -c "import mujoco; r = mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8); r.close()" > /dev/null 2>&1; then
  say "REFUSED: MuJoCo cannot render with MUJOCO_GL=$MUJOCO_GL"; exit 7
fi

args_of() {   # the run_test_cell.py arguments of a cell
  case "$1" in
    scripted) echo "--door feel_v2 --insertion search" ;;
    straight_down) echo "--door feel_v2 --insertion straight_down" ;;
    learned_seed*) echo "--learned ${1#learned_seed}" ;;
  esac
}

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

# --- the plan --------------------------------------------------------------------------------
for c in $CELLS; do
  out="$OUTDIR/${c}_planned_$TAG.json"
  if [ -f "$out" ]; then say "  $c: $out exists, kept (resume)"; else say "  $c: run_test_cell.py $(args_of $c) -> $out"; fi
done
[ $DRY = 1 ] && { say "dry run: nothing run"; exit 0; }

# --- the runs (each cell once; in the foreground) --------------------------------------------
for c in $CELLS; do
  out="$OUTDIR/${c}_planned_$TAG.json"
  [ -f "$out" ] && continue
  jobs=$(wait_for_memory)
  say "START $c with $jobs parallel shifts ($(free -g | awk '/^Mem:/ {print $7}') GB available)"
  t0=$(date +%s)
  uv run python scripts/run_test_cell.py --n 30 --seeds $SEEDS --testers planned --cycle-s 45 \
      $(args_of $c) --final-shift --jobs "$jobs" --out "$out" > "$LOGDIR/$c.log" 2>&1
  rc=$?
  say "END $c rc=$rc in $(( ($(date +%s) - t0) / 60 )) min (log $LOGDIR/$c.log)"
  tail -3 "$LOGDIR/$c.log" | cut -c1-400 | tee -a "$LOG"
  if [ $rc -ne 0 ] || [ ! -f "$out" ]; then
    say "STOPPED: $c failed; nothing else run. A crashed job only is rerun: --resume-after-crash"; exit 6
  fi
done
say "ALL DONE: $CELLS"
