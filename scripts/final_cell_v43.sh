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
#   --resume-after-crash   only for a launch that crashed: runs the cells whose result is missing,
#                          at the commit the kept results record
#
# ONE COMMIT for a phase's cells: scripts/v43_physics_report.py refuses cells that record different
# commits, so a kept result of another commit than HEAD refuses the resume, and a HEAD that moves
# while the launcher runs stops it before the next cell (exit 8), before any shift is spent.
#
# Guards: a dirty tree; any existing result of the phase (unless --resume-after-crash); MuJoCo
# unable to render with EGL; the final phase without every development result (the gap check's
# wiring comes first); and, per cell, scripts/run_v43_cell.py's (the final phase: --final-shift:
# every v4.2 guard of the cell, the seeds 3001-3006 and 30 modules, the scheduler the cell's, the
# all-RL cell's scheduler the scheduler lock's run of its seed by sha256 with the lock's Timing
# files the cell lock's; the dev phase: binding cells, the scheduler the lock's, seeds 100-101).
# The whole plan is checked before anything runs: one refused cell refuses the launch.
# Memory-aware, at most MAX_JOBS shifts asked for at once. Logs in ~/scratch/logs/v43_cell_<phase>/.
# THE MACHINE'S JOB CAP (shared with v4.4, scripts/v43_jobcap.sh; counted by
# polypanda.training.v44_jobs, whichever release started the jobs): each parallel shift of a cell is
# a job of its own (§17 B2 of the v4.4 text, pending the user's approval). Before each cell,
# jobcap_plan sets its --jobs: the fewest of MAX_JOBS (and the phase's shifts), the free slots and
# the shifts the memory allows, so never more than the cap (2); with one slot free the cell's
# shifts run one at a time. The cell takes that many slots at once under the shared lock
# (`slot --slots N --no-wait`, with the memory floor); a slot found taken is planned again. With no
# slot or memory it waits (every PLAN_POLL seconds), except while a v4.2 stage runs: then at most
# one shift beside it, only with 7 GB available, and no waiting: the launcher stops (exit 7) and
# keeps the results so far (rerun later with --resume-after-crash if any exists). The seeds and the
# outputs are the same at every --jobs. A count that cannot be made refuses the launch.
set -u
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")/.." && pwd)
PER_JOB_GB=2
RESERVE_GB=3
MAX_JOBS=3
PLAN_POLL=${V43_PLAN_POLL:-120}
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

HEAD0=$(git rev-parse HEAD)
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
  say "jobs on the machine now: $n (each parallel shift is a job; at most $JOBCAP_CAP at once)"
fi
say "v4.3 $PHASE shifts at $(git rev-parse HEAD) (branch $(git branch --show-current)); cells: $CELLS"
for c in $CELLS; do
  out="$OUTDIR/${c}_$TAG.json"
  if [ -f "$out" ]; then
    at=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['git']['commit'])" "$out" 2> /dev/null)
    if [ "$at" = "$HEAD0" ]; then
      say "  $c: $out exists, kept (resume)"
    else
      say "  $c: REFUSED ($out records commit ${at:-?}, HEAD is $HEAD0: a phase's cells run at one commit; resume at that commit)"; REFUSED=1
    fi
    continue
  fi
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

# The shifts a cell asks for: MAX_JOBS, never more than the phase's shifts (the runner forks at
# most one per seed). jobcap_plan lowers it to the free slots and the memory, cell by cell.
WANT=$MAX_JOBS
NSHIFTS=$(wc -w <<< "$SEEDS"); [ "$NSHIFTS" -lt $WANT ] && WANT=$NSHIFTS

stop_beside_v42() {   # $1 the cell not started, $2 why: no launcher waits beside a v4.2 stage
  say "STOPPED before $1: $2. No launcher waits beside a v4.2 stage: nothing started, the results so far kept; rerun when there is room (with --resume-after-crash if a result of this phase exists)"
  exit 7
}

# --- the runs (each cell once; in the foreground) --------------------------------------------
for c in $CELLS; do
  out="$OUTDIR/${c}_$TAG.json"
  [ -f "$out" ] && continue
  while true; do
    st=0; jobcap_plan "$WANT" "$PER_JOB_GB" "$RESERVE_GB" || st=$?
    if [ $st = 2 ]; then stop_beside_v42 "$c" "$JOBCAP_PLAN_WHY"; fi
    if [ $st != 0 ]; then
      echo "$(date '+%F %T') $c waits: $JOBCAP_PLAN_WHY" >> "$LOG"
      sleep "$PLAN_POLL"; continue
    fi
    jobs=$JOBCAP_PLAN_JOBS
    if [ "$(git rev-parse HEAD)" != "$HEAD0" ]; then
      say "STOPPED before $c: HEAD moved from $HEAD0 (a phase's cells run at one commit): go back to it, then --resume-after-crash"; exit 8
    fi
    say "START $c with $jobs parallel shift(s) of $NSHIFTS ($JOBCAP_PLAN_SLOTS job slot(s), $(( JOBCAP_PLAN_FLOOR_MB / 1024 )) GB available needed$([ $JOBCAP_PLAN_V42 = 1 ] && echo '; beside a v4.2 stage'))"
    t0=$(date +%s)
    JOBCAP_LABEL="$c" JOBCAP_SLOTS=$JOBCAP_PLAN_SLOTS JOBCAP_NO_WAIT=1 JOBCAP_MIN_AVAIL_MB=$JOBCAP_PLAN_FLOOR_MB \
      jobcap_run $PY scripts/run_v43_cell.py --cell "$c" --seeds $SEEDS --n 30 $FLAG --jobs "$jobs" --out "$out" > "$LOGDIR/$c.log" 2>&1
    rc=$?
    if [ $rc = "$JOBCAP_NO_SLOT" ] && [ ! -s "$LOGDIR/$c.log" ] && [ ! -f "$out" ]; then
      # nothing started: the slot found the room taken under the lock (its line is in $LOG)
      if [ $JOBCAP_PLAN_V42 = 1 ]; then stop_beside_v42 "$c" "the slot found no room"; fi
      say "  $c not started: the slot found no room; planned again in $PLAN_POLL s"
      sleep "$PLAN_POLL"; continue
    fi
    break
  done
  say "END $c rc=$rc in $(( ($(date +%s) - t0) / 60 )) min (log $LOGDIR/$c.log)"
  tail -3 "$LOGDIR/$c.log" | cut -c1-400 | tee -a "$LOG"
  if [ $rc -ne 0 ] || [ ! -f "$out" ]; then
    say "STOPPED: $c failed; nothing else run. A crashed job only is rerun: --resume-after-crash"; exit 6
  fi
done
say "ALL DONE ($PHASE): $CELLS"
