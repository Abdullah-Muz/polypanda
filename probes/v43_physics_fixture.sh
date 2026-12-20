#!/bin/bash
# v4.3 report tooling: the TEST FIXTURE of physics shift outputs (tests/data/v43_physics/), made
# with scripts/run_v43_cell.py itself on DEVELOPMENT seeds 100-101, 2 modules a shift, NON-BINDING:
# `--candidates` (the unload not locked yet), the PLACEHOLDER visit times
# (tests/data/placeholder_timing_a.json), and for the all-RL cell a PLACEHOLDER-trained scheduler
# (any scheduler run: the training throughput probe's, probes/v43_throughput.py, 45 k steps).
# Not a result: tests of scripts/v43_physics_report.py and scripts/v43_decision_log.py read it.
#
#   bash probes/v43_physics_fixture.sh <scheduler run dir> [out dir]
#
# Under THE MACHINE'S JOB CAP (shared with v4.4, scripts/v43_jobcap.sh): each parallel shift of a
# cell is a job of its own (§17 B2 of the v4.4 text, pending the user's approval). Each cell's
# --jobs is the fewest of 2 (its two seeds), the free slots and the shifts the memory allows
# (jobcap_plan); it takes that many slots at once, and with one slot free its shifts run one at a
# time (the same outputs). With no room it waits (every V43_PLAN_POLL seconds, default 120), except
# while a v4.2 stage runs: then at most one shift beside it, only with 7 GB available, and no
# waiting: it stops (exit 7), the cells already written kept.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
RUN=${1:?usage: $0 <scheduler run dir> [out dir]}
OUT=${2:-$REPO/tests/data/v43_physics}
PY=${V43_PY:-$REPO/.venv/bin/python}
PER_JOB_GB=2
RESERVE_GB=3
WANT=2
PLAN_POLL=${V43_PLAN_POLL:-120}
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source "$REPO/scripts/v43_jobcap.sh"
cd "$REPO"
mkdir -p "$OUT"
for cell in fair v42_seed0 allrl_seed0; do
  extra=()
  [ "$cell" = allrl_seed0 ] && extra=(--scheduler-run "$RUN")
  while true; do
    st=0; jobcap_plan "$WANT" "$PER_JOB_GB" "$RESERVE_GB" || st=$?
    if [ $st = 2 ]; then
      echo "STOPPED before $cell: $JOBCAP_PLAN_WHY. No launcher waits beside a v4.2 stage; nothing started" >&2
      exit 7
    fi
    if [ $st != 0 ]; then
      echo "$(date '+%F %T') $cell waits: $JOBCAP_PLAN_WHY" >&2
      sleep "$PLAN_POLL"; continue
    fi
    echo "$(date '+%F %T') $cell: $JOBCAP_PLAN_JOBS parallel shift(s), $JOBCAP_PLAN_SLOTS job slot(s)" >&2
    rc=0
    JOBCAP_LABEL="$cell" JOBCAP_SLOTS=$JOBCAP_PLAN_SLOTS JOBCAP_NO_WAIT=1 JOBCAP_MIN_AVAIL_MB=$JOBCAP_PLAN_FLOOR_MB \
      jobcap_run nice -n 19 "$PY" scripts/run_v43_cell.py --cell "$cell" --seeds 100 101 --n 2 --candidates \
      --visit-times tests/data/placeholder_timing_a.json "${extra[@]}" --jobs "$JOBCAP_PLAN_JOBS" \
      --out "$OUT/$cell.json" || rc=$?
    if [ $rc = "$JOBCAP_NO_SLOT" ] && [ ! -f "$OUT/$cell.json" ]; then
      if [ $JOBCAP_PLAN_V42 = 1 ]; then
        echo "STOPPED before $cell: the slot found no room beside a v4.2 stage; nothing started" >&2
        exit 7
      fi
      echo "$(date '+%F %T') $cell not started: the slot found no room; planned again" >&2
      sleep "$PLAN_POLL"; continue
    fi
    [ $rc = 0 ] || exit $rc
    break
  done
done
