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
# Each cell's shifts are one job under THE MACHINE'S JOB CAP (shared with v4.4,
# scripts/v43_jobcap.sh): it waits for a slot, fewer than two PolyPanda jobs on the machine.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
RUN=${1:?usage: $0 <scheduler run dir> [out dir]}
OUT=${2:-$REPO/tests/data/v43_physics}
PY=${V43_PY:-$REPO/.venv/bin/python}
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source "$REPO/scripts/v43_jobcap.sh"
cd "$REPO"
mkdir -p "$OUT"
for cell in fair v42_seed0 allrl_seed0; do
  extra=()
  [ "$cell" = allrl_seed0 ] && extra=(--scheduler-run "$RUN")
  jobcap_run nice -n 19 "$PY" scripts/run_v43_cell.py --cell "$cell" --seeds 100 101 --n 2 --candidates \
      --visit-times tests/data/placeholder_timing_a.json "${extra[@]}" --jobs 2 \
      --out "$OUT/$cell.json"
done
