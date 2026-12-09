#!/bin/bash
# v4.2 pick ONE-SHOT on cell_pick_final_v1 (after the lock commit): the script and seeds 0-2, at
# most 3 at once, under nice, from the main checkout with the worktree's .venv. Run once.
set -u
W=/home/fwdev/projects/polypanda_pickr1; M=/home/fwdev/projects/polypanda
L=/home/fwdev/scratch/logs/v42_pick_oneshot; O=$W/results/v4/v42_pick_oneshot
mkdir -p $L $O
test -e $L/oneshot.started && { echo "already launched once, refusing"; exit 1; }
cd $W || exit 1
test -z "$(git status --porcelain --untracked-files=no)" || { echo "tree not clean"; exit 1; }
grep -q '^pick:' configs/cell_locks.yaml || { echo "no pick lock"; exit 1; }
HEAD=$(git rev-parse --short HEAD)
date > $L/oneshot.started
echo "one-shot start $(date '+%F %T') git $HEAD" >> $L/chain.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
job() {
  local name=$1; shift
  cd $M
  echo "$name start $(date '+%F %T')" >> $L/chain.log
  /usr/bin/time -v nice -n 10 $W/.venv/bin/python $W/scripts/evaluate_pick_v42.py cell_pick_final_v1 \
    --one-shot "$@" --out $O/$name.json > $L/$name.log 2>&1 < /dev/null
  echo "$name exit $? $(date '+%F %T')" >> $L/chain.log
}
job script --script &
job seed0 --policy $M/runs/cell_pick_r3_seed0 --seed 0 &
job seed1 --policy $M/runs/cell_pick_r3_seed1 --seed 1 &
wait -n
job seed2 --policy $M/runs/cell_pick_r3_seed2 --seed 2 &
wait
echo "ALL DONE $(date '+%F %T')" >> $L/chain.log
