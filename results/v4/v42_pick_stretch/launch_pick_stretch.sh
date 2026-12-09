#!/bin/bash
# v4.2 pick STRETCH set cell_pick_stretch_v1 (reported, no bar; approved by the user 2026-12-09),
# after the lock: the script and seeds 0-2, at most 3 at once, under nice, from the main checkout
# with the worktree's .venv. Run once (marker file).
set -u
W=/home/fwdev/projects/polypanda_pickr1; M=/home/fwdev/projects/polypanda
L=/home/fwdev/scratch/logs/v42_pick_stretch; O=$W/results/v4/v42_pick_stretch
mkdir -p $L $O
test -e $L/stretch.started && { echo "already launched once, refusing"; exit 1; }
cd $W || exit 1
test -z "$(git status --porcelain --untracked-files=no)" || { echo "tree not clean"; exit 1; }
test -z "$(git diff --stat c780907 HEAD -- src scripts configs eval_sets)" || { echo "code differs from the lock commit c780907"; exit 1; }
for s in 0 1 2; do
  want=$(.venv/bin/python -c "import yaml;print(' '.join(yaml.safe_load(open('configs/cell_locks.yaml'))['pick']['seeds'][$s]))")
  got="$(sha256sum $M/runs/cell_pick_r3_seed$s/final_model.zip | cut -c1-16) $(sha256sum $M/runs/cell_pick_r3_seed$s/final_vecnormalize.pkl | cut -c1-16)"
  test "$want" = "$got" || { echo "seed $s: $got is not the lock's $want"; exit 1; }
  echo "seed $s sha256 $got = lock" >> $L/chain.log
done
HEAD=$(git rev-parse --short HEAD)
date > $L/stretch.started
echo "stretch start $(date '+%F %T') git $HEAD (code = c780907)" >> $L/chain.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
job() {
  local name=$1; shift
  cd $M
  echo "$name start $(date '+%F %T')" >> $L/chain.log
  /usr/bin/time -v nice -n 10 $W/.venv/bin/python $W/scripts/evaluate_pick_v42.py cell_pick_stretch_v1 \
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
