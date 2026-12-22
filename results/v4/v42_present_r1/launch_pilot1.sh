#!/bin/bash
# v4.2 presentation ROUND 1's pilot (docs/v4_2_present_r1.md section 3, branch v42-present-env):
# seed 0 of configs/cell_present_ppo_r1.yaml, 500k steps, run cell_present_r1_pilot_seed0 in main's
# runs/, from the worktree ~/projects/polypanda_present with ITS OWN venv; then the reading on 200
# training-stream probe episodes (probes/pr1_reading.py, seed 300000: the script, 450k, final).
# Never an evaluation set. Run once: refuses if the run dir or the marker exists, or the worktree
# is not clean.
set -u
export PATH=/home/fwdev/.local/bin:$PATH
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/fwdev/scratch/logs/v42_present_r1; mkdir -p $L
W=/home/fwdev/projects/polypanda_present
M=/home/fwdev/projects/polypanda
N=cell_present_r1_pilot_seed0
P=$W/.venv/bin/python
test -e $M/runs/$N && { echo "run dir $N exists, refusing"; exit 1; }
test -e $L/pilot.started && { echo "present r1 pilot already launched once, refusing"; exit 1; }
cd $W || exit 1
test -z "$(git status --porcelain -- src configs scripts probes tests docs results data eval_sets)" || { echo "worktree not clean, refusing"; exit 1; }
grep -q '^total_timesteps: 500000$' configs/cell_present_ppo_r1.yaml || { echo "ppo config not 500k"; exit 1; }
grep -q '^torch_threads: 1$' configs/cell_present_ppo_r1.yaml || { echo "ppo config lacks torch_threads 1"; exit 1; }
grep -q '^n_envs: 4$' configs/cell_present_ppo_r1.yaml || { echo "ppo config not 4 envs"; exit 1; }
grep -q '^train_stretch: true$' configs/cell_present_r1.yaml || { echo "env config lacks train_stretch"; exit 1; }
grep -q '^fast_scripts: true$' configs/cell_present_r1.yaml || { echo "env config lacks fast_scripts"; exit 1; }
date > $L/pilot.started
echo "pilot start $(date '+%F %T') git $(git rev-parse --short HEAD) python $P" >> $L/chain.log
/usr/bin/time -v $P scripts/train.py --config configs/cell_present_ppo_r1.yaml \
  --seed 0 --name $N --runs-dir $M/runs > $L/pilot.log 2>&1 < /dev/null
rc=$?
echo "pilot train ended $(date '+%F %T') exit $rc" >> $L/chain.log
test -e $M/runs/$N/final_model.zip || { echo "pilot NO final_model" >> $L/chain.log; exit 1; }
R=$M/runs/$N
$P probes/pr1_reading.py $R@450000 $R@final --n 200 --seed 300000 \
  --out $L/reading.json > $L/reading.log 2>&1 < /dev/null
echo "reading exit $? $(date '+%F %T')" >> $L/chain.log
echo "PILOT DONE $(date '+%F %T')" >> $L/chain.log
