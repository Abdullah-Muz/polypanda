#!/bin/bash
# v4.2 presentation ROUND 1's PILOT 3 on the twice-amended env (docs/v4_2_present_r1.md section 10;
# docs/v4_2_present_env.md section 12, branch v42-present-env): seed 0 of
# configs/cell_present_ppo_r1.yaml, 500k steps, run cell_present_r1_pilot3_seed0 in main's runs/,
# from the worktree ~/projects/polypanda_present with ITS OWN venv; then the reading on the same
# 200 training-stream probe episodes as pilots 1-2 (probes/pr1_reading.py, seed 300000: the script,
# 450k, final). Never an evaluation set. Run once: refuses if the run dir or the marker exists,
# if pilot 2's reading has not finished, or if the worktree is not clean or lacks amendment 2.
set -u
export PATH=/home/fwdev/.local/bin:$PATH
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/fwdev/scratch/logs/v42_present_r1; mkdir -p $L
W=/home/fwdev/projects/polypanda_present
M=/home/fwdev/projects/polypanda
N=cell_present_r1_pilot3_seed0
P=$W/.venv/bin/python
test -e $M/runs/$N && { echo "run dir $N exists, refusing"; exit 1; }
test -e $L/pilot3.started && { echo "present r1 pilot 3 already launched once, refusing"; exit 1; }
grep -q "PILOT2 DONE" $L/chain2.log || { echo "pilot 2's chain has not finished, refusing"; exit 1; }
cd $W || exit 1
test -z "$(git status --porcelain -- src configs scripts probes tests docs results data eval_sets)" || { echo "worktree not clean, refusing"; exit 1; }
grep -q 'cell-present-v2-' src/polypanda/environments/cell_present.py || { echo "env not amended (schema v2), refusing"; exit 1; }
grep -q 'max_lead: float | None = 0.25' src/polypanda/environments/cell_present.py || { echo "env lacks amendment 2 (max_lead), refusing"; exit 1; }
grep -q 'budget it leaves unused' src/polypanda/environments/cell_present.py || { echo "env lacks amendment 2 (failure time), refusing"; exit 1; }
grep -q '^total_timesteps: 500000$' configs/cell_present_ppo_r1.yaml || { echo "ppo config not 500k"; exit 1; }
grep -q '^torch_threads: 1$' configs/cell_present_ppo_r1.yaml || { echo "ppo config lacks torch_threads 1"; exit 1; }
grep -q '^n_envs: 4$' configs/cell_present_ppo_r1.yaml || { echo "ppo config not 4 envs"; exit 1; }
date > $L/pilot3.started
echo "pilot3 start $(date '+%F %T') git $(git rev-parse --short HEAD) python $P" >> $L/chain3.log
/usr/bin/time -v $P scripts/train.py --config configs/cell_present_ppo_r1.yaml \
  --seed 0 --name $N --runs-dir $M/runs > $L/pilot3.log 2>&1 < /dev/null
rc=$?
echo "pilot3 train ended $(date '+%F %T') exit $rc" >> $L/chain3.log
test -e $M/runs/$N/final_model.zip || { echo "pilot3 NO final_model" >> $L/chain3.log; exit 1; }
R=$M/runs/$N
$P probes/pr1_reading.py $R@450000 $R@final --n 200 --seed 300000 \
  --out $L/reading3.json > $L/reading3.log 2>&1 < /dev/null
echo "reading3 exit $? $(date '+%F %T')" >> $L/chain3.log
echo "PILOT3 DONE $(date '+%F %T')" >> $L/chain3.log
