#!/bin/bash
# v4.2 pick ROUND 3, three seeds (pilot 2 GO, 2026-12-08 13:22): 0 and 1 together, then 2; each 1M
# steps warm from its round-1 final (configs/cell_pick_ppo_r3.yaml, lr decayed linearly to 0), then
# its final checkpoint on cell_pick_dev_v1 (run from the main checkout, which holds runs/).
# Run once: refuses if any run dir or the marker exists.
set -u
export PATH=/home/fwdev/.local/bin:$PATH
export PYTHONUNBUFFERED=1
L=/home/fwdev/scratch/logs/v42_pick_r3; mkdir -p $L
W=/home/fwdev/projects/polypanda_pickr1
M=/home/fwdev/projects/polypanda
for s in 0 1 2; do
  test -e $M/runs/cell_pick_r3_seed$s && { echo "run dir cell_pick_r3_seed$s exists, refusing"; exit 1; }
done
test -e $L/seeds.started && { echo "round-3 seeds already launched once, refusing"; exit 1; }
cd $W || exit 1
test -z "$(git status --porcelain -- src configs scripts probes tests docs)" || { echo "worktree not clean, refusing"; exit 1; }
grep -q 'centre_height_band: \[-2.5, 3.5\]' configs/cell_pick_r3.yaml || { echo "env config lacks the band"; exit 1; }
grep -q '^  time: 0.03$' configs/cell_pick_r3.yaml || { echo "env config lacks the time cost"; exit 1; }
grep -q '^  learning_rate_final: 0.0 ' configs/cell_pick_ppo_r3.yaml || { echo "ppo config lacks the decay"; exit 1; }
date > $L/seeds.started
echo "seeds start $(date '+%F %T') git $(git rev-parse --short HEAD)" >> $L/chain.log

seed_chain() {
  local s=$1 N=cell_pick_r3_seed$1
  echo "seed $s train start $(date '+%F %T')" >> $L/chain.log
  cd $W
  /usr/bin/time -v uv run python scripts/train.py --config configs/cell_pick_ppo_r3.yaml \
    --seed $s --name $N --runs-dir $M/runs > $L/seed$s.log 2>&1 < /dev/null
  local rc=$?
  echo "seed $s train ended $(date '+%F %T') exit $rc" >> $L/chain.log
  test -e $M/runs/$N/final_model.zip || { echo "seed $s NO final_model" >> $L/chain.log; return 1; }
  cd $M
  $W/.venv/bin/python $W/scripts/evaluate_pick_policy_dev.py $M/runs/$N --which final \
    --out $L/dev_seed$s.json > $L/dev_seed$s.log 2>&1 < /dev/null
  rc=$?
  echo "seed $s dev eval exit $rc $(date '+%F %T')" >> $L/chain.log
}

seed_chain 0 &
sleep 60
seed_chain 1 &
wait
seed_chain 2
echo "ALL DONE $(date '+%F %T')" >> $L/chain.log
