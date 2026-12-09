#!/bin/bash
# v4.2 pick ROUND 3's pilot 2 (docs/v4_2_pick_r3.md section 6): seed 1 from its round-1 final, 1M
# steps, the learning rate decayed linearly to 0 (configs/cell_pick_ppo_r3.yaml at 18a858b, run
# cell_pick_r3_pilot2_seed1); then round 1's seed 1 final and every checkpoint (100k-900k, final)
# on the probe stream (from the main checkout, which holds runs/), then the unchanged gate
# (probes/pk3_pilot_gate.py). Run once: refuses if the run dir or the marker exists.
set -u
export PATH=/home/fwdev/.local/bin:$PATH
export PYTHONUNBUFFERED=1
L=/home/fwdev/scratch/logs/v42_pick_r3; mkdir -p $L
W=/home/fwdev/projects/polypanda_pickr1
M=/home/fwdev/projects/polypanda
N=cell_pick_r3_pilot2_seed1
test -e $M/runs/$N && { echo "run dir $N exists, refusing"; exit 1; }
test -e $L/pilot2.started && { echo "round-3 pilot 2 already launched once, refusing"; exit 1; }
cd $W || exit 1
test -z "$(git status --porcelain -- src configs scripts probes tests docs results)" || { echo "worktree not clean, refusing"; exit 1; }
grep -q 'centre_height_band: \[-2.5, 3.5\]' configs/cell_pick_r3.yaml || { echo "env config lacks the band"; exit 1; }
grep -q '^  time: 0.03$' configs/cell_pick_r3.yaml || { echo "env config lacks the time cost"; exit 1; }
grep -q '^  learning_rate_final: 0.0 ' configs/cell_pick_ppo_r3.yaml || { echo "ppo config lacks the decay"; exit 1; }
date > $L/pilot2.started
echo "r3 pilot2 start $(date '+%F %T') git $(git rev-parse --short HEAD)" >> $L/chain.log
/usr/bin/time -v uv run python scripts/train.py --config configs/cell_pick_ppo_r3.yaml \
  --seed 1 --name $N --runs-dir $M/runs > $L/pilot2.log 2>&1 < /dev/null
rc=$?
echo "r3 pilot2 train ended $(date '+%F %T') exit $rc" >> $L/chain.log
test -e $M/runs/$N/final_model.zip || { echo "pilot2 NO final_model" >> $L/chain.log; exit 1; }
cd $M
P=$W/.venv/bin/python; S=$W/probes/pk2_pilot_reading.py; R=$M/runs/$N; B=$M/runs/cell_pick_r1_seed1
( $P $S $B@final $R@100000 $R@200000 $R@300000 --out $L/reading2_a.json > $L/reading2_a.log 2>&1; echo "reading2 a exit $? $(date '+%F %T')" >> $L/chain.log ) &
( $P $S $R@400000 $R@500000 $R@600000 $R@700000 --out $L/reading2_b.json > $L/reading2_b.log 2>&1; echo "reading2 b exit $? $(date '+%F %T')" >> $L/chain.log ) &
( $P $S $R@800000 $R@900000 $R@final --out $L/reading2_c.json > $L/reading2_c.log 2>&1; echo "reading2 c exit $? $(date '+%F %T')" >> $L/chain.log ) &
wait
$P $W/probes/pk3_pilot_gate.py $L/reading2_a.json $L/reading2_b.json $L/reading2_c.json > $L/gate2.txt 2>&1
echo "gate2 exit $? $(tail -n 1 $L/gate2.txt)" >> $L/chain.log
echo "PILOT2 DONE $(date '+%F %T')" >> $L/chain.log
