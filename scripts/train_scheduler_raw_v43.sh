#!/bin/bash
# v4.3 phase 3: THE RAW-OBSERVATION ABLATION of a training round (docs/v4_3_plan.md decision 5:
# one seed, no bar; docs/v4_3_training_readiness.md section 5). One seed (0) trains through
# scripts/train.py on the ablation's committed config (configs/cell_scheduler_raw_ppo_<R>.yaml:
# round R's PPO run, task cell_scheduler_raw, env configs/cell_scheduler_raw_v1.yaml without the
# expected visit times), then the checkpoint round R is judged on (its final one, or from
# round 2b the averaged policy, scripts/average_scheduler_checkpoints.py) is read on the model's development set
# (scripts/evaluate_scheduler_dev.py: a reading beside the round's, reported, never judged).
#
#   bash scripts/train_scheduler_raw_v43.sh --round r1 --dry-run   # every check; runs nothing
#   bash scripts/train_scheduler_raw_v43.sh --round r1             # launches (detaches itself)
#
# NOT ARMED: refuses without its own marker $L/GO_raw_<R> (written only on the user's go; the
# round's $L/GO_<R> does not arm it). RUN ONCE: it refuses if its marker $L/raw_<R>.started or
# its run dir exists. It also refuses: a dirty tree (src, configs, scripts, tests, docs,
# eval_sets); another raw ablation training running; no /usr/bin/time; and every reason of
# scripts/scheduler_round_check.py --raw --round R --steps $STEPS: every check of round R itself
# (its config committed, pure PPO, $STEPS steps, the cells from the v4.2 cell lock and buildable,
# the targets approved, the baselines committed on the same Timing files), R the round the
# scheduler lock names (the lock must exist: the ablation runs against the locked round, decided
# by the user on 2026-12-11, guarded since 2026-12-19), and the ablation's config committed, task
# cell_scheduler_raw, from scratch (no init_from: the same 5 M steps even if round R warm-started,
# the budget difference disclosed; 2026-12-19), every other PPO setting round R's, its env config
# committed with visit_features false and every other setting the round's env config's, and
# building on the v4.2 cell lock. Every check runs in the foreground; then it writes its marker
# and re-runs itself detached (setsid -f), which skips the checks. It can run beside a round
# (one core; the round launcher's check for a running scheduler training does not match it),
# within THE MACHINE'S JOB CAP (shared with v4.4, scripts/v43_jobcap.sh): the training and the dev
# evaluation each first wait for a slot, fewer than two PolyPanda jobs on the machine (counted by
# polypanda.training.v44_jobs, a round's seeds included). A count that cannot be made refuses the
# launch; waiting is written to $L/chain.log.
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")/.." && pwd)
L=${V43_TRAIN_LOGDIR:-$HOME/scratch/logs/v43_sched_train}
RUNS=${V43_RUNS_DIR:-$REPO/runs}
PY=${V43_PY:-$REPO/.venv/bin/python}
STEPS=5000000                    # section 5.1's budget; the round's config must say the same
SEED=0                           # decision 5: one seed
BASELINES=results/v4/v43_baselines/dev.json
CHILD=${V43_CHILD:-0}
ME="$REPO/scripts/$(basename "$0")"

ROUND=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --round) ROUND="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -z "$ROUND" ] && { echo "usage: $0 --round r1|r2b|r3 [--dry-run]"; exit 2; }
mkdir -p "$L"
cd "$REPO" || exit 1
refuse() { echo "REFUSED: $*"; echo "refused raw_$ROUND: $* $(date '+%F %T')" >> "$L/chain.log"; exit 1; }
CFG=configs/cell_scheduler_raw_ppo_$ROUND.yaml
N=cell_scheduler_raw_${ROUND}_seed$SEED
# the machine's job cap (jobcap_*: the training and the evaluation below wait for a slot)
source "$REPO/scripts/v43_jobcap.sh"
JOBCAP_LOG="$L/chain.log"
WHICH=$($PY -c "import sys; from polypanda.scheduling.v43_lock import judged_checkpoint as j; print(j(sys.argv[1]))" "$ROUND") \
  || refuse "round $ROUND: its judged checkpoint is not known"

# --- the checks (in the foreground) ----------------------------------------------------------------
if [ "$CHILD" != 1 ]; then
  P=()
  test -e "$L/GO_raw_$ROUND" || P+=("no $L/GO_raw_$ROUND marker (not armed; GO_$ROUND arms the round only)")
  test -e "$L/raw_$ROUND.started" && P+=("the raw ablation of $ROUND was already launched once ($L/raw_$ROUND.started)")
  test -e "$RUNS/$N" && P+=("run dir $N exists")
  pgrep -f "train.py --config configs/cell_scheduler_raw_ppo" > /dev/null && P+=("a raw ablation training is running")
  dirty=$(git status --porcelain -- src configs scripts tests docs eval_sets)
  [ -n "$dirty" ] && P+=("the tree is not clean: $(echo $dirty | head -c 300)")
  test -x /usr/bin/time || P+=("no /usr/bin/time")
  checks=$($PY scripts/scheduler_round_check.py --raw --round "$ROUND" --steps $STEPS 2>&1) || P+=("$checks")
  n=$(jobcap_count)
  [ "$n" = "?" ] && P+=("the jobs on the machine cannot be counted (polypanda.training.v44_jobs)")
  echo "jobs on the machine now: $n (the training and the dev evaluation wait for fewer than $JOBCAP_CAP)"
  if [ ${#P[@]} -gt 0 ]; then
    for x in "${P[@]}"; do echo "  - $x"; done
    refuse "the raw ablation of $ROUND: ${#P[@]} check(s) failed"
  fi
  # the budget difference if round R warm-started (2026-12-19: disclosed beside the reading)
  note=$(echo "$checks" | grep '^DISCLOSE' || true)
  [ -n "$note" ] && { echo "$note"; echo "raw_$ROUND $note $(date '+%F %T')" >> "$L/chain.log"; }
  if [ $DRY = 1 ]; then echo "dry run: every check passed; nothing run"; exit 0; fi
  date > "$L/raw_$ROUND.started"
  echo "raw_$ROUND start $(date '+%F %T') git $(git rev-parse --short HEAD)" >> "$L/chain.log"
  setsid -f env V43_CHILD=1 V43_TRAIN_LOGDIR="$L" V43_RUNS_DIR="$RUNS" bash "$ME" --round "$ROUND" \
      > "$L/raw_$ROUND.out" 2>&1 < /dev/null
  echo "launched the raw ablation of $ROUND detached (output $L/raw_$ROUND.out, progress $L/chain.log)"
  exit 0
fi

# --- the detached child: one seed, then its dev reading ---------------------------------------------
test -e "$L/raw_$ROUND.started" || exit 1
echo "$N train start $(date '+%F %T') (once it has a job slot: \"$N train: a job slot\" below)" >> "$L/chain.log"
JOBCAP_LABEL="$N train" jobcap_run /usr/bin/time -v $PY scripts/train.py --config "$CFG" --seed $SEED --name "$N" \
  --runs-dir "$RUNS" > "$L/$N.log" 2>&1 < /dev/null
rc=$?
echo "$N train ended $(date '+%F %T') exit $rc" >> "$L/chain.log"
test -e "$RUNS/$N/final_model.zip" || { echo "$N NO final_model" >> "$L/chain.log"; exit 1; }
if [ "$WHICH" = averaged ]; then
  $PY scripts/average_scheduler_checkpoints.py "$RUNS/$N" > "$L/average_$N.log" 2>&1 < /dev/null \
    || { echo "$N NO averaged policy ($L/average_$N.log)" >> "$L/chain.log"; exit 1; }
fi
JOBCAP_LABEL="$N dev eval" jobcap_run $PY scripts/evaluate_scheduler_dev.py "$RUNS/$N" --which "$WHICH" \
  --baselines $BASELINES --out "$L/dev_$N.json" > "$L/dev_$N.log" 2>&1 < /dev/null
echo "$N dev eval exit $? $(date '+%F %T')" >> "$L/chain.log"
echo "raw_$ROUND ALL DONE $(date '+%F %T')" >> "$L/chain.log"
