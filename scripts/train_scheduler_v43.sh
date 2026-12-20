#!/bin/bash
# v4.3 phase 3: ONE TRAINING ROUND of the learned scheduler, 3 seeds (docs/v4_3_plan.md 4.5;
# docs/v4_3_tooling.md). Each seed trains through scripts/train.py on the round's committed
# config (configs/cell_scheduler_ppo_<R>.yaml), then its final checkpoint is read on the
# model's development set, paired with the bar (scripts/evaluate_scheduler_dev.py).
#
#   bash scripts/train_scheduler_v43.sh --round r1 --dry-run   # every check; runs nothing
#   bash scripts/train_scheduler_v43.sh --round r1             # launches (detaches itself)
#   bash scripts/train_scheduler_v43.sh --smoke                # the chain on PLACEHOLDER timing
#
# NOT ARMED: a round refuses without the marker $L/GO_<R> (written only on the user's go, after
# v4_3_targets.md is approved and the round's config is committed). RUN ONCE: it refuses if its
# own marker $L/<R>.started or any of its run dirs exists. It also refuses: a dirty tree (src,
# configs, scripts, tests, docs, eval_sets); another scheduler training running; the round's
# checks (scripts/scheduler_round_check.py: the config committed, pure PPO, $STEPS steps, the
# cells from the v4.2 cell lock with decision 8's list and buildable, the targets approved, the
# baselines committed on the same Timing files; round 2 or 3 only if the round before it missed
# on the development set, read from its seeds' dev_*.json in $L: decided by the user on
# 2026-12-19); no /usr/bin/time. Every check runs in the
# foreground; then it writes its marker and re-runs itself detached (setsid -f), which skips the
# checks. Seeds 0, 1 and 2 start 60 s apart (one core each, n_envs 1).
#
# THE MACHINE'S JOB CAP (shared with v4.4, scripts/v43_jobcap.sh): every training and every dev
# evaluation first waits for a slot, fewer than two PolyPanda jobs on the machine (counted by
# polypanda.training.v44_jobs, whichever release started them), so at most two of the round's
# seeds train at once, fewer beside other jobs. A count that cannot be made refuses the round;
# waiting is written to $L/chain.log.
#
# --smoke: the same chain (train, the baselines, the dev evaluator) on the PLACEHOLDER fixtures
# (configs/cell_scheduler_ppo_launch_smoke.yaml: 2,048 steps, seed 0) in $L/smoke_<time>/, in the
# foreground, no marker, no tree check, each step after a job slot. Labelled SMOKE everywhere;
# never a round.
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")/.." && pwd)
L=${V43_TRAIN_LOGDIR:-$HOME/scratch/logs/v43_sched_train}
RUNS=${V43_RUNS_DIR:-$REPO/runs}
PY=${V43_PY:-$REPO/.venv/bin/python}
STEPS=5000000                    # section 5.1's budget; the round's config must say the same
SEEDS="0 1 2"
BASELINES=results/v4/v43_baselines/dev.json
CHILD=${V43_CHILD:-0}
ME="$REPO/scripts/$(basename "$0")"

ROUND=""; DRY=0; SMOKE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --round) ROUND="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
mkdir -p "$L"
cd "$REPO" || exit 1
refuse() { echo "REFUSED: $*"; echo "refused ${ROUND:-smoke}: $* $(date '+%F %T')" >> "$L/chain.log"; exit 1; }
# the machine's job cap (jobcap_*: every training and evaluation below waits for a slot)
source "$REPO/scripts/v43_jobcap.sh"
JOBCAP_LOG="$L/chain.log"

# --- the smoke: the chain on PLACEHOLDER timing ----------------------------------------------------
if [ $SMOKE = 1 ]; then
  [ -n "$ROUND" ] && refuse "--smoke takes no --round"
  n=$(jobcap_count)
  [ "$n" = "?" ] && refuse "the jobs on the machine cannot be counted (polypanda.training.v44_jobs)"
  S="$L/smoke_$(date +%Y%m%d_%H%M%S)_$$"
  mkdir -p "$S"
  echo "SMOKE (PLACEHOLDER timing, not a round) in $S"
  echo "$n jobs on the machine; each step waits for fewer than $JOBCAP_CAP (waiting: $JOBCAP_LOG)"
  N=cell_scheduler_launch_smoke_seed0
  jobcap_run $PY scripts/train.py --config configs/cell_scheduler_ppo_launch_smoke.yaml --seed 0 --name $N \
      --runs-dir "$S/runs" > "$S/$N.log" 2>&1 < /dev/null || { tail -20 "$S/$N.log"; refuse "smoke training failed"; }
  test -e "$S/runs/$N/final_model.zip" || refuse "smoke: no final_model"
  jobcap_run $PY scripts/v43_baselines.py --smoke --timing-files tests/data/placeholder_timing_a.json \
      tests/data/placeholder_timing_b.json --limit 2 --variants s45 v43 \
      --players svf-imm lw-imm srt-imm ect-imm svf-imm-noA svf-imm-noB svf-imm-noC \
      --out "$S/baselines_smoke.json" > "$S/baselines.log" 2>&1 || { tail -20 "$S/baselines.log"; refuse "smoke baselines failed"; }
  jobcap_run $PY scripts/evaluate_scheduler_dev.py "$S/runs/$N" --smoke --baselines "$S/baselines_smoke.json" \
      --spot 2 --out "$S/dev_smoke.json" > "$S/dev.log" 2>&1 || { tail -20 "$S/dev.log"; refuse "smoke dev evaluation failed"; }
  tail -3 "$S/dev.log"
  echo "SMOKE ALL DONE $S"
  exit 0
fi

# --- a round's checks (in the foreground) ------------------------------------------------------------
[ -z "$ROUND" ] && { echo "usage: $0 --round r1|r2|r3 [--dry-run] | --smoke"; exit 2; }
CFG=configs/cell_scheduler_ppo_$ROUND.yaml
if [ "$CHILD" != 1 ]; then
  P=()
  test -e "$L/GO_$ROUND" || P+=("no $L/GO_$ROUND marker (not armed)")
  test -e "$L/$ROUND.started" && P+=("round $ROUND was already launched once ($L/$ROUND.started)")
  for s in $SEEDS; do
    test -e "$RUNS/cell_scheduler_${ROUND}_seed$s" && P+=("run dir cell_scheduler_${ROUND}_seed$s exists")
  done
  pgrep -f "train.py --config configs/cell_scheduler_ppo" > /dev/null && P+=("a scheduler training is running")
  dirty=$(git status --porcelain -- src configs scripts tests docs eval_sets)
  [ -n "$dirty" ] && P+=("the tree is not clean: $(echo $dirty | head -c 300)")
  test -x /usr/bin/time || P+=("no /usr/bin/time")
  checks=$($PY scripts/scheduler_round_check.py --round "$ROUND" --steps $STEPS --dev-dir "$L" 2>&1) || P+=("$checks")
  n=$(jobcap_count)
  [ "$n" = "?" ] && P+=("the jobs on the machine cannot be counted (polypanda.training.v44_jobs)")
  echo "jobs on the machine now: $n (each training and dev evaluation waits for fewer than $JOBCAP_CAP)"
  if [ ${#P[@]} -gt 0 ]; then
    for x in "${P[@]}"; do echo "  - $x"; done
    refuse "round $ROUND: ${#P[@]} check(s) failed"
  fi
  if [ $DRY = 1 ]; then echo "dry run: every check passed; nothing run"; exit 0; fi
  date > "$L/$ROUND.started"
  echo "$ROUND start $(date '+%F %T') git $(git rev-parse --short HEAD)" >> "$L/chain.log"
  setsid -f env V43_CHILD=1 V43_TRAIN_LOGDIR="$L" V43_RUNS_DIR="$RUNS" bash "$ME" --round "$ROUND" \
      > "$L/$ROUND.out" 2>&1 < /dev/null
  echo "launched round $ROUND detached (output $L/$ROUND.out, progress $L/chain.log)"
  exit 0
fi

# --- the detached child: the round ---------------------------------------------------------------------
test -e "$L/$ROUND.started" || exit 1
train_and_dev() {   # $1 seed
  local s=$1 N=cell_scheduler_${ROUND}_seed$1 rc
  echo "$N train start $(date '+%F %T') (once it has a job slot: \"$N train: a job slot\" below)" >> "$L/chain.log"
  JOBCAP_LABEL="$N train" jobcap_run /usr/bin/time -v $PY scripts/train.py --config "$CFG" --seed "$s" --name "$N" \
    --runs-dir "$RUNS" > "$L/$N.log" 2>&1 < /dev/null
  rc=$?
  echo "$N train ended $(date '+%F %T') exit $rc" >> "$L/chain.log"
  test -e "$RUNS/$N/final_model.zip" || { echo "$N NO final_model" >> "$L/chain.log"; return 1; }
  JOBCAP_LABEL="$N dev eval" jobcap_run $PY scripts/evaluate_scheduler_dev.py "$RUNS/$N" --which final \
    --baselines $BASELINES --out "$L/dev_$N.json" > "$L/dev_$N.log" 2>&1 < /dev/null
  echo "$N dev eval exit $? $(date '+%F %T')" >> "$L/chain.log"
}
for s in $SEEDS; do
  train_and_dev "$s" &
  sleep 60
done
wait
echo "$ROUND ALL DONE $(date '+%F %T')" >> "$L/chain.log"
