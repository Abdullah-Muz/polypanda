#!/bin/bash
# v4.4 place v2, round 1 (and, with --round 2|3, rounds 2 and 3): guarded launcher of the pilot
# (and its probes and gate reading) and the three seeds. Nothing runs until the user approves
# docs/v4_4_preregistration.md (its first line) and a GO marker names the commits (below); the
# text's CANDIDATE banner is refused. Modelled on v4.2's
# (~/scratch/logs/v42_cell_final/launch_cell.sh and the round launchers
# ~/scratch/logs/v42_unload_r3/launch_r3b*_{pilot,seeds}.sh) and on scripts/launch_unload_v2.sh.
# The seeds' dev reads are launched on their own, after (scripts/v44_lock_reads.py).
#
#   scripts/launch_place_v2.sh pilot [--round 1|2|3] [--dry-run] [--nice N]
#   scripts/launch_place_v2.sh seeds [--round 1|2|3] [--dry-run] [--nice N] [--at-once 1|2]
#   scripts/launch_place_v2.sh rerun --run NAME [--round 1|2|3] [--dry-run] [--nice N]
#   [--job-pattern RE ...]  the jobs the cap counts (default: polypanda.training.v44_jobs's, or
#                           $V44_JOB_PATTERNS): trainings, evaluations, probes, cell shifts
#   (--dry-run only: --repo DIR --branch NAME --logs DIR --runs DIR --python PY --mem-gb G
#    --trainings N (or --jobs N: the jobs running) --ps FILE (a `ps -eo pid=,ppid=,args=` listing:
#    the v4.2 rule's) --go FILE --ledger FILE, to rehearse the checks on another tree or machine
#    state)
#
# BESIDE A v4.2 STAGE (v44-code5; the user's rule, as v4.3's scripts/v43_jobcap.sh jobcap_plan on
# v43-train-ready 4e31905; polypanda.training.v44_v42rule): while dev_cell_v42.sh/final_cell_v42.sh
# or a run_v42_cell.py job runs, at most one v4.3/v4.4 job beside it, at least 7 GB available, and
# no launcher left waiting. The checks refuse a launch that would break it (no room now, or
# --at-once 2); the detached part plans each training (and the pilot's probes) when its turn comes
# and, finding no room beside a v4.2 stage, logs it NOT STARTED and stops instead of waiting (start
# it later with `rerun --run NAME`). With no v4.2 stage it waits for a slot as before. Each
# training starts through scripts/v44_slot.sh (the plan, then `v44_jobs.py slot --no-wait`).
#
# rerun (v44-code5; section 0: "a crashed training run is rerun from scratch with the same seed and
# config, logged in its round's doc"; nothing is rerun because of its result): one run of a mode
# launched before (<mode>.started), at the same commit (HEAD = the launch's), the same config and
# seed, from scratch, only if it has no final_model.zip: either crashed (its run dir without
# final_model.zip), crashed before its run dir (no run dir, its last chain event a `train ended
# exit`: train.py died before making it) or never started (its run dir absent: NOT STARTED beside
# a v4.2 stage, or the chain stopped). Needs the GO marker's lines as the mode's, plus one line
# `rerun NAME <40-hex commit: HEAD>` per rerun of NAME (the k-th rerun needs k such lines), no
# place v2 training and no launch of this round running. The crashed run dir is moved aside to
# $RUNS/NAME.crashed<k>; the earlier log, whenever non-empty (its traceback, even with no run
# dir), to $HERE/NAME.crashed<k>.log (crashed) or NAME.before_rerun<k>.log (never started), never
# over an existing file (mv -n; refused if the target exists); both logged in $HERE/reruns.log and
# chain.log; the line for the round's doc is printed (the user's step). A rerun pilot runs its probes after, as the pilot.
#
# pilot: configs/cell_place_v2_ppo_pilot.yaml, seed 0, run cell_place_v2_r1_pilot_seed0; then,
#        once it has its final checkpoint, the pilot's probes and its gate reading
#        (scripts/run_place_v2_pilot_probes.py: the low-z probe, the flipped-bin probe, v44_gates
#        wrap, the consistency checks, v44_gates pilot) into $HERE/pilot_probes/ (tools5; before,
#        the probes were run by hand). The reading is not recorded here: the user records it
#        (v44_ledger record --kind pilot --skill place_v2 --round R) and writes the seeds' GO line
#        only after a GO.
# seeds: configs/cell_place_v2_ppo.yaml, seeds 0, 1, 2, runs cell_place_v2_r1_seed{0,1,2}; with
#        --at-once 2 (default) seeds 0 and 1 together, then 2, as v4.2's rounds; --at-once 1 one by
#        one. Before each run the detached launcher waits for a slot (fewer than 2 jobs on the
#        machine, 3.5 GB a run plus 3 GB free). A job is any training, evaluation, probe or v4.2/
#        v4.3 cell shift (section 9: the machine's cap, shared with v4.3), each counted once
#        (polypanda.training.v44_jobs: Python processes matching the patterns, not their wrappers
#        or workers); before 2026-12-19 only scripts/train.py was counted. The count and the
#        start are one step under the machine's slot lock, shared with v4.3's launchers
#        (`v44_jobs.py slot`: held until the training is on the process list), so a v4.3 and a
#        v4.4 start never both take the last slot (before 2026-12-19 this launcher counted and
#        started without it).
# Logs and markers: ~/scratch/logs/v44_place_v2_r1/ (not a v4.2 directory); runs in
# ~/projects/polypanda/runs/ under names no v4.2 run has.
#
# GO marker: ~/scratch/logs/v44_place_v2_r1/GO_PLACE_V2_R1, written by the user, never by an agent:
#   prereg <40-hex: the commit that last changed docs/v4_4_preregistration.md>
#   pilot  <40-hex: the commit the pilot runs at>
#   seeds  <40-hex: the commit the seeds run at; written only after the pilot's GO is committed>
# Refuses (nothing launched, nothing written) unless: the marker with the prereg line and this
# mode's line; this mode not launched before (<mode>.started; seeds: the pilot launched and done);
# no place v2 training running; the worktree on the branch at exactly the approved commit with a
# clean tracked tree; docs/v4_4_preregistration.md at HEAD, last changed at the marker's prereg
# commit, approved (its first line), no DRAFT or CANDIDATE banner and no marker, and no DRAFT file
# beside it but the one-line "Superseded" pointer; the
# round sheet configs/cell_place_v2_r1.yaml and the configs it names committed and loading (no
# placeholder left; polypanda.training.place_v2_round); the pool committed with the sheet's digest;
# no run dir or log of this round's runs; at most 2 jobs on the machine with this launch's;
# 3.5 GB a run plus 3 GB available; the ledger (~/scratch/logs/v44/ledger.jsonl) lets this step
# start (v44_ledger may: the bias check passed, the sets and the pool drawn, the round the skill's
# current open one, no pilot yet / its pilot recorded GO; tools5, every round). --dry-run prints
# every check and the exact commands, and writes nothing.
#
# Rounds 2 and 3 (--round 2|3; section 0: one change per round, committed before it trains; the
# ledger's round counter decides what may start; section 3: round 2's change is the release
# interlock (e2), round 3's committed before it trains, a later round's pilot on fresh reset seeds
# from 782400-782999 committed with its configs): the same launcher on that round's files
# (polypanda.training.place_v2_later): the sheet configs/cell_place_v2_r<R>_sheet.yaml, the env
# configs/cell_place_v2_r<R>.yaml, the PPO configs/cell_place_v2_r<R>_ppo.yaml and the pilot's
# configs/cell_place_v2_r<R>_ppo_pilot.yaml (the base round's but the round's one change, their
# sha256 recorded; §17 B7: the base is the last round whose pilot was GO, else round 1), all
# committed; round 3 refused until its change's code and the user's
# approval are in. Runs cell_place_v2_r<R>_{pilot_seed0,seed<s>}; GO marker
# ~/scratch/logs/v44/GO_PLACE_V2_R<R> (v44_ledger.go_point); logs ~/scratch/logs/v44_place_v2_r<R>/.
set -u
SELF=$(readlink -f "$0")
REPO=$HOME/projects/polypanda_v44code
BRANCH=v44-code
HERE=""
RUNS=$HOME/projects/polypanda/runs
GO=""
LEDGER=$HOME/scratch/logs/v44/ledger.jsonl
PY_OVERRIDE=""; MEM_OVERRIDE=""; TRAIN_OVERRIDE=""; PS_OVERRIDE=""
MODE=""; DRY=0; NICE=10; ATONCE=2; OVERRIDE=0; JOBPAT=(); RND=1; RERUN=""
# Memory, in MiB (MemAvailable): 3.5 GB a run, the top of v4.2's measured place runs (2.8-3.5 GB
# for the learner, its validation env and 4 env processes of about 0.55 GB: docs/v4_2_place_r1.md
# sections on pilot 1 and the round (v42-integration), the note in configs/cell_place_ppo_r2.yaml,
# and pilot 1's sampled RSS, about 2.8 GB, in ~/scratch/logs/v42_place_pilot/mem.log), plus 3 GB
# kept free, two trainings at once at most, as v4.2's launchers.
PER_RUN_MB=3584; RESERVE_MB=3072; MAX_TRAININGS=2
gb() { awk -v m="$1" 'BEGIN {printf "%.1f", m / 1024}'; }
other_launches() {   # $1 this launch's pid; a `ps -eo pid=,ppid=,args=` listing on stdin: the other
                     # launches of this script in it. This launch is its whole family: the shell
                     # that called it, and its own pipelines' subshells, which until they exec
                     # carry its command line under a pid and a parent that are not $1
  awk -v me="$1" '{ parent[$1] = $2; pid[NR] = $1; line[NR] = $0 }
    END { for (p = me; p > 1 && !(p in above); p = parent[p]) above[p] = 1
          for (i = 1; i <= NR; i++) {
            if (line[i] !~ /launch_place_v2\.sh (pilot|seeds|rerun)( |$)/ || pid[i] in above) continue
            n = 0; for (p = pid[i]; p > 1 && p != me && n < 64; p = parent[p]) n++
            if (p != me) print line[i] } }'
}
PILOT_SEED=0; SEEDS="0 1 2"
PREREG=docs/v4_4_preregistration.md; PREREG_DRAFT=docs/v4_4_preregistration_DRAFT.md
PROBES=scripts/run_place_v2_pilot_probes.py
POOL=data/handoff/cell_place_v2_handoffs_train_v1.json
while [ $# -gt 0 ]; do
  case "$1" in
    pilot|seeds|rerun) MODE=$1; shift ;;
    --run) RERUN=$2; shift 2 ;;
    --ps) PS_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --round) RND=$2; shift 2 ;;
    --go) GO=$2; OVERRIDE=1; shift 2 ;;
    --ledger) LEDGER=$2; OVERRIDE=1; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --nice) NICE=$2; shift 2 ;;
    --at-once) ATONCE=$2; shift 2 ;;
    --repo) REPO=$2; OVERRIDE=1; shift 2 ;;
    --branch) BRANCH=$2; OVERRIDE=1; shift 2 ;;
    --logs) HERE=$2; OVERRIDE=1; shift 2 ;;
    --runs) RUNS=$2; OVERRIDE=1; shift 2 ;;
    --python) PY_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --mem-gb) MEM_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --trainings|--jobs) TRAIN_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --job-pattern) JOBPAT+=(--pattern "$2"); shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -n "$MODE" ] || { echo "usage: launch_place_v2.sh pilot|seeds|rerun [--run NAME] [--round 1|2|3] [--dry-run] [--nice N] [--at-once 1|2]"; exit 2; }
case "$RND" in 1|2|3) ;; *) echo "--round is 1, 2 or 3"; exit 2 ;; esac
if [ "$MODE" = rerun ]; then [ -n "$RERUN" ] || { echo "rerun needs --run NAME"; exit 2; }
elif [ -n "$RERUN" ]; then echo "--run is rerun's"; exit 2; fi
[ -n "$HERE" ] || HERE=$HOME/scratch/logs/v44_place_v2_r$RND
if [ -z "$GO" ]; then   # v44_ledger.go_point: round 1's marker is this launcher's own
  if [ "$RND" = 1 ]; then GO=$HERE/GO_PLACE_V2_R1; else GO=$HOME/scratch/logs/v44/GO_PLACE_V2_R$RND; fi
fi
PILOT_RUN=cell_place_v2_r${RND}_pilot_seed0; SEEDRUN=cell_place_v2_r${RND}_seed
if [ "$RND" = 1 ]; then
  PILOT_CFG=configs/cell_place_v2_ppo_pilot.yaml; SEED_CFG=configs/cell_place_v2_ppo.yaml
  SHEET=configs/cell_place_v2_r1.yaml; ENVF=configs/cell_place_v2.yaml
  TRACKED="$SHEET $ENVF $SEED_CFG $PILOT_CFG $POOL"
else
  PILOT_CFG=configs/cell_place_v2_r${RND}_ppo_pilot.yaml; SEED_CFG=configs/cell_place_v2_r${RND}_ppo.yaml
  SHEET=configs/cell_place_v2_r${RND}_sheet.yaml; ENVF=configs/cell_place_v2_r$RND.yaml
  # round 3's base is round 2's configs or round 1's (§17 B7: the last round whose pilot was GO;
  # the sheet's base.round, checked against the ledger by place_v2_later check): both tracked
  BASE="configs/cell_place_v2.yaml configs/cell_place_v2_ppo.yaml configs/cell_place_v2_ppo_pilot.yaml"
  [ "$RND" = 3 ] && BASE="$BASE configs/cell_place_v2_r2.yaml configs/cell_place_v2_r2_ppo.yaml configs/cell_place_v2_r2_ppo_pilot.yaml"
  TRACKED="$SHEET $ENVF $SEED_CFG $PILOT_CFG $BASE configs/cell_place_v2_r1.yaml $POOL"
fi
TRACKED="$TRACKED $PROBES probes/place_v2_low_z.py probes/pr1_probe_ckpt.py"
CHILD=${V44_PLACE_CHILD:-0}
ORIG=$MODE; RCFG=""; RSEED=""   # rerun: the mode NAME was launched in, its config and seed
if [ "$MODE" = rerun ]; then
  ATONCE=1
  if [ "$RERUN" = "$PILOT_RUN" ]; then ORIG=pilot; RCFG=$PILOT_CFG; RSEED=$PILOT_SEED
  else
    for s in $SEEDS; do [ "$RERUN" = "${SEEDRUN}$s" ] && { ORIG=seeds; RCFG=$SEED_CFG; RSEED=$s; }; done
  fi
  [ "$ORIG" = rerun ] && { echo "rerun --run $RERUN: not one of round $RND's runs ($PILOT_RUN, ${SEEDRUN}{0,1,2})"; exit 2; }
fi
STARTED="$HERE/$ORIG.started"; CHAIN="$HERE/chain.log"
if [ "$MODE" = rerun ]; then RUNNAMES=$RERUN
elif [ "$MODE" = pilot ]; then RUNNAMES=$PILOT_RUN; ATONCE=1
else RUNNAMES=""; for s in $SEEDS; do RUNNAMES="$RUNNAMES ${SEEDRUN}$s"; done; fi

# --- the detached part (after every check and the run-once marker) --------------------------------
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date '+%F %T') $*" >> "$CHAIN"; }
njobs() {       # the jobs on the machine (polypanda.training.v44_jobs; $1 the python); "?" if
  local n       # it cannot count (then no slot is free)
  n=$(cd "$REPO" && PYTHONPATH="$REPO/src" "$1" -m polypanda.training.v44_jobs count \
        "${JOBPAT[@]}" 2> /dev/null | head -1)
  [[ "$n" =~ ^[0-9]+$ ]] && echo "$n" || echo "?"
}
PLAN_WHY=""
# the plan's stdout (never its stderr), eval'd only if every line is a PLAN_*=<shlex-quoted>
# assignment (the review's M2: a Python warning is never run as shell)
PLAN_LINE_RE="^PLAN_[A-Z0-9_]+=([A-Za-z0-9@%+=:,./_-]*|'([^']|'\"'\"')*')\$"
plan_eval() {
  local l
  [ -n "$1" ] || return 1
  while IFS= read -r l; do [[ $l =~ $PLAN_LINE_RE ]] || return 1; done <<< "$1"
  eval "$1"
}
wait_plan() {   # the user's rule and the cap (polypanda.training.v44_v42rule plan): 0 a slot now;
  local out st  # 1 a v4.2 stage runs and there is no room beside it (PLAN_WHY): stop, never wait;
  while :; do   # with no v4.2 stage and no slot, wait (a first wait: slot() plans again itself)
    out=$(cd "$REPO" && PYTHONPATH="$REPO/src" .venv/bin/python -m polypanda.training.v44_v42rule \
            plan --shell --per-mb $PER_RUN_MB --reserve-mb $RESERVE_MB "${JOBPAT[@]}" 2> /dev/null < /dev/null)
    st=$?
    PLAN_STATUS=""; PLAN_WHY="the plan cannot be made (polypanda.training.v44_v42rule)"
    case $st in 0|1|2) plan_eval "$out" || { PLAN_WHY="the plan's output is not PLAN_* assignments"; return 1; } ;; *) return 1 ;; esac
    [ "$PLAN_STATUS" = 0 ] && return 0
    [ "$PLAN_STATUS" = 2 ] && return 1
    log "waiting for a slot: $PLAN_WHY"; sleep 120
  done
}
slot() {        # $1 the label, then the job, run from $REPO: the v4.2 rule, then the machine's slot
  local what=$1  # lock (shared with v4.3; scripts/v44_slot.sh: `v44_jobs.py slot --no-wait`),
  shift          # PER_RUN_MB + RESERVE_MB available (beside a v4.2 stage 7 GB); 75 no slot (the
  #                slot was taken meanwhile: plan again), 76 a v4.2 stage and no room (stop)
  bash scripts/v44_slot.sh --no-wait --python .venv/bin/python --label "$what" --log "$CHAIN" \
    --per-mb $PER_RUN_MB --reserve-mb $RESERVE_MB "${JOBARG[@]}" -- "$@"
}
same_head() { [ "$(git -C "$REPO" rev-parse HEAD)" = "$(awk '{for (i = 1; i < NF; i++) if ($i == "at") print $(i + 1)}' "$STARTED" | head -1)" ]; }
train() {       # $1 config, $2 seed, $3 run name
  local rc
  while :; do
    wait_plan || { log "$3 NOT STARTED: $PLAN_WHY (the user's rule beside a v4.2 stage: no waiting; start it later with: rerun --run $3)"; return 1; }
    same_head || { log "$3 NOT STARTED: HEAD moved since the launch"; return 1; }
    [ -e "$RUNS/$3" ] && { log "$3 NOT STARTED: run dir exists"; return 1; }
    log "$3 train start (once it has the slot: \"$3: a job slot\")"
    ( cd "$REPO" && PYTHONPATH="$REPO/src" slot "$3" nice -n "$NICE" /usr/bin/time -v .venv/bin/python \
        scripts/train.py --config "$1" --seed "$2" --name "$3" --runs-dir "$RUNS" \
        > "$HERE/$3.log" 2>&1 < /dev/null )
    rc=$?
    if [ $rc = 75 ] && [ ! -e "$RUNS/$3" ]; then log "$3: the slot was taken meanwhile; planning again"; sleep 120; continue; fi
    if [ $rc = 76 ] && [ ! -e "$RUNS/$3" ]; then log "$3 NOT STARTED: a v4.2 stage runs and there is no room beside it (start it later with: rerun --run $3)"; return 1; fi
    break
  done
  log "$3 train ended exit $rc"
  [ -e "$RUNS/$3/final_model.zip" ] || { log "$3 NO final_model"; return 1; }
}
probes() {      # the pilot's probes, the consistency checks and its gate reading (the runner is no
  local rc      # job itself: each of its steps plans and takes its own slot, v44_v42rule.run)
  wait_plan || { log "pilot probes NOT STARTED: $PLAN_WHY (the user's rule beside a v4.2 stage; run $PROBES by hand later)"; return 1; }
  same_head || { log "pilot probes NOT STARTED: HEAD moved since the launch"; return 1; }
  log "pilot probes start"
  ( cd "$REPO" && PYTHONPATH="$REPO/src" .venv/bin/python $PROBES --run "$RUNS/$PILOT_RUN" \
      --round "$RND" --out-dir "$HERE/pilot_probes" --nice "$NICE" \
      > "$HERE/pilot_probes.log" 2>&1 < /dev/null )
  rc=$?
  log "pilot probes ended exit $rc (reading: $HERE/pilot_probes/reading.json)"
}
JOBARG=(); for ((k = 1; k < ${#JOBPAT[@]}; k += 2)); do JOBARG+=(--job-pattern "${JOBPAT[$k]}"); done
if [ "$CHILD" = 1 ]; then
  [ $DRY = 0 ] && [ $OVERRIDE = 0 ] && [ -e "$STARTED" ] || { echo "child without its launch"; exit 1; }
  if [ "$MODE" = rerun ]; then
    if [ "$ORIG" = pilot ]; then
      train $RCFG $RSEED $RERUN && { [ -e "$HERE/pilot_probes" ] || probes; }
    else
      train $RCFG $RSEED $RERUN
    fi
    log "RERUN $RERUN DONE"
  elif [ "$MODE" = pilot ]; then
    train $PILOT_CFG $PILOT_SEED $PILOT_RUN && probes
    log "PILOT DONE"
  elif [ "$ATONCE" = 2 ]; then
    train $SEED_CFG 0 ${SEEDRUN}0 &
    sleep 60
    train $SEED_CFG 1 ${SEEDRUN}1 &
    wait
    train $SEED_CFG 2 ${SEEDRUN}2
    log "SEEDS DONE"
  else
    for s in $SEEDS; do train $SEED_CFG $s ${SEEDRUN}$s; done
    log "SEEDS DONE"
  fi
  exit 0
fi

# --- the checks -----------------------------------------------------------------------------------
FAIL=0
CHECKLOG=$(mktemp); trap 'rm -f "$CHECKLOG" "$CHECKLOG.plan"' EXIT   # kept in $HERE only on a launch
say() { echo "$(date '+%F %T') $*" | tee -a "$CHECKLOG"; }
bad() { say "  REFUSE: $*"; FAIL=1; }
ok() { say "  ok: $*"; }
say "place v2 round $RND, $MODE${RERUN:+ $RERUN}$([ $DRY = 1 ] && echo ' (DRY RUN: nothing will be launched or written)'), repo $REPO, branch $BRANCH, logs $HERE, runs $RUNS, GO $GO, ledger $LEDGER"
[ $OVERRIDE = 1 ] && [ $DRY = 0 ] && { say "REFUSED: --repo/--branch/--logs/--runs/--python/--mem-gb/--trainings/--ps/--go/--ledger are for --dry-run only"; exit 3; }
[ "$ATONCE" = 1 ] || [ "$ATONCE" = 2 ] || { say "REFUSED: --at-once is 1 or 2"; exit 3; }
[[ "$NICE" =~ ^[0-9]+$ ]] || { say "REFUSED: --nice is 0-19"; exit 3; }
case "$HERE" in */v42_*|*/v43_*) say "REFUSED: the logs dir $HERE is an earlier release's"; exit 3 ;; esac

# GO marker, run-once
WANT=""; WANT_PR=""; RERUN_K=0; OLDLOG=""
if [ -f "$GO" ]; then
  ok "marker $GO"
  WANT=$(awk -v s="$ORIG" '$1 == s {print $2}' "$GO" | tail -1)
  WANT_PR=$(awk '$1 == "prereg" {print $2}' "$GO" | tail -1)
  [[ "$WANT" =~ ^[0-9a-f]{40}$ ]] && ok "approved $ORIG commit $WANT" || bad "$GO has no line '$ORIG <full 40-hex commit>'"
  [[ "$WANT_PR" =~ ^[0-9a-f]{40}$ ]] && ok "approved pre-registration commit $WANT_PR" \
    || bad "$GO has no line 'prereg <full 40-hex commit>'"
else
  bad "no GO marker $GO (the user writes it; see the header)"
fi
if [ "$MODE" = rerun ]; then   # section 0: a crashed training rerun from scratch, same seed and config
  RERUN_K=$(( $(ls "$HERE/rerun_$RERUN".*.started 2> /dev/null | wc -l) + 1 ))   # this rerun's number
  if [ -e "$STARTED" ]; then ok "$ORIG was launched: $(head -1 "$STARTED")"
  else bad "$ORIG was never launched ($STARTED): a run is rerun only after its launch (start it with '$ORIG')"; fi
  if [ -f "$GO" ]; then
    nrr=$(awk -v r="$RERUN" '$1 == "rerun" && $2 == r && $3 ~ /^[0-9a-f]{40}$/' "$GO" | wc -l)
    rr=$(awk -v r="$RERUN" '$1 == "rerun" && $2 == r {print $3}' "$GO" | tail -1)
    [ "$nrr" -ge "$RERUN_K" ] && ok "the user's GO for rerun $RERUN_K of $RERUN ($nrr 'rerun $RERUN' line(s))" \
      || bad "$GO has $nrr line(s) 'rerun $RERUN <40-hex commit>': rerun $RERUN_K of $RERUN needs $RERUN_K (one per rerun, the user's)"
    if [ -n "$rr" ] && [ -n "$WANT" ] && [ "$rr" != "$WANT" ]; then bad "the GO's rerun line names $rr, not the $ORIG commit $WANT (the same config: the same commit)"; fi
  fi
  if [ -e "$RUNS/$RERUN/final_model.zip" ]; then
    bad "$RUNS/$RERUN/final_model.zip exists: $RERUN finished; nothing is rerun because of its result (section 0)"
  elif [ -e "$RUNS/$RERUN" ]; then
    ok "$RERUN crashed: $RUNS/$RERUN has no final_model.zip ($(grep -E " $RERUN (train ended|NO final_model)" "$CHAIN" 2>/dev/null | tail -1 | cut -c1-120)); moved aside to $RERUN.crashed$RERUN_K at the launch"
    RERUN_STATE=crashed
  else   # no run dir: crashed before train.py made it (its last event a train end), else never started
    last=$(grep -E " $RERUN (train ended exit|NOT STARTED)|RERUN: rerun [0-9]+ of $RERUN \(" "$CHAIN" 2>/dev/null | tail -1)
    case "$last" in
      *" $RERUN train ended exit"*)
        ok "$RERUN crashed before its run dir ($(echo "$last" | cut -c1-120)): started again from scratch"
        RERUN_STATE="crashed before its run dir" ;;
      *)
        ok "$RERUN never started ($(grep -E " $RERUN NOT STARTED" "$CHAIN" 2>/dev/null | tail -1 | cut -c1-160)): started now, as launched"
        RERUN_STATE="never started" ;;
    esac
  fi
  [ -e "$RUNS/$RERUN.crashed$RERUN_K" ] && bad "$RUNS/$RERUN.crashed$RERUN_K exists"
  OLDLOG=""   # the earlier attempt's log (its traceback) is kept, never truncated by the rerun
  if [ -s "$HERE/$RERUN.log" ]; then
    case "$RERUN_STATE" in crashed*) OLDLOG=$HERE/$RERUN.crashed$RERUN_K.log ;; *) OLDLOG=$HERE/$RERUN.before_rerun$RERUN_K.log ;; esac
    [ -e "$OLDLOG" ] && bad "$OLDLOG exists: the earlier log is never overwritten" \
      || ok "its log $HERE/$RERUN.log kept: moved aside to $OLDLOG at the launch"
  fi
  others=$(ps -eo pid=,ppid=,args= | other_launches $$ | head -2)
  [ -z "$others" ] && ok "no launch of place v2 running" || bad "a place v2 launch is running: $(echo "$others" | tr '\n' ';' | cut -c1-200)"
else
  [ -e "$STARTED" ] && bad "already launched once: $STARTED ($(head -1 "$STARTED"))" || ok "$MODE not launched before"
fi
if [ "$ORIG" = seeds ]; then
  [ -e "$HERE/pilot.started" ] && ok "the pilot was launched" || bad "the pilot was never launched ($HERE/pilot.started)"
  grep -q ' PILOT DONE$' "$CHAIN" 2>/dev/null && ok "the pilot's chain is done" || bad "the pilot's chain is not done ($CHAIN)"
  [ -e "$RUNS/$PILOT_RUN/final_model.zip" ] && ok "the pilot's final checkpoint exists" \
    || bad "no $RUNS/$PILOT_RUN/final_model.zip"
fi
if pgrep -f "name cell_place_v2_" > /dev/null; then
  bad "a place v2 training is running: $(pgrep -af 'name cell_place_v2_' | head -2 | tr '\n' ';' | cut -c1-200)"
else ok "no place v2 training running"; fi
if [ $FAIL = 1 ] && [ $DRY = 0 ]; then say "REFUSED: nothing launched (no further checks without the go)"; exit 3; fi

# the tree
if ! cd "$REPO" 2>/dev/null; then say "REFUSED: no worktree $REPO"; exit 3; fi
HEAD=$(git rev-parse HEAD 2>/dev/null) || { say "REFUSED: $REPO is not a git worktree"; exit 3; }
[ "$(git branch --show-current)" = "$BRANCH" ] && ok "on $BRANCH" || bad "the worktree is on '$(git branch --show-current)', not $BRANCH"
if [ -n "$WANT" ]; then
  [ "$HEAD" = "$WANT" ] && ok "HEAD is the approved $ORIG commit" || bad "HEAD $HEAD is not the approved $WANT"
fi
if [ "$MODE" = rerun ] && [ -e "$STARTED" ]; then   # the same config and seed: the launch's commit
  at=$(awk '{for (i = 1; i < NF; i++) if ($i == "at") print $(i + 1)}' "$STARTED" | head -1)
  [ "$HEAD" = "$at" ] && ok "HEAD is the commit $ORIG was launched at" || bad "HEAD $HEAD is not the commit $ORIG was launched at ($at): a rerun runs the same config"
fi
dirty=$(git status --porcelain --untracked-files=no)
[ -z "$dirty" ] && ok "tracked tree clean" || bad "the tree is dirty: $(echo "$dirty" | head -5 | tr '\n' ';')"
if [ -n "$PY_OVERRIDE" ]; then PY=$PY_OVERRIDE; ok "python (dry-run override) $PY"
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python; ok ".venv present"
else PY=""; bad "no .venv (uv sync --frozen first)"; fi
if [ $OVERRIDE = 0 ]; then
  [ -L external ] && [ -L runs ] && ok "external and runs linked" || bad "external or runs is not a link here"
fi
[ -x /usr/bin/time ] && ok "/usr/bin/time" || bad "no /usr/bin/time"
[ -d "$RUNS" ] && ok "runs dir $RUNS" || bad "no runs dir $RUNS"
if [ -n "$PY" ]; then   # the shared .venv may be installed from another checkout's src
  src=$(PYTHONPATH="$REPO/src" "$PY" -c 'import os, polypanda; print(os.path.realpath(os.path.dirname(polypanda.__file__)))' 2>&1)
  [ "$src" = "$(readlink -f "$REPO/src/polypanda")" ] && ok "polypanda from $src" \
    || bad "polypanda imports from $src, not $REPO/src (PYTHONPATH)"
fi

# the pre-registration
if git cat-file -e "HEAD:$PREREG" 2>/dev/null; then
  ok "$PREREG at HEAD"
  PR=$(git log -1 --format=%H HEAD -- "$PREREG")
  if [ -n "$WANT_PR" ]; then
    [ "$PR" = "$WANT_PR" ] && ok "$PREREG last changed at the approved commit" \
      || bad "$PREREG last changed at $PR, not the marker's prereg $WANT_PR"
  fi
  # only the user-approved final passes: a DRAFT or a CANDIDATE banner (or heading) is refused here
  # as well as by the content check below (which needs python)
  if git show "HEAD:$PREREG" | grep -Eq '^#.*\b(DRAFT|CANDIDATE)\b|\*\*(DRAFT|CANDIDATE)'; then
    bad "$PREREG has a DRAFT or CANDIDATE heading or banner: only the user-approved final runs"
  else ok "$PREREG has no DRAFT or CANDIDATE banner"; fi
  if [ -n "$PY" ]; then
    out=$(git show "HEAD:$PREREG" | PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.place_v2_round prereg - 2>&1)
    echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
    echo "$out" | grep -q '^ok: ' || FAIL=1
  fi
else
  bad "no $PREREG at HEAD: the pre-registration is not approved (still $PREREG_DRAFT?)"
fi
# the old DRAFT file may stay only as the one-line "Superseded" pointer to $PREREG (v44-candidates)
if git cat-file -e "HEAD:$PREREG_DRAFT" 2>/dev/null; then
  dtext=$(git show "HEAD:$PREREG_DRAFT")
  if [ "$(printf '%s\n' "$dtext" | grep -c '[^[:space:]]')" = 1 ] \
      && printf '%s\n' "$dtext" | grep -q '^# Superseded:.*v4_4_preregistration\.md'; then
    ok "$PREREG_DRAFT is only the one-line 'Superseded' pointer to $PREREG"
  else
    bad "$PREREG_DRAFT is still in the tree (more than the one-line 'Superseded' pointer)"
  fi
else ok "no $PREREG_DRAFT in the tree"; fi

# the round's files
for f in $TRACKED; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 && ok "committed: $f" || bad "not committed: $f"
done
if [ -n "$PY" ] && [ "$RND" = 1 ]; then
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.place_v2_round check --repo . --mode "$ORIG" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
elif [ -n "$PY" ]; then
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.place_v2_later check --repo . --round "$RND" --ledger "$LEDGER" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
else
  bad "the round's content checks need python"
fi

# the ledger: the round counter's rules (section 0: one pilot per round; a NO-GO pilot ends its
# round; the seeds only after the pilot's GO; the sets and the pool drawn before a pilot)
if [ -n "$PY" ]; then
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.evaluation.v44_ledger may --ledger "$LEDGER" \
        --skill place_v2 --round "$RND" --step "$ORIG" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
fi

# run dirs and logs (this round's names only: nothing of v4.2's can match; a rerun's moved aside)
for n in $RUNNAMES; do
  case "$n" in cell_place_v2_r${RND}_*) ;; *) bad "run name $n"; continue ;; esac
  [ "$MODE" = rerun ] && continue
  [ -e "$RUNS/$n" ] && bad "run dir $RUNS/$n exists" || ok "no run dir $n yet"
  [ -e "$HERE/$n.log" ] && bad "log $HERE/$n.log exists" || ok "no log $n.log yet"
done
if [ "$MODE" = rerun ] && [ "$ORIG" = pilot ]; then
  for s in $SEEDS; do [ -e "$RUNS/${SEEDRUN}$s" ] && bad "a seed's run dir exists: the pilot is not rerun after its seeds (${SEEDRUN}$s)"; done
  [ -e "$HERE/pilot_probes" ] && bad "$HERE/pilot_probes exists: the pilot's training finished before (its probes: $PROBES --resume)"
fi
if [ "$MODE" = pilot ]; then
  for s in $SEEDS; do [ -e "$RUNS/${SEEDRUN}$s" ] && bad "a seed's run dir exists before the pilot: ${SEEDRUN}$s"; done
  [ -e "$HERE/pilot_probes" ] && bad "$HERE/pilot_probes exists before the pilot"
fi

# resources: at most 2 jobs on the machine with this launch's (trainings, evaluations, probes,
# cell shifts: polypanda.training.v44_jobs), 3.5 GB a run plus 3 GB free
if [ -n "$TRAIN_OVERRIDE" ]; then n=$TRAIN_OVERRIDE
elif [ -n "$PY" ]; then n=$(njobs "$PY")
else n="?"; fi
if [ "$n" = "?" ]; then bad "the jobs on the machine cannot be counted (polypanda.training.v44_jobs)"; n=$MAX_TRAININGS; fi
if [ -n "$MEM_OVERRIDE" ]; then avail=$(awk -v g="$MEM_OVERRIDE" 'BEGIN {printf "%d", g * 1024}')
else avail=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1024}' /proc/meminfo); fi
need=$((PER_RUN_MB * ATONCE + RESERVE_MB))
what="$(gb $PER_RUN_MB) a run x $ATONCE + $(gb $RESERVE_MB) free"
[ $((n + ATONCE)) -le $MAX_TRAININGS ] && ok "$n jobs running, $ATONCE more at once: at most $MAX_TRAININGS" \
  || bad "$n jobs running and $ATONCE more would be over $MAX_TRAININGS at once$([ "$MODE" = seeds ] && echo ' (--at-once 1?)')"
[ "$avail" -ge "$need" ] && ok "$(gb $avail) GB available, $(gb $need) needed ($what)" \
  || bad "$(gb $avail) GB available, $(gb $need) needed ($what)"
# beside a v4.2 stage (the user's rule; v4.3's jobcap_plan; polypanda.training.v44_v42rule): at most
# one v4.3/v4.4 job beside it, 7 GB available, no launcher left waiting: refused now, not waited for
if [ -n "$PY" ]; then
  if [ -n "$PS_OVERRIDE" ] || [ -z "$TRAIN_OVERRIDE" ]; then
    popt=(--want "$ATONCE" --per-mb $PER_RUN_MB --reserve-mb $RESERVE_MB)
    [ -n "$PS_OVERRIDE" ] && popt+=(--ps "$PS_OVERRIDE")
    [ -n "$MEM_OVERRIDE" ] && popt+=(--avail-mb "$avail")
    pout=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.v44_v42rule plan --shell "${popt[@]}" "${JOBPAT[@]}" 2> "$CHECKLOG.plan" < /dev/null)
    pst=$?
    PLAN_STATUS=""; PLAN_V42=""; PLAN_JOBS=0; PLAN_WHY=""
    case $pst in
      0|1|2) plan_eval "$pout" || bad "the v4.2 rule's output is not PLAN_* assignments (polypanda.training.v44_v42rule): $(echo "$pout" | head -1 | cut -c1-160)" ;;
      *) bad "the v4.2 rule cannot be read (polypanda.training.v44_v42rule): $(tail -1 "$CHECKLOG.plan")" ;;
    esac
    rm -f "$CHECKLOG.plan"
    if [ "$PLAN_V42" = 1 ]; then
      if [ "$PLAN_STATUS" = 2 ]; then
        bad "a v4.2 stage runs: $PLAN_WHY; nothing starts beside it now and nothing waits (the user's rule: at most one v4.3/v4.4 job beside a v4.2 stage, 7 GB available, no launcher left waiting)"
      elif [ "$PLAN_JOBS" -lt "$ATONCE" ]; then
        bad "a v4.2 stage runs: at most one job beside it, not $ATONCE at once (--at-once 1; the user's rule)"
      else
        ok "a v4.2 stage runs; one job fits beside it now ($PLAN_AVAIL_MB MB available, at least 7 GB); each training is planned again when its turn comes and stopped, not left waiting, if there is no room then"
      fi
    elif [ -n "$PLAN_V42" ]; then
      ok "no v4.2 stage running (dev_cell_v42.sh, final_cell_v42.sh, run_v42_cell.py)"
    fi
  else
    ok "the v4.2 rule not read: a rehearsal's --jobs without --ps"
  fi
fi

# the exact commands
say "the commands (from $REPO, PYTHONPATH=$REPO/src, nice $NICE; each after a slot: < $MAX_TRAININGS jobs, $(gb $((PER_RUN_MB + RESERVE_MB))) GB available, beside a v4.2 stage one job and 7 GB, planned (v44_v42rule) and started under the machine's slot lock):"
cmd() { echo "    PYTHONPATH=$REPO/src bash scripts/v44_slot.sh --no-wait --python .venv/bin/python --label $3 --log $CHAIN --per-mb $PER_RUN_MB --reserve-mb $RESERVE_MB${JOBARG[*]:+ ${JOBARG[*]}} -- nice -n $NICE /usr/bin/time -v .venv/bin/python scripts/train.py --config $1 --seed $2 --name $3 --runs-dir $RUNS > $HERE/$3.log 2>&1 < /dev/null"; }
if [ "$MODE" = rerun ]; then
  first=""
  [ "${RERUN_STATE:-}" = crashed ] && first="mv -n -T $RUNS/$RERUN $RUNS/$RERUN.crashed$RERUN_K"
  [ -n "${OLDLOG:-}" ] && first="${first:+$first; }mv -n $HERE/$RERUN.log $OLDLOG"
  [ -n "$first" ] && echo "  first: $first (logged in $HERE/reruns.log)"
  cmd $RCFG $RSEED $RERUN
  [ "$ORIG" = pilot ] && echo "  then: PYTHONPATH=$REPO/src .venv/bin/python $PROBES --run $RUNS/$PILOT_RUN --round $RND --out-dir $HERE/pilot_probes --nice $NICE > $HERE/pilot_probes.log 2>&1"
elif [ "$MODE" = pilot ]; then
  cmd $PILOT_CFG $PILOT_SEED $PILOT_RUN
  echo "  then: PYTHONPATH=$REPO/src .venv/bin/python $PROBES --run $RUNS/$PILOT_RUN --round $RND --out-dir $HERE/pilot_probes --nice $NICE > $HERE/pilot_probes.log 2>&1"
elif [ "$ATONCE" = 2 ]; then
  echo "  together:"; cmd $SEED_CFG 0 ${SEEDRUN}0; cmd $SEED_CFG 1 ${SEEDRUN}1
  echo "  then:"; cmd $SEED_CFG 2 ${SEEDRUN}2
else for s in $SEEDS; do cmd $SEED_CFG $s ${SEEDRUN}$s; done; fi

if [ $FAIL = 1 ]; then say "REFUSED: nothing launched"; exit 3; fi
if [ $DRY = 1 ]; then say "DRY RUN: every check passed; nothing launched"; exit 0; fi

# --- launch (once) --------------------------------------------------------------------------------
mkdir -p "$HERE"
exec 9> "$HERE/.launch.lock"
flock -n 9 || { say "REFUSED: another launch holds $HERE/.launch.lock"; exit 3; }
if [ "$MODE" = rerun ]; then   # section 0: from scratch, the crashed run moved aside and logged
  RSTARTED="$HERE/rerun_$RERUN.$RERUN_K.started"
  ( set -o noclobber; echo "$(date '+%F %T') rerun $RERUN_K of $RERUN ($RERUN_STATE) at $HEAD ($BRANCH, $REPO) prereg $PR nice $NICE" > "$RSTARTED" ) 2>/dev/null \
    || { say "REFUSED: $RSTARTED appeared meanwhile"; exit 3; }
  note="rerun $RERUN_K of $RERUN ($RERUN_STATE) at $HEAD, seed $RSEED, config $RCFG, from scratch"
  if [ -n "$OLDLOG" ]; then   # the earlier log first (SF1: kept even with no run dir; mv -n: M3)
    { [ ! -e "$OLDLOG" ] && mv -n "$HERE/$RERUN.log" "$OLDLOG" && [ ! -e "$HERE/$RERUN.log" ]; } \
      || { say "REFUSED: cannot move $HERE/$RERUN.log aside to $OLDLOG"; rm -f "$RSTARTED"; exit 3; }
    note="$note; its earlier log moved to $OLDLOG"
  fi
  if [ "$RERUN_STATE" = crashed ]; then
    { [ ! -e "$RUNS/$RERUN.crashed$RERUN_K" ] && mv -n -T "$RUNS/$RERUN" "$RUNS/$RERUN.crashed$RERUN_K" && [ ! -e "$RUNS/$RERUN" ]; } \
      || { say "REFUSED: cannot move $RUNS/$RERUN aside"; rm -f "$RSTARTED"; exit 3; }
    note="$note; the crashed run moved to $RUNS/$RERUN.crashed$RERUN_K"
  fi
  echo "$(date '+%F %T') $note" >> "$HERE/reruns.log"
  cp "$CHECKLOG" "$HERE/rerun_${RERUN}_${RERUN_K}_check_$(date +%Y%m%d_%H%M%S).log"
  log "RERUN: $note"
  setsid -f env V44_PLACE_CHILD=1 bash "$SELF" rerun --run "$RERUN" --round "$RND" --nice "$NICE" "${JOBARG[@]}" \
    > "$HERE/rerun_$RERUN.$RERUN_K.out" 2>&1 < /dev/null 9>&-
  say "LAUNCHED rerun $RERUN_K of $RERUN detached: progress $CHAIN, logged in $HERE/reruns.log"
  say "for the round's doc (section 0: the rerun is logged there; the user's step): $(date +%F) $note"
  exit 0
fi
( set -o noclobber; echo "$(date '+%F %T') $MODE at $HEAD ($BRANCH, $REPO) prereg $PR nice $NICE at-once $ATONCE" > "$STARTED" ) 2>/dev/null \
  || { say "REFUSED: $STARTED appeared meanwhile"; exit 3; }
cp "$CHECKLOG" "$HERE/${MODE}_check_$(date +%Y%m%d_%H%M%S).log"
log "$MODE launched at $HEAD prereg $PR"
setsid -f env V44_PLACE_CHILD=1 bash "$SELF" "$MODE" --round "$RND" --nice "$NICE" --at-once "$ATONCE" "${JOBARG[@]}" \
  > "$HERE/$MODE.out" 2>&1 < /dev/null 9>&-
say "LAUNCHED $MODE detached: progress $CHAIN, output $HERE/$MODE.out, logs $HERE/<run>.log"
