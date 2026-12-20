#!/bin/bash
# v4.4 place v2, round 1 (and, with --round 2|3, rounds 2 and 3): guarded launcher of the pilot
# (and its probes and gate reading) and the three seeds (NOT ARMED: the pre-registration is a
# CANDIDATE for the user's approval, docs/v4_4_preregistration.md on v44-candidates; nothing may run
# against it until the user approves it and a GO marker names its commit). Modelled on v4.2's
# (~/scratch/logs/v42_cell_final/launch_cell.sh and the round launchers
# ~/scratch/logs/v42_unload_r3/launch_r3b*_{pilot,seeds}.sh) and on scripts/launch_unload_v2.sh.
# The seeds' dev reads are launched on their own, after (scripts/v44_lock_reads.py).
#
#   scripts/launch_place_v2.sh pilot [--round 1|2|3] [--dry-run] [--nice N]
#   scripts/launch_place_v2.sh seeds [--round 1|2|3] [--dry-run] [--nice N] [--at-once 1|2]
#   [--job-pattern RE ...]  the jobs the cap counts (default: polypanda.training.v44_jobs's, or
#                           $V44_JOB_PATTERNS): trainings, evaluations, probes, cell shifts
#   (--dry-run only: --repo DIR --branch NAME --logs DIR --runs DIR --python PY --mem-gb G
#    --trainings N (or --jobs N: the jobs running) --go FILE --ledger FILE, to rehearse the checks
#    on another tree or machine state)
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
PY_OVERRIDE=""; MEM_OVERRIDE=""; TRAIN_OVERRIDE=""
MODE=""; DRY=0; NICE=10; ATONCE=2; OVERRIDE=0; JOBPAT=(); RND=1
# Memory, in MiB (MemAvailable): 3.5 GB a run, the top of v4.2's measured place runs (2.8-3.5 GB
# for the learner, its validation env and 4 env processes of about 0.55 GB: docs/v4_2_place_r1.md
# sections on pilot 1 and the round (v42-integration), the note in configs/cell_place_ppo_r2.yaml,
# and pilot 1's sampled RSS, about 2.8 GB, in ~/scratch/logs/v42_place_pilot/mem.log), plus 3 GB
# kept free, two trainings at once at most, as v4.2's launchers.
PER_RUN_MB=3584; RESERVE_MB=3072; MAX_TRAININGS=2
gb() { awk -v m="$1" 'BEGIN {printf "%.1f", m / 1024}'; }
PILOT_SEED=0; SEEDS="0 1 2"
PREREG=docs/v4_4_preregistration.md; PREREG_DRAFT=docs/v4_4_preregistration_DRAFT.md
PROBES=scripts/run_place_v2_pilot_probes.py
POOL=data/handoff/cell_place_v2_handoffs_train_v1.json
while [ $# -gt 0 ]; do
  case "$1" in
    pilot|seeds) MODE=$1; shift ;;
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
[ -n "$MODE" ] || { echo "usage: launch_place_v2.sh pilot|seeds [--round 1|2|3] [--dry-run] [--nice N] [--at-once 1|2]"; exit 2; }
case "$RND" in 1|2|3) ;; *) echo "--round is 1, 2 or 3"; exit 2 ;; esac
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
STARTED="$HERE/$MODE.started"; CHAIN="$HERE/chain.log"
if [ "$MODE" = pilot ]; then RUNNAMES=$PILOT_RUN; ATONCE=1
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
wait_slot() {   # fewer than MAX_TRAININGS jobs, and PER_RUN_MB + RESERVE_MB available (a first
  local n avail # wait, no lock: slot() takes the slot itself under the machine's lock)
  while :; do
    n=$(njobs "$REPO/.venv/bin/python")
    avail=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1024}' /proc/meminfo)
    [ "$n" != "?" ] && [ "$n" -lt $MAX_TRAININGS ] && [ "$avail" -ge $((PER_RUN_MB + RESERVE_MB)) ] \
      && return 0
    log "waiting for a slot: $n jobs, $(gb $avail) GB available"; sleep 120
  done
}
slot() {        # $1 the label, then the job: counted and started under the machine's slot lock
  local what=$1  # (shared with v4.3; polypanda.training.v44_jobs slot), PER_RUN_MB + RESERVE_MB
  shift          # available; run from $REPO, its python isolated (-I: the job's env is ours)
  .venv/bin/python -I src/polypanda/training/v44_jobs.py slot --label "$what" --log "$CHAIN" \
    --min-avail-mb $((PER_RUN_MB + RESERVE_MB)) "${JOBPAT[@]}" -- "$@"
}
train() {       # $1 config, $2 seed, $3 run name
  local rc
  wait_slot
  [ "$(git -C "$REPO" rev-parse HEAD)" = "$(awk '{for (i = 1; i < NF; i++) if ($i == "at") print $(i + 1)}' "$STARTED" | head -1)" ] \
    || { log "$3 NOT STARTED: HEAD moved since the launch"; return 1; }
  [ -e "$RUNS/$3" ] && { log "$3 NOT STARTED: run dir exists"; return 1; }
  log "$3 train start (once it has the slot: \"$3: a job slot\")"
  ( cd "$REPO" && PYTHONPATH="$REPO/src" slot "$3" nice -n "$NICE" /usr/bin/time -v .venv/bin/python \
      scripts/train.py --config "$1" --seed "$2" --name "$3" --runs-dir "$RUNS" \
      > "$HERE/$3.log" 2>&1 < /dev/null )
  rc=$?
  log "$3 train ended exit $rc"
  [ -e "$RUNS/$3/final_model.zip" ] || { log "$3 NO final_model"; return 1; }
}
probes() {      # the pilot's probes, the consistency checks and its gate reading
  local rc
  wait_slot
  [ "$(git -C "$REPO" rev-parse HEAD)" = "$(awk '{for (i = 1; i < NF; i++) if ($i == "at") print $(i + 1)}' "$STARTED" | head -1)" ] \
    || { log "pilot probes NOT STARTED: HEAD moved since the launch"; return 1; }
  log "pilot probes start"
  ( cd "$REPO" && PYTHONPATH="$REPO/src" .venv/bin/python $PROBES --run "$RUNS/$PILOT_RUN" \
      --round "$RND" --out-dir "$HERE/pilot_probes" --nice "$NICE" \
      > "$HERE/pilot_probes.log" 2>&1 < /dev/null )
  rc=$?
  log "pilot probes ended exit $rc (reading: $HERE/pilot_probes/reading.json)"
}
if [ "$CHILD" = 1 ]; then
  [ $DRY = 0 ] && [ $OVERRIDE = 0 ] && [ -e "$STARTED" ] || { echo "child without its launch"; exit 1; }
  if [ "$MODE" = pilot ]; then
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
CHECKLOG=$(mktemp); trap 'rm -f "$CHECKLOG"' EXIT   # kept in $HERE only on a launch
say() { echo "$(date '+%F %T') $*" | tee -a "$CHECKLOG"; }
bad() { say "  REFUSE: $*"; FAIL=1; }
ok() { say "  ok: $*"; }
say "place v2 round $RND, $MODE$([ $DRY = 1 ] && echo ' (DRY RUN: nothing will be launched or written)'), repo $REPO, branch $BRANCH, logs $HERE, runs $RUNS, GO $GO, ledger $LEDGER"
[ $OVERRIDE = 1 ] && [ $DRY = 0 ] && { say "REFUSED: --repo/--branch/--logs/--runs/--python/--mem-gb/--trainings/--go/--ledger are for --dry-run only"; exit 3; }
[ "$ATONCE" = 1 ] || [ "$ATONCE" = 2 ] || { say "REFUSED: --at-once is 1 or 2"; exit 3; }
[[ "$NICE" =~ ^[0-9]+$ ]] || { say "REFUSED: --nice is 0-19"; exit 3; }
case "$HERE" in */v42_*|*/v43_*) say "REFUSED: the logs dir $HERE is an earlier release's"; exit 3 ;; esac

# GO marker, run-once
WANT=""; WANT_PR=""
if [ -f "$GO" ]; then
  ok "marker $GO"
  WANT=$(awk -v s="$MODE" '$1 == s {print $2}' "$GO" | tail -1)
  WANT_PR=$(awk '$1 == "prereg" {print $2}' "$GO" | tail -1)
  [[ "$WANT" =~ ^[0-9a-f]{40}$ ]] && ok "approved $MODE commit $WANT" || bad "$GO has no line '$MODE <full 40-hex commit>'"
  [[ "$WANT_PR" =~ ^[0-9a-f]{40}$ ]] && ok "approved pre-registration commit $WANT_PR" \
    || bad "$GO has no line 'prereg <full 40-hex commit>'"
else
  bad "no GO marker $GO (the user writes it; see the header)"
fi
[ -e "$STARTED" ] && bad "already launched once: $STARTED ($(head -1 "$STARTED"))" || ok "$MODE not launched before"
if [ "$MODE" = seeds ]; then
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
  [ "$HEAD" = "$WANT" ] && ok "HEAD is the approved $MODE commit" || bad "HEAD $HEAD is not the approved $WANT"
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
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.place_v2_round check --repo . --mode "$MODE" 2>&1)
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
        --skill place_v2 --round "$RND" --step "$MODE" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
fi

# run dirs and logs (this round's names only: nothing of v4.2's can match)
for n in $RUNNAMES; do
  case "$n" in cell_place_v2_r${RND}_*) ;; *) bad "run name $n"; continue ;; esac
  [ -e "$RUNS/$n" ] && bad "run dir $RUNS/$n exists" || ok "no run dir $n yet"
  [ -e "$HERE/$n.log" ] && bad "log $HERE/$n.log exists" || ok "no log $n.log yet"
done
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
pgrep -af "run_v42_cell.py|dev_cell_v42.sh|final_cell_v42.sh" | head -2 | cut -c1-160 | sed 's/^/  note: running: /' | tee -a "$CHECKLOG"

# the exact commands
say "the commands (from $REPO, PYTHONPATH=$REPO/src, nice $NICE; each after a slot: < $MAX_TRAININGS jobs, $(gb $((PER_RUN_MB + RESERVE_MB))) GB available, counted and started under the machine's slot lock):"
cmd() { echo "    PYTHONPATH=$REPO/src .venv/bin/python -I src/polypanda/training/v44_jobs.py slot --label $3 --log $CHAIN --min-avail-mb $((PER_RUN_MB + RESERVE_MB))${JOBPAT[*]:+ ${JOBPAT[*]}} -- nice -n $NICE /usr/bin/time -v .venv/bin/python scripts/train.py --config $1 --seed $2 --name $3 --runs-dir $RUNS > $HERE/$3.log 2>&1 < /dev/null"; }
if [ "$MODE" = pilot ]; then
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
( set -o noclobber; echo "$(date '+%F %T') $MODE at $HEAD ($BRANCH, $REPO) prereg $PR nice $NICE at-once $ATONCE" > "$STARTED" ) 2>/dev/null \
  || { say "REFUSED: $STARTED appeared meanwhile"; exit 3; }
cp "$CHECKLOG" "$HERE/${MODE}_check_$(date +%Y%m%d_%H%M%S).log"
log "$MODE launched at $HEAD prereg $PR"
PASS=(); for ((k = 1; k < ${#JOBPAT[@]}; k += 2)); do PASS+=(--job-pattern "${JOBPAT[$k]}"); done
setsid -f env V44_PLACE_CHILD=1 bash "$SELF" "$MODE" --round "$RND" --nice "$NICE" --at-once "$ATONCE" "${PASS[@]}" \
  > "$HERE/$MODE.out" 2>&1 < /dev/null 9>&-
say "LAUNCHED $MODE detached: progress $CHAIN, output $HERE/$MODE.out, logs $HERE/<run>.log"
