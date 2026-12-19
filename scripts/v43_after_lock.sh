#!/bin/bash
# v4.3 AFTER THE v4.2 CELL LOCK: the steps from "the lock is committed" to "round 1 launched", in
# order, each a checkpoint (V43_START_RUNBOOK; docs/v4_3_tooling.md; docs/v4_3_training_readiness.md).
#
#   bash scripts/v43_after_lock.sh --lock <sha> --dry-run         # every command; runs nothing
#   bash scripts/v43_after_lock.sh --lock <sha>                   # the checks, then stops at the merge
#   bash scripts/v43_after_lock.sh --lock <sha> --merge --jobs 2 --detach   # merge, then the rest
#
#  1 ancestry   the trialled base: by default (--base auto) the lock's own parent, refused unless
#               a v43-trial-* branch holds it (it was trial-merged into v43-train-ready) and
#               refused as ambiguous if the lock has no parent or is a merge; --base <commit>
#               names it instead (it must be the lock's parent; a merge lock whose first parent
#               it is and whose other side is ONE commit is then accepted too). The lock is one
#               commit on it, the tip of v42-integration, touching only configs/v42_cells.yaml,
#               docs/, results/ (no mode change), its cell_lock.visit_times naming every
#               evaluation and loo cell; the repo on v43-train-ready, clean; python importing
#               the repo's own src/
#  2 merge-report  git merge-tree (nothing touched): conflicts, files, mode changes -> <state>/merge_report.txt
#  3 merge      [GO] only with --merge: git merge --no-ff <lock>; the result's tree must be the report's
#  4 tests      the v4.3 tests (runbook step 2; --skip-tests to skip), after the memory wait
#  5 preflight  scripts/v43_train_preflight.py must say READY; the fits' estimated tray drives listed
#  6 baselines  scripts/v43_baselines.py as six parts (svf, lw, rules, look8, look32, offline: each
#               player once; searches on configs/v43_baselines.yaml's subsets, look32 25, offline
#               100), one at a time, each `--jobs N` after the memory wait, each to <state>/parts/;
#               RESUMABLE: a finished part (.done: commit and sha256) is never rerun; an
#               interrupted one is moved aside and rerun
#  7 merge-parts  -> results/v4/v43_baselines/dev.json (scripts/v43_after_lock.py merge), then
#               checked as every reader checks it
#  8 table      the targets table (<state>/targets_table.md): Timing sha256, the bar, every player
#               against svf per cell and scenario, the estimated drives
#  9 STOP [GO]  the targets: dev.json committed, docs/v4_3_targets.md filled, approved and
#               committed BY THE USER. This script never commits either.
# 10 STOP [GO]  round 1: configs/cell_scheduler_ppo_r1.yaml committed at the recorded settings
#               (scripts/v43_after_lock.py r1-check), and $L/GO_r1 WRITTEN BY THE USER (never here);
#               then train_scheduler_v43.sh --round r1 --dry-run, then the launch (it detaches).
#
# Exit: 0 done (or --through reached); 1 refused or failed; 2 usage; 3 stopped at a go-point.
# Memory: before each part (and the tests) it waits until MemAvailable >= the job's estimate
# (--jobs x --job-gb, tests --test-gb) + --reserve-gb. The default reserve, 9 GB, is what v4.2's
# final-stage launcher needs available at each cell to keep its 3 shifts (~1.4 GB each, 14 GB box;
# it starts (available - 3 GB) / 2 GB shifts); --reserve-gb 2 once that stage is over.
# State (checkpoints, logs, parts): --state (default ~/scratch/logs/v43_after_lock); one run at a
# time (flock). Never `uv run` (it would re-point a shared .venv): the repo's .venv/bin/python
# with PYTHONPATH=<repo>/src.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ME="$HERE/$(basename "$0")"
HELPER="$HERE/v43_after_lock.py"
ARGS=("$@")

LOCK=""; REPO="$HOME/projects/polypanda_v43train"; S=""; JOBS=2; JOB_GB=0.5; TEST_GB=2.5
RESERVE_GB=9; DO_MERGE=0; SKIP_TESTS=0; DRY=0; DETACH=0; THROUGH=round1; BASE=auto
TRIAL_GLOB='v43-trial-*'   # the trial branches (a trial merge of a v4.2 commit into v43-train-ready)
V42=v42-integration; BRANCH=v43-train-ready; POLL=60; MAX_WAIT=0; ACCEPT=0; RESET_PARTS=0
STEPS_ORDER="ancestry merge tests preflight baselines table targets round1"

usage() { sed -n '2,/^set -u$/p' "$ME" | grep '^#' | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --lock) LOCK="${2:-}"; shift 2 ;;
    --repo) REPO="${2:-}"; shift 2 ;;
    --state) S="${2:-}"; shift 2 ;;
    --jobs) JOBS="${2:-}"; shift 2 ;;
    --job-gb) JOB_GB="${2:-}"; shift 2 ;;
    --test-gb) TEST_GB="${2:-}"; shift 2 ;;
    --reserve-gb) RESERVE_GB="${2:-}"; shift 2 ;;
    --base) BASE="${2:-}"; shift 2 ;;
    --v42-branch) V42="${2:-}"; shift 2 ;;
    --branch) BRANCH="${2:-}"; shift 2 ;;
    --poll) POLL="${2:-}"; shift 2 ;;
    --max-wait) MAX_WAIT="${2:-}"; shift 2 ;;
    --through) THROUGH="${2:-}"; shift 2 ;;
    --merge) DO_MERGE=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --accept-lock-diff) ACCEPT=1; shift ;;
    --reset-parts) RESET_PARTS=1; shift ;;
    --detach) DETACH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown option $1 (--help)"; exit 2 ;;
  esac
done

say() { echo "[v43_after_lock $(date '+%F %T')] $*"; }
log() { [ "$DRY" = 1 ] && return 0; [ -d "$S" ] && echo "$(date '+%F %T') $*" >> "$S/steps.log"; return 0; }
refuse() { echo "REFUSED: $*" >&2; log "REFUSED: $*"; exit 1; }
show() { printf '  +'; printf ' %q' "$@"; printf '\n'; }
# x: run a command (dry: print it). cap: its output (dry: print it to stderr, return a placeholder).
x() { if [ "$DRY" = 1 ]; then show "$@"; return 0; fi; "$@"; }
cap() { if [ "$DRY" = 1 ]; then show "$@" >&2; printf '%s' "<dry>"; return 0; fi; "$@"; }
need() {   # need "why it is refused" cmd...: refuse unless cmd succeeds
  local why=$1; shift
  if [ "$DRY" = 1 ]; then show "$@"; echo "      (must succeed, else REFUSED: $why)"; return 0; fi
  "$@" > /dev/null 2>&1 || refuse "$why"
}
go_stop() {  # go_stop "what" lines...: the user's go-point
  local what=$1; shift
  echo; echo "=== STOP at a go-point: $what ==="
  for l in "$@"; do echo "  $l"; done
  log "STOP go-point: $what"
  [ "$DRY" = 1 ] && return 0
  exit 3
}
through() { if [ "$THROUGH" = "$1" ]; then say "stopping after step '$1' (--through)"; log "through $1"; exit 0; fi; }
step() { say "== $*"; log "step $*"; }

# --- arguments ---------------------------------------------------------------------------------------
[ -z "$LOCK" ] && refuse "no --lock: give the v4.2 cell-lock commit (nothing runs before the lock exists)"
[ -n "$BASE" ] || { echo "--base: auto (the lock's parent) or a commit"; exit 2; }
case " $STEPS_ORDER " in *" $THROUGH "*) ;; *) echo "--through: one of $STEPS_ORDER"; exit 2 ;; esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs: a whole number >= 1"; exit 2; }
for v in "$JOB_GB" "$TEST_GB" "$RESERVE_GB"; do [[ "$v" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "GB values are numbers"; exit 2; }; done
[[ "$POLL" =~ ^[0-9]+$ && "$MAX_WAIT" =~ ^[0-9]+$ ]] || { echo "--poll, --max-wait: seconds"; exit 2; }
REPO=$(cd "$REPO" 2>/dev/null && pwd) || refuse "no repository at the --repo given"
S=${S:-$HOME/scratch/logs/v43_after_lock}
L=${V43_TRAIN_LOGDIR:-$HOME/scratch/logs/v43_sched_train}
MEMINFO=${V43P_MEMINFO:-/proc/meminfo}
PY="$REPO/.venv/bin/python"
OUT=results/v4/v43_baselines/dev.json
TARGETS=docs/v4_3_targets.md
R1CFG=configs/cell_scheduler_ppo_r1.yaml
export PYTHONPATH="$REPO/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 V43_TRAIN_LOGDIR="$L"
cd "$REPO" || refuse "cannot cd to $REPO"
TESTS=()   # runbook step 2's list, in the repo (this tool's own sandbox test, minutes of stubs, left out)
for t in tests/test_v43_*.py; do [ "$t" = tests/test_v43_after_lock.py ] || TESTS+=("$t"); done
TESTS+=(tests/test_cell_scheduler.py tests/test_cell_scheduler_env.py tests/test_test_cell.py
        tests/test_grip_beliefs.py tests/test_v42_cell.py)
test -x "$PY" || refuse "no $PY (the repository's own .venv)"

# the parts: name and players (scripts/v43_after_lock.py parts-check refuses a difference from the code)
PARTS="svf lw rules look8 look32 offline"
players_of() {
  case "$1" in
    svf) echo "svf-imm svf-bat" ;;
    lw) echo "lw-imm lw-bat" ;;
    rules) echo "ect-imm ect-bat srt-imm srt-bat cyc-imm cyc-bat rnd-imm rnd-bat svf-imm-noA svf-imm-noB svf-imm-noC svf-bat-noA svf-bat-noB svf-bat-noC" ;;
    look8|look32|offline) echo "$1" ;;
  esac
}
parts_spec() { local p s=""; for p in $PARTS; do s="$s$p=$(players_of "$p" | tr ' ' ',');"; done; echo "$s"; }

if [ "$DRY" = 1 ]; then
  say "DRY RUN: every command printed, nothing run (no state written; state dir $S)"
else
  mkdir -p "$S/parts" "$S/logs" || refuse "cannot create $S"
  exec 9> "$S/.lock"
  flock -n 9 || refuse "another v43_after_lock run holds $S/.lock"
  log "start: $ME ${ARGS[*]}"
fi
say "repo $REPO (branch $BRANCH), lock $LOCK on base $BASE ($V42), state $S, GO markers in $L"

# --- memory ------------------------------------------------------------------------------------------
avail_gb() { awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' "$MEMINFO"; }
wait_mem() {   # wait_mem <GB the job needs> <what>
  local need a t0=$SECONDS shown=-1 k
  need=$(awk -v a="$1" -v r="$RESERVE_GB" 'BEGIN {printf "%.1f", a + r}')
  if [ "$DRY" = 1 ]; then
    echo "  + wait until MemAvailable ($MEMINFO) >= $need GB ($2: $1 GB + --reserve-gb $RESERVE_GB), every ${POLL}s"
    return 0
  fi
  while :; do
    a=$(avail_gb)
    if awk -v a="$a" -v n="$need" 'BEGIN {exit !(a >= n)}'; then
      say "memory: $a GB available >= $need GB: starting $2"; log "memory $a GB >= $need GB: $2"
      return 0
    fi
    k=$(( (SECONDS - t0) / 600 ))
    if [ "$k" != "$shown" ]; then
      shown=$k
      say "waiting for memory: $a GB available, $2 needs $need GB ($1 GB + reserve $RESERVE_GB GB); v4.2 cell shifts running: $(pgrep -fc 'scripts/run_v42_cell.py' || true)"
      log "waiting for memory: $a GB < $need GB: $2"
    fi
    if [ "$MAX_WAIT" -gt 0 ] && [ $((SECONDS - t0)) -ge "$MAX_WAIT" ]; then
      refuse "memory: waited ${MAX_WAIT}s for $need GB ($a GB available): rerun later (resumes), or fewer --jobs"
    fi
    sleep "$POLL"
  done
}

# --- 1. ancestry -------------------------------------------------------------------------------------
step "1 ancestry: the lock on the trialled base (--base $BASE)"
LOCKSHA=$(cap git rev-parse --verify --quiet "$LOCK^{commit}") || refuse "no commit '$LOCK' in $REPO"
[ "$DRY" = 1 ] && LOCKSHA=$LOCK
# the lock's parents (read-only, also in a dry run, so the dry run shows the base it would use)
PARENTS=$(git show -s --format=%P "$LOCK^{commit}" 2> /dev/null) || PARENTS=""
read -r -a PA <<< "$PARENTS"
trials_of() { git for-each-ref --format='%(refname:short)' --contains "$1" "refs/heads/$TRIAL_GLOB" 2> /dev/null | tr '\n' ' ' | sed 's/ $//'; }
if [ "$BASE" = auto ]; then
  # the base read from the lock's parent: unambiguous only for a lock with exactly one parent,
  # and taken only if a trial branch holds it (a trial merge was made of it; nothing else counts)
  if [ ${#PA[@]} = 1 ]; then
    BASESHA=${PA[0]}; BASE=${BASESHA:0:12}; tr_=$(trials_of "$BASESHA")
    say "the base, read from the lock's parent: $BASE ($(git log -1 --format=%s "$BASESHA" | head -c 100)); on trial branch(es): ${tr_:-none}"
    if [ "$DRY" = 1 ]; then
      show git for-each-ref --contains "$BASESHA" "refs/heads/$TRIAL_GLOB"
      echo "      (must name a branch, else REFUSED: the base was never trial-merged)"
    elif [ -z "$tr_" ]; then
      refuse "the lock's parent $BASE is on no $TRIAL_GLOB branch: it was never trial-merged into $BRANCH (not trialled). Trial-merge it first (a $TRIAL_GLOB branch from $BRANCH, then git merge --no-ff $BASE), or name the trialled base with --base <commit>"
    fi
  elif [ "$DRY" = 1 ] && [ ${#PA[@]} = 0 ]; then
    BASESHA="$LOCK^1"; BASE=$BASESHA
    show git show -s --format=%P "$LOCK"
    echo "      (exactly one parent, on a $TRIAL_GLOB branch, else REFUSED)"
  elif [ ${#PA[@]} = 0 ]; then
    refuse "the lock ${LOCKSHA:0:12} has no parent: no base to read (--base <commit>)"
  else
    refuse "the lock ${LOCKSHA:0:12} is a merge (${#PA[@]} parents: $(for q in "${PA[@]}"; do printf '%s ' "${q:0:12}"; done| sed 's/ $//')): its base is ambiguous. Commit the cell lock as one commit on the trialled tip of $V42, or name the trialled base with --base <commit> (the merge's first parent)"
  fi
else
  BASESHA=$(cap git rev-parse --verify --quiet "$BASE^{commit}") || refuse "the trialled commit $BASE is not in $REPO"
  [ "$DRY" = 1 ] && BASESHA=$BASE
  if [ "$DRY" = 0 ]; then
    tr_=$(trials_of "$BASESHA")
    say "the base given (--base): ${BASESHA:0:12}; on trial branch(es): ${tr_:-none (taken as given)}"
  fi
fi
need "the lock $LOCK does not descend from the trialled $BASE" git merge-base --is-ancestor "$BASESHA" "$LOCKSHA"
n=$(cap git rev-list --count "$BASESHA..$LOCKSHA")
SHAPE="one commit"
if [ "$DRY" = 0 ] && [ "$n" = 2 ] && [ ${#PA[@]} = 2 ] && [ "${PA[0]}" = "$BASESHA" ] \
   && [ "$(git rev-list --count "$BASESHA..${PA[1]}")" = 1 ]; then
  SHAPE="a merge of one commit, ${PA[1]:0:12}"     # only with --base: auto refused a merge above
  say "the lock is $SHAPE, into the base"
elif [ "$DRY" = 0 ] && [ "$n" != 1 ]; then
  refuse "$n commits from $BASE to the lock, not the lock alone (anything else was not trialled): $(git log --oneline "$BASESHA..$LOCKSHA" | head -5 | tr '\n' ';')"
fi
p1=$(cap git rev-parse "$LOCKSHA^1")
[ "$DRY" = 1 ] || [ "$p1" = "$BASESHA" ] || refuse "the lock's parent is $p1, not $BASE"
tip=$(cap git rev-parse --verify --quiet "$V42^{commit}") || refuse "no branch $V42"
[ "$DRY" = 1 ] || [ "$tip" = "$LOCKSHA" ] || refuse "$V42 is at ${tip:0:12}, not the lock ${LOCKSHA:0:12}: a commit after the lock was not trialled"
files=$(cap git diff --name-only "$BASESHA" "$LOCKSHA")
if [ "$DRY" = 0 ]; then
  echo "$files" | grep -qx 'configs/v42_cells.yaml' || refuse "the lock commit does not change configs/v42_cells.yaml"
  other=$(echo "$files" | grep -v -E '^(configs/v42_cells\.yaml|docs/|results/)' || true)
  if [ -n "$other" ] && [ "$ACCEPT" = 0 ]; then
    refuse "the lock commit changes more than configs/v42_cells.yaml, docs/, results/: $(echo $other | head -c 400) (not trialled; inspect, then --accept-lock-diff)"
  fi
  modes=$(git diff --summary "$BASESHA" "$LOCKSHA" | grep 'mode change' || true)
  if [ -n "$modes" ] && [ "$ACCEPT" = 0 ]; then
    refuse "the lock commit changes file modes: $(echo $modes | head -c 300) (inspect, then --accept-lock-diff)"
  fi
  say "the lock ${LOCKSHA:0:12} changes $(echo "$files" | wc -l) file(s); its cell lock:"
  git show "$LOCKSHA:configs/v42_cells.yaml" | "$PY" "$HELPER" lock-yaml --repo "$REPO" || refuse "the lock's configs/v42_cells.yaml (above)"
else
  show git show "$LOCK:configs/v42_cells.yaml" '|' "$PY" "$HELPER" lock-yaml --repo "$REPO"
  echo "      (only configs/v42_cells.yaml, docs/, results/ changed; no mode change; every cell's visit times listed)"
fi
cur=$(cap git symbolic-ref --short -q HEAD) || refuse "the repository is on a detached HEAD, not $BRANCH"
[ "$DRY" = 1 ] || [ "$cur" = "$BRANCH" ] || refuse "the repository is on $cur, not $BRANCH"
dirty=$(cap git status --porcelain --untracked-files=no)
new=$(cap git status --porcelain -- src scripts configs eval_sets tests docs)
[ "$DRY" = 1 ] || [ -z "$dirty$new" ] || refuse "the tree is not clean: $(echo $dirty $new | head -c 300)"
x "$PY" "$HELPER" python-check --repo "$REPO" || refuse "the python (above)"
log "ancestry ok: lock $LOCKSHA ($SHAPE) on $BASESHA"
through ancestry

# --- 2-3. the re-merge -------------------------------------------------------------------------------
step "2 merge report (git merge-tree: nothing touched)"
MERGED=0
if [ "$DRY" = 0 ] && git merge-base --is-ancestor "$LOCKSHA" HEAD; then
  MERGED=1
  say "HEAD already contains the lock: merged before ($(git log --oneline -1 --merges --ancestry-path "$LOCKSHA..HEAD" | head -c 100))"
else
  if [ "$DRY" = 1 ]; then
    show git merge-tree --write-tree --name-only HEAD "$LOCK"
    show git diff --name-status HEAD '<tree>'
    show git diff --summary HEAD '<tree>'
    echo "      (no conflict, no mode change; report -> $S/merge_report.txt)"
  else
    mt=$(git merge-tree --write-tree --name-only HEAD "$LOCKSHA"); rc=$?
    TREE=$(echo "$mt" | head -1)
    R="$S/merge_report.txt"
    {
      echo "re-merge dry run $(date '+%F %T'): HEAD $(git rev-parse HEAD) ($BRANCH) + lock $LOCKSHA"
      if [ $rc = 0 ]; then echo "result: NO CONFLICT, tree $TREE"; else echo "result: CONFLICTS (exit $rc)"; fi
      echo "--- merge-tree"; echo "$mt" | tail -n +2
      if [ $rc = 0 ]; then
        echo "--- files the merge changes on $BRANCH"; git diff --name-status HEAD "$TREE"
        echo "--- mode changes"; git diff --summary HEAD "$TREE" | grep 'mode change' || echo "none"
      fi
    } > "$R"
    cat "$R"
    [ $rc = 0 ] || refuse "the re-merge conflicts ($R): it was clean in the trial; stop and look"
    if git diff --summary HEAD "$TREE" | grep -q 'mode change' && [ "$ACCEPT" = 0 ]; then
      refuse "the re-merge changes file modes ($R): inspect, then --accept-lock-diff"
    fi
    log "merge report clean: tree $TREE"
  fi
  step "3 the re-merge [GO]"
  if [ "$DO_MERGE" = 0 ]; then
    go_stop "the re-merge (runbook step 1)" "the dry run is clean (above; $S/merge_report.txt)" \
      "to merge: rerun with --merge (it merges $LOCK into $BRANCH with --no-ff, nothing else)"
  fi
  MSG="Merge branch '$V42' (tip ${LOCKSHA:-$LOCK}: the v4.2 cell lock) into $BRANCH"
  x git merge --no-ff --no-edit -m "$MSG" "${LOCKSHA}" || refuse "git merge failed: resolve by hand (git merge --abort)"
  if [ "$DRY" = 0 ]; then
    [ "$(git rev-parse 'HEAD^{tree}')" = "$TREE" ] || refuse "the merge's tree is not the dry run's ($TREE): look before going on"
    [ "$(git rev-parse HEAD^2)" = "$LOCKSHA" ] || refuse "HEAD's second parent is not the lock"
    if git diff --summary HEAD^1 HEAD | grep -q 'mode change' && [ "$ACCEPT" = 0 ]; then
      refuse "the merge changed file modes: look before going on"
    fi
    say "merged: $(git log --oneline -1)"; log "merged $(git rev-parse HEAD)"
  fi
fi
through merge
HEAD_SHA=$(cap git rev-parse HEAD)
[ "$DRY" = 1 ] && HEAD_SHA=HEAD

if [ "$DETACH" = 1 ] && [ "$DRY" = 0 ]; then
  RUNLOG="$S/run_$(date +%Y%m%d_%H%M%S).log"
  rest=(); for a in "${ARGS[@]}"; do [ "$a" = --detach ] || rest+=("$a"); done
  exec 9>&-
  setsid -f nohup bash "$ME" "${rest[@]}" > "$RUNLOG" 2>&1 < /dev/null
  say "detached: the rest runs in the background; follow $RUNLOG (checkpoints $S/steps.log)"
  exit 0
fi

# --- 4-5. tests, preflight, drives -------------------------------------------------------------------
step "4 the v4.3 tests"
if [ "$SKIP_TESTS" = 1 ]; then
  say "skipped (--skip-tests)"; log "tests skipped (--skip-tests) at $HEAD_SHA"
elif [ "$DRY" = 0 ] && [ "$(cat "$S/tests.ok" 2>/dev/null)" = "$HEAD_SHA" ]; then
  say "passed before at this commit ($S/tests.ok)"
else
  wait_mem "$TEST_GB" "the v4.3 tests"
  if [ "$DRY" = 1 ]; then
    show env MUJOCO_GL=egl nice -n 19 "$PY" -m pytest -q -p no:cacheprovider "${TESTS[@]}"
  else
    say "running (about 5 min; log $S/logs/tests.log)"
    MUJOCO_GL=egl nice -n 19 "$PY" -m pytest -q -p no:cacheprovider "${TESTS[@]}" \
      > "$S/logs/tests.log" 2>&1 < /dev/null 9>&- || { tail -15 "$S/logs/tests.log"; refuse "the tests failed ($S/logs/tests.log)"; }
    tail -1 "$S/logs/tests.log"; echo "$HEAD_SHA" > "$S/tests.ok"; log "tests passed at $HEAD_SHA"
  fi
fi
through tests

step "5 preflight and the fits' estimated tray drives"
if [ "$DRY" = 0 ] && [ "$(cat "$S/preflight.ok" 2>/dev/null)" = "$HEAD_SHA" ]; then
  say "READY before at this commit ($S/preflight.ok)"
elif [ "$DRY" = 1 ]; then
  show "$PY" scripts/v43_train_preflight.py; echo "      (must print READY)"
else
  "$PY" scripts/v43_train_preflight.py > "$S/logs/preflight.log" 2>&1 < /dev/null; rc=$?
  tail -3 "$S/logs/preflight.log"
  [ $rc = 0 ] && grep -q '^READY' "$S/logs/preflight.log" || refuse "the preflight is not READY ($S/logs/preflight.log)"
  echo "$HEAD_SHA" > "$S/preflight.ok"; log "preflight READY at $HEAD_SHA"
fi
x "$PY" "$HELPER" drives --repo "$REPO" --out "$S/estimated_tray_drives.json" || refuse "the estimated drives (above)"
through preflight

# --- 6-7. the baselines, in parts, then dev.json ------------------------------------------------------
step "6 the baselines on dev (parts: $PARTS; --jobs $JOBS)"
CHILD=""
on_signal() {
  if [ -n "$CHILD" ]; then
    say "interrupted: stopping the running part (process group $CHILD)"
    kill -TERM -- "-$CHILD" 2> /dev/null; wait "$CHILD" 2> /dev/null
    rm -f "$S/parts/$CUR.pid"
    log "interrupted during part $CUR (it reruns on resume)"
  fi
  exit 130
}
if [ "$DRY" = 0 ] && [ -e "$OUT" ]; then
  say "$OUT exists: the baselines are not rerun (they are fixed before training)"
  log "baselines: $OUT exists"
else
  x "$PY" "$HELPER" parts-check --repo "$REPO" --parts "$(parts_spec)" || refuse "the part table (above)"
  if [ "$RESET_PARTS" = 1 ]; then x mv "$S/parts" "$S/parts.reset_$(date +%Y%m%d_%H%M%S)"; x mkdir -p "$S/parts"; fi
  x "$PY" scripts/v43_baselines.py --dry-run || refuse "the baselines' dry run (above)"
  trap on_signal INT TERM HUP
  for CUR in $PARTS; do
    f="$S/parts/$CUR.json"; done_f="$S/parts/$CUR.done"; pidf="$S/parts/$CUR.pid"
    P=$(players_of "$CUR")
    if [ "$DRY" = 0 ] && [ -e "$done_f" ]; then
      read -r dc ds < "$done_f"
      [ "$dc" = "$HEAD_SHA" ] || refuse "part $CUR ran at ${dc:0:12}, HEAD is ${HEAD_SHA:0:12}: parts never mix commits (--reset-parts to rerun every part here)"
      [ -e "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$ds" ] || refuse "part $CUR's output changed or vanished since it finished ($f): --reset-parts"
      say "part $CUR: done before ($done_f), skipped"
      continue
    fi
    if [ "$DRY" = 0 ]; then
      if [ -e "$pidf" ] && kill -0 "$(cat "$pidf")" 2> /dev/null && grep -q v43_baselines "/proc/$(cat "$pidf")/cmdline" 2> /dev/null; then
        refuse "part $CUR is still running (pid $(cat "$pidf")) from an earlier run: wait for it or kill it, then rerun"
      fi
      pgrep -f 'scripts/v43_baselines.py' > /dev/null && refuse "a scripts/v43_baselines.py is running elsewhere: one baselines run at a time"
      rm -f "$pidf"
      if [ -e "$f" ]; then mv "$f" "$f.interrupted_$(date +%Y%m%d_%H%M%S)"; say "part $CUR: an unfinished output moved aside"; fi
    fi
    wait_mem "$(awk -v j="$JOBS" -v g="$JOB_GB" 'BEGIN {printf "%.1f", j * g}')" "baselines part $CUR"
    step "6 part $CUR: $P"
    if [ "$DRY" = 1 ]; then
      show nice -n 19 "$PY" scripts/v43_baselines.py --players $P --jobs "$JOBS" --out "$f"
      echo "      (log $S/logs/$CUR.log; then: $HELPER part-ok, and $done_f with the commit and sha256)"
      continue
    fi
    setsid nice -n 19 "$PY" scripts/v43_baselines.py --players $P --jobs "$JOBS" --out "$f" \
      > "$S/logs/$CUR.log" 2>&1 < /dev/null 9>&- &
    CHILD=$!; echo "$CHILD" > "$pidf"; log "part $CUR started pid $CHILD"
    wait "$CHILD"; rc=$?
    CHILD=""; rm -f "$pidf"
    [ $rc = 0 ] || { tail -15 "$S/logs/$CUR.log"; refuse "part $CUR failed (exit $rc; $S/logs/$CUR.log): rerun to retry it (the finished parts are kept)"; }
    "$PY" "$HELPER" part-ok --repo "$REPO" --file "$f" --players $P --head "$HEAD_SHA" || refuse "part $CUR's output (above)"
    echo "$HEAD_SHA $(sha256sum "$f" | cut -d' ' -f1)" > "$done_f"
    log "part $CUR done: $(tail -1 "$S/logs/$CUR.log")"
  done
  trap - INT TERM HUP
  step "7 merge the parts -> $OUT"
  x "$PY" "$HELPER" merge --repo "$REPO" --parts-dir "$S/parts" --names $PARTS --head "$HEAD_SHA" --out "$OUT" \
    || refuse "the merge (above)"
fi
x "$PY" "$HELPER" validate --repo "$REPO" --file "$OUT" || refuse "$OUT (above)"
log "baselines: $OUT valid"
through baselines

# --- 8. the table ------------------------------------------------------------------------------------
step "8 the targets table"
x "$PY" "$HELPER" table --repo "$REPO" --file "$OUT" --drives "$S/estimated_tray_drives.json" --out "$S/targets_table.md" \
  || refuse "the table (above)"
through table

# --- 9. go-point: the targets ------------------------------------------------------------------------
step "9 go-point: the targets [GO]"
committed() { git ls-files --error-unmatch "$1" > /dev/null 2>&1 && [ -z "$(git status --porcelain -- "$1")" ]; }
G=()
if [ "$DRY" = 1 ]; then
  show git ls-files --error-unmatch "$OUT"; show git status --porcelain -- "$OUT" "$TARGETS"
  show grep -c TBD "$TARGETS"; show grep -E '^\*Approved by the user on [0-9]{4}-[0-9]{2}-[0-9]{2}' "$TARGETS"
else
  committed "$OUT" || G+=("$OUT is not committed: cd $REPO && git add $OUT && git commit (after a mode check: git diff --cached --summary)")
  committed "$TARGETS" || G+=("$TARGETS has uncommitted changes")
  t=$(grep -c TBD "$TARGETS" 2> /dev/null || true)
  [ "${t:-0}" = 0 ] || G+=("$TARGETS holds $t TBD: fill them from $S/targets_table.md (runbook step 4; add each cell's estimated tray drives)")
  grep -qE '^\*Approved by the user on [0-9]{4}-[0-9]{2}-[0-9]{2}' "$TARGETS" || G+=("$TARGETS has no line '*Approved by the user on <YYYY-MM-DD>': the user's approval, first")
fi
if [ ${#G[@]} -gt 0 ] || [ "$DRY" = 1 ]; then
  go_stop "the targets (runbook steps 3-4): the user commits; this script never does" "${G[@]}" \
    "then rerun the same command: it goes on to round 1's checks"
fi
log "targets approved and committed"
through targets

# --- 10. go-point: round 1 ---------------------------------------------------------------------------
step "10 go-point: round 1 [GO]"
G=()
if [ "$DRY" = 1 ]; then
  show git ls-files --error-unmatch "$R1CFG"; show "$PY" "$HELPER" r1-check --repo "$REPO"
  show test -e "$L/GO_r1"
else
  committed "$R1CFG" || G+=("$R1CFG is not committed: cp configs/cell_scheduler_ppo.yaml $R1CFG (keep eval_paired_svf: 10, total_timesteps: 5000000), review, commit")
  if [ -e "$R1CFG" ]; then
    r1=$("$PY" "$HELPER" r1-check --repo "$REPO" 2>&1) || G+=("$r1")
  fi
  pgrep -f 'scripts/v43_baselines.py' > /dev/null && G+=("a baselines run is still running: round 1 never runs beside it")
  test -e "$L/GO_r1" || G+=("no $L/GO_r1: the user writes it (this script never does) once the targets are approved and the config committed")
fi
if [ ${#G[@]} -gt 0 ] || [ "$DRY" = 1 ]; then
  if [ "$DRY" = 0 ]; then
    rc_out=$("$PY" scripts/scheduler_round_check.py --round r1 --steps 5000000 2>&1) || true
    G+=("scheduler_round_check.py now says: $(echo "$rc_out" | head -12 | tr '\n' ' ')")
  else
    show "$PY" scripts/scheduler_round_check.py --round r1 --steps 5000000
  fi
  go_stop "round 1 (runbook steps 5-7)" "${G[@]}" "then rerun the same command: it dry-runs the launcher, then launches round 1"
fi
if [ "$DRY" = 1 ]; then
  show bash scripts/train_scheduler_v43.sh --round r1 --dry-run
  show nice -n 19 bash scripts/train_scheduler_v43.sh --round r1
  say "dry run ends here"; exit 0
fi
dr=$(bash scripts/train_scheduler_v43.sh --round r1 --dry-run 2>&1 9>&-); echo "$dr"
echo "$dr" | grep -q 'dry run: every check passed' || refuse "the launcher's dry run (above)"
nice -n 19 bash scripts/train_scheduler_v43.sh --round r1 9>&- || refuse "the launch (above)"
log "round 1 launched at $(git rev-parse HEAD)"
say "round 1 launched: progress $L/chain.log"
exit 0
