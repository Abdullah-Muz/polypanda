#!/bin/bash
# v4.4 unload v2, round 1: guarded launcher of the pilot (and its probes and gate reading) and the
# three seeds (NOT ARMED: the pre-registration is a CANDIDATE for the user's approval,
# docs/v4_4_preregistration.md on v44-candidates; nothing may run against it until the user
# approves it and a GO marker names its commit). Modelled on scripts/launch_place_v2.sh and on
# v4.2's round-3 launchers (~/scratch/logs/v42_unload_r3/launch_r3b2_pilot.sh, launch_r3b_seeds.sh,
# common.sh).
#
#   scripts/launch_unload_v2.sh pilot [--dry-run] [--nice N] [--job-pattern RE ...]
#   scripts/launch_unload_v2.sh seeds [--dry-run] [--nice N] [--at-once 1|2] [--job-pattern RE ...]
#   (--dry-run only: --repo DIR --branch NAME --logs DIR --runs DIR --python PY --mem-gb G
#    --jobs N --go FILE --ledger FILE, to rehearse the checks on another tree or machine state)
#
# pilot: configs/cell_unload_v2_ppo.yaml, seed 0, run cell_unload_v2_r1_pilot_seed0 (section 4:
#        "seed 0 of round 1's configs, 4M steps, training stream only"); then, once it has its
#        final checkpoint, the pilot's probes and its gate reading
#        (scripts/run_unload_v2_pilot_probes.py: probes A and B on 780600-780699 / 780700-780729,
#        the presentation of their hand-offs on 780300-780429, the consistency checks, then
#        v44_gates unload-pilot) into $HERE/pilot_probes/. The reading is not recorded here: the
#        user records it (v44_ledger record --kind pilot --skill unload_v2 --round 1) and writes
#        the seeds' GO line only after a GO.
# seeds: the same config, seeds 0, 1, 2, runs cell_unload_v2_r1_seed{0,1,2}, only after the
#        pilot's GO is recorded in the ledger (section 0: a NO-GO pilot ends its round; no seed of
#        it trains); --at-once 2 (default) seeds 0 and 1 together, then 2; --at-once 1 one by one.
#        They may train beside place v2 (section 4: two at once at most, the machine's cap).
#        Training only: the dev reads (scripts/evaluate_unload_v44.py) are run on their own.
# Logs and markers: ~/scratch/logs/v44_unload_v2_r1/; runs in ~/projects/polypanda/runs/.
#
# GO marker: ~/scratch/logs/v44/GO_UNLOAD_V2_R1 (v44_ledger.go_point), written by the user, never
#   by an agent:
#   prereg <40-hex: the commit that last changed docs/v4_4_preregistration.md>
#   pilot  <40-hex: the commit the pilot runs at>
#   seeds  <40-hex: the commit the seeds run at; written only after the pilot's GO is recorded>
# Refuses (nothing launched, nothing written) unless: the marker with the prereg line and this
# mode's line; this mode not launched before (<mode>.started; seeds: the pilot launched and done);
# no unload v2 training running; the ledger (~/scratch/logs/v44/ledger.jsonl) lets this step start
# (v44_ledger may: the bias check passed, the sets and the pool drawn, round 1 open, no pilot yet /
# its pilot recorded GO); the worktree at exactly the approved commit with a clean tracked tree;
# polypanda imported from this worktree's src (the shared .venv may point at another checkout);
# docs/v4_4_preregistration.md at HEAD, last changed at the marker's prereg commit, approved (its
# first line), no DRAFT or CANDIDATE banner and no marker, no DRAFT file beside it but the
# one-line "Superseded" pointer; the round sheet configs/cell_unload_v2_r1_sheet.yaml and the
# configs it names committed and loading (no marker left: the env template's G filled; B2's
# configs byte for byte v42-unload-r2's; the env B2's but section 4's one coupled change; the PPO
# config B2's but the env path; G's sweep reading committed, its G the sheet's and the env's:
# polypanda.training.unload_v2_round); no run dir or log of this round's runs; at most 2 jobs on
# the machine with this launch's (trainings, evaluations, probes, cell shifts:
# polypanda.training.v44_jobs); 3.5 GB a run plus 3 GB available (section 9). --dry-run prints
# every check and the exact commands, and writes nothing. Each training's count and start are one
# step under the machine's slot lock, shared with v4.3's launchers (`v44_jobs.py slot`: held until
# the training is on the process list), so a v4.3 and a v4.4 start never both take the last slot
# (before 2026-12-19 this launcher counted and started without it).
#
# Rounds 2 and 3 (--round 2|3; section 0: one change per round, committed before it trains; the
# ledger's round counter decides what may start): the same launcher on that round's files
# (polypanda.training.unload_v2_later): the sheet configs/cell_unload_v2_r<R>_sheet.yaml, the env
# configs/cell_unload_v2_r<R>.yaml and PPO configs/cell_unload_v2_r<R>_ppo.yaml (the base
# round's but the round's one change, its sha256 recorded; §17 B7: the base is the last round
# whose pilot was GO, else round 1), the pilot gate
# configs/cell_unload_v2_r<R>_pilot_gate.yaml (written and approved before the round runs), all
# committed; round 2's source rows committed; round 3 refused until its change's code and the
# user's approval are in. Runs cell_unload_v2_r<R>_{pilot_seed0,seed<s>}; GO marker
# ~/scratch/logs/v44/GO_UNLOAD_V2_R<R>; logs ~/scratch/logs/v44_unload_v2_r<R>/. The pilot's
# probes run with its committed gate (run_unload_v2_pilot_probes.py --round R --gate ...).
set -u
SELF=$(readlink -f "$0")
REPO=$HOME/projects/polypanda_v44code
BRANCH=v44-code
HERE=""
RUNS=$HOME/projects/polypanda/runs
GO=""
LEDGER=$HOME/scratch/logs/v44/ledger.jsonl
PY_OVERRIDE=""; MEM_OVERRIDE=""; JOBS_OVERRIDE=""
MODE=""; DRY=0; NICE=10; ATONCE=2; OVERRIDE=0; JOBPAT=(); RND=1
# Memory, in MiB (MemAvailable): section 9, 3.5 GB a process plus 3 GB free, two at once at most
# (v4.2's unload runs: 4 envs and the learner, as the place's).
PER_RUN_MB=3584; RESERVE_MB=3072; MAX_JOBS=2
gb() { awk -v m="$1" 'BEGIN {printf "%.1f", m / 1024}'; }
PILOT_SEED=0; SEEDS="0 1 2"
PREREG=docs/v4_4_preregistration.md; PREREG_DRAFT=docs/v4_4_preregistration_DRAFT.md
PROBES=scripts/run_unload_v2_pilot_probes.py
while [ $# -gt 0 ]; do
  case "$1" in
    pilot|seeds) MODE=$1; shift ;;
    --round) RND=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --nice) NICE=$2; shift 2 ;;
    --at-once) ATONCE=$2; shift 2 ;;
    --job-pattern) JOBPAT+=(--pattern "$2"); shift 2 ;;
    --repo) REPO=$2; OVERRIDE=1; shift 2 ;;
    --branch) BRANCH=$2; OVERRIDE=1; shift 2 ;;
    --logs) HERE=$2; OVERRIDE=1; shift 2 ;;
    --runs) RUNS=$2; OVERRIDE=1; shift 2 ;;
    --python) PY_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --mem-gb) MEM_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --jobs) JOBS_OVERRIDE=$2; OVERRIDE=1; shift 2 ;;
    --go) GO=$2; OVERRIDE=1; shift 2 ;;
    --ledger) LEDGER=$2; OVERRIDE=1; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -n "$MODE" ] || { echo "usage: launch_unload_v2.sh pilot|seeds [--round 1|2|3] [--dry-run] [--nice N] [--at-once 1|2]"; exit 2; }
case "$RND" in 1|2|3) ;; *) echo "--round is 1, 2 or 3"; exit 2 ;; esac
[ -n "$HERE" ] || HERE=$HOME/scratch/logs/v44_unload_v2_r$RND
[ -n "$GO" ] || GO=$HOME/scratch/logs/v44/GO_UNLOAD_V2_R$RND
PILOT_RUN=cell_unload_v2_r${RND}_pilot_seed0; SEEDRUN=cell_unload_v2_r${RND}_seed
if [ "$RND" = 1 ]; then
  CFG=configs/cell_unload_v2_ppo.yaml; ENVF=configs/cell_unload_v2.yaml
  SHEET=configs/cell_unload_v2_r1_sheet.yaml; GATE=""
  TRACKED="$SHEET $ENVF $CFG configs/cell_unload_r3b2.yaml configs/cell_unload_ppo_r3b2.yaml"
else
  CFG=configs/cell_unload_v2_r${RND}_ppo.yaml; ENVF=configs/cell_unload_v2_r$RND.yaml
  SHEET=configs/cell_unload_v2_r${RND}_sheet.yaml; GATE=configs/cell_unload_v2_r${RND}_pilot_gate.yaml
  # round 3's base is round 2's configs or round 1's (§17 B7: the last round whose pilot was GO;
  # the sheet's base.round, checked against the ledger by unload_v2_later check): both tracked
  BASE="configs/cell_unload_v2.yaml configs/cell_unload_v2_ppo.yaml"
  [ "$RND" = 3 ] && BASE="$BASE configs/cell_unload_v2_r2.yaml configs/cell_unload_v2_r2_ppo.yaml"
  TRACKED="$SHEET $ENVF $CFG $GATE $BASE"
fi
CHILD=${V44_UNLOAD_CHILD:-0}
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
wait_slot() {   # fewer than MAX_JOBS jobs, and PER_RUN_MB + RESERVE_MB available (a first wait,
  local n avail # no lock: slot() takes the slot itself under the machine's lock)
  while :; do
    n=$(njobs "$REPO/.venv/bin/python")
    avail=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1024}' /proc/meminfo)
    [ "$n" != "?" ] && [ "$n" -lt $MAX_JOBS ] && [ "$avail" -ge $((PER_RUN_MB + RESERVE_MB)) ] \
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
launched_at() { awk '{for (i = 1; i < NF; i++) if ($i == "at") print $(i + 1)}' "$STARTED" | head -1; }
train() {       # $1 config, $2 seed, $3 run name
  local rc
  wait_slot
  [ "$(git -C "$REPO" rev-parse HEAD)" = "$(launched_at)" ] \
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
  [ "$(git -C "$REPO" rev-parse HEAD)" = "$(launched_at)" ] \
    || { log "pilot probes NOT STARTED: HEAD moved since the launch"; return 1; }
  log "pilot probes start"
  ( cd "$REPO" && PYTHONPATH="$REPO/src" MUJOCO_GL="${MUJOCO_GL:-egl}" .venv/bin/python $PROBES \
      --run "$RUNS/$PILOT_RUN" --round "$RND" ${GATE:+--gate "$GATE"} \
      --out-dir "$HERE/pilot_probes" --nice "$NICE" \
      > "$HERE/pilot_probes.log" 2>&1 < /dev/null )
  rc=$?
  log "pilot probes ended exit $rc (reading: $HERE/pilot_probes/reading.json)"
}
if [ "$CHILD" = 1 ]; then
  [ $DRY = 0 ] && [ $OVERRIDE = 0 ] && [ -e "$STARTED" ] || { echo "child without its launch"; exit 1; }
  if [ "$MODE" = pilot ]; then
    train $CFG $PILOT_SEED $PILOT_RUN && probes
    log "PILOT DONE"
  elif [ "$ATONCE" = 2 ]; then
    train $CFG 0 ${SEEDRUN}0 &
    sleep 60
    train $CFG 1 ${SEEDRUN}1 &
    wait
    train $CFG 2 ${SEEDRUN}2
    log "SEEDS DONE"
  else
    for s in $SEEDS; do train $CFG $s ${SEEDRUN}$s; done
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
say "unload v2 round $RND, $MODE$([ $DRY = 1 ] && echo ' (DRY RUN: nothing will be launched or written)'), repo $REPO, branch $BRANCH, logs $HERE, runs $RUNS, GO $GO, ledger $LEDGER"
[ $OVERRIDE = 1 ] && [ $DRY = 0 ] && { say "REFUSED: --repo/--branch/--logs/--runs/--python/--mem-gb/--jobs/--go/--ledger are for --dry-run only"; exit 3; }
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
if pgrep -f "name cell_unload_v2_" > /dev/null; then
  bad "an unload v2 training is running: $(pgrep -af 'name cell_unload_v2_' | head -2 | tr '\n' ';' | cut -c1-200)"
else ok "no unload v2 training running"; fi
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
  if git show "HEAD:$PREREG" | grep -Eq '^#.*\b(DRAFT|CANDIDATE)\b|\*\*(DRAFT|CANDIDATE)'; then
    bad "$PREREG has a DRAFT or CANDIDATE heading or banner: only the user-approved final runs"
  else ok "$PREREG has no DRAFT or CANDIDATE banner"; fi
  if [ -n "$PY" ]; then
    out=$(git show "HEAD:$PREREG" | PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.unload_v2_round prereg - 2>&1)
    echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
    echo "$out" | grep -q '^ok: ' || FAIL=1
  fi
else
  PR=""
  bad "no $PREREG at HEAD: the pre-registration is not approved (still $PREREG_DRAFT?)"
fi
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
for f in $TRACKED $PROBES; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 && ok "committed: $f" || bad "not committed: $f"
done
if [ -n "$PY" ] && [ "$RND" = 1 ]; then
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.unload_v2_round check --repo . --mode "$MODE" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
  g_reading=$(PYTHONPATH="$REPO/src" "$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["g"]["reading"])' "$SHEET" 2>/dev/null)
  if [ -n "$g_reading" ]; then
    git ls-files --error-unmatch "$g_reading" > /dev/null 2>&1 && ok "committed: G's reading $g_reading" \
      || bad "not committed: G's reading $g_reading"
  fi
elif [ -n "$PY" ]; then
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.training.unload_v2_later check --repo . --round "$RND" --ledger "$LEDGER" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
  if [ "$RND" = 2 ]; then   # the rows round 2's values were read from, committed
    srcs=$(PYTHONPATH="$REPO/src" "$PY" -c 'import sys, yaml; [print(f["path"]) for f in yaml.safe_load(open(sys.argv[1]))["change"]["source"]["files"]]' "$SHEET" 2>/dev/null)
    for s in $srcs; do
      git ls-files --error-unmatch "$s" > /dev/null 2>&1 && ok "committed: round 2's source rows $s" \
        || bad "not committed: round 2's source rows $s"
    done
  fi
else
  bad "the round's content checks need python"
fi

# the ledger: the round counter's rules (section 0: one pilot per round; a NO-GO pilot ends its
# round; the seeds only after the pilot's GO; the sets and the pool drawn before a pilot)
if [ -n "$PY" ]; then
  out=$(PYTHONPATH="$REPO/src" nice -n 19 "$PY" -m polypanda.evaluation.v44_ledger may --ledger "$LEDGER" \
        --skill unload_v2 --round "$RND" --step "$MODE" 2>&1)
  echo "$out" | sed 's/^/  /' | while IFS= read -r l; do say "$l"; done
  echo "$out" | grep -q '^ok: ' || FAIL=1
fi

# run dirs and logs (this round's names only: nothing of v4.2's can match)
for n in $RUNNAMES; do
  case "$n" in cell_unload_v2_r${RND}_*) ;; *) bad "run name $n"; continue ;; esac
  [ -e "$RUNS/$n" ] && bad "run dir $RUNS/$n exists" || ok "no run dir $n yet"
  [ -e "$HERE/$n.log" ] && bad "log $HERE/$n.log exists" || ok "no log $n.log yet"
done
if [ "$MODE" = pilot ]; then
  for s in $SEEDS; do [ -e "$RUNS/${SEEDRUN}$s" ] && bad "a seed's run dir exists before the pilot: ${SEEDRUN}$s"; done
  [ -e "$HERE/pilot_probes" ] && bad "$HERE/pilot_probes exists before the pilot"
fi

# resources: at most 2 jobs on the machine with this launch's (trainings, evaluations, probes,
# cell shifts: polypanda.training.v44_jobs), 3.5 GB a run plus 3 GB free (section 9)
if [ -n "$JOBS_OVERRIDE" ]; then n=$JOBS_OVERRIDE
elif [ -n "$PY" ]; then n=$(njobs "$PY")
else n="?"; fi
if [ "$n" = "?" ]; then bad "the jobs on the machine cannot be counted (polypanda.training.v44_jobs)"; n=$MAX_JOBS; fi
if [ -n "$MEM_OVERRIDE" ]; then avail=$(awk -v g="$MEM_OVERRIDE" 'BEGIN {printf "%d", g * 1024}')
else avail=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1024}' /proc/meminfo); fi
need=$((PER_RUN_MB * ATONCE + RESERVE_MB))
what="$(gb $PER_RUN_MB) a run x $ATONCE + $(gb $RESERVE_MB) free"
[ $((n + ATONCE)) -le $MAX_JOBS ] && ok "$n jobs running, $ATONCE more at once: at most $MAX_JOBS" \
  || bad "$n jobs running and $ATONCE more would be over $MAX_JOBS at once$([ "$MODE" = seeds ] && echo ' (--at-once 1?)')"
[ "$avail" -ge "$need" ] && ok "$(gb $avail) GB available, $(gb $need) needed ($what)" \
  || bad "$(gb $avail) GB available, $(gb $need) needed ($what)"

# the exact commands
say "the commands (from $REPO, PYTHONPATH=$REPO/src, nice $NICE; each after a slot: < $MAX_JOBS jobs, $(gb $((PER_RUN_MB + RESERVE_MB))) GB available, counted and started under the machine's slot lock):"
cmd() { echo "    PYTHONPATH=$REPO/src .venv/bin/python -I src/polypanda/training/v44_jobs.py slot --label $3 --log $CHAIN --min-avail-mb $((PER_RUN_MB + RESERVE_MB))${JOBPAT[*]:+ ${JOBPAT[*]}} -- nice -n $NICE /usr/bin/time -v .venv/bin/python scripts/train.py --config $1 --seed $2 --name $3 --runs-dir $RUNS > $HERE/$3.log 2>&1 < /dev/null"; }
if [ "$MODE" = pilot ]; then
  cmd $CFG $PILOT_SEED $PILOT_RUN
  echo "  then: PYTHONPATH=$REPO/src MUJOCO_GL=${MUJOCO_GL:-egl} .venv/bin/python $PROBES --run $RUNS/$PILOT_RUN --round $RND${GATE:+ --gate $GATE} --out-dir $HERE/pilot_probes --nice $NICE > $HERE/pilot_probes.log 2>&1"
elif [ "$ATONCE" = 2 ]; then
  echo "  together:"; cmd $CFG 0 ${SEEDRUN}0; cmd $CFG 1 ${SEEDRUN}1
  echo "  then:"; cmd $CFG 2 ${SEEDRUN}2
else for s in $SEEDS; do cmd $CFG $s ${SEEDRUN}$s; done; fi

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
setsid -f env V44_UNLOAD_CHILD=1 bash "$SELF" "$MODE" --round "$RND" --nice "$NICE" --at-once "$ATONCE" "${PASS[@]}" \
  > "$HERE/$MODE.out" 2>&1 < /dev/null 9>&-
say "LAUNCHED $MODE detached: progress $CHAIN, output $HERE/$MODE.out, logs $HERE/<run>.log"
