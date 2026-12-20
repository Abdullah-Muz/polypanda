#!/bin/bash
# v4.4 plumbing (v44-code5; NOT pre-registered): run CMD as ONE job under the machine's slot AND the
# user's rule beside a v4.2 stage (polypanda.training.v44_v42rule: at most one v4.3/v4.4 job beside
# a v4.2 stage, 7 GB available, no launcher left waiting; v4.3's scripts/v43_jobcap.sh jobcap_plan).
#
#   bash scripts/v44_slot.sh [--label L] [--log FILE] [--per-mb M] [--reserve-mb M] [--poll S]
#       [--no-wait] [--python PY] [--job-pattern RE ...] [--ps FILE] [--avail-mb M] -- CMD ...
#
# Each look: `python -m polypanda.training.v44_v42rule plan` (this checkout's src), then
#   - a v4.2 stage runs and there is no room beside it: CMD is NOT STARTED, exit 76 (no waiting);
#   - no slot now (no v4.2 stage): wait --poll seconds (default 120) and look again, or with
#     --no-wait start nothing, exit 75;
#   - a slot: `v44_jobs.py slot --no-wait --slots S --min-avail-mb F -- CMD` (the count and the
#     start under the shared lock, v4.3's too; S and F the plan's: beside a v4.2 stage one slot more
#     than the job, which the stage keeps between its cells, and at least 7 GB); a slot found taken
#     under the lock (75) is planned again, never waited for with a stale plan.
# Exit: CMD's status (128 + N if signal N ended it), 75 or 76 as above, 2 a usage error.
# This wrapper is bash, never a job (v44_jobs counts Python processes only), so it may wait; it
# re-reads the v4.2 rule at every look. Memory: §9's 3.5 GB a job plus 3 GB free by default.
# PY: --python, else $V44_SLOT_PY, else this checkout's .venv/bin/python, else python3. The
# lines (waiting, starting, NOT STARTED) go to --log, else stderr. --ps / --avail-mb: a test's
# process listing and MemAvailable (the slot reads --ps too, and the real MemAvailable). They would
# hide a v4.2 stage or the cap, so they are refused (exit 2, nothing started) unless the test-only
# switch V44_SLOT_TEST=1 is set under pytest (PYTEST_CURRENT_TEST set); a hand-run step under a
# wrapper that carries them refuses its real set anyway (v44_v42rule.under_slot_problems).
# The plan's output is eval'd only if its stdout is nothing but PLAN_*=<shlex-quoted> lines (its
# stderr is never captured into it); beside a v4.2 stage a slot found taken under the lock stops
# at once (76), never waits for a re-plan.
#
# The hand-run steps (docs/v4_4_RUN_ORDER.md: the set and pool builds, the one-shots, the chain) run
# under it, and refuse their real sets otherwise (v44_v42rule.under_slot_problems); so do the
# readings that exec into the slot (polypanda.training.v44_selfslot) and the launchers' trainings.
set -u
HERE_DIR=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REPO=$(dirname "$HERE_DIR")
PY=${V44_SLOT_PY:-}
LABEL=""; LOG=""; PER=3584; RESERVE=3072; POLL=120; NOWAIT=0; PSF=""; AVAIL=""; PAT=(); TESTOPT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --label) LABEL=$2; shift 2 ;;
    --log) LOG=$2; shift 2 ;;
    --per-mb) PER=$2; shift 2 ;;
    --reserve-mb) RESERVE=$2; shift 2 ;;
    --poll) POLL=$2; shift 2 ;;
    --no-wait) NOWAIT=1; shift ;;
    --python) PY=$2; shift 2 ;;
    --job-pattern) PAT+=(--pattern "$2"); shift 2 ;;
    --ps) PSF=$2; TESTOPT="$TESTOPT --ps"; shift 2 ;;
    --avail-mb) AVAIL=$2; TESTOPT="$TESTOPT --avail-mb"; shift 2 ;;
    --) shift; break ;;
    *) echo "v44_slot.sh: unknown option $1 (CMD goes after --)" >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: v44_slot.sh [options] -- CMD ..." >&2; exit 2; }
if [ -n "$TESTOPT" ] && { [ "${V44_SLOT_TEST:-}" != 1 ] || [ -z "${PYTEST_CURRENT_TEST:-}" ]; }; then
  echo "v44_slot.sh: REFUSED:$TESTOPT: a test's stand-in for the machine (it would hide a v4.2 stage or the cap); only with V44_SLOT_TEST=1 under pytest. Nothing started." >&2
  exit 2
fi
# the plan's stdout, eval'd only if every line is a PLAN_*=<shlex-quoted> assignment
PLAN_LINE_RE="^PLAN_[A-Z0-9_]+=([A-Za-z0-9@%+=:,./_-]*|'([^']|'\"'\"')*')\$"
plan_eval() {
  local l
  [ -n "$1" ] || return 1
  while IFS= read -r l; do [[ $l =~ $PLAN_LINE_RE ]] || return 1; done <<< "$1"
  eval "$1"
}
if [ -z "$PY" ]; then
  if [ -x "$REPO/.venv/bin/python" ]; then PY=$REPO/.venv/bin/python; else PY=python3; fi
fi
if [ -z "$LABEL" ]; then
  for a in "$@"; do case "$a" in *.py) LABEL=$(basename "$a" .py); break ;; esac; done
  [ -n "$LABEL" ] || LABEL=$(basename "$1")
fi
say() {
  local line
  line="$(date '+%F %T') $LABEL: $*"
  if [ -n "$LOG" ]; then echo "$line" >> "$LOG"; else echo "$line" >&2; fi
}
OPT=(--per-mb "$PER" --reserve-mb "$RESERVE")
[ -n "$PSF" ] && OPT+=(--ps "$PSF")
[ -n "$AVAIL" ] && OPT+=(--avail-mb "$AVAIL")
while :; do
  out=$(PYTHONPATH="$REPO/src" "$PY" -m polypanda.training.v44_v42rule plan --shell "${OPT[@]}" \
          "${PAT[@]}" < /dev/null)        # stdout only: its stderr (a warning) goes to ours
  st=$?
  PLAN_STATUS=""; PLAN_WHY=""; PLAN_SLOTS=""; PLAN_FLOOR_MB=""; PLAN_V42=""
  case $st in
    0|1|2) plan_eval "$out" || { say "NOT STARTED: the plan's output is not PLAN_* assignments: $(echo "$out" | head -1 | cut -c1-160)"; exit 2; } ;;
    *) say "NOT STARTED: the plan cannot be made (exit $st; its error on stderr)"; exit 2 ;;
  esac
  [ "$PLAN_STATUS" = "$st" ] || { say "NOT STARTED: the plan's status $PLAN_STATUS is not its exit $st"; exit 2; }
  if [ "$PLAN_STATUS" = 2 ]; then
    say "NOT STARTED: $PLAN_WHY (the user's rule beside a v4.2 stage: at most one v4.3/v4.4 job beside it, 7 GB available, no launcher left waiting)"
    exit 76
  fi
  if [ "$PLAN_STATUS" = 1 ]; then
    if [ $NOWAIT = 1 ]; then say "no job slot: $PLAN_WHY"; exit 75; fi
    say "waiting for a job slot: $PLAN_WHY"
    sleep "$POLL"
    continue
  fi
  SLOT=(--no-wait --label "$LABEL" --slots "$PLAN_SLOTS" --min-avail-mb "$PLAN_FLOOR_MB")
  [ -n "$LOG" ] && SLOT+=(--log "$LOG")
  [ -n "$PSF" ] && SLOT+=(--ps "$PSF")
  "$PY" -I "$REPO/src/polypanda/training/v44_jobs.py" slot "${SLOT[@]}" "${PAT[@]}" -- "$@"
  rc=$?
  if [ $rc = 75 ]; then           # the slot was taken under the lock: plan again
    if [ "$PLAN_V42" = 1 ]; then  # beside a v4.2 stage: stop now, no pause before a re-plan (M1)
      say "NOT STARTED: the slot beside the v4.2 stage was taken meanwhile (the user's rule beside a v4.2 stage: at most one v4.3/v4.4 job beside it, no launcher left waiting)"
      exit 76
    fi
    [ $NOWAIT = 1 ] && exit 75
    sleep "$POLL"
    continue
  fi
  exit $rc
done
