# v4.3's launchers under the machine's job cap (sourced, not run: scripts/train_scheduler_v43.sh,
# scripts/train_scheduler_raw_v43.sh, scripts/final_cell_v43.sh, probes/v43_physics_fixture.sh).
#
# At most JOBCAP_CAP heavy PolyPanda jobs at once on the machine, whichever release or checkout
# started them (a training, an evaluation, the baselines, a reading, a set build, a cell shift).
# v4.4's launchers count them with polypanda.training.v44_jobs; v4.3's count them with the same
# module (the same file, byte for byte, on both branches), so both families share one cap: a job
# and its own workers count once, a wrapper (`/usr/bin/time`, `nice`, `uv run`) never, nor another
# project's Python, nor the counter's own process tree.
#
# Each heavy job a v4.3 launcher starts waits for a slot first: fewer than JOBCAP_CAP jobs on the
# machine. A count that cannot be made ("?") is no slot. While a launcher counts and starts a job
# it holds a lock ($V43_JOBCAP_LOCK, flock), kept until the started job is on the process list
# (V43_JOBCAP_SETTLE seconds), so two seeds of one round, or two v4.3 launchers, never both take
# the last slot. The job itself never holds the lock. The launchers' memory checks are their own
# and unchanged.
#
# Needs REPO (the checkout) and PY (its python). JOBCAP_LOG: a file the waiting lines are appended
# to (default: stderr). Environment: V43_JOBCAP_LOCK (default /tmp/polypanda_v43_jobcap.lock),
# V43_JOBCAP_POLL (seconds between counts while waiting, default 120), V43_JOBCAP_SETTLE (default
# 10), V43_JOBCAP_PS (a `ps -eo pid=,ppid=,args=` listing counted instead of this machine's: tests).
JOBCAP_CAP=2      # polypanda.training.v44_jobs.CAP (tests/test_v43_jobcap.py checks they agree)
JOBCAP_LOG=${JOBCAP_LOG:-}
JOBCAP_N=""

jobcap_count() {  # the jobs on the machine now; "?" if they cannot be counted
  local n ps=()
  if [ -n "${V43_JOBCAP_PS:-}" ]; then ps=(--ps "$V43_JOBCAP_PS"); fi
  n=$(cd "$REPO" && PYTHONPATH="$REPO/src" "$PY" -m polypanda.training.v44_jobs count "${ps[@]}" \
        2> /dev/null < /dev/null | head -1)
  if [[ "$n" =~ ^[0-9]+$ ]]; then echo "$n"; else echo "?"; fi
}

jobcap_fits() {   # $1 a count: one more job fits under the cap ("?" never does)
  [[ "$1" =~ ^[0-9]+$ ]] && [ "$1" -lt "$JOBCAP_CAP" ]
}

jobcap_say() {
  if [ -n "$JOBCAP_LOG" ]; then echo "$(date '+%F %T') $*" >> "$JOBCAP_LOG"
  else echo "$(date '+%F %T') $*" >&2; fi
}

jobcap_wait() {   # returns once a slot is free ($1: what waits, for the log); JOBCAP_N: the count
  while :; do
    JOBCAP_N=$(jobcap_count)
    if jobcap_fits "$JOBCAP_N"; then return 0; fi
    jobcap_say "${1:+$1: }waiting for a job slot: $JOBCAP_N jobs on the machine, at most $JOBCAP_CAP at once"
    sleep "${V43_JOBCAP_POLL:-120}"
  done
}

jobcap_lock() {   # the launchers' lock (held: JOBCAP_FD)
  exec {JOBCAP_FD}>> "${V43_JOBCAP_LOCK:-/tmp/polypanda_v43_jobcap.lock}"
  flock "$JOBCAP_FD"
}

jobcap_start() {  # under jobcap_lock, a slot found: runs "$@" (without the lock's descriptor),
  local pid rc    # releases the lock once it is on the process list, returns its exit status
  "$@" {JOBCAP_FD}>&- &
  pid=$!
  sleep "${V43_JOBCAP_SETTLE:-10}"
  flock -u "$JOBCAP_FD"
  exec {JOBCAP_FD}>&-
  wait "$pid" && rc=0 || rc=$?
  return "$rc"
}

jobcap_run() {    # "$@" as one job once a slot is free; returns its exit status
  local a what=""
  for a in "$@"; do case "$a" in *.py) what=$a; break ;; esac; done
  jobcap_lock
  jobcap_wait "$what"
  jobcap_start "$@"
}
