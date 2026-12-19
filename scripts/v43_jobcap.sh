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
# Each heavy job a v4.3 launcher starts goes through jobcap_run, which hands it to the module's
# slot (`v44_jobs.py slot -- CMD`, 2026-12-19): under ONE lock shared with every v4.4 launcher and
# runner and every checkout (~/.cache/polypanda/jobslot.lock; $V44_JOBSLOT_LOCK overrides it), it
# counts, starts CMD only with a slot (fewer than JOBCAP_CAP jobs), and keeps the lock until CMD
# is on the process list as a job (or has ended, or V43_JOBCAP_SETTLE seconds passed); without a
# slot it releases the lock and counts again every V43_JOBCAP_POLL seconds. So two seeds of one
# round, two v4.3 launchers, or a v4.3 and a v4.4 start, never both take the last slot; the job
# never holds the lock, and a launcher that dies holding it releases it with its process. A count
# that cannot be made is no slot. The launchers' memory checks are their own (final_cell_v43.sh
# also hands its memory floor to the slot: JOBCAP_MIN_AVAIL_MB). Before 2026-12-19 the lock was
# v4.3's own (/tmp/polypanda_v43_jobcap.lock), which v4.4's launchers never took.
#
# Needs REPO (the checkout) and PY (its python; the slot runs as `$PY -I .../v44_jobs.py`, stdlib
# only, so the job's environment is the launcher's). JOBCAP_LOG: a file the waiting and starting
# lines are appended to (default: stderr). Environment: V43_JOBCAP_POLL (seconds between counts
# while waiting, default 120), V43_JOBCAP_SETTLE (the longest the lock is held after a start,
# default 60), JOBCAP_MIN_AVAIL_MB (MemAvailable the start also needs, default none),
# V43_JOBCAP_PS (a `ps -eo pid=,ppid=,args=` listing counted instead of this machine's: tests).
JOBCAP_CAP=2      # polypanda.training.v44_jobs.CAP (tests/test_v43_jobcap.py checks they agree)
JOBCAP_LOG=${JOBCAP_LOG:-}

jobcap_count() {  # the jobs on the machine now; "?" if they cannot be counted (no lock: a check)
  local n ps=()
  if [ -n "${V43_JOBCAP_PS:-}" ]; then ps=(--ps "$V43_JOBCAP_PS"); fi
  n=$(cd "$REPO" && PYTHONPATH="$REPO/src" "$PY" -m polypanda.training.v44_jobs count "${ps[@]}" \
        2> /dev/null < /dev/null | head -1)
  if [[ "$n" =~ ^[0-9]+$ ]]; then echo "$n"; else echo "?"; fi
}

jobcap_fits() {   # $1 a count: one more job fits under the cap ("?" never does)
  [[ "$1" =~ ^[0-9]+$ ]] && [ "$1" -lt "$JOBCAP_CAP" ]
}

jobcap_run() {    # "$@" as one job once it has the machine's slot; returns its exit status
  local a what="" opt=()   # (JOBCAP_LABEL="..." jobcap_run ...: what waits, for the log lines)
  for a in "$@"; do case "$a" in *.py) what=$a; break ;; esac; done
  opt=(--label "${JOBCAP_LABEL:-$what}" --poll "${V43_JOBCAP_POLL:-120}" --settle "${V43_JOBCAP_SETTLE:-60}")
  if [ -n "$JOBCAP_LOG" ]; then opt+=(--log "$JOBCAP_LOG"); fi
  if [ -n "${JOBCAP_MIN_AVAIL_MB:-}" ]; then opt+=(--min-avail-mb "$JOBCAP_MIN_AVAIL_MB"); fi
  if [ -n "${V43_JOBCAP_PS:-}" ]; then opt+=(--ps "$V43_JOBCAP_PS"); fi
  "$PY" -I "$REPO/src/polypanda/training/v44_jobs.py" slot "${opt[@]}" -- "$@"
}
