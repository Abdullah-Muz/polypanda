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
# V43_JOBCAP_PS (a `ps -eo pid=,ppid=,args=` listing counted instead of this machine's: tests),
# V43_JOBCAP_AVAIL_GB (the GB available jobcap_plan reads instead of `free -g`'s: tests).
#
# A CELL STAGE'S FORKS (§17 B2 of the v4.4 text, pending the user's approval): each fork of a
# `run_v43_cell.py --jobs N` stage is a job of its own, so a stage at --jobs 2 fills the cap by
# itself and one at --jobs 3 is over it. Before each cell, final_cell_v43.sh and
# probes/v43_physics_fixture.sh ask jobcap_plan for the cell's --jobs: the fewest of the shifts
# asked for, the free slots and the shifts the memory allows (at most the cap: never 3); they then
# take that many slots at once (JOBCAP_SLOTS: `slot --slots N`) with JOBCAP_NO_WAIT (`--no-wait`),
# so a slot found taken under the lock is planned again, never waited for with a stale N. With one
# slot free a cell's shifts run one at a time. The shifts' seeds and outputs are the same at every
# --jobs (scripts/run_v43_cell.py: one fresh fork per shift whatever N, results in seed order).
# WHILE A v4.2 STAGE RUNS (the user's rule; ~/scratch/claude/v43start/V43_START_RUNBOOK.md): at most
# one v4.3/v4.4 heavy job beside it, started only with at least JOBCAP_V42_FLOOR_GB available, and
# no launcher left waiting (a waiting launcher would take the next free slot on its own, e.g. the
# moment v4.2 is between cells). A v4.2 stage is its launcher (dev_cell_v42.sh, final_cell_v42.sh:
# they take no slot) or a counted run_v42_cell.py job; between two of its cells the stage keeps
# one slot (jobcap_plan asks the slot for one more than the cell's shifts). A launcher that finds
# no room beside a v4.2 stage stops (jobcap_plan's status 2) instead of waiting.
JOBCAP_CAP=2      # polypanda.training.v44_jobs.CAP (tests/test_v43_jobcap.py checks they agree)
JOBCAP_LOG=${JOBCAP_LOG:-}
JOBCAP_NO_SLOT=75         # polypanda.training.v44_jobs.NO_SLOT: `slot --no-wait` started nothing
JOBCAP_V42_FLOOR_GB=7     # beside a v4.2 stage: at least this much available (free -g)
# a v4.2 stage's launcher (a shell running it), on a `ps -eo pid=,ppid=,args=` line
JOBCAP_V42_LAUNCHER_RE='^[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]+([^[:space:]]*/)?(ba)?sh[[:space:]](.*[[:space:]/])?(dev|final)_cell_v42\.sh([[:space:]]|$)'
# a v4.2 stage's runner, on a `count --list` job line
JOBCAP_V42_RUNNER_RE='^job: .*scripts/run_v42_cell\.py([[:space:]]|$)'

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
  local a what="" opt=()   # (JOBCAP_LABEL="..." jobcap_run ...: what waits, for the log lines;
  #                          JOBCAP_SLOTS=N: the slots it takes, a cell stage at --jobs N;
  #                          JOBCAP_NO_WAIT=1: no slot, nothing started, $JOBCAP_NO_SLOT returned)
  for a in "$@"; do case "$a" in *.py) what=$a; break ;; esac; done
  opt=(--label "${JOBCAP_LABEL:-$what}" --poll "${V43_JOBCAP_POLL:-120}" --settle "${V43_JOBCAP_SETTLE:-60}")
  if [ -n "$JOBCAP_LOG" ]; then opt+=(--log "$JOBCAP_LOG"); fi
  if [ -n "${JOBCAP_MIN_AVAIL_MB:-}" ]; then opt+=(--min-avail-mb "$JOBCAP_MIN_AVAIL_MB"); fi
  if [ -n "${JOBCAP_SLOTS:-}" ]; then opt+=(--slots "$JOBCAP_SLOTS"); fi
  if [ "${JOBCAP_NO_WAIT:-0}" = 1 ]; then opt+=(--no-wait); fi
  if [ -n "${V43_JOBCAP_PS:-}" ]; then opt+=(--ps "$V43_JOBCAP_PS"); fi
  "$PY" -I "$REPO/src/polypanda/training/v44_jobs.py" slot "${opt[@]}" -- "$@"
}

jobcap_avail_gb() {   # the memory available now, GB (free -g); V43_JOBCAP_AVAIL_GB instead: tests
  if [ -n "${V43_JOBCAP_AVAIL_GB:-}" ]; then echo "$V43_JOBCAP_AVAIL_GB"; return; fi
  free -g | awk '/^Mem:/ {print $7}'
}

jobcap_listing() {    # the process listing the plan reads (this machine's, or V43_JOBCAP_PS's)
  if [ -n "${V43_JOBCAP_PS:-}" ]; then cat "$V43_JOBCAP_PS"; else ps -eo pid=,ppid=,args=; fi
}

jobcap_plan() {   # $1 the parallel shifts asked for, $2 GB a shift, $3 GB kept free: a cell's plan
  # Sets JOBCAP_PLAN_JOBS (the cell's --jobs), JOBCAP_PLAN_SLOTS (what jobcap_run takes:
  # JOBCAP_SLOTS), JOBCAP_PLAN_FLOOR_MB (its JOBCAP_MIN_AVAIL_MB), JOBCAP_PLAN_V42 (1: a v4.2
  # stage runs) and JOBCAP_PLAN_WHY (why nothing starts now). Status: 0 start now; 1 nothing now,
  # look again later; 2 nothing now and no waiting either (a v4.2 stage runs): stop.
  local want=$1 per=$2 reserve=$3 avail list n listing v42jobs=0 launcher=0 free mem held others x
  JOBCAP_PLAN_JOBS=0; JOBCAP_PLAN_SLOTS=0; JOBCAP_PLAN_FLOOR_MB=0; JOBCAP_PLAN_V42=0
  JOBCAP_PLAN_WHY=""
  avail=$(jobcap_avail_gb); [[ "$avail" =~ ^[0-9]+$ ]] || avail=0
  local ps=()
  if [ -n "${V43_JOBCAP_PS:-}" ]; then ps=(--ps "$V43_JOBCAP_PS"); fi
  list=$(cd "$REPO" && PYTHONPATH="$REPO/src" "$PY" -m polypanda.training.v44_jobs count --list \
           "${ps[@]}" 2> /dev/null < /dev/null) || list=""
  n=$(head -1 <<< "$list"); [[ "$n" =~ ^[0-9]+$ ]] || n="?"
  if listing=$(jobcap_listing 2> /dev/null); then
    grep -qE "$JOBCAP_V42_LAUNCHER_RE" <<< "$listing" && launcher=1
  else
    launcher=1                    # no listing to read: a v4.2 stage may run (the safe side)
  fi
  if [ "$n" != "?" ]; then v42jobs=$(grep -cE "$JOBCAP_V42_RUNNER_RE" <<< "$list" || true); fi
  if [ $launcher = 1 ] || [ "$v42jobs" -gt 0 ]; then JOBCAP_PLAN_V42=1; fi
  if [ "$n" = "?" ]; then
    JOBCAP_PLAN_WHY="the jobs on the machine cannot be counted (polypanda.training.v44_jobs)"
    return $(( JOBCAP_PLAN_V42 ? 2 : 1 ))
  fi
  free=$(( JOBCAP_CAP - n )); [ $free -lt 0 ] && free=0
  mem=0; [ "$avail" -ge "$reserve" ] && mem=$(( (avail - reserve) / per ))
  if [ $JOBCAP_PLAN_V42 = 1 ]; then
    held=$(( v42jobs == 0 ? 1 : 0 ))     # the stage between two cells keeps its slot
    others=$(( n - v42jobs ))
    if [ $others -gt 0 ]; then
      JOBCAP_PLAN_WHY="a v4.2 stage runs and $others other job(s) already beside it (at most one v4.3/v4.4 job beside a v4.2 stage)"
      return 2
    fi
    if [ "$avail" -lt "$JOBCAP_V42_FLOOR_GB" ]; then
      JOBCAP_PLAN_WHY="a v4.2 stage runs: ${avail} GB available, at least $JOBCAP_V42_FLOOR_GB GB needed beside it"
      return 2
    fi
    JOBCAP_PLAN_JOBS=$want
    for x in 1 $(( free - held )) $mem; do [ "$x" -lt $JOBCAP_PLAN_JOBS ] && JOBCAP_PLAN_JOBS=$x; done
    if [ $JOBCAP_PLAN_JOBS -lt 1 ]; then
      JOBCAP_PLAN_JOBS=0
      JOBCAP_PLAN_WHY="a v4.2 stage runs ($v42jobs of its shifts now, $n jobs on the machine, at most $JOBCAP_CAP): no slot beside it, ${avail} GB available"
      return 2
    fi
    JOBCAP_PLAN_SLOTS=$(( JOBCAP_PLAN_JOBS + held ))
    JOBCAP_PLAN_FLOOR_MB=$(( JOBCAP_PLAN_JOBS * per + reserve ))
    [ $JOBCAP_PLAN_FLOOR_MB -lt "$JOBCAP_V42_FLOOR_GB" ] && JOBCAP_PLAN_FLOOR_MB=$JOBCAP_V42_FLOOR_GB
    JOBCAP_PLAN_FLOOR_MB=$(( JOBCAP_PLAN_FLOOR_MB * 1024 ))
    return 0
  fi
  JOBCAP_PLAN_JOBS=$want
  for x in $free $mem; do [ "$x" -lt $JOBCAP_PLAN_JOBS ] && JOBCAP_PLAN_JOBS=$x; done
  if [ $JOBCAP_PLAN_JOBS -lt 1 ]; then
    JOBCAP_PLAN_JOBS=0
    JOBCAP_PLAN_WHY="$n jobs on the machine, at most $JOBCAP_CAP at once; ${avail} GB available, $(( per + reserve )) GB needed for one shift"
    return 1
  fi
  JOBCAP_PLAN_SLOTS=$JOBCAP_PLAN_JOBS
  JOBCAP_PLAN_FLOOR_MB=$(( (JOBCAP_PLAN_JOBS * per + reserve) * 1024 ))
  return 0
}
