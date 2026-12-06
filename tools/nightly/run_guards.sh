#!/bin/bash
# Shared run guards for the four launchd wrappers (nightly, sweep, acc-sweep, process-health).
# SOURCED, never executed. The wrapper sets LOG, REPORT, RUNTIME, DATE, CLAUDE_TIMEOUT and JOB_NAME and
# defines run_job() (which leaves claude's exit code in EXIT) before it calls run_job_guarded.
#
# Exit classes — the wrapper's exit code and the email subject:
#   2  exit 0 but the report was not written
#   3  claude is not logged in
#   4  the account's usage limit ended the run          (retried once after the reset when it is near)
#   5  --max-budget-usd ended the run
#   6  another nightly job held the run lock too long   (nothing was run)
#
# 2026-11-22 — the acc-sweep died at 04:18 on "You've hit your session limit · resets 6:10am": an
# interactive session at 01:10 had opened the 5-hour usage window the 02:00–05:00 jobs share. It exited 1
# and still mailed gate=PASS, because the subject and the HTML badge both read the PREVIOUS night's report.
# A result is quoted only from a report THIS run wrote (report_written_tonight).

LIMIT_RETRY_MAX_WAIT_S=${LIMIT_RETRY_MAX_WAIT_S:-14400}      # wait at most 4 h for the reset ...
LIMIT_RETRY_LATEST_START=${LIMIT_RETRY_LATEST_START:-0800}   # ... and start a retry only before 08:00 local
LIMIT_RETRY_GRACE_S=${LIMIT_RETRY_GRACE_S:-120}
JOB_LOCK_DIR=${JOB_LOCK_DIR:-$RUNTIME/locks/nightly_job.lock}
JOB_LOCK_MAX_WAIT_S=${JOB_LOCK_MAX_WAIT_S:-7200}
JOB_LOCK_POLL_S=${JOB_LOCK_POLL_S:-30}

# tests/test_nightly_run_guards.py replaces these two. caffeinate: an idle Mac must not sleep through the wait.
guard_sleep() {
  if command -v caffeinate >/dev/null 2>&1; then caffeinate -i sleep "$1"; else sleep "$1"; fi
}
guard_now()   { date +%s; }

guard_file_mtime() {
  if [ "$(uname -s)" = Darwin ]; then
    stat -f %m "$1" 2>/dev/null
  else
    stat -c %Y "$1" 2>/dev/null
  fi
}
report_mtime() { guard_file_mtime "$REPORT" || echo 0; }
report_written_tonight() {
  [ -n "${REPORT_MTIME_BEFORE:-}" ] && [ "$(report_mtime)" != "$REPORT_MTIME_BEFORE" ]
}

# The log holds every attempt; a verdict reads only the last one.
attempt_begin() {
  ATTEMPT_LOG_OFFSET=$(wc -c < "$LOG" 2>/dev/null | tr -d ' ')
  ATTEMPT_LOG_OFFSET=${ATTEMPT_LOG_OFFSET:-0}
}
attempt_log() { tail -c "+$(( ${ATTEMPT_LOG_OFFSET:-0} + 1 ))" "$LOG" 2>/dev/null; }

# The CLI's own lines, anchored at the line start — an agent may QUOTE any of them in its summary.
# Read the output, never the pipeline status: under pipefail an early-exiting reader fails a match.
not_logged_in_line() { attempt_log | grep -E '^Not logged in' | head -1; }
usage_limit_line()   { attempt_log | grep -E "^(You.{1,3}ve hit your [A-Za-z0-9 -]*limit|Claude (AI )?usage limit reached)" | head -1; }
usd_budget_line()    { attempt_log | grep -E '^Error: Exceeded USD budget' | head -1; }

guard_tz_date() {
  local tz=$1; shift
  if [ -n "$tz" ]; then TZ="$tz" date "$@"; else date "$@"; fi
}

guard_epoch_date() {
  local tz=$1 epoch=$2 format=$3
  if [ "$(uname -s)" = Darwin ]; then
    guard_tz_date "$tz" -r "$epoch" "$format"
  else
    guard_tz_date "$tz" -d "@$epoch" "$format"
  fi
}

# "... resets 6:10am (America/New_York)" -> the epoch of the next 06:10 in that zone. Prints nothing and
# fails on any other shape: a weekly limit names a day, and a day-scale wait is not a retry.
limit_reset_epoch() {
  local line=$1 now=${2:-} clock h m ap tz day epoch
  [ -n "$now" ] || now=$(guard_now)
  clock=$(printf '%s\n' "$line" | sed -nE 's/.*resets ([0-9]{1,2})(:([0-9]{2}))? ?([AaPp][Mm]).*/\1|\3|\4/p')
  [ -n "$clock" ] || return 1
  IFS='|' read -r h m ap <<< "$clock"
  m=${m:-00}
  ap=$(printf '%s' "$ap" | tr '[:lower:]' '[:upper:]')
  tz=$(printf '%s\n' "$line" | sed -nE 's/.*resets [^(]*\(([A-Za-z_]+(\/[A-Za-z_+-]+)+)\).*/\1/p')
  day=$(guard_epoch_date "$tz" "$now" +%Y-%m-%d)
  if [ "$(uname -s)" = Darwin ]; then
    epoch=$(guard_tz_date "$tz" -j -f '%Y-%m-%d %I:%M:%S %p' "$day $h:$m:00 $ap" +%s 2>/dev/null)
  else
    epoch=$(guard_tz_date "$tz" -d "$day $h:$m:00 $ap" +%s 2>/dev/null)
  fi
  [ -n "$epoch" ] || return 1
  [ "$epoch" -le "$now" ] && epoch=$(( epoch + 86400 ))
  echo "$epoch"
}

# One nightly job inside run_job at a time: a retry must not meet another job's Unity on port 8000.
acquire_job_lock() {
  local waited=0 holder age
  case "$JOB_LOCK_DIR" in
    */nightly_job.lock) ;;
    *) echo "job lock: unexpected path '$JOB_LOCK_DIR' — running without it"; return 0 ;;
  esac
  mkdir -p "$(dirname "$JOB_LOCK_DIR")" 2>/dev/null
  until mkdir "$JOB_LOCK_DIR" 2>/dev/null; do
    if [ ! -d "$JOB_LOCK_DIR" ]; then
      echo "job lock: cannot create $JOB_LOCK_DIR — running without it"
      return 0
    fi
    holder=$(cat "$JOB_LOCK_DIR/pid" 2>/dev/null)
    age=$(( $(date +%s) - $(guard_file_mtime "$JOB_LOCK_DIR" || date +%s) ))
    if { [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; } || { [ -z "$holder" ] && [ "$age" -gt 60 ]; }; then
      echo "job lock: holder pid=${holder:-none} is gone — clearing a stale lock"
      rm -rf "$JOB_LOCK_DIR"
      continue
    fi
    [ "$waited" -ge "$JOB_LOCK_MAX_WAIT_S" ] && return 1
    [ "$waited" -eq 0 ] && echo "job lock: held by pid=${holder:-?} ($(cat "$JOB_LOCK_DIR/job" 2>/dev/null)) — waiting up to ${JOB_LOCK_MAX_WAIT_S}s"
    guard_sleep "$JOB_LOCK_POLL_S"
    waited=$(( waited + JOB_LOCK_POLL_S ))
  done
  echo "$$" > "$JOB_LOCK_DIR/pid"
  echo "${JOB_NAME:-?}" > "$JOB_LOCK_DIR/job"
  JOB_LOCK_HELD=1
}
release_job_lock() {
  [ "${JOB_LOCK_HELD:-0}" = 1 ] && rm -rf "$JOB_LOCK_DIR"
  JOB_LOCK_HELD=0
}

run_job_locked() {
  acquire_job_lock || return 1
  attempt_begin
  run_job
  release_job_lock
  return 0
}

# run_job under the lock, and once more after the reset when the account's usage limit ended it.
run_job_guarded() {
  local line now reset wait start late
  LIMIT_RETRY_NOTE=""
  if ! run_job_locked; then
    echo "NOT RUN — another nightly job held $JOB_LOCK_DIR for over ${JOB_LOCK_MAX_WAIT_S}s — exit 6"
    EXIT=6
    return 0
  fi
  [ "${EXIT:-1}" -ne 0 ] || return 0
  line=$(usage_limit_line)
  [ -n "$line" ] || return 0
  LIMIT_RETRY_NOTE=", not retried"
  now=$(guard_now)
  reset=$(limit_reset_epoch "$line" "$now")
  if [ -z "$reset" ]; then
    echo "USAGE LIMIT — no retry: no clock time in '$line'"
    return 0
  fi
  wait=$(( reset - now + LIMIT_RETRY_GRACE_S ))
  start=$(guard_epoch_date "" "$(( now + wait ))" +%H%M)
  if [ "$wait" -gt "$LIMIT_RETRY_MAX_WAIT_S" ] || [ "$start" -ge "$LIMIT_RETRY_LATEST_START" ]; then
    echo "USAGE LIMIT — no retry: the reset is ${wait}s away and a retry would start at $start (limits: ${LIMIT_RETRY_MAX_WAIT_S}s, before $LIMIT_RETRY_LATEST_START)"
    return 0
  fi
  echo "USAGE LIMIT — $line"
  echo "waiting ${wait}s, until $(guard_epoch_date "" "$(( now + wait ))" +%H:%M), then retrying once"
  guard_sleep "$wait"
  # A machine that slept wakes late — possibly on another day, with $DATE and the heartbeat a night old.
  late=$(( $(guard_now) - now - wait ))
  start=$(guard_epoch_date "" "$(guard_now)" +%H%M)
  if [ "$late" -gt 900 ] || [ "$start" -ge "$LIMIT_RETRY_LATEST_START" ]; then
    echo "USAGE LIMIT — no retry: woke at $start, ${late}s after the planned time (limits: 900s late, before $LIMIT_RETRY_LATEST_START)"
    return 0
  fi
  echo
  echo "=== retry after the usage-limit reset $(date -Iseconds) ==="
  if run_job_locked; then
    LIMIT_RETRY_NOTE=", retried once"
  else
    echo "USAGE LIMIT — retry not run: another nightly job held $JOB_LOCK_DIR for over ${JOB_LOCK_MAX_WAIT_S}s"
    LIMIT_RETRY_NOTE=", retry blocked by another job"
  fi
}

check_run_did_work() {
  local line
  [ "${EXIT:-1}" -eq 6 ] && return
  # The agent's own output is in $LOG by now (the block's redirect).
  if [ -n "$(not_logged_in_line)" ]; then
    echo "claude -p reported it is not logged in — exit 3"
    EXIT=3
    return
  fi
  if [ "${EXIT:-1}" -ne 0 ]; then
    line=$(usage_limit_line)
    if [ -n "$line" ]; then
      LIMIT_KIND=$(printf '%s\n' "$line" | sed -nE 's/^You.{1,3}ve hit your ([A-Za-z0-9 -]*limit).*/\1/p')
      LIMIT_RESET_TEXT=$(printf '%s\n' "$line" | sed -nE 's/.*(resets [^(]*[^( ]).*/\1/p')
      echo "USAGE LIMIT — claude -p stopped on the account's usage limit ($line) — exit 4"
      EXIT=4
      return
    fi
    line=$(usd_budget_line)
    if [ -n "$line" ]; then
      USD_BUDGET_HIT=$(printf '%s\n' "$line" | sed -nE 's/.*\(([0-9.]+)\).*/\1/p')
      echo "BUDGET EXCEEDED — claude -p stopped on --max-budget-usd ($line) — exit 5"
      EXIT=5
      return
    fi
  fi
  if [ "${EXIT:-1}" -eq 0 ] && ! report_written_tonight; then
    echo "NO WORK DONE — exit 0 but $REPORT was not written (agent asked a clarifying question?) — exit 2"
    EXIT=2
  fi
}

guard_cause() {
  local kind=${LIMIT_KIND:-usage limit} reset=${LIMIT_RESET_TEXT:-reset time unknown}
  case "$1" in
    4) echo "USAGE LIMIT ($kind, $reset${LIMIT_RETRY_NOTE:-})" ;;
    5) echo "BUDGET EXCEEDED (\$${USD_BUDGET_HIT:-?})" ;;
    124|143|137) echo "TIMED OUT after ${CLAUDE_TIMEOUT}s" ;;
    *)
      if [ "${LIMIT_RETRY_NOTE:-}" = ", retried once" ]; then
        echo "INCOMPLETE (exit=$1 on the retry after a usage-limit reset)"
      else
        echo "INCOMPLETE (exit=$1)"
      fi ;;
  esac
}

# The subject for a run with no result of its own. Returns 1 when there is a result to report
# (the caller composes it and appends guard_subject_note). $3 = an optional suffix.
guard_subject() {
  local code=$1 label=$2 suffix=${3:-}
  case "$code" in
    3) echo "$label: NOT LOGGED IN — run 'claude auth login' on the Mac mini" ;;
    2) echo "$label: NO WORK DONE — exit 0 but the report was not written$suffix" ;;
    6) echo "$label: NOT RUN — another nightly job held the run lock for over $(( JOB_LOCK_MAX_WAIT_S / 60 )) min$suffix" ;;
    4|5)
      report_written_tonight && return 1
      echo "$label: $(guard_cause "$code") — report NOT written$suffix" ;;
    *) return 1 ;;
  esac
}

# Appended to a real result: the run wrote its report and then did not end cleanly, or is a second attempt.
guard_subject_note() {
  case "$1" in
    0) [ "${LIMIT_RETRY_NOTE:-}" = ", retried once" ] && echo " [2nd attempt, after a usage-limit reset]" ;;
    4|5|124|143|137) echo " [$(guard_cause "$1") after the report was written]" ;;
    *) echo " [exit=$1 after the report was written]" ;;
  esac
  return 0
}

# Empty when THIS run wrote the report; otherwise what the email shows in place of the last report's gate.
guard_stale_reason() {
  report_written_tonight && return 0
  case "$1" in
    2) echo "NO WORK DONE" ;;
    3) echo "NOT LOGGED IN" ;;
    4) echo "USAGE LIMIT" ;;
    5) echo "BUDGET EXCEEDED" ;;
    6) echo "NOT RUN" ;;
    124|143|137) echo "TIMED OUT" ;;
    *) echo "INCOMPLETE" ;;
  esac
}
