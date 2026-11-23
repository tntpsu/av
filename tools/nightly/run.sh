#!/bin/bash
# Nightly test-fix wrapper. Invoked by launchd at 2am local time.
# Sets up env, pulls main, runs the test suite itself (tools/nightly/run_suite.sh),
# then runs `claude -p` against tools/nightly/PROMPT.md to classify the finished
# logs under a hard 60-min timeout, logs to ~/av_runtime/logs/nightly/<date>.log,
# and emails a completion summary on every exit (success or failure).

set -uo pipefail
# DO NOT set -e: we want to capture exit code, not abort early.

# launchd starts processes with a sparse PATH — set it explicitly.
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH

# Mark this as a nightly run so hardware-sensitive perf tests can self-skip;
# Mac mini under 3am+pytest+stack-spawn load can't honor sub-20ms budgets.
export AV_NIGHTLY_RUN=1

REPO=/Users/philtullai/av
RUNTIME=/Users/philtullai/av_runtime
LOG_DIR="$RUNTIME/logs/nightly"
DATE=$(date +%Y-%m-%d)
LOG="$LOG_DIR/$DATE.log"
CLAUDE_TIMEOUT=3600  # 60 min hard ceiling for the agent; the suite runs before it, in run_suite.sh
SUITE_SUMMARY=/tmp/nightly_pytest_summary.txt

mkdir -p "$LOG_DIR"

cd "$REPO" || { echo "FATAL: cannot cd to $REPO" > "$LOG"; exit 1; }

# 2026-11-03 — wrapper guards. Two silent failure modes had been counted as success:
#   * 7 nights (10-24..10-31) `claude -p` printed "Not logged in · Please run /login",
#     exit 1, after the Unity preflight had already run (project_cli_auth_blackout_2026-10).
#   * 5 sessions (10-23 x2, 10-24, 11-01, 11-03) the agent read PROMPT.md as a pasted
#     document, asked a clarifying question nobody could answer, and exited 0 with the
#     report untouched (feedback_nightly_prompt_misread_as_task).
# Exit codes: 3 = not logged in (nothing run), 2 = exit 0 but the report was not written.
REPORT="$REPO/data/reports/nightly_test_report.txt"
auth_ok() {
  local st
  st=$(claude auth status 2>&1 </dev/null || true)
  if printf '%s' "$st" | grep -q '"loggedIn": *true'; then
    echo "auth OK: $(printf '%s' "$st" | grep -oE '"email": *"[^"]*"' | head -1)"
    return 0
  fi
  echo "NOT LOGGED IN — claude auth status returned: $st"
  echo "Run 'claude auth login' (or /login inside an interactive claude) on the Mac mini. Skipping tonight's run."
  return 1
}
# 2026-11-22 — report_mtime, check_run_did_work, the usage-limit class (4, retried once after the reset),
# the USD-budget class (5) and the cross-job run lock (6) are shared by the four wrappers.
JOB_NAME=nightly
source "$REPO/tools/nightly/run_guards.sh" || {
  echo "FATAL: cannot source tools/nightly/run_guards.sh" > "$LOG"
  python3 "$REPO/tools/nightly/notify.py" "av nightly $DATE: WRAPPER FAILED — tools/nightly/run_guards.sh did not load" < "$LOG"
  exit 1
}

# "17 failed, 5241 passed, 20 skipped" from run_suite.sh's summary — the suite's own result, even when the agent wrote no report.
suite_counts() {
  local line
  line=$(sed -n 's/^suite_summary=//p' "$SUITE_SUMMARY" 2>/dev/null)
  [ -z "$line" ] && { echo "did not complete"; return; }
  printf '%s' "$line" | sed -E 's/ in [0-9.]+s.*//; s/, [0-9]+ warnings?//'
  local timing
  timing=$(sed -n 's/^timing_failed_ids=//p' "$SUITE_SUMMARY" 2>/dev/null | wc -w | tr -d ' ')
  [ "${timing:-0}" -gt 0 ] && printf '; %s solve-timing failed' "$timing"
  return 0
}

# Compose email subject. Tries three sources in order:
#   1. Parse data/reports/nightly_test_report.txt (the agent's structured
#      report — most reliable, doesn't depend on the agent printing the
#      summary line literally to stdout).
#   2. Grep the log for a `^DATE FIXES=...` line (legacy fallback).
#   3. Synthesize from exit code (TIMED OUT / WRAPPER FAILED / complete).
compose_subject() {
  local exit_code=$1 label="av nightly $DATE"
  guard_subject "$exit_code" "$label" "; suite: $(suite_counts)" && return
  local report="$REPO/data/reports/nightly_test_report.txt"
  # Only trust a report written tonight — a stale one would mask a no-work night.
  if [ -r "$report" ] && head -3 "$report" | grep -q "$DATE"; then
    local fixed real_breaks flaky delivery
    fixed=$(grep -E '^Fixed:' "$report" | head -1 | awk '{print $2}')
    real_breaks=$(grep -E '^Real breaks' "$report" | head -1 | awk '{print $4}')
    flaky=$(grep -E '^Flaky:' "$report" | head -1 | awk '{print $2}')
    delivery=$(grep -E 'step6_done delivery=' "$REPO/data/reports/nightly_status.txt" 2>/dev/null \
                 | tail -1 | sed -nE 's/.*delivery=([a-z_]+).*/\1/p')
    [ -z "$delivery" ] && delivery=local_only
    # RUBRIC.md's all-green report is the single line "<DATE> — PASS (<N> tests)" and the agent prints no
    # FIXES= line on that path: every green night was mailed as "complete (exit=0, no report parsed)".
    local green
    green=$(head -1 "$report" | sed -nE "s/^$DATE — (PASS \([0-9]+ tests\)).*/\1/p")
    if [ -n "$green" ]; then
      echo "$label: $green FIXES=0 REAL_BREAKS=0 FLAKY=0 delivery=$delivery$(guard_subject_note "$exit_code")"
      return
    fi
    if [ -n "$fixed" ] && [ -n "$real_breaks" ] && [ -n "$flaky" ]; then
      echo "$label: FIXES=$fixed REAL_BREAKS=$real_breaks FLAKY=$flaky delivery=$delivery$(guard_subject_note "$exit_code")"
      return
    fi
  fi
  local legacy
  legacy=$(grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2} FIXES=' "$LOG" 2>/dev/null | tail -1)
  if [ -n "$legacy" ]; then
    echo "av nightly $DATE: $legacy"
    return
  fi
  case "$exit_code" in
    124|143|137) echo "av nightly $DATE: TIMED OUT after ${CLAUDE_TIMEOUT}s" ;;
    0)           echo "av nightly $DATE: complete (exit=0, no report parsed)" ;;
    4|5)         echo "av nightly $DATE: no report parsed$(guard_subject_note "$exit_code")" ;;
    *)           echo "av nightly $DATE: WRAPPER FAILED (exit=$exit_code)" ;;
  esac
}

# Email on every exit, even unexpected ones (git conflict, kill, etc).
notify_on_exit() {
  local exit_code=$?
  release_job_lock
  local subject stale
  subject=$(compose_subject "$exit_code")
  # Non-empty when THIS run did not write its report: the mail shows it in place of the last report's gate.
  # Always passed — empty tells the renderer this run wrote the report it is about to show.
  stale=$(guard_stale_reason "$exit_code")
  tail -n 100 "$LOG" 2>/dev/null \
    | python3 "$REPO/tools/nightly/notify.py" "$subject" --job nightly --log "$LOG" --stale-report "$stale" \
    >>"$LOG" 2>&1 \
    || echo "notify.py failed (continuing)" >>"$LOG"
}
trap notify_on_exit EXIT

# Everything after the git pull — Unity preflight (acc-sweep), claude -p, watchdog, retention.
run_job() {

  echo "--- claude -p (model=sonnet-5, budget=\$5, max=${CLAUDE_TIMEOUT}s) ---"
  # Background claude (stdin redirected from PROMPT.md to avoid the
  # variadic-flag collision with --tools that bit us before).
  # MCP servers disabled: under launchd's non-interactive context, an
  # MCP server needing OAuth re-auth (e.g. Google Calendar) hangs the
  # whole process — strict-mcp-config + empty inline config skips them.
  claude -p \
    --model claude-sonnet-5 \
    --output-format text \
    --permission-mode bypassPermissions \
    --max-budget-usd 5.00 \
    --no-session-persistence \
    --strict-mcp-config \
    --mcp-config '{"mcpServers":{}}' \
    --tools "Bash,Edit,Read,Write,Glob,Grep,TodoWrite" \
    < tools/nightly/PROMPT.md &
  CLAUDE_PID=$!

  # Watchdog: SIGTERM after CLAUDE_TIMEOUT, SIGKILL if still alive 5s later.
  ( sleep "$CLAUDE_TIMEOUT"
    if kill -0 "$CLAUDE_PID" 2>/dev/null; then
      echo
      echo "=== TIMEOUT after ${CLAUDE_TIMEOUT}s — killing pid=$CLAUDE_PID ==="
      kill -TERM "$CLAUDE_PID" 2>/dev/null
      sleep 5
      kill -KILL "$CLAUDE_PID" 2>/dev/null
    fi
  ) &
  WATCHDOG_PID=$!

  wait "$CLAUDE_PID"
  EXIT=$?
  # Cancel watchdog if claude finished on its own.
  kill "$WATCHDOG_PID" 2>/dev/null
  wait "$WATCHDOG_PID" 2>/dev/null
  echo
}

{
  echo "=== nightly run start $(date -Iseconds) ==="
  echo "host:    $(hostname)"
  echo "pwd:     $(pwd)"
  echo "claude:  $(command -v claude || echo MISSING)"
  echo "git:     $(command -v git)"
  echo "gh:      $(command -v gh || echo MISSING)"
  echo "git head before pull: $(git rev-parse --short HEAD)"
  echo

  echo "--- git fetch + pull ---"
  git fetch origin
  git checkout main
  git pull --ff-only origin main
  echo "git head after pull:  $(git rev-parse --short HEAD)"
  echo

  echo "--- auth check (claude auth status) — before any Unity or claude -p ---"
  if auth_ok; then
    REPORT_MTIME_BEFORE=$(report_mtime)
    echo
    echo "--- pytest (tools/nightly/run_suite.sh) — the wrapper runs the suite; the agent reads the finished logs ---"
    HEARTBEAT="$REPO/data/reports/nightly_status.txt"
    echo "step0_started $DATE $(date -Iseconds)" > "$HEARTBEAT"
    HEARTBEAT="$HEARTBEAT" tools/nightly/run_suite.sh /tmp
    cat "$SUITE_SUMMARY" 2>/dev/null || echo "run_suite.sh wrote no summary"
    # What is already uncommitted under tests/ BEFORE the agent edits anything. PROMPT.md Step 6 branches, pushes and opens a PR only
    # when this file exists and is empty: its `git add tests/` cannot tell the human's work from a fix (2026-11-22: 14 such files).
    git status --porcelain -- tests/ > "/tmp/nightly_dirty_before_$DATE.txt"
    echo "tests/ uncommitted before the agent: $(wc -l < "/tmp/nightly_dirty_before_$DATE.txt" | tr -d ' ') file(s)"
    echo
    run_job_guarded
    check_run_did_work
  else
    EXIT=3
  fi
  echo

  echo "=== nightly run end exit=$EXIT $(date -Iseconds) ==="
} > "$LOG" 2>&1

ln -sf "$LOG" "$LOG_DIR/latest.log"
exit ${EXIT:-1}
