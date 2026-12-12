#!/bin/bash
# Nightly cross-track regression sweep. Invoked by launchd at 3am local time.
# Runs `claude -p` against tools/nightly/sweep/PROMPT.md, which drives the
# `/sweep` slash command across all 6 tracks and compares against baselines.
# Logs to ~/av_runtime/logs/sweep/<date>.log, emails completion summary.

set -uo pipefail
# DO NOT set -e: we want to capture exit code, not abort early.

# launchd starts processes with a sparse PATH — set it explicitly.
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH

# Mark this as a nightly run so hardware-sensitive perf tests can self-skip.
export AV_NIGHTLY_RUN=1

REPO=/Users/philtullai/av
RUNTIME=/Users/philtullai/av_runtime
LOG_DIR="$RUNTIME/logs/sweep"
DATE=$(date +%Y-%m-%d)
LOG="$LOG_DIR/$DATE.log"
CLAUDE_TIMEOUT=5400  # 90 min hard ceiling — quick pass + up to 2 fresh Unity launches (Step 2.5) + analysis

mkdir -p "$LOG_DIR"

cd "$REPO" || { echo "FATAL: cannot cd to $REPO" > "$LOG"; exit 1; }

# 2026-11-03 — wrapper guards. Two silent failure modes had been counted as success:
#   * 7 nights (10-24..10-31) `claude -p` printed "Not logged in · Please run /login",
#     exit 1, after the Unity preflight had already run (project_cli_auth_blackout_2026-10).
#   * 5 sessions (10-23 x2, 10-24, 11-01, 11-03) the agent read PROMPT.md as a pasted
#     document, asked a clarifying question nobody could answer, and exited 0 with the
#     report untouched (feedback_nightly_prompt_misread_as_task).
# Exit codes: 3 = not logged in (nothing run), 2 = exit 0 but the report was not written.
REPORT="$REPO/data/reports/sweep_report.txt"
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
JOB_NAME=sweep
source "$REPO/tools/nightly/run_guards.sh" || {
  echo "FATAL: cannot source tools/nightly/run_guards.sh" > "$LOG"
  python3 "$REPO/tools/nightly/notify.py" "av sweep $DATE: WRAPPER FAILED — tools/nightly/run_guards.sh did not load" < "$LOG"
  exit 1
}

# Compose email subject. Tries three sources in order:
#   1. Parse data/reports/sweep_status.txt (the agent's per-track heartbeat
#      lines: `step_track_<name>_done score=<N> baseline=<N> delta=<N> [FLAG=...]`)
#      — most reliable, doesn't depend on the agent printing the summary literally.
#   2. Grep the log for a `^DATE SWEEP ...` line (legacy fallback).
#   3. Synthesize from exit code (TIMED OUT / WRAPPER FAILED / complete).
compose_subject() {
  local exit_code=$1 label="av sweep $DATE"
  local hb="$REPO/data/reports/sweep_status.txt"
  local have_hb=0 partial="" passed regressions flags worst_track worst_delta gate dedup
  # The heartbeat must be TONIGHT's (step0_started $DATE) and each track counts once —
  # the agent may re-run a track and write a second `_done` line (feedback_heartbeat_invariant_in_prompt).
  # A track's verdict line is `_done score=`; `step_track_<name>_fresh_done rc=` marks a Step-2.5 re-seed
  # (two of them made the 11-22 subject read passed=8/6).
  if [ -r "$hb" ] && grep -q "^step0_started $DATE" "$hb" && grep -q '^step_track_.*_done score=' "$hb"; then
    have_hb=1
    dedup=$(awk '/^step_track_.*_done score=/ {last[$1]=$0} END {for (k in last) print last[k]}' "$hb")
    # Per /sweep skill: regression = delta < -2.0. Flags are surfaced by the
    # agent in the FLAG= field (it applies the per-layer threshold itself).
    passed=$(printf '%s\n' "$dedup" | grep -c '^step_track_.*_done' 2>/dev/null || true)
    regressions=$(printf '%s\n' "$dedup" | awk '/^step_track_.*_done/ {
      if (match($0, /delta=(-?[0-9.]+)/)) {
        d = substr($0, RSTART+6, RLENGTH-6) + 0
        if (d < -2.0) c++
      }
    } END {print c+0}')
    flags=$(printf '%s\n' "$dedup" | grep -cE '^step_track_.*_done.*FLAG=' 2>/dev/null || true)
    read -r worst_track worst_delta < <(printf '%s\n' "$dedup" | awk '
      /^step_track_.*_done/ {
        name=$1; sub(/^step_track_/,"",name); sub(/_done/,"",name);
        if (match($0, /delta=(-?[0-9.]+)/)) {
          d = substr($0, RSTART+6, RLENGTH-6) + 0
          if (NR==1 || d < min_d) { min_d = d; min_n = name }
        }
      } END { if (min_n) print min_n, min_d; else print "none 0.0" }')
    partial="; heartbeat so far: $passed/6 tracks scored, regressions=$regressions — NOT a gate"
  fi
  guard_subject "$exit_code" "$label" "$partial" && return
  if [ "$have_hb" -eq 1 ]; then
    # 2026-11-22 — a gate is quoted only from a report THIS run wrote (that night the acc-sweep died on the
    # usage limit before its report and mailed gate=PASS from the previous night's file).
    if ! report_written_tonight; then
      echo "$label: $(guard_cause "$exit_code") — report NOT written$partial"
      return
    fi
    # Gate verdict: prefer the canonical "GATE: ..." line from sweep_report.txt
    # (which applies the layer->=95 rule too). Fall back to regressions-only
    # check if the report file isn't present.
    local report="$REPO/data/reports/sweep_report.txt"
    gate=""
    if [ -r "$report" ]; then
      gate=$(grep -E '^GATE:' "$report" | head -1 | awk '{print $2}')
    fi
    if [ -z "$gate" ]; then
      if [ "$regressions" -eq 0 ]; then gate=PASS; else gate=FAIL; fi
    fi
    echo "$label: SWEEP gate=$gate regressions=$regressions flags=$flags passed=$passed/6 worst=${worst_track}(${worst_delta})$(guard_subject_note "$exit_code")"
    return
  fi
  local legacy
  legacy=$(grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2} SWEEP ' "$LOG" 2>/dev/null | tail -1)
  if [ -n "$legacy" ]; then
    echo "av sweep $DATE: $legacy"
    return
  fi
  case "$exit_code" in
    124|143|137) echo "av sweep $DATE: TIMED OUT after ${CLAUDE_TIMEOUT}s" ;;
    0)           echo "av sweep $DATE: complete (exit=0, no heartbeat parsed)" ;;
    4|5)         echo "av sweep $DATE: no heartbeat parsed$(guard_subject_note "$exit_code")" ;;
    *)           echo "av sweep $DATE: WRAPPER FAILED (exit=$exit_code)" ;;
  esac
}

notify_on_exit() {
  local exit_code=$?
  release_job_lock
  local subject stale
  subject=$(compose_subject "$exit_code")
  # Non-empty when THIS run did not write its report: the mail shows it in place of the last report's gate.
  # Always passed — empty tells the renderer this run wrote the report it is about to show.
  stale=$(guard_stale_reason "$exit_code")
  tail -n 100 "$LOG" 2>/dev/null \
    | python3 "$REPO/tools/nightly/notify.py" "$subject" --job sweep --log "$LOG" --stale-report "$stale" \
    >>"$LOG" 2>&1 \
    || echo "notify.py failed (continuing)" >>"$LOG"
}
trap notify_on_exit EXIT

# Everything after the git pull — Unity preflight (acc-sweep), claude -p, watchdog, retention.
run_job() {

  echo "--- pre-flight cadence smoke test (10s on highway_65) ---"
  # Same gate as tools/nightly/acc-sweep/run.sh (calibration history and the five
  # 2026-08-12/13 defects are documented there and in SCRIPT_RUNBOOK.md). Added here
  # 2026-11-07 because PROMPT.md Step 2.5 now lets the lateral sweep spend up to two
  # fresh Unity launches a night; a starved Unity must veto them, not poison the pool.
  # dt_p95 <= 250 ms passes; the smoke recording goes to $RUNTIME/preflight_recordings
  # so latest_per_track() never scores a 10-second stub as a lap.
  PREFLIGHT_LOG="$RUNTIME/logs/sweep/preflight-$DATE.log"
  PREFLIGHT_REC_DIR="$RUNTIME/preflight_recordings"
  mkdir -p "$PREFLIGHT_REC_DIR"
  python3 -B tools/nightly/storage_guard.py prune-preflight --pool "$PREFLIGHT_REC_DIR" --repo "$REPO" --apply \
    || echo "preflight retention unavailable; preserving recordings"
  PREFLIGHT_START=$(date +%s)
  PREFLIGHT_EXIT=0
  caffeinate -di ./start_av_stack.sh --force --skip-unity-build-if-clean \
    --duration 10 --track-yaml tracks/highway_65.yml \
    --recording_dir "$PREFLIGHT_REC_DIR" > "$PREFLIGHT_LOG" 2>&1 || PREFLIGHT_EXIT=$?
  PREFLIGHT_DT_P95=$(PREFLIGHT_START="$PREFLIGHT_START" PREFLIGHT_REC_DIR="$PREFLIGHT_REC_DIR" /opt/homebrew/bin/python3 - <<'PYEOF' 2>/dev/null || echo 9999
import glob, os, sys
import h5py, numpy as np
start = float(os.environ.get("PREFLIGHT_START", "0"))
files = sorted(glob.glob(os.environ.get("PREFLIGHT_REC_DIR", "data/recordings") + "/*.h5"), key=os.path.getmtime)
files = [f for f in files if os.path.getmtime(f) >= start]
if not files:
    print(9999); sys.exit(0)
with h5py.File(files[-1], "r") as h:
    if "camera/timestamps" not in h:
        print(9999); sys.exit(0)
    ts = h["camera/timestamps"][:]
if len(ts) < 10:
    print(9999); sys.exit(0)
print(int(np.percentile(np.diff(ts), 95) * 1000))
PYEOF
)
  echo "preflight dt_p95: ${PREFLIGHT_DT_P95}ms (threshold <=250ms)"
  python3 -B tools/nightly/storage_guard.py mark-preflight --pool "$PREFLIGHT_REC_DIR" \
    --started "$PREFLIGHT_START" --dt-p95 "${PREFLIGHT_DT_P95:-9999}" --returncode "$PREFLIGHT_EXIT" --log "$PREFLIGHT_LOG" \
    || echo "preflight receipt unavailable; preserving recording"
  if [ "${PREFLIGHT_DT_P95:-9999}" -gt 250 ]; then
    export AV_NIGHTLY_NO_FRESH_E2E=1
    echo "PRE-FLIGHT FAIL — Step 2.5 fresh runs disabled tonight (env var set)"
  else
    echo "pre-flight PASS — Step 2.5 fresh-run budget available"
  fi
  echo

  # Storage (2026-10-01): nightly recordings store every 22nd camera image (≈1 Hz at
  # the real ~21.6 Hz; zero placeholders keep camera/images 1:1 with frames). The stack
  # still sees every frame. Full-rate recording is for /diagnose runs, not sweeps.
  export AV_RECORD_CAMERA_STRIDE=22

  echo "--- claude -p (model=sonnet-5, budget=\$10, max=${CLAUDE_TIMEOUT}s) ---"
  # MCP servers disabled: under launchd's non-interactive context, an
  # MCP server needing OAuth re-auth (e.g. Google Calendar) hangs the
  # whole process — strict-mcp-config + empty inline config skips them.
  # caffeinate -di: no idle/display sleep mid-run; covers the Unity launches Step 2.5 spawns
  # (2026-11-07 — the ACC wrapper has had this since 2026-08-13).
  caffeinate -di claude -p \
    --model claude-sonnet-5 \
    --output-format text \
    --permission-mode bypassPermissions \
    --max-budget-usd 10.00 \
    --no-session-persistence \
    --strict-mcp-config \
    --mcp-config '{"mcpServers":{}}' \
    --tools "Bash,Edit,Read,Write,Glob,Grep,TodoWrite" \
    < tools/nightly/sweep/PROMPT.md &
  CLAUDE_PID=$!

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
  kill "$WATCHDOG_PID" 2>/dev/null
  wait "$WATCHDOG_PID" 2>/dev/null
  echo

  echo "--- recordings retention (keep: referenced, <14 d, newest 3/track; bound: pool 60 GB, 30 GB free) ---"
  python3 tools/nightly/prune_recordings.py --apply --keep-days 14 --keep-per-track 3 \
    || echo "prune_recordings.py failed (continuing)"
  echo
}

{
  echo "=== sweep run start $(date -Iseconds) ==="
  echo "host:    $(hostname)"
  echo "pwd:     $(pwd)"
  echo "claude:  $(command -v claude || echo MISSING)"
  echo "git:     $(command -v git)"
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
    run_job_guarded
    check_run_did_work
  else
    EXIT=3
  fi
  echo

  echo "=== sweep run end exit=$EXIT $(date -Iseconds) ==="
} > "$LOG" 2>&1

ln -sf "$LOG" "$LOG_DIR/latest.log"
exit ${EXIT:-1}
