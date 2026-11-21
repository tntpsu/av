#!/bin/bash
# The nightly test suite, run by tools/nightly/run.sh BEFORE the agent starts: the full parallel suite, then its failures re-run one at a
# time. Plain shell has no 600 s tool ceiling and no agent turn to end early — on 2026-11-18 and 11-21 the agent backgrounded the suite,
# sent a "waiting" message, `claude -p` exited, and the report was never written (exit 2, NO WORK DONE).
#
# Usage: tools/nightly/run_suite.sh [out_dir] [pytest targets...]     (defaults: /tmp, tests/)
# Writes nightly_pytest.log, nightly_pytest_timing.log, nightly_failed_ids.txt, nightly_pytest_serial.log, nightly_pytest_summary.txt in
# out_dir and appends step1 lines to $HEARTBEAT when set. Tests marked solve_timing time a solve on the wall clock: they pass serially even at
# launchd Background priority but not beside 11 other workers (2026-11-21), so they run alone, after the parallel suite.
set -uo pipefail

OUT=${1:-/tmp}
shift || true
if [ "$#" -eq 0 ]; then set -- tests/; fi
SUITE_TIMEOUT=${SUITE_TIMEOUT:-2700}
SERIAL_TIMEOUT=${SERIAL_TIMEOUT:-1200}
SERIAL_MAX=${SERIAL_MAX:-100}
HB=${HEARTBEAT:-/dev/null}

run_with_timeout() {   # macOS has no timeout(1)
  local limit=$1; shift
  "$@" &
  local pid=$!
  ( sleep "$limit"; kill -TERM "$pid" 2>/dev/null; sleep 5; kill -KILL "$pid" 2>/dev/null ) &
  local dog=$!
  wait "$pid"; local rc=$?
  kill "$dog" 2>/dev/null; wait "$dog" 2>/dev/null
  return $rc
}

# pytest.ini forces --color=yes; BSD sed cannot strip the escapes, so the logs are written without them.
failed_ids() { sed -nE 's/^(FAILED|ERROR) ([^ ]+)( - .*)?$/\2/p' "$1" | sort -u; }

mkdir -p "$OUT"
LOG="$OUT/nightly_pytest.log"; TIM="$OUT/nightly_pytest_timing.log"; IDS="$OUT/nightly_failed_ids.txt"
SER="$OUT/nightly_pytest_serial.log"; SUM="$OUT/nightly_pytest_summary.txt"
rm -f "$LOG" "$TIM" "$IDS" "$SER" "$SUM"

echo "step1_running $(date -Iseconds)" >> "$HB"
t0=$(date +%s)
run_with_timeout "$SUITE_TIMEOUT" python3 -m pytest "$@" -m "not solve_timing" -n auto --dist loadfile --tb=short --color=no > "$LOG" 2>&1
RC=$?
echo "step1_done exit=$RC seconds=$(( $(date +%s) - t0 )) $(date -Iseconds)" >> "$HB"
run_with_timeout "$SERIAL_TIMEOUT" python3 -m pytest "$@" -m solve_timing -p no:xdist --tb=short --color=no > "$TIM" 2>&1
TRC=$?
echo "step1_timing_done exit=$TRC $(date -Iseconds)" >> "$HB"

failed_ids "$LOG" > "$IDS"
N=$(wc -l < "$IDS" | tr -d ' ')
REPRO=n/a
if [ "$N" -gt 0 ] && [ "$N" -le "$SERIAL_MAX" ]; then
  ARGS=()
  while IFS= read -r id; do ARGS+=("$id"); done < "$IDS"
  run_with_timeout "$SERIAL_TIMEOUT" python3 -m pytest "${ARGS[@]}" -p no:xdist --tb=short --color=no > "$SER" 2>&1
  SRC=$?
  REPRO=$(failed_ids "$SER" | wc -l | tr -d ' ')
  echo "step1_serial_done exit=$SRC reproduced=$REPRO of=$N $(date -Iseconds)" >> "$HB"
elif [ "$N" -gt "$SERIAL_MAX" ]; then
  echo "serial re-run skipped: $N failures > $SERIAL_MAX — a suite-wide break; classify from nightly_pytest.log" > "$SER"
  echo "step1_serial_skipped failures=$N $(date -Iseconds)" >> "$HB"
fi

{
  echo "suite_exit=$RC"
  echo "suite_summary=$(grep -E '^=+ .* in [0-9.]+s' "$LOG" | tail -1 | sed -E 's/^=+ //; s/ =+$//')"
  echo "timing_exit=$TRC"
  echo "timing_summary=$(grep -E '^=+ .* in [0-9.]+s' "$TIM" | tail -1 | sed -E 's/^=+ //; s/ =+$//')"
  echo "timing_failed_ids=$(failed_ids "$TIM" | tr '\n' ' ')"
  echo "failed_ids=$N"
  echo "serial_reproduced=$REPRO"
} > "$SUM"
exit 0
