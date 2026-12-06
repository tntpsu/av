"""
Run guards shared by the four launchd wrappers (tools/nightly/run_guards.sh, 2026-11-22).

On 2026-11-22 the acc-sweep died at 04:18 on the account's usage limit, exited 1 and mailed `gate=PASS`: the subject
and the badge both read the PREVIOUS night's report. These tests pin the three things that failed:

  * classification — the CLI's own failure lines (usage limit, USD budget, not logged in) become exit classes 4 / 5 / 3,
                     read from the LAST attempt only and only at a line start (an agent may quote any of them).
  * retry          — one retry after the reset, on a simulated clock: only when the reset is near, only before 08:00,
                     never after a late wake, never twice; one nightly job inside run_job at a time (exit 6).
  * subject        — each wrapper's real compose function, extracted from the script and run on fixture heartbeats:
                     a gate is quoted only from a report THIS run wrote.
  * delivery       — the nightly PROMPT's Step 6 block, extracted and run in a throwaway repo under bash and zsh: it branches
                     and commits only when tests/ was clean before the agent started (the wrapper's snapshot), and only tests/.

No claude, no network, no real sleep. Run: pytest tests/test_nightly_run_guards.py -v
"""
from __future__ import annotations

import os
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NIGHTLY = REPO_ROOT / "tools" / "nightly"
GUARDS = NIGHTLY / "run_guards.sh"
WRAPPERS = {
    "nightly": NIGHTLY / "run.sh",
    "sweep": NIGHTLY / "sweep" / "run.sh",
    "acc-sweep": NIGHTLY / "acc-sweep" / "run.sh",
    "process-health": NIGHTLY / "process-health" / "run.sh",
}
NY = ZoneInfo("America/New_York")
DATE = "2026-11-22"

SESSION_LIMIT = "You've hit your session limit · resets 6:10am (America/New_York)"     # the 11-22 line, verbatim
SESSION_LIMIT_CURLY = "You’ve hit your session limit · resets 6:10am (America/New_York)"
WEEKLY_LIMIT = "You've hit your weekly limit · resets Nov 25 at 9am (America/New_York)"
USD_BUDGET = "Error: Exceeded USD budget (3)"
NOT_LOGGED_IN = "Not logged in · Please run /login"

PREAMBLE = r'''
set -uo pipefail
REPO="$SB_REPO"; RUNTIME="$SB_RUNTIME"; DATE="$SB_DATE"; CLAUDE_TIMEOUT=5400; JOB_NAME=testjob
LOG="$SB_LOG"; REPORT="$REPO/data/reports/$SB_REPORT_NAME"; SUITE_SUMMARY="$REPO/suite_summary.txt"
source "$SB_GUARDS"
emit() { printf '@@%s=%s\n' "$1" "$2"; }
guard_now()   { cat "$SB_CLOCK"; }
guard_sleep() { echo "$1" >> "$SB_SLEEPS"; echo $(( $(cat "$SB_CLOCK") + $1 + ${SB_OVERSLEEP:-0} )) > "$SB_CLOCK"; }
run_job() {
  local n=$(( $(cat "$SB_CALLS" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$SB_CALLS"
  if [ "$n" -eq 1 ]; then
    printf '%s\n' "${SB_FIRST_LINE:-working}" >> "$LOG"; EXIT=${SB_FIRST_EXIT:-0}
  else
    printf '%s\n' "${SB_SECOND_LINE:-second attempt}" >> "$LOG"; EXIT=${SB_SECOND_EXIT:-0}
  fi
  if [ "$EXIT" -eq 0 ]; then echo "written by attempt $n" > "$REPORT"; fi
}
'''


def _epoch(hh: int, mm: int, ss: int = 0, day: int = 22) -> int:
    return int(datetime(2026, 11, day, hh, mm, ss, tzinfo=NY).timestamp())


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.repo = root / "repo"
        self.reports = self.repo / "data" / "reports"
        self.reports.mkdir(parents=True)
        self.runtime = root / "runtime"
        self.runtime.mkdir()
        self.log = root / "job.log"
        self.log.write_text("")
        self.clock = root / "clock"
        self.sleeps = root / "sleeps"
        self.calls = root / "calls"
        self.lock = self.runtime / "locks" / "nightly_job.lock"
        self.set_clock(_epoch(4, 18, 40))

    def set_clock(self, epoch: int) -> None:
        self.clock.write_text(f"{epoch}\n")

    def slept(self) -> list[int]:
        return [int(x) for x in self.sleeps.read_text().split()] if self.sleeps.exists() else []

    def n_calls(self) -> int:
        return int(self.calls.read_text()) if self.calls.exists() else 0

    def run(self, body: str, *, report_name: str = "report.txt", tz: str = "America/New_York", locale: str = "C", **env: object) -> dict[str, str]:
        full_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "TZ": tz, "LC_ALL": locale,
            "SB_REPO": str(self.repo), "SB_RUNTIME": str(self.runtime), "SB_DATE": DATE, "SB_LOG": str(self.log),
            "SB_REPORT_NAME": report_name, "SB_GUARDS": str(GUARDS), "SB_CLOCK": str(self.clock), "SB_SLEEPS": str(self.sleeps),
            "SB_CALLS": str(self.calls),
        }
        full_env.update({k: str(v) for k, v in env.items()})
        r = subprocess.run(["/bin/bash", "-c", PREAMBLE + body], capture_output=True, text=True, env=full_env, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        out = dict(line[2:].split("=", 1) for line in r.stdout.splitlines() if line.startswith("@@"))
        out["_stdout"] = r.stdout
        return out


@pytest.fixture
def sb(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


# ── classification ───────────────────────────────────────────────────────────────────────────────────────────────────

CLASSIFY = r'''
attempt_begin; ATTEMPT_LOG_OFFSET=0
emit limit "$(usage_limit_line)"; emit budget "$(usd_budget_line)"; emit login "$(not_logged_in_line)"
'''


@pytest.mark.parametrize("locale", ["C", "en_US.UTF-8"])        # launchd runs the wrappers without LANG
@pytest.mark.parametrize("line", [SESSION_LIMIT, SESSION_LIMIT_CURLY, WEEKLY_LIMIT, "Claude AI usage limit reached|1764000000"])
def test_the_cli_usage_limit_line_is_recognised(sb: Sandbox, line: str, locale: str) -> None:
    sb.log.write_text(f"step 1 done\n{line}\n", encoding="utf-8")
    out = sb.run(CLASSIFY, locale=locale)
    assert out["limit"] == line and out["budget"] == "" and out["login"] == ""


def test_budget_and_login_lines_are_recognised(sb: Sandbox) -> None:
    sb.log.write_text(f"{USD_BUDGET}\n")
    assert sb.run(CLASSIFY)["budget"] == USD_BUDGET
    sb.log.write_text(f"{NOT_LOGGED_IN}\n")
    assert sb.run(CLASSIFY)["login"] == NOT_LOGGED_IN


def test_a_quoted_failure_line_does_not_classify(sb: Sandbox) -> None:
    """An agent's summary may quote any of these lines (this session's own report did)."""
    sb.log.write_text(
        f"  > {SESSION_LIMIT}\nThe 11-22 log ended with: {SESSION_LIMIT}\n- `{USD_BUDGET}` on process-health\nit said \"{NOT_LOGGED_IN}\"\n"
    )
    out = sb.run(CLASSIFY)
    assert out["limit"] == "" and out["budget"] == "" and out["login"] == ""


def test_only_the_last_attempt_is_read(sb: Sandbox) -> None:
    sb.log.write_text(f"attempt one\n{SESSION_LIMIT}\n")
    out = sb.run(r'''
attempt_begin; ATTEMPT_LOG_OFFSET=0
emit first "$(usage_limit_line)"
attempt_begin
echo "attempt two finished" >> "$LOG"
emit second "$(usage_limit_line)"; emit tail "$(attempt_log)"
''')
    assert out["first"] == SESSION_LIMIT and out["second"] == "" and out["tail"] == "attempt two finished"


CHECK = r'''
[ "${SB_REPORT_EXISTS:-1}" = 1 ] && echo "last night" > "$REPORT"
REPORT_MTIME_BEFORE=$(report_mtime); [ "${SB_TOUCHED:-0}" = 1 ] && REPORT_MTIME_BEFORE=0
attempt_begin; ATTEMPT_LOG_OFFSET=0
EXIT=$SB_EXIT
check_run_did_work >/dev/null
emit exit "$EXIT"; emit kind "${LIMIT_KIND:-}"; emit reset "${LIMIT_RESET_TEXT:-}"; emit usd "${USD_BUDGET_HIT:-}"
emit cause "$(guard_cause "$EXIT")"; emit stale "$(guard_stale_reason "$EXIT")"
'''


@pytest.mark.parametrize("log,raw_exit,touched,expect_exit,expect_stale", [
    (SESSION_LIMIT, 1, 0, 4, "USAGE LIMIT"),             # 2026-11-22 acc-sweep
    (SESSION_LIMIT, 1, 1, 4, ""),                        # the limit ended it AFTER the report was written: the report is tonight's
    (USD_BUDGET, 1, 0, 5, "BUDGET EXCEEDED"),
    (USD_BUDGET, 1, 1, 5, ""),                           # process-health 10-18, 11-08, 11-15: the report, then the $3 budget in the retro step
    (NOT_LOGGED_IN, 1, 0, 3, "NOT LOGGED IN"),
    (NOT_LOGGED_IN, 0, 0, 3, "NOT LOGGED IN"),           # the CLI exits 0 on this one
    ("all steps done", 0, 1, 0, ""),
    ("shall I proceed?", 0, 0, 2, "NO WORK DONE"),       # exit 0, nothing written
    (SESSION_LIMIT, 0, 1, 0, ""),                        # exit 0 with the line in the summary: not a limit
    ("Traceback", 1, 0, 1, "INCOMPLETE"),
    ("killed", 124, 0, 124, "TIMED OUT"),
    ("", 6, 0, 6, "NOT RUN"),
])
def test_exit_classes(sb: Sandbox, log: str, raw_exit: int, touched: int, expect_exit: int, expect_stale: str) -> None:
    sb.log.write_text(f"{log}\n")
    out = sb.run(CHECK, SB_EXIT=raw_exit, SB_TOUCHED=touched)
    assert int(out["exit"]) == expect_exit and out["stale"] == expect_stale, out


def test_the_cause_names_the_limit_and_its_reset(sb: Sandbox) -> None:
    sb.log.write_text(f"{SESSION_LIMIT}\n")
    out = sb.run(CHECK, SB_EXIT=1)
    assert (out["kind"], out["reset"]) == ("session limit", "resets 6:10am")
    assert out["cause"] == "USAGE LIMIT (session limit, resets 6:10am)"
    sb.log.write_text(f"{USD_BUDGET}\n")
    out = sb.run(CHECK, SB_EXIT=1)
    assert out["usd"] == "3" and out["cause"] == "BUDGET EXCEEDED ($3)"


# ── the reset time ───────────────────────────────────────────────────────────────────────────────────────────────────

RESET = r'''
e=$(limit_reset_epoch "$SB_LINE" "$(guard_now)"); rc=$?
emit rc "$rc"; emit epoch "$e"
'''


@pytest.mark.parametrize("line,now,tz,expected", [
    (SESSION_LIMIT, _epoch(4, 18, 40), "America/New_York", _epoch(6, 10)),
    (SESSION_LIMIT, _epoch(4, 18, 40), "UTC", _epoch(6, 10)),                          # the zone in the line wins over the machine's
    ("You've hit your session limit · resets 4am", _epoch(4, 18, 40), "America/New_York", _epoch(4, 0, day=23)),     # already past: tomorrow
    ("You've hit your session limit · resets 12am (America/New_York)", _epoch(22, 0), "America/New_York", _epoch(0, 0, day=23)),
    ("You've hit your session limit · resets 12:30pm (America/New_York)", _epoch(9, 0), "America/New_York", _epoch(12, 30)),
    ("You've hit your session limit · resets 3 PM (America/New_York)", _epoch(9, 0), "America/New_York", _epoch(15, 0)),
])
def test_limit_reset_epoch(sb: Sandbox, line: str, now: int, tz: str, expected: int) -> None:
    sb.set_clock(now)
    out = sb.run(RESET, tz=tz, SB_LINE=line)
    assert out["rc"] == "0" and int(out["epoch"]) == expected


@pytest.mark.parametrize("line", [WEEKLY_LIMIT, "Claude AI usage limit reached|1764000000", "You've hit your session limit"])
def test_a_limit_without_a_clock_time_has_no_reset_epoch(sb: Sandbox, line: str) -> None:
    """A weekly limit names a day: a day-scale wait is not a retry."""
    out = sb.run(RESET, SB_LINE=line)
    assert out["rc"] == "1" and out["epoch"] == ""


# ── the retry ────────────────────────────────────────────────────────────────────────────────────────────────────────

GUARDED = r'''
echo "last night" > "$REPORT"
REPORT_MTIME_BEFORE=0
run_job_guarded
emit note "${LIMIT_RETRY_NOTE:-}"
check_run_did_work
emit exit "$EXIT"; emit cause "$(guard_cause "$EXIT")"; emit subject_note "$(guard_subject_note "$EXIT")"
emit lock_left "$([ -d "$JOB_LOCK_DIR" ] && echo yes || echo no)"
'''


def test_the_2026_11_22_run_is_retried_once_after_the_reset(sb: Sandbox) -> None:
    out = sb.run(GUARDED, SB_FIRST_LINE=SESSION_LIMIT, SB_FIRST_EXIT=1)
    assert sb.n_calls() == 2
    assert sb.slept() == [(_epoch(6, 10) - _epoch(4, 18, 40)) + 120]                  # to 06:12, the reset plus the grace
    assert out["note"] == ", retried once" and out["exit"] == "0"                      # the retry's log holds no limit line
    assert out["subject_note"] == " [2nd attempt, after a usage-limit reset]"
    assert out["lock_left"] == "no"


def test_a_second_limit_is_not_retried_again(sb: Sandbox) -> None:
    out = sb.run(GUARDED, SB_FIRST_LINE=SESSION_LIMIT, SB_FIRST_EXIT=1, SB_SECOND_LINE=SESSION_LIMIT, SB_SECOND_EXIT=1)
    assert sb.n_calls() == 2 and len(sb.slept()) == 1
    assert out["exit"] == "4" and out["cause"] == "USAGE LIMIT (session limit, resets 6:10am, retried once)"


def test_a_retry_that_fails_otherwise_says_it_was_the_retry(sb: Sandbox) -> None:
    out = sb.run(GUARDED, SB_FIRST_LINE=SESSION_LIMIT, SB_FIRST_EXIT=1, SB_SECOND_LINE="Traceback", SB_SECOND_EXIT=1)
    assert out["exit"] == "1" and out["cause"] == "INCOMPLETE (exit=1 on the retry after a usage-limit reset)"


@pytest.mark.parametrize("now,line,why", [
    (_epoch(1, 0), SESSION_LIMIT, "the reset is over 4 h away"),
    (_epoch(5, 30), "You've hit your session limit · resets 8:30am (America/New_York)", "a retry would start after 08:00"),
    (_epoch(4, 18, 40), WEEKLY_LIMIT, "a weekly limit has no clock time"),
])
def test_no_retry_when_the_reset_is_not_near(sb: Sandbox, now: int, line: str, why: str) -> None:
    sb.set_clock(now)
    out = sb.run(GUARDED, SB_FIRST_LINE=line, SB_FIRST_EXIT=1)
    assert sb.n_calls() == 1 and sb.slept() == [], why
    assert out["note"] == ", not retried" and out["exit"] == "4"
    assert out["cause"].startswith("USAGE LIMIT (") and out["cause"].endswith(", not retried)")


def test_no_retry_after_a_late_wake(sb: Sandbox) -> None:
    """A Mac that slept through the wait wakes on another morning: $DATE and the heartbeat are a night old."""
    out = sb.run(GUARDED, SB_FIRST_LINE=SESSION_LIMIT, SB_FIRST_EXIT=1, SB_OVERSLEEP=3600)
    assert sb.n_calls() == 1 and len(sb.slept()) == 1
    assert out["note"] == ", not retried" and out["exit"] == "4"


@pytest.mark.parametrize("line,raw_exit,expect_exit", [("all steps done", 0, 0), ("Traceback", 1, 1), (USD_BUDGET, 1, 5)])
def test_only_a_usage_limit_is_retried(sb: Sandbox, line: str, raw_exit: int, expect_exit: int) -> None:
    out = sb.run(GUARDED, SB_FIRST_LINE=line, SB_FIRST_EXIT=raw_exit)
    assert sb.n_calls() == 1 and sb.slept() == [] and out["note"] == "" and int(out["exit"]) == expect_exit


# ── the job lock ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_lock_is_held_inside_run_job_and_released_after(sb: Sandbox) -> None:
    out = sb.run(r'''
run_job() { emit held "$(cat "$JOB_LOCK_DIR/pid"):$(cat "$JOB_LOCK_DIR/job")"; emit me "$$"; EXIT=0; }
run_job_guarded
emit lock_left "$([ -d "$JOB_LOCK_DIR" ] && echo yes || echo no)"
''')
    assert out["held"] == f"{out['me']}:testjob" and out["lock_left"] == "no"


def test_a_live_holder_blocks_the_job_and_nothing_runs(sb: Sandbox) -> None:
    sb.lock.mkdir(parents=True)
    (sb.lock / "pid").write_text(f"{os.getpid()}\n")           # this pytest process: alive for the whole test
    (sb.lock / "job").write_text("sweep\n")
    out = sb.run(GUARDED + r'''
emit subject "$(guard_subject "$EXIT" "av testjob $DATE")"
''', JOB_LOCK_MAX_WAIT_S=60, JOB_LOCK_POLL_S=30)
    assert sb.n_calls() == 0 and sb.slept() == [30, 30]
    assert out["exit"] == "6" and out["lock_left"] == "yes"     # the holder's lock is not ours to remove
    assert (sb.lock / "pid").read_text().strip() == str(os.getpid())
    assert out["subject"] == f"av testjob {DATE}: NOT RUN — another nightly job held the run lock for over 1 min"


def test_a_dead_holder_is_cleared(sb: Sandbox) -> None:
    dead = subprocess.Popen(["/usr/bin/true"])
    dead.wait()
    sb.lock.mkdir(parents=True)
    (sb.lock / "pid").write_text(f"{dead.pid}\n")
    out = sb.run(GUARDED)
    assert sb.n_calls() == 1 and sb.slept() == [] and out["exit"] == "0" and out["lock_left"] == "no"
    assert "clearing a stale lock" in out["_stdout"]


def test_a_lock_without_a_pid_is_stale_only_when_old(sb: Sandbox) -> None:
    sb.lock.mkdir(parents=True)                                 # a holder between mkdir and writing its pid
    out = sb.run(GUARDED, JOB_LOCK_MAX_WAIT_S=30, JOB_LOCK_POLL_S=30)
    assert sb.n_calls() == 0 and out["exit"] == "6"
    old = datetime.now().timestamp() - 600
    os.utime(sb.lock, (old, old))
    sb.calls.unlink(missing_ok=True)
    out = sb.run(GUARDED, JOB_LOCK_MAX_WAIT_S=30, JOB_LOCK_POLL_S=30)
    assert sb.n_calls() == 1 and out["exit"] == "0" and out["lock_left"] == "no"


def test_an_unexpected_lock_path_never_gets_removed(sb: Sandbox, tmp_path: Path) -> None:
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "keep.txt").write_text("x")
    out = sb.run(GUARDED, JOB_LOCK_DIR=str(precious))
    assert sb.n_calls() == 1 and out["exit"] == "0" and (precious / "keep.txt").exists()


# ── subjects: the wrappers' own compose functions ────────────────────────────────────────────────────────────────────

ACC_HEARTBEAT_2026_11_22 = """step0_started 2026-11-22 2026-11-22T04:00:28-05:00
step1_playbook_read 2026-11-22T04:03:29-05:00
scenario_A2_running 2026-11-22T04:04:23-05:00
scenario_G1_running 2026-11-22T04:04:23-05:00
scenario_A2_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H2_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H3_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H5_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H6_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H8_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H9_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H10_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H11_done verdict=PASS reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L2_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L3_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L3b_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L3c_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L3d_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L4_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_L5_done verdict=WARN reason="quick-pass" 2026-11-22T04:07:20-05:00
scenario_H4_e2e_running 2026-11-22T04:07:40-05:00
scenario_H4_e2e_done 2026-11-22T04:09:52-05:00
scenario_G2_e2e_done 2026-11-22T04:17:36-05:00
"""

SWEEP_HEARTBEAT_2026_11_22 = """step0_started 2026-11-22 2026-11-22T03:00:29-05:00
step_track_sweeping_highway_fresh_running 2026-11-22T03:04:28-05:00
step_track_sweeping_highway_fresh_done rc=0 2026-11-22T03:05:34-05:00
step_track_mixed_radius_fresh_running 2026-11-22T03:05:39-05:00
step_track_mixed_radius_fresh_done rc=0 2026-11-22T03:06:45-05:00
step_track_s_loop_done score=99.5 baseline=89.0 delta=10.5 2026-11-22T03:08:42-05:00
step_track_highway_65_done score=100.0 baseline=99.6 delta=0.4 2026-11-22T03:08:42-05:00
step_track_hairpin_15_done score=99.3 baseline=50.2 delta=49.1 2026-11-22T03:08:42-05:00
step_track_sweeping_highway_done score=99.9 baseline=96.4 delta=3.5 2026-11-22T03:08:42-05:00
step_track_mixed_radius_done score=99.7 baseline=98.3 delta=1.4 2026-11-22T03:08:42-05:00
step_track_hill_highway_done score=99.7 baseline=94.8 delta=4.9 2026-11-22T03:08:42-05:00
step3_report_written 2026-11-22T03:08:42-05:00
"""

PROCESS_HEALTH_REPORT = """# Process Health Report — 2026-11-22

Source: `data/reports/improvement_log.json` (86 entries, 2026-03-22 → 2026-11-14)
Previous report: `process_health_2026-11-15.md` (48 entries)

## WHERE ISSUES ORIGINATE

```
Tooling          █████████                                            18.6%  (16)
Design           ███████████████████████                             48.8%  (42)
Implementation   ████████                                             17.4%  (15)
```

## DESIGN SUB-CATEGORIES (42 entries)

```
Missing physics  ██████████████████████████████                      61.9%  (26)
```
"""

SUBJECT = r'''
extract() { awk -v fn="$1" '$0 ~ "^"fn"\\(\\) \\{" {p=1} p {print} p && /^}/ {exit}' "$SB_WRAPPER"; }
eval "$(extract "$SB_FN")"; eval "$(extract suite_counts)"
REPORT_MTIME_BEFORE=$(report_mtime); [ "${SB_TOUCHED:-0}" = 1 ] && REPORT_MTIME_BEFORE=0
attempt_begin; ATTEMPT_LOG_OFFSET=0
EXIT=$SB_EXIT
check_run_did_work >/dev/null
emit exit "$EXIT"; emit subject "$("$SB_FN" "$EXIT")"; emit stale "$(guard_stale_reason "$EXIT")"
'''


def _subject(sb: Sandbox, job: str, raw_exit: int, touched: int, report_name: str) -> dict[str, str]:
    fn = "compose_ph_subject" if job == "process-health" else "compose_subject"
    return sb.run(SUBJECT, report_name=report_name, SB_WRAPPER=WRAPPERS[job], SB_FN=fn, SB_EXIT=raw_exit, SB_TOUCHED=touched)


def test_acc_sweep_2026_11_22_no_longer_reads_gate_pass(sb: Sandbox) -> None:
    """The reproducer: the heartbeat and the log's last line from that night, with the 11-21 report still on disk."""
    (sb.reports / "acc_sweep_status.txt").write_text(ACC_HEARTBEAT_2026_11_22)
    (sb.reports / "acc_sweep_report.txt").write_text("2026-11-21 ACC_SWEEP\nGATE: PASS (18/21)\n")
    sb.log.write_text(f"scenario G2 e2e done\n{SESSION_LIMIT}\n")
    out = _subject(sb, "acc-sweep", 1, 0, "acc_sweep_report.txt")
    assert out["exit"] == "4" and out["stale"] == "USAGE LIMIT"
    assert out["subject"] == (
        "av acc-sweep 2026-11-22: USAGE LIMIT (session limit, resets 6:10am) — report NOT written"
        "; heartbeat so far: pass=8 fail=0 warn=8 of 16 scored — NOT a gate"
    )
    assert "gate=" not in out["subject"]


def test_acc_sweep_quotes_the_gate_from_tonights_report(sb: Sandbox) -> None:
    (sb.reports / "acc_sweep_status.txt").write_text(ACC_HEARTBEAT_2026_11_22)
    (sb.reports / "acc_sweep_report.txt").write_text("2026-11-22 ACC_SWEEP\nGATE: PASS (16/16)\n")
    sb.log.write_text("2026-11-22 done\n")
    out = _subject(sb, "acc-sweep", 0, 1, "acc_sweep_report.txt")
    assert out["exit"] == "0" and out["stale"] == ""
    assert out["subject"] == "av acc-sweep 2026-11-22: ACC_SWEEP gate=PASS pass=8 fail=0 warn=8 skip=0 amb=0 total=16"
    # the report was written and THEN the limit ended the run: the gate stands, with the cause attached
    sb.log.write_text(f"step 3 report written\n{SESSION_LIMIT}\n")
    out = _subject(sb, "acc-sweep", 1, 1, "acc_sweep_report.txt")
    assert out["exit"] == "4" and out["stale"] == ""
    assert out["subject"].startswith("av acc-sweep 2026-11-22: ACC_SWEEP gate=PASS ")
    assert out["subject"].endswith(" [USAGE LIMIT (session limit, resets 6:10am) after the report was written]")


def test_acc_sweep_counts_the_last_verdict_per_scenario_and_only_tonights_heartbeat(sb: Sandbox) -> None:
    hb = ACC_HEARTBEAT_2026_11_22 + 'scenario_H8_done verdict=FAIL reason="fresh run" 2026-11-22T04:20:00-05:00\n'
    (sb.reports / "acc_sweep_status.txt").write_text(hb)
    (sb.reports / "acc_sweep_report.txt").write_text("no gate line\n")
    out = _subject(sb, "acc-sweep", 0, 1, "acc_sweep_report.txt")
    assert out["subject"] == "av acc-sweep 2026-11-22: ACC_SWEEP gate=FAIL pass=8 fail=1 warn=7 skip=0 amb=0 total=16"
    (sb.reports / "acc_sweep_status.txt").write_text(hb.replace("step0_started 2026-11-22", "step0_started 2026-11-21"))
    out = _subject(sb, "acc-sweep", 0, 1, "acc_sweep_report.txt")
    assert out["subject"] == "av acc-sweep 2026-11-22: complete (exit=0, no heartbeat parsed)"


def test_sweep_counts_tracks_not_reseed_lines(sb: Sandbox) -> None:
    """Two `_fresh_done rc=` re-seed lines made the 2026-11-22 subject read passed=8/6."""
    (sb.reports / "sweep_status.txt").write_text(SWEEP_HEARTBEAT_2026_11_22)
    (sb.reports / "sweep_report.txt").write_text("2026-11-22 SWEEP\nGATE: PASS\n")
    out = _subject(sb, "sweep", 0, 1, "sweep_report.txt")
    assert out["subject"] == "av sweep 2026-11-22: SWEEP gate=PASS regressions=0 flags=0 passed=6/6 worst=highway_65(0.4)"


def test_sweep_reports_a_regression_against_the_refrozen_baseline(sb: Sandbox) -> None:
    hb = SWEEP_HEARTBEAT_2026_11_22.replace("score=99.5 baseline=89.0 delta=10.5", "score=97.0 baseline=99.5 delta=-2.5")
    (sb.reports / "sweep_status.txt").write_text(hb)
    (sb.reports / "sweep_report.txt").write_text("no gate line\n")
    out = _subject(sb, "sweep", 0, 1, "sweep_report.txt")
    assert out["subject"] == "av sweep 2026-11-22: SWEEP gate=FAIL regressions=1 flags=0 passed=6/6 worst=s_loop(-2.5)"
    out = _subject(sb, "sweep", 124, 0, "sweep_report.txt")       # timed out before the report: the heartbeat is not a gate
    assert out["subject"] == (
        "av sweep 2026-11-22: TIMED OUT after 5400s — report NOT written; heartbeat so far: 6/6 tracks scored, regressions=1 — NOT a gate"
    )
    assert out["stale"] == "TIMED OUT"


def test_process_health_reads_the_largest_stage_and_names_a_budget_stop(sb: Sandbox) -> None:
    name = f"process_health_{DATE}.md"
    (sb.reports / name).write_text(PROCESS_HEALTH_REPORT)
    out = _subject(sb, "process-health", 0, 1, name)
    assert out["subject"] == "av process-health 2026-11-22: PROCESS_HEALTH stage=Design(48.8%) entries=86"
    sb.log.write_text(f"report written; starting retro\n{USD_BUDGET}\n")        # 10-18, 11-08, 11-15: the report stands
    out = _subject(sb, "process-health", 1, 1, name)
    assert out["exit"] == "5" and out["stale"] == ""
    assert out["subject"] == (
        "av process-health 2026-11-22: PROCESS_HEALTH stage=Design(48.8%) entries=86 [BUDGET EXCEEDED ($3) after the report was written]"
    )
    (sb.reports / name).unlink()                                                # the budget before any report
    out = _subject(sb, "process-health", 1, 0, name)
    assert out["exit"] == "5" and out["stale"] == "BUDGET EXCEEDED"
    assert out["subject"] == "av process-health 2026-11-22: BUDGET EXCEEDED ($3) — report NOT written"


def test_process_health_2026_11_22_is_a_usage_limit_not_last_weeks_report(sb: Sandbox) -> None:
    """05:00:10, ten seconds in, on the window the acc-sweep had exhausted — with the 11-15 report on disk."""
    (sb.reports / "process_health_2026-11-15.md").write_text(PROCESS_HEALTH_REPORT.replace("2026-11-22", "2026-11-15"))
    sb.log.write_text(f"--- claude -p (model=sonnet-5, budget=$3, max=1800s) ---\n{SESSION_LIMIT}\n")
    out = _subject(sb, "process-health", 1, 0, f"process_health_{DATE}.md")
    assert out["exit"] == "4" and out["stale"] == "USAGE LIMIT"
    assert out["subject"] == "av process-health 2026-11-22: USAGE LIMIT (session limit, resets 6:10am) — report NOT written"


def test_nightly_green_night_and_not_logged_in(sb: Sandbox) -> None:
    (sb.reports / "nightly_test_report.txt").write_text("2026-11-22 — PASS (5437 tests)\n", encoding="utf-8")
    (sb.reports / "nightly_status.txt").write_text("step6_done delivery=local_only 2026-11-22T02:25:59-05:00\n")
    out = _subject(sb, "nightly", 0, 1, "nightly_test_report.txt")
    assert out["subject"] == "av nightly 2026-11-22: PASS (5437 tests) FIXES=0 REAL_BREAKS=0 FLAKY=0 delivery=local_only"
    sb.log.write_text(f"{NOT_LOGGED_IN}\n")
    out = _subject(sb, "nightly", 0, 0, "nightly_test_report.txt")
    assert out["exit"] == "3" and out["subject"] == "av nightly 2026-11-22: NOT LOGGED IN — run 'claude auth login' on the Mac mini"


# ── the wrappers are wired to the guards ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("job", sorted(WRAPPERS))
def test_every_wrapper_runs_through_the_guards(job: str) -> None:
    text = WRAPPERS[job].read_text()
    assert 'source "$REPO/tools/nightly/run_guards.sh"' in text
    main = text[text.index("REPORT_MTIME_BEFORE=$(report_mtime)"):]
    assert main.index("run_job_guarded") < main.index("check_run_did_work") < main.index("exit ${EXIT:-1}")
    assert "release_job_lock" in text and 'stale=$(guard_stale_reason "$exit_code")' in text
    assert '--stale-report "$stale"' in text                       # always passed: empty = this run wrote the report
    assert "report_written_tonight" in text or job == "nightly"    # the nightly trusts its report by the date in its header


@pytest.mark.parametrize("script", [GUARDS, *WRAPPERS.values()], ids=lambda p: p.parent.name + "/" + p.name)
def test_scripts_parse(script: Path) -> None:
    r = subprocess.run(["/bin/bash", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ── the nightly's delivery step publishes only its own fixes ─────────────────────────────────────────────────────────

PROMPT = NIGHTLY / "PROMPT.md"
SNAPSHOT = "/tmp/nightly_dirty_before_$DATE.txt"       # the wrapper writes it (/tmp, like the suite logs); Step 6 reads it


def _step6_block() -> str:
    step6 = PROMPT.read_text().split("## Step 6", 1)[1]
    return step6.split("```bash\n", 1)[1].split("```", 1)[0]


def _wrapper_snapshot_command() -> str:
    lines = [ln.strip() for ln in WRAPPERS["nightly"].read_text().splitlines() if ln.strip().startswith("git status")]
    assert len(lines) == 1 and lines[0].endswith(f'> "{SNAPSHOT}"'), lines
    return lines[0]


class DeliveryRepo:
    """The av tree at Step 6, in miniature: two committed files under tests/, one outside, no remote, a `gh` that only records."""

    def __init__(self, tmp: Path) -> None:
        self.root, self.bin, self.gh_calls = tmp / "repo", tmp / "bin", tmp / "gh_calls"
        self.heartbeat = tmp / "nightly_status.txt"
        self.date = f"test-{uuid.uuid4().hex}"                                       # a private snapshot path per test (xdist)
        self.snapshot = Path(SNAPSHOT.replace("$DATE", self.date))
        (self.root / "tests").mkdir(parents=True)
        (self.root / "data" / "reports").mkdir(parents=True)
        self.bin.mkdir()
        (self.bin / "gh").write_text(f'#!/bin/sh\necho "$@" >> "{self.gh_calls}"\n')
        (self.bin / "gh").chmod(0o755)
        self.env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                    "GIT_COMMITTER_EMAIL": "t@example.invalid", "HEARTBEAT": str(self.heartbeat), "DATE": self.date, "REAL_BREAKS": "0"}
        for name in ("tests/conftest.py", "tests/baselines.json", "planner.py"):
            (self.root / name).write_text("committed\n")
        (self.root / "data" / "reports" / "nightly_test_report.txt").write_text("report\n")
        self.git("init", "-q", "-b", "main")
        self.git("add", "tests", "planner.py")
        self.git("commit", "-q", "-m", "base")

    def git(self, *args: str) -> str:
        r = subprocess.run(["git", *args], cwd=self.root, env=self.env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    def edit(self, name: str) -> None:
        (self.root / name).write_text("edited\n")

    def wrapper_snapshot(self) -> None:
        r = subprocess.run(["/bin/bash", "-c", _wrapper_snapshot_command()], cwd=self.root, env=self.env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    def step6(self, shell: str, fixes: int) -> str:
        script = _step6_block() + '\nprintf "@@DELIVERY=%s\\n" "$DELIVERY"\n'
        r = subprocess.run([shell, "-c", script], cwd=self.root, env={**self.env, "FIXES": str(fixes)}, capture_output=True, text=True)
        return r.stdout.rsplit("@@DELIVERY=", 1)[1].strip()

    def nothing_was_published(self) -> bool:
        return (self.git("branch", "--show-current") == "main" and self.git("branch", "--list", "nightly/*") == ""
                and self.git("diff", "--cached", "--name-only") == "" and not self.gh_calls.exists())


@pytest.fixture
def repo(tmp_path: Path):
    r = DeliveryRepo(tmp_path)
    yield r
    r.snapshot.unlink(missing_ok=True)


SHELLS = pytest.mark.parametrize("shell", ["/bin/bash", "/bin/zsh"])      # the wrapper is bash; the agent's Bash tool is zsh


@SHELLS
def test_delivery_never_stages_work_that_was_uncommitted_before_the_agent(repo: DeliveryRepo, shell: str) -> None:
    """2026-11-22: tests/ carried 14 uncommitted files, among them the two a STALE_BASELINE fix edits."""
    repo.edit("tests/conftest.py")                    # the human's
    (repo.root / "tests" / "test_new.py").write_text("untracked\n")
    repo.wrapper_snapshot()
    repo.edit("tests/baselines.json")                 # the agent's Step-4 fix
    assert repo.step6(shell, fixes=1) == "local_only"
    assert repo.nothing_was_published()
    assert "step6_done delivery=local_only" in repo.heartbeat.read_text()


@SHELLS
def test_delivery_without_a_fix_or_without_the_snapshot_publishes_nothing(repo: DeliveryRepo, shell: str) -> None:
    repo.wrapper_snapshot()                           # clean
    repo.edit("tests/conftest.py")
    assert repo.step6(shell, fixes=0) == "local_only" and repo.nothing_was_published()
    repo.snapshot.unlink()                            # a run outside the wrapper: no snapshot counts as dirty
    assert repo.step6(shell, fixes=1) == "local_only" and repo.nothing_was_published()


@SHELLS
def test_delivery_from_a_clean_tests_dir_commits_only_tests(repo: DeliveryRepo, shell: str) -> None:
    repo.wrapper_snapshot()                           # clean
    repo.edit("planner.py")
    repo.git("add", "planner.py")                     # staged by the human, outside tests/
    repo.edit("tests/baselines.json")                 # the agent's Step-4 fix
    assert repo.step6(shell, fixes=1) == "push_failed"                     # no remote here: the push fails, gh is never reached
    assert repo.git("branch", "--show-current").startswith("nightly/")
    assert repo.git("show", "--name-only", "--pretty=format:", "HEAD") == "tests/baselines.json"
    assert repo.git("diff", "--cached", "--name-only") == "planner.py"     # still staged, not committed
    assert not repo.gh_calls.exists()


def test_the_wrapper_snapshots_tests_after_the_suite_and_before_the_agent() -> None:
    text = WRAPPERS["nightly"].read_text()
    main = text[text.index("REPORT_MTIME_BEFORE=$(report_mtime)"):]
    assert main.index("tools/nightly/run_suite.sh") < main.index(_wrapper_snapshot_command()) < main.index("run_job_guarded")
    assert f'DIRTY_BEFORE="{SNAPSHOT}"' in _step6_block()


@pytest.mark.parametrize("is_directory", [False, True])
def test_guard_mtime_is_a_numeric_epoch_on_files_and_directories(sb, tmp_path, is_directory):
    path = tmp_path / "mtime sample"
    if is_directory:
        path.mkdir()
    else:
        path.write_text("fixture")
    expected = 1_700_000_000
    os.utime(path, (expected, expected))
    out = sb.run('emit epoch "$(guard_file_mtime "$SB_SAMPLE_PATH")"', SB_SAMPLE_PATH=path)
    assert out["epoch"] == str(expected)
