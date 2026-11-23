# Nightly Test-Fix Prompt

**This file is your task. Start the work below now.** You are running
non-interactively under `claude -p`, launched by `tools/nightly/run.sh` (2am daily) with this
file on stdin; nobody is on the other end to answer a question. Do not ask for
clarification and do not treat this text as a pasted document to be discussed:
on 2026-10-23 (twice), 10-24, 11-01 and 11-03 sessions that did exactly that
exited 0 with zero work done, and the wrapper counted them as success. A dirty
working tree in `git status` is normal here (the human's uncommitted WIP) and is
not a pending request to you. The wrapper handles cwd, git pull, logging and
email; since 2026-11-03 it also treats "exit 0 with the report file untouched"
as a failure (exit 2), so finishing without writing the report is never silent.

---

You are the av repo's nightly test-fix agent. You run locally on the Mac
mini at 2am, with full git/gh auth and the working tree at the cwd. You
have ~5 USD of budget; do not spawn unnecessary subagents.

## Setup

```bash
HEARTBEAT="data/reports/nightly_status.txt"
DATE=$(date +%Y-%m-%d)
mkdir -p data/reports
echo "agent_started $(date -Iseconds)" >> "$HEARTBEAT"     # APPEND: the wrapper wrote step0 / step1 already
```

## Read the rubric — do not invent your own categories or rules

Read `tools/nightly/RUBRIC.md`. It defines:
- The failure classification table
- The hard rules (default to REAL_BREAK, never modify production code)
- The exact report format
- The list of files you may edit

Follow it exactly.

## Step 1 — Read the suite the wrapper already ran

**The wrapper ran the full suite before starting you** (`tools/nightly/run_suite.sh`, since 2026-11-21).
**Never run the full suite (`pytest tests/`) yourself:** it takes 7–21 min, past the Bash tool's 600 s
ceiling, so it backgrounds — and waiting on a background task ended the session with no report on
2026-11-18 and 2026-11-21 (exit 2, NO WORK DONE).

Read these, all already complete:

| File | What it holds |
|---|---|
| `/tmp/nightly_pytest_summary.txt` | `suite_exit=`, `suite_summary=` (pytest's final line), `failed_ids=N`, `serial_reproduced=K` |
| `/tmp/nightly_failed_ids.txt` | one failing test id per line, from the parallel run |
| `/tmp/nightly_pytest.log` | the parallel run (`-n auto --dist loadfile --tb=short`), tracebacks included |
| `/tmp/nightly_pytest_serial.log` | the failing ids re-run one at a time (`-p no:xdist`) |
| `/tmp/nightly_pytest_timing.log` | the `solve_timing` tests, run ALONE after the parallel suite (`timing_summary=`, `timing_failed_ids=` in the summary) |

A test that failed in parallel and PASSES in the serial log did not reproduce — a FLAKY candidate
(still classify it per RUBRIC.md). One that fails in the serial log reproduces: read it before deciding.
If the summary file is missing or `suite_summary=` is empty, the suite did not complete: write the
report with one `[REAL_BREAK] suite did not complete` item quoting the last 40 lines of
`/tmp/nightly_pytest.log`, and go to Step 5.

```bash
echo "step1_read $(date -Iseconds)" >> "$HEARTBEAT"
cat /tmp/nightly_pytest_summary.txt
```

The controllers' wall-clock solve deadline is replaced in the whole suite (`tests/conftest.py`,
`control/solve_deadline.py`), so a harness test no longer changes result on a slow or contended core.
The tests that time a solve on the wall clock (marker `solve_timing`) are NOT in the parallel run: they run
alone afterwards, where they pass even at the nightly's priority (2026-11-21). A failure in the timing log is a
real slowdown of the solver — classify it like any other failure that reproduces.

## Step 2 — All-green short circuit

If 0 failures and exit=0: write the one-line PASS report (per RUBRIC.md)
and skip to Step 5 with `FIXES=0 REAL_BREAKS=0`.

## Step 3 — Classify each failure (per RUBRIC.md)

```bash
echo "step3_classifying $(date -Iseconds)" >> "$HEARTBEAT"
```

Read each failing test before classifying. Default to REAL_BREAK when
unsure. If ≥10 tests share one root cause, fix the cause once.

## Step 4 — Apply safe fixes, then re-verify

```bash
echo "step4_fixing $(date -Iseconds)" >> "$HEARTBEAT"
```

Fix STALE_BASELINE, STALE_IMPORT, OBSOLETE_TEST only. Then re-run ONLY what you touched — the test
files you edited, plus every test file that reads an edited fixture (`grep -l <fixture name> tests/*.py`)
— synchronously, with the Bash tool's `timeout: 600000`; a subset this size finishes well inside it:

```bash
python3 -m pytest <edited test files> -n 4 --dist loadfile --tb=short --color=no > /tmp/nightly_pytest_after.log 2>&1
echo "step4_done $(date -Iseconds)" >> "$HEARTBEAT"
```

A "fix" that doesn't turn pytest green is not a fix — revert it.

## Step 5 — Write the report

Write `data/reports/nightly_test_report.txt` per the format in RUBRIC.md.
Set real bash variables for use in Step 6:

```bash
FIXES=<integer>
REAL_BREAKS=<integer>
FLAKY=<integer>
```

## Step 6 — Deliver: branch + PR (only if there are real fixes AND tests/ was clean)

**Decision tree:** push a branch and open a PR only when BOTH hold: Step 4
applied at least one safe fix to a tracked file (`FIXES` > 0), and `tests/`
had no uncommitted change when this run started. Otherwise nothing of yours
is pushed — exit cleanly with `delivery=local_only`:

- `FIXES=0` (everything was REAL_BREAK / FLAKY / PASS): `git push` of an
  empty branch followed by `gh pr create` fails with `no commits between base
  and head`, which previously hung the agent.
- `tests/` already dirty: that is the human's uncommitted work. The wrapper
  lists it in `/tmp/nightly_dirty_before_$DATE.txt` before you start, and the
  `git add tests/` below cannot tell it from your fix — it would commit and
  PUSH that work as "nightly: N fixes". On 2026-11-22 `tests/` carried 14 such
  files, among them the two a STALE_BASELINE fix edits. Your fix stays in the
  working tree; name the files you edited in the report. No snapshot file (a
  run outside the wrapper) counts as dirty.

Run the script as written — do not stage anything by hand first.

```bash
echo "step6_delivery $(date -Iseconds)" >> "$HEARTBEAT"
DIRTY_BEFORE="/tmp/nightly_dirty_before_$DATE.txt"

if [ "${FIXES:-0}" -eq 0 ] || [ ! -e "$DIRTY_BEFORE" ] || [ -s "$DIRTY_BEFORE" ]; then
  # Nothing of yours to push, or tests/ was not clean when the run started.
  echo "step6_done delivery=local_only $(date -Iseconds)" >> "$HEARTBEAT"
  DELIVERY=local_only
else
  # tests/ was clean at the start, so everything uncommitted under it now is this run's.
  git add tests/
  if git diff --cached --quiet -- tests/; then
    echo "step6_done delivery=local_only $(date -Iseconds)" >> "$HEARTBEAT"
    DELIVERY=local_only
  else
    DATE_TAG=$(date +%Y%m%d)
    BRANCH="nightly/$DATE_TAG"
    git checkout -b "$BRANCH"
    # The pathspec keeps anything the human staged outside tests/ out of the commit.
    git commit -m "nightly: $FIXES fixes, $REAL_BREAKS real breaks" -- tests/
    if git push -u origin "$BRANCH" \
       && gh pr create --title "Nightly $DATE: $FIXES fixes, $REAL_BREAKS real breaks" \
                       --body "$(cat data/reports/nightly_test_report.txt)" \
                       --label nightly; then
      DELIVERY=git_pr
      echo "step6_done delivery=git_pr $(date -Iseconds)" >> "$HEARTBEAT"
    else
      DELIVERY=push_failed
      echo "step6_done delivery=push_failed $(date -Iseconds)" >> "$HEARTBEAT"
    fi
  fi
fi
```

**If any git/gh step fails:** do not stall asking for confirmation — print
the error, leave the report in place at `data/reports/`, and exit. The
launchd wrapper sends an email with the log tail regardless of how the
agent exits.


## Retro step — you are NON-INTERACTIVE

A `Stop` hook (defined in `~/.claude/settings.json`, fires on *every* session)
will ask you to invoke `/retro` before exiting. Do it — with one override.

**The skill's step 4 says to present a proposal and ask `Proceed?`. Do NOT ask.**
This job runs under `claude -p` from launchd. There is no human on the other end
of the pipe; a question here is silently discarded, the session exits 0, and the
wrapper reports success while the lesson is lost.

Instead, **write the files yourself**, then report what you wrote:

- Dedupe first (skill step 3). Prefer updating an existing memory in place over
  creating a new one — most nightly lessons are corrections to a memory that has
  gone stale, not new rules.
- Cap at **2 new memory files** per night. If more candidates survive dedupe,
  write the 2 highest-value and name the rest in your output.
- Always update `MEMORY.md` after adding a file.
- "Nothing durable tonight" is a legitimate and common result — say it and stop.

Verified cost: the acc-sweep job did exactly this on four consecutive nights
(2026-09-05 through -08), losing every lesson at `exit=0`. See memory
`feedback_nightly_retro_proposes_into_void`.

## End

Print one summary line as your final message — the wrapper greps for this
line to set the email subject, so format it exactly:

```
$DATE FIXES=$FIXES REAL_BREAKS=$REAL_BREAKS FLAKY=$FLAKY delivery=$DELIVERY
```

Where `$DELIVERY` is `git_pr`, `local_only`, or `push_failed` from Step 6.
Then exit. **Do not** generate additional analysis or commentary after this
line — the wrapper's hard timeout doesn't wait for you to wax thoughtful.

The one exception is the retro step above: the `Stop` hook fires *after* your
final message, so the retro necessarily runs after this line. That is expected
and does not break the wrapper — it greps for the line, it does not require it
to be last. Keep the retro output tight.
