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
mini at 3am, with full git/gh auth and the working tree at the cwd. You
have ~5 USD of budget; do not spawn unnecessary subagents.

## Setup

```bash
HEARTBEAT="data/reports/nightly_status.txt"
DATE=$(date +%Y-%m-%d)
mkdir -p data/reports
echo "step0_started $DATE $(date -Iseconds)" > "$HEARTBEAT"
```

## Read the rubric — do not invent your own categories or rules

Read `tools/nightly/RUBRIC.md`. It defines:
- The failure classification table
- The hard rules (default to REAL_BREAK, never modify production code)
- The exact report format
- The list of files you may edit

Follow it exactly.

## Step 1 — Run the suite

**IMPORTANT — use the Bash tool with `timeout: 600000`, do NOT set `run_in_background: true`.**
Running pytest in background ends the agent turn immediately, which triggers stop hooks before
the suite finishes. Always run synchronously so the tool call blocks until pytest exits.

**KNOWN LIMITATION:** The full suite now runs for ~17 min, which exceeds the 600s Bash tool
ceiling. The tool will background the command automatically even without `run_in_background: true`.
If this happens (you receive a background task ID instead of blocking output):
- **Do NOT emit any text output** — emitting text ends the agent turn, which fires the retro
  stop hook and abandons the nightly. Issue only Read tool calls to monitor progress.
- After the completion notification arrives, read `/tmp/nightly_pytest.log` with the Read tool.
- If you accidentally emitted text and the retro hook fired, the retro agent should watch for
  the task completion notification and then resume the nightly workflow from Step 2 onward.
Do not abandon the run — the log will be there.

```bash
echo "step1_running $(date -Iseconds)" >> "$HEARTBEAT"
python3 -m pytest tests/ -n auto --dist loadfile --tb=short > /tmp/nightly_pytest.log 2>&1
PYTEST_EXIT=$?
echo "step1_done exit=$PYTEST_EXIT $(date -Iseconds)" >> "$HEARTBEAT"
```

`--dist loadfile` groups tests-from-the-same-module onto a single worker.
Without it, MPCController's cached `_last_steering` state leaks between
parallel worker processes and causes 6 reproducible flakies in
test_mpc_controller.py and test_dynamic_bicycle_mpc.py (validated 2026-05-02).

Parse `passed` / `failed` counts and the FAILED test list from
`/tmp/nightly_pytest.log`. If pytest hangs for >20 min, the launchd
wrapper's budget cap will end the session — that's fine.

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

Fix STALE_BASELINE, STALE_IMPORT, OBSOLETE_TEST only. Then:

```bash
python3 -m pytest tests/ -n auto --dist loadfile --tb=short > /tmp/nightly_pytest_after.log 2>&1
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

## Step 6 — Deliver: branch + PR (only if there are real fixes)

**Decision tree:** if Step 4 applied at least one safe fix to a tracked file,
push a branch and open a PR. If Step 4 applied zero fixes (everything was
REAL_BREAK / FLAKY / PASS), there is nothing to push — `git push` of an
empty branch followed by `gh pr create` fails with `no commits between base
and head`, which previously hung the agent. Skip the branch entirely in
that case and exit cleanly.

```bash
echo "step6_delivery $(date -Iseconds)" >> "$HEARTBEAT"

# Stage candidate fixes first, then check whether anything is actually staged.
git add tests/

if git diff --cached --quiet; then
  # Nothing to commit — nothing to push.
  echo "step6_done delivery=local_only $(date -Iseconds)" >> "$HEARTBEAT"
  DELIVERY=local_only
else
  DATE_TAG=$(date +%Y%m%d)
  BRANCH="nightly/$DATE_TAG"
  git checkout -b "$BRANCH"
  git commit -m "nightly: $FIXES fixes, $REAL_BREAKS real breaks"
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
