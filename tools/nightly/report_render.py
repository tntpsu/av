#!/usr/bin/env python3
"""Render the nightly job reports as a professional HTML email (plus plain text).

The wrappers used to mail `tail -n 100` of the log — a splash of text. This module
reads the job's report files in `data/reports/` and renders:

    header  — job, date, GATE badge, KPI chips (pass/fail/warn, preflight, model)
    next    — "Next steps" first: every `Action:` / `Next action:` line, de-duplicated
    results — the per-scenario / per-track table with coloured verdicts
    changes — "Changes from last night" block, verbatim
    detail  — one card per FAIL/WARN with Root cause and Action
    appendix — the raw report and the last lines of the log, small and monospaced

Everything is best-effort: any parse failure degrades to the raw report (or the
log tail) inside the same shell, never to a missing email. Parsers are keyed on
the structures the PROMPTs contract (`GATE:` line, table rows, `Action:` /
`Root cause:` lines, `Changes from Night-N:` block) — keep those in sync.

Usage (from notify.py):
    text, html = render(job, subject, reports_dir, log_tail)
Standalone preview:
    python3 tools/nightly/report_render.py acc-sweep --preview /tmp/acc.html
"""
from __future__ import annotations

import html
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS = REPO_ROOT / "data" / "reports"

JOB_TITLES = {
    "nightly": "Nightly test-fix",
    "sweep": "Lateral cross-track sweep",
    "acc-sweep": "ACC scenario sweep",
    "process-health": "Process health (weekly)",
}

VERDICT_COLOURS = {
    "PASS": ("#0f7b3e", "#e6f4ea"),
    "FAIL": ("#b3261e", "#fce8e6"),
    "WARN": ("#9a6700", "#fff4d6"),
    "FLAG": ("#9a6700", "#fff4d6"),
    "SKIP": ("#5f6368", "#f1f3f4"),
    "SKIPPED": ("#5f6368", "#f1f3f4"),
    "AMB": ("#5f6368", "#f1f3f4"),
    "AMBIGUOUS": ("#5f6368", "#f1f3f4"),
    "UNKNOWN": ("#5f6368", "#f1f3f4"),
}


@dataclass
class Card:
    title: str
    lines: List[str] = field(default_factory=list)      # body lines (verbatim)
    root_cause: str = ""
    action: str = ""
    verdict: str = ""


@dataclass
class Report:
    job: str
    date: str
    gate: str = "UNKNOWN"
    kpis: List[Tuple[str, str]] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    verdict_col: Optional[int] = None
    next_steps: List[str] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)
    cards: List[Card] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)      # banners (frozen pool, contamination …)
    raw: str = ""
    parse_error: str = ""
    stale_reason: str = ""      # set when the report on disk is not this run's — shown in place of its gate
    written_at: str = ""        # that report's mtime


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _first(pattern: str, text: str, flags=re.M) -> str:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else ""


def _dedupe(items: List[str]) -> List[str]:
    seen, out = set(), []
    for it in items:
        key = re.sub(r"\s+", " ", it.strip().lower())
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip())
    return out


def _block_after(heading_regex: str, text: str, stop_regex: str = r"^\s*$") -> List[str]:
    """Lines following a heading line until a blank line (or `stop_regex`)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if re.search(heading_regex, ln):
            out: List[str] = []
            for nxt in lines[i + 1:]:
                if re.match(stop_regex, nxt):
                    break
                out.append(nxt.rstrip())
            return out
    return []


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _continuation(lines: List[str], start: int) -> str:
    """Join a `Key: value` line with its indented continuation lines."""
    return _continuation_span(lines, start)[0]


def _continuation_span(lines: List[str], start: int) -> tuple:
    """The joined value and the index of the first line after it — a caller walking the lines resumes there."""
    first = lines[start]
    val = first.split(":", 1)[1].strip() if ":" in first else first.strip()
    indent = len(first) - len(first.lstrip())
    j = start + 1
    while j < len(lines):
        nxt = lines[j]
        if not nxt.strip():
            break
        ind = len(nxt) - len(nxt.lstrip())
        if ind < indent or re.match(r"^\s*[A-Z][A-Za-z /-]{1,24}:\s", nxt):
            break
        val += " " + nxt.strip()
        j += 1
    return val, j


_ACTION_LEAD = re.compile(
    r"^(Fix(?: options)?|Human(?: decision(?: needed)?)?|Recommend(?:ed|ation)?|Re-seed|Action|Next(?: action| steps?)?|"
    r"Requires|Suggest(?:ed|ion)?|Decision|Escalate|Investigate|Schedule|To unfreeze|→)\b", re.I)


def _extract_actions(text: str) -> List[str]:
    """Sentences that read as things a human should do next.

    The agents phrase these many ways (`Action:`, `Fix:`, `Human decision needed:`,
    `Re-seed:`, `Requires …`, `→ …`). Split on sentence/line boundaries and keep
    the ones that start with an action lead-in."""
    out: List[str] = []
    flat = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z→(])|\s(?=(?:Fix|Human decision|Re-seed|Action|Next action|Recommend)[a-z ]*:)", flat)
    for part in parts:
        part = part.strip(" -•")
        if len(part) < 12:
            continue
        if _ACTION_LEAD.match(part):
            out.append(part.rstrip("."))
    return out


def _clean_card_title(sid: str, rest: str) -> str:
    rest = rest.strip()
    m = re.match(r"^([a-z][a-z0-9_]+)\)\s*(.*)$", rest)          # "name) — FAIL [..]"
    if m:
        return f"{sid} — {m.group(1)} {m.group(2)}".strip()
    return f"{sid} — {rest}"


# ---------------------------------------------------------------------------
# parsers
# ---------------------------------------------------------------------------

# Row shapes seen so far: "A1  (autobahn_a1_steady)  autobahn_30  0.99d  FAIL  n/a  note" (night 43)
# and "A1  autobahn_a1_steady  autobahn_30  2d  FAIL  n/a  note" (night 44). Parens optional. L2–L5 = the lane-change scenarios (2026-11-14); L3b / L3c / L3d carry a letter.
# C1–C3 = the corridor scenarios (2026-11-27): without C in the class their rows and cards fall out of the mail while `total=` still counts them.
_ACC_ROW = re.compile(
    r"^(?P<id>[ACGHL]\d{1,2}[b-d]?)\s+\(?(?P<name>[a-z][a-z0-9_]+)\)?\s+(?P<base>[a-z][a-z0-9_]+)\s+(?P<age>\S+)\s+"
    r"(?P<verdict>PASS|FAIL|WARN|SKIP(?:PED)?|AMB(?:IGUOUS)?)\s+(?P<score>\S+)\s*(?P<sub>.*)$"
)


_ACC_COUNT_KEYS = ("pass", "fail", "warn", "skip", "amb")      # each is a prefix of its row verdict (SKIPPED, AMBIGUOUS)

# Card heads seen so far: "A1 — name [recording, age]", "A1 (name):", "A1 (name) — FAIL [..]" and, for a block that speaks for
# several scenarios, "L2, L3, L3b — highway_3lane_* [..]". The parenthesis must hold a scenario NAME: "H11 (3.01d) and A1/H3 …
# carried forward stale" is a sentence.
_ACC_ID = r"[ACGHL]\d{1,2}[b-d]?"
_ACC_CARD_HEAD = re.compile(
    rf"^(?P<ids>{_ACC_ID}(?:\s*,\s*{_ACC_ID})*)\s+(?:(?:—|-)\s*|\((?=[a-z][a-z0-9_]+\)\s*(?:[:—\[-]|$)))(?P<rest>.*)$"
)
_ACC_VERDICT_RANK = ("FAIL", "WARN", "AMBIGUOUS", "AMB", "SKIPPED", "SKIP", "PASS")
_KEY_LINE = re.compile(r"^[A-Z][A-Za-z /-]{1,24}:(\s|$)")


def _acc_changes_span(lines: List[str]) -> tuple:
    """(start, end) of the lines under the changes heading: to the first blank line, as contracted, and on through a blank line
    that more indented text follows — the paragraphs every report has written since 2026-11-23, after a blank line under the
    heading. The line at column 0 after a blank line is the next section."""
    for i, ln in enumerate(lines):
        if re.search(r"^(Changes (from|vs)|DELTA vs|What changed|CHANGES)", ln):
            a = i + 1
            while a < len(lines) and not lines[a].strip():
                a += 1
            b, contracted = a, a == i + 1
            while b < len(lines):
                if not lines[b].strip():
                    k = b
                    while k < len(lines) and not lines[k].strip():
                        k += 1
                    if k >= len(lines) or _indent(lines[k]) == 0:
                        break
                    contracted = False
                elif not contracted and _indent(lines[b]) == 0:
                    break
                b += 1
            return a, b
    return 0, 0


def parse_acc_sweep(text: str, date: str) -> Report:
    r = Report(job="acc-sweep", date=date, raw=text)
    r.gate = _first(r"^GATE:\s*(\w+)", text) or "UNKNOWN"
    night = _first(r"\bNight[\s-]*(\d+)", (text.strip().splitlines() or [""])[0])      # the TITLE's: "(Night 43)", "Night-88 (date)" and "Night 93 (date)" have all been written
    mode = _first(r"^Mode:\s*(.+)$", text)
    counts = _first(r"^(pass=\d+.*total=\d+)", text, re.M | re.I)
    frame = _first(r"^(?:Scoring frame|Post-09-22 scoring):\s*(.+)$", text)
    r.columns = ["Scenario", "Base track", "Recording", "Verdict", "Score", "Sub-scores / note"]
    r.verdict_col = 3
    for ln in text.splitlines():
        m = _ACC_ROW.match(ln.strip())
        if m:
            r.rows.append([f"{m['id']} {m['name']}", m["base"], m["age"], m["verdict"], m["score"], m["sub"].strip()])

    # The tiles count the table's ROWS. The report's own count line is typed by the agent: on 2026-11-23 it read
    # pass=18 warn=3 over a table of 19 PASS + 2 WARN (it had counted its three "Warnings:" blocks), while the subject,
    # counted by the wrapper from the heartbeat, said 19 / 2. The line is the fallback when no row parses.
    stated = [(k.lower(), int(v)) for k, v in re.findall(r"(pass|fail|warn|skip|amb)=(\d+)", counts, re.I)]
    tally = {k: sum(row[r.verdict_col][:len(k)].lower() == k for row in r.rows) for k in _ACC_COUNT_KEYS}
    if night:
        r.kpis.append(("Night", night))
    r.kpis.extend((k.upper(), str(v)) for k, v in (tally.items() if r.rows else stated))
    if mode:
        r.kpis.append(("Mode", mode))
    if frame:
        r.notes.append("Scoring: " + frame)
    if r.rows and stated and any(tally[k] != v for k, v in stated):
        r.notes.append("Counts above are the table's " + f"{len(r.rows)} rows (" + " ".join(f"{k}={tally[k]}" for k in _ACC_COUNT_KEYS if tally[k]) + "); the report's own count line reads \""
                       + " ".join(counts.split()) + "\".")

    lines = text.splitlines()
    changes_from, changes_to = _acc_changes_span(lines)
    r.changes = [ln.strip() for k, ln in enumerate(lines[changes_from:changes_to], changes_from) if ln.strip() or lines[k - 1].strip()]
    contact = re.findall(r"^\s*Physical Contact:.*$", text, re.M)
    r.notes.extend(c.strip() for c in contact[:3])

    # Failure / warning cards. A card's body is what is indented DEEPER than its head: the heads sat at column 0 until 2026-11-03
    # and have been indented under "Warnings:" since 11-18, where "every indented line" is the rest of the section.
    row_verdict = {row[0].split()[0]: row[r.verdict_col] for row in r.rows}
    steps, owned = [], set()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        m = None if _ACC_ROW.match(s) or changes_from <= i < changes_to else _ACC_CARD_HEAD.match(s)      # the changes are prose
        if not m:
            i += 1
            continue
        head, title, j = _indent(lines[i]), m["rest"], i + 1
        while j < len(lines) and lines[j].strip() and not _ACC_CARD_HEAD.match(lines[j].strip()) and not _KEY_LINE.match(lines[j].strip()):
            # a head wrapped onto the next line: at its own indent inside a section, or deeper while its "[" is still open
            ind = _indent(lines[j])
            if not ((ind == head and head > 0) or (ind > head and title.count("[") > title.count("]"))):
                break
            title += " " + lines[j].strip()
            j += 1
        if j >= len(lines) or not lines[j].strip() or _indent(lines[j]) <= head:
            i += 1
            continue
        ids = re.findall(_ACC_ID, m["ids"])
        owner = ", ".join(ids)
        card = Card(title=_clean_card_title(owner, title))
        while j < len(lines):
            if not lines[j].strip():
                if j + 1 >= len(lines) or not lines[j + 1].strip() or _indent(lines[j + 1]) <= head:
                    break
            elif _indent(lines[j]) <= head:
                break
            else:
                b = lines[j].strip()
                if re.match(r"^(Root cause|Root):", b):
                    card.root_cause, after = _continuation_span(lines, j)
                    j = after - 1
                elif re.match(r"^Action:", b):
                    owned.add(j)
                    card.action, after = _continuation_span(lines, j)
                    steps.append((j, f"{owner}: {card.action}"))
                    j = after - 1
                else:
                    card.lines.append(b)
            j += 1
        # the table's rows are the source, as for the tiles: a verdict word in a card's prose may be about another night
        rows = [row_verdict[sid] for sid in ids if sid in row_verdict]
        vm = re.search(r"\b(PASS|FAIL|WARN)\b", title) or re.search(r"\b(FAIL|WARN)\b", " ".join(card.lines[:3]))
        card.verdict = min(rows, key=_ACC_VERDICT_RANK.index) if rows else (vm.group(1) if vm else "")
        if not card.action:
            found = _extract_actions(" ".join([card.root_cause] + card.lines))
            if found:
                card.action = "; ".join(found)
                steps.extend((i, f"{owner}: {a}") for a in found)
        r.cards.append(card)
        i = j
    # An "Action:" under a head that could not be read is listed without an owner — never under the card above it.
    steps.extend((k, _continuation(lines, k)) for k, ln in enumerate(lines) if k not in owned and re.match(r"^\s*Action:", ln))
    r.next_steps.extend(step for _, step in sorted(steps, key=lambda t: t[0]) if step.strip())
    nxt = re.findall(r"^\s*(?:Next action|Next steps?|Recommend(?:ation)?):\s*(.+)$", text, re.M | re.I)
    r.next_steps.extend(nxt)
    r.next_steps = _dedupe(r.next_steps)
    return r


# Baseline may carry a footnote marker ("91.4*" = stale baseline); gate may have a note.
_SWEEP_ROW = re.compile(
    r"^(?P<track>[a-z][a-z0-9_]+)\s+(?P<base>[\d.]+\*?)\s+(?P<now>[\d.]+)\s+(?P<delta>[+-]?[\d.]+)\s+"
    r"(?P<traj>[\d.]+)?\s*(?P<util>[\d.]+)?\s*(?P<gate>PASS|FAIL|FLAG)(?P<note>.*)$"
)


def parse_sweep(text: str, date: str) -> Report:
    r = Report(job="sweep", date=date, raw=text)
    r.gate = _first(r"^GATE:\s*(\w+)", text) or "UNKNOWN"
    night = _first(r"\(night\s*(\d+)\)", text, re.M | re.I)
    if night:
        r.kpis.append(("Night", night))
    frozen = _first(r"^(⚠\s*FROZEN RECORDINGS.*)$", text)
    if frozen:
        r.notes.append(frozen)
    for key in ("Regressions", "New e-stops", "Flags"):
        v = _first(rf"^{key}[^:]*:\s*(.+)$", text)
        if v:
            r.kpis.append((key, v))
    has_util = bool(re.search(r"\bUtil\b", text))
    r.columns = ["Track", "Baseline", "Now", "Delta", "Trajectory"] + (["Util"] if has_util else []) + ["Gate"]
    r.verdict_col = len(r.columns) - 1
    for ln in text.splitlines():
        m = _SWEEP_ROW.match(ln.strip())
        if m:
            row = [m["track"], m["base"], m["now"], m["delta"], m["traj"] or ""]
            if has_util:
                row.append(m["util"] or "")
            row.append((m["gate"] + (m["note"] or "")).strip())
            r.rows.append(row)
    r.changes = [ln.strip() for ln in _block_after(r"^Standing failures", text) if ln.strip()]
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"^(Next action|Do NOT tune|→)", s):
            r.next_steps.append(s)
        elif re.match(r"^(DIAGNOSIS|STALENESS NOTE|Layer failures)", s):
            r.notes.append(s)
            r.next_steps.extend(_extract_actions(s.split(":", 1)[-1]))
    util_lines = re.findall(r"^\s*(?:Speed Utilisation|Util)[^\n]*$", text, re.M)
    r.notes.extend(u.strip() for u in util_lines[:6])
    r.next_steps = _dedupe(r.next_steps)
    return r


def parse_nightly(text: str, status: str, date: str) -> Report:
    r = Report(job="nightly", date=date, raw=text)
    for key in ("Total", "Passed", "Fixed", "Real breaks \\(unfixed\\)", "Flaky"):
        v = _first(rf"^{key}:\s*(\d+)", text)
        if v:
            r.kpis.append((key.replace("\\", "").replace(" (unfixed)", ""), v))
    real = _first(r"^Real breaks \(unfixed\):\s*(\d+)", text)
    r.gate = "PASS" if real == "0" else ("FAIL" if real else "UNKNOWN")
    delivery = _first(r"delivery=(\w+)", status)
    if delivery:
        r.kpis.append(("Delivery", delivery))
    r.columns = ["Class", "Test", "Reason"]
    r.verdict_col = 0
    section = ""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("## "):
            section = ln[3:].strip()
            continue
        m = re.match(r"^\s*\[(FIXED|FLAKY|REAL_BREAK)\]\s+(\S+)", ln)
        if m:
            reason = ""
            for nxt in lines[i + 1:i + 4]:
                if nxt.strip().startswith("—"):
                    reason = nxt.strip().lstrip("—").strip()
                    break
            cls = {"FIXED": "PASS", "FLAKY": "WARN", "REAL_BREAK": "FAIL"}[m.group(1)]
            r.rows.append([cls, m.group(2), reason])
            if m.group(1) == "REAL_BREAK":
                r.next_steps.append(f"Review REAL_BREAK {m.group(2)} — {reason}")
    if not r.next_steps:
        r.next_steps.append("No real breaks. Flaky set is the known xdist cases (feedback_mpc_tests_xdist_flaky).")
    return r


def parse_process_health(text: str, date: str) -> Report:
    r = Report(job="process-health", date=date, raw=text)
    r.gate = "INFO"
    entries = _first(r"\((\d+) entries", text)
    if entries:
        r.kpis.append(("Log entries", entries))
    heads = re.findall(r"^##\s+(.+)$", text, re.M)
    r.changes = [f"§ {h}" for h in heads[:8]]
    recs = _block_after(r"^##\s+RECOMMEND", text, stop_regex=r"^##\s")
    r.next_steps = _dedupe([ln.strip("-• ").strip() for ln in recs if ln.strip()][:8])
    return r


REPORT_FILES = {"acc-sweep": "acc_sweep_report.txt", "sweep": "sweep_report.txt", "nightly": "nightly_test_report.txt"}


def _report_path(job: str, reports_dir: Path) -> Optional[Path]:
    if job == "process-health":
        files = sorted(reports_dir.glob("process_health_*.md"))
        return files[-1] if files else None
    return reports_dir / REPORT_FILES[job] if job in REPORT_FILES else None


def _report_own_dates(job: str, path: Optional[Path], text: str) -> List[str]:
    # The date a report names for itself: its file name (process-health) or its first three lines.
    src = (path.name if path else "") if job == "process-health" else "\n".join(text.splitlines()[:3])
    return re.findall(r"\d{4}-\d{2}-\d{2}", src)


def _mark_stale(rep: Report, reason: str, path: Optional[Path]) -> None:
    # The report on disk belongs to an earlier run: nothing parsed from it is this run's result.
    # On 2026-11-22 the acc-sweep died before its report and the mail showed GATE PASS from the 11-21 file.
    rep.stale_reason = reason
    try:
        rep.written_at = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if path else ""
    except OSError:
        rep.written_at = ""
    last = f"written {rep.written_at}, gate {rep.gate}" if rep.written_at else "none on disk"
    rep.notes = [f"This run did not write its report ({reason}). The last report ({last}) is attached below as the "
                 f"PREVIOUS report — it is not this run's result."]
    rep.gate = "UNKNOWN"
    rep.kpis, rep.columns, rep.rows, rep.next_steps, rep.changes, rep.cards = [], [], [], [], [], []


def load_report(job: str, reports_dir: Path = REPORTS, date: Optional[str] = None) -> Report:
    date = date or datetime.now().strftime("%Y-%m-%d")
    try:
        if job == "acc-sweep":
            return parse_acc_sweep(_read(_report_path(job, reports_dir)), date)
        if job == "sweep":
            return parse_sweep(_read(_report_path(job, reports_dir)), date)
        if job == "nightly":
            return parse_nightly(_read(_report_path(job, reports_dir)), _read(reports_dir / "nightly_status.txt"), date)
        if job == "process-health":
            path = _report_path(job, reports_dir)
            return parse_process_health(_read(path) if path else "", date)
    except Exception as e:  # never lose the email over a parse bug
        r = Report(job=job, date=date)
        r.parse_error = f"{type(e).__name__}: {e}"
        return r
    return Report(job=job, date=date)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _badge(verdict: str) -> str:
    v = (verdict or "UNKNOWN").upper().split()[0]
    fg, bg = VERDICT_COLOURS.get(v, VERDICT_COLOURS["UNKNOWN"])
    return (f'<span style="display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;'
            f'font-size:12px;color:{fg};background:{bg};letter-spacing:.3px">{html.escape(verdict)}</span>')


def _table(columns: List[str], rows: List[List[str]], verdict_col: Optional[int]) -> str:
    if not rows:
        return '<p style="color:#5f6368;margin:6px 0">No table rows found in the report.</p>'
    th = "".join(f'<th style="text-align:left;padding:8px 10px;border-bottom:2px solid #dadce0;font-size:12px;'
                 f'color:#5f6368;text-transform:uppercase;letter-spacing:.4px">{html.escape(c)}</th>' for c in columns)
    trs = []
    for i, row in enumerate(rows):
        tds = []
        for j, cell in enumerate(row):
            content = _badge(cell) if (verdict_col is not None and j == verdict_col) else html.escape(cell)
            mono = ' font-family:SFMono-Regular,Menlo,Consolas,monospace;font-size:12px' if j not in (0, verdict_col) else ''
            tds.append(f'<td style="padding:8px 10px;border-bottom:1px solid #eceff1;vertical-align:top;{mono}">{content}</td>')
        bg = "#fafafa" if i % 2 else "#ffffff"
        trs.append(f'<tr style="background:{bg}">{"".join(tds)}</tr>')
    return f'<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;width:100%">{th and "<tr>"+th+"</tr>"}{"".join(trs)}</table>'


def _section(title: str, body: str) -> str:
    return (f'<h2 style="font-size:15px;margin:26px 0 8px;color:#202124;border-left:4px solid #1a73e8;'
            f'padding-left:10px">{html.escape(title)}</h2>{body}')


def _pre(text: str, max_lines: int = 400) -> str:
    lines = text.splitlines()
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
        text = "\n".join(["… (truncated)"] + lines)
    return (f'<pre style="font-family:SFMono-Regular,Menlo,Consolas,monospace;font-size:11.5px;line-height:1.35;'
            f'background:#f8f9fa;border:1px solid #e0e0e0;border-radius:6px;padding:12px;overflow-x:auto;'
            f'white-space:pre-wrap;word-break:break-word;color:#3c4043">{html.escape(text)}</pre>')


def render_html(rep: Report, subject: str, log_tail: str, meta: Dict[str, str]) -> str:
    title = JOB_TITLES.get(rep.job, rep.job)
    kpis = "".join(
        f'<span style="display:inline-block;margin:0 8px 8px 0;padding:6px 10px;background:#f1f3f4;border-radius:8px;'
        f'font-size:12.5px;color:#3c4043"><b>{html.escape(k)}</b>&nbsp;{html.escape(v)}</span>'
        for k, v in rep.kpis + [(k, v) for k, v in meta.items() if v]
    )
    notes = "".join(f'<div style="margin:6px 0;padding:10px 12px;background:#fff8e1;border-left:4px solid #f9ab00;'
                    f'border-radius:4px;font-size:13px">{html.escape(n)}</div>' for n in rep.notes)
    if rep.parse_error:
        notes += (f'<div style="margin:6px 0;padding:10px 12px;background:#fce8e6;border-left:4px solid #b3261e;'
                  f'border-radius:4px;font-size:13px">Report parse failed ({html.escape(rep.parse_error)}) — raw report and log below.</div>')

    steps = "".join(f'<li style="margin:6px 0">{html.escape(s)}</li>' for s in rep.next_steps) or \
        '<li style="color:#5f6368">No explicit actions in the report.</li>'
    next_html = _section("Next steps", f'<ol style="margin:4px 0 0 18px;padding:0;font-size:14px;line-height:1.45">{steps}</ol>')

    results_html = _section("Results", _table(rep.columns, rep.rows, rep.verdict_col))

    changes_html = ""
    if rep.changes:
        # the section opens with what changed, so past the limit it keeps its head (`_pre` keeps a log's tail)
        shown = rep.changes[:60] + (["… (continues in the raw report below)"] if len(rep.changes) > 60 else [])
        changes_html = _section("Changes vs last night" if rep.job != "process-health" else "Sections", _pre("\n".join(shown), 61))

    cards_html = ""
    if rep.cards:
        cs = []
        for c in rep.cards:
            fg, bg = VERDICT_COLOURS.get(c.verdict or "UNKNOWN", VERDICT_COLOURS["UNKNOWN"])
            body = ""
            if c.root_cause:
                body += f'<div style="margin:6px 0"><b>Root cause.</b> {html.escape(c.root_cause)}</div>'
            if c.action:
                body += f'<div style="margin:6px 0"><b>Action.</b> {html.escape(c.action)}</div>'
            if c.lines:
                body += _pre("\n".join(c.lines), 30)
            cs.append(f'<div style="margin:10px 0;padding:12px 14px;border:1px solid #e0e0e0;border-left:5px solid {fg};'
                      f'border-radius:6px;background:#fff"><div style="font-weight:600;margin-bottom:4px">{html.escape(c.title)}</div>{body}</div>')
        cards_html = _section("Failures and warnings — detail", "".join(cs))

    appendix = _section("Raw report", _pre(rep.raw or "(report file missing)", 400))
    if log_tail.strip():
        appendix += _section("Log tail", _pre(log_tail, 80))

    badge = f"GATE {rep.gate}"
    fg, bg = VERDICT_COLOURS.get(rep.gate.upper(), VERDICT_COLOURS["UNKNOWN"])
    if rep.stale_reason:
        badge = rep.stale_reason
        fg, bg = VERDICT_COLOURS["FAIL"]
        next_html = results_html = changes_html = cards_html = ""
        appendix = _section("Log tail", _pre(log_tail, 80)) if log_tail.strip() else ""
        appendix += _section(f"Previous report (written {rep.written_at or 'unknown'}) — NOT this run's",
                             _pre(rep.raw or "(report file missing)", 400))
    return f"""<!doctype html><html><body style="margin:0;padding:0;background:#eef1f4">
<div style="max-width:880px;margin:0 auto;padding:20px 16px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#202124">
  <div style="background:#ffffff;border-radius:10px;box-shadow:0 1px 3px rgba(0,0,0,.08);overflow:hidden">
    <div style="padding:18px 22px;background:#202124;color:#fff">
      <div style="font-size:12px;letter-spacing:.6px;text-transform:uppercase;color:#bdc1c6">AV stack · {html.escape(title)}</div>
      <div style="display:flex;align-items:center;justify-content:space-between;margin-top:6px">
        <div style="font-size:20px;font-weight:600">{html.escape(rep.date)}</div>
        <div style="padding:4px 14px;border-radius:14px;font-weight:700;font-size:13px;color:{fg};background:{bg}">{html.escape(badge)}</div>
      </div>
      <div style="font-size:12.5px;color:#bdc1c6;margin-top:6px">{html.escape(subject)}</div>
    </div>
    <div style="padding:16px 22px 24px">
      <div style="margin-bottom:6px">{kpis}</div>
      {notes}
      {next_html}
      {results_html}
      {changes_html}
      {cards_html}
      {appendix}
      <div style="margin-top:22px;font-size:11.5px;color:#80868b">Generated {html.escape(datetime.now().strftime('%Y-%m-%d %H:%M %Z').strip())} by tools/nightly/report_render.py · reports in data/reports/ · this email is also available as plain text.</div>
    </div>
  </div>
</div></body></html>"""


def render_text(rep: Report, subject: str, log_tail: str) -> str:
    if rep.stale_reason:
        out = [subject, "=" * len(subject), f"RUN: {rep.stale_reason} — the report was not written by this run", ""]
        out += rep.notes + [""]
        if log_tail.strip():
            out += ["LOG TAIL", log_tail, ""]
        out += [f"PREVIOUS REPORT (written {rep.written_at or 'unknown'}) — NOT this run's", rep.raw or "(report file missing)"]
        return "\n".join(out)
    out = [subject, "=" * len(subject), f"GATE: {rep.gate}", ""]
    if rep.kpis:
        out.append("  ".join(f"{k}={v}" for k, v in rep.kpis)); out.append("")
    if rep.next_steps:
        out.append("NEXT STEPS"); out += [f"  {i}. {s}" for i, s in enumerate(rep.next_steps, 1)]; out.append("")
    out.append("REPORT"); out.append(rep.raw or "(report file missing)"); out.append("")
    if log_tail.strip():
        out.append("LOG TAIL"); out.append(log_tail)
    return "\n".join(out)


def render(job: str, subject: str, log_tail: str = "", reports_dir: Path = REPORTS,
           meta: Optional[Dict[str, str]] = None, date: Optional[str] = None,
           stale_reason: Optional[str] = None) -> Tuple[str, str]:
    rep = load_report(job, reports_dir, date)
    # stale_reason: a reason = the wrapper's run wrote no report; "" = the wrapper vouches that it did;
    # None = nobody said (a preview, another caller) — then a report whose header names only OTHER dates
    # is still not shown as this date's result.
    path = _report_path(job, reports_dir)
    if stale_reason:
        _mark_stale(rep, stale_reason, path)
    elif stale_reason is None:
        own = _report_own_dates(job, path, rep.raw)
        if own and rep.date not in own:
            _mark_stale(rep, f"REPORT DATED {own[0]}", path)
    meta = dict(meta or {})
    if log_tail:
        pf = _first(r"preflight dt_p95:\s*(\d+ms[^\n]*)", log_tail)
        if pf:
            meta.setdefault("Preflight", pf)
        model = _first(r"model=([\w.-]+)", log_tail)
        if model:
            meta.setdefault("Model", model)
    return render_text(rep, subject, log_tail), render_html(rep, subject, log_tail, meta)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", choices=sorted(JOB_TITLES))
    ap.add_argument("--preview", help="write HTML here instead of printing text")
    ap.add_argument("--log", help="log file whose tail becomes the appendix")
    ap.add_argument("--stale-report", metavar="REASON", help="render as a run that wrote no report (e.g. 'USAGE LIMIT')")
    a = ap.parse_args()
    tail = ""
    if a.log and Path(a.log).exists():
        tail = "\n".join(Path(a.log).read_text(errors="replace").splitlines()[-100:])
    text, htm = render(a.job, f"preview: {a.job}", tail, stale_reason=a.stale_report)
    if a.preview:
        Path(a.preview).write_text(htm)
        print(f"wrote {a.preview}")
    else:
        print(text)
    sys.exit(0)
