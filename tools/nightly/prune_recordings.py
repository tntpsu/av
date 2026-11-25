#!/usr/bin/env python3
"""Nightly recording retention (2026-10-01, after the disk hit 99 %).

Keeps:  every recording referenced anywhere in the repo (tests/fixtures, tests, tools,
        docs, .claude — goldens, ACC references, doc citations), every recording newer
        than --keep-days, the newest --keep-per-track per track_id, and anything written
        in the last 10 minutes. Everything else under data/recordings/*.h5 is deleted.
        "Referenced" = the recording's stamp (YYYYMMDD_HHMMSS) appears literally, with or
        without the recording_ prefix and the .h5 suffix. A name assembled in code from
        fragments is invisible to the scan — write it in full.
Expiry: a citation in the two dated work logs (LOG_DOCS) lives as long as its entry — the
        nearest entry heading above it (## / ### / **T-). A TASK entry (the heading names
        T-...) releases its recordings --log-citation-days after the newest date in a heading
        that says it is finished (DONE, FIXED, LANDED, PROMOTED, REFUTED, RESOLVED, CLOSED,
        COMPLETE, WITHDRAWN, SUPERSEDED — in capitals) and does not say OPEN; a JOURNAL entry
        (any other dated heading) that long after its date. No date, no closing word, or the
        word OPEN: the citation stays. Every other citer pins for good, so the way to keep a
        log-cited recording is to cite it anywhere else. 0 = a log citation never expires.
Bound:  when the kept pool exceeds --max-pool-gb, or the volume has less than --min-free-gb
        free, the oldest "recent" recordings older than --bound-keep-days go until it fits.
        Referenced, newest-per-track and younger files are never taken: if they alone
        exceed the bound the line says bound=UNMET. 0 = that bound is off. GB = 2**30 bytes.
Writes: one manifest PER RUN — data/reports/prune/prune_<date>_<HHMMSS>.json for --apply,
        ..._dryrun.json for a preview — never over an existing file (two prunes run each
        night), and prints one summary line the nightly log/email can carry:
        RECORDINGS_PRUNE deleted=<n> freed_gb=<x> pool_gb=<y> pool_files=<n> free_gb=<z>
        bound=<off|ok|binding(n=..)|UNMET(short_gb=..)> log_expired=<n>

Usage:
    python3 tools/nightly/prune_recordings.py            # dry run (default)
    python3 tools/nightly/prune_recordings.py --apply
    python3 tools/nightly/prune_recordings.py --apply --keep-days 14 --keep-per-track 3
    python3 tools/nightly/prune_recordings.py --max-pool-gb 0 --min-free-gb 0 --log-citation-days 0   # the pre-2026-11-25 rules
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REC_DIR = REPO / "data" / "recordings"
MANIFEST_DIR = REPO / "data" / "reports" / "prune"
REF_GLOBS = ("tests/fixtures/*.json", "tests/*.py", "tools/**/*.py", "docs/**/*.md",
             ".claude/**/*.md", "CLAUDE.md", "config/**/*.yaml", "tracks/**/*.yml")
LOG_DOCS = ("docs/agent/tasks.md", "docs/agent/current_state.md")
_STAMP_RE = re.compile(r"(?<!\d)\d{8}_\d{6}(?!\d)")
_DATE_RE = re.compile(r"(?<!\d)(20\d\d)-(\d\d)-(\d\d)(?!\d)")
_TASK_HEADING_RE = re.compile(r"(?:#{2,3} |\*\*)T-[A-Z0-9]")
_CLOSED_RE = re.compile(r"(?<![\w-])(?:DONE|FIXED|LANDED|PROMOTED|REFUTED|RESOLVED|CLOSED|COMPLETED?|WITHDRAWN|SUPERSEDED)(?![\w-])")
MIN_AGE_S = 600.0  # never touch a file the recorder may still be writing
GB = 2**30


def _cited(text: str) -> set[str]:
    return {f"recording_{s}.h5" for s in _STAMP_RE.findall(text)}


def _latest_date(line: str) -> datetime.date | None:
    dates = []
    for y, m, d in _DATE_RE.findall(line):
        try:
            dates.append(datetime.date(int(y), int(m), int(d)))
        except ValueError:
            continue
    return max(dates, default=None)


def live_log_citations(text: str, *, days: float, now: float | None = None) -> tuple[set[str], set[str]]:
    today = datetime.date.fromtimestamp(time.time() if now is None else now)
    live_names: set[str] = set()
    every: set[str] = set()
    live = True  # the preamble and an undated "## " section are standing content
    for line in text.splitlines():
        if line.startswith(("## ", "### ", "**T-")):
            latest, is_open, task = _latest_date(line), "OPEN" in line, bool(_TASK_HEADING_RE.match(line))
            if task or latest is not None or is_open:
                closed = latest is not None and not is_open and (not task or bool(_CLOSED_RE.search(line)))
                live = not (closed and (today - latest).days > days)
            elif line.startswith("## "):
                live = True
        names = _cited(line)
        every |= names
        if live:
            live_names |= names
    return live_names, every - live_names


def scan_references(repo: Path = REPO, *, log_citation_days: float = 0.0, now: float | None = None) -> tuple[set[str], set[str]]:
    ref: set[str] = set()
    aged: set[str] = set()
    for pat in REF_GLOBS:
        for f in glob.glob(str(repo / pat), recursive=True):
            try:
                text = Path(f).read_text(errors="ignore")
            except OSError:
                continue
            if log_citation_days > 0 and Path(f).relative_to(repo).as_posix() in LOG_DOCS:
                live, expired = live_log_citations(text, days=log_citation_days, now=now)
                ref |= live
                aged |= expired
            else:
                ref |= _cited(text)
    return ref, aged - ref


def referenced_recordings(repo: Path = REPO, *, log_citation_days: float = 0.0, now: float | None = None) -> set[str]:
    return scan_references(repo, log_citation_days=log_citation_days, now=now)[0]


def track_id_of(path: Path) -> str:
    try:
        import h5py  # local import: keep the script usable without h5py for dry runs
        with h5py.File(path, "r") as f:
            if "metadata" in f.attrs:
                meta = json.loads(f.attrs["metadata"])
                return str(meta.get("recording_provenance", {}).get("track_id", "unknown"))
    except Exception:
        pass
    return "unknown"


def plan(rec_dir: Path = REC_DIR, *, keep_days: float, keep_per_track: int, now: float | None = None,
         refs: set[str] | None = None, expired_refs: set[str] | frozenset[str] = frozenset(),
         max_pool_gb: float = 0.0, min_free_gb: float = 0.0, bound_keep_days: float = 2.0,
         free_bytes: int | None = None) -> dict:
    now = time.time() if now is None else now
    refs = referenced_recordings() if refs is None else refs
    files = sorted(rec_dir.glob("recording_*.h5"), key=os.path.getmtime)
    newest_per_track: dict[str, list[Path]] = {}
    for p in reversed(files):
        tid = track_id_of(p)
        bucket = newest_per_track.setdefault(tid, [])
        if len(bucket) < keep_per_track:
            bucket.append(p)
    protected_newest = {p.name for b in newest_per_track.values() for p in b}
    delete, keep = [], []
    age: dict[str, float] = {}
    for p in files:
        age_d = age[p.name] = (now - os.path.getmtime(p)) / 86400.0
        reason = None
        if p.name in refs:
            reason = "referenced"
        elif (now - os.path.getmtime(p)) < MIN_AGE_S:
            reason = "being_written"
        elif age_d <= keep_days:
            reason = "recent"
        elif p.name in protected_newest:
            reason = "newest_per_track"
        entry = {"file": p.name, "bytes": p.stat().st_size, "age_days": round(age_d, 1)}
        if reason:
            keep.append({**entry, "reason": reason})
        else:
            delete.append({**entry, "rule": "log_citation_expired"} if p.name in expired_refs else entry)
    bound: dict = {"state": "off"}
    if max_pool_gb > 0 or min_free_gb > 0:
        free = (shutil.disk_usage(rec_dir).free if free_bytes is None else free_bytes) + sum(e["bytes"] for e in delete)
        excess = max(sum(e["bytes"] for e in keep) - max_pool_gb * GB if max_pool_gb > 0 else 0.0,
                     min_free_gb * GB - free if min_free_gb > 0 else 0.0)
        taken = []
        for e in keep:  # oldest first
            if excess <= 0:
                break
            if e["reason"] == "recent" and age[e["file"]] > bound_keep_days:
                taken.append(e)
                excess -= e["bytes"]
        keep = [e for e in keep if e not in taken]
        delete += [{"file": e["file"], "bytes": e["bytes"], "age_days": e["age_days"], "rule": "pool_bound"} for e in taken]
        bound = {"state": "unmet" if excess > 0 else "binding" if taken else "ok", "deleted": len(taken),
                 "short_gb": round(max(excess, 0.0) / GB, 2)}
    return {"delete": delete, "keep": keep, "bound": bound}


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def write_manifest(payload: dict, *, applied: bool, now: float | None = None) -> Path:
    stem = time.strftime("prune_%Y-%m-%d_%H%M%S", time.localtime(now)) + ("" if applied else "_dryrun")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        path = MANIFEST_DIR / (f"{stem}.json" if n == 1 else f"{stem}_{n}.json")
        try:
            with open(path, "x") as fh:
                fh.write(json.dumps(payload, indent=1) + "\n")
            return path
        except FileExistsError:
            n += 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    ap.add_argument("--keep-days", type=float, default=14.0)
    ap.add_argument("--keep-per-track", type=int, default=3)
    ap.add_argument("--max-pool-gb", type=float, default=60.0, help="pool size bound, GiB (0 = off)")
    ap.add_argument("--min-free-gb", type=float, default=30.0, help="free-space floor on the recordings volume, GiB (0 = off)")
    ap.add_argument("--bound-keep-days", type=float, default=2.0, help="a bound never takes a recording younger than this")
    ap.add_argument("--log-citation-days", type=float, default=45.0,
                    help="a citation in docs/agent/tasks.md / current_state.md expires with its entry (0 = never)")
    ap.add_argument("--recordings-dir", default=str(REC_DIR))
    args = ap.parse_args(argv[1:])
    rec_dir = Path(args.recordings_dir)
    refs, expired_refs = scan_references(log_citation_days=args.log_citation_days)
    result = plan(rec_dir, keep_days=args.keep_days, keep_per_track=args.keep_per_track, refs=refs, expired_refs=expired_refs,
                  max_pool_gb=args.max_pool_gb, min_free_gb=args.min_free_gb, bound_keep_days=args.bound_keep_days)
    freed = 0
    for e in result["delete"]:
        if args.apply:
            try:
                (rec_dir / e["file"]).unlink()
                freed += e["bytes"]
            except OSError as exc:
                e["error"] = str(exc)
        else:
            freed += e["bytes"]
    pool = [p.stat().st_size for p in rec_dir.glob("*.h5")]
    free_gb = shutil.disk_usage(rec_dir).free / GB
    now = time.time()
    manifest = write_manifest({"date": time.strftime("%Y-%m-%d", time.localtime(now)),
                               "time": time.strftime("%H:%M:%S", time.localtime(now)), "applied": args.apply,
                               "keep_days": args.keep_days, "keep_per_track": args.keep_per_track,
                               "max_pool_gb": args.max_pool_gb, "min_free_gb": args.min_free_gb,
                               "bound_keep_days": args.bound_keep_days, "log_citation_days": args.log_citation_days, **result},
                              applied=args.apply, now=now)
    mode = "deleted" if args.apply else "would_delete"
    b = result["bound"]
    bound = {"binding": f"binding(n={b.get('deleted')})", "unmet": f"UNMET(short_gb={b.get('short_gb')})"}.get(b["state"], b["state"])
    log_expired = sum(e.get("rule") == "log_citation_expired" for e in result["delete"])
    print(f"RECORDINGS_PRUNE {mode}={len(result['delete'])} freed_gb={freed / GB:.1f} "
          f"pool_gb={sum(pool) / GB:.1f} pool_files={len(pool)} free_gb={free_gb:.1f} "
          f"bound={bound} log_expired={log_expired} manifest={_rel(manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
