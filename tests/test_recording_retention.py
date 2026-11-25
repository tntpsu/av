"""Camera stride in the recorder + nightly recording retention (2026-10-01).

Camera images were ~75 % of every 150 MB recording and the pool grew 3.4 GB/day until
the disk hit 99 %. The stride keeps camera/images 1:1 with frames (zero placeholders
compress to ~nothing) so index-based consumers keep working; the prune script keeps
goldens/referenced, recent, and newest-per-track files.

2026-11-25: the 14-day window was the only bound, so two days of full-rate batch runs (776 files, 105 GB) took
the disk to 97 %, and since the scan reads bare stamps every citation in a work log pinned its recording for
good. The pool now has a size bound and a free-space floor that shorten the "recent" window, and a citation in
docs/agent/tasks.md / current_state.md lives as long as the entry that makes it.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.formats.data_format import CameraFrame  # noqa: E402
from data.recorder import DataRecorder  # noqa: E402
from tools.nightly import prune_recordings as pr  # noqa: E402


def _record(tmp_path: Path, stride: str | None, n: int = 12) -> Path:
    if stride is None:
        os.environ.pop("AV_RECORD_CAMERA_STRIDE", None)
    else:
        os.environ["AV_RECORD_CAMERA_STRIDE"] = stride
    try:
        rec = DataRecorder(str(tmp_path), recording_name=f"stride_{stride or 1}")
        rng = np.random.default_rng(0)
        for i in range(n):
            img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
            rec.record_camera_frame(CameraFrame(image=img, timestamp=i * 0.05, frame_id=i))
        rec.flush()
        rec.close()
    finally:
        os.environ.pop("AV_RECORD_CAMERA_STRIDE", None)
    return rec.output_file


class TestCameraStride:
    def test_default_is_full_rate_and_flags_all_zero(self, tmp_path):
        out = _record(tmp_path, None)
        with h5py.File(out, "r") as f:
            assert f["camera/images"].shape[0] == 12
            assert int(f["camera/image_is_placeholder"][:].sum()) == 0
            assert json.loads(f.attrs["metadata"])["recording_provenance"]["camera_stride"] == 1

    def test_stride_keeps_every_nth_and_stays_one_to_one(self, tmp_path):
        out = _record(tmp_path, "4")
        with h5py.File(out, "r") as f:
            imgs = f["camera/images"]; flags = f["camera/image_is_placeholder"][:]
            assert imgs.shape[0] == 12 == len(flags)          # still 1:1 with frames
            assert flags.tolist() == [0, 1, 1, 1] * 3
            assert imgs[1].max() == 0 and imgs[4].max() > 0   # placeholder vs kept
            assert json.loads(f.attrs["metadata"])["recording_provenance"]["camera_stride"] == 4

    def test_stride_shrinks_the_file(self, tmp_path):
        full = _record(tmp_path / "a", None); strided = _record(tmp_path / "b", "4")
        assert strided.stat().st_size < 0.5 * full.stat().st_size

    def test_bad_env_value_falls_back_to_full_rate(self, tmp_path):
        out = _record(tmp_path, "banana")
        with h5py.File(out, "r") as f:
            assert int(f["camera/image_is_placeholder"][:].sum()) == 0


class TestPrunePlan:
    def _mk(self, d: Path, name: str, age_days: float, track: str = "s_loop", size: int = 10) -> Path:
        p = d / name
        with h5py.File(p, "w") as f:
            f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": track}})
            f.create_dataset("pad", data=np.zeros(size, dtype=np.uint8))
        t = time.time() - age_days * 86400
        os.utime(p, (t, t))
        return p

    def test_rules(self, tmp_path):
        d = tmp_path / "rec"; d.mkdir()
        self._mk(d, "recording_20260101_000000.h5", 100)                    # old, unreferenced → delete
        self._mk(d, "recording_20260102_000000.h5", 100)                    # old but referenced → keep
        self._mk(d, "recording_20260103_000000.h5", 5)                      # recent → keep
        self._mk(d, "recording_20260104_000000.h5", 40, track="hairpin_15")  # old, only one of its track → keep (newest per track)
        self._mk(d, "recording_20260105_000000.h5", 50, track="hairpin_15")  # older sibling → delete when keep_per_track=1
        self._mk(d, "recording_20260106_000000.h5", 0.001)                  # just written → keep
        res = pr.plan(d, keep_days=14, keep_per_track=1, refs={"recording_20260102_000000.h5"})
        deleted = {e["file"] for e in res["delete"]}
        kept = {e["file"]: e["reason"] for e in res["keep"]}
        assert deleted == {"recording_20260101_000000.h5", "recording_20260105_000000.h5"}
        assert kept["recording_20260102_000000.h5"] == "referenced"
        assert kept["recording_20260103_000000.h5"] == "recent"
        assert kept["recording_20260104_000000.h5"] == "newest_per_track"
        assert kept["recording_20260106_000000.h5"] == "being_written"

    def test_referenced_scan_finds_goldens(self):
        refs = pr.referenced_recordings()
        goldens = json.loads((REPO_ROOT / "tests/fixtures/golden_recordings.json").read_text())["tracks"]
        for p in goldens.values():
            assert Path(p).name in refs

    @pytest.mark.parametrize("cited", ["recording_20260102_030405.h5", "recording_20260102_030405", "`20260102_030405`",
                                       "recording_20260102_030405.mcap", '("20260101_000000", "20260102_030405")'])
    def test_referenced_scan_reads_the_stamp_with_or_without_prefix_and_suffix(self, tmp_path, cited):
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "note.md").write_text(f"the arc is in {cited} (hairpin)")
        assert "recording_20260102_030405.h5" in pr.referenced_recordings(tmp_path)

    def test_referenced_scan_does_not_read_a_stamp_out_of_a_longer_number(self, tmp_path):
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "note.md").write_text("run 120260102_030405, id 20260102_0304056, frame 2026010_030405")
        assert pr.referenced_recordings(tmp_path) == set()

    def test_no_recording_name_is_assembled_around_a_partial_stamp(self):
        built = re.compile(r"recording_(\d[\d_]*\{|\{[^}]*\}_?\d)")
        hits = [f"{p.relative_to(REPO_ROOT)}:{i}" for pat in ("tests/*.py", "tools/**/*.py") for p in sorted(REPO_ROOT.glob(pat))
                for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1) if built.search(line)]
        assert not hits, f"the retention scan cannot see a stamp assembled in code — write the name in full: {hits}"

    def test_dry_run_deletes_nothing(self, tmp_path, monkeypatch):
        d = tmp_path / "rec"; d.mkdir()
        self._mk(d, "recording_20260101_000000.h5", 100)
        monkeypatch.setattr(pr, "MANIFEST_DIR", tmp_path / "man")
        assert pr.main(["prune", "--recordings-dir", str(d), "--keep-per-track", "0"]) == 0
        assert (d / "recording_20260101_000000.h5").exists()
        manifests = list((tmp_path / "man").glob("prune_*.json"))
        assert len(manifests) == 1 and manifests[0].name.endswith("_dryrun.json")
        assert json.loads(manifests[0].read_text())["applied"] is False

    def test_each_run_writes_its_own_manifest(self, tmp_path, monkeypatch):
        d = tmp_path / "rec"; d.mkdir()
        monkeypatch.setattr(pr, "MANIFEST_DIR", tmp_path / "man")
        monkeypatch.setattr(pr, "scan_references", lambda *a, **k: (set(), set()))  # this file cites the stamps below
        argv = ["prune", "--recordings-dir", str(d), "--keep-per-track", "0"]
        self._mk(d, "recording_20260101_000000.h5", 100)
        assert pr.main(argv + ["--apply"]) == 0
        self._mk(d, "recording_20260102_000000.h5", 100)
        assert pr.main(argv) == 0                  # a preview between the two real runs
        assert pr.main(argv + ["--apply"]) == 0
        applied = [json.loads(p.read_text()) for p in sorted((tmp_path / "man").glob("prune_*.json"))
                   if not p.name.endswith("_dryrun.json")]
        assert sorted([e["file"] for e in m["delete"]] for m in applied) == [["recording_20260101_000000.h5"],
                                                                             ["recording_20260102_000000.h5"]]
        assert all(m["applied"] and m["time"] for m in applied)
        assert not list(d.glob("*.h5"))

    def test_plan_has_no_bound_unless_asked(self, tmp_path):
        d = tmp_path / "rec"; d.mkdir()
        self._mk(d, "recording_20260107_000000.h5", 13)
        res = pr.plan(d, keep_days=14, keep_per_track=0, refs=set())
        assert res["delete"] == [] and res["bound"] == {"state": "off"}

    def test_pool_cap_takes_the_oldest_recent_until_the_pool_fits(self, tmp_path):
        d = tmp_path / "rec"; d.mkdir()
        for name, age in (("recording_20260107_000000.h5", 13), ("recording_20260108_000000.h5", 9), ("recording_20260109_000000.h5", 6),
                          ("recording_20260110_000000.h5", 3), ("recording_20260111_000000.h5", 1), ("recording_20260112_000000.h5", 0.3)):
            self._mk(d, name, age)
        one = (d / "recording_20260107_000000.h5").stat().st_size
        cap = (6 * one - 1.5 * one) / pr.GB      # one and a half files over: two must go
        res = pr.plan(d, keep_days=14, keep_per_track=0, refs=set(), max_pool_gb=cap)
        assert [(e["file"], e["rule"]) for e in res["delete"]] == [("recording_20260107_000000.h5", "pool_bound"),
                                                                   ("recording_20260108_000000.h5", "pool_bound")]
        assert res["bound"] == {"state": "binding", "deleted": 2, "short_gb": 0.0}
        assert sum(e["bytes"] for e in res["keep"]) <= cap * pr.GB
        assert pr.plan(d, keep_days=14, keep_per_track=0, refs=set(), max_pool_gb=6 * one / pr.GB)["bound"]["state"] == "ok"

    def test_a_bound_never_takes_a_referenced_a_newest_or_a_young_recording(self, tmp_path):
        d = tmp_path / "rec"; d.mkdir()
        self._mk(d, "recording_20260107_000000.h5", 13)                      # recent and older than bound_keep_days → the only candidate
        self._mk(d, "recording_20260108_000000.h5", 12)                      # referenced
        self._mk(d, "recording_20260109_000000.h5", 40, track="hairpin_15")  # the newest of its track
        self._mk(d, "recording_20260110_000000.h5", 1.5)                     # younger than bound_keep_days
        self._mk(d, "recording_20260111_000000.h5", 0.001)                   # being written
        res = pr.plan(d, keep_days=14, keep_per_track=1, refs={"recording_20260108_000000.h5"}, max_pool_gb=1 / pr.GB)
        assert [e["file"] for e in res["delete"]] == ["recording_20260107_000000.h5"]
        assert res["bound"]["state"] == "unmet" and res["bound"]["deleted"] == 1
        assert {e["file"]: e["reason"] for e in res["keep"]} == {
            "recording_20260108_000000.h5": "referenced", "recording_20260109_000000.h5": "newest_per_track",
            "recording_20260110_000000.h5": "recent", "recording_20260111_000000.h5": "being_written"}

    def test_free_space_floor_counts_what_the_ordinary_rules_already_free(self, tmp_path):
        d = tmp_path / "rec"; d.mkdir()
        self._mk(d, "recording_20260101_000000.h5", 100)   # old → the ordinary rule deletes it
        self._mk(d, "recording_20260107_000000.h5", 10)
        self._mk(d, "recording_20260108_000000.h5", 5)
        one = (d / "recording_20260101_000000.h5").stat().st_size
        kw = dict(keep_days=14, keep_per_track=0, refs=set(), free_bytes=1000)
        met = pr.plan(d, **kw, min_free_gb=(1000 + one) / pr.GB)
        assert [e["file"] for e in met["delete"]] == ["recording_20260101_000000.h5"] and met["bound"]["state"] == "ok"
        short = pr.plan(d, **kw, min_free_gb=(1000 + one + 1) / pr.GB)   # one byte short → the oldest recent goes too
        assert [(e["file"], e.get("rule")) for e in short["delete"]] == [("recording_20260101_000000.h5", None),
                                                                         ("recording_20260107_000000.h5", "pool_bound")]
        assert short["bound"]["state"] == "binding"

    def test_an_expired_citation_falls_through_to_the_ordinary_rules(self, tmp_path):
        d = tmp_path / "rec"; d.mkdir()
        self._mk(d, "recording_20260101_000000.h5", 100)                      # cited only by an aged-out log entry → deleted, marked
        self._mk(d, "recording_20260102_000000.h5", 5)                        # the same, but recent
        self._mk(d, "recording_20260103_000000.h5", 100, track="hairpin_15")  # the same, but the newest of its track
        self._mk(d, "recording_20260104_000000.h5", 100)                      # never cited → deleted, unmarked
        res = pr.plan(d, keep_days=14, keep_per_track=1, refs=set(), expired_refs={
            "recording_20260101_000000.h5", "recording_20260102_000000.h5", "recording_20260103_000000.h5"})
        assert {e["file"]: e.get("rule") for e in res["delete"]} == {"recording_20260101_000000.h5": "log_citation_expired",
                                                                    "recording_20260104_000000.h5": None}
        assert {e["file"]: e["reason"] for e in res["keep"]} == {"recording_20260102_000000.h5": "recent",
                                                                 "recording_20260103_000000.h5": "newest_per_track"}

    def test_the_nightly_runs_the_tools_default_bounds(self, tmp_path, monkeypatch):
        d = tmp_path / "rec"; d.mkdir()
        monkeypatch.setattr(pr, "MANIFEST_DIR", tmp_path / "man")
        assert pr.main(["prune", "--recordings-dir", str(d)]) == 0
        m = json.loads(next((tmp_path / "man").glob("prune_*.json")).read_text())
        assert (m["max_pool_gb"], m["min_free_gb"], m["bound_keep_days"], m["log_citation_days"]) == (60.0, 30.0, 2.0, 45.0)
        assert m["bound"]["state"] != "off"
        for sh in ("tools/nightly/sweep/run.sh", "tools/nightly/acc-sweep/run.sh"):
            call = re.search(r"prune_recordings\.py --apply[^\n]*", (REPO_ROOT / sh).read_text()).group(0)
            assert not re.search(r"--(max-pool-gb|min-free-gb|bound-keep-days|log-citation-days)", call), f"{sh} overrides a default"


def _recs(*stamps: str) -> set[str]:
    return {f"recording_{stamp}.h5" for stamp in stamps}


class TestLogCitationExpiry:
    NOW = time.mktime((2026, 6, 1, 12, 0, 0, 0, 0, -1))
    LOG = """# Tasks

**Last updated:** 2026-06-01 — the preamble cites 20200101_000001

## Queued — pick up next

an undated section is standing content: 20200101_000002

### T-A — OPEN 2026-01-05 (old, and still open)

input 20200101_000003

### T-B — DONE 2026-01-05

closed input 20200101_000004

### Measurement

a sub-heading keeps its entry's state: 20200101_000005

**T-C — OPEN** a task paragraph inside the closed entry, 20200101_000006

### T-D — started 2026-01-05, DONE 2026-05-20

aged by its latest date: 20200101_000007

### T-E — a task heading with no state word (2026-01-05)

no evidence that it is finished: 20200101_000008

### T-F — FILED 2026-01-05 (never started)

20200101_000013

### T-G-DONE-RIGHT — closed_pi lands it, fixed-30 deg normalisation (2026-01-05)

a closing word in the task id or in lower case is not a state: 20200101_000014

### T-H — FIXED 2026-01-05

20200101_000015

### T-I — an undated task right after a closed one

20200101_000016

## 2026-01-05 — a journal entry

20200101_000017

### Open — the user's decisions

a journal sub-heading: 20200101_000018

## Backlog (immediate)

20200101_000009
"""
    EXPIRED = ("20200101_000004", "20200101_000005", "20200101_000015", "20200101_000017", "20200101_000018")

    def test_a_task_releases_its_recordings_when_closed_and_a_journal_entry_by_its_date(self):
        live, expired = pr.live_log_citations(self.LOG, days=45, now=self.NOW)
        assert expired == _recs(*self.EXPIRED)
        assert live == _recs("20200101_000001", "20200101_000002", "20200101_000003", "20200101_000006", "20200101_000007",
                             "20200101_000008", "20200101_000009", "20200101_000013", "20200101_000014", "20200101_000016")

    def test_the_window_is_the_entrys_date_not_the_recordings(self):
        assert pr.live_log_citations(self.LOG, days=200, now=self.NOW)[1] == set()
        assert pr.live_log_citations(self.LOG, days=5, now=self.NOW)[1] == _recs(*self.EXPIRED, "20200101_000007")

    def test_only_the_two_work_logs_expire_and_any_other_citer_pins(self, tmp_path):
        (tmp_path / "docs" / "agent").mkdir(parents=True)
        closed = "### T-B — DONE 2026-01-05\n\nclosed input {}\n"
        (tmp_path / "docs/agent/tasks.md").write_text(closed.format("20200101_000004 and 20200101_000010"))
        (tmp_path / "docs/agent/current_state.md").write_text("## 2026-01-05 — a journal entry\n\n### Measurement\n\n20200101_000011\n")
        (tmp_path / "docs/agent/performance.md").write_text(closed.format("20200101_000012"))       # not a work log
        (tmp_path / "docs/agent/architecture.md").write_text("the baseline is 20200101_000010\n")   # a second citer
        assert pr.scan_references(tmp_path, log_citation_days=45, now=self.NOW) == (_recs("20200101_000010", "20200101_000012"), _recs("20200101_000004", "20200101_000011"))
        everything = _recs("20200101_000004", "20200101_000010", "20200101_000011", "20200101_000012")
        assert pr.scan_references(tmp_path, now=self.NOW) == (everything, set())      # 0 = a log citation never expires
        assert pr.referenced_recordings(tmp_path) == everything

    def test_the_real_work_logs_still_carry_the_dates_and_the_closing_words_the_rule_reads(self):
        for doc in pr.LOG_DOCS:
            text = (REPO_ROOT / doc).read_text()
            markers = [line for line in text.splitlines() if line.startswith(("## ", "### ", "**T-"))]
            assert sum(pr._latest_date(line) is not None for line in markers) >= 20, f"{doc}: entry headings no longer carry dates"
            live, expired = pr.live_log_citations(text, days=45)
            assert not (live & expired) and (live | expired) == pr._cited(text)
            assert pr.live_log_citations(text, days=36500)[1] == set()
        tasks = [line for line in (REPO_ROOT / "docs/agent/tasks.md").read_text().splitlines() if pr._TASK_HEADING_RE.match(line)]
        assert sum(bool(pr._CLOSED_RE.search(line)) for line in tasks) >= 20, \
            "task headings no longer say DONE / FIXED / ... in capitals: no task would ever release its recordings"
