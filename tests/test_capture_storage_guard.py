"""Exercise admission, running-child cancellation and conservative smoke retention."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from tools.nightly import storage_guard as sg


def test_complete_duration_is_reserved_even_for_sparse_camera_recording():
    reserve, budget = sg.capture_budget(["--duration", "120", "--camera-stride", "22"], {})
    assert reserve == 15 * 2**30
    assert budget == 435_600_000


@pytest.mark.parametrize("args,env", [
    (["--duration", "nan"], {}), (["--duration", "inf"], {}),
    (["--duration", "0"], {}), (["--duration", "-1"], {}),
    (["--min-free-gb", "-1"], {}), (["--duration"], {}),
    ([], {"AV_NIGHTLY_RUN": "1"}),
])
def test_invalid_or_unbounded_nightly_capture_is_refused(args, env):
    with pytest.raises(ValueError):
        sg.capture_budget(args, env)


def test_equals_options_and_explicit_legacy_opt_out():
    assert sg.capture_budget(["--duration=1.5", "--min-free-gb=0"], {}) == (0, 5_445_000)
    assert sg.capture_budget([], {}) == (15 * 2**30, 0)


def test_refusal_happens_before_child_runs(tmp_path):
    marker = tmp_path / "started"
    rc = sg.supervise([sys.executable, "-c", f"open({str(marker)!r},'w').close()"],
                       volume=tmp_path, reserve=100, budget=50, env=os.environ.copy(), free=lambda: 149)
    assert rc == 3 and not marker.exists()


def test_child_failure_is_not_reported_as_success(tmp_path):
    assert sg.supervise([sys.executable, "-c", "raise SystemExit(7)"], volume=tmp_path,
                         reserve=100, budget=10, env=os.environ.copy(), free=lambda: 200, poll_s=.01) == 7


@pytest.mark.parametrize("measurement_error", [False, True])
def test_live_floor_stops_owned_child_and_retains_output(tmp_path, measurement_error):
    output = tmp_path / "partial.h5"
    checks = 0

    def free():
        nonlocal checks
        checks += 1
        if output.exists():
            if measurement_error:
                raise OSError("volume unavailable")
            return 99
        return 200

    code = f"from pathlib import Path; import time; Path({str(output)!r}).write_bytes(b'retain me'); time.sleep(30)"
    assert sg.supervise([sys.executable, "-c", code], volume=tmp_path, reserve=100,
                         budget=10, env=os.environ.copy(), free=free, poll_s=.01) == 3
    assert checks >= 2 and output.read_bytes() == b"retain me"


def test_unreadable_volume_never_launches_child(tmp_path, monkeypatch):
    def unreadable():
        raise OSError("unavailable")
    monkeypatch.setattr(sg.subprocess, "Popen", lambda *a, **k: pytest.fail("child launched"))
    assert sg.supervise(["unused"], volume=tmp_path, reserve=1, budget=1,
                         env={}, free=unreadable) == 3


def smoke(pool, name, *, healthy=True, age=30 * 86400, managed=True):
    path = pool / name
    path.write_bytes(b"smoke")
    timestamp = time.time() - age
    os.utime(path, (timestamp, timestamp))
    if managed:
        path.with_suffix(".preflight.json").write_text(json.dumps(dict(
            schema="nightly_preflight_v1", file=name, healthy=healthy, sha256=sg.digest(path))))
    return path


def test_only_receipted_healthy_unreferenced_smokes_are_disposable(tmp_path):
    pool = tmp_path / "preflight_recordings"
    pool.mkdir()
    safe = smoke(pool, "recording_20260101_000000.h5")
    pinned = smoke(pool, "recording_20260102_000000.h5")
    failed = smoke(pool, "recording_20260103_000000.h5", healthy=False)
    unknown = smoke(pool, "recording_20260104_000000.h5", managed=False)
    modified = smoke(pool, "recording_20260105_000000.h5")
    modified.write_bytes(b"different evidence")
    recent = smoke(pool, "recording_20260106_000000.h5", age=100)
    for name in ("recording_20260201_000000.h5", "recording_20260202_000000.h5",
                 "recording_20260203_000000.h5", "recording_20260204_000000.h5",
                 "recording_20260205_000000.h5", "recording_20260206_000000.h5"):
        smoke(pool, name, age=10)
    refs = {pinned.name}
    preview = sg.prune_preflight(pool, refs)
    assert [x["file"] for x in preview["delete"]] == [safe.name]
    assert safe.exists() and preview["actual_free_delta_bytes"] == 0
    applied = sg.prune_preflight(pool, refs, apply=True)
    assert not safe.exists() and not safe.with_suffix(".preflight.json").exists()
    assert all(p.exists() for p in (pinned, failed, unknown, modified, recent))
    assert applied["delete"] == preview["delete"]


def test_preflight_size_bound_preserves_six_newest_and_active_files(tmp_path):
    for i, name in enumerate(("recording_20260301_000000.h5", "recording_20260302_000000.h5",
                             "recording_20260303_000000.h5", "recording_20260304_000000.h5",
                             "recording_20260305_000000.h5", "recording_20260306_000000.h5",
                             "recording_20260307_000000.h5", "recording_20260308_000000.h5",
                             "recording_20260309_000000.h5")):
        smoke(tmp_path, name, age=86400 + i)
    result = sg.prune_preflight(tmp_path, set(), max_bytes=1)
    assert len(result["delete"]) == 3 and len(result["keep"]) == 6
    assert not result["bound_met"]  # Protected files may prevent the bound.


def test_marking_never_adopts_legacy_or_symlinked_recordings(tmp_path):
    old = smoke(tmp_path, "recording_20260401_000000.h5", managed=False)
    new = smoke(tmp_path, "recording_20260402_000000.h5", age=0, managed=False)
    link = tmp_path / "recording_20260403_000000.h5"
    link.symlink_to(new)
    log = tmp_path / "launch.log"
    log.write_text("completed")
    marked = sg.mark_preflight(tmp_path, time.time() - 10, 200, 0, log)
    assert marked == [new.name]
    assert not old.with_suffix(".preflight.json").exists()
    assert not link.with_suffix(".preflight.json").exists()


def test_failed_launcher_cannot_mark_a_healthy_disposable_smoke(tmp_path):
    path = smoke(tmp_path, "recording_20260404_000000.h5", age=0, managed=False)
    log = tmp_path / "launch.log"
    log.write_text("completed")
    sg.mark_preflight(tmp_path, time.time() - 10, 200, 3, log)
    assert json.loads(path.with_suffix(".preflight.json").read_text())["healthy"] is False


def test_launcher_cleanup_zero_cannot_hide_a_traceback_from_retention(tmp_path):
    path = smoke(tmp_path, "recording_20260405_000000.h5", age=0, managed=False)
    log = tmp_path / "launch.log"
    log.write_text("Traceback (most recent call last):\nerror\ncleanup exit 0")
    sg.mark_preflight(tmp_path, time.time() - 10, 200, 0, log)
    assert json.loads(path.with_suffix(".preflight.json").read_text())["healthy"] is False


def test_arbitrary_or_symlinked_pools_cannot_be_managed(tmp_path):
    with pytest.raises(ValueError):
        sg.preflight_pool(tmp_path / "training_recordings")
    (tmp_path / "preflight_recordings").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        sg.preflight_pool(tmp_path / "preflight_recordings")


def test_missing_external_destination_is_not_measured_on_internal_parent(tmp_path):
    destination = tmp_path / "external"
    destination.symlink_to(tmp_path / "missing-ssd", target_is_directory=True)
    with pytest.raises(ValueError, match="unavailable symlink"):
        sg.existing_volume(destination / "recordings")


def test_unmounted_explicit_external_destination_is_refused(monkeypatch):
    monkeypatch.setattr(Path, "is_mount", lambda self: False)
    with pytest.raises(OSError, match="not mounted"):
        sg.existing_volume(Path('/Volumes/AV_Test_SSD/recordings'))


def test_external_mount_is_rechecked_during_capture(monkeypatch):
    monkeypatch.setattr(Path, "resolve", lambda self, **kwargs: self)
    mounted = iter([True, False])
    monkeypatch.setattr(Path, "is_mount", lambda self: next(mounted))
    monkeypatch.setattr(sg.shutil, "disk_usage", lambda path: type('Usage', (), {'free': 100})())
    path = Path('/Volumes/AV_Test_SSD/recordings')
    assert sg.destination_free(path) == 100
    with pytest.raises(OSError, match="not mounted"):
        sg.destination_free(path)


def test_reference_scan_covers_other_worktrees_and_durable_reports(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name / "docs").mkdir(parents=True)
        (tmp_path / name / "data/reports").mkdir(parents=True)
    (tmp_path / "a/docs/pin.md").write_text("recording_20260501_000000.h5")
    (tmp_path / "b/data/reports/evidence.json").write_text('{"file":"recording_20260502_000000.h5"}')
    monkeypatch.setattr(sg.subprocess, "check_output", lambda *a, **k:
                        f"worktree {tmp_path/'a'}\n\nworktree {tmp_path/'b'}\n")
    assert {"recording_20260501_000000.h5", "recording_20260502_000000.h5"} <= sg.protected_names(tmp_path)


def test_launcher_help_does_not_start_simulator():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["bash", str(root / "start_av_stack.sh"), "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "Preserve N GiB" in result.stdout
