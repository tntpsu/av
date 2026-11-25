"""T-RECORDINGS-POOL-NO-SIZE-BOUND (2026-11-25): what a run may write is decided where recordings are created.

Retention runs once a night; the 105 GB that took the disk to 97 % arrived in two daytime sessions of full-rate runs launched in loops. So the
launcher refuses to start below a free-space floor, and takes the camera stride as an option the batch tool passes by default. The launcher is run
for real here: the guard sits before the bridge, the venv and Unity, so a floor no disk can meet exits at the guard.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "start_av_stack.sh"
IMPOSSIBLE_GB = "999999999"

# tools/analyze.py shadows the tools/analyze/ directory as a package, so the batch tool is loaded by path.
_spec = importlib.util.spec_from_file_location("run_ab_batch", REPO / "tools" / "analyze" / "run_ab_batch.py")
ab = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ab  # its dataclasses resolve their module through sys.modules
_spec.loader.exec_module(ab)


def _launch(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if k not in ("AV_RECORD_CAMERA_STRIDE", "AV_MIN_FREE_GB")}
    return subprocess.run(["bash", str(LAUNCHER), *args], capture_output=True, text=True, timeout=30, env={**base, **(env or {})})


class TestFreeSpaceGuard:
    def test_a_launch_below_the_floor_is_refused_before_anything_starts(self):
        run = _launch("--min-free-gb", IMPOSSIBLE_GB, "--track-yaml", "tracks/s_loop.yml", "--duration", "1")
        assert run.returncode == 3
        assert "Refusing to launch" in run.stdout and "--min-free-gb 0" in run.stdout
        assert "AV Stack Startup Script" not in run.stdout

    def test_the_floor_can_come_from_the_environment(self):
        assert _launch("--duration", "1", env={"AV_MIN_FREE_GB": IMPOSSIBLE_GB}).returncode == 3

    def test_the_volume_is_the_one_the_run_records_to(self, tmp_path):
        run = _launch("--min-free-gb", IMPOSSIBLE_GB, "--recording_dir", str(tmp_path / "not_yet" / "made"))
        assert run.returncode == 3 and str(tmp_path) in run.stdout

    def test_a_floor_that_is_not_a_number_is_an_error_not_a_pass(self):
        run = _launch("--min-free-gb", "lots")
        assert run.returncode == 1 and "--min-free-gb expects" in run.stdout

    def test_the_default_floor_is_15_gb_and_the_guard_precedes_the_bridge(self):
        text = LAUNCHER.read_text()
        assert 'MIN_FREE_GB="${AV_MIN_FREE_GB:-15}"' in text
        guard, banner, stack = (text.index(mark) for mark in ("Refusing to launch", "║          AV Stack Startup Script", 'python "$SCRIPT_DIR/av_stack/orchestrator.py"'))
        assert guard < banner < stack


class TestCameraStride:
    def test_the_option_sets_the_recorders_stride(self):
        run = _launch("--camera-stride", "22", "--min-free-gb", IMPOSSIBLE_GB)
        assert "1 camera image in 22 recorded" in run.stdout
        assert re.search(r'export AV_RECORD_CAMERA_STRIDE="\$CAMERA_STRIDE"', LAUNCHER.read_text())

    def test_a_single_run_stays_full_rate_and_the_environment_still_works(self):
        assert "camera image in" not in _launch("--min-free-gb", IMPOSSIBLE_GB).stdout
        assert "1 camera image in 7 recorded" in _launch("--min-free-gb", IMPOSSIBLE_GB, env={"AV_RECORD_CAMERA_STRIDE": "7"}).stdout

    def test_a_stride_that_is_not_a_positive_integer_is_refused(self):
        for bad in ("0", "fast", "-3"):
            run = _launch("--camera-stride", bad, "--min-free-gb", IMPOSSIBLE_GB)
            assert run.returncode == 1 and "--camera-stride expects" in run.stdout, bad

    def test_the_ab_batch_strides_by_default_and_full_rate_is_one_flag_away(self):
        assert ab._camera_stride(None, {}) == ab.BATCH_CAMERA_STRIDE == 22
        assert ab._camera_stride(None, {"AV_RECORD_CAMERA_STRIDE": "1"}) == 1
        assert ab._camera_stride(1, {"AV_RECORD_CAMERA_STRIDE": "22"}) == 1
        assert ab._camera_stride(0, {}) == 1
        cmd = ab._launch_cmd("tracks/s_loop.yml", 40, camera_stride=ab._camera_stride(None, {}))
        assert cmd[cmd.index("--camera-stride") + 1] == "22"

    def test_the_gate_runner_stays_full_rate_because_its_triage_replays_camera_frames(self):
        gate = (REPO / "tools/analyze/run_gate_and_triage.py").read_text()
        assert "counterfactual_layer_swap.py" in gate
        assert "--camera-stride" not in gate and "AV_RECORD_CAMERA_STRIDE" not in gate
