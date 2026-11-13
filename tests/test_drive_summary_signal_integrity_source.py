"""SignalIntegrity's rate-limiter saturation reads the ACTIVE writer's limiter (T-METRIC-SI-RATE-LIMIT-BYPASSED-PIPELINE, 2026-11-13).

The legacy source, trajectory/diag_ref_x_rate_limit_active, is the trajectory layer's rate limiter on the PERCEPTION reference point — a
quantity no LMPC or Stanley command passes through (control/pp_pipeline_bypass_active 1 on ~98 % of frames). On the 2026-11-12 lane-change
gate the CV detector pairs the middle lane's dashed dividers wrongly, that limiter saturated on 47 % of the run and the deduction read −20 on
every lane-change run (the only runs with approach frames on a straight highway) while control/mpc_rate_limiter_active read 0 %. Goldens:
0.0 % saturation on their approach frames under either source — identity."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from drive_summary_core import resolve_rate_limit_saturation_flag  # noqa: E402
from tools.debug_visualizer.backend import scoring_frames as sf  # noqa: E402

N = 200
REF_X = np.ones(N)                                   # the perception-reference limiter saturated on every frame (the middle-lane CV symptom)
BYPASS = np.r_[np.zeros(40), np.ones(160)]           # PP owned the launch, the LMPC the rest
REGIME = np.r_[np.zeros(40), np.ones(140), np.full(20, -1.0)]   # … with a Stanley window at the end
MPC_RL = np.zeros(N); MPC_RL[100:110] = 1.0         # the LMPC's own limiter saturated on 10 frames


def test_active_writer_reads_pp_flag_on_pp_frames_and_mpc_flag_on_lmpc_frames():
    flag, src = resolve_rate_limit_saturation_flag(REF_X, BYPASS, REGIME, MPC_RL, N, mode="active_writer")
    assert src == "active_writer"
    assert flag[:40].tolist() == [1.0] * 40                      # PP-owned frames: the trajectory limiter IS in the command path
    assert flag[40:100].sum() == 0 and flag[100:110].sum() == 10 and flag[110:180].sum() == 0   # LMPC frames: its own limiter
    assert flag[180:].sum() == 0                                 # Stanley frames: no saturation flag (report-only)


def test_legacy_mode_is_the_trajectory_flag_everywhere():
    flag, src = resolve_rate_limit_saturation_flag(REF_X, BYPASS, REGIME, MPC_RL, N, mode="trajectory_ref_x")
    assert src == "trajectory_ref_x" and np.array_equal(flag, REF_X)


def test_recording_without_a_bypass_field_keeps_the_legacy_flag():
    """Every recording before the bypass field existed: the PP pipeline owned every frame."""
    flag, src = resolve_rate_limit_saturation_flag(REF_X, None, REGIME, MPC_RL, N, mode="active_writer")
    assert src.startswith("trajectory_ref_x") and np.array_equal(flag, REF_X)


def test_absent_flags_resolve_to_none():
    flag, src = resolve_rate_limit_saturation_flag(None, BYPASS, REGIME, None, N, mode="active_writer")
    assert flag is None and src == "absent"


def test_scoring_frames_resolver_matches_the_scorer_on_a_synthetic_file(tmp_path: Path):
    p = tmp_path / "si.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("trajectory/diag_ref_x_rate_limit_active", data=REF_X); f.create_dataset("control/pp_pipeline_bypass_active", data=BYPASS)
        f.create_dataset("control/regime", data=REGIME); f.create_dataset("control/mpc_rate_limiter_active", data=MPC_RL)
        f.create_dataset("control/lateral_error", data=np.zeros(N)); f.create_dataset("vehicle/unity_time", data=np.arange(N) * 0.05)
    with h5py.File(p, "r") as f:
        flag, src = sf.rate_limit_saturation_flag(f, N)
        ref, _ = resolve_rate_limit_saturation_flag(REF_X, BYPASS, REGIME, MPC_RL, N)
        assert src == "active_writer" and np.array_equal(flag, ref)
        res = sf.resolve(f, N)
        assert res["switches"]["signal_integrity_rate_limit_source"] == "active_writer" and np.array_equal(res["rate_limit_flag"], ref)
        assert sf.labels(res)["rate_limit_saturation"] == {"source": "active_writer", "frames_saturated": 50}


GATE_RUN = REPO / "data" / "recordings" / "recording_20261112_183139.h5"


@pytest.mark.skipif(not GATE_RUN.exists(), reason="the 2026-11-12 lane-change gate recording is not on this machine")
def test_the_gate_recording_loses_its_phantom_deduction():
    """The awake ON run of the 11-12 gate: SignalIntegrity 80 (−20) under the legacy source, 100 under the active writer's; the legacy rate
    stays reported beside it so the perception symptom is still visible."""
    from drive_summary_core import analyze_recording_summary
    s = analyze_recording_summary(GATE_RUN)
    assert float(s["layer_scores"]["SignalIntegrity"]) == 100.0, s["layer_scores"]
    ded = next(d for d in s["layer_score_breakdown"]["SignalIntegrity"]["deductions"] if d["name"].startswith("Rate Limit"))
    assert ded["value"] == 0.0 and ded["source"] == "active_writer" and ded["legacy_ref_x_rate_pct"] > 30.0, ded
