"""Recorder: the Phase 3 lane-change fields land in the HDF5 file (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12).

Ten `control/` fields (decision state, reason, incentive, safety margin, progress, duration, length, station, reference offset, path
curvature), the OSQP status (`control/mpc_solver_status`), the candidate actor's speed (`vehicle/radar_fwd_target_speed_mps`) and the
road's rule (`ground_truth/lane_change_permitted`) all follow the six-location pattern; a dropped resize-list entry would zero-fill the
siblings (feedback_recorder_six_location_resize_list), so every one is round-tripped here, and the snapshot carries the `behavior` block
and the loaded track's lane layout + rule."""
from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np

from data.formats.data_format import ControlCommand, RecordingFrame, VehicleState
from data.recorder import DataRecorder


def _vs(i: int, **kw) -> VehicleState:
    return VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3),
                        angular_velocity=np.zeros(3), speed=12.0, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0,
                        ground_truth_left_lane_line_x=-1.8, ground_truth_right_lane_line_x=1.8, **kw)   # the recorder's GT block needs the lines


def test_lane_change_fields_round_trip(tmp_path: Path) -> None:
    rec = DataRecorder(str(tmp_path), recording_name="lane_change_fields")
    rows = [("keep", "no_incentive", 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0.0, 3.6, 0.0, "solved"),
            ("changing", "committed", 1.61, 4.08, 0.0, 4.60, 46.9, 118.5, 3.6, -0.0012, "solved_inaccurate"),
            ("changing", "changing", 1.5, 3.9, 0.42, 4.60, 46.9, 138.2, 1.73, 0.0031, "solved")]
    for i, (st, rs, inc, mg, pr, du, ln, u, off, k, status) in enumerate(rows):
        cc = ControlCommand(timestamp=float(i), steering=-0.1, throttle=0.0, brake=0.0, lane_change_state=st, lane_change_reason=rs,
                            lane_change_incentive_mps2=inc, lane_change_safety_margin_mps2=mg, lane_change_progress=pr, lane_change_duration_s=du,
                            lane_change_length_m=ln, lane_change_station_m=u, lane_reference_offset_m=off, lane_change_curvature_ref=k,
                            mpc_solver_status=status, target_lane_index=2 if i == 0 else 1, mpc_q_lat_effective=1.9,
                            mpc_heading_slip_kappa_ref=0.0 if i == 0 else -0.0012 * i,
                            mpc_heading_lead_term_rad=0.001 * i, mpc_heading_lead_T_s=0.40)
        vs = _vs(i, radar_fwd_target_speed_mps=10.0 + i, ground_truth_lane_change_permitted=1, ground_truth_lane_count=3, ground_truth_lane_width_m=3.6)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=vs, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        g = lambda k: f[k][:]
        states = [x.decode() if isinstance(x, bytes) else str(x) for x in g("control/lane_change_state")]
        reasons = [x.decode() if isinstance(x, bytes) else str(x) for x in g("control/lane_change_reason")]
        statuses = [x.decode() if isinstance(x, bytes) else str(x) for x in g("control/mpc_solver_status")]
        assert states == ["keep", "changing", "changing"] and reasons == ["no_incentive", "committed", "changing"]
        assert statuses == ["solved", "solved_inaccurate", "solved"]
        assert np.allclose(g("control/lane_change_incentive_mps2"), [0.0, 1.61, 1.5], atol=1e-6)
        mg = g("control/lane_change_safety_margin_mps2"); assert math.isnan(float(mg[0])) and abs(mg[1] - 4.08) < 1e-5
        assert np.allclose(g("control/lane_change_length_m")[1:], [46.9, 46.9], atol=1e-4) and np.allclose(g("control/lane_change_station_m"), [0.0, 118.5, 138.2], atol=1e-4)
        assert np.allclose(g("control/lane_reference_offset_m"), [3.6, 3.6, 1.73], atol=1e-5) and np.allclose(g("control/lane_change_curvature_ref"), [0.0, -0.0012, 0.0031], atol=1e-7)
        assert np.allclose(g("control/lane_change_duration_s")[1:], [4.6, 4.6], atol=1e-5) and np.allclose(g("control/lane_change_progress")[1:], [0.0, 0.42], atol=1e-6)
        assert g("control/target_lane_index").tolist() == [2, 1, 1]
        assert np.allclose(g("vehicle/radar_fwd_target_speed_mps"), [10.0, 11.0, 12.0]) and g("ground_truth/lane_change_permitted").tolist() == [1, 1, 1]
        assert all(abs(x - 1.9) < 1e-6 for x in g("control/mpc_q_lat_effective").tolist())      # a sibling in the same resize block is intact
        assert np.allclose(g("control/mpc_heading_slip_kappa_ref"), [0.0, -0.0012, -0.0024], atol=1e-7)   # 2026-11-13: the κ the slip model used
        assert np.allclose(g("control/mpc_heading_lead_term_rad"), [0.0, 0.001, 0.002], atol=1e-7) and np.allclose(g("control/mpc_heading_lead_T_s"), [0.4, 0.4, 0.4], atol=1e-6)   # 2026-11-13 PM: course_yaw_lead


def test_snapshot_carries_the_behavior_block_and_the_track_rule(tmp_path: Path) -> None:
    rec = DataRecorder(str(tmp_path), recording_name="lane_change_snapshot")
    cfg = {"behavior": {"lane_change": {"enabled": False, "politeness": 0.3, "incentive_threshold_mps2": 0.3}},
           "trajectory": {"mpc": {"mpc_solver_accept_inaccurate": False}, "lane_reference_source": "lane_model"}, "control": {}, "acc": {}}
    rec.write_runtime_config_snapshot(cfg, None, track={"name": "highway_3lane", "lanes": 3, "lane_width_m": 3.6, "ego_lane": 2, "lane_change_permitted": True, "yaml": "highway_3lane.yml"})
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        snap = json.loads(f["meta/runtime_config_json"][0])
    assert snap["behavior"]["lane_change"] == {"enabled": False, "politeness": 0.3, "incentive_threshold_mps2": 0.3}
    assert snap["track"] == {"name": "highway_3lane", "lanes": 3, "lane_width_m": 3.6, "ego_lane": 2, "lane_change_permitted": True, "yaml": "highway_3lane.yml"}
    assert snap["trajectory"]["mpc"]["mpc_solver_accept_inaccurate"] is False
