"""Recorder: the two LMPC-writer fields land in the HDF5 file (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).

`control/mpc_preview_ld_m` (the ONE lookahead-cost Ld both writers used) and `control/interframe_steering_sent` (the inter-frame
writer's last command this cycle, NaN when it did not fire) follow the six-location pattern; a dropped resize-list entry would
zero-fill the siblings (feedback_recorder_six_location_resize_list), so both are round-tripped here."""
from __future__ import annotations

import math
from pathlib import Path

import h5py

from data.formats.data_format import ControlCommand, RecordingFrame
from data.recorder import DataRecorder


def test_two_writer_fields_round_trip(tmp_path: Path) -> None:
    rec = DataRecorder(str(tmp_path), recording_name="two_writer_fields")
    for i, (ld, sent) in enumerate(((6.0, -0.133), (6.0, float("nan")), (0.0, -0.10))):
        cc = ControlCommand(timestamp=float(i), steering=-0.1, throttle=0.0, brake=0.0,
                            mpc_preview_ld_m=ld, interframe_steering_sent=sent, mpc_q_lat_effective=1.9)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        ld = f["control/mpc_preview_ld_m"][:]
        sent = f["control/interframe_steering_sent"][:]
        q = f["control/mpc_q_lat_effective"][:]
    assert ld.tolist() == [6.0, 6.0, 0.0]
    assert abs(sent[0] + 0.133) < 1e-6 and math.isnan(float(sent[1])) and abs(sent[2] + 0.10) < 1e-6
    assert all(abs(x - 1.9) < 1e-6 for x in q.tolist())   # the sibling written in the same resize block is intact (float32)


def test_command_chain_and_road_heading_fields_round_trip(tmp_path: Path) -> None:
    """2026-11-10 (items 1–2): control/mpc_steering_normalized, control/mpc_command_scale and vehicle/road_heading_centered_tangent."""
    from data.formats.data_format import VehicleState
    import numpy as np
    rec = DataRecorder(str(tmp_path), recording_name="chain_fields")
    for i, (qp, scale, cen, course, slip) in enumerate(((-0.162, 0.7, 0, float('nan'), float('nan')), (-0.104, 1.0, 1, -0.002, 0.389))):
        cc = ControlCommand(timestamp=float(i), steering=-0.1, throttle=0.0, brake=0.0, mpc_steering_normalized=qp, mpc_command_scale=scale)
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3),
                          angular_velocity=np.zeros(3), speed=8.8, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0,
                          road_heading_centered_tangent=cen, course_delta_deg=course, body_slip_deg=slip, path_curvature_horizontal_projection=cen)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        assert [round(float(x), 3) for x in f["control/mpc_steering_normalized"][:]] == [-0.162, -0.104]
        assert [round(float(x), 1) for x in f["control/mpc_command_scale"][:]] == [0.7, 1.0]
        assert f["vehicle/road_heading_centered_tangent"][:].tolist() == [0, 1]
        assert f["vehicle/path_curvature_horizontal_projection"][:].tolist() == [0, 1]   # 2026-11-13 GT curvature arm
        # course / body slip (T-GT-HEADING-IS-BODY-NOT-COURSE, 2026-11-10): NaN = pre-rebuild player
        cd = f["vehicle/course_delta_deg"][:]; bs = f["vehicle/body_slip_deg"][:]
        assert np.isnan(cd[0]) and np.isnan(bs[0])
        assert round(float(cd[1]), 3) == -0.002 and round(float(bs[1]), 3) == 0.389


def test_defaults_mean_no_inter_frame_send_and_cost_off() -> None:
    cc = ControlCommand(timestamp=0.0, steering=0.0, throttle=0.0, brake=0.0)
    assert cc.mpc_preview_ld_m == 0.0 and math.isnan(cc.interframe_steering_sent)


def test_lane_model_fields_round_trip(tmp_path: Path) -> None:
    """T-CAP-MULTILANE-HIGHWAY Phase 1–2 (2026-11-11): ground_truth/lane_count, lane_width_m, vehicle/radar_fwd_target_lane_index,
    control/target_lane_index, lane_reference_source, lane_reference_cross_track_m."""
    from data.formats.data_format import VehicleState
    import numpy as np
    rec = DataRecorder(str(tmp_path), recording_name="lane_fields")
    for i, (tgt, src, ct, lc, lw, lead) in enumerate(((-1, '', float('nan'), 0, 0.0, -1), (1, 'lane_model', -0.06, 2, 3.6, 0))):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, target_lane_index=tgt, lane_reference_source=src, lane_reference_cross_track_m=ct)
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3),
                          angular_velocity=np.zeros(3), speed=8.8, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0,
                          ground_truth_lane_count=lc, ground_truth_lane_width_m=lw, radar_fwd_target_lane_index=lead,
                          ground_truth_selected_lane_index=1, ground_truth_ego_lane_index=1,
                          ground_truth_left_lane_line_x=-1.8, ground_truth_right_lane_line_x=1.8)   # the recorder's GT branch needs non-zero lines
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        assert f["control/target_lane_index"][:].tolist() == [-1, 1]
        assert [x.decode() if isinstance(x, bytes) else str(x) for x in f["control/lane_reference_source"][:]] == ['', 'lane_model']
        ct = f["control/lane_reference_cross_track_m"][:]
        assert np.isnan(ct[0]) and round(float(ct[1]), 3) == -0.06
        assert f["ground_truth/lane_count"][:].tolist() == [0, 2]
        assert [round(float(x), 2) for x in f["ground_truth/lane_width_m"][:]] == [0.0, 3.6]
        assert f["vehicle/radar_fwd_target_lane_index"][:].tolist() == [-1, 0]


def test_regime_blend_partner_fields_round_trip(tmp_path: Path) -> None:
    """T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE (2026-11-11): control/regime_blend_partner_cmd, regime_blend_partner_source,
    regime_blend_incoming_cmd."""
    import numpy as np
    rec = DataRecorder(str(tmp_path), recording_name="blend_fields")
    for i, (p, src, inc) in enumerate(((float('nan'), '', float('nan')), (-0.06, 'stanley_law', 0.12), (0.70, 'pp_pipeline', -0.01))):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, regime_blend_partner_cmd=p, regime_blend_partner_source=src, regime_blend_incoming_cmd=inc)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        pc = f["control/regime_blend_partner_cmd"][:]; ic = f["control/regime_blend_incoming_cmd"][:]
        assert np.isnan(pc[0]) and [round(float(x), 2) for x in pc[1:]] == [-0.06, 0.70]
        assert np.isnan(ic[0]) and [round(float(x), 2) for x in ic[1:]] == [0.12, -0.01]
        assert [x.decode() if isinstance(x, bytes) else str(x) for x in f["control/regime_blend_partner_source"][:]] == ['', 'stanley_law', 'pp_pipeline']


def test_regime_preview_fields_round_trip(tmp_path: Path) -> None:
    """T-REGIME-PREVIEW-HANDOFF-TOO-EARLY (2026-11-11): control/regime_preview_curvature_abs, regime_preview_distance_m."""
    import numpy as np
    rec = DataRecorder(str(tmp_path), recording_name="preview_fields")
    for i, (k, d) in enumerate(((None, None), (0.0, 19.2), (0.0167, 15.4))):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, regime_preview_curvature_abs=k, regime_preview_distance_m=d)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        k = f["control/regime_preview_curvature_abs"][:]; d = f["control/regime_preview_distance_m"][:]
        assert np.isnan(k[0]) and np.isnan(d[0])
        assert [round(float(x), 4) for x in k[1:]] == [0.0, 0.0167] and [round(float(x), 1) for x in d[1:]] == [19.2, 15.4]


def test_heading_state_fields_round_trip(tmp_path: Path) -> None:
    """T-LMPC-HEADING-SLIP-MEMORY-AT-ARC-EXIT (2026-11-11): control/mpc_heading_slip_steady_rad, mpc_heading_slip_lp_rad, mpc_heading_state_rad."""
    import numpy as np
    rec = DataRecorder(str(tmp_path), recording_name="heading_fields")
    for i, (st, lp, hs) in enumerate(((float('nan'), float('nan'), float('nan')), (0.0712, -0.004, 0.0392))):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, mpc_heading_slip_steady_rad=st, mpc_heading_slip_lp_rad=lp, mpc_heading_state_rad=hs)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        for k, want in (("mpc_heading_slip_steady_rad", 0.0712), ("mpc_heading_slip_lp_rad", -0.004), ("mpc_heading_state_rad", 0.0392)):
            arr = f[f"control/{k}"][:]
            assert np.isnan(arr[0]) and round(float(arr[1]), 4) == want


def test_heading_lead_kappa_bar_round_trip(tmp_path: Path) -> None:
    """Stage 1c (2026-11-13 evening): control/mpc_heading_lead_kappa_bar — the mean path κ over the next v·T the course lead's reference rate used."""
    rec = DataRecorder(str(tmp_path), recording_name="heading_lead_kappa_bar")
    for i, kb in enumerate((0.0, 0.00463, float("nan"))):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, mpc_heading_lead_kappa_bar=kb, mpc_heading_lead_T_s=0.40)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        kb = f["control/mpc_heading_lead_kappa_bar"][:]; T = f["control/mpc_heading_lead_T_s"][:]
    assert kb[0] == 0.0 and abs(kb[1] - 0.00463) < 1e-6 and math.isnan(float(kb[2])) and all(abs(x - 0.40) < 1e-6 for x in T.tolist())


def test_map_odometer_fields_round_trip(tmp_path: Path) -> None:
    """T-MAP-ODOMETER-LEADS-GT (2026-11-13): control/track_odometer_raw_m (the legacy car-path-length station) and map_odometer_correction_m (raw − corrected)."""
    rec = DataRecorder(str(tmp_path), recording_name="map_odometer_fields")
    for i, (raw, corr) in enumerate(((3.0, 0.0), (165.4, 0.7), (560.2, 5.6))):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, velocity_profile_station_m=raw - corr, track_odometer_raw_m=raw, map_odometer_correction_m=corr)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        raw = f["control/track_odometer_raw_m"][:]; corr = f["control/map_odometer_correction_m"][:]; st = f["control/velocity_profile_station_m"][:]
    assert [round(float(x), 1) for x in raw] == [3.0, 165.4, 560.2] and [round(float(x), 1) for x in corr] == [0.0, 0.7, 5.6]
    assert all(abs(float(a) - float(b) + float(c)) < 1e-3 for a, b, c in zip(st, raw, corr))     # station = raw − correction


def test_lane_traffic_table_fields_round_trip(tmp_path: Path) -> None:
    """Phase 4 (2026-11-14): vehicle/lane_traffic_{leader,follower}_{gap_m,speed_mps} — the GT per-lane traffic table, (n, 4) rows, -1 = none."""
    import numpy as np
    from data.formats.data_format import VehicleState
    rec = DataRecorder(str(tmp_path), recording_name="lane_traffic_table")
    rows = [([-1, 54.4, 24.4, -1], [-1, 10, 10, -1], [-1, 16.4, -1, -1], [-1, 15, -1, -1]), (None, None, None, None)]
    for i, (lg, ls, fg, fs) in enumerate(rows):
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3), angular_velocity=np.zeros(3),
                          speed=15.0, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0, gt_lane_leader_gap_m=np.array(lg, dtype=np.float32) if lg else None,
                          gt_lane_leader_speed_mps=np.array(ls, dtype=np.float32) if ls else None, gt_lane_follower_gap_m=np.array(fg, dtype=np.float32) if fg else None,
                          gt_lane_follower_speed_mps=np.array(fs, dtype=np.float32) if fs else None)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        lg = f["vehicle/lane_traffic_leader_gap_m"][:]; fg = f["vehicle/lane_traffic_follower_gap_m"][:]; fs = f["vehicle/lane_traffic_follower_speed_mps"][:]
    assert lg.shape == (2, 4) and abs(lg[0, 1] - 54.4) < 1e-3 and lg[0, 0] == -1 and (lg[1] == -1).all()
    assert abs(fg[0, 1] - 16.4) < 1e-3 and fs[0, 1] == 15 and (fg[1] == -1).all()


def test_lane_change_abort_reachable_set_fields_round_trip(tmp_path: Path) -> None:
    """T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14): control/lane_change_abort_clearance_m and _turnaround_m (the reachable set at an unsafe changing frame)."""
    rec = DataRecorder(str(tmp_path), recording_name="abort_reachable_fields")
    for i in range(5):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0,
                            lane_change_abort_clearance_m=(0.48 if i == 2 else float("nan")), lane_change_abort_turnaround_m=(3.16 if i == 2 else float("nan")))
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        c = f["control/lane_change_abort_clearance_m"][:]; y = f["control/lane_change_abort_turnaround_m"][:]
    assert len(c) == 5 and c[0] != c[0] and abs(float(c[2]) - 0.48) < 1e-6 and abs(float(y[2]) - 3.16) < 1e-5


def test_traffic_actor_reaction_fields_round_trip(tmp_path: Path) -> None:
    """T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): vehicle/traffic_actor_* — per-actor reaction state, (n, 4) rows padded with -1."""
    import numpy as np
    from data.formats.data_format import VehicleState
    rec = DataRecorder(str(tmp_path), recording_name="traffic_actor_fields")
    rows = [dict(traffic_actor_reaction=[0, 1, -1, -1], traffic_actor_speed_mps=[10, 17.5, -1, -1], traffic_actor_desired_speed_mps=[10, 25, -1, -1],
                 traffic_actor_idm_accel_mps2=[0, -0.4, -1, -1], traffic_actor_leader_gap_m=[-1, 31.2, -1, -1], traffic_actor_leader_kind=[0, 2, -1, -1]), {}]
    for i, r in enumerate(rows):
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3), angular_velocity=np.zeros(3),
                          speed=15.0, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0, **{k: np.array(v, dtype=np.float32) for k, v in r.items()})
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        r_ = f["vehicle/traffic_actor_reaction"][:]; g = f["vehicle/traffic_actor_leader_gap_m"][:]; v0 = f["vehicle/traffic_actor_desired_speed_mps"][:]
        k = f["vehicle/traffic_actor_leader_kind"][:]; a = f["vehicle/traffic_actor_idm_accel_mps2"][:]
    assert r_.shape == (2, 4) and r_[0, 1] == 1 and abs(g[0, 1] - 31.2) < 1e-3 and v0[0, 1] == 25 and k[0, 1] == 2 and abs(a[0, 1] + 0.4) < 1e-6
    assert (g[1] == -1).all()


def test_gt_station_fields_round_trip(tmp_path: Path) -> None:
    """T-TRAFFIC-STATION-QUANTISED-1M (2026-11-16): the two station arms, the ego station, the per-actor stations and the typed-visuals arm. A frame
    from a pre-rebuild player (no keys) reads arm 0, station NaN, actors −1 — never a stale copy of the previous frame."""
    import numpy as np
    from data.formats.data_format import VehicleState
    rec = DataRecorder(str(tmp_path), recording_name="gt_station_fields")
    rows = [dict(gt_station_projection_traffic=1, gt_station_projection_ego=0, gt_station_m=412.37, traffic_vehicle_typed_visuals=1,
                 traffic_actor_station_m=np.array([455.12, 380.6, -1, -1], dtype=np.float32)), {}]
    for i, r in enumerate(rows):
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3), angular_velocity=np.zeros(3),
                          speed=15.0, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0, **r)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        tr = f["vehicle/gt_station_projection_traffic"][:]; eg = f["vehicle/gt_station_projection_ego"][:]; s = f["vehicle/gt_station_m"][:]
        a = f["vehicle/traffic_actor_station_m"][:]; tv = f["vehicle/traffic_vehicle_typed_visuals"][:]
    assert list(tr) == [1, 0] and list(eg) == [0, 0] and list(tv) == [1, 0]
    assert abs(float(s[0]) - 412.37) < 1e-3 and s[1] != s[1]
    assert a.shape == (2, 4) and abs(a[0, 0] - 455.12) < 1e-3 and (a[1] == -1).all()


def test_spawn_fields_round_trip(tmp_path: Path) -> None:
    """T-UNITY-SPAWN-ON-ARC (2026-11-22): the spawn arm and the chassis collision impulse. A frame from a pre-rebuild player (no keys) reads arm 0 and
    impulse NaN — the lint tells "no collision" (0.0) from "not reported" by that NaN."""
    import numpy as np
    from data.formats.data_format import VehicleState
    rec = DataRecorder(str(tmp_path), recording_name="spawn_fields")
    rows = [dict(spawn_at_ride_height=1, chassis_collision_impulse_max_ns=0.0), dict(spawn_at_ride_height=0, chassis_collision_impulse_max_ns=16322.87), {}]
    for i, r in enumerate(rows):
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3), angular_velocity=np.zeros(3),
                          speed=15.0, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0, **r)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        arm = f["vehicle/spawn_at_ride_height"][:]; j = f["vehicle/chassis_collision_impulse_max_ns"][:]
    assert list(arm) == [1, 0, 0]
    assert j[0] == 0.0 and abs(float(j[1]) - 16322.87) < 1e-2 and j[2] != j[2]


def test_rolling_start_arm_round_trip(tmp_path: Path) -> None:
    """T-CAP-ROLLING-START (2026-11-25): the speed the player's rolling start applied. A frame from a pre-rebuild player (no key) reads 0 — a standing
    start — and the two fields written after it in the resize list keep their length."""
    import numpy as np
    from data.formats.data_format import VehicleState
    rec = DataRecorder(str(tmp_path), recording_name="rolling_start_arm")
    rows = [dict(ego_initial_speed_mps=12.0, course_delta_deg=0.4, body_slip_deg=-0.1), dict(ego_initial_speed_mps=0.0), {}]
    for i, r in enumerate(rows):
        vs = VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3), angular_velocity=np.zeros(3),
                          speed=12.0, steering_angle=0.0, motor_torque=0.0, brake_torque=0.0, **r)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=vs))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        arm = f["vehicle/ego_initial_speed_mps"][:]; course = f["vehicle/course_delta_deg"][:]; slip = f["vehicle/body_slip_deg"][:]
    assert list(arm) == [12.0, 0.0, 0.0]
    assert len(course) == len(slip) == 3 and abs(float(course[0]) - 0.4) < 1e-6 and abs(float(slip[0]) + 0.1) < 1e-6 and course[1] != course[1]


def test_lane_change_in_time_prediction_field_round_trip(tmp_path: Path) -> None:
    """T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): control/lane_change_in_lane_predicted_s — the in-time guard's prediction on the frame it was evaluated."""
    rec = DataRecorder(str(tmp_path), recording_name="in_time_prediction_field")
    for i in range(4):
        cc = ControlCommand(timestamp=float(i), steering=0.0, throttle=0.0, brake=0.0, lane_change_in_lane_predicted_s=(5.45 if i == 1 else float("nan")),
                            lane_change_abort_clearance_m=(0.3 if i == 3 else float("nan")))
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        p = f["control/lane_change_in_lane_predicted_s"][:]; c = f["control/lane_change_abort_clearance_m"][:]
    assert len(p) == 4 and p[0] != p[0] and abs(float(p[1]) - 5.45) < 1e-5 and p[2] != p[2] and abs(float(c[3]) - 0.3) < 1e-6   # the sibling is intact

