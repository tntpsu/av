"""MCAP export (tools/analyze/export_mcap.py, T-PHILVIZ-MCAP-EXPORT, 2026-11-03).

`build_channels()` is exercised without the `mcap` package (channel set, per-frame counts, scored clock, derived values equal
the scorer's, decision lanes, diagnostics, image stride, JSON safety). `write_mcap()` round-trip tests skip with a reason when
`mcap` is not installed (`python3 -m pip install mcap`). Run: pytest tests/test_export_mcap.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "analyze"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "debug_visualizer"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import export_mcap as em  # noqa: E402
from backend import scoring_frames as sf  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "tests"))
from test_philviz_invariant_lint import _write_synthetic  # noqa: E402  (clean two-direction synthetic recording)


def _golden(track: str):
    m = json.loads((REPO_ROOT / "tests" / "fixtures" / "golden_recordings.json").read_text())
    rel = m["tracks"].get(track)
    p = REPO_ROOT / rel if rel else None
    return p if p and p.exists() else None


def test_default_field_list_exists_on_a_golden() -> None:
    p = _golden("hill_highway")
    if p is None:
        pytest.skip("hill_highway golden not on disk")
    since_1017 = {"vehicle/max_steer_angle_deg_at_speed", "control/speed_owner_binding", "trajectory/reference_point_curvature", "control/profile_posted_limit_mps",
                  "vehicle/throttle_effective", "vehicle/speed_clamp_active", "vehicle/speed_clamp_cut_mps", "vehicle/tyre_substeps",
                  "trajectory/reference_point_curvature_preview", "control/reference_lookahead_owner_commit_phase_progress",
                  "control/mpc_fallback_active", "vehicle/longitudinal_acceleration", "trajectory/target_speed", "trajectory/reference_x",
                  "trajectory/lookahead_distance", "perception/confidence", "perception/lanes_detected", "perception/stale",
                  "control/acc_accel_cmd_raw", "ground_truth/selected_lane_index", "ground_truth/ego_lane_index",
                  "vehicle/acc_lead_speed_estimate_mps", "vehicle/lead_collision_detected",
                  "vehicle/brake_accel_applied_mps2",                       # recorded since 2026-11-04 (deceleration-request brake)
                  "control/longitudinal_accel_tracking_measured_mps2",      # recorded since 2026-11-04 (inner-loop measurement)
                  "control/longitudinal_speed_loop_accel_mps2"}             # recorded since 2026-11-07 (outer speed loop)
    with h5py.File(p, "r") as f:
        missing = [x for x in em.DEFAULT_FIELDS if x not in f and x not in since_1017]
        assert not missing, f"allow-listed fields absent from the golden: {missing}"
        fields = em.list_fields(f)
        assert len(fields) >= 40 and all(x in em.DEFAULT_FIELDS for x in fields)
        assert len(em.list_fields(f, all_fields=True)) > 400


def test_channels_on_a_golden_match_the_scorer() -> None:
    p = _golden("hill_highway")
    if p is None:
        pytest.skip("hill_highway golden not on disk")
    with h5py.File(p, "r") as f:
        b = em.build_channels(f, images=False, diagnostics=True, recording_path=p)
        res = sf.resolve(f)
    n = b["meta"]["n_frames"]
    for topic in ("/vehicle", "/control", "/ground_truth", "/trajectory", "/decisions", "/derived"):
        assert len(b["channels"][topic]["messages"]) == n, topic
    ts = [m[0] for m in b["channels"]["/vehicle"]["messages"]]
    assert ts == sorted(ts) and len(set(ts)) == n                                  # strictly increasing stamps
    assert ts[-1] - ts[0] == pytest.approx((res["timestamps"][-1] - res["timestamps"][0]) * 1e9, abs=2)
    scored = np.array([m[1]["lateral_error_scored_m"] for m in b["channels"]["/derived"]["messages"]], dtype=float)
    labels = b["channels"]["/derived/labels"]["messages"][0][1]
    assert float(np.sqrt(np.nanmean(scored ** 2))) == pytest.approx(labels["lateral_error"]["scored"]["rmse_m"], rel=1e-3)
    assert labels["lateral_error"]["frame"] == "at_car" and b["meta"]["lateral_error_frame"] == "at_car"
    assert len(b["channels"]["/diagnostics/invariants"]["messages"]) == 44   # one per lint check (pose_clock_physics_step 2026-12-01; standstill_creep 2026-11-30; stale_speed_hold_binding 2026-11-29; rolling_start_speed 2026-11-25; spawn_chassis_impulse 2026-11-22; lookahead_row_vs_camera_model 2026-11-21; standstill_rollback + grade_speed_hold 2026-11-20; target_lane_command_latency 2026-11-18; track_end_reach 2026-11-18; gt_station_quantisation 2026-11-16; perception_lines_vs_gt_lane 2026-11-17, which left this count at 32; traffic_actor_reaction + reference_velocity_vs_target + scenario_config_overlay 2026-11-15; lane_traffic_vs_radar 2026-11-14; map_odometer_vs_gt 2026-11-13 evening; signal_integrity_rate_limit_source 2026-11-13; lane_change_reference_replay + lane_change_decision_contract 2026-11-12; regime_transition_partner + regime_handoff_lead 2026-11-11 PM; (brake_gain_by_speed, accel_tracking_measurement 2026-11-04; speed_hold_authority 2026-11-07; posted_limit_in_target + throttle_band + wheel_slip_band + lane_index_contract 2026-11-08; lmpc_solver_dispatch 2026-11-09; lmpc_writer_reference_gap + lmpc_command_interface + lmpc_heading_source 2026-11-10; lane_reference_identity 2026-11-11) + layer arithmetic
    assert all(m[1]["steering_owner"] in {"lmpc", "lmpc_blend", "stanley", "stanley_low_speed", "pp_fallback"}
               for m in b["channels"]["/decisions"]["messages"])
    assert json.dumps([m[1] for m in b["channels"]["/control"]["messages"][:5]])      # JSON-safe (no NaN/bytes)


def test_image_stride_caps_the_frame_rate() -> None:
    p = _golden("hill_highway")
    if p is None:
        pytest.skip("hill_highway golden not on disk")
    pytest.importorskip("cv2")
    with h5py.File(p, "r") as f:
        b = em.build_channels(f, images=True, diagnostics=False, max_image_hz=1.0)
    span = (b["t_ns"][-1] - b["t_ns"][0]) / 1e9
    n_img = len(b["channels"]["/camera/front"]["messages"])
    assert 0 < n_img <= span * 1.0 + 2
    first = b["channels"]["/camera/front"]["messages"][0][1]
    assert first["format"] == "jpeg" and first["frame_id"] == "camera_front" and len(first["data"]) > 1000


def test_synthetic_recording_exports_every_lane(tmp_path: Path) -> None:
    p = tmp_path / "syn.h5"
    _write_synthetic(p)
    with h5py.File(p, "r") as f:
        b = em.build_channels(f, images=False, diagnostics=False)
    n = b["meta"]["n_frames"]
    assert n == 900 and b["meta"]["clock_bumped"] == 0
    lanes = b["channels"]["/decisions"]["messages"][0][1]
    assert set(lanes) == {"steering_owner", "speed_owner", "radar_gate", "lane_source", "lane_change_state"}
    assert lanes["speed_owner"] == "unrecorded" and lanes["lane_source"] == "unrecorded" and lanes["lane_change_state"] == "unrecorded"
    assert "/camera/front" not in b["channels"]


def test_write_round_trip_needs_mcap(tmp_path: Path) -> None:
    mcap = pytest.importorskip("mcap", reason="python3 -m pip install mcap")
    from mcap.reader import make_reader
    p = tmp_path / "syn.h5"
    _write_synthetic(p)
    out = tmp_path / "syn.mcap"
    info = em.export(p, out, images=False, diagnostics=False)
    assert out.exists() and info["messages"] >= 900 * 3
    with out.open("rb") as fh:
        r = make_reader(fh)
        topics = {c.topic for c in r.get_summary().channels.values()}
        assert {"/vehicle", "/control", "/decisions", "/derived", "/derived/labels"} <= topics
        n_vehicle = sum(1 for _, ch, _ in r.iter_messages(topics=["/vehicle"]))
        assert n_vehicle == 900


# ── Foxglove layout (tools/debug_visualizer/foxglove_layout.json, committed 2026-11-04) ─────────────────────────────
LAYOUT_PATH = REPO_ROOT / "tools" / "debug_visualizer" / "foxglove_layout.json"


def _layout_panel_ids(node, acc: set) -> None:
    if isinstance(node, str):
        acc.add(node)
    elif isinstance(node, dict):
        for k in ("first", "second"):
            if k in node:
                _layout_panel_ids(node[k], acc)


def test_layout_paths_match_exporter() -> None:
    """Every panel in the layout tree exists, and every plotted path names a topic/field the exporter emits."""
    layout = json.loads(LAYOUT_PATH.read_text())
    cfg = layout["configById"]
    ids: set = set()
    _layout_panel_ids(layout["layout"], ids)
    for pid, c in cfg.items():
        for tab in c.get("tabs", []):
            _layout_panel_ids(tab["layout"], ids)
    missing = ids - set(cfg)
    assert not missing, f"layout tree references panels with no config: {sorted(missing)}"
    unused = set(cfg) - ids
    assert not unused, f"configured panels not placed in any tab: {sorted(unused)}"

    paths = []
    for pid, c in cfg.items():
        for p in c.get("paths", []):
            paths.append((pid, p["value"]))
        if "topicPath" in c:
            paths.append((pid, c["topicPath"]))
        if "imageMode" in c:
            paths.append((pid, c["imageMode"]["imageTopic"]))
    assert len(paths) > 30

    p = _golden("hill_highway")
    if p is None:
        pytest.skip("hill_highway golden not on disk")
    with h5py.File(p, "r") as f:
        bundle = em.build_channels(f, images=False, diagnostics=True, recording_path=p)
    channels = bundle["channels"]
    declared = {"/" + x.replace("/", ".", 1) for x in em.DEFAULT_FIELDS}       # fields a recording may lack (ACC on a lateral golden)
    bad = []
    for pid, value in paths:
        topic, _, field = value.partition(".")
        if topic == "/camera/front":                                           # emitted only with images=True (covered above)
            continue
        if topic not in channels:
            if value in declared and topic.lstrip("/") in em.GROUPS:            # group absent from this golden (unity_feedback predates it)
                continue
            bad.append(f"{pid}: topic {topic} not exported"); continue
        if not field:
            continue
        props = channels[topic]["schema"].get("properties")
        if props is None:                                                      # free-form channels (/derived/labels, diagnostics)
            continue
        if field not in props and value not in declared:
            bad.append(f"{pid}: {value} is neither in the golden's channel nor in DEFAULT_FIELDS")
    assert not bad, "\n".join(bad)
