"""
Data recorder for AV stack.
Records camera frames, vehicle state, control commands, and model outputs.
"""

import os
import h5py
import numpy as np
import json
import time
import threading
import queue
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
import cv2
from data.traffic_actors import ACTOR_FIELDS, actor_array, create_actor_datasets, write_actor_batch

logger = logging.getLogger(__name__)

UNITY_TIME_GAP_WARN_SECONDS = 0.2

from .formats.data_format import (
    CameraFrame, VehicleState, ControlCommand,
    PerceptionOutput, TrajectoryOutput, RecordingFrame
)


class DataRecorder:
    """Records AV stack data to HDF5 format."""
    
    def __init__(self, output_dir: str, recording_name: Optional[str] = None,
                 recording_type: Optional[str] = None, debug_timing: bool = False):
        """
        Initialize data recorder.
        
        Args:
            output_dir: Directory to save recordings
            recording_name: Name for this recording (default: timestamp)
            recording_type: Type of recording ("manual", "ground_truth_follower", 
                          "av_stack", "reprocessed", or None for auto-detect)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if recording_name is None:
            recording_name = f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.recording_name = recording_name
        self.output_file = self.output_dir / f"{recording_name}.h5"
        
        # Auto-detect recording type from name if not provided
        if recording_type is None:
            name_lower = recording_name.lower()
            if "manual" in name_lower or "human" in name_lower:
                recording_type = "manual"
            elif "gt" in name_lower or "ground_truth" in name_lower or "follower" in name_lower or "gt_drive" in name_lower:
                recording_type = "gt_drive"  # Ground truth drive (for creating test recordings)
            elif "replay" in name_lower or "perception_replay" in name_lower:
                recording_type = "perception_replay"  # Perception replay test
            else:
                recording_type = "av_stack"  # Default (normal AV stack operation)
        
        self.recording_type = recording_type
        # Camera stride (2026-10-01): store every Nth front/top-down image, zero
        # placeholders in between (gzip → ~1 KB each) so camera/images stays 1:1 with
        # vehicle frames and every index-based consumer keeps working. The stack still
        # sees every frame — this is storage only. Nightly wrappers export
        # AV_RECORD_CAMERA_STRIDE=22 (≈1 Hz at the real ~21.6 Hz); default 1 = full rate.
        try:
            self.camera_stride = max(1, int(os.environ.get("AV_RECORD_CAMERA_STRIDE", "1") or 1))
        except ValueError:
            self.camera_stride = 1
        self._camera_frames_seen = 0
        self._topdown_frames_seen = 0
        
        # Initialize HDF5 file
        self.h5_file = h5py.File(self.output_file, 'w')
        
        # Create datasets
        self._create_datasets()
        
        # Buffer for frames
        self.frame_buffer: List[RecordingFrame] = []
        self.frame_buffer_lock = threading.Lock()
        self.flush_queue: "queue.Queue[List[RecordingFrame]]" = queue.Queue()
        self.flush_stop_event = threading.Event()
        self.frame_count = 0
        self.native_observations_enabled = False
        self._native_observation_buffer = []
        self._native_observation_count = 0
        self._native_observation_error = None
        self._isolated_writer = None
        self._native_observation_closed = False
        self.last_unity_time: Optional[float] = None
        self.last_unity_frame_count: Optional[int] = None
        self.last_record_wall_time: Optional[float] = None
        self.last_record_frame_id: Optional[int] = None
        self.debug_timing = debug_timing
        self.flush_every = 30
        self.flush_queue_warn_threshold = 5
        self.flush_thread = threading.Thread(
            target=self._flush_worker,
            name="DataRecorderFlushWorker",
            daemon=True,
        )
        self.flush_thread.start()
        
        # Metadata
        # Written once at init via write_runtime_config_snapshot() from orchestrator
        self._runtime_config_written: bool = False

        self.metadata = {
            "recording_start_time": datetime.now().isoformat(),
            "recording_name": recording_name,
            "recording_type": recording_type,
            "recording_provenance": {
                "software_version": "unknown",
                "build_label": "unknown",
                "git_sha_full": "unknown",
                "git_sha_short": "unknown",
                "config_fingerprint_sha256": "unknown",
                "replay_type": "unknown",
                "policy_profile": "unknown",
                "track_id": "unknown",
                "duration_target_s": 0.0,
                "start_t": 0.0,
                "run_command": "",
                "recorded_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "analyze_to_failure_default": True,
                "notes": "",
                "candidate_label": "unknown",
                "camera_stride": self.camera_stride,
            },
        }

    def write_runtime_config_snapshot(
        self, config: dict, config_path: Optional[str] = None, track: Optional[dict] = None
    ) -> None:
        """Persist merged runtime config + resolved MPCParams once per HDF5 file.

        Stored at ``meta/runtime_config_json`` (UTF-8 JSON).  Use this to verify
        which ``mpc_*`` and overlay values were actually active for a recording
        without logging every frame.
        """
        if self._runtime_config_written or self.h5_file is None:
            return
        from dataclasses import fields

        cfg_public = {k: v for k, v in config.items() if not str(k).startswith("_")}
        trajectory_cfg = cfg_public.get("trajectory", {}) or {}
        snap: Dict[str, Any] = {
            "config_overlay_path": (
                str(Path(config_path).resolve()) if config_path else None
            ),
            "trajectory": {
                "target_speed": trajectory_cfg.get("target_speed"),
                "reference_lookahead": trajectory_cfg.get("reference_lookahead"),
                "local_curve_reference_mode": trajectory_cfg.get(
                    "local_curve_reference_mode"
                ),
                "local_curve_reference_target_distance_table": trajectory_cfg.get(
                    "local_curve_reference_target_distance_table"
                ),
                "local_curve_reference_shadow_promote_enabled": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_enabled"
                ),
                "local_curve_reference_shadow_promote_speed_on": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_speed_on"
                ),
                "local_curve_reference_shadow_promote_speed_full": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_speed_full"
                ),
                "local_curve_reference_shadow_promote_curvature_on": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_curvature_on"
                ),
                "local_curve_reference_shadow_promote_curvature_full": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_curvature_full"
                ),
                "local_curve_reference_shadow_promote_raw_delta_on_m": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_raw_delta_on_m"
                ),
                "local_curve_reference_shadow_promote_raw_delta_full_m": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_raw_delta_full_m"
                ),
                "local_curve_reference_shadow_promote_weight_min": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_weight_min"
                ),
                "local_curve_reference_shadow_promote_blend_floor_on": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_blend_floor_on"
                ),
                "local_curve_reference_shadow_promote_blend_floor_full": trajectory_cfg.get(
                    "local_curve_reference_shadow_promote_blend_floor_full"
                ),
                "mpc": dict(trajectory_cfg.get("mpc", {})),
                # T-SPEED-OWNER-CONSOLIDATION P2 (2026-10-18): the two keys that define the speed owner's arm.
                # Without them an A/B of the budget could only be asserted from the recorded profile speed.
                "lateral_accel_budget_g": trajectory_cfg.get("lateral_accel_budget_g"),
                "speed_owner_mode": trajectory_cfg.get("speed_owner_mode", "legacy_chain"),
                # 2026-11-11: the lane-reference arm (lint ARM key; the 11-11 nightly WARNed snapshot_arm_keys on every file without it)
                "lane_reference_source": trajectory_cfg.get("lane_reference_source", "unity_selected"),
                "map_odometer_lane_offset_correction": trajectory_cfg.get("map_odometer_lane_offset_correction", True),   # 2026-11-13 T-MAP-ODOMETER-LEADS-GT (the arm)
                "map_odometer_teleport_bound": trajectory_cfg.get("map_odometer_teleport_bound", "fixed_5m"),   # 2026-11-21 T-ODOMETER-TELEPORT-GUARD-HITCH (the arm)
                "map_odometer_seed_source": trajectory_cfg.get("map_odometer_seed_source", "track_yaml"),   # 2026-11-23 T-START-DISTANCE-ODOMETER-SEED (the arm)
                "perception_confidence_speed_scaling": trajectory_cfg.get("perception_confidence_speed_scaling", "always"),   # 2026-11-15 T-LONG-REFERENCE-VELOCITY-CONFIDENCE-DERATE (the arm)
                "velocity_profiler": {
                    k: v for k, v in (trajectory_cfg.get("velocity_profiler", {}) or {}).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
                "speed_governor": {
                    k: v for k, v in (trajectory_cfg.get("speed_governor", {}) or {}).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
            },
            "perception": {
                # T-PERC-SNAPSHOT-ARM (2026-12-05): record the same resolved
                # defaults the consumers use; an overlay filename is not an arm.
                "lane_assignment": str((cfg_public.get("perception") or {}).get("lane_assignment") or "class_median"),
                "single_line_completion": str((cfg_public.get("perception") or {}).get("single_line_completion") or "legacy"),
                "lane_width_min_m": cfg_public.get("perception", {}).get(
                    "lane_width_min_m"
                ),
                "lane_width_max_m": cfg_public.get("perception", {}).get(
                    "lane_width_max_m"
                ),
                # T-PERC-LANE-WIDTH-ON-GRADE (2026-11-21): which row the lane lines were measured at
                "lookahead_row_source": cfg_public.get("perception", {}).get("lookahead_row_source"),
                "vehicle_ride_height_m": cfg_public.get("perception", {}).get("vehicle_ride_height_m"),
            },
            "safety": {"max_speed": cfg_public.get("safety", {}).get("max_speed"),
                       "car_width": cfg_public.get("safety", {}).get("car_width"),
                       # T-SLOOP-OPEN-TRACK-END (2026-11-18): which rule ends a run at the end of an open track
                       "track_end_stop_mode": cfg_public.get("safety", {}).get("track_end_stop_mode")},
            "control": {
                # T-SNAPSHOT-STANLEY-ARM-KEY (2026-11-03): the regime block defines the lateral arm (Stanley tight-curve
                # routing, κ boundary, speed caps). Without it an A/B on the PROMOTED routing could not assert its arm from
                # the recording — found by backend/invariant_lint.py `snapshot_arm_keys` on every 11-03 recording.
                "regime": {
                    k: v for k, v in (cfg_public.get("control", {}).get("regime", {}) or {}).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
                "lateral": {
                    k: v for k, v in (cfg_public.get("control", {}).get("lateral", {})).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
                # 2026-09-26: the snapshot carried lateral only, so the sweep
                # playbook's "did the config reach runtime" probe was blind to
                # every longitudinal / ACC key (speed_drag_gain, radar_range_offset_m,
                # cutout_requires_no_lead …). Same scalar filter as lateral.
                "longitudinal": {
                    k: v for k, v in (cfg_public.get("control", {}).get("longitudinal", {})).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
                # 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3): the inter-frame LMPC writer's on/off is an A/B arm
                # (`control.interframe_extrapolation.enabled`, invariant_lint.ARM_KEYS); the control section is an allow-list of
                # sub-sections, so without this entry no recording could assert it (lmpc_writers.reference_arms fell back to the
                # recorded inter-frame activity on every 11-10 run).
                "interframe_extrapolation": {
                    k: v for k, v in (cfg_public.get("control", {}).get("interframe_extrapolation", {}) or {}).items()
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
            },
            "acc": {
                k: v for k, v in (cfg_public.get("acc", {}) or {}).items()
                if isinstance(v, (bool, int, float, str, type(None)))
            },
            # T-LINT-INJECTION-ARM (2026-11-09): the plant-identification excitation is an experiment arm. Until it was in the
            # snapshot the 2026-11-08 injection recordings were recognisable only by their overlay path, and two freshest-per-
            # track pickers (lint test, sweep) took one as highway_65's lateral sample. Same scalar filter as the other sections.
            "experiment": {
                "steering_injection": {
                    k: v for k, v in (((cfg_public.get("experiment") or {}).get("steering_injection") or {}).items())
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
            },
            # T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): the behaviour layer's arm (lint ARM key behavior.lane_change.enabled) and the
            # loaded track's lane layout + traffic rule (`lane_change_permitted`), so a lane-change recording states its arm and its road.
            "behavior": {
                "lane_change": {
                    k: v for k, v in (((cfg_public.get("behavior") or {}).get("lane_change") or {}).items())
                    if isinstance(v, (bool, int, float, str, type(None)))
                },
            },
            "track": {k: v for k, v in (track or {}).items() if isinstance(v, (bool, int, float, str, type(None)))},
            "stack": {
                k: (cfg_public.get("stack") or {}).get(k)
                for k in (
                    "target_loop_hz",
                    "use_raw_camera_transport",
                    "bridge_max_camera_queue",
                    "camera_prefetch",
                    "clear_bridge_camera_queue_on_start",
                    "topdown_recording_interval_frames",
                )
            },
        }
        # Record the exact candidate settings including dataclass defaults, not
        # merely an overlay path or a model label. Resolve with the same type the
        # estimator constructs; this is metadata-only and precedes live frames.
        from copy import deepcopy
        from av_stack.route_intent import resolved_route_config
        snap['behavior']['route_intent'] = resolved_route_config(cfg_public)
        if track and 'route_topology' in track:
            snap['track']['route_topology'] = deepcopy(track['route_topology'])
        lane_feedback_cfg = deepcopy((cfg_public.get("perception") or {}).get("lane_feedback") or {})
        if lane_feedback_cfg.get("observer"):
            from dataclasses import asdict
            from perception.lane_state import ObserverSettings
            lane_feedback_cfg["observer"] = asdict(ObserverSettings(**lane_feedback_cfg["observer"]))
        snap["perception"]["lane_feedback"] = lane_feedback_cfg
        # Implementation provenance, not an operator tuning parameter. Readers
        # must replay pre-fix recordings with their historical duplicate rule.
        from behavior.lane_change import LeadAccelerationEstimator
        snap["runtime_contracts"] = {"lead_acceleration_samples": LeadAccelerationEstimator.SAMPLE_CONTRACT}
        try:
            from control.mpc_controller import MPCParams

            p = MPCParams.from_config(config)
            snap["resolved_mpc_params"] = {
                f.name: getattr(p, f.name) for f in fields(MPCParams)
            }
        except Exception as exc:
            snap["resolved_mpc_params_error"] = str(exc)

        json_str = json.dumps(snap, indent=2, sort_keys=True, default=str)
        meta = self.h5_file.require_group("meta")
        str_dt = h5py.special_dtype(vlen=str)
        if "runtime_config_json" in meta:
            del meta["runtime_config_json"]
        ds = meta.create_dataset("runtime_config_json", (1,), dtype=str_dt)
        ds[0] = json_str
        # The dashboard snapshot above is deliberately filtered. Source-bound
        # experiment replay needs the complete startup configuration, including
        # nested/list values. Write it before any frames or later derivations;
        # never reconstruct missing settings from a current overlay at grading.
        source_json = json.dumps(cfg_public, sort_keys=True, allow_nan=False)
        meta.create_dataset("source_config_json", data=[source_json], dtype=str_dt)
        self._runtime_config_written = True
        logger.info("Wrote meta/runtime_config_json (%d bytes)", len(json_str))

    def _debug_print(self, message: str):
        if self.debug_timing:
            print(message)
    
    def _create_datasets(self):
        """Create HDF5 datasets for data storage."""
        # Use extensible datasets (maxshape allows resizing)
        max_shape = (None,)  # Unlimited length
        
        # Camera frames
        self.h5_file.create_dataset(
            "camera/images",
            shape=(0, 480, 640, 3),
            maxshape=(None, 480, 640, 3),
            dtype=np.uint8,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(30, 480, 640, 3)
        )
        self.h5_file.create_dataset(
            "camera/timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "camera/frame_ids",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        for field, dtype in (("capture_unity_time", np.float64), ("capture_unity_frame_count", np.int64),
                             ("capture_source_frame_id", np.int64), ("capture_clock_valid", np.uint8)):
            self.h5_file.create_dataset("camera/" + field, shape=(0,), maxshape=max_shape, dtype=dtype)
        self.h5_file.create_dataset("camera/physics_clock_json", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding="utf-8"))
        # 1 where the stored image is a zero placeholder (camera stride, 2026-10-01).
        self.h5_file.create_dataset(
            "camera/image_is_placeholder",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.uint8
        )
        self.h5_file.create_dataset(
            "camera/topdown_images",
            shape=(0, 480, 640, 3),
            maxshape=(None, 480, 640, 3),
            dtype=np.uint8,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(30, 480, 640, 3)
        )
        self.h5_file.create_dataset(
            "camera/topdown_timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "camera/topdown_frame_ids",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "camera/topdown_image_is_placeholder",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.uint8
        )
        
        # Vehicle state
        self.h5_file.create_dataset(
            "vehicle/timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "vehicle/position",
            shape=(0, 3),
            maxshape=(None, 3),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/rotation",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/velocity",
            shape=(0, 3),
            maxshape=(None, 3),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/angular_velocity",
            shape=(0, 3),
            maxshape=(None, 3),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_min_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_mid",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_mid_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_mid_min_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_long",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_long_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/speed_limit_preview_long_min_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # ACC / forward radar (Step 5 — Phase A data pipeline)
        self.h5_file.create_dataset("vehicle/radar_fwd_detected",       shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_distance_m",     shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_range_rate_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_snr",            shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_candidate_present", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_reject_reason", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=64))
        self.h5_file.create_dataset("vehicle/radar_fwd_target_azimuth_deg", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_target_heading_delta_deg", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_target_same_lane_confidence", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_target_lane_offset_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_target_lane_index", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("vehicle/radar_fwd_target_speed_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_target_arc_distance_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_association_eligible", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_track_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_track_source", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=64))
        self.h5_file.create_dataset("vehicle/radar_fwd_track_age_ms", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_track_confidence", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/radar_fwd_track_hold_reason", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=64))
        self.h5_file.create_dataset("vehicle/radar_fwd_track_drop_reason", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=64))
        self.h5_file.create_dataset("vehicle/lead_collision_detected",  shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("vehicle/lead_collision_override_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("vehicle/acc_active",               shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_target_gap_m",         shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_gap_error_m",          shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_ttc_s",                shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_state_code",           shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=32))
        self.h5_file.create_dataset("vehicle/acc_target_speed_mps",     shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_request_estop",        shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("vehicle/acc_safety_mode_code",     shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=32))
        self.h5_file.create_dataset("vehicle/acc_idm_dynamic_gap_m",    shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_idm_equilibrium_gap_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_idm_accel_mps2",       shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_lead_speed_estimate_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_closure_reserve_mps",  shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_convergence_mode",     shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=48))
        self.h5_file.create_dataset("vehicle/acc_detection_stable_frames", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_recent_detection_loss", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("vehicle/acc_detection_loss_event_delta", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("vehicle/acc_no_detect_run_length", shape=(0,), maxshape=max_shape, dtype=np.float32)
        # Grade/pitch/roll telemetry (Step 3)
        self.h5_file.create_dataset(
            "vehicle/pitch_rad",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/roll_rad",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_grade",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Per-wheel diagnostics (Step 3D — 4 wheels: FL, FR, RL, RR)
        self.h5_file.create_dataset(
            "vehicle/wheel_sideways_slip",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_forward_slip",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_contact_force",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        for _k in ("vehicle/lane_traffic_leader_gap_m", "vehicle/lane_traffic_leader_speed_mps", "vehicle/lane_traffic_follower_gap_m", "vehicle/lane_traffic_follower_speed_mps",
                   "vehicle/lane_traffic_leader_desired_speed_mps", "vehicle/lane_traffic_follower_desired_speed_mps",
                   ):
            self.h5_file.create_dataset(_k, shape=(0, 4), maxshape=(None, 4), dtype=np.float32)   # Phase 4 (2026-11-14): the GT per-lane traffic table (4 lanes max, -1 = none)
        self.h5_file.create_dataset("vehicle/lane_traffic_desired_speed_schema", shape=(0,), maxshape=(None,), dtype=np.int32)
        create_actor_datasets(self.h5_file["vehicle"])
        self.h5_file.create_dataset(
            "vehicle/wheel_rpm",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_sprung_mass",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_contact_normal_y",
            shape=(0, 4),
            maxshape=(None, 4),
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_steer_angle_actual",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/chassis_ground_min_clearance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/chassis_ground_effective_min_clearance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/chassis_ground_clearance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/chassis_ground_penetration_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/chassis_ground_contact",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_grounded_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/wheel_colliders_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/force_fallback_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/steering_angle",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset("vehicle/max_steer_angle_deg_at_speed", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/brake_accel_applied_mps2", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/throttle_effective", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/speed_clamp_active", shape=(0,), maxshape=(None,), dtype=np.int8)
        self.h5_file.create_dataset("vehicle/road_heading_centered_tangent", shape=(0,), maxshape=(None,), dtype=np.int8)
        self.h5_file.create_dataset("vehicle/path_curvature_horizontal_projection", shape=(0,), maxshape=(None,), dtype=np.int8)   # 2026-11-13 GT curvature arm
        self.h5_file.create_dataset("vehicle/course_delta_deg", shape=(0,), maxshape=(None,), dtype=np.float32)
        for _k in ("vehicle/gt_station_projection_traffic", "vehicle/gt_station_projection_ego", "vehicle/traffic_vehicle_typed_visuals"):
            self.h5_file.create_dataset(_k, shape=(0,), maxshape=(None,), dtype=np.int8)   # 2026-11-16 GT station arms + traffic visual arm (absent / 0 = legacy player)
        self.h5_file.create_dataset("vehicle/gt_station_m", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/spawn_at_ride_height", shape=(0,), maxshape=(None,), dtype=np.int8)   # 2026-11-22 spawn arm (absent / 0 = legacy start pose)
        self.h5_file.create_dataset("vehicle/chassis_collision_impulse_max_ns", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/ego_initial_speed_mps", shape=(0,), maxshape=(None,), dtype=np.float32)   # 2026-11-25 rolling-start arm (absent / 0 = a standing start)
        self.h5_file.create_dataset("vehicle/body_slip_deg", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/speed_clamp_cut_mps", shape=(0,), maxshape=(None,), dtype=np.float32)
        self.h5_file.create_dataset("vehicle/tyre_substeps", shape=(0,), maxshape=(None,), dtype=np.int8)
        self.h5_file.create_dataset(
            "vehicle/steering_angle_actual",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/steering_input",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/desired_steer_angle",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/motor_torque",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/brake_torque",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset("vehicle/physics_clock_json", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding="utf-8"))
        for field in ("native_body_motion_json", "ego_applied_indication_json", "response_departure_experiment_json", "response_qualification_json", "response_operating_support_json", "traffic_driver_response_observation_json", "traffic_driver_response_audit_json", "command_trace_events_json", "control_client_events_json"):
            self.h5_file.create_dataset("vehicle/" + field, shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding="utf-8"))
        for field in ("tail_client_json", "tail_unity_json"):
            self.h5_file.create_dataset("control_trace/" + field, shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding="utf-8"))
        self.h5_file.create_dataset(
            "vehicle/unity_time",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "vehicle/unity_frame_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/unity_delta_time",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/unity_smooth_delta_time",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/unity_unscaled_delta_time",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/unity_time_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Camera calibration - actual screen y pixel where 8m appears
        self.h5_file.create_dataset(
            "vehicle/camera_8m_screen_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Camera calibration - screen y for ground truth lookahead
        self.h5_file.create_dataset(
            "vehicle/camera_lookahead_screen_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Ground truth lookahead distance used for calibration
        self.h5_file.create_dataset(
            "vehicle/ground_truth_lookahead_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/oracle_trajectory_world_xyz",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/oracle_trajectory_screen_xy",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_vehicle_xy",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_vehicle_true_xy",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_vehicle_monotonic_xy",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_world_xyz",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_screen_xy",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_point_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_horizon_meters",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_spacing_meters",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/right_lane_fiducials_enabled",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        # NEW: Camera FOV values from Unity
        self.h5_file.create_dataset(
            "vehicle/camera_field_of_view",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/camera_horizontal_fov",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Camera position and forward direction from Unity
        self.h5_file.create_dataset(
            "vehicle/camera_pos_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/camera_pos_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/camera_pos_z",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/camera_forward_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/camera_forward_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/camera_forward_z",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Top-down camera calibration/projection (for top-down overlay diagnostics)
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_pos_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_pos_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_pos_z",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_forward_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_forward_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_forward_z",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_orthographic_size",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/topdown_camera_field_of_view",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Stream consume-point lag diagnostics (instrumentation-only)
        self.h5_file.create_dataset(
            "vehicle/stream_front_unity_dt_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_unity_dt_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_front_dt_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_front_frame_id_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_frame_id_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_frame_id_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_latest_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_queue_depth",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_drop_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_decode_in_flight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_latest_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_queue_depth",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_drop_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_decode_in_flight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_last_realtime_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_last_realtime_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_timestamp_minus_realtime_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_timestamp_minus_realtime_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_source_timestamp",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_source_timestamp",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_timestamp_reused",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_timestamp_reused",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_timestamp_non_monotonic",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_timestamp_non_monotonic",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_negative_frame_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_negative_frame_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_frame_id_reused",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_frame_id_reused",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_front_clock_jump",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/stream_topdown_clock_jump",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_schema_version",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_id",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_unity_frame_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_consume_policy",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_complete",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_fallback_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_fallback_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_queue_depth",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_drop_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_queue_depth",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_drop_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_orphan_camera_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_orphan_vehicle_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_timeout_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_skipped_unity_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_oldest_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_bytes",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_fallback_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_selected_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_selected_fresh",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_warn_age_exceeded",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_stale_drop_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_drained_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_max_drained_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_selection_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_selection_fallback_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_selection_fallback_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_server_queue_depth_after_select",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_payload_server_oldest_age_ms_after_select",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_selection_result",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_join_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_join_key_present",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_join_failure_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=40)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_join_failure_side_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_selected_failure_contract_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_selected_failure_source_stage_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=24)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_key_present_camera",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_key_present_vehicle",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_selected_packet_key",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_timeout_event_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_coherence_pass",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_coherence_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_complete_but_incoherent",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_front_vehicle_time_delta_budget_exceeded",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_front_vehicle_frame_delta_budget_exceeded",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_join_wait_budget_exceeded",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_component_age_budget_exceeded",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_context_queue_depth",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_context_dropped_stale_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_context_missing_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_context_frame_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_context_time_delta_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_close_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_deadline_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_inflight_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_vehicle_state_built",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_vehicle_state_enqueued",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_vehicle_state_sent",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_camera_requested",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_attempted",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_accepted",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_rejected_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_skipped_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_disposition_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_attempt_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_accept_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_camera_request_queue_depth",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_active_transport_eligible",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_debug_unbundled_capture",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_camera_capture_contract_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_camera_sent",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_aborted_before_vehicle_send",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_abort_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_vehicle_send_blocked_by_camera_request",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_source_bundle_superseded_before_send",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_active_camera_excluded_event_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_active_camera_excluded_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_unbundled_camera_entered_active_path_event_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_join_wait_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_key_match_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_unity_fallback_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_superseded_camera_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_superseded_vehicle_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_packet_superseded_camera_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_packet_superseded_vehicle_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_front_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_vehicle_age_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_front_vehicle_frame_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_front_vehicle_time_delta_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_missing_front",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/sync_packet_missing_vehicle",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        
        # NEW: Debug fields for diagnosing ground truth offset issues
        self.h5_file.create_dataset(
            "vehicle/road_center_at_car_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_center_at_car_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_center_at_car_z",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_center_at_lookahead_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_center_at_lookahead_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_center_at_lookahead_z",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_center_reference_t",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_frame_lateral_offset",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_heading_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/car_heading_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/heading_delta_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_frame_lane_center_offset",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/road_frame_lane_center_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/vehicle_frame_lookahead_offset",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # GT rotation input telemetry (exact Unity inputs used for target rotation).
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_debug_valid",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_used_road_frame",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_rejected_road_frame_hop",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_reference_heading_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_road_frame_heading_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_input_heading_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_road_vs_ref_delta_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "vehicle/gt_rotation_applied_delta_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Control commands
        self.h5_file.create_dataset(
            "control/timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "control/steering",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/throttle",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/brake",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/accel_feedforward",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/brake_feedforward",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/longitudinal_accel_capped",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/longitudinal_jerk_capped",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/longitudinal_limiter_transition_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/longitudinal_limiter_state_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/longitudinal_accel_cmd_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/longitudinal_accel_tracking_measured_mps2",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/longitudinal_speed_loop_accel_mps2",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/profile_posted_limit_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/longitudinal_accel_cmd_smoothed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # IDM-as-accel-floor telemetry (greedy-swimming-naur.md)
        self.h5_file.create_dataset(
            "control/longitudinal_acc_idm_floor_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/longitudinal_acc_idm_floor_candidate_mps2",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/emergency_stop",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/e2e_front_ready_mono_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "control/e2e_vehicle_ready_mono_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "control/e2e_inputs_ready_mono_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "control/e2e_control_sent_mono_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "control/e2e_latency_ms",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/e2e_latency_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        for _perf_name in (
            "perf_perception_ms",
            "perf_planning_ms",
            "perf_control_ms",
            "perf_hdf5_write_ms",
            "perf_wait_input_ms",
        ):
            self.h5_file.create_dataset(
                f"control/{_perf_name}",
                shape=(0,),
                maxshape=max_shape,
                dtype=np.float32,
            )
        self.h5_file.create_dataset(
            "control/target_speed_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/target_speed_post_limits",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/target_speed_planned",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/target_speed_final",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/governor_target_speed_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/acc_target_speed_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/planner_target_speed_applied_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/final_longitudinal_target_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/final_longitudinal_owner_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/reference_velocity_source_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/target_speed_slew_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/target_speed_ramp_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/speed_governor_active_limiter_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_active_limiter",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset("control/speed_owner_binding", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=32))

        self.h5_file.create_dataset(
            "control/speed_governor_comfort_speed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_preview_speed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_horizon_speed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_curve_cap_speed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_curve_cap_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/speed_governor_curve_cap_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/speed_governor_curve_cap_margin_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_curve_cap_shadow_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/speed_governor_feasibility_backstop_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/speed_governor_feasibility_backstop_speed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_cap_tracking_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/speed_governor_cap_tracking_error_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_cap_tracking_mode_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/speed_governor_cap_tracking_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=24)
        )
        self.h5_file.create_dataset(
            "control/speed_governor_cap_tracking_recovery_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/speed_governor_cap_tracking_hard_ceiling_applied",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/velocity_profile_speed_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/velocity_profile_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/velocity_profile_station_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset("control/track_odometer_raw_m", shape=(0,), maxshape=max_shape, dtype=np.float32)        # 2026-11-13 T-MAP-ODOMETER-LEADS-GT
        self.h5_file.create_dataset("control/map_odometer_correction_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/launch_throttle_cap",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/launch_throttle_cap_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/steering_pre_rate_limit",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_post_rate_limit",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_post_jerk_limit",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_post_sign_flip",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_post_hard_clip",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_post_smoothing",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limited_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limited_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/steering_hard_clip_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/steering_smoothing_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limited_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limited_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_hard_clip_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_smoothing_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_base_from_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_curve_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_curve_metric_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_curve_metric_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=40)
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_curve_min",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_curve_max",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_scale_min",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_curve_regime_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_after_curve",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_after_floor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_effective_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_effective_smoothed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_transition_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_requested_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_margin",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_rate_limit_unlock_delta_needed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_entry_assist_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_entry_assist_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_entry_assist_rearm_frames_remaining",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_authority_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_rate_request_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_rate_deficit",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_rate_boost",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_jerk_boost_factor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_lateral_accel_est_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_lateral_jerk_est_gps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_lateral_jerk_est_smoothed_gps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_speed_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_comfort_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_comfort_accel_gate",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_comfort_jerk_penalty",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_rate_boost_cap_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_jerk_boost_cap_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_hard_clip_boost",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_hard_clip_boost_cap_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_hard_clip_limit_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_entry_governor_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_entry_governor_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/dynamic_curve_authority_deficit_streak",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_infeasible",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_curvature_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_speed_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_required_lat_accel_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_comfort_limit_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_peak_limit_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_selected_limit_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_guardband_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_margin_g",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_speed_limit_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_speed_delta_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/turn_feasibility_use_peak_bound",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_unwind_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_unwind_frames_remaining",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/curve_unwind_progress",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_unwind_rate_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_unwind_jerk_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_unwind_integral_decay_applied",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_entry_schedule_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_entry_schedule_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_entry_schedule_handoff_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_entry_schedule_frames_remaining",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/curve_commit_mode_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_commit_mode_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_commit_mode_handoff_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_commit_mode_frames_remaining",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limit_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_curve_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limit_requested_rate_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limit_allowed_rate_delta",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limit_margin",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_jerk_limit_unlock_rate_delta_needed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_authority_gap",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_transfer_ratio",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/steering_first_limiter_stage_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_alpha",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_lookahead_distance",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_geometric_steering",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_feedback_steering",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_curve_local_floor_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_curve_local_floor_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_curve_local_lookahead_pre_floor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_curve_local_lookahead_post_floor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_curve_local_shorten_slew_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_curve_local_shorten_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_ref_jump_clamped",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_stale_hold_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_steering_jerk_limited",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_profile_reversal_detected",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_profile_reversal_urgency",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_profile_effective_taper",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_effective_steering_rate",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_pipeline_bypass_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_speed_norm_scale",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pp_map_ff_applied",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Lateral-error recovery term (replaces orchestrator post-limiter multiplier)
        self.h5_file.create_dataset(
            "control/lateral_error_recovery_term_applied_rad",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32,
        )
        self.h5_file.create_dataset(
            "control/lateral_error_recovery_smoothstep_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32,
        )
        self.h5_file.create_dataset(
            "control/lateral_error_recovery_e_lat_source",
            shape=(0,),
            maxshape=max_shape,
            dtype="S16",
        )
        self.h5_file.create_dataset(
            "control/lateral_error_recovery_shadow_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8,
        )
        self.h5_file.create_dataset("control/mpc_feasible", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_solver_status", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=32))
        self.h5_file.create_dataset("control/mpc_solve_time_ms", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_e_lat", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_e_heading", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_slip_steady_rad", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_slip_kappa_ref", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_lead_term_rad", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_lead_T_s", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_lead_kappa_bar", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_slip_lp_rad", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_heading_state_rad", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_ref", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_bias_correction", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_bias_ema", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_leff_value", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_leff_theta", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_leff_P", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_leff_innovation", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_leff_update_count", shape=(0,), maxshape=max_shape, dtype=np.int32)
        self.h5_file.create_dataset("control/mpc_tire_cf", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_tire_cr", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_tire_ekf_innovation", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_tire_ekf_P_trace", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_tire_slip_angle_front", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_tire_slip_angle_rear", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_tire_understeer_gradient", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_dynamic_model_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_tire_ekf_update_count", shape=(0,), maxshape=max_shape, dtype=np.int32)
        self.h5_file.create_dataset("control/mpc_v_y_estimate", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_yaw_rate_estimate", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_yaw_rate_measurement", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_imu_yaw_rate_raw", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_unity_geometry_lf", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_unity_geometry_lr", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_unity_geometry_mass", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_unity_geometry_iz", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_unity_geometry_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_kappa_bias_guard_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_kappa_bias_guard_limit", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_active_curve_preserve_ratio", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_active_curve_preserve_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_kappa_active_curve_preserve_weight", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_active_mild_curve_authority_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_kappa_active_mild_curve_authority_weight", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_active_mild_curve_authority_ratio", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/mpc_kappa_active_mild_curve_authority_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset("control/mpc_kappa_active_mild_curve_authority_speed_weight", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_active_mild_curve_authority_curvature_weight", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_kappa_active_mild_curve_authority_gate_weight", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_fallback_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_consecutive_failures", shape=(0,), maxshape=max_shape, dtype=np.int16)
        self.h5_file.create_dataset("control/mpc_gt_cross_track_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_gt_cross_track_at_car_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_gt_cross_track_road_frame_at_car_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_gt_cross_track_vehicle_frame_at_car_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_gt_cross_track_lookahead_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/mpc_gt_cross_track_source_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/mpc_e_lat_reference_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset("control/mpc_e_lat_reference_divergence_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        # Frenet-frame MPC reference telemetry (Phase C of greedy-swimming-naur.md)
        self.h5_file.create_dataset("control/mpc_e_lat_frenet_linearized_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_e_lat_shadow_delta_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_e_lat_frenet_shadow_mode", shape=(0,), maxshape=max_shape, dtype=np.int8)
        # ACC IDM-accel routing telemetry (acc-idm-accel-plumbing.md — shadow-mode first)
        self.h5_file.create_dataset("control/reference_accel_mps2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/reference_accel_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset("control/acc_idm_accel_shadow_mps2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/mpc_gt_cross_track_control_source_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset("control/mpc_gt_heading_error_rad", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_using_ground_truth", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_state_feedback_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_feedback_json", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8'))
        self.h5_file.create_dataset("control/route_intent_json", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8'))
        self.h5_file.create_dataset("control/mpc_kappa_preview_used", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_kappa_preview_range", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/regime", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/regime_blend_weight", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/regime_lateral_accel_mps2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/regime_lateral_accel_threshold_mps2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/stanley_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/stanley_heading_term", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/stanley_max_steer_rad_used", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/stanley_crosstrack_term", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_recovery_mode_suppressed", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_last_steering_pre_modify", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_last_steering_actual", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_rate_limiter_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_smith_raw_e_lat", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_smith_e_lat_predicted", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_smith_e_heading_predicted", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_delay_frames_used", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/mpc_r_steer_rate_effective", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_actuator_model_active", shape=(0,), maxshape=max_shape, dtype=np.bool_)
        self.h5_file.create_dataset("control/mpc_q_lat_effective", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_preview_ld_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/target_lane_index", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/lane_change_target_lane_index", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/lane_reference_source", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=64))
        self.h5_file.create_dataset("control/regime_blend_partner_cmd", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/regime_blend_partner_source", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=16))
        self.h5_file.create_dataset("control/regime_blend_incoming_cmd", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_reference_cross_track_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_state", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=16))
        self.h5_file.create_dataset("control/lane_change_reason", shape=(0,), maxshape=max_shape, dtype=h5py.string_dtype(encoding='utf-8', length=32))
        self.h5_file.create_dataset("control/lane_change_incentive_mps2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_safety_margin_mps2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_progress", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_duration_s", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_length_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_abort_clearance_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_in_lane_predicted_s", shape=(0,), maxshape=max_shape, dtype=np.float32)   # 2026-12-02 T-LC-IN-TIME-BRAKING-LEAD
        self.h5_file.create_dataset("control/lane_change_abort_turnaround_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_station_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_reference_offset_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/lane_change_curvature_ref", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/interframe_steering_sent", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_steering_normalized", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/mpc_command_scale", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/grade_compensation_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/effective_max_accel", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/nmpc_used", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/nmpc_feasible", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/nmpc_solve_time_ms", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/nmpc_cost", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/nmpc_iterations", shape=(0,), maxshape=max_shape, dtype=np.int16)
        self.h5_file.create_dataset("control/nmpc_fallback_active", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("control/nmpc_consecutive_failures", shape=(0,), maxshape=max_shape, dtype=np.int16)
        # Inter-frame control extrapolation diagnostics
        self.h5_file.create_dataset("control/interframe_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/interframe_updates_this_cycle", shape=(0,), maxshape=max_shape, dtype=np.int16)
        self.h5_file.create_dataset("control/interframe_total_count", shape=(0,), maxshape=max_shape, dtype=np.int32)
        self.h5_file.create_dataset("control/interframe_last_e_lat", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/interframe_last_e_heading", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/interframe_dt_actual", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/diag_silent_elat_dropout_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8,
        )
        self.h5_file.create_dataset(
            "control/mpc_elat_ramp_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8,
        )

        # Perception outputs (optional)
        self.h5_file.create_dataset(
            "perception/timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_group("perception/lane_lines")
        # Lane line coefficients (polynomial coefficients for detected lanes)
        # Stored as variable-length arrays: each frame can have different number of lanes
        # We'll use a compound dtype to store arrays of coefficients
        self.h5_file.create_dataset(
            "perception/lane_line_coefficients",
            shape=(0,),
            maxshape=(None,),
            dtype=h5py.vlen_dtype(np.float32)
        )
        
        # Trajectory outputs (optional)
        self.h5_file.create_dataset(
            "trajectory/timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_group("trajectory/paths")
        # NEW: Store trajectory points (variable-length array since each frame can have different number of points)
        # Each element is a 2D array [N, 3] where N varies per frame
        self.h5_file.create_dataset(
            "trajectory/trajectory_points",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)  # Variable-length array of float32 arrays
        )
        self.h5_file.create_dataset(
            "trajectory/oracle_points",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.float32)
        )
        self.h5_file.create_dataset(
            "trajectory/oracle_point_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "trajectory/oracle_horizon_meters",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/oracle_point_spacing_meters",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/oracle_samples_enabled",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        # Reference point data (for drift analysis)
        self.h5_file.create_dataset(
            "trajectory/reference_point_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_heading",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_velocity",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_curvature",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_curvature_preview",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        
        # Reference point before smoothing (raw values)
        self.h5_file.create_dataset(
            "trajectory/reference_point_raw_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_raw_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "trajectory/reference_point_raw_heading",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Debug fields for tracking reference point calculation method
        self.h5_file.create_dataset(
            "trajectory/reference_point_method",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=20)  # Store method name as string
        )
        self.h5_file.create_dataset(
            "trajectory/perception_center_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset("trajectory/diag_available", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_generated_by_fallback", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_points_generated", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_x_clip_count", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_pre_y0", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_pre_y1", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_pre_y2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_post_y0", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_post_y1", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_post_y2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_used_provided_distance0", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_used_provided_distance1", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_used_provided_distance2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_post_minus_pre_y0", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_post_minus_pre_y1", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_post_minus_pre_y2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_x0", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_x1", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_x2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_x_abs_max", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_x_abs_p95", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_mean_12_20m_lane_source_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_mean_12_20m_distance_scale_delta_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_mean_12_20m_camera_offset_delta_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_abs_mean_12_20m_lane_source_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_abs_mean_12_20m_distance_scale_delta_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_abs_mean_12_20m_camera_offset_delta_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_heading_zero_gate_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_heading_from_history", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_curvature_aware_alpha_reduction", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_curvature_rate_limit_scale", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_small_heading_gate_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_multi_lookahead_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_smoothing_jump_reject", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_ref_x_rate_limit_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_raw_ref_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_smoothed_ref_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_ref_x_suppression_abs", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_raw_ref_heading", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_smoothed_ref_heading", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_heading_suppression_abs", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_smoothing_alpha", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_smoothing_alpha_x", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_multi_lookahead_heading_base", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_multi_lookahead_heading_far", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_multi_lookahead_heading_blended", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_multi_lookahead_blend_alpha", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_base_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_min_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_max_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_speed_scale", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_curvature_scale", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_confidence_scale", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_final_scale", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_speed_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_curvature_abs", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_confidence_used", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_limiter_code", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_dynamic_effective_horizon_applied", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_abs_mean_0_8m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_abs_mean_8_12m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_preclip_abs_mean_12_20m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_x0", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_x1", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_x2", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_abs_mean_0_8m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_abs_mean_8_12m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_abs_mean_12_20m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_postclip_near_clip_frac_12_20m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_first_segment_y0_gt_y1_pre", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_first_segment_y0_gt_y1_post", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_inversion_introduced_after_conversion", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_far_band_contribution_limited_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_far_band_contribution_limit_start_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_far_band_contribution_limit_gain", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_far_band_contribution_scale_mean_12_20m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_far_band_contribution_limited_frac_12_20m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_active", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_margin_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_horizon_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_time_headway_s", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_margin_buffer_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_allowed_speed_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_target_speed_before_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("trajectory/diag_speed_horizon_guardrail_target_speed_after_mps", shape=(0,), maxshape=max_shape, dtype=np.float32)
        
        # Control command details
        self.h5_file.create_dataset(
            "control/steering_before_limits",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/throttle_before_limits",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/brake_before_limits",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/feedforward_steering",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/feedback_steering",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        
        # PID internal state
        self.h5_file.create_dataset(
            "control/pid_integral",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pid_derivative",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/pid_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/total_error_scaled",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/straight_sign_flip_override_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/straight_sign_flip_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/straight_sign_flip_trigger_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/straight_sign_flip_frames_remaining",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        
        # Error breakdown
        self.h5_file.create_dataset(
            "control/lateral_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/heading_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/total_error",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Exact steering calculation breakdown (for ground truth verification)
        self.h5_file.create_dataset(
            "control/calculated_steering_angle_deg",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/raw_steering",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/lateral_correction",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/path_curvature_input",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/path_curvature_source_used",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/path_curvature_primary_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/path_curvature_lane_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_primary_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_primary_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/curvature_map_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_lane_context_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_preview_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_source_diverged",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curvature_map_authority_lost",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curvature_source_divergence_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_selection_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/map_health_ok",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/track_match_ok",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/map_segment_lookup_success_rate",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/map_teleport_skip_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/teleport_detected",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/teleport_jump_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/teleport_expected_motion_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/teleport_motion_ratio",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/teleport_guard_suppressed",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/teleport_continuity_suspect",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/teleport_guard_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "control/teleport_dynamic_threshold_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/teleport_hard_override_threshold_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/teleport_effective_dt_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/teleport_unity_dt_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/post_jump_cooldown_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/post_jump_cooldown_frames_remaining",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int16
        )
        self.h5_file.create_dataset(
            "control/post_jump_reason_code",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/reference_velocity_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/map_odometer_jump_rate",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curvature_contract_consistent_controller",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curvature_contract_consistent_governor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curvature_contract_consistent_intent",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curvature_contract_consistent_all",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curvature_contract_mismatch_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/is_straight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/is_control_straight_proxy",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_upcoming",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_at_car",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_at_car_distance_remaining_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/curve_phase_use_preview_curvature",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_phase_preview_curvature_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset("control/regime_preview_curvature_abs", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("control/regime_preview_distance_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset(
            "control/curve_phase_preview_curvature_valid",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_phase_preview_upcoming",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_phase_preview_enter_threshold",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_preview_exit_threshold",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_scheduler_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/curve_phase",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_state",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "control/curve_phase_rearm_event",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_phase_entry_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_rearm_hold_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_term_preview",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_term_path",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_term_rise",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_term_time",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_phase_curvature_rise_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preview_far_upcoming",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_preview_far_phase",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_phase",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_phase_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_state",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "control/curve_local_phase_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/curve_local_entry_driver",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/curve_local_entry_severity",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_entry_on_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_phase_distance_start_effective_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_phase_time_start_effective_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_time_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_in_curve_now",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_commit_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_commit_driver",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_phase_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_sustain_phase_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_path_sustain_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_distance_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_distance_horizon_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_time_horizon_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_reentry_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_activation_blocker_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_phase_deficit",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_effect_score",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_effect_heading_term",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_effect_lateral_shift_term",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_arm_effect_time_support_term",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_dynamic_sustain_effect_score",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_authority_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_authority_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_blocker_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=48)
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_preview_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_speed_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_curvature_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_distance_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_kappa_floor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_lookahead_target",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_preactivation_speed_cap_target",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_local_rearm_cooldown_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_force_straight_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_local_commit_streak_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/curve_intent",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_state",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "control/curve_intent_term_preview",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_term_path",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_term_rise",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_confidence",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_watchdog_triggered",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_intent_speed_guardrail_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_intent_speed_guardrail_cap_mps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_intent_speed_guardrail_confidence",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_score",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_score_raw",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_term_curvature",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_term_heading",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_term_far_rise",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/curve_anticipation_distance_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_target",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_target_pre_entry_guard",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_after_slew",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_nominal_target",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_band_target",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_entry_progress",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_distance_progress",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_phase_progress",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_progress",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_distance_start_effective_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_band_clamp_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_commit_band_clamp_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_local_gate_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_owner_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_entry_weight_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_fallback_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_entry_shorten_guard_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/reference_lookahead_entry_shorten_guard_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_requested_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=16)
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_shadow_only",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_shadow_promotion_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_shadow_promotion_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_shadow_promotion_blend_floor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_shadow_promotion_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=40)
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_dwell_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_trigger_raw_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_exit_raw_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_trigger_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_guarded_bounded_blend_floor",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=40)
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_dwell_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_trigger_center_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_exit_center_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_center_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_width_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_trigger_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_blend_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_expected_center_x_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_guard_expected_heading_rad",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=40)
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_dwell_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_trigger_center_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_exit_center_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_center_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_width_error_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_trigger_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_expected_center_x_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_synthetic_left_lane_x_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_synthetic_right_lane_x_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_synthetic_lane_width_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_suppressed_lane_coeffs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/reference_distractor_input_guard_center_history_seeded",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_valid",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_fallback_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_fallback_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=32)
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_blend_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_progress_weight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_arc_curvature_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_target_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_target_y",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_target_heading",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_target_distance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_vs_planner_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_curve_direction_sign",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_curve_progress_ratio",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_distance_to_curve_start_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_raw_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_capped_delta_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/local_curve_reference_cap_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/distance_to_next_curve_start_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/time_to_next_curve_start_s",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/is_road_straight",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/road_curvature_valid",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "control/road_curvature_abs",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/road_curvature_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "control/straight_oscillation_rate",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/tuned_deadband",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/tuned_error_smoothing_alpha",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/lateral_grade_damping",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "control/lateral_error_smoothing_alpha_effective",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Control stale data tracking
        self.h5_file.create_dataset(
            "control/using_stale_perception",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.bool_
        )
        self.h5_file.create_dataset(
            "control/stale_perception_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=50)
        )
        
        # Perception details
        self.h5_file.create_dataset(
            "perception/confidence",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/detection_method",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8')
        )
        self.h5_file.create_dataset(
            "perception/num_lanes_detected",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset("perception/num_lines_detected", shape=(0,), maxshape=max_shape, dtype=np.int32)   # 2026-12-03 T-PERC-LANE-ASSIGNMENT (−1 = not computed)
        # Lane positions at lookahead distance (for trajectory centering verification)
        self.h5_file.create_dataset(
            "perception/left_lane_line_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/right_lane_line_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Stale data tracking fields
        self.h5_file.create_dataset(
            "perception/using_stale_data",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.bool_
        )
        self.h5_file.create_dataset(
            "perception/stale_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=50)
        )
        self.h5_file.create_dataset(
            "perception/reject_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=100)
        )
        self.h5_file.create_dataset(
            "perception/left_jump_magnitude",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/right_jump_magnitude",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/jump_threshold",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Perception health monitoring
        self.h5_file.create_dataset(
            "perception/consecutive_bad_detection_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "perception/perception_health_score",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/perception_health_status",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=20)
        )
        self.h5_file.create_dataset(
            "perception/perception_bad_events",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=100)
        )
        self.h5_file.create_dataset(
            "perception/perception_bad_events_recent",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=100)
        )
        self.h5_file.create_dataset(
            "perception/perception_clamp_events",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=100)
        )
        self.h5_file.create_dataset(
            "perception/perception_timestamp_frozen",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.bool_
        )
        self.h5_file.create_dataset(
            "perception/blind_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "perception/consecutive_no_detection_frames",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        # NEW: Diagnostic fields for perception instability
        self.h5_file.create_dataset(
            "perception/actual_detected_left_lane_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/actual_detected_right_lane_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/instability_width_change",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "perception/instability_center_shift",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # NEW: Points used for polynomial fitting (for debug visualization)
        # Store as JSON strings since HDF5 doesn't handle variable-length arrays well
        self.h5_file.create_dataset(
            "perception/fit_points_left",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=10000),
            compression="gzip",
            compression_opts=4,
            chunks=(64,)  # Max 10KB per frame
        )
        self.h5_file.create_dataset(
            "perception/fit_points_right",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=10000),
            compression="gzip",
            compression_opts=4,
            chunks=(64,)
        )
        self.h5_file.create_dataset(
            "perception/segmentation_mask_png",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.vlen_dtype(np.uint8)
        )
        
        # Ground truth lane positions (from Unity)
        self.h5_file.create_group("ground_truth")
        self.h5_file.create_dataset(
            "ground_truth/left_lane_line_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/right_lane_line_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/lane_center_x",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/lane_center_x_at_car",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/selected_lane_index",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "ground_truth/ego_lane_index",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset("ground_truth/lane_count", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset("ground_truth/lane_width_m", shape=(0,), maxshape=max_shape, dtype=np.float32)
        self.h5_file.create_dataset("ground_truth/lane_change_permitted", shape=(0,), maxshape=max_shape, dtype=np.int8)
        self.h5_file.create_dataset(
            "ground_truth/lane_selection_source",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "ground_truth/lane_selection_reason",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8', length=64)
        )
        self.h5_file.create_dataset(
            "ground_truth/lane_selection_matches_ego",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "ground_truth/ego_lane_center_x_at_car",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/selected_lane_center_offset_road_frame",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/selected_lane_cross_track_road_frame_at_car",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/ego_lane_center_offset_road_frame",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/ego_lane_cross_track_road_frame_at_car",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        # Ground truth path information (for exact steering calculation verification)
        self.h5_file.create_dataset(
            "ground_truth/path_curvature",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "ground_truth/desired_heading",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        
        # Unity feedback data (NEW: eliminates need to check Unity console)
        self.h5_file.create_group("unity_feedback")
        self.h5_file.create_dataset(
            "unity_feedback/timestamps",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float64
        )
        self.h5_file.create_dataset(
            "unity_feedback/ground_truth_mode_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=bool
        )
        self.h5_file.create_dataset(
            "unity_feedback/control_command_received",
            shape=(0,),
            maxshape=max_shape,
            dtype=bool
        )
        self.h5_file.create_dataset(
            "unity_feedback/actual_steering_applied",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/actual_throttle_applied",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/actual_brake_applied",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/ground_truth_data_available",
            shape=(0,),
            maxshape=max_shape,
            dtype=bool
        )
        self.h5_file.create_dataset(
            "unity_feedback/ground_truth_reporter_enabled",
            shape=(0,),
            maxshape=max_shape,
            dtype=bool
        )
        self.h5_file.create_dataset(
            "unity_feedback/path_curvature_calculated",
            shape=(0,),
            maxshape=max_shape,
            dtype=bool
        )
        self.h5_file.create_dataset(
            "unity_feedback/car_controller_mode",
            shape=(0,),
            maxshape=max_shape,
            dtype=h5py.string_dtype(encoding='utf-8')
        )
        self.h5_file.create_dataset(
            "unity_feedback/av_control_enabled",
            shape=(0,),
            maxshape=max_shape,
            dtype=bool
        )
        self.h5_file.create_dataset(
            "unity_feedback/unity_frame_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int32
        )
        self.h5_file.create_dataset(
            "unity_feedback/chassis_ground_min_clearance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/chassis_ground_effective_min_clearance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/chassis_ground_clearance_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/chassis_ground_penetration_m",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.float32
        )
        self.h5_file.create_dataset(
            "unity_feedback/chassis_ground_contact",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "unity_feedback/wheel_grounded_count",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "unity_feedback/wheel_colliders_ready",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
        self.h5_file.create_dataset(
            "unity_feedback/force_fallback_active",
            shape=(0,),
            maxshape=max_shape,
            dtype=np.int8
        )
    
    def enable_recorded_physics_duration(self, target_s):
        from data.recorded_duration import RecordedPhysicsDuration
        with self.frame_buffer_lock:
            if self.frame_count or getattr(self, '_recorded_physics_duration', None) is not None:
                raise ValueError('Recorded duration must be bound once before the first recorded frame')
            meter=RecordedPhysicsDuration(target_s)
            self._recorded_physics_duration=meter
            provenance=self.metadata.setdefault('recording_provenance', {})
            provenance.update(duration_clock='recorded_physics',duration_target_s=meter.target_s)
            return meter

    def enable_native_observations(self):
        """Declare the channel before any frame or source receipt is recorded."""
        from data.native_observations import POLICY
        with self.frame_buffer_lock:
            if self.native_observations_enabled or self.frame_count or self._native_observation_closed:
                raise ValueError('Native observation capture must be enabled once before recording')
            group = self.h5_file.create_group('native_observations')
            group.attrs['policy'] = POLICY
            group.create_dataset('packets_json', shape=(0,), maxshape=(None,),
                dtype=h5py.string_dtype('utf-8'), chunks=True)
            self.metadata.setdefault('recording_provenance', {})['native_observation_policy'] = POLICY
            if os.environ.get('AV_ISOLATED_HDF5_WRITER') == '1':
                from data.recording_writer import CollectionTiming, IsolatedWriter
                self.h5_file.close()
                try:
                    self._isolated_writer = IsolatedWriter(
                        self.output_file, self.camera_stride, self.debug_timing)
                except BaseException:
                    self.h5_file = h5py.File(self.output_file, 'r+')
                    raise
                self._collection_timing = CollectionTiming()
            self.native_observations_enabled = True

    def record_native_observation(self, raw):
        """Queue an immutable actual receipt, independently of camera/publication."""
        from data.native_observations import NativeObservationBatch, encode_receipt
        with self.frame_buffer_lock:
            if not self.native_observations_enabled or self._native_observation_closed:
                raise RuntimeError('Native observation channel is not open')
            self._native_observation_count += 1
            packet = encode_receipt(raw, self._native_observation_count, time.monotonic_ns())
            self._native_observation_buffer.append(packet)
            if len(self._native_observation_buffer) >= self.flush_every:
                self.flush_queue.put(NativeObservationBatch(tuple(self._native_observation_buffer)))
                self._native_observation_buffer = []

    def _flush_native_observations(self, batch):
        dataset = self.h5_file['native_observations/packets_json']
        offset = len(dataset)
        dataset.resize((offset + len(batch.packets),))
        dataset[offset:] = batch.packets

    def record_frame(self, frame: RecordingFrame):
        """
        Record a complete frame of data.
        
        Args:
            frame: RecordingFrame containing all data
        """
        now = time.time()
        if self.last_record_wall_time is not None:
            gap = now - self.last_record_wall_time
            if gap > UNITY_TIME_GAP_WARN_SECONDS:
                unity_time = None
                unity_frame = None
                if frame.vehicle_state is not None:
                    unity_time = getattr(frame.vehicle_state, "unity_time", None)
                    unity_frame = getattr(frame.vehicle_state, "unity_frame_count", None)
                logger.warning(
                    "[RECORDER_ARRIVAL_GAP] gap=%.3fs frame_id=%s prev_frame_id=%s "
                    "unity_frame=%s unity_time=%s types=camera:%s vehicle:%s control:%s",
                    gap,
                    frame.frame_id,
                    self.last_record_frame_id,
                    unity_frame if unity_frame is not None else "n/a",
                    f"{unity_time:.3f}" if unity_time is not None else "n/a",
                    frame.camera_frame is not None,
                    frame.vehicle_state is not None,
                    frame.control_command is not None,
                )
                self._debug_print(
                    "[RECORDER_ARRIVAL_GAP] "
                    f"gap={gap:.3f}s frame_id={frame.frame_id} "
                    f"unity_frame={unity_frame if unity_frame is not None else 'n/a'}"
                )
        self.last_record_wall_time = now
        self.last_record_frame_id = frame.frame_id

        with self.frame_buffer_lock:
            self.frame_buffer.append(frame)
            self.frame_count += 1
            meter=getattr(self, '_recorded_physics_duration', None)
            if meter is not None and frame.vehicle_state is not None:
                meter.observe(getattr(frame.vehicle_state, 'physics_clock_json', ''),
                    getattr(frame.vehicle_state, 'unity_frame_count', None))

            # Flush buffer periodically (async)
            if len(self.frame_buffer) >= self.flush_every:
                frames = self.frame_buffer
                self.frame_buffer = []
                self._debug_print(f"[RECORDER_FLUSH_START] buffer={len(frames)}")
                self.flush_queue.put(frames)
    
    def record_camera_frame(self, camera_frame: CameraFrame):
        """Record camera frame."""
        frame = RecordingFrame(
            timestamp=camera_frame.timestamp,
            frame_id=camera_frame.frame_id,
            camera_frame=camera_frame
        )
        self.record_frame(frame)
    
    def record_vehicle_state(self, vehicle_state: VehicleState):
        """Record vehicle state."""
        frame = RecordingFrame(
            timestamp=vehicle_state.timestamp,
            frame_id=self.frame_count,
            vehicle_state=vehicle_state
        )
        self.record_frame(frame)
    
    def record_control_command(self, control_command: ControlCommand):
        """Record control command."""
        frame = RecordingFrame(
            timestamp=control_command.timestamp,
            frame_id=self.frame_count,
            control_command=control_command
        )
        self.record_frame(frame)
    
    def flush(self):
        """Flush buffered frames to disk."""
        from data.native_observations import NativeObservationBatch
        with self.frame_buffer_lock:
            if self.frame_buffer:
                frames = self.frame_buffer
                self.frame_buffer = []
                self._debug_print(f"[RECORDER_FLUSH_START] buffer={len(frames)}")
                self.flush_queue.put(frames)
            if self._native_observation_buffer:
                self.flush_queue.put(NativeObservationBatch(tuple(self._native_observation_buffer)))
                self._native_observation_buffer = []
    
    def _flush_worker(self):
        while not self.flush_stop_event.is_set() or not self.flush_queue.empty():
            try:
                frames = self.flush_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if self.flush_queue.qsize() > self.flush_queue_warn_threshold:
                logger.warning(
                    "[RECORDER_QUEUE_BACKLOG] size=%d threshold=%d",
                    self.flush_queue.qsize(),
                    self.flush_queue_warn_threshold,
                )
            from data.native_observations import NativeObservationBatch
            try:
                if self._isolated_writer is not None:
                    if self._native_observation_error is None:
                        try:
                            self._isolated_writer.append(frames)
                        except Exception as error:
                            self._native_observation_error = repr(error)
                            logger.exception('Isolated writer failed; recording cannot qualify')
                elif isinstance(frames, NativeObservationBatch):
                    try:
                        self._flush_native_observations(frames)
                    except Exception as error:
                        if self._native_observation_error is None:
                            self._native_observation_error = repr(error)
                        logger.exception('Native observation write failed; recording cannot qualify')
                else:
                    self._flush_frames(frames)
            finally:
                self.flush_queue.task_done()

    def _flush_frames(self, frames: List[RecordingFrame]):
        if not frames:
            return

        flush_start = time.time()

        # Group frames by type and write to HDF5
        camera_frames = []
        topdown_frames = []
        vehicle_states = []
        control_commands = []
        perception_outputs = []
        trajectory_outputs = []
        unity_feedbacks = []

        for frame in frames:
            if frame.camera_frame:
                camera_frames.append(frame)
            if frame.camera_topdown_frame:
                topdown_frames.append(frame)
            if frame.vehicle_state:
                vehicle_states.append(frame)
            if frame.control_command:
                control_commands.append(frame)
            if frame.perception_output:
                perception_outputs.append(frame)
            if frame.trajectory_output:
                trajectory_outputs.append(frame)
            if frame.unity_feedback:
                unity_feedbacks.append(frame)

        # Debug: Log what we're collecting
        sample_frame = frames[0]
        logger.info(f"[RECORDER] Flushing {len(frames)} frames: "
                   f"camera={len(camera_frames)}, topdown={len(topdown_frames)}, "
                   f"vehicle={len(vehicle_states)}, "
                   f"control={len(control_commands)}, perception={len(perception_outputs)}, "
                   f"trajectory={len(trajectory_outputs)}, unity={len(unity_feedbacks)}")
        if len(vehicle_states) == 0:
            logger.error(f"[RECORDER] ❌ CRITICAL: No vehicle states! Sample frame has vehicle_state={sample_frame.vehicle_state is not None}")
            if sample_frame.vehicle_state is None:
                logger.error(f"[RECORDER] ❌ Sample frame vehicle_state is None - frames are being collected without vehicle data!")
                logger.error(f"[RECORDER] This will cause ground truth and camera data to not be recorded!")
        if len(perception_outputs) == 0:
            logger.warning(f"[RECORDER] ⚠️  No perception outputs! Sample frame has perception_output={sample_frame.perception_output is not None}")
            if sample_frame.perception_output is None:
                logger.warning(f"[RECORDER] ⚠️  Sample frame perception_output is None - frames are being collected without perception data!")
        if len(control_commands) == 0:
            logger.warning(f"[RECORDER] ⚠️  No control commands! Sample frame has control_command={sample_frame.control_command is not None}")
            if sample_frame.control_command is None:
                logger.warning(f"[RECORDER] ⚠️  Sample frame control_command is None - frames are being collected without control data!")
        if len(trajectory_outputs) == 0:
            logger.warning(f"[RECORDER] ⚠️  No trajectory outputs! Sample frame has trajectory_output={sample_frame.trajectory_output is not None}")
            if sample_frame.trajectory_output is None:
                logger.warning(f"[RECORDER] ⚠️  Sample frame trajectory_output is None - frames are being collected without trajectory data!")

        # Write camera frames
        if camera_frames:
            try:
                section_start = time.time()
                self._write_camera_frames(camera_frames)
                self._debug_print(
                    f"[RECORDER_WRITE_CAMERA] duration={time.time() - section_start:.3f}s "
                    f"count={len(camera_frames)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing camera frames: {e}", exc_info=True)
        if topdown_frames:
            try:
                section_start = time.time()
                self._write_topdown_camera_frames(topdown_frames)
                self._debug_print(
                    f"[RECORDER_WRITE_TOPDOWN] duration={time.time() - section_start:.3f}s "
                    f"count={len(topdown_frames)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing top-down camera frames: {e}", exc_info=True)

        # Write vehicle states
        if vehicle_states:
            try:
                section_start = time.time()
                self._write_vehicle_states(vehicle_states)
                self._debug_print(
                    f"[RECORDER_WRITE_VEHICLE] duration={time.time() - section_start:.3f}s "
                    f"count={len(vehicle_states)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing vehicle states: {e}", exc_info=True)
        else:
            logger.error(f"[RECORDER] ❌ No vehicle states to write! "
                       f"Total frames: {len(frames)}, "
                       f"Sample frame vehicle_state is None: {sample_frame.vehicle_state is None}")
            if sample_frame.vehicle_state is None:
                logger.error(f"[RECORDER] ❌ CRITICAL: vehicle_state is None in RecordingFrame! "
                           f"This means VehicleState creation failed or was skipped.")

        # Write control commands
        if control_commands:
            try:
                section_start = time.time()
                self._write_control_commands(control_commands)
                self._debug_print(
                    f"[RECORDER_WRITE_CONTROL] duration={time.time() - section_start:.3f}s "
                    f"count={len(control_commands)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing control commands: {e}", exc_info=True)

        # Write perception outputs
        if perception_outputs:
            try:
                section_start = time.time()
                self._write_perception_outputs(perception_outputs)
                self._debug_print(
                    f"[RECORDER_WRITE_PERCEPTION] duration={time.time() - section_start:.3f}s "
                    f"count={len(perception_outputs)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing perception outputs: {e}", exc_info=True)

        # Write trajectory outputs
        if trajectory_outputs:
            try:
                section_start = time.time()
                self._write_trajectory_outputs(trajectory_outputs)
                self._debug_print(
                    f"[RECORDER_WRITE_TRAJECTORY] duration={time.time() - section_start:.3f}s "
                    f"count={len(trajectory_outputs)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing trajectory outputs: {e}", exc_info=True)

        # Write Unity feedback
        if unity_feedbacks:
            try:
                section_start = time.time()
                self._write_unity_feedback(unity_feedbacks)
                self._debug_print(
                    f"[RECORDER_WRITE_UNITY] duration={time.time() - section_start:.3f}s "
                    f"count={len(unity_feedbacks)}"
                )
            except Exception as e:
                if getattr(self, '_strict_writes', False):
                    raise
                logger.error(f"Error writing Unity feedback: {e}", exc_info=True)

        flush_start_time = time.time()
        self.h5_file.flush()
        self._debug_print(f"[RECORDER_H5_FLUSH] duration={time.time() - flush_start_time:.3f}s")

        flush_duration = time.time() - flush_start
        if flush_duration > UNITY_TIME_GAP_WARN_SECONDS:
            logger.warning("[RECORDER_FLUSH_SLOW] duration=%.3fs", flush_duration)
            self._debug_print(f"[RECORDER_FLUSH_SLOW] duration={flush_duration:.3f}s")
        else:
            self._debug_print(f"[RECORDER_FLUSH_DONE] duration={flush_duration:.3f}s")
    
    def _write_camera_frames(self, frames: List[RecordingFrame]):
        """Write camera frames to HDF5."""
        section_start = time.time()
        images = []
        timestamps = []
        frame_ids = []
        capture_unity_times = []
        capture_unity_frames = []
        capture_source_frames = []
        capture_clock_valid = []
        capture_physics_clocks = []
        resized_count = 0
        
        placeholders = []
        for frame in frames:
            keep = (self._camera_frames_seen % self.camera_stride) == 0
            self._camera_frames_seen += 1
            if keep:
                img = frame.camera_frame.image
                # Resize if needed
                if img.shape[:2] != (480, 640):
                    resize_start = time.time()
                    img = cv2.resize(img, (640, 480))
                    resized_count += 1
                    resize_duration = time.time() - resize_start
                    if resize_duration > UNITY_TIME_GAP_WARN_SECONDS:
                        self._debug_print("[RECORDER_CAMERA_RESIZE_SLOW] duration=%.3fs" % resize_duration)
            else:
                img = np.zeros((480, 640, 3), dtype=np.uint8)
            images.append(img)
            placeholders.append(0 if keep else 1)
            timestamps.append(frame.camera_frame.timestamp)
            frame_ids.append(frame.camera_frame.frame_id)
            capture_unity_times.append(getattr(frame.camera_frame, 'capture_unity_time', float('nan')))
            capture_unity_frames.append(getattr(frame.camera_frame, 'capture_unity_frame_count', -1))
            capture_source_frames.append(getattr(frame.camera_frame, 'capture_source_frame_id', -1))
            capture_clock_valid.append(int(getattr(frame.camera_frame, 'capture_clock_valid', False)))
            capture_physics_clocks.append(str(getattr(frame.camera_frame, 'capture_physics_clock_json', '') or ''))

        self._debug_print(
            f"[RECORDER_CAMERA_PREP] duration={time.time() - section_start:.3f}s "
            f"resized={resized_count}"
        )

        if len(timestamps) > 1:
            diffs = np.diff(np.array(timestamps, dtype=np.float64))
            gap_indices = np.where(diffs > UNITY_TIME_GAP_WARN_SECONDS)[0]
            if gap_indices.size > 0:
                first_idx = int(gap_indices[0])
                logger.warning(
                    "[CAMERA_TIMESTAMP_GAP_RECORDER] gaps=%d first_gap=%.3fs frame_id=%s->%s",
                    int(gap_indices.size),
                    float(diffs[first_idx]),
                    frame_ids[first_idx],
                    frame_ids[first_idx + 1],
                )
        
        if images:
            convert_start = time.time()
            images = np.array(images)
            timestamps = np.array(timestamps)
            frame_ids = np.array(frame_ids)
            self._debug_print(f"[RECORDER_CAMERA_CONVERT] duration={time.time() - convert_start:.3f}s")
            
            # Resize datasets if needed
            resize_start = time.time()
            current_size = self.h5_file["camera/images"].shape[0]
            new_size = current_size + len(images)
            
            self.h5_file["camera/images"].resize((new_size, 480, 640, 3))
            self.h5_file["camera/timestamps"].resize((new_size,))
            self.h5_file["camera/frame_ids"].resize((new_size,))
            for field in ("capture_unity_time", "capture_unity_frame_count", "capture_source_frame_id", "capture_clock_valid", "physics_clock_json"):
                self.h5_file["camera/" + field].resize((new_size,))
            self.h5_file["camera/image_is_placeholder"].resize((new_size,))
            self._debug_print(f"[RECORDER_CAMERA_RESIZE_DS] duration={time.time() - resize_start:.3f}s")
            
            # Write data
            write_start = time.time()
            total_bytes = images.nbytes + timestamps.nbytes + frame_ids.nbytes
            self._debug_print(
                f"[RECORDER_CAMERA_WRITE_SIZE] bytes={total_bytes} current_size={current_size} "
                f"new_size={new_size}"
            )
            self.h5_file["camera/images"][current_size:] = images
            self.h5_file["camera/timestamps"][current_size:] = timestamps
            self.h5_file["camera/frame_ids"][current_size:] = frame_ids
            self.h5_file["camera/capture_unity_time"][current_size:] = np.asarray(capture_unity_times, dtype=np.float64)
            self.h5_file["camera/capture_unity_frame_count"][current_size:] = np.asarray(capture_unity_frames, dtype=np.int64)
            self.h5_file["camera/capture_source_frame_id"][current_size:] = np.asarray(capture_source_frames, dtype=np.int64)
            self.h5_file["camera/capture_clock_valid"][current_size:] = np.asarray(capture_clock_valid, dtype=np.uint8)
            self.h5_file["camera/physics_clock_json"][current_size:] = capture_physics_clocks
            self.h5_file["camera/image_is_placeholder"][current_size:] = np.array(placeholders, dtype=np.uint8)
            self._debug_print(f"[RECORDER_CAMERA_WRITE] duration={time.time() - write_start:.3f}s")

    def _write_topdown_camera_frames(self, frames: List[RecordingFrame]):
        """Write top-down camera frames to HDF5."""
        section_start = time.time()
        images = []
        timestamps = []
        frame_ids = []
        resized_count = 0

        placeholders = []
        for frame in frames:
            keep = (self._topdown_frames_seen % self.camera_stride) == 0
            self._topdown_frames_seen += 1
            if keep:
                img = frame.camera_topdown_frame.image
                if img.shape[:2] != (480, 640):
                    resize_start = time.time()
                    img = cv2.resize(img, (640, 480))
                    resized_count += 1
                    resize_duration = time.time() - resize_start
                    if resize_duration > UNITY_TIME_GAP_WARN_SECONDS:
                        self._debug_print("[RECORDER_TOPDOWN_RESIZE_SLOW] duration=%.3fs" % resize_duration)
            else:
                img = np.zeros((480, 640, 3), dtype=np.uint8)
            images.append(img)
            placeholders.append(0 if keep else 1)
            timestamps.append(frame.camera_topdown_frame.timestamp)
            frame_ids.append(frame.camera_topdown_frame.frame_id)

        self._debug_print(
            f"[RECORDER_TOPDOWN_PREP] duration={time.time() - section_start:.3f}s "
            f"resized={resized_count}"
        )

        if images:
            convert_start = time.time()
            images = np.array(images)
            timestamps = np.array(timestamps)
            frame_ids = np.array(frame_ids)
            self._debug_print(f"[RECORDER_TOPDOWN_CONVERT] duration={time.time() - convert_start:.3f}s")

            resize_start = time.time()
            current_size = self.h5_file["camera/topdown_images"].shape[0]
            new_size = current_size + len(images)

            self.h5_file["camera/topdown_images"].resize((new_size, 480, 640, 3))
            self.h5_file["camera/topdown_timestamps"].resize((new_size,))
            self.h5_file["camera/topdown_frame_ids"].resize((new_size,))
            self.h5_file["camera/topdown_image_is_placeholder"].resize((new_size,))
            self._debug_print(f"[RECORDER_TOPDOWN_RESIZE_DS] duration={time.time() - resize_start:.3f}s")

            write_start = time.time()
            total_bytes = images.nbytes + timestamps.nbytes + frame_ids.nbytes
            self._debug_print(
                f"[RECORDER_TOPDOWN_WRITE_SIZE] bytes={total_bytes} current_size={current_size} "
                f"new_size={new_size}"
            )
            self.h5_file["camera/topdown_images"][current_size:] = images
            self.h5_file["camera/topdown_timestamps"][current_size:] = timestamps
            self.h5_file["camera/topdown_frame_ids"][current_size:] = frame_ids
            self.h5_file["camera/topdown_image_is_placeholder"][current_size:] = np.array(placeholders, dtype=np.uint8)
            self._debug_print(f"[RECORDER_TOPDOWN_WRITE] duration={time.time() - write_start:.3f}s")
    
    def _write_vehicle_states(self, frames: List[RecordingFrame]):
        """Write vehicle states to HDF5."""
        positions = []
        rotations = []
        velocities = []
        angular_velocities = []
        speeds = []
        speed_limits = []
        speed_limit_previews = []
        speed_limit_preview_distances = []
        speed_limit_preview_min_distances = []
        speed_limit_preview_mid = []
        speed_limit_preview_mid_distances = []
        speed_limit_preview_mid_min_distances = []
        speed_limit_preview_long = []
        speed_limit_preview_long_distances = []
        speed_limit_preview_long_min_distances = []
        radar_fwd_detected_list = []
        radar_fwd_distance_m_list = []
        radar_fwd_range_rate_mps_list = []
        radar_fwd_snr_list = []
        radar_fwd_candidate_present_list = []
        radar_fwd_reject_reason_list = []
        radar_fwd_target_azimuth_deg_list = []
        radar_fwd_target_heading_delta_deg_list = []
        radar_fwd_target_same_lane_confidence_list = []
        radar_fwd_target_lane_offset_m_list = []
        radar_fwd_target_lane_index_list = []
        radar_fwd_target_speed_mps_list = []
        radar_fwd_target_arc_distance_m_list = []
        radar_fwd_association_eligible_list = []
        radar_fwd_track_active_list = []
        radar_fwd_track_source_list = []
        radar_fwd_track_age_ms_list = []
        radar_fwd_track_confidence_list = []
        radar_fwd_track_hold_reason_list = []
        radar_fwd_track_drop_reason_list = []
        lead_collision_detected_list = []
        lead_collision_override_active_list = []
        acc_active_list = []
        acc_target_gap_m_list = []
        acc_gap_error_m_list = []
        acc_ttc_s_list = []
        acc_state_code_list = []
        acc_target_speed_mps_list = []
        acc_request_estop_list = []
        acc_safety_mode_code_list = []
        acc_idm_dynamic_gap_m_list = []
        acc_idm_equilibrium_gap_m_list = []
        acc_idm_accel_mps2_list = []
        acc_lead_speed_estimate_mps_list = []
        acc_closure_reserve_mps_list = []
        acc_convergence_mode_list = []
        acc_detection_stable_frames_list = []
        acc_recent_detection_loss_list = []
        acc_detection_loss_event_delta_list = []
        acc_no_detect_run_length_list = []
        pitch_rad_list = []
        roll_rad_list = []
        road_grade_list = []
        wheel_sideways_slip_list = []
        wheel_forward_slip_list = []
        wheel_contact_force_list = []
        lane_traffic_leader_gap_m_list = []
        lane_traffic_leader_speed_mps_list = []
        lane_traffic_follower_gap_m_list = []
        lane_traffic_follower_speed_mps_list = []
        lane_traffic_desired_speed_schema_list = []
        lane_traffic_leader_desired_speed_mps_list = []
        lane_traffic_follower_desired_speed_mps_list = []
        traffic_actor_reaction_list = []
        traffic_actor_speed_mps_list = []
        traffic_actor_desired_speed_mps_list = []
        traffic_actor_idm_accel_mps2_list = []
        traffic_actor_leader_gap_m_list = []
        traffic_actor_leader_kind_list = []
        traffic_actor_station_m_list = []
        wheel_rpm_list = []
        wheel_sprung_mass_list = []
        wheel_contact_normal_y_list = []
        wheel_steer_angle_actual_list = []
        chassis_ground_min_clearance_m = []
        chassis_ground_effective_min_clearance_m = []
        chassis_ground_clearance_m = []
        chassis_ground_penetration_m = []
        chassis_ground_contact = []
        wheel_grounded_count = []
        wheel_colliders_ready = []
        force_fallback_active = []
        steering_angles = []
        steering_angles_actual = []
        max_steer_angles_deg_at_speed = []
        steering_inputs = []
        desired_steer_angles = []
        motor_torques = []
        brake_torques = []
        brake_accels_applied = []
        throttle_effectives = []
        speed_clamp_actives = []
        road_heading_centered_tangents = []
        path_curvature_horizontal_projections = []
        course_delta_degs = []
        gt_station_projection_traffics = []
        gt_station_projection_egos = []
        traffic_vehicle_typed_visuals_list = []
        gt_station_ms = []
        spawn_at_ride_heights = []
        chassis_collision_impulse_max_nss = []
        ego_initial_speed_mpss = []
        body_slip_degs = []
        speed_clamp_cuts = []
        tyre_substeps_list = []
        timestamps = []
        unity_times = []
        vehicle_physics_clocks = []
        native_body_motions = []
        applied_indications = []
        departure_experiments = []
        response_qualifications = []
        response_operating_support = []
        driver_response_observations = []
        driver_response_audits = []
        command_trace_batches = []
        control_client_batches = []
        unity_frame_counts = []
        unity_delta_times = []
        unity_smooth_delta_times = []
        unity_unscaled_delta_times = []
        unity_time_scales = []
        
        # Ground truth data
        gt_left_lane_line_x = []
        gt_right_lane_line_x = []
        gt_lane_center_x = []
        gt_lane_center_x_at_car = []
        gt_selected_lane_index = []
        gt_ego_lane_index = []
        gt_lane_count = []
        gt_lane_width_m = []
        gt_lane_change_permitted = []
        gt_lane_selection_source = []
        gt_lane_selection_reason = []
        gt_lane_selection_matches_ego = []
        gt_ego_lane_center_x_at_car = []
        gt_selected_lane_center_offset_road_frame = []
        gt_selected_lane_cross_track_road_frame_at_car = []
        gt_ego_lane_center_offset_road_frame = []
        gt_ego_lane_cross_track_road_frame_at_car = []
        gt_path_curvature = []
        gt_desired_heading = []
        camera_8m_screen_y = []  # NEW: Camera calibration data
        camera_lookahead_screen_y = []  # NEW: Camera lookahead calibration data
        ground_truth_lookahead_distance = []  # NEW: Lookahead distance used for ground truth
        oracle_trajectory_world_xyz = []
        oracle_trajectory_screen_xy = []
        right_lane_fiducials_vehicle_xy = []
        right_lane_fiducials_vehicle_true_xy = []
        right_lane_fiducials_vehicle_monotonic_xy = []
        right_lane_fiducials_world_xyz = []
        right_lane_fiducials_screen_xy = []
        right_lane_fiducials_point_count = []
        right_lane_fiducials_horizon_meters = []
        right_lane_fiducials_spacing_meters = []
        right_lane_fiducials_enabled = []
        camera_field_of_view = []  # NEW: Camera FOV data
        camera_horizontal_fov = []  # NEW: Camera horizontal FOV data
        camera_pos_x = []  # NEW: Camera position data
        camera_pos_y = []
        camera_pos_z = []
        camera_forward_x = []  # NEW: Camera forward direction data
        camera_forward_y = []
        camera_forward_z = []
        topdown_camera_pos_x = []
        topdown_camera_pos_y = []
        topdown_camera_pos_z = []
        topdown_camera_forward_x = []
        topdown_camera_forward_y = []
        topdown_camera_forward_z = []
        topdown_camera_orthographic_size = []
        topdown_camera_field_of_view = []
        stream_front_unity_dt_ms = []
        stream_topdown_unity_dt_ms = []
        stream_topdown_front_dt_ms = []
        stream_topdown_front_frame_id_delta = []
        stream_front_frame_id_delta = []
        stream_topdown_frame_id_delta = []
        stream_front_latest_age_ms = []
        stream_front_queue_depth = []
        stream_front_drop_count = []
        stream_front_decode_in_flight = []
        stream_topdown_latest_age_ms = []
        stream_topdown_queue_depth = []
        stream_topdown_drop_count = []
        stream_topdown_decode_in_flight = []
        stream_front_last_realtime_s = []
        stream_topdown_last_realtime_s = []
        stream_front_timestamp_minus_realtime_ms = []
        stream_topdown_timestamp_minus_realtime_ms = []
        stream_front_source_timestamp = []
        stream_topdown_source_timestamp = []
        stream_front_timestamp_reused = []
        stream_topdown_timestamp_reused = []
        stream_front_timestamp_non_monotonic = []
        stream_topdown_timestamp_non_monotonic = []
        stream_front_negative_frame_delta = []
        stream_topdown_negative_frame_delta = []
        stream_front_frame_id_reused = []
        stream_topdown_frame_id_reused = []
        stream_front_clock_jump = []
        stream_topdown_clock_jump = []
        sync_packet_mode = []
        sync_packet_schema_version = []
        sync_packet_id = []
        sync_packet_unity_frame_count = []
        sync_packet_consume_policy = []
        sync_packet_complete = []
        sync_packet_fallback_active = []
        sync_packet_fallback_reason_code = []
        sync_packet_queue_depth = []
        sync_packet_drop_count = []
        sync_packet_payload_queue_depth = []
        sync_packet_payload_drop_count = []
        sync_packet_orphan_camera_count = []
        sync_packet_orphan_vehicle_count = []
        sync_packet_timeout_count = []
        sync_packet_skipped_unity_frames = []
        sync_packet_age_ms = []
        sync_packet_payload_oldest_age_ms = []
        sync_packet_payload_bytes = []
        sync_packet_payload_fallback_reason_code = []
        sync_packet_payload_selected_age_ms = []
        sync_packet_payload_selected_fresh = []
        sync_packet_payload_warn_age_exceeded = []
        sync_packet_payload_stale_drop_count = []
        sync_packet_payload_drained_count = []
        sync_packet_payload_max_drained_age_ms = []
        sync_packet_payload_selection_source = []
        sync_packet_payload_selection_fallback_active = []
        sync_packet_payload_selection_fallback_reason_code = []
        sync_packet_payload_server_queue_depth_after_select = []
        sync_packet_payload_server_oldest_age_ms_after_select = []
        sync_packet_selection_result = []
        sync_packet_join_source = []
        sync_packet_join_key_present = []
        sync_packet_join_failure_reason_code = []
        sync_packet_join_failure_side_code = []
        sync_packet_selected_failure_contract_reason_code = []
        sync_packet_selected_failure_source_stage_code = []
        sync_packet_source_key_present_camera = []
        sync_packet_source_key_present_vehicle = []
        sync_packet_selected_packet_key = []
        sync_packet_timeout_event_delta = []
        sync_packet_coherence_pass = []
        sync_packet_coherence_reason_code = []
        sync_packet_complete_but_incoherent = []
        sync_packet_front_vehicle_time_delta_budget_exceeded = []
        sync_packet_front_vehicle_frame_delta_budget_exceeded = []
        sync_packet_join_wait_budget_exceeded = []
        sync_packet_component_age_budget_exceeded = []
        sync_packet_source_context_queue_depth = []
        sync_packet_source_context_dropped_stale_count = []
        sync_packet_source_context_missing_count = []
        sync_packet_source_context_frame_delta = []
        sync_packet_source_context_time_delta_ms = []
        sync_packet_source_bundle_close_reason = []
        sync_packet_source_bundle_deadline_ms = []
        sync_packet_source_bundle_age_ms = []
        sync_packet_source_bundle_inflight_count = []
        sync_packet_source_bundle_vehicle_state_built = []
        sync_packet_source_bundle_vehicle_state_enqueued = []
        sync_packet_source_bundle_vehicle_state_sent = []
        sync_packet_source_bundle_camera_requested = []
        sync_packet_source_camera_request_attempted = []
        sync_packet_source_camera_request_accepted = []
        sync_packet_source_camera_request_rejected_reason = []
        sync_packet_source_camera_request_skipped_reason = []
        sync_packet_source_camera_request_disposition_code = []
        sync_packet_source_camera_request_attempt_age_ms = []
        sync_packet_source_camera_request_accept_age_ms = []
        sync_packet_source_camera_request_queue_depth = []
        sync_packet_source_bundle_active_transport_eligible = []
        sync_packet_source_bundle_debug_unbundled_capture = []
        sync_packet_camera_capture_contract_reason = []
        sync_packet_source_bundle_camera_sent = []
        sync_packet_source_bundle_aborted_before_vehicle_send = []
        sync_packet_source_bundle_abort_reason = []
        sync_packet_source_vehicle_send_blocked_by_camera_request = []
        sync_packet_source_bundle_superseded_before_send = []
        sync_packet_active_camera_excluded_event_delta = []
        sync_packet_active_camera_excluded_reason_code = []
        sync_packet_unbundled_camera_entered_active_path_event_delta = []
        sync_packet_join_wait_ms = []
        sync_packet_key_match_count = []
        sync_packet_unity_fallback_count = []
        sync_packet_superseded_camera_count = []
        sync_packet_superseded_vehicle_count = []
        sync_packet_packet_superseded_camera_count = []
        sync_packet_packet_superseded_vehicle_count = []
        sync_front_age_ms = []
        sync_vehicle_age_ms = []
        sync_front_vehicle_frame_delta = []
        sync_front_vehicle_time_delta_ms = []
        sync_packet_missing_front = []
        sync_packet_missing_vehicle = []
        # NEW: Debug fields for diagnosing ground truth offset issues
        road_center_at_car_x = []
        road_center_at_car_y = []
        road_center_at_car_z = []
        road_center_at_lookahead_x = []
        road_center_at_lookahead_y = []
        road_center_at_lookahead_z = []
        road_center_reference_t = []
        road_frame_lateral_offset = []
        road_heading_deg = []
        car_heading_deg = []
        heading_delta_deg = []
        road_frame_lane_center_offset = []
        road_frame_lane_center_error = []
        vehicle_frame_lookahead_offset = []
        gt_rotation_debug_valid = []
        gt_rotation_used_road_frame = []
        gt_rotation_rejected_road_frame_hop = []
        gt_rotation_reference_heading_deg = []
        gt_rotation_road_frame_heading_deg = []
        gt_rotation_input_heading_deg = []
        gt_rotation_road_vs_ref_delta_deg = []
        gt_rotation_applied_delta_deg = []
        
        for frame in frames:
            vs = frame.vehicle_state
            unity_time = getattr(vs, 'unity_time', 0.0)
            unity_frame_count = getattr(vs, 'unity_frame_count', 0)
            if unity_time and self.last_unity_time:
                unity_time_gap = unity_time - self.last_unity_time
                frame_gap = unity_frame_count - (self.last_unity_frame_count or 0)
                if unity_time_gap > UNITY_TIME_GAP_WARN_SECONDS:
                    logger.warning(
                        "[RECORDER_TIME_GAP] unity_time_gap=%.3fs frame_gap=%s unity_frame=%s",
                        unity_time_gap,
                        frame_gap,
                        unity_frame_count
                    )
                    print(
                        "[RECORDER_TIME_GAP] "
                        f"unity_time_gap={unity_time_gap:.3f}s frame_gap={frame_gap} "
                        f"unity_frame={unity_frame_count}"
                    )
            if unity_time:
                self.last_unity_time = unity_time
                self.last_unity_frame_count = unity_frame_count
            positions.append(vs.position)
            rotations.append(vs.rotation)
            velocities.append(vs.velocity)
            angular_velocities.append(vs.angular_velocity)
            speeds.append(vs.speed)
            speed_limits.append(getattr(vs, 'speed_limit', 0.0))
            speed_limit_previews.append(getattr(vs, 'speed_limit_preview', 0.0))
            speed_limit_preview_distances.append(getattr(vs, 'speed_limit_preview_distance', 0.0))
            speed_limit_preview_min_distances.append(
                getattr(vs, 'speed_limit_preview_min_distance', 0.0)
            )
            speed_limit_preview_mid.append(getattr(vs, 'speed_limit_preview_mid', 0.0))
            speed_limit_preview_mid_distances.append(
                getattr(vs, 'speed_limit_preview_mid_distance', 0.0)
            )
            speed_limit_preview_mid_min_distances.append(
                getattr(vs, 'speed_limit_preview_mid_min_distance', 0.0)
            )
            speed_limit_preview_long.append(getattr(vs, 'speed_limit_preview_long', 0.0))
            speed_limit_preview_long_distances.append(
                getattr(vs, 'speed_limit_preview_long_distance', 0.0)
            )
            speed_limit_preview_long_min_distances.append(
                getattr(vs, 'speed_limit_preview_long_min_distance', 0.0)
            )
            radar_fwd_detected_list.append(float(getattr(vs, 'radar_fwd_detected', 0.0)))
            radar_fwd_distance_m_list.append(float(getattr(vs, 'radar_fwd_distance_m', 0.0)))
            radar_fwd_range_rate_mps_list.append(float(getattr(vs, 'radar_fwd_range_rate_mps', 0.0)))
            radar_fwd_snr_list.append(float(getattr(vs, 'radar_fwd_snr', 0.0)))
            radar_fwd_candidate_present_list.append(float(getattr(vs, 'radar_fwd_candidate_present', 0.0)))
            radar_fwd_reject_reason_list.append(
                str(getattr(vs, 'radar_fwd_reject_reason', 'no_candidate') or 'no_candidate')
            )
            radar_fwd_target_azimuth_deg_list.append(float(getattr(vs, 'radar_fwd_target_azimuth_deg', 0.0)))
            radar_fwd_target_heading_delta_deg_list.append(
                float(getattr(vs, 'radar_fwd_target_heading_delta_deg', 0.0))
            )
            radar_fwd_target_same_lane_confidence_list.append(
                float(getattr(vs, 'radar_fwd_target_same_lane_confidence', -1.0))
            )
            radar_fwd_target_lane_offset_m_list.append(
                float(getattr(vs, 'radar_fwd_target_lane_offset_m', 0.0))
            )
            radar_fwd_target_lane_index_list.append(int(getattr(vs, 'radar_fwd_target_lane_index', -1) if getattr(vs, 'radar_fwd_target_lane_index', None) is not None else -1))
            _rts = getattr(vs, 'radar_fwd_target_speed_mps', float('nan')); radar_fwd_target_speed_mps_list.append(float(_rts) if _rts is not None else float('nan'))
            radar_fwd_target_arc_distance_m_list.append(
                float(getattr(vs, 'radar_fwd_target_arc_distance_m', 0.0))
            )
            radar_fwd_association_eligible_list.append(
                float(getattr(vs, 'radar_fwd_association_eligible', 0.0))
            )
            radar_fwd_track_active_list.append(float(getattr(vs, 'radar_fwd_track_active', 0.0)))
            radar_fwd_track_source_list.append(
                str(getattr(vs, 'radar_fwd_track_source', 'none') or 'none')
            )
            radar_fwd_track_age_ms_list.append(float(getattr(vs, 'radar_fwd_track_age_ms', 0.0)))
            radar_fwd_track_confidence_list.append(
                float(getattr(vs, 'radar_fwd_track_confidence', 0.0))
            )
            radar_fwd_track_hold_reason_list.append(
                str(getattr(vs, 'radar_fwd_track_hold_reason', 'none') or 'none')
            )
            radar_fwd_track_drop_reason_list.append(
                str(getattr(vs, 'radar_fwd_track_drop_reason', 'none') or 'none')
            )
            lead_collision_detected_list.append(
                1 if getattr(vs, 'lead_collision_detected', False) else 0
            )
            lead_collision_override_active_list.append(
                1 if getattr(vs, 'lead_collision_override_active', False) else 0
            )
            acc_active_list.append(float(getattr(vs, 'acc_active', 0.0)))
            acc_target_gap_m_list.append(float(getattr(vs, 'acc_target_gap_m', 0.0)))
            acc_gap_error_m_list.append(float(getattr(vs, 'acc_gap_error_m', 0.0)))
            acc_ttc_s_list.append(float(getattr(vs, 'acc_ttc_s', 999.0)))
            acc_state_code_list.append(str(getattr(vs, 'acc_state_code', '') or ''))
            acc_target_speed_mps_list.append(float(getattr(vs, 'acc_target_speed_mps', 0.0) or 0.0))
            acc_request_estop_list.append(1 if getattr(vs, 'acc_request_estop', False) else 0)
            acc_safety_mode_code_list.append(
                str(getattr(vs, 'acc_safety_mode_code', 'none') or 'none')
            )
            acc_idm_dynamic_gap_m_list.append(float(getattr(vs, 'acc_idm_dynamic_gap_m', 0.0)))
            acc_idm_equilibrium_gap_m_list.append(float(getattr(vs, 'acc_idm_equilibrium_gap_m', 0.0)))
            acc_idm_accel_mps2_list.append(float(getattr(vs, 'acc_idm_accel_mps2', 0.0)))
            acc_lead_speed_estimate_mps_list.append(float(getattr(vs, 'acc_lead_speed_estimate_mps', 0.0)))
            acc_closure_reserve_mps_list.append(float(getattr(vs, 'acc_closure_reserve_mps', 0.0)))
            acc_convergence_mode_list.append(
                str(getattr(vs, 'acc_convergence_mode', 'unavailable') or 'unavailable')
            )
            acc_detection_stable_frames_list.append(float(getattr(vs, 'acc_detection_stable_frames', 0.0)))
            acc_recent_detection_loss_list.append(
                1 if getattr(vs, 'acc_recent_detection_loss', False) else 0
            )
            acc_detection_loss_event_delta_list.append(float(getattr(vs, 'acc_detection_loss_event_delta', 0.0)))
            acc_no_detect_run_length_list.append(float(getattr(vs, 'acc_no_detect_run_length', 0.0)))
            pitch_rad_list.append(
                getattr(vs, 'pitch_rad', 0.0)
            )
            roll_rad_list.append(
                getattr(vs, 'roll_rad', 0.0)
            )
            road_grade_list.append(
                getattr(vs, 'road_grade', 0.0)
            )
            _ws_slip = getattr(vs, 'wheel_sideways_slip', None)
            wheel_sideways_slip_list.append(
                np.array(_ws_slip, dtype=np.float32) if _ws_slip is not None else np.zeros(4, dtype=np.float32)
            )
            _wf_slip = getattr(vs, 'wheel_forward_slip', None)
            wheel_forward_slip_list.append(
                np.array(_wf_slip, dtype=np.float32) if _wf_slip is not None else np.zeros(4, dtype=np.float32)
            )
            _wc_force = getattr(vs, 'wheel_contact_force', None)
            wheel_contact_force_list.append(
                np.array(_wc_force, dtype=np.float32) if _wc_force is not None else np.zeros(4, dtype=np.float32)
            )
            for _attr, _lst in (('gt_lane_leader_gap_m', lane_traffic_leader_gap_m_list), ('gt_lane_leader_speed_mps', lane_traffic_leader_speed_mps_list),
                                ('gt_lane_follower_gap_m', lane_traffic_follower_gap_m_list), ('gt_lane_follower_speed_mps', lane_traffic_follower_speed_mps_list),
                                ('gt_lane_leader_desired_speed_mps', lane_traffic_leader_desired_speed_mps_list), ('gt_lane_follower_desired_speed_mps', lane_traffic_follower_desired_speed_mps_list),
                                ('traffic_actor_reaction', traffic_actor_reaction_list), ('traffic_actor_speed_mps', traffic_actor_speed_mps_list), ('traffic_actor_desired_speed_mps', traffic_actor_desired_speed_mps_list), ('traffic_actor_idm_accel_mps2', traffic_actor_idm_accel_mps2_list), ('traffic_actor_leader_gap_m', traffic_actor_leader_gap_m_list), ('traffic_actor_leader_kind', traffic_actor_leader_kind_list), ('traffic_actor_station_m', traffic_actor_station_m_list)):
                _v = getattr(vs, _attr, None)
                _lst.append(actor_array(_v) if _attr.startswith("traffic_actor_") else
                            (np.array(_v, dtype=np.float32) if _v is not None else np.full(4, -1.0, dtype=np.float32)))
            lane_traffic_desired_speed_schema_list.append(int(getattr(vs, 'gt_lane_desired_speed_schema', 0) or 0))
            _w_rpm = getattr(vs, 'wheel_rpm', None)
            wheel_rpm_list.append(
                np.array(_w_rpm, dtype=np.float32) if _w_rpm is not None else np.zeros(4, dtype=np.float32)
            )
            _w_smass = getattr(vs, 'wheel_sprung_mass', None)
            wheel_sprung_mass_list.append(
                np.array(_w_smass, dtype=np.float32) if _w_smass is not None else np.zeros(4, dtype=np.float32)
            )
            _wcn_y = getattr(vs, 'wheel_contact_normal_y', None)
            wheel_contact_normal_y_list.append(
                np.array(_wcn_y, dtype=np.float32) if _wcn_y is not None else np.zeros(4, dtype=np.float32)
            )
            wheel_steer_angle_actual_list.append(
                getattr(vs, 'wheel_steer_angle_actual', 0.0)
            )
            chassis_ground_min_clearance_m.append(
                getattr(vs, 'chassis_ground_min_clearance_m', np.nan)
            )
            chassis_ground_effective_min_clearance_m.append(
                getattr(vs, 'chassis_ground_effective_min_clearance_m', np.nan)
            )
            chassis_ground_clearance_m.append(
                getattr(vs, 'chassis_ground_clearance_m', np.nan)
            )
            chassis_ground_penetration_m.append(
                getattr(vs, 'chassis_ground_penetration_m', np.nan)
            )
            chassis_ground_contact.append(
                1 if getattr(vs, 'chassis_ground_contact', False) else 0
            )
            wheel_grounded_count.append(
                int(getattr(vs, 'wheel_grounded_count', 0) or 0)
            )
            wheel_colliders_ready.append(
                1 if getattr(vs, 'wheel_colliders_ready', False) else 0
            )
            force_fallback_active.append(
                1 if getattr(vs, 'force_fallback_active', False) else 0
            )
            steering_angles.append(vs.steering_angle)
            steering_angles_actual.append(
                vs.steering_angle_actual if vs.steering_angle_actual is not None else 0.0
            )
            max_steer_angles_deg_at_speed.append(float(getattr(vs, 'max_steer_angle_deg_at_speed', float('nan')) or float('nan')))
            steering_inputs.append(getattr(vs, 'steering_input', 0.0))
            desired_steer_angles.append(getattr(vs, 'desired_steer_angle', 0.0))
            motor_torques.append(vs.motor_torque)
            brake_torques.append(vs.brake_torque)
            brake_accels_applied.append(float(getattr(vs, 'brake_accel_applied_mps2', 0.0) or 0.0))
            _te = getattr(vs, 'throttle_effective', float('nan'))
            throttle_effectives.append(float(_te) if _te is not None else float('nan'))
            speed_clamp_actives.append(int(getattr(vs, 'speed_clamp_active', 0) or 0))
            road_heading_centered_tangents.append(int(getattr(vs, 'road_heading_centered_tangent', 0) or 0))
            path_curvature_horizontal_projections.append(int(getattr(vs, 'path_curvature_horizontal_projection', 0) or 0))
            _cd = getattr(vs, 'course_delta_deg', None); course_delta_degs.append(float(_cd) if _cd is not None else float('nan'))
            gt_station_projection_traffics.append(int(getattr(vs, 'gt_station_projection_traffic', 0) or 0))
            gt_station_projection_egos.append(int(getattr(vs, 'gt_station_projection_ego', 0) or 0))
            traffic_vehicle_typed_visuals_list.append(int(getattr(vs, 'traffic_vehicle_typed_visuals', 0) or 0))
            _gs = getattr(vs, 'gt_station_m', None); gt_station_ms.append(float(_gs) if _gs is not None else float('nan'))
            spawn_at_ride_heights.append(int(getattr(vs, 'spawn_at_ride_height', 0) or 0))
            _ci = getattr(vs, 'chassis_collision_impulse_max_ns', None); chassis_collision_impulse_max_nss.append(float(_ci) if _ci is not None else float('nan'))
            ego_initial_speed_mpss.append(float(getattr(vs, 'ego_initial_speed_mps', 0.0) or 0.0))
            _bs = getattr(vs, 'body_slip_deg', None); body_slip_degs.append(float(_bs) if _bs is not None else float('nan'))
            speed_clamp_cuts.append(float(getattr(vs, 'speed_clamp_cut_mps', 0.0) or 0.0))
            tyre_substeps_list.append(int(getattr(vs, 'tyre_substeps', 0) or 0))
            timestamps.append(vs.timestamp)
            unity_times.append(unity_time)
            vehicle_physics_clocks.append(str(getattr(vs, "physics_clock_json", "") or ""))
            native_body_motions.append(str(getattr(vs, "native_body_motion_json", "") or ""))
            applied_indications.append(str(getattr(vs, "ego_applied_indication_json", "") or ""))
            departure_experiments.append(str(getattr(vs, "response_departure_experiment_json", "") or ""))
            response_qualifications.append(str(getattr(vs, "response_qualification_json", "") or ""))
            response_operating_support.append(str(getattr(vs, "response_operating_support_json", "") or ""))
            driver_response_observations.append(str(getattr(vs, "traffic_driver_response_observation_json", "") or ""))
            driver_response_audits.append(str(getattr(vs, "traffic_driver_response_audit_json", "") or ""))
            command_trace_batches.append(str(getattr(vs, "command_trace_events_json", "") or ""))
            control_client_batches.append(str(getattr(vs, "control_client_events_json", "") or ""))
            unity_frame_counts.append(unity_frame_count)
            unity_delta_times.append(getattr(vs, 'unity_delta_time', 0.0))
            unity_smooth_delta_times.append(getattr(vs, 'unity_smooth_delta_time', 0.0))
            unity_unscaled_delta_times.append(getattr(vs, 'unity_unscaled_delta_time', 0.0))
            unity_time_scales.append(getattr(vs, 'unity_time_scale', 1.0))
            
            # Extract ground truth if available (from vehicle state)
            # CRITICAL: Check for new names first, then old names for backward compatibility
            # Use getattr with default to handle both cases
            gt_left = getattr(vs, 'ground_truth_left_lane_line_x', None)
            if gt_left is None:
                gt_left = getattr(vs, 'ground_truth_left_lane_x', 0.0)  # Backward compatibility
            
            gt_right = getattr(vs, 'ground_truth_right_lane_line_x', None)
            if gt_right is None:
                gt_right = getattr(vs, 'ground_truth_right_lane_x', 0.0)  # Backward compatibility
            
            # Only append if we have valid ground truth data (not None and not both 0.0)
            if gt_left is not None and gt_right is not None and (gt_left != 0.0 or gt_right != 0.0):
                gt_left_lane_line_x.append(gt_left)
                gt_right_lane_line_x.append(gt_right)
                gt_lane_center_x.append(getattr(vs, 'ground_truth_lane_center_x', (gt_left + gt_right) / 2.0))
                gt_lane_center_x_at_car.append(
                    getattr(vs, 'ground_truth_lane_center_x_at_car', 0.0)
                )
                gt_selected_lane_index.append(
                    int(getattr(vs, 'ground_truth_selected_lane_index', 0) or 0)
                )
                gt_ego_lane_index.append(
                    int(getattr(vs, 'ground_truth_ego_lane_index', 0) or 0)
                )
                gt_lane_count.append(int(getattr(vs, 'ground_truth_lane_count', 0) or 0))
                gt_lane_width_m.append(float(getattr(vs, 'ground_truth_lane_width_m', 0.0) or 0.0))
                gt_lane_change_permitted.append(int(getattr(vs, 'ground_truth_lane_change_permitted', 0) or 0))
                gt_lane_selection_source.append(
                    str(getattr(vs, 'ground_truth_lane_selection_source', '') or '')
                )
                gt_lane_selection_reason.append(
                    str(getattr(vs, 'ground_truth_lane_selection_reason', '') or '')
                )
                gt_lane_selection_matches_ego.append(
                    1 if getattr(vs, 'ground_truth_lane_selection_matches_ego', True) else 0
                )
                gt_ego_lane_center_x_at_car.append(
                    getattr(vs, 'ground_truth_ego_lane_center_x_at_car', 0.0)
                )
                gt_selected_lane_center_offset_road_frame.append(
                    getattr(vs, 'ground_truth_selected_lane_center_offset_road_frame', 0.0)
                )
                gt_selected_lane_cross_track_road_frame_at_car.append(
                    getattr(vs, 'ground_truth_selected_lane_cross_track_road_frame_at_car', 0.0)
                )
                gt_ego_lane_center_offset_road_frame.append(
                    getattr(vs, 'ground_truth_ego_lane_center_offset_road_frame', 0.0)
                )
                gt_ego_lane_cross_track_road_frame_at_car.append(
                    getattr(vs, 'ground_truth_ego_lane_cross_track_road_frame_at_car', 0.0)
                )
                gt_path_curvature.append(getattr(vs, 'ground_truth_path_curvature', 0.0))
                gt_desired_heading.append(getattr(vs, 'ground_truth_desired_heading', 0.0))
            else:
                # No ground truth data - append 0.0 to maintain array length
                gt_left_lane_line_x.append(0.0)
                gt_right_lane_line_x.append(0.0)
                gt_lane_center_x.append(0.0)
                gt_lane_center_x_at_car.append(0.0)
                gt_selected_lane_index.append(0)
                gt_ego_lane_index.append(0)
                gt_lane_count.append(0)
                gt_lane_width_m.append(0.0)
                gt_lane_change_permitted.append(0)
                gt_lane_selection_source.append("")
                gt_lane_selection_reason.append("")
                gt_lane_selection_matches_ego.append(1)
                gt_ego_lane_center_x_at_car.append(0.0)
                gt_selected_lane_center_offset_road_frame.append(0.0)
                gt_selected_lane_cross_track_road_frame_at_car.append(0.0)
                gt_ego_lane_center_offset_road_frame.append(0.0)
                gt_ego_lane_cross_track_road_frame_at_car.append(0.0)
                gt_path_curvature.append(0.0)
                gt_desired_heading.append(0.0)
            
            # Extract camera calibration data
            cam_value = getattr(vs, 'camera_8m_screen_y', -1.0)
            camera_8m_screen_y.append(cam_value)
            camera_lookahead_screen_y.append(getattr(vs, 'camera_lookahead_screen_y', -1.0))
            ground_truth_lookahead_distance.append(getattr(vs, 'ground_truth_lookahead_distance', 8.0))
            oracle_trajectory_world_xyz.append(
                np.asarray(
                    getattr(vs, 'oracle_trajectory_world_xyz', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            oracle_trajectory_screen_xy.append(
                np.asarray(
                    getattr(vs, 'oracle_trajectory_screen_xy', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            right_lane_fiducials_vehicle_xy.append(
                np.asarray(
                    getattr(vs, 'right_lane_fiducials_vehicle_xy', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            right_lane_fiducials_vehicle_true_xy.append(
                np.asarray(
                    getattr(vs, 'right_lane_fiducials_vehicle_true_xy', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            right_lane_fiducials_vehicle_monotonic_xy.append(
                np.asarray(
                    getattr(vs, 'right_lane_fiducials_vehicle_monotonic_xy', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            right_lane_fiducials_world_xyz.append(
                np.asarray(
                    getattr(vs, 'right_lane_fiducials_world_xyz', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            right_lane_fiducials_screen_xy.append(
                np.asarray(
                    getattr(vs, 'right_lane_fiducials_screen_xy', np.array([], dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
            )
            right_lane_fiducials_point_count.append(
                int(getattr(vs, 'right_lane_fiducials_point_count', 0))
            )
            right_lane_fiducials_horizon_meters.append(
                float(getattr(vs, 'right_lane_fiducials_horizon_meters', 0.0))
            )
            right_lane_fiducials_spacing_meters.append(
                float(getattr(vs, 'right_lane_fiducials_spacing_meters', 0.0))
            )
            right_lane_fiducials_enabled.append(
                1 if getattr(vs, 'right_lane_fiducials_enabled', False) else 0
            )
            
            # NEW: Extract camera FOV and position data
            camera_field_of_view.append(getattr(vs, 'camera_field_of_view', -1.0))
            camera_horizontal_fov.append(getattr(vs, 'camera_horizontal_fov', -1.0))
            camera_pos_x.append(getattr(vs, 'camera_pos_x', 0.0))
            camera_pos_y.append(getattr(vs, 'camera_pos_y', 0.0))
            camera_pos_z.append(getattr(vs, 'camera_pos_z', 0.0))
            camera_forward_x.append(getattr(vs, 'camera_forward_x', 0.0))
            camera_forward_y.append(getattr(vs, 'camera_forward_y', 0.0))
            camera_forward_z.append(getattr(vs, 'camera_forward_z', 0.0))
            topdown_camera_pos_x.append(getattr(vs, 'topdown_camera_pos_x', 0.0))
            topdown_camera_pos_y.append(getattr(vs, 'topdown_camera_pos_y', 0.0))
            topdown_camera_pos_z.append(getattr(vs, 'topdown_camera_pos_z', 0.0))
            topdown_camera_forward_x.append(getattr(vs, 'topdown_camera_forward_x', 0.0))
            topdown_camera_forward_y.append(getattr(vs, 'topdown_camera_forward_y', 0.0))
            topdown_camera_forward_z.append(getattr(vs, 'topdown_camera_forward_z', 0.0))
            topdown_camera_orthographic_size.append(
                getattr(vs, 'topdown_camera_orthographic_size', 0.0)
            )
            topdown_camera_field_of_view.append(
                getattr(vs, 'topdown_camera_field_of_view', 0.0)
            )
            stream_front_unity_dt_ms.append(getattr(vs, 'stream_front_unity_dt_ms', 0.0))
            stream_topdown_unity_dt_ms.append(getattr(vs, 'stream_topdown_unity_dt_ms', 0.0))
            stream_topdown_front_dt_ms.append(getattr(vs, 'stream_topdown_front_dt_ms', 0.0))
            stream_topdown_front_frame_id_delta.append(
                getattr(vs, 'stream_topdown_front_frame_id_delta', 0.0)
            )
            stream_front_frame_id_delta.append(getattr(vs, 'stream_front_frame_id_delta', 0.0))
            stream_topdown_frame_id_delta.append(
                getattr(vs, 'stream_topdown_frame_id_delta', 0.0)
            )
            stream_front_latest_age_ms.append(getattr(vs, 'stream_front_latest_age_ms', 0.0))
            stream_front_queue_depth.append(getattr(vs, 'stream_front_queue_depth', 0.0))
            stream_front_drop_count.append(getattr(vs, 'stream_front_drop_count', 0.0))
            stream_front_decode_in_flight.append(
                getattr(vs, 'stream_front_decode_in_flight', 0.0)
            )
            stream_topdown_latest_age_ms.append(getattr(vs, 'stream_topdown_latest_age_ms', 0.0))
            stream_topdown_queue_depth.append(getattr(vs, 'stream_topdown_queue_depth', 0.0))
            stream_topdown_drop_count.append(getattr(vs, 'stream_topdown_drop_count', 0.0))
            stream_topdown_decode_in_flight.append(
                getattr(vs, 'stream_topdown_decode_in_flight', 0.0)
            )
            stream_front_last_realtime_s.append(getattr(vs, 'stream_front_last_realtime_s', 0.0))
            stream_topdown_last_realtime_s.append(
                getattr(vs, 'stream_topdown_last_realtime_s', 0.0)
            )
            stream_front_timestamp_minus_realtime_ms.append(
                getattr(vs, 'stream_front_timestamp_minus_realtime_ms', 0.0)
            )
            stream_topdown_timestamp_minus_realtime_ms.append(
                getattr(vs, 'stream_topdown_timestamp_minus_realtime_ms', 0.0)
            )
            stream_front_source_timestamp.append(
                getattr(vs, 'stream_front_source_timestamp', vs.timestamp)
            )
            stream_topdown_source_timestamp.append(
                getattr(vs, 'stream_topdown_source_timestamp', 0.0)
            )
            stream_front_timestamp_reused.append(
                getattr(vs, 'stream_front_timestamp_reused', 0.0)
            )
            stream_topdown_timestamp_reused.append(
                getattr(vs, 'stream_topdown_timestamp_reused', 0.0)
            )
            stream_front_timestamp_non_monotonic.append(
                getattr(vs, 'stream_front_timestamp_non_monotonic', 0.0)
            )
            stream_topdown_timestamp_non_monotonic.append(
                getattr(vs, 'stream_topdown_timestamp_non_monotonic', 0.0)
            )
            stream_front_negative_frame_delta.append(
                getattr(vs, 'stream_front_negative_frame_delta', 0.0)
            )
            stream_topdown_negative_frame_delta.append(
                getattr(vs, 'stream_topdown_negative_frame_delta', 0.0)
            )
            stream_front_frame_id_reused.append(
                getattr(vs, 'stream_front_frame_id_reused', 0.0)
            )
            stream_topdown_frame_id_reused.append(
                getattr(vs, 'stream_topdown_frame_id_reused', 0.0)
            )
            stream_front_clock_jump.append(
                getattr(vs, 'stream_front_clock_jump', 0.0)
            )
            stream_topdown_clock_jump.append(
                getattr(vs, 'stream_topdown_clock_jump', 0.0)
            )
            sync_packet_mode.append(str(getattr(vs, 'sync_packet_mode', '') or ''))
            sync_packet_schema_version.append(int(getattr(vs, 'sync_packet_schema_version', 0) or 0))
            sync_packet_id.append(int(getattr(vs, 'sync_packet_id', -1) or -1))
            sync_packet_unity_frame_count.append(
                int(getattr(vs, 'sync_packet_unity_frame_count', -1) or -1)
            )
            sync_packet_consume_policy.append(
                str(getattr(vs, 'sync_packet_consume_policy', '') or '')
            )
            _sync_complete = getattr(vs, 'sync_packet_complete', None)
            sync_packet_complete.append(-1 if _sync_complete is None else (1 if bool(_sync_complete) else 0))
            _sync_fallback = getattr(vs, 'sync_packet_fallback_active', None)
            sync_packet_fallback_active.append(
                -1 if _sync_fallback is None else (1 if bool(_sync_fallback) else 0)
            )
            sync_packet_fallback_reason_code.append(
                str(getattr(vs, 'sync_packet_fallback_reason_code', '') or '')
            )
            sync_packet_queue_depth.append(int(getattr(vs, 'sync_packet_queue_depth', 0) or 0))
            sync_packet_drop_count.append(int(getattr(vs, 'sync_packet_drop_count', 0) or 0))
            sync_packet_payload_queue_depth.append(
                int(getattr(vs, 'sync_packet_payload_queue_depth', 0) or 0)
            )
            sync_packet_payload_drop_count.append(
                int(getattr(vs, 'sync_packet_payload_drop_count', 0) or 0)
            )
            sync_packet_orphan_camera_count.append(
                int(getattr(vs, 'sync_packet_orphan_camera_count', 0) or 0)
            )
            sync_packet_orphan_vehicle_count.append(
                int(getattr(vs, 'sync_packet_orphan_vehicle_count', 0) or 0)
            )
            sync_packet_timeout_count.append(int(getattr(vs, 'sync_packet_timeout_count', 0) or 0))
            sync_packet_skipped_unity_frames.append(
                int(getattr(vs, 'sync_packet_skipped_unity_frames', 0) or 0)
            )
            sync_packet_age_ms.append(float(getattr(vs, 'sync_packet_age_ms', np.nan)))
            sync_packet_payload_oldest_age_ms.append(
                float(getattr(vs, 'sync_packet_payload_oldest_age_ms', np.nan))
            )
            sync_packet_payload_bytes.append(
                int(getattr(vs, 'sync_packet_payload_bytes', 0) or 0)
            )
            sync_packet_payload_fallback_reason_code.append(
                str(getattr(vs, 'sync_packet_payload_fallback_reason_code', '') or '')
            )
            sync_packet_payload_selected_age_ms.append(
                float(getattr(vs, 'sync_packet_payload_selected_age_ms', np.nan))
            )
            _sync_payload_selected_fresh = getattr(vs, 'sync_packet_payload_selected_fresh', None)
            sync_packet_payload_selected_fresh.append(
                -1 if _sync_payload_selected_fresh is None else (1 if bool(_sync_payload_selected_fresh) else 0)
            )
            _sync_payload_warn_age_exceeded = getattr(vs, 'sync_packet_payload_warn_age_exceeded', None)
            sync_packet_payload_warn_age_exceeded.append(
                -1 if _sync_payload_warn_age_exceeded is None else (1 if bool(_sync_payload_warn_age_exceeded) else 0)
            )
            sync_packet_payload_stale_drop_count.append(
                int(getattr(vs, 'sync_packet_payload_stale_drop_count', 0) or 0)
            )
            sync_packet_payload_drained_count.append(
                int(getattr(vs, 'sync_packet_payload_drained_count', 0) or 0)
            )
            sync_packet_payload_max_drained_age_ms.append(
                float(getattr(vs, 'sync_packet_payload_max_drained_age_ms', np.nan))
            )
            sync_packet_payload_selection_source.append(
                str(getattr(vs, 'sync_packet_payload_selection_source', '') or '')
            )
            _sync_payload_selection_fallback = getattr(
                vs, 'sync_packet_payload_selection_fallback_active', None
            )
            sync_packet_payload_selection_fallback_active.append(
                -1
                if _sync_payload_selection_fallback is None
                else (1 if bool(_sync_payload_selection_fallback) else 0)
            )
            sync_packet_payload_selection_fallback_reason_code.append(
                str(
                    getattr(
                        vs,
                        'sync_packet_payload_selection_fallback_reason_code',
                        '',
                    )
                    or ''
                )
            )
            sync_packet_payload_server_queue_depth_after_select.append(
                int(
                    getattr(
                        vs,
                        'sync_packet_payload_server_queue_depth_after_select',
                        0,
                    )
                    or 0
                )
            )
            sync_packet_payload_server_oldest_age_ms_after_select.append(
                float(
                    getattr(
                        vs,
                        'sync_packet_payload_server_oldest_age_ms_after_select',
                        np.nan,
                    )
                )
            )
            sync_packet_selection_result.append(
                str(getattr(vs, 'sync_packet_selection_result', '') or '')
            )
            sync_packet_join_source.append(
                str(getattr(vs, 'sync_packet_join_source', '') or '')
            )
            _sync_join_key_present = getattr(vs, 'sync_packet_join_key_present', None)
            sync_packet_join_key_present.append(
                -1 if _sync_join_key_present is None else (1 if bool(_sync_join_key_present) else 0)
            )
            sync_packet_join_failure_reason_code.append(
                str(getattr(vs, 'sync_packet_join_failure_reason_code', '') or '')
            )
            sync_packet_join_failure_side_code.append(
                str(getattr(vs, 'sync_packet_join_failure_side_code', '') or '')
            )
            sync_packet_selected_failure_contract_reason_code.append(
                str(
                    getattr(
                        vs,
                        'sync_packet_selected_failure_contract_reason_code',
                        '',
                    )
                    or ''
                )
            )
            sync_packet_selected_failure_source_stage_code.append(
                str(
                    getattr(
                        vs,
                        'sync_packet_selected_failure_source_stage_code',
                        '',
                    )
                    or ''
                )
            )
            _sync_source_key_present_camera = getattr(vs, 'sync_packet_source_key_present_camera', None)
            sync_packet_source_key_present_camera.append(
                -1
                if _sync_source_key_present_camera is None
                else (1 if bool(_sync_source_key_present_camera) else 0)
            )
            _sync_source_key_present_vehicle = getattr(vs, 'sync_packet_source_key_present_vehicle', None)
            sync_packet_source_key_present_vehicle.append(
                -1
                if _sync_source_key_present_vehicle is None
                else (1 if bool(_sync_source_key_present_vehicle) else 0)
            )
            sync_packet_selected_packet_key.append(
                str(getattr(vs, 'sync_packet_selected_packet_key', '') or '')
            )
            sync_packet_timeout_event_delta.append(
                int(getattr(vs, 'sync_packet_timeout_event_delta', 0) or 0)
            )
            _sync_coherence_pass = getattr(vs, 'sync_packet_coherence_pass', None)
            sync_packet_coherence_pass.append(
                -1 if _sync_coherence_pass is None else (1 if bool(_sync_coherence_pass) else 0)
            )
            sync_packet_coherence_reason_code.append(
                str(getattr(vs, 'sync_packet_coherence_reason_code', '') or '')
            )
            _sync_complete_but_incoherent = getattr(
                vs, 'sync_packet_complete_but_incoherent', None
            )
            sync_packet_complete_but_incoherent.append(
                -1
                if _sync_complete_but_incoherent is None
                else (1 if bool(_sync_complete_but_incoherent) else 0)
            )
            _sync_time_budget_exceeded = getattr(
                vs, 'sync_packet_front_vehicle_time_delta_budget_exceeded', None
            )
            sync_packet_front_vehicle_time_delta_budget_exceeded.append(
                -1
                if _sync_time_budget_exceeded is None
                else (1 if bool(_sync_time_budget_exceeded) else 0)
            )
            _sync_frame_budget_exceeded = getattr(
                vs, 'sync_packet_front_vehicle_frame_delta_budget_exceeded', None
            )
            sync_packet_front_vehicle_frame_delta_budget_exceeded.append(
                -1
                if _sync_frame_budget_exceeded is None
                else (1 if bool(_sync_frame_budget_exceeded) else 0)
            )
            _sync_join_wait_budget_exceeded = getattr(
                vs, 'sync_packet_join_wait_budget_exceeded', None
            )
            sync_packet_join_wait_budget_exceeded.append(
                -1
                if _sync_join_wait_budget_exceeded is None
                else (1 if bool(_sync_join_wait_budget_exceeded) else 0)
            )
            _sync_component_age_budget_exceeded = getattr(
                vs, 'sync_packet_component_age_budget_exceeded', None
            )
            sync_packet_component_age_budget_exceeded.append(
                -1
                if _sync_component_age_budget_exceeded is None
                else (1 if bool(_sync_component_age_budget_exceeded) else 0)
            )
            sync_packet_source_context_queue_depth.append(
                int(getattr(vs, 'sync_packet_source_context_queue_depth', 0) or 0)
            )
            sync_packet_source_context_dropped_stale_count.append(
                int(
                    getattr(vs, 'sync_packet_source_context_dropped_stale_count', 0) or 0
                )
            )
            sync_packet_source_context_missing_count.append(
                int(getattr(vs, 'sync_packet_source_context_missing_count', 0) or 0)
            )
            sync_packet_source_context_frame_delta.append(
                float(getattr(vs, 'sync_packet_source_context_frame_delta', np.nan))
            )
            sync_packet_source_context_time_delta_ms.append(
                float(getattr(vs, 'sync_packet_source_context_time_delta_ms', np.nan))
            )
            sync_packet_source_bundle_close_reason.append(
                str(getattr(vs, 'sync_packet_source_bundle_close_reason', '') or '')
            )
            sync_packet_source_bundle_deadline_ms.append(
                float(getattr(vs, 'sync_packet_source_bundle_deadline_ms', np.nan))
            )
            sync_packet_source_bundle_age_ms.append(
                float(getattr(vs, 'sync_packet_source_bundle_age_ms', np.nan))
            )
            sync_packet_source_bundle_inflight_count.append(
                int(getattr(vs, 'sync_packet_source_bundle_inflight_count', 0) or 0)
            )
            _sync_source_bundle_vehicle_state_built = getattr(
                vs, 'sync_packet_source_bundle_vehicle_state_built', None
            )
            sync_packet_source_bundle_vehicle_state_built.append(
                -1
                if _sync_source_bundle_vehicle_state_built is None
                else (1 if bool(_sync_source_bundle_vehicle_state_built) else 0)
            )
            _sync_source_bundle_vehicle_state_enqueued = getattr(
                vs, 'sync_packet_source_bundle_vehicle_state_enqueued', None
            )
            sync_packet_source_bundle_vehicle_state_enqueued.append(
                -1
                if _sync_source_bundle_vehicle_state_enqueued is None
                else (1 if bool(_sync_source_bundle_vehicle_state_enqueued) else 0)
            )
            _sync_source_bundle_vehicle_state_sent = getattr(
                vs, 'sync_packet_source_bundle_vehicle_state_sent', None
            )
            sync_packet_source_bundle_vehicle_state_sent.append(
                -1
                if _sync_source_bundle_vehicle_state_sent is None
                else (1 if bool(_sync_source_bundle_vehicle_state_sent) else 0)
            )
            _sync_source_bundle_camera_requested = getattr(
                vs, 'sync_packet_source_bundle_camera_requested', None
            )
            sync_packet_source_bundle_camera_requested.append(
                -1
                if _sync_source_bundle_camera_requested is None
                else (1 if bool(_sync_source_bundle_camera_requested) else 0)
            )
            _sync_source_camera_request_attempted = getattr(
                vs, 'sync_packet_source_camera_request_attempted', None
            )
            sync_packet_source_camera_request_attempted.append(
                -1
                if _sync_source_camera_request_attempted is None
                else (1 if bool(_sync_source_camera_request_attempted) else 0)
            )
            _sync_source_camera_request_accepted = getattr(
                vs, 'sync_packet_source_camera_request_accepted', None
            )
            sync_packet_source_camera_request_accepted.append(
                -1
                if _sync_source_camera_request_accepted is None
                else (1 if bool(_sync_source_camera_request_accepted) else 0)
            )
            sync_packet_source_camera_request_rejected_reason.append(
                str(
                    getattr(
                        vs, 'sync_packet_source_camera_request_rejected_reason', ''
                    )
                    or ''
                )
            )
            sync_packet_source_camera_request_skipped_reason.append(
                str(
                    getattr(
                        vs, 'sync_packet_source_camera_request_skipped_reason', ''
                    )
                    or ''
                )
            )
            sync_packet_source_camera_request_disposition_code.append(
                str(
                    getattr(
                        vs, 'sync_packet_source_camera_request_disposition_code', ''
                    )
                    or ''
                )
            )
            sync_packet_source_camera_request_attempt_age_ms.append(
                float(
                    getattr(
                        vs, 'sync_packet_source_camera_request_attempt_age_ms', np.nan
                    )
                )
            )
            sync_packet_source_camera_request_accept_age_ms.append(
                float(
                    getattr(
                        vs, 'sync_packet_source_camera_request_accept_age_ms', np.nan
                    )
                )
            )
            sync_packet_source_camera_request_queue_depth.append(
                int(
                    getattr(vs, 'sync_packet_source_camera_request_queue_depth', 0)
                    or 0
                )
            )
            _sync_source_bundle_active_transport_eligible = getattr(
                vs, 'sync_packet_source_bundle_active_transport_eligible', None
            )
            sync_packet_source_bundle_active_transport_eligible.append(
                -1
                if _sync_source_bundle_active_transport_eligible is None
                else (1 if bool(_sync_source_bundle_active_transport_eligible) else 0)
            )
            _sync_source_bundle_debug_unbundled_capture = getattr(
                vs, 'sync_packet_source_bundle_debug_unbundled_capture', None
            )
            sync_packet_source_bundle_debug_unbundled_capture.append(
                -1
                if _sync_source_bundle_debug_unbundled_capture is None
                else (1 if bool(_sync_source_bundle_debug_unbundled_capture) else 0)
            )
            sync_packet_camera_capture_contract_reason.append(
                str(getattr(vs, 'sync_packet_camera_capture_contract_reason', '') or '')
            )
            _sync_source_bundle_camera_sent = getattr(
                vs, 'sync_packet_source_bundle_camera_sent', None
            )
            sync_packet_source_bundle_camera_sent.append(
                -1
                if _sync_source_bundle_camera_sent is None
                else (1 if bool(_sync_source_bundle_camera_sent) else 0)
            )
            _sync_source_bundle_aborted_before_vehicle_send = getattr(
                vs, 'sync_packet_source_bundle_aborted_before_vehicle_send', None
            )
            sync_packet_source_bundle_aborted_before_vehicle_send.append(
                -1
                if _sync_source_bundle_aborted_before_vehicle_send is None
                else (1 if bool(_sync_source_bundle_aborted_before_vehicle_send) else 0)
            )
            sync_packet_source_bundle_abort_reason.append(
                str(getattr(vs, 'sync_packet_source_bundle_abort_reason', '') or '')
            )
            _sync_source_vehicle_send_blocked_by_camera_request = getattr(
                vs, 'sync_packet_source_vehicle_send_blocked_by_camera_request', None
            )
            sync_packet_source_vehicle_send_blocked_by_camera_request.append(
                -1
                if _sync_source_vehicle_send_blocked_by_camera_request is None
                else (1 if bool(_sync_source_vehicle_send_blocked_by_camera_request) else 0)
            )
            _sync_source_bundle_superseded_before_send = getattr(
                vs, 'sync_packet_source_bundle_superseded_before_send', None
            )
            sync_packet_source_bundle_superseded_before_send.append(
                -1
                if _sync_source_bundle_superseded_before_send is None
                else (1 if bool(_sync_source_bundle_superseded_before_send) else 0)
            )
            sync_packet_active_camera_excluded_event_delta.append(
                int(getattr(vs, 'sync_packet_active_camera_excluded_event_delta', 0) or 0)
            )
            sync_packet_active_camera_excluded_reason_code.append(
                str(getattr(vs, 'sync_packet_active_camera_excluded_reason_code', '') or '')
            )
            sync_packet_unbundled_camera_entered_active_path_event_delta.append(
                int(
                    getattr(
                        vs,
                        'sync_packet_unbundled_camera_entered_active_path_event_delta',
                        0,
                    )
                    or 0
                )
            )
            sync_packet_join_wait_ms.append(
                float(getattr(vs, 'sync_packet_join_wait_ms', np.nan))
            )
            sync_packet_key_match_count.append(
                int(getattr(vs, 'sync_packet_key_match_count', 0) or 0)
            )
            sync_packet_unity_fallback_count.append(
                int(getattr(vs, 'sync_packet_unity_fallback_count', 0) or 0)
            )
            sync_packet_superseded_camera_count.append(
                int(getattr(vs, 'sync_packet_superseded_camera_count', 0) or 0)
            )
            sync_packet_superseded_vehicle_count.append(
                int(getattr(vs, 'sync_packet_superseded_vehicle_count', 0) or 0)
            )
            sync_packet_packet_superseded_camera_count.append(
                int(getattr(vs, 'sync_packet_packet_superseded_camera_count', 0) or 0)
            )
            sync_packet_packet_superseded_vehicle_count.append(
                int(getattr(vs, 'sync_packet_packet_superseded_vehicle_count', 0) or 0)
            )
            sync_front_age_ms.append(float(getattr(vs, 'sync_front_age_ms', np.nan)))
            sync_vehicle_age_ms.append(float(getattr(vs, 'sync_vehicle_age_ms', np.nan)))
            sync_front_vehicle_frame_delta.append(
                float(getattr(vs, 'sync_front_vehicle_frame_delta', np.nan))
            )
            sync_front_vehicle_time_delta_ms.append(
                float(getattr(vs, 'sync_front_vehicle_time_delta_ms', np.nan))
            )
            _sync_missing_front = getattr(vs, 'sync_packet_missing_front', None)
            sync_packet_missing_front.append(
                -1 if _sync_missing_front is None else (1 if bool(_sync_missing_front) else 0)
            )
            _sync_missing_vehicle = getattr(vs, 'sync_packet_missing_vehicle', None)
            sync_packet_missing_vehicle.append(
                -1 if _sync_missing_vehicle is None else (1 if bool(_sync_missing_vehicle) else 0)
            )
            # NEW: Debug fields for diagnosing ground truth offset issues
            road_center_at_car_x.append(getattr(vs, 'road_center_at_car_x', 0.0))
            road_center_at_car_y.append(getattr(vs, 'road_center_at_car_y', 0.0))
            road_center_at_car_z.append(getattr(vs, 'road_center_at_car_z', 0.0))
            road_center_at_lookahead_x.append(getattr(vs, 'road_center_at_lookahead_x', 0.0))
            road_center_at_lookahead_y.append(getattr(vs, 'road_center_at_lookahead_y', 0.0))
            road_center_at_lookahead_z.append(getattr(vs, 'road_center_at_lookahead_z', 0.0))
            road_center_reference_t.append(getattr(vs, 'road_center_reference_t', 0.0))
            road_frame_lateral_offset.append(getattr(vs, 'road_frame_lateral_offset', 0.0))
            road_heading_deg.append(getattr(vs, 'road_heading_deg', 0.0))
            car_heading_deg.append(getattr(vs, 'car_heading_deg', 0.0))
            heading_delta_deg.append(getattr(vs, 'heading_delta_deg', 0.0))
            road_frame_lane_center_offset.append(getattr(vs, 'road_frame_lane_center_offset', 0.0))
            road_frame_lane_center_error.append(getattr(vs, 'road_frame_lane_center_error', 0.0))
            vehicle_frame_lookahead_offset.append(getattr(vs, 'vehicle_frame_lookahead_offset', 0.0))
            gt_rotation_debug_valid.append(
                1 if getattr(vs, 'gt_rotation_debug_valid', getattr(vs, 'gtRotationDebugValid', False)) else 0
            )
            gt_rotation_used_road_frame.append(
                1 if getattr(vs, 'gt_rotation_used_road_frame', getattr(vs, 'gtRotationUsedRoadFrame', False)) else 0
            )
            gt_rotation_rejected_road_frame_hop.append(
                1 if getattr(vs, 'gt_rotation_rejected_road_frame_hop', getattr(vs, 'gtRotationRejectedRoadFrameHop', False)) else 0
            )
            gt_rotation_reference_heading_deg.append(
                getattr(vs, 'gt_rotation_reference_heading_deg', getattr(vs, 'gtRotationReferenceHeadingDeg', 0.0))
            )
            gt_rotation_road_frame_heading_deg.append(
                getattr(vs, 'gt_rotation_road_frame_heading_deg', getattr(vs, 'gtRotationRoadFrameHeadingDeg', 0.0))
            )
            gt_rotation_input_heading_deg.append(
                getattr(vs, 'gt_rotation_input_heading_deg', getattr(vs, 'gtRotationInputHeadingDeg', 0.0))
            )
            gt_rotation_road_vs_ref_delta_deg.append(
                getattr(vs, 'gt_rotation_road_vs_ref_delta_deg', getattr(vs, 'gtRotationRoadVsRefDeltaDeg', 0.0))
            )
            gt_rotation_applied_delta_deg.append(
                getattr(vs, 'gt_rotation_applied_delta_deg', getattr(vs, 'gtRotationAppliedDeltaDeg', 0.0))
            )
            # Debug: Log first few frames to see what we're getting
            if len(camera_8m_screen_y) <= 3:
                logger.debug(f"[RECORDER] Frame {len(camera_8m_screen_y)-1}: camera_8m_screen_y = {cam_value} (from VehicleState)")
        
        if positions:
            current_size = self.h5_file["vehicle/timestamps"].shape[0]
            new_size = current_size + len(positions)
            
            # Resize all vehicle datasets
            _WHEEL_4_KEYS = {
                "wheel_sideways_slip", "wheel_forward_slip", "wheel_contact_force",
                "wheel_rpm", "wheel_sprung_mass", "wheel_contact_normal_y",
                "lane_traffic_leader_gap_m", "lane_traffic_leader_speed_mps", "lane_traffic_follower_gap_m", "lane_traffic_follower_speed_mps", "lane_traffic_leader_desired_speed_mps", "lane_traffic_follower_desired_speed_mps",
            }
            for key in ["timestamps", "position", "rotation", "velocity",
                       "angular_velocity", "speed", "speed_limit", "speed_limit_preview",
                       "speed_limit_preview_distance", "speed_limit_preview_min_distance",
                       "speed_limit_preview_mid", "speed_limit_preview_mid_distance",
                       "speed_limit_preview_mid_min_distance", "speed_limit_preview_long",
                       "speed_limit_preview_long_distance",
                       "speed_limit_preview_long_min_distance",
                       "radar_fwd_detected", "radar_fwd_distance_m",
                       "radar_fwd_range_rate_mps", "radar_fwd_snr",
                       "radar_fwd_candidate_present", "radar_fwd_reject_reason",
                       "radar_fwd_target_azimuth_deg",
                       "radar_fwd_target_heading_delta_deg",
                       "radar_fwd_target_same_lane_confidence",
                       "radar_fwd_target_lane_offset_m",
                       "radar_fwd_target_lane_index",
                       "radar_fwd_target_speed_mps",
                       "radar_fwd_target_arc_distance_m",
                       "radar_fwd_association_eligible",
                       "radar_fwd_track_active",
                       "radar_fwd_track_source",
                       "radar_fwd_track_age_ms",
                       "radar_fwd_track_confidence",
                       "radar_fwd_track_hold_reason",
                       "radar_fwd_track_drop_reason",
                       "lead_collision_detected", "lead_collision_override_active",
                       "acc_active", "acc_target_gap_m", "acc_gap_error_m", "acc_ttc_s",
                       "acc_state_code", "acc_target_speed_mps", "acc_request_estop",
                       "acc_safety_mode_code", "acc_idm_dynamic_gap_m",
                       "acc_idm_equilibrium_gap_m", "acc_idm_accel_mps2",
                       "acc_lead_speed_estimate_mps", "acc_closure_reserve_mps",
                       "acc_convergence_mode", "acc_detection_stable_frames",
                       "acc_recent_detection_loss", "acc_detection_loss_event_delta",
                       "acc_no_detect_run_length",
                       "pitch_rad", "roll_rad", "road_grade",
                       "wheel_sideways_slip", "wheel_forward_slip", "wheel_contact_force",
                       "wheel_rpm", "wheel_sprung_mass", "wheel_contact_normal_y",
                       "lane_traffic_leader_gap_m", "lane_traffic_leader_speed_mps", "lane_traffic_follower_gap_m", "lane_traffic_follower_speed_mps", "lane_traffic_leader_desired_speed_mps", "lane_traffic_follower_desired_speed_mps", "lane_traffic_desired_speed_schema", "traffic_actor_reaction", "traffic_actor_speed_mps", "traffic_actor_desired_speed_mps", "traffic_actor_idm_accel_mps2", "traffic_actor_leader_gap_m", "traffic_actor_leader_kind", "traffic_actor_station_m",
                       "wheel_steer_angle_actual",
                       "chassis_ground_min_clearance_m",
                       "chassis_ground_effective_min_clearance_m",
                       "chassis_ground_clearance_m",
                       "chassis_ground_penetration_m",
                       "chassis_ground_contact",
                       "wheel_grounded_count",
                       "wheel_colliders_ready",
                       "force_fallback_active",
                      "steering_angle", "steering_angle_actual", "max_steer_angle_deg_at_speed",
                      "steering_input", "desired_steer_angle",
                       "motor_torque", "brake_torque", "brake_accel_applied_mps2", "throttle_effective",
                       "speed_clamp_active", "road_heading_centered_tangent", "path_curvature_horizontal_projection", "gt_station_projection_traffic", "gt_station_projection_ego", "traffic_vehicle_typed_visuals", "gt_station_m", "spawn_at_ride_height", "chassis_collision_impulse_max_ns", "ego_initial_speed_mps", "course_delta_deg", "body_slip_deg", "speed_clamp_cut_mps", "tyre_substeps", "camera_8m_screen_y",
                       "camera_lookahead_screen_y", "ground_truth_lookahead_distance",
                       "right_lane_fiducials_point_count", "right_lane_fiducials_horizon_meters",
                       "right_lane_fiducials_spacing_meters", "right_lane_fiducials_enabled",
                       "ego_applied_indication_json", "response_departure_experiment_json", "response_qualification_json", "response_operating_support_json", "traffic_driver_response_observation_json", "traffic_driver_response_audit_json",
                       "native_body_motion_json", "physics_clock_json", "command_trace_events_json", "control_client_events_json", "unity_time", "unity_frame_count", "unity_delta_time",
                       "unity_smooth_delta_time", "unity_unscaled_delta_time",
                       "unity_time_scale"]:
                if key in ACTOR_FIELDS:
                    continue  # independently sized actor datasets are written as one batch
                if key in _WHEEL_4_KEYS:
                    self.h5_file[f"vehicle/{key}"].resize((new_size, 4))
                elif key in ("position", "velocity", "angular_velocity"):
                    self.h5_file[f"vehicle/{key}"].resize((new_size, 3))
                elif key == "rotation":
                    self.h5_file[f"vehicle/{key}"].resize((new_size, 4))
                else:
                    self.h5_file[f"vehicle/{key}"].resize((new_size,))
            
            # Write data
            self.h5_file["vehicle/timestamps"][current_size:] = timestamps
            self.h5_file["vehicle/position"][current_size:] = positions
            self.h5_file["vehicle/rotation"][current_size:] = rotations
            self.h5_file["vehicle/velocity"][current_size:] = velocities
            self.h5_file["vehicle/angular_velocity"][current_size:] = angular_velocities
            self.h5_file["vehicle/speed"][current_size:] = speeds
            self.h5_file["vehicle/speed_limit"][current_size:] = speed_limits
            self.h5_file["vehicle/speed_limit_preview"][current_size:] = speed_limit_previews
            self.h5_file["vehicle/speed_limit_preview_distance"][current_size:] = speed_limit_preview_distances
            self.h5_file["vehicle/speed_limit_preview_min_distance"][current_size:] = (
                speed_limit_preview_min_distances
            )
            self.h5_file["vehicle/speed_limit_preview_mid"][current_size:] = speed_limit_preview_mid
            self.h5_file["vehicle/speed_limit_preview_mid_distance"][current_size:] = (
                speed_limit_preview_mid_distances
            )
            self.h5_file["vehicle/speed_limit_preview_mid_min_distance"][current_size:] = (
                speed_limit_preview_mid_min_distances
            )
            self.h5_file["vehicle/speed_limit_preview_long"][current_size:] = speed_limit_preview_long
            self.h5_file["vehicle/speed_limit_preview_long_distance"][current_size:] = (
                speed_limit_preview_long_distances
            )
            self.h5_file["vehicle/speed_limit_preview_long_min_distance"][current_size:] = (
                speed_limit_preview_long_min_distances
            )
            self.h5_file["vehicle/radar_fwd_detected"][current_size:]       = np.array(radar_fwd_detected_list, dtype=np.float32)
            self.h5_file["vehicle/radar_fwd_distance_m"][current_size:]     = np.array(radar_fwd_distance_m_list, dtype=np.float32)
            self.h5_file["vehicle/radar_fwd_range_rate_mps"][current_size:] = np.array(radar_fwd_range_rate_mps_list, dtype=np.float32)
            self.h5_file["vehicle/radar_fwd_snr"][current_size:]            = np.array(radar_fwd_snr_list, dtype=np.float32)
            self.h5_file["vehicle/radar_fwd_candidate_present"][current_size:] = np.array(
                radar_fwd_candidate_present_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_reject_reason"][current_size:] = np.array(
                radar_fwd_reject_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["vehicle/radar_fwd_target_azimuth_deg"][current_size:] = np.array(
                radar_fwd_target_azimuth_deg_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_target_heading_delta_deg"][current_size:] = np.array(
                radar_fwd_target_heading_delta_deg_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_target_same_lane_confidence"][current_size:] = np.array(
                radar_fwd_target_same_lane_confidence_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_target_lane_offset_m"][current_size:] = np.array(
                radar_fwd_target_lane_offset_m_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_target_lane_index"][current_size:] = np.array(radar_fwd_target_lane_index_list, dtype=np.int8)
            self.h5_file["vehicle/radar_fwd_target_speed_mps"][current_size:] = np.array(radar_fwd_target_speed_mps_list, dtype=np.float32)
            self.h5_file["vehicle/radar_fwd_target_arc_distance_m"][current_size:] = np.array(
                radar_fwd_target_arc_distance_m_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_association_eligible"][current_size:] = np.array(
                radar_fwd_association_eligible_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_track_active"][current_size:] = np.array(
                radar_fwd_track_active_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_track_source"][current_size:] = np.array(
                radar_fwd_track_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["vehicle/radar_fwd_track_age_ms"][current_size:] = np.array(
                radar_fwd_track_age_ms_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_track_confidence"][current_size:] = np.array(
                radar_fwd_track_confidence_list, dtype=np.float32
            )
            self.h5_file["vehicle/radar_fwd_track_hold_reason"][current_size:] = np.array(
                radar_fwd_track_hold_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["vehicle/radar_fwd_track_drop_reason"][current_size:] = np.array(
                radar_fwd_track_drop_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["vehicle/lead_collision_detected"][current_size:]  = np.array(lead_collision_detected_list, dtype=np.int8)
            self.h5_file["vehicle/lead_collision_override_active"][current_size:] = np.array(
                lead_collision_override_active_list, dtype=np.int8
            )
            self.h5_file["vehicle/acc_active"][current_size:]               = np.array(acc_active_list, dtype=np.float32)
            self.h5_file["vehicle/acc_target_gap_m"][current_size:]         = np.array(acc_target_gap_m_list, dtype=np.float32)
            self.h5_file["vehicle/acc_gap_error_m"][current_size:]          = np.array(acc_gap_error_m_list, dtype=np.float32)
            self.h5_file["vehicle/acc_ttc_s"][current_size:]                = np.array(acc_ttc_s_list, dtype=np.float32)
            self.h5_file["vehicle/acc_state_code"][current_size:]           = np.array(
                acc_state_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["vehicle/acc_target_speed_mps"][current_size:]     = np.array(acc_target_speed_mps_list, dtype=np.float32)
            self.h5_file["vehicle/acc_request_estop"][current_size:]        = np.array(acc_request_estop_list, dtype=np.int8)
            self.h5_file["vehicle/acc_safety_mode_code"][current_size:]     = np.array(
                acc_safety_mode_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["vehicle/acc_idm_dynamic_gap_m"][current_size:]    = np.array(acc_idm_dynamic_gap_m_list, dtype=np.float32)
            self.h5_file["vehicle/acc_idm_equilibrium_gap_m"][current_size:] = np.array(acc_idm_equilibrium_gap_m_list, dtype=np.float32)
            self.h5_file["vehicle/acc_idm_accel_mps2"][current_size:]       = np.array(acc_idm_accel_mps2_list, dtype=np.float32)
            self.h5_file["vehicle/acc_lead_speed_estimate_mps"][current_size:] = np.array(acc_lead_speed_estimate_mps_list, dtype=np.float32)
            self.h5_file["vehicle/acc_closure_reserve_mps"][current_size:]  = np.array(acc_closure_reserve_mps_list, dtype=np.float32)
            self.h5_file["vehicle/acc_convergence_mode"][current_size:]     = np.array(
                acc_convergence_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=48),
            )
            self.h5_file["vehicle/acc_detection_stable_frames"][current_size:] = np.array(acc_detection_stable_frames_list, dtype=np.float32)
            self.h5_file["vehicle/acc_recent_detection_loss"][current_size:] = np.array(acc_recent_detection_loss_list, dtype=np.int8)
            self.h5_file["vehicle/acc_detection_loss_event_delta"][current_size:] = np.array(acc_detection_loss_event_delta_list, dtype=np.float32)
            self.h5_file["vehicle/acc_no_detect_run_length"][current_size:] = np.array(acc_no_detect_run_length_list, dtype=np.float32)
            self.h5_file["vehicle/pitch_rad"][current_size:] = np.array(
                pitch_rad_list, dtype=np.float32
            )
            self.h5_file["vehicle/roll_rad"][current_size:] = np.array(
                roll_rad_list, dtype=np.float32
            )
            self.h5_file["vehicle/road_grade"][current_size:] = np.array(
                road_grade_list, dtype=np.float32
            )
            self.h5_file["vehicle/wheel_sideways_slip"][current_size:] = np.array(
                wheel_sideways_slip_list, dtype=np.float32
            )
            self.h5_file["vehicle/wheel_forward_slip"][current_size:] = np.array(
                wheel_forward_slip_list, dtype=np.float32
            )
            self.h5_file["vehicle/wheel_contact_force"][current_size:] = np.array(
                wheel_contact_force_list, dtype=np.float32
            )
            self.h5_file["vehicle/lane_traffic_leader_gap_m"][current_size:] = np.array(lane_traffic_leader_gap_m_list, dtype=np.float32)
            self.h5_file["vehicle/lane_traffic_leader_speed_mps"][current_size:] = np.array(lane_traffic_leader_speed_mps_list, dtype=np.float32)
            self.h5_file["vehicle/lane_traffic_follower_gap_m"][current_size:] = np.array(lane_traffic_follower_gap_m_list, dtype=np.float32)
            self.h5_file["vehicle/lane_traffic_follower_speed_mps"][current_size:] = np.array(lane_traffic_follower_speed_mps_list, dtype=np.float32)
            self.h5_file["vehicle/lane_traffic_desired_speed_schema"][current_size:] = np.array(lane_traffic_desired_speed_schema_list, dtype=np.int32)
            self.h5_file["vehicle/lane_traffic_leader_desired_speed_mps"][current_size:] = np.array(lane_traffic_leader_desired_speed_mps_list, dtype=np.float32)
            self.h5_file["vehicle/lane_traffic_follower_desired_speed_mps"][current_size:] = np.array(lane_traffic_follower_desired_speed_mps_list, dtype=np.float32)
            write_actor_batch(self.h5_file["vehicle"], {
                "traffic_actor_reaction": traffic_actor_reaction_list,
                "traffic_actor_speed_mps": traffic_actor_speed_mps_list,
                "traffic_actor_desired_speed_mps": traffic_actor_desired_speed_mps_list,
                "traffic_actor_idm_accel_mps2": traffic_actor_idm_accel_mps2_list,
                "traffic_actor_leader_gap_m": traffic_actor_leader_gap_m_list,
                "traffic_actor_leader_kind": traffic_actor_leader_kind_list,
                "traffic_actor_station_m": traffic_actor_station_m_list,
            }, current_size)
            self.h5_file["vehicle/wheel_rpm"][current_size:] = np.array(
                wheel_rpm_list, dtype=np.float32
            )
            self.h5_file["vehicle/wheel_sprung_mass"][current_size:] = np.array(
                wheel_sprung_mass_list, dtype=np.float32
            )
            self.h5_file["vehicle/wheel_contact_normal_y"][current_size:] = np.array(
                wheel_contact_normal_y_list, dtype=np.float32
            )
            self.h5_file["vehicle/wheel_steer_angle_actual"][current_size:] = np.array(
                wheel_steer_angle_actual_list, dtype=np.float32
            )
            self.h5_file["vehicle/chassis_ground_min_clearance_m"][current_size:] = np.array(
                chassis_ground_min_clearance_m, dtype=np.float32
            )
            self.h5_file["vehicle/chassis_ground_effective_min_clearance_m"][current_size:] = np.array(
                chassis_ground_effective_min_clearance_m, dtype=np.float32
            )
            self.h5_file["vehicle/chassis_ground_clearance_m"][current_size:] = np.array(
                chassis_ground_clearance_m, dtype=np.float32
            )
            self.h5_file["vehicle/chassis_ground_penetration_m"][current_size:] = np.array(
                chassis_ground_penetration_m, dtype=np.float32
            )
            self.h5_file["vehicle/chassis_ground_contact"][current_size:] = np.array(
                chassis_ground_contact, dtype=np.int8
            )
            self.h5_file["vehicle/wheel_grounded_count"][current_size:] = np.array(
                wheel_grounded_count, dtype=np.int8
            )
            self.h5_file["vehicle/wheel_colliders_ready"][current_size:] = np.array(
                wheel_colliders_ready, dtype=np.int8
            )
            self.h5_file["vehicle/force_fallback_active"][current_size:] = np.array(
                force_fallback_active, dtype=np.int8
            )
            self.h5_file["vehicle/steering_angle"][current_size:] = steering_angles
            self.h5_file["vehicle/steering_angle_actual"][current_size:] = steering_angles_actual
            self.h5_file["vehicle/max_steer_angle_deg_at_speed"][current_size:] = max_steer_angles_deg_at_speed
            self.h5_file["vehicle/steering_input"][current_size:] = steering_inputs
            self.h5_file["vehicle/desired_steer_angle"][current_size:] = desired_steer_angles
            self.h5_file["vehicle/motor_torque"][current_size:] = motor_torques
            self.h5_file["vehicle/brake_torque"][current_size:] = brake_torques
            self.h5_file["vehicle/brake_accel_applied_mps2"][current_size:] = brake_accels_applied
            self.h5_file["vehicle/throttle_effective"][current_size:] = throttle_effectives
            self.h5_file["vehicle/speed_clamp_active"][current_size:] = speed_clamp_actives
            self.h5_file["vehicle/road_heading_centered_tangent"][current_size:] = road_heading_centered_tangents
            self.h5_file["vehicle/path_curvature_horizontal_projection"][current_size:] = path_curvature_horizontal_projections
            self.h5_file["vehicle/course_delta_deg"][current_size:] = course_delta_degs
            self.h5_file["vehicle/gt_station_projection_traffic"][current_size:] = gt_station_projection_traffics
            self.h5_file["vehicle/gt_station_projection_ego"][current_size:] = gt_station_projection_egos
            self.h5_file["vehicle/traffic_vehicle_typed_visuals"][current_size:] = traffic_vehicle_typed_visuals_list
            self.h5_file["vehicle/gt_station_m"][current_size:] = gt_station_ms
            self.h5_file["vehicle/spawn_at_ride_height"][current_size:] = spawn_at_ride_heights
            self.h5_file["vehicle/chassis_collision_impulse_max_ns"][current_size:] = chassis_collision_impulse_max_nss
            self.h5_file["vehicle/ego_initial_speed_mps"][current_size:] = ego_initial_speed_mpss
            self.h5_file["vehicle/body_slip_deg"][current_size:] = body_slip_degs
            self.h5_file["vehicle/speed_clamp_cut_mps"][current_size:] = speed_clamp_cuts
            self.h5_file["vehicle/tyre_substeps"][current_size:] = tyre_substeps_list
            self.h5_file["vehicle/unity_time"][current_size:] = np.array(unity_times, dtype=np.float64)
            self.h5_file["vehicle/physics_clock_json"][current_size:] = vehicle_physics_clocks
            self.h5_file["vehicle/native_body_motion_json"][current_size:] = native_body_motions
            self.h5_file["vehicle/ego_applied_indication_json"][current_size:] = applied_indications
            self.h5_file["vehicle/response_departure_experiment_json"][current_size:] = departure_experiments
            self.h5_file["vehicle/response_qualification_json"][current_size:] = response_qualifications
            self.h5_file["vehicle/response_operating_support_json"][current_size:] = response_operating_support
            self.h5_file["vehicle/traffic_driver_response_observation_json"][current_size:] = driver_response_observations
            self.h5_file["vehicle/traffic_driver_response_audit_json"][current_size:] = driver_response_audits
            self.h5_file["vehicle/command_trace_events_json"][current_size:] = command_trace_batches
            self.h5_file["vehicle/control_client_events_json"][current_size:] = control_client_batches
            self.h5_file["vehicle/unity_frame_count"][current_size:] = np.array(unity_frame_counts, dtype=np.int32)
            self.h5_file["vehicle/unity_delta_time"][current_size:] = np.array(unity_delta_times, dtype=np.float32)
            self.h5_file["vehicle/unity_smooth_delta_time"][current_size:] = np.array(unity_smooth_delta_times, dtype=np.float32)
            self.h5_file["vehicle/unity_unscaled_delta_time"][current_size:] = np.array(unity_unscaled_delta_times, dtype=np.float32)
            self.h5_file["vehicle/unity_time_scale"][current_size:] = np.array(unity_time_scales, dtype=np.float32)
            self.h5_file["vehicle/right_lane_fiducials_point_count"][current_size:] = np.array(
                right_lane_fiducials_point_count, dtype=np.int32
            )
            self.h5_file["vehicle/right_lane_fiducials_horizon_meters"][current_size:] = np.array(
                right_lane_fiducials_horizon_meters, dtype=np.float32
            )
            self.h5_file["vehicle/right_lane_fiducials_spacing_meters"][current_size:] = np.array(
                right_lane_fiducials_spacing_meters, dtype=np.float32
            )
            self.h5_file["vehicle/right_lane_fiducials_enabled"][current_size:] = np.array(
                right_lane_fiducials_enabled, dtype=np.int8
            )
            self.h5_file["vehicle/oracle_trajectory_world_xyz"].resize((new_size,))
            self.h5_file["vehicle/oracle_trajectory_screen_xy"].resize((new_size,))
            self.h5_file["vehicle/right_lane_fiducials_vehicle_xy"].resize((new_size,))
            self.h5_file["vehicle/right_lane_fiducials_vehicle_true_xy"].resize((new_size,))
            self.h5_file["vehicle/right_lane_fiducials_vehicle_monotonic_xy"].resize((new_size,))
            self.h5_file["vehicle/right_lane_fiducials_world_xyz"].resize((new_size,))
            self.h5_file["vehicle/right_lane_fiducials_screen_xy"].resize((new_size,))
            for i in range(len(positions)):
                self.h5_file["vehicle/oracle_trajectory_world_xyz"][current_size + i] = (
                    oracle_trajectory_world_xyz[i]
                )
                self.h5_file["vehicle/oracle_trajectory_screen_xy"][current_size + i] = (
                    oracle_trajectory_screen_xy[i]
                )
                self.h5_file["vehicle/right_lane_fiducials_vehicle_xy"][current_size + i] = (
                    right_lane_fiducials_vehicle_xy[i]
                )
                self.h5_file["vehicle/right_lane_fiducials_vehicle_true_xy"][current_size + i] = (
                    right_lane_fiducials_vehicle_true_xy[i]
                )
                self.h5_file["vehicle/right_lane_fiducials_vehicle_monotonic_xy"][current_size + i] = (
                    right_lane_fiducials_vehicle_monotonic_xy[i]
                )
                self.h5_file["vehicle/right_lane_fiducials_world_xyz"][current_size + i] = (
                    right_lane_fiducials_world_xyz[i]
                )
                self.h5_file["vehicle/right_lane_fiducials_screen_xy"][current_size + i] = (
                    right_lane_fiducials_screen_xy[i]
                )
            
            # Write ground truth data
            # CRITICAL: Wrap in try-except to prevent errors from blocking camera_8m_screen_y write
            try:
                if gt_left_lane_line_x and len(gt_left_lane_line_x) > 0:
                    # CRITICAL: Ensure all ground truth arrays have the same length
                    expected_len = len(gt_left_lane_line_x)
                    if (len(gt_right_lane_line_x) != expected_len or 
                        len(gt_lane_center_x) != expected_len or
                        len(gt_lane_center_x_at_car) != expected_len or
                        len(gt_selected_lane_index) != expected_len or
                        len(gt_ego_lane_index) != expected_len or
                        len(gt_lane_selection_source) != expected_len or
                        len(gt_lane_selection_reason) != expected_len or
                        len(gt_lane_selection_matches_ego) != expected_len or
                        len(gt_ego_lane_center_x_at_car) != expected_len or
                        len(gt_selected_lane_center_offset_road_frame) != expected_len or
                        len(gt_selected_lane_cross_track_road_frame_at_car) != expected_len or
                        len(gt_ego_lane_center_offset_road_frame) != expected_len or
                        len(gt_ego_lane_cross_track_road_frame_at_car) != expected_len or
                        len(gt_path_curvature) != expected_len or
                        len(gt_desired_heading) != expected_len):
                        logger.warning(f"[RECORDER] Ground truth array length mismatch: "
                                     f"left={len(gt_left_lane_line_x)}, right={len(gt_right_lane_line_x)}, "
                                     f"center={len(gt_lane_center_x)}, at_car={len(gt_lane_center_x_at_car)}, "
                                     f"selected_lane_index={len(gt_selected_lane_index)}, ego_lane_index={len(gt_ego_lane_index)}, "
                                     f"selection_source={len(gt_lane_selection_source)}, selection_reason={len(gt_lane_selection_reason)}, "
                                     f"selection_matches_ego={len(gt_lane_selection_matches_ego)}, ego_center_at_car={len(gt_ego_lane_center_x_at_car)}, "
                                     f"selected_center_offset={len(gt_selected_lane_center_offset_road_frame)}, "
                                     f"selected_cross_track={len(gt_selected_lane_cross_track_road_frame_at_car)}, "
                                     f"ego_center_offset={len(gt_ego_lane_center_offset_road_frame)}, "
                                     f"ego_cross_track={len(gt_ego_lane_cross_track_road_frame_at_car)}, "
                                     f"curvature={len(gt_path_curvature)}, "
                                     f"heading={len(gt_desired_heading)}. Skipping ground truth write.")
                    else:
                        gt_current_size = self.h5_file["ground_truth/left_lane_line_x"].shape[0]
                        gt_new_size = gt_current_size + len(gt_left_lane_line_x)
                        
                        self.h5_file["ground_truth/left_lane_line_x"].resize((gt_new_size,))
                        self.h5_file["ground_truth/right_lane_line_x"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_center_x"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_center_x_at_car"].resize((gt_new_size,))
                        self.h5_file["ground_truth/selected_lane_index"].resize((gt_new_size,))
                        self.h5_file["ground_truth/ego_lane_index"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_count"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_width_m"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_change_permitted"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_selection_source"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_selection_reason"].resize((gt_new_size,))
                        self.h5_file["ground_truth/lane_selection_matches_ego"].resize((gt_new_size,))
                        self.h5_file["ground_truth/ego_lane_center_x_at_car"].resize((gt_new_size,))
                        self.h5_file["ground_truth/selected_lane_center_offset_road_frame"].resize((gt_new_size,))
                        self.h5_file["ground_truth/selected_lane_cross_track_road_frame_at_car"].resize((gt_new_size,))
                        self.h5_file["ground_truth/ego_lane_center_offset_road_frame"].resize((gt_new_size,))
                        self.h5_file["ground_truth/ego_lane_cross_track_road_frame_at_car"].resize((gt_new_size,))
                        self.h5_file["ground_truth/path_curvature"].resize((gt_new_size,))
                        self.h5_file["ground_truth/desired_heading"].resize((gt_new_size,))
                        
                        # Convert to numpy arrays to ensure correct types
                        self.h5_file["ground_truth/left_lane_line_x"][gt_current_size:] = np.array(gt_left_lane_line_x, dtype=np.float32)
                        self.h5_file["ground_truth/right_lane_line_x"][gt_current_size:] = np.array(gt_right_lane_line_x, dtype=np.float32)
                        self.h5_file["ground_truth/lane_center_x"][gt_current_size:] = np.array(gt_lane_center_x, dtype=np.float32)
                        self.h5_file["ground_truth/lane_center_x_at_car"][gt_current_size:] = np.array(gt_lane_center_x_at_car, dtype=np.float32)
                        self.h5_file["ground_truth/selected_lane_index"][gt_current_size:] = np.array(gt_selected_lane_index, dtype=np.int8)
                        self.h5_file["ground_truth/ego_lane_index"][gt_current_size:] = np.array(gt_ego_lane_index, dtype=np.int8)
                        self.h5_file["ground_truth/lane_count"][gt_current_size:] = np.array(gt_lane_count, dtype=np.int8)
                        self.h5_file["ground_truth/lane_width_m"][gt_current_size:] = np.array(gt_lane_width_m, dtype=np.float32)
                        self.h5_file["ground_truth/lane_change_permitted"][gt_current_size:] = np.array(gt_lane_change_permitted, dtype=np.int8)
                        self.h5_file["ground_truth/lane_selection_source"][gt_current_size:] = np.array(gt_lane_selection_source, dtype=object)
                        self.h5_file["ground_truth/lane_selection_reason"][gt_current_size:] = np.array(gt_lane_selection_reason, dtype=object)
                        self.h5_file["ground_truth/lane_selection_matches_ego"][gt_current_size:] = np.array(gt_lane_selection_matches_ego, dtype=np.int8)
                        self.h5_file["ground_truth/ego_lane_center_x_at_car"][gt_current_size:] = np.array(gt_ego_lane_center_x_at_car, dtype=np.float32)
                        self.h5_file["ground_truth/selected_lane_center_offset_road_frame"][gt_current_size:] = np.array(gt_selected_lane_center_offset_road_frame, dtype=np.float32)
                        self.h5_file["ground_truth/selected_lane_cross_track_road_frame_at_car"][gt_current_size:] = np.array(gt_selected_lane_cross_track_road_frame_at_car, dtype=np.float32)
                        self.h5_file["ground_truth/ego_lane_center_offset_road_frame"][gt_current_size:] = np.array(gt_ego_lane_center_offset_road_frame, dtype=np.float32)
                        self.h5_file["ground_truth/ego_lane_cross_track_road_frame_at_car"][gt_current_size:] = np.array(gt_ego_lane_cross_track_road_frame_at_car, dtype=np.float32)
                        self.h5_file["ground_truth/path_curvature"][gt_current_size:] = np.array(gt_path_curvature, dtype=np.float32)
                        self.h5_file["ground_truth/desired_heading"][gt_current_size:] = np.array(gt_desired_heading, dtype=np.float32)
            except Exception as e:
                logger.error(f"[RECORDER] Error writing ground truth data: {e}", exc_info=True)
                # Continue to write camera_8m_screen_y even if ground truth fails
            
            # Write camera calibration data (already resized above, just write values)
            # CRITICAL: Always write if we have data (even if some values are 0.0 or -1.0)
            # This is written AFTER ground truth to ensure it's written even if ground truth fails
            try:
                if len(camera_8m_screen_y) > 0:
                    # Convert to numpy array to ensure correct shape
                    camera_8m_screen_y_array = np.array(camera_8m_screen_y, dtype=np.float32)
                    camera_lookahead_screen_y_array = np.array(camera_lookahead_screen_y, dtype=np.float32)
                    ground_truth_lookahead_distance_array = np.array(ground_truth_lookahead_distance, dtype=np.float32)
                    # CRITICAL: Ensure the array has the correct shape (should be 1D with length matching positions)
                    if camera_8m_screen_y_array.shape[0] == len(positions):
                        self.h5_file["vehicle/camera_8m_screen_y"][current_size:] = camera_8m_screen_y_array
                        self.h5_file["vehicle/camera_lookahead_screen_y"][current_size:] = camera_lookahead_screen_y_array
                        self.h5_file["vehicle/ground_truth_lookahead_distance"][current_size:] = ground_truth_lookahead_distance_array
                        logger.debug(f"[RECORDER] Wrote {len(camera_8m_screen_y)} camera_8m_screen_y values (min={camera_8m_screen_y_array.min():.1f}, max={camera_8m_screen_y_array.max():.1f})")
                    else:
                        logger.warning(f"[RECORDER] camera_8m_screen_y length mismatch: {len(camera_8m_screen_y)} vs {len(positions)}. Skipping write.")
                else:
                    logger.warning(f"[RECORDER] camera_8m_screen_y is empty! Expected {len(positions)} values. Filling with -1.0.")
                    # Fill with -1.0 to indicate no data
                    self.h5_file["vehicle/camera_8m_screen_y"][current_size:] = np.full(len(positions), -1.0, dtype=np.float32)
                    self.h5_file["vehicle/camera_lookahead_screen_y"][current_size:] = np.full(len(positions), -1.0, dtype=np.float32)
                    self.h5_file["vehicle/ground_truth_lookahead_distance"][current_size:] = np.full(len(positions), 8.0, dtype=np.float32)
            except Exception as e:
                logger.error(f"[RECORDER] Error writing camera_8m_screen_y: {e}", exc_info=True)
            
            # Write camera FOV and position data
            try:
                if len(camera_field_of_view) > 0:
                    self.h5_file["vehicle/camera_field_of_view"].resize((current_size + len(camera_field_of_view),))
                    self.h5_file["vehicle/camera_field_of_view"][current_size:] = np.array(camera_field_of_view, dtype=np.float32)
                    self.h5_file["vehicle/camera_horizontal_fov"].resize((current_size + len(camera_horizontal_fov),))
                    self.h5_file["vehicle/camera_horizontal_fov"][current_size:] = np.array(camera_horizontal_fov, dtype=np.float32)
                    self.h5_file["vehicle/camera_pos_x"].resize((current_size + len(camera_pos_x),))
                    self.h5_file["vehicle/camera_pos_x"][current_size:] = np.array(camera_pos_x, dtype=np.float32)
                    self.h5_file["vehicle/camera_pos_y"].resize((current_size + len(camera_pos_y),))
                    self.h5_file["vehicle/camera_pos_y"][current_size:] = np.array(camera_pos_y, dtype=np.float32)
                    self.h5_file["vehicle/camera_pos_z"].resize((current_size + len(camera_pos_z),))
                    self.h5_file["vehicle/camera_pos_z"][current_size:] = np.array(camera_pos_z, dtype=np.float32)
                    self.h5_file["vehicle/camera_forward_x"].resize((current_size + len(camera_forward_x),))
                    self.h5_file["vehicle/camera_forward_x"][current_size:] = np.array(camera_forward_x, dtype=np.float32)
                    self.h5_file["vehicle/camera_forward_y"].resize((current_size + len(camera_forward_y),))
                    self.h5_file["vehicle/camera_forward_y"][current_size:] = np.array(camera_forward_y, dtype=np.float32)
                    self.h5_file["vehicle/camera_forward_z"].resize((current_size + len(camera_forward_z),))
                    self.h5_file["vehicle/camera_forward_z"][current_size:] = np.array(camera_forward_z, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_pos_x"].resize((current_size + len(topdown_camera_pos_x),))
                    self.h5_file["vehicle/topdown_camera_pos_x"][current_size:] = np.array(topdown_camera_pos_x, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_pos_y"].resize((current_size + len(topdown_camera_pos_y),))
                    self.h5_file["vehicle/topdown_camera_pos_y"][current_size:] = np.array(topdown_camera_pos_y, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_pos_z"].resize((current_size + len(topdown_camera_pos_z),))
                    self.h5_file["vehicle/topdown_camera_pos_z"][current_size:] = np.array(topdown_camera_pos_z, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_forward_x"].resize((current_size + len(topdown_camera_forward_x),))
                    self.h5_file["vehicle/topdown_camera_forward_x"][current_size:] = np.array(topdown_camera_forward_x, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_forward_y"].resize((current_size + len(topdown_camera_forward_y),))
                    self.h5_file["vehicle/topdown_camera_forward_y"][current_size:] = np.array(topdown_camera_forward_y, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_forward_z"].resize((current_size + len(topdown_camera_forward_z),))
                    self.h5_file["vehicle/topdown_camera_forward_z"][current_size:] = np.array(topdown_camera_forward_z, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_orthographic_size"].resize((current_size + len(topdown_camera_orthographic_size),))
                    self.h5_file["vehicle/topdown_camera_orthographic_size"][current_size:] = np.array(topdown_camera_orthographic_size, dtype=np.float32)
                    self.h5_file["vehicle/topdown_camera_field_of_view"].resize((current_size + len(topdown_camera_field_of_view),))
                    self.h5_file["vehicle/topdown_camera_field_of_view"][current_size:] = np.array(topdown_camera_field_of_view, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_unity_dt_ms"].resize((current_size + len(stream_front_unity_dt_ms),))
                    self.h5_file["vehicle/stream_front_unity_dt_ms"][current_size:] = np.array(stream_front_unity_dt_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_unity_dt_ms"].resize((current_size + len(stream_topdown_unity_dt_ms),))
                    self.h5_file["vehicle/stream_topdown_unity_dt_ms"][current_size:] = np.array(stream_topdown_unity_dt_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_front_dt_ms"].resize((current_size + len(stream_topdown_front_dt_ms),))
                    self.h5_file["vehicle/stream_topdown_front_dt_ms"][current_size:] = np.array(stream_topdown_front_dt_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_front_frame_id_delta"].resize((current_size + len(stream_topdown_front_frame_id_delta),))
                    self.h5_file["vehicle/stream_topdown_front_frame_id_delta"][current_size:] = np.array(stream_topdown_front_frame_id_delta, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_frame_id_delta"].resize((current_size + len(stream_front_frame_id_delta),))
                    self.h5_file["vehicle/stream_front_frame_id_delta"][current_size:] = np.array(stream_front_frame_id_delta, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_frame_id_delta"].resize((current_size + len(stream_topdown_frame_id_delta),))
                    self.h5_file["vehicle/stream_topdown_frame_id_delta"][current_size:] = np.array(stream_topdown_frame_id_delta, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_latest_age_ms"].resize((current_size + len(stream_front_latest_age_ms),))
                    self.h5_file["vehicle/stream_front_latest_age_ms"][current_size:] = np.array(stream_front_latest_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_queue_depth"].resize((current_size + len(stream_front_queue_depth),))
                    self.h5_file["vehicle/stream_front_queue_depth"][current_size:] = np.array(stream_front_queue_depth, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_drop_count"].resize((current_size + len(stream_front_drop_count),))
                    self.h5_file["vehicle/stream_front_drop_count"][current_size:] = np.array(stream_front_drop_count, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_decode_in_flight"].resize((current_size + len(stream_front_decode_in_flight),))
                    self.h5_file["vehicle/stream_front_decode_in_flight"][current_size:] = np.array(stream_front_decode_in_flight, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_latest_age_ms"].resize((current_size + len(stream_topdown_latest_age_ms),))
                    self.h5_file["vehicle/stream_topdown_latest_age_ms"][current_size:] = np.array(stream_topdown_latest_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_queue_depth"].resize((current_size + len(stream_topdown_queue_depth),))
                    self.h5_file["vehicle/stream_topdown_queue_depth"][current_size:] = np.array(stream_topdown_queue_depth, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_drop_count"].resize((current_size + len(stream_topdown_drop_count),))
                    self.h5_file["vehicle/stream_topdown_drop_count"][current_size:] = np.array(stream_topdown_drop_count, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_decode_in_flight"].resize((current_size + len(stream_topdown_decode_in_flight),))
                    self.h5_file["vehicle/stream_topdown_decode_in_flight"][current_size:] = np.array(stream_topdown_decode_in_flight, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_last_realtime_s"].resize((current_size + len(stream_front_last_realtime_s),))
                    self.h5_file["vehicle/stream_front_last_realtime_s"][current_size:] = np.array(stream_front_last_realtime_s, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_last_realtime_s"].resize((current_size + len(stream_topdown_last_realtime_s),))
                    self.h5_file["vehicle/stream_topdown_last_realtime_s"][current_size:] = np.array(stream_topdown_last_realtime_s, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_timestamp_minus_realtime_ms"].resize((current_size + len(stream_front_timestamp_minus_realtime_ms),))
                    self.h5_file["vehicle/stream_front_timestamp_minus_realtime_ms"][current_size:] = np.array(stream_front_timestamp_minus_realtime_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_timestamp_minus_realtime_ms"].resize((current_size + len(stream_topdown_timestamp_minus_realtime_ms),))
                    self.h5_file["vehicle/stream_topdown_timestamp_minus_realtime_ms"][current_size:] = np.array(stream_topdown_timestamp_minus_realtime_ms, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_source_timestamp"].resize((current_size + len(stream_front_source_timestamp),))
                    self.h5_file["vehicle/stream_front_source_timestamp"][current_size:] = np.array(stream_front_source_timestamp, dtype=np.float64)
                    self.h5_file["vehicle/stream_topdown_source_timestamp"].resize((current_size + len(stream_topdown_source_timestamp),))
                    self.h5_file["vehicle/stream_topdown_source_timestamp"][current_size:] = np.array(stream_topdown_source_timestamp, dtype=np.float64)
                    self.h5_file["vehicle/stream_front_timestamp_reused"].resize((current_size + len(stream_front_timestamp_reused),))
                    self.h5_file["vehicle/stream_front_timestamp_reused"][current_size:] = np.array(stream_front_timestamp_reused, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_timestamp_reused"].resize((current_size + len(stream_topdown_timestamp_reused),))
                    self.h5_file["vehicle/stream_topdown_timestamp_reused"][current_size:] = np.array(stream_topdown_timestamp_reused, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_timestamp_non_monotonic"].resize((current_size + len(stream_front_timestamp_non_monotonic),))
                    self.h5_file["vehicle/stream_front_timestamp_non_monotonic"][current_size:] = np.array(stream_front_timestamp_non_monotonic, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_timestamp_non_monotonic"].resize((current_size + len(stream_topdown_timestamp_non_monotonic),))
                    self.h5_file["vehicle/stream_topdown_timestamp_non_monotonic"][current_size:] = np.array(stream_topdown_timestamp_non_monotonic, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_negative_frame_delta"].resize((current_size + len(stream_front_negative_frame_delta),))
                    self.h5_file["vehicle/stream_front_negative_frame_delta"][current_size:] = np.array(stream_front_negative_frame_delta, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_negative_frame_delta"].resize((current_size + len(stream_topdown_negative_frame_delta),))
                    self.h5_file["vehicle/stream_topdown_negative_frame_delta"][current_size:] = np.array(stream_topdown_negative_frame_delta, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_frame_id_reused"].resize((current_size + len(stream_front_frame_id_reused),))
                    self.h5_file["vehicle/stream_front_frame_id_reused"][current_size:] = np.array(stream_front_frame_id_reused, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_frame_id_reused"].resize((current_size + len(stream_topdown_frame_id_reused),))
                    self.h5_file["vehicle/stream_topdown_frame_id_reused"][current_size:] = np.array(stream_topdown_frame_id_reused, dtype=np.float32)
                    self.h5_file["vehicle/stream_front_clock_jump"].resize((current_size + len(stream_front_clock_jump),))
                    self.h5_file["vehicle/stream_front_clock_jump"][current_size:] = np.array(stream_front_clock_jump, dtype=np.float32)
                    self.h5_file["vehicle/stream_topdown_clock_jump"].resize((current_size + len(stream_topdown_clock_jump),))
                    self.h5_file["vehicle/stream_topdown_clock_jump"][current_size:] = np.array(stream_topdown_clock_jump, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_mode"].resize((current_size + len(sync_packet_mode),))
                    self.h5_file["vehicle/sync_packet_mode"][current_size:] = np.array(
                        sync_packet_mode, dtype=h5py.string_dtype(encoding='utf-8', length=32)
                    )
                    self.h5_file["vehicle/sync_packet_schema_version"].resize((current_size + len(sync_packet_schema_version),))
                    self.h5_file["vehicle/sync_packet_schema_version"][current_size:] = np.array(sync_packet_schema_version, dtype=np.int16)
                    self.h5_file["vehicle/sync_packet_id"].resize((current_size + len(sync_packet_id),))
                    self.h5_file["vehicle/sync_packet_id"][current_size:] = np.array(sync_packet_id, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_unity_frame_count"].resize((current_size + len(sync_packet_unity_frame_count),))
                    self.h5_file["vehicle/sync_packet_unity_frame_count"][current_size:] = np.array(sync_packet_unity_frame_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_consume_policy"].resize((current_size + len(sync_packet_consume_policy),))
                    self.h5_file["vehicle/sync_packet_consume_policy"][current_size:] = np.array(
                        sync_packet_consume_policy,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_complete"].resize((current_size + len(sync_packet_complete),))
                    self.h5_file["vehicle/sync_packet_complete"][current_size:] = np.array(sync_packet_complete, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_fallback_active"].resize((current_size + len(sync_packet_fallback_active),))
                    self.h5_file["vehicle/sync_packet_fallback_active"][current_size:] = np.array(sync_packet_fallback_active, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_fallback_reason_code"].resize((current_size + len(sync_packet_fallback_reason_code),))
                    self.h5_file["vehicle/sync_packet_fallback_reason_code"][current_size:] = np.array(
                        sync_packet_fallback_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_queue_depth"].resize((current_size + len(sync_packet_queue_depth),))
                    self.h5_file["vehicle/sync_packet_queue_depth"][current_size:] = np.array(sync_packet_queue_depth, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_drop_count"].resize((current_size + len(sync_packet_drop_count),))
                    self.h5_file["vehicle/sync_packet_drop_count"][current_size:] = np.array(sync_packet_drop_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_payload_queue_depth"].resize((current_size + len(sync_packet_payload_queue_depth),))
                    self.h5_file["vehicle/sync_packet_payload_queue_depth"][current_size:] = np.array(sync_packet_payload_queue_depth, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_payload_drop_count"].resize((current_size + len(sync_packet_payload_drop_count),))
                    self.h5_file["vehicle/sync_packet_payload_drop_count"][current_size:] = np.array(sync_packet_payload_drop_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_orphan_camera_count"].resize((current_size + len(sync_packet_orphan_camera_count),))
                    self.h5_file["vehicle/sync_packet_orphan_camera_count"][current_size:] = np.array(sync_packet_orphan_camera_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_orphan_vehicle_count"].resize((current_size + len(sync_packet_orphan_vehicle_count),))
                    self.h5_file["vehicle/sync_packet_orphan_vehicle_count"][current_size:] = np.array(sync_packet_orphan_vehicle_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_timeout_count"].resize((current_size + len(sync_packet_timeout_count),))
                    self.h5_file["vehicle/sync_packet_timeout_count"][current_size:] = np.array(sync_packet_timeout_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_skipped_unity_frames"].resize((current_size + len(sync_packet_skipped_unity_frames),))
                    self.h5_file["vehicle/sync_packet_skipped_unity_frames"][current_size:] = np.array(sync_packet_skipped_unity_frames, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_age_ms"].resize((current_size + len(sync_packet_age_ms),))
                    self.h5_file["vehicle/sync_packet_age_ms"][current_size:] = np.array(sync_packet_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_payload_oldest_age_ms"].resize((current_size + len(sync_packet_payload_oldest_age_ms),))
                    self.h5_file["vehicle/sync_packet_payload_oldest_age_ms"][current_size:] = np.array(sync_packet_payload_oldest_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_payload_bytes"].resize((current_size + len(sync_packet_payload_bytes),))
                    self.h5_file["vehicle/sync_packet_payload_bytes"][current_size:] = np.array(sync_packet_payload_bytes, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_payload_fallback_reason_code"].resize((current_size + len(sync_packet_payload_fallback_reason_code),))
                    self.h5_file["vehicle/sync_packet_payload_fallback_reason_code"][current_size:] = np.array(
                        sync_packet_payload_fallback_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_payload_selected_age_ms"].resize((current_size + len(sync_packet_payload_selected_age_ms),))
                    self.h5_file["vehicle/sync_packet_payload_selected_age_ms"][current_size:] = np.array(sync_packet_payload_selected_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_payload_selected_fresh"].resize((current_size + len(sync_packet_payload_selected_fresh),))
                    self.h5_file["vehicle/sync_packet_payload_selected_fresh"][current_size:] = np.array(sync_packet_payload_selected_fresh, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_payload_warn_age_exceeded"].resize((current_size + len(sync_packet_payload_warn_age_exceeded),))
                    self.h5_file["vehicle/sync_packet_payload_warn_age_exceeded"][current_size:] = np.array(sync_packet_payload_warn_age_exceeded, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_payload_stale_drop_count"].resize((current_size + len(sync_packet_payload_stale_drop_count),))
                    self.h5_file["vehicle/sync_packet_payload_stale_drop_count"][current_size:] = np.array(sync_packet_payload_stale_drop_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_payload_drained_count"].resize((current_size + len(sync_packet_payload_drained_count),))
                    self.h5_file["vehicle/sync_packet_payload_drained_count"][current_size:] = np.array(sync_packet_payload_drained_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_payload_max_drained_age_ms"].resize((current_size + len(sync_packet_payload_max_drained_age_ms),))
                    self.h5_file["vehicle/sync_packet_payload_max_drained_age_ms"][current_size:] = np.array(sync_packet_payload_max_drained_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_payload_selection_source"].resize((current_size + len(sync_packet_payload_selection_source),))
                    self.h5_file["vehicle/sync_packet_payload_selection_source"][current_size:] = np.array(
                        sync_packet_payload_selection_source,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_payload_selection_fallback_active"].resize((current_size + len(sync_packet_payload_selection_fallback_active),))
                    self.h5_file["vehicle/sync_packet_payload_selection_fallback_active"][current_size:] = np.array(sync_packet_payload_selection_fallback_active, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_payload_selection_fallback_reason_code"].resize((current_size + len(sync_packet_payload_selection_fallback_reason_code),))
                    self.h5_file["vehicle/sync_packet_payload_selection_fallback_reason_code"][current_size:] = np.array(
                        sync_packet_payload_selection_fallback_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_payload_server_queue_depth_after_select"].resize((current_size + len(sync_packet_payload_server_queue_depth_after_select),))
                    self.h5_file["vehicle/sync_packet_payload_server_queue_depth_after_select"][current_size:] = np.array(sync_packet_payload_server_queue_depth_after_select, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_payload_server_oldest_age_ms_after_select"].resize((current_size + len(sync_packet_payload_server_oldest_age_ms_after_select),))
                    self.h5_file["vehicle/sync_packet_payload_server_oldest_age_ms_after_select"][current_size:] = np.array(sync_packet_payload_server_oldest_age_ms_after_select, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_selection_result"].resize((current_size + len(sync_packet_selection_result),))
                    self.h5_file["vehicle/sync_packet_selection_result"][current_size:] = np.array(
                        sync_packet_selection_result,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_join_source"].resize((current_size + len(sync_packet_join_source),))
                    self.h5_file["vehicle/sync_packet_join_source"][current_size:] = np.array(
                        sync_packet_join_source,
                        dtype=h5py.string_dtype(encoding='utf-8', length=32),
                    )
                    self.h5_file["vehicle/sync_packet_join_key_present"].resize((current_size + len(sync_packet_join_key_present),))
                    self.h5_file["vehicle/sync_packet_join_key_present"][current_size:] = np.array(sync_packet_join_key_present, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_join_failure_reason_code"].resize((current_size + len(sync_packet_join_failure_reason_code),))
                    self.h5_file["vehicle/sync_packet_join_failure_reason_code"][current_size:] = np.array(
                        sync_packet_join_failure_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=40),
                    )
                    self.h5_file["vehicle/sync_packet_join_failure_side_code"].resize((current_size + len(sync_packet_join_failure_side_code),))
                    self.h5_file["vehicle/sync_packet_join_failure_side_code"][current_size:] = np.array(
                        sync_packet_join_failure_side_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=16),
                    )
                    self.h5_file["vehicle/sync_packet_selected_failure_contract_reason_code"].resize((current_size + len(sync_packet_selected_failure_contract_reason_code),))
                    self.h5_file["vehicle/sync_packet_selected_failure_contract_reason_code"][current_size:] = np.array(
                        sync_packet_selected_failure_contract_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=48),
                    )
                    self.h5_file["vehicle/sync_packet_selected_failure_source_stage_code"].resize((current_size + len(sync_packet_selected_failure_source_stage_code),))
                    self.h5_file["vehicle/sync_packet_selected_failure_source_stage_code"][current_size:] = np.array(
                        sync_packet_selected_failure_source_stage_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=24),
                    )
                    self.h5_file["vehicle/sync_packet_source_key_present_camera"].resize((current_size + len(sync_packet_source_key_present_camera),))
                    self.h5_file["vehicle/sync_packet_source_key_present_camera"][current_size:] = np.array(
                        sync_packet_source_key_present_camera, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_key_present_vehicle"].resize((current_size + len(sync_packet_source_key_present_vehicle),))
                    self.h5_file["vehicle/sync_packet_source_key_present_vehicle"][current_size:] = np.array(
                        sync_packet_source_key_present_vehicle, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_selected_packet_key"].resize((current_size + len(sync_packet_selected_packet_key),))
                    self.h5_file["vehicle/sync_packet_selected_packet_key"][current_size:] = np.array(
                        sync_packet_selected_packet_key,
                        dtype=h5py.string_dtype(encoding='utf-8', length=64),
                    )
                    self.h5_file["vehicle/sync_packet_timeout_event_delta"].resize((current_size + len(sync_packet_timeout_event_delta),))
                    self.h5_file["vehicle/sync_packet_timeout_event_delta"][current_size:] = np.array(
                        sync_packet_timeout_event_delta, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_coherence_pass"].resize((current_size + len(sync_packet_coherence_pass),))
                    self.h5_file["vehicle/sync_packet_coherence_pass"][current_size:] = np.array(
                        sync_packet_coherence_pass, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_coherence_reason_code"].resize((current_size + len(sync_packet_coherence_reason_code),))
                    self.h5_file["vehicle/sync_packet_coherence_reason_code"][current_size:] = np.array(
                        sync_packet_coherence_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=48),
                    )
                    self.h5_file["vehicle/sync_packet_complete_but_incoherent"].resize((current_size + len(sync_packet_complete_but_incoherent),))
                    self.h5_file["vehicle/sync_packet_complete_but_incoherent"][current_size:] = np.array(
                        sync_packet_complete_but_incoherent, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_front_vehicle_time_delta_budget_exceeded"].resize((current_size + len(sync_packet_front_vehicle_time_delta_budget_exceeded),))
                    self.h5_file["vehicle/sync_packet_front_vehicle_time_delta_budget_exceeded"][current_size:] = np.array(
                        sync_packet_front_vehicle_time_delta_budget_exceeded, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_front_vehicle_frame_delta_budget_exceeded"].resize((current_size + len(sync_packet_front_vehicle_frame_delta_budget_exceeded),))
                    self.h5_file["vehicle/sync_packet_front_vehicle_frame_delta_budget_exceeded"][current_size:] = np.array(
                        sync_packet_front_vehicle_frame_delta_budget_exceeded, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_join_wait_budget_exceeded"].resize((current_size + len(sync_packet_join_wait_budget_exceeded),))
                    self.h5_file["vehicle/sync_packet_join_wait_budget_exceeded"][current_size:] = np.array(
                        sync_packet_join_wait_budget_exceeded, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_component_age_budget_exceeded"].resize((current_size + len(sync_packet_component_age_budget_exceeded),))
                    self.h5_file["vehicle/sync_packet_component_age_budget_exceeded"][current_size:] = np.array(
                        sync_packet_component_age_budget_exceeded, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_context_queue_depth"].resize((current_size + len(sync_packet_source_context_queue_depth),))
                    self.h5_file["vehicle/sync_packet_source_context_queue_depth"][current_size:] = np.array(
                        sync_packet_source_context_queue_depth, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_source_context_dropped_stale_count"].resize((current_size + len(sync_packet_source_context_dropped_stale_count),))
                    self.h5_file["vehicle/sync_packet_source_context_dropped_stale_count"][current_size:] = np.array(
                        sync_packet_source_context_dropped_stale_count, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_source_context_missing_count"].resize((current_size + len(sync_packet_source_context_missing_count),))
                    self.h5_file["vehicle/sync_packet_source_context_missing_count"][current_size:] = np.array(
                        sync_packet_source_context_missing_count, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_source_context_frame_delta"].resize((current_size + len(sync_packet_source_context_frame_delta),))
                    self.h5_file["vehicle/sync_packet_source_context_frame_delta"][current_size:] = np.array(
                        sync_packet_source_context_frame_delta, dtype=np.float32
                    )
                    self.h5_file["vehicle/sync_packet_source_context_time_delta_ms"].resize((current_size + len(sync_packet_source_context_time_delta_ms),))
                    self.h5_file["vehicle/sync_packet_source_context_time_delta_ms"][current_size:] = np.array(
                        sync_packet_source_context_time_delta_ms, dtype=np.float32
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_close_reason"].resize((current_size + len(sync_packet_source_bundle_close_reason),))
                    self.h5_file["vehicle/sync_packet_source_bundle_close_reason"][current_size:] = np.array(
                        sync_packet_source_bundle_close_reason,
                        dtype=h5py.string_dtype(encoding='utf-8', length=48),
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_deadline_ms"].resize((current_size + len(sync_packet_source_bundle_deadline_ms),))
                    self.h5_file["vehicle/sync_packet_source_bundle_deadline_ms"][current_size:] = np.array(
                        sync_packet_source_bundle_deadline_ms, dtype=np.float32
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_age_ms"].resize((current_size + len(sync_packet_source_bundle_age_ms),))
                    self.h5_file["vehicle/sync_packet_source_bundle_age_ms"][current_size:] = np.array(
                        sync_packet_source_bundle_age_ms, dtype=np.float32
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_inflight_count"].resize((current_size + len(sync_packet_source_bundle_inflight_count),))
                    self.h5_file["vehicle/sync_packet_source_bundle_inflight_count"][current_size:] = np.array(
                        sync_packet_source_bundle_inflight_count, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_vehicle_state_built"].resize((current_size + len(sync_packet_source_bundle_vehicle_state_built),))
                    self.h5_file["vehicle/sync_packet_source_bundle_vehicle_state_built"][current_size:] = np.array(
                        sync_packet_source_bundle_vehicle_state_built, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_vehicle_state_enqueued"].resize((current_size + len(sync_packet_source_bundle_vehicle_state_enqueued),))
                    self.h5_file["vehicle/sync_packet_source_bundle_vehicle_state_enqueued"][current_size:] = np.array(
                        sync_packet_source_bundle_vehicle_state_enqueued, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_vehicle_state_sent"].resize((current_size + len(sync_packet_source_bundle_vehicle_state_sent),))
                    self.h5_file["vehicle/sync_packet_source_bundle_vehicle_state_sent"][current_size:] = np.array(
                        sync_packet_source_bundle_vehicle_state_sent, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_camera_requested"].resize((current_size + len(sync_packet_source_bundle_camera_requested),))
                    self.h5_file["vehicle/sync_packet_source_bundle_camera_requested"][current_size:] = np.array(
                        sync_packet_source_bundle_camera_requested, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_attempted"].resize((current_size + len(sync_packet_source_camera_request_attempted),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_attempted"][current_size:] = np.array(
                        sync_packet_source_camera_request_attempted, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_accepted"].resize((current_size + len(sync_packet_source_camera_request_accepted),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_accepted"][current_size:] = np.array(
                        sync_packet_source_camera_request_accepted, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_rejected_reason"].resize((current_size + len(sync_packet_source_camera_request_rejected_reason),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_rejected_reason"][current_size:] = np.array(
                        sync_packet_source_camera_request_rejected_reason,
                        dtype=h5py.string_dtype(encoding='utf-8', length=48),
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_skipped_reason"].resize((current_size + len(sync_packet_source_camera_request_skipped_reason),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_skipped_reason"][current_size:] = np.array(
                        sync_packet_source_camera_request_skipped_reason,
                        dtype=h5py.string_dtype(encoding='utf-8', length=64),
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_disposition_code"].resize((current_size + len(sync_packet_source_camera_request_disposition_code),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_disposition_code"][current_size:] = np.array(
                        sync_packet_source_camera_request_disposition_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=64),
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_attempt_age_ms"].resize((current_size + len(sync_packet_source_camera_request_attempt_age_ms),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_attempt_age_ms"][current_size:] = np.array(
                        sync_packet_source_camera_request_attempt_age_ms, dtype=np.float32
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_accept_age_ms"].resize((current_size + len(sync_packet_source_camera_request_accept_age_ms),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_accept_age_ms"][current_size:] = np.array(
                        sync_packet_source_camera_request_accept_age_ms, dtype=np.float32
                    )
                    self.h5_file["vehicle/sync_packet_source_camera_request_queue_depth"].resize((current_size + len(sync_packet_source_camera_request_queue_depth),))
                    self.h5_file["vehicle/sync_packet_source_camera_request_queue_depth"][current_size:] = np.array(
                        sync_packet_source_camera_request_queue_depth, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_active_transport_eligible"].resize((current_size + len(sync_packet_source_bundle_active_transport_eligible),))
                    self.h5_file["vehicle/sync_packet_source_bundle_active_transport_eligible"][current_size:] = np.array(
                        sync_packet_source_bundle_active_transport_eligible, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_debug_unbundled_capture"].resize((current_size + len(sync_packet_source_bundle_debug_unbundled_capture),))
                    self.h5_file["vehicle/sync_packet_source_bundle_debug_unbundled_capture"][current_size:] = np.array(
                        sync_packet_source_bundle_debug_unbundled_capture, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_camera_capture_contract_reason"].resize((current_size + len(sync_packet_camera_capture_contract_reason),))
                    self.h5_file["vehicle/sync_packet_camera_capture_contract_reason"][current_size:] = np.array(
                        sync_packet_camera_capture_contract_reason,
                        dtype=h5py.string_dtype(encoding='utf-8', length=64),
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_camera_sent"].resize((current_size + len(sync_packet_source_bundle_camera_sent),))
                    self.h5_file["vehicle/sync_packet_source_bundle_camera_sent"][current_size:] = np.array(
                        sync_packet_source_bundle_camera_sent, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_aborted_before_vehicle_send"].resize((current_size + len(sync_packet_source_bundle_aborted_before_vehicle_send),))
                    self.h5_file["vehicle/sync_packet_source_bundle_aborted_before_vehicle_send"][current_size:] = np.array(
                        sync_packet_source_bundle_aborted_before_vehicle_send, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_abort_reason"].resize((current_size + len(sync_packet_source_bundle_abort_reason),))
                    self.h5_file["vehicle/sync_packet_source_bundle_abort_reason"][current_size:] = np.array(
                        sync_packet_source_bundle_abort_reason,
                        dtype=h5py.string_dtype(encoding='utf-8', length=64),
                    )
                    self.h5_file["vehicle/sync_packet_source_vehicle_send_blocked_by_camera_request"].resize((current_size + len(sync_packet_source_vehicle_send_blocked_by_camera_request),))
                    self.h5_file["vehicle/sync_packet_source_vehicle_send_blocked_by_camera_request"][current_size:] = np.array(
                        sync_packet_source_vehicle_send_blocked_by_camera_request, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_source_bundle_superseded_before_send"].resize((current_size + len(sync_packet_source_bundle_superseded_before_send),))
                    self.h5_file["vehicle/sync_packet_source_bundle_superseded_before_send"][current_size:] = np.array(
                        sync_packet_source_bundle_superseded_before_send, dtype=np.int8
                    )
                    self.h5_file["vehicle/sync_packet_active_camera_excluded_event_delta"].resize((current_size + len(sync_packet_active_camera_excluded_event_delta),))
                    self.h5_file["vehicle/sync_packet_active_camera_excluded_event_delta"][current_size:] = np.array(
                        sync_packet_active_camera_excluded_event_delta, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_active_camera_excluded_reason_code"].resize((current_size + len(sync_packet_active_camera_excluded_reason_code),))
                    self.h5_file["vehicle/sync_packet_active_camera_excluded_reason_code"][current_size:] = np.array(
                        sync_packet_active_camera_excluded_reason_code,
                        dtype=h5py.string_dtype(encoding='utf-8', length=64),
                    )
                    self.h5_file["vehicle/sync_packet_unbundled_camera_entered_active_path_event_delta"].resize((current_size + len(sync_packet_unbundled_camera_entered_active_path_event_delta),))
                    self.h5_file["vehicle/sync_packet_unbundled_camera_entered_active_path_event_delta"][current_size:] = np.array(
                        sync_packet_unbundled_camera_entered_active_path_event_delta, dtype=np.int32
                    )
                    self.h5_file["vehicle/sync_packet_join_wait_ms"].resize((current_size + len(sync_packet_join_wait_ms),))
                    self.h5_file["vehicle/sync_packet_join_wait_ms"][current_size:] = np.array(sync_packet_join_wait_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_key_match_count"].resize((current_size + len(sync_packet_key_match_count),))
                    self.h5_file["vehicle/sync_packet_key_match_count"][current_size:] = np.array(sync_packet_key_match_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_unity_fallback_count"].resize((current_size + len(sync_packet_unity_fallback_count),))
                    self.h5_file["vehicle/sync_packet_unity_fallback_count"][current_size:] = np.array(sync_packet_unity_fallback_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_superseded_camera_count"].resize((current_size + len(sync_packet_superseded_camera_count),))
                    self.h5_file["vehicle/sync_packet_superseded_camera_count"][current_size:] = np.array(sync_packet_superseded_camera_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_superseded_vehicle_count"].resize((current_size + len(sync_packet_superseded_vehicle_count),))
                    self.h5_file["vehicle/sync_packet_superseded_vehicle_count"][current_size:] = np.array(sync_packet_superseded_vehicle_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_packet_superseded_camera_count"].resize((current_size + len(sync_packet_packet_superseded_camera_count),))
                    self.h5_file["vehicle/sync_packet_packet_superseded_camera_count"][current_size:] = np.array(sync_packet_packet_superseded_camera_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_packet_packet_superseded_vehicle_count"].resize((current_size + len(sync_packet_packet_superseded_vehicle_count),))
                    self.h5_file["vehicle/sync_packet_packet_superseded_vehicle_count"][current_size:] = np.array(sync_packet_packet_superseded_vehicle_count, dtype=np.int32)
                    self.h5_file["vehicle/sync_front_age_ms"].resize((current_size + len(sync_front_age_ms),))
                    self.h5_file["vehicle/sync_front_age_ms"][current_size:] = np.array(sync_front_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_vehicle_age_ms"].resize((current_size + len(sync_vehicle_age_ms),))
                    self.h5_file["vehicle/sync_vehicle_age_ms"][current_size:] = np.array(sync_vehicle_age_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_front_vehicle_frame_delta"].resize((current_size + len(sync_front_vehicle_frame_delta),))
                    self.h5_file["vehicle/sync_front_vehicle_frame_delta"][current_size:] = np.array(sync_front_vehicle_frame_delta, dtype=np.float32)
                    self.h5_file["vehicle/sync_front_vehicle_time_delta_ms"].resize((current_size + len(sync_front_vehicle_time_delta_ms),))
                    self.h5_file["vehicle/sync_front_vehicle_time_delta_ms"][current_size:] = np.array(sync_front_vehicle_time_delta_ms, dtype=np.float32)
                    self.h5_file["vehicle/sync_packet_missing_front"].resize((current_size + len(sync_packet_missing_front),))
                    self.h5_file["vehicle/sync_packet_missing_front"][current_size:] = np.array(sync_packet_missing_front, dtype=np.int8)
                    self.h5_file["vehicle/sync_packet_missing_vehicle"].resize((current_size + len(sync_packet_missing_vehicle),))
                    self.h5_file["vehicle/sync_packet_missing_vehicle"][current_size:] = np.array(sync_packet_missing_vehicle, dtype=np.int8)
                    
                    # NEW: Write debug fields for diagnosing ground truth offset issues
                    if len(road_center_at_car_x) > 0:
                        self.h5_file["vehicle/road_center_at_car_x"].resize((current_size + len(road_center_at_car_x),))
                        self.h5_file["vehicle/road_center_at_car_x"][current_size:] = np.array(road_center_at_car_x, dtype=np.float32)
                        self.h5_file["vehicle/road_center_at_car_y"].resize((current_size + len(road_center_at_car_y),))
                        self.h5_file["vehicle/road_center_at_car_y"][current_size:] = np.array(road_center_at_car_y, dtype=np.float32)
                        self.h5_file["vehicle/road_center_at_car_z"].resize((current_size + len(road_center_at_car_z),))
                        self.h5_file["vehicle/road_center_at_car_z"][current_size:] = np.array(road_center_at_car_z, dtype=np.float32)
                        self.h5_file["vehicle/road_center_at_lookahead_x"].resize((current_size + len(road_center_at_lookahead_x),))
                        self.h5_file["vehicle/road_center_at_lookahead_x"][current_size:] = np.array(road_center_at_lookahead_x, dtype=np.float32)
                        self.h5_file["vehicle/road_center_at_lookahead_y"].resize((current_size + len(road_center_at_lookahead_y),))
                        self.h5_file["vehicle/road_center_at_lookahead_y"][current_size:] = np.array(road_center_at_lookahead_y, dtype=np.float32)
                        self.h5_file["vehicle/road_center_at_lookahead_z"].resize((current_size + len(road_center_at_lookahead_z),))
                        self.h5_file["vehicle/road_center_at_lookahead_z"][current_size:] = np.array(road_center_at_lookahead_z, dtype=np.float32)
                        self.h5_file["vehicle/road_center_reference_t"].resize((current_size + len(road_center_reference_t),))
                        self.h5_file["vehicle/road_center_reference_t"][current_size:] = np.array(road_center_reference_t, dtype=np.float32)
                        self.h5_file["vehicle/road_frame_lateral_offset"].resize((current_size + len(road_frame_lateral_offset),))
                        self.h5_file["vehicle/road_frame_lateral_offset"][current_size:] = np.array(
                            road_frame_lateral_offset, dtype=np.float32
                        )
                        self.h5_file["vehicle/road_heading_deg"].resize((current_size + len(road_heading_deg),))
                        self.h5_file["vehicle/road_heading_deg"][current_size:] = np.array(
                            road_heading_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/car_heading_deg"].resize((current_size + len(car_heading_deg),))
                        self.h5_file["vehicle/car_heading_deg"][current_size:] = np.array(
                            car_heading_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/heading_delta_deg"].resize((current_size + len(heading_delta_deg),))
                        self.h5_file["vehicle/heading_delta_deg"][current_size:] = np.array(
                            heading_delta_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/road_frame_lane_center_offset"].resize(
                            (current_size + len(road_frame_lane_center_offset),)
                        )
                        self.h5_file["vehicle/road_frame_lane_center_offset"][current_size:] = np.array(
                            road_frame_lane_center_offset, dtype=np.float32
                        )
                        self.h5_file["vehicle/road_frame_lane_center_error"].resize(
                            (current_size + len(road_frame_lane_center_error),)
                        )
                        self.h5_file["vehicle/road_frame_lane_center_error"][current_size:] = np.array(
                            road_frame_lane_center_error, dtype=np.float32
                        )
                        self.h5_file["vehicle/vehicle_frame_lookahead_offset"].resize(
                            (current_size + len(vehicle_frame_lookahead_offset),)
                        )
                        self.h5_file["vehicle/vehicle_frame_lookahead_offset"][current_size:] = np.array(
                            vehicle_frame_lookahead_offset, dtype=np.float32
                        )
                        self.h5_file["vehicle/gt_rotation_debug_valid"].resize(
                            (current_size + len(gt_rotation_debug_valid),)
                        )
                        self.h5_file["vehicle/gt_rotation_debug_valid"][current_size:] = np.array(
                            gt_rotation_debug_valid, dtype=np.int8
                        )
                        self.h5_file["vehicle/gt_rotation_used_road_frame"].resize(
                            (current_size + len(gt_rotation_used_road_frame),)
                        )
                        self.h5_file["vehicle/gt_rotation_used_road_frame"][current_size:] = np.array(
                            gt_rotation_used_road_frame, dtype=np.int8
                        )
                        self.h5_file["vehicle/gt_rotation_rejected_road_frame_hop"].resize(
                            (current_size + len(gt_rotation_rejected_road_frame_hop),)
                        )
                        self.h5_file["vehicle/gt_rotation_rejected_road_frame_hop"][current_size:] = np.array(
                            gt_rotation_rejected_road_frame_hop, dtype=np.int8
                        )
                        self.h5_file["vehicle/gt_rotation_reference_heading_deg"].resize(
                            (current_size + len(gt_rotation_reference_heading_deg),)
                        )
                        self.h5_file["vehicle/gt_rotation_reference_heading_deg"][current_size:] = np.array(
                            gt_rotation_reference_heading_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/gt_rotation_road_frame_heading_deg"].resize(
                            (current_size + len(gt_rotation_road_frame_heading_deg),)
                        )
                        self.h5_file["vehicle/gt_rotation_road_frame_heading_deg"][current_size:] = np.array(
                            gt_rotation_road_frame_heading_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/gt_rotation_input_heading_deg"].resize(
                            (current_size + len(gt_rotation_input_heading_deg),)
                        )
                        self.h5_file["vehicle/gt_rotation_input_heading_deg"][current_size:] = np.array(
                            gt_rotation_input_heading_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/gt_rotation_road_vs_ref_delta_deg"].resize(
                            (current_size + len(gt_rotation_road_vs_ref_delta_deg),)
                        )
                        self.h5_file["vehicle/gt_rotation_road_vs_ref_delta_deg"][current_size:] = np.array(
                            gt_rotation_road_vs_ref_delta_deg, dtype=np.float32
                        )
                        self.h5_file["vehicle/gt_rotation_applied_delta_deg"].resize(
                            (current_size + len(gt_rotation_applied_delta_deg),)
                        )
                        self.h5_file["vehicle/gt_rotation_applied_delta_deg"][current_size:] = np.array(
                            gt_rotation_applied_delta_deg, dtype=np.float32
                        )
            except Exception as e:
                logger.error(f"[RECORDER] Error writing camera FOV/position data: {e}", exc_info=True)
    
    def _write_control_commands(self, frames: List[RecordingFrame]):
        """Write control commands to HDF5."""
        timestamps = []
        steerings = []
        throttles = []
        brakes = []
        steering_before = []
        throttle_before = []
        brake_before = []
        feedforward_steering_list = []
        feedback_steering_list = []
        pid_integrals = []
        pid_derivatives = []
        pid_errors = []
        lateral_errors = []
        heading_errors = []
        total_errors = []
        total_error_scaled_list = []
        calculated_steering_angles = []
        raw_steerings = []
        lateral_corrections = []
        path_curvature_inputs = []
        path_curvature_source_used_list = []
        path_curvature_primary_abs_list = []
        path_curvature_lane_abs_list = []
        curvature_primary_abs_list = []
        curvature_primary_source_list = []
        curvature_map_abs_list = []
        curvature_lane_context_abs_list = []
        curvature_preview_abs_list = []
        curvature_source_diverged_list = []
        curvature_map_authority_lost_list = []
        curvature_source_divergence_abs_list = []
        curvature_selection_reason_list = []
        map_health_ok_list = []
        track_match_ok_list = []
        map_segment_lookup_success_rate_list = []
        map_teleport_skip_count_list = []
        teleport_detected_list = []
        teleport_jump_m_list = []
        teleport_expected_motion_m_list = []
        teleport_motion_ratio_list = []
        teleport_guard_suppressed_list = []
        teleport_continuity_suspect_list = []
        teleport_guard_reason_code_list = []
        teleport_dynamic_threshold_m_list = []
        teleport_hard_override_threshold_m_list = []
        teleport_effective_dt_s_list = []
        teleport_unity_dt_s_list = []
        post_jump_cooldown_active_list = []
        post_jump_cooldown_frames_remaining_list = []
        post_jump_reason_code_list = []
        reference_velocity_effective_list = []
        map_odometer_jump_rate_list = []
        curvature_contract_consistent_controller_list = []
        curvature_contract_consistent_governor_list = []
        curvature_contract_consistent_intent_list = []
        curvature_contract_consistent_all_list = []
        curvature_contract_mismatch_reason_list = []
        straight_sign_flip_override_list = []
        straight_sign_flip_triggered_list = []
        straight_sign_flip_trigger_error_list = []
        straight_sign_flip_frames_remaining_list = []
        is_straight_list = []
        is_control_straight_proxy_list = []
        curve_upcoming_list = []
        curve_at_car_list = []
        curve_at_car_distance_remaining_m_list = []
        curve_phase_source_list = []
        curve_phase_use_preview_curvature_list = []
        curve_phase_preview_curvature_abs_list = []
        regime_preview_curvature_abs_list = []
        regime_preview_distance_m_list = []
        curve_phase_preview_curvature_valid_list = []
        curve_phase_preview_upcoming_list = []
        curve_phase_preview_enter_threshold_list = []
        curve_phase_preview_exit_threshold_list = []
        curve_scheduler_mode_list = []
        curve_phase_list = []
        curve_phase_raw_list = []
        curve_phase_state_list = []
        curve_phase_rearm_event_list = []
        curve_phase_entry_frames_list = []
        curve_phase_rearm_hold_frames_list = []
        curve_phase_term_preview_list = []
        curve_phase_term_path_list = []
        curve_phase_term_rise_list = []
        curve_phase_term_time_list = []
        curve_phase_curvature_rise_abs_list = []
        curve_preview_far_upcoming_list = []
        curve_preview_far_phase_list = []
        curve_local_phase_list = []
        curve_local_phase_raw_list = []
        curve_local_state_list = []
        curve_local_phase_source_list = []
        curve_local_entry_driver_list = []
        curve_local_entry_severity_list = []
        curve_local_entry_on_effective_list = []
        curve_local_phase_distance_start_effective_m_list = []
        curve_local_phase_time_start_effective_s_list = []
        curve_local_arm_ready_list = []
        curve_local_time_ready_list = []
        curve_local_in_curve_now_list = []
        curve_local_commit_ready_list = []
        curve_local_commit_driver_list = []
        curve_local_arm_phase_raw_list = []
        curve_local_sustain_phase_raw_list = []
        curve_local_path_sustain_active_list = []
        curve_local_distance_ready_list = []
        curve_local_distance_horizon_m_list = []
        curve_local_time_horizon_s_list = []
        curve_local_reentry_ready_list = []
        curve_activation_blocker_mode_list = []
        curve_local_arm_phase_deficit_list = []
        curve_local_arm_effect_score_list = []
        curve_local_arm_effect_heading_term_list = []
        curve_local_arm_effect_lateral_shift_term_list = []
        curve_local_arm_effect_time_support_term_list = []
        curve_local_dynamic_sustain_effect_score_list = []
        curve_preactivation_authority_weight_list = []
        curve_preactivation_authority_active_list = []
        curve_preactivation_blocker_mode_list = []
        curve_preactivation_preview_weight_list = []
        curve_preactivation_speed_weight_list = []
        curve_preactivation_curvature_weight_list = []
        curve_preactivation_distance_weight_list = []
        curve_preactivation_kappa_floor_list = []
        curve_preactivation_lookahead_target_list = []
        curve_preactivation_speed_cap_target_list = []
        curve_local_rearm_cooldown_active_list = []
        curve_local_force_straight_active_list = []
        curve_local_commit_streak_frames_list = []
        curve_intent_list = []
        curve_intent_raw_list = []
        curve_intent_state_list = []
        curve_intent_term_preview_list = []
        curve_intent_term_path_list = []
        curve_intent_term_rise_list = []
        curve_intent_confidence_list = []
        curve_intent_watchdog_triggered_list = []
        curve_intent_speed_guardrail_active_list = []
        curve_intent_speed_guardrail_cap_mps_list = []
        curve_intent_speed_guardrail_confidence_list = []
        curve_anticipation_score_list = []
        curve_anticipation_score_raw_list = []
        curve_anticipation_active_list = []
        curve_anticipation_source_list = []
        curve_anticipation_term_curvature_list = []
        curve_anticipation_term_heading_list = []
        curve_anticipation_term_far_rise_list = []
        curve_anticipation_distance_weight_list = []
        reference_lookahead_target_list = []
        reference_lookahead_target_pre_entry_guard_list = []
        reference_lookahead_after_slew_list = []
        reference_lookahead_active_list = []
        reference_lookahead_owner_nominal_target_list = []
        reference_lookahead_owner_commit_band_target_list = []
        reference_lookahead_owner_entry_progress_list = []
        reference_lookahead_owner_commit_distance_progress_list = []
        reference_lookahead_owner_commit_phase_progress_list = []
        reference_lookahead_owner_commit_progress_list = []
        reference_lookahead_owner_commit_distance_start_effective_m_list = []
        reference_lookahead_owner_commit_band_clamp_active_list = []
        reference_lookahead_owner_commit_band_clamp_delta_m_list = []
        reference_lookahead_local_gate_weight_list = []
        reference_lookahead_owner_mode_list = []
        reference_lookahead_entry_weight_source_list = []
        reference_lookahead_fallback_active_list = []
        reference_lookahead_entry_shorten_guard_active_list = []
        reference_lookahead_entry_shorten_guard_delta_m_list = []
        local_curve_reference_mode_list = []
        local_curve_reference_requested_mode_list = []
        local_curve_reference_active_list = []
        local_curve_reference_shadow_only_list = []
        local_curve_reference_shadow_promotion_active_list = []
        local_curve_reference_shadow_promotion_weight_list = []
        local_curve_reference_shadow_promotion_blend_floor_list = []
        local_curve_reference_shadow_promotion_reason_list = []
        local_curve_reference_guarded_bounded_active_list = []
        local_curve_reference_guarded_bounded_reason_list = []
        local_curve_reference_guarded_bounded_dwell_frames_list = []
        local_curve_reference_guarded_bounded_trigger_raw_delta_m_list = []
        local_curve_reference_guarded_bounded_exit_raw_delta_m_list = []
        local_curve_reference_guarded_bounded_trigger_weight_list = []
        local_curve_reference_guarded_bounded_blend_floor_list = []
        reference_distractor_guard_active_list = []
        reference_distractor_guard_reason_list = []
        reference_distractor_guard_dwell_frames_list = []
        reference_distractor_guard_trigger_center_error_m_list = []
        reference_distractor_guard_exit_center_error_m_list = []
        reference_distractor_guard_center_error_m_list = []
        reference_distractor_guard_width_error_m_list = []
        reference_distractor_guard_trigger_weight_list = []
        reference_distractor_guard_blend_weight_list = []
        reference_distractor_guard_expected_center_x_m_list = []
        reference_distractor_guard_expected_heading_rad_list = []
        reference_distractor_input_guard_active_list = []
        reference_distractor_input_guard_reason_list = []
        reference_distractor_input_guard_dwell_frames_list = []
        reference_distractor_input_guard_trigger_center_error_m_list = []
        reference_distractor_input_guard_exit_center_error_m_list = []
        reference_distractor_input_guard_center_error_m_list = []
        reference_distractor_input_guard_width_error_m_list = []
        reference_distractor_input_guard_trigger_weight_list = []
        reference_distractor_input_guard_expected_center_x_m_list = []
        reference_distractor_input_guard_synthetic_left_lane_x_m_list = []
        reference_distractor_input_guard_synthetic_right_lane_x_m_list = []
        reference_distractor_input_guard_synthetic_lane_width_m_list = []
        reference_distractor_input_guard_suppressed_lane_coeffs_list = []
        reference_distractor_input_guard_center_history_seeded_list = []
        local_curve_reference_valid_list = []
        local_curve_reference_source_list = []
        local_curve_reference_fallback_active_list = []
        local_curve_reference_fallback_reason_list = []
        local_curve_reference_blend_weight_list = []
        local_curve_reference_progress_weight_list = []
        local_curve_reference_arc_curvature_abs_list = []
        local_curve_reference_target_x_list = []
        local_curve_reference_target_y_list = []
        local_curve_reference_target_heading_list = []
        local_curve_reference_target_distance_m_list = []
        local_curve_reference_vs_planner_delta_m_list = []
        local_curve_reference_curve_direction_sign_list = []
        local_curve_reference_curve_progress_ratio_list = []
        local_curve_reference_distance_to_curve_start_m_list = []
        local_curve_reference_raw_delta_m_list = []
        local_curve_reference_capped_delta_m_list = []
        local_curve_reference_cap_active_list = []
        distance_to_next_curve_start_m_list = []
        time_to_next_curve_start_s_list = []
        is_road_straight_list = []
        road_curvature_valid_list = []
        road_curvature_abs_list = []
        road_curvature_source_list = []
        straight_oscillation_rate_list = []
        tuned_deadband_list = []
        tuned_error_smoothing_alpha_list = []
        lateral_grade_damping_list = []
        lateral_error_smoothing_alpha_effective_list = []
        # NEW: Control stale data tracking
        using_stale_perception_list = []
        stale_perception_reason_list = []
        emergency_stop_list = []
        e2e_front_ready_mono_s_list = []
        e2e_vehicle_ready_mono_s_list = []
        e2e_inputs_ready_mono_s_list = []
        e2e_control_sent_mono_s_list = []
        e2e_latency_ms_list = []
        e2e_latency_mode_list = []
        perf_perception_ms_list = []
        perf_planning_ms_list = []
        perf_control_ms_list = []
        perf_hdf5_write_ms_list = []
        perf_wait_input_ms_list = []
        target_speed_raw_list = []
        target_speed_post_limits_list = []
        target_speed_planned_list = []
        target_speed_final_list = []
        governor_target_speed_mps_list = []
        acc_target_speed_control_list = []
        planner_target_speed_applied_mps_list = []
        final_longitudinal_target_mps_list = []
        final_longitudinal_owner_code_list = []
        reference_velocity_source_code_list = []
        target_speed_slew_active_list = []
        target_speed_ramp_active_list = []
        speed_governor_active_limiter_code_list = []
        speed_governor_active_limiter_list = []
        speed_owner_binding_list = []
        speed_governor_comfort_speed_list = []
        speed_governor_preview_speed_list = []
        speed_governor_horizon_speed_list = []
        speed_governor_curve_cap_speed_list = []
        speed_governor_curve_cap_active_list = []
        speed_governor_curve_cap_reason_list = []
        speed_governor_curve_cap_margin_mps_list = []
        speed_governor_curve_cap_shadow_mode_list = []
        speed_governor_feasibility_backstop_active_list = []
        speed_governor_feasibility_backstop_speed_list = []
        speed_governor_cap_tracking_active_list = []
        speed_governor_cap_tracking_error_mps_list = []
        speed_governor_cap_tracking_mode_code_list = []
        speed_governor_cap_tracking_mode_list = []
        speed_governor_cap_tracking_recovery_frames_list = []
        speed_governor_cap_tracking_hard_ceiling_applied_list = []
        velocity_profile_speed_mps_list = []
        velocity_profile_active_list = []
        velocity_profile_station_m_list = []
        track_odometer_raw_m_list = []
        map_odometer_correction_m_list = []
        launch_throttle_cap_list = []
        launch_throttle_cap_active_list = []
        steering_pre_rate_limit_list = []
        steering_post_rate_limit_list = []
        steering_post_jerk_limit_list = []
        steering_post_sign_flip_list = []
        steering_post_hard_clip_list = []
        steering_post_smoothing_list = []
        steering_rate_limited_active_list = []
        steering_jerk_limited_active_list = []
        steering_hard_clip_active_list = []
        steering_smoothing_active_list = []
        steering_rate_limited_delta_list = []
        steering_jerk_limited_delta_list = []
        steering_hard_clip_delta_list = []
        steering_smoothing_delta_list = []
        steering_rate_limit_base_from_error_list = []
        steering_rate_limit_curve_scale_list = []
        steering_rate_limit_curve_metric_abs_list = []
        steering_rate_limit_curve_metric_source_list = []
        steering_rate_limit_curve_min_list = []
        steering_rate_limit_curve_max_list = []
        steering_rate_limit_scale_min_list = []
        steering_rate_limit_curve_regime_code_list = []
        steering_rate_limit_after_curve_list = []
        steering_rate_limit_after_floor_list = []
        steering_rate_limit_effective_list = []
        steering_rate_limit_effective_raw_list = []
        steering_rate_limit_effective_smoothed_list = []
        steering_rate_limit_transition_active_list = []
        steering_rate_limit_requested_delta_list = []
        steering_rate_limit_margin_list = []
        steering_rate_limit_unlock_delta_needed_list = []
        curve_entry_assist_active_list = []
        curve_entry_assist_triggered_list = []
        curve_entry_assist_rearm_frames_remaining_list = []
        dynamic_curve_authority_active_list = []
        dynamic_curve_rate_request_delta_list = []
        dynamic_curve_rate_deficit_list = []
        dynamic_curve_rate_boost_list = []
        dynamic_curve_jerk_boost_factor_list = []
        dynamic_curve_lateral_accel_est_g_list = []
        dynamic_curve_lateral_jerk_est_gps_list = []
        dynamic_curve_lateral_jerk_est_smoothed_gps_list = []
        dynamic_curve_speed_scale_list = []
        dynamic_curve_comfort_scale_list = []
        dynamic_curve_comfort_accel_gate_list = []
        dynamic_curve_comfort_jerk_penalty_list = []
        dynamic_curve_rate_boost_cap_effective_list = []
        dynamic_curve_jerk_boost_cap_effective_list = []
        dynamic_curve_hard_clip_boost_list = []
        dynamic_curve_hard_clip_boost_cap_effective_list = []
        dynamic_curve_hard_clip_limit_effective_list = []
        dynamic_curve_entry_governor_active_list = []
        dynamic_curve_entry_governor_scale_list = []
        dynamic_curve_authority_deficit_streak_list = []
        turn_feasibility_active_list = []
        turn_feasibility_infeasible_list = []
        turn_feasibility_curvature_abs_list = []
        turn_feasibility_speed_mps_list = []
        turn_feasibility_required_lat_accel_g_list = []
        turn_feasibility_comfort_limit_g_list = []
        turn_feasibility_peak_limit_g_list = []
        turn_feasibility_selected_limit_g_list = []
        turn_feasibility_guardband_g_list = []
        turn_feasibility_margin_g_list = []
        turn_feasibility_speed_limit_mps_list = []
        turn_feasibility_speed_delta_mps_list = []
        turn_feasibility_use_peak_bound_list = []
        curve_unwind_active_list = []
        curve_unwind_frames_remaining_list = []
        curve_unwind_progress_list = []
        curve_unwind_rate_scale_list = []
        curve_unwind_jerk_scale_list = []
        curve_unwind_integral_decay_applied_list = []
        curve_entry_schedule_active_list = []
        curve_entry_schedule_triggered_list = []
        curve_entry_schedule_handoff_triggered_list = []
        curve_entry_schedule_frames_remaining_list = []
        curve_commit_mode_active_list = []
        curve_commit_mode_triggered_list = []
        curve_commit_mode_handoff_triggered_list = []
        curve_commit_mode_frames_remaining_list = []
        steering_jerk_limit_effective_list = []
        steering_jerk_curve_scale_list = []
        steering_jerk_limit_requested_rate_delta_list = []
        steering_jerk_limit_allowed_rate_delta_list = []
        steering_jerk_limit_margin_list = []
        steering_jerk_limit_unlock_rate_delta_needed_list = []
        steering_authority_gap_list = []
        steering_transfer_ratio_list = []
        steering_first_limiter_stage_code_list = []
        pp_alpha_list = []
        pp_lookahead_distance_list = []
        pp_geometric_steering_list = []
        pp_feedback_steering_list = []
        pp_curve_local_floor_active_list = []
        pp_curve_local_floor_m_list = []
        pp_curve_local_lookahead_pre_floor_list = []
        pp_curve_local_lookahead_post_floor_list = []
        pp_curve_local_shorten_slew_active_list = []
        pp_curve_local_shorten_delta_m_list = []
        pp_ref_jump_clamped_list = []
        pp_stale_hold_active_list = []
        pp_steering_jerk_limited_list = []
        pp_profile_reversal_detected_list = []
        pp_profile_reversal_urgency_list = []
        pp_profile_effective_taper_list = []
        pp_effective_steering_rate_list = []
        pp_pipeline_bypass_active_list = []
        pp_speed_norm_scale_list = []
        pp_map_ff_applied_list = []
        # Lateral-error recovery term
        lateral_error_recovery_term_applied_rad_list = []
        lateral_error_recovery_smoothstep_weight_list = []
        lateral_error_recovery_e_lat_source_list = []
        lateral_error_recovery_shadow_mode_list = []
        mpc_feasible_list = []
        mpc_solver_status_list = []
        mpc_solve_time_ms_list = []
        mpc_e_lat_list = []
        mpc_e_heading_list = []
        mpc_heading_slip_steady_rad_list = []
        mpc_heading_slip_kappa_ref_list = []
        mpc_heading_lead_term_rad_list = []
        mpc_heading_lead_T_s_list = []
        mpc_heading_lead_kappa_bar_list = []
        mpc_heading_slip_lp_rad_list = []
        mpc_heading_state_rad_list = []
        mpc_kappa_ref_list = []
        mpc_kappa_bias_correction_list = []
        mpc_kappa_bias_ema_list = []
        mpc_leff_value_list = []
        mpc_leff_theta_list = []
        mpc_leff_P_list = []
        mpc_leff_innovation_list = []
        mpc_leff_update_count_list = []
        mpc_tire_cf_list = []
        mpc_tire_cr_list = []
        mpc_tire_ekf_innovation_list = []
        mpc_tire_ekf_P_trace_list = []
        mpc_tire_slip_angle_front_list = []
        mpc_tire_slip_angle_rear_list = []
        mpc_tire_understeer_gradient_list = []
        mpc_dynamic_model_active_list = []
        mpc_tire_ekf_update_count_list = []
        mpc_v_y_estimate_list = []
        mpc_yaw_rate_estimate_list = []
        mpc_yaw_rate_measurement_list = []
        mpc_imu_yaw_rate_raw_list = []
        mpc_unity_geometry_lf_list = []
        mpc_unity_geometry_lr_list = []
        mpc_unity_geometry_mass_list = []
        mpc_unity_geometry_iz_list = []
        mpc_unity_geometry_active_list = []
        mpc_kappa_bias_guard_active_list = []
        mpc_kappa_bias_guard_limit_list = []
        mpc_kappa_active_curve_preserve_ratio_list = []
        mpc_kappa_active_curve_preserve_active_list = []
        mpc_kappa_active_curve_preserve_weight_list = []
        mpc_kappa_active_mild_curve_authority_active_list = []
        mpc_kappa_active_mild_curve_authority_weight_list = []
        mpc_kappa_active_mild_curve_authority_ratio_list = []
        mpc_kappa_active_mild_curve_authority_reason_list = []
        mpc_kappa_active_mild_curve_authority_speed_weight_list = []
        mpc_kappa_active_mild_curve_authority_curvature_weight_list = []
        mpc_kappa_active_mild_curve_authority_gate_weight_list = []
        mpc_fallback_active_list = []
        mpc_consecutive_failures_list = []
        mpc_gt_cross_track_m_list = []
        mpc_gt_cross_track_at_car_m_list = []
        mpc_gt_cross_track_road_frame_at_car_m_list = []
        mpc_gt_cross_track_vehicle_frame_at_car_m_list = []
        mpc_gt_cross_track_lookahead_m_list = []
        mpc_gt_cross_track_source_code_list = []
        mpc_gt_cross_track_control_source_code_list = []
        mpc_e_lat_reference_source_list = []
        mpc_e_lat_reference_divergence_m_list = []
        mpc_e_lat_frenet_linearized_m_list = []
        mpc_e_lat_shadow_delta_m_list = []
        mpc_e_lat_frenet_shadow_mode_list = []
        reference_accel_mps2_list = []
        reference_accel_source_list = []
        acc_idm_accel_shadow_mps2_list = []
        mpc_gt_heading_error_rad_list = []
        mpc_using_ground_truth_list = []
        mpc_state_feedback_active_list = []
        lane_feedback_json_list = []
        route_intent_json_list = []
        mpc_kappa_preview_used_list = []
        mpc_kappa_preview_range_list = []
        regime_list = []
        regime_blend_weight_list = []
        regime_lateral_accel_mps2_list = []
        regime_lateral_accel_threshold_mps2_list = []
        stanley_active_list = []
        stanley_heading_term_list = []
        stanley_max_steer_rad_used_list = []
        stanley_crosstrack_term_list = []
        mpc_recovery_mode_suppressed_list = []
        mpc_last_steering_pre_modify_list = []
        mpc_last_steering_actual_list = []
        mpc_rate_limiter_active_list = []
        mpc_smith_raw_e_lat_list = []
        mpc_smith_e_lat_predicted_list = []
        mpc_smith_e_heading_predicted_list = []
        mpc_delay_frames_used_list = []
        mpc_r_steer_rate_effective_list = []
        mpc_actuator_model_active_list = []
        mpc_q_lat_effective_list = []
        mpc_preview_ld_m_list = []
        target_lane_index_list = []
        lane_change_target_lane_index_list = []
        lane_reference_source_list = []
        lane_change_state_list = []
        lane_change_reason_list = []
        lane_change_incentive_mps2_list = []
        lane_change_safety_margin_mps2_list = []
        lane_change_progress_list = []
        lane_change_duration_s_list = []
        lane_change_length_m_list = []
        lane_change_abort_clearance_m_list = []
        lane_change_in_lane_predicted_s_list = []
        lane_change_abort_turnaround_m_list = []
        lane_change_station_m_list = []
        lane_reference_offset_m_list = []
        lane_change_curvature_ref_list = []
        regime_blend_partner_cmd_list = []
        regime_blend_partner_source_list = []
        regime_blend_incoming_cmd_list = []
        lane_reference_cross_track_list = []
        interframe_steering_sent_list = []
        mpc_steering_normalized_list = []
        mpc_command_scale_list = []
        grade_compensation_active_list = []
        effective_max_accel_list = []
        diag_silent_elat_dropout_active_list = []
        mpc_elat_ramp_active_list = []
        nmpc_used_list = []
        nmpc_feasible_list = []
        nmpc_solve_time_ms_list = []
        nmpc_cost_list = []
        nmpc_iterations_list = []
        nmpc_fallback_active_list = []
        nmpc_consecutive_failures_list = []
        interframe_active_list = []
        interframe_updates_this_cycle_list = []
        interframe_total_count_list = []
        interframe_last_e_lat_list = []
        interframe_last_e_heading_list = []
        interframe_dt_actual_list = []
        accel_feedforward_list = []
        brake_feedforward_list = []
        accel_capped_list = []
        jerk_capped_list = []
        longitudinal_limiter_transition_active_list = []
        longitudinal_limiter_state_code_list = []
        longitudinal_accel_cmd_raw_list = []
        longitudinal_accel_tracking_measured_mps2_list = []
        longitudinal_speed_loop_accel_mps2_list = []
        profile_posted_limit_mps_list = []
        longitudinal_accel_cmd_smoothed_list = []
        longitudinal_acc_idm_floor_active_list = []
        longitudinal_acc_idm_floor_candidate_mps2_list = []

        for frame in frames:
            cc = frame.control_command
            timestamps.append(cc.timestamp)
            steerings.append(cc.steering)
            throttles.append(cc.throttle)
            brakes.append(cc.brake)
            steering_before.append(cc.steering_before_limits if cc.steering_before_limits is not None else cc.steering)
            throttle_before.append(cc.throttle_before_limits if cc.throttle_before_limits is not None else cc.throttle)
            brake_before.append(cc.brake_before_limits if cc.brake_before_limits is not None else cc.brake)
            feedforward_steering_list.append(getattr(cc, 'feedforward_steering', 0.0) or 0.0)
            feedback_steering_list.append(getattr(cc, 'feedback_steering', 0.0) or 0.0)
            accel_feedforward_list.append(getattr(cc, 'accel_feedforward', 0.0) or 0.0)
            brake_feedforward_list.append(getattr(cc, 'brake_feedforward', 0.0) or 0.0)
            accel_capped_list.append(1 if getattr(cc, 'longitudinal_accel_capped', False) else 0)
            jerk_capped_list.append(1 if getattr(cc, 'longitudinal_jerk_capped', False) else 0)
            longitudinal_limiter_transition_active_list.append(
                1 if getattr(cc, 'longitudinal_limiter_transition_active', False) else 0
            )
            longitudinal_limiter_state_code_list.append(
                float(getattr(cc, 'longitudinal_limiter_state_code', 0.0) or 0.0)
            )
            longitudinal_accel_cmd_raw_list.append(
                float(getattr(cc, 'longitudinal_accel_cmd_raw', 0.0) or 0.0)
            )
            _atm = getattr(cc, 'longitudinal_accel_tracking_measured_mps2', None)
            longitudinal_accel_tracking_measured_mps2_list.append(
                float(_atm) if _atm is not None else float('nan')
            )
            _sla = getattr(cc, 'longitudinal_speed_loop_accel_mps2', None)
            longitudinal_speed_loop_accel_mps2_list.append(
                float(_sla) if _sla is not None else float('nan')
            )
            _ppl = getattr(cc, 'profile_posted_limit_mps', None)
            profile_posted_limit_mps_list.append(
                float(_ppl) if _ppl is not None else float('nan')
            )
            longitudinal_accel_cmd_smoothed_list.append(
                float(getattr(cc, 'longitudinal_accel_cmd_smoothed', 0.0) or 0.0)
            )
            longitudinal_acc_idm_floor_active_list.append(
                int(getattr(cc, 'longitudinal_acc_idm_floor_active', 0) or 0)
            )
            # Preserve NaN sentinel when floor did not fire (candidate is float('nan'))
            _floor_cand = getattr(cc, 'longitudinal_acc_idm_floor_candidate_mps2', None)
            longitudinal_acc_idm_floor_candidate_mps2_list.append(
                float(_floor_cand) if _floor_cand is not None else float('nan')
            )
            pid_integrals.append(cc.pid_integral if cc.pid_integral is not None else 0.0)
            pid_derivatives.append(cc.pid_derivative if cc.pid_derivative is not None else 0.0)
            pid_errors.append(cc.pid_error if cc.pid_error is not None else 0.0)
            lateral_errors.append(cc.lateral_error if cc.lateral_error is not None else 0.0)
            heading_errors.append(cc.heading_error if cc.heading_error is not None else 0.0)
            total_errors.append(cc.total_error if cc.total_error is not None else 0.0)
            total_error_scaled_list.append(getattr(cc, 'total_error_scaled', 0.0) or 0.0)
            calculated_steering_angles.append(cc.calculated_steering_angle_deg if cc.calculated_steering_angle_deg is not None else 0.0)
            raw_steerings.append(cc.raw_steering if cc.raw_steering is not None else 0.0)
            lateral_corrections.append(cc.lateral_correction if cc.lateral_correction is not None else 0.0)
            path_curvature_inputs.append(cc.path_curvature_input if cc.path_curvature_input is not None else 0.0)
            path_curvature_source_used_list.append(
                str(getattr(cc, 'path_curvature_source_used', '') or '')
            )
            _path_primary_abs = getattr(cc, 'path_curvature_primary_abs', np.nan)
            path_curvature_primary_abs_list.append(
                float(_path_primary_abs) if _path_primary_abs is not None else np.nan
            )
            _path_lane_abs = getattr(cc, 'path_curvature_lane_abs', np.nan)
            path_curvature_lane_abs_list.append(
                float(_path_lane_abs) if _path_lane_abs is not None else np.nan
            )
            _curvature_primary_abs = getattr(cc, 'curvature_primary_abs', np.nan)
            curvature_primary_abs_list.append(
                float(_curvature_primary_abs) if _curvature_primary_abs is not None else np.nan
            )
            curvature_primary_source_list.append(
                str(getattr(cc, 'curvature_primary_source', '') or '')
            )
            _curvature_map_abs = getattr(cc, 'curvature_map_abs', np.nan)
            curvature_map_abs_list.append(
                float(_curvature_map_abs) if _curvature_map_abs is not None else np.nan
            )
            _curvature_lane_context_abs = getattr(cc, 'curvature_lane_context_abs', np.nan)
            curvature_lane_context_abs_list.append(
                float(_curvature_lane_context_abs)
                if _curvature_lane_context_abs is not None
                else np.nan
            )
            _curvature_preview_abs = getattr(cc, 'curvature_preview_abs', np.nan)
            curvature_preview_abs_list.append(
                float(_curvature_preview_abs) if _curvature_preview_abs is not None else np.nan
            )
            _curvature_source_diverged = getattr(cc, 'curvature_source_diverged', None)
            curvature_source_diverged_list.append(
                -1 if _curvature_source_diverged is None else (1 if bool(_curvature_source_diverged) else 0)
            )
            _curvature_map_authority_lost = getattr(
                cc, 'curvature_map_authority_lost', None
            )
            curvature_map_authority_lost_list.append(
                -1
                if _curvature_map_authority_lost is None
                else (1 if bool(_curvature_map_authority_lost) else 0)
            )
            _curvature_source_divergence_abs = getattr(cc, 'curvature_source_divergence_abs', np.nan)
            curvature_source_divergence_abs_list.append(
                float(_curvature_source_divergence_abs)
                if _curvature_source_divergence_abs is not None
                else np.nan
            )
            curvature_selection_reason_list.append(
                str(getattr(cc, 'curvature_selection_reason', '') or '')
            )
            _map_health_ok = getattr(cc, 'map_health_ok', None)
            map_health_ok_list.append(-1 if _map_health_ok is None else (1 if bool(_map_health_ok) else 0))
            _track_match_ok = getattr(cc, 'track_match_ok', None)
            track_match_ok_list.append(-1 if _track_match_ok is None else (1 if bool(_track_match_ok) else 0))
            _map_lookup_success_rate = getattr(cc, 'map_segment_lookup_success_rate', np.nan)
            map_segment_lookup_success_rate_list.append(
                float(_map_lookup_success_rate) if _map_lookup_success_rate is not None else np.nan
            )
            _map_teleport_skip_count = getattr(cc, 'map_teleport_skip_count', -1)
            map_teleport_skip_count_list.append(
                int(_map_teleport_skip_count) if _map_teleport_skip_count is not None else -1
            )
            _teleport_detected = getattr(cc, 'teleport_detected', False)
            teleport_detected_list.append(1 if bool(_teleport_detected) else 0)
            _teleport_jump_m = getattr(cc, 'teleport_jump_m', 0.0)
            teleport_jump_m_list.append(
                float(_teleport_jump_m) if _teleport_jump_m is not None else 0.0
            )
            _teleport_expected_motion_m = getattr(cc, 'teleport_expected_motion_m', np.nan)
            teleport_expected_motion_m_list.append(
                float(_teleport_expected_motion_m)
                if _teleport_expected_motion_m is not None
                else np.nan
            )
            _teleport_motion_ratio = getattr(cc, 'teleport_motion_ratio', np.nan)
            teleport_motion_ratio_list.append(
                float(_teleport_motion_ratio)
                if _teleport_motion_ratio is not None
                else np.nan
            )
            teleport_guard_suppressed_list.append(
                1 if getattr(cc, 'teleport_guard_suppressed', False) else 0
            )
            teleport_continuity_suspect_list.append(
                1 if getattr(cc, 'teleport_continuity_suspect', False) else 0
            )
            teleport_guard_reason_code_list.append(
                str(getattr(cc, 'teleport_guard_reason_code', '') or '')
            )
            _teleport_dynamic_threshold_m = getattr(cc, 'teleport_dynamic_threshold_m', np.nan)
            teleport_dynamic_threshold_m_list.append(
                float(_teleport_dynamic_threshold_m)
                if _teleport_dynamic_threshold_m is not None
                else np.nan
            )
            _teleport_hard_override_threshold_m = getattr(
                cc, 'teleport_hard_override_threshold_m', np.nan
            )
            teleport_hard_override_threshold_m_list.append(
                float(_teleport_hard_override_threshold_m)
                if _teleport_hard_override_threshold_m is not None
                else np.nan
            )
            _teleport_effective_dt_s = getattr(cc, 'teleport_effective_dt_s', np.nan)
            teleport_effective_dt_s_list.append(
                float(_teleport_effective_dt_s)
                if _teleport_effective_dt_s is not None
                else np.nan
            )
            _teleport_unity_dt_s = getattr(cc, 'teleport_unity_dt_s', np.nan)
            teleport_unity_dt_s_list.append(
                float(_teleport_unity_dt_s)
                if _teleport_unity_dt_s is not None
                else np.nan
            )
            post_jump_cooldown_active_list.append(
                1 if getattr(cc, 'post_jump_cooldown_active', False) else 0
            )
            post_jump_cooldown_frames_remaining_list.append(
                int(getattr(cc, 'post_jump_cooldown_frames_remaining', 0) or 0)
            )
            post_jump_reason_code_list.append(
                str(getattr(cc, 'post_jump_reason_code', '') or '')
            )
            _reference_velocity_effective = getattr(cc, 'reference_velocity_effective', np.nan)
            reference_velocity_effective_list.append(
                float(_reference_velocity_effective)
                if _reference_velocity_effective is not None
                else np.nan
            )
            _map_odometer_jump_rate = getattr(cc, 'map_odometer_jump_rate', np.nan)
            map_odometer_jump_rate_list.append(
                float(_map_odometer_jump_rate) if _map_odometer_jump_rate is not None else np.nan
            )
            _contract_consistent_controller = getattr(
                cc, 'curvature_contract_consistent_controller', None
            )
            curvature_contract_consistent_controller_list.append(
                -1
                if _contract_consistent_controller is None
                else (1 if bool(_contract_consistent_controller) else 0)
            )
            _contract_consistent_governor = getattr(
                cc, 'curvature_contract_consistent_governor', None
            )
            curvature_contract_consistent_governor_list.append(
                -1
                if _contract_consistent_governor is None
                else (1 if bool(_contract_consistent_governor) else 0)
            )
            _contract_consistent_intent = getattr(
                cc, 'curvature_contract_consistent_intent', None
            )
            curvature_contract_consistent_intent_list.append(
                -1
                if _contract_consistent_intent is None
                else (1 if bool(_contract_consistent_intent) else 0)
            )
            _contract_consistent_all = getattr(cc, 'curvature_contract_consistent_all', None)
            curvature_contract_consistent_all_list.append(
                -1
                if _contract_consistent_all is None
                else (1 if bool(_contract_consistent_all) else 0)
            )
            curvature_contract_mismatch_reason_list.append(
                str(getattr(cc, 'curvature_contract_mismatch_reason', '') or '')
            )
            straight_sign_flip_override_list.append(
                1 if getattr(cc, 'straight_sign_flip_override_active', False) else 0
            )
            straight_sign_flip_triggered_list.append(
                1 if getattr(cc, 'straight_sign_flip_triggered', False) else 0
            )
            straight_sign_flip_trigger_error_list.append(
                getattr(cc, 'straight_sign_flip_trigger_error', 0.0) or 0.0
            )
            straight_sign_flip_frames_remaining_list.append(
                int(getattr(cc, 'straight_sign_flip_frames_remaining', 0) or 0)
            )
            is_straight_list.append(1 if getattr(cc, 'is_straight', False) else 0)
            is_control_straight_proxy_list.append(
                1 if getattr(cc, 'is_control_straight_proxy', False) else 0
            )
            curve_upcoming_list.append(1 if getattr(cc, 'curve_upcoming', False) else 0)
            curve_at_car_list.append(1 if getattr(cc, 'curve_at_car', False) else 0)
            curve_at_car_distance_remaining_m_list.append(
                getattr(cc, 'curve_at_car_distance_remaining_m', np.nan)
            )
            curve_phase_source_list.append(
                str(getattr(cc, 'curve_phase_source', '') or '')
            )
            curve_phase_use_preview_curvature_list.append(
                1 if getattr(cc, 'curve_phase_use_preview_curvature', False) else 0
            )
            curve_phase_preview_curvature_abs_list.append(
                float(getattr(cc, 'curve_phase_preview_curvature_abs', 0.0) or 0.0)
            )
            regime_preview_curvature_abs_list.append(float(getattr(cc, 'regime_preview_curvature_abs', None) if getattr(cc, 'regime_preview_curvature_abs', None) is not None else float('nan')))
            regime_preview_distance_m_list.append(float(getattr(cc, 'regime_preview_distance_m', None) if getattr(cc, 'regime_preview_distance_m', None) is not None else float('nan')))
            curve_phase_preview_curvature_valid_list.append(
                1 if getattr(cc, 'curve_phase_preview_curvature_valid', False) else 0
            )
            curve_phase_preview_upcoming_list.append(
                1 if getattr(cc, 'curve_phase_preview_upcoming', False) else 0
            )
            curve_phase_preview_enter_threshold_list.append(
                float(getattr(cc, 'curve_phase_preview_enter_threshold', 0.0) or 0.0)
            )
            curve_phase_preview_exit_threshold_list.append(
                float(getattr(cc, 'curve_phase_preview_exit_threshold', 0.0) or 0.0)
            )
            curve_scheduler_mode_list.append(
                str(getattr(cc, 'curve_scheduler_mode', '') or '')
            )
            curve_phase_list.append(
                float(getattr(cc, 'curve_phase', 0.0) or 0.0)
            )
            curve_phase_raw_list.append(
                float(getattr(cc, 'curve_phase_raw', 0.0) or 0.0)
            )
            curve_phase_state_list.append(
                str(getattr(cc, 'curve_phase_state', '') or '')
            )
            curve_phase_rearm_event_list.append(
                1 if getattr(cc, 'curve_phase_rearm_event', False) else 0
            )
            curve_phase_entry_frames_list.append(
                int(getattr(cc, 'curve_phase_entry_frames', 0) or 0)
            )
            curve_phase_rearm_hold_frames_list.append(
                int(getattr(cc, 'curve_phase_rearm_hold_frames', 0) or 0)
            )
            curve_phase_term_preview_list.append(
                float(getattr(cc, 'curve_phase_term_preview', 0.0) or 0.0)
            )
            curve_phase_term_path_list.append(
                float(getattr(cc, 'curve_phase_term_path', 0.0) or 0.0)
            )
            curve_phase_term_rise_list.append(
                float(getattr(cc, 'curve_phase_term_rise', 0.0) or 0.0)
            )
            curve_phase_term_time_list.append(
                float(getattr(cc, 'curve_phase_term_time', 0.0) or 0.0)
            )
            curve_phase_curvature_rise_abs_list.append(
                float(getattr(cc, 'curve_phase_curvature_rise_abs', 0.0) or 0.0)
            )
            curve_preview_far_upcoming_list.append(
                1 if getattr(cc, 'curve_preview_far_upcoming', False) else 0
            )
            curve_preview_far_phase_list.append(
                float(getattr(cc, 'curve_preview_far_phase', 0.0) or 0.0)
            )
            curve_local_phase_list.append(
                float(getattr(cc, 'curve_local_phase', 0.0) or 0.0)
            )
            curve_local_phase_raw_list.append(
                float(getattr(cc, 'curve_local_phase_raw', 0.0) or 0.0)
            )
            curve_local_state_list.append(
                str(getattr(cc, 'curve_local_state', '') or '')
            )
            curve_local_phase_source_list.append(
                str(getattr(cc, 'curve_local_phase_source', '') or '')
            )
            curve_local_entry_driver_list.append(
                str(getattr(cc, 'curve_local_entry_driver', '') or '')
            )
            curve_local_entry_severity_list.append(
                float(getattr(cc, 'curve_local_entry_severity', 0.0) or 0.0)
            )
            curve_local_entry_on_effective_list.append(
                float(getattr(cc, 'curve_local_entry_on_effective', 0.0) or 0.0)
            )
            curve_local_phase_distance_start_effective_m_list.append(
                float(getattr(cc, 'curve_local_phase_distance_start_effective_m', 0.0) or 0.0)
            )
            curve_local_phase_time_start_effective_s_list.append(
                float(getattr(cc, 'curve_local_phase_time_start_effective_s', 0.0) or 0.0)
            )
            _curve_local_arm_ready = getattr(cc, 'curve_local_arm_ready', None)
            curve_local_arm_ready_list.append(
                -1 if _curve_local_arm_ready is None else (1 if bool(_curve_local_arm_ready) else 0)
            )
            _curve_local_time_ready = getattr(cc, 'curve_local_time_ready', None)
            curve_local_time_ready_list.append(
                -1 if _curve_local_time_ready is None else (1 if bool(_curve_local_time_ready) else 0)
            )
            _curve_local_in_curve_now = getattr(cc, 'curve_local_in_curve_now', None)
            curve_local_in_curve_now_list.append(
                -1 if _curve_local_in_curve_now is None else (1 if bool(_curve_local_in_curve_now) else 0)
            )
            _curve_local_commit_ready = getattr(cc, 'curve_local_commit_ready', None)
            curve_local_commit_ready_list.append(
                -1 if _curve_local_commit_ready is None else (1 if bool(_curve_local_commit_ready) else 0)
            )
            curve_local_commit_driver_list.append(
                str(getattr(cc, 'curve_local_commit_driver', '') or '')
            )
            curve_local_arm_phase_raw_list.append(
                float(getattr(cc, 'curve_local_arm_phase_raw', 0.0) or 0.0)
            )
            curve_local_sustain_phase_raw_list.append(
                float(getattr(cc, 'curve_local_sustain_phase_raw', 0.0) or 0.0)
            )
            _curve_local_path_sustain_active = getattr(cc, 'curve_local_path_sustain_active', None)
            curve_local_path_sustain_active_list.append(
                -1 if _curve_local_path_sustain_active is None else (1 if bool(_curve_local_path_sustain_active) else 0)
            )
            _curve_local_distance_ready = getattr(cc, 'curve_local_distance_ready', None)
            curve_local_distance_ready_list.append(
                -1 if _curve_local_distance_ready is None else (1 if bool(_curve_local_distance_ready) else 0)
            )
            _curve_local_distance_horizon_m = getattr(cc, 'curve_local_distance_horizon_m', np.nan)
            curve_local_distance_horizon_m_list.append(
                float(_curve_local_distance_horizon_m)
                if _curve_local_distance_horizon_m is not None
                else np.nan
            )
            _curve_local_time_horizon_s = getattr(cc, 'curve_local_time_horizon_s', np.nan)
            curve_local_time_horizon_s_list.append(
                float(_curve_local_time_horizon_s)
                if _curve_local_time_horizon_s is not None
                else np.nan
            )
            _curve_local_reentry_ready = getattr(cc, 'curve_local_reentry_ready', None)
            curve_local_reentry_ready_list.append(
                -1 if _curve_local_reentry_ready is None else (1 if bool(_curve_local_reentry_ready) else 0)
            )
            curve_activation_blocker_mode_list.append(
                str(getattr(cc, 'curve_activation_blocker_mode', '') or '')
            )
            curve_local_arm_phase_deficit_list.append(
                float(getattr(cc, 'curve_local_arm_phase_deficit', 0.0) or 0.0)
            )
            curve_local_arm_effect_score_list.append(
                float(getattr(cc, 'curve_local_arm_effect_score', 0.0) or 0.0)
            )
            curve_local_arm_effect_heading_term_list.append(
                float(getattr(cc, 'curve_local_arm_effect_heading_term', 0.0) or 0.0)
            )
            curve_local_arm_effect_lateral_shift_term_list.append(
                float(getattr(cc, 'curve_local_arm_effect_lateral_shift_term', 0.0) or 0.0)
            )
            curve_local_arm_effect_time_support_term_list.append(
                float(getattr(cc, 'curve_local_arm_effect_time_support_term', 0.0) or 0.0)
            )
            curve_local_dynamic_sustain_effect_score_list.append(
                float(getattr(cc, 'curve_local_dynamic_sustain_effect_score', 0.0) or 0.0)
            )
            curve_preactivation_authority_weight_list.append(
                float(getattr(cc, 'curve_preactivation_authority_weight', 0.0) or 0.0)
            )
            _curve_preactivation_active = getattr(cc, 'curve_preactivation_authority_active', None)
            curve_preactivation_authority_active_list.append(
                -1
                if _curve_preactivation_active is None
                else (1 if bool(_curve_preactivation_active) else 0)
            )
            curve_preactivation_blocker_mode_list.append(
                str(getattr(cc, 'curve_preactivation_blocker_mode', 'none') or 'none')
            )
            curve_preactivation_preview_weight_list.append(
                float(getattr(cc, 'curve_preactivation_preview_weight', 0.0) or 0.0)
            )
            curve_preactivation_speed_weight_list.append(
                float(getattr(cc, 'curve_preactivation_speed_weight', 0.0) or 0.0)
            )
            curve_preactivation_curvature_weight_list.append(
                float(getattr(cc, 'curve_preactivation_curvature_weight', 0.0) or 0.0)
            )
            curve_preactivation_distance_weight_list.append(
                float(getattr(cc, 'curve_preactivation_distance_weight', 0.0) or 0.0)
            )
            curve_preactivation_kappa_floor_list.append(
                float(getattr(cc, 'curve_preactivation_kappa_floor', 0.0) or 0.0)
            )
            _curve_preactivation_lookahead = getattr(
                cc, 'curve_preactivation_lookahead_target', np.nan
            )
            curve_preactivation_lookahead_target_list.append(
                float(_curve_preactivation_lookahead)
                if _curve_preactivation_lookahead is not None
                else np.nan
            )
            _curve_preactivation_speed_cap = getattr(
                cc, 'curve_preactivation_speed_cap_target', np.nan
            )
            curve_preactivation_speed_cap_target_list.append(
                float(_curve_preactivation_speed_cap)
                if _curve_preactivation_speed_cap is not None
                else np.nan
            )
            _curve_local_rearm = getattr(cc, 'curve_local_rearm_cooldown_active', None)
            curve_local_rearm_cooldown_active_list.append(
                -1 if _curve_local_rearm is None else (1 if bool(_curve_local_rearm) else 0)
            )
            _curve_local_force = getattr(cc, 'curve_local_force_straight_active', None)
            curve_local_force_straight_active_list.append(
                -1 if _curve_local_force is None else (1 if bool(_curve_local_force) else 0)
            )
            curve_local_commit_streak_frames_list.append(
                int(getattr(cc, 'curve_local_commit_streak_frames', 0) or 0)
            )
            curve_intent_list.append(
                float(getattr(cc, 'curve_intent', 0.0) or 0.0)
            )
            curve_intent_raw_list.append(
                float(getattr(cc, 'curve_intent_raw', 0.0) or 0.0)
            )
            curve_intent_state_list.append(
                str(getattr(cc, 'curve_intent_state', '') or '')
            )
            curve_intent_term_preview_list.append(
                float(getattr(cc, 'curve_intent_term_preview', 0.0) or 0.0)
            )
            curve_intent_term_path_list.append(
                float(getattr(cc, 'curve_intent_term_path', 0.0) or 0.0)
            )
            curve_intent_term_rise_list.append(
                float(getattr(cc, 'curve_intent_term_rise', 0.0) or 0.0)
            )
            _curve_intent_confidence = getattr(cc, 'curve_intent_confidence', np.nan)
            curve_intent_confidence_list.append(
                float(_curve_intent_confidence) if _curve_intent_confidence is not None else np.nan
            )
            _curve_intent_watchdog_triggered = getattr(cc, 'curve_intent_watchdog_triggered', None)
            curve_intent_watchdog_triggered_list.append(
                -1
                if _curve_intent_watchdog_triggered is None
                else (1 if bool(_curve_intent_watchdog_triggered) else 0)
            )
            curve_intent_speed_guardrail_active_list.append(
                1 if getattr(cc, 'curve_intent_speed_guardrail_active', False) else 0
            )
            curve_intent_speed_guardrail_cap_mps_list.append(
                float(getattr(cc, 'curve_intent_speed_guardrail_cap_mps', 0.0) or 0.0)
            )
            _curve_intent_guard_conf = getattr(cc, 'curve_intent_speed_guardrail_confidence', np.nan)
            curve_intent_speed_guardrail_confidence_list.append(
                float(_curve_intent_guard_conf) if _curve_intent_guard_conf is not None else np.nan
            )
            curve_anticipation_score_list.append(
                float(getattr(cc, 'curve_anticipation_score', 0.0) or 0.0)
            )
            curve_anticipation_score_raw_list.append(
                float(getattr(cc, 'curve_anticipation_score_raw', 0.0) or 0.0)
            )
            curve_anticipation_active_list.append(
                1 if getattr(cc, 'curve_anticipation_active', False) else 0
            )
            curve_anticipation_source_list.append(
                str(getattr(cc, 'curve_anticipation_source', '') or '')
            )
            curve_anticipation_term_curvature_list.append(
                float(getattr(cc, 'curve_anticipation_term_curvature', 0.0) or 0.0)
            )
            curve_anticipation_term_heading_list.append(
                float(getattr(cc, 'curve_anticipation_term_heading', 0.0) or 0.0)
            )
            curve_anticipation_term_far_rise_list.append(
                float(getattr(cc, 'curve_anticipation_term_far_rise', 0.0) or 0.0)
            )
            curve_anticipation_distance_weight_list.append(
                float(getattr(cc, 'curve_anticipation_distance_weight', 1.0) or 1.0)
            )
            reference_lookahead_target_list.append(
                float(getattr(cc, 'reference_lookahead_target', 0.0) or 0.0)
            )
            reference_lookahead_target_pre_entry_guard_list.append(
                float(getattr(cc, 'reference_lookahead_target_pre_entry_guard', 0.0) or 0.0)
            )
            reference_lookahead_after_slew_list.append(
                float(getattr(cc, 'reference_lookahead_after_slew', 0.0) or 0.0)
            )
            reference_lookahead_active_list.append(
                float(getattr(cc, 'reference_lookahead_active', 0.0) or 0.0)
            )
            reference_lookahead_owner_nominal_target_list.append(
                float(getattr(cc, 'reference_lookahead_owner_nominal_target', 0.0) or 0.0)
            )
            reference_lookahead_owner_commit_band_target_list.append(
                float(getattr(cc, 'reference_lookahead_owner_commit_band_target', 0.0) or 0.0)
            )
            reference_lookahead_owner_entry_progress_list.append(
                float(getattr(cc, 'reference_lookahead_owner_entry_progress', 0.0) or 0.0)
            )
            reference_lookahead_owner_commit_distance_progress_list.append(
                float(getattr(cc, 'reference_lookahead_owner_commit_distance_progress', 0.0) or 0.0)
            )
            reference_lookahead_owner_commit_phase_progress_list.append(
                float(getattr(cc, 'reference_lookahead_owner_commit_phase_progress', 0.0) or 0.0)
            )
            reference_lookahead_owner_commit_progress_list.append(
                float(getattr(cc, 'reference_lookahead_owner_commit_progress', 0.0) or 0.0)
            )
            reference_lookahead_owner_commit_distance_start_effective_m_list.append(
                float(
                    getattr(
                        cc,
                        'reference_lookahead_owner_commit_distance_start_effective_m',
                        0.0,
                    )
                    or 0.0
                )
            )
            _reference_lookahead_owner_commit_band_clamp_active = getattr(
                cc, 'reference_lookahead_owner_commit_band_clamp_active', None
            )
            reference_lookahead_owner_commit_band_clamp_active_list.append(
                -1
                if _reference_lookahead_owner_commit_band_clamp_active is None
                else (1 if bool(_reference_lookahead_owner_commit_band_clamp_active) else 0)
            )
            reference_lookahead_owner_commit_band_clamp_delta_m_list.append(
                float(
                    getattr(cc, 'reference_lookahead_owner_commit_band_clamp_delta_m', 0.0)
                    or 0.0
                )
            )
            reference_lookahead_local_gate_weight_list.append(
                float(getattr(cc, 'reference_lookahead_local_gate_weight', 0.0) or 0.0)
            )
            reference_lookahead_owner_mode_list.append(
                str(getattr(cc, 'reference_lookahead_owner_mode', '') or '')
            )
            reference_lookahead_entry_weight_source_list.append(
                str(getattr(cc, 'reference_lookahead_entry_weight_source', '') or '')
            )
            _reference_lookahead_fallback_active = getattr(
                cc, 'reference_lookahead_fallback_active', None
            )
            reference_lookahead_fallback_active_list.append(
                -1
                if _reference_lookahead_fallback_active is None
                else (1 if bool(_reference_lookahead_fallback_active) else 0)
            )
            _entry_shorten_guard_active = getattr(
                cc, 'reference_lookahead_entry_shorten_guard_active', None
            )
            reference_lookahead_entry_shorten_guard_active_list.append(
                -1 if _entry_shorten_guard_active is None else (1 if bool(_entry_shorten_guard_active) else 0)
            )
            reference_lookahead_entry_shorten_guard_delta_m_list.append(
                float(getattr(cc, 'reference_lookahead_entry_shorten_guard_delta_m', 0.0) or 0.0)
            )
            local_curve_reference_mode_list.append(
                str(getattr(cc, 'local_curve_reference_mode', '') or '')
            )
            local_curve_reference_requested_mode_list.append(
                str(getattr(cc, 'local_curve_reference_requested_mode', '') or '')
            )
            _local_curve_reference_active = getattr(cc, 'local_curve_reference_active', None)
            local_curve_reference_active_list.append(
                -1 if _local_curve_reference_active is None else (1 if bool(_local_curve_reference_active) else 0)
            )
            _local_curve_reference_shadow_only = getattr(cc, 'local_curve_reference_shadow_only', None)
            local_curve_reference_shadow_only_list.append(
                -1 if _local_curve_reference_shadow_only is None else (1 if bool(_local_curve_reference_shadow_only) else 0)
            )
            _local_curve_reference_shadow_promotion_active = getattr(
                cc, 'local_curve_reference_shadow_promotion_active', None
            )
            local_curve_reference_shadow_promotion_active_list.append(
                -1 if _local_curve_reference_shadow_promotion_active is None else (1 if bool(_local_curve_reference_shadow_promotion_active) else 0)
            )
            local_curve_reference_shadow_promotion_weight_list.append(
                float(getattr(cc, 'local_curve_reference_shadow_promotion_weight', 0.0) or 0.0)
            )
            local_curve_reference_shadow_promotion_blend_floor_list.append(
                float(
                    getattr(
                        cc,
                        'local_curve_reference_shadow_promotion_blend_floor',
                        0.0,
                    )
                    or 0.0
                )
            )
            local_curve_reference_shadow_promotion_reason_list.append(
                str(getattr(cc, 'local_curve_reference_shadow_promotion_reason', '') or '')
            )
            _local_curve_reference_guarded_bounded_active = getattr(
                cc, 'local_curve_reference_guarded_bounded_active', None
            )
            local_curve_reference_guarded_bounded_active_list.append(
                -1
                if _local_curve_reference_guarded_bounded_active is None
                else (1 if bool(_local_curve_reference_guarded_bounded_active) else 0)
            )
            local_curve_reference_guarded_bounded_reason_list.append(
                str(getattr(cc, 'local_curve_reference_guarded_bounded_reason', 'inactive') or 'inactive')
            )
            local_curve_reference_guarded_bounded_dwell_frames_list.append(
                int(getattr(cc, 'local_curve_reference_guarded_bounded_dwell_frames', 0) or 0)
            )
            local_curve_reference_guarded_bounded_trigger_raw_delta_m_list.append(
                float(_guard_trigger_raw_delta)
                if (
                    (_guard_trigger_raw_delta := getattr(
                        cc,
                        'local_curve_reference_guarded_bounded_trigger_raw_delta_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            local_curve_reference_guarded_bounded_exit_raw_delta_m_list.append(
                float(_guard_exit_raw_delta)
                if (
                    (_guard_exit_raw_delta := getattr(
                        cc,
                        'local_curve_reference_guarded_bounded_exit_raw_delta_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            local_curve_reference_guarded_bounded_trigger_weight_list.append(
                float(
                    getattr(
                        cc,
                        'local_curve_reference_guarded_bounded_trigger_weight',
                        0.0,
                    )
                    or 0.0
                )
            )
            local_curve_reference_guarded_bounded_blend_floor_list.append(
                float(
                    getattr(
                        cc,
                        'local_curve_reference_guarded_bounded_blend_floor',
                        0.0,
                    )
                    or 0.0
                )
            )
            _reference_distractor_guard_active = getattr(
                cc, 'reference_distractor_guard_active', None
            )
            reference_distractor_guard_active_list.append(
                -1
                if _reference_distractor_guard_active is None
                else (1 if bool(_reference_distractor_guard_active) else 0)
            )
            reference_distractor_guard_reason_list.append(
                str(getattr(cc, 'reference_distractor_guard_reason', 'inactive') or 'inactive')
            )
            reference_distractor_guard_dwell_frames_list.append(
                int(getattr(cc, 'reference_distractor_guard_dwell_frames', 0) or 0)
            )
            reference_distractor_guard_trigger_center_error_m_list.append(
                float(_ref_guard_trigger_center)
                if (
                    (_ref_guard_trigger_center := getattr(
                        cc,
                        'reference_distractor_guard_trigger_center_error_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_guard_exit_center_error_m_list.append(
                float(_ref_guard_exit_center)
                if (
                    (_ref_guard_exit_center := getattr(
                        cc,
                        'reference_distractor_guard_exit_center_error_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_guard_center_error_m_list.append(
                float(getattr(cc, 'reference_distractor_guard_center_error_m', 0.0) or 0.0)
            )
            reference_distractor_guard_width_error_m_list.append(
                float(getattr(cc, 'reference_distractor_guard_width_error_m', 0.0) or 0.0)
            )
            reference_distractor_guard_trigger_weight_list.append(
                float(getattr(cc, 'reference_distractor_guard_trigger_weight', 0.0) or 0.0)
            )
            reference_distractor_guard_blend_weight_list.append(
                float(getattr(cc, 'reference_distractor_guard_blend_weight', 0.0) or 0.0)
            )
            reference_distractor_guard_expected_center_x_m_list.append(
                float(_ref_guard_expected_center)
                if (
                    (_ref_guard_expected_center := getattr(
                        cc,
                        'reference_distractor_guard_expected_center_x_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_guard_expected_heading_rad_list.append(
                float(getattr(cc, 'reference_distractor_guard_expected_heading_rad', 0.0) or 0.0)
            )
            _reference_distractor_input_guard_active = getattr(
                cc, 'reference_distractor_input_guard_active', None
            )
            reference_distractor_input_guard_active_list.append(
                -1
                if _reference_distractor_input_guard_active is None
                else (1 if bool(_reference_distractor_input_guard_active) else 0)
            )
            reference_distractor_input_guard_reason_list.append(
                str(getattr(cc, 'reference_distractor_input_guard_reason', 'inactive') or 'inactive')
            )
            reference_distractor_input_guard_dwell_frames_list.append(
                int(getattr(cc, 'reference_distractor_input_guard_dwell_frames', 0) or 0)
            )
            reference_distractor_input_guard_trigger_center_error_m_list.append(
                float(_input_guard_trigger_center)
                if (
                    (_input_guard_trigger_center := getattr(
                        cc,
                        'reference_distractor_input_guard_trigger_center_error_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_input_guard_exit_center_error_m_list.append(
                float(_input_guard_exit_center)
                if (
                    (_input_guard_exit_center := getattr(
                        cc,
                        'reference_distractor_input_guard_exit_center_error_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_input_guard_center_error_m_list.append(
                float(getattr(cc, 'reference_distractor_input_guard_center_error_m', 0.0) or 0.0)
            )
            reference_distractor_input_guard_width_error_m_list.append(
                float(getattr(cc, 'reference_distractor_input_guard_width_error_m', 0.0) or 0.0)
            )
            reference_distractor_input_guard_trigger_weight_list.append(
                float(getattr(cc, 'reference_distractor_input_guard_trigger_weight', 0.0) or 0.0)
            )
            reference_distractor_input_guard_expected_center_x_m_list.append(
                float(_input_guard_expected_center)
                if (
                    (_input_guard_expected_center := getattr(
                        cc,
                        'reference_distractor_input_guard_expected_center_x_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_input_guard_synthetic_left_lane_x_m_list.append(
                float(_input_guard_left_lane)
                if (
                    (_input_guard_left_lane := getattr(
                        cc,
                        'reference_distractor_input_guard_synthetic_left_lane_x_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_input_guard_synthetic_right_lane_x_m_list.append(
                float(_input_guard_right_lane)
                if (
                    (_input_guard_right_lane := getattr(
                        cc,
                        'reference_distractor_input_guard_synthetic_right_lane_x_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            reference_distractor_input_guard_synthetic_lane_width_m_list.append(
                float(_input_guard_lane_width)
                if (
                    (_input_guard_lane_width := getattr(
                        cc,
                        'reference_distractor_input_guard_synthetic_lane_width_m',
                        np.nan,
                    ))
                    is not None
                )
                else np.nan
            )
            _reference_distractor_input_guard_suppressed_lane_coeffs = getattr(
                cc, 'reference_distractor_input_guard_suppressed_lane_coeffs', None
            )
            reference_distractor_input_guard_suppressed_lane_coeffs_list.append(
                -1
                if _reference_distractor_input_guard_suppressed_lane_coeffs is None
                else (1 if bool(_reference_distractor_input_guard_suppressed_lane_coeffs) else 0)
            )
            _reference_distractor_input_guard_center_history_seeded = getattr(
                cc, 'reference_distractor_input_guard_center_history_seeded', None
            )
            reference_distractor_input_guard_center_history_seeded_list.append(
                -1
                if _reference_distractor_input_guard_center_history_seeded is None
                else (1 if bool(_reference_distractor_input_guard_center_history_seeded) else 0)
            )
            _local_curve_reference_valid = getattr(cc, 'local_curve_reference_valid', None)
            local_curve_reference_valid_list.append(
                -1 if _local_curve_reference_valid is None else (1 if bool(_local_curve_reference_valid) else 0)
            )
            local_curve_reference_source_list.append(
                str(getattr(cc, 'local_curve_reference_source', '') or '')
            )
            _local_curve_reference_fallback_active = getattr(
                cc, 'local_curve_reference_fallback_active', None
            )
            local_curve_reference_fallback_active_list.append(
                -1 if _local_curve_reference_fallback_active is None else (1 if bool(_local_curve_reference_fallback_active) else 0)
            )
            local_curve_reference_fallback_reason_list.append(
                str(getattr(cc, 'local_curve_reference_fallback_reason', '') or '')
            )
            local_curve_reference_blend_weight_list.append(
                float(getattr(cc, 'local_curve_reference_blend_weight', 0.0) or 0.0)
            )
            local_curve_reference_progress_weight_list.append(
                float(getattr(cc, 'local_curve_reference_progress_weight', 0.0) or 0.0)
            )
            local_curve_reference_arc_curvature_abs_list.append(
                float(getattr(cc, 'local_curve_reference_arc_curvature_abs', 0.0) or 0.0)
            )
            local_curve_reference_target_x_list.append(
                float(getattr(cc, 'local_curve_reference_target_x', 0.0) or 0.0)
            )
            local_curve_reference_target_y_list.append(
                float(getattr(cc, 'local_curve_reference_target_y', 0.0) or 0.0)
            )
            local_curve_reference_target_heading_list.append(
                float(getattr(cc, 'local_curve_reference_target_heading', 0.0) or 0.0)
            )
            local_curve_reference_target_distance_m_list.append(
                float(getattr(cc, 'local_curve_reference_target_distance_m', 0.0) or 0.0)
            )
            local_curve_reference_vs_planner_delta_m_list.append(
                float(getattr(cc, 'local_curve_reference_vs_planner_delta_m', 0.0) or 0.0)
            )
            local_curve_reference_curve_direction_sign_list.append(
                float(getattr(cc, 'local_curve_reference_curve_direction_sign', 0.0) or 0.0)
            )
            local_curve_reference_curve_progress_ratio_list.append(
                float(getattr(cc, 'local_curve_reference_curve_progress_ratio', -1.0) or -1.0)
            )
            local_curve_reference_distance_to_curve_start_m_list.append(
                float(getattr(cc, 'local_curve_reference_distance_to_curve_start_m', -1.0) or -1.0)
            )
            local_curve_reference_raw_delta_m_list.append(
                float(getattr(cc, 'local_curve_reference_raw_delta_m', 0.0) or 0.0)
            )
            local_curve_reference_capped_delta_m_list.append(
                float(getattr(cc, 'local_curve_reference_capped_delta_m', 0.0) or 0.0)
            )
            local_curve_reference_cap_active_list.append(
                int(bool(getattr(cc, 'local_curve_reference_cap_active', False)))
            )
            distance_to_next_curve_start = getattr(cc, 'distance_to_next_curve_start_m', np.nan)
            distance_to_next_curve_start_m_list.append(
                float(distance_to_next_curve_start)
                if distance_to_next_curve_start is not None
                else np.nan
            )
            time_to_next_curve_start = getattr(cc, 'time_to_next_curve_start_s', np.nan)
            time_to_next_curve_start_s_list.append(
                float(time_to_next_curve_start)
                if time_to_next_curve_start is not None
                else np.nan
            )
            is_road_straight_list.append(
                1 if getattr(cc, 'is_road_straight', False) else 0
            )
            road_curvature_valid_list.append(
                1 if getattr(cc, 'road_curvature_valid', False) else 0
            )
            road_curvature_abs_list.append(
                getattr(cc, 'road_curvature_abs', 0.0) or 0.0
            )
            road_curvature_source_list.append(
                getattr(cc, 'road_curvature_source', None) or ''
            )
            straight_oscillation_rate_list.append(getattr(cc, 'straight_oscillation_rate', 0.0) or 0.0)
            tuned_deadband_list.append(getattr(cc, 'tuned_deadband', 0.0) or 0.0)
            tuned_error_smoothing_alpha_list.append(getattr(cc, 'tuned_error_smoothing_alpha', 0.0) or 0.0)
            lateral_grade_damping_list.append(
                float(getattr(cc, 'lateral_grade_damping', 0.0) or 0.0)
            )
            lateral_error_smoothing_alpha_effective_list.append(
                float(getattr(cc, 'lateral_error_smoothing_alpha_effective', 0.0) or 0.0)
            )
            # NEW: Control stale data tracking
            using_stale_perception_list.append(cc.using_stale_perception if hasattr(cc, 'using_stale_perception') else False)
            stale_perception_reason_list.append(cc.stale_perception_reason if hasattr(cc, 'stale_perception_reason') and cc.stale_perception_reason else "")
            emergency_stop_list.append(1 if getattr(cc, 'emergency_stop', False) else 0)
            e2e_front_ready_mono_s_list.append(
                float(getattr(cc, 'e2e_front_ready_mono_s', np.nan))
                if getattr(cc, 'e2e_front_ready_mono_s', None) is not None
                else np.nan
            )
            e2e_vehicle_ready_mono_s_list.append(
                float(getattr(cc, 'e2e_vehicle_ready_mono_s', np.nan))
                if getattr(cc, 'e2e_vehicle_ready_mono_s', None) is not None
                else np.nan
            )
            e2e_inputs_ready_mono_s_list.append(
                float(getattr(cc, 'e2e_inputs_ready_mono_s', np.nan))
                if getattr(cc, 'e2e_inputs_ready_mono_s', None) is not None
                else np.nan
            )
            e2e_control_sent_mono_s_list.append(
                float(getattr(cc, 'e2e_control_sent_mono_s', np.nan))
                if getattr(cc, 'e2e_control_sent_mono_s', None) is not None
                else np.nan
            )
            e2e_latency_ms_list.append(
                float(getattr(cc, 'e2e_latency_ms', np.nan))
                if getattr(cc, 'e2e_latency_ms', None) is not None
                else np.nan
            )
            e2e_latency_mode_list.append(
                str(getattr(cc, 'e2e_latency_mode', '') or '')
            )
            perf_perception_ms_list.append(
                float(getattr(cc, "perf_perception_ms", np.nan))
                if getattr(cc, "perf_perception_ms", None) is not None
                else np.nan
            )
            perf_planning_ms_list.append(
                float(getattr(cc, "perf_planning_ms", np.nan))
                if getattr(cc, "perf_planning_ms", None) is not None
                else np.nan
            )
            perf_control_ms_list.append(
                float(getattr(cc, "perf_control_ms", np.nan))
                if getattr(cc, "perf_control_ms", None) is not None
                else np.nan
            )
            perf_hdf5_write_ms_list.append(
                float(getattr(cc, "perf_hdf5_write_ms", np.nan))
                if getattr(cc, "perf_hdf5_write_ms", None) is not None
                else np.nan
            )
            perf_wait_input_ms_list.append(
                float(getattr(cc, "perf_wait_input_ms", np.nan))
                if getattr(cc, "perf_wait_input_ms", None) is not None
                else np.nan
            )
            target_speed_raw_list.append(getattr(cc, 'target_speed_raw', 0.0) or 0.0)
            target_speed_post_limits_list.append(getattr(cc, 'target_speed_post_limits', 0.0) or 0.0)
            target_speed_planned_list.append(getattr(cc, 'target_speed_planned', 0.0) or 0.0)
            target_speed_final_list.append(getattr(cc, 'target_speed_final', 0.0) or 0.0)
            _governor_target_speed = getattr(cc, 'governor_target_speed_mps', np.nan)
            governor_target_speed_mps_list.append(
                float(_governor_target_speed) if _governor_target_speed is not None else np.nan
            )
            _acc_target_speed_control = getattr(cc, 'acc_target_speed_mps', np.nan)
            acc_target_speed_control_list.append(
                float(_acc_target_speed_control) if _acc_target_speed_control is not None else np.nan
            )
            _planner_target_speed_applied = getattr(cc, 'planner_target_speed_applied_mps', np.nan)
            planner_target_speed_applied_mps_list.append(
                float(_planner_target_speed_applied) if _planner_target_speed_applied is not None else np.nan
            )
            _final_longitudinal_target = getattr(cc, 'final_longitudinal_target_mps', np.nan)
            final_longitudinal_target_mps_list.append(
                float(_final_longitudinal_target) if _final_longitudinal_target is not None else np.nan
            )
            final_longitudinal_owner_code_list.append(
                str(getattr(cc, 'final_longitudinal_owner_code', '') or '')
            )
            reference_velocity_source_code_list.append(
                str(getattr(cc, 'reference_velocity_source_code', '') or '')
            )
            target_speed_slew_active_list.append(1 if getattr(cc, 'target_speed_slew_active', False) else 0)
            target_speed_ramp_active_list.append(1 if getattr(cc, 'target_speed_ramp_active', False) else 0)
            speed_governor_active_limiter_code_list.append(
                float(getattr(cc, 'speed_governor_active_limiter_code', 0.0) or 0.0)
            )
            speed_governor_active_limiter_list.append(
                str(getattr(cc, 'speed_governor_active_limiter', 'none') or 'none')
            )
            speed_owner_binding_list.append(str(getattr(cc, 'speed_owner_binding', 'none') or 'none'))
            speed_governor_comfort_speed_list.append(
                getattr(cc, 'speed_governor_comfort_speed', -1.0) or -1.0
            )
            speed_governor_preview_speed_list.append(
                getattr(cc, 'speed_governor_preview_speed', -1.0) or -1.0
            )
            speed_governor_horizon_speed_list.append(
                getattr(cc, 'speed_governor_horizon_speed', -1.0) or -1.0
            )
            speed_governor_curve_cap_speed_list.append(
                getattr(cc, 'speed_governor_curve_cap_speed', -1.0) or -1.0
            )
            speed_governor_curve_cap_active_list.append(
                1 if getattr(cc, 'speed_governor_curve_cap_active', False) else 0
            )
            speed_governor_curve_cap_reason_list.append(
                str(getattr(cc, 'speed_governor_curve_cap_reason', '') or '')
            )
            speed_governor_curve_cap_margin_mps_list.append(
                float(getattr(cc, 'speed_governor_curve_cap_margin_mps', 0.0) or 0.0)
            )
            speed_governor_curve_cap_shadow_mode_list.append(
                1 if getattr(cc, 'speed_governor_curve_cap_shadow_mode', False) else 0
            )
            _backstop_active = getattr(cc, 'speed_governor_feasibility_backstop_active', None)
            speed_governor_feasibility_backstop_active_list.append(
                -1 if _backstop_active is None else (1 if bool(_backstop_active) else 0)
            )
            _backstop_speed = getattr(cc, 'speed_governor_feasibility_backstop_speed', np.nan)
            speed_governor_feasibility_backstop_speed_list.append(
                float(_backstop_speed) if _backstop_speed is not None else np.nan
            )
            speed_governor_cap_tracking_active_list.append(
                1 if getattr(cc, 'speed_governor_cap_tracking_active', False) else 0
            )
            _cap_tracking_error = getattr(cc, 'speed_governor_cap_tracking_error_mps', np.nan)
            speed_governor_cap_tracking_error_mps_list.append(
                float(_cap_tracking_error) if _cap_tracking_error is not None else np.nan
            )
            speed_governor_cap_tracking_mode_code_list.append(
                float(getattr(cc, 'speed_governor_cap_tracking_mode_code', 0.0) or 0.0)
            )
            speed_governor_cap_tracking_mode_list.append(
                str(getattr(cc, 'speed_governor_cap_tracking_mode', 'inactive') or 'inactive')
            )
            speed_governor_cap_tracking_recovery_frames_list.append(
                int(getattr(cc, 'speed_governor_cap_tracking_recovery_frames', 0) or 0)
            )
            speed_governor_cap_tracking_hard_ceiling_applied_list.append(
                1 if getattr(cc, 'speed_governor_cap_tracking_hard_ceiling_applied', False) else 0
            )
            velocity_profile_speed_mps_list.append(
                float(getattr(cc, 'velocity_profile_speed_mps', None) or -1.0)
            )
            velocity_profile_active_list.append(
                1 if getattr(cc, 'velocity_profile_active', False) else 0
            )
            velocity_profile_station_m_list.append(
                float(getattr(cc, 'velocity_profile_station_m', 0.0) or 0.0)
            )
            track_odometer_raw_m_list.append(float(getattr(cc, 'track_odometer_raw_m', 0.0) or 0.0))
            map_odometer_correction_m_list.append(float(getattr(cc, 'map_odometer_correction_m', 0.0) or 0.0))
            launch_throttle_cap_list.append(getattr(cc, 'launch_throttle_cap', 0.0) or 0.0)
            launch_throttle_cap_active_list.append(1 if getattr(cc, 'launch_throttle_cap_active', False) else 0)
            steering_pre_rate_limit_list.append(getattr(cc, 'steering_pre_rate_limit', 0.0) or 0.0)
            steering_post_rate_limit_list.append(getattr(cc, 'steering_post_rate_limit', 0.0) or 0.0)
            steering_post_jerk_limit_list.append(getattr(cc, 'steering_post_jerk_limit', 0.0) or 0.0)
            steering_post_sign_flip_list.append(getattr(cc, 'steering_post_sign_flip', 0.0) or 0.0)
            steering_post_hard_clip_list.append(getattr(cc, 'steering_post_hard_clip', 0.0) or 0.0)
            steering_post_smoothing_list.append(getattr(cc, 'steering_post_smoothing', 0.0) or 0.0)
            steering_rate_limited_active_list.append(1 if getattr(cc, 'steering_rate_limited_active', False) else 0)
            steering_jerk_limited_active_list.append(1 if getattr(cc, 'steering_jerk_limited_active', False) else 0)
            steering_hard_clip_active_list.append(1 if getattr(cc, 'steering_hard_clip_active', False) else 0)
            steering_smoothing_active_list.append(1 if getattr(cc, 'steering_smoothing_active', False) else 0)
            steering_rate_limited_delta_list.append(getattr(cc, 'steering_rate_limited_delta', 0.0) or 0.0)
            steering_jerk_limited_delta_list.append(getattr(cc, 'steering_jerk_limited_delta', 0.0) or 0.0)
            steering_hard_clip_delta_list.append(getattr(cc, 'steering_hard_clip_delta', 0.0) or 0.0)
            steering_smoothing_delta_list.append(getattr(cc, 'steering_smoothing_delta', 0.0) or 0.0)
            steering_rate_limit_base_from_error_list.append(getattr(cc, 'steering_rate_limit_base_from_error', 0.0) or 0.0)
            steering_rate_limit_curve_scale_list.append(getattr(cc, 'steering_rate_limit_curve_scale', 0.0) or 0.0)
            steering_rate_limit_curve_metric_abs_list.append(getattr(cc, 'steering_rate_limit_curve_metric_abs', 0.0) or 0.0)
            steering_rate_limit_curve_metric_source_list.append(
                str(getattr(cc, 'steering_rate_limit_curve_metric_source', '') or '')
            )
            steering_rate_limit_curve_min_list.append(getattr(cc, 'steering_rate_limit_curve_min', 0.0) or 0.0)
            steering_rate_limit_curve_max_list.append(getattr(cc, 'steering_rate_limit_curve_max', 0.0) or 0.0)
            steering_rate_limit_scale_min_list.append(getattr(cc, 'steering_rate_limit_scale_min', 0.0) or 0.0)
            steering_rate_limit_curve_regime_code_list.append(getattr(cc, 'steering_rate_limit_curve_regime_code', 0.0) or 0.0)
            steering_rate_limit_after_curve_list.append(getattr(cc, 'steering_rate_limit_after_curve', 0.0) or 0.0)
            steering_rate_limit_after_floor_list.append(getattr(cc, 'steering_rate_limit_after_floor', 0.0) or 0.0)
            steering_rate_limit_effective_list.append(getattr(cc, 'steering_rate_limit_effective', 0.0) or 0.0)
            steering_rate_limit_effective_raw_list.append(
                getattr(cc, 'steering_rate_limit_effective_raw', 0.0) or 0.0
            )
            steering_rate_limit_effective_smoothed_list.append(
                getattr(cc, 'steering_rate_limit_effective_smoothed', 0.0) or 0.0
            )
            steering_rate_limit_transition_active_list.append(
                1 if getattr(cc, 'steering_rate_limit_transition_active', False) else 0
            )
            steering_rate_limit_requested_delta_list.append(getattr(cc, 'steering_rate_limit_requested_delta', 0.0) or 0.0)
            steering_rate_limit_margin_list.append(getattr(cc, 'steering_rate_limit_margin', 0.0) or 0.0)
            steering_rate_limit_unlock_delta_needed_list.append(getattr(cc, 'steering_rate_limit_unlock_delta_needed', 0.0) or 0.0)
            curve_entry_assist_active_list.append(1 if getattr(cc, 'curve_entry_assist_active', False) else 0)
            curve_entry_assist_triggered_list.append(1 if getattr(cc, 'curve_entry_assist_triggered', False) else 0)
            curve_entry_assist_rearm_frames_remaining_list.append(
                int(getattr(cc, 'curve_entry_assist_rearm_frames_remaining', 0) or 0)
            )
            dynamic_curve_authority_active_list.append(
                1 if getattr(cc, 'dynamic_curve_authority_active', False) else 0
            )
            dynamic_curve_rate_request_delta_list.append(
                getattr(cc, 'dynamic_curve_rate_request_delta', 0.0) or 0.0
            )
            dynamic_curve_rate_deficit_list.append(
                getattr(cc, 'dynamic_curve_rate_deficit', 0.0) or 0.0
            )
            dynamic_curve_rate_boost_list.append(
                getattr(cc, 'dynamic_curve_rate_boost', 0.0) or 0.0
            )
            dynamic_curve_jerk_boost_factor_list.append(
                getattr(cc, 'dynamic_curve_jerk_boost_factor', 1.0) or 1.0
            )
            dynamic_curve_lateral_accel_est_g_list.append(
                getattr(cc, 'dynamic_curve_lateral_accel_est_g', 0.0) or 0.0
            )
            dynamic_curve_lateral_jerk_est_gps_list.append(
                getattr(cc, 'dynamic_curve_lateral_jerk_est_gps', 0.0) or 0.0
            )
            dynamic_curve_lateral_jerk_est_smoothed_gps_list.append(
                getattr(cc, 'dynamic_curve_lateral_jerk_est_smoothed_gps', 0.0) or 0.0
            )
            dynamic_curve_speed_scale_list.append(
                getattr(cc, 'dynamic_curve_speed_scale', 1.0) or 1.0
            )
            dynamic_curve_comfort_scale_list.append(
                getattr(cc, 'dynamic_curve_comfort_scale', 1.0) or 1.0
            )
            dynamic_curve_comfort_accel_gate_list.append(
                getattr(cc, 'dynamic_curve_comfort_accel_gate', 1.0) or 1.0
            )
            dynamic_curve_comfort_jerk_penalty_list.append(
                getattr(cc, 'dynamic_curve_comfort_jerk_penalty', 1.0) or 1.0
            )
            dynamic_curve_rate_boost_cap_effective_list.append(
                getattr(cc, 'dynamic_curve_rate_boost_cap_effective', 0.0) or 0.0
            )
            dynamic_curve_jerk_boost_cap_effective_list.append(
                getattr(cc, 'dynamic_curve_jerk_boost_cap_effective', 1.0) or 1.0
            )
            dynamic_curve_hard_clip_boost_list.append(
                getattr(cc, 'dynamic_curve_hard_clip_boost', 0.0) or 0.0
            )
            dynamic_curve_hard_clip_boost_cap_effective_list.append(
                getattr(cc, 'dynamic_curve_hard_clip_boost_cap_effective', 0.0) or 0.0
            )
            dynamic_curve_hard_clip_limit_effective_list.append(
                getattr(cc, 'dynamic_curve_hard_clip_limit_effective', 0.0) or 0.0
            )
            dynamic_curve_entry_governor_active_list.append(
                1 if getattr(cc, 'dynamic_curve_entry_governor_active', False) else 0
            )
            dynamic_curve_entry_governor_scale_list.append(
                getattr(cc, 'dynamic_curve_entry_governor_scale', 1.0) or 1.0
            )
            dynamic_curve_authority_deficit_streak_list.append(
                int(getattr(cc, 'dynamic_curve_authority_deficit_streak', 0) or 0)
            )
            turn_feasibility_active_list.append(
                1 if getattr(cc, 'turn_feasibility_active', False) else 0
            )
            turn_feasibility_infeasible_list.append(
                1 if getattr(cc, 'turn_feasibility_infeasible', False) else 0
            )
            turn_feasibility_curvature_abs_list.append(
                getattr(cc, 'turn_feasibility_curvature_abs', 0.0) or 0.0
            )
            turn_feasibility_speed_mps_list.append(
                getattr(cc, 'turn_feasibility_speed_mps', 0.0) or 0.0
            )
            turn_feasibility_required_lat_accel_g_list.append(
                getattr(cc, 'turn_feasibility_required_lat_accel_g', 0.0) or 0.0
            )
            turn_feasibility_comfort_limit_g_list.append(
                getattr(cc, 'turn_feasibility_comfort_limit_g', 0.0) or 0.0
            )
            turn_feasibility_peak_limit_g_list.append(
                getattr(cc, 'turn_feasibility_peak_limit_g', 0.0) or 0.0
            )
            turn_feasibility_selected_limit_g_list.append(
                getattr(cc, 'turn_feasibility_selected_limit_g', 0.0) or 0.0
            )
            turn_feasibility_guardband_g_list.append(
                getattr(cc, 'turn_feasibility_guardband_g', 0.0) or 0.0
            )
            turn_feasibility_margin_g_list.append(
                getattr(cc, 'turn_feasibility_margin_g', 0.0) or 0.0
            )
            turn_feasibility_speed_limit_mps_list.append(
                getattr(cc, 'turn_feasibility_speed_limit_mps', 0.0) or 0.0
            )
            turn_feasibility_speed_delta_mps_list.append(
                getattr(cc, 'turn_feasibility_speed_delta_mps', 0.0) or 0.0
            )
            turn_feasibility_use_peak_bound_list.append(
                1 if getattr(cc, 'turn_feasibility_use_peak_bound', False) else 0
            )
            curve_unwind_active_list.append(
                1 if getattr(cc, 'curve_unwind_active', False) else 0
            )
            curve_unwind_frames_remaining_list.append(
                int(getattr(cc, 'curve_unwind_frames_remaining', 0) or 0)
            )
            curve_unwind_progress_list.append(
                getattr(cc, 'curve_unwind_progress', 0.0) or 0.0
            )
            curve_unwind_rate_scale_list.append(
                getattr(cc, 'curve_unwind_rate_scale', 1.0) or 1.0
            )
            curve_unwind_jerk_scale_list.append(
                getattr(cc, 'curve_unwind_jerk_scale', 1.0) or 1.0
            )
            curve_unwind_integral_decay_applied_list.append(
                getattr(cc, 'curve_unwind_integral_decay_applied', 1.0) or 1.0
            )
            curve_entry_schedule_active_list.append(
                1 if getattr(cc, 'curve_entry_schedule_active', False) else 0
            )
            curve_entry_schedule_triggered_list.append(
                1 if getattr(cc, 'curve_entry_schedule_triggered', False) else 0
            )
            curve_entry_schedule_handoff_triggered_list.append(
                1 if getattr(cc, 'curve_entry_schedule_handoff_triggered', False) else 0
            )
            curve_entry_schedule_frames_remaining_list.append(
                int(getattr(cc, 'curve_entry_schedule_frames_remaining', 0) or 0)
            )
            curve_commit_mode_active_list.append(
                1 if getattr(cc, 'curve_commit_mode_active', False) else 0
            )
            curve_commit_mode_triggered_list.append(
                1 if getattr(cc, 'curve_commit_mode_triggered', False) else 0
            )
            curve_commit_mode_handoff_triggered_list.append(
                1 if getattr(cc, 'curve_commit_mode_handoff_triggered', False) else 0
            )
            curve_commit_mode_frames_remaining_list.append(
                int(getattr(cc, 'curve_commit_mode_frames_remaining', 0) or 0)
            )
            steering_jerk_limit_effective_list.append(getattr(cc, 'steering_jerk_limit_effective', 0.0) or 0.0)
            steering_jerk_curve_scale_list.append(getattr(cc, 'steering_jerk_curve_scale', 0.0) or 0.0)
            steering_jerk_limit_requested_rate_delta_list.append(getattr(cc, 'steering_jerk_limit_requested_rate_delta', 0.0) or 0.0)
            steering_jerk_limit_allowed_rate_delta_list.append(getattr(cc, 'steering_jerk_limit_allowed_rate_delta', 0.0) or 0.0)
            steering_jerk_limit_margin_list.append(getattr(cc, 'steering_jerk_limit_margin', 0.0) or 0.0)
            steering_jerk_limit_unlock_rate_delta_needed_list.append(getattr(cc, 'steering_jerk_limit_unlock_rate_delta_needed', 0.0) or 0.0)
            steering_authority_gap_list.append(getattr(cc, 'steering_authority_gap', 0.0) or 0.0)
            steering_transfer_ratio_list.append(getattr(cc, 'steering_transfer_ratio', 0.0) or 0.0)
            steering_first_limiter_stage_code_list.append(
                getattr(cc, 'steering_first_limiter_stage_code', 0.0) or 0.0
            )
            pp_alpha_list.append(getattr(cc, 'pp_alpha', 0.0) or 0.0)
            pp_lookahead_distance_list.append(getattr(cc, 'pp_lookahead_distance', 0.0) or 0.0)
            pp_geometric_steering_list.append(getattr(cc, 'pp_geometric_steering', 0.0) or 0.0)
            pp_feedback_steering_list.append(getattr(cc, 'pp_feedback_steering', 0.0) or 0.0)
            pp_curve_local_floor_active_list.append(float(getattr(cc, 'pp_curve_local_floor_active', 0.0) or 0.0))
            pp_curve_local_floor_m_list.append(float(getattr(cc, 'pp_curve_local_floor_m', 0.0) or 0.0))
            pp_curve_local_lookahead_pre_floor_list.append(float(getattr(cc, 'pp_curve_local_lookahead_pre_floor', 0.0) or 0.0))
            pp_curve_local_lookahead_post_floor_list.append(float(getattr(cc, 'pp_curve_local_lookahead_post_floor', 0.0) or 0.0))
            pp_curve_local_shorten_slew_active_list.append(float(getattr(cc, 'pp_curve_local_shorten_slew_active', 0.0) or 0.0))
            pp_curve_local_shorten_delta_m_list.append(float(getattr(cc, 'pp_curve_local_shorten_delta_m', 0.0) or 0.0))
            pp_ref_jump_clamped_list.append(float(getattr(cc, 'pp_ref_jump_clamped', False)))
            pp_stale_hold_active_list.append(float(getattr(cc, 'pp_stale_hold_active', False)))
            pp_steering_jerk_limited_list.append(float(getattr(cc, 'pp_steering_jerk_limited', False)))
            pp_profile_reversal_detected_list.append(float(getattr(cc, 'pp_profile_reversal_detected', False)))
            pp_profile_reversal_urgency_list.append(float(getattr(cc, 'pp_profile_reversal_urgency', 0.0)))
            pp_profile_effective_taper_list.append(float(getattr(cc, 'pp_profile_effective_taper', 0.0)))
            pp_effective_steering_rate_list.append(float(getattr(cc, 'pp_effective_steering_rate', 0.0)))
            pp_pipeline_bypass_active_list.append(float(getattr(cc, 'pp_pipeline_bypass_active', False)))
            pp_speed_norm_scale_list.append(float(getattr(cc, 'pp_speed_norm_scale', 1.0)))
            pp_map_ff_applied_list.append(float(getattr(cc, 'pp_map_ff_applied', 0.0)))
            # Lateral-error recovery term
            lateral_error_recovery_term_applied_rad_list.append(
                float(getattr(cc, 'lateral_error_recovery_term_applied_rad', 0.0))
            )
            lateral_error_recovery_smoothstep_weight_list.append(
                float(getattr(cc, 'lateral_error_recovery_smoothstep_weight', 0.0))
            )
            _e_lat_src = str(getattr(cc, 'lateral_error_recovery_e_lat_source', 'none'))
            lateral_error_recovery_e_lat_source_list.append(_e_lat_src.encode('ascii', errors='replace')[:16])
            lateral_error_recovery_shadow_mode_list.append(
                int(getattr(cc, 'lateral_error_recovery_shadow_mode', 0))
            )
            mpc_feasible_list.append(int(getattr(cc, 'mpc_feasible', False)))
            mpc_solver_status_list.append(str(getattr(cc, 'mpc_solver_status', '') or ''))
            mpc_solve_time_ms_list.append(float(getattr(cc, 'mpc_solve_time_ms', 0.0)))
            mpc_e_lat_list.append(float(getattr(cc, 'mpc_e_lat', 0.0)))
            mpc_e_heading_list.append(float(getattr(cc, 'mpc_e_heading', 0.0)))
            mpc_heading_slip_steady_rad_list.append(float(getattr(cc, 'mpc_heading_slip_steady_rad', float('nan'))))
            mpc_heading_slip_kappa_ref_list.append(float(getattr(cc, 'mpc_heading_slip_kappa_ref', float('nan'))))
            mpc_heading_lead_term_rad_list.append(float(getattr(cc, 'mpc_heading_lead_term_rad', float('nan'))))
            mpc_heading_lead_T_s_list.append(float(getattr(cc, 'mpc_heading_lead_T_s', float('nan'))))
            mpc_heading_lead_kappa_bar_list.append(float(getattr(cc, 'mpc_heading_lead_kappa_bar', float('nan'))))
            mpc_heading_slip_lp_rad_list.append(float(getattr(cc, 'mpc_heading_slip_lp_rad', float('nan'))))
            mpc_heading_state_rad_list.append(float(getattr(cc, 'mpc_heading_state_rad', float('nan'))))
            mpc_kappa_ref_list.append(float(getattr(cc, 'mpc_kappa_ref', 0.0)))
            mpc_kappa_bias_correction_list.append(float(getattr(cc, 'mpc_kappa_bias_correction', 0.0)))
            mpc_kappa_bias_ema_list.append(float(getattr(cc, 'mpc_kappa_bias_ema', 0.0)))
            mpc_leff_value_list.append(float(getattr(cc, 'mpc_leff_value', 0.0)))
            mpc_leff_theta_list.append(float(getattr(cc, 'mpc_leff_theta', 0.0)))
            mpc_leff_P_list.append(float(getattr(cc, 'mpc_leff_P', 0.0)))
            mpc_leff_innovation_list.append(float(getattr(cc, 'mpc_leff_innovation', 0.0)))
            mpc_leff_update_count_list.append(int(getattr(cc, 'mpc_leff_update_count', 0)))
            mpc_tire_cf_list.append(float(getattr(cc, 'mpc_tire_cf', 0.0)))
            mpc_tire_cr_list.append(float(getattr(cc, 'mpc_tire_cr', 0.0)))
            mpc_tire_ekf_innovation_list.append(float(getattr(cc, 'mpc_tire_ekf_innovation', 0.0)))
            mpc_tire_ekf_P_trace_list.append(float(getattr(cc, 'mpc_tire_ekf_P_trace', 0.0)))
            mpc_tire_slip_angle_front_list.append(float(getattr(cc, 'mpc_tire_slip_angle_front', 0.0)))
            mpc_tire_slip_angle_rear_list.append(float(getattr(cc, 'mpc_tire_slip_angle_rear', 0.0)))
            mpc_tire_understeer_gradient_list.append(float(getattr(cc, 'mpc_tire_understeer_gradient', 0.0)))
            mpc_dynamic_model_active_list.append(int(getattr(cc, 'mpc_dynamic_model_active', 0)))
            mpc_tire_ekf_update_count_list.append(int(getattr(cc, 'mpc_tire_ekf_update_count', 0)))
            mpc_v_y_estimate_list.append(float(getattr(cc, 'mpc_v_y_estimate', 0.0)))
            mpc_yaw_rate_estimate_list.append(float(getattr(cc, 'mpc_yaw_rate_estimate', 0.0)))
            mpc_yaw_rate_measurement_list.append(float(getattr(cc, 'mpc_yaw_rate_measurement', 0.0)))
            mpc_imu_yaw_rate_raw_list.append(float(getattr(cc, 'mpc_imu_yaw_rate_raw', 0.0)))
            mpc_unity_geometry_lf_list.append(float(getattr(cc, 'mpc_unity_geometry_lf', 0.0)))
            mpc_unity_geometry_lr_list.append(float(getattr(cc, 'mpc_unity_geometry_lr', 0.0)))
            mpc_unity_geometry_mass_list.append(float(getattr(cc, 'mpc_unity_geometry_mass', 0.0)))
            mpc_unity_geometry_iz_list.append(float(getattr(cc, 'mpc_unity_geometry_iz', 0.0)))
            mpc_unity_geometry_active_list.append(int(getattr(cc, 'mpc_unity_geometry_active', False)))
            mpc_kappa_bias_guard_active_list.append(int(getattr(cc, 'mpc_kappa_bias_guard_active', False)))
            mpc_kappa_bias_guard_limit_list.append(float(getattr(cc, 'mpc_kappa_bias_guard_limit', 0.0)))
            mpc_kappa_active_curve_preserve_ratio_list.append(
                float(getattr(cc, 'mpc_kappa_active_curve_preserve_ratio', 0.0))
            )
            mpc_kappa_active_curve_preserve_active_list.append(
                int(getattr(cc, 'mpc_kappa_active_curve_preserve_active', False))
            )
            mpc_kappa_active_curve_preserve_weight_list.append(
                float(getattr(cc, 'mpc_kappa_active_curve_preserve_weight', 0.0))
            )
            mpc_kappa_active_mild_curve_authority_active_list.append(
                int(getattr(cc, 'mpc_kappa_active_mild_curve_authority_active', False))
            )
            mpc_kappa_active_mild_curve_authority_weight_list.append(
                float(getattr(cc, 'mpc_kappa_active_mild_curve_authority_weight', 0.0))
            )
            mpc_kappa_active_mild_curve_authority_ratio_list.append(
                float(getattr(cc, 'mpc_kappa_active_mild_curve_authority_ratio', 0.0))
            )
            mpc_kappa_active_mild_curve_authority_reason_list.append(
                str(getattr(cc, 'mpc_kappa_active_mild_curve_authority_reason', 'inactive') or 'inactive')
            )
            mpc_kappa_active_mild_curve_authority_speed_weight_list.append(
                float(getattr(cc, 'mpc_kappa_active_mild_curve_authority_speed_weight', 0.0))
            )
            mpc_kappa_active_mild_curve_authority_curvature_weight_list.append(
                float(getattr(cc, 'mpc_kappa_active_mild_curve_authority_curvature_weight', 0.0))
            )
            mpc_kappa_active_mild_curve_authority_gate_weight_list.append(
                float(getattr(cc, 'mpc_kappa_active_mild_curve_authority_gate_weight', 0.0))
            )
            mpc_fallback_active_list.append(int(getattr(cc, 'mpc_fallback_active', False)))
            mpc_consecutive_failures_list.append(int(getattr(cc, 'mpc_consecutive_failures', 0)))
            mpc_gt_cross_track_m_list.append(float(getattr(cc, 'mpc_gt_cross_track_m', 0.0)))
            mpc_gt_cross_track_at_car_m_list.append(
                float(getattr(cc, 'mpc_gt_cross_track_at_car_m', 0.0))
            )
            mpc_gt_cross_track_road_frame_at_car_m_list.append(
                float(getattr(cc, 'mpc_gt_cross_track_road_frame_at_car_m', 0.0))
            )
            mpc_gt_cross_track_vehicle_frame_at_car_m_list.append(
                float(getattr(cc, 'mpc_gt_cross_track_vehicle_frame_at_car_m', 0.0))
            )
            mpc_gt_cross_track_lookahead_m_list.append(
                float(getattr(cc, 'mpc_gt_cross_track_lookahead_m', 0.0))
            )
            mpc_gt_cross_track_source_code_list.append(
                str(getattr(cc, 'mpc_gt_cross_track_source_code', '') or '')
            )
            mpc_gt_cross_track_control_source_code_list.append(
                str(getattr(cc, 'mpc_gt_cross_track_control_source_code', '') or '')
            )
            mpc_e_lat_reference_source_list.append(
                str(getattr(cc, 'mpc_e_lat_reference_source', '') or '')
            )
            mpc_e_lat_reference_divergence_m_list.append(
                float(getattr(cc, 'mpc_e_lat_reference_divergence_m', 0.0))
            )
            mpc_e_lat_frenet_linearized_m_list.append(
                float(getattr(cc, 'mpc_e_lat_frenet_linearized_m', 0.0))
            )
            mpc_e_lat_shadow_delta_m_list.append(
                float(getattr(cc, 'mpc_e_lat_shadow_delta_m', 0.0))
            )
            mpc_e_lat_frenet_shadow_mode_list.append(
                int(getattr(cc, 'mpc_e_lat_frenet_shadow_mode', 0))
            )
            reference_accel_mps2_list.append(
                float(getattr(cc, 'reference_accel_mps2', float('nan')))
            )
            reference_accel_source_list.append(
                str(getattr(cc, 'reference_accel_source', '') or '')
            )
            acc_idm_accel_shadow_mps2_list.append(
                float(getattr(cc, 'acc_idm_accel_shadow_mps2', 0.0))
            )
            mpc_gt_heading_error_rad_list.append(float(getattr(cc, 'mpc_gt_heading_error_rad', 0.0)))
            mpc_using_ground_truth_list.append(float(getattr(cc, 'mpc_using_ground_truth', 0.0)))
            _direct_feedback = getattr(cc, 'mpc_state_feedback_active', None)
            mpc_state_feedback_active_list.append(float(_direct_feedback) if _direct_feedback is not None else float('nan'))
            lane_feedback_json_list.append(str(getattr(cc, 'lane_feedback_json', '') or ''))
            route_intent_json_list.append(str(getattr(cc, 'route_intent_json', '') or ''))
            mpc_kappa_preview_used_list.append(int(getattr(cc, 'mpc_kappa_preview_used', False)))
            mpc_kappa_preview_range_list.append(float(getattr(cc, 'mpc_kappa_preview_range', 0.0)))
            regime_list.append(int(getattr(cc, 'regime', 0)))
            regime_blend_weight_list.append(float(getattr(cc, 'regime_blend_weight', 1.0)))
            regime_lateral_accel_mps2_list.append(float(getattr(cc, 'regime_lateral_accel_mps2', 0.0)))
            regime_lateral_accel_threshold_mps2_list.append(float(getattr(cc, 'regime_lateral_accel_threshold_mps2', 0.0)))
            stanley_active_list.append(float(getattr(cc, 'stanley_active', 0.0)))
            stanley_heading_term_list.append(float(getattr(cc, 'stanley_heading_term', 0.0)))
            stanley_max_steer_rad_used_list.append(float(getattr(cc, 'stanley_max_steer_rad_used', float('nan')) or float('nan')))
            stanley_crosstrack_term_list.append(float(getattr(cc, 'stanley_crosstrack_term', 0.0)))
            mpc_recovery_mode_suppressed_list.append(int(getattr(cc, 'mpc_recovery_mode_suppressed', False)))
            mpc_last_steering_pre_modify_list.append(float(getattr(cc, 'mpc_last_steering_pre_modify', 0.0)))
            mpc_last_steering_actual_list.append(float(getattr(cc, 'mpc_last_steering_actual', 0.0)))
            mpc_rate_limiter_active_list.append(int(getattr(cc, 'mpc_rate_limiter_active', False)))
            mpc_smith_raw_e_lat_list.append(float(getattr(cc, 'mpc_smith_raw_e_lat', 0.0)))
            mpc_smith_e_lat_predicted_list.append(float(getattr(cc, 'mpc_smith_e_lat_predicted', 0.0)))
            mpc_smith_e_heading_predicted_list.append(float(getattr(cc, 'mpc_smith_e_heading_predicted', 0.0)))
            mpc_delay_frames_used_list.append(int(getattr(cc, 'mpc_delay_frames_used', 0)))
            mpc_r_steer_rate_effective_list.append(float(getattr(cc, 'mpc_r_steer_rate_effective', 0.0)))
            mpc_actuator_model_active_list.append(bool(getattr(cc, 'mpc_actuator_model_active', False)))
            mpc_q_lat_effective_list.append(float(getattr(cc, 'mpc_q_lat_effective', 0.0)))
            mpc_preview_ld_m_list.append(float(getattr(cc, 'mpc_preview_ld_m', 0.0)))
            target_lane_index_list.append(int(getattr(cc, 'target_lane_index', -1)))
            decision_target = getattr(cc, 'lane_change_target_lane_index', None)
            # Legacy ControlCommand callers used the sent target for both.
            lane_change_target_lane_index_list.append(int(
                cc.target_lane_index if decision_target is None else decision_target))
            lane_reference_source_list.append(str(getattr(cc, 'lane_reference_source', '') or ''))
            regime_blend_partner_cmd_list.append(float(getattr(cc, 'regime_blend_partner_cmd', float('nan'))))
            regime_blend_partner_source_list.append(str(getattr(cc, 'regime_blend_partner_source', '') or ''))
            regime_blend_incoming_cmd_list.append(float(getattr(cc, 'regime_blend_incoming_cmd', float('nan'))))
            _lrc = getattr(cc, 'lane_reference_cross_track_m', float('nan')); lane_reference_cross_track_list.append(float(_lrc) if _lrc is not None else float('nan'))
            lane_change_state_list.append(str(getattr(cc, 'lane_change_state', '') or ''))
            lane_change_reason_list.append(str(getattr(cc, 'lane_change_reason', '') or ''))
            _v = getattr(cc, 'lane_change_incentive_mps2', float('nan')); lane_change_incentive_mps2_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_safety_margin_mps2', float('nan')); lane_change_safety_margin_mps2_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_progress', float('nan')); lane_change_progress_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_duration_s', float('nan')); lane_change_duration_s_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_length_m', float('nan')); lane_change_length_m_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_abort_clearance_m', float('nan')); lane_change_abort_clearance_m_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_in_lane_predicted_s', float('nan')); lane_change_in_lane_predicted_s_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_abort_turnaround_m', float('nan')); lane_change_abort_turnaround_m_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_station_m', float('nan')); lane_change_station_m_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_reference_offset_m', float('nan')); lane_reference_offset_m_list.append(float(_v) if _v is not None else float('nan'))
            _v = getattr(cc, 'lane_change_curvature_ref', 0.0); lane_change_curvature_ref_list.append(float(_v) if _v is not None else 0.0)
            interframe_steering_sent_list.append(float(getattr(cc, 'interframe_steering_sent', float('nan'))))
            mpc_steering_normalized_list.append(float(getattr(cc, 'mpc_steering_normalized', 0.0)))
            mpc_command_scale_list.append(float(getattr(cc, 'mpc_command_scale', 0.0)))
            grade_compensation_active_list.append(float(getattr(cc, 'grade_compensation_active', 0.0)))
            effective_max_accel_list.append(float(getattr(cc, 'effective_max_accel', 0.0)))
            diag_silent_elat_dropout_active_list.append(
                int(getattr(cc, "diag_silent_elat_dropout_active", False))
            )
            mpc_elat_ramp_active_list.append(
                int(getattr(cc, "mpc_elat_ramp_active", False))
            )
            nmpc_used_list.append(float(getattr(cc, 'nmpc_used', 0.0)))
            nmpc_feasible_list.append(int(getattr(cc, 'nmpc_feasible', False)))
            nmpc_solve_time_ms_list.append(float(getattr(cc, 'nmpc_solve_time_ms', 0.0)))
            nmpc_cost_list.append(float(getattr(cc, 'nmpc_cost', 0.0)))
            nmpc_iterations_list.append(int(getattr(cc, 'nmpc_iterations', 0)))
            nmpc_fallback_active_list.append(int(getattr(cc, 'nmpc_fallback_active', False)))
            nmpc_consecutive_failures_list.append(int(getattr(cc, 'nmpc_consecutive_failures', 0)))
            interframe_active_list.append(float(getattr(cc, 'interframe_active', 0.0)))
            interframe_updates_this_cycle_list.append(int(getattr(cc, 'interframe_updates_this_cycle', 0)))
            interframe_total_count_list.append(int(getattr(cc, 'interframe_total_count', 0)))
            interframe_last_e_lat_list.append(float(getattr(cc, 'interframe_last_e_lat', 0.0)))
            interframe_last_e_heading_list.append(float(getattr(cc, 'interframe_last_e_heading', 0.0)))
            interframe_dt_actual_list.append(float(getattr(cc, 'interframe_dt_actual', 0.0)))

        if timestamps:
            current_size = self.h5_file["control/timestamps"].shape[0]
            new_size = current_size + len(timestamps)
            
            # Resize all control datasets
            for key in ["timestamps", "steering", "throttle", "brake",
                       "accel_feedforward", "brake_feedforward",
                       "longitudinal_accel_capped", "longitudinal_jerk_capped",
                       "longitudinal_limiter_transition_active",
                       "longitudinal_limiter_state_code",
                       "longitudinal_accel_cmd_raw",
                       "longitudinal_accel_tracking_measured_mps2",
                       "longitudinal_speed_loop_accel_mps2",
                       "profile_posted_limit_mps",
                       "longitudinal_accel_cmd_smoothed",
                       "longitudinal_acc_idm_floor_active",
                       "longitudinal_acc_idm_floor_candidate_mps2",
                       "steering_before_limits", "throttle_before_limits", "brake_before_limits",
                       "feedforward_steering", "feedback_steering",
                       "pid_integral", "pid_derivative", "pid_error",
                       "lateral_error", "heading_error", "total_error", "total_error_scaled",
                       "straight_sign_flip_override_active",
                       "straight_sign_flip_triggered", "straight_sign_flip_trigger_error",
                       "straight_sign_flip_frames_remaining",
                       "calculated_steering_angle_deg", "raw_steering", 
                       "lateral_correction", "path_curvature_input",
                       "path_curvature_source_used", "path_curvature_primary_abs",
                       "path_curvature_lane_abs",
                       "curvature_primary_abs", "curvature_primary_source",
                       "curvature_map_abs", "curvature_lane_context_abs",
                       "curvature_preview_abs", "curvature_source_diverged",
                       "curvature_map_authority_lost",
                       "curvature_source_divergence_abs", "curvature_selection_reason",
                       "map_health_ok", "track_match_ok",
                       "map_segment_lookup_success_rate", "map_teleport_skip_count",
                       "teleport_detected", "teleport_jump_m",
                       "teleport_expected_motion_m", "teleport_motion_ratio",
                       "teleport_guard_suppressed", "teleport_continuity_suspect",
                       "teleport_guard_reason_code", "teleport_dynamic_threshold_m",
                       "teleport_hard_override_threshold_m", "teleport_effective_dt_s",
                       "teleport_unity_dt_s",
                       "post_jump_cooldown_active", "post_jump_cooldown_frames_remaining",
                       "post_jump_reason_code", "reference_velocity_effective",
                       "map_odometer_jump_rate",
                       "curvature_contract_consistent_controller",
                       "curvature_contract_consistent_governor",
                       "curvature_contract_consistent_intent",
                       "curvature_contract_consistent_all",
                       "curvature_contract_mismatch_reason",
                       "is_straight", "is_control_straight_proxy", "curve_upcoming",
                       "curve_at_car", "curve_at_car_distance_remaining_m", "is_road_straight",
                       "curve_phase_source", "curve_phase_use_preview_curvature",
                       "curve_phase_preview_curvature_abs",
                       "regime_preview_curvature_abs", "regime_preview_distance_m",
                       "curve_phase_preview_curvature_valid",
                       "curve_phase_preview_upcoming",
                       "curve_phase_preview_enter_threshold",
                       "curve_phase_preview_exit_threshold",
                       "curve_scheduler_mode",
                       "curve_phase",
                       "curve_phase_raw",
                       "curve_phase_state",
                       "curve_phase_rearm_event",
                       "curve_phase_entry_frames",
                       "curve_phase_rearm_hold_frames",
                       "curve_phase_term_preview",
                       "curve_phase_term_path",
                       "curve_phase_term_rise",
                       "curve_phase_term_time",
                       "curve_phase_curvature_rise_abs",
                       "curve_preview_far_upcoming",
                       "curve_preview_far_phase",
                       "curve_local_phase",
                       "curve_local_phase_raw",
                       "curve_local_state",
                       "curve_local_phase_source",
                       "curve_local_entry_driver",
                       "curve_local_entry_severity",
                       "curve_local_entry_on_effective",
                       "curve_local_phase_distance_start_effective_m",
                       "curve_local_phase_time_start_effective_s",
                       "curve_local_arm_ready",
                       "curve_local_time_ready",
                       "curve_local_in_curve_now",
                       "curve_local_commit_ready",
                       "curve_local_commit_driver",
                       "curve_local_arm_phase_raw",
                       "curve_local_sustain_phase_raw",
                       "curve_local_path_sustain_active",
                       "curve_local_distance_ready",
                       "curve_local_distance_horizon_m",
                       "curve_local_time_horizon_s",
                       "curve_local_reentry_ready",
                       "curve_activation_blocker_mode",
                       "curve_local_arm_phase_deficit",
                       "curve_local_arm_effect_score",
                       "curve_local_arm_effect_heading_term",
                       "curve_local_arm_effect_lateral_shift_term",
                       "curve_local_arm_effect_time_support_term",
                       "curve_local_dynamic_sustain_effect_score",
                       "curve_preactivation_authority_weight",
                       "curve_preactivation_authority_active",
                       "curve_preactivation_blocker_mode",
                       "curve_preactivation_preview_weight",
                       "curve_preactivation_speed_weight",
                       "curve_preactivation_curvature_weight",
                       "curve_preactivation_distance_weight",
                       "curve_preactivation_kappa_floor",
                       "curve_preactivation_lookahead_target",
                       "curve_preactivation_speed_cap_target",
                       "curve_local_rearm_cooldown_active",
                       "curve_local_force_straight_active",
                       "curve_local_commit_streak_frames",
                       "curve_intent",
                       "curve_intent_raw",
                       "curve_intent_state",
                       "curve_intent_term_preview",
                       "curve_intent_term_path",
                       "curve_intent_term_rise",
                       "curve_intent_confidence",
                       "curve_intent_watchdog_triggered",
                       "curve_intent_speed_guardrail_active",
                       "curve_intent_speed_guardrail_cap_mps",
                       "curve_intent_speed_guardrail_confidence",
                       "curve_anticipation_score",
                       "curve_anticipation_score_raw",
                       "curve_anticipation_active",
                       "curve_anticipation_source",
                       "curve_anticipation_term_curvature",
                       "curve_anticipation_term_heading",
                       "curve_anticipation_term_far_rise",
                       "curve_anticipation_distance_weight",
                       "reference_lookahead_target",
                       "reference_lookahead_target_pre_entry_guard",
                       "reference_lookahead_after_slew",
                       "reference_lookahead_active",
                       "reference_lookahead_owner_nominal_target",
                       "reference_lookahead_owner_commit_band_target",
                       "reference_lookahead_owner_entry_progress",
                       "reference_lookahead_owner_commit_distance_progress",
                       "reference_lookahead_owner_commit_phase_progress",
                       "reference_lookahead_owner_commit_progress",
                       "reference_lookahead_owner_commit_distance_start_effective_m",
                       "reference_lookahead_owner_commit_band_clamp_active",
                       "reference_lookahead_owner_commit_band_clamp_delta_m",
                       "reference_lookahead_local_gate_weight",
                       "reference_lookahead_owner_mode",
                       "reference_lookahead_entry_weight_source",
                       "reference_lookahead_fallback_active",
                       "reference_lookahead_entry_shorten_guard_active",
                       "reference_lookahead_entry_shorten_guard_delta_m",
                       "local_curve_reference_mode",
                       "local_curve_reference_requested_mode",
                       "local_curve_reference_active",
                       "local_curve_reference_shadow_only",
                       "local_curve_reference_shadow_promotion_active",
                       "local_curve_reference_shadow_promotion_weight",
                       "local_curve_reference_shadow_promotion_blend_floor",
                       "local_curve_reference_shadow_promotion_reason",
                       "local_curve_reference_guarded_bounded_active",
                       "local_curve_reference_guarded_bounded_reason",
                       "local_curve_reference_guarded_bounded_dwell_frames",
                       "local_curve_reference_guarded_bounded_trigger_raw_delta_m",
                       "local_curve_reference_guarded_bounded_exit_raw_delta_m",
                       "local_curve_reference_guarded_bounded_trigger_weight",
                       "local_curve_reference_guarded_bounded_blend_floor",
                       "reference_distractor_guard_active",
                       "reference_distractor_guard_reason",
                       "reference_distractor_guard_dwell_frames",
                       "reference_distractor_guard_trigger_center_error_m",
                       "reference_distractor_guard_exit_center_error_m",
                       "reference_distractor_guard_center_error_m",
                       "reference_distractor_guard_width_error_m",
                       "reference_distractor_guard_trigger_weight",
                       "reference_distractor_guard_blend_weight",
                       "reference_distractor_guard_expected_center_x_m",
                       "reference_distractor_guard_expected_heading_rad",
                       "reference_distractor_input_guard_active",
                       "reference_distractor_input_guard_reason",
                       "reference_distractor_input_guard_dwell_frames",
                       "reference_distractor_input_guard_trigger_center_error_m",
                       "reference_distractor_input_guard_exit_center_error_m",
                       "reference_distractor_input_guard_center_error_m",
                       "reference_distractor_input_guard_width_error_m",
                       "reference_distractor_input_guard_trigger_weight",
                       "reference_distractor_input_guard_expected_center_x_m",
                       "reference_distractor_input_guard_synthetic_left_lane_x_m",
                       "reference_distractor_input_guard_synthetic_right_lane_x_m",
                       "reference_distractor_input_guard_synthetic_lane_width_m",
                       "reference_distractor_input_guard_suppressed_lane_coeffs",
                       "reference_distractor_input_guard_center_history_seeded",
                       "local_curve_reference_valid",
                       "local_curve_reference_source",
                       "local_curve_reference_fallback_active",
                       "local_curve_reference_fallback_reason",
                       "local_curve_reference_blend_weight",
                       "local_curve_reference_progress_weight",
                       "local_curve_reference_arc_curvature_abs",
                       "local_curve_reference_target_x",
                       "local_curve_reference_target_y",
                       "local_curve_reference_target_heading",
                       "local_curve_reference_target_distance_m",
                       "local_curve_reference_vs_planner_delta_m",
                       "local_curve_reference_curve_direction_sign",
                       "local_curve_reference_curve_progress_ratio",
                       "local_curve_reference_distance_to_curve_start_m",
                       "local_curve_reference_raw_delta_m",
                       "local_curve_reference_capped_delta_m",
                       "local_curve_reference_cap_active",
                       "distance_to_next_curve_start_m",
                       "time_to_next_curve_start_s",
                       "road_curvature_valid", "road_curvature_abs", "straight_oscillation_rate",
                       "road_curvature_source", "tuned_deadband", "tuned_error_smoothing_alpha",
                       "lateral_grade_damping", "lateral_error_smoothing_alpha_effective",
                       "using_stale_perception", "stale_perception_reason",
                       "emergency_stop",
                       "e2e_front_ready_mono_s", "e2e_vehicle_ready_mono_s",
                       "e2e_inputs_ready_mono_s", "e2e_control_sent_mono_s",
                       "e2e_latency_ms", "e2e_latency_mode",
                       "perf_perception_ms",
                       "perf_planning_ms",
                       "perf_control_ms",
                       "perf_hdf5_write_ms",
                       "perf_wait_input_ms",
                       "target_speed_raw",
                       "target_speed_post_limits", "target_speed_planned", "target_speed_final",
                       "governor_target_speed_mps", "acc_target_speed_mps",
                       "planner_target_speed_applied_mps",
                       "final_longitudinal_target_mps",
                       "final_longitudinal_owner_code",
                       "reference_velocity_source_code",
                       "target_speed_slew_active", "target_speed_ramp_active",
                       "speed_governor_active_limiter_code",
                       "speed_governor_active_limiter", "speed_owner_binding",
                       "speed_governor_comfort_speed", "speed_governor_preview_speed",
                       "speed_governor_horizon_speed",
                       "speed_governor_curve_cap_speed",
                       "speed_governor_curve_cap_active",
                       "speed_governor_curve_cap_reason",
                       "speed_governor_curve_cap_margin_mps",
                       "speed_governor_curve_cap_shadow_mode",
                       "speed_governor_feasibility_backstop_active",
                       "speed_governor_feasibility_backstop_speed",
                       "speed_governor_cap_tracking_active",
                       "speed_governor_cap_tracking_error_mps",
                       "speed_governor_cap_tracking_mode_code",
                       "speed_governor_cap_tracking_mode",
                       "speed_governor_cap_tracking_recovery_frames",
                       "speed_governor_cap_tracking_hard_ceiling_applied",
                       "velocity_profile_speed_mps",
                       "velocity_profile_active",
                       "velocity_profile_station_m",
                       "track_odometer_raw_m", "map_odometer_correction_m",
                       "launch_throttle_cap", "launch_throttle_cap_active",
                       "steering_pre_rate_limit", "steering_post_rate_limit",
                       "steering_post_jerk_limit", "steering_post_sign_flip",
                       "steering_post_hard_clip", "steering_post_smoothing",
                       "steering_rate_limited_active", "steering_jerk_limited_active",
                       "steering_hard_clip_active", "steering_smoothing_active",
                       "steering_rate_limited_delta", "steering_jerk_limited_delta",
                       "steering_hard_clip_delta", "steering_smoothing_delta",
                       "steering_rate_limit_base_from_error", "steering_rate_limit_curve_scale",
                       "steering_rate_limit_curve_metric_abs", "steering_rate_limit_curve_metric_source",
                       "steering_rate_limit_curve_min",
                       "steering_rate_limit_curve_max", "steering_rate_limit_scale_min",
                       "steering_rate_limit_curve_regime_code",
                       "steering_rate_limit_after_curve", "steering_rate_limit_after_floor",
                       "steering_rate_limit_effective", "steering_rate_limit_effective_raw",
                       "steering_rate_limit_effective_smoothed",
                       "steering_rate_limit_transition_active",
                       "steering_rate_limit_requested_delta",
                       "steering_rate_limit_margin", "steering_rate_limit_unlock_delta_needed",
                       "curve_entry_assist_active", "curve_entry_assist_triggered",
                       "curve_entry_assist_rearm_frames_remaining",
                       "dynamic_curve_authority_active", "dynamic_curve_rate_request_delta",
                       "dynamic_curve_rate_deficit", "dynamic_curve_rate_boost",
                       "dynamic_curve_jerk_boost_factor",
                       "dynamic_curve_lateral_accel_est_g",
                       "dynamic_curve_lateral_jerk_est_gps",
                       "dynamic_curve_lateral_jerk_est_smoothed_gps",
                       "dynamic_curve_speed_scale", "dynamic_curve_comfort_scale",
                       "dynamic_curve_comfort_accel_gate",
                       "dynamic_curve_comfort_jerk_penalty",
                       "dynamic_curve_rate_boost_cap_effective",
                       "dynamic_curve_jerk_boost_cap_effective",
                       "dynamic_curve_hard_clip_boost",
                       "dynamic_curve_hard_clip_boost_cap_effective",
                       "dynamic_curve_hard_clip_limit_effective",
                       "dynamic_curve_entry_governor_active",
                       "dynamic_curve_entry_governor_scale",
                       "dynamic_curve_authority_deficit_streak",
                       "turn_feasibility_active", "turn_feasibility_infeasible",
                       "turn_feasibility_curvature_abs", "turn_feasibility_speed_mps",
                       "turn_feasibility_required_lat_accel_g",
                       "turn_feasibility_comfort_limit_g", "turn_feasibility_peak_limit_g",
                       "turn_feasibility_selected_limit_g", "turn_feasibility_guardband_g",
                       "turn_feasibility_margin_g", "turn_feasibility_speed_limit_mps",
                       "turn_feasibility_speed_delta_mps", "turn_feasibility_use_peak_bound",
                       "curve_unwind_active", "curve_unwind_frames_remaining",
                       "curve_unwind_progress", "curve_unwind_rate_scale",
                       "curve_unwind_jerk_scale", "curve_unwind_integral_decay_applied",
                       "curve_entry_schedule_active", "curve_entry_schedule_triggered",
                       "curve_entry_schedule_handoff_triggered", "curve_entry_schedule_frames_remaining",
                       "curve_commit_mode_active", "curve_commit_mode_triggered",
                       "curve_commit_mode_handoff_triggered", "curve_commit_mode_frames_remaining",
                       "steering_jerk_limit_effective", "steering_jerk_curve_scale",
                       "steering_jerk_limit_requested_rate_delta", "steering_jerk_limit_allowed_rate_delta",
                       "steering_jerk_limit_margin", "steering_jerk_limit_unlock_rate_delta_needed",
                       "steering_authority_gap", "steering_transfer_ratio",
                       "steering_first_limiter_stage_code",
                       "pp_alpha", "pp_lookahead_distance",
                       "pp_geometric_steering", "pp_feedback_steering",
                       "pp_curve_local_floor_active", "pp_curve_local_floor_m",
                       "pp_curve_local_lookahead_pre_floor", "pp_curve_local_lookahead_post_floor",
                       "pp_curve_local_shorten_slew_active", "pp_curve_local_shorten_delta_m",
                       "pp_ref_jump_clamped", "pp_stale_hold_active",
                       "pp_steering_jerk_limited",
                       "pp_profile_reversal_detected", "pp_profile_reversal_urgency",
                       "pp_profile_effective_taper",
                       "pp_effective_steering_rate",
                       "pp_pipeline_bypass_active",
                       "pp_speed_norm_scale", "pp_map_ff_applied",
                       "lateral_error_recovery_term_applied_rad",
                       "lateral_error_recovery_smoothstep_weight",
                       "lateral_error_recovery_e_lat_source",
                       "lateral_error_recovery_shadow_mode",
                       "mpc_feasible", "mpc_solver_status", "mpc_solve_time_ms",
                       "mpc_e_lat", "mpc_e_heading", "mpc_kappa_ref",
                       "mpc_heading_slip_steady_rad", "mpc_heading_slip_lp_rad", "mpc_heading_state_rad", "mpc_heading_slip_kappa_ref", "mpc_heading_lead_term_rad", "mpc_heading_lead_T_s", "mpc_heading_lead_kappa_bar",
                       "mpc_kappa_bias_correction", "mpc_kappa_bias_ema",
                       "mpc_leff_value", "mpc_leff_theta", "mpc_leff_P",
                       "mpc_leff_innovation", "mpc_leff_update_count",
                       "mpc_tire_cf", "mpc_tire_cr",
                       "mpc_tire_ekf_innovation", "mpc_tire_ekf_P_trace",
                       "mpc_tire_slip_angle_front", "mpc_tire_slip_angle_rear",
                       "mpc_tire_understeer_gradient", "mpc_dynamic_model_active",
                       "mpc_tire_ekf_update_count", "mpc_v_y_estimate",
                       "mpc_yaw_rate_estimate",
                       "mpc_yaw_rate_measurement", "mpc_imu_yaw_rate_raw",
                       "mpc_unity_geometry_lf", "mpc_unity_geometry_lr",
                       "mpc_unity_geometry_mass", "mpc_unity_geometry_iz",
                       "mpc_unity_geometry_active",
                       "mpc_kappa_bias_guard_active", "mpc_kappa_bias_guard_limit",
                       "mpc_kappa_active_curve_preserve_ratio",
                       "mpc_kappa_active_curve_preserve_active",
                       "mpc_kappa_active_curve_preserve_weight",
                       "mpc_kappa_active_mild_curve_authority_active",
                       "mpc_kappa_active_mild_curve_authority_weight",
                       "mpc_kappa_active_mild_curve_authority_ratio",
                       "mpc_kappa_active_mild_curve_authority_reason",
                       "mpc_kappa_active_mild_curve_authority_speed_weight",
                       "mpc_kappa_active_mild_curve_authority_curvature_weight",
                       "mpc_kappa_active_mild_curve_authority_gate_weight",
                       "mpc_fallback_active", "mpc_consecutive_failures",
                       "mpc_gt_cross_track_m", "mpc_gt_cross_track_at_car_m",
                       "mpc_gt_cross_track_road_frame_at_car_m",
                       "mpc_gt_cross_track_vehicle_frame_at_car_m",
                       "mpc_gt_cross_track_lookahead_m", "mpc_gt_cross_track_source_code",
                       "mpc_gt_cross_track_control_source_code",
                       "mpc_e_lat_reference_source", "mpc_e_lat_reference_divergence_m",
                       "mpc_e_lat_frenet_linearized_m", "mpc_e_lat_shadow_delta_m",
                       "mpc_e_lat_frenet_shadow_mode",
                       "reference_accel_mps2", "reference_accel_source",
                       "acc_idm_accel_shadow_mps2",
                       "mpc_gt_heading_error_rad",
                       "mpc_using_ground_truth", "mpc_state_feedback_active", "lane_feedback_json", "route_intent_json",
                       "mpc_kappa_preview_used", "mpc_kappa_preview_range",
                       "regime", "regime_blend_weight",
                       "regime_lateral_accel_mps2", "regime_lateral_accel_threshold_mps2",
                       "stanley_active", "stanley_heading_term", "stanley_crosstrack_term", "stanley_max_steer_rad_used",
                       "mpc_recovery_mode_suppressed",
                       "mpc_last_steering_pre_modify", "mpc_last_steering_actual",
                       "mpc_rate_limiter_active",
                       "mpc_smith_raw_e_lat", "mpc_smith_e_lat_predicted",
                       "mpc_smith_e_heading_predicted", "mpc_delay_frames_used",
                       "mpc_r_steer_rate_effective",
                       "mpc_actuator_model_active",
                       "mpc_q_lat_effective",
                       "mpc_preview_ld_m",
                       "target_lane_index", "lane_change_target_lane_index", "lane_reference_source", "lane_reference_cross_track_m",
                       "lane_change_state", "lane_change_reason", "lane_change_incentive_mps2", "lane_change_safety_margin_mps2", "lane_change_progress", "lane_change_duration_s", "lane_change_length_m", "lane_change_abort_clearance_m", "lane_change_in_lane_predicted_s", "lane_change_abort_turnaround_m", "lane_change_station_m", "lane_reference_offset_m", "lane_change_curvature_ref",
                       "regime_blend_partner_cmd", "regime_blend_partner_source", "regime_blend_incoming_cmd",
                       "interframe_steering_sent",
                       "mpc_steering_normalized",
                       "mpc_command_scale",
                       "grade_compensation_active",
                       "diag_silent_elat_dropout_active",
                       "mpc_elat_ramp_active",
                       "effective_max_accel",
                       "nmpc_used", "nmpc_feasible", "nmpc_solve_time_ms",
                       "nmpc_cost", "nmpc_iterations",
                       "nmpc_fallback_active", "nmpc_consecutive_failures",
                       "interframe_active", "interframe_updates_this_cycle",
                       "interframe_total_count", "interframe_last_e_lat",
                       "interframe_last_e_heading", "interframe_dt_actual"]:
                self.h5_file[f"control/{key}"].resize((new_size,))
            
            # Write data
            self.h5_file["control/timestamps"][current_size:] = timestamps
            self.h5_file["control/steering"][current_size:] = steerings
            self.h5_file["control/throttle"][current_size:] = throttles
            self.h5_file["control/brake"][current_size:] = brakes
            self.h5_file["control/accel_feedforward"][current_size:] = accel_feedforward_list
            self.h5_file["control/brake_feedforward"][current_size:] = brake_feedforward_list
            self.h5_file["control/longitudinal_accel_capped"][current_size:] = np.array(accel_capped_list, dtype=np.int8)
            self.h5_file["control/longitudinal_jerk_capped"][current_size:] = np.array(jerk_capped_list, dtype=np.int8)
            self.h5_file["control/longitudinal_limiter_transition_active"][current_size:] = np.array(
                longitudinal_limiter_transition_active_list, dtype=np.int8
            )
            self.h5_file["control/longitudinal_limiter_state_code"][current_size:] = (
                longitudinal_limiter_state_code_list
            )
            self.h5_file["control/longitudinal_accel_cmd_raw"][current_size:] = (
                longitudinal_accel_cmd_raw_list
            )
            self.h5_file["control/longitudinal_accel_tracking_measured_mps2"][current_size:] = (
                longitudinal_accel_tracking_measured_mps2_list
            )
            self.h5_file["control/longitudinal_speed_loop_accel_mps2"][current_size:] = (
                longitudinal_speed_loop_accel_mps2_list
            )
            self.h5_file["control/profile_posted_limit_mps"][current_size:] = (
                profile_posted_limit_mps_list
            )
            self.h5_file["control/longitudinal_accel_cmd_smoothed"][current_size:] = (
                longitudinal_accel_cmd_smoothed_list
            )
            self.h5_file["control/longitudinal_acc_idm_floor_active"][current_size:] = (
                longitudinal_acc_idm_floor_active_list
            )
            self.h5_file["control/longitudinal_acc_idm_floor_candidate_mps2"][current_size:] = (
                longitudinal_acc_idm_floor_candidate_mps2_list
            )
            self.h5_file["control/steering_before_limits"][current_size:] = steering_before
            self.h5_file["control/throttle_before_limits"][current_size:] = throttle_before
            self.h5_file["control/brake_before_limits"][current_size:] = brake_before
            self.h5_file["control/feedforward_steering"][current_size:] = feedforward_steering_list
            self.h5_file["control/feedback_steering"][current_size:] = feedback_steering_list
            self.h5_file["control/pid_integral"][current_size:] = pid_integrals
            self.h5_file["control/pid_derivative"][current_size:] = pid_derivatives
            self.h5_file["control/pid_error"][current_size:] = pid_errors
            self.h5_file["control/lateral_error"][current_size:] = lateral_errors
            self.h5_file["control/heading_error"][current_size:] = heading_errors
            self.h5_file["control/total_error"][current_size:] = total_errors
            self.h5_file["control/total_error_scaled"][current_size:] = total_error_scaled_list
            self.h5_file["control/straight_sign_flip_override_active"][current_size:] = np.array(
                straight_sign_flip_override_list, dtype=np.int8
            )
            self.h5_file["control/straight_sign_flip_triggered"][current_size:] = np.array(
                straight_sign_flip_triggered_list, dtype=np.int8
            )
            self.h5_file["control/straight_sign_flip_trigger_error"][current_size:] = (
                straight_sign_flip_trigger_error_list
            )
            self.h5_file["control/straight_sign_flip_frames_remaining"][current_size:] = np.array(
                straight_sign_flip_frames_remaining_list, dtype=np.int16
            )
            self.h5_file["control/calculated_steering_angle_deg"][current_size:] = calculated_steering_angles
            self.h5_file["control/raw_steering"][current_size:] = raw_steerings
            self.h5_file["control/lateral_correction"][current_size:] = lateral_corrections
            self.h5_file["control/path_curvature_input"][current_size:] = path_curvature_inputs
            self.h5_file["control/path_curvature_source_used"][current_size:] = np.array(
                path_curvature_source_used_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/path_curvature_primary_abs"][current_size:] = np.array(
                path_curvature_primary_abs_list, dtype=np.float32
            )
            self.h5_file["control/path_curvature_lane_abs"][current_size:] = np.array(
                path_curvature_lane_abs_list, dtype=np.float32
            )
            self.h5_file["control/curvature_primary_abs"][current_size:] = np.array(
                curvature_primary_abs_list, dtype=np.float32
            )
            self.h5_file["control/curvature_primary_source"][current_size:] = np.array(
                curvature_primary_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/curvature_map_abs"][current_size:] = np.array(
                curvature_map_abs_list, dtype=np.float32
            )
            self.h5_file["control/curvature_lane_context_abs"][current_size:] = np.array(
                curvature_lane_context_abs_list, dtype=np.float32
            )
            self.h5_file["control/curvature_preview_abs"][current_size:] = np.array(
                curvature_preview_abs_list, dtype=np.float32
            )
            self.h5_file["control/curvature_source_diverged"][current_size:] = np.array(
                curvature_source_diverged_list, dtype=np.int8
            )
            self.h5_file["control/curvature_map_authority_lost"][current_size:] = np.array(
                curvature_map_authority_lost_list, dtype=np.int8
            )
            self.h5_file["control/curvature_source_divergence_abs"][current_size:] = np.array(
                curvature_source_divergence_abs_list, dtype=np.float32
            )
            self.h5_file["control/curvature_selection_reason"][current_size:] = np.array(
                curvature_selection_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/map_health_ok"][current_size:] = np.array(
                map_health_ok_list, dtype=np.int8
            )
            self.h5_file["control/track_match_ok"][current_size:] = np.array(
                track_match_ok_list, dtype=np.int8
            )
            self.h5_file["control/map_segment_lookup_success_rate"][current_size:] = np.array(
                map_segment_lookup_success_rate_list, dtype=np.float32
            )
            self.h5_file["control/map_teleport_skip_count"][current_size:] = np.array(
                map_teleport_skip_count_list, dtype=np.int32
            )
            self.h5_file["control/teleport_detected"][current_size:] = np.array(
                teleport_detected_list, dtype=np.int8
            )
            self.h5_file["control/teleport_jump_m"][current_size:] = np.array(
                teleport_jump_m_list, dtype=np.float32
            )
            self.h5_file["control/teleport_expected_motion_m"][current_size:] = np.array(
                teleport_expected_motion_m_list, dtype=np.float32
            )
            self.h5_file["control/teleport_motion_ratio"][current_size:] = np.array(
                teleport_motion_ratio_list, dtype=np.float32
            )
            self.h5_file["control/teleport_guard_suppressed"][current_size:] = np.array(
                teleport_guard_suppressed_list, dtype=np.int8
            )
            self.h5_file["control/teleport_continuity_suspect"][current_size:] = np.array(
                teleport_continuity_suspect_list, dtype=np.int8
            )
            self.h5_file["control/teleport_guard_reason_code"][current_size:] = np.array(
                teleport_guard_reason_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=48),
            )
            self.h5_file["control/teleport_dynamic_threshold_m"][current_size:] = np.array(
                teleport_dynamic_threshold_m_list, dtype=np.float32
            )
            self.h5_file["control/teleport_hard_override_threshold_m"][current_size:] = np.array(
                teleport_hard_override_threshold_m_list, dtype=np.float32
            )
            self.h5_file["control/teleport_effective_dt_s"][current_size:] = np.array(
                teleport_effective_dt_s_list, dtype=np.float32
            )
            self.h5_file["control/teleport_unity_dt_s"][current_size:] = np.array(
                teleport_unity_dt_s_list, dtype=np.float32
            )
            self.h5_file["control/post_jump_cooldown_active"][current_size:] = np.array(
                post_jump_cooldown_active_list, dtype=np.int8
            )
            self.h5_file["control/post_jump_cooldown_frames_remaining"][current_size:] = np.array(
                post_jump_cooldown_frames_remaining_list, dtype=np.int16
            )
            self.h5_file["control/post_jump_reason_code"][current_size:] = np.array(
                post_jump_reason_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/reference_velocity_effective"][current_size:] = np.array(
                reference_velocity_effective_list, dtype=np.float32
            )
            self.h5_file["control/map_odometer_jump_rate"][current_size:] = np.array(
                map_odometer_jump_rate_list, dtype=np.float32
            )
            self.h5_file["control/curvature_contract_consistent_controller"][current_size:] = np.array(
                curvature_contract_consistent_controller_list, dtype=np.int8
            )
            self.h5_file["control/curvature_contract_consistent_governor"][current_size:] = np.array(
                curvature_contract_consistent_governor_list, dtype=np.int8
            )
            self.h5_file["control/curvature_contract_consistent_intent"][current_size:] = np.array(
                curvature_contract_consistent_intent_list, dtype=np.int8
            )
            self.h5_file["control/curvature_contract_consistent_all"][current_size:] = np.array(
                curvature_contract_consistent_all_list, dtype=np.int8
            )
            self.h5_file["control/curvature_contract_mismatch_reason"][current_size:] = np.array(
                curvature_contract_mismatch_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/is_straight"][current_size:] = np.array(is_straight_list, dtype=np.int8)
            self.h5_file["control/is_control_straight_proxy"][current_size:] = np.array(
                is_control_straight_proxy_list, dtype=np.int8
            )
            self.h5_file["control/curve_upcoming"][current_size:] = np.array(
                curve_upcoming_list, dtype=np.int8
            )
            self.h5_file["control/curve_at_car"][current_size:] = np.array(
                curve_at_car_list, dtype=np.int8
            )
            self.h5_file["control/curve_at_car_distance_remaining_m"][current_size:] = (
                curve_at_car_distance_remaining_m_list
            )
            curve_phase_source_array = np.array(
                curve_phase_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/curve_phase_source"][current_size:] = (
                curve_phase_source_array
            )
            self.h5_file["control/curve_phase_use_preview_curvature"][current_size:] = np.array(
                curve_phase_use_preview_curvature_list, dtype=np.int8
            )
            self.h5_file["control/curve_phase_preview_curvature_abs"][current_size:] = (
                curve_phase_preview_curvature_abs_list
            )
            self.h5_file["control/regime_preview_curvature_abs"][current_size:] = regime_preview_curvature_abs_list
            self.h5_file["control/regime_preview_distance_m"][current_size:] = regime_preview_distance_m_list
            self.h5_file["control/curve_phase_preview_curvature_valid"][current_size:] = np.array(
                curve_phase_preview_curvature_valid_list, dtype=np.int8
            )
            self.h5_file["control/curve_phase_preview_upcoming"][current_size:] = np.array(
                curve_phase_preview_upcoming_list, dtype=np.int8
            )
            self.h5_file["control/curve_phase_preview_enter_threshold"][current_size:] = (
                curve_phase_preview_enter_threshold_list
            )
            self.h5_file["control/curve_phase_preview_exit_threshold"][current_size:] = (
                curve_phase_preview_exit_threshold_list
            )
            curve_scheduler_mode_array = np.array(
                curve_scheduler_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/curve_scheduler_mode"][current_size:] = (
                curve_scheduler_mode_array
            )
            self.h5_file["control/curve_phase"][current_size:] = curve_phase_list
            self.h5_file["control/curve_phase_raw"][current_size:] = curve_phase_raw_list
            curve_phase_state_array = np.array(
                curve_phase_state_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=16),
            )
            self.h5_file["control/curve_phase_state"][current_size:] = curve_phase_state_array
            self.h5_file["control/curve_phase_rearm_event"][current_size:] = np.array(
                curve_phase_rearm_event_list, dtype=np.int8
            )
            self.h5_file["control/curve_phase_entry_frames"][current_size:] = np.array(
                curve_phase_entry_frames_list, dtype=np.int32
            )
            self.h5_file["control/curve_phase_rearm_hold_frames"][current_size:] = np.array(
                curve_phase_rearm_hold_frames_list, dtype=np.int32
            )
            self.h5_file["control/curve_phase_term_preview"][current_size:] = (
                curve_phase_term_preview_list
            )
            self.h5_file["control/curve_phase_term_path"][current_size:] = (
                curve_phase_term_path_list
            )
            self.h5_file["control/curve_phase_term_rise"][current_size:] = (
                curve_phase_term_rise_list
            )
            self.h5_file["control/curve_phase_term_time"][current_size:] = (
                curve_phase_term_time_list
            )
            self.h5_file["control/curve_phase_curvature_rise_abs"][current_size:] = (
                curve_phase_curvature_rise_abs_list
            )
            self.h5_file["control/curve_preview_far_upcoming"][current_size:] = np.array(
                curve_preview_far_upcoming_list, dtype=np.int8
            )
            self.h5_file["control/curve_preview_far_phase"][current_size:] = (
                curve_preview_far_phase_list
            )
            self.h5_file["control/curve_local_phase"][current_size:] = curve_local_phase_list
            self.h5_file["control/curve_local_phase_raw"][current_size:] = curve_local_phase_raw_list
            curve_local_state_array = np.array(
                curve_local_state_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=16),
            )
            self.h5_file["control/curve_local_state"][current_size:] = curve_local_state_array
            curve_local_phase_source_array = np.array(
                curve_local_phase_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/curve_local_phase_source"][current_size:] = (
                curve_local_phase_source_array
            )
            curve_local_entry_driver_array = np.array(
                curve_local_entry_driver_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/curve_local_entry_driver"][current_size:] = (
                curve_local_entry_driver_array
            )
            self.h5_file["control/curve_local_entry_severity"][current_size:] = (
                curve_local_entry_severity_list
            )
            self.h5_file["control/curve_local_entry_on_effective"][current_size:] = (
                curve_local_entry_on_effective_list
            )
            self.h5_file["control/curve_local_phase_distance_start_effective_m"][current_size:] = (
                curve_local_phase_distance_start_effective_m_list
            )
            self.h5_file["control/curve_local_phase_time_start_effective_s"][current_size:] = (
                curve_local_phase_time_start_effective_s_list
            )
            self.h5_file["control/curve_local_arm_ready"][current_size:] = np.array(
                curve_local_arm_ready_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_time_ready"][current_size:] = np.array(
                curve_local_time_ready_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_in_curve_now"][current_size:] = np.array(
                curve_local_in_curve_now_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_commit_ready"][current_size:] = np.array(
                curve_local_commit_ready_list, dtype=np.int8
            )
            curve_local_commit_driver_array = np.array(
                curve_local_commit_driver_list,
                dtype=h5py.string_dtype(encoding="utf-8", length=16),
            )
            self.h5_file["control/curve_local_commit_driver"][current_size:] = (
                curve_local_commit_driver_array
            )
            self.h5_file["control/curve_local_arm_phase_raw"][current_size:] = (
                curve_local_arm_phase_raw_list
            )
            self.h5_file["control/curve_local_sustain_phase_raw"][current_size:] = (
                curve_local_sustain_phase_raw_list
            )
            self.h5_file["control/curve_local_path_sustain_active"][current_size:] = np.array(
                curve_local_path_sustain_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_distance_ready"][current_size:] = np.array(
                curve_local_distance_ready_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_distance_horizon_m"][current_size:] = (
                curve_local_distance_horizon_m_list
            )
            self.h5_file["control/curve_local_time_horizon_s"][current_size:] = (
                curve_local_time_horizon_s_list
            )
            self.h5_file["control/curve_local_reentry_ready"][current_size:] = np.array(
                curve_local_reentry_ready_list, dtype=np.int8
            )
            curve_activation_blocker_mode_array = np.array(
                curve_activation_blocker_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=48),
            )
            self.h5_file["control/curve_activation_blocker_mode"][current_size:] = (
                curve_activation_blocker_mode_array
            )
            self.h5_file["control/curve_local_arm_phase_deficit"][current_size:] = (
                curve_local_arm_phase_deficit_list
            )
            self.h5_file["control/curve_local_arm_effect_score"][current_size:] = (
                curve_local_arm_effect_score_list
            )
            self.h5_file["control/curve_local_arm_effect_heading_term"][current_size:] = (
                curve_local_arm_effect_heading_term_list
            )
            self.h5_file["control/curve_local_arm_effect_lateral_shift_term"][current_size:] = (
                curve_local_arm_effect_lateral_shift_term_list
            )
            self.h5_file["control/curve_local_arm_effect_time_support_term"][current_size:] = (
                curve_local_arm_effect_time_support_term_list
            )
            self.h5_file["control/curve_local_dynamic_sustain_effect_score"][current_size:] = (
                curve_local_dynamic_sustain_effect_score_list
            )
            self.h5_file["control/curve_preactivation_authority_weight"][current_size:] = (
                curve_preactivation_authority_weight_list
            )
            self.h5_file["control/curve_preactivation_authority_active"][current_size:] = np.array(
                curve_preactivation_authority_active_list, dtype=np.int8
            )
            curve_preactivation_blocker_mode_array = np.array(
                curve_preactivation_blocker_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=48),
            )
            self.h5_file["control/curve_preactivation_blocker_mode"][current_size:] = (
                curve_preactivation_blocker_mode_array
            )
            self.h5_file["control/curve_preactivation_preview_weight"][current_size:] = (
                curve_preactivation_preview_weight_list
            )
            self.h5_file["control/curve_preactivation_speed_weight"][current_size:] = (
                curve_preactivation_speed_weight_list
            )
            self.h5_file["control/curve_preactivation_curvature_weight"][current_size:] = (
                curve_preactivation_curvature_weight_list
            )
            self.h5_file["control/curve_preactivation_distance_weight"][current_size:] = (
                curve_preactivation_distance_weight_list
            )
            self.h5_file["control/curve_preactivation_kappa_floor"][current_size:] = (
                curve_preactivation_kappa_floor_list
            )
            self.h5_file["control/curve_preactivation_lookahead_target"][current_size:] = (
                curve_preactivation_lookahead_target_list
            )
            self.h5_file["control/curve_preactivation_speed_cap_target"][current_size:] = (
                curve_preactivation_speed_cap_target_list
            )
            self.h5_file["control/curve_local_rearm_cooldown_active"][current_size:] = np.array(
                curve_local_rearm_cooldown_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_force_straight_active"][current_size:] = np.array(
                curve_local_force_straight_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_local_commit_streak_frames"][current_size:] = np.array(
                curve_local_commit_streak_frames_list, dtype=np.int32
            )
            self.h5_file["control/curve_intent"][current_size:] = curve_intent_list
            self.h5_file["control/curve_intent_raw"][current_size:] = curve_intent_raw_list
            curve_intent_state_array = np.array(
                curve_intent_state_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=16),
            )
            self.h5_file["control/curve_intent_state"][current_size:] = curve_intent_state_array
            self.h5_file["control/curve_intent_term_preview"][current_size:] = (
                curve_intent_term_preview_list
            )
            self.h5_file["control/curve_intent_term_path"][current_size:] = (
                curve_intent_term_path_list
            )
            self.h5_file["control/curve_intent_term_rise"][current_size:] = (
                curve_intent_term_rise_list
            )
            self.h5_file["control/curve_intent_confidence"][current_size:] = (
                curve_intent_confidence_list
            )
            self.h5_file["control/curve_intent_watchdog_triggered"][current_size:] = np.array(
                curve_intent_watchdog_triggered_list, dtype=np.int8
            )
            self.h5_file["control/curve_intent_speed_guardrail_active"][current_size:] = np.array(
                curve_intent_speed_guardrail_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_intent_speed_guardrail_cap_mps"][current_size:] = (
                curve_intent_speed_guardrail_cap_mps_list
            )
            self.h5_file["control/curve_intent_speed_guardrail_confidence"][current_size:] = (
                curve_intent_speed_guardrail_confidence_list
            )
            self.h5_file["control/curve_anticipation_score"][current_size:] = (
                curve_anticipation_score_list
            )
            self.h5_file["control/curve_anticipation_score_raw"][current_size:] = (
                curve_anticipation_score_raw_list
            )
            self.h5_file["control/curve_anticipation_active"][current_size:] = np.array(
                curve_anticipation_active_list, dtype=np.int8
            )
            curve_anticipation_source_array = np.array(
                curve_anticipation_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/curve_anticipation_source"][current_size:] = (
                curve_anticipation_source_array
            )
            self.h5_file["control/curve_anticipation_term_curvature"][current_size:] = (
                curve_anticipation_term_curvature_list
            )
            self.h5_file["control/curve_anticipation_term_heading"][current_size:] = (
                curve_anticipation_term_heading_list
            )
            self.h5_file["control/curve_anticipation_term_far_rise"][current_size:] = (
                curve_anticipation_term_far_rise_list
            )
            self.h5_file["control/curve_anticipation_distance_weight"][current_size:] = (
                curve_anticipation_distance_weight_list
            )
            self.h5_file["control/reference_lookahead_target"][current_size:] = (
                reference_lookahead_target_list
            )
            self.h5_file["control/reference_lookahead_target_pre_entry_guard"][current_size:] = (
                reference_lookahead_target_pre_entry_guard_list
            )
            self.h5_file["control/reference_lookahead_after_slew"][current_size:] = (
                reference_lookahead_after_slew_list
            )
            self.h5_file["control/reference_lookahead_active"][current_size:] = (
                reference_lookahead_active_list
            )
            self.h5_file["control/reference_lookahead_owner_nominal_target"][current_size:] = (
                reference_lookahead_owner_nominal_target_list
            )
            self.h5_file["control/reference_lookahead_owner_commit_band_target"][current_size:] = (
                reference_lookahead_owner_commit_band_target_list
            )
            self.h5_file["control/reference_lookahead_owner_entry_progress"][current_size:] = (
                reference_lookahead_owner_entry_progress_list
            )
            self.h5_file["control/reference_lookahead_owner_commit_distance_progress"][current_size:] = (
                reference_lookahead_owner_commit_distance_progress_list
            )
            self.h5_file["control/reference_lookahead_owner_commit_phase_progress"][current_size:] = (
                reference_lookahead_owner_commit_phase_progress_list
            )
            self.h5_file["control/reference_lookahead_owner_commit_progress"][current_size:] = (
                reference_lookahead_owner_commit_progress_list
            )
            self.h5_file["control/reference_lookahead_owner_commit_distance_start_effective_m"][current_size:] = (
                reference_lookahead_owner_commit_distance_start_effective_m_list
            )
            self.h5_file["control/reference_lookahead_owner_commit_band_clamp_active"][current_size:] = np.array(
                reference_lookahead_owner_commit_band_clamp_active_list, dtype=np.int8
            )
            self.h5_file["control/reference_lookahead_owner_commit_band_clamp_delta_m"][current_size:] = (
                reference_lookahead_owner_commit_band_clamp_delta_m_list
            )
            self.h5_file["control/reference_lookahead_local_gate_weight"][current_size:] = (
                reference_lookahead_local_gate_weight_list
            )
            reference_lookahead_owner_mode_array = np.array(
                reference_lookahead_owner_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/reference_lookahead_owner_mode"][current_size:] = (
                reference_lookahead_owner_mode_array
            )
            reference_lookahead_entry_weight_source_array = np.array(
                reference_lookahead_entry_weight_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/reference_lookahead_entry_weight_source"][current_size:] = (
                reference_lookahead_entry_weight_source_array
            )
            self.h5_file["control/reference_lookahead_fallback_active"][current_size:] = np.array(
                reference_lookahead_fallback_active_list, dtype=np.int8
            )
            self.h5_file["control/reference_lookahead_entry_shorten_guard_active"][current_size:] = np.array(
                reference_lookahead_entry_shorten_guard_active_list, dtype=np.int8
            )
            self.h5_file["control/reference_lookahead_entry_shorten_guard_delta_m"][current_size:] = (
                reference_lookahead_entry_shorten_guard_delta_m_list
            )
            local_curve_reference_mode_array = np.array(
                local_curve_reference_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=16),
            )
            self.h5_file["control/local_curve_reference_mode"][current_size:] = (
                local_curve_reference_mode_array
            )
            local_curve_reference_requested_mode_array = np.array(
                local_curve_reference_requested_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=16),
            )
            self.h5_file["control/local_curve_reference_requested_mode"][current_size:] = (
                local_curve_reference_requested_mode_array
            )
            self.h5_file["control/local_curve_reference_active"][current_size:] = np.array(
                local_curve_reference_active_list, dtype=np.int8
            )
            self.h5_file["control/local_curve_reference_shadow_only"][current_size:] = np.array(
                local_curve_reference_shadow_only_list, dtype=np.int8
            )
            self.h5_file["control/local_curve_reference_shadow_promotion_active"][current_size:] = np.array(
                local_curve_reference_shadow_promotion_active_list, dtype=np.int8
            )
            self.h5_file["control/local_curve_reference_shadow_promotion_weight"][current_size:] = (
                local_curve_reference_shadow_promotion_weight_list
            )
            self.h5_file["control/local_curve_reference_shadow_promotion_blend_floor"][current_size:] = (
                local_curve_reference_shadow_promotion_blend_floor_list
            )
            local_curve_reference_shadow_promotion_reason_array = np.array(
                local_curve_reference_shadow_promotion_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/local_curve_reference_shadow_promotion_reason"][current_size:] = (
                local_curve_reference_shadow_promotion_reason_array
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_active"][current_size:] = np.array(
                local_curve_reference_guarded_bounded_active_list, dtype=np.int8
            )
            local_curve_reference_guarded_bounded_reason_array = np.array(
                local_curve_reference_guarded_bounded_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=40),
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_reason"][current_size:] = (
                local_curve_reference_guarded_bounded_reason_array
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_dwell_frames"][current_size:] = (
                local_curve_reference_guarded_bounded_dwell_frames_list
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_trigger_raw_delta_m"][current_size:] = (
                local_curve_reference_guarded_bounded_trigger_raw_delta_m_list
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_exit_raw_delta_m"][current_size:] = (
                local_curve_reference_guarded_bounded_exit_raw_delta_m_list
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_trigger_weight"][current_size:] = (
                local_curve_reference_guarded_bounded_trigger_weight_list
            )
            self.h5_file["control/local_curve_reference_guarded_bounded_blend_floor"][current_size:] = (
                local_curve_reference_guarded_bounded_blend_floor_list
            )
            self.h5_file["control/reference_distractor_guard_active"][current_size:] = np.array(
                reference_distractor_guard_active_list, dtype=np.int8
            )
            reference_distractor_guard_reason_array = np.array(
                reference_distractor_guard_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=40),
            )
            self.h5_file["control/reference_distractor_guard_reason"][current_size:] = (
                reference_distractor_guard_reason_array
            )
            self.h5_file["control/reference_distractor_guard_dwell_frames"][current_size:] = (
                reference_distractor_guard_dwell_frames_list
            )
            self.h5_file["control/reference_distractor_guard_trigger_center_error_m"][current_size:] = (
                reference_distractor_guard_trigger_center_error_m_list
            )
            self.h5_file["control/reference_distractor_guard_exit_center_error_m"][current_size:] = (
                reference_distractor_guard_exit_center_error_m_list
            )
            self.h5_file["control/reference_distractor_guard_center_error_m"][current_size:] = (
                reference_distractor_guard_center_error_m_list
            )
            self.h5_file["control/reference_distractor_guard_width_error_m"][current_size:] = (
                reference_distractor_guard_width_error_m_list
            )
            self.h5_file["control/reference_distractor_guard_trigger_weight"][current_size:] = (
                reference_distractor_guard_trigger_weight_list
            )
            self.h5_file["control/reference_distractor_guard_blend_weight"][current_size:] = (
                reference_distractor_guard_blend_weight_list
            )
            self.h5_file["control/reference_distractor_guard_expected_center_x_m"][current_size:] = (
                reference_distractor_guard_expected_center_x_m_list
            )
            self.h5_file["control/reference_distractor_guard_expected_heading_rad"][current_size:] = (
                reference_distractor_guard_expected_heading_rad_list
            )
            self.h5_file["control/reference_distractor_input_guard_active"][current_size:] = np.array(
                reference_distractor_input_guard_active_list, dtype=np.int8
            )
            reference_distractor_input_guard_reason_array = np.array(
                reference_distractor_input_guard_reason_list,
                dtype=self.h5_file["control/reference_distractor_input_guard_reason"].dtype,
            )
            self.h5_file["control/reference_distractor_input_guard_reason"][current_size:] = (
                reference_distractor_input_guard_reason_array
            )
            self.h5_file["control/reference_distractor_input_guard_dwell_frames"][current_size:] = np.array(
                reference_distractor_input_guard_dwell_frames_list, dtype=np.int32
            )
            self.h5_file["control/reference_distractor_input_guard_trigger_center_error_m"][current_size:] = (
                reference_distractor_input_guard_trigger_center_error_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_exit_center_error_m"][current_size:] = (
                reference_distractor_input_guard_exit_center_error_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_center_error_m"][current_size:] = (
                reference_distractor_input_guard_center_error_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_width_error_m"][current_size:] = (
                reference_distractor_input_guard_width_error_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_trigger_weight"][current_size:] = (
                reference_distractor_input_guard_trigger_weight_list
            )
            self.h5_file["control/reference_distractor_input_guard_expected_center_x_m"][current_size:] = (
                reference_distractor_input_guard_expected_center_x_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_synthetic_left_lane_x_m"][current_size:] = (
                reference_distractor_input_guard_synthetic_left_lane_x_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_synthetic_right_lane_x_m"][current_size:] = (
                reference_distractor_input_guard_synthetic_right_lane_x_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_synthetic_lane_width_m"][current_size:] = (
                reference_distractor_input_guard_synthetic_lane_width_m_list
            )
            self.h5_file["control/reference_distractor_input_guard_suppressed_lane_coeffs"][current_size:] = np.array(
                reference_distractor_input_guard_suppressed_lane_coeffs_list, dtype=np.int8
            )
            self.h5_file["control/reference_distractor_input_guard_center_history_seeded"][current_size:] = np.array(
                reference_distractor_input_guard_center_history_seeded_list, dtype=np.int8
            )
            self.h5_file["control/local_curve_reference_valid"][current_size:] = np.array(
                local_curve_reference_valid_list, dtype=np.int8
            )
            local_curve_reference_source_array = np.array(
                local_curve_reference_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/local_curve_reference_source"][current_size:] = (
                local_curve_reference_source_array
            )
            self.h5_file["control/local_curve_reference_fallback_active"][current_size:] = np.array(
                local_curve_reference_fallback_active_list, dtype=np.int8
            )
            local_curve_reference_fallback_reason_array = np.array(
                local_curve_reference_fallback_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/local_curve_reference_fallback_reason"][current_size:] = (
                local_curve_reference_fallback_reason_array
            )
            self.h5_file["control/local_curve_reference_blend_weight"][current_size:] = (
                local_curve_reference_blend_weight_list
            )
            self.h5_file["control/local_curve_reference_progress_weight"][current_size:] = (
                local_curve_reference_progress_weight_list
            )
            self.h5_file["control/local_curve_reference_arc_curvature_abs"][current_size:] = (
                local_curve_reference_arc_curvature_abs_list
            )
            self.h5_file["control/local_curve_reference_target_x"][current_size:] = (
                local_curve_reference_target_x_list
            )
            self.h5_file["control/local_curve_reference_target_y"][current_size:] = (
                local_curve_reference_target_y_list
            )
            self.h5_file["control/local_curve_reference_target_heading"][current_size:] = (
                local_curve_reference_target_heading_list
            )
            self.h5_file["control/local_curve_reference_target_distance_m"][current_size:] = (
                local_curve_reference_target_distance_m_list
            )
            self.h5_file["control/local_curve_reference_vs_planner_delta_m"][current_size:] = (
                local_curve_reference_vs_planner_delta_m_list
            )
            self.h5_file["control/local_curve_reference_curve_direction_sign"][current_size:] = (
                local_curve_reference_curve_direction_sign_list
            )
            self.h5_file["control/local_curve_reference_curve_progress_ratio"][current_size:] = (
                local_curve_reference_curve_progress_ratio_list
            )
            self.h5_file["control/local_curve_reference_distance_to_curve_start_m"][current_size:] = (
                local_curve_reference_distance_to_curve_start_m_list
            )
            self.h5_file["control/local_curve_reference_raw_delta_m"][current_size:] = (
                local_curve_reference_raw_delta_m_list
            )
            self.h5_file["control/local_curve_reference_capped_delta_m"][current_size:] = (
                local_curve_reference_capped_delta_m_list
            )
            self.h5_file["control/local_curve_reference_cap_active"][current_size:] = np.array(
                local_curve_reference_cap_active_list, dtype=np.int8
            )
            self.h5_file["control/distance_to_next_curve_start_m"][current_size:] = (
                distance_to_next_curve_start_m_list
            )
            self.h5_file["control/time_to_next_curve_start_s"][current_size:] = (
                time_to_next_curve_start_s_list
            )
            self.h5_file["control/is_road_straight"][current_size:] = np.array(
                is_road_straight_list, dtype=np.int8
            )
            self.h5_file["control/road_curvature_valid"][current_size:] = np.array(
                road_curvature_valid_list, dtype=np.int8
            )
            self.h5_file["control/road_curvature_abs"][current_size:] = road_curvature_abs_list
            road_curvature_source_array = np.array(
                road_curvature_source_list, dtype=h5py.string_dtype(encoding='utf-8', length=64)
            )
            self.h5_file["control/road_curvature_source"][current_size:] = (
                road_curvature_source_array
            )
            self.h5_file["control/straight_oscillation_rate"][current_size:] = straight_oscillation_rate_list
            self.h5_file["control/tuned_deadband"][current_size:] = tuned_deadband_list
            self.h5_file["control/tuned_error_smoothing_alpha"][current_size:] = tuned_error_smoothing_alpha_list
            self.h5_file["control/lateral_grade_damping"][current_size:] = lateral_grade_damping_list
            self.h5_file["control/lateral_error_smoothing_alpha_effective"][current_size:] = (
                lateral_error_smoothing_alpha_effective_list
            )
            # NEW: Write control stale data
            self.h5_file["control/using_stale_perception"][current_size:] = using_stale_perception_list
            stale_perception_reason_array = np.array(stale_perception_reason_list, dtype=h5py.string_dtype(encoding='utf-8', length=50))
            self.h5_file["control/stale_perception_reason"][current_size:] = stale_perception_reason_array
            self.h5_file["control/emergency_stop"][current_size:] = emergency_stop_list
            self.h5_file["control/e2e_front_ready_mono_s"][current_size:] = np.array(
                e2e_front_ready_mono_s_list, dtype=np.float64
            )
            self.h5_file["control/e2e_vehicle_ready_mono_s"][current_size:] = np.array(
                e2e_vehicle_ready_mono_s_list, dtype=np.float64
            )
            self.h5_file["control/e2e_inputs_ready_mono_s"][current_size:] = np.array(
                e2e_inputs_ready_mono_s_list, dtype=np.float64
            )
            self.h5_file["control/e2e_control_sent_mono_s"][current_size:] = np.array(
                e2e_control_sent_mono_s_list, dtype=np.float64
            )
            self.h5_file["control/e2e_latency_ms"][current_size:] = np.array(
                e2e_latency_ms_list, dtype=np.float32
            )
            self.h5_file["control/e2e_latency_mode"][current_size:] = np.array(
                e2e_latency_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=64),
            )
            self.h5_file["control/perf_perception_ms"][current_size:] = np.array(
                perf_perception_ms_list, dtype=np.float32
            )
            self.h5_file["control/perf_planning_ms"][current_size:] = np.array(
                perf_planning_ms_list, dtype=np.float32
            )
            self.h5_file["control/perf_control_ms"][current_size:] = np.array(
                perf_control_ms_list, dtype=np.float32
            )
            self.h5_file["control/perf_hdf5_write_ms"][current_size:] = np.array(
                perf_hdf5_write_ms_list, dtype=np.float32
            )
            self.h5_file["control/perf_wait_input_ms"][current_size:] = np.array(
                perf_wait_input_ms_list, dtype=np.float32
            )
            self.h5_file["control/target_speed_raw"][current_size:] = target_speed_raw_list
            self.h5_file["control/target_speed_post_limits"][current_size:] = target_speed_post_limits_list
            self.h5_file["control/target_speed_planned"][current_size:] = target_speed_planned_list
            self.h5_file["control/target_speed_final"][current_size:] = target_speed_final_list
            self.h5_file["control/governor_target_speed_mps"][current_size:] = np.array(
                governor_target_speed_mps_list, dtype=np.float32
            )
            self.h5_file["control/acc_target_speed_mps"][current_size:] = np.array(
                acc_target_speed_control_list, dtype=np.float32
            )
            self.h5_file["control/planner_target_speed_applied_mps"][current_size:] = np.array(
                planner_target_speed_applied_mps_list, dtype=np.float32
            )
            self.h5_file["control/final_longitudinal_target_mps"][current_size:] = np.array(
                final_longitudinal_target_mps_list, dtype=np.float32
            )
            self.h5_file["control/final_longitudinal_owner_code"][current_size:] = np.array(
                final_longitudinal_owner_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/reference_velocity_source_code"][current_size:] = np.array(
                reference_velocity_source_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/target_speed_slew_active"][current_size:] = np.array(target_speed_slew_active_list, dtype=np.int8)
            self.h5_file["control/target_speed_ramp_active"][current_size:] = np.array(target_speed_ramp_active_list, dtype=np.int8)
            self.h5_file["control/speed_governor_active_limiter_code"][current_size:] = (
                speed_governor_active_limiter_code_list
            )
            self.h5_file["control/speed_governor_active_limiter"][current_size:] = np.array(
                speed_governor_active_limiter_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/speed_owner_binding"][current_size:] = np.array(speed_owner_binding_list, dtype=h5py.string_dtype(encoding='utf-8', length=32))
            self.h5_file["control/speed_governor_comfort_speed"][current_size:] = speed_governor_comfort_speed_list
            self.h5_file["control/speed_governor_preview_speed"][current_size:] = speed_governor_preview_speed_list
            self.h5_file["control/speed_governor_horizon_speed"][current_size:] = speed_governor_horizon_speed_list
            self.h5_file["control/speed_governor_curve_cap_speed"][current_size:] = (
                speed_governor_curve_cap_speed_list
            )
            self.h5_file["control/speed_governor_curve_cap_active"][current_size:] = np.array(
                speed_governor_curve_cap_active_list, dtype=np.int8
            )
            self.h5_file["control/speed_governor_curve_cap_reason"][current_size:] = np.array(
                speed_governor_curve_cap_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/speed_governor_curve_cap_margin_mps"][current_size:] = (
                speed_governor_curve_cap_margin_mps_list
            )
            self.h5_file["control/speed_governor_curve_cap_shadow_mode"][current_size:] = np.array(
                speed_governor_curve_cap_shadow_mode_list, dtype=np.int8
            )
            self.h5_file["control/speed_governor_feasibility_backstop_active"][current_size:] = np.array(
                speed_governor_feasibility_backstop_active_list, dtype=np.int8
            )
            self.h5_file["control/speed_governor_feasibility_backstop_speed"][current_size:] = np.array(
                speed_governor_feasibility_backstop_speed_list, dtype=np.float32
            )
            self.h5_file["control/speed_governor_cap_tracking_active"][current_size:] = np.array(
                speed_governor_cap_tracking_active_list, dtype=np.int8
            )
            self.h5_file["control/speed_governor_cap_tracking_error_mps"][current_size:] = np.array(
                speed_governor_cap_tracking_error_mps_list, dtype=np.float32
            )
            self.h5_file["control/speed_governor_cap_tracking_mode_code"][current_size:] = (
                speed_governor_cap_tracking_mode_code_list
            )
            self.h5_file["control/speed_governor_cap_tracking_mode"][current_size:] = np.array(
                speed_governor_cap_tracking_mode_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=24),
            )
            self.h5_file["control/speed_governor_cap_tracking_recovery_frames"][current_size:] = np.array(
                speed_governor_cap_tracking_recovery_frames_list, dtype=np.int16
            )
            self.h5_file["control/speed_governor_cap_tracking_hard_ceiling_applied"][current_size:] = np.array(
                speed_governor_cap_tracking_hard_ceiling_applied_list, dtype=np.int8
            )
            self.h5_file["control/velocity_profile_speed_mps"][current_size:] = np.array(
                velocity_profile_speed_mps_list, dtype=np.float32
            )
            self.h5_file["control/velocity_profile_active"][current_size:] = np.array(
                velocity_profile_active_list, dtype=np.int8
            )
            self.h5_file["control/velocity_profile_station_m"][current_size:] = np.array(
                velocity_profile_station_m_list, dtype=np.float32
            )
            self.h5_file["control/track_odometer_raw_m"][current_size:] = np.array(track_odometer_raw_m_list, dtype=np.float32)
            self.h5_file["control/map_odometer_correction_m"][current_size:] = np.array(map_odometer_correction_m_list, dtype=np.float32)
            self.h5_file["control/launch_throttle_cap"][current_size:] = launch_throttle_cap_list
            self.h5_file["control/launch_throttle_cap_active"][current_size:] = np.array(launch_throttle_cap_active_list, dtype=np.int8)
            self.h5_file["control/steering_pre_rate_limit"][current_size:] = steering_pre_rate_limit_list
            self.h5_file["control/steering_post_rate_limit"][current_size:] = steering_post_rate_limit_list
            self.h5_file["control/steering_post_jerk_limit"][current_size:] = steering_post_jerk_limit_list
            self.h5_file["control/steering_post_sign_flip"][current_size:] = steering_post_sign_flip_list
            self.h5_file["control/steering_post_hard_clip"][current_size:] = steering_post_hard_clip_list
            self.h5_file["control/steering_post_smoothing"][current_size:] = steering_post_smoothing_list
            self.h5_file["control/steering_rate_limited_active"][current_size:] = np.array(steering_rate_limited_active_list, dtype=np.int8)
            self.h5_file["control/steering_jerk_limited_active"][current_size:] = np.array(steering_jerk_limited_active_list, dtype=np.int8)
            self.h5_file["control/steering_hard_clip_active"][current_size:] = np.array(steering_hard_clip_active_list, dtype=np.int8)
            self.h5_file["control/steering_smoothing_active"][current_size:] = np.array(steering_smoothing_active_list, dtype=np.int8)
            self.h5_file["control/steering_rate_limited_delta"][current_size:] = steering_rate_limited_delta_list
            self.h5_file["control/steering_jerk_limited_delta"][current_size:] = steering_jerk_limited_delta_list
            self.h5_file["control/steering_hard_clip_delta"][current_size:] = steering_hard_clip_delta_list
            self.h5_file["control/steering_smoothing_delta"][current_size:] = steering_smoothing_delta_list
            self.h5_file["control/steering_rate_limit_base_from_error"][current_size:] = steering_rate_limit_base_from_error_list
            self.h5_file["control/steering_rate_limit_curve_scale"][current_size:] = steering_rate_limit_curve_scale_list
            self.h5_file["control/steering_rate_limit_curve_metric_abs"][current_size:] = steering_rate_limit_curve_metric_abs_list
            self.h5_file["control/steering_rate_limit_curve_metric_source"][current_size:] = np.array(
                steering_rate_limit_curve_metric_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=40),
            )
            self.h5_file["control/steering_rate_limit_curve_min"][current_size:] = steering_rate_limit_curve_min_list
            self.h5_file["control/steering_rate_limit_curve_max"][current_size:] = steering_rate_limit_curve_max_list
            self.h5_file["control/steering_rate_limit_scale_min"][current_size:] = steering_rate_limit_scale_min_list
            self.h5_file["control/steering_rate_limit_curve_regime_code"][current_size:] = steering_rate_limit_curve_regime_code_list
            self.h5_file["control/steering_rate_limit_after_curve"][current_size:] = steering_rate_limit_after_curve_list
            self.h5_file["control/steering_rate_limit_after_floor"][current_size:] = steering_rate_limit_after_floor_list
            self.h5_file["control/steering_rate_limit_effective"][current_size:] = steering_rate_limit_effective_list
            self.h5_file["control/steering_rate_limit_effective_raw"][current_size:] = (
                steering_rate_limit_effective_raw_list
            )
            self.h5_file["control/steering_rate_limit_effective_smoothed"][current_size:] = (
                steering_rate_limit_effective_smoothed_list
            )
            self.h5_file["control/steering_rate_limit_transition_active"][current_size:] = np.array(
                steering_rate_limit_transition_active_list, dtype=np.int8
            )
            self.h5_file["control/steering_rate_limit_requested_delta"][current_size:] = steering_rate_limit_requested_delta_list
            self.h5_file["control/steering_rate_limit_margin"][current_size:] = steering_rate_limit_margin_list
            self.h5_file["control/steering_rate_limit_unlock_delta_needed"][current_size:] = steering_rate_limit_unlock_delta_needed_list
            self.h5_file["control/curve_entry_assist_active"][current_size:] = np.array(
                curve_entry_assist_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_entry_assist_triggered"][current_size:] = np.array(
                curve_entry_assist_triggered_list, dtype=np.int8
            )
            self.h5_file["control/curve_entry_assist_rearm_frames_remaining"][current_size:] = np.array(
                curve_entry_assist_rearm_frames_remaining_list, dtype=np.int16
            )
            self.h5_file["control/dynamic_curve_authority_active"][current_size:] = np.array(
                dynamic_curve_authority_active_list, dtype=np.int8
            )
            self.h5_file["control/dynamic_curve_rate_request_delta"][current_size:] = (
                dynamic_curve_rate_request_delta_list
            )
            self.h5_file["control/dynamic_curve_rate_deficit"][current_size:] = (
                dynamic_curve_rate_deficit_list
            )
            self.h5_file["control/dynamic_curve_rate_boost"][current_size:] = (
                dynamic_curve_rate_boost_list
            )
            self.h5_file["control/dynamic_curve_jerk_boost_factor"][current_size:] = (
                dynamic_curve_jerk_boost_factor_list
            )
            self.h5_file["control/dynamic_curve_lateral_accel_est_g"][current_size:] = (
                dynamic_curve_lateral_accel_est_g_list
            )
            self.h5_file["control/dynamic_curve_lateral_jerk_est_gps"][current_size:] = (
                dynamic_curve_lateral_jerk_est_gps_list
            )
            self.h5_file["control/dynamic_curve_lateral_jerk_est_smoothed_gps"][current_size:] = (
                dynamic_curve_lateral_jerk_est_smoothed_gps_list
            )
            self.h5_file["control/dynamic_curve_speed_scale"][current_size:] = (
                dynamic_curve_speed_scale_list
            )
            self.h5_file["control/dynamic_curve_comfort_scale"][current_size:] = (
                dynamic_curve_comfort_scale_list
            )
            self.h5_file["control/dynamic_curve_comfort_accel_gate"][current_size:] = (
                dynamic_curve_comfort_accel_gate_list
            )
            self.h5_file["control/dynamic_curve_comfort_jerk_penalty"][current_size:] = (
                dynamic_curve_comfort_jerk_penalty_list
            )
            self.h5_file["control/dynamic_curve_rate_boost_cap_effective"][current_size:] = (
                dynamic_curve_rate_boost_cap_effective_list
            )
            self.h5_file["control/dynamic_curve_jerk_boost_cap_effective"][current_size:] = (
                dynamic_curve_jerk_boost_cap_effective_list
            )
            self.h5_file["control/dynamic_curve_hard_clip_boost"][current_size:] = (
                dynamic_curve_hard_clip_boost_list
            )
            self.h5_file["control/dynamic_curve_hard_clip_boost_cap_effective"][current_size:] = (
                dynamic_curve_hard_clip_boost_cap_effective_list
            )
            self.h5_file["control/dynamic_curve_hard_clip_limit_effective"][current_size:] = (
                dynamic_curve_hard_clip_limit_effective_list
            )
            self.h5_file["control/dynamic_curve_entry_governor_active"][current_size:] = np.array(
                dynamic_curve_entry_governor_active_list, dtype=np.int8
            )
            self.h5_file["control/dynamic_curve_entry_governor_scale"][current_size:] = (
                dynamic_curve_entry_governor_scale_list
            )
            self.h5_file["control/dynamic_curve_authority_deficit_streak"][current_size:] = np.array(
                dynamic_curve_authority_deficit_streak_list, dtype=np.int16
            )
            self.h5_file["control/turn_feasibility_active"][current_size:] = np.array(
                turn_feasibility_active_list, dtype=np.int8
            )
            self.h5_file["control/turn_feasibility_infeasible"][current_size:] = np.array(
                turn_feasibility_infeasible_list, dtype=np.int8
            )
            self.h5_file["control/turn_feasibility_curvature_abs"][current_size:] = (
                turn_feasibility_curvature_abs_list
            )
            self.h5_file["control/turn_feasibility_speed_mps"][current_size:] = (
                turn_feasibility_speed_mps_list
            )
            self.h5_file["control/turn_feasibility_required_lat_accel_g"][current_size:] = (
                turn_feasibility_required_lat_accel_g_list
            )
            self.h5_file["control/turn_feasibility_comfort_limit_g"][current_size:] = (
                turn_feasibility_comfort_limit_g_list
            )
            self.h5_file["control/turn_feasibility_peak_limit_g"][current_size:] = (
                turn_feasibility_peak_limit_g_list
            )
            self.h5_file["control/turn_feasibility_selected_limit_g"][current_size:] = (
                turn_feasibility_selected_limit_g_list
            )
            self.h5_file["control/turn_feasibility_guardband_g"][current_size:] = (
                turn_feasibility_guardband_g_list
            )
            self.h5_file["control/turn_feasibility_margin_g"][current_size:] = (
                turn_feasibility_margin_g_list
            )
            self.h5_file["control/turn_feasibility_speed_limit_mps"][current_size:] = (
                turn_feasibility_speed_limit_mps_list
            )
            self.h5_file["control/turn_feasibility_speed_delta_mps"][current_size:] = (
                turn_feasibility_speed_delta_mps_list
            )
            self.h5_file["control/turn_feasibility_use_peak_bound"][current_size:] = np.array(
                turn_feasibility_use_peak_bound_list, dtype=np.int8
            )
            self.h5_file["control/curve_unwind_active"][current_size:] = np.array(
                curve_unwind_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_unwind_frames_remaining"][current_size:] = np.array(
                curve_unwind_frames_remaining_list, dtype=np.int16
            )
            self.h5_file["control/curve_unwind_progress"][current_size:] = (
                curve_unwind_progress_list
            )
            self.h5_file["control/curve_unwind_rate_scale"][current_size:] = (
                curve_unwind_rate_scale_list
            )
            self.h5_file["control/curve_unwind_jerk_scale"][current_size:] = (
                curve_unwind_jerk_scale_list
            )
            self.h5_file["control/curve_unwind_integral_decay_applied"][current_size:] = (
                curve_unwind_integral_decay_applied_list
            )
            self.h5_file["control/curve_entry_schedule_active"][current_size:] = np.array(
                curve_entry_schedule_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_entry_schedule_triggered"][current_size:] = np.array(
                curve_entry_schedule_triggered_list, dtype=np.int8
            )
            self.h5_file["control/curve_entry_schedule_handoff_triggered"][current_size:] = np.array(
                curve_entry_schedule_handoff_triggered_list, dtype=np.int8
            )
            self.h5_file["control/curve_entry_schedule_frames_remaining"][current_size:] = np.array(
                curve_entry_schedule_frames_remaining_list, dtype=np.int16
            )
            self.h5_file["control/curve_commit_mode_active"][current_size:] = np.array(
                curve_commit_mode_active_list, dtype=np.int8
            )
            self.h5_file["control/curve_commit_mode_triggered"][current_size:] = np.array(
                curve_commit_mode_triggered_list, dtype=np.int8
            )
            self.h5_file["control/curve_commit_mode_handoff_triggered"][current_size:] = np.array(
                curve_commit_mode_handoff_triggered_list, dtype=np.int8
            )
            self.h5_file["control/curve_commit_mode_frames_remaining"][current_size:] = np.array(
                curve_commit_mode_frames_remaining_list, dtype=np.int16
            )
            self.h5_file["control/steering_jerk_limit_effective"][current_size:] = steering_jerk_limit_effective_list
            self.h5_file["control/steering_jerk_curve_scale"][current_size:] = steering_jerk_curve_scale_list
            self.h5_file["control/steering_jerk_limit_requested_rate_delta"][current_size:] = steering_jerk_limit_requested_rate_delta_list
            self.h5_file["control/steering_jerk_limit_allowed_rate_delta"][current_size:] = steering_jerk_limit_allowed_rate_delta_list
            self.h5_file["control/steering_jerk_limit_margin"][current_size:] = steering_jerk_limit_margin_list
            self.h5_file["control/steering_jerk_limit_unlock_rate_delta_needed"][current_size:] = steering_jerk_limit_unlock_rate_delta_needed_list
            self.h5_file["control/steering_authority_gap"][current_size:] = steering_authority_gap_list
            self.h5_file["control/steering_transfer_ratio"][current_size:] = steering_transfer_ratio_list
            self.h5_file["control/steering_first_limiter_stage_code"][current_size:] = steering_first_limiter_stage_code_list
            self.h5_file["control/pp_alpha"][current_size:] = pp_alpha_list
            self.h5_file["control/pp_lookahead_distance"][current_size:] = pp_lookahead_distance_list
            self.h5_file["control/pp_geometric_steering"][current_size:] = pp_geometric_steering_list
            self.h5_file["control/pp_feedback_steering"][current_size:] = pp_feedback_steering_list
            self.h5_file["control/pp_curve_local_floor_active"][current_size:] = (
                pp_curve_local_floor_active_list
            )
            self.h5_file["control/pp_curve_local_floor_m"][current_size:] = (
                pp_curve_local_floor_m_list
            )
            self.h5_file["control/pp_curve_local_lookahead_pre_floor"][current_size:] = (
                pp_curve_local_lookahead_pre_floor_list
            )
            self.h5_file["control/pp_curve_local_lookahead_post_floor"][current_size:] = (
                pp_curve_local_lookahead_post_floor_list
            )
            self.h5_file["control/pp_curve_local_shorten_slew_active"][current_size:] = (
                pp_curve_local_shorten_slew_active_list
            )
            self.h5_file["control/pp_curve_local_shorten_delta_m"][current_size:] = (
                pp_curve_local_shorten_delta_m_list
            )
            self.h5_file["control/pp_ref_jump_clamped"][current_size:] = pp_ref_jump_clamped_list
            self.h5_file["control/pp_stale_hold_active"][current_size:] = pp_stale_hold_active_list
            self.h5_file["control/pp_steering_jerk_limited"][current_size:] = pp_steering_jerk_limited_list
            self.h5_file["control/pp_profile_reversal_detected"][current_size:] = pp_profile_reversal_detected_list
            self.h5_file["control/pp_profile_reversal_urgency"][current_size:] = pp_profile_reversal_urgency_list
            self.h5_file["control/pp_profile_effective_taper"][current_size:] = pp_profile_effective_taper_list
            self.h5_file["control/pp_effective_steering_rate"][current_size:] = pp_effective_steering_rate_list
            self.h5_file["control/pp_pipeline_bypass_active"][current_size:] = pp_pipeline_bypass_active_list
            self.h5_file["control/pp_speed_norm_scale"][current_size:] = pp_speed_norm_scale_list
            self.h5_file["control/pp_map_ff_applied"][current_size:] = pp_map_ff_applied_list
            # Lateral-error recovery term
            self.h5_file["control/lateral_error_recovery_term_applied_rad"][current_size:] = (
                lateral_error_recovery_term_applied_rad_list
            )
            self.h5_file["control/lateral_error_recovery_smoothstep_weight"][current_size:] = (
                lateral_error_recovery_smoothstep_weight_list
            )
            self.h5_file["control/lateral_error_recovery_e_lat_source"][current_size:] = (
                lateral_error_recovery_e_lat_source_list
            )
            self.h5_file["control/lateral_error_recovery_shadow_mode"][current_size:] = (
                lateral_error_recovery_shadow_mode_list
            )
            self.h5_file["control/mpc_feasible"][current_size:] = mpc_feasible_list
            self.h5_file["control/mpc_solver_status"][current_size:] = np.array(mpc_solver_status_list, dtype=h5py.string_dtype(encoding='utf-8', length=32))
            self.h5_file["control/mpc_solve_time_ms"][current_size:] = mpc_solve_time_ms_list
            self.h5_file["control/mpc_e_lat"][current_size:] = mpc_e_lat_list
            self.h5_file["control/mpc_e_heading"][current_size:] = mpc_e_heading_list
            self.h5_file["control/mpc_heading_slip_steady_rad"][current_size:] = mpc_heading_slip_steady_rad_list
            self.h5_file["control/mpc_heading_slip_kappa_ref"][current_size:] = mpc_heading_slip_kappa_ref_list
            self.h5_file["control/mpc_heading_lead_term_rad"][current_size:] = mpc_heading_lead_term_rad_list
            self.h5_file["control/mpc_heading_lead_T_s"][current_size:] = mpc_heading_lead_T_s_list
            self.h5_file["control/mpc_heading_lead_kappa_bar"][current_size:] = mpc_heading_lead_kappa_bar_list
            self.h5_file["control/mpc_heading_slip_lp_rad"][current_size:] = mpc_heading_slip_lp_rad_list
            self.h5_file["control/mpc_heading_state_rad"][current_size:] = mpc_heading_state_rad_list
            self.h5_file["control/mpc_kappa_ref"][current_size:] = mpc_kappa_ref_list
            self.h5_file["control/mpc_kappa_bias_correction"][current_size:] = (
                mpc_kappa_bias_correction_list
            )
            self.h5_file["control/mpc_kappa_bias_ema"][current_size:] = mpc_kappa_bias_ema_list
            self.h5_file["control/mpc_leff_value"][current_size:] = mpc_leff_value_list
            self.h5_file["control/mpc_leff_theta"][current_size:] = mpc_leff_theta_list
            self.h5_file["control/mpc_leff_P"][current_size:] = mpc_leff_P_list
            self.h5_file["control/mpc_leff_innovation"][current_size:] = mpc_leff_innovation_list
            self.h5_file["control/mpc_leff_update_count"][current_size:] = mpc_leff_update_count_list
            self.h5_file["control/mpc_tire_cf"][current_size:] = mpc_tire_cf_list
            self.h5_file["control/mpc_tire_cr"][current_size:] = mpc_tire_cr_list
            self.h5_file["control/mpc_tire_ekf_innovation"][current_size:] = mpc_tire_ekf_innovation_list
            self.h5_file["control/mpc_tire_ekf_P_trace"][current_size:] = mpc_tire_ekf_P_trace_list
            self.h5_file["control/mpc_tire_slip_angle_front"][current_size:] = mpc_tire_slip_angle_front_list
            self.h5_file["control/mpc_tire_slip_angle_rear"][current_size:] = mpc_tire_slip_angle_rear_list
            self.h5_file["control/mpc_tire_understeer_gradient"][current_size:] = mpc_tire_understeer_gradient_list
            self.h5_file["control/mpc_dynamic_model_active"][current_size:] = np.array(mpc_dynamic_model_active_list, dtype=np.int8)
            self.h5_file["control/mpc_tire_ekf_update_count"][current_size:] = mpc_tire_ekf_update_count_list
            self.h5_file["control/mpc_v_y_estimate"][current_size:] = mpc_v_y_estimate_list
            self.h5_file["control/mpc_yaw_rate_estimate"][current_size:] = mpc_yaw_rate_estimate_list
            self.h5_file["control/mpc_yaw_rate_measurement"][current_size:] = mpc_yaw_rate_measurement_list
            self.h5_file["control/mpc_imu_yaw_rate_raw"][current_size:] = mpc_imu_yaw_rate_raw_list
            self.h5_file["control/mpc_unity_geometry_lf"][current_size:] = mpc_unity_geometry_lf_list
            self.h5_file["control/mpc_unity_geometry_lr"][current_size:] = mpc_unity_geometry_lr_list
            self.h5_file["control/mpc_unity_geometry_mass"][current_size:] = mpc_unity_geometry_mass_list
            self.h5_file["control/mpc_unity_geometry_iz"][current_size:] = mpc_unity_geometry_iz_list
            self.h5_file["control/mpc_unity_geometry_active"][current_size:] = mpc_unity_geometry_active_list
            self.h5_file["control/mpc_kappa_bias_guard_active"][current_size:] = (
                mpc_kappa_bias_guard_active_list
            )
            self.h5_file["control/mpc_kappa_bias_guard_limit"][current_size:] = (
                mpc_kappa_bias_guard_limit_list
            )
            self.h5_file["control/mpc_kappa_active_curve_preserve_ratio"][current_size:] = (
                mpc_kappa_active_curve_preserve_ratio_list
            )
            self.h5_file["control/mpc_kappa_active_curve_preserve_active"][current_size:] = (
                mpc_kappa_active_curve_preserve_active_list
            )
            self.h5_file["control/mpc_kappa_active_curve_preserve_weight"][current_size:] = (
                mpc_kappa_active_curve_preserve_weight_list
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_active"][current_size:] = (
                mpc_kappa_active_mild_curve_authority_active_list
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_weight"][current_size:] = (
                mpc_kappa_active_mild_curve_authority_weight_list
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_ratio"][current_size:] = (
                mpc_kappa_active_mild_curve_authority_ratio_list
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_reason"][current_size:] = np.array(
                mpc_kappa_active_mild_curve_authority_reason_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_speed_weight"][current_size:] = (
                mpc_kappa_active_mild_curve_authority_speed_weight_list
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_curvature_weight"][current_size:] = (
                mpc_kappa_active_mild_curve_authority_curvature_weight_list
            )
            self.h5_file["control/mpc_kappa_active_mild_curve_authority_gate_weight"][current_size:] = (
                mpc_kappa_active_mild_curve_authority_gate_weight_list
            )
            self.h5_file["control/mpc_fallback_active"][current_size:] = mpc_fallback_active_list
            self.h5_file["control/mpc_consecutive_failures"][current_size:] = mpc_consecutive_failures_list
            self.h5_file["control/mpc_gt_cross_track_m"][current_size:] = mpc_gt_cross_track_m_list
            self.h5_file["control/mpc_gt_cross_track_at_car_m"][current_size:] = (
                mpc_gt_cross_track_at_car_m_list
            )
            self.h5_file["control/mpc_gt_cross_track_road_frame_at_car_m"][current_size:] = (
                mpc_gt_cross_track_road_frame_at_car_m_list
            )
            self.h5_file["control/mpc_gt_cross_track_vehicle_frame_at_car_m"][current_size:] = (
                mpc_gt_cross_track_vehicle_frame_at_car_m_list
            )
            self.h5_file["control/mpc_gt_cross_track_lookahead_m"][current_size:] = (
                mpc_gt_cross_track_lookahead_m_list
            )
            self.h5_file["control/mpc_gt_cross_track_source_code"][current_size:] = np.array(
                mpc_gt_cross_track_source_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/mpc_gt_cross_track_control_source_code"][current_size:] = np.array(
                mpc_gt_cross_track_control_source_code_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/mpc_e_lat_reference_source"][current_size:] = np.array(
                mpc_e_lat_reference_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/mpc_e_lat_reference_divergence_m"][current_size:] = (
                mpc_e_lat_reference_divergence_m_list
            )
            self.h5_file["control/mpc_e_lat_frenet_linearized_m"][current_size:] = (
                mpc_e_lat_frenet_linearized_m_list
            )
            self.h5_file["control/mpc_e_lat_shadow_delta_m"][current_size:] = (
                mpc_e_lat_shadow_delta_m_list
            )
            self.h5_file["control/mpc_e_lat_frenet_shadow_mode"][current_size:] = (
                mpc_e_lat_frenet_shadow_mode_list
            )
            self.h5_file["control/reference_accel_mps2"][current_size:] = (
                reference_accel_mps2_list
            )
            self.h5_file["control/reference_accel_source"][current_size:] = np.array(
                reference_accel_source_list,
                dtype=h5py.string_dtype(encoding='utf-8', length=32),
            )
            self.h5_file["control/acc_idm_accel_shadow_mps2"][current_size:] = (
                acc_idm_accel_shadow_mps2_list
            )
            self.h5_file["control/mpc_gt_heading_error_rad"][current_size:] = mpc_gt_heading_error_rad_list
            self.h5_file["control/mpc_using_ground_truth"][current_size:] = mpc_using_ground_truth_list
            self.h5_file["control/mpc_state_feedback_active"][current_size:] = mpc_state_feedback_active_list
            self.h5_file["control/lane_feedback_json"][current_size:] = lane_feedback_json_list
            self.h5_file["control/route_intent_json"][current_size:] = route_intent_json_list
            self.h5_file["control/mpc_kappa_preview_used"][current_size:] = mpc_kappa_preview_used_list
            self.h5_file["control/mpc_kappa_preview_range"][current_size:] = mpc_kappa_preview_range_list
            self.h5_file["control/regime"][current_size:] = regime_list
            self.h5_file["control/regime_blend_weight"][current_size:] = regime_blend_weight_list
            self.h5_file["control/regime_lateral_accel_mps2"][current_size:] = regime_lateral_accel_mps2_list
            self.h5_file["control/regime_lateral_accel_threshold_mps2"][current_size:] = regime_lateral_accel_threshold_mps2_list
            self.h5_file["control/stanley_active"][current_size:] = stanley_active_list
            self.h5_file["control/stanley_heading_term"][current_size:] = stanley_heading_term_list
            self.h5_file["control/stanley_max_steer_rad_used"][current_size:] = stanley_max_steer_rad_used_list
            self.h5_file["control/stanley_crosstrack_term"][current_size:] = stanley_crosstrack_term_list
            self.h5_file["control/mpc_recovery_mode_suppressed"][current_size:] = mpc_recovery_mode_suppressed_list
            self.h5_file["control/mpc_last_steering_pre_modify"][current_size:] = mpc_last_steering_pre_modify_list
            self.h5_file["control/mpc_last_steering_actual"][current_size:] = mpc_last_steering_actual_list
            self.h5_file["control/mpc_rate_limiter_active"][current_size:] = mpc_rate_limiter_active_list
            self.h5_file["control/mpc_smith_raw_e_lat"][current_size:] = mpc_smith_raw_e_lat_list
            self.h5_file["control/mpc_smith_e_lat_predicted"][current_size:] = mpc_smith_e_lat_predicted_list
            self.h5_file["control/mpc_smith_e_heading_predicted"][current_size:] = mpc_smith_e_heading_predicted_list
            self.h5_file["control/mpc_delay_frames_used"][current_size:] = mpc_delay_frames_used_list
            self.h5_file["control/mpc_r_steer_rate_effective"][current_size:] = np.array(mpc_r_steer_rate_effective_list, dtype=np.float32)
            self.h5_file["control/mpc_actuator_model_active"][current_size:] = np.array(mpc_actuator_model_active_list, dtype=np.bool_)
            self.h5_file["control/mpc_q_lat_effective"][current_size:] = np.array(mpc_q_lat_effective_list, dtype=np.float32)
            self.h5_file["control/mpc_preview_ld_m"][current_size:] = np.array(mpc_preview_ld_m_list, dtype=np.float32)
            self.h5_file["control/target_lane_index"][current_size:] = np.array(target_lane_index_list, dtype=np.int8)
            self.h5_file["control/lane_change_target_lane_index"][current_size:] = np.array(lane_change_target_lane_index_list, dtype=np.int8)
            self.h5_file["control/lane_reference_source"][current_size:] = np.array(lane_reference_source_list, dtype=h5py.string_dtype(encoding='utf-8', length=64))
            self.h5_file["control/regime_blend_partner_cmd"][current_size:] = regime_blend_partner_cmd_list
            self.h5_file["control/regime_blend_partner_source"][current_size:] = np.array(regime_blend_partner_source_list, dtype=h5py.string_dtype(encoding='utf-8', length=16))
            self.h5_file["control/regime_blend_incoming_cmd"][current_size:] = regime_blend_incoming_cmd_list
            self.h5_file["control/lane_reference_cross_track_m"][current_size:] = np.array(lane_reference_cross_track_list, dtype=np.float32)
            self.h5_file["control/lane_change_state"][current_size:] = np.array(lane_change_state_list, dtype=h5py.string_dtype(encoding='utf-8', length=16))
            self.h5_file["control/lane_change_reason"][current_size:] = np.array(lane_change_reason_list, dtype=h5py.string_dtype(encoding='utf-8', length=32))
            self.h5_file["control/lane_change_incentive_mps2"][current_size:] = np.array(lane_change_incentive_mps2_list, dtype=np.float32)
            self.h5_file["control/lane_change_safety_margin_mps2"][current_size:] = np.array(lane_change_safety_margin_mps2_list, dtype=np.float32)
            self.h5_file["control/lane_change_progress"][current_size:] = np.array(lane_change_progress_list, dtype=np.float32)
            self.h5_file["control/lane_change_duration_s"][current_size:] = np.array(lane_change_duration_s_list, dtype=np.float32)
            self.h5_file["control/lane_change_length_m"][current_size:] = np.array(lane_change_length_m_list, dtype=np.float32)
            self.h5_file["control/lane_change_abort_clearance_m"][current_size:] = np.array(lane_change_abort_clearance_m_list, dtype=np.float32)
            self.h5_file["control/lane_change_in_lane_predicted_s"][current_size:] = np.array(lane_change_in_lane_predicted_s_list, dtype=np.float32)
            self.h5_file["control/lane_change_abort_turnaround_m"][current_size:] = np.array(lane_change_abort_turnaround_m_list, dtype=np.float32)
            self.h5_file["control/lane_change_station_m"][current_size:] = np.array(lane_change_station_m_list, dtype=np.float32)
            self.h5_file["control/lane_reference_offset_m"][current_size:] = np.array(lane_reference_offset_m_list, dtype=np.float32)
            self.h5_file["control/lane_change_curvature_ref"][current_size:] = np.array(lane_change_curvature_ref_list, dtype=np.float32)
            self.h5_file["control/interframe_steering_sent"][current_size:] = np.array(interframe_steering_sent_list, dtype=np.float32)
            self.h5_file["control/mpc_steering_normalized"][current_size:] = np.array(mpc_steering_normalized_list, dtype=np.float32)
            self.h5_file["control/mpc_command_scale"][current_size:] = np.array(mpc_command_scale_list, dtype=np.float32)
            self.h5_file["control/grade_compensation_active"][current_size:] = np.array(grade_compensation_active_list, dtype=np.float32)
            self.h5_file["control/effective_max_accel"][current_size:] = np.array(effective_max_accel_list, dtype=np.float32)
            self.h5_file["control/diag_silent_elat_dropout_active"][current_size:] = np.array(
                diag_silent_elat_dropout_active_list, dtype=np.int8
            )
            self.h5_file["control/mpc_elat_ramp_active"][current_size:] = np.array(
                mpc_elat_ramp_active_list, dtype=np.int8
            )
            self.h5_file["control/nmpc_used"][current_size:] = np.array(nmpc_used_list, dtype=np.float32)
            self.h5_file["control/nmpc_feasible"][current_size:] = np.array(nmpc_feasible_list, dtype=np.int8)
            self.h5_file["control/nmpc_solve_time_ms"][current_size:] = np.array(nmpc_solve_time_ms_list, dtype=np.float32)
            self.h5_file["control/nmpc_cost"][current_size:] = np.array(nmpc_cost_list, dtype=np.float32)
            self.h5_file["control/nmpc_iterations"][current_size:] = np.array(nmpc_iterations_list, dtype=np.int16)
            self.h5_file["control/nmpc_fallback_active"][current_size:] = np.array(nmpc_fallback_active_list, dtype=np.int8)
            self.h5_file["control/nmpc_consecutive_failures"][current_size:] = np.array(nmpc_consecutive_failures_list, dtype=np.int16)
            self.h5_file["control/interframe_active"][current_size:] = np.array(interframe_active_list, dtype=np.float32)
            self.h5_file["control/interframe_updates_this_cycle"][current_size:] = np.array(interframe_updates_this_cycle_list, dtype=np.int16)
            self.h5_file["control/interframe_total_count"][current_size:] = np.array(interframe_total_count_list, dtype=np.int32)
            self.h5_file["control/interframe_last_e_lat"][current_size:] = np.array(interframe_last_e_lat_list, dtype=np.float32)
            self.h5_file["control/interframe_last_e_heading"][current_size:] = np.array(interframe_last_e_heading_list, dtype=np.float32)
            self.h5_file["control/interframe_dt_actual"][current_size:] = np.array(interframe_dt_actual_list, dtype=np.float32)

    def _write_perception_outputs(self, frames: List[RecordingFrame]):
        """Write perception outputs to HDF5."""
        timestamps = []
        confidences = []
        detection_methods = []
        num_lanes = []
        num_lines_detected_list = []
        left_lane_line_x = []
        right_lane_line_x = []
        lane_coefficients_list = []
        # NEW: Stale data tracking
        using_stale_data_list = []
        stale_reason_list = []
        reject_reason_list = []
        left_jump_magnitude_list = []
        right_jump_magnitude_list = []
        jump_threshold_list = []
        # NEW: Diagnostic fields for perception instability
        actual_detected_left_lane_x_list = []
        actual_detected_right_lane_x_list = []
        instability_width_change_list = []
        instability_center_shift_list = []
        # NEW: Perception health tracking
        consecutive_bad_frames_list = []
        health_score_list = []
        health_status_list = []
        bad_events_list = []
        bad_events_recent_list = []
        clamp_events_list = []
        timestamp_frozen_list = []
        blind_active_list = []
        consecutive_no_detection_frames_list = []
        # NEW: Points used for polynomial fitting
        fit_points_left_list = []
        fit_points_right_list = []
        segmentation_mask_png_list = []
        
        for frame in frames:
            po = frame.perception_output
            timestamps.append(po.timestamp)
            confidences.append(po.confidence if po.confidence is not None else 0.0)
            detection_methods.append(po.detection_method if po.detection_method else "unknown")
            num_lanes.append(po.num_lanes_detected if po.num_lanes_detected is not None else 0)
            _nl = getattr(po, 'num_lines_detected', None); num_lines_detected_list.append(int(_nl) if _nl is not None else -1)
            left_lane_line_x.append(po.left_lane_line_x if po.left_lane_line_x is not None else (po.left_lane_x if hasattr(po, 'left_lane_x') and po.left_lane_x is not None else 0.0))  # Backward compatibility
            right_lane_line_x.append(po.right_lane_line_x if po.right_lane_line_x is not None else (po.right_lane_x if hasattr(po, 'right_lane_x') and po.right_lane_x is not None else 0.0))  # Backward compatibility
            # NEW: Stale data tracking
            using_stale_data_list.append(po.using_stale_data if hasattr(po, 'using_stale_data') else False)
            stale_reason_list.append(po.stale_data_reason if hasattr(po, 'stale_data_reason') and po.stale_data_reason else "")
            reject_reason_list.append(
                po.reject_reason if hasattr(po, 'reject_reason') and po.reject_reason else ""
            )
            left_jump_magnitude_list.append(po.left_jump_magnitude if hasattr(po, 'left_jump_magnitude') and po.left_jump_magnitude is not None else 0.0)
            right_jump_magnitude_list.append(po.right_jump_magnitude if hasattr(po, 'right_jump_magnitude') and po.right_jump_magnitude is not None else 0.0)
            jump_threshold_list.append(po.jump_threshold if hasattr(po, 'jump_threshold') and po.jump_threshold is not None else 0.0)
            # NEW: Diagnostic fields for perception instability
            actual_detected_left_lane_x_list.append(po.actual_detected_left_lane_x if hasattr(po, 'actual_detected_left_lane_x') and po.actual_detected_left_lane_x is not None else 0.0)
            actual_detected_right_lane_x_list.append(po.actual_detected_right_lane_x if hasattr(po, 'actual_detected_right_lane_x') and po.actual_detected_right_lane_x is not None else 0.0)
            instability_width_change_list.append(po.instability_width_change if hasattr(po, 'instability_width_change') and po.instability_width_change is not None else 0.0)
            instability_center_shift_list.append(po.instability_center_shift if hasattr(po, 'instability_center_shift') and po.instability_center_shift is not None else 0.0)
            # NEW: Perception health tracking
            consecutive_bad_frames_list.append(po.consecutive_bad_detection_frames if hasattr(po, 'consecutive_bad_detection_frames') else 0)
            health_score_list.append(po.perception_health_score if hasattr(po, 'perception_health_score') else 1.0)
            health_status_list.append(po.perception_health_status if hasattr(po, 'perception_health_status') else "healthy")
            bad_events_list.append(
                ",".join(po.perception_bad_events)
                if hasattr(po, 'perception_bad_events') and po.perception_bad_events
                else ""
            )
            bad_events_recent_list.append(
                ",".join(po.perception_bad_events_recent)
                if hasattr(po, 'perception_bad_events_recent') and po.perception_bad_events_recent
                else ""
            )
            clamp_events_list.append(
                ",".join(po.perception_clamp_events)
                if hasattr(po, 'perception_clamp_events') and po.perception_clamp_events
                else ""
            )
            timestamp_frozen_list.append(
                bool(getattr(po, 'perception_timestamp_frozen', False))
            )
            blind_active_list.append(
                int(getattr(po, 'perception_blind', False))
            )
            consecutive_no_detection_frames_list.append(
                getattr(po, 'consecutive_no_detection_frames', 0)
            )
            # NEW: Points used for polynomial fitting
            # Store as JSON strings since HDF5 doesn't handle variable-length arrays well
            fit_points_left_json = ""
            fit_points_right_json = ""
            if hasattr(po, 'fit_points_left') and po.fit_points_left is not None:
                try:
                    import json
                    fit_points_left_value = (
                        po.fit_points_left.tolist()
                        if hasattr(po.fit_points_left, 'tolist')
                        else po.fit_points_left
                    )
                    fit_points_left_json = json.dumps(fit_points_left_value)
                except Exception:
                    pass
            if hasattr(po, 'fit_points_right') and po.fit_points_right is not None:
                try:
                    import json
                    fit_points_right_value = (
                        po.fit_points_right.tolist()
                        if hasattr(po.fit_points_right, 'tolist')
                        else po.fit_points_right
                    )
                    fit_points_right_json = json.dumps(fit_points_right_value)
                except Exception:
                    pass
            fit_points_left_list.append(fit_points_left_json)
            fit_points_right_list.append(fit_points_right_json)
            if hasattr(po, 'segmentation_mask_png') and po.segmentation_mask_png is not None:
                segmentation_mask_png_list.append(
                    np.frombuffer(po.segmentation_mask_png, dtype=np.uint8)
                )
            else:
                segmentation_mask_png_list.append(np.array([], dtype=np.uint8))
            
            # Store lane coefficients (flattened array of all coefficients)
            # Format: [coeff0_lane0, coeff1_lane0, coeff2_lane0, coeff0_lane1, ...]
            if po.lane_line_coefficients is not None and len(po.lane_line_coefficients) > 0:
                # Flatten all coefficients into a single array
                coeffs_flat = np.concatenate([c.flatten() for c in po.lane_line_coefficients if c is not None])
                lane_coefficients_list.append(coeffs_flat.astype(np.float32))
            else:
                # Use empty array with proper dtype for variable-length dataset
                lane_coefficients_list.append(np.array([], dtype=np.float32))
        
        if timestamps:
            current_size = self.h5_file["perception/timestamps"].shape[0]
            new_size = current_size + len(timestamps)
            
            # Resize all perception datasets
            self.h5_file["perception/timestamps"].resize((new_size,))
            self.h5_file["perception/confidence"].resize((new_size,))
            self.h5_file["perception/detection_method"].resize((new_size,))
            self.h5_file["perception/num_lanes_detected"].resize((new_size,))
            self.h5_file["perception/num_lines_detected"].resize((new_size,))
            self.h5_file["perception/left_lane_line_x"].resize((new_size,))
            self.h5_file["perception/right_lane_line_x"].resize((new_size,))
            # NEW: Resize stale data datasets
            self.h5_file["perception/using_stale_data"].resize((new_size,))
            self.h5_file["perception/stale_reason"].resize((new_size,))
            self.h5_file["perception/reject_reason"].resize((new_size,))
            self.h5_file["perception/left_jump_magnitude"].resize((new_size,))
            self.h5_file["perception/right_jump_magnitude"].resize((new_size,))
            self.h5_file["perception/jump_threshold"].resize((new_size,))
            # NEW: Resize health monitoring datasets
            self.h5_file["perception/consecutive_bad_detection_frames"].resize((new_size,))
            self.h5_file["perception/perception_health_score"].resize((new_size,))
            self.h5_file["perception/perception_health_status"].resize((new_size,))
            self.h5_file["perception/perception_bad_events"].resize((new_size,))
            self.h5_file["perception/perception_bad_events_recent"].resize((new_size,))
            self.h5_file["perception/perception_clamp_events"].resize((new_size,))
            self.h5_file["perception/perception_timestamp_frozen"].resize((new_size,))
            self.h5_file["perception/blind_active"].resize((new_size,))
            self.h5_file["perception/consecutive_no_detection_frames"].resize((new_size,))
            # NEW: Resize instability diagnostic datasets
            self.h5_file["perception/actual_detected_left_lane_x"].resize((new_size,))
            self.h5_file["perception/actual_detected_right_lane_x"].resize((new_size,))
            self.h5_file["perception/instability_width_change"].resize((new_size,))
            self.h5_file["perception/instability_center_shift"].resize((new_size,))
            # NEW: Resize fit_points datasets
            self.h5_file["perception/fit_points_left"].resize((new_size,))
            self.h5_file["perception/fit_points_right"].resize((new_size,))
            # Write data
            self.h5_file["perception/timestamps"][current_size:] = timestamps
            self.h5_file["perception/confidence"][current_size:] = confidences
            # Convert string list to numpy array for string dtype
            detection_methods_array = np.array(detection_methods, dtype=h5py.string_dtype(encoding='utf-8'))
            self.h5_file["perception/detection_method"][current_size:] = detection_methods_array
            self.h5_file["perception/num_lanes_detected"][current_size:] = num_lanes
            self.h5_file["perception/num_lines_detected"][current_size:] = np.array(num_lines_detected_list, dtype=np.int32)
            self.h5_file["perception/left_lane_line_x"][current_size:] = left_lane_line_x
            self.h5_file["perception/right_lane_line_x"][current_size:] = right_lane_line_x
            # NEW: Write stale data
            self.h5_file["perception/using_stale_data"][current_size:] = using_stale_data_list
            stale_reason_array = np.array(stale_reason_list, dtype=h5py.string_dtype(encoding='utf-8', length=50))
            self.h5_file["perception/stale_reason"][current_size:] = stale_reason_array
            reject_reason_array = np.array(
                reject_reason_list, dtype=h5py.string_dtype(encoding='utf-8', length=100)
            )
            self.h5_file["perception/reject_reason"][current_size:] = reject_reason_array
            self.h5_file["perception/left_jump_magnitude"][current_size:] = left_jump_magnitude_list
            self.h5_file["perception/right_jump_magnitude"][current_size:] = right_jump_magnitude_list
            self.h5_file["perception/jump_threshold"][current_size:] = jump_threshold_list
            # NEW: Write instability diagnostic data
            self.h5_file["perception/actual_detected_left_lane_x"][current_size:] = actual_detected_left_lane_x_list
            self.h5_file["perception/actual_detected_right_lane_x"][current_size:] = actual_detected_right_lane_x_list
            self.h5_file["perception/instability_width_change"][current_size:] = instability_width_change_list
            self.h5_file["perception/instability_center_shift"][current_size:] = instability_center_shift_list
            # NEW: Write health monitoring data
            self.h5_file["perception/consecutive_bad_detection_frames"][current_size:] = consecutive_bad_frames_list
            self.h5_file["perception/perception_health_score"][current_size:] = health_score_list
            health_status_array = np.array(health_status_list, dtype=h5py.string_dtype(encoding='utf-8', length=20))
            self.h5_file["perception/perception_health_status"][current_size:] = health_status_array
            bad_events_array = np.array(bad_events_list, dtype=h5py.string_dtype(encoding='utf-8', length=100))
            self.h5_file["perception/perception_bad_events"][current_size:] = bad_events_array
            bad_events_recent_array = np.array(
                bad_events_recent_list, dtype=h5py.string_dtype(encoding='utf-8', length=100)
            )
            self.h5_file["perception/perception_bad_events_recent"][current_size:] = bad_events_recent_array
            clamp_events_array = np.array(
                clamp_events_list, dtype=h5py.string_dtype(encoding='utf-8', length=100)
            )
            self.h5_file["perception/perception_clamp_events"][current_size:] = clamp_events_array
            self.h5_file["perception/perception_timestamp_frozen"][current_size:] = np.array(
                timestamp_frozen_list, dtype=np.bool_
            )
            self.h5_file["perception/blind_active"][current_size:] = np.array(
                blind_active_list, dtype=np.int8
            )
            self.h5_file["perception/consecutive_no_detection_frames"][current_size:] = np.array(
                consecutive_no_detection_frames_list, dtype=np.int32
            )
            # NEW: Write fit_points (as JSON strings)
            fit_points_left_array = np.array(fit_points_left_list, dtype=h5py.string_dtype(encoding='utf-8', length=10000))
            fit_points_right_array = np.array(fit_points_right_list, dtype=h5py.string_dtype(encoding='utf-8', length=10000))
            self.h5_file["perception/fit_points_left"][current_size:] = fit_points_left_array
            self.h5_file["perception/fit_points_right"][current_size:] = fit_points_right_array
            self.h5_file["perception/segmentation_mask_png"].resize((new_size,))
            for i, mask_arr in enumerate(segmentation_mask_png_list):
                idx = current_size + i
                self.h5_file["perception/segmentation_mask_png"][idx] = mask_arr
            
            # Write variable-length arrays (handle empty arrays properly)
            # CRITICAL: Always resize and write if we have data, even if some arrays are empty
            # vlen dtype can handle empty arrays, but we must resize the dataset first
            if lane_coefficients_list:
                # Resize dataset to accommodate all arrays (including empty ones)
                self.h5_file["perception/lane_line_coefficients"].resize((new_size,))
                try:
                    # Write each array individually (vlen dtype handles variable-length arrays, including empty ones)
                    for i, coeffs in enumerate(lane_coefficients_list):
                        idx = current_size + i
                        # Ensure it's a numpy array
                        if isinstance(coeffs, np.ndarray):
                            # vlen dtype can handle empty arrays - just write them directly
                            self.h5_file["perception/lane_line_coefficients"][idx] = coeffs
                        else:
                            coeffs_array = np.array(coeffs, dtype=np.float32)
                            self.h5_file["perception/lane_line_coefficients"][idx] = coeffs_array
                except Exception as e:
                    # If writing fails, log warning but continue (non-critical)
                    logger.warning(f"Failed to write lane_line_coefficients (non-critical): {e}. "
                                 f"Attempted to write {len(lane_coefficients_list)} arrays. "
                                 f"Error type: {type(e).__name__}")
                    # Skip writing coefficients if it fails (non-critical data)
    
    def _write_trajectory_outputs(self, frames: List[RecordingFrame]):
        """Write trajectory outputs to HDF5."""
        # Write timestamps
        timestamps = []
        for frame in frames:
            if frame.trajectory_output:
                timestamps.append(frame.trajectory_output.timestamp)
        
        if timestamps:
            current_size = self.h5_file["trajectory/timestamps"].shape[0]
            new_size = current_size + len(timestamps)
            self.h5_file["trajectory/timestamps"].resize((new_size,))
            self.h5_file["trajectory/timestamps"][current_size:] = timestamps
        
        # Write reference points (smoothed and raw)
        ref_points = []
        ref_points_raw = []
        ref_curvatures = []
        ref_curvature_previews = []
        ref_methods = []
        perception_centers = []  # NEW: Track perception center
        diag_available = []
        diag_generated_by_fallback = []
        diag_points_generated = []
        diag_x_clip_count = []
        diag_pre_y0 = []
        diag_pre_y1 = []
        diag_pre_y2 = []
        diag_post_y0 = []
        diag_post_y1 = []
        diag_post_y2 = []
        diag_used_provided_distance0 = []
        diag_used_provided_distance1 = []
        diag_used_provided_distance2 = []
        diag_post_minus_pre_y0 = []
        diag_post_minus_pre_y1 = []
        diag_post_minus_pre_y2 = []
        diag_preclip_x0 = []
        diag_preclip_x1 = []
        diag_preclip_x2 = []
        diag_preclip_x_abs_max = []
        diag_preclip_x_abs_p95 = []
        diag_preclip_mean_12_20m_lane_source_x = []
        diag_preclip_mean_12_20m_distance_scale_delta_x = []
        diag_preclip_mean_12_20m_camera_offset_delta_x = []
        diag_preclip_abs_mean_12_20m_lane_source_x = []
        diag_preclip_abs_mean_12_20m_distance_scale_delta_x = []
        diag_preclip_abs_mean_12_20m_camera_offset_delta_x = []
        diag_heading_zero_gate_active = []
        diag_heading_from_history = []
        diag_curvature_aware_alpha_reduction = []
        diag_curvature_rate_limit_scale = []
        diag_small_heading_gate_active = []
        diag_multi_lookahead_active = []
        diag_smoothing_jump_reject = []
        diag_ref_x_rate_limit_active = []
        diag_raw_ref_x = []
        diag_smoothed_ref_x = []
        diag_ref_x_suppression_abs = []
        diag_raw_ref_heading = []
        diag_smoothed_ref_heading = []
        diag_heading_suppression_abs = []
        diag_smoothing_alpha = []
        diag_smoothing_alpha_x = []
        diag_multi_lookahead_heading_base = []
        diag_multi_lookahead_heading_far = []
        diag_multi_lookahead_heading_blended = []
        diag_multi_lookahead_blend_alpha = []
        diag_dynamic_effective_horizon_m = []
        diag_dynamic_effective_horizon_base_m = []
        diag_dynamic_effective_horizon_min_m = []
        diag_dynamic_effective_horizon_max_m = []
        diag_dynamic_effective_horizon_speed_scale = []
        diag_dynamic_effective_horizon_curvature_scale = []
        diag_dynamic_effective_horizon_confidence_scale = []
        diag_dynamic_effective_horizon_final_scale = []
        diag_dynamic_effective_horizon_speed_mps = []
        diag_dynamic_effective_horizon_curvature_abs = []
        diag_dynamic_effective_horizon_confidence_used = []
        diag_dynamic_effective_horizon_limiter_code = []
        diag_dynamic_effective_horizon_applied = []
        diag_preclip_abs_mean_0_8m = []
        diag_preclip_abs_mean_8_12m = []
        diag_preclip_abs_mean_12_20m = []
        diag_postclip_x0 = []
        diag_postclip_x1 = []
        diag_postclip_x2 = []
        diag_postclip_abs_mean_0_8m = []
        diag_postclip_abs_mean_8_12m = []
        diag_postclip_abs_mean_12_20m = []
        diag_postclip_near_clip_frac_12_20m = []
        diag_first_segment_y0_gt_y1_pre = []
        diag_first_segment_y0_gt_y1_post = []
        diag_inversion_introduced_after_conversion = []
        diag_far_band_contribution_limited_active = []
        diag_far_band_contribution_limit_start_m = []
        diag_far_band_contribution_limit_gain = []
        diag_far_band_contribution_scale_mean_12_20m = []
        diag_far_band_contribution_limited_frac_12_20m = []
        diag_speed_horizon_guardrail_active = []
        diag_speed_horizon_guardrail_margin_m = []
        diag_speed_horizon_guardrail_horizon_m = []
        diag_speed_horizon_guardrail_time_headway_s = []
        diag_speed_horizon_guardrail_margin_buffer_m = []
        diag_speed_horizon_guardrail_allowed_speed_mps = []
        diag_speed_horizon_guardrail_target_speed_before_mps = []
        diag_speed_horizon_guardrail_target_speed_after_mps = []
        for frame in frames:
            if frame.trajectory_output and frame.trajectory_output.reference_point:
                rp = frame.trajectory_output.reference_point
                ref_points.append([
                    rp.get('x', 0.0),
                    rp.get('y', 0.0),
                    rp.get('heading', 0.0),
                    rp.get('velocity', 0.0)
                ])
                ref_curvatures.append(
                    float(frame.trajectory_output.curvature if frame.trajectory_output.curvature is not None else rp.get('curvature', 0.0))
                )
                ref_curvature_previews.append(
                    float(rp.get('curvature_preview', 0.0))
                )
                
                # Raw (before smoothing) values
                ref_points_raw.append([
                    rp.get('raw_x', rp.get('x', 0.0)),
                    rp.get('raw_y', rp.get('y', 0.0)),
                    rp.get('raw_heading', rp.get('heading', 0.0))
                ])
                # NEW: Extract method and perception center
                method = frame.trajectory_output.reference_point_method
                if method is None:
                    method = rp.get('method', 'unknown')  # Fallback to dict value
                ref_methods.append(method if method else 'unknown')
                perception_center = frame.trajectory_output.perception_center_x
                if perception_center is None:
                    perception_center = rp.get('perception_center_x', 0.0)  # Fallback to dict value
                perception_centers.append(perception_center if perception_center is not None else 0.0)
                to = frame.trajectory_output
                diag_available.append(float(to.diag_available if to.diag_available is not None else np.nan))
                diag_generated_by_fallback.append(float(to.diag_generated_by_fallback if to.diag_generated_by_fallback is not None else np.nan))
                diag_points_generated.append(float(to.diag_points_generated if to.diag_points_generated is not None else np.nan))
                diag_x_clip_count.append(float(to.diag_x_clip_count if to.diag_x_clip_count is not None else np.nan))
                diag_pre_y0.append(float(to.diag_pre_y0 if to.diag_pre_y0 is not None else np.nan))
                diag_pre_y1.append(float(to.diag_pre_y1 if to.diag_pre_y1 is not None else np.nan))
                diag_pre_y2.append(float(to.diag_pre_y2 if to.diag_pre_y2 is not None else np.nan))
                diag_post_y0.append(float(to.diag_post_y0 if to.diag_post_y0 is not None else np.nan))
                diag_post_y1.append(float(to.diag_post_y1 if to.diag_post_y1 is not None else np.nan))
                diag_post_y2.append(float(to.diag_post_y2 if to.diag_post_y2 is not None else np.nan))
                diag_used_provided_distance0.append(float(to.diag_used_provided_distance0 if to.diag_used_provided_distance0 is not None else np.nan))
                diag_used_provided_distance1.append(float(to.diag_used_provided_distance1 if to.diag_used_provided_distance1 is not None else np.nan))
                diag_used_provided_distance2.append(float(to.diag_used_provided_distance2 if to.diag_used_provided_distance2 is not None else np.nan))
                diag_post_minus_pre_y0.append(float(to.diag_post_minus_pre_y0 if to.diag_post_minus_pre_y0 is not None else np.nan))
                diag_post_minus_pre_y1.append(float(to.diag_post_minus_pre_y1 if to.diag_post_minus_pre_y1 is not None else np.nan))
                diag_post_minus_pre_y2.append(float(to.diag_post_minus_pre_y2 if to.diag_post_minus_pre_y2 is not None else np.nan))
                diag_preclip_x0.append(float(to.diag_preclip_x0 if to.diag_preclip_x0 is not None else np.nan))
                diag_preclip_x1.append(float(to.diag_preclip_x1 if to.diag_preclip_x1 is not None else np.nan))
                diag_preclip_x2.append(float(to.diag_preclip_x2 if to.diag_preclip_x2 is not None else np.nan))
                diag_preclip_x_abs_max.append(float(to.diag_preclip_x_abs_max if to.diag_preclip_x_abs_max is not None else np.nan))
                diag_preclip_x_abs_p95.append(float(to.diag_preclip_x_abs_p95 if to.diag_preclip_x_abs_p95 is not None else np.nan))
                diag_preclip_mean_12_20m_lane_source_x.append(float(to.diag_preclip_mean_12_20m_lane_source_x if to.diag_preclip_mean_12_20m_lane_source_x is not None else np.nan))
                diag_preclip_mean_12_20m_distance_scale_delta_x.append(float(to.diag_preclip_mean_12_20m_distance_scale_delta_x if to.diag_preclip_mean_12_20m_distance_scale_delta_x is not None else np.nan))
                diag_preclip_mean_12_20m_camera_offset_delta_x.append(float(to.diag_preclip_mean_12_20m_camera_offset_delta_x if to.diag_preclip_mean_12_20m_camera_offset_delta_x is not None else np.nan))
                diag_preclip_abs_mean_12_20m_lane_source_x.append(float(to.diag_preclip_abs_mean_12_20m_lane_source_x if to.diag_preclip_abs_mean_12_20m_lane_source_x is not None else np.nan))
                diag_preclip_abs_mean_12_20m_distance_scale_delta_x.append(float(to.diag_preclip_abs_mean_12_20m_distance_scale_delta_x if to.diag_preclip_abs_mean_12_20m_distance_scale_delta_x is not None else np.nan))
                diag_preclip_abs_mean_12_20m_camera_offset_delta_x.append(float(to.diag_preclip_abs_mean_12_20m_camera_offset_delta_x if to.diag_preclip_abs_mean_12_20m_camera_offset_delta_x is not None else np.nan))
                diag_heading_zero_gate_active.append(float(to.diag_heading_zero_gate_active if to.diag_heading_zero_gate_active is not None else np.nan))
                diag_heading_from_history.append(float(to.diag_heading_from_history if to.diag_heading_from_history is not None else np.nan))
                diag_curvature_aware_alpha_reduction.append(float(to.diag_curvature_aware_alpha_reduction if to.diag_curvature_aware_alpha_reduction is not None else np.nan))
                diag_curvature_rate_limit_scale.append(float(to.diag_curvature_rate_limit_scale if to.diag_curvature_rate_limit_scale is not None else np.nan))
                diag_small_heading_gate_active.append(float(to.diag_small_heading_gate_active if to.diag_small_heading_gate_active is not None else np.nan))
                diag_multi_lookahead_active.append(float(to.diag_multi_lookahead_active if to.diag_multi_lookahead_active is not None else np.nan))
                diag_smoothing_jump_reject.append(float(to.diag_smoothing_jump_reject if to.diag_smoothing_jump_reject is not None else np.nan))
                diag_ref_x_rate_limit_active.append(float(to.diag_ref_x_rate_limit_active if to.diag_ref_x_rate_limit_active is not None else np.nan))
                diag_raw_ref_x.append(float(to.diag_raw_ref_x if to.diag_raw_ref_x is not None else np.nan))
                diag_smoothed_ref_x.append(float(to.diag_smoothed_ref_x if to.diag_smoothed_ref_x is not None else np.nan))
                diag_ref_x_suppression_abs.append(float(to.diag_ref_x_suppression_abs if to.diag_ref_x_suppression_abs is not None else np.nan))
                diag_raw_ref_heading.append(float(to.diag_raw_ref_heading if to.diag_raw_ref_heading is not None else np.nan))
                diag_smoothed_ref_heading.append(float(to.diag_smoothed_ref_heading if to.diag_smoothed_ref_heading is not None else np.nan))
                diag_heading_suppression_abs.append(float(to.diag_heading_suppression_abs if to.diag_heading_suppression_abs is not None else np.nan))
                diag_smoothing_alpha.append(float(to.diag_smoothing_alpha if to.diag_smoothing_alpha is not None else np.nan))
                diag_smoothing_alpha_x.append(float(to.diag_smoothing_alpha_x if to.diag_smoothing_alpha_x is not None else np.nan))
                diag_multi_lookahead_heading_base.append(float(to.diag_multi_lookahead_heading_base if to.diag_multi_lookahead_heading_base is not None else np.nan))
                diag_multi_lookahead_heading_far.append(float(to.diag_multi_lookahead_heading_far if to.diag_multi_lookahead_heading_far is not None else np.nan))
                diag_multi_lookahead_heading_blended.append(float(to.diag_multi_lookahead_heading_blended if to.diag_multi_lookahead_heading_blended is not None else np.nan))
                diag_multi_lookahead_blend_alpha.append(float(to.diag_multi_lookahead_blend_alpha if to.diag_multi_lookahead_blend_alpha is not None else np.nan))
                diag_dynamic_effective_horizon_m.append(float(to.diag_dynamic_effective_horizon_m if to.diag_dynamic_effective_horizon_m is not None else np.nan))
                diag_dynamic_effective_horizon_base_m.append(float(to.diag_dynamic_effective_horizon_base_m if to.diag_dynamic_effective_horizon_base_m is not None else np.nan))
                diag_dynamic_effective_horizon_min_m.append(float(to.diag_dynamic_effective_horizon_min_m if to.diag_dynamic_effective_horizon_min_m is not None else np.nan))
                diag_dynamic_effective_horizon_max_m.append(float(to.diag_dynamic_effective_horizon_max_m if to.diag_dynamic_effective_horizon_max_m is not None else np.nan))
                diag_dynamic_effective_horizon_speed_scale.append(float(to.diag_dynamic_effective_horizon_speed_scale if to.diag_dynamic_effective_horizon_speed_scale is not None else np.nan))
                diag_dynamic_effective_horizon_curvature_scale.append(float(to.diag_dynamic_effective_horizon_curvature_scale if to.diag_dynamic_effective_horizon_curvature_scale is not None else np.nan))
                diag_dynamic_effective_horizon_confidence_scale.append(float(to.diag_dynamic_effective_horizon_confidence_scale if to.diag_dynamic_effective_horizon_confidence_scale is not None else np.nan))
                diag_dynamic_effective_horizon_final_scale.append(float(to.diag_dynamic_effective_horizon_final_scale if to.diag_dynamic_effective_horizon_final_scale is not None else np.nan))
                diag_dynamic_effective_horizon_speed_mps.append(float(to.diag_dynamic_effective_horizon_speed_mps if to.diag_dynamic_effective_horizon_speed_mps is not None else np.nan))
                diag_dynamic_effective_horizon_curvature_abs.append(float(to.diag_dynamic_effective_horizon_curvature_abs if to.diag_dynamic_effective_horizon_curvature_abs is not None else np.nan))
                diag_dynamic_effective_horizon_confidence_used.append(float(to.diag_dynamic_effective_horizon_confidence_used if to.diag_dynamic_effective_horizon_confidence_used is not None else np.nan))
                diag_dynamic_effective_horizon_limiter_code.append(float(to.diag_dynamic_effective_horizon_limiter_code if to.diag_dynamic_effective_horizon_limiter_code is not None else np.nan))
                diag_dynamic_effective_horizon_applied.append(float(to.diag_dynamic_effective_horizon_applied if to.diag_dynamic_effective_horizon_applied is not None else np.nan))
                diag_preclip_abs_mean_0_8m.append(float(to.diag_preclip_abs_mean_0_8m if to.diag_preclip_abs_mean_0_8m is not None else np.nan))
                diag_preclip_abs_mean_8_12m.append(float(to.diag_preclip_abs_mean_8_12m if to.diag_preclip_abs_mean_8_12m is not None else np.nan))
                diag_preclip_abs_mean_12_20m.append(float(to.diag_preclip_abs_mean_12_20m if to.diag_preclip_abs_mean_12_20m is not None else np.nan))
                diag_postclip_x0.append(float(to.diag_postclip_x0 if to.diag_postclip_x0 is not None else np.nan))
                diag_postclip_x1.append(float(to.diag_postclip_x1 if to.diag_postclip_x1 is not None else np.nan))
                diag_postclip_x2.append(float(to.diag_postclip_x2 if to.diag_postclip_x2 is not None else np.nan))
                diag_postclip_abs_mean_0_8m.append(float(to.diag_postclip_abs_mean_0_8m if to.diag_postclip_abs_mean_0_8m is not None else np.nan))
                diag_postclip_abs_mean_8_12m.append(float(to.diag_postclip_abs_mean_8_12m if to.diag_postclip_abs_mean_8_12m is not None else np.nan))
                diag_postclip_abs_mean_12_20m.append(float(to.diag_postclip_abs_mean_12_20m if to.diag_postclip_abs_mean_12_20m is not None else np.nan))
                diag_postclip_near_clip_frac_12_20m.append(float(to.diag_postclip_near_clip_frac_12_20m if to.diag_postclip_near_clip_frac_12_20m is not None else np.nan))
                diag_first_segment_y0_gt_y1_pre.append(float(to.diag_first_segment_y0_gt_y1_pre if to.diag_first_segment_y0_gt_y1_pre is not None else np.nan))
                diag_first_segment_y0_gt_y1_post.append(float(to.diag_first_segment_y0_gt_y1_post if to.diag_first_segment_y0_gt_y1_post is not None else np.nan))
                diag_inversion_introduced_after_conversion.append(float(to.diag_inversion_introduced_after_conversion if to.diag_inversion_introduced_after_conversion is not None else np.nan))
                diag_far_band_contribution_limited_active.append(float(to.diag_far_band_contribution_limited_active if to.diag_far_band_contribution_limited_active is not None else np.nan))
                diag_far_band_contribution_limit_start_m.append(float(to.diag_far_band_contribution_limit_start_m if to.diag_far_band_contribution_limit_start_m is not None else np.nan))
                diag_far_band_contribution_limit_gain.append(float(to.diag_far_band_contribution_limit_gain if to.diag_far_band_contribution_limit_gain is not None else np.nan))
                diag_far_band_contribution_scale_mean_12_20m.append(float(to.diag_far_band_contribution_scale_mean_12_20m if to.diag_far_band_contribution_scale_mean_12_20m is not None else np.nan))
                diag_far_band_contribution_limited_frac_12_20m.append(float(to.diag_far_band_contribution_limited_frac_12_20m if to.diag_far_band_contribution_limited_frac_12_20m is not None else np.nan))
                diag_speed_horizon_guardrail_active.append(float(to.diag_speed_horizon_guardrail_active if to.diag_speed_horizon_guardrail_active is not None else np.nan))
                diag_speed_horizon_guardrail_margin_m.append(float(to.diag_speed_horizon_guardrail_margin_m if to.diag_speed_horizon_guardrail_margin_m is not None else np.nan))
                diag_speed_horizon_guardrail_horizon_m.append(float(to.diag_speed_horizon_guardrail_horizon_m if to.diag_speed_horizon_guardrail_horizon_m is not None else np.nan))
                diag_speed_horizon_guardrail_time_headway_s.append(float(to.diag_speed_horizon_guardrail_time_headway_s if to.diag_speed_horizon_guardrail_time_headway_s is not None else np.nan))
                diag_speed_horizon_guardrail_margin_buffer_m.append(float(to.diag_speed_horizon_guardrail_margin_buffer_m if to.diag_speed_horizon_guardrail_margin_buffer_m is not None else np.nan))
                diag_speed_horizon_guardrail_allowed_speed_mps.append(float(to.diag_speed_horizon_guardrail_allowed_speed_mps if to.diag_speed_horizon_guardrail_allowed_speed_mps is not None else np.nan))
                diag_speed_horizon_guardrail_target_speed_before_mps.append(float(to.diag_speed_horizon_guardrail_target_speed_before_mps if to.diag_speed_horizon_guardrail_target_speed_before_mps is not None else np.nan))
                diag_speed_horizon_guardrail_target_speed_after_mps.append(float(to.diag_speed_horizon_guardrail_target_speed_after_mps if to.diag_speed_horizon_guardrail_target_speed_after_mps is not None else np.nan))
            else:
                # No reference point for this frame - append zeros
                ref_points.append([0.0, 0.0, 0.0, 0.0])
                ref_points_raw.append([0.0, 0.0, 0.0])
                ref_curvatures.append(0.0)
                ref_curvature_previews.append(0.0)
                ref_methods.append('none')
                perception_centers.append(0.0)
                to = frame.trajectory_output
                diag_available.append(float(to.diag_available if (to and to.diag_available is not None) else np.nan))
                diag_generated_by_fallback.append(float(to.diag_generated_by_fallback if (to and to.diag_generated_by_fallback is not None) else np.nan))
                diag_points_generated.append(float(to.diag_points_generated if (to and to.diag_points_generated is not None) else np.nan))
                diag_x_clip_count.append(float(to.diag_x_clip_count if (to and to.diag_x_clip_count is not None) else np.nan))
                diag_pre_y0.append(float(to.diag_pre_y0 if (to and to.diag_pre_y0 is not None) else np.nan))
                diag_pre_y1.append(float(to.diag_pre_y1 if (to and to.diag_pre_y1 is not None) else np.nan))
                diag_pre_y2.append(float(to.diag_pre_y2 if (to and to.diag_pre_y2 is not None) else np.nan))
                diag_post_y0.append(float(to.diag_post_y0 if (to and to.diag_post_y0 is not None) else np.nan))
                diag_post_y1.append(float(to.diag_post_y1 if (to and to.diag_post_y1 is not None) else np.nan))
                diag_post_y2.append(float(to.diag_post_y2 if (to and to.diag_post_y2 is not None) else np.nan))
                diag_used_provided_distance0.append(float(to.diag_used_provided_distance0 if (to and to.diag_used_provided_distance0 is not None) else np.nan))
                diag_used_provided_distance1.append(float(to.diag_used_provided_distance1 if (to and to.diag_used_provided_distance1 is not None) else np.nan))
                diag_used_provided_distance2.append(float(to.diag_used_provided_distance2 if (to and to.diag_used_provided_distance2 is not None) else np.nan))
                diag_post_minus_pre_y0.append(float(to.diag_post_minus_pre_y0 if (to and to.diag_post_minus_pre_y0 is not None) else np.nan))
                diag_post_minus_pre_y1.append(float(to.diag_post_minus_pre_y1 if (to and to.diag_post_minus_pre_y1 is not None) else np.nan))
                diag_post_minus_pre_y2.append(float(to.diag_post_minus_pre_y2 if (to and to.diag_post_minus_pre_y2 is not None) else np.nan))
                diag_preclip_x0.append(float(to.diag_preclip_x0 if (to and to.diag_preclip_x0 is not None) else np.nan))
                diag_preclip_x1.append(float(to.diag_preclip_x1 if (to and to.diag_preclip_x1 is not None) else np.nan))
                diag_preclip_x2.append(float(to.diag_preclip_x2 if (to and to.diag_preclip_x2 is not None) else np.nan))
                diag_preclip_x_abs_max.append(float(to.diag_preclip_x_abs_max if (to and to.diag_preclip_x_abs_max is not None) else np.nan))
                diag_preclip_x_abs_p95.append(float(to.diag_preclip_x_abs_p95 if (to and to.diag_preclip_x_abs_p95 is not None) else np.nan))
                diag_preclip_mean_12_20m_lane_source_x.append(float(to.diag_preclip_mean_12_20m_lane_source_x if (to and to.diag_preclip_mean_12_20m_lane_source_x is not None) else np.nan))
                diag_preclip_mean_12_20m_distance_scale_delta_x.append(float(to.diag_preclip_mean_12_20m_distance_scale_delta_x if (to and to.diag_preclip_mean_12_20m_distance_scale_delta_x is not None) else np.nan))
                diag_preclip_mean_12_20m_camera_offset_delta_x.append(float(to.diag_preclip_mean_12_20m_camera_offset_delta_x if (to and to.diag_preclip_mean_12_20m_camera_offset_delta_x is not None) else np.nan))
                diag_preclip_abs_mean_12_20m_lane_source_x.append(float(to.diag_preclip_abs_mean_12_20m_lane_source_x if (to and to.diag_preclip_abs_mean_12_20m_lane_source_x is not None) else np.nan))
                diag_preclip_abs_mean_12_20m_distance_scale_delta_x.append(float(to.diag_preclip_abs_mean_12_20m_distance_scale_delta_x if (to and to.diag_preclip_abs_mean_12_20m_distance_scale_delta_x is not None) else np.nan))
                diag_preclip_abs_mean_12_20m_camera_offset_delta_x.append(float(to.diag_preclip_abs_mean_12_20m_camera_offset_delta_x if (to and to.diag_preclip_abs_mean_12_20m_camera_offset_delta_x is not None) else np.nan))
                diag_heading_zero_gate_active.append(float(to.diag_heading_zero_gate_active if (to and to.diag_heading_zero_gate_active is not None) else np.nan))
                diag_heading_from_history.append(float(to.diag_heading_from_history if (to and to.diag_heading_from_history is not None) else np.nan))
                diag_curvature_aware_alpha_reduction.append(float(to.diag_curvature_aware_alpha_reduction if (to and to.diag_curvature_aware_alpha_reduction is not None) else np.nan))
                diag_curvature_rate_limit_scale.append(float(to.diag_curvature_rate_limit_scale if (to and to.diag_curvature_rate_limit_scale is not None) else np.nan))
                diag_small_heading_gate_active.append(float(to.diag_small_heading_gate_active if (to and to.diag_small_heading_gate_active is not None) else np.nan))
                diag_multi_lookahead_active.append(float(to.diag_multi_lookahead_active if (to and to.diag_multi_lookahead_active is not None) else np.nan))
                diag_smoothing_jump_reject.append(float(to.diag_smoothing_jump_reject if (to and to.diag_smoothing_jump_reject is not None) else np.nan))
                diag_ref_x_rate_limit_active.append(float(to.diag_ref_x_rate_limit_active if (to and to.diag_ref_x_rate_limit_active is not None) else np.nan))
                diag_raw_ref_x.append(float(to.diag_raw_ref_x if (to and to.diag_raw_ref_x is not None) else np.nan))
                diag_smoothed_ref_x.append(float(to.diag_smoothed_ref_x if (to and to.diag_smoothed_ref_x is not None) else np.nan))
                diag_ref_x_suppression_abs.append(float(to.diag_ref_x_suppression_abs if (to and to.diag_ref_x_suppression_abs is not None) else np.nan))
                diag_raw_ref_heading.append(float(to.diag_raw_ref_heading if (to and to.diag_raw_ref_heading is not None) else np.nan))
                diag_smoothed_ref_heading.append(float(to.diag_smoothed_ref_heading if (to and to.diag_smoothed_ref_heading is not None) else np.nan))
                diag_heading_suppression_abs.append(float(to.diag_heading_suppression_abs if (to and to.diag_heading_suppression_abs is not None) else np.nan))
                diag_smoothing_alpha.append(float(to.diag_smoothing_alpha if (to and to.diag_smoothing_alpha is not None) else np.nan))
                diag_smoothing_alpha_x.append(float(to.diag_smoothing_alpha_x if (to and to.diag_smoothing_alpha_x is not None) else np.nan))
                diag_multi_lookahead_heading_base.append(float(to.diag_multi_lookahead_heading_base if (to and to.diag_multi_lookahead_heading_base is not None) else np.nan))
                diag_multi_lookahead_heading_far.append(float(to.diag_multi_lookahead_heading_far if (to and to.diag_multi_lookahead_heading_far is not None) else np.nan))
                diag_multi_lookahead_heading_blended.append(float(to.diag_multi_lookahead_heading_blended if (to and to.diag_multi_lookahead_heading_blended is not None) else np.nan))
                diag_multi_lookahead_blend_alpha.append(float(to.diag_multi_lookahead_blend_alpha if (to and to.diag_multi_lookahead_blend_alpha is not None) else np.nan))
                diag_dynamic_effective_horizon_m.append(float(to.diag_dynamic_effective_horizon_m if (to and to.diag_dynamic_effective_horizon_m is not None) else np.nan))
                diag_dynamic_effective_horizon_base_m.append(float(to.diag_dynamic_effective_horizon_base_m if (to and to.diag_dynamic_effective_horizon_base_m is not None) else np.nan))
                diag_dynamic_effective_horizon_min_m.append(float(to.diag_dynamic_effective_horizon_min_m if (to and to.diag_dynamic_effective_horizon_min_m is not None) else np.nan))
                diag_dynamic_effective_horizon_max_m.append(float(to.diag_dynamic_effective_horizon_max_m if (to and to.diag_dynamic_effective_horizon_max_m is not None) else np.nan))
                diag_dynamic_effective_horizon_speed_scale.append(float(to.diag_dynamic_effective_horizon_speed_scale if (to and to.diag_dynamic_effective_horizon_speed_scale is not None) else np.nan))
                diag_dynamic_effective_horizon_curvature_scale.append(float(to.diag_dynamic_effective_horizon_curvature_scale if (to and to.diag_dynamic_effective_horizon_curvature_scale is not None) else np.nan))
                diag_dynamic_effective_horizon_confidence_scale.append(float(to.diag_dynamic_effective_horizon_confidence_scale if (to and to.diag_dynamic_effective_horizon_confidence_scale is not None) else np.nan))
                diag_dynamic_effective_horizon_final_scale.append(float(to.diag_dynamic_effective_horizon_final_scale if (to and to.diag_dynamic_effective_horizon_final_scale is not None) else np.nan))
                diag_dynamic_effective_horizon_speed_mps.append(float(to.diag_dynamic_effective_horizon_speed_mps if (to and to.diag_dynamic_effective_horizon_speed_mps is not None) else np.nan))
                diag_dynamic_effective_horizon_curvature_abs.append(float(to.diag_dynamic_effective_horizon_curvature_abs if (to and to.diag_dynamic_effective_horizon_curvature_abs is not None) else np.nan))
                diag_dynamic_effective_horizon_confidence_used.append(float(to.diag_dynamic_effective_horizon_confidence_used if (to and to.diag_dynamic_effective_horizon_confidence_used is not None) else np.nan))
                diag_dynamic_effective_horizon_limiter_code.append(float(to.diag_dynamic_effective_horizon_limiter_code if (to and to.diag_dynamic_effective_horizon_limiter_code is not None) else np.nan))
                diag_dynamic_effective_horizon_applied.append(float(to.diag_dynamic_effective_horizon_applied if (to and to.diag_dynamic_effective_horizon_applied is not None) else np.nan))
                diag_preclip_abs_mean_0_8m.append(float(to.diag_preclip_abs_mean_0_8m if (to and to.diag_preclip_abs_mean_0_8m is not None) else np.nan))
                diag_preclip_abs_mean_8_12m.append(float(to.diag_preclip_abs_mean_8_12m if (to and to.diag_preclip_abs_mean_8_12m is not None) else np.nan))
                diag_preclip_abs_mean_12_20m.append(float(to.diag_preclip_abs_mean_12_20m if (to and to.diag_preclip_abs_mean_12_20m is not None) else np.nan))
                diag_postclip_x0.append(float(to.diag_postclip_x0 if (to and to.diag_postclip_x0 is not None) else np.nan))
                diag_postclip_x1.append(float(to.diag_postclip_x1 if (to and to.diag_postclip_x1 is not None) else np.nan))
                diag_postclip_x2.append(float(to.diag_postclip_x2 if (to and to.diag_postclip_x2 is not None) else np.nan))
                diag_postclip_abs_mean_0_8m.append(float(to.diag_postclip_abs_mean_0_8m if (to and to.diag_postclip_abs_mean_0_8m is not None) else np.nan))
                diag_postclip_abs_mean_8_12m.append(float(to.diag_postclip_abs_mean_8_12m if (to and to.diag_postclip_abs_mean_8_12m is not None) else np.nan))
                diag_postclip_abs_mean_12_20m.append(float(to.diag_postclip_abs_mean_12_20m if (to and to.diag_postclip_abs_mean_12_20m is not None) else np.nan))
                diag_postclip_near_clip_frac_12_20m.append(float(to.diag_postclip_near_clip_frac_12_20m if (to and to.diag_postclip_near_clip_frac_12_20m is not None) else np.nan))
                diag_first_segment_y0_gt_y1_pre.append(float(to.diag_first_segment_y0_gt_y1_pre if (to and to.diag_first_segment_y0_gt_y1_pre is not None) else np.nan))
                diag_first_segment_y0_gt_y1_post.append(float(to.diag_first_segment_y0_gt_y1_post if (to and to.diag_first_segment_y0_gt_y1_post is not None) else np.nan))
                diag_inversion_introduced_after_conversion.append(float(to.diag_inversion_introduced_after_conversion if (to and to.diag_inversion_introduced_after_conversion is not None) else np.nan))
                diag_far_band_contribution_limited_active.append(float(to.diag_far_band_contribution_limited_active if (to and to.diag_far_band_contribution_limited_active is not None) else np.nan))
                diag_far_band_contribution_limit_start_m.append(float(to.diag_far_band_contribution_limit_start_m if (to and to.diag_far_band_contribution_limit_start_m is not None) else np.nan))
                diag_far_band_contribution_limit_gain.append(float(to.diag_far_band_contribution_limit_gain if (to and to.diag_far_band_contribution_limit_gain is not None) else np.nan))
                diag_far_band_contribution_scale_mean_12_20m.append(float(to.diag_far_band_contribution_scale_mean_12_20m if (to and to.diag_far_band_contribution_scale_mean_12_20m is not None) else np.nan))
                diag_far_band_contribution_limited_frac_12_20m.append(float(to.diag_far_band_contribution_limited_frac_12_20m if (to and to.diag_far_band_contribution_limited_frac_12_20m is not None) else np.nan))
                diag_speed_horizon_guardrail_active.append(float(to.diag_speed_horizon_guardrail_active if (to and to.diag_speed_horizon_guardrail_active is not None) else np.nan))
                diag_speed_horizon_guardrail_margin_m.append(float(to.diag_speed_horizon_guardrail_margin_m if (to and to.diag_speed_horizon_guardrail_margin_m is not None) else np.nan))
                diag_speed_horizon_guardrail_horizon_m.append(float(to.diag_speed_horizon_guardrail_horizon_m if (to and to.diag_speed_horizon_guardrail_horizon_m is not None) else np.nan))
                diag_speed_horizon_guardrail_time_headway_s.append(float(to.diag_speed_horizon_guardrail_time_headway_s if (to and to.diag_speed_horizon_guardrail_time_headway_s is not None) else np.nan))
                diag_speed_horizon_guardrail_margin_buffer_m.append(float(to.diag_speed_horizon_guardrail_margin_buffer_m if (to and to.diag_speed_horizon_guardrail_margin_buffer_m is not None) else np.nan))
                diag_speed_horizon_guardrail_allowed_speed_mps.append(float(to.diag_speed_horizon_guardrail_allowed_speed_mps if (to and to.diag_speed_horizon_guardrail_allowed_speed_mps is not None) else np.nan))
                diag_speed_horizon_guardrail_target_speed_before_mps.append(float(to.diag_speed_horizon_guardrail_target_speed_before_mps if (to and to.diag_speed_horizon_guardrail_target_speed_before_mps is not None) else np.nan))
                diag_speed_horizon_guardrail_target_speed_after_mps.append(float(to.diag_speed_horizon_guardrail_target_speed_after_mps if (to and to.diag_speed_horizon_guardrail_target_speed_after_mps is not None) else np.nan))
        
        if ref_points:
            ref_points_array = np.array(ref_points, dtype=np.float32)
            ref_points_raw_array = np.array(ref_points_raw, dtype=np.float32)
            current_size_rp = self.h5_file["trajectory/reference_point_x"].shape[0]
            new_size_rp = current_size_rp + len(ref_points)
            
            # Resize all reference point datasets (smoothed and raw)
            self.h5_file["trajectory/reference_point_x"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_y"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_heading"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_velocity"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_curvature"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_raw_x"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_raw_y"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_raw_heading"].resize((new_size_rp,))
            # NEW: Resize debug datasets
            self.h5_file["trajectory/reference_point_method"].resize((new_size_rp,))
            self.h5_file["trajectory/perception_center_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_available"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_generated_by_fallback"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_points_generated"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_x_clip_count"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_pre_y0"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_pre_y1"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_pre_y2"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_post_y0"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_post_y1"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_post_y2"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_used_provided_distance0"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_used_provided_distance1"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_used_provided_distance2"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_post_minus_pre_y0"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_post_minus_pre_y1"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_post_minus_pre_y2"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_x0"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_x1"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_x2"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_x_abs_max"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_x_abs_p95"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_mean_12_20m_lane_source_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_mean_12_20m_distance_scale_delta_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_mean_12_20m_camera_offset_delta_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m_lane_source_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m_distance_scale_delta_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m_camera_offset_delta_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_heading_zero_gate_active"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_heading_from_history"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_curvature_aware_alpha_reduction"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_curvature_rate_limit_scale"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_small_heading_gate_active"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_multi_lookahead_active"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_smoothing_jump_reject"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_ref_x_rate_limit_active"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_raw_ref_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_smoothed_ref_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_ref_x_suppression_abs"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_raw_ref_heading"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_smoothed_ref_heading"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_heading_suppression_abs"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_smoothing_alpha"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_smoothing_alpha_x"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_multi_lookahead_heading_base"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_multi_lookahead_heading_far"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_multi_lookahead_heading_blended"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_multi_lookahead_blend_alpha"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_base_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_min_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_max_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_speed_scale"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_curvature_scale"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_confidence_scale"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_final_scale"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_speed_mps"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_curvature_abs"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_confidence_used"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_limiter_code"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_dynamic_effective_horizon_applied"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_abs_mean_0_8m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_abs_mean_8_12m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_x0"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_x1"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_x2"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_abs_mean_0_8m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_abs_mean_8_12m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_abs_mean_12_20m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_postclip_near_clip_frac_12_20m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_first_segment_y0_gt_y1_pre"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_first_segment_y0_gt_y1_post"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_inversion_introduced_after_conversion"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_far_band_contribution_limited_active"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_far_band_contribution_limit_start_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_far_band_contribution_limit_gain"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_far_band_contribution_scale_mean_12_20m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_far_band_contribution_limited_frac_12_20m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_active"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_margin_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_horizon_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_time_headway_s"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_margin_buffer_m"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_allowed_speed_mps"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_target_speed_before_mps"].resize((new_size_rp,))
            self.h5_file["trajectory/diag_speed_horizon_guardrail_target_speed_after_mps"].resize((new_size_rp,))
            
            # Write smoothed data
            self.h5_file["trajectory/reference_point_x"][current_size_rp:] = ref_points_array[:, 0]
            self.h5_file["trajectory/reference_point_y"][current_size_rp:] = ref_points_array[:, 1]
            self.h5_file["trajectory/reference_point_heading"][current_size_rp:] = ref_points_array[:, 2]
            self.h5_file["trajectory/reference_point_velocity"][current_size_rp:] = ref_points_array[:, 3]
            self.h5_file["trajectory/reference_point_curvature"][current_size_rp:] = np.array(
                ref_curvatures, dtype=np.float32
            )
            self.h5_file["trajectory/reference_point_curvature_preview"].resize((new_size_rp,))
            self.h5_file["trajectory/reference_point_curvature_preview"][current_size_rp:] = np.array(
                ref_curvature_previews, dtype=np.float32
            )
            # Write raw data
            self.h5_file["trajectory/reference_point_raw_x"][current_size_rp:] = ref_points_raw_array[:, 0]
            self.h5_file["trajectory/reference_point_raw_y"][current_size_rp:] = ref_points_raw_array[:, 1]
            self.h5_file["trajectory/reference_point_raw_heading"][current_size_rp:] = ref_points_raw_array[:, 2]
            # NEW: Write debug data
            # Convert method strings to bytes for HDF5
            method_bytes = [m.encode('utf-8') if isinstance(m, str) else b'unknown' for m in ref_methods]
            self.h5_file["trajectory/reference_point_method"][current_size_rp:] = method_bytes
            self.h5_file["trajectory/perception_center_x"][current_size_rp:] = np.array(perception_centers, dtype=np.float32)
            self.h5_file["trajectory/diag_available"][current_size_rp:] = np.array(diag_available, dtype=np.float32)
            self.h5_file["trajectory/diag_generated_by_fallback"][current_size_rp:] = np.array(diag_generated_by_fallback, dtype=np.float32)
            self.h5_file["trajectory/diag_points_generated"][current_size_rp:] = np.array(diag_points_generated, dtype=np.float32)
            self.h5_file["trajectory/diag_x_clip_count"][current_size_rp:] = np.array(diag_x_clip_count, dtype=np.float32)
            self.h5_file["trajectory/diag_pre_y0"][current_size_rp:] = np.array(diag_pre_y0, dtype=np.float32)
            self.h5_file["trajectory/diag_pre_y1"][current_size_rp:] = np.array(diag_pre_y1, dtype=np.float32)
            self.h5_file["trajectory/diag_pre_y2"][current_size_rp:] = np.array(diag_pre_y2, dtype=np.float32)
            self.h5_file["trajectory/diag_post_y0"][current_size_rp:] = np.array(diag_post_y0, dtype=np.float32)
            self.h5_file["trajectory/diag_post_y1"][current_size_rp:] = np.array(diag_post_y1, dtype=np.float32)
            self.h5_file["trajectory/diag_post_y2"][current_size_rp:] = np.array(diag_post_y2, dtype=np.float32)
            self.h5_file["trajectory/diag_used_provided_distance0"][current_size_rp:] = np.array(diag_used_provided_distance0, dtype=np.float32)
            self.h5_file["trajectory/diag_used_provided_distance1"][current_size_rp:] = np.array(diag_used_provided_distance1, dtype=np.float32)
            self.h5_file["trajectory/diag_used_provided_distance2"][current_size_rp:] = np.array(diag_used_provided_distance2, dtype=np.float32)
            self.h5_file["trajectory/diag_post_minus_pre_y0"][current_size_rp:] = np.array(diag_post_minus_pre_y0, dtype=np.float32)
            self.h5_file["trajectory/diag_post_minus_pre_y1"][current_size_rp:] = np.array(diag_post_minus_pre_y1, dtype=np.float32)
            self.h5_file["trajectory/diag_post_minus_pre_y2"][current_size_rp:] = np.array(diag_post_minus_pre_y2, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_x0"][current_size_rp:] = np.array(diag_preclip_x0, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_x1"][current_size_rp:] = np.array(diag_preclip_x1, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_x2"][current_size_rp:] = np.array(diag_preclip_x2, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_x_abs_max"][current_size_rp:] = np.array(diag_preclip_x_abs_max, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_x_abs_p95"][current_size_rp:] = np.array(diag_preclip_x_abs_p95, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_mean_12_20m_lane_source_x"][current_size_rp:] = np.array(diag_preclip_mean_12_20m_lane_source_x, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_mean_12_20m_distance_scale_delta_x"][current_size_rp:] = np.array(diag_preclip_mean_12_20m_distance_scale_delta_x, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_mean_12_20m_camera_offset_delta_x"][current_size_rp:] = np.array(diag_preclip_mean_12_20m_camera_offset_delta_x, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m_lane_source_x"][current_size_rp:] = np.array(diag_preclip_abs_mean_12_20m_lane_source_x, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m_distance_scale_delta_x"][current_size_rp:] = np.array(diag_preclip_abs_mean_12_20m_distance_scale_delta_x, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m_camera_offset_delta_x"][current_size_rp:] = np.array(diag_preclip_abs_mean_12_20m_camera_offset_delta_x, dtype=np.float32)
            self.h5_file["trajectory/diag_heading_zero_gate_active"][current_size_rp:] = np.array(diag_heading_zero_gate_active, dtype=np.float32)
            self.h5_file["trajectory/diag_heading_from_history"][current_size_rp:] = np.array(diag_heading_from_history, dtype=np.float32)
            self.h5_file["trajectory/diag_curvature_aware_alpha_reduction"][current_size_rp:] = np.array(diag_curvature_aware_alpha_reduction, dtype=np.float32)
            self.h5_file["trajectory/diag_curvature_rate_limit_scale"][current_size_rp:] = np.array(diag_curvature_rate_limit_scale, dtype=np.float32)
            self.h5_file["trajectory/diag_small_heading_gate_active"][current_size_rp:] = np.array(diag_small_heading_gate_active, dtype=np.float32)
            self.h5_file["trajectory/diag_multi_lookahead_active"][current_size_rp:] = np.array(diag_multi_lookahead_active, dtype=np.float32)
            self.h5_file["trajectory/diag_smoothing_jump_reject"][current_size_rp:] = np.array(diag_smoothing_jump_reject, dtype=np.float32)
            self.h5_file["trajectory/diag_ref_x_rate_limit_active"][current_size_rp:] = np.array(diag_ref_x_rate_limit_active, dtype=np.float32)
            self.h5_file["trajectory/diag_raw_ref_x"][current_size_rp:] = np.array(diag_raw_ref_x, dtype=np.float32)
            self.h5_file["trajectory/diag_smoothed_ref_x"][current_size_rp:] = np.array(diag_smoothed_ref_x, dtype=np.float32)
            self.h5_file["trajectory/diag_ref_x_suppression_abs"][current_size_rp:] = np.array(diag_ref_x_suppression_abs, dtype=np.float32)
            self.h5_file["trajectory/diag_raw_ref_heading"][current_size_rp:] = np.array(diag_raw_ref_heading, dtype=np.float32)
            self.h5_file["trajectory/diag_smoothed_ref_heading"][current_size_rp:] = np.array(diag_smoothed_ref_heading, dtype=np.float32)
            self.h5_file["trajectory/diag_heading_suppression_abs"][current_size_rp:] = np.array(diag_heading_suppression_abs, dtype=np.float32)
            self.h5_file["trajectory/diag_smoothing_alpha"][current_size_rp:] = np.array(diag_smoothing_alpha, dtype=np.float32)
            self.h5_file["trajectory/diag_smoothing_alpha_x"][current_size_rp:] = np.array(diag_smoothing_alpha_x, dtype=np.float32)
            self.h5_file["trajectory/diag_multi_lookahead_heading_base"][current_size_rp:] = np.array(diag_multi_lookahead_heading_base, dtype=np.float32)
            self.h5_file["trajectory/diag_multi_lookahead_heading_far"][current_size_rp:] = np.array(diag_multi_lookahead_heading_far, dtype=np.float32)
            self.h5_file["trajectory/diag_multi_lookahead_heading_blended"][current_size_rp:] = np.array(diag_multi_lookahead_heading_blended, dtype=np.float32)
            self.h5_file["trajectory/diag_multi_lookahead_blend_alpha"][current_size_rp:] = np.array(diag_multi_lookahead_blend_alpha, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_m"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_m, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_base_m"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_base_m, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_min_m"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_min_m, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_max_m"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_max_m, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_speed_scale"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_speed_scale, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_curvature_scale"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_curvature_scale, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_confidence_scale"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_confidence_scale, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_final_scale"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_final_scale, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_speed_mps"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_speed_mps, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_curvature_abs"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_curvature_abs, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_confidence_used"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_confidence_used, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_limiter_code"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_limiter_code, dtype=np.float32)
            self.h5_file["trajectory/diag_dynamic_effective_horizon_applied"][current_size_rp:] = np.array(diag_dynamic_effective_horizon_applied, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_abs_mean_0_8m"][current_size_rp:] = np.array(diag_preclip_abs_mean_0_8m, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_abs_mean_8_12m"][current_size_rp:] = np.array(diag_preclip_abs_mean_8_12m, dtype=np.float32)
            self.h5_file["trajectory/diag_preclip_abs_mean_12_20m"][current_size_rp:] = np.array(diag_preclip_abs_mean_12_20m, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_x0"][current_size_rp:] = np.array(diag_postclip_x0, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_x1"][current_size_rp:] = np.array(diag_postclip_x1, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_x2"][current_size_rp:] = np.array(diag_postclip_x2, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_abs_mean_0_8m"][current_size_rp:] = np.array(diag_postclip_abs_mean_0_8m, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_abs_mean_8_12m"][current_size_rp:] = np.array(diag_postclip_abs_mean_8_12m, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_abs_mean_12_20m"][current_size_rp:] = np.array(diag_postclip_abs_mean_12_20m, dtype=np.float32)
            self.h5_file["trajectory/diag_postclip_near_clip_frac_12_20m"][current_size_rp:] = np.array(diag_postclip_near_clip_frac_12_20m, dtype=np.float32)
            self.h5_file["trajectory/diag_first_segment_y0_gt_y1_pre"][current_size_rp:] = np.array(diag_first_segment_y0_gt_y1_pre, dtype=np.float32)
            self.h5_file["trajectory/diag_first_segment_y0_gt_y1_post"][current_size_rp:] = np.array(diag_first_segment_y0_gt_y1_post, dtype=np.float32)
            self.h5_file["trajectory/diag_inversion_introduced_after_conversion"][current_size_rp:] = np.array(diag_inversion_introduced_after_conversion, dtype=np.float32)
            self.h5_file["trajectory/diag_far_band_contribution_limited_active"][current_size_rp:] = np.array(diag_far_band_contribution_limited_active, dtype=np.float32)
            self.h5_file["trajectory/diag_far_band_contribution_limit_start_m"][current_size_rp:] = np.array(diag_far_band_contribution_limit_start_m, dtype=np.float32)
            self.h5_file["trajectory/diag_far_band_contribution_limit_gain"][current_size_rp:] = np.array(diag_far_band_contribution_limit_gain, dtype=np.float32)
            self.h5_file["trajectory/diag_far_band_contribution_scale_mean_12_20m"][current_size_rp:] = np.array(diag_far_band_contribution_scale_mean_12_20m, dtype=np.float32)
            self.h5_file["trajectory/diag_far_band_contribution_limited_frac_12_20m"][current_size_rp:] = np.array(diag_far_band_contribution_limited_frac_12_20m, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_active"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_active, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_margin_m"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_margin_m, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_horizon_m"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_horizon_m, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_time_headway_s"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_time_headway_s, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_margin_buffer_m"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_margin_buffer_m, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_allowed_speed_mps"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_allowed_speed_mps, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_target_speed_before_mps"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_target_speed_before_mps, dtype=np.float32)
            self.h5_file["trajectory/diag_speed_horizon_guardrail_target_speed_after_mps"][current_size_rp:] = np.array(diag_speed_horizon_guardrail_target_speed_after_mps, dtype=np.float32)
        
        # NEW: Write trajectory points (full path, not just reference point)
        trajectory_points_list = []
        oracle_points_list = []
        oracle_point_counts = []
        oracle_horizons = []
        oracle_spacings = []
        oracle_enabled = []
        for frame in frames:
            if frame.trajectory_output and frame.trajectory_output.trajectory_points is not None:
                # trajectory_points is [N, 3] array (x, y, heading)
                # Convert to array for variable-length storage
                traj_points = frame.trajectory_output.trajectory_points
                
                # CRITICAL FIX: Validate and fix shape BEFORE adding to list
                # Handle 1D arrays (flattened) and ensure 2D [N, 3]
                if traj_points.ndim == 1:
                    # Reshape 1D array to 2D: (N*3,) -> (N, 3)
                    if traj_points.size % 3 == 0:
                        traj_points = traj_points.reshape(-1, 3)
                    else:
                        # Invalid size - can't reshape, use empty array
                        logger.warning(f"[RECORDER] Trajectory points has invalid 1D shape {traj_points.shape}, "
                                     f"size {traj_points.size} not divisible by 3. Using empty array.")
                        traj_points = np.array([], dtype=np.float32).reshape(0, 3)
                elif traj_points.ndim == 2:
                    # Already 2D - ensure it has shape [N, 3]
                    if traj_points.shape[1] != 3:
                        logger.warning(f"[RECORDER] Trajectory points has shape {traj_points.shape}, "
                                     f"expected [N, 3]. Using empty array.")
                        traj_points = np.array([], dtype=np.float32).reshape(0, 3)
                else:
                    # Invalid dimensions - use empty array
                    logger.warning(f"[RECORDER] Trajectory points has invalid shape {traj_points.shape}, "
                                 f"expected 1D or 2D. Using empty array.")
                    traj_points = np.array([], dtype=np.float32).reshape(0, 3)
                
                # Ensure it's float32 and add to list
                trajectory_points_list.append(traj_points.astype(np.float32))
            else:
                # No trajectory points for this frame - store empty array
                trajectory_points_list.append(np.array([], dtype=np.float32).reshape(0, 3))

            # Oracle points are tracked per frame alongside trajectory points.
            if frame.trajectory_output and frame.trajectory_output.oracle_points is not None:
                oracle_pts = frame.trajectory_output.oracle_points
                if oracle_pts.ndim == 1:
                    if oracle_pts.size % 2 == 0:
                        oracle_pts = oracle_pts.reshape(-1, 2)
                    else:
                        logger.warning(
                            f"[RECORDER] Oracle points has invalid 1D shape {oracle_pts.shape}, "
                            f"size {oracle_pts.size} not divisible by 2. Using empty array."
                        )
                        oracle_pts = np.array([], dtype=np.float32).reshape(0, 2)
                elif oracle_pts.ndim == 2:
                    if oracle_pts.shape[1] != 2:
                        logger.warning(
                            f"[RECORDER] Oracle points has shape {oracle_pts.shape}, expected [N, 2]. Using empty array."
                        )
                        oracle_pts = np.array([], dtype=np.float32).reshape(0, 2)
                else:
                    logger.warning(
                        f"[RECORDER] Oracle points has invalid shape {oracle_pts.shape}, expected 1D or 2D. Using empty array."
                    )
                    oracle_pts = np.array([], dtype=np.float32).reshape(0, 2)
                oracle_points_list.append(oracle_pts.astype(np.float32))
            else:
                oracle_points_list.append(np.array([], dtype=np.float32).reshape(0, 2))
            if frame.trajectory_output:
                oracle_point_counts.append(int(frame.trajectory_output.oracle_point_count or 0))
                oracle_horizons.append(float(frame.trajectory_output.oracle_horizon_meters or 0.0))
                oracle_spacings.append(float(frame.trajectory_output.oracle_point_spacing_meters or 0.0))
                oracle_enabled.append(1 if frame.trajectory_output.oracle_samples_enabled else 0)
            else:
                oracle_point_counts.append(0)
                oracle_horizons.append(0.0)
                oracle_spacings.append(0.0)
                oracle_enabled.append(0)
        
        if trajectory_points_list:
            # Resize trajectory_points dataset
            # CRITICAL FIX: Handle empty dataset case (shape might be () instead of (0,))
            try:
                dataset_shape = self.h5_file["trajectory/trajectory_points"].shape
                if len(dataset_shape) == 0:
                    # Dataset is scalar/empty - initialize to 1D array
                    current_size_traj = 0
                else:
                    current_size_traj = dataset_shape[0]
            except (AttributeError, IndexError, TypeError):
                # Fallback if shape access fails
                current_size_traj = 0
            
            new_size_traj = current_size_traj + len(trajectory_points_list)
            self.h5_file["trajectory/trajectory_points"].resize((new_size_traj,))
            self.h5_file["trajectory/oracle_points"].resize((new_size_traj,))
            self.h5_file["trajectory/oracle_point_count"].resize((new_size_traj,))
            self.h5_file["trajectory/oracle_horizon_meters"].resize((new_size_traj,))
            self.h5_file["trajectory/oracle_point_spacing_meters"].resize((new_size_traj,))
            self.h5_file["trajectory/oracle_samples_enabled"].resize((new_size_traj,))
            
            # Write trajectory points (variable-length arrays)
            for i, traj_points in enumerate(trajectory_points_list):
                # CRITICAL FIX: Ensure traj_points is a 2D array [N, 3]
                # If it's 1D, reshape it (assuming it's flattened [x1, y1, h1, x2, y2, h2, ...])
                if traj_points.ndim == 1:
                    # Reshape 1D array to 2D: (N*3,) -> (N, 3)
                    if traj_points.size % 3 == 0:
                        traj_points = traj_points.reshape(-1, 3)
                    else:
                        # Invalid size - can't reshape, use empty array
                        logger.warning(f"[RECORDER] Trajectory points has invalid 1D shape {traj_points.shape}, "
                                     f"size {traj_points.size} not divisible by 3. Using empty array.")
                        traj_points = np.array([], dtype=np.float32).reshape(0, 3)
                elif traj_points.ndim == 2:
                    # Already 2D - ensure it has shape [N, 3]
                    if traj_points.shape[1] != 3:
                        logger.warning(f"[RECORDER] Trajectory points has shape {traj_points.shape}, "
                                     f"expected [N, 3]. Using empty array.")
                        traj_points = np.array([], dtype=np.float32).reshape(0, 3)
                else:
                    # Invalid dimensions - use empty array
                    logger.warning(f"[RECORDER] Trajectory points has invalid shape {traj_points.shape}, "
                                 f"expected 1D or 2D. Using empty array.")
                    traj_points = np.array([], dtype=np.float32).reshape(0, 3)
                
                # Ensure it's float32 for HDF5
                traj_points = traj_points.astype(np.float32)
                
                # CRITICAL FIX: For variable-length arrays in HDF5, we need to flatten 2D arrays
                # h5py vlen_dtype expects 1D arrays, not 2D arrays
                # So we flatten (N, 3) to (N*3,) before writing
                if traj_points.ndim == 2:
                    traj_points_flat = traj_points.flatten()  # (N, 3) -> (N*3,)
                else:
                    traj_points_flat = traj_points  # Already 1D
                
                # Write to dataset with error handling
                try:
                    self.h5_file["trajectory/trajectory_points"][current_size_traj + i] = traj_points_flat
                except (TypeError, ValueError) as e:
                    logger.error(f"[RECORDER] Error writing trajectory points at index {current_size_traj + i}: {e}")
                    logger.error(f"  traj_points original shape: {traj_points.shape}, dtype: {traj_points.dtype}")
                    logger.error(f"  traj_points_flat shape: {traj_points_flat.shape if 'traj_points_flat' in locals() else 'N/A'}")
                    logger.error(f"  dataset shape: {self.h5_file['trajectory/trajectory_points'].shape}")
                    # Use empty array as fallback
                    self.h5_file["trajectory/trajectory_points"][current_size_traj + i] = np.array([], dtype=np.float32)

                # Oracle points are vlen float arrays flattened from [N, 2].
                oracle_pts = oracle_points_list[i]
                if oracle_pts.ndim == 2:
                    oracle_pts_flat = oracle_pts.flatten()
                else:
                    oracle_pts_flat = oracle_pts
                try:
                    self.h5_file["trajectory/oracle_points"][current_size_traj + i] = oracle_pts_flat
                except (TypeError, ValueError) as e:
                    logger.error(f"[RECORDER] Error writing oracle points at index {current_size_traj + i}: {e}")
                    self.h5_file["trajectory/oracle_points"][current_size_traj + i] = np.array([], dtype=np.float32)

            self.h5_file["trajectory/oracle_point_count"][current_size_traj:new_size_traj] = np.array(
                oracle_point_counts, dtype=np.int32
            )
            self.h5_file["trajectory/oracle_horizon_meters"][current_size_traj:new_size_traj] = np.array(
                oracle_horizons, dtype=np.float32
            )
            self.h5_file["trajectory/oracle_point_spacing_meters"][current_size_traj:new_size_traj] = np.array(
                oracle_spacings, dtype=np.float32
            )
            self.h5_file["trajectory/oracle_samples_enabled"][current_size_traj:new_size_traj] = np.array(
                oracle_enabled, dtype=np.int8
            )
    
    def _write_unity_feedback(self, frames: List[RecordingFrame]):
        """Write Unity feedback data to HDF5."""
        timestamps = []
        gt_mode_active = []
        control_received = []
        actual_steerings = []
        actual_throttles = []
        actual_brakes = []
        chassis_ground_min_clearance_m = []
        chassis_ground_effective_min_clearance_m = []
        chassis_ground_clearance_m = []
        chassis_ground_penetration_m = []
        chassis_ground_contact = []
        wheel_grounded_count = []
        wheel_colliders_ready = []
        force_fallback_active = []
        gt_data_available = []
        gt_reporter_enabled = []
        path_curvature_calc = []
        car_controller_modes = []
        av_control_enabled = []
        unity_frame_counts = []
        
        for frame in frames:
            uf = frame.unity_feedback
            if uf is None:
                continue
            timestamps.append(uf.timestamp)
            gt_mode_active.append(uf.ground_truth_mode_active)
            control_received.append(uf.control_command_received)
            actual_steerings.append(uf.actual_steering_applied if uf.actual_steering_applied is not None else 0.0)
            actual_throttles.append(uf.actual_throttle_applied if uf.actual_throttle_applied is not None else 0.0)
            actual_brakes.append(uf.actual_brake_applied if uf.actual_brake_applied is not None else 0.0)
            chassis_ground_min_clearance_m.append(
                uf.chassis_ground_min_clearance_m if uf.chassis_ground_min_clearance_m is not None else np.nan
            )
            chassis_ground_effective_min_clearance_m.append(
                uf.chassis_ground_effective_min_clearance_m
                if uf.chassis_ground_effective_min_clearance_m is not None
                else np.nan
            )
            chassis_ground_clearance_m.append(
                uf.chassis_ground_clearance_m if uf.chassis_ground_clearance_m is not None else np.nan
            )
            chassis_ground_penetration_m.append(
                uf.chassis_ground_penetration_m if uf.chassis_ground_penetration_m is not None else np.nan
            )
            chassis_ground_contact.append(1 if uf.chassis_ground_contact else 0)
            wheel_grounded_count.append(
                int(uf.wheel_grounded_count if uf.wheel_grounded_count is not None else 0)
            )
            wheel_colliders_ready.append(1 if uf.wheel_colliders_ready else 0)
            force_fallback_active.append(1 if uf.force_fallback_active else 0)
            gt_data_available.append(uf.ground_truth_data_available)
            gt_reporter_enabled.append(uf.ground_truth_reporter_enabled)
            path_curvature_calc.append(uf.path_curvature_calculated)
            car_controller_modes.append(uf.car_controller_mode if uf.car_controller_mode else "unknown")
            av_control_enabled.append(uf.av_control_enabled)
            unity_frame_counts.append(uf.unity_frame_count if uf.unity_frame_count is not None else 0)
        
        if timestamps:
            current_size = self.h5_file["unity_feedback/timestamps"].shape[0]
            new_size = current_size + len(timestamps)
            
            # Resize all datasets
            for key in ["timestamps", "ground_truth_mode_active", "control_command_received",
                       "actual_steering_applied", "actual_throttle_applied", "actual_brake_applied",
                       "chassis_ground_min_clearance_m",
                       "chassis_ground_effective_min_clearance_m",
                       "chassis_ground_clearance_m",
                       "chassis_ground_penetration_m",
                       "chassis_ground_contact",
                       "wheel_grounded_count",
                       "wheel_colliders_ready",
                       "force_fallback_active",
                       "ground_truth_data_available", "ground_truth_reporter_enabled",
                       "path_curvature_calculated", "car_controller_mode", "av_control_enabled",
                       "unity_frame_count"]:
                self.h5_file[f"unity_feedback/{key}"].resize((new_size,))
            
            # Write data
            self.h5_file["unity_feedback/timestamps"][current_size:] = timestamps
            self.h5_file["unity_feedback/ground_truth_mode_active"][current_size:] = gt_mode_active
            self.h5_file["unity_feedback/control_command_received"][current_size:] = control_received
            self.h5_file["unity_feedback/actual_steering_applied"][current_size:] = actual_steerings
            self.h5_file["unity_feedback/actual_throttle_applied"][current_size:] = actual_throttles
            self.h5_file["unity_feedback/actual_brake_applied"][current_size:] = actual_brakes
            self.h5_file["unity_feedback/chassis_ground_min_clearance_m"][current_size:] = (
                np.array(chassis_ground_min_clearance_m, dtype=np.float32)
            )
            self.h5_file["unity_feedback/chassis_ground_effective_min_clearance_m"][current_size:] = (
                np.array(chassis_ground_effective_min_clearance_m, dtype=np.float32)
            )
            self.h5_file["unity_feedback/chassis_ground_clearance_m"][current_size:] = (
                np.array(chassis_ground_clearance_m, dtype=np.float32)
            )
            self.h5_file["unity_feedback/chassis_ground_penetration_m"][current_size:] = (
                np.array(chassis_ground_penetration_m, dtype=np.float32)
            )
            self.h5_file["unity_feedback/chassis_ground_contact"][current_size:] = np.array(
                chassis_ground_contact, dtype=np.int8
            )
            self.h5_file["unity_feedback/wheel_grounded_count"][current_size:] = np.array(
                wheel_grounded_count, dtype=np.int8
            )
            self.h5_file["unity_feedback/wheel_colliders_ready"][current_size:] = np.array(
                wheel_colliders_ready, dtype=np.int8
            )
            self.h5_file["unity_feedback/force_fallback_active"][current_size:] = np.array(
                force_fallback_active, dtype=np.int8
            )
            self.h5_file["unity_feedback/ground_truth_data_available"][current_size:] = gt_data_available
            self.h5_file["unity_feedback/ground_truth_reporter_enabled"][current_size:] = gt_reporter_enabled
            self.h5_file["unity_feedback/path_curvature_calculated"][current_size:] = path_curvature_calc
            self.h5_file["unity_feedback/car_controller_mode"][current_size:] = car_controller_modes
            self.h5_file["unity_feedback/av_control_enabled"][current_size:] = av_control_enabled
            self.h5_file["unity_feedback/unity_frame_count"][current_size:] = unity_frame_counts
    
    def set_control_trace_tail(self, client_json: str, unity_json: str):
        self._control_trace_tail = (client_json, unity_json)

    def close(self):
        """Close the recording file."""
        try:
            with self.frame_buffer_lock:
                self._native_observation_closed = True
            self.flush()
            self.flush_stop_event.set()
            # A timed join can return while HDF5 writes are still in flight.
            # Final metadata and close must wait for the writer to drain.
            self.flush_thread.join()
            if self._isolated_writer is not None:
                try:
                    self._isolated_writer.finish(
                        self.frame_count, self._native_observation_count,
                        failed=self._native_observation_error is not None)
                    # finish() requires matching child counts, closed HDF and a clean exit.
                    if self._native_observation_error is None:
                        from data.native_observations import ISOLATED_WRITER
                        self.metadata['recording_provenance']['native_recording_writer'] = dict(
                            policy=ISOLATED_WRITER, closed_frames=self.frame_count,
                            closed_packets=self._native_observation_count)
                except Exception as error:
                    self._native_observation_error = repr(error)
                self.metadata['isolated_writer_timing'] = self._collection_timing.finish()
                # Reopen only after the writer has exited, including on errors.
                self.h5_file = h5py.File(self.output_file, 'r+')
        except Exception as e:
            logger.error(f"Error during final flush: {e}", exc_info=True)
            raise
        
        for field, raw in zip(("tail_client_json", "tail_unity_json"), getattr(self, "_control_trace_tail", ("", ""))):
            if raw:
                dataset = self.h5_file["control_trace/" + field]
                dataset.resize((1,))
                dataset[0] = raw

        # The writer is drained before publishing the original queued-row clock.
        meter=getattr(self, '_recorded_physics_duration', None)
        if meter is not None:
            self.metadata.setdefault('recording_provenance', {})['duration_clock_evidence']=meter.snapshot()
        if self.native_observations_enabled:
            self.metadata.setdefault('recording_provenance', {})['native_observation_evidence'] = dict(
                received_packets=self._native_observation_count,
                stored_packets=len(self.h5_file['native_observations/packets_json']),
                writer_error=self._native_observation_error,
                capture_scope='decoded vehicle GET receipts during run, before stop cleanup')
        # Save metadata
        self.metadata["recording_end_time"] = datetime.now().isoformat()
        self.metadata["total_frames"] = self.frame_count
        
        try:
            metadata_str = json.dumps(self.metadata, indent=2)
            self.h5_file.attrs["metadata"] = metadata_str
        except Exception as e:
            logger.warning(f"Failed to save metadata: {e}")
        
        try:
            self.h5_file.close()
            print(f"Recording saved to: {self.output_file}")
        except Exception as e:
            logger.error(f"Error closing HDF5 file: {e}", exc_info=True)
            raise
        if self._native_observation_error is not None:
            raise RuntimeError('Native observation writer failed; original recording retained: '
                + self._native_observation_error)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
