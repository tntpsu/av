"""Direct Unity physics-clock provenance, separate from pose/control qualification."""
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class PhysicsClock:
    source_kind: str
    source_frame_id: int
    unity_frame_count: int
    simulation_time_s: float
    physics_time_s: float
    fixed_delta_time_s: float
    in_fixed_step: bool
    interpolation_mode: int
    direct_body_attachment: bool
    ground_truth_mode: bool
    body_is_kinematic: bool
    pose_clock_supported: bool


@dataclass(frozen=True)
class PhysicsClockResult:
    clock: PhysicsClock | None
    reason: str


def parse_physics_clock(value, *, expected_kind, expected_frame_id=None, expected_unity_frame_count=None):
    if not isinstance(value, str) or not value:
        return PhysicsClockResult(None, 'missing_clock')
    if len(value) > 8192:
        return PhysicsClockResult(None, 'clock_metadata_too_long')
    try:
        data = json.loads(value)
    except (ValueError, TypeError):
        return PhysicsClockResult(None, 'invalid_clock_json')
    if not isinstance(data, dict) or data.get('schema') != 'unity_physics_clock_v1':
        return PhysicsClockResult(None, 'unsupported_schema')
    if expected_kind not in ('camera', 'vehicle') or data.get('source_kind') != expected_kind:
        return PhysicsClockResult(None, 'source_kind_mismatch')
    for name in ['source_frame_id', 'unity_frame_count', 'interpolation_mode']:
        if type(data.get(name)) is not int:
            return PhysicsClockResult(None, 'invalid_clock_field:' + name)
    for name in ['in_fixed_step', 'direct_body_attachment', 'ground_truth_mode', 'body_is_kinematic', 'pose_clock_supported']:
        if type(data.get(name)) is not bool:
            return PhysicsClockResult(None, 'invalid_clock_field:' + name)
    for name in ['simulation_time_s', 'physics_time_s', 'fixed_delta_time_s']:
        if type(data.get(name)) not in (int, float) or not math.isfinite(data[name]):
            return PhysicsClockResult(None, 'invalid_clock_field:' + name)
    if (data['unity_frame_count'] < 0 or data['source_frame_id'] < (-1 if expected_kind != 'camera' else 0) or
            data['interpolation_mode'] not in (-1, 0, 1, 2) or not 0 < data['fixed_delta_time_s'] <= 1):
        return PhysicsClockResult(None, 'invalid_clock_range')
    if not 0 <= data['physics_time_s'] <= data['simulation_time_s'] + 1e-9:
        return PhysicsClockResult(None, 'invalid_clock_order')
    if expected_frame_id is not None and data['source_frame_id'] != expected_frame_id:
        return PhysicsClockResult(None, 'frame_identity_mismatch')
    if expected_unity_frame_count is not None and data['unity_frame_count'] != expected_unity_frame_count:
        return PhysicsClockResult(None, 'frame_count_mismatch')
    supported = (expected_kind in ('camera', 'vehicle') and data['direct_body_attachment'] and
                 data['interpolation_mode'] == 0 and not data['body_is_kinematic'] and
                 not data['ground_truth_mode'] and not data['in_fixed_step'])
    if data['pose_clock_supported'] != supported:
        return PhysicsClockResult(None, 'inconsistent_pose_support_flag')
    fields = {name: data[name] for name in PhysicsClock.__dataclass_fields__}
    return PhysicsClockResult(PhysicsClock(**fields), 'direct_pose_clock' if supported else 'pose_clock_unsupported')
