"""Native body recording for independent grading; never a control input.

The historical vehicle/velocity column is a forward-speed placeholder. It does
not establish a world velocity. This packet retains the actual raw bridge body
vector with the same original pose and direct clock, without a derived fallback.
"""
import json
import math

import numpy as np

from physics_clock_contract import parse_physics_clock

SCHEMA = 'recorded_native_body_motion_v1'
SOURCE = 'raw_bridge_vehicle_body_world'
KEYS = frozenset(('schema', 'source', 'unity_frame_count', 'physics_clock_json',
                  'position_m', 'rotation_xyzw', 'world_velocity_mps', 'speed_mps'))


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite original native body number required')
    return value


def _vector(value, count):
    if type(value) is not list or len(value) != count:
        raise ValueError('Complete original native body vector required')
    return [_number(v) for v in value]


def _checked(packet):
    if (type(packet) is not dict or set(packet) != KEYS
            or packet.get('schema') != SCHEMA or packet.get('source') != SOURCE):
        raise ValueError('Original raw bridge native body packet required; legacy velocity is unsupported')
    frame = packet['unity_frame_count']
    if type(frame) is not int or frame < 0:
        raise ValueError('Original native body frame required')
    clock = parse_physics_clock(packet['physics_clock_json'], expected_kind='vehicle',
                                expected_unity_frame_count=frame)
    if clock.clock is None or not clock.clock.pose_clock_supported:
        raise ValueError('Direct original native body clock required: ' + clock.reason)
    _vector(packet['position_m'], 3)
    _vector(packet['rotation_xyzw'], 4)
    _vector(packet['world_velocity_mps'], 3)
    if _number(packet['speed_mps']) < 0:
        raise ValueError('Original native body speed required')
    return clock.clock


def capture(raw):
    """Called only with the raw recorded bridge packet after command production."""
    try:
        packet = dict(schema=SCHEMA, source=SOURCE,
            unity_frame_count=raw['unityFrameCount'], physics_clock_json=raw['physicsClockJson'],
            position_m=[raw['position'][axis] for axis in 'xyz'],
            rotation_xyzw=[raw['rotation'][axis] for axis in 'xyzw'],
            world_velocity_mps=[raw['velocity'][axis] for axis in 'xyz'], speed_mps=raw['speed'])
        _checked(packet)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        packet = dict(schema=SCHEMA, source='unavailable', reason=str(error))
    return json.dumps(packet, separators=(',', ':'), allow_nan=False)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate native body source key')
        result[key] = value
    return result


def read_world_velocities(f, times, frames, positions, rotations):
    """Bind original body vectors to independently recorded same-row pose/clocks."""
    field = 'vehicle/native_body_motion_json'
    if field not in f or len(f[field]) != len(times):
        raise ValueError('Complete recorded native body motion required; legacy velocity is unsupported')
    clocks = f['vehicle/physics_clock_json'].asstr()[:]
    speeds = f['vehicle/speed'][:]
    if len(clocks) != len(times) or len(speeds) != len(times):
        raise ValueError('Original native body rows must align')
    result = []
    for i, raw in enumerate(f[field].asstr()[:]):
        packet = json.loads(raw, object_pairs_hook=_unique)
        clock = _checked(packet)
        # Body fields are native binary32 quantities in the existing table.
        # Compare their recorded representation, without rounding a clock or
        # reconstructing a world vector from the scalar speed/legacy column.
        if (packet['unity_frame_count'] != int(frames[i]) or clock.physics_time_s != times[i]
                or packet['physics_clock_json'] != clocks[i]
                or not np.array_equal(np.asarray(packet['position_m'], np.float32), np.asarray(positions[i], np.float32))
                or not np.array_equal(np.asarray(packet['rotation_xyzw'], np.float32), np.asarray(rotations[i], np.float32))
                or np.float32(packet['speed_mps']) != np.float32(speeds[i])):
            raise ValueError('Native body packet differs from original same-row pose/speed/clock')
        result.append(packet['world_velocity_mps'])
    return np.asarray(result, dtype=float)
