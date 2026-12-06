"""Direct selected-camera simulation clock; historical missing data is unsupported.

Camera transport timestamps and coherent shadow packets are not substitutes
for a capture epoch bound to the image that was actually selected.
"""
from __future__ import annotations

import numpy as np

FIELDS = ('camera/capture_unity_time', 'camera/capture_unity_frame_count',
          'camera/capture_source_frame_id', 'camera/capture_clock_valid', 'camera/frame_ids')


def selected_camera_clock(recording):
    n = len(recording['camera/frame_ids']) if 'camera/frame_ids' in recording else 0
    empty = np.zeros(n, dtype=bool)
    result = {'supported': False, 'clock': 'selected_camera_unity_time', 'timestamps': None,
              'metadata_valid': empty.copy(), 'monotonic_valid': empty.copy(), 'image_available': empty.copy(),
              'observed_valid': empty.copy(), 'frames': n}
    missing = [name for name in FIELDS if name not in recording]
    if missing:
        return dict(result, reason='missing_direct_capture_fields', missing=missing)
    arrays = [np.asarray(recording[name][:]) for name in FIELDS]
    if any(array.ndim != 1 or len(array) != n for array in arrays):
        return dict(result, reason='capture_fields_not_frame_aligned', missing=[])
    times, unity_frames, source_ids, flags, selected_ids = arrays
    metadata_valid = ((flags == 1) & np.isfinite(times) & (times >= 0) &
                      np.isfinite(unity_frames) & np.isfinite(source_ids) & np.isfinite(selected_ids) &
                      (unity_frames >= 0) & (source_ids >= 0) & (source_ids == selected_ids) &
                      (np.floor(unity_frames) == unity_frames) & (np.floor(source_ids) == source_ids))
    monotonic = metadata_valid.copy()
    previous = None
    for i in np.flatnonzero(metadata_valid):
        if previous is not None and (times[i] <= times[previous] or unity_frames[i] <= unity_frames[previous] or source_ids[i] <= source_ids[previous]):
            monotonic[i] = False
        else:
            previous = int(i)
    if 'camera/image_is_placeholder' in recording:
        placeholders = np.asarray(recording['camera/image_is_placeholder'][:])
        if placeholders.ndim != 1 or len(placeholders) != n:
            return dict(result, reason='placeholder_mask_not_frame_aligned', missing=[])
        images = placeholders == 0
    else:
        images = np.zeros(n, dtype=bool)
    return dict(result, supported=True, reason='direct_capture_provenance', missing=[], timestamps=times.astype(float),
                metadata_valid=metadata_valid, monotonic_valid=monotonic, image_available=images,
                observed_valid=monotonic & images,
                metadata_valid_frames=int(metadata_valid.sum()), monotonic_valid_frames=int(monotonic.sum()),
                observed_valid_frames=int((monotonic & images).sum()))


def direct_physics_clock(recording, stream='camera'):
    """Read exact recorded physics epochs; never infer them from a render stamp."""
    from physics_clock_contract import parse_physics_clock
    if stream not in ('camera', 'vehicle'):
        raise ValueError('Physics clock stream must be camera or vehicle')
    frame_field = 'camera/frame_ids' if stream == 'camera' else 'vehicle/unity_frame_count'
    n = len(recording[frame_field]) if frame_field in recording else 0
    no = np.zeros(n, dtype=bool)
    result = {'supported': False, 'stream': stream, 'clock': 'direct_unity_physics', 'frames': n,
              'timestamps': None, 'simulation_timestamps': None, 'fixed_delta_s': None,
              'metadata_valid': no.copy(), 'monotonic_valid': no.copy(), 'pose_supported': no.copy(),
              'observed_valid': no.copy(), 'duplicate_pose': no.copy(), 'reasons': []}
    field = stream + '/physics_clock_json'
    fields = [field, frame_field] + (['camera/capture_source_frame_id', 'camera/capture_unity_frame_count'] if stream == 'camera' else [])
    missing = [name for name in fields if name not in recording]
    if missing:
        return dict(result, reason='missing_direct_physics_clock_fields', missing=missing)
    arrays = [np.asarray(recording[name][:]) for name in fields]
    if any(a.ndim != 1 or len(a) != n for a in arrays):
        return dict(result, reason='physics_clock_fields_not_frame_aligned', missing=[])
    raw, frames = arrays[:2]
    times, simulation, steps = [np.full(n, np.nan) for _ in range(3)]
    metadata, supported, monotonic, duplicate = [no.copy() for _ in range(4)]
    reasons = []
    previous = None
    for i, value in enumerate(raw):
        if isinstance(value, bytes):
            try:
                value = value.decode('utf-8')
            except UnicodeError:
                value = ''
        if (not np.isfinite(frames[i]) or frames[i] < 0 or int(frames[i]) != frames[i] or
                stream == 'camera' and (arrays[2][i] != frames[i])):
            reasons.append('independent_frame_identity_missing_or_mismatched')
            continue
        parsed = parse_physics_clock(value, expected_kind=stream,
                                     expected_frame_id=int(frames[i]) if stream == 'camera' else None,
                                     expected_unity_frame_count=int(frames[i]) if stream == 'vehicle' else arrays[3][i])
        reasons.append(parsed.reason)
        if parsed.clock is None:
            continue
        clock = parsed.clock
        times[i], simulation[i], steps[i] = clock.physics_time_s, clock.simulation_time_s, clock.fixed_delta_time_s
        metadata[i], supported[i] = True, clock.pose_clock_supported
        if previous is not None and (times[i] < times[previous] or simulation[i] < simulation[previous] or frames[i] < frames[previous] or
                stream == 'camera' and (frames[i] <= frames[previous] or simulation[i] <= simulation[previous])):
            reasons[-1] = 'nonmonotonic_direct_physics_clock'
            continue
        duplicate[i] = previous is not None and times[i] == times[previous]
        monotonic[i] = True
        previous = i
    images = np.ones(n, dtype=bool)
    if stream == 'camera':
        if 'camera/image_is_placeholder' not in recording:
            images = no.copy()
        else:
            mask = np.asarray(recording['camera/image_is_placeholder'][:])
            if mask.ndim != 1 or len(mask) != n:
                return dict(result, reason='placeholder_mask_not_frame_aligned', missing=[])
            images = mask == 0
    observed = monotonic & supported & images
    return dict(result, supported=True, reason='direct_physics_clock_provenance', missing=[],
                timestamps=times, simulation_timestamps=simulation, fixed_delta_s=steps,
                metadata_valid=metadata, monotonic_valid=monotonic, pose_supported=supported,
                duplicate_pose=duplicate, image_available=images, observed_valid=observed, reasons=reasons,
                metadata_valid_frames=int(metadata.sum()), monotonic_valid_frames=int(monotonic.sum()),
                pose_supported_frames=int(supported.sum()), observed_valid_frames=int(observed.sum()))
