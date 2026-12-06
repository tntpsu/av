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
