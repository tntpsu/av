"""Lossless per-actor diagnostics, independent of the four-lane traffic table."""
import numpy as np


ACTOR_FIELDS = tuple(
    "traffic_actor_" + suffix
    for suffix in (
        "reaction",
        "speed_mps",
        "desired_speed_mps",
        "idm_accel_mps2",
        "leader_gap_m",
        "leader_kind",
        "station_m",
    )
)


def actor_array(value):
    """Missing/malformed is unknown; an explicit empty native array stays empty."""
    if value is None:
        return None
    try:
        a = np.asarray(value, dtype=np.float32)
    except (ValueError, TypeError, OverflowError):
        return None
    return a.copy() if a.ndim == 1 and np.isfinite(a).all() else None


def create_actor_datasets(group):
    group.attrs["traffic_actor_schema_version"] = "complete_arrays_v2"
    for name in ACTOR_FIELDS:
        group.create_dataset(
            name, shape=(0, 4), maxshape=(None, None), dtype=np.float32, fillvalue=-1
        )
    group.create_dataset(
        "traffic_actor_count", shape=(0,), maxshape=(None,), dtype=np.int32, fillvalue=-1
    )


def snapshot_count(row):
    if any(row[name] is None for name in ACTOR_FIELDS):
        return -1
    lengths = {len(row[name]) for name in ACTOR_FIELDS}
    if len(lengths) != 1:
        return -1
    count = lengths.pop()
    # Recognize historical all-field padding without dropping any stored values.
    while count and all(row[name][count - 1] == -1 for name in ACTOR_FIELDS):
        count -= 1
    return count


def write_actor_batch(group, columns, start):
    n = len(columns[ACTOR_FIELDS[0]])
    if any(len(columns[name]) != n for name in ACTOR_FIELDS):
        raise ValueError("Actor diagnostics batch is not row-aligned")
    rows = [{name: actor_array(columns[name][i]) for name in ACTOR_FIELDS} for i in range(n)]
    width = max(
        [4, group[ACTOR_FIELDS[0]].shape[1]]
        + [len(a) for row in rows for a in row.values() if a is not None]
    )
    for name in ACTOR_FIELDS:
        dataset = group[name]
        dataset.resize((start + n, width))
        values = np.full((n, width), -1.0, dtype=np.float32)
        for i, row in enumerate(rows):
            if row[name] is not None:
                values[i, : len(row[name])] = row[name]
        dataset[start:] = values
    counts = group["traffic_actor_count"]
    counts.resize((start + n,))
    counts[start:] = [snapshot_count(row) for row in rows]
