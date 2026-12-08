"""Explicit simulator-GNSS to analytic station adapter, with no lateral output.

The current simulator already supplies world-position localization assistance.
Native sampled-path arc distance is a different coordinate, including float
accumulation and off-centre chord projection effects. It cannot silently serve
as the analytic chart station used by this observer. This adapter exposes only
the prescribed source chart's scalar station, never measured lateral/body yaw.
"""
import math
import numpy as np
from perception.junction_state import StationObservation


def assisted_station(curve, planar_position, time_s, frame_id, *, sigma_m, uncertainty_model):
    p = np.asarray(planar_position, float)
    if p.shape != (2,) or not np.isfinite(p).all() or not math.isfinite(sigma_m) or sigma_m <= 0:
        raise ValueError('Explicit finite planar simulator-GNSS sample required')
    # Input precision must support the declared native/map measurement bound.
    # Large world coordinates cannot earn a millimetre claim from float32 data.
    quantization = float(np.linalg.norm(np.spacing(p.astype(np.float32)).astype(float)))
    if not math.isfinite(quantization) or quantization > sigma_m:
        raise ValueError('Native localization precision exceeds declared source uncertainty')
    ground = np.array([p[0], curve.frame(0).point[1], p[1]])
    station, _ = curve.project(ground, (0., curve.road.length_m))
    return StationObservation(float(time_s), frame_id, curve.road.id, station, sigma_m,
                              'assisted_gnss_map_station', uncertainty_model)
