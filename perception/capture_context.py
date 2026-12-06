"""Causal, explicitly map-assisted context for an image capture epoch.

This research adapter does not supply a control-qualified reference. Map
localization and held gravity remain declared simulation assistance.
"""
from dataclasses import dataclass

import numpy as np


class StationMap:
    def __init__(self, points, surface_stations):
        self.points = np.asarray(points, dtype=float)
        self.surface = np.asarray(surface_stations, dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) < 2 or
                self.surface.shape != (len(self.points),) or
                not np.isfinite(self.points).all() or not np.isfinite(self.surface).all()):
            raise ValueError('Invalid static station map')
        delta = np.diff(self.points, axis=0)
        horizontal = np.linalg.norm(delta[:, [0, 2]], axis=1)
        if (self.surface[0] != 0 or np.any(horizontal <= 0) or
                not np.allclose(np.diff(self.surface), np.linalg.norm(delta, axis=1), atol=1e-6)):
            raise ValueError('Surface stations must be cumulative 3D distances with nonzero plan-view segments')
        self.plan = np.r_[0., np.cumsum(horizontal)]

    def to_surface(self, station_plan_m):
        station = np.asarray(station_plan_m, dtype=float)
        if not np.isfinite(station).all() or np.any((station < 0) | (station > self.plan[-1])):
            raise ValueError('Plan-view station outside static map')
        return np.interp(station, self.plan, self.surface)

    def to_plan(self, station_surface_m):
        station = np.asarray(station_surface_m, dtype=float)
        if not np.isfinite(station).all() or np.any((station < 0) | (station > self.surface[-1])):
            raise ValueError('Surface station outside static map')
        return np.interp(station, self.surface, self.plan)

    def frame(self, station_plan_m):
        surface = float(self.to_surface(station_plan_m))
        i = int(np.clip(np.searchsorted(self.plan, station_plan_m, side='right'), 1, len(self.plan) - 1))
        delta = self.points[i] - self.points[i - 1]
        horizontal = float(np.hypot(delta[0], delta[2]))
        fraction = (surface - self.surface[i - 1]) / (self.surface[i] - self.surface[i - 1])
        center = self.points[i - 1] + fraction * delta
        right = np.array([delta[2], 0., -delta[0]]) / horizontal
        return center, right, float(delta[1] / horizontal)


@dataclass(frozen=True)
class SensorAnchor:
    time_s: float
    station_plan_m: float
    speed_3d_mps: float
    gravity_up_body: tuple[float, float, float]
    planned_lane: int
    row: int


@dataclass(frozen=True)
class CaptureContext:
    capture_time_s: float
    sensor_time_s: float
    sensor_row: int
    sensor_hold_age_s: float
    station_plan_m: float
    station_surface_m: float
    planned_lane: int
    gravity_up_body: tuple[float, float, float]
    pose_phase_uncertainty_s: float = .02
    qualified_for_control: bool = False


def align_capture(anchor: SensorAnchor, capture_time_s: float, station_map: StationMap, *, max_hold_s=.2):
    age = capture_time_s - anchor.time_s
    gravity = np.asarray(anchor.gravity_up_body, dtype=float)
    if (not np.isfinite([capture_time_s, anchor.time_s, anchor.speed_3d_mps, max_hold_s]).all() or
            not 0 <= age <= max_hold_s or max_hold_s <= 0 or anchor.speed_3d_mps < 0 or
            gravity.shape != (3,) or not np.isfinite(gravity).all() or abs(np.linalg.norm(gravity) - 1) > .01):
        raise ValueError('Capture context requires a recent causal sensor anchor and unit gravity')
    _, _, grade = station_map.frame(anchor.station_plan_m)
    horizontal_speed = anchor.speed_3d_mps / np.sqrt(1 + grade ** 2)
    # A declared map-aligned hold, not a measured course/offset correction.
    station = anchor.station_plan_m + horizontal_speed * age
    return CaptureContext(float(capture_time_s), anchor.time_s, anchor.row, float(age), float(station),
                          float(station_map.to_surface(station)), anchor.planned_lane, tuple(gravity))
