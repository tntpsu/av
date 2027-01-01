"""Model-independent longitudinal separation for a controlled experiment.

This is a geometric prerequisite, not driving authority. The caller must prove
the supplied speed boxes against the actual native plant for the entire
maneuver/recovery horizon, bind current sources and geometry, and retain the
existing maneuver and recovery checks. Response hypotheses never enter here.
All actors are retained, irrespective of their lane or apparent cooperation.
"""
from dataclasses import dataclass
import math


def _number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError('Finite nonnegative physical bound required: '+name)
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError('Physical bound arithmetic overflow: '+name) from error
    if (not math.isfinite(result) or result < 0 or positive and result == 0
            or type(value) is int and result != value):
        raise ValueError('Finite nonnegative physical bound required: '+name)
    return result


def _up(value):
    result = math.nextafter(value, math.inf)
    if not math.isfinite(result):
        raise ValueError('Physical bound arithmetic overflow')
    return result


def _down(value):
    result = math.nextafter(value, -math.inf)
    if not math.isfinite(result):
        raise ValueError('Physical bound arithmetic overflow')
    return result


@dataclass(frozen=True)
class SpeedBox:
    """Bounds on actual motion throughout the horizon, not requested speed."""
    minimum_mps: float
    maximum_mps: float

    def __post_init__(self):
        minimum = _number(self.minimum_mps, 'minimum speed')
        maximum = _number(self.maximum_mps, 'maximum speed')
        if maximum < minimum:
            raise ValueError('Physical speed interval is reversed')
        object.__setattr__(self, 'minimum_mps', minimum)
        object.__setattr__(self, 'maximum_mps', maximum)


@dataclass(frozen=True)
class BodyBox:
    length_m: float
    width_m: float
    station_error_m: float

    def __post_init__(self):
        object.__setattr__(self, 'length_m', _number(self.length_m, 'body length', positive=True))
        object.__setattr__(self, 'width_m', _number(self.width_m, 'body width', positive=True))
        object.__setattr__(self, 'station_error_m', _number(self.station_error_m, 'station error'))

    @property
    def longitudinal_radius_m(self):
        # A circumscribed disk covers every heading during departure/return.
        # Round outward; a one-ULP arithmetic error cannot certify contact.
        return _up(math.hypot(self.length_m, self.width_m) / 2)


@dataclass(frozen=True)
class BoundedBody:
    id: str
    station_m: float
    observed_speed_mps: float
    speed: SpeedBox
    body: BodyBox

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError('Stable body identity required')
        object.__setattr__(self, 'station_m', _number(self.station_m, 'station'))
        current = _number(self.observed_speed_mps, 'observed speed')
        if type(self.speed) is not SpeedBox or type(self.body) is not BodyBox:
            raise ValueError('Explicit immutable physical speed/body bounds required')
        if not self.speed.minimum_mps <= current <= self.speed.maximum_mps:
            raise ValueError('Current motion is outside the physical speed box')
        object.__setattr__(self, 'observed_speed_mps', current)


def assess_separation(own, actors, *, actor_ids, horizon_s):
    """Enclose all continuous-time motion for supplied same-direction boxes.

    On a straight road, any two rectangular bodies are disjoint if their
    longitudinal disk projections are separated. The smallest possible center
    gap lies at an endpoint: the closing rate is bounded by the relevant speed
    interval endpoints. Include the entire declared recovery/continuation
    horizon, not just lane-entry time. No temporal samples, future scripts,
    response preferences or selected favorable branches are consulted.
    """
    horizon = _number(horizon_s, 'complete maneuver/recovery horizon', positive=True)
    if type(own) is not BoundedBody or type(actors) is not tuple or not actors:
        raise ValueError('Complete immutable physical body registry required')
    if (type(actor_ids) is not tuple or not actor_ids
            or any(not isinstance(k, str) or not k for k in actor_ids)
            or len(set(actor_ids)) != len(actor_ids)
            or own.id in actor_ids or any(type(a) is not BoundedBody for a in actors)
            or tuple(a.id for a in actors) != actor_ids):
        raise ValueError('Complete ordered stable actor registry required')
    results = []
    for actor in actors:
        delta = actor.station_m-own.station_m
        ahead = delta >= 0
        initial_gap = _down(abs(delta))
        error = _up(own.body.station_error_m+actor.body.station_error_m)
        radius = _up(own.body.longitudinal_radius_m+actor.body.longitudinal_radius_m)
        required = _up(radius+error)
        closing = (own.speed.maximum_mps-actor.speed.minimum_mps if ahead
                   else actor.speed.maximum_mps-own.speed.minimum_mps)
        maximum_closing = max(0., _up(closing))
        travel = _up(maximum_closing*horizon)
        minimum_gap = _down(initial_gap-travel)
        clearance = _down(minimum_gap-required)
        results.append(dict(id=actor.id, initial_relative_role=1 if ahead else -1,
                            initial_center_gap_lower_m=initial_gap,
                            maximum_closing_rate_mps=maximum_closing,
                            required_center_gap_m=required,
                            required_initial_center_gap_upper_m=_up(required+travel),
                            minimum_center_gap_lower_m=minimum_gap,
                            minimum_body_clearance_lower_m=clearance,
                            separated=clearance > 0))
    return dict(schema='characterization_separation_prerequisite_v1',
                state='kinematically_separated' if all(r['separated'] for r in results) else 'not_certified',
                actors=results, horizon_s=horizon, command_authority=False,
                native_speed_bounds_verified=False, source_and_geometry_admission_verified=False,
                independent_model_qualification=False,
                scope='conditional straight-road geometric prerequisite; not maneuver admission')
