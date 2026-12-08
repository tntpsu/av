"""Camera-bound current-state error tubes for advisory ideal-profile forecasts."""
from dataclasses import dataclass, asdict
import math

import numpy as np

from av_stack.merge_shadow import number
from perception.junction_state import covariance


def trig_range(lo, hi, *, sine=False):
    function = math.sin if sine else math.cos
    shift = math.pi / 2 if sine else 0.0
    points = [lo, hi]
    first = math.ceil((lo - shift) / math.pi)
    last = math.floor((hi - shift) / math.pi)
    if last - first > 1000:
        return -1.0, 1.0
    points += [shift + i * math.pi for i in range(first, last + 1)]
    values = [function(x) for x in points]
    return min(values), max(values)


@dataclass(frozen=True)
class CameraMergeEnvelope:
    time_s: float
    observation_time_s: float
    observation_frame_id: int
    road_id: str
    source_lane: int
    mean: tuple
    covariance: tuple
    station_uncertainty_m: float
    speed_mps: float
    speed_uncertainty_mps: float
    footprint_radius_m: float
    lateral_body_extent_m: float
    course_interval_rad: tuple
    uncertainty_model: str = "camera_current_3sigma_ideal_profile"

    def as_record(self):
        return dict(
            **asdict(self),
            command_authority=False,
            physical_merge_qualified=False,
            confidence_region="coordinate_three_sigma_box_contains_current_covariance_contour",
            forecast_assumptions=[
                "ideal nominal speed profile",
                "frozen current projection-error tube",
                "constant-velocity traffic",
                "future tracking/process uncertainty unqualified",
            ],
        )


def camera_envelope(
    feedback,
    network,
    *,
    speed_mps,
    body_bounds_m,
    gravity_up_body,
    max_age_s,
    map_margin_m,
    forecast_speed_ceiling_mps=None,
):
    """Consumes camera mean/covariance and scalar own sensors; no truth pose input."""
    if (
        not isinstance(feedback, dict)
        or feedback.get("schema_version") != "camera_lane_estimate_v1"
    ):
        raise ValueError("Explicit recorded camera estimate required")
    if (
        feedback.get("effective_source") != "camera_lane_map_context"
        or feedback.get("local_candidate_eligible") is not True
    ):
        raise ValueError("Camera source is not eligible")
    state = feedback.get("state") or {}
    if (
        state.get("capture_alignment_verified") is not True
        or state.get("clearance_budget_met") is not True
    ):
        raise ValueError("Camera capture/uncertainty contract unavailable")
    for key, ceiling in (
        ("position_bound_3sigma_m", 0.10),
        ("heading_displacement_bound_3sigma_m", 0.10),
        ("clearance_with_delivery_3sigma_m", 0.30),
        ("delivery_uncertainty_m", 0.05),
    ):
        if number(feedback.get(key), key, 0) > ceiling:
            raise ValueError("Camera exceeds existing physical allocation")
    time = number(feedback.get("input_physics_time_s"), "camera own epoch", 0)
    image_time = number(feedback.get("observation_time_s"), "original image epoch", 0)
    image_id = feedback.get("observation_frame_id")
    if (
        type(image_id) is not int
        or image_id < 0
        or not 0 <= time - image_time <= max_age_s
        or state.get("time_s") != time
        or state.get("observation_frame_id") != image_id
        or state.get("observation_time_s") != image_time
    ):
        raise ValueError("Camera image/own epochs disagree or are stale/future")
    road_id = feedback.get("road_id")
    if (
        road_id != network.topology.root_road_id
        or feedback.get("observation_chart_road_id") != road_id
    ):
        raise ValueError("Native shadow currently requires the root camera chart")
    mean = np.asarray([number(v, "camera mean") for v in feedback.get("mean", [])], dtype=float)
    p = covariance(
        [[number(v, "camera covariance") for v in row] for row in feedback.get("covariance", [])]
    )
    if mean.shape != (4,) or not np.isfinite(mean).all():
        raise ValueError("Full joint camera mean required")
    speed = number(speed_mps, "simulated scalar horizontal speed", 0)
    if speed < 2 or state.get("course_observable") is not True:
        raise ValueError("Moving camera course is unavailable")
    radii = 3 * np.sqrt(np.maximum(0.0, np.diag(p)))
    if not math.isclose(
        float(radii[1]), feedback["position_bound_3sigma_m"], rel_tol=1e-8, abs_tol=1e-12
    ):
        raise ValueError("Camera covariance and reported position bound disagree")
    for key, value in (
        ("road_offset_right_m", mean[1]),
        ("lateral_velocity_body_left_mps", mean[3]),
    ):
        if not math.isclose(number(state.get(key), key), float(value), rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("Camera state and joint mean disagree")
    if abs(mean[3]) + radii[3] >= speed:
        raise ValueError("Camera lateral velocity contour exceeds own speed")
    curve = network.curves[road_id]
    frame = curve.frame(float(mean[0]))
    if frame.curvature_left_per_m != 0:
        raise ValueError("Native uncertainty shadow requires the straight corridor")
    body = np.asarray(body_bounds_m, dtype=float)
    gravity = np.asarray(gravity_up_body, dtype=float)
    if (
        body.shape != (3,)
        or gravity.shape != (3,)
        or not np.isfinite(body).all()
        or not np.isfinite(gravity).all()
        or np.any(body <= 0)
        or abs(np.linalg.norm(gravity) - 1) > 0.01
    ):
        raise ValueError("Finite collider envelope and yaw-free gravity required")
    yaw = mean[2] - frame.heading_right_rad
    yaw_lo, yaw_hi = yaw - radii[2], yaw + radii[2]
    sin_lo, sin_hi = trig_range(yaw_lo, yaw_hi, sine=True)
    tilt = math.hypot(gravity[0], gravity[2]) / np.linalg.norm(gravity)
    extent = body[0] + body[2] * max(abs(sin_lo), abs(sin_hi)) + body[1] * tilt
    lane_candidates = []
    for index, (_, (center, width)) in enumerate(
        curve.road.section(float(mean[0])).layout(float(mean[0])).items()
    ):
        if (
            abs(mean[1] - center)
            + radii[1]
            + extent
            + map_margin_m
            + feedback["delivery_uncertainty_m"]
            <= width / 2
        ):
            lane_candidates.append(index)
    if len(lane_candidates) != 1:
        raise ValueError("Camera body contour does not fit one source lane")
    lo = yaw_lo - math.asin((mean[3] + radii[3]) / speed)
    hi = yaw_hi - math.asin((mean[3] - radii[3]) / speed)
    cmin, cmax = trig_range(lo, hi)
    if cmin <= 0:
        raise ValueError("Camera course contour is not wholly forward")
    nominal = speed * math.cos(yaw - math.asin(mean[3] / speed))
    ceiling = (
        speed
        if forecast_speed_ceiling_mps is None
        else max(speed, number(forecast_speed_ceiling_mps, "forecast speed ceiling", 0))
    )
    # |cos(a+b)-cos(a)| <= |b| at every planned path heading.
    speed_bound = max(
        max(nominal - speed * cmin, speed * cmax - nominal), ceiling * max(abs(lo), abs(hi))
    )
    speed_bound += float(abs(np.spacing(np.float32(speed))))
    return CameraMergeEnvelope(
        time,
        image_time,
        image_id,
        road_id,
        lane_candidates[0],
        tuple(map(float, mean)),
        tuple(tuple(map(float, row)) for row in p),
        float(radii[0]),
        float(nominal),
        float(speed_bound),
        float(np.linalg.norm(body)),
        float(extent),
        (float(lo), float(hi)),
    )
