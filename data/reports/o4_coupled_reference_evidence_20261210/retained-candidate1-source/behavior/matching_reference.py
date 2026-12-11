"""Offline continuation of the production yield owner's commit/matching ramp."""
from behavior.exit_yield import ExitYieldPlanner
from behavior.maneuver_assessment import SpeedKnot, SpeedRamp, finite
from behavior.lane_change import PREDICT_DT_S, PREDICT_HORIZON_S


def matching_reference(
    cfg,
    *,
    cap_mps,
    cap_accel_mps2,
    match_mps,
    reference_accel_mps2,
    reference_jerk_mps3,
    horizon_s=PREDICT_HORIZON_S,
    dt=PREDICT_DT_S
):
    """Use a private owner with the recorded reference state, never a live owner.

    This is the yield proposal before stronger future ACC/stop/speed caps.
    Match speed is frozen from the current selected actor, not future data.
    """
    finite(cap_mps, 0)
    finite(cap_accel_mps2)
    finite(match_mps, 0)
    finite(horizon_s, 0)
    finite(dt, 0)
    if min(dt, horizon_s) <= 0:
        raise ValueError("Positive forecast horizon and integration step required")
    p = ExitYieldPlanner(
        cfg, reference_accel_mps2=reference_accel_mps2, reference_jerk_mps3=reference_jerk_mps3
    )
    if abs(cap_accel_mps2) > p.accel + 1e-9:
        raise ValueError("Reference state exceeds production acceleration domain")
    p.cap, p.cap_accel = float(cap_mps), float(cap_accel_mps2)
    knots = [SpeedKnot(0.0, p.cap, p.cap_accel)]
    t = 0.0
    while t < horizon_s - 1e-9:
        step = min(dt, horizon_s - t)
        p._slew(match_mps, step)
        t += step
        knots.append(SpeedKnot(t, p.cap, p.cap_accel))
    return SpeedRamp(tuple(knots))
