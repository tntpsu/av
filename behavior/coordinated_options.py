"""Assess crossing, continuation and reachable recovery with the same owners."""
from dataclasses import asdict, replace

from av_stack.lane_change_reference import TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_assessment import assess, DepartureAssessment
from behavior.coordinated_prediction import rollout
from behavior.lane_change import abort_reachable, change_duration_s


def assessment_arguments(job, *, envelope, lateral_bound_m, deadline_station_m, crossing_permitted):
    observation = job['input']
    return dict(envelope=envelope, cfg=job['owners']['lane_cfg'],
        lane_count=observation.lane_count, lane_width_m=observation.lane_width_m,
        lateral_bound_m=lateral_bound_m, deadline_station_m=deadline_station_m,
        crossing_permitted=crossing_permitted, source_verified=True,
        free_flow_mps=observation.free_flow_mps, straight_road=True,
        response_domain=(job['owners']['driver_response'].seed.domain
            if job['owners'].get('driver_response') is not None else None))


def initial_recovery(job, arguments, *, horizon_s=None):
    """The original independent origin hold, from the supplied immutable job."""
    observation, owners = job['input'], job['owners']
    center = lane_center_offset(observation.origin_lane, observation.lane_count,
                                observation.lane_width_m)
    back = replace(observation.path, y0=center, y1=center,
        from_lane=observation.origin_lane, to_lane=observation.origin_lane,
        slope0=0.0, curv0=0.0)
    recovery_input = replace(observation, path=back, origin_lane=back.from_lane,
                             target_lane=back.to_lane)
    recovery_owners = dict(owners)
    if recovery_owners.get('yield_observation') is not None:
        recovery_owners['yield_observation'] = replace(
            recovery_owners['yield_observation'], finished=True)
    response = recovery_owners.get('driver_response')
    if response is not None:
        recovery_owners['driver_response'] = response.for_recovery()
    prediction = rollout(recovery_input, **recovery_owners, horizon_s=horizon_s)
    prediction.update(path=asdict(back), role='counterfactual_recovery')
    assessment = assess(prediction=prediction, path=back, recovery=True,
        existing_acc_hold=recovery_owners.get('yield_observation') is not None,
        **arguments)
    return dict(assessment=assessment, prediction=prediction, kind='origin_hold_cancel',
                horizon_s=prediction['trace'][-1]['time_s'])


def initial_departure(job, arguments):
    """The original exact live departure assessment, on one private input."""
    incremental = DepartureAssessment(path=job['input'].path, **arguments)
    prediction = rollout(job['input'], **job['owners'], stop_after_interval=incremental.interval)
    return dict(assessment=incremental.finish(), prediction=prediction,
                horizon_s=prediction['trace'][-1]['time_s'])


def evaluate(
    job,
    *,
    envelope,
    lateral_bound_m,
    deadline_station_m,
    crossing_permitted,
    continuation=False,
    prediction=None,
    skip_blocked_recovery=False,
    recovery_provider=None,
):
    """Assess one current snapshot without stepping any live owner.

    Before departure the fallback is a bounded origin hold/cancel. During a
    change it is the production two-phase return, only when reachable. The
    existing live commitment/recovery owner still makes the execution decision.
    An optional provider resolves the independent hold for this exact job;
    diagnostic callers retain the original full synchronous calculation.
    """
    observation, owners = job["input"], job["owners"]
    cfg = owners["lane_cfg"]
    path = observation.path
    arguments = assessment_arguments(job, envelope=envelope,
        lateral_bound_m=lateral_bound_m, deadline_station_m=deadline_station_m,
        crossing_permitted=crossing_permitted)
    if (prediction is None and skip_blocked_recovery and not continuation
            and not isinstance(path, TwoPhaseReturnPath)):
        departure = initial_departure(job, arguments)
        primary, primary_assessment = departure['prediction'], departure['assessment']
    else:
        primary = rollout(observation, **owners) if prediction is None else prediction
        primary_assessment = assess(
            prediction=primary,
            path=path,
            **arguments,
            recovery=isinstance(path, TwoPhaseReturnPath),
            continuation=continuation,
        )
    # A blocked departure cannot authorize motion. Live admission need not
    # calculate an unused recovery for it; diagnostic callers retain both.
    if skip_blocked_recovery and primary_assessment["result"] == "blocked":
        return dict(
            primary=primary_assessment,
            recovery=None,
            recovery_kind="not_evaluated_primary_blocked",
            prediction=primary,
        )
    if isinstance(path, TwoPhaseReturnPath):
        return dict(
            primary=primary_assessment,
            recovery=primary_assessment,
            recovery_kind="executed_two_phase_return",
            prediction=primary,
        )
    if not continuation:
        horizon = primary['trace'][-1]['time_s']
        hold = (initial_recovery(job, arguments, horizon_s=horizon)
                if recovery_provider is None else recovery_provider(job, arguments, horizon))
        result = dict(primary=primary_assessment, recovery=hold['assessment'],
            recovery_kind=hold['kind'], prediction=primary)
        if hold.get('prediction') is not None:
            result['recovery_prediction'] = hold['prediction']
        if hold.get('delivery') is not None:
            result['recovery_delivery'] = hold['delivery']
        return result
    else:
        center = lane_center_offset(
            path.from_lane, observation.lane_count, observation.lane_width_m
        )
        _, remaining = change_duration_s(cfg, observation.lane_width_m, observation.speed_mps, None)
        reachable, clearance, turnaround, back = abort_reachable(
            cfg,
            path,
            observation.station_m,
            center,
            path.from_lane,
            observation.lane_width_m,
            max(observation.speed_mps, path.design_speed_mps),
            remaining,
            t=observation.time_s,
        )
        if not reachable or path.progress(observation.station_m) >= cfg.abort_progress_max:
            return dict(
                primary=primary_assessment,
                recovery=None,
                recovery_kind="outside_existing_reachable_set",
                prediction=primary,
                recovery_clearance_m=clearance,
                turnaround_offset_m=turnaround,
            )
        kind = "reachable_two_phase_return"
    recovery_input = replace(
        observation, path=back, origin_lane=back.from_lane, target_lane=back.to_lane
    )
    recovery_owners = dict(owners)
    if recovery_owners.get("yield_observation") is not None:
        recovery_owners["yield_observation"] = replace(
            recovery_owners["yield_observation"], finished=True
        )
    response = recovery_owners.get('driver_response')
    if response is not None:
        recovery_owners['driver_response'] = response.for_recovery()
    recovery = rollout(recovery_input, **recovery_owners, horizon_s=primary["trace"][-1]["time_s"])
    recovery.update(path=asdict(back), role="counterfactual_recovery")
    recovery_assessment = assess(
        prediction=recovery,
        path=back,
        recovery=True,
        existing_acc_hold=kind == "origin_hold_cancel"
        and recovery_owners.get("yield_observation") is not None,
        **arguments,
    )
    return dict(
        primary=primary_assessment,
        recovery=recovery_assessment,
        recovery_kind=kind,
        prediction=primary,
        recovery_prediction=recovery,
    )
