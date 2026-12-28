"""Complete conditional departure and independent cancellation assessments."""
from dataclasses import replace
import math
import time

from behavior.coordinated_options import evaluate, assessment_arguments
from behavior.response_hypotheses import MODES, ConditionalDriver


def evaluate_union(job, *, context, deadline_wall_s, current_source, actual_command,
                   recovery_worker=None, clock=time.monotonic):
    """Every branch shares one absolute deadline and the published command.

    The result is evidence for the existing planner, never command authority.
    A branch failure, missing result or timeout cannot fall back to MOBIL.
    """
    seeds=job.get('response_seeds')
    if type(seeds) is not tuple or tuple(s.mode for s in seeds)!=MODES:
        raise ValueError('Complete opening/holding/closing source set required')
    if not math.isfinite(deadline_wall_s):raise ValueError('Finite original feedback deadline required')
    results={}
    for seed in seeds:
        if clock()>=deadline_wall_s:raise TimeoutError('Original feedback deadline exhausted')
        if not current_source():raise ValueError('Response assessment source changed')
        if (seed.source_time_s!=job['input'].time_s or seed.source_unity_frame!=job['source_unity_frame_count']
            or seed.domain!=seeds[0].domain or seed.target_lane!=job['input'].target_lane
            or seed.signal_origin!='accepted_command'):
            raise ValueError('Actually applied adjacent intention and common current source required')
        branch=dict(job,owners=dict(job['owners'],driver_response=ConditionalDriver(seed,signal_policy='path_completion')))
        request=None
        try:
            if recovery_worker is not None:
                arguments=assessment_arguments(branch,**context)
                request=recovery_worker.prepare(branch,arguments,deadline_wall_s=deadline_wall_s,include_primary=True)
            if getattr(request,'primary_future',None) is not None:
                options=recovery_worker.finish_departure(request,branch,arguments)
            else:
                provider=(None if request is None else lambda current,args,horizon:
                    recovery_worker.finish(request,current,args,horizon))
                options=evaluate(branch,**context,skip_blocked_recovery=True,recovery_provider=provider)
        finally:
            if request is not None:recovery_worker.discard(request)
        predicted=options.get('primary_delivery',{}).get('first_command')
        if predicted is None:
            trace=options.get('prediction',{}).get('trace',())
            predicted=trace[0] if trace else None
        if not isinstance(predicted,dict) or any(
            type(predicted.get(k)) not in (int,float) or not math.isfinite(predicted[k]) or not 0<=predicted[k]<=1
            or type(actual_command.get(k)) not in (int,float) or not math.isfinite(actual_command[k])
            or abs(predicted[k]-actual_command[k])>1e-6 for k in ('throttle','brake')):
            raise ValueError('Conditional first command differs from published control')
        if clock()>deadline_wall_s:raise TimeoutError('Response union exceeded original feedback deadline')
        if not current_source():raise ValueError('Response assessment source changed')
        results[seed.mode.name.lower()]={k:options.get(k) for k in (
            'primary','recovery','recovery_kind','primary_delivery','recovery_delivery')}
    passed=all(b.get(k) is not None and b[k].get('result')=='conditional_pass'
        for b in results.values() for k in ('primary','recovery'))
    # Preserve every branch's metrics and use the slowest complete path.
    target_time=(max(b['primary']['metrics']['target_lane_time_s'] for b in results.values()) if passed else None)
    return dict(result='conditional_pass' if passed else 'blocked',branches=results,
        target_lane_time_s=target_time,command_authority=False,qualified_for_admission=False,
        primary=dict(result='conditional_pass' if passed else 'blocked'),
        recovery=dict(result='conditional_pass' if passed else 'blocked'))
