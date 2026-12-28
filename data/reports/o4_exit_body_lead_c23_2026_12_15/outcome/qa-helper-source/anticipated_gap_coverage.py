"""Additional branch coverage; original physical and future gates stay mandatory."""
import math

def coverage(report, source_frames, rows, actor_id='traffic/1'):
    samples={}
    for forecast in report['forecasts']:
        i=forecast['frame']
        if i not in source_frames or forecast.get('scored_points',0)<=0:
            continue
        row=rows[i];proposal=row.get('yield_plan') or {}
        initial=proposal.get('initial_blockage') or {}
        risk=initial.get('anticipated_follower_risk') or {}
        cap=proposal.get('cap_mps')
        now=forecast['source_time_s'];start=initial.get('time_s')
        if (proposal.get('desired_speed_schema')==1
            and proposal.get('lane_change_authority') is False
            and type(cap) in (int,float) and math.isfinite(cap) and cap>=0
            and initial.get('current_gap_safe') is True
            and risk.get('actor_id')==actor_id
            and risk.get('model')=='current_constant_speed_gap_search_only'
            and type(risk.get('time_s')) in (int,float) and 0<risk['time_s']
            and type(start) in (int,float) and 0<=start<=now):
            samples[i]=now
    span=max(samples.values())-min(samples.values()) if samples else 0.
    return dict(pass_coverage=len(samples)>=2 and span>=.5,
        qualified_source_frames=sorted(samples),span_s=span,
        scope='Additional observed branch coverage only; no physical or safety credit without every original gate')
