"""Own intention attached to the same source/deadline as a driving command."""
import math


def command_fields(request,feedback,deadline):
    if not isinstance(request,dict) or request.get('schema')!='lane_indication_request_v1':
        raise ValueError('Explicit source-bound indication request required')
    lane,side,count=request.get('target_lane'),request.get('side'),request.get('lane_count')
    if type(count) is not int or count<1 or type(lane) is not int or not -1<=lane<count or type(side) is not int or side not in (-1,0,1) or (lane<0)!=(side==0):
        raise ValueError('Invalid intended lane indication')
    if lane>=0:
        now=feedback.get('input_physics_time_s')
        if feedback.get('local_candidate_eligible') is not True or type(now) not in (float,int) or not math.isfinite(now):
            raise ValueError('Fresh camera-supported indication source required')
        if type(deadline) not in (float,int) or not math.isfinite(deadline) or deadline<now or feedback.get('feedback_deadline_physics_s')!=deadline:
            raise ValueError('Indication must share the actual camera feedback deadline')
        physical=feedback.get('physical_lane_index')
        if type(physical) is not int or not 0<=physical<count or abs(lane-physical)>1:
            raise ValueError('Adjacent or continuing own intention required')
        if lane!=physical and side!=(1 if lane>physical else -1):
            raise ValueError('Indication side disagrees with intention')
    return dict(indication_enabled=True,indication_target_lane=lane,indication_side=side)
