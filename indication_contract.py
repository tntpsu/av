"""Own intention attached to the same source/deadline as a driving command."""
import math


def command_fields(request,feedback,deadline):
    if not isinstance(request,dict) or request.get('schema')!='lane_indication_request_v1':
        raise ValueError('Explicit source-bound indication request required')
    lane,side,count=request.get('target_lane'),request.get('side'),request.get('lane_count')
    if type(count) is not int or count<1 or type(lane) is not int or not -1<=lane<count or type(side) is not int or side not in (-1,0,1) or (lane<0)!=(side==0):
        raise ValueError('Invalid intended lane indication')
    hold=request.get('hold_applied_indication',False)
    if type(hold) is not bool:raise ValueError('Explicit boolean indication hold required')
    if hold:
        activation=request.get('activation',{})
        if not isinstance(activation,dict):raise ValueError('Source-bound pending activation required for hold')
        def sha(v):return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)
        old_deadline=activation.get('original_deadline_physics_s')
        if (lane!=-1 or side!=0 or activation.get('state')!='awaiting_application'
                or request.get('experiment_owner')!='independent_monitored_departure_development'
                or not sha(activation.get('manifest_sha256')) or not sha(activation.get('original_source_sha256'))
                or type(old_deadline) not in (int,float) or not math.isfinite(old_deadline) or old_deadline<0):
            raise ValueError('Hold may only await an existing source-bound application; it cannot request a target')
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
    if 'activation' in request:
        activation=request['activation']
        if (not isinstance(activation,dict) or activation.get('state') not in ('inactive','candidate','applied','awaiting_application')
                or (activation.get('state')=='awaiting_application')!=hold):
            raise ValueError('Explicit initial-role signal state required')
        if lane>=0:
            if activation['state']=='candidate':
                from av_stack.departure_experiment import digest
                source=activation.get('source',{})
                if (source.get('schema')!='response_activation_source_v1'
                    or activation.get('source_sha256')!=digest(source)
                    or source.get('manifest_sha256')!=activation.get('manifest_sha256')
                    or source.get('time_s')!=feedback.get('input_physics_time_s')
                    or source.get('feedback_deadline_physics_s')!=deadline
                    or source.get('observation',{}).get('own_station_m')!=(feedback.get('mean') or [None])[0]
                    or source.get('observation',{}).get('physical_lane')!=physical):
                    raise ValueError('Initial-role candidate must share the actual command source and deadline')
            elif activation['state']=='applied':
                e=activation.get('first_applied_event',{})
                if (activation.get('schema')!='response_activation_receipt_v1' or e.get('accepted') is not True
                    or e.get('target_lane')!=lane or e.get('side')!=side
                    or type(e.get('physics_time_s')) not in (int,float)
                    or type(e.get('feedback_deadline_physics_s')) not in (int,float)
                    or not 0<=e['physics_time_s']<=e['feedback_deadline_physics_s']):
                    raise ValueError('Original actual first application required')
            else:raise ValueError('Inactive role selection cannot signal')
    fields=dict(indication_enabled=True,indication_target_lane=lane,indication_side=side)
    if hold:fields['indication_hold_applied']=True
    return fields
