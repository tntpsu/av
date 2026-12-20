"""Independent physical outcome of a source-verified purpose withdrawal.

No recorded acceptance Boolean or lane label establishes completion. Original
source replay, applied controls/indication, native poses, completed distance and
the existing settling hold must agree. Ordinary comfort remains in its scorer.
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from av_stack.lane_change_reference import LaneChangePath, TwoPhaseReturnPath
from behavior.lane_change import LaneChangeCancellation
from behavior.response_observation import decode_indication
from tools.camera_clock import direct_physics_clock
from tools.command_clock import analyze_command_clock
from tools.exit_execution import body_corners, recorded_network
from tools.return_experiment_validation import audit_return_sources
from tools import scoring_registry as reg
from data.native_body_motion import read_world_velocities


def _strings(f, field):
    return [v.decode() if isinstance(v,bytes) else str(v) for v in f[field][:]]


def projected_native_position_interval(positions,origin,right):
    """Outward projection of adjacent binary32 native position values.

    The simulator publishes Vector3 positions. A sub-quantum projection wiggle
    while moving forward cannot establish a real lateral return. Round each
    double subtraction/product/sum outward as well; this is source resolution,
    not a new maneuver distance threshold.
    """
    native=np.asarray(positions,dtype=np.float32)
    lo=np.nextafter(native,np.float32(-np.inf)).astype(float)
    hi=np.nextafter(native,np.float32(np.inf)).astype(float)
    lo=np.nextafter(lo-np.asarray(origin),-np.inf)
    hi=np.nextafter(hi-np.asarray(origin),np.inf)
    left=np.nextafter(np.where(np.asarray(right)>=0,lo,hi)*right,-np.inf)
    rightmost=np.nextafter(np.where(np.asarray(right)>=0,hi,lo)*right,np.inf)
    lower=np.zeros(len(native));upper=np.zeros(len(native))
    for j in range(3):
        lower=np.nextafter(lower+left[:,j],-np.inf)
        upper=np.nextafter(upper+rightmost[:,j],np.inf)
    return lower,upper


def _return_path(value):
    if type(value) is not dict or set(value)!= {'arrest','back'}:
        raise ValueError('Exact independently replayed two-phase return required')
    return TwoPhaseReturnPath(LaneChangePath(**value['arrest']),LaneChangePath(**value['back']))


def _current_commands(commands, request, child_sha):
    return [c for c in commands['applied'] if c.get('status')=='verified'
        and request['time_s']<=c['physics_time_s']<=request['feedback_deadline_s']
        and (c.get('source_feedback') or {}).get('return_experiment_sha256')==child_sha]


def _accepted(f,cfg,network,proof,record,commands,times,frames,rows):
    request=proof['request'];frame=proof['frame'];identity=proof['request_id']
    parent=request['origin_lane'];target=request['active_target_lane'];start=request['time_s']
    deadline=request['feedback_deadline_s'];child_sha=record['manifest_sha256']
    ret=_return_path(proof['return_path']);expected=ret.to_dict()
    if (ret.t0!=start or ret.u0!=request['station_m'] or ret.to_lane!=parent
            or ret.from_lane!=target or ret.length_m<=0):
        raise ValueError('Replayed return path identity differs')
    outcome=record.get('planner_result') or {}
    if (outcome.get('accepted') is not True or outcome.get('state')!='abort'
            or outcome.get('reason')!='cancelled_by_request'
            or outcome.get('target_lane')!=parent or outcome.get('cancellation_request_id')!=identity
            or outcome.get('path')!=proof['return_path']):
        raise ValueError('Actual planner acceptance differs from the replayed request')
    reason=_strings(f,'control/lane_change_reason');states=_strings(f,'control/lane_change_state')
    logical=np.asarray(f['control/lane_change_target_lane_index'][:],float)
    sent=np.asarray(f['control/target_lane_index'][:],float)
    if (times[frame]!=start or reason[frame]!='cancelled_by_request' or states[frame]!='abort'
            or logical[frame]!=parent):
        raise ValueError('Original decision row lacks actual purpose acceptance')
    applied=[]
    for c in _current_commands(commands,request,child_sha):
        feedback=c['source_feedback'];indication=feedback.get('indication_request') or {}
        if (feedback.get('purpose_cancellation_request_id')==identity
                and feedback.get('executed_lane_change_path')==expected
                and feedback.get('target_lane_index')==parent
                and feedback.get('origin_lane_index')==parent
                and feedback.get('feedback_deadline_physics_s')==deadline
                and start<=feedback.get('input_physics_time_s',-1)<=c['physics_time_s']
                and indication.get('target_lane')==-1 and indication.get('side')==0):
            applied.append(c)
    if not applied:raise ValueError('No actual fresh native command applies the requested return path')
    first=min(applied,key=lambda c:c['physics_time_s'])
    # The applied-indication transition is an independent native receipt. Its
    # exact command identity and first physics epoch must be the return's.
    cancellation=None
    for i in range(frame,len(times)):
        p=decode_indication(f['vehicle/ego_applied_indication_json'][i],time_s=times[i],
            unity_frame=int(frames[i]),lane_count=request['lane_count'])
        for e in p.events:
            if e.target_lane!=-1 or not start<=e.time_s<=deadline:continue
            raw=json.loads(f['vehicle/ego_applied_indication_json'][i])
            event=next(v for v in raw['events'] if v['event_seq']==e.seq)
            matching=[c for c in applied if (c['session'],c['command_seq'],c['physics_time_s'])==
                (event.get('trace_session'),event.get('trace_seq'),e.time_s)]
            if (matching and event.get('accepted') is True
                    and event.get('feedback_deadline_physics_s')==deadline):
                cancellation=dict(time_s=e.time_s,session=event['trace_session'],command_seq=event['trace_seq'])
                break
        if cancellation is not None:break
    if cancellation is None:raise ValueError('No actual native indication cancellation belongs to the applied return command')
    reverts=[i for i in range(max(1,frame),len(times)) if start<=times[i]<=deadline
        and sent[i-1]==target and sent[i]==parent]
    if len(reverts)!=1:raise ValueError('Actual sent target does not have one source-bound origin reversion')
    revert=reverts[0]
    root=network.curves[network.topology.root_road_id]
    if any(s.curvature_right_per_m!=0 for s in root.segments):
        raise ValueError('Registered straight root body chart required')
    origin=root.frame(0.);positions=np.asarray(f['vehicle/position'][:],float)
    rotations=np.asarray(f['vehicle/rotation'][:],float)
    velocity=read_world_velocities(f,times,frames,positions,rotations)
    width=cfg['safety']['car_width'];length=4.43
    if (type(width) not in (int,float) or not math.isfinite(width) or width<=0
            or positions.shape!=(len(times),3) or rotations.shape!=(len(times),4)
            or velocity.shape!=(len(times),3) or not all(np.isfinite(v).all() for v in (positions,rotations,velocity))):
        raise ValueError('Complete native body poses/velocities and original body dimensions required')
    rotation=Rotation.from_quat(rotations);right=rotation.apply([1,0,0]);forward=rotation.apply([0,0,1])
    stations=(positions-np.asarray(origin.point))@origin.tangent
    offsets=(positions-np.asarray(origin.point))@origin.right
    sideways=velocity@origin.right
    direction=1 if target>parent else -1
    layout=list(root.road.section(request['station_m']).layout(request['station_m']).values())
    center,lane_width=layout[parent]
    if lane_width!=request['lane_width_m'] or len(layout)!=request['lane_count']:
        raise ValueError('Physical root lane geometry differs from the source')
    if direction*(offsets[frame]-center)<=0 or direction*sideways[frame]<=0:
        raise ValueError('Actual native outward departure had not begun at the request')
    source=record['source']['measured_support']
    lo,hi=source['current_lateral_speed_interval_3sigma_mps']
    camera=rows[frame]
    if (not lo<=sideways[frame]<=hi
            or abs(camera['mean'][1]-offsets[frame])>3*max(
                math.sqrt(camera['covariance'][1][1]),camera['state']['position_sigma_m'])):
        raise ValueError('Actual request motion lies outside its stated current camera uncertainty')
    end_station=ret.u0+ret.length_m
    finishes=np.flatnonzero((np.arange(len(times))>=frame)&(stations>=end_station)&(times-start<=reg.LANE_CHANGE_T_MAX_S))
    if not len(finishes):raise ValueError('Actual body never completes the return distance within the original completion limit')
    finish=int(finishes[0]);settled=None
    for k in range(finish,len(times)):
        if times[k]-start>reg.LANE_CHANGE_T_MAX_S:break
        end=int(np.searchsorted(times,times[k]+reg.LANE_CHANGE_HOLD_S-1e-9))
        if end>=len(times):continue
        if (np.all(logical[k:end+1]==parent) and np.all(sent[k:end+1]==parent)
                and all(s in ('cooldown','keep') for s in states[k:end+1])):
            settled=end;break
    if settled is None:raise ValueError('Complete return lacks the original settling hold; an already-contained body is insufficient')
    if np.any(np.diff(times[frame:settled+1])>.2+1e-9):
        raise ValueError('Physical return observations exceed the original source-gap budget')
    for i in range(frame,settled+1):
        corners=body_corners(positions[i],right[i],forward[i],width,length)
        corner_offsets=(corners-np.asarray(origin.point))@origin.right
        corner_stations=(corners-np.asarray(origin.point))@origin.tangent
        if (np.any(abs(corner_offsets-center)>lane_width/2)
                or np.any(corner_stations<0) or np.any(corner_stations>root.road.length_m)):
            raise ValueError('Actual rotated body leaves the original lane/root during return or settling')
        if rows[i].get('road_id')!=root.road.id:
            raise ValueError('Return cannot change its source-bound road chart')
    selected=np.asarray(f['ground_truth/selected_lane_index'][:],float)
    acknowledgements=[i for i in range(frame,finish+1) if times[i]>=first['physics_time_s'] and selected[i]==parent]
    if not acknowledgements:raise ValueError('Native target never acknowledges the origin before return completion')
    # Every applied owner during recovery must retain this exact path, or its
    # normal finished-path hold from a current camera station beyond the end.
    for c in commands['applied']:
        if not first['physics_time_s']<=c['physics_time_s']<=times[settled]:continue
        feedback=c.get('source_feedback') or {};path=feedback.get('executed_lane_change_path')
        if c.get('status')!='verified' or feedback.get('target_lane_index')!=parent:
            raise ValueError('Actual recovery control ownership/target changed')
        if path!=expected and not (path is None and feedback.get('mean',[float('-inf')])[0]>=end_station):
            raise ValueError('Actual recovery path changed before its normal distance completion')
    lo_position,hi_position=projected_native_position_interval(positions,origin.point,origin.right)
    lo_position=np.nextafter(lo_position-center,-np.inf)
    hi_position=np.nextafter(hi_position-center,np.inf)
    inward_lo,inward_hi=(lo_position,hi_position) if direction>0 else (-hi_position,-lo_position)
    peak=frame+int(np.argmax(inward_lo[frame:settled+1]))
    resolved_return=float(inward_lo[peak]-inward_hi[settled])
    if peak>=settled or resolved_return<=0 or not np.any(direction*sideways[peak:settled+1]<0):
        raise ValueError('Actual body shows no inward return after outward motion')
    return dict(request_id=identity,decision_frame=frame,revert_frame=revert,finish_frame=finish,
        settled_frame=settled,source_time_s=start,first_physics_time_s=first['physics_time_s'],
        return_complete_time_s=float(times[finish]),settled_time_s=float(times[settled]),
        completion_s=float(times[finish]-start),hold_s=float(reg.LANE_CHANGE_HOLD_S),
        native_resolution_resolved_inward_change_m=resolved_return,
        native_indication_cancellation=cancellation,return_path=expected,
        physical_return_verified=True,ordinary_comfort_required=True,model_qualified=False)


def analyze_returns(f):
    """Public entry: source and physics proofs are always read independently."""
    audit=audit_return_sources(f)
    if audit['status']=='SKIP':return dict(status='SKIP',accepted=[],declined=[],failures=[])
    failures=[];accepted=[];declined=[]
    try:
        if audit['status']!='PASS':raise ValueError('Return source audit failed: '+str(audit['failures']))
        cfg=json.loads(f['meta/runtime_config_json'][0]);network=recorded_network(f)
        route_rows=[json.loads(v) for v in f['control/route_intent_json'][:]]
        rows=[json.loads(v) for v in f['control/lane_feedback_json'][:]]
        clock=direct_physics_clock(f,'vehicle')
        if not clock['supported'] or not all(np.all(clock[k]) for k in ('metadata_valid','monotonic_valid','pose_supported','observed_valid')):
            raise ValueError('Original direct native body clocks required')
        times=clock['timestamps'];frames=f['vehicle/unity_frame_count'][:]
        if len(rows)!=len(times) or len(route_rows)!=len(times):raise ValueError('Original source/pose rows must align')
        commands=analyze_command_clock(f)
        if commands.get('pass_metadata_gate') is not True:raise ValueError('Original native command provenance required')
        reasons=_strings(f,'control/lane_change_reason')
        logical=f['control/lane_change_target_lane_index'][:]
        for proof in audit['requests']:
            frame=proof['frame'];record=route_rows[frame]['return_experiment'];outcome=record.get('planner_result') or {}
            if outcome.get('accepted') is True:
                accepted.append(_accepted(f,cfg,network,proof,record,commands,times,frames,rows))
            elif (outcome.get('accepted') is False and outcome.get('state')=='changing'
                    and outcome.get('reason')=='committed_past_abort_point'
                    and reasons[frame]=='committed_past_abort_point'
                    and logical[frame]==proof['request']['active_target_lane']):
                request=proof['request']
                expected_side=1 if request['active_target_lane']>request['origin_lane'] else -1
                current=_current_commands(commands,request,record['manifest_sha256'])
                continued=[c for c in current if not (c['source_feedback'].get('executed_lane_change_path') or {}).get('two_phase')
                    and type(c['source_feedback'].get('executed_lane_change_path')) is dict
                    and LaneChangeCancellation.path_digest(LaneChangePath(**c['source_feedback']['executed_lane_change_path']))==proof['request']['path_sha256']
                    and request['time_s']<=c['source_feedback'].get('input_physics_time_s',-1)<=c['physics_time_s']
                    and c['source_feedback'].get('feedback_deadline_physics_s')==request['feedback_deadline_s']
                    and c['source_feedback'].get('target_lane_index')==request['active_target_lane']
                    and (c['source_feedback'].get('indication_request') or {}).get('target_lane')==request['active_target_lane']
                    and (c['source_feedback'].get('indication_request') or {}).get('side')==expected_side]
                acknowledged=False
                # First native application must meet the original source deadline.
                # Its same-command receipt may be observed later, including a
                # held accepted intention; that observation renews no authority.
                for i in range(frame,len(times)):
                    native=decode_indication(f['vehicle/ego_applied_indication_json'][i],time_s=times[i],
                        unity_frame=int(frames[i]),lane_count=request['lane_count'])
                    if (native.origin=='accepted_command'
                            and native.target_lane==request['active_target_lane'] and native.side==expected_side
                            and any((native.trace_session,native.trace_seq)==(c['session'],c['command_seq'])
                                and c['physics_time_s']<=times[i]
                                and native.feedback_deadline_s==c['source_feedback']['feedback_deadline_physics_s']
                                for c in continued)):
                        acknowledged=True
                        break
                if not continued or not acknowledged:
                    raise ValueError('Refused late request lacks actual continued departure and indication ownership')
                declined.append(dict(request_id=proof['request_id'],decision_frame=frame,reason='unreachable_return_continued'))
            else:raise ValueError('Source request has no supported actual planner outcome')
        claimed={i for i,v in enumerate(reasons) if v=='cancelled_by_request'}
        actual={v['request_id']:v for v in accepted}
        for i in claimed:
            record=route_rows[i].get('return_experiment') or {}
            proof=actual.get(record.get('request_id'))
            if (proof is None or times[i]!=proof['source_time_s']
                    or frames[i]!=frames[proof['decision_frame']]
                    or record!=route_rows[proof['decision_frame']].get('return_experiment')):
                raise ValueError('Cancellation labels lack complete independently verified physical returns')
        if not {v['decision_frame'] for v in accepted}<=claimed:
            raise ValueError('Actual return acceptance lacks its original decision label')
    except (ValueError,KeyError,TypeError,IndexError,AttributeError,OSError) as error:
        failures.append(str(error))
    return dict(status='FAIL' if failures else 'PASS',accepted=accepted,declined=declined,failures=failures,
        physical_return_verified=bool(accepted) and not failures,model_qualified=False,
        comfort_policy='ordinary planned maneuver; no evasive waiver')


def assess_registered_returns(f, cell):
    """Verify recovery, or prove that this registered case has no return.

    The general analyzer's SKIP grants no evidence. Only an explicit departure
    or keep case with original aligned sources and no return attribution can
    establish non-applicability. This never awards physical-return credit.
    """
    family=cell.get('family');permissions=cell.get('permissions')
    base=dict(accepted=[],declined=[],physical_return_verified=False,
        model_qualified=False,applicable=family=='recovery',registered_family=family)
    try:
        if family not in ('recovery','departure','keep') or type(permissions) is not dict:
            raise ValueError('Known registered case family and permissions required')
        if family=='recovery':
            if 'return' not in permissions:
                raise ValueError('Registered recovery requires its return permission')
            result=analyze_returns(f)
            if (result['status']!='PASS' or len(result['accepted'])!=1 or result['declined']
                    or result.get('physical_return_verified') is not True):
                raise ValueError('Registered recovery requires its complete original physical return: '+str(result))
            return dict(result,applicable=True,registered_family=family)
        if 'return' in permissions:
            raise ValueError('Non-return case cannot retain a return permission')
        settings=[]
        for kind in ('source','runtime'):
            dataset=f['meta/'+kind+'_config_json']
            if len(dataset)!=1:raise ValueError('One original source and runtime configuration required')
            cfg=json.loads(dataset[0])
            value=cfg['behavior']['route_intent']['response_prediction']
            if type(value) is not dict:raise ValueError('Original response settings required')
            if any(key.startswith('return_experiment_') for key in value):
                raise ValueError('Non-return case has recorded return configuration')
            settings.append(value)
        if settings[0]!=settings[1]:
            raise ValueError('Original startup and runtime response settings differ')
        route=[json.loads(x) for x in f['control/route_intent_json'][:]]
        feedback=[json.loads(x) for x in f['control/lane_feedback_json'][:]]
        reasons=_strings(f,'control/lane_change_reason')
        count=len(f['vehicle/unity_frame_count'])
        if not count or not len(route)==len(feedback)==len(reasons)==count:
            raise ValueError('Complete aligned original decision and native rows required')
        for row,body,reason in zip(route,feedback,reasons):
            if type(row) is not dict or type(body) is not dict:
                raise ValueError('Original decision and feedback objects required')
            for owner in (row,body):
                record=owner.get('return_experiment')
                if record is not None and (type(record) is not dict or record):
                    raise ValueError('Non-return case contains a return experiment record')
                path=owner.get('executed_lane_change_path')
                if (owner.get('return_experiment_sha256') is not None
                        or type(path) is dict and path.get('two_phase') is True
                        or owner.get('lane_change_state')=='abort'
                        or owner.get('lane_change_reason')=='cancelled_by_request'):
                    raise ValueError('Non-return case contains return execution attribution')
            if reason=='cancelled_by_request':
                raise ValueError('Non-return case contains a cancellation outcome')
        result=analyze_returns(f)
        if result!=dict(status='SKIP',accepted=[],declined=[],failures=[]):
            raise ValueError('Non-return source must have the original empty non-applicable analysis')
        return dict(base,status='PASS',failures=[],not_applicable_verified=True,
            checked_source_rows=count,reason='registered_case_without_return_experiment')
    except (ValueError,KeyError,TypeError,IndexError,AttributeError,OSError) as error:
        return dict(base,status='FAIL',failures=[str(error)],not_applicable_verified=False)
