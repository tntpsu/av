"""Read-only camera feedback provenance and physical-budget contract.

Detector quality is separate. Raw pose/lane truth is never an estimator input.
Historical recordings without this opt-in contract remain explicitly unsupported.
"""
import json,math
import numpy as np
from physics_clock_contract import parse_physics_clock
from control.sideslip_plant import SideslipLead
from tools.command_clock import analyze_command_clock

SOURCE='camera_lane_map_context'
PATH_SOURCE=SOURCE+'_change_path'
UNAVAILABLE='camera_lane_unavailable'


def decode(raw):
    return raw.decode('utf-8') if isinstance(raw,bytes) else str(raw)


def runtime_config(f):
    try:return json.loads(decode(f['meta/runtime_config_json'][0]))
    except (KeyError,ValueError,IndexError,TypeError):return {}


def analyze_camera_lane_feedback(f,*,include_commands=True):
    config=runtime_config(f)
    requested=(config.get('trajectory') or {}).get('lane_reference_source')==SOURCE
    n=len(f['control/steering']) if 'control/steering'in f else 0
    result=dict(supported=False,requested=requested,status='not_requested',frames=n,failures=[],
        unavailable_frames=[],degraded_frames=[],contract_error_frames=[],qualified_for_control=False)
    if not requested:
        return result
    result.update(supported=True,status='checking')
    required=['control/lane_feedback_json','control/lane_reference_source','control/mpc_using_ground_truth',
              'control/mpc_state_feedback_active','control/throttle','control/brake','vehicle/speed',
              'vehicle/physics_clock_json','vehicle/unity_frame_count','camera/frame_ids',
              'camera/physics_clock_json','camera/capture_unity_frame_count']
    missing=[name for name in required if name not in f]
    if missing or any(len(f[name])!=n for name in required if name in f):
        return dict(result,status='FAIL',failures=[dict(reason='missing_or_unaligned_feedback_contract',missing=missing)])
    cfg=(config.get('perception') or {}).get('lane_feedback') or {}
    settings=cfg.get('observer') or {}
    if not settings.get('uncertainty_model'):
        return dict(result,status='FAIL',failures=[dict(reason='missing_observer_calibration_configuration')])
    max_age=float(settings.get('max_unobserved_s',.2));horizon=float(cfg.get('delivery_horizon_s',.2))
    lead=SideslipLead()
    images={int(fid):(decode(raw),int(frame)) for fid,raw,frame in zip(f['camera/frame_ids'][:],f['camera/physics_clock_json'][:],f['camera/capture_unity_frame_count'][:])}
    payloads=f['control/lane_feedback_json'][:];sources=f['control/lane_reference_source'][:]
    rawspeed=np.asarray(f['vehicle/speed'][:],dtype=float)
    gt=np.asarray(f['control/mpc_using_ground_truth'][:],dtype=float)
    direct=np.asarray(f['control/mpc_state_feedback_active'][:],dtype=float)
    healthy=[];all_sources={}
    def fail(row,reason):
        result['failures'].append(dict(row=row,reason=reason))
        if row not in result['contract_error_frames']:result['contract_error_frames'].append(row)
    for i,(raw,source_raw) in enumerate(zip(payloads,sources)):
        source=decode(source_raw);all_sources[source]=all_sources.get(source,0)+1
        try:
            p=json.loads(decode(raw))
            if p.get('schema_version')!='camera_lane_estimate_v1' or p.get('requested_source')!=SOURCE:
                raise ValueError('invalid_feedback_schema_or_request')
            if p.get('reference_source')!=source:raise ValueError('recorded_source_label_disagrees_with_command')
            if p.get('privileged_lateral_feedback_used') is not False:raise ValueError('privileged_lateral_feedback_or_missing_declaration')
            if source==UNAVAILABLE:
                result['unavailable_frames'].append(i)
                if float(f['control/throttle'][i])>1e-6 or float(f['control/brake'][i])<.5-1e-6:
                    raise ValueError('unavailable_feedback_not_in_explicit_stop')
                continue
            if source not in (SOURCE,PATH_SOURCE):raise ValueError('assisted_or_unknown_effective_source_under_camera_request')
            if p.get('uncertainty_model')!=settings['uncertainty_model']:raise ValueError('feedback_calibration_model_differs_from_resolved_config')
            if not p.get('local_candidate_eligible') or not p.get('controller_ready'):
                raise ValueError('ineligible_camera_state_used_for_control')
            state=p.get('state')
            if not isinstance(state,dict):raise ValueError('missing_estimated_state')
            fields=['time_s','observation_time_s','road_offset_right_m','body_heading_world_right_rad','course_heading_world_right_rad',
                'position_sigma_m','body_heading_sigma_rad','course_heading_sigma_rad','measurement_age_s','clearance_uncertainty_3sigma_m']
            if any(type(state.get(k)) not in (float,int) or not math.isfinite(state[k]) for k in fields):
                raise ValueError('missing_or_nonfinite_estimated_state')
            if not state.get('capture_alignment_verified') or not p.get('assistance'):
                raise ValueError('unverified_capture_or_undeclared_assistance')
            age=state['time_s']-state['observation_time_s']
            if not -1e-9<=age<=max_age+1e-9 or abs(age-state['measurement_age_s'])>1e-9:
                raise ValueError('stale_or_inconsistent_image_age')
            vehicle=parse_physics_clock(decode(f['vehicle/physics_clock_json'][i]),expected_kind='vehicle',expected_unity_frame_count=int(f['vehicle/unity_frame_count'][i]))
            if vehicle.clock is None or not vehicle.clock.pose_clock_supported or abs(vehicle.clock.physics_time_s-state['time_s'])>1e-9:
                raise ValueError('feedback_input_epoch_differs_from_direct_vehicle_pose')
            fid=int(state.get('observation_frame_id',-1))
            if fid not in images:raise ValueError('feedback_image_missing_from_recording')
            raw_clock,frame=images[fid]
            camera=parse_physics_clock(raw_clock,expected_kind='camera',expected_frame_id=fid,expected_unity_frame_count=frame)
            if camera.clock is None or not camera.clock.pose_clock_supported or abs(camera.clock.physics_time_s-state['observation_time_s'])>1e-9:
                raise ValueError('feedback_capture_epoch_differs_from_selected_image')
            deadline=p.get('feedback_deadline_physics_s')
            expected=min(state['time_s']+horizon,state['observation_time_s']+max_age)
            if type(deadline) not in (float,int) or not math.isfinite(deadline) or abs(deadline-expected)>1e-9:
                raise ValueError('feedback_deadline_not_bound_to_image_and_own_pose')
            speed=p.get('own_horizontal_speed_mps')
            if type(speed) not in (float,int) or not math.isfinite(speed) or not 0<=speed<=rawspeed[i]+1e-4:
                raise ValueError('missing_or_inconsistent_own_horizontal_speed')
            heading_bound=3*speed*(max(.25,lead.T(speed))+age)*state['course_heading_sigma_rad']
            if abs(heading_bound-p.get('heading_displacement_bound_3sigma_m',math.inf))>1e-8:
                raise ValueError('heading_allowance_does_not_follow_speed_and_identified_response_horizon')
            if 3*state['position_sigma_m']>.10+1e-9 or p.get('heading_displacement_bound_3sigma_m',1.)>.10+1e-9:
                raise ValueError('position_or_heading_physical_allocation_exceeded')
            delivery=p.get('delivery_uncertainty_m')
            total=p.get('clearance_with_delivery_3sigma_m')
            if type(delivery) not in (float,int) or not 0<=delivery<=.05+1e-9 or type(total) not in (float,int) or abs(total-state['clearance_uncertainty_3sigma_m']-delivery)>1e-9 or total>.30+1e-9:
                raise ValueError('delivery_or_total_clearance_budget_exceeded')
            if gt[i]>.5 or not np.isfinite(direct[i]):raise ValueError('truth_feedback_flag_or_missing_direct_feedback_provenance')
            ids=p.get('observed_boundary_ids')
            if not isinstance(ids,dict) or all(ids.get(side) is None for side in ('left','right')):
                raise ValueError('missing_observed_paint_identity')
            if p.get('image_reason') not in ('image_updated','image_initialized_course_uncertain','pose_updated_paint_identity_unresolved'):
                result['degraded_frames'].append(i)
            healthy.append(i)
        except (ValueError,TypeError,KeyError,OverflowError) as error:fail(i,str(error))
    moving=rawspeed>2
    active=np.zeros(n,dtype=bool);active[healthy]=True
    result.update(source_counts=all_sources,available_frames=len(healthy),moving_frames=int(moving.sum()),
                  moving_available_pct=float(100*np.mean(active[moving])) if moving.any() else None)
    if include_commands:
        clock=analyze_command_clock(f)
        result['command_clock_summary']=clock.get('summary',{})
        result['physics_rows']=clock.get('physics_rows',{})
        actual={(item['session'],item['command_seq']):item for item in clock.get('applied',[])}
        physics_available=np.ones(n,dtype=bool)
        physics_unavailable=[]
        if 'vehicle/command_trace_events_json' in f:
            for i,raw in enumerate(f['vehicle/command_trace_events_json'][:n]):
                if not moving[i]:continue
                try:
                    batch=json.loads(decode(raw))
                    key=(batch.get('active_physics_session'),batch.get('active_physics_command_seq'))
                    used=actual.get(key,{})
                    feedback=used.get('source_feedback') or {}
                    label=feedback.get('reference_source')
                    if label in ('lane_model','unity_selected','lane_change_profile'):
                        fail(i,'native_physics_used_privileged_feedback_under_camera_request')
                    valid=(batch.get('physics_av_owned') is True and batch.get('physics_source_available') is True and
                           label in (SOURCE,PATH_SOURCE) and feedback.get('privileged_lateral_feedback_used') is False)
                    physics_available[i]=valid
                    if not valid:physics_unavailable.append(i)
                except (ValueError,TypeError):
                    physics_available[i]=False;physics_unavailable.append(i)
        result['physics_unavailable_frames']=physics_unavailable
        active &= physics_available
        result['moving_available_pct']=float(100*np.mean(active[moving])) if moving.any() else None
        if not clock.get('pass_metadata_gate'):result['failures'].append(dict(reason='command_clock_contract_failed',details=clock.get('failures',[])[:10]))
        for command in clock.get('applied',[]):
            if command.get('status')=='startup_without_image':continue
            p=command.get('source_feedback') or {}
            if p.get('reference_source') not in (SOURCE,PATH_SOURCE,UNAVAILABLE) or p.get('privileged_lateral_feedback_used') is not False:
                result['failures'].append(dict(reason='writer_used_other_feedback_source',writer=command.get('writer'),command_seq=command.get('command_seq')))
            if p.get('reference_source') in (SOURCE,PATH_SOURCE):
                deadline=command.get('feedback_deadline_physics_s',-1.)
                if deadline<0 or command.get('physics_time_s',math.inf)>deadline+1e-9:
                    result['failures'].append(dict(reason='writer_camera_deadline_missing_or_expired',writer=command.get('writer'),command_seq=command.get('command_seq')))
    result['status']='FAIL' if result['failures'] else 'WARN' if result['unavailable_frames'] or result['degraded_frames'] or result.get('physics_unavailable_frames') else 'PASS'
    return result
