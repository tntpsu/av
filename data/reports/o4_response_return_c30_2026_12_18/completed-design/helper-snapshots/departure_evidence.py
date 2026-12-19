"""Whole-recording C29 mechanism checks; no authority or error selection."""
import json
import math
import numpy as np
from driver_response_contract import parse_observation


def assess(*,times,frames,speed,actor_speed,actor_station,own_station,own_offset,counts,
           receipts,pin,manifest_sha,case,rows,forecasts,observations,audits,native_events,client_events):
    failures=[];t=np.asarray(times,float);v=np.asarray(speed,float)
    av=np.asarray(actor_speed,float);station=np.asarray(actor_station,float)
    if (not len(t) or len(t)!=len(rows) or av.shape!=(len(t),3) or station.shape!=av.shape
        or not np.isfinite(t).all() or not np.isfinite(v).all() or not np.isfinite(av).all()
        or not np.isfinite(station).all() or not np.all(np.asarray(counts)==3)):
        raise ValueError('Complete continuous original own/actor sources required')
    # Scalar native station advances continuously on the same nonlooping root.
    # Its original one-metre projection allocation covers two endpoints.
    dt=np.diff(t)
    if np.any(dt<0) or np.any(np.diff(station,axis=0)<-2.0):failures.append('actor_identity_or_station_continuity')
    residual=np.abs(np.diff(station,axis=0)-av[1:]*dt[:,None])
    if np.any(residual>2+12*dt[:,None]**2+1e-4):failures.append('actor_motion_discontinuity_under_original_station_bound')
    if len(receipts)!=len(t):raise ValueError('Complete native permission rows required')
    positive=case['expected_commits']==1
    commits=[i for i,row in enumerate(rows) if row.get('lane_change_reason')=='committed']
    if len(commits)!=case['expected_commits']:failures.append('registered_commit_count')
    completion=next((i for i in range(commits[0]+1,len(t)) if rows[i].get('lane_change_reason')=='cooldown'),None) if commits else None
    if positive and completion is None:failures.append('selected_path_completion_not_observed')
    native_identity=set();samples=[];startup_missing=[]
    if case['departure_permission']:
        first_native=next((i for i,p in enumerate(receipts) if p is not None),len(t))
        for i,p in enumerate(receipts):
            if i<first_native and v[i]<6 and t[i]<pin['signal_start_time_s']:
                startup_missing.append(i);continue
            if (type(p) is not dict or p.get('schema')!='native_departure_permission_v1'
                or p.get('manifest_sha256')!=manifest_sha or p.get('case_id')!=pin['case_id']
                or p.get('native_tree')!=pin['native_tree'] or p.get('physics_time_s')!=t[i]
                or p.get('unity_frame_count')!=int(frames[i]) or p.get('violations')!=0
                or p.get('maximum_own_speed_mps')!=pin['maximum_own_speed_mps']
                or p.get('actor_speed_upper_mps')!=pin['actor_speed_upper_mps']):
                failures.append('complete_current_native_operating_contract');continue
            n=p.get('native_samples')
            if type(n) is not int or n<0:failures.append('native_sample_counter');continue
            samples.append(n)
            if n>0 and (p.get('bounds_valid') is not True or not math.isfinite(p.get('maximum_observed_own_speed_mps',math.nan))
                or p['maximum_observed_own_speed_mps']>pin['maximum_own_speed_mps']):
                failures.append('whole_capture_native_bounds_violated')
            if n>0 and (v[i]>pin['maximum_own_speed_mps'] or np.any(av[i]>pin['actor_speed_upper_mps'])):
                failures.append('recorded_motion_exceeds_operating_contract')
            if p.get('committed'):
                native_identity.add((p.get('commit_trace_session'),p.get('commit_trace_seq'),p.get('commit_physics_time_s')))
        if not samples or max(samples)<100 or np.any(np.diff(samples)<0):failures.append('continuous_native_monitor_not_exercised')
        if len(native_identity)!=(1 if positive else 0):failures.append('native_single_departure_identity')
    elif any(p for p in receipts):failures.append('permission_off_acquired_native_authority')
    if positive and commits and completion is not None:
        if not pin['start_time_s']<=t[commits[0]]<=pin['end_time_s']:failures.append('commit_outside_registered_window')
        if not 0<t[completion]-t[commits[0]]<=pin['horizon_s']:failures.append('completion_outside_clearance_horizon')
        tail=t>=t[completion]+3.
        if not tail.any() or np.any(np.abs(np.asarray(own_offset)[tail]-case.get('expected_final_offset_m',3.6))>.3):failures.append('physical_target_lane_continuation')
        if not rows[commits[0]].get('departure_experiment',{}).get('experiment_permission'):
            failures.append('missing_separate_experiment_attribution')
        phase_sources=set(case.get('required_forecast_roles',('executed_commit','executed_continuation','executed_keep')))
        used=[p for p in forecasts if p.get('scored_points',0)>0]
        if not phase_sources<={p.get('role') for p in used}:failures.append('selected_commit_continuation_settling_not_scored')
    elif not positive and np.any(np.abs(np.asarray(own_offset))>.3):
        failures.append('refusal_control_did_not_remain_in_origin_lane')
    if native_identity:
        session,seq,epoch=next(iter(native_identity))
        native=[e for row in native_events for e in row.get('events',[]) if e.get('session')==session and e.get('command_seq')==seq]
        enqueued=[e for row in client_events for e in row.get('events',[]) if e.get('session')==session and e.get('command_seq')==seq and e.get('stage')=='enqueued']
        if (not session or type(seq) is not int or seq<=0 or not enqueued
            or not {'received','input_update','physics_input'}<={e.get('stage') for e in native}):
            failures.append('native_departure_not_bound_to_actual_common_command')
        elif (enqueued[0].get('source') or {}).get('feedback',{}).get('target_lane_index')!=2:
            failures.append('native_departure_command_target_differs')
        else:
            feedback=enqueued[0]['source']['feedback']
            source=feedback.get('input_physics_time_s');deadline=feedback.get('feedback_deadline_physics_s')
            received=[e for e in native if e.get('stage')=='received']
            if (feedback.get('local_candidate_eligible') is not True or type(source) not in (int,float)
                or type(deadline) not in (int,float) or not source<=epoch<=deadline
                or not received or any(e.get('physics_time_s')!=epoch for e in received)):
                failures.append('native_first_target_not_current_at_accepted_epoch')
    truth={'open':1,'hold':2,'close':3}[case['mode']]
    if len(observations)!=len(t) or len(audits)!=len(t):raise ValueError('Complete actor audits required')
    packets=[]
    for i,(observation,audit) in enumerate(zip(observations,audits)):
        p=parse_observation(observation,expected_frame=int(frames[i]),actor_count=3);packets.append(p)
        a=json.loads(audit)
        if a!={'schema':1,'unityFrameCount':int(frames[i]),'actorIds':[0,1,2],'modes':[0,truth,0]}:
            failures.append('registered_truth_actor_changed')
        subject=p['actors'][1]
        if subject['capable'] is not True or any(abs(subject[k]-v)>1e-9 for k,v in dict(deltaMps=1.5,delayS=.75,rateMps2=1,jerkMps3=2,rangeM=75,idmMaxAccelMps2=2).items()):
            failures.append('registered_response_bounds_differ')
    starts=[i for i,p in enumerate(packets) if p['targetLane']==2 and (i==0 or packets[i-1]['targetLane']!=2)]
    if len(starts)!=(2 if not case['departure_permission'] else 1):failures.append('registered_actual_signal_episodes')
    own=np.asarray(own_station,float)
    for i in starts:
        j=min(len(t)-1,int(np.searchsorted(t,t[i]+8.)))
        before=max(0,i-1);role=1 if station[i,1]-own[i]>0 else -1
        change=av[j,1]-av[before,1]
        if role!=1:failures.append('declared_ahead_role_not_exercised')
        if case['mode']=='open':
            if change<.25:failures.append('physical_speed_response_not_exercised')
            if packets[j]['actors'][1]['offsetMps']<1.5*.99:failures.append('declared_response_not_settled')
            if packets[j]['actors'][1]['role']!=role:failures.append('relative_role_not_latched_from_actual_geometry')
            if ((station[j,1]-own[j])-(station[before,1]-own[before]))<=2.2:
                failures.append('independent_signed_gap_response_not_exercised')
        elif abs(change)>.1:failures.append('hold_control_changed_speed')
    if abs(packets[-1]['actors'][1]['offsetMps'])>1e-6 or packets[-1]['targetLane']!=-1:
        failures.append('final_actual_cancellation_not_settled')
    phases={packets[p['frame']]['actors'][1]['phase'] for p in forecasts if p.get('scored_points',0)>0}
    required={3,4} if positive else {1,3} if case['mode']=='hold' else {1,2,3,4}
    if not required<=phases:failures.append('registered_response_phases_not_scored')
    return dict(status='PASS' if not failures else 'NOT_MET',failures=sorted(set(failures)),
        commits=commits,completion_frame=completion,native_commit_identities=[list(x) for x in native_identity],
        native_max_samples=max(samples) if samples else 0,startup_unavailable_receipt_rows=startup_missing,scored_response_phases=sorted(phases),
        monitored_operating_assumption_not_general_plant_proof=True,independent_qualification_credit=False,
        native_private_truth_used_for_audit_only=True,new_exit_authority=False)
