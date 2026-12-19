"""Whole-drive native response/trajectory evidence; no prediction authority."""
import json
import math
import numpy as np

from tools.response_activation_validation import _journal, _object


def native_monitor_progress(history):
    """A sticky counter alone cannot establish fresh physics monitoring."""
    if not history or max(c for _,c in history)<100:
        return False
    for (ta,a),(tb,b) in zip(history,history[1:]):
        if tb<ta or b<a or (tb==ta and b!=a) or (tb>ta and a>0 and b<=a):
            return False
    return True


def assess_mechanism(f, cell, parent, parent_sha256, domain, activation, forecasts, returns, *, native_truth=None):
    from driver_response_contract import parse_observation
    from tools.exit_execution import recorded_network
    from control.acc_controller import ACCParams
    failures=[]
    n=len(domain.base_preferences);subject_index=[k for k,_ in domain.base_preferences].index(domain.responder_id)
    clocks=[_object(x) for x in f['vehicle/physics_clock_json'][:]]
    t=np.array([c['physics_time_s'] for c in clocks],float)
    frames=np.asarray(f['vehicle/unity_frame_count'][:],int);v=np.asarray(f['vehicle/speed'][:],float)
    av=np.asarray(f['vehicle/traffic_actor_speed_mps'][:,:n],float)
    station=np.asarray(f['vehicle/traffic_actor_station_m'][:,:n],float)
    counts=np.asarray(f['vehicle/traffic_actor_count'][:],int)
    if (len(t)<2 or av.shape!=(len(t),n) or station.shape!=av.shape or len(v)!=len(t)
            or len(frames)!=len(t) or len(counts)!=len(t)
            or not all(np.isfinite(x).all() for x in (t,v,av,station)) or not np.all(counts==n)):
        raise ValueError('Complete whole-drive native body/actor registry required')
    dt=np.diff(t)
    if np.any(dt<0):failures.append('nonmonotonic_native_body_history')
    source_times=t
    if native_truth is not None:
        from tools.response_native_observation_truth import bind_native_truth
        bind_native_truth(native_truth,f.filename,case_id=cell['id'])
        if not np.array_equal(native_truth.original_camera_times,t):
            raise ValueError('Native receipt source changed original mechanism camera rows')
        source_times=native_truth.times
    if np.any(np.diff(source_times)>domain.maximum_source_gap_s):failures.append('original_native_source_gap_exceeded')
    if np.any(np.diff(station,axis=0)<-2.):failures.append('actor_identity_or_station_continuity')
    residual=abs(np.diff(station,axis=0)-av[1:]*dt[:,None])
    if np.any(residual>2+12*dt[:,None]**2+1e-4):
        failures.append('actor_motion_discontinuity_under_original_station_bound')
    network=recorded_network(f);frame=network.curves[network.topology.root_road_id].frame(0.)
    own=(np.asarray(f['vehicle/position'][:],float)-frame.point)@frame.tangent
    offset=(np.asarray(f['vehicle/position'][:],float)-frame.point)@frame.right
    rows=[_object(x) for x in f['control/route_intent_json'][:]]
    if len(rows)!=len(t):raise ValueError('Complete actual trajectory decision rows required')
    commits=[i for i,r in enumerate(rows) if r.get('lane_change_reason')=='committed']
    expected_commits=0 if cell['family']=='keep' else 1
    if len(commits)!=expected_commits:failures.append('registered_actual_commit_count')
    samples=[];monitor_history=[];native_identity=set();startup=[]
    monitors=f['vehicle/response_departure_experiment_json'][:]
    if len(monitors)!=len(t):raise ValueError('Complete native monitor history required')
    first_monitor=next((i for i,x in enumerate(monitors) if x.strip()),len(t))
    for i,line in enumerate(monitors):
        if not line.strip() and i<first_monitor and v[i]<6 and t[i]<parent['signal_start_time_s']:
            startup.append(i);continue
        p=_object(line)
        if (p.get('schema')!='native_departure_permission_v1' or p.get('manifest_sha256')!=parent_sha256
                or p.get('case_id')!=parent['case_id'] or p.get('native_tree')!=parent['native_tree']
                or p.get('physics_time_s')!=t[i] or type(p.get('unity_frame_count')) is not int
                or p['unity_frame_count']!=frames[i] or type(p.get('violations')) is not int or p['violations']!=0
                or p.get('maximum_own_speed_mps')!=parent['maximum_own_speed_mps']
                or p.get('actor_speed_upper_mps')!=parent['actor_speed_upper_mps']):
            failures.append('whole_capture_native_monitor_identity_or_violation');continue
        count=p.get('native_samples')
        if type(count) is not int or count<0:failures.append('native_sample_counter');continue
        samples.append(count);monitor_history.append((float(t[i]),count))
        if count>0 and (p.get('bounds_valid') is not True
                or type(p.get('maximum_observed_own_speed_mps')) not in (int,float)
                or not math.isfinite(p['maximum_observed_own_speed_mps'])
                or not 0<=p['maximum_observed_own_speed_mps']<=parent['maximum_own_speed_mps']
                or v[i]>parent['maximum_own_speed_mps'] or np.any(av[i]>parent['actor_speed_upper_mps'])):
            failures.append('whole_capture_native_physical_bounds_exceeded')
        if p.get('committed') is True:
            native_identity.add((p.get('commit_trace_session'),p.get('commit_trace_seq'),p.get('commit_physics_time_s')))
    if not native_monitor_progress(monitor_history):
        failures.append('continuous_native_monitor_not_exercised')
    if len(native_identity)!=expected_commits:failures.append('native_single_departure_identity')
    native=_journal(f,'vehicle/command_trace_events_json','control_trace/tail_unity_json')
    published=[e for e in _journal(f,'vehicle/control_client_events_json','control_trace/tail_client_json') if e.get('stage')=='enqueued']
    commands={(e.get('session'),e.get('command_seq')):e for e in published}
    for session,seq,received_epoch in native_identity:
        c=commands.get((session,seq));events=[e for e in native if (e.get('session'),e.get('command_seq'))==(session,seq)]
        if not session or type(seq) is not int or seq<=0 or c is None:
            failures.append('native_departure_lacks_original_common_command');continue
        feedback=c.get('source',{}).get('feedback',{});source=feedback.get('input_physics_time_s');deadline=feedback.get('feedback_deadline_physics_s')
        physics=[e for e in events if e.get('stage')=='physics_input' and e.get('in_fixed_step') is True]
        if (feedback.get('target_lane_index')!=parent['target_lane'] or feedback.get('local_candidate_eligible') is not True
                or type(source) not in (int,float) or type(deadline) not in (int,float)
                or not source<=received_epoch<=deadline
                or not {'received','input_update','physics_input'}<={e.get('stage') for e in events}
                or not physics or min(e['physics_time_s'] for e in physics)>deadline
                or any(e.get('deadline_physics_s')!=deadline for e in events)):
            failures.append('native_departure_not_bound_to_original_current_physics_command')
    completion=None
    if commits:
        c=commits[0]
        if not parent['start_time_s']<=t[c]<=parent['end_time_s']:
            failures.append('commit_outside_registered_departure_window')
        if rows[c].get('departure_experiment',{}).get('experiment_permission') is not True:
            failures.append('missing_separate_experimental_departure_attribution')
        completion=next((i for i in range(c+1,len(t)) if rows[i].get('lane_change_reason')=='cooldown'),None)
        if completion is None or not 0<t[completion]-t[c]<=parent['horizon_s']:
            failures.append('selected_maneuver_completion_outside_original_horizon')
    if returns['status']!='PASS':failures.append('original_physical_return_source_gate')
    expected_returns=1 if cell['family']=='recovery' else 0
    if len(returns['accepted'])!=expected_returns or returns['declined']:
        failures.append('registered_actual_recovery_or_continuation')
    layout=list(network.curves[network.topology.root_road_id].road.section(0.).layout(0.).values())
    final_lane=parent['origin_lane'] if cell['family'] in ('keep','recovery') else parent['target_lane']
    final_offset=layout[final_lane][0]
    if cell['family']=='keep':tail=np.ones(len(t),bool)
    elif completion is not None:tail=t>=t[completion]+3.
    else:tail=np.zeros(len(t),bool)
    if not tail.any() or np.any(abs(offset[tail]-final_offset)>.3):
        failures.append('physical_registered_lane_continuation')
    # Actual signal/rendering and every private truth audit are cross-checked.
    observed=[parse_observation(x,expected_frame=int(frames[i]),actor_count=n)
        for i,x in enumerate(f['vehicle/traffic_driver_response_observation_json'][:])]
    audits=[_object(x) for x in f['vehicle/traffic_driver_response_audit_json'][:]]
    applied=[_object(x) if x.strip() else None for x in f['vehicle/ego_applied_indication_json'][:]]
    if not len(observed)==len(audits)==len(applied)==len(t):raise ValueError('Complete signal/native audit rows required')
    truth={'open':1,'hold':2,'close':3}[cell['truth_branch']]
    modes=[0]*n;modes[subject_index]=truth
    idm=ACCParams.from_config(_object(f['meta/runtime_config_json'][0])['acc'])
    expected_traits=dict(idmMaxAccelMps2=idm.max_accel_mps2,deltaMps=domain.bounds.delta_mps,delayS=domain.bounds.delay_s,
        rateMps2=domain.bounds.rate_mps2,jerkMps3=domain.bounds.jerk_mps3,rangeM=domain.bounds.range_m)
    events={};lit=set()
    for i,(o,a,p) in enumerate(zip(observed,audits,applied)):
        if a!={'schema':1,'unityFrameCount':int(frames[i]),'actorIds':list(range(n)),'modes':modes}:
            failures.append('registered_complete_native_truth_audit')
        subject=o['actors'][subject_index]
        if subject['capable'] is not True or any(abs(subject[k]-value)>1e-9 for k,value in expected_traits.items()):
            failures.append('registered_response_operating_traits')
        if any(o['actors'][j]['capable'] is not False for j in range(n) if j!=subject_index):
            failures.append('unregistered_potential_responder')
        if p is None:
            if t[i]>=parent['signal_start_time_s'] or o['targetLane']!=-1 or o['side']!=0 or o['lit'] is not False:
                failures.append('missing_native_indication_outside_inactive_startup')
            continue
        if o['signalProbe'] is not False or (o['targetLane'],o['side'])!=(p['target_lane'],p['side']):
            failures.append('actual_rendered_signal_and_native_application_differ')
        if p['target_lane']>=0:lit.add(bool(o['lit']))
        for e in p['events']:
            if e['event_seq'] in events and events[e['event_seq']]!=e:failures.append('native_signal_event_changed')
            events[e['event_seq']]=e
        if not np.allclose([x['effectiveDesiredMps'] for x in o['actors']],f['vehicle/traffic_actor_desired_speed_mps'][i,:n],rtol=1e-6,atol=2e-6):
            failures.append('same_body_native_preference_diagnostics_differ')
    if sorted(events)!=[1,2] or lit!={False,True}:failures.append('one_complete_actual_blinking_signal_episode_required')
    if events:
        start=events.get(1,{}).get('physics_time_s',math.inf);end=events.get(2,{}).get('physics_time_s',-math.inf)
        if not start<end or start!=activation['first_application']['receipt']['first_applied_event']['physics_time_s']:
            failures.append('actual_signal_episode_identity')
        planned_end=(returns['accepted'][0]['source_time_s'] if cell['family']=='recovery' and returns['accepted']
            else float(t[completion]) if completion is not None else parent['signal_end_time_s'])
        cancellation=events.get(2,{})
        cancelled=commands.get((cancellation.get('trace_session'),cancellation.get('trace_seq')),{})
        cancelled_source=cancelled.get('source',{}).get('feedback',{}).get('input_physics_time_s',-1)
        if (cancellation.get('target_lane')!=-1 or cancelled_source<planned_end
                or cancellation.get('physics_time_s',-1)<planned_end):
            failures.append('actual_signal_cancellation_precedes_registered_own_purpose')
        for e in events.values():
            c=commands.get((e.get('trace_session'),e.get('trace_seq')))
            fb=c.get('source',{}).get('feedback',{}) if c else {};req=fb.get('indication_request',{})
            effective=e.get('feedback_deadline_physics_s');et=e.get('physics_time_s')
            stages=[x for x in native if (x.get('session'),x.get('command_seq'))==(e.get('trace_session'),e.get('trace_seq'))]
            if (e.get('accepted') is not True or req.get('target_lane')!=e.get('target_lane')
                    or req.get('experiment_sha256')!=parent_sha256 or req.get('experiment_case_id')!=parent['case_id']
                    or fb.get('local_candidate_eligible') is not True
                    or type(effective) not in (int,float) or not math.isfinite(effective)
                    or not fb.get('input_physics_time_s',math.inf)<=et<=effective
                    or fb.get('feedback_deadline_physics_s')!=effective
                    or not {'received','input_update','physics_input'}<={x.get('stage') for x in stages}
                    or any(x.get('deadline_physics_s')!=effective for x in stages)
                    or not any(x.get('stage')=='physics_input' and x.get('in_fixed_step') is True
                        and x.get('physics_time_s')==et and x.get('unity_frame_count')==e.get('unity_frame_count') for x in stages)):
                failures.append('actual_signal_transition_lacks_original_native_command_application')
        idx=int(np.searchsorted(t,start));after=int(np.searchsorted(t,start+8.))
        if idx>=len(t) or after>=len(t):failures.append('full_original_physical_response_window_missing')
        else:
            role=cell['initial_relative_role'];mode=cell['truth_branch']
            delta=float(av[after,subject_index]-av[max(0,idx-1),subject_index])
            direction=role*(1 if mode=='open' else -1)
            state=observed[after]['actors'][subject_index]
            if mode!='hold' and (direction*delta<.25 or direction*state['offsetMps']<domain.bounds.delta_mps*.99):
                failures.append('original_signed_physical_response_not_exercised')
            if mode=='hold' and not cell['collection']['coupled'] and abs(delta)>.1:
                failures.append('free_response_holding_control_changed_speed')
            for i,o in enumerate(observed):
                a=o['actors'][subject_index]
                if start<=t[i]<end and a['phase']>0 and a['role']!=role:
                    failures.append('initial_actual_geometry_role_not_latched')
                if mode=='hold' and abs(a['offsetMps'])>1e-6:
                    failures.append('holding_response_changed_its_base_preference')
    if abs(observed[-1]['actors'][subject_index]['offsetMps'])>1e-6 or observed[-1]['targetLane']!=-1:
        failures.append('final_actual_cancellation_not_settled')
    used=[p for p in forecasts if p.get('scored_points',0)>0]
    phases={observed[p['frame']]['actors'][subject_index]['phase'] for p in used}
    needed={1,3} if cell['truth_branch']=='hold' else {1,2,3,4}
    if not needed<=phases:failures.append('every_applicable_native_response_phase_not_scored')
    roles={p['role'] for p in used};required={'executed_keep'}
    if cell['family']=='departure':required|={'executed_commit','executed_continuation'}
    elif cell['family']=='recovery':required|={'executed_recovery'}
    if not required<=roles:failures.append('registered_executed_forecast_roles_missing')
    coupling=None
    if cell['collection']['coupled']:
        active=(t>=events.get(1,{}).get('physics_time_s',math.inf))&(t<events.get(2,{}).get('physics_time_s',-math.inf))
        weights=np.r_[dt,0.]*active
        kind=np.asarray(f['vehicle/traffic_actor_leader_kind'][:,:n],float)
        accel=np.asarray(f['vehicle/traffic_actor_idm_accel_mps2'][:,:n],float)
        desired=np.asarray(f['vehicle/traffic_actor_desired_speed_mps'][:,:n],float)
        duration=np.sum(weights[:,None]*((kind==1)&(desired-av>=.25)&(accel<-.05)),axis=0)
        ego_seconds=float(np.dot(weights,np.any(kind==2,axis=1)))
        own_span=float(np.ptp(v[active])) if active.any() else 0.
        if not np.any(duration>=.5) or ego_seconds<.5 or own_span<.25:
            failures.append('registered_coupled_actor_and_ego_transient_not_exercised')
        coupling=dict(actor_following_response_s=duration.tolist(),actor_following_ego_s=ego_seconds,active_ego_speed_span_mps=own_span)
    return dict(schema='response_whole_drive_mechanism_v1',status='PASS' if not failures else 'NOT_MET',
        failures=sorted(set(failures)),commits=commits,completion_frame=completion,
        native_commit_identities=[list(x) for x in native_identity],native_max_samples=max(samples) if samples else 0,
        startup_unavailable_receipt_rows=startup,scored_native_phases=sorted(phases),required_native_phases=sorted(needed),
        scored_roles=sorted(roles),required_roles=sorted(required),coupling=coupling,
        native_private_truth_used_for_audit_only=True,authority=False,
        physical_response_policy='Original 8s signed 0.25m/s physical effect; holding offset remains zero while coupled IDM motion is independently graded',
        **({'native_observation_truth':native_truth.evidence()} if native_truth is not None else {}))
