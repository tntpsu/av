"""Audit actual common-command application/rendering; no prediction authority."""
import json,math
import numpy as np
from driver_response_contract import parse_observation

def scored_sources(forecasts,packets):
    result=[]
    for source in forecasts:
        if source['scored_points']<=0:continue
        frame=source['frame']
        if type(frame) is not int or not 0<=frame<len(packets):raise ValueError('Original scored source row required')
        result.append(source)
    return result

def assess_signals(*,times,frames,applied,rendered,enqueued,native_events,program,experiment_sha256,case_id,expected_owner='signal_only_development'):
    failures=[];events={};on_rows={k:[] for k in range(0,len(program.events),2)};startup_missing=[]
    if not(len(times)==len(frames)==len(applied)==len(rendered)) or not len(times):
        raise ValueError('Complete same-row native signal evidence required')
    first_valid=next((i for i,p in enumerate(applied) if p is not None),None)
    if first_valid is None:
        failures.append('actual_application_receipt_never_available');first_valid=len(applied)
    elif (times[first_valid]>=program.events[0][0] or applied[first_valid].get('target_lane')!=-1
        or applied[first_valid].get('last_event_seq')!=0 or applied[first_valid].get('events')!=[]):
        failures.append('actual_history_does_not_precede_signal_episode')
    commands={}
    for row in enqueued:
        for e in row.get('events',[]):
            if e.get('stage')=='enqueued':
                key=(e.get('session'),e.get('command_seq'))
                if key in commands and commands[key]!=e:failures.append('contradictory_common_command_identity')
                commands[key]=e
    for i,(t,frame,p,r) in enumerate(zip(times,frames,applied,rendered)):
        if p is None:
            actors=r.get('actors',[])
            if (i>=first_valid or t>=program.events[0][0] or r.get('targetLane')!=-1 or r.get('side')!=0 or r.get('lit') is not False
                or len(actors)!=3 or any(a.get('phase')!=0 or a.get('offsetMps')!=0 for a in actors)):
                failures.append('application_receipt_missing_outside_inactive_startup_prefix')
            startup_missing.append(i);continue
        if (p.get('schema')!='native_applied_indication_v1' or p.get('physics_time_s')!=t or p.get('unity_frame_count')!=int(frame)
            or p.get('origin')!='accepted_command' or p.get('dropped_before_seq')!=0):failures.append('same_epoch_actual_command_signal_required')
        if r.get('signalProbe') is not False or r.get('targetLane')!=p.get('target_lane') or r.get('side')!=p.get('side'):
            failures.append('actual_signal_rendering_disagrees')
        if r.get('lit') and p.get('target_lane',-1)<0:failures.append('cancelled_signal_still_rendered')
        for e in p.get('events',[]):
            seq=e.get('event_seq')
            if seq in events and events[seq]!=e:failures.append('native_transition_identity_changed')
            events[seq]=e
        if p.get('target_lane')==program.target_lane:
            active=max(k for k in on_rows if t>=program.events[k][0])
            on_rows[active].append(i)
    expected=list(range(1,len(program.events)+1))
    if sorted(events)!=expected:failures.append('registered_actual_signal_transitions_not_complete')
    native={}
    for row in native_events:
        for event in row.get('events',[]):
            key=(event.get('session'),event.get('command_seq'))
            native.setdefault(key,{})[event.get('event_seq')]=event
    details=[]
    for seq,(when,target) in enumerate(program.events,1):
        e=events.get(seq)
        if e is None:continue
        et=e.get('physics_time_s');key=(e.get('trace_session'),e.get('trace_seq'));published=commands.get(key)
        if (e.get('target_lane')!=target or e.get('side')!=(0 if target<0 else (1 if program.target_lane>program.physical_lane else -1))
            or e.get('accepted') is not True):failures.append('actual_transition_differs_from_program')
        if type(et) not in (int,float) or not math.isfinite(et) or et<when:
            failures.append('program_transition_precedes_planned_own_intent')
        if published is None:failures.append('actual_transition_lacks_common_published_command')
        else:
            feedback=published.get('source',{}).get('feedback',{});request=feedback.get('indication_request',{})
            source=feedback.get('input_physics_time_s');deadline=feedback.get('feedback_deadline_physics_s')
            if (request.get('experiment_case_id')!=case_id or request.get('experiment_sha256')!=experiment_sha256
                or request.get('experiment_owner')!=expected_owner or request.get('target_lane')!=target
                or feedback.get('local_candidate_eligible') is not True
                or type(source) not in (int,float) or type(deadline) not in (int,float)
                or not when<=source<=et<=deadline or program.target_at(source)!=target):
                failures.append('signal_not_bound_to_actual_fresh_experiment_command')
        stages=list(native.get(key,{}).values())
        effective=e.get('feedback_deadline_physics_s')
        if (not {'received','input_update','physics_input'}<={v.get('stage') for v in stages}
            or any(v.get('deadline_physics_s')!=effective for v in stages)
            or not any(v.get('stage')=='physics_input' and v.get('in_fixed_step') is True
                and v.get('physics_time_s')==et and v.get('unity_frame_count')==e.get('unity_frame_count') for v in stages)
            or type(effective) not in (int,float) or not math.isfinite(effective) or et>effective):
            failures.append('signal_differs_from_actual_native_control_application')
        if type(et) in (int,float):
            details.append(dict(seq=seq,target_lane=target,planned_time_s=when,applied_time_s=et,latency_s=et-when,
                                session=key[0],command_seq=key[1]))
    for stage,rows in on_rows.items():
        lights={bool(rendered[i].get('lit')) for i in rows}
        if lights!={False,True}:failures.append('blinking_render_not_exercised_for_each_signal_episode')
    return dict(status='PASS' if not failures else 'NOT_MET',failures=sorted(set(failures)),actual_transitions=details,
                deadline_binding='Original command-clock validation plus exact native receive/copy/physics/application deadline equality;actual application must also be within published deadline',
                native_probe=False,startup_unavailable_receipt_rows=startup_missing,common_command_identities_verified=True if not failures else False)

def assess_motion(*,times,own_station,speed,station,desired,counts,observations,audits,frames,mode,role,signal_report,forecasts,applied,episode_roles=None):
    failures=[];t,own,v,s,v0=map(lambda a:np.asarray(a,dtype=float),(times,own_station,speed,station,desired))
    packets=[parse_observation(p,expected_frame=int(frames[i]),actor_count=3) for i,p in enumerate(observations)]
    truth={'open':1,'hold':2,'close':3}[mode]
    if (any(a.shape!=(len(t),3) for a in (v,s,v0)) or not all(np.isfinite(a).all() for a in (t,own,v,s,v0))
        or not np.all(np.asarray(counts)==3) or np.any(np.diff(t)<0)):
        raise ValueError('Complete stable native traffic identities required')
    for i,line in enumerate(audits):
        if json.loads(line)!={'schema':1,'unityFrameCount':int(frames[i]),'actorIds':[0,1,2],'modes':[0,truth,0]}:
            failures.append('prospectively_registered_world_audit_differs')
        subject=packets[i]['actors'][1]
        if subject['capable'] is not True or any(abs(subject[k]-v)>1e-9 for k,v in dict(deltaMps=1.5,delayS=.75,rateMps2=1,jerkMps3=2,rangeM=75,idmMaxAccelMps2=2).items()):
            failures.append('registered_response_bounds_differ')
        if any(not math.isclose(a['effectiveDesiredMps'],v0[i,j],rel_tol=1e-6,abs_tol=2e-6) for j,a in enumerate(packets[i]['actors'])):
            failures.append('same_epoch_response_preference_mismatch')
    if signal_report['status']!='PASS':failures.append('actual_command_signal_audit_not_met')
    phases=set();episodes=[]
    forecasts=scored_sources(forecasts,packets)
    for source in forecasts:
        if source['scored_points']>0:phases.add(packets[source['frame']]['actors'][1]['phase'])
    needed={1,3} if mode=='hold' else {1,2,3,4}
    if not needed<=phases:failures.append('all_response_phases_not_scored')
    transitions=signal_report['actual_transitions']
    for k in (0,2):
        role=episode_roles[k//2] if episode_roles is not None else role
        if len(transitions)<=k:continue
        start=transitions[k]['applied_time_s'];idx=int(np.searchsorted(t,start));after=min(len(t)-1,int(np.searchsorted(t,start+8)))
        before=max(0,idx-1);observed_role=1 if s[idx,1]-own[idx]>0 else -1
        if observed_role!=role:failures.append('declared_initial_relative_role_not_exercised')
        change=float(v[after,1]-v[before,1]);direction=role*(1 if mode=='open' else -1)
        gap_effect=(1 if mode=='open' else -1)*role*((s[after,1]-own[after])-(s[before,1]-own[before]))
        if mode!='hold':
            if direction*change<.25:failures.append('physical_speed_response_not_exercised')
            if direction*packets[after]['actors'][1]['offsetMps']<1.5*.99:failures.append('declared_response_not_settled')
            if packets[after]['actors'][1]['role']!=role:failures.append('relative_role_not_latched_from_actual_geometry')
            if episode_roles is None and gap_effect<=2.2:failures.append('independent_signed_gap_response_not_exercised')
        elif abs(change)>.1:failures.append('hold_control_changed_speed')
        source_phases={packets[f['frame']]['actors'][1]['phase'] for f in forecasts if f['scored_points']>0
            and start<=t[f['frame']]<transitions[k+1]['applied_time_s']} if len(transitions)>k+1 else set()
        if not ({1,3} if mode=='hold' else {1,2,3})<=source_phases:failures.append('each_accepted_signal_episode_not_scored')
        episodes.append(dict(applied_start_s=start,role=observed_role,actual_actor_speed_change_mps=change,signed_gap_effect_m=float(gap_effect),scored_phases=sorted(source_phases)))
    if abs(packets[-1]['actors'][1]['offsetMps'])>1e-6 or packets[-1]['targetLane']!=-1:
        failures.append('final_actual_cancellation_not_settled')
    dt=np.diff(t);residual=abs(np.diff(s,axis=0)-v[1:]*dt[:,None])
    if np.any(residual>2+12*dt[:,None]**2+1e-4):failures.append('actor_motion_discontinuity_under_original_station_bound')
    return dict(status='PASS' if not failures else 'NOT_MET',failures=sorted(set(failures)),mode=mode,initial_relative_role=episode_roles[0] if episode_roles is not None else role,
                scored_native_phases=sorted(phases),required_phases=sorted(needed),episodes=episodes,
                private_truth_used_only_for_registered_audit=True,new_exit_authority=False,
                signed_gap_effect_interpretation='Joint ego/actor motion during speed preparation; not independent actor-response causality' if episode_roles is not None else 'Signal-only constant ego preparation')
