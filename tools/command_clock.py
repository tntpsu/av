"""Command/image clock provenance; never infer application time from host clocks."""
from collections import Counter, defaultdict
import json
import math
import numpy as np
from physics_clock_contract import parse_physics_clock


FIELDS = ('vehicle/control_client_events_json', 'vehicle/command_trace_events_json')


def _decode(raw):
    if isinstance(raw, bytes): raw = raw.decode('utf-8')
    if not isinstance(raw, str) or not raw or len(raw) > 8*1024*1024:
        raise ValueError('missing_or_oversize_trace_batch')
    value = json.loads(raw)
    if not isinstance(value, dict): raise ValueError('invalid_trace_batch')
    return value


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _key(event):
    session, seq = event.get('session'), event.get('command_seq')
    if not isinstance(session,str) or not 0 < len(session) <= 128 or not _int(seq,1):
        raise ValueError('invalid_command_identity')
    return session, seq


def _merge(raw_batches, schema, failures):
    events = {}; batches=[]
    for row,raw in enumerate(raw_batches):
        try:
            batch=_decode(raw)
            if batch.get('schema') != schema or not isinstance(batch.get('events'),list):
                raise ValueError('invalid_trace_schema')
            if not _int(batch.get('last_event_seq')): raise ValueError('invalid_batch_sequence')
            if schema=='python_control_events_v1' and batch.get('dropped_event_count',0):
                raise ValueError('client_journal_overflow')
            for event in batch['events']:
                if not isinstance(event,dict) or not _int(event.get('event_seq'),1): raise ValueError('invalid_event_sequence')
                identity=_key(event)
                sequence=event['event_seq']
                event_key=(identity[0],sequence) if schema=='python_control_events_v1' else sequence
                if sequence > batch['last_event_seq']: raise ValueError('event_after_batch_sequence')
                if event_key in events and events[event_key]!=event: raise ValueError('conflicting_repeated_event')
                events[event_key]=event
            batches.append((row,batch))
        except (ValueError,TypeError,UnicodeError) as error:
            failures.append(dict(row=row,reason=str(error),stream=schema))
    groups=defaultdict(list)
    for key in events: groups[key[0] if isinstance(key,tuple) else 'unity'].append(key[1] if isinstance(key,tuple) else key)
    for group,seqs in groups.items():
        seqs=sorted(seqs);gaps=seqs[0]-1+sum(b-a-1 for a,b in zip(seqs,seqs[1:]))
        if gaps: failures.append(dict(reason='journal_sequence_gap',stream=schema,session=group,missing=gaps))
    return list(events.values()),batches


def _source(source, camera_index):
    if not isinstance(source,dict) or source.get('schema')!='control_source_v1': raise ValueError('invalid_source_context')
    writer=source.get('writer')
    if writer not in ('camera','interframe'): raise ValueError('non_primary_writer:'+str(writer))
    camera, vehicle=source.get('camera'),source.get('vehicle')
    if not isinstance(camera,dict) or not isinstance(vehicle,dict):raise ValueError('missing_source_clocks')
    fid=camera.get('selected_frame_id')
    if not _int(fid) or camera.get('source_frame_id')!=fid: raise ValueError('source_image_identity_mismatch')
    if fid not in camera_index:raise ValueError('source_image_not_in_recording')
    stored=camera_index[fid]
    if camera.get('physics_clock_json')!=stored['raw'] or camera.get('unity_frame_count')!=stored['unity_frame']:
        raise ValueError('source_image_clock_differs_from_recorded_image')
    if stored['source_id']!=fid:raise ValueError('recorded_image_source_identity_mismatch')
    c=parse_physics_clock(camera.get('physics_clock_json'),expected_kind='camera',expected_frame_id=fid,
                          expected_unity_frame_count=camera.get('unity_frame_count'))
    v=parse_physics_clock(vehicle.get('physics_clock_json'),expected_kind='vehicle',expected_unity_frame_count=vehicle.get('unity_frame_count'))
    if c.clock is None or v.clock is None or not c.clock.pose_clock_supported or not v.clock.pose_clock_supported:
        raise ValueError('source_physics_clock_unavailable')
    if any(clock.simulation_time_s-clock.physics_time_s>clock.fixed_delta_time_s+1e-6 for clock in (c.clock,v.clock)):
        raise ValueError('source_pose_phase_exceeds_recorded_step')
    return writer,fid,c.clock,v.clock


def _startup_copy_before_first_physics(recording, row, batch, first_use, unity, enqueued):
    """Identify one unavailable startup step; never award command authority.

    A render Update can copy the first traced command after the recorded fixed
    step. Require its exact native epoch, a matching first physical-use identity
    in the immediately following fixed step, and independent recorded pose time.
    Missing identity after first use or a wider/unknown window remains an error.
    """
    if (first_use is None or batch.get('physics_mode') != 'missing_trace' or
            batch.get('active_physics_session') != '' or batch.get('active_physics_command_seq') != 0):
        return False
    epoch = batch.get('latest_physics_time_s')
    if not _finite(epoch) or not epoch < first_use['physics_time_s'] or _key(first_use) not in enqueued:
        return False
    if 'vehicle/physics_clock_json' not in recording or 'vehicle/unity_frame_count' not in recording:
        return False
    raw = recording['vehicle/physics_clock_json'][row]
    raw = raw.decode('utf-8') if isinstance(raw, bytes) else raw
    clock = parse_physics_clock(raw, expected_kind='vehicle',
                                expected_unity_frame_count=int(recording['vehicle/unity_frame_count'][row]))
    if (clock.clock is None or not clock.clock.pose_clock_supported or
            abs(clock.clock.physics_time_s-epoch) > 1e-9 or
            first_use['physics_time_s']-epoch > clock.clock.fixed_delta_time_s+1e-9):
        return False
    copies = [e for e in unity if e.get('stage') == 'input_update' and _key(e) == _key(first_use)]
    return any(e.get('in_fixed_step') is False and _finite(e.get('physics_time_s')) and
               abs(e['physics_time_s']-epoch) <= 1e-9 and _finite(e.get('simulation_time_s')) and
               epoch < e['simulation_time_s'] <= first_use['physics_time_s']+1e-9 and
               e['event_seq'] < first_use['event_seq'] for e in copies)


def analyze_command_clock(recording):
    result=dict(supported=False,qualified_for_control=False,failures=[],applied=[],commands=[],physics_rows={},summary={})
    if not any(name in recording for name in FIELDS):return dict(result,reason='missing_command_trace_fields')
    if any(name not in recording for name in FIELDS):return dict(result,reason='partial_command_trace_fields')
    failures=result['failures'];raw_client=list(recording[FIELDS[0]][:]);raw_unity=list(recording[FIELDS[1]][:])
    if len(raw_client)!=len(raw_unity):return dict(result,reason='command_trace_fields_not_aligned')
    if not any(bool(raw) for raw in raw_client+raw_unity):return dict(result,reason='missing_command_trace_values')
    for stream,raw in [('client',raw_client),('unity',raw_unity)]:
        field='control_trace/tail_'+stream+'_json'
        if field in recording:raw.extend(recording[field][:])
    clients,client_batches=_merge(raw_client,'python_control_events_v1',failures)
    unity,unity_batches=_merge(raw_unity,'unity_control_events_v1',failures)
    enqueued={};client_by_key=defaultdict(list);unity_by_key=defaultdict(list)
    for event in clients:
        key=_key(event);client_by_key[key].append(event)
        if not _finite(event.get('host_monotonic_s')): failures.append(dict(reason='invalid_host_event_time',key=list(key)))
        if event.get('stage')=='enqueued':
            if key in enqueued:failures.append(dict(reason='duplicate_enqueue_identity',key=list(key)))
            enqueued[key]=event
    previous_fixed=-math.inf;previous_render=-math.inf;previous_frame=-1
    for event in sorted(unity,key=lambda e:e['event_seq']):
        key=_key(event);unity_by_key[key].append(event)
        if event.get('stage') not in ('received','input_update','physics_input','receipt_conflict','feedback_expired'):
            failures.append(dict(reason='unknown_unity_command_stage',event_seq=event['event_seq']))
        sim,phy=event.get('simulation_time_s'),event.get('physics_time_s')
        valid=(_finite(sim) and _finite(phy) and 0<=phy<=sim+1e-9 and phy>=previous_fixed-1e-9 and
               _int(event.get('unity_frame_count')) and event['unity_frame_count']>=previous_frame and type(event.get('in_fixed_step')) is bool and
               all(_finite(event.get(k)) for k in ['steering','throttle','brake']))
        if valid:
            if event['in_fixed_step']:
                valid=abs(sim-phy)<=1e-9
            else:
                valid=sim>=previous_render-1e-9
        if not valid:failures.append(dict(reason='invalid_or_backward_unity_event_clock',event_seq=event['event_seq']))
        else:
            previous_fixed=phy;previous_frame=event['unity_frame_count']
            if not event['in_fixed_step']:previous_render=sim
        if event.get('stage')=='receipt_conflict':failures.append(dict(reason='identity_reused_with_changed_controls',key=list(key)))
        if event.get('stage') in ('physics_input','feedback_expired') and event.get('in_fixed_step') is not True:
            failures.append(dict(reason='physics_input_outside_fixed_step',key=list(key)))
        if event.get('stage')=='input_update' and event.get('in_fixed_step') is not False:
            failures.append(dict(reason='input_copy_inside_fixed_step',key=list(key)))
    camera_index={}
    needed=['camera/frame_ids','camera/capture_source_frame_id','camera/capture_unity_frame_count','camera/physics_clock_json']
    if all(field in recording for field in needed):
        arrays=[recording[field][:] for field in needed]
        if len({len(a) for a in arrays})!=1:failures.append(dict(reason='camera_fields_not_aligned'))
        else:
            for fid,source,frame,raw in zip(*arrays):
                raw=raw.decode('utf-8') if isinstance(raw,bytes) else raw
                if int(fid) in camera_index:failures.append(dict(reason='duplicate_recorded_image_id',frame_id=int(fid)))
                camera_index[int(fid)]=dict(source_id=int(source),unity_frame=int(frame),raw=raw)
    for key,events in unity_by_key.items():
        for expiry in (e for e in events if e.get('stage')=='feedback_expired'):
            try:
                deadline=expiry.get('deadline_physics_s')
                if not _finite(deadline) or deadline<0 or expiry['physics_time_s']<=deadline+1e-9:
                    raise ValueError('nonexpired_command_reported_as_feedback_expiry')
                command=enqueued.get(key)
                if command is None:raise ValueError('expiry_identity_missing_client_enqueue')
                source=command.get('source') or {}
                _source(source,camera_index)
                expected=(source.get('feedback') or {}).get('feedback_deadline_physics_s')
                if not _finite(expected) or abs(deadline-expected)>1e-9:
                    raise ValueError('expiry_deadline_differs_from_source_contract')
                received=[e for e in events if e['stage']=='received' and e['event_seq']<expiry['event_seq']]
                if not received or abs(received[0].get('deadline_physics_s',-1)-deadline)>1e-9:
                    raise ValueError('expiry_without_matching_received_deadline')
                if expiry['throttle']>1e-9 or expiry['brake']<.5-1e-6:
                    raise ValueError('expired_feedback_not_in_controlled_stop')
            except (ValueError,TypeError,KeyError) as error:
                failures.append(dict(reason=str(error),key=list(key)))

    applied=[]
    for key,events in unity_by_key.items():
        physics=[e for e in events if e.get('stage')=='physics_input']
        if not physics:continue
        first=min(physics,key=lambda e:e['event_seq']);command=enqueued.get(key)
        item=dict(session=key[0],command_seq=key[1],physics_time_s=first['physics_time_s'],status='unavailable')
        applied.append(item)
        try:
            if command is None:raise ValueError('applied_identity_missing_client_enqueue')
            source=command.get('source') or {};writer=source.get('writer')
            item['writer']=writer
            if writer=='rolling_start':
                item['status']='startup_without_image';continue
            writer,fid,capture,sensor=_source(source,camera_index)
            received=[e for e in events if e.get('stage')=='received' and e['event_seq']<first['event_seq']]
            copied=[e for e in events if e.get('stage')=='input_update' and e['event_seq']<first['event_seq']]
            if not received or not copied:raise ValueError('missing_receive_or_input_copy_stage')
            receive=min(received,key=lambda e:e['event_seq']);copy=min(copied,key=lambda e:e['event_seq'])
            if not (receive['event_seq']<copy['event_seq']<first['event_seq'] and
                    max(capture.simulation_time_s,sensor.simulation_time_s)<=receive['simulation_time_s']+1e-9 and
                    max(capture.physics_time_s,sensor.physics_time_s)<=receive['physics_time_s']+1e-9 and
                    receive['simulation_time_s']<=copy['simulation_time_s']+1e-9<=first['physics_time_s']+2e-9):
                raise ValueError('noncausal_source_or_application_stages')
            deadline=receive.get('deadline_physics_s',-1.)
            if not _finite(deadline):raise ValueError('invalid_received_feedback_deadline')
            feedback=source.get('feedback') or {}
            if feedback.get('reference_source') in ('camera_lane_map_context','camera_lane_map_context_change_path'):
                state=feedback.get('state') or {}
                if (state.get('observation_frame_id')!=fid or not _finite(state.get('time_s')) or
                        not _finite(state.get('observation_time_s')) or abs(state['time_s']-sensor.physics_time_s)>1e-9 or
                        abs(state['observation_time_s']-capture.physics_time_s)>1e-9):
                    raise ValueError('writer_feedback_state_does_not_match_its_independent_source_clocks')
            if deadline>=0:
                expected=feedback.get('feedback_deadline_physics_s')
                if not _finite(expected) or abs(deadline-expected)>1e-9:
                    raise ValueError('received_feedback_deadline_differs_from_source_contract')
                if first['physics_time_s']>deadline+1e-9:
                    raise ValueError('expired_feedback_attributed_as_fresh_physics_input')
            controls=command.get('controls',{})
            if any(not _finite(controls.get(k)) or abs(controls[k]-receive[k])>1e-6 for k in ['steering','throttle','brake']):
                raise ValueError('received_controls_differ_from_enqueued_command')
            item.update(status='verified',writer=writer,source_feedback=feedback,feedback_deadline_physics_s=deadline,source_frame_id=fid,capture_physics_time_s=capture.physics_time_s,
                        capture_render_time_s=capture.simulation_time_s,
                        capture_to_physics_ms=1000*(first['physics_time_s']-capture.physics_time_s),
                        image_capture_to_physics_ms=1000*(first['physics_time_s']-capture.simulation_time_s),
                        capture_to_receive_ms=1000*(receive['simulation_time_s']-capture.physics_time_s),
                        receive_to_input_copy_ms=1000*(copy['simulation_time_s']-receive['simulation_time_s']),
                        input_copy_to_physics_ms=1000*(first['physics_time_s']-copy['simulation_time_s']),
                        sensor_to_physics_ms=1000*(first['physics_time_s']-sensor.physics_time_s))
        except (ValueError,TypeError,KeyError) as error:
            item['reason']=str(error);failures.append(dict(reason=str(error),key=list(key)))
    physics_rows=Counter();active_ages=[]
    traced_uses=[e for e in unity if e.get('stage') in ('physics_input','feedback_expired') and _finite(e.get('physics_time_s'))]
    first_use=min(traced_uses,key=lambda e:e['event_seq']) if traced_uses else None
    startup_unavailable_frames=[]
    applied_by_key={(a['session'],a['command_seq']):a for a in applied}
    for row,batch in unity_batches[:len(recording[FIELDS[1]])]:
        owned,available=batch.get('physics_av_owned'),batch.get('physics_source_available')
        if owned is True:
            physics_rows['av_owned']+=1
            if available is True:
                physics_rows['source_available']+=1
                active=(batch.get('active_physics_session'),batch.get('active_physics_command_seq'))
                if active not in applied_by_key:
                    failures.append(dict(reason='active_physics_identity_without_application_event',row=row))
                active_command=applied_by_key.get(active,{})
                deadline=active_command.get('feedback_deadline_physics_s',-1.)
                if _finite(deadline) and deadline>=0 and _finite(batch.get('latest_physics_time_s')) and batch['latest_physics_time_s']>deadline+1e-9:
                    failures.append(dict(reason='held_expired_feedback_attributed_as_fresh',row=row))
                if active_command.get('status')=='verified' and _finite(batch.get('latest_physics_time_s')):
                    active_ages.append(dict(row=row,session=active[0],command_seq=active[1],writer=active_command['writer'],
                        pose_age_ms=1000*(batch['latest_physics_time_s']-active_command['capture_physics_time_s']),
                        image_capture_age_ms=1000*(batch['latest_physics_time_s']-active_command['capture_render_time_s'])))
                if 'vehicle/physics_clock_json' in recording:
                    raw=recording['vehicle/physics_clock_json'][row]
                    raw=raw.decode('utf-8') if isinstance(raw,bytes) else raw
                    frame=int(recording['vehicle/unity_frame_count'][row]) if 'vehicle/unity_frame_count' in recording else None
                    parsed=parse_physics_clock(raw,expected_kind='vehicle',expected_unity_frame_count=frame)
                    if (parsed.clock is None or not parsed.clock.pose_clock_supported or
                            not _finite(batch.get('latest_physics_time_s')) or
                            abs(batch['latest_physics_time_s']-parsed.clock.physics_time_s)>1e-9):
                        failures.append(dict(reason='active_physics_epoch_disagrees_with_recorded_pose',row=row))
                else:failures.append(dict(reason='missing_recorded_vehicle_physics_clock',row=row))
            else:
                physics_rows['unavailable']+=1
                if batch.get('physics_mode')=='camera_feedback_deadline_exceeded':
                    key=(batch.get('active_physics_session'),batch.get('active_physics_command_seq'))
                    expires=[e for e in unity_by_key.get(key,[]) if e.get('stage')=='feedback_expired']
                    if expires and key in enqueued:
                        physics_rows['expired_safe_stop']+=1
                    else:failures.append(dict(reason='feedback_expiry_without_explicit_command_event',row=row))
                elif _startup_copy_before_first_physics(recording,row,batch,first_use,unity,enqueued):
                    physics_rows['startup_unapplied']+=1
                    startup_unavailable_frames.append(row)
                else:failures.append(dict(reason='av_physics_row_without_trace_identity',row=row))
        elif owned is False:physics_rows['unowned_or_startup']+=1
        else:failures.append(dict(reason='missing_physics_authority_flag',row=row))
    commands=[]
    latest_received=defaultdict(int)
    for item in unity:
        if item.get('stage')=='received':latest_received[item['session']]=max(latest_received[item['session']],item['command_seq'])
    for key,event in enqueued.items():
        ce=client_by_key[key];ue=unity_by_key[key]
        ce=sorted(ce,key=lambda e:e['event_seq'])
        host=[e.get('host_monotonic_s') for e in ce]
        if all(_finite(t) for t in host) and any(b<a for a,b in zip(host,host[1:])):
            failures.append(dict(reason='backward_host_command_journal',key=list(key)))
        if any(e['stage']=='feedback_expired' for e in ue):stage='expired_feedback_safe_stop'
        elif any(e['stage']=='physics_input' for e in ue):stage='physics_input'
        elif any(e['stage']=='input_update' for e in ue):stage='input_update'
        elif any(e['stage']=='received' for e in ue):stage='received'
        elif any(e['stage']=='superseded_before_send' for e in ce):stage='superseded_before_send'
        elif any(e['stage']=='http_error' for e in ce):stage='http_error_or_unobserved'
        elif not any(e['stage']=='http_attempt' for e in ce):stage='queued_or_end_censored'
        elif key[1]<latest_received[key[0]]:stage='unobserved_before_newer_receipt'
        else:stage='posted_or_end_censored'
        commands.append(dict(session=key[0],command_seq=key[1],writer=(event.get('source') or {}).get('writer'),furthest_stage=stage))
    verified=[a for a in applied if a['status']=='verified']
    summary=dict(enqueued_commands=len(enqueued),client_events=len(clients),unity_events=len(unity),physics_applied_commands=len(applied),
                 verified_primary_commands=len(verified),startup_commands=sum(a['status']=='startup_without_image' for a in applied),
                 unavailable_applied_commands=sum(a['status']=='unavailable' for a in applied),failures=len(failures),
                 writer_counts=dict(Counter(a.get('writer','unknown') for a in verified)),
                 feedback_label_counts=dict(Counter((enqueued[(a['session'],a['command_seq'])].get('source') or {}).get('feedback_source','unknown') for a in verified)),command_outcomes=dict(Counter(c['furthest_stage'] for c in commands)))
    for field in ['capture_to_physics_ms','image_capture_to_physics_ms','capture_to_receive_ms','receive_to_input_copy_ms','input_copy_to_physics_ms','sensor_to_physics_ms']:
        values=[a[field] for a in verified]
        summary[field]=dict(zip(['min','p50','p95','p99','max'],map(float,np.percentile(values,[0,50,95,99,100])))) if values else None
    summary['expired_feedback_commands']=sum(any(e.get('stage')=='feedback_expired' for e in events) for events in unity_by_key.values())
    # Tail delivery can outlive the recorded vehicle poses. Preserve both counts;
    # no tail expiry receives freshness/availability credit in the drive.
    last_pose=None
    if 'vehicle/physics_clock_json' in recording and len(recording['vehicle/physics_clock_json']):
        raw=recording['vehicle/physics_clock_json'][-1]
        raw=raw.decode('utf-8') if isinstance(raw,bytes) else raw
        parsed=parse_physics_clock(raw,expected_kind='vehicle')
        if parsed.clock is not None and parsed.clock.pose_clock_supported:last_pose=parsed.clock.physics_time_s
    expiries=[e for events in unity_by_key.values() for e in events if e.get('stage')=='feedback_expired']
    summary['last_recorded_pose_physics_time_s']=last_pose
    summary['expiry_events_during_recorded_pose_interval']=sum(last_pose is not None and e['physics_time_s']<=last_pose+1e-9 for e in expiries)
    summary['expiry_events_after_last_recorded_pose_tail']=sum(last_pose is not None and e['physics_time_s']>last_pose+1e-9 for e in expiries)
    summary['expiry_events_without_recorded_pose_bound']=sum(last_pose is None for e in expiries)

    summary['startup_unapplied_physics_rows']=len(startup_unavailable_frames)
    summary['beyond_research_200ms']=sum(a['capture_to_physics_ms']>.2*1000+1e-6 for a in verified)
    for field in ('pose_age_ms','image_capture_age_ms'):
        values=[a[field] for a in active_ages]
        summary['sampled_active_'+field]=dict(zip(['min','p50','p95','p99','max'],map(float,np.percentile(values,[0,50,95,99,100])))) if values else None
    summary['sampled_held_beyond_research_200ms']=sum(a['pose_age_ms']>200+1e-6 for a in active_ages)
    for field,start_stage,end_stage in [('host_queue_ms','enqueued','http_attempt'),('host_http_roundtrip_ms','http_attempt','http_complete')]:
        values=[]
        for events in client_by_key.values():
            start=[e['host_monotonic_s'] for e in events if e['stage']==start_stage and _finite(e.get('host_monotonic_s'))]
            end=[e['host_monotonic_s'] for e in events if e['stage']==end_stage and _finite(e.get('host_monotonic_s'))]
            if start and end:values.append(1000*(min(end)-min(start)))
        summary[field]=dict(zip(['min','p50','p95','p99','max'],map(float,np.percentile(values,[0,50,95,99,100])))) if values else None

    return dict(result,supported=True,reason='direct_command_image_application_provenance',applied=applied,commands=commands,
                physics_rows=dict(physics_rows),startup_unavailable_frames=startup_unavailable_frames,active_timing_rows=active_ages,summary=summary,pass_metadata_gate=bool(verified) and not failures)
