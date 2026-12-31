"""Bind the first native signal application to its independently replayed source.

This checks real receive/copy/physics identities and original deadlines before
future errors are read. It issues neither a model nor a driving qualification.
"""
from copy import deepcopy
import json
import math

import numpy as np

from av_stack.activation_experiment import source_proof, validate_manifest
from av_stack.departure_experiment import digest, unique_object
from behavior.response_observation import decode_indication


def _object(value):
    return json.loads(value, object_pairs_hook=unique_object)


def inactive_startup_indication(packet,clock,speed):
    """Only the serialized native default before any command; never authority."""
    expected=dict(schema='native_applied_indication_v1',origin='accepted_command',trace_session='',reason='',
        physics_time_s=clock.get('physics_time_s'),unity_frame_count=clock.get('unity_frame_count'),
        state_change_physics_s=0.,episode_start_physics_s=-1.,feedback_deadline_physics_s=-1.,
        target_lane=-1,side=0,accepted=False,source_fresh=False,trace_seq=0,last_event_seq=0,dropped_before_seq=0,events=[])
    return (type(packet) is dict and set(packet)==set(expected) and packet==expected
        and all(type(packet[k]) is bool for k in ('accepted','source_fresh'))
        and all(type(packet[k]) is int for k in ('unity_frame_count','target_lane','side','trace_seq','last_event_seq','dropped_before_seq'))
        and type(packet['physics_time_s']) in (int,float) and math.isfinite(packet['physics_time_s']) and packet['physics_time_s']>=0
        and packet['unity_frame_count']>=0 and type(speed) in (int,float) and math.isfinite(speed) and 0<=speed<6.)


def assess_activation(f, manifest, manifest_sha256, parent, parent_sha256, domain):
    validate_manifest(manifest, parent, parent_sha256)
    events = {}
    commands = {}
    native = {}
    failures = []
    clocks = [_object(v) for v in f['vehicle/physics_clock_json'][:]]
    raw_applied = f['vehicle/ego_applied_indication_json'][:]
    if not clocks or len(raw_applied) != len(clocks):
        raise ValueError('Complete native clock/signal evidence required')
    first_valid = None
    startup=[]
    for i, line in enumerate(raw_applied):
        if not line.strip():
            if first_valid is not None or clocks[i]['physics_time_s'] >= manifest['start_time_s']:
                failures.append('missing_application_history_outside_inactive_startup')
            continue
        p = _object(line)
        if (first_valid is None and clocks[i]['physics_time_s']<manifest['start_time_s']
                and 'vehicle/speed' in f and len(f['vehicle/speed'])==len(clocks)
                and inactive_startup_indication(p,clocks[i],float(f['vehicle/speed'][i]))):
            startup.append(i)
            continue
        try:
            decode_indication(line,time_s=clocks[i]['physics_time_s'],
                unity_frame=clocks[i]['unity_frame_count'],lane_count=parent['lane_count'])
        except (ValueError,KeyError,TypeError,IndexError,OverflowError) as error:
            failures.append('invalid_native_applied_indication:'+str(error))
        if first_valid is None:
            first_valid = p
            if (clocks[i]['physics_time_s'] >= manifest['start_time_s']
                    or p.get('target_lane') != -1 or p.get('events') != []):
                failures.append('whole_drive_does_not_precede_first_signal')
        if (p.get('schema') != 'native_applied_indication_v1' or p.get('origin') != 'accepted_command'
                or p.get('physics_time_s') != clocks[i]['physics_time_s']
                or p.get('unity_frame_count') != clocks[i]['unity_frame_count']
                or p.get('dropped_before_seq') != 0):
            failures.append('incomplete_or_mixed_epoch_actual_signal_history')
        for event in p.get('events', []):
            seq = event.get('event_seq')
            if seq in events and events[seq] != event:
                failures.append('native_signal_transition_identity_changed')
            events[seq] = event
    for line in f['vehicle/control_client_events_json'][:]:
        for e in _object(line).get('events', []):
            if e.get('stage') != 'enqueued':
                continue
            key = (e.get('session'), e.get('command_seq'))
            if key in commands and commands[key] != e:
                failures.append('contradictory_common_command_identity')
            commands[key] = e
    for line in f['vehicle/command_trace_events_json'][:]:
        for e in _object(line).get('events', []):
            key = (e.get('session'), e.get('command_seq'))
            journal = native.setdefault(key, {})
            seq = e.get('event_seq')
            if seq in journal and journal[seq] != e:
                failures.append('contradictory_native_command_identity')
            journal[seq] = e
    ons = [e for _, e in sorted(events.items()) if e.get('target_lane', -1) >= 0]
    if (not events or sorted(events) != list(range(1, len(events)+1))
            or len(ons) != 1 or ons[0].get('event_seq') != 1):
        failures.append('exactly_one_complete_first_accepted_signal_episode_required')
    first = ons[0] if ons else None
    proof = None
    receipt = None
    capture_basis=None
    if first is not None:
        key = (first.get('trace_session'), first.get('trace_seq'))
        published = commands.get(key)
        try:
            if published is None:
                raise ValueError('first_signal_lacks_common_published_command')
            feedback = published['source']['feedback']
            request = feedback['indication_request']
            selection = request['activation']
            proof = selection['source']
            if (request.get('experiment_sha256') != parent_sha256
                    or request.get('experiment_case_id') != parent['case_id']
                    or request.get('experiment_owner') != 'independent_monitored_departure_development'
                    or selection.get('state') != 'candidate'
                    or selection.get('manifest_sha256') != manifest_sha256
                    or selection.get('source_sha256') != digest(proof)):
                raise ValueError('first_signal_is_not_the_registered_candidate_command')
            captured=feedback.get('activation_native_input')
            if captured is not None:
                if captured!=proof['source_input']:
                    raise ValueError('role_proof_differs_from_independent_common_native_input')
                vehicle=published['source'].get('vehicle',{})
                if (vehicle.get('unity_frame_count')!=captured['unityFrameCount']
                        or vehicle.get('physics_clock_json')!=captured['physicsClockJson']):
                    raise ValueError('independent_native_capture_differs_from_common_vehicle_source')
                capture_basis='independent_common_native_input_v1'
            else:capture_basis='legacy_recorded_native_body_epoch'
            replay = source_proof(captured if captured is not None else proof['source_input'], feedback, manifest, manifest_sha256,
                parent, parent_sha256, domain)
            if replay != proof:
                raise ValueError('independently_replayed_initial_role_source_differs')
            et = first['physics_time_s']
            deadline = proof['feedback_deadline_physics_s']
            side = 1 if parent['target_lane'] > parent['origin_lane'] else -1
            if (first.get('accepted') is not True or first.get('target_lane') != parent['target_lane']
                    or first.get('side') != side or request.get('target_lane') != parent['target_lane']
                    or request.get('side') != side or request.get('lane_count') != parent['lane_count']
                    or not proof['time_s'] <= et <= deadline
                    or feedback.get('feedback_deadline_physics_s') != deadline
                    or first.get('feedback_deadline_physics_s') != deadline):
                raise ValueError('first_signal_does_not_share_its_original_source_and_deadline')
            stages = list(native.get(key, {}).values())
            if (not {'received', 'input_update', 'physics_input'} <= {e.get('stage') for e in stages}
                    or any(e.get('deadline_physics_s') != deadline for e in stages)
                    or not any(e.get('stage') == 'physics_input' and e.get('in_fixed_step') is True
                        and e.get('physics_time_s') == et
                        and e.get('unity_frame_count') == first.get('unity_frame_count') for e in stages)):
                raise ValueError('first_signal_lacks_matching_actual_native_physics_application')
            # Do not trust a request's embedded kinematics in isolation. Bind
            # the original same-body row, retaining its exact stored precision.
            source = proof['source_input']
            indexes = [i for i, c in enumerate(clocks)
                if c.get('unity_frame_count') == source['unityFrameCount']
                and c.get('physics_time_s') == proof['time_s']]
            if not indexes and captured is None:
                raise ValueError('original_signal_source_body_epoch_not_recorded')
            fields = (('trafficActorStationM', 'vehicle/traffic_actor_station_m'),
                ('trafficActorSpeedMps', 'vehicle/traffic_actor_speed_mps'),
                ('trafficActorReaction', 'vehicle/traffic_actor_reaction'), ('speed', 'vehicle/speed'))
            count=len(parent['actor_lanes'])
            for i in indexes:
                if int(f['vehicle/traffic_actor_count'][i])!=count:
                    raise ValueError('original_source_actor_count_differs')
                if (clocks[i] != _object(source['physicsClockJson'])
                        or _object(raw_applied[i]) != _object(source['egoAppliedIndicationJson'])
                        or _object(f['vehicle/response_departure_experiment_json'][i])
                            != _object(source['responseDepartureExperimentJson'])
                        or any(not np.array_equal(np.asarray(source[k], dtype=f[name].dtype),
                            f[name][i][:count] if k!='speed' else f[name][i])
                            for k, name in fields)):
                    raise ValueError('original_signal_source_differs_from_recorded_native_body')
            receipt = dict(schema='response_activation_receipt_v1', manifest_sha256=manifest_sha256,
                first_applied_event=deepcopy(first))
        except (ValueError, KeyError, TypeError, IndexError, StopIteration, OverflowError) as error:
            failures.append(str(error))
    else:
        failures.append('first_signal_never_applied')
    return dict(schema='response_activation_assessment_v1', status='PASS' if not failures else 'NOT_MET',
        failures=sorted(set(failures)), manifest_sha256=manifest_sha256,
        initial_relative_role=manifest['initial_relative_role'], receipt=receipt,
        source_sha256=digest(proof) if proof is not None else None, source=proof,
        **({'inactive_startup_rows':startup} if startup else {}),
        source_capture_basis=capture_basis,
        authority=False, timing='Actual physics application within original command deadline; receipt may arrive later',
        assistance=['complete simulator GT actor kinematics', 'assisted own map station',
                    'camera-supported own physical lane; no real rear/side sensor qualification'])



def audit_activation_sources(f):
    """Recording lint entry point; legacy recordings have no new requirement."""
    from av_stack.exit_route import ExitRouteRuntime
    if 'meta/runtime_config_json' not in f:
        return dict(status='SKIP', checked=0, failures=[], reason='No runtime configuration')
    runtime_config=_object(f['meta/runtime_config_json'][0])
    settings=runtime_config.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
    if not any(k.startswith('activation_experiment_') for k in settings):
        return dict(status='SKIP', checked=0, failures=[], reason='No initial-role child')
    route=None
    try:
        if 'meta/source_config_json' not in f:
            raise ValueError('Original startup configuration required for initial-role lint')
        source=_object(f['meta/source_config_json'][0])
        original=source.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
        if original!=settings:
            raise ValueError('Startup/runtime initial-role settings differ')
        route=ExitRouteRuntime(source,source['behavior']['route_intent']['track_path'])
        rt=route.coordination_runtime;child=rt.activation_experiment;parent=rt.departure_experiment
        result=assess_activation(f,child.value,child.sha256,parent.value,parent.sha256,rt.domain)
        return dict(result,status='PASS' if result['status']=='PASS' else 'FAIL',checked=1)
    except (ValueError,KeyError,TypeError,IndexError,AttributeError,OverflowError,OSError) as error:
        return dict(status='FAIL', checked=0, failures=[str(error)], authority=False)
    finally:
        if route is not None:route.close()


def _journal(f, name, tail=None):
    """Deduplicate original journal events, including the acquisition tail."""
    result={}
    for path in (name,tail):
        if not path or path not in f:continue
        for line in f[path][:]:
            batch=_object(line)
            if batch.get('dropped_event_count',0):
                raise ValueError('Original common journal lost events')
            for event in batch.get('events',[]):
                key=(event.get('session'),event.get('command_seq'),event.get('event_seq'))
                if key in result and result[key]!=event:
                    raise ValueError('Contradictory original command journal identity')
                result[key]=event
    return list(result.values())


def assess_earliest_activation(f, manifest, manifest_sha256, parent, parent_sha256, domain, *, root_road_id):
    """Replay every published pre-application source without consulting futures.

    The independently captured common native input also preserves an interframe
    body epoch that need not coincide with the camera recorder's next row.
    Latest-wins application can belong to a later valid current candidate.
    """
    first=assess_activation(f,manifest,manifest_sha256,parent,parent_sha256,domain)
    failures=list(first['failures'])
    if first['source_capture_basis']!='independent_common_native_input_v1':
        failures.append('independent_common_native_input_capture_required')
    event=(first.get('receipt') or {}).get('first_applied_event')
    commands=[e for e in _journal(f,'vehicle/control_client_events_json','control_trace/tail_client_json')
        if e.get('stage')=='enqueued']
    eligible=[];unavailable=[];examined=0;already_applied=[]
    for e in commands:
        context=e.get('source') or {};camera=context.get('feedback') or {}
        now=camera.get('input_physics_time_s')
        if (type(now) not in (int,float) or not manifest['start_time_s']<=now<=manifest['end_time_s']
                or event is not None and now>event['physics_time_s']):continue
        examined+=1
        key=dict(session=e.get('session'),command_seq=e.get('command_seq'),source_time_s=now)
        raw=camera.get('activation_native_input')
        if not isinstance(raw,dict):
            failures.append('pre_application_source_lacks_independent_native_input')
            continue
        vehicle=context.get('vehicle') or {}
        if (vehicle.get('unity_frame_count')!=raw.get('unityFrameCount')
                or vehicle.get('physics_clock_json')!=raw.get('physicsClockJson')):
            failures.append('pre_application_native_input_and_common_vehicle_source_differ')
            continue
        request=camera.get('indication_request') or {}
        try:
            # The native application can already be visible to a second
            # publisher at the same physics epoch. It is no longer an inactive
            # candidate, and must not be accused of withholding a first signal.
            if event is not None and now==event['physics_time_s']:
                decode_indication(raw['egoAppliedIndicationJson'],time_s=now,
                    unity_frame=raw['unityFrameCount'],lane_count=parent['lane_count'])
                applied=_object(raw['egoAppliedIndicationJson'])
                if applied.get('events'):
                    if applied['events'][0]!=event:
                        failures.append('same_epoch_actual_first_application_identity_differs')
                        raise ValueError('Same-epoch actual first application identity differs')
                    already_applied.append(key)
                    continue
            if camera.get('road_id')!=root_road_id or camera.get('target_lane_index')!=parent['origin_lane']:
                raise ValueError('Current uncommitted root-chart source required')
            proof=source_proof(raw,camera,manifest,manifest_sha256,parent,parent_sha256,domain)
        except (ValueError,KeyError,TypeError,IndexError,StopIteration,OverflowError) as error:
            unavailable.append(dict(key,reason=str(error)))
            if request.get('target_lane',-1)>=0:
                failures.append('ineligible_source_started_first_signal')
            continue
        expected=dict(state='candidate',manifest_sha256=manifest_sha256,source_sha256=digest(proof),source=proof)
        if (request.get('activation')!=expected or request.get('target_lane')!=parent['target_lane']
                or request.get('experiment_sha256')!=parent_sha256
                or request.get('experiment_case_id')!=parent['case_id']):
            failures.append('eligible_current_source_did_not_publish_its_immediate_registered_candidate')
        eligible.append(dict(key,source_sha256=digest(proof),unity_frame_count=proof['unity_frame_count']))
    earliest=min(eligible,key=lambda x:(x['source_time_s'],x['unity_frame_count'],x['session'],x['command_seq'])) if eligible else None
    if earliest is None:failures.append('no_independently_verified_eligible_published_source')
    return dict(schema='response_earliest_activation_assessment_v1',status='PASS' if not failures else 'NOT_MET',
        failures=sorted(set(failures)),first_application=first,earliest_eligible_source=earliest,
        eligible_sources=eligible,unavailable_sources=unavailable,examined_pre_application_sources=examined,
        already_applied_same_epoch_sources=already_applied,
        source_selection='Every current published source before first actual application, original role/range/deadline proof only',
        future_motion_used_for_selection=False,authority=False)
