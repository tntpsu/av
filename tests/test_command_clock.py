import copy
import json
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_physics_clock import snapshot
from tools.command_clock import analyze_command_clock
from tools.debug_visualizer.backend.invariant_lint import check_command_application_clock


def event(seq,stage,sim,phy,fixed):
    return dict(event_seq=seq,session='unit',command_seq=1,stage=stage,simulation_time_s=sim,
                physics_time_s=phy,unity_frame_count=300+seq,in_fixed_step=fixed,steering=.1,throttle=.2,brake=0.)


def fixture():
    camera=snapshot(fid=7,unity_frame=300,physics=4.48)
    vehicle=snapshot('vehicle',-1,301,4.50,simulation_time_s=4.501)
    current=snapshot('vehicle',-1,304,4.52,simulation_time_s=4.53)
    source=dict(schema='control_source_v1',writer='camera',feedback_source='lane_model',
                camera=dict(selected_frame_id=7,source_frame_id=7,unity_frame_count=300,physics_clock_json=camera),
                vehicle=dict(unity_frame_count=301,physics_clock_json=vehicle))
    client=dict(schema='python_control_events_v1',session='unit',last_event_seq=3,dropped_event_count=0,
                events=[dict(event_seq=1,session='unit',command_seq=1,stage='enqueued',host_monotonic_s=10.,
                             source=source,controls=dict(steering=.1,throttle=.2,brake=0.)),
                        dict(event_seq=2,session='unit',command_seq=1,stage='http_attempt',host_monotonic_s=10.001),
                        dict(event_seq=3,session='unit',command_seq=1,stage='http_complete',host_monotonic_s=10.002,status_code=200)])
    unity=dict(schema='unity_control_events_v1',last_event_seq=3,dropped_before_seq=0,
               physics_av_owned=True,physics_source_available=True,active_physics_session='unit',active_physics_command_seq=1,
               latest_physics_time_s=4.52,latest_physics_unity_frame_count=304,physics_mode='av',
               events=[event(1,'received',4.505,4.50,False),event(2,'input_update',4.5167,4.50,False),event(3,'physics_input',4.52,4.52,True)])
    data={'vehicle/control_client_events_json':np.array([json.dumps(client)],dtype=object),
          'vehicle/command_trace_events_json':np.array([json.dumps(unity)],dtype=object),
          'vehicle/unity_frame_count':np.array([304]),'vehicle/physics_clock_json':np.array([current],dtype=object),
          'camera/frame_ids':np.array([7]),'camera/capture_source_frame_id':np.array([7]),
          'camera/capture_unity_frame_count':np.array([300]),'camera/physics_clock_json':np.array([camera],dtype=object)}
    return data,client,unity


def test_exact_image_pose_and_render_capture_to_physics_ages_are_distinct():
    data,_,_=fixture();result=analyze_command_clock(data)
    assert result['pass_metadata_gate'],result['failures']
    assert result['summary']['capture_to_physics_ms']['p50']==pytest.approx(40.)
    assert result['summary']['image_capture_to_physics_ms']['p50']==pytest.approx(26.876543211)
    assert result['summary']['input_copy_to_physics_ms']['p50']==pytest.approx(3.3)
    assert result['summary']['feedback_label_counts']=={'lane_model':1}
    assert not result['qualified_for_control']
    assert check_command_application_clock(data)['severity']=='PASS'


@pytest.mark.parametrize('defect',['image_id','source_clock','future_source','gap','conflict','missing_copy','wrong_phase','changed_controls','active_pose_clock','unavailable_authority','host_clock'])
def test_provenance_poison_is_rejected_without_any_time_reconstruction(defect):
    data,client,unity=fixture()
    if defect=='image_id':client['events'][0]['source']['camera']['source_frame_id']=8
    if defect=='source_clock':client['events'][0]['source']['camera']['physics_clock_json']=snapshot(fid=7,unity_frame=300,physics=4.46)
    if defect=='future_source':client['events'][0]['source']['vehicle']['physics_clock_json']=snapshot('vehicle',-1,301,4.50,simulation_time_s=4.51)
    if defect=='gap':unity['events']=unity['events'][1:]
    if defect=='conflict':unity['events'][0]['stage']='receipt_conflict'
    if defect=='missing_copy':unity['events'][1]['stage']='received'
    if defect=='wrong_phase':unity['events'][-1]['in_fixed_step']=False
    if defect=='changed_controls':unity['events'][0]['steering']=.9
    if defect=='active_pose_clock':unity['latest_physics_time_s']=4.50
    if defect=='unavailable_authority':unity['physics_source_available']=False
    if defect=='host_clock':client['events'][1]['host_monotonic_s']=9.
    data['vehicle/control_client_events_json']=np.array([json.dumps(client)],dtype=object)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(unity)],dtype=object)
    result=analyze_command_clock(data)
    assert result['failures'] and not result['pass_metadata_gate']
    assert check_command_application_clock(data)['severity']=='FAIL'


def test_repeated_unity_batches_and_final_tail_preserve_first_use_age():
    data,_,unity=fixture()
    data['control_trace/tail_unity_json']=np.array([json.dumps(unity)],dtype=object)
    result=analyze_command_clock(data)
    assert result['pass_metadata_gate'] and result['summary']['unity_events']==3
    assert result['summary']['capture_to_physics_ms']['p50']==pytest.approx(40.)


def test_not_applied_commands_remain_in_outcome_denominator():
    data,client,_=fixture()
    extra=copy.deepcopy(client['events'][0]);extra.update(event_seq=4,command_seq=2,host_monotonic_s=10.1)
    client['events'].append(extra);client['last_event_seq']=4
    data['vehicle/control_client_events_json']=np.array([json.dumps(client)],dtype=object)
    result=analyze_command_clock(data)
    assert result['pass_metadata_gate'] and len(result['commands'])==2
    assert result['summary']['command_outcomes']=={'physics_input':1,'queued_or_end_censored':1}


def test_old_recordings_remain_unsupported_and_skip_lint():
    result=analyze_command_clock({'vehicle/unity_time':np.array([4.52])})
    assert not result['supported'] and not result['applied']
    assert check_command_application_clock({})['severity']=='SKIP'


def test_held_command_age_grows_at_sampled_physics_epochs_without_refreshing_first_use():
    data,client,unity=fixture()
    held=copy.deepcopy(unity);held['latest_physics_time_s']=4.72;held['latest_physics_unity_frame_count']=310
    empty=copy.deepcopy(client);empty['events']=[]
    data['vehicle/control_client_events_json']=np.array([json.dumps(client),json.dumps(empty)],dtype=object)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(unity),json.dumps(held)],dtype=object)
    data['vehicle/unity_frame_count']=np.array([304,310])
    data['vehicle/physics_clock_json']=np.array([data['vehicle/physics_clock_json'][0],snapshot('vehicle',-1,310,4.72)],dtype=object)
    result=analyze_command_clock(data)
    assert result['pass_metadata_gate'],result['failures']
    assert result['summary']['capture_to_physics_ms']['max']==pytest.approx(40.)
    assert result['summary']['sampled_active_pose_age_ms']['max']==pytest.approx(240.)
    assert result['summary']['sampled_held_beyond_research_200ms']==1


def test_early_receipt_frame_time_can_precede_lower_fixed_time_for_an_older_command():
    data,client,unity=fixture()
    original_physics=unity['events'].pop()
    received=event(3,'received',4.533,4.50,False);received.update(command_seq=2,unity_frame_count=304)
    original_physics.update(event_seq=4,unity_frame_count=304)
    copied=event(5,'input_update',4.533,4.52,False);copied.update(command_seq=2,unity_frame_count=304)
    physics=event(6,'physics_input',4.54,4.54,True);physics.update(command_seq=2,unity_frame_count=305)
    unity['events'].extend([received,original_physics,copied,physics]);unity['last_event_seq']=6
    unity.update(active_physics_command_seq=2,latest_physics_time_s=4.54,latest_physics_unity_frame_count=305)
    for i,stage in enumerate(('enqueued','http_attempt','http_complete'),start=4):
        e=copy.deepcopy(client['events'][i-4]);e.update(event_seq=i,command_seq=2,host_monotonic_s=10.+i*.001)
        if stage=='enqueued':e['source']['writer']='interframe'
        client['events'].append(e)
    client['last_event_seq']=6
    data['vehicle/control_client_events_json']=np.array([json.dumps(client)],dtype=object)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(unity)],dtype=object)
    data['vehicle/unity_frame_count']=np.array([305]);data['vehicle/physics_clock_json']=np.array([snapshot('vehicle',-1,305,4.54)],dtype=object)
    result=analyze_command_clock(data)
    assert result['pass_metadata_gate'],result['failures']
    assert result['summary']['writer_counts']=={'camera':1,'interframe':1}
    assert result['summary']['capture_to_physics_ms']['max']==pytest.approx(60.)


@pytest.mark.parametrize('defect',['fixed_epoch','render_epoch','frame_count','fixed_sim_disagreement'])
def test_component_clock_reversals_still_fail(defect):
    data,_,unity=fixture()
    if defect=='fixed_epoch':unity['events'][1]['physics_time_s']=4.48
    if defect=='render_epoch':unity['events'][1]['simulation_time_s']=4.504
    if defect=='frame_count':unity['events'][1]['unity_frame_count']=299
    if defect=='fixed_sim_disagreement':unity['events'][2]['simulation_time_s']=4.521
    data['vehicle/command_trace_events_json']=np.array([json.dumps(unity)],dtype=object)
    result=analyze_command_clock(data)
    assert not result['pass_metadata_gate'] and result['failures']


def test_posted_command_unobserved_before_a_newer_receipt_is_separate_from_tail_censoring():
    data,client,unity=fixture()
    earlier=copy.deepcopy(client['events']);later=copy.deepcopy(client['events'])
    for i,e in enumerate(earlier):e['host_monotonic_s']=9.99+i*.001
    for i,e in enumerate(later):e.update(event_seq=i+4,command_seq=2)
    client['events']=earlier+later;client['last_event_seq']=6
    for e in unity['events']:e['command_seq']=2
    unity['active_physics_command_seq']=2
    data['vehicle/control_client_events_json']=np.array([json.dumps(client)],dtype=object)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(unity)],dtype=object)
    result=analyze_command_clock(data)
    assert result['pass_metadata_gate'],result['failures']
    assert result['summary']['command_outcomes']=={'unobserved_before_newer_receipt':1,'physics_input':1}


@pytest.mark.parametrize('placement',['recorded','tail'])
@pytest.mark.parametrize('defect',[None,'weak_brake','wrong_deadline','fresh_claim'])
def test_native_feedback_expiry_is_explicit_and_tail_censoring_is_separate(placement,defect):
    data,client,unity=fixture()
    deadline=4.60
    client['events'][0]['source']['feedback']={'feedback_deadline_physics_s':deadline}
    for e in unity['events']:e['deadline_physics_s']=deadline
    expiry=event(4,'feedback_expired',4.62,4.62,True)
    expiry.update(steering=.1,throttle=0.,brake=.5,deadline_physics_s=deadline)
    if defect=='weak_brake':expiry['brake']=.1
    if defect=='wrong_deadline':expiry['deadline_physics_s']=4.58
    unity['events'].append(expiry);unity['last_event_seq']=4
    if placement=='recorded':
        unity.update(latest_physics_time_s=4.62,latest_physics_unity_frame_count=304,physics_source_available=defect=='fresh_claim',physics_mode='camera_feedback_deadline_exceeded')
        data['vehicle/physics_clock_json']=np.array([snapshot('vehicle',-1,304,4.62,simulation_time_s=4.63)],dtype=object)
    else:
        tail=copy.deepcopy(unity)
        unity['events']=unity['events'][:3];unity['last_event_seq']=3
        data['control_trace/tail_unity_json']=np.array([json.dumps(tail)],dtype=object)
        if defect=='fresh_claim':
            unity['latest_physics_time_s']=4.62
            data['vehicle/physics_clock_json']=np.array([snapshot('vehicle',-1,304,4.62,simulation_time_s=4.63)],dtype=object)
    data['vehicle/control_client_events_json']=np.array([json.dumps(client)],dtype=object)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(unity)],dtype=object)
    result=analyze_command_clock(data)
    assert result['pass_metadata_gate'] is (defect is None),result['failures']
    if defect is None:
        summary=result['summary']
        assert summary['expiry_events_during_recorded_pose_interval']==(placement=='recorded')
        assert summary['expiry_events_after_last_recorded_pose_tail']==(placement=='tail')
        if placement=='recorded':
            assert result['physics_rows']['expired_safe_stop']==1
            assert result['summary']['sampled_held_beyond_research_200ms']==0


def startup_fixture():
    data,client,unity=fixture()
    before=copy.deepcopy(unity)
    before.update(last_event_seq=2,physics_source_available=False,active_physics_session='',active_physics_command_seq=0,
                  latest_physics_time_s=4.50,latest_physics_unity_frame_count=303,physics_mode='missing_trace')
    before['events']=before['events'][:2]
    blank=copy.deepcopy(client);blank['events']=[]
    data['vehicle/control_client_events_json']=np.array([json.dumps(client),json.dumps(blank)],dtype=object)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(before),json.dumps(unity)],dtype=object)
    data['vehicle/unity_frame_count']=np.array([303,304])
    data['vehicle/physics_clock_json']=np.array([snapshot('vehicle',-1,303,4.50,simulation_time_s=4.5167),data['vehicle/physics_clock_json'][0]],dtype=object)
    return data,before,unity


def test_copy_before_first_physics_is_explicitly_unavailable_startup_and_warns():
    data,_,_=startup_fixture();r=analyze_command_clock(data)
    assert r['pass_metadata_gate'],r['failures']
    assert r['startup_unavailable_frames']==[0]
    assert r['physics_rows']['unavailable']==1 and r['physics_rows']['startup_unapplied']==1
    assert r['physics_rows']['source_available']==1 # Startup never receives healthy authority credit.
    assert r['summary']['verified_primary_commands']==1
    assert r['summary']['capture_to_physics_ms']['max']==pytest.approx(40.)
    assert check_command_application_clock(data)['severity']=='WARN'


@pytest.mark.parametrize('defect',['after_first_use','far_before_use','wrong_mode','active_identity','no_copy','pose_mismatch','no_pose'])
def test_startup_classification_does_not_hide_unknown_or_later_physics(defect):
    data,before,unity=startup_fixture()
    if defect=='after_first_use':before['latest_physics_time_s']=4.54
    if defect=='far_before_use':before['latest_physics_time_s']=4.46
    if defect=='wrong_mode':before['physics_mode']='stale_command_fallback'
    if defect=='active_identity':before['active_physics_session']='unit';before['active_physics_command_seq']=1
    if defect=='no_copy':before['events']=before['events'][:1]
    if defect=='pose_mismatch':data['vehicle/physics_clock_json'][0]=snapshot('vehicle',-1,303,4.48)
    if defect=='no_pose':data.pop('vehicle/physics_clock_json')
    # A missing copy is absent from all observed native events, including tails.
    if defect=='no_copy':unity['events']=[e for e in unity['events'] if e['stage']!='input_update']
    data['vehicle/command_trace_events_json']=np.array([json.dumps(before),json.dumps(unity)],dtype=object)
    r=analyze_command_clock(data)
    assert not r['pass_metadata_gate'] and r['failures']
    assert check_command_application_clock(data)['severity']=='FAIL'
