"""Receipt-only truth, unchanged camera source identity and strict negatives."""
from copy import deepcopy
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from data.recorder import DataRecorder
from data.formats.data_format import RecordingFrame, VehicleState
from data.native_observations import POLICY
from tools.response_native_observation_truth import load_native_truth
from tests.test_native_observation_capture import raw, with_history
from tests.test_recorded_duration import clock


STEP = .019999992102384567
PARENT_SHA = '2' * 64


def packet(t, frame):
    value = raw(t, frame)
    value['position'] = dict(x=0., y=3., z=12.*t)
    value['trafficActorStationM'] = [200.+9.*t, 300.+9.*t]
    actors = [dict(actorId=i, phase=0, role=0, capable=(i==1), baseDesiredMps=9.,
        effectiveDesiredMps=9., ageS=0., offsetMps=0., offsetRateMps2=0.,
        deltaMps=1.5, delayS=.75, rateMps2=1., jerkMps3=2., rangeM=75., idmMaxAccelMps2=2.)
        for i in range(2)]
    value['trafficDriverResponseObservationJson'] = json.dumps(dict(schema=1,
        unityFrameCount=frame, targetLane=-1, side=0, signalProbe=False, lit=False, signalAgeS=0., actors=actors))
    value['trafficDriverResponseAuditJson'] = json.dumps(dict(schema=1, unityFrameCount=frame,
        actorIds=[0,1], modes=[0,1]))
    value['responseDepartureExperimentJson'] = json.dumps(dict(schema='native_departure_permission_v1',
        case_id='native_receipt_case', manifest_sha256=PARENT_SHA, native_tree='1'*40,
        physics_time_s=t, unity_frame_count=frame, violations=0, maximum_own_speed_mps=13.,
        actor_speed_upper_mps=[10.52,10.52], native_samples=frame, bounds_valid=True,
        maximum_observed_own_speed_mps=12.))
    return value


@pytest.fixture
def recording(tmp_path):
    case = dict(id='native_receipt_case', truth_branch='open', native_observation_policy=POLICY,
        source_selection='current_keep_before_departure_window_or_selected_maneuver')
    domain = SimpleNamespace(base_preferences=(('traffic/0',9.),('traffic/1',9.)),
        responder_id='traffic/1', maximum_source_gap_s=.2, maximum_own_speed_mps=13.,
        maximum_actor_speed_mps=15.1,
        bounds=SimpleNamespace(delta_mps=1.5,delay_s=.75,rate_mps2=1.,jerk_mps3=2.,range_m=75.))
    parent = dict(maximum_own_speed_mps=13., actor_speed_upper_mps=[10.52,10.52],
        native_tree='1'*40, physics_step_s=STEP, lane_count=3)
    rec = DataRecorder(str(tmp_path), recording_name='native_truth')
    rec.enable_native_observations()
    try:
        for i, value in enumerate((packet(10.,500),packet(10.18,509),packet(10.22,511))):
            rec.record_native_observation(with_history(value))
            if i == 1: continue
            rec.record_frame(RecordingFrame(timestamp=10.+i*.11, frame_id=i,
                vehicle_state=VehicleState(timestamp=10.+i*.11,
                    position=tuple(value['position'].values()), rotation=(0.,0.,0.,1.),
                    velocity=(0.,0.,12.), angular_velocity=(0.,0.,0.), speed=12.,
                    steering_angle=0.,motor_torque=0.,brake_torque=0.,
                    physics_clock_json=value['physicsClockJson'],unity_frame_count=value['unityFrameCount'],
                    traffic_actor_station_m=np.array(value['trafficActorStationM']),
                    traffic_actor_speed_mps=np.array(value['trafficActorSpeedMps']),
                    traffic_actor_desired_speed_mps=np.array(value['trafficActorDesiredSpeedMps']),
                    traffic_actor_idm_accel_mps2=np.array(value['trafficActorIdmAccelMps2']),
                    traffic_actor_leader_gap_m=np.array([-1.,-1.]),
                    traffic_actor_leader_kind=np.array(value['trafficActorLeaderKind']),
                    traffic_actor_reaction=np.array(value['trafficActorReaction']),
                    ego_applied_indication_json=value['egoAppliedIndicationJson'],
                    response_departure_experiment_json=value['responseDepartureExperimentJson'],
                    traffic_driver_response_observation_json=value['trafficDriverResponseObservationJson'],
                    traffic_driver_response_audit_json=value['trafficDriverResponseAuditJson'])))
    finally: rec.close()
    with h5py.File(rec.output_file,'r+') as f:
        f.require_group('meta').create_dataset('runtime_config_json',data=[json.dumps(dict(acc={}))],dtype=h5py.string_dtype())
    return rec.output_file, case, domain, parent


def load(f, data):
    _,case,domain,parent=data
    return load_native_truth(f,case,domain,parent=parent,parent_sha256=PARENT_SHA)


def mutate_middle(f, transform):
    ds=f['native_observations/packets_json'];value=json.loads(ds[1]);transform(value);ds[1]=json.dumps(value)


def test_true_intermediate_measurement_supplies_truth_without_new_camera_frames(recording):
    with h5py.File(recording[0],'r') as f:
        result=load(f,recording)
        assert len(f['vehicle/speed'])==2
        assert np.diff(result.original_camera_times)[0]>.2
        assert result.times.tolist()==[10.,10.18,10.22]
        assert np.diff(result.times).max()<.2
        assert result.positions.tolist()==[[0.,3.,120.],[0.,3.,122.16],[0.,3.,122.64000000000001]]
        assert result.counts.tolist()==[2,2,2]
        assert result.evidence()['command_authority'] is False


@pytest.mark.parametrize('fault', ['clock_only','missing_position','missing_actor','nonfinite','frame',
    'unsupported','reaction','monitor_violation','monitor_case','audit_order','body_conflict','sequence','receipt_order'])
def test_no_bad_receipt_can_be_discarded_to_obtain_complete_truth(recording,fault):
    with h5py.File(recording[0],'r+') as f:
        def change(row):
            p=row['packet']
            if fault=='clock_only':row['packet']={k:p[k] for k in ('physicsClockJson','unityFrameCount')}
            elif fault=='missing_position':p['position']=None
            elif fault=='missing_actor':p['trafficActorStationM'].pop()
            elif fault=='nonfinite':p['speed']=float('nan')
            elif fault=='frame':p['unityFrameCount']+=1
            elif fault=='unsupported':
                c=json.loads(p['physicsClockJson']);c['pose_clock_supported']=False;p['physicsClockJson']=json.dumps(c)
            elif fault=='reaction':p['trafficActorReaction'][0]=2
            elif fault=='monitor_violation':
                m=json.loads(p['responseDepartureExperimentJson']);m['violations']=1;p['responseDepartureExperimentJson']=json.dumps(m)
            elif fault=='monitor_case':
                m=json.loads(p['responseDepartureExperimentJson']);m['case_id']='foreign';p['responseDepartureExperimentJson']=json.dumps(m)
            elif fault=='audit_order':
                a=json.loads(p['trafficDriverResponseAuditJson']);a['actorIds']=[1,0];p['trafficDriverResponseAuditJson']=json.dumps(a)
            elif fault=='body_conflict':
                row['packet']=packet(10.,500);row['packet']['position']['x']=.001
            elif fault=='sequence':row['receipt_seq']=17
            elif fault=='receipt_order':row['received_monotonic_ns']=1
        mutate_middle(f,change)
        with pytest.raises(ValueError):load(f,recording)


def test_actual_missing_observation_still_fails_original_gap_limit(recording):
    with h5py.File(recording[0],'r+') as f:
        mutate_middle(f,lambda r:r.update(packet=packet(10.22,511),native_post_history=with_history(packet(10.22,511))['_native_observation_receive_history']))
        with pytest.raises(ValueError,match='source gap exceeded'):load(f,recording)


@pytest.mark.parametrize('fault',['policy','metadata_policy','writer_error','count','camera_source','camera_padding'])
def test_prospective_policy_write_evidence_and_original_source_are_required(recording,fault):
    if fault=='policy':recording[1].pop('native_observation_policy')
    with h5py.File(recording[0],'r+') as f:
        meta=json.loads(f.attrs['metadata']);p=meta['recording_provenance']
        if fault=='metadata_policy':p['native_observation_policy']='foreign'
        elif fault=='writer_error':p['native_observation_evidence']['writer_error']='lost batch'
        elif fault=='count':p['native_observation_evidence']['stored_packets']-=1
        elif fault=='camera_source':f['vehicle/speed'][1]=11.
        elif fault=='camera_padding':f['vehicle/traffic_actor_speed_mps'][0,2]=9.
        f.attrs['metadata']=json.dumps(meta)
        with pytest.raises(ValueError):load(f,recording)


def test_clock_only_legacy_recording_never_gets_new_policy_credit(recording):
    with h5py.File(recording[0],'r+') as f:
        del f['native_observations']
        with pytest.raises(ValueError,match='channel missing'):load(f,recording)


def test_historical_read_does_not_alter_any_raw_dataset(recording):
    with h5py.File(recording[0],'r') as f:
        before=f['native_observations/packets_json'][:].tolist()
        load(f,recording)
        assert f['native_observations/packets_json'][:].tolist()==before


@pytest.mark.parametrize('bad_clock',[False,True])
def test_startup_receipts_are_retained_but_cannot_extend_registered_truth(recording,bad_clock):
    with h5py.File(recording[0],'r+') as f:
        ds=f['native_observations/packets_json'];old=[json.loads(v) for v in ds[:]]
        early=deepcopy(old[0]);early['packet']=packet(9.98,499)
        early['native_post_history']=with_history(early['packet'])['_native_observation_receive_history']
        early['packet']['position']=None
        early['packet']['trafficActorStationM']=[]
        if bad_clock:early['packet']['physicsClockJson']='unparseable clock'
        early['received_monotonic_ns']=old[0]['received_monotonic_ns']-1
        values=[early]+old
        for i,v in enumerate(values):v['receipt_seq']=i+1
        ds.resize((4,));ds[:]=[json.dumps(v) for v in values]
        meta=json.loads(f.attrs['metadata']);e=meta['recording_provenance']['native_observation_evidence']
        e.update(received_packets=4,stored_packets=4);f.attrs['metadata']=json.dumps(meta)
        if bad_clock:
            with pytest.raises(ValueError,match='receipt clock required'):load(f,recording)
        else:
            result=load(f,recording)
            assert result.times.tolist()==[10.,10.18,10.22]
            assert result.evidence()['recorded_receipts']==4
            assert result.evidence()['outside_registered_interval_receipts']==1
            assert len(ds)==4


def test_noninteger_receipt_counts_do_not_establish_complete_capture(recording):
    with h5py.File(recording[0],'r+') as f:
        meta=json.loads(f.attrs['metadata'])
        meta['recording_provenance']['native_observation_evidence']['received_packets']=3.0
        f.attrs['metadata']=json.dumps(meta)
        with pytest.raises(ValueError,match='integer native receipt counts'):load(f,recording)



def startup_packet():
    p=packet(10.,500)
    p['trafficActorDesiredSpeedInitialized']=[False,False]
    p['trafficActorSpeedMps']=[0.,0.];p['trafficActorDesiredSpeedMps']=[0.,0.]
    p['trafficActorIdmAccelMps2']=[0.,0.];p['speed']=1.;p['velocity']=dict(x=0.,y=0.,z=1.)
    p['egoAppliedIndicationJson']=''
    o=json.loads(p['trafficDriverResponseObservationJson'])
    for a in o['actors']:a.update(baseDesiredMps=0.,effectiveDesiredMps=0.)
    p['trafficDriverResponseObservationJson']=json.dumps(o)
    m=json.loads(p['responseDepartureExperimentJson']);m.update(native_samples=0,bounds_valid=False,maximum_observed_own_speed_mps=0.)
    p['responseDepartureExperimentJson']=json.dumps(m)
    return p


def set_startup(f,recording):
    p=startup_packet();ds=f['native_observations/packets_json'];r=json.loads(ds[0]);r['packet']=p;ds[0]=json.dumps(r)
    f['vehicle/speed'][0]=p['speed']
    f['vehicle/traffic_actor_speed_mps'][0,:2]=[0.,0.]
    f['vehicle/traffic_actor_desired_speed_mps'][0,:2]=[0.,0.]
    f['vehicle/ego_applied_indication_json'][0]=''
    f['vehicle/traffic_driver_response_observation_json'][0]=p['trafficDriverResponseObservationJson']
    f['vehicle/response_departure_experiment_json'][0]=p['responseDepartureExperimentJson']
    recording[3]['signal_start_time_s']=60.


def test_actual_uninitialized_prefix_keeps_measured_zeros_and_original_camera_interval(recording):
    with h5py.File(recording[0],'r+') as f:set_startup(f,recording)
    with h5py.File(recording[0],'r') as f:
        before=f['native_observations/packets_json'][:].tolist();result=load(f,recording)
        assert result.times.tolist()==[10.,10.18,10.22]
        assert result.actor_speeds[0].tolist()==[0.,0.]
        assert result.source_packets[0]['trafficActorDesiredSpeedMps']==[0.,0.]
        assert result.evidence()['uninitialized_receipts']==1
        assert result.evidence()['registered_interval']=='original camera-body first through last epoch'
        assert f['native_observations/packets_json'][:].tolist()==before


@pytest.mark.parametrize('fault',['missing','numeric_flag','partial','rewound','wrong_initialized_base',
    'moving_speed','moving_desire','moving_accel','response','applied_command','claimed_monitor','late_startup','old_schema'])
def test_initialization_cannot_hide_missing_or_changed_native_state(recording,fault):
    with h5py.File(recording[0],'r+') as f:
        set_startup(f,recording);ds=f['native_observations/packets_json'];row=json.loads(ds[0]);p=row['packet']
        if fault=='missing':p['trafficActorDesiredSpeedInitialized']=None
        elif fault=='numeric_flag':p['trafficActorDesiredSpeedInitialized']=[0,0]
        elif fault=='partial':p['trafficActorDesiredSpeedInitialized']=[False,True]
        elif fault=='rewound':
            other=json.loads(ds[1]);other['packet']['trafficActorDesiredSpeedInitialized']=[False,False]
            ds[1]=json.dumps(other);p['trafficActorDesiredSpeedInitialized']=[True,True]
            o=json.loads(p['trafficDriverResponseObservationJson'])
            for a in o['actors']:a.update(baseDesiredMps=9.,effectiveDesiredMps=9.)
            p['trafficDriverResponseObservationJson']=json.dumps(o);p['trafficActorDesiredSpeedMps']=[9.,9.]
        elif fault=='wrong_initialized_base':p['trafficActorDesiredSpeedInitialized']=[True,True]
        elif fault.startswith('moving_'):
            p[{'moving_speed':'trafficActorSpeedMps','moving_desire':'trafficActorDesiredSpeedMps','moving_accel':'trafficActorIdmAccelMps2'}[fault]][0]=.001
        elif fault=='response':
            o=json.loads(p['trafficDriverResponseObservationJson']);o.update(targetLane=2,side=1)
            p['trafficDriverResponseObservationJson']=json.dumps(o)
        elif fault=='applied_command':p['egoAppliedIndicationJson']=json.dumps(dict(schema='native_applied_indication_v1',accepted=True,target_lane=-1,side=0,trace_seq=1,last_event_seq=0,events=[]))
        elif fault=='claimed_monitor':
            m=json.loads(p['responseDepartureExperimentJson']);m['native_samples']=1;p['responseDepartureExperimentJson']=json.dumps(m)
        elif fault=='late_startup':recording[3]['signal_start_time_s']=10.
        elif fault=='old_schema':row['schema']='recorded_native_vehicle_receipt_v1'
        ds[0]=json.dumps(row)
        with pytest.raises(ValueError):load(f,recording)


def test_pre_initialization_station_cannot_move(recording):
    with h5py.File(recording[0],'r+') as f:
        set_startup(f,recording);ds=f['native_observations/packets_json']
        first=json.loads(ds[0]);second=json.loads(ds[1]);p=startup_packet()
        p.update(physicsClockJson=packet(10.18,509)['physicsClockJson'],unityFrameCount=509)
        for key in ('trafficDriverResponseObservationJson','trafficDriverResponseAuditJson','responseDepartureExperimentJson'):
            obj=json.loads(p[key]);obj['unityFrameCount' if key!='responseDepartureExperimentJson' else 'unity_frame_count']=509
            if key=='responseDepartureExperimentJson':obj['physics_time_s']=10.18
            p[key]=json.dumps(obj)
        p['trafficActorStationM'][0]+=.001;second['packet']=p;ds[1]=json.dumps(second)
        with pytest.raises(ValueError,match='cannot change station'):load(f,recording)


def test_v1_recording_never_acquires_v2_initialization_credit(recording):
    recording[1]['native_observation_policy']='recorded_vehicle_get_receipts_v1'
    with h5py.File(recording[0],'r') as f,pytest.raises(ValueError,match='Prospectively pinned'):
        load(f,recording)


def test_all_uninitialized_receipts_cannot_complete_a_drive(recording):
    with h5py.File(recording[0],'r+') as f:
        set_startup(f,recording);ds=f['native_observations/packets_json']
        for i in (1,2):
            row=json.loads(ds[i]);old=row['packet'];p=startup_packet()
            p['physicsClockJson']=old['physicsClockJson'];p['unityFrameCount']=old['unityFrameCount']
            for key in ('trafficDriverResponseObservationJson','trafficDriverResponseAuditJson','responseDepartureExperimentJson'):
                value=json.loads(p[key]);value['unity_frame_count' if key=='responseDepartureExperimentJson' else 'unityFrameCount']=p['unityFrameCount']
                if key=='responseDepartureExperimentJson':value['physics_time_s']=json.loads(p['physicsClockJson'])['physics_time_s']
                p[key]=json.dumps(value)
            row['packet']=p;ds[i]=json.dumps(row)
        with pytest.raises(ValueError,match='initialization was never observed'):load(f,recording)


def test_off_control_keeps_actual_startup_truth_without_response_authority(recording):
    with h5py.File(recording[0],'r+') as f:set_startup(f,recording)
    _,case,domain,scope=recording;case['source_selection']='no_request_off_control'
    with h5py.File(recording[0],'r') as f:
        result=load_native_truth(f,case,domain,scope=scope)
        assert result.evidence()['uninitialized_receipts']==1
        assert result.evidence()['command_authority'] is False
        assert result.actor_speeds[0].tolist()==[0.,0.]



def inactive_receipt(accepted=False):
    return dict(schema='native_applied_indication_v1',origin='accepted_command',
        trace_session='synthetic-startup-command',trace_seq=5,accepted=accepted,source_fresh=False,
        reason='command_cancel' if accepted else 'physics_source_unavailable',
        physics_time_s=10.,unity_frame_count=500,state_change_physics_s=0.,
        episode_start_physics_s=-1.,feedback_deadline_physics_s=9.9,target_lane=-1,side=0,
        last_event_seq=0,dropped_before_seq=0,events=[])


def set_startup_indication(f,recording,p):
    set_startup(f,recording);ds=f['native_observations/packets_json'];r=json.loads(ds[0])
    line=json.dumps(p);r['packet']['egoAppliedIndicationJson']=line;ds[0]=json.dumps(r)
    f['vehicle/ego_applied_indication_json'][0]=line


@pytest.mark.parametrize('accepted',[False,True])
def test_valid_inactive_command_sequence_does_not_claim_actor_initialization(recording,accepted,monkeypatch):
    import behavior.response_observation as observation
    original=observation.decode_indication;calls=[]
    def decode(raw,**kwargs):
        calls.append(json.loads(raw));return original(raw,**kwargs)
    monkeypatch.setattr(observation,'decode_indication',decode)
    with h5py.File(recording[0],'r+') as f:set_startup_indication(f,recording,inactive_receipt(accepted))
    with h5py.File(recording[0],'r') as f:
        result=load(f,recording)
        assert calls and calls[0]['trace_seq']==5 and calls[0]['accepted'] is accepted
        assert result.uninitialized_receipts==1
        assert result.source_packets[0]['trafficActorDesiredSpeedInitialized']==[False,False]
        assert result.actor_speeds[0].tolist()==[0.,0.]
        assert result.evidence()['command_authority'] is False


@pytest.mark.parametrize('fault',['frame','clock','missing_identity','numeric_sequence','active_target','history','dropped_history','missing_freshness'])
def test_inactive_startup_sequence_keeps_original_receipt_and_absence_guards(recording,fault):
    p=inactive_receipt()
    if fault=='frame':p['unity_frame_count']+=1
    elif fault=='clock':p['physics_time_s']+=.02
    elif fault=='missing_identity':p['trace_session']=''
    elif fault=='numeric_sequence':p['trace_seq']=5.
    elif fault=='active_target':p.update(target_lane=2,side=1)
    elif fault=='history':p['events']=[{}]
    elif fault=='dropped_history':p['last_event_seq']=p['dropped_before_seq']=1
    elif fault=='missing_freshness':p.pop('source_fresh')
    with h5py.File(recording[0],'r+') as f:set_startup_indication(f,recording,p)
    with h5py.File(recording[0],'r') as f,pytest.raises(ValueError):load(f,recording)


def test_exact_native_precommand_default_uses_existing_startup_contract(recording):
    p=inactive_receipt();p.update(trace_session='',trace_seq=0,reason='',feedback_deadline_physics_s=-1.)
    with h5py.File(recording[0],'r+') as f:set_startup_indication(f,recording,p)
    with h5py.File(recording[0],'r') as f:
        assert load(f,recording).uninitialized_receipts==1
