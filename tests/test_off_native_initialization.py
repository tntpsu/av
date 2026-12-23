"""Real recorder/receipt reader to OFF audit; synthetic data earns no drive credit."""
from copy import deepcopy
from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from data.recorder import DataRecorder
from data.native_observations import POLICY
from tools.response_native_observation_truth import load_native_truth,_file_sha
from tools.response_selective_design import assess_off_control
from tests.test_response_selective_design import off_recording
from tests.test_native_observation_capture import raw,with_history


@pytest.fixture
def native_off(off_recording,tmp_path):
    path,domain,lanes,scope=off_recording;packets=[]
    with h5py.File(path,'r+') as f:
        clocks=[json.loads(v) for v in f['vehicle/physics_clock_json'][:]]
        scope=dict(scope,physics_step_s=clocks[0]['fixed_delta_time_s'],actor_lanes=list(lanes))
        case=dict(id='synthetic-off-startup',truth_branch='open',source_selection='no_request_off_control',native_observation_policy=POLICY)
        arrays={}
        for i,clock in enumerate(clocks):
            t=1.+i*.02;clock['physics_time_s']=t;clock['simulation_time_s']=t+.01
            p=raw(t,clock['unity_frame_count']);p['physicsClockJson']=json.dumps(clock)
            p['position']=dict(x=0.,y=3.,z=100.+.02*i*.02);p['velocity']=dict(x=0.,y=0.,z=.02);p['speed']=.02
            p.update(trafficActorStationM=[500.+250*j+9*max(0.,t-1.02) for j in range(24)],
                trafficActorSpeedMps=[0. if i==0 else 9.]*24,trafficActorDesiredSpeedMps=[0. if i==0 else 9.]*24,
                trafficActorDesiredSpeedInitialized=[i!=0]*24,trafficActorIdmAccelMps2=[0.]*24,
                trafficActorLeaderKind=[0]*24,trafficActorReaction=[1]*24,responseDepartureExperimentJson='')
            indication=json.loads(f['vehicle/ego_applied_indication_json'][i]);indication.update(physics_time_s=t,feedback_deadline_physics_s=t+.2)
            p['egoAppliedIndicationJson']=json.dumps(indication)
            observation=json.loads(f['vehicle/traffic_driver_response_observation_json'][i])
            for actor in observation['actors']:
                actor.update(baseDesiredMps=0. if i==0 else 9.,effectiveDesiredMps=0. if i==0 else 9.,
                    idmMaxAccelMps2=2.,deltaMps=1.5,delayS=.75,rateMps2=1.,jerkMps3=2.,rangeM=75.)
            p['trafficDriverResponseObservationJson']=json.dumps(observation)
            p['trafficDriverResponseAuditJson']=f['vehicle/traffic_driver_response_audit_json'].asstr()[i]
            packets.append(p)
        fields={'physics_clock_json':'physicsClockJson','position':'position','rotation':'rotation','speed':'speed',
            'traffic_actor_station_m':'trafficActorStationM','traffic_actor_speed_mps':'trafficActorSpeedMps',
            'traffic_actor_desired_speed_mps':'trafficActorDesiredSpeedMps','traffic_actor_idm_accel_mps2':'trafficActorIdmAccelMps2',
            'traffic_actor_leader_kind':'trafficActorLeaderKind','traffic_actor_reaction':'trafficActorReaction',
            'ego_applied_indication_json':'egoAppliedIndicationJson','response_departure_experiment_json':'responseDepartureExperimentJson',
            'traffic_driver_response_observation_json':'trafficDriverResponseObservationJson','traffic_driver_response_audit_json':'trafficDriverResponseAuditJson'}
        for field,key in fields.items():
            values=[p[key] for p in packets]
            if field=='position':values=[[v[k] for k in 'xyz'] for v in values]
            if field=='rotation':values=[[v[k] for k in 'xyzw'] for v in values]
            name='vehicle/'+field
            if name in f:del f[name]
            f.create_dataset(name,data=values)
        f.require_group('meta').create_dataset('runtime_config_json',data=[json.dumps(dict(acc={}))])
    rec=DataRecorder(str(tmp_path/'receipt-source'),recording_name='native_only');rec.enable_native_observations()
    try:
        for p in packets:rec.record_native_observation(with_history(p))
    finally:rec.close()
    with h5py.File(rec.output_file,'r') as source,h5py.File(path,'r+') as target:
        source.copy('native_observations',target)
        target.attrs['metadata']=source.attrs['metadata']
    return path,domain,lanes,scope,case


def evaluate(data):
    path,domain,lanes,scope,case=data
    with h5py.File(path,'r') as f:
        truth=load_native_truth(f,case,domain,scope=scope)
        return assess_off_control(f,domain,lanes,scope,native_truth=truth)


def test_actual_actor_initialization_is_separate_from_an_already_accepted_own_command(native_off):
    result=evaluate(native_off)
    assert result['status']=='PASS' and result['uninitialized_native_actor_rows']==[0]
    assert result.get('inactive_startup_rows',[])==[]
    assert result['checked_rows']==4 and result['actual_signal_episodes']==0 and result['actual_response_phases']==0
    assert result['model_predictions_scored']==0 and result['independent_qualification_credit'] is False
    path,domain,lanes,scope,_=native_off
    with h5py.File(path,'r') as f:
        legacy=assess_off_control(f,domain,lanes,scope)
    assert legacy['status']=='NOT_MET' and legacy['failures']==['off_control_foreign_native_actor_or_truth_registry']


@pytest.mark.parametrize('fault',['missing_flags','partial','rewind','motion','desired','response','signal','foreign_mode','capability','initialized_zero','never_initialized'])
def test_native_initialization_correction_never_hides_invalid_sources_or_activity(native_off,fault):
    path,*_=native_off
    with h5py.File(path,'r+') as f:
        ds=f['native_observations/packets_json'];index=2 if fault=='rewind' else 1 if fault=='initialized_zero' else 0
        row=json.loads(ds[index]);p=row['packet']
        if fault=='missing_flags':p.pop('trafficActorDesiredSpeedInitialized')
        elif fault=='partial':p['trafficActorDesiredSpeedInitialized'][0]=True
        elif fault=='rewind':p['trafficActorDesiredSpeedInitialized']=[False]*24
        elif fault=='motion':p['trafficActorSpeedMps'][0]=1.
        elif fault=='desired':p['trafficActorDesiredSpeedMps'][0]=1.
        elif fault in ('response','capability','initialized_zero'):
            o=json.loads(p['trafficDriverResponseObservationJson'])
            if fault=='response':o['actors'][20]['phase']=1
            elif fault=='capability':o['actors'][0]['capable']=True
            else:o['actors'][0]['baseDesiredMps']=0.
            p['trafficDriverResponseObservationJson']=json.dumps(o)
        elif fault=='signal':
            o=json.loads(p['trafficDriverResponseObservationJson']);o.update(targetLane=2,side=1,lit=True)
            p['trafficDriverResponseObservationJson']=json.dumps(o)
        elif fault=='foreign_mode':
            a=json.loads(p['trafficDriverResponseAuditJson']);a['modes'][20]=3;p['trafficDriverResponseAuditJson']=json.dumps(a)
        elif fault=='never_initialized':
            for j in range(len(ds)):
                other=json.loads(ds[j]);other['packet']['trafficActorDesiredSpeedInitialized']=[False]*24;ds[j]=json.dumps(other)
        if fault!='never_initialized':ds[index]=json.dumps(row)
    with pytest.raises(ValueError):evaluate(native_off)


@pytest.mark.parametrize('fault',['missing_source','conflicting_flags','moving_camera_table'])
def test_exact_original_camera_initialization_source_cannot_be_substituted(native_off,fault):
    path,domain,lanes,scope,case=native_off
    with h5py.File(path,'r') as f:truth=load_native_truth(f,case,domain,scope=scope)
    if fault=='missing_source':truth=replace(truth,source_packets=truth.source_packets[1:])
    elif fault=='conflicting_flags':
        extra=deepcopy(truth.source_packets[0]);extra['trafficActorDesiredSpeedInitialized']=[True]*24
        truth=replace(truth,source_packets=truth.source_packets+(extra,))
    else:
        with h5py.File(path,'r+') as f:f['vehicle/traffic_actor_speed_mps'][0,0]=1.
        truth=replace(truth,recording_sha256=_file_sha(path))
    with h5py.File(path,'r') as f:
        if fault=='moving_camera_table':assert assess_off_control(f,domain,lanes,scope,native_truth=truth)['status']=='NOT_MET'
        else:
            with pytest.raises(ValueError):assess_off_control(f,domain,lanes,scope,native_truth=truth)
