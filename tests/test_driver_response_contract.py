from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from driver_response_contract import parse_observation
from av_stack.exit_coordination import ExitCoordinationRuntime
from tools.debug_visualizer.backend.invariant_lint import check_driver_response_observation


def packet(frame=42):
    return dict(schema=1,unityFrameCount=frame,targetLane=2,side=1,signalProbe=True,lit=True,signalAgeS=2,
        actors=[dict(actorId=0,capable=True,phase=2,role=1,baseDesiredMps=9,effectiveDesiredMps=9.5,
            ageS=2,offsetMps=.5,offsetRateMps2=.7,deltaMps=1.5,delayS=.75,rateMps2=1,jerkMps3=2,rangeM=75,idmMaxAccelMps2=2)])


def test_private_mode_is_not_an_observation_input():
    p=packet()
    for mode in range(4):
        raw=dict(trafficDriverResponseObservationJson=json.dumps(p),trafficDriverResponseAuditJson=json.dumps(dict(modes=[mode])))
        assert parse_observation(raw['trafficDriverResponseObservationJson'],expected_frame=42,actor_count=1)==p


@pytest.mark.parametrize('fault', ['epoch','schema','count','id','bool_id','infinite','speed_sign','offset','rate','effective','mode_leak','signal','disabled','bounds'])
def test_invalid_current_observation_rejected(fault):
    p=packet();a=p['actors'][0]
    if fault=='epoch':p['unityFrameCount']=41
    elif fault=='schema':p['schema']=True
    elif fault=='count':p['actors']=[]
    elif fault=='id':a['actorId']=1
    elif fault=='bool_id':a['actorId']=False
    elif fault=='infinite':a['ageS']=float('inf')
    elif fault=='speed_sign':a['baseDesiredMps']=-1
    elif fault=='offset':a['offsetMps']=2
    elif fault=='rate':a['offsetRateMps2']=1.01
    elif fault=='effective':a['effectiveDesiredMps']=9
    elif fault=='mode_leak':a['mode']='open'
    elif fault=='signal':p['targetLane']=-1
    elif fault=='disabled':a['capable']=False
    elif fault=='bounds':a['jerkMps3']=0
    with pytest.raises(ValueError):parse_observation(json.dumps(p),expected_frame=42,actor_count=1)


@pytest.mark.parametrize('mode',['open','hold','close'])
def test_fixed_preference_domain_rejects_response_before_it_changes(mode):
    actor=dict(gap_response_mode=mode,speed_profile=dict(type='constant',speed_mps=9))
    assert ExitCoordinationRuntime.fixed_desired_speed(actor) is None
    actor['gap_response_mode']='off'
    assert ExitCoordinationRuntime.fixed_desired_speed(actor)==9


@pytest.mark.parametrize('state',['keeping','changing','abort'])
def test_unqualified_new_admission_is_blocked_and_current_owner_retained(state):
    from behavior.lane_change import LaneChangeObservation,LaneTraffic
    runtime=object.__new__(ExitCoordinationRuntime)
    runtime.has_unqualified_gap_responses=True
    runtime.qualification=None
    runtime.route=SimpleNamespace(last_intent=dict(requested=True),committed=False,missed=False,aborted=False,
        track={},lane_cfg=None)
    o=LaneChangeObservation(10,400,8,12,3,3.6,1,1,LaneTraffic(),mandatory_target_lane=2)
    owner=SimpleNamespace(_lane_change_decision=SimpleNamespace(state=state))
    result=runtime.admission(owner,o,{}, {},None,{},True)
    if state=='keeping':
        assert result.coordinated_departure_required and result.coordinated_timing is None
        assert runtime.assessment['reason']=='driver_response_domain_not_qualified'
    else:assert result is o


def test_response_packets_round_trip_with_native_epoch_and_existing_siblings(tmp_path):
    from data.formats.data_format import VehicleState,RecordingFrame,ControlCommand
    from data.recorder import DataRecorder
    rec=DataRecorder(str(tmp_path),recording_name='driver-observations')
    rows=[]
    for i in range(3):
        p=packet(42+i);raw=json.dumps(p);rows.append(raw)
        v=VehicleState(timestamp=float(i),position=np.zeros(3),rotation=np.array([0,0,0,1]),velocity=np.zeros(3),angular_velocity=np.zeros(3),
            speed=8,steering_angle=0,motor_torque=0,brake_torque=0,unity_frame_count=42+i,
            traffic_actor_speed_mps=np.array([8.5]),traffic_actor_desired_speed_mps=np.array([9.5]),
            traffic_actor_reaction=np.array([1]),traffic_actor_idm_accel_mps2=np.array([.2]),
            traffic_actor_station_m=np.array([430]),traffic_actor_leader_kind=np.array([0]),traffic_actor_leader_gap_m=np.array([-1]),
            traffic_driver_response_observation_json=raw,traffic_driver_response_audit_json=json.dumps(dict(modes=[i+1])))
        cc=ControlCommand(timestamp=float(i),steering=0,throttle=.1,brake=0)
        rec.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,vehicle_state=v,control_command=cc))
    rec.close()
    with h5py.File(rec.output_file,'r+') as f:
        assert f['vehicle/traffic_driver_response_observation_json'].asstr()[:].tolist()==rows
        assert f['vehicle/unity_frame_count'][:].tolist()==[42,43,44]
        assert f['control/throttle'][:].tolist()==pytest.approx([.1]*3)
        assert check_driver_response_observation(f)['severity']=='PASS'
        f['vehicle/traffic_driver_response_audit_json'][:]=['PRIVATE CORRUPTED']*3
        assert check_driver_response_observation(f)['severity']=='PASS'
        p=packet(41);f['vehicle/traffic_driver_response_observation_json'][1]=json.dumps(p)
        assert check_driver_response_observation(f)['severity']=='FAIL'


def test_original_c23_source_set_remains_historically_readable():
    from behavior.coordination_evidence import C23_MODEL_SOURCES,MODEL_SOURCES
    assert len(C23_MODEL_SOURCES)==20
    assert set(C23_MODEL_SOURCES)<set(MODEL_SOURCES)
    assert 'unity/AVSimulation/Assets/Scripts/TrackWaypointFollower.cs' in MODEL_SOURCES


def test_dynamic_preference_bound_keeps_legacy_allowance_and_rejects_excess(tmp_path):
    from driver_response_contract import free_road_response_excess_bound
    from tools.debug_visualizer.backend.invariant_lint import check_traffic_actor_reaction
    a=packet()["actors"][0]
    assert free_road_response_excess_bound({"capable":False})==.1
    bound=free_road_response_excess_bound(a)
    assert bound==pytest.approx(.1+10.5*((1+1/2)**.25-1))
    # Actual decline is allowed its physical lag; an excess beyond the derived
    # bound still fails, and legacy actors retain the exact previous 0.1 bar.
    p=packet();p["actors"][0].update(effectiveDesiredMps=8,offsetMps=-1,offsetRateMps2=-.7)
    with h5py.File(tmp_path/'free-bound.h5','w') as f:
        for k,x in dict(traffic_actor_reaction=[[1]],traffic_actor_speed_mps=[[8.5]],traffic_actor_desired_speed_mps=[[8]],
            traffic_actor_idm_accel_mps2=[[-.5]],traffic_actor_leader_kind=[[0]],traffic_actor_leader_gap_m=[[-1]],
            unity_frame_count=[42],traffic_actor_count=[1]).items():f.create_dataset('vehicle/'+k,data=x)
        f.create_dataset('vehicle/traffic_driver_response_observation_json',data=[json.dumps(p)],dtype=h5py.string_dtype())
        assert check_traffic_actor_reaction(f)['severity']=='PASS'
        f['vehicle/traffic_actor_speed_mps'][0,0]=8+bound+.01
        assert check_traffic_actor_reaction(f)['severity']=='FAIL'
        f['vehicle/traffic_driver_response_observation_json'][0]=''
        f['vehicle/traffic_actor_speed_mps'][0,0]=8.11
        assert check_traffic_actor_reaction(f)['severity']=='FAIL'
