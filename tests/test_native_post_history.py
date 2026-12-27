"""Synthetic original-source capture contracts; no native driving qualification."""
import asyncio
from collections import deque
from copy import deepcopy
import json

import h5py
import numpy as np
import pytest

import bridge.server as server
from data.native_observations import (FIELDS,HISTORY_KEY,LEGACY_POLICY,LEGACY_SCHEMA,
    HISTORY_CAPACITY,receive_history)
from tools.native_observation_receipts import native_packets
from tests.test_native_observation_capture import with_history
from tests.test_native_observation_truth import recording,load,packet
from tests.test_fresh_camera_prefetch import asgi_get


def body(value):
    return {k:deepcopy(value[k]) for k in FIELDS}


def test_actual_server_receive_queue_is_opt_in_bounded_nonconsuming_and_complete(monkeypatch):
    queue=deque(maxlen=HISTORY_CAPACITY)
    monkeypatch.setattr(server,'vehicle_state_queue',queue)
    monkeypatch.setattr(server,'latest_vehicle_state',None)
    async def run():
        for t,frame in ((10.,500),(10.08,504),(10.16,508),(10.28,514)):
            await server.receive_vehicle_state(server.VehicleState(**dict(packet(t,frame),unityTime=t,
                angularVelocity=dict(x=0.,y=0.,z=0.),steeringAngle=0.,motorTorque=0.,brakeTorque=0.)))
        before=deepcopy(list(queue));latest=deepcopy(server.latest_vehicle_state)
        ordinary=await asgi_get('/api/vehicle/state/latest')
        assert HISTORY_KEY not in json.loads(ordinary.content)
        response=await asgi_get('/api/vehicle/state/latest',b'native_observation_after_physics_s=10')
        assert response.status_code==200
        data=json.loads(response.content);history=data[HISTORY_KEY]
        assert history['source']=='bridge_vehicle_state_receive_queue'
        assert history['after_physics_s']==10 and history['through_physics_s']==10.28
        assert history['capacity']==600
        assert [json.loads(x['physicsClockJson'])['physics_time_s'] for x in history['rows']]==[10.08,10.16,10.28]
        assert all(set(x)==set(FIELDS) for x in history['rows'])
        assert history['rows']==[body(x) for x in before[1:]]
        assert list(queue)==before and server.latest_vehicle_state==latest
        assert HISTORY_KEY not in latest and '_camera_own_sensor_history' not in data
        for cursor in (b'-1',b'nan',b'inf'):
            response=await asgi_get('/api/vehicle/state/latest',b'native_observation_after_physics_s='+cursor)
            assert response.status_code==400
    asyncio.run(run())


def test_history_retains_invalid_original_fields_for_strict_rejection():
    invalid=packet(10.1,505);del invalid['position'];invalid['physicsClockJson']='bad original clock'
    history=receive_history([invalid],packet(10.2,510),10.)
    assert history['rows'][0]['position'] is None
    assert history['rows'][0]['physicsClockJson']=='bad original clock'


def install_pause(f,*,rows=None):
    """Two camera rows and a GET hole; middle observed sources are separate."""
    ds=f['native_observations/packets_json'];r=json.loads(ds[1]);r['packet']=packet(10.22,511)
    r['native_post_history']=receive_history([packet(10.18,509)] if rows is None else rows,r['packet'],10.)
    ds[1]=json.dumps(r)


def test_original_received_history_bridges_a_poll_pause_without_creating_camera_rows(recording):
    with h5py.File(recording[0],'r+') as f:install_pause(f)
    with h5py.File(recording[0],'r') as f:
        before=f['native_observations/packets_json'][:].tolist()
        value=load(f,recording)
        assert np.diff(value.times).max()<.2
        assert 10.18 in value.times
        assert value.original_camera_times.tolist()==[10.,10.22]
        assert len(f['vehicle/speed'])==2
        assert value.evidence()['recorded_history_observations']==1
        assert value.evidence()['outside_registered_interval_receipts']==0
        assert value.evidence()['command_authority'] is False
        assert f['native_observations/packets_json'][:].tolist()==before


@pytest.mark.parametrize('fault',['absent','foreign_source','wrong_schema','capacity','lower','lower_future',
    'upper','upper_frame','future','rewind','missing_field','bad_clock','nonfinite','conflict','new_older',
    'partial_initialization','bad_audit','bad_monitor','bad_actor_speed','too_many'])
def test_history_cannot_hide_invalid_sources_or_enlarge_the_original_interval(recording,fault):
    with h5py.File(recording[0],'r+') as f:
        install_pause(f);ds=f['native_observations/packets_json'];r=json.loads(ds[1]);h=r['native_post_history']
        if fault=='absent':r.pop('native_post_history')
        elif fault=='foreign_source':h['source']='inferred'
        elif fault=='wrong_schema':h['schema']='foreign'
        elif fault=='capacity':h['capacity']=600.0
        elif fault=='lower':h['after_physics_s']=float('nan')
        elif fault=='lower_future':h['after_physics_s']=10.3
        elif fault=='upper':h['through_physics_s']=10.3
        elif fault=='upper_frame':h['through_unity_frame_count']=512
        elif fault=='future':h['rows']=[packet(10.24,512)]
        elif fault=='rewind':h['rows']=[packet(10.18,509),packet(10.16,508)]
        elif fault=='missing_field':h['rows'][0].pop('trafficActorDesiredSpeedInitialized')
        elif fault=='bad_clock':h['rows'][0]['physicsClockJson']='broken'
        elif fault=='nonfinite':h['rows'][0]['speed']=float('nan')
        elif fault=='conflict':
            h['after_physics_s']=0.;p=packet(10.,500);p['position']['x']=.01;h['rows']=[p]
        elif fault=='new_older':h['after_physics_s']=0.;h['rows']=[packet(9.98,499)]
        elif fault=='partial_initialization':h['rows'][0]['trafficActorDesiredSpeedInitialized']=[True,False]
        elif fault=='bad_audit':h['rows'][0]['trafficDriverResponseAuditJson']='{}'
        elif fault=='bad_monitor':h['rows'][0]['responseDepartureExperimentJson']='{}'
        elif fault=='bad_actor_speed':h['rows'][0]['trafficActorSpeedMps'][0]=999.
        elif fault=='too_many':h['rows']*=601
        else:raise AssertionError(fault)
        ds[1]=json.dumps(r)
        with pytest.raises(ValueError):load(f,recording)


def test_empty_receive_history_still_fails_the_unchanged_point_two_second_gap(recording):
    with h5py.File(recording[0],'r+') as f:
        install_pause(f,rows=[])
        with pytest.raises(ValueError,match='source gap exceeded'):load(f,recording)


def test_same_actual_history_repeated_by_a_later_response_is_checked_before_omission(recording):
    with h5py.File(recording[0],'r+') as f:
        ds=f['native_observations/packets_json'];r=json.loads(ds[2])
        r['native_post_history']=receive_history([packet(10.,500),packet(10.18,509)],r['packet'],0.)
        ds[2]=json.dumps(r)
        value=load(f,recording)
        assert value.times.tolist()==[10.,10.18,10.22]
        assert value.recorded_history_observations==0


def test_original_v2_remains_readable_but_has_no_v3_history_credit(recording):
    recording[1]['native_observation_policy']=LEGACY_POLICY
    with h5py.File(recording[0],'r+') as f:
        ds=f['native_observations/packets_json']
        for i in range(len(ds)):
            r=json.loads(ds[i]);r.pop('native_post_history');r['schema']=LEGACY_SCHEMA;ds[i]=json.dumps(r)
        meta=json.loads(f.attrs['metadata']);meta['recording_provenance']['native_observation_policy']=LEGACY_POLICY
        f.attrs['metadata']=json.dumps(meta);f['native_observations'].attrs['policy']=LEGACY_POLICY
        value=load(f,recording)
        assert value.policy==LEGACY_POLICY and value.recorded_history_observations==0
        r=json.loads(ds[1]);r['packet']=packet(10.22,511);ds[1]=json.dumps(r)
        with pytest.raises(ValueError,match='source gap exceeded'):load(f,recording)


def test_enabling_capture_during_a_default_request_does_not_relabel_that_request():
    from types import SimpleNamespace
    from tests.test_native_observation_capture import client,raw
    bridge,_=client([]);recorded=[];value=raw()
    def get(url,**kwargs):
        assert kwargs==dict(timeout=.5)
        bridge.set_native_observation_sink(lambda p:recorded.append(deepcopy(p)))
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:value)
    bridge.session.get=get
    assert bridge.get_latest_vehicle_state() is value
    assert recorded==[]


def test_parallel_capture_requests_keep_one_ordered_cursor_and_strip_diagnostic_history():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event,Lock
    from types import SimpleNamespace
    from tests.test_native_observation_capture import client,raw
    bridge,_=client([]);recorded=[];calls=[];guard=Lock()
    first_entered=Event();release_first=Event();second_launched=Event()
    active=maximum=0
    def get(url,**kwargs):
        nonlocal active,maximum
        with guard:
            active+=1;maximum=max(maximum,active);calls.append(deepcopy(kwargs));n=len(calls)
        if n==1:
            first_entered.set();assert release_first.wait(2.)
        value=with_history(raw(float(n),50*n),after=float(n-1))
        with guard:active-=1
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:value)
    bridge.session.get=get
    bridge.set_native_observation_sink(lambda p:recorded.append(deepcopy(p)))
    def second():
        second_launched.set();return bridge.get_latest_vehicle_state()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(bridge.get_latest_vehicle_state)
        assert first_entered.wait(2.)
        b=pool.submit(second);assert second_launched.wait(2.)
        release_first.set();one,two=a.result(2.),b.result(2.)
    assert maximum==1
    assert calls[0]['params']==dict(native_observation_history=True)
    assert calls[1]['params']==dict(native_observation_after_physics_s=1.)
    assert len(recorded)==2 and all(HISTORY_KEY in r for r in recorded)
    assert HISTORY_KEY not in one and HISTORY_KEY not in two


def test_actual_post_asgi_get_client_writer_and_strict_reader_cover_a_poll_pause(recording,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from urllib.parse import urlencode
    from data.recorder import DataRecorder
    from tests.test_native_observation_capture import client
    queue=deque(maxlen=600)
    monkeypatch.setattr(server,'vehicle_state_queue',queue)
    monkeypatch.setattr(server,'latest_vehicle_state',None)
    async def post(t,frame):
        await server.receive_vehicle_state(server.VehicleState(**dict(packet(t,frame),unityTime=t,
            angularVelocity=dict(x=0.,y=0.,z=0.),steeringAngle=0.,motorTorque=0.,brakeTorque=0.)))
    bridge,_=client([])
    def get(url,**kwargs):
        response=asyncio.run(asgi_get('/api/vehicle/state/latest',urlencode(kwargs.get('params',{})).encode()))
        assert response.status_code==200
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:json.loads(response.content))
    bridge.session.get=get
    rec=DataRecorder(str(tmp_path/'actual-http'),recording_name='post_history')
    rec.enable_native_observations();bridge.set_native_observation_sink(rec.record_native_observation)
    try:
        asyncio.run(post(10.,500));one=bridge.get_latest_vehicle_state()
        for t,frame in ((10.08,504),(10.16,508),(10.22,511)):asyncio.run(post(t,frame))
        two=bridge.get_latest_vehicle_state()
        assert HISTORY_KEY not in one and HISTORY_KEY not in two
    finally:
        bridge.set_native_observation_sink(None);rec.close()
    with h5py.File(rec.output_file,'r') as original:
        assert len(original['vehicle/speed'])==0
        packets=original['native_observations/packets_json'][:]
        evidence=json.loads(original.attrs['metadata'])['recording_provenance']['native_observation_evidence']
    assert len(packets)==evidence['received_packets']==evidence['stored_packets']==2
    with h5py.File(recording[0],'r+') as f:
        ds=f['native_observations/packets_json'];ds.resize((2,));ds[:]=packets
        meta=json.loads(f.attrs['metadata']);meta['recording_provenance']['native_observation_evidence']=evidence
        f.attrs['metadata']=json.dumps(meta)
        truth=load(f,recording)
        assert truth.original_camera_times.tolist()==[10.,10.22]
        assert np.diff(truth.times).max()<=.2
        assert 10.08 in truth.times and 10.16 in truth.times
        assert truth.recorded_receipts==2 and truth.recorded_history_observations==3
        assert len(f['vehicle/speed'])==2


def test_first_opted_in_get_anchors_capture_without_importing_pre_capture_queue(monkeypatch):
    old=packet(9.,450);old['physicsClockJson']='pre-capture unsupported clock'
    latest=packet(10.,500)
    monkeypatch.setattr(server,'vehicle_state_queue',deque([old,latest],maxlen=600))
    monkeypatch.setattr(server,'latest_vehicle_state',latest)
    async def run():
        response=await asgi_get('/api/vehicle/state/latest',b'native_observation_history=true')
        assert response.status_code==200
        data=json.loads(response.content);h=data[HISTORY_KEY]
        assert h['after_physics_s']==h['through_physics_s']==10.
        assert h['rows']==[] and data['physicsClockJson']==latest['physicsClockJson']
        assert list(server.vehicle_state_queue)==[old,latest]
    asyncio.run(run())
