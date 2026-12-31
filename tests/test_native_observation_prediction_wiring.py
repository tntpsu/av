"""Receipt truth must not create camera eligibility or change source frames.

These short, explicitly synthetic observations test reader integration only;
they are not recordings or evidence for the simulator milestone.
"""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import shutil

import h5py
import numpy as np
import pytest
import yaml

from av_stack.road_network import RoadNetwork
from tools.coordinated_prediction_validation import analyze
from tools.response_native_observation_truth import load_native_truth
from tests.test_native_observation_truth import recording, PARENT_SHA, packet
from tests import test_exit_runtime as exit_helpers
from tests.test_native_observation_capture import with_history

assets = exit_helpers.assets


@pytest.fixture
def native_forecast(recording, assets):
    path,case,domain,parent=recording
    cfg=deepcopy(assets[0]);source=assets[1].read_text()
    network=RoadNetwork.from_track(yaml.safe_load(source));root=network.curves['main']
    cfg['track']=dict(route_topology=network.topology.snapshot(),connected_source_yaml=source)
    cfg['acc']={}
    prediction=dict(state='shadow',source_time_s=10.,role='executed_commit',
        command_authority=False,qualified_for_admission=False,trace=[
            dict(time_s=h,station_m=120.+12.*h+.5,speed_mps=12.,actors=[
                dict(id='traffic/'+str(i),station_m=s+9.*h,speed_mps=9.)
                for i,s in enumerate((290.,390.))]) for h in (0.,.1,.18,.22)])
    rows=[dict(state='prepare_exit',coordination_prediction=prediction),dict(state='prepare_exit')]
    with h5py.File(path,'r+') as f:
        f['meta/runtime_config_json'][0]=json.dumps(cfg)
        ds=f['native_observations/packets_json']
        for i in range(len(ds)):
            value=json.loads(ds[i]);raw=value['packet'];t=json.loads(raw['physicsClockJson'])['physics_time_s']
            position=root.world_point(120.+12.*(t-10.),0.)
            raw['position']=dict(zip('xyz',position.tolist()))
            ds[i]=json.dumps(value)
            if i in (0,2):
                f['vehicle/position'][i//2]=position
        f['vehicle/gt_station_projection_ego'][:]=1
        f['vehicle/gt_station_m'][:]=[120.,122.64]
        for key,values in (
            ('control/route_intent_json',[json.dumps(r) for r in rows]),
            ('control/lane_feedback_json',[json.dumps(dict(road_id='main',local_candidate_eligible=True))]*2)):
            f[key].resize((2,));f[key][:]=values
    return recording,root


def truth(data):
    path,case,domain,parent=data
    with h5py.File(path,'r') as f:
        return load_native_truth(f,case,domain,parent=parent,parent_sha256=PARENT_SHA)


def test_actual_receipts_supply_future_truth_without_new_forecast_sources(native_forecast,tmp_path):
    data,_=native_forecast;p=data[0];before=hashlib.sha256(Path(p).read_bytes()).hexdigest()
    legacy=analyze(p,tmp_path/'legacy')
    assert legacy['scored_future_points']==0  # true camera-row gap remains0.22s
    native=truth(data)
    result=analyze(p,tmp_path/'native',native_truth=native)
    assert result['scored_future_points']==3
    assert [v['frame'] for v in result['forecasts']]==[0]
    errors=json.loads((tmp_path/'native/errors.json').read_text())
    assert {v['source_frame'] for v in errors}=={0}
    assert [v['horizon_s'] for v in errors]==[.1,.18,.22]
    assert all(v['station_error_m']==pytest.approx(.5,abs=1e-5) for v in errors)
    assert result['native_observation_truth']['actual_receipts']==3
    assert result['command_authority'] is False and result['qualified_for_admission'] is False
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==before


@pytest.mark.parametrize('fault',['camera_unavailable','wrong_road','missed_exit','keep_commit'])
def test_complete_truth_cannot_replace_original_camera_and_route_domain_gates(native_forecast,tmp_path,fault):
    data,_=native_forecast;p=data[0]
    with h5py.File(p,'r+') as f:
        feedback=[json.loads(v) for v in f['control/lane_feedback_json'][:]]
        rows=[json.loads(v) for v in f['control/route_intent_json'][:]]
        if fault=='camera_unavailable':feedback[-1]['local_candidate_eligible']=False
        if fault=='wrong_road':feedback[-1]['road_id']='exit'
        if fault=='missed_exit':rows[-1]['state']='missed_exit'
        if fault=='keep_commit':
            rows[0]['coordination_prediction']['role']='executed_keep'
            rows[-1].update(lane_change_reason='committed',maneuver_authorized=True)
        f['control/lane_feedback_json'][:]=[json.dumps(v) for v in feedback]
        f['control/route_intent_json'][:]=[json.dumps(v) for v in rows]
    result=analyze(p,tmp_path/'blocked',native_truth=truth(data))
    assert result['scored_future_points']==0
    assert result['qualified_for_admission'] is False


def test_foreign_or_changed_original_file_cannot_reuse_receipt_truth(native_forecast,tmp_path):
    data,_=native_forecast;p=data[0];native=truth(data)
    other=tmp_path/'other.h5';shutil.copyfile(p,other)
    with pytest.raises(ValueError,match='bind to this original recording'):
        analyze(other,tmp_path/'foreign',native_truth=native)
    with h5py.File(p,'r+') as f:f.attrs['unrelated_change']=1
    with pytest.raises(ValueError,match='bind to this original recording'):
        analyze(p,tmp_path/'changed',native_truth=native)


def test_receipts_after_original_camera_endpoint_cannot_extend_the_future(native_forecast,tmp_path):
    data,root=native_forecast;p=data[0]
    with h5py.File(p,'r+') as f:
        ds=f['native_observations/packets_json'];last=json.loads(ds[-1]);extra=deepcopy(last)
        extra.update(receipt_seq=4,received_monotonic_ns=last['received_monotonic_ns']+1)
        extra['packet']=packet(10.4,520)
        extra['native_post_history']=with_history(extra['packet'])['_native_observation_receive_history']
        extra['packet']['position']=dict(zip('xyz',root.world_point(124.8,0.).tolist()))
        ds.resize((4,));ds[3]=json.dumps(extra)
        meta=json.loads(f.attrs['metadata']);e=meta['recording_provenance']['native_observation_evidence']
        e.update(received_packets=4,stored_packets=4);f.attrs['metadata']=json.dumps(meta)
        rows=[json.loads(v) for v in f['control/route_intent_json'][:]]
        rows[0]['coordination_prediction']['trace'].append(dict(time_s=.4,station_m=125.3,speed_mps=12.,
            actors=[dict(id='traffic/'+str(i),station_m=s+3.6,speed_mps=9.) for i,s in enumerate((290.,390.))]))
        f['control/route_intent_json'][:]=[json.dumps(v) for v in rows]
    native=truth(data)
    assert native.times.tolist()==[10.,10.18,10.22]
    result=analyze(p,tmp_path/'bounded',native_truth=native)
    errors=json.loads((tmp_path/'bounded/errors.json').read_text())
    assert result['scored_future_points']==3
    assert max(v['horizon_s'] for v in errors)==.22
