"""Physics epochs remain image-bound through transport, buffering and HDF flushes."""
import asyncio
import base64
from collections import deque
import io
import json

import h5py
import numpy as np
from PIL import Image
import pytest

from physics_clock_contract import parse_physics_clock
from bridge.client import UnityBridgeClient
from data.formats.data_format import CameraFrame, RecordingFrame, VehicleState
from data.recorder import DataRecorder
from tools.camera_clock import direct_physics_clock
from tools.debug_visualizer.backend.invariant_lint import check_direct_physics_clock


def snapshot(kind='camera', fid=7, unity_frame=300, physics=4.480000000000001, **changes):
    data = dict(schema='unity_physics_clock_v1', source_kind=kind, source_frame_id=fid,
                unity_frame_count=unity_frame, simulation_time_s=physics + .013123456789,
                physics_time_s=physics, fixed_delta_time_s=.019999999552965164,
                in_fixed_step=False, interpolation_mode=0, direct_body_attachment=True,
                ground_truth_mode=False, body_is_kinematic=False, pose_clock_supported=True)
    data.update(changes)
    return json.dumps(data, separators=(',', ':'))


def test_exact_double_epoch_is_never_rounded_to_render_or_fixed_step_grid():
    raw = snapshot()
    parsed = parse_physics_clock(raw, expected_kind='camera', expected_frame_id=7, expected_unity_frame_count=300)
    assert parsed.reason == 'direct_pose_clock'
    assert parsed.clock.physics_time_s == 4.480000000000001
    assert parsed.clock.fixed_delta_time_s == .019999999552965164
    assert parsed.clock.physics_time_s != parsed.clock.simulation_time_s


@pytest.mark.parametrize('changes', [dict(schema='old'), dict(source_kind='vehicle'), dict(source_frame_id=8),
    dict(unity_frame_count=301), dict(physics_time_s=float('nan')), dict(simulation_time_s=float('inf')),
    dict(fixed_delta_time_s=True), dict(source_frame_id=True), dict(in_fixed_step=0),
    dict(fixed_delta_time_s=0), dict(physics_time_s=-1), dict(physics_time_s=10),
    dict(interpolation_mode=99), dict(in_fixed_step=True), dict(body_is_kinematic=True),
    dict(direct_body_attachment=False), dict(pose_clock_supported=False)])
def test_poisoned_or_contradictory_provenance_is_unavailable(changes):
    result = parse_physics_clock(snapshot(**changes), expected_kind='camera', expected_frame_id=7, expected_unity_frame_count=300)
    assert result.clock is None


@pytest.mark.parametrize('raw', [None, '', '{}', '[1]', 'oops', 'x'*8193, 1])
def test_unknown_metadata_never_gets_a_guessed_epoch(raw):
    assert parse_physics_clock(raw, expected_kind='camera').clock is None


@pytest.mark.parametrize('changes', [dict(in_fixed_step=True), dict(body_is_kinematic=True),
    dict(ground_truth_mode=True), dict(direct_body_attachment=False), dict(interpolation_mode=1), dict(interpolation_mode=2)])
def test_unsupported_pose_modes_preserve_raw_metadata(changes):
    parsed = parse_physics_clock(snapshot(pose_clock_supported=False, **changes), expected_kind='camera')
    assert parsed.clock is not None and not parsed.clock.pose_clock_supported
    assert parsed.reason == 'pose_clock_unsupported'


def clock_columns(times=(4.48, 4.48, 4.46, 4.50)):
    return {'camera/frame_ids': np.arange(7, 11), 'camera/capture_source_frame_id': np.arange(7, 11),
            'camera/capture_unity_frame_count': np.arange(300, 304),
            'camera/image_is_placeholder': np.array([0, 1, 0, 0]),
            'camera/physics_clock_json': np.array([snapshot(fid=7+i, unity_frame=300+i, physics=t,
                 simulation_time_s=4.49+.006*i) for i,t in enumerate(times)], dtype=object)}


def test_monotonic_reader_keeps_last_good_anchor_and_marks_repeated_physics_pose():
    clock = direct_physics_clock(clock_columns())
    assert clock['metadata_valid'].tolist() == [True]*4
    assert clock['monotonic_valid'].tolist() == [True, True, False, True]
    assert clock['duplicate_pose'].tolist() == [False, True, False, False]
    assert clock['observed_valid'].tolist() == [True, False, False, True]


def test_reader_requires_independent_selected_id_and_unity_frame():
    columns = clock_columns()
    columns['camera/capture_source_frame_id'][0] = 6
    columns['camera/capture_unity_frame_count'][1] = 888
    assert direct_physics_clock(columns)['metadata_valid'].tolist()[:2] == [False, False]
    del columns['camera/capture_unity_frame_count']
    assert not direct_physics_clock(columns)['supported']


def test_historical_clocks_cannot_be_reconstructed_from_float_render_or_shadow_clock():
    columns = {'camera/frame_ids':np.arange(3), 'camera/capture_unity_time':np.arange(3)*.05,
               'vehicle/unity_time':np.arange(3)*.05, 'vehicle/fixed_delta_time':np.full(3,.02)}
    clock = direct_physics_clock(columns)
    assert not clock['supported'] and clock['timestamps'] is None
    assert check_direct_physics_clock(columns)['severity'] == 'SKIP'


def vehicle(i, raw):
    return VehicleState(timestamp=float(i), position=np.zeros(3), rotation=np.array([0,0,0,1]),
                        velocity=np.zeros(3), angular_velocity=np.zeros(3), speed=0., steering_angle=0.,
                        motor_torque=0., brake_torque=0., unity_frame_count=300+i, physics_clock_json=raw)


def test_recorder_round_trip_both_streams_flush_stride_precision_and_unknowns(tmp_path):
    recorder=DataRecorder(str(tmp_path), recording_name='physics_clock')
    recorder.flush_every=2
    recorder.camera_stride=2
    camera_raw, vehicle_raw = [], []
    for i in range(4):
        cam = snapshot(fid=i, unity_frame=300+i, physics=4.48+.05*i) if i!=2 else ''
        veh = snapshot('vehicle', -1, 300+i, 4.50+.05*i) if i!=2 else ''
        camera_raw.append(cam); vehicle_raw.append(veh)
        cf = CameraFrame.from_capture(np.zeros((480,640,3),np.uint8), 123.+i, i,
                 metadata={'source_frame_id':i, 'unity_frame_count':300+i, 'unity_time':4.49+.05*i, 'capture_clock_json':cam})
        recorder.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, camera_frame=cf, vehicle_state=vehicle(i,veh)))
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        assert f['camera/physics_clock_json'].asstr()[:].tolist() == camera_raw
        assert f['vehicle/physics_clock_json'].asstr()[:].tolist() == vehicle_raw
        assert direct_physics_clock(f)['observed_valid'].tolist() == [True,False,False,False]
        assert direct_physics_clock(f,'vehicle')['metadata_valid'].tolist() == [True,True,False,True]
        assert check_direct_physics_clock(f)['severity'] == 'WARN'


class Response:
    status_code=200
    def __init__(self, data=None, content=b'', headers=None):
        self.data,self.content,self.headers=data,content,headers or {}
    def json(self): return self.data
    def raise_for_status(self): pass


def client(response):
    c=UnityBridgeClient.__new__(UnityBridgeClient)
    c.base_url='http://unused'; c.use_raw_camera=False
    c.session=type('Session',(),{'get':lambda *a,**k:response})()
    return c


@pytest.mark.parametrize('mode',['latest','next','raw','packet'])
def test_selected_snapshot_travels_with_its_image_on_every_client_path(mode):
    for fid in (7, 8):
        pixels=np.full((2,2,3),fid,np.uint8); raw=snapshot(fid=fid)
        stream=io.BytesIO(); Image.fromarray(pixels).save(stream,format='PNG')
        data=dict(image=base64.b64encode(stream.getvalue()).decode(), timestamp=120., frame_id=fid,
                  unity_time=4.5,unity_frame_count=300,capture_clock_json=raw)
        if mode=='raw':
            from bridge.server import _raw_camera_response
            resp=_raw_camera_response(pixels,camera_key='front_center',timestamp_value=120.,frame_id_value=fid,unity_time=4.5,unity_frame_count=300,capture_clock_json=raw,queue_depth=1,queue_capacity=5,drop_count=0,decode_in_flight=False,latest_age_ms=0,last_arrival_time=0,last_realtime=0,last_unscaled=0)
            received=UnityBridgeClient._parse_raw_camera_response(Response(content=resp.body,headers=resp.headers))
        elif mode=='packet':
            from bridge.server import _sync_packet_payload_response_with_selection
            # The active encoder takes a packet with components at the top level.
            packet={'packet_id':1,'vehicle_state':{'state':{}},'front_camera':dict(data,image=pixels,camera_id='front_center')}
            resp=_sync_packet_payload_response_with_selection(packet,selection_meta={})
            parsed=client(None)._parse_sync_packet_payload_response(Response(content=resp.body,headers=resp.headers))
            received=parsed['image'],parsed['timestamp'],parsed['frame_id'],parsed['camera_meta']
        else:
            c=client(Response(data=data))
            received=c._sync_get_latest_camera_frame_with_metadata('front_center',session=c.session) if mode=='latest' else c.get_next_camera_frame_with_metadata()
        image,stamp,selected,meta=received
        camera=CameraFrame.from_capture(image,stamp,selected,metadata=meta)
        assert np.array_equal(image,pixels) and selected==fid
        assert camera.capture_physics_clock_json==raw
        assert parse_physics_clock(raw,expected_kind='camera',expected_frame_id=selected).clock is not None


def test_bad_raw_header_never_substitutes_other_timestamps():
    response=Response(content=bytes(12),headers={'X-AV-Shape':'2,2,3','X-AV-Frame-Id':'7','X-AV-Timestamp':'123',
                   'X-AV-Unity-Time':'4.5','X-AV-Capture-Physics-Clock-B64':'!!!'})
    assert UnityBridgeClient._parse_raw_camera_response(response)[3]['capture_clock_json']==''


@pytest.mark.parametrize('mode',['latest','latest_raw','next','next_raw'])
def test_server_queue_selects_matching_image_and_snapshot(monkeypatch,mode):
    import bridge.server as server
    monkeypatch.setattr(server,'camera_frame_queues',{})
    monkeypatch.setattr(server,'latest_camera_frames',{})
    monkeypatch.setattr(server,'latest_frame_ids_by_id',{})
    monkeypatch.setattr(server,'latest_frame_timestamps_by_id',{})
    monkeypatch.setattr(server,'_attach_camera_component',lambda **kw:None)
    for fid in (7,8):
        stream=io.BytesIO(); Image.fromarray(np.full((2,2,3),fid,np.uint8)).save(stream,format='PNG')
        asyncio.run(server._decode_and_store_camera_frame(stream.getvalue(),120.,fid,'front_center',
                 unity_time=4.5,unity_frame_count=300,capture_clock_json=snapshot(fid=fid)))
    method={'latest':server.get_latest_camera_frame,'latest_raw':server.get_latest_camera_frame_raw,
            'next':server.get_next_camera_frame,'next_raw':server.get_next_camera_frame_raw}[mode]
    response=asyncio.run(method('front_center'))
    if 'raw' in mode:
        _,_,fid,meta=UnityBridgeClient._parse_raw_camera_response(Response(content=response.body,headers=response.headers))
        raw=meta['capture_clock_json']
    else:
        fid=response['frame_id']; raw=response['capture_clock_json']
    assert fid==(8 if mode.startswith('latest') else 7)
    assert raw==snapshot(fid=fid)


def test_vehicle_server_schema_preserves_new_and_legacy_unknown_clock():
    from bridge.server import VehicleState as ServerState
    kwargs=dict(position={'x':0,'y':0,'z':0},rotation={'x':0,'y':0,'z':0,'w':1},
                velocity={'x':0,'y':0,'z':0},angularVelocity={'x':0,'y':0,'z':0},speed=0,
                steeringAngle=0,motorTorque=0,brakeTorque=0)
    raw=snapshot('vehicle',-1)
    assert ServerState(**kwargs,physicsClockJson=raw).physicsClockJson==raw
    assert ServerState(**kwargs).physicsClockJson is None


@pytest.mark.parametrize('defect',['source','backward','phase','support'])
def test_clock_lint_rejects_contradiction_or_unsupported_pose(defect):
    columns=clock_columns((4.48,4.48,4.50,4.50))
    columns['vehicle/unity_frame_count']=np.array([300])
    columns['vehicle/physics_clock_json']=np.array([snapshot('vehicle',-1)],dtype=object)
    columns['camera/physics_clock_json']=np.array([snapshot(fid=7+i,unity_frame=300+i,physics=4.48+.02*i) for i in range(4)],dtype=object)
    if defect=='source': columns['camera/capture_source_frame_id'][1]=0
    if defect=='backward': columns['camera/physics_clock_json'][1]=snapshot(fid=8,unity_frame=301,physics=4.46)
    if defect=='phase': columns['camera/physics_clock_json'][1]=snapshot(fid=8,unity_frame=301,physics=4.50,simulation_time_s=5.)
    if defect=='support': columns['camera/physics_clock_json'][1]=snapshot(fid=8,unity_frame=301,physics=4.50,in_fixed_step=True,pose_clock_supported=False)
    assert check_direct_physics_clock(columns)['severity']==('WARN' if defect=='support' else 'FAIL')


def test_multipart_upload_handler_forwards_exact_clock_into_decoder(monkeypatch):
    import bridge.server as server
    captured=[]
    async def decode(*args,**kwargs): captured.append(kwargs)
    monkeypatch.setattr(server,'_decode_and_store_camera_frame',decode)
    stream=io.BytesIO();Image.fromarray(np.zeros((2,2,3),np.uint8)).save(stream,format='PNG')
    raw=snapshot();boundary='physics-clock-form'
    fields={'timestamp':'120','frame_id':'7','camera_id':'front_center','unity_time':'4.5',
            'unity_frame_count':'300','capture_clock_json':raw}
    body=b''.join((f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode() for key,value in fields.items())
    body+=(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="frame.png"\r\nContent-Type: image/png\r\n\r\n').encode()+stream.getvalue()+f'\r\n--{boundary}--\r\n'.encode()
    messages=[];sent=False
    async def receive():
        nonlocal sent
        if sent:return {'type':'http.disconnect'}
        sent=True
        return {'type':'http.request','body':body,'more_body':False}
    async def send(message):messages.append(message)
    scope={'type':'http','asgi':{'version':'3.0'},'http_version':'1.1','method':'POST','scheme':'http',
           'path':'/api/camera','raw_path':b'/api/camera','root_path':'','query_string':b'',
           'headers':[(b'content-type',f'multipart/form-data; boundary={boundary}'.encode()),
                      (b'content-length',str(len(body)).encode())], 'server':('test',80),'client':('test',123)}
    asyncio.run(server.app(scope,receive,send))
    assert next(m for m in messages if m['type']=='http.response.start')['status']==200,messages
    assert len(captured)==1 and captured[0]['capture_clock_json']==raw
