"""Command provenance survives asynchronous queueing without changing control values."""
import asyncio
from collections import deque
import json
import queue
import threading
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from bridge.client import UnityBridgeClient
from control_trace import ControlJournal, camera_source, source_context
from data.formats.data_format import RecordingFrame, VehicleState
from data.recorder import DataRecorder


def bare_client():
    client=UnityBridgeClient.__new__(UnityBridgeClient)
    client._control_queue=queue.Queue(maxsize=1);client._control_dropped=0;client._control_errors=0
    client._control_trace=ControlJournal('unit');client.base_url='http://unused'
    return client


def test_camera_and_vehicle_source_metadata_never_reads_pose_or_steering_truth():
    class Inputs(dict):
        def get(self,key,*args):
            assert key in ('physicsClockJson','unityFrameCount','unity_frame_count')
            return super().get(key,*args)
    vehicle=Inputs(physicsClockJson='vehicle-clock',unityFrameCount=30)
    meta=dict(source_frame_id='7',unity_frame_count=29,capture_clock_json='image-clock',unity_time=999)
    source=source_context('camera',vehicle,camera_source(7,meta))
    assert source['camera']==dict(selected_frame_id=7,source_frame_id=7,unity_frame_count=29,physics_clock_json='image-clock')
    assert source['vehicle']==dict(unity_frame_count=30,physics_clock_json='vehicle-clock')
    assert camera_source(True,{})['selected_frame_id']==-1
    assert camera_source(None,{})['physics_clock_json']==''


def test_caller_context_and_controls_are_frozen_and_superseded_is_counted():
    client=bare_client(); context=source_context('camera',{})
    assert client.set_control_command(.2,.3,.1,trace_context=context)
    context['writer']='poisoned'
    first=client._control_queue.queue[0]
    assert (first['steering'],first['throttle'],first['brake'])==(.2,.3,.1)
    assert first['trace_session']=='unit' and first['trace_seq']==1
    assert client.set_control_command(-.1,.4,0,trace_context=source_context('interframe',{}))
    assert client._control_queue.get_nowait()['trace_seq']==2 and client._control_dropped==1
    events=json.loads(client.drain_control_trace_events())['events']
    assert [e['stage'] for e in events]==['enqueued','enqueued','superseded_before_send']
    assert events[0]['source']['writer']=='camera' and events[2]['command_seq']==1
    assert not json.loads(client.drain_control_trace_events())['events']


def test_sender_records_http_outcome_for_exact_enqueued_identity():
    client=bare_client();posted=[]
    def post(url,**kwargs):
        posted.append(kwargs['json']);client._control_queue.put_nowait(None)
        return SimpleNamespace(status_code=200)
    client.session=SimpleNamespace(post=post)
    client.set_control_command(.2,.3,0)
    client._control_sender_loop()
    events=json.loads(client.drain_control_trace_events())['events']
    assert [e['stage'] for e in events]==['enqueued','http_attempt','http_complete']
    assert all(e['command_seq']==posted[0]['trace_seq'] for e in events)
    assert events[-1]['status_code']==200


def test_journal_sequence_is_thread_safe_and_overflow_is_explicit():
    journal=ControlJournal('unit');journal._events=deque(maxlen=2)
    command=dict(steering=0.,throttle=0.,brake=0.)
    def enqueue():
        for _ in range(20):journal.enqueue(command)
    threads=[threading.Thread(target=enqueue) for _ in range(4)]
    for t in threads:t.start()
    for t in threads:t.join()
    raw=json.loads(journal.drain_json())
    assert raw['last_event_seq']==80 and raw['dropped_event_count']==78
    assert [e['event_seq'] for e in raw['events']]==[79,80]
    assert [e['command_seq'] for e in raw['events']]==[79,80]


def test_bad_source_metadata_is_visible_without_changing_controls():
    command=dict(steering=.1,throttle=.2,brake=0.)
    journal=ControlJournal('unit');queued=journal.enqueue(command,dict(bad=float('nan')))
    assert all(queued[k]==v for k,v in command.items())
    event=json.loads(journal.drain_json())['events'][0]
    assert event['source']['writer']=='invalid'


def vehicle(i,client_raw,unity_raw):
    return VehicleState(timestamp=float(i),position=np.zeros(3),rotation=np.array([0.,0.,0.,1.]),
                        velocity=np.zeros(3),angular_velocity=np.zeros(3),speed=0.,steering_angle=0.,motor_torque=0.,brake_torque=0.,
                        control_client_events_json=client_raw,command_trace_events_json=unity_raw)


def test_trace_batches_round_trip_all_flushes_and_final_tail(tmp_path):
    recorder=DataRecorder(str(tmp_path),recording_name='command_trace');recorder.flush_every=2
    for i in range(4):
        recorder.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,vehicle_state=vehicle(i,'client'+str(i),'unity'+str(i))))
    recorder.set_control_trace_tail('client-tail','unity-tail');recorder.close()
    with h5py.File(recorder.output_file) as f:
        assert f['vehicle/control_client_events_json'].asstr()[:].tolist()==['client'+str(i) for i in range(4)]
        assert f['vehicle/command_trace_events_json'].asstr()[:].tolist()==['unity'+str(i) for i in range(4)]
        assert f['control_trace/tail_client_json'].asstr()[:].tolist()==['client-tail']
        assert f['control_trace/tail_unity_json'].asstr()[:].tolist()==['unity-tail']


def test_server_preserves_identity_and_unity_journal_in_explicit_schema(monkeypatch):
    import bridge.server as server
    command=server.ControlCommand(steering=.1,throttle=.2,brake=0,trace_session='unit',trace_seq=7)
    monkeypatch.setattr(server,'latest_control_command',None)
    asyncio.run(server.set_control_command(command))
    result=asyncio.run(server.get_control_command())
    assert result['trace_session']=='unit' and result['trace_seq']==7
    state=server.VehicleState(position={},rotation={},velocity={},angularVelocity={},speed=0,
                              steeringAngle=0,motorTorque=0,brakeTorque=0,commandTraceEventsJson='raw')
    assert state.commandTraceEventsJson=='raw'


def test_standalone_orchestrator_help_bootstraps_repository_before_local_imports(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    script=Path(__file__).resolve().parents[1]/'av_stack/orchestrator.py'
    result=subprocess.run([sys.executable,'-I',str(script),'--help'],cwd=tmp_path,
                          capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    assert '--duration' in result.stdout
