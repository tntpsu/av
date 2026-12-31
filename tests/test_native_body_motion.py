"""Original raw body motion must survive real command production and recording."""
from copy import deepcopy
import json
import math

import h5py
import numpy as np
import pytest

from data.native_body_motion import capture, read_world_velocities
from tests.test_physics_clock import snapshot


def raw_body():
    return dict(unityFrameCount=100, physicsClockJson=snapshot('vehicle',-1,100,2.),
        position=dict(x=10.,y=.797,z=20.), rotation=dict(x=0.,y=0.,z=0.,w=1.),
        velocity=dict(x=3.,y=.1,z=4.), speed=5.)


def recorded(path, raw, *, fault=None):
    payload=capture(raw)
    packet=json.loads(payload)
    if fault=='wrong_source':packet['source']='camera_control_view'
    elif fault=='wrong_schema':packet['schema']='observer_flag'
    elif fault=='flag_only':packet=dict(source=packet['source'],schema=packet['schema'])
    elif fault=='vector_missing':del packet['world_velocity_mps']
    elif fault=='vector_boolean':packet['world_velocity_mps'][0]=True
    elif fault=='frame':packet['unity_frame_count']+=1
    elif fault=='pose':packet['position_m'][0]+=1.
    elif fault=='rotation':packet['rotation_xyzw']=[0.,1.,0.,0.]
    elif fault=='speed':packet['speed_mps']+=1.
    elif fault=='clock':packet['physics_clock_json']=snapshot('vehicle',-1,100,1.98)
    payload=json.dumps(packet)
    if fault=='duplicate_key':payload=payload[:-1]+',"source":"raw_bridge_vehicle_body_world"}'
    with h5py.File(path,'w') as f:
        if fault!='legacy_only':f['vehicle/native_body_motion_json']=[payload]
        f['vehicle/physics_clock_json']=[raw['physicsClockJson']]
        f['vehicle/speed']=[raw['speed']]
        # This is the actual historical placeholder, deliberately unrelated to
        # the real world vector. The qualified reader must never consume it.
        f['vehicle/velocity']=[[0.,0.,raw['speed']]]
    return path


@pytest.mark.parametrize('fault',[None,'wrong_source','wrong_schema','flag_only','vector_missing','vector_boolean',
    'frame','pose','rotation','speed','clock','duplicate_key','legacy_only'])
def test_body_vector_requires_original_same_row_pose_speed_clock_and_source(tmp_path,fault):
    raw=raw_body();path=recorded(tmp_path/'motion.h5',raw,fault=fault)
    with h5py.File(path) as f:
        args=(f,[2.],[100],[[10.,.797,20.]],[[0.,0.,0.,1.]])
        if fault is None:
            assert np.array_equal(read_world_velocities(*args),[[3.,.1,4.]])
        else:
            with pytest.raises(ValueError):read_world_velocities(*args)


@pytest.mark.parametrize('fault',['missing_velocity','missing_pose','missing_rotation','missing_clock',
    'wrong_clock_frame','unsupported_body','nan','boolean','scalar_only'])
def test_capture_never_substitutes_speed_or_an_estimate_for_unavailable_native_motion(fault):
    raw=raw_body()
    if fault=='missing_velocity':del raw['velocity']
    elif fault=='missing_pose':del raw['position']
    elif fault=='missing_rotation':del raw['rotation']
    elif fault=='missing_clock':del raw['physicsClockJson']
    elif fault=='wrong_clock_frame':raw['unityFrameCount']+=1
    elif fault=='unsupported_body':raw['physicsClockJson']=snapshot('vehicle',-1,100,2.,ground_truth_mode=True,body_is_kinematic=True,pose_clock_supported=False)
    elif fault=='nan':raw['velocity']['x']=float('nan')
    elif fault=='boolean':raw['velocity']['y']=False
    elif fault=='scalar_only':raw['velocity']=raw['speed']
    saved=deepcopy(raw);packet=json.loads(capture(raw))
    assert packet['source']=='unavailable' and 'world_velocity_mps' not in packet
    if fault!='nan':assert raw==saved


def test_real_camera_dispatch_records_raw_native_body_without_using_it_for_control(tmp_path):
    from av_stack.orchestrator import AVStack
    from data.recorder import DataRecorder
    from tests.test_camera_feedback_writers import stack_fixture
    owner,raw,meta=stack_fixture()
    raw['velocity']=dict(x=1.5,y=.2,z=math.sqrt(100.-1.5**2-.2**2))
    original=deepcopy(raw)
    recorder=DataRecorder(str(tmp_path),recording_name='actual-native-body')
    owner.recorder=recorder
    owner.topdown_recording_interval_frames=0
    owner._pf_record=AVStack._pf_record.__get__(owner,AVStack)
    owner._process_frame(np.zeros((480,640,3),dtype=np.uint8),10.013,raw,
        camera_frame_id=21,camera_frame_meta=meta)
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        assert len(f['vehicle/native_body_motion_json'])==len(f['vehicle/position'])==1
        actual=read_world_velocities(f,[10.],[301],f['vehicle/position'][:],f['vehicle/rotation'][:])
        assert actual.tolist()==[[original['velocity'][k] for k in 'xyz']]
        assert f['vehicle/velocity'][0].tolist()==[0.,0.,10.]
        assert f['vehicle/native_body_motion_json'].asstr()[0]==capture(original)
    feedback=owner.bridge.set_control_command.call_args.kwargs['trace_context']['feedback']
    assert feedback['privileged_lateral_feedback_used'] is False


def test_absent_source_field_round_trips_as_unavailable_not_native_zero(tmp_path):
    from data.recorder import DataRecorder
    from data.formats.data_format import ControlCommand,RecordingFrame
    from tests.test_recorder_lane_change_fields import _vs
    recorder=DataRecorder(str(tmp_path),recording_name='unknown-native-body')
    recorder.record_frame(RecordingFrame(timestamp=0.,frame_id=0,vehicle_state=_vs(0),
        control_command=ControlCommand(timestamp=0.,steering=0.,throttle=0.,brake=0.)))
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        assert f['vehicle/native_body_motion_json'].asstr()[0]==''
        with pytest.raises(ValueError):read_world_velocities(f,[0.],[0],[[0.,0.,0.]],[[0.,0.,0.,1.]])
