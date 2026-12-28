"""Whole-drive duration follows actual queued vehicle epochs, without gate changes."""
import json
from types import SimpleNamespace

import h5py
import pytest

from data.recorded_duration import RecordedPhysicsDuration
from data.recorder import DataRecorder
from data.formats.data_format import RecordingFrame,VehicleState


def clock(t,frame,**changes):
    value=dict(schema='unity_physics_clock_v1',source_kind='vehicle',source_frame_id=-1,
        unity_frame_count=frame,simulation_time_s=t+.01,physics_time_s=t,
        fixed_delta_time_s=.019999992102384567,in_fixed_step=False,interpolation_mode=0,
        direct_body_attachment=True,ground_truth_mode=False,body_is_kinematic=False,pose_clock_supported=True)
    value.update(changes);return json.dumps(value)


def queue(rec,t,frame):
    rec.record_frame(RecordingFrame(timestamp=t,frame_id=frame,vehicle_state=VehicleState(
        timestamp=t,position=(0.,0.,0.),rotation=(0.,0.,0.,1.),velocity=(0.,0.,0.),angular_velocity=(0.,0.,0.),
        speed=0.,steering_angle=0.,motor_torque=0.,brake_torque=0.,unity_time=t+.01,unity_frame_count=frame,physics_clock_json=clock(t,frame))))


def test_original_349_point760_span_cannot_finish_350_second_target():
    meter=RecordedPhysicsDuration(350.)
    meter.observe(clock(.5599998015873016,35),35)
    meter.observe(clock(350.3198758786848,20844),20844)
    assert meter.snapshot()['span_s']==pytest.approx(349.7598760770975)
    assert not meter.complete
    meter.observe(clock(350.5798757865647,20860),20860)
    assert meter.complete and abs(meter.snapshot()['span_s']-350.)<.2
    assert meter.target_s==350.


@pytest.mark.parametrize('target',[None,0.,-1.,True,float('nan'),float('inf')])
def test_physics_duration_requires_original_finite_positive_target(target):
    with pytest.raises(ValueError):RecordedPhysicsDuration(target)


@pytest.mark.parametrize('fault',['missing','camera','unsupported','nonfinite','frame','rewind','frame_rewind'])
def test_invalid_or_rewound_recorded_epoch_latches_without_restarting(fault):
    meter=RecordedPhysicsDuration(1.)
    meter.observe(clock(10.,500),500)
    raw=clock(10.1,501);frame=501
    if fault=='missing':raw=''
    if fault=='camera':raw=clock(10.1,501,source_kind='camera',source_frame_id=2)
    if fault=='unsupported':raw=clock(10.1,501,interpolation_mode=1,pose_clock_supported=False)
    if fault=='nonfinite':raw=clock(float('nan'),501)
    if fault=='frame':frame=502
    if fault=='rewind':raw=clock(9.,501)
    if fault=='frame_rewind':raw=clock(10.1,499);frame=499
    meter.observe(raw,frame);assert meter.error and not meter.complete
    meter.observe(clock(20.,1000),1000)
    assert meter.error and not meter.complete
    assert meter.snapshot()['first_physics_time_s']==10.


def test_repeated_time_does_not_create_progress_and_no_observation_never_finishes():
    meter=RecordedPhysicsDuration(1.);assert not meter.complete and meter.snapshot()['span_s'] is None
    meter.observe(clock(10.,500),500)
    for _ in range(20):meter.observe(clock(10.,500),500)
    assert not meter.complete and meter.snapshot()['span_s']==0.


def test_real_hdf_flush_and_final_metadata_match_the_original_vehicle_rows(tmp_path):
    rec=DataRecorder(str(tmp_path),recording_name='duration_unit')
    meter=rec.enable_recorded_physics_duration(350.)
    try:
        queue(rec,.5599998015873016,35);queue(rec,350.3198758786848,20844)
        assert not meter.complete
        queue(rec,350.5798757865647,20860);assert meter.complete
    finally:rec.close()
    with h5py.File(rec.output_file,'r') as f:
        times=[json.loads(v)['physics_time_s'] for v in f['vehicle/physics_clock_json'][:]]
        p=json.loads(f.attrs['metadata'])['recording_provenance'];s=p['duration_clock_evidence']
        assert p['duration_clock']=='recorded_physics' and p['duration_target_s']==350.
        assert s['span_s']==times[-1]-times[0] and s['vehicle_rows']==len(times)==3
        assert s['first_physics_time_s']==times[0] and s['last_physics_time_s']==times[-1]
        assert s['complete'] is True and s['error'] is None


def test_duration_origin_cannot_be_rebound_or_enabled_after_recording(tmp_path):
    for enabled in (False,True):
        rec=DataRecorder(str(tmp_path),recording_name='bound_'+str(enabled))
        try:
            if enabled:rec.enable_recorded_physics_duration(1.)
            else:queue(rec,1.,50)
            with pytest.raises(ValueError):rec.enable_recorded_physics_duration(1.)
        finally:rec.close()


@pytest.mark.parametrize('complete',[False,True])
def test_real_run_ignores_elapsed_wall_time_until_the_recorded_body_span_is_complete(tmp_path,monkeypatch,complete):
    from av_stack.orchestrator import AVStack
    import av_stack.orchestrator as orchestrator
    rec=DataRecorder(str(tmp_path),recording_name='run_'+str(complete))
    owner=SimpleNamespace(config={'trajectory':{'lane_reference_source':'camera_lane_map_context'}},
        safety_config={},_exit_route_runtime=None,recorder=rec,_wait_for_bridge=lambda **kw:True)
    def first(**kw):
        queue(rec,.5599998015873016,35);queue(rec,350.3198758786848,20844)
        if complete:queue(rec,350.5798757865647,20860)
        return True
    owner._wait_for_first_frame=first
    owner._track_end_reached=lambda:'test_incomplete_clock'
    owner.stop=rec.close
    wall=[0.]
    def jumped_wall():wall[0]+=1000.;return wall[0]
    monkeypatch.setattr(orchestrator.time,'time',jumped_wall)
    try:AVStack.run(owner,duration=350.,duration_clock='recorded_physics')
    finally:
        if rec.h5_file.id.valid:rec.close()
    assert owner._run_end_reason==('duration' if complete else 'test_incomplete_clock')


def test_default_wall_run_retains_ordinary_duration_behavior():
    from av_stack.orchestrator import AVStack
    owner=SimpleNamespace(config={'trajectory':{'lane_reference_source':'camera_lane_map_context'}},
        safety_config={},_exit_route_runtime=None,_wait_for_bridge=lambda **kw:True,
        _wait_for_first_frame=lambda **kw:True,stop=lambda:None)
    AVStack.run(owner,duration=0.)
    assert owner._run_end_reason=='duration'


def test_explicit_physics_duration_cannot_run_without_a_recorder():
    from av_stack.orchestrator import AVStack
    with pytest.raises(ValueError,match='live recorder'):
        AVStack.run(SimpleNamespace(),duration=350.,duration_clock='recorded_physics')


@pytest.mark.parametrize('failure',['invalid','timeout'])
def test_real_run_preserves_invalid_or_missing_clock_failure_without_duration_credit(tmp_path,monkeypatch,failure):
    from av_stack.orchestrator import AVStack
    import av_stack.orchestrator as orchestrator
    rec=DataRecorder(str(tmp_path),recording_name='failure_'+failure)
    owner=SimpleNamespace(config={'trajectory':{'lane_reference_source':'camera_lane_map_context'}},
        safety_config={},_exit_route_runtime=None,recorder=rec,_wait_for_bridge=lambda **kw:True)
    def first(**kw):
        if failure=='invalid':
            queue(rec,1.,50)
            rec.record_frame(RecordingFrame(timestamp=2.,frame_id=100,vehicle_state=VehicleState(
                timestamp=2.,position=(0.,0.,0.),rotation=(0.,0.,0.,1.),velocity=(0.,0.,0.),angular_velocity=(0.,0.,0.),
                speed=0.,steering_angle=0.,motor_torque=0.,brake_torque=0.,unity_frame_count=100,physics_clock_json='')))
        return True
    owner._wait_for_first_frame=first;owner.stop=rec.close
    owner._track_end_reached=lambda:pytest.fail('failure must stop before further driving')
    if failure=='timeout':
        ticks=iter([0.,651.]);monkeypatch.setattr(orchestrator.time,'monotonic',lambda:next(ticks))
    try:AVStack.run(owner,duration=350.,duration_clock='recorded_physics')
    finally:
        if rec.h5_file.id.valid:rec.close()
    assert owner._run_end_reason==('duration_clock_invalid' if failure=='invalid' else 'duration_clock_timeout')
    with h5py.File(rec.output_file,'r') as h5:
        evidence=json.loads(h5.attrs['metadata'])['recording_provenance']['duration_clock_evidence']
        assert evidence['complete'] is False
        assert evidence['error']==('missing_clock' if failure=='invalid' else None)
