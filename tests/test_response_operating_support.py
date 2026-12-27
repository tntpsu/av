"""Original recorded host-state audit and recorder transport, without driving."""
import json

import h5py
import pytest

from behavior.coordination_evidence import digest
from behavior.response_operating_profile import DISPLAY_ON_PROFILE
from data.formats.data_format import RecordingFrame, ControlCommand
from data.recorder import DataRecorder
from tests.test_recorder_lane_change_fields import _vs
from tools.response_operating_support import assess_operating_support


def packet(i):
    return dict(schema='native_response_operating_support_v1',
        operating_profile_sha256=digest(DISPLAY_ON_PROFILE),physics_time_s=10.+i*.02,
        unity_frame_count=300+i,operating_observation_age_s=.001,
        operating_observation_seq=i+1,operating_support_valid=True,
        command_authority=False,qualification_issued=False)


def record(tmp_path, rows):
    recorder=DataRecorder(str(tmp_path),recording_name='operating-support-unit')
    for i,p in enumerate(rows):
        state=_vs(float(i));state.response_operating_support_json=p if isinstance(p,str) else json.dumps(p)
        state.physics_clock_json=json.dumps(dict(physics_time_s=10.+i*.02,unity_frame_count=300+i))
        recorder.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,vehicle_state=state,
            control_command=ControlCommand(timestamp=float(i),steering=0.,throttle=.1,brake=0.)))
    recorder.close();return recorder.output_file


def test_real_recorder_preserves_operating_support_without_qualification_or_commands(tmp_path):
    rows=[packet(i) for i in range(3)];path=record(tmp_path,rows)
    with h5py.File(path,'r') as f:
        assert [json.loads(v) for v in f['vehicle/response_operating_support_json'][:]]==rows
        assert f['vehicle/response_qualification_json'].asstr()[:].tolist()==['']*3
        assert f['vehicle/response_departure_experiment_json'].asstr()[:].tolist()==['']*3
        assert assess_operating_support(f,DISPLAY_ON_PROFILE)['status']=='PASS'
        assert f['control/throttle'][:].tolist()==pytest.approx([.1]*3)


@pytest.mark.parametrize('fault',['missing','stale','future','unsupported','profile','frame','time',
    'boolean_frame','boolean_sequence','rewound_sequence','authority','qualification','unknown_field','duplicate_field'])
def test_single_bad_original_host_observation_fails_the_whole_case(tmp_path,fault):
    rows=[packet(i) for i in range(3)]
    if fault=='missing':rows[1]=''
    elif fault=='stale':rows[1]['operating_observation_age_s']=.200001
    elif fault=='future':rows[1]['operating_observation_age_s']=-.001
    elif fault=='unsupported':rows[1]['operating_support_valid']=False
    elif fault=='profile':rows[1]['operating_profile_sha256']='0'*64
    elif fault=='frame':rows[1]['unity_frame_count']-=1
    elif fault=='time':rows[1]['physics_time_s']-=.02
    elif fault=='boolean_frame':rows[1]['unity_frame_count']=True
    elif fault=='boolean_sequence':rows[1]['operating_observation_seq']=True
    elif fault=='rewound_sequence':rows[2]['operating_observation_seq']=1
    elif fault=='authority':rows[1]['command_authority']=True
    elif fault=='qualification':rows[1]['qualification_issued']=True
    elif fault=='unknown_field':rows[1]['override']=True
    else:rows[1]=json.dumps(rows[1])[:-1]+',"operating_support_valid":true}'
    path=record(tmp_path,rows)
    with h5py.File(path,'r') as f:
        result=assess_operating_support(f,DISPLAY_ON_PROFILE)
        assert result['status']=='NOT_MET' and result['original_rows']==3
        assert result['command_authority'] is False and result['qualification_issued'] is False


def test_missing_original_operating_channel_cannot_use_a_launch_label(tmp_path):
    path=record(tmp_path,[packet(i) for i in range(3)])
    with h5py.File(path,'r+') as f:del f['vehicle/response_operating_support_json']
    with h5py.File(path,'r') as f:
        with pytest.raises(ValueError):assess_operating_support(f,DISPLAY_ON_PROFILE)


def test_capture_environment_binds_profile_only_when_explicitly_registered(monkeypatch):
    from tools.response_native_capture import launch_environment
    monkeypatch.setenv('AV_RESPONSE_OPERATING_PROFILE','foreign')
    cell=dict(id='synthetic',regime='awake',permissions={})
    execution=dict(native_manifest=dict(path='/synthetic/manifest.json'))
    legacy,public=launch_environment(cell,execution,350.,['synthetic'])
    assert 'AV_RESPONSE_OPERATING_PROFILE' not in legacy
    actual,public=launch_environment(cell,execution,350.,['synthetic'],operating_profile=DISPLAY_ON_PROFILE)
    assert actual['AV_RESPONSE_OPERATING_PROFILE']==DISPLAY_ON_PROFILE['name']
    assert public['AV_RESPONSE_OPERATING_PROFILE_SHA256']==digest(DISPLAY_ON_PROFILE)
    cell['regime']='asleep'
    with pytest.raises(ValueError):launch_environment(cell,execution,350.,['synthetic'],operating_profile=DISPLAY_ON_PROFILE)
