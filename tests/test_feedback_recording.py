import json
import h5py,numpy as np
from data.formats.data_format import ControlCommand,RecordingFrame
from data.recorder import DataRecorder
from tools.feedback_contract import mpc_state_feedback_active


def test_camera_source_metadata_round_trip_and_siblings_survive_resize(tmp_path):
    recorder=DataRecorder(str(tmp_path),recording_name='camera_feedback')
    labels=['camera_lane_map_context','camera_lane_map_context_change_path','camera_lane_unavailable']
    for i,label in enumerate(labels):
        payload=json.dumps(dict(requested_source='camera_lane_map_context',effective_source=label,reason='paint identity preserved → return'))
        cc=ControlCommand(timestamp=i,steering=.01*i,throttle=0.,brake=0.,lane_reference_source=label,
            lane_feedback_json=payload,mpc_state_feedback_active=1. if i<2 else 0.,mpc_using_ground_truth=0.,mpc_q_lat_effective=1.9)
        recorder.record_frame(RecordingFrame(timestamp=i,frame_id=i,control_command=cc))
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        assert f['control/lane_reference_source'].asstr()[:].tolist()==labels
        assert all(json.loads(x)['reason'].endswith('→ return') for x in f['control/lane_feedback_json'].asstr()[:])
        assert mpc_state_feedback_active(f).tolist()==[1.,1.,0.]
        assert f['control/mpc_using_ground_truth'][:].tolist()==[0.,0.,0.]
        assert np.allclose(f['control/mpc_q_lat_effective'][:],1.9)


def test_direct_feedback_reader_preserves_historical_masks_and_unknown_defaults():
    old={'control/mpc_using_ground_truth':np.array([1.,0.,1.])}
    assert mpc_state_feedback_active(old).tolist()==[1.,0.,1.]
    new=dict(old,**{'control/mpc_state_feedback_active':np.array([np.nan,1.,0.])})
    assert mpc_state_feedback_active(new).tolist()==[1.,1.,0.]
    assert mpc_state_feedback_active({}) is None



def test_runtime_snapshot_records_resolved_observer_calibration_and_identity_policy(tmp_path):
    from dataclasses import asdict
    from perception.lane_state import ObserverSettings
    import yaml
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    config=yaml.safe_load((root/'config/exp_ab_camera_lane_map_context.yaml').read_text())
    expected=config['perception']['lane_feedback']
    recorder=DataRecorder(str(tmp_path),recording_name='calibration')
    recorder.write_runtime_config_snapshot(config,'config/exp_ab_camera_lane_map_context.yaml')
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        got=json.loads(f['meta/runtime_config_json'][0])['perception']['lane_feedback']
        assert got['observer']==asdict(ObserverSettings(**expected['observer']))
        assert got['image_noise']==expected['image_noise']
        assert got['retain_boundary_identity'] is True
        assert got['delivery_horizon_s']==.2
        assert got['observer']['max_unobserved_s']==.2
    assert 'max_unobserved_s' not in expected['observer'] # Snapshot resolution never mutates runtime input.
