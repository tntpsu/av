import copy,json
import h5py,numpy as np
import pytest
from control.sideslip_plant import SideslipLead
from tests.test_command_clock import fixture
from tools.camera_lane_feedback import analyze_camera_lane_feedback,SOURCE,UNAVAILABLE
from tools.debug_visualizer.backend.invariant_lint import check_camera_lane_feedback
from tools.debug_visualizer.backend.layer_health import LayerHealthAnalyzer
from tools.debug_visualizer.backend.issue_detector import detect_issues


def write_fixture(path,defect=None,*,speed=0.):
    data,client,unity=fixture()
    age=.02;position=.06
    heading=3*speed*(max(.25,SideslipLead().T(speed))+age)*.0035
    state=dict(time_s=4.5,observation_time_s=4.48,observation_frame_id=7,measurement_age_s=age,
        road_offset_right_m=1.8,body_heading_world_right_rad=0.,course_heading_world_right_rad=0.,
        position_sigma_m=.02,body_heading_sigma_rad=.001,course_heading_sigma_rad=.0035,
        clearance_uncertainty_3sigma_m=position+heading+.05,capture_alignment_verified=True)
    p=dict(schema_version='camera_lane_estimate_v1',requested_source=SOURCE,effective_source=SOURCE,reference_source=SOURCE,
        privileged_lateral_feedback_used=False,local_candidate_eligible=True,controller_ready=True,state=state,
        assistance=['static map/localization and simulated own sensors'],observed_boundary_ids=dict(left=0,right=1),
        image_reason='image_updated',uncertainty_model='synthetic_contract_test',own_horizontal_speed_mps=speed,heading_displacement_bound_3sigma_m=heading,
        feedback_deadline_physics_s=4.68,delivery_uncertainty_m=.0353,clearance_with_delivery_3sigma_m=position+heading+.05+.0353)
    source=SOURCE
    if defect=='label':source='camera_lane_map'
    if defect=='age':state['measurement_age_s']=.3
    if defect=='deadline':p['feedback_deadline_physics_s']=5.
    if defect=='position':state['position_sigma_m']=.04
    if defect=='body_clock':state['time_s']=4.52
    if defect=='image_id':state['observation_frame_id']=99
    if defect=='unavailable':
        source=UNAVAILABLE;p.update(reference_source=UNAVAILABLE,effective_source=UNAVAILABLE,local_candidate_eligible=False,
            controller_ready=False,state=None,feedback_deadline_physics_s=None)
    if defect=='calibration':p['uncertainty_model']='other_model'
    if defect=='unknown':p['privileged_lateral_feedback_used']=True
    client['events'][0]['source']['feedback_source']=source
    client['events'][0]['source']['feedback']=p
    for e in unity['events']:e['deadline_physics_s']=p['feedback_deadline_physics_s'] if p['feedback_deadline_physics_s'] is not None else -1.
    if defect=='unavailable':
        client['events'][0]['controls'].update(throttle=0.,brake=.5)
        for e in unity['events']:e.update(throttle=0.,brake=.5)
    # The first physical use follows this recorded input pose. Its journal is
    # observed in the final tail, rather than pretending it preceded its input.
    data['vehicle/physics_clock_json']=np.array([client['events'][0]['source']['vehicle']['physics_clock_json']],dtype=object)
    data['vehicle/unity_frame_count']=np.array([301])
    data['control_trace/tail_unity_json']=np.array([json.dumps(unity)],dtype=object)
    before=dict(unity,events=[],last_event_seq=0,physics_av_owned=False,physics_source_available=False,
                active_physics_session='',active_physics_command_seq=0,latest_physics_time_s=4.5)
    data['vehicle/command_trace_events_json']=np.array([json.dumps(before)],dtype=object)
    data['vehicle/control_client_events_json']=np.array([json.dumps(client)],dtype=object)
    data.update({'meta/runtime_config_json':np.array([json.dumps(dict(trajectory=dict(lane_reference_source=SOURCE),
        perception=dict(lane_feedback=dict(observer=dict(max_unobserved_s=.2,uncertainty_model='synthetic_contract_test'),delivery_horizon_s=.2))))],dtype=object),
        'control/steering':np.array([.1]),'control/throttle':np.array([0. if defect=='unavailable' else .2]),
        'control/brake':np.array([.5 if defect=='unavailable' else 0.]),'control/lateral_error':np.array([.01]),
        'control/lane_reference_source':np.array([source],dtype=object),'control/lane_feedback_json':np.array([json.dumps(p)],dtype=object),
        'control/mpc_using_ground_truth':np.array([1. if defect=='truth' else 0.]),
        'control/mpc_state_feedback_active':np.array([1.]),'vehicle/speed':np.array([speed]),
        'vehicle/timestamps':np.array([4.5]),'vehicle/unity_time':np.array([4.501]),
        'perception/left_lane_line_x':np.array([-1.8]),'perception/right_lane_line_x':np.array([1.8]),
        'perception/confidence':np.array([1.]),'perception/num_lanes_detected':np.array([2])})
    with h5py.File(path,'w') as f:
        for name,values in data.items():
            if values.dtype.kind in 'OU':f.create_dataset(name,data=values,dtype=h5py.string_dtype())
            else:f.create_dataset(name,data=values)
    return path


def test_exact_source_clock_and_budget_contract_passes(tmp_path):
    path=write_fixture(tmp_path/'valid.h5')
    with h5py.File(path) as f:
        report=analyze_camera_lane_feedback(f)
        assert report['status']=='PASS',report['failures']
        assert report['moving_available_pct'] is None
        assert check_camera_lane_feedback(f)['severity']=='PASS'
    health=LayerHealthAnalyzer(path).compute()
    assert not any(x.startswith('camera_') for x in health['frames'][0]['control_flags'])
    assert not any(x['type'].startswith('camera_') for x in detect_issues(path)['issues'])


@pytest.mark.parametrize('defect',['label','age','deadline','position','body_clock','image_id','truth','unknown','calibration'])
def test_camera_contract_poison_is_visible_in_every_reader(tmp_path,defect):
    path=write_fixture(tmp_path/(defect+'.h5'),defect)
    with h5py.File(path) as f:
        report=analyze_camera_lane_feedback(f)
        assert report['status']=='FAIL' and report['failures']
        assert check_camera_lane_feedback(f)['severity']=='FAIL'
    health=LayerHealthAnalyzer(path).compute()
    assert 'camera_feedback_contract_error' in health['frames'][0]['control_flags']
    assert any(x['type']=='camera_feedback_contract_error' for x in detect_issues(path)['issues'])


def test_explicit_unavailable_stop_is_not_healthy_detector_credit(tmp_path):
    path=write_fixture(tmp_path/'unavailable.h5','unavailable')
    with h5py.File(path) as f:
        report=analyze_camera_lane_feedback(f)
        assert report['status']=='WARN',report['failures']
        assert report['available_frames']==0
        assert report['moving_available_pct'] is None
    health=LayerHealthAnalyzer(path).compute()
    assert 'camera_steering_unavailable' in health['frames'][0]['control_flags']
    assert any(x['type']=='camera_steering_unavailable' for x in detect_issues(path)['issues'])


def test_historical_source_remains_explicitly_unsupported():
    report=analyze_camera_lane_feedback({})
    assert report['status']=='not_requested' and not report['supported']


def test_fresh_estimate_does_not_credit_unowned_moving_physics(tmp_path):
    path=write_fixture(tmp_path/'unowned_moving.h5',speed=10.)
    with h5py.File(path) as f:
        report=analyze_camera_lane_feedback(f)
        assert report['status']=='WARN' and not report['failures']
        assert report['available_frames']==1
        assert report['physics_unavailable_frames']==[0]
        assert report['moving_available_pct']==0.
    health=LayerHealthAnalyzer(path).compute()
    assert 'camera_steering_unavailable' in health['frames'][0]['control_flags']
    assert any(x['type']=='camera_steering_unavailable' for x in detect_issues(path)['issues'])



def test_camera_recording_missing_calibration_is_explicit_contract_failure(tmp_path):
    path=write_fixture(tmp_path/'missing_calibration.h5')
    with h5py.File(path,'r+') as f:
        config=json.loads(f['meta/runtime_config_json'][0]);del config['perception']['lane_feedback']
        f['meta/runtime_config_json'][0]=json.dumps(config)
        report=analyze_camera_lane_feedback(f)
        assert report['status']=='FAIL'
        assert report['failures'][0]['reason']=='missing_observer_calibration_configuration'
        assert check_camera_lane_feedback(f)['severity']=='FAIL'
    health=LayerHealthAnalyzer(path).compute()
    assert 'camera_feedback_contract_error' in health['frames'][0]['control_flags']



def test_unavailable_stop_does_not_claim_a_healthy_estimator_model(tmp_path):
    path=write_fixture(tmp_path/'no_own_sensor.h5','unavailable')
    with h5py.File(path,'r+') as f:
        payload=json.loads(f['control/lane_feedback_json'][0]);payload.pop('uncertainty_model')
        f['control/lane_feedback_json'][0]=json.dumps(payload)
        report=analyze_camera_lane_feedback(f)
        assert report['status']=='WARN' and not report['failures']
        assert report['available_frames']==0
